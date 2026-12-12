//! Minimal Ollama HTTP client with NDJSON streaming.

use crate::types::{FunctionCall, ToolCall};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Clone)]
pub struct OllamaClient {
    base: String,
    http: reqwest::Client,
}

#[derive(Debug, Clone)]
pub enum Chunk {
    Content(String),
    Thinking(String),
    ToolCalls(Vec<ToolCall>),
    Done { prompt: u64, eval: u64 },
}

impl OllamaClient {
    pub fn new(base: impl Into<String>) -> Self {
        let mut base = base.into();
        if !base.starts_with("http://") && !base.starts_with("https://") {
            base = format!("http://{base}");
        }
        let base = base.trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self { base, http }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    pub async fn list_models(&self) -> Result<Vec<String>> {
        let v: Value = self
            .http
            .get(self.url("/api/tags"))
            .send()
            .await
            .context("cannot reach ollama")?
            .error_for_status()?
            .json()
            .await?;
        Ok(v["models"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m["name"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default())
    }

    /// Effective context window: `num_ctx` from the Modelfile parameters when the
    /// model defines one, otherwise the architecture's maximum context length.
    pub async fn context_length(&self, model: &str) -> Result<u32> {
        let v: Value = self
            .http
            .post(self.url("/api/show"))
            .json(&json!({ "model": model }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        if let Some(params) = v["parameters"].as_str() {
            for line in params.lines() {
                let mut it = line.split_whitespace();
                if it.next() == Some("num_ctx") {
                    if let Some(n) = it.next().and_then(|s| s.parse::<u32>().ok()) {
                        return Ok(n);
                    }
                }
            }
        }

        let mut best = 0u32;
        if let Some(info) = v["model_info"].as_object() {
            for (key, val) in info {
                if key.ends_with(".context_length") {
                    if let Some(n) = val.as_u64() {
                        best = best.max(n.min(u32::MAX as u64) as u32);
                    }
                }
            }
        }
        Ok(if best > 0 { best } else { 8192 })
    }

    /// Stream one chat completion, forwarding deltas over `tx`.
    ///
    /// `cancel` is polled between network chunks so an interrupted generation
    /// stops consuming CPU without tearing down the connection abruptly.
    pub async fn chat_stream(
        &self,
        body: Value,
        cancel: Arc<AtomicBool>,
        tx: mpsc::UnboundedSender<Chunk>,
    ) -> Result<()> {
        let resp = self
            .http
            .post(self.url("/api/chat"))
            .json(&body)
            .send()
            .await
            .context("request to ollama failed")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("ollama returned HTTP {status}: {}", text.trim());
        }

        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::with_capacity(8192);

        while let Some(item) = stream.next().await {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let bytes = item.context("stream read failed")?;
            buf.extend_from_slice(&bytes);

            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let line = &line[..line.len() - 1];
                if line.is_empty() {
                    continue;
                }
                let v: Value = match serde_json::from_slice(line) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if let Some(err) = v["error"].as_str() {
                    bail!("ollama: {err}");
                }

                let msg = &v["message"];
                if let Some(s) = msg["thinking"].as_str() {
                    if !s.is_empty() {
                        let _ = tx.send(Chunk::Thinking(s.to_string()));
                    }
                }
                if let Some(s) = msg["content"].as_str() {
                    if !s.is_empty() {
                        let _ = tx.send(Chunk::Content(s.to_string()));
                    }
                }
                if let Some(arr) = msg["tool_calls"].as_array() {
                    let calls: Vec<ToolCall> = arr.iter().filter_map(parse_tool_call).collect();
                    if !calls.is_empty() {
                        let _ = tx.send(Chunk::ToolCalls(calls));
                    }
                }
                if v["done"].as_bool().unwrap_or(false) {
                    let _ = tx.send(Chunk::Done {
                        prompt: v["prompt_eval_count"].as_u64().unwrap_or(0),
                        eval: v["eval_count"].as_u64().unwrap_or(0),
                    });
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Blocking (non-streaming) call used for context compaction.
    pub async fn chat_once(&self, body: Value) -> Result<Value> {
        let resp = self
            .http
            .post(self.url("/api/chat"))
            .json(&body)
            .send()
            .await
            .context("request to ollama failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("ollama returned HTTP {status}: {}", text.trim());
        }
        Ok(resp.json().await?)
    }
}

fn parse_tool_call(v: &Value) -> Option<ToolCall> {
    let f = v.get("function")?;
    let name = f.get("name")?.as_str()?.to_string();
    let mut arguments = f.get("arguments").cloned().unwrap_or_else(|| json!({}));
    // Some templates emit the argument object as a JSON string.
    if let Value::String(s) = &arguments {
        if let Ok(parsed) = serde_json::from_str::<Value>(s) {
            arguments = parsed;
        }
    }
    let id = v.get("id").and_then(|x| x.as_str()).map(str::to_string);
    Some(ToolCall {
        id,
        function: FunctionCall { name, arguments },
    })
}
