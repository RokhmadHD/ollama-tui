//! The turn loop: request → stream → execute tool calls → request again.
//!
//! Everything the UI needs to draw arrives as `AgentEvent`, so the rendering
//! thread never touches the network.

use crate::context;
use crate::mcp::{McpClient, McpSpec};
use crate::ollama::{Chunk, OllamaClient};
use crate::tools::{self, ToolCfg, ToolOutcome};
use crate::types::Message;
use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct TurnCfg {
    pub model: String,
    pub num_ctx: u32,
    pub reserve_output: u32,
    pub tools: bool,
    pub think: bool,
    pub temperature: Option<f32>,
    pub allow_shell: bool,
    pub allow_web: bool,
    pub tool_root: Option<PathBuf>,
    /// Tool schemas sent to the model; empty means the built-in set.
    pub tool_defs: Vec<Value>,
    /// Estimated prompt cost of `tool_defs`.
    pub tool_tokens: usize,
    /// MCP server to start for each turn. `None` uses the built-in tools only.
    pub mcp: Option<McpSpec>,
    pub max_rounds: usize,
}

impl TurnCfg {
    pub fn budget(&self) -> usize {
        let extra = if self.tools { self.tool_tokens } else { 0 };
        context::budget(self.num_ctx, self.reserve_output, extra)
    }
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    Token(String),
    Thinking(String),
    ToolCall { name: String, args: String },
    ToolDone { name: String, ok: bool, output: String },
    Trimmed { removed: usize, before: usize, after: usize },
    Stats { prompt: u64, eval: u64 },
    Done { messages: Vec<Message> },
    Compacted { summary: String, dropped: usize },
    Notice(String),
    Cancelled { messages: Vec<Message> },
    Error(String),
    ModelSwitched { model: String, num_ctx: u32 },
    Models { list: Vec<String> },
}

pub async fn run_turn(
    client: OllamaClient,
    cfg: TurnCfg,
    mut messages: Vec<Message>,
    tx: mpsc::UnboundedSender<AgentEvent>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let mut tool_defs = if cfg.tools {
        Some(if cfg.tool_defs.is_empty() {
            tools::definitions()
        } else {
            cfg.tool_defs.clone()
        })
    } else {
        None
    };
    let mut tools_retried = false;
    let tool_cfg = ToolCfg {
        allow_shell: cfg.allow_shell,
        allow_web: cfg.allow_web,
        root: cfg.tool_root.clone(),
        shell_timeout: 120,
    };
    // One server process per turn keeps relative MCP paths aligned with the
    // workspace, which can change between turns via /cwd.
    let mcp = match &cfg.mcp {
        Some(spec) if cfg.tools => {
            Some(McpClient::connect(spec, cfg.tool_root.as_deref()).await?)
        }
        _ => None,
    };

    let mut produced: Vec<Message> = Vec::new();

    for _round in 0..=cfg.max_rounds {
        if cancel.load(Ordering::Relaxed) {
            let _ = tx.send(AgentEvent::Cancelled {
                messages: produced,
            });
            return Ok(());
        }

        let (trimmed, report) = context::trim_to_budget(messages, cfg.budget());
        messages = trimmed;
        if let Some(r) = report {
            let _ = tx.send(AgentEvent::Trimmed {
                removed: r.removed,
                before: r.before,
                after: r.after,
            });
        }

        let mut options = Map::new();
        options.insert("num_ctx".into(), json!(cfg.num_ctx));
        if let Some(t) = cfg.temperature {
            options.insert("temperature".into(), json!(t));
        }

        let mut body = json!({
            "model": cfg.model,
            "messages": messages,
            "stream": true,
            "options": options,
        });
        if let Some(defs) = &tool_defs {
            body["tools"] = Value::Array(defs.clone());
        }
        if cfg.think {
            body["think"] = json!(true);
        }

        let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel();
        let c = client.clone();
        let b = body.clone();
        let cancel_inner = cancel.clone();
        let stream = tokio::spawn(async move { c.chat_stream(b, cancel_inner, chunk_tx).await });

        let mut content = String::new();
        let mut calls = Vec::new();
        let mut prompt = 0u64;
        let mut eval = 0u64;

        while let Some(chunk) = chunk_rx.recv().await {
            match chunk {
                Chunk::Content(s) => {
                    content.push_str(&s);
                    let _ = tx.send(AgentEvent::Token(s));
                }
                Chunk::Thinking(s) => {
                    let _ = tx.send(AgentEvent::Thinking(s));
                }
                Chunk::ToolCalls(cs) => calls.extend(cs),
                Chunk::Done { prompt: p, eval: e } => {
                    prompt = p;
                    eval = e;
                }
            }
        }

        match stream.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let msg = format!("{e:#}");
                // Some models advertise no tool support; drop the schemas and
                // retry once instead of failing the turn.
                if tool_defs.is_some() && !tools_retried && msg.contains("does not support tools") {
                    tools_retried = true;
                    tool_defs = None;
                    let _ = tx.send(AgentEvent::Notice(
                        "this model does not support tools; retrying without them".into(),
                    ));
                    continue;
                }
                bail!("{msg}");
            }
            Err(e) => bail!("stream task panicked: {e}"),
        }

        if cancel.load(Ordering::Relaxed) {
            if !content.is_empty() {
                produced.push(Message::assistant(content));
            }
            let _ = tx.send(AgentEvent::Cancelled {
                messages: produced,
            });
            return Ok(());
        }

        if calls.is_empty() {
            produced.push(Message::assistant(content));
            let _ = tx.send(AgentEvent::Stats { prompt, eval });
            let _ = tx.send(AgentEvent::Done { messages: produced });
            return Ok(());
        }

        let mut assistant = Message::assistant(content);
        assistant.tool_calls = Some(calls.clone());
        messages.push(assistant.clone());
        produced.push(assistant);

        for call in &calls {
            let name = call.function.name.clone();
            let args = serde_json::to_string(&call.function.arguments).unwrap_or_default();
            let _ = tx.send(AgentEvent::ToolCall {
                name: name.clone(),
                args,
            });
            let outcome = match &mcp {
                Some(client) if client.has_tool(&name) => {
                    if !cfg.allow_shell && is_shell_tool(&name) {
                        ToolOutcome {
                            ok: false,
                            output: "shell tools are disabled for this session (--no-shell)"
                                .into(),
                        }
                    } else {
                        let result = client.call(&name, &call.function.arguments).await;
                        ToolOutcome {
                            ok: result.ok,
                            output: result.output,
                        }
                    }
                }
                _ => tools::execute(&name, &call.function.arguments, &tool_cfg).await,
            };
            let _ = tx.send(AgentEvent::ToolDone {
                name: name.clone(),
                ok: outcome.ok,
                output: outcome.output.clone(),
            });
            let tool_msg = Message::tool(&name, outcome.output);
            messages.push(tool_msg.clone());
            produced.push(tool_msg);
        }
    }

    bail!(
        "stopped after {} tool rounds; the model kept calling tools instead of answering",
        cfg.max_rounds
    )
}

/// Compress the conversation into a short handoff note that replaces older
/// history in the system prompt.
pub async fn run_compact(
    client: OllamaClient,
    cfg: TurnCfg,
    messages: Vec<Message>,
    tx: mpsc::UnboundedSender<AgentEvent>,
) -> Result<()> {
    if messages.len() < 3 {
        let _ = tx.send(AgentEvent::Compacted {
            summary: String::new(),
            dropped: 0,
        });
        return Ok(());
    }

    let transcript = render_transcript(&messages, cfg.budget().saturating_mul(3).max(6000));
    let instruction = format!(
        "Summarize the conversation below so another assistant can continue the work \
         without reading it. Keep, in this order: the user's goal, decisions and \
         constraints, files or paths touched, state of the work, and the concrete next \
         step. Be terse, use bullet points, do not invent anything. Write at most 400 words.\n\n\
         <conversation>\n{transcript}\n</conversation>"
    );

    let body = json!({
        "model": cfg.model,
        "stream": false,
        "think": false,
        "options": { "num_ctx": cfg.num_ctx },
        "messages": [
            { "role": "system", "content": "You compress working conversations into precise handoff notes." },
            { "role": "user", "content": instruction }
        ]
    });

    let v = client.chat_once(body).await?;
    let summary = v["message"]["content"].as_str().unwrap_or("").trim().to_string();
    if summary.is_empty() {
        bail!("the model returned an empty summary");
    }
    let _ = tx.send(AgentEvent::Compacted {
        summary,
        dropped: messages.len(),
    });
    Ok(())
}

fn render_transcript(messages: &[Message], max_chars: usize) -> String {
    let mut out = String::new();
    // Walk backwards so the most recent exchange survives truncation.
    let mut blocks: Vec<String> = Vec::new();
    for m in messages {
        let mut block = format!("{}: ", m.role);
        if let Some(calls) = &m.tool_calls {
            for c in calls {
                block.push_str(&format!("[calls {}({})] ", c.function.name, c.function.arguments));
            }
        }
        let body = m.content.trim();
        if !body.is_empty() {
            let cut: String = body.chars().take(1500).collect();
            block.push_str(&cut);
        }
        if let Some(name) = &m.tool_name {
            block = format!("tool({name}): {}", m.content.trim().chars().take(600).collect::<String>());
        }
        blocks.push(block);
    }
    let mut used = 0usize;
    for block in blocks.iter().rev() {
        if used + block.chars().count() > max_chars {
            break;
        }
        used += block.chars().count() + 2;
        out.insert_str(0, block);
        out.insert(0, '\n');
    }
    out.trim_start().to_string()
}

fn is_shell_tool(name: &str) -> bool {
    let name = name.strip_prefix("mcp_").unwrap_or(name);
    matches!(name, "exec_run_command" | "exec_run_script" | "run_shell")
}

pub async fn switch_model(
    client: OllamaClient,
    model: String,
    tx: mpsc::UnboundedSender<AgentEvent>,
) -> Result<()> {
    let ctx = client.context_length(&model).await.unwrap_or(8192);
    let _ = tx.send(AgentEvent::ModelSwitched {
        model,
        num_ctx: ctx,
    });
    Ok(())
}

pub async fn list_models(client: OllamaClient, tx: mpsc::UnboundedSender<AgentEvent>) -> Result<()> {
    let list = client.list_models().await?;
    let _ = tx.send(AgentEvent::Models { list });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::is_shell_tool;

    #[test]
    fn shell_like_tools_are_recognised() {
        assert!(is_shell_tool("exec_run_command"));
        assert!(is_shell_tool("exec_run_script"));
        assert!(is_shell_tool("run_shell"));
        assert!(is_shell_tool("mcp_exec_run_command"));
        assert!(!is_shell_tool("fs_read_file"));
        assert!(!is_shell_tool("git_status"));
    }
}
