//! Minimal Model Context Protocol client over stdio.
//!
//! One server, JSON-RPC 2.0, one message per line. The tool list is read once
//! at startup (for schemas and the context budget); the server is started again
//! per turn so relative paths follow the workspace the user is in.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::time::timeout;

const INIT_TIMEOUT: Duration = Duration::from_secs(30);
const LIST_TIMEOUT: Duration = Duration::from_secs(30);
const CALL_TIMEOUT: Duration = Duration::from_secs(620);
const MAX_OUTPUT_CHARS: usize = 12_000;

#[derive(Clone, Debug)]
pub struct McpSpec {
    pub command: String,
    pub args: Vec<String>,
    /// Added to every exposed tool name so `--mcp-add` cannot collide with a
    /// built-in tool.
    pub prefix: String,
    /// Human label, usually the server's `serverInfo.name`.
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct Tool {
    /// Name the model sees (possibly prefixed and sanitized).
    pub name: String,
    /// Name the server knows.
    pub original: String,
    pub description: String,
    pub schema: Value,
}

pub struct CallResult {
    pub ok: bool,
    pub output: String,
}

pub struct McpClient {
    inner: tokio::sync::Mutex<Inner>,
    tools: Vec<Tool>,
    by_name: HashMap<String, String>,
    server: String,
    stderr: Arc<Mutex<VecDeque<String>>>,
}

struct Inner {
    _child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    next_id: u64,
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpClient")
            .field("server", &self.server)
            .field("tools", &self.tools.len())
            .finish()
    }
}

impl McpClient {
    pub async fn connect(spec: &McpSpec, cwd: Option<&Path>) -> Result<Self> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("cannot start MCP server {}", spec.command))?;
        let stdin = child.stdin.take().context("MCP server has no stdin")?;
        let stdout = child.stdout.take().context("MCP server has no stdout")?;
        let stderr_pipe = child.stderr.take();

        // The server logs to stderr; keep the last lines for error messages
        // without letting the pipe fill up or scribble over the TUI.
        let stderr = Arc::new(Mutex::new(VecDeque::new()));
        if let Some(pipe) = stderr_pipe {
            let log = stderr.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let clean = strip_ansi(&line);
                    if clean.trim().is_empty() {
                        continue;
                    }
                    if let Ok(mut q) = log.lock() {
                        if q.len() == 20 {
                            q.pop_front();
                        }
                        q.push_back(clean);
                    }
                }
            });
        }

        let mut inner = Inner {
            _child: child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            next_id: 0,
        };

        let init = inner
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "ollama-tui",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
                INIT_TIMEOUT,
            )
            .await
            .map_err(|e| anyhow!("MCP initialize failed: {e}{}", stderr_tail(&stderr)))?;

        let server = init["serverInfo"]["name"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(&spec.label)
            .to_string();

        inner
            .notify("notifications/initialized", json!({}))
            .await
            .map_err(|e| anyhow!("MCP handshake failed: {e}{}", stderr_tail(&stderr)))?;

        let mut raw: Vec<Value> = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..20 {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = inner
                .request("tools/list", params, LIST_TIMEOUT)
                .await
                .map_err(|e| anyhow!("MCP tools/list failed: {e}{}", stderr_tail(&stderr)))?;
            if let Some(arr) = res["tools"].as_array() {
                raw.extend(arr.iter().cloned());
            }
            cursor = res["nextCursor"].as_str().map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }

        let mut tools: Vec<Tool> = Vec::new();
        let mut by_name: HashMap<String, String> = HashMap::new();
        for t in raw {
            let Some(original) = t["name"].as_str().map(str::to_string) else {
                continue;
            };
            let base = format!("{}{}", spec.prefix, sanitize(&original));
            let mut name = base.clone();
            let mut n = 2;
            while by_name.contains_key(&name) {
                name = format!("{base}_{n}");
                n += 1;
            }
            by_name.insert(name.clone(), original.clone());
            tools.push(Tool {
                name,
                original,
                description: t["description"].as_str().unwrap_or("").to_string(),
                schema: t["inputSchema"].clone(),
            });
        }
        if tools.is_empty() {
            bail!("MCP server {} exposed no tools", spec.command);
        }

        Ok(Self {
            inner: tokio::sync::Mutex::new(inner),
            tools,
            by_name,
            server,
            stderr,
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name.clone()).collect()
    }

    pub fn definitions(&self) -> Vec<Value> {
        self.tools.iter().map(tool_definition).collect()
    }

    pub fn has_tool(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub async fn call(&self, name: &str, args: &Value) -> CallResult {
        let Some(original) = self.by_name.get(name) else {
            return CallResult {
                ok: false,
                output: format!("unknown MCP tool: {name}"),
            };
        };
        let mut inner = self.inner.lock().await;
        let res = inner
            .request(
                "tools/call",
                json!({ "name": original, "arguments": args }),
                CALL_TIMEOUT,
            )
            .await;
        let res = match res {
            Ok(v) => v,
            Err(e) => {
                return CallResult {
                    ok: false,
                    output: format!("{e}{}", stderr_tail(&self.stderr)),
                }
            }
        };

        let is_error = res["isError"].as_bool().unwrap_or(false);
        let mut parts: Vec<String> = Vec::new();
        if let Some(blocks) = res["content"].as_array() {
            for block in blocks {
                match block["type"].as_str().unwrap_or("") {
                    "text" => {
                        let text = block["text"].as_str().unwrap_or("");
                        if !text.is_empty() {
                            parts.push(text.to_string());
                        }
                    }
                    "image" => parts.push(format!(
                        "[image {} omitted]",
                        block["mimeType"].as_str().unwrap_or("image")
                    )),
                    "audio" => parts.push("[audio omitted]".to_string()),
                    "resource" => {
                        let uri = block["resource"]["uri"]
                            .as_str()
                            .or_else(|| block["resource"]["text"].as_str())
                            .unwrap_or("");
                        parts.push(format!("[resource {uri}]"));
                    }
                    _ => {}
                }
            }
        }
        if parts.is_empty() {
            parts.push(serde_json::to_string(&res).unwrap_or_default());
        }
        let output = limit_chars(&parts.join("\n"), MAX_OUTPUT_CHARS);
        CallResult {
            ok: !is_error,
            output,
        }
    }
}

impl Inner {
    async fn write(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(value)?;
        line.push(b'\n');
        self.stdin
            .write_all(&line)
            .await
            .context("cannot write to MCP server")?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        self.write(&json!({ "jsonrpc": "2.0", "method": method, "params": params }))
            .await
    }

    async fn request(&mut self, method: &str, params: Value, limit: Duration) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        let request = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });

        let work = async {
            self.write(&request).await?;
            loop {
                let Some(line) = self
                    .lines
                    .next_line()
                    .await
                    .context("cannot read MCP stdout")?
                else {
                    bail!("MCP server closed the connection");
                };
                let Ok(value) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if value.get("id").and_then(Value::as_u64) == Some(id) {
                    if let Some(err) = value.get("error") {
                        let code = err.get("code").and_then(Value::as_i64).unwrap_or(0);
                        let message = err
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown error");
                        bail!("MCP error {code}: {message}");
                    }
                    return Ok(value.get("result").cloned().unwrap_or(Value::Null));
                }
                // A request from the server (roots, sampling, ping). We support
                // none of them, but answering keeps the connection healthy.
                if value.get("id").is_some() && value.get("method").is_some() {
                    let reply =
                        json!({ "jsonrpc": "2.0", "id": value["id"].clone(), "result": Value::Null });
                    let _ = self.write(&reply).await;
                }
            }
        };

        match timeout(limit, work).await {
            Ok(result) => result,
            Err(_) => bail!("MCP {method} timed out after {}s", limit.as_secs()),
        }
    }
}

fn tool_definition(tool: &Tool) -> Value {
    let mut schema = tool.schema.clone();
    if let Some(obj) = schema.as_object_mut() {
        obj.remove("$schema");
    }
    if !schema.is_object() {
        schema = json!({ "type": "object", "properties": {} });
    }
    let description = if tool.description.trim().is_empty() {
        format!("MCP tool {}", tool.original)
    } else {
        tool.description.clone()
    };
    json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": description,
            "parameters": schema,
        }
    })
}

fn sanitize(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    out.truncate(64);
    if out.is_empty() {
        out.push_str("tool");
    }
    out
}

fn limit_chars(s: &str, max: usize) -> String {
    let total = s.chars().count();
    if total <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n… [{total} chars, {} truncated]", total - max)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if matches!(chars.peek(), Some('[')) {
                chars.next();
                for c2 in chars.by_ref() {
                    if ('@'..='~').contains(&c2) {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

fn stderr_tail(log: &Arc<Mutex<VecDeque<String>>>) -> String {
    let Ok(q) = log.lock() else {
        return String::new();
    };
    if q.is_empty() {
        return String::new();
    }
    let tail: Vec<&str> = q.iter().rev().take(5).map(String::as_str).collect();
    let tail: Vec<&str> = tail.into_iter().rev().collect();
    format!("\nserver stderr:\n{}", tail.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, schema: Value) -> Tool {
        Tool {
            name: name.into(),
            original: name.into(),
            description: String::new(),
            schema,
        }
    }

    #[test]
    fn sanitizes_names() {
        assert_eq!(sanitize("fs.read/file"), "fs_read_file");
        assert_eq!(sanitize("ok_name-2"), "ok_name-2");
        assert_eq!(sanitize(""), "tool");
        assert_eq!(sanitize(&"x".repeat(100)).len(), 64);
    }

    #[test]
    fn converts_schema_and_drops_meta() {
        let def = tool_definition(&tool(
            "fs_read_file",
            json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        ));
        assert_eq!(def["type"], "function");
        assert_eq!(def["function"]["name"], "fs_read_file");
        assert_eq!(def["function"]["description"], "MCP tool fs_read_file");
        assert_eq!(def["function"]["parameters"]["type"], "object");
        assert!(def["function"]["parameters"].get("$schema").is_none());
    }

    #[test]
    fn strips_ansi_colours() {
        assert_eq!(strip_ansi("\x1b[33mWARN\x1b[0m hi"), "WARN hi");
    }
}
