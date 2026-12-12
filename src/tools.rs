//! Built-in tool implementations exposed to the model through Ollama's
//! `tools` parameter.

use regex::Regex;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;

const MAX_OUTPUT_CHARS: usize = 12_000;

#[derive(Debug, Clone)]
pub struct ToolCfg {
    pub allow_shell: bool,
    pub allow_web: bool,
    pub root: Option<PathBuf>,
    pub shell_timeout: u64,
}

pub struct ToolOutcome {
    pub ok: bool,
    pub output: String,
}

fn ok(output: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        ok: true,
        output: output.into(),
    }
}

fn err(output: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        ok: false,
        output: output.into(),
    }
}

/// OpenAI-style schemas for the built-in tools.
pub fn definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Run a shell command with bash and return its exit code, stdout and stderr. Use this for any system, build, git or search task.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Command line to execute with bash -lc." },
                        "cwd": { "type": "string", "description": "Working directory. Defaults to the session tool root." },
                        "timeout_secs": { "type": "integer", "description": "Hard timeout in seconds (default 120, max 600)." }
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file, with 1-based line numbers, optionally a slice of it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path, absolute or relative to the tool root." },
                        "start_line": { "type": "integer", "description": "First line to return (1-based). Default 1." },
                        "max_lines": { "type": "integer", "description": "Maximum number of lines to return. Default 200, max 2000." }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a text file, creating parent directories as needed. Set append to true to add to the end instead.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path." },
                        "content": { "type": "string", "description": "Full file content to write." },
                        "append": { "type": "boolean", "description": "Append instead of overwriting. Default false." }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "replace_in_file",
                "description": "Replace an exact text fragment inside a file. Use for surgical edits instead of rewriting the whole file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path." },
                        "old": { "type": "string", "description": "Exact text to find." },
                        "new": { "type": "string", "description": "Replacement text." },
                        "all": { "type": "boolean", "description": "Replace every occurrence. Default false (first only)." }
                    },
                    "required": ["path", "old", "new"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List the entries of a directory with type and size.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Directory path. Defaults to the tool root." }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "find_files",
                "description": "Find files by glob pattern below a directory. Example patterns: 'src/**/*.rs', '*.toml', '**/*test*'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Glob pattern." },
                        "dir": { "type": "string", "description": "Directory to search. Defaults to the tool root." },
                        "max_results": { "type": "integer", "description": "Maximum matches. Default 100, max 500." }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web and return titles, URLs and snippets. Use it for current information, library docs, error messages or anything that is not on disk. Follow up with web_fetch to read a promising result.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query, plain words work best." },
                        "max_results": { "type": "integer", "description": "Maximum results. Default 6, max 15." }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch a URL and return its readable text. Uses a fast HTTP client and, when JavaScript rendering is needed, the Lightpanda headless browser if it is installed. Prefer this over run_shell + curl.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Absolute http(s) URL." },
                        "max_chars": { "type": "integer", "description": "Limit on returned characters. Default 8000, max 12000." },
                        "mode": { "type": "string", "enum": ["auto", "http", "browser"], "description": "auto tries HTTP then falls back to the browser; browser forces headless rendering." }
                    },
                    "required": ["url"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search file contents with a regular expression, like ripgrep. Skips binaries and common build and vendor directories. Use it to find where a symbol, string or error message appears.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Regex in Rust syntax." },
                        "path": { "type": "string", "description": "File or directory. Defaults to the tool root." },
                        "glob": { "type": "string", "description": "Only search files matching this glob, for example '*.rs' or '*.toml'." },
                        "ignore_case": { "type": "boolean", "description": "Case-insensitive match. Default false." },
                        "max_results": { "type": "integer", "description": "Maximum matching lines. Default 80, max 300." }
                    },
                    "required": ["pattern"]
                }
            }
        }),
    ]
}

pub async fn execute(name: &str, args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let out = match name {
        "run_shell" => run_shell(args, cfg).await,
        "read_file" => read_file(args, cfg).await,
        "write_file" => write_file(args, cfg).await,
        "replace_in_file" => replace_in_file(args, cfg).await,
        "list_dir" => list_dir(args, cfg).await,
        "find_files" => find_files(args, cfg).await,
        "web_search" => web_search(args, cfg).await,
        "web_fetch" => web_fetch(args, cfg).await,
        "grep" => grep_files(args, cfg).await,
        other => err(format!("unknown tool: {other}")),
    };
    ToolOutcome {
        ok: out.ok,
        output: truncate(&out.output, MAX_OUTPUT_CHARS),
    }
}

fn truncate(s: &str, max: usize) -> String {
    let total = s.chars().count();
    if total <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n… [{total} chars total, {} truncated]", total - max)
}

fn resolve(cfg: &ToolCfg, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    match &cfg.root {
        Some(root) => root.join(p),
        None => std::env::current_dir().unwrap_or_default().join(p),
    }
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str())
}

fn arg_u64(args: &Value, key: &str) -> Option<u64> {
    args.get(key).and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
    })
}

fn arg_bool(args: &Value, key: &str) -> bool {
    match args.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s == "true",
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0) > 0,
        _ => false,
    }
}

async fn run_shell(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    if !cfg.allow_shell {
        return err("run_shell is disabled for this session (started with --no-shell)");
    }
    let Some(command) = arg_str(args, "command") else {
        return err("missing required argument: command");
    };
    let cwd = arg_str(args, "cwd")
        .map(|c| resolve(cfg, c))
        .or_else(|| cfg.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let timeout = arg_u64(args, "timeout_secs")
        .unwrap_or(cfg.shell_timeout)
        .clamp(1, 600);

    let mut cmd = tokio::process::Command::new("bash");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    match tokio::time::timeout(Duration::from_secs(timeout), cmd.output()).await {
        Ok(Ok(out)) => {
            let code = out.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let mut s = format!("cwd: {}\nexit: {code}\n", cwd.display());
            if !stdout.is_empty() {
                s.push_str("--- stdout ---\n");
                s.push_str(stdout.trim_end());
                s.push('\n');
            }
            if !stderr.is_empty() {
                s.push_str("--- stderr ---\n");
                s.push_str(stderr.trim_end());
                s.push('\n');
            }
            if stdout.is_empty() && stderr.is_empty() {
                s.push_str("(no output)");
            }
            ToolOutcome { ok: code == 0, output: s }
        }
        Ok(Err(e)) => err(format!("failed to spawn shell: {e}")),
        Err(_) => err(format!("command timed out after {timeout}s: {command}")),
    }
}

async fn read_file(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let Some(raw) = arg_str(args, "path") else {
        return err("missing required argument: path");
    };
    let path = resolve(cfg, raw);
    let start = arg_u64(args, "start_line").unwrap_or(1).max(1) as usize;
    let max_lines = arg_u64(args, "max_lines").unwrap_or(200).clamp(1, 2000) as usize;

    let text = match tokio::fs::read_to_string(&path).await {
        Ok(t) => t,
        Err(e) => return err(format!("cannot read {}: {e}", path.display())),
    };
    let total_lines = text.lines().count();
    if start > total_lines {
        return err(format!(
            "start_line {start} is past the end ({} has {total_lines} lines)",
            path.display()
        ));
    }

    let end = (start + max_lines - 1).min(total_lines);
    let width = total_lines.to_string().len();
    let mut out = format!(
        "{} ({} lines total, showing {}-{})\n",
        path.display(),
        total_lines,
        start,
        end
    );
    for (i, line) in text
        .lines()
        .enumerate()
        .skip(start - 1)
        .take(max_lines)
    {
        out.push_str(&format!("{:>width$} | {}\n", i + 1, line, width = width));
    }
    if end < total_lines {
        out.push_str(&format!("… {} more lines\n", total_lines - end));
    }
    ok(out)
}

async fn write_file(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let Some(raw) = arg_str(args, "path") else {
        return err("missing required argument: path");
    };
    let Some(content) = arg_str(args, "content") else {
        return err("missing required argument: content");
    };
    let path = resolve(cfg, raw);
    let append = arg_bool(args, "append");

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = tokio::fs::create_dir_all(parent).await {
                return err(format!("cannot create {}: {e}", parent.display()));
            }
        }
    }

    let bytes = content.len();
    let res = if append {
        use tokio::io::AsyncWriteExt;
        match tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
        {
            Ok(mut f) => f.write_all(content.as_bytes()).await,
            Err(e) => Err(e),
        }
    } else {
        tokio::fs::write(&path, content).await
    };
    match res {
        Ok(()) => ok(format!(
            "{} {bytes} bytes to {}",
            if append { "appended" } else { "wrote" },
            path.display()
        )),
        Err(e) => err(format!("cannot write {}: {e}", path.display())),
    }
}

async fn replace_in_file(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let (Some(raw), Some(old), Some(new)) = (
        arg_str(args, "path"),
        arg_str(args, "old"),
        arg_str(args, "new"),
    ) else {
        return err("missing required argument: path, old, new");
    };
    if old.is_empty() {
        return err("'old' must not be empty");
    }
    let path = resolve(cfg, raw);
    let text = match tokio::fs::read_to_string(&path).await {
        Ok(t) => t,
        Err(e) => return err(format!("cannot read {}: {e}", path.display())),
    };
    let count = text.matches(old).count();
    if count == 0 {
        return err(format!("no exact match for 'old' in {}", path.display()));
    }
    let all = arg_bool(args, "all");
    let replaced = if all {
        text.replace(old, new)
    } else {
        text.replacen(old, new, 1)
    };
    let changed = if all { count } else { 1 };
    match tokio::fs::write(&path, replaced).await {
        Ok(()) => ok(format!(
            "replaced {changed} occurrence(s) in {} ({} matched)",
            path.display(),
            count
        )),
        Err(e) => err(format!("cannot write {}: {e}", path.display())),
    }
}

async fn list_dir(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let path = arg_str(args, "path")
        .map(|p| resolve(cfg, p))
        .or_else(|| cfg.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());

    let mut rd = match tokio::fs::read_dir(&path).await {
        Ok(rd) => rd,
        Err(e) => return err(format!("cannot list {}: {e}", path.display())),
    };

    let mut entries: Vec<(bool, u64, String)> = Vec::new();
    while let Ok(Some(entry)) = rd.next_entry().await {
        let meta = entry.metadata().await.ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let name = entry.file_name().to_string_lossy().to_string();
        entries.push((is_dir, size, name));
    }
    entries.sort_by(|a, b| b.0.cmp(&a.0).then(a.2.cmp(&b.2)));

    let mut out = format!("{} ({} entries)\n", path.display(), entries.len());
    for (is_dir, size, name) in entries.iter().take(500) {
        if *is_dir {
            out.push_str(&format!("d          {name}/\n"));
        } else {
            out.push_str(&format!("f {:>9}  {name}\n", human_size(*size)));
        }
    }
    if entries.len() > 500 {
        out.push_str(&format!("… {} more entries\n", entries.len() - 500));
    }
    ok(out)
}

fn human_size(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "K", "M", "G"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n}B")
    } else {
        format!("{v:.1}{}", UNITS[i])
    }
}

async fn find_files(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let Some(pattern) = arg_str(args, "pattern") else {
        return err("missing required argument: pattern");
    };
    let dir = arg_str(args, "dir")
        .map(|d| resolve(cfg, d))
        .or_else(|| cfg.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let max = arg_u64(args, "max_results").unwrap_or(100).clamp(1, 500) as usize;

    let mut pat = pattern.to_string();
    if !pat.contains('*') && !pat.contains('?') && !pat.contains('[') {
        pat = format!("**/*{pat}*");
    }
    let full = dir.join(&pat).to_string_lossy().to_string();

    let dir_display = dir.clone();
    let scanned = tokio::task::spawn_blocking(move || {
        let mut hits: Vec<String> = Vec::new();
        let options = glob::MatchOptions {
            case_sensitive: true,
            require_literal_separator: false,
            require_literal_leading_dot: false,
        };
        if let Ok(paths) = glob::glob_with(&full, options) {
            for p in paths.flatten() {
                if hits.len() >= max {
                    break;
                }
                let label = p
                    .strip_prefix(&dir_display)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .to_string();
                hits.push(label);
            }
        }
        hits
    })
    .await;

    match scanned {
        Ok(hits) if hits.is_empty() => ok(format!("no files matched {pattern} in {}", dir.display())),
        Ok(hits) => {
            let mut out = format!("{} match(es) for {pattern} in {}\n", hits.len(), dir.display());
            for h in hits {
                out.push_str(&h);
                out.push('\n');
            }
            ok(out)
        }
        Err(e) => err(format!("search failed: {e}")),
    }
}

// ---------------------------------------------------------------- web tools

#[derive(Debug)]
struct SearchHit {
    title: String,
    url: String,
    snippet: String,
}

fn web_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::limited(10))
            .user_agent(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 \
                 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            )
            .build()
            .unwrap_or_default()
    })
}

async fn web_search(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    if !cfg.allow_web {
        return err("web tools are disabled for this session (--no-web)");
    }
    let Some(query) = arg_str(args, "query") else {
        return err("missing required argument: query");
    };
    let max = arg_u64(args, "max_results").unwrap_or(6).clamp(1, 15) as usize;

    let hits = match search_searx(query, max).await {
        Some(Ok(hits)) if !hits.is_empty() => hits,
        _ => match search_ddg(query, max).await {
            Ok(hits) => hits,
            Err(e) => return err(format!("search failed: {e}")),
        },
    };

    if hits.is_empty() {
        return ok(format!("no results for {query:?}"));
    }
    let mut out = format!("{} result(s) for {query:?}\n", hits.len());
    for (i, h) in hits.iter().enumerate() {
        out.push_str(&format!(
            "\n{}. {}\n   {}\n   {}\n",
            i + 1,
            h.title,
            h.url,
            h.snippet
        ));
    }
    ok(out)
}

/// Optional JSON backend: point `OLLAMA_TUI_SEARX` at a SearXNG instance.
async fn search_searx(query: &str, max: usize) -> Option<Result<Vec<SearchHit>, String>> {
    let base = std::env::var("OLLAMA_TUI_SEARX").ok()?;
    let base = base.trim_end_matches('/').to_string();
    let url = format!("{base}/search");
    let resp = match web_client()
        .get(&url)
        .query(&[("q", query), ("format", "json")])
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return Some(Err(format!("searx unreachable: {e}"))),
    };
    if !resp.status().is_success() {
        return Some(Err(format!("searx HTTP {}", resp.status())));
    }
    let v: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => return Some(Err(format!("searx returned invalid JSON: {e}"))),
    };

    let mut hits = Vec::new();
    if let Some(arr) = v["results"].as_array() {
        for r in arr.iter().take(max) {
            let url = r["url"].as_str().unwrap_or_default();
            if url.is_empty() {
                continue;
            }
            hits.push(SearchHit {
                title: clean_text(r["title"].as_str().unwrap_or_default()),
                url: url.to_string(),
                snippet: clean_text(r["content"].as_str().unwrap_or_default()),
            });
        }
    }
    Some(Ok(hits))
}

async fn search_ddg(query: &str, max: usize) -> Result<Vec<SearchHit>, String> {
    let resp = web_client()
        .get("https://html.duckduckgo.com/html/")
        .query(&[("q", query)])
        .send()
        .await
        .map_err(|e| format!("{e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "DuckDuckGo returned HTTP {} (set OLLAMA_TUI_SEARX to use a SearXNG instance)",
            resp.status()
        ));
    }
    let html = resp.text().await.map_err(|e| format!("{e}"))?;
    Ok(parse_ddg(&html, max))
}

fn parse_ddg(html: &str, max: usize) -> Vec<SearchHit> {
    let title_re = Regex::new(r#"(?s)class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>"#).unwrap();
    let snippet_re = Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</a>"#).unwrap();

    let titles: Vec<(String, String)> = title_re
        .captures_iter(html)
        .map(|c| (clean_text(&c[2]), decode_ddg_url(&c[1])))
        .collect();
    let snippets: Vec<String> = snippet_re
        .captures_iter(html)
        .map(|c| clean_text(&c[1]))
        .collect();

    titles
        .into_iter()
        .take(max)
        .enumerate()
        .map(|(i, (title, url))| SearchHit {
            title,
            url,
            snippet: snippets.get(i).cloned().unwrap_or_default(),
        })
        .collect()
}

fn decode_ddg_url(href: &str) -> String {
    let href = decode_entities(href);
    if let Some(pos) = href.find("uddg=") {
        let rest = &href[pos + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return percent_decode(&rest[..end]);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return format!("https://{rest}");
    }
    href
}

struct FetchedPage {
    title: String,
    text: String,
}

async fn web_fetch(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    if !cfg.allow_web {
        return err("web tools are disabled for this session (--no-web)");
    }
    let Some(raw) = arg_str(args, "url") else {
        return err("missing required argument: url");
    };
    let url = raw.trim();
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return err("url must start with http:// or https://");
    }
    let max = arg_u64(args, "max_chars").unwrap_or(8000).clamp(500, 12_000) as usize;
    let mode = arg_str(args, "mode").unwrap_or("auto");

    if mode == "browser" {
        return match fetch_browser(url, max).await {
            Ok(text) => ok(text),
            Err(e) => err(format!("browser fetch failed: {e}")),
        };
    }

    match fetch_http(url, max).await {
        Ok(page) => {
            let rich = page.text.chars().count() >= 400;
            if rich || mode == "http" || lightpanda_bin().is_none() {
                return ok(render_page(&page.title, url, &page.text));
            }
            // Thin page: probably rendered by JavaScript. Try the browser.
            match fetch_browser(url, max).await {
                Ok(text) => ok(text),
                Err(_) => ok(render_page(&page.title, url, &page.text)),
            }
        }
        Err(e) => match fetch_browser(url, max).await {
            Ok(text) => ok(text),
            Err(_) => err(format!("fetch failed: {e}")),
        },
    }
}

async fn fetch_http(url: &str, max: usize) -> Result<FetchedPage, String> {
    let resp = web_client().get(url).send().await.map_err(|e| format!("{e}"))?;
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    let body = resp.text().await.map_err(|e| format!("{e}"))?;
    if !status.is_success() {
        return Err(format!("HTTP {status} for {url}"));
    }

    let (title, text) = if ctype.contains("html") || ctype.is_empty() {
        (extract_title(&body), html_to_text(&body))
    } else if ctype.contains("json") || ctype.starts_with("text/") {
        (String::new(), body)
    } else {
        return Err(format!("unsupported content type: {ctype}"));
    };

    if text.trim().is_empty() {
        return Err(format!("page at {url} had no readable text"));
    }
    Ok(FetchedPage {
        title,
        text: limit_chars(&text, max),
    })
}

fn render_page(title: &str, url: &str, text: &str) -> String {
    if title.is_empty() {
        format!("source: {url}\n\n{text}")
    } else {
        format!("# {title}\nsource: {url}\n\n{text}")
    }
}

fn lightpanda_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("OLLAMA_TUI_LIGHTPANDA") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join("lightpanda");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

async fn fetch_browser(url: &str, max: usize) -> Result<String, String> {
    let Some(bin) = lightpanda_bin() else {
        return Err(
            "lightpanda is not installed (put it on PATH or set OLLAMA_TUI_LIGHTPANDA)".into(),
        );
    };
    // Dumping the DOM (instead of markdown) skips the "server sent markdown"
    // shortcut and gives us the page after scripts have run. The HTML is much
    // larger than the text we keep, hence the generous byte cap.
    let dump_bytes = max.saturating_mul(4).clamp(40_000, 400_000);
    let mut cmd = tokio::process::Command::new(bin);
    cmd.arg("fetch")
        .arg("--dump")
        .arg("html")
        .arg("--dump-max-bytes")
        .arg(dump_bytes.to_string())
        .arg("--wait-ms")
        .arg("8000")
        .arg("--log-level")
        .arg("error")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let out = tokio::time::timeout(Duration::from_secs(60), cmd.output())
        .await
        .map_err(|_| "lightpanda timed out after 60s".to_string())?
        .map_err(|e| format!("cannot run lightpanda: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let first = stderr.lines().next().unwrap_or("").trim();
        return Err(format!(
            "lightpanda exited {}: {first}",
            out.status.code().unwrap_or(-1)
        ));
    }

    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        return Err("lightpanda returned no content".into());
    }
    Ok(format!("# {url}\n\n{}", limit_chars(&text, max)))
}

// ------------------------------------------------------------------- grep

async fn grep_files(args: &Value, cfg: &ToolCfg) -> ToolOutcome {
    let Some(pattern) = arg_str(args, "pattern") else {
        return err("missing required argument: pattern");
    };
    let re = match regex::RegexBuilder::new(pattern)
        .case_insensitive(arg_bool(args, "ignore_case"))
        .build()
    {
        Ok(re) => re,
        Err(e) => return err(format!("invalid regex: {e}")),
    };
    let root = arg_str(args, "path")
        .map(|p| resolve(cfg, p))
        .or_else(|| cfg.root.clone())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let glob_pat = arg_str(args, "glob").map(str::to_string);
    let max = arg_u64(args, "max_results").unwrap_or(80).clamp(1, 300) as usize;

    let root_display = root.clone();
    let task = tokio::task::spawn_blocking(move || {
        grep_walk(&root, &re, glob_pat.as_deref(), max)
    })
    .await;

    match task {
        Ok(Ok(out)) => ok(format!("searching {}\n{out}", root_display.display())),
        Ok(Err(e)) => err(e),
        Err(e) => err(format!("search failed: {e}")),
    }
}

fn grep_walk(
    root: &Path,
    re: &Regex,
    glob_pat: Option<&str>,
    max: usize,
) -> Result<String, String> {
    let pattern = match glob_pat {
        Some(g) => Some(glob::Pattern::new(g).map_err(|e| format!("invalid glob: {e}"))?),
        None => None,
    };

    const SKIP_DIRS: [&str; 9] = [
        ".git",
        "node_modules",
        "target",
        ".venv",
        "venv",
        "dist",
        "build",
        ".next",
        ".cache",
    ];

    let mut hits: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    let mut truncated = false;
    let mut stack = vec![root.to_path_buf()];
    let mut files_read = 0usize;

    'walk: while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };

            if meta.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !meta.is_file() || meta.len() > 2_000_000 {
                continue;
            }
            if let Some(p) = &pattern {
                if !p.matches_path(&path) {
                    continue;
                }
            }
            scanned += 1;
            if scanned > 20_000 {
                truncated = true;
                break 'walk;
            }

            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if bytes.iter().take(1024).any(|&b| b == 0) {
                continue; // binary
            }
            files_read += 1;
            let text = String::from_utf8_lossy(&bytes);
            let rel = path.strip_prefix(root).unwrap_or(&path).display().to_string();

            for (i, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    hits.push(format!(
                        "{rel}:{}: {}",
                        i + 1,
                        limit_chars(line.trim(), 240)
                    ));
                    if hits.len() >= max {
                        truncated = true;
                        break 'walk;
                    }
                }
            }
        }
    }

    if hits.is_empty() {
        return Ok(format!(
            "no matches in {files_read} files searched ({} scanned)",
            scanned
        ));
    }
    let mut out = format!(
        "{} match(es) in {files_read} files searched ({} scanned)\n",
        hits.len(),
        scanned
    );
    out.push_str(&hits.join("\n"));
    if truncated {
        out.push_str("\n… stopped early; narrow the path, add a glob, or lower max_results");
    }
    Ok(out)
}

// ------------------------------------------------------------- text helpers

fn strip_tags(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<[^>]*>").unwrap());
    re.replace_all(s, "").to_string()
}

fn clean_text(s: &str) -> String {
    let decoded = decode_entities(&strip_tags(s));
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_title(html: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title>").unwrap());
    re.captures(html)
        .map(|c| clean_text(&c[1]))
        .unwrap_or_default()
}

fn html_to_text(html: &str) -> String {
    static REMOVE: OnceLock<Regex> = OnceLock::new();
    static BREAK: OnceLock<Regex> = OnceLock::new();

    let remove = REMOVE.get_or_init(|| {
        Regex::new(r"(?is)<script\b.*?</script>|<style\b.*?</style>|<noscript\b.*?</noscript>|<svg\b.*?</svg>|<head\b.*?</head>|<!--.*?-->").unwrap()
    });
    let breaky = BREAK.get_or_init(|| {
        Regex::new(r"(?i)</?(p|div|br|li|tr|h[1-6]|section|article|header|footer|nav|table|ul|ol|pre|blockquote|hr|form|figure)\b[^>]*>").unwrap()
    });

    let without_scripts = remove.replace_all(html, " ");
    let with_breaks = breaky.replace_all(&without_scripts, "\n");
    let text = decode_entities(&strip_tags(&with_breaks));
    normalize_ws(&text)
}

fn normalize_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_blank = true;
    for line in s.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() {
            if !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
        } else {
            out.push_str(&l);
            out.push('\n');
            prev_blank = false;
        }
    }
    out.trim().to_string()
}

fn limit_chars(s: &str, max: usize) -> String {
    let total = s.chars().count();
    if total <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n… [{total} chars, {} truncated]", total - max)
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    html_escape::decode_html_entities(s).to_string()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push(hi * 16 + lo);
                    i += 3;
                    continue;
                }
                out.push(b'%');
                i += 1;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod web_tests {
    use super::*;

    #[test]
    fn decodes_ddg_redirect() {
        let href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=x";
        assert_eq!(decode_ddg_url(href), "https://example.com/a?b=1");
    }

    #[test]
    fn parses_ddg_results() {
        let html = r##"
        <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F&amp;rut=1">A &amp; B</a>
        <a class="result__snippet" href="#">First <b>snippet</b> here</a>
        <a rel="nofollow" class="result__a" href="https://b.example/">Second</a>
        <a class="result__snippet" href="#">Second snippet</a>
        "##;
        let hits = parse_ddg(html, 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].url, "https://a.example/");
        assert_eq!(hits[0].title, "A & B");
        assert_eq!(hits[0].snippet, "First snippet here");
        assert_eq!(hits[1].url, "https://b.example/");
    }

    #[test]
    fn strips_html() {
        let html = r#"
        <html><head><title>Hi &amp; bye</title><style>p{}</style></head>
        <body><script>alert(1)</script>
        <h1>Title</h1><p>One <b>two</b> three.</p>
        <p>Caf&eacute; &#8212; ok</p></body></html>
        "#;
        assert_eq!(extract_title(html), "Hi & bye");
        let text = html_to_text(html);
        assert!(text.contains("Title"));
        assert!(text.contains("One two three."));
        assert!(!text.contains("alert"));
        assert!(!text.contains("p{}"));
        assert!(text.contains("Café — ok"));
    }

    #[test]
    fn decodes_entities_and_percent() {
        assert_eq!(decode_entities("a &lt; b &amp;&amp; c &#65;"), "a < b && c A");
        assert_eq!(percent_decode("a%20b%2Fc+d"), "a b/c d");
    }
}
