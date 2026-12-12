# ollama-tui

A terminal chat client for [Ollama](https://ollama.com) written in Rust, with
**streaming replies**, **real tool calling** and **context management** that
keeps long sessions inside the model's window.

![ollama-tui](docs/screenshot.png)

```
● ollama-tui  ·  qwen3:latest  ·  session: work  ·  ctx 32.8k
▌ you
list the rust files in src and count the lines

▌ assistant
  ⚙ run_shell {"command":"find src -name '*.rs' | xargs wc -l"}
  ↳ run_shell
      cwd: /home/me/project
      exit: 0
      ...
There are 8 Rust files totalling 2,410 lines.

 ctx 3.1k/31.5k 18% ▰▰▱▱▱▱▱▱   tools on   last in 2881 out 96
❯
```

## Features

**Tool calling.** The model gets either the nine built-in tools or the tool list
of an MCP server, and drives them in a loop: stream → parse `tool_calls` →
execute → feed results back → stream again, up to 12 rounds. Tool output is
shown live and stays in the transcript.

| Tool | Purpose |
| --- | --- |
| `run_shell` | `bash -lc`, with timeout, cwd, exit code, stdout/stderr |
| `read_file` | read a file with line numbers, optionally a slice |
| `write_file` | create or overwrite, `append` supported |
| `replace_in_file` | exact search/replace, safer than rewriting a file |
| `list_dir` | directory listing with types and sizes |
| `find_files` | glob search (`src/**/*.rs`) |
| `grep` | regex search inside files, skips binaries and vendor dirs |
| `web_search` | search the web, returns titles, URLs and snippets |
| `web_fetch` | fetch a URL as readable text; renders JS with Lightpanda |

Tool paths resolve against `--tool-root` (default: current directory). Shell can
be blocked with `--no-shell`, the web tools with `--no-web`, all tools with
`--no-tools`. Blocked tools stay advertised (the model may still try them) but
return an error instead of running.

**Web tools.** `web_search` uses DuckDuckGo's HTML endpoint by default; point
`OLLAMA_TUI_SEARX` at a SearXNG base URL to use that instead. `web_fetch` tries
a plain HTTP request first and falls back to a headless browser when the page is
thin (JavaScript-rendered). The browser is [Lightpanda](https://lightpanda.io) —
a small headless browser built for agents. Install it with:

```bash
curl -fsSL https://pkg.lightpanda.io/install.sh | bash
```

It lands in `~/.local/bin`. If it lives elsewhere, set
`OLLAMA_TUI_LIGHTPANDA=/path/to/lightpanda`. Without it, `web_fetch` still works
for server-rendered pages; dynamic ones return whatever the HTTP response
contained. Use `mode: "browser"` to force rendering, or `mode: "http"` to skip
it.

**MCP tools.** `--mcp <command>` replaces the built-in tools with a
[Model Context Protocol](https://modelcontextprotocol.io) server over stdio:

```bash
ollama-tui --mcp ~/projects/private-mcp/target/release/private-mcp
```

The tool list is read at startup, so the schemas count against the context
budget; `--mcp-list` prints the names and exits. The server is started for each
turn with the current workspace as its working directory, so relative paths stay
in step with `/cwd`. `--mcp-add` keeps the built-in tools and prefixes the
server's names with `mcp_`; `--no-mcp` ignores `--mcp`, which is handy when an
alias passes one. `--no-shell` also blocks shell-like MCP tools
(`exec_run_command`, `exec_run_script`, `run_shell`). Server stderr is captured
and only surfaced when a call fails.

**Context management.**

* Every request is budgeted: `num_ctx` (read from the model's Modelfile, or
  `--num-ctx`) minus the reply reservation (`--reserve-output`, default 1024),
  minus the tool-schema tokens the prompt template injects, minus a safety
  margin.
* Token use is estimated while you type (`chars / 3.6` plus per-message
  overhead) and corrected with the real `prompt_eval_count` shown in the status
  bar after every turn.
* When history overflows, the oldest messages are dropped — preserving the
  system prompt and never separating an assistant tool call from its results.
  A single oversized paste is shrunk in place instead of failing the request.
* `/compact` (or `Ctrl+P`) summarizes the older half into a handoff note that is
  folded back into the system prompt, so the model keeps the goal, decisions and
  next step without carrying the full transcript.

**Sessions and workspace.** `--session work` keeps a JSON transcript under
`~/.local/share/ollama-tui/sessions/`; an explicit path is used as given. The
file stores the model, system prompt, history and the workspace directory.
`Ctrl+S` saves, a named session is auto-saved on quit, `/sessions` lists what is
saved, `/save [name]` writes, and `/load <name|path>` reopens one and restores
its workspace. A `--tool-root` passed at startup wins over the workspace stored
in the session; `/load` inside the app restores the session's own workspace.

The workspace is the directory relative tool paths and shell commands resolve
against. It defaults to the directory you started in; `/cwd` shows it, and
`/cwd <dir>` switches it at runtime. The system prompt's `Working directory:`
line follows, so the model and the tools never disagree about where they are.

**Streaming.** NDJSON is parsed incrementally, so text appears as the model emits
it. `Esc` cancels the running turn; partial output is kept in the transcript.

## Build and run

```bash
cd ollama-tui
cargo build --release
./target/release/ollama-tui --model qwen3:latest
```

Requires Ollama running locally (`ollama serve`). The default host is
`http://localhost:11434`; override with `--host` or `OLLAMA_HOST`.

Useful flags:

```
-m, --model <name>        model to chat with            [default: qwen3:latest]
-H, --host <url>          ollama base URL
-s, --session <name>      session file to load and keep saving
    --num-ctx <n>         override the context window
    --reserve-output <n>  tokens held back for the reply [default: 1024]
    --no-tools            disable tool calling
    --no-shell            keep tools but block run_shell
    --no-web              disable web_search and web_fetch
    --mcp <command>       MCP server whose tools replace the built-ins
    --mcp-arg <arg>       argument for the MCP command (repeatable)
    --mcp-add             keep built-ins and add the MCP tools
    --mcp-list            print the MCP tools and exit
    --no-mcp              ignore --mcp
    --think               stream thinking-model reasoning
    --system <text>       replace the built-in system prompt
    --tool-root <dir>     root for relative tool paths
    --temperature <f>     sampling temperature
-p, --print <prompt>      one-shot mode: no TUI, answer to stdout
```

`--print` is handy for scripts and for checking the tool loop:

```bash
ollama-tui -p "run git status and summarize it"
```

## Keys

| Key | Action |
| --- | --- |
| `Enter` | send |
| `Shift+Enter`, `Ctrl+J` | newline |
| `Esc` | cancel the turn / clear input |
| `Ctrl+C` | cancel when busy, quit when idle |
| `Up` / `Down`, `PgUp` / `PgDn` | scroll transcript |
| `Ctrl+T` | expand or collapse tool output |
| `Ctrl+H` | show or hide thinking |
| `Ctrl+P` | compact context |
| `Ctrl+S` | save session |
| `Ctrl+N` | new session |
| `Ctrl+U`, `Ctrl+W` | clear input, delete word |
| `F1` | help overlay |

## Commands

`/help`, `/model [name]`, `/ctx`, `/compact`, `/tools`, `/system <text>`,
`/cwd [dir]`, `/sessions`, `/save [path]`, `/load [path]`, `/clear`, `/quit`.

## Layout

```
src/
  main.rs      CLI, terminal lifecycle, event loop, command dispatch
  app.rs       app state, input editing, slash commands, agent event handling
  agent.rs     the turn loop (stream → tools → stream), compaction
  ollama.rs    HTTP client, NDJSON streaming parser
  mcp.rs       MCP stdio client: tool discovery and calls
  tools.rs     built-in tool schemas and implementations
  context.rs   token estimation and history trimming
  session.rs   JSON session persistence
  ui.rs        rendering, wrapping, scrolling, cursor placement
  types.rs     message and tool-call wire types
```

## Notes and limits

* Token counts are estimates; the status bar shows both the estimate and the
  last measured `prompt_eval_count`.
* MCP schemas are part of the prompt: a 43-tool server costs roughly 5.5k
  tokens per request, so with a small `num_ctx` prefer fewer tools or a larger
  model window.
* Tool calls run sequentially, one at a time.
* The shell tool executes with your user's permissions and no sandbox: that is
  the point of a local agent, but run `--no-shell` if you want it read-only.
* `--tool-root` is resolved to an absolute path at startup; a missing directory
  is an error rather than a surprise later.
* `web_fetch` waits up to 8s for scripts to settle and is capped at 60s; output
  is trimmed to 12k characters. `grep` stops after 300 matches or 20k files.
  Search results reflect whatever DuckDuckGo or your SearXNG instance returns.
* Thinking output is shown but not stored in history.
* Tested against Ollama 0.40 with `qwen3:latest` on CPU.

## Tests

```bash
cargo test        # context trimming, session round-trip
cargo clippy --all-targets
```
