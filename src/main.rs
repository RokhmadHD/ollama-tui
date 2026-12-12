mod agent;
mod app;
mod context;
mod mcp;
mod ollama;
mod session;
mod tools;
mod types;
mod ui;

use agent::{AgentEvent, TurnCfg};
use app::{App, AppInit, Command};
use clap::Parser;
use crossterm::event::{self, DisableBracketedPaste, EnableBracketedPaste, Event};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ollama::OllamaClient;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::sync::mpsc;

const DEFAULT_SYSTEM: &str = "\
Kamu adalah ollama-tui, asisten terminal yang berjalan di mesin milik pengguna.

- Kamu punya tool shell dan filesystem. Gunakan tool itu, jangan menebak: baca
  file sebelum mengeditnya, jalankan perintah untuk memeriksa hasil kerjamu.
- Utamakan replace_in_file untuk perubahan kecil; tulis ulang seluruh file hanya
  jika sebagian besar isinya berubah.
- Panggil satu tool dalam satu waktu, kecuali langkah berikutnya bergantung pada
  hasil sebelumnya. Jangan memanggil tool untuk informasi yang sudah kamu miliki.
- Jangan mengarang isi file, output perintah, atau URL. Jika sebuah tool gagal,
  katakan apa adanya lalu coba cara lain.
- Jawab singkat dan konkret. Markdown boleh dipakai; jaga agar blok kode tetap kecil.
- Akhiri dengan apa yang berubah dan apa yang sebaiknya dilakukan pengguna selanjutnya.
- Selalu balas dalam bahasa Indonesia, kecuali pengguna meminta bahasa lain.
  Nama tool, perintah, dan kode tetap ditulis apa adanya.";

#[derive(Parser, Debug)]
#[command(
    name = "ollama-tui",
    version,
    about = "Terminal chat for Ollama with tool calling and context management"
)]
struct Cli {
    /// Ollama host (scheme optional).
    #[arg(short = 'H', long, env = "OLLAMA_HOST", default_value = "http://localhost:11434")]
    host: String,

    /// Model to chat with.
    #[arg(short, long, default_value = "qwen3:latest")]
    model: String,

    /// Session file to load and keep saving to (a name or a path).
    #[arg(short, long)]
    session: Option<String>,

    /// Override the context window advertised by the model.
    #[arg(long)]
    num_ctx: Option<u32>,

    /// Disable tool calling for this session.
    #[arg(long)]
    no_tools: bool,

    /// Keep tool calling but block the shell tool.
    #[arg(long)]
    no_shell: bool,

    /// Disable web_search and web_fetch.
    #[arg(long)]
    no_web: bool,

    /// MCP server (stdio) whose tools replace the built-in ones.
    #[arg(long, value_name = "COMMAND")]
    mcp: Option<String>,

    /// Extra argument for the MCP server command (repeatable).
    #[arg(long = "mcp-arg", value_name = "ARG")]
    mcp_args: Vec<String>,

    /// Keep the built-in tools and add the MCP server's next to them.
    #[arg(long)]
    mcp_add: bool,

    /// Print the MCP server's tools and exit.
    #[arg(long)]
    mcp_list: bool,

    /// Ignore --mcp and use the built-in tools.
    #[arg(long)]
    no_mcp: bool,

    /// Ask thinking models to stream their reasoning.
    #[arg(long)]
    think: bool,

    /// Replace the built-in system prompt.
    #[arg(long)]
    system: Option<String>,

    /// Root directory relative tool paths resolve against.
    #[arg(long)]
    tool_root: Option<PathBuf>,

    /// Tokens held back for the reply.
    #[arg(long, default_value_t = 1024)]
    reserve_output: u32,

    /// Sampling temperature.
    #[arg(long)]
    temperature: Option<f32>,

    /// Run one prompt without the TUI and print the answer to stdout.
    #[arg(short = 'p', long)]
    print: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let client = OllamaClient::new(cli.host.clone());

    let tool_root = match cli.tool_root.clone() {
        Some(raw) => {
            let abs = std::fs::canonicalize(&raw).map_err(|e| {
                anyhow::anyhow!("--tool-root {} is not usable: {e}", raw.display())
            })?;
            anyhow::ensure!(
                abs.is_dir(),
                "--tool-root {} is not a directory",
                abs.display()
            );
            Some(abs)
        }
        None => None,
    };

    let workspace = tool_root
        .clone()
        .or_else(|| std::env::current_dir().ok());
    let system_prompt = cli.system.clone().unwrap_or_else(|| {
        let cwd = workspace
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ".".into());
        format!("{DEFAULT_SYSTEM}\n\nWorking directory: {cwd}")
    });

    let session_path = cli.session.as_deref().map(session::resolve);
    let mut boot_notice: Option<String> = None;

    let mut model = cli.model.clone();
    let mut history = Vec::new();
    let mut system = system_prompt.clone();
    let mut tool_root = tool_root;

    if let Some(path) = &session_path {
        if path.exists() {
            match session::load(path) {
                Ok(s) => {
                    model = s.model;
                    system = s.system_prompt;
                    history = s.history;
                    if tool_root.is_none() {
                        if let Some(ws) = &s.workspace {
                            let p = PathBuf::from(ws);
                            if p.is_dir() {
                                tool_root = Some(p);
                            } else {
                                boot_notice = Some(format!(
                                    "session workspace {} is gone; using the current directory",
                                    p.display()
                                ));
                            }
                        }
                    }
                }
                Err(e) => boot_notice = Some(format!("{e:#}")),
            }
        }
    }

    // Keep the prompt's working directory in step with the directory tools
    // actually use, whichever of --tool-root, the session or the cwd won.
    if let Some(root) = tool_root.clone().or_else(|| std::env::current_dir().ok()) {
        system = app::set_working_dir(&system, &root);
    }

    let mut tool_defs = if cli.no_tools {
        Vec::new()
    } else {
        tools::definitions()
    };
    let mut mcp_spec: Option<mcp::McpSpec> = None;

    if !cli.no_tools && !cli.no_mcp {
        if let Some(command) = &cli.mcp {
            let prefix = if cli.mcp_add {
                "mcp_".to_string()
            } else {
                String::new()
            };
            let draft = mcp::McpSpec {
                command: command.clone(),
                args: cli.mcp_args.clone(),
                prefix,
                label: String::new(),
            };
            let mcp_cwd = tool_root
                .clone()
                .or_else(|| std::env::current_dir().ok());
            let probe = mcp::McpClient::connect(&draft, mcp_cwd.as_deref())
                .await
                .map_err(|e| anyhow::anyhow!("MCP server: {e:#}"))?;

            if cli.mcp_list {
                println!(
                    "{} tool(s) from {}:",
                    probe.names().len(),
                    probe.server_name()
                );
                for name in probe.names() {
                    println!("{name}");
                }
                return Ok(());
            }

            let label = probe.server_name().to_string();
            let count = probe.names().len();
            let mcp_defs = probe.definitions();
            if cli.mcp_add {
                tool_defs.extend(mcp_defs);
            } else {
                tool_defs = mcp_defs;
            }
            drop(probe);

            let tokens = context::estimate_text(
                &serde_json::to_string(&tool_defs).unwrap_or_default(),
            );
            let message = format!(
                "tools: {count} from {label}, schema ~{}",
                context::fmt_tokens(tokens)
            );
            boot_notice = Some(match boot_notice.take() {
                Some(prev) => format!("{prev}; {message}"),
                None => message,
            });
            mcp_spec = Some(mcp::McpSpec { label, ..draft });
        }
    }

    let tool_names: Vec<String> = tool_defs
        .iter()
        .filter_map(|d| d["function"]["name"].as_str().map(str::to_string))
        .collect();
    let tool_tokens = if cli.no_tools {
        0
    } else {
        context::estimate_text(&serde_json::to_string(&tool_defs).unwrap_or_default())
    };

    if let Err(e) = client.list_models().await {
        boot_notice = Some(format!(
            "cannot reach Ollama at {} ({e}); start `ollama serve` and try again",
            client.base()
        ));
    }

    let num_ctx = match cli.num_ctx {
        Some(n) => n,
        None => client.context_length(&model).await.unwrap_or(8192),
    };

    if let Some(prompt) = cli.print.clone() {
        let cfg = TurnCfg {
            model: model.clone(),
            num_ctx,
            reserve_output: cli.reserve_output,
            tools: !cli.no_tools,
            think: cli.think,
            temperature: cli.temperature,
            allow_shell: !cli.no_shell,
            allow_web: !cli.no_web,
            tool_root: tool_root.clone(),
            tool_defs: tool_defs.clone(),
            tool_tokens,
            mcp: mcp_spec.clone(),
            max_rounds: 12,
        };
        return run_headless(client, cfg, system, history, prompt).await;
    }

    let mut app = App::new(AppInit {
        host: client.base().to_string(),
        model,
        system_prompt: system,
        num_ctx,
        reserve_output: cli.reserve_output,
        tools_enabled: !cli.no_tools,
        think: cli.think,
        temperature: cli.temperature,
        tool_root,
        allow_shell: !cli.no_shell,
        allow_web: !cli.no_web,
        tool_defs,
        tool_tokens,
        tool_names,
        mcp: mcp_spec,
        session_path,
        history,
    });
    if let Some(n) = boot_notice {
        app.notice = Some((n, true));
    }

    let mut terminal = setup_terminal()?;
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal();
        hook(info);
    }));

    let (input_tx, mut input_rx) = mpsc::unbounded_channel::<Event>();
    std::thread::spawn(move || {
        while let Ok(ev) = event::read() {
            if input_tx.send(ev).is_err() {
                break;
            }
        }
    });

    let (agent_tx, mut agent_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let mut ticker = tokio::time::interval(Duration::from_millis(120));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let mut redraw = true;
    loop {
        if redraw {
            terminal.draw(|f| ui::draw(f, &app))?;
        }
        redraw = false;

        tokio::select! {
            maybe = input_rx.recv() => {
                if let Some(ev) = maybe {
                    for cmd in app.on_event(ev) {
                        handle_command(cmd, &mut app, &client, &agent_tx).await;
                    }
                    redraw = true;
                }
            }
            maybe = agent_rx.recv() => {
                if let Some(ev) = maybe {
                    app.on_agent(ev);
                    redraw = true;
                }
            }
            _ = ticker.tick() => {
                app.tick();
                // The spinner only needs frames while a turn is running.
                redraw = app.busy;
            }
        }

        if app.quit {
            if app.dirty {
                if let Some(path) = app.session_path.clone() {
                    app.save_session(Some(path));
                }
            }
            break;
        }
    }

    restore_terminal();
    Ok(())
}

async fn handle_command(
    cmd: Command,
    app: &mut App,
    client: &OllamaClient,
    tx: &mpsc::UnboundedSender<AgentEvent>,
) {
    match cmd {
        Command::Send => {
            let messages = app.build_messages();
            let cfg: TurnCfg = app.turn_cfg();
            let client = client.clone();
            let tx = tx.clone();
            let cancel = app.cancel.clone();
            tokio::spawn(async move {
                if let Err(e) = agent::run_turn(client, cfg, messages, tx.clone(), cancel).await {
                    let _ = tx.send(AgentEvent::Error(format!("{e:#}")));
                }
            });
        }
        Command::Compact => {
            if app.history.len() < 2 {
                app.note("nothing to compact yet");
                return;
            }
            app.busy = true;
            app.started = Some(std::time::Instant::now());
            app.cancel.store(false, Ordering::Relaxed);
            let messages = app.build_messages();
            let cfg = app.turn_cfg();
            let client = client.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Err(e) = agent::run_compact(client, cfg, messages, tx.clone()).await {
                    let _ = tx.send(AgentEvent::Error(format!("{e:#}")));
                }
            });
        }
        Command::SwitchModel(model) => {
            let client = client.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Err(e) = agent::switch_model(client, model, tx.clone()).await {
                    let _ = tx.send(AgentEvent::Error(format!("{e:#}")));
                }
            });
        }
        Command::ListModels => {
            let client = client.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Err(e) = agent::list_models(client, tx.clone()).await {
                    let _ = tx.send(AgentEvent::Error(format!("{e:#}")));
                }
            });
        }
        Command::Save(path) => app.save_session(path),
        Command::Quit => app.quit = true,
    }
}

async fn run_headless(
    client: OllamaClient,
    cfg: TurnCfg,
    system: String,
    history: Vec<types::Message>,
    prompt: String,
) -> anyhow::Result<()> {
    use std::io::Write as _;

    let mut messages = Vec::new();
    if !system.trim().is_empty() {
        messages.push(types::Message::system(system));
    }
    messages.extend(history);
    messages.push(types::Message::user(prompt));

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cfg2 = cfg.clone();
    let handle = tokio::spawn(async move { agent::run_turn(client, cfg2, messages, tx, cancel).await });

    let mut failed = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::Token(s) => {
                print!("{s}");
                let _ = io::stdout().flush();
            }
            AgentEvent::Thinking(_) => {}
            AgentEvent::ToolCall { name, args } => {
                eprintln!("[tool] {name} {}", truncate_for_log(&args, 160));
            }
            AgentEvent::ToolDone { name, ok, output } => {
                let first = output.lines().next().unwrap_or("");
                eprintln!(
                    "[{}] {name} · {}",
                    if ok { " ok " } else { "fail" },
                    truncate_for_log(first, 110)
                );
            }
            AgentEvent::Trimmed {
                removed,
                before,
                after,
            } => eprintln!(
                "[ctx] dropped {removed} message(s), {} → {} tokens",
                context::fmt_tokens(before),
                context::fmt_tokens(after)
            ),
            AgentEvent::Stats { prompt, eval } => {
                eprintln!("[tokens] prompt {prompt}, generated {eval}")
            }
            AgentEvent::Error(e) => {
                eprintln!("[error] {e}");
                failed = true;
            }
            _ => {}
        }
    }

    if let Ok(Err(e)) = handle.await {
        eprintln!("[error] {e:#}");
        failed = true;
    }
    println!();
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

fn truncate_for_log(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max).collect::<String>())
    }
}

fn setup_terminal() -> anyhow::Result<Terminal<CrosstermBackend<Stdout>>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)?;
    let terminal = Terminal::new(CrosstermBackend::new(stdout))?;
    Ok(terminal)
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableBracketedPaste);
}
