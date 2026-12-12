//! Application state and input handling. The event loop lives in `main`.

use crate::agent::{AgentEvent, TurnCfg};
use crate::context;
use crate::mcp::McpSpec;
use crate::session::{self, SessionFile};
use crate::types::Message;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

pub const HELP: &str = "\
Keys
  Enter          send
  Shift+Enter    newline (Ctrl+J also works)
  Esc            cancel the running turn / clear input
  Ctrl+C         cancel when busy, quit when idle
  Up / Down      scroll the transcript
  PgUp / PgDn    scroll a screenful
  End            jump to the newest message
  Ctrl+T         expand or collapse tool output
  Ctrl+H         show or hide the model's thinking
  Ctrl+P         compact the context into a summary
  Ctrl+S         save the session
  Ctrl+N         start a fresh session
  Ctrl+W         delete the previous word
  Ctrl+U         clear the input line

Commands
  /help                this panel
  /model [name]        switch model (no name lists installed models)
  /ctx                 context and token report
  /compact             summarize history to free context
  /tools               list the tools the model can call
  /system <text>       replace the system prompt
  /cwd [dir]           show or change the workspace tools run in
  /sessions            list saved sessions
  /save [path]         save the session
  /load [path]         load a session
  /clear               clear the transcript
  /quit                exit

While a reply is streaming, tool calls run automatically and their output is
fed back to the model until it produces a final answer.";

#[derive(Default)]
pub struct Input {
    chars: Vec<char>,
    cursor: usize,
}

impl Input {
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn take(&mut self) -> String {
        self.cursor = 0;
        self.chars.drain(..).collect()
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
    }

    pub fn insert_char(&mut self, c: char) {
        self.chars.insert(self.cursor, c);
        self.cursor += 1;
    }

    pub fn insert_str(&mut self, s: &str) {
        for c in s.chars() {
            let c = if c == '\r' { '\n' } else { c };
            self.insert_char(c);
        }
    }

    pub fn newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
        }
    }

    pub fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    pub fn backspace_word(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.backspace();
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.backspace();
        }
    }

    pub fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn right(&mut self) {
        if self.cursor < self.chars.len() {
            self.cursor += 1;
        }
    }

    pub fn home(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1] != '\n' {
            self.cursor -= 1;
        }
    }

    pub fn end(&mut self) {
        while self.cursor < self.chars.len() && self.chars[self.cursor] != '\n' {
            self.cursor += 1;
        }
    }

    pub fn chars(&self) -> &[char] {
        &self.chars
    }

}

#[derive(Debug, Clone)]
pub struct ToolLog {
    pub name: String,
    pub args: String,
    pub status: ToolStatus,
    pub output: String,
}

/// One piece of the in-flight assistant turn, kept in arrival order so text and
/// tool calls interleave on screen exactly as the model produced them.
#[derive(Debug, Clone)]
pub enum LiveBlock {
    Text(String),
    Tool(ToolLog),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ToolStatus {
    Running,
    Ok,
    Failed,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt: u64,
    pub eval: u64,
    pub total_prompt: u64,
    pub total_eval: u64,
}

pub struct AppInit {
    pub host: String,
    pub model: String,
    pub system_prompt: String,
    pub num_ctx: u32,
    pub reserve_output: u32,
    pub tools_enabled: bool,
    pub think: bool,
    pub temperature: Option<f32>,
    pub tool_root: Option<PathBuf>,
    pub allow_shell: bool,
    pub allow_web: bool,
    pub tool_defs: Vec<Value>,
    pub tool_tokens: usize,
    pub tool_names: Vec<String>,
    pub mcp: Option<McpSpec>,
    pub session_path: Option<PathBuf>,
    pub history: Vec<Message>,
}

pub struct App {
    pub host: String,
    pub model: String,
    pub base_system: String,
    pub system_prompt: String,
    pub num_ctx: u32,
    pub reserve_output: u32,
    pub tools_enabled: bool,
    pub think: bool,
    pub temperature: Option<f32>,
    pub tool_root: Option<PathBuf>,
    pub allow_shell: bool,
    pub allow_web: bool,
    pub tool_defs: Vec<Value>,
    pub tool_tokens: usize,
    pub tool_names: Vec<String>,
    pub mcp: Option<McpSpec>,

    pub history: Vec<Message>,
    pub notes: Vec<String>,
    pub live: String,
    pub live_blocks: Vec<LiveBlock>,
    pub live_thinking: String,

    pub input: Input,
    pub busy: bool,
    pub cancel: Arc<AtomicBool>,
    pub scroll: usize,
    pub auto_scroll: bool,
    pub show_tools: bool,
    pub show_thinking: bool,
    pub help_open: bool,
    pub notice: Option<(String, bool)>,
    pub stats: Stats,
    pub session_path: Option<PathBuf>,
    pub dirty: bool,
    pub quit: bool,
    pub tick: u64,
    pub started: Option<Instant>,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub enum Command {
    Send,
    Compact,
    SwitchModel(String),
    ListModels,
    Save(Option<PathBuf>),
    Quit,
}

impl App {
    pub fn new(init: AppInit) -> Self {
        Self {
            host: init.host,
            model: init.model,
            base_system: init.system_prompt.clone(),
            system_prompt: init.system_prompt,
            num_ctx: init.num_ctx,
            reserve_output: init.reserve_output,
            tools_enabled: init.tools_enabled,
            think: init.think,
            temperature: init.temperature,
            tool_root: init.tool_root,
            allow_shell: init.allow_shell,
            allow_web: init.allow_web,
            tool_defs: init.tool_defs,
            tool_tokens: init.tool_tokens,
            tool_names: init.tool_names,
            mcp: init.mcp,
            history: init.history,
            notes: Vec::new(),
            live: String::new(),
            live_blocks: Vec::new(),
            live_thinking: String::new(),
            input: Input::default(),
            busy: false,
            cancel: Arc::new(AtomicBool::new(false)),
            scroll: 0,
            auto_scroll: true,
            show_tools: false,
            show_thinking: true,
            help_open: false,
            notice: None,
            stats: Stats::default(),
            session_path: init.session_path,
            dirty: false,
            quit: false,
            tick: 0,
            started: None,
            elapsed: Duration::ZERO,
        }
    }

    pub fn tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if let Some(start) = self.started {
            self.elapsed = start.elapsed();
        }
    }

    pub fn session_name(&self) -> String {
        self.session_path
            .as_ref()
            .map(|p| session::display_name(p))
            .unwrap_or_else(|| "ephemeral".to_string())
    }

    /// Directory relative tool paths and shell commands run in.
    pub fn workspace(&self) -> PathBuf {
        self.tool_root
            .clone()
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."))
    }

    pub fn workspace_label(&self) -> String {
        let path = self.workspace();
        path.file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string())
    }

    pub fn build_messages(&self) -> Vec<Message> {
        let mut out = Vec::with_capacity(self.history.len() + 1);
        if !self.system_prompt.trim().is_empty() {
            out.push(Message::system(self.system_prompt.clone()));
        }
        out.extend(self.history.iter().cloned());
        out
    }

    pub fn estimate(&self) -> usize {
        context::estimate(&self.build_messages())
    }

    pub fn budget(&self) -> usize {
        let extra = if self.tools_enabled {
            self.tool_tokens
        } else {
            0
        };
        context::budget(self.num_ctx, self.reserve_output, extra)
    }

    pub fn turn_cfg(&self) -> TurnCfg {
        TurnCfg {
            model: self.model.clone(),
            num_ctx: self.num_ctx,
            reserve_output: self.reserve_output,
            tools: self.tools_enabled,
            think: self.think,
            temperature: self.temperature,
            allow_shell: self.allow_shell,
            allow_web: self.allow_web,
            tool_root: self.tool_root.clone(),
            tool_defs: self.tool_defs.clone(),
            tool_tokens: self.tool_tokens,
            mcp: self.mcp.clone(),
            max_rounds: 12,
        }
    }

    pub fn note(&mut self, text: impl Into<String>) {
        self.notes.push(text.into());
        if self.notes.len() > 24 {
            self.notes.remove(0);
        }
    }

    // ---------------------------------------------------------------- input

    pub fn on_event(&mut self, ev: Event) -> Vec<Command> {
        match ev {
            Event::Key(k) if k.kind != KeyEventKind::Release => self.on_key(k),
            Event::Paste(s) => {
                self.input.insert_str(&s);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> Vec<Command> {
        let mut cmds = Vec::new();
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.busy {
                    self.cancel_turn();
                } else if self.input.is_empty() {
                    cmds.push(Command::Quit);
                } else {
                    self.input.clear();
                }
            }
            KeyCode::Char('d') if ctrl => {
                if !self.busy {
                    cmds.push(Command::Quit);
                }
            }
            KeyCode::Char('j') if ctrl => self.input.newline(),
            KeyCode::Char('t') if ctrl => self.show_tools = !self.show_tools,
            KeyCode::Char('h') if ctrl => self.show_thinking = !self.show_thinking,
            KeyCode::Char('p') if ctrl => {
                if !self.busy {
                    cmds.push(Command::Compact);
                }
            }
            KeyCode::Char('s') if ctrl => cmds.push(Command::Save(None)),
            KeyCode::Char('n') if ctrl => {
                if !self.busy {
                    self.new_session();
                    self.note("started a new session");
                }
            }
            KeyCode::Char('u') if ctrl => self.input.clear(),
            KeyCode::Char('w') if ctrl => self.input.backspace_word(),
            KeyCode::Char('l') if ctrl => {
                if !self.busy {
                    self.history.clear();
                    self.notes.clear();
                }
            }
            KeyCode::Enter if shift || alt => self.input.newline(),
            KeyCode::Enter => {
                if !self.busy {
                    cmds.extend(self.submit());
                }
            }
            KeyCode::Backspace => self.input.backspace(),
            KeyCode::Delete => self.input.delete(),
            KeyCode::Left => self.input.left(),
            KeyCode::Right => self.input.right(),
            KeyCode::Home => self.input.home(),
            KeyCode::End => {
                if self.input.is_empty() {
                    self.scroll = 0;
                    self.auto_scroll = true;
                } else {
                    self.input.end();
                }
            }
            KeyCode::Up => {
                self.scroll_up(1);
            }
            KeyCode::Down => {
                self.scroll_down(1);
            }
            KeyCode::PageUp => self.scroll_up(12),
            KeyCode::PageDown => self.scroll_down(12),
            KeyCode::Esc => {
                if self.busy {
                    self.cancel_turn();
                } else if self.help_open {
                    self.help_open = false;
                } else if !self.input.is_empty() {
                    self.input.clear();
                } else {
                    self.scroll = 0;
                }
            }
            KeyCode::F(1) => self.help_open = !self.help_open,
            KeyCode::Char(c) if !ctrl && !alt => self.input.insert_char(c),
            _ => {}
        }
        cmds
    }

    fn scroll_up(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_add(n);
        self.auto_scroll = false;
    }

    fn scroll_down(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_sub(n);
        if self.scroll == 0 {
            self.auto_scroll = true;
        }
    }

    fn cancel_turn(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.notice = Some(("cancelling…".into(), false));
    }

    fn submit(&mut self) -> Vec<Command> {
        let text = self.input.take();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        if trimmed.starts_with('/') {
            return self.slash(trimmed);
        }
        self.history.push(Message::user(trimmed.to_string()));
        self.begin_turn();
        vec![Command::Send]
    }

    fn begin_turn(&mut self) {
        self.live.clear();
        self.live_blocks.clear();
        self.live_thinking.clear();
        self.live_blocks.clear();
        self.auto_scroll = true;
        self.scroll = 0;
        self.busy = true;
        self.cancel.store(false, Ordering::Relaxed);
        self.started = Some(Instant::now());
        self.elapsed = Duration::ZERO;
        self.notice = None;
        self.dirty = true;
    }

    fn slash(&mut self, text: &str) -> Vec<Command> {
        let mut parts = text.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim().to_string();

        match cmd {
            "/help" | "/?" => self.help_open = true,
            "/quit" | "/exit" | "/q" => return vec![Command::Quit],
            "/clear" => {
                if self.busy {
                    self.note("cannot clear while a turn is running");
                } else {
                    self.history.clear();
                    self.notes.clear();
                    self.live.clear();
                    self.live_thinking.clear();
                    self.live_blocks.clear();
                    self.scroll = 0;
                    self.dirty = true;
                }
            }
            "/model" => {
                if rest.is_empty() {
                    return vec![Command::ListModels];
                }
                return vec![Command::SwitchModel(rest)];
            }
            "/ctx" => {
                let est = self.estimate();
                let budget = self.budget();
                let pct = (est as f64 / budget.max(1) as f64 * 100.0).round() as usize;
                self.note(format!(
                    "context: ~{} / {} tokens ({}%), {} messages, budget {} (num_ctx {} − {} reserved)",
                    context::fmt_tokens(est),
                    context::fmt_tokens(budget),
                    pct,
                    self.history.len(),
                    context::fmt_tokens(budget),
                    self.num_ctx,
                    self.reserve_output
                ));
                if self.stats.prompt > 0 {
                    self.note(format!(
                        "last request measured by ollama: {} prompt tokens, {} generated",
                        self.stats.prompt, self.stats.eval
                    ));
                }
            }
            "/compact" => {
                if !self.busy {
                    return vec![Command::Compact];
                }
            }
            "/tools" => {
                if !self.tools_enabled {
                    self.note("tools are disabled for this session (started with --no-tools)");
                } else {
                    match &self.mcp {
                        Some(spec) => {
                            self.note(format!(
                                "{} tools from {} (~{} tokens of schema)",
                                self.tool_names.len(),
                                spec.label,
                                context::fmt_tokens(self.tool_tokens)
                            ));
                            self.note(truncate_chars(&self.tool_names.join(", "), 900));
                        }
                        None => self.note("tools: run_shell, read_file, write_file, replace_in_file, list_dir, find_files, grep, web_search, web_fetch"),
                    }
                    if !self.allow_web && self.mcp.is_none() {
                        self.note("web_search and web_fetch are disabled (--no-web)");
                    }
                    if !self.allow_shell {
                        self.note("shell and script execution tools are disabled (--no-shell)");
                    }
                }
            }
            "/system" => {
                if rest.is_empty() {
                    self.note(format!("system prompt: {}", truncate_chars(&self.system_prompt, 400)));
                } else {
                    self.base_system = rest.clone();
                    self.system_prompt = rest;
                    self.note("system prompt replaced");
                    self.dirty = true;
                }
            }
            "/cwd" => {
                if rest.is_empty() {
                    self.note(format!("workspace: {}", self.workspace().display()));
                    self.note(format!("sessions: {}", session::sessions_dir().display()));
                    match &self.session_path {
                        Some(p) => self.note(format!("session file: {}", p.display())),
                        None => self.note("session file: none yet (use /save)"),
                    }
                } else {
                    let raw = PathBuf::from(&rest);
                    let candidate = if raw.is_absolute() {
                        raw
                    } else {
                        self.workspace().join(raw)
                    };
                    match std::fs::canonicalize(&candidate) {
                        Ok(path) if path.is_dir() => {
                            self.tool_root = Some(path.clone());
                            self.system_prompt = set_working_dir(&self.system_prompt, &path);
                            self.base_system = set_working_dir(&self.base_system, &path);
                            self.dirty = true;
                            self.note(format!("workspace: {}", path.display()));
                        }
                        Ok(path) => self.note(format!("{} is not a directory", path.display())),
                        Err(e) => {
                            self.note(format!("cannot use {}: {e}", candidate.display()))
                        }
                    }
                }
            }
            "/sessions" => {
                let list = session::list();
                if list.is_empty() {
                    self.note(format!(
                        "no saved sessions in {}",
                        session::sessions_dir().display()
                    ));
                } else {
                    self.note(format!(
                        "{} saved session(s) in {}",
                        list.len(),
                        session::sessions_dir().display()
                    ));
                    for s in list.iter().take(20) {
                        let mark = if self.session_path.as_deref() == Some(s.path.as_path()) {
                            "*"
                        } else {
                            " "
                        };
                        self.note(format!(
                            "{mark} {}  {}  {} msg",
                            s.name, s.model, s.messages
                        ));
                    }
                }
            }
            "/save" => {
                let path = if rest.is_empty() {
                    None
                } else {
                    Some(session::resolve(&rest))
                };
                return vec![Command::Save(path)];
            }
            "/load" => {
                if rest.is_empty() {
                    self.note("usage: /load <name|path>");
                } else {
                    let path = session::resolve(&rest);
                    self.load_session(path);
                    return vec![Command::SwitchModel(self.model.clone())];
                }
            }
            other => self.note(format!("unknown command {other}; try /help")),
        }
        Vec::new()
    }

    // ---------------------------------------------------------------- agent

    pub fn on_agent(&mut self, ev: AgentEvent) {
        match ev {
            AgentEvent::Token(s) => {
                self.live.push_str(&s);
                if self.auto_scroll {
                    self.scroll = 0;
                }
            }
            AgentEvent::Thinking(s) => {
                self.live_thinking.push_str(&s);
            }
            AgentEvent::ToolCall { name, args } => {
                // Freeze the text streamed so far as its own block, so the tool
                // call lands after it instead of being pushed below later text.
                let text = std::mem::take(&mut self.live);
                if !text.trim().is_empty() {
                    self.live_blocks.push(LiveBlock::Text(text));
                }
                self.live_blocks.push(LiveBlock::Tool(ToolLog {
                    name,
                    args,
                    status: ToolStatus::Running,
                    output: String::new(),
                }));
            }
            AgentEvent::ToolDone { name, ok, output } => {
                let found = self.live_blocks.iter_mut().rev().find_map(|b| match b {
                    LiveBlock::Tool(t) if t.name == name && t.status == ToolStatus::Running => {
                        Some(t)
                    }
                    _ => None,
                });
                if let Some(entry) = found {
                    entry.status = if ok { ToolStatus::Ok } else { ToolStatus::Failed };
                    entry.output = output;
                }
                if self.auto_scroll {
                    self.scroll = 0;
                }
            }
            AgentEvent::Trimmed {
                removed,
                before,
                after,
            } => {
                if removed > 0 {
                    self.note(format!(
                        "context trimmed: dropped {removed} message(s), {} → {} tokens",
                        context::fmt_tokens(before),
                        context::fmt_tokens(after)
                    ));
                }
            }
            AgentEvent::Stats { prompt, eval } => {
                self.stats.prompt = prompt;
                self.stats.eval = eval;
                self.stats.total_prompt += prompt;
                self.stats.total_eval += eval;
            }
            AgentEvent::Done { messages } => {
                self.history.extend(messages);
                self.finish(0, 0);
                self.dirty = true;
            }
            AgentEvent::Compacted { summary, dropped } => {
                self.busy = false;
                self.started = None;
                if summary.is_empty() {
                    self.note("nothing to compact");
                } else {
                    self.system_prompt = format!(
                        "{}\n\n[Summary of earlier conversation]\n{}",
                        self.base_system, summary
                    );
                    let keep = 4.min(self.history.len());
                    let mut tail: Vec<Message> = self.history.split_off(self.history.len() - keep);
                    while tail.len() > 1 && tail[0].role != "user" {
                        tail.remove(0);
                    }
                    self.history = tail;
                    self.scroll = 0;
                    self.dirty = true;
                    self.note(format!("context compacted: {dropped} messages summarized"));
                }
            }
            AgentEvent::Notice(text) => {
                self.note(text);
            }
            AgentEvent::Cancelled { messages } => {
                self.history.extend(messages);
                self.finish(0, 0);
                self.note("turn cancelled");
            }
            AgentEvent::Error(e) => {
                self.finish(0, 0);
                self.notice = Some((e, true));
            }
            AgentEvent::ModelSwitched { model, num_ctx } => {
                self.model = model;
                self.num_ctx = num_ctx;
                self.note(format!(
                    "model → {} (context {})",
                    self.model,
                    context::fmt_tokens(num_ctx as usize)
                ));
                self.dirty = true;
            }
            AgentEvent::Models { list } => {
                if list.is_empty() {
                    self.note("no models installed; run `ollama pull <model>`");
                } else {
                    self.note(format!("installed models: {}", list.join(", ")));
                }
            }
        }
    }

    fn finish(&mut self, prompt: u64, eval: u64) {
        self.busy = false;
        self.live.clear();
        self.live_blocks.clear();
        self.live_thinking.clear();
        self.live_blocks.clear();
        self.started = None;
        self.cancel.store(false, Ordering::Relaxed);
        if prompt > 0 || eval > 0 {
            self.stats.prompt = prompt;
            self.stats.eval = eval;
            self.stats.total_prompt += prompt;
            self.stats.total_eval += eval;
        }
    }

    pub fn new_session(&mut self) {
        self.history.clear();
        self.notes.clear();
        self.live.clear();
        self.live_blocks.clear();
        self.live_thinking.clear();
        self.live_blocks.clear();
        self.system_prompt = self.base_system.clone();
        self.session_path = None;
        self.scroll = 0;
        self.stats = Stats::default();
        self.dirty = false;
    }

    pub fn save_session(&mut self, path: Option<PathBuf>) {
        let path = path
            .or_else(|| self.session_path.clone())
            .unwrap_or_else(|| {
                session::sessions_dir().join(format!("session-{}.json", epoch_secs()))
            });
        let file = SessionFile {
            version: session::VERSION,
            model: self.model.clone(),
            host: self.host.clone(),
            system_prompt: self.system_prompt.clone(),
            history: self.history.clone(),
            workspace: self.tool_root.as_ref().map(|p| p.display().to_string()),
        };
        match session::save(&path, &file) {
            Ok(()) => {
                self.session_path = Some(path.clone());
                self.dirty = false;
                self.note(format!("saved {}", path.display()));
            }
            Err(e) => self.notice = Some((format!("{e:#}"), true)),
        }
    }

    pub fn load_session(&mut self, path: PathBuf) {
        match session::load(&path) {
            Ok(s) => {
                self.model = s.model;
                self.base_system = s.system_prompt.clone();
                self.system_prompt = s.system_prompt;
                self.history = s.history;

                let restored = s
                    .workspace
                    .as_deref()
                    .map(PathBuf::from)
                    .filter(|p| p.is_dir());
                if restored.is_some() {
                    self.tool_root = restored.clone();
                } else if let Some(ws) = &s.workspace {
                    self.note(format!(
                        "session workspace {ws} is gone; keeping {}",
                        self.workspace().display()
                    ));
                }
                let workspace = restored.unwrap_or_else(|| self.workspace());
                self.system_prompt = set_working_dir(&self.system_prompt, &workspace);
                self.base_system = set_working_dir(&self.base_system, &workspace);

                self.session_path = Some(path.clone());
                self.scroll = 0;
                self.dirty = false;
                self.note(format!("loaded {}", path.display()));
            }
            Err(e) => self.notice = Some((format!("{e:#}"), true)),
        }
    }
}

/// Rewrite the `Working directory:` line of a system prompt in place. Prompts
/// without that line (for example a custom `--system`) are left untouched.
pub fn set_working_dir(system: &str, dir: &std::path::Path) -> String {
    let line = format!("Working directory: {}", dir.display());
    let mut out: Vec<String> = Vec::new();
    let mut replaced = false;
    for l in system.lines() {
        if !replaced && l.trim_start().starts_with("Working directory:") {
            out.push(line.clone());
            replaced = true;
        } else {
            out.push(l.to_string());
        }
    }
    if replaced {
        out.join("\n")
    } else {
        system.to_string()
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max).collect();
        format!("{head}…")
    }
}

fn epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::set_working_dir;

    #[test]
    fn rewrites_only_the_working_dir_line() {
        let prompt = "You are helpful.\n\nWorking directory: /old";
        assert_eq!(
            set_working_dir(prompt, std::path::Path::new("/new")),
            "You are helpful.\n\nWorking directory: /new"
        );
        assert_eq!(
            set_working_dir("custom prompt", std::path::Path::new("/new")),
            "custom prompt"
        );
    }
}
