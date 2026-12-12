//! Session persistence: plain JSON so a transcript can be inspected, diffed or
//! carried between machines.

use crate::types::Message;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionFile {
    #[serde(default = "default_version")]
    pub version: u32,
    pub model: String,
    pub host: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub history: Vec<Message>,
    /// Absolute directory relative tool paths resolve against. Absent in files
    /// written before this field existed, and in sessions that never set one.
    #[serde(default)]
    pub workspace: Option<String>,
}

pub struct Summary {
    pub path: PathBuf,
    pub name: String,
    pub model: String,
    pub messages: usize,
    pub modified: Option<std::time::SystemTime>,
}

fn default_version() -> u32 {
    VERSION
}

pub fn sessions_dir() -> PathBuf {
    let base = dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("ollama-tui").join("sessions")
}

/// Accept either a bare session name (`work`) or an explicit file path.
pub fn resolve(name: &str) -> PathBuf {
    let p = Path::new(name);
    if p.components().count() > 1 || p.extension().is_some() {
        p.to_path_buf()
    } else {
        sessions_dir().join(format!("{name}.json"))
    }
}

pub fn save(path: &Path, session: &SessionFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(session)?;
    std::fs::write(path, json).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}

pub fn load(path: &Path) -> Result<SessionFile> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let session: SessionFile = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a valid session file", path.display()))?;
    Ok(session)
}

pub fn display_name(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}

/// Saved sessions, newest first. Unreadable or invalid files are skipped.
pub fn list() -> Vec<Summary> {
    let dir = sessions_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(s) = load(&path) else {
            continue;
        };
        out.push(Summary {
            name: display_name(&path),
            model: s.model,
            messages: s.history.len(),
            modified: entry.metadata().ok().and_then(|m| m.modified().ok()),
            path,
        });
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.modified));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Message;

    #[test]
    fn round_trips_a_session() {
        let dir = std::env::temp_dir().join(format!("ollama-tui-test-{}", std::process::id()));
        let path = dir.join("t.json");
        let mut file = SessionFile {
            version: VERSION,
            model: "qwen3:latest".into(),
            host: "http://localhost:11434".into(),
            system_prompt: "be terse".into(),
            history: Vec::new(),
            workspace: Some("/tmp/project".into()),
        };
        file.history.push(Message::user("hi"));
        file.history.push(Message::assistant("hello"));

        save(&path, &file).expect("save");
        let back = load(&path).expect("load");
        assert_eq!(back.model, file.model);
        assert_eq!(back.history.len(), 2);
        assert_eq!(back.history[1].content, "hello");
        assert_eq!(back.workspace.as_deref(), Some("/tmp/project"));
        assert_eq!(display_name(&path), "t");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
