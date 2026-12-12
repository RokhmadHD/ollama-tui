//! Context accounting and trimming.
//!
//! Token counts are estimates: roughly `chars / 3.6` plus per-message overhead.
//! The real number arrives from Ollama (`prompt_eval_count`) after every turn and
//! is shown in the status bar, so the estimate only has to be good enough to
//! decide when to shed history.

use crate::types::Message;
use serde_json::Value;

#[derive(Debug, Clone, Copy, Default)]
pub struct TrimReport {
    pub before: usize,
    pub after: usize,
    pub removed: usize,
}

pub fn estimate_text(s: &str) -> usize {
    let chars = s.chars().count();
    // Cheap BPE approximation; code and JSON tokenize denser than prose.
    (chars as f64 / 3.6).ceil() as usize + 1
}

pub fn estimate_msg(m: &Message) -> usize {
    let mut n = 4 + estimate_text(&m.content) + estimate_text(m.role.as_str());
    if let Some(calls) = &m.tool_calls {
        for c in calls {
            n += 8 + estimate_text(&c.function.name) + estimate_text(&args_len(&c.function.arguments));
        }
    }
    if let Some(name) = &m.tool_name {
        n += estimate_text(name);
    }
    if let Some(imgs) = &m.images {
        // A picture costs a fixed block of vision tokens.
        n += imgs.len() * 800;
    }
    n
}

fn args_len(v: &Value) -> String {
    v.to_string()
}

pub fn estimate(messages: &[Message]) -> usize {
    messages.iter().map(estimate_msg).sum::<usize>() + 8
}

/// Drop the oldest messages until the running estimate fits `budget`.
///
/// Invariants kept:
/// * system prompts at the head survive;
/// * an assistant message carrying tool calls is never separated from the tool
///   replies that follow it;
/// * the tail (the live exchange) is preserved;
/// * the first non-system message is never a `tool` reply.
pub fn trim_to_budget(mut msgs: Vec<Message>, budget: usize) -> (Vec<Message>, Option<TrimReport>) {
    let before = estimate(&msgs);
    if before <= budget {
        return (msgs, None);
    }

    let sys_len = if msgs.first().map(Message::is_system).unwrap_or(false) {
        1
    } else {
        0
    };
    let mut removed = 0usize;

    loop {
        if estimate(&msgs) <= budget || msgs.len() <= sys_len + 2 {
            break;
        }
        let mut end = sys_len + 1;
        if msgs[sys_len].has_tool_calls() {
            while end < msgs.len() && msgs[end].role == "tool" {
                end += 1;
            }
        }
        if end >= msgs.len() {
            break;
        }
        removed += end - sys_len;
        msgs.drain(sys_len..end);
    }

    while msgs.len() > sys_len && msgs[sys_len].role == "tool" {
        msgs.remove(sys_len);
        removed += 1;
    }

    // Last resort: shrink the largest removable body. This keeps the request
    // valid instead of failing outright on a single enormous paste.
    let mut guard = 0;
    while estimate(&msgs) > budget && guard < 64 {
        guard += 1;
        let mut target: Option<usize> = None;
        let mut longest = 512;
        for (i, m) in msgs.iter().enumerate() {
            if i < sys_len || i + 1 == msgs.len() {
                continue;
            }
            let len = m.content.chars().count();
            if len > longest {
                longest = len;
                target = Some(i);
            }
        }
        match target {
            Some(i) => {
                let keep = (msgs[i].content.chars().count() / 2).max(200);
                msgs[i].content = cut(&msgs[i].content, keep);
            }
            None => break,
        }
    }

    // And if the pending user message alone overflows, shrink it in place.
    let mut guard = 0;
    while estimate(&msgs) > budget && guard < 32 {
        guard += 1;
        let total = estimate(&msgs);
        let Some(last) = msgs.last_mut() else { break };
        if last.is_system() {
            break;
        }
        let excess = total.saturating_sub(budget);
        let chars = last.content.chars().count();
        let keep = chars.saturating_sub(excess * 4).max(80);
        if chars <= keep {
            break;
        }
        last.content = cut(&last.content, keep);
    }

    let after = estimate(&msgs);
    let report = TrimReport {
        before,
        after,
        removed,
    };
    (msgs, Some(report))
}

fn cut(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars).collect();
    format!("{head}\n… [{} chars truncated for context]", total - max_chars)
}

/// Usable prompt budget: window minus reply reservation, template overhead and
/// whatever the tool schemas take.
pub fn budget(num_ctx: u32, reserve_output: u32, extra: usize) -> usize {
    let b = num_ctx as i64 - reserve_output as i64 - 256 - extra as i64;
    b.max(512) as usize
}

pub fn fmt_tokens(n: usize) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FunctionCall, ToolCall};

    fn big(n: usize) -> String {
        "x".repeat(n)
    }

    #[test]
    fn passes_through_when_it_fits() {
        let msgs = vec![Message::system("sys"), Message::user("hello")];
        let (out, report) = trim_to_budget(msgs, 10_000);
        assert_eq!(out.len(), 2);
        assert!(report.is_none());
    }

    #[test]
    fn keeps_system_and_tail() {
        let mut msgs = vec![Message::system("sys")];
        for i in 0..40 {
            msgs.push(Message::user(format!("question {i} {}", big(400))));
            msgs.push(Message::assistant(format!("answer {i} {}", big(400))));
        }
        msgs.push(Message::user("latest"));
        let (out, report) = trim_to_budget(msgs, 800);
        let report = report.expect("should trim");
        assert!(report.removed > 0);
        assert_eq!(out[0].role, "system");
        assert_eq!(out.last().unwrap().content, "latest");
        assert!(estimate(&out) <= 800 || out.len() <= 2);
    }

    #[test]
    fn never_orphans_tool_results() {
        let mut msgs = vec![Message::system("sys"), Message::user("old {}")];
        for i in 0..20 {
            let mut a = Message::assistant(format!("calling {i}"));
            a.tool_calls = Some(vec![ToolCall {
                id: None,
                function: FunctionCall {
                    name: "run_shell".into(),
                    arguments: serde_json::json!({"command": "ls"}),
                },
            }]);
            msgs.push(a);
            msgs.push(Message::tool("run_shell", big(600)));
        }
        msgs.push(Message::user("latest"));
        let (out, _) = trim_to_budget(msgs, 900);
        assert_eq!(out[0].role, "system");
        assert_ne!(out[1].role, "tool");
        // Every tool message must directly follow its assistant call.
        for (i, m) in out.iter().enumerate() {
            if m.role == "tool" {
                assert!(i > 0 && out[i - 1].has_tool_calls(), "orphan tool at {i}");
            }
            if m.has_tool_calls() && i + 1 < out.len() {
                assert_eq!(out[i + 1].role, "tool");
            }
        }
    }

    #[test]
    fn shrinks_a_single_huge_message() {
        let msgs = vec![Message::system("sys"), Message::user(big(20_000))];
        let (out, report) = trim_to_budget(msgs, 600);
        assert!(report.is_some());
        assert!(estimate(&out) <= 600);
        assert!(out.last().unwrap().content.contains("truncated"));
    }
}
