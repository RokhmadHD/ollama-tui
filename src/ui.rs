//! Rendering. The transcript is wrapped by hand so scroll offsets are exact and
//! the view never jitters while a reply streams in.

use crate::app::{App, LiveBlock, ToolLog, ToolStatus, HELP};
use crate::context::fmt_tokens;
use crate::types::Message;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use unicode_width::UnicodeWidthChar;

const TEXT: Color = Color::Rgb(222, 226, 233);
const DIM: Color = Color::Rgb(122, 128, 143);
const FAINT: Color = Color::Rgb(78, 84, 98);
const USER: Color = Color::Rgb(96, 186, 255);
const ASSISTANT: Color = Color::Rgb(150, 226, 176);
const TOOL: Color = Color::Rgb(232, 194, 122);
const SYSTEM: Color = Color::Rgb(168, 160, 226);
const ERROR: Color = Color::Rgb(255, 110, 110);
const ACCENT: Color = Color::Rgb(255, 160, 90);
const OK: Color = Color::Rgb(120, 210, 140);
const WARN: Color = Color::Rgb(240, 200, 90);

pub fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let (rows, cur_row, cur_col) = layout_input(app.input.chars(), (area.width as usize).saturating_sub(2));
    let visible_rows = rows.len().clamp(1, 6);
    let input_h = visible_rows as u16 + 1;

    let chunks = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(3),
        Constraint::Length(1),
        Constraint::Length(input_h),
    ])
    .split(area);

    draw_header(f, app, chunks[0]);
    draw_chat(f, app, chunks[1]);
    draw_status(f, app, chunks[2]);
    draw_input(f, app, chunks[3], &rows, visible_rows, cur_row, cur_col);

    if app.help_open {
        draw_help(f, area);
    }
}

fn draw_header(f: &mut Frame, app: &App, area: Rect) {
    let dot = if app.busy {
        Style::default().fg(ACCENT)
    } else {
        Style::default().fg(OK)
    };
    let mut spans = vec![
        Span::styled("● ", dot),
        Span::styled(
            "ollama-tui",
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ·  ", Style::default().fg(FAINT)),
        Span::styled(
            app.model.clone(),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ·  ", Style::default().fg(FAINT)),
        Span::styled(
            format!("session: {}", app.session_name()),
            Style::default().fg(DIM),
        ),
    ];
    if area.width >= 100 {
        spans.push(Span::styled("  ·  ", Style::default().fg(FAINT)));
        spans.push(Span::styled(
            format!("ws: {}", app.workspace_label()),
            Style::default().fg(DIM),
        ));
    }
    spans.push(Span::styled("  ·  ", Style::default().fg(FAINT)));
    spans.push(Span::styled(
        format!("ctx {}", fmt_tokens(app.num_ctx as usize)),
        Style::default().fg(DIM),
    ));
    let line = Line::from(spans);
    f.render_widget(Paragraph::new(line), area);
}

fn draw_chat(f: &mut Frame, app: &App, area: Rect) {
    let width = area.width.max(20) as usize;
    let lines = chat_lines(app, width);
    let height = area.height as usize;
    let total = lines.len();
    let max_offset = total.saturating_sub(height);
    let offset = app.scroll.min(max_offset);
    let start = total.saturating_sub(height).saturating_sub(offset);
    let visible: Vec<Line> = lines.into_iter().skip(start).take(height).collect();
    f.render_widget(Paragraph::new(visible), area);
}

fn chat_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    let w = width.max(16);

    for m in &app.history {
        match m.role.as_str() {
            "user" => {
                out.push(role_header("you", USER));
                push_wrapped(&mut out, &m.content, Style::default().fg(TEXT), w);
                out.push(Line::from(""));
            }
            "assistant" => {
                out.push(role_header("assistant", ASSISTANT));
                if !m.content.trim().is_empty() {
                    push_wrapped(&mut out, &m.content, Style::default().fg(TEXT), w);
                }
                if let Some(calls) = &m.tool_calls {
                    for c in calls {
                        let args = serde_json::to_string(&c.function.arguments).unwrap_or_default();
                        push_tool_call(&mut out, &c.function.name, &args, w);
                    }
                }
                out.push(Line::from(""));
            }
            "tool" => {
                let name = m.tool_name.clone().unwrap_or_else(|| "tool".into());
                push_tool_result(&mut out, &name, &m.content, app.show_tools, w);
            }
            "system" => {
                push_wrapped(&mut out, &m.content, Style::default().fg(SYSTEM), w);
                out.push(Line::from(""));
            }
            _ => {}
        }
    }

    if app.busy || !app.live.is_empty() || !app.live_thinking.is_empty() {
        if app.show_thinking && !app.live_thinking.trim().is_empty() {
            out.push(role_header("thinking", FAINT));
            push_wrapped(
                &mut out,
                app.live_thinking.trim_end(),
                Style::default().fg(FAINT).add_modifier(Modifier::ITALIC),
                w,
            );
        }
        out.push(role_header("assistant", ASSISTANT));
        for b in &app.live_blocks {
            match b {
                LiveBlock::Text(t) => {
                    push_wrapped(&mut out, t.trim_end(), Style::default().fg(TEXT), w);
                }
                LiveBlock::Tool(t) => push_tool_log(&mut out, t, app.show_tools, w),
            }
        }
        if app.live.trim().is_empty() {
            if app.busy && app.live_blocks.is_empty() {
                let glyph = spinner(app.tick);
                out.push(Line::styled(format!("{glyph} thinking…"), Style::default().fg(DIM)));
            }
        } else {
            push_wrapped(&mut out, app.live.trim_end(), Style::default().fg(TEXT), w);
        }
    }

    for note in &app.notes {
        push_wrapped(
            &mut out,
            &format!("· {note}"),
            Style::default().fg(FAINT),
            w,
        );
    }

    out
}

fn role_header(label: &str, color: Color) -> Line<'static> {
    Line::from(vec![
        Span::styled("▌ ", Style::default().fg(color)),
        Span::styled(
            label.to_string(),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ),
    ])
}

fn push_tool_call(out: &mut Vec<Line<'static>>, name: &str, args: &str, width: usize) {
    let mut head = vec![
        Span::styled("  ⚙ ", Style::default().fg(TOOL)),
        Span::styled(
            name.to_string(),
            Style::default().fg(TOOL).add_modifier(Modifier::BOLD),
        ),
    ];
    let budget = width.saturating_sub(6);
    let short = if args.chars().count() > budget {
        format!("{}…", args.chars().take(budget).collect::<String>())
    } else {
        args.to_string()
    };
    head.push(Span::styled(short, Style::default().fg(DIM)));
    out.push(Line::from(head));
}

fn push_tool_result(out: &mut Vec<Line<'static>>, name: &str, content: &str, expand: bool, width: usize) {
    out.push(Line::from(vec![
        Span::styled("  ↳ ", Style::default().fg(TOOL)),
        Span::styled(
            name.to_string(),
            Style::default().fg(TOOL).add_modifier(Modifier::BOLD),
        ),
    ]));
    let limit = if expand { usize::MAX } else { 6 };
    let body = truncate_lines(content, limit);
    push_wrapped(out, &indent(&body, "      "), Style::default().fg(DIM), width);
    if !expand && content.lines().count() > limit {
        out.push(Line::styled(
            "      … Ctrl+T to expand",
            Style::default().fg(FAINT),
        ));
    }
    out.push(Line::from(""));
}

fn push_tool_log(out: &mut Vec<Line<'static>>, t: &ToolLog, expand: bool, width: usize) {
    let (glyph, color) = match t.status {
        ToolStatus::Running => (spinner(0), WARN),
        ToolStatus::Ok => ("✓", OK),
        ToolStatus::Failed => ("✗", ERROR),
    };
    let mut head = vec![
        Span::styled(format!("  {glyph} "), Style::default().fg(color)),
        Span::styled(
            t.name.clone(),
            Style::default().fg(TOOL).add_modifier(Modifier::BOLD),
        ),
    ];
    let budget = width.saturating_sub(8);
    let args = if t.args.chars().count() > budget {
        format!("{}…", t.args.chars().take(budget).collect::<String>())
    } else {
        t.args.clone()
    };
    head.push(Span::styled(args, Style::default().fg(DIM)));
    out.push(Line::from(head));

    if t.status != ToolStatus::Running && !t.output.is_empty() {
        let limit = if expand { usize::MAX } else { 6 };
        let body = truncate_lines(&t.output, limit);
        push_wrapped(
            out,
            &indent(&body, "      "),
            Style::default().fg(DIM),
            width,
        );
    }
}

fn draw_status(f: &mut Frame, app: &App, area: Rect) {
    let est = app.estimate();
    let budget = app.budget().max(1);
    let pct = (est as f64 / budget as f64 * 100.0).round().clamp(0.0, 999.0) as usize;
    let color = if pct >= 90 {
        ERROR
    } else if pct >= 70 {
        WARN
    } else {
        OK
    };

    let mut spans = vec![
        Span::styled(" ctx ", Style::default().fg(FAINT)),
        Span::styled(
            format!("{}/{}", fmt_tokens(est), fmt_tokens(budget)),
            Style::default().fg(color),
        ),
        Span::styled(format!(" {pct}% "), Style::default().fg(color)),
        Span::styled(gauge(pct), Style::default().fg(color)),
    ];

    spans.push(Span::styled(
        format!(
            "   tools {}",
            if app.tools_enabled { "on" } else { "off" }
        ),
        Style::default().fg(DIM),
    ));
    if app.stats.prompt > 0 {
        spans.push(Span::styled(
            format!("   last in {} out {}", app.stats.prompt, app.stats.eval),
            Style::default().fg(DIM),
        ));
    }
    if app.dirty {
        spans.push(Span::styled("   ● unsaved", Style::default().fg(FAINT)));
    }

    if app.busy {
        spans.push(Span::styled(
            format!("   {} {:.1}s  Esc to cancel", spinner(app.tick), app.elapsed.as_secs_f64()),
            Style::default().fg(ACCENT),
        ));
    } else if let Some((text, is_err)) = &app.notice {
        spans.push(Span::styled(
            format!("   {}", one_line(text)),
            Style::default().fg(if *is_err { ERROR } else { DIM }),
        ));
    }

    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_input(
    f: &mut Frame,
    app: &App,
    area: Rect,
    rows: &[String],
    visible_rows: usize,
    cur_row: usize,
    cur_col: usize,
) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(FAINT));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let first = if rows.len() > visible_rows {
        (cur_row + 1).saturating_sub(visible_rows).min(rows.len() - visible_rows)
    } else {
        0
    };

    let mut lines: Vec<Line> = Vec::new();
    for (i, row) in rows.iter().enumerate().skip(first).take(visible_rows) {
        let prefix = if i == 0 {
            Span::styled("❯ ", Style::default().fg(ACCENT))
        } else {
            Span::styled("  ", Style::default().fg(FAINT))
        };
        lines.push(Line::from(vec![
            prefix,
            Span::styled(row.clone(), Style::default().fg(TEXT)),
        ]));
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled("❯ ", Style::default().fg(ACCENT))));
    }
    f.render_widget(Paragraph::new(lines), inner);

    let cy = inner.y + (cur_row.saturating_sub(first)) as u16;
    let cx = inner.x + 2 + cur_col as u16;
    if cy < area.bottom() && cx < inner.right() {
        f.set_cursor_position((cx, cy));
    }
    let _ = app;
}

fn draw_help(f: &mut Frame, area: Rect) {
    let w = 80.min(area.width.saturating_sub(4));
    let h = 34.min(area.height.saturating_sub(2));
    if w < 20 || h < 6 {
        return;
    }
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    f.render_widget(Clear, rect);
    let block = Block::default()
        .title(" help · Esc to close ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(ACCENT))
        .style(Style::default().bg(Color::Rgb(16, 18, 24)));
    let paragraph = Paragraph::new(HELP)
        .block(block)
        .style(Style::default().fg(TEXT))
        .wrap(Wrap { trim: false });
    f.render_widget(paragraph, rect);
}

// --------------------------------------------------------------- text utils

fn push_wrapped(out: &mut Vec<Line<'static>>, text: &str, style: Style, width: usize) {
    let text = text.replace('\t', "    ");
    for raw in text.split('\n') {
        if raw.is_empty() {
            out.push(Line::from(""));
            continue;
        }
        for seg in wrap_line(raw, width) {
            out.push(Line::styled(seg, style));
        }
    }
}

fn wrap_line(s: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut out: Vec<String> = Vec::new();
    let mut cur: Vec<char> = Vec::new();
    let mut cur_w = 0usize;
    let mut last_space: Option<usize> = None;

    for ch in s.chars() {
        let cw = UnicodeWidthChar::width(ch).unwrap_or(0).min(width);
        if cur_w + cw > width && !cur.is_empty() {
            let break_at = match last_space {
                Some(i) if i + 1 < cur.len() && i > 0 => i,
                _ => cur.len(),
            };
            let head: String = cur.drain(..break_at).collect();
            out.push(head);
            if cur.first() == Some(&' ') {
                cur.remove(0);
            }
            cur_w = cur
                .iter()
                .map(|c| UnicodeWidthChar::width(*c).unwrap_or(0))
                .sum();
            last_space = cur.iter().position(|&c| c == ' ');
        }
        if ch == ' ' || ch == '\u{3000}' {
            last_space = Some(cur.len());
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur.into_iter().collect());
    }
    out
}

/// Wrap the input buffer and report where the cursor lands (row, column).
pub fn layout_input(chars: &[char], width: usize) -> (Vec<String>, usize, usize) {
    let width = width.max(4);
    let mut rows: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    let mut cursor = (0usize, 0usize);

    for (i, &ch) in chars.iter().enumerate() {
        if ch == '\n' {
            rows.push(std::mem::take(&mut cur));
            cur_w = 0;
            if i == chars.len() {
                cursor = (rows.len(), 0);
            }
            continue;
        }
        let w = UnicodeWidthChar::width(ch).unwrap_or(0).min(width);
        if cur_w + w > width && cur_w > 0 {
            rows.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        if i + 1 == chars.len() {
            // cursor sits after the final character
            cursor = (rows.len(), cur_w + w);
        }
        cur.push(ch);
        cur_w += w;
    }
    if chars.is_empty() {
        cursor = (0, 0);
    }
    rows.push(cur);
    if cursor.1 > width {
        cursor = (cursor.0 + 1, 0);
    }
    if cursor.0 >= rows.len() {
        cursor.0 = rows.len().saturating_sub(1);
    }
    (rows, cursor.0, cursor.1)
}

fn truncate_lines(text: &str, limit: usize) -> String {
    if limit == usize::MAX {
        return text.trim_end().to_string();
    }
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= limit {
        return text.trim_end().to_string();
    }
    let mut out = lines[..limit].join("\n");
    out.push_str(&format!("\n… {} more lines", lines.len() - limit));
    out
}

fn indent(text: &str, pad: &str) -> String {
    text.lines()
        .map(|l| format!("{pad}{l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn one_line(s: &str) -> String {
    s.lines().next().unwrap_or("").chars().take(90).collect()
}

fn gauge(pct: usize) -> String {
    let cells = 8usize;
    let filled = (pct.min(100) * cells).div_ceil(100);
    let mut s = String::new();
    for i in 0..cells {
        s.push(if i < filled { '▰' } else { '▱' });
    }
    s
}

fn spinner(tick: u64) -> &'static str {
    const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    FRAMES[(tick as usize) % FRAMES.len()]
}

#[allow(dead_code)]
fn message_label(m: &Message) -> &'static str {
    match m.role.as_str() {
        "user" => "you",
        "assistant" => "assistant",
        "tool" => "tool",
        "system" => "system",
        _ => "?",
    }
}
