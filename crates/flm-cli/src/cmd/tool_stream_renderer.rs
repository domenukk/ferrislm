//! Live tool stream tail renderer and per-card Stop/Ctrl-C target resolution for CLI (`L75.C.2`).

use std::collections::{HashMap, VecDeque};

/// Maximum number of live tail lines rendered under a collapsed tool card (`L75.C.2`).
pub const TOOL_CARD_TAIL_LINES: usize = 6;

const ANSI_DIM: &str = "\x1b[90m";
const ANSI_RED: &str = "\x1b[31m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_RESET: &str = "\x1b[0m";

/// A single streamed line from a running tool invocation (`stdout` or `stderr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolStreamLine {
    /// Text content of the streamed line.
    pub text: String,
    /// True if emitted on `stderr`; false if `stdout` / `PythonPrint`.
    pub is_stderr: bool,
}

impl ToolStreamLine {
    /// Constructs a `stdout` streamed line.
    #[must_use]
    pub fn stdout(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_stderr: false,
        }
    }

    /// Constructs a `stderr` streamed line.
    #[must_use]
    pub fn stderr(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_stderr: true,
        }
    }
}

/// Target of a Ctrl-C / Stop action during an active turn (`L75.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCancelTarget {
    /// Cancel only the currently running tool call (`Cancel { ToolCall(id), User }`).
    ToolCall {
        /// Running tool call identifier.
        call_id: String,
    },
    /// Cancel the entire active turn (`Cancel { Turn(id), User }`).
    Turn {
        /// Active turn identifier.
        turn_id: String,
    },
}

#[derive(Debug, Clone)]
struct RunningToolCardState {
    tool_name: String,
    command: String,
    ring_buffer: VecDeque<ToolStreamLine>,
    running: bool,
}

/// PTY-free terminal renderer for streaming tool calls (`L75.C.2`).
///
/// Handles `⚙ shell: <command>`, bounded `TOOL_CARD_TAIL_LINES` dim indented tail,
/// `--verbose` expansion, and Stop/Ctrl-C scope resolution.
#[derive(Debug, Clone)]
pub struct CliToolStreamRenderer {
    verbose: bool,
    max_ring_lines: usize,
    cards: HashMap<String, RunningToolCardState>,
    running_order: Vec<String>,
    active_call_id: Option<String>,
}

impl CliToolStreamRenderer {
    /// Creates a new [`CliToolStreamRenderer`].
    ///
    /// When `verbose` is `false`, collapsed cards show at most [`TOOL_CARD_TAIL_LINES`] dim indented
    /// lines under `⚙ <tool>: <command>`. When `verbose` is `true` (`--verbose`), all buffered lines
    /// are rendered with stdout/stderr ANSI coloring.
    #[must_use]
    pub fn new(verbose: bool) -> Self {
        Self {
            verbose,
            max_ring_lines: 1024,
            cards: HashMap::new(),
            running_order: Vec::new(),
            active_call_id: None,
        }
    }

    /// Starts tracking a running tool invocation and returns its rendered header line.
    pub fn on_tool_call(&mut self, call_id: &str, tool_name: &str, command: &str) -> String {
        let state = RunningToolCardState {
            tool_name: tool_name.to_owned(),
            command: command.to_owned(),
            ring_buffer: VecDeque::new(),
            running: true,
        };
        self.cards.insert(call_id.to_owned(), state);
        self.running_order.retain(|id| id != call_id);
        self.running_order.push(call_id.to_owned());
        self.active_call_id = Some(call_id.to_owned());
        format!("⚙ {tool_name}: {command}")
    }

    /// Appends a streamed output line to `call_id` and returns the rendered card frame
    /// (header + bounded `TOOL_CARD_TAIL_LINES` tail when collapsed, or full ring buffer when `--verbose`).
    pub fn on_stream_line(&mut self, call_id: &str, line: ToolStreamLine) -> String {
        let max_lines = self.max_ring_lines;
        if !self.cards.contains_key(call_id) {
            self.running_order.push(call_id.to_owned());
        }
        let state = self
            .cards
            .entry(call_id.to_owned())
            .or_insert_with(|| RunningToolCardState {
                tool_name: "shell".to_owned(),
                command: String::new(),
                ring_buffer: VecDeque::new(),
                running: true,
            });
        if state.ring_buffer.len() >= max_lines {
            state.ring_buffer.pop_front();
        }
        state.ring_buffer.push_back(line);
        self.render_card(call_id)
    }

    /// Renders the current state of `call_id` (`⚙ <tool>: <command>` plus dim indented tail or full buffer).
    #[must_use]
    pub fn render_card(&self, call_id: &str) -> String {
        let Some(state) = self.cards.get(call_id) else {
            return String::new();
        };
        let mut out = format!("⚙ {}: {}", state.tool_name, state.command);
        let total = state.ring_buffer.len();
        let skip = if self.verbose {
            0
        } else {
            total.saturating_sub(TOOL_CARD_TAIL_LINES)
        };

        for line in state.ring_buffer.iter().skip(skip) {
            let color = if line.is_stderr { ANSI_RED } else { ANSI_DIM };
            out.push('\n');
            out.push_str(color);
            out.push_str("  │ ");
            out.push_str(&line.text);
            out.push_str(ANSI_RESET);
        }
        out
    }

    /// Marks `call_id` completed and returns the rendered completion summary line.
    pub fn on_tool_result(
        &mut self,
        call_id: &str,
        ok: bool,
        duration_ms: u64,
        summary: &str,
    ) -> String {
        if let Some(state) = self.cards.get_mut(call_id) {
            state.running = false;
        }
        self.running_order.retain(|id| id != call_id);
        if self.active_call_id.as_deref() == Some(call_id) {
            self.active_call_id = self
                .running_order
                .iter()
                .rev()
                .find(|id| self.cards.get(*id).is_some_and(|s| s.running))
                .cloned()
                .or_else(|| {
                    self.cards
                        .iter()
                        .find_map(|(id, s)| s.running.then(|| id.clone()))
                });
        }
        let badge = if ok {
            format!("{ANSI_GREEN}✓{ANSI_RESET}")
        } else {
            format!("{ANSI_RED}✗{ANSI_RESET}")
        };
        format!("{badge} [{duration_ms}ms] {summary}")
    }

    /// Resolves the cancellation scope for a single Ctrl-C press (`L75.C.2` §6.2).
    ///
    /// Returns `CliCancelTarget::ToolCall` if a tool call is currently running,
    /// otherwise `CliCancelTarget::Turn`.
    #[must_use]
    pub fn cancel_target_for_ctrl_c(&self, turn_id: &str) -> CliCancelTarget {
        if let Some(ref call_id) = self.active_call_id {
            CliCancelTarget::ToolCall {
                call_id: call_id.clone(),
            }
        } else {
            CliCancelTarget::Turn {
                turn_id: turn_id.to_owned(),
            }
        }
    }
}

/// Renders the live Todo Dock (`Todos (completed/total)` header plus `[✓]` / `[▸]` / `[ ]` / `[×]`
/// items when expanded via `Ctrl+T` / `AppToggleTodos`, `L130.D.1`).
#[must_use]
pub fn render_todo_dock(todos: &[flm_agent::TodoItem], expanded: bool) -> String {
    let summary = flm_agent::TodoListSummary::from_todos(todos.to_vec());
    let mut out = format!("Todos ({}/{})", summary.completed, summary.total);
    if summary.in_progress > 0 {
        let in_prog_str = summary.in_progress.to_string();
        out.push_str(" · ");
        out.push_str(&in_prog_str);
        out.push_str(" in progress");
    }
    if !expanded || summary.todos.is_empty() {
        return out;
    }
    for item in &summary.todos {
        out.push('\n');
        out.push_str("  ");
        out.push_str(item.status.checkbox_glyph());
        out.push(' ');
        out.push_str(&item.content);
        if item.priority == flm_agent::TodoPriority::High {
            out.push_str(" [high]");
        }
    }
    out
}
