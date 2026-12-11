# Shared Agent Usability, Salience Compaction, Bookmarking & Headless Execution

This document specifies the **Rust-First Shared Usability Architecture** for `ferrisLM` (`flm-agent`, `flm-chat`, `flm-cli`, `flm-ffi`, and `app/`).

To guarantee identical behavior across the Flutter cross-platform app (Mobile, Tablet, Desktop, Web), the interactive CLI (`flm chat` / `flm agent`), headless CI/automation runners (`flm agent --prompt`), and remote API clients, **all state machines and business logic for prompt history navigation, agent bookmarking, salience-aware context compaction, human prompt anchoring, and long trajectory grouping are implemented in the Rust core (`flm-agent` and `flm-chat`)**. Frontends act strictly as reactive view layers.

---

## 1. Draft-Preserving Prompt History Navigator (`PromptHistoryState`)

### 1.1 Motivation & UX Contract

When a user types a new prompt draft (e.g., `"refactor the KDA kernel to use..."`) and presses **Arrow Up** (`↑`) to inspect or recall a previously submitted prompt, pressing **Arrow Down** (`↓`) back to the bottom of the history stack **MUST restore the exact unsubmitted draft** they were just typing. Naive history implementations overwrite the input buffer on `↑` and return an empty string `""` on `↓`, destroying the user's in-progress work.

### 1.2 Rust State Machine (`flm_chat::prompt_history::PromptHistoryState`)

`PromptHistoryState` lives in `crates/flm-chat/src/turn/prompt_history.rs` and is exposed to both `flm-cli` (`ReplEditor`) and Flutter (`ChatComposer` via provider/FFI):

- **`entries: Vec<String>`**: Chronological list of submitted non-empty user prompts (consecutive identical prompts are deduplicated).
- **`cursor: usize`**: Current index in `0..=entries.len()`. When `cursor == entries.len()`, the navigator points at the live draft slot.
- **`saved_draft: String`**: Snapshot of the unsubmitted text captured at the exact moment `cursor` transitions from `entries.len()` to `< entries.len()`.

#### State Transitions

1. **`navigate_up(&mut self, current_text: &str, is_at_first_line: bool) -> Option<String>`**:
   - If `!is_at_first_line`, returns `None` so multiline text fields move the text caret up a line normally.
   - If `self.entries.is_empty()` or `self.cursor == 0`, returns `None`.
   - If `self.cursor == self.entries.len()`, saves `self.saved_draft = current_text.to_owned()`.
   - Decrements `self.cursor -= 1` and returns `Some(self.entries[self.cursor].clone())`.

2. **`navigate_down(&mut self, current_text: &str, is_at_last_line: bool) -> Option<String>`**:
   - If `!is_at_last_line`, returns `None` so multiline text fields move the text caret down a line normally.
   - If `self.cursor >= self.entries.len()`, returns `None`.
   - Increments `self.cursor += 1`.
   - If `self.cursor == self.entries.len()`, **restores and returns `Some(self.saved_draft.clone())`**.
   - Otherwise returns `Some(self.entries[self.cursor].clone())`.

3. **`on_user_edit(&mut self, current_text: &str)`**:
   - If the user modifies text while browsing historical entries (`cursor < entries.len()`), detaches from history (`cursor = entries.len()`) and updates `saved_draft = current_text.to_owned()`.

4. **`record_submission(&mut self, submitted_prompt: &str)`**:
   - Trims `submitted_prompt`; if non-empty and not equal to `entries.last()`, appends to `entries`.
   - Resets `cursor = entries.len()` and clears `saved_draft`.

---

## 2. Agent Bookmarking & Salience Preservation (`flm_agent::bookmarks`)

### 2.1 Motivation

During long autonomous debugging or research trajectories (20–100+ tool turns), context compaction is inevitable. Standard FIFO turn eviction risks discarding critical discoveries made early in the session—such as the exact file path and line numbers of a bug, a measured benchmark baseline, or an architectural invariant.

To solve this, the agent is equipped with a first-class **Bookmarking System** (`BookmarkStore`) and dedicated `#[llm_tool]` tools (`bookmark_add`, `bookmark_remove`, `bookmark_list`) that allow the model (and the human user via `/bookmark`) to pin high-salience items that **are strictly protected from eviction during context compaction**.

### 2.2 Core Types (`crates/flm-agent/src/storage/bookmarks.rs`)

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BookmarkKind {
    /// A critical source file and optional 1-indexed line range.
    FileRange {
        path: String,
        start_line: Option<u32>,
        end_line: Option<u32>,
    },
    /// A verified root cause, benchmark measurement, or key discovery.
    Finding {
        category: String,
    },
    /// A user-mandated constraint or architectural rule.
    Constraint {
        source: String,
    },
    /// A specific tool call result that must remain accessible.
    ToolOutput {
        tool_call_id: String,
        tool_name: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BookmarkEntry {
    pub id: String,
    pub kind: BookmarkKind,
    pub title: String,
    pub content: String,
    pub created_at_turn: u32,
}
```

### 2.3 Built-in Agent Tools & Slash Commands

- **`bookmark_add`**: Adds a new `BookmarkEntry` to the session's `BookmarkStore`. Returns the assigned `id` (e.g. `bm_1`) and current bookmark count.
- **`bookmark_remove`**: Removes a bookmark by `id` when no longer needed.
- **`bookmark_list`**: Returns all active bookmarks in the session.
- **`/bookmark` Slash Command**:
  - `/bookmark list` — Lists all active bookmarks in CLI / Flutter.
  - `/bookmark add <title> | <content>` — Manually pins a user bookmark.
  - `/bookmark rm <id>` — Removes a bookmark by ID.

---

## 3. Salience-Aware Multi-Stage Context Compaction (`ContextPlanner`)

### 3.1 Preservation Invariants

When `ContextPlanner::plan_and_compact` (automatic on budget overflow) or `ContextPlanner::force_compact` (explicit via `/compact`) executes, it enforces five strict preservation invariants:

1. **System Prompt & Tool Specs**: Always preserved at message index `0`.
2. **Active Bookmarks (`<preserved_bookmarks>`)**: Every entry in `BookmarkStore` is serialized into a structured `<preserved_bookmarks>` XML section inside the rolling summary node. Bookmarked files, line ranges, and findings are **never lost**, regardless of how many compaction cycles occur.
3. **Initial Goal & Important User Prompts (`<preserved_user_prompts>`)**:
   - The user's initial prompt (Turn 1) establishing the session goal is always preserved in `<preserved_user_prompts>`.
   - User prompts containing explicit constraints or pinned directives are retained alongside the rolling turn summary.
4. **Recent Conversational Tail (`preserve_recent_turns`)**:
   - The most recent $K$ user turns and their associated assistant/tool responses (`DEFAULT_PRESERVED_RECENT_TURNS = 2`) are kept verbatim in the active message window so immediate context and active tool loops are never disrupted.
5. **High-Salience Tool Results**:
   - Tool results referenced by a `BookmarkKind::ToolOutput` or containing critical error diagnostics retain their key excerpt in the summary node instead of being blindly elided.

### 3.2 Compaction Event Visibility (`ContextCompactedEvent` & UI/CLI Display)

Compaction is **never silent**. Whenever compaction runs (automatically or via `/compact`), `ContextPlanner` emits a rich `ContextCompactedEvent` mapped to `ChatEvent::ContextCompacted`:

```rust
pub struct ContextCompactedEvent {
    pub before_tokens: u32,
    pub after_tokens: u32,
    pub evicted_turns: u32,
    pub removed_messages: u32,
    pub preserved_bookmarks_count: u32,
    pub preserved_user_prompts_count: u32,
    pub summary_preview: String,
    pub summary_message_id: Option<MessageId>,
}
```

- **CLI Display (`flm chat` & `flm agent`)**: Renders a clear ANSI summary banner showing `before_tokens -> after_tokens`, percentage reduction, evicted turn count, preserved bookmark count, and summary preview.
- **Flutter UI Display (`CompactionCard`)**: Renders an inline, collapsible `CompactionCard` in the conversation timeline displaying token savings (`⚡ Context Compacted · 7,840 → 2,120 tokens (-73%)`), badges for `🔖 N Bookmarks Preserved` and `👤 Key Prompts Retained`, and an expandable drawer to inspect the full summary text.

---

## 4. Human Prompt Anchoring & Long Trajectory Display (`flm_chat::trajectory_view`)

### 4.1 Finding the Last Human Prompt When Scrolling Up

In long multi-step trajectories where a single human prompt triggers 15–40 tool calls and thousands of lines of output, scrolling up to locate what the human asked (or jumping between human prompts) is a major usability pain point.

- **Rust Indexer (`ConversationTree::list_human_prompt_anchors`)**:
  - Computes a `Vec<HumanPromptAnchor>` containing `message_id`, `turn_number`, `message_index`, `snippet` (first line / 80 chars), and `following_tool_steps`.
- **Flutter UI Integration**:
  - **Visual Anchor Badge**: Every human prompt bubble displays a crisp header pill (`👤 Prompt #N`) so human turns visually stand out during rapid scrolling.
  - **Floating `↑ Last Prompt` Quick-Jump Pill**: When the user scrolls up (`scrollAnchor.isScrolledUp`), a floating **`↑ Last Prompt`** button appears alongside `↓ Jump to latest`. Tapping it smoothly scrolls directly to the most recent human prompt (`Role::User`) in the viewport.
- **CLI Integration (`/prompts`)**:
  - Typing `/prompts` prints a numbered table of all human prompts in the conversation with turn numbers and tool counts.

### 4.2 Collapsible Long Trajectory Step Groups (`TrajectoryStepGroupCard`)

When an assistant turn executes more than `COLLAPSE_TOOL_STEPS_THRESHOLD` (3) tool calls:

- **Rust Grouping (`TrajectoryDigest`)**:
  - Aggregates consecutive tool executions into a summary digest: total step count, total wall duration, tool category histogram (e.g. `4 fs_read · 2 search · 1 shell`), and flags any failed (`is_error == true`) or bookmarked steps.
- **Flutter UI (`TrajectoryStepGroupCard`)**:
  - Collapses intermediate tool steps into a compact, interactive summary card (`⚙ Executed 12 tool steps · 3.4s — Tap to expand`).
  - Failed or bookmarked steps remain surfaced even when collapsed.
  - Individual `ToolResultView` outputs cap default vertical height with a `"Show full output (N lines)"` expander so large file reads or build logs never overwhelm the scroll viewport.

---

## 5. Headless Autonomous Execution Mode (`flm agent --prompt`)

To support automated testing, CI pipelines, background scripts, and benchmark harnesses using the exact same Rust agent core:

- **CLI Invocation**:
  - `flm agent <model_dir> --prompt "<instruction>" [--max-turns <N>] [--jsonl] [--auto-approve]`
- **Execution Loop**:
  - Runs multi-turn tool execution autonomously without blocking on terminal stdin.
  - Automatically triggers salience-preserving compaction (`ContextPlanner::plan_and_compact`) and preserves all `BookmarkStore` entries across context window rollovers.
  - Streams structured JSONL events (`--jsonl`) or clean formatted progress logs to stdout.
  - Exits with deterministic status codes (`0` on turn/goal completion, non-zero on error or turn budget exhaustion).
