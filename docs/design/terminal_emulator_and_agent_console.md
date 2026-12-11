# Universal Dual-Engine Terminal Emulator, Live Agent Execution Multiplexer, & Bidirectional Debugging Console

> **Companion specifications:** [`docs/app_studio.md`](../app_studio.md), [`docs/agent_core.md`](../agent_core.md), [`docs/agent/jj_workspace_vcs.md`](../agent/jj_workspace_vcs.md), [`docs/agent/mobile_and_system_tools.md`](../agent/mobile_and_system_tools.md), [`docs/design/user_control_plane.md`](./user_control_plane.md), [`docs/design/agentic_loop_optimality.md`](./agentic_loop_optimality.md).
> **Tracked in:** [`TODO.md`](../../TODO.md) **Track L92** (`L92.A` – `L92.E`).

---

## 0. Verified Current State & Architectural Gaps (2026-09-22)

Every row below is verified against the repository working tree:

| Subsystem                               | Current Implementation (`file:line`)                                                                                                             | What Works Today                                                                                                                                                      | What Is Missing for Optimal UX & Agent Integration                                                                                                                                                                                                                                                                  |
| :-------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Terminal Session State**              | `crates/flm-chat/src/app/terminal/mod.rs:226` (`UserTerminalSession`)                                                                            | Retains 64 KiB `LogRingBuffer` scrollback (`MAX_TERMINAL_SCROLLBACK_BYTES`), `SharedWorkspaceCwd`, 256-entry history, and Redb `TABLE_TERMINAL_SESSIONS` persistence. | Spawns one-shot `Command::new("sh").arg("-c")` per line (`terminal.rs:170`); no `flm-box` backend (fails on iOS/Web); no persistent stateful PTY (env vars, `source .venv/bin/activate`, and background processes die after each line); no command-block framing (`TerminalCommandBlock`).                          |
| **FFI Terminal Seam**                   | `crates/flm-ffi/src/api/terminal/mod.rs:588` (`terminal_open`, `terminal_write`, `terminal_stream`, `terminal_resize`, `terminal_close`)         | Exposes basic line submission and polling (`terminal_stream(id, since_seq)`).                                                                                         | Disconnected from `ChatApp`'s active `TurnToolDispatcher`; agent tool executions (`shell`, `python`) do not stream into `TERMINAL_SESSIONS`; no live push event (`WireTurnEvent`) for terminal block lifecycle.                                                                                                     |
| **Flutter Terminal UI**                 | `app/lib/src/features/terminal/terminal_pane.dart:8` (`UserTerminalPane`) & `app/lib/src/features/studio/models/studio_tab.dart:6` (`StudioTab`) | Renders plain unstyled `scrollbackLines` in a `ListView` with search and `Attach last 20 lines`.                                                                      | `StudioTab` lacks `StudioTab.terminal`; no command-block cards with exit badges, duration, or provenance (`[👤 User]`, `[🤖 Agent Shell]`, `[🐍 Agent Python]`, `[📦 flm-box]`); no ANSI 16/256/TrueColor rendering (`crates/flm-markdown/src/ansi/mod.rs`); no one-click `⚡ Fix with AI` on failed blocks.        |
| **Agent Tool Execution Visibility**     | `crates/flm-agent/src/tools/shell/mod.rs:184` (`ShellTool`) & `crates/flm-agent/src/tools/python/mod.rs:242` (`PythonTool`)                      | `ShellTool` supports sandboxed and `[shell].full_shell = true` modes; `PythonTool` runs in-process `monty` bytecode with `PythonLogStreamSink`.                       | Neither `ShellTool` nor `PythonTool` tees live incremental `stdout`/`stderr` into the user's visible terminal console while running; the user cannot watch live agent `print()` or compiler output in the terminal or interrupt an individual command from the terminal header.                                     |
| **Agent Terminal Inspection & Control** | `crates/flm-chat/src/turn/context_attachment.rs:78` (`ContextAttachment::TerminalLineRange`)                                                     | User can manually attach a raw line range `[start_line, end_line]` to a chat turn.                                                                                    | Zero `#[llm_tool]` tools for the agent to read terminal scrollback/blocks (`terminal_read`), execute commands inside the visible terminal (`terminal_exec`), or send stdin/signals (`terminal_send_input`); no ambient `Zone 2` `<recent_terminal_activity>` digest when the user runs commands between chat turns. |

---

## 1. Core Architectural Principles (Why This Design Is Optimal)

Traditional IDE terminals treat the terminal as a desktop-only keystroke silo: they fail completely on iOS/WebAssembly where `fork`/`exec` is forbidden, they hide agent tool executions (`shell`, `python`) in separate opaque JSON bubbles, and they force users to manually copy-paste compiler errors into the chat composer.

The `ferrisLM` terminal architecture solves all three problems through five strict invariants:

1. **Universal Platform Reach via Dual-Engine Multiplexing (`flm-box` + Native PTY + `monty` REPL)**:
   - Every platform gets a real, responsive terminal out of the box. On iOS, WebAssembly, and Anonymous sandboxes where OS subprocesses are forbidden, the terminal executes in-process against `crates/flm-box` (`BoxVfs` + pure-Rust POSIX applets) and `monty` (stateful Python bytecode REPL). On Desktop (`Linux`, `macOS`, `Windows`) and opt-in Android (`[shell].enabled_on_mobile = true`), users can switch seamlessly between `flm-box` and a stateful native OS shell (`SandboxedShell` or `SystemPty`).
2. **One Unified Execution Multiplexer (`TerminalSessionHub`)**:
   - User-typed commands, agent `shell` invocations (`ShellTool`), agent `python` scripts (`PythonTool` / `monty`), and subagent runs share a single `TerminalSessionHub` per workspace. Every execution is framed as a strongly-typed `TerminalCommandBlock` tagged with its `TerminalExecutionOrigin` (`UserInteractive`, `AgentShell`, `AgentPython`, `Subagent`).
3. **Real-Time Live Streaming (Zero Black-Box Agent Runs)**:
   - While an agent `shell` command or `monty` Python script is executing, every incremental `stdout`/`stderr` chunk (and `monty` `print()` flush via `PythonLogStreamSink`) is tee'd in real time into the active `TerminalCommandBlock` and streamed to the UI (`< 16 ms` frame latency). Users see what the agent is running _while it runs_, including live variables, progress bars, and compiler output.
4. **Zero-Copy Bidirectional Context & Ambient `Zone 2` Awareness**:
   - When a user runs a command in the terminal and then sends a chat message (e.g., _"why did that fail?"_), `ContextPlanner` automatically injects a bounded `<recent_terminal_activity>` digest (`<= 128 tokens`) into `Zone 2` listing recent `TerminalCommandBlock` summaries (`block_id`, `command`, `cwd`, `exit_code`, and first error diagnostic). The agent never has to ask the user to copy-paste terminal output; it immediately sees the failure digest and can inspect full details on demand via `#[llm_tool] terminal_read`.
5. **Structured Command Blocks Over Raw Character Soup**:
   - Raw character grids remain supported for full-screen TUIs (`SystemPty` raw mode), but standard shell and Python executions are structured into discrete `TerminalCommandBlock`s. Each block captures its exact command/script, `cwd` before and after, environment delta, start/duration timestamps, exit status, parsed `file:line:col` compiler/traceback spans, and one-tap actions (`⚡ Fix with AI`, `📎 Attach Block`, `🔁 Re-run`, `📋 Copy Output`).

```mermaid
flowchart TB
    subgraph UI["Flutter & CLI Surfaces (StudioTab.terminal / Bottom Dock / Inline Card)"]
        Header["Engine Switcher: [📦 flm-box] [🐍 Python REPL] [🛡️ Sandboxed sh] [💻 Full PTY]"]
        Blocks["Command Block Timeline (TerminalCommandBlock Cards + ANSI Renderer)"]
        Actions["Per-Block Actions: [⚡ Fix with AI] [📎 Attach to Prompt] [⏹ Stop] [🔗 Quote Lines]"]
    end

    subgraph Hub["Rust TerminalSessionHub (crates/flm-chat/src/app/terminal/mod.rs)"]
        Cwd["SharedWorkspaceCwd + SharedEnvMap"]
        Ring["Block-Indexed LogRingBuffer + ObservationStore Spill"]
        Diag["Compiler & Traceback Diagnostic Parser (file:line:col)"]
    end

    subgraph Engines["4 Strongly-Typed Execution Engines (TerminalEngineKind)"]
        E1["FlmBox Engine\ncrates/flm-box (BoxVfs + 20 POSIX Applets)\niOS / Android / Web / Desktop"]
        E2["MontyRepl Engine\ncrates/flm-agent/src/tools/python/mod.rs\nStateful Python VM + tools.*"]
        E3["SandboxedShell Engine\nLandlock / Seatbelt + RSS Watchdog\nDefault Desktop & Android Opt-In"]
        E4["SystemPty Engine\nPersistent Stateful OS PTY ($SHELL)\nDesktop [shell].full_shell = true"]
    end

    subgraph Agent["flm-agent Bidirectional Bridge"]
        T1["#[llm_tool] terminal_read\n(Inspect Blocks, Errors & Tail)"]
        T2["#[llm_tool] terminal_exec\n(Run Shell / flm-box / Python in Visible Console)"]
        T3["#[llm_tool] terminal_send_input\n(Send Stdin / SIGINT / EOF)"]
        Z2["Zone 2 Ambient Digest\n(<recent_terminal_activity>)"]
        Tee["Live Tool Tee\n(ShellTool + PythonLogStreamSink)"]
    end

    UI <--> Hub
    Hub --> E1
    Hub --> E2
    Hub --> E3
    Hub --> E4
    Agent <--> Hub
    Tee --> Hub
    Hub --> Z2
```

---

## 2. The 4-Engine Execution Matrix (`TerminalEngineKind`)

`TerminalKind` in `crates/flm-chat/src/app/terminal/mod.rs` is expanded into `TerminalEngineKind`, governed by `HostCapabilities` (`crates/flm-agent/src/security/host_capabilities.rs`) and `ShellConfig` (`crates/flm-config/src/schema/mod.rs`):

| Engine Variant                                     | Availability                                                             | Underlying Executor                                                                                                                                    | Stateful Across Commands?                                                                                          | Primary Use Cases                                                                                                                                                          |
| :------------------------------------------------- | :----------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`TerminalEngineKind::FlmBox`**                   | **All 6 Platforms** (Linux, macOS, Windows, Android, iOS, Web Wasm)      | `flm_box::execute_pipeline_with_policy` over `BoxVfs` (`OsBoxVfs`, `InMemoryBoxVfs`, `IosSecurityScopedVfs`, `BrowserLocalDirVfs`)                     | **Yes** (`BoxEnv` retains env vars, exit code `$?`, and `SharedWorkspaceCwd`)                                      | File exploration, `grep`/`sed`/`awk` pipelines, `diff`/`patch`, `tar`, `curl`/`wget` on iOS, Web browsers, and Anonymous mode.                                             |
| **`TerminalEngineKind::MontyRepl`**                | **All 6 Platforms** (Pure Rust `monty` bytecode VM)                      | Stateful `monty` interpreter with `VirtualFileTable` (`open()`) and `tools.<name>(...)` bridge                                                         | **Yes** (persistent global symbol table `globals` across REPL inputs and agent cells)                              | Interactive data analysis, math, JSON/CSV processing, calling mobile `HostDeviceBridge` tools (`tools.calendar_query(...)`), and inspecting variables set by `PythonTool`. |
| **`TerminalEngineKind::SandboxedShell`**           | **Desktop** (default) & **Android** (`[shell].enabled_on_mobile = true`) | `ShellTool` with Landlock/Seatbelt workspace containment, `ShellEnvPolicy::default()`, and 25ms physical RSS watchdog                                  | **Yes** (`SharedWorkspaceCwd` + persisted exported env map via sentinel trailer)                                   | Safe workspace builds (`cargo test`, `npm test`, `git status`), script execution with strict workspace write containment.                                                  |
| **`TerminalEngineKind::PtyHost`** (`"system_pty"`) | **Desktop** when `[shell].full_shell = true`                             | Persistent OS pseudoterminal (`openpty`/`forkpty` on Unix, ConPTY on Windows) running `shell_program` $\rightarrow$ `$SHELL` $\rightarrow$ `/bin/bash` | **Yes** (single long-lived shell process with full job control, `source .venv/bin/activate`, `ssh`, `vim`, `htop`) | Power-user developer workflows, interactive CLIs, full system administration, and long-running watch daemons.                                                              |

### 2.1 Strongly-Typed Rust Domain Model (`crates/flm-common/src/terminal.rs`, `crates/flm-agent/src/terminal/`)

```rust
/// Monotonic identifier for a discrete command or script execution block inside a [`UserTerminalSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TerminalBlockId(pub u64);
pub type CommandBlockId = TerminalBlockId;

/// Execution engine backing a terminal session or individual command block (`L92.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalEngineKind {
    /// Pure-Rust in-process POSIX shell & coreutils over `BoxVfs` (`crates/flm-box`).
    FlmBox,
    /// Stateful in-process `monty` Python REPL with `tools.*` and sandboxed `open()`.
    MontyRepl,
    /// Workspace-sandboxed native OS shell (Landlock / Seatbelt + physical RSS watchdog).
    SandboxedShell,
    /// Unconfined persistent OS pseudoterminal (`[shell].full_shell = true` on Desktop).
    #[serde(alias = "system_pty", alias = "pty_host")]
    PtyHost,
}

/// Provenance indicating who initiated a [`TerminalCommandBlock`] (`L92.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TerminalExecutionOrigin {
    /// Typed directly by the human user in `UserTerminalPane` or CLI.
    UserInteractive,
    /// Dispatched by the main agent via `ShellTool` (`shell`) or `terminal_exec`.
    AgentShell { tool_call_id: String },
    /// Dispatched by the main agent via `PythonTool` (`python`) or `terminal_exec(engine="monty_repl")`.
    AgentPython { tool_call_id: String },
    /// Dispatched by a spawned subagent (`SpawnSubagentTool`).
    Subagent { run_id: String, role: String, tool_call_id: String },
}

/// Lifecycle state of a [`TerminalCommandBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalBlockStatus {
    /// Currently executing; streaming live `TerminalChunk` deltas.
    Running,
    /// Completed with `exit_code == 0` (or clean Python return value).
    Succeeded,
    /// Completed with non-zero `exit_code` or unhandled Python exception.
    Failed { exit_code: i32 },
    /// Terminated by user `Stop` (`SIGINT` / `killpg`) or timeout watchdog.
    Cancelled,
}

/// Parsed compiler error, warning, or Python traceback frame extracted from block output (`L92.A.2` / `L92.B.3`).
/// Defined in `crates/flm-agent/src/terminal/slicer.rs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticSlice {
    /// Workspace-relative or absolute file path (`crates/flm-agent/src/lib.rs`).
    pub file_path: String,
    /// 1-indexed line number.
    pub line: usize,
    /// Optional 1-indexed column number.
    pub column: Option<usize>,
    /// Diagnostic severity (`"error"` or `"warning"`).
    pub severity: String,
    /// Error code or exception type (`"E0432"`, `"SyntaxError"`, `"panicked"`).
    pub code: Option<String>,
    /// Concise single-line summary message.
    pub message: String,
}

/// Structured record of a single command or Python cell execution in [`UserTerminalSession`] (`L92.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalCommandBlock {
    pub block_id: TerminalBlockId,
    pub session_id: TerminalId,
    pub origin: TerminalExecutionOrigin,
    pub engine: TerminalEngineKind,
    pub command: String,
    pub cwd_start: PathBuf,
    pub cwd_end: PathBuf,
    pub status: TerminalBlockStatus,
    pub started_at_epoch_ms: u64,
    pub duration_ms: Option<u64>,
    /// Inclusive chunk sequence range `[start_seq, end_seq]` inside the session stream.
    pub start_seq: u64,
    pub end_seq: u64,
    /// Bounded ANSI-stripped preview of stdout/stderr (head + tail) for fast UI & Zone 2 rendering.
    pub clean_output_preview: String,
    /// Optional `ObservationId` in `ObservationStore` when full output exceeds `MAX_INLINE_BLOCK_BYTES` (`16 KiB`).
    pub spilled_observation_id: Option<String>,
    /// Structured compiler/runtime error spans extracted from output.
    pub diagnostics: Vec<DiagnosticSlice>,
}
```

---

## 3. Live Agent Execution Mirroring (Seeing What the Agent Runs in Real Time)

A core requirement of an optimal agent workbench is **full transparency during execution**: when the agent executes `shell` (`ShellTool`), `python` (`PythonTool`), or `terminal_exec`, the user must be able to watch the execution live in the terminal pane without waiting for the tool call to finish.

### 3.1 Real-Time Tee Architecture (`TerminalExecutionSink`)

1. **Shared `TerminalExecutionSink` in `AsyncExecutionContext` (`crates/flm-agent/src/subagents/delivery_guard/mod.rs`)**:
   - `AsyncExecutionContext` holds an optional `Arc<dyn TerminalExecutionSink>` to be provided by `TerminalSessionHub` in `crates/flm-chat/src/app/terminal/mod.rs` (planned, Track `L92.B.1`).

- When `ShellTool::execute` or `PythonTool::execute` begins:
  1.  Calls `sink.begin_block(origin, engine, command_or_script, cwd) -> TerminalBlockId`.
  2.  Emits `WireTurnEvent::TerminalBlockStarted { session_id, block_id, origin, engine, command, cwd }` immediately to Flutter and CLI.
  3.  As `ShellTool` reads lines from child `stdout`/`stderr` pipes (or as `PythonTool` flushes `print()` output at every `RunProgress::FunctionCall` / `Print` event via `PythonLogStreamSink`), it calls `sink.append_chunk(block_id, text, is_stderr)`.
  4.  Each chunk is appended to `UserTerminalSession` and pushed via `WireTurnEvent::TerminalOutputDelta { session_id, block_id, seq, text, is_stderr }`.
  5.  When execution finishes (or errors/cancels), `sink.finish_block(block_id, status, duration_ms, cwd_end)` runs the diagnostic parser (`extract_terminal_diagnostics`), persists the `TerminalCommandBlock`, and emits `WireTurnEvent::TerminalBlockFinished`.

2. **Stateful `MontyRepl` Variable & Output Sharing**:
   - When the agent runs `PythonTool`, any top-level bindings that are serializable (`MontyObject::Int`, `Float`, `String`, `List`, `Dict`) are optionally mirrored into the session's `MontyRepl` namespace (`last_agent_result`, plus user-inspectable bindings via `%whos` in the terminal's Python REPL tab).
   - The user can switch the terminal engine pill to `[🐍 Python REPL]` and immediately inspect data structures the agent just computed, or compute a new variable `df_filtered` that the agent can read in the next turn!

---

## 4. Bidirectional Agent Integration: Tools, Sharing, & Ambient `Zone 2` Digest

### 4.1 First-Class `#[llm_tool]` Terminal Suite (`crates/flm-agent/src/tools/`)

We expose three strongly-typed `#[llm_tool]` tools in `flm-agent` (registered in `AgentProfile::assemble` and `ToolRegistry::with_builtins_and_config`, and controllable via `[tools].allowed_tools` / `python_allowed_tools` / `subagent_allowed_tools`):

1. **`terminal_read` (`ReadTerminalTool`, `Permission::ReadLocal`)**:
   - **Purpose**: Allows the agent (or a Python script via `tools.terminal_read(...)`) to inspect structured `TerminalCommandBlock`s, recent user commands, compiler diagnostics, or live background daemon logs from `UserTerminalSession`.
   - **Arguments (`TerminalReadArgs`)**:
     - `session_id: Option<String>` — Target terminal session (defaults to active workspace terminal).
     - `block_id: Option<u64>` — Specific `TerminalBlockId` to read in full (with `start_line` / `end_line` pagination).
     - `last_n_blocks: Option<usize>` — Number of recent blocks to summarize (default `5`, max `25`).
     - `errors_only: bool` — When `true`, filters output to failing blocks (`status == Failed`) and their `TerminalDiagnosticSpan`s + surrounding context lines.
   - **Sanitization & Budget Guard**: Strips non-printable control codes, runs `llm_tool::sanitize_tool_output`, and enforces `ToolOutputBudgetGuard` (if a block's raw output exceeds budget, stores the full log in `ObservationStore` and returns head + tail + `spilled_observation_id` so the agent can page through it with `read_observation`).
2. **`terminal_exec` (`ExecuteInTerminalTool`, `Permission::Dangerous` for `SandboxedShell`/`SystemPty`, `Permission::WriteLocal` for mutating `FlmBox`/`MontyRepl`)**:
   - **Purpose**: Executes a command or Python cell **directly inside the user's visible `UserTerminalSession`** so the command, live streaming output, working directory change (`cd`), and exit code appear as a first-class `TerminalCommandBlock` in the user's terminal UI.
   - **Arguments (`TerminalExecArgs`)**:
     - `command: String` — Shell command, `flm-box` pipeline, or Python snippet.
     - `engine: Option<TerminalEngineKind>` — `"flm_box"`, `"monty_repl"`, `"sandboxed_shell"`, or `"system_pty"` (defaults to the best available engine for `HostCapabilities`).
     - `await_completion: Option<bool>` — Default `true`. When `false`, starts the command in the background inside the terminal session, returns `TerminalBlockId` immediately after a startup window (`250 ms`), and lets the agent monitor output via `terminal_read`.
3. **`terminal_send_input` (`SendTerminalInputTool`, `Permission::Dangerous`)**:
   - **Purpose**: Sends stdin lines or control signals (`SignalKind::SigInt`, `SignalKind::SigTerm`, `SignalKind::Eof`) to a running `TerminalBlockId` in `UserTerminalSession`.

### 4.2 Ambient `Zone 2` `<recent_terminal_activity>` Digest (Zero-Effort User $\rightarrow$ Agent Sharing)

Whenever the user runs commands interactively in `UserTerminalPane` between agent turns (`origin == UserInteractive` and `block_id > last_agent_seen_block_id`):

- `ContextPlanner` (`crates/flm-agent/src/context/planner/mod.rs`) automatically formats a compact, token-bounded (`MAX_TERMINAL_DIGEST_TOKENS = 128`) `<recent_terminal_activity>` block into `Zone 2` (rendered via `recent_terminal_activity.tmpl.md` (planned, `prompts/system/`) with `md-tmpl` strong types):
  ```xml
  <recent_terminal_activity cwd="/workspace/ferrislm">
    <block id="4" engine="sandboxed_shell" cmd="cargo test -p flm-agent" status="failed" exit_code="101" duration_ms="1420">
      <diagnostic file="crates/flm-agent/src/tools/python/mod.rs" line="18" col="5" severity="error" code="E0432">
        unresolved import `flm_box::vfs::NoSuchType`
      </diagnostic>
    </block>
  </recent_terminal_activity>
  ```
- **Result**: If the user runs a build or script in the terminal, sees an error, and simply types _"fix this"_ in the chat composer, the agent **already has** the exact failing command, exit code, and `file:line:col` diagnostic in context, and can call `terminal_read(block_id=4)` if it needs the full stack trace!

### 4.3 Explicit User $\rightarrow$ Agent Sharing (`⚡ Fix with AI`, `📎 Attach Block`, & `terminal://` Quotes)

1. **Per-Block `[⚡ Fix with AI]` Button**:
   - Rendered automatically on any `TerminalCommandBlock` whose `status` is `Failed { exit_code }` or whose `diagnostics` is non-empty.
   - Clicking `[⚡ Fix with AI]` attaches `ContextAttachment::TerminalCommandBlock { session_id, block_id }` and submits a structured repair turn (`fix_terminal_error.tmpl.md` (planned, `prompts/commands/`)), prompting the agent to inspect the diagnostic spans, patch the offending files, and re-verify via `terminal_exec`.
2. **Per-Block `[📎 Attach to Prompt]` Pill**:
   - Adds a removable chip (`🖥 Block #4: $ cargo test (exit 101)`) to `ChatComposer`'s attachment tray (`app/lib/src/features/composer/`) without immediately submitting the turn, allowing the user to add extra instructions.
3. **Selection Quoting (`terminal://` Deep Links)**:
   - Selecting any text range inside a `TerminalCommandBlock` in `UserTerminalPane` opens `TrajectorySelectionToolbar` with **`Quote Terminal Selection`**, inserting:
     `[“error[E0432]: unresolved import...”](terminal://term_0001/block/4?lines=12-16)`
     into `ChatComposer`, which renders as an interactive `TerminalQuoteChip`.

---

## 5. UI/UX Architecture Across Desktop, Tablet, & Mobile (`app/`)

The terminal emulator is designed in the **ferrisLM Rust OS dark palette** (`#140806` deep oxblood-charcoal canvas, `#24100C` block header cards, `#F5ECE8` crisp monospace foreground, `#B7410E` rust-orange prompt accent, and calibrated 16/256/TrueColor ANSI spans via `crates/flm-markdown/src/ansi/mod.rs`).

### 5.1 Three Cohesive Placement Surfaces

1. **`StudioTab.terminal` in `StudioWorkbench` & `AdaptiveStudioSheet`**:
   - Added to `StudioTab` (`app/lib/src/features/studio/models/studio_tab.dart`) alongside `preview`, `source`, `activityConsole`, and `files`.
   - **Live Status Badge on Tab Header**:
     - Shows a pulsing rust-orange dot (`● Running`) while an agent or user command is active.
     - Shows a crimson badge (`⚠️ 1`) when the latest command block exited non-zero.
   - **On Mobile (`< 600 dp`)**: Opens inside the 3-snap-point `AdaptiveStudioSheet` (`Peek 45%` keeping `ChatComposer` interactive below so the user can chat while watching the terminal, `Expanded 92%`, `Full-Screen 100%`) plus a dedicated quick-key accessory bar above the soft keyboard (`Tab`, `Ctrl+C`, `↑`, `↓`, `|`, `/`, `-`, `~`, `Esc`).
   - **On Tablet (`600..1024 dp`) & Desktop (`>= 1024 dp`)**: Renders in the resizable right `StudioWorkbench` split pane or docks horizontally at the bottom of the center chat column (`Ctrl+\`` / `Cmd+J`).
2. **Inline Chat `TerminalExecutionCard` (`ToolVisualizationPayload::TerminalBlock`)**:
   - Whenever the agent invokes `shell`, `python`, or `terminal_exec`, the chat timeline renders a live `TerminalExecutionCard` bound to the same `TerminalBlockId`:
     - Displays the live-streaming tail (last 8 lines with ANSI colors), origin badge (`[🤖 Agent Shell]` or `[🐍 Agent Python]`), elapsed timer (`0.8s...`), `[⏹ Stop]` button while running, and `[↗ Open in Studio Terminal]` button to jump straight to `Block #N` in `UserTerminalPane`.
3. **Multi-Session & Split Tabs (`TerminalTabBar`)**:
   - Users can open multiple named terminal tabs (`term_0001: Workspace`, `term_0002: Server`, `term_0003: Python REPL`), switch engines per tab (`[📦 flm-box]` $\leftrightarrow$ `[🐍 Python REPL]` $\leftrightarrow$ `[🛡️ Sandboxed sh]` $\leftrightarrow$ `[💻 Full PTY]`), and toggle `[👁 Share with Agent: ON/OFF]` per tab (allowing private scratch terminals that are excluded from `Zone 2` and `terminal_read` when toggled `OFF`).

---

## 6. Security, Taint Propagation, & HITL Policy Gates

1. **Strict Scope & Policy Parity**:
   - `terminal_exec` and `terminal_send_input` enforce the exact same `FlmConfig::evaluate_shell_command` (`crates/flm-config/src/schema/schema_grants.rs`) and `CommandSafetyPolicy` (`crates/flm-box/src/policy.rs`) as `ShellTool` and `PythonTool`.
   - In `Standard` mode (`[shell].full_shell = false`), unallowlisted agent commands pause for interactive approval (`CommandApprovalCard`), while `[shell].full_shell = true` auto-approves non-denied commands while still hard-blocking catastrophic `deny_patterns` (`rm -rf /*`, `mkfs*`).
2. **Per-Tab Privacy Toggle (`share_with_agent: bool`)**:
   - Every `UserTerminalSession` has `share_with_agent: bool` (default `true`). If a user toggles `share_with_agent = false` on a sensitive terminal tab, `ContextPlanner` omits it from `<recent_terminal_activity>` and `terminal_read` / `terminal_exec` refuse access with `ToolError::PermissionDenied`.
3. **Dynamic Taint & Secret Scrubbing**:
   - All terminal scrollback read by the agent via `terminal_read` or `<recent_terminal_activity>` passes through credential/token redaction (`ShellEnvPolicy` secret values and `api_key` patterns) and propagates `TurnTaint` if the terminal executed network fetches (`curl`, `wget`, `http_fetch`) in the current session.

---

## 7. In-Depth Verification & Testing Strategy (`Track L92.E`)

Every layer of this architecture is paired with deterministic, non-vacuous tests:

1. **Rust Unit & Multi-Engine Integration Tests (`crates/flm-chat/tests/` & `crates/flm-agent/tests/`)**:
   - `test_terminal_dual_engine_and_command_blocks`: Verifies `FlmBox`, `MontyRepl`, `SandboxedShell`, and `SystemPty` execution inside `UserTerminalSession`, asserting `TerminalCommandBlock` creation, `SharedWorkspaceCwd` synchronization across `cd`, `MontyRepl` variable persistence across lines (`x = 21` $\rightarrow$ `x * 2 == 42`), and `TerminalDiagnosticSpan` extraction on Rust/Python errors.
   - `test_agent_execution_live_terminal_mirroring`: Verifies that running `ShellTool` and `PythonTool` (`print("step 1")`, `print("step 2")`) emits real-time `TerminalBlockStarted` $\rightarrow$ `TerminalOutputDelta` $\rightarrow$ `TerminalBlockFinished` events into `TerminalSessionHub` before the tool call returns.
   - `test_bidirectional_terminal_tools_and_zone2_digest`: Verifies `terminal_read`, `terminal_exec`, `terminal_send_input`, `share_with_agent = false` privacy refusal, and automatic `<recent_terminal_activity>` injection into `Zone 2` after a failing user command.
2. **LibAFL + Autarkie / Nautilus Grammar Fuzzing (`crates/flm-chat/` & `crates/flm-markdown/`)**:
   - Fuzzes the ANSI VT100/CSI escape parser, `flm-box` pipeline tokenizer, and `extract_terminal_diagnostics` parser with malformed CSI sequences, invalid UTF-8 splits, and pathological compiler output to guarantee zero panics and bounded $O(N)$ execution time.
3. **Flutter Widget & Visual Baseline Tests (`app/test/features/` & `user_terminal_pane_test.dart`)**:
   - Verifies `StudioTab.terminal` navigation, engine switcher chip (`FlmBox` / `MontyRepl` / `SandboxedShell` / `SystemPty`), `TerminalCommandBlock` cards, ANSI color spans, mobile soft-keyboard accessory bar (`Tab`, `Ctrl+C`, `↑`, `↓`, `|`), `[⚡ Fix with AI]` attachment flow, and `[👁 Share with Agent]` privacy toggle.
