# User Control Plane: Stop, Steer, See

> **Scope:** the user-facing half of agent execution — stopping anything at any time, steering a running
> turn, seeing what the agent is doing (shell commands, Python prints, tool arguments) collapsed by default,
> owning every spawned thing so nothing leaks, and sharing one workspace (`cwd`, terminals, attachments)
> between the user and the agent. Applies to CLI, FFI/Flutter and Web equally.
>
> **Companion documents:** [`async_task_lifecycle.md`](./async_task_lifecycle.md) owns the _agent-facing_
> half (park/wake, `AsyncHandle`, durable inbox, 15-minute check-ins, terminal-delivery guard). This document
> never introduces a second scheduler, inbox, ledger, or snapshot type; where it names a queue it says which
> existing one it replaces. [`persistence_and_resume.md`](./persistence_and_resume.md) owns the store layout.
>
> **Work queue:** Implemented & verified 2026-09-20 in **Track L75 (B–F)** (archived in [`docs/roadmap/TODO_archive_l69_l77.md`](../roadmap/TODO_archive_l69_l77.md)); slash-command extensions (`/ps`, `/stop`, `/permissions`, `/approve`, `/fewer-permission-prompts`) and `HookRegistry::dispatch` in `ChatApp` are tracked in **Track L78.F.2** and **Track L79.B.1** ([`TODO.md`](../../TODO.md)).

---

## 0. Current State at HEAD (verified 2026-09-21; Tracks L75 B–F & L80.B/H/J closed)

| Control Surface                                                           | Verified State (`HEAD`)                                                                                                                                                                         | Verification Test                                             |
| :------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------ |
| **Single-Tree Cancellation & Post-Cancel Ack (`§3, §5`)**                 | **Live (`L80.B.1`–`B.2`):** Every `await` selects on the `TaskOwnershipTree` `CancellationToken`; `run_post_cancel_ack_step` delivers `ToolOutcome::CancelledByUser` (`max_post_cancel_steps`). | `test_stop_reaches_tool`, `test_ownership_cascade`            |
| **Durable Resumable Approvals & `ask_question` (`§7`)**                   | **Live (`L80.B.3`):** `TABLE_PENDING_APPROVALS` persists before emit and resumes across restarts; Rust owns `TABLE_TURN_QUEUE` draining.                                                        | `test_pending_approval_durability`                            |
| **Mid-Turn Steering (`Interrupt`, `AfterCurrentTool`, `NextTurn`, `§4`)** | **Live (`L80.B.4` / `L80.H.2`):** `ChatApp::steer` and `cancel_tool_call` are wired across CLI (`/steer`, `turn_driver.rs`) and Flutter FFI (`steer_turn`).                                     | `test_steer_modes`, `test_cli_control`                        |
| **Lossless 22-Tag Event Stream & Live Tool Tail (`§6`)**                  | **Live (`L80.A.1` / `L80.H.1`):** Backpressured `ChatEvent` stream (`EventLoss` guard) and `decodeWireJson` 22-tag parity across Rust and Flutter.                                              | `test_event_stream_lossless`, `test_tool_stream`              |
| **Workspace `cwd`, Non-Zero Shell Exit, & Attachments (`§8`)**            | **Live (`L80.H.4` / `L80.J.1`–`J.3`):** `ShellTool` defaults to `workspace.root`, returns `Ok { exit_code }` on non-zero exit, and `ContextAttachment` stores SHA-256-verified bytes.           | `test_context_attachment_resolution`, `test_terminal_session` |

### 0.1 The 3-channel queue consolidation

The ten legacy control queues have been collapsed into the three canonical channels specified in **§2**: (1) `RunInboxSlot` (inbound async events), (2) `TurnControl` (`Stop`, `Steer`, `Approve`, `Answer`, `SendInput`, `Pause`, `Step`), and (3) backpressured `ChatEvent` outbound stream.

### 0.2 Track L80.B / L80.H / L80.J verification summary

Full verification logs archived in [`docs/roadmap/TODO_archive_l78_l81.md`](../roadmap/TODO_archive_l78_l81.md).

## 1. Principles

1. **Every `await` inside a turn is a `select!` over the turn's control channel.** Token streaming, tool
   dispatch, approval waits, question waits, subprocess waits. There is no code path in a turn that cannot be
   interrupted within one scheduler tick. (Today only token streaming can.)
2. **A user Stop is an observation, not a disappearance.** The model receives a typed
   `ToolOutcome::CancelledByUser { partial_output, elapsed }` and is allowed exactly one bounded step to
   acknowledge — never a silent end and never a fresh prefill that pretends nothing happened.
3. **Everything is visible, collapsed by default.** Shell commands, stdout/stderr, Python prints, tool
   arguments, progress: streamed live to CLI and UI as they happen, rendered as a one-line tail under a
   collapsed card, expandable on demand. Hidden means _folded_, never _dropped_.
4. **Every spawned thing has exactly one owner and dies with it.** Turn → tool call → subprocess (whole
   process group) → subagent → timer. Cancellation cascades down; completion reports up. A dropped handle is a
   compile-time error (`#[must_use]`) and a `Drop` that aborts.
5. **The user and the agent share one workspace.** One `WorkspaceContext { root, cwd }` per conversation; a
   `cd` in the user's terminal is the agent's next `cwd` and vice versa; attachments reference workspace paths
   and terminal ranges, never copies.
6. **Nothing here touches the decode loop.** All of this lives above the engine (AGENTS.md rule 15); bounded
   channels only; no allocation on the token path.

---

## 2. Three channels, one consumer each

```mermaid
flowchart LR
  subgraph In["Inbound (to the agent)"]
    UI["UI / CLI / FFI"] -->|"Cancel · Steer · Approval · Answer · SendInput"| TC["TurnControl (bounded mpsc, per active turn)"]
    BG["Tasks · Subagents · Timers · Scripts · Peers · Intents · Subscriptions"] -->|"terminal + milestone envelopes"| IN["RunInboxSlot (durable, per run) — async doc §7.3"]
  end
  TC --> LOOP["run_turn_generator (single select! consumer)"]
  IN -->|"drained once per turn start"| LOOP
  LOOP -->|"ChatEvent (backpressured)"| OUT["ChatEvent stream → CLI · FFI · Web"]
```

| Channel        | Lifetime                    | Durability                    | Consumer                                | Replaces                    |
| -------------- | --------------------------- | ----------------------------- | --------------------------------------- | --------------------------- |
| `TurnControl`  | one active turn             | transient (turn dies with it) | the turn task, in every `select!`       | queues 5, 7, 8, 10 above    |
| `RunInboxSlot` | one run, across turns       | journaled (async doc §9)      | the turn scheduler, once per turn start | queues 1–4 above            |
| `ChatEvent`    | one conversation subscriber | at-least-once, backpressured  | CLI renderer / FFI sink / Web worker    | queue 9 (drop-oldest) above |

```rust
/// Control messages the user (or a supervisor) can inject into a *running* turn.
pub enum TurnControl {
    Cancel { scope: CancellationScope, by: CancelInitiator },
    Steer { text: Arc<str>, mode: SteerMode },
    Approval { id: ApprovalId, decision: ApprovalDecision },
    Answer { id: QuestionId, answer: UserAnswer },
    SendInput { target: SubprocessId, bytes: Arc<[u8]> },
}

pub enum CancellationScope { Turn, ToolCall(ToolCallId), Task(AsyncHandle), Subagent(RunId), Terminal(TerminalId) }
pub enum CancelInitiator { User, Parent, Watchdog, Timeout, Shutdown }
pub enum SteerMode { Interrupt, AfterCurrentTool, NextTurn }
```

`TurnControl` is bounded (`TURN_CONTROL_CAPACITY`); the UI side never blocks on it — a full channel with a
pending `Cancel` is impossible because `Cancel` is delivered through the ownership tree's token (§5), not
through the channel. Only `Steer`/`Approval`/`Answer`/`SendInput` travel on the channel.

---

## 3. Stop semantics

### 3.1 What "stop" does at each scope

| Scope           | Mechanism                                                                                      | What the model sees next                                                                                                                                                                                                                                  |
| --------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Turn`          | cancel the turn's token → every child token cancels → turn task ends `FinishReason::Cancelled` | nothing this turn; the next user message starts a new turn (partial assistant text is persisted)                                                                                                                                                          |
| `ToolCall(id)`  | cancel the call's token; subprocess group killed (§3.3); partial stdout/stderr harvested       | `ToolOutcome::CancelledByUser { partial_stdout, partial_stderr, elapsed_ms }` as the tool result; **one** further model step (`MAX_POST_CANCEL_STEPS = 1`) to acknowledge, then the turn ends unless the model calls another tool the user did not cancel |
| `Task(handle)`  | async doc §5.2 `TerminalDeliveryGuard` → `Cancelled { by: User }` envelope in the inbox        | the envelope, at next turn start or on wake                                                                                                                                                                                                               |
| `Subagent(run)` | cascade through the child's ownership tree; `SubagentReported { CancelledByUser }`             | the report envelope                                                                                                                                                                                                                                       |
| `Terminal(id)`  | kill the user terminal's process group; scrollback retained                                    | nothing (user-owned)                                                                                                                                                                                                                                      |

### 3.2 The cancelled observation

```rust
pub enum ToolOutcome {
    Completed { output: ToolOutput },
    Failed { error: ToolError },
    TimedOut { partial: PartialOutput, timeout_ms: u64 },
    CancelledByUser { partial: PartialOutput, elapsed_ms: u64, by: CancelInitiator },
}
pub struct PartialOutput { pub stdout: Arc<str>, pub stderr: Arc<str>, pub truncated: bool }
```

Rendered to the model through `prompts/tools/tool_result_cancelled.tmpl.md` (md-tmpl, typed frontmatter), under
the same `ToolOutputBudgetGuard` as any tool result. `ToolError::Cancelled { name }` is deleted — a cancellation
is an outcome, not an error.

### 3.3 Subprocesses

- Spawn with `process_group(0)` (Unix `CommandExt`), a Job Object with `KILL_ON_JOB_CLOSE` on Windows, an
  `AbortController` on Web (async doc §8).
- On cancel or timeout: `SIGTERM` to the group, wait `SUBPROCESS_TERM_GRACE`, then `SIGKILL`; reap; harvest the
  ring-buffered partial output. Grandchildren cannot survive.
- One subprocess runner (`flm-chat/src/scripts/runner/mod.rs` `pump_lines` is the surviving implementation; the
  `ShellTool` inline spawn is deleted — AGENTS.md rule 23). The runner emits `ToolStreamEvent`s (§6) and honours
  the owning token.

### 3.4 Approvals and questions under stop

An approval or question wait is `select!(control.recv(), token.cancelled())`. Cancel → the pending record is
removed from `TABLE_PENDING_APPROVALS` / marked `Withdrawn`, the UI receives `ApprovalWithdrawn { id }`, and
the tool result is `CancelledByUser`. A turn can no longer hang in `appr_rx.await`.

---

## 4. Steering

`SteerMode::Interrupt` cancels the _current tool call_ (not the turn), delivers `CancelledByUser`, and appends
the steer text as a `<user_steer>` content part to the observation so the model reacts in its one
acknowledgement step. `AfterCurrentTool` queues the text as the next observation. `NextTurn` writes to
`TABLE_TURN_QUEUE` (§7) — the existing queue semantics, now durable and drained by Rust so CLI and headless
runs behave like the app.

---

## 5. Ownership tree

```rust
pub enum OwnedTaskKind { Turn { run: RunId }, ToolCall { id: ToolCallId }, Subprocess { pid: u32, pgid: u32 },
                         Subagent { run: RunId }, Timer { id: TimerId }, Terminal { id: TerminalId }, Watchdog }

#[must_use = "an OwnedTask that is dropped is aborted"]
pub struct OwnedTask { token: CancellationToken, join: AbortOnDropHandle<()>, kind: OwnedTaskKind }

pub struct TaskOwnershipTree { root: CancellationToken, nodes: /* lock-free map */ RunId → SmallVec<[OwnedTask; MAX_OWNED_PER_RUN]> }
impl TaskOwnershipTree {
    pub fn spawn_owned<F>(&self, parent: OwnerId, kind: OwnedTaskKind, fut: F) -> Result<OwnedTaskId, SpawnError>;
    pub fn cancel(&self, scope: CancellationScope, by: CancelInitiator);
}
```

- Every `tokio::spawn` / `spawn_detached` in `flm-chat` and `flm-agent` goes through `spawn_owned`; the bare
  functions are deleted so a new call site cannot bypass the tree (`grep -rn "tokio::spawn(" crates/flm-chat/src
crates/flm-agent/src` must be empty except inside `ownership.rs`).
- Child tokens are `parent.child_token()`; cancelling a run cancels its tools, their subprocesses, its
  subagents and their trees. Completion removes the node; a `Drop` of the tree cancels the root.
- The `SubagentSupervisor` cancel cascade that already exists (`subagent.rs:137-171,359-378`) becomes the
  `Subagent` branch of this tree instead of a parallel structure.
- The `AgentActivitySnapshot` (async doc §10) is _derived_ from the tree — no second bookkeeping.

---

## 6. Visibility

### 6.1 Streamed tool output

```rust
pub enum ToolStreamEvent { Stdout(Arc<str>), Stderr(Arc<str>), PythonPrint(Arc<str>),
                           Progress { done: u32, total: Option<u32>, label: Arc<str> } }
pub enum Visibility { CollapsedByDefault, ExpandedByDefault, Hidden /* still stored, never rendered inline */ }
// ChatEvent::ToolStream { call_id: ToolCallId, seq: u64, event: ToolStreamEvent, visibility: Visibility }
```

- `Tool::execute` receives a `ToolCtx { sink: ToolOutputSink, token: CancellationToken, workspace: WorkspaceContext }`.
  The sink writes into the single-owner `LogRingBuffer` (async doc §7.3) **and** emits `ToolStream` events with a
  monotone `seq`, coalesced to at most one event per `TOOL_STREAM_FLUSH_MS` per call.
- Python: `PrintWriter` flushes to the sink at every interpreter suspension point instead of collecting a string.
- Defaults: `shell`/`python` → `CollapsedByDefault`; `file_read` → `Hidden` (the result card already shows it);
  `Progress` always updates the collapsed header line.

### 6.2 Rendering

- **Flutter:** `ToolExecution.liveTail` (bounded, `TOOL_CARD_TAIL_LINES`) shown as the last line under the
  collapsed card header with a spinner; expand shows the full ring buffer with stdout/stderr colouring; a
  "Stop" affordance on every running card sends `Cancel { ToolCall(id), User }`.
- **CLI:** dim, indented tail under `⚙ shell: <command>`; `--verbose` expands; Ctrl-C once = `Cancel(ToolCall)`
  if a tool is running else `Cancel(Turn)`; Ctrl-C twice = exit. `flm chat` renders tool calls/results as
  one-liners (today it swallows them).
- **Approvals:** unchanged card, plus `ApprovalWithdrawn`.

### 6.3 Lossless FFI stream

Every Dart turn stream (`send`, `regenerate`, `edit_and_branch`, `interrupt_and_send_now`, `start_run`,
`attach_resumed_turn_stream`) is a `StreamSink<String>` whose items are the events' `WireTurnEvent` JSON. Each
stream carries its own payloads, so concurrent conversations never decode one another's events, and the
unbounded FRB port never drops. A bounded transport that has to drop events emits a typed
`ChatEvent::EventLoss { dropped: u32, since_seq: u64 }` marker **instead of** silently discarding — the UI can
resynchronise from the store (events are journaled).

---

## 7. Durable approvals, questions, and the turn queue

Two tables in the existing `redb` store (`persistence_and_resume.md` §3):

| Table                     | Key              | Value                                                                  | Written                                 |
| ------------------------- | ---------------- | ---------------------------------------------------------------------- | --------------------------------------- |
| `TABLE_PENDING_APPROVALS` | `approval_id`    | `PendingApproval { conv, run, tool_call, preview, requested_at, ttl }` | **before** `ApprovalRequest` is emitted |
| `TABLE_TURN_QUEUE`        | `(conv_id, seq)` | `QueuedUserInput { text, attachments, mode, enqueued_at }`             | **before** the enqueue call returns     |

On mount, pending approvals are re-emitted as events (or expired if past `ttl`, delivering `Denied { reason:
Expired }` to the resumed turn); the queue is drained by the Rust dispatcher, never by Dart. Questions
(`qst_*`) are handles in the async ledger and need no extra table.

---

## 8. Shared workspace: `cwd`, terminals, attachments

### 8.1 `WorkspaceContext`

`WorkspaceContext { root: WorkspaceRootId, cwd: RelativePathBuf }` lives in `SessionState` (TODO L73.A.1) and
is passed by reference in `ToolCtx`. A `cd` from either the agent's `shell` tool or the user's terminal
updates it (debounced session-state write). Containment is checked once, in `FsSandbox::resolve_sandboxed`,
for both parties — the user file browser stops building its own unsandboxed root (`flm-ffi/src/api/workspace/mod.rs:184`).

### 8.2 User terminal sessions

```rust
pub enum TerminalKind { Bash /* flm-box on mobile/web, native sh on desktop */, Python /* monty */ }
pub struct UserTerminalSession {
    id: TerminalId, kind: TerminalKind, workspace: WorkspaceContext,
    scrollback: LogRingBuffer<MAX_TERMINAL_SCROLLBACK_BYTES>, history: BoundedVec<Arc<str>, MAX_TERMINAL_HISTORY>,
    child: OwnedTask, // Subprocess { pgid } or the monty interpreter task
}
```

- FFI: `terminal_open(kind) -> TerminalId`, `terminal_write(id, bytes)`, `terminal_stream(id) -> Stream<TerminalChunk>`,
  `terminal_resize(id, cols, rows)`, `terminal_close(id)`. CLI: `/term [bash|py]`, `/cd <path>`, `/pwd`.
- Persistence: `TABLE_TERMINAL_SESSIONS` stores kind, workspace, history and the scrollback tail; the process is
  not resurrected on restart, the session is (restored `cwd`, history, scrollback marked `[restarted]`).
- Same policy as the agent's `shell` tool for denylisted commands and paths — the user is not sandbox-exempt on
  mobile; on desktop the policy may be `Yolo` per config.

### 8.3 `ContextAttachment`

```rust
pub enum ContextAttachment {
    File { root: WorkspaceRootId, path: RelativePathBuf, range: Option<ByteRange>, hash: ContentHash },
    DirListing { root: WorkspaceRootId, path: RelativePathBuf, depth: u8 },
    TerminalOutput { session: TerminalId, range: LineRange },
    ToolOutput { call_id: ToolCallId },
    Artifact { id: ArtifactId, version: u32 },
}
pub struct UserInput { pub text: Arc<str>, pub attachments: Vec<ContextAttachment>, pub media: Vec<AttachmentRef> }
```

- Resolution happens in **one** place, `prepare_turn_request` (Rust), so CLI and app share it: bytes are read
  through `FsSandbox`, rendered by `crates/flm-chat/src/turn/context_attachment.rs` (plain `format!` blocks — no prompt template) under a per-attachment and per-turn
  byte budget (`MAX_ATTACHMENT_BYTES`, `MAX_TURN_ATTACHMENT_BYTES`; the async doc's store-and-pointer rule applies
  above the cap: store the blob, inline the head, give the model the path).
- Dart stops minting `@artifact:file_*` handles and `hash_<hashCode>` pseudo-hashes; the composer sends the typed
  DTO. `/attach file:<p>[:a-b]`, `/attach term:<id>[:last-N]`, `/attach tool:<call_id>`, `/attach dir:<p>` in the CLI.
- The file browser gains "Attach" on files, directories and selections, and a terminal pane gains "Attach last N
  lines".

---

## 9. CLI parity checklist

Ctrl-C scopes (§6.2) · `/steer <text>` (`Interrupt`) · `/queue <text>` (`NextTurn`) · approval prompts in both
`flm chat` and `flm agent` · one-line tool call/result rendering with live tail · `/term`, `/cd`, `/pwd`,
`/attach …` · `flm tasks` (async doc §10) · `spawn_blocking` for every stdin read. Every item ships with a
PTY-free unit test that drives the renderer with synthetic events.

---

## 10. Tests and sequencing

Per AGENTS.md rule 20 every test below is shown red against the defect it covers before it counts.

| Order | Item (TODO)                     | Acceptance (command)                                                                                                            |
| ----- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| 1     | L75.B.1 stop reaches tools      | `cargo test -p flm-chat --test test_stop_reaches_tool` — stop at 100 ms into a 2 s tool → 1 `generate` call, cancelled < 500 ms |
| 2     | L75.B.2 cancelled observation   | `cargo test -p flm-agent --test test_cancel_observation` — next prompt contains `cancelled_by_user` + partial stdout            |
| 3     | L75.D.1 ownership tree          | `cargo test -p flm-agent --test test_ownership_cascade` — `sh -c 'sleep 30 & sleep 30'`, cancel run, both pids gone < 200 ms    |
| 4     | L75.C.1 streamed output         | `cargo test -p flm-chat --test test_tool_stream` — 3 `ToolStream{Stdout}` before `ToolResult`                                   |
| 5     | L75.B.3 durable approvals/queue | `cargo test -p flm-chat --test test_pending_approval_durability` — reopen store, approval re-emitted                            |
| 6     | L75.E.\* terminal + attachments | `cargo test -p flm-chat --test test_context_attachment_resolution` — attached `TerminalOutput` appears verbatim in prompt       |
| 7     | L75.B.4 CLI                     | `cargo test -p flm-cli --test test_cli_control` — synthetic Ctrl-C stops a tool; `ApprovalRequest` rendered in `flm chat`       |

Open questions: (1) should `MAX_POST_CANCEL_STEPS` be a config field (`[agent].post_cancel_steps`) or a const?
(2) On Web, `TerminalKind::Bash` is `flm-box` only — confirm `flm-box` exposes a persistent session API or add one.

---

## 11. Unified Keyboard Interaction Architecture & Keybindings Subsystem (CLI, TUI, Desktop & Web UI)

### 11.1 Architectural Principle: Zero-Drift Single Source of Interaction Truth (SSOT)

In multi-surface agent platforms (native terminal CLI/TUI, Flutter desktop/mobile, and WebGPU browser worker), keyboard interaction and composer state frequently suffer from four structural failure modes:

1. **Configuration Split-Brain**: Introducing a standalone `keybindings.json` outside `agent.toml` duplicates precedence resolution, breaks `ConfigPatch` UI editing, and drifts from `flm-config`'s provenance tracking (`L84.A.1`).
2. **Duplicated Chord & Modal State Machines**: Implementing one chord parser / pending-prefix timeout (`Ctrl+X Ctrl+E`, `Esc Esc`) in Rust for the CLI and a second in Dart for Flutter guarantees behavioral drift across platforms (`Cmd` vs `Ctrl`, Vim `NORMAL`/`INSERT` transitions, modal context priority).
3. **Duplicated Composer Buffer & Completion Logic**: Maintaining separate history stacks, prompt stashes, multiline continuation detectors, and `/slash` + `@file` autocomplete engines in `flm-cli` (`ReplEditor`) and Dart (`ChatComposer`) forces every UX improvement to be written and debugged twice.
4. **Untestable PTY / GUI Timing Races**: Tying keystroke handling directly to OS PTYs or Flutter widget trees makes chord timeouts, `$EDITOR` raw-mode suspension, and interrupt cascades slow or flaky to test.

**The `ferrisLM` Invariant:** Every interactive surface (`flm-cli` REPL, `flm tui`, Flutter Desktop/Mobile via `flm-ffi`, and Web via `flm-web`) is a **thin, stateless I/O projection** over a single pure-Rust **`InteractionEngine`** (`crates/flm-chat/src/`, planned `interaction` module) configured by `flm-config` (`[keybindings]` in `agent.toml` + lossless Claude Code `keybindings.json` import).

```mermaid
flowchart TD
  subgraph Config["1. Configuration & Precedence Layer (crates/flm-config)"]
    ATOML["agent.toml / .flm/agent.toml ([keybindings.<context>])"]
    CCJSON["Optional keybindings.json (Claude Code 17->7 Context Importer)"]
    KCFG["KeybindingConfig (Validated, Safety-Locked, Env-Diagnosed)"]
    ATOML --> KCFG
    CCJSON --> KCFG
  end

  subgraph Core["2. Shared Rust InteractionEngine (crates/flm-chat)"]
    CHORD["KeyChordStateMachine (Chords · Double-Tap · PrimaryMod · Vim Modes)"]
    CTX["ContextStack (Confirmation > Autocomplete > HistorySearch > DiffAndRewind > ModalPicker > Chat > Global)"]
    BUF["SharedComposerBuffer (UTF-8 Graphemes · Multiline Detector · FIFO/LIFO Stash · HistorySearch · CompletionEngine)"]
    EXEC["KeyActionExecutor (ChatApp · TurnControl · Taint-Aware Approvals · Background Detach)"]
    CHORD --> CTX
    CTX --> BUF
    CTX --> EXEC
  end

  KCFG --> CHORD

  subgraph CLI["3A. Terminal Surface (crates/flm-cli)"]
    CTERM["TerminalIo Trait (CrosstermTerminalIo | ScriptedMemoryTerminalIo)"]
    EDRUN["ExternalEditorRunner Trait ($VISUAL/$EDITOR | ScriptedBufferEditorRunner)"]
    CTERM -->|"RawKeyEvent + timestamp_ms"| CHORD
    EXEC -->|"InteractionEffect / SuspendRawMode"| CTERM
    EXEC -->|"OpenExternalEditor"| EDRUN
  end

  subgraph GUI["3B. Flutter & Web Surface (app/ · crates/flm-ffi · crates/flm-web)"]
    FFI["FFI / Worker Bridge (handle_key_event · get_keybindings_snapshot)"]
    DART["Thin Flutter KeyboardShortcutsHandler & ChatComposer View"]
    HELP["ShortcutsHelpDialog & KeybindingsSettingsCard (Driven by SSOT)"]
    DART -->|"RawKeyEvent"| FFI
    FFI --> CHORD
    EXEC -->|"InteractionEffect (BufferSnapshot + UiAction)"| FFI
    FFI --> DART
    KCFG --> HELP
  end
```

---

### 11.2 The Five-Layer Unified Interaction Stack

#### Layer 1: Configuration, Claude Code Compatibility & Environment Diagnostics (`crates/flm-config/src/`, planned `keybindings` module)

- **Primary SSOT in `agent.toml` (`[keybindings]`)**:
  - Integrated directly into `FlmConfig` (`crates/flm-config/src/schema/mod.rs`) and merged across Default $\to$ User (`~/.config/ferrislm/agent.toml`) $\to$ Workspace (`.flm/agent.toml`) $\to$ Local (`agent.local.toml`) via `L84.A.1`'s exhaustive layer merge with per-key provenance tracking.
  - Supports explicit unbinding via `"none"` / `null` (matching `null` in JSON) and multiple chord bindings per action (`["ctrl+g", "ctrl+x ctrl+e"]`).
- **Lossless Claude Code `keybindings.json` Importer & Overlay**:
  - `KeybindingConfig::from_claude_code_json(raw: &str) -> Result<(KeybindingConfig, Vec<KeybindingDiagnostic>)>` parses Claude Code's `$schema` / `bindings` array format (`~/.config/ferrislm/keybindings.json` or `flm config import-keybindings ~/.claude/keybindings.json`).
  - Automatically collapses Claude Code's 17 redundant contexts into `ferrisLM`'s **7 orthogonal `KeyContext` variants** (`Select`, `ModelPicker`, `ThemePicker`, `Plugin`, `Settings`, `Help`, and `Tabs` map cleanly to `KeyContext::ModalPicker`; `DiffDialog`, `MessageSelector`, and `Transcript` map to `KeyContext::DiffAndRewind`).
- **Hard-Reserved Safety Invariants (`KeybindingConfig::validate`)**:
  - `Ctrl+C` (`KeyAction::AppInterrupt`: 1st press cancels active `ToolCall` or `Turn`; 2nd press within `DOUBLE_SIGINT_EXIT_WINDOW_MS = 2000` exits) and `Ctrl+D` (`KeyAction::AppExit` on empty buffer) are **safety-locked**. Any config attempting to rebind `Ctrl+C` or `Ctrl+D` to a non-interrupt action is rejected with `KeybindingDiagnostic::ReservedSafetyKey`.
- **Terminal Multiplexer & OS Conflict Diagnostics (`KeybindingConfig::diagnose_environment`)**:
  - Inspects an injected `EnvProbe { is_tmux: bool, is_gnu_screen: bool, is_unix_tty: bool, platform: HostPlatform }` and emits structured diagnostics in `flm doctor`, `/keybindings`, and the Flutter Settings UI whenever:
    - `$TMUX` is active and a binding uses `Ctrl+B` without prefix escaping (recommending `Ctrl+Shift+B` for `task:background`),
    - `$STY` (GNU Screen) is active and a binding uses `Ctrl+A`,
    - `Ctrl+Z` (`SIGTSTP`) or `Ctrl+S` (XON/XOFF flow control in cooked mode) conflicts with terminal line discipline.

#### Layer 2: Pure-Rust `InteractionEngine` (`crates/flm-chat/src/`, planned `interaction` module)

To maximize code reuse between CLI/TUI and Flutter UI, **all stateful keystroke interpretation and composer state live in `flm-chat`**, not in `flm-cli` or Dart:

1. **`KeyChordStateMachine`**:
   - Consumes `(RawKeyEvent, timestamp_ms: u64)` (no wall-clock `Instant::now()` inside the state machine).
   - Resolves `PrimaryMod` (`Meta`/`⌘` on macOS GUI, `Ctrl` on Linux/Windows/Terminal).
   - Tracks multi-step chords (`PendingChord { first: Keystroke, expires_at_ms: timestamp_ms + 1000 }`, e.g. `ctrl+x` $\to$ `ctrl+e`) and double-tap sequences (`Esc Esc` within `400 ms` $\to$ `KeyAction::ChatRewindPicker`; `Ctrl+C Ctrl+C` within `2000 ms` $\to$ `KeyAction::AppForceExit`).
   - Supports optional modal editing (`EditMode::{Standard, VimInsert, VimNormal}` toggled via `/vim` or `[keybindings].vim_mode = true`): in `VimInsert`, `Escape` transitions to `VimNormal` instead of firing `ChatCancel`; in `VimNormal`, `i`/`a`/`o` enter `VimInsert`, `:w` / `Enter` submits, and `j`/`k`/`w`/`b`/`0`/`$`/`dd` edit `SharedComposerBuffer`.
2. **`SharedComposerBuffer`**:
   - Owns the UTF-8 draft string, grapheme-cluster-aligned cursor/selection byte offsets, and attached `Vec<ContextAttachment>`.
   - **Automatic Multiline Continuation (`needs_multiline_continuation`)**: Detects unclosed triple-backtick code fences (` ``` `), unclosed brackets/quotes `(`, `[`, `{`, or a trailing `\`, inserting a newline on `Enter` automatically without forcing the user to type `\` at the end of every line.
   - **Unified `PromptStashStack` (`Ctrl+S` / `Ctrl+U`)**: Pushes/pops `StashedDraft { text, cursor_offset, attachments, timestamp_ms }` so users can stash a half-written prompt, run `/status` or a quick question, and restore their exact draft and cursor position.
   - **Unified `PromptHistoryState` & Reverse Incremental Search (`Ctrl+R` / `Ctrl+S`)**: Exposes live query buffer, matched history entry index, and UTF-8 byte highlight spans (`Vec<Range<usize>>`) to both the CLI prompt line and Flutter composer.
   - **Unified `CompletionEngine`**: Computes ranked `CompletionCandidate` items (command name, description, replacement span) across all 49 built-in slash commands (`flm_agent::commands::ALL_SLASH_COMMAND_NAMES`), dynamic skills (`SkillLoader`), subcommand arguments (`/think`, `/compact`, `/rewind`, `/mode`), `@file:` workspace paths, `@term:` sessions, and active task IDs.
3. **`KeyActionExecutor` & Taint-Aware Security Gates**:
   - Executes `KeyAction` directly against `ChatApp`, `TurnControl`, `SessionExecutionMode`, and `AsyncExecutionContext`:
     - `KeyAction::ChatCycleMode` (`Shift+Tab`): Cycles `SessionExecutionMode::Standard` $\to$ `PlanReadOnly` $\to$ `Yolo`, updating both the backend `SandboxPolicy` and the UI/CLI mode badge.
     - `KeyAction::TaskBackground` (`Ctrl+Shift+B` / `Ctrl+B`): Promotes an active foreground tool call (`shell`, `python`, `spawn_subagent`) into `AsyncExecutionContext` (`PendingAsync`) mid-execution, immediately unblocking the composer while the task continues in the background.
     - **Taint-Gated HITL Confirmation (`Confirmation` context)**: When an `ApprovalRequest` is pending while `TurnTaint > TurnTaint::Trusted` (the turn ingested `Provenance::Network` or `Provenance::UntrustedMcp`), `KeyActionExecutor` **locks out** `KeyAction::ConfirmAlways` (`a`) and `Shift+Tab` (`Yolo` escalation) for `Permission::{Dangerous, Network, ConfigWrite}`, requiring an explicit per-call `ConfirmYes` (`y`) and binding `Ctrl+E` (`KeyAction::ConfirmExplainTaint`) to expand the full taint provenance chain (`source tool -> observation ID -> sink command`).

#### Layer 3: Cross-Surface FFI & Web Worker Bridge (`crates/flm-ffi/src/api/`, planned `keybindings` module; `crates/flm-web`)

- Exposes a minimal, strongly-typed surface over `flutter_rust_bridge` and the WebGPU worker protocol:
  - `get_keybindings_snapshot() -> KeybindingSnapshotDto` (resolved bindings per context, human-readable platform shortcut badges, and active `KeybindingDiagnostic` warnings).
  - `handle_composer_key_event(conv_id: String, event: RawKeyEventDto) -> InteractionEffectDto` (executes the Rust `InteractionEngine` step and returns the updated `ComposerBufferSnapshotDto`, active `CompletionPopupDto`, and any triggered `KeyAction`).
  - `dispatch_key_action(conv_id: String, action: KeyActionDto) -> Result<KeyActionResultDto, FfiError>`.

#### Layer 4: Terminal Raw-Mode Driver & `$EDITOR` Roundtrip (`crates/flm-cli/src/cmd/turn_driver.rs`, `repl_editor.rs`)

- Abstracts terminal hardware behind a `TerminalIo` trait (`CrosstermTerminalIo` for TTYs, `CookedLineReaderIo` automatic fallback when `!stdin.is_terminal()` for pipes/CI, and `ScriptedMemoryTerminalIo` for deterministic unit tests).
- Wraps raw mode in an RAII `RawModeSessionGuard` whose `Drop` implementation restores cooked mode and cursor visibility even on panic or `Ctrl+G` `$EDITOR` suspension.
- **External `$EDITOR` Roundtrip (`Ctrl+G` / `Ctrl+X Ctrl+E`)**:
  1. Drops `RawModeSessionGuard` (restoring canonical TTY mode and cursor visibility),
  2. Writes current `SharedComposerBuffer` text to a `0600` temp file `flm-prompt-<conv_id>.md`,
  3. Invokes `ExternalEditorRunner::edit(&temp_path)` (`$VISUAL` $\to$ `$EDITOR` $\to$ `vi`),
  4. Reads the modified UTF-8 buffer back into `SharedComposerBuffer` (placing cursor at EOF), deletes the temp file, re-acquires `RawModeSessionGuard`, and redraws the prompt.

#### Layer 5: Thin Flutter Desktop/Web View (`app/lib/src/features/layout/presentation/keyboard_shortcuts_handler.dart`)

- Replaces hardcoded `LogicalKeyboardKey` `if/else` ladders in `keyboard_shortcuts_handler.dart` and `shortcuts_help_dialog.dart` with lookups against `KeybindingSnapshotDto` streamed from `flm-ffi`.
- Adds a **`KeybindingsSettingsCard`** in `AssistantSettingsPage` showing all 7 contexts, live conflict badges (`tmux`/`screen`/duplicate chord warnings), one-click **"Import Claude Code `keybindings.json`"** preset, and per-action chord recording.

---

### 11.3 The 7 Canonical Contexts & Complete Action Matrix

By consolidating Claude Code's 17 overlapping contexts into **7 orthogonal contexts**, every modal and non-modal surface has a deterministic priority order (`Confirmation` > `Autocomplete` > `HistorySearch` > `DiffAndRewind` > `ModalPicker` > `Chat` > `Global`):

|    Priority     | `KeyContext` (Consolidates Claude Code Contexts)                                                  | Canonical `KeyAction` Variants & Default Bindings (`PrimaryMod` = `⌘` on macOS GUI, `Ctrl` on Linux/Win/CLI)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| :-------------: | :------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1 (Highest)** | **`Confirmation`** _(Confirmation)_                                                               | `ConfirmYes` (`Y`, `Enter`) · `ConfirmNo` (`N`, `Escape`) · `ConfirmAlways` (`A`, locked when `TurnTaint > Trusted`) · `ConfirmCycleMode` (`Shift+Tab`) · `ConfirmExplainTaint` (`Ctrl+E`) · `ConfirmNextOption` (`Tab`, `Down`) · `ConfirmPrevOption` (`Shift+Tab`, `Up`)                                                                                                                                                                                                                                                                                                                              |
|      **2**      | **`Autocomplete`** _(Autocomplete)_                                                               | `AutocompleteAccept` (`Tab`, `Enter`) · `AutocompleteDismiss` (`Escape`) · `AutocompleteNext` (`Down`, `Ctrl+N`) · `AutocompletePrev` (`Up`, `Ctrl+P`)                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|      **3**      | **`HistorySearch`** _(HistorySearch)_                                                             | `HistorySearchNext` (`Ctrl+R`) · `HistorySearchPrev` (`Ctrl+S`) · `HistorySearchAccept` (`Enter`) · `HistorySearchInsert` (`Tab`) · `HistorySearchCancel` (`Escape`, `Ctrl+G`)                                                                                                                                                                                                                                                                                                                                                                                                                          |
|      **4**      | **`DiffAndRewind`** _(DiffDialog, MessageSelector, Transcript)_                                   | `RewindSelectMode` (`1` Both · `2` Conversation · `3` Code · `4` Summarize) · `DiffNextFile` (`Right`, `L`) · `DiffPrevFile` (`Left`, `H`) · `DiffNextHunk` (`Down`, `J`) · `DiffPrevHunk` (`Up`, `K`) · `TranscriptToggleFold` (`Ctrl+O`) · `TranscriptExpandAll` (`Ctrl+E`) · `DiffClose` (`Escape`, `Q`)                                                                                                                                                                                                                                                                                             |
|      **5**      | **`ModalPicker`** _(Select, ModelPicker, ThemePicker, Settings, Help, Tabs, Plugin, Attachments)_ | `PickerNext` (`Down`, `Ctrl+N`, `J`) · `PickerPrev` (`Up`, `Ctrl+P`, `K`) · `PickerAccept` (`Enter`) · `PickerToggleSelect` (`Space`) · `PickerRemoveItem` (`Backspace`, `Delete`) · `PickerNextTab` (`Tab`, `Right`) · `PickerPrevTab` (`Shift+Tab`, `Left`) · `PickerDismiss` (`Escape`)                                                                                                                                                                                                                                                                                                              |
|      **6**      | **`Chat`** _(Chat, Task)_                                                                         | `ChatSubmit` (`Enter`) · `ChatNewline` (`Shift+Enter`, `Ctrl+J`, `Alt+Enter`) · `ChatCancelOrClear` (`Escape`) · `ChatRewindPicker` (`Escape Escape` `< 400ms`) · `ChatCycleMode` (`Shift+Tab`) · `ChatExternalEditor` (`Ctrl+G`, `Ctrl+X Ctrl+E`) · `ChatStashPush` (`Ctrl+S`) · `ChatStashPop` (`Ctrl+U`) · `ChatPasteImage` (`Ctrl+V`, `Alt+V`) · `ChatThinkingToggle` (`Alt+T`, `PrimaryMod+Shift+T`) · `ChatModelPicker` (`Alt+P`, `PrimaryMod+Shift+M`) · `ChatHistoryPrev` (`Up`) · `ChatHistoryNext` (`Down`) · `TaskBackground` (`Ctrl+Shift+B`, `Ctrl+B`) · `ChatQueueSteer` (`Ctrl+X Enter`) |
| **7 (Lowest)**  | **`Global`** _(Global, Footer)_                                                                   | `AppInterrupt` (**Reserved `Ctrl+C`**) · `AppForceExit` (**Reserved `Ctrl+C Ctrl+C` `< 2s`**) · `AppExit` (**Reserved `Ctrl+D`** on empty buffer) · `AppCommandPalette` (`PrimaryMod+K`) · `AppNewConversation` (`PrimaryMod+N`) · `AppSearchConversations` (`PrimaryMod+F`) · `AppClearScreen` (`Ctrl+L`) · `AppToggleTranscript` (`Ctrl+O`) · `AppToggleLeftRail` (`PrimaryMod+B` GUI) · `AppToggleRightInspector` (`PrimaryMod+J` GUI) · `AppShortcutsHelp` (`PrimaryMod+/`, `?` when empty) · `AppWorkbenchTab1`..`6` (`PrimaryMod+1`..`6`)                                                         |

---

### 11.4 Prioritized MVP Implementation Roadmap

1. **P0 — MVP Must-Haves (Core Daily Loop & Zero-Drift Foundation)**:
   - **`flm-config::keybindings`**: `[keybindings]` table in `agent.toml`, Claude Code `keybindings.json` 17$\to$7 context importer, `Ctrl+C`/`Ctrl+D` safety locks, and `$TMUX`/`$STY`/`SIGTSTP` environment conflict diagnostics (`flm doctor`&`/keybindings`).
   - **`flm-chat::interaction::InteractionEngine`**: Pure-Rust `KeyChordStateMachine`, `SharedComposerBuffer` (UTF-8 grapheme cursor, automatic multiline continuation, `PromptStashStack`, `PromptHistoryState` reverse search, unified `CompletionEngine`), and `KeyActionExecutor` (including taint-gated confirmation locks on `TurnTaint > Trusted`).
   - **`flm-cli` Raw-Mode `TerminalIo` + `ExternalEditorRunner`**: `crossterm` event stream replacing cooked `read_line`, single-keystroke approvals (`y`/`n`/`a`/`e`), `Shift+Tab` mode cycling, `Ctrl+R` reverse search, `Ctrl+G` `$EDITOR` roundtripping with `RawModeSessionGuard`, and `Ctrl+Shift+B` background task promotion.
   - **Flutter Dynamic Keybindings via `flm-ffi`**: Wire `KeyboardShortcutsHandler`, `ChatComposer`, and `ShortcutsHelpDialog` to `KeybindingSnapshotDto` and `InteractionEngine` (`Shift+Tab` mode chip cycling, `Alt+T` thinking toggle, `Esc` turn cancel / draft clear, `Ctrl+S`/`Ctrl+U` draft stash, `Ctrl+R` inline composer history search).
2. **P1 — Power-User Post-MVP Extensions**:
   - **Interactive 4-Way `/rewind` (`Esc Esc` / `DiffAndRewind`)**: Visual timeline selector in CLI and Flutter offering `Both`, `ConversationOnly`, `CodeOnly` (via `WorkspaceCheckpointStore`), and `SummarizeFromHere`.
   - **Clipboard Image Paste (`Ctrl+V` / `Alt+V`)**: Direct clipboard bitmap ingestion into `AttachmentStore` across CLI and Flutter.
   - **Optional Vim Modal Composer (`/vim`)**: `VimInsert` / `VimNormal` motion & operator state machine inside `SharedComposerBuffer`.

---

### 11.5 Testing & Testability Architecture (Deterministic, Zero-PTY-Flake, Cross-Surface Parity)

To guarantee that keybindings, multi-key chords, terminal raw-mode transitions, and GUI shortcuts never regress or require flaky OS-level sleeps, the subsystem is designed around **four testability seams**:

1. **Pure Synchronous `InteractionEngine::step(event, now_ms)` Seam (Zero-Sleep Time Travel)**:
   - `KeyChordStateMachine` and `SharedComposerBuffer` take an explicit `timestamp_ms: u64` parameter rather than reading `Instant::now()`.
   - Unit tests advance simulated time (`now_ms += 450` or `now_ms += 2_100`) to test:
     - Chord expiration (`ctrl+x` followed `1001 ms` later by `ctrl+e` treats `ctrl+e` as a fresh keystroke),
     - Double-`Esc` `/rewind` trigger (`350 ms` fires `ChatRewindPicker`; `450 ms` fires two `ChatCancelOrClear` actions),
     - Two-stage `Ctrl+C` (`CancelScope::ToolCall` at `t = 0`, full process exit at `t = 1500 ms`, vs reset to normal interrupt at `t = 2500 ms`).
2. **Trait-Injected `TerminalIo` & `ExternalEditorRunner` (`ScriptedMemoryTerminalIo`)**:
   - `flm-cli`'s REPL driver never calls `crossterm::terminal::enable_raw_mode()` or `std::process::Command::new(editor)` directly; it calls `io.set_raw_mode(bool)` and `editor.run(&temp_path)`.
   - `ScriptedMemoryTerminalIo` records an exact transition log (`Vec<TerminalTransition>`). Tests assert the **Raw-Mode Suspension Invariant**: whenever `ExternalEditorRunner::run` is entered, `io.is_raw_mode() == false` and cursor is visible; when `run` returns `Ok(edited_text)` _or_ `Err(EditorCrash)`, `io.is_raw_mode()` is restored to `true` before the next keystroke is read.
3. **Cross-Surface Golden Interaction Trace Corpus (`tests/fixtures/interaction_traces/*.json`)**:
   - A shared JSON trace format defines sequences of `RawKeyEvent` inputs and expected `(ComposerBufferSnapshot, Vec<KeyAction>, KeyContext)` outputs.
   - The **exact same trace fixture** is executed by:
     - `cargo test -p flm-chat --test test_key_action_dispatcher` (core engine),
     - `cargo test -p flm-cli --test test_raw_terminal_and_external_editor` (`ScriptedMemoryTerminalIo`), and
     - `flutter test test/features/layout/dynamic_keybindings_test.dart` (`WidgetTester` key simulation over FFI).
4. **Compile-Time Exhaustive Grammar Fuzzing with `Autarkie` (`R9295/autarkie`) & `LibAFL` `Nautilus` (`libafl::mutators::nautilus`)**:
   - **Why both complement each other**:
     - **`Autarkie` (`#[derive(autarkie::Grammar)]`) for Typed Rust State-Machine Trees**: Derived directly on the Rust interaction types (`InteractionFuzzCampaign`, `TimedKeyEvent`, `KeyContext`, `KeyAction`, `EditMode`, `TurnTaint`), `Autarkie` automatically synthesizes a true tree-mutation grammar (subtree replacement, recursion, splicing, `cmplog`, and persistent corpus reuse) with **zero manual grammar maintenance**—the Rust compiler enforces exhaustiveness whenever a new `KeyAction`, `KeyContext`, or `SlashCommand` variant is added.
     - **`LibAFL` `Nautilus` (`NautilusContext`, `NautilusInput`, `NautilusRandomMutator`, `NautilusRecursionMutator`, `NautilusSpliceMutator`) for Text & DSL Grammars**: Drives grammar-based generation and tree splicing over the string-level surfaces (`KeystrokeChord` expressions like `"ctrl+x ctrl+e"`, Claude Code `keybindings.json` / `agent.toml` `[keybindings]` tables, and `SharedComposerBuffer` inputs containing nested Markdown code fences ` ``` `, `/slash` command flags, and `@file:path:1-20` references).
   - **Invariant Oracles Verified on Every Execution**:
     - `buffer.text.is_char_boundary(buffer.cursor_byte_offset)` holds after every mutated keystroke, multi-byte Unicode grapheme insertion, history recall, completion replacement, and stash pop;
     - Reserved `Ctrl+C` (`AppInterrupt`) and `Ctrl+D` (`AppExit`) are never masked or hijacked by any modal `KeyContext` or mutated `KeybindingConfig`;
     - `RawModeSessionGuard` transitions remain strictly balanced (`depth == 0` during `$EDITOR` execution and after exit/crash);
     - When `TurnTaint > TurnTaint::Trusted`, `KeyAction::ConfirmAlways` (`a`) and `Shift+Tab` (`Yolo` escalation) deterministically return `ApprovalError::LockedByTaintProvenance` across all fuzzed state transitions.

---

### 11.6 Subagent Navigation Chords, Undo/Redo Shortcuts, & Three-Tier Progressive Disclosure (`Track L133` & `Track L134`)

To match and surpass `../opencode`'s interactive TUI and desktop ergonomics without cluttering the user's viewport during tool-heavy turns, `user_control_plane.md` §6 and §11 are extended by [`opencode_parity_and_ux_optimality.md`](opencode_parity_and_ux_optimality.md) §5:

1. **Leader Chords (`Ctrl+X <key>`) & Which-Key Overlay (`crates/flm-config/src/keybindings/keybindings_actions.rs` & `crates/flm-chat/src/interaction/mod.rs`)**:
   - Subagent tree navigation directly from the keyboard: `Ctrl+X Down` enters the active/first child subagent transcript (`SessionChildEnter`), `Ctrl+X Left` / `Ctrl+X Right` (`Alt+[` / `Alt+]`) cycles sibling subagents (`SessionChildPrev` / `SessionChildNext`), and `Ctrl+X Up` returns to the parent session (`SessionParent`).
   - Turn snapshot undo/redo & session utilities: `Ctrl+X U` (`/undo` — `MessagesUndo`), `Ctrl+X R` (`/redo` — `MessagesRedo`), `Ctrl+X Y` (`/copy` — `MessagesCopy`), `Ctrl+X C` (`/compact` — `SessionCompact`), and `Ctrl+X G` / `Esc Esc` (`/timeline` — `SessionTimeline` / `ChatRewindPicker`).
   - Pressing `Ctrl+X` and pausing `400 ms` (`DEFAULT_WHICH_KEY_DELAY_MS`, `InteractionEngine::should_show_which_key_overlay` & `pending_which_key_hints` returning `WhichKeyHintDto`), or pressing `?` on an empty prompt (`AppShortcutsHelp`), displays a transient **Which-Key chord hint bar** above the composer.
2. **Three-Tier Progressive Disclosure (`crates/flm-chat/src/turn/trajectory_view.rs` & `crates/flm-cli/src/cmd/tool_stream_renderer.rs`)**:
   - **Tier 1A (Coalesced Read-Only Exploration)**: Consecutive read-only tools (`read_file`, `list_dir`, `glob`, `grep`, `web_search`) display a live spinner while running and automatically merge into a single expandable summary pill upon completion (`▸ Explored N files · Searched M patterns (1.1s)  [Ctrl+O to expand]`).
   - **Tier 1B (Topic-Extracted Auto-Collapsing Thinking)**: Active `<think>` streams extract the latest bold heading into a live header (`⠋ Thinking: <topic>…`) with a rolling 3-line dim preview, and automatically collapse to a single muted line (`▸ Thought · <topic> (1.8s)  [Alt+T to view]`) as soon as tool execution or final answer streaming begins.
   - **Tier 1C (Mutations, Rolling Shell Tail, & Error Auto-Expansion)**: File edits render a compact diff card with `+added/-removed` counts and inline formatter/LSP status; shell commands render a 5-line rolling tail that collapses on `exit_code == 0` and **auto-expands the last 15 lines of stderr in red on `exit_code != 0`**.
   - **Tier 2 (Pinned Transient Status Footer) & Tier 3 (High-Contrast Final Answer)**: A 2-line transient footer above the prompt shows live tok/s, active tool wave, subagent count, context usage, and key hints (`[Esc] Stop [Ctrl+O] Details [Alt+T] Thoughts [Ctrl+B] Bg`), while the final assistant response renders with full contrast and a left accent border (`┃`).
