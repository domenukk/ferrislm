# Rust-Owned Conversation Overview, Live Activity State, Interactive Questions, Unread Tracking & Cross-Surface Notifications (`Track L95`)

> **Single Source of Truth (`crates/flm-chat/src/types/mod.rs`, `crates/flm-chat/src/app/live_visibility.rs`, `crates/flm-chat/src/app/mod.rs` — planned Track `L95`).**
> All conversation list ordering (auto-bubble-to-top on activity and decision priority), live execution badges (`Generating`, `RunningTools`, `RunningSubagents`, `AwaitingDecision`), interactive `ask_question` / tool-approval brokering, unread completion tracking (`last_read_at_ms`, `unread_count`), and app-wide + OS system notifications are computed and persisted in **pure Rust (`flm-chat`)** so the CLI (`flm chat`, `/chats`, `/inbox`) and the Flutter Studio UI (`ConversationRail`, `AppAttentionBanner`, native OS notifications) share 100% identical state and semantics.

---

## 1. Architectural Motivation & Verified Gaps Fixed by Track L95

In a multi-session, multi-agent local AI workbench where several conversations, `/batch` worktree jobs, subagent swarms, and scheduled cron tasks execute concurrently, the user must have effortless situational awareness across all conversations at a glance:

1. **Auto-Bubble-to-Top & Canonical Rust Ordering**:
   - Previously, [`ConversationSummary`](../../crates/flm-chat/src/types/mod.rs) stored only second-granularity `updated_at: u64` without `is_pinned` or live activity state, and list sorting was performed ad-hoc in Dart (`conversation_list_provider.dart`).
   - **Rule**: Rust owns the canonical `ConversationOverviewIndex` and sorting comparator (`cmp_overview_order`). Any state-changing event in a conversation (`TurnStarted`, `ToolCall`, `UserQuestionRequested`, `ApprovalRequest`, `ChildEscalation`, background timer wakeup, or `TurnCommitted`) atomically updates `last_activity_at_ms: u64`, persists the index entry, and pushes a reactive `ChatEvent::ConversationSummaryUpdated` event so the conversation immediately moves to the top of the overview list.
2. **Rich Live Execution Status in the Overview Rail**:
   - Previously, `ConversationListItem` rendered only the title and static `"N msgs"` subtitle, making running background conversations indistinguishable from idle ones.
   - **Rule**: Every `ConversationSummary` carries a strongly-typed `ConversationLiveState` (`Idle`, `Prefilling`, `Generating`, `RunningTools`, `RunningSubagents`, `AwaitingDecision`, `ParkedOnAsync`, `Failed`), allowing both `ConversationRail` and CLI `/chats` to display live spinners, active tool names (`"🔧 Running shell (cargo test)"`), subagent counts (`"🛰 3/4 subagents"`), and live token/s throughput.
3. **End-to-End Interactive Questions (`ask_question`) & Decision Gates**:
   - Previously, `AskQuestionTool` inside `ToolRegistry` (`crates/flm-chat/src/app/chat_app/mod.rs`) instantiated a separate `UserQuestionBroker::new()` from `execution_context.question_broker`, preventing `turn_tool_dispatch.rs` from broadcasting `ChatEvent::UserQuestionRequested`; `flm-ffi`'s `answer_open_question` took only a flat string rather than `UserQuestionAnswer`; and `OpenQuestionCard` / `QuestionModalCard` were not mounted in the live transcript flow.
   - **Rule**: A single `UserQuestionBroker` instance per `ChatApp` (keyed by `ConversationId`, `TurnId`, and `QuestionId`) coordinates both in-flight turn suspension (`TurnControl::Answer`) and parked-turn resumption (`StepControl::Park` $\rightarrow$ `AgentInboxMessage::UserQuestionResolved` $\rightarrow$ automatic turn continuation), while `OpenQuestionCard` renders inline in `ChatTranscriptView` and badges the conversation row in `ConversationRail` with **`[❓ Question]`**.
4. **Unread Completion & Unseen Event Tracking**:
   - Previously, when a background conversation finished generating or errored while the user was viewing another conversation (or while the app window was minimized), no unread state was recorded.
   - **Rule**: Rust tracks `last_read_at_ms: u64`, `last_read_message_id: Option<MessageId>`, `unread_turn_count: u32`, and `unread_badge: UnreadBadgeKind` (`None`, `ActionRequired`, `UnreadCompletion`, `UnreadError`) on every `ConversationSummary`. Opening/focusing a conversation calls `ChatApp::mark_conversation_read(conv_id)` to clear the badge.
5. **App-Wide Attention Banner & Native OS System Notifications**:
   - When a non-focused conversation pauses on a decision (`ask_question`, `ApprovalRequest`, `ChildEscalation`, `/plan` approval) or completes a background turn (`>= 10s`), `DecisionAndAttentionHub` (planned, Track `L95.D.1`) emits both:
     - An **in-app `AttentionAlert`** rendered by `AppAttentionBanner` at the top of the Flutter shell (with one-click `[Jump & Answer →]` / `[Allow Once]`) and in the CLI prompt status bar (`[🔔 1 chat awaiting decision]`).
     - An **OS system notification** (Desktop `org.freedesktop.Notifications` / `UNUserNotificationCenter` / Windows Toast, Mobile `HostDeviceBridge` local notification, Web `Notification` API, and CLI OSC 9/777 + `BEL`) when the conversation or window is unfocused, with deep-link click routing (`flm://open-conversation?id=<conv_id>`).

---

## 2. Strongly-Typed Rust Domain Model (`crates/flm-chat/src/types/mod.rs` & `crates/flm-chat/src/app/live_visibility.rs`, Planned Track `L95.A`)

```rust
/// High-priority human decision blocking a conversation's progress (`L95.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PendingDecisionKind {
    /// Agent invoked `ask_question` and is waiting for single/multi-choice or write-in answer (`qst_*`).
    UserQuestion {
        question_id: String,
        question_preview: String,
        option_count: u8,
    },
    /// Tool execution requires explicit user permission (`ShellExec`, `WriteLocal`, `Network`, `DeviceAction`).
    ToolApproval {
        approval_id: ApprovalId,
        tool_name: String,
        command_or_target_preview: String,
    },
    /// Spawned child subagent escalated a scope or lease conflict (`L85.B.3` / `L87.D.1`).
    SubagentEscalation {
        escalation_id: String,
        subagent_role: String,
        reason_preview: String,
    },
    /// Read-only `/plan` mode finished drafting a plan awaiting `/plan approve` (`L78.D.2`).
    PlanApproval {
        plan_title: String,
    },
}

/// Real-time execution status of a conversation for overview list tiles (`L95.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ConversationLiveState {
    /// No active turn or blocking decision.
    #[default]
    Idle,
    /// Ingesting prompt tokens into the KV cache (`0..=100%`).
    Prefilling {
        turn_id: TurnId,
        progress_pct: u8,
    },
    /// Actively decoding reasoning (`<think>`) or assistant response tokens.
    Generating {
        turn_id: TurnId,
        is_thinking: bool,
        tok_per_sec_x10: u16,
    },
    /// Executing one or more foreground tools (`shell`, `python`, `edit_file`, etc.).
    RunningTools {
        turn_id: TurnId,
        primary_tool: String,
        active_tool_count: u16,
        started_at_ms: u64,
    },
    /// Supervising active child subagents (`SpawnSubagentTool`, `/simplify`, `/batch`).
    RunningSubagents {
        turn_id: TurnId,
        active_subagents: u16,
        total_subagents: u16,
        primary_role: String,
    },
    /// Blocked waiting for a human decision (question, tool approval, escalation, or plan approval).
    AwaitingDecision {
        turn_id: TurnId,
        decision: PendingDecisionKind,
        requested_at_ms: u64,
    },
    /// Turn is parked waiting on background async tasks or scheduled timers (`StepControl::Park`).
    ParkedOnAsync {
        pending_task_count: u16,
        next_wakeup_at_ms: Option<u64>,
    },
    /// Most recent turn terminated with an unhandled error.
    Failed {
        turn_id: TurnId,
        error_preview: String,
    },
}

/// Visual unread badge state computed in Rust (`L95.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UnreadBadgeKind {
    /// User has viewed the conversation since its last completed turn or decision.
    #[default]
    None,
    /// Conversation finished a turn (or background wakeup) while unfocused and has not been read yet.
    UnreadCompletion,
    /// Conversation terminated with an error while unfocused and has not been inspected yet.
    UnreadError,
    /// Conversation is actively blocked waiting on a user decision (`ask_question` or approval).
    ActionRequired,
}
```

### 2.1 Extended `ConversationSummary` & Deterministic Rust Sort Order (`cmp_overview_order`)

`ConversationSummary` (`crates/flm-chat/src/types/mod.rs`) is extended with backwards-compatible `#[serde(default)]` fields:

- `last_activity_at_ms: u64` — Monotonic wall-clock timestamp (UTC milliseconds) bumped on every user message, turn start, tool start/finish, subagent delta, question/approval request, or background wakeup.
- `is_pinned: bool` — Durable pin flag persisted in `RedbTrajectoryStore` / `index.json` (shared between CLI and Flutter).
- `live_state: ConversationLiveState` — Current real-time activity state.
- `unread_badge: UnreadBadgeKind` — Computed unread / action-required badge state.
- `unread_turn_count: u32` — Count of assistant turns completed since `last_read_at_ms`.
- `last_read_at_ms: u64` — Timestamp when the user last viewed/focused this conversation.
- `last_message_preview: Option<String>` — Single-line (80-char) preview of the latest assistant reply, active tool, or pending question for the list tile subtitle.

**Canonical Sort Order (`ConversationSummary::cmp_overview_order`)**:

```mermaid
flowchart TD
    A["Compare Conversation A vs B"] --> B{"Is either in AwaitingDecision?"}
    B -- "One is AwaitingDecision" --> C["AwaitingDecision floats to Top (ordered by requested_at_ms desc)"]
    B -- "Both or Neither" --> D{"Is either Pinned (is_pinned == true)?"}
    D -- "One is Pinned" --> E["Pinned floats above Unpinned"]
    D -- "Both Pinned or Both Unpinned" --> F["Sort by last_activity_at_ms DESC (then id ASC tie-breaker)"]
```

1. **Tier 0 (`AwaitingDecision`)**: Any conversation blocked on `ConversationLiveState::AwaitingDecision` floats to the top of its pin group (or the global top of the rail) with an amber/coral **`[❓ Question]`** / **`[🛡 Approval]`** pill so a blocked agent is never missed.
2. **Tier 1 (`Pinned`)**: Conversations with `is_pinned == true`, ordered by `last_activity_at_ms` descending.
3. **Tier 2 (`Standard`)**: All remaining conversations, ordered by `last_activity_at_ms` descending. Whenever anything happens in a conversation (a prompt is submitted, a background cron fires, a subagent reports back, or a turn finishes), `last_activity_at_ms` updates and the conversation **automatically bubbles to the top of Tier 2 (or Tier 1 if pinned)**.

---

## 3. End-to-End Interactive Questions (`ask_question`) & Decision Resumption (`L95.B`)

### 3.1 Single Shared `UserQuestionBroker` & Turn Continuation Pipeline

1. **Unified Broker Wiring (`crates/flm-chat/src/app/mod.rs`, `crates/flm-chat/src/turn/turn_tool_dispatch/mod.rs`)**:
   - `ChatApp` constructs a single `UserQuestionBroker` inside `execution_context` and passes `execution_context.question_broker.clone()` into `AskQuestionTool::new(...)`.
   - Each question request records `(ConversationId, TurnId, QuestionId, UserQuestionRequested)` in `UserQuestionBroker`.
   - Immediately upon registration:
     1. `ChatApp` updates the conversation's `ConversationLiveState` to `AwaitingDecision { turn_id, decision: PendingDecisionKind::UserQuestion { question_id, question_preview, option_count }, requested_at_ms }`.
     2. Sets `unread_badge = UnreadBadgeKind::ActionRequired` and bumps `last_activity_at_ms = now_ms`.
     3. Emits `ChatEvent::UserQuestionRequested` on the turn stream, `ChatEvent::ConversationSummaryUpdated` on the global index stream, and triggers `DecisionAndAttentionHub::notify_decision_required`.
2. **Answering from Any Surface (`ChatApp::respond_to_question`)**:
   - Signature: `pub async fn respond_to_question(&self, conv_id: ConversationId, answer: UserQuestionAnswer) -> Result<(), ChatError>`.
   - Exposed over `flm-ffi` (`pub async fn respond_to_question(conv: String, answer: UserQuestionAnswer) -> Result<(), ChatError>`) and C-ABI (`flm_ffi_respond_to_question`) as well as CLI (`/answer <question_id> <selection>` or interactive arrow-key selector).
   - **Dual-Path Delivery**:
     - **Path A (In-Flight Suspended Turn)**: If `turn_tool_dispatch` is actively awaiting the `oneshot::Receiver<UserQuestionAnswer>`, `broker.submit_answer(answer)` wakes the receiver immediately; the tool returns the structured JSON answer (`selected_options`, `write_in_text`, `skipped`) to the model, and `ConversationLiveState` transitions back to `Generating`.
     - **Path B (Parked Durable Turn via `StepControl::Park`)**: If the turn parked into `IdleAwaitingInbox` (`qst_*`), `respond_to_question` deposits `AgentInboxMessage::UserQuestionResolved` into `AgentInbox`, clears `idle_awaiting`, and automatically schedules a continuation turn on `conv_id` so the agent immediately resumes with the user's answer!

---

## 4. Unread State Machine & Focus Synchronization (`L95.C`)

1. **Rust Focus Tracker (`FocusState` in `ChatApp`)**:
   - `ChatApp` maintains `focused_conversation: Option<ConversationId>` and `is_app_window_focused: AtomicBool` (updated via `flm_ffi_set_conversation_focus(conv_id: Option<String>, window_focused: bool)` from Flutter's `AppLifecycleListener` + `routerProvider`, and from the active CLI session).
2. **State Transitions**:
   - **When a turn completes (`TurnCommitted` / `Done`) or a background task deposits a result**:
     - If `focused_conversation == Some(conv_id)` **and** `is_app_window_focused == true`:
       - `last_read_at_ms` is set to `now_ms`, `unread_turn_count = 0`, and `unread_badge = UnreadBadgeKind::None`.
     - Otherwise (`conv_id` is in the background or the app window is minimized/unfocused):
       - `unread_turn_count` increments by `1`.
       - `unread_badge` transitions to `UnreadBadgeKind::UnreadCompletion` (or `UnreadBadgeKind::UnreadError` if `FinishReason::Error`).
       - `ConversationSummaryUpdated` is broadcast so `ConversationRail` immediately displays the bold title, primary accent unread dot (`●`), and unread count badge (`2`).
   - **When the user clicks/switches to `conv_id` (or brings the window back to focus on `conv_id`)**:
     - `ChatApp::mark_conversation_read(&conv_id)` resets `unread_turn_count = 0`, updates `last_read_at_ms = now_ms`, recomputes `unread_badge` (`ActionRequired` if a decision is still pending, otherwise `None`), persists the updated summary, and broadcasts `ConversationSummaryUpdated`.

---

## 5. App-Wide Attention Banner & Native OS System Notifications (`L95.D`)

### 5.1 Two-Level Notification Routing (`DecisionAndAttentionHub`)

| Event Trigger                                                             | Condition                                                                                            | Level 1: In-App `AppAttentionBanner` & CLI Status Bar                                                              | Level 2: OS System-Wide Notification (`HostNotificationSink`)                                                         |
| :------------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------- |
| **`PendingDecisionKind::UserQuestion`** (`ask_question`)                  | Always if `conv_id != focused_conv` (In-App); or `!window_focused \|\| conv_id != focused_conv` (OS) | Amber banner: `❓ [Chat Title] asks: "<question>"` with **`[Answer Now →]`**                                       | Critical OS notification: `"Question in <Chat Title>: <question>"` (Click $\rightarrow$ focuses chat & question card) |
| **`PendingDecisionKind::ToolApproval`** (`ShellExec`, `WriteLocal`, etc.) | Always if `conv_id != focused_conv` or `!window_focused`                                             | Coral banner: `🛡 [Chat Title] requests permission for <tool>` with **`[Allow Once]`** **`[Deny]`** **`[View →]`** | Critical OS notification: `"Permission needed in <Chat Title>: <tool_name>"`                                          |
| **`PendingDecisionKind::SubagentEscalation` / `PlanApproval`**            | Always if `conv_id != focused_conv` or `!window_focused`                                             | Accent banner: `🛰 [Chat Title] awaits approval` with **`[Review →]`**                                             | High-priority OS notification                                                                                         |
| **Background Turn Completed (`UnreadCompletion`)**                        | `conv_id != focused_conv` or (`!window_focused` and `turn_duration >= 10s`)                          | Subtle toast pill: `✓ [Chat Title] finished ("<preview>")` with **`[Open →]`**                                     | Normal OS notification (when `[notifications].notify_on_background_complete = true`)                                  |
| **Background Turn Failed (`UnreadError`)**                                | `conv_id != focused_conv` or `!window_focused`                                                       | Error toast pill: `⚠ [Chat Title] failed: <error_preview>` with **`[Inspect →]`**                                 | Normal OS notification                                                                                                |

### 5.2 Privacy & Anonymous Mode Guarantees

- When `[privacy].anonymous_mode = true` (or `[notifications].redact_preview_in_os_notifications = true`), OS system notifications **never** include prompt text, question text, file paths, or conversation titles; they emit generic text (`"ferrisLM: An active session requires your decision"` / `"ferrisLM: A background task completed"`).
- Rate-limiting & deduplication: `DecisionAndAttentionHub` coalesces notifications per `conv_id` within a `3,000 ms` debounce window so rapid multi-subagent completions never spam the OS notification center.

---

## 6. Durable Persistence Across Restarts & Copy-Paste Cross-Instance / `Flutter <-> CLI` Continuation (`L95.F`)

All overview metadata, running states, unread badges, pending questions/approvals, and terminal/REPL sessions are **100% persisted in Rust (`RedbTrajectoryStore` & `FlmStateExportBundle` in `crates/flm-chat/src/storage/state_bundle/mod.rs`)** and can be **copy-pasted as a single compact handoff token (`flm-handoff://v1/...`) or attached live across Flutter and CLI (`flm chat`)**.

### 6.1 Crash & Restart Durability (`TABLE_PENDING_DECISIONS` & `TABLE_META`)

1. **`TABLE_PENDING_DECISIONS` in `RedbTrajectoryStore` (`crates/flm-chat/src/turn/durable_control.rs`)**:
   - Extends `PendingApprovalRecord` (`TABLE_PENDING_APPROVALS`) with a unified `PendingDecisionRecord` table (`TABLE_PENDING_DECISIONS`) storing:
     - `PendingQuestionRecord { question_id, conversation_id, turn_id, tool_call_id, request: UserQuestionRequested, requested_at_ms }`
     - `PendingApprovalRecord { approval_id, conversation_id, turn_id, tool_name, tool_call_id, arguments, permission, requested_at_ms }`
     - `PendingEscalationRecord { escalation_id, conversation_id, turn_id, subagent_run_id, role, reason, requested_at_ms }`
     - `PendingPlanApprovalRecord { conversation_id, turn_id, plan_title, bookmark_id, requested_at_ms }`
   - Every write uses `Durability::Immediate` before emitting `ChatEvent::UserQuestionRequested` or `ApprovalRequest`.
2. **Zero-Loss Boot Recovery (`ChatApp::init` & `resume_in_flight_turns` in `crates/flm-chat/src/turn/resume.rs`)**:
   - On startup (whether after a clean quit, OS reboot, or process crash), `ChatApp` loads `TABLE_META` (`ConversationSummary` index with `is_pinned`, `last_activity_at_ms`, `unread_turn_count`, `unread_badge`, `last_read_at_ms`) and `TABLE_PENDING_DECISIONS`:
     - Any conversation with an unresolved `PendingDecisionRecord` immediately re-populates `UserQuestionBroker` / `PermissionApprovalBroker` and sets `summary.live_state = ConversationLiveState::AwaitingDecision` + `unread_badge = UnreadBadgeKind::ActionRequired`, so the **`[❓ Question]`** / **`[🛡 Approval]`** pill and inline `OpenQuestionCard` appear immediately after restart and can be answered to resume the turn.
     - Any conversation that was mid-stream (`Generating` or `RunningTools`) resumes from its `DurableGenerationCheckpoint` (`AutoresumePolicy::ContinueOutput` / `ResumePrompt`).

### 6.2 Copy-Paste Portable Handoff Token (`flm-handoff://v1/<base64url>`) Across Instances (`Flutter <-> CLI <-> Remote`)

To allow a user to copy a conversation (at any point: mid-turn, paused on an `ask_question` or `ToolApproval`, or after completion) from one instance and paste it into another instance (`Flutter -> CLI`, `CLI -> Flutter`, `Desktop -> Mobile/Web`, or `Local -> Remote SSH`) and **continue seamlessly**:

```mermaid
sequenceDiagram
    participant Flutter as Flutter Studio (Instance A)
    participant RustA as ChatApp (Rust A)
    participant Clip as Clipboard / CLI Arg
    participant RustB as ChatApp / flm-cli (Rust B)
    participant User as User in CLI / Instance B

    Flutter->>RustA: Click [📋 Copy Handoff] or `/handoff copy`
    RustA-->>Clip: Emit `flm-handoff://v1/<FLMZ+SHA256+Base64URL>` (Tree + Checkpoint + PendingQuestion + Terminal/REPL + VFS diff)
    Clip->>RustB: Paste into CLI (`flm chat --continue <token>` or paste into ComposerBar)
    RustB->>RustB: Verify SHA-256, CRDT-merge ConversationTree (`MergeKeepNewer`), re-arm `UserQuestionBroker` & `DurableGenerationCheckpoint`
    RustB-->>User: Render exact chat state + pending `[❓ Question]` prompt in CLI
    User->>RustB: Answer question in CLI (`[1] Use B-Tree`) & run next tool steps
    RustB-->>Clip: `/handoff copy` updated token back to Flutter
    Clip->>RustA: Paste in Flutter -> CRDT-merges new turns & clears resolved question!
```

1. **Compact `ConversationHandoffCapsule` (`crates/flm-chat/src/storage/state_bundle/mod.rs`)**:
   - Produced by `ChatApp::export_conversation_handoff(conv_id: &ConversationId, opts: HandoffOptions) -> Result<String, ChatError>` and parsed by `ChatApp::import_conversation_handoff(token_or_bytes: &str, policy: StateImportPolicy) -> Result<HandoffImportOutcome, ChatError>`.
   - Serializes a single conversation's complete continuation state into a compressed `FLMZ` (`zlib`) + `Base64URL` string prefixed with `flm-handoff://v1/` (with a 32-byte SHA-256 integrity digest):
     - `conversation_tree: ConversationTree` (all branches, message nodes, `<flm-artifact>` revisions, tool calls, and thinking traces)
     - `summary: ConversationSummary` (`is_pinned`, `last_activity_at_ms`, `live_state`, `unread_badge`, `unread_turn_count`, `last_read_at_ms`)
     - `generation_checkpoint: Option<DurableGenerationCheckpoint>` (exact mid-stream token buffer, step index, and RNG state)
     - `pending_decisions: Vec<PendingDecisionRecord>` (any open `ask_question`, `ToolApproval`, `SubagentEscalation`, or `PlanApproval` so the receiving instance can immediately answer it!)
     - `queued_turns: Vec<QueuedTurnRecord>` (pending queued prompts and mid-turn steering messages)
     - `spilled_observations: BTreeMap<String, Vec<u8>>` (referenced `ObservationStore` entries so `read_observation` works on the destination instance)
     - `terminal_session: Option<ExportedTerminalSession>` (structured `TerminalCommandBlock` scrollback, `cwd`, `BoxEnv` variables, and serializable `MontyRepl` Python globals)
     - `workspace_patch: Option<String>` (optional unified `jj` / `BoxVfs` diff of uncommitted workspace changes)
2. **Ergonomic Copy-Paste Surfaces (Zero Friction)**:
   - **Flutter UI**:
     - Every conversation in `ConversationRail` (context menu + chat header action bar) exposes **`[📋 Copy Handoff Token]`** (`flm-handoff://v1/...`).
     - Pasting a `flm-handoff://v1/...` string directly into the Flutter `ComposerBar` (or pressing `Ctrl+V` / clicking **`[📥 Paste Handoff]`** in `ConversationRail` or running `/handoff paste`) automatically intercepts the token, calls `ChatApp::import_conversation_handoff(..., StateImportPolicy::MergeKeepNewer)`, selects the imported/updated conversation, bubbles it to the top of `ConversationRail`, and resumes any in-flight turn or renders the pending `OpenQuestionCard`!
   - **CLI (`flm chat` / `flm resume`)**:
     - `flm chat --continue <flm-handoff://v1/...>` (or pasting `flm-handoff://v1/...` directly at the `flm chat` interactive prompt, or `/handoff copy` / `/handoff paste <token>`) imports the capsule, prints the last turn summary + any pending `ask_question` options, and lets the user answer and continue in the terminal.
   - **Round-Trip CRDT Merge (`Flutter -> CLI -> Flutter`)**:
     - Because `import_conversation_handoff` uses DAG node-ID union (`ConversationTree::merge_dag`) and timestamp-ordered `PendingDecisionRecord` resolution (`StateImportPolicy::MergeKeepNewer`), a user can start a task in Flutter, copy-paste it into CLI when `ask_question` pops up, answer the question and run 3 more turns in CLI, and copy-paste the updated `flm-handoff://v1/...` token back into Flutter—merging the new turns into the original conversation without duplicating history.

### 6.3 Same-Machine Zero-Copy `Flutter <-> CLI` Live Shared Store (`trajectories.redb` MVCC + `UniversalPeerNode`)

When Flutter and `flm-cli` run on the same host sharing the store directory (`trajectories.redb` in `crates/flm-chat/src/storage/redb_store/mod.rs` and `UniversalPeerNode` in `crates/flm-chat/src/universal_mesh/mod.rs`):

- `RedbTrajectoryStore` uses MVCC read/write transactions (`Durability::Immediate`) paired with a cross-process store generation counter in `TABLE_META` (`store_generation: u64`).
- Running `flm chat --conv <conv_id>` (or `flm chat` `/chats` and `/switch <conv_id>`) reads and writes the exact same `ConversationSummary` index, `TABLE_PENDING_DECISIONS`, and `ConversationTree` as the open Flutter window, so answering a question or running a turn in CLI immediately updates the open Flutter window (and vice versa) with zero manual export required.

---

## 7. Unified Error/Info Placement Taxonomy, Zero-Stacking `NotificationCoordinator`, Multi-Question `ask_question` Stepper, & `ComposerActionDeck` (`Track L107`)

### 7.1 Architectural Anti-Stacking Rule ("Zero Stacked Popups / Zero Banner Towers")

A multi-agent workbench with parallel subagents, MCP servers, background downloads, and live tool execution must **never** stack multiple top banners, queue 20 sequential `ScaffoldMessenger.showSnackBar` toasts, or open overlapping `showDialog` modals on top of each other. Every error, warning, info notice, tool approval, and clarifying question maps deterministically to **one of 4 bounded surface slots**:

| Surface Slot                                                                                           |                                          Hard Concurrency Cap                                          | What Belongs Here (and Nowhere Else)                                                                                                                                                                                                                                                                                                                                                                                                                      | Deduplication, Coalescing & Paging Contract                                                                                                                                                                                                                                                                                                                                                                                                                          |
| :----------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Slot 1: Inline Turn & Tool Card (`NoticePlacement::InlineTurn`)**                                    |                            Bound to turn/tool node (`0` floating overlays)                             | • Tool execution errors (`ToolError`), non-zero exit codes, and sandbox denials<br>• Turn-level generation/prefill errors (`ChatEvent::Error` during an active turn)<br>• Agent-emitted contextual notices (`notify_user` with `placement = "inline"`)<br>• Resolved `ask_question` answers & granted/denied `ApprovalRequest` audit chips                                                                                                                | Rendered directly inside the `MessageNode` / `ToolExecution` card in `MessageListView` (`flm-cli` inline transcript block) with collapsible diagnostics and `[Retry]` / `[Approve & Retry]`. Never spawns a top banner or modal dialog.                                                                                                                                                                                                                              |
| **Slot 2: Unified Composer Interaction Deck (`ComposerActionDeck` docked above `ChatComposer`)**       |              **1 compact deck** (`1 of N` pager header when `N > 1`, max height `220 px`)              | • All pending human-in-the-loop decisions for the active conversation:<br> 1. `ask_question` (`UserQuestionRequested` — single or multi-question stepper with `(Recommended)` badge, option descriptions, checkboxes/radios, write-in input, `Submit`/`Skip`)<br> 2. `ApprovalRequest` (`ToolApproval` — with inline collapsible `Granular Scopes` drawer replacing `PermissionApprovalPopup.show` `Dialog`)<br> 3. `SubagentEscalation` & `PlanApproval` | Backed by an ordered `VecDeque<PendingUserDecision>` (`decisionQueue`) in Rust (`TABLE_PENDING_DECISIONS`) and Dart (`ChatState.decisionQueue`). Concurrent subagent approvals/questions **never overwrite each other** (`ChatState.pendingApproval` / `pendingQuestion` singular fields are replaced by `decisionQueue`) and **never stack multiple cards**; they render in one deck (`◀ 1 of N Pending ▶`) with `[Approve All Similar (N)]`.                     |
| **Slot 3: Coalesced Toast Pill (`NotificationCoordinator` / `NoticePlacement::ToastPill`)**            | **1 floating pill** (`top-right` on Desktop/Tablet, `above composer` on Mobile; CLI 1-line status bar) | • Transient confirmations (`"Copied to clipboard"`, `"Handoff token copied"`, `"Skill reloaded"`, `"Checkpoint saved"`)<br>• Background/transient warnings (`"Download HTTP 429 — retrying in 1s"`, `"MCP server reconnecting"`, `"Background chat finished"`)                                                                                                                                                                                            | Central `NotificationCoordinator` (`crates/flm-chat/src/` `notifications` module + `app/lib/src/core/` `NotificationCoordinator`) replaces all raw `ScaffoldMessenger.of(context).showSnackBar` calls. Identical `dedup_key` notices within `3,000 ms` **update in-place with a `(×N)` multiplier badge** (`"MCP server reconnecting (×4)"`) instead of queueing multiple snackbars, then archive into the `NotificationHistoryDrawer` (`🔔` bell icon in `AppBar`). |
| **Slot 4: Single Top System Health Strip (`TopSystemHealthBanner` / `NoticePlacement::SystemBanner`)** |                         **1 single-line strip (`36 px`)** at top of workspace                          | • System-wide degraded states (`ConfigRecoveryReport` `.bak` salvage, `Redb` read-only fallback, VRAM budget pressure warning, cross-conversation `AppAttentionBanner` when an unfocused chat awaits a decision)                                                                                                                                                                                                                                          | Priority-muxed (`ActionRequiredInOtherChat > StorageOrConfigDegraded > HardwareFallback > UpdateAvailable`). Replaces the stacked `ErrorBanner` + `ConfigRecoveryBanner` + `UpdateBanner` tower in `chat_screen.dart` with a single `36 px` strip showing the highest-priority condition and a `[+K more ▾]` popover chip.                                                                                                                                           |

**Strict `ModalGate` Invariant (`max_concurrent_modals = 1`)**:

- Agent events (`ApprovalRequest`, `UserQuestionRequested`, `UserNotice`, `Error`, `ConfigRecoveryReport`) are **forbidden** from calling `showDialog` or `showModalBottomSheet`.
- `ModalGate` (`app/lib/src/core/` `ModalGate`) guards all user-initiated modal dialogs (destructive confirmation, `Cmd+K` palette, settings sheets) so `max_concurrent_modals <= 1` at all times; if a second modal is requested while one is open, it either replaces the active modal or queues behind it—never stacking two dark scrims.

### 7.2 Strongly-Typed `UserNotice` & Agent `notify_user` Tool (`L107.A`)

```rust
/// Severity level for structured user notices (`L107.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NoticeSeverity {
    Info,
    Success,
    Warning,
    Error,
}

/// Deterministic UI placement slot for a [`UserNotice`] (`L107.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NoticePlacement {
    /// Attached inline to the active turn/tool card in the transcript (`Slot 1`).
    InlineTurn,
    /// Routed to the single coalesced toast pill with `(×N)` deduplication (`Slot 3`).
    ToastPill,
    /// Routed to the single 36px top system health strip (`Slot 4`).
    SystemBanner,
}

/// Structured user-facing notice emitted via `ChatEvent::UserNotice` (`L107.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserNotice {
    pub id: String,
    pub severity: NoticeSeverity,
    pub placement: NoticePlacement,
    /// Stable deduplication key (e.g. `"mcp.reconnect.github"`, `"download.retry.429"`, `"clipboard.copy"`).
    /// Repeat emissions with the same `dedup_key` increment `occurrence_count` in-place instead of stacking.
    pub dedup_key: String,
    pub title: String,
    #[serde(default)]
    pub detail: Option<String>,
    /// Coalesced occurrence count (`1` on first emission, incremented on duplicate `dedup_key`).
    pub occurrence_count: u32,
    pub timestamp_ms: u64,
}
```

- **Built-in `notify_user` Tool (`NotifyUserTool` in `crates/flm-agent/src/tools/`, prompt template under `prompts/tools/`)**:
  - Allows the agent (or background sidecars/hooks) to emit structured `Info` / `Success` / `Warning` / `Error` milestones with `placement: NoticePlacement::InlineTurn | NoticePlacement::ToastPill` and a `dedup_key` without halting the turn or cluttering assistant prose.

### 7.3 Multi-Question `ask_question` Stepper & Full `UserQuestionAnswer` Fidelity (`L107.B`)

1. **Multi-Question Batch Support (`QuestionSpec` in `crates/flm-agent/src/tools/ask_question.rs`)**:
   - Extends `AskQuestionArgs` and `UserQuestionRequested` with `questions: Vec<QuestionSpec>` (while remaining 100% backwards-compatible with single-question `question` + `options` calls):
     - Each `QuestionSpec` carries:
       - `id: String` (e.g. `"q1"`, `"storage_backend"`)
       - `header: Option<String>` (short tab/step label, e.g. `"1. Storage Engine"`)
       - `question: String` (the prompt text, supporting markdown file links)
       - `options: Vec<QuestionOptionSpec>` (`label: String`, `description: Option<String>`, `is_recommended: bool` — rendered first with a `(Recommended)` badge)
       - `allow_multiple: bool` (checkboxes vs radio buttons)
       - `allow_write_in: bool` (defaults to `true`, providing an inline write-in text box without requiring a fake `"Other"` option in `options`)
       - `context_why: Option<String>`
2. **End-to-End Structured `UserQuestionAnswer` Delivery (`L107.B.2`)**:
   - Fixes `chat_screen.dart:205-212` and `chat_provider.dart` so `respondToQuestion` transmits the full typed `UserQuestionAnswer { question_id, selected_options, write_in_text, skipped, per_question_answers }` across FRB (`flm-ffi`), SSE (`flm-serve`), and `flm-cli` interactive arrow-key / number selector instead of flattening selections into a comma-joined string.
   - Once answered or skipped, the active question in `ComposerActionDeck` collapses into a compact read-only summary chip (`✓ Answered: <selection>`) inline on the `ask_question` tool card in `MessageListView` so the user can always see what they answered earlier in the trajectory.
