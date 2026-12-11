# Asynchronous Task Lifecycle

> **Scope:** unified background tasks and subagents, turn parking and reactive wakeup, inter-agent steering,
> user clarification questions, OS/intent callbacks, subscribed device/file/webhook events, incremental
> Python script output, deferred timers, mandatory 15-minute check-ins, orphan-proof leases, unconditional
> terminal-transition inbox delivery, strict context-budget envelopes (per-event + per-turn batch caps),
> durable restart recovery, and task/subagent/timer/goal introspection across Linux, macOS, iOS, Android,
> Windows and Web (wasm32).
>
> **Crates:** `flm-agent` (`inbox/mod.rs`, `storage/durable/mod.rs`, `tools/schedule/mod.rs`, `subagents/subagent/mod.rs`, `inbox/mailbox/mod.rs`,
> `tools/ask_question.rs`, `tools/python/mod.rs`, `tools/device/mod.rs`, `agent_loop/`, `registry.rs`, `tool/mod.rs`),
> `flm-chat` (`storage/redb_store/mod.rs`, `app/app_mount.rs`), `flm-cli`, `flm-ffi`, `flm-web`, `app/`.
>
> **Companion:** the _user-facing_ half — stopping a running tool call mid-turn, the cancelled-by-user
> observation the model receives, steering, live collapsed-by-default tool output, the abort-on-drop ownership
> tree, user terminals and typed context attachments — is specified in
> [`user_control_plane.md`](./user_control_plane.md) (Track L75.B–F). That document reuses this one's
> `RunInboxSlot`, `AsyncHandle`, `TerminalDeliveryGuard`, `LogRingBuffer` and `AgentActivitySnapshot`; it adds
> no second inbox, ledger or snapshot.
>
> **Work queue:** Track **L72** in [`TODO.md`](../../TODO.md). Tracks **L55** and **L56** are reopened; §2
> is the evidence.
>
> Tracks **L73** (workspace `cwd`, mobile telemetry, background scripts, `.flmstate` export) and **L74**
> (quantisation / training jobs as first-class `AsyncTaskKind` tasks) build on this document and add no second
> scheduler, inbox, ledger, or snapshot type. The `flm-chat` `ScriptScheduler` that landed on 2026-09-20 (§2) is
> the one parallel path that still has to be folded in.

---

## 1. Governing principles

**A tool call is the wrong place to represent the passage of time.**

Everything in this document follows from that sentence. A tool that waits holds the turn, and a held turn
cannot snapshot its KV cache, cannot be compacted, cannot be steered by an interrupting message, and — in
this codebase specifically — cannot avoid stealing messages from the very scheduler that is supposed to
resume it. So `manage_tasks` (and `ask_question`, `external_intent`, `spawn_subagent`, etc.) **declares** a
wait set and returns immediately; the turn scheduler owns suspension, resumption and the hot-wakeup path.

Five hard invariants make it **impossible for an agent run to stall, leak work, or overflow its context**:

1. **Subagents ARE async tasks (`AsyncTaskKind::Subagent`).** A spawned subagent is not a parallel species of
   work: `spawn_subagent` registers a first-class `DurableAsyncTaskRecord` (`task_0001`, with
   `kind: AsyncTaskKind::Subagent { subagent_run_id, trajectory_id, role, model_id }`). Every operation on
   `manage_tasks` — `list` (query all running tools, scripts, and subagents in one call), `status` (live step,
   turn, token budget, last tool call, model tier), `logs` (live reasoning/tool stream slice),
   `send_input` (steers a running subagent via a high-priority `PeerAgentMessage` or feeds `stdin` to a process),
   `wait_for`, and `cancel` (stops the subagent + cascades to its children) — works identically on background
   tools and subagents.
2. **One reactive bus (`AgentInbox`).** Tasks, subagents, timers, peer messages, user answers, OS/Android
   activity results, subscribed events, and streaming script milestones all funnel into the **same**
   transactional `AgentInbox`. A parked turn never polls separate queues.
3. **Unconditional terminal delivery (the no-silent-death rule).** **Every** transition of **every**
   `AsyncHandle` into a terminal state — `Completed`, `Failed`, `Cancelled` (by agent, user, UI, CLI, or parent
   cascade), `Disarmed`, `LeaseExpired`, `InterruptedByRestart`, or future `Drop`/panic — **must** enqueue a
   compact terminal `AgentInboxMessage` into the owner run's `AgentInbox` and fire `notify_waiters()`.
   Enforced by an RAII `TerminalDeliveryGuard` (`Drop`) so omitting a branch (like the silent cancel bug in
   `inbox.rs:536-548` today) is impossible by construction.
4. **Two-tier context-budget immunity (per-message envelope + per-turn batch cap).** No tool response, no
   inbox message, and no burst of 50 simultaneous task/subagent completions can ever push an agent out of
   context. Full payloads live out-of-band in the durable ledger / `TrajectoryStore` / `BoxVfs`; messages and
   `manage_tasks` responses carry **compact envelopes only** (`MAX_INBOX_EVENT_ENVELOPE_BYTES = 1024` B per
   event, `MAX_TURN_INBOX_BATCH_BYTES = 8 * 1024` B across an entire turn drain, dynamically scaled down when
   `ContextPlanner::remaining_input_budget()` is tight), with cursor offsets (`since_byte_offset` /
   `next_byte_offset`) so the agent pulls detail on demand.
5. **Bounded silence (`MAX_UNSUPERVISED_PARK_MS = 15 * 60 * 1000`).** No turn may stay parked for more than
   **15 minutes** while _any_ child task, subagent, question, intent, subscription, or timer is outstanding —
   and if the wake set ever becomes empty while parked, the loop wakes **immediately** (`0 ms`).

---

## 2. Verified current state

> [!IMPORTANT]
> Every row was verified by the command in the Evidence column on 2026-09-20. Nothing here is inferred from
> a doc comment or from `TODO.md`.

| Component                                                 | Claimed                                                | Actual                                                                                                                                                                                                                                                                                                                                                                                                                               | Evidence                                                                                                                      |
| --------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| `AsyncToolRuntime::execute_or_promote`                    | 2.5 s auto-backgrounding                               | **Zero production callers**; 2 call sites, both `#[cfg(test)]`                                                                                                                                                                                                                                                                                                                                                                       | `grep -rn "execute_or_promote" crates/`                                                                                       |
| `AgentInbox::drain_messages`                              | Turn-start delivery                                    | **Zero external callers**                                                                                                                                                                                                                                                                                                                                                                                                            | `grep -rn "drain_messages" crates/`                                                                                           |
| `IdleAwaitingInbox`                                       | Agent yields and wakes reactively                      | **Inert**; `set_idle_awaiting` called only from a test                                                                                                                                                                                                                                                                                                                                                                               | `grep -rn "set_idle_awaiting" crates/`                                                                                        |
| `TimerWheelService::tick`                                 | Fires due timers                                       | **Never called — not even in tests**                                                                                                                                                                                                                                                                                                                                                                                                 | `grep -rn "\.tick(" crates/flm-agent/` → no results                                                                           |
| `agent_loop/`                                             | Orchestrates tool execution                            | **Zero references** to the async subsystem                                                                                                                                                                                                                                                                                                                                                                                           | `grep -rn "AsyncToolRuntime\|AgentInbox\|PendingAsync\|ToolCallOutcome" .../agent_loop/`                                      |
| **Task cancellation (`inbox.rs:536-548`)**                | Wakes awaiting agent on cancel                         | **Silent stall bug:** `cancel_token.cancelled()` arm and `cancel_task()` **never call `inbox.deliver()`**                                                                                                                                                                                                                                                                                                                            | `inbox.rs:536-548` & `678-706` — parked agent waiting on a cancelled task stalls forever                                      |
| **Timer cancellation (`schedule/wheel.rs`)**              | Wakes awaiting agent when timer is disarmed            | **Silent stall bug:** `cancel_timer()` mutates state to `Disarmed` and **never notifies `AgentInbox`**                                                                                                                                                                                                                                                                                                                               | `tools/schedule/wheel.rs`                                                                                                     |
| **Subagents vs Tasks (`subagent.rs` vs `inbox.rs`)**      | Unified async supervision                              | **Split-brain:** `DurableAsyncTaskRecord::child_subagent_run_id` (`durable.rs:215`) is always `None`; `SubagentSupervisor` keeps a separate `parent_inbox: BTreeMap` (`subagent.rs:196`) invisible to `manage_tasks`                                                                                                                                                                                                                 | `grep -rn "child_subagent_run_id" crates/` → always `None`                                                                    |
| **Unbounded `manage_tasks(list)` (`schedule/manage.rs`)** | Compact task listing                                   | **Context bomb:** serialises full `Vec<DurableAsyncTaskRecord>` including every task's `args_json` and up to 64 KiB `live_output_tail` per task (`N * 64 KiB` uncapped)                                                                                                                                                                                                                                                              | `tools/schedule/manage.rs`                                                                                                    |
| **Unbounded `drain_messages` batch (`inbox.rs:300-327`)** | Safe turn-start delivery                               | Drains **all** queued `AgentInboxMessage`s with no batch byte cap; 10 completed tasks = `120 KiB` injected at once                                                                                                                                                                                                                                                                                                                   | `inbox.rs:300-327`                                                                                                            |
| `AgentMailboxHub`                                         | Delivers `PeerAgentMessage` into `AgentInbox`          | **Separate queue** (`mailbox.rs`); never touches `AgentInbox`                                                                                                                                                                                                                                                                                                                                                                        | `grep -rn "AgentInbox" crates/flm-agent/src/inbox/mailbox/mod.rs` → no results                                                |
| `AskQuestionTool::execute`                                | Suspends turn until user answers                       | **Blocks inside `Tool::execute`** on `oneshot::Receiver::await` (`ask_question.rs:238`)                                                                                                                                                                                                                                                                                                                                              | Hit by the 2.5 s auto-promotion / 30 s `DEFAULT_TOOL_TIMEOUT` ceiling                                                         |
| `PythonTool` (`monty`) stdout                             | Streams script output                                  | Buffers into local `String` via `PrintWriter::CollectString`; invisible mid-run                                                                                                                                                                                                                                                                                                                                                      | `python.rs:356-385`                                                                                                           |
| `HostDeviceBridge::launch_external_intent`                | Launches Android/iOS intents                           | Fire-and-forget boolean; **no `onActivityResult` / share / picker return path**                                                                                                                                                                                                                                                                                                                                                      | `device.rs:531-536, 622-625`                                                                                                  |
| `DurableOrchestrator`                                     | Persists to SQLite/IndexedDB `scheduled_timers`        | **In-memory `BTreeMap`s, never written to disk**; no such table exists                                                                                                                                                                                                                                                                                                                                                               | `grep -rn "scheduled_timers" crates/ app/` → no results                                                                       |
| `recover_system_state`                                    | Cold-start recovery                                    | Computes a full plan; **nothing calls it at startup**                                                                                                                                                                                                                                                                                                                                                                                | `grep -rn "recover_system_state" crates/`                                                                                     |
| wasm backgrounding                                        | Runs in the browser event loop                         | Polls once with a **noop waker**, then **drops the future**                                                                                                                                                                                                                                                                                                                                                                          | `inbox.rs:598-606`                                                                                                            |
| `OsNotificationRecord`                                    | Bridges to `UNUserNotificationCenter` / `AlarmManager` | In-memory `Vec`; only reader is one test assertion                                                                                                                                                                                                                                                                                                                                                                                   | `grep -rn "os_notifications" crates/`                                                                                         |
| CLI / FFI / app task views                                | —                                                      | **No surface exists at all**                                                                                                                                                                                                                                                                                                                                                                                                         | `grep -rn "manage_tasks\|list_tasks\|TaskStatus" crates/flm-{cli,ffi,chat}/src` → none                                        |
| `manage_tasks(await_tasks)`                               | "Suspend turn awaiting `task_ids`"                     | **Stub**: hardcoded literal, drops `id`                                                                                                                                                                                                                                                                                                                                                                                              | `tools/schedule/wait_for.rs`                                                                                                  |
| `TimerCancelCondition::OnTaskCompleted`                   | Disarms watchdog on completion                         | **Real and correct**                                                                                                                                                                                                                                                                                                                                                                                                                 | `durable.rs:517-529`                                                                                                          |
| `ScriptScheduler` (`flm-chat/src/scripts/`)               | Durable scheduled workspace scripts                    | **Landed 2026-09-20 as a parallel path:** JSON ledger `scheduled_scripts.json` mirrored into `DurableOrchestrator`, FFI ticker (`api/scripts.rs`) + Android `WorkManager` / iOS `BGTaskScheduler` wakeups, `AgentInbox` delivery to owner run `scheduled_scripts`; **not** the `TABLE_SCHEDULED_TIMERS` ledger, and unreachable from the agent's prompt-only `schedule` tool — to be folded into the single wheel (L73.C.1, L72.D.1) | `crates/flm-chat/src/scripts/mod.rs`, `crates/flm-chat/src/scripts/scheduler/mod.rs`, `crates/flm-chat/tests/test_scripts.rs` |

---

## 3. Subagents as first-class async tasks (`AsyncTaskKind`)

`DurableAsyncTaskRecord` (`durable.rs:202-223`) **already** defines `child_subagent_run_id: Option<String>` and
`ToolIdempotencyClass::SubagentExecution`, but `inbox.rs:503` hardcodes `child_subagent_run_id: None` while
`SubagentSupervisor` (`subagent.rs:196`) maintains a completely separate `parent_inbox: BTreeMap`.

We unify them: **a subagent is an async task whose execution body is a child `AgentLoop` run.**

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NetworkTaintState {
    Untainted,
    TaintedByOutboundAccess,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExternalIntentKind {
    ShareSheet,
    FilePicker,
    CameraCapture,
    OAuthRedirect,
    CustomAction { action_uri: Arc<str> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsyncTaskKind {
    /// Backgrounded tool call (`shell`, `http_request`, `web_fetch`, ...).
    ToolCall {
        tool_name: ToolWireName,
    },
    /// Embedded `monty` Python script with incremental stdout/milestone streaming.
    PythonScript {
        suspensions_count: u32,
        network_taint: NetworkTaintState,
    },
    /// Spawned child subagent run (`spawn_subagent`).
    Subagent {
        subagent_run_id: SubagentRunId,
        trajectory_id: TrajectoryId,
        role: SubagentRole,
        model_id: ModelId,
        steps_completed: StepIndex,
        max_steps: StepIndex,
        last_tool_called: Option<ToolWireName>,
    },
    /// Pending user clarification prompt (`ask_question`).
    UserQuestion {
        question_id: QuestionId,
        question_preview: InlinePreviewText,
    },
    /// Pending native OS / Android / iOS external intent or file picker (`external_intent`).
    ExternalIntent {
        intent_id: IntentId,
        intent_kind: ExternalIntentKind,
    },
    /// Continuous event watch subscription (`BoxVfs` path, battery/thermal threshold, clipboard, webhook).
    EventSubscription {
        subscription_id: SubscriptionId,
        events_delivered: u32,
    },
}
```

Because every subagent is registered in `AsyncToolRuntime` with `AsyncTaskKind::Subagent`:

- **`manage_tasks(action="list")`** returns every running/completed tool task **and** every running/completed
  subagent (with its `subagent_run_id`, `role`, `model_id`, `steps_completed / max_steps`, `last_tool_called`,
  and elapsed `DurationMs`). The parent agent can also filter by `ListFilter::SubagentsOnly` or `ListFilter::ActiveOnly`.
- **`manage_tasks(action="status", id="task_0003")` (or `id="sub_0001"`)** returns the subagent's live step
  progress, token/tool budget consumption, latest reasoning/tool headline, and `TaskLease` health.
- **`manage_tasks(action="logs", id="task_0003", window=...)`** streams a bounded window of the subagent's
  live transcript/output `LogRingBuffer`.
- **`manage_tasks(action="send_input", id="task_0003", input="Focus on crates/flm-agent first", delivery_mode="preempt_in_flight_turn")`**
  delivers a `PeerAgentMessage` with `SteeringDeliveryMode::PreemptInFlightTurn` directly into that subagent's
  `AgentInbox`, steering it mid-run without needing a separate tool.
- **`manage_tasks(action="wait_for", handles=["task_0001", "sub_0001"])`** parks the parent turn until either
  the shell build or the researcher subagent settles (or a 15-minute check-in fires).
- **`manage_tasks(action="cancel", id="sub_0001", cascade="cascade_descendants")`** cancels the subagent's
  `CancellationToken` tree, stops all of its descendant tasks/subagents, and **unconditionally** delivers a
  terminal `SubagentReported { status: SubagentOutcomeStatus::CancelledByUser }` message to the parent.

---

## 4. Context-window immunity: never overflow on tool responses or inbox bursts

A major failure mode in agentic systems is **context blow-up from async returns**:

- Today `manage_tasks(action="list")` (`schedule.rs:675-680`) serialises the raw `Vec<DurableAsyncTaskRecord>`,
  which embeds every task's full `args_json` **and** up to `64 KiB` of `live_output_tail` per task. Ten tasks =
  up to `640 KiB` (~160k tokens) in one tool response.
- Even with `ToolOutputBudgetGuard` (`DEFAULT_TOOL_OUTPUT_CAP_BYTES = 12 KiB`) on individual tool outputs, if 8
  background tasks and 4 subagents finish while the agent is parked, `drain_messages()` injects $12 \times 12\text{ KiB} = 144\text{ KiB}$ into the next turn at once.

### 4.1 Three-level byte budget hierarchy

All numbers are named `const`s in `crates/flm-agent/src/inbox/mod.rs` (never inline literals, AGENTS.md §2) and
scale down proportionally when `ContextPlanner::remaining_input_budget()` is below `32 KiB`:

| Budget level                                                                     | Named constant                                                   | Hard ceiling                       | What it bounds                                                                                                                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Per-item summary row** (in `list` or check-in digest)                          | `MAX_TASK_SUMMARY_ROW_BYTES`                                     | `384 B`                            | One `TaskSummary` / `SubagentSummary` / `TimerSummary`: ids, kind, state, elapsed ms, step count, `total_output_bytes`, and a 120-byte single-line headline. **Zero `args_json`, zero `live_output_tail`.**                                                                                                                               |
| **Per-event inbox envelope** (on `Completed` / `Cancelled` / `SubagentReported`) | `MAX_INBOX_EVENT_ENVELOPE_BYTES`                                 | `1_024 B` (`1 KiB`)                | One `AgentInboxMessage` injected at turn start: handle id, terminal status, duration, `total_output_bytes`, `head_preview` (first 256 B), `tail_preview` (last 512 B), and `next_byte_offset` / `trajectory_id` pointer for pagination.                                                                                                   |
| **Per-turn inbox drain batch** (total across all events in one wakeup)           | `MAX_TURN_INBOX_BATCH_BYTES`                                     | `8_192 B` (`8 KiB`, ~2,000 tokens) | Sum of all `AgentInboxMessage` envelopes drained into a single turn. If more events arrived while parked, the highest-priority terminal events are delivered in full envelope form (`1 KiB` each) and any remaining queued events are collapsed into a single `OverflowDigest { count, handles }` or left in `Pending` for the next step. |
| **Explicit paginated `logs` / `status` call**                                    | `DEFAULT_LOG_WINDOW_MAX_BYTES` / `DEFAULT_TOOL_OUTPUT_CAP_BYTES` | `4_096 B` default (`12_288 B` max) | Only when the model explicitly calls `manage_tasks(action="logs", id=..., window={ since_byte_offset, max_bytes })` does it receive a larger slice, always bounded by `min(window.max_bytes, DEFAULT_TOOL_OUTPUT_CAP_BYTES, remaining_context_bytes / 4)`.                                                                                |

### 4.2 Store-and-pointer pattern (zero data loss, tiny context footprint)

When a background tool or subagent produces `80 KiB` of output or a 15-page research report:

1. The full output is persisted out-of-band in the durable ledger / `TrajectoryStore` (and addressable by
   `(task_id, byte_offset)` or `(trajectory_id, turn_index)`).
2. The `AgentInboxMessage` delivered to the parent turn contains **only** the `1 KiB` `TaskTerminalEnvelope`:
   - `id`: `AsyncHandle` (`"task_0001"` or `"sub_0001"`),
   - `outcome`: `TerminalOutcome::Completed` | `Failed` | `Cancelled { by: CancelInitiator }` | `LeaseExpired`,
   - `total_output_bytes`: `ByteCount(81_920)`,
   - `completeness`: `OutputWindowCompleteness::TruncatedWithPointer { head_preview, tail_preview, next_offset }` (or `OutputWindowCompleteness::CompleteInline { body }` when $\le 768\text{ B}$, eliminating boolean traps like `inlined_complete: bool`).

### 4.3 Semantic event superseding, coalescing, and `InboxPriorityTier` ordering

To maximize signal-to-token density inside the `8 KiB` `MAX_TURN_INBOX_BATCH_BYTES` ceiling, `RunInboxSlot::drain_messages_bounded` applies three deterministic compaction rules before rendering `<inbox_batch>`:

1. **Terminal-supersedes-milestone rule:** If a terminal event (`AsyncToolTerminated`, `SubagentReported`, `TimerDisarmed`) is present for `handle: AsyncHandle`, any queued, undrained intermediate `AsyncToolMilestone` or `SubagentHeartbeat` events for the **same** `handle` are superseded and dropped in $O(1)$ before budget accounting.
2. **Burst coalescing for subscriptions & check-ins:** Multiple queued `EventSubscriptionTriggered` events for the same `SubscriptionId` fold into a single `CoalescedSubscriptionEnvelope { subscription_id, trigger_count: NonZeroU32, first_at: UnixTimestampMs, latest_at: UnixTimestampMs, sample_payloads }`. Multiple `SupervisorCheckInDue` ticks fold into the single newest snapshot.
3. **Strict `InboxPriorityTier` ordering (ties broken by `(UnixTimestampMs, DurableMsgId)`):**
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
   #[repr(u8)]
   pub enum InboxPriorityTier {
       /// Immediate human follow-up or `PreemptInFlightTurn` peer/parent steering.
       P0_PreemptSteering = 0,
       /// Terminal outcome (`Completed`/`Failed`/`Cancelled`/`LeaseExpired`) for a handle in `IdleAwaitingInbox`.
       P1_AwaitedTerminal = 1,
       /// Interactive user prompt answer (`qst_*`) or Android/iOS external intent return (`int_*`).
       P2_InteractiveResolution = 2,
       /// Terminal outcome of a non-awaited background task, subagent, or scheduled Python job.
       P3_BackgroundTerminal = 3,
       /// Fired timers (`tmr_*`), edge-triggered subscriptions (`evt_*`), milestones, and 15-min check-ins.
       P4_PeriodicAndMilestone = 4,
   }
   ```

---

## 5. The park protocol, unconditional terminal delivery, 15-minute check-ins, and zero-stall guarantees

### 5.1 Sequence

```mermaid
sequenceDiagram
  participant M as Model
  participant T as Tool (manage_tasks / ask_question / intent)
  participant L as AgentLoop
  participant I as AgentInbox + TimerWheel
  participant W as World (Task / Subagent / User / OS)

  M->>T: wait_for { handles: [task_0001, sub_0001, qst_0001], wake: any }
  T->>I: resolve handles (synchronous; never awaits)
  Note over T: partition -> settled / pending
  alt nothing pending
    T-->>M: Settled { envelopes (<= 1 KiB each, <= 8 KiB total) }
    Note over L: turn continues
  else some pending
    T->>I: set_idle_awaiting(pending)
    T-->>M: Parked { pending, already_settled, next_check_in_at_ms }
    L->>I: idle_state(run_id)? -> Some(idle)
    L->>I: arm clamping check-in timer at min(user_timeout, now + 15 min)
    Note over L: StepControl::Park — snapshot KV, END turn
    W->>I: deliver(AsyncToolTerminated | SubagentReported | UserQuestionResolved | TimerDisarmed | SupervisorCheckInDue)
    I->>I: queue.push + remove from pending_set + compare_exchange(Parked, Waking) + notify_one
    I->>L: reactive wake
    L->>I: drain_messages_bounded(run, new_turn_id, MAX_TURN_INBOX_BATCH_BYTES)
    L->>M: new turn with <= 8 KiB envelopes + compact health digest
  end
```

### 5.2 Unconditional terminal delivery via consuming RAII `TerminalDeliveryGuard` (why a cancelled task or subagent can never stall the agent)

To make silent death **unrepresentable at the type level**, no background future, subagent, timer, question, or
intent can mutate `DurableOrchestrator` directly. Registration returns a linear, non-`Copy`, non-`Clone`
`TerminalDeliveryGuard`:

```rust
#[must_use = "TerminalDeliveryGuard must be explicitly completed or its Drop will emit an AbortedOrCancelled message"]
pub struct TerminalDeliveryGuard {
    slot: Arc<RunInboxSlot>,
    handle: AsyncHandle,
    log_ring: Arc<LogRingBuffer>,
}

#[must_use]
pub struct DeliveredReceipt {
    pub msg_id: DurableMsgId,
    pub envelope_bytes: ByteCount,
}

impl TerminalDeliveryGuard {
    /// Consumes `self` by value, commits the terminal outcome, enqueues the `<= 1 KiB` envelope into `slot`,
    /// performs the `Parked -> Waking` CAS wakeup, and prevents `Drop` from running via `ManuallyDrop`.
    pub fn complete(self, outcome: TerminalOutcome, now: UnixTimestampMs) -> DeliveredReceipt {
        let this = std::mem::ManuallyDrop::new(self);
        this.slot.commit_and_deliver_terminal(this.handle, &this.log_ring, outcome, now)
    }
}

impl Drop for TerminalDeliveryGuard {
    fn drop(&mut self) {
        // Reached ONLY if the future was cancelled (`cancel_token.cancelled()`), aborted, or panicked
        // without calling `.complete(...)`. Unconditionally delivers `TerminalOutcome::CancelledOrAborted`.
        let now = UnixTimestampMs::now();
        let _receipt: DeliveredReceipt = self.slot.commit_and_deliver_terminal(
            self.handle,
            &self.log_ring,
            TerminalOutcome::Cancelled { by: CancelInitiator::FutureDroppedOrCancelled },
            now,
        );
    }
}
```

- **Compile-time linearity:** Because `complete(self, ...)` consumes `self` by value and `TerminalDeliveryGuard`
  does not implement `Clone`, double-completion is a **compile error**, and forgetting to call `complete` on any
  control-flow path (including `tokio::select!` cancellation or panic unwind) is guaranteed to run `Drop::drop`
  and wake the parent.

### 5.3 Four layers of zero-stall protection

| Layer                                                                        | Hazard prevented                                                                                                          | Mechanism                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **L1 — Resolve-now partition + atomic `deliver()`**                          | Parking on an already-finished or just-cancelled handle                                                                   | `wait_for` partitions handles atomically; if all are already terminal (`Completed` / `Failed` / `Cancelled` / `Disarmed`), it returns `Settled` immediately and never registers `IdleAwaitingInbox`. If a delivery races between registration and `StepControl::Park`, `deliver()` transitions `RunParkState::Parked -> Waking`, so the loop sees `Waking` and does not park.            |
| **L2 — Empty-wake-set invariant (`NonEmptyVec<AsyncHandle>`)**               | Last handle in a `Parked` session's wait set is removed/cancelled without waking                                          | `IdleAwaitingInbox` holds `pending_handles: NonEmptyVec<AsyncHandle>`. Whenever _any_ handle transitions to terminal, `RunInboxSlot` removes it from `pending_handles`. If the last handle is removed (or `WakePolicy::Any` is satisfied), `RunInboxSlot` **unconditionally** transitions `Parked -> Waking` and fires `notify.notify_one()`.                                            |
| **L3 — Mandatory 15-minute check-in (`MAX_UNSUPERVISED_PARK_MS = 900_000`)** | Long-running subagent, 3-hour timer, unanswered user question, or hung external process leaves the agent silent for hours | Every `StepControl::Park` clamps its `ParkTimeoutBudget` to `min(explicit_timeout, earliest_timer, now + Duration::from_mins(15))` by arming `TimerKind::SupervisorCheckIn` (`OnAnyInboxMessage`). At most 15 minutes can pass before the agent wakes with a $\le 2\text{ KiB}$ health digest (all running tasks & subagents), inspects progress, and either steers/cancels or re-parks. |
| **L4 — Renewable `TaskLease` + orphan sweep**                                | Worker deadlock (e.g. infinite C FFI loop or wedged subprocess/subagent) that neither produces output nor yields          | Every task/subagent carries `TaskLease { expires_at: MonotonicInstant, max_wall_clock: Duration }` (renewed on stdout, tool call, or subagent turn heartbeat). On expiry, the supervisor kills the process group (`killpg` / Job Object), drops its `TerminalDeliveryGuard`, and delivers `TerminalOutcome::LeaseExpired` to wake the parent.                                            |

---

## 6. Strongly-typed API (`manage_tasks` unified over tasks, subagents, timers, questions, intents, subscriptions)

### 6.1 Stack-allocated `Copy` handle newtypes (`0` heap allocations, `24-byte` niche-optimized `AsyncHandle`)

```rust
/// Fixed 23-byte stack-allocated ASCII identifier (`"task_018f3a9b4c2d7e10"`, `"sub_018f3a9b4c2d7e10"`).
/// Full 64-bit `fast_rands` hex entropy (`16` hex chars) + up to 6-byte prefix, `NonZeroU8` length for
/// `Option<CompactId>` / `Option<AsyncHandle>` niche optimization (`size_of::<Option<AsyncHandle>>() == 24`).
/// Implements `Copy`, `Eq`, `Ord`, `Hash`, `Display`, `FromStr`, `Serialize`, `Deserialize`, `JsonSchema`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompactId {
    bytes: [u8; 22],
    len: std::num::NonZeroU8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AsyncTaskId(CompactId);     // prefix: TASK_ID_PREFIX ("task_")
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SubagentRunId(CompactId);   // prefix: SUBAGENT_ID_PREFIX ("sub_")
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TimerId(CompactId);         // prefix: TIMER_ID_PREFIX ("tmr_")
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QuestionId(CompactId);      // prefix: QUESTION_ID_PREFIX ("qst_")
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IntentId(CompactId);        // prefix: INTENT_ID_PREFIX ("int_")
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SubscriptionId(CompactId);  // prefix: SUBSCRIPTION_ID_PREFIX ("evt_")

/// Parsed once at the tool boundary via `FromStr` / custom `Deserialize` and emitted in `JsonSchema`
/// as a single string schema (`pattern: "^(task|sub|tmr|qst|int|evt)_[0-9a-f]{1,16}$"`), avoiding
/// `#[serde(untagged)]` 6-way `anyOf` schema bloat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AsyncHandle {
    Task(AsyncTaskId),
    Subagent(SubagentRunId),
    Timer(TimerId),
    Question(QuestionId),
    Intent(IntentId),
    Subscription(SubscriptionId),
}
```

### 6.2 Strongly-typed request & domain enums (zero boolean traps, zero bare primitives)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SteeringDeliveryMode {
    /// Deliver into the subagent's inbox for the start of its next turn.
    #[default]
    QueueForNextTurn,
    /// Preempt in-flight token generation at the next step boundary and inject immediately.
    PreemptInFlightTurn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CancellationScope {
    /// Cancel both the target handle and all spawned child tasks/subagents (safe default).
    #[default]
    CascadeDescendants,
    /// Cancel only the target handle.
    TargetOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ManageTasksRequest {
    /// Query running/completed tasks, subagents, timers, questions, intents, and subscriptions.
    /// Each row is capped at `MAX_TASK_SUMMARY_ROW_BYTES` (384 B) and total response <= 8 KiB.
    List {
        #[serde(default)] filter: ListFilter,
        #[serde(default)] cursor: Option<PaginationCursor>,
    },
    /// Inspect detailed live status of one task, subagent (step/turn/model/last tool), timer, or handle.
    Status {
        id: AsyncHandle,
    },
    /// Read a bounded window (`<= 4 KiB` default, `<= 12 KiB` max) of a task's stdout or a subagent's live transcript.
    Logs {
        id: AsyncHandle,
        #[serde(default)] window: LogWindow,
    },
    /// Send stdin to a running process task OR send a steering `PeerAgentMessage` to a running subagent.
    SendInput {
        id: AsyncHandle,
        input: NonEmptyString,
        #[serde(default)] delivery_mode: SteeringDeliveryMode,
    },
    /// Declare that the turn has nothing left to do until these handles settle. Never blocks.
    WaitFor {
        handles: NonEmptyVec<AsyncHandle>,
        #[serde(default)] wake: WakePolicy,
        /// Clamped by constructor to `MAX_UNSUPERVISED_PARK_MS` (900 s / 15 min) so the agent always checks in.
        #[serde(default)] timeout: ParkTimeoutBudget,
        /// Optional byte watermark that wakes the turn when a watched task emits this many new log bytes.
        #[serde(default)] log_watermark: Option<ByteCountWatermark>,
    },
    /// Subscribe to edge-triggered file, device, or webhook events.
    Subscribe {
        spec: EventSubscriptionSpec,
    },
    /// Cancel a task, stop a subagent (and its descendant tree), disarm a timer, or dismiss a prompt/intent.
    /// Always enqueues a terminal `AgentInboxMessage` into the owner's inbox via `TerminalDeliveryGuard`.
    Cancel {
        id: AsyncHandle,
        #[serde(default)] reason: Option<CancellationReason>,
        #[serde(default)] cascade: CancellationScope,
    },
}
```

---

## 7. Zero-copy string pipeline, `RadixKvCache` prefix stability, and lock-free concurrency

### 7.1 Zero-copy strings, inline handle IDs, and `md-tmpl` pre-sized rendering

Current hot-path string hazards identified in `crates/flm-agent`:

1. **Per-call template & schema re-allocation (`tool_prompts.rs:101-112`, `tool.rs`):** `define_tool_prompt_renderer!` re-runs `Params::builder().build().render()` and `.trim().to_owned()` on every `Tool::spec()` call, and `ToolSpec::from_schema::<T>()` re-computes `schemars::schema_for!(T)` + `serde_json::to_value` every time `ToolRegistry::specs()` is queried.
2. **Multi-pass allocation in `sanitize_prompt_interpolation` (`tool_prompts.rs:60-95`):** Allocates `input.to_owned()` even when no `<` is present (`line 86`), and runs 22 sequential `.contains(tag)` + `.replace(tag, replacement)` passes, allocating a new `String` per matched tag.
3. **Deep string cloning across `AgentInbox` → `DurableOrchestrator` → `Message` (`inbox.rs:138-199`, `message.rs:22-45`):** Delivering and draining a single `AgentInboxMessage` clones `task_id`, `tool_name`, `output_text`, `sender_id`, and `content` up to 4 times.

Required zero-copy pipeline:

- **Stack-inline `Copy` handle IDs (`CompactId` — `0` heap allocations):** `AsyncTaskId`, `SubagentRunId`, `TimerId`, `QuestionId`, `IntentId`, and `SubscriptionId` are `Copy` 16-byte ASCII structs (`[u8; 16]` + length byte) with `as_str(&self) -> &str` and direct `f.write_str(id.as_str())` (`AGENTS.md` §16).
- **`OnceLock<ToolSpec>` + `Arc<str>` static schema & prompt caching:** Every `ToolSpec` (name `ToolWireName`, description `Arc<str>`, and canonical pre-serialized JSON schema `Arc<str>`) is initialized once in a `OnceLock<ToolSpec>` on first access; subsequent `ToolRegistry::specs()` calls clone an `Arc` in $O(1)$ with **zero** heap allocations or schema traversals.
- **Zero-copy `sanitize_prompt_interpolation<'a>(input: &'a str) -> Cow<'a, str>`:** Fast-path `memchr::memchr(b'<', input.as_bytes()).is_none()` returns `Cow::Borrowed(input)` (`0` allocations). When `<` is present, a single-pass byte scanner writes into one pre-sized `String::with_capacity(input.len() + 16)`.
- **Pre-sized `md-tmpl` `render_into(&mut String)` buffers:** All inbox wakeup envelopes (`prompts/hooks/inbox_wakeup_batch.tmpl.md`), supervisor health digests, and tool responses render directly into a reusable, capacity-reserved turn scratch buffer (`String::with_capacity(MAX_TURN_INBOX_BATCH_BYTES)`) and freeze into `Arc<str>` for `ContentPart::Text(Arc<str>)` / `ContentPart::ToolResult { output: Arc<str>, .. }`.

### 7.2 `RadixKvCache` optimization: 3-zone static-to-dynamic prompt stratification

An LLM's `RadixKvCache` (`crates/flm-runtime`) is a prefix tree over token IDs. Mutating even one token in the system prompt or an earlier turn invalidates every subsequent KV block and forces a full-context re-prefill. All prompt construction in `flm-agent` MUST obey strict **3-zone stratification**:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ZONE 0: Immutable System & Tool Prefix (100% cached across entire session)   │
│  • Static persona prompt (`prompts/personas/*.tmpl.md`)                      │
│  • Deterministically sorted (`BTreeMap<ToolWireName, ToolSpec>`) tool block  │
│  • Pre-tokenized once into `Arc<[TokenId]>` and pinned in `RadixKvCache`     │
│  • NEVER contains timestamps, `cwd`, battery/thermal stats, or active tasks  │
├──────────────────────────────────────────────────────────────────────────────┤
│ ZONE 1: Append-Only Conversation & Tool Trajectory (Incrementally KV-cached) │
│  • Past `User`, `Assistant`, `ToolCall`, and `ToolResult` turns are FROZEN   │
│  • A promoted tool's initial `ToolResult` (`PendingAsync { task_id }`) is    │
│    NEVER edited retroactively when the background task later finishes        │
│  • On `StepControl::Park`, the exact Zone 0 + Zone 1 KV block chain is       │
│    snapshotted under `IdleAwaitingInbox::radix_kv_snapshot_id`               │
├──────────────────────────────────────────────────────────────────────────────┤
│ ZONE 2: Tail-Appended Ephemeral Delta (Only tokens prefilled on wakeup)      │
│  • Appended at the very end of the token stream when waking from `Park`:     │
│    `<inbox_batch>` (sorted by `(UnixTimestampMs, DurableMsgId)`, <= 8 KiB)   │
│    + optional `<turn_context_delta>` (emitted ONLY when `cwd` or             │
│    `DeviceStatusPolicy` tier actually changed since the previous turn)       │
│  • Result: 0 history tokens re-prefilled on wake; TTFT < 15 ms               │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 7.3 Lock-free hot path (`RunInboxSlot`, typed `AtomicParkState` CAS wakeup, `ArcSwap` snapshot, & `LogRingBuffer`)

Today `AgentInbox::deliver()` (`inbox.rs:273-295`) locks two global `std::sync::Mutex`es sequentially (`self.orchestrator.lock()` then `self.state.lock()`), while `AsyncToolRuntime` locks a third `Mutex<RuntimeTaskHandles>` (`inbox.rs:385`). Under concurrent subagents, `PythonTool` stdout streaming, timer ticks, and 60 Hz UI activity polling, these coarse locks serialize unrelated threads.

Required lock-free architecture:

1. **Per-run lock-free inbox slot (`RunInboxSlot`) with `#[repr(u8)] enum RunParkState`:**
   - Stored in `DashMap<RunId, Arc<RunInboxSlot>>` and cached as a direct `Arc<RunInboxSlot>` inside each `AgentLoop` and `TerminalDeliveryGuard` (zero map lookups on steady-state delivery).
   - `queue: crossbeam_queue::ArrayQueue<AgentInboxMessage>` (bounded at `MAX_INBOX_QUEUE_DEPTH = 256`; overflow increments `dropped_overflow_count: AtomicU32` and coalesces into the next digest).
   - `park_state: AtomicParkState` wrapping `#[repr(u8)] pub enum RunParkState { Active = 0, Parked = 1, Waking = 2 }` + `notify: tokio::sync::Notify`.
   - **Wait-free producer `deliver()`:** Pushes `msg` into `slot.queue` and executes `slot.park_state.compare_exchange(RunParkState::Parked, RunParkState::Waking, Ordering::AcqRel, Ordering::Acquire)`. Only the thread that wins `Parked -> Waking` calls `slot.notify.notify_one()`.
2. **Single-owner lock-free `LogRingBuffer` (`64 KiB`):**
   - Each running task/subagent owns one preallocated `Box<[u8; 65536]>` ring buffer with an `AtomicU64` monotonic byte write cursor (`total_bytes_written`). Producer writes chunk bytes and advances the cursor with `Ordering::Release`; `manage_tasks(logs)` and `flm tasks logs --follow` read a consistent `Utf8LogSlice` window with `Ordering::Acquire` in $O(1)$ without acquiring a global task map mutex.
3. **Wait-free `ArcSwap<AgentActivitySnapshot>` for UI/CLI & `manage_tasks(list)`:**
   - `AsyncExecutionContext` publishes an `ArcSwap<AgentActivitySnapshot>` updated via Read-Copy-Update (RCU) on task/subagent/timer state transitions (and coalesced at $\le 60\text{ Hz}$ for byte-counter updates). Readers (`ChatApp::activity_snapshot()`, Flutter `BackgroundActivityPanel`, `flm tui`, and `manage_tasks(list)`) call `snapshot.load_full()` in $O(1)$ with **zero locks and zero heap allocations**.
4. **Asynchronous group-commit WAL flush (`DurableLedgerStore`):**
   - `deliver()` appends to a lock-free WAL channel (`ArrayQueue<LedgerWriteOp>`) drained by a background group-commit task (and flushed synchronously only at turn park/commit boundaries), keeping `deliver()` latency `< 200 ns` and completely off the inference/worker thread.

### 7.4 CoW `RadixKvCache` subagent prefix sharing (`ContextForkMode`), pre-compiled tool grammars, & deterministic replay

1. **Zero-prefill subagent spawning via `ContextForkMode`:**
   - `SubagentSpec` carries `context_fork: ContextForkMode { IsolatedWithSharedZone0Prefix, ForkParentPrefixSnapshot { parent_kv_snapshot_id: KvSnapshotId } }`.
   - Because Zone 0 (`BTreeMap<ToolWireName, ToolSpec>` + system prompt) is pinned in `RadixKvCache`, `IsolatedWithSharedZone0Prefix` skips 100% of system/tool schema prefill across every spawned subagent.
   - `ForkParentPrefixSnapshot` shares the parent run's Zone 0 + Zone 1 KV block pages via Copy-on-Write (`RadixKvCache::fork_snapshot`), so a subagent inspecting the current conversation starts decoding immediately after prefilling only its `<subagent_identity>` + task delta (`< 10 ms` spawn-to-first-token).
2. **Pre-compiled `ToolArgGrammarAutomaton` inside `OnceLock<ToolSpec>`:**
   - Each `OnceLock<ToolSpec>` pre-compiles a compact DFA/grammar mask over its discriminated-union tags (`action: "list" | "status" | ...`) and `CompactId` prefix patterns (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`), allowing constrained token decoding to prevent malformed tool calls and invalid handle prefixes before a turn is wasted.
3. **Deterministic async trajectory replay (`TrajectoryEvent::InboxBatchDrained`) & `libafl` state-machine fuzzing:**
   - Every turn wakeup records the exact compacted `Vec<(DurableMsgId, AgentInboxMessage)>` batch in `ConversationTree` so `flm replay` reproduces multi-task and subagent interleavings bit-identically without live timer/worker races.
   - All randomized state-machine and invariant verification uses `libafl` (`crates/flm-fuzz` coverage-guided in-process mutator/scheduler seeded with `fast_rands` — never `proptest`).

---

## 8. Chat overview & conversation list live activity architecture (`ConversationOverviewRow`, `ConversationLiveStatus`, & $O(\log N)$ index)

### 8.1 Verified defects in the current chat list (`flm-chat`, `flm-ffi`, `app/`)

| Location                                                                                                                                | Current implementation                                                                                              | Defect                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ConversationSummary` (`crates/flm-chat/src/types/mod.rs:771-786`)                                                                      | Contains only `id`, `title`, `created_at`, `updated_at`, `message_count`, `active_branch`, `preset`                 | **Zero live state:** no field indicates whether the conversation's agent is generating tokens, running a tool/Python script, supervising subagents, parked awaiting user input (`ask_question` / `ToolApproval` / `ExternalIntent`), parked on async work (`wait_for`), or holding unread background completions. Even `isPinned` is absent (`conversation_item.dart:22` hardcodes `isPinned = false` on every load!). |
| `ConversationListItem` (`app/lib/src/features/conversation/presentation/conversation_list_item.dart:43-71`)                             | Renders static `Icons.chat_bubble_outline` + `'${conversation.messageCount} msgs'`                                  | **Zero visual indicators or controls:** user cannot see which chat is running, what tool/subagent it is executing, what it is waiting for (`ask_question` vs `sub_0001` vs timer), or stop/cancel a runaway chat directly from the sidebar rail.                                                                                                                                                                       |
| `RedbTrajectoryStore::load_index` & `save_index` (`crates/flm-chat/src/storage/redb_store/tables.rs:66-112`) + `store_actor.rs:131-189` | Stores the **entire** `Vec<ConversationSummary>` as a single serialized blob under `META_INDEX_KEY` in `TABLE_META` | **$O(N)$ read-modify-write amplification:** every turn save deserializes all $N$ conversation summaries, linear-scans `index.iter().position(...)`, and re-serializes the entire vector back to `META_INDEX_KEY`; every `conversations(page)` call loads and deserializes all $N$ summaries just to slice `page.offset..end`.                                                                                          |

### 8.2 Strongly-typed `ConversationLiveStatus` & `ConversationWaitReason` (`flm-chat`, `flm-ffi`, Dart)

Every conversation in the overview list (`ConversationOverviewRow`) combines persisted metadata (`ConversationPinState`, `GoalProgressBadge`) with a live, zero-copy status projection (`ConversationLiveStatus`) computed from `RunInboxSlot`, `AsyncExecutionContext`, `SubagentSupervisor`, and `UserQuestionBroker`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConversationPinState {
    Pinned { pinned_at_unix_ms: UnixTimestampMs },
    Unpinned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "wait_kind", rename_all = "snake_case")]
pub enum ConversationWaitReason {
    /// Blocked on human answer (`ask_question`) — floats to top of sidebar with amber badge.
    UserQuestion {
        question_id: QuestionId,
        question_preview: InlinePreviewText,
    },
    /// Blocked on human command/policy approval modal card.
    ToolApproval {
        tool_name: ToolWireName,
        resource_summary: InlinePreviewText,
    },
    /// Blocked on Android/iOS external intent (`ActivityResultLauncher` / picker / share sheet).
    ExternalIntent {
        intent_id: IntentId,
        intent_kind: ExternalIntentKind,
    },
    /// Parked via `wait_for` on background tasks/subagents (with 15-minute check-in armed).
    AsyncWork {
        pending_tasks: u16,
        pending_subagents: u16,
        primary_handle: AsyncHandle,
        primary_headline: InlinePreviewText,
        next_check_in_at_ms: UnixTimestampMs,
    },
    /// Parked until the next scheduled timer or cron job fires.
    ScheduledTimer {
        timer_id: TimerId,
        description: InlinePreviewText,
        next_fire_at_ms: UnixTimestampMs,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ConversationLiveStatus {
    /// Actively decoding tokens or prefilling on GPU/NPU.
    Generating {
        model_id: ModelId,
        step_index: StepIndex,
        tokens_per_sec_x10: u32,
        active_background_tasks: u16,
        active_subagents: u16,
    },
    /// Foreground turn is executing an inline or `< 2.5s` tool call.
    ExecutingTool {
        tool_name: ToolWireName,
        elapsed_ms: DurationMs,
        active_subagents: u16,
    },
    /// Turn is parked (`StepControl::Park`) awaiting a specific human, OS, task, subagent, or timer event.
    Parked {
        reason: ConversationWaitReason,
    },
    /// Foreground turn is idle, while background tasks/subagents/timers continue running asynchronously.
    BackgroundRunning {
        running_tasks: u16,
        running_subagents: u16,
        armed_timers: u16,
        primary_headline: InlinePreviewText,
    },
    /// Idle with unread background completions/reports that arrived while viewing another conversation.
    IdleWithUnreadActivity {
        unread_completions: NonZeroU16,
        latest_headline: InlinePreviewText,
        armed_timers: u16,
    },
    /// Completely idle (optionally with armed future reminders/cron timers).
    Idle {
        armed_timers: u16,
    },
    /// Last turn halted due to an unhandled error or expired lease requiring attention.
    AttentionRequired {
        error_headline: InlinePreviewText,
    },
}
```

### 8.3 Optimal chat list storage (`TABLE_CONVERSATION_SUMMARIES`) & wait-free `ArcSwap<ConversationListSnapshot>`

1. **Key-ordered `TABLE_CONVERSATION_SUMMARIES` in `redb` ($O(\log N)$ per-row updates):**
   - Replaces the single `META_INDEX_KEY` `Vec<ConversationSummary>` blob in `redb_store.rs:602-627` with a dedicated `TABLE_CONVERSATION_SUMMARIES` keyed by `ConversationId` plus a secondary sort index `TABLE_CONVERSATION_ORDER` keyed by `(u8 /* PinRank */, Reverse<u64 /* updated_at_ms */>, ConversationId)`. Updating a conversation title, message count, or pin state writes **one `< 256 B` row** in $O(\log N)$ instead of rewriting all $N$ conversations.
2. **Wait-free `ArcSwap<ConversationListSnapshot>` + `ChatListDeltaEvent` stream:**
   - `ChatApp` maintains an in-memory `ArcSwap<ConversationListSnapshot>` ordered by `(SectionRank { NeedsAttentionOrActive, Pinned, Recent }, Reverse<last_activity_ms>)`.
   - When any conversation transitions state (`Generating` → `ExecutingTool` → `Parked` → `IdleWithUnreadActivity`), `ChatApp` updates that conversation's entry via RCU (`ArcSwap`) and emits a typed `ChatListDeltaEvent::RowUpdated(ConversationOverviewRow)` over FFI/TUI so the sidebar rail updates in `< 1 ms` with **zero** `store_actor` disk reads.
3. **UI & CLI chat overview indicators:**
   - **Flutter `ConversationRail` & `ConversationListItem`:**
     - Automatic top **"Active & Needs Input"** section for conversations in `Parked(UserQuestion | ToolApproval | ExternalIntent)`, `Generating`, `ExecutingTool`, or `Parked(AsyncWork)`.
     - Live subtitle + status pill showing exact activity (`"Generating · 44.2 tok/s"`, `"Running python · 2 subagents"`, `"Needs Input: Which database target?"`, `"Waiting for sub_0001 (Codebase Researcher) · check-in 12m"`, `"2 unread task results"`), `/goal` chip (`"Goal 3/10"`), and an inline `[Stop]` / `[Cancel]` icon button directly on active tiles.
   - **CLI (`flm chat --list` / `flm conversations` / `flm tui`):**
     - Renders the live `ConversationOverviewRow` table (`PIN`, `STATE`, `ID`, `TITLE`, `DOING / WAITING FOR`, `TASKS/SUBS`, `GOAL`, `UNREAD`, `UPDATED`) with `--active`, `--waiting-for-user`, `--unread`, and `--json` flags.

### 8.4 Strongly-typed Dart / Flutter specification (`conversation_live_status.dart` — `AGENTS.md` §0.7)

On the Flutter side (`app/lib/src/features/conversation/models/`), `ConversationItem` MUST NOT use boolean flags (`bool isPinned`, `bool isRunning`, `bool needsInput`) or raw string switches. It must mirror the Rust `#[serde(tag = ...)]` representation using Dart 3 `sealed class` hierarchies and enhanced enums:

```dart
enum ConversationSectionRank implements Comparable<ConversationSectionRank> {
  needsInputOrActive(rank: 0, headerTitle: StringConstants.sectionActiveAndNeedsInput),
  pinned(rank: 1, headerTitle: StringConstants.sectionPinned),
  recent(rank: 2, headerTitle: StringConstants.sectionRecent);

  const ConversationSectionRank({required this.rank, required this.headerTitle});
  final int rank;
  final String headerTitle;

  @override
  int compareTo(ConversationSectionRank other) => rank.compareTo(other.rank);
}

sealed class ConversationPinState {
  const ConversationPinState();
}

final class ConversationPinned extends ConversationPinState {
  const ConversationPinned({required this.pinnedAtUnixMs});
  final int pinnedAtUnixMs;
}

final class ConversationUnpinned extends ConversationPinState {
  const ConversationUnpinned();
}

sealed class ConversationWaitReason {
  const ConversationWaitReason();
  String get badgeLabel;
  bool get requiresUserAction;
}

final class WaitingForUserQuestion extends ConversationWaitReason {
  const WaitingForUserQuestion({required this.questionId, required this.questionPreview});
  final String questionId;
  final String questionPreview;
  @override
  String get badgeLabel => '${StringConstants.needsInputPrefix}$questionPreview';
  @override
  bool get requiresUserAction => true;
}

final class WaitingForToolApproval extends ConversationWaitReason {
  const WaitingForToolApproval({required this.toolName, required this.resourceSummary});
  final String toolName;
  final String resourceSummary;
  @override
  String get badgeLabel => '${StringConstants.approveToolPrefix}$toolName ($resourceSummary)';
  @override
  bool get requiresUserAction => true;
}

final class WaitingForExternalIntent extends ConversationWaitReason {
  const WaitingForExternalIntent({required this.intentId, required this.intentKind});
  final String intentId;
  final String intentKind;
  @override
  String get badgeLabel => '${StringConstants.awaitingOsIntentPrefix}$intentKind';
  @override
  bool get requiresUserAction => true;
}

final class WaitingForAsyncWork extends ConversationWaitReason {
  const WaitingForAsyncWork({
    required this.pendingTasks,
    required this.pendingSubagents,
    required this.primaryHandle,
    required this.primaryHeadline,
    required this.nextCheckInAtMs,
  });
  final int pendingTasks;
  final int pendingSubagents;
  final String primaryHandle;
  final String primaryHeadline;
  final int nextCheckInAtMs;
  @override
  String get badgeLabel => '${StringConstants.waitingForPrefix}$primaryHandle · $primaryHeadline';
  @override
  bool get requiresUserAction => false;
}

final class WaitingForScheduledTimer extends ConversationWaitReason {
  const WaitingForScheduledTimer({
    required this.timerId,
    required this.description,
    required this.nextFireAtMs,
  });
  final String timerId;
  final String description;
  final int nextFireAtMs;
  @override
  String get badgeLabel => '${StringConstants.scheduledPrefix}$description';
  @override
  bool get requiresUserAction => false;
}

sealed class ConversationLiveStatus {
  const ConversationLiveStatus();
  bool get canStopOrCancel;
}
```

---

## 9. Cross-platform execution, persistence, introspection, and performance summary

- **Cross-platform matrix:** fixes `wasm32` noop-waker drop (`inbox.rs:598-606` →
  `wasm_bindgen_futures::spawn_local`), adds deadline-sleeping `TimerWheelDriver` (`tokio::time::sleep_until`
  on native, `setTimeout` on Web), reconciles monotonic + wall-clock drift across iOS `0xdead10cc` / Android
  Doze / Web bfcache suspend-resume, reaps whole child process groups (`killpg` / Windows Job Object), and
  bridges `notify_user_os: true` + Android `ActivityResultLauncher` / iOS pickers into `AgentInbox`.
- **Durable restart recovery (`redb` + IndexedDB/OPFS):** persists `async_tasks` (including `Subagent` kind),
  `scheduled_timers`, `open_questions`, `pending_intents`, and `active_subscriptions` transactionally with the
  inbox journal, and runs `recover_system_state` on `app_mount.rs`.
- **UI & CLI introspection (`AgentActivitySnapshot` & `ConversationListSnapshot`):** powers `flm tasks list|status|logs --follow|cancel|wait`,
  `flm chat --list`, `flm tui`, the Flutter background-activity drawer, and the live chat overview rail via
  wait-free `ArcSwap` snapshots.
- **Exactly one timer wheel and one ledger:** the `flm-chat` `ScriptScheduler` (§2) is absorbed into
  `TABLE_SCHEDULED_TIMERS` behind a typed `ScheduledPayload { AgentWakeupPrompt, WorkspaceScript }`, so background
  script wakeups, agent timers, `manage_tasks`, and the activity snapshot all read the same records
  (Tracks L72.D.1, L73.C.1–C.3).
- **Zero decode perturbation & KV cache preservation:** `0` steady-state allocations across 1,000 timer ticks,
  lock-free `RunInboxSlot` (`ArrayQueue` + CAS wake), single-owner `64 KiB` atomic `LogRingBuffer`, `OnceLock<ToolSpec>`
  - `Arc<str>` zero-copy payloads, 3-zone `RadixKvCache` stratification + CoW subagent prefix forking, and `libafl`
    coverage-guided state-machine verification.

---

## 10. Wave-by-wave implementation blueprint & dependency order (`TODO.md` Track L72 & L73)

To implement Track L72 + L73 with zero regressions, zero file-length violations (`< 1200` lines), and clean compile boundaries across parallel subagents, execute in six dependency-ordered waves:

| Wave                                                                                              | Items                                                                                                     | Target Crates & Files                                                                                                                                                                                                                                                                                                      | Unblocks                                                                                                                                                                                                                                                                 |
| :------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Wave 1: Foundation, File Split & Strongly-Typed Contracts**                                     | `L72.A.1` → `L72.A.2` → `L72.A.3` → `L72.A.4` → `L72.A.5`                                                 | `crates/flm-agent/src/tools/schedule/{mod,types,wheel,manage,ids}.rs`, `crates/flm-agent/src/storage/durable/mod.rs`, `crates/flm-agent/src/tool/mod.rs`, `crates/flm-agent/prompts/tools/manage_tasks.tmpl.md`                                                                                                            | Gives every downstream module `CompactId` (`AsyncTaskId`, `SubagentRunId`, `TimerId`, `QuestionId`, `IntentId`, `SubscriptionId`), `AsyncHandle`, `AsyncTaskKind::Subagent`, `ManageTasksRequest`, and recursive `oneOf`/`$ref` validation.                              |
| **Wave 2: Lock-Free Hot Path, Consuming `TerminalDeliveryGuard` & Park-Don't-Block Loop**         | `L72.F.2` + `L72.F.5` → `L72.B.1` → `L72.B.2` → `L72.B.3` → `L72.B.4` → `L72.B.5` → `L72.B.6`             | `crates/flm-agent/src/inbox/mod.rs`, `crates/flm-agent/src/agent_loop/mod.rs`, `crates/flm-agent/src/registry.rs`, `crates/flm-agent/src/subagents/subagent/mod.rs`                                                                                                                                                        | Replaces coarse mutexes with `RunInboxSlot` (`ArrayQueue` + `AtomicParkState` CAS) and `LogRingBuffer`, wires `StepControl::Park`, guarantees unconditional terminal delivery on finish/cancel/panic/drop, and enforces the 15-minute supervisor check-in & `TaskLease`. |
| **Wave 3: Context-Window Immunity, Unified Event Bus & 3-Zone `RadixKvCache`**                    | `L72.B.7` → `L72.B.8` → `L72.B.9` + `L72.F.3` → `L72.F.4` → `L72.F.6`                                     | `crates/flm-agent/src/inbox/mod.rs`, `crates/flm-agent/src/prompts/tool_prompts/mod.rs`, `crates/flm-agent/src/tools/ask_question.rs`, `crates/flm-agent/src/tools/{python,device}/mod.rs`, `crates/flm-runtime/src/prefix_cache/radix/mod.rs`, `prompts/hooks/inbox_wakeup_batch.tmpl.md`                                 | Enforces `384 B` row / `1 KiB` envelope / `8 KiB` turn budgets, semantic compaction + `InboxPriorityTier`, `OnceLock<ToolSpec>`, `Cow<'_, str>` sanitization, 3-zone `RadixKvCache` prefix stability, and CoW subagent KV prefix sharing.                                |
| **Wave 4: Cross-Platform Drivers & Durable Restart Recovery**                                     | `L72.C.1` → `L72.C.2` → `L72.C.3` → `L72.C.4` → `L72.C.5` + `L72.D.1` → `L72.D.2` → `L72.D.3`             | `crates/flm-agent/src/inbox/mod.rs`, `crates/flm-agent/src/tools/schedule/wheel.rs`, `crates/flm-chat/src/storage/redb_store/mod.rs`, `crates/flm-chat/src/app/app_mount.rs`, `crates/flm-web`                                                                                                                             | Fixes `wasm32` background future spawning, drives `TimerWheelService::tick()`, handles OS suspend/resume drift, reaps process groups, and persists/recovers all ledgers and KV snapshots across cold restarts.                                                           |
| **Wave 5: Live Introspection, Chat Overview Rail & `libafl` State-Machine Fuzzing**               | `L72.E.1` → `L72.E.2` → `L72.E.3` → `L72.E.4` → `L72.E.5` → `L72.E.6` → `L72.E.7` + `L72.F.1` + `L72.F.7` | `crates/flm-chat/src/{types,app}/mod.rs`, `crates/flm-chat/src/storage/{redb_store/mod.rs,store_actor.rs}`, `crates/flm-cli/src/cmd/{tasks_cmd,chat}/mod.rs`, `crates/flm-cli/src/cmd/replay.rs`, `crates/flm-ffi/src/api/app/mod.rs`, `app/lib/src/features/conversation/`, `crates/flm-fuzz/src/async_lifecycle_fuzz.rs` | Replaces $O(N)$ `META_INDEX_KEY` with $O(\log N)$ `TABLE_CONVERSATION_SUMMARIES` + `ArcSwap<ConversationListSnapshot>`, lights up Flutter/CLI chat overview badges & Stop buttons, and verifies invariants under `libafl`.                                               |
| **Wave 6: Cross-Platform `WorkspaceContext`, Mobile/Python Scheduled Jobs & `.flmstate` Bundles** | `L73.A.1–A.3` → `L73.B.1–B.2` → `L73.C.1–C.3` → `L73.D.1–D.3` → `L73.E.1–E.3` → `L73.F.1–F.3`             | `crates/flm-agent/src/{security/sandbox.rs,prompts/profile.rs,tools/python/mod.rs}`, `crates/flm-config/src/execution.rs`, `crates/flm-chat/src/storage/state_bundle/mod.rs`, `app/android/`                                                                                                                               | Completes relative `cwd` persistence, `HostDeviceBridge` inside `monty` Python, headless Android scheduled Python services with `background_service_ram_limit_mb`, and `n`-day `.flmstate` export/import.                                                                |

---

## 11. Re-audit 2026-09-21 (`TODO.md` Track L80.I): what of §5 runs in production, clock injection, `ChatApp::shutdown`

> Verified read-only at `HEAD 446ea4a3` + working tree, 2026-09-21 01:10–01:20. Every row cites the line it was read at; nothing below is inferred from a checkbox.

### 11.1 Verified state

| §5 / §9 mechanism                                               | Exists | Runs in production             | Evidence                                                                                                                                                                                                                                                                                                                                                                                            |
| --------------------------------------------------------------- | ------ | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MAX_UNSUPERVISED_PARK_MS` clamp (§5.3 L3)                      | yes    | deadline computed, never fired | `clamp_park_timeout_budget` (`crates/flm-agent/src/storage/task_lease.rs:205`) is called from `tools/schedule/wait_for.rs:306`; the producer `supervisor_check_in_tick` (`task_lease.rs:407`) delivers `SupervisorCheckInDue` (`inbox.rs:165`) but its only callers are `tests/test_supervisor_15m_checkin_and_lease.rs:147,169,195`; `TimerKind::SupervisorCheckIn` is named only in a doc comment |
| `TimerWheelDriver` (§9)                                         | yes    | never spawned                  | `TimerWheelDriver::spawn` (`tools/schedule/driver.rs:43`) has no caller outside its re-export and `tests/test_timer_driver.rs`; `ScheduleTool::execute` arms with `now_ms = 0` (`tools/schedule/tool/mod.rs:69`), so `fire_at_unix_ms = delay_secs × 1000` (epoch 1970) and the driver's `earliest_fire_ms <= now_wall_ms` branch (`driver.rs:62`) would fire every timer at once                   |
| one `AsyncExecutionContext` per app, owner = the turn's `RunId` | no     | —                              | two contexts with literal owners: `registry.rs:23,144` (`DEFAULT_SCHEDULE_OWNER_RUN_ID = "run_main"`, also `tools/schedule/tool/mod.rs:113`) and `crates/flm-ffi/src/api/app/mod.rs:433-437` (`DEFAULT_EXECUTION_CONTEXT_RUN_ID = "run_default"`, `delivery_guard.rs:25`)                                                                                                                           |
| `TerminalDeliveryGuard` for subagents (§5.2)                    | yes    | tool returns `Unavailable`     | `tools/spawn_subagent.rs:292`; `SubagentSupervisor.parent_inbox: BTreeMap<String, Vec<SubagentCompletedEvent>>` (`subagent.rs:205`) bypasses `deliver`                                                                                                                                                                                                                                              |
| `ChatApp::shutdown`                                             | no     | —                              | `git grep "fn shutdown("` → 0 hits in `crates/flm-chat`, `crates/flm-ffi`                                                                                                                                                                                                                                                                                                                           |

### 11.2 Time and ownership (closes the rows above; no new abstraction)

- `TimerWheelDriver` is the **only** caller of `TimerWheelService::tick` / `tick_reconciled` **and** of `supervisor_check_in_tick`. It is started once from `crates/flm-chat/src/app/app_mount.rs` as an `OwnedTask` under the app's ownership root (`L75.D.1`) and stopped by `shutdown` (§11.4).
- `ScheduleTool` and `ManageTasksTool` receive an `Arc<dyn Clock>` (wall clock in production, virtual in tests). There is no literal `now_ms` on the scheduling path: the argument becomes a `UnixTimestampMs` obtained from the clock, so the `0` at `tool.rs:69` cannot be written again.
- Exactly one `AsyncExecutionContext` per `ChatApp`; a tool learns the owning `RunId` from the context it already holds, never from a constant. `DEFAULT_SCHEDULE_OWNER_RUN_ID` and `DEFAULT_EXECUTION_CONTEXT_RUN_ID` are deleted, not renamed.
- **Decision (2026-09-21):** `schedule` and `spawn_subagent` stay registered while this lands — the model needs both; the remedy is the wiring above, not removal.

### 11.3 Check-in surface (delta to §5.3 L3)

- `MAX_UNSUPERVISED_PARK_MS` becomes the default of `[execution].max_unsupervised_park_secs` (validated on load, upper bound `900`; an out-of-range value is a config error, never a silent clamp).
- A `SupervisorCheckInDue` wakes the agent for **one bounded step** (`[execution].checkin_step_tokens`, default `512`); re-parking re-arms inside the `Park` transition, never in agent code.
- `AgentActivitySnapshot` carries `last_check_in_at_ms` per run; a run with `now − last_check_in_at_ms > 2 × MAX_UNSUPERVISED_PARK_MS` renders **stale** on every surface and is cancelled by the orphan sweep with a typed reason (`CheckInMissed`), through `TerminalDeliveryGuard` like every other cancel.

### 11.4 Shutdown

```rust
pub enum ShutdownMode { Graceful { deadline: DurationMs }, Immediate }
impl ChatApp { pub async fn shutdown(&self, mode: ShutdownMode) -> Result<ShutdownReport, ShutdownError>; }
```

- Cancels the ownership-tree root (every `OwnedTask`, subagent, terminal session and script child — whole process groups via `killpg` / Job Object), flushes the group commit, persists every `Parked` / `Running` record as `InterruptedByRestart`, then stops the `TimerWheelDriver`. `Graceful` waits up to `deadline` for in-flight tool calls to deliver their terminal envelope; `Immediate` does not.
- FFI `shutdown_app(mode)`: Flutter calls it from `AppLifecycleState.detached` through the existing `AppLifecycleListener` (`app/lib/main.dart:222`) and flushes app state from `paused` (`TODO.md` L80.H.5). CLI: `flm agent` / `flm chat` call it on `SIGINT` / `SIGTERM`.
- Acceptance (virtual clock, all RED at `446ea4a3`; none of the three test files exists yet): `test_parked_turn_checks_in.rs` (planned, `crates/flm-chat/tests/`; one `SupervisorCheckInDue` at `t0 + 900 s`, a persisted check-in, a second one at `t0 + 1800 s` after re-park), `test_shutdown_cancels_tree.rs` (planned, `crates/flm-chat/tests/`; every child PID gone, store consistent), `test_shutdown_flush.rs` (planned, `crates/flm-ffi/tests/`; a `Running` python task reopens as `InterruptedByRestart` in the activity snapshot).

---

## 12. Embedded Python (`monty`) Tool Bridging, Subagent Supervision, & Quarantine Integration (`L85.C.6`)

### 12.1 Full `#[llm_tool]` & Late-Bound Tool Visibility (`ToolRegistry::sync_python_bridge`)

- `ToolRegistry::sync_python_bridge` snapshots **both** `self.extra_tools` and every `#[llm_tool]` / `RustTool` registered in `self.inner: llm_tool::ToolRegistry` (wrapping each in `LlmToolAdapter`) into `PythonTool::bridge_state`.
- Late-bound registry mutators (`set_execution_context`, `set_device_bridge`, `register_observation_tool`, `set_workspace_context`, and `with_subagent_supervisor`) re-invoke `sync_python_bridge()` so `tools.schedule`, `tools.manage_tasks`, `tools.spawn_subagent`, `tools.read_observation`, and host device tools are always callable from Python scripts (`tools.<name>(...)` or top-level `<name>(...)`, plus `import os` / `from os import getcwd, chdir`).

### 12.2 Async `llm_tool` Execution & Intra-Python `wait_for` Isolation

- Every `RunProgress::FunctionCall` suspension inside `PythonTool::execute` enters `execute_bridged_python_tool_call` (`python_bridge.rs:344`), which `.await`s `target_tool.execute(&cleaned_args)` directly inside the Tokio future and resumes the `monty` VM frame with `json_to_monty(&result)`.
- When a Python script invokes `tools.manage_tasks(action="wait_for", handles=[...], timeout_ms=...)`, `execute_bridged_python_tool_call` polls until `status != "parked"` (or the wait budget expires) and **always** clears `IdleAwaitingInbox` on `owner_run_id` (`runtime.inbox().clear_idle_awaiting(owner_run_id)` in both `wait_for.rs:294` and `python_bridge.rs:469`) so an already-satisfied intra-Python wait never leaks `StepControl::Park` onto the outer `AgentLoop` turn.

### 12.3 Strongly-Typed `SpawnSubagentArgs` (`Permission`, `RamBudgetClass`, `SubagentModelTier`) & Inline `wait=True`

- `SpawnSubagentArgs` uses strongly-typed `schemars::JsonSchema` enums with zero inline string matching:
  - `requested_capabilities: Vec<Permission>` (defaulting via `DEFAULT_SUBAGENT_PERMISSIONS` to `Permission::Pure` narrowed against `allowed_permissions ∩ parent_policy`).
  - `ram_budget_class: Option<RamBudgetClass>` (`RamBudgetClass::Foreground` | `RamBudgetClass::BackgroundService`).
  - `model_tier: Option<SubagentModelTier>` (`Default`, `Compact`, `Reasoning`, `Remote`, `LocalHeavy`, `Custom(String)`).
  - `wait: Option<bool>`: when `wait=True`, `SpawnSubagentTool::execute` awaits child task settlement inside the tool call and returns `"status": "completed"` and `"output"` directly to the caller.

### 12.4 Parent `AsyncTaskId` Lifecycle (`finish_parent_script_or_defer`)

- At the start of `PythonTool::execute`, a parent `AsyncTaskId` (`AsyncTaskKind::PythonScript`) is registered via `runtime.register_running_task`.
- Any nested `tools.spawn_subagent(...)` call receives `parent_task_id = Some(parent_tid)` (`python.rs:768`), linking the child `AsyncTaskId` in `parent_to_children` and `child_to_parent`.
- When the Python VM finishes (`RunProgress::Complete`), `runtime.finish_parent_script_or_defer(&parent_tid, summary)` (`inbox_sources.rs:606`) inspects `parent_to_children`:
  - If **zero** child tasks remain in `DurableAsyncTaskState::Running` (e.g. no children were spawned, or all children were awaited via `wait=True` / `manage_tasks(action="wait_for")`), `parent_tid` transitions immediately to `DurableAsyncTaskState::Completed`.
  - If one or more detached child subagents are still `Running`, `parent_tid` stays `Running` with a deferred completion marker so `runtime.cancel_task(&parent_tid, ...)` continues to cascade cancellation to all running children, and `complete_task` automatically completes `parent_tid` as soon as the last running child finishes.

### 12.5 Output Sanitization & Quarantine via `md-tmpl` and `llm-tool`

- `crates/flm-agent/src/security/hardening/mod.rs` delegates delimiter neutralization and `<untrusted_tool_output>` quarantine wrapping to `llm_tool` (`llm_tool::quarantine_tool_output`, `llm_tool::neutralize_delimiters`, `llm_tool::is_quarantined_output`, `llm_tool::DELIMITER_RULES`) and `md-tmpl` (`{{ payload | sanitize_tokens | quarantine("untrusted_tool_output") }}` in `prompts/hooks/quarantine_output.tmpl.md`), avoiding duplicate delimiter tables or bespoke wrapper builders.

---

## 13. Non-Blocking Script Execution, Single-Line 30s Progress Alarms, Live Subprocess `stdin` Piping, & Real `WebView` DOM Bridge (`Track L117.A`)

### 13.1 Universal `ExecutionAffinity::Backgroundable` & Single-Line 30s Progress Alarms (`latest_single_line_preview`)

1. **Universal `ExecutionAffinity::Backgroundable` for Long-Running Tools**:
   - `ShellTool` (`crates/flm-agent/src/tools/shell/shell_tail.rs`), `PythonTool` (`crates/flm-agent/src/tools/python/runner.rs`), `HttpRequestTool` (`crates/flm-agent/src/tools/http/request/mod.rs`), and `WebFetchTool` (`crates/flm-agent/src/tools/http/wget.rs`) return `ExecutionAffinity::Backgroundable`.
   - Invocations completing within `async_upgrade_threshold_ms` (`2,500 ms`) return `ToolCallOutcome::Completed` inline with zero task-spawning overhead; invocations exceeding `2,500 ms` automatically promote via `AsyncToolRuntime::execute_or_promote` (`crates/flm-agent/src/inbox/inbox_tail.rs`) into `ToolCallOutcome::PendingAsync` so the agent turn never blocks.
2. **Zero-Gap $t = 0\text{ ms}$ `LogRingBuffer` Attachment (`with_active_task_log_ring`)**:
   - `AsyncToolRuntime::execute_or_promote` allocates the `64 KiB` `LogRingBuffer` at $t = 0\text{ ms}$ (before polling the tool future) and scopes the future under task-local `with_active_task_log_ring` (`crates/flm-agent/src/inbox/log_ring.rs`).
   - Both `ShellTool::record_pipe_line` (`crates/flm-agent/src/tools/shell/mod.rs`) and `flush_incremental_stdout` (`crates/flm-agent/src/tools/python_bridge/runtime.rs`) call `append_to_active_task_log_ring`, capturing every byte of `stdout`/`stderr` emitted both before and after background promotion.
3. **Single-Line 30-Second Progress Alarm Invariant (`ALARM_SINGLE_LINE_MAX_CHARS = 160`)**:
   - While a promoted task runs, `promote_to_background` ticks every `DEFAULT_PROGRESS_ALARM_INTERVAL` (`30 s`) and emits `AgentInboxMessage::AsyncToolMilestone`.
   - **Anti-Bloat Invariant**: Periodic alarms MUST NEVER inject `LogRingBuffer::latest_tail()` (`<= 64 KiB`) into the inbox. Instead, `LogRingBuffer::latest_single_line_preview(ALARM_SINGLE_LINE_MAX_CHARS)` extracts only the **single most recent non-empty line** (`<= 160` chars, `\r`/`\n` stripped) and formats a strictly single-line message (`!preview.contains('\n')`):
     ```text
     [30s alarm] task_0001 (shell) running (30s, 2840B) | last: <single latest line> | more: manage_tasks(action="logs", id="task_0001") or action="wait_for"/"cancel"
     ```
   - When the agent needs multi-line context, it explicitly pulls a bounded window via `manage_tasks(action="logs", id="task_0001", window={"tail_lines": 50})`.

### 13.2 Live Subprocess `stdin` Piping for `manage_tasks(action="send_input")` (`L117.A.1`)

- **Identified Defect**: `ShellTool` (`crates/flm-agent/src/tools/shell/mod.rs:547`) previously spawned child processes with `cmd.stdin(Stdio::null())`, while `AsyncToolRuntime::send_stdin` (`crates/flm-agent/src/inbox/inbox_sources.rs:306`) pushed strings into `RuntimeTaskHandles.stdin_buffers: BTreeMap<AsyncTaskId, Vec<String>>` that nothing ever read before task reap (`inbox_sources.rs:274`).
- **Required Architecture**:
  - `AsyncToolRuntime::execute_or_promote` creates a bounded `tokio::sync::mpsc::channel::<String>(64)` (`TaskStdinChannel`), stores the `mpsc::Sender<String>` in `RuntimeTaskHandles::stdin_senders` (draining any pre-buffered entries in `stdin_buffers`), and exposes the `mpsc::Receiver<String>` via task-local `with_active_task_stdin_rx`.
  - `ShellTool::spawn_and_collect` (`crates/flm-agent/src/tools/shell/mod.rs` and `crates/flm-agent/src/tools/shell/shell_tail.rs`) spawns the child with `cmd.stdin(Stdio::piped())`, takes `child.stdin.take()`, and adds a branch in its `tokio::select!` loop that receives chunks from the task-local stdin receiver and writes + flushes them via `tokio::io::AsyncWriteExt::{write_all, flush}` into the running child process's standard input.

### 13.3 Real `WebView` & Live HTML/DOM Inspection Bridge (`WebViewDriver`, `L117.A.2`)

- **Identified Defect**: `WebViewInspectTool` (`crates/flm-agent/src/tools/webview/mod.rs`) previously operated only on an in-memory `HashMap<String, WebViewSession>` of `SimulatedDomElement` structs where `WebViewAction::Evaluate` returned a static `{"status": "evaluated", "result": "ok"}` without evaluating JavaScript or querying a live document.
- **Required Architecture**:
  - Introduce a `pub trait WebViewDriver: Send + Sync` in `crates/flm-agent/src/tools/webview/mod.rs` supporting `navigate_or_load_html`, `query_dom`, `click`, `type_text`, `evaluate_js`, and `capture_screenshot`.
  - Provide a real DOM + JS expression driver backed by `HostDeviceBridge` (when attached to Flutter/platform `WebView` via `crates/flm-ffi/src/lib.rs`) and a built-in workspace HTML/DOM inspector that parses real `.html` files or fetched URLs in the workspace, evaluates DOM selector queries (`#id`, `.class`, tag, `[attr=val]`), mutates live element state (`click`, `type_text`, `value`, `textContent`), and captures console output and runtime exceptions.
