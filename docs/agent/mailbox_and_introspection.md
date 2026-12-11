# Inter-Agent Message Queues (`AgentMailboxHub`), Role-Based Agent Handles, Cross-Trajectory Introspection, Stateful Python Sessions, & Universal `#[llm_tool]` Output Budget Cap (`ToolOutputBudgetGuard`)

**Canonical Implementation**: [`crates/flm-agent/src/inbox/mailbox/mod.rs`](../../crates/flm-agent/src/inbox/mailbox/mod.rs), [`crates/flm-agent/src/inbox/mailbox/mailbox_tail.rs`](../../crates/flm-agent/src/inbox/mailbox/mailbox_tail.rs), [`crates/flm-agent/src/tools/introspection.rs`](../../crates/flm-agent/src/tools/introspection.rs)

---

## 1. Architectural Overview

Multi-agent collaboration in ferrisLM (`flm-agent` + `flm-chat`) is built around five integrated primitives in the Rust core:

1. **Inter-Agent Message Queues (`AgentMailboxHub`) & First-Class Messaging Tools (`send_message`, `list_agents`, `report_to_parent`)**:
   - **Specialized Subagent $\to$ Parent Queue (`AgentMessageTarget::SubagentToParent`)**: High-priority channel for child runs (`subagent_run_id`) to stream progress updates and final completion reports (`is_final_report: true`) via `report_to_parent` directly to their spawning parent run (`parent_run_id`).
   - **Parent $\to$ Subagent & Peer Agent $\to$ Agent Queues (`AgentMessageTarget::ByRunId`, `AgentMessageTarget::ByTrajectoryId`)**: Allows a parent agent to steer or message an active child subagent mid-run, and independent agent conversations (`from_trajectory_id` $\to$ `to_trajectory_id` or `from_run_id` $\to$ `to_run_id`) to coordinate, share findings, or hand off work via the `send_message` tool (`#[llm_tool]`) and `manage_tasks(action="send_input")`.
2. **Human- & LLM-Readable Agent Handles (`AgentHandleRegistry`, `@<role>` / `<role>`)**:
   - Every spawned subagent (`crates/flm-agent/src/tools/spawn_subagent.rs`) receives both a canonical `SubagentRunId` (`sub_<seq>`) and a deterministic, unique-per-parent slugified role handle (e.g., `auditor`, `auditor-2`, `code-researcher`) derived from `SpawnSubagentArgs::role` (or its task title when omitted).
   - Every tool that accepts a subagent or peer target—`send_message`, `manage_tasks` (`status`, `logs`, `send_input`, `wait_for`, `cancel`), `runtime_status`, and `list_agents`—accepts either the canonical `sub_<seq>` / `conv_<id>` identifier or the human-readable role handle (`"auditor"` or `"@auditor"`), resolving it deterministically through the parent's `SubagentSupervisor` and `AgentMailboxHub`.
3. **Cross-Trajectory, Runtime & Multi-Model Introspection (`list_trajectories`, `grep_trajectories`, `read_trajectory_slice`, `trajectory_search`, `runtime_status`, `consult_advisor`, `inspect_sibling_branch`)**:
   - Enables an authorized agent to list live and historical trajectories (`list_trajectories`), see which models each trajectory and turn executed on (`active_model_id` and `models_used`), grep across turns (`grep_trajectories`, `trajectory_search`), read byte-bounded turn slices (`read_trajectory_slice`), inspect live hardware/VRAM/subagent telemetry (`runtime_status`), consult a second model or tier on a hard sub-problem (`consult_advisor` in `crates/flm-agent/src/tools/advisor.rs`), and inspect sibling ensemble branches (`inspect_sibling_branch`).
4. **Stateful Monty Python Execution (`PythonSessionStore`)**:
   - In addition to stateless one-shot scripts, `PythonTool` (`crates/flm-agent/src/tools/python/mod.rs` and `crates/flm-agent/src/tools/python/runner.rs`) supports an optional `session` identifier (defaulting to persistent per-conversation state when `retain_globals = true` or `session = "default"`) that snapshots and restores serializable Monty global bindings across consecutive `python` tool calls and shares state with the interactive `MontyRepl` (`crates/flm-agent/src/terminal/monty_repl/mod.rs`).
5. **Universal `#[llm_tool]` Output Budget Cap (`ToolOutputBudgetGuard`)**:
   - Every `#[llm_tool]` output—including shell commands, file reads, HTTP fetches, inter-agent messages, and trajectory introspection calls—passes through `ToolOutputBudgetGuard::enforce(raw_output)` before entering the LLM context window.
   - Outputs exceeding the budget (`DEFAULT_TOOL_OUTPUT_CAP_BYTES = 12 KiB`, scaled down automatically for smaller context windows via `ToolOutputBudgetGuard::for_context_window(configured_max_bytes, context_window_tokens)`) are truncated at a valid UTF-8 character boundary and appended with a deterministic warning:

     ```text
     <{skipped_bytes} bytes have been skipped from output (limit: {max_output_bytes} bytes; use narrower filters or byte-range parameters to inspect the remainder)>
     ```

---

## 2. Inter-Agent Message Queue Routing (`AgentMailboxHub`) & Role Handles

### 2.1 Addressing Targets & Handle Resolution

```rust
pub enum AgentMessageTarget {
    /// Specialized child-to-parent reporting channel.
    SubagentToParent {
        subagent_run_id: String,
        parent_run_id: String,
        is_final_report: bool,
    },
    /// Peer-to-peer message addressed to another conversation trajectory by ID.
    ByTrajectoryId {
        from_trajectory_id: String,
        to_trajectory_id: String,
    },
    /// Direct run-to-run coordination message (parent-to-child or sibling-to-sibling).
    ByRunId {
        from_run_id: String,
        to_run_id: String,
    },
}
```

- **Role-Handle Assignment & Resolution (`SubagentSupervisor` + `AgentMailboxHub`)**:
  - When `spawn_subagent` (`crates/flm-agent/src/tools/spawn_subagent.rs`) launches a child run, it normalizes `role` into a lowercase ASCII slug (`[a-z0-9-]+`, e.g., `"Engine & Performance Auditor"` $\to$ `"engine-performance-auditor"`). If a sibling under the same parent already holds that slug, a monotonic suffix (`-2`, `-3`, ...) is appended.
  - The assigned `handle` (`@engine-performance-auditor`) is returned in the `spawn_subagent` JSON payload alongside `subagent_id` (`sub_<seq>`) and `task_id` (`task_<seq>`), injected into the child's `<subagent_identity>` prompt, and displayed in `manage_tasks(action="list")`, `runtime_status`, `list_agents`, and the Flutter `BackgroundActivityPanel` (`app/lib/src/features/activity/background_activity_panel.dart`).
  - Handle resolution (`resolve_agent_target(raw_target)`) strips an optional leading `@` and checks: (1) exact `"parent"` or `"@parent"` strictly against the caller's own spawning parent (`agent_directory[sender].parent_id`, `trajectories[sender].parent_trajectory_id`, or `SubagentSupervisor::parent_run_id_for_run(sender)`, failing closed with `ToolError::NotFound` if the caller has no spawning parent), (2) exact `sub_<seq>` or `run_id`, (3) active role-handle slug in the caller's supervision tree (preferring `Running` over completed runs), and (4) registered peer `trajectory_id` / `conv_<id>` or deterministic disambiguated `@<slug>` / `@<slug>-2` peer conversation title handle in `AgentMailboxHub` (`@parent` is reserved so a peer chat titled `"Parent"` disambiguates to `@parent-2`). Ambiguous or unknown handles fail with `ToolError::NotFound`.
- **Authentic Sender Model Attribution**:
  - `AgentMailboxHub::send` and `send_message_with_model` (`crates/flm-agent/src/inbox/mailbox/mod.rs`) never hardcode a placeholder model string (`"edge0-8b"`). The caller's active model identifier is read from `AsyncExecutionContext::active_model_id` (falling back to `"unknown"` only when invoked outside a model turn) and recorded in `AgentQueuedMessage::sender_model_id`.
- **Target Model Override Governance**:
  - `send_message_with_model` allows an agent to request a cheaper or specialized model (`target_model_override: Option<String>`) for the recipient turn, strictly gated against `AgentMailboxHub::allowed_models()`. Any model not in the user's allowlist is rejected with `MailboxError::ModelNotAllowedBySettings`.
- **Canonical `SteerMode` Propagation**:
  - Inter-agent messages and user steers share a single canonical `SteerMode` enum (`Interrupt`, `AfterCurrentTool`, `NextTurn`, `Note`) across `flm-chat` and `flm-agent`, so `PeerAgentMessage` preserves whether the message should preempt after the active tool call or queue for the next turn boundary.

### 2.2 First-Class Inter-Agent Tools (`send_message` & `list_agents`)

Both tools live in `ToolGroup::SubagentsAndTasks` (`crates/flm-agent/src/catalog.rs`, `crates/flm-agent/src/registry_builtins/mod.rs`, `crates/flm-config/src/mcp/mod.rs`) and are callable by both the LLM and Monty Python (`tools.send_message(...)`, `tools.list_agents(...)`):

| Tool               | Required / Optional Arguments                                                                                                                                                                                          | Semantics & Output                                                                                                                                                                                                                                                                                                                                                  |
| :----------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `send_message`     | `to: String` (`@<handle>`, `sub_<seq>`, `run_<id>`, or `conv_<id>`), `content: String`, optional `mode: SteerMode` (`after_current_tool` default, `interrupt`, `next_turn`), optional `model_override: Option<String>` | Resolves `to` via `AgentMailboxHub`, enforces `ToolOutputBudgetGuard` on `content`, enqueues the `AgentQueuedMessage`, delivers `AgentInboxMessage::PeerAgentMessage` into the recipient's `AgentInbox`, and triggers the recipient's reactive wakeup watcher. Returns `{ message_id, resolved_target_id, resolved_handle, mode, delivered: true, was_truncated }`. |
| `list_agents`      | Optional `status_filter: Option<SubagentLifecycleStatus>`, optional `include_completed: bool` (`false` default)                                                                                                        | Returns all active (and optionally completed) subagents and peer agent trajectories known to `SubagentSupervisor` and `AgentMailboxHub`, with `{ handle, subagent_id, run_id, trajectory_id, role, worker_model, status, steps_completed, max_steps, elapsed_ms, pending_inbox_count }`.                                                                            |
| `report_to_parent` | `summary: String`, `status: SubagentReportStatus`, optional `findings: Vec<String>`, optional `artifacts: Vec<String>`                                                                                                 | Child-only tool (`crates/flm-agent/src/subagents/subagent/subagent_report_tool.rs`) that enqueues `AgentMessageTarget::SubagentToParent` and delivers `AgentInboxMessage::SubagentReport` into the parent's `AgentInbox`.                                                                                                                                           |

---

## 3. Unified `manage_tasks(action="send_input")` & Reactive Idle-Agent Wakeup

### 3.1 Closing the `send_input` Subagent Black Hole

In `crates/flm-agent/src/tools/schedule/tool/mod.rs` (`ManageTasksRequest::SendInput`) and `crates/flm-agent/src/inbox/inbox_sources.rs`:

1. **`AsyncHandle::Subagent(sub_id)` (or role handle resolving to a subagent)**:
   - Instead of pushing into `stdin_buffers` (which is only read by child OS processes), `manage_tasks(action="send_input", id="sub_...", input="...")` routes directly through `AgentMailboxHub::send` into the target subagent's `AgentInbox` as a `PeerAgentMessage` (`delivery_mode` mapped to `SteerMode`), waking the subagent if parked and injecting the steering message before its next LLM step.
2. **`AsyncHandle::Task(task_id)` (background shell / process task)**:
   - Writes `input` to the live child `ChildStdin` pipe via `deliver_stdin_to_child(task_id, input)`. If the background task has no open `stdin` pipe (e.g., an HTTP fetch or a completed command), `manage_tasks` returns `Err(ToolError::ExecutionFailed)` (or `sent: false` with a diagnostic reason) rather than silently buffering into an unread map and reporting `sent: true`.

### 3.2 Reactive Idle-Conversation Wakeup (`await_next_wakeup`)

In `crates/flm-agent/src/inbox/mod.rs` and `crates/flm-chat/src/app/app_queue.rs`:

- When a conversation has no active turn in flight (`ConversationLiveStatus::Idle` or parked on background work) and an asynchronous event arrives in its `AgentInbox`—a `TimerFired` from `TimerWheelDriver`, a `SubagentReport` from a background subagent, a `PeerAgentMessage` from another trajectory via `send_message`, or a mobile/OS `IntentResult`—the background wakeup watcher (`spawn_reactive_inbox_wakeup_watcher` in `crates/flm-chat/src/app/app_queue.rs`) awaits `AgentInbox::await_next_wakeup` (instead of stopping after a fixed `150 x 20 ms` post-turn poll window) and automatically drains the inbox queue (`drain_parent_queue` / `drain_trajectory_queue` / `drain_run_queue`) into a new autonomous continuation turn.

---

## 4. Cross-Trajectory, Runtime & Multi-Model Introspection Tools

Agents can inspect peer or historical trajectories, live runtime state, and alternate models via seven strongly-typed `#[llm_tool]` endpoints registered in `crates/flm-agent/src/registry_builtins/mod.rs`:

| Tool                     | Canonical Implementation                                                         | Signature & Semantics                                                                                                                                                                                                                                                |
| :----------------------- | :------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `list_trajectories`      | `crates/flm-agent/src/inbox/mailbox/mod.rs` (`ListTrajectoriesTool`)             | `(model_filter: Option<String>)` $\to$ Lists all registered `trajectory_id`s, their `title`, `parent_trajectory_id`, `active_model_id`, full `models_used: Vec<String>`, and `turn_count`.                                                                           |
| `grep_trajectories`      | `crates/flm-agent/src/inbox/mailbox/mod.rs` (`GrepTrajectoriesTool`)             | `(pattern: String, trajectory_id: Option<String>, model_filter: Option<String>)` $\to$ Case-insensitive search across turns, returning `[traj=<id> \| turn=<idx> \| role=<role> \| model=<model_id> \| tools=<tools>] <matching_line>`.                              |
| `read_trajectory_slice`  | `crates/flm-agent/src/inbox/mailbox/mailbox_tail.rs` (`ReadTrajectorySliceTool`) | `(trajectory_id: String, start_byte_offset: usize)` $\to$ Reads a UTF-8-safe byte slice of a trajectory with per-turn `[turn N \| role \| model=<model_id>]` headers and `ToolOutputBudgetGuard` truncation metadata (`was_truncated`, `skipped_bytes`).             |
| `trajectory_search`      | `crates/flm-agent/src/tools/introspection.rs` (`TrajectorySearchTool`)           | `(query: String, scope: TrajectorySearchScope, role_filter: Option<TurnSpeakerRole>, limit: SearchResultLimit)` $\to$ Searches current, compacted (`scope = "compacted"`), or cross-conversation Redb trajectories with automatic `FLM_MASTER_KEY` secret redaction. |
| `runtime_status`         | `crates/flm-agent/src/tools/introspection.rs` (`RuntimeStatusTool`)              | `()` $\to$ Returns strongly-typed `RuntimeStatusSnapshot`: active `InferenceBackendKind`, loaded model ID, VRAM/RAM budget, KV cache occupancy, active subagent tree (`role`, `handle`, `status`, `SubagentModelTier`), and pending async task counts.               |
| `consult_advisor`        | `crates/flm-agent/src/tools/advisor.rs` (`ConsultAdvisorTool`)                   | `(question: String, context: Option<String>, model_tier: Option<SubagentModelTier>)` $\to$ Dispatches a bounded single-turn inference request (`backend.generate`) to the configured reasoning/advisor model and returns the advisor's analysis + model attribution. |
| `inspect_sibling_branch` | `crates/flm-agent/src/tools/ensemble.rs` (`InspectSiblingBranchTool`)            | `(branch_id: String, mode: SiblingInspectMode, path: Option<String>)` $\to$ Reads a sibling ensemble branch's summary, `VcsAttribution` diff, or virtual commit tree file without dumping raw multi-turn tool logs into context.                                     |

---

## 5. Stateful Monty Python Execution (`PythonSessionStore`)

By default, each `PythonTool` invocation (`crates/flm-agent/src/tools/python/runner.rs`) constructs a fresh `MontyRun` VM. To support multi-step data exploration, incremental script building, and inspection of intermediate tables without re-running expensive file/tool passes:

1. **Per-Session Global Binding Snapshot (`PythonSessionStore`)**:
   - `PythonToolArgs` accepts an optional `session: Option<String>` parameter (defaulting to `"default"` within a conversation unless `reset_session: true` is passed).
   - Upon completion of a `PythonTool` execution, all JSON/Monty-serializable top-level global bindings (`int`, `float`, `bool`, `str`, `list`, `dict`, `set`, `tuple`, excluding transient `MontyFileHandle` descriptors) are snapshotted into `PythonSessionStore` keyed by `(ConversationId, session_id)`, bounded by `MAX_PYTHON_SESSION_STATE_BYTES = 4 MiB` with LRU eviction.
   - On the next `python` call targeting the same `(ConversationId, session_id)`, those globals are pre-populated into the VM before user code runs, and `reset_session: true` clears the namespace cleanly.
2. **Unified Bridge Surface**:
   - Inside `PythonTool`, scripts have synchronous-syntax access to `tools.<name>(**kwargs)` (governed by `ToolExecutionScope::Python`), `llm.complete(...)` / `llm.embed(...)` / `llm.tokenize(...)`, `agent.spawn(...)` / `agent.send_message(...)` / `agent.list_agents()` / `agent.report_to_parent(...)` (and `agents.*` aliases), and `mobile.*` (`start_activity`, `send_broadcast`, `poll_events`, `ios_shortcut`, `ios_live_activity`).

---

## 6. Verification & Acceptance Criteria (`Track L158.A`)

| Test Target                                     | Level | What It Proves                                                                                                                                                                                                                                                                                                                                                                                        |
| :---------------------------------------------- | :---- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l158_send_message_and_role_handles`       | V2    | Spawning two subagents with roles `"Code Auditor"` and `"Code Auditor"` yields handles `@code-auditor` and `@code-auditor-2`; `send_message(to="@code-auditor", ...)` and `manage_tasks(action="send_input", id="@code-auditor-2", ...)` deliver `PeerAgentMessage` with the real caller `sender_model_id` into each child's `AgentInbox`, and `list_agents` reports both handles and pending counts. |
| `test_l158_send_input_task_vs_subagent_honesty` | V2    | `manage_tasks(action="send_input")` on a `sub_` handle wakes the parked subagent and injects the steering prompt into its next turn; calling `send_input` on a `task_` handle without an open `stdin` pipe returns an explicit error instead of buffering into an unread map.                                                                                                                         |
| `test_l158_idle_agent_reactive_wakeup`          | V3    | A timer firing (`TimerWheelDriver`) or peer message arriving `> 5 s` after a turn finishes wakes the idle `ChatApp` conversation via `await_next_wakeup` and records the continuation turn without manual polling.                                                                                                                                                                                    |
| `test_l158_python_session_persistence`          | V2    | Calling `python` with `x = [1, 2, 3]; total = sum(x)` followed by a second `python` call reading `total * 2` in the same session returns `6`, `reset_session=true` clears `total`, and separate `session` keys remain isolated.                                                                                                                                                                       |
