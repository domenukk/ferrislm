#![forbid(unsafe_code)]
//! Unified Async Event Bus & Runtime Task Log/Cancellation Methods (`TODO L72.B.7`, `L72.F.2`, `L72.B.5`).
//!
//! Connects all six async event sources into [`AgentInbox`]:
//! 1. `SubagentSupervisor` (`AgentInboxMessage::SubagentReported`)
//! 2. `AgentMailboxHub` (`AgentInboxMessage::PeerAgentMessage`)
//! 3. `AskQuestionTool` / `UserQuestionBroker` (`AgentInboxMessage::UserQuestionResolved`)
//! 4. `HostDeviceBridge::launch_external_intent` (`AgentInboxMessage::IntentResultReceived`)
//! 5. `EventSubscriptionSpec` (`AgentInboxMessage::EventSubscriptionTriggered`)
//! 6. `PythonTool` incremental `stdout` streaming (`AgentInboxMessage::AsyncToolMilestone`)

use std::sync::{Arc, atomic::Ordering};

#[cfg(not(target_arch = "wasm32"))]
use crate::inbox::{AsyncToolLaunchSpec, ToolCallOutcome};
use crate::{
    CancellationToken,
    durable::{
        AsyncHandle, AsyncTaskId, DurableAsyncTaskRecord, DurableAsyncTaskState, DurableMsgId,
        IntentId, QuestionId, SubscriptionId,
    },
    inbox::{AgentInbox, AgentInboxMessage, AsyncToolRuntime, RuntimeTaskHandles},
    log_ring::LogRingBuffer,
    tools::schedule::{
        HandleError, NonEmptyVec, UnixTimestampMs, WakePolicy,
        manage::{MAX_UNSUPERVISED_PARK_MS, OutputWindowCompleteness},
        summary::LogWindow,
        wheel::lock_unpoisoned,
    },
};

impl AgentInbox {
    /// Delivers a terminal [`AgentInboxMessage::UserQuestionResolved`] for `question_id` (`qst_*`),
    /// removing `AsyncHandle::Question(question_id)` from `idle.pending_handles` and waking the parked run (`L72.B.7`).
    #[must_use]
    pub fn deliver_question_resolved(
        &self,
        recipient_run_id: &str,
        question_id: QuestionId,
        selected_options: Vec<String>,
        write_in_text: Option<String>,
        skipped: bool,
        now_ms: u64,
    ) -> DurableMsgId {
        self.deliver_terminal_handle(
            recipient_run_id,
            AsyncHandle::Question(question_id),
            AgentInboxMessage::UserQuestionResolved {
                question_id,
                selected_options,
                write_in_text,
                skipped,
            },
            now_ms,
        )
    }

    /// Delivers a terminal [`AgentInboxMessage::IntentResultReceived`] for `intent_id` (`int_*`),
    /// removing `AsyncHandle::Intent(intent_id)` from `idle.pending_handles` and waking the parked run (`L72.B.7`).
    pub fn deliver_intent_result(
        &self,
        recipient_run_id: &str,
        intent_id: IntentId,
        resolved_handler: impl Into<String>,
        result_payload: impl Into<String>,
        cancelled: bool,
        now_ms: u64,
    ) -> DurableMsgId {
        self.deliver_terminal_handle(
            recipient_run_id,
            AsyncHandle::Intent(intent_id),
            AgentInboxMessage::IntentResultReceived {
                intent_id,
                resolved_handler: resolved_handler.into(),
                result_payload: result_payload.into(),
                cancelled,
            },
            now_ms,
        )
    }

    /// Delivers an [`AgentInboxMessage::EventSubscriptionTriggered`] event for `subscription_id` (`evt_*`),
    /// waking any run awaiting `AsyncHandle::Subscription(subscription_id)` (`L72.B.7`).
    pub fn deliver_event_subscription_trigger(
        &self,
        recipient_run_id: &str,
        subscription_id: SubscriptionId,
        topic: impl Into<String>,
        payload: impl Into<String>,
        triggered_at_ms: u64,
    ) -> DurableMsgId {
        self.deliver_terminal_handle(
            recipient_run_id,
            AsyncHandle::Subscription(subscription_id),
            AgentInboxMessage::EventSubscriptionTriggered {
                subscription_id,
                topic: topic.into(),
                triggered_at_ms,
                payload: payload.into(),
            },
            triggered_at_ms,
        )
    }

    /// Delivers an [`AgentInboxMessage::AsyncToolMilestone`] watermark event for `task_id` (`task_*`) (`L72.B.7`).
    pub fn deliver_async_tool_milestone(
        &self,
        recipient_run_id: &str,
        task_id: AsyncTaskId,
        tool_name: impl Into<String>,
        bytes_emitted: u64,
        preview: impl Into<String>,
        now_ms: u64,
    ) -> DurableMsgId {
        self.deliver(
            recipient_run_id,
            AgentInboxMessage::AsyncToolMilestone {
                task_id,
                tool_name: tool_name.into(),
                bytes_emitted,
                preview: preview.into(),
            },
            now_ms,
        )
    }

    /// Registers a pending [`AsyncHandle`] for `owner_run_id` (`L72.B.1`, `L72.B.7`).
    ///
    /// If the session is currently idle-awaiting, appends `handle` to its pending handles.
    /// If not yet idle-awaiting, initializes an [`crate::inbox::IdleAwaitingInbox`] awaiting this handle.
    pub fn register_pending_handle(&self, owner_run_id: &str, handle: AsyncHandle) {
        let mut guard = match self.idle_sessions.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(idle) = guard.get_mut(owner_run_id) {
            idle.pending_handles.push(handle);
        } else {
            let now_ms = UnixTimestampMs::now().as_u64();
            guard.insert(
                owner_run_id.to_owned(),
                crate::inbox::IdleAwaitingInbox {
                    run_id: owner_run_id.to_owned(),
                    pending_task_ids: Vec::new(),
                    armed_timer_ids: Vec::new(),
                    pending_handles: NonEmptyVec::singleton(handle),
                    wake_policy: WakePolicy::Any,
                    next_check_in_at_ms: now_ms.saturating_add(MAX_UNSUPERVISED_PARK_MS),
                    radix_kv_snapshot_id: None,
                    entered_idle_at_ms: now_ms,
                },
            );
        }
    }
}

impl AsyncToolRuntime {
    /// Gets the current status record of `task_id` or `subagent_run_id` with its latest 64 KiB tail.
    #[must_use]
    pub fn task_status(&self, task_id: &str) -> Option<DurableAsyncTaskRecord> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let key = Self::resolve_task_key(&guard, task_id)?;
        let mut rec = guard.task_records.get(&key)?.clone();
        if let Some(ring) = guard.log_buffers.get(&key) {
            rec.live_output_tail = ring.latest_tail();
        }
        drop(guard);
        Some(rec)
    }

    /// Resolves `@<role>`, `<role>`, `sub_<hex>`, `agent_<id>`, `run_<id>`, `conv_<id>`, or `<uuid>`
    /// against tracked `AsyncTaskKind::Subagent` records (`L158.A.2`).
    #[must_use]
    pub fn resolve_subagent_handle_by_role(
        &self,
        raw: &str,
        owner_run_id: Option<&str>,
    ) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let target_slug = crate::subagent::slugify_role_handle(trimmed);
        let target_core = crate::mailbox::normalize_agent_core_id(trimmed);
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut counts_by_parent: std::collections::BTreeMap<(String, String), usize> =
            std::collections::BTreeMap::new();
        let mut fallback_match: Option<String> = None;
        for rec in guard.task_records.values() {
            if let crate::durable::AsyncTaskKind::Subagent {
                subagent_run_id,
                ref role,
                ..
            } = rec.kind
            {
                let sid_str = subagent_run_id.as_str();
                if sid_str == trimmed
                    || (!trimmed.starts_with('@')
                        && !target_core.is_empty()
                        && crate::mailbox::normalize_agent_core_id(sid_str) == target_core)
                {
                    return Some(sid_str.to_owned());
                }
                let base_slug = crate::subagent::slugify_role_handle(role);
                let seq_ref = counts_by_parent
                    .entry((rec.owner_run_id.clone(), base_slug.clone()))
                    .or_insert(0);
                *seq_ref = seq_ref.saturating_add(1);
                let seq = *seq_ref;
                let assigned_slug = if seq <= 1 {
                    base_slug
                } else {
                    format!("{base_slug}-{seq}")
                };
                if assigned_slug == target_slug {
                    if owner_run_id.is_some_and(|owner| owner == rec.owner_run_id) {
                        return Some(sid_str.to_owned());
                    }
                    if fallback_match.is_none() {
                        fallback_match = Some(sid_str.to_owned());
                    }
                }
            }
        }
        drop(guard);
        fallback_match
    }

    /// Returns the shared single-owner 64 KiB [`LogRingBuffer`] for `task_id` or `subagent_run_id` (`L72.F.2`).
    ///
    /// # Errors
    /// Returns [`HandleError::UnknownTaskId`] if `task_id` does not match any active task.
    pub fn task_log_ring(&self, task_id: &str) -> Result<Arc<LogRingBuffer>, HandleError> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let key =
            Self::resolve_task_key(&guard, task_id).ok_or_else(|| HandleError::UnknownTaskId {
                task_id: task_id.to_owned(),
            })?;
        guard
            .log_buffers
            .get(&key)
            .cloned()
            .ok_or_else(|| HandleError::UnknownTaskId {
                task_id: task_id.to_owned(),
            })
    }

    /// Slices a task's output store or [`LogRingBuffer`] using UTF-8 windowing (`L72.F.2`, `L72.B.8`).
    ///
    /// # Errors
    /// Returns [`HandleError::UnknownTaskId`] if `task_id` does not match any active task.
    pub fn slice_task_logs(
        &self,
        task_id: &str,
        window: LogWindow,
    ) -> Result<(String, u64, OutputWindowCompleteness), HandleError> {
        let completed_output = {
            let guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let key = Self::resolve_task_key(&guard, task_id).ok_or_else(|| {
                HandleError::UnknownTaskId {
                    task_id: task_id.to_owned(),
                }
            })?;
            guard
                .task_records
                .get(&key)
                .and_then(|rec| match &rec.state {
                    DurableAsyncTaskState::Completed { output_text, .. }
                        if !output_text.is_empty() =>
                    {
                        Some(output_text.clone())
                    }
                    _ => None,
                })
        };
        let ring = self.task_log_ring(task_id)?;
        if let Some(full_out) = completed_output
            && full_out.len() as u64 >= ring.total_bytes_written()
        {
            let total = full_out.len() as u64;
            let (slice_str, completeness) = window.slice_output(&full_out);
            return Ok((slice_str, total, completeness));
        }
        let (slice_str, _total_usize, completeness) = ring.slice_window(window);
        Ok((slice_str, ring.total_bytes_written(), completeness))
    }

    /// Appends incremental `stdout`/`stderr` or subagent transcript output into the task's single
    /// preallocated 64 KiB [`LogRingBuffer`] with zero heap allocations (`L72.F.2`).
    ///
    /// # Errors
    /// Returns [`HandleError::UnknownTaskId`] if `task_id` does not correspond to a known task (`AGENTS.md` §3).
    pub fn append_task_log(&self, task_id: &str, chunk: &str) -> Result<u64, HandleError> {
        let ring = self.task_log_ring(task_id)?;
        Ok(ring.append(chunk))
    }

    /// Reaps all persisted terminal (`Completed`, `Cancelled`, `InterruptedByRestart`) tasks and frees
    /// their 64 KiB [`LogRingBuffer`] allocations, returning the count of reaped records (`L72.F.2`).
    #[must_use]
    pub fn reap_persisted_terminal_tasks(&self) -> usize {
        let reaped_runtime = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let terminal_keys: Vec<AsyncTaskId> = guard
                .task_records
                .iter()
                .filter_map(|(id, rec)| {
                    if matches!(rec.state, DurableAsyncTaskState::Running) {
                        None
                    } else {
                        Some(*id)
                    }
                })
                .collect();
            let count = terminal_keys.len();
            for key in terminal_keys {
                guard.task_records.remove(&key);
                guard.log_buffers.remove(&key);
                guard.cancel_tokens.remove(&key);
                guard.stdin_buffers.remove(&key);
                guard.committed_flags.remove(&key);
            }
            count
        };
        let reaped_orch = lock_unpoisoned(self.inbox.orchestrator()).reap_terminal_async_tasks();
        tracing::debug!(
            reaped_runtime,
            reaped_orch,
            "reaped terminal async task records"
        );
        reaped_runtime
    }

    /// Returns the number of active 64 KiB [`LogRingBuffer`] instances currently held in memory.
    #[must_use]
    pub fn active_log_ring_count(&self) -> usize {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.log_buffers.len()
    }

    /// Sends standard input text to a running task or steers a running subagent (`manage_tasks(action="send_input")`).
    pub fn send_input(&self, task_id: &str, input: impl Into<String>) -> bool {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(key) = Self::resolve_task_key(&guard, task_id) {
            guard
                .stdin_buffers
                .entry(key)
                .or_default()
                .push(input.into());
            true
        } else {
            false
        }
    }

    /// Registers a [`crate::process_group::ProcessGroupHandle`] for `task_id` (`L72.C.4`).
    pub fn register_process_group(
        &self,
        task_id: AsyncTaskId,
        group: crate::process_group::ProcessGroupHandle,
    ) {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.process_groups.insert(task_id, group);
    }

    /// Returns the registered [`crate::process_group::ProcessGroupHandle`] for `task_id`, if any (`L72.C.4`).
    #[must_use]
    pub fn process_group_handle(
        &self,
        task_id: &str,
    ) -> Option<crate::process_group::ProcessGroupHandle> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let key = Self::resolve_task_key(&guard, task_id)?;
        guard.process_groups.get(&key).cloned()
    }

    /// Spawns a background shell command in its own OS process group (`process_group(0)` on Unix)
    /// and binds its [`crate::process_group::ProcessGroupHandle`] to the returned [`AsyncTaskId`] (`L72.C.4`).
    ///
    /// # Errors
    /// Returns [`crate::tool::ToolError::ExecutionFailed`] if spawning the OS subprocess fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_background_shell_command(
        &self,
        owner_run_id: impl Into<String>,
        command: &str,
        cwd: Option<&std::path::Path>,
        started_at_ms: u64,
    ) -> Result<(AsyncTaskId, u32), crate::tool::ToolError> {
        #[derive(serde::Serialize)]
        struct BackgroundShellCommandArgs<'a> {
            command: &'a str,
        }

        #[cfg(target_os = "windows")]
        let mut cmd = {
            let mut c = tokio::process::Command::new("cmd.exe");
            c.args(["/C", command]);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut cmd = {
            let mut c = tokio::process::Command::new("sh");
            c.args(["-c", command]);
            c
        };

        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.stdin(std::process::Stdio::null());
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        let child = cmd
            .spawn()
            .map_err(|err| crate::tool::ToolError::ExecutionFailed {
                name: crate::types::ToolName::new("shell"),
                message: format!("failed to spawn background shell process: {err}"),
            })?;
        let Some(child_pid) = child.id() else {
            // `tokio::process::Child::id` is `None` only once the child has been reaped, so a
            // freshly spawned child without a pid cannot be tracked as a process group.
            return Err(crate::tool::ToolError::Internal {
                name: crate::types::ToolName::new("shell"),
                message: "background shell process was reaped before its pid could be read"
                    .to_owned(),
            });
        };
        let pg_handle = crate::process_group::ProcessGroupHandle::from_child_pid(child_pid);
        let pg_for_fut = pg_handle.clone();

        let args_json =
            serde_json::to_string(&BackgroundShellCommandArgs { command }).map_err(|err| {
                crate::tool::ToolError::Internal {
                    name: crate::types::ToolName::new("shell"),
                    message: format!("failed serializing background shell args: {err}"),
                }
            })?;

        let outcome = self.promote_to_background(
            AsyncToolLaunchSpec {
                owner_run_id: owner_run_id.into(),
                tool_name: "shell".to_owned(),
                args_json,
                idempotency: crate::ToolIdempotencyClass::ExternalSideEffect,
                run_async: true,
                started_at_ms,
            },
            flm_common::Instant::now(),
            Arc::new(LogRingBuffer::new()),
            Box::pin(async move {
                struct DropTerminate(crate::process_group::ProcessGroupHandle);
                impl Drop for DropTerminate {
                    fn drop(&mut self) {
                        let _terminated = self.0.terminate_group();
                    }
                }
                #[derive(serde::Serialize, serde::Deserialize)]
                struct BackgroundShellOutput {
                    exit_code: i32,
                    stdout: String,
                    stderr: String,
                }
                let _drop_guard = DropTerminate(pg_for_fut);
                let out = child.wait_with_output().await.map_err(|err| {
                    crate::tool::ToolError::ExecutionFailed {
                        name: crate::types::ToolName::new("shell"),
                        message: format!("background shell wait error: {err}"),
                    }
                })?;
                serde_json::to_value(BackgroundShellOutput {
                    exit_code: out.status.code().unwrap_or(-1),
                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                })
                .map_err(|err| crate::tool::ToolError::ExecutionFailed {
                    name: crate::types::ToolName::new("shell"),
                    message: format!("failed serializing BackgroundShellOutput: {err}"),
                })
            }),
        );

        let task_id = match outcome {
            ToolCallOutcome::PendingAsync { task_id, .. } => task_id,
            ToolCallOutcome::Completed { .. } => AsyncTaskId::from_seq(0),
        };
        self.register_process_group(task_id, pg_handle);
        Ok((task_id, child_pid))
    }

    /// Cancels a running background task or subagent, immediately terminating its OS process group
    /// (`killpg(pgid, SIGKILL)`), cascading cancellation to all child tasks (`parent_task_id == Some(task_id)`),
    /// and delivering terminal [`AgentInboxMessage`]s (`L72.B.5`, `L72.C.4`, `L73.D.1`).
    #[must_use]
    pub fn cancel_task(&self, task_id: &str, now_ms: u64) -> bool {
        let (resolved_key, token_opt, proc_group_opt, guard_info, child_keys) = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let Some(key) = Self::resolve_task_key(&guard, task_id) else {
                return false;
            };
            let children: Vec<AsyncTaskId> = guard
                .task_records
                .values()
                .filter(|rec| rec.parent() == Some(key))
                .map(|rec| rec.task_id)
                .collect();
            let RuntimeTaskHandles {
                task_records,
                committed_flags,
                cancel_tokens,
                process_groups,
                active_nested_tools,
                ..
            } = &mut *guard;
            let info = if let Some(rec) = task_records.get_mut(&key)
                && matches!(rec.state, DurableAsyncTaskState::Running)
            {
                rec.state = DurableAsyncTaskState::Cancelled {
                    cancelled_at_ms: now_ms,
                };
                let committed = committed_flags
                    .entry(key)
                    .or_insert_with(|| Arc::new(std::sync::atomic::AtomicBool::new(false)))
                    .clone();
                Some((rec.owner_run_id.clone(), rec.tool_name.clone(), committed))
            } else {
                None
            };
            active_nested_tools.remove(&key);
            let tok: Option<CancellationToken> = cancel_tokens.remove(&key);
            let pg = process_groups.remove(&key);
            drop(guard);
            (key, tok, pg, info, children)
        };

        if let Some(pg) = proc_group_opt {
            let _terminated = pg.terminate_group();
        }

        let orch_cancelled = match self.inbox.orchestrator().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
        .cancel_task_or_timer(resolved_key.as_str(), now_ms);

        if let Some(token) = token_opt.as_ref() {
            token.cancel();
        }

        let cancelled_self = if let Some((owner_run_id, tool_name, committed)) = guard_info {
            let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
                self.inbox.clone(),
                owner_run_id,
                AsyncHandle::Task(resolved_key),
                tool_name,
                committed,
            );
            let _receipt = delivery_guard.complete(
                crate::delivery_guard::TerminalOutcome::Cancelled {
                    by: crate::delivery_guard::CancellationReason::ExplicitCancel,
                },
                UnixTimestampMs::from_raw(now_ms),
            );
            true
        } else {
            token_opt.is_some() || orch_cancelled
        };

        for child_key in child_keys {
            let _child_cancelled = self.cancel_task(child_key.as_str(), now_ms);
        }

        let deferred_parent = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let parent_opt = guard
                .task_records
                .get(&resolved_key)
                .and_then(DurableAsyncTaskRecord::parent);
            let res = parent_opt.and_then(|parent_id| {
                let parent_is_running = guard
                    .task_records
                    .get(&parent_id)
                    .is_some_and(|r| matches!(r.state, DurableAsyncTaskState::Running));
                if !parent_is_running {
                    return None;
                }
                let still_running = guard.task_records.values().any(|r| {
                    r.parent() == Some(parent_id)
                        && matches!(r.state, DurableAsyncTaskState::Running)
                });
                if !still_running
                    && guard
                        .active_nested_tools
                        .get(&parent_id)
                        .is_some_and(|s| s.starts_with("__deferred_complete__:"))
                {
                    guard
                        .active_nested_tools
                        .remove(&parent_id)
                        .and_then(|s| s.strip_prefix("__deferred_complete__:").map(str::to_owned))
                        .map(|summary| (parent_id, summary))
                } else {
                    None
                }
            });
            drop(guard);
            res
        };
        if let Some((parent_id, summary)) = deferred_parent {
            let _parent_done = self.complete_task(parent_id.as_str(), summary, false, now_ms);
        }
        self.task_state_notify.notify_waiters();

        cancelled_self
    }

    /// Marks a tracked task or subagent as completed with `output_text` at `completed_at_ms`.
    pub fn complete_task(
        &self,
        task_id: &str,
        output_text: impl Into<String>,
        is_error: bool,
        completed_at_ms: u64,
    ) -> bool {
        let out = output_text.into();
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let Some(key) = Self::resolve_task_key(&guard, task_id) else {
            return false;
        };
        let parent_opt = guard
            .task_records
            .get(&key)
            .and_then(DurableAsyncTaskRecord::parent);
        if let Some(rec) = guard.task_records.get_mut(&key) {
            rec.state = DurableAsyncTaskState::Completed {
                output_text: out.clone(),
                is_error,
                completed_at_ms,
            };
        }
        let deferred_parent = parent_opt.and_then(|parent_id| {
            let parent_is_running = guard
                .task_records
                .get(&parent_id)
                .is_some_and(|r| matches!(r.state, DurableAsyncTaskState::Running));
            if !parent_is_running {
                return None;
            }
            let still_running = guard.task_records.values().any(|r| {
                r.parent() == Some(parent_id) && matches!(r.state, DurableAsyncTaskState::Running)
            });
            if !still_running
                && guard
                    .active_nested_tools
                    .get(&parent_id)
                    .is_some_and(|s| s.starts_with("__deferred_complete__:"))
            {
                guard
                    .active_nested_tools
                    .remove(&parent_id)
                    .and_then(|s| s.strip_prefix("__deferred_complete__:").map(str::to_owned))
                    .map(|summary| (parent_id, summary))
            } else {
                None
            }
        });
        drop(guard);
        let mut orch = match self.inbox.orchestrator().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let _owner = orch.complete_async_task(&key, out, is_error, completed_at_ms);
        drop(orch);
        if let Some((parent_id, summary)) = deferred_parent {
            let _parent_done =
                self.complete_task(parent_id.as_str(), summary, false, completed_at_ms);
        }
        self.task_state_notify.notify_waiters();
        true
    }

    /// Completes `parent_id` immediately if it has no running child tasks/subagents, or defers
    /// completion until its last running child finishes (preserving `Running` state for parent-level
    /// cascading cancellation while detached children are active).
    pub fn finish_parent_script_or_defer(
        &self,
        parent_id: AsyncTaskId,
        summary_text: impl Into<String>,
        completed_at_ms: u64,
    ) {
        let summary = summary_text.into();
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let has_running_children = guard.task_records.values().any(|rec| {
            rec.parent() == Some(parent_id) && matches!(rec.state, DurableAsyncTaskState::Running)
        });
        if has_running_children {
            drop(guard);
            match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            }
            .active_nested_tools
            .insert(parent_id, format!("__deferred_complete__:{summary}"));
        } else {
            drop(guard);
            let _completed =
                self.complete_task(parent_id.as_str(), summary, false, completed_at_ms);
        }
    }

    /// Registers a foreground/background tool execution (such as a Python script or scheduled Python job)
    /// as a tracked [`DurableAsyncTaskRecord`] with a preallocated [`LogRingBuffer`] (`L73.C.1`, `L73.D.1`).
    pub fn register_background_task_record(
        &self,
        owner_run_id: impl Into<String>,
        tool_name: impl Into<String>,
        args_json: String,
        started_at_ms: u64,
    ) -> (AsyncTaskId, CancellationToken) {
        let seq = self
            .task_seq
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let task_id = AsyncTaskId::from_seq(seq);
        let t_name = tool_name.into();
        let owner = owner_run_id.into();
        let ring = Arc::new(LogRingBuffer::new());
        let cancel_token = CancellationToken::new();
        let record = DurableAsyncTaskRecord {
            task_id,
            owner_run_id: owner.clone(),
            tool_name: t_name.clone(),
            kind: crate::durable::AsyncTaskKind::ToolCall { tool_name: t_name },
            args_json,
            idempotency: crate::ToolIdempotencyClass::ExternalSideEffect,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms,
            workspace_context: None,
        };
        let mut orch = match self.inbox.orchestrator().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        orch.register_async_task_with_ring(record.clone(), Arc::clone(&ring));
        drop(orch);
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let handle = AsyncHandle::Task(task_id);
        guard.cancel_tokens.insert(task_id, cancel_token.clone());
        guard.task_records.insert(task_id, record);
        guard.log_buffers.insert(task_id, ring);
        guard
            .committed_flags
            .insert(task_id, Arc::new(std::sync::atomic::AtomicBool::new(false)));
        guard.leases.insert(
            handle,
            crate::task_lease::TaskLease::default_at(started_at_ms),
        );
        guard.run_tree.entry(owner).or_default().insert(handle);
        drop(guard);
        (task_id, cancel_token)
    }
}
