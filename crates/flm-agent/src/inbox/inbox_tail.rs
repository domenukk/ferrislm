//! Submodule `inbox_tail` extracted from `mod.rs` (`L113.B`).

pub(super) use super::*;

impl AsyncToolRuntime {
    /// Creates a new [`AsyncToolRuntime`] with the canonical `2,500 ms` (`[agent].async_upgrade_threshold_ms`)
    /// auto-backgrounding promotion threshold and `30 s` periodic progress alarm interval.
    #[must_use]
    pub fn new(inbox: AgentInbox) -> Self {
        Self {
            async_upgrade_threshold_ms: flm_config::AgentTunablesConfig::default()
                .async_upgrade_threshold_ms,
            progress_alarm_interval: log_ring::DEFAULT_PROGRESS_ALARM_INTERVAL,
            inbox,
            handles: Arc::new(Mutex::new(RuntimeTaskHandles::default())),
            task_seq: Arc::new(AtomicU64::new(0)),
            task_state_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Reactive notification handle fired whenever any tracked task transitions to a terminal state.
    #[must_use]
    pub fn task_state_notify(&self) -> &tokio::sync::Notify {
        &self.task_state_notify
    }

    /// Overrides the automatic backgrounding upgrade threshold in milliseconds (default `2500`).
    #[must_use]
    pub const fn with_upgrade_threshold_ms(mut self, threshold_ms: u64) -> Self {
        self.async_upgrade_threshold_ms = threshold_ms;
        self
    }

    /// Overrides the periodic progress check / alarm interval (default `30s`).
    #[must_use]
    pub const fn with_progress_alarm_interval(mut self, interval: Duration) -> Self {
        self.progress_alarm_interval = interval;
        self
    }

    /// Returns the configured auto-backgrounding threshold in milliseconds.
    #[must_use]
    pub const fn async_upgrade_threshold_ms(&self) -> u64 {
        self.async_upgrade_threshold_ms
    }

    /// Returns the configured periodic progress alarm interval (default `30s`).
    #[must_use]
    pub const fn progress_alarm_interval(&self) -> Duration {
        self.progress_alarm_interval
    }

    /// Returns a reference to the connected [`AgentInbox`].
    #[must_use]
    pub const fn inbox(&self) -> &AgentInbox {
        &self.inbox
    }

    /// Executes a tool future with dual-mode handling (`L55.1`).
    ///
    /// - If `spec.run_async == true`, immediately spawns on the background runtime and returns `ToolCallOutcome::PendingAsync`.
    /// - If `spec.run_async == false`, awaits up to `async_upgrade_threshold_ms` (`2500 ms`). If the tool
    ///   completes within the window, returns `ToolCallOutcome::Completed`. If it exceeds the window,
    ///   automatically promotes the running future into a background task and returns `ToolCallOutcome::PendingAsync`!
    pub async fn execute_or_promote<F>(
        &self,
        spec: AsyncToolLaunchSpec,
        future: F,
    ) -> ToolCallOutcome
    where
        F: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'static,
    {
        let wall_start = Instant::now();
        let ring = Arc::new(LogRingBuffer::new());
        let scoped_future = log_ring::with_active_task_log_ring(Arc::clone(&ring), future);

        if spec.run_async {
            return self.promote_to_background(spec, wall_start, ring, Box::pin(scoped_future));
        }

        let mut pinned: Pin<Box<dyn Future<Output = Result<serde_json::Value, ToolError>> + Send>> =
            Box::pin(scoped_future);

        tokio::select! {
            res = &mut pinned => {
                let elapsed_ms = elapsed_millis_u64(wall_start);
                match res {
                    Ok(val) => ToolCallOutcome::Completed {
                        output: val,
                        is_error: false,
                        duration_ms: elapsed_ms,
                    },
                    Err(err) => ToolCallOutcome::Completed {
                        output: err.to_json_value(),
                        is_error: true,
                        duration_ms: elapsed_ms,
                    },
                }
            }
            () = crate::tools::schedule::driver::sleep_until_deadline_ms(self.async_upgrade_threshold_ms) => {
                self.promote_to_background(spec, wall_start, ring, pinned)
            }
        }
    }

    fn register_promoted_background_task(
        &self,
        task_id: AsyncTaskId,
        spec: &AsyncToolLaunchSpec,
        ring: Arc<LogRingBuffer>,
        cancel_token: CancellationToken,
        committed: Arc<std::sync::atomic::AtomicBool>,
    ) {
        let record = DurableAsyncTaskRecord {
            task_id,
            owner_run_id: spec.owner_run_id.clone(),
            tool_name: spec.tool_name.clone(),
            kind: crate::durable::AsyncTaskKind::ToolCall {
                tool_name: spec.tool_name.clone(),
            },
            args_json: spec.args_json.clone(),
            idempotency: spec.idempotency,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: spec.started_at_ms,
            workspace_context: None,
        };

        {
            let mut orch = match self.inbox.orchestrator().lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            orch.register_async_task_with_ring(record.clone(), Arc::clone(&ring));
        }
        {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let handle = AsyncHandle::Task(task_id);
            guard.cancel_tokens.insert(task_id, cancel_token);
            guard.task_records.insert(task_id, record);
            guard.log_buffers.insert(task_id, ring);
            guard.committed_flags.insert(task_id, committed);
            guard.leases.insert(
                handle,
                crate::task_lease::TaskLease::default_at(spec.started_at_ms),
            );
            guard
                .run_tree
                .entry(spec.owner_run_id.clone())
                .or_default()
                .insert(handle);
        }
    }

    pub(crate) fn promote_to_background(
        &self,
        spec: AsyncToolLaunchSpec,
        wall_start: Instant,
        ring: Arc<LogRingBuffer>,
        pinned_future: Pin<Box<dyn Future<Output = Result<serde_json::Value, ToolError>> + Send>>,
    ) -> ToolCallOutcome {
        let seq = self
            .task_seq
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let task_id = AsyncTaskId::from_seq(seq);
        let cancel_token = CancellationToken::new();
        let ring_for_alarm = Arc::clone(&ring);
        let ring_for_summary = Arc::clone(&ring);
        let committed = Arc::new(std::sync::atomic::AtomicBool::new(false));

        self.register_promoted_background_task(
            task_id,
            &spec,
            ring,
            cancel_token.clone(),
            Arc::clone(&committed),
        );

        let inbox_clone = self.inbox.clone();
        let handles_clone = Arc::clone(&self.handles);
        let notify_clone = Arc::clone(&self.task_state_notify);
        let task_id_bg = task_id;
        let started_at_ms = spec.started_at_ms;
        let owner_run_id_for_alarm = spec.owner_run_id.clone();
        let tool_name_for_alarm = spec.tool_name.clone();
        let alarm_period = self.progress_alarm_interval.max(Duration::from_millis(1));
        let alarm_period_ms = match u64::try_from(alarm_period.as_millis()) {
            Ok(ms) => ms.max(1),
            Err(_err) => 86_400_000,
        };
        let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
            self.inbox.clone(),
            spec.owner_run_id,
            AsyncHandle::Task(task_id),
            spec.tool_name.clone(),
            committed,
        );

        let mut pinned_future = pinned_future;
        let bg_fut = async move {
            let mut alarm_ticks: u64 = 0;

            loop {
                tokio::select! {
                    biased;
                    () = cancel_token.cancelled() => {
                        let elapsed_ms = elapsed_millis_u64(wall_start);
                        let completed_at_ms = started_at_ms.saturating_add(elapsed_ms);
                        {
                            let mut guard = match handles_clone.lock() {
                                Ok(g) => g,
                                Err(p) => p.into_inner(),
                            };
                            if let Some(rec) = guard.task_records.get_mut(&task_id_bg) {
                                rec.state = DurableAsyncTaskState::Cancelled {
                                    cancelled_at_ms: completed_at_ms,
                                };
                            }
                        }
                        notify_clone.notify_waiters();
                        let _receipt = delivery_guard.complete(
                            crate::delivery_guard::TerminalOutcome::Cancelled {
                                by: crate::delivery_guard::CancellationReason::ExplicitCancel,
                            },
                            crate::types::UnixTimestampMs::from_raw(completed_at_ms),
                        );
                        break;
                    }
                    () = crate::tools::schedule::driver::sleep_until_deadline_ms(alarm_period_ms) => {
                        alarm_ticks = alarm_ticks.saturating_add(1);
                        let elapsed_secs = wall_start.elapsed().as_secs().max(alarm_ticks.saturating_mul(alarm_period.as_secs().max(1)));
                        let (total_bytes, last_line) = ring_for_alarm.latest_single_line_preview(
                            log_ring::ALARM_SINGLE_LINE_MAX_CHARS,
                        );
                        let last_line_display = if last_line.is_empty() {
                            "<no output yet>"
                        } else {
                            last_line.as_str()
                        };
                        let preview = format!(
                            "[30s alarm] {task_id_bg} ({tool_name_for_alarm}) running ({elapsed_secs}s, {total_bytes}B) | last: {last_line_display} | more: manage_tasks(action=\"logs\", id=\"{task_id_bg}\") or action=\"wait_for\"/\"cancel\""
                        );
                        let progress_msg = AgentInboxMessage::AsyncToolMilestone {
                            task_id: task_id_bg,
                            tool_name: tool_name_for_alarm.clone(),
                            bytes_emitted: total_bytes,
                            preview,
                        };
                        let now_ms = started_at_ms.saturating_add(elapsed_millis_u64(wall_start));
                        inbox_clone.deliver(&owner_run_id_for_alarm, progress_msg, now_ms);
                        tracing::info!(
                            task_id = %task_id_bg,
                            tool_name = %tool_name_for_alarm,
                            elapsed_secs,
                            total_bytes,
                            "fired single-line progress check alarm for background task"
                        );
                    }
                    res = &mut pinned_future => {
                        let elapsed_ms = elapsed_millis_u64(wall_start);
                        let completed_at_ms = started_at_ms.saturating_add(elapsed_ms);
                        let (output_text, is_error) = match res {
                            Ok(val) => (
                                match serde_json::to_string(&val) {
                                    Ok(json_str) => json_str,
                                    Err(err) => {
                                        tracing::warn!(error = %err, "failed to serialize async tool output value");
                                        "{}".to_owned()
                                    }
                                },
                                false,
                            ),
                            Err(err) => (err.to_string(), true),
                        };

                        {
                            let mut orch = match inbox_clone.orchestrator().lock() {
                                Ok(g) => g,
                                Err(p) => {
                                    tracing::warn!(error = %p, "inbox orchestrator mutex poisoned; recovering");
                                    p.into_inner()
                                }
                            };
                            orch.complete_async_task(&task_id_bg, output_text.clone(), is_error, completed_at_ms);
                        }
                        {
                            let mut guard = match handles_clone.lock() {
                                Ok(g) => g,
                                Err(p) => p.into_inner(),
                            };
                            if let Some(rec) = guard.task_records.get_mut(&task_id_bg) {
                                rec.state = DurableAsyncTaskState::Completed {
                                    output_text: output_text.clone(),
                                    is_error,
                                    completed_at_ms,
                                };
                            }
                        }
                        notify_clone.notify_waiters();

                        let outcome = if is_error {
                            crate::delivery_guard::TerminalOutcome::Failed { error: output_text }
                        } else {
                            crate::delivery_guard::TerminalOutcome::Completed { output: output_text }
                        };
                        let _receipt = delivery_guard.complete(
                            outcome,
                            crate::types::UnixTimestampMs::from_raw(completed_at_ms),
                        );
                        break;
                    }
                }
            }
        };
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::ToolCall,
            bg_fut,
        );

        let (initial_bytes, initial_last_line) =
            ring_for_summary.latest_single_line_preview(log_ring::PENDING_ASYNC_PREVIEW_MAX_CHARS);
        let initial_output_note = if initial_bytes > 0 && !initial_last_line.is_empty() {
            format!(" | last ({initial_bytes}B): {initial_last_line}")
        } else {
            String::new()
        };
        let status_summary = format!(
            "Auto-backgrounded '{}' as '{task_id}' after {}ms (still running; 30s single-line alarms + completion deliver to inbox){initial_output_note}. Next: wait -> manage_tasks(action=\"wait_for\", handles=[\"{task_id}\"]) | more logs -> manage_tasks(action=\"logs\", id=\"{task_id}\") | stdin -> manage_tasks(action=\"send_input\", id=\"{task_id}\", input=\"...\") | stop -> manage_tasks(action=\"cancel\", id=\"{task_id}\") — or continue independent work.",
            spec.tool_name, self.async_upgrade_threshold_ms
        );

        ToolCallOutcome::PendingAsync {
            task_id,
            tool_name: spec.tool_name,
            status_summary,
        }
    }

    /// Lists all tracked background tasks with their latest 64 KiB UTF-8 ring buffer tail materialized.
    #[must_use]
    pub fn list_tasks(&self) -> Vec<DurableAsyncTaskRecord> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .task_records
            .values()
            .map(|rec| {
                let mut cloned = rec.clone();
                if let Some(ring) = guard.log_buffers.get(&rec.task_id) {
                    cloned.live_output_tail = ring.latest_tail();
                }
                cloned
            })
            .collect()
    }

    /// Sets or clears the active nested tool for a running task (`L73.D.2`).
    pub fn set_active_nested_tool(&self, task_id: AsyncTaskId, tool: Option<String>) {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(t) = tool {
            guard.active_nested_tools.insert(task_id, t);
        } else {
            guard.active_nested_tools.remove(&task_id);
        }
    }

    /// Returns the active nested tool for `task_id`, if any (`L73.D.2`).
    #[must_use]
    pub fn get_active_nested_tool(&self, task_id: AsyncTaskId) -> Option<String> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.active_nested_tools.get(&task_id).cloned()
    }

    /// Sets instantaneous RAM metrics for `task_id` (`L73.D.2`).
    pub fn set_ram_metrics(
        &self,
        task_id: AsyncTaskId,
        bytes: Option<u64>,
        budget_class: Option<String>,
    ) {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.ram_metrics.insert(task_id, (bytes, budget_class));
    }

    /// Returns instantaneous RAM metrics for `task_id` (`L73.D.2`).
    #[must_use]
    pub fn get_ram_metrics(&self, task_id: AsyncTaskId) -> (Option<u64>, Option<String>) {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .ram_metrics
            .get(&task_id)
            .cloned()
            .unwrap_or((None, None))
    }

    /// Registers a spawned child subagent run as a first-class `DurableAsyncTaskRecord` (`AsyncTaskKind::Subagent`, `L72.A.4`).
    pub fn register_subagent_task(
        &self,
        owner_run_id: impl Into<String>,
        role: impl Into<String>,
        model_id: impl Into<String>,
        max_steps: u32,
        started_at_ms: u64,
    ) -> (AsyncTaskId, crate::durable::SubagentRunId) {
        let (task_id, sub_id, _token) = self.register_subagent_task_with_parent(
            owner_run_id,
            role,
            model_id,
            max_steps,
            started_at_ms,
            None,
        );
        (task_id, sub_id)
    }

    /// Registers a spawned child subagent run linked to an optional `parent_task_id` (`L73.D.1`).
    pub fn register_subagent_task_with_parent(
        &self,
        owner_run_id: impl Into<String>,
        role: impl Into<String>,
        model_id: impl Into<String>,
        max_steps: u32,
        started_at_ms: u64,
        parent_task_id: Option<AsyncTaskId>,
    ) -> (
        AsyncTaskId,
        crate::durable::SubagentRunId,
        CancellationToken,
    ) {
        #[derive(serde::Serialize)]
        struct SubagentSpawnArgsRecord<'a> {
            role: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            parent_task_id: Option<&'a str>,
        }

        let seq = self
            .task_seq
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let task_id = AsyncTaskId::from_seq(seq);
        let sub_id = crate::durable::SubagentRunId::random_hex16();
        let role_str = role.into();
        let model_str = model_id.into();
        let ring = Arc::new(LogRingBuffer::new());
        let cancel_token = CancellationToken::new();

        let parent_id_str = parent_task_id.map(|pid| pid.to_string());
        let args_record = SubagentSpawnArgsRecord {
            role: &role_str,
            parent_task_id: parent_id_str.as_deref(),
        };
        let args_json = serde_json::to_string(&args_record).unwrap_or_else(|err| {
            tracing::error!(error = %err, "failed serializing SubagentSpawnArgsRecord");
            "{}".to_owned()
        });
        let record = DurableAsyncTaskRecord {
            task_id,
            owner_run_id: owner_run_id.into(),
            tool_name: crate::tools::TOOL_NAME_SPAWN_SUBAGENT.to_owned(),
            kind: crate::durable::AsyncTaskKind::Subagent {
                subagent_run_id: sub_id,
                trajectory_id: format!("traj_{sub_id}"),
                role: role_str,
                model_id: model_str,
                steps_completed: 0,
                max_steps,
                last_tool_called: None,
            },
            args_json,
            idempotency: ToolIdempotencyClass::SubagentExecution,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: Some(sub_id.to_string()),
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
        let owner = record.owner_run_id.clone();
        let sub_handle = AsyncHandle::Subagent(sub_id);
        guard.cancel_tokens.insert(task_id, cancel_token.clone());
        guard.task_records.insert(task_id, record);
        guard.log_buffers.insert(task_id, ring);
        guard
            .committed_flags
            .insert(task_id, Arc::new(std::sync::atomic::AtomicBool::new(false)));
        guard.leases.insert(
            sub_handle,
            crate::task_lease::TaskLease::default_at(started_at_ms),
        );
        guard.run_tree.entry(owner).or_default().insert(sub_handle);
        drop(guard);
        (task_id, sub_id, cancel_token)
    }
}

// Domain submodule re-exports (`L113.B.1`).
