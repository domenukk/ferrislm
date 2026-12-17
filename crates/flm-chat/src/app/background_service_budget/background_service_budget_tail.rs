//! Submodule `background_service_budget_tail` extracted from `background_service_budget.rs` (`L113.B`).

pub(super) use super::*;

#[derive(Debug, serde::Serialize)]
struct ScheduledPythonInputs<'a> {
    argv: &'a [String],
}

#[derive(Debug, serde::Serialize)]
struct ScheduledPythonToolArgs<'a> {
    code: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    inputs: Option<ScheduledPythonInputs<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reset_session: Option<bool>,
}

fn encode_scheduled_python_args(
    timer_id: &str,
    args: &ScheduledPythonToolArgs<'_>,
) -> Option<serde_json::Value> {
    match serde_json::to_value(args) {
        Ok(value) => Some(value),
        Err(err) => {
            tracing::warn!(
                timer_id = %timer_id,
                error = %err,
                "Failed serializing scheduled Python tool arguments"
            );
            None
        }
    }
}

/// Evaluates admission and selects route for background subagent execution (`L106.J.1`).
///
/// # Errors
/// Returns [`BackgroundServiceError::IosBackgroundGpuDisallowed`] on iOS for inference workloads,
/// or [`BackgroundServiceError::BackgroundRamAllowanceExceeded`] when required footprint exceeds limit.
pub fn select_background_subagent_route(
    config: &FlmConfig,
    workload_class: BackgroundWorkloadClass,
    footprint: BackgroundSubagentFootprint,
    is_ios_background: bool,
) -> Result<BackgroundSubagentRoute, BackgroundServiceError> {
    if matches!(
        workload_class,
        BackgroundWorkloadClass::ZeroWeightPythonOnly
    ) {
        return Ok(BackgroundSubagentRoute::ZeroWeightPythonOnly);
    }
    if is_ios_background {
        return Err(BackgroundServiceError::IosBackgroundGpuDisallowed);
    }
    let required_mb = footprint.total_required_mb();
    let limit_mb = config.execution.background_service_ram_limit_mb;
    if required_mb <= limit_mb {
        return Ok(BackgroundSubagentRoute::LocalModel {
            required_mb,
            limit_mb,
        });
    }
    if !config.execution_mode().is_anonymous()
        && let Some(remote) = config.backends.remote.first()
        && !remote.endpoint.trim().is_empty()
        && remote.resolved_default_model().is_some()
    {
        return Ok(BackgroundSubagentRoute::RemoteBackend {
            backend_id: remote.id.clone(),
            required_mb,
            limit_mb,
        });
    }
    Err(BackgroundServiceError::BackgroundRamAllowanceExceeded(
        BackgroundRamAllowanceExceeded {
            required_mb,
            limit_mb,
        },
    ))
}

impl ChatApp {
    /// Releases any demand-paged background service weight mappings (`MADV_DONTNEED`) and shrinks
    /// `SlotPool` KV buffers back to `0` at the end of a wake-up batch (`L109.B.1`).
    pub fn release_post_batch_resources(&self) {
        self.inner.backend.release_post_batch_resources();
    }

    /// Computes the unified `min(ScriptScheduler::next_due_at_ms(), DurableOrchestrator::next_due_at_ms())`
    /// wake-up watermark and total armed timer/script count (`L109.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if the armed count overflows `u32`.
    pub fn unified_next_due_at_ms(
        &self,
        scheduler: &crate::scripts::ScriptScheduler,
    ) -> Result<(Option<u64>, u32), ChatError> {
        let mut armed_ids = std::collections::BTreeSet::new();
        let mut earliest_due: Option<u64> = scheduler.next_due_at_ms();
        for task in scheduler.list() {
            if matches!(task.state, crate::scripts::ScheduledTaskState::Armed) {
                armed_ids.insert(task.task_id);
            }
        }

        let orch_timers = match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(orch) => {
                if let Some(orch_next) = orch.next_due_at_ms() {
                    earliest_due = Some(earliest_due.map_or(orch_next, |cur| cur.min(orch_next)));
                }
                orch.list_timers()
            }
            Err(poisoned) => {
                let orch = poisoned.into_inner();
                if let Some(orch_next) = orch.next_due_at_ms() {
                    earliest_due = Some(earliest_due.map_or(orch_next, |cur| cur.min(orch_next)));
                }
                orch.list_timers()
            }
        };
        for timer in orch_timers {
            let (_, meta) = flm_agent::ScheduledPayload::decode_wire_prompt(&timer.prompt);
            if timer.state == flm_agent::durable::DurableTimerState::Armed && meta.enabled {
                earliest_due = Some(
                    earliest_due
                        .map_or(timer.fire_at_unix_ms, |cur| cur.min(timer.fire_at_unix_ms)),
                );
                armed_ids.insert(timer.timer_id);
            }
        }

        if let Some(wheel_next) = self
            .inner
            .execution_context
            .timer_wheel
            .earliest_armed_fire_at_ms()
        {
            earliest_due = Some(earliest_due.map_or(wheel_next, |cur| cur.min(wheel_next)));
        }

        let armed_count = u32::try_from(armed_ids.len()).map_err(|err| ChatError::Internal {
            details: format!("armed task count overflow: {err}"),
        })?;
        Ok((earliest_due, armed_count))
    }

    fn sync_scheduler_timers_to_orchestrator(&self, scheduler: &crate::scripts::ScriptScheduler) {
        let mut orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let sched_timers = match scheduler.orchestrator().lock() {
            Ok(g) => g.list_timers(),
            Err(poisoned) => poisoned.into_inner().list_timers(),
        };
        for timer in sched_timers {
            orch.schedule_timer(timer);
        }
    }

    fn claim_due_orchestrator_timers(
        &self,
        now_ms: u64,
    ) -> Vec<flm_agent::durable::DurableTimerRecord> {
        let mut orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut due_records = Vec::new();
        for timer in orch.list_timers() {
            let (_, meta) = flm_agent::ScheduledPayload::decode_wire_prompt(&timer.prompt);
            if timer.state == flm_agent::durable::DurableTimerState::Armed
                && meta.enabled
                && now_ms >= timer.fire_at_unix_ms
                && timer.owner_run_id != crate::scripts::SCHEDULED_SCRIPTS_OWNER_RUN_ID
            {
                due_records.push(timer);
            }
        }
        for mut timer in due_records.iter().cloned() {
            let scheduled_at_ms = timer.fire_at_unix_ms;
            let overdue_by_ms = now_ms.saturating_sub(scheduled_at_ms);
            let parsed_tid =
                flm_agent::TimerId::parse(&timer.timer_id).unwrap_or_else(|err| {
                    tracing::debug!(timer_id = %timer.timer_id, error = %err, "Synthesizing TimerId for durable timer");
                    flm_agent::TimerId::from_seq(1)
                });
            let (payload, mut meta) =
                flm_agent::ScheduledPayload::decode_wire_prompt(&timer.prompt);
            meta.iterations_fired = meta.iterations_fired.saturating_add(1);
            let reached_max = meta
                .max_iterations
                .is_some_and(|max| meta.iterations_fired >= max);

            let rearmed_next_ms = if reached_max {
                None
            } else if let Some(ref cron_expr) = meta.cron_expr {
                match flm_agent::tools::CronSchedule::parse(cron_expr) {
                    Ok(cron) => cron.next_fire_after_unix_ms(now_ms),
                    Err(err) => {
                        tracing::warn!(
                            timer_id = %timer.timer_id,
                            cron_expr = %cron_expr,
                            error = %err,
                            "persisted cron_expr failed to parse while re-arming orchestrator timer"
                        );
                        None
                    }
                }
            } else if let Some(interval_ms) = timer.repeat_interval_ms {
                let clamped_interval_ms = interval_ms.max(1);
                timer.repeat_interval_ms = Some(clamped_interval_ms);
                Some(now_ms.saturating_add(clamped_interval_ms))
            } else {
                None
            };

            if let Some(next_fire_ms) = rearmed_next_ms {
                timer.fire_at_unix_ms = next_fire_ms;
                timer.state = flm_agent::durable::DurableTimerState::Armed;
            } else {
                timer.state = flm_agent::durable::DurableTimerState::Fired {
                    fired_at_ms: now_ms,
                };
            }
            timer.prompt = payload.to_wire_prompt_with_meta(&meta);
            orch.schedule_timer(timer.clone());
            let inbox_prompt = match &payload {
                flm_agent::ScheduledPayload::AgentWakeupPrompt { prompt } => prompt.clone(),
                flm_agent::ScheduledPayload::PythonScript { .. }
                | flm_agent::ScheduledPayload::WorkspaceScript { .. } => payload.to_wire_prompt(),
            };
            let msg_id = orch.enqueue_inbox_message(
                timer.owner_run_id,
                flm_agent::DurableInboxPayload::TimerFired {
                    timer_id: parsed_tid,
                    prompt: inbox_prompt,
                    scheduled_at_ms,
                    fired_at_ms: now_ms,
                    overdue_by_ms,
                },
                now_ms,
            );
            tracing::trace!(?msg_id, "enqueued durable timer fired inbox message");
        }
        if !due_records.is_empty()
            && let Err(err) =
                orch.commit_to_ledger_store(&self.inner.runtime_persistence.redb_store)
        {
            tracing::warn!(error = %err, "Failed persisting fired DurableOrchestrator timers to redb_store");
        }
        drop(orch);
        due_records
    }

    pub(crate) async fn execute_scheduled_wakeup_prompt(
        &self,
        owner_run_id: &str,
        wakeup_source_id: &str,
        prompt: String,
        now_ms: u64,
    ) -> Result<String, String> {
        let req = GenerateRequest {
            messages: vec![flm_agent::Message::user(prompt.clone())],
            ..GenerateRequest::default()
        };
        let mut handle = match self.inner.backend.generate(req).await {
            Ok(handle) => handle,
            Err(err) => {
                let msg = format!("scheduled wakeup '{wakeup_source_id}' generation failed: {err}");
                tracing::warn!(
                    wakeup_source_id = %wakeup_source_id,
                    error = %err,
                    "Headless AgentPrompt generation returned error"
                );
                return Err(msg);
            }
        };
        let mut generated_text = String::new();
        while let Some(ev) = handle.next_event().await {
            match ev {
                flm_agent::backend::TokenEvent::Content(chunk) => {
                    generated_text.push_str(&chunk);
                }
                flm_agent::backend::TokenEvent::Error(err) => {
                    let msg = format!("scheduled wakeup '{wakeup_source_id}' stream failed: {err}");
                    tracing::warn!(
                        wakeup_source_id = %wakeup_source_id,
                        error = %err,
                        "Headless AgentPrompt token stream returned error"
                    );
                    return Err(msg);
                }
                flm_agent::backend::TokenEvent::Queued { .. }
                | flm_agent::backend::TokenEvent::Prefill { .. }
                | flm_agent::backend::TokenEvent::Reasoning(_)
                | flm_agent::backend::TokenEvent::Finish => {}
            }
        }
        if !generated_text.is_empty() {
            let conv_id = crate::types::ConversationId::new(owner_run_id);
            let q_item = crate::queue::QueuedMessageItem::next_turn(
                format!("{prompt}\n{generated_text}"),
                Vec::new(),
            );
            if let Err(err) = self.queue_message(conv_id, q_item).await {
                tracing::debug!(error = %err, "failed queueing scheduled wakeup output");
            }
            let msg_id = self.inner.execution_context.inbox.deliver(
                owner_run_id,
                flm_agent::inbox::AgentInboxMessage::UserFollowUpMessage {
                    message_id: format!("wakeup_{wakeup_source_id}"),
                    content: generated_text.clone(),
                },
                now_ms,
            );
            tracing::trace!(%msg_id, "delivered scheduled timer wakeup to inbox");
        }
        Ok(generated_text)
    }

    async fn execute_scheduled_agent_wakeup(
        &self,
        timer: &flm_agent::durable::DurableTimerRecord,
        prompt: String,
        now_ms: u64,
    ) -> crate::scripts::ScriptRunSummary {
        let started = std::time::Instant::now();
        let res = self
            .execute_scheduled_wakeup_prompt(&timer.owner_run_id, &timer.timer_id, prompt, now_ms)
            .await;
        let duration_ms = match u64::try_from(started.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "scheduled wakeup duration overflowed u64");
                u64::MAX
            }
        };
        match res {
            Ok(generated_text) => crate::scripts::ScriptRunSummary {
                started_at_ms: now_ms,
                duration_ms,
                outcome: crate::scripts::ScriptRunOutcome::Exited {
                    code: crate::scripts::EXIT_CODE_SUCCESS,
                },
                stdout_tail: if generated_text.is_empty() {
                    format!("Executed scheduled automation {}", timer.timer_id)
                } else {
                    generated_text
                },
                stderr_tail: String::new(),
            },
            Err(err) => crate::scripts::ScriptRunSummary {
                started_at_ms: now_ms,
                duration_ms,
                outcome: crate::scripts::ScriptRunOutcome::Failed {
                    reason: err.clone(),
                },
                stdout_tail: String::new(),
                stderr_tail: err,
            },
        }
    }

    async fn execute_scheduled_python_code(
        &self,
        timer: &flm_agent::durable::DurableTimerRecord,
        code: &str,
        argv: Option<&[String]>,
        now_ms: u64,
    ) -> crate::scripts::ScriptRunSummary {
        let Some(py_tool) = self.tools().get(&flm_agent::types::ToolName::new(
            flm_agent::tools::TOOL_NAME_PYTHON,
        )) else {
            let reason = format!(
                "scheduled automation '{}' failed: '{}' tool is not registered on this host",
                timer.timer_id,
                flm_agent::tools::TOOL_NAME_PYTHON
            );
            return crate::scripts::ScriptRunSummary {
                started_at_ms: now_ms,
                duration_ms: 0,
                outcome: crate::scripts::ScriptRunOutcome::Unavailable {
                    reason: reason.clone(),
                },
                stdout_tail: String::new(),
                stderr_tail: reason,
            };
        };
        let session_id = format!("timer_{}", timer.timer_id);
        let isolated_py = py_tool
            .as_any()
            .and_then(|any| any.downcast_ref::<PythonTool>())
            .map(|concrete| {
                let forked = concrete.fork_bridge_state(None);
                forked.set_inference_backend(Some(Arc::clone(&self.inner.backend)));
                forked.set_script_session_id(Some(session_id.clone()));
                forked
            });
        let typed_args = ScheduledPythonToolArgs {
            code,
            inputs: argv.map(|items| ScheduledPythonInputs { argv: items }),
            session: Some(session_id),
            reset_session: Some(true),
        };
        let Some(encoded_payload) = encode_scheduled_python_args(&timer.timer_id, &typed_args)
        else {
            let reason = format!(
                "failed serializing scheduled Python arguments for '{}'",
                timer.timer_id
            );
            return crate::scripts::ScriptRunSummary {
                started_at_ms: now_ms,
                duration_ms: 0,
                outcome: crate::scripts::ScriptRunOutcome::Failed {
                    reason: reason.clone(),
                },
                stdout_tail: String::new(),
                stderr_tail: reason,
            };
        };
        let started = std::time::Instant::now();
        let exec_res = match isolated_py.as_ref() {
            Some(forked) => forked.execute(&encoded_payload).await,
            None => py_tool.execute(&encoded_payload).await,
        };
        let duration_ms = match u64::try_from(started.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "scheduled python duration overflowed u64");
                u64::MAX
            }
        };

        let (output_text, is_error) = match exec_res {
            Ok(raw_val) => match serde_json::from_value::<PythonToolResult>(raw_val) {
                Ok(parsed) => {
                    let res_val = serde_json::Value::from(parsed.result);
                    let rendered = match res_val {
                        serde_json::Value::Null => parsed.stdout,
                        serde_json::Value::String(s) if parsed.stdout.is_empty() => s,
                        other if parsed.stdout.is_empty() => other.to_string(),
                        other => format!("{}{other}", parsed.stdout),
                    };
                    (rendered, false)
                }
                Err(err) => {
                    tracing::warn!(timer_id = %timer.timer_id, error = %err, "Failed decoding scheduled PythonToolResult");
                    (err.to_string(), true)
                }
            },
            Err(err) => {
                tracing::warn!(timer_id = %timer.timer_id, error = %err, "Scheduled PythonScript execution returned error");
                (err.to_string(), true)
            }
        };

        let task_seq = now_ms.wrapping_add(1);
        let msg_id = self.inner.execution_context.inbox.deliver(
            &timer.owner_run_id,
            flm_agent::inbox::AgentInboxMessage::AsyncToolCompleted {
                task_id: flm_agent::AsyncTaskId::from_seq(task_seq),
                tool_name: flm_agent::tools::TOOL_NAME_PYTHON.to_owned(),
                duration_ms,
                is_error,
                output_text: output_text.clone(),
            },
            now_ms,
        );
        tracing::trace!(%msg_id, "delivered scheduled python execution outcome to inbox");

        if is_error {
            return crate::scripts::ScriptRunSummary {
                started_at_ms: now_ms,
                duration_ms,
                outcome: crate::scripts::ScriptRunOutcome::Failed {
                    reason: output_text.clone(),
                },
                stdout_tail: String::new(),
                stderr_tail: output_text,
            };
        }

        let (action, _status, reason) = crate::scripts::parse_stage0_wakeup_output(&output_text);
        if action.should_wake() {
            let wake_prompt = reason.unwrap_or_else(|| output_text.trim().to_owned());
            if !wake_prompt.is_empty() {
                let wake_summary = self
                    .execute_scheduled_agent_wakeup(timer, wake_prompt, now_ms)
                    .await;
                if !matches!(
                    wake_summary.outcome,
                    crate::scripts::ScriptRunOutcome::Exited {
                        code: crate::scripts::EXIT_CODE_SUCCESS
                    }
                ) {
                    return crate::scripts::ScriptRunSummary {
                        started_at_ms: now_ms,
                        duration_ms: duration_ms.saturating_add(wake_summary.duration_ms),
                        outcome: wake_summary.outcome,
                        stdout_tail: output_text,
                        stderr_tail: wake_summary.stderr_tail,
                    };
                }
            }
        }
        crate::scripts::ScriptRunSummary {
            started_at_ms: now_ms,
            duration_ms,
            outcome: crate::scripts::ScriptRunOutcome::Exited {
                code: crate::scripts::EXIT_CODE_SUCCESS,
            },
            stdout_tail: output_text,
            stderr_tail: String::new(),
        }
    }

    async fn execute_scheduled_workspace_script(
        &self,
        timer: &flm_agent::durable::DurableTimerRecord,
        request: flm_agent::ScheduledWorkspaceScriptRequest,
        now_ms: u64,
    ) -> crate::scripts::ScriptRunSummary {
        if let Some(inline_code) = request.inline_code {
            return self
                .execute_scheduled_python_code(timer, &inline_code, Some(&request.args), now_ms)
                .await;
        }
        let runner = match request.runner.as_str() {
            "system_python" => crate::scripts::ScriptRunner::SystemPython,
            "system_shell" => crate::scripts::ScriptRunner::SystemShell,
            _ => crate::scripts::ScriptRunner::EmbeddedPython,
        };
        let run_req = crate::scripts::RunScriptRequest {
            root_id: request.root_id,
            rel_path: request.rel_path,
            runner,
            args: request.args,
        };
        let mut summary = crate::scripts::collect_run_summary(crate::scripts::spawn_script_run(
            self.clone(),
            run_req,
        ))
        .await;
        let is_error = !matches!(
            summary.outcome,
            crate::scripts::ScriptRunOutcome::Exited {
                code: crate::scripts::EXIT_CODE_SUCCESS
            }
        );
        let combined_output = if summary.stderr_tail.is_empty() {
            summary.stdout_tail.clone()
        } else if summary.stdout_tail.is_empty() {
            summary.stderr_tail.clone()
        } else {
            format!("{}\n{}", summary.stdout_tail, summary.stderr_tail)
        };
        let msg_id = self.inner.execution_context.inbox.deliver(
            &timer.owner_run_id,
            flm_agent::inbox::AgentInboxMessage::AsyncToolCompleted {
                task_id: flm_agent::AsyncTaskId::from_seq(now_ms.wrapping_add(2)),
                tool_name: crate::scripts::TOOL_NAME_RUN_SCRIPT.to_owned(),
                duration_ms: summary.duration_ms,
                is_error,
                output_text: combined_output,
            },
            now_ms,
        );
        tracing::trace!(%msg_id, "delivered scheduled workspace script outcome to inbox");
        if !is_error {
            let (action, _status, reason) =
                crate::scripts::parse_stage0_wakeup_output(&summary.stdout_tail);
            if action.should_wake() {
                let wake_prompt = reason.unwrap_or_else(|| summary.stdout_tail.trim().to_owned());
                if !wake_prompt.is_empty() {
                    let wake_summary = self
                        .execute_scheduled_agent_wakeup(timer, wake_prompt, now_ms)
                        .await;
                    if !matches!(
                        wake_summary.outcome,
                        crate::scripts::ScriptRunOutcome::Exited {
                            code: crate::scripts::EXIT_CODE_SUCCESS
                        }
                    ) {
                        summary.duration_ms =
                            summary.duration_ms.saturating_add(wake_summary.duration_ms);
                        summary.outcome = wake_summary.outcome;
                        if !summary.stderr_tail.is_empty() && !summary.stderr_tail.ends_with('\n') {
                            summary.stderr_tail.push('\n');
                        }
                        summary.stderr_tail.push_str(&wake_summary.stderr_tail);
                    }
                }
            }
        }
        summary
    }

    async fn execute_due_orchestrator_timer(
        &self,
        timer: &flm_agent::durable::DurableTimerRecord,
        now_ms: u64,
    ) -> crate::scripts::ScriptRunSummary {
        let payload = flm_agent::ScheduledPayload::from_wire_prompt(&timer.prompt);
        match payload {
            flm_agent::ScheduledPayload::AgentWakeupPrompt { prompt } => {
                self.execute_scheduled_agent_wakeup(timer, prompt, now_ms)
                    .await
            }
            flm_agent::ScheduledPayload::PythonScript { code, .. } => {
                self.execute_scheduled_python_code(timer, &code, None, now_ms)
                    .await
            }
            flm_agent::ScheduledPayload::WorkspaceScript { request } => {
                self.execute_scheduled_workspace_script(timer, request, now_ms)
                    .await
            }
        }
    }

    /// Ticks both [`crate::scripts::ScriptScheduler`] and [`flm_agent::durable::DurableOrchestrator`]
    /// (`TimerWheelService` + persisted `DurableTimerRecord`s) at `now_ms`, runs any due scripts or
    /// headless agent prompts to completion, and invokes [`Self::release_post_batch_resources`] (`L109.B.1`, `L109.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if ticking the script scheduler fails.
    pub async fn tick_unified_scheduled_tasks(
        &self,
        scheduler: &crate::scripts::ScriptScheduler,
        now_ms: u64,
    ) -> Result<Vec<String>, ChatError> {
        let mut fired = scheduler.tick(self, now_ms).await?;
        self.sync_scheduler_timers_to_orchestrator(scheduler);

        // Claim due orchestrator timers first, then synchronize TimerWheelService with the
        // already-rearmed/fired orchestrator state so recovered timers never fire twice.
        let due_orch_timers = self.claim_due_orchestrator_timers(now_ms);
        let synced = self
            .inner
            .execution_context
            .timer_wheel
            .sync_from_orchestrator(now_ms);
        if !synced.is_empty() {
            tracing::trace!(
                synced = synced.len(),
                "synchronized timers from orchestrator"
            );
        }

        let wheel_fired = self.inner.execution_context.timer_wheel.tick(now_ms);
        for tid in wheel_fired {
            let tid_str = tid.to_string();
            if !fired.contains(&tid_str) {
                fired.push(tid_str);
            }
        }

        for timer in due_orch_timers {
            if !fired.contains(&timer.timer_id) {
                fired.push(timer.timer_id.clone());
            }
            let summary = self.execute_due_orchestrator_timer(&timer, now_ms).await;
            if !matches!(
                summary.outcome,
                crate::scripts::ScriptRunOutcome::Exited {
                    code: crate::scripts::EXIT_CODE_SUCCESS
                }
            ) {
                tracing::warn!(
                    timer_id = %timer.timer_id,
                    outcome = ?summary.outcome,
                    stderr = %summary.stderr_tail,
                    "Due orchestrator timer finished with non-success outcome"
                );
            }
        }

        self.release_post_batch_resources();
        Ok(fired)
    }

    /// Lists all timers persisted in `DurableOrchestrator` (including agent-scheduled `tmr_*` entries).
    #[must_use]
    pub fn list_orchestrator_timers(&self) -> Vec<flm_agent::durable::DurableTimerRecord> {
        match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(orch) => orch.list_timers(),
            Err(poisoned) => poisoned.into_inner().list_timers(),
        }
    }

    /// Persists the live `DurableOrchestrator` timer ledger into `trajectories.redb`.
    ///
    /// # Errors
    /// Returns [`ChatError::Store`] if committing to `redb` fails.
    pub fn persist_durable_orchestrator(&self) -> Result<(), ChatError> {
        let orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        orch.commit_to_ledger_store(&self.inner.runtime_persistence.redb_store)
            .map_err(|details| ChatError::Store { details })
    }

    /// Pauses (`enabled = false`) or resumes (`enabled = true`) an orchestrator timer by string ID
    /// and commits the change to `trajectories.redb`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting to `redb` fails.
    pub fn set_orchestrator_timer_enabled_and_persist(
        &self,
        timer_id: &str,
        enabled: bool,
        now_ms: u64,
    ) -> Result<bool, ChatError> {
        let mut updated = self
            .inner
            .execution_context
            .timer_wheel
            .set_scheduled_task_enabled(timer_id, enabled);
        {
            let mut orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut snap = orch.export_ledger_snapshot();
            if let Some(timer) = snap.scheduled_timers.get_mut(timer_id) {
                let (payload, mut meta) =
                    flm_agent::ScheduledPayload::decode_wire_prompt(&timer.prompt);
                meta.enabled = enabled;
                if enabled {
                    if let Some(ref cron_expr) = meta.cron_expr
                        && timer.fire_at_unix_ms <= now_ms
                    {
                        match flm_agent::tools::CronSchedule::parse(cron_expr) {
                            Ok(cron) => {
                                if let Some(next_ms) = cron.next_fire_after_unix_ms(now_ms) {
                                    timer.fire_at_unix_ms = next_ms;
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    timer_id = %timer.timer_id,
                                    cron_expr = %cron_expr,
                                    error = %err,
                                    "failed to parse cron_expr while resuming orchestrator timer"
                                );
                            }
                        }
                    } else if let Some(interval_ms) = timer.repeat_interval_ms
                        && timer.fire_at_unix_ms <= now_ms
                    {
                        timer.fire_at_unix_ms = now_ms.saturating_add(interval_ms.max(1));
                    }
                    timer.state = flm_agent::durable::DurableTimerState::Armed;
                } else {
                    timer.state = flm_agent::durable::DurableTimerState::Disarmed {
                        reason: "Paused by user".to_owned(),
                    };
                }
                timer.prompt = payload.to_wire_prompt_with_meta(&meta);
                orch.restore_ledger_snapshot(snap);
                drop(orch);
                updated = true;
            }
        }
        if updated {
            let _synced = self
                .inner
                .execution_context
                .timer_wheel
                .sync_from_orchestrator(now_ms);
            self.persist_durable_orchestrator()?;
        }
        Ok(updated)
    }

    /// Removes a timer from both `TimerWheelService` and `DurableOrchestrator` and commits to `trajectories.redb`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting to `redb` fails.
    pub fn remove_orchestrator_timer_and_persist(
        &self,
        timer_id: &str,
        now_ms: u64,
    ) -> Result<Option<flm_agent::durable::DurableTimerRecord>, ChatError> {
        let existing = {
            let orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            orch.list_timers()
                .into_iter()
                .find(|t| t.timer_id == timer_id)
        };
        let removed_wheel = self
            .inner
            .execution_context
            .timer_wheel
            .remove_scheduled_task(timer_id, now_ms);
        {
            let mut orch = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let _cancelled = orch.cancel_task_or_timer(timer_id, now_ms);
            let _deleted = orch.remove_timer(timer_id);
        }
        if existing.is_some() || removed_wheel {
            self.persist_durable_orchestrator()?;
        }
        Ok(existing)
    }

    /// Executes an agent-scheduled orchestrator timer (`tmr_*`) immediately and returns a [`crate::scripts::ScriptRunSummary`].
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] when no timer matches `timer_id`.
    pub async fn run_orchestrator_timer_now(
        &self,
        timer_id: &str,
        now_ms: u64,
    ) -> Result<crate::scripts::ScriptRunSummary, ChatError> {
        let timer = self
            .list_orchestrator_timers()
            .into_iter()
            .find(|t| t.timer_id == timer_id)
            .ok_or_else(|| ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{timer_id}'"),
            })?;
        let started = std::time::Instant::now();
        let mut summary = self.execute_due_orchestrator_timer(&timer, now_ms).await;
        let duration_ms = match u64::try_from(started.elapsed().as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "orchestrator timer run_now duration overflowed u64");
                u64::MAX
            }
        };
        summary.started_at_ms = now_ms;
        summary.duration_ms = duration_ms;
        Ok(summary)
    }
}

/// Initializes a headless background service worker with `0` bytes of model weights and `0`
/// `SlotPool` buffers mapped (`L73.C.3`).
///
/// # Errors
/// Returns [`ChatError`] if the store directory or `ChatApp` cannot be opened.
pub async fn init_headless_background_worker(
    store_dir: impl AsRef<Path>,
    config: FlmConfig,
) -> Result<HeadlessBackgroundWorker, ChatError> {
    HeadlessBackgroundWorker::open(store_dir, config).await
}
