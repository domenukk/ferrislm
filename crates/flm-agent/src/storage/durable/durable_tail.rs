//! Submodule `durable_tail` extracted from `durable.rs` (`L113.B`).

pub(super) use super::*;

impl DurableOrchestrator {
    /// Creates a new empty [`DurableOrchestrator`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a lock-free atomic counter handle tracking the number of scheduled timers.
    #[must_use]
    pub fn armed_timers_count_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        std::sync::Arc::clone(&self.armed_timers_count)
    }

    // =========================================================================
    // 1. Transactional Two-Phase Commit Inbox / Outbox
    // =========================================================================

    /// Durably enqueues an inter-agent or async completion message into the recipient's inbox.
    /// Also checks any armed `OnAnyInboxMessage` timers for `recipient_run_id` and disarms them automatically.
    pub fn enqueue_inbox_message(
        &mut self,
        recipient_run_id: impl Into<String>,
        payload: DurableInboxPayload,
        now_ms: u64,
    ) -> DurableMsgId {
        let recipient_run_id = recipient_run_id.into();
        self.next_msg_seq = self.next_msg_seq.saturating_add(1);
        let msg_id = format!("msg_{:06}", self.next_msg_seq);

        // If this is a non-timer message arriving for recipient_run_id, check liveness watchdogs.
        if !matches!(payload, DurableInboxPayload::TimerFired { .. }) {
            for timer in self.timers.values_mut() {
                if timer.owner_run_id == recipient_run_id
                    && timer.state == DurableTimerState::Armed
                    && timer.cancel_condition == TimerCancelCondition::OnAnyInboxMessage
                {
                    timer.state = DurableTimerState::Disarmed {
                        reason: format!("Auto-disarmed by incoming inbox message {msg_id}"),
                    };
                }
            }
        }

        let entry = DurableInboxEntry {
            msg_id: msg_id.clone(),
            recipient_run_id,
            payload,
            state: InboxDeliveryState::Pending,
            created_at_ms: now_ms,
        };
        self.inbox_log.insert(msg_id.clone(), entry);
        msg_id
    }

    /// Phase 1 of Two-Phase Commit: Claims all `Pending` inbox messages for `recipient_run_id` at the start of `turn_id`.
    ///
    /// If the app crashes before `commit_turn_inbox_messages(turn_id)` is called,
    /// `recover_system_state` automatically rolls these messages back to `Pending`.
    pub fn claim_pending_inbox_messages(
        &mut self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> Vec<DurableInboxEntry> {
        let mut claimed = Vec::new();
        for entry in self.inbox_log.values_mut() {
            if entry.recipient_run_id == recipient_run_id
                && entry.state == InboxDeliveryState::Pending
            {
                entry.state = InboxDeliveryState::ClaimedByTurn {
                    turn_id: turn_id.to_owned(),
                    claimed_at_ms: now_ms,
                };
                claimed.push(entry.clone());
            }
        }
        claimed
    }

    /// Phase 2 of Two-Phase Commit: Marks all messages claimed by `turn_id` as durably committed
    /// into the conversation transcript once the turn finishes or checkpoints its transcript step.
    pub fn commit_turn_inbox_messages(&mut self, turn_id: &str, now_ms: u64) -> usize {
        let mut count = 0;
        for entry in self.inbox_log.values_mut() {
            if let InboxDeliveryState::ClaimedByTurn {
                turn_id: ref claimed_turn,
                ..
            } = entry.state
                && claimed_turn == turn_id
            {
                entry.state = InboxDeliveryState::CommittedInTranscript {
                    turn_id: turn_id.to_owned(),
                    committed_at_ms: now_ms,
                };
                count += 1;
            }
        }
        count
    }

    // =========================================================================
    // 2. Durable Async Task Ledger & Live Tail Streaming
    // =========================================================================

    /// Registers a new background async task before execution begins.
    pub fn register_async_task(&mut self, record: DurableAsyncTaskRecord) {
        let task_id = record.task_id;
        self.async_tasks.insert(task_id, record);
        self.log_buffers
            .entry(task_id)
            .or_insert_with(|| std::sync::Arc::new(crate::log_ring::LogRingBuffer::new()));
    }

    /// Registers a new background async task sharing an existing [`crate::log_ring::LogRingBuffer`].
    pub fn register_async_task_with_ring(
        &mut self,
        record: DurableAsyncTaskRecord,
        ring: std::sync::Arc<crate::log_ring::LogRingBuffer>,
    ) {
        let task_id = record.task_id;
        self.async_tasks.insert(task_id, record);
        self.log_buffers.insert(task_id, ring);
    }

    /// Appends live incremental `stdout`/`stderr` output to a running background task's 64 KiB [`crate::log_ring::LogRingBuffer`].
    ///
    /// # Errors
    /// Returns [`HandleError::UnknownTaskId`] if `task_id` does not match any registered task.
    pub fn append_task_live_output(
        &mut self,
        task_id: &str,
        chunk: &str,
    ) -> Result<u64, HandleError> {
        let parsed_id = AsyncTaskId::parse(task_id).map_err(|_e| HandleError::UnknownTaskId {
            task_id: task_id.to_owned(),
        })?;
        let ring = self
            .log_buffers
            .get(&parsed_id)
            .ok_or_else(|| HandleError::UnknownTaskId {
                task_id: task_id.to_owned(),
            })?;
        Ok(ring.append(chunk))
    }

    /// Reaps all persisted terminal (`Completed`, `Cancelled`, `InterruptedByRestart`) tasks and their
    /// 64 KiB [`crate::log_ring::LogRingBuffer`] allocations, returning the number of reaped records (`L72.F.2`).
    pub fn reap_terminal_async_tasks(&mut self) -> usize {
        let terminal_ids: Vec<AsyncTaskId> = self
            .async_tasks
            .iter()
            .filter_map(|(id, rec)| {
                if matches!(rec.state, DurableAsyncTaskState::Running) {
                    None
                } else {
                    Some(*id)
                }
            })
            .collect();
        let reaped = terminal_ids.len();
        for id in terminal_ids {
            self.async_tasks.remove(&id);
            self.log_buffers.remove(&id);
        }
        reaped
    }

    /// Marks a background task as completed, delivers `AsyncToolCompleted` into the owner's inbox,
    /// and disarms any `OnTaskCompleted(task_id)` watchdog timers.
    pub fn complete_async_task(
        &mut self,
        task_id: &str,
        output_text: String,
        is_error: bool,
        now_ms: u64,
    ) -> Option<DurableMsgId> {
        let (typed_task_id, owner_run_id, tool_name, duration_ms) = {
            let task = self.async_tasks.get_mut(task_id)?;
            let duration_ms = now_ms.saturating_sub(task.started_at_ms);
            task.state = DurableAsyncTaskState::Completed {
                output_text: output_text.clone(),
                is_error,
                completed_at_ms: now_ms,
            };
            (
                task.task_id,
                task.owner_run_id.clone(),
                task.tool_name.clone(),
                duration_ms,
            )
        };

        // Disarm any watchdog timer waiting specifically on this task_id.
        for timer in self.timers.values_mut() {
            if timer.state == DurableTimerState::Armed
                && timer.cancel_condition
                    == (TimerCancelCondition::OnTaskCompleted {
                        target_task_id: typed_task_id,
                    })
            {
                timer.state = DurableTimerState::Disarmed {
                    reason: format!("Target task {typed_task_id} completed at {now_ms}"),
                };
            }
        }

        Some(self.enqueue_inbox_message(
            owner_run_id,
            DurableInboxPayload::AsyncToolCompleted {
                task_id: typed_task_id,
                tool_name,
                duration_ms,
                is_error,
                output_text,
            },
            now_ms,
        ))
    }

    // =========================================================================
    // 3. 16-Token Boundary KV / RNG Generation Checkpoints
    // =========================================================================

    /// Saves a 16-token boundary generation checkpoint (`RadixKvCache` snapshot + `fast_rands` state).
    pub fn save_generation_checkpoint(&mut self, checkpoint: DurableGenerationCheckpoint) {
        self.gen_checkpoints
            .insert(checkpoint.run_id.clone(), checkpoint);
    }

    /// Clears a generation checkpoint once the assistant turn completes normally.
    pub fn clear_generation_checkpoint(&mut self, run_id: &str) {
        self.gen_checkpoints.remove(run_id);
    }

    // =========================================================================
    // 4. Durable Scheduled Timers & Cron Wheel
    // =========================================================================

    /// Schedules a durable timer or cron entry (`#[llm_tool] schedule`).
    pub fn schedule_timer(&mut self, timer: DurableTimerRecord) {
        if timer.state == DurableTimerState::Armed {
            self.armed_timers_count
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        self.timers.insert(timer.timer_id.clone(), timer);
    }

    /// Returns a borrowed reference to the [`DurableTimerState`] for `timer_id` in $O(\log N)$ with **0 heap allocations** (`L72.F.1`).
    #[must_use]
    pub fn timer_state(&self, timer_id: &str) -> Option<&DurableTimerState> {
        self.timers.get(timer_id).map(|t| &t.state)
    }

    /// Returns a snapshot of all durable scheduled timer records.
    #[must_use]
    pub fn list_timers(&self) -> Vec<DurableTimerRecord> {
        self.timers.values().cloned().collect()
    }

    /// Returns the earliest `fire_at_unix_ms` among all `Armed` timers in this orchestrator (`L109.C.1`).
    #[must_use]
    pub fn next_due_at_ms(&self) -> Option<u64> {
        self.timers
            .values()
            .filter(|t| t.state == DurableTimerState::Armed)
            .map(|t| t.fire_at_unix_ms)
            .min()
    }

    /// Permanently removes a scheduled timer record from [`DurableOrchestrator`] (`L73.D.3`, `L73.H.1`).
    pub fn remove_timer(&mut self, timer_id: &str) -> bool {
        self.timers.remove(timer_id).is_some()
    }

    /// Cancels an active background task or disarms a scheduled timer by ID (`#[llm_tool] manage_tasks`).
    pub fn cancel_task_or_timer(&mut self, id: &str, now_ms: u64) -> bool {
        if let Some(task) = self.async_tasks.get_mut(id)
            && matches!(task.state, DurableAsyncTaskState::Running)
        {
            task.state = DurableAsyncTaskState::Cancelled {
                cancelled_at_ms: now_ms,
            };
            return true;
        }
        if let Some(timer) = self.timers.get_mut(id)
            && timer.state == DurableTimerState::Armed
        {
            timer.state = DurableTimerState::Disarmed {
                reason: format!("Cancelled via manage_tasks at {now_ms}"),
            };
            return true;
        }
        false
    }

    // =========================================================================
    // 5. Master Cold-Start Crash Recovery Orchestrator
    // =========================================================================

    /// Executes full cold-start recovery across all durable tables upon application restart (`now_ms`).
    ///
    /// 1. Rolls back any `ClaimedByTurn` inbox messages from interrupted turns back to `Pending`.
    /// 2. Computes deterministic recovery actions for all `Running` async tasks based on `ToolIdempotencyClass`.
    /// 3. Collects all active 16-token `DurableGenerationCheckpoint`s for zero-re-prefill VRAM resumption.
    /// 4. Fires any overdue `Armed` timers immediately into `DurableInboxJournal` with exact `overdue_by_ms`,
    ///    and re-arms future timers with their remaining delay.
    pub fn recover_system_state(&mut self, now_ms: u64) -> ColdStartRecoveryReport {
        let mut report = ColdStartRecoveryReport::default();

        // 1. Roll back uncommitted two-phase commit inbox claims
        for entry in self.inbox_log.values_mut() {
            if matches!(entry.state, InboxDeliveryState::ClaimedByTurn { .. }) {
                entry.state = InboxDeliveryState::Pending;
                report.rolled_back_inbox_messages += 1;
            }
        }

        // 2. Recover in-flight async tasks by idempotency class
        let mut interrupted_notices = Vec::new();
        for task in self.async_tasks.values_mut() {
            if matches!(task.state, DurableAsyncTaskState::Running) {
                match task.idempotency {
                    ToolIdempotencyClass::IdempotentRetryable => {
                        report.task_recovery_actions.push(
                            AsyncTaskRecoveryAction::ReExecuteCleanly {
                                task_id: task.task_id,
                                tool_name: task.tool_name.clone(),
                                args_json: task.args_json.clone(),
                            },
                        );
                    }
                    ToolIdempotencyClass::MutatingWithVfsSnapshot => {
                        let snap_id = task
                            .pre_edit_vfs_snapshot_id
                            .clone()
                            .unwrap_or_else(|| "root_snap".to_owned());
                        report.task_recovery_actions.push(
                            AsyncTaskRecoveryAction::RollbackVfsAndReExecute {
                                task_id: task.task_id,
                                tool_name: task.tool_name.clone(),
                                args_json: task.args_json.clone(),
                                vfs_snapshot_id: snap_id,
                            },
                        );
                    }
                    ToolIdempotencyClass::SubagentExecution => {
                        let sub_id = task
                            .child_subagent_run_id
                            .clone()
                            .unwrap_or_else(|| format!("sub_{}", task.task_id));
                        report.task_recovery_actions.push(
                            AsyncTaskRecoveryAction::ReAttachSubagentRun {
                                task_id: task.task_id,
                                subagent_run_id: sub_id,
                            },
                        );
                    }
                    ToolIdempotencyClass::ExternalSideEffect => {
                        task.state = DurableAsyncTaskState::InterruptedByRestart {
                            interrupted_at_ms: now_ms,
                        };
                        let reason = format!(
                            "Task '{}' ({}) was in-flight during application restart and has ExternalSideEffect idempotency; verify external state before retrying.",
                            task.task_id, task.tool_name
                        );
                        report.task_recovery_actions.push(
                            AsyncTaskRecoveryAction::DeliverInterruptedNotice {
                                task_id: task.task_id,
                                owner_run_id: task.owner_run_id.clone(),
                                reason: reason.clone(),
                            },
                        );
                        interrupted_notices.push((
                            task.owner_run_id.clone(),
                            task.task_id,
                            task.tool_name.clone(),
                            reason,
                        ));
                    }
                }
            }
        }

        for (owner_run_id, task_id, tool_name, reason) in interrupted_notices {
            self.enqueue_inbox_message(
                owner_run_id,
                DurableInboxPayload::AsyncToolInterrupted {
                    task_id,
                    tool_name,
                    reason,
                },
                now_ms,
            );
        }

        // 3. Collect mid-generation checkpoints for zero-re-prefill resumption
        for checkpoint in self.gen_checkpoints.values() {
            report.generation_resumptions.push(checkpoint.clone());
        }

        // 4. Recover timers (fire overdue immediately, re-arm future)
        let mut timers_to_fire = Vec::new();
        for timer in self.timers.values_mut() {
            if timer.state == DurableTimerState::Armed {
                let payload = ScheduledPayload::from_wire_prompt(&timer.prompt);
                if timer.owner_run_id == "scheduled_scripts"
                    || matches!(
                        payload,
                        ScheduledPayload::PythonScript { .. }
                            | ScheduledPayload::WorkspaceScript { .. }
                    )
                {
                    continue;
                }
                let parsed_timer_id = TimerId::parse(&timer.timer_id).unwrap_or_else(|err| {
                    tracing::warn!(timer_id = %timer.timer_id, error = %err, "Invalid durable timer_id; substituting seq 0");
                    TimerId::from_seq(0)
                });
                if now_ms >= timer.fire_at_unix_ms {
                    let overdue_by_ms = now_ms.saturating_sub(timer.fire_at_unix_ms);
                    timers_to_fire.push((
                        parsed_timer_id,
                        timer.owner_run_id.clone(),
                        timer.prompt.clone(),
                        timer.fire_at_unix_ms,
                        overdue_by_ms,
                        timer.repeat_interval_ms,
                    ));
                    if let Some(interval) = timer.repeat_interval_ms {
                        timer.fire_at_unix_ms = now_ms.saturating_add(interval);
                    } else {
                        timer.state = DurableTimerState::Fired {
                            fired_at_ms: now_ms,
                        };
                    }
                } else {
                    let remaining_ms = timer.fire_at_unix_ms.saturating_sub(now_ms);
                    report
                        .rearmed_future_timers
                        .push((parsed_timer_id, remaining_ms));
                }
            }
        }

        for (timer_id, owner_run_id, prompt, scheduled_at_ms, overdue_by_ms, _repeat) in
            timers_to_fire
        {
            report.fired_overdue_timers.push(timer_id);
            self.enqueue_inbox_message(
                owner_run_id,
                DurableInboxPayload::TimerFired {
                    timer_id,
                    prompt,
                    scheduled_at_ms,
                    fired_at_ms: now_ms,
                    overdue_by_ms,
                },
                now_ms,
            );
        }

        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_two_phase_commit_inbox_rolls_back_on_crash() {
        let mut orch = DurableOrchestrator::new();

        let msg_id = orch.enqueue_inbox_message(
            "parent_run_01",
            DurableInboxPayload::SubagentReport {
                subagent_run_id: "sub_01".to_owned(),
                role: "Security Auditor".to_owned(),
                model_id: "edge0-8b".to_owned(),
                is_final: true,
                content: "Found 0 vulnerabilities in BoxVfs.".to_owned(),
            },
            1_000,
        );

        let claimed = orch.claim_pending_inbox_messages("parent_run_01", "turn_05", 1_050);
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].msg_id, msg_id);

        let second_claim = orch.claim_pending_inbox_messages("parent_run_01", "turn_05", 1_060);
        assert_eq!(second_claim.len(), 0);

        let recovery_report = orch.recover_system_state(2_000);
        assert_eq!(recovery_report.rolled_back_inbox_messages, 1);

        let reclaimed = orch.claim_pending_inbox_messages("parent_run_01", "turn_05_retry", 2_010);
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].msg_id, msg_id);

        let committed = orch.commit_turn_inbox_messages("turn_05_retry", 2_100);
        assert_eq!(committed, 1);

        let post_commit_recovery = orch.recover_system_state(3_000);
        assert_eq!(post_commit_recovery.rolled_back_inbox_messages, 0);
    }

    #[test]
    fn test_idempotency_aware_async_task_recovery_on_restart() {
        let mut orch = DurableOrchestrator::new();
        let task_wiki = AsyncTaskId::parse("task_0001").expect("valid task_id");
        let task_edit = AsyncTaskId::parse("task_0002").expect("valid task_id");
        let task_sub = AsyncTaskId::parse("task_0003").expect("valid task_id");
        let task_post = AsyncTaskId::parse("task_0004").expect("valid task_id");

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_wiki,
            owner_run_id: "run_main".to_owned(),
            tool_name: "wikipedia".to_owned(),
            kind: AsyncTaskKind::default(),
            args_json: r#"{"action":"summary","title":"WebGPU"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::IdempotentRetryable,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            workspace_context: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_000,
        });

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_edit,
            owner_run_id: "run_main".to_owned(),
            tool_name: "edit_file".to_owned(),
            kind: AsyncTaskKind::default(),
            args_json: r#"{"path":"src/lib.rs"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::MutatingWithVfsSnapshot,
            pre_edit_vfs_snapshot_id: Some("vfs_snap_42".to_owned()),
            child_subagent_run_id: None,
            workspace_context: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_010,
        });

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_sub,
            owner_run_id: "run_main".to_owned(),
            tool_name: "spawn_subagent".to_owned(),
            kind: AsyncTaskKind::default(),
            args_json: r#"{"role":"Kernel Tester"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::SubagentExecution,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: Some("run_sub_99".to_owned()),
            workspace_context: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_020,
        });

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_post,
            owner_run_id: "run_main".to_owned(),
            tool_name: "http_request".to_owned(),
            kind: AsyncTaskKind::default(),
            args_json: r#"{"method":"POST","url":"https://api.example.com/deploy"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::ExternalSideEffect,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            workspace_context: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_030,
        });

        let report = orch.recover_system_state(5_000);
        assert_eq!(report.task_recovery_actions.len(), 4);

        assert!(report.task_recovery_actions.contains(
            &AsyncTaskRecoveryAction::ReExecuteCleanly {
                task_id: task_wiki,
                tool_name: "wikipedia".to_owned(),
                args_json: r#"{"action":"summary","title":"WebGPU"}"#.to_owned(),
            }
        ));
        assert!(report.task_recovery_actions.contains(
            &AsyncTaskRecoveryAction::RollbackVfsAndReExecute {
                task_id: task_edit,
                tool_name: "edit_file".to_owned(),
                args_json: r#"{"path":"src/lib.rs"}"#.to_owned(),
                vfs_snapshot_id: "vfs_snap_42".to_owned(),
            }
        ));
        assert!(report.task_recovery_actions.contains(
            &AsyncTaskRecoveryAction::ReAttachSubagentRun {
                task_id: task_sub,
                subagent_run_id: "run_sub_99".to_owned(),
            }
        ));

        let inbox_msgs = orch.claim_pending_inbox_messages("run_main", "turn_recovery", 5_010);
        assert_eq!(inbox_msgs.len(), 1);
        assert!(matches!(
            inbox_msgs[0].payload,
            DurableInboxPayload::AsyncToolInterrupted { ref task_id, .. } if *task_id == task_post
        ));
    }

    #[test]
    fn test_16_token_generation_checkpoint_and_overdue_timer_recovery() {
        let mut orch = DurableOrchestrator::new();
        let tmr_overdue = TimerId::parse("tmr_0001").expect("valid timer_id");
        let tmr_future = TimerId::parse("tmr_0002").expect("valid timer_id");

        orch.save_generation_checkpoint(DurableGenerationCheckpoint {
            run_id: "run_35b_01".to_owned(),
            trajectory_id: "traj_main".to_owned(),
            turn_index: 3,
            model_id: "edge0-35b".to_owned(),
            committed_token_count: 336,
            partial_assistant_text: "Here is the WebGPU subgroup shader optimization:\n```wgsl\n"
                .to_owned(),
            partial_thinking_text: "Checking subgroupShuffleXor mask...".to_owned(),
            radix_kv_snapshot_id: "kv_snap_block_21".to_owned(),
            rng_seed_state: 0xDEAD_BEEF_CAFE_BABE,
            partial_token_ids: Vec::new(),
            checkpointed_at_ms: 10_000,
        });

        orch.schedule_timer(DurableTimerRecord {
            timer_id: tmr_overdue.to_string(),
            owner_run_id: "run_35b_01".to_owned(),
            fire_at_unix_ms: 12_000,
            repeat_interval_ms: None,
            prompt: "Check Cuttlefish test status".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: true,
            state: DurableTimerState::Armed,
        });

        orch.schedule_timer(DurableTimerRecord {
            timer_id: tmr_future.to_string(),
            owner_run_id: "run_35b_01".to_owned(),
            fire_at_unix_ms: 20_000,
            repeat_interval_ms: None,
            prompt: "Remind user in 10s".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

        let report = orch.recover_system_state(15_000);

        assert_eq!(report.generation_resumptions.len(), 1);
        assert_eq!(report.generation_resumptions[0].committed_token_count, 336);
        assert_eq!(
            report.generation_resumptions[0].radix_kv_snapshot_id,
            "kv_snap_block_21"
        );

        assert_eq!(report.fired_overdue_timers, vec![tmr_overdue]);
        assert_eq!(report.rearmed_future_timers, vec![(tmr_future, 5_000)]);

        let inbox = orch.claim_pending_inbox_messages("run_35b_01", "turn_04", 15_010);
        assert_eq!(inbox.len(), 1);
        assert!(matches!(
            inbox[0].payload,
            DurableInboxPayload::TimerFired {
                ref timer_id,
                overdue_by_ms: 3_000,
                ..
            } if *timer_id == tmr_overdue
        ));
    }

    #[test]
    fn test_liveness_watchdog_timer_auto_disarms_on_inbox_message() {
        let mut orch = DurableOrchestrator::new();

        orch.schedule_timer(DurableTimerRecord {
            timer_id: "tmr_0003".to_owned(),
            owner_run_id: "run_parent".to_owned(),
            fire_at_unix_ms: 60_000,
            repeat_interval_ms: None,
            prompt: "Subagents timed out; inspect status".to_owned(),
            cancel_condition: TimerCancelCondition::OnAnyInboxMessage,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

        orch.enqueue_inbox_message(
            "run_parent",
            DurableInboxPayload::SubagentReport {
                subagent_run_id: "sub_fast_8b".to_owned(),
                role: "File Scanner".to_owned(),
                model_id: "edge0-8b".to_owned(),
                is_final: true,
                content: "Found 12 matching files.".to_owned(),
            },
            12_000,
        );

        let timer = orch.timers.get("tmr_0003").unwrap();
        assert!(matches!(timer.state, DurableTimerState::Disarmed { .. }));
    }

    mod handle_parsing {
        use std::{mem::size_of, str::FromStr};

        use super::*;

        #[test]
        fn test_niche_layout_and_copy_semantics() {
            assert_eq!(size_of::<CompactId>(), 23);
            assert_eq!(size_of::<AsyncTaskId>(), 23);
            assert_eq!(size_of::<SubagentRunId>(), 23);
            assert_eq!(size_of::<TimerId>(), 23);
            assert_eq!(size_of::<QuestionId>(), 23);
            assert_eq!(size_of::<IntentId>(), 23);
            assert_eq!(size_of::<SubscriptionId>(), 23);
            assert_eq!(size_of::<AsyncHandle>(), 24);
            assert_eq!(size_of::<Option<AsyncHandle>>(), 24);

            let h1 = AsyncHandle::from_str("sub_018f3a9b4c2d7e10").expect("parse subagent");
            let h2 = h1; // Copy without clone
            assert_eq!(h1, h2);
            assert_eq!(h2.to_string(), "sub_018f3a9b4c2d7e10");
        }

        #[test]
        fn test_all_six_domain_prefixes_round_trip() {
            let cases = [
                "task_0001",
                "sub_018f3a9b4c2d7e10",
                "tmr_deadbeef",
                "qst_a1b2c3",
                "int_00ff",
                "evt_99aa",
            ];
            for raw in cases {
                let handle = AsyncHandle::from_str(raw).expect("valid handle");
                assert_eq!(handle.as_str(), raw);
                assert_eq!(handle.to_string(), raw);
                let json = serde_json::to_string(&handle).expect("serialize");
                assert_eq!(json, format!("\"{raw}\""));
                let de: AsyncHandle = serde_json::from_str(&json).expect("deserialize");
                assert_eq!(de, handle);
            }
        }
    }
}
