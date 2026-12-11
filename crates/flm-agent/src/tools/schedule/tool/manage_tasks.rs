//! Strongly-typed `manage_tasks` output DTOs and `AsyncToolRuntime` query/cancel operations.

use super::{AsyncHandle, AsyncToolRuntime, DurableTimerState, SubscriptionId, TaskSummary};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub(super) enum ManageTasksSubagentState {
    Status(String),
    Task(crate::durable::DurableAsyncTaskState),
}

#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksSubagentTaskStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: AsyncHandle,
    pub(super) task_id: crate::durable::AsyncTaskId,
    pub(super) task_kind: crate::tools::schedule::manage::AsyncTaskKind,
    pub(super) state: ManageTasksSubagentState,
    pub(super) summary: TaskSummary,
    pub(super) subagent_summary: Option<crate::activity_snapshot::SubagentRunSummary>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksSubagentSummaryStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: AsyncHandle,
    pub(super) state: String,
    pub(super) subagent_summary: crate::activity_snapshot::SubagentRunSummary,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksTaskStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: AsyncHandle,
    pub(super) task_id: crate::durable::AsyncTaskId,
    pub(super) task_kind: crate::tools::schedule::manage::AsyncTaskKind,
    pub(super) state: crate::durable::DurableAsyncTaskState,
    pub(super) summary: TaskSummary,
}

#[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksDetachedDaemonStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: AsyncHandle,
    pub(super) state: &'static str,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksTimerStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: String,
    pub(super) state: DurableTimerState,
    pub(super) fire_at_unix_ms: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct ManageTasksSubscriptionStatusOutput {
    pub(super) kind: &'static str,
    pub(super) id: SubscriptionId,
    pub(super) topic: String,
    pub(super) filter_expr: Option<String>,
    pub(super) state: &'static str,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct ManageTasksLogsOutput {
    pub(super) id: AsyncHandle,
    pub(super) logs: String,
    pub(super) total_output_bytes: u64,
    pub(super) completeness: crate::tools::schedule::manage::OutputWindowCompleteness,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct ManageTasksSendInputOutput {
    pub(super) id: AsyncHandle,
    pub(super) sent: bool,
    pub(super) delivery_mode: crate::tools::schedule::manage::SteeringDeliveryMode,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct ManageTasksSubscribeOutput {
    pub(super) subscription_id: SubscriptionId,
    pub(super) topic: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct ManageTasksCancelOutput {
    pub(super) id: AsyncHandle,
    pub(super) cancelled: bool,
    pub(super) cascade: crate::tools::schedule::manage::CancellationScope,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reason: Option<crate::tools::schedule::summary::CancellationReason>,
}

#[derive(Debug, Clone)]
struct RuntimeEventSubscriptionEntry {
    owner_run_id: String,
    spec: crate::tools::schedule::manage::EventSubscriptionSpec,
    active: bool,
}

static RUNTIME_EVENT_SUBSCRIPTIONS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::BTreeMap<SubscriptionId, RuntimeEventSubscriptionEntry>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));

type TaskCancelMeta = (
    crate::tools::schedule::manage::CancellationScope,
    Option<crate::tools::schedule::summary::CancellationReason>,
);

static TASK_CANCELLATION_METADATA: std::sync::LazyLock<
    std::sync::Mutex<std::collections::BTreeMap<crate::durable::AsyncTaskId, TaskCancelMeta>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));

impl AsyncToolRuntime {
    /// Allocates a monotonic [`SubscriptionId`] and registers `spec` in the runtime and durable ledger (`L126.B.1`, `L126.D.1`).
    #[must_use]
    pub fn register_event_subscription(
        &self,
        spec: &crate::tools::schedule::manage::EventSubscriptionSpec,
    ) -> SubscriptionId {
        self.register_event_subscription_for_run(
            crate::delivery_guard::DEFAULT_EXECUTION_CONTEXT_RUN_ID,
            spec,
            crate::types::UnixTimestampMs::now().as_u64(),
        )
    }

    /// Registers `spec` for `owner_run_id` at `now_ms`, persisting the [`crate::durable_ledger::DurableSubscriptionRecord`]
    /// in the connected [`crate::durable::DurableOrchestrator`] and returning the allocated [`SubscriptionId`] (`L126.D.1`).
    #[must_use]
    pub fn register_event_subscription_for_run(
        &self,
        owner_run_id: &str,
        spec: &crate::tools::schedule::manage::EventSubscriptionSpec,
        now_ms: u64,
    ) -> SubscriptionId {
        static SUB_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let next = SUB_SEQ
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            .saturating_add(1);
        let sub_id = SubscriptionId::from_seq(next);
        {
            let mut guard = match RUNTIME_EVENT_SUBSCRIPTIONS.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.insert(
                sub_id,
                RuntimeEventSubscriptionEntry {
                    owner_run_id: owner_run_id.to_owned(),
                    spec: spec.clone(),
                    active: true,
                },
            );
        }
        {
            let mut orch = match self.inbox.orchestrator().lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            orch.record_subscription(crate::durable_ledger::DurableSubscriptionRecord {
                subscription_id: sub_id.to_string(),
                subscriber_run_id: owner_run_id.to_owned(),
                topic: spec.topic.clone(),
                created_at_ms: now_ms,
            });
        }
        sub_id
    }

    /// Returns the registered [`crate::tools::schedule::manage::EventSubscriptionSpec`] for `id` if active (`L126.D.1`).
    #[must_use]
    pub fn get_event_subscription(
        &self,
        id: SubscriptionId,
    ) -> Option<crate::tools::schedule::manage::EventSubscriptionSpec> {
        let guard = match RUNTIME_EVENT_SUBSCRIPTIONS.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .get(&id)
            .filter(|entry| entry.active)
            .map(|entry| entry.spec.clone())
    }

    /// Lists all active event subscriptions registered with the runtime (`L126.D.1`).
    #[must_use]
    pub fn list_event_subscriptions(
        &self,
    ) -> Vec<(
        SubscriptionId,
        crate::tools::schedule::manage::EventSubscriptionSpec,
    )> {
        let guard = match RUNTIME_EVENT_SUBSCRIPTIONS.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .iter()
            .filter(|(_, entry)| entry.active)
            .map(|(id, entry)| (*id, entry.spec.clone()))
            .collect()
    }

    /// Cancels an active event subscription by `id` (`L126.D.1`).
    #[must_use]
    pub fn cancel_event_subscription(&self, id: SubscriptionId) -> bool {
        let was_active = {
            let mut guard = match RUNTIME_EVENT_SUBSCRIPTIONS.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(entry) = guard.get_mut(&id) {
                let prev = entry.active;
                entry.active = false;
                prev
            } else {
                false
            }
        };
        let removed_orch = match self.inbox.orchestrator().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
        .remove_subscription(id.as_str())
        .is_some();
        was_active || removed_orch
    }

    /// Evaluates all active event subscriptions matching `topic` and optional `filter_expr`,
    /// delivering [`crate::inbox::AgentInboxMessage::EventSubscriptionTriggered`] wakeups into the
    /// subscriber run's [`crate::inbox::AgentInbox`] (`L126.D.1`).
    pub fn trigger_event_subscriptions(
        &self,
        topic: &str,
        payload: &str,
        now_ms: u64,
    ) -> Vec<SubscriptionId> {
        let matches: Vec<(SubscriptionId, String, String)> = {
            let guard = match RUNTIME_EVENT_SUBSCRIPTIONS.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard
                .iter()
                .filter(|(_, entry)| {
                    entry.active
                        && entry.spec.topic == topic
                        && entry
                            .spec
                            .filter_expr
                            .as_deref()
                            .is_none_or(|flt| payload.contains(flt))
                })
                .map(|(id, entry)| (*id, entry.owner_run_id.clone(), entry.spec.topic.clone()))
                .collect()
        };
        let mut triggered = Vec::with_capacity(matches.len());
        for (sub_id, owner_run_id, matched_topic) in matches {
            let _msg_id = self.inbox.deliver_event_subscription_trigger(
                &owner_run_id,
                sub_id,
                matched_topic,
                payload.to_owned(),
                now_ms,
            );
            triggered.push(sub_id);
        }
        triggered
    }

    /// Cancels `task_id` respecting `cascade` (`CascadeDescendants` vs `TargetOnly`) and records
    /// `reason` in the task's log buffer and cancellation metadata (`L126.D.1`).
    #[must_use]
    pub fn cancel_task_with_scope_and_reason(
        &self,
        task_id: &str,
        cascade: crate::tools::schedule::manage::CancellationScope,
        reason: Option<&crate::tools::schedule::summary::CancellationReason>,
        now_ms: u64,
    ) -> bool {
        let (resolved_key, child_keys) = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let matched_key = guard.task_records.iter().find_map(|(k, rec)| {
                if k.as_str() == task_id || rec.child_subagent_run_id.as_deref() == Some(task_id) {
                    Some(*k)
                } else {
                    None
                }
            });
            let Some(key) = matched_key else {
                return false;
            };
            if let Some(r) = reason {
                let note = format!("[cancelled ({cascade:?}): {}]\n", r.0);
                if let Some(ring) = guard.log_buffers.get(&key) {
                    let written = ring.append(&note);
                    tracing::trace!(
                        task_id = %key,
                        written,
                        "appended cancellation note to task log buffer"
                    );
                }
                if let Some(rec) = guard.task_records.get_mut(&key) {
                    rec.live_output_tail.push_str(&note);
                }
            }
            let children: Vec<crate::durable::AsyncTaskId> = if matches!(
                cascade,
                crate::tools::schedule::manage::CancellationScope::CascadeDescendants
            ) {
                guard
                    .task_records
                    .values()
                    .filter(|rec| rec.parent() == Some(key))
                    .map(|rec| rec.task_id)
                    .collect()
            } else {
                Vec::new()
            };
            (key, children)
        };

        {
            let mut meta = match TASK_CANCELLATION_METADATA.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            meta.insert(resolved_key, (cascade, reason.cloned()));
        }

        if matches!(
            cascade,
            crate::tools::schedule::manage::CancellationScope::CascadeDescendants
        ) {
            let self_ok = self.cancel_task(resolved_key.as_str(), now_ms);
            for child_key in child_keys {
                let _child_ok = self.cancel_task_with_scope_and_reason(
                    child_key.as_str(),
                    cascade,
                    reason,
                    now_ms,
                );
            }
            self_ok
        } else {
            self.cancel_single_task_only(resolved_key, reason, now_ms)
        }
    }

    /// Convenience wrapper around [`Self::cancel_task_with_scope_and_reason`] (`L126.D.1`).
    #[must_use]
    pub fn cancel_task_with_scope(
        &self,
        task_id: &str,
        cascade: crate::tools::schedule::manage::CancellationScope,
        reason: Option<crate::tools::schedule::summary::CancellationReason>,
        now_ms: u64,
    ) -> bool {
        let owned_reason = reason.map(|r| crate::tools::schedule::summary::CancellationReason(r.0));
        self.cancel_task_with_scope_and_reason(task_id, cascade, owned_reason.as_ref(), now_ms)
    }

    /// Returns the recorded `(CancellationScope, Option<CancellationReason>)` for `task_id`, if cancelled via `manage_tasks` (`L126.D.1`).
    #[must_use]
    pub fn task_cancellation_metadata(
        &self,
        task_id: &str,
    ) -> Option<(
        crate::tools::schedule::manage::CancellationScope,
        Option<crate::tools::schedule::summary::CancellationReason>,
    )> {
        let key = {
            let guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.task_records.iter().find_map(|(k, rec)| {
                if k.as_str() == task_id || rec.child_subagent_run_id.as_deref() == Some(task_id) {
                    Some(*k)
                } else {
                    None
                }
            })?
        };
        let meta = match TASK_CANCELLATION_METADATA.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        meta.get(&key).cloned()
    }

    fn cancel_single_task_only(
        &self,
        key: crate::durable::AsyncTaskId,
        reason: Option<&crate::tools::schedule::summary::CancellationReason>,
        now_ms: u64,
    ) -> bool {
        let (token_opt, proc_group_opt, guard_info) = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let rec_meta = if let Some(rec) = guard.task_records.get_mut(&key)
                && matches!(rec.state, crate::durable::DurableAsyncTaskState::Running)
            {
                rec.state = crate::durable::DurableAsyncTaskState::Cancelled {
                    cancelled_at_ms: now_ms,
                };
                Some((rec.owner_run_id.clone(), rec.tool_name.clone()))
            } else {
                None
            };
            let info = rec_meta.map(|(owner_run_id, tool_name)| {
                let committed = guard
                    .committed_flags
                    .entry(key)
                    .or_insert_with(|| {
                        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))
                    })
                    .clone();
                (owner_run_id, tool_name, committed)
            });
            guard.active_nested_tools.remove(&key);
            (
                guard.cancel_tokens.remove(&key),
                guard.process_groups.remove(&key),
                info,
            )
        };

        if let Some(pg) = proc_group_opt {
            let _terminated = pg.terminate_group();
        }

        let orch_cancelled = match self.inbox.orchestrator().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
        .cancel_task_or_timer(key.as_str(), now_ms);

        if let Some(token) = token_opt.as_ref() {
            token.cancel();
        }

        if let Some((owner_run_id, tool_name, committed)) = guard_info {
            let by = match reason {
                Some(r) if r.0.to_ascii_lowercase().contains("parent") => {
                    crate::delivery_guard::CancellationReason::ParentAborted
                }
                Some(r) if r.0.to_ascii_lowercase().contains("lease") => {
                    crate::delivery_guard::CancellationReason::LeaseExpired
                }
                _ => crate::delivery_guard::CancellationReason::ExplicitCancel,
            };
            let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
                self.inbox.clone(),
                owner_run_id,
                AsyncHandle::Task(key),
                tool_name,
                committed,
            );
            let _receipt = delivery_guard.complete(
                crate::delivery_guard::TerminalOutcome::Cancelled { by },
                crate::types::UnixTimestampMs::from_raw(now_ms),
            );
            true
        } else {
            token_opt.is_some() || orch_cancelled
        }
    }
}
