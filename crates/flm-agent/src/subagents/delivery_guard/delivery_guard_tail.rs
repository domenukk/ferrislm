//! Submodule `delivery_guard_tail` extracted from `delivery_guard.rs` (`L113.B`).

pub(super) use super::*;
use crate::mailbox::SteerMode;

/// Terminal outcome committed through [`TerminalDeliveryGuard::complete`] (`L72.B.5`, `L72.B.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TerminalOutcome {
    /// Handle completed normally with output payload.
    Completed {
        /// Serialized output or completion summary.
        output: String,
    },
    /// Handle terminated with an execution error.
    Failed {
        /// Error detail.
        error: String,
    },
    /// Timer fired normally at its scheduled deadline.
    TimerFired {
        /// Timer prompt text.
        prompt: String,
        /// Scheduled fire timestamp (ms).
        scheduled_at_ms: u64,
        /// Actual fire timestamp (ms).
        fired_at_ms: u64,
        /// Overdue milliseconds.
        overdue_by_ms: u64,
    },
    /// Handle was cancelled or its future dropped/panicked (`L72.B.5`).
    Cancelled {
        /// Cancellation cause.
        by: CancellationReason,
    },
    /// Renewable `TaskLease` expired without heartbeat renewal (`L72.B.6`).
    LeaseExpired {
        /// Timestamp (ms) when the lease was reaped.
        expired_at_ms: u64,
        /// Configured maximum wall-clock duration (ms).
        max_wall_clock_ms: u64,
    },
    /// Subagent completed with a structured [`SubagentCompletedEvent`] handoff (`L80.I.2`).
    SubagentCompleted {
        /// Full structured subagent completion report.
        event: Box<SubagentCompletedEvent>,
    },
}

/// Proof receipt returned by consuming [`TerminalDeliveryGuard::complete`] (`L72.B.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct DeliveredReceipt {
    /// Terminal handle that was settled.
    pub handle: AsyncHandle,
    /// Durable message identifier delivered into [`AgentInbox`].
    pub msg_id: DurableMsgId,
}

/// Non-`Clone` consuming RAII guard wrapping every spawned task, subagent, and timer (`L72.B.5`).
///
/// Calling [`Self::complete`] consumes `self` via [`ManuallyDrop`] and delivers the terminal
/// [`AgentInboxMessage`] exactly once. If the wrapped future is cancelled, aborted, or panics,
/// [`Drop::drop`] **unconditionally** commits `TerminalOutcome::Cancelled { by: FutureDroppedOrCancelled }`
/// and delivers the terminal [`AgentInboxMessage`] to `RunInboxSlot`, preventing silent-cancellation stalls.
#[must_use]
pub struct TerminalDeliveryGuard {
    inbox: AgentInbox,
    owner_run_id: String,
    handle: AsyncHandle,
    label: String,
    committed: Arc<AtomicBool>,
}

impl std::fmt::Debug for TerminalDeliveryGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TerminalDeliveryGuard")
            .field("owner_run_id", &self.owner_run_id)
            .field("handle", &self.handle)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl TerminalDeliveryGuard {
    /// Creates a new [`TerminalDeliveryGuard`] sharing `committed` with its registration table
    /// so explicit cancellation and `Drop` coordinate idempotently.
    pub fn new(
        inbox: AgentInbox,
        owner_run_id: impl Into<String>,
        handle: AsyncHandle,
        label: impl Into<String>,
        committed: Arc<AtomicBool>,
    ) -> Self {
        Self {
            inbox,
            owner_run_id: owner_run_id.into(),
            handle,
            label: label.into(),
            committed,
        }
    }

    /// Consumes `self` via [`ManuallyDrop`] and delivers `outcome` into [`AgentInbox`] (`L72.B.5`).
    pub fn complete(self, outcome: TerminalOutcome, now: UnixTimestampMs) -> DeliveredReceipt {
        let manual = ManuallyDrop::new(self);
        let msg_id = manual.commit_internal(outcome, now.as_u64());
        let handle = manual.handle;
        DeliveredReceipt { handle, msg_id }
    }

    pub(super) fn commit_internal(&self, outcome: TerminalOutcome, now_ms: u64) -> DurableMsgId {
        if self
            .committed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return "msg_already_committed".to_owned();
        }
        let message = build_terminal_inbox_message(
            self.handle,
            &self.owner_run_id,
            &self.label,
            outcome,
            now_ms,
        );
        self.inbox
            .deliver_terminal_handle(&self.owner_run_id, self.handle, message, now_ms)
    }
}

impl Drop for TerminalDeliveryGuard {
    fn drop(&mut self) {
        let _msg_id = self.commit_internal(
            TerminalOutcome::Cancelled {
                by: CancellationReason::FutureDroppedOrCancelled,
            },
            0,
        );
    }
}

/// Converts a [`TerminalOutcome`] for `handle` into its canonical [`AgentInboxMessage`].
#[must_use]
pub fn build_terminal_inbox_message(
    handle: AsyncHandle,
    owner_run_id: &str,
    label: &str,
    outcome: TerminalOutcome,
    now_ms: u64,
) -> AgentInboxMessage {
    match (handle, outcome) {
        (AsyncHandle::Task(task_id), sou) => {
            let (is_error, output_text) = match sou {
                TerminalOutcome::Completed { output }
                | TerminalOutcome::TimerFired { prompt: output, .. } => (false, output),
                TerminalOutcome::SubagentCompleted { event } => (
                    event.status != SubagentOutcomeStatus::Completed,
                    event.summary,
                ),
                TerminalOutcome::Failed { error } => (true, error),
                TerminalOutcome::Cancelled { by } => {
                    (true, format!("Task '{task_id}' cancelled ({by:?})"))
                }
                TerminalOutcome::LeaseExpired {
                    expired_at_ms,
                    max_wall_clock_ms,
                } => (
                    true,
                    format!(
                        "Task '{task_id}' LeaseExpired at {expired_at_ms}ms (max_wall_clock={max_wall_clock_ms}ms)"
                    ),
                ),
            };
            AgentInboxMessage::AsyncToolCompleted {
                task_id,
                tool_name: label.to_owned(),
                duration_ms: 0,
                is_error,
                output_text,
            }
        }
        (AsyncHandle::Subagent(_), TerminalOutcome::SubagentCompleted { event }) => {
            AgentInboxMessage::SubagentReported {
                subagent_run_id: event.subagent_id.clone(),
                role: event.role.clone(),
                status: event.status,
                summary: event.summary.clone(),
                report: event,
            }
        }
        (AsyncHandle::Subagent(sub_id), sou) => {
            let (status, summary) = match sou {
                TerminalOutcome::Completed { output }
                | TerminalOutcome::TimerFired { prompt: output, .. } => {
                    (SubagentOutcomeStatus::Completed, output)
                }
                TerminalOutcome::SubagentCompleted { event } => (event.status, event.summary),
                TerminalOutcome::Failed { error } => (SubagentOutcomeStatus::Failed, error),
                TerminalOutcome::Cancelled { by } => (
                    SubagentOutcomeStatus::CancelledByUser,
                    format!("Subagent '{sub_id}' terminated ({by:?})"),
                ),
                TerminalOutcome::LeaseExpired {
                    expired_at_ms,
                    max_wall_clock_ms,
                } => (
                    SubagentOutcomeStatus::Failed,
                    format!(
                        "Subagent '{sub_id}' LeaseExpired at {expired_at_ms}ms (max_wall_clock={max_wall_clock_ms}ms)"
                    ),
                ),
            };
            let report = Box::new(SubagentCompletedEvent {
                subagent_id: sub_id.to_string(),
                parent_run_id: owner_run_id.to_owned(),
                role: label.to_owned(),
                status,
                summary: summary.clone(),
                key_findings: Vec::new(),
                modified_files: Vec::new(),
                artifacts: Vec::new(),
                final_taint: crate::taint::TurnTaint::Trusted,
            });
            AgentInboxMessage::SubagentReported {
                subagent_run_id: sub_id.to_string(),
                role: label.to_owned(),
                status,
                summary,
                report,
            }
        }
        (
            AsyncHandle::Timer(timer_id),
            TerminalOutcome::TimerFired {
                prompt,
                scheduled_at_ms,
                fired_at_ms,
                overdue_by_ms,
            },
        ) => AgentInboxMessage::TimerFired {
            timer_id,
            prompt,
            scheduled_at_ms,
            fired_at_ms,
            overdue_by_ms,
        },
        (AsyncHandle::Timer(timer_id), other) => AgentInboxMessage::TimerFired {
            timer_id,
            prompt: format!("Timer '{timer_id}' disarmed ({other:?}): {label}"),
            scheduled_at_ms: now_ms,
            fired_at_ms: now_ms,
            overdue_by_ms: 0,
        },
        (AsyncHandle::Question(qid), _) => AgentInboxMessage::UserFollowUpMessage {
            message_id: qid.to_string(),
            content: format!("Question {qid} resolved or cancelled"),
        },
        (AsyncHandle::Intent(iid), _) => AgentInboxMessage::PeerAgentMessage {
            sender_id: iid.to_string(),
            sender_model_id: "system".to_owned(),
            mode: SteerMode::AfterCurrentTool,
            interrupt: false,
            content: format!("Intent {iid} resolved"),
        },
        (AsyncHandle::Subscription(sid), _) => AgentInboxMessage::PeerAgentMessage {
            sender_id: sid.to_string(),
            sender_model_id: "event_broker".to_owned(),
            mode: SteerMode::AfterCurrentTool,
            interrupt: false,
            content: format!("Subscription {sid} triggered"),
        },
    }
}
