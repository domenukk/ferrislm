#![forbid(unsafe_code)]
//! Task recovery and resume-on-start orchestrator.
//!
//! Enforces non-duplication of side effects across crash recovery boundaries:
//! idempotent tool calls (`Pure`, `ReadLocal`) can safely re-execute, whereas non-idempotent
//! calls (`WriteLocal`, `Network`, `Dangerous`) resume as `TOOL_ERR_UNAVAILABLE` to prevent
//! duplicate filesystem writes or network side effects.

use crate::{
    agent_loop::{AgentLoop, AgentOutcome, FinishReason, TOOL_STEP_ID_PREFIX},
    backend::InferenceBackend,
    hardening::format_tool_error,
    message::{ContentPart, Message, MessageMeta, Role},
    names::REASON_RECOVERY_UNAVAILABLE,
    registry::ToolRegistry,
    task::{
        error::TaskError,
        store::TaskStore,
        types::{TaskRecord, TaskStatus},
    },
    types::{MessageId, ToolCallId, ToolName},
};

/// Recovery helper and supervisor for interrupted durable tasks.
#[derive(Debug, Clone)]
pub struct TaskRecovery {
    registry: ToolRegistry,
}

impl TaskRecovery {
    /// Creates a new `TaskRecovery` engine with the provided [`ToolRegistry`].
    #[must_use]
    pub const fn new(registry: ToolRegistry) -> Self {
        Self { registry }
    }

    /// Classifies a tool invocation into a [`crate::durable::ToolIdempotencyClass`] using the
    /// canonical idempotency matrix in `crate::durable` (eliminating duplicate classification).
    #[must_use]
    pub fn classify_tool_idempotency(
        &self,
        tool_name: &str,
        args: &serde_json::Value,
    ) -> crate::durable::ToolIdempotencyClass {
        let is_read_only = self
            .registry
            .get(&ToolName::new(tool_name))
            .is_some_and(|t| {
                matches!(
                    t.permission(),
                    crate::permission::Permission::Pure | crate::permission::Permission::ReadLocal
                )
            });
        crate::durable::ToolIdempotencyClass::from_tool_metadata(tool_name, is_read_only, args)
    }

    /// Returns a reference to the active tool registry.
    #[must_use]
    pub const fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    /// Recovers pending tool calls from a crashed checkpoint, synthesizing errors for non-idempotent calls.
    #[must_use]
    pub fn resolve_interrupted_tool_calls(
        &self,
        pending: &[ToolCallId],
        step: usize,
        asst_id: Option<MessageId>,
    ) -> Option<Message> {
        if pending.is_empty() {
            return None;
        }

        let mut parts = Vec::with_capacity(pending.len());
        for call_id in pending {
            let err = crate::tool::ToolError::Unavailable {
                name: ToolName::new(call_id.as_str()),
                detail: REASON_RECOVERY_UNAVAILABLE.to_owned(),
            };
            let error_msg = format_tool_error(&err);
            parts.push(ContentPart::ToolResult {
                id: call_id.clone(),
                output: error_msg,
                is_error: true,
            });
        }

        Some(Message {
            id: MessageId::new(format!("{TOOL_STEP_ID_PREFIX}{step}")),
            role: Role::Tool,
            content: parts,

            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: None,
                stats: None,
                parent: asst_id,
                ..Default::default()
            },
        })
    }

    /// Prepares an interrupted task for resumed execution by reconciling checkpoint state.
    ///
    /// # Errors
    ///
    /// Returns [`TaskError`] if the task is already terminal or has corrupted checkpoint data.
    pub fn prepare_for_resume(&self, task: &mut TaskRecord) -> Result<(), TaskError> {
        if task.status.is_terminal() {
            return Err(TaskError::InvalidStateTransition {
                id: task.id.clone(),
                from: task.status.to_string(),
                to: TaskStatus::Running.to_string(),
            });
        }

        if !task.checkpoint.pending_tool_calls.is_empty() {
            let last_asst_id = task
                .checkpoint
                .messages
                .iter()
                .rfind(|m| m.role == Role::Assistant)
                .map(|m| m.id.clone());

            let synthesized_msg = self.resolve_interrupted_tool_calls(
                &task.checkpoint.pending_tool_calls,
                task.checkpoint.step,
                last_asst_id,
            );

            if let Some(msg) = synthesized_msg {
                task.checkpoint.messages.push(msg);
                task.checkpoint
                    .completed_tool_calls
                    .append(&mut task.checkpoint.pending_tool_calls);
                task.checkpoint.step = task.checkpoint.step.saturating_add(1);
            }
        }

        task.mark_running();
        Ok(())
    }

    /// Resumes a durable generation task using the provided agent loop and backend.
    ///
    /// # Errors
    ///
    /// Returns [`TaskError`] if checkpoint synchronization or recovery fails.
    pub async fn resume_task<S>(
        &self,
        task: &mut TaskRecord,
        store: &S,
        agent_loop: &AgentLoop,
        backend: &dyn InferenceBackend,
    ) -> Result<AgentOutcome, TaskError>
    where
        S: TaskStore,
    {
        self.prepare_for_resume(task)?;
        store.save_task(task).await?;

        let outcome = agent_loop
            .run_durable(backend, task, store, |_event| {})
            .await?;

        match &outcome.finish_reason {
            FinishReason::Stop | FinishReason::Length | FinishReason::ToolCalls => {
                task.mark_completed();
            }
            FinishReason::Cancelled => {
                task.status = TaskStatus::Cancelled;
            }
            FinishReason::LoopDetected { details } => {
                task.mark_failed(format!("loop detected: {details}"));
            }
            FinishReason::MalformedToolCalls { attempts } => {
                task.mark_failed(format!("malformed tool calls after {attempts} attempts"));
            }
            FinishReason::BudgetExceeded(kind) => {
                task.mark_failed(format!("budget exceeded: {kind}"));
            }
            FinishReason::Timeout => {
                task.mark_failed("wall clock timeout");
            }
            FinishReason::ContentFilter => {
                task.mark_failed("content filter");
            }
            FinishReason::Error(err) => {
                task.mark_failed(err.clone());
            }
        }

        task.checkpoint.messages.clone_from(&outcome.messages);
        store.save_task(task).await?;
        Ok(outcome)
    }
}
