#![forbid(unsafe_code)]
//! Durable step checkpointing hooks for agent loop execution.

use std::{future::Future, pin::Pin};

use crate::{
    agent_loop::budgets::FinishReason,
    message::Message,
    parser::ParsedToolCall,
    task::{TaskError, TaskRecord, TaskStore},
};

/// Boxed pinned future for checkpoint sink operations.
pub type CheckpointFuture<'a> = Pin<Box<dyn Future<Output = Result<(), TaskError>> + Send + 'a>>;

/// Sink interface for persisting write-ahead checkpoints during agent loop execution.
pub trait CheckpointSink: Send + Sync {
    /// Checkpoint written and fsync'd before step generation starts.
    fn checkpoint_before_step<'a>(
        &'a mut self,
        step: usize,
        messages: &'a [Message],
    ) -> CheckpointFuture<'a>;

    /// Checkpoint written and fsync'd before tool execution begins.
    fn checkpoint_before_tools<'a>(
        &'a mut self,
        step: usize,
        calls: &'a [ParsedToolCall],
        messages: &'a [Message],
    ) -> CheckpointFuture<'a>;

    /// Checkpoint written and fsync'd after tool execution finishes.
    fn checkpoint_after_tools<'a>(
        &'a mut self,
        step: usize,
        messages: &'a [Message],
    ) -> CheckpointFuture<'a>;

    /// Checkpoint written and fsync'd when agent loop finishes execution.
    fn checkpoint_finalize<'a>(
        &'a mut self,
        finish_reason: &'a FinishReason,
        messages: &'a [Message],
    ) -> CheckpointFuture<'a>;

    /// Updates the persisted [`crate::provenance::TurnTaint`] snapshot before checkpoint flushes.
    fn set_turn_taint(&mut self, _taint: &crate::provenance::TurnTaint) {}
}

/// Checkpoint sink updating a [`TaskRecord`] and saving it to a [`TaskStore`].
#[derive(Debug)]
pub struct TaskStoreCheckpointSink<'a, S: TaskStore> {
    task: &'a mut TaskRecord,
    store: &'a S,
}

impl<'a, S: TaskStore> TaskStoreCheckpointSink<'a, S> {
    /// Creates a new `TaskStoreCheckpointSink`.
    #[must_use]
    pub const fn new(task: &'a mut TaskRecord, store: &'a S) -> Self {
        Self { task, store }
    }

    /// Accesses the underlying task record.
    #[must_use]
    pub const fn task(&self) -> &TaskRecord {
        self.task
    }

    /// Accesses the underlying task record mutably.
    pub const fn task_mut(&mut self) -> &mut TaskRecord {
        self.task
    }
}

impl<S: TaskStore> CheckpointSink for TaskStoreCheckpointSink<'_, S> {
    fn set_turn_taint(&mut self, taint: &crate::provenance::TurnTaint) {
        self.task.checkpoint.turn_taint.merge(taint);
    }

    fn checkpoint_before_step<'b>(
        &'b mut self,
        step: usize,
        messages: &'b [Message],
    ) -> CheckpointFuture<'b> {
        Box::pin(async move {
            if self.task.status == crate::task::TaskStatus::Pending {
                self.task.mark_running();
            }
            self.task.checkpoint.step = step;
            self.task.checkpoint.messages = messages.to_vec();
            self.task
                .checkpoint
                .turn_taint
                .reconstruct_from_messages(messages);
            self.store.save_task(self.task).await
        })
    }

    fn checkpoint_before_tools<'b>(
        &'b mut self,
        _step: usize,
        calls: &'b [ParsedToolCall],
        messages: &'b [Message],
    ) -> CheckpointFuture<'b> {
        Box::pin(async move {
            self.task.checkpoint.pending_tool_calls = calls.iter().map(|c| c.id.clone()).collect();
            self.task.checkpoint.messages = messages.to_vec();
            self.store.save_task(self.task).await
        })
    }

    fn checkpoint_after_tools<'b>(
        &'b mut self,
        _step: usize,
        messages: &'b [Message],
    ) -> CheckpointFuture<'b> {
        Box::pin(async move {
            self.task
                .checkpoint
                .completed_tool_calls
                .append(&mut self.task.checkpoint.pending_tool_calls);
            self.task.checkpoint.messages = messages.to_vec();
            self.store.save_task(self.task).await
        })
    }

    fn checkpoint_finalize<'b>(
        &'b mut self,
        finish_reason: &'b FinishReason,
        messages: &'b [Message],
    ) -> CheckpointFuture<'b> {
        Box::pin(async move {
            match finish_reason {
                FinishReason::Stop => self.task.mark_completed(),
                FinishReason::Cancelled => self.task.status = crate::task::TaskStatus::Cancelled,
                other => self.task.mark_failed(format!("{other:?}")),
            }
            self.task.checkpoint.messages = messages.to_vec();
            self.store.save_task(self.task).await
        })
    }
}
