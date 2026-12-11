//! Agent run lifecycle and scheduling methods for `ChatApp`.

use crate::{
    app::ChatApp,
    app_mount::TurnStream,
    error::ChatError,
    run::{RunId, RunPriority, RunSnapshot, RunSpec, SwarmActivitySummary},
    types::{ConversationId, UserInput},
};

impl ChatApp {
    /// Submits and starts an agent run for a specific conversation and branch.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the model is not ready or generation turn initiation fails.
    pub async fn start_run(
        &self,
        mut spec: RunSpec,
        input: UserInput,
    ) -> Result<(RunId, TurnStream), ChatError> {
        let mut tree = self.get_conversation(&spec.conversation).await?;
        crate::commands::rewind::with_conversation_redo_stack(&spec.conversation, |stack| {
            stack.clear_redo();
        });
        if !self.model_status(&spec.model.model).await.is_ready()
            && spec.model.model == crate::catalogue::DEFAULT_MODEL_NAME
        {
            spec.model.model = self.resolve_target_model(&tree.preset).await;
        }
        self.validate_model_ready(&spec.model.model).await?;
        if tree.active_branch() != spec.branch {
            tree.switch_to_branch(&spec.branch)?;
        }
        let effective_text = input.effective_prompt_text();
        tree.append_user_message_with_store(
            effective_text,
            input.attachments,
            Some(&self.inner.attachments),
        )?;
        let asst_msg_id = tree.append_assistant_placeholder(Some(spec.model.model.clone()))?;
        let started = self.start_turn_for_run(spec, tree, asst_msg_id).await?;
        Ok((started.run_id, started.stream))
    }

    /// Cancels an in-flight agent run cleanly with preserved partial output.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the run ID is not found.
    pub async fn stop_run(&self, run_id: &RunId) -> Result<(), ChatError> {
        self.stop_run_internal(run_id).await
    }

    /// Lists point-in-time snapshots for all managed runs.
    pub async fn runs(&self) -> Vec<RunSnapshot> {
        self.inner.run_registry.list_snapshots().await
    }

    /// Retrieves the snapshot for a specific run ID if known.
    pub async fn get_run(&self, id: &RunId) -> Option<RunSnapshot> {
        self.inner.run_registry.get_snapshot(id).await
    }

    /// Lists child run snapshots for a given parent run ID.
    pub async fn children_of(&self, parent_id: &RunId) -> Vec<RunSnapshot> {
        self.inner.run_registry.children_of(parent_id).await
    }

    /// Computes the canonical swarm activity summary across all tracked runs.
    pub async fn activity_summary(&self) -> SwarmActivitySummary {
        self.inner.run_registry.activity_summary().await
    }

    /// Sets the focused foreground conversation identifier, elevating its runs to Interactive priority.
    pub async fn set_foreground(&self, conversation: Option<ConversationId>) {
        let prev = {
            let mut fg = self.inner.foreground_conversation.write().await;
            let prev = fg.clone();
            (*fg).clone_from(&conversation);
            prev
        };
        if let Some(prev_conv) = prev.filter(|p| Some(p) != conversation.as_ref()) {
            self.inner
                .run_registry
                .set_priority_for_conversation(&prev_conv, RunPriority::Background)
                .await;
            let prev_turns = self
                .inner
                .run_registry
                .active_turn_ids_for_conversation(&prev_conv)
                .await;
            self.inner
                .step_scheduler
                .reprioritize_turns(&prev_turns, RunPriority::Background);
        }
        if let Some(ref conv_id) = conversation {
            let _scoped_loop = self.bind_conversation_observation_scope(conv_id);
            self.inner
                .run_registry
                .set_priority_for_conversation(conv_id, RunPriority::Interactive)
                .await;
            let active_turns = self
                .inner
                .run_registry
                .active_turn_ids_for_conversation(conv_id)
                .await;
            self.inner
                .step_scheduler
                .reprioritize_turns(&active_turns, RunPriority::Interactive);
        }
    }
}
