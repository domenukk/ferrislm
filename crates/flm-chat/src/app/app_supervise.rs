#![forbid(unsafe_code)]
//! Supervision and run steering/budget APIs for [`ChatApp`] (`L76.D.4`).
//!
//! Provides [`ChatApp::steer_run`], [`ChatApp::grant_run_budget`], and centralized
//! run lifecycle stop/cancellation across memory, `RunRegistry`, conversation tree, and store.

use std::sync::Arc;

use tokio::sync::RwLock;

use crate::{
    app::ChatApp,
    error::ChatError,
    run::{RunBudget, RunId, RunSnapshot, RunSpec, RunStatus},
    types::{ConversationId, TurnExecutionStatus, current_timestamp_secs},
};

impl ChatApp {
    /// Injects steering guidance into an active or historical agent run (`L76.D.4`).
    ///
    /// If the run is in-flight, queues the directive into the active run's supervision handle
    /// and control channel. Always records the user steering guidance into the persisted
    /// [`crate::tree::ConversationTree`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation tree cannot be loaded or saved.
    pub async fn steer_run(&self, run_id: &RunId, note: &str) -> Result<(), ChatError> {
        let conv_id = {
            let runs = self.inner.active_runs.lock().await;
            if let Some(handle) = runs.get(run_id) {
                {
                    let mut sup = handle
                        .supervision
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    sup.steer(note.to_owned());
                }
                let snap = handle.snapshot.read().await;
                snap.spec.conversation.clone()
            } else {
                drop(runs);
                if let Some(snap) = self.inner.run_registry.get_snapshot(run_id).await {
                    snap.spec.conversation.clone()
                } else {
                    ConversationId::new(run_id.as_str())
                }
            }
        };

        // If an active turn control channel exists, deliver turn steering immediately
        {
            let matching_turn = {
                let runs = self.inner.active_runs.lock().await;
                runs.get(run_id).map(|h| h.turn_id.clone())
            };
            if let Some(turn_id) = matching_turn {
                let active = self.inner.active_turns.lock().await;
                if let Some(turn_handle) = active.get(&turn_id) {
                    let ctrl = crate::turn_control::TurnControl::Steer {
                        mode: crate::turn_control::SteerMode::AfterCurrentTool,
                        text: Arc::from(note),
                    };
                    if let Err(e) = turn_handle.control_tx.send(ctrl).await {
                        tracing::debug!(error = %e, run = %run_id, "active turn steer sender already closed");
                    }
                }
            }
        }

        let mut tree = self.get_conversation(&conv_id).await?;
        let steering_text = format!("<user_steering_guidance>\n{note}\n</user_steering_guidance>");
        tree.append_user_message(steering_text, Vec::new())?;
        self.save_conversation(&conv_id, tree).await?;

        if self.inner.run_registry.get_snapshot(run_id).await.is_some() {
            self.inner
                .run_registry
                .update_metrics(run_id, None, None, None, None)
                .await;
        }

        Ok(())
    }

    /// Grants additional token budget to an agent run (`L76.D.4`).
    ///
    /// Increases `RunBudget.max_tokens` on both active in-flight supervision handles
    /// and persisted `RunRegistry` snapshots.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the run ID does not exist in active runs, registry, or store.
    pub async fn grant_run_budget(
        &self,
        run_id: &RunId,
        additional_tokens: usize,
    ) -> Result<(), ChatError> {
        let additional = additional_tokens as u64;

        // 1. Update RunRegistry snapshot first if tracked
        let updated_in_reg = self
            .inner
            .run_registry
            .grant_budget(run_id, additional)
            .await;

        // 2. Update active in-flight run handle if present.
        // Only mutate `handle.snapshot` directly if `run_registry.grant_budget` returned false,
        // because `handle.snapshot` and `run_registry` share the same `Arc<RwLock<RunSnapshot>>`.
        let mut updated_in_handle = false;
        {
            let runs = self.inner.active_runs.lock().await;
            if let Some(handle) = runs.get(run_id) {
                updated_in_handle = true;
                {
                    let mut sup = handle
                        .supervision
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    sup.grant_budget(RunBudget {
                        max_tokens: additional,
                        max_tool_calls: 0,
                        max_wall_clock_ms: 0,
                    });
                }
                if !updated_in_reg {
                    let mut snap = handle.snapshot.write().await;
                    if let Some(ref mut b) = snap.budget {
                        b.max_tokens = b.max_tokens.saturating_add(additional);
                    } else {
                        snap.budget = Some(RunBudget {
                            max_tokens: additional,
                            max_tool_calls: 0,
                            max_wall_clock_ms: 0,
                        });
                    }
                    snap.updated_at = current_timestamp_secs();
                }
            }
        }

        // 3. If not tracked in registry or active runs, check conversation store to register/seed
        if !updated_in_reg && !updated_in_handle {
            let conv_id = ConversationId::new(run_id.as_str());
            match self.get_conversation(&conv_id).await {
                Ok(tree) => {
                    let spec = RunSpec::standard(conv_id, tree.active_branch());
                    let mut snap = RunSnapshot::new(run_id.clone(), spec);
                    snap.budget = Some(RunBudget {
                        max_tokens: additional,
                        max_tool_calls: 0,
                        max_wall_clock_ms: 0,
                    });
                    self.inner
                        .run_registry
                        .register(Arc::new(RwLock::new(snap)))
                        .await;
                }
                Err(err) => {
                    tracing::debug!(
                        run_id = %run_id,
                        error = %err,
                        "run not found in store during grant_run_budget"
                    );
                    return Err(ChatError::MalformedId {
                        details: format!(
                            "run '{run_id}' not found in active runs, registry, or store"
                        ),
                    });
                }
            }
        }

        // 4. Persist updated AppStateSnapshot to redb
        if let Err(e) = self.save_app_state_snapshot().await {
            tracing::debug!(error = %e, "save_app_state_snapshot skipped or failed during grant_run_budget");
        }

        Ok(())
    }

    /// Internal unified cancellation logic routing through memory, registry, and persistent stores (`L76.D.4`).
    pub(crate) async fn stop_run_internal(&self, run_id: &RunId) -> Result<(), ChatError> {
        let mut runs = self.inner.active_runs.lock().await;
        if let Some(mut handle) = runs.remove(run_id) {
            handle.cancel();
            drop(runs);
            self.inner
                .run_registry
                .update_status(run_id, RunStatus::Stopped)
                .await;
            if !crate::turn_control::release_cancelled_turn(&self.inner, &handle.turn_id).await {
                tracing::trace!(run = %run_id, "no turn task handle registered for stopped run");
            }
            let conv_id = handle.snapshot.read().await.spec.conversation.clone();
            match self.get_conversation(&conv_id).await {
                Ok(mut tree) => {
                    if mark_streaming_cursor_stopped(&mut tree)
                        && let Err(err) = self.save_conversation(&conv_id, tree).await
                    {
                        tracing::warn!(conv = %conv_id, error = %err, "failed to save stopped conversation");
                    }
                }
                Err(err) => {
                    tracing::debug!(conv = %conv_id, error = %err, "conversation not found when stopping active run");
                }
            }
            if let Err(err) = self.save_app_state_snapshot().await {
                tracing::warn!(error = %err, "failed to save app state snapshot after stop");
            }
            Ok(())
        } else if let Some(snap) = self.inner.run_registry.get_snapshot(run_id).await {
            self.inner
                .run_registry
                .update_status(run_id, RunStatus::Stopped)
                .await;
            let conv_id = snap.spec.conversation;
            match self.get_conversation(&conv_id).await {
                Ok(mut tree) => {
                    let changed = mark_streaming_cursor_stopped(&mut tree);
                    tracing::trace!(changed, conv = %conv_id, "marked streaming cursor stopped");
                    if let Err(err) = self.save_conversation(&conv_id, tree).await {
                        tracing::warn!(conv = %conv_id, error = %err, "failed to save stopped conversation");
                    }
                }
                Err(err) => {
                    tracing::debug!(conv = %conv_id, error = %err, "conversation not found when stopping registry run");
                }
            }
            if let Err(err) = self.save_app_state_snapshot().await {
                tracing::warn!(error = %err, "failed to save app state snapshot after stop");
            }
            Ok(())
        } else {
            self.stop_store_only_run(run_id).await
        }
    }

    async fn stop_store_only_run(&self, run_id: &RunId) -> Result<(), ChatError> {
        let conv_id = ConversationId::new(run_id.as_str());
        match self.get_conversation(&conv_id).await {
            Ok(mut tree) => {
                let changed = mark_streaming_cursor_stopped(&mut tree);
                tracing::trace!(changed, conv = %conv_id, "marked streaming cursor stopped");
                if let Err(err) = self.save_conversation(&conv_id, tree).await {
                    tracing::warn!(conv = %conv_id, error = %err, "failed to save stopped conversation");
                }
                self.inner
                    .run_registry
                    .update_status(run_id, RunStatus::Stopped)
                    .await;
                if let Err(err) = self.save_app_state_snapshot().await {
                    tracing::warn!(error = %err, "failed to save app state snapshot after stop");
                }
                Ok(())
            }
            Err(err) => {
                tracing::debug!(conv = %conv_id, error = %err, "run not found in active runs, registry, or store");
                Err(ChatError::MalformedId {
                    details: format!("run '{run_id}' not found in active runs, registry, or store"),
                })
            }
        }
    }
}

fn mark_streaming_cursor_stopped(tree: &mut crate::tree::ConversationTree) -> bool {
    let mut changed = false;
    for node in tree.nodes.values_mut() {
        if node.execution_status == Some(TurnExecutionStatus::Streaming) {
            node.execution_status = Some(TurnExecutionStatus::StoppedByUser);
            changed = true;
        }
    }
    if let Some(cursor_id) = &tree.cursor
        && let Some(node) = tree.nodes.get_mut(cursor_id)
        && node.execution_status.is_none()
    {
        node.execution_status = Some(TurnExecutionStatus::StoppedByUser);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MockBackend,
        app::ChatConfig,
        run::{DEFAULT_RUN_MAX_TOKENS, RunHandle},
        types::{PresetId, TurnId},
    };

    #[tokio::test]
    async fn grant_run_budget_increments_shared_snapshot_once() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 256));
        let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
            .await
            .expect("open ChatApp");
        let conv_id = app
            .create(PresetId::assistant())
            .await
            .expect("create conv");
        let tree = app.get_conversation(&conv_id).await.expect("get conv");
        let run_id = RunId::generate();
        let turn_id = TurnId::new("turn_budget_test");
        let spec = RunSpec::standard(conv_id, tree.active_branch());
        let handle = RunHandle::new(run_id.clone(), turn_id, spec);

        // Register the shared `Arc<RwLock<RunSnapshot>>` in both `run_registry` and `active_runs`
        app.inner
            .run_registry
            .register(Arc::clone(&handle.snapshot))
            .await;
        app.inner
            .active_runs
            .lock()
            .await
            .insert(run_id.clone(), handle);

        app.grant_run_budget(&run_id, 2_000)
            .await
            .expect("grant_run_budget should succeed");

        let reg_snap = app
            .inner
            .run_registry
            .get_snapshot(&run_id)
            .await
            .expect("snapshot in registry");
        assert_eq!(
            reg_snap.budget.map(|b| b.max_tokens),
            Some(DEFAULT_RUN_MAX_TOKENS + 2_000),
            "active run budget must be incremented once (+2000), not twice (+4000)"
        );
    }
}
