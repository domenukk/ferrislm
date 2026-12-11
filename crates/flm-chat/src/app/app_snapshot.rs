#![forbid(unsafe_code)]
//! `AppStateSnapshot` and `FlmStateExportBundle` (`L75.J.3`) persisting previously memory-only
//! session state across process restarts:
//! - Composer Draft (`composer_draft` and `conversation_drafts`)
//! - `PromptHistoryState` (`prompt_history`)
//! - `RunRegistry` (`run_registry` snapshots)
//! - `MemoryStore` (`memory_store` key-value entries)

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{DurableLedgerSnapshot, MemoryValue};
use redb::{Durability, ReadableDatabase as _, ReadableTable as _};
use serde::{Deserialize, Serialize};

use crate::{
    app::ChatApp,
    error::ChatError,
    ledger_store::{KEY_APP_STATE_SNAPSHOT_CURRENT, TABLE_APP_STATE_SNAPSHOT},
    prompt_history::PromptHistoryState,
    redb_store::{RedbTrajectoryStore, store_error},
    run::RunSnapshot,
    types::ConversationId,
};

/// Durable snapshot of application UI and runtime state that must survive restart (`L75.J.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppStateSnapshot {
    /// Active global/foreground composer draft text (including half-typed user input).
    pub composer_draft: String,
    /// Per-conversation composer draft text (`conversation_id -> draft`).
    pub conversation_drafts: BTreeMap<ConversationId, String>,
    /// Draft-preserving prompt history state machine (`entries`, `cursor`, `saved_draft`).
    pub prompt_history: PromptHistoryState,
    /// Point-in-time snapshots of all managed agent runs in `RunRegistry`.
    pub run_registry: Vec<RunSnapshot>,
    /// Agent session memory key-value entries from `MemoryStore`.
    pub memory_store: BTreeMap<String, MemoryValue>,
    /// Unix timestamp in milliseconds when the snapshot was captured.
    pub updated_at_ms: u64,
}

/// Complete portable state export bundle combining [`AppStateSnapshot`] and
/// [`DurableLedgerSnapshot`] (`L75.J.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppLedgerSnapshotBundle {
    /// Application state snapshot (composer draft, prompt history, run registry, memory store).
    pub app_state: AppStateSnapshot,
    /// Durable orchestrator ledger snapshot (inbox, async tasks, timers, questions, intents, subscriptions).
    pub durable_ledger: DurableLedgerSnapshot,
    /// Export timestamp in Unix epoch milliseconds.
    pub exported_at_ms: u64,
}

impl RedbTrajectoryStore {
    /// Persists [`AppStateSnapshot`] atomically into [`TABLE_APP_STATE_SNAPSHOT`] (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if serialization or the database write transaction fails.
    pub fn save_app_state_snapshot(&self, snapshot: &AppStateSnapshot) -> Result<(), ChatError> {
        crate::db_recovery::append_recovery_journal_entry(&self.base_dir, &self.codec, snapshot);
        let encoded = self.codec.encode(snapshot)?;
        let mut txn = self
            .db
            .begin_write()
            .map_err(|err| store_error("begin write app_state_snapshot", err))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|err| store_error("set durability app_state_snapshot", err))?;
        {
            let mut tbl = txn
                .open_table(TABLE_APP_STATE_SNAPSHOT)
                .map_err(|err| store_error("open app_state_snapshot", err))?;
            tbl.insert(KEY_APP_STATE_SNAPSHOT_CURRENT, encoded.as_slice())
                .map_err(|err| store_error("insert app_state_snapshot", err))?;
        }
        txn.commit()
            .map_err(|err| store_error("commit app_state_snapshot", err))
    }

    /// Loads the persisted [`AppStateSnapshot`] from [`TABLE_APP_STATE_SNAPSHOT`], if present (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading fails.
    pub fn load_app_state_snapshot(&self) -> Result<Option<AppStateSnapshot>, ChatError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|err| store_error("begin read app_state_snapshot", err))?;
        let tbl = txn
            .open_table(TABLE_APP_STATE_SNAPSHOT)
            .map_err(|err| store_error("open app_state_snapshot", err))?;
        match tbl
            .get(KEY_APP_STATE_SNAPSHOT_CURRENT)
            .map_err(|err| store_error("get app_state_snapshot", err))?
        {
            Some(guard) => match self
                .codec
                .decode::<AppStateSnapshot>("app_state_snapshot", guard.value())
            {
                Ok(snap) => Ok(Some(snap)),
                Err(err) if self.codec.is_encryption_mismatch(&err) => Err(err),
                Err(err) => {
                    tracing::warn!(error = %err, "corrupted app_state_snapshot record; returning None");
                    Ok(None)
                }
            },
            None => Ok(None),
        }
    }
}

impl ChatApp {
    /// Accesses the shared [`flm_agent::MemoryStore`] persisted across restarts (`L75.J.3`).
    #[must_use]
    pub fn memory_store(&self) -> &flm_agent::MemoryStore {
        &self.inner.runtime_persistence.memory_store
    }

    /// Returns the currently persisted half-typed composer draft (`L75.J.3`).
    #[must_use]
    pub fn composer_draft(&self) -> String {
        match self.inner.runtime_persistence.composer_draft.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Updates the live composer draft, synchronizes [`PromptHistoryState::on_user_edit`],
    /// and flushes the updated [`AppStateSnapshot`] to `RedbTrajectoryStore` (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the snapshot fails.
    pub async fn set_composer_draft(&self, draft: impl Into<String>) -> Result<(), ChatError> {
        let draft_str = draft.into();
        {
            let mut guard = match self.inner.runtime_persistence.composer_draft.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone_from(&draft_str);
        }
        {
            let mut hist = self.inner.prompt_history.write().await;
            hist.on_user_edit(&draft_str);
        }
        let snap = self.save_app_state_snapshot().await?;
        tracing::trace!(
            saved_at = snap.updated_at_ms,
            "persisted app state snapshot after draft edit"
        );
        Ok(())
    }

    /// Returns the composer draft for a specific conversation (`L75.J.3`).
    #[must_use]
    pub fn conversation_composer_draft(&self, conv_id: &ConversationId) -> String {
        let guard = match self.inner.runtime_persistence.conversation_drafts.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(conv_id)
            .cloned()
            .unwrap_or_else(|| self.composer_draft())
    }

    /// Sets the composer draft for a specific conversation and persists [`AppStateSnapshot`] (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the snapshot fails.
    pub async fn set_conversation_composer_draft(
        &self,
        conv_id: &ConversationId,
        draft: impl Into<String>,
    ) -> Result<(), ChatError> {
        let draft_str = draft.into();
        {
            let mut guard = match self.inner.runtime_persistence.conversation_drafts.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(conv_id.clone(), draft_str.clone());
        }
        self.set_composer_draft(draft_str).await
    }

    /// Captures the current [`AppStateSnapshot`] from `ChatApp` memory (`L75.J.3`).
    pub async fn export_app_state_snapshot(&self) -> AppStateSnapshot {
        let composer_draft = self.composer_draft();
        let conversation_drafts = match self.inner.runtime_persistence.conversation_drafts.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let prompt_history = self.inner.prompt_history.read().await.clone();
        let run_registry = self.inner.run_registry.list_snapshots().await;
        let memory_store = self.inner.runtime_persistence.memory_store.export_entries();
        AppStateSnapshot {
            composer_draft,
            conversation_drafts,
            prompt_history,
            run_registry,
            memory_store,
            updated_at_ms: crate::scripts::now_unix_ms(),
        }
    }

    /// Installs automatic `AppStateSnapshot` debounced flush hooks on `MemoryStore` and `RunRegistry` (`L80.F.3`).
    pub fn install_app_state_mutation_hooks(&self) {
        let weak_mem = Arc::downgrade(&self.inner);
        self.inner
            .runtime_persistence
            .memory_store
            .set_on_mutate(Arc::new(move || {
                if let Some(inner) = weak_mem.upgrade() {
                    Self::schedule_app_state_snapshot_flush(&inner);
                }
            }));

        let weak_run = Arc::downgrade(&self.inner);
        self.inner.run_registry.set_on_mutate(Arc::new(move || {
            if let Some(inner) = weak_run.upgrade() {
                Self::schedule_app_state_snapshot_flush(&inner);
            }
        }));
    }

    /// Resolves `[session].session_state_debounce_ms` from active configuration (`L80.F.3`, `L80.F.5`).
    #[must_use]
    pub fn resolve_session_state_debounce_ms(inner: &crate::app::ChatAppInner) -> u64 {
        let default_debounce = flm_config::SessionConfig::default().session_state_debounce_ms;
        match inner.config_service.snapshot() {
            Ok(snap) => {
                if snap.config.session.session_state_debounce_ms != default_debounce {
                    return snap.config.session.session_state_debounce_ms;
                }
                if snap.config.agent.session_state_debounce_ms != default_debounce {
                    return snap.config.agent.session_state_debounce_ms;
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "config service snapshot unavailable when resolving session_state_debounce_ms");
            }
        }
        if inner.config.agent_config.session.session_state_debounce_ms != default_debounce {
            return inner.config.agent_config.session.session_state_debounce_ms;
        }
        inner.config.agent_config.agent.session_state_debounce_ms
    }

    /// Schedules a leading + trailing-edge debounced [`AppStateSnapshot`] flush (`L80.F.3`).
    pub fn schedule_app_state_snapshot_flush(inner: &Arc<crate::app::ChatAppInner>) {
        use std::sync::atomic::Ordering;
        let debounce_ms = Self::resolve_session_state_debounce_ms(inner);
        let now_ms = crate::scripts::now_unix_ms();
        let last_ms = inner
            .runtime_persistence
            .snapshot_last_flushed_ms
            .load(Ordering::Acquire);

        if last_ms == 0 || now_ms.saturating_sub(last_ms) >= debounce_ms {
            inner
                .runtime_persistence
                .snapshot_last_flushed_ms
                .store(now_ms, Ordering::Release);
            let app = Self {
                inner: Arc::clone(inner),
            };
            crate::ownership::spawn_background_owned(
                None,
                crate::ownership::AsyncTaskKind::Daemon,
                async move {
                    if let Err(err) = app.save_app_state_snapshot().await {
                        tracing::warn!("leading-edge AppStateSnapshot flush failed: {err}");
                    }
                },
            );
        } else if !inner
            .runtime_persistence
            .snapshot_flush_scheduled
            .swap(true, Ordering::AcqRel)
        {
            let wait_ms = debounce_ms
                .saturating_sub(now_ms.saturating_sub(last_ms))
                .max(1);
            let app = Self {
                inner: Arc::clone(inner),
            };
            crate::ownership::spawn_background_owned(
                None,
                crate::ownership::AsyncTaskKind::Daemon,
                async move {
                    tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
                    app.inner
                        .runtime_persistence
                        .snapshot_flush_scheduled
                        .store(false, Ordering::Release);
                    app.inner
                        .runtime_persistence
                        .snapshot_last_flushed_ms
                        .store(crate::scripts::now_unix_ms(), Ordering::Release);
                    if let Err(err) = app.save_app_state_snapshot().await {
                        tracing::warn!("trailing-edge AppStateSnapshot flush failed: {err}");
                    }
                },
            );
        }
    }

    /// Updates the composer draft (optionally scoped to `conv_id`) and persists via the
    /// `[session].session_state_debounce_ms` debouncer (`L80.F.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if an immediate leading-edge flush fails.
    pub async fn composer_set_draft_debounced(
        &self,
        conv_id: Option<&ConversationId>,
        draft: impl Into<String>,
    ) -> Result<(), ChatError> {
        use std::sync::atomic::Ordering;
        let draft_str = draft.into();
        if let Some(cid) = conv_id {
            let mut guard = match self.inner.runtime_persistence.conversation_drafts.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(cid.clone(), draft_str.clone());
        }
        {
            let mut guard = match self.inner.runtime_persistence.composer_draft.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone_from(&draft_str);
        }
        {
            let mut hist = self.inner.prompt_history.write().await;
            hist.on_user_edit(&draft_str);
        }

        let debounce_ms = Self::resolve_session_state_debounce_ms(&self.inner);
        let now_ms = crate::scripts::now_unix_ms();
        let last_ms = self
            .inner
            .runtime_persistence
            .snapshot_last_flushed_ms
            .load(Ordering::Acquire);
        if last_ms == 0 || now_ms.saturating_sub(last_ms) >= debounce_ms {
            self.inner
                .runtime_persistence
                .snapshot_last_flushed_ms
                .store(now_ms, Ordering::Release);
            let snap = self.save_app_state_snapshot().await?;
            tracing::trace!(
                saved_at = snap.updated_at_ms,
                "flushed debounced app state snapshot"
            );
        } else {
            Self::schedule_app_state_snapshot_flush(&self.inner);
        }
        Ok(())
    }

    /// Captures and persists the current [`AppStateSnapshot`] into `trajectories.redb` (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if saving to `RedbTrajectoryStore` fails.
    pub async fn save_app_state_snapshot(&self) -> Result<AppStateSnapshot, ChatError> {
        let snapshot = self.export_app_state_snapshot().await;
        let store = self.inner.runtime_persistence.redb_store.clone();
        let snap_for_write = snapshot.clone();
        tokio::task::spawn_blocking(move || store.save_app_state_snapshot(&snap_for_write))
            .await
            .map_err(|err| store_error("save app_state_snapshot task", err))??;
        Ok(snapshot)
    }

    /// Restores `ChatApp` memory state from a persisted [`AppStateSnapshot`] (`L75.J.3`).
    pub async fn restore_app_state_snapshot(&self, snapshot: AppStateSnapshot) {
        let effective_draft = if snapshot.composer_draft.is_empty() {
            snapshot.prompt_history.saved_draft().to_owned()
        } else {
            snapshot.composer_draft.clone()
        };
        {
            let mut guard = match self.inner.runtime_persistence.composer_draft.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = effective_draft;
        }
        {
            let mut guard = match self.inner.runtime_persistence.conversation_drafts.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = snapshot.conversation_drafts;
        }
        {
            let mut hist = self.inner.prompt_history.write().await;
            *hist = snapshot.prompt_history;
        }
        self.inner
            .run_registry
            .restore_snapshots(snapshot.run_registry)
            .await;
        self.inner
            .runtime_persistence
            .memory_store
            .restore_entries(snapshot.memory_store);
    }

    /// Exports a portable [`AppLedgerSnapshotBundle`] containing both [`AppStateSnapshot`] and
    /// [`DurableLedgerSnapshot`] (`L75.J.3`).
    pub async fn export_app_ledger_bundle(&self) -> AppLedgerSnapshotBundle {
        let app_state = self.export_app_state_snapshot().await;
        let durable_ledger = {
            let guard = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.export_ledger_snapshot()
        };
        AppLedgerSnapshotBundle {
            app_state,
            durable_ledger,
            exported_at_ms: crate::scripts::now_unix_ms(),
        }
    }

    /// Restores and persists a portable [`AppLedgerSnapshotBundle`] (`L75.J.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the imported state fails.
    pub async fn import_app_ledger_bundle(
        &self,
        bundle: AppLedgerSnapshotBundle,
    ) -> Result<(), ChatError> {
        self.restore_app_state_snapshot(bundle.app_state.clone())
            .await;
        self.inner
            .runtime_persistence
            .redb_store
            .save_app_state_snapshot(&bundle.app_state)?;
        {
            let mut guard = match self.inner.runtime_persistence.durable_orchestrator.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.restore_ledger_snapshot(bundle.durable_ledger);
            guard
                .commit_to_ledger_store(&self.inner.runtime_persistence.redb_store)
                .map_err(|details| ChatError::Store { details })?;
        }
        Ok(())
    }

    /// Cancels an in-progress generation turn.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the turn is not active.
    pub async fn stop(&self, turn: crate::types::TurnId) -> Result<(), ChatError> {
        crate::turn_control::stop_turn(&self.inner, turn).await
    }

    /// Cancels the currently active generation turn (or the sole active turn if none specified).
    ///
    /// # Errors
    /// Returns [`ChatError`] if stopping the active turn fails.
    pub async fn stop_active_turn(&self) -> Result<(), ChatError> {
        crate::turn_control::stop_active_turn(&self.inner).await
    }

    /// Freezes turn execution at the next boundary between tool call emission and execution (`L81.L`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if delivering [`crate::turn_control::TurnControl::Pause`] fails.
    pub async fn pause_turn(&self, turn: crate::types::TurnId) -> Result<(), ChatError> {
        crate::turn_control::pause_turn(&self.inner, turn).await
    }

    /// Returns a snapshot of the pending tool call when `turn` is paused at a tool boundary (`L81.L`).
    pub async fn inspect_paused_tool(
        &self,
        turn: &crate::types::TurnId,
    ) -> Option<crate::turn_control::PausedToolCallSnapshot> {
        crate::turn_control::inspect_paused_tool(&self.inner, turn).await
    }

    /// Resumes a paused turn for a single tool execution step, optionally replacing the pending
    /// tool call's JSON arguments (`L81.L`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if no active turn matches `turn` or control delivery fails.
    pub async fn step_turn(
        &self,
        turn: crate::types::TurnId,
        mutated_args: Option<serde_json::Value>,
    ) -> Result<(), ChatError> {
        crate::turn_control::step_turn(&self.inner, turn, mutated_args).await
    }

    /// Rejects the currently paused tool call on `turn` without executing it and resumes the turn (`L81.L`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if no active turn matches `turn` or control delivery fails.
    pub async fn reject_paused_tool(
        &self,
        turn: crate::types::TurnId,
        reason: Option<String>,
    ) -> Result<(), ChatError> {
        crate::turn_control::reject_paused_tool(&self.inner, turn, reason).await
    }

    /// Submits a user approval decision for an interactive tool invocation.
    ///
    /// # Errors
    /// Returns [`ChatError`] if no approval request matches the given ID.
    pub async fn respond_to_approval(
        &self,
        req: crate::types::ApprovalId,
        decision: crate::types::ApprovalDecision,
    ) -> Result<(), ChatError> {
        crate::turn_control::respond_to_approval(&self.inner, req, decision).await
    }

    /// Exports a conversation into lossless JSON or rendered Markdown.
    ///
    /// # Errors
    /// Returns [`ChatError`] if exporting fails.
    pub async fn export(
        &self,
        conv: ConversationId,
        fmt: crate::types::ExportFormat,
    ) -> Result<Vec<u8>, ChatError> {
        let tree = self.get_conversation(&conv).await?;
        match fmt {
            crate::types::ExportFormat::Jsonl => {
                crate::export::export_to_jsonl(&tree, &crate::export::TrajectorySidecar::default())
            }
            crate::types::ExportFormat::Markdown => crate::export::export_to_markdown(&tree),
        }
    }

    /// Returns the live telemetry stats handle.
    #[must_use]
    pub fn stats(&self) -> crate::app::StatsHandle {
        self.inner.stats.clone()
    }

    /// Registers or replaces a tool in the chat runtime's active [`flm_agent::ToolRegistry`].
    ///
    /// # Errors
    /// Returns [`flm_agent::registry::RegistryError`] if registration fails.
    pub fn register_or_replace_tool(
        &self,
        tool: Arc<dyn flm_agent::Tool>,
    ) -> Result<(), flm_agent::registry::RegistryError> {
        let mut reg = (*self.inner.tools()).clone();
        reg.register_or_replace(tool)?;
        let mut guard = self
            .inner
            .tools
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Arc::new(reg);
        drop(guard);
        Ok(())
    }
}
