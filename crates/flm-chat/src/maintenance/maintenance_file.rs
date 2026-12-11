//! `FileConversationStore` implementation of trajectory maintenance, compression, and retention.

use std::collections::HashSet;

use flm_config::{ArtifactCleanupPolicy, SessionConfig, TrajectoryCompressionMode};

use super::{
    MaintenanceReport, atomic_write_file, build_maintenance_plan, compact_conversation_tree,
    compress_flmz, is_flmz_compressed,
};
use crate::{
    error::ChatError,
    store::{ConversationStore, FileConversationStore},
    tree::ConversationTree,
    types::ConversationId,
};

impl FileConversationStore {
    /// Saves `tree` to `<conv_dir>/snapshot.json` sealed in an `FLMZ` compressed binary envelope.
    ///
    /// # Errors
    /// Returns [`ChatError`] if serialization, encryption, or atomic file write fails.
    pub async fn save_compressed_snapshot(
        &self,
        id: &ConversationId,
        tree: &ConversationTree,
    ) -> Result<(), ChatError> {
        let path = self.snapshot_path(id);
        let json_bytes = serde_json::to_vec(tree)?;
        let compressed = compress_flmz(&json_bytes);
        let to_write = if let Some(c) = self.cipher() {
            c.encrypt(&compressed)?
        } else {
            compressed
        };
        atomic_write_file(&path, &to_write).await
    }

    /// Returns `true` if the on-disk snapshot for `id` is stored in an `FLMZ` compressed envelope.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decrypting fails.
    pub async fn is_snapshot_compressed(&self, id: &ConversationId) -> Result<bool, ChatError> {
        let path = self.snapshot_path(id);
        if !Self::path_exists(&path).await {
            return Ok(false);
        }
        let bytes = tokio::fs::read(&path).await?;
        let plain = if let Some(c) = self.cipher() {
            if crate::encryption::EncryptionCipher::is_encrypted_envelope(&bytes) {
                c.decrypt(&bytes)?
            } else {
                return Ok(false);
            }
        } else {
            bytes
        };
        Ok(is_flmz_compressed(&plain))
    }

    /// Enforces retention pruning on conversations older than `retention_days` relative to `now_secs`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or deleting conversations fails.
    pub async fn enforce_retention(
        &self,
        retention_days: u32,
        now_secs: u64,
    ) -> Result<usize, ChatError> {
        if retention_days == 0 {
            return Ok(0);
        }
        let cfg = SessionConfig {
            retention_days,
            compress_after_days: 0,
            compression_mode: TrajectoryCompressionMode::Off,
            artifact_cleanup_policy: ArtifactCleanupPolicy::KeepAll,
            preserve_bookmarked_conversations: false,
            prune_unreferenced_attachments: false,
            ..SessionConfig::default()
        };
        let report = self.run_maintenance(&cfg, now_secs).await?;
        Ok(report.removed_conversations)
    }

    /// Runs scalable batched trajectory maintenance (`compress`, `retention`, `artifact cleanup`, `attachment GC`)
    /// relative to current system time.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn run_maintenance_now(
        &self,
        config: &SessionConfig,
    ) -> Result<MaintenanceReport, ChatError> {
        self.run_maintenance(config, crate::types::current_timestamp_secs())
            .await
    }

    /// Runs scalable batched trajectory maintenance (`compress`, `retention`, `artifact cleanup`, `attachment GC`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn run_maintenance(
        &self,
        config: &SessionConfig,
        now_secs: u64,
    ) -> Result<MaintenanceReport, ChatError> {
        let summaries = self.load_index().await?;
        let mut report = MaintenanceReport {
            scanned_conversations: summaries.len(),
            ..MaintenanceReport::default()
        };
        if summaries.is_empty() {
            return Ok(report);
        }

        let plan = build_maintenance_plan(
            summaries,
            config,
            now_secs,
            &HashSet::new(),
            &HashSet::new(),
        );
        report.preserved_bookmarked_conversations = plan.preserved_bookmarked;

        let batch_size = config.maintenance_batch_size.max(1);
        self.remove_expired_file_conversations(&plan, batch_size, &mut report)
            .await?;
        self.compact_eligible_file_conversations(&plan, config, batch_size, &mut report)
            .await?;

        if config.prune_unreferenced_attachments {
            self.gc_file_store_attachments(&plan, &mut report).await?;
        }

        Ok(report)
    }

    async fn remove_expired_file_conversations(
        &self,
        plan: &super::MaintenancePlan,
        batch_size: usize,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        for chunk in plan.to_remove.chunks(batch_size) {
            for conv_id in chunk {
                let dir = self.conversation_dir(conv_id);
                if Self::path_exists(&dir).await {
                    let snap_p = self.snapshot_path(conv_id);
                    let ev_p = self.events_path(conv_id);
                    let snap_len = tokio::fs::metadata(&snap_p).await.map_or(0, |m| m.len());
                    let ev_len = tokio::fs::metadata(&ev_p).await.map_or(0, |m| m.len());
                    tokio::fs::remove_dir_all(&dir).await?;
                    report.reclaimed_bytes = report
                        .reclaimed_bytes
                        .saturating_add(snap_len.saturating_add(ev_len));
                }
                report.removed_conversations = report.removed_conversations.saturating_add(1);
            }
            report.batch_commits = report.batch_commits.saturating_add(1);
        }
        if !plan.to_remove.is_empty() {
            self.save_index(&plan.surviving_summaries).await?;
        }
        Ok(())
    }

    async fn compact_eligible_file_conversations(
        &self,
        plan: &super::MaintenancePlan,
        config: &SessionConfig,
        batch_size: usize,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        for chunk in plan.to_compact.chunks(batch_size) {
            for (conv_id, should_compress, should_remove_artifacts) in chunk {
                self.compact_single_file_conversation(
                    conv_id,
                    *should_compress,
                    *should_remove_artifacts,
                    config,
                    report,
                )
                .await?;
            }
            report.batch_commits = report.batch_commits.saturating_add(1);
        }
        Ok(())
    }

    async fn compact_single_file_conversation(
        &self,
        conv_id: &ConversationId,
        should_compress: bool,
        should_remove_artifacts: bool,
        config: &SessionConfig,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        let events_path = self.events_path(conv_id);
        let has_events = Self::path_exists(&events_path).await
            && tokio::fs::metadata(&events_path)
                .await
                .is_ok_and(|m| m.len() > 0);
        let already_flmz = matches!(self.is_snapshot_compressed(conv_id).await, Ok(true));
        if already_flmz
            && !has_events
            && !should_remove_artifacts
            && !config.compression_mode.is_aggressive()
        {
            report.already_compressed_conversations =
                report.already_compressed_conversations.saturating_add(1);
            return Ok(());
        }

        let snap_path = self.snapshot_path(conv_id);
        let before_snap_bytes = tokio::fs::metadata(&snap_path).await.map_or(0, |m| m.len());
        let before_ev_bytes = tokio::fs::metadata(&events_path)
            .await
            .map_or(0, |m| m.len());

        let Ok(mut tree) = self.materialize_conversation(conv_id).await else {
            return Ok(());
        };
        let events = if has_events {
            match self.load_events(conv_id).await {
                Ok(evs) => evs,
                Err(err) => {
                    tracing::debug!(conv = %conv_id, error = %err, "failed loading events during file maintenance");
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        let mode = if should_compress {
            config.compression_mode
        } else {
            TrajectoryCompressionMode::Off
        };
        let stats = compact_conversation_tree(
            &mut tree,
            mode,
            config.artifact_cleanup_policy,
            should_remove_artifacts,
            usize::try_from(config.max_artifact_versions).unwrap_or(3),
            &HashSet::new(),
        );

        if should_compress {
            self.save_compressed_snapshot(conv_id, &tree).await?;
            if Self::path_exists(&events_path).await {
                tokio::fs::remove_file(&events_path).await?;
            }
            report.compressed_conversations = report.compressed_conversations.saturating_add(1);
            report.pruned_event_records = report.pruned_event_records.saturating_add(events.len());
        } else {
            self.save_snapshot(conv_id, &tree).await?;
        }

        let after_snap_bytes = tokio::fs::metadata(&snap_path).await.map_or(0, |m| m.len());
        let saved_disk = before_snap_bytes
            .saturating_add(before_ev_bytes)
            .saturating_sub(after_snap_bytes);

        report.pruned_branch_nodes = report
            .pruned_branch_nodes
            .saturating_add(stats.pruned_branch_nodes);
        report.truncated_payloads = report
            .truncated_payloads
            .saturating_add(stats.truncated_payloads);
        report.removed_artifacts = report
            .removed_artifacts
            .saturating_add(stats.removed_artifacts);
        report.pruned_artifact_versions = report
            .pruned_artifact_versions
            .saturating_add(stats.pruned_artifact_versions);
        report.reclaimed_bytes = report
            .reclaimed_bytes
            .saturating_add(saved_disk.max(stats.reclaimed_bytes));
        Ok(())
    }

    async fn gc_file_store_attachments(
        &self,
        plan: &super::MaintenancePlan,
        report: &mut MaintenanceReport,
    ) -> Result<(), ChatError> {
        let attachment_store = crate::attachments::AttachmentStore::new(
            self.base_dir(),
            crate::attachments::DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        let blobs = attachment_store.list_blobs().await?;
        if blobs.is_empty() {
            return Ok(());
        }
        let mut active_hashes = HashSet::new();
        for summary in &plan.surviving_summaries {
            match self.materialize_conversation(&summary.id).await {
                Ok(tree) => {
                    for node in tree.nodes.values() {
                        for att in &node.attachments {
                            active_hashes.insert(att.hash.clone());
                        }
                    }
                }
                Err(err) => {
                    tracing::error!(
                        "failed loading conversation '{}' during attachment GC, aborting GC: {err}",
                        summary.id
                    );
                    return Err(err);
                }
            }
        }
        let gc = attachment_store
            .gc_unreferenced_attachments(&active_hashes)
            .await?;
        report.deleted_attachment_blobs = gc.deleted_blobs;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(gc.freed_bytes);
        Ok(())
    }
}

impl crate::app::ChatApp {
    /// Runs scalable trajectory compression, artifact cleanup, and retention pruning using the
    /// active `[session]` configuration (`ConfigService`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if communicating with the store actor or executing maintenance fails.
    pub async fn run_maintenance(&self) -> Result<MaintenanceReport, ChatError> {
        let session_cfg = self.inner().config_service.loader().load().map_or_else(
            |_unused| SessionConfig::default(),
            |resolved| resolved.config.session,
        );
        self.run_maintenance_with_config(&session_cfg, crate::types::current_timestamp_secs())
            .await
    }

    /// Runs scalable trajectory compression, artifact cleanup, and retention pruning with an
    /// explicit [`SessionConfig`] and timestamp `now_secs`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the store actor fails.
    pub async fn run_maintenance_with_config(
        &self,
        config: &SessionConfig,
        now_secs: u64,
    ) -> Result<MaintenanceReport, ChatError> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.inner()
            .actor_tx
            .send(crate::store_actor::ActorCommand::RunMaintenance {
                config: Box::new(config.clone()),
                now_secs,
                reply: tx,
            })
            .await
            .map_err(|err| ChatError::Store {
                details: format!("failed sending RunMaintenance to store actor: {err}"),
            })?;
        rx.await.map_err(|err| ChatError::Store {
            details: format!("store actor dropped RunMaintenance reply channel: {err}"),
        })?
    }
}

/// Runs trajectory maintenance (compression, artifact cleanup, retention) during `ChatApp::open` startup.
pub(crate) async fn run_startup_maintenance(
    store: &dyn ConversationStore,
    cfg: &crate::app::ChatConfig,
    config_service: &crate::config_service::ConfigService,
) {
    let mut session_cfg = match config_service.snapshot() {
        Ok(snap) => {
            let mut s = snap.config.session;
            if s.retention_days == 0
                && let Some(storage_days) = snap.config.storage.retention_days
            {
                s.retention_days = storage_days;
            }
            s
        }
        Err(err) => {
            tracing::warn!("failed to load config snapshot for maintenance on startup: {err}");
            SessionConfig::default()
        }
    };
    if let Some(override_days) = cfg.retention_days {
        session_cfg.retention_days = override_days;
    }

    let now = crate::types::current_timestamp_secs();
    if session_cfg.retention_days > 0
        && session_cfg.max_retained_conversations == 0
        && (session_cfg.compress_after_days == 0 || !session_cfg.compression_mode.is_enabled())
    {
        if let Err(err) = store
            .enforce_retention(session_cfg.retention_days, now)
            .await
        {
            tracing::warn!(error = %err, "Failed to enforce storage retention policy on startup");
        }
    } else if (session_cfg.retention_days > 0
        || session_cfg.max_retained_conversations > 0
        || (session_cfg.compress_after_days > 0 && session_cfg.compression_mode.is_enabled())
        || session_cfg.artifact_cleanup_policy.removes_all_artifacts())
        && let Err(err) = store.run_maintenance(&session_cfg, now).await
    {
        tracing::warn!(error = %err, "Failed to run trajectory maintenance on startup");
    }
}
