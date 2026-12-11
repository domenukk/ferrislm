use std::path::{Path, PathBuf};

use flm_agent::InferenceBackend;

use super::{
    DOWNLOAD_CANCELLED_MESSAGE, HubDownloadOptions, cancel_registered_download,
    map_hub_progress_to_operation,
    operation_progress::{
        DeleteDownloadGuards, DeleteModelLockState, acquire_model_download_lock,
        acquire_model_download_lock_by_key, canonical_download_cancel_key,
        entry_is_direct_child_of_base, entry_is_inside_base, is_single_normal_segment,
        push_unique_ci,
    },
    record_global_operation_progress,
};
use crate::{
    app::ChatApp,
    catalogue::{ModelCatalogue, ModelEntry, ModelStatus},
    error::ChatError,
};

const URI_PREFIX_OLLAMA: &str = "ollama://";
const EXT_GGUF_LOWER: &str = "gguf";
const UNREGISTERED_PARTIAL_SUFFIXES: [&str; 6] = [
    ".part",
    ".part.meta",
    ".part.pad",
    ".gguf.part",
    ".gguf.part.meta",
    ".gguf.part.pad",
];

fn push_hub_aliases_for_delete(out: &mut Vec<String>, raw: &str, include_unqualified_folder: bool) {
    if let Some(resolved_alias) = flm_get::resolve_short_alias(raw) {
        push_unique_ci(out, resolved_alias);
    }
    match flm_get::HubSource::parse(raw) {
        Ok(source) => {
            let owner = source.repo_id.owner();
            let name = source.repo_id.name();
            push_unique_ci(out, &source.repo_id.to_string());
            push_unique_ci(out, &format!("{owner}__{name}"));
            push_unique_ci(out, &format!("{owner}--{name}"));
            if include_unqualified_folder {
                push_unique_ci(out, source.repo_id.folder_name());
            }
        }
        Err(err) => {
            tracing::trace!(raw, error = %err, "id is not a Hub source during delete alias expansion");
        }
    }
}

fn collect_deleted_model_match_ids(
    requested: &str,
    entry: Option<&ModelEntry>,
    base_dir: &Path,
) -> Vec<String> {
    let mut out = Vec::new();
    let trimmed = requested.trim();
    let allow_unqualified_entry = entry.is_some_and(|e| {
        entry_is_direct_child_of_base(base_dir, &e.path)
            && !e.id.contains('/')
            && !e.id.contains('\\')
            && !e.id.contains("__")
            && !e.id.contains("--")
    });
    let allow_unqualified_requested = entry.is_none() || allow_unqualified_entry;
    push_unique_ci(&mut out, trimmed);
    if is_single_normal_segment(trimmed)
        && allow_unqualified_requested
        && Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_LOWER))
        && let Some(stem) = Path::new(trimmed).file_stem().and_then(|s| s.to_str())
    {
        push_unique_ci(&mut out, stem);
    }
    if trimmed.starts_with(URI_PREFIX_OLLAMA) {
        match flm_get::ModelSourceUri::parse(trimmed) {
            Ok(uri) => match flm_get::OllamaModelRef::from_uri(&uri) {
                Ok(model_ref) => push_unique_ci(&mut out, &model_ref.local_dir_name()),
                Err(err) => {
                    tracing::trace!(trimmed, error = %err, "Failed resolving Ollama model ref during delete");
                }
            },
            Err(err) => {
                tracing::trace!(trimmed, error = %err, "Failed parsing Ollama URI during delete");
            }
        }
    }
    push_hub_aliases_for_delete(&mut out, trimmed, allow_unqualified_requested);
    if let Some(e) = entry {
        push_unique_ci(&mut out, &e.id);
        push_unique_ci(&mut out, &e.path.to_string_lossy());
        if allow_unqualified_entry && let Some(fname) = e.path.file_name().and_then(|n| n.to_str())
        {
            push_unique_ci(&mut out, fname);
        }
        if allow_unqualified_entry
            && e.path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_LOWER))
            && let Some(stem) = e.path.file_stem().and_then(|s| s.to_str())
        {
            push_unique_ci(&mut out, stem);
        }
        push_hub_aliases_for_delete(&mut out, &e.id, allow_unqualified_entry);
    }
    out
}

fn matches_any_deleted_id(candidate: &str, match_ids: &[String]) -> bool {
    let trimmed = candidate.trim();
    !trimmed.is_empty()
        && match_ids
            .iter()
            .any(|deleted| deleted.eq_ignore_ascii_case(trimmed))
}

async fn dir_has_partial_or_failed_marker(dir: &Path) -> bool {
    for marker in [
        crate::catalogue::FILE_DOWNLOADING_MARKER,
        crate::catalogue::FILE_FAILED_MARKER,
    ] {
        match tokio::fs::try_exists(dir.join(marker)).await {
            Ok(true) => return true,
            Ok(false) => {}
            Err(err) => {
                tracing::debug!(dir = %dir.display(), marker, error = %err, "Failed checking marker in candidate partial dir");
            }
        }
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let mut rd = match tokio::fs::read_dir(&cur).await {
            Ok(rd) => rd,
            Err(err) => {
                tracing::debug!(dir = %cur.display(), error = %err, "Skipping unreadable directory during partial marker check");
                continue;
            }
        };
        loop {
            let entry = match rd.next_entry().await {
                Ok(Some(e)) => e,
                Ok(None) => break,
                Err(err) => {
                    tracing::debug!(dir = %cur.display(), error = %err, "Error enumerating candidate partial dir");
                    break;
                }
            };
            let entry_path = entry.path();
            let meta = match tokio::fs::symlink_metadata(&entry_path).await {
                Ok(m) => m,
                Err(err) => {
                    tracing::debug!(path = %entry_path.display(), error = %err, "Failed stat in candidate partial dir");
                    continue;
                }
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(entry_path);
            } else if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(flm_get::constants::PART_SUFFIX))
            {
                return true;
            }
        }
    }
    false
}

async fn cleanup_unregistered_partials_in_base(
    base_dir: &Path,
    match_ids: &[String],
    allow_unregistered_partial_dir: bool,
) {
    let canon_base = match tokio::fs::canonicalize(base_dir).await {
        Ok(canon) => canon,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        Err(err) => {
            tracing::warn!(
                base_dir = %base_dir.display(),
                error = %err,
                "Failed canonicalizing models_dir while cleaning unregistered partial artifacts"
            );
            return;
        }
    };

    for candidate in match_ids {
        if !is_single_normal_segment(candidate) {
            continue;
        }
        for suffix in UNREGISTERED_PARTIAL_SUFFIXES {
            let part_path = canon_base.join(format!("{candidate}{suffix}"));
            match tokio::fs::symlink_metadata(&part_path).await {
                Ok(meta) if meta.is_file() || meta.file_type().is_symlink() => {
                    if part_path.parent() == Some(canon_base.as_path())
                        && let Err(err) = tokio::fs::remove_file(&part_path).await
                        && err.kind() != std::io::ErrorKind::NotFound
                    {
                        tracing::warn!(
                            path = %part_path.display(),
                            error = %err,
                            "Failed removing unregistered partial download artifact"
                        );
                    }
                }
                Ok(_dir_meta) => {
                    tracing::trace!(
                        path = %part_path.display(),
                        "Skipping directory matching partial sidecar suffix"
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::warn!(
                        path = %part_path.display(),
                        error = %err,
                        "Failed inspecting unregistered partial download artifact"
                    );
                }
            }
        }
        if allow_unregistered_partial_dir {
            let dir_path = canon_base.join(candidate);
            match tokio::fs::symlink_metadata(&dir_path).await {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {
                    if !dir_has_partial_or_failed_marker(&dir_path).await {
                        continue;
                    }
                    match tokio::fs::canonicalize(&dir_path).await {
                        Ok(canon_dir)
                            if canon_dir.starts_with(&canon_base) && canon_dir != canon_base =>
                        {
                            if let Err(err) = tokio::fs::remove_dir_all(&canon_dir).await
                                && err.kind() != std::io::ErrorKind::NotFound
                            {
                                tracing::warn!(
                                    path = %canon_dir.display(),
                                    error = %err,
                                    "Failed removing unregistered partial model directory"
                                );
                            }
                        }
                        Ok(canon_dir) => {
                            tracing::warn!(
                                path = %canon_dir.display(),
                                base_dir = %canon_base.display(),
                                "Refused to remove unregistered directory outside models_dir"
                            );
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                        Err(err) => {
                            tracing::warn!(
                                path = %dir_path.display(),
                                error = %err,
                                "Failed canonicalizing unregistered partial model directory"
                            );
                        }
                    }
                }
                Ok(_other) => {
                    tracing::trace!(
                        path = %dir_path.display(),
                        "Skipping non-directory or symlink candidate during partial cleanup"
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::warn!(
                        path = %dir_path.display(),
                        error = %err,
                        "Failed inspecting candidate unregistered partial directory"
                    );
                }
            }
        }
    }
}

impl ChatApp {
    /// Ensures a model is ready for use, downloading it if necessary.
    ///
    /// Supports Hugging Face repos (with single-quant GGUF scoping and optional `:QUANT`),
    /// first-party aliases, and `ollama://` URIs.
    ///
    /// # Errors
    /// Returns `ChatError` if the model cannot be downloaded or found.
    ///
    /// # Panics
    /// This function does not panic.
    pub async fn ensure_model_ready<F>(
        &self,
        model_id_or_repo: &str,
        models_dir: &Path,
        mut progress_sink: Option<F>,
    ) -> Result<PathBuf, ChatError>
    where
        F: FnMut(flm_get::HubDownloadProgress) + Send + 'static,
    {
        if model_id_or_repo.trim().starts_with(URI_PREFIX_OLLAMA) {
            let uri = flm_get::ModelSourceUri::parse(model_id_or_repo).map_err(|e| {
                ChatError::Internal {
                    details: format!("Invalid Ollama model URI: {e}"),
                }
            })?;
            let model_ref =
                flm_get::OllamaModelRef::from_uri(&uri).map_err(|e| ChatError::Internal {
                    details: format!("Invalid Ollama model URI: {e}"),
                })?;
            let folder_name = model_ref.local_dir_name();
            let target_dir = models_dir.join(&folder_name);
            let is_ready = {
                let cat = self.inner.catalogue.read().await;
                cat.get_status(&folder_name) == ModelStatus::Ready
            };
            if is_ready && target_dir.exists() {
                return Ok(target_dir);
            }
            let client = self.hub_client_for_download(&HubDownloadOptions::default())?;
            let opts = flm_get::OllamaPullOptions::default();
            flm_get::ollama::pull_ollama_model_with_progress(
                &client,
                &uri,
                &target_dir,
                &opts,
                |prog| {
                    if let Some(f) = &mut progress_sink {
                        f(prog);
                    }
                },
            )
            .await
            .map_err(|e| ChatError::Internal {
                details: format!("Ollama pull failed: {e}"),
            })?;
            self.rescan_catalogue_after_download().await?;
            return Ok(target_dir);
        }

        let (source, requested_quant) = flm_get::hub::split_hf_source_and_quant(model_id_or_repo)
            .map_err(|e| ChatError::Internal {
            details: format!("Invalid model identifier: {e}"),
        })?;

        let is_short_alias = !model_id_or_repo.contains('/') && !model_id_or_repo.contains(':');
        let folder_override = is_short_alias.then_some(model_id_or_repo);
        let folder_name = folder_override.unwrap_or_else(|| source.repo_id.folder_name());
        let target_dir = models_dir.join(folder_name);
        let alt_target_dir = models_dir.join(source.repo_id.folder_name());

        let (is_ready_primary, is_ready_alt) = {
            let cat = self.inner.catalogue.read().await;
            (
                cat.get_status(folder_name) == ModelStatus::Ready,
                cat.get_status(source.repo_id.folder_name()) == ModelStatus::Ready,
            )
        };

        if is_ready_primary && target_dir.exists() {
            return Ok(target_dir);
        }
        if is_ready_alt && alt_target_dir.exists() {
            return Ok(alt_target_dir);
        }

        let client = self.hub_client_for_download(&HubDownloadOptions::default())?;

        let (path, _selected_gguf) = client
            .download_model_with_quant_cancel(
                &source,
                requested_quant.as_deref(),
                models_dir,
                folder_override,
                flm_get::DownloadCancel::never(),
                |prog| {
                    if let Some(f) = &mut progress_sink {
                        f(prog);
                    }
                },
            )
            .await
            .map_err(|e| ChatError::Internal {
                details: format!("Download failed: {e}"),
            })?;

        self.rescan_catalogue_after_download().await?;
        let ready_after_scan = {
            let cat = self.inner.catalogue.read().await;
            cat.get_status(folder_name).is_ready()
                || cat.get_status(source.repo_id.folder_name()).is_ready()
        };
        if !ready_after_scan {
            return Err(ChatError::ModelNotReady {
                model: model_id_or_repo.to_owned(),
                status: ModelStatus::Failed,
            });
        }

        Ok(path)
    }

    async fn rescan_catalogue_after_download(&self) -> Result<(), ChatError> {
        let (base_dir, scan_scope) = {
            let cat = self.inner.catalogue.read().await;
            (cat.base_dir().to_path_buf(), cat.scan_scope())
        };

        let mut new_cat = ModelCatalogue::with_scan_scope(base_dir, scan_scope);
        new_cat.scan().await.map_err(|e| ChatError::Internal {
            details: format!("Scan failed: {e}"),
        })?;

        let mut guard = self.inner.catalogue.write().await;
        for prev in guard.list_models() {
            crate::catalogue::invalidate_geometry_extras(&prev.id);
        }
        for next in new_cat.list_models() {
            crate::catalogue::invalidate_geometry_extras(&next.id);
        }
        *guard = new_cat;
        drop(guard);
        Ok(())
    }

    /// Retrieves the current lifecycle status of a model across all 3 runtime families
    /// (`OsSystem`, `LocalWeights`, and `CloudApi`).
    pub async fn model_status(&self, model: &str) -> ModelStatus {
        let snapshot_opt = match self.inner.config_service.snapshot() {
            Ok(snap) => Some(snap),
            Err(snap_err) => {
                tracing::warn!(
                    error = %snap_err,
                    "config snapshot unavailable while querying model status"
                );
                None
            }
        };
        if let Some(preset) = flm_config::OsSystemProviderPreset::from_id_or_slug(model) {
            let is_enabled = snapshot_opt
                .as_ref()
                .and_then(|s| s.config.model_tiers.find_os_system_model(model))
                .is_some();
            if !is_enabled {
                return ModelStatus::Failed;
            }
            return crate::os_system_backend::global_os_system_runtime_registry()
                .status_for(preset)
                .to_catalogue_status();
        }
        if snapshot_opt
            .as_ref()
            .and_then(|s| s.config.model_tiers.find_remote_model(model))
            .is_some()
        {
            return ModelStatus::Ready;
        }
        let lower_model = model.to_ascii_lowercase();
        let all_peers = snapshot_opt
            .as_ref()
            .map_or(&[][..], |s| s.config.placement.peers.as_slice())
            .iter()
            .chain(self.inner.config.agent_config.placement.peers.iter());
        let mut has_routing_peer = false;
        let mut matches_peer_slug = false;
        for peer in all_peers {
            if peer.roles.request_routing && !peer.url.trim().is_empty() {
                has_routing_peer = true;
                if peer.name.eq_ignore_ascii_case(model)
                    || lower_model.starts_with(&format!("{}/", peer.name.to_ascii_lowercase()))
                {
                    matches_peer_slug = true;
                }
            }
        }
        let is_configured_tier_on_peer = has_routing_peer
            && (!self
                .inner
                .config
                .agent_config
                .model_tiers
                .active
                .active_slots_for_model(model)
                .is_empty()
                || snapshot_opt.as_ref().is_some_and(|s| {
                    !s.config
                        .model_tiers
                        .active
                        .active_slots_for_model(model)
                        .is_empty()
                }));
        if matches_peer_slug || is_configured_tier_on_peer {
            return ModelStatus::Ready;
        }
        let cat = self.inner.catalogue.read().await;
        if let Some(entry) = cat.get_model(model) {
            return entry.status;
        }
        drop(cat);
        let mounted = self.inner.backend_router.model_id().trim();
        if !mounted.is_empty()
            && mounted != crate::names::MODEL_ID_UNCONFIGURED
            && mounted.eq_ignore_ascii_case(model)
        {
            return ModelStatus::Ready;
        }
        ModelStatus::Failed
    }

    /// Updates the lifecycle status for a model in the catalogue.
    pub async fn set_model_status(
        &self,
        model: &str,
        status: ModelStatus,
        message: Option<String>,
    ) {
        let is_ready = status.is_ready();
        self.inner
            .catalogue
            .write()
            .await
            .set_status(model, status, message);
        if is_ready {
            let drained = self.drain_queued_turns_if_ready().await;
            tracing::trace!(?drained, "drained queued turns after model became ready");
        }
    }

    fn evict_deleted_model_from_router(&self, match_ids: &[String]) {
        let router = &self.inner.backend_router;
        for id in match_ids {
            router.clear_model_quota_exhausted(id);
        }
        let active_b = router.active_backend();
        let active_is_remote = active_b.caps().execution_path == flm_agent::ExecutionPath::Remote;
        let active_matches =
            !active_is_remote && matches_any_deleted_id(active_b.model_id(), match_ids);
        let local_map = router.local_backends_snapshot();
        let map_has_match = local_map.iter().any(|(key, backend)| {
            matches_any_deleted_id(key, match_ids)
                || matches_any_deleted_id(backend.model_id(), match_ids)
        });
        let fallback_opt = router.local_fallback_backend();
        let fallback_matches = fallback_opt.as_ref().is_some_and(|fb| {
            fb.caps().execution_path != flm_agent::ExecutionPath::Remote
                && matches_any_deleted_id(fb.model_id(), match_ids)
        });
        if !active_matches && !map_has_match && !fallback_matches {
            return;
        }
        let surviving_locals: Vec<(String, std::sync::Arc<dyn InferenceBackend>)> = local_map
            .into_iter()
            .filter(|(key, backend)| {
                !matches_any_deleted_id(key, match_ids)
                    && !matches_any_deleted_id(backend.model_id(), match_ids)
            })
            .collect();
        let replacement: std::sync::Arc<dyn InferenceBackend> = if active_matches {
            std::sync::Arc::new(crate::HeadlessNoopBackend::new())
        } else {
            std::sync::Arc::clone(&active_b)
        };
        if let Err(err) = router.clear_local_backends(replacement) {
            tracing::warn!(
                error = %err,
                "Failed clearing deleted local model from BackendRouter"
            );
            return;
        }
        for (key, backend) in surviving_locals {
            router.register_local_model_backend(&key, backend);
        }
        if !active_matches
            && !active_is_remote
            && !matches_any_deleted_id(active_b.model_id(), match_ids)
        {
            router.set_local_fallback_backend(active_b);
        } else if let Some(fb) = fallback_opt
            && !fallback_matches
            && fb.caps().execution_path != flm_agent::ExecutionPath::Remote
        {
            router.set_local_fallback_backend(fb);
        }
    }

    async fn clear_deleted_model_config_and_presets(
        &self,
        match_ids: &[String],
        entry_path: Option<&Path>,
    ) {
        {
            let mut caller_tiers = self
                .inner
                .caller_model_tiers
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            for slot in flm_config::ModelTierSlot::LOCAL_TIERS {
                if caller_tiers
                    .active
                    .get(slot)
                    .is_some_and(|m| matches_any_deleted_id(m, match_ids))
                {
                    let prev = caller_tiers.active.assign_exclusive_slot(slot, None);
                    tracing::trace!(
                        ?slot,
                        ?prev,
                        "Cleared deleted model from caller_model_tiers"
                    );
                }
            }
            caller_tiers
                .local_tags
                .retain(|k, _v| !matches_any_deleted_id(k, match_ids));
        }

        let synced_cfg = match self.inner.config_service.snapshot() {
            Ok(snap) => {
                let matching_slots: Vec<flm_config::ModelTierSlot> =
                    flm_config::ModelTierSlot::LOCAL_TIERS
                        .into_iter()
                        .filter(|&slot| {
                            snap.config
                                .model_tiers
                                .active
                                .get(slot)
                                .is_some_and(|m| matches_any_deleted_id(m, match_ids))
                        })
                        .collect();
                let default_model_matches = snap
                    .config
                    .backends
                    .local
                    .default_model
                    .as_deref()
                    .is_some_and(|m| matches_any_deleted_id(m, match_ids));
                let model_path_matches = snap
                    .config
                    .backends
                    .local
                    .model_path
                    .as_deref()
                    .is_some_and(|p| {
                        matches_any_deleted_id(p, match_ids)
                            || entry_path.is_some_and(|ep| Path::new(p) == ep)
                    });

                if default_model_matches || model_path_matches {
                    let mut updated_cfg = snap.config.clone();
                    if default_model_matches {
                        updated_cfg.backends.local.default_model = None;
                    }
                    if model_path_matches {
                        updated_cfg.backends.local.model_path = None;
                    }
                    for &slot in &matching_slots {
                        let prev = updated_cfg
                            .model_tiers
                            .active
                            .assign_exclusive_slot(slot, None);
                        tracing::trace!(?slot, ?prev, "Cleared deleted local model tier slot");
                    }
                    match self
                        .inner
                        .config_service
                        .hot_reload()
                        .commit_updated_config(&updated_cfg)
                    {
                        Ok(updated_snap) => updated_snap.config,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "Failed persisting cleared local default_model/tiers after delete_model"
                            );
                            updated_cfg
                        }
                    }
                } else if !matching_slots.is_empty() {
                    let patches: Vec<flm_config::ConfigPatch> = matching_slots
                        .into_iter()
                        .map(|slot| flm_config::ConfigPatch::ModelTierSlotActive {
                            slot,
                            model_id: None,
                        })
                        .collect();
                    match self
                        .inner
                        .config_service
                        .apply(flm_config::ConfigPatch::Batch(patches))
                        .await
                    {
                        Ok(updated_snap) => updated_snap.config,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "Failed clearing deleted local model tier slots via ConfigPatch"
                            );
                            snap.config
                        }
                    }
                } else {
                    snap.config
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Config snapshot unavailable while cleaning deleted model config"
                );
                self.config_snapshot()
            }
        };

        self.inner
            .sync_model_tier_and_subagent_backends(&synced_cfg);

        {
            let mut presets_guard = self.inner.presets.write().await;
            let mut mutated_presets = Vec::new();
            for mut preset in presets_guard.list() {
                let cleared_model = preset
                    .model
                    .take_if(|m| matches_any_deleted_id(m, match_ids))
                    .is_some();
                let cleared_advisor = preset
                    .advisor_model
                    .take_if(|adv| matches_any_deleted_id(&adv.model, match_ids))
                    .is_some();
                if cleared_model || cleared_advisor {
                    mutated_presets.push(preset);
                }
            }
            for cleared in mutated_presets {
                presets_guard.register(cleared);
            }
        }
    }

    async fn lock_and_resolve_model_for_delete(
        &self,
        trimmed: &str,
        cancelled_any: &mut bool,
    ) -> DeleteModelLockState {
        let req_key = canonical_download_cancel_key(trimmed);
        let req_lock = acquire_model_download_lock_by_key(&req_key);
        let primary = std::sync::Arc::clone(&req_lock).lock_owned().await;

        let (base_dir, entry_opt) = {
            let cat = self.inner.catalogue.read().await;
            (
                cat.base_dir().to_path_buf(),
                cat.get_model(trimmed).cloned(),
            )
        };
        let Some(ref entry) = entry_opt else {
            return DeleteModelLockState {
                guards: DeleteDownloadGuards::single(primary),
                base_dir,
                entry_opt: None,
            };
        };
        if !entry.id.eq_ignore_ascii_case(trimmed) {
            *cancelled_any |= cancel_registered_download(&entry.id);
        }
        let entry_key = canonical_download_cancel_key(&entry.id);
        if entry_key == req_key {
            return DeleteModelLockState {
                guards: DeleteDownloadGuards::single(primary),
                base_dir,
                entry_opt,
            };
        }
        let entry_lock = acquire_model_download_lock_by_key(&entry_key);
        if req_key < entry_key {
            let secondary = entry_lock.lock_owned().await;
            return DeleteModelLockState {
                guards: DeleteDownloadGuards::pair(primary, secondary),
                base_dir,
                entry_opt,
            };
        }
        drop(primary);
        let first = entry_lock.lock_owned().await;
        let second = req_lock.lock_owned().await;
        let (refreshed_base, refreshed_entry) = {
            let cat = self.inner.catalogue.read().await;
            (
                cat.base_dir().to_path_buf(),
                cat.get_model(trimmed).cloned(),
            )
        };
        DeleteModelLockState {
            guards: DeleteDownloadGuards::pair(first, second),
            base_dir: refreshed_base,
            entry_opt: refreshed_entry,
        }
    }

    /// Deletes a model from the catalogue, removes its managed files/partials on disk without
    /// holding the catalogue write lock across filesystem removal, evicts matching local entries
    /// from `backend_router`, clears matching active tiers / `backends.local.default_model` /
    /// preset references, and synchronizes subagent backends (`L191.A`).
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if `model` is empty or contains null bytes,
    /// [`ChatError::InvalidArgument`] if the entry points at the catalogue base directory itself,
    /// or [`ChatError::Io`] if file removal fails.
    pub async fn delete_model(&self, model: &str) -> Result<(), ChatError> {
        let trimmed = model.trim();
        if trimmed.is_empty() || model.contains('\0') {
            return Err(ChatError::MalformedId {
                details: "Model ID cannot be empty or contain null bytes".to_owned(),
            });
        }

        let mut cancelled_any = cancel_registered_download(trimmed);
        let DeleteModelLockState {
            guards: download_guards,
            base_dir,
            entry_opt,
        } = self
            .lock_and_resolve_model_for_delete(trimmed, &mut cancelled_any)
            .await;
        if cancelled_any {
            self.emit_operation_progress(crate::events::OperationProgress::new(
                crate::events::OperationKind::Download,
                0,
                0,
                crate::events::OperationStage::Cancelled,
            ));
        }

        let should_clean_partials = entry_opt
            .as_ref()
            .is_none_or(|e| entry_is_inside_base(&base_dir, &e.path));
        let match_ids = collect_deleted_model_match_ids(trimmed, entry_opt.as_ref(), &base_dir);
        if let Some(ref entry) = entry_opt {
            ModelCatalogue::delete_entry_on_disk_safely(&base_dir, entry).await?;
            let mut cat = self.inner.catalogue.write().await;
            let removed_entry = cat.remove_model(&entry.id);
            crate::catalogue::invalidate_geometry_extras(trimmed);
            cat.invalidate_scan_cache();
            drop(cat);
            tracing::trace!(
                removed = removed_entry.is_some(),
                model = trimmed,
                "Pruned model from catalogue"
            );
        }

        if should_clean_partials {
            cleanup_unregistered_partials_in_base(&base_dir, &match_ids, entry_opt.is_none()).await;
        }
        if entry_opt.is_none() {
            let mut cat = self.inner.catalogue.write().await;
            cat.invalidate_scan_cache();
            drop(cat);
        }

        self.evict_deleted_model_from_router(&match_ids);
        self.clear_deleted_model_config_and_presets(
            &match_ids,
            entry_opt.as_ref().map(|e| e.path.as_path()),
        )
        .await;
        download_guards.release();
        tokio::task::yield_now().await;
        Ok(())
    }

    /// Emits a structured [`crate::events::OperationProgress`] event onto the application broadcast channel
    /// and appends it to the process-wide operation progress history ring (`L80.H.7`).
    pub fn emit_operation_progress(&self, progress: crate::events::OperationProgress) {
        record_global_operation_progress(progress.clone());
        let chat_event = crate::events::ChatEvent::from(progress);
        if let Err(err) = self.inner.event_tx.send(chat_event) {
            tracing::trace!("no active ChatApp event subscribers for OperationProgress: {err}");
        }
    }

    /// Cancels an in-flight model download matching `id_or_url` (or `"*"` for all active downloads) (`L80.H.7`).
    ///
    /// Emits [`crate::events::OperationStage::Cancelled`] for [`crate::events::OperationKind::Download`] and returns
    /// `true` if an active or registered download was cancelled.
    #[must_use]
    pub fn cancel_download(&self, id_or_url: &str) -> bool {
        let cancelled = cancel_registered_download(id_or_url);
        self.emit_operation_progress(crate::events::OperationProgress::new(
            crate::events::OperationKind::Download,
            0,
            0,
            crate::events::OperationStage::Cancelled,
        ));
        cancelled
    }

    /// Builds the [`flm_get::HubClient`] for a download from the `[hub]` section of the active
    /// configuration snapshot layered over the process environment, then applies `options`
    /// (`L84.D.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the configuration snapshot is unavailable, `[hub]` is invalid,
    /// its token reference does not resolve, or an override is malformed.
    pub fn hub_client_for_download(
        &self,
        options: &HubDownloadOptions,
    ) -> Result<flm_get::HubClient, ChatError> {
        let snapshot = self.inner.config_service.snapshot()?;
        let mut config = flm_get::HubClientConfig::from_flm_config(&snapshot.config)?;
        if let Some(var_name) = &options.token_env {
            config = config.with_token_from_env(var_name)?;
        }
        if let Some(endpoint) = &options.endpoint {
            config = config.with_endpoint(endpoint)?;
        }
        Ok(flm_get::HubClient::with_config(config))
    }

    /// Queries Hugging Face Hub `/api/models` with size-bucket filtering (`4B`, `8B`, `<1B`, etc.)
    /// and sort order (`Trending`, `Downloads`, `Likes`, `LastModified`) (`L98.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the hub client configuration is invalid or the search query fails.
    pub async fn search_hub_models(
        &self,
        query: &flm_get::HubSearchQuery,
    ) -> Result<Vec<flm_get::HubModelSummary>, ChatError> {
        self.search_hub_models_with_options(query, &HubDownloadOptions::default())
            .await
    }

    /// Queries Hugging Face Hub `/api/models` with explicit per-request endpoint/token overrides (`L98.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the hub client configuration is invalid or the search query fails.
    pub async fn search_hub_models_with_options(
        &self,
        query: &flm_get::HubSearchQuery,
        options: &HubDownloadOptions,
    ) -> Result<Vec<flm_get::HubModelSummary>, ChatError> {
        let client = self.hub_client_for_download(options)?;
        Ok(client.search_models(query).await?)
    }

    /// Returns the static descriptor table of all [`flm_get::ModelSizeBucket`] filter chips (`L98.B.1`).
    #[must_use]
    pub const fn list_model_size_buckets() -> &'static [flm_get::ModelSizeBucketDescriptor] {
        flm_get::ModelSizeBucket::all_descriptors()
    }

    /// Downloads a model repository into the catalogue's base directory, updating its status and returning the [`ModelEntry`].
    ///
    /// Thin wrapper around [`Self::download_model_with_options`] without per-download overrides.
    ///
    /// # Errors
    /// Returns [`ChatError`] if downloading, inspection, or user cancellation occurs.
    pub async fn download_model(
        &self,
        id_or_url: &str,
        on_progress: impl FnMut(flm_get::HubDownloadProgress),
    ) -> Result<ModelEntry, ChatError> {
        self.download_model_with_options(id_or_url, &HubDownloadOptions::default(), on_progress)
            .await
    }

    /// Downloads a model repository with per-download hub overrides (`L84.D.1`, `L84.D.2`).
    ///
    /// The cancellation receiver registered for `id_or_url` is handed to `flm-get` as a
    /// [`flm_get::DownloadCancel`], so [`Self::cancel_download`] stops the transfer loop itself
    /// (partial file removed, `.downloading` marker replaced) instead of merely dropping the
    /// future.
    ///
    /// # Errors
    /// Returns [`ChatError::Cancelled`] if the download was cancelled, or [`ChatError`] if the
    /// hub client cannot be configured or downloading / inspection fails.
    pub async fn download_model_with_options(
        &self,
        id_or_url: &str,
        options: &HubDownloadOptions,
        mut on_progress: impl FnMut(flm_get::HubDownloadProgress),
    ) -> Result<ModelEntry, ChatError> {
        let single_flight_lock = acquire_model_download_lock(id_or_url);
        let _download_guard = single_flight_lock.lock().await;
        if let Some(existing) = self
            .inner
            .catalogue
            .read()
            .await
            .get_model(id_or_url)
            .cloned()
            && existing.status.is_ready()
            && existing.disk_usage_bytes > 0
        {
            return Ok(existing);
        }

        let (cancel_gen, cancel_rx) =
            super::operation_progress::register_download_cancellation_guarded(id_or_url);
        let cancel = flm_get::DownloadCancel::from_watch(cancel_rx);
        let client = match self.hub_client_for_download(options) {
            Ok(client) => client,
            Err(err) => {
                super::operation_progress::unregister_download_cancellation_guarded(
                    id_or_url, cancel_gen,
                );
                return Err(err);
            }
        };
        let base_dir = self.inner.catalogue.read().await.base_dir().to_path_buf();
        self.emit_operation_progress(crate::events::OperationProgress::new(
            crate::events::OperationKind::Download,
            0,
            0,
            crate::events::OperationStage::FetchingManifest,
        ));

        let app_for_progress = self.clone();
        let outcome = crate::catalogue::download_model_to_dir_with_client(
            &client,
            &base_dir,
            id_or_url,
            cancel,
            move |hub_prog| {
                let (done, total, stage) = map_hub_progress_to_operation(&hub_prog);
                app_for_progress.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Download,
                    done,
                    total,
                    stage,
                ));
                on_progress(hub_prog);
            },
        )
        .await;
        super::operation_progress::unregister_download_cancellation_guarded(id_or_url, cancel_gen);
        self.finish_download(id_or_url, outcome).await
    }

    /// Records the outcome of a finished download in the catalogue and on the event channel:
    /// success registers the entry and emits `Completed`, a cooperative cancellation marks the
    /// model `Failed` with [`DOWNLOAD_CANCELLED_MESSAGE`] and emits `Cancelled`, any other error
    /// emits `Failed`.
    async fn finish_download(
        &self,
        id_or_url: &str,
        outcome: Result<ModelEntry, ChatError>,
    ) -> Result<ModelEntry, ChatError> {
        match outcome {
            Ok(entry) => {
                self.inner
                    .catalogue
                    .write()
                    .await
                    .register_model(entry.clone());
                self.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Download,
                    entry.disk_usage_bytes,
                    entry.disk_usage_bytes,
                    crate::events::OperationStage::Completed,
                ));
                let drained = self.drain_queued_turns_if_ready().await;
                tracing::trace!(
                    ?drained,
                    "drained queued turns after hub download completed"
                );
                Ok(entry)
            }
            Err(err @ ChatError::Cancelled { .. }) => {
                self.set_model_status(
                    id_or_url,
                    ModelStatus::Failed,
                    Some(DOWNLOAD_CANCELLED_MESSAGE.to_owned()),
                )
                .await;
                self.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Download,
                    0,
                    0,
                    crate::events::OperationStage::Cancelled,
                ));
                Err(err)
            }
            Err(err) => {
                self.emit_operation_progress(crate::events::OperationProgress::new(
                    crate::events::OperationKind::Download,
                    0,
                    0,
                    crate::events::OperationStage::Failed {
                        reason: err.to_string(),
                    },
                ));
                Err(err)
            }
        }
    }

    /// Returns the cached catalogue entries when still within [`crate::catalogue::CATALOGUE_SCAN_CACHE_TTL`],
    /// or walks the filesystem outside the `catalogue.write()` lock so concurrent readers never stall.
    ///
    /// # Errors
    /// Returns [`ChatError`] on directory traversal error.
    pub(crate) async fn scan_catalogue_if_stale_unlocked(
        &self,
    ) -> Result<Vec<ModelEntry>, ChatError> {
        let (base_dir, scan_scope, expected_gen) = {
            let cat = self.inner.catalogue.read().await;
            if cat.is_scan_fresh() {
                return Ok(cat.list_models());
            }
            (
                cat.base_dir().to_path_buf(),
                cat.scan_scope(),
                cat.mutation_gen(),
            )
        };
        let scanned = ModelCatalogue::scan_directory_entries(&base_dir, scan_scope).await?;
        let (applied, list) = {
            let mut cat = self.inner.catalogue.write().await;
            let applied = cat.apply_scanned_entries_if_gen_matches(expected_gen, &scanned);
            (applied, cat.list_models())
        };
        tracing::trace!(
            applied,
            count = scanned.len(),
            "Unlocked stale catalogue scan completed"
        );
        Ok(list)
    }

    /// Rescans installed model directories outside the `catalogue.write()` lock.
    ///
    /// # Errors
    /// Returns [`ChatError`] on directory traversal error.
    pub async fn scan_catalogue(&self) -> Result<Vec<ModelEntry>, ChatError> {
        let (base_dir, scan_scope, expected_gen) = {
            let cat = self.inner.catalogue.read().await;
            (
                cat.base_dir().to_path_buf(),
                cat.scan_scope(),
                cat.mutation_gen(),
            )
        };
        let scanned = ModelCatalogue::scan_directory_entries(&base_dir, scan_scope).await?;
        let applied = self
            .inner
            .catalogue
            .write()
            .await
            .apply_scanned_entries_if_gen_matches(expected_gen, &scanned);
        tracing::trace!(
            applied,
            count = scanned.len(),
            "Unlocked forced catalogue scan completed"
        );
        Ok(scanned)
    }

    /// Returns the currently active or default ready model identifier, if available.
    pub async fn selected_model(&self) -> Option<String> {
        let default_preset = self.inner.config.default_preset.clone();
        Some(self.resolve_target_model(&default_preset).await)
    }

    /// Validates that a target model is in ready state.
    ///
    /// # Errors
    /// Returns [`ChatError::ModelNotReady`] if the model is not ready.
    pub async fn validate_model_ready(&self, model: &str) -> Result<(), ChatError> {
        if self.inner.backend_router.caps().execution_path == flm_agent::ExecutionPath::Remote {
            return Ok(());
        }
        let status = self.model_status(model).await;
        if !status.is_ready() {
            return Err(ChatError::ModelNotReady {
                model: model.to_owned(),
                status,
            });
        }
        Ok(())
    }
}
