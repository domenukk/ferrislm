#![forbid(unsafe_code)]
//! Model catalogue, downloading, repacking, and lifecycle management API.

use std::sync::Arc;

use flm_chat::{
    ChatError,
    models::{CatalogueListing, HubDownloadOptions},
};

use crate::{
    api::dto::{DownloadProgress, ModelCatalogueEntry, ModelInstallState},
    frb_generated::StreamSink,
    names::{
        MIN_PROGRESS_EMIT_INTERVAL, OS_SYSTEM_MODEL_PREFIX, REMOTE_MODEL_PREFIX, TARGET_FLM_FFI,
    },
    state::{get_app, run_boundary_async},
};

/// Lists installed checkpoints merged with known downloadable hub aliases.
///
/// # Errors
/// Returns [`ChatError`] if the app is not initialised or the models directory cannot be scanned.
pub async fn list_models() -> Result<Vec<ModelCatalogueEntry>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let rows = app.list_catalogue().await?;
        let mounted_dir = crate::state::get_mounted_model_dir();
        let mounted_name = mounted_dir
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(str::to_owned);
        let mut entries: Vec<ModelCatalogueEntry> =
            rows.into_iter().map(map_catalogue_listing).collect();
        if let Some(ref active_id) = mounted_name {
            entries.sort_by_key(|entry| !entry.id.eq_ignore_ascii_case(active_id));
        }
        Ok(entries)
    })
    .await
}

fn map_catalogue_listing(row: CatalogueListing) -> ModelCatalogueEntry {
    let runtime_family = row.runtime_family().as_str().to_owned();
    let provider_label = row.provider_label();
    let app_ram_overhead_bytes = row.app_ram_overhead_bytes();
    let spec = row.installed.as_ref().and_then(|e| e.spec.as_ref());
    let probed_card = if spec.is_none() {
        row.installed.as_ref().map(|entry| {
            flm_chat::catalogue::ModelCard::from_entry(
                entry,
                flm_chat::catalogue::ModelResidency::Unloaded,
                flm_chat::catalogue::ModelMeasurements::Unmeasured,
                flm_agent::capabilities::ModelCapabilities::default(),
            )
        })
    } else {
        None
    };
    let architecture = spec.map(|s| s.arch.as_str().to_owned()).or_else(|| {
        probed_card
            .as_ref()
            .and_then(|c| c.skeleton_architecture().or_else(|| c.architecture()))
    });
    let num_hidden_layers = spec.map(|s| s.dims.num_hidden_layers as u64).or_else(|| {
        probed_card
            .as_ref()
            .and_then(|c| (c.geometry.layers > 0).then_some(c.geometry.layers as u64))
    });
    ModelCatalogueEntry {
        id: row.id,
        display_name: row.display_name,
        runtime_family,
        provider_label,
        app_ram_overhead_bytes,
        size_tag: row.size_tag,
        hub_repo: row.hub_repo,
        install_state: if row.remote_endpoint.is_some() {
            ModelInstallState::Ready
        } else {
            row.installed
                .as_ref()
                .map_or(ModelInstallState::NotInstalled, |e| e.status.into())
        },
        status_message: row
            .installed
            .as_ref()
            .and_then(|e| e.status_message.clone()),
        local_path: row
            .installed
            .as_ref()
            .filter(|e| e.path.is_dir() || e.path.is_file())
            .map(|e| e.path.display().to_string()),
        disk_usage_bytes: row.weight_bytes,
        architecture,
        num_hidden_layers,
        quantization: spec.map(|s| s.quant.into()),
        supports_vision: row.modality.supports_vision,
        supports_audio: row.modality.supports_audio,
        supports_thinking: row.modality.supports_thinking,
        supports_tools: row.modality.supports_tools,
    }
}

/// Downloads, verifies, and repacks a model checkpoint, streaming progress frames.
///
/// # Errors
/// Returns [`ChatError`] only if the application is not initialized; download and validation
/// errors are delivered as `DownloadProgress::Failed` frames over `sink` so that FRB's
/// `unawaited` stream task wrapper in Dart does not raise an unhandled zone exception.
pub async fn download_model(
    id: String,
    sink: StreamSink<DownloadProgress>,
) -> Result<(), ChatError> {
    download_model_with_options(id, sink, None, None).await
}

fn emit_download_progress(sink: &StreamSink<DownloadProgress>, evt: DownloadProgress) {
    if let Err(err) = sink.add(evt) {
        tracing::debug!(target: TARGET_FLM_FFI, "failed to stream download progress: {err:?}");
    }
}

async fn try_mount_os_or_ready_model(
    app: &Arc<flm_chat::ChatApp>,
    id: &str,
    sink: &StreamSink<DownloadProgress>,
) -> bool {
    let trimmed = id.trim();
    let tier_mount_res = {
        let mount_guard = crate::mount::MOUNT_MUTEX
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        let res = app.mount_tier_target_backend(trimmed);
        drop(mount_guard);
        res
    };
    match tier_mount_res {
        Ok(true) => {
            let is_os = trimmed
                .to_ascii_lowercase()
                .starts_with(OS_SYSTEM_MODEL_PREFIX);
            let scheme = if is_os { "os" } else { "remote" };
            emit_download_progress(
                sink,
                DownloadProgress::Ready {
                    path: format!("{scheme}://{trimmed}"),
                    bytes_on_disk: 0,
                },
            );
            return true;
        }
        Ok(false) => {
            if trimmed
                .to_ascii_lowercase()
                .starts_with(REMOTE_MODEL_PREFIX)
                && let Ok(rows) = app.list_catalogue().await
                && rows
                    .iter()
                    .any(|r| r.id.eq_ignore_ascii_case(trimmed) && r.remote_endpoint.is_some())
            {
                emit_download_progress(
                    sink,
                    DownloadProgress::Ready {
                        path: format!("remote://{trimmed}"),
                        bytes_on_disk: 0,
                    },
                );
                return true;
            }
        }
        Err(err) => {
            emit_download_progress(
                sink,
                DownloadProgress::Failed {
                    error: err.to_string(),
                },
            );
            return true;
        }
    }
    if crate::mount::looks_like_local_disk_path(trimmed) {
        match crate::mount::validate_local_disk_checkpoint(trimmed) {
            Ok((mount_path, disk_bytes)) => {
                let already_mounted =
                    crate::state::get_mounted_model_dir().as_deref() == Some(mount_path.as_path());
                if !already_mounted
                    && let Err(err) =
                        crate::mount::mount_local_model_dir(app, mount_path.clone()).await
                {
                    tracing::warn!(
                        target: TARGET_FLM_FFI,
                        "failed to mount external local checkpoint {trimmed}: {err}"
                    );
                    emit_download_progress(
                        sink,
                        DownloadProgress::Failed {
                            error: err.to_string(),
                        },
                    );
                    return true;
                }
                emit_download_progress(
                    sink,
                    DownloadProgress::Ready {
                        path: mount_path.display().to_string(),
                        bytes_on_disk: disk_bytes,
                    },
                );
                return true;
            }
            Err(err) => {
                emit_download_progress(
                    sink,
                    DownloadProgress::Failed {
                        error: err.to_string(),
                    },
                );
                return true;
            }
        }
    }
    if app.model_status(id).await.is_ready() {
        let entry_opt = app.catalogue().read().await.get_model(id).cloned();
        if let Some(entry) = entry_opt
            && (entry.path.is_dir() || entry.path.is_file())
            && entry.disk_usage_bytes > 0
        {
            let already_mounted =
                crate::state::get_mounted_model_dir().as_deref() == Some(entry.path.as_path());
            if !already_mounted
                && let Err(err) = crate::mount::mount_local_model_dir(app, entry.path.clone()).await
            {
                tracing::warn!(target: TARGET_FLM_FFI, "failed to mount ready model {id}: {err}");
                emit_download_progress(
                    sink,
                    DownloadProgress::Failed {
                        error: err.to_string(),
                    },
                );
                return true;
            }
            emit_download_progress(
                sink,
                DownloadProgress::Ready {
                    path: entry.path.display().to_string(),
                    bytes_on_disk: entry.disk_usage_bytes,
                },
            );
            return true;
        }
    }
    false
}

fn handle_hub_download_progress_frame(
    hub_progress: flm_get::HubDownloadProgress,
    sink: &StreamSink<DownloadProgress>,
    last_downloading_emit: &mut Option<std::time::Instant>,
    emitted_failed: &mut bool,
) {
    let is_milestone = hub_progress.is_unthrottled_milestone();
    if hub_progress.is_degraded_or_retrying() {
        tracing::warn!(target: TARGET_FLM_FFI, "{}", hub_progress.format_cli_line());
    } else if is_milestone {
        tracing::info!(target: TARGET_FLM_FFI, "{}", hub_progress.format_cli_line());
    }
    let Some(evt) = map_hub_progress(hub_progress) else {
        return;
    };
    match &evt {
        DownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            ..
        } => {
            let is_boundary = is_milestone
                || *done_bytes == 0
                || (*total_bytes > 0 && *done_bytes >= *total_bytes);
            let now = std::time::Instant::now();
            let should_emit = is_boundary
                || last_downloading_emit
                    .is_none_or(|prev| now.duration_since(prev) >= MIN_PROGRESS_EMIT_INTERVAL);
            if !should_emit {
                return;
            }
            *last_downloading_emit = Some(now);
        }
        DownloadProgress::Failed { .. } => {
            *emitted_failed = true;
        }
        DownloadProgress::Verifying { .. }
        | DownloadProgress::Repacking { .. }
        | DownloadProgress::Ready { .. } => {}
    }
    emit_download_progress(sink, evt);
}

/// Downloads, verifies, and repacks a model checkpoint with custom hub credentials, streaming progress frames.
///
/// `hub_token_env` names an environment variable holding the hub access token and
/// `hub_endpoint` is the base URL of a Hugging Face compatible mirror; both are optional
/// per-download overrides applied on top of `[hub]` in `agent.toml` and the `HF_*` environment
/// (`L84.D.2`). The token value itself never crosses the FFI boundary.
///
/// # Errors
/// Returns [`ChatError`] only if the application is not initialized; download and validation
/// errors are delivered as `DownloadProgress::Failed` frames over `sink` so that FRB's
/// `unawaited` stream task wrapper in Dart does not raise an unhandled zone exception.
pub async fn download_model_with_options(
    id: String,
    sink: StreamSink<DownloadProgress>,
    hub_token_env: Option<String>,
    hub_endpoint: Option<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        if id.trim().is_empty() || id.contains('\0') {
            emit_download_progress(
                &sink,
                DownloadProgress::Failed {
                    error: "Model ID cannot be empty or contain null bytes".to_owned(),
                },
            );
            return Ok(());
        }

        let app = get_app()?;
        if try_mount_os_or_ready_model(&app, &id, &sink).await {
            return Ok(());
        }

        let mut last_downloading_emit: Option<std::time::Instant> = None;
        let mut emitted_failed = false;
        let hub_options = HubDownloadOptions {
            token_env: hub_token_env,
            endpoint: hub_endpoint,
        };

        let res = app
            .download_model_with_options(&id, &hub_options, |hub_progress| {
                handle_hub_download_progress_frame(
                    hub_progress,
                    &sink,
                    &mut last_downloading_emit,
                    &mut emitted_failed,
                );
            })
            .await;

        match res {
            Ok(entry) => {
                if let Err(err) = crate::mount::mount_local_model_dir(&app, entry.path.clone()).await {
                    tracing::warn!(
                        target: TARGET_FLM_FFI,
                        "downloaded model {id} is Ready on disk at {}, but eager post-download mount failed: {err}",
                        entry.path.display()
                    );
                }
                emit_download_progress(
                    &sink,
                    DownloadProgress::Ready {
                        path: entry.path.display().to_string(),
                        bytes_on_disk: entry.disk_usage_bytes,
                    },
                );
                Ok(())
            }
            Err(err) => {
                if !emitted_failed {
                    emit_download_progress(&sink, DownloadProgress::Failed { error: err.to_string() });
                }
                Ok(())
            }
        }
    })
    .await
}

/// Cancels an in-flight model download matching `id` (or `"*"` for all active downloads) (`L80.H.7`).
///
/// Emits [`flm_chat::OperationStage::Cancelled`] for [`flm_chat::OperationKind::Download`] and
/// returns `true` if a running or registered download was cancelled.
///
/// # Errors
/// Returns [`ChatError`] if `id` contains null bytes.
pub async fn cancel_download(id: String) -> Result<bool, ChatError> {
    run_boundary_async(|| async move {
        if id.contains('\0') {
            return Err(ChatError::MalformedId {
                details: "Model ID cannot contain null bytes".to_owned(),
            });
        }
        let target = if id.trim().is_empty() { "*" } else { id.trim() };
        match get_app() {
            Ok(app) => Ok(app.cancel_download(target)),
            Err(_not_init) => {
                let cancelled = flm_chat::models::cancel_registered_download(target);
                flm_chat::models::record_global_operation_progress(
                    flm_chat::OperationProgress::new(
                        flm_chat::OperationKind::Download,
                        0,
                        0,
                        flm_chat::OperationStage::Cancelled,
                    ),
                );
                Ok(cancelled)
            }
        }
    })
    .await
}

const EXT_GGUF_DELETE: &str = "gguf";

fn push_unique_delete_alias(out: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if !trimmed.is_empty()
        && !out
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
    {
        out.push(trimmed.to_owned());
    }
}

fn push_hub_delete_aliases(out: &mut Vec<String>, raw: &str, include_unqualified_folder: bool) {
    if let Some(resolved_alias) = flm_get::resolve_short_alias(raw) {
        push_unique_delete_alias(out, resolved_alias);
    }
    match flm_get::HubSource::parse(raw) {
        Ok(source) => {
            let owner = source.repo_id.owner();
            let name = source.repo_id.name();
            push_unique_delete_alias(out, &source.repo_id.to_string());
            push_unique_delete_alias(out, &format!("{owner}__{name}"));
            push_unique_delete_alias(out, &format!("{owner}--{name}"));
            if include_unqualified_folder {
                push_unique_delete_alias(out, source.repo_id.folder_name());
            }
        }
        Err(err) => {
            tracing::trace!(
                target: TARGET_FLM_FFI,
                raw,
                error = %err,
                "delete_model target is not a Hub source"
            );
        }
    }
}

fn collect_delete_match_aliases_and_paths(
    requested: &str,
    entry: Option<&flm_chat::ModelEntry>,
    base_dir: &std::path::Path,
) -> (Vec<String>, Vec<std::path::PathBuf>) {
    let mut aliases = Vec::new();
    let mut paths = Vec::new();
    let trimmed = requested.trim();
    let is_unqualified_id = |id: &str| {
        !id.contains('/') && !id.contains('\\') && !id.contains("__") && !id.contains("--")
    };
    let allow_unqualified_entry = entry.is_some_and(|e| {
        e.path
            .parent()
            .is_some_and(|p| paths_match_for_delete(p, base_dir))
            && is_unqualified_id(&e.id)
    });
    let allow_unqualified_req = entry.is_none() || allow_unqualified_entry;
    push_unique_delete_alias(&mut aliases, trimmed);
    if !trimmed.contains('/')
        && !trimmed.contains('\\')
        && allow_unqualified_req
        && std::path::Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_DELETE))
        && let Some(stem) = std::path::Path::new(trimmed)
            .file_stem()
            .and_then(|s| s.to_str())
    {
        push_unique_delete_alias(&mut aliases, stem);
    }
    if crate::mount::looks_like_local_disk_path(trimmed) {
        paths.push(std::path::PathBuf::from(trimmed));
    }
    push_hub_delete_aliases(&mut aliases, trimmed, allow_unqualified_req);
    if let Some(e) = entry {
        push_unique_delete_alias(&mut aliases, &e.id);
        let path_lossy = e.path.to_string_lossy();
        push_unique_delete_alias(&mut aliases, &path_lossy);
        if allow_unqualified_entry && let Some(fname) = e.path.file_name().and_then(|n| n.to_str())
        {
            push_unique_delete_alias(&mut aliases, fname);
        }
        if allow_unqualified_entry
            && e.path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_DELETE))
            && let Some(stem) = e.path.file_stem().and_then(|s| s.to_str())
        {
            push_unique_delete_alias(&mut aliases, stem);
        }
        push_hub_delete_aliases(&mut aliases, &e.id, allow_unqualified_entry);
        paths.push(e.path.clone());
    }
    (aliases, paths)
}

fn paths_match_for_delete(a: &std::path::Path, b: &std::path::Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a_canon), Ok(b_canon)) => a_canon == b_canon,
        (Err(err), _) | (_, Err(err)) => {
            tracing::trace!(
                target: TARGET_FLM_FFI,
                a = %a.display(),
                b = %b.display(),
                error = %err,
                "Canonical path comparison fell back to non-match during delete_model"
            );
            false
        }
    }
}

fn deleted_model_matches_mounted(
    app: &flm_chat::ChatApp,
    base_dir: &std::path::Path,
    aliases: &[String],
    paths: &[std::path::PathBuf],
) -> bool {
    let matches_alias = |cand: &str| {
        let clean = cand.trim();
        !clean.is_empty()
            && clean != flm_chat::names::MODEL_ID_UNCONFIGURED
            && aliases.iter().any(|a| a.eq_ignore_ascii_case(clean))
    };
    if let Some(mounted_dir) = crate::state::get_mounted_model_dir() {
        if paths
            .iter()
            .any(|p| paths_match_for_delete(&mounted_dir, p))
        {
            return true;
        }
        if matches_alias(&mounted_dir.to_string_lossy()) {
            return true;
        }
        let mounted_is_direct_managed = mounted_dir
            .parent()
            .is_some_and(|p| paths_match_for_delete(p, base_dir));
        if mounted_is_direct_managed
            && mounted_dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(matches_alias)
        {
            return true;
        }
        if mounted_is_direct_managed
            && mounted_dir
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_DELETE))
            && mounted_dir
                .file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(matches_alias)
        {
            return true;
        }
    }
    if let Some(local) = crate::state::get_local_backend()
        && matches_alias(flm_agent::InferenceBackend::model_id(local.as_ref()))
    {
        return true;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(strata) = crate::mount::get_strata_backend()
        && matches_alias(flm_agent::InferenceBackend::model_id(strata.as_ref()))
    {
        return true;
    }
    if app
        .inner()
        .backend_router
        .mounted_local_model_id()
        .as_deref()
        .is_some_and(matches_alias)
    {
        return true;
    }
    app.capabilities().execution_path != flm_agent::ExecutionPath::Remote
        && matches_alias(flm_agent::InferenceBackend::model_id(
            app.inner().backend_router.as_ref(),
        ))
}

/// Deletes an installed model from local storage, tearing down any matching mounted local or
/// `StrataPack` backend under `MOUNT_MUTEX` and updating catalogue/tier metadata.
///
/// # Errors
/// Returns [`ChatError`] if model ID is invalid or deletion encounters an error.
pub async fn delete_model(id: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let trimmed = id.trim();
        if trimmed.is_empty() || id.contains('\0') {
            return Err(ChatError::MalformedId {
                details: "Model ID cannot be empty or contain null bytes".to_owned(),
            });
        }
        let app = get_app()?;
        let entry_opt = app.catalogue().read().await.get_model(trimmed).cloned();
        let mut cancelled = flm_chat::models::cancel_registered_download(trimmed);
        if let Some(ref entry) = entry_opt
            && !entry.id.eq_ignore_ascii_case(trimmed)
        {
            cancelled |= flm_chat::models::cancel_registered_download(&entry.id);
        }
        if cancelled {
            app.emit_operation_progress(flm_chat::OperationProgress::new(
                flm_chat::OperationKind::Download,
                0,
                0,
                flm_chat::OperationStage::Cancelled,
            ));
        }
        let delete_gen = crate::mount::next_model_selection_generation();
        tracing::debug!(
            target: TARGET_FLM_FFI,
            delete_gen,
            model_id = %trimmed,
            "Bumped model selection generation for delete_model"
        );
        let mount_guard = crate::mount::MOUNT_MUTEX
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        let (base_dir, entry_opt) = {
            let cat = app.catalogue().read().await;
            (
                cat.base_dir().to_path_buf(),
                cat.get_model(trimmed).cloned(),
            )
        };
        let (aliases, paths) =
            collect_delete_match_aliases_and_paths(trimmed, entry_opt.as_ref(), &base_dir);
        if deleted_model_matches_mounted(&app, &base_dir, &aliases, &paths) {
            let active_remote_before = (app.capabilities().execution_path
                == flm_agent::ExecutionPath::Remote)
                .then(|| app.inner().backend_router.active_backend());
            crate::mount::teardown_mounted_local_backend(&app).await;
            if let Some(remote_backend) = active_remote_before
                && let Err(err) =
                    app.switch_backend(flm_chat::BackendTarget::Remote(remote_backend))
            {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    "Failed restoring active remote backend after tearing down deleted local model"
                );
            }
        }
        let outcome = app.delete_model(trimmed).await;
        drop(mount_guard);
        outcome
    })
    .await
}

pub(crate) fn map_hub_progress(
    hub_progress: flm_get::HubDownloadProgress,
) -> Option<DownloadProgress> {
    match hub_progress {
        flm_get::HubDownloadProgress::FetchingManifest { .. } => {
            Some(DownloadProgress::Downloading {
                done_bytes: 0,
                total_bytes: 0,
                bytes_per_s: 0.0,
                eta_secs: None,
            })
        }
        flm_get::HubDownloadProgress::Resuming {
            done_bytes,
            total_bytes,
            ..
        }
        | flm_get::HubDownloadProgress::Retrying {
            done_bytes,
            total_bytes,
            ..
        } => Some(DownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            bytes_per_s: 0.0,
            eta_secs: None,
        }),
        flm_get::HubDownloadProgress::Ready { .. } => None,
        flm_get::HubDownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            bytes_per_s,
            eta_secs,
            ..
        } => Some(DownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            bytes_per_s,
            eta_secs,
        }),
        flm_get::HubDownloadProgress::Verifying {
            bytes_done,
            bytes_total,
            ..
        } => Some(DownloadProgress::Verifying {
            bytes_done,
            bytes_total,
        }),
        flm_get::HubDownloadProgress::Failed { error } => Some(DownloadProgress::Failed { error }),
    }
}
