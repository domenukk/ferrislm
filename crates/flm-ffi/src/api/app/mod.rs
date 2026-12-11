#![forbid(unsafe_code)]
//! Application initialization and lifecycle API entrypoints.

use std::sync::Arc;

use flm_chat::{ChatApp, ChatConfig, ChatError, PresetId};

use crate::{
    api::dto::{AppConfig, FfiBackendConfig},
    names::{DIR_MODELS, UI_FLUSH_MS},
    sanitize_path,
    state::{get_or_create_backend, run_boundary_async, set_app},
    validate_store_dir,
};
pub use crate::{
    mount::{
        clear_live_inference_phases, drain_operation_progress_events, ffi_async_execution_context,
        mount_local_model_dir, on_android_trim_memory_report, recent_live_inference_phases,
        record_live_inference_phase, record_live_phase_snapshot,
        subscribe_operation_progress_events,
    },
    names::MODEL_MOUNT_TOTAL_STAGES,
};

/// Flushes and syncs persistent GPU compute pipelines and Vulkan caches to disk (`L153.D.2`).
///
/// # Errors
/// Returns an error string if syncing the active compute device's pipeline cache fails.
pub fn flush_gpu_caches() -> Result<(), String> {
    crate::flush_gpu_caches()
}

/// Initializes the chat application runtime, configuring store directories and backend actors.
///
/// # Errors
/// Returns [`ChatError`] if storage path validation fails or store initialization errors.
pub async fn init_app(cfg: AppConfig) -> Result<(), ChatError> {
    let missing_isa = flm_cpu_kernels::CpuFeatureSet::missing_compiled_features();
    if !missing_isa.is_empty() {
        return Err(ChatError::Internal {
            details: format!(
                "this build requires CPU features {} that this processor lacks",
                missing_isa.join(", ")
            ),
        });
    }
    crate::log_layer::init_ffi_tracing();
    Box::pin(run_boundary_async(|| async move {
        let mut init_guard = crate::state::app_init_lock().lock().await;
        let requested_store_dir =
            validate_store_dir(&cfg.store_dir).map_err(|e| ChatError::Internal {
                details: e.to_string(),
            })?;

        let chat_cfg = build_chat_config_for_init(cfg).await?;
        let backend = get_or_create_backend();
        let app = Arc::new(ChatApp::open(chat_cfg, backend).await?);
        app.set_interaction_mode(flm_chat::SessionInteractionMode::Interactive);
        set_app(Arc::clone(&app));
        *init_guard = Some(requested_store_dir);
        drop(init_guard);

        bind_and_restore_app_session(&app, true).await;
        if let Err(err) = crate::api::scripts::scheduler_for(&app) {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "failed starting unified script scheduler during init_app"
            );
        }

        tracing::info!(
            target: crate::names::TARGET_FLM_FFI,
            flush_cadence_ms = UI_FLUSH_MS,
            "Flm chat app successfully initialized"
        );

        Ok(())
    }))
    .await
}

async fn build_chat_config_for_init(cfg: AppConfig) -> Result<ChatConfig, ChatError> {
    let store_dir = validate_store_dir(&cfg.store_dir).map_err(|e| ChatError::Internal {
        details: e.to_string(),
    })?;
    tokio::fs::create_dir_all(&store_dir).await?;
    crate::log_layer::set_log_store_dir(&store_dir);
    flm_config::set_fallback_home_dir(store_dir.clone());
    #[cfg(not(target_arch = "wasm32"))]
    {
        let gpu_cache_dir = store_dir.join(".cache").join("gpu-compute");
        gpu_compute::vulkan::pipeline_cache::set_pipeline_cache_dir(Some(gpu_cache_dir.clone()));
        gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(Some(gpu_cache_dir.join("spirv")));
    }

    let models_dir = if let Some(ref custom_models) = cfg.models_dir {
        let sanitized =
            sanitize_path(&store_dir, custom_models).map_err(|e| ChatError::Internal {
                details: e.to_string(),
            })?;
        tokio::fs::create_dir_all(&sanitized).await?;
        Some(sanitized)
    } else {
        let default_models = store_dir.join(DIR_MODELS);
        tokio::fs::create_dir_all(&default_models).await?;
        populate_workspace_model_symlinks(&default_models).await;
        Some(default_models)
    };

    let workspace_dir = store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    let mut chat_cfg = ChatConfig::new(store_dir.clone());
    let config_store = Arc::new(flm_config::FsConfigStore::new(
        flm_config::LayerPaths::user_only(store_dir.join(flm_config::CONFIG_FILE_NAME)),
    ));
    let loader = flm_config::ConfigLoader::with_store(config_store);
    let config_service =
        Arc::new(
            flm_chat::ConfigService::new(loader).map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?,
        );
    chat_cfg = chat_cfg.with_config_service(config_service);
    chat_cfg.agent_config.sandbox.app_local_root = workspace_dir.to_string_lossy().into_owned();
    chat_cfg.models_dir = models_dir;
    chat_cfg.max_conversations = cfg.max_conversations;
    if let Some(interval) = cfg.snapshot_interval_turns {
        chat_cfg.snapshot_interval_turns = interval;
    }
    if let Some(preset_name) = cfg.default_preset {
        chat_cfg.default_preset = PresetId::new(preset_name);
    }
    if let Some(max_tokens) = cfg.max_turn_tokens {
        chat_cfg.max_turn_tokens = Some(max_tokens);
    }
    if let Some(max_attachment) = cfg.max_attachment_bytes {
        chat_cfg.max_attachment_bytes = max_attachment;
    }
    chat_cfg.auto_title = matches!(cfg.auto_title, Some(true));
    Ok(chat_cfg)
}

async fn bind_and_restore_app_session(app: &Arc<ChatApp>, eager_local_mount: bool) {
    let is_mock_backend = app.backend().caps().execution_path == flm_chat::ExecutionPath::Mock;
    if is_mock_backend {
        app.catalogue().write().await.set_status(
            crate::names::DEFAULT_MODEL_ID,
            flm_chat::ModelStatus::Ready,
            None,
        );
    } else if eager_local_mount {
        let mount_guard = crate::mount::MOUNT_MUTEX
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        if !crate::mount::is_remote_execution_or_routing_active(app)
            && let Some(local) = crate::state::get_local_backend()
            && let Err(err) = app.switch_backend(flm_chat::BackendTarget::Local(local))
        {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "failed to bind existing local backend onto ChatApp during init_app"
            );
        }
        drop(mount_guard);
    }

    let restored_active_conv = match app.get_session_state().await {
        Ok(Some(restored)) => {
            tracing::info!(
                target: crate::names::TARGET_FLM_FFI,
                active_conv = ?restored.active_conversation_id,
                has_in_flight = restored.in_flight.is_some(),
                "Restored session state on boot"
            );
            restored.active_conversation_id
        }
        Ok(None) => {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                "No saved session state found on boot"
            );
            None
        }
        Err(err) => {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                "Failed to inspect session state on boot: {err}"
            );
            None
        }
    };

    if is_mock_backend
        || (eager_local_mount
            && !crate::mount::is_remote_execution_or_routing_active(app)
            && crate::state::get_local_backend().is_some())
    {
        crate::mount::resume_in_flight_turns_if_any(app).await;
    } else if autorun_bench::spawn_autorun_benchmark_if_configured(app) {
        tracing::info!(
            target: crate::names::TARGET_FLM_FFI,
            "spawned on-device autorun benchmark suite from autorun_bench.json"
        );
    } else if eager_local_mount
        && !crate::mount::is_remote_execution_or_routing_active(app)
        && !crate::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT
            .load(std::sync::atomic::Ordering::Relaxed)
    {
        let has_ready_model = app.list_catalogue().await.is_ok_and(|rows| {
            rows.iter()
                .any(|r| r.installed.as_ref().is_some_and(|e| e.status.is_ready()))
        });
        if has_ready_model {
            let app_for_mount = Arc::clone(app);
            tokio::spawn(async move {
                crate::mount::ensure_target_model_mounted_with_origin(
                    &app_for_mount,
                    restored_active_conv.as_ref(),
                    None,
                    crate::mount::LocalMountOrigin::BackgroundAuto,
                )
                .await;
            });
        }
    }
}

pub mod autorun_bench;

const MODEL_MARKER_FILES: &[&str] = &[
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
];
const MODEL_WEIGHT_EXTENSIONS: &[&str] = &["safetensors", "gguf"];
const DOCUMENTS_RESERVED_SUBDIRS: &[&str] = &[DIR_MODELS, crate::names::FLM_STORE_SUBDIR];

fn looks_like_sideloaded_model_dir(dir: &std::path::Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if MODEL_MARKER_FILES
        .iter()
        .any(|name| dir.join(name).is_file())
    {
        return true;
    }
    let read_dir = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                dir = %dir.display(),
                error = %err,
                "skipping unreadable directory in looks_like_sideloaded_model_dir"
            );
            return false;
        }
    };
    for entry in read_dir {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    dir = %dir.display(),
                    error = %err,
                    "skipping unreadable entry in looks_like_sideloaded_model_dir"
                );
                continue;
            }
        };
        let path = entry.path();
        if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && MODEL_WEIGHT_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        {
            return true;
        }
    }
    false
}

#[cfg(windows)]
const WINDOWS_CMD_EXE: &str = "cmd";
#[cfg(windows)]
const WINDOWS_CMD_RUN_FLAG: &str = "/C";
#[cfg(windows)]
const WINDOWS_MKLINK_CMD: &str = "mklink";
#[cfg(windows)]
const WINDOWS_MKLINK_JUNCTION_FLAG: &str = "/J";

#[cfg(windows)]
fn create_windows_dir_junction(src_path: &std::path::Path, dst_path: &std::path::Path) {
    match std::process::Command::new(WINDOWS_CMD_EXE)
        .args([
            WINDOWS_CMD_RUN_FLAG,
            WINDOWS_MKLINK_CMD,
            WINDOWS_MKLINK_JUNCTION_FLAG,
        ])
        .arg(dst_path)
        .arg(src_path)
        .output()
    {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                src = %src_path.display(),
                dst = %dst_path.display(),
                status = %output.status,
                stderr = %String::from_utf8_lossy(&output.stderr),
                "failed creating NTFS junction for workspace model dir"
            );
        }
        Err(err) => {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                src = %src_path.display(),
                dst = %dst_path.display(),
                error = %err,
                "failed invoking cmd mklink /J for workspace model dir"
            );
        }
    }
}

fn symlink_model_dir_if_absent(src_path: &std::path::Path, target_models_dir: &std::path::Path) {
    let Some(name) = src_path.file_name() else {
        return;
    };
    let dst_path = target_models_dir.join(name);
    if dst_path.exists() {
        return;
    }
    #[cfg(unix)]
    if let Err(err) = std::os::unix::fs::symlink(src_path, &dst_path) {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            src = %src_path.display(),
            dst = %dst_path.display(),
            "failed linking workspace model dir: {err}"
        );
    }
    #[cfg(windows)]
    if let Err(err) = std::os::windows::fs::symlink_dir(src_path, &dst_path) {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            src = %src_path.display(),
            dst = %dst_path.display(),
            "symlink_dir failed ({err}); falling back to NTFS directory junction"
        );
        create_windows_dir_junction(src_path, &dst_path);
    }
}

async fn link_direct_sideloaded_documents_models(
    docs_dir: &std::path::Path,
    target_models_dir: &std::path::Path,
) {
    let mut entries = match tokio::fs::read_dir(docs_dir).await {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                dir = %docs_dir.display(),
                error = %err,
                "skipping unreadable Documents directory during sideload model discovery"
            );
            return;
        }
    };
    loop {
        match entries.next_entry().await {
            Ok(Some(entry)) => {
                let src_path = entry.path();
                if !src_path.is_dir() || src_path == target_models_dir {
                    continue;
                }
                let is_reserved =
                    src_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| {
                            DOCUMENTS_RESERVED_SUBDIRS
                                .iter()
                                .any(|reserved| name.eq_ignore_ascii_case(reserved))
                        });
                if is_reserved || !looks_like_sideloaded_model_dir(&src_path) {
                    continue;
                }
                symlink_model_dir_if_absent(&src_path, target_models_dir);
            }
            Ok(None) => break,
            Err(err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    dir = %docs_dir.display(),
                    error = %err,
                    "error iterating Documents directory during sideload model discovery"
                );
                break;
            }
        }
    }
}

async fn populate_workspace_model_symlinks(target_models_dir: &std::path::Path) {
    let home_dir = std::env::var_os(crate::names::ENV_HOME).map(std::path::PathBuf::from);
    populate_workspace_model_symlinks_with_home(target_models_dir, home_dir.as_deref()).await;
}

async fn populate_workspace_model_symlinks_with_home(
    target_models_dir: &std::path::Path,
    home_dir: Option<&std::path::Path>,
) {
    let mut search_roots = Vec::new();
    let mut seen_candidates = std::collections::HashSet::new();
    let mut push_candidate = |candidate: std::path::PathBuf| {
        if candidate != target_models_dir && seen_candidates.insert(candidate.clone()) {
            search_roots.push(candidate);
        }
    };

    let base_dir = target_models_dir.parent().unwrap_or(target_models_dir);
    for root in flm_chat::catalogue::candidate_model_roots(base_dir) {
        push_candidate(root);
    }
    match std::env::current_dir() {
        Ok(cwd) => {
            for root in flm_chat::catalogue::candidate_model_roots(&cwd) {
                push_candidate(root);
            }
        }
        Err(err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "current_dir unavailable in populate_workspace_model_symlinks"
            );
        }
    }

    if let Some(env_dir) = std::env::var_os(crate::names::ENV_FLM_MODELS_DIR) {
        push_candidate(std::path::PathBuf::from(env_dir));
    }
    push_candidate(std::env::temp_dir().join(DIR_MODELS));
    push_candidate(
        std::env::temp_dir()
            .join(crate::names::FLM_STORE_SUBDIR)
            .join(DIR_MODELS),
    );
    let docs_dir = home_dir.map(|h| h.join(crate::names::APPLE_DOCUMENTS_SUBDIR));
    if let Some(ref docs) = docs_dir {
        push_candidate(docs.join(DIR_MODELS));
        push_candidate(docs.join(crate::names::FLM_STORE_SUBDIR).join(DIR_MODELS));
    }
    if let Some(android_data) = std::env::var_os(crate::names::ENV_ANDROID_DATA) {
        push_candidate(
            std::path::PathBuf::from(android_data)
                .join(crate::names::ANDROID_LOCAL_SUBDIR)
                .join(crate::names::ANDROID_TMP_SUBDIR)
                .join(DIR_MODELS),
        );
    }
    if let Some(ext_storage) = std::env::var_os(crate::names::ENV_EXTERNAL_STORAGE) {
        push_candidate(std::path::PathBuf::from(ext_storage).join(DIR_MODELS));
    }
    for src_root in search_roots {
        let mut entries = match tokio::fs::read_dir(&src_root).await {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    root = %src_root.display(),
                    error = %err,
                    "skipping unreadable search root in populate_workspace_model_symlinks"
                );
                continue;
            }
        };
        loop {
            match entries.next_entry().await {
                Ok(Some(entry)) => {
                    let src_path = entry.path();
                    if !src_path.is_dir() {
                        continue;
                    }
                    symlink_model_dir_if_absent(&src_path, target_models_dir);
                }
                Ok(None) => break,
                Err(err) => {
                    tracing::trace!(
                        target: crate::names::TARGET_FLM_FFI,
                        root = %src_root.display(),
                        error = %err,
                        "error iterating search root in populate_workspace_model_symlinks"
                    );
                    break;
                }
            }
        }
    }
    // Discover models sideloaded directly into `Documents/<model_name>/` via iOS Files app (PR #150).
    if let Some(ref docs) = docs_dir {
        link_direct_sideloaded_documents_models(docs, target_models_dir).await;
    }
}

/// Normalizes a remote inference endpoint URL according to provider protocol.
///
/// Delegates to [`flm_chat::remote_providers::normalize_remote_endpoint_url`] so exact host
/// validation, `/v1beta` bare-Gemini normalization, and `?query` / `#fragment` preservation
/// share a single implementation.
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn normalize_remote_url(raw_url: &str) -> String {
    flm_chat::remote_providers::normalize_remote_endpoint_url(raw_url)
}

/// Configures the active inference backend and mounts it into the global router.
///
/// # Errors
/// Returns [`ChatError`] if backend initialization fails.
pub async fn configure_backend(config: FfiBackendConfig) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = crate::state::get_app()?;
        match config {
            FfiBackendConfig::Local { model_dir } => {
                if crate::mount::is_store_or_empty_local_target(&app, &model_dir) {
                    crate::mount::activate_local_routing_mode(&app).await?;
                } else {
                    crate::mount::mount_local_model_dir_with_origin(
                        &app,
                        model_dir.into(),
                        crate::mount::LocalMountOrigin::Explicit,
                    )
                    .await?;
                }
            }
            FfiBackendConfig::Remote { url, auth_token } => {
                crate::mount::mount_remote_backend(&app, url, auth_token).await?;
            }
        }
        Ok(())
    })
    .await
}

/// Initializes the chat application runtime with a specific inference backend configuration.
///
/// # Errors
/// Returns [`ChatError`] if storage initialization or backend mounting fails.
pub async fn init_app_with_config(
    cfg: AppConfig,
    backend: FfiBackendConfig,
) -> Result<(), ChatError> {
    let missing_isa = flm_cpu_kernels::CpuFeatureSet::missing_compiled_features();
    if !missing_isa.is_empty() {
        return Err(ChatError::Internal {
            details: format!(
                "this build requires CPU features {} that this processor lacks",
                missing_isa.join(", ")
            ),
        });
    }
    crate::log_layer::init_ffi_tracing();
    Box::pin(async move {
        run_boundary_async(|| async move {
            let mut init_guard = crate::state::app_init_lock().lock().await;
            let requested_store_dir =
                validate_store_dir(&cfg.store_dir).map_err(|e| ChatError::Internal {
                    details: e.to_string(),
                })?;

            let chat_cfg = build_chat_config_for_init(cfg).await?;
            let initial_backend = get_or_create_backend();
            let app = Arc::new(ChatApp::open(chat_cfg, initial_backend).await?);
            app.set_interaction_mode(flm_chat::SessionInteractionMode::Interactive);
            set_app(Arc::clone(&app));
            *init_guard = Some(requested_store_dir);
            drop(init_guard);

            bind_and_restore_app_session(&app, false).await;
            if let Err(err) = crate::api::scripts::scheduler_for(&app) {
                tracing::warn!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %err,
                    "failed starting unified script scheduler during init_app_with_config"
                );
            }
            Ok(())
        })
        .await?;
        configure_backend(backend).await
    })
    .await
}

/// Handles an Android `ComponentCallbacks2.onTrimMemory(level)` lifecycle callback over FFI (`docs/android.md` §1.3.4, `L43.3`),
/// returning the JSON-serialized [`flm_runtime::MemoryTrimReport`].
///
/// # Errors
/// Returns [`ChatError`] if `level` is unrecognized or JSON serialization fails.
pub fn on_android_trim_memory(level: i32) -> Result<String, ChatError> {
    let report = on_android_trim_memory_report(level)?;
    serde_json::to_string(&report).map_err(|e| ChatError::Internal {
        details: format!("Failed to serialize MemoryTrimReport: {e}"),
    })
}

fn global_async_execution_context() -> &'static flm_agent::delivery_guard::AsyncExecutionContext {
    ffi_async_execution_context()
}

/// Submits an answer for an open interactive question (`qst_<hex>`) over FFI, depositing
/// `AgentInboxMessage::UserQuestionResolved` and immediately waking the parked turn (`L72.E.6`).
///
/// # Errors
/// Returns [`ChatError`] if `question_id` is malformed or not currently open.
pub fn answer_open_question(question_id: String, answer: String) -> Result<String, ChatError> {
    crate::state::run_boundary_sync(move || {
        let qid = flm_agent::QuestionId::parse(&question_id).map_err(|e| ChatError::Internal {
            details: format!("Invalid question_id '{question_id}': {e}"),
        })?;
        drop(question_id);
        let now_ms = flm_agent::tools::schedule::UnixTimestampMs::now().as_u64();
        let trimmed = answer.trim();
        if trimmed.starts_with('{')
            && let Ok(parsed) = serde_json::from_str::<flm_agent::UserQuestionAnswer>(trimmed)
        {
            return global_async_execution_context()
                .answer_open_question(
                    qid,
                    parsed.selected_options,
                    parsed.write_in_text,
                    parsed.skipped,
                    now_ms,
                )
                .map_err(|details| ChatError::Internal { details });
        }
        let skipped = trimmed.eq_ignore_ascii_case("skip");
        let msg_id = global_async_execution_context()
            .answer_open_question(
                qid,
                if skipped {
                    Vec::new()
                } else {
                    vec![answer.clone()]
                },
                if skipped { None } else { Some(answer) },
                skipped,
                now_ms,
            )
            .map_err(|details| ChatError::Internal { details })?;
        Ok(msg_id)
    })
}

/// Polls the wait-free [`flm_agent::activity_snapshot::AgentActivitySnapshot`] across FFI and
/// returns its JSON serialization for the Flutter `BackgroundActivityPanel` (`L72.E.3`).
///
/// # Errors
/// Returns [`ChatError`] if JSON serialization fails.
pub fn poll_activity_snapshot_json() -> Result<String, ChatError> {
    crate::state::run_boundary_sync(|| {
        let now_ms = flm_agent::tools::schedule::UnixTimestampMs::now().as_u64();
        let snap = global_async_execution_context().refresh_activity_snapshot(now_ms);
        serde_json::to_string(snap.as_ref()).map_err(|e| ChatError::Internal {
            details: format!("Failed to serialize AgentActivitySnapshot: {e}"),
        })
    })
}

/// Cancels, stops, or unregisters a background activity handle (`task_<hex>`, `sub_<hex>`,
/// `tmr_<hex>`, `qst_<hex>`, `int_<hex>`, or `"parked"`) from the Flutter `BackgroundActivityPanel` (`L72.E.3`).
///
/// # Errors
/// Returns [`ChatError`] if `handle_id` is malformed or unrecognized.
pub fn cancel_activity_handle(handle_id: String) -> Result<bool, ChatError> {
    crate::state::run_boundary_sync(move || {
        let now_ms = flm_agent::tools::schedule::UnixTimestampMs::now().as_u64();
        let res = global_async_execution_context()
            .cancel_activity_handle(&handle_id, now_ms)
            .map_err(|details| ChatError::Internal { details });
        drop(handle_id);
        res
    })
}

/// Gracefully shuts down the active [`ChatApp`] over FFI (`L80.I.3`, `[S-04]`).
///
/// Cancels [`flm_agent::ownership::TaskOwnershipTree`], stops
/// [`flm_agent::tools::schedule::TimerWheelDriver`], closes open [`flm_chat::UserTerminalSession`]s,
/// clears per-thread FFI buffers, flushes buffered deltas, and persists parked handles.
///
/// # Errors
/// Returns [`ChatError`] if no [`ChatApp`] is mounted or if state persistence fails.
pub async fn shutdown_app() -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        crate::api::scripts::stop_scheduler_ticker_and_clear_cache();
        crate::api::terminal::close_and_clear_all_terminal_sessions();
        let app = crate::state::get_app()?;
        let res = app.shutdown().await;
        crate::state::clear_all_thread_stores();
        res
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::{normalize_remote_url, populate_workspace_model_symlinks_with_home};

    #[test]
    fn normalize_remote_url_preserves_query_strings_and_fragments() {
        assert_eq!(
            normalize_remote_url(
                "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
            ),
            "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(
            normalize_remote_url(
                "https://my-resource.openai.azure.com/openai/?api-version=2024-10-21"
            ),
            "https://my-resource.openai.azure.com/openai/chat/completions?api-version=2024-10-21"
        );
        assert_eq!(
            normalize_remote_url("https://api.anthropic.com/v1/messages?beta=true"),
            "https://api.anthropic.com/v1/messages?beta=true"
        );
        assert_eq!(
            normalize_remote_url("https://api.anthropic.com/?beta=true"),
            "https://api.anthropic.com/v1/messages?beta=true"
        );
        assert_eq!(
            normalize_remote_url("http://127.0.0.1:8080/v1/#anchor"),
            "http://127.0.0.1:8080/v1/chat/completions#anchor"
        );
    }

    #[tokio::test]
    async fn test_l188f_ios_documents_sideloaded_model_discovery() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let fake_home = tmp.path().join("sandbox_home");
        let docs_dir = fake_home.join(crate::names::APPLE_DOCUMENTS_SUBDIR);

        // 1. Model placed under Documents/models/<name>/
        let under_models = docs_dir
            .join(super::DIR_MODELS)
            .join("nested-models-dir-llm");
        std::fs::create_dir_all(&under_models).expect("create nested models dir");
        std::fs::write(under_models.join("config.json"), "{}").expect("write config.json");

        // 2. Model placed under Documents/flm_store/models/<name>/
        let under_store = docs_dir
            .join(crate::names::FLM_STORE_SUBDIR)
            .join(super::DIR_MODELS)
            .join("store-models-dir-llm");
        std::fs::create_dir_all(&under_store).expect("create store models dir");
        std::fs::write(under_store.join("config.json"), "{}").expect("write config.json");

        // 3. Model sideloaded directly into Documents/<name>/ via Files app (safetensors & gguf)
        let direct_st = docs_dir.join("sideloaded-edge0-8b");
        std::fs::create_dir_all(&direct_st).expect("create direct safetensors model dir");
        std::fs::write(direct_st.join("config.json"), "{}").expect("write config.json");

        let direct_gguf = docs_dir.join("sideloaded-gguf-only");
        std::fs::create_dir_all(&direct_gguf).expect("create direct gguf model dir");
        std::fs::write(direct_gguf.join("weights.gguf"), b"GGUF").expect("write gguf stub");

        // 4. Non-model directory in Documents/ must NOT be linked into models dir
        let unrelated_dir = docs_dir.join("user-notes");
        std::fs::create_dir_all(&unrelated_dir).expect("create user-notes dir");
        std::fs::write(unrelated_dir.join("todo.txt"), "not a model").expect("write txt");

        let target_models_dir = tmp.path().join("app_store").join(super::DIR_MODELS);
        std::fs::create_dir_all(&target_models_dir).expect("create target models dir");

        populate_workspace_model_symlinks_with_home(&target_models_dir, Some(&fake_home)).await;

        assert!(
            target_models_dir.join("nested-models-dir-llm").exists(),
            "Documents/models/<model> must be discovered"
        );
        assert!(
            target_models_dir.join("store-models-dir-llm").exists(),
            "Documents/flm_store/models/<model> must be discovered"
        );
        assert!(
            target_models_dir.join("sideloaded-edge0-8b").exists(),
            "Direct Documents/<model> with config.json must be discovered"
        );
        assert!(
            target_models_dir.join("sideloaded-gguf-only").exists(),
            "Direct Documents/<model> with *.gguf must be discovered"
        );
        assert!(
            !target_models_dir.join("user-notes").exists(),
            "Non-model directories in Documents/ must NOT be linked"
        );
        assert!(
            !target_models_dir
                .join(crate::names::FLM_STORE_SUBDIR)
                .exists(),
            "Reserved Documents/flm_store directory must NOT be linked as a model"
        );
    }
}
