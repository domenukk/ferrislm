#![forbid(unsafe_code)]
//! Model mount lifecycle orchestration, teardown reclamation, and Android trim-memory handling.

use super::{
    Arc, ChatApp, ChatError, LIVE_PHASE_HISTORY, MODEL_MOUNT_TOTAL_STAGES, MOUNT_MUTEX,
    emit_mount_stage, flush_compute_device_after_teardown, is_remote_execution_or_routing_active,
    is_same_model_dir, load_local_backend_blocking, peek_shared_compute_device,
    resume_in_flight_turns_if_any,
};

/// Distinguishes explicit user-initiated local weight mounts from background auto-mount tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMountOrigin {
    /// Explicit local mount requested via `configure_backend(Local)`, `select_model`, `/model <id>`, or model download/repack.
    Explicit,
    /// Opportunistic background startup / capability / non-override auto-mount that must never clobber `Remote`.
    BackgroundAuto,
}

pub(super) fn should_abort_background_auto_mount(app: &ChatApp) -> bool {
    is_remote_execution_or_routing_active(app)
        || flm_config::is_os_system_model_id(app.backend().model_id())
        || flm_config::is_os_system_model_id(app.config_snapshot().routing.default.trim())
        || crate::state::get_app().is_ok_and(|live| !Arc::ptr_eq(live.inner(), app.inner()))
}

/// Poll interval while waiting for outstanding clones of the outgoing backend to drop.
#[cfg(not(target_arch = "wasm32"))]
const TEARDOWN_RELEASE_WAIT_POLL: std::time::Duration = std::time::Duration::from_millis(2);
/// Upper bound on polls (`50 * 2 ms = 100 ms`) before dropping our reference regardless.
#[cfg(not(target_arch = "wasm32"))]
const TEARDOWN_RELEASE_WAIT_MAX_ITERS: u32 = 50;

#[cfg(not(target_arch = "wasm32"))]
static MOUNTED_STRATA_BACKEND: std::sync::RwLock<Option<Arc<flm_serve::StrataBackend>>> =
    std::sync::RwLock::new(None);

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn set_strata_backend(backend: Option<Arc<flm_serve::StrataBackend>>) {
    let mut guard = match MOUNTED_STRATA_BACKEND.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = backend;
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn get_strata_backend() -> Option<Arc<flm_serve::StrataBackend>> {
    let guard = match MOUNTED_STRATA_BACKEND.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.as_ref().cloned()
}

#[cfg(not(target_arch = "wasm32"))]
fn take_strata_backend() -> Option<Arc<flm_serve::StrataBackend>> {
    let mut guard = match MOUNTED_STRATA_BACKEND.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.take()
}

#[cfg(not(target_arch = "wasm32"))]
fn canonical_local_model_id(model_dir: &std::path::Path) -> Option<&str> {
    if model_dir
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return model_dir.file_stem().and_then(|s| s.to_str());
    }
    model_dir.file_name().and_then(|n| n.to_str())
}

#[cfg(not(target_arch = "wasm32"))]
fn is_superseded_explicit_mount(origin: LocalMountOrigin, expected_gen: Option<u64>) -> bool {
    origin == LocalMountOrigin::Explicit
        && expected_gen.is_some_and(|gen_id| gen_id != super::current_model_selection_generation())
}

#[cfg(not(target_arch = "wasm32"))]
async fn upsert_mounted_model_in_catalogue(
    app: &Arc<ChatApp>,
    model_dir: &std::path::Path,
    model_spec: Option<flm_common::ModelSpec>,
) {
    if let Some(model_id) = canonical_local_model_id(model_dir) {
        let mut cat = app.catalogue().write().await;
        let needs_register = cat
            .get_model(model_id)
            .is_none_or(|e| !e.status.is_ready() || !is_same_model_dir(&e.path, model_dir));
        if needs_register {
            cat.register_model(flm_chat::ModelEntry::new(
                model_id,
                model_dir.to_path_buf(),
                flm_chat::ModelStatus::Ready,
                0,
                model_spec,
            ));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn clear_aborted_mount_live_phases(model_dir: &std::path::Path) {
    let aborted_file_name = model_dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let aborted_canonical = canonical_local_model_id(model_dir).unwrap_or("");
    let mutex = LIVE_PHASE_HISTORY.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut guard = match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|snap| {
        let is_transient_mount_phase = matches!(
            snap.phase,
            flm_chat::LiveInferencePhase::MountingWeights { .. }
                | flm_chat::LiveInferencePhase::WarmingUp { .. }
        );
        let matches_id = aborted_file_name.is_empty()
            || snap.model_id == aborted_file_name
            || (!aborted_canonical.is_empty() && snap.model_id == aborted_canonical);
        !(is_transient_mount_phase && matches_id)
    });
}

#[cfg(not(target_arch = "wasm32"))]
async fn abort_background_local_mount(
    app: &Arc<ChatApp>,
    model_dir: &std::path::Path,
    unmounted_runtime: Option<Arc<flm_runtime::LocalBackend>>,
) {
    if unmounted_runtime.is_some()
        && let Err(err) = tokio::task::spawn_blocking(move || {
            shutdown_and_reclaim_local_backend_blocking(unmounted_runtime);
        })
        .await
    {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            error = %err,
            "local mount abort cleanup task failed"
        );
    }
    clear_aborted_mount_live_phases(model_dir);
    emit_mount_stage(
        app,
        MODEL_MOUNT_TOTAL_STAGES,
        flm_chat::OperationStage::Cancelled,
    );
}

#[cfg(not(target_arch = "wasm32"))]
async fn abort_background_strata_mount(
    app: &Arc<ChatApp>,
    model_dir: &std::path::Path,
    unmounted_strata: Option<Arc<flm_serve::StrataBackend>>,
) {
    if unmounted_strata.is_some()
        && let Err(err) = tokio::task::spawn_blocking(move || {
            shutdown_and_reclaim_strata_backend_blocking(unmounted_strata);
        })
        .await
    {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            error = %err,
            "strata mount abort cleanup task failed"
        );
    }
    clear_aborted_mount_live_phases(model_dir);
    emit_mount_stage(
        app,
        MODEL_MOUNT_TOTAL_STAGES,
        flm_chat::OperationStage::Cancelled,
    );
}

#[cfg(not(target_arch = "wasm32"))]
async fn try_rebind_already_mounted_local(
    app: &Arc<ChatApp>,
    model_dir: &std::path::Path,
    origin: LocalMountOrigin,
    expected_gen: Option<u64>,
) -> Result<bool, ChatError> {
    let mounted_dyn: Option<Arc<dyn flm_agent::InferenceBackend>> =
        if let Some(local) = crate::state::get_local_backend() {
            let dyn_local: Arc<dyn flm_agent::InferenceBackend> = local;
            Some(dyn_local)
        } else if let Some(strata) = get_strata_backend() {
            let dyn_strata: Arc<dyn flm_agent::InferenceBackend> = strata;
            Some(dyn_strata)
        } else {
            None
        };
    if let Some(local_dyn) = mounted_dyn
        && crate::state::get_mounted_model_dir()
            .is_some_and(|cur| is_same_model_dir(&cur, model_dir))
    {
        upsert_mounted_model_in_catalogue(app, model_dir, None).await;
        if (origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app))
            || is_superseded_explicit_mount(origin, expected_gen)
        {
            abort_background_local_mount(app, model_dir, None).await;
            return Ok(true);
        }
        let wrapped = super::wrap_backend_with_checkpoint_sampling(local_dyn, Some(model_dir));
        app.switch_backend(flm_chat::BackendTarget::Local(wrapped))?;
        if let Some(model_id) = canonical_local_model_id(model_dir)
            && (origin == LocalMountOrigin::Explicit || !is_remote_execution_or_routing_active(app))
        {
            app.set_default_preset_model(model_id).await;
        }
        emit_mount_stage(app, 2, flm_chat::OperationStage::InitializingDevice);
        emit_mount_stage(
            app,
            MODEL_MOUNT_TOTAL_STAGES,
            flm_chat::OperationStage::Completed,
        );
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            path = %model_dir.display(),
            "mount_local_model_dir: model already mounted; rebound onto active ChatApp"
        );
        return Ok(true);
    }
    Ok(false)
}

#[cfg(not(target_arch = "wasm32"))]
fn shutdown_and_reclaim_strata_backend_blocking(
    strata_to_close: Option<Arc<flm_serve::StrataBackend>>,
) {
    if let Some(strata_to_close) = strata_to_close {
        let reclaimed_bytes = strata_to_close.trim_memory();
        let mut wait_iters = 0u32;
        while Arc::strong_count(&strata_to_close) > 1
            && wait_iters < TEARDOWN_RELEASE_WAIT_MAX_ITERS
        {
            std::thread::sleep(TEARDOWN_RELEASE_WAIT_POLL);
            wait_iters += 1;
        }
        let remaining_refs = Arc::strong_count(&strata_to_close);
        tracing::info!(
            target: crate::names::TARGET_FLM_FFI,
            model_id = %flm_agent::InferenceBackend::model_id(strata_to_close.as_ref()),
            reclaimed_bytes,
            remaining_refs,
            wait_iters,
            "trimmed and dropping outgoing StrataBackend during model teardown"
        );
        drop(strata_to_close);
    }
    if let Err(flush_err) = flush_compute_device_after_teardown() {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            error = %flush_err,
            "compute device submit/wait after StrataBackend teardown returned non-fatal status"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn shutdown_and_reclaim_local_backend_blocking(
    backend_to_close: Option<Arc<flm_runtime::LocalBackend>>,
) {
    if let Some(backend_to_close) = backend_to_close {
        let trim_outcome =
            backend_to_close.on_trim_memory(flm_runtime::MemoryTrimLevel::RunningCritical);
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            ?trim_outcome,
            "trimmed outgoing local backend memory before teardown"
        );
        let page_cache_reclaimed = backend_to_close
            .engine()
            .model
            .release_safetensors_page_cache();
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            page_cache_reclaimed,
            "released outgoing model safetensors page cache"
        );
        if let Some(ref store) = backend_to_close.engine().model.expert_store {
            let reclaimed_bytes = store.release_page_cache();
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                reclaimed_bytes,
                "released outgoing model expert page cache"
            );
        }
        backend_to_close.shutdown();
        let mut wait_iters = 0u32;
        while Arc::strong_count(&backend_to_close) > 1
            && wait_iters < TEARDOWN_RELEASE_WAIT_MAX_ITERS
        {
            std::thread::sleep(TEARDOWN_RELEASE_WAIT_POLL);
            wait_iters += 1;
        }
        let remaining_refs = Arc::strong_count(&backend_to_close);
        tracing::info!(
            target: crate::names::TARGET_FLM_FFI,
            model_id = %backend_to_close.model_id(),
            remaining_refs,
            wait_iters,
            "dropping outgoing LocalBackend during model teardown"
        );
        match backend_to_close
            .engine()
            .model
            .cached_gpu_decode_state
            .lock()
        {
            Ok(mut cached_gpu) => *cached_gpu = None,
            Err(poisoned) => *poisoned.into_inner() = None,
        }
        flm_engine::prefill::clear_gemma4_prefill_batch_pool();
        flm_engine::decode::replay::reset_decode_replay_cache();
        let outgoing_ctx = Arc::clone(&backend_to_close.engine().model.context);
        drop(backend_to_close);
        outgoing_ctx.reset_transient_caches();
    }
    if let Err(flush_err) = flush_compute_device_after_teardown() {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            error = %flush_err,
            "compute device submit/wait after local backend teardown returned non-fatal status"
        );
    }
}

/// Tears down the currently mounted local backend (if any), releasing `mmap` page cache (`RssFile`),
/// dropping the engine and model, and resetting transient GPU caches (`L165.E.1`, `L165.E.2`).
pub async fn teardown_mounted_local_backend(app: &Arc<ChatApp>) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let cancelled_prefills = app.inner().speculative_prefill.cancel_all_and_drain().await;
        let cancelled_subagents = app
            .inner()
            .execution_context
            .subagent_supervisor
            .cancel_all();
        crate::api::embedded_server::release_embedded_server_for_teardown();
        if cancelled_prefills > 0 || cancelled_subagents > 0 {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                cancelled_prefills,
                cancelled_subagents,
                "cancelled background prefill/subagent work before local backend teardown"
            );
        }
        let active_ids = app.active_turn_ids().await;
        for turn_id in active_ids {
            if let Err(err) = app.stop(turn_id.clone()).await {
                tracing::debug!(
                    target: crate::names::TARGET_FLM_FFI,
                    turn_id = %turn_id,
                    error = %err,
                    "stopping active turn before local backend teardown returned non-fatal status"
                );
            }
        }
        let old_local = crate::state::get_local_backend();
        let old_strata = take_strata_backend();
        let had_mounted_dir = crate::state::get_mounted_model_dir().is_some();
        if old_local.is_some() || old_strata.is_some() || had_mounted_dir {
            crate::state::set_local_backend(None);
            set_strata_backend(None);
            crate::state::set_mounted_model_dir(None);
            if let Err(err) =
                app.clear_local_backends(Arc::new(crate::state::UnconfiguredBackend::default()))
            {
                tracing::warn!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %err,
                    "failed to clear previous local backends from BackendRouter during model switch"
                );
            }
        }
        if (old_local.is_some() || old_strata.is_some() || peek_shared_compute_device().is_some())
            && let Err(err) = tokio::task::spawn_blocking(move || {
                if old_strata.is_some() {
                    shutdown_and_reclaim_strata_backend_blocking(old_strata);
                }
                if old_local.is_some() || peek_shared_compute_device().is_some() {
                    shutdown_and_reclaim_local_backend_blocking(old_local);
                }
            })
            .await
        {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "previous LocalBackend/StrataBackend shutdown task failed during model switch"
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if app.models_dir().as_os_str().is_empty() {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                "wasm32 teardown_mounted_local_backend no-op"
            );
        }
    }
}

/// Returns `true` when `raw_model_dir` is empty or names the root `store_dir` / `models` container.
#[must_use]
pub(crate) fn is_store_or_empty_local_target(app: &ChatApp, raw_model_dir: &str) -> bool {
    let trimmed = raw_model_dir.trim();
    if trimmed.is_empty() {
        return true;
    }
    if super::validate_local_disk_checkpoint(trimmed).is_ok() {
        return false;
    }
    let candidate = std::path::Path::new(trimmed);
    if is_same_model_dir(candidate, app.store_dir()) {
        return true;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        app.inner()
            .config
            .models_dir
            .as_deref()
            .is_some_and(|m| is_same_model_dir(candidate, m))
            || is_same_model_dir(
                candidate,
                &app.store_dir().join(flm_chat::catalogue::DIR_MODELS),
            )
    }
    #[cfg(target_arch = "wasm32")]
    {
        is_same_model_dir(candidate, app.models_dir())
    }
}

/// Activates local inference routing without requiring a concrete checkpoint path.
///
/// Detaches any active `RemoteHttpBackend` while preserving an already-mounted
/// [`flm_runtime::LocalBackend`] (or triggering background target mounting on `Remote -> Local`).
///
/// # Errors
/// Returns [`ChatError`] if updating the [`ChatApp`] backend router fails.
pub async fn activate_local_routing_mode(app: &Arc<ChatApp>) -> Result<(), ChatError> {
    let switching_from_remote = super::remote::is_remote_mount_in_flight()
        || crate::state::has_remote_custom_backend()
        || app.capabilities().execution_path == flm_agent::ExecutionPath::Remote;
    let local_gen = switching_from_remote.then(super::next_model_selection_generation);

    let mount_guard = MOUNT_MUTEX
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    if local_gen.is_some_and(|gen_id| gen_id != super::current_model_selection_generation()) {
        drop(mount_guard);
        return Ok(());
    }
    let cleared_remote = crate::state::clear_remote_custom_backend();
    let mounted_dir = crate::state::get_mounted_model_dir();
    if let Some(local) = crate::state::get_local_backend() {
        let wrapped = super::wrap_backend_with_checkpoint_sampling(local, mounted_dir.as_deref());
        app.switch_backend(flm_chat::BackendTarget::Local(wrapped))?;
        drop(mount_guard);
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(strata) = get_strata_backend() {
        let wrapped = super::wrap_backend_with_checkpoint_sampling(strata, mounted_dir.as_deref());
        app.switch_backend(flm_chat::BackendTarget::Local(wrapped))?;
        drop(mount_guard);
        return Ok(());
    }
    let was_remote_exec = app.capabilities().execution_path == flm_agent::ExecutionPath::Remote;
    if cleared_remote || was_remote_exec {
        let unconfigured: Arc<dyn flm_agent::InferenceBackend> =
            Arc::new(crate::state::UnconfiguredBackend::default());
        app.clear_local_backends(Arc::clone(&unconfigured))?;
        app.switch_backend(flm_chat::BackendTarget::Local(unconfigured))?;
    }
    drop(mount_guard);

    if (switching_from_remote || was_remote_exec)
        && !crate::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT
            .load(std::sync::atomic::Ordering::Relaxed)
    {
        let app_for_mount = Arc::clone(app);
        tokio::spawn(async move {
            super::ensure_target_model_mounted_with_generation(
                &app_for_mount,
                None,
                None,
                LocalMountOrigin::Explicit,
                local_gen,
            )
            .await;
        });
    }
    Ok(())
}

/// Mounts a local model directory into the active [`ChatApp`] using Vulkan/Wgpu/CPU compute,
/// emitting structured [`flm_chat::OperationProgress`] stages (`L80.H.7`).
///
/// # Errors
/// Returns [`ChatError`] if model validation, context initialization, or engine loading fails.
pub async fn mount_local_model_dir(
    app: &Arc<ChatApp>,
    model_dir: std::path::PathBuf,
) -> Result<(), ChatError> {
    mount_local_model_dir_with_origin(app, model_dir, LocalMountOrigin::Explicit).await
}

/// Mounts a local model directory with an explicit [`LocalMountOrigin`].
///
/// When `origin == LocalMountOrigin::BackgroundAuto`, re-checks whether active execution or
/// `[routing].default` has switched to `Remote` (or the global `ChatApp` was superseded) while
/// holding `MOUNT_MUTEX` both before and after `spawn_blocking` (with zero `.await` points
/// between the final check and `switch_backend`), aborting and reclaiming resources cleanly
/// without clobbering `ExecutionPath::Remote`.
///
/// # Errors
/// Returns [`ChatError`] if model validation, context initialization, or engine loading fails.
pub async fn mount_local_model_dir_with_origin(
    app: &Arc<ChatApp>,
    model_dir: std::path::PathBuf,
    origin: LocalMountOrigin,
) -> Result<(), ChatError> {
    let expected_gen =
        (origin == LocalMountOrigin::Explicit).then(super::current_model_selection_generation);
    mount_local_model_dir_with_generation(app, model_dir, origin, expected_gen).await
}

#[cfg(not(target_arch = "wasm32"))]
async fn mount_strata_pack_dir(
    app: &Arc<ChatApp>,
    model_dir: &std::path::Path,
    origin: LocalMountOrigin,
    expected_gen: Option<u64>,
) -> Result<(), ChatError> {
    let dir_for_strata = model_dir.to_path_buf();
    let strata_cfg = app.config_snapshot();
    let strata_wgpu_bounds =
        super::wgpu_bounds_policy_from_config(strata_cfg.engine.wgpu_shader_bounds);
    let strata_outcome = tokio::task::spawn_blocking(move || {
        const STRATA_DEFAULT_AUTO_CONTEXT_LEN: usize = 0;
        super::fit::apply_mount_cpu_config(&strata_cfg.cpu);
        let merged_memory = super::fit::merge_mount_memory_config(
            &flm_engine::load_memory_config_from_dir(&dir_for_strata),
            &strata_cfg.memory,
        );
        let memory_budget_bytes = super::fit::parse_mount_memory_ceiling(&merged_memory);
        let (requested_ctx, _strict) =
            super::fit::resolve_mount_context_override(strata_cfg.backends.local.max_context);
        let residency_mode = match merged_memory.mode {
            Some(flm_config::MemoryCoexistenceMode::CoexistFriendly) => {
                flm_common::memory_budget::StrataResidencyMode::LowRamStream
            }
            Some(
                flm_config::MemoryCoexistenceMode::MaxPerformance
                | flm_config::MemoryCoexistenceMode::BalancedAuto,
            )
            | None => flm_common::memory_budget::StrataResidencyMode::Auto,
        };
        let gpu_device = match super::shared_compute_device_with_bounds_policy(strata_wgpu_bounds) {
            Ok(dev) => Some(dev),
            Err(err) => {
                tracing::debug!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %err,
                    "shared GPU unavailable for StrataBackend mount; using CPU SIMD"
                );
                None
            }
        };
        let max_context_len = match requested_ctx {
            Some(ctx) => ctx,
            None => STRATA_DEFAULT_AUTO_CONTEXT_LEN,
        };
        flm_serve::StrataBackend::load(
            &dir_for_strata,
            flm_engine::strata_exec::StrataLoadOptions {
                residency_mode,
                max_context_len,
                memory_budget_bytes,
                gpu_device,
                ..flm_engine::strata_exec::StrataLoadOptions::default()
            },
        )
        .map(Arc::new)
        .map_err(|e| ChatError::Internal {
            details: format!("strata pack load failed: {e}"),
        })
    })
    .await
    .map_err(|e| ChatError::Internal {
        details: format!("strata mount task join error: {e}"),
    })?;
    let strata = match strata_outcome {
        Ok(b) => b,
        Err(err) => {
            clear_aborted_mount_live_phases(model_dir);
            crate::state::set_last_mount_error(Some(err.to_string()));
            emit_mount_stage(
                app,
                3,
                flm_chat::OperationStage::Failed {
                    reason: err.to_string(),
                },
            );
            return Err(err);
        }
    };
    upsert_mounted_model_in_catalogue(app, model_dir, None).await;
    if (origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app))
        || is_superseded_explicit_mount(origin, expected_gen)
    {
        abort_background_strata_mount(app, model_dir, Some(strata)).await;
        return Ok(());
    }
    crate::state::set_last_mount_error(None);
    crate::state::set_local_backend(None);
    set_strata_backend(Some(Arc::clone(&strata)));
    let strata_dyn = super::wrap_backend_with_checkpoint_sampling(strata, Some(model_dir));
    if let Some(model_id) = canonical_local_model_id(model_dir) {
        app.register_local_model_backend(model_id, Arc::clone(&strata_dyn));
    }
    if let Some(raw_file_name) = model_dir.file_name().and_then(|n| n.to_str())
        && canonical_local_model_id(model_dir) != Some(raw_file_name)
    {
        app.register_local_model_backend(raw_file_name, Arc::clone(&strata_dyn));
    }
    let full_path_key = model_dir.to_string_lossy();
    if !full_path_key.is_empty()
        && canonical_local_model_id(model_dir) != Some(full_path_key.as_ref())
    {
        app.register_local_model_backend(full_path_key.as_ref(), Arc::clone(&strata_dyn));
    }
    app.switch_backend(flm_chat::BackendTarget::Local(strata_dyn))?;
    crate::state::set_mounted_model_dir(Some(model_dir.to_path_buf()));
    if let Some(model_id) = canonical_local_model_id(model_dir)
        && (origin == LocalMountOrigin::Explicit || !is_remote_execution_or_routing_active(app))
    {
        app.set_default_preset_model(model_id).await;
    }
    resume_in_flight_turns_if_any(app).await;
    emit_mount_stage(
        app,
        MODEL_MOUNT_TOTAL_STAGES,
        flm_chat::OperationStage::Completed,
    );
    Ok(())
}

/// Mounts a local model directory or single-file `.gguf` checkpoint while verifying `expected_gen`
/// across `MOUNT_MUTEX` and `spawn_blocking` boundaries (`[P1-2]`, `[P1-3]`).
pub(crate) async fn mount_local_model_dir_with_generation(
    app: &Arc<ChatApp>,
    model_dir: std::path::PathBuf,
    origin: LocalMountOrigin,
    expected_gen: Option<u64>,
) -> Result<(), ChatError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mount_guard = MOUNT_MUTEX
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;

        if (origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app))
            || is_superseded_explicit_mount(origin, expected_gen)
        {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                path = %model_dir.display(),
                "aborting local mount before load because execution/routing switched or selection was superseded"
            );
            drop(mount_guard);
            return Ok(());
        }

        crate::state::set_last_mount_error(None);
        emit_mount_stage(app, 1, flm_chat::OperationStage::Validating);

        if try_rebind_already_mounted_local(app, &model_dir, origin, expected_gen).await? {
            drop(mount_guard);
            return Ok(());
        }

        if super::validate_local_disk_checkpoint(&model_dir.to_string_lossy()).is_ok() {
            teardown_mounted_local_backend(app).await;
            if (origin == LocalMountOrigin::BackgroundAuto
                && should_abort_background_auto_mount(app))
                || is_superseded_explicit_mount(origin, expected_gen)
            {
                abort_background_local_mount(app, &model_dir, None).await;
                drop(mount_guard);
                return Ok(());
            }
        }

        emit_mount_stage(app, 2, flm_chat::OperationStage::InitializingDevice);

        if flm_engine::strata_exec::StrataEngine::is_strata_pack_dir(&model_dir) {
            let outcome = mount_strata_pack_dir(app, &model_dir, origin, expected_gen).await;
            drop(mount_guard);
            return outcome;
        }

        let dir_for_load = model_dir.clone();
        let app_for_load = Arc::clone(app);
        let load_outcome = tokio::task::spawn_blocking(move || {
            load_local_backend_blocking(&app_for_load, &dir_for_load)
        })
        .await
        .map_err(|e| ChatError::Internal {
            details: format!("mount task join error: {e}"),
        })?;

        let (runtime, model_spec) = match load_outcome {
            Ok(pair) => pair,
            Err(err) => {
                clear_aborted_mount_live_phases(&model_dir);
                let err_msg = format!(
                    "Failed to mount model '{}': {err}",
                    model_dir.file_name().map_or_else(
                        || model_dir.display().to_string(),
                        |n| n.to_string_lossy().into_owned()
                    )
                );
                crate::state::set_last_mount_error(Some(err_msg));
                emit_mount_stage(
                    app,
                    3,
                    flm_chat::OperationStage::Failed {
                        reason: err.to_string(),
                    },
                );
                return Err(err);
            }
        };

        upsert_mounted_model_in_catalogue(app, &model_dir, Some(model_spec)).await;

        if (origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app))
            || is_superseded_explicit_mount(origin, expected_gen)
        {
            tracing::info!(
                target: crate::names::TARGET_FLM_FFI,
                path = %model_dir.display(),
                "aborting local mount after load because execution/routing switched or explicit selection was superseded"
            );
            abort_background_local_mount(app, &model_dir, Some(runtime)).await;
            drop(mount_guard);
            return Ok(());
        }

        // Synchronous atomic commit section — zero `.await` points between remote/generation guard and switch_backend.
        crate::state::set_last_mount_error(None);
        set_strata_backend(None);
        crate::state::set_local_backend(Some(Arc::clone(&runtime)));
        let runtime_dyn =
            super::wrap_backend_with_checkpoint_sampling(runtime, Some(model_dir.as_path()));
        if let Some(model_id) = canonical_local_model_id(&model_dir) {
            app.register_local_model_backend(model_id, Arc::clone(&runtime_dyn));
        }
        if let Some(raw_file_name) = model_dir.file_name().and_then(|n| n.to_str())
            && canonical_local_model_id(&model_dir) != Some(raw_file_name)
        {
            app.register_local_model_backend(raw_file_name, Arc::clone(&runtime_dyn));
        }
        let full_path_key = model_dir.to_string_lossy();
        if !full_path_key.is_empty()
            && canonical_local_model_id(&model_dir) != Some(full_path_key.as_ref())
        {
            app.register_local_model_backend(full_path_key.as_ref(), Arc::clone(&runtime_dyn));
        }
        app.switch_backend(flm_chat::BackendTarget::Local(runtime_dyn))?;
        crate::state::set_mounted_model_dir(Some(model_dir.clone()));

        if let Some(model_id) = canonical_local_model_id(&model_dir)
            && (origin == LocalMountOrigin::Explicit || !is_remote_execution_or_routing_active(app))
        {
            app.set_default_preset_model(model_id).await;
        }
        resume_in_flight_turns_if_any(app).await;
        emit_mount_stage(
            app,
            MODEL_MOUNT_TOTAL_STAGES,
            flm_chat::OperationStage::Completed,
        );
        drop(mount_guard);
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        if app.models_dir().as_os_str().is_empty()
            || model_dir.as_os_str().is_empty()
            || origin == LocalMountOrigin::BackgroundAuto
            || expected_gen.is_some()
        {
            return Err(ChatError::Internal {
                details: "Local backend not supported on wasm32 yet".to_owned(),
            });
        }
        Err(ChatError::Internal {
            details: "Local backend not supported on wasm32 yet".to_owned(),
        })
    }
}

/// Handles an Android `ComponentCallbacks2.onTrimMemory(level)` lifecycle callback over FFI (`docs/android.md` §1.3.4, `L43.3`).
///
/// # Errors
/// Returns [`ChatError`] if `level` is not a valid Android `ComponentCallbacks2` trim constant.
pub fn on_android_trim_memory_report(
    level: i32,
) -> Result<flm_runtime::MemoryTrimReport, ChatError> {
    crate::state::run_boundary_sync(|| {
        let trim_level =
            flm_runtime::MemoryTrimLevel::try_from(level).map_err(|e| ChatError::Internal {
                details: e.to_string(),
            })?;

        let report = if let Some(backend) = crate::state::get_local_backend() {
            backend.on_trim_memory(trim_level)
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            let strata_reclaimed = get_strata_backend().map(|strata| strata.trim_memory());
            #[cfg(target_arch = "wasm32")]
            let strata_reclaimed: Option<u64> = None;
            let madvise_bytes_reclaimed = match strata_reclaimed {
                Some(bytes) => match usize::try_from(bytes) {
                    Ok(n) => n,
                    Err(err) => {
                        tracing::warn!(error = %err, "StrataBackend trim_memory bytes overflowed usize");
                        usize::MAX
                    }
                },
                None => 0,
            };
            flm_runtime::MemoryTrimReport {
                prefix_entries_evicted: 0,
                madvise_bytes_reclaimed,
                target_slot_pool_cap: 0,
                target_slot_pool_bytes: 0,
                active_generation_preserved: true,
            }
        };
        let reclaimed_bytes = match u64::try_from(report.madvise_bytes_reclaimed) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(error = %err, "madvise_bytes_reclaimed overflowed u64");
                u64::MAX
            }
        };
        let progress = flm_chat::OperationProgress::new(
            flm_chat::OperationKind::ModelMount,
            reclaimed_bytes,
            report.target_slot_pool_bytes,
            flm_chat::OperationStage::MemoryTrimmed {
                detail: format!(
                    "level={trim_level:?} evicted={} reclaimed={} target_pool_bytes={}",
                    report.prefix_entries_evicted,
                    report.madvise_bytes_reclaimed,
                    report.target_slot_pool_bytes
                ),
            },
        );
        match crate::state::get_app() {
            Ok(app) => app.emit_operation_progress(progress),
            Err(not_init_err) => {
                tracing::trace!(
                    error = %not_init_err,
                    "global app not initialized during trim progress emission"
                );
                flm_chat::models::record_global_operation_progress(progress);
            }
        }
        Ok(report)
    })
}

/// Returns the shared FFI [`flm_agent::delivery_guard::AsyncExecutionContext`] (`L72.E.6`).
#[must_use]
pub fn ffi_async_execution_context() -> &'static flm_agent::delivery_guard::AsyncExecutionContext {
    static GLOBAL_CTX: std::sync::OnceLock<flm_agent::delivery_guard::AsyncExecutionContext> =
        std::sync::OnceLock::new();
    GLOBAL_CTX.get_or_init(|| {
        flm_agent::delivery_guard::AsyncExecutionContext::new(
            flm_agent::delivery_guard::DEFAULT_EXECUTION_CONTEXT_RUN_ID,
        )
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn strata_mount_rebind_trim_and_teardown_lifecycle() {
        crate::state::reset_app();
        let tmp = tempfile::tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        let pack_dir = tmp.path().join("strata-pack");
        flm_engine::strata_exec::write_synthetic_strata_pack(
            &pack_dir,
            flm_engine::strata_exec::SyntheticStrataOptions {
                expert_format: flm_engine::strata_exec::StrataExpertFormat::Q3kIq4Nl,
                seed: 0x191C_FF10,
                nvfp4_ple: false,
            },
        )
        .expect("write synthetic strata pack");

        let app = Arc::new(
            ChatApp::open(
                flm_chat::ChatConfig::new(store_dir),
                Arc::new(crate::state::UnconfiguredBackend::default()),
            )
            .await
            .expect("open ChatApp"),
        );
        crate::state::set_app(Arc::clone(&app));

        mount_local_model_dir(&app, pack_dir.clone())
            .await
            .expect("mount strata pack");
        let first_mounted = get_strata_backend().expect("StrataBackend tracked in FFI state");

        // Second mount on the same pack directory must rebind without reloading!
        mount_local_model_dir(&app, pack_dir.clone())
            .await
            .expect("rebind strata pack");
        let second_mounted = get_strata_backend().expect("StrataBackend still tracked");
        assert!(
            Arc::ptr_eq(&first_mounted, &second_mounted),
            "rebind must reuse mounted StrataBackend Arc without reloading weights"
        );

        // Android trim_memory(UI_HIDDEN = 20) must reclaim StrataBackend memory honestly!
        let trim_report = on_android_trim_memory_report(20).expect("on_android_trim_memory_report");
        assert!(
            trim_report.madvise_bytes_reclaimed > 0,
            "trim_memory must report reclaimed Strata bytes (got {})",
            trim_report.madvise_bytes_reclaimed
        );

        teardown_mounted_local_backend(&app).await;
        assert!(
            get_strata_backend().is_none(),
            "teardown must drop mounted StrataBackend"
        );
        crate::state::reset_app();
    }
}
