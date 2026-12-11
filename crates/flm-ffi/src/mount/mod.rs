#![forbid(unsafe_code)]
//! Internal backend mounting, progress subscription, and FFI DTO conversions outside `crate::api`.

use std::sync::Arc;

use flm_chat::{ChatApp, ChatError};

use crate::names::MODEL_MOUNT_TOTAL_STAGES;

mod remote;
pub use remote::mount_remote_backend;
pub(crate) use remote::select_primary_remote_backend;

pub(crate) static MOUNT_MUTEX: std::sync::OnceLock<tokio::sync::Mutex<()>> =
    std::sync::OnceLock::new();

/// Strongly-typed GPU compute backend kind used when mounting a local model (`L111.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackendKind {
    /// `gpu_compute::wgpu::WgpuDevice` (Metal on Apple, Vulkan/DX12/WebGPU elsewhere).
    Wgpu,
    /// `gpu_compute::vulkan::Context` (`ash` Vulkan 1.2+ / MoltenVK).
    Vulkan,
}

/// Native OS target class governing primary vs. fallback GPU backend selection (`L111.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeTargetClass {
    /// iOS / iPadOS (`target_vendor = "apple"` and `not(target_os = "macos")`).
    Ios,
    /// macOS (`target_os = "macos"`).
    MacOs,
    /// Android (`target_os = "android"`).
    Android,
    /// Linux (`target_os = "linux"`).
    Linux,
    /// Windows (`target_os = "windows"`).
    Windows,
}

impl NativeTargetClass {
    /// All native target classes covered by [`NATIVE_BACKEND_ORDER_TABLE`].
    pub const ALL: [Self; 5] = [
        Self::Ios,
        Self::MacOs,
        Self::Android,
        Self::Linux,
        Self::Windows,
    ];

    /// Returns the [`NativeTargetClass`] corresponding to the current compilation target.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(all(target_vendor = "apple", not(target_os = "macos"))) {
            Self::Ios
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "android") {
            Self::Android
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }
}

/// Canonical per-target GPU backend initialization order (`L111.A.2`).
///
/// iOS uses `[Wgpu, Vulkan]` (`WgpuDevice` Metal primary, MoltenVK fallback), whereas all other
/// native targets use `[Vulkan, Wgpu]` (`vulkan::Context` primary, `WgpuDevice` fallback).
pub const NATIVE_BACKEND_ORDER_TABLE: &[(NativeTargetClass, [GpuBackendKind; 2])] = &[
    (
        NativeTargetClass::Ios,
        [GpuBackendKind::Wgpu, GpuBackendKind::Vulkan],
    ),
    (
        NativeTargetClass::MacOs,
        [GpuBackendKind::Vulkan, GpuBackendKind::Wgpu],
    ),
    (
        NativeTargetClass::Android,
        [GpuBackendKind::Vulkan, GpuBackendKind::Wgpu],
    ),
    (
        NativeTargetClass::Linux,
        [GpuBackendKind::Vulkan, GpuBackendKind::Wgpu],
    ),
    (
        NativeTargetClass::Windows,
        [GpuBackendKind::Vulkan, GpuBackendKind::Wgpu],
    ),
];

/// Default fallback backend order if a target class is not found in [`NATIVE_BACKEND_ORDER_TABLE`].
const DEFAULT_NATIVE_BACKEND_ORDER: [GpuBackendKind; 2] =
    [GpuBackendKind::Vulkan, GpuBackendKind::Wgpu];

/// Looks up the ordered `[primary, fallback]` [`GpuBackendKind`] pair for `target` in [`NATIVE_BACKEND_ORDER_TABLE`].
#[must_use]
pub const fn backend_order_for_target(target: NativeTargetClass) -> &'static [GpuBackendKind; 2] {
    let mut table = NATIVE_BACKEND_ORDER_TABLE;
    while let [(entry_target, order), rest @ ..] = table {
        if matches!(
            (*entry_target, target),
            (NativeTargetClass::Ios, NativeTargetClass::Ios)
                | (NativeTargetClass::MacOs, NativeTargetClass::MacOs)
                | (NativeTargetClass::Android, NativeTargetClass::Android)
                | (NativeTargetClass::Linux, NativeTargetClass::Linux)
                | (NativeTargetClass::Windows, NativeTargetClass::Windows)
        ) {
            return order;
        }
        table = rest;
    }
    &DEFAULT_NATIVE_BACKEND_ORDER
}

/// Backend order honouring [`crate::names::ENV_FLM_FFI_GPU_BACKEND`], else [`backend_order_for_target`].
#[must_use]
pub fn effective_backend_order() -> &'static [GpuBackendKind] {
    const WGPU_ONLY: [GpuBackendKind; 1] = [GpuBackendKind::Wgpu];
    const VULKAN_ONLY: [GpuBackendKind; 1] = [GpuBackendKind::Vulkan];
    match std::env::var(crate::names::ENV_FLM_FFI_GPU_BACKEND) {
        Ok(v) if v.eq_ignore_ascii_case(crate::names::GPU_BACKEND_NAME_WGPU) => &WGPU_ONLY,
        Ok(v) if v.eq_ignore_ascii_case(crate::names::GPU_BACKEND_NAME_VULKAN) => &VULKAN_ONLY,
        Ok(v) => {
            tracing::warn!(value = %v, "unrecognized FLM_FFI_GPU_BACKEND; using target default order");
            backend_order_for_target(NativeTargetClass::current())
        }
        Err(_unset) => backend_order_for_target(NativeTargetClass::current()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
static SHARED_COMPUTE_DEVICE: std::sync::OnceLock<
    std::sync::Mutex<Option<Arc<dyn gpu_compute::ComputeDevice>>>,
> = std::sync::OnceLock::new();

/// Maps [`flm_config::WgpuShaderBoundsConfig`] (`[engine].wgpu_shader_bounds`) to the
/// domain-agnostic [`gpu_compute::WgpuShaderBoundsPolicy`] (`L192.B`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub const fn wgpu_bounds_policy_from_config(
    cfg: flm_config::WgpuShaderBoundsConfig,
) -> gpu_compute::WgpuShaderBoundsPolicy {
    match cfg {
        flm_config::WgpuShaderBoundsConfig::Checked => gpu_compute::WgpuShaderBoundsPolicy::Checked,
        flm_config::WgpuShaderBoundsConfig::Trusted => gpu_compute::WgpuShaderBoundsPolicy::Trusted,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn configured_wgpu_bounds_policy() -> gpu_compute::WgpuShaderBoundsPolicy {
    match crate::state::get_app() {
        Ok(app) => wgpu_bounds_policy_from_config(app.config_snapshot().engine.wgpu_shader_bounds),
        Err(err) => {
            let fallback = gpu_compute::WgpuShaderBoundsPolicy::default_for_native_platform();
            tracing::debug!(
                error = %err,
                %fallback,
                "config state not yet initialized when reading wgpu_shader_bounds; using native default"
            );
            fallback
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn existing_device_matches_wgpu_bounds_policy(
    device: &dyn gpu_compute::ComputeDevice,
    effective_policy: gpu_compute::WgpuShaderBoundsPolicy,
) -> bool {
    match device
        .as_any()
        .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
    {
        Some(wgpu_dev) => wgpu_dev.shader_bounds_policy() == effective_policy,
        None => true,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn initialize_compute_device_for_order(
    order: &[GpuBackendKind],
    bounds_policy: gpu_compute::WgpuShaderBoundsPolicy,
) -> Result<Arc<dyn gpu_compute::ComputeDevice>, ChatError> {
    let effective_policy = gpu_compute::resolve_wgpu_shader_bounds_policy(bounds_policy);
    let mutex = SHARED_COMPUTE_DEVICE.get_or_init(|| std::sync::Mutex::new(None));
    {
        let guard = match mutex.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(ref existing) = *guard
            && !existing.is_lost()
            && existing_device_matches_wgpu_bounds_policy(existing.as_ref(), effective_policy)
        {
            return Ok(Arc::clone(existing));
        }
    }

    let mut errors = Vec::with_capacity(order.len());
    for &backend in order {
        match backend {
            GpuBackendKind::Wgpu => {
                let wgpu_opts = gpu_compute::wgpu::WgpuDeviceOptions::default()
                    .with_shader_bounds_policy(bounds_policy);
                match gpu_compute::wgpu::WgpuDevice::new_with_options(wgpu_opts) {
                    Ok(dev) => {
                        let arc_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(dev);
                        let mut guard = match mutex.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        *guard = Some(Arc::clone(&arc_dev));
                        drop(guard);
                        return Ok(arc_dev);
                    }
                    Err(err) => errors.push(format!("Wgpu/Metal: {err}")),
                }
            }
            GpuBackendKind::Vulkan => match gpu_compute::vulkan::Context::builder()
                .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
                .build()
            {
                Ok(vk) => {
                    let arc_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk);
                    let mut guard = match mutex.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    *guard = Some(Arc::clone(&arc_dev));
                    drop(guard);
                    return Ok(arc_dev);
                }
                Err(err) => errors.push(format!("Vulkan: {err}")),
            },
        }
    }
    Err(ChatError::Internal {
        details: format!("GPU initialization failed ({})", errors.join("; ")),
    })
}

/// Returns the shared process-wide [`gpu_compute::ComputeDevice`] initialized with an explicit
/// programmatic [`gpu_compute::WgpuShaderBoundsPolicy`] (`L192.B`).
///
/// # Errors
/// Returns [`ChatError::Internal`] if all candidate GPU backends fail to initialize.
#[cfg(not(target_arch = "wasm32"))]
pub fn shared_compute_device_with_bounds_policy(
    bounds_policy: gpu_compute::WgpuShaderBoundsPolicy,
) -> Result<Arc<dyn gpu_compute::ComputeDevice>, ChatError> {
    initialize_compute_device_for_order(effective_backend_order(), bounds_policy)
}

/// Returns the shared process-wide [`gpu_compute::ComputeDevice`] initialized according to the
/// canonical native target backend order (`L111.A.2`) and active `[engine].wgpu_shader_bounds`
/// setting (`L192.B`).
///
/// # Errors
/// Returns [`ChatError::Internal`] if all candidate GPU backends fail to initialize.
#[cfg(not(target_arch = "wasm32"))]
pub fn shared_compute_device() -> Result<Arc<dyn gpu_compute::ComputeDevice>, ChatError> {
    shared_compute_device_with_bounds_policy(configured_wgpu_bounds_policy())
}

mod selectors;
use selectors::{
    find_ready_installed_local_checkpoint, is_unambiguous_remote_namespace_selector,
    resolve_explicit_input_local_model_id, resolve_requested_local_model_id,
};
pub(crate) use selectors::{
    is_auto_routing_selector, resolve_explicit_local_selector,
    resolve_explicit_tier_or_remote_target_id,
};
pub use selectors::{
    is_known_remote_model_selector, is_remote_execution_or_routing_active,
    looks_like_local_disk_path, validate_local_disk_checkpoint,
};

static MODEL_SELECTION_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Increments and returns the next monotonic model-selection generation token (`[P1-3]`).
pub(crate) fn next_model_selection_generation() -> u64 {
    MODEL_SELECTION_GENERATION
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        .saturating_add(1)
}

/// Returns the current monotonic model-selection generation counter.
#[must_use]
pub fn current_model_selection_generation() -> u64 {
    MODEL_SELECTION_GENERATION.load(std::sync::atomic::Ordering::SeqCst)
}

/// Resets the model-selection generation counter during test/app resets (`reset_app`).
pub(crate) fn reset_model_selection_generation() {
    MODEL_SELECTION_GENERATION.store(0, std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(target_arch = "wasm32"))]
    set_strata_backend(None);
}

/// Returns `true` if `model_id` resolves to an installed local checkpoint whose weight/spec files
/// are ready on disk.
pub async fn is_ready_local_checkpoint_id(app: &Arc<ChatApp>, model_id: &str) -> bool {
    find_ready_installed_local_checkpoint(app, model_id)
        .await
        .is_some()
}

/// Serializes explicit remote, OS, peer, or cloud-tier backend switches under `MOUNT_MUTEX` (`[P1-3]`).
pub(crate) async fn mount_explicit_tier_target_serialized(
    app: &Arc<ChatApp>,
    target_id: &str,
    expected_gen: Option<u64>,
) {
    let mount_guard = MOUNT_MUTEX
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    if expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation()) {
        drop(mount_guard);
        return;
    }
    if let Err(err) = app.mount_tier_target_backend(target_id) {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            model_id = %target_id,
            error = %err,
            "mount_tier_target_backend note during explicit selection"
        );
    }
    drop(mount_guard);
}

fn is_same_model_dir(a: &std::path::Path, b: &std::path::Path) -> bool {
    a == b
        || matches!(
            (std::fs::canonicalize(a), std::fs::canonicalize(b)),
            (Ok(a_canon), Ok(b_canon)) if a_canon == b_canon
        )
}

/// Host [`flm_chat::app::LocalModelMounter`] implementation that loads installed local weight
/// checkpoints from disk when `Auto` or tier routing selects a ready model not yet in RAM.
#[derive(Debug, Default, Clone, Copy)]
pub struct FfiLocalModelMounter;

impl flm_chat::app::LocalModelMounter for FfiLocalModelMounter {
    fn mount_local_model<'a>(
        &'a self,
        app: &'a ChatApp,
        model_id: &'a str,
    ) -> flm_chat::app::LocalModelMountFuture<'a> {
        Box::pin(async move {
            if matches!(
                app.backend().caps().execution_path,
                flm_chat::ExecutionPath::Mock | flm_chat::ExecutionPath::Remote
            ) {
                return Ok(false);
            }
            let app_arc = Arc::new(app.clone());
            mount_installed_local_model_by_id(
                &app_arc,
                model_id,
                LocalMountOrigin::BackgroundAuto,
                None,
            )
            .await
        })
    }
}

fn existing_local_or_strata_backend() -> Option<Arc<dyn flm_agent::InferenceBackend>> {
    if let Some(local) = crate::state::get_local_backend() {
        let dyn_local: Arc<dyn flm_agent::InferenceBackend> = local;
        return Some(dyn_local);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(strata) = get_strata_backend() {
        let dyn_strata: Arc<dyn flm_agent::InferenceBackend> = strata;
        return Some(dyn_strata);
    }
    None
}

async fn mount_installed_local_model_by_id(
    app: &Arc<ChatApp>,
    target_id: &str,
    origin: LocalMountOrigin,
    expected_gen: Option<u64>,
) -> Result<bool, ChatError> {
    if expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation()) {
        return Ok(false);
    }
    if let Some(entry) = find_ready_installed_local_checkpoint(app, target_id).await {
        {
            let mount_guard = MOUNT_MUTEX
                .get_or_init(|| tokio::sync::Mutex::new(()))
                .lock()
                .await;
            if (origin == LocalMountOrigin::BackgroundAuto
                && is_remote_execution_or_routing_active(app))
                || expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation())
            {
                drop(mount_guard);
                return Ok(false);
            }
            let existing_local = existing_local_or_strata_backend();
            if let Some(local) = existing_local
                && crate::state::get_mounted_model_dir()
                    .is_some_and(|cur| is_same_model_dir(&cur, &entry.path))
            {
                let wrapped =
                    wrap_backend_with_checkpoint_sampling(local, Some(entry.path.as_path()));
                if let Err(err) = app.switch_backend(flm_chat::BackendTarget::Local(wrapped)) {
                    tracing::warn!(
                        target: crate::names::TARGET_FLM_FFI,
                        error = %err,
                        "failed to rebind mounted target local backend onto ChatApp"
                    );
                }
                drop(mount_guard);
                return Ok(true);
            }
            drop(mount_guard);
        }
        let has_any_mounted_local = existing_local_or_strata_backend().is_some();
        if !app.inner().active_turns.lock().await.is_empty() && has_any_mounted_local {
            return Ok(false);
        }
        match Box::pin(mount_local_model_dir_with_generation(
            app,
            entry.path,
            origin,
            expected_gen,
        ))
        .await
        {
            Ok(()) => {
                if (origin == LocalMountOrigin::BackgroundAuto
                    && is_remote_execution_or_routing_active(app))
                    || expected_gen
                        .is_some_and(|gen_id| gen_id != current_model_selection_generation())
                {
                    return Ok(false);
                }
                return Ok(true);
            }
            Err(err) => {
                tracing::warn!(
                    target: crate::names::TARGET_FLM_FFI,
                    model_id = %target_id,
                    "failed to mount requested target model: {err}"
                );
            }
        }
    }
    Ok(false)
}

/// Ensures that if the conversation or turn input targets a specific ready local model in the
/// catalogue, that model is mounted before turn execution (`L111.A.2`).
pub async fn ensure_target_model_mounted(
    app: &Arc<ChatApp>,
    conv: Option<&flm_chat::ConversationId>,
    input: Option<&flm_chat::UserInput>,
) {
    ensure_target_model_mounted_with_origin(app, conv, input, LocalMountOrigin::BackgroundAuto)
        .await;
}

/// Ensures the requested target local model is mounted using an explicit [`LocalMountOrigin`].
pub async fn ensure_target_model_mounted_with_origin(
    app: &Arc<ChatApp>,
    conv: Option<&flm_chat::ConversationId>,
    input: Option<&flm_chat::UserInput>,
    origin: LocalMountOrigin,
) {
    ensure_target_model_mounted_with_generation(app, conv, input, origin, None).await;
}

/// Ensures the requested target local model is mounted while honouring an optional selection generation.
pub(crate) async fn ensure_target_model_mounted_with_generation(
    app: &Arc<ChatApp>,
    conv: Option<&flm_chat::ConversationId>,
    input: Option<&flm_chat::UserInput>,
    origin: LocalMountOrigin,
    expected_gen: Option<u64>,
) {
    if expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation()) {
        return;
    }
    if selectors::mount_requested_os_system_model_if_any(app, conv, input).await {
        return;
    }
    let explicit_local_override = resolve_explicit_input_local_model_id(app, input).await;
    let effective_origin = if explicit_local_override.is_some() {
        LocalMountOrigin::Explicit
    } else {
        origin
    };
    if effective_origin == LocalMountOrigin::BackgroundAuto
        && is_remote_execution_or_routing_active(app)
    {
        return;
    }
    let requested_id = match explicit_local_override {
        Some(id) => Some(id),
        None => resolve_requested_local_model_id(app, conv, input).await,
    };
    if let Some(target_id) = requested_id {
        let prefer_local_checkpoint = effective_origin == LocalMountOrigin::Explicit
            && !is_unambiguous_remote_namespace_selector(app, &target_id)
            && find_ready_installed_local_checkpoint(app, &target_id)
                .await
                .is_some();
        if prefer_local_checkpoint {
            match mount_installed_local_model_by_id(app, &target_id, effective_origin, expected_gen)
                .await
            {
                Ok(true) => return,
                Ok(false) => {
                    if expected_gen
                        .is_some_and(|gen_id| gen_id != current_model_selection_generation())
                    {
                        return;
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        target: crate::names::TARGET_FLM_FFI,
                        model_id = %target_id,
                        error = %err,
                        "mount_installed_local_model_by_id note during explicit local override"
                    );
                }
            }
        }
        let tier_mount_res = {
            let mount_guard = MOUNT_MUTEX
                .get_or_init(|| tokio::sync::Mutex::new(()))
                .lock()
                .await;
            if (effective_origin == LocalMountOrigin::BackgroundAuto
                && is_remote_execution_or_routing_active(app))
                || expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation())
            {
                drop(mount_guard);
                return;
            }
            let res = app.mount_tier_target_backend(&target_id);
            drop(mount_guard);
            res
        };
        match tier_mount_res {
            Ok(true) => return,
            Ok(false) => {}
            Err(err) => {
                tracing::debug!(
                    target: crate::names::TARGET_FLM_FFI,
                    model_id = %target_id,
                    error = %err,
                    "mount_tier_target_backend note during ensure_target_model_mounted"
                );
            }
        }
        if !prefer_local_checkpoint {
            match mount_installed_local_model_by_id(app, &target_id, effective_origin, expected_gen)
                .await
            {
                Ok(true) => return,
                Ok(false) => {
                    if expected_gen
                        .is_some_and(|gen_id| gen_id != current_model_selection_generation())
                    {
                        return;
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        target: crate::names::TARGET_FLM_FFI,
                        model_id = %target_id,
                        error = %err,
                        "mount_installed_local_model_by_id note during ensure_target_model_mounted"
                    );
                }
            }
        }
    }
    if is_remote_execution_or_routing_active(app)
        || expected_gen.is_some_and(|gen_id| gen_id != current_model_selection_generation())
    {
        return;
    }
    Box::pin(ensure_ready_model_mounted_with_origin(
        app,
        LocalMountOrigin::BackgroundAuto,
    ))
    .await;
}

pub(crate) fn try_bind_existing_local_to_app(app: &Arc<ChatApp>) -> bool {
    let Some(local) = existing_local_or_strata_backend() else {
        return false;
    };
    let wrapped = wrap_backend_with_checkpoint_sampling(
        local,
        crate::state::get_mounted_model_dir().as_deref(),
    );
    if let Err(err) = app.switch_backend(flm_chat::BackendTarget::Local(wrapped)) {
        tracing::warn!(target: crate::names::TARGET_FLM_FFI, error = %err, "failed to bind existing local/strata backend onto ChatApp");
    }
    true
}

/// Ensures that if no local model is currently mounted and a ready model exists in the catalogue,
/// it is mounted before returning (waiting for any in-flight startup mount).
pub async fn ensure_ready_model_mounted(app: &Arc<ChatApp>) {
    ensure_ready_model_mounted_with_origin(app, LocalMountOrigin::BackgroundAuto).await;
}

/// Ensures that if no local model is currently mounted and a ready model exists in the catalogue,
/// it is mounted with an explicit [`LocalMountOrigin`].
pub async fn ensure_ready_model_mounted_with_origin(app: &Arc<ChatApp>, origin: LocalMountOrigin) {
    static STARTUP_MOUNT_LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> =
        std::sync::OnceLock::new();
    if origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app) {
        return;
    }
    let startup_guard = STARTUP_MOUNT_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    {
        let in_flight_mount = MOUNT_MUTEX
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await;
        if (origin == LocalMountOrigin::BackgroundAuto && should_abort_background_auto_mount(app))
            || try_bind_existing_local_to_app(app)
        {
            drop(in_flight_mount);
            drop(startup_guard);
            return;
        }
        drop(in_flight_mount);
    }
    let scan_res = {
        let mut cat = app.catalogue().write().await;
        cat.scan_if_stale().await
    };
    match scan_res {
        Ok(entries) => {
            let base_budget = flm_common::model_fitness::load_budget_bytes(0);
            #[cfg(not(target_arch = "wasm32"))]
            let load_budget = fit::parse_mount_memory_ceiling(&app.config_snapshot().memory)
                .map_or(base_budget, |cap| base_budget.min(cap));
            #[cfg(target_arch = "wasm32")]
            let load_budget = base_budget;
            let mut ready_entries: Vec<_> = entries
                .into_iter()
                .filter(|e| {
                    e.status.is_ready()
                        && (e.disk_usage_bytes < flm_common::MIB
                            || flm_common::model_fitness::evaluate_model_fitness_with_spec(
                                &e.id,
                                e.disk_usage_bytes,
                                e.spec.as_ref(),
                                load_budget,
                            )
                            .can_load())
                })
                .collect();
            ready_entries.sort_by_key(|entry| {
                let is_synthetic_tiny = entry.id.eq_ignore_ascii_case("flm-tiny")
                    || entry.disk_usage_bytes < 10 * 1024 * 1024;
                let is_default = entry.id.eq_ignore_ascii_case(flm_chat::DEFAULT_MODEL_NAME);
                let lower_id = entry.id.to_ascii_lowercase();
                let fit = flm_common::model_fitness::evaluate_model_fitness_with_spec(
                    &entry.id,
                    entry.disk_usage_bytes,
                    entry.spec.as_ref(),
                    load_budget,
                );
                let effective_bytes =
                    flm_common::model_fitness::effective_resident_weight_bytes_for_spec(
                        entry.disk_usage_bytes,
                        entry.spec.as_ref(),
                    );
                let non_zero_bytes = if effective_bytes == 0 {
                    u64::MAX
                } else {
                    effective_bytes
                };
                (
                    is_synthetic_tiny,
                    fit.verdict,
                    non_zero_bytes,
                    !is_default,
                    entry.id.len(),
                    lower_id,
                )
            });
            for ready_entry in ready_entries {
                if (origin == LocalMountOrigin::BackgroundAuto
                    && should_abort_background_auto_mount(app))
                    || existing_local_or_strata_backend().is_some()
                {
                    break;
                }
                match Box::pin(mount_local_model_dir_with_origin(
                    app,
                    ready_entry.path,
                    origin,
                ))
                .await
                {
                    Ok(()) => break,
                    Err(err) => {
                        tracing::warn!(
                            target: crate::names::TARGET_FLM_FFI,
                            model_id = %ready_entry.id,
                            "failed to auto-mount installed model: {err}"
                        );
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                "failed to scan model catalogue during ensure_ready_model_mounted: {err}"
            );
        }
    }
    drop(startup_guard);
}

/// Resumes any interrupted in-flight turns recorded in the durable ledger and attaches stream forwarders.
pub(crate) async fn resume_in_flight_turns_if_any(app: &Arc<ChatApp>) {
    match app.resume_in_flight_turns().await {
        Ok(resumed_turns) => {
            let mut resumed_turn_count = 0usize;
            for resumed_turn in resumed_turns {
                resumed_turn_count = resumed_turn_count.saturating_add(1);
                flm_chat::ownership::spawn_background_owned(
                    None,
                    flm_chat::ownership::AsyncTaskKind::Turn,
                    crate::api::chat::forward_resumed_turn_stream(resumed_turn),
                );
            }
            if resumed_turn_count > 0 {
                tracing::info!(
                    target: crate::names::TARGET_FLM_FFI,
                    resumed_turn_count,
                    "Resumed in-flight turns and attached event streams"
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                "Failed to resume in-flight turns: {err}"
            );
        }
    }
}

/// Subscribes to [`flm_chat::OperationProgress`] events emitted across FFI operations (`L80.H.7`).
#[must_use]
pub fn subscribe_operation_progress_events()
-> tokio::sync::broadcast::Receiver<flm_chat::OperationProgress> {
    flm_chat::models::subscribe_operation_progress()
}

/// Returns and clears all buffered [`flm_chat::OperationProgress`] events recorded across FFI (`L80.H.7`).
#[must_use]
pub fn drain_operation_progress_events() -> Vec<flm_chat::OperationProgress> {
    let events = flm_chat::models::recent_operation_progress();
    flm_chat::models::clear_operation_progress_history();
    events
}

static LIVE_PHASE_HISTORY: std::sync::OnceLock<std::sync::Mutex<Vec<flm_chat::LivePhaseSnapshot>>> =
    std::sync::OnceLock::new();

/// Records a [`flm_chat::LivePhaseSnapshot`] in the FFI live phase trace (`L153.E.1`).
pub fn record_live_phase_snapshot(snap: flm_chat::LivePhaseSnapshot) {
    tracing::info!(
        target: crate::names::TARGET_FLM_FFI,
        phase_kind = snap.phase_kind,
        status = %snap.status_line,
        "LiveInferencePhase transition"
    );
    let mutex = LIVE_PHASE_HISTORY.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut guard = match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.len() >= 256 {
        guard.remove(0);
    }
    guard.push(snap);
}

/// Constructs and records a [`flm_chat::LivePhaseSnapshot`] for `model_id` and `phase` (`L153.E.1`).
pub fn record_live_inference_phase(
    model_id: impl Into<String>,
    phase: flm_chat::LiveInferencePhase,
) {
    record_live_phase_snapshot(flm_chat::LivePhaseSnapshot::from_phase(model_id, phase));
}

/// Returns a snapshot of recorded [`flm_chat::LivePhaseSnapshot`] transitions (`L153.E.1`).
#[must_use]
pub fn recent_live_inference_phases() -> Vec<flm_chat::LivePhaseSnapshot> {
    let mutex = LIVE_PHASE_HISTORY.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Clears the recorded [`flm_chat::LivePhaseSnapshot`] history (`L153.E.1`).
pub fn clear_live_inference_phases() {
    let mutex = LIVE_PHASE_HISTORY.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(mut g) => g.clear(),
        Err(poisoned) => poisoned.into_inner().clear(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod fit;
#[cfg(not(target_arch = "wasm32"))]
use fit::solve_model_fit_plan;
/// Eager load-time pipeline warmup module (`L142.A.2`, `L153.D.3`).
#[cfg(not(target_arch = "wasm32"))]
pub use flm_engine::warmup;

#[cfg(not(target_arch = "wasm32"))]
fn warmup_and_sync_mounted_engine(
    model_id_str: String,
    engine: &flm_engine::Engine,
    mount_dur: std::time::Duration,
) {
    record_live_inference_phase(
        model_id_str,
        flm_chat::LiveInferencePhase::WarmingUp {
            stage: "Warming GPU pipelines".to_owned(),
            done_units: 4,
            total_units: 6,
        },
    );
    let warm_up_start = std::time::Instant::now();
    if engine.force_cpu {
        engine.model.context.reset_transient_caches();
        let warm_up_dur = warm_up_start.elapsed();
        flm_runtime::worker::breakdown::record_pending_mount_and_warm_up(mount_dur, warm_up_dur);
        return;
    }
    if let Err(err) = warmup::warmup_engine(engine) {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            error = %err,
            "engine warmup encountered warning during mount; warming lazy pipelines and resetting transient GPU caches"
        );
        match engine.model.ensure_kernels() {
            Ok(kernels) => {
                if let Err(pipe_err) = kernels.warmup_model_pipelines() {
                    tracing::warn!(
                        target: crate::names::TARGET_FLM_FFI,
                        error = %pipe_err,
                        "fallback lazy pipeline warmup failed during mount"
                    );
                }
            }
            Err(kern_err) => {
                tracing::warn!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %kern_err,
                    "failed to initialize KernelRegistry during mount fallback warmup"
                );
            }
        }
        engine.model.context.reset_transient_caches();
    } else {
        engine.model.context.reclaim_transient_caches();
    }
    if let Err(err) = engine.model.context.sync_pipeline_cache() {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            error = %err,
            "failed to sync GPU pipeline cache after mount"
        );
    }
    let warm_up_dur = warm_up_start.elapsed();
    flm_runtime::worker::breakdown::record_pending_mount_and_warm_up(mount_dur, warm_up_dur);
}

#[cfg(not(target_arch = "wasm32"))]
fn emit_mount_stage(app: &ChatApp, done: u64, stage: flm_chat::OperationStage) {
    app.emit_operation_progress(flm_chat::OperationProgress::new(
        flm_chat::OperationKind::ModelMount,
        done,
        MODEL_MOUNT_TOTAL_STAGES,
        stage,
    ));
}

#[cfg(not(target_arch = "wasm32"))]
fn load_local_backend_blocking(
    app_for_load: &ChatApp,
    dir_for_load: &std::path::Path,
) -> Result<(Arc<flm_runtime::LocalBackend>, flm_common::ModelSpec), ChatError> {
    let mount_start = std::time::Instant::now();
    let model_id_str = dir_for_load.file_name().map_or_else(
        || flm_chat::DEFAULT_MODEL_NAME.to_owned(),
        |n| n.to_string_lossy().into_owned(),
    );
    let cfg_snap = app_for_load.config_snapshot();
    fit::apply_mount_cpu_config(&cfg_snap.cpu);
    let wgpu_bounds = wgpu_bounds_policy_from_config(cfg_snap.engine.wgpu_shader_bounds);
    let context = initialize_compute_device_for_order(effective_backend_order(), wgpu_bounds)?;
    context.reset_transient_caches();

    emit_mount_stage(app_for_load, 3, flm_chat::OperationStage::LoadingWeights);
    record_live_inference_phase(
        model_id_str.clone(),
        flm_chat::LiveInferencePhase::MountingWeights {
            model_id: model_id_str.clone(),
            stage: "Loading weights".to_owned(),
            done_units: 3,
            total_units: MODEL_MOUNT_TOTAL_STAGES,
        },
    );

    let is_software_vulkan = {
        let dev_debug = format!("{context:?}").to_ascii_lowercase();
        dev_debug.contains("llvmpipe")
            || dev_debug.contains("lavapipe")
            || dev_debug.contains("swiftshader")
    };
    let mount_layer_mask = match cfg_snap.placement.layer_range {
        Some(spec) => flm_engine::ActiveLayerMask::for_worker_range(spec.start, spec.end),
        None => flm_engine::ActiveLayerMask::All,
    };
    let mut engine = flm_engine::Engine::load_with_layer_mask(
        Arc::clone(&context),
        dir_for_load,
        mount_layer_mask,
    )
    .map_err(|e| {
        context.reset_transient_caches();
        ChatError::Internal {
            details: e.to_string(),
        }
    })?;
    let below_workgroup_floor = context.caps().max_workgroup_invocations
        < gpu_compute::caps::MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP;
    if below_workgroup_floor
        || (is_software_vulkan
            && engine.model.layers.len()
                > crate::names::SOFTWARE_VULKAN_MAX_LAYERS_BEFORE_CPU_CROSSOVER)
    {
        engine = engine.with_force_cpu(true);
    }

    emit_mount_stage(app_for_load, 4, flm_chat::OperationStage::PlanningExecution);

    let memory_config = fit::merge_mount_memory_config(
        &flm_engine::load_memory_config_from_dir(dir_for_load),
        &cfg_snap.memory,
    );
    let is_cpu = |dev: &dyn gpu_compute::ComputeDevice| {
        matches!(dev.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu)
    };
    // The loader moves a trunk that cannot fit the live budget onto a host `CpuDevice` (which
    // also sets `force_cpu`) while the requested compute device stays a GPU.
    let host_streamed_trunk = is_cpu(engine.model.context.as_ref()) && !is_cpu(context.as_ref());
    let allocated_expert_cache_bytes = engine.slot_pool().map(|pool| {
        let slots = match u64::try_from(pool.total_slots()).as_ref() {
            Ok(&v) => v,
            Err(_overflow) => u64::MAX,
        };
        let stride = match u64::try_from(pool.stride_bytes()).as_ref() {
            Ok(&v) => v,
            Err(_overflow) => u64::MAX,
        };
        slots.saturating_mul(stride)
    });
    let fit_plan = match solve_model_fit_plan(
        engine.model.spec(),
        engine.model.context.as_ref(),
        &fit::MountFitInputs {
            memory_config: &memory_config,
            configured_max_context: cfg_snap.backends.local.max_context,
            speculative_config: &cfg_snap.speculative,
            host_streamed_trunk,
            allocated_expert_cache_bytes,
        },
    ) {
        Ok(fp) => fp,
        Err(err) => {
            drop(engine);
            context.reset_transient_caches();
            return Err(err);
        }
    };

    let mut shape = flm_common::SessionShape::from_memory_config(&memory_config);
    shape.max_context_tokens = fit_plan.context_len;

    let effective_prefill_chunk = fit::resolve_effective_prefill_chunk(
        fit_plan.prefill_chunk,
        fit::PrefillChunkExecutionKind::for_mount(engine.force_cpu, host_streamed_trunk),
    );
    match flm_engine::PrefillChunkSize::new(effective_prefill_chunk) {
        Ok(chunk_size) => engine.prefill_chunk_size = chunk_size,
        Err(err) => tracing::debug!(error = %err, "Failed setting prefill chunk size"),
    }
    let max_pages = fit_plan
        .context_len
        .div_ceil(flm_common::policy::DEFAULT_TOKENS_PER_PAGE)
        .max(1);
    engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
        max_pages,
        tokens_per_page: flm_common::policy::DEFAULT_TOKENS_PER_PAGE,
    };

    let mut plan_caps = flm_common::host_capabilities(engine.model.context.as_ref());
    if memory_config.max_total_bytes.is_none()
        && memory_config.mode != Some(flm_config::MemoryCoexistenceMode::CoexistFriendly)
    {
        plan_caps = plan_caps.with_mmap_swap_headroom(engine.model.spec(), &shape);
    }
    plan_caps.device_memory_bytes = plan_caps.device_memory_bytes.min(fit_plan.available_bytes);
    let mut plan = flm_common::ExecutionPlan::derive(engine.model.spec(), &plan_caps, &shape)
        .map_err(|e| {
            context.reset_transient_caches();
            ChatError::Internal {
                details: e.to_string(),
            }
        })?;
    let capped_pool_slots = engine.slot_pool().and_then(|pool| {
        fit::compute_capped_slot_count(pool.num_slots(), pool.stride_bytes(), &memory_config)
    });
    if let Some(pool) = engine.slot_pool() {
        let effective_slots = capped_pool_slots.unwrap_or_else(|| pool.num_slots());
        plan = plan
            .with_resolved_residency(effective_slots, engine.model.spec().total_routed_experts());
    }
    warmup_and_sync_mounted_engine(model_id_str, &engine, mount_start.elapsed());

    crate::state::set_ffi_worker_threads_from_io_threads(plan.policy.io_threads);
    // Interleave short tool-free questions while honoring configured `[scheduling].quantum_tokens`.
    let mut options =
        flm_runtime::RuntimeOptions::from_plan(&plan).with_local_interactive_interleave();
    options.scheduling = fit::apply_configured_quantum_tokens(
        options.scheduling,
        cfg_snap.scheduling.quantum_tokens,
    );
    if let Some(max_runs) = cfg_snap.scheduling.max_concurrent_runs.filter(|&n| n > 0) {
        options.state_tiering.max_hot_sessions = max_runs;
    }
    options.state_tiering.spill_dir = Some(
        app_for_load
            .store_dir()
            .join(flm_runtime::SESSION_SPILL_DIR_NAME),
    );
    let model_spec = engine.model.spec().clone();
    let dir_model_id = dir_for_load
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let model_sampling_defaults = flm_common::ModelSamplingDefaults::from_model_dir(dir_for_load);
    let runtime = flm_runtime::LocalBackend::from_engine(Arc::new(engine), options)
        .map_err(|e| ChatError::Internal {
            details: e.to_string(),
        })?
        .with_model_id(dir_model_id)
        .with_model_sampling_defaults(model_sampling_defaults)
        .with_max_context_override(Some(fit_plan.context_len));
    if let Some(capped_slots) = capped_pool_slots {
        runtime.set_slot_pool_cap(capped_slots);
    }
    Ok((Arc::new(runtime), model_spec))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn peek_shared_compute_device() -> Option<Arc<dyn gpu_compute::ComputeDevice>> {
    SHARED_COMPUTE_DEVICE
        .get()?
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .cloned()
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn flush_compute_device_after_teardown() -> Result<(), String> {
    sampling_wrapper::flush_device_caches(peek_shared_compute_device())
}

mod lifecycle;
mod sampling_wrapper;
pub use lifecycle::*;
pub(crate) use sampling_wrapper::wrap_backend_with_checkpoint_sampling;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod wgpu_bounds_tests {
    use super::{
        GpuBackendKind, SHARED_COMPUTE_DEVICE, initialize_compute_device_for_order,
        wgpu_bounds_policy_from_config,
    };

    #[test]
    fn l192b_ffi_wgpu_mount_propagates_checked_and_trusted_bounds_policy_without_env() {
        assert_eq!(
            wgpu_bounds_policy_from_config(flm_config::WgpuShaderBoundsConfig::Checked),
            gpu_compute::WgpuShaderBoundsPolicy::Checked,
        );
        assert_eq!(
            wgpu_bounds_policy_from_config(flm_config::WgpuShaderBoundsConfig::Trusted),
            gpu_compute::WgpuShaderBoundsPolicy::Trusted,
        );
        if std::env::var_os(gpu_compute::ENV_WGPU_TRUSTED_SHADERS).is_some() {
            return;
        }
        // Clear cached slot so Wgpu initializes deterministically even if Vulkan ran earlier.
        if let Some(mutex) = SHARED_COMPUTE_DEVICE.get() {
            match mutex.lock() {
                Ok(mut g) => *g = None,
                Err(poisoned) => *poisoned.into_inner() = None,
            }
        }
        let wgpu_only = [GpuBackendKind::Wgpu];
        let checked_dev = match initialize_compute_device_for_order(
            &wgpu_only,
            gpu_compute::WgpuShaderBoundsPolicy::Checked,
        ) {
            Ok(dev) => dev,
            Err(err) => {
                assert!(
                    std::env::var_os("FLM_REQUIRE_GPU").is_none(),
                    "FLM_REQUIRE_GPU=1 set but FFI Wgpu Checked init failed: {err}"
                );
                return;
            }
        };
        let checked_wgpu = checked_dev
            .as_any()
            .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
            .expect("downcast Checked WgpuDevice");
        assert_eq!(
            checked_wgpu.shader_bounds_policy(),
            gpu_compute::WgpuShaderBoundsPolicy::Checked
        );

        // Switching config to Trusted must transparently replace the cached WgpuDevice.
        let trusted_dev = initialize_compute_device_for_order(
            &wgpu_only,
            gpu_compute::WgpuShaderBoundsPolicy::Trusted,
        )
        .expect("reinitialize FFI Wgpu device with Trusted policy");
        let trusted_wgpu = trusted_dev
            .as_any()
            .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
            .expect("downcast Trusted WgpuDevice");
        assert_eq!(
            trusted_wgpu.shader_bounds_policy(),
            gpu_compute::WgpuShaderBoundsPolicy::Trusted
        );

        // Restore clean slot for sibling tests in the binary.
        if let Some(mutex) = SHARED_COMPUTE_DEVICE.get() {
            match mutex.lock() {
                Ok(mut g) => *g = None,
                Err(poisoned) => *poisoned.into_inner() = None,
            }
        }
    }
}
