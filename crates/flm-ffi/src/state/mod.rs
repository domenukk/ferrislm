#![forbid(unsafe_code)]
//! Application state singleton and boundary panic safety wrappers.

mod thread_stores;

use std::{
    future::Future,
    panic::AssertUnwindSafe,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, RwLock},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
};
use flm_chat::{ChatApp, ChatError, ChatEvent};
use futures::FutureExt;
pub use thread_stores::tracked_thread_store_entry_counts;
pub(crate) use thread_stores::{
    FfiThreadTextSlot, clear_all_thread_stores, evict_current_thread_vad_state,
    last_thread_state_bundle_bytes_ptr, last_thread_text_ptr, store_thread_state_bundle_bytes,
    store_thread_text, with_thread_vad_state,
};

use crate::names::{ERR_APP_NOT_INITIALIZED, ERR_PANIC_CAUGHT};
/// Strongly-typed JSON wire representation of [`ChatEvent`] for Dart FFI decoding.
pub use crate::wire_event::WireTurnEvent;

static GLOBAL_APP: RwLock<Option<Arc<ChatApp>>> = RwLock::new(None);
static CUSTOM_BACKEND: RwLock<Option<Arc<dyn InferenceBackend>>> = RwLock::new(None);
static GLOBAL_LOCAL_BACKEND: RwLock<Option<Arc<flm_runtime::LocalBackend>>> = RwLock::new(None);
static MOUNTED_MODEL_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);
static LAST_MOUNT_ERROR: RwLock<Option<String>> = RwLock::new(None);
static DEFAULT_EXECUTION_PATH: OnceLock<ExecutionPath> = OnceLock::new();
static BG_RUNTIME: OnceLock<Option<tokio::runtime::Runtime>> = OnceLock::new();
static FFI_WORKER_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CHUNK_TOKEN_BUF_POOL: Mutex<Vec<u32>> = Mutex::new(Vec::new());

const FFI_BG_WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;
const UNCONFIGURED_DEFAULT_CONTEXT_TOKENS: u32 = 8192;

/// Checks out a reusable `Vec<u32>` chunk token buffer so repeated embedded-server streams avoid reallocating.
pub(crate) fn take_chunk_token_buf() -> Vec<u32> {
    let mut guard = CHUNK_TOKEN_BUF_POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut buf = std::mem::take(&mut *guard);
    drop(guard);
    buf.clear();
    buf
}

/// Returns a `Vec<u32>` chunk token buffer back to the shared pool when its capacity exceeds the cached buffer.
pub(crate) fn return_chunk_token_buf(mut buf: Vec<u32>) {
    if buf.capacity() == 0 {
        return;
    }
    buf.clear();
    let mut guard = CHUNK_TOKEN_BUF_POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if buf.capacity() > guard.capacity() {
        *guard = buf;
    }
}

/// Configure the FFI background runtime worker thread count from the planned I/O threads (`L80.D.2`).
pub fn set_ffi_worker_threads_from_io_threads(io_threads: usize) {
    if io_threads > 0 {
        FFI_WORKER_THREADS.store(io_threads, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Returns the configured or derived FFI background runtime worker thread count (`L80.D.2`).
#[must_use]
pub fn get_ffi_worker_threads() -> usize {
    derive_background_worker_threads()
}

fn detect_default_execution_path() -> ExecutionPath {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match crate::mount::shared_compute_device() {
            Ok(dev) => {
                return match dev.backend_kind() {
                    gpu_compute::BackendKind::Vulkan => ExecutionPath::GpuVulkan,
                    gpu_compute::BackendKind::Wgpu => ExecutionPath::WebGpu,
                };
            }
            Err(err) => {
                tracing::debug!("no compute device available for default execution path: {err}");
            }
        }
    }
    ExecutionPath::CpuReference
}

fn derive_background_worker_threads() -> usize {
    let configured = FFI_WORKER_THREADS.load(std::sync::atomic::Ordering::Relaxed);
    if configured > 0 {
        return configured;
    }
    flm_common::Parallelism::current()
        .worker_count()
        .clamp(2, 4)
}

pub(crate) fn get_fallback_bg_runtime() -> Option<&'static tokio::runtime::Runtime> {
    BG_RUNTIME
        .get_or_init(|| {
            let worker_threads = derive_background_worker_threads();
            match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .worker_threads(worker_threads)
                .thread_stack_size(FFI_BG_WORKER_STACK_BYTES)
                .build()
            {
                Ok(runtime) => Some(runtime),
                Err(err) => {
                    tracing::warn!(target: crate::names::TARGET_FLM_FFI, "failed to create multi-thread background runtime: {err}; falling back to current_thread");
                    match tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        Ok(current_rt) => Some(current_rt),
                        Err(fallback_err) => {
                            tracing::error!(
                                target: crate::names::TARGET_FLM_FFI,
                                error = %fallback_err,
                                "failed to build fallback current_thread runtime"
                            );
                            None
                        }
                    }
                }
            }
        })
        .as_ref()
}

/// Returns a reference to the shared multi-thread FFI background Tokio runtime, if initialized.
#[must_use]
pub fn bg_runtime() -> Option<&'static tokio::runtime::Runtime> {
    get_fallback_bg_runtime()
}

/// Spawns a background future on the current Tokio runtime or a fallback global multi-thread runtime.
pub fn spawn_bg_task<F>(fut: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => {
            handle.spawn(fut);
        }
        Err(no_rt_err) => {
            tracing::trace!(target: crate::names::TARGET_FLM_FFI, "using fallback background runtime: {no_rt_err}");
            if let Some(rt) = get_fallback_bg_runtime() {
                rt.spawn(fut);
            } else {
                tracing::error!(target: crate::names::TARGET_FLM_FFI, "no tokio runtime available; spawning OS thread fallback");
                std::thread::spawn(move || {
                    match tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        Ok(rt) => rt.block_on(fut),
                        Err(err) => {
                            tracing::error!(target: crate::names::TARGET_FLM_FFI, error = %err, "failed to build fallback current_thread runtime");
                        }
                    }
                });
            }
        }
    }
}

/// Unconfigured backend used when no external engine backend is attached.
#[derive(Debug)]
pub struct UnconfiguredBackend {
    caps: BackendCaps,
}

impl Default for UnconfiguredBackend {
    fn default() -> Self {
        let exec_path = *DEFAULT_EXECUTION_PATH.get_or_init(detect_default_execution_path);
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(UNCONFIGURED_DEFAULT_CONTEXT_TOKENS),
                execution_path: exec_path,
            },
        }
    }
}

/// Records or clears the most recent model mount failure reason.
pub fn set_last_mount_error(error: Option<String>) {
    let mut guard = match LAST_MOUNT_ERROR.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = error;
}

/// Retrieves the most recent model mount failure reason, if any.
#[must_use]
pub fn get_last_mount_error() -> Option<String> {
    let guard = match LAST_MOUNT_ERROR.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.clone()
}

impl InferenceBackend for UnconfiguredBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            message_count = req.messages.len(),
            "rejecting generation on UnconfiguredBackend"
        );
        let details = get_last_mount_error().unwrap_or_else(|| {
            "No inference model mounted; call configure_backend or select_model first".to_owned()
        });
        Box::pin(async move { Err(flm_common::Error::Config(details).to_string()) })
    }
}

/// Sets the global active [`ChatApp`] handle and ensures the default `flm-box` composite command handler is registered.
pub fn set_app(app: Arc<ChatApp>) {
    flm_box::register_default_box_command_handler(Arc::new(
        flm_agent::terminal::flm_box::FlmBoxCompositeHandler::with_defaults(),
    ));
    app.set_local_model_mounter(Some(Arc::new(crate::mount::FfiLocalModelMounter)));
    let mut guard = match GLOBAL_APP.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = Some(app);
}

/// Retrieves a clone of the global active [`ChatApp`] handle.
///
/// # Errors
/// Returns [`ChatError::Internal`] if `init_app` has not been invoked.
pub fn get_app() -> Result<Arc<ChatApp>, ChatError> {
    let guard = match GLOBAL_APP.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.as_ref().cloned().ok_or_else(|| ChatError::Internal {
        details: ERR_APP_NOT_INITIALIZED.to_owned(),
    })
}

/// Returns the global async initialization lock together with the last initialized canonical `store_dir`.
pub fn app_init_lock() -> &'static tokio::sync::Mutex<Option<PathBuf>> {
    static INIT_LOCK: OnceLock<tokio::sync::Mutex<Option<PathBuf>>> = OnceLock::new();
    INIT_LOCK.get_or_init(|| tokio::sync::Mutex::new(None))
}

/// Returns the global active [`ChatApp`] if already initialized for `store_dir`,
/// or initializes it in headless mode with [`flm_chat::background_service_budget::LazyHeadlessServiceBackend`] (`L109.C.1`).
///
/// Reusing `GLOBAL_APP` (`APP_STATE`) prevents `redb::DatabaseError::DatabaseAlreadyOpen`
/// lock collisions when headless wake-ups fire repeatedly in the same process.
///
/// # Errors
/// Returns [`ChatError`] if `store_dir` validation or `ChatApp::open` fails.
pub async fn get_or_init_headless_app(store_dir: &str) -> Result<Arc<ChatApp>, ChatError> {
    let mut init_guard = app_init_lock().lock().await;
    match get_app() {
        Ok(existing) => return Ok(existing),
        Err(not_init_err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                error = %not_init_err,
                "initializing headless ChatApp instance"
            );
        }
    }
    Box::pin(async move {
        let store_path = crate::validate_store_dir(store_dir).map_err(|e| ChatError::Internal {
            details: e.to_string(),
        })?;
        tokio::fs::create_dir_all(&store_path).await?;
        flm_config::set_fallback_home_dir(store_path.clone());

        let workspace_dir = store_path.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
        tokio::fs::create_dir_all(&workspace_dir).await?;
        let mut chat_cfg =
            flm_chat::ChatConfig::new(store_path.clone()).with_workdir(workspace_dir.clone());
        let config_store = Arc::new(flm_config::FsConfigStore::new(
            flm_config::LayerPaths::user_only(store_path.join(flm_config::CONFIG_FILE_NAME)),
        ));
        let loader = flm_config::ConfigLoader::with_store(config_store);
        let config_service =
            Arc::new(
                flm_chat::ConfigService::new(loader).map_err(|e| ChatError::Config {
                    details: e.to_string(),
                })?,
            );
        let loaded_flm_cfg = config_service
            .snapshot()
            .map_err(|e| ChatError::Config {
                details: e.to_string(),
            })?
            .config;
        chat_cfg = chat_cfg
            .with_config_service(config_service)
            .with_agent_config(loaded_flm_cfg)
            .with_workdir(workspace_dir);
        chat_cfg.auto_title = false;

        let backend = Arc::new(
            flm_chat::background_service_budget::LazyHeadlessServiceBackend::new(
                chat_cfg.agent_config.clone(),
            ),
        );
        let app = Arc::new(ChatApp::open(chat_cfg, backend).await?);
        let device_bridge: Arc<dyn flm_agent::HostDeviceBridge> =
            Arc::new(flm_agent::SystemHostDeviceBridge::shared());
        if let Err(err) = app.register_host_device_bridge(device_bridge) {
            tracing::warn!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "failed registering SystemHostDeviceBridge on headless ChatApp"
            );
        }
        match get_app() {
            Ok(existing_app) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    store = %existing_app.store_dir().display(),
                    "global ChatApp became ready concurrently during headless open"
                );
            }
            Err(not_set_err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %not_set_err,
                    "registering newly opened headless ChatApp"
                );
                set_app(Arc::clone(&app));
            }
        }
        *init_guard = Some(store_path);
        drop(init_guard);
        Ok(app)
    })
    .await
}

/// Blocks synchronously on `fut` using a dedicated thread or the background Tokio runtime (`L109.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if building a fallback runtime fails, the worker thread panics, or `fut` returns an error.
pub fn block_on_bg_runtime<F, T>(fut: F) -> Result<T, ChatError>
where
    F: Future<Output = Result<T, ChatError>> + Send + 'static,
    T: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(active_handle) => {
            let rt_id = active_handle.id();
            tracing::trace!(target: crate::names::TARGET_FLM_FFI, ?rt_id, "spawning sync bridge thread outside active Tokio runtime");
            std::thread::spawn(move || {
                if let Some(rt) = get_fallback_bg_runtime() {
                    rt.block_on(fut)
                } else {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| ChatError::Internal {
                            details: format!("failed building current_thread runtime: {e}"),
                        })?;
                    rt.block_on(fut)
                }
            })
            .join()
            .map_err(|panic_payload| ChatError::Internal {
                details: format!("headless sync worker thread panicked: {panic_payload:?}"),
            })?
        }
        Err(no_rt_err) => {
            tracing::trace!(target: crate::names::TARGET_FLM_FFI, error = %no_rt_err, "running block_on_bg_runtime directly on calling thread");
            if let Some(rt) = get_fallback_bg_runtime() {
                rt.block_on(fut)
            } else {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| ChatError::Internal {
                        details: format!("failed building current_thread runtime: {e}"),
                    })?;
                rt.block_on(fut)
            }
        }
    }
}

/// Clears global app state, open terminal sessions, and per-thread FFI buffers (`[S-04]`).
pub fn reset_app() {
    crate::api::terminal::close_and_clear_all_terminal_sessions();
    clear_all_thread_stores();
    set_last_mount_error(None);
    crate::mount::clear_live_inference_phases();
    crate::mount::reset_model_selection_generation();
    {
        let mut chunk_guard = CHUNK_TOKEN_BUF_POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        chunk_guard.clear();
        chunk_guard.shrink_to_fit();
    }
    {
        let mut app_guard = match GLOBAL_APP.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *app_guard = None;
    }
    {
        let mut backend_guard = match CUSTOM_BACKEND.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *backend_guard = None;
    }
    {
        let mut local_guard = match GLOBAL_LOCAL_BACKEND.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *local_guard = None;
    }
    {
        let mut dir_guard = match MOUNTED_MODEL_DIR.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *dir_guard = None;
    }
}

/// Sets the global active [`flm_runtime::LocalBackend`] handle for memory pressure and lifecycle callbacks.
pub fn set_local_backend(backend: Option<Arc<flm_runtime::LocalBackend>>) {
    let mut guard = match GLOBAL_LOCAL_BACKEND.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = backend;
}

/// Retrieves a clone of the global active [`flm_runtime::LocalBackend`] handle if mounted.
#[must_use]
pub fn get_local_backend() -> Option<Arc<flm_runtime::LocalBackend>> {
    let guard = match GLOBAL_LOCAL_BACKEND.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.as_ref().cloned()
}

/// Records the directory path of the currently mounted local model.
pub fn set_mounted_model_dir(dir: Option<PathBuf>) {
    let mut guard = match MOUNTED_MODEL_DIR.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = dir;
}

/// Returns the directory path of the currently mounted local model, if any.
#[must_use]
pub fn get_mounted_model_dir() -> Option<PathBuf> {
    let guard = match MOUNTED_MODEL_DIR.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.clone()
}

/// Injects a custom [`InferenceBackend`] (e.g. `LocalBackend` or `MockBackend`).
pub fn set_custom_backend(backend: Arc<dyn InferenceBackend>) {
    let mut guard = match CUSTOM_BACKEND.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = Some(backend);
}

/// Returns `true` when `CUSTOM_BACKEND` currently holds an `ExecutionPath::Remote` backend.
#[must_use]
pub(crate) fn has_remote_custom_backend() -> bool {
    let guard = match CUSTOM_BACKEND.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .as_ref()
        .is_some_and(|b| b.caps().execution_path == ExecutionPath::Remote)
}

/// Clears `CUSTOM_BACKEND` when it holds a remote backend, preserving any test `MockBackend`.
pub(crate) fn clear_remote_custom_backend() -> bool {
    let mut guard = match CUSTOM_BACKEND.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard
        .as_ref()
        .is_some_and(|b| b.caps().execution_path == ExecutionPath::Remote)
    {
        *guard = None;
        true
    } else {
        false
    }
}

/// Retrieves the configured backend or returns the default backend.
#[must_use]
pub fn get_or_create_backend() -> Arc<dyn InferenceBackend> {
    {
        let guard = match CUSTOM_BACKEND.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(backend) = guard.as_ref() {
            return Arc::clone(backend);
        }
    }
    if let Some(local) = get_local_backend() {
        return local;
    }
    Arc::new(UnconfiguredBackend::default())
}

pub(crate) fn format_panic_payload(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

/// Executes an asynchronous closure within a panic boundary, converting panics to [`ChatError::Internal`].
///
/// # Errors
/// Returns [`ChatError`] if the underlying future fails or panics.
pub async fn run_boundary_async<F, Fut, T>(f: F) -> Result<T, ChatError>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<T, ChatError>> + Send,
{
    match AssertUnwindSafe(f()).catch_unwind().await {
        Ok(res) => res,
        Err(panic_payload) => {
            let msg = format_panic_payload(&*panic_payload);
            tracing::error!(target: crate::names::TARGET_FLM_FFI, "panic caught: {msg}");
            Err(ChatError::Internal {
                details: format!("{ERR_PANIC_CAUGHT}: {msg}"),
            })
        }
    }
}

/// Executes a synchronous closure within a panic boundary, converting panics to [`ChatError::Internal`].
///
/// # Errors
/// Returns [`ChatError`] if the closure fails or panics.
pub fn run_boundary_sync<F, T>(f: F) -> Result<T, ChatError>
where
    F: FnOnce() -> Result<T, ChatError>,
{
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(panic_payload) => {
            let msg = format_panic_payload(&*panic_payload);
            tracing::error!(target: crate::names::TARGET_FLM_FFI, "panic caught: {msg}");
            Err(ChatError::Internal {
                details: format!("{ERR_PANIC_CAUGHT}: {msg}"),
            })
        }
    }
}

fn u32_to_f32_lossless_split(val: u32) -> f32 {
    const HIGH_WORD_SCALE: f32 = 65_536.0;
    let [b0, b1, b2, b3] = val.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = u16::from_le_bytes([b2, b3]);
    f32::from(hi).mul_add(HIGH_WORD_SCALE, f32::from(lo))
}

/// Tracks turn phase transitions (`TokenizingPrompt` -> `RestoringPrefix` -> `PrefillingKvCache`)
/// across FFI event streams so missing intermediate phases are synthesized monotonically.
#[derive(Debug, Default)]
pub(crate) struct TurnPhaseTracker {
    model_id: String,
    token_count: u32,
    pub(crate) reused_tokens: u32,
    saw_tokenizing: bool,
    emitted_restoring: bool,
    saw_prefilling: bool,
}

impl TurnPhaseTracker {
    fn effective_model_id(&self) -> String {
        if self.model_id.is_empty() {
            flm_chat::DEFAULT_MODEL_NAME.to_owned()
        } else {
            self.model_id.clone()
        }
    }

    fn compute_hit_rate(&self, total_tokens: u32) -> f32 {
        const HIT_RATE_ROUND_SCALE: f32 = 100.0;
        let ratio = u32_to_f32_lossless_split(self.reused_tokens)
            / u32_to_f32_lossless_split(total_tokens.max(1));
        let v = ratio.clamp(0.0, 1.0);
        (v * HIT_RATE_ROUND_SCALE).round() / HIT_RATE_ROUND_SCALE
    }

    /// Synthesize the prefix-restore phase before prefill when the turn did not report one, but
    /// only for an actual cache hit: a cold prompt goes straight to prefill instead of showing
    /// "Restoring prefix (0 tokens)".
    fn ensure_restoring_emitted(&mut self, extra: &mut Vec<ChatEvent>) {
        if !self.emitted_restoring && self.reused_tokens > 0 {
            let restore_snap = flm_chat::LivePhaseSnapshot::from_phase(
                self.effective_model_id(),
                flm_chat::LiveInferencePhase::RestoringPrefix {
                    reused: self.reused_tokens,
                },
            );
            crate::mount::record_live_phase_snapshot(restore_snap.clone());
            self.emitted_restoring = true;
            extra.push(ChatEvent::LivePhaseChanged(restore_snap));
        }
    }

    fn ensure_prefilling_emitted(&mut self, extra: &mut Vec<ChatEvent>) {
        self.ensure_restoring_emitted(extra);
        if !self.saw_prefilling {
            let total_tokens = self.token_count.max(1);
            let prefill_snap = flm_chat::LivePhaseSnapshot::from_phase(
                self.effective_model_id(),
                flm_chat::LiveInferencePhase::PrefillingKvCache {
                    processed_tokens: total_tokens,
                    total_tokens,
                    kv_cache_hit_rate: self.compute_hit_rate(total_tokens),
                },
            );
            crate::mount::record_live_phase_snapshot(prefill_snap.clone());
            self.saw_prefilling = true;
            extra.push(ChatEvent::LivePhaseChanged(prefill_snap));
        }
    }

    pub(crate) fn observe(&mut self, event: &ChatEvent) -> Vec<ChatEvent> {
        let mut extra = Vec::new();
        match event {
            ChatEvent::LivePhaseChanged(snap) => {
                if !snap.model_id.is_empty() {
                    self.model_id.clone_from(&snap.model_id);
                }
                match snap.phase {
                    flm_chat::LiveInferencePhase::TokenizingPrompt { token_count } => {
                        self.token_count = token_count;
                        self.saw_tokenizing = true;
                        crate::mount::record_live_phase_snapshot(snap.clone());
                    }
                    flm_chat::LiveInferencePhase::RestoringPrefix { reused } => {
                        self.reused_tokens = reused;
                        self.emitted_restoring = true;
                        crate::mount::record_live_phase_snapshot(snap.clone());
                    }
                    flm_chat::LiveInferencePhase::PrefillingKvCache {
                        processed_tokens,
                        total_tokens,
                        kv_cache_hit_rate,
                    } => {
                        self.ensure_restoring_emitted(&mut extra);
                        self.saw_prefilling = true;
                        let effective_hit_rate = if kv_cache_hit_rate > 0.0 {
                            kv_cache_hit_rate
                        } else {
                            self.compute_hit_rate(total_tokens)
                        };
                        let updated_snap = flm_chat::LivePhaseSnapshot::from_phase(
                            self.effective_model_id(),
                            flm_chat::LiveInferencePhase::PrefillingKvCache {
                                processed_tokens,
                                total_tokens,
                                kv_cache_hit_rate: effective_hit_rate,
                            },
                        );
                        crate::mount::record_live_phase_snapshot(updated_snap);
                    }
                    _ => {
                        if self.saw_tokenizing && !self.saw_prefilling {
                            self.ensure_prefilling_emitted(&mut extra);
                        }
                        crate::mount::record_live_phase_snapshot(snap.clone());
                    }
                }
            }
            ChatEvent::Delta { .. } | ChatEvent::Done { .. }
                if self.saw_tokenizing && !self.saw_prefilling =>
            {
                self.ensure_prefilling_emitted(&mut extra);
            }
            _ => {}
        }
        extra
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_phase_tracker_preserves_reused_tokens_and_hit_rate() {
        let mut tracker = TurnPhaseTracker::default();
        let tok_ev = ChatEvent::LivePhaseChanged(flm_chat::LivePhaseSnapshot::from_phase(
            "qwen".to_owned(),
            flm_chat::LiveInferencePhase::TokenizingPrompt { token_count: 40 },
        ));
        assert_eq!(tracker.observe(&tok_ev).len(), 0);

        let rest_ev = ChatEvent::LivePhaseChanged(flm_chat::LivePhaseSnapshot::from_phase(
            "qwen".to_owned(),
            flm_chat::LiveInferencePhase::RestoringPrefix { reused: 30 },
        ));
        assert_eq!(tracker.observe(&rest_ev).len(), 0);
        assert_eq!(tracker.reused_tokens, 30);

        let dec_ev = ChatEvent::LivePhaseChanged(flm_chat::LivePhaseSnapshot::from_phase(
            "qwen".to_owned(),
            flm_chat::LiveInferencePhase::DecodingTokens {
                generated_tokens: 1,
                tokens_per_sec: 10.0,
            },
        ));
        let extra = tracker.observe(&dec_ev);
        assert_eq!(extra.len(), 1);
        match extra.first() {
            Some(ChatEvent::LivePhaseChanged(snap)) => match snap.phase {
                flm_chat::LiveInferencePhase::PrefillingKvCache {
                    processed_tokens,
                    total_tokens,
                    kv_cache_hit_rate,
                } => {
                    assert_eq!(processed_tokens, 40);
                    assert_eq!(total_tokens, 40);
                    assert!((kv_cache_hit_rate - 0.75).abs() < 1e-6);
                }
                ref other => panic!("expected PrefillingKvCache, got {other:?}"),
            },
            other => panic!("expected LivePhaseChanged, got {other:?}"),
        }
    }

    #[test]
    fn turn_phase_tracker_skips_prefix_restore_for_a_cold_prompt() {
        use flm_chat::{LiveInferencePhase as Phase, LivePhaseSnapshot as Snap};
        let mut tracker = TurnPhaseTracker::default();
        let phase = |p| ChatEvent::LivePhaseChanged(Snap::from_phase("qwen".to_owned(), p));
        let tokenizing = tracker.observe(&phase(Phase::TokenizingPrompt { token_count: 40 }));
        assert_eq!(tokenizing.len(), 0);
        let decoding = Phase::DecodingTokens {
            generated_tokens: 1,
            tokens_per_sec: 10.0,
        };
        let extra = tracker.observe(&phase(decoding));
        let synthesized = extra.iter().map(|ev| match ev {
            ChatEvent::LivePhaseChanged(snap) => snap.phase.clone(),
            other => panic!("expected LivePhaseChanged, got {other:?}"),
        });
        assert!(matches!(
            synthesized.collect::<Vec<_>>()[..],
            [Phase::PrefillingKvCache { .. }]
        ));
    }

    #[test]
    fn test_wire_turn_event_preserves_all_chat_event_fields_l85_d_1() {
        let comp = WireTurnEvent::from_chat_event(&ChatEvent::ContextCompacted {
            summary: flm_agent::MessageId::new("msg-1"),
            summary_preview: "Compacted 6 turns".to_owned(),
            before_tokens: 4096,
            after_tokens: 1536,
            removed_messages: 6,
            evicted_turns: 6,
            preserved_bookmarks_count: 2,
            preserved_user_prompts_count: 4,
        });
        assert_eq!(comp.event_type, "context_compacted");
        assert_eq!(comp.summary.as_deref(), Some("Compacted 6 turns"));
        assert_eq!(comp.before_tokens, Some(4096));
        assert_eq!(comp.after_tokens, Some(1536));
        assert_eq!(comp.evicted_turns, Some(6));
        assert_eq!(comp.preserved_bookmarks_count, Some(2));
        assert_eq!(comp.preserved_user_prompts_count, Some(4));

        let ts = WireTurnEvent::from_chat_event(&ChatEvent::ToolStream {
            call_id: flm_agent::ToolCallId::new("call_1"),
            seq: 1,
            event: flm_agent::ToolStreamEvent::Stderr {
                line: "warn line".to_owned(),
                timestamp_ms: 1_700_000_000_000,
            },
            visibility: flm_agent::Visibility::CollapsedByDefault,
        });
        assert_eq!(ts.event_type, "tool_stream");
        assert_eq!(ts.is_stderr, Some(true));

        let prog = WireTurnEvent::from_chat_event(&ChatEvent::OperationProgress {
            op: flm_chat::OperationKind::Prefill,
            done: 64,
            total: 128,
            stage: flm_chat::OperationStage::Prefilling,
        });
        assert_eq!(prog.event_type, "operation_progress");
        assert_eq!(prog.tool_name.as_deref(), Some("prefill"));
        assert_eq!(prog.since_seq, Some(64));
        assert_eq!(prog.duration_ms, Some(128));
    }
}
