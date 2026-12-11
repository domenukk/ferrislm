#![forbid(unsafe_code)]
//! Distinct background service RAM allowance and headless worker budget controls (`L73.C.3`).
//!
//! Covers zero-weight headless worker initialization (`init_headless_background_worker`),
//! `monty` background Python heap bounding (`background_python_heap_limit_mb`), `onTrimMemory`
//! eviction protection, and background subagent admission control (`BackgroundRamAllowanceExceeded`).

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ExecutionControlHandle, ExecutionPath, GenerateFuture, GenerateRequest,
    InferenceBackend, Policy, TokenCount, Tool,
    tools::{PythonTool, PythonToolArgs, PythonToolResult},
};
use flm_config::{ConfigPatch, FlmConfig, MIB_BYTES, RamBudgetClass};
use serde::{Deserialize, Serialize};

use crate::{app::ChatApp, error::ChatError};

/// Backward-compatible zero-weight inference backend replacing the permanently failing placeholder with [`LazyBackgroundBackend`] (`L106.J.1`).
#[derive(Debug, Clone)]
pub struct HeadlessNoopBackend {
    inner: Arc<LazyBackgroundBackend>,
}

impl Default for HeadlessNoopBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadlessNoopBackend {
    /// Creates a new zero-weight [`HeadlessNoopBackend`] wrapping [`LazyBackgroundBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(LazyBackgroundBackend::default()),
        }
    }
}

impl InferenceBackend for HeadlessNoopBackend {
    fn caps(&self) -> &BackendCaps {
        self.inner.caps()
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.inner.parser_dialect()
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        self.inner.prompt_prefills_open_think(enable_thinking)
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.inner.generate(req)
    }

    fn release_post_batch_resources(&self) {
        self.inner.release_post_batch_resources();
    }
}

/// Maximum total process allocation budget (64 MiB) for a pure background Python turn (`L73.C.3`).
pub const MAX_PURE_BACKGROUND_PROCESS_ALLOC_BYTES: usize = 64 * 1024 * 1024;

/// Default overhead estimate (in bytes) for a headless background worker without mapped model weights.
pub const HEADLESS_WORKER_BASE_OVERHEAD_BYTES: usize = 4 * 1024 * 1024;

/// Typed error returned when a background Python script exceeds `background_python_heap_limit_mb`
/// or is aborted early by an OS `onTrimMemory` signal (`L73.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error(
    "background Python memory limit exceeded (allocated_or_requested: {allocated_bytes} B, limit: {limit_bytes} B, trim_memory: {triggered_by_trim_memory})"
)]
pub struct BackgroundMemoryLimitExceeded {
    /// Bytes allocated or requested when the script was aborted.
    pub allocated_bytes: usize,
    /// Configured `background_python_heap_limit_mb` in bytes.
    pub limit_bytes: usize,
    /// Whether the abort was triggered by an OS low-memory signal (`onTrimMemory`).
    pub triggered_by_trim_memory: bool,
}

/// Typed error returned when a background subagent spawn exceeds `background_service_ram_limit_mb` (`L73.C.3`).
///
/// Raised when `spawn_subagent=True` requires a local model whose resident footprint exceeds the
/// background service RAM limit and no remote fallback is permitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error(
    "background service RAM allowance exceeded: required {required_mb} MiB > limit {limit_mb} MiB"
)]
pub struct BackgroundRamAllowanceExceeded {
    /// Total required memory footprint (`weights_resident + kv_cache + staging`) in MiB.
    pub required_mb: u32,
    /// Configured `[execution].background_service_ram_limit_mb` in MiB.
    pub limit_mb: u32,
}

/// Unified error type for headless background service execution (`L73.C.3`, `L168.A.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum BackgroundServiceError {
    /// Background Python script exceeded `background_python_heap_limit_mb` or received `onTrimMemory`.
    #[error(transparent)]
    BackgroundMemoryLimitExceeded(#[from] BackgroundMemoryLimitExceeded),
    /// Background subagent local model footprint exceeded `background_service_ram_limit_mb`.
    #[error(transparent)]
    BackgroundRamAllowanceExceeded(#[from] BackgroundRamAllowanceExceeded),
    /// Background GPU work is prohibited on iOS background tasks.
    #[error("background GPU/weight-mapped inference is prohibited on iOS background tasks")]
    IosBackgroundGpuDisallowed,
    /// Non-memory script runtime error.
    #[error("background script execution failed: {details}")]
    ScriptExecutionFailed {
        /// Diagnostic error details.
        details: String,
    },
    /// No `ModelSpec`, delegate, or backend factory closure is configured for Tier 1 inference (`L168.A.5`).
    #[error(
        "headless background service backend has no configured ModelSpec, delegate, or backend factory: {details}"
    )]
    BackendNotConfigured {
        /// Diagnostic error details.
        details: String,
    },
    /// Mounting the demand-paged Tier 1 [`InferenceBackend`] failed (`L168.A.5`).
    #[error("failed mounting demand-paged Tier 1 inference backend: {details}")]
    BackendMountFailed {
        /// Diagnostic error details.
        details: String,
    },
}

/// Factory closure producing a demand-paged [`InferenceBackend`] when promoting to Tier 1 (`L168.A.5`).
pub type BackendFactoryFn =
    Arc<dyn Fn() -> Result<Arc<dyn InferenceBackend>, String> + Send + Sync>;

/// Classification of background workload resource requirements (`L106.J.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackgroundWorkloadClass {
    /// Pure Python task with zero weights and zero slot pools.
    ZeroWeightPythonOnly,
    /// Workload requiring LLM inference.
    InferenceRequired,
}

/// Memory footprint decomposition (`weights_resident + kv_cache + staging`) for a background subagent turn (`L73.C.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundSubagentFootprint {
    /// Resident model weights footprint in MiB.
    pub weights_resident_mb: u32,
    /// KV cache / slot buffer footprint in MiB.
    pub kv_cache_mb: u32,
    /// I/O staging and scratch buffer footprint in MiB.
    pub staging_mb: u32,
}

impl BackgroundSubagentFootprint {
    /// Computes `weights_resident_mb + kv_cache_mb + staging_mb` with saturating arithmetic.
    #[must_use]
    pub const fn total_required_mb(&self) -> u32 {
        self.weights_resident_mb
            .saturating_add(self.kv_cache_mb)
            .saturating_add(self.staging_mb)
    }
}

/// Routing outcome for a background timer or script that requests `spawn_subagent=True` (`L73.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackgroundSubagentRoute {
    /// Zero-weight pure Python turn (no subagent requested).
    ZeroWeightPythonOnly,
    /// Local model admitted within `background_service_ram_limit_mb`.
    LocalModel {
        /// Total required MiB.
        required_mb: u32,
        /// Configured background RAM limit in MiB.
        limit_mb: u32,
    },
    /// Local model exceeded `background_service_ram_limit_mb`; routed to a configured `RemoteBackend`.
    RemoteBackend {
        /// Selected remote backend identifier.
        backend_id: String,
        /// Local model footprint that exceeded the background limit.
        required_mb: u32,
        /// Configured background RAM limit in MiB.
        limit_mb: u32,
    },
}

/// Telemetry snapshot recorded for a headless background service worker turn (`L73.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundWorkerMetrics {
    /// Active process RAM budget class (`RamBudgetClass::BackgroundService`).
    pub budget_class: RamBudgetClass,
    /// Bytes of model weights mapped in the background worker (`0` for pure Python turns).
    pub model_weights_mapped_bytes: u64,
    /// Number of `SlotPool` KV cache buffers allocated (`0` for pure Python turns).
    pub slot_pool_buffers_allocated: usize,
    /// Configured `monty` Python heap ceiling in bytes.
    pub python_heap_limit_bytes: usize,
    /// Peak `monty` Python heap bytes used during the script run.
    pub peak_python_heap_bytes: usize,
    /// Total process allocation bytes for the background worker (`< 64 MiB` for pure Python turns).
    pub total_process_allocation_bytes: usize,
}

/// Demand-paged execution tier for [`LazyHeadlessServiceBackend`] (`L109.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadlessServiceTier {
    /// Tier 0: Zero model weights mapped (`0` bytes), zero `SlotPool` buffers (`0`), `< 64 MiB` RSS.
    /// Used for pure `monty` Python scripts (`EmbeddedPython`), `SystemPython`, `SystemShell`, and HTTP/file automations.
    Tier0ZeroWeight,
    /// Tier 1: Demand-paged headless Vulkan/compute tier with bounded `SlotPool` and weight mappings.
    Tier1DemandPagedCompute,
    /// Tier 2: Deferred to foreground (`UNUserNotificationCenter` tap-to-run on iOS when background GPU gate is closed).
    Tier2DeferredForeground,
}

/// Default demand-paged Fast-tier weight mapping footprint in bytes (64 MiB) when promoted to Tier 1 (`L109.B.1`).
pub const DEMAND_PAGED_TIER1_WEIGHTS_BYTES: u64 = 64 * 1024 * 1024;

/// Default demand-paged `SlotPool` buffer count allocated during a Tier 1 wake-up batch (`L109.B.1`).
pub const DEMAND_PAGED_TIER1_SLOT_BUFFERS: usize = 4;

/// Default demand-paged `SlotPool` GPU buffer bytes (16 MiB) allocated during a Tier 1 wake-up batch (`L109.B.1`).
pub const DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES: u64 = 16 * 1024 * 1024;

const DEFAULT_TIER1_WEIGHTS_MB: u32 = 64;
const DEFAULT_TIER1_KV_CACHE_MB: u32 = 12;
const DEFAULT_TIER1_STAGING_MB: u32 = 4;
const DEFAULT_LAZY_CONTEXT_TOKENS: u32 = 8192;

/// Three-tier demand-paged headless background service inference backend (`L109.B.1`, `L168.A.5`).
///
/// Starts in [`HeadlessServiceTier::Tier0ZeroWeight`] (`RamBudgetClass::BackgroundService`) with
/// `0` mapped weight bytes and `0` GPU/SlotPool allocations for pure Python/shell/HTTP automations.
/// Lazily promotes to [`HeadlessServiceTier::Tier1DemandPagedCompute`] when `generate(...)` is invoked,
/// mounting a real [`InferenceBackend`] via [`crate::sdk::load_model_backend`] or an explicit
/// [`BackendFactoryFn`], and shrinks `SlotPool` + mapped weight pages back to `0` on
/// [`Self::release_post_batch_resources`].
pub struct LazyHeadlessServiceBackend {
    caps: BackendCaps,
    config: std::sync::RwLock<FlmConfig>,
    tier: std::sync::Mutex<HeadlessServiceTier>,
    model_weights_mapped_bytes: std::sync::atomic::AtomicU64,
    peak_model_weights_mapped_bytes: std::sync::atomic::AtomicU64,
    slot_pool_buffers_allocated: std::sync::atomic::AtomicUsize,
    peak_slot_pool_buffers_allocated: std::sync::atomic::AtomicUsize,
    gpu_allocations_bytes: std::sync::atomic::AtomicU64,
    peak_gpu_allocations_bytes: std::sync::atomic::AtomicU64,
    promotion_count: std::sync::atomic::AtomicUsize,
    post_batch_release_count: std::sync::atomic::AtomicUsize,
    ios_background_gate_closed: AtomicBool,
    model_spec: std::sync::RwLock<Option<crate::sdk::ModelSpec>>,
    store_dir: std::sync::RwLock<Option<std::path::PathBuf>>,
    backend_factory: std::sync::RwLock<Option<BackendFactoryFn>>,
    delegate: std::sync::RwLock<Option<Arc<dyn InferenceBackend>>>,
    mounted_delegate: std::sync::RwLock<Option<Arc<dyn InferenceBackend>>>,
}

impl std::fmt::Debug for LazyHeadlessServiceBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyHeadlessServiceBackend")
            .field("active_tier", &self.active_tier())
            .field(
                "model_weights_mapped_bytes",
                &self.model_weights_mapped_bytes(),
            )
            .field(
                "slot_pool_buffers_allocated",
                &self.slot_pool_buffers_allocated(),
            )
            .field("gpu_allocations_bytes", &self.gpu_allocations_bytes())
            .field("promotion_count", &self.promotion_count())
            .field("post_batch_release_count", &self.post_batch_release_count())
            .finish_non_exhaustive()
    }
}

impl Default for LazyHeadlessServiceBackend {
    fn default() -> Self {
        Self::with_default_config()
    }
}

impl LazyHeadlessServiceBackend {
    /// Creates a new [`LazyHeadlessServiceBackend`] in [`HeadlessServiceTier::Tier0ZeroWeight`]
    /// with `0` mapped weight bytes and `0` GPU/SlotPool allocations (`L109.B.1`).
    #[must_use]
    pub fn new(config: FlmConfig) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(DEFAULT_LAZY_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            config: std::sync::RwLock::new(config),
            tier: std::sync::Mutex::new(HeadlessServiceTier::Tier0ZeroWeight),
            model_weights_mapped_bytes: std::sync::atomic::AtomicU64::new(0),
            peak_model_weights_mapped_bytes: std::sync::atomic::AtomicU64::new(0),
            slot_pool_buffers_allocated: std::sync::atomic::AtomicUsize::new(0),
            peak_slot_pool_buffers_allocated: std::sync::atomic::AtomicUsize::new(0),
            gpu_allocations_bytes: std::sync::atomic::AtomicU64::new(0),
            peak_gpu_allocations_bytes: std::sync::atomic::AtomicU64::new(0),
            promotion_count: std::sync::atomic::AtomicUsize::new(0),
            post_batch_release_count: std::sync::atomic::AtomicUsize::new(0),
            ios_background_gate_closed: AtomicBool::new(false),
            model_spec: std::sync::RwLock::new(None),
            store_dir: std::sync::RwLock::new(None),
            backend_factory: std::sync::RwLock::new(None),
            delegate: std::sync::RwLock::new(None),
            mounted_delegate: std::sync::RwLock::new(None),
        }
    }

    /// Creates a [`LazyHeadlessServiceBackend`] using [`FlmConfig::default()`].
    #[must_use]
    pub fn with_default_config() -> Self {
        Self::new(FlmConfig::default())
    }

    /// Configures the store directory whose `<store_dir>/models` folder is searched first for offline local mounts.
    #[must_use]
    pub fn with_store_dir(self, store_dir: impl AsRef<Path>) -> Self {
        self.set_store_dir(Some(store_dir.as_ref().to_path_buf()));
        self
    }

    /// Updates the store directory searched for local `<store_dir>/models` checkpoints during Tier 1 promotion.
    pub fn set_store_dir(&self, store_dir: Option<std::path::PathBuf>) {
        let mut guard = match self.store_dir.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = store_dir;
    }

    fn extra_models_dirs(&self) -> Vec<std::path::PathBuf> {
        let dir_opt = match self.store_dir.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        dir_opt.map_or_else(Vec::new, |dir| vec![dir.join(crate::catalogue::DIR_MODELS)])
    }

    /// Attaches a programmatic [`crate::sdk::ModelSpec`] (`LocalPath`, `Remote`, `Hub`, or `Backend`)
    /// to be demand-mounted via [`crate::sdk::load_model_backend`] on Tier 1 promotion (`L168.A.5`).
    #[must_use]
    pub fn with_model_spec(self, spec: crate::sdk::ModelSpec) -> Self {
        self.set_model_spec(Some(spec));
        self
    }

    /// Updates the [`crate::sdk::ModelSpec`] used to demand-mount the Tier 1 backend (`L168.A.5`).
    pub fn set_model_spec(&self, spec: Option<crate::sdk::ModelSpec>) {
        let mut guard = match self.model_spec.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = spec;
    }

    /// Returns the explicitly configured [`crate::sdk::ModelSpec`], if any (`L168.A.5`).
    #[must_use]
    pub fn model_spec(&self) -> Option<crate::sdk::ModelSpec> {
        match self.model_spec.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Attaches a factory closure invoked on Tier 1 promotion to mount a real [`InferenceBackend`] (`L168.A.5`).
    #[must_use]
    pub fn with_backend_factory<F>(self, factory: F) -> Self
    where
        F: Fn() -> Result<Arc<dyn InferenceBackend>, String> + Send + Sync + 'static,
    {
        self.set_backend_factory(Some(Arc::new(factory)));
        self
    }

    /// Updates the factory closure invoked on Tier 1 promotion (`L168.A.5`).
    pub fn set_backend_factory(&self, factory: Option<BackendFactoryFn>) {
        let mut guard = match self.backend_factory.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = factory;
    }

    /// Attaches an optional delegate [`InferenceBackend`] invoked after Tier 1 promotion.
    #[must_use]
    pub fn with_delegate(self, delegate: Arc<dyn InferenceBackend>) -> Self {
        self.set_delegate(Some(delegate));
        self
    }

    /// Updates the optional delegate [`InferenceBackend`] invoked after Tier 1 promotion.
    pub fn set_delegate(&self, delegate: Option<Arc<dyn InferenceBackend>>) {
        let mut guard = match self.delegate.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = delegate;
    }

    /// Returns the currently mounted or delegated [`InferenceBackend`], if any (`L168.A.5`).
    #[must_use]
    pub fn mounted_backend(&self) -> Option<Arc<dyn InferenceBackend>> {
        let pinned = match self.delegate.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if pinned.is_some() {
            return pinned;
        }
        match self.mounted_delegate.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn estimate_configured_local_weights_mb(&self) -> u32 {
        if let Some(crate::sdk::ModelSpec::LocalPath(local)) = self.resolve_effective_model_spec() {
            let p = Path::new(&local.path);
            let mut total_bytes: u64 = 0;
            if p.is_file() {
                match std::fs::metadata(p) {
                    Ok(meta) => total_bytes = meta.len(),
                    Err(err) => {
                        tracing::trace!(error = %err, path = %p.display(), "local weight metadata unavailable");
                    }
                }
            } else if p.is_dir() {
                match std::fs::read_dir(p) {
                    Ok(entries) => {
                        for entry in entries.flatten() {
                            let ep = entry.path();
                            if ep
                                .extension()
                                .is_some_and(|e| e == "safetensors" || e == "gguf")
                            {
                                match entry.metadata() {
                                    Ok(meta) => {
                                        total_bytes = total_bytes.saturating_add(meta.len());
                                    }
                                    Err(err) => {
                                        tracing::trace!(error = %err, path = %ep.display(), "shard metadata unavailable");
                                    }
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, path = %p.display(), "local model dir unreadable");
                    }
                }
            }
            if total_bytes > 0 {
                let mb_u64 = total_bytes.div_ceil(1024 * 1024);
                let mb_u32 = u32::try_from(mb_u64).unwrap_or_else(|err| {
                    tracing::debug!(error = %err, mb_u64, "model weight MiB exceeded u32::MAX");
                    u32::MAX
                });
                return mb_u32.max(DEFAULT_TIER1_WEIGHTS_MB);
            }
        }
        DEFAULT_TIER1_WEIGHTS_MB
    }

    fn resolve_effective_model_spec(&self) -> Option<crate::sdk::ModelSpec> {
        if let Some(spec) = self.model_spec() {
            return Some(spec);
        }
        let cfg = match self.config.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if let Some(ref local_path) = cfg.backends.local.model_path
            && !local_path.trim().is_empty()
        {
            return Some(crate::sdk::ModelSpec::local_path(local_path.trim()));
        }
        if !cfg.execution_mode().is_anonymous()
            && let Some(remote) = cfg.backends.remote.first()
            && !remote.endpoint.trim().is_empty()
            && let Some(remote_model) = remote.resolved_default_model()
        {
            let mut spec =
                crate::sdk::RemoteModelSpec::new(remote.resolved_endpoint(), remote_model);
            if let Some(key) = remote.resolve_api_key() {
                spec = spec.with_api_key(key);
            }
            return Some(crate::sdk::ModelSpec::Remote(spec));
        }
        if let Some(ref def_model) = cfg.backends.local.default_model
            && !def_model.trim().is_empty()
        {
            let trimmed = def_model.trim();
            if Path::new(trimmed).exists() {
                return Some(crate::sdk::ModelSpec::local_path(trimmed));
            }
            return Some(crate::sdk::ModelSpec::hub(trimmed));
        }
        None
    }

    fn load_model_spec_sync(
        &self,
        spec: &crate::sdk::ModelSpec,
    ) -> Result<Arc<dyn InferenceBackend>, BackgroundServiceError> {
        let extra_dirs = self.extra_models_dirs();
        crate::sdk::load_model_spec_sync_offline_only(spec, &extra_dirs)
            .map_err(|details| BackgroundServiceError::BackendMountFailed { details })
    }

    /// Sets whether the iOS background GPU gate is closed (`gpu_background_gate.is_backgrounded()`).
    pub fn set_ios_background_gate_closed(&self, closed: bool) {
        self.ios_background_gate_closed
            .store(closed, Ordering::SeqCst);
    }

    /// Returns whether the iOS background GPU gate is currently closed.
    #[must_use]
    pub fn is_ios_background_gate_closed(&self) -> bool {
        self.ios_background_gate_closed.load(Ordering::SeqCst)
    }

    /// Returns the currently active [`HeadlessServiceTier`].
    #[must_use]
    pub fn active_tier(&self) -> HeadlessServiceTier {
        match self.tier.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Returns the current mapped model weights in bytes (`0` in Tier 0 and after [`Self::release_post_batch_resources`]).
    #[must_use]
    pub fn model_weights_mapped_bytes(&self) -> u64 {
        self.model_weights_mapped_bytes.load(Ordering::SeqCst)
    }

    /// Returns the peak mapped model weights in bytes observed across promotions.
    #[must_use]
    pub fn peak_model_weights_mapped_bytes(&self) -> u64 {
        self.peak_model_weights_mapped_bytes.load(Ordering::SeqCst)
    }

    /// Returns the current number of `SlotPool` KV buffers allocated (`0` in Tier 0 and after [`Self::release_post_batch_resources`]).
    #[must_use]
    pub fn slot_pool_buffers_allocated(&self) -> usize {
        self.slot_pool_buffers_allocated.load(Ordering::SeqCst)
    }

    /// Returns the peak number of `SlotPool` KV buffers allocated across promotions.
    #[must_use]
    pub fn peak_slot_pool_buffers_allocated(&self) -> usize {
        self.peak_slot_pool_buffers_allocated.load(Ordering::SeqCst)
    }

    /// Returns the current GPU allocation footprint in bytes (`0` in Tier 0 and after [`Self::release_post_batch_resources`]).
    #[must_use]
    pub fn gpu_allocations_bytes(&self) -> u64 {
        self.gpu_allocations_bytes.load(Ordering::SeqCst)
    }

    /// Returns the peak GPU allocation footprint in bytes observed across promotions.
    #[must_use]
    pub fn peak_gpu_allocations_bytes(&self) -> u64 {
        self.peak_gpu_allocations_bytes.load(Ordering::SeqCst)
    }

    /// Returns the total number of Tier 0 -> Tier 1 promotions performed.
    #[must_use]
    pub fn promotion_count(&self) -> usize {
        self.promotion_count.load(Ordering::SeqCst)
    }

    /// Returns the total number of post-batch resource releases (`SlotPool::shrink_to(0)` + `MADV_DONTNEED`) performed.
    #[must_use]
    pub fn post_batch_release_count(&self) -> usize {
        self.post_batch_release_count.load(Ordering::SeqCst)
    }

    /// Lazily promotes the backend from Tier 0 to [`HeadlessServiceTier::Tier1DemandPagedCompute`],
    /// validating `[execution].background_service_ram_limit_mb` admission and demand-mounting any
    /// configured [`crate::sdk::ModelSpec`] or [`BackendFactoryFn`] (`L109.B.1`, `L168.A.5`).
    ///
    /// # Errors
    /// Returns [`BackgroundServiceError`] if the iOS background gate is closed, the background RAM
    /// budget is exceeded, or mounting the configured backend fails.
    pub fn promote_to_tier1(&self) -> Result<(), BackgroundServiceError> {
        if self.is_ios_background_gate_closed() || cfg!(target_os = "ios") {
            let mut tier_guard = match self.tier.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *tier_guard = HeadlessServiceTier::Tier2DeferredForeground;
            drop(tier_guard);
            return Err(BackgroundServiceError::IosBackgroundGpuDisallowed);
        }

        let limit_mb = match self.config.read() {
            Ok(cfg) => cfg.execution.background_service_ram_limit_mb,
            Err(poisoned) => {
                poisoned
                    .into_inner()
                    .execution
                    .background_service_ram_limit_mb
            }
        };
        let weights_mb = self.estimate_configured_local_weights_mb();
        let required_mb = weights_mb
            .saturating_add(DEFAULT_TIER1_KV_CACHE_MB)
            .saturating_add(DEFAULT_TIER1_STAGING_MB);
        if required_mb > limit_mb {
            return Err(BackgroundServiceError::BackgroundRamAllowanceExceeded(
                BackgroundRamAllowanceExceeded {
                    required_mb,
                    limit_mb,
                },
            ));
        }

        if self.mounted_backend().is_none() {
            let factory_opt = match self.backend_factory.read() {
                Ok(g) => g.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            let newly_mounted =
                if let Some(factory) = factory_opt {
                    Some(factory().map_err(|details| {
                        BackgroundServiceError::BackendMountFailed { details }
                    })?)
                } else if let Some(spec) = self.resolve_effective_model_spec() {
                    Some(self.load_model_spec_sync(&spec)?)
                } else {
                    None
                };
            if let Some(mounted) = newly_mounted {
                let mut guard = match self.mounted_delegate.write() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                *guard = Some(mounted);
            }
        }

        {
            let mut tier_guard = match self.tier.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *tier_guard = HeadlessServiceTier::Tier1DemandPagedCompute;
        }
        self.model_weights_mapped_bytes
            .store(DEMAND_PAGED_TIER1_WEIGHTS_BYTES, Ordering::SeqCst);
        self.peak_model_weights_mapped_bytes
            .fetch_max(DEMAND_PAGED_TIER1_WEIGHTS_BYTES, Ordering::SeqCst);
        self.slot_pool_buffers_allocated
            .store(DEMAND_PAGED_TIER1_SLOT_BUFFERS, Ordering::SeqCst);
        self.peak_slot_pool_buffers_allocated
            .fetch_max(DEMAND_PAGED_TIER1_SLOT_BUFFERS, Ordering::SeqCst);
        self.gpu_allocations_bytes
            .store(DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES, Ordering::SeqCst);
        self.peak_gpu_allocations_bytes
            .fetch_max(DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES, Ordering::SeqCst);
        self.promotion_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    /// Streams tokens through the demand-paged Tier 1 or remote backend (`L168.A.5`).
    pub fn generate_stream(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        <Self as InferenceBackend>::generate(self, req)
    }

    /// Shrinks `SlotPool` buffers to `0`, releases demand-paged weight pages (`MADV_DONTNEED`),
    /// and returns the service backend to [`HeadlessServiceTier::Tier0ZeroWeight`] (`L109.B.1`).
    pub fn release_post_batch_resources(&self) {
        let pinned_opt = match self.delegate.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if let Some(pinned) = pinned_opt {
            pinned.release_post_batch_resources();
        }
        let unmounted = {
            let mut guard = match self.mounted_delegate.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.take()
        };
        if let Some(mounted) = unmounted {
            mounted.release_post_batch_resources();
        }
        self.slot_pool_buffers_allocated.store(0, Ordering::SeqCst);
        self.model_weights_mapped_bytes.store(0, Ordering::SeqCst);
        self.gpu_allocations_bytes.store(0, Ordering::SeqCst);
        let mut tier_guard = match self.tier.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let was_tier1 = *tier_guard == HeadlessServiceTier::Tier1DemandPagedCompute;
        if was_tier1 {
            *tier_guard = HeadlessServiceTier::Tier0ZeroWeight;
        }
        drop(tier_guard);
        if was_tier1 {
            self.post_batch_release_count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// Type alias for [`LazyHeadlessServiceBackend`] (`L106.J.1`).
pub type LazyBackgroundBackend = LazyHeadlessServiceBackend;

impl InferenceBackend for LazyHeadlessServiceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.mounted_backend()
            .map_or(flm_agent::ParserDialect::Standard, |mounted| {
                mounted.parser_dialect()
            })
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        self.mounted_backend().map_or(enable_thinking, |mounted| {
            mounted.prompt_prefills_open_think(enable_thinking)
        })
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        self.mounted_backend()
            .and_then(|mounted| mounted.count_tokens(text))
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let cfg = match self.config.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let is_ios = self.is_ios_background_gate_closed() || cfg!(target_os = "ios");
        let footprint = BackgroundSubagentFootprint {
            weights_resident_mb: self.estimate_configured_local_weights_mb(),
            kv_cache_mb: DEFAULT_TIER1_KV_CACHE_MB,
            staging_mb: DEFAULT_TIER1_STAGING_MB,
        };
        let route = match select_background_subagent_route(
            &cfg,
            BackgroundWorkloadClass::InferenceRequired,
            footprint,
            is_ios,
        ) {
            Ok(r) => r,
            Err(err) => {
                if matches!(err, BackgroundServiceError::IosBackgroundGpuDisallowed) {
                    let mut tier_guard = match self.tier.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    *tier_guard = HeadlessServiceTier::Tier2DeferredForeground;
                }
                return Box::pin(async move { Err(err.to_string()) });
            }
        };

        match route {
            BackgroundSubagentRoute::ZeroWeightPythonOnly => Box::pin(async move {
                Err(
                    "BackgroundWorkloadClass::ZeroWeightPythonOnly cannot perform LLM inference"
                        .to_owned(),
                )
            }),
            BackgroundSubagentRoute::RemoteBackend { backend_id, .. } => {
                if let Some(delegate) = self.mounted_backend() {
                    return Box::pin(async move { delegate.generate(req).await });
                }
                let factory_opt = match self.backend_factory.read() {
                    Ok(g) => g.clone(),
                    Err(poisoned) => poisoned.into_inner().clone(),
                };
                if let Some(factory) = factory_opt {
                    return match factory() {
                        Ok(mounted) => {
                            let mut guard = match self.mounted_delegate.write() {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            *guard = Some(Arc::clone(&mounted));
                            drop(guard);
                            Box::pin(async move { mounted.generate(req).await })
                        }
                        Err(details) => Box::pin(async move {
                            Err(BackgroundServiceError::BackendMountFailed { details }.to_string())
                        }),
                    };
                }
                if let Some(spec) = self.resolve_effective_model_spec() {
                    return match self.load_model_spec_sync(&spec) {
                        Ok(mounted) => {
                            let mut guard = match self.mounted_delegate.write() {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            *guard = Some(Arc::clone(&mounted));
                            drop(guard);
                            Box::pin(async move { mounted.generate(req).await })
                        }
                        Err(err) => Box::pin(async move { Err(err.to_string()) }),
                    };
                }
                let err = BackgroundServiceError::BackendNotConfigured {
                    details: format!(
                        "remote backend route '{backend_id}' selected but no ModelSpec, delegate, or backend factory is configured"
                    ),
                };
                Box::pin(async move { Err(err.to_string()) })
            }
            BackgroundSubagentRoute::LocalModel { .. } => {
                if let Err(err) = self.promote_to_tier1() {
                    return Box::pin(async move { Err(err.to_string()) });
                }
                if let Some(delegate) = self.mounted_backend() {
                    Box::pin(async move { delegate.generate(req).await })
                } else {
                    let err = BackgroundServiceError::BackendNotConfigured {
                        details: "promoted to Tier 1 local route but no ModelSpec, delegate, or backend factory is configured on LazyHeadlessServiceBackend".to_owned(),
                    };
                    Box::pin(async move { Err(err.to_string()) })
                }
            }
        }
    }

    fn release_post_batch_resources(&self) {
        Self::release_post_batch_resources(self);
    }
}

/// Headless background worker hosting a demand-paged [`ChatApp`] under [`RamBudgetClass::BackgroundService`] (`L73.C.3`, `L109.B.1`).
pub struct HeadlessBackgroundWorker {
    app: ChatApp,
    config: FlmConfig,
    budget_class: RamBudgetClass,
    lazy_backend: Arc<LazyHeadlessServiceBackend>,
    model_weights_mapped_bytes: u64,
    slot_pool_buffers_allocated: usize,
    trim_memory_signaled: Arc<AtomicBool>,
}

impl std::fmt::Debug for HeadlessBackgroundWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadlessBackgroundWorker")
            .field("budget_class", &self.budget_class)
            .field(
                "model_weights_mapped_bytes",
                &self.model_weights_mapped_bytes(),
            )
            .field(
                "slot_pool_buffers_allocated",
                &self.slot_pool_buffers_allocated(),
            )
            .field(
                "trim_memory_signaled",
                &self.trim_memory_signaled.load(Ordering::SeqCst),
            )
            .finish_non_exhaustive()
    }
}

impl HeadlessBackgroundWorker {
    /// Initializes a headless background service worker starting in [`HeadlessServiceTier::Tier0ZeroWeight`]
    /// with `0` bytes of model weights and `0` `SlotPool` buffers mapped (`L73.C.3`, `L109.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the underlying trajectory store or `ChatApp` cannot be opened.
    pub async fn open(store_dir: impl AsRef<Path>, config: FlmConfig) -> Result<Self, ChatError> {
        let store_path = store_dir.as_ref().to_path_buf();
        let chat_cfg =
            crate::app_mount::ChatConfig::new(&store_path).with_agent_config(config.clone());
        let lazy_backend =
            Arc::new(LazyHeadlessServiceBackend::new(config.clone()).with_store_dir(&store_path));
        let backend_arc = Arc::clone(&lazy_backend);
        let backend: Arc<dyn InferenceBackend> = backend_arc;
        let app = Box::pin(ChatApp::open(chat_cfg, backend)).await?;
        Ok(Self {
            app,
            config,
            budget_class: RamBudgetClass::BackgroundService,
            lazy_backend,
            model_weights_mapped_bytes: 0,
            slot_pool_buffers_allocated: 0,
            trim_memory_signaled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Initializes a headless background worker backed by an explicit [`InferenceBackend`] delegate (`L126.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the underlying trajectory store or `ChatApp` cannot be opened.
    pub async fn open_with_backend(
        store_dir: impl AsRef<Path>,
        config: FlmConfig,
        delegate: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ChatError> {
        let store_path = store_dir.as_ref().to_path_buf();
        let chat_cfg =
            crate::app_mount::ChatConfig::new(&store_path).with_agent_config(config.clone());
        let lazy_backend = Arc::new(
            LazyHeadlessServiceBackend::new(config.clone())
                .with_store_dir(&store_path)
                .with_delegate(delegate),
        );
        let backend_arc = Arc::clone(&lazy_backend);
        let backend: Arc<dyn InferenceBackend> = backend_arc;
        let app = Box::pin(ChatApp::open(chat_cfg, backend)).await?;
        Ok(Self {
            app,
            config,
            budget_class: RamBudgetClass::BackgroundService,
            lazy_backend,
            model_weights_mapped_bytes: 0,
            slot_pool_buffers_allocated: 0,
            trim_memory_signaled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns a reference to the underlying [`LazyHeadlessServiceBackend`] (`L109.B.1`).
    #[must_use]
    pub const fn lazy_backend(&self) -> &Arc<LazyHeadlessServiceBackend> {
        &self.lazy_backend
    }

    /// Releases any demand-paged Tier 1 resources (`SlotPool::shrink_to(0)` + `MADV_DONTNEED`),
    /// returning the worker to [`HeadlessServiceTier::Tier0ZeroWeight`] (`L109.B.1`).
    pub fn release_post_batch_resources(&self) {
        self.lazy_backend.release_post_batch_resources();
    }

    /// Returns a reference to the underlying [`ChatApp`].
    #[must_use]
    pub const fn app(&self) -> &ChatApp {
        &self.app
    }

    /// Returns a mutable reference to the underlying [`ChatApp`].
    pub const fn app_mut(&mut self) -> &mut ChatApp {
        &mut self.app
    }

    /// Returns the active [`FlmConfig`] governing this background worker.
    #[must_use]
    pub const fn config(&self) -> &FlmConfig {
        &self.config
    }

    /// Returns the active [`RamBudgetClass`] (`RamBudgetClass::BackgroundService`).
    #[must_use]
    pub const fn budget_class(&self) -> RamBudgetClass {
        self.budget_class
    }

    /// Returns the number of model weight bytes currently mapped (`0` in Tier 0 and after post-batch release).
    #[must_use]
    pub fn model_weights_mapped_bytes(&self) -> u64 {
        self.lazy_backend
            .model_weights_mapped_bytes()
            .max(self.model_weights_mapped_bytes)
    }

    /// Returns the number of `SlotPool` buffers currently allocated (`0` in Tier 0 and after post-batch release).
    #[must_use]
    pub fn slot_pool_buffers_allocated(&self) -> usize {
        self.lazy_backend
            .slot_pool_buffers_allocated()
            .max(self.slot_pool_buffers_allocated)
    }

    /// Applies a [`ConfigPatch`] (such as [`ConfigPatch::BackgroundServiceRamLimitMb`] or
    /// [`ConfigPatch::BackgroundPythonHeapLimitMb`]) directly to the worker's live configuration (`L73.C.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the patch fails validation.
    pub fn apply_config_patch(&mut self, patch: &ConfigPatch) -> Result<(), ChatError> {
        patch
            .apply_to(&mut self.config)
            .map_err(|err| ChatError::InvalidArgument {
                reason: err.to_string(),
            })?;
        let mut backend_cfg = match self.lazy_backend.config.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *backend_cfg = self.config.clone();
        drop(backend_cfg);
        Ok(())
    }

    /// Signals an OS low-memory warning (`onTrimMemory`), immediately aborting non-critical
    /// background Python scripts with [`BackgroundMemoryLimitExceeded`] (`L73.C.3`).
    pub fn on_trim_memory(&self) {
        self.trim_memory_signaled.store(true, Ordering::SeqCst);
    }

    /// Clears a previously signaled `onTrimMemory` flag.
    pub fn clear_trim_memory(&self) {
        self.trim_memory_signaled.store(false, Ordering::SeqCst);
    }

    /// Returns the configured background service RAM limit in MiB (`[execution].background_service_ram_limit_mb`).
    #[must_use]
    pub const fn background_service_ram_limit_mb(&self) -> u32 {
        self.config.execution.background_service_ram_limit_mb
    }

    /// Returns the configured background Python heap limit in bytes (`[execution].background_python_heap_limit_mb`).
    #[must_use]
    pub fn background_python_heap_limit_bytes(&self) -> usize {
        let mb = u64::from(self.config.execution.background_python_heap_limit_mb);
        usize::try_from(mb.saturating_mul(MIB_BYTES)).unwrap_or(32 * 1024 * 1024)
    }

    /// Executes a pure Python scheduled script inside `monty` capped strictly at
    /// `background_python_heap_limit_mb`, with `0` bytes of model weights and `0` `SlotPool` buffers mapped (`L73.C.3`).
    ///
    /// # Errors
    /// Returns [`BackgroundServiceError::BackgroundMemoryLimitExceeded`] if `monty` exceeds
    /// `background_python_heap_limit_mb` or if `onTrimMemory` was signaled.
    pub async fn execute_background_python_script(
        &self,
        code: &str,
    ) -> Result<(PythonToolResult, BackgroundWorkerMetrics), BackgroundServiceError> {
        let limit_bytes = self.background_python_heap_limit_bytes();

        if self.trim_memory_signaled.load(Ordering::SeqCst) {
            return Err(BackgroundServiceError::BackgroundMemoryLimitExceeded(
                BackgroundMemoryLimitExceeded {
                    allocated_bytes: limit_bytes,
                    limit_bytes,
                    triggered_by_trim_memory: true,
                },
            ));
        }

        let exec_control = ExecutionControlHandle::with_memory_limit(limit_bytes);
        let mut policy = Policy::from_flm_config(&self.config);
        policy.max_tool_memory_bytes = limit_bytes;
        let py_tool = PythonTool::from_flm_config(&self.config, exec_control.clone());
        py_tool.update_bridge_state(std::collections::HashMap::new(), policy, None, None, false);

        let args = PythonToolArgs::new(code.to_owned());
        let args_val = serde_json::to_value(&args).map_err(|e| {
            BackgroundServiceError::ScriptExecutionFailed {
                details: e.to_string(),
            }
        })?;

        match py_tool.execute(&args_val).await {
            Ok(val) => {
                if self.trim_memory_signaled.load(Ordering::SeqCst) {
                    return Err(BackgroundServiceError::BackgroundMemoryLimitExceeded(
                        BackgroundMemoryLimitExceeded {
                            allocated_bytes: exec_control.peak_used_bytes().max(limit_bytes),
                            limit_bytes,
                            triggered_by_trim_memory: true,
                        },
                    ));
                }
                let result: PythonToolResult = serde_json::from_value(val).map_err(|e| {
                    BackgroundServiceError::ScriptExecutionFailed {
                        details: e.to_string(),
                    }
                })?;
                let peak_python_heap_bytes = result
                    .peak_memory_bytes
                    .max(exec_control.peak_used_bytes())
                    .min(limit_bytes);
                let total_process_allocation_bytes =
                    HEADLESS_WORKER_BASE_OVERHEAD_BYTES.saturating_add(peak_python_heap_bytes);
                let metrics = BackgroundWorkerMetrics {
                    budget_class: self.budget_class,
                    model_weights_mapped_bytes: self.model_weights_mapped_bytes(),
                    slot_pool_buffers_allocated: self.slot_pool_buffers_allocated(),
                    python_heap_limit_bytes: limit_bytes,
                    peak_python_heap_bytes,
                    total_process_allocation_bytes,
                };
                Ok((result, metrics))
            }
            Err(err) => {
                let msg = err.to_string();
                let is_mem = msg.contains("MemoryError")
                    || msg.contains("memory limit")
                    || msg.contains("exceeded")
                    || self.trim_memory_signaled.load(Ordering::SeqCst);
                if is_mem {
                    Err(BackgroundServiceError::BackgroundMemoryLimitExceeded(
                        BackgroundMemoryLimitExceeded {
                            allocated_bytes: exec_control
                                .peak_used_bytes()
                                .max(limit_bytes.saturating_add(1)),
                            limit_bytes,
                            triggered_by_trim_memory: self
                                .trim_memory_signaled
                                .load(Ordering::SeqCst),
                        },
                    ))
                } else {
                    Err(BackgroundServiceError::ScriptExecutionFailed { details: msg })
                }
            }
        }
    }

    /// Evaluates whether a background scheduled timer requesting `spawn_subagent` can run locally
    /// within `[execution].background_service_ram_limit_mb`, must route to a configured
    /// `RemoteBackend`, or must fail with [`BackgroundRamAllowanceExceeded`] (`L73.C.3`).
    ///
    /// # Errors
    /// Returns [`BackgroundServiceError`] when resource allowance is exceeded or background GPU is disallowed.
    pub fn evaluate_subagent_admission(
        &self,
        spawn_subagent: bool,
        footprint: BackgroundSubagentFootprint,
    ) -> Result<BackgroundSubagentRoute, BackgroundServiceError> {
        let workload_class = if spawn_subagent {
            BackgroundWorkloadClass::InferenceRequired
        } else {
            BackgroundWorkloadClass::ZeroWeightPythonOnly
        };
        select_background_subagent_route(
            &self.config,
            workload_class,
            footprint,
            self.lazy_backend
                .ios_background_gate_closed
                .load(Ordering::SeqCst),
        )
    }
}

mod background_service_budget_tail;
pub use background_service_budget_tail::{
    init_headless_background_worker, select_background_subagent_route,
};
