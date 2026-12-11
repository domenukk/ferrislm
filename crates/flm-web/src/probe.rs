//! Capability probe and typed status reporting for in-browser execution.

use crate::{
    manifest::{ModelManifest, VerifiedManifestExt},
    opfs_handle::query_opfs_file_size,
    quota::{PersistenceStatus, StorageQuotaManager},
};

/// Strongly typed status returned by the WebGPU and browser capability probe.
///
/// Serialised internally tagged (`{"status": "...", ..fields}`) so that every variant,
/// including the unit ones, can be flattened into the internally tagged
/// `WorkerResponse::ProbeResult` envelope and cross the worker boundary as JSON.
/// The `status` tag of every variant equals [`Self::as_str`]; the Dart side
/// (`scripts/gen_worker_protocol.py`) is pinned to the same names.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WebGpuCapabilityStatus {
    /// Full WebGPU compute acceleration and OPFS persistence are supported.
    Supported,
    /// WebGPU API is unavailable or disabled in browser.
    #[serde(rename = "missing_webgpu")]
    MissingWebGpu,
    /// Requested hardware limits were refused by adapter.
    InsufficientLimits {
        /// Explanation of limit deficit.
        reason: String,
    },
    /// Storage quota headroom is insufficient for resident checkpoint.
    QuotaRefused {
        /// Required model size in bytes.
        required_bytes: u64,
        /// Available storage in bytes.
        available_bytes: u64,
    },
    /// Persistent storage request was refused by browser or user.
    PersistenceRefused,
    /// Model weights checkpoint is not present in OPFS.
    ModelMissing {
        /// Target model identifier.
        model_name: String,
    },
}

impl WebGpuCapabilityStatus {
    /// Returns `true` if all hardware and storage preconditions are met for local execution.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported)
    }

    /// Return the static machine-readable key string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::MissingWebGpu => "missing_webgpu",
            Self::InsufficientLimits { .. } => "insufficient_limits",
            Self::QuotaRefused { .. } => "quota_refused",
            Self::PersistenceRefused => "persistence_refused",
            Self::ModelMissing { .. } => "model_missing",
        }
    }

    /// Fallback backend identifier selected when this probe fails.
    #[must_use]
    pub const fn fallback_backend(&self) -> &'static str {
        "remote"
    }
}

/// Strongly typed pre-download browser capability and hardware limit verdict (`L67.6.5`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserModelVerdict {
    /// Adapter and storage quota can host the model.
    Runnable,
    /// Model storage footprint exceeds available OPFS quota headroom.
    NeedsMoreStorage {
        /// Required storage in bytes.
        required: u64,
        /// Available storage quota in bytes.
        available: u64,
    },
    /// Model's largest storage buffer binding exceeds adapter `maxStorageBufferBindingSize`.
    ExceedsBindingLimit {
        /// Required binding size in bytes.
        required: u64,
        /// Adapter granted limit in bytes.
        limit: u64,
    },
    /// Model's largest buffer allocation exceeds adapter `maxBufferSize`.
    ExceedsBufferLimit {
        /// Required buffer size in bytes.
        required: u64,
        /// Adapter granted limit in bytes.
        limit: u64,
    },
    /// No WebGPU adapter (`navigator.gpu`) was detected.
    NoWebGpuAdapter,
    /// Browser environment is unsupported or lacks mandatory capabilities.
    UnsupportedBrowser {
        /// Diagnostic description of unsupported feature or limit.
        reason: String,
    },
}

impl BrowserModelVerdict {
    /// Returns `true` if the model can be hosted and executed locally on this browser.
    #[must_use]
    pub const fn is_runnable(&self) -> bool {
        matches!(self, Self::Runnable)
    }

    /// Formats a human-readable diagnostic reason explaining why the device/browser cannot host the model.
    #[must_use]
    pub fn reason(&self) -> String {
        match self {
            Self::Runnable => "WebGPU adapter and OPFS storage limits satisfied.".to_owned(),
            Self::NeedsMoreStorage {
                required,
                available,
            } => format!(
                "Model requires {required} bytes of OPFS storage, but only {available} bytes are available."
            ),
            Self::ExceedsBindingLimit { required, limit } => format!(
                "Model largest storage buffer binding requires {required} bytes, exceeding adapter maxStorageBufferBindingSize of {limit} bytes."
            ),
            Self::ExceedsBufferLimit { required, limit } => format!(
                "Model buffer allocation requires {required} bytes, exceeding adapter maxBufferSize of {limit} bytes."
            ),
            Self::NoWebGpuAdapter => {
                "No WebGPU adapter (navigator.gpu) was detected in this browser.".to_owned()
            }
            Self::UnsupportedBrowser { reason } => reason.clone(),
        }
    }
}

/// Required storage buffer binding size for 35B models (512 MiB).
pub const REQUIRED_BINDING_BYTES_35B: u64 = 536_870_912;
/// Required storage buffer binding size for 9B models (256 MiB).
pub const REQUIRED_BINDING_BYTES_9B: u64 = 268_435_456;
/// Default required storage buffer binding size for 8B models (128 MiB).
pub const REQUIRED_BINDING_BYTES_DEFAULT: u64 = 134_217_728;

/// Required max buffer size for 35B models (1 GiB).
pub const REQUIRED_BUFFER_BYTES_35B: u64 = 1_073_741_824;
/// Required max buffer size for 9B models (512 MiB).
pub const REQUIRED_BUFFER_BYTES_9B: u64 = 536_870_912;
/// Default required max buffer size for 8B models (256 MiB).
pub const REQUIRED_BUFFER_BYTES_DEFAULT: u64 = 268_435_456;

/// Default storage footprint for 35B models (~19.74 GB).
pub const REQUIRED_STORAGE_BYTES_35B: u64 = 19_740_000_000;
/// Default storage footprint for 9B models (~6.42 GB).
pub const REQUIRED_STORAGE_BYTES_9B: u64 = 6_421_000_000;
/// Default storage footprint for 8B models (~4.97 GB).
pub const REQUIRED_STORAGE_BYTES_DEFAULT: u64 = 4_972_000_000;

/// Inferred storage buffer binding requirement in bytes for a given model identifier.
#[must_use]
pub fn default_required_binding_bytes(model_name: &str) -> u64 {
    let lower = model_name.to_ascii_lowercase();
    if lower.contains("35b") {
        REQUIRED_BINDING_BYTES_35B
    } else if lower.contains("9b") {
        REQUIRED_BINDING_BYTES_9B
    } else {
        REQUIRED_BINDING_BYTES_DEFAULT
    }
}

/// Inferred buffer size requirement in bytes for a given model identifier.
#[must_use]
pub fn default_required_buffer_bytes(model_name: &str) -> u64 {
    let lower = model_name.to_ascii_lowercase();
    if lower.contains("35b") {
        REQUIRED_BUFFER_BYTES_35B
    } else if lower.contains("9b") {
        REQUIRED_BUFFER_BYTES_9B
    } else {
        REQUIRED_BUFFER_BYTES_DEFAULT
    }
}

/// Inferred storage footprint requirement in bytes for a given model identifier.
#[must_use]
pub fn default_required_storage_bytes(model_name: &str) -> u64 {
    let lower = model_name.to_ascii_lowercase();
    if lower.contains("35b") {
        REQUIRED_STORAGE_BYTES_35B
    } else if lower.contains("9b") {
        REQUIRED_STORAGE_BYTES_9B
    } else {
        REQUIRED_STORAGE_BYTES_DEFAULT
    }
}

/// Options configured for running the capability probe.
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    /// Optional model identifier to check for presence in OPFS.
    pub model_name: Option<String>,
    /// Optional model manifest to check for resident artefacts and required storage.
    pub manifest: Option<ModelManifest>,
    /// Required storage in bytes if manifest is not provided.
    pub required_bytes: u64,
    /// Required maximum storage buffer bindings per shader stage (default 8).
    pub required_storage_buffers: u32,
    /// Required compute workgroup invocation ceiling (default 256).
    pub required_workgroup_invocations: u32,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            model_name: None,
            manifest: None,
            required_bytes: 0,
            required_storage_buffers: 8,
            required_workgroup_invocations: 256,
        }
    }
}

impl ProbeOptions {
    /// Construct probe options configured for checking a specific model name.
    #[must_use]
    pub fn for_model(model_name: impl Into<String>) -> Self {
        Self {
            model_name: Some(model_name.into()),
            manifest: None,
            required_bytes: 0,
            required_storage_buffers: 8,
            required_workgroup_invocations: 256,
        }
    }

    /// Construct probe options configured for a specific model manifest.
    #[must_use]
    pub const fn from_manifest(manifest: ModelManifest) -> Self {
        let required_bytes = manifest.total_bytes;
        Self {
            model_name: None,
            manifest: Some(manifest),
            required_bytes,
            required_storage_buffers: 8,
            required_workgroup_invocations: 256,
        }
    }

    /// Construct probe options with custom required byte size.
    #[must_use]
    pub const fn with_required_bytes(required_bytes: u64) -> Self {
        Self {
            model_name: None,
            manifest: None,
            required_bytes,
            required_storage_buffers: 8,
            required_workgroup_invocations: 256,
        }
    }
}

/// Probes browser and device capabilities to determine local WebGPU readiness.
#[derive(Debug, Clone, Default)]
pub struct CapabilityProbe {
    quota_manager: StorageQuotaManager,
    mock_missing_gpu: bool,
    mock_limits: Option<wgpu::Limits>,
}

fn clamp_allocatable_max_buffer_size(raw: u64) -> u64 {
    let wgpu_cap = gpu_compute::wgpu::limits::DEFAULT_MAX_BUFFER_SIZE;
    let clamped = raw.min(wgpu_cap);
    #[cfg(target_arch = "wasm32")]
    {
        clamped.min(usize::MAX as u64)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        clamped
    }
}

impl CapabilityProbe {
    /// Create a new capability probe.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct probe with a custom quota manager.
    #[must_use]
    pub const fn with_quota_manager(quota_manager: StorageQuotaManager) -> Self {
        Self {
            quota_manager,
            mock_missing_gpu: false,
            mock_limits: None,
        }
    }

    /// Mock missing WebGPU API for testing.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub const fn with_mock_missing_gpu(mut self) -> Self {
        self.mock_missing_gpu = true;
        self
    }

    /// Mock adapter limits for testing limit floor enforcement.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    #[must_use]
    pub const fn with_mock_limits(mut self, limits: wgpu::Limits) -> Self {
        self.mock_limits = Some(limits);
        self
    }

    /// Run the full capability probe: WebGPU adapter, limits, persistence, model presence, and quota.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn run_probe(&self, options: &ProbeOptions) -> WebGpuCapabilityStatus {
        // 1. WebGPU hardware adapter limits
        let gpu_status = self.check_webgpu_limits(options).await;
        if !gpu_status.is_supported() {
            return gpu_status;
        }

        // 2. Persistence check
        let persistence = match self.quota_manager.request_persistence().await {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "Storage persistence request failed");
                return WebGpuCapabilityStatus::PersistenceRefused;
            }
        };
        if persistence == PersistenceStatus::Refused {
            return WebGpuCapabilityStatus::PersistenceRefused;
        }

        // 3. Model presence in OPFS and storage quota check
        self.check_model_presence_and_quota(options).await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn load_verified_manifest_or_default() -> crate::manifest::VerifiedManifest {
        match crate::opfs_handle::open_opfs_file(
            crate::manifest::VerifiedManifest::FILE_NAME,
            false,
        )
        .await
        {
            Ok(handle) => match handle.get_size() {
                Ok(size) if size > 0 => match usize::try_from(size) {
                    Ok(size_usize) => {
                        let mut buf = vec![0u8; size_usize];
                        match handle.read_at(0, &mut buf) {
                            Ok(_) => {
                                handle.close();
                                let s = String::from_utf8_lossy(&buf);
                                match crate::manifest::VerifiedManifest::from_json_str(&s) {
                                    Ok(m) => m,
                                    Err(e) => {
                                        tracing::warn!(%e, "bad parse for verified manifest");
                                        crate::manifest::VerifiedManifest::default()
                                    }
                                }
                            }
                            Err(e) => {
                                tracing::warn!(%e, "failed to read verified manifest");
                                handle.close();
                                crate::manifest::VerifiedManifest::default()
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(%e, "size does not fit in memory");
                        handle.close();
                        crate::manifest::VerifiedManifest::default()
                    }
                },
                Ok(_) => {
                    handle.close();
                    crate::manifest::VerifiedManifest::default()
                }
                Err(e) => {
                    tracing::warn!(%e, "failed to get size for verified manifest");
                    handle.close();
                    crate::manifest::VerifiedManifest::default()
                }
            },
            Err(err) => {
                tracing::warn!(%err, "missing verified manifest");
                crate::manifest::VerifiedManifest::default()
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn check_manifest_presence_and_quota(
        &self,
        manifest: &ModelManifest,
    ) -> Option<WebGpuCapabilityStatus> {
        let mut missing_artefact = false;
        let mut existing_sizes = Vec::with_capacity(manifest.artefacts.len());
        let verified_manifest = Self::load_verified_manifest_or_default().await;

        for artefact in &manifest.artefacts {
            if !verified_manifest.is_artefact_verified(artefact) {
                existing_sizes.push(None);
                missing_artefact = true;
                continue;
            }

            match query_opfs_file_size(&artefact.relative_path).await {
                Ok(Some(sz)) if sz == artefact.size_bytes => {
                    existing_sizes.push(Some(sz));
                }
                Ok(Some(sz)) => {
                    existing_sizes.push(Some(sz));
                    missing_artefact = true;
                }
                Ok(None) => {
                    existing_sizes.push(None);
                    missing_artefact = true;
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %artefact.relative_path, "failed to query OPFS file size during probe");
                    existing_sizes.push(None);
                    missing_artefact = true;
                }
            }
        }

        let missing_bytes = manifest.missing_bytes(|path| {
            manifest
                .artefacts
                .iter()
                .position(|a| a.relative_path == path)
                .and_then(|idx| existing_sizes.get(idx).copied().flatten())
        });

        if missing_bytes > 0 {
            let quota_info = match self.quota_manager.query_estimate().await {
                Ok(q) => q,
                Err(err) => {
                    tracing::warn!(%err, "Storage estimate query failed");
                    return Some(WebGpuCapabilityStatus::QuotaRefused {
                        required_bytes: missing_bytes,
                        available_bytes: 0,
                    });
                }
            };
            if !quota_info.has_capacity(missing_bytes) {
                return Some(WebGpuCapabilityStatus::QuotaRefused {
                    required_bytes: missing_bytes,
                    available_bytes: quota_info.available_bytes,
                });
            }
        }

        if missing_artefact {
            Some(WebGpuCapabilityStatus::ModelMissing {
                model_name: manifest.model_id.clone(),
            })
        } else {
            None
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn check_named_model_presence_and_quota(
        &self,
        model_name: &str,
        required_bytes: u64,
    ) -> Option<WebGpuCapabilityStatus> {
        if required_bytes > 0 {
            let quota_info = match self.quota_manager.query_estimate().await {
                Ok(q) => q,
                Err(err) => {
                    tracing::warn!(%err, "Storage estimate query failed");
                    return Some(WebGpuCapabilityStatus::QuotaRefused {
                        required_bytes,
                        available_bytes: 0,
                    });
                }
            };
            if !quota_info.has_capacity(required_bytes) {
                return Some(WebGpuCapabilityStatus::QuotaRefused {
                    required_bytes,
                    available_bytes: quota_info.available_bytes,
                });
            }
        }

        let file_size_result = query_opfs_file_size(model_name).await;
        match file_size_result {
            Ok(Some(sz)) if sz > 0 => None,
            Ok(Some(_) | None) => Some(WebGpuCapabilityStatus::ModelMissing {
                model_name: model_name.to_owned(),
            }),
            Err(err) => {
                tracing::debug!(error = %err, model = %model_name, "failed to query OPFS model file size");
                Some(WebGpuCapabilityStatus::ModelMissing {
                    model_name: model_name.to_owned(),
                })
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn check_unnamed_quota(&self, required_bytes: u64) -> Option<WebGpuCapabilityStatus> {
        if required_bytes > 0 {
            let quota_info = match self.quota_manager.query_estimate().await {
                Ok(q) => q,
                Err(err) => {
                    tracing::warn!(%err, "Storage estimate query failed");
                    return Some(WebGpuCapabilityStatus::QuotaRefused {
                        required_bytes,
                        available_bytes: 0,
                    });
                }
            };
            if !quota_info.has_capacity(required_bytes) {
                return Some(WebGpuCapabilityStatus::QuotaRefused {
                    required_bytes,
                    available_bytes: quota_info.available_bytes,
                });
            }
        }
        None
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn check_model_presence_and_quota(
        &self,
        options: &ProbeOptions,
    ) -> WebGpuCapabilityStatus {
        if let Some(manifest) = &options.manifest {
            if let Some(status) = self.check_manifest_presence_and_quota(manifest).await {
                return status;
            }
        } else if let Some(model_name) = &options.model_name {
            if let Some(status) = self
                .check_named_model_presence_and_quota(model_name, options.required_bytes)
                .await
            {
                return status;
            }
        } else if let Some(status) = self.check_unnamed_quota(options.required_bytes).await {
            return status;
        }

        WebGpuCapabilityStatus::Supported
    }

    /// Query the WebGPU adapter limits if an adapter is present.
    ///
    /// # Errors
    /// Returns [`WebGpuCapabilityStatus`] if no WebGPU adapter is detected or limits cannot be queried.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn query_adapter_limits(&self) -> Result<wgpu::Limits, WebGpuCapabilityStatus> {
        if self.mock_missing_gpu {
            return Err(WebGpuCapabilityStatus::MissingWebGpu);
        }
        if let Some(limits) = &self.mock_limits {
            let mut lim = limits.clone();
            lim.max_buffer_size = clamp_allocatable_max_buffer_size(lim.max_buffer_size);
            lim.max_storage_buffer_binding_size =
                lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
            return Ok(lim);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let Some(nav) = navigator_js() else {
                return Err(WebGpuCapabilityStatus::MissingWebGpu);
            };
            let adapter_val = match request_webgpu_adapter_js(&nav).await {
                Ok(a) => a,
                Err(status) => return Err(status),
            };
            extract_adapter_limits(&adapter_val)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let instance = wgpu::Instance::default();
            let adapter_result = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await;
            match adapter_result {
                Ok(adapter) => {
                    let mut lim = adapter.limits();
                    lim.max_buffer_size = clamp_allocatable_max_buffer_size(lim.max_buffer_size);
                    lim.max_storage_buffer_binding_size =
                        lim.max_storage_buffer_binding_size.min(lim.max_buffer_size);
                    Ok(lim)
                }
                Err(err) => {
                    tracing::warn!(error = ?err, "Failed to request native wgpu adapter during limits query");
                    Err(WebGpuCapabilityStatus::MissingWebGpu)
                }
            }
        }
    }

    fn evaluate_spec_execution_plan(
        model_spec: &flm_common::ModelSpec,
        limits: &wgpu::Limits,
        memory_policy: crate::memory_budget::BrowserMemoryPolicy,
    ) -> Option<BrowserModelVerdict> {
        let mem_cfg = flm_common::policy::MemoryConfig::default();
        let shape = flm_common::SessionShape::from_memory_config(&mem_cfg);
        let allocatable_max_buf = clamp_allocatable_max_buffer_size(limits.max_buffer_size);
        let effective_max_buf = match memory_policy.max_tab_bytes() {
            Some(tab_cap) => allocatable_max_buf.min(tab_cap),
            None => allocatable_max_buf,
        };
        let allocatable_max_binding = limits
            .max_storage_buffer_binding_size
            .min(effective_max_buf);
        let device_mem_budget = match memory_policy.max_tab_bytes() {
            Some(tab_cap) => tab_cap,
            None => allocatable_max_buf.saturating_mul(2),
        };
        let host_caps = flm_common::HostCapabilities::new(
            device_mem_budget,
            allocatable_max_binding,
            effective_max_buf,
            false,
        );
        match flm_common::ExecutionPlan::derive(model_spec, &host_caps, &shape) {
            Ok(_) => None,
            Err(flm_common::Error::PlanShortfall {
                kind: flm_common::ShortfallKind::MaxStorageBufferBinding,
                required_bytes,
                available_bytes,
                shortfall_bytes: _,
            }) => Some(BrowserModelVerdict::ExceedsBindingLimit {
                required: required_bytes,
                limit: available_bytes,
            }),
            Err(flm_common::Error::PlanShortfall {
                kind: flm_common::ShortfallKind::MaxBufferSize,
                required_bytes,
                available_bytes,
                shortfall_bytes: _,
            }) => Some(BrowserModelVerdict::ExceedsBufferLimit {
                required: required_bytes,
                limit: available_bytes,
            }),
            Err(flm_common::Error::PlanShortfall {
                kind: flm_common::ShortfallKind::DeviceMemory,
                required_bytes,
                available_bytes,
                shortfall_bytes: _,
            }) => Some(BrowserModelVerdict::NeedsMoreStorage {
                required: required_bytes,
                available: available_bytes,
            }),
            Err(other) => Some(BrowserModelVerdict::UnsupportedBrowser {
                reason: other.to_string(),
            }),
        }
    }

    /// Evaluates adapter [`wgpu::Limits`] against `options` and optional `spec`, returning
    /// `Some(verdict)` when the adapter limits or active mobile browser memory policy cannot host
    /// the requested model (`L67.6.5`, `pooled#207`).
    #[must_use]
    pub fn evaluate_limits_verdict(
        options: &ProbeOptions,
        spec: Option<&flm_common::ModelSpec>,
        limits: &wgpu::Limits,
    ) -> Option<BrowserModelVerdict> {
        Self::evaluate_limits_verdict_for_policy(
            options,
            spec,
            limits,
            crate::memory_budget::active_browser_memory_policy(),
        )
    }

    /// Evaluates adapter [`wgpu::Limits`] and explicit [`crate::memory_budget::BrowserMemoryPolicy`]
    /// (enforcing the `1.0 GiB` iOS Safari and `0.5 / 1.0 / 2.0 GiB` Android browser tab ceilings).
    #[must_use]
    pub fn evaluate_limits_verdict_for_policy(
        options: &ProbeOptions,
        spec: Option<&flm_common::ModelSpec>,
        limits: &wgpu::Limits,
        memory_policy: crate::memory_budget::BrowserMemoryPolicy,
    ) -> Option<BrowserModelVerdict> {
        let model_name = options
            .model_name
            .as_deref()
            .or_else(|| options.manifest.as_ref().map(|m| m.model_id.as_str()))
            .unwrap_or("");

        if let Some(tab_cap) = memory_policy.max_tab_bytes()
            && options.required_bytes > tab_cap
        {
            return Some(BrowserModelVerdict::ExceedsBufferLimit {
                required: options.required_bytes,
                limit: tab_cap,
            });
        }

        let default_binding = default_required_binding_bytes(model_name);
        let default_buffer = default_required_buffer_bytes(model_name);
        let raw_max_buf = clamp_allocatable_max_buffer_size(limits.max_buffer_size);
        let allocatable_max_buf = match memory_policy.max_tab_bytes() {
            Some(tab_cap) => raw_max_buf.min(tab_cap),
            None => raw_max_buf,
        };
        let allocatable_max_binding = limits
            .max_storage_buffer_binding_size
            .min(allocatable_max_buf);

        if let Some(model_spec) = spec
            && let Some(verdict) =
                Self::evaluate_spec_execution_plan(model_spec, limits, memory_policy)
        {
            return Some(verdict);
        }

        if default_buffer > allocatable_max_buf {
            return Some(BrowserModelVerdict::ExceedsBufferLimit {
                required: default_buffer,
                limit: allocatable_max_buf,
            });
        }

        if default_binding > allocatable_max_binding {
            return Some(BrowserModelVerdict::ExceedsBindingLimit {
                required: default_binding,
                limit: allocatable_max_binding,
            });
        }

        let limit_status = validate_webgpu_limits(limits, options);
        if let WebGpuCapabilityStatus::InsufficientLimits { reason } = limit_status {
            return Some(BrowserModelVerdict::UnsupportedBrowser { reason });
        }

        None
    }

    /// Evaluates the typed [`BrowserModelVerdict`] combining adapter limits, OPFS quota, and model spec (`L67.6.5`).
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn evaluate_verdict(
        &self,
        options: &ProbeOptions,
        spec: Option<&flm_common::ModelSpec>,
    ) -> BrowserModelVerdict {
        let limits = match self.query_adapter_limits().await {
            Ok(l) => l,
            Err(WebGpuCapabilityStatus::MissingWebGpu) => {
                return BrowserModelVerdict::NoWebGpuAdapter;
            }
            Err(WebGpuCapabilityStatus::InsufficientLimits { reason }) => {
                return BrowserModelVerdict::UnsupportedBrowser { reason };
            }
            Err(other) => {
                return BrowserModelVerdict::UnsupportedBrowser {
                    reason: other.as_str().to_owned(),
                };
            }
        };

        let model_name = options
            .model_name
            .as_deref()
            .or_else(|| options.manifest.as_ref().map(|m| m.model_id.as_str()))
            .unwrap_or("");

        if let Some(verdict) = Self::evaluate_limits_verdict(options, spec, &limits) {
            return verdict;
        }

        let persistence = match self.quota_manager.request_persistence().await {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "Storage persistence request failed during verdict evaluation");
                return BrowserModelVerdict::UnsupportedBrowser {
                    reason: "Storage persistence was refused or is unsupported by browser."
                        .to_owned(),
                };
            }
        };
        if persistence == PersistenceStatus::Refused {
            return BrowserModelVerdict::UnsupportedBrowser {
                reason: "Storage persistence request was refused by browser.".to_owned(),
            };
        }

        let required_storage = if options.required_bytes > 0 {
            options.required_bytes
        } else if let Some(manifest) = &options.manifest {
            manifest.total_bytes
        } else {
            default_required_storage_bytes(model_name)
        };
        if let Some(verdict) = self
            .evaluate_storage_capacity_verdict(required_storage)
            .await
        {
            return verdict;
        }

        BrowserModelVerdict::Runnable
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn evaluate_storage_capacity_verdict(
        &self,
        required_storage: u64,
    ) -> Option<BrowserModelVerdict> {
        if required_storage == 0 {
            return None;
        }
        let quota_info = match self.quota_manager.query_estimate().await {
            Ok(q) => q,
            Err(err) => {
                tracing::warn!(%err, "Storage estimate query failed during verdict evaluation");
                return Some(BrowserModelVerdict::NeedsMoreStorage {
                    required: required_storage,
                    available: 0,
                });
            }
        };
        if !quota_info.has_capacity(required_storage) {
            return Some(BrowserModelVerdict::NeedsMoreStorage {
                required: required_storage,
                available: quota_info.available_bytes,
            });
        }
        None
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn check_webgpu_limits(&self, options: &ProbeOptions) -> WebGpuCapabilityStatus {
        let limits = match self.query_adapter_limits().await {
            Ok(l) => l,
            Err(status) => return status,
        };
        validate_webgpu_limits(&limits, options)
    }
}

/// The page's or worker's `navigator`, if the global scope has one.
#[cfg(target_arch = "wasm32")]
pub(crate) fn navigator_js() -> Option<wasm_bindgen::JsValue> {
    use wasm_bindgen::JsCast;

    if let Some(window) = web_sys::window() {
        Some(wasm_bindgen::JsValue::from(window.navigator()))
    } else {
        let global = js_sys::global();
        match global.dyn_into::<web_sys::WorkerGlobalScope>() {
            Ok(w) => Some(wasm_bindgen::JsValue::from(w.navigator())),
            Err(err) => {
                tracing::trace!("Global is not WorkerGlobalScope: {err:?}");
                None
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
// NOLINT: wasm32 single-threaded executor
#[expect(
    clippy::future_not_send,
    reason = "JsFuture is not Send on wasm32 single-threaded runtime"
)]
async fn request_webgpu_adapter_js(
    nav: &wasm_bindgen::JsValue,
) -> Result<wasm_bindgen::JsValue, WebGpuCapabilityStatus> {
    use wasm_bindgen::JsCast;

    let Ok(gpu_val) = js_sys::Reflect::get(nav, &wasm_bindgen::JsValue::from_str("gpu")) else {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    };
    if gpu_val.is_undefined() || gpu_val.is_null() {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    }
    let Ok(request_adapter_val) =
        js_sys::Reflect::get(&gpu_val, &wasm_bindgen::JsValue::from_str("requestAdapter"))
    else {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    };
    if !request_adapter_val.is_function() {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    }

    let request_adapter_fn: js_sys::Function = request_adapter_val.unchecked_into();
    let req_opts = js_sys::Object::new();
    match js_sys::Reflect::set(
        &req_opts,
        &wasm_bindgen::JsValue::from_str("powerPreference"),
        &wasm_bindgen::JsValue::from_str("high-performance"),
    ) {
        Ok(true) => {}
        Ok(false) => {
            tracing::debug!("Setting powerPreference returned false");
        }
        Err(err) => {
            tracing::debug!(?err, "Setting powerPreference failed");
        }
    }

    let try_call = |opts: &js_sys::Object| -> Option<js_sys::Promise> {
        let val = match request_adapter_fn.call1(&gpu_val, opts) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(?err, "requestAdapter call1 failed");
                return None;
            }
        };
        match val.dyn_into::<js_sys::Promise>() {
            Ok(promise) => Some(promise),
            Err(err) => {
                tracing::debug!(?err, "requestAdapter did not return a Promise");
                None
            }
        }
    };

    if let Some(promise) = try_call(&req_opts)
        && let Ok(adapter_val) = wasm_bindgen_futures::JsFuture::from(promise).await
        && !adapter_val.is_undefined()
        && !adapter_val.is_null()
    {
        return Ok(adapter_val);
    }

    let empty_opts = js_sys::Object::new();
    if let Some(promise) = try_call(&empty_opts)
        && let Ok(adapter_val) = wasm_bindgen_futures::JsFuture::from(promise).await
        && !adapter_val.is_undefined()
        && !adapter_val.is_null()
    {
        return Ok(adapter_val);
    }

    Err(WebGpuCapabilityStatus::MissingWebGpu)
}

#[cfg(target_arch = "wasm32")]
fn js_reflect_u32(obj: &wasm_bindgen::JsValue, prop: &str) -> u32 {
    let key = wasm_bindgen::JsValue::from_str(prop);
    match js_sys::Reflect::get(obj, &key) {
        Ok(v) => v.as_f64().map_or(0, |f| {
            let max_u32_f64 = f64::from(u32::MAX);
            if f.is_finite() && f > 0.0 {
                // NOLINT: limits are positive integers
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "validated finite positive limit clamped to u32::MAX"
                )]
                {
                    f.min(max_u32_f64) as u32
                }
            } else {
                0
            }
        }),
        Err(err) => {
            tracing::debug!(?err, prop, "Reflect::get property failed");
            0
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn js_reflect_u64(obj: &wasm_bindgen::JsValue, prop: &str) -> u64 {
    let key = wasm_bindgen::JsValue::from_str(prop);
    match js_sys::Reflect::get(obj, &key) {
        Ok(v) => v.as_f64().map_or(0, |f| {
            const MAX_U64_F64: f64 = 9_007_199_254_740_991.0;
            if f.is_finite() && f > 0.0 {
                // NOLINT: limits are positive integers
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "validated finite positive limit clamped to u64::MAX"
                )]
                {
                    f.min(MAX_U64_F64) as u64
                }
            } else {
                0
            }
        }),
        Err(err) => {
            tracing::debug!(?err, prop, "Reflect::get property failed");
            0
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn extract_adapter_limits(
    adapter_val: &wasm_bindgen::JsValue,
) -> Result<wgpu::Limits, WebGpuCapabilityStatus> {
    let Ok(limits_val) =
        js_sys::Reflect::get(adapter_val, &wasm_bindgen::JsValue::from_str("limits"))
    else {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    };
    if limits_val.is_undefined() || limits_val.is_null() {
        return Err(WebGpuCapabilityStatus::MissingWebGpu);
    }

    let max_storage_buffers = js_reflect_u32(&limits_val, "maxStorageBuffersPerShaderStage");
    let max_buffer_size =
        clamp_allocatable_max_buffer_size(js_reflect_u64(&limits_val, "maxBufferSize"));
    let max_storage_buffer_binding_size =
        js_reflect_u64(&limits_val, "maxStorageBufferBindingSize").min(max_buffer_size);
    let max_compute_invocations_per_workgroup =
        js_reflect_u32(&limits_val, "maxComputeInvocationsPerWorkgroup");
    let max_compute_workgroup_storage_size =
        js_reflect_u32(&limits_val, "maxComputeWorkgroupStorageSize");

    Ok(wgpu::Limits {
        max_storage_buffers_per_shader_stage: max_storage_buffers,
        max_storage_buffer_binding_size,
        max_buffer_size,
        max_compute_invocations_per_workgroup,
        max_compute_workgroup_storage_size,
        ..wgpu::Limits::downlevel_defaults()
    })
}

fn validate_webgpu_limits(limits: &wgpu::Limits, options: &ProbeOptions) -> WebGpuCapabilityStatus {
    if let Err(err) = gpu_compute::wgpu::limits::check_adapter_limit_floor(limits) {
        return WebGpuCapabilityStatus::InsufficientLimits {
            reason: err.to_string(),
        };
    }
    if limits.max_storage_buffers_per_shader_stage < options.required_storage_buffers {
        return WebGpuCapabilityStatus::InsufficientLimits {
            reason: format!(
                "max_storage_buffers_per_shader_stage: required {}, granted {}",
                options.required_storage_buffers, limits.max_storage_buffers_per_shader_stage
            ),
        };
    }
    if limits.max_compute_invocations_per_workgroup < options.required_workgroup_invocations {
        return WebGpuCapabilityStatus::InsufficientLimits {
            reason: format!(
                "max_compute_invocations_per_workgroup: required {}, granted {}",
                options.required_workgroup_invocations,
                limits.max_compute_invocations_per_workgroup
            ),
        };
    }
    WebGpuCapabilityStatus::Supported
}
