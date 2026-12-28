//! Unified compute device selection and backend fallback cascade (`L76.B.5`).
//!
//! Provides [`select_compute_device`], [`detect_best_device`], and [`backend_kind_of`]
//! shared across `flm-cli`, `flm-serve`, and `flm-ffi`.

pub mod layer_range;
pub mod layer_range_gpu;
pub mod layer_range_prefill;
pub mod layer_range_speculative;

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::ComputeDevice;
pub use layer_range::{
    ActivationDType, CHECKPOINT_DROP_ALL_SLOTS, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE,
    HEADER_BATCH_TOKENS, HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_RING_HOPS,
    HEADER_FLM_SESSION, HEADER_FLM_SPEC_SNAPSHOTS, HEADER_FLM_SPEC_SNAPSHOTS_ENABLED,
    HEADER_FLM_TOKENS, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER, LayerRangeExecutor,
    LayerRangePipeline, LayerRangeWireHeader, LocalLayerRangeExecutor, RingHopSpec,
    SpeculativePipelineVerifyResult, validate_layer_range_request,
};
pub use layer_range_gpu::{
    GpuLayerRangeResources, MAX_GPU_PREWAKE_BUDGET_MS, round_clamped_f32_to_i8,
};
pub use layer_range_prefill::{
    LayerRangeWorkerInfo, MAX_STANDBY_REPLAY_ATTEMPTS, STANDBY_REPLAY_REQUIRED_MARKER,
    WAVEFRONT_STAGE_CHANNEL_BOUND, is_standby_replay_required, standby_replay_required_error,
};
pub use layer_range_speculative::OverlappedVerifyOutcome;

/// Canonical hardware acceleration backend kinds.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum DeviceBackendKind {
    /// Vulkan compute pipeline acceleration.
    #[default]
    Vulkan,
    /// WebGPU compute pipeline acceleration.
    Wgpu,
    /// CPU reference compute pipeline.
    Cpu,
}

impl DeviceBackendKind {
    /// Return the canonical string identifier for this backend kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Wgpu => "wgpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Compute backend selection preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DevicePreference {
    /// Auto-detect best available hardware accelerator (Vulkan -> WebGPU -> CPU).
    #[default]
    Auto,
    /// Force Vulkan backend.
    Vulkan,
    /// Force WebGPU backend.
    Wgpu,
    /// Force reference CPU backend.
    Cpu,
}

impl DevicePreference {
    /// Parse preference from a string slice.
    #[must_use]
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Self::Vulkan,
            "wgpu" | "webgpu" => Self::Wgpu,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

/// Determine the [`DeviceBackendKind`] corresponding to a [`ComputeDevice`].
#[must_use]
pub fn backend_kind_of(device: &dyn ComputeDevice) -> DeviceBackendKind {
    if device.as_any().is::<flm_ops::CpuDevice>() {
        return DeviceBackendKind::Cpu;
    }
    match device.backend_kind() {
        gpu_compute::BackendKind::Vulkan => DeviceBackendKind::Vulkan,
        gpu_compute::BackendKind::Wgpu => {
            if device.caps().kind_hint == gpu_compute::DeviceKindHint::Cpu
                && !is_software_rasterizer(device)
            {
                DeviceBackendKind::Cpu
            } else {
                DeviceBackendKind::Wgpu
            }
        }
    }
}

/// DirectX 12 WARP software rasterizer adapter substring on Windows hosts without a hardware GPU.
pub const SOFTWARE_ADAPTER_BASIC_RENDER: &str = "Microsoft Basic Render Driver";
/// Mesa Lavapipe software Vulkan rasterizer adapter substring.
pub const SOFTWARE_ADAPTER_LAVAPIPE: &str = "lavapipe";
/// Mesa llvmpipe software rasterizer adapter substring.
pub const SOFTWARE_ADAPTER_LLVMPIPE: &str = "llvmpipe";
/// Google `SwiftShader` software WebGPU / Vulkan rasterizer adapter substring.
pub const SOFTWARE_ADAPTER_SWIFTSHADER: &str = "swiftshader";
/// DirectX WARP software rasterizer substring.
pub const SOFTWARE_ADAPTER_WARP: &str = "warp";

/// Returns `true` when `device` is backed by a software rasterizer.
///
/// Software rasterizers include DirectX 12 WARP (`Microsoft Basic Render Driver`),
/// Mesa `llvmpipe`/`lavapipe`, or Google `SwiftShader`, where native Rust SIMD CPU
/// inference is faster than software shader emulation.
#[must_use]
pub fn is_software_rasterizer(device: &dyn ComputeDevice) -> bool {
    if device.caps().kind_hint == gpu_compute::device::DeviceKindHint::Cpu {
        return true;
    }
    let name = device.name();
    if name.contains(SOFTWARE_ADAPTER_BASIC_RENDER) {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.contains(SOFTWARE_ADAPTER_LLVMPIPE)
        || lower.contains(SOFTWARE_ADAPTER_LAVAPIPE)
        || lower.contains(SOFTWARE_ADAPTER_SWIFTSHADER)
        || lower.contains(SOFTWARE_ADAPTER_WARP)
}

/// Attempt to create a Vulkan compute context.
fn try_vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    {
        let ctx = gpu_compute::vulkan::Context::builder()
            .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
            .build()
            .map_err(|e| Error::Compute(format!("Vulkan context creation failed: {e}")))?;
        Ok(Arc::new(ctx))
    }
    #[cfg(any(not(feature = "vulkan"), target_arch = "wasm32"))]
    {
        Err(Error::Compute("Vulkan feature is not enabled".to_owned()))
    }
}

/// Attempt to create a WebGPU compute device.
fn try_wgpu_device() -> Result<Arc<dyn ComputeDevice>> {
    #[cfg(feature = "wgpu")]
    {
        #[cfg(not(target_arch = "wasm32"))]
        let opts = gpu_compute::wgpu::WgpuDeviceOptions::default();
        #[cfg(target_arch = "wasm32")]
        let opts = gpu_compute::wgpu::WgpuDeviceOptions::default();
        let device = gpu_compute::wgpu::WgpuDevice::new_with_options(opts)
            .map_err(|e| Error::Compute(format!("WGPU device creation failed: {e}")))?;
        Ok(Arc::new(device))
    }
    #[cfg(not(feature = "wgpu"))]
    {
        Err(Error::Compute("WGPU feature is not enabled".to_owned()))
    }
}

/// Create a host CPU compute device.
#[must_use]
pub fn create_cpu_device() -> Arc<dyn ComputeDevice> {
    Arc::new(flm_ops::CpuDevice::new())
}

/// Select and initialize a [`ComputeDevice`] according to the given [`DevicePreference`].
///
/// Under [`DevicePreference::Auto`], executes the canonical cascade:
/// 1. Attempt Vulkan initialization.
/// 2. If Vulkan fails or is unavailable, attempt WebGPU initialization.
/// 3. If WebGPU fails or is unavailable, fall back to reference CPU.
///
/// # Errors
/// Returns [`Error::Compute`] if an explicit backend choice fails to initialize.
pub fn select_compute_device(preference: DevicePreference) -> Result<Arc<dyn ComputeDevice>> {
    match preference {
        DevicePreference::Vulkan => try_vulkan_device(),
        DevicePreference::Wgpu => try_wgpu_device(),
        DevicePreference::Cpu => Ok(create_cpu_device()),
        DevicePreference::Auto => {
            match try_vulkan_device() {
                Ok(dev) => {
                    if !is_software_rasterizer(dev.as_ref()) {
                        return Ok(dev);
                    }
                    tracing::info!(
                        adapter = dev.name(),
                        "Auto device cascade: Vulkan adapter is a software rasterizer; checking for hardware acceleration or CPU SIMD fallback"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        "Auto device cascade: Vulkan unavailable ({err}); trying WebGPU"
                    );
                }
            }
            match try_wgpu_device() {
                Ok(dev) => {
                    if !is_software_rasterizer(dev.as_ref()) {
                        return Ok(dev);
                    }
                    tracing::info!(
                        adapter = dev.name(),
                        "Auto device cascade: WebGPU adapter is a software rasterizer; preferring native SIMD CPU device for performance"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        "Auto device cascade: WebGPU unavailable ({err}); selecting CPU device"
                    );
                }
            }
            Ok(create_cpu_device())
        }
    }
}

/// Select a compute device by string preference name (`"vulkan"`, `"wgpu"`, `"cpu"`, or `"auto"`).
///
/// # Errors
/// Returns [`Error::Compute`] if device initialization fails.
pub fn select_compute_device_by_name(name: Option<&str>) -> Result<Arc<dyn ComputeDevice>> {
    let pref = name.map_or(DevicePreference::Auto, DevicePreference::parse);
    select_compute_device(pref)
}

/// Detect and return the best available compute device on the host.
///
/// # Errors
/// Returns [`Error::Compute`] if all backends fail.
pub fn detect_best_device() -> Result<Arc<dyn ComputeDevice>> {
    select_compute_device(DevicePreference::Auto)
}

/// Canonical HTTP endpoint path for distributed layer-range forward pass execution
/// (`docs/design/llama_cpp_parity.md` §2.7).
pub const LAYER_RANGE_FORWARD_PATH: &str = "/v1/flm/layer-range/forward";

/// Multi-device partitioning strategy (`--split-mode none|layer|row`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum SplitMode {
    /// Single-device execution (no partitioning).
    #[default]
    None,
    /// Contiguous layer-range pipeline partitioning across devices.
    Layer,
    /// Tensor row-parallel partitioning across devices.
    Row,
}

impl SplitMode {
    /// Parses a `--split-mode` CLI argument (`"none"`, `"layer"`, `"row"`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `s` is not a recognized split mode.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "single" => Ok(Self::None),
            "layer" | "layers" => Ok(Self::Layer),
            "row" | "rows" => Ok(Self::Row),
            other => Err(Error::Config(format!(
                "unsupported --split-mode '{other}'; expected 'none', 'layer', or 'row'"
            ))),
        }
    }
}

/// Half-open contiguous range of transformer layers `[start, end)` assigned to `device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LayerRange {
    /// Inclusive starting layer index.
    pub start: usize,
    /// Exclusive ending layer index.
    pub end: usize,
    /// Target device index in the engine's `devices: Vec<Arc<dyn ComputeDevice>>`.
    pub device: usize,
}

impl LayerRange {
    /// Number of layers in `[start, end)`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the range contains zero layers.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` if `layer_idx` falls within `[start, end)`.
    #[must_use]
    pub const fn contains(&self, layer_idx: usize) -> bool {
        layer_idx >= self.start && layer_idx < self.end
    }
}

/// Parses a `--tensor-split` specification (e.g. `"2,1"` or `"0.75:0.25"`) into positive device weights.
///
/// # Errors
/// Returns [`Error::Config`] if the string is empty, contains non-numeric or negative weights,
/// or sums to zero.
pub fn parse_tensor_split(spec: &str) -> Result<Vec<f64>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(
            "--tensor-split specification cannot be empty".to_owned(),
        ));
    }
    let mut weights = Vec::new();
    for part in trimmed.split([',', ':']) {
        let token = part.trim();
        if token.is_empty() {
            return Err(Error::Config(format!(
                "empty weight entry in --tensor-split '{spec}'"
            )));
        }
        let val: f64 = token.parse().map_err(|e| {
            Error::Config(format!(
                "invalid float '{token}' in --tensor-split '{spec}': {e}"
            ))
        })?;
        if !val.is_finite() || val < 0.0 {
            return Err(Error::Config(format!(
                "--tensor-split weight must be finite and non-negative, got {val}"
            )));
        }
        weights.push(val);
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err(Error::Config(
            "--tensor-split weights must have a positive sum".to_owned(),
        ));
    }
    Ok(weights)
}

/// Multi-device layer placement plan (`docs/design/llama_cpp_parity.md` §2.7).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DevicePlacementPlan {
    /// Active partitioning mode.
    pub split_mode: SplitMode,
    /// Ordered, contiguous, non-overlapping layer ranges covering `0..num_layers`.
    pub ranges: Vec<LayerRange>,
    /// Device index hosting the token embedding table.
    pub embed_device: usize,
    /// Device index hosting final `RMSNorm` and `lm_head`.
    pub head_device: usize,
}

impl DevicePlacementPlan {
    /// Creates a single-device placement plan assigning all `num_layers` to `device`.
    #[must_use]
    pub fn single_device(num_layers: usize, device: usize) -> Self {
        Self {
            split_mode: SplitMode::None,
            ranges: vec![LayerRange {
                start: 0,
                end: num_layers,
                device,
            }],
            embed_device: device,
            head_device: device,
        }
    }

    /// Partitions `num_layers` proportionally across devices according to `weights` (e.g. VRAM
    /// budgets or `--tensor-split` ratios).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `weights` is empty, contains negative/NaN values, or sums to 0.
    pub fn from_weights(num_layers: usize, split_mode: SplitMode, weights: &[f64]) -> Result<Self> {
        if weights.is_empty() {
            return Err(Error::Config(
                "DevicePlacementPlan::from_weights requires at least one device weight".to_owned(),
            ));
        }
        if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(Error::Config(
                "DevicePlacementPlan::from_weights requires finite non-negative weights".to_owned(),
            ));
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(Error::Config(
                "DevicePlacementPlan::from_weights requires positive total weight".to_owned(),
            ));
        }
        if split_mode == SplitMode::None || weights.len() == 1 {
            let first_active = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            return Ok(Self::single_device(num_layers, first_active));
        }

        let num_layers_u32 = u32::try_from(num_layers)
            .map_err(|e| Error::Config(format!("num_layers overflow: {e}")))?;
        let total_layers_f64 = f64::from(num_layers_u32);
        let mut ranges = Vec::with_capacity(weights.len());
        let mut cum = 0.0_f64;
        let mut prev_end = 0usize;

        for (dev_idx, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            cum += w;
            let raw_end = if (cum - total).abs() <= 1e-9 || dev_idx + 1 == weights.len() {
                num_layers
            } else {
                let target = ((cum / total) * total_layers_f64).round();
                // Convert bounded non-negative f64 in 0..=num_layers to usize via integer search
                let mut k = prev_end;
                while k < num_layers {
                    let k_u32 = u32::try_from(k)
                        .map_err(|e| Error::Config(format!("layer index overflow: {e}")))?;
                    if f64::from(k_u32) >= target {
                        break;
                    }
                    k += 1;
                }
                k.min(num_layers)
            };
            let end = raw_end.max(prev_end).min(num_layers);
            if end > prev_end || num_layers == 0 {
                ranges.push(LayerRange {
                    start: prev_end,
                    end,
                    device: dev_idx,
                });
                prev_end = end;
            }
        }

        if let Some(last) = ranges.last_mut() {
            last.end = num_layers;
        } else {
            ranges.push(LayerRange {
                start: 0,
                end: num_layers,
                device: 0,
            });
        }

        let embed_device = ranges.first().map_or(0, |r| r.device);
        let head_device = ranges.last().map_or(embed_device, |r| r.device);

        Ok(Self {
            split_mode,
            ranges,
            embed_device,
            head_device,
        })
    }

    /// Partitions `num_layers` proportionally to each device's free VRAM budget (`vram_bytes`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `vram_bytes` is empty or all budgets are zero.
    pub fn from_vram_budgets(num_layers: usize, vram_bytes: &[u64]) -> Result<Self> {
        let mut weights = Vec::with_capacity(vram_bytes.len());
        for &b in vram_bytes {
            let mib = u32::try_from(b.div_euclid(1024 * 1024))
                .map_err(|e| Error::Config(format!("vram_bytes MiB overflow: {e}")))?;
            weights.push(f64::from(mib).max(if b > 0 { 1.0 } else { 0.0 }));
        }
        let mode = if vram_bytes.len() > 1 {
            SplitMode::Layer
        } else {
            SplitMode::None
        };
        Self::from_weights(num_layers, mode, &weights)
    }

    /// Parses `spec` (`--tensor-split`) and partitions `num_layers` proportionally.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `spec` is invalid.
    pub fn from_tensor_split_str(
        num_layers: usize,
        split_mode: SplitMode,
        spec: &str,
    ) -> Result<Self> {
        let weights = parse_tensor_split(spec)?;
        Self::from_weights(num_layers, split_mode, &weights)
    }

    /// Returns the device index assigned to `layer_idx`, or `None` if `layer_idx` is out of bounds.
    #[must_use]
    pub fn device_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.ranges
            .iter()
            .find(|r| r.contains(layer_idx))
            .map(|r| r.device)
    }

    /// Returns `Some((from_dev, to_dev, transfer_bytes))` when transitioning from `from_layer` to
    /// `to_layer` crosses a device boundary, or `None` when both layers reside on the same device.
    #[must_use]
    pub fn hop_between_layers(
        &self,
        from_layer: usize,
        to_layer: usize,
        hidden_size: usize,
        batch_tokens: usize,
    ) -> Option<(usize, usize, usize)> {
        let from_dev = self.device_for_layer(from_layer)?;
        let to_dev = self.device_for_layer(to_layer)?;
        if from_dev == to_dev {
            None
        } else {
            let bytes = hidden_size
                .saturating_mul(batch_tokens.max(1))
                .saturating_mul(size_of::<f32>());
            Some((from_dev, to_dev, bytes))
        }
    }

    /// Builds the ordered sequence of [`Stage`]s (including [`Stage::DeviceHop`] boundaries) for
    /// this placement plan.
    #[must_use]
    pub fn to_stages(&self, hidden_size: usize, batch_tokens: usize) -> Vec<Stage> {
        build_placement_stages(self, hidden_size, batch_tokens)
    }
}

pub use crate::state_machine::step::{Stage, build_placement_stages, execute_device_hop_buffer};

/// Request payload for `POST /v1/flm/layer-range/forward` (`docs/design/llama_cpp_parity.md` §2.7).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RemoteLayerRangeRequest {
    /// Inclusive starting layer index.
    pub start_layer: usize,
    /// Exclusive ending layer index.
    pub end_layer: usize,
    /// Starting sequence position for KV-cache and RoPE indexing.
    pub seq_pos: usize,
    /// Number of tokens in the micro-batch ($M$).
    pub batch_tokens: usize,
    /// Hidden dimension size ($D$).
    pub hidden_size: usize,
    /// Flattened input hidden state `[batch_tokens, hidden_size]`.
    pub hidden_state: Vec<f32>,
    /// Optional session identifier for multi-session sequence isolation (`L148.B.2`).
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional micro-batch token IDs for architectures with per-layer token embeddings (`L162.E.1`).
    #[serde(default)]
    pub tokens: Option<Vec<u32>>,
    /// Requests per-token KDA recurrent state snapshots on GPU shards for speculative draft rollback.
    #[serde(default)]
    pub capture_speculative_snapshots: bool,
}

/// Response payload from `POST /v1/flm/layer-range/forward`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RemoteLayerRangeResponse {
    /// Inclusive starting layer index executed.
    pub start_layer: usize,
    /// Exclusive ending layer index executed.
    pub end_layer: usize,
    /// Device index that executed the range.
    pub device: usize,
    /// Updated hidden state `[batch_tokens, hidden_size]` after `end_layer - 1`.
    pub hidden_state: Vec<f32>,
}

/// Executes a layer-range forward request locally over `[req.start_layer..req.end_layer)`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `req.hidden_state.len() != req.batch_tokens * req.hidden_size`,
/// or propagates any error returned by `layer_fn`.
pub fn execute_local_layer_range_forward<F>(
    req: &RemoteLayerRangeRequest,
    device_id: usize,
    mut layer_fn: F,
) -> Result<RemoteLayerRangeResponse>
where
    F: FnMut(usize, usize, &mut [f32]) -> Result<()>,
{
    let expected_len = req.batch_tokens.saturating_mul(req.hidden_size);
    if req.hidden_state.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "RemoteLayerRangeRequest hidden_state length {} != batch_tokens ({}) * hidden_size ({})",
            req.hidden_state.len(),
            req.batch_tokens,
            req.hidden_size
        )));
    }
    if req.start_layer > req.end_layer {
        return Err(Error::Config(format!(
            "RemoteLayerRangeRequest start_layer ({}) > end_layer ({})",
            req.start_layer, req.end_layer
        )));
    }
    let mut state = req.hidden_state.clone();
    for layer_idx in req.start_layer..req.end_layer {
        layer_fn(layer_idx, req.seq_pos, &mut state)?;
    }
    Ok(RemoteLayerRangeResponse {
        start_layer: req.start_layer,
        end_layer: req.end_layer,
        device: device_id,
        hidden_state: state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_preference_parse() {
        assert_eq!(DevicePreference::parse("vulkan"), DevicePreference::Vulkan);
        assert_eq!(DevicePreference::parse("VK"), DevicePreference::Vulkan);
        assert_eq!(DevicePreference::parse("wgpu"), DevicePreference::Wgpu);
        assert_eq!(DevicePreference::parse("webgpu"), DevicePreference::Wgpu);
        assert_eq!(DevicePreference::parse("cpu"), DevicePreference::Cpu);
        assert_eq!(
            DevicePreference::parse("anything_else"),
            DevicePreference::Auto
        );
    }

    #[test]
    fn test_select_cpu_device() {
        let dev = select_compute_device(DevicePreference::Cpu).expect("cpu device creation");
        assert_eq!(backend_kind_of(dev.as_ref()), DeviceBackendKind::Cpu);
    }

    #[test]
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    fn test_explicit_vulkan_device_reports_vulkan_backend_kind_even_on_lavapipe() {
        let dev = match select_compute_device(DevicePreference::Vulkan) {
            Ok(dev) => dev,
            Err(err) => {
                flm_testkit::gpu::skip_without_vulkan(&err.to_string());
                return;
            }
        };
        assert_eq!(
            backend_kind_of(dev.as_ref()),
            DeviceBackendKind::Vulkan,
            "explicit Vulkan device ({}) must report DeviceBackendKind::Vulkan",
            dev.name()
        );
    }

    #[test]
    fn test_select_auto_device() {
        let dev = detect_best_device().expect("auto device creation");
        let kind = backend_kind_of(dev.as_ref());
        // Under test environment, it resolves to Vulkan, Wgpu, or Cpu
        assert!(matches!(
            kind,
            DeviceBackendKind::Vulkan | DeviceBackendKind::Wgpu | DeviceBackendKind::Cpu
        ));
    }

    #[test]
    fn test_activation_dtype_q8_0_wire_roundtrip() {
        let parsed = ActivationDType::parse("q8_0").expect("parse q8_0");
        assert_eq!(parsed, ActivationDType::Q8_0);
        assert_eq!(parsed.as_str(), "q8_0");
        assert_eq!(parsed.wire_byte_len(32), 34);
        assert_eq!(parsed.wire_byte_len(64), 68);
        assert_eq!(parsed.wire_byte_len(40), 34 + 2 + 8);

        let values: Vec<f32> = (0..64_i16).map(|i| (f32::from(i) - 32.0) * 0.125).collect();
        let req = RemoteLayerRangeRequest {
            start_layer: 0,
            end_layer: 2,
            seq_pos: 0,
            batch_tokens: 2,
            hidden_size: 32,
            hidden_state: values.clone(),
            session_id: None,
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let header = LayerRangeWireHeader::for_request(&req, ActivationDType::Q8_0);
        assert_eq!(header.wire_byte_len(), 68);
        let wire = header.encode_body(&req.hidden_state);
        assert_eq!(wire.len(), 68);
        let decoded = header.decode_request(&wire).expect("decode q8_0 request");
        assert_eq!(decoded.hidden_state.len(), values.len());
        for (&orig, &rec) in values.iter().zip(decoded.hidden_state.iter()) {
            assert!(
                (orig - rec).abs() <= 0.05,
                "orig={orig} rec={rec} diff={}",
                (orig - rec).abs()
            );
        }
    }

    #[test]
    fn test_gemma4_cross_shard_shared_kv_pipeline() {
        use flm_common::{
            AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind,
            policy::{MemoryConfig, MemoryPressure},
            spec::{FULL_ROTARY_FACTOR, RopeStyle},
        };
        use flm_model::{
            ModelConfig,
            model::{
                AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, MlpModule, Model,
            },
            modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm},
        };

        let dev = select_compute_device(DevicePreference::Cpu).expect("cpu device");
        let d = 64usize;
        let v = 64usize;
        let gs = 64usize;
        let cfg = ModelConfig::from_json_str(
            r#"{"eos_token_id": 0, "first_k_dense_replace": 2, "head_dim": 32, "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 64, "layer_group_size": 1, "max_position_embeddings": 64, "moe_intermediate_size": 0, "moe_shared_expert_intermediate_size": 0, "n_group": 1, "num_attention_heads": 2, "num_experts": 0, "num_experts_per_tok": 0, "num_hidden_layers": 2, "num_key_value_heads": 1, "qk_head_dim": 32, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rotary_dim": 32, "routed_scaling_factor": 1.0, "score_function": "sigmoid", "topk_group": 1, "topk_method": "greedy", "v_head_dim": 32, "vocab_size": 64}"#,
        )
        .expect("valid test config");

        let make_plan = |idx: usize| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        let make_layer = |idx: usize| {
            let gqa = GqaAttention::new(
                GqaConfig {
                    num_heads: 2,
                    num_kv_heads: 1,
                    head_dim: 32,
                    softcap: 0.0,
                    sliding_window: 0,
                    rope_theta: 10000.0,
                    rope_style: RopeStyle::Neox,
                    attn_output_gate: false,
                    partial_rotary_factor: FULL_ROTARY_FACTOR,
                },
                GqaProjections {
                    q_proj: QuantLinear::zeros_with_group_size(d, 64, gs),
                    k_proj: QuantLinear::zeros_with_group_size(d, 32, gs),
                    v_proj: QuantLinear::zeros_with_group_size(d, 32, gs),
                    o_proj: QuantLinear::zeros_with_group_size(64, d, gs),
                    q_norm: None,
                    k_norm: None,
                },
            );
            let mlp = DenseMlp::new(
                QuantLinear::zeros_with_group_size(d, 64, gs),
                QuantLinear::zeros_with_group_size(d, 64, gs),
                QuantLinear::zeros_with_group_size(64, d, gs),
            );
            DecoderLayer {
                layer_idx: LayerIdx::new(idx),
                plan: make_plan(idx),
                input_layernorm: RmsNorm::unity(d),
                post_self_attn_layernorm: None,
                attention: AttentionModule::Gqa(gqa),
                post_attention_layernorm: RmsNorm::unity(d),
                post_feedforward_layernorm: None,
                mlp: MlpModule::Dense(Box::new(mlp)),
                prerouter: None,
            }
        };
        let make_ext_layer = |kv_shared_from: Option<usize>| Gemma4LayerExt {
            pre_feedforward_layernorm: RmsNorm::unity(d),
            post_feedforward_layernorm: RmsNorm::unity(d),
            kv_shared_from,
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            layer_scalar: Some(1.0),
        };
        let model = Arc::new(
            Model::new(
                dev,
                cfg,
                vec![make_plan(0), make_plan(1)],
                QuantLinear::zeros_with_group_size(d, v, gs),
                vec![make_layer(0), make_layer(1)],
                RmsNorm::unity(d),
                QuantLinear::zeros_with_group_size(d, v, gs),
            )
            .with_gemma4_ext(Gemma4ModelExt {
                embed_scale: 1.0,
                final_logit_softcap: None,
                per_layer_embed: None,
                layers: vec![make_ext_layer(None), make_ext_layer(Some(0))],
            }),
        );
        let policy = crate::stream_init::derive_policy_for_model(
            &model,
            MemoryPressure::Normal,
            &MemoryConfig::default(),
        )
        .expect("derive policy");

        let r0 = LayerRange {
            start: 0,
            end: 1,
            device: 0,
        };
        let r1 = LayerRange {
            start: 1,
            end: 2,
            device: 1,
        };
        let exec0: Arc<dyn LayerRangeExecutor> = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&model), r0, policy.clone())
                .expect("shard 0 executor"),
        );
        let exec1: Arc<dyn LayerRangeExecutor> = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&model), r1, policy)
                .expect("shard 1 executor with cross-shard donor layer 0"),
        );
        let plan = DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges: vec![r0, r1],
            embed_device: 0,
            head_device: 1,
        };
        let mut pipeline = LayerRangePipeline::new(Arc::clone(&model), plan, vec![exec0, exec1])
            .expect("2-shard Gemma-4 pipeline");
        let mut logits = vec![0.0_f32; v];
        let stages = pipeline
            .forward(&[1, 2], &mut logits)
            .expect("cross-shard shared-KV forward should succeed");
        assert_ne!(stages.len(), 0);
        assert!(logits.iter().all(|x| x.is_finite()));
    }
}
