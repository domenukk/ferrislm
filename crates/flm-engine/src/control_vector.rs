//! Control vectors (Representation Engineering / Activation Steering, `L145.D.1`,
//! `docs/design/llama_cpp_parity_ecosystem.md` §6.1, §6.3).
//!
//! Loads GGUF (`direction.<l>` tensors) and `SafeTensors` (`direction.<l>` tensors) control-vector
//! files, scales and sums multiple vectors into a single `[num_layers, hidden_size]` `f32` buffer
//! (zero-filled outside `control_vector_layers = [start, end]`), uploads once to device memory,
//! and applies `s * v_l` after layer `l` as the optional bias operand of the fused
//! [`flm_ops::kernels::norm::add_rmsnorm`] epilogue at zero extra kernel dispatches.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use flm_common::{DType, Error, Result};
use flm_model::{
    AttentionModule, MlpModule,
    model::{LayerState, Model, ModelState},
    modules::norm::RmsNorm,
};
use flm_safetensors::{GGUF_MAGIC, GgufMappedStore, GgufTensorType, SafeTensors};
use gpu_compute::{ComputeDevice, TypedBuffer};

use crate::{Engine, SessionState};

/// Canonical tensor name prefix for per-layer control vectors (`direction.<l>`).
pub const DIRECTION_TENSOR_PREFIX: &str = "direction.";

/// Default linear scale applied when `--control-vector <PATH>` is specified without a scale.
pub const DEFAULT_CONTROL_VECTOR_SCALE: f32 = 1.0;

/// Layer epilogue offset (`0` applies `direction.<l>` immediately after layer `l`).
const LAYER_EPILOGUE_SHIFT: usize = 0;

/// Specification of a single control-vector file and its linear scale `s`.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlVectorSpec {
    /// Path to the `.gguf` or `.safetensors` control-vector file.
    pub path: PathBuf,
    /// Linear scaling factor `s` applied to every `direction.<l>` tensor in `path`.
    pub scale: f32,
}

impl ControlVectorSpec {
    /// Construct a scaled control-vector specification `(path, scale)`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, scale: f32) -> Self {
        Self {
            path: path.into(),
            scale,
        }
    }

    /// Construct an unscaled (`scale = 1.0`) control-vector specification.
    #[must_use]
    pub fn unscaled(path: impl Into<PathBuf>) -> Self {
        Self::new(path, DEFAULT_CONTROL_VECTOR_SCALE)
    }

    /// Convert from a [`flm_config::ControlVectorEntryConfig`].
    #[must_use]
    pub fn from_config_entry(entry: &flm_config::ControlVectorEntryConfig) -> Self {
        Self::new(&entry.path, entry.scale)
    }

    /// Parse a single-token `<PATH>:<SCALE>` or `<PATH>=<SCALE>` specification.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the string does not contain a valid path and finite `f32` scale.
    pub fn parse_scaled_token(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let split_pos = trimmed.rfind(':').or_else(|| trimmed.rfind('='));
        let Some(idx) = split_pos else {
            return Err(Error::Config(format!(
                "invalid --control-vector-scaled value '{raw}': expected <PATH>:<SCALE> or <PATH> <SCALE>"
            )));
        };
        let path_part = trimmed[..idx].trim();
        let scale_part = trimmed[idx + 1..].trim();
        if path_part.is_empty() {
            return Err(Error::Config(format!(
                "invalid --control-vector-scaled value '{raw}': path cannot be empty"
            )));
        }
        let scale = scale_part.parse::<f32>().map_err(|e| {
            Error::Config(format!(
                "invalid scale '{scale_part}' in --control-vector-scaled '{raw}': {e}"
            ))
        })?;
        if !scale.is_finite() {
            return Err(Error::Config(format!(
                "--control-vector-scaled scale must be finite, got {scale}"
            )));
        }
        Ok(Self::new(path_part, scale))
    }
}

/// Inclusive decoder layer range `[start, end]` (`start <= l <= end`) for control-vector application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlVectorLayerRange {
    /// First decoder layer index (inclusive, 0-based).
    pub start: usize,
    /// Last decoder layer index (inclusive, 0-based).
    pub end: usize,
}

impl ControlVectorLayerRange {
    /// Create a validated inclusive layer range `[start, end]`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `start > end`.
    pub fn new(start: usize, end: usize) -> Result<Self> {
        if start > end {
            return Err(Error::Config(format!(
                "invalid control_vector_layers range [{start}, {end}]: start ({start}) must be <= end ({end})"
            )));
        }
        Ok(Self { start, end })
    }

    /// Create a validated inclusive layer range from a `[start, end]` pair.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `pair[0] > pair[1]`.
    pub fn from_pair(pair: [usize; 2]) -> Result<Self> {
        Self::new(pair[0], pair[1])
    }

    /// Returns `true` when `layer_idx` lies within `[self.start, self.end]`.
    #[must_use]
    pub const fn contains(&self, layer_idx: usize) -> bool {
        layer_idx >= self.start && layer_idx <= self.end
    }
}

/// Pre-summed `[num_layers, hidden_size]` `f32` control-vector buffer (`L145.D.1`,
/// `docs/design/llama_cpp_parity_ecosystem.md` §6.3).
#[derive(Debug, Clone)]
pub struct ControlVectorBuffer {
    num_layers: usize,
    hidden_size: usize,
    layer_range: Option<ControlVectorLayerRange>,
    data: Vec<f32>,
    active_layers: Vec<bool>,
    device_buffer: Option<TypedBuffer<f32>>,
    layer_offset_shift: usize,
}

impl ControlVectorBuffer {
    /// Create a zero-initialized `[num_layers, hidden_size]` control-vector buffer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `num_layers == 0`, `hidden_size == 0`, or their product overflows.
    pub fn empty(
        num_layers: usize,
        hidden_size: usize,
        layer_range: Option<ControlVectorLayerRange>,
    ) -> Result<Self> {
        if num_layers == 0 || hidden_size == 0 {
            return Err(Error::InvalidShape(format!(
                "ControlVectorBuffer requires non-zero dimensions, got num_layers={num_layers}, hidden_size={hidden_size}"
            )));
        }
        let total = num_layers.checked_mul(hidden_size).ok_or_else(|| {
            Error::InvalidShape("ControlVectorBuffer dimension product overflow".to_owned())
        })?;
        Ok(Self {
            num_layers,
            hidden_size,
            layer_range,
            data: vec![0.0f32; total],
            active_layers: vec![false; num_layers],
            device_buffer: None,
            layer_offset_shift: LAYER_EPILOGUE_SHIFT,
        })
    }

    /// Load, scale, and sum multiple control-vector files (`GGUF` or `SafeTensors`) into a single
    /// `[num_layers, hidden_size]` `f32` buffer.
    ///
    /// # Errors
    /// Returns [`Error`] if any file cannot be read, contains no `direction.<l>` tensors, or has a
    /// tensor whose dimension does not match `hidden_size`.
    pub fn load(
        specs: &[ControlVectorSpec],
        num_layers: usize,
        hidden_size: usize,
        layer_range: Option<ControlVectorLayerRange>,
    ) -> Result<Self> {
        let mut buf = Self::empty(num_layers, hidden_size, layer_range)?;
        for spec in specs {
            buf.add_file(&spec.path, spec.scale)?;
        }
        Ok(buf)
    }

    /// Load, scale, and sum multiple control-vector files and upload the resulting `[num_layers, hidden_size]`
    /// buffer once to `device` (`docs/design/llama_cpp_parity_ecosystem.md` §6.3).
    ///
    /// # Errors
    /// Returns [`Error`] if loading or device buffer upload fails.
    pub fn load_with_device(
        device: &dyn ComputeDevice,
        specs: &[ControlVectorSpec],
        num_layers: usize,
        hidden_size: usize,
        layer_range: Option<ControlVectorLayerRange>,
    ) -> Result<Self> {
        let mut buf = Self::load(specs, num_layers, hidden_size, layer_range)?;
        let _dev_buf = buf.upload_to_device(device)?;
        Ok(buf)
    }

    /// Build a [`ControlVectorBuffer`] from in-memory `(bytes, scale)` control-vector archives.
    ///
    /// # Errors
    /// Returns [`Error`] if any archive is malformed, lacks `direction.<l>` tensors, or mismatches `hidden_size`.
    pub fn from_bytes_scaled(
        sources: &[(&[u8], f32)],
        num_layers: usize,
        hidden_size: usize,
        layer_range: Option<ControlVectorLayerRange>,
    ) -> Result<Self> {
        let mut buf = Self::empty(num_layers, hidden_size, layer_range)?;
        for (idx, &(bytes, scale)) in sources.iter().enumerate() {
            let label = format!("memory_source[{idx}]");
            buf.add_bytes(bytes, scale, &label)?;
        }
        Ok(buf)
    }

    /// Build a [`ControlVectorBuffer`] from [`flm_config::AdaptersConfig`], returning `Ok(None)` when
    /// `config.control_vectors` is empty.
    ///
    /// # Errors
    /// Returns [`Error`] if validation or file loading fails.
    pub fn from_adapters_config(
        config: &flm_config::AdaptersConfig,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Option<Self>> {
        config
            .validate()
            .map_err(|e| Error::Config(e.to_string()))?;
        if config.control_vectors.is_empty() {
            return Ok(None);
        }
        let layer_range = match config.control_vector_layers {
            Some(pair) => Some(ControlVectorLayerRange::from_pair(pair)?),
            None => None,
        };
        let specs: Vec<ControlVectorSpec> = config
            .control_vectors
            .iter()
            .map(ControlVectorSpec::from_config_entry)
            .collect();
        Self::load(&specs, num_layers, hidden_size, layer_range).map(Some)
    }

    /// Load and accumulate a single control-vector file (`GGUF` or `SafeTensors`) scaled by `scale`.
    ///
    /// # Errors
    /// Returns [`Error`] if the file cannot be read, has no `direction.<l>` tensors, or mismatches `hidden_size`.
    pub fn add_file(&mut self, path: impl AsRef<Path>, scale: f32) -> Result<()> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref).map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "failed to read control vector file '{}': {e}",
                    path_ref.display()
                ),
            ))
        })?;
        self.add_bytes(&bytes, scale, &path_ref.display().to_string())
    }

    /// Parse and accumulate a single control-vector archive (`GGUF` or `SafeTensors`) from `bytes`.
    ///
    /// # Errors
    /// Returns [`Error`] if the archive is invalid, contains no `direction.<l>` tensors, or mismatches `hidden_size`.
    pub fn add_bytes(&mut self, bytes: &[u8], scale: f32, source_label: &str) -> Result<()> {
        if !scale.is_finite() {
            return Err(Error::Config(format!(
                "control vector scale for '{source_label}' must be finite, got {scale}"
            )));
        }
        if bytes.starts_with(GGUF_MAGIC) {
            self.add_gguf_bytes(bytes, scale, source_label)
        } else {
            self.add_safetensors_bytes(bytes, scale, source_label)
        }
    }

    fn add_gguf_bytes(&mut self, bytes: &[u8], scale: f32, source_label: &str) -> Result<()> {
        let store = GgufMappedStore::from_vec(bytes.to_vec())?;
        let mut matched_tensors = 0usize;
        for (name, desc) in store.tensors() {
            let Some(layer_str) = name.strip_prefix(DIRECTION_TENSOR_PREFIX) else {
                continue;
            };
            let layer_idx = parse_direction_layer_index(layer_str, name, source_label)?;
            let numel =
                validate_tensor_dimensions(&desc.dimensions, self.hidden_size, name, source_label)?;
            if layer_idx >= self.num_layers {
                return Err(Error::InvalidShape(format!(
                    "control vector tensor '{name}' in '{source_label}' targets layer {layer_idx}, but model has {} layers",
                    self.num_layers
                )));
            }
            let raw_bytes = store.tensor_bytes(name)?;
            let decoded = decode_gguf_tensor_to_f32(raw_bytes, desc.ggml_type, numel, name)?;
            self.accumulate_layer_direction(layer_idx, &decoded, scale);
            matched_tensors += 1;
        }
        if matched_tensors == 0 {
            return Err(Error::Tensor(format!(
                "GGUF control vector '{source_label}' contains no '{DIRECTION_TENSOR_PREFIX}<l>' tensors"
            )));
        }
        Ok(())
    }

    fn add_safetensors_bytes(
        &mut self,
        bytes: &[u8],
        scale: f32,
        source_label: &str,
    ) -> Result<()> {
        let st = SafeTensors::from_bytes(bytes)?;
        let mut matched_tensors = 0usize;
        for (name, desc) in st.tensors() {
            let Some(layer_str) = name.strip_prefix(DIRECTION_TENSOR_PREFIX) else {
                continue;
            };
            let layer_idx = parse_direction_layer_index(layer_str, name, source_label)?;
            let mut dims_u64 = Vec::with_capacity(desc.shape.len());
            for &d in desc.shape.as_slice() {
                let d_u64 = u64::try_from(d).map_err(|e| {
                    Error::InvalidShape(format!(
                        "control vector tensor '{name}' in '{source_label}' dimension overflow: {e}"
                    ))
                })?;
                dims_u64.push(d_u64);
            }
            let numel =
                validate_tensor_dimensions(&dims_u64, self.hidden_size, name, source_label)?;
            if layer_idx >= self.num_layers {
                return Err(Error::InvalidShape(format!(
                    "control vector tensor '{name}' in '{source_label}' targets layer {layer_idx}, but model has {} layers",
                    self.num_layers
                )));
            }
            let raw_bytes = st.bytes(name)?;
            let decoded = decode_safetensors_to_f32(raw_bytes, desc.dtype, numel, name)?;
            self.accumulate_layer_direction(layer_idx, &decoded, scale);
            matched_tensors += 1;
        }
        if matched_tensors == 0 {
            return Err(Error::Tensor(format!(
                "SafeTensors control vector '{source_label}' contains no '{DIRECTION_TENSOR_PREFIX}<l>' tensors"
            )));
        }
        Ok(())
    }

    fn accumulate_layer_direction(&mut self, layer_idx: usize, values: &[f32], scale: f32) {
        let within_range = self
            .layer_range
            .is_none_or(|range| range.contains(layer_idx));
        if !within_range {
            return;
        }
        let start = layer_idx * self.hidden_size;
        let end = start + self.hidden_size;
        if let Some(dst) = self.data.get_mut(start..end) {
            for (d, &v) in dst.iter_mut().zip(values.iter()) {
                *d += scale * v;
            }
            if let Some(active) = self.active_layers.get_mut(layer_idx) {
                *active = true;
            }
        }
    }

    /// Upload the pre-summed `[num_layers, hidden_size]` `f32` buffer to `device` once (`L145.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if buffer allocation or upload fails.
    pub fn upload_to_device(&mut self, device: &dyn ComputeDevice) -> Result<&TypedBuffer<f32>> {
        let buf = TypedBuffer::<f32>::storage_from(device, &self.data).map_err(|e| {
            Error::Compute(format!(
                "failed to upload control vector device buffer: {e}"
            ))
        })?;
        self.device_buffer = Some(buf);
        self.device_buffer.as_ref().ok_or_else(|| {
            Error::Compute("control vector device buffer missing after upload".to_owned())
        })
    }

    /// Borrow the uploaded device buffer, if [`Self::upload_to_device`] was called.
    #[must_use]
    pub const fn device_buffer(&self) -> Option<&TypedBuffer<f32>> {
        self.device_buffer.as_ref()
    }

    /// Number of decoder layers in the buffer (`num_layers`).
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Model hidden dimension (`hidden_size`).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Optional inclusive layer range `[start, end]` restricting control-vector application.
    #[must_use]
    pub const fn layer_range(&self) -> Option<ControlVectorLayerRange> {
        self.layer_range
    }

    /// Contiguous `[num_layers * hidden_size]` slice of pre-summed control vectors (zero-filled outside `[start, end]`).
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Return the `[hidden_size]` slice for `layer_idx` (even if zero-filled).
    #[must_use]
    pub fn layer_slice(&self, layer_idx: usize) -> Option<&[f32]> {
        if layer_idx >= self.num_layers {
            return None;
        }
        let start = layer_idx * self.hidden_size;
        self.data.get(start..start + self.hidden_size)
    }

    /// Return `true` if `layer_idx` is within `layer_range` and has a loaded direction tensor.
    #[must_use]
    pub fn is_layer_active(&self, layer_idx: usize) -> bool {
        matches!(self.active_layers.get(layer_idx), Some(true))
    }

    /// Return the `[hidden_size]` control-vector bias operand to add in the epilogue after `layer_idx`,
    /// or `None` when `layer_idx` is outside `control_vector_layers`, has no loaded direction, or is all zeros.
    #[must_use]
    pub fn layer_vector(&self, layer_idx: usize) -> Option<&[f32]> {
        let source_layer = layer_idx.checked_sub(self.layer_offset_shift)?;
        if !self.is_layer_active(source_layer) {
            return None;
        }
        let slice = self.layer_slice(source_layer)?;
        if slice.iter().all(|&x| x == 0.0) {
            return None;
        }
        Some(slice)
    }
}

fn parse_direction_layer_index(
    layer_str: &str,
    tensor_name: &str,
    source_label: &str,
) -> Result<usize> {
    layer_str.parse::<usize>().map_err(|e| {
        Error::Tensor(format!(
            "invalid layer index in control vector tensor '{tensor_name}' ('{source_label}'): {e}"
        ))
    })
}

fn validate_tensor_dimensions(
    dimensions: &[u64],
    expected_hidden_size: usize,
    tensor_name: &str,
    source_label: &str,
) -> Result<usize> {
    if dimensions.is_empty() {
        return Err(Error::InvalidShape(format!(
            "control vector tensor '{tensor_name}' in '{source_label}' has empty dimensions"
        )));
    }
    let mut numel = 1usize;
    let mut non_unit_dims = 0usize;
    for &d in dimensions {
        let d_usize = usize::try_from(d).map_err(|e| {
            Error::InvalidShape(format!(
                "control vector tensor '{tensor_name}' dimension overflow: {e}"
            ))
        })?;
        if d_usize > 1 {
            non_unit_dims += 1;
        }
        numel = numel.checked_mul(d_usize).ok_or_else(|| {
            Error::InvalidShape(format!(
                "control vector tensor '{tensor_name}' element count overflow"
            ))
        })?;
    }
    if non_unit_dims > 1 || numel != expected_hidden_size {
        return Err(Error::InvalidShape(format!(
            "control vector tensor '{tensor_name}' in '{source_label}' has shape {dimensions:?} (numel={numel}), expected 1-D hidden_size={expected_hidden_size}"
        )));
    }
    Ok(numel)
}

fn decode_gguf_tensor_to_f32(
    raw: &[u8],
    ggml_type: GgufTensorType,
    numel: usize,
    tensor_name: &str,
) -> Result<Vec<f32>> {
    match ggml_type {
        GgufTensorType::F32 => decode_f32_le(raw, numel, tensor_name),
        GgufTensorType::F16 => decode_f16_le(raw, numel, tensor_name),
        GgufTensorType::BF16 => decode_bf16_le(raw, numel, tensor_name),
        other => Err(Error::Tensor(format!(
            "unsupported GGUF tensor type {other:?} for control vector '{tensor_name}' (expected F32, F16, or BF16)"
        ))),
    }
}

fn decode_safetensors_to_f32(
    raw: &[u8],
    dtype: DType,
    numel: usize,
    tensor_name: &str,
) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => decode_f32_le(raw, numel, tensor_name),
        DType::F16 => decode_f16_le(raw, numel, tensor_name),
        DType::BF16 => decode_bf16_le(raw, numel, tensor_name),
        other => Err(Error::Tensor(format!(
            "unsupported SafeTensors dtype {other:?} for control vector '{tensor_name}' (expected F32, F16, or BF16)"
        ))),
    }
}

fn decode_f32_le(raw: &[u8], numel: usize, tensor_name: &str) -> Result<Vec<f32>> {
    let expected_bytes = numel.saturating_mul(4);
    if raw.len() != expected_bytes {
        return Err(Error::Tensor(format!(
            "control vector tensor '{tensor_name}' byte length {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn decode_f16_le(raw: &[u8], numel: usize, tensor_name: &str) -> Result<Vec<f32>> {
    let expected_bytes = numel.saturating_mul(2);
    if raw.len() != expected_bytes {
        return Err(Error::Tensor(format!(
            "control vector tensor '{tensor_name}' byte length {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for &chunk in raw.as_chunks::<2>().0 {
        out.push(half::f16::from_le_bytes(chunk).to_f32());
    }
    Ok(out)
}

fn decode_bf16_le(raw: &[u8], numel: usize, tensor_name: &str) -> Result<Vec<f32>> {
    let expected_bytes = numel.saturating_mul(2);
    if raw.len() != expected_bytes {
        return Err(Error::Tensor(format!(
            "control vector tensor '{tensor_name}' byte length {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(numel);
    for &chunk in raw.as_chunks::<2>().0 {
        out.push(half::bf16::from_le_bytes(chunk).to_f32());
    }
    Ok(out)
}

/// Execute the fused layer epilogue (`h[i] += mlp_out[i] + cv_l[i]`; `norm_out = next_norm(h)`)
/// via [`flm_ops::kernels::norm::add_rmsnorm`] (`L145.D.1`, `docs/design/llama_cpp_parity_ecosystem.md` §6.3).
pub fn apply_layer_epilogue_add_rmsnorm(
    residual_batch: &mut [f32],
    mlp_out_batch: &[f32],
    control_vector: Option<&[f32]>,
    next_norm: &RmsNorm,
    norm_out_batch: &mut [f32],
) {
    if next_norm.has_lowrank_gate() && next_norm.dim > 0 {
        let num_tokens = residual_batch.len().div_euclid(next_norm.dim);
        for (dst, &src) in residual_batch.iter_mut().zip(mlp_out_batch.iter()) {
            *dst += src;
        }
        if let Some(cv) = control_vector {
            for tok in residual_batch.chunks_exact_mut(next_norm.dim) {
                for (dst, &c) in tok.iter_mut().zip(cv.iter()) {
                    *dst += c;
                }
            }
        }
        next_norm.forward_batch(residual_batch, num_tokens, norm_out_batch);
        return;
    }
    flm_ops::kernels::norm::add_rmsnorm(
        residual_batch,
        mlp_out_batch,
        control_vector,
        &next_norm.weight,
        next_norm.eps,
        norm_out_batch,
    );
}

/// Apply the post-MLP fused `add_rmsnorm` epilogue (including optional per-layer control vector and Trap T1 guard)
/// onto `state.model_state` during batched chunked prefill (`L145.D.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if scratch buffers are undersized.
pub(crate) fn apply_chunk_post_mlp_epilogue(
    model: &Model,
    layer_idx: usize,
    num_tokens: usize,
    state: &mut SessionState,
    total_elems: usize,
) -> Result<()> {
    let active_cv = active_control_vectors(model, state);
    let cv_l = active_cv
        .as_deref()
        .and_then(|cv| cv.layer_vector(layer_idx));
    let next_norm: &RmsNorm = model
        .layers
        .get(layer_idx + 1)
        .map_or(&model.norm, |l| &l.input_layernorm);
    let hidden_dim = model.config.hidden_size;
    let ModelState {
        ref mut h,
        ref mut h_norm,
        ref mut h_mlp,
        ..
    } = state.model_state;
    let invalid_scratch = |msg: &str| Error::InvalidShape(msg.to_owned());
    let h_batch = h
        .get_mut(..total_elems)
        .ok_or_else(|| invalid_scratch("scratch h too small"))?;
    let h_norm_batch = h_norm
        .get_mut(..total_elems)
        .ok_or_else(|| invalid_scratch("scratch h_norm too small"))?;
    let h_mlp_batch = h_mlp
        .get(..total_elems)
        .ok_or_else(|| invalid_scratch("scratch h_mlp too small"))?;

    apply_layer_epilogue_add_rmsnorm(h_batch, h_mlp_batch, cv_l, next_norm, h_norm_batch);
    for h_tok in h_batch.chunks_exact_mut(hidden_dim) {
        Model::apply_t1_guard_bound(h_tok, &model.clip_guard_counter, model.hidden_clip);
    }
    if model.hidden_clip.is_some() {
        next_norm.forward_batch(h_batch, num_tokens, h_norm_batch);
    }
    Ok(())
}

/// Evaluate `model` across `tokens` with optional per-layer [`ControlVectorBuffer`] steering,
/// applying `s * v_l` after layer `l` via the fused [`flm_ops::kernels::norm::add_rmsnorm`] epilogue.
///
/// # Errors
/// Returns [`Error`] if `tokens` is empty, `out_logits` length mismatches `vocab_size`, or layer state disagrees.
pub fn forward_with_control_vectors(
    model: &Model,
    tokens: &[u32],
    state: &mut ModelState,
    out_logits: Option<&mut [f32]>,
    control_vectors: Option<&ControlVectorBuffer>,
) -> Result<()> {
    forward_with_control_vectors_impl(model, tokens, state, out_logits, control_vectors, None)
}

/// Evaluate `model` across `tokens` with optional per-layer [`ControlVectorBuffer`] steering.
///
/// Returns the post-epilogue residual activation `[num_tokens * hidden_size]` after each layer `0..num_layers`.
///
/// # Errors
/// Returns [`Error`] if `tokens` is empty, `out_logits` length mismatches `vocab_size`, or layer state disagrees.
pub fn forward_with_control_vectors_and_layer_residuals(
    model: &Model,
    tokens: &[u32],
    state: &mut ModelState,
    out_logits: Option<&mut [f32]>,
    control_vectors: Option<&ControlVectorBuffer>,
) -> Result<Vec<Vec<f32>>> {
    let mut residuals = Vec::with_capacity(model.layers.len());
    forward_with_control_vectors_impl(
        model,
        tokens,
        state,
        out_logits,
        control_vectors,
        Some(&mut residuals),
    )?;
    Ok(residuals)
}

fn validate_control_vector_forward_inputs(
    model: &Model,
    tokens: &[u32],
    out_logits: Option<&[f32]>,
    control_vectors: Option<&ControlVectorBuffer>,
) -> Result<()> {
    if tokens.is_empty() {
        return Err(Error::Config("forward called with no tokens".to_owned()));
    }
    if let Some(logits) = out_logits
        && logits.len() != model.config.vocab_size
    {
        return Err(Error::InvalidShape(format!(
            "logit buffer holds {} elements but vocab_size is {}",
            logits.len(),
            model.config.vocab_size
        )));
    }
    if let Some(cv) = control_vectors {
        if cv.hidden_size() != model.config.hidden_size {
            return Err(Error::InvalidShape(format!(
                "control vector hidden_size ({}) != model hidden_size ({})",
                cv.hidden_size(),
                model.config.hidden_size
            )));
        }
        if cv.num_layers() != model.layers.len() {
            return Err(Error::InvalidShape(format!(
                "control vector num_layers ({}) != model num_layers ({})",
                cv.num_layers(),
                model.layers.len()
            )));
        }
    }
    Ok(())
}

#[inline]
fn scale_slice_if_some(buf: &mut [f32], scale: Option<f32>) {
    if let Some(s) = scale {
        for val in buf.iter_mut() {
            *val *= s;
        }
    }
}

fn gather_and_scale_cv_embeddings(
    model: &Model,
    tokens: &[u32],
    state: &mut ModelState,
    total_elems: usize,
) -> Result<()> {
    let h_batch = state
        .h
        .get_mut(..total_elems)
        .ok_or_else(|| Error::InvalidShape("scratch h too small".to_owned()))?;
    model.word_embeddings.embed_gather(tokens, None, h_batch)?;
    let embed_scale = model
        .gemma4_ext
        .as_deref()
        .map(|ext| ext.embed_scale)
        .or_else(|| model.embedding_multiplier());
    scale_slice_if_some(h_batch, embed_scale);
    Ok(())
}

fn forward_with_control_vectors_impl(
    model: &Model,
    tokens: &[u32],
    state: &mut ModelState,
    out_logits: Option<&mut [f32]>,
    control_vectors: Option<&ControlVectorBuffer>,
    mut layer_residuals_out: Option<&mut Vec<Vec<f32>>>,
) -> Result<()> {
    validate_control_vector_forward_inputs(model, tokens, out_logits.as_deref(), control_vectors)?;

    let hidden_dim = model.config.hidden_size;
    let num_tokens = tokens.len();
    let total_elems = num_tokens.saturating_mul(hidden_dim);
    state.ensure_scratch_capacity(total_elems);

    let invalid_scratch = |name: &str| Error::InvalidShape(format!("scratch {name} too small"));
    gather_and_scale_cv_embeddings(model, tokens, state, total_elems)?;
    let residual_mult = model.residual_multiplier();

    let num_layers = model.layers.len();
    if let Some(first_layer) = model.layers.first() {
        let h_batch = state
            .h
            .get(..total_elems)
            .ok_or_else(|| invalid_scratch("h"))?;
        let h_norm_batch = state
            .h_norm
            .get_mut(..total_elems)
            .ok_or_else(|| invalid_scratch("h_norm"))?;
        first_layer
            .input_layernorm
            .forward_batch(h_batch, num_tokens, h_norm_batch);
    }

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let next_norm: &RmsNorm = if let Some(next_layer) = model.layers.get(layer_idx + 1) {
            &next_layer.input_layernorm
        } else {
            &model.norm
        };
        let cv_l = control_vectors.and_then(|cv| cv.layer_vector(layer_idx));

        {
            let ModelState {
                ref mut layers,
                ref mut prev_topk,
                ref mut prev_prev_topk,
                ref mut topk_recycle_pool,
                ref mut layer_m_in,
                ref mut h,
                ref mut h_norm,
                ref mut h_attn,
                ref mut m_in,
                ref mut h_mlp,
                ..
            } = *state;

            let h_batch = h
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("h"))?;
            let h_norm_batch = h_norm
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("h_norm"))?;
            let h_attn_batch = h_attn
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("h_attn"))?;
            let m_in_batch = m_in
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("m_in"))?;
            let h_mlp_batch = h_mlp
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("h_mlp"))?;

            let layer_state = layers.get_mut(layer_idx).ok_or_else(|| {
                Error::Config(format!("layer {layer_idx}: missing execution state"))
            })?;

            match (&layer.attention, layer_state) {
                (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
                    gqa.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch)?;
                }
                (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                    mla.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch);
                }
                (
                    AttentionModule::Kda(kda),
                    LayerState::Kda {
                        conv_q,
                        conv_k,
                        conv_v,
                        ssm,
                    },
                ) => {
                    kda.forward_batch(
                        h_norm_batch,
                        num_tokens,
                        (conv_q, conv_k, conv_v),
                        ssm,
                        h_attn_batch,
                    );
                }
                (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
                    mamba.ensure_layer_weights(weights);
                    flm_model::modules::RecurrentLayerState::step_chunk(
                        mamba.as_mut(),
                        h_norm_batch,
                        num_tokens,
                        h_attn_batch,
                    )?;
                }
                (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
                    rwkv.ensure_layer_weights(weights);
                    flm_model::modules::RecurrentLayerState::step_chunk(
                        rwkv.as_mut(),
                        h_norm_batch,
                        num_tokens,
                        h_attn_batch,
                    )?;
                }
                _ => {
                    return Err(Error::Config(format!(
                        "layer {layer_idx}: attention module and execution state disagree"
                    )));
                }
            }
            layer.apply_post_self_attn_norm_batch_inplace(h_attn_batch, num_tokens);
            if let Some(res_mult) = residual_mult {
                for val in h_attn_batch.iter_mut() {
                    *val *= res_mult;
                }
            }

            // Fused post-attention residual add + post_attention_layernorm
            apply_layer_epilogue_add_rmsnorm(
                h_batch,
                h_attn_batch,
                None,
                &layer.post_attention_layernorm,
                m_in_batch,
            );

            flm_model::model::record_cpu_layer_moe_routing(
                &layer.mlp,
                layer_idx,
                m_in_batch,
                (num_tokens, hidden_dim),
                (layer_m_in, topk_recycle_pool),
                prev_topk,
                prev_prev_topk,
            );

            match &layer.mlp {
                MlpModule::Dense(dense) => {
                    dense.forward_batch(m_in_batch, num_tokens, h_mlp_batch);
                }
                MlpModule::Moe(moe) => {
                    moe.forward_batch(m_in_batch, num_tokens, h_mlp_batch);
                }
            }
            layer.apply_post_feedforward_norm_batch_inplace(h_mlp_batch, num_tokens);
            scale_slice_if_some(h_mlp_batch, residual_mult);

            // Fused layer epilogue: h += h_mlp + s * v_l and h_norm = next_norm(h) in a single pass
            apply_layer_epilogue_add_rmsnorm(h_batch, h_mlp_batch, cv_l, next_norm, h_norm_batch);

            if model.hidden_clip.is_some() {
                for h_tok in h_batch.chunks_exact_mut(hidden_dim) {
                    Model::apply_t1_guard_bound(
                        h_tok,
                        &model.clip_guard_counter,
                        model.hidden_clip,
                    );
                }
                next_norm.forward_batch(h_batch, num_tokens, h_norm_batch);
            }

            if let Some(ref mut out_vec) = layer_residuals_out {
                out_vec.push(h_batch.to_vec());
            }
        }
    }

    let last_tok_range = (num_tokens - 1) * hidden_dim..num_tokens * hidden_dim;
    if num_layers == 0 {
        let h_batch = state
            .h
            .get(..total_elems)
            .ok_or_else(|| invalid_scratch("h"))?;
        let h_norm_batch = state
            .h_norm
            .get_mut(..total_elems)
            .ok_or_else(|| invalid_scratch("h_norm"))?;
        model.norm.forward_batch(h_batch, num_tokens, h_norm_batch);
    }

    if let Some(last_tok_h) = state.h.get(last_tok_range.clone())
        && let Some(last_hidden) = state.last_hidden.get_mut(..hidden_dim)
    {
        last_hidden.copy_from_slice(last_tok_h);
        if num_tokens > 1 {
            state.h.copy_within(last_tok_range.clone(), 0);
        }
    }

    if let Some(logits) = out_logits {
        let last_normed = state
            .h_norm
            .get(last_tok_range)
            .ok_or_else(|| invalid_scratch("h_norm"))?;
        let final_normed = state
            .final_normed
            .get_mut(..hidden_dim)
            .ok_or_else(|| invalid_scratch("final_normed"))?;
        final_normed.copy_from_slice(last_normed);
        model.project_final_head(final_normed, logits);
    }
    Ok(())
}

static MODEL_CONTROL_VECTORS: RwLock<Option<HashMap<usize, Arc<ControlVectorBuffer>>>> =
    RwLock::new(None);
static SESSION_CONTROL_VECTORS: RwLock<Option<HashMap<u64, Arc<ControlVectorBuffer>>>> =
    RwLock::new(None);

fn model_registry_key(model: &Model) -> usize {
    std::ptr::from_ref::<Model>(model) as usize
}

/// Retrieve the active [`ControlVectorBuffer`] for `state` or `model`, if configured (`L145.D.1`).
#[must_use]
pub fn active_control_vectors(
    model: &Model,
    state: &SessionState,
) -> Option<Arc<ControlVectorBuffer>> {
    if let Some(session_cv) = state.control_vectors() {
        return Some(session_cv);
    }
    let key = model_registry_key(model);
    let guard = match MODEL_CONTROL_VECTORS.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.as_ref().and_then(|map| map.get(&key).cloned())
}

impl SessionState {
    /// Attach or clear a per-session [`ControlVectorBuffer`] (`L145.D.1`).
    pub fn set_control_vectors(&mut self, control_vectors: Option<Arc<ControlVectorBuffer>>) {
        let mut guard = match SESSION_CONTROL_VECTORS.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(cv) = control_vectors {
            self.force_cpu = true;
            guard
                .get_or_insert_with(HashMap::new)
                .insert(self.session_pin_id, cv);
        } else if let Some(map) = guard.as_mut() {
            map.remove(&self.session_pin_id);
        }
        drop(guard);
    }

    /// Builder method to attach a [`ControlVectorBuffer`] to this session (`L145.D.1`).
    #[must_use]
    pub fn with_control_vectors(mut self, control_vectors: Arc<ControlVectorBuffer>) -> Self {
        self.set_control_vectors(Some(control_vectors));
        self
    }

    /// Return the [`ControlVectorBuffer`] attached to this session, if any (`L145.D.1`).
    #[must_use]
    pub fn control_vectors(&self) -> Option<Arc<ControlVectorBuffer>> {
        let guard = match SESSION_CONTROL_VECTORS.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .as_ref()
            .and_then(|map| map.get(&self.session_pin_id).cloned())
    }

    pub(crate) fn clear_session_control_vectors_entry(session_pin_id: u64) {
        let mut guard = match SESSION_CONTROL_VECTORS.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(map) = guard.as_mut() {
            map.remove(&session_pin_id);
        }
    }
}

impl Engine {
    /// Attach or clear an engine-wide [`ControlVectorBuffer`] (`L145.D.1`).
    pub fn set_control_vectors(&mut self, control_vectors: Option<Arc<ControlVectorBuffer>>) {
        let key = model_registry_key(&self.model);
        let mut guard = match MODEL_CONTROL_VECTORS.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(cv) = control_vectors {
            self.force_cpu = true;
            guard.get_or_insert_with(HashMap::new).insert(key, cv);
        } else if let Some(map) = guard.as_mut() {
            map.remove(&key);
        }
        drop(guard);
    }

    /// Builder method to attach an engine-wide [`ControlVectorBuffer`] (`L145.D.1`).
    #[must_use]
    pub fn with_control_vectors(mut self, control_vectors: Arc<ControlVectorBuffer>) -> Self {
        self.set_control_vectors(Some(control_vectors));
        self
    }

    /// Return the engine-wide [`ControlVectorBuffer`], if configured (`L145.D.1`).
    #[must_use]
    pub fn control_vectors(&self) -> Option<Arc<ControlVectorBuffer>> {
        let key = model_registry_key(&self.model);
        let guard = match MODEL_CONTROL_VECTORS.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.as_ref().and_then(|map| map.get(&key).cloned())
    }

    /// Load, scale, sum, and upload control vectors onto this engine (`L145.D.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if loading or hidden-size validation fails.
    pub fn load_control_vectors(
        &mut self,
        specs: &[ControlVectorSpec],
        layer_range: Option<ControlVectorLayerRange>,
    ) -> Result<Arc<ControlVectorBuffer>> {
        let buf = ControlVectorBuffer::load_with_device(
            self.model.context.as_ref(),
            specs,
            self.model.layers.len(),
            self.model.config.hidden_size,
            layer_range,
        )?;
        let arc = Arc::new(buf);
        self.set_control_vectors(Some(Arc::clone(&arc)));
        Ok(arc)
    }

    /// Apply `[adapters]` configuration (`control_vectors` and `control_vector_layers`) onto this engine (`L145.D.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if any control-vector file fails to load or mismatches `hidden_size`.
    pub fn apply_adapters_config(
        &mut self,
        config: &flm_config::AdaptersConfig,
    ) -> Result<Option<Arc<ControlVectorBuffer>>> {
        config
            .validate()
            .map_err(|e| Error::Config(e.to_string()))?;
        if config.control_vectors.is_empty() {
            return Ok(None);
        }
        let layer_range = match config.control_vector_layers {
            Some(pair) => Some(ControlVectorLayerRange::from_pair(pair)?),
            None => None,
        };
        let specs: Vec<ControlVectorSpec> = config
            .control_vectors
            .iter()
            .map(ControlVectorSpec::from_config_entry)
            .collect();
        let arc = self.load_control_vectors(&specs, layer_range)?;
        Ok(Some(arc))
    }
}
