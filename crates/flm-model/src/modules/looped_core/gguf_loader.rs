//! Strict header inspector and zero-copy lazy `GGUF` tensor reader for
//! `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `Track L198.B-2`).
//!
//! Validates all checkpoint metadata, tensor names, dimensions, `GGML` types (`F32`, `BF16`,
//! `F16`, `Q8_0`, `Q5_K`, `Q4_K`, `Q6_K`, and `NVFP4` = `40`), companion `NVFP4` per-expert
//! `.scale` tensors, and byte bounds without materializing the full multi-gigabyte archive in RAM.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_quant::{
    bf16_bytes_to_f32_slice, dequant_gguf_tensor, dequant_nvfp4_row_scaled, f16_bytes_to_f32_slice,
};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue, GgufTensorDesc, GgufTensorType};

use super::{
    attn_rel::{
        CausalShortConv1d, ShortConvRingState, apply_l2_clip_inplace, rms_norm_no_gamma_inplace,
    },
    gate_recurrence::stable_sigmoid,
    kv_f32::{
        ONE_F32, ONE_F64, ONE_USIZE, ZERO_F32, ZERO_F64, ZERO_USIZE, arg_err, checked_mul,
        shape_err,
    },
    moe::{matvec, rms_norm_weighted, softcapped_swiglu},
};
use crate::arch::inkling::{
    GGUF_ARCH_INKLING2_LOOP, GGUF_KEY_BLOCK_COUNT, GGUF_KEY_GENERAL_ARCHITECTURE,
    GGUF_KEY_HEAD_COUNT, GGUF_KEY_HEAD_COUNT_KV, InklingLoopConfig,
    namer::{
        GGUF_BLK_PREFIX, GGUF_CTRL_TARGET_FFN, GGUF_CTRL_TARGET_K, GGUF_CTRL_TARGET_Q,
        GGUF_CTRL_TARGET_V, GGUF_INKLING_ATTN_GATE, GGUF_INKLING_ATTN_K, GGUF_INKLING_ATTN_K_CONV,
        GGUF_INKLING_ATTN_NORM, GGUF_INKLING_ATTN_OUTPUT, GGUF_INKLING_ATTN_POST_CONV,
        GGUF_INKLING_ATTN_Q, GGUF_INKLING_ATTN_Q_CLIP, GGUF_INKLING_ATTN_REL,
        GGUF_INKLING_ATTN_REL_BIAS, GGUF_INKLING_ATTN_REL_CLIP, GGUF_INKLING_ATTN_RES_QUERY,
        GGUF_INKLING_ATTN_SINK_PROJ, GGUF_INKLING_ATTN_V, GGUF_INKLING_ATTN_V_CONV,
        GGUF_INKLING_CTRL_DOWN, GGUF_INKLING_CTRL_FORGET, GGUF_INKLING_CTRL_GAIN,
        GGUF_INKLING_EXP_PROBS_BIAS, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_INKLING_FFN_GATE_INP,
        GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_INKLING_FFN_NORM, GGUF_INKLING_FFN_POST_CONV,
        GGUF_INKLING_FFN_RES_QUERY, GGUF_INKLING_LOOP_MSG_QUERY, GGUF_INKLING_LOOP_PREFIX,
        GGUF_INKLING_OUTPUT, GGUF_INKLING_OUTPUT_NORM, GGUF_INKLING_OUTPUT_RES_QUERY,
        GGUF_INKLING_TOKEN_EMBD, GGUF_INKLING_TOKEN_EMBD_NORM, GGUF_SUFFIX_SCALE,
        GGUF_SUFFIX_WEIGHT,
    },
};

const GGUF_KEY_SLIDING_WINDOW_PATTERN: &str = "inkling2_loop.attention.sliding_window_pattern";
pub(super) const GGUF_INKLING_ATTN_Q_INP_NORM: &str = "attn_q_inp_norm.weight";
pub(super) const GGUF_INKLING_ATTN_K_INP_NORM: &str = "attn_k_inp_norm.weight";
pub(super) const GGUF_INKLING_ATTN_V_INP_NORM: &str = "attn_v_inp_norm.weight";
pub(super) const GGUF_INKLING_ATTN_K_CONV_PROJ: &str = "attn_k_conv_proj.weight";
pub(super) const GGUF_INKLING_ATTN_V_CONV_PROJ: &str = "attn_v_conv_proj.weight";

pub(super) const LOOP_CTRL_TARGETS: [&str; 4] = [
    GGUF_CTRL_TARGET_Q,
    GGUF_CTRL_TARGET_K,
    GGUF_CTRL_TARGET_V,
    GGUF_CTRL_TARGET_FFN,
];
const GLOBAL_ATTN_RES_STREAM_COUNT: usize = 3;
const LOOP_MSG_QUERY_COUNT: usize = 4;
const TWO_USIZE: usize = 2;
const THREE_USIZE: usize = 3;
const F32_BYTES: usize = size_of::<f32>();

const ERR_ARCH_MISMATCH: &str = "Inkling GGUF architecture mismatch";
const ERR_UNSUPPORTED_DTYPE: &str = "unsupported Inkling GGUF tensor dtype";
const ERR_MISSING_TENSOR: &str = "missing required Inkling GGUF tensor";
const ERR_UNEXPECTED_TENSOR: &str = "unexpected extra tensor in Inkling GGUF checkpoint";
const ERR_SHAPE_MISMATCH: &str = "Inkling GGUF tensor shape mismatch";
const ERR_BYTE_LEN_MISMATCH: &str = "Inkling GGUF tensor byte length mismatch";
const ERR_SCALE_DTYPE: &str = "Inkling NVFP4 scale tensor must have F32 dtype";
const ERR_NON_UNIFORM_HEADS: &str = "non-uniform per-layer head count array in Inkling GGUF";
const ERR_EMPTY_HEADS: &str = "empty per-layer head count array in Inkling GGUF";
const ERR_SWA_PATTERN_MISMATCH: &str =
    "inkling2_loop.attention.sliding_window_pattern disagrees with InklingLoopConfig";
const ERR_RANK_MISMATCH: &str = "Inkling GGUF tensor rank mismatch";
const ERR_INDEX_OOB: &str = "Inkling GGUF slice index out of bounds";
const ERR_NON_FINITE_TENSOR: &str = "dequantized Inkling GGUF tensor contains non-finite values";
const ERR_EMPTY_STATS: &str = "cannot compute TensorStats over an empty slice";

/// Summary statistics over a validated finite `f32` tensor or slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorStats {
    /// Total element count.
    pub count: usize,
    /// Minimum element value.
    pub min: f32,
    /// Maximum element value.
    pub max: f32,
    /// Arithmetic mean.
    pub mean: f32,
    /// Root-mean-square magnitude.
    pub rms: f32,
}

/// Computes `min`, `max`, `mean`, and `rms` over `values`, failing loudly on empty or non-finite
/// inputs.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `values` is empty or contains `NaN`/infinity.
pub fn compute_tensor_stats(values: &[f32]) -> Result<TensorStats> {
    if values.is_empty() {
        return Err(arg_err(ERR_EMPTY_STATS.to_owned()));
    }
    let count_u64 = u64::try_from(values.len())
        .map_err(|err| arg_err(format!("tensor len exceeds u64: {err}")))?;
    let denom = match u32::try_from(count_u64) {
        Ok(low) => f64::from(low),
        Err(_exceeds_u32) => {
            let hi = u32::try_from(count_u64 >> 32)
                .map_err(|err| arg_err(format!("tensor len high bits overflow: {err}")))?;
            let lo = u32::try_from(count_u64 & u64::from(u32::MAX))
                .map_err(|err| arg_err(format!("tensor len low bits overflow: {err}")))?;
            f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
        }
    };
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = ZERO_F64;
    let mut sum_sq = ZERO_F64;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(arg_err(format!(
                "{ERR_NON_FINITE_TENSOR} at element {idx}: {v}"
            )));
        }
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        let vf = f64::from(v);
        sum += vf;
        sum_sq += vf * vf;
    }
    Ok(TensorStats {
        count: values.len(),
        min,
        max,
        mean: f64_to_f32_lossy(sum / denom, ZERO_F32),
        rms: f64_to_f32_lossy((sum_sq / denom).sqrt(), ZERO_F32),
    })
}

/// Returns `true` for every `GGML` tensor type supported by [`InklingGgufReader`].
#[must_use]
pub const fn is_supported_inkling_gguf_dtype(dtype: GgufTensorType) -> bool {
    matches!(
        dtype,
        GgufTensorType::F32
            | GgufTensorType::BF16
            | GgufTensorType::F16
            | GgufTensorType::Q8_0
            | GgufTensorType::Q5K
            | GgufTensorType::Q4K
            | GgufTensorType::Q6K
            | GgufTensorType::Nvfp4
    )
}

/// Validated metadata and tensor directory for an `Inkling-2-Mini` `GGUF` checkpoint.
#[derive(Debug, Clone)]
pub struct InklingGgufHeader {
    /// Parsed and validated [`InklingLoopConfig`].
    pub config: InklingLoopConfig,
    /// Complete indexed map of validated tensor descriptors keyed by tensor name.
    pub tensors: BTreeMap<String, GgufTensorDesc>,
    /// Count of tensors stored in each [`GgufTensorType`].
    pub dtype_counts: BTreeMap<u32, usize>,
    /// Number of `NVFP4` (`40`) expert weight tensors indexed in this checkpoint.
    pub nvfp4_tensor_count: usize,
}

impl InklingGgufHeader {
    /// Inspects and strictly validates an `Inkling-2-Mini` `.gguf` file on disk via zero-copy mmap.
    ///
    /// # Errors
    /// Returns [`Error`] if magic/version is invalid, `general.architecture != "inkling2_loop"`,
    /// metadata fails [`InklingLoopConfig::from_gguf_metadata`], any required tensor is missing,
    /// any unexpected tensor is present, or any shape/dtype/byte-bound check fails.
    pub fn inspect_file(path: &Path) -> Result<Self> {
        let store = GgufMappedStore::open(path)?;
        Self::from_store(&store)
    }

    /// Inspects and strictly validates an already-mapped [`GgufMappedStore`].
    ///
    /// # Errors
    /// Returns [`Error`] on any header, config, shape, dtype, or bounds mismatch.
    pub fn from_store(store: &GgufMappedStore) -> Result<Self> {
        let metadata = store.metadata();
        match metadata.get(GGUF_KEY_GENERAL_ARCHITECTURE) {
            Some(GgufMetadataValue::String(arch))
                if arch.eq_ignore_ascii_case(GGUF_ARCH_INKLING2_LOOP) => {}
            Some(other) => {
                return Err(Error::Config(format!(
                    "{ERR_ARCH_MISMATCH}: expected '{GGUF_ARCH_INKLING2_LOOP}', got {other:?}"
                )));
            }
            None => {
                return Err(Error::Config(format!(
                    "{ERR_ARCH_MISMATCH}: missing '{GGUF_KEY_GENERAL_ARCHITECTURE}'"
                )));
            }
        }

        let normalized_meta = normalize_uniform_head_arrays(metadata)?;
        let config = InklingLoopConfig::from_gguf_metadata(&normalized_meta)
            .map_err(|err| Error::Config(err.to_string()))?;
        validate_sliding_window_pattern(metadata, &config)?;

        let expected = build_expected_tensor_shapes(&config, store.tensors())?;
        let mut tensors = BTreeMap::new();
        let mut dtype_counts = BTreeMap::new();
        let mut nvfp4_tensor_count = ZERO_USIZE;

        for (name, exp_spec) in &expected {
            let desc = store
                .tensors()
                .get(name)
                .ok_or_else(|| Error::MissingTensor(format!("{ERR_MISSING_TENSOR}: '{name}'")))?;
            validate_tensor_descriptor(store, desc, exp_spec)?;
            let code = desc.ggml_type.to_u32();
            *dtype_counts.entry(code).or_insert(ZERO_USIZE) += ONE_USIZE;
            if desc.ggml_type == GgufTensorType::Nvfp4 {
                nvfp4_tensor_count += ONE_USIZE;
            }
            tensors.insert(name.clone(), desc.clone());
        }

        let expected_names: BTreeSet<&str> = expected.keys().map(String::as_str).collect();
        for name in store.tensors().keys() {
            if !expected_names.contains(name.as_str()) {
                return Err(Error::Tensor(format!("{ERR_UNEXPECTED_TENSOR}: '{name}'")));
            }
        }

        Ok(Self {
            config,
            tensors,
            dtype_counts,
            nvfp4_tensor_count,
        })
    }

    /// Returns the descriptor for `name` if indexed.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorDesc> {
        self.tensors.get(name)
    }

    /// Total number of validated tensors in this checkpoint.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

/// Zero-copy mmap-backed lazy tensor reader for validated `Inkling-2-Mini` `GGUF` checkpoints.
#[derive(Debug)]
pub struct InklingGgufReader {
    header: InklingGgufHeader,
    store: GgufMappedStore,
}

impl InklingGgufReader {
    /// Opens and strictly validates an `Inkling-2-Mini` `.gguf` file on disk.
    ///
    /// # Errors
    /// Returns [`Error`] if mapping or full header/tensor-table validation fails.
    pub fn open(path: &Path) -> Result<Self> {
        let store = GgufMappedStore::open(path)?;
        Self::from_store(store)
    }

    /// Wraps and validates an existing [`GgufMappedStore`].
    ///
    /// # Errors
    /// Returns [`Error`] if header or tensor-table validation fails.
    pub fn from_store(store: GgufMappedStore) -> Result<Self> {
        let header = InklingGgufHeader::from_store(&store)?;
        Ok(Self { header, store })
    }

    /// Borrows the validated [`InklingGgufHeader`].
    #[must_use]
    pub const fn header(&self) -> &InklingGgufHeader {
        &self.header
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        &self.header.config
    }

    /// Reads and dequantizes an entire tensor into `Vec<f32>`.
    ///
    /// For `NVFP4` tensors, applies the companion per-expert `.scale` tensor when 3D
    /// `[d0, d1, n_experts]`.
    ///
    /// # Errors
    /// Returns [`Error`] if `name` is absent, its dtype is unsupported, or dequantization fails.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let desc = self.require_desc(name)?;
        if desc.ggml_type == GgufTensorType::Nvfp4 && desc.dimensions.len() == THREE_USIZE {
            let n_experts = dim_usize(desc, TWO_USIZE, name)?;
            let slice_elems = checked_mul(
                dim_usize(desc, ZERO_USIZE, name)?,
                dim_usize(desc, ONE_USIZE, name)?,
                name,
            )?;
            let total = checked_mul(slice_elems, n_experts, name)?;
            let mut out = Vec::with_capacity(total);
            for expert_idx in ZERO_USIZE..n_experts {
                out.extend_from_slice(&self.read_expert_slice_f32(name, expert_idx)?);
            }
            return Ok(out);
        }
        let numel = desc_numel(desc)?;
        let raw = self.store.tensor_bytes(name)?;
        let mut out = vec![ZERO_F32; numel];
        decode_slice_f32(desc.ggml_type, raw, &mut out, name)?;
        Ok(out)
    }

    /// Lazily reads and dequantizes a single row `row_idx` (`0..dims[1]`) of a 2D GGUF tensor
    /// `[row_len, num_rows]` without decoding the full matrix.
    ///
    /// # Errors
    /// Returns [`Error`] if `name` is not 2D, `row_idx >= dims[1]`, or decoding fails.
    pub fn read_row_f32(&self, name: &str, row_idx: usize) -> Result<Vec<f32>> {
        let desc = self.require_desc(name)?;
        if desc.dimensions.len() != TWO_USIZE {
            return Err(shape_err(format!(
                "{ERR_RANK_MISMATCH}: '{name}' has rank {}, expected 2",
                desc.dimensions.len()
            )));
        }
        let row_len = dim_usize(desc, ZERO_USIZE, name)?;
        let num_rows = dim_usize(desc, ONE_USIZE, name)?;
        if row_idx >= num_rows {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{name}' row {row_idx} >= {num_rows}"
            )));
        }
        let row_bytes = desc.ggml_type.byte_len_for_numel(row_len)?;
        let start = checked_mul(row_idx, row_bytes, "row byte start")?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| shape_err("row byte end overflow".to_owned()))?;
        let raw_all = self.store.tensor_bytes(name)?;
        let raw_row = raw_all.get(start..end).ok_or_else(|| {
            Error::Tensor(format!("{ERR_BYTE_LEN_MISMATCH}: '{name}' row {row_idx}"))
        })?;
        let mut out = vec![ZERO_F32; row_len];
        decode_slice_f32(desc.ggml_type, raw_row, &mut out, name)?;
        Ok(out)
    }

    /// Lazily reads and dequantizes a single expert slice `expert_idx` (`0..dims[2]`) from a 3D
    /// stacked expert tensor `[in_dim, out_dim, n_experts]`.
    ///
    /// When the tensor dtype is [`GgufTensorType::Nvfp4`], automatically multiplies by the
    /// companion `*.scale[expert_idx]` outer scale.
    ///
    /// # Errors
    /// Returns [`Error`] if `name` is not 3D, `expert_idx >= dims[2]`, the companion `.scale`
    /// tensor is missing or non-finite, or dequantization fails.
    pub fn read_expert_slice_f32(&self, name: &str, expert_idx: usize) -> Result<Vec<f32>> {
        let desc = self.require_desc(name)?;
        let (raw_slice, slice_elems) = self.expert_raw_slice(desc, name, expert_idx)?;
        let mut out = vec![ZERO_F32; slice_elems];
        if desc.ggml_type == GgufTensorType::Nvfp4 {
            let scale = self.read_nvfp4_expert_scale(name, expert_idx)?;
            dequant_nvfp4_row_scaled(raw_slice, scale, &mut out)?;
        } else {
            decode_slice_f32(desc.ggml_type, raw_slice, &mut out, name)?;
        }
        Ok(out)
    }

    /// Lazily reads the raw (unscaled) `f32` dequantization of `expert_idx` from a 3D stacked
    /// expert tensor `[in_dim, out_dim, n_experts]`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid rank, out-of-bounds `expert_idx`, or decode error.
    pub fn read_expert_slice_unscaled_f32(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<Vec<f32>> {
        let desc = self.require_desc(name)?;
        let (raw_slice, slice_elems) = self.expert_raw_slice(desc, name, expert_idx)?;
        let mut out = vec![ZERO_F32; slice_elems];
        decode_slice_f32(desc.ggml_type, raw_slice, &mut out, name)?;
        Ok(out)
    }

    /// Reads the `F32` outer scale `scale[expert_idx]` paired with `NVFP4` tensor `weight_name`.
    ///
    /// # Errors
    /// Returns [`Error`] if the companion `.scale` tensor is missing, malformed, or non-finite.
    pub fn read_nvfp4_expert_scale(&self, weight_name: &str, expert_idx: usize) -> Result<f32> {
        let scale_name = companion_scale_name(weight_name)?;
        let scale_desc = self.require_desc(&scale_name)?;
        if scale_desc.ggml_type != GgufTensorType::F32 {
            return Err(Error::Tensor(format!(
                "{ERR_SCALE_DTYPE}: '{scale_name}' is {:?}",
                scale_desc.ggml_type
            )));
        }
        let n_scales = desc_numel(scale_desc)?;
        if expert_idx >= n_scales {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{scale_name}' index {expert_idx} >= {n_scales}"
            )));
        }
        let start = checked_mul(expert_idx, F32_BYTES, "scale byte offset")?;
        let raw = self.store.tensor_bytes(&scale_name)?;
        let bytes: [u8; F32_BYTES] = raw
            .get(start..start + F32_BYTES)
            .ok_or_else(|| Error::Tensor(format!("{ERR_BYTE_LEN_MISMATCH}: '{scale_name}'")))?
            .try_into()
            .map_err(|err| Error::Tensor(format!("{ERR_BYTE_LEN_MISMATCH}: {err}")))?;
        let val = f32::from_le_bytes(bytes);
        if !val.is_finite() {
            return Err(Error::Tensor(format!(
                "{ERR_NON_FINITE_TENSOR}: '{scale_name}[{expert_idx}]' = {val}"
            )));
        }
        Ok(val)
    }

    /// Executes a real single-token position-0 forward pass through `token_embd.weight`,
    /// `token_embd_norm.weight`, and physical layer `blk.0` (attention + top-`k` lazily loaded
    /// `NVFP4` MoE experts), returning the resulting `[hidden_size]` hidden state.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_id >= vocab_size`, any tensor fails to decode, or any output is
    /// non-finite.
    pub fn execute_single_token_layer0(&self, token_id: u32) -> Result<Vec<f32>> {
        let cfg = &self.header.config;
        let tok_idx = usize::try_from(token_id)
            .map_err(|err| arg_err(format!("token_id exceeds usize: {err}")))?;
        if tok_idx >= cfg.vocab_size {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: token_id {token_id} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        let raw_emb = self.read_row_f32(GGUF_INKLING_TOKEN_EMBD, tok_idx)?;
        let emb_norm = self.read_tensor_f32(GGUF_INKLING_TOKEN_EMBD_NORM)?;
        let mut hidden = vec![ZERO_F32; cfg.hidden_size];
        rms_norm_weighted(&raw_emb, &emb_norm, cfg.rms_norm_eps, &mut hidden)?;

        let attn_delta = self.execute_layer0_attention(&hidden)?;
        for (h_slot, &d_val) in hidden.iter_mut().zip(attn_delta.iter()) {
            *h_slot += d_val;
        }
        let ffn_delta = self.execute_layer0_moe(&hidden)?;
        for (h_slot, &d_val) in hidden.iter_mut().zip(ffn_delta.iter()) {
            *h_slot += d_val;
        }
        let stats = compute_tensor_stats(&hidden)?;
        if !stats.rms.is_finite() {
            return Err(Error::Tensor(format!(
                "{ERR_NON_FINITE_TENSOR}: blk.0 output rms = {}",
                stats.rms
            )));
        }
        Ok(hidden)
    }

    fn proj_blk0(&self, suffix: &str, input: &[f32], out_dim: usize) -> Result<Vec<f32>> {
        let mut out = vec![ZERO_F32; out_dim];
        matvec(
            &self.read_tensor_f32(&blk_name(ZERO_USIZE, suffix))?,
            input,
            input.len(),
            &mut out,
        );
        Ok(out)
    }

    fn step_sconv_blk0_pos0(
        &self,
        suffix: &str,
        channels: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let kernel = self.header.config.sconv_kernel_size;
        let conv = CausalShortConv1d::new(
            channels,
            kernel,
            self.read_tensor_f32(&blk_name(ZERO_USIZE, suffix))?,
            None,
        )?;
        let mut ring = ShortConvRingState::new(channels, kernel)?;
        let mut out = vec![ZERO_F32; channels];
        conv.step_token(&mut ring, input, &mut out)?;
        Ok(out)
    }

    fn execute_layer0_attention(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.header.config;
        let hidden_dim = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let q_heads = cfg.swa_num_attention_heads;
        let kv_heads = cfg.swa_num_key_value_heads;
        let head_dim = cfg.swa_head_dim;
        let q_dim = checked_mul(q_heads, head_dim, "blk.0 q_dim")?;
        let kv_dim = checked_mul(kv_heads, head_dim, "blk.0 kv_dim")?;
        let rel_dim = checked_mul(q_heads, cfg.d_rel, "blk.0 rel_dim")?;

        let attn_norm = self.read_tensor_f32(&blk_name(ZERO_USIZE, GGUF_INKLING_ATTN_NORM))?;
        let mut x_norm = vec![ZERO_F32; hidden_dim];
        rms_norm_weighted(hidden, &attn_norm, eps, &mut x_norm)?;

        let mut q = self.proj_blk0(GGUF_INKLING_ATTN_Q, &x_norm, q_dim)?;
        let k_raw = self.proj_blk0(GGUF_INKLING_ATTN_K, &x_norm, kv_dim)?;
        let v_raw = self.proj_blk0(GGUF_INKLING_ATTN_V, &x_norm, kv_dim)?;
        let gate_logits = self.proj_blk0(GGUF_INKLING_ATTN_GATE, &x_norm, q_dim)?;
        let mut rel_q = self.proj_blk0(GGUF_INKLING_ATTN_REL, &x_norm, rel_dim)?;
        let sink_logits = self.proj_blk0(GGUF_INKLING_ATTN_SINK_PROJ, &x_norm, q_heads)?;

        let mut k = self.step_sconv_blk0_pos0(GGUF_INKLING_ATTN_K_CONV, kv_dim, &k_raw)?;
        let mut v = self.step_sconv_blk0_pos0(GGUF_INKLING_ATTN_V_CONV, kv_dim, &v_raw)?;

        if let Some(clip) = cfg.qk_l2_clip_threshold {
            for qh in q.chunks_exact_mut(head_dim) {
                apply_l2_clip_inplace(qh, clip)?;
            }
            for kh in k.chunks_exact_mut(head_dim) {
                apply_l2_clip_inplace(kh, clip)?;
            }
        }
        if let Some(clip) = cfg.rel_l2_clip_threshold {
            for rh in rel_q.chunks_exact_mut(cfg.d_rel) {
                apply_l2_clip_inplace(rh, clip)?;
            }
        }
        if cfg.use_value_norm_no_gamma {
            for vh in v.chunks_exact_mut(head_dim) {
                rms_norm_no_gamma_inplace(vh, eps)?;
            }
        }

        let rel_bias_dist0 = self.read_row_f32(
            &blk_name(ZERO_USIZE, GGUF_INKLING_ATTN_REL_BIAS),
            ZERO_USIZE,
        )?;
        let heads_per_kv = q_heads.div_euclid(kv_heads);
        let head_dim_u32 = u32::try_from(head_dim)
            .map_err(|err| shape_err(format!("head_dim exceeds u32: {err}")))?;
        let inv_sqrt_d = f64_to_f32_lossy(ONE_F64 / f64::from(head_dim_u32).sqrt(), ONE_F32);
        let mut attn_ctx = vec![ZERO_F32; q_dim];
        for (h, (((qh, rh), &sink_logit), ctx_h)) in q
            .chunks_exact(head_dim)
            .zip(rel_q.chunks_exact(cfg.d_rel))
            .zip(sink_logits.iter())
            .zip(attn_ctx.chunks_exact_mut(head_dim))
            .enumerate()
        {
            let kv_h = h.div_euclid(heads_per_kv);
            let kv_start = checked_mul(kv_h, head_dim, "kv_h start")?;
            let kv_end = kv_start + head_dim;
            let kh = k
                .get(kv_start..kv_end)
                .ok_or_else(|| shape_err("blk.0 k head slice OOB".to_owned()))?;
            let vh = v
                .get(kv_start..kv_end)
                .ok_or_else(|| shape_err("blk.0 v head slice OOB".to_owned()))?;
            let qk: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
            let rb: f32 = rh
                .iter()
                .zip(rel_bias_dist0.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let self_logit = qk * inv_sqrt_d + rb;
            let max_l = self_logit.max(sink_logit);
            let w_self = (self_logit - max_l).exp();
            let w_sink = (sink_logit - max_l).exp();
            let prob = w_self / (w_self + w_sink);
            for (dst, &vv) in ctx_h.iter_mut().zip(vh.iter()) {
                *dst = prob * vv;
            }
        }
        for (ctx_slot, &g_val) in attn_ctx.iter_mut().zip(gate_logits.iter()) {
            *ctx_slot *= stable_sigmoid(g_val);
        }
        let attn_proj = self.proj_blk0(GGUF_INKLING_ATTN_OUTPUT, &attn_ctx, hidden_dim)?;
        self.step_sconv_blk0_pos0(GGUF_INKLING_ATTN_POST_CONV, hidden_dim, &attn_proj)
    }

    fn execute_layer0_moe(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.header.config;
        let hidden_dim = cfg.hidden_size;
        let ffn_norm = self.read_tensor_f32(&blk_name(ZERO_USIZE, GGUF_INKLING_FFN_NORM))?;
        let mut ffn_in = vec![ZERO_F32; hidden_dim];
        rms_norm_weighted(hidden, &ffn_norm, cfg.rms_norm_eps, &mut ffn_in)?;

        let raw_logits =
            self.proj_blk0(GGUF_INKLING_FFN_GATE_INP, &ffn_in, cfg.n_routed_experts)?;
        let router_b = self.read_tensor_f32(&blk_name(ZERO_USIZE, GGUF_INKLING_EXP_PROBS_BIAS))?;
        let mut ranked: Vec<(usize, f32, f32)> = raw_logits
            .iter()
            .zip(router_b.iter())
            .enumerate()
            .map(|(idx, (&logit, &bias))| {
                let sig = stable_sigmoid(logit);
                (idx, sig + bias, sig)
            })
            .collect();
        ranked.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        ranked.truncate(cfg.num_experts_per_tok);
        let sum_sel: f64 = ranked.iter().map(|entry| f64::from(entry.2)).sum();
        let inv_sum = if sum_sel > ZERO_F64 {
            f64_to_f32_lossy(ONE_F64 / sum_sel, ONE_F32)
        } else {
            ONE_F32
        };

        let gate_up_name = blk_stem_name(
            ZERO_USIZE,
            GGUF_INKLING_FFN_GATE_UP_EXPS,
            GGUF_SUFFIX_WEIGHT,
        );
        let down_name = blk_stem_name(ZERO_USIZE, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT);
        let inter = cfg.intermediate_size;
        let mut moe_out = vec![ZERO_F32; hidden_dim];
        let mut act_buf = vec![ZERO_F32; inter];
        let mut gu_out = vec![ZERO_F32; checked_mul(TWO_USIZE, inter, "gate_up out")?];
        let mut exp_down_out = vec![ZERO_F32; hidden_dim];
        for (expert_idx, _, score) in ranked {
            let weight = score * inv_sum * cfg.route_scale;
            let gu_w = self.read_expert_slice_f32(&gate_up_name, expert_idx)?;
            let down_w = self.read_expert_slice_f32(&down_name, expert_idx)?;
            matvec(&gu_w, &ffn_in, hidden_dim, &mut gu_out);
            let (gate_slice, up_slice) = gu_out.split_at(inter);
            for ((&gv, &uv), dst) in gate_slice
                .iter()
                .zip(up_slice.iter())
                .zip(act_buf.iter_mut())
            {
                *dst = softcapped_swiglu(gv, uv, cfg.mlp_gate_softcap, cfg.mlp_up_softcap)?;
            }
            matvec(&down_w, &act_buf, inter, &mut exp_down_out);
            for (dst, &ev) in moe_out.iter_mut().zip(exp_down_out.iter()) {
                *dst += weight * ev;
            }
        }
        self.step_sconv_blk0_pos0(GGUF_INKLING_FFN_POST_CONV, hidden_dim, &moe_out)
    }

    pub(super) const fn store(&self) -> &GgufMappedStore {
        &self.store
    }

    pub(super) fn require_desc(&self, name: &str) -> Result<&GgufTensorDesc> {
        self.header
            .tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(format!("{ERR_MISSING_TENSOR}: '{name}'")))
    }

    pub(super) fn expert_raw_slice<'a>(
        &'a self,
        desc: &GgufTensorDesc,
        name: &str,
        expert_idx: usize,
    ) -> Result<(&'a [u8], usize)> {
        if desc.dimensions.len() != THREE_USIZE {
            return Err(shape_err(format!(
                "{ERR_RANK_MISMATCH}: '{name}' has rank {}, expected 3",
                desc.dimensions.len()
            )));
        }
        let d0 = dim_usize(desc, ZERO_USIZE, name)?;
        let d1 = dim_usize(desc, ONE_USIZE, name)?;
        let n_experts = dim_usize(desc, TWO_USIZE, name)?;
        if expert_idx >= n_experts {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{name}' expert {expert_idx} >= {n_experts}"
            )));
        }
        let slice_elems = checked_mul(d0, d1, name)?;
        let slice_bytes = desc.ggml_type.byte_len_for_numel(slice_elems)?;
        let start = checked_mul(expert_idx, slice_bytes, "expert slice start")?;
        let end = start
            .checked_add(slice_bytes)
            .ok_or_else(|| shape_err("expert slice end overflow".to_owned()))?;
        let raw_all = self.store.tensor_bytes(name)?;
        let raw_slice = raw_all.get(start..end).ok_or_else(|| {
            Error::Tensor(format!(
                "{ERR_BYTE_LEN_MISMATCH}: '{name}' expert {expert_idx}"
            ))
        })?;
        Ok((raw_slice, slice_elems))
    }
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    dims: Vec<u64>,
    require_f32: bool,
}

fn exp_any(dims: &[usize]) -> Result<ExpectedTensor> {
    let mut out = Vec::with_capacity(dims.len());
    for &d in dims {
        out.push(u64::try_from(d).map_err(|err| shape_err(format!("dim exceeds u64: {err}")))?);
    }
    Ok(ExpectedTensor {
        dims: out,
        require_f32: false,
    })
}

fn exp_f32(dims: &[usize]) -> Result<ExpectedTensor> {
    let mut spec = exp_any(dims)?;
    spec.require_f32 = true;
    Ok(spec)
}

pub(super) fn blk_name(layer: usize, suffix: &str) -> String {
    format!("{GGUF_BLK_PREFIX}.{layer}.{suffix}")
}

pub(super) fn blk_stem_name(layer: usize, stem: &str, suffix: &str) -> String {
    format!("{GGUF_BLK_PREFIX}.{layer}.{stem}.{suffix}")
}

pub(super) fn blk_ctrl_name(layer: usize, target: &str, suffix: &str) -> String {
    format!("{GGUF_BLK_PREFIX}.{layer}.{GGUF_INKLING_LOOP_PREFIX}_{target}_{suffix}")
}

fn companion_scale_name(weight_name: &str) -> Result<String> {
    let dot_weight = format!(".{GGUF_SUFFIX_WEIGHT}");
    let stem = weight_name.strip_suffix(&dot_weight).ok_or_else(|| {
        arg_err(format!(
            "NVFP4 weight tensor '{weight_name}' does not end with '{dot_weight}'"
        ))
    })?;
    Ok(format!("{stem}.{GGUF_SUFFIX_SCALE}"))
}

fn build_expected_tensor_shapes(
    cfg: &InklingLoopConfig,
    present: &BTreeMap<String, GgufTensorDesc>,
) -> Result<BTreeMap<String, ExpectedTensor>> {
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let inter = cfg.intermediate_size;
    let inter_2x = checked_mul(TWO_USIZE, inter, "2 * intermediate_size")?;
    let n_exp = cfg.n_routed_experts;
    let sconv = cfg.sconv_kernel_size;
    let d_rel = cfg.d_rel;
    let rel_ext = cfg.rel_extent;
    let gate_rank = cfg.schedule.gate_rank;
    let h_2x = checked_mul(TWO_USIZE, h, "2 * hidden_size")?;

    let mut map = BTreeMap::new();
    map.insert(GGUF_INKLING_TOKEN_EMBD.to_owned(), exp_any(&[h, v])?);
    map.insert(GGUF_INKLING_TOKEN_EMBD_NORM.to_owned(), exp_any(&[h])?);
    map.insert(GGUF_INKLING_OUTPUT.to_owned(), exp_any(&[h, v])?);
    map.insert(GGUF_INKLING_OUTPUT_NORM.to_owned(), exp_any(&[h])?);
    map.insert(GGUF_INKLING_OUTPUT_RES_QUERY.to_owned(), exp_any(&[h])?);

    for layer in ZERO_USIZE..cfg.num_physical_layers {
        let is_local = cfg.is_physical_layer_local(layer);
        let (q_heads, kv_heads, head_dim) = if is_local {
            (
                cfg.swa_num_attention_heads,
                cfg.swa_num_key_value_heads,
                cfg.swa_head_dim,
            )
        } else {
            (
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )
        };
        let q_dim = checked_mul(q_heads, head_dim, "q_dim")?;
        let kv_dim = checked_mul(kv_heads, head_dim, "kv_dim")?;
        let rel_q_dim = checked_mul(q_heads, d_rel, "rel_q_dim")?;

        map.insert(blk_name(layer, GGUF_INKLING_ATTN_Q), exp_any(&[h, q_dim])?);
        map.insert(blk_name(layer, GGUF_INKLING_ATTN_K), exp_any(&[h, kv_dim])?);
        map.insert(blk_name(layer, GGUF_INKLING_ATTN_V), exp_any(&[h, kv_dim])?);
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_GATE),
            exp_any(&[h, q_dim])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_OUTPUT),
            exp_any(&[q_dim, h])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_K_CONV),
            exp_any(&[sconv, kv_dim])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_V_CONV),
            exp_any(&[sconv, kv_dim])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_POST_CONV),
            exp_any(&[sconv, h])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_Q_CLIP),
            exp_any(&[head_dim, q_heads])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_REL),
            exp_any(&[h, rel_q_dim])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_REL_BIAS),
            exp_any(&[d_rel, rel_ext])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_REL_CLIP),
            exp_any(&[d_rel, q_heads])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_ATTN_SINK_PROJ),
            exp_any(&[h, q_heads])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_EXP_PROBS_BIAS),
            exp_any(&[n_exp])?,
        );
        map.insert(
            blk_name(layer, GGUF_INKLING_FFN_GATE_INP),
            exp_any(&[h, n_exp])?,
        );
        let down_w_name = blk_stem_name(layer, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT);
        let gu_w_name = blk_stem_name(layer, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_WEIGHT);
        if present
            .get(&down_w_name)
            .is_some_and(|d| d.ggml_type == GgufTensorType::Nvfp4)
        {
            map.insert(
                blk_stem_name(layer, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_SCALE),
                exp_f32(&[n_exp])?,
            );
        }
        if present
            .get(&gu_w_name)
            .is_some_and(|d| d.ggml_type == GgufTensorType::Nvfp4)
        {
            map.insert(
                blk_stem_name(layer, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_SCALE),
                exp_f32(&[n_exp])?,
            );
        }
        map.insert(down_w_name, exp_any(&[inter, h, n_exp])?);
        map.insert(gu_w_name, exp_any(&[inter_2x, h, n_exp])?);
        map.insert(blk_name(layer, GGUF_INKLING_FFN_NORM), exp_any(&[h])?);
        map.insert(
            blk_name(layer, GGUF_INKLING_FFN_POST_CONV),
            exp_any(&[sconv, h])?,
        );
        map.insert(blk_name(layer, GGUF_INKLING_FFN_RES_QUERY), exp_any(&[h])?);

        if is_local {
            map.insert(blk_name(layer, GGUF_INKLING_ATTN_NORM), exp_any(&[h])?);
            if layer > ZERO_USIZE {
                map.insert(blk_name(layer, GGUF_INKLING_ATTN_RES_QUERY), exp_any(&[h])?);
            }
        } else {
            let dyn_conv_out = checked_mul(sconv, kv_heads, "dyn_conv_out")?;
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_Q_INP_NORM),
                exp_any(&[h])?,
            );
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_K_INP_NORM),
                exp_any(&[h])?,
            );
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_V_INP_NORM),
                exp_any(&[h])?,
            );
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_K_CONV_PROJ),
                exp_any(&[h, dyn_conv_out])?,
            );
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_V_CONV_PROJ),
                exp_any(&[h, dyn_conv_out])?,
            );
            map.insert(
                blk_name(layer, GGUF_INKLING_ATTN_RES_QUERY),
                exp_any(&[h, GLOBAL_ATTN_RES_STREAM_COUNT])?,
            );
        }

        if cfg.schedule.core_range().contains(&layer) {
            map.insert(
                blk_name(layer, GGUF_INKLING_LOOP_MSG_QUERY),
                exp_any(&[h, LOOP_MSG_QUERY_COUNT])?,
            );
            for target in LOOP_CTRL_TARGETS {
                map.insert(
                    blk_ctrl_name(layer, target, GGUF_INKLING_CTRL_DOWN),
                    exp_any(&[h_2x, gate_rank])?,
                );
                map.insert(
                    blk_ctrl_name(layer, target, GGUF_INKLING_CTRL_FORGET),
                    exp_any(&[gate_rank, h])?,
                );
                map.insert(
                    blk_ctrl_name(layer, target, GGUF_INKLING_CTRL_GAIN),
                    exp_any(&[gate_rank, h])?,
                );
            }
        }
    }
    Ok(map)
}

fn validate_tensor_descriptor(
    store: &GgufMappedStore,
    desc: &GgufTensorDesc,
    expected: &ExpectedTensor,
) -> Result<()> {
    if !is_supported_inkling_gguf_dtype(desc.ggml_type) {
        return Err(Error::Tensor(format!(
            "{ERR_UNSUPPORTED_DTYPE}: '{}' has {:?}",
            desc.name, desc.ggml_type
        )));
    }
    if expected.require_f32 && desc.ggml_type != GgufTensorType::F32 {
        return Err(Error::Tensor(format!(
            "{ERR_SCALE_DTYPE}: '{}' has {:?}",
            desc.name, desc.ggml_type
        )));
    }
    if desc.dimensions != expected.dims {
        return Err(shape_err(format!(
            "{ERR_SHAPE_MISMATCH}: '{}' got {:?}, expected {:?}",
            desc.name, desc.dimensions, expected.dims
        )));
    }
    let numel = desc_numel(desc)?;
    let expected_bytes = desc.ggml_type.byte_len_for_numel(numel)?;
    if desc.byte_len != expected_bytes {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN_MISMATCH}: '{}' descriptor byte_len {} != expected {expected_bytes}",
            desc.name, desc.byte_len
        )));
    }
    let raw = store.tensor_bytes(&desc.name)?;
    if raw.len() != expected_bytes {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN_MISMATCH}: '{}' mapped len {} != expected {expected_bytes}",
            desc.name,
            raw.len()
        )));
    }
    Ok(())
}

fn normalize_uniform_head_arrays(
    metadata: &BTreeMap<String, GgufMetadataValue>,
) -> Result<BTreeMap<String, GgufMetadataValue>> {
    let mut out = metadata.clone();
    let expected_layers = match metadata.get(GGUF_KEY_BLOCK_COUNT) {
        Some(GgufMetadataValue::U32(n)) => Some(usize::try_from(*n).map_err(|err| {
            Error::Config(format!("{GGUF_KEY_BLOCK_COUNT} exceeds usize: {err}"))
        })?),
        Some(GgufMetadataValue::U64(n)) => Some(usize::try_from(*n).map_err(|err| {
            Error::Config(format!("{GGUF_KEY_BLOCK_COUNT} exceeds usize: {err}"))
        })?),
        Some(GgufMetadataValue::I32(n)) if *n > 0 => Some(usize::try_from(*n).map_err(|err| {
            Error::Config(format!("{GGUF_KEY_BLOCK_COUNT} exceeds usize: {err}"))
        })?),
        _ => None,
    };
    for key in [GGUF_KEY_HEAD_COUNT, GGUF_KEY_HEAD_COUNT_KV] {
        if let Some(val) = metadata.get(key)
            && let Some(scalar) = collapse_uniform_positive_int_array(val, key, expected_layers)?
        {
            out.insert(key.to_owned(), GgufMetadataValue::U32(scalar));
        }
    }
    Ok(out)
}

fn collapse_uniform_positive_int_array(
    val: &GgufMetadataValue,
    key: &str,
    expected_len: Option<usize>,
) -> Result<Option<u32>> {
    let items: Vec<u32> = match val {
        GgufMetadataValue::U32Array(arr) => arr.clone(),
        GgufMetadataValue::I32Array(arr) => {
            let mut conv = Vec::with_capacity(arr.len());
            for &v in arr {
                let pos = u32::try_from(v).map_err(|err| {
                    Error::Config(format!("negative value {v} in '{key}': {err}"))
                })?;
                conv.push(pos);
            }
            conv
        }
        GgufMetadataValue::U64Array(arr) => {
            let mut conv = Vec::with_capacity(arr.len());
            for &v in arr {
                let pos = u32::try_from(v).map_err(|err| {
                    Error::Config(format!("value {v} overflows u32 in '{key}': {err}"))
                })?;
                conv.push(pos);
            }
            conv
        }
        _ => return Ok(None),
    };
    let Some(&first) = items.first() else {
        return Err(Error::Config(format!("{ERR_EMPTY_HEADS}: '{key}'")));
    };
    if first == 0 {
        return Err(Error::Config(format!("'{key}' entries must be > 0, got 0")));
    }
    if let Some(exp) = expected_len
        && items.len() != exp
    {
        return Err(Error::Config(format!(
            "'{key}' array len {} != {GGUF_KEY_BLOCK_COUNT} ({exp})",
            items.len()
        )));
    }
    if items.iter().any(|&v| v != first) {
        return Err(Error::Config(format!(
            "{ERR_NON_UNIFORM_HEADS}: '{key}' = {items:?}"
        )));
    }
    Ok(Some(first))
}

fn validate_sliding_window_pattern(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    cfg: &InklingLoopConfig,
) -> Result<()> {
    let Some(raw) = metadata.get(GGUF_KEY_SLIDING_WINDOW_PATTERN) else {
        return Ok(());
    };
    let GgufMetadataValue::BoolArray(flags) = raw else {
        return Err(Error::Config(format!(
            "{ERR_SWA_PATTERN_MISMATCH}: expected BoolArray, got {raw:?}"
        )));
    };
    if flags.len() != cfg.num_physical_layers {
        return Err(Error::Config(format!(
            "{ERR_SWA_PATTERN_MISMATCH}: len {} != {}",
            flags.len(),
            cfg.num_physical_layers
        )));
    }
    for (layer, &is_local_meta) in flags.iter().enumerate() {
        let is_local_cfg = cfg.is_physical_layer_local(layer);
        if is_local_meta != is_local_cfg {
            return Err(Error::Config(format!(
                "{ERR_SWA_PATTERN_MISMATCH}: layer {layer} metadata={is_local_meta}, config={is_local_cfg}"
            )));
        }
    }
    Ok(())
}

fn dim_usize(desc: &GgufTensorDesc, axis: usize, name: &str) -> Result<usize> {
    let raw = *desc
        .dimensions
        .get(axis)
        .ok_or_else(|| shape_err(format!("{ERR_RANK_MISMATCH}: '{name}' missing axis {axis}")))?;
    usize::try_from(raw)
        .map_err(|err| shape_err(format!("'{name}' axis {axis} exceeds usize: {err}")))
}

fn desc_numel(desc: &GgufTensorDesc) -> Result<usize> {
    let mut total = ONE_USIZE;
    for &d in &desc.dimensions {
        let dim = usize::try_from(d)
            .map_err(|err| shape_err(format!("'{}' dim exceeds usize: {err}", desc.name)))?;
        total = checked_mul(total, dim, &desc.name)?;
    }
    Ok(total)
}

fn decode_slice_f32(dtype: GgufTensorType, raw: &[u8], out: &mut [f32], name: &str) -> Result<()> {
    if !is_supported_inkling_gguf_dtype(dtype) {
        return Err(Error::Tensor(format!(
            "{ERR_UNSUPPORTED_DTYPE}: '{name}' has {dtype:?}"
        )));
    }
    match dtype {
        GgufTensorType::F32 => {
            let expected = checked_mul(out.len(), F32_BYTES, name)?;
            if raw.len() != expected {
                return Err(Error::Tensor(format!(
                    "{ERR_BYTE_LEN_MISMATCH}: '{name}' got {}, expected {expected}",
                    raw.len()
                )));
            }
            let (chunks, rem) = raw.as_chunks::<F32_BYTES>();
            if !rem.is_empty() || chunks.len() != out.len() {
                return Err(Error::Tensor(format!(
                    "{ERR_BYTE_LEN_MISMATCH}: '{name}' got {}, expected {expected}",
                    raw.len()
                )));
            }
            for (&arr, dst) in chunks.iter().zip(out.iter_mut()) {
                *dst = f32::from_le_bytes(arr);
            }
            Ok(())
        }
        GgufTensorType::BF16 => bf16_bytes_to_f32_slice(raw, out),
        GgufTensorType::F16 => f16_bytes_to_f32_slice(raw, out),
        GgufTensorType::Q8_0
        | GgufTensorType::Q5K
        | GgufTensorType::Q4K
        | GgufTensorType::Q6K
        | GgufTensorType::Nvfp4 => dequant_gguf_tensor(dtype, raw, out),
        other => Err(Error::Tensor(format!(
            "{ERR_UNSUPPORTED_DTYPE}: '{name}' has {other:?}"
        ))),
    }
}
