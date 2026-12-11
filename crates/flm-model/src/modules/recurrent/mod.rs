//! Unified recurrent and hybrid state-space layer state interface (`L137.G.1`, `L168.A.4`, `docs/design/llama_cpp_parity.md` §7.2).
//!
//! Generalizes `llama-memory-recurrent.cpp` (`r` conv state + `s` recurrent state) across:
//! - [`KdaRecurrentState`]: Kimi Delta Attention / Qwen3.5 / Qwen3-Next gated delta rule (`qwen3next`, `qwen35`, `kimi-linear`)
//! - [`Mamba2SsdState`]: State Space Duality (`SSD`) chunked scan + fused `ssm_conv + silu` (`mamba2`, `jamba`, `falcon-h1`, `granite-hybrid`, `nemotron-h`)
//! - [`Rwkv7State`]: Generalized delta-rule WKV-7 + token-shift state (`rwkv6`, `rwkv7`, `lfm2`)

use flm_common::{ArchId, Error, Result};
use flm_safetensors::SafeTensors;

use crate::{
    loader::tensors::load_tensor_as_f32,
    modules::{dim_to_f32_checked, kda::KdaRecurrentState},
};

/// Default Mamba-2 causal depthwise convolution kernel width (`d_conv = 4`).
pub const DEFAULT_MAMBA2_CONV_KERNEL: usize = 4;

/// Default Mamba-2 SSM state expansion dimension (`d_state = 64`).
pub const DEFAULT_MAMBA2_D_STATE: usize = 64;

/// Canonical tensor name for Mamba-2 input projection (`in_proj.weight`).
pub const TENSOR_MAMBA2_IN_PROJ: &str = "mamba2.in_proj.weight";
/// Canonical tensor name for Mamba-2 causal depthwise convolution (`conv1d.weight`).
pub const TENSOR_MAMBA2_CONV1D: &str = "mamba2.conv1d.weight";
/// Canonical tensor name for Mamba-2 step-size projection (`dt_proj.weight`).
pub const TENSOR_MAMBA2_DT_PROJ: &str = "mamba2.dt_proj.weight";
/// Canonical tensor name for Mamba-2 step-size bias (`dt_bias`).
pub const TENSOR_MAMBA2_DT_BIAS: &str = "mamba2.dt_bias";
/// Canonical tensor name for Mamba-2 log state-decay (`A_log`).
pub const TENSOR_MAMBA2_A_LOG: &str = "mamba2.A_log";
/// Canonical tensor name for Mamba-2 skip weight (`D`).
pub const TENSOR_MAMBA2_D: &str = "mamba2.D";
/// Canonical tensor name for Mamba-2 output projection (`out_proj.weight`).
pub const TENSOR_MAMBA2_OUT_PROJ: &str = "mamba2.out_proj.weight";

/// Canonical tensor name for RWKV-7 per-channel log decay (`time_decay`).
pub const TENSOR_RWKV7_TIME_DECAY: &str = "rwkv7.time_decay";
/// Canonical tensor name for RWKV-7 per-channel in-context bonus (`time_first`).
pub const TENSOR_RWKV7_TIME_FIRST: &str = "rwkv7.time_first";
/// Canonical tensor name for RWKV-7 time-mix token-shift factor (`time_mix`).
pub const TENSOR_RWKV7_TIME_MIX: &str = "rwkv7.time_mix";
/// Canonical tensor name for RWKV-7 receptance projection (`r_proj.weight`).
pub const TENSOR_RWKV7_R_PROJ: &str = "rwkv7.r_proj.weight";
/// Canonical tensor name for RWKV-7 key projection (`k_proj.weight`).
pub const TENSOR_RWKV7_K_PROJ: &str = "rwkv7.k_proj.weight";
/// Canonical tensor name for RWKV-7 value projection (`v_proj.weight`).
pub const TENSOR_RWKV7_V_PROJ: &str = "rwkv7.v_proj.weight";
/// Canonical tensor name for RWKV-7 output projection (`o_proj.weight`).
pub const TENSOR_RWKV7_O_PROJ: &str = "rwkv7.o_proj.weight";
/// Canonical tensor name for RWKV-7 channel-mix token-shift factor (`channel_mix_k`).
pub const TENSOR_RWKV7_CHANNEL_MIX_K: &str = "rwkv7.channel_mix_k";
/// Canonical tensor name for RWKV-7 channel-mix key projection (`cm_key.weight`).
pub const TENSOR_RWKV7_CM_KEY_PROJ: &str = "rwkv7.cm_key.weight";
/// Canonical tensor name for RWKV-7 channel-mix value projection (`cm_value.weight`).
pub const TENSOR_RWKV7_CM_VALUE_PROJ: &str = "rwkv7.cm_value.weight";
/// Canonical tensor name for RWKV-7 optional channel-mix receptance gate (`cm_receptance.weight`).
pub const TENSOR_RWKV7_CM_RECEPTANCE_PROJ: &str = "rwkv7.cm_receptance.weight";

/// Numerical floor for `L_2` normalization in recurrent steps.
const RECURRENT_NORM_EPS: f32 = 1e-6;
/// Threshold above which `softplus(x) = ln(1 + exp(x))` is linear to avoid overflow.
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
const DEFAULT_MAMBA2_PREFIX: &str = "mamba2";
const DEFAULT_MAMBA2_TAP_BASE: f32 = 0.5;
const DEFAULT_MAMBA2_ALOG_STEP: f32 = 0.25;
const DEFAULT_MAMBA2_DT_BIAS: f32 = -1.5;
const DEFAULT_MAMBA2_D_SKIP: f32 = 0.1;

/// Unified interface for recurrent / state-space / linear-attention layer states (`L137.G.1`).
pub trait RecurrentLayerState: Send + Sync {
    /// Total byte footprint of the recurrent (and any bundled short-convolution / token-shift) state.
    fn state_bytes(&self) -> usize;
    /// Serialize the current recurrent state into a deterministic little-endian byte snapshot.
    fn snapshot_bytes(&self) -> Vec<u8>;
    /// Restore the recurrent state from a snapshot previously produced by [`Self::snapshot_bytes`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `bytes.len() != self.state_bytes()`.
    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<()>;
    /// Reset all recurrent and convolution/token-shift state buffers back to zero.
    fn reset(&mut self);
    /// Advance the recurrent state by a single token `x` (`[dim]`) and write the readout into `out` (`[dim]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` or `out` dimensions do not match the state geometry.
    fn step_token(&mut self, x: &[f32], out: &mut [f32]) -> Result<()>;

    /// Advance the recurrent state by a single token `x` (`[dim]`) on GPU via `registry` (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions mismatch or GPU dispatch fails.
    fn step_token_gpu(
        &mut self,
        registry: &flm_ops::registry::KernelRegistry,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    /// Advance the recurrent state on GPU across a contiguous chunk of `seq_len` tokens (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if `seq_len == 0` or GPU dispatch fails.
    fn step_chunk_gpu(
        &mut self,
        registry: &flm_ops::registry::KernelRegistry,
        x_chunk: &[f32],
        seq_len: usize,
        out_chunk: &mut [f32],
    ) -> Result<()> {
        if seq_len == 0 {
            return Err(Error::InvalidShape(
                "RecurrentLayerState::step_chunk_gpu requires seq_len > 0".to_owned(),
            ));
        }
        if !x_chunk.len().is_multiple_of(seq_len) || !out_chunk.len().is_multiple_of(seq_len) {
            return Err(Error::InvalidShape(format!(
                "RecurrentLayerState::step_chunk_gpu slice lengths ({}, {}) must be multiples of seq_len ({seq_len})",
                x_chunk.len(),
                out_chunk.len()
            )));
        }
        let in_dim = x_chunk.len().div_euclid(seq_len);
        let out_dim = out_chunk.len().div_euclid(seq_len);
        for (x_tok, out_tok) in x_chunk
            .chunks_exact(in_dim)
            .zip(out_chunk.chunks_exact_mut(out_dim))
        {
            self.step_token_gpu(registry, x_tok, out_tok)?;
        }
        Ok(())
    }

    /// Advance the recurrent state across a contiguous chunk of `seq_len` tokens (`[seq_len, dim]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `seq_len == 0` or slice lengths do not match `seq_len * dim`.
    fn step_chunk(&mut self, x_chunk: &[f32], seq_len: usize, out_chunk: &mut [f32]) -> Result<()> {
        if seq_len == 0 {
            return Err(Error::InvalidShape(
                "RecurrentLayerState::step_chunk requires seq_len > 0".to_owned(),
            ));
        }
        if !x_chunk.len().is_multiple_of(seq_len) || !out_chunk.len().is_multiple_of(seq_len) {
            return Err(Error::InvalidShape(format!(
                "RecurrentLayerState::step_chunk slice lengths ({}, {}) must be multiples of seq_len ({seq_len})",
                x_chunk.len(),
                out_chunk.len()
            )));
        }
        let in_dim = x_chunk.len().div_euclid(seq_len);
        let out_dim = out_chunk.len().div_euclid(seq_len);
        for (x_tok, out_tok) in x_chunk
            .chunks_exact(in_dim)
            .zip(out_chunk.chunks_exact_mut(out_dim))
        {
            self.step_token(x_tok, out_tok)?;
        }
        Ok(())
    }

    /// Canonical recurrent family identifier (`"kda"`, `"mamba2_ssd"`, `"rwkv7"`).
    fn family_name(&self) -> &'static str;
    /// Alias for [`Self::state_bytes`] (`docs/design/llama_cpp_parity.md` §7.2).
    fn bytes(&self) -> usize {
        self.state_bytes()
    }
    /// Alias for [`Self::snapshot_bytes`] (`docs/design/llama_cpp_parity.md` §7.2).
    fn snapshot(&self) -> Vec<u8> {
        self.snapshot_bytes()
    }
    /// Alias for [`Self::restore_bytes`] (`docs/design/llama_cpp_parity.md` §7.2).
    ///
    /// # Errors
    /// Propagates errors from [`Self::restore_bytes`].
    fn restore(&mut self, bytes: &[u8]) -> Result<()> {
        self.restore_bytes(bytes)
    }
    /// Alias for [`Self::step_chunk`] (`docs/design/llama_cpp_parity.md` §7.2).
    ///
    /// # Errors
    /// Propagates errors from [`Self::step_chunk`].
    fn advance_batch(
        &mut self,
        x_chunk: &[f32],
        seq_len: usize,
        out_chunk: &mut [f32],
    ) -> Result<()> {
        self.step_chunk(x_chunk, seq_len, out_chunk)
    }
}

fn write_f32_slice_le(src: &[f32], dst: &mut Vec<u8>) {
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_f32_slice_le(bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = dst.len().saturating_mul(size_of::<f32>());
    if bytes.len() != expected {
        return Err(Error::InvalidShape(format!(
            "RecurrentLayerState::restore_bytes byte length ({}) != expected ({expected})",
            bytes.len()
        )));
    }
    for (slot, &arr) in dst.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *slot = f32::from_le_bytes(arr);
    }
    Ok(())
}

fn matvec_row_major_f32_into(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    out: &mut [f32],
) {
    for (dst, row) in out
        .iter_mut()
        .zip(weight.chunks_exact(in_dim))
        .take(out_dim)
    {
        *dst = row.iter().zip(x.iter()).map(|(&w, &v)| w * v).sum();
    }
}

fn find_prefixed_tensor(
    st: &SafeTensors,
    pfx: &str,
    canonical: &str,
    short: &str,
    alt: &str,
) -> Result<Option<(String, Vec<f32>)>> {
    for name in [
        format!("{pfx}.{short}"),
        canonical.to_owned(),
        short.to_owned(),
        format!("{pfx}.{alt}"),
    ] {
        if st.desc(&name).is_some() {
            return Ok(Some((name.clone(), load_tensor_as_f32(st, &name)?)));
        }
    }
    Ok(None)
}

fn require_prefixed_tensor(
    st: &SafeTensors,
    pfx: &str,
    canonical: &str,
    short: &str,
    alt: &str,
    expected_len: usize,
) -> Result<Vec<f32>> {
    if let Some((name, vals)) = find_prefixed_tensor(st, pfx, canonical, short, alt)? {
        if vals.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "Recurrent safetensors tensor '{name}' has {} elements, expected {expected_len}",
                vals.len()
            )));
        }
        return Ok(vals);
    }
    Err(Error::MissingTensor(canonical.to_owned()))
}

mod kda_state;

/// Learned checkpoint weights for a `Mamba-2` State Space Duality (`SSD`) layer (`L168.A.4`).
#[derive(Debug, Clone)]
pub struct Mamba2LayerWeights {
    /// Number of SSM heads (`H`).
    pub num_heads: usize,
    /// Per-head channel dimension (`P`).
    pub head_dim: usize,
    /// SSM state expansion dimension (`N`).
    pub d_state: usize,
    /// Causal 1D convolution kernel size (`K_conv`).
    pub conv_kernel: usize,
    /// Input projection matrix `in_proj` (`[in_proj_rows, num_heads * head_dim]`).
    pub in_proj: Vec<f32>,
    /// Depthwise causal 1D convolution weights `conv1d` (`[num_heads * head_dim, conv_kernel]`).
    pub conv1d: Vec<f32>,
    /// Step-size projection matrix `dt_proj` (`[num_heads, head_dim]`, `[num_heads, d_inner]`, or `[num_heads]`).
    pub dt_proj: Vec<f32>,
    /// Per-head step-size bias (`[num_heads]`).
    pub dt_bias: Vec<f32>,
    /// Per-head log decay parameter `A_log` (`[num_heads]`).
    pub a_log: Vec<f32>,
    /// Per-head skip connection weight `D` (`[num_heads]`).
    pub d_skip: Vec<f32>,
    /// Output projection matrix `out_proj` (`[num_heads * head_dim, num_heads * head_dim]`).
    pub out_proj: Vec<f32>,
}

impl Mamba2LayerWeights {
    /// Load [`Mamba2LayerWeights`] from a `.safetensors` byte slice (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if any of `in_proj`, `conv1d`, `dt_proj`, `A_log`, `D`,
    /// or `out_proj` are missing, or [`Error::InvalidShape`] on dimension mismatch.
    pub fn from_safetensors(
        bytes: &[u8],
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::load_from_safetensors(&st, prefix, num_heads, head_dim, d_state, conv_kernel)
    }

    /// Load [`Mamba2LayerWeights`] from a parsed [`SafeTensors`] archive (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if required tensors are absent or [`Error::InvalidShape`]
    /// if tensor dimensions do not match `(num_heads, head_dim, d_state, conv_kernel)`.
    pub fn load_from_safetensors(
        st: &SafeTensors,
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Result<Self> {
        if num_heads == 0 || head_dim == 0 || d_state == 0 || conv_kernel < 2 {
            return Err(Error::InvalidShape(
                "Mamba2LayerWeights requires non-zero num_heads, head_dim, d_state, and conv_kernel >= 2".to_owned(),
            ));
        }
        let d_inner = num_heads * head_dim;
        let raw_pfx = match prefix {
            Some(p) => p,
            None => DEFAULT_MAMBA2_PREFIX,
        };
        let pfx = raw_pfx.trim_end_matches('.');

        let Some((in_name, in_proj)) = find_prefixed_tensor(
            st,
            pfx,
            TENSOR_MAMBA2_IN_PROJ,
            "in_proj.weight",
            "ssm_in.weight",
        )?
        else {
            return Err(Error::MissingTensor(TENSOR_MAMBA2_IN_PROJ.to_owned()));
        };
        let valid_in_rows = [
            d_inner,
            2 * d_inner,
            2 * d_inner + 2 * num_heads * d_state + num_heads,
        ];
        if in_proj.is_empty()
            || !in_proj.len().is_multiple_of(d_inner)
            || !valid_in_rows.contains(&in_proj.len().div_euclid(d_inner))
        {
            return Err(Error::InvalidShape(format!(
                "Mamba2 tensor '{in_name}' has {} elements, incompatible with d_inner={d_inner}",
                in_proj.len()
            )));
        }

        let conv1d = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_MAMBA2_CONV1D,
            "conv1d.weight",
            "ssm_conv1d.weight",
            d_inner * conv_kernel,
        )?;
        let Some((dt_name, dt_proj)) = find_prefixed_tensor(
            st,
            pfx,
            TENSOR_MAMBA2_DT_PROJ,
            "dt_proj.weight",
            "ssm_dt.weight",
        )?
        else {
            return Err(Error::MissingTensor(TENSOR_MAMBA2_DT_PROJ.to_owned()));
        };
        let valid_dt_lens = [num_heads, num_heads * head_dim, num_heads * d_inner];
        if !valid_dt_lens.contains(&dt_proj.len()) {
            return Err(Error::InvalidShape(format!(
                "Mamba2 tensor '{dt_name}' has {} elements, expected one of {valid_dt_lens:?}",
                dt_proj.len()
            )));
        }

        let dt_bias = match find_prefixed_tensor(
            st,
            pfx,
            TENSOR_MAMBA2_DT_BIAS,
            "dt_bias",
            "dt_proj.bias",
        )? {
            Some((b_name, b_vals)) if b_vals.len() != num_heads => {
                return Err(Error::InvalidShape(format!(
                    "Mamba2 tensor '{b_name}' has {} elements, expected {num_heads}",
                    b_vals.len()
                )));
            }
            Some((_, b_vals)) => b_vals,
            None => vec![0.0_f32; num_heads],
        };

        let a_log =
            require_prefixed_tensor(st, pfx, TENSOR_MAMBA2_A_LOG, "A_log", "ssm_a", num_heads)?;
        let d_skip = require_prefixed_tensor(st, pfx, TENSOR_MAMBA2_D, "D", "ssm_d", num_heads)?;
        let out_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_MAMBA2_OUT_PROJ,
            "out_proj.weight",
            "ssm_out.weight",
            d_inner * d_inner,
        )?;

        Ok(Self {
            num_heads,
            head_dim,
            d_state,
            conv_kernel,
            in_proj,
            conv1d,
            dt_proj,
            dt_bias,
            a_log,
            d_skip,
            out_proj,
        })
    }
}

#[derive(Debug, Clone, Default)]
struct Mamba2StepScratch {
    projected: Vec<f32>,
    u_silu: Vec<f32>,
    y_inner: Vec<f32>,
}

impl Mamba2StepScratch {
    fn with_dims(d_inner: usize, in_rows: usize) -> Self {
        Self {
            projected: vec![0.0_f32; in_rows.max(d_inner)],
            u_silu: vec![0.0_f32; d_inner],
            y_inner: vec![0.0_f32; d_inner],
        }
    }

    fn ensure_dims(&mut self, d_inner: usize, in_rows: usize) {
        let req_proj = in_rows.max(d_inner);
        if self.projected.len() < req_proj {
            self.projected.resize(req_proj, 0.0);
        }
        if self.u_silu.len() < d_inner {
            self.u_silu.resize(d_inner, 0.0);
        }
        if self.y_inner.len() < d_inner {
            self.y_inner.resize(d_inner, 0.0);
        }
    }
}

/// State Space Duality (`SSD`) recurrent state for `Mamba-2` and hybrid SSMs (`L137.G.1`, `L168.A.4`).
#[derive(Debug, Clone)]
pub struct Mamba2SsdState {
    /// Number of SSM heads (`H`).
    pub num_heads: usize,
    /// Per-head channel dimension (`P`).
    pub head_dim: usize,
    /// SSM state expansion dimension (`N`).
    pub d_state: usize,
    /// Causal 1D convolution kernel size (`K_conv`, default `4`).
    pub conv_kernel: usize,
    /// Rolling convolution history state (`[conv_kernel - 1, num_heads * head_dim]`).
    pub conv_state: Vec<f32>,
    /// Per-head SSD state tensor (`[num_heads, head_dim, d_state]`).
    pub ssm_state: Vec<f32>,
    /// Depthwise causal 1D convolution weights (`[num_heads * head_dim, conv_kernel]`).
    pub conv_weights: Vec<f32>,
    /// Per-head log decay parameter (`A_log` in `R^H`).
    pub a_log: Vec<f32>,
    /// Per-head step-size bias (`dt_bias` in `R^H`).
    pub dt_bias: Vec<f32>,
    /// Per-head skip connection weight (`D` in `R^H`).
    pub d_skip: Vec<f32>,
    /// Optional full checkpoint projection weights (`in_proj`, `dt_proj`, `out_proj`).
    pub layer_weights: Option<Mamba2LayerWeights>,
    pub(crate) gpu_slot: gpu::Mamba2GpuSlot,
    step_scratch: Mamba2StepScratch,
}

impl Mamba2SsdState {
    /// Load a [`Mamba2SsdState`] from a `.safetensors` byte slice (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] or [`Error::InvalidShape`] if checkpoint weights are invalid.
    pub fn from_safetensors(
        bytes: &[u8],
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Result<Self> {
        let w = Mamba2LayerWeights::from_safetensors(
            bytes,
            prefix,
            num_heads,
            head_dim,
            d_state,
            conv_kernel,
        )?;
        Ok(Self::from_layer_weights(w))
    }

    /// Load a [`Mamba2SsdState`] from a parsed [`SafeTensors`] archive (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] or [`Error::InvalidShape`] if checkpoint weights are invalid.
    pub fn load_from_safetensors(
        st: &SafeTensors,
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Result<Self> {
        let w = Mamba2LayerWeights::load_from_safetensors(
            st,
            prefix,
            num_heads,
            head_dim,
            d_state,
            conv_kernel,
        )?;
        Ok(Self::from_layer_weights(w))
    }

    /// Construct a zero-state [`Mamba2SsdState`] bound to learned [`Mamba2LayerWeights`] (`L168.A.4`).
    #[must_use]
    pub fn from_layer_weights(weights: Mamba2LayerWeights) -> Self {
        let h = weights.num_heads.max(1);
        let p = weights.head_dim.max(1);
        let n = weights.d_state.max(1);
        let k = weights.conv_kernel.max(2);
        let d_inner = h * p;
        let in_rows = weights.in_proj.len().div_euclid(d_inner.max(1));
        Self {
            num_heads: h,
            head_dim: p,
            d_state: n,
            conv_kernel: k,
            conv_state: vec![0.0_f32; k.saturating_sub(1) * d_inner],
            ssm_state: vec![0.0_f32; h * p * n],
            conv_weights: weights.conv1d.clone(),
            a_log: weights.a_log.clone(),
            dt_bias: weights.dt_bias.clone(),
            d_skip: weights.d_skip.clone(),
            layer_weights: Some(weights),
            gpu_slot: gpu::Mamba2GpuSlot::new(),
            step_scratch: Mamba2StepScratch::with_dims(d_inner, in_rows),
        }
    }

    /// Create a new seeded [`Mamba2SsdState`] for unit/parity tests with default `conv_kernel = 4`.
    #[must_use]
    pub fn new(num_heads: usize, head_dim: usize, d_state: usize) -> Self {
        Self::with_conv_kernel(num_heads, head_dim, d_state, DEFAULT_MAMBA2_CONV_KERNEL)
    }

    /// Create a new seeded [`Mamba2SsdState`] for unit/parity tests with an explicit `conv_kernel` size.
    #[must_use]
    pub fn new_seeded_for_test(
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Self {
        let heads = num_heads.max(1);
        let p_dim = head_dim.max(1);
        let state_dim = d_state.max(1);
        let k_len = conv_kernel.max(2);
        let d_inner = heads * p_dim;

        let mut conv_weights = vec![0.0_f32; d_inner * k_len];
        for row in conv_weights.chunks_exact_mut(k_len) {
            for (tap, slot) in row.iter_mut().enumerate() {
                let tap_dist = k_len.saturating_sub(1).saturating_sub(tap);
                let exp_i32 = match i32::try_from(tap_dist) {
                    Ok(exp_val) => exp_val,
                    Err(err) => {
                        tracing::debug!(error = %err, "tap_dist i32 overflow");
                        0
                    }
                };
                *slot = DEFAULT_MAMBA2_TAP_BASE.powi(exp_i32);
            }
        }
        let a_log = (0..heads)
            .map(|idx| -(DEFAULT_MAMBA2_ALOG_STEP * dim_to_f32_checked(idx)).ln_1p())
            .collect();
        Self {
            num_heads: heads,
            head_dim: p_dim,
            d_state: state_dim,
            conv_kernel: k_len,
            conv_state: vec![0.0_f32; k_len.saturating_sub(1) * d_inner],
            ssm_state: vec![0.0_f32; heads * p_dim * state_dim],
            conv_weights,
            a_log,
            dt_bias: vec![DEFAULT_MAMBA2_DT_BIAS; heads],
            d_skip: vec![DEFAULT_MAMBA2_D_SKIP; heads],
            layer_weights: None,
            gpu_slot: gpu::Mamba2GpuSlot::new(),
            step_scratch: Mamba2StepScratch::with_dims(d_inner, d_inner),
        }
    }

    /// Create a new zero-initialized [`Mamba2SsdState`] with an explicit `conv_kernel` size.
    #[must_use]
    pub fn with_conv_kernel(
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        conv_kernel: usize,
    ) -> Self {
        Self::new_seeded_for_test(num_heads, head_dim, d_state, conv_kernel)
    }

    /// Total inner projection dimension (`num_heads * head_dim`).
    #[must_use]
    pub const fn inner_dim(&self) -> usize {
        self.num_heads.saturating_mul(self.head_dim)
    }

    /// Bind learned [`Mamba2LayerWeights`] onto this state if not yet attached (preserving existing state when geometry matches).
    pub fn ensure_layer_weights(&mut self, weights: &Mamba2LayerWeights) {
        if self.layer_weights.is_some()
            && self.num_heads == weights.num_heads
            && self.head_dim == weights.head_dim
            && self.d_state == weights.d_state
            && self.conv_kernel == weights.conv_kernel
        {
            return;
        }
        let d_inner = weights.num_heads.saturating_mul(weights.head_dim);
        let expected_conv = weights
            .conv_kernel
            .saturating_sub(1)
            .saturating_mul(d_inner);
        let expected_ssm = d_inner.saturating_mul(weights.d_state);
        self.num_heads = weights.num_heads;
        self.head_dim = weights.head_dim;
        self.d_state = weights.d_state;
        self.conv_kernel = weights.conv_kernel;
        if self.conv_state.len() != expected_conv {
            self.conv_state.clear();
            self.conv_state.resize(expected_conv, 0.0);
        }
        if self.ssm_state.len() != expected_ssm {
            self.ssm_state.clear();
            self.ssm_state.resize(expected_ssm, 0.0);
        }
        let in_rows = weights.in_proj.len().div_euclid(d_inner.max(1));
        self.conv_weights.clone_from(&weights.conv1d);
        self.a_log.clone_from(&weights.a_log);
        self.dt_bias.clone_from(&weights.dt_bias);
        self.d_skip.clone_from(&weights.d_skip);
        self.layer_weights = Some(weights.clone());
        self.step_scratch.ensure_dims(d_inner, in_rows);
        self.gpu_slot.invalidate();
    }

    /// Return whether any host state element is `NaN`.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        self.conv_state.iter().any(|v| v.is_nan()) || self.ssm_state.iter().any(|v| v.is_nan())
    }

    /// Return whether a GPU recurrent slot is currently allocated.
    #[must_use]
    pub fn has_device_allocation(&self) -> bool {
        self.gpu_slot.is_allocated()
    }

    /// Release any GPU recurrent slot while keeping host state intact.
    pub fn detach_device(&mut self) {
        self.gpu_slot.invalidate();
    }

    /// Lazily synchronize any dirty on-device GPU recurrent state back into host vectors (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] or [`Error::InvalidShape`] if device readback fails.
    pub fn sync_from_device(&mut self) -> Result<()> {
        if let Some((conv, ssm)) = self
            .gpu_slot
            .take_dirty_host_state(self.conv_state.len(), self.ssm_state.len())?
        {
            self.conv_state.copy_from_slice(&conv);
            self.ssm_state.copy_from_slice(&ssm);
        }
        Ok(())
    }

    fn step_conv_silu_slice(
        conv_state: &mut [f32],
        conv_weights: &[f32],
        conv_kernel: usize,
        d_inner: usize,
        x: &[f32],
        conv_out: &mut [f32],
    ) -> Result<()> {
        let frames = conv_kernel.saturating_sub(1);
        for (ch, ((w_row, &x_ch), out_slot)) in conv_weights
            .chunks_exact(conv_kernel)
            .zip(x.iter())
            .zip(conv_out.iter_mut())
            .enumerate()
            .take(d_inner)
        {
            let mut sum = 0.0_f32;
            for (f, &w_f) in w_row.iter().enumerate().take(frames) {
                let hist = *conv_state.get(f * d_inner + ch).ok_or_else(|| {
                    Error::InvalidShape("Mamba2SsdState::step_conv_silu conv_state OOB".to_owned())
                })?;
                sum += hist * w_f;
            }
            let w_cur = *w_row.get(frames).ok_or_else(|| {
                Error::InvalidShape("Mamba2SsdState::step_conv_silu conv_weights OOB".to_owned())
            })?;
            sum += x_ch * w_cur;

            for f in 0..frames.saturating_sub(1) {
                let next_val = *conv_state.get((f + 1) * d_inner + ch).ok_or_else(|| {
                    Error::InvalidShape("Mamba2SsdState::step_conv_silu shift read OOB".to_owned())
                })?;
                let slot = conv_state.get_mut(f * d_inner + ch).ok_or_else(|| {
                    Error::InvalidShape("Mamba2SsdState::step_conv_silu shift write OOB".to_owned())
                })?;
                *slot = next_val;
            }
            if frames > 0 {
                let slot = conv_state
                    .get_mut((frames - 1) * d_inner + ch)
                    .ok_or_else(|| {
                        Error::InvalidShape(
                            "Mamba2SsdState::step_conv_silu tail write OOB".to_owned(),
                        )
                    })?;
                *slot = x_ch;
            }
            *out_slot = sum / (1.0_f32 + (-sum).exp());
        }
        Ok(())
    }

    fn compute_head_dt_from_parts(
        num_heads: usize,
        p_dim: usize,
        d_inner: usize,
        layer_weights: Option<&Mamba2LayerWeights>,
        dt_bias: &[f32],
        h: usize,
        (u_silu, u_head, dt_in): (&[f32], &[f32], Option<f32>),
    ) -> Result<f32> {
        let raw = if let Some(lw) = layer_weights {
            if lw.dt_proj.len() == num_heads * d_inner {
                let row = lw
                    .dt_proj
                    .get(h * d_inner..(h + 1) * d_inner)
                    .ok_or_else(|| {
                        Error::InvalidShape("Mamba2 dt_proj d_inner row OOB".to_owned())
                    })?;
                row.iter().zip(u_silu.iter()).map(|(&w, &u)| w * u).sum()
            } else if lw.dt_proj.len() == num_heads * p_dim {
                let row = lw.dt_proj.get(h * p_dim..(h + 1) * p_dim).ok_or_else(|| {
                    Error::InvalidShape("Mamba2 dt_proj p_dim row OOB".to_owned())
                })?;
                row.iter().zip(u_head.iter()).map(|(&w, &u)| w * u).sum()
            } else {
                let w_h = *lw
                    .dt_proj
                    .get(h)
                    .ok_or_else(|| Error::InvalidShape("Mamba2 dt_proj head OOB".to_owned()))?;
                let base = match dt_in {
                    Some(v) => v,
                    None => u_head.iter().copied().sum::<f32>() / dim_to_f32_checked(p_dim),
                };
                w_h * base
            }
        } else {
            u_head.iter().copied().sum::<f32>() / dim_to_f32_checked(p_dim)
        };
        let bias = *dt_bias
            .get(h)
            .ok_or_else(|| Error::InvalidShape("Mamba2 dt_bias head OOB".to_owned()))?;
        let dt_pre = raw + bias;
        if dt_pre > SOFTPLUS_LINEAR_THRESHOLD {
            Ok(dt_pre)
        } else {
            Ok(dt_pre.exp().ln_1p())
        }
    }
}

impl RecurrentLayerState for Mamba2SsdState {
    fn state_bytes(&self) -> usize {
        (self.conv_state.len() + self.ssm_state.len()).saturating_mul(size_of::<f32>())
    }

    fn snapshot_bytes(&self) -> Vec<u8> {
        if let Some((conv, ssm)) = self
            .gpu_slot
            .peek_dirty_host_state(self.conv_state.len(), self.ssm_state.len())
        {
            let mut out = Vec::with_capacity(self.state_bytes());
            write_f32_slice_le(&conv, &mut out);
            write_f32_slice_le(&ssm, &mut out);
            return out;
        }
        let mut out = Vec::with_capacity(self.state_bytes());
        write_f32_slice_le(&self.conv_state, &mut out);
        write_f32_slice_le(&self.ssm_state, &mut out);
        out
    }

    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let conv_bytes = self.conv_state.len().saturating_mul(size_of::<f32>());
        let total_bytes = self.state_bytes();
        if bytes.len() != total_bytes {
            return Err(Error::InvalidShape(format!(
                "Mamba2SsdState::restore_bytes byte length ({}) != expected ({total_bytes})",
                bytes.len()
            )));
        }
        let (conv_slice, ssm_slice) = bytes.split_at(conv_bytes);
        read_f32_slice_le(conv_slice, &mut self.conv_state)?;
        read_f32_slice_le(ssm_slice, &mut self.ssm_state)?;
        self.gpu_slot.invalidate();
        Ok(())
    }

    fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
        self.gpu_slot.invalidate();
    }

    fn step_token(&mut self, x: &[f32], out: &mut [f32]) -> Result<()> {
        self.sync_from_device()?;
        self.gpu_slot.invalidate();
        let d_inner = self.inner_dim();
        if x.len() != d_inner || out.len() != d_inner {
            return Err(Error::InvalidShape(format!(
                "Mamba2SsdState::step_token expected dim {d_inner}, got x={} out={}",
                x.len(),
                out.len()
            )));
        }

        let in_rows = self
            .layer_weights
            .as_ref()
            .map_or(d_inner, |lw| lw.in_proj.len().div_euclid(d_inner.max(1)));
        self.step_scratch.ensure_dims(d_inner, in_rows);

        let Mamba2StepScratch {
            ref mut projected,
            ref mut u_silu,
            ref mut y_inner,
        } = self.step_scratch;
        let u_silu = u_silu
            .get_mut(..d_inner)
            .ok_or_else(|| Error::InvalidShape("Mamba2 u_silu scratch OOB".to_owned()))?;
        let y_inner = y_inner
            .get_mut(..d_inner)
            .ok_or_else(|| Error::InvalidShape("Mamba2 y_inner scratch OOB".to_owned()))?;
        y_inner.fill(0.0);

        let n_dim = self.d_state;
        let full_rows = 2 * d_inner + 2 * self.num_heads * n_dim + self.num_heads;
        let (z_gate, x_conv, b_proj, c_proj, dt_in) =
            if let Some(ref lw) = self.layer_weights {
                let proj_slice = projected.get_mut(..in_rows).ok_or_else(|| {
                    Error::InvalidShape("Mamba2 projected scratch OOB".to_owned())
                })?;
                matvec_row_major_f32_into(&lw.in_proj, in_rows, d_inner, x, proj_slice);
                let proj_ro = &*proj_slice;
                if in_rows == full_rows {
                    let b_start = 2 * d_inner;
                    let c_start = b_start + self.num_heads * n_dim;
                    let dt_start = c_start + self.num_heads * n_dim;
                    (
                        Some(
                            proj_ro.get(0..d_inner).ok_or_else(|| {
                                Error::InvalidShape("Mamba2 z_gate OOB".to_owned())
                            })?,
                        ),
                        proj_ro
                            .get(d_inner..2 * d_inner)
                            .ok_or_else(|| Error::InvalidShape("Mamba2 x_conv OOB".to_owned()))?,
                        Some(
                            proj_ro.get(b_start..c_start).ok_or_else(|| {
                                Error::InvalidShape("Mamba2 b_proj OOB".to_owned())
                            })?,
                        ),
                        Some(
                            proj_ro.get(c_start..dt_start).ok_or_else(|| {
                                Error::InvalidShape("Mamba2 c_proj OOB".to_owned())
                            })?,
                        ),
                        Some(
                            proj_ro.get(dt_start..).ok_or_else(|| {
                                Error::InvalidShape("Mamba2 dt_in OOB".to_owned())
                            })?,
                        ),
                    )
                } else if in_rows == 2 * d_inner {
                    (
                        Some(proj_ro.get(0..d_inner).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 z_gate 2x OOB".to_owned())
                        })?),
                        proj_ro.get(d_inner..2 * d_inner).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 x_conv 2x OOB".to_owned())
                        })?,
                        None,
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        proj_ro.get(..d_inner).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 x_conv 1x OOB".to_owned())
                        })?,
                        None,
                        None,
                        None,
                    )
                }
            } else {
                (None, x, None, None, None)
            };

        Self::step_conv_silu_slice(
            &mut self.conv_state,
            &self.conv_weights,
            self.conv_kernel,
            d_inner,
            x_conv,
            u_silu,
        )?;

        let p_dim = self.head_dim;
        let inv_n = 1.0_f32 / dim_to_f32_checked(n_dim).sqrt();

        for h in 0..self.num_heads {
            let u_head = u_silu
                .get(h * p_dim..(h + 1) * p_dim)
                .ok_or_else(|| Error::InvalidShape("Mamba2 u_head slice OOB".to_owned()))?;
            let dt_in_h = match dt_in {
                Some(v) => Some(
                    *v.get(h)
                        .ok_or_else(|| Error::InvalidShape("Mamba2 dt_in head OOB".to_owned()))?,
                ),
                None => None,
            };
            let dt = Self::compute_head_dt_from_parts(
                self.num_heads,
                p_dim,
                d_inner,
                self.layer_weights.as_ref(),
                &self.dt_bias,
                h,
                (u_silu, u_head, dt_in_h),
            )?;
            let a_log_h = *self
                .a_log
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Mamba2 a_log head OOB".to_owned()))?;
            let d_a = (dt * (-a_log_h.exp())).exp();
            let d_skip = *self
                .d_skip
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Mamba2 d_skip head OOB".to_owned()))?;

            let y_head = y_inner
                .get_mut(h * p_dim..(h + 1) * p_dim)
                .ok_or_else(|| Error::InvalidShape("Mamba2 y_head slice OOB".to_owned()))?;
            let ssm_head = self
                .ssm_state
                .get_mut(h * p_dim * n_dim..(h + 1) * p_dim * n_dim)
                .ok_or_else(|| Error::InvalidShape("Mamba2 ssm_head slice OOB".to_owned()))?;

            for ((p, (&u_p, out_p)), s_row) in u_head
                .iter()
                .zip(y_head.iter_mut())
                .enumerate()
                .zip(ssm_head.chunks_exact_mut(n_dim))
            {
                let mut acc = d_skip * u_p;
                for (n, s_elem) in s_row.iter_mut().enumerate() {
                    let b_n = if let Some(bp) = b_proj {
                        *bp.get(h * n_dim + n).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 b_proj elem OOB".to_owned())
                        })?
                    } else {
                        let u_rot = *u_head.get((p + n) % p_dim).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 b_rot elem OOB".to_owned())
                        })?;
                        u_rot * inv_n
                    };
                    let c_n = if let Some(cp) = c_proj {
                        *cp.get(h * n_dim + n).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 c_proj elem OOB".to_owned())
                        })?
                    } else {
                        let u_rot = *u_head.get((p + 2 * n + 1) % p_dim).ok_or_else(|| {
                            Error::InvalidShape("Mamba2 c_rot elem OOB".to_owned())
                        })?;
                        u_rot * inv_n
                    };
                    let new_s = (*s_elem) * d_a + dt * u_p * b_n;
                    *s_elem = new_s;
                    acc += new_s * c_n;
                }
                *out_p = acc;
            }
        }

        if let Some(z_vec) = z_gate {
            for (y_val, &z_val) in y_inner.iter_mut().zip(z_vec.iter()) {
                *y_val *= z_val / (1.0_f32 + (-z_val).exp());
            }
        }

        if let Some(ref lw) = self.layer_weights {
            matvec_row_major_f32_into(&lw.out_proj, d_inner, d_inner, y_inner, out);
        } else {
            out.copy_from_slice(y_inner);
        }
        Ok(())
    }

    fn family_name(&self) -> &'static str {
        "mamba2_ssd"
    }

    fn step_token_gpu(
        &mut self,
        registry: &flm_ops::registry::KernelRegistry,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        Self::step_token_gpu(self, registry, x, out)
    }
}

mod gpu;
mod rwkv7;
mod rwkv7_gpu;
#[cfg(test)]
mod tests;
pub use rwkv7::*;
