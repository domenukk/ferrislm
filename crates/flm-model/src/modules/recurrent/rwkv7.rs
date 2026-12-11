//! RWKV-7 recurrent layer weights, state, and architecture builders.

use serde::{Deserialize, Serialize};

use super::{
    ArchId, DEFAULT_MAMBA2_CONV_KERNEL, DEFAULT_MAMBA2_D_STATE, Error, KdaRecurrentState,
    Mamba2SsdState, RecurrentLayerState, Result, SafeTensors, TENSOR_RWKV7_CHANNEL_MIX_K,
    TENSOR_RWKV7_CM_KEY_PROJ, TENSOR_RWKV7_CM_RECEPTANCE_PROJ, TENSOR_RWKV7_CM_VALUE_PROJ,
    TENSOR_RWKV7_K_PROJ, TENSOR_RWKV7_O_PROJ, TENSOR_RWKV7_R_PROJ, TENSOR_RWKV7_TIME_DECAY,
    TENSOR_RWKV7_TIME_FIRST, TENSOR_RWKV7_TIME_MIX, TENSOR_RWKV7_V_PROJ, dim_to_f32_checked,
    find_prefixed_tensor, matvec_row_major_f32_into, read_f32_slice_le, require_prefixed_tensor,
    write_f32_slice_le,
};

const DEFAULT_RWKV7_PREFIX: &str = "rwkv7";
const DEFAULT_RWKV7_INIT_DECAY_BASE: f32 = -0.5;
const DEFAULT_RWKV7_INIT_DECAY_STEP: f32 = 0.02;
const DEFAULT_RWKV7_INIT_FIRST: f32 = 0.15;
const DEFAULT_RWKV7_INIT_MIX: f32 = 0.65;
const DEFAULT_RWKV7_CM_CUR_WEIGHT: f32 = 0.85;
const DEFAULT_RWKV7_CM_PREV_WEIGHT: f32 = 0.15;
const RWKV7_SA_ALPHA: f32 = -0.15;
const RWKV7_KEY_ROTATION_OFFSET: usize = 2;

/// Strongly-typed configuration fields for resolving a recurrent or hybrid layer state (`L137.G.1`, `L172.D.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rwkv7ConfigFields {
    /// Optional `HuggingFace` `model_type` identifier (e.g. `"rwkv7"`, `"mamba2"`, `"qwen3_next"`).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Optional `HuggingFace` `architectures` class list.
    #[serde(default)]
    pub architectures: Vec<String>,
    /// Model hidden channel dimension (`hidden_size` or `n_embd`).
    #[serde(default, alias = "n_embd")]
    pub hidden_size: Option<usize>,
    /// Number of recurrent / attention heads (`num_attention_heads`, `num_heads`, or `n_head`).
    #[serde(default, alias = "num_heads", alias = "n_head")]
    pub num_attention_heads: Option<usize>,
    /// Per-head state dimension (`head_dim` or `head_size`).
    #[serde(default, alias = "head_size")]
    pub head_dim: Option<usize>,
    /// Optional SSM state expansion dimension (`state_size`, `d_state`, or `ssm_state_size`).
    #[serde(default, alias = "d_state", alias = "ssm_state_size")]
    pub state_size: Option<usize>,
}

impl Rwkv7ConfigFields {
    /// Parse [`Rwkv7ConfigFields`] from a UTF-8 JSON configuration payload.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `json_text` is not valid JSON matching [`Rwkv7ConfigFields`].
    pub fn from_json_str(json_text: &str) -> Result<Self> {
        serde_json::from_str(json_text)
            .map_err(|err| Error::Config(format!("invalid recurrent config JSON: {err}")))
    }
}

#[derive(Debug, Clone, Default)]
struct Rwkv7StepScratch {
    x_mixed: Vec<f32>,
    receptance: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    wkv_out: Vec<f32>,
    tm_out: Vec<f32>,
    cm_in: Vec<f32>,
    k_pre: Vec<f32>,
    cm_val: Vec<f32>,
    rec: Vec<f32>,
}

impl Rwkv7StepScratch {
    fn with_dims(channels: usize, cm_inter: usize) -> Self {
        Self {
            x_mixed: vec![0.0_f32; channels],
            receptance: vec![0.0_f32; channels],
            key: vec![0.0_f32; channels],
            value: vec![0.0_f32; channels],
            wkv_out: vec![0.0_f32; channels],
            tm_out: vec![0.0_f32; channels],
            cm_in: vec![0.0_f32; channels],
            k_pre: vec![0.0_f32; cm_inter.max(channels)],
            cm_val: vec![0.0_f32; channels],
            rec: vec![0.0_f32; channels],
        }
    }

    fn ensure_dims(&mut self, channels: usize, cm_inter: usize) {
        for buf in [
            &mut self.x_mixed,
            &mut self.receptance,
            &mut self.key,
            &mut self.value,
            &mut self.wkv_out,
            &mut self.tm_out,
            &mut self.cm_in,
            &mut self.cm_val,
            &mut self.rec,
        ] {
            if buf.len() < channels {
                buf.resize(channels, 0.0);
            }
        }
        let req_inter = cm_inter.max(channels);
        if self.k_pre.len() < req_inter {
            self.k_pre.resize(req_inter, 0.0);
        }
    }
}

/// Learned checkpoint weights for an `RWKV-7` time-mix + channel-mix recurrent layer (`L168.A.4`).
#[derive(Debug, Clone)]
pub struct Rwkv7LayerWeights {
    /// Number of WKV heads (`H`).
    pub num_heads: usize,
    /// Per-head dimension (`D`).
    pub head_dim: usize,
    /// Channel-mix FFN intermediate dimension (`D_ffn`).
    pub cm_intermediate: usize,
    /// Per-channel log decay parameter (`[num_heads * head_dim]`).
    pub time_decay: Vec<f32>,
    /// Per-channel in-context bonus weight `u` (`[num_heads * head_dim]`).
    pub time_first: Vec<f32>,
    /// Time-mix token-shift interpolation factor `mu` (`[num_heads * head_dim]`).
    pub time_mix: Vec<f32>,
    /// Time-mix receptance projection `r_proj` (`[channels, channels]`).
    pub r_proj: Vec<f32>,
    /// Time-mix key projection `k_proj` (`[channels, channels]`).
    pub k_proj: Vec<f32>,
    /// Time-mix value projection `v_proj` (`[channels, channels]`).
    pub v_proj: Vec<f32>,
    /// Time-mix output projection `o_proj` (`[channels, channels]`).
    pub o_proj: Vec<f32>,
    /// Channel-mix token-shift interpolation factor (`[channels]`).
    pub channel_mix_k: Vec<f32>,
    /// Channel-mix key projection (`[cm_intermediate, channels]`).
    pub cm_key_proj: Vec<f32>,
    /// Channel-mix value projection (`[channels, cm_intermediate]`).
    pub cm_value_proj: Vec<f32>,
    /// Optional channel-mix receptance projection (`[channels, channels]`).
    pub cm_receptance_proj: Option<Vec<f32>>,
}

impl Rwkv7LayerWeights {
    /// Load [`Rwkv7LayerWeights`] from a `.safetensors` byte slice (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if required time-mix or channel-mix tensors are absent,
    /// or [`Error::InvalidShape`] on dimension mismatch.
    pub fn from_safetensors(
        bytes: &[u8],
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let st = SafeTensors::from_bytes(bytes)?;
        Self::load_from_safetensors(&st, prefix, num_heads, head_dim)
    }

    /// Load [`Rwkv7LayerWeights`] from a parsed [`SafeTensors`] archive (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if required time-mix or channel-mix tensors are absent,
    /// or [`Error::InvalidShape`] on dimension mismatch.
    pub fn load_from_safetensors(
        st: &SafeTensors,
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if num_heads == 0 || head_dim == 0 {
            return Err(Error::InvalidShape(
                "Rwkv7LayerWeights requires non-zero num_heads and head_dim".to_owned(),
            ));
        }
        let channels = num_heads * head_dim;
        let sq = channels * channels;
        let raw_pfx = match prefix {
            Some(p) => p,
            None => DEFAULT_RWKV7_PREFIX,
        };
        let pfx = raw_pfx.trim_end_matches('.');

        let time_decay = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_TIME_DECAY,
            "time_decay",
            "att.time_decay",
            channels,
        )?;
        let time_first = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_TIME_FIRST,
            "time_first",
            "att.time_first",
            channels,
        )?;
        let time_mix = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_TIME_MIX,
            "time_mix",
            "att.time_mix",
            channels,
        )?;
        let r_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_R_PROJ,
            "r_proj.weight",
            "att.receptance.weight",
            sq,
        )?;
        let k_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_K_PROJ,
            "k_proj.weight",
            "att.key.weight",
            sq,
        )?;
        let v_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_V_PROJ,
            "v_proj.weight",
            "att.value.weight",
            sq,
        )?;
        let o_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_O_PROJ,
            "o_proj.weight",
            "att.output.weight",
            sq,
        )?;
        let channel_mix_k = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_CHANNEL_MIX_K,
            "channel_mix_k",
            "ffn.time_mix_k",
            channels,
        )?;

        let Some((cm_key_name, cm_key_proj)) = find_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_CM_KEY_PROJ,
            "cm_key.weight",
            "ffn.key.weight",
        )?
        else {
            return Err(Error::MissingTensor(TENSOR_RWKV7_CM_KEY_PROJ.to_owned()));
        };
        if cm_key_proj.is_empty() || !cm_key_proj.len().is_multiple_of(channels) {
            return Err(Error::InvalidShape(format!(
                "RWKV-7 tensor '{cm_key_name}' length ({}) must be a non-zero multiple of channels ({channels})",
                cm_key_proj.len()
            )));
        }
        let cm_intermediate = cm_key_proj.len().div_euclid(channels);
        let cm_value_proj = require_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_CM_VALUE_PROJ,
            "cm_value.weight",
            "ffn.value.weight",
            channels * cm_intermediate,
        )?;

        let cm_receptance_proj = match find_prefixed_tensor(
            st,
            pfx,
            TENSOR_RWKV7_CM_RECEPTANCE_PROJ,
            "cm_receptance.weight",
            "ffn.receptance.weight",
        )? {
            Some((rec_name, rec_vals)) if rec_vals.len() != sq => {
                return Err(Error::InvalidShape(format!(
                    "RWKV-7 tensor '{rec_name}' has {} elements, expected {sq}",
                    rec_vals.len()
                )));
            }
            Some((_, rec_vals)) => Some(rec_vals),
            None => None,
        };

        Ok(Self {
            num_heads,
            head_dim,
            cm_intermediate,
            time_decay,
            time_first,
            time_mix,
            r_proj,
            k_proj,
            v_proj,
            o_proj,
            channel_mix_k,
            cm_key_proj,
            cm_value_proj,
            cm_receptance_proj,
        })
    }
}

/// Generalized delta-rule WKV-7 + token-shift recurrent state (`rwkv6`, `rwkv7`, `lfm2`, `L137.G.1`, `L168.A.4`).
#[derive(Debug, Clone)]
pub struct Rwkv7State {
    /// Number of WKV heads (`H`).
    pub num_heads: usize,
    /// Per-head dimension (`D`).
    pub head_dim: usize,
    /// Previous token's hidden state for time-mix and channel-mix token-shift (`[2, num_heads * head_dim]`).
    pub token_shift_state: Vec<f32>,
    /// Per-head WKV-7 state matrix `S_h` in `R^{D x D}` (`[num_heads * head_dim * head_dim]`).
    pub wkv_state: Vec<f32>,
    /// Per-channel log decay parameter (`[num_heads * head_dim]`).
    pub time_decay: Vec<f32>,
    /// Per-channel in-context bonus weight `u` (`[num_heads * head_dim]`).
    pub time_first: Vec<f32>,
    /// Token-shift interpolation factor `mu` in `(0, 1)` (`[num_heads * head_dim]`).
    pub time_mix: Vec<f32>,
    /// Optional learned checkpoint time-mix and channel-mix projections.
    pub layer_weights: Option<Rwkv7LayerWeights>,
    pub(crate) gpu_slot: super::rwkv7_gpu::Rwkv7GpuSlot,
    step_scratch: Rwkv7StepScratch,
}

impl Rwkv7State {
    /// Load an [`Rwkv7State`] from a `.safetensors` byte slice (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] or [`Error::InvalidShape`] if checkpoint weights are invalid.
    pub fn from_safetensors(
        bytes: &[u8],
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let weights = Rwkv7LayerWeights::from_safetensors(bytes, prefix, num_heads, head_dim)?;
        Ok(Self::from_layer_weights(weights))
    }

    /// Load an [`Rwkv7State`] from a parsed [`SafeTensors`] archive (`L168.A.4`).
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] or [`Error::InvalidShape`] if checkpoint weights are invalid.
    pub fn load_from_safetensors(
        st: &SafeTensors,
        prefix: Option<&str>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let weights = Rwkv7LayerWeights::load_from_safetensors(st, prefix, num_heads, head_dim)?;
        Ok(Self::from_layer_weights(weights))
    }

    /// Construct a zero-state [`Rwkv7State`] bound to learned [`Rwkv7LayerWeights`] (`L168.A.4`).
    #[must_use]
    pub fn from_layer_weights(weights: Rwkv7LayerWeights) -> Self {
        let h = weights.num_heads.max(1);
        let d = weights.head_dim.max(1);
        let channels = h * d;
        let cm_inter = weights.cm_intermediate;
        Self {
            num_heads: h,
            head_dim: d,
            token_shift_state: vec![0.0_f32; 2 * channels],
            wkv_state: vec![0.0_f32; h * d * d],
            time_decay: weights.time_decay.clone(),
            time_first: weights.time_first.clone(),
            time_mix: weights.time_mix.clone(),
            layer_weights: Some(weights),
            gpu_slot: super::rwkv7_gpu::Rwkv7GpuSlot::new(),
            step_scratch: Rwkv7StepScratch::with_dims(channels, cm_inter),
        }
    }

    /// Create a new seeded [`Rwkv7State`] for unit/parity tests with `num_heads` and `head_dim`.
    #[must_use]
    pub fn new_seeded_for_test(num_heads: usize, head_dim: usize) -> Self {
        let h = num_heads.max(1);
        let d = head_dim.max(1);
        let channels = h * d;
        let time_decay = (0..channels)
            .map(|c| {
                DEFAULT_RWKV7_INIT_DECAY_BASE
                    - DEFAULT_RWKV7_INIT_DECAY_STEP * dim_to_f32_checked(c % d)
            })
            .collect();
        Self {
            num_heads: h,
            head_dim: d,
            token_shift_state: vec![0.0_f32; 2 * channels],
            wkv_state: vec![0.0_f32; h * d * d],
            time_decay,
            time_first: vec![DEFAULT_RWKV7_INIT_FIRST; channels],
            time_mix: vec![DEFAULT_RWKV7_INIT_MIX; channels],
            layer_weights: None,
            gpu_slot: super::rwkv7_gpu::Rwkv7GpuSlot::new(),
            step_scratch: Rwkv7StepScratch::with_dims(channels, channels),
        }
    }

    /// Create a new zero-initialized [`Rwkv7State`] with `num_heads` and `head_dim`.
    #[must_use]
    pub fn new(num_heads: usize, head_dim: usize) -> Self {
        Self::new_seeded_for_test(num_heads, head_dim)
    }

    /// Total channel dimension (`num_heads * head_dim`).
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.num_heads.saturating_mul(self.head_dim)
    }

    /// Bind learned [`Rwkv7LayerWeights`] onto this state if not yet attached (preserving existing state when geometry matches).
    pub fn ensure_layer_weights(&mut self, weights: &Rwkv7LayerWeights) {
        if self.layer_weights.is_some()
            && self.num_heads == weights.num_heads
            && self.head_dim == weights.head_dim
        {
            return;
        }
        let channels = weights.num_heads.saturating_mul(weights.head_dim);
        let expected_shift = channels.saturating_mul(2);
        let expected_wkv = channels.saturating_mul(weights.head_dim);
        self.num_heads = weights.num_heads;
        self.head_dim = weights.head_dim;
        if self.token_shift_state.len() != expected_shift {
            self.token_shift_state.clear();
            self.token_shift_state.resize(expected_shift, 0.0);
        }
        if self.wkv_state.len() != expected_wkv {
            self.wkv_state.clear();
            self.wkv_state.resize(expected_wkv, 0.0);
        }
        self.time_decay.clone_from(&weights.time_decay);
        self.time_first.clone_from(&weights.time_first);
        self.time_mix.clone_from(&weights.time_mix);
        self.step_scratch
            .ensure_dims(channels, weights.cm_intermediate);
        self.layer_weights = Some(weights.clone());
        self.gpu_slot.invalidate();
    }

    /// Return whether any host state element is `NaN`.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        self.token_shift_state.iter().any(|v| v.is_nan())
            || self.wkv_state.iter().any(|v| v.is_nan())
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
        let channels = self.channels();
        if let Some((tm_shift, cm_shift, wkv)) = self
            .gpu_slot
            .take_dirty_host_state(channels, self.wkv_state.len())?
        {
            let tm_dst = self.token_shift_state.get_mut(0..channels).ok_or_else(|| {
                Error::InvalidShape("RWKV7 tm_shift slice out of bounds".to_owned())
            })?;
            tm_dst.copy_from_slice(&tm_shift);
            let cm_dst = self
                .token_shift_state
                .get_mut(channels..2 * channels)
                .ok_or_else(|| {
                    Error::InvalidShape("RWKV7 cm_shift slice out of bounds".to_owned())
                })?;
            cm_dst.copy_from_slice(&cm_shift);
            self.wkv_state.copy_from_slice(&wkv);
        }
        Ok(())
    }

    fn project_time_mix_into(
        num_heads: usize,
        head_dim: usize,
        layer_weights: Option<&Rwkv7LayerWeights>,
        x_mixed: &[f32],
        receptance: &mut [f32],
        key: &mut [f32],
        value: &mut [f32],
    ) -> Result<()> {
        let channels = num_heads.saturating_mul(head_dim);
        let inv_d = 1.0_f32 / dim_to_f32_checked(head_dim).sqrt();
        if let Some(lw) = layer_weights {
            matvec_row_major_f32_into(&lw.r_proj, channels, channels, x_mixed, receptance);
            matvec_row_major_f32_into(&lw.k_proj, channels, channels, x_mixed, key);
            matvec_row_major_f32_into(&lw.v_proj, channels, channels, x_mixed, value);
        } else {
            for (dst, &v) in receptance.iter_mut().zip(x_mixed.iter()) {
                *dst = v * inv_d;
            }
            for h in 0..num_heads {
                for j in 0..head_dim {
                    let src_idx = h * head_dim + (j + RWKV7_KEY_ROTATION_OFFSET) % head_dim;
                    let dst_idx = h * head_dim + j;
                    let src = *x_mixed.get(src_idx).ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "Rwkv7State::project_time_mix x_mixed index {src_idx} out of bounds ({})",
                            x_mixed.len()
                        ))
                    })?;
                    let dst = key.get_mut(dst_idx).ok_or_else(|| {
                        Error::InvalidShape(format!(
                            "Rwkv7State::project_time_mix k_all index {dst_idx} out of bounds ({channels})"
                        ))
                    })?;
                    *dst = src * inv_d;
                }
            }
            value.copy_from_slice(x_mixed);
        }
        Ok(())
    }

    fn apply_channel_mix_into(
        channels: usize,
        token_shift_state: &mut [f32],
        layer_weights: Option<&Rwkv7LayerWeights>,
        tm_out: &[f32],
        (cm_in, k_pre, cm_val, rec): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]),
        out: &mut [f32],
    ) -> Result<()> {
        let shift_len = token_shift_state.len();
        let cm_shift = token_shift_state
            .get_mut(channels..2 * channels)
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "Rwkv7State::apply_channel_mix token_shift_state len ({shift_len}) < {}",
                    2 * channels
                ))
            })?;
        if let Some(lw) = layer_weights {
            for (((dst, &x_c), &mu_k), shift_c) in cm_in
                .iter_mut()
                .zip(tm_out.iter())
                .zip(lw.channel_mix_k.iter())
                .zip(cm_shift.iter_mut())
            {
                let prev = *shift_c;
                *shift_c = x_c;
                *dst = mu_k * x_c + (1.0_f32 - mu_k) * prev;
            }
            let inter = lw.cm_intermediate;
            let k_slice = k_pre.get_mut(..inter).ok_or_else(|| {
                Error::InvalidShape("Rwkv7State::apply_channel_mix k_pre OOB".to_owned())
            })?;
            matvec_row_major_f32_into(&lw.cm_key_proj, inter, channels, cm_in, k_slice);
            for u in k_slice.iter_mut() {
                let relu = u.max(0.0);
                *u = relu * relu;
            }
            matvec_row_major_f32_into(&lw.cm_value_proj, channels, inter, k_slice, cm_val);
            if let Some(ref rec_w) = lw.cm_receptance_proj {
                matvec_row_major_f32_into(rec_w, channels, channels, cm_in, rec);
                for (v_slot, &r_val) in cm_val.iter_mut().zip(rec.iter()) {
                    *v_slot /= 1.0_f32 + (-r_val).exp();
                }
            }
            for ((out_c, &base_c), &delta_c) in out.iter_mut().zip(tm_out.iter()).zip(cm_val.iter())
            {
                *out_c = base_c + delta_c;
            }
        } else {
            for ((out_c, &tm_c), shift_c) in
                out.iter_mut().zip(tm_out.iter()).zip(cm_shift.iter_mut())
            {
                let prev_cm = *shift_c;
                *shift_c = tm_c;
                *out_c =
                    DEFAULT_RWKV7_CM_CUR_WEIGHT * tm_c + DEFAULT_RWKV7_CM_PREV_WEIGHT * prev_cm;
            }
        }
        Ok(())
    }
}

impl RecurrentLayerState for Rwkv7State {
    fn state_bytes(&self) -> usize {
        (self.token_shift_state.len() + self.wkv_state.len()).saturating_mul(size_of::<f32>())
    }

    fn snapshot_bytes(&self) -> Vec<u8> {
        let channels = self.channels();
        if let Some((tm_shift, cm_shift, wkv)) = self
            .gpu_slot
            .peek_dirty_host_state(channels, self.wkv_state.len())
        {
            let mut out = Vec::with_capacity(self.state_bytes());
            write_f32_slice_le(&tm_shift, &mut out);
            write_f32_slice_le(&cm_shift, &mut out);
            write_f32_slice_le(&wkv, &mut out);
            return out;
        }
        let mut out = Vec::with_capacity(self.state_bytes());
        write_f32_slice_le(&self.token_shift_state, &mut out);
        write_f32_slice_le(&self.wkv_state, &mut out);
        out
    }

    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let shift_bytes = self
            .token_shift_state
            .len()
            .saturating_mul(size_of::<f32>());
        let total_bytes = self.state_bytes();
        if bytes.len() != total_bytes {
            return Err(Error::InvalidShape(format!(
                "Rwkv7State::restore_bytes byte length ({}) != expected ({total_bytes})",
                bytes.len()
            )));
        }
        let (shift_slice, wkv_slice) = bytes.split_at(shift_bytes);
        read_f32_slice_le(shift_slice, &mut self.token_shift_state)?;
        read_f32_slice_le(wkv_slice, &mut self.wkv_state)?;
        self.gpu_slot.invalidate();
        Ok(())
    }

    fn reset(&mut self) {
        self.token_shift_state.fill(0.0);
        self.wkv_state.fill(0.0);
        self.gpu_slot.invalidate();
    }

    fn step_token(&mut self, x: &[f32], out: &mut [f32]) -> Result<()> {
        self.sync_from_device()?;
        self.gpu_slot.invalidate();
        let channels = self.channels();
        if x.len() != channels || out.len() != channels {
            return Err(Error::InvalidShape(format!(
                "Rwkv7State::step_token expected dim {channels}, got x={} out={}",
                x.len(),
                out.len()
            )));
        }

        let cm_inter = self
            .layer_weights
            .as_ref()
            .map_or(channels, |lw| lw.cm_intermediate);
        self.step_scratch.ensure_dims(channels, cm_inter);

        let Rwkv7StepScratch {
            ref mut x_mixed,
            ref mut receptance,
            ref mut key,
            ref mut value,
            ref mut wkv_out,
            ref mut tm_out,
            ref mut cm_in,
            ref mut k_pre,
            ref mut cm_val,
            ref mut rec,
        } = self.step_scratch;

        let x_mixed = x_mixed
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 x_mixed scratch OOB".to_owned()))?;
        let receptance = receptance
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 receptance scratch OOB".to_owned()))?;
        let key = key
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 key scratch OOB".to_owned()))?;
        let value = value
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 value scratch OOB".to_owned()))?;
        let wkv_out = wkv_out
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 wkv_out scratch OOB".to_owned()))?;
        let tm_out = tm_out
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 tm_out scratch OOB".to_owned()))?;
        let cm_in = cm_in
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 cm_in scratch OOB".to_owned()))?;
        let cm_val = cm_val
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 cm_val scratch OOB".to_owned()))?;
        let rec = rec
            .get_mut(..channels)
            .ok_or_else(|| Error::InvalidShape("Rwkv7 rec scratch OOB".to_owned()))?;
        wkv_out.fill(0.0);

        for (((xm_slot, &x_c), &mu), shift_slot) in x_mixed
            .iter_mut()
            .zip(x.iter())
            .zip(self.time_mix.iter())
            .zip(self.token_shift_state.iter_mut())
        {
            let prev = *shift_slot;
            *xm_slot = mu * x_c + (1.0_f32 - mu) * prev;
            *shift_slot = x_c;
        }

        let d = self.head_dim;
        let head_sq = d * d;
        let inv_d = 1.0_f32 / dim_to_f32_checked(d).sqrt();
        Self::project_time_mix_into(
            self.num_heads,
            d,
            self.layer_weights.as_ref(),
            x_mixed,
            receptance,
            key,
            value,
        )?;

        for (h, (((decay_h, first_h), state_h), out_h)) in self
            .time_decay
            .chunks_exact(d)
            .zip(self.time_first.chunks_exact(d))
            .zip(self.wkv_state.chunks_exact_mut(head_sq))
            .zip(wkv_out.chunks_exact_mut(d))
            .enumerate()
            .take(self.num_heads)
        {
            let h_range = h * d..(h + 1) * d;
            let xm = x_mixed.get(h_range.clone()).ok_or_else(|| {
                Error::InvalidShape("Rwkv7State::step_token x_mixed head slice OOB".to_owned())
            })?;
            let r_h = receptance.get(h_range.clone()).ok_or_else(|| {
                Error::InvalidShape("Rwkv7State::step_token r_all head slice OOB".to_owned())
            })?;
            let k_h = key.get(h_range.clone()).ok_or_else(|| {
                Error::InvalidShape("Rwkv7State::step_token k_all head slice OOB".to_owned())
            })?;
            let v_h = value.get(h_range).ok_or_else(|| {
                Error::InvalidShape("Rwkv7State::step_token v_all head slice OOB".to_owned())
            })?;

            for ((&v_i, out_i), s_row) in v_h
                .iter()
                .zip(out_h.iter_mut())
                .zip(state_h.chunks_exact_mut(d))
            {
                let mut sa_dot = 0.0_f32;
                for (j, &s_j) in s_row.iter().enumerate() {
                    let next_idx = (j + 1) % d;
                    let xm_next = *xm.get(next_idx).ok_or_else(|| {
                        Error::InvalidShape("Rwkv7State::step_token xm_next OOB".to_owned())
                    })?;
                    sa_dot += s_j * (RWKV7_SA_ALPHA * xm_next * inv_d);
                }

                let mut y_i = 0.0_f32;
                for ((j, s_j), (((&r_j, &k_j), &dec_j), &fst_j)) in
                    s_row.iter_mut().enumerate().zip(
                        r_h.iter()
                            .zip(k_h.iter())
                            .zip(decay_h.iter())
                            .zip(first_h.iter()),
                    )
                {
                    let next_idx = (j + 1) % d;
                    let xm_next = *xm.get(next_idx).ok_or_else(|| {
                        Error::InvalidShape("Rwkv7State::step_token b_j OOB".to_owned())
                    })?;
                    let b_j = xm_next * inv_d;
                    let w_j = (-dec_j.exp()).exp();
                    y_i += (*s_j + fst_j * v_i * k_j) * r_j;
                    *s_j = w_j * (*s_j) + sa_dot * b_j + v_i * k_j;
                }
                *out_i = y_i;
            }
        }

        if let Some(ref lw) = self.layer_weights {
            matvec_row_major_f32_into(&lw.o_proj, channels, channels, wkv_out, tm_out);
            for (dst, &x_c) in tm_out.iter_mut().zip(x.iter()) {
                *dst += x_c;
            }
        } else {
            tm_out.copy_from_slice(wkv_out);
        }

        Self::apply_channel_mix_into(
            channels,
            &mut self.token_shift_state,
            self.layer_weights.as_ref(),
            tm_out,
            (cm_in, k_pre, cm_val, rec),
            out,
        )
    }

    fn family_name(&self) -> &'static str {
        "rwkv7"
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

/// Construct the canonical boxed [`RecurrentLayerState`] for a recurrent or hybrid architecture (`L137.G.1`).
#[must_use]
pub fn build_recurrent_state_for_arch(
    arch: ArchId,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
) -> Box<dyn RecurrentLayerState> {
    match arch.as_str() {
        "mamba2" | "mamba" | "jamba" | "falcon-h1" | "falcon_h1" | "granite-hybrid"
        | "granite_hybrid" | "nemotron-h" | "nemotron_h" => {
            Box::new(Mamba2SsdState::new(num_heads, head_dim, d_state))
        }
        "rwkv6" | "rwkv7" | "arwkv7" | "lfm2" | "lfm2_moe" => {
            Box::new(Rwkv7State::new(num_heads, head_dim))
        }
        _ => Box::new(KdaRecurrentState::with_dim(num_heads, head_dim)),
    }
}

/// Load a boxed [`RecurrentLayerState`] directly from a `.safetensors` archive for `arch` (`L168.A.4`).
///
/// # Errors
/// Returns [`Error::MissingTensor`] or [`Error::InvalidShape`] if checkpoint weights are missing or invalid.
pub fn build_recurrent_state_from_safetensors(
    arch: ArchId,
    bytes: &[u8],
    prefix: Option<&str>,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
) -> Result<Box<dyn RecurrentLayerState>> {
    match arch.as_str() {
        "mamba2" | "mamba" | "jamba" | "falcon-h1" | "falcon_h1" | "granite-hybrid"
        | "granite_hybrid" | "nemotron-h" | "nemotron_h" => {
            Ok(Box::new(Mamba2SsdState::from_safetensors(
                bytes,
                prefix,
                num_heads,
                head_dim,
                d_state,
                DEFAULT_MAMBA2_CONV_KERNEL,
            )?))
        }
        "rwkv6" | "rwkv7" | "arwkv7" | "lfm2" | "lfm2_moe" => Ok(Box::new(
            Rwkv7State::from_safetensors(bytes, prefix, num_heads, head_dim)?,
        )),
        _ => Ok(Box::new(KdaRecurrentState::with_dim(num_heads, head_dim))),
    }
}

fn canonical_recurrent_arch_id(raw: &str) -> ArchId {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("mamba")
        || lower.contains("jamba")
        || lower.contains("falcon")
        || lower.contains("granite")
        || lower.contains("nemotron")
    {
        ArchId::new("mamba2")
    } else if lower.contains("rwkv") || lower.contains("lfm2") {
        ArchId::new("rwkv7")
    } else {
        ArchId::new("qwen3_next")
    }
}

/// Resolve a recurrent or hybrid architecture from strongly-typed [`Rwkv7ConfigFields`] (`L137.G.1`, `L172.D.1`).
///
/// # Errors
/// Returns [`Error::Config`] if required geometry or architecture fields are missing or invalid.
pub fn build_recurrent_state_from_config_json(
    requested_arch: Option<&str>,
    config: &Rwkv7ConfigFields,
) -> Result<Box<dyn RecurrentLayerState>> {
    let arch_raw = match requested_arch {
        Some(explicit) if !explicit.trim().is_empty() => explicit.trim(),
        _ => match config.model_type.as_deref() {
            Some(mt) if !mt.trim().is_empty() => mt.trim(),
            _ => match config.architectures.first() {
                Some(cls) if !cls.trim().is_empty() => cls.trim(),
                _ => {
                    return Err(Error::Config(
                        "missing architecture or model_type in Rwkv7ConfigFields".to_owned(),
                    ));
                }
            },
        },
    };
    let num_heads = match config.num_attention_heads {
        Some(h) if h > 0 => h,
        Some(_) => {
            return Err(Error::Config(
                "num_attention_heads must be non-zero in Rwkv7ConfigFields".to_owned(),
            ));
        }
        None => 1,
    };
    let head_dim = match config.head_dim {
        Some(d) if d > 0 => d,
        Some(_) => {
            return Err(Error::Config(
                "head_dim must be non-zero in Rwkv7ConfigFields".to_owned(),
            ));
        }
        None => match config.hidden_size {
            Some(hidden) if hidden >= num_heads && hidden.is_multiple_of(num_heads) => {
                hidden.div_euclid(num_heads)
            }
            Some(hidden) => {
                return Err(Error::Config(format!(
                    "hidden_size ({hidden}) is not a positive multiple of num_attention_heads ({num_heads})"
                )));
            }
            None => {
                return Err(Error::Config(
                    "either head_dim or hidden_size is required in Rwkv7ConfigFields".to_owned(),
                ));
            }
        },
    };
    let d_state = match config.state_size {
        Some(s) if s > 0 => s,
        Some(_) => {
            return Err(Error::Config(
                "state_size must be non-zero in Rwkv7ConfigFields".to_owned(),
            ));
        }
        None => DEFAULT_MAMBA2_D_STATE,
    };
    Ok(build_recurrent_state_for_arch(
        canonical_recurrent_arch_id(arch_raw),
        num_heads,
        head_dim,
        d_state,
    ))
}
