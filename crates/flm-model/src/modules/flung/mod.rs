//! `black-forest-labs/flung-8b` (`model_type = "flung"`, `FlungModel`) `TextDiT` continuous
//! flow-map denoiser and `SafeTensors` checkpoint runtime (`Track L208.C`).
//!
//! Matches upstream `modeling_flung.py` (`TextDiT` + two-stage gated `adaLN` FLUX blocks +
//! `QKNorm` + interleaved `RoPE` + sinusoidal `TimeEmbedding` + `ref_time_embed` +
//! `self_cond_proj` + `output_head` + `flow_velocity_head`).

use flm_common::{
    Error, ModelSpec, Result,
    sampling::f64_to_f32_lossy,
    spec::{FlungExtensionSpec, FlungInputNorm, FlungMlpType},
};
use flm_safetensors::SafeTensors;

use crate::loader::tensors::load_tensor_as_f32;

const LN_EPS: f32 = 1.0e-6;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const ZERO_F64: f64 = 0.0;
const ONE_F64: f64 = 1.0;
const TIME_FREQ_MAX_PERIOD: f64 = 10_000.0;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC_COEFF: f32 = 0.044_715;
const SWIGLU_ALIGN_MULTIPLE: usize = 64;
const DEFAULT_FLOW_STEP_T: f32 = 0.5;
const DEFAULT_FLOW_STEP_T_REF: f32 = 0.0;
/// Default number of Euler flow-map denoising steps executed per prefix-conditioned `Model` step.
pub const DEFAULT_FLUNG_EULER_STEPS: usize = 4;

const TENSOR_EMBED_TABLE_W: &str = "embed_table.weight";
const TENSOR_SELF_COND_W: &str = "self_cond_proj.weight";
const TENSOR_SELF_COND_B: &str = "self_cond_proj.bias";
const TENSOR_INPUT_HEAD_W: &str = "input_head.proj.weight";
const TENSOR_INPUT_NORM_SCALE: &str = "input_norm.scale";
const TENSOR_TIME_IN_W: &str = "time_embed.mlp.in_layer.weight";
const TENSOR_TIME_IN_B: &str = "time_embed.mlp.in_layer.bias";
const TENSOR_TIME_OUT_W: &str = "time_embed.mlp.out_layer.weight";
const TENSOR_TIME_OUT_B: &str = "time_embed.mlp.out_layer.bias";
const TENSOR_REF_TIME_IN_W: &str = "ref_time_embed.mlp.in_layer.weight";
const TENSOR_REF_TIME_IN_B: &str = "ref_time_embed.mlp.in_layer.bias";
const TENSOR_REF_TIME_OUT_W: &str = "ref_time_embed.mlp.out_layer.weight";
const TENSOR_REF_TIME_OUT_B: &str = "ref_time_embed.mlp.out_layer.bias";
const TENSOR_OUTPUT_HEAD_W: &str = "output_head.proj.weight";
const TENSOR_OUTPUT_HEAD_B: &str = "output_head.proj.bias";
const TENSOR_FLOW_VEL_W: &str = "flow_velocity_head.weight";
const TENSOR_FLOW_VEL_B: &str = "flow_velocity_head.bias";

/// Dense `f32` linear layer `[out_features, in_features]` with optional additive bias `[out_features]`.
#[derive(Debug, Clone)]
pub struct FlungLinear {
    /// Input feature width.
    pub in_features: usize,
    /// Output feature width.
    pub out_features: usize,
    /// Row-major weights `[out_features * in_features]`.
    pub weight: Vec<f32>,
    /// Optional additive bias `[out_features]`.
    pub bias: Option<Vec<f32>>,
}

impl FlungLinear {
    fn load(
        st: &SafeTensors,
        weight_name: &str,
        bias_name: Option<&str>,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self> {
        let weight = load_tensor_as_f32(st, weight_name)?;
        let expected_w = out_features.saturating_mul(in_features);
        if weight.len() != expected_w {
            return Err(Error::InvalidShape(format!(
                "Flung '{weight_name}' len {} != expected {expected_w} ({out_features}x{in_features})",
                weight.len()
            )));
        }
        let bias = match bias_name {
            Some(bn) if st.desc(bn).is_some() => {
                let b = load_tensor_as_f32(st, bn)?;
                if b.len() != out_features {
                    return Err(Error::InvalidShape(format!(
                        "Flung '{bn}' bias len {} != out_features {out_features}",
                        b.len()
                    )));
                }
                Some(b)
            }
            _ => None,
        };
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    fn forward_vec(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.in_features || out.len() != self.out_features {
            return Err(Error::InvalidShape(format!(
                "FlungLinear forward mismatch: got in={} out={}, expected ({}, {})",
                x.len(),
                out.len(),
                self.in_features,
                self.out_features
            )));
        }
        for (row_idx, (dst, w_row)) in out
            .iter_mut()
            .zip(self.weight.chunks_exact(self.in_features))
            .enumerate()
        {
            let mut acc = flm_simd::dot_f32(w_row, x);
            if let Some(ref b) = self.bias {
                let bv = *b
                    .get(row_idx)
                    .ok_or_else(|| Error::InvalidShape("FlungLinear bias OOB".to_owned()))?;
                acc += bv;
            }
            *dst = acc;
        }
        Ok(())
    }
}

/// Sinusoidal flow-time MLP embedder (`TimeEmbedding` in `modeling_flung.py`).
#[derive(Debug, Clone)]
pub struct FlungTimeEmbedder {
    /// Frequency embedding width (`time_embed_dim`, e.g. `256`).
    pub freq_dim: usize,
    /// Input linear (`freq_dim -> d_model`, biased).
    pub in_layer: FlungLinear,
    /// Output linear (`d_model -> d_model`, biased).
    pub out_layer: FlungLinear,
}

impl FlungTimeEmbedder {
    fn load(
        st: &SafeTensors,
        in_w: &str,
        in_b: &str,
        out_w: &str,
        out_b: &str,
        freq_dim: usize,
        d_model: usize,
    ) -> Result<Self> {
        Ok(Self {
            freq_dim,
            in_layer: FlungLinear::load(st, in_w, Some(in_b), freq_dim, d_model)?,
            out_layer: FlungLinear::load(st, out_w, Some(out_b), d_model, d_model)?,
        })
    }

    fn embed_scalar(&self, t: f32) -> Result<Vec<f32>> {
        let half = self.freq_dim.div_euclid(2);
        let half_count = u32::try_from(half.max(1))
            .map_err(|e| Error::InvalidShape(format!("freq_dim overflow: {e}")))?;
        let half_denom = f64::from(half_count);
        let neg_log = -TIME_FREQ_MAX_PERIOD.ln();
        let mut sinu = vec![ZERO_F32; self.freq_dim];
        for i in 0..half {
            let iu = u32::try_from(i)
                .map_err(|e| Error::InvalidShape(format!("freq index overflow: {e}")))?;
            let freq = (neg_log * f64::from(iu) / half_denom).exp();
            let angle = f64::from(t) * freq;
            let (s, c) = angle.sin_cos();
            if let Some(slot) = sinu.get_mut(i) {
                *slot = f64_to_f32_lossy(c, ONE_F32);
            }
            if let Some(slot) = sinu.get_mut(half + i) {
                *slot = f64_to_f32_lossy(s, ZERO_F32);
            }
        }
        let d_model = self.in_layer.out_features;
        let mut hidden = vec![ZERO_F32; d_model];
        self.in_layer.forward_vec(&sinu, &mut hidden)?;
        for v in &mut hidden {
            *v = silu_f32(*v);
        }
        let mut out = vec![ZERO_F32; d_model];
        self.out_layer.forward_vec(&hidden, &mut out)?;
        Ok(out)
    }
}

/// One two-stage gated `adaLN` FLUX `TextDiT` block (`FlungBlock`).
#[derive(Debug, Clone)]
pub struct FlungBlock {
    /// Pre-attention `adaLN` modulation (`d_model -> 3 * d_model`).
    pub mod1_lin: FlungLinear,
    /// Pre-MLP `adaLN` modulation (`d_model -> 3 * d_model`).
    pub mod2_lin: FlungLinear,
    /// Fused QKV projection (`d_model -> 3 * d_model`).
    pub attn_qkv: FlungLinear,
    /// Attention output projection (`d_model -> d_model`).
    pub attn_proj: FlungLinear,
    /// Per-head query `RMSNorm` scale (`[head_dim]`).
    pub query_norm_scale: Vec<f32>,
    /// Per-head key `RMSNorm` scale (`[head_dim]`).
    pub key_norm_scale: Vec<f32>,
    /// MLP input projection (`d_model -> 2 * inter` for `SwiGLU`, `d_model -> inter` for `GELU`).
    pub mlp_0: FlungLinear,
    /// MLP output projection (`inter -> d_model`).
    pub mlp_2: FlungLinear,
    /// MLP activation family (`Swiglu` vs `Gelu`).
    pub mlp_type: FlungMlpType,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Dimension per attention head.
    pub head_dim: usize,
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (ONE_F32 + (-x).exp())
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    let inner = GELU_SQRT_2_OVER_PI * (x + GELU_CUBIC_COEFF * x * x * x);
    0.5_f32 * x * (ONE_F32 + inner.tanh())
}

fn layer_norm_no_affine(x: &[f32], out: &mut [f32]) -> Result<()> {
    let n = x.len();
    if n == 0 || out.len() != n {
        return Err(Error::InvalidShape(format!(
            "Flung layer_norm len mismatch: x={n}, out={}",
            out.len()
        )));
    }
    let n_f64 = f64::from(u32::try_from(n).map_err(|e| Error::InvalidShape(e.to_string()))?);
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n_f64;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n_f64;
    let inv_std = ONE_F64 / (var + f64::from(LN_EPS)).sqrt();
    for (dst, &src) in out.iter_mut().zip(x.iter()) {
        *dst = f64_to_f32_lossy((f64::from(src) - mean) * inv_std, ZERO_F32);
    }
    Ok(())
}

fn layernorm_modulation(x: &[f32], scale: &[f32], shift: &[f32], out: &mut [f32]) -> Result<()> {
    layer_norm_no_affine(x, out)?;
    for ((dst, &sc), &sh) in out.iter_mut().zip(scale.iter()).zip(shift.iter()) {
        *dst = (ONE_F32 + sc).mul_add(*dst, sh);
    }
    Ok(())
}

fn rms_norm_with_scale_inplace(vec: &mut [f32], scale: &[f32]) -> Result<()> {
    let n = vec.len();
    if n == 0 || scale.len() != n {
        return Err(Error::InvalidShape(format!(
            "Flung RMSNorm len mismatch: vec={n}, scale={}",
            scale.len()
        )));
    }
    let n_f64 = f64::from(u32::try_from(n).map_err(|e| Error::InvalidShape(e.to_string()))?);
    let mean_sq = vec
        .iter()
        .map(|&v| {
            let vf = f64::from(v);
            vf * vf
        })
        .sum::<f64>()
        / n_f64;
    let inv_rms = ONE_F64 / (mean_sq + f64::from(LN_EPS)).sqrt();
    for (dst, &sc) in vec.iter_mut().zip(scale.iter()) {
        *dst = f64_to_f32_lossy(f64::from(*dst) * inv_rms, ZERO_F32) * sc;
    }
    Ok(())
}

fn apply_interleaved_rope_inplace(vec: &mut [f32], pos: usize, theta: f64) -> Result<()> {
    let dim = vec.len();
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::InvalidShape(format!(
            "Flung RoPE requires even positive head_dim, got {dim}"
        )));
    }
    let dim_f64 = f64::from(u32::try_from(dim).map_err(|e| Error::InvalidShape(e.to_string()))?);
    let pos_f64 = f64::from(u32::try_from(pos).map_err(|e| Error::InvalidShape(e.to_string()))?);
    for (pair_idx, [a, b]) in vec.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let two_i = f64::from(
            u32::try_from(pair_idx.saturating_mul(2))
                .map_err(|e| Error::InvalidShape(e.to_string()))?,
        );
        let omega = ONE_F64 / theta.powf(two_i / dim_f64);
        let (sin_v, cos_v) = (pos_f64 * omega).sin_cos();
        let cos = f64_to_f32_lossy(cos_v, ONE_F32);
        let sin = f64_to_f32_lossy(sin_v, ZERO_F32);
        let old_a = *a;
        let old_b = *b;
        *a = old_a * cos - old_b * sin;
        *b = old_a * sin + old_b * cos;
    }
    Ok(())
}

const MAX_FLUNG_WIDTH_U32: u32 = 1_048_576;

fn usize_to_f64_bounded(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::warn!(%err, val, "Flung dimension exceeded u32 range; clamping to MAX_FLUNG_WIDTH_U32");
            f64::from(MAX_FLUNG_WIDTH_U32)
        }
    }
}

/// Compute `FlungBlock` `SwiGLU` hidden width matching `int(((swiglu_mult * d_model + 63) // 64) * 64)`.
#[must_use]
pub fn flung_mlp_hidden_dim(spec: &FlungExtensionSpec) -> usize {
    match spec.mlp_type {
        FlungMlpType::Swiglu => {
            let scaled = spec.swiglu_mult * usize_to_f64_bounded(spec.d_model);
            let base = (0..=spec.d_model.saturating_mul(8))
                .rfind(|&k| usize_to_f64_bounded(k) <= scaled)
                .unwrap_or(spec.d_model);
            let aligned = base
                .saturating_add(SWIGLU_ALIGN_MULTIPLE - 1)
                .div_euclid(SWIGLU_ALIGN_MULTIPLE)
                .saturating_mul(SWIGLU_ALIGN_MULTIPLE);
            aligned.max(SWIGLU_ALIGN_MULTIPLE)
        }
        FlungMlpType::Gelu => spec.d_model.saturating_mul(spec.mlp_ratio.max(1)),
    }
}

impl FlungBlock {
    fn forward_sequence(
        &self,
        x: &mut [f32],
        seq_len: usize,
        cond_silu: &[f32],
        rope_theta: f64,
    ) -> Result<()> {
        let d_model = self.n_heads.saturating_mul(self.head_dim);
        let mut mod1_out = vec![ZERO_F32; d_model.saturating_mul(3)];
        self.mod1_lin.forward_vec(cond_silu, &mut mod1_out)?;
        let (shift1, rest1) = mod1_out.split_at(d_model);
        let (scale1, gate1) = rest1.split_at(d_model);

        let mut q_seq = vec![ZERO_F32; seq_len.saturating_mul(d_model)];
        let mut k_seq = vec![ZERO_F32; seq_len.saturating_mul(d_model)];
        let mut v_seq = vec![ZERO_F32; seq_len.saturating_mul(d_model)];
        let mut h_norm = vec![ZERO_F32; d_model];
        let mut qkv_row = vec![ZERO_F32; d_model.saturating_mul(3)];

        for pos in 0..seq_len {
            let row = x
                .get(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("FlungBlock x row OOB".to_owned()))?;
            layernorm_modulation(row, scale1, shift1, &mut h_norm)?;
            self.attn_qkv.forward_vec(&h_norm, &mut qkv_row)?;
            let (query_slice, kv_slice) = qkv_row.split_at_mut(d_model);
            let (key_slice, val_slice) = kv_slice.split_at_mut(d_model);
            for (qh, kh) in query_slice
                .chunks_exact_mut(self.head_dim)
                .zip(key_slice.chunks_exact_mut(self.head_dim))
            {
                rms_norm_with_scale_inplace(qh, &self.query_norm_scale)?;
                rms_norm_with_scale_inplace(kh, &self.key_norm_scale)?;
                apply_interleaved_rope_inplace(qh, pos, rope_theta)?;
                apply_interleaved_rope_inplace(kh, pos, rope_theta)?;
            }
            if let Some(dst) = q_seq.get_mut(pos * d_model..(pos + 1) * d_model) {
                dst.copy_from_slice(query_slice);
            }
            if let Some(dst) = k_seq.get_mut(pos * d_model..(pos + 1) * d_model) {
                dst.copy_from_slice(key_slice);
            }
            if let Some(dst) = v_seq.get_mut(pos * d_model..(pos + 1) * d_model) {
                dst.copy_from_slice(val_slice);
            }
        }

        let hd_f32 = crate::modules::dim_to_f32_checked(self.head_dim.max(1));
        let attn_scale = ONE_F32 / hd_f32.sqrt();
        let mut attn_concat = vec![ZERO_F32; d_model];
        let mut attn_proj_out = vec![ZERO_F32; d_model];
        let mut scores = vec![ZERO_F32; seq_len];

        for pos in 0..seq_len {
            attn_concat.fill(ZERO_F32);
            for h_idx in 0..self.n_heads {
                let h_off = h_idx.saturating_mul(self.head_dim);
                let q_h = q_seq
                    .get(pos * d_model + h_off..pos * d_model + h_off + self.head_dim)
                    .ok_or_else(|| Error::InvalidShape("FlungBlock q_h OOB".to_owned()))?;
                for (k_pos, score_slot) in scores.iter_mut().enumerate() {
                    let k_h = k_seq
                        .get(k_pos * d_model + h_off..k_pos * d_model + h_off + self.head_dim)
                        .ok_or_else(|| Error::InvalidShape("FlungBlock k_h OOB".to_owned()))?;
                    *score_slot = flm_simd::dot_f32(q_h, k_h) * attn_scale;
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = ZERO_F32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_sum = ONE_F32 / (sum_e + LN_EPS);
                let out_h = attn_concat
                    .get_mut(h_off..h_off + self.head_dim)
                    .ok_or_else(|| Error::InvalidShape("FlungBlock attn_concat OOB".to_owned()))?;
                for (k_pos, &s) in scores.iter().enumerate() {
                    let w = s * inv_sum;
                    let v_h = v_seq
                        .get(k_pos * d_model + h_off..k_pos * d_model + h_off + self.head_dim)
                        .ok_or_else(|| Error::InvalidShape("FlungBlock v_h OOB".to_owned()))?;
                    for (dst, &vv) in out_h.iter_mut().zip(v_h.iter()) {
                        *dst = w.mul_add(vv, *dst);
                    }
                }
            }
            self.attn_proj
                .forward_vec(&attn_concat, &mut attn_proj_out)?;
            let x_row = x
                .get_mut(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("FlungBlock x residual OOB".to_owned()))?;
            for ((xv, &gv), &av) in x_row.iter_mut().zip(gate1.iter()).zip(attn_proj_out.iter()) {
                *xv = gv.mul_add(av, *xv);
            }
        }

        let mut mod2_out = vec![ZERO_F32; d_model.saturating_mul(3)];
        self.mod2_lin.forward_vec(cond_silu, &mut mod2_out)?;
        let (shift2, rest2) = mod2_out.split_at(d_model);
        let (scale2, gate2) = rest2.split_at(d_model);

        let mlp_in_out = self.mlp_0.out_features;
        let mlp_hidden = self.mlp_2.in_features;
        let mut mlp_raw = vec![ZERO_F32; mlp_in_out];
        let mut mlp_act = vec![ZERO_F32; mlp_hidden];
        let mut mlp_out = vec![ZERO_F32; d_model];

        for pos in 0..seq_len {
            let x_row = x
                .get_mut(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("FlungBlock x mlp OOB".to_owned()))?;
            layernorm_modulation(x_row, scale2, shift2, &mut h_norm)?;
            self.mlp_0.forward_vec(&h_norm, &mut mlp_raw)?;
            match self.mlp_type {
                FlungMlpType::Swiglu => {
                    let (x1, x2) = mlp_raw.split_at(mlp_hidden);
                    for ((dst, &a), &b) in mlp_act.iter_mut().zip(x1.iter()).zip(x2.iter()) {
                        *dst = silu_f32(a) * b;
                    }
                }
                FlungMlpType::Gelu => {
                    for (dst, &a) in mlp_act.iter_mut().zip(mlp_raw.iter()) {
                        *dst = gelu_f32(a);
                    }
                }
            }
            self.mlp_2.forward_vec(&mlp_act, &mut mlp_out)?;
            for ((xv, &gv), &mv) in x_row.iter_mut().zip(gate2.iter()).zip(mlp_out.iter()) {
                *xv = gv.mul_add(mv, *xv);
            }
        }
        Ok(())
    }
}

/// Complete loaded `black-forest-labs/flung-8b` (`FlungModel`) runtime.
#[derive(Debug, Clone)]
pub struct FlungRuntime {
    /// Parsed `Flung` architectural configuration.
    pub spec: FlungExtensionSpec,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// `RoPE` base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// Token embedding table `[vocab_size * embed_rep_dim]`.
    pub embed_table: Vec<f32>,
    /// Optional self-conditioning projection `[embed_rep_dim, 2 * embed_rep_dim]`.
    pub self_cond_proj: Option<FlungLinear>,
    /// Optional input head when `embed_rep_dim != d_model` (`[d_model, embed_rep_dim]`).
    pub input_head: Option<FlungLinear>,
    /// Optional learned `RMSNorm` scale when `input_norm == RmsNorm`.
    pub input_norm_scale: Option<Vec<f32>>,
    /// Primary flow-time embedder (`time_embed`).
    pub time_embed: FlungTimeEmbedder,
    /// Optional flow-map reference time embedder (`ref_time_embed`).
    pub ref_time_embed: Option<FlungTimeEmbedder>,
    /// Ordered `FlungBlock` transformer stack (`0..depth`).
    pub blocks: Vec<FlungBlock>,
    /// Output vocabulary projection (`output_head.proj`, `[vocab_size, d_model]`).
    pub output_head_proj: FlungLinear,
    /// Optional flow-map velocity head (`flow_velocity_head`, `[embed_rep_dim, d_model]`).
    pub flow_velocity_head: Option<FlungLinear>,
}

impl FlungRuntime {
    /// Load every real weight of a `FlungModel` checkpoint from `SafeTensors`.
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::MissingTensor`], or [`Error::InvalidShape`] if any
    /// required `FlungModel` weight tensor is missing or mis-shaped.
    pub fn load_from_safetensors(st: &SafeTensors, model_spec: &ModelSpec) -> Result<Self> {
        let Some(&spec) = model_spec.quirks.flung() else {
            return Err(Error::Config(
                "FlungRuntime requires ModelSpec with FlungExtensionSpec".to_owned(),
            ));
        };
        let d_model = spec.d_model;
        let rep_dim = spec.embed_rep_dim;
        let vocab_size = model_spec.dims.vocab_size;
        if d_model == 0 || spec.n_heads == 0 || !d_model.is_multiple_of(spec.n_heads) {
            return Err(Error::Config(format!(
                "Flung invalid d_model={d_model} / n_heads={}",
                spec.n_heads
            )));
        }
        let head_dim = d_model.div_euclid(spec.n_heads);

        let embed_table = load_tensor_as_f32(st, TENSOR_EMBED_TABLE_W)?;
        let expected_embed = vocab_size.saturating_mul(rep_dim);
        if embed_table.len() != expected_embed {
            return Err(Error::InvalidShape(format!(
                "Flung '{TENSOR_EMBED_TABLE_W}' len {} != expected {expected_embed}",
                embed_table.len()
            )));
        }
        let self_cond_proj = if spec.self_conditioning {
            Some(FlungLinear::load(
                st,
                TENSOR_SELF_COND_W,
                Some(TENSOR_SELF_COND_B),
                rep_dim.saturating_mul(2),
                rep_dim,
            )?)
        } else {
            None
        };
        let input_head = if rep_dim == d_model {
            None
        } else {
            Some(FlungLinear::load(
                st,
                TENSOR_INPUT_HEAD_W,
                None,
                rep_dim,
                d_model,
            )?)
        };
        let input_norm_scale = match spec.input_norm {
            FlungInputNorm::RmsNorm => {
                let sc = load_tensor_as_f32(st, TENSOR_INPUT_NORM_SCALE)?;
                if sc.len() != rep_dim {
                    return Err(Error::InvalidShape(format!(
                        "Flung '{TENSOR_INPUT_NORM_SCALE}' len {} != embed_rep_dim {rep_dim}",
                        sc.len()
                    )));
                }
                Some(sc)
            }
            FlungInputNorm::None | FlungInputNorm::LayerNorm => None,
        };
        let time_embed = FlungTimeEmbedder::load(
            st,
            TENSOR_TIME_IN_W,
            TENSOR_TIME_IN_B,
            TENSOR_TIME_OUT_W,
            TENSOR_TIME_OUT_B,
            spec.time_embed_dim,
            d_model,
        )?;
        let (ref_time_embed, flow_velocity_head) = if spec.flow_map {
            let rte = FlungTimeEmbedder::load(
                st,
                TENSOR_REF_TIME_IN_W,
                TENSOR_REF_TIME_IN_B,
                TENSOR_REF_TIME_OUT_W,
                TENSOR_REF_TIME_OUT_B,
                spec.time_embed_dim,
                d_model,
            )?;
            let fvh = FlungLinear::load(
                st,
                TENSOR_FLOW_VEL_W,
                Some(TENSOR_FLOW_VEL_B),
                d_model,
                rep_dim,
            )?;
            (Some(rte), Some(fvh))
        } else {
            (None, None)
        };

        let mut blocks = Vec::with_capacity(spec.depth);
        for l in 0..spec.depth {
            let pfx = format!("blocks.{l}");
            let mod1_lin = FlungLinear::load(
                st,
                &format!("{pfx}.mod1.lin.weight"),
                None,
                d_model,
                d_model.saturating_mul(3),
            )?;
            let mod2_lin = FlungLinear::load(
                st,
                &format!("{pfx}.mod2.lin.weight"),
                None,
                d_model,
                d_model.saturating_mul(3),
            )?;
            let qkv_b = spec.linear_bias.then(|| format!("{pfx}.attn.qkv.bias"));
            let proj_b = spec.linear_bias.then(|| format!("{pfx}.attn.proj.bias"));
            let attn_qkv = FlungLinear::load(
                st,
                &format!("{pfx}.attn.qkv.weight"),
                qkv_b.as_deref(),
                d_model,
                d_model.saturating_mul(3),
            )?;
            let attn_proj = FlungLinear::load(
                st,
                &format!("{pfx}.attn.proj.weight"),
                proj_b.as_deref(),
                d_model,
                d_model,
            )?;
            let qn_name = format!("{pfx}.attn.norm.query_norm.scale");
            let kn_name = format!("{pfx}.attn.norm.key_norm.scale");
            let query_norm_scale = load_tensor_as_f32(st, &qn_name)?;
            let key_norm_scale = load_tensor_as_f32(st, &kn_name)?;
            if query_norm_scale.len() != head_dim || key_norm_scale.len() != head_dim {
                return Err(Error::InvalidShape(format!(
                    "Flung block {l} QK norm scales len ({}, {}) != head_dim {head_dim}",
                    query_norm_scale.len(),
                    key_norm_scale.len()
                )));
            }
            let mlp0_w_name = format!("{pfx}.mlp.0.weight");
            let mlp0_desc = st
                .desc(&mlp0_w_name)
                .ok_or_else(|| Error::MissingTensor(mlp0_w_name.clone()))?;
            let mlp0_out = *mlp0_desc
                .shape
                .as_slice()
                .first()
                .ok_or_else(|| Error::InvalidShape(format!("'{mlp0_w_name}' rank 0")))?;
            let mlp_hidden = match spec.mlp_type {
                FlungMlpType::Swiglu => {
                    if !mlp0_out.is_multiple_of(2) || mlp0_out == 0 {
                        return Err(Error::InvalidShape(format!(
                            "Flung SwiGLU '{mlp0_w_name}' out_features {mlp0_out} must be even positive"
                        )));
                    }
                    mlp0_out.div_euclid(2)
                }
                FlungMlpType::Gelu => mlp0_out,
            };
            let m0_b = spec.linear_bias.then(|| format!("{pfx}.mlp.0.bias"));
            let m2_b = spec.linear_bias.then(|| format!("{pfx}.mlp.2.bias"));
            let mlp_0 = FlungLinear::load(st, &mlp0_w_name, m0_b.as_deref(), d_model, mlp0_out)?;
            let mlp_2 = FlungLinear::load(
                st,
                &format!("{pfx}.mlp.2.weight"),
                m2_b.as_deref(),
                mlp_hidden,
                d_model,
            )?;
            blocks.push(FlungBlock {
                mod1_lin,
                mod2_lin,
                attn_qkv,
                attn_proj,
                query_norm_scale,
                key_norm_scale,
                mlp_0,
                mlp_2,
                mlp_type: spec.mlp_type,
                n_heads: spec.n_heads,
                head_dim,
            });
        }

        let output_head_proj = FlungLinear::load(
            st,
            TENSOR_OUTPUT_HEAD_W,
            Some(TENSOR_OUTPUT_HEAD_B),
            d_model,
            vocab_size,
        )?;

        Ok(Self {
            spec,
            vocab_size,
            rope_theta: model_spec.rope.theta,
            embed_table,
            self_cond_proj,
            input_head,
            input_norm_scale,
            time_embed,
            ref_time_embed,
            blocks,
            output_head_proj,
            flow_velocity_head,
        })
    }

    /// Map discrete token IDs to sphere-normalized continuous states scaled by `embed_scale`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if any token ID is `>= vocab_size`.
    pub fn clean_state_from_ids(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let rep_dim = self.spec.embed_rep_dim;
        let mut out = Vec::with_capacity(tokens.len().saturating_mul(rep_dim));
        for &tok in tokens {
            let tid = usize::try_from(tok).map_err(|e| Error::InvalidArgument(e.to_string()))?;
            if tid >= self.vocab_size {
                return Err(Error::InvalidArgument(format!(
                    "Flung token_id {tid} >= vocab_size {}",
                    self.vocab_size
                )));
            }
            let row = self
                .embed_table
                .get(tid * rep_dim..(tid + 1) * rep_dim)
                .ok_or_else(|| Error::InvalidShape("Flung embed_table OOB".to_owned()))?;
            let norm = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let scale = if norm > ZERO_F64 {
                f64_to_f32_lossy(f64::from(self.spec.embed_scale) / norm, ZERO_F32)
            } else {
                ZERO_F32
            };
            for &v in row {
                out.push(v * scale);
            }
        }
        Ok(out)
    }

    fn run_dit_blocks(
        &self,
        x_t: &[f32],
        seq_len: usize,
        t: f32,
        t_ref: Option<f32>,
        self_cond: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let rep_dim = self.spec.embed_rep_dim;
        let d_model = self.spec.d_model;
        if seq_len == 0 || x_t.len() != seq_len.saturating_mul(rep_dim) {
            return Err(Error::InvalidShape(format!(
                "Flung x_t len {} != seq_len ({seq_len}) * embed_rep_dim ({rep_dim})",
                x_t.len()
            )));
        }
        if let Some(sc) = self_cond
            && sc.len() != x_t.len()
        {
            return Err(Error::InvalidShape(format!(
                "Flung self_cond len {} != x_t len {}",
                sc.len(),
                x_t.len()
            )));
        }
        if self_cond.is_some() && self.self_cond_proj.is_none() {
            return Err(Error::InvalidArgument(
                "Flung self_cond provided when self_conditioning=false".to_owned(),
            ));
        }

        let mut h = vec![ZERO_F32; seq_len.saturating_mul(d_model)];
        let mut concat_buf = vec![ZERO_F32; rep_dim.saturating_mul(2)];
        let mut rep_buf = vec![ZERO_F32; rep_dim];
        let mut norm_buf = vec![ZERO_F32; rep_dim];
        for pos in 0..seq_len {
            let x_row = x_t
                .get(pos * rep_dim..(pos + 1) * rep_dim)
                .ok_or_else(|| Error::InvalidShape("Flung x_t row OOB".to_owned()))?;
            if let Some(ref sc_proj) = self.self_cond_proj {
                if let Some(dst) = concat_buf.get_mut(..rep_dim) {
                    dst.copy_from_slice(x_row);
                }
                if let Some(dst) = concat_buf.get_mut(rep_dim..) {
                    match self_cond {
                        Some(sc) => {
                            let sc_row =
                                sc.get(pos * rep_dim..(pos + 1) * rep_dim).ok_or_else(|| {
                                    Error::InvalidShape("Flung sc row OOB".to_owned())
                                })?;
                            dst.copy_from_slice(sc_row);
                        }
                        None => dst.fill(ZERO_F32),
                    }
                }
                sc_proj.forward_vec(&concat_buf, &mut rep_buf)?;
            } else {
                rep_buf.copy_from_slice(x_row);
            }
            match self.spec.input_norm {
                FlungInputNorm::None => {}
                FlungInputNorm::LayerNorm => {
                    layer_norm_no_affine(&rep_buf, &mut norm_buf)?;
                    rep_buf.copy_from_slice(&norm_buf);
                }
                FlungInputNorm::RmsNorm => {
                    if let Some(ref scale) = self.input_norm_scale {
                        rms_norm_with_scale_inplace(&mut rep_buf, scale)?;
                    }
                }
            }
            let h_row = h
                .get_mut(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("Flung h row OOB".to_owned()))?;
            if let Some(ref ih) = self.input_head {
                ih.forward_vec(&rep_buf, h_row)?;
            } else {
                h_row.copy_from_slice(&rep_buf);
            }
        }

        let mut cond = self.time_embed.embed_scalar(t)?;
        if let Some(tr) = t_ref {
            let Some(ref rte) = self.ref_time_embed else {
                return Err(Error::InvalidArgument(
                    "Flung t_ref requires flow_map=true".to_owned(),
                ));
            };
            if t != ZERO_F32 {
                let c_ref = rte.embed_scalar(tr)?;
                for (dst, &add) in cond.iter_mut().zip(c_ref.iter()) {
                    *dst += add;
                }
            }
        }
        let cond_silu: Vec<f32> = cond.into_iter().map(silu_f32).collect();
        for block in &self.blocks {
            block.forward_sequence(&mut h, seq_len, &cond_silu, self.rope_theta)?;
        }
        Ok(h)
    }

    /// Project a single pre-head normalized hidden vector (`[d_model]`, already passed through
    /// `norm_out` + `output_head.norm`) through exact `output_head.proj.{weight,bias}` (`[vocab_size]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch.
    pub fn project_output_head(
        &self,
        pre_head_normed: &[f32],
        out_logits: &mut [f32],
    ) -> Result<()> {
        self.output_head_proj
            .forward_vec(pre_head_normed, out_logits)
    }

    /// Execute one continuous flow-map step over `[seq_len, embed_rep_dim]` state `x_t` at flow
    /// time `t` (plus optional reference time `t_ref` and optional `self_cond`), returning
    /// `(logits [seq_len * vocab_size], optional velocity [seq_len * embed_rep_dim])`.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatches or invalid flow-map arguments.
    pub fn forward_flow_step(
        &self,
        x_t: &[f32],
        seq_len: usize,
        t: f32,
        t_ref: Option<f32>,
        self_cond: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let rep_dim = self.spec.embed_rep_dim;
        let d_model = self.spec.d_model;
        let h = self.run_dit_blocks(x_t, seq_len, t, t_ref, self_cond)?;
        let mut logits = vec![ZERO_F32; seq_len.saturating_mul(self.vocab_size)];
        let mut velocity = if self.flow_velocity_head.is_some() {
            Some(vec![ZERO_F32; seq_len.saturating_mul(rep_dim)])
        } else {
            None
        };
        let mut h_norm_out = vec![ZERO_F32; d_model];
        let mut h_head_norm = vec![ZERO_F32; d_model];

        for pos in 0..seq_len {
            let h_row = h
                .get(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("Flung final h OOB".to_owned()))?;
            layer_norm_no_affine(h_row, &mut h_norm_out)?;
            layer_norm_no_affine(&h_norm_out, &mut h_head_norm)?;
            let logit_row = logits
                .get_mut(pos * self.vocab_size..(pos + 1) * self.vocab_size)
                .ok_or_else(|| Error::InvalidShape("Flung logits OOB".to_owned()))?;
            self.output_head_proj.forward_vec(&h_head_norm, logit_row)?;
            if let (Some(fvh), Some(vel_vec)) = (&self.flow_velocity_head, velocity.as_mut()) {
                let vel_row = vel_vec
                    .get_mut(pos * rep_dim..(pos + 1) * rep_dim)
                    .ok_or_else(|| Error::InvalidShape("Flung velocity OOB".to_owned()))?;
                fvh.forward_vec(&h_norm_out, vel_row)?;
            }
        }
        Ok((logits, velocity))
    }

    /// Execute a default flow-map forward pass for discrete `tokens`, returning final-position
    /// hidden/logit output via `Model::forward` integration.
    ///
    /// # Errors
    /// Returns [`Error`] on empty `tokens` or projection errors.
    pub fn forward_tokens_default_step(
        &self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let x_t = self.clean_state_from_ids(tokens)?;
        let t_ref = self.spec.flow_map.then_some(DEFAULT_FLOW_STEP_T_REF);
        self.forward_flow_step(&x_t, tokens.len(), DEFAULT_FLOW_STEP_T, t_ref, None)
    }

    /// Execute the `TextDiT` blocks for `tokens` at flow time `t` and write the pre-head normalized
    /// hidden states (`[tokens.len() * d_model]`) into `out_normed` for `Model::forward` integration.
    ///
    /// # Errors
    /// Returns [`Error`] on empty `tokens` or shape mismatches.
    pub fn forward_tokens_to_pre_head_hidden(
        &self,
        tokens: &[u32],
        t: f32,
        t_ref: Option<f32>,
        self_cond: Option<&[f32]>,
        out_normed: &mut [f32],
    ) -> Result<()> {
        let d_model = self.spec.d_model;
        let seq_len = tokens.len();
        if seq_len == 0 || out_normed.len() != seq_len.saturating_mul(d_model) {
            return Err(Error::InvalidShape(format!(
                "Flung pre_head out_normed len {} != seq_len ({seq_len}) * d_model ({d_model})",
                out_normed.len()
            )));
        }
        let x_t = self.clean_state_from_ids(tokens)?;
        let h = self.run_dit_blocks(&x_t, seq_len, t, t_ref, self_cond)?;
        let mut h_norm_out = vec![ZERO_F32; d_model];
        for pos in 0..seq_len {
            let h_row = h
                .get(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("Flung pre_head final h OOB".to_owned()))?;
            let dst = out_normed
                .get_mut(pos * d_model..(pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("Flung pre_head dst OOB".to_owned()))?;
            layer_norm_no_affine(h_row, &mut h_norm_out)?;
            layer_norm_no_affine(&h_norm_out, dst)?;
        }
        Ok(())
    }

    /// Run multi-step Euler flow-map denoising conditioned on the full `prefix_tokens` sequence
    /// (`0..prefix_len` pinned to clean embeddings, slot `prefix_len` denoised across `num_steps`
    /// from `t = 1.0` to `0.0` with `self_cond_proj` + `time_embed`/`ref_time_embed`), writing
    /// the final pre-head normalized hidden vector (`[d_model]`) for the next-token slot.
    ///
    /// # Errors
    /// Returns [`Error`] on empty `prefix_tokens` or dimension mismatches.
    pub fn forward_prefix_flow_map_step(
        &self,
        prefix_tokens: &[u32],
        num_steps: usize,
        out_last_pre_head: &mut [f32],
    ) -> Result<()> {
        let d_model = self.spec.d_model;
        let rep_dim = self.spec.embed_rep_dim;
        if prefix_tokens.is_empty() || out_last_pre_head.len() != d_model {
            return Err(Error::InvalidShape(format!(
                "Flung prefix flow step requires non-empty prefix and out len == {d_model}, got ({}, {})",
                prefix_tokens.len(),
                out_last_pre_head.len()
            )));
        }
        let steps = num_steps.max(1);
        let steps_f64 = usize_to_f64_bounded(steps);
        let dt = f64_to_f32_lossy(ONE_F64 / steps_f64, ONE_F32);
        let clean_prefix = self.clean_state_from_ids(prefix_tokens)?;
        let prefix_len = prefix_tokens.len();
        let seq_len = prefix_len.saturating_add(1);
        let last_pos = prefix_len;

        let mut x_t = vec![ZERO_F32; seq_len.saturating_mul(rep_dim)];
        if let Some(dst) = x_t.get_mut(..clean_prefix.len()) {
            dst.copy_from_slice(&clean_prefix);
        }
        let mut self_cond_buf: Option<Vec<f32>> = None;
        let mut h_norm_out = vec![ZERO_F32; d_model];
        let mut vel_row = vec![ZERO_F32; rep_dim];

        for step_idx in 0..steps {
            let t_cur = f64_to_f32_lossy(
                ONE_F64 - usize_to_f64_bounded(step_idx) / steps_f64,
                ZERO_F32,
            );
            let t_next = f64_to_f32_lossy(
                ONE_F64 - usize_to_f64_bounded(step_idx + 1) / steps_f64,
                ZERO_F32,
            );
            let t_ref = self.spec.flow_map.then_some(t_next);
            let sc_arg = if self.self_cond_proj.is_some() {
                self_cond_buf.as_deref()
            } else {
                None
            };
            let h = self.run_dit_blocks(&x_t, seq_len, t_cur, t_ref, sc_arg)?;
            let last_h = h
                .get(last_pos * d_model..(last_pos + 1) * d_model)
                .ok_or_else(|| Error::InvalidShape("Flung prefix last h OOB".to_owned()))?;
            layer_norm_no_affine(last_h, &mut h_norm_out)?;
            if let Some(ref fvh) = self.flow_velocity_head {
                fvh.forward_vec(&h_norm_out, &mut vel_row)?;
            } else if rep_dim == d_model {
                vel_row.copy_from_slice(&h_norm_out);
            } else {
                vel_row.fill(ZERO_F32);
            }
            if let Some(slot) = x_t.get_mut(last_pos * rep_dim..(last_pos + 1) * rep_dim) {
                for (xv, &vv) in slot.iter_mut().zip(vel_row.iter()) {
                    *xv = dt.mul_add(vv, *xv);
                }
            }
            if self.self_cond_proj.is_some() {
                self_cond_buf = Some(x_t.clone());
            }
            if step_idx + 1 == steps {
                layer_norm_no_affine(&h_norm_out, out_last_pre_head)?;
            }
        }
        Ok(())
    }
}
