//! `UltravoxModel` audio multimodal projector loader and runtime (`Track L208.C`).
//!
//! Executes `stack_factor` frame stacking -> `ln_pre` -> `linear_1` (`SwiGLU`/`GELU`) ->
//! `ln_mid` -> `linear_2` -> `ln_post` for `salesforce-sovereign-intelligence/SOV-Omni-1-Mini`.

use flm_common::{Error, ModelSpec, Result, sampling::f64_to_f32_lossy};
use flm_safetensors::SafeTensors;

use super::super::tensors::load_tensor_as_f32;

const ZERO_F32: f32 = 0.0;
const ONE_F64: f64 = 1.0;
const DEFAULT_NORM_EPS: f32 = 1.0e-5;
const GELU_HALF: f32 = 0.5;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC_COEFF: f32 = 0.044_715;

const PREFIX_MM_PROJ: &str = "multi_modal_projector.";
const TENSOR_LN_PRE_W: &str = "multi_modal_projector.ln_pre.weight";
const TENSOR_LN_PRE_B: &str = "multi_modal_projector.ln_pre.bias";
const TENSOR_LINEAR_1_W: &str = "multi_modal_projector.linear_1.weight";
const TENSOR_LINEAR_1_B: &str = "multi_modal_projector.linear_1.bias";
const TENSOR_LN_MID_W: &str = "multi_modal_projector.ln_mid.weight";
const TENSOR_LN_MID_B: &str = "multi_modal_projector.ln_mid.bias";
const TENSOR_LINEAR_2_W: &str = "multi_modal_projector.linear_2.weight";
const TENSOR_LINEAR_2_B: &str = "multi_modal_projector.linear_2.bias";
const TENSOR_LN_POST_W: &str = "multi_modal_projector.ln_post.weight";
const TENSOR_LN_POST_B: &str = "multi_modal_projector.ln_post.bias";

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    GELU_HALF * x * (1.0_f32 + (GELU_SQRT_2_OVER_PI * (x + GELU_CUBIC_COEFF * x * x * x)).tanh())
}

/// Normalization layer (`RMSNorm` when `bias` is `None`, affine `LayerNorm` when `bias` is `Some`).
#[derive(Debug, Clone)]
pub struct UltravoxNorm {
    /// Scale weights `[dim]`.
    pub weight: Vec<f32>,
    /// Optional additive bias `[dim]` (enables mean-centered `LayerNorm`).
    pub bias: Option<Vec<f32>>,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl UltravoxNorm {
    fn load_optional(
        st: &SafeTensors,
        weight_key: &str,
        bias_key: &str,
        expected_dim: usize,
        eps: f32,
    ) -> Result<Option<Self>> {
        if st.desc(weight_key).is_none() {
            return Ok(None);
        }
        let weight = load_tensor_as_f32(st, weight_key)?;
        if weight.len() != expected_dim {
            return Err(Error::InvalidShape(format!(
                "Ultravox '{weight_key}' len {} != expected {expected_dim}",
                weight.len()
            )));
        }
        let bias = if st.desc(bias_key).is_some() {
            let b = load_tensor_as_f32(st, bias_key)?;
            if b.len() != expected_dim {
                return Err(Error::InvalidShape(format!(
                    "Ultravox '{bias_key}' len {} != expected {expected_dim}",
                    b.len()
                )));
            }
            Some(b)
        } else {
            None
        };
        Ok(Some(Self { weight, bias, eps }))
    }

    fn forward_inplace(&self, x: &mut [f32]) -> Result<()> {
        let dim = self.weight.len();
        if x.len() != dim || dim == 0 {
            return Err(Error::InvalidShape(format!(
                "UltravoxNorm len {} != expected {dim}",
                x.len()
            )));
        }
        let dim_u32 = u32::try_from(dim)
            .map_err(|e| Error::InvalidShape(format!("UltravoxNorm dim overflow: {e}")))?;
        let denom = f64::from(dim_u32);
        let eps_f64 = f64::from(self.eps);
        if let Some(ref b) = self.bias {
            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / denom;
            let var = x
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / denom;
            let inv_std = ONE_F64 / (var + eps_f64).sqrt();
            for ((dst, &w), &bv) in x.iter_mut().zip(self.weight.iter()).zip(b.iter()) {
                let normed = (f64::from(*dst) - mean) * inv_std * f64::from(w) + f64::from(bv);
                *dst = f64_to_f32_lossy(normed, ZERO_F32);
            }
        } else {
            let mean_sq = x
                .iter()
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum::<f64>()
                / denom;
            let inv_rms = ONE_F64 / (mean_sq + eps_f64).sqrt();
            for (dst, &w) in x.iter_mut().zip(self.weight.iter()) {
                let normed = f64::from(*dst) * inv_rms * f64::from(w);
                *dst = f64_to_f32_lossy(normed, ZERO_F32);
            }
        }
        Ok(())
    }
}

/// Dense `f32` linear projection `[out_features, in_features]` with optional bias.
#[derive(Debug, Clone)]
pub struct UltravoxLinear {
    /// Input feature width.
    pub in_features: usize,
    /// Output feature width.
    pub out_features: usize,
    /// Row-major weights `[out_features * in_features]`.
    pub weight: Vec<f32>,
    /// Optional additive bias `[out_features]`.
    pub bias: Option<Vec<f32>>,
}

impl UltravoxLinear {
    fn load(st: &SafeTensors, weight_key: &str, bias_key: &str) -> Result<Self> {
        let desc = st
            .desc(weight_key)
            .ok_or_else(|| Error::MissingTensor(weight_key.to_owned()))?;
        let shape = desc.shape.as_slice();
        let [out_features, in_features] = *shape else {
            return Err(Error::InvalidShape(format!(
                "Ultravox '{weight_key}' expected 2D [out, in], got {shape:?}"
            )));
        };
        if out_features == 0 || in_features == 0 {
            return Err(Error::InvalidShape(format!(
                "Ultravox '{weight_key}' requires positive dimensions, got {shape:?}"
            )));
        }
        let weight = load_tensor_as_f32(st, weight_key)?;
        let bias = if st.desc(bias_key).is_some() {
            let b = load_tensor_as_f32(st, bias_key)?;
            if b.len() != out_features {
                return Err(Error::InvalidShape(format!(
                    "Ultravox '{bias_key}' len {} != out_features {out_features}",
                    b.len()
                )));
            }
            Some(b)
        } else {
            None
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
                "UltravoxLinear forward mismatch: got ({}, {}), expected ({}, {})",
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
                    .ok_or_else(|| Error::InvalidShape("UltravoxLinear bias OOB".to_owned()))?;
                acc += bv;
            }
            *dst = acc;
        }
        Ok(())
    }
}

/// Loaded `UltravoxModel` audio `multi_modal_projector` runtime (`Track L208.C`).
#[derive(Debug, Clone)]
pub struct UltravoxAudioProjector {
    /// Consecutive encoder frames stacked per projected audio token (`UltravoxExtensionSpec::stack_factor`).
    pub stack_factor: usize,
    /// Optional audio placeholder token ID (`UltravoxExtensionSpec::audio_token_index`).
    pub audio_token_index: Option<u32>,
    /// Single audio encoder frame width (`linear_1.in_features / stack_factor`).
    pub audio_dim: usize,
    /// Target LLM embedding hidden width (`linear_2.out_features`).
    pub text_hidden_size: usize,
    /// Optional pre-projection normalization (`multi_modal_projector.ln_pre`).
    pub ln_pre: Option<UltravoxNorm>,
    /// First linear projection (`multi_modal_projector.linear_1`).
    pub linear_1: UltravoxLinear,
    /// `true` when `linear_1` outputs `2 * linear_2.in_features` for `SwiGLU`; `false` for `GELU`.
    pub use_swiglu: bool,
    /// Optional mid-projection normalization (`multi_modal_projector.ln_mid`).
    pub ln_mid: Option<UltravoxNorm>,
    /// Second linear projection (`multi_modal_projector.linear_2`).
    pub linear_2: UltravoxLinear,
    /// Optional post-projection normalization (`multi_modal_projector.ln_post`).
    pub ln_post: Option<UltravoxNorm>,
}

impl UltravoxAudioProjector {
    /// Stack `audio_frames` (`[num_frames, audio_dim]`) by `stack_factor` and project into
    /// `[ceil(num_frames / stack_factor), text_hidden_size]` LLM embeddings.
    ///
    /// # Errors
    /// Returns [`Error`] on empty input or dimension mismatch.
    pub fn project_audio_frames(
        &self,
        audio_frames: &[f32],
        num_frames: usize,
    ) -> Result<Vec<f32>> {
        let expected_in = num_frames.saturating_mul(self.audio_dim);
        if num_frames == 0 || audio_frames.len() != expected_in {
            return Err(Error::InvalidShape(format!(
                "UltravoxAudioProjector input len {} != num_frames ({num_frames}) * audio_dim ({})",
                audio_frames.len(),
                self.audio_dim
            )));
        }
        let stacked_dim = self.linear_1.in_features;
        let out_tokens = num_frames.div_ceil(self.stack_factor);
        let mut out = vec![ZERO_F32; out_tokens.saturating_mul(self.text_hidden_size)];
        let mut stacked = vec![ZERO_F32; stacked_dim];
        let mut lin1_out = vec![ZERO_F32; self.linear_1.out_features];
        let mut mid = vec![ZERO_F32; self.linear_2.in_features];

        for tok_idx in 0..out_tokens {
            stacked.fill(ZERO_F32);
            let frame_start = tok_idx.saturating_mul(self.stack_factor);
            for k in 0..self.stack_factor {
                let f_idx = frame_start.saturating_add(k);
                if f_idx >= num_frames {
                    break;
                }
                let src = audio_frames
                    .get(f_idx * self.audio_dim..(f_idx + 1) * self.audio_dim)
                    .ok_or_else(|| Error::InvalidShape("Ultravox frame slice OOB".to_owned()))?;
                let dst = stacked
                    .get_mut(k * self.audio_dim..(k + 1) * self.audio_dim)
                    .ok_or_else(|| Error::InvalidShape("Ultravox stacked slice OOB".to_owned()))?;
                dst.copy_from_slice(src);
            }
            if let Some(ref norm) = self.ln_pre {
                norm.forward_inplace(&mut stacked)?;
            }
            self.linear_1.forward_vec(&stacked, &mut lin1_out)?;
            if self.use_swiglu {
                let half = self.linear_2.in_features;
                let (gate_part, val_part) = lin1_out.split_at(half);
                for ((dst, &g), &v) in mid.iter_mut().zip(gate_part.iter()).zip(val_part.iter()) {
                    *dst = silu_f32(g) * v;
                }
            } else {
                for (dst, &v) in mid.iter_mut().zip(lin1_out.iter()) {
                    *dst = gelu_f32(v);
                }
            }
            if let Some(ref norm) = self.ln_mid {
                norm.forward_inplace(&mut mid)?;
            }
            let out_row = out
                .get_mut(tok_idx * self.text_hidden_size..(tok_idx + 1) * self.text_hidden_size)
                .ok_or_else(|| Error::InvalidShape("Ultravox out row OOB".to_owned()))?;
            self.linear_2.forward_vec(&mid, out_row)?;
            if let Some(ref norm) = self.ln_post {
                norm.forward_inplace(out_row)?;
            }
        }
        Ok(out)
    }

    /// Replace occurrences of `audio_token_index` in `tokens` with sequentially projected audio
    /// embeddings inside `text_embeds` (`[tokens.len(), text_hidden_size]`).
    ///
    /// # Errors
    /// Returns [`Error`] if `audio_token_index` is unset, embedding shapes mismatch, or placeholder
    /// count exceeds projected audio tokens.
    pub fn splice_into_token_embeddings(
        &self,
        tokens: &[u32],
        text_embeds: &[f32],
        audio_frames: &[f32],
        num_frames: usize,
    ) -> Result<Vec<f32>> {
        let Some(audio_tok_id) = self.audio_token_index else {
            return Err(Error::Config(
                "UltravoxAudioProjector cannot splice without audio_token_index".to_owned(),
            ));
        };
        let expected_text = tokens.len().saturating_mul(self.text_hidden_size);
        if text_embeds.len() != expected_text {
            return Err(Error::InvalidShape(format!(
                "Ultravox text_embeds len {} != tokens.len() ({}) * hidden ({})",
                text_embeds.len(),
                tokens.len(),
                self.text_hidden_size
            )));
        }
        let projected = self.project_audio_frames(audio_frames, num_frames)?;
        let audio_toks = projected.len().div_euclid(self.text_hidden_size);
        let mut merged = text_embeds.to_vec();
        let mut audio_cursor = 0usize;
        for (pos, &tok) in tokens.iter().enumerate() {
            if tok != audio_tok_id {
                continue;
            }
            if audio_cursor >= audio_toks {
                return Err(Error::InvalidShape(format!(
                    "Ultravox audio placeholders exceeded projected audio tokens ({audio_toks})"
                )));
            }
            let src = projected
                .get(
                    audio_cursor * self.text_hidden_size
                        ..(audio_cursor + 1) * self.text_hidden_size,
                )
                .ok_or_else(|| Error::InvalidShape("Ultravox projected audio OOB".to_owned()))?;
            let dst = merged
                .get_mut(pos * self.text_hidden_size..(pos + 1) * self.text_hidden_size)
                .ok_or_else(|| Error::InvalidShape("Ultravox merged embed OOB".to_owned()))?;
            dst.copy_from_slice(src);
            audio_cursor += 1;
        }
        Ok(merged)
    }
}

/// Load `UltravoxModel`'s `multi_modal_projector.*` weights when `spec.quirks.ultravox()` is set
/// and `multi_modal_projector.linear_1.weight` is present in `st`.
///
/// # Errors
/// Returns [`Error`] if projector tensors are partially missing or violate `stack_factor` /
/// `hidden_size` invariants.
pub(crate) fn load_ultravox_projector_if_present(
    st: &SafeTensors,
    spec: &ModelSpec,
) -> Result<Option<UltravoxAudioProjector>> {
    let Some(uv) = spec.quirks.ultravox() else {
        return Ok(None);
    };
    let has_any_proj = st
        .tensor_names()
        .any(|name| name.starts_with(PREFIX_MM_PROJ));
    if !has_any_proj {
        return Ok(None);
    }
    if uv.stack_factor == 0 {
        return Err(Error::Config(
            "UltravoxExtensionSpec stack_factor must be > 0".to_owned(),
        ));
    }
    let linear_1 = UltravoxLinear::load(st, TENSOR_LINEAR_1_W, TENSOR_LINEAR_1_B)?;
    let linear_2 = UltravoxLinear::load(st, TENSOR_LINEAR_2_W, TENSOR_LINEAR_2_B)?;
    if !linear_1.in_features.is_multiple_of(uv.stack_factor) {
        return Err(Error::InvalidShape(format!(
            "Ultravox linear_1.in_features ({}) not divisible by stack_factor ({})",
            linear_1.in_features, uv.stack_factor
        )));
    }
    if linear_2.out_features != spec.dims.hidden_size {
        return Err(Error::InvalidShape(format!(
            "Ultravox linear_2.out_features ({}) != text hidden_size ({})",
            linear_2.out_features, spec.dims.hidden_size
        )));
    }
    let use_swiglu = if linear_1.out_features == linear_2.in_features.saturating_mul(2) {
        true
    } else if linear_1.out_features == linear_2.in_features {
        false
    } else {
        return Err(Error::InvalidShape(format!(
            "Ultravox linear_1.out_features ({}) must equal linear_2.in_features ({}) or 2x for SwiGLU",
            linear_1.out_features, linear_2.in_features
        )));
    };
    let eps = f64_to_f32_lossy(spec.norm.eps, DEFAULT_NORM_EPS);
    let ln_pre = UltravoxNorm::load_optional(
        st,
        TENSOR_LN_PRE_W,
        TENSOR_LN_PRE_B,
        linear_1.in_features,
        eps,
    )?;
    let ln_mid = UltravoxNorm::load_optional(
        st,
        TENSOR_LN_MID_W,
        TENSOR_LN_MID_B,
        linear_2.in_features,
        eps,
    )?;
    let ln_post = UltravoxNorm::load_optional(
        st,
        TENSOR_LN_POST_W,
        TENSOR_LN_POST_B,
        linear_2.out_features,
        eps,
    )?;
    let audio_dim = linear_1.in_features.div_euclid(uv.stack_factor);
    Ok(Some(UltravoxAudioProjector {
        stack_factor: uv.stack_factor,
        audio_token_index: uv.audio_token_index,
        audio_dim,
        text_hidden_size: linear_2.out_features,
        ln_pre,
        linear_1,
        use_swiglu,
        ln_mid,
        linear_2,
        ln_post,
    }))
}
