//! Runtime extension weight structures for late-2026 architectures (`Track L207.B`):
//! - Multi-stream Sinkhorn `mHC` (`GLM-5.3-Flash`, `DeepSeek-V4`) & 4-stream low-rank `HC` (`Qwen4`)
//! - `Amazon-FMR/Ergo` learnable post-residual scales & `moe_expert_output_rms_norm`
//! - `LiquidAI/LFM3` causal short-conv (`conv_L_cache = 7`) & scaled zero-tail partial `RoPE`
//! - `DeepSeek-V4` grouped low-rank output projection (`o_lora_rank`) & `MQA-512` `wkv`

use flm_common::{Error, Result, RopeStyle, sampling::f64_to_f32_lossy};

use crate::{
    arch::deepseek::SinkhornMhcSpec,
    modules::{
        linear::QuantLinear,
        mhc::{MhcCoefficients, MhcCollapseMode, MhcLayerSiteWeights, MhcStreamState},
        norm::RmsNorm,
    },
};

const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const ZERO_F64: f64 = 0.0;
const ONE_F64: f64 = 1.0;
const TWO_F64: f64 = 2.0;

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= ZERO_F64 {
        ONE_F64 / (ONE_F64 + (-x).exp())
    } else {
        let e = x.exp();
        e / (ONE_F64 + e)
    }
}

/// Global initial multi-stream mixer for `Qwen4-35B-A3B` (`hyper_connection_mixer.*`).
#[derive(Debug, Clone)]
pub struct Qwen4HcMixer {
    /// Number of parallel residual streams (`hc_count`, e.g. `4`).
    pub num_streams: usize,
    /// Bottleneck rank (`hc_lowrank`, e.g. `256`).
    pub lowrank: usize,
    /// Hidden dimension per stream.
    pub hidden_size: usize,
    /// Input `RMSNorm` (`hc_norm.weight`, `[hidden_size]`).
    pub hc_norm: RmsNorm,
    /// Down-projection (`input_mix_weight_down.weight`, `[lowrank, hidden_size]`).
    pub input_mix_weight_down: Vec<f32>,
    /// Up-projection (`input_mix_weight_up.weight`, `[num_streams, lowrank]`).
    pub input_mix_weight_up: Vec<f32>,
}

impl Qwen4HcMixer {
    /// Expand a single token embedding `[hidden_size]` into `[num_streams, hidden_size]` streams
    /// weighted by `1 + 2 * (sigmoid(up @ (down @ hc_norm(embed))) - 0.5)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::NanPoisoning`] on shape or finiteness errors.
    pub fn expand_embedding(&self, embedding: &[f32]) -> Result<MhcStreamState> {
        if embedding.len() != self.hidden_size {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcMixer embedding len {} != hidden_size {}",
                embedding.len(),
                self.hidden_size
            )));
        }
        let mut normed = vec![ZERO_F32; self.hidden_size];
        self.hc_norm.forward(embedding, &mut normed);
        let mut hidden_lr = vec![ZERO_F64; self.lowrank];
        for (dst, row) in hidden_lr
            .iter_mut()
            .zip(self.input_mix_weight_down.chunks_exact(self.hidden_size))
        {
            *dst = row
                .iter()
                .zip(normed.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
        }
        let mut streams = Vec::with_capacity(self.num_streams.saturating_mul(self.hidden_size));
        for row in self.input_mix_weight_up.chunks_exact(self.lowrank) {
            let logit: f64 = row
                .iter()
                .zip(hidden_lr.iter())
                .map(|(&w, &h)| f64::from(w) * h)
                .sum();
            let scale = f64_to_f32_lossy(TWO_F64 * sigmoid_f64(logit), ONE_F32);
            for &val in embedding {
                streams.push(val * scale);
            }
        }
        MhcStreamState::from_streams(self.num_streams, self.hidden_size, streams)
    }
}

/// Per-layer low-rank Hyper-Connection site (`Qwen4-35B-A3B` `attn_hyper_connection` / `mlp_hyper_connection`).
#[derive(Debug, Clone)]
pub struct Qwen4HcSite {
    /// Number of parallel residual streams (`hc_count`, e.g. `4`).
    pub num_streams: usize,
    /// Bottleneck rank (`hc_lowrank`, e.g. `256`).
    pub lowrank: usize,
    /// Hidden dimension per stream.
    pub hidden_size: usize,
    /// Static block injection weights (`block_inject_weight.weight`, `[num_streams]`).
    pub block_inject_weight: Vec<f32>,
    /// Site `RMSNorm` (`hc_norm.weight`, `[hidden_size]` or `[num_streams * hidden_size]`).
    pub hc_norm: RmsNorm,
    /// Low-rank down projection (`input_mix_weight_down.weight`, `[lowrank, norm_dim]`).
    pub input_mix_weight_down: Vec<f32>,
    /// Low-rank up projection (`input_mix_weight_up.weight`, `[up_rows, lowrank]`).
    pub input_mix_weight_up: Vec<f32>,
}

impl Qwen4HcSite {
    /// Compute doubly-stochastic `MhcCoefficients` from the active multi-stream state using
    /// `hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`, and `block_inject_weight`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or [`Error::NanPoisoning`].
    pub fn compute_coefficients(
        &self,
        streams: &[f32],
        spec: &SinkhornMhcSpec,
    ) -> Result<MhcCoefficients> {
        let flat_dim = self.num_streams.saturating_mul(self.hidden_size);
        if streams.len() != flat_dim {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcSite streams len {} != flat_dim {flat_dim}",
                streams.len()
            )));
        }
        let norm_dim = self.hc_norm.dim;
        let mut normed = vec![ZERO_F32; norm_dim];
        if norm_dim == flat_dim {
            self.hc_norm.forward(streams, &mut normed);
        } else if norm_dim == self.hidden_size {
            let mut mean_buf = vec![ZERO_F32; self.hidden_size];
            let inv_n = ONE_F32 / crate::modules::dim_to_f32_checked(self.num_streams.max(1));
            for stream in streams.chunks_exact(self.hidden_size) {
                for (dst, &src) in mean_buf.iter_mut().zip(stream) {
                    *dst += src * inv_n;
                }
            }
            self.hc_norm.forward(&mean_buf, &mut normed);
        } else {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcSite hc_norm dim {norm_dim} matches neither hidden_size {} nor flat_dim {flat_dim}",
                self.hidden_size
            )));
        }

        let mut lr = vec![ZERO_F64; self.lowrank];
        for (dst, row) in lr
            .iter_mut()
            .zip(self.input_mix_weight_down.chunks_exact(norm_dim))
        {
            *dst = row
                .iter()
                .zip(normed.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
        }
        let up_rows = self
            .input_mix_weight_up
            .len()
            .checked_div(self.lowrank)
            .ok_or_else(|| Error::InvalidShape("Qwen4HcSite lowrank cannot be zero".to_owned()))?;
        let mut up_logits = Vec::with_capacity(up_rows);
        for row in self.input_mix_weight_up.chunks_exact(self.lowrank) {
            let v: f64 = row
                .iter()
                .zip(lr.iter())
                .map(|(&w, &h)| f64::from(w) * h)
                .sum();
            up_logits.push(v);
        }

        let n = self.num_streams;
        if n < 2 {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcSite requires num_streams >= 2, got {n}"
            )));
        }
        if self.block_inject_weight.len() != n {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcSite block_inject_weight len {} != num_streams {n}",
                self.block_inject_weight.len()
            )));
        }
        let expected_full = n.saturating_mul(n).saturating_add(n.saturating_mul(2));
        let expected_compact = n.saturating_mul(n).saturating_add(n);
        let (has_post_dyn, res_offset) = if up_logits.len() == expected_full {
            (true, n.saturating_mul(2))
        } else if up_logits.len() == expected_compact {
            (false, n)
        } else {
            return Err(Error::InvalidShape(format!(
                "Qwen4HcSite input_mix_weight_up produced {} logits; expected {expected_full} (full) or {expected_compact} (compact) for num_streams={n}",
                up_logits.len()
            )));
        };

        let mut h_pre = Vec::with_capacity(n);
        let mut h_post = Vec::with_capacity(n);
        let mut res_logits = vec![ZERO_F64; n.saturating_mul(n)];

        for i in 0..n {
            let pre_logit = *up_logits.get(i).ok_or_else(|| {
                Error::InvalidShape(format!("Qwen4HcSite pre_logit index {i} OOB"))
            })?;
            h_pre.push(f64_to_f32_lossy(sigmoid_f64(pre_logit), ZERO_F32));
            let inj = f64::from(*self.block_inject_weight.get(i).ok_or_else(|| {
                Error::InvalidShape(format!("Qwen4HcSite block_inject_weight index {i} OOB"))
            })?);
            let post_extra = if has_post_dyn {
                *up_logits.get(n + i).ok_or_else(|| {
                    Error::InvalidShape(format!("Qwen4HcSite post_logit index {} OOB", n + i))
                })?
            } else {
                ZERO_F64
            };
            h_post.push(f64_to_f32_lossy(
                TWO_F64 * sigmoid_f64(inj + post_extra),
                ONE_F32,
            ));
        }

        for r in 0..n {
            for c in 0..n {
                let idx = r.saturating_mul(n).saturating_add(c);
                let base = if r == c { ONE_F64 } else { ZERO_F64 };
                let dyn_val = *up_logits.get(res_offset + idx).ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "Qwen4HcSite res_logit index {} OOB",
                        res_offset + idx
                    ))
                })?;
                let slot = res_logits
                    .get_mut(idx)
                    .ok_or_else(|| Error::InvalidShape("Qwen4HcSite res_logits OOB".to_owned()))?;
                *slot = base + dyn_val;
            }
        }

        let projected = spec
            .project_doubly_stochastic(&res_logits)
            .map_err(|err| Error::InvalidArgument(err.to_string()))?;
        let h_res = projected
            .into_iter()
            .map(|v| f64_to_f32_lossy(v, ZERO_F32))
            .collect();
        let coeffs = MhcCoefficients {
            h_pre,
            h_post,
            h_res,
        };
        coeffs.validate(n)?;
        Ok(coeffs)
    }

    /// Mix streams down to a single branch input vector before attention or MLP execution.
    ///
    /// # Errors
    /// Returns [`Error`] on shape or finiteness failures.
    pub fn mix_pre(
        &self,
        state: &MhcStreamState,
        spec: &SinkhornMhcSpec,
        out_branch_in: &mut [f32],
    ) -> Result<MhcCoefficients> {
        let coeffs = self.compute_coefficients(&state.streams, spec)?;
        state.read_branch_input(&coeffs.h_pre, out_branch_in)?;
        Ok(coeffs)
    }
}

/// Polymorphic multi-stream Hyper-Connection site (`Sinkhorn` `mHC` vs `Qwen4` low-rank `HC`).
#[derive(Debug, Clone)]
pub enum MhcSite {
    /// Standard Sinkhorn-Knopp `mHC` site (`GLM-5.3-Flash`, `DeepSeek-V4`).
    Sinkhorn(MhcLayerSiteWeights),
    /// Low-rank `HC` site (`Qwen4-35B-A3B`).
    Qwen4LowRank(Qwen4HcSite),
}

impl MhcSite {
    /// Pre-sublayer stream reduction producing branch input and mixing coefficients.
    ///
    /// # Errors
    /// Returns [`Error`] on shape, spec, or finiteness violations.
    pub fn mix_pre(
        &self,
        state: &MhcStreamState,
        spec: &SinkhornMhcSpec,
        out_branch_in: &mut [f32],
    ) -> Result<MhcCoefficients> {
        match self {
            Self::Sinkhorn(site) => site.mix_pre(state, spec, out_branch_in),
            Self::Qwen4LowRank(site) => site.mix_pre(state, spec, out_branch_in),
        }
    }

    /// Post-sublayer doubly-stochastic residual update across all streams.
    ///
    /// # Errors
    /// Returns [`Error`] on shape or finiteness violations.
    pub fn mix_post(
        &self,
        state: &mut MhcStreamState,
        coeffs: &MhcCoefficients,
        branch_out: &[f32],
        next_streams: &mut Vec<f32>,
    ) -> Result<()> {
        MhcLayerSiteWeights::mix_post(state, coeffs, branch_out, next_streams)
    }
}

/// Pair of `mHC` / `HC` mixing sites (attention + MLP) for one decoder layer.
#[derive(Debug, Clone)]
pub struct MhcLayerSites {
    /// Hyper-Connection site wrapping the attention / linear-attention sub-layer.
    pub attn: MhcSite,
    /// Hyper-Connection site wrapping the dense / MoE MLP sub-layer.
    pub mlp: MhcSite,
}

/// Model-level multi-stream Hyper-Connection (`mHC` / `Qwen4` `HC`) runtime extension attached to [`super::Model`].
#[derive(Debug, Clone)]
pub struct MhcModelExt {
    /// Sinkhorn projection parameters (`hc_mult`, `sinkhorn_iters`, `eps`).
    pub spec: SinkhornMhcSpec,
    /// Collapse mode reducing streams back to `[hidden_size]` before `final_norm`.
    pub collapse: MhcCollapseMode,
    /// Optional initial embedding-to-streams mixer (`Qwen4` `hyper_connection_mixer`).
    pub initial_mixer: Option<Qwen4HcMixer>,
    /// Per-layer `(attn, mlp)` Hyper-Connection mixing sites indexed by `layer_idx`.
    pub layers: Vec<MhcLayerSites>,
}

/// Learnable residual branch multiplier (`Ergo` `post_attention_residual.scale` / `post_ffn_residual.scale`).
#[derive(Debug, Clone, PartialEq)]
pub enum ResidualScale {
    /// Broadcast scalar multiplier (`[1]` tensor).
    Scalar(f32),
    /// Per-channel multiplier (`[hidden_size]` tensor).
    Channel(Vec<f32>),
}

impl ResidualScale {
    /// Parse a scale tensor (`len == 1` -> `Scalar`, `len == hidden` -> `Channel`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `vals.len()` is neither `1` nor `hidden`.
    pub fn from_vec(vals: Vec<f32>, hidden: usize, label: &str) -> Result<Self> {
        if let [single] = vals.as_slice() {
            Ok(Self::Scalar(*single))
        } else if vals.len() == hidden {
            Ok(Self::Channel(vals))
        } else {
            Err(Error::InvalidShape(format!(
                "ResidualScale '{label}' len {} must be 1 or hidden_size {hidden}",
                vals.len()
            )))
        }
    }

    /// Multiply `delta` in-place by this learnable residual scale.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if a channel scale length disagrees with `delta.len()`.
    pub fn scale_inplace(&self, delta: &mut [f32]) -> Result<()> {
        match self {
            Self::Scalar(s) => {
                let s_val = *s;
                for v in delta.iter_mut() {
                    *v *= s_val;
                }
                Ok(())
            }
            Self::Channel(scales) => {
                if scales.len() != delta.len() {
                    return Err(Error::InvalidShape(format!(
                        "ResidualScale channel len {} != delta len {}",
                        scales.len(),
                        delta.len()
                    )));
                }
                for (v, &s) in delta.iter_mut().zip(scales.iter()) {
                    *v *= s;
                }
                Ok(())
            }
        }
    }
}

/// Optional per-layer learnable residual multipliers (`post_attn` and `post_ffn`).
#[derive(Debug, Clone, Default)]
pub struct LayerResidualScales {
    /// Post-attention residual scale (`layers.{i}.post_attention_residual.scale`).
    pub post_attn: Option<ResidualScale>,
    /// Post-FFN residual scale (`layers.{i}.post_ffn_residual.scale`).
    pub post_ffn: Option<ResidualScale>,
}

/// Optional `Ergo` `moe_expert_output_rms_norm` norms applied to routed & shared MoE outputs.
#[derive(Debug, Clone, Default)]
pub struct MoeExpertOutputNorms {
    /// `RMSNorm` applied to routed experts' combined output (`expert_output_norm.scale`).
    pub expert_output_norm: Option<RmsNorm>,
    /// `RMSNorm` applied to shared expert output (`shared_expert_output_norm.scale`).
    pub shared_expert_output_norm: Option<RmsNorm>,
}

/// `LiquidAI/LFM3` gated depthwise causal short-convolution weights (`conv_L_cache = 7` / `4` / `3`).
#[derive(Debug, Clone)]
pub struct Lfm3ShortConvWeights {
    /// Input projection (`[3 * hidden_size, hidden_size]` for `(B, C, x)` or `[2 * hidden_size, hidden_size]`).
    pub in_proj: QuantLinear,
    /// Depthwise causal 1D convolution kernel (`[hidden_size, conv_kernel]`, row-major oldest-to-newest).
    pub conv_weight: Vec<f32>,
    /// Optional per-channel convolution bias (`[hidden_size]`).
    pub conv_bias: Option<Vec<f32>>,
    /// Output projection (`[hidden_size, hidden_size]`).
    pub out_proj: QuantLinear,
    /// Kernel width (`conv_L_cache`, e.g. `7`, `4`, or `3`).
    pub conv_kernel: usize,
    /// Hidden dimension (`hidden_size`).
    pub hidden_size: usize,
}

impl Lfm3ShortConvWeights {
    /// Ensure `conv_state` holds `(conv_kernel - 1) * hidden_size` elements (lazily resizing
    /// `SessionState::from_config` placeholder `Mamba2` states on first step).
    pub fn ensure_conv_state(&self, conv_state: &mut Vec<f32>) {
        let expected_state = self
            .conv_kernel
            .saturating_sub(1)
            .saturating_mul(self.hidden_size);
        if conv_state.len() != expected_state {
            conv_state.clear();
            conv_state.resize(expected_state, ZERO_F32);
        }
    }

    /// Execute one causal short-convolution token step, updating `conv_state`
    /// (`[(conv_kernel - 1) * hidden_size]`) in-place across decode steps.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any slice dimension disagrees with `(hidden_size, conv_kernel)`.
    pub fn step_token(&self, input: &[f32], conv_state: &mut [f32], out: &mut [f32]) -> Result<()> {
        let hidden = self.hidden_size;
        let kernel = self.conv_kernel;
        let frames = kernel.saturating_sub(1);
        if input.len() != hidden || out.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "Lfm3ShortConvWeights::step_token expected dim {hidden}, got input={} out={}",
                input.len(),
                out.len()
            )));
        }
        let expected_state = frames.saturating_mul(hidden);
        if conv_state.len() != expected_state {
            return Err(Error::InvalidShape(format!(
                "Lfm3ShortConvWeights conv_state len {} != expected {expected_state} ((k={kernel}-1)*d={hidden})",
                conv_state.len()
            )));
        }
        let expected_w = hidden.saturating_mul(kernel);
        if self.conv_weight.len() != expected_w {
            return Err(Error::InvalidShape(format!(
                "Lfm3ShortConvWeights conv_weight len {} != expected {expected_w}",
                self.conv_weight.len()
            )));
        }
        if let Some(bias) = &self.conv_bias
            && bias.len() != hidden
        {
            return Err(Error::InvalidShape(format!(
                "Lfm3ShortConvWeights conv_bias len {} != expected {hidden}",
                bias.len()
            )));
        }

        let in_rows = self.in_proj.out_features;
        let mut proj = vec![ZERO_F32; in_rows];
        self.in_proj.forward(input, &mut proj);

        let (b_gate, c_gate, x_in) = if in_rows == hidden.saturating_mul(3) {
            let (gate_in, rest) = proj.split_at(hidden);
            let (gate_out, val_in) = rest.split_at(hidden);
            (Some(gate_in), Some(gate_out), val_in)
        } else if in_rows == hidden.saturating_mul(2) {
            let (gate_in, val_in) = proj.split_at(hidden);
            (Some(gate_in), None, val_in)
        } else if in_rows == hidden {
            (None, None, proj.as_slice())
        } else {
            return Err(Error::InvalidShape(format!(
                "Lfm3ShortConvWeights in_proj out_features {in_rows} must be d, 2*d, or 3*d (d={hidden})"
            )));
        };

        let mut conv_out = vec![ZERO_F32; hidden];
        for (ch, out_slot) in conv_out.iter_mut().enumerate() {
            let x_val = *x_in
                .get(ch)
                .ok_or_else(|| Error::InvalidShape("Lfm3ShortConv x_in OOB".to_owned()))?;
            let bx = match b_gate {
                Some(gate_in) => {
                    let g = *gate_in.get(ch).ok_or_else(|| {
                        Error::InvalidShape("Lfm3ShortConv b_gate OOB".to_owned())
                    })?;
                    x_val * g
                }
                None => x_val,
            };
            let w_base = ch.saturating_mul(kernel);
            let mut acc = match &self.conv_bias {
                Some(bias) => *bias
                    .get(ch)
                    .ok_or_else(|| Error::InvalidShape("Lfm3ShortConv conv_bias OOB".to_owned()))?,
                None => ZERO_F32,
            };
            for frame_idx in 0..frames {
                let hist = *conv_state.get(frame_idx * hidden + ch).ok_or_else(|| {
                    Error::InvalidShape("Lfm3ShortConv conv_state OOB".to_owned())
                })?;
                let tap_w = *self.conv_weight.get(w_base + frame_idx).ok_or_else(|| {
                    Error::InvalidShape("Lfm3ShortConv conv_weight OOB".to_owned())
                })?;
                acc = hist.mul_add(tap_w, acc);
            }
            let cur_w = *self
                .conv_weight
                .get(w_base + frames)
                .ok_or_else(|| Error::InvalidShape("Lfm3ShortConv cur tap OOB".to_owned()))?;
            acc = bx.mul_add(cur_w, acc);

            // Shift rolling history window by 1 frame and store current `bx` at the newest slot.
            for frame_idx in 0..frames.saturating_sub(1) {
                let next_hist = *conv_state
                    .get((frame_idx + 1) * hidden + ch)
                    .ok_or_else(|| Error::InvalidShape("Lfm3ShortConv shift src OOB".to_owned()))?;
                let slot = conv_state
                    .get_mut(frame_idx * hidden + ch)
                    .ok_or_else(|| Error::InvalidShape("Lfm3ShortConv shift dst OOB".to_owned()))?;
                *slot = next_hist;
            }
            if frames > 0 {
                let tail = conv_state
                    .get_mut((frames - 1) * hidden + ch)
                    .ok_or_else(|| {
                        Error::InvalidShape("Lfm3ShortConv shift tail OOB".to_owned())
                    })?;
                *tail = bx;
            }

            *out_slot = match c_gate {
                Some(gate_out) => {
                    let g = *gate_out.get(ch).ok_or_else(|| {
                        Error::InvalidShape("Lfm3ShortConv c_gate OOB".to_owned())
                    })?;
                    acc * g
                }
                None => acc,
            };
        }

        self.out_proj.forward(&conv_out, out);
        Ok(())
    }
}

/// `DeepSeek-V4` low-rank output down-projection layout (`Dense` vs block-diagonal `Grouped`).
#[derive(Debug, Clone)]
pub enum DeepSeekV4OProjDown {
    /// Full dense bottleneck projection (`[o_lora_rank, num_heads * v_head_dim]`).
    Dense(QuantLinear),
    /// Block-diagonal grouped bottleneck projections (`o_groups` matrices, each
    /// `[o_lora_rank / o_groups, (num_heads * v_head_dim) / o_groups]`).
    Grouped(Vec<QuantLinear>),
}

/// `DeepSeek-V4` grouped low-rank attention output projection (`o_a_proj -> grouped o_a_layernorm -> o_b_proj`).
#[derive(Debug, Clone)]
pub struct DeepSeekV4OutputProj {
    /// Low-rank bottleneck projection (`Dense` or `o_groups` block-diagonal `Grouped`).
    pub o_a_proj: DeepSeekV4OProjDown,
    /// Bottleneck `RMSNorm` (`[o_lora_rank]`), applied independently per group when `o_groups > 1`.
    pub o_a_layernorm: RmsNorm,
    /// Output up-projection (`[hidden_size, o_lora_rank]`).
    pub o_b_proj: QuantLinear,
    /// Group count (`o_groups`, e.g. `8`).
    pub o_groups: usize,
}

impl DeepSeekV4OutputProj {
    /// Project concatenated multi-head attention output `[num_heads * v_head_dim]` to `[hidden_size]`,
    /// applying grouped bottleneck projection (when `Grouped`) and per-group `RMSNorm` across `o_groups`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if group divisibility or input/output dimensions mismatch.
    pub fn forward(&self, attn_out: &[f32], out: &mut [f32]) -> Result<()> {
        let groups = self.o_groups;
        let rank = self.o_a_layernorm.dim;
        if groups == 0 || rank == 0 || !rank.is_multiple_of(groups) {
            return Err(Error::InvalidShape(format!(
                "DeepSeekV4OutputProj requires o_groups >= 1 dividing o_lora_rank ({rank}), got o_groups={groups}"
            )));
        }
        if !attn_out.len().is_multiple_of(groups) {
            return Err(Error::InvalidShape(format!(
                "DeepSeekV4OutputProj input len {} is not divisible by o_groups {groups}",
                attn_out.len()
            )));
        }
        if out.len() != self.o_b_proj.out_features {
            return Err(Error::InvalidShape(format!(
                "DeepSeekV4OutputProj output len {} != o_b_proj out_features {}",
                out.len(),
                self.o_b_proj.out_features
            )));
        }
        if self.o_a_layernorm.weight.len() != rank {
            return Err(Error::InvalidShape(format!(
                "DeepSeekV4OutputProj o_a_layernorm weight len {} != rank {rank}",
                self.o_a_layernorm.weight.len()
            )));
        }

        let rank_per_group = rank.div_euclid(groups);
        let in_per_group = attn_out.len().div_euclid(groups);
        let mut o_latent = vec![ZERO_F32; rank];

        match &self.o_a_proj {
            DeepSeekV4OProjDown::Dense(proj) => {
                if attn_out.len() != proj.in_features || proj.out_features != rank {
                    return Err(Error::InvalidShape(format!(
                        "DeepSeekV4OutputProj Dense o_a_proj shape ({}x{}) != ({rank}x{})",
                        proj.out_features,
                        proj.in_features,
                        attn_out.len()
                    )));
                }
                proj.forward(attn_out, &mut o_latent);
            }
            DeepSeekV4OProjDown::Grouped(blocks) => {
                if blocks.len() != groups {
                    return Err(Error::InvalidShape(format!(
                        "DeepSeekV4OutputProj Grouped blocks len {} != o_groups {groups}",
                        blocks.len()
                    )));
                }
                for (block, (in_chunk, lat_chunk)) in blocks.iter().zip(
                    attn_out
                        .chunks_exact(in_per_group)
                        .zip(o_latent.chunks_exact_mut(rank_per_group)),
                ) {
                    if block.in_features != in_per_group || block.out_features != rank_per_group {
                        return Err(Error::InvalidShape(format!(
                            "DeepSeekV4OutputProj group block ({}x{}) != ({rank_per_group}x{in_per_group})",
                            block.out_features, block.in_features
                        )));
                    }
                    block.forward(in_chunk, lat_chunk);
                }
            }
        }

        let group_dim_u32 = u32::try_from(rank_per_group)
            .map_err(|err| Error::InvalidShape(format!("o_groups rank overflow: {err}")))?;
        let denom_f64 = f64::from(group_dim_u32);
        let eps_f64 = f64::from(self.o_a_layernorm.eps);
        for (lat_group, weight_group) in o_latent
            .chunks_exact_mut(rank_per_group)
            .zip(self.o_a_layernorm.weight.chunks_exact(rank_per_group))
        {
            let mut sum_sq = ZERO_F64;
            for &val in lat_group.iter() {
                let vf = f64::from(val);
                sum_sq = vf.mul_add(vf, sum_sq);
            }
            let inv_rms = ONE_F64 / ((sum_sq / denom_f64) + eps_f64).sqrt();
            for (dst, &w) in lat_group.iter_mut().zip(weight_group.iter()) {
                let scaled = f64::from(*dst) * inv_rms * f64::from(w);
                *dst = f64_to_f32_lossy(scaled, ZERO_F32);
            }
        }

        self.o_b_proj.forward(&o_latent, out);
        Ok(())
    }
}

/// Compressed `MQA-512` `wkv` attention weights for `DeepSeek-V4` / `DeepSeek-V4.1`.
#[derive(Debug, Clone)]
pub struct DeepSeekV4MqaWkvWeights {
    /// Query down-projection (`[q_lora_rank, hidden_size]`).
    pub q_a_proj: QuantLinear,
    /// Query latent `RMSNorm` (`[q_lora_rank]`).
    pub q_a_layernorm: RmsNorm,
    /// Query up-projection (`[num_heads * (head_dim + qk_rope_head_dim), q_lora_rank]`).
    pub q_b_proj: QuantLinear,
    /// Compressed shared `MQA-512` key/value + rotary key projection (`[head_dim + qk_rope_head_dim, hidden_size]`).
    pub wkv: QuantLinear,
    /// Optional `RMSNorm` applied to the `head_dim` KV latent slice (`[head_dim]`).
    pub kv_norm: Option<RmsNorm>,
    /// Number of query heads.
    pub num_heads: usize,
    /// Shared `MQA` key/value dimension (`512`).
    pub head_dim: usize,
    /// Rotary key/query dimension (`64`).
    pub qk_rope_head_dim: usize,
    /// Attention softmax scale (`(head_dim + qk_rope_head_dim)^(-0.5)`).
    pub scale: f32,
    /// Precomputed rotary inverse frequencies (`[qk_rope_head_dim / 2]`).
    pub rope_inv_freqs: Vec<f32>,
    /// Coordinate pairing style for `RoPE`.
    pub rope_style: RopeStyle,
    /// Low-rank output projection (`o_a_proj -> o_a_layernorm -> o_b_proj`).
    pub o_proj: DeepSeekV4OutputProj,
}

/// `DeepSeek-V4` attention execution variant (`MlaLowRankOut` vs compressed `MQA-512` `wkv`).
#[derive(Debug, Clone)]
pub enum DeepSeekV4AttnLayer {
    /// Standard `MLA` with `o_lora_rank` low-rank output projection replacing `dense`.
    MlaLowRankOut {
        /// Low-rank output projection (`o_a_proj -> o_a_layernorm -> o_b_proj`).
        o_proj: Box<DeepSeekV4OutputProj>,
    },
    /// Compressed `MQA-512` `wkv` attention with `q_a_proj -> q_a_layernorm -> q_b_proj`, shared
    /// `wkv` KV-latent + `k_pe` cache, and low-rank output projection (`o_lora_rank`).
    MqaWkv(Box<DeepSeekV4MqaWkvWeights>),
}

/// Per-layer custom `RoPE` frequency table (e.g. scaled zero-tail partial `RoPE` with `YaRN`).
#[derive(Debug, Clone, PartialEq)]
pub struct CustomLayerRope {
    /// Inverse frequency table of length `head_dim / 2` (trailing pairs zeroed for zero-tail `RoPE`).
    pub inv_freqs: Vec<f32>,
    /// Magnitude factor multiplying `cos` / `sin` (`attention_scaling`).
    pub attention_scaling: f32,
}

/// Bundled per-layer late-2026 runtime extensions attached to [`super::Model`].
#[derive(Debug, Clone, Default)]
pub struct ArchRuntimeExt {
    /// Per-layer learnable residual multipliers (`Ergo`).
    pub residual_scales: Vec<LayerResidualScales>,
    /// Per-layer `MoE` expert / shared-expert output `RMSNorm`s (`Ergo`).
    pub moe_output_norms: Vec<MoeExpertOutputNorms>,
    /// Per-layer `LFM3` causal short-conv (`conv_L_cache = 7`) weights.
    pub short_conv_layers: Vec<Option<Lfm3ShortConvWeights>>,
    /// Per-layer `DeepSeek-V4` `o_lora_rank` / `MQA-512` `wkv` attention weights.
    pub dsv4_attn_layers: Vec<Option<DeepSeekV4AttnLayer>>,
    /// Per-layer custom `RoPE` tables (scaled zero-tail partial `RoPE`).
    pub custom_gqa_ropes: Vec<Option<CustomLayerRope>>,
    /// Per-layer `Qwen4` n-gram `PLE` residual injection weights (`ple_layer_ids`).
    pub qwen4_ple_layers: Vec<Option<super::qwen4_ext::Qwen4PleLayer>>,
    /// Per-layer `Qwen4` sparse Lightning Indexer weights (`indexer_*`).
    pub qwen4_indexer_layers: Vec<Option<super::qwen4_ext::Qwen4IndexerLayer>>,
}

impl ArchRuntimeExt {
    /// Allocate empty per-layer extension tables sized for `num_layers`.
    #[must_use]
    pub fn empty(num_layers: usize) -> Self {
        Self {
            residual_scales: vec![LayerResidualScales::default(); num_layers],
            moe_output_norms: vec![MoeExpertOutputNorms::default(); num_layers],
            short_conv_layers: vec![None; num_layers],
            dsv4_attn_layers: vec![None; num_layers],
            custom_gqa_ropes: vec![None; num_layers],
            qwen4_ple_layers: vec![None; num_layers],
            qwen4_indexer_layers: vec![None; num_layers],
        }
    }

    /// Returns `true` when at least one layer holds an active runtime extension.
    #[must_use]
    pub fn has_any_active(&self) -> bool {
        self.residual_scales
            .iter()
            .any(|s| s.post_attn.is_some() || s.post_ffn.is_some())
            || self
                .moe_output_norms
                .iter()
                .any(|n| n.expert_output_norm.is_some() || n.shared_expert_output_norm.is_some())
            || self.short_conv_layers.iter().any(Option::is_some)
            || self.dsv4_attn_layers.iter().any(Option::is_some)
            || self.custom_gqa_ropes.iter().any(Option::is_some)
            || self.qwen4_ple_layers.iter().any(Option::is_some)
            || self.qwen4_indexer_layers.iter().any(Option::is_some)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_testkit::TinyModelSpec;
    use gpu_compute::ComputeDevice;

    use crate::{ModelConfig, loader::make_dummy_model};

    const EXPECTED_TINY_EXPERT_BYTES: usize = 13_824;

    #[test]
    fn expert_bundle_bytes_returns_zero_for_dense_and_exact_size_for_moe() -> flm_common::Result<()>
    {
        let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let moe_cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        let mut dense_spec = moe_cfg.to_spec();
        dense_spec.dims.num_hidden_layers = 1;
        dense_spec.layers.truncate(1);
        dense_spec.mlp_cfgs.truncate(1);
        dense_spec.residency = flm_common::ResidencyPolicy::Resident;
        let dense_model = make_dummy_model(Arc::clone(&dev), &ModelConfig::from_spec(&dense_spec));
        assert!(dense_model.spec().is_dense());
        assert_eq!(dense_model.expert_bundle_bytes(), 0);

        let moe_model = make_dummy_model(dev, &moe_cfg);
        assert_eq!(moe_model.expert_bundle_bytes(), EXPECTED_TINY_EXPERT_BYTES);
        assert_eq!(
            moe_model.expert_bundle_bytes(),
            moe_model.spec().expert_bundle_bytes()
        );
        Ok(())
    }
}
