//! Whisper-style audio encoder tower implementation (`docs/design/multimodal_tokenizer.md` §5.6).
//!
//! Converts log-Mel spectrogram frames into language model token embeddings using:
//! 1. Two 1D convolution layers with stride downsampling ($2\times$)
//! 2. Positional embeddings
//! 3. Transformer encoder blocks (Pre-norm, multi-head self-attention, residual, MLP)
//! 4. Final normalization and linear projection to language model hidden size.

use flm_common::{Error, Result};
use flm_ops::kernels::{
    elementwise::{gelu_erf_cpu, gelu_tanh_cpu, silu_cpu},
    norm::layernorm_cpu,
};

use super::config::VisionActFn;
use crate::modules::Linear;

/// Standard kernel size for audio downsampling convolutions.
pub const CONV_KERNEL_SIZE: usize = 3;
/// Standard padding for audio downsampling convolutions.
pub const CONV_PADDING: usize = 1;
/// Stride of the first audio convolution layer.
pub const CONV1_STRIDE: usize = 1;
/// Stride of the second audio convolution layer ($2\times$ downsampling).
pub const CONV2_STRIDE: usize = 2;
const DEFAULT_POOL_FACTOR: usize = 1;
const DEFAULT_TEMPORAL_DOWNSAMPLE: usize = 2;
const LAYERNORM_EPS: f32 = 1e-5;

/// `Gemma-4-Unified` native audio token embedding dimension (`640`).
pub const GEMMA4_UNIFIED_AUDIO_EMBED_DIM: usize = 640;
/// `Gemma-4-Unified` audio PCM samples represented per emitted audio token (`640`).
pub const GEMMA4_UNIFIED_AUDIO_SAMPLES_PER_TOKEN: usize = 640;
/// `LFM3-Omni` audio encoder log-Mel filterbank bin count (`128`).
pub const LFM3_OMNI_AUDIO_MEL_BINS: usize = 128;
/// `LFM3-Omni` audio encoder hidden dimension (`768`).
pub const LFM3_OMNI_AUDIO_HIDDEN_SIZE: usize = 768;
/// `GigaChat-3.5-Omni` audio encoder hidden dimension (`1024`).
pub const GIGACHAT35_OMNI_AUDIO_HIDDEN_SIZE: usize = 1024;

const ERR_INPUT_MEL_LEN: &str = "input mel frames slice length mismatch";
const ERR_OUT_TOKENS_LEN: &str = "output tokens slice length mismatch";
const ERR_CONV_INPUT_LEN: &str = "convolution input length mismatch";
const ERR_CONV_OUTPUT_LEN: &str = "convolution output length mismatch";
const ERR_BLOCK_TOKENS_LEN: &str = "audio block token length mismatch";
const ERR_ZERO_FRAMES: &str = "num_frames must be greater than zero";
const ERR_POS_EMBED_TOO_SHORT: &str = "positional embeddings buffer shorter than token count";

/// Architectural configuration for Whisper-style audio encoder towers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioTowerConfig {
    /// Number of input Mel frequency bins (e.g. 80 or 128).
    pub n_mels: usize,
    /// Hidden dimension of the audio encoder tower (e.g. 128 or 768).
    pub hidden_size: usize,
    /// Intermediate dimension of the feed-forward network (e.g. 256 or 3072).
    pub intermediate_size: usize,
    /// Number of transformer blocks in the audio encoder.
    pub num_hidden_layers: usize,
    /// Number of attention heads in each transformer block.
    pub num_attention_heads: usize,
    /// Dimension per attention head (`hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// Temporal downsampling ratio achieved by the convolution frontend (typically 2).
    pub temporal_downsample: usize,
    /// Additional temporal pooling factor (typically 1).
    pub pool_factor: usize,
    /// Output projection dimension matching the language model hidden size.
    pub out_hidden_size: usize,
    /// Maximum sequence length for positional embeddings.
    pub max_source_positions: usize,
    /// Activation function used in feed-forward layers.
    pub act_fn: VisionActFn,
}

const fn const_max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

impl AudioTowerConfig {
    /// Computes the number of audio tokens emitted for `mel_frames` input frames.
    ///
    /// Matches `flm-tokenizer::plan::MediaGrid` formula: `mel_frames / (2 * pool)`.
    #[must_use]
    pub const fn compute_token_count(&self, mel_frames: usize) -> usize {
        let divisor = const_max(
            self.temporal_downsample
                .saturating_mul(const_max(self.pool_factor, 1)),
            1,
        );
        const_max(
            mel_frames
                .saturating_add(divisor.saturating_sub(1))
                .div_euclid(divisor),
            1,
        )
    }

    /// Compact test fixture configuration.
    #[must_use]
    pub const fn test_fixture() -> Self {
        Self {
            n_mels: 80,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 16,
            temporal_downsample: DEFAULT_TEMPORAL_DOWNSAMPLE,
            pool_factor: DEFAULT_POOL_FACTOR,
            out_hidden_size: 32,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Configuration for Whisper base audio encoder.
    #[must_use]
    pub const fn whisper_base() -> Self {
        Self {
            n_mels: 80,
            hidden_size: 512,
            intermediate_size: 2048,
            num_hidden_layers: 6,
            num_attention_heads: 8,
            head_dim: 64,
            temporal_downsample: DEFAULT_TEMPORAL_DOWNSAMPLE,
            pool_factor: DEFAULT_POOL_FACTOR,
            out_hidden_size: 512,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Configuration for Qwen2.5-Omni / Qwen2-Audio encoder tower.
    #[must_use]
    pub const fn qwen2_5_omni() -> Self {
        Self {
            n_mels: 128,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            head_dim: 64,
            temporal_downsample: DEFAULT_TEMPORAL_DOWNSAMPLE,
            pool_factor: DEFAULT_POOL_FACTOR,
            out_hidden_size: 1536,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }
}

/// 1D Convolution layer with stride, padding, and optional activation.
#[derive(Debug, Clone)]
pub struct AudioConv1d {
    /// Number of input channels.
    pub in_channels: usize,
    /// Number of output channels.
    pub out_channels: usize,
    /// Kernel filter length along the time dimension.
    pub kernel_size: usize,
    /// Temporal stride.
    pub stride: usize,
    /// Symmetric temporal padding.
    pub padding: usize,
    /// Weight tensor of shape `[out_channels, in_channels, kernel_size]`.
    pub weight: Vec<f32>,
    /// Optional bias tensor of shape `[out_channels]`.
    pub bias: Option<Vec<f32>>,
}

impl AudioConv1d {
    /// Constructs a new `AudioConv1d` layer.
    #[must_use]
    pub const fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            weight,
            bias,
        }
    }

    /// Computes output length for a given input sequence length.
    #[must_use]
    pub const fn output_len(&self, in_len: usize) -> usize {
        let padded = in_len.saturating_add(self.padding.saturating_mul(2));
        if padded < self.kernel_size {
            0
        } else {
            (padded - self.kernel_size).div_euclid(const_max(self.stride, 1)) + 1
        }
    }

    /// Executes 1D convolution on CPU over row-major `[in_len, in_channels]` features.
    ///
    /// Writes output to row-major `[out_len, out_channels]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if input or output buffer lengths do not match.
    pub fn forward_cpu(
        &self,
        input: &[f32],
        in_len: usize,
        output: &mut [f32],
        act_fn: Option<VisionActFn>,
    ) -> Result<()> {
        let expected_in_len = in_len.saturating_mul(self.in_channels);
        if input.len() != expected_in_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_CONV_INPUT_LEN}: got {}, expected {expected_in_len}",
                input.len()
            )));
        }

        let out_len = self.output_len(in_len);
        let expected_out_len = out_len.saturating_mul(self.out_channels);
        if output.len() != expected_out_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_CONV_OUTPUT_LEN}: got {}, expected {expected_out_len}",
                output.len()
            )));
        }

        let k_len = self.kernel_size;
        let stride = self.stride;
        let pad = self.padding;
        let in_c = self.in_channels;
        let out_c = self.out_channels;

        for o in 0..out_len {
            let out_base = o.saturating_mul(out_c);
            let in_center = o.saturating_mul(stride);

            for oc in 0..out_c {
                let mut acc = match self.bias {
                    Some(ref b) => b.get(oc).copied().unwrap_or(0.0),
                    None => 0.0f32,
                };

                let oc_base = oc.saturating_mul(in_c).saturating_mul(k_len);

                for k in 0..k_len {
                    if let Some(in_t) = in_center.saturating_add(k).checked_sub(pad)
                        && in_t < in_len
                    {
                        let in_base = in_t.saturating_mul(in_c);
                        let w_k_base = oc_base.saturating_add(k);

                        for ic in 0..in_c {
                            let in_val = input
                                .get(in_base.saturating_add(ic))
                                .copied()
                                .unwrap_or(0.0);
                            let w_val = self
                                .weight
                                .get(w_k_base.saturating_add(ic.saturating_mul(k_len)))
                                .copied()
                                .unwrap_or(0.0);
                            acc += in_val * w_val;
                        }
                    }
                }

                if let Some(act) = act_fn {
                    acc = match act {
                        VisionActFn::GeluErf => gelu_erf_cpu(acc),
                        VisionActFn::GeluTanh => gelu_tanh_cpu(acc),
                        VisionActFn::Silu | VisionActFn::Swiglu => silu_cpu(acc),
                    };
                }

                if let Some(slot) = output.get_mut(out_base.saturating_add(oc)) {
                    *slot = acc;
                }
            }
        }

        Ok(())
    }
}

/// A single transformer encoder block within the audio encoder tower.
#[derive(Debug, Clone)]
pub struct AudioBlock {
    /// Pre-attention `LayerNorm` scale weights.
    pub norm1_weight: Vec<f32>,
    /// Pre-attention `LayerNorm` bias.
    pub norm1_bias: Vec<f32>,
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Output attention projection.
    pub o_proj: Linear,
    /// Pre-MLP `LayerNorm` scale weights.
    pub norm2_weight: Vec<f32>,
    /// Pre-MLP `LayerNorm` bias.
    pub norm2_bias: Vec<f32>,
    /// First dense feed-forward layer.
    pub mlp_fc1: Linear,
    /// Second dense feed-forward layer.
    pub mlp_fc2: Linear,
    /// Architectural configuration.
    pub config: AudioTowerConfig,
}

impl AudioBlock {
    /// Creates a new `AudioBlock`.
    #[must_use]
    pub fn new(
        config: AudioTowerConfig,
        (norm1_weight, norm1_bias): (Vec<f32>, Vec<f32>),
        (q_proj, k_proj, v_proj, o_proj): (Linear, Linear, Linear, Linear),
        (norm2_weight, norm2_bias): (Vec<f32>, Vec<f32>),
        (mlp_fc1, mlp_fc2): (Linear, Linear),
    ) -> Self {
        Self {
            norm1_weight,
            norm1_bias,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            norm2_weight,
            norm2_bias,
            mlp_fc1,
            mlp_fc2,
            config,
        }
    }

    /// Forward pass of a single audio transformer block on CPU.
    ///
    /// Updates `tokens` in-place of shape `[num_tokens, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions mismatch.
    pub fn forward_cpu(&self, tokens: &mut [f32], num_tokens: usize) -> Result<()> {
        let hidden_size = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim;
        let intermediate_size = self.config.intermediate_size;

        let expected_len = num_tokens.saturating_mul(hidden_size);
        if tokens.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_BLOCK_TOKENS_LEN}: got {}, expected {expected_len}",
                tokens.len()
            )));
        }

        // 1. Pre-norm1
        let mut norm1_out = vec![0.0f32; expected_len];
        for t in 0..num_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            if let (Some(src), Some(dst)) = (tokens.get(start..end), norm1_out.get_mut(start..end))
            {
                layernorm_cpu(
                    src,
                    &self.norm1_weight,
                    &self.norm1_bias,
                    LAYERNORM_EPS,
                    dst,
                );
            }
        }

        // 2. Q, K, V projections
        let mut q = vec![0.0f32; expected_len];
        let mut k = vec![0.0f32; expected_len];
        let mut v = vec![0.0f32; expected_len];

        for t in 0..num_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            if let (Some(src), Some(q_out), Some(k_out), Some(v_out)) = (
                norm1_out.get(start..end),
                q.get_mut(start..end),
                k.get_mut(start..end),
                v.get_mut(start..end),
            ) {
                self.q_proj.forward(src, q_out);
                self.k_proj.forward(src, k_out);
                self.v_proj.forward(src, v_out);
            }
        }

        // 3. Multi-Head Self-Attention
        let mut attn_out = vec![0.0f32; expected_len];
        let head_dim_f32 = f32::from(match u16::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        });
        let scale = 1.0f32 / head_dim_f32.sqrt();

        for h in 0..num_heads {
            let h_offset = h.saturating_mul(head_dim);

            for i in 0..num_tokens {
                let qi_start = i.saturating_mul(hidden_size).saturating_add(h_offset);

                let mut scores = vec![0.0f32; num_tokens];
                for j in 0..num_tokens {
                    let kj_start = j.saturating_mul(hidden_size).saturating_add(h_offset);
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let q_val = q.get(qi_start.saturating_add(d)).copied().unwrap_or(0.0);
                        let k_val = k.get(kj_start.saturating_add(d)).copied().unwrap_or(0.0);
                        dot += q_val * k_val;
                    }
                    if let Some(s) = scores.get_mut(j) {
                        *s = dot * scale;
                    }
                }

                // Softmax
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    sum_exp += *s;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for s in &mut scores {
                    *s *= inv_sum;
                }

                // Weighted sum of V
                let out_start = i.saturating_mul(hidden_size).saturating_add(h_offset);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..num_tokens {
                        let weight = scores.get(j).copied().unwrap_or(0.0);
                        let vj_val = v
                            .get(
                                j.saturating_mul(hidden_size)
                                    .saturating_add(h_offset)
                                    .saturating_add(d),
                            )
                            .copied()
                            .unwrap_or(0.0);
                        acc += weight * vj_val;
                    }
                    if let Some(target) = attn_out.get_mut(out_start.saturating_add(d)) {
                        *target = acc;
                    }
                }
            }
        }

        // 4. Output projection + Residual addition
        for t in 0..num_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            let mut proj_buf = vec![0.0f32; hidden_size];
            if let (Some(a), Some(tok)) = (attn_out.get(start..end), tokens.get_mut(start..end)) {
                self.o_proj.forward(a, &mut proj_buf);
                for (x_val, p_val) in tok.iter_mut().zip(proj_buf.iter()) {
                    *x_val += *p_val;
                }
            }
        }

        // 5. Pre-norm2
        let mut norm2_out = vec![0.0f32; expected_len];
        for t in 0..num_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            if let (Some(src), Some(dst)) = (tokens.get(start..end), norm2_out.get_mut(start..end))
            {
                layernorm_cpu(
                    src,
                    &self.norm2_weight,
                    &self.norm2_bias,
                    LAYERNORM_EPS,
                    dst,
                );
            }
        }

        // 6. MLP + Residual addition
        for t in 0..num_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            let mut h1 = vec![0.0f32; intermediate_size];
            let mut mlp_out = vec![0.0f32; hidden_size];

            if let (Some(x), Some(tok)) = (norm2_out.get(start..end), tokens.get_mut(start..end)) {
                self.mlp_fc1.forward(x, &mut h1);
                for v in &mut h1 {
                    *v = match self.config.act_fn {
                        VisionActFn::GeluErf => gelu_erf_cpu(*v),
                        VisionActFn::GeluTanh => gelu_tanh_cpu(*v),
                        VisionActFn::Silu | VisionActFn::Swiglu => silu_cpu(*v),
                    };
                }
                self.mlp_fc2.forward(&h1, &mut mlp_out);

                for (x_val, m_val) in tok.iter_mut().zip(mlp_out.iter()) {
                    *x_val += *m_val;
                }
            }
        }

        Ok(())
    }
}

/// Full Whisper-style audio encoder tower.
///
/// Dispatches 1D convolutions for downsampling, sinusoidal/learned positional embeddings,
/// transformer blocks, and linear projection into the language model embedding dimension.
#[derive(Debug, Clone)]
pub struct AudioTower {
    /// Architecture configuration.
    pub config: AudioTowerConfig,
    /// First 1D convolution layer (`in_mels` -> `hidden_size`, stride=1, padding=1).
    pub conv1: AudioConv1d,
    /// Second 1D convolution layer (`hidden_size` -> `hidden_size`, stride=2, padding=1).
    pub conv2: AudioConv1d,
    /// Positional embedding weights of shape `[max_source_positions, hidden_size]`.
    pub pos_embed: Vec<f32>,
    /// Transformer blocks.
    pub blocks: Vec<AudioBlock>,
    /// Final `LayerNorm` scale weights.
    pub final_norm_weight: Vec<f32>,
    /// Final `LayerNorm` bias.
    pub final_norm_bias: Vec<f32>,
    /// Output projection mapping `hidden_size` to `out_hidden_size`.
    pub proj: Linear,
}

impl AudioTower {
    /// Creates a new `AudioTower`.
    #[must_use]
    pub fn new(
        config: AudioTowerConfig,
        conv1: AudioConv1d,
        conv2: AudioConv1d,
        pos_embed: Vec<f32>,
        blocks: Vec<AudioBlock>,
        (final_norm_weight, final_norm_bias): (Vec<f32>, Vec<f32>),
        proj: Linear,
    ) -> Self {
        Self {
            config,
            conv1,
            conv2,
            pos_embed,
            blocks,
            final_norm_weight,
            final_norm_bias,
            proj,
        }
    }

    /// Computes the number of output audio tokens for `num_frames` input Mel frames.
    #[must_use]
    pub const fn num_audio_tokens(&self, num_frames: usize) -> usize {
        self.config.compute_token_count(num_frames)
    }

    /// Executes CPU forward pass for the full audio encoder tower.
    ///
    /// # Arguments
    /// * `mel_frames`: Log-Mel spectrogram frames of shape `[num_frames, n_mels]`.
    /// * `num_frames`: Number of input Mel frames.
    /// * `out_tokens`: Destination buffer of shape `[num_audio_tokens, out_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if input or output slice lengths mismatch.
    pub fn forward_cpu(
        &self,
        mel_frames: &[f32],
        num_frames: usize,
        out_tokens: &mut [f32],
    ) -> Result<()> {
        if num_frames == 0 {
            return Err(Error::InvalidShape(ERR_ZERO_FRAMES.to_owned()));
        }

        let expected_mel_len = num_frames.saturating_mul(self.config.n_mels);
        if mel_frames.len() != expected_mel_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_INPUT_MEL_LEN}: got {}, expected {expected_mel_len}",
                mel_frames.len()
            )));
        }

        let num_tokens = self.num_audio_tokens(num_frames);
        let expected_out_len = num_tokens.saturating_mul(self.config.out_hidden_size);
        if out_tokens.len() != expected_out_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_OUT_TOKENS_LEN}: got {}, expected {expected_out_len}",
                out_tokens.len()
            )));
        }

        let hidden_size = self.config.hidden_size;

        // 1. Conv1: [num_frames, n_mels] -> [num_frames, hidden_size] + GELU
        let conv1_len = self.conv1.output_len(num_frames);
        let mut conv1_out = vec![0.0f32; conv1_len.saturating_mul(hidden_size)];
        self.conv1.forward_cpu(
            mel_frames,
            num_frames,
            &mut conv1_out,
            Some(self.config.act_fn),
        )?;

        // 2. Conv2: [num_frames, hidden_size] -> [downsampled_len, hidden_size] + GELU
        let conv2_len = self.conv2.output_len(conv1_len);
        let mut conv2_out = vec![0.0f32; conv2_len.saturating_mul(hidden_size)];
        self.conv2.forward_cpu(
            &conv1_out,
            conv1_len,
            &mut conv2_out,
            Some(self.config.act_fn),
        )?;

        // Clamp downsampled length to expected num_tokens
        let effective_tokens = conv2_len.min(num_tokens);
        let mut token_features = vec![0.0f32; effective_tokens.saturating_mul(hidden_size)];
        let copy_len = token_features.len().min(conv2_out.len());
        if let (Some(dst), Some(src)) = (
            token_features.get_mut(..copy_len),
            conv2_out.get(..copy_len),
        ) {
            dst.copy_from_slice(src);
        }

        // 3. Add Positional Embeddings
        if self.pos_embed.len() < effective_tokens.saturating_mul(hidden_size) {
            return Err(Error::InvalidShape(ERR_POS_EMBED_TOO_SHORT.to_owned()));
        }
        for (tok_val, &pos_val) in token_features.iter_mut().zip(self.pos_embed.iter()) {
            *tok_val += pos_val;
        }

        // 4. Transformer Blocks
        for block in &self.blocks {
            block.forward_cpu(&mut token_features, effective_tokens)?;
        }

        // 5. Final LayerNorm
        let mut norm_out = vec![0.0f32; token_features.len()];
        for t in 0..effective_tokens {
            let start = t.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            if let (Some(src), Some(dst)) =
                (token_features.get(start..end), norm_out.get_mut(start..end))
            {
                layernorm_cpu(
                    src,
                    &self.final_norm_weight,
                    &self.final_norm_bias,
                    LAYERNORM_EPS,
                    dst,
                );
            }
        }

        // 6. Output Projection to language model hidden dimension
        let out_hidden = self.config.out_hidden_size;
        for t in 0..effective_tokens {
            let in_start = t.saturating_mul(hidden_size);
            let in_end = in_start.saturating_add(hidden_size);
            let out_start = t.saturating_mul(out_hidden);
            let out_end = out_start.saturating_add(out_hidden);

            if let (Some(src), Some(dst)) = (
                norm_out.get(in_start..in_end),
                out_tokens.get_mut(out_start..out_end),
            ) {
                self.proj.forward(src, dst);
            }
        }

        Ok(())
    }
}

/// Supported audio encoder families (`docs/design/llama_cpp_parity_ecosystem.md` §5.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioEncoderKind {
    /// Whisper / Qwen2-Audio encoder (80 mel bins, `Conv1D` downsample x2 + learned pos + Transformer).
    Whisper,
    /// Ultravox audio encoder (Whisper encoder + temporal stacking factor 8 + `SwiGLU` / Linear).
    Ultravox,
    /// Voxtral conformer/transformer audio encoder (128 mel bins, `Conv1D` downsample x4 + Transformer + 2-layer MLP).
    Voxtral,
}

impl AudioEncoderKind {
    /// Expected number of mel frequency filter bins for this audio encoder family.
    #[must_use]
    pub const fn expected_mel_bins(self) -> usize {
        match self {
            Self::Whisper | Self::Ultravox => 80,
            Self::Voxtral => 128,
        }
    }
}

/// Projector kind mapping audio features to LLM embedding dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioProjectorKind {
    /// Direct linear projection (`hidden_size` -> `out_hidden_size`).
    Linear,
    /// Temporal stacking with SwiGLU projection (Ultravox).
    StackSwiGlu {
        /// Temporal stacking factor for feature concatenation.
        stack_factor: usize,
    },
    /// Two-layer GELU MLP projector (Voxtral / Conformer).
    Mlp2xGelu,
}

/// Full specification for audio tower assembly (`L145.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioTowerSpec {
    /// Encoder architecture family.
    pub encoder_kind: AudioEncoderKind,
    /// Projector architecture family.
    pub projector_kind: AudioProjectorKind,
    /// Number of input Mel frequency bins.
    pub n_mels: usize,
    /// Hidden dimension of the audio encoder tower.
    pub hidden_size: usize,
    /// Intermediate dimension of the feed-forward network.
    pub intermediate_size: usize,
    /// Number of transformer blocks in the audio encoder.
    pub num_hidden_layers: usize,
    /// Number of attention heads in each transformer block.
    pub num_attention_heads: usize,
    /// Dimension per attention head.
    pub head_dim: usize,
    /// Temporal downsampling ratio achieved by convolution frontend.
    pub temporal_downsample: usize,
    /// Additional temporal pooling factor.
    pub pool_factor: usize,
    /// Output projection dimension matching the language model hidden size.
    pub out_hidden_size: usize,
    /// Maximum sequence length for positional embeddings.
    pub max_source_positions: usize,
    /// Activation function used in feed-forward layers.
    pub act_fn: VisionActFn,
}

impl AudioTowerSpec {
    /// Validates the mel filter count against the encoder family requirements.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `self.n_mels` does not match the expected count.
    pub fn validate_mel_filter_count(&self) -> Result<()> {
        let expected = self.encoder_kind.expected_mel_bins();
        if self.n_mels != expected {
            return Err(Error::InvalidShape(format!(
                "wrong mel filter count: got {}, expected {expected} for {:?}",
                self.n_mels, self.encoder_kind
            )));
        }
        Ok(())
    }

    /// Computes the number of output audio tokens for `mel_frames` input frames.
    #[must_use]
    pub const fn compute_token_count(&self, mel_frames: usize) -> usize {
        let base_downsample = const_max(
            self.temporal_downsample
                .saturating_mul(const_max(self.pool_factor, 1)),
            1,
        );
        let base_tokens = const_max(
            mel_frames
                .saturating_add(base_downsample.saturating_sub(1))
                .div_euclid(base_downsample),
            1,
        );
        match self.projector_kind {
            AudioProjectorKind::Linear | AudioProjectorKind::Mlp2xGelu => base_tokens,
            AudioProjectorKind::StackSwiGlu { stack_factor } => {
                let sf = const_max(stack_factor, 1);
                const_max(
                    base_tokens
                        .saturating_add(sf.saturating_sub(1))
                        .div_euclid(sf),
                    1,
                )
            }
        }
    }

    /// Compact test fixture for Whisper/Qwen2-Audio architecture.
    #[must_use]
    pub const fn qwen2_audio_fixture() -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Whisper,
            projector_kind: AudioProjectorKind::Linear,
            n_mels: 80,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 16,
            temporal_downsample: 2,
            pool_factor: 1,
            out_hidden_size: 32,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Compact test fixture for Ultravox architecture.
    #[must_use]
    pub const fn ultravox_fixture() -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Ultravox,
            projector_kind: AudioProjectorKind::StackSwiGlu { stack_factor: 2 },
            n_mels: 80,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 16,
            temporal_downsample: 2,
            pool_factor: 1,
            out_hidden_size: 32,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Compact test fixture for Voxtral architecture.
    #[must_use]
    pub const fn voxtral_fixture() -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Voxtral,
            projector_kind: AudioProjectorKind::Mlp2xGelu,
            n_mels: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            head_dim: 16,
            temporal_downsample: 2,
            pool_factor: 1,
            out_hidden_size: 32,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Specification preset for `Gemma-4-Unified` audio input encoder (`640` embed dim, `640` samples/token).
    #[must_use]
    pub const fn gemma4_unified_audio(out_hidden_size: usize) -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Voxtral,
            projector_kind: AudioProjectorKind::Mlp2xGelu,
            n_mels: LFM3_OMNI_AUDIO_MEL_BINS,
            hidden_size: GEMMA4_UNIFIED_AUDIO_EMBED_DIM,
            intermediate_size: GEMMA4_UNIFIED_AUDIO_EMBED_DIM * 4,
            num_hidden_layers: 12,
            num_attention_heads: 8,
            head_dim: GEMMA4_UNIFIED_AUDIO_EMBED_DIM.div_euclid(8),
            temporal_downsample: 4,
            pool_factor: 1,
            out_hidden_size,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluTanh,
        }
    }

    /// Specification preset for `LFM3-Omni` audio encoder (`128` mel bins, `768` hidden).
    #[must_use]
    pub const fn lfm3_omni_audio(out_hidden_size: usize) -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Voxtral,
            projector_kind: AudioProjectorKind::Mlp2xGelu,
            n_mels: LFM3_OMNI_AUDIO_MEL_BINS,
            hidden_size: LFM3_OMNI_AUDIO_HIDDEN_SIZE,
            intermediate_size: LFM3_OMNI_AUDIO_HIDDEN_SIZE * 4,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            head_dim: LFM3_OMNI_AUDIO_HIDDEN_SIZE.div_euclid(12),
            temporal_downsample: 2,
            pool_factor: 1,
            out_hidden_size,
            max_source_positions: 1500,
            act_fn: VisionActFn::Silu,
        }
    }

    /// Specification preset for `GigaChat-3.5-Omni` audio encoder (`1024` hidden).
    #[must_use]
    pub const fn gigachat35_omni_audio(out_hidden_size: usize) -> Self {
        Self {
            encoder_kind: AudioEncoderKind::Voxtral,
            projector_kind: AudioProjectorKind::Mlp2xGelu,
            n_mels: LFM3_OMNI_AUDIO_MEL_BINS,
            hidden_size: GIGACHAT35_OMNI_AUDIO_HIDDEN_SIZE,
            intermediate_size: GIGACHAT35_OMNI_AUDIO_HIDDEN_SIZE * 4,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            head_dim: GIGACHAT35_OMNI_AUDIO_HIDDEN_SIZE.div_euclid(16),
            temporal_downsample: 2,
            pool_factor: 1,
            out_hidden_size,
            max_source_positions: 1500,
            act_fn: VisionActFn::GeluErf,
        }
    }

    /// Build an [`AudioTowerSpec`] from an audio [`super::ProjectorKind`] and language model `out_hidden_size`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `kind` is not an audio projector or `out_hidden_size == 0`.
    pub fn from_projector_kind(kind: super::ProjectorKind, out_hidden_size: usize) -> Result<Self> {
        if out_hidden_size == 0 {
            return Err(Error::Config(
                "AudioTowerSpec out_hidden_size must be greater than zero".to_owned(),
            ));
        }
        match kind {
            super::ProjectorKind::WhisperAudio | super::ProjectorKind::Qwen2Audio => Ok(Self {
                out_hidden_size,
                ..Self::qwen2_audio_fixture()
            }),
            super::ProjectorKind::UltravoxAudio => Ok(Self {
                out_hidden_size,
                ..Self::ultravox_fixture()
            }),
            super::ProjectorKind::VoxtralAudio => Ok(Self {
                out_hidden_size,
                ..Self::voxtral_fixture()
            }),
            super::ProjectorKind::Gemma4UnifiedAudio => {
                Ok(Self::gemma4_unified_audio(out_hidden_size))
            }
            super::ProjectorKind::Lfm3OmniAudio => Ok(Self::lfm3_omni_audio(out_hidden_size)),
            super::ProjectorKind::GigaChat35OmniAudio => {
                Ok(Self::gigachat35_omni_audio(out_hidden_size))
            }
            other => Err(Error::Config(format!(
                "ProjectorKind '{}' is a vision tower, not an audio encoder",
                other.canonical_name()
            ))),
        }
    }
}

/// Generic audio encoder and projector tower supporting Whisper, Ultravox, and Voxtral (`L145.C.2`).
#[derive(Debug, Clone)]
pub struct GenericAudioTower {
    /// Architecture specification.
    pub spec: AudioTowerSpec,
    /// Underlying audio encoder tower.
    pub base_tower: AudioTower,
    /// Optional second MLP layer for `Mlp2xGelu` or `StackSwiGlu` projector.
    pub secondary_proj: Option<Linear>,
}

impl GenericAudioTower {
    /// Construct a new `GenericAudioTower`.
    #[must_use]
    pub const fn new(
        spec: AudioTowerSpec,
        base_tower: AudioTower,
        secondary_proj: Option<Linear>,
    ) -> Self {
        Self {
            spec,
            base_tower,
            secondary_proj,
        }
    }

    /// Computes output audio tokens count.
    #[must_use]
    pub const fn num_audio_tokens(&self, num_frames: usize) -> usize {
        self.spec.compute_token_count(num_frames)
    }

    /// Execute forward pass on input Log-Mel spectrogram frames.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if mel dimensions or filter counts mismatch.
    pub fn forward_cpu(
        &self,
        mel_frames: &[f32],
        num_frames: usize,
        out_tokens: &mut [f32],
    ) -> Result<()> {
        self.spec.validate_mel_filter_count()?;
        let expected_tokens = self.num_audio_tokens(num_frames);
        let expected_out_len = expected_tokens.saturating_mul(self.spec.out_hidden_size);
        if out_tokens.len() != expected_out_len {
            return Err(Error::InvalidShape(format!(
                "{ERR_OUT_TOKENS_LEN}: got {}, expected {expected_out_len}",
                out_tokens.len()
            )));
        }

        match self.spec.projector_kind {
            AudioProjectorKind::Linear => self
                .base_tower
                .forward_cpu(mel_frames, num_frames, out_tokens),
            AudioProjectorKind::StackSwiGlu { stack_factor } => {
                let base_tokens = self.base_tower.num_audio_tokens(num_frames);
                let mut intermediate =
                    vec![0.0f32; base_tokens.saturating_mul(self.spec.out_hidden_size)];
                self.base_tower
                    .forward_cpu(mel_frames, num_frames, &mut intermediate)?;
                let sf = const_max(stack_factor, 1);
                let out_dim = self.spec.out_hidden_size;
                for t in 0..expected_tokens {
                    let dst_start = t.saturating_mul(out_dim);
                    let dst_end = dst_start.saturating_add(out_dim);
                    let mut accum = vec![0.0f32; out_dim];
                    let mut count = 0usize;
                    for s in 0..sf {
                        let src_idx = t.saturating_mul(sf).saturating_add(s);
                        if src_idx < base_tokens {
                            let src_start = src_idx.saturating_mul(out_dim);
                            let src_end = src_start.saturating_add(out_dim);
                            if let Some(src) = intermediate.get(src_start..src_end) {
                                for (a, &b) in accum.iter_mut().zip(src.iter()) {
                                    *a += b;
                                }
                                count = count.saturating_add(1);
                            }
                        }
                    }
                    if count > 0 {
                        let inv = 1.0f32 / f32::from(u16::try_from(count).unwrap_or(1));
                        for a in &mut accum {
                            *a *= inv;
                        }
                    }
                    if let Some(dst) = out_tokens.get_mut(dst_start..dst_end) {
                        dst.copy_from_slice(&accum);
                    }
                }
                Ok(())
            }
            AudioProjectorKind::Mlp2xGelu => {
                let mut intermediate =
                    vec![0.0f32; expected_tokens.saturating_mul(self.spec.out_hidden_size)];
                self.base_tower
                    .forward_cpu(mel_frames, num_frames, &mut intermediate)?;
                if let Some(ref sec) = self.secondary_proj {
                    let out_dim = self.spec.out_hidden_size;
                    for t in 0..expected_tokens {
                        let start = t.saturating_mul(out_dim);
                        let end = start.saturating_add(out_dim);
                        let mut act = vec![0.0f32; out_dim];
                        if let Some(src) = intermediate.get(start..end) {
                            act.copy_from_slice(src);
                            for v in &mut act {
                                *v = gelu_erf_cpu(*v);
                            }
                            if let Some(dst) = out_tokens.get_mut(start..end) {
                                sec.forward(&act, dst);
                            }
                        }
                    }
                } else if let Some(dst) = out_tokens.get_mut(..intermediate.len()) {
                    dst.copy_from_slice(&intermediate);
                }
                Ok(())
            }
        }
    }
}
