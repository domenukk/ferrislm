//! Authentic `Gemma-4` Clipped USM Conformer Audio Encoder.
//!
//! Implements `Gemma4AudioModel`, `Gemma4AudioFeatureExtractor`, and `Gemma4MultimodalEmbedder`
//! from `transformers/models/gemma4/modeling_gemma4.py` and `feature_extraction_gemma4.py`.
//!
//! Pipeline:
//! 1. `16 kHz` mono PCM decoding via `hound`/`symphonia` + sinc resampling (`flm-tokenizer`/`flm-audio`).
//! 2. Exact `Gemma4AudioFeatureExtractor`: semicausal `160`-sample left pad, `320`-sample periodic
//!    Hann window, `512`-point `rustfft` STFT magnitudes (`|X|`), `128`-bin HTK Mel filterbank
//!    (`0..8000 Hz`, unnormalized), `ln(mel + 1e-3)`.
//! 3. `Gemma4AudioSubSampleConvProjection`: two `3x3` stride-2 `Conv2d` + `LayerNorm(bias=false)` +
//!    `ReLU` stages (`1 -> 128 -> 32`) flattened `(T', 32, 32) -> 1024` + `input_proj_linear`.
//! 4. 12 `Gemma4AudioLayer` Conformer blocks (`feed_forward1(0.5x)` -> clipped local chunked
//!    relative attention with `per_dim_scale`, sinusoidal RPE, `tanh` softcap `50.0`, causal window
//!    `< 12` -> `lconv1d` GLU + causal depthwise `k=5` + `conv_norm` + `SiLU` -> `feed_forward2(0.5x)`
//!    -> `norm_out`).
//! 5. `audio_tower.output_proj` (`1024 -> 1536`, bias) + `embed_audio` (`RMSNorm(no scale)` +
//!    MLX 4-bit affine `embedding_projection` `1536 -> text_hidden_size`).

#![forbid(unsafe_code)]

pub mod loader;

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::vec_dot_f32_cpu;

use super::native_ops::{
    ClippedLinear, NativeMelScale, build_native_mel_filterbank, compute_stft_magnitudes_rustfft,
    decode_audio_to_16khz_mono_checked, layernorm_rows_f32, linear_rows_simd, rmsnorm_rows_f32,
    sigmoid_f32, silu_f32, softmax_inplace_f32, softplus_f32, usize_to_f32_clamped,
    usize_to_f64_clamped,
};
use crate::modules::Linear;

/// Canonical `Gemma-4` audio sample rate (`16,000 Hz`).
pub const GEMMA4_AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
/// Canonical `Gemma-4` audio Mel bin count (`128`).
pub const GEMMA4_AUDIO_NUM_MEL_BINS: usize = 128;
/// Canonical `Gemma-4` STFT frame length (`20 ms` = `320` samples at `16 kHz`).
pub const GEMMA4_AUDIO_FRAME_LEN: usize = 320;
/// Canonical `Gemma-4` STFT hop length (`10 ms` = `160` samples at `16 kHz`).
pub const GEMMA4_AUDIO_HOP_LEN: usize = 160;
/// Canonical `Gemma-4` STFT FFT length (`512`).
pub const GEMMA4_AUDIO_FFT_LEN: usize = 512;
/// Canonical `Gemma-4` Mel log floor (`1e-3`).
pub const GEMMA4_AUDIO_MEL_FLOOR: f32 = 1e-3;
/// Canonical `Gemma-4` audio `RMSNorm` epsilon (`1e-6`).
pub const GEMMA4_AUDIO_DEFAULT_RMS_EPS: f32 = 1e-6;
/// Canonical `Gemma-4` attention logit soft-cap (`50.0`).
pub const GEMMA4_AUDIO_DEFAULT_LOGIT_CAP: f32 = 50.0;
/// Canonical `Gemma-4` Conformer FFN residual weight (`0.5`).
pub const GEMMA4_AUDIO_DEFAULT_RESIDUAL_WEIGHT: f32 = 0.5;
/// Canonical `Gemma-4` audio chunk size (`12`).
pub const GEMMA4_AUDIO_DEFAULT_CHUNK_SIZE: usize = 12;
/// Canonical `Gemma-4` audio left context (`13` -> `max_past = 12`).
pub const GEMMA4_AUDIO_DEFAULT_CONTEXT_LEFT: usize = 13;
/// Canonical `Gemma-4` audio right context (`0`, strictly causal).
pub const GEMMA4_AUDIO_DEFAULT_CONTEXT_RIGHT: usize = 0;
/// Canonical `Gemma-4` audio depthwise conv kernel size (`5`).
pub const GEMMA4_AUDIO_DEFAULT_CONV_KERNEL: usize = 5;

const RPE_MAX_TIMESCALE: f64 = 10_000.0;
const SUBSAMPLE_KERNEL: usize = 3;
const SUBSAMPLE_STRIDE: usize = 2;
const SUBSAMPLE_PAD: usize = 1;
const MIN_AUDIO_SAMPLES_FOR_FRAME: usize = 321;

/// Strongly-typed configuration for [`Gemma4AudioEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4AudioConfig {
    /// Conformer hidden size (`1024`).
    pub hidden_size: usize,
    /// Number of attention heads (`8`).
    pub num_attention_heads: usize,
    /// Number of Conformer encoder layers (`12`).
    pub num_hidden_layers: usize,
    /// Intermediate `output_proj` dimension (`1536`).
    pub output_proj_dims: usize,
    /// Target LLM hidden dimension (`1536` for E2B, `2560` for E4B).
    pub text_hidden_size: usize,
    /// Subsampling Conv2d output channels (`[128, 32]`).
    pub subsampling_conv_channels: [usize; 2],
    /// Local chunked attention chunk size (`12`).
    pub attention_chunk_size: usize,
    /// Local attention left context (`13` -> `max_past_horizon = 12`).
    pub attention_context_left: usize,
    /// Local attention right context (`0`).
    pub attention_context_right: usize,
    /// Attention logit soft-cap (`50.0`).
    pub attention_logit_cap: f32,
    /// Causal depthwise Conv1d kernel size (`5`).
    pub conv_kernel_size: usize,
    /// Conformer FFN residual weight (`0.5`).
    pub residual_weight: f32,
    /// `RMSNorm` / `LayerNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Whether `Gemma4ClippableLinear` clamping is active (`true`).
    pub use_clipped_linears: bool,
    /// Number of input Mel bins (`128`).
    pub num_mel_bins: usize,
}

impl Gemma4AudioConfig {
    /// Validate structural hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension or parameter is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.num_hidden_layers == 0
            || self.output_proj_dims == 0
            || self.text_hidden_size == 0
            || self.subsampling_conv_channels[0] == 0
            || self.subsampling_conv_channels[1] == 0
            || self.attention_chunk_size == 0
            || self.attention_context_left == 0
            || self.conv_kernel_size == 0
            || self.num_mel_bins == 0
        {
            return Err(Error::Config(format!(
                "Invalid Gemma4AudioConfig dimensions: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::Config(format!(
                "Gemma4AudioConfig hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0_f32
            || !self.attention_logit_cap.is_finite()
            || self.attention_logit_cap <= 0.0_f32
        {
            return Err(Error::Config(format!(
                "Invalid Gemma4AudioConfig scalar parameters: eps={}, cap={}",
                self.rms_norm_eps, self.attention_logit_cap
            )));
        }
        Ok(())
    }

    /// Head dimension (`hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size
            .div_euclid(if self.num_attention_heads == 0 {
                1
            } else {
                self.num_attention_heads
            })
    }

    /// Maximum past lookback horizon (`attention_context_left - 1`).
    #[must_use]
    pub const fn max_past_horizon(&self) -> usize {
        self.attention_context_left.saturating_sub(1)
    }
}

/// 2D strided subsampling Conv + `LayerNorm`(no bias) + `ReLU` stage (`Gemma4AudioSubSampleConvProjectionLayer`).
#[derive(Debug, Clone)]
pub struct Gemma4AudioConv2dStage {
    /// Input channels (`1` for layer0, `128` for layer1).
    pub in_channels: usize,
    /// Output channels (`128` for layer0, `32` for layer1).
    pub out_channels: usize,
    /// Canonical weight layout `[out_channels, 3 (kT), 3 (kF), in_channels]`.
    pub weight: Vec<f32>,
    /// Per-channel `LayerNorm` weight `[out_channels]` (no bias).
    pub norm_weight: Vec<f32>,
}

/// Conformer half-step feed-forward module (`Gemma4AudioFeedForward`).
#[derive(Debug, Clone)]
pub struct Gemma4AudioFeedForward {
    /// Pre-FFN `RMSNorm` `[hidden_size]`.
    pub pre_layer_norm: Vec<f32>,
    /// Post-FFN `RMSNorm` `[hidden_size]`.
    pub post_layer_norm: Vec<f32>,
    /// Expansion clipped linear `[hidden_size -> 4 * hidden_size]`.
    pub ffw_layer_1: ClippedLinear,
    /// Contraction clipped linear `[4 * hidden_size -> hidden_size]`.
    pub ffw_layer_2: ClippedLinear,
}

/// Conformer chunked local attention with sinusoidal relative position keys (`Gemma4AudioAttention`).
#[derive(Debug, Clone)]
pub struct Gemma4AudioAttention {
    /// Query clipped linear `[hidden_size -> hidden_size]`.
    pub q_proj: ClippedLinear,
    /// Key clipped linear `[hidden_size -> hidden_size]`.
    pub k_proj: ClippedLinear,
    /// Value clipped linear `[hidden_size -> hidden_size]`.
    pub v_proj: ClippedLinear,
    /// Output clipped linear `[hidden_size -> hidden_size]`.
    pub post: ClippedLinear,
    /// Relative position key projection `[hidden_size -> hidden_size]` (unclipped, no bias).
    pub relative_k_proj: Linear,
    /// Per-dimension query scale parameter `[head_dim]` (passed through `softplus`).
    pub per_dim_scale: Vec<f32>,
}

/// Conformer causal depthwise lightweight convolution module (`Gemma4AudioLightConv1d`).
#[derive(Debug, Clone)]
pub struct Gemma4AudioLightConv1d {
    /// Pre-conv `RMSNorm` `[hidden_size]`.
    pub pre_layer_norm: Vec<f32>,
    /// GLU gating projection `[hidden_size -> 2 * hidden_size]`.
    pub linear_start: ClippedLinear,
    /// Causal depthwise 1D conv kernel `[hidden_size, conv_kernel_size]`.
    pub depthwise_conv1d: Vec<f32>,
    /// Post-conv `RMSNorm` `[hidden_size]`.
    pub conv_norm: Vec<f32>,
    /// Output projection `[hidden_size -> hidden_size]`.
    pub linear_end: ClippedLinear,
}

/// Single `Gemma4AudioLayer` Conformer block.
#[derive(Debug, Clone)]
pub struct Gemma4AudioLayer {
    /// First half-step FFN (`residual_weight = 0.5`).
    pub feed_forward1: Gemma4AudioFeedForward,
    /// Pre-attention `RMSNorm` `[hidden_size]`.
    pub norm_pre_attn: Vec<f32>,
    /// Local relative self-attention.
    pub self_attn: Gemma4AudioAttention,
    /// Post-attention `RMSNorm` `[hidden_size]`.
    pub norm_post_attn: Vec<f32>,
    /// Causal lightweight convolution module.
    pub lconv1d: Gemma4AudioLightConv1d,
    /// Second half-step FFN (`residual_weight = 0.5`).
    pub feed_forward2: Gemma4AudioFeedForward,
    /// Layer output `RMSNorm` `[hidden_size]`.
    pub norm_out: Vec<f32>,
}

/// Encoded Gemma-4 audio soft tokens and frame metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4EncodedAudio {
    /// Row-major continuous audio soft tokens `[num_tokens, text_hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted audio soft tokens (`ceil(ceil(num_mel_frames / 2) / 2)`).
    pub num_tokens: usize,
    /// Number of input 128-bin Mel frames extracted from audio.
    pub num_mel_frames: usize,
    /// Output LLM embedding dimension (`text_hidden_size`).
    pub text_hidden_size: usize,
}

/// Weight bundle for [`Gemma4AudioEncoder::new`].
#[derive(Debug, Clone)]
pub struct Gemma4AudioWeights {
    /// First `Conv2d(1 -> 128, s=2)` subsampling stage.
    pub conv_layer0: Gemma4AudioConv2dStage,
    /// Second `Conv2d(128 -> 32, s=2)` subsampling stage.
    pub conv_layer1: Gemma4AudioConv2dStage,
    /// Subsampling projection `input_proj_linear` `[32 * 32 -> hidden_size]`.
    pub input_proj_linear: Linear,
    /// Stack of `num_hidden_layers` Conformer blocks.
    pub layers: Vec<Gemma4AudioLayer>,
    /// Audio encoder output projection `[hidden_size -> output_proj_dims]` (with bias).
    pub output_proj: Linear,
    /// Multimodal projection `embed_audio.embedding_projection` `[output_proj_dims -> text_hidden_size]`.
    pub embed_audio_proj: Linear,
}

/// Authentic pure-Rust `Gemma-4` Clipped USM Conformer Audio Encoder + `Gemma4MultimodalEmbedder`.
#[derive(Debug, Clone)]
pub struct Gemma4AudioEncoder {
    config: Gemma4AudioConfig,
    conv_layer0: Gemma4AudioConv2dStage,
    conv_layer1: Gemma4AudioConv2dStage,
    input_proj_linear: Linear,
    layers: Vec<Gemma4AudioLayer>,
    output_proj: Linear,
    embed_audio_proj: Linear,
    mel_filters: Vec<f32>,
    rel_pos_embed: Vec<f32>,
}

impl Gemma4AudioEncoder {
    /// Construct a validated [`Gemma4AudioEncoder`], precomputing the 128-bin HTK Mel filterbank
    /// and sinusoidal relative positional encoding table.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if any tensor mismatches `config`.
    pub fn new(config: Gemma4AudioConfig, weights: Gemma4AudioWeights) -> Result<Self> {
        config.validate()?;
        let d = config.hidden_size;
        if weights.layers.len() != config.num_hidden_layers {
            return Err(Error::InvalidShape(format!(
                "Gemma4Audio layers len {} != num_hidden_layers {}",
                weights.layers.len(),
                config.num_hidden_layers
            )));
        }
        if weights.output_proj.in_features != d
            || weights.output_proj.out_features != config.output_proj_dims
        {
            return Err(Error::InvalidShape(format!(
                "Gemma4Audio output_proj ({}, {}) != expected ({}, {d})",
                weights.output_proj.out_features,
                weights.output_proj.in_features,
                config.output_proj_dims
            )));
        }
        if weights.embed_audio_proj.in_features != config.output_proj_dims
            || weights.embed_audio_proj.out_features != config.text_hidden_size
        {
            return Err(Error::InvalidShape(format!(
                "Gemma4Audio embed_audio_proj ({}, {}) != expected ({}, {})",
                weights.embed_audio_proj.out_features,
                weights.embed_audio_proj.in_features,
                config.text_hidden_size,
                config.output_proj_dims
            )));
        }
        let mel_filters = build_native_mel_filterbank(
            config.num_mel_bins,
            GEMMA4_AUDIO_FFT_LEN,
            GEMMA4_AUDIO_SAMPLE_RATE_HZ,
            0.0,
            f64::from(GEMMA4_AUDIO_SAMPLE_RATE_HZ) * 0.5,
            NativeMelScale::HtkUnnormalized,
        );
        let rel_pos_embed = build_gemma4_rel_pos_embed(d, config.max_past_horizon());
        Ok(Self {
            config,
            conv_layer0: weights.conv_layer0,
            conv_layer1: weights.conv_layer1,
            input_proj_linear: weights.input_proj_linear,
            layers: weights.layers,
            output_proj: weights.output_proj,
            embed_audio_proj: weights.embed_audio_proj,
            mel_filters,
            rel_pos_embed,
        })
    }

    /// Borrow the active [`Gemma4AudioConfig`].
    #[must_use]
    pub const fn config(&self) -> &Gemma4AudioConfig {
        &self.config
    }

    /// Extract exact `Gemma4AudioFeatureExtractor` 128-bin HTK log-magnitude Mel spectrogram
    /// `[num_frames, 128]` from `16 kHz` mono PCM samples.
    ///
    /// # Errors
    /// Returns [`Error`] if PCM is empty or STFT computation fails.
    pub fn extract_log_mel_16khz(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if pcm_16k.is_empty() {
            return Err(Error::InvalidArgument(
                "Gemma4Audio input PCM buffer cannot be empty".to_owned(),
            ));
        }
        let padded_pcm: Vec<f32> = if pcm_16k.len() < MIN_AUDIO_SAMPLES_FOR_FRAME {
            let mut p = Vec::with_capacity(MIN_AUDIO_SAMPLES_FOR_FRAME);
            p.extend_from_slice(pcm_16k);
            p.resize(MIN_AUDIO_SAMPLES_FOR_FRAME, 0.0_f32);
            p
        } else {
            pcm_16k.to_vec()
        };
        let pad_left = GEMMA4_AUDIO_FRAME_LEN.div_euclid(2);
        let frame_for_unfold = GEMMA4_AUDIO_FRAME_LEN.saturating_add(1);
        let total_padded = padded_pcm.len().saturating_add(pad_left);
        let num_frames = total_padded
            .saturating_sub(frame_for_unfold)
            .div_euclid(GEMMA4_AUDIO_HOP_LEN)
            .saturating_add(1);
        let mags = compute_stft_magnitudes_rustfft(
            &padded_pcm,
            GEMMA4_AUDIO_FFT_LEN,
            GEMMA4_AUDIO_HOP_LEN,
            GEMMA4_AUDIO_FRAME_LEN,
            0,
            0,
            num_frames,
        )?;
        let n_bins = GEMMA4_AUDIO_FFT_LEN.div_euclid(2).saturating_add(1);
        let n_mels = self.config.num_mel_bins;
        let mut mel = vec![0.0_f32; num_frames.saturating_mul(n_mels)];
        for (f_idx, mel_row) in mel.chunks_exact_mut(n_mels).enumerate() {
            let mag_row = mags
                .get(f_idx.saturating_mul(n_bins)..f_idx.saturating_add(1).saturating_mul(n_bins))
                .ok_or_else(|| Error::InvalidShape("Gemma4Audio STFT mag slice OOB".to_owned()))?;
            for (m, dst) in mel_row.iter_mut().enumerate() {
                let flt_row = self
                    .mel_filters
                    .get(m.saturating_mul(n_bins)..m.saturating_add(1).saturating_mul(n_bins))
                    .ok_or_else(|| {
                        Error::InvalidShape("Gemma4Audio mel filter row OOB".to_owned())
                    })?;
                let energy = vec_dot_f32_cpu(mag_row, flt_row);
                *dst = (energy + GEMMA4_AUDIO_MEL_FLOOR).ln();
            }
        }
        Ok((mel, num_frames))
    }

    /// Decode raw audio container bytes (`WAV`/`FLAC`/`MP3`/`OGG`/`M4A`/`PCM16`) and run the
    /// complete Gemma-4 USM Conformer audio encoder + `embed_audio` projection.
    ///
    /// # Errors
    /// Returns [`Error`] on malformed audio containers or shape mismatches.
    pub fn encode_audio_bytes(&self, raw_bytes: &[u8]) -> Result<Gemma4EncodedAudio> {
        let pcm_16k = decode_audio_to_16khz_mono_checked(raw_bytes)?;
        self.encode_pcm_16khz(&pcm_16k)
    }

    /// Encode `16 kHz` mono normalized PCM samples into Gemma-4 audio soft tokens.
    ///
    /// # Errors
    /// Returns [`Error`] if PCM is empty or any encoder stage fails.
    pub fn encode_pcm_16khz(&self, pcm_16k: &[f32]) -> Result<Gemma4EncodedAudio> {
        let (mel, num_mel_frames) = self.extract_log_mel_16khz(pcm_16k)?;
        self.encode_mel_frames(&mel, num_mel_frames)
    }

    /// Encode precomputed 128-bin log-magnitude Mel spectrogram `[num_mel_frames, 128]` into
    /// Gemma-4 audio soft tokens `[num_tokens, text_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions mismatch.
    pub fn encode_mel_frames(
        &self,
        mel: &[f32],
        num_mel_frames: usize,
    ) -> Result<Gemma4EncodedAudio> {
        let n_mels = self.config.num_mel_bins;
        if num_mel_frames == 0 || mel.len() != num_mel_frames.saturating_mul(n_mels) {
            return Err(Error::InvalidShape(format!(
                "Gemma4Audio mel len {} != num_mel_frames ({num_mel_frames}) * n_mels ({n_mels})",
                mel.len()
            )));
        }

        // 1. Subsampling Conv2d projection
        let (h0, t1, f1) = run_conv2d_ln_relu(
            &self.conv_layer0,
            mel,
            num_mel_frames,
            n_mels,
            self.config.rms_norm_eps,
        )?;
        let (h1, t2, f2) =
            run_conv2d_ln_relu(&self.conv_layer1, &h0, t1, f1, self.config.rms_norm_eps)?;
        let flat_dim = f2.saturating_mul(self.conv_layer1.out_channels);
        if flat_dim != self.input_proj_linear.in_features {
            return Err(Error::InvalidShape(format!(
                "Gemma4Audio subsampled flat_dim {flat_dim} != input_proj_linear.in_features {}",
                self.input_proj_linear.in_features
            )));
        }
        let d = self.config.hidden_size;
        let mut hidden = vec![0.0_f32; t2.saturating_mul(d)];
        linear_rows_simd(&self.input_proj_linear, &h1, t2, &mut hidden)?;

        // 2. 12 Conformer layers
        let mut scratch = Gemma4AudioScratch::new(t2, d, self.config.max_past_horizon());
        for layer in &self.layers {
            self.run_conformer_layer(layer, &mut hidden, t2, &mut scratch)?;
        }

        // 3. output_proj -> scale-free RMSNorm -> embed_audio.embedding_projection
        let proj_d = self.config.output_proj_dims;
        let mut out_proj_buf = vec![0.0_f32; t2.saturating_mul(proj_d)];
        linear_rows_simd(&self.output_proj, &hidden, t2, &mut out_proj_buf)?;
        let mut normed = vec![0.0_f32; t2.saturating_mul(proj_d)];
        rmsnorm_rows_f32(
            &out_proj_buf,
            None,
            self.config.rms_norm_eps,
            t2,
            proj_d,
            &mut normed,
        )?;
        let mut embeddings = vec![0.0_f32; t2.saturating_mul(self.config.text_hidden_size)];
        linear_rows_simd(&self.embed_audio_proj, &normed, t2, &mut embeddings)?;

        Ok(Gemma4EncodedAudio {
            embeddings,
            num_tokens: t2,
            num_mel_frames,
            text_hidden_size: self.config.text_hidden_size,
        })
    }

    fn run_conformer_layer(
        &self,
        layer: &Gemma4AudioLayer,
        hidden: &mut [f32],
        seq_len: usize,
        scratch: &mut Gemma4AudioScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let res_w = self.config.residual_weight;

        // 1. feed_forward1 (0.5x residual)
        run_conformer_ffn(&layer.feed_forward1, hidden, seq_len, eps, res_w, scratch)?;

        // 2. norm_pre_attn -> local relative self-attention -> norm_post_attn -> + residual
        rmsnorm_rows_f32(
            hidden,
            Some(&layer.norm_pre_attn),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        self.run_local_rel_attention(&layer.self_attn, seq_len, scratch)?;
        rmsnorm_rows_f32(
            &scratch.proj_out,
            Some(&layer.norm_post_attn),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        for (h_val, &a_val) in hidden.iter_mut().zip(scratch.norm_buf.iter()) {
            *h_val += a_val;
        }

        // 3. lconv1d (+ residual inside)
        self.run_light_conv1d(&layer.lconv1d, hidden, seq_len, scratch)?;

        // 4. feed_forward2 (0.5x residual)
        run_conformer_ffn(&layer.feed_forward2, hidden, seq_len, eps, res_w, scratch)?;

        // 5. Final layer norm_out
        rmsnorm_rows_f32(
            hidden,
            Some(&layer.norm_out),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        hidden.copy_from_slice(&scratch.norm_buf);
        Ok(())
    }

    fn run_local_rel_attention(
        &self,
        attn: &Gemma4AudioAttention,
        seq_len: usize,
        scratch: &mut Gemma4AudioScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim();
        let max_past = self.config.max_past_horizon();
        let rpe_len = max_past.saturating_add(1);
        let ln2 = std::f32::consts::LN_2;
        let q_base_scale = (1.0_f32 / usize_to_f32_clamped(head_dim).sqrt()) / ln2;
        let k_scale = std::f32::consts::E.ln_1p() / ln2;
        let softcap = self.config.attention_logit_cap;

        attn.q_proj
            .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.q)?;
        attn.k_proj
            .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.k)?;
        attn.v_proj
            .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.v)?;

        // Scale Q by `q_base_scale * softplus(per_dim_scale)` and K by `k_scale`.
        let q_dim_scales: Vec<f32> = attn
            .per_dim_scale
            .iter()
            .map(|&p| q_base_scale * softplus_f32(p))
            .collect();
        for q_head in scratch.q.chunks_exact_mut(head_dim) {
            for (qv, &sc) in q_head.iter_mut().zip(q_dim_scales.iter()) {
                *qv *= sc;
            }
        }
        for kv in &mut scratch.k {
            *kv *= k_scale;
        }

        // Project sinusoidal relative position embeddings [rpe_len, d] -> [rpe_len, d]
        linear_rows_simd(
            &attn.relative_k_proj,
            &self.rel_pos_embed,
            rpe_len,
            &mut scratch.rel_k,
        )?;

        scratch.attn_out.fill(0.0_f32);
        for h in 0..num_heads {
            let h_off = h.saturating_mul(head_dim);
            for gq in 0..seq_len {
                let q_start = gq.saturating_mul(d).saturating_add(h_off);
                let q_vec = scratch
                    .q
                    .get(q_start..q_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Gemma4Audio Q OOB".to_owned()))?;
                // Valid keys: `0 <= gq - gk <= max_past` (13 keys for `attention_context_left = 13`,
                // matching `sliding_window_mask_function((12, 0))` and `rpe_len = max_past + 1`).
                let k_start_idx = gq.saturating_sub(max_past);
                let k_count = gq.saturating_sub(k_start_idx).saturating_add(1);
                for offset in 0..k_count {
                    let gk = k_start_idx.saturating_add(offset);
                    let dist = gq.saturating_sub(gk);
                    let rpe_idx = max_past.saturating_sub(dist);
                    let k_off = gk.saturating_mul(d).saturating_add(h_off);
                    let rk_off = rpe_idx.saturating_mul(d).saturating_add(h_off);
                    let k_vec = scratch
                        .k
                        .get(k_off..k_off.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Gemma4Audio K OOB".to_owned()))?;
                    let rk_vec = scratch
                        .rel_k
                        .get(rk_off..rk_off.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Gemma4Audio rel_k OOB".to_owned()))?;
                    let raw = vec_dot_f32_cpu(q_vec, k_vec) + vec_dot_f32_cpu(q_vec, rk_vec);
                    let capped = (raw / softcap).tanh() * softcap;
                    if let Some(slot) = scratch.scores.get_mut(offset) {
                        *slot = capped;
                    }
                }
                let active_scores = scratch
                    .scores
                    .get_mut(..k_count)
                    .ok_or_else(|| Error::InvalidShape("Gemma4Audio scores OOB".to_owned()))?;
                softmax_inplace_f32(active_scores);

                let out_start = gq.saturating_mul(d).saturating_add(h_off);
                let out_head = scratch
                    .attn_out
                    .get_mut(out_start..out_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Gemma4Audio attn_out OOB".to_owned()))?;
                for offset in 0..k_count {
                    let prob = scratch.scores.get(offset).copied().unwrap_or(0.0_f32);
                    let gk = k_start_idx.saturating_add(offset);
                    let v_off = gk.saturating_mul(d).saturating_add(h_off);
                    let v_vec = scratch
                        .v
                        .get(v_off..v_off.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Gemma4Audio V OOB".to_owned()))?;
                    for (dst_elem, &v_val) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst_elem = prob.mul_add(v_val, *dst_elem);
                    }
                }
            }
        }

        attn.post
            .forward_rows(&scratch.attn_out, seq_len, &mut scratch.proj_out)
    }

    fn run_light_conv1d(
        &self,
        lconv: &Gemma4AudioLightConv1d,
        hidden: &mut [f32],
        seq_len: usize,
        scratch: &mut Gemma4AudioScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let k_size = self.config.conv_kernel_size;
        let left_pad = k_size.saturating_sub(1);
        let eps = self.config.rms_norm_eps;

        rmsnorm_rows_f32(
            hidden,
            Some(&lconv.pre_layer_norm),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        lconv
            .linear_start
            .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.conv_glu)?;

        // GLU: first half * sigmoid(second half)
        for t in 0..seq_len {
            let src_base = t.saturating_mul(d.saturating_mul(2));
            let dst_base = t.saturating_mul(d);
            let (Some(a_slice), Some(b_slice), Some(dst_slice)) = (
                scratch.conv_glu.get(src_base..src_base.saturating_add(d)),
                scratch
                    .conv_glu
                    .get(src_base.saturating_add(d)..src_base.saturating_add(d.saturating_mul(2))),
                scratch
                    .conv_mid
                    .get_mut(dst_base..dst_base.saturating_add(d)),
            ) else {
                return Err(Error::InvalidShape("Gemma4Audio GLU slice OOB".to_owned()));
            };
            for ((dst, &a), &b) in dst_slice.iter_mut().zip(a_slice.iter()).zip(b_slice.iter()) {
                *dst = a * sigmoid_f32(b);
            }
        }

        // Causal depthwise Conv1d (left_pad = kernel_size - 1, right_pad = 0)
        scratch.conv_out.fill(0.0_f32);
        for t in 0..seq_len {
            let dst_row = scratch
                .conv_out
                .get_mut(t.saturating_mul(d)..t.saturating_add(1).saturating_mul(d))
                .ok_or_else(|| Error::InvalidShape("Gemma4Audio conv_out row OOB".to_owned()))?;
            for ki in 0..k_size {
                if let Some(src_t) = t.saturating_add(ki).checked_sub(left_pad)
                    && src_t < seq_len
                {
                    let src_row = scratch
                        .conv_mid
                        .get(src_t.saturating_mul(d)..src_t.saturating_add(1).saturating_mul(d))
                        .ok_or_else(|| {
                            Error::InvalidShape("Gemma4Audio conv_mid row OOB".to_owned())
                        })?;
                    for (c, (dst, &x)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                        let w = lconv
                            .depthwise_conv1d
                            .get(c.saturating_mul(k_size).saturating_add(ki))
                            .copied()
                            .ok_or_else(|| {
                                Error::InvalidShape("Gemma4Audio depthwise weight OOB".to_owned())
                            })?;
                        *dst = x.mul_add(w, *dst);
                    }
                }
            }
        }

        // conv_norm (RMSNorm) -> SiLU -> linear_end -> + residual
        rmsnorm_rows_f32(
            &scratch.conv_out,
            Some(&lconv.conv_norm),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        for v in &mut scratch.norm_buf {
            *v = silu_f32(*v);
        }
        lconv
            .linear_end
            .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.proj_out)?;
        for (h_val, &c_val) in hidden.iter_mut().zip(scratch.proj_out.iter()) {
            *h_val += c_val;
        }
        Ok(())
    }
}

fn run_conformer_ffn(
    ffn: &Gemma4AudioFeedForward,
    hidden: &mut [f32],
    seq_len: usize,
    eps: f32,
    residual_weight: f32,
    scratch: &mut Gemma4AudioScratch,
) -> Result<()> {
    let d = ffn.pre_layer_norm.len();
    rmsnorm_rows_f32(
        hidden,
        Some(&ffn.pre_layer_norm),
        eps,
        seq_len,
        d,
        &mut scratch.norm_buf,
    )?;
    ffn.ffw_layer_1
        .forward_rows(&scratch.norm_buf, seq_len, &mut scratch.ffn_mid)?;
    for v in &mut scratch.ffn_mid {
        *v = silu_f32(*v);
    }
    ffn.ffw_layer_2
        .forward_rows(&scratch.ffn_mid, seq_len, &mut scratch.proj_out)?;
    rmsnorm_rows_f32(
        &scratch.proj_out,
        Some(&ffn.post_layer_norm),
        eps,
        seq_len,
        d,
        &mut scratch.norm_buf,
    )?;
    for (h_val, &f_val) in hidden.iter_mut().zip(scratch.norm_buf.iter()) {
        *h_val = residual_weight.mul_add(f_val, *h_val);
    }
    Ok(())
}

/// Run `Conv2d(k=3, s=2, p=1, no bias)` -> `LayerNorm(out_channels, bias=false)` -> `ReLU`
/// over NHWC input `[in_t, in_f, in_c]` returning `([out_t, out_f, out_c], out_t, out_f)`.
fn run_conv2d_ln_relu(
    stage: &Gemma4AudioConv2dStage,
    input: &[f32],
    in_t: usize,
    in_f: usize,
    eps: f32,
) -> Result<(Vec<f32>, usize, usize)> {
    let in_c = stage.in_channels;
    let out_c = stage.out_channels;
    let out_t = in_t
        .saturating_add(SUBSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(SUBSAMPLE_KERNEL)
        .div_euclid(SUBSAMPLE_STRIDE)
        .saturating_add(1);
    let out_f = in_f
        .saturating_add(SUBSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(SUBSAMPLE_KERNEL)
        .div_euclid(SUBSAMPLE_STRIDE)
        .saturating_add(1);
    let total_positions = out_t.saturating_mul(out_f);
    let mut conv_out = vec![0.0_f32; total_positions.saturating_mul(out_c)];
    let oc_stride = SUBSAMPLE_KERNEL
        .saturating_mul(SUBSAMPLE_KERNEL)
        .saturating_mul(in_c);

    for ot in 0..out_t {
        let t_base = ot.saturating_mul(SUBSAMPLE_STRIDE);
        for of in 0..out_f {
            let f_base = of.saturating_mul(SUBSAMPLE_STRIDE);
            let dst_off = ot
                .saturating_mul(out_f)
                .saturating_add(of)
                .saturating_mul(out_c);
            let dst_row = conv_out
                .get_mut(dst_off..dst_off.saturating_add(out_c))
                .ok_or_else(|| Error::InvalidShape("Gemma4Audio conv2d dst OOB".to_owned()))?;
            for kt in 0..SUBSAMPLE_KERNEL {
                let Some(it) = t_base.saturating_add(kt).checked_sub(SUBSAMPLE_PAD) else {
                    continue;
                };
                if it >= in_t {
                    continue;
                }
                for kf in 0..SUBSAMPLE_KERNEL {
                    let Some(src_f) = f_base.saturating_add(kf).checked_sub(SUBSAMPLE_PAD) else {
                        continue;
                    };
                    if src_f >= in_f {
                        continue;
                    }
                    let in_off = it
                        .saturating_mul(in_f)
                        .saturating_add(src_f)
                        .saturating_mul(in_c);
                    let in_vec =
                        input
                            .get(in_off..in_off.saturating_add(in_c))
                            .ok_or_else(|| {
                                Error::InvalidShape("Gemma4Audio conv2d src OOB".to_owned())
                            })?;
                    let k_off = kt
                        .saturating_mul(SUBSAMPLE_KERNEL)
                        .saturating_add(kf)
                        .saturating_mul(in_c);
                    for (oc, dst_val) in dst_row.iter_mut().enumerate() {
                        let w_off = oc.saturating_mul(oc_stride).saturating_add(k_off);
                        let w_vec = stage
                            .weight
                            .get(w_off..w_off.saturating_add(in_c))
                            .ok_or_else(|| {
                                Error::InvalidShape("Gemma4Audio conv2d weight OOB".to_owned())
                            })?;
                        *dst_val += vec_dot_f32_cpu(in_vec, w_vec);
                    }
                }
            }
        }
    }

    let mut normed = vec![0.0_f32; conv_out.len()];
    layernorm_rows_f32(
        &conv_out,
        &stage.norm_weight,
        None,
        eps,
        total_positions,
        &mut normed,
    )?;
    for v in &mut normed {
        *v = v.max(0.0_f32);
    }
    Ok((normed, out_t, out_f))
}

/// Build sinusoidal relative positional encoding `[max_past + 1, hidden_size]` matching
/// `Gemma4AudioRelPositionalEncoding`: positions `[max_past, max_past - 1, ..., 0]`,
/// `[sin..., cos...]` layout.
fn build_gemma4_rel_pos_embed(hidden_size: usize, max_past: usize) -> Vec<f32> {
    let half = hidden_size.div_euclid(2);
    let rpe_len = max_past.saturating_add(1);
    let denom = usize_to_f64_clamped(half.saturating_sub(1).max(1));
    let log_inc = RPE_MAX_TIMESCALE.ln() / denom;
    let inv_ts: Vec<f64> = (0..half)
        .map(|i| (-usize_to_f64_clamped(i) * log_inc).exp())
        .collect();
    let mut table = vec![0.0_f32; rpe_len.saturating_mul(hidden_size)];
    for p in 0..rpe_len {
        let pos = usize_to_f64_clamped(max_past.saturating_sub(p));
        let row_off = p.saturating_mul(hidden_size);
        for (i, &inv_t) in inv_ts.iter().enumerate() {
            let ang = pos * inv_t;
            let s = flm_common::sampling::f64_to_f32_lossy(ang.sin(), 0.0_f32);
            let c = flm_common::sampling::f64_to_f32_lossy(ang.cos(), 0.0_f32);
            if let Some(slot) = table.get_mut(row_off.saturating_add(i)) {
                *slot = s;
            }
            if let Some(slot) = table.get_mut(row_off.saturating_add(half).saturating_add(i)) {
                *slot = c;
            }
        }
    }
    table
}

struct Gemma4AudioScratch {
    norm_buf: Vec<f32>,
    ffn_mid: Vec<f32>,
    proj_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    rel_k: Vec<f32>,
    attn_out: Vec<f32>,
    conv_glu: Vec<f32>,
    conv_mid: Vec<f32>,
    conv_out: Vec<f32>,
    scores: Vec<f32>,
}

impl Gemma4AudioScratch {
    fn new(seq_len: usize, d: usize, max_past: usize) -> Self {
        let td = seq_len.saturating_mul(d);
        let rpe_len = max_past.saturating_add(1);
        Self {
            norm_buf: vec![0.0_f32; td],
            ffn_mid: vec![0.0_f32; td.saturating_mul(4)],
            proj_out: vec![0.0_f32; td],
            q: vec![0.0_f32; td],
            k: vec![0.0_f32; td],
            v: vec![0.0_f32; td],
            rel_k: vec![0.0_f32; rpe_len.saturating_mul(d)],
            attn_out: vec![0.0_f32; td],
            conv_glu: vec![0.0_f32; td.saturating_mul(2)],
            conv_mid: vec![0.0_f32; td],
            conv_out: vec![0.0_f32; td],
            scores: vec![0.0_f32; max_past.saturating_add(2)],
        }
    }
}

#[cfg(test)]
mod tests {
    use fast_rands::{Rand, RomuDuoJrRand};

    use super::*;
    use crate::{modules::pocket_tts::encode_wav_pcm16_mono, vision::native_ops::ClipBounds};

    fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_idx| {
                let [b0, b1, ..] = rng.next().to_le_bytes();
                let raw = u16::from_le_bytes([b0, b1]);
                ((f32::from(raw) / 65_535.0_f32) - 0.5_f32) * 2.0_f32 * scale
            })
            .collect()
    }

    fn seeded_clipped(
        rng: &mut RomuDuoJrRand,
        in_f: usize,
        out_f: usize,
        bounds: Option<ClipBounds>,
    ) -> ClippedLinear {
        ClippedLinear::new(
            Linear::new(in_f, out_f, seeded_vec(rng, in_f * out_f, 0.2), None),
            bounds,
        )
    }

    fn seeded_ffn(
        rng: &mut RomuDuoJrRand,
        d: usize,
        bounds: Option<ClipBounds>,
    ) -> Gemma4AudioFeedForward {
        Gemma4AudioFeedForward {
            pre_layer_norm: vec![1.0_f32; d],
            post_layer_norm: vec![1.0_f32; d],
            ffw_layer_1: seeded_clipped(rng, d, d * 4, bounds),
            ffw_layer_2: seeded_clipped(rng, d * 4, d, bounds),
        }
    }

    #[test]
    fn test_l208_hermetic_gemma4_audio_conformer_frequency_and_corrupt_wav_rejection() -> Result<()>
    {
        let mut rng = RomuDuoJrRand::with_seed(303);
        let cfg = Gemma4AudioConfig {
            hidden_size: 16,
            num_attention_heads: 2,
            num_hidden_layers: 2,
            output_proj_dims: 24,
            text_hidden_size: 24,
            subsampling_conv_channels: [8, 4],
            attention_chunk_size: 4,
            attention_context_left: 5,
            attention_context_right: 0,
            attention_logit_cap: 50.0,
            conv_kernel_size: 5,
            residual_weight: 0.5,
            rms_norm_eps: 1e-6,
            use_clipped_linears: true,
            num_mel_bins: 16,
        };
        let bounds = Some(ClipBounds {
            input_min: -5.0,
            input_max: 5.0,
            output_min: -5.0,
            output_max: 5.0,
        });
        let d = cfg.hidden_size;
        let layers = (0..cfg.num_hidden_layers)
            .map(|_i| Gemma4AudioLayer {
                feed_forward1: seeded_ffn(&mut rng, d, bounds),
                norm_pre_attn: vec![1.0_f32; d],
                self_attn: Gemma4AudioAttention {
                    q_proj: seeded_clipped(&mut rng, d, d, bounds),
                    k_proj: seeded_clipped(&mut rng, d, d, bounds),
                    v_proj: seeded_clipped(&mut rng, d, d, bounds),
                    post: seeded_clipped(&mut rng, d, d, bounds),
                    relative_k_proj: Linear::new(d, d, seeded_vec(&mut rng, d * d, 0.2), None),
                    per_dim_scale: vec![0.0_f32; cfg.head_dim()],
                },
                norm_post_attn: vec![1.0_f32; d],
                lconv1d: Gemma4AudioLightConv1d {
                    pre_layer_norm: vec![1.0_f32; d],
                    linear_start: seeded_clipped(&mut rng, d, d * 2, bounds),
                    depthwise_conv1d: seeded_vec(&mut rng, d * cfg.conv_kernel_size, 0.2),
                    conv_norm: vec![1.0_f32; d],
                    linear_end: seeded_clipped(&mut rng, d, d, bounds),
                },
                feed_forward2: seeded_ffn(&mut rng, d, bounds),
                norm_out: vec![1.0_f32; d],
            })
            .collect();
        let enc = Gemma4AudioEncoder::new(
            cfg,
            Gemma4AudioWeights {
                conv_layer0: Gemma4AudioConv2dStage {
                    in_channels: 1,
                    out_channels: 8,
                    weight: seeded_vec(&mut rng, 8 * 9, 0.25),
                    norm_weight: vec![1.0_f32; 8],
                },
                conv_layer1: Gemma4AudioConv2dStage {
                    in_channels: 8,
                    out_channels: 4,
                    weight: seeded_vec(&mut rng, 4 * 9 * 8, 0.2),
                    norm_weight: vec![1.0_f32; 4],
                },
                input_proj_linear: Linear::new(16, d, seeded_vec(&mut rng, 16 * d, 0.2), None),
                layers,
                output_proj: Linear::new(
                    d,
                    24,
                    seeded_vec(&mut rng, d * 24, 0.2),
                    Some(seeded_vec(&mut rng, 24, 0.02)),
                ),
                embed_audio_proj: Linear::new(24, 24, seeded_vec(&mut rng, 24 * 24, 0.2), None),
            },
        )?;
        let wav_sil = encode_wav_pcm16_mono(&vec![0.0_f32; 4800], 16_000)?;
        let sine: Vec<f32> = (0..4800_u16)
            .map(|i| (2.0_f32 * std::f32::consts::PI * 440.0 * f32::from(i) / 16_000.0).sin() * 0.6)
            .collect();
        let wav_440 = encode_wav_pcm16_mono(&sine, 16_000)?;
        let emb_sil = enc.encode_audio_bytes(&wav_sil)?;
        let emb_440 = enc.encode_audio_bytes(&wav_440)?;
        assert!(emb_sil.num_tokens >= 6 && emb_sil.embeddings.len() == emb_sil.num_tokens * 24);
        assert!(emb_440.embeddings.iter().all(|v| v.is_finite()));
        let dist: f32 = emb_sil
            .embeddings
            .iter()
            .zip(emb_440.embeddings.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt();
        assert!(dist > 0.05);
        match enc.encode_audio_bytes(b"RIFF\x00\x00\x00\x00WAVE_TRUNCATED") {
            Ok(out) => {
                return Err(Error::Config(format!(
                    "expected corrupt WAV rejection, got {} tokens",
                    out.num_tokens
                )));
            }
            Err(err) => assert_ne!(err.to_string(), ""),
        }
        Ok(())
    }
}
