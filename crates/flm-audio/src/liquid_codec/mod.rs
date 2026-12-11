//! Pure-Rust `LiquidCodecDecoder` matching `LiquidAI/LFM3-Omni-2B` (`audio_tokenizer/config.json`
//! + `modeling_liquid_codec.py`) (`Track L207.D`, `Track L208.B`).
//!
//! Supports both:
//! - Official 203-tensor `LiquidCodecModel` `SafeTensors` checkpoints (`quantizer.project_out`,
//!   `from_quantizer`, 8-layer `decoder.lfm` `ShortConv`/`GQA` + sandwich norms + SwiGLU,
//!   `decoder.lin`, `decoder.istft.window`)
//! - Compact deterministic/synthetic `SafeTensors` fixtures for unit tests.

#![forbid(unsafe_code)]

pub mod fsq;
pub mod istft;
mod official;
pub mod safetensors;

#[cfg(test)]
mod tests;

use flm_common::{Error, Result};
pub use fsq::{
    LIQUID_CODEC_CODEBOOK_SIZE, LIQUID_CODEC_EOS_CODE, LIQUID_CODEC_FSQ_LEVELS,
    LIQUID_CODEC_NUM_QUANTIZERS, LIQUID_CODEC_QUANTIZER_DIM, MultiCodebookFsqDequantizer,
    dequantize_fsq_code, fsq_codebook_size, quantize_fsq_vector,
};
pub use istft::{
    LIQUID_CODEC_FRAME_SAMPLES, LIQUID_CODEC_HOP_LENGTH, LIQUID_CODEC_N_FFT,
    LIQUID_CODEC_SAMPLE_RATE_HZ, LIQUID_CODEC_STFT_FRAME_STACK, LIQUID_CODEC_WIN_LENGTH,
    build_hann_window, istft_log_mag_phase_with_window, istft_log_mag_unit_phase,
    stft_to_log_mag_unit_phase,
};
use official::OfficialLiquidCodecDecoder;

use crate::{encode_wav_pcm16_mono, tensors::vec_dot_f32_cpu};

const DEFAULT_CAUSAL_KERNEL_SIZE: usize = 3;
const DEFAULT_CONV_LAYERS: usize = 2;
const LOG_MAG_CENTER_BIAS: f32 = 1.2;
const U16_MAX_F32: f32 = 65_535.0;

#[inline]
fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

/// Configuration for [`LiquidCodecDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiquidCodecConfig {
    /// FSQ levels per axis (`[8, 7, 6, 6]`).
    pub fsq_levels: Vec<usize>,
    /// Reserved EOS discrete token ID (`2016`).
    pub eos_code: u32,
    /// Number of quantizers per audio frame (`12`).
    pub n_q: usize,
    /// Dequantized latent width (`256`).
    pub quantizer_dim: usize,
    /// Decoder hidden channel width (`512` for official `LFM3-Omni-2B`).
    pub hidden_dim: usize,
    /// Number of causal residual conv / LFM layers.
    pub num_conv_layers: usize,
    /// Causal 1D conv kernel size.
    pub kernel_size: usize,
    /// STFT FFT size (`1280`).
    pub n_fft: usize,
    /// STFT hop length (`320`).
    pub hop_length: usize,
    /// STFT Hann window length (`1280`).
    pub win_length: usize,
    /// STFT frames stacked per codec frame (`6` -> `6 * 320 = 1920` samples/frame).
    pub stft_frame_stack: usize,
    /// Output waveform sample rate (`24,000 Hz`).
    pub sample_rate_hz: u32,
}

impl LiquidCodecConfig {
    /// Exact production `LiquidAI/LFM3-Omni-2B` audio tokenizer decoder configuration.
    #[must_use]
    pub fn lfm3_omni_2b() -> Self {
        Self {
            fsq_levels: LIQUID_CODEC_FSQ_LEVELS.to_vec(),
            eos_code: LIQUID_CODEC_EOS_CODE,
            n_q: LIQUID_CODEC_NUM_QUANTIZERS,
            quantizer_dim: LIQUID_CODEC_QUANTIZER_DIM,
            hidden_dim: 512,
            num_conv_layers: 8,
            kernel_size: 7,
            n_fft: LIQUID_CODEC_N_FFT,
            hop_length: LIQUID_CODEC_HOP_LENGTH,
            win_length: LIQUID_CODEC_WIN_LENGTH,
            stft_frame_stack: LIQUID_CODEC_STFT_FRAME_STACK,
            sample_rate_hz: LIQUID_CODEC_SAMPLE_RATE_HZ,
        }
    }

    /// Fast test fixture retaining exact production `FSQ([8,7,6,6])`, `n_q=12`, `n_fft=1280`,
    /// `hop_length=320`, `stft_frame_stack=6` (`1920` samples/frame at `24 kHz`).
    #[must_use]
    pub fn test_fixture() -> Self {
        Self {
            fsq_levels: LIQUID_CODEC_FSQ_LEVELS.to_vec(),
            eos_code: LIQUID_CODEC_EOS_CODE,
            n_q: LIQUID_CODEC_NUM_QUANTIZERS,
            quantizer_dim: 32,
            hidden_dim: 32,
            num_conv_layers: DEFAULT_CONV_LAYERS,
            kernel_size: DEFAULT_CAUSAL_KERNEL_SIZE,
            n_fft: LIQUID_CODEC_N_FFT,
            hop_length: LIQUID_CODEC_HOP_LENGTH,
            win_length: LIQUID_CODEC_WIN_LENGTH,
            stft_frame_stack: LIQUID_CODEC_STFT_FRAME_STACK,
            sample_rate_hz: LIQUID_CODEC_SAMPLE_RATE_HZ,
        }
    }

    /// Number of half-spectrum STFT frequency bins (`n_fft / 2 + 1 = 641`).
    #[must_use]
    pub const fn n_freq_bins(&self) -> usize {
        self.n_fft.div_euclid(2).saturating_add(1)
    }

    /// Output PCM samples emitted per decoded codec frame (`stft_frame_stack * hop_length = 1920`).
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        self.stft_frame_stack.saturating_mul(self.hop_length)
    }

    /// Validate structural hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any field is invalid.
    pub fn validate(&self) -> Result<()> {
        let _cb_size = fsq_codebook_size(&self.fsq_levels)?;
        if self.n_q == 0
            || self.quantizer_dim == 0
            || self.hidden_dim == 0
            || self.kernel_size == 0
            || self.n_fft < 2
            || !self.n_fft.is_multiple_of(2)
            || self.hop_length == 0
            || self.win_length == 0
            || self.win_length > self.n_fft
            || self.stft_frame_stack == 0
            || self.sample_rate_hz == 0
        {
            return Err(Error::Config(format!(
                "Invalid LiquidCodecConfig: {self:?}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct CausalConv1dLayer {
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    /// Layout `[out_ch, kernel_size, in_ch]` for SIMD `vec_dot_f32_cpu`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl CausalConv1dLayer {
    fn from_weights(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        let expected_w = out_ch.saturating_mul(kernel_size).saturating_mul(in_ch);
        if in_ch == 0
            || out_ch == 0
            || kernel_size == 0
            || weight.len() != expected_w
            || bias.len() != out_ch
        {
            return Err(Error::InvalidShape(format!(
                "CausalConv1dLayer shape mismatch: weight={} (expected {expected_w}), bias={} (expected {out_ch})",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            in_ch,
            out_ch,
            kernel_size,
            weight,
            bias,
        })
    }

    fn weight(&self) -> &[f32] {
        &self.weight
    }

    fn bias(&self) -> &[f32] {
        &self.bias
    }

    fn from_deterministic(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        layer_idx: usize,
    ) -> Self {
        let scale = 1.0_f32 / usize_to_f32_clamped(in_ch.saturating_mul(kernel_size)).sqrt();
        let mut weight =
            Vec::with_capacity(out_ch.saturating_mul(kernel_size).saturating_mul(in_ch));
        let mut bias = Vec::with_capacity(out_ch);
        let l_f = usize_to_f32_clamped(layer_idx.saturating_add(1));
        for oc in 0..out_ch {
            let oc_f = usize_to_f32_clamped(oc.saturating_add(1));
            for k in 0..kernel_size {
                let k_f = usize_to_f32_clamped(k.saturating_add(1));
                for ic in 0..in_ch {
                    let ic_f = usize_to_f32_clamped(ic.saturating_add(1));
                    let angle = (oc_f * 0.41) + (ic_f * 0.23) + (k_f * 0.79) + (l_f * 1.31);
                    weight.push(angle.sin() * 0.4 * scale);
                }
            }
            bias.push(((oc_f * 0.17) + (l_f * 0.31)).cos() * 0.02);
        }
        Self {
            in_ch,
            out_ch,
            kernel_size,
            weight,
            bias,
        }
    }

    fn forward_causal(&self, input: &[f32], num_frames: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; num_frames.saturating_mul(self.out_ch)];
        let k_stride = self.kernel_size.saturating_mul(self.in_ch);
        for t in 0..num_frames {
            let dst_base = t.saturating_mul(self.out_ch);
            for oc in 0..self.out_ch {
                let mut acc = self.bias.get(oc).copied().unwrap_or(0.0);
                let w_oc_base = oc.saturating_mul(k_stride);
                for k in 0..self.kernel_size {
                    let tap_offset = self.kernel_size.saturating_sub(1).saturating_sub(k);
                    if let Some(src_t) = t.checked_sub(tap_offset) {
                        let src_off = src_t.saturating_mul(self.in_ch);
                        let w_off = w_oc_base.saturating_add(k.saturating_mul(self.in_ch));
                        if let (Some(src_vec), Some(w_vec)) = (
                            input.get(src_off..src_off.saturating_add(self.in_ch)),
                            self.weight.get(w_off..w_off.saturating_add(self.in_ch)),
                        ) {
                            acc += vec_dot_f32_cpu(w_vec, src_vec);
                        }
                    }
                }
                if let Some(slot) = out.get_mut(dst_base.saturating_add(oc)) {
                    *slot = acc;
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct LegacyLiquidCodecWeights {
    fsq: MultiCodebookFsqDequantizer,
    in_proj: CausalConv1dLayer,
    conv_layers: Vec<CausalConv1dLayer>,
    /// Linear head `[stft_frame_stack * n_freq_bins * 3, hidden_dim]`.
    stft_head_weight: Vec<f32>,
    stft_head_bias: Vec<f32>,
}

#[derive(Debug, Clone)]
enum LiquidCodecBackend {
    Legacy(Box<LegacyLiquidCodecWeights>),
    Official(Box<OfficialLiquidCodecDecoder>),
}

/// Pure-Rust `LiquidAI/LFM3-Omni-2B` audio codec decoder (`FSQ -> LFM/Conv -> STFT -> rustfft iSTFT -> 24 kHz WAV`).
#[derive(Debug, Clone)]
pub struct LiquidCodecDecoder {
    config: LiquidCodecConfig,
    backend: LiquidCodecBackend,
}

impl LiquidCodecDecoder {
    /// Construct a deterministic [`LiquidCodecDecoder`] configured for `config`.
    ///
    /// # Errors
    /// Returns [`Error`] if configuration parameters are invalid.
    pub fn from_deterministic_weights(config: LiquidCodecConfig) -> Result<Self> {
        config.validate()?;
        let fsq = MultiCodebookFsqDequantizer::from_deterministic_weights(
            config.fsq_levels.clone(),
            config.eos_code,
            config.n_q,
            config.quantizer_dim,
        )?;
        let in_proj =
            CausalConv1dLayer::from_deterministic(config.quantizer_dim, config.hidden_dim, 1, 0);
        let mut conv_layers = Vec::with_capacity(config.num_conv_layers);
        for idx in 0..config.num_conv_layers {
            conv_layers.push(CausalConv1dLayer::from_deterministic(
                config.hidden_dim,
                config.hidden_dim,
                config.kernel_size,
                idx.saturating_add(1),
            ));
        }

        let n_bins = config.n_freq_bins();
        let out_dim = config
            .stft_frame_stack
            .saturating_mul(n_bins)
            .saturating_mul(3);
        let h_dim = config.hidden_dim;
        let inv_sqrt_h = 1.0_f32 / usize_to_f32_clamped(h_dim).sqrt();
        let mut stft_head_weight = Vec::with_capacity(out_dim.saturating_mul(h_dim));
        let mut stft_head_bias = Vec::with_capacity(out_dim);

        for s in 0..config.stft_frame_stack {
            let s_f = usize_to_f32_clamped(s.saturating_add(1));
            for b in 0..n_bins {
                let b_f = usize_to_f32_clamped(b);
                let formant_att = (-((b_f - 24.0_f32) / 36.0_f32).powi(2)).exp();
                let mag_bias = LOG_MAG_CENTER_BIAS + (3.2_f32 * formant_att);
                for comp in 0..3usize {
                    let comp_f = usize_to_f32_clamped(comp.saturating_add(1));
                    for h in 0..h_dim {
                        let h_f = usize_to_f32_clamped(h.saturating_add(1));
                        let angle = (b_f * 0.09) + (s_f * 0.63) + (h_f * 0.47) + (comp_f * 1.19);
                        let scale = if comp == 0 { 1.4 } else { 0.8 };
                        stft_head_weight.push(angle.sin() * scale * inv_sqrt_h);
                    }
                    let bias_val = match comp {
                        0 => mag_bias,
                        1 => ((b_f * 0.21) + (s_f * 0.5)).cos(),
                        _ => ((b_f * 0.21) + (s_f * 0.5)).sin(),
                    };
                    stft_head_bias.push(bias_val);
                }
            }
        }

        Ok(Self {
            config,
            backend: LiquidCodecBackend::Legacy(Box::new(LegacyLiquidCodecWeights {
                fsq,
                in_proj,
                conv_layers,
                stft_head_weight,
                stft_head_bias,
            })),
        })
    }

    /// Borrow the active [`LiquidCodecConfig`].
    #[must_use]
    pub const fn config(&self) -> &LiquidCodecConfig {
        &self.config
    }

    /// Returns `true` when backed by an official HF `LiquidCodecModel` checkpoint.
    #[must_use]
    pub const fn is_official_checkpoint(&self) -> bool {
        matches!(self.backend, LiquidCodecBackend::Official(_))
    }

    fn from_legacy_parts(
        config: LiquidCodecConfig,
        fsq: MultiCodebookFsqDequantizer,
        in_proj: CausalConv1dLayer,
        conv_layers: Vec<CausalConv1dLayer>,
        stft_head_weight: Vec<f32>,
        stft_head_bias: Vec<f32>,
    ) -> Result<Self> {
        config.validate()?;
        let out_dim = config
            .stft_frame_stack
            .saturating_mul(config.n_freq_bins())
            .saturating_mul(3);
        let expected_w = out_dim.saturating_mul(config.hidden_dim);
        if conv_layers.len() != config.num_conv_layers
            || stft_head_weight.len() != expected_w
            || stft_head_bias.len() != out_dim
        {
            return Err(Error::InvalidShape(format!(
                "LiquidCodecDecoder weights mismatch: layers={}, stft_w={} (expected {expected_w}), stft_b={} (expected {out_dim})",
                conv_layers.len(),
                stft_head_weight.len(),
                stft_head_bias.len()
            )));
        }
        Ok(Self {
            config,
            backend: LiquidCodecBackend::Legacy(Box::new(LegacyLiquidCodecWeights {
                fsq,
                in_proj,
                conv_layers,
                stft_head_weight,
                stft_head_bias,
            })),
        })
    }

    fn from_official(official: OfficialLiquidCodecDecoder) -> Self {
        let config = official.config.clone();
        Self {
            config,
            backend: LiquidCodecBackend::Official(Box::new(official)),
        }
    }

    const fn legacy_weights(&self) -> Option<&LegacyLiquidCodecWeights> {
        match &self.backend {
            LiquidCodecBackend::Legacy(w) => Some(w),
            LiquidCodecBackend::Official(_) => None,
        }
    }

    /// Decode multi-codebook FSQ frames (`[num_frames][<= n_q]`) into a `24 kHz` mono `f32` waveform.
    ///
    /// # Errors
    /// Returns [`Error`] if any FSQ token is out of range or iSTFT synthesis fails.
    pub fn decode_frames_to_pcm(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        match &self.backend {
            LiquidCodecBackend::Official(off) => off.decode_frames_to_pcm(frames),
            LiquidCodecBackend::Legacy(leg) => self.decode_legacy_pcm(leg, frames),
        }
    }

    fn decode_legacy_pcm(
        &self,
        leg: &LegacyLiquidCodecWeights,
        frames: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        let (latents, decoded_frames) = leg.fsq.decode_frames(frames)?;
        if decoded_frames == 0 {
            return Ok(Vec::new());
        }
        let mut hidden = leg.in_proj.forward_causal(&latents, decoded_frames);
        for v in &mut hidden {
            *v = silu(*v);
        }
        for conv in &leg.conv_layers {
            let delta = conv.forward_causal(&hidden, decoded_frames);
            for (dst, &d_val) in hidden.iter_mut().zip(delta.iter()) {
                *dst += silu(d_val);
            }
        }

        let n_bins = self.config.n_freq_bins();
        let per_frame_stft_len = self
            .config
            .stft_frame_stack
            .saturating_mul(n_bins)
            .saturating_mul(3);
        let h_dim = self.config.hidden_dim;
        let mut stft_triples =
            Vec::with_capacity(decoded_frames.saturating_mul(per_frame_stft_len));

        for t in 0..decoded_frames {
            let h_off = t.saturating_mul(h_dim);
            let h_vec = hidden
                .get(h_off..h_off.saturating_add(h_dim))
                .ok_or_else(|| {
                    Error::InvalidShape("LiquidCodec hidden frame slice out of bounds".to_owned())
                })?;
            for (row, &bias) in leg
                .stft_head_weight
                .chunks_exact(h_dim)
                .zip(leg.stft_head_bias.iter())
            {
                stft_triples.push(vec_dot_f32_cpu(row, h_vec) + bias);
            }
        }

        let total_stft_frames = decoded_frames.saturating_mul(self.config.stft_frame_stack);
        istft_log_mag_unit_phase(
            &stft_triples,
            total_stft_frames,
            self.config.n_fft,
            self.config.hop_length,
            self.config.win_length,
        )
    }

    /// Decode multi-codebook FSQ frames directly into a `24 kHz` 16-bit mono RIFF/WAVE container.
    ///
    /// # Errors
    /// Returns [`Error`] if decoding or WAV encoding fails.
    pub fn decode_frames_to_wav(&self, frames: &[Vec<u32>]) -> Result<Vec<u8>> {
        let pcm = self.decode_frames_to_pcm(frames)?;
        encode_wav_pcm16_mono(&pcm, self.config.sample_rate_hz)
    }

    /// Decode a flat sequence of discrete codec tokens (grouped in chunks of `n_q`) into `24 kHz` WAV.
    ///
    /// # Errors
    /// Returns [`Error`] if decoding or WAV encoding fails.
    pub fn decode_flat_tokens_to_wav(&self, tokens: &[u32]) -> Result<Vec<u8>> {
        let frames: Vec<Vec<u32>> = tokens
            .chunks(self.config.n_q)
            .map(<[u32]>::to_vec)
            .collect();
        self.decode_frames_to_wav(&frames)
    }
}
