//! Pure-Rust `Qwen3TtsCodecDecoder` matching `Qwen/Qwen3-TTS-12Hz` (`speech_tokenizer/config.json`)
//! (`Track L207.D`, `Track L208.B`).
//!
//! Supports both:
//! - Official `Qwen3TTSTokenizerV2Model` `SafeTensors` checkpoints (`rvq_first` + `rvq_rest` EMA
//!   codebooks, `pre_conv`, 8-layer `pre_transformer` with `RoPE` + `SwiGLU` + `layer_scale`,
//!   `upsample` `[2, 2]` `ConvTranspose1d` + `ConvNeXt`, and `BigVGAN`-style `SnakeBeta` + `[8, 5, 4, 3]`
//!   causal transposed-convolution decoder -> `1920` samples/frame at `24 kHz`)
//! - Compact deterministic/synthetic `SafeTensors` fixtures for unit tests.

#![forbid(unsafe_code)]

mod decoder;
mod official;
pub mod safetensors;

#[cfg(test)]
mod tests;

use decoder::{DilatedCausalConv1d, Qwen3TtsUpsampleStage};
use flm_common::{Error, Result};
use official::OfficialQwen3TtsDecoder;

use crate::encode_wav_pcm16_mono;

/// Number of RVQ codebooks per `12.5 Hz` speech frame (`1` semantic + `15` acoustic = `16`).
pub const QWEN3_TTS_NUM_QUANTIZERS: usize = 16;
/// Codebook size of quantizer `0` (semantic speech tokens: `4096`).
pub const QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE: usize = 4096;
/// Codebook size of quantizers `1..16` (acoustic residual tokens: `2048`).
pub const QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE: usize = 2048;
/// Summed RVQ latent dimensionality (`latent_dim = 1024`).
pub const QWEN3_TTS_LATENT_DIM: usize = 1024;
/// Pre-decoder upsampling ratios (`[2, 2]` = `4×`) before the 4-stage transposed-conv decoder.
pub const QWEN3_TTS_PRE_UPSAMPLE_RATIOS: [usize; 2] = [2, 2];
/// 4-stage transposed-convolution upsample rates (`[8, 5, 4, 3]` = `480×`; `4× * 480× = 1920×`).
pub const QWEN3_TTS_UPSAMPLE_RATES: [usize; 4] = [8, 5, 4, 3];
/// PCM samples emitted per `12.5 Hz` speech token frame (`1920` samples at `24 kHz`).
pub const QWEN3_TTS_FRAME_SAMPLES: usize = 1920;
/// Canonical output sample rate (`24,000 Hz`).
pub const QWEN3_TTS_SAMPLE_RATE_HZ: u32 = 24_000;

const DEFAULT_INITIAL_CHANNELS: usize = 512;
const TEST_INITIAL_CHANNELS: usize = 16;
pub(super) const OUT_KERNEL_SIZE: usize = 7;
pub(super) const IN_KERNEL_SIZE: usize = 3;
const U16_MAX_F32: f32 = 65_535.0;

#[inline]
fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

/// Configuration for [`Qwen3TtsCodecDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3TtsConfig {
    /// Total RVQ codebook count (`16`: `1` semantic + `15` acoustic).
    pub num_quantizers: usize,
    /// Semantic codebook `0` cardinality (`4096` config cap, or `2048` on official 0.6B speech tokenizer).
    pub semantic_codebook_size: usize,
    /// Acoustic codebooks `1..num_quantizers` cardinality (`2048`).
    pub acoustic_codebook_size: usize,
    /// Shared RVQ latent dimensionality (`1024`).
    pub latent_dim: usize,
    /// 2-stage pre-decoder upsampling ratios (`[2, 2]`, product = `4`).
    pub pre_upsample_ratios: [usize; 2],
    /// 4-stage transposed-convolution upsampling strides (`[8, 5, 4, 3]`, product = `480`; total `1920×`).
    pub upsample_rates: [usize; 4],
    /// Channel width entering stage `0` (halved after each upsampling stage).
    pub initial_channels: usize,
    /// Output audio sample rate (`24,000 Hz`).
    pub sample_rate_hz: u32,
}

impl Qwen3TtsConfig {
    /// Exact production `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` speech tokenizer decoder configuration.
    #[must_use]
    pub const fn custom_voice_1_7b() -> Self {
        Self {
            num_quantizers: QWEN3_TTS_NUM_QUANTIZERS,
            semantic_codebook_size: QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE,
            acoustic_codebook_size: QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE,
            latent_dim: QWEN3_TTS_LATENT_DIM,
            pre_upsample_ratios: QWEN3_TTS_PRE_UPSAMPLE_RATIOS,
            upsample_rates: QWEN3_TTS_UPSAMPLE_RATES,
            initial_channels: DEFAULT_INITIAL_CHANNELS,
            sample_rate_hz: QWEN3_TTS_SAMPLE_RATE_HZ,
        }
    }

    /// Fast test fixture retaining exact `16` quantizers (`4096` semantic + `15 × 2048` acoustic),
    /// exact `pre_upsample_ratios = [2, 2]` + `upsample_rates = [8, 5, 4, 3]` (`1920` samples/frame),
    /// and `24 kHz` sample rate.
    #[must_use]
    pub const fn test_fixture() -> Self {
        Self {
            num_quantizers: QWEN3_TTS_NUM_QUANTIZERS,
            semantic_codebook_size: QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE,
            acoustic_codebook_size: QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE,
            latent_dim: 64,
            pre_upsample_ratios: QWEN3_TTS_PRE_UPSAMPLE_RATIOS,
            upsample_rates: QWEN3_TTS_UPSAMPLE_RATES,
            initial_channels: TEST_INITIAL_CHANNELS,
            sample_rate_hz: QWEN3_TTS_SAMPLE_RATE_HZ,
        }
    }

    /// Total temporal upsampling factor (`2 * 2 * 8 * 5 * 4 * 3 = 1920`).
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        self.pre_upsample_ratios[0]
            .saturating_mul(self.pre_upsample_ratios[1])
            .saturating_mul(self.upsample_rates[0])
            .saturating_mul(self.upsample_rates[1])
            .saturating_mul(self.upsample_rates[2])
            .saturating_mul(self.upsample_rates[3])
    }

    /// Expected codebook cardinality for quantizer index `q_idx`.
    #[must_use]
    pub const fn codebook_size_for_quantizer(&self, q_idx: usize) -> usize {
        if q_idx == 0 {
            self.semantic_codebook_size
        } else {
            self.acoustic_codebook_size
        }
    }

    /// Validate structural hyperparameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any parameter is zero.
    pub fn validate(&self) -> Result<()> {
        if self.num_quantizers == 0
            || self.semantic_codebook_size == 0
            || self.acoustic_codebook_size == 0
            || self.latent_dim == 0
            || self.initial_channels == 0
            || self.sample_rate_hz == 0
            || self.pre_upsample_ratios.contains(&0)
            || self.upsample_rates.contains(&0)
        {
            return Err(Error::Config(format!("Invalid Qwen3TtsConfig: {self:?}")));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct LegacyQwen3TtsWeights {
    codebooks: Vec<Vec<f32>>,
    in_conv: DilatedCausalConv1d,
    pre_stages: Vec<Qwen3TtsUpsampleStage>,
    stages: Vec<Qwen3TtsUpsampleStage>,
    out_conv: DilatedCausalConv1d,
}

#[derive(Debug, Clone)]
enum Qwen3TtsBackend {
    Legacy(Box<LegacyQwen3TtsWeights>),
    Official(Box<OfficialQwen3TtsDecoder>),
}

/// Pure-Rust `Qwen3-TTS-12Hz` 16-quantizer causal transposed-convolution residual waveform decoder.
#[derive(Debug, Clone)]
pub struct Qwen3TtsCodecDecoder {
    config: Qwen3TtsConfig,
    backend: Qwen3TtsBackend,
}

impl Qwen3TtsCodecDecoder {
    /// Construct a deterministic [`Qwen3TtsCodecDecoder`] matching `config`.
    ///
    /// # Errors
    /// Returns [`Error`] if configuration validation fails.
    pub fn from_deterministic_weights(config: Qwen3TtsConfig) -> Result<Self> {
        config.validate()?;
        let mut codebooks = Vec::with_capacity(config.num_quantizers);
        let inv_q = 1.0_f32 / usize_to_f32_clamped(config.num_quantizers).sqrt();
        for q_idx in 0..config.num_quantizers {
            let vocab = config.codebook_size_for_quantizer(q_idx);
            let mut table = Vec::with_capacity(vocab.saturating_mul(config.latent_dim));
            let q_f = usize_to_f32_clamped(q_idx.saturating_add(1));
            for entry in 0..vocab {
                let e_f = usize_to_f32_clamped(entry.saturating_add(1));
                for d in 0..config.latent_dim {
                    let d_f = usize_to_f32_clamped(d.saturating_add(1));
                    let angle = (e_f * 0.13) + (d_f * 0.37) + (q_f * 0.91);
                    table.push(angle.sin() * 0.45 * inv_q);
                }
            }
            codebooks.push(table);
        }

        let in_conv = DilatedCausalConv1d::from_deterministic(
            config.latent_dim,
            config.initial_channels,
            IN_KERNEL_SIZE,
            1,
            0,
        );
        let mut pre_stages = Vec::with_capacity(config.pre_upsample_ratios.len());
        for (pre_idx, &ratio) in config.pre_upsample_ratios.iter().enumerate() {
            pre_stages.push(Qwen3TtsUpsampleStage::from_deterministic(
                config.initial_channels,
                config.initial_channels,
                ratio,
                pre_idx.saturating_add(10),
            ));
        }
        let mut stages = Vec::with_capacity(config.upsample_rates.len());
        let mut cur_ch = config.initial_channels;
        for (stage_idx, &stride) in config.upsample_rates.iter().enumerate() {
            let next_ch = cur_ch.div_euclid(2).max(2);
            stages.push(Qwen3TtsUpsampleStage::from_deterministic(
                cur_ch, next_ch, stride, stage_idx,
            ));
            cur_ch = next_ch;
        }
        let final_ch = stages
            .last()
            .map_or(config.initial_channels, Qwen3TtsUpsampleStage::out_channels);
        let out_conv = DilatedCausalConv1d::from_deterministic(final_ch, 1, OUT_KERNEL_SIZE, 1, 99);

        Ok(Self {
            config,
            backend: Qwen3TtsBackend::Legacy(Box::new(LegacyQwen3TtsWeights {
                codebooks,
                in_conv,
                pre_stages,
                stages,
                out_conv,
            })),
        })
    }

    /// Borrow the active [`Qwen3TtsConfig`].
    #[must_use]
    pub const fn config(&self) -> &Qwen3TtsConfig {
        &self.config
    }

    /// Returns `true` when backed by an official HF `Qwen3TTSTokenizerV2Model` checkpoint.
    #[must_use]
    pub const fn is_official_checkpoint(&self) -> bool {
        matches!(self.backend, Qwen3TtsBackend::Official(_))
    }

    fn from_legacy_parts(
        config: Qwen3TtsConfig,
        codebooks: Vec<Vec<f32>>,
        in_conv: DilatedCausalConv1d,
        pre_stages: Vec<Qwen3TtsUpsampleStage>,
        stages: Vec<Qwen3TtsUpsampleStage>,
        out_conv: DilatedCausalConv1d,
    ) -> Result<Self> {
        config.validate()?;
        if codebooks.len() != config.num_quantizers {
            return Err(Error::InvalidShape(format!(
                "Qwen3TtsCodecDecoder codebooks len {} != num_quantizers {}",
                codebooks.len(),
                config.num_quantizers
            )));
        }
        Ok(Self {
            config,
            backend: Qwen3TtsBackend::Legacy(Box::new(LegacyQwen3TtsWeights {
                codebooks,
                in_conv,
                pre_stages,
                stages,
                out_conv,
            })),
        })
    }

    fn from_official(official: OfficialQwen3TtsDecoder) -> Self {
        let config = official.config;
        Self {
            config,
            backend: Qwen3TtsBackend::Official(Box::new(official)),
        }
    }

    const fn legacy_weights(&self) -> Option<&LegacyQwen3TtsWeights> {
        match &self.backend {
            Qwen3TtsBackend::Legacy(w) => Some(w),
            Qwen3TtsBackend::Official(_) => None,
        }
    }

    /// Decode multi-quantizer RVQ frames (`[num_frames][<= 16]`) into a `24 kHz` mono `f32` waveform.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if any token ID exceeds its quantizer's codebook size.
    pub fn decode_frames_to_pcm(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        match &self.backend {
            Qwen3TtsBackend::Official(off) => off.decode_frames_to_pcm(frames),
            Qwen3TtsBackend::Legacy(leg) => self.decode_legacy_pcm(leg, frames),
        }
    }

    fn decode_legacy_pcm(
        &self,
        leg: &LegacyQwen3TtsWeights,
        frames: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.config.latent_dim;
        let num_frames = frames.len();
        let mut latents = vec![0.0_f32; num_frames.saturating_mul(d)];

        for (frame_idx, frame_codes) in frames.iter().enumerate() {
            let dst_off = frame_idx.saturating_mul(d);
            let Some(dst_latent) = latents.get_mut(dst_off..dst_off.saturating_add(d)) else {
                return Err(Error::InvalidShape(
                    "Qwen3Tts latent output slice out of bounds".to_owned(),
                ));
            };
            for (q_idx, &tok_id) in frame_codes
                .iter()
                .take(self.config.num_quantizers)
                .enumerate()
            {
                let vocab = self.config.codebook_size_for_quantizer(q_idx);
                let tok_usize = usize::try_from(tok_id)
                    .map_err(|err| Error::InvalidArgument(format!("RVQ token overflow: {err}")))?;
                if tok_usize >= vocab {
                    return Err(Error::InvalidArgument(format!(
                        "Qwen3Tts quantizer {q_idx} token {tok_id} out of range 0..{vocab}"
                    )));
                }
                let cb = leg.codebooks.get(q_idx).ok_or_else(|| {
                    Error::InvalidShape(format!("Missing Qwen3Tts codebook {q_idx}"))
                })?;
                let row_off = tok_usize.saturating_mul(d);
                let row = cb.get(row_off..row_off.saturating_add(d)).ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "Qwen3Tts codebook {q_idx} row {tok_usize} out of bounds"
                    ))
                })?;
                for (acc, &val) in dst_latent.iter_mut().zip(row.iter()) {
                    *acc += val;
                }
            }
        }

        let mut hidden = leg.in_conv.forward(&latents, num_frames)?;
        let mut steps = num_frames;
        for pre in &leg.pre_stages {
            let (next_h, next_steps) = pre.forward(&hidden, steps)?;
            hidden = next_h;
            steps = next_steps;
        }
        for stage in &leg.stages {
            let (next_h, next_steps) = stage.forward(&hidden, steps)?;
            hidden = next_h;
            steps = next_steps;
        }
        let mut pcm = leg.out_conv.forward(&hidden, steps)?;
        for sample in &mut pcm {
            *sample = if sample.is_finite() {
                sample.tanh()
            } else {
                0.0_f32
            };
        }
        Ok(pcm)
    }

    /// Decode multi-quantizer RVQ frames directly into a `24 kHz` 16-bit mono RIFF/WAVE container.
    ///
    /// # Errors
    /// Returns [`Error`] if decoding or WAV encoding fails.
    pub fn decode_frames_to_wav(&self, frames: &[Vec<u32>]) -> Result<Vec<u8>> {
        let pcm = self.decode_frames_to_pcm(frames)?;
        encode_wav_pcm16_mono(&pcm, self.config.sample_rate_hz)
    }

    /// Decode a flat stream of discrete audio tokens (chunked by `16` quantizers per frame)
    /// into a `24 kHz` 16-bit mono RIFF/WAVE container.
    ///
    /// # Errors
    /// Returns [`Error`] if decoding or WAV encoding fails.
    pub fn decode_flat_tokens_to_wav(&self, tokens: &[u32]) -> Result<Vec<u8>> {
        let frames: Vec<Vec<u32>> = tokens
            .chunks(self.config.num_quantizers)
            .map(<[u32]>::to_vec)
            .collect();
        self.decode_frames_to_wav(&frames)
    }
}
