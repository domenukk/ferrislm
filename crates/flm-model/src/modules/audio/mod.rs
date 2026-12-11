//! On-Device Voice Dictation, Acoustic Transformer Encoder & Codec Projector (`L93.A.1`, `L115.B.3`).
//!
//! Exposes [`AudioEncoder`] (`Conv1d` acoustic stem + Conformer self-attention + linear token projector),
//! [`AudioMelFrontend`] (log-Mel spectrogram extraction), and multi-container audio decoders.

use flm_ops::kernels::elementwise::{gelu_slice_cpu, softmax_inplace_cpu, vec_dot_f32_cpu};

pub use super::{
    audio_mel::{
        AudioEncoderProjector, AudioError, AudioMelFrontend, HANN_SCALE, MIN_MEL_ENERGY, TWO_PI,
        dim_u32_audio, usize_to_f32,
    },
    audio_resampler::*,
    audio_resampler_containers::decode_flac_to_16khz_mono,
};

pub(super) const AUDIO_POS_ENC_THETA: f32 = 10_000.0;
pub(super) const AUDIO_POS_ENC_SCALE: f32 = 0.05;
const GELU_HALF: f32 = 0.5;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC_COEFF: f32 = 0.044_715;

fn gelu(x: f32) -> f32 {
    GELU_HALF * x * (1.0 + (GELU_SQRT_2_OVER_PI * (x + GELU_CUBIC_COEFF * x * x * x)).tanh())
}

/// 1D Convolutional layer used in the acoustic stem of [`AudioEncoder`] (`L93.A.1`).
#[derive(Debug, Clone)]
pub struct AudioConv1dLayer {
    /// Input channel count (`n_mels` = 80 for conv1, `d_model` for conv2).
    pub in_channels: usize,
    /// Output channel count (`d_model`).
    pub out_channels: usize,
    /// Convolution kernel width (typically `3`).
    pub kernel_size: usize,
    /// Temporal stride (`1` for conv1, `2` for conv2).
    pub stride: usize,
    /// Zero-padding on each side (`1`).
    pub padding: usize,
    /// Flattened weights `[out_channels, in_channels, kernel_size]`.
    pub weights: Vec<f32>,
    /// Bias vector `[out_channels]`.
    pub bias: Vec<f32>,
}

impl AudioConv1dLayer {
    /// Applies 1D convolution followed by GELU activation over `[num_frames, in_channels]`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if dimensions or buffer lengths mismatch.
    pub fn forward(
        &self,
        input: &[f32],
        num_frames: usize,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        if [
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
        ]
        .contains(&0)
        {
            return Err(AudioError::InvalidParameter);
        }
        if input.len() != num_frames * self.in_channels {
            return Err(AudioError::DimensionMismatch {
                expected: num_frames * self.in_channels,
                got: input.len(),
            });
        }
        let padded_len = num_frames + 2 * self.padding;
        if padded_len < self.kernel_size {
            return Err(AudioError::InvalidFrameCount);
        }
        let out_frames = (padded_len - self.kernel_size).div_euclid(self.stride) + 1;
        let mut out = vec![0.0_f32; out_frames * self.out_channels];
        for t_out in 0..out_frames {
            let t_start = t_out * self.stride;
            let dst_row = out
                .get_mut(t_out * self.out_channels..(t_out + 1) * self.out_channels)
                .ok_or(AudioError::BufferOutOfBounds)?;
            for (oc, dst_val) in dst_row.iter_mut().enumerate() {
                let mut acc = match self.bias.get(oc) {
                    Some(&b) => b,
                    None => 0.0,
                };
                let w_oc_base = oc * self.in_channels * self.kernel_size;
                for ic in 0..self.in_channels {
                    let w_off = w_oc_base + ic * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let padded_t = t_start + k;
                        if padded_t >= self.padding && padded_t < self.padding + num_frames {
                            let src_idx = (padded_t - self.padding) * self.in_channels + ic;
                            let x = *input.get(src_idx).ok_or(AudioError::BufferOutOfBounds)?;
                            let w = *self
                                .weights
                                .get(w_off + k)
                                .ok_or(AudioError::BufferOutOfBounds)?;
                            acc += x * w;
                        }
                    }
                }
                *dst_val = gelu(acc);
            }
        }
        Ok((out, out_frames))
    }
}

/// Multi-head self-attention + Conformer depthwise `Conv1d` + feed-forward transformer encoder layer (`L93.A.1`, `L115.B.3`).
#[derive(Debug, Clone)]
pub struct AudioTransformerLayer {
    /// Hidden dimension (`d_model`).
    pub d_model: usize,
    /// Attention projection weights `[d_model, d_model]`.
    pub attn_weights: Vec<f32>,
    /// Feed-forward residual weights `[d_model, d_model]`.
    pub ffn_weights: Vec<f32>,
    /// Number of attention heads (`num_heads >= 1`).
    pub num_heads: usize,
    /// Optional explicit key projection `[d_model, d_model]`.
    pub k_proj: Option<Vec<f32>>,
    /// Optional explicit value projection `[d_model, d_model]`.
    pub v_proj: Option<Vec<f32>>,
    /// Optional explicit output projection `[d_model, d_model]`.
    pub o_proj: Option<Vec<f32>>,
    /// Optional Conformer depthwise 1D convolution kernel `[d_model, conv_kernel_size]`.
    pub conformer_depthwise_conv: Option<Vec<f32>>,
}

/// Configuration and projection weights for constructing a multi-head [`AudioTransformerLayer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiHeadAudioLayerConfig {
    /// Hidden state width.
    pub d_model: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Query projection weights `[d_model, d_model]`.
    pub q_proj: Vec<f32>,
    /// Key projection weights `[d_model, d_model]`.
    pub k_proj: Vec<f32>,
    /// Value projection weights `[d_model, d_model]`.
    pub v_proj: Vec<f32>,
    /// Output projection weights `[d_model, d_model]`.
    pub o_proj: Vec<f32>,
    /// Pointwise FFN projection weights `[d_model, d_model]`.
    pub ffn_weights: Vec<f32>,
    /// Optional Conformer depthwise 1D convolution kernel `[d_model, conv_kernel_size]`.
    pub conformer_depthwise_conv: Option<Vec<f32>>,
}

impl AudioTransformerLayer {
    /// Constructs a full multi-head Whisper/Conformer [`AudioTransformerLayer`] (`L115.B.3`).
    #[must_use]
    pub fn new_multi_head(config: MultiHeadAudioLayerConfig) -> Self {
        Self {
            d_model: config.d_model,
            attn_weights: config.q_proj,
            ffn_weights: config.ffn_weights,
            num_heads: config.num_heads.max(1),
            k_proj: Some(config.k_proj),
            v_proj: Some(config.v_proj),
            o_proj: Some(config.o_proj),
            conformer_depthwise_conv: config.conformer_depthwise_conv,
        }
    }

    /// Runs multi-head self-attention + optional Conformer depthwise `Conv1d` + GELU FFN across `[num_frames, d_model]`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if dimensions mismatch.
    pub fn forward(&self, hidden: &[f32], num_frames: usize) -> Result<Vec<f32>, AudioError> {
        if hidden.len() != num_frames * self.d_model {
            return Err(AudioError::DimensionMismatch {
                expected: num_frames * self.d_model,
                got: hidden.len(),
            });
        }
        if let (Some(k_w), Some(v_w), Some(o_w)) = (&self.k_proj, &self.v_proj, &self.o_proj) {
            let heads = self.num_heads.max(1);
            let head_dim = self.d_model.div_euclid(heads).max(1);
            let scale = 1.0_f32 / usize_to_f32(head_dim)?.sqrt();
            let d_model_f = usize_to_f32(self.d_model)?.max(1.0);
            let (mut q, mut k, mut v) = (
                vec![0.0_f32; num_frames * self.d_model],
                vec![0.0_f32; num_frames * self.d_model],
                vec![0.0_f32; num_frames * self.d_model],
            );
            let mut biased_row = vec![0.0_f32; self.d_model];
            for t in 0..num_frames {
                let t_f = usize_to_f32(t)?;
                let row = hidden
                    .get(t * self.d_model..(t + 1) * self.d_model)
                    .ok_or(AudioError::BufferOutOfBounds)?;
                for (c, (dst, &r)) in biased_row.iter_mut().zip(row.iter()).enumerate() {
                    let pos_enc = (t_f / AUDIO_POS_ENC_THETA.powf(usize_to_f32(c)? / d_model_f))
                        .sin()
                        * AUDIO_POS_ENC_SCALE;
                    *dst = r + pos_enc;
                }
                for d in 0..self.d_model {
                    let (base, idx) = (d * self.d_model, t * self.d_model + d);
                    *q.get_mut(idx).ok_or(AudioError::BufferOutOfBounds)? =
                        dot_row_simd(&biased_row, &self.attn_weights, base);
                    *k.get_mut(idx).ok_or(AudioError::BufferOutOfBounds)? =
                        dot_row_simd(&biased_row, k_w, base);
                    *v.get_mut(idx).ok_or(AudioError::BufferOutOfBounds)? =
                        dot_row_simd(&biased_row, v_w, base);
                }
            }
            let mut out = hidden.to_vec();
            let mut scores = vec![0.0_f32; num_frames];
            let mut gelu_row = vec![0.0_f32; self.d_model];
            for t in 0..num_frames {
                let mut ctx = vec![0.0_f32; self.d_model];
                for h in 0..heads {
                    let h_off = h * head_dim;
                    let q_h = q
                        .get(t * self.d_model + h_off..t * self.d_model + h_off + head_dim)
                        .ok_or(AudioError::BufferOutOfBounds)?;
                    for (j, score_slot) in scores.iter_mut().enumerate() {
                        let k_h = k
                            .get(j * self.d_model + h_off..j * self.d_model + h_off + head_dim)
                            .ok_or(AudioError::BufferOutOfBounds)?;
                        *score_slot = vec_dot_f32_cpu(q_h, k_h) * scale;
                    }
                    softmax_inplace_cpu(&mut scores);
                    let ctx_h = ctx
                        .get_mut(h_off..h_off + head_dim)
                        .ok_or(AudioError::BufferOutOfBounds)?;
                    for (j, &prob) in scores.iter().enumerate() {
                        let v_h = v
                            .get(j * self.d_model + h_off..j * self.d_model + h_off + head_dim)
                            .ok_or(AudioError::BufferOutOfBounds)?;
                        for (ctx_elem, &v_elem) in ctx_h.iter_mut().zip(v_h) {
                            *ctx_elem += prob * v_elem;
                        }
                    }
                }
                self.accumulate_conformer_frame(
                    hidden,
                    &ctx,
                    o_w,
                    (t, num_frames),
                    &mut gelu_row,
                    &mut out,
                )?;
            }
            return Ok(out);
        }

        let mut out = hidden.to_vec();
        let mut gelu_row = vec![0.0_f32; self.d_model];
        for (row, dst) in hidden
            .chunks_exact(self.d_model)
            .zip(out.chunks_exact_mut(self.d_model))
            .take(num_frames)
        {
            gelu_slice_cpu(&mut gelu_row, row);
            for (d, dst_elem) in dst.iter_mut().enumerate() {
                let span = d * self.d_model..(d + 1) * self.d_model;
                let w_row = self
                    .attn_weights
                    .get(span.clone())
                    .ok_or(AudioError::BufferOutOfBounds)?;
                let ffn_row = self
                    .ffn_weights
                    .get(span)
                    .ok_or(AudioError::BufferOutOfBounds)?;
                let proj = vec_dot_f32_cpu(row, w_row);
                let ffn = vec_dot_f32_cpu(&gelu_row, ffn_row);
                let residual = *row.get(d).ok_or(AudioError::BufferOutOfBounds)?;
                *dst_elem = residual + proj + ffn;
            }
        }
        Ok(out)
    }

    fn accumulate_conformer_frame(
        &self,
        hidden: &[f32],
        ctx: &[f32],
        o_w: &[f32],
        (t, num_frames): (usize, usize),
        gelu_row: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), AudioError> {
        let h_row = hidden
            .get(t * self.d_model..(t + 1) * self.d_model)
            .ok_or(AudioError::BufferOutOfBounds)?;
        gelu_slice_cpu(gelu_row, h_row);
        for d in 0..self.d_model {
            let base = d * self.d_model;
            let mut attn_o = dot_row_simd(ctx, o_w, base);
            let ffn_o = dot_row_simd(gelu_row, &self.ffn_weights, base);
            if let Some(ref dw_conv) = self.conformer_depthwise_conv {
                let k_len = dw_conv.len().div_euclid(self.d_model.max(1)).max(1);
                let half_k = k_len.div_euclid(2);
                let mut conv_acc = 0.0_f32;
                for ki in 0..k_len {
                    let src_t = (t + ki)
                        .saturating_sub(half_k)
                        .min(num_frames.saturating_sub(1));
                    let h_src = *hidden
                        .get(src_t * self.d_model + d)
                        .ok_or(AudioError::BufferOutOfBounds)?;
                    let w_k = match dw_conv.get(d * k_len + ki) {
                        Some(&w) => w,
                        None => 0.0,
                    };
                    conv_acc += h_src * w_k;
                }
                attn_o += gelu(conv_acc);
            }
            let out_slot = out
                .get_mut(t * self.d_model + d)
                .ok_or(AudioError::BufferOutOfBounds)?;
            *out_slot += attn_o + ffn_o;
        }
        Ok(())
    }
}

#[inline]
fn dot_row_simd(row: &[f32], weights: &[f32], base: usize) -> f32 {
    let w_slice = match weights.get(base..base.saturating_add(row.len())) {
        Some(s) => s,
        None => &[],
    };
    vec_dot_f32_cpu(row, w_slice)
}

/// Complete `AudioEncoder` (`Conv1d` stem + transformer layers + LLM token projector) (`L93.A.1`).
#[derive(Debug)]
pub struct AudioEncoder {
    /// First `Conv1d` stem layer (`stride = 1`, `80 -> d_model`).
    pub conv1: AudioConv1dLayer,
    /// Second `Conv1d` stem layer (`stride = 2`, `d_model -> d_model`).
    pub conv2: AudioConv1dLayer,
    /// Stack of transformer encoder blocks.
    pub layers: Vec<AudioTransformerLayer>,
    /// Output linear projector mapping `d_model` into the LLM `hidden_size`.
    pub projector: AudioEncoderProjector,
}

impl AudioEncoder {
    /// Encodes an 80-bin log-Mel spectrogram `[num_mel_frames, 80]` into continuous
    /// `<|audio_pad|>` embeddings `[num_audio_tokens, hidden_size]`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any stem, transformer, or projection stage fails.
    pub fn forward_mel(
        &self,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let (h1, f1) = self.conv1.forward(mel_frames, num_mel_frames)?;
        let (mut h2, f2) = self.conv2.forward(&h1, f1)?;
        for layer in &self.layers {
            h2 = layer.forward(&h2, f2)?;
        }
        let projected = self.projector.project(&h2)?;
        let num_tokens = projected
            .len()
            .checked_div(self.projector.hidden_size)
            .ok_or(AudioError::InvalidParameter)?;
        Ok((projected, num_tokens))
    }

    /// Computes log-Mel spectrogram frames on the GPU via [`AudioMelFrontend::process_gpu`] and encodes
    /// them through the `AudioEncoder` stem, transformer stack, and projector on GPU (`L115.B.3`, `L172.D.1`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if GPU STFT+Mel extraction or encoder forward fails.
    pub fn forward_pcm_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        frontend: &AudioMelFrontend,
        pcm: &[f32],
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let mel = frontend.process_gpu(registry, pcm)?;
        let num_mel_frames = mel
            .len()
            .checked_div(frontend.n_mels)
            .ok_or(AudioError::InvalidParameter)?;
        self.forward_mel_gpu(registry, &mel, num_mel_frames)
    }
}

/// Extracts and decodes WAV, `FLAC`, `OGG`, or `MP3` audio bytes into `16,000 Hz` mono `f32` samples (`L127.A.1`).
///
/// # Errors
/// Returns [`AudioError`] if the container header is malformed or empty.
pub fn extract_wav_pcm_f32(raw_bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    decode_audio_to_16khz_mono_f32(raw_bytes)
}

/// Parses WAV (`fmt ` + `data`), `FLAC`, `OGG`, and `MP3` containers, downmixes to mono, and resamples
/// to `16,000 Hz` in place using [`AudioSincResamplerScratch`] (`L152.E.5`).
///
/// # Errors
/// Returns [`AudioError`] if the audio container is malformed.
pub fn decode_audio_to_16khz_mono_f32_in_place<'a>(
    raw_bytes: &[u8],
    scratch: &'a mut AudioSincResamplerScratch,
) -> Result<&'a [f32], AudioError> {
    if raw_bytes.starts_with(b"fLaC") {
        let decoded = decode_flac_to_16khz_mono(raw_bytes)?;
        let out_pcm = scratch.output_pcm_mut();
        out_pcm.clear();
        out_pcm.extend_from_slice(&decoded);
        return Ok(scratch.output_pcm());
    }
    if raw_bytes.starts_with(b"OggS") {
        let decoded = crate::model::multimodal::decode_ogg_to_16khz_mono(raw_bytes)?;
        let out_pcm = scratch.output_pcm_mut();
        out_pcm.clear();
        out_pcm.extend_from_slice(&decoded);
        return Ok(scratch.output_pcm());
    }
    if raw_bytes.starts_with(b"ID3")
        || (raw_bytes.len() >= 4
            && raw_bytes.first() == Some(&0xFF)
            && raw_bytes.get(1).is_some_and(|b| (b & 0xE0) == 0xE0))
    {
        let decoded = crate::model::multimodal::decode_mp3_to_16khz_mono(raw_bytes)?;
        let out_pcm = scratch.output_pcm_mut();
        out_pcm.clear();
        out_pcm.extend_from_slice(&decoded);
        return Ok(scratch.output_pcm());
    }

    if raw_bytes.len() >= 12
        && raw_bytes.get(0..4) == Some(b"RIFF")
        && raw_bytes.get(8..12) == Some(b"WAVE")
    {
        let (mut pos, mut audio_format, mut num_channels, mut sample_rate, mut bps) =
            (12usize, 1u16, 1u16, TARGET_AUDIO_SAMPLE_RATE_HZ, 16u16);
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= raw_bytes.len() {
            let chunk_id = raw_bytes
                .get(pos..pos + 4)
                .ok_or(AudioError::BufferOutOfBounds)?;
            let b = raw_bytes
                .get(pos + 4..pos + 8)
                .and_then(<[u8]>::first_chunk::<4>)
                .ok_or(AudioError::BufferOutOfBounds)?;
            let chunk_size = u32::from_le_bytes(*b) as usize;
            let body_end = (pos + 8).saturating_add(chunk_size).min(raw_bytes.len());
            let body = raw_bytes
                .get(pos + 8..body_end)
                .ok_or(AudioError::BufferOutOfBounds)?;
            if chunk_id == b"fmt " && body.len() >= 16 {
                if let Some(
                    &[
                        af0,
                        af1,
                        ch0,
                        ch1,
                        sr0,
                        sr1,
                        sr2,
                        sr3,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        bp0,
                        bp1,
                    ],
                ) = body.first_chunk::<16>()
                {
                    audio_format = u16::from_le_bytes([af0, af1]);
                    num_channels = u16::from_le_bytes([ch0, ch1]).max(1);
                    sample_rate = u32::from_le_bytes([sr0, sr1, sr2, sr3]).max(1);
                    bps = u16::from_le_bytes([bp0, bp1]);
                }
                if audio_format == 0xFFFE
                    && let Some(ext) = body.get(24..26).and_then(<[u8]>::first_chunk::<2>)
                {
                    audio_format = u16::from_le_bytes(*ext);
                }
            } else if chunk_id == b"data" {
                data_slice = Some(body);
                break;
            }
            pos = body_end + (chunk_size & 1);
        }

        let payload = data_slice.ok_or(AudioError::InvalidParameter)?;
        let ch = usize::from(num_channels);
        let bytes_per_sample = usize::from(bps >> 3).max(1);
        let frame_stride = bytes_per_sample * ch;
        let mono = scratch.mono_scratch_mut();
        mono.clear();
        for frame in payload.chunks_exact(frame_stride) {
            let mut acc = 0.0_f64;
            for c in 0..ch {
                let s = frame
                    .get(c * bytes_per_sample..(c + 1) * bytes_per_sample)
                    .ok_or(AudioError::BufferOutOfBounds)?;
                acc += match (audio_format, bps) {
                    (3, 32) => match s.first_chunk::<4>() {
                        Some(b) => f64::from(f32::from_le_bytes(*b)),
                        None => 0.0,
                    },
                    (3, 64) => match s.first_chunk::<8>() {
                        Some(b) => f64::from_le_bytes(*b),
                        None => 0.0,
                    },
                    (_, 32) => match s.first_chunk::<4>() {
                        Some(b) => f64::from(i32::from_le_bytes(*b)) / 2_147_483_648.0,
                        None => 0.0,
                    },
                    (_, 24) => match s.first_chunk::<3>() {
                        Some(&[b0, b1, b2]) => {
                            f64::from(i32::from_le_bytes([0, b0, b1, b2]) >> 8) / 8_388_608.0
                        }
                        None => 0.0,
                    },
                    (_, 8) => match s.first().copied() {
                        Some(b) => (f64::from(b) - 128.0) / 128.0,
                        None => 0.0,
                    },
                    _ => match s.first_chunk::<2>() {
                        Some(b) => f64::from(i16::from_le_bytes(*b)) / 32768.0,
                        None => 0.0,
                    },
                };
            }
            let ch_f = f64::from(num_channels);
            let mean_amp = (acc / ch_f).clamp(-1.0, 1.0);
            let sample_f32 = flm_common::sampling::f64_to_f32_lossy(mean_amp, 0.0_f32);
            mono.push(sample_f32);
        }
        return Ok(scratch.resample_mono_scratch_in_place(sample_rate));
    }

    if raw_bytes.is_empty()
        || !raw_bytes.len().is_multiple_of(2)
        || raw_bytes.starts_with(b"RIFF")
        || raw_bytes.starts_with(b"\x1A\x45\xDF\xA3")
        || raw_bytes.get(4..8) == Some(b"ftyp")
    {
        return Err(AudioError::InvalidParameter);
    }

    let out_pcm = scratch.output_pcm_mut();
    out_pcm.clear();
    for chunk in raw_bytes.as_chunks::<2>().0 {
        if let Some(&[b0, b1]) = chunk.first_chunk::<2>() {
            out_pcm.push(f32::from(i16::from_le_bytes([b0, b1])) / 32768.0);
        }
    }
    Ok(scratch.output_pcm())
}

/// Parses WAV (`fmt ` + `data`), `FLAC`, `OGG`, and `MP3` containers, downmixes to mono, and resamples
/// to `16,000 Hz` via [`resample_sinc_to_16khz_in_place`] (`L115.B.3`, `L127.A.1`, `L152.E.5`).
///
/// # Errors
/// Returns [`AudioError`] if the audio container is malformed.
pub fn decode_audio_to_16khz_mono_f32(raw_bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    std::thread_local! {
        static AUDIO_RESAMPLER_SCRATCH: std::cell::RefCell<AudioSincResamplerScratch> =
            std::cell::RefCell::new(AudioSincResamplerScratch::new());
    }
    AUDIO_RESAMPLER_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let resampled = decode_audio_to_16khz_mono_f32_in_place(raw_bytes, &mut scratch)?;
            Ok(resampled.to_vec())
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                "AUDIO_RESAMPLER_SCRATCH re-entrantly borrowed; allocating transient scratch"
            );
            let mut fallback = AudioSincResamplerScratch::new();
            let resampled = decode_audio_to_16khz_mono_f32_in_place(raw_bytes, &mut fallback)?;
            Ok(resampled.to_vec())
        }
    })
}

/// Quantizes audio container bytes (`WAV`, `FLAC`, `OGG`, `MP3`, or `PCM16`) into discrete codec token IDs.
///
/// # Errors
/// Returns [`AudioError`] if the audio container is malformed.
pub fn encode_audio_bytes_to_discrete_tokens(
    raw_bytes: &[u8],
    vocab_size: usize,
    max_tokens: usize,
) -> Result<Vec<u32>, AudioError> {
    let pcm = decode_audio_to_16khz_mono_f32(raw_bytes)?;
    let codec = AudioSpeechDecoder::new_24khz(vocab_size.max(64), 8, 480);
    Ok(codec.encode_pcm_to_tokens(&pcm, max_tokens.max(1)))
}

pub(crate) mod encoder_gpu;
pub use encoder_gpu::encode_mel_tensor_with_registry;
pub(crate) mod gpu;
#[cfg(test)]
mod tests;
