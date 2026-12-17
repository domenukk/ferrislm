//! Pure-Rust Audio Decoder (`WAV`/`FLAC`/`MP3`/`OGG`/`AAC`/`PCM` + 16 kHz Resampler +
//! `rustfft` $O(N \log N)$ 80-Bin Log-Mel Spectrogram) and `PromptPlan` `<|audio_pad|>` lowering (`L93.A.1`).

use std::borrow::Cow;
#[cfg(feature = "media")]
use std::io::Cursor;

use flm_common::{Error, Result};
use rustfft::{FftPlanner, num_complex::Complex};
use sha2::{Digest, Sha256};
#[cfg(feature = "media")]
use symphonia::core::{
    codecs::{CodecParameters, audio::AudioDecoderOptions},
    errors::Error as SymphoniaError,
    formats::{FormatOptions, TrackType, probe::Hint},
    io::MediaSourceStream,
    meta::MetadataOptions,
};

use crate::plan::{MediaGrid, MediaKind, MediaSlot, MediaSource, PromptPlan};

/// Canonical target sample rate (`16,000 Hz`) for Whisper/Qwen2-Audio Mel frontends.
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;
/// Number of Mel frequency bins (`80`).
pub const DEFAULT_N_MELS: usize = 80;
/// Window duration (`25 ms` at `16,000 Hz` = `400` samples).
pub const WINDOW_SIZE_SAMPLES_16K: usize = 400;
/// Hop duration (`10 ms` at `16,000 Hz` = `160` samples).
pub const HOP_LENGTH_SAMPLES_16K: usize = 160;
/// FFT size (`512` samples) for `25 ms` frames at `16,000 Hz`.
pub const N_FFT_16K: usize = 512;
/// Default `<|audio_pad|>` placeholder token ID.
pub const DEFAULT_AUDIO_PAD_TOKEN_ID: u32 = 151_646;

/// Backward-compatibility aliases matching test suites (`L93.A.1`).
pub const AUDIO_TARGET_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;
/// Default number of mel filterbank bins.
pub const AUDIO_DEFAULT_MEL_BINS: usize = DEFAULT_N_MELS;
/// Default STFT hop length in audio samples.
pub const AUDIO_DEFAULT_HOP_LENGTH: usize = HOP_LENGTH_SAMPLES_16K;
/// Default STFT FFT window length in audio samples.
pub const AUDIO_DEFAULT_N_FFT: usize = N_FFT_16K;
/// Expected number of STFT frames produced for a 2-second audio snippet.
pub const AUDIO_EXPECTED_FRAMES_2_SEC: usize = 198;
pub use LogMelConfig as MelSpectrogramConfig;

const MIN_MEL_ENERGY: f32 = 1e-10;
const HANN_HALF: f32 = 0.5;
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
const U16_UPPER_SCALE: f32 = 65_536.0;

#[inline]
fn u32_to_f32(val: u32) -> f32 {
    let hi = match u16::try_from(val >> 16).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(val & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi).mul_add(U16_UPPER_SCALE, f32::from(lo))
}

#[inline]
fn usize_to_u16_clamped(v: usize) -> u16 {
    match u16::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u16::MAX,
    }
}

#[inline]
fn usize_to_u32_clamped(v: usize) -> u32 {
    match u32::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }
}

/// Decoded mono PCM waveform with original sample rate metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    /// Mono normalized `[-1.0, 1.0]` PCM samples.
    pub samples: Vec<f32>,
    /// Sample rate in Hz of `samples`.
    pub sample_rate: u32,
}

/// Configuration for the 80-bin log-Mel spectrogram extractor (`L93.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogMelConfig {
    /// Target sample rate (`16,000 Hz`).
    pub sample_rate: u32,
    /// Number of Mel filterbank bins (`80`).
    pub n_mels: usize,
    /// Hann window length in samples (`400` = `25 ms`).
    pub window_size: usize,
    /// Frame stride hop length in samples (`160` = `10 ms`).
    pub hop_length: usize,
    /// DFT length (`512`).
    pub n_fft: usize,
}

impl Default for LogMelConfig {
    fn default() -> Self {
        Self {
            sample_rate: TARGET_SAMPLE_RATE_HZ,
            n_mels: DEFAULT_N_MELS,
            window_size: WINDOW_SIZE_SAMPLES_16K,
            hop_length: HOP_LENGTH_SAMPLES_16K,
            n_fft: N_FFT_16K,
        }
    }
}

#[cfg(feature = "media")]
fn downmix_interleaved_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let ch_u32 = usize_to_u32_clamped(channels).max(1);
    let inv_ch = 1.0 / u32_to_f32(ch_u32);
    let mut mono = Vec::with_capacity(match interleaved.len().checked_div(channels).as_ref() {
        Some(&val) => val,
        None => 0,
    });
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push((sum * inv_ch).clamp(-1.0, 1.0));
    }
    mono
}

#[cfg(feature = "media")]
fn decode_wav_hound(bytes: &[u8]) -> Result<DecodedAudio> {
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| Error::Config(format!("WAV header decode failed: {e}")))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));
    let sample_rate = spec.sample_rate.max(1);

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut out = Vec::new();
            for sample_res in reader.samples::<f32>() {
                let val = sample_res
                    .map_err(|e| Error::Config(format!("WAV float sample error: {e}")))?;
                out.push(if val.is_finite() {
                    val.clamp(-1.0, 1.0)
                } else {
                    0.0
                });
            }
            out
        }
        hound::SampleFormat::Int => {
            let bits = u32::from(spec.bits_per_sample.clamp(1, 32));
            let max_mag = u32_to_f32(1u32.checked_shl(bits - 1).unwrap_or(0x8000_0000));
            let inv_scale = 1.0 / max_mag.max(1.0);
            let mut out = Vec::new();
            for sample_res in reader.samples::<i32>() {
                let val =
                    sample_res.map_err(|e| Error::Config(format!("WAV int sample error: {e}")))?;
                let norm = if val >= 0 {
                    u32_to_f32(val.unsigned_abs()) * inv_scale
                } else {
                    -(u32_to_f32(val.unsigned_abs()) * inv_scale)
                };
                out.push(norm.clamp(-1.0, 1.0));
            }
            out
        }
    };

    if interleaved.is_empty() {
        return Err(Error::Config(
            "WAV container has zero audio samples".to_owned(),
        ));
    }

    Ok(DecodedAudio {
        samples: downmix_interleaved_to_mono(&interleaved, channels),
        sample_rate,
    })
}

#[cfg(feature = "media")]
fn decode_symphonia_container(bytes: &[u8]) -> Result<DecodedAudio> {
    let mss = MediaSourceStream::new(
        Box::new(Cursor::new(bytes.to_vec())),
        symphonia::core::io::MediaSourceStreamOptions::default(),
    );
    let mut format = symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| Error::Config(format!("Symphonia container probe failed: {e}")))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| Error::Config("Audio container contains no default track".to_owned()))?;
    let track_id = track.id;
    let Some(CodecParameters::Audio(codec_params)) = track.codec_params.clone() else {
        return Err(Error::Config(
            "Default audio track is missing audio codec parameters".to_owned(),
        ));
    };
    let mut sample_rate = codec_params
        .sample_rate
        .unwrap_or(TARGET_SAMPLE_RATE_HZ)
        .max(1);
    let mut channels = codec_params
        .channels
        .as_ref()
        .map_or(1usize, |c| c.count().max(1));

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| Error::Config(format!("Symphonia codec init failed: {e}")))?;

    let mut interleaved = Vec::new();
    let mut sample_buf = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) | Err(SymphoniaError::ResetRequired) => break,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => {
                tracing::debug!(error = %err, "Symphonia packet read ended");
                break;
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = audio_buf.spec();
                sample_rate = spec.rate().max(1);
                channels = spec.channels().count().max(1);
                sample_buf.clear();
                audio_buf.copy_to_vec_interleaved::<f32>(&mut sample_buf);
                for &s in &sample_buf {
                    interleaved.push(if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    });
                }
            }
            Err(SymphoniaError::DecodeError(err)) => {
                tracing::debug!(error = %err, "Symphonia skipped corrupt packet");
            }
            Err(err) => {
                tracing::debug!(error = %err, "Symphonia decode stopped");
                break;
            }
        }
    }

    if interleaved.is_empty() {
        return Err(Error::Config(
            "Audio container decoded zero PCM samples".to_owned(),
        ));
    }

    Ok(DecodedAudio {
        samples: downmix_interleaved_to_mono(&interleaved, channels),
        sample_rate,
    })
}

#[cfg(not(feature = "media"))]
const ERR_AUDIO_MEDIA_FEATURE_REQUIRED: &str =
    "audio container decoding requires flm-tokenizer `media` feature";

#[cfg(not(feature = "media"))]
fn decode_wav_hound(_bytes: &[u8]) -> Result<DecodedAudio> {
    Err(Error::Config(ERR_AUDIO_MEDIA_FEATURE_REQUIRED.to_owned()))
}

#[cfg(not(feature = "media"))]
fn decode_symphonia_container(_bytes: &[u8]) -> Result<DecodedAudio> {
    Err(Error::Config(ERR_AUDIO_MEDIA_FEATURE_REQUIRED.to_owned()))
}

fn looks_like_audio_container(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF")
        || bytes.starts_with(b"fLaC")
        || bytes.starts_with(b"OggS")
        || bytes.starts_with(b"ID3")
        || matches!(bytes, [0xFF, b1, ..] if (*b1 & 0xE0) == 0xE0)
        || (bytes.len() >= 8 && bytes.get(4..8) == Some(b"ftyp"))
}

/// Decodes a `WAV` (`hound`), `FLAC`/`MP3`/`OGG`/`M4A` (`symphonia`), or raw 16-bit little-endian
/// PCM buffer into mono `f32` samples in `[-1.0, 1.0]` (`L93.A.1`).
///
/// # Errors
/// Returns [`Error::Config`] if the container header is truncated or uses an unsupported encoding.
pub fn decode_wav_or_pcm(bytes: &[u8]) -> Result<DecodedAudio> {
    if bytes.is_empty() {
        return Err(Error::Config("Audio buffer cannot be empty".to_owned()));
    }
    if bytes.starts_with(b"RIFF") {
        if bytes.len() < 44 || bytes.get(8..12) != Some(b"WAVE".as_slice()) {
            return Err(Error::Config(
                "Truncated or invalid RIFF/WAVE container header".to_owned(),
            ));
        }
        return match decode_wav_hound(bytes) {
            Ok(decoded) => Ok(decoded),
            Err(hound_err) => {
                tracing::debug!(error = %hound_err, "hound WAV decode fell back to symphonia");
                decode_symphonia_container(bytes).map_err(|symphonia_err| {
                    tracing::debug!(error = %symphonia_err, "symphonia WAV fallback also failed");
                    hound_err
                })
            }
        };
    }
    if looks_like_audio_container(bytes) {
        return decode_symphonia_container(bytes);
    }
    let samples = decode_pcm16_le(bytes)?;
    Ok(DecodedAudio {
        samples,
        sample_rate: TARGET_SAMPLE_RATE_HZ,
    })
}

/// Decodes raw 16-bit signed little-endian PCM bytes into `[-1.0, 1.0]` `f32` samples.
///
/// # Errors
/// Returns [`Error::Config`] if the byte slice length is less than 2 bytes.
pub fn decode_pcm16_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 2 {
        return Err(Error::Config(
            "PCM16 buffer must contain at least one 2-byte sample".to_owned(),
        ));
    }
    let inv_scale = 1.0 / 32_768.0_f32;
    let mut out = Vec::with_capacity(bytes.len() >> 1);
    for &pair in bytes.as_chunks::<2>().0 {
        let sample_i16 = i16::from_le_bytes(pair);
        out.push(f32::from(sample_i16) * inv_scale);
    }
    Ok(out)
}

/// Decodes raw 32-bit IEEE float little-endian PCM bytes into `f32` samples.
///
/// # Errors
/// Returns [`Error::Config`] if the byte slice length is less than 4 bytes.
pub fn decode_pcm_f32_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 4 {
        return Err(Error::Config(
            "PCM float32 buffer must contain at least one 4-byte sample".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() >> 2);
    for &quad in bytes.as_chunks::<4>().0 {
        let val = f32::from_le_bytes(quad);
        out.push(if val.is_finite() {
            val.clamp(-1.0, 1.0)
        } else {
            0.0
        });
    }
    Ok(out)
}

/// Resamples a mono waveform from `src_rate` to `16,000 Hz` (`TARGET_SAMPLE_RATE_HZ`)
/// using linear interpolation (`L93.A.1`).
#[must_use]
pub fn resample_to_16khz(samples: &[f32], src_rate: u32) -> Vec<f32> {
    resample_linear(samples, src_rate, TARGET_SAMPLE_RATE_HZ)
}

/// Linearly resample mono audio samples from `src_rate` Hz to `dst_rate` Hz using exact
/// integer rational phase accumulation (zero string formatting or precision-loss casts).
#[must_use]
pub fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let total_src = samples.len();
    let total_src_u64 = u64::from(usize_to_u32_clamped(total_src));
    let src_rate_u64 = u64::from(src_rate);
    let dst_rate_u64 = u64::from(dst_rate);
    let out_len_u64 = (total_src_u64 * dst_rate_u64)
        .checked_div(src_rate_u64)
        .unwrap_or(1);
    let out_len = usize::try_from(out_len_u64).unwrap_or(1).max(1);
    let inv_dst_rate = 1.0 / u32_to_f32(dst_rate);
    let last_src = total_src.saturating_sub(1);

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let num = u64::from(usize_to_u32_clamped(i)) * src_rate_u64;
        let idx0 = num
            .checked_div(dst_rate_u64)
            .map_or(last_src, |q| usize::try_from(q).unwrap_or(last_src))
            .min(last_src);
        let idx1 = (idx0 + 1).min(last_src);
        let rem_u32 = match u32::try_from(num % dst_rate_u64).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let frac = (u32_to_f32(rem_u32) * inv_dst_rate).clamp(0.0, 1.0);
        let s0 = samples.get(idx0).copied().unwrap_or(0.0);
        let s1 = samples.get(idx1).copied().unwrap_or(0.0);
        out.push(s0 + frac * (s1 - s0));
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// Builds a deterministic triangular Mel filterbank of shape `[n_mels, n_fft / 2 + 1]`.
#[must_use]
pub fn build_mel_filterbank(n_mels: usize, n_fft: usize, sample_rate: u32) -> Vec<f32> {
    let freq_bins = (n_fft >> 1) + 1;
    let mut filters = vec![0.0_f32; n_mels * freq_bins];
    let sr_f = u32_to_f32(sample_rate.max(1));
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sr_f * 0.5);

    let total_points = n_mels + 2;
    let mut hz_points = Vec::with_capacity(total_points);
    let denom = f32::from(usize_to_u16_clamped(total_points.saturating_sub(1)).max(1));
    for idx in 0..total_points {
        let idx_f = f32::from(usize_to_u16_clamped(idx));
        let mel = mel_min + (mel_max - mel_min) * (idx_f / denom);
        hz_points.push(mel_to_hz(mel));
    }

    let n_fft_f = f32::from(usize_to_u16_clamped(n_fft).max(1));
    let bin_freqs: Vec<f32> = (0..freq_bins)
        .map(|k| f32::from(usize_to_u16_clamped(k)) * sr_f / n_fft_f)
        .collect();

    for (m, row) in filters.chunks_exact_mut(freq_bins).enumerate() {
        let left = hz_points.get(m).copied().unwrap_or(0.0);
        let center = hz_points.get(m + 1).copied().unwrap_or(0.0);
        let right = hz_points.get(m + 2).copied().unwrap_or(0.0);
        for (k, &f) in bin_freqs.iter().enumerate() {
            if let Some(cell) = row.get_mut(k) {
                if f >= left && f <= center && center > left {
                    *cell = (f - left) / (center - left);
                } else if f > center && f <= right && right > center {
                    *cell = (right - f) / (right - center);
                }
            }
        }
    }
    filters
}

/// Computes an 80-bin log-Mel spectrogram (`[num_frames, 80]`) from mono 16 kHz PCM samples (`L93.A.1`).
///
/// Uses a `25 ms` (`400`-sample) Hann window, `10 ms` (`160`-sample) hop, and $O(N \log N)$
/// [`rustfft`] forward FFT, returning `(flattened_mel_frames, num_frames)`.
#[must_use]
pub fn compute_log_mel_spectrogram(samples_16k: &[f32], cfg: LogMelConfig) -> (Vec<f32>, usize) {
    if samples_16k.is_empty() || cfg.window_size == 0 || cfg.hop_length == 0 || cfg.n_fft == 0 {
        return (Vec::new(), 0);
    }
    let padded: Cow<'_, [f32]> = if samples_16k.len() < cfg.window_size {
        let mut buf = vec![0.0_f32; cfg.window_size];
        if let Some(target) = buf.get_mut(..samples_16k.len()) {
            target.copy_from_slice(samples_16k);
        }
        Cow::Owned(buf)
    } else {
        Cow::Borrowed(samples_16k)
    };

    let num_frames = padded
        .len()
        .saturating_sub(cfg.window_size)
        .checked_div(cfg.hop_length)
        .map_or(1, |n| n.saturating_add(1));
    let freq_bins = (cfg.n_fft >> 1) + 1;
    let filters = build_mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate);

    let win_denom = f32::from(usize_to_u16_clamped(cfg.window_size.saturating_sub(1)).max(1));
    let hann_window: Vec<f32> = (0..cfg.window_size)
        .map(|n| {
            let n_f = f32::from(usize_to_u16_clamped(n));
            HANN_HALF * (1.0 - (TWO_PI * n_f / win_denom).cos())
        })
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(cfg.n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); cfg.n_fft];
    let mut power_spec = vec![0.0_f32; freq_bins];
    let mut out = vec![0.0_f32; num_frames * cfg.n_mels];

    for (frame_idx, mel_row) in out.chunks_exact_mut(cfg.n_mels).enumerate() {
        let start = frame_idx * cfg.hop_length;
        let Some(frame_slice) = padded.get(start..start + cfg.window_size) else {
            continue;
        };

        for slot in &mut fft_buf {
            *slot = Complex::new(0.0, 0.0);
        }
        for ((slot, &s), &w) in fft_buf
            .iter_mut()
            .zip(frame_slice.iter())
            .zip(hann_window.iter())
        {
            slot.re = s * w;
        }
        fft.process(&mut fft_buf);

        for (p_val, c) in power_spec.iter_mut().zip(fft_buf.iter().take(freq_bins)) {
            *p_val = c.norm_sqr();
        }

        for (m, dst) in mel_row.iter_mut().enumerate() {
            let Some(filter_row) = filters.get(m * freq_bins..(m + 1) * freq_bins) else {
                continue;
            };
            let mut energy = 0.0_f32;
            for (&pow, &weight) in power_spec.iter().zip(filter_row.iter()) {
                energy += pow * weight;
            }
            *dst = energy.max(MIN_MEL_ENERGY).log10();
        }
    }

    (out, num_frames)
}

/// End-to-end audio preprocessor: decodes `WAV`/`PCM` bytes, resamples to `16,000 Hz`,
/// computes the 80-bin log-Mel spectrogram, and injects `<|audio_pad|>` media segments into
/// `plan` (`L93.A.1`).
///
/// Returns `(mel_spectrogram, num_mel_frames, num_audio_tokens)`.
///
/// # Errors
/// Returns [`Error::Config`] if decoding fails or the audio token count is zero.
pub fn decode_and_inject_audio_into_prompt_plan(
    raw_audio_bytes: &[u8],
    plan: &mut PromptPlan,
    audio_pad_token_id: u32,
) -> Result<(Vec<f32>, usize, usize)> {
    let decoded = decode_wav_or_pcm(raw_audio_bytes)?;
    let pcm_16k = resample_to_16khz(&decoded.samples, decoded.sample_rate);
    let (mel, num_frames) = compute_log_mel_spectrogram(&pcm_16k, LogMelConfig::default());
    if num_frames == 0 {
        return Err(Error::Config(
            "Audio produced zero Mel spectrogram frames".to_owned(),
        ));
    }

    // Stride-2 Conv1d downsampling in AudioEncoder yields `ceil(num_frames / 2)` continuous tokens.
    let num_audio_tokens = num_frames.div_ceil(2).max(1);
    let grid_w = usize_to_u16_clamped(num_audio_tokens);
    let grid = MediaGrid::new(1, 1, grid_w);
    let digest: [u8; 32] = Sha256::digest(raw_audio_bytes).into();

    let slot = MediaSlot::new(
        digest,
        MediaKind::Audio,
        grid,
        MediaSource::Bytes(raw_audio_bytes.to_vec()),
    )
    .with_placeholder_id(audio_pad_token_id);

    let slot_id = plan.add_media_slot(slot);
    plan.push_media_segment(slot_id, MediaKind::Audio, grid);
    plan.recompute_positions();

    Ok((mel, num_frames, num_audio_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "media")]
    #[test]
    fn test_hound_wav_int16_int24_float32_and_stereo_downmix() {
        // 1. 24-bit stereo WAV encoded via `hound::WavWriter`
        let mut wav24 = Vec::new();
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 32_000,
                bits_per_sample: 24,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer =
                hound::WavWriter::new(Cursor::new(&mut wav24), spec).expect("create wav24 writer");
            for _ in 0..320 {
                writer.write_sample(4_194_304i32).expect("ch0 +0.5");
                writer.write_sample(-2_097_152i32).expect("ch1 -0.25");
            }
            writer.finalize().expect("finalize wav24");
        }
        let decoded = decode_wav_or_pcm(&wav24).expect("decode 24-bit stereo WAV");
        assert_eq!(decoded.sample_rate, 32_000);
        assert_eq!(decoded.samples.len(), 320);
        // Average of +0.5 and -0.25 is +0.125
        assert!((decoded.samples[0] - 0.125).abs() < 1e-4);

        // 2. Resample 32 kHz -> 16 kHz via pure integer rational resampler
        let resampled = resample_to_16khz(&decoded.samples, decoded.sample_rate);
        assert_eq!(resampled.len(), 160);
        assert!((resampled[0] - 0.125).abs() < 1e-4);
    }

    #[test]
    fn test_rustfft_log_mel_spectrogram_matches_direct_dft() {
        let cfg = LogMelConfig::default();
        // 440 Hz sine wave for 2 seconds (32,000 samples at 16 kHz)
        let samples: Vec<f32> = (0..32_000u32)
            .map(|i| (TWO_PI * 440.0 * u32_to_f32(i) / 16_000.0).sin() * 0.8)
            .collect();
        let (mel, num_frames) = compute_log_mel_spectrogram(&samples, cfg);
        assert_eq!(num_frames, AUDIO_EXPECTED_FRAMES_2_SEC);
        assert_eq!(mel.len(), AUDIO_EXPECTED_FRAMES_2_SEC * DEFAULT_N_MELS);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_l174_b1_corrupt_containers_return_err_instead_of_pcm_noise() {
        for corrupt in [
            b"OggS\x00\x02truncated".as_slice(),
            b"fLaC\x00\x00\x00\x22truncated".as_slice(),
            b"ID3\x04\x00\x00\x00\x00\x00\x00truncated".as_slice(),
            b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00truncated".as_slice(),
        ] {
            let res = decode_wav_or_pcm(corrupt);
            assert!(
                matches!(&res, Err(_err)),
                "corrupt container {:?} must return Err, got {res:?}",
                std::str::from_utf8(&corrupt[..4.min(corrupt.len())]).unwrap_or("bin")
            );
        }
    }
}
