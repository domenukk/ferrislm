//! PCM16 quantization and RIFF/WAVE mono container encoding helpers for [`super::PocketTtsModel`].

use flm_common::{Error, Result};

const PCM16_MAX_AMPLITUDE: f32 = 32_767.0;
const PCM16_CLAMP_LIMIT: f32 = 0.98;
const IEEE754_ROUND_MAGIC: f32 = 12_582_912.0;
const WAV_HEADER_BYTES: usize = 44;
const WAV_RIFF_HEADER_OVERHEAD: u32 = 36;
const WAV_FMT_CHUNK_BYTES: u32 = 16;
const WAV_PCM_FORMAT_TAG: u16 = 1;
const WAV_MONO_CHANNELS: u16 = 1;
const WAV_PCM16_BLOCK_ALIGN: u16 = 2;
const WAV_PCM16_BITS_PER_SAMPLE: u16 = 16;

/// Quantize a normalized `f32` audio sample in `[-1.0, 1.0]` scaled by `max_amplitude` (`<= 32_767.0`)
/// into a 16-bit signed PCM sample in $O(1)$ via IEEE-754 mantissa extraction.
#[inline]
#[must_use]
pub fn quantize_pcm16_scaled(sample: f32, max_amplitude: f32) -> i16 {
    if !sample.is_finite() || !max_amplitude.is_finite() {
        return 0;
    }
    let amp = max_amplitude.clamp(0.0, PCM16_MAX_AMPLITUDE);
    let scaled = (sample.clamp(-PCM16_CLAMP_LIMIT, PCM16_CLAMP_LIMIT) * amp).round();
    let [b0, b1, ..] = (scaled + IEEE754_ROUND_MAGIC).to_bits().to_le_bytes();
    i16::from_le_bytes([b0, b1])
}

/// Quantize a normalized `f32` audio sample to full-scale 16-bit signed PCM (`[-32_112, 32_112]`).
#[inline]
#[must_use]
pub fn quantize_pcm16_sample(sample: f32) -> i16 {
    quantize_pcm16_scaled(sample, PCM16_MAX_AMPLITUDE)
}

/// Encode mono `f32` PCM samples into a 44-byte RIFF/WAVE `PCM16LE` container.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if the PCM payload byte length exceeds `u32::MAX - 36`.
pub fn encode_wav_pcm16_mono(samples: &[f32], sample_rate_hz: u32) -> Result<Vec<u8>> {
    let pcm_bytes_len = samples.len().saturating_mul(size_of::<i16>());
    let data_bytes = u32::try_from(pcm_bytes_len).map_err(|err| {
        Error::InvalidShape(format!("WAV payload exceeds u32 ({pcm_bytes_len}): {err}"))
    })?;
    let riff_size = data_bytes
        .checked_add(WAV_RIFF_HEADER_OVERHEAD)
        .ok_or_else(|| Error::InvalidShape("WAV RIFF chunk size overflows u32".to_owned()))?;
    let mut wav = Vec::with_capacity(pcm_bytes_len.saturating_add(WAV_HEADER_BYTES));
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&WAV_FMT_CHUNK_BYTES.to_le_bytes());
    wav.extend_from_slice(&WAV_PCM_FORMAT_TAG.to_le_bytes());
    wav.extend_from_slice(&WAV_MONO_CHANNELS.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(
        &(sample_rate_hz.saturating_mul(u32::from(WAV_PCM16_BLOCK_ALIGN))).to_le_bytes(),
    );
    wav.extend_from_slice(&WAV_PCM16_BLOCK_ALIGN.to_le_bytes());
    wav.extend_from_slice(&WAV_PCM16_BITS_PER_SAMPLE.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        wav.extend_from_slice(&quantize_pcm16_sample(sample).to_le_bytes());
    }
    Ok(wav)
}
