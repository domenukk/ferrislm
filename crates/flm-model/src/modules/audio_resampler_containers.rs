//! Container audio decoding (`Ogg`, `MP3`, `FLAC`, `WAV`, `AAC`) via `symphonia` and
//! re-exported discrete audio token span helpers from [`flm_audio::rvq_codec`].

pub use flm_audio::rvq_codec::{
    DISCRETE_AUDIO_BOS_TAG, DISCRETE_AUDIO_EOS_TAG, format_discrete_audio_tokens,
    parse_discrete_audio_tokens,
};

#[cfg(feature = "media")]
use super::audio_resampler::{
    TARGET_AUDIO_SAMPLE_RATE_HZ, resample_sinc_to_16khz, usize_to_f32_lossy,
};

#[cfg(not(feature = "media"))]
const ERR_AUDIO_MEDIA_FEATURE_REQUIRED: &str =
    "container audio decoding requires flm-model `media` feature";

/// Fail-loud stub when `flm-model` is compiled without the `media` feature.
///
/// # Errors
/// Always returns [`super::audio_mel::AudioError::FeatureDisabled`].
#[cfg(not(feature = "media"))]
pub fn decode_symphonia_audio_to_16khz_mono(
    _raw_bytes: &[u8],
    extension_hint: Option<&str>,
) -> Result<Vec<f32>, super::audio_mel::AudioError> {
    tracing::debug!(
        extension_hint,
        "symphonia container audio decoding unavailable because `media` feature is disabled"
    );
    Err(super::audio_mel::AudioError::FeatureDisabled(
        ERR_AUDIO_MEDIA_FEATURE_REQUIRED,
    ))
}

/// Decodes an audio container (`Ogg`, `MP3`, `FLAC`, `WAV`, `AAC`) into `16,000 Hz` mono `f32` via `symphonia` (`L166.B.3`).
///
/// # Errors
/// Returns [`super::audio_mel::AudioError`] if the container is malformed or contains no audio samples.
#[cfg(feature = "media")]
pub fn decode_symphonia_audio_to_16khz_mono(
    raw_bytes: &[u8],
    extension_hint: Option<&str>,
) -> Result<Vec<f32>, super::audio_mel::AudioError> {
    use std::io::Cursor;

    use symphonia::core::{
        codecs::{CodecParameters, audio::AudioDecoderOptions},
        errors::Error as SymphoniaError,
        formats::{FormatOptions, TrackType, probe::Hint},
        io::{MediaSourceStream, MediaSourceStreamOptions},
        meta::MetadataOptions,
    };

    use super::audio_mel::AudioError;

    if raw_bytes.is_empty() {
        return Err(AudioError::InvalidParameter);
    }
    let mss = MediaSourceStream::new(
        Box::new(Cursor::new(raw_bytes.to_vec())),
        MediaSourceStreamOptions::default(),
    );
    let mut hint = Hint::new();
    if let Some(ext) = extension_hint {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|err| {
            tracing::debug!(error = %err, "symphonia container probe failed");
            AudioError::InvalidParameter
        })?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or(AudioError::InvalidParameter)?;
    let track_id = track.id;
    let Some(CodecParameters::Audio(codec_params)) = track.codec_params.clone() else {
        return Err(AudioError::InvalidParameter);
    };
    let mut sample_rate = codec_params
        .sample_rate
        .unwrap_or(TARGET_AUDIO_SAMPLE_RATE_HZ)
        .max(1);

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|err| {
            tracing::debug!(error = %err, "symphonia codec decoder init failed");
            AudioError::InvalidParameter
        })?;

    let mut mono_samples = Vec::new();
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
                tracing::debug!(error = %err, "symphonia packet stream ended");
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
                let channels = spec.channels().count().max(1);
                sample_buf.clear();
                audio_buf.copy_to_vec_interleaved::<f32>(&mut sample_buf);
                let inv_ch = 1.0_f32 / usize_to_f32_lossy(channels);
                for frame in sample_buf.chunks_exact(channels) {
                    let sum: f32 = frame.iter().copied().filter(|s| s.is_finite()).sum();
                    mono_samples.push((sum * inv_ch).clamp(-1.0_f32, 1.0_f32));
                }
            }
            Err(SymphoniaError::DecodeError(err)) => {
                tracing::debug!(error = %err, "symphonia skipped corrupt packet");
            }
            Err(err) => {
                tracing::debug!(error = %err, "symphonia decode stopped");
                break;
            }
        }
    }
    if mono_samples.is_empty() {
        return Err(AudioError::InvalidParameter);
    }
    Ok(resample_sinc_to_16khz(&mono_samples, sample_rate))
}

const EXT_FLAC: &str = "flac";
const EXT_OGG: &str = "ogg";
const EXT_MP3: &str = "mp3";
const FLAC_MAGIC: &[u8; 4] = b"fLaC";
const OGG_MAGIC: &[u8; 4] = b"OggS";

/// Decodes a `FLAC` (`fLaC`) audio stream into `16,000 Hz` mono `f32` samples via `symphonia`.
///
/// # Errors
/// Returns [`super::audio_mel::AudioError`] if the FLAC stream is invalid or cannot be decoded.
pub fn decode_flac_to_16khz_mono(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, super::audio_mel::AudioError> {
    if !raw_bytes.starts_with(FLAC_MAGIC) {
        return Err(super::audio_mel::AudioError::InvalidParameter);
    }
    decode_symphonia_audio_to_16khz_mono(raw_bytes, Some(EXT_FLAC))
}

/// Decodes an `Ogg` (`OggS`) audio container into `16,000 Hz` mono `f32` samples via `symphonia` (`L166.B.3`).
///
/// # Errors
/// Returns [`super::audio_mel::AudioError`] if the Ogg container is invalid or cannot be decoded.
pub fn decode_ogg_to_16khz_mono(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, super::audio_mel::AudioError> {
    if !raw_bytes.starts_with(OGG_MAGIC) {
        return Err(super::audio_mel::AudioError::InvalidParameter);
    }
    if let Some(flac_pos) = raw_bytes
        .windows(FLAC_MAGIC.len())
        .position(|w| w == FLAC_MAGIC)
        && let Some(flac_tail) = raw_bytes.get(flac_pos..)
    {
        match decode_flac_to_16khz_mono(flac_tail) {
            Ok(decoded) => return Ok(decoded),
            Err(err) => {
                tracing::debug!(error = %err, "Ogg-FLAC fallback probe failed; decoding via symphonia");
            }
        }
    }
    decode_symphonia_audio_to_16khz_mono(raw_bytes, Some(EXT_OGG))
}

/// Decodes an `MP3` (`ID3` or MPEG sync frame) audio container into `16,000 Hz` mono `f32` samples via `symphonia` (`L166.B.3`).
///
/// # Errors
/// Returns [`super::audio_mel::AudioError`] if the MP3 stream is invalid or cannot be decoded.
pub fn decode_mp3_to_16khz_mono(
    raw_bytes: &[u8],
) -> Result<Vec<f32>, super::audio_mel::AudioError> {
    decode_symphonia_audio_to_16khz_mono(raw_bytes, Some(EXT_MP3))
}
