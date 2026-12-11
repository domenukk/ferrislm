//! Speech synthesis routing, bounded frame/input validation, linear playback-speed resampling,
//! and WAV/PCM wire serialization for `POST /v1/audio/speech` (`L115.C.4`, `L167.A.2`, `L173`, `L207.D`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use axum::{
    http,
    response::{IntoResponse, Response},
};
use flm_runtime::prefix_cache::io::flm_model;

use crate::{
    api::audio::{AudioSpeechRequest, RiffWavPcm16Header},
    state::AppState,
};

/// Maximum allowed input text character count on `/v1/audio/speech` (`8,192`).
pub const MAX_SPEECH_INPUT_CHARS: usize = 8_192;
/// Maximum allowed neural codec / RVQ frames per `/v1/audio/speech` request (`1,500`).
pub const MAX_SPEECH_RVQ_FRAMES: usize = 1_500;
/// Minimum allowed speech playback speed multiplier (`0.25x`).
pub const MIN_SPEECH_SPEED: f32 = 0.25;
/// Maximum allowed speech playback speed multiplier (`4.0x`).
pub const MAX_SPEECH_SPEED: f32 = 4.0;

pub(crate) const ERROR_CODE_SPEECH_LIMIT_EXCEEDED: &str = "speech_limit_exceeded";
pub(crate) const ERROR_CODE_UNSUPPORTED_AUDIO_FORMAT: &str = "unsupported_audio_format";

const MODEL_LIQUID_CODEC: &str = "liquid-codec";
const MODEL_LFM3_OMNI: &str = "lfm3-omni";
const MODEL_LFM3_AUDIO: &str = "lfm3-audio";
const MODEL_LFM3_OMNI_REPO: &str = "liquidai/lfm3-omni-2b";
const MODEL_LFM3_AUDIO_REPO: &str = "liquidai/lfm3-audio-2b";
const MODEL_QWEN3_TTS: &str = "qwen3-tts";
const MODEL_QWEN3_TTS_REPO: &str = "qwen/qwen3-tts-12hz-1.7b-customvoice";

const CONTENT_TYPE_WAV: &str = "audio/wav";
const CONTENT_TYPE_PCM: &str = "audio/pcm";
const FORMAT_WAV: &str = "wav";
const FORMAT_PCM: &str = "pcm";

/// Supported output audio container/stream formats for `POST /v1/audio/speech`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpeechOutputFormat {
    /// 44-byte RIFF/WAVE header + 16-bit signed little-endian mono PCM (`audio/wav`).
    Wav,
    /// Raw 16-bit signed little-endian mono PCM bytes without header (`audio/pcm`).
    Pcm,
}

impl SpeechOutputFormat {
    pub(crate) fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(Self::Wav),
            Some(fmt) if fmt.eq_ignore_ascii_case(FORMAT_WAV) => Ok(Self::Wav),
            Some(fmt) if fmt.eq_ignore_ascii_case(FORMAT_PCM) => Ok(Self::Pcm),
            Some(other) => Err(format!(
                "Unsupported response_format '{other}' for /v1/audio/speech (expected 'wav' or 'pcm')"
            )),
        }
    }
}

/// Typed speech synthesis failure distinguishing `422` client workload limits from `500` backend failures.
#[derive(Debug, Clone)]
pub(crate) enum SpeechSynthesisError {
    FrameLimitExceeded(String),
    BackendFailure(String),
}

fn unit_signal_to_pcm16_le(signal: f32) -> i16 {
    flm_model::quantize_pcm16_scaled(signal, 14_000.0).to_le()
}

fn f32_pcm_to_le_i16(pcm_f32: &[f32]) -> Vec<i16> {
    pcm_f32
        .iter()
        .copied()
        .map(unit_signal_to_pcm16_le)
        .collect()
}

fn usize_to_f64_lossless_u32(val: usize) -> f64 {
    u32::try_from(val).map_or_else(
        |err| {
            tracing::trace!(error = %err, "clamping usize to u32::MAX for f64 resampling");
            f64::from(u32::MAX)
        },
        f64::from,
    )
}

fn nonneg_f64_to_usize(val: f64, max_bound: usize) -> usize {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let clamped = val.min(usize_to_f64_lossless_u32(max_bound));
    let mut lo = 0usize;
    let mut hi = max_bound;
    while lo < hi {
        let mid = lo.saturating_add(hi.saturating_sub(lo).div_ceil(2));
        if usize_to_f64_lossless_u32(mid) <= clamped {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    lo
}

/// Linearly resample a mono `f32` PCM buffer by `1.0 / speed` so `speed = 2.0` halves duration
/// and `speed = 0.5` doubles duration.
#[must_use]
pub(crate) fn resample_pcm_linear_for_speed(pcm: &[f32], speed: f32) -> Vec<f32> {
    if pcm.is_empty() || !speed.is_finite() || speed <= 0.0 || (speed - 1.0).abs() <= f32::EPSILON {
        return pcm.to_vec();
    }
    let src_len = pcm.len();
    let max_out_len = src_len.saturating_mul(4).max(1);
    let target_f = (usize_to_f64_lossless_u32(src_len) / f64::from(speed)).round();
    let target_len = nonneg_f64_to_usize(target_f, max_out_len).max(1);
    let max_src_idx = src_len.saturating_sub(1);
    let speed_f64 = f64::from(speed);

    let mut out = Vec::with_capacity(target_len);
    for dst_idx in 0..target_len {
        let src_pos = usize_to_f64_lossless_u32(dst_idx) * speed_f64;
        let lo = nonneg_f64_to_usize(src_pos.floor(), max_src_idx);
        let hi = lo.saturating_add(1).min(max_src_idx);
        let frac = flm_common::sampling::f64_to_f32_lossy(
            (src_pos - usize_to_f64_lossless_u32(lo)).clamp(0.0, 1.0),
            0.0,
        );
        let s0 = pcm.get(lo).copied().unwrap_or(0.0);
        let s1 = pcm.get(hi).copied().unwrap_or(s0);
        out.push(frac.mul_add(s1 - s0, s0));
    }
    out
}

pub(crate) fn is_liquid_codec_model_name(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.eq_ignore_ascii_case(MODEL_LIQUID_CODEC)
        || trimmed.eq_ignore_ascii_case(MODEL_LFM3_OMNI)
        || trimmed.eq_ignore_ascii_case(MODEL_LFM3_AUDIO)
        || trimmed.eq_ignore_ascii_case(MODEL_LFM3_OMNI_REPO)
        || trimmed.eq_ignore_ascii_case(MODEL_LFM3_AUDIO_REPO)
}

pub(crate) fn is_qwen3_tts_model_name(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.eq_ignore_ascii_case(MODEL_QWEN3_TTS)
        || trimmed.eq_ignore_ascii_case(MODEL_QWEN3_TTS_REPO)
}

pub(crate) fn is_supported_tts_model_name(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("tts-1")
        || trimmed.eq_ignore_ascii_case("tts-1-hd")
        || trimmed.eq_ignore_ascii_case("gpt-4o-mini-tts")
        || trimmed.eq_ignore_ascii_case("pocket-tts")
        || trimmed.eq_ignore_ascii_case("flm-audio")
        || trimmed.eq_ignore_ascii_case("kyutai/pocket-tts")
        || is_liquid_codec_model_name(trimmed)
        || is_qwen3_tts_model_name(trimmed)
}

fn validate_frame_count(frames_len: usize) -> Result<(), SpeechSynthesisError> {
    if frames_len > MAX_SPEECH_RVQ_FRAMES {
        return Err(SpeechSynthesisError::FrameLimitExceeded(format!(
            "Speech synthesis frame count ({frames_len}) exceeds maximum {MAX_SPEECH_RVQ_FRAMES}"
        )));
    }
    Ok(())
}

fn build_rvq_frames_for_speech(
    state: &AppState,
    vocoder: &flm_engine::AudioSpeechDecoder,
    rvq_tokens: Option<&[Vec<u32>]>,
    input: &str,
) -> Vec<Vec<u32>> {
    let num_q = vocoder.rvq_codebooks.len().max(1);
    if let Some(frames) = rvq_tokens {
        let non_empty: Vec<Vec<u32>> = frames.iter().filter(|f| !f.is_empty()).cloned().collect();
        if !non_empty.is_empty() {
            return non_empty;
        }
    }
    let discrete_tokens = flm_engine::parse_discrete_audio_tokens(input);
    if !discrete_tokens.is_empty() {
        return discrete_tokens.chunks(num_q).map(<[u32]>::to_vec).collect();
    }
    let encoded_tokens = state.backend.encode(input, false).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "speech input encode fallback");
        input.bytes().map(u32::from).collect()
    });
    encoded_tokens
        .into_iter()
        .map(|tok| {
            (0..num_q)
                .map(|q_idx| {
                    let q_u32 = u32::try_from(q_idx).unwrap_or_else(|err| {
                        tracing::trace!(error = %err, "q_idx u32 overflow");
                        0
                    });
                    tok.wrapping_add(q_u32)
                })
                .collect()
        })
        .collect()
}

fn resolve_speech_tokens(state: &AppState, trimmed_input: &str) -> Vec<u32> {
    let discrete = flm_audio::parse_discrete_audio_tokens(trimmed_input);
    if !discrete.is_empty() {
        return discrete;
    }
    state
        .backend
        .encode(trimmed_input, false)
        .unwrap_or_else(|err| {
            tracing::debug!(error = %err, "speech input encode fallback");
            trimmed_input.bytes().map(u32::from).collect()
        })
}

fn finish_pcm(sample_rate_hz: u32, pcm_f32: &[f32], speed: f32) -> (u32, Vec<i16>) {
    let resampled = resample_pcm_linear_for_speed(pcm_f32, speed);
    (sample_rate_hz.max(1), f32_pcm_to_le_i16(&resampled))
}

fn synthesize_via_liquid(
    state: &AppState,
    liquid: &flm_audio::LiquidCodecDecoder,
    payload: &AudioSpeechRequest,
    trimmed_input: &str,
    speed: f32,
) -> Result<(u32, Vec<i16>), SpeechSynthesisError> {
    let frames = match payload.rvq_tokens.as_deref() {
        Some(explicit) if explicit.iter().any(|f| !f.is_empty()) => explicit.to_vec(),
        _ => crate::api::chat_multimodal_out::build_liquid_codec_frames_from_tokens(
            &resolve_speech_tokens(state, trimmed_input),
            liquid.config().n_q,
        ),
    };
    validate_frame_count(frames.len())?;
    let pcm = liquid.decode_frames_to_pcm(&frames).map_err(|err| {
        SpeechSynthesisError::BackendFailure(format!("LiquidCodecDecoder failed: {err}"))
    })?;
    Ok(finish_pcm(liquid.config().sample_rate_hz, &pcm, speed))
}

fn synthesize_via_qwen3_tts(
    state: &AppState,
    qwen3: &flm_audio::Qwen3TtsCodecDecoder,
    payload: &AudioSpeechRequest,
    trimmed_input: &str,
    speed: f32,
) -> Result<(u32, Vec<i16>), SpeechSynthesisError> {
    let frames = match payload.rvq_tokens.as_deref() {
        Some(explicit) if explicit.iter().any(|f| !f.is_empty()) => explicit.to_vec(),
        _ => crate::api::chat_multimodal_out::build_qwen3_tts_frames_from_tokens_with_vocab(
            &resolve_speech_tokens(state, trimmed_input),
            qwen3.config().num_quantizers,
            qwen3.config().semantic_codebook_size,
            qwen3.config().acoustic_codebook_size,
        ),
    };
    validate_frame_count(frames.len())?;
    let pcm = qwen3.decode_frames_to_pcm(&frames).map_err(|err| {
        SpeechSynthesisError::BackendFailure(format!("Qwen3TtsCodecDecoder failed: {err}"))
    })?;
    Ok(finish_pcm(qwen3.config().sample_rate_hz, &pcm, speed))
}

pub(crate) fn synthesize_speech_blocking(
    state: &AppState,
    mounted_vocoder: Option<&flm_engine::AudioSpeechDecoder>,
    payload: &AudioSpeechRequest,
    wants_liquid: bool,
    wants_qwen3_tts: bool,
) -> Result<Option<(u32, Vec<i16>)>, SpeechSynthesisError> {
    let trimmed_input = payload.input.trim();
    let speed = payload.speed.unwrap_or(1.0);

    if wants_liquid {
        let Some(ref liquid) = state.liquid_codec_decoder else {
            return Ok(None);
        };
        return synthesize_via_liquid(state, liquid, payload, trimmed_input, speed).map(Some);
    }
    if wants_qwen3_tts {
        let Some(ref qwen3) = state.qwen3_tts_decoder else {
            return Ok(None);
        };
        return synthesize_via_qwen3_tts(state, qwen3, payload, trimmed_input, speed).map(Some);
    }
    if let Some(vocoder) = mounted_vocoder {
        let rvq_frames = build_rvq_frames_for_speech(
            state,
            vocoder,
            payload.rvq_tokens.as_deref(),
            trimmed_input,
        );
        validate_frame_count(rvq_frames.len())?;
        let pcm_f32 = vocoder.synthesize_rvq_tokens(&rvq_frames);
        return Ok(Some(finish_pcm(vocoder.sample_rate_hz, &pcm_f32, speed)));
    }
    if let Some(ref pocket) = state.pocket_tts_model {
        let pcm_f32 = pocket.synthesize(trimmed_input, &payload.voice);
        return Ok(Some(finish_pcm(pocket.sample_rate_hz(), &pcm_f32, speed)));
    }
    if let Some(ref liquid) = state.liquid_codec_decoder {
        return synthesize_via_liquid(state, liquid, payload, trimmed_input, speed).map(Some);
    }
    if let Some(ref qwen3) = state.qwen3_tts_decoder {
        return synthesize_via_qwen3_tts(state, qwen3, payload, trimmed_input, speed).map(Some);
    }
    Ok(
        flm_model::PocketTtsModel::global_or_load_default().map(|pocket_tts| {
            let pcm_f32 = pocket_tts.synthesize(trimmed_input, &payload.voice);
            finish_pcm(pocket_tts.sample_rate_hz(), &pcm_f32, speed)
        }),
    )
}

pub(crate) fn build_speech_http_response(
    sample_rate: u32,
    samples: &[i16],
    format: SpeechOutputFormat,
) -> Response {
    match format {
        SpeechOutputFormat::Pcm => {
            let raw_pcm = bytemuck::cast_slice::<i16, u8>(samples).to_vec();
            let mut resp = raw_pcm.into_response();
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static(CONTENT_TYPE_PCM),
            );
            resp
        }
        SpeechOutputFormat::Wav => {
            let num_samples = samples.len();
            let data_bytes = u32::try_from(num_samples.saturating_mul(2)).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "wav data_bytes overflow");
                480
            });
            let riff_size = 36u32.saturating_add(data_bytes);
            let header = RiffWavPcm16Header {
                riff_magic: *b"RIFF",
                riff_size_le: riff_size.to_le(),
                wave_fmt_magic: *b"WAVEfmt ",
                fmt_chunk_size_le: 16u32.to_le(),
                audio_format_le: 1u16.to_le(),
                num_channels_le: 1u16.to_le(),
                sample_rate_le: sample_rate.to_le(),
                byte_rate_le: (sample_rate.saturating_mul(2)).to_le(),
                block_align_le: 2u16.to_le(),
                bits_per_sample_le: 16u16.to_le(),
                data_magic: *b"data",
                data_bytes_le: data_bytes.to_le(),
            };
            let mut wav = Vec::with_capacity(size_of::<RiffWavPcm16Header>() + num_samples * 2);
            wav.extend_from_slice(bytemuck::bytes_of(&header));
            wav.extend_from_slice(bytemuck::cast_slice::<i16, u8>(samples));
            let mut resp = wav.into_response();
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static(CONTENT_TYPE_WAV),
            );
            resp
        }
    }
}
