//! Audio speech and transcription REST endpoints (`/v1/audio/transcriptions` and `/v1/audio/speech`).
//!
//! Implements container-validated audio decoding (`hound` / `symphonia`), acoustic feature analysis,
//! and real neural vocoder / `PocketTtsModel` speech synthesis (`L115.C.4`, `L127.B.1`, `L173`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    Json,
    extract::State,
    http::{self, HeaderMap},
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};

pub use crate::api::audio_speech::{
    MAX_SPEECH_INPUT_CHARS, MAX_SPEECH_RVQ_FRAMES, MAX_SPEECH_SPEED, MIN_SPEECH_SPEED,
};
use crate::{
    api::audio_speech::{
        ERROR_CODE_SPEECH_LIMIT_EXCEEDED, ERROR_CODE_UNSUPPORTED_AUDIO_FORMAT, SpeechOutputFormat,
        SpeechSynthesisError, build_speech_http_response, is_liquid_codec_model_name,
        is_qwen3_tts_model_name, is_supported_tts_model_name, synthesize_speech_blocking,
    },
    error::{ApiError, ErrorDetails, ErrorResponse},
    state::AppState,
};

const DEFAULT_TTS_MODEL: &str = "tts-1";
const DEFAULT_TTS_VOICE: &str = "alloy";
const DEFAULT_STT_MODEL: &str = "whisper-1";
const STT_MODEL_ALIAS_GPT4O_TRANSCRIBE: &str = "gpt-4o-transcribe";
const STT_MODEL_ALIAS_GPT4O_MINI_TRANSCRIBE: &str = "gpt-4o-mini-transcribe";
const STT_DEFAULT_MAX_TOKENS: usize = 128;
const STT_TASK_TRANSCRIBE: &str = "transcribe";
const DEFAULT_PCM_SAMPLE_RATE_HZ: u32 = 16_000;
const ERROR_TYPE_SERVICE_UNAVAILABLE: &str = "service_unavailable";
const ERROR_CODE_TTS_NOT_LOADED: &str = "tts_model_not_loaded";
const ERROR_CODE_UNSUPPORTED_TTS_MODEL: &str = "model_not_supported";
const ERROR_CODE_INVALID_AUDIO_CONTAINER: &str = "invalid_audio_container";
const ERROR_CODE_AUDIO_INPUT_NOT_SUPPORTED: &str = "audio_input_not_supported";
const TAG_THOUGHT_END: &str = "<thought|>";

fn default_tts_model() -> String {
    DEFAULT_TTS_MODEL.to_owned()
}

fn default_tts_voice() -> String {
    DEFAULT_TTS_VOICE.to_owned()
}

/// Strongly-typed `OpenAI`-compatible request payload for `POST /v1/audio/speech` (`L173`).
#[derive(Debug, Clone, Deserialize)]
pub struct AudioSpeechRequest {
    /// Target TTS model identifier (`"tts-1"`, `"tts-1-hd"`, `"gpt-4o-mini-tts"`, `"pocket-tts"`, `"flm-audio"`, `"kyutai/pocket-tts"`).
    #[serde(default = "default_tts_model")]
    pub model: String,
    /// Input text or discrete `<|audio_*|>` token span to synthesize.
    #[serde(default)]
    pub input: String,
    /// Voice preset identifier (`"alloy"`, `"alba"`, `"onyx"`, etc.).
    #[serde(default = "default_tts_voice")]
    pub voice: String,
    /// Optional playback speed multiplier (`0.25..=4.0`).
    #[serde(default)]
    pub speed: Option<f32>,
    /// Optional audio output format (`"wav"`, `"pcm"`).
    #[serde(default)]
    pub response_format: Option<String>,
    /// Optional explicit multi-level RVQ codebook frames for mounted neural vocoders (`L167.A.2`).
    #[serde(default)]
    pub rvq_tokens: Option<Vec<Vec<u32>>>,
}

#[derive(Debug, Deserialize)]
struct AudioTranscriptionJsonRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    audio_base64: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    audio: Option<String>,
}

#[derive(Debug, Serialize)]
struct AudioTranscriptionResponse {
    text: String,
    model: String,
    duration: f64,
    task: &'static str,
}

/// Parsed audio payload and extracted acoustic features for `POST /v1/audio/transcriptions` (`L127.B.1`).
#[derive(Debug, Clone)]
pub struct DecodedAudioTranscriptionInput {
    /// Target model identifier.
    pub model_name: String,
    /// Optional caller-supplied prompt or context hint.
    pub prompt_hint: Option<String>,
    /// Raw decoded audio container or PCM bytes.
    pub audio_bytes: Vec<u8>,
    /// Sample rate in Hz extracted from container header (or 16,000 Hz default).
    pub sample_rate_hz: u32,
    /// Number of decoded mono samples.
    pub sample_count: usize,
    /// Audio duration in seconds.
    pub duration_sec: f64,
    /// Normalized RMS energy in `[0.0, 1.0]`.
    pub rms_energy: f64,
    /// Estimated dominant frequency in Hz from zero-crossing rate.
    pub dominant_freq_hz: f64,
    /// Count of active voiced 20 ms frames.
    pub voiced_frames: usize,
}

/// Finds the starting byte index of a subslice within a byte slice.
#[must_use]
pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_multipart_boundary(content_type: &str, body: &[u8]) -> Option<String> {
    content_type
        .split(';')
        .find_map(|part| {
            let trimmed = part.trim();
            trimmed
                .strip_prefix("boundary=")
                .map(|b| b.trim_matches('"').trim().to_owned())
        })
        .or_else(|| {
            let first_line_end =
                find_subslice(body, b"\r\n").or_else(|| find_subslice(body, b"\n"))?;
            let line = match std::str::from_utf8(body.get(..first_line_end)?) {
                Ok(s) => s,
                Err(err) => {
                    tracing::trace!(error = %err, "multipart boundary line not utf8");
                    return None;
                }
            };
            line.strip_prefix("--").map(|s| s.trim().to_owned())
        })
}

/// Parse multipart/form-data body to extract model, prompt, and audio payload bytes.
#[must_use]
pub fn parse_multipart_audio_body(
    content_type: &str,
    body: &[u8],
) -> (Option<String>, Option<String>, Vec<u8>) {
    let boundary = extract_multipart_boundary(content_type, body);
    let Some(boundary_str) = boundary.filter(|b| !b.is_empty()) else {
        return (None, None, Vec::new());
    };

    let delimiter = format!("--{boundary_str}");
    let delim_bytes = delimiter.as_bytes();
    let mut model_field: Option<String> = None;
    let mut prompt_field: Option<String> = None;
    let mut file_bytes: Vec<u8> = Vec::new();

    let mut cursor = 0usize;
    while let Some(rel_pos) = body
        .get(cursor..)
        .and_then(|s| find_subslice(s, delim_bytes))
    {
        let part_start = cursor + rel_pos + delim_bytes.len();
        let Some(rest) = body.get(part_start..) else {
            break;
        };
        if rest.starts_with(b"--") {
            break;
        }
        let header_start = if rest.starts_with(b"\r\n") {
            part_start + 2
        } else if rest.starts_with(b"\n") {
            part_start + 1
        } else {
            part_start
        };
        let Some(part_slice) = body.get(header_start..) else {
            break;
        };
        let next_delim_rel = find_subslice(part_slice, delim_bytes).unwrap_or(part_slice.len());
        let part_content = part_slice.get(..next_delim_rel).unwrap_or(part_slice);
        cursor = header_start + next_delim_rel;

        let header_sep = find_subslice(part_content, b"\r\n\r\n")
            .map(|p| (p, p + 4))
            .or_else(|| find_subslice(part_content, b"\n\n").map(|p| (p, p + 2)));
        let Some((hdr_end, body_start)) = header_sep else {
            continue;
        };
        let Some(hdr_bytes) = part_content.get(..hdr_end) else {
            continue;
        };
        let Some(mut payload) = part_content.get(body_start..) else {
            continue;
        };
        let headers_str = String::from_utf8_lossy(hdr_bytes);
        if let Some(stripped) = payload.strip_suffix(b"\r\n") {
            payload = stripped;
        } else if let Some(stripped) = payload.strip_suffix(b"\n") {
            payload = stripped;
        }

        let headers_lower = headers_str.to_ascii_lowercase();
        if headers_lower.contains("name=\"file\"")
            || headers_lower.contains("name=\"audio\"")
            || headers_lower.contains("filename=")
        {
            file_bytes = payload.to_vec();
        } else if headers_lower.contains("name=\"model\"") {
            let val = String::from_utf8_lossy(payload).trim().to_owned();
            if !val.is_empty() {
                model_field = Some(val);
            }
        } else if headers_lower.contains("name=\"prompt\"") {
            let val = String::from_utf8_lossy(payload).trim().to_owned();
            if !val.is_empty() {
                prompt_field = Some(val);
            }
        }
    }

    (model_field, prompt_field, file_bytes)
}

fn looks_like_encoded_container_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF")
        || bytes.starts_with(b"fLaC")
        || bytes.starts_with(b"OggS")
        || bytes.starts_with(b"ID3")
        || bytes.starts_with(b"\x1A\x45\xDF\xA3")
        || matches!(bytes, [0xFF, b1, ..] if (*b1 & 0xE0) == 0xE0)
        || (bytes.len() >= 8 && bytes.get(4..8) == Some(b"ftyp".as_slice()))
}

fn try_parse_empty_riff_wave_header(bytes: &[u8]) -> Option<u32> {
    if bytes.len() == 44
        && bytes.get(0..4) == Some(b"RIFF".as_slice())
        && bytes.get(8..16) == Some(b"WAVEfmt ".as_slice())
        && bytes.get(36..44) == Some(b"data\0\0\0\0".as_slice())
        && let Some(&[s0, s1, s2, s3]) = bytes.get(24..28)
    {
        let sr = u32::from_le_bytes([s0, s1, s2, s3]);
        if (1_000..=192_000).contains(&sr) {
            return Some(sr);
        }
    }
    None
}

/// Decodes a `WAV` (`hound`), `MP3`/`OGG`/`FLAC`/`M4A` (`symphonia`), or even-byte raw 16 kHz PCM16
/// buffer into `(sample_rate_hz, mono_samples)` (`L173`).
///
/// Strictly validates container headers (`RIFF`/`WAVE`, `OggS`, `fLaC`, `ID3`/MP3 frame sync, `ftyp`,
/// `WebM` `EBML`) so corrupt or unsupported encoded containers fail with an explicit error instead of
/// being silently misinterpreted as raw 16 kHz PCM16 noise.
///
/// # Errors
/// Returns a descriptive error string when the container header is malformed or unsupported.
pub fn decode_wav_or_raw_pcm16(audio_bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if audio_bytes.is_empty() {
        return Err("Audio payload must not be empty".to_owned());
    }
    if let Some(empty_wav_sr) = try_parse_empty_riff_wave_header(audio_bytes) {
        return Ok((empty_wav_sr, Vec::new()));
    }
    if audio_bytes.starts_with(b"RIFF") {
        let decoded = flm_tokenizer::audio::decode_wav_or_pcm(audio_bytes)
            .map_err(|err| format!("Invalid RIFF/WAVE container: {err}"))?;
        return Ok((decoded.sample_rate.max(1), decoded.samples));
    }
    if looks_like_encoded_container_magic(audio_bytes) {
        let mono_16k =
            flm_model::modules::audio::decode_symphonia_audio_to_16khz_mono(audio_bytes, None)
                .map_err(|err| format!("Invalid or unsupported encoded audio container: {err}"))?;
        return Ok((DEFAULT_PCM_SAMPLE_RATE_HZ, mono_16k));
    }
    if !audio_bytes.len().is_multiple_of(2) {
        return Err(
            "Raw PCM16 audio payload must have an even byte length (2 bytes per sample)".to_owned(),
        );
    }
    let samples = flm_tokenizer::audio::decode_pcm16_le(audio_bytes)
        .map_err(|err| format!("Invalid raw PCM16 buffer: {err}"))?;
    Ok((DEFAULT_PCM_SAMPLE_RATE_HZ, samples))
}

fn analyze_mono_samples(
    audio_bytes: &[u8],
    sample_rate_hz: u32,
    samples: &[f32],
    model_name: String,
    prompt_hint: Option<String>,
) -> DecodedAudioTranscriptionInput {
    let sample_count = samples.len();
    let mut sum_sq = 0.0f64;
    let mut zero_crossings = 0usize;
    let mut prev_sample = 0.0f32;
    let frame_len = (sample_rate_hz as usize).div_euclid(50).max(1);
    let mut voiced_frames = 0usize;
    let mut frame_sq = 0.0f64;
    let mut frame_idx = 0usize;

    for &sample in samples {
        let norm = f64::from(sample);
        sum_sq += norm * norm;
        frame_sq += norm * norm;
        frame_idx += 1;

        if (sample >= 0.0 && prev_sample < 0.0) || (sample < 0.0 && prev_sample >= 0.0) {
            zero_crossings += 1;
        }
        prev_sample = sample;
        if frame_idx >= frame_len {
            let frame_idx_f64 =
                u32::try_from(frame_idx).map_or_else(|_err| f64::from(u32::MAX), f64::from);
            if (frame_sq / frame_idx_f64).sqrt() > 0.015 {
                voiced_frames += 1;
            }
            frame_sq = 0.0;
            frame_idx = 0;
        }
    }
    if frame_idx > 0 {
        let frame_idx_f64 =
            u32::try_from(frame_idx).map_or_else(|_err| f64::from(u32::MAX), f64::from);
        if (frame_sq / frame_idx_f64).sqrt() > 0.015 {
            voiced_frames += 1;
        }
    }

    let sample_count_f64 =
        u32::try_from(sample_count).map_or_else(|_err| f64::from(u32::MAX), f64::from);
    let rms_energy = if sample_count > 0 {
        (sum_sq / sample_count_f64).sqrt()
    } else {
        0.0
    };
    let zcr = if sample_count > 1 {
        let zc_f64 =
            u32::try_from(zero_crossings).map_or_else(|_err| f64::from(u32::MAX), f64::from);
        zc_f64 / sample_count_f64
    } else {
        0.0
    };
    let dominant_freq_hz = zcr * f64::from(sample_rate_hz) * 0.5;
    let duration_sec = if sample_count > 0 {
        sample_count_f64 / f64::from(sample_rate_hz.max(1))
    } else {
        0.01
    };

    DecodedAudioTranscriptionInput {
        model_name,
        prompt_hint,
        audio_bytes: audio_bytes.to_vec(),
        sample_rate_hz,
        sample_count,
        duration_sec: duration_sec.max(0.01),
        rms_energy,
        dominant_freq_hz,
        voiced_frames,
    }
}

/// Analyze WAV, encoded container, or raw PCM16 bytes to extract duration, RMS energy, dominant frequency, and voiced frames.
#[must_use]
pub fn analyze_wav_or_pcm_bytes(
    audio_bytes: &[u8],
    model_name: String,
    prompt_hint: Option<String>,
) -> DecodedAudioTranscriptionInput {
    let (sample_rate_hz, samples) = match decode_wav_or_raw_pcm16(audio_bytes) {
        Ok(pair) => pair,
        Err(err) => {
            tracing::debug!(error = %err, "analyze_wav_or_pcm_bytes received unvalidated bytes");
            (DEFAULT_PCM_SAMPLE_RATE_HZ, Vec::new())
        }
    };
    analyze_mono_samples(
        audio_bytes,
        sample_rate_hz,
        &samples,
        model_name,
        prompt_hint,
    )
}

enum SttParseError {
    BadRequest(String),
    InvalidAudio(String),
}

fn parse_audio_transcription_request(
    headers: &HeaderMap,
    body: &[u8],
) -> Result<(String, Option<String>, Vec<u8>), SttParseError> {
    let content_type = headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::trace!(error = %err, "invalid content-type header");
                None
            }
        })
        .unwrap_or("");
    let content_type_lower = content_type.to_ascii_lowercase();
    let is_multipart = content_type_lower.contains("multipart/form-data");
    let is_json = !is_multipart
        && (content_type_lower.contains("application/json") || body.first() == Some(&b'{'));

    if is_json {
        let req = serde_json::from_slice::<AudioTranscriptionJsonRequest>(body).map_err(|err| {
            SttParseError::BadRequest(format!(
                "Invalid JSON payload for /v1/audio/transcriptions: {err}"
            ))
        })?;
        let model = req
            .model
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_STT_MODEL.to_owned());
        let prompt = req
            .prompt
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let Some(b64_str) = req.audio_base64.or(req.file).or(req.audio) else {
            return Err(SttParseError::BadRequest(
                "JSON audio transcription request must include non-empty 'audio_base64', 'file', or 'audio' field".to_owned(),
            ));
        };
        let cleaned_b64 = b64_str
            .split_once(";base64,")
            .map_or(b64_str.as_str(), |(_, tail)| tail)
            .trim();
        let compact: Vec<u8> = cleaned_b64
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        if compact.is_empty() {
            return Err(SttParseError::BadRequest(
                "JSON audio transcription base64 payload must not be empty".to_owned(),
            ));
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&compact)
            .or_else(|pad_err| {
                tracing::trace!(error = %pad_err, "STT padded base64 decode failed; trying unpadded");
                base64::engine::general_purpose::STANDARD_NO_PAD.decode(&compact)
            })
            .map_err(|decode_err| {
                SttParseError::InvalidAudio(format!(
                    "Invalid base64 audio payload in /v1/audio/transcriptions: {decode_err}"
                ))
            })?;
        if decoded.is_empty() {
            return Err(SttParseError::InvalidAudio(
                "Decoded audio transcription payload must not be empty".to_owned(),
            ));
        }
        Ok((model, prompt, decoded))
    } else if is_multipart {
        let (m, p, bytes) = parse_multipart_audio_body(content_type, body);
        if bytes.is_empty() {
            return Err(SttParseError::BadRequest(
                "Multipart audio transcription request must include a non-empty 'file' or 'audio' part".to_owned(),
            ));
        }
        Ok((m.unwrap_or_else(|| DEFAULT_STT_MODEL.to_owned()), p, bytes))
    } else {
        Ok((DEFAULT_STT_MODEL.to_owned(), None, body.to_vec()))
    }
}

fn is_openai_stt_model_alias(model_name: &str) -> bool {
    let trimmed = model_name.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(DEFAULT_STT_MODEL)
        || trimmed.eq_ignore_ascii_case(STT_MODEL_ALIAS_GPT4O_TRANSCRIBE)
        || trimmed.eq_ignore_ascii_case(STT_MODEL_ALIAS_GPT4O_MINI_TRANSCRIBE)
}

async fn resolve_stt_target_backend(
    state: &Arc<AppState>,
    model_name: &str,
) -> Result<Arc<dyn crate::backend::InferenceBackend>, ApiError> {
    let lookup_model =
        (!is_openai_stt_model_alias(model_name)).then(|| model_name.trim().to_owned());
    if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(state);
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(lookup_model.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model STT switch worker failed: {join_err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?
    } else {
        state.resolve_backend_for_model(lookup_model.as_deref())
    }
}

fn backend_explicitly_lacks_audio(
    state: &AppState,
    target_backend: &dyn crate::backend::InferenceBackend,
) -> bool {
    if target_backend.is_mock_backend() {
        return false;
    }
    let hosted = state.backend.hosted_model_entries();
    let target_name = target_backend.model_name();
    if let Some(caps) = hosted
        .iter()
        .find(|entry| entry.id.eq_ignore_ascii_case(target_name))
        .and_then(|entry| entry.capabilities.as_ref())
    {
        return !caps.audio;
    }
    let target_entries = target_backend.hosted_model_entries();
    if let Some(caps) = target_entries
        .iter()
        .find(|entry| entry.id.eq_ignore_ascii_case(target_name))
        .and_then(|entry| entry.capabilities.as_ref())
    {
        return !caps.audio;
    }
    if hosted.len() <= 1
        && let Some(ref rt) = state.runtime
    {
        return !rt.engine().model.has_audio();
    }
    if let Some(cfg) = target_backend.multimodal_config_tokens() {
        return !cfg.has_audio_support();
    }
    false
}

fn build_stt_prompt_and_plan(
    backend: &dyn crate::backend::InferenceBackend,
    analysis: &DecodedAudioTranscriptionInput,
) -> Result<(String, flm_tokenizer::PromptPlan), ApiError> {
    let media_ref = flm_tokenizer::MediaRef::from_bytes(&analysis.audio_bytes);
    let instruction = match analysis.prompt_hint.as_deref() {
        Some(hint) => format!(
            "Transcribe the spoken audio ({} Hz) verbatim. Context: {hint}",
            analysis.sample_rate_hz,
        ),
        None => format!(
            "Transcribe the spoken audio ({} Hz) verbatim.",
            analysis.sample_rate_hz,
        ),
    };
    let messages = [flm_tokenizer::chat_template::ChatMessage::new(
        flm_tokenizer::chat_template::ChatRole::User,
        vec![
            flm_tokenizer::ContentPart::Audio(media_ref),
            flm_tokenizer::ContentPart::Text(instruction),
        ],
    )];
    let template = crate::api::prep::chat_template_for(
        backend,
        flm_tokenizer::chat_template::ThinkingOption::Off,
    )?;
    let rendered_prompt = template.render(&messages, true).map_err(|err| {
        ApiError::internal(
            format!("Audio transcription template render failed: {err}"),
            crate::names::ERROR_TYPE_TEMPLATE,
        )
    })?;
    let inline_audios = [Some(analysis.audio_bytes.clone())];
    let (sentinel_messages, attachments) =
        crate::api::multimodal_plan::substitute_media_parts_with_sentinels(
            &messages,
            &[],
            &inline_audios,
            &[],
        );
    let sentinel_prompt = template.render(&sentinel_messages, true).map_err(|err| {
        ApiError::internal(
            format!("Audio transcription sentinel template render failed: {err}"),
            crate::names::ERROR_TYPE_TEMPLATE,
        )
    })?;
    let prompt_plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend(
        backend,
        &sentinel_prompt,
        &attachments,
    )
    .map_err(|err| {
        ApiError::internal(
            format!("Audio transcription prompt tokenization failed: {err}"),
            crate::names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    Ok((rendered_prompt, prompt_plan))
}

fn strip_stt_thinking_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for closing in [crate::names::TAG_THINK_END, TAG_THOUGHT_END] {
        if let Some(pos) = trimmed.rfind(closing) {
            let tail = trimmed
                .get(pos.saturating_add(closing.len())..)
                .unwrap_or("")
                .trim();
            if !tail.is_empty() {
                return tail;
            }
        }
    }
    trimmed
}

fn typed_status_error_response(
    status: http::StatusCode,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetails {
                message: message.into(),
                r#type: err_type.to_owned(),
                param: None,
                code: code.map(str::to_owned),
            },
        }),
    )
        .into_response()
}

struct SttWorkerOutput {
    backend_out: Result<String, String>,
    streamed_text: String,
    stopped_on_turn_marker: bool,
    turn_close_marker: Option<String>,
    generated_tokens: usize,
    model_name: String,
    duration_sec: f64,
}

enum SttWorkerError {
    InvalidAudio(String),
    Api(ApiError),
}

fn run_stt_blocking_worker(
    state: &AppState,
    target_backend: &dyn crate::backend::InferenceBackend,
    raw_audio_bytes: &[u8],
    model_name: String,
    prompt_hint: Option<String>,
    clamped_max: usize,
) -> Result<SttWorkerOutput, SttWorkerError> {
    let (sample_rate_hz, decoded_samples) =
        decode_wav_or_raw_pcm16(raw_audio_bytes).map_err(SttWorkerError::InvalidAudio)?;
    let analysis = analyze_mono_samples(
        raw_audio_bytes,
        sample_rate_hz,
        &decoded_samples,
        model_name,
        prompt_hint,
    );
    let (stt_prompt, prompt_plan) =
        build_stt_prompt_and_plan(target_backend, &analysis).map_err(SttWorkerError::Api)?;
    let mut gen_cfg = target_backend.default_gen_config();
    gen_cfg.temperature = 0.0;
    gen_cfg.max_new_tokens = Some(clamped_max);
    let turn_close_marker = match target_backend.chat_template_style() {
        Ok(style) => {
            let marker = style.turn_close_marker();
            (!marker.is_empty()).then(|| marker.to_owned())
        }
        Err(err) => {
            tracing::trace!(error = %err, "STT turn close marker unavailable");
            None
        }
    };
    let mut utf8_decoder = crate::detokenize::Utf8ByteDecoder::new();
    let mut streamed_text = String::new();
    let mut generated_tokens = 0usize;
    let mut stopped_on_turn_marker = false;
    let infer_guard = state.acquire_inference_lock();
    let backend_out = target_backend.generate_stream_with_plan(
        &stt_prompt,
        &crate::backend::StreamGenerationOptions {
            prompt_plan: &prompt_plan,
            config: Some(&gen_cfg),
            max_tokens: Some(clamped_max),
            seed: None,
            greedy: true,
            tools: &[],
            tool_choice: None,
            session_id: None,
        },
        &mut |piece: &str, tok_id: u32| {
            if state.is_shutting_down() || tok_id == u32::MAX {
                return Ok(false);
            }
            generated_tokens = generated_tokens.saturating_add(1);
            if let Some(valid) = utf8_decoder.feed_token(piece) {
                streamed_text.push_str(&valid);
                if let Some(ref marker) = turn_close_marker
                    && let Some(pos) = streamed_text.find(marker.as_str())
                {
                    streamed_text.truncate(pos);
                    stopped_on_turn_marker = true;
                    return Ok(false);
                }
            }
            Ok(generated_tokens < clamped_max)
        },
    );
    drop(infer_guard);
    if !stopped_on_turn_marker && let Some(tail) = utf8_decoder.flush() {
        streamed_text.push_str(&tail);
        if let Some(ref marker) = turn_close_marker
            && let Some(pos) = streamed_text.find(marker.as_str())
        {
            streamed_text.truncate(pos);
            stopped_on_turn_marker = true;
        }
    }
    Ok(SttWorkerOutput {
        backend_out,
        streamed_text,
        stopped_on_turn_marker,
        turn_close_marker,
        generated_tokens,
        model_name: analysis.model_name,
        duration_sec: analysis.duration_sec,
    })
}

/// Handle `POST /v1/audio/transcriptions` (`L115.C.4`, `L127.B.1`, `L209.B`).
///
/// # Errors
/// Returns [`ApiError`] if the request payload is empty, model routing fails, or processing fails.
pub async fn handle_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    if body.is_empty() {
        return Err(ApiError::bad_request(
            "Audio transcription body must not be empty",
        ));
    }
    let (model_name, prompt_hint, raw_audio_bytes) =
        match parse_audio_transcription_request(&headers, &body) {
            Ok(parsed) => parsed,
            Err(SttParseError::BadRequest(msg)) => return Err(ApiError::bad_request(msg)),
            Err(SttParseError::InvalidAudio(msg)) => {
                return Ok(typed_status_error_response(
                    http::StatusCode::UNPROCESSABLE_ENTITY,
                    msg,
                    crate::names::ERROR_TYPE_INVALID_REQUEST,
                    Some(ERROR_CODE_INVALID_AUDIO_CONTAINER),
                ));
            }
        };
    let hosted_entries = state.backend.hosted_model_entries();
    let effective_quota_model = if is_openai_stt_model_alias(&model_name) {
        hosted_entries
            .first()
            .map_or_else(|| state.backend.model_name(), |entry| entry.id.as_str())
            .to_owned()
    } else {
        model_name.trim().to_owned()
    };
    let (clamped_max, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        Some(effective_quota_model.as_str()),
        raw_audio_bytes.len().div_ceil(1024).max(1),
        STT_DEFAULT_MAX_TOKENS,
    )?;

    let target_backend = resolve_stt_target_backend(&state, &model_name).await?;
    if backend_explicitly_lacks_audio(&state, target_backend.as_ref()) {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Model '{}' does not support audio input for /v1/audio/transcriptions",
                target_backend.model_name()
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_AUDIO_INPUT_NOT_SUPPORTED),
        ));
    }

    let state_for_stt = Arc::clone(&state);
    let stt_task_out = tokio::task::spawn_blocking(move || {
        run_stt_blocking_worker(
            &state_for_stt,
            target_backend.as_ref(),
            &raw_audio_bytes,
            model_name,
            prompt_hint,
            clamped_max,
        )
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("Audio transcription worker task failed: {join_err}"),
            crate::names::ERROR_TYPE_SERVER,
        )
    })?;
    let stt_out = match stt_task_out {
        Ok(out) => out,
        Err(SttWorkerError::InvalidAudio(err)) => {
            return Ok(typed_status_error_response(
                http::StatusCode::UNPROCESSABLE_ENTITY,
                err,
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_INVALID_AUDIO_CONTAINER),
            ));
        }
        Err(SttWorkerError::Api(api_err)) => return Err(api_err),
    };
    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual((stt_out.generated_tokens.max(1)) as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed audio transcription quota usage"
        );
    }

    let raw_model_text = stt_out
        .backend_out
        .map(|text| {
            if stt_out.stopped_on_turn_marker || text.is_empty() {
                stt_out.streamed_text
            } else if let Some(ref marker) = stt_out.turn_close_marker
                && let Some(pos) = text.find(marker.as_str())
            {
                text.get(..pos).unwrap_or("").to_owned()
            } else {
                text
            }
        })
        .map_err(|err| {
            tracing::warn!(error = %err, "audio stt backend stream error");
            ApiError::internal(
                format!("Audio transcription generation failed: {err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?;
    let cleaned_model_text = strip_stt_thinking_prefix(&raw_model_text);
    if cleaned_model_text.is_empty()
        || cleaned_model_text.starts_with("ack:")
        || cleaned_model_text == "Hello from ferrisLM mock backend!"
        || cleaned_model_text == "Hello from Flm mock backend!"
    {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            "Inference backend did not produce a transcription for the provided audio payload",
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            None,
        ));
    }

    Ok(Json(AudioTranscriptionResponse {
        text: cleaned_model_text.to_owned(),
        model: stt_out.model_name,
        duration: stt_out.duration_sec,
        task: STT_TASK_TRANSCRIBE,
    })
    .into_response())
}

/// Canonical 44-byte RIFF/WAVE PCM16 header (`#[repr(C)]`, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RiffWavPcm16Header {
    /// `"RIFF"` chunk descriptor magic.
    pub riff_magic: [u8; 4],
    /// Total RIFF chunk size (`36 + data_bytes`, little-endian).
    pub riff_size_le: u32,
    /// `"WAVEfmt "` format subchunk identifier.
    pub wave_fmt_magic: [u8; 8],
    /// PCM format chunk size (`16`, little-endian).
    pub fmt_chunk_size_le: u32,
    /// Audio format tag (`1` = Linear PCM, little-endian).
    pub audio_format_le: u16,
    /// Channel count (`1` = mono, little-endian).
    pub num_channels_le: u16,
    /// Sample rate in Hz (`24_000`, little-endian).
    pub sample_rate_le: u32,
    /// Byte rate (`sample_rate * num_channels * 2`, little-endian).
    pub byte_rate_le: u32,
    /// Block alignment (`num_channels * 2`, little-endian).
    pub block_align_le: u16,
    /// Bits per sample (`16`, little-endian).
    pub bits_per_sample_le: u16,
    /// `"data"` subchunk magic.
    pub data_magic: [u8; 4],
    /// Payload size in bytes (`num_samples * 2`, little-endian).
    pub data_bytes_le: u32,
}

/// Handles `POST /v1/audio/speech` (`L115.C.4`, `L167.A.2`, `L173`, `L207.D`).
///
/// Returns a 24 kHz 16-bit mono PCM WAV or raw little-endian PCM stream from a mounted
/// `LiquidCodecDecoder`, `Qwen3TtsCodecDecoder`, `speech_vocoder`, or `PocketTtsModel` checkpoint,
/// or an honest `503` / `422` typed error when unavailable or out of bounds.
///
/// # Errors
/// Returns [`ApiError`] if the payload is missing required fields or quota is exceeded.
pub async fn handle_audio_speech(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(payload): Json<AudioSpeechRequest>,
) -> Result<Response, ApiError> {
    let input = payload.input.trim();
    if input.is_empty() {
        return Err(ApiError::bad_request(
            "Field 'input' is required for /v1/audio/speech",
        ));
    }
    let est_tokens = input.len().div_ceil(4).max(1);
    let (_cap, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        Some(payload.model.as_str()),
        est_tokens,
        0,
    )?;

    let input_chars = input.chars().count();
    if input_chars > MAX_SPEECH_INPUT_CHARS {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Field 'input' length ({input_chars} chars) exceeds maximum {MAX_SPEECH_INPUT_CHARS}"
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_SPEECH_LIMIT_EXCEEDED),
        ));
    }
    if let Some(ref explicit_frames) = payload.rvq_tokens
        && explicit_frames.len() > MAX_SPEECH_RVQ_FRAMES
    {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Field 'rvq_tokens' frame count ({}) exceeds maximum {MAX_SPEECH_RVQ_FRAMES}",
                explicit_frames.len()
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_SPEECH_LIMIT_EXCEEDED),
        ));
    }
    if let Some(speed) = payload.speed
        && (!speed.is_finite() || !(MIN_SPEECH_SPEED..=MAX_SPEECH_SPEED).contains(&speed))
    {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            format!("Field 'speed' must be within [{MIN_SPEECH_SPEED}, {MAX_SPEECH_SPEED}]"),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            None,
        ));
    }
    if !is_supported_tts_model_name(&payload.model) {
        return Ok(typed_status_error_response(
            http::StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Unsupported TTS model '{}'. Expected one of: tts-1, tts-1-hd, gpt-4o-mini-tts, pocket-tts, flm-audio, kyutai/pocket-tts, liquid-codec, lfm3-omni, lfm3-audio, qwen3-tts.",
                payload.model
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_UNSUPPORTED_TTS_MODEL),
        ));
    }
    let output_format = match SpeechOutputFormat::parse(payload.response_format.as_deref()) {
        Ok(fmt) => fmt,
        Err(msg) => {
            return Ok(typed_status_error_response(
                http::StatusCode::UNPROCESSABLE_ENTITY,
                msg,
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_UNSUPPORTED_AUDIO_FORMAT),
            ));
        }
    };

    let mounted_vocoder = state
        .runtime
        .as_ref()
        .and_then(|rt| rt.engine().model.speech_vocoder().cloned());
    let wants_liquid = is_liquid_codec_model_name(&payload.model);
    let wants_qwen3_tts = is_qwen3_tts_model_name(&payload.model);
    let state_for_tts = Arc::clone(&state);
    let tts_res = tokio::task::spawn_blocking(move || {
        synthesize_speech_blocking(
            &state_for_tts,
            mounted_vocoder.as_deref(),
            &payload,
            wants_liquid,
            wants_qwen3_tts,
        )
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("Audio speech synthesis worker task failed: {join_err}"),
            crate::names::ERROR_TYPE_SERVER,
        )
    })?;

    let tts_out = match tts_res {
        Ok(out) => out,
        Err(SpeechSynthesisError::FrameLimitExceeded(msg)) => {
            return Ok(typed_status_error_response(
                http::StatusCode::UNPROCESSABLE_ENTITY,
                msg,
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_SPEECH_LIMIT_EXCEEDED),
            ));
        }
        Err(SpeechSynthesisError::BackendFailure(err)) => {
            return Err(ApiError::internal(err, crate::names::ERROR_TYPE_INFERENCE));
        }
    };

    let Some((sample_rate, samples)) = tts_out else {
        return Ok(typed_status_error_response(
            http::StatusCode::SERVICE_UNAVAILABLE,
            "No TTS checkpoint is loaded. Mount LiquidCodecDecoder, Qwen3TtsCodecDecoder, PocketTtsModel, or a speech_vocoder.",
            ERROR_TYPE_SERVICE_UNAVAILABLE,
            Some(ERROR_CODE_TTS_NOT_LOADED),
        ));
    };

    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(est_tokens as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed speech synthesis quota usage"
        );
    }
    Ok(build_speech_http_response(
        sample_rate,
        &samples,
        output_format,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_wav_or_raw_pcm16_rejects_corrupt_mp3_ogg_and_riff_headers() {
        let corrupt_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x10not-real-mp3-frames";
        assert!(decode_wav_or_raw_pcm16(corrupt_mp3).is_err());

        let corrupt_ogg = b"OggS\x00\x02truncated-ogg-stream";
        assert!(decode_wav_or_raw_pcm16(corrupt_ogg).is_err());

        let corrupt_riff = b"RIFF\x24\x00\x00\x00NOT_WAVE_HEADER";
        assert!(decode_wav_or_raw_pcm16(corrupt_riff).is_err());

        let valid_pcm16 = [0x00_u8, 0x10, 0x00, 0xF0];
        let (sr, samples) = decode_wav_or_raw_pcm16(&valid_pcm16).expect("valid raw pcm16");
        assert_eq!(sr, 16_000);
        assert_eq!(samples.len(), 2);
    }

    #[test]
    fn test_supported_tts_model_names_include_openai_and_pocket_tts() {
        for model in [
            "tts-1",
            "tts-1-hd",
            "gpt-4o-mini-tts",
            "pocket-tts",
            "flm-audio",
            "kyutai/pocket-tts",
            "liquid-codec",
            "lfm3-omni",
            "lfm3-audio",
            "qwen3-tts",
        ] {
            assert!(is_supported_tts_model_name(model), "{model}");
        }
        assert!(!is_supported_tts_model_name("unknown-synth-v9"));
    }
}
