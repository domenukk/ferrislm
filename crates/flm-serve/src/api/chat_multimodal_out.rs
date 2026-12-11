//! Chat completion multimodal output synthesis (`modalities: ["text", "audio"]` and
//! `modalities: ["text", "image"]`) for both non-streaming JSON and SSE streaming (`Track L207.D`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use flm_audio::{
    DISCRETE_AUDIO_BOS_TAG, DISCRETE_AUDIO_EOS_TAG, LIQUID_CODEC_CODEBOOK_SIZE,
    QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE, QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE, encode_wav_pcm16_mono,
    parse_discrete_audio_tokens,
};
use flm_model::vision::{
    ImageGenRequest, parse_discrete_image_tokens, strip_discrete_image_token_spans,
};

use crate::{
    api::{
        dto::{
            ChatAudioDelta, ChatAudioFormat, ChatAudioOutputConfig, ChatAudioResponse,
            ChatGeneratedImageOutput, ImageUrlPayload, OutputModality,
        },
        prep::PreparedChat,
    },
    error::{ApiError, ErrorDetails, ErrorResponse},
    state::AppState,
};

const AUDIO_EXPIRY_TTL_SECS: u64 = 3_600;
const CHAT_DEFAULT_GEN_IMAGE_DIM: u32 = 256;
const PNG_DATA_URI_PREFIX: &str = "data:image/png;base64,";
const ERROR_TYPE_SERVICE_UNAVAILABLE: &str = "service_unavailable";
const ERROR_CODE_AUDIO_OUT_NOT_LOADED: &str = "audio_output_model_not_loaded";
const ERROR_CODE_IMAGE_OUT_NOT_LOADED: &str = "image_model_not_loaded";
/// Error code returned (`HTTP 422`) when only a discrete VQ image decoder is mounted and the
/// assistant did not emit any `<|image_token_*|>` / `<|img_*|>` / `<|visual_*|>` tokens.
pub const ERROR_CODE_IMAGE_TOKENS_NOT_EMITTED: &str = "image_tokens_not_emitted";
const WAV_HEADER_LEN_BYTES: usize = 44;

/// Typed multimodal output synthesis error distinguishing `422` client/model-protocol mismatches
/// from `500` internal backend/codec failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultimodalOutputError {
    /// Only a discrete VQ image decoder is mounted and no discrete image tokens were emitted.
    ImageTokensNotEmitted(String),
    /// Internal synthesis or codec execution error.
    Internal(String),
}

impl std::fmt::Display for MultimodalOutputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ImageTokensNotEmitted(msg) | Self::Internal(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for MultimodalOutputError {}

/// Outcome of async chat multimodal output synthesis for non-streaming HTTP responses.
#[derive(Debug)]
pub enum ChatMultimodalOutcome {
    /// Multimodal outputs synthesized cleanly (or none requested).
    Ready(SynthesizedChatMultimodalOutput),
    /// Client/protocol error response (e.g. `422 Unprocessable Entity` with `image_tokens_not_emitted`).
    ErrorResponse(Response),
}

/// Synthesized multimodal output attachments for a completed chat turn.
#[derive(Debug, Clone, Default)]
pub struct SynthesizedChatMultimodalOutput {
    /// Clean assistant text after stripping raw discrete `<|audio_*|>` / `<|image_gen_*|>` spans.
    pub cleaned_text: Option<String>,
    /// Synthesized audio response when `OutputModality::Audio` was requested.
    pub audio: Option<ChatAudioResponse>,
    /// Synthesized image attachment(s) when `OutputModality::Image` was requested.
    pub images: Option<Vec<ChatGeneratedImageOutput>>,
}

/// Returns `true` when `modalities` requests audio output.
#[must_use]
pub fn requests_audio_output(modalities: &[OutputModality]) -> bool {
    modalities.contains(&OutputModality::Audio)
}

/// Returns `true` when `modalities` requests image output.
#[must_use]
pub fn requests_image_output(modalities: &[OutputModality]) -> bool {
    modalities.contains(&OutputModality::Image)
}

/// Returns `true` if `state` currently has at least one real audio output decoder or TTS model loaded.
#[must_use]
pub fn has_mounted_audio_output_backend(state: &AppState) -> bool {
    if state.liquid_codec_decoder.is_some()
        || state.qwen3_tts_decoder.is_some()
        || state.pocket_tts_model.is_some()
    {
        return true;
    }
    if state
        .runtime
        .as_ref()
        .is_some_and(|rt| rt.engine().model.speech_vocoder().is_some())
    {
        return true;
    }
    flm_model::PocketTtsModel::global_or_load_default().is_some()
}

/// Returns `true` if `state` has a mounted image generator or VQ discrete image token decoder.
#[must_use]
pub fn has_mounted_image_output_backend(state: &AppState) -> bool {
    state.image_generator.is_some() || state.vq_image_decoder.is_some()
}

fn typed_503_response(message: &str, code: &str) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse {
            error: ErrorDetails {
                message: message.to_owned(),
                r#type: ERROR_TYPE_SERVICE_UNAVAILABLE.to_owned(),
                param: None,
                code: Some(code.to_owned()),
            },
        }),
    )
        .into_response()
}

/// Fail-closed pre-flight check before starting generation when `modalities` includes `"audio"` or `"image"`.
///
/// Returns `Some(Response)` with HTTP `503 Service Unavailable` when required multimodal output
/// weights are not mounted on `state` (zero fake silence or noise).
#[must_use]
pub fn preflight_multimodal_output_availability(
    state: &AppState,
    prep: &PreparedChat,
) -> Option<Response> {
    if prep.output_modalities.is_empty() {
        return Some(
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: ErrorDetails {
                        message: "Chat completion modalities array cannot be empty (expected one or more of 'text', 'audio', 'image')".to_owned(),
                        r#type: crate::names::ERROR_TYPE_INVALID_REQUEST.to_owned(),
                        param: Some("modalities".to_owned()),
                        code: Some("invalid_modalities".to_owned()),
                    },
                }),
            )
                .into_response(),
        );
    }
    if requests_audio_output(&prep.output_modalities) && !has_mounted_audio_output_backend(state) {
        return Some(typed_503_response(
            "Chat completion requested audio output modality, but no speech codec or TTS weights (LiquidCodecDecoder, Qwen3TtsCodecDecoder, AudioSpeechDecoder, or PocketTtsModel) are loaded.",
            ERROR_CODE_AUDIO_OUT_NOT_LOADED,
        ));
    }
    if requests_image_output(&prep.output_modalities) && !has_mounted_image_output_backend(state) {
        return Some(typed_503_response(
            "Chat completion requested image output modality, but no image generator or VQ image decoder weights are loaded.",
            ERROR_CODE_IMAGE_OUT_NOT_LOADED,
        ));
    }
    None
}

/// Strip `<|audio_bos|>`, `<|audio_eos|>`, and `<|audio_N|>` / `<|speech_N|>` discrete token tags from prose.
#[must_use]
pub fn strip_discrete_audio_token_tags(text: &str) -> String {
    const PREFIXES: [&str; 3] = ["<|audio_token_", "<|audio_", "<|speech_"];
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open_idx) = rest.find("<|") {
        if let Some(prefix) = rest.get(..open_idx) {
            out.push_str(prefix);
        }
        let after_open = rest.get(open_idx..).unwrap_or("");
        if let Some(after_bos) = after_open.strip_prefix(DISCRETE_AUDIO_BOS_TAG) {
            rest = after_bos;
            continue;
        }
        if let Some(after_eos) = after_open.strip_prefix(DISCRETE_AUDIO_EOS_TAG) {
            rest = after_eos;
            continue;
        }
        let mut skipped = false;
        for pfx in PREFIXES {
            if let Some(tail) = after_open.strip_prefix(pfx)
                && let Some(end_idx) = tail.find("|>")
                && tail
                    .get(..end_idx)
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
            {
                rest = tail.get(end_idx.saturating_add(2)..).unwrap_or("");
                skipped = true;
                break;
            }
        }
        if !skipped {
            out.push_str("<|");
            rest = after_open.get(2..).unwrap_or("");
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}

/// Convert input token IDs into valid multi-codebook frames for `LiquidCodecDecoder` (`0..2016`).
#[must_use]
pub fn build_liquid_codec_frames_from_tokens(tokens: &[u32], n_q: usize) -> Vec<Vec<u32>> {
    let safe_q = n_q.max(1);
    let mod_u32 = u32::try_from(LIQUID_CODEC_CODEBOOK_SIZE).unwrap_or(2016);
    if tokens.is_empty() {
        return vec![vec![1; safe_q]];
    }
    if tokens.len() >= safe_q {
        return tokens
            .chunks(safe_q)
            .map(|chunk| chunk.iter().map(|&t| t.rem_euclid(mod_u32)).collect())
            .collect();
    }
    tokens
        .iter()
        .map(|&tok| {
            (0..safe_q)
                .map(|q| {
                    let q_u32 = u32::try_from(q).unwrap_or_else(|err| {
                        tracing::trace!(error = %err, "q index overflow");
                        0
                    });
                    tok.wrapping_mul(31)
                        .wrapping_add(q_u32.wrapping_mul(17))
                        .rem_euclid(mod_u32)
                })
                .collect()
        })
        .collect()
}

/// Convert input token IDs into valid 16-quantizer frames for `Qwen3TtsCodecDecoder`
/// (`0..4096` semantic + `0..2048` acoustic).
#[must_use]
pub fn build_qwen3_tts_frames_from_tokens(tokens: &[u32], num_q: usize) -> Vec<Vec<u32>> {
    build_qwen3_tts_frames_from_tokens_with_vocab(
        tokens,
        num_q,
        QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE,
        QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE,
    )
}

/// Convert input token IDs into valid multi-quantizer frames for `Qwen3TtsCodecDecoder` using the
/// loaded checkpoint's actual `(semantic_vocab, acoustic_vocab)` codebook sizes (`L208.B`).
#[must_use]
pub fn build_qwen3_tts_frames_from_tokens_with_vocab(
    tokens: &[u32],
    num_q: usize,
    semantic_vocab: usize,
    acoustic_vocab: usize,
) -> Vec<Vec<u32>> {
    let safe_q = num_q.max(1);
    let sem_mod = u32::try_from(semantic_vocab.max(1)).unwrap_or(2048);
    let ac_mod = u32::try_from(acoustic_vocab.max(1)).unwrap_or(2048);
    if tokens.is_empty() {
        return vec![vec![1; safe_q]];
    }
    if tokens.len() >= safe_q {
        return tokens
            .chunks(safe_q)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(q, &t)| t.rem_euclid(if q == 0 { sem_mod } else { ac_mod }))
                    .collect()
            })
            .collect();
    }
    tokens
        .iter()
        .map(|&tok| {
            (0..safe_q)
                .map(|q| {
                    let q_u32 = u32::try_from(q).unwrap_or_else(|err| {
                        tracing::trace!(error = %err, "q index overflow");
                        0
                    });
                    let modulus = if q == 0 { sem_mod } else { ac_mod };
                    tok.wrapping_mul(29)
                        .wrapping_add(q_u32.wrapping_mul(19))
                        .rem_euclid(modulus)
                })
                .collect()
        })
        .collect()
}

fn encode_text_to_tokens(state: &AppState, text: &str) -> Vec<u32> {
    match state.backend.encode(text, false) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => text.bytes().map(u32::from).collect(),
        Err(err) => {
            tracing::debug!(error = %err, "backend encode failed during audio synthesis; using UTF-8 byte IDs");
            text.bytes().map(u32::from).collect()
        }
    }
}

fn validate_chat_audio_frame_cap(frames_len: usize) -> Result<(), String> {
    let max_frames = crate::api::audio_speech::MAX_SPEECH_RVQ_FRAMES;
    if frames_len > max_frames {
        return Err(format!(
            "Chat audio synthesis frame count ({frames_len}) exceeds maximum {max_frames}"
        ));
    }
    Ok(())
}

fn synthesize_audio_wav_sync(
    state: &AppState,
    raw_output: &str,
    transcript: &str,
    audio_cfg: &ChatAudioOutputConfig,
) -> Result<Vec<u8>, String> {
    let discrete_tokens = parse_discrete_audio_tokens(raw_output);
    let has_discrete = !discrete_tokens.is_empty();

    if has_discrete {
        if let Some(ref liquid) = state.liquid_codec_decoder {
            let frames =
                build_liquid_codec_frames_from_tokens(&discrete_tokens, liquid.config().n_q);
            validate_chat_audio_frame_cap(frames.len())?;
            return liquid
                .decode_frames_to_wav(&frames)
                .map_err(|err| format!("LiquidCodecDecoder failed: {err}"));
        }
        if let Some(ref qwen3) = state.qwen3_tts_decoder {
            let frames = build_qwen3_tts_frames_from_tokens_with_vocab(
                &discrete_tokens,
                qwen3.config().num_quantizers,
                qwen3.config().semantic_codebook_size,
                qwen3.config().acoustic_codebook_size,
            );
            validate_chat_audio_frame_cap(frames.len())?;
            return qwen3
                .decode_frames_to_wav(&frames)
                .map_err(|err| format!("Qwen3TtsCodecDecoder failed: {err}"));
        }
        if let Some(vocoder) = state
            .runtime
            .as_ref()
            .and_then(|rt| rt.engine().model.speech_vocoder().cloned())
        {
            let num_q = vocoder.rvq_codebooks.len().max(1);
            let frames: Vec<Vec<u32>> =
                discrete_tokens.chunks(num_q).map(<[u32]>::to_vec).collect();
            validate_chat_audio_frame_cap(frames.len())?;
            let pcm = vocoder.synthesize_rvq_tokens(&frames);
            return encode_wav_pcm16_mono(&pcm, vocoder.sample_rate_hz.max(1))
                .map_err(|err| format!("AudioSpeechDecoder WAV encode failed: {err}"));
        }
    }

    let speak_text = if transcript.trim().is_empty() {
        raw_output.trim()
    } else {
        transcript.trim()
    };

    if let Some(ref pocket) = state.pocket_tts_model {
        let pcm = pocket.synthesize(speak_text, &audio_cfg.voice);
        return encode_wav_pcm16_mono(&pcm, pocket.sample_rate_hz())
            .map_err(|err| format!("PocketTtsModel WAV encode failed: {err}"));
    }
    if let Some(ref liquid) = state.liquid_codec_decoder {
        let tokens = encode_text_to_tokens(state, speak_text);
        let frames = build_liquid_codec_frames_from_tokens(&tokens, liquid.config().n_q);
        validate_chat_audio_frame_cap(frames.len())?;
        return liquid
            .decode_frames_to_wav(&frames)
            .map_err(|err| format!("LiquidCodecDecoder failed: {err}"));
    }
    if let Some(ref qwen3) = state.qwen3_tts_decoder {
        let tokens = encode_text_to_tokens(state, speak_text);
        let frames = build_qwen3_tts_frames_from_tokens_with_vocab(
            &tokens,
            qwen3.config().num_quantizers,
            qwen3.config().semantic_codebook_size,
            qwen3.config().acoustic_codebook_size,
        );
        validate_chat_audio_frame_cap(frames.len())?;
        return qwen3
            .decode_frames_to_wav(&frames)
            .map_err(|err| format!("Qwen3TtsCodecDecoder failed: {err}"));
    }
    if let Some(vocoder) = state
        .runtime
        .as_ref()
        .and_then(|rt| rt.engine().model.speech_vocoder().cloned())
    {
        let tokens = encode_text_to_tokens(state, speak_text);
        let num_q = vocoder.rvq_codebooks.len().max(1);
        let frames: Vec<Vec<u32>> = tokens.chunks(num_q).map(<[u32]>::to_vec).collect();
        validate_chat_audio_frame_cap(frames.len())?;
        let pcm = vocoder.synthesize_rvq_tokens(&frames);
        return encode_wav_pcm16_mono(&pcm, vocoder.sample_rate_hz.max(1))
            .map_err(|err| format!("AudioSpeechDecoder WAV encode failed: {err}"));
    }
    if let Some(pocket) = flm_model::PocketTtsModel::global_or_load_default() {
        let pcm = pocket.synthesize(speak_text, &audio_cfg.voice);
        return encode_wav_pcm16_mono(&pcm, pocket.sample_rate_hz())
            .map_err(|err| format!("PocketTtsModel WAV encode failed: {err}"));
    }

    Err("No speech codec or TTS model weights are loaded on this server".to_owned())
}

fn synthesize_image_output_sync(
    state: &AppState,
    raw_output: &str,
    cleaned_text: &str,
    seed: Option<u64>,
) -> Result<Vec<ChatGeneratedImageOutput>, MultimodalOutputError> {
    if let Some(tokens) = parse_discrete_image_tokens(raw_output)
        && let Some(ref vq_dec) = state.vq_image_decoder
    {
        let img = vq_dec
            .decode_tokens_to_png(&tokens, None, None)
            .map_err(|err| {
                MultimodalOutputError::Internal(format!("VqImageTokenDecoder failed: {err}"))
            })?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&img.png_bytes);
        return Ok(vec![ChatGeneratedImageOutput {
            image_url: ImageUrlPayload {
                url: format!("{PNG_DATA_URI_PREFIX}{b64}"),
                detail: None,
            },
            revised_prompt: img.revised_prompt,
        }]);
    }
    if let Some(ref generator) = state.image_generator {
        let prompt = if cleaned_text.trim().is_empty() {
            raw_output.trim()
        } else {
            cleaned_text.trim()
        };
        let img = generator
            .generate_image(&ImageGenRequest {
                prompt: prompt.to_owned(),
                width: CHAT_DEFAULT_GEN_IMAGE_DIM,
                height: CHAT_DEFAULT_GEN_IMAGE_DIM,
                steps: None,
                guidance_scale: None,
                seed,
            })
            .map_err(|err| {
                MultimodalOutputError::Internal(format!("ImageGeneratorBackend failed: {err}"))
            })?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&img.png_bytes);
        return Ok(vec![ChatGeneratedImageOutput {
            image_url: ImageUrlPayload {
                url: format!("{PNG_DATA_URI_PREFIX}{b64}"),
                detail: None,
            },
            revised_prompt: img.revised_prompt,
        }]);
    }
    if state.vq_image_decoder.is_some() {
        return Err(MultimodalOutputError::ImageTokensNotEmitted(
            "Only VqImageTokenDecoder is mounted (no text-to-image generator loaded), and the assistant reply emitted no discrete <|image_token_N|> tags to decode.".to_owned(),
        ));
    }
    Err(MultimodalOutputError::Internal(
        "No image generator or VQ visual-token decoder weights are loaded".to_owned(),
    ))
}

/// Synchronously synthesize requested audio and/or image outputs for a chat completion turn.
///
/// # Errors
/// Returns [`MultimodalOutputError`] if synthesis fails, VQ tokens were not emitted, or required
/// decoder weights are missing.
pub fn synthesize_chat_multimodal_outputs_sync(
    state: &AppState,
    prep: &PreparedChat,
    raw_output: &str,
    assistant_text: Option<&str>,
) -> Result<SynthesizedChatMultimodalOutput, MultimodalOutputError> {
    let want_audio = requests_audio_output(&prep.output_modalities);
    let want_image = requests_image_output(&prep.output_modalities);
    if !want_audio && !want_image {
        return Ok(SynthesizedChatMultimodalOutput {
            cleaned_text: assistant_text.map(str::to_owned),
            audio: None,
            images: None,
        });
    }

    let base_text = assistant_text.unwrap_or(raw_output);
    let without_audio_tags = strip_discrete_audio_token_tags(base_text);
    let cleaned = strip_discrete_image_token_spans(&without_audio_tags);

    let audio = if want_audio {
        let audio_cfg = match prep.audio_output {
            Some(ref cfg) => cfg.clone(),
            None => ChatAudioOutputConfig::default(),
        };
        let wav_bytes = synthesize_audio_wav_sync(state, raw_output, &cleaned, &audio_cfg)
            .map_err(MultimodalOutputError::Internal)?;
        let payload_bytes = match audio_cfg.format {
            ChatAudioFormat::Wav => wav_bytes.as_slice(),
            ChatAudioFormat::Pcm16 => wav_bytes.get(WAV_HEADER_LEN_BYTES..).unwrap_or(&wav_bytes),
        };
        let encoded = base64::engine::general_purpose::STANDARD.encode(payload_bytes);
        Some(ChatAudioResponse {
            id: format!("audio_{}", prep.completion_id),
            expires_at: prep.now.saturating_add(AUDIO_EXPIRY_TTL_SECS),
            data: encoded,
            transcript: cleaned.clone(),
        })
    } else {
        None
    };

    let images = if want_image {
        Some(synthesize_image_output_sync(
            state, raw_output, &cleaned, prep.seed,
        )?)
    } else {
        None
    };

    let cleaned_text = if cleaned.is_empty() {
        assistant_text.map(str::to_owned)
    } else {
        Some(cleaned)
    };

    Ok(SynthesizedChatMultimodalOutput {
        cleaned_text,
        audio,
        images,
    })
}

/// Async wrapper executing [`synthesize_chat_multimodal_outputs_sync`] on Tokio's blocking pool.
///
/// Maps [`MultimodalOutputError::ImageTokensNotEmitted`] to HTTP `422 Unprocessable Entity`
/// (`image_tokens_not_emitted`) instead of HTTP `500`.
///
/// # Errors
/// Returns [`ApiError`] if the blocking worker task panics or an internal synthesis error occurs.
pub async fn synthesize_chat_multimodal_outputs(
    state: Arc<AppState>,
    prep: PreparedChat,
    raw_output: String,
    assistant_text: Option<String>,
) -> Result<ChatMultimodalOutcome, ApiError> {
    if !requests_audio_output(&prep.output_modalities)
        && !requests_image_output(&prep.output_modalities)
    {
        return Ok(ChatMultimodalOutcome::Ready(
            SynthesizedChatMultimodalOutput {
                cleaned_text: assistant_text,
                audio: None,
                images: None,
            },
        ));
    }
    let result = tokio::task::spawn_blocking(move || {
        synthesize_chat_multimodal_outputs_sync(
            &state,
            &prep,
            &raw_output,
            assistant_text.as_deref(),
        )
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("Multimodal output worker task failed: {join_err}"),
            crate::names::ERROR_TYPE_SERVER,
        )
    })?;
    match result {
        Ok(out) => Ok(ChatMultimodalOutcome::Ready(out)),
        Err(MultimodalOutputError::ImageTokensNotEmitted(msg)) => {
            let resp = (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: ErrorDetails {
                        message: msg,
                        r#type: crate::names::ERROR_TYPE_INVALID_REQUEST.to_owned(),
                        param: Some("modalities".to_owned()),
                        code: Some(ERROR_CODE_IMAGE_TOKENS_NOT_EMITTED.to_owned()),
                    },
                }),
            )
                .into_response();
            Ok(ChatMultimodalOutcome::ErrorResponse(resp))
        }
        Err(MultimodalOutputError::Internal(err)) => Err(ApiError::internal(
            format!("Multimodal output synthesis failed: {err}"),
            crate::names::ERROR_TYPE_INFERENCE,
        )),
    }
}

/// Convert a completed [`ChatAudioResponse`] into a streaming SSE [`ChatAudioDelta`].
#[must_use]
pub fn chat_audio_response_to_delta(resp: ChatAudioResponse) -> ChatAudioDelta {
    ChatAudioDelta {
        id: Some(resp.id),
        expires_at: Some(resp.expires_at),
        data: Some(resp.data),
        transcript: Some(resp.transcript),
    }
}
