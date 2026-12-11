//! Multimodal input parsing (`input_image`, `input_audio`) and model-aware `PromptPlan` lowering
//! for `OpenAI` `POST /v1/responses` (`Track L209.B`).

#![forbid(unsafe_code)]

use base64::Engine as _;
use flm_tokenizer::{
    ContentPart, MediaRef, PromptPlan,
    chat_template::{ChatMessage, ChatTemplate, ToolSpec},
};

use super::{ResponseImageUrl, ResponseInputContentPart, ResponseItemContent};
use crate::{backend::InferenceBackend, error::ApiError, names};

const PART_TYPE_INPUT_IMAGE: &str = "input_image";
const PART_TYPE_IMAGE_URL: &str = "image_url";
const PART_TYPE_INPUT_AUDIO: &str = "input_audio";
const DATA_URL_PREFIX: &str = "data:";
const HTTP_URL_PREFIX: &str = "http://";
const HTTPS_URL_PREFIX: &str = "https://";
const ERROR_CODE_REMOTE_MEDIA_URL_UNSUPPORTED: &str = "remote_media_url_unsupported";

fn parse_responses_media_ref(raw: &str) -> Result<MediaRef, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "Responses multimodal part payload cannot be empty",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with(HTTP_URL_PREFIX) || lower.starts_with(HTTPS_URL_PREFIX) {
        return Err(ApiError::unprocessable_entity(
            "Remote http(s):// media URLs are not fetched by /v1/responses; pass an inline data:...;base64,... URI, raw base64 payload, or 64-char SHA-256 MediaRef",
            Some(ERROR_CODE_REMOTE_MEDIA_URL_UNSUPPORTED),
        ));
    }
    if lower.starts_with(DATA_URL_PREFIX) {
        return crate::api::prep::try_parse_media_url(trimmed);
    }
    match MediaRef::from_hex(trimmed) {
        Ok(media) => return Ok(media),
        Err(err) => {
            tracing::trace!(error = %err, "responses media input is not a hex digest");
        }
    }
    let compact: Vec<u8> = trimmed
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !compact.is_empty() {
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&compact)
            .or_else(|pad_err| {
                tracing::trace!(error = %pad_err, "responses padded base64 decode failed; trying unpadded");
                base64::engine::general_purpose::STANDARD_NO_PAD.decode(&compact)
            });
        match decoded {
            Ok(bytes) if !bytes.is_empty() => {
                return MediaRef::from_validated_bytes(&bytes)
                    .map_err(|e| ApiError::bad_request(e.to_string()));
            }
            Ok(_) => {}
            Err(err) => {
                return Err(ApiError::bad_request(format!(
                    "Invalid base64 payload in /v1/responses multimodal part: {err}"
                )));
            }
        }
    }
    Err(ApiError::bad_request(
        "Responses multimodal part must provide a data:...;base64,... URI, valid base64, or 64-char SHA-256 hex digest",
    ))
}

fn parse_part_into_content(
    part: &ResponseInputContentPart,
    strict_media: bool,
) -> Result<Option<ContentPart>, ApiError> {
    let kind_str = part.r#type.trim();
    if kind_str.eq_ignore_ascii_case(PART_TYPE_INPUT_IMAGE)
        || kind_str.eq_ignore_ascii_case(PART_TYPE_IMAGE_URL)
        || part.image_url.is_some()
    {
        let Some(url_str) = part.image_url.as_ref().map(ResponseImageUrl::as_str) else {
            return if strict_media {
                Err(ApiError::bad_request(
                    "input_image content part requires non-empty image_url",
                ))
            } else {
                Ok(None)
            };
        };
        return match parse_responses_media_ref(url_str) {
            Ok(media) => Ok(Some(ContentPart::Image(media))),
            Err(err) if strict_media => Err(err),
            Err(err) => {
                tracing::debug!(error = %err, "skipping malformed responses input_image");
                Ok(None)
            }
        };
    }
    if kind_str.eq_ignore_ascii_case(PART_TYPE_INPUT_AUDIO) || part.input_audio.is_some() {
        let audio_data = part
            .input_audio
            .as_ref()
            .map(|a| a.data.as_str())
            .or(part.data.as_deref());
        let Some(raw_audio) = audio_data else {
            return if strict_media {
                Err(ApiError::bad_request(
                    "input_audio content part requires non-empty data",
                ))
            } else {
                Ok(None)
            };
        };
        return match parse_responses_media_ref(raw_audio) {
            Ok(media) => Ok(Some(ContentPart::Audio(media))),
            Err(err) if strict_media => Err(err),
            Err(err) => {
                tracing::debug!(error = %err, "skipping malformed responses input_audio");
                Ok(None)
            }
        };
    }
    Ok(part
        .text
        .as_ref()
        .filter(|t| !t.is_empty())
        .map(|t| ContentPart::Text(t.clone())))
}

/// Convert [`ResponseItemContent`] into ordered [`ContentPart`]s preserving images and audio.
///
/// # Errors
/// Returns [`ApiError::BadRequest`] when `strict_media` is `true` and a media block is malformed.
pub(super) fn parse_response_item_content_parts(
    content: Option<&ResponseItemContent>,
    strict_media: bool,
) -> Result<Vec<ContentPart>, ApiError> {
    let Some(content) = content else {
        return Ok(vec![ContentPart::Text(String::new())]);
    };
    match content {
        ResponseItemContent::Text(s) => Ok(vec![ContentPart::Text(s.clone())]),
        ResponseItemContent::Parts(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                if let Some(parsed) = parse_part_into_content(part, strict_media)? {
                    out.push(parsed);
                }
            }
            if out.is_empty() {
                out.push(ContentPart::Text(String::new()));
            }
            Ok(out)
        }
    }
}

/// Lower `messages` into a rendered prompt, exact model-aware [`PromptPlan`], and input token count.
///
/// # Errors
/// Returns [`ApiError`] if chat template rendering or tokenization fails.
pub(super) fn render_and_lower_responses_prompt(
    backend: &dyn InferenceBackend,
    tmpl: &ChatTemplate,
    messages: &[ChatMessage],
    tool_specs: &[ToolSpec],
) -> Result<(String, PromptPlan, usize), ApiError> {
    let prompt = tmpl
        .render_with_tools(messages, tool_specs, true)
        .map_err(|e| {
            ApiError::internal(
                format!("Responses template render failed: {e}"),
                names::ERROR_TYPE_TEMPLATE,
            )
        })?;
    if messages.iter().any(ChatMessage::has_media) {
        let mut inline_images = Vec::new();
        let mut inline_audios = Vec::new();
        let mut inline_videos = Vec::new();
        for msg in messages {
            for part in &msg.content {
                match part {
                    ContentPart::Image(m) => {
                        inline_images.push(m.payload_bytes().map(|b| b.as_ref().to_vec()));
                    }
                    ContentPart::Audio(m) => {
                        inline_audios.push(m.payload_bytes().map(|b| b.as_ref().to_vec()));
                    }
                    ContentPart::Video(m) => {
                        inline_videos.push(m.payload_bytes().map(|b| b.as_ref().to_vec()));
                    }
                    ContentPart::Text(_) => {}
                }
            }
        }
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_media_parts_with_sentinels(
                messages,
                &inline_images,
                &inline_audios,
                &inline_videos,
            );
        let sentinel_prompt = tmpl
            .render_with_tools(&sentinel_messages, tool_specs, true)
            .map_err(|e| {
                ApiError::internal(
                    format!("Responses sentinel template render failed: {e}"),
                    names::ERROR_TYPE_TEMPLATE,
                )
            })?;
        let plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend(
            backend,
            &sentinel_prompt,
            &attachments,
        )
        .map_err(|e| {
            ApiError::internal(
                format!("Failed to encode prompt tokens: {e}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?;
        let input_tokens = plan.len();
        return Ok((prompt, plan, input_tokens));
    }
    let prompt_tokens = backend.encode(&prompt, true).map_err(|e| {
        ApiError::internal(
            format!("Failed to encode prompt tokens: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let input_tokens = prompt_tokens.len();
    Ok((prompt, PromptPlan::from_tokens(prompt_tokens), input_tokens))
}
