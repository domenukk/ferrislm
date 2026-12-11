//! WebSocket multimodal attachment & inline marker lowering helpers (`Track L209.B`).

#![forbid(unsafe_code)]

use flm_chat::UserInput;
use flm_tokenizer::{
    ContentPart, MediaRef, PromptPlan,
    chat_template::{ChatMessage, ChatRole, ThinkingOption},
};

use crate::backend::InferenceBackend;

/// Build a [`ChatMessage`] from WebSocket [`UserInput`], attaching any valid `image/*`,
/// `audio/*`, or `video/*` `AttachmentRef` entries not already embedded inline in `input.text`.
#[must_use]
pub(super) fn build_ws_user_message(input: &UserInput) -> ChatMessage {
    let mut parts = Vec::with_capacity(input.attachments.len().saturating_add(1));
    for att in &input.attachments {
        let is_media = att.is_image() || att.is_audio() || att.is_video();
        if !is_media {
            continue;
        }
        let hash_trimmed = att.hash.trim();
        if hash_trimmed.is_empty() || input.text.contains(hash_trimmed) {
            continue;
        }
        match MediaRef::from_hex(hash_trimmed) {
            Ok(media_ref) => {
                if att.is_image() {
                    parts.push(ContentPart::Image(media_ref));
                } else if att.is_audio() {
                    parts.push(ContentPart::Audio(media_ref));
                } else {
                    parts.push(ContentPart::Video(media_ref));
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    hash = %att.hash,
                    mime = %att.mime_type,
                    "WS attachment hash is not a valid 64-char SHA-256 hex digest"
                );
            }
        }
    }
    if !input.text.is_empty() || parts.is_empty() {
        parts.push(ContentPart::Text(input.text.clone()));
    }
    ChatMessage::new(ChatRole::User, parts)
}

/// Render `messages` via `backend`'s chat template and lower any inline media markers or
/// `ContentPart::{Image, Audio, Video}` parts into an exact model-aware [`PromptPlan`].
///
/// Plain text turns fast-path directly to [`PromptPlan::from_tokens`].
///
/// # Errors
/// Returns a descriptive error string if template resolution, rendering, or tokenization fails.
pub(super) fn render_and_lower_ws_prompt(
    backend: &dyn InferenceBackend,
    messages: &[ChatMessage],
    thinking: ThinkingOption,
) -> Result<(String, PromptPlan, usize), String> {
    let template = crate::api::prep::chat_template_for(backend, thinking)
        .map_err(|api_err| api_err.to_string())?;
    let prompt = template
        .render(messages, true)
        .map_err(|err| format!("Failed to render chat template: {err}"))?;
    if crate::api::multimodal_plan::messages_have_inline_media(messages) {
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_inline_media_markers_with_sentinels(messages);
        if !attachments.is_empty() {
            let sentinel_prompt = template
                .render(&sentinel_messages, true)
                .map_err(|err| format!("Failed to render multimodal WS chat template: {err}"))?;
            let plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend(
                backend,
                &sentinel_prompt,
                &attachments,
            )
            .map_err(|err| format!("Failed to encode multimodal WS prompt: {err}"))?;
            let prompt_tokens = plan.len();
            return Ok((prompt, plan, prompt_tokens));
        }
    }
    let prompt_token_ids = backend
        .encode(&prompt, true)
        .map_err(|err| format!("Failed to encode prompt: {err}"))?;
    let prompt_tokens = prompt_token_ids.len();
    Ok((
        prompt,
        PromptPlan::from_tokens(prompt_token_ids),
        prompt_tokens,
    ))
}
