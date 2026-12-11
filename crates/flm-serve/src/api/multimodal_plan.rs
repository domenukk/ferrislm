//! Exact model-aware multimodal delimiter injection and positional `PromptPlan` lowering
//! (`Track L208.B`, `Track L209`).
//!
//! Thin `InferenceBackend` glue over the Single Source of Truth in
//! [`flm_tokenizer::multimodal_plan`].

#![forbid(unsafe_code)]

pub use flm_tokenizer::multimodal_plan::{
    DecodeTokenFn, EncodeTokenFn, ModalityDelimiters, MultimodalConfigTokens,
    PendingMediaAttachment, ResolvedMultimodalDelimiters, build_cli_multimodal_prompt_plan,
    lower_sentinel_rendered_prompt_to_plan,
    lower_sentinel_rendered_prompt_to_plan_with_first_span_options, messages_have_inline_media,
    splice_media_at_placeholder_tokens, substitute_media_parts_with_sentinels,
};
use flm_tokenizer::{EncodeOptions, PromptPlan, chat_template::ChatMessage};

use crate::backend::InferenceBackend;

/// Resolve [`ResolvedMultimodalDelimiters`] for an [`InferenceBackend`].
#[must_use]
pub fn resolve_delimiters_for_backend(
    backend: &dyn InferenceBackend,
) -> ResolvedMultimodalDelimiters {
    let config_tokens = backend.multimodal_config_tokens();
    let encode_fn = |text: &str, opts: EncodeOptions| backend.encode_with_options(text, opts);
    let decode_fn = |ids: &[u32]| backend.decode(ids);
    ResolvedMultimodalDelimiters::resolve(config_tokens.as_ref(), &encode_fn, &decode_fn)
}

/// Resolve delimiters for `backend` and lower a sentinel-rendered prompt into a [`PromptPlan`].
///
/// # Errors
/// Returns an error message string if tokenization fails.
pub fn lower_rendered_sentinels_for_backend(
    backend: &dyn InferenceBackend,
    rendered_with_sentinels: &str,
    attachments: &[PendingMediaAttachment],
) -> Result<PromptPlan, String> {
    lower_rendered_sentinels_for_backend_with_first_span_options(
        backend,
        rendered_with_sentinels,
        attachments,
        EncodeOptions::DEFAULT,
    )
}

/// Resolve delimiters for `backend` and lower a sentinel-rendered prompt with explicit span-0
/// [`EncodeOptions`] (`P2-3`).
///
/// # Errors
/// Returns an error message string if tokenization fails.
pub fn lower_rendered_sentinels_for_backend_with_first_span_options(
    backend: &dyn InferenceBackend,
    rendered_with_sentinels: &str,
    attachments: &[PendingMediaAttachment],
    first_span_options: EncodeOptions,
) -> Result<PromptPlan, String> {
    let delimiters = resolve_delimiters_for_backend(backend);
    let encode_fn = |text: &str, opts: EncodeOptions| backend.encode_with_options(text, opts);
    lower_sentinel_rendered_prompt_to_plan_with_first_span_options(
        rendered_with_sentinels,
        attachments,
        &delimiters,
        first_span_options,
        &encode_fn,
    )
}

/// Replace inline `[Image:/Audio:/Video: ... sha256=<64hex>]` and `<attachment ... />` markers
/// (plus native `ContentPart::{Image, Audio, Video}`) with indexed sentinels for template lowering.
#[must_use]
pub fn substitute_inline_media_markers_with_sentinels(
    messages: &[ChatMessage],
) -> (Vec<ChatMessage>, Vec<PendingMediaAttachment>) {
    flm_tokenizer::multimodal_plan::substitute_inline_media_markers_in_messages(messages)
}
