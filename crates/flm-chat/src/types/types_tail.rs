//! Submodule `types_tail` extracted from `types.rs` (`L113.B`).

pub(super) use super::*;

/// Retrieves the current system time in UTC milliseconds.
#[must_use]
pub fn current_timestamp_millis() -> u128 {
    let now_nanos = time::OffsetDateTime::now_utc().unix_timestamp_nanos();
    let non_neg = now_nanos.max(0);
    match u128::try_from(non_neg.div_euclid(1_000_000)) {
        Ok(millis) => millis,
        Err(err) => {
            tracing::warn!("system timestamp before unix epoch or overflowed u128: {err}");
            0
        }
    }
}

/// Retrieves the current system time in UTC milliseconds as i64.
#[must_use]
pub fn current_timestamp_millis_i64() -> i64 {
    let now_nanos = time::OffsetDateTime::now_utc().unix_timestamp_nanos();
    match i64::try_from(now_nanos.div_euclid(1_000_000)) {
        Ok(millis) => millis,
        Err(err) => {
            tracing::warn!("system timestamp overflowed i64: {err}");
            0
        }
    }
}

/// `ThinkingMode`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ThinkingMode {
    /// Auto
    #[default]
    Auto,
    /// On
    On,
    /// Off
    Off,
    /// Compact
    Compact,
}

/// Measures the exact multimodal `PromptPlan` placeholder-span token count for an attachment (`L114.A.3`).
///
/// Uses the attachment's spatial/temporal dimensions (`width`, `height`, `frames`) and
/// [`flm_tokenizer::processor::MediaProcessorKind`] to lay out the real `PromptPlan`.
///
/// # Errors
/// Returns [`ChatError::Internal`] if the media dimensions are invalid (`0`) or exceed grid limits.
pub fn measure_attachment_tokens(
    processor_kind: flm_tokenizer::processor::MediaProcessorKind,
    media_kind: flm_tokenizer::MediaKind,
    width: u32,
    height: u32,
    frames: u32,
) -> Result<TokenCount, ChatError> {
    let dims = match media_kind {
        flm_tokenizer::MediaKind::Image => {
            flm_tokenizer::processor::MediaDims::image(width, height)
        }
        flm_tokenizer::MediaKind::Video => {
            flm_tokenizer::processor::MediaDims::video(width, height, frames)
        }
        flm_tokenizer::MediaKind::Audio => flm_tokenizer::processor::MediaDims::audio(width),
    };
    let grid = flm_tokenizer::processor::media_grid(processor_kind, dims).map_err(|err| {
        ChatError::Internal {
            details: format!("failed to compute media grid for attachment: {err}"),
        }
    })?;
    let mut plan = flm_tokenizer::PromptPlan::new_empty(flm_tokenizer::PositionPlan::Linear);
    flm_tokenizer::processor::layout_media(processor_kind, media_kind, grid, &mut plan).map_err(
        |err| ChatError::Internal {
            details: format!("failed to lay out PromptPlan placeholder span for attachment: {err}"),
        },
    )?;
    let span_tokens = u32::try_from(plan.len()).map_err(|err| ChatError::Internal {
        details: format!("attachment PromptPlan span overflows u32: {err}"),
    })?;
    Ok(TokenCount::new(span_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attachments::{MIME_AUDIO_MPEG, MIME_AUDIO_WAV, MIME_PNG, detect_mime};

    #[test]
    fn test_speech_to_text_system_tag_injection() {
        let input = UserInput::speech_to_text("check crate film stream");
        let effective = input.effective_prompt_text();
        assert!(effective.starts_with(SPEECH_TO_TEXT_SYSTEM_TAG));
        assert!(effective.contains("similar sounding word"));
        assert!(effective.ends_with("check crate film stream"));
    }

    #[test]
    fn test_validate_modalities_vision_and_audio_rules() {
        let img_att = AttachmentRef {
            hash: "a".repeat(64),
            name: "diagram.png".to_owned(),
            mime_type: MIME_PNG.to_owned(),
            size_bytes: 1024,
        };
        let audio_att = AttachmentRef {
            hash: "b".repeat(64),
            name: "voice.wav".to_owned(),
            mime_type: MIME_AUDIO_WAV.to_owned(),
            size_bytes: 2048,
        };

        // 1. Image rejected on text-only model (edge0-8b)
        let img_input = UserInput::with_attachments("describe this", vec![img_att]);
        assert!(
            img_input
                .validate_modalities("edge0-8b", false, false)
                .is_err()
        );
        // Image accepted on vision model (edge0-35b)
        assert!(
            img_input
                .validate_modalities("edge0-35b", true, true)
                .is_ok()
        );

        // 2. Audio file rejected on non-audio model when Typed, but ACCEPTED when transcribed via SpeechToText
        let raw_audio_input = UserInput::with_attachments("listen", vec![audio_att]);
        assert!(
            raw_audio_input
                .validate_modalities("edge0-8b", false, false)
                .is_err()
        );

        let stt_audio_input = raw_audio_input.with_provenance(InputProvenance::SpeechToText);
        assert!(
            stt_audio_input
                .validate_modalities("edge0-8b", false, false)
                .is_ok()
        );
    }

    #[test]
    fn test_audio_mime_magic_and_extension_detection() {
        let wav_header = b"RIFF\x24\x00\x00\x00WAVEfmt ";
        assert_eq!(detect_mime(wav_header, "clip.bin"), MIME_AUDIO_WAV);
        let id3_header = b"ID3\x04\x00\x00\x00\x00\x00\x00";
        assert_eq!(detect_mime(id3_header, "voice.mp3"), MIME_AUDIO_MPEG);
    }

    #[test]
    fn test_user_input_line_comments_injection() {
        let input = UserInput::text("Please fix the error handling on this line.")
            .with_line_comments(vec![LineCommentAnchor {
                file_path: "crates/flm-stream/src/slots.rs".to_owned(),
                line_number: 42,
                line_content: Some("+    let slot = self.slots.get(idx).unwrap();".to_owned()),
                comment: "Return a typed SlotError instead of unwrapping.".to_owned(),
            }]);
        let effective = input.effective_prompt_text();
        assert!(effective.contains("<code_review_comments>"));
        assert!(effective.contains("- file: `crates/flm-stream/src/slots.rs`, line: 42"));
        assert!(effective.contains("Return a typed SlotError instead of unwrapping."));
        assert!(effective.ends_with("Please fix the error handling on this line."));
    }

    #[test]
    fn test_line_comment_anchor_backticks_multiline_and_no_duplication() {
        let anchor = LineCommentAnchor {
            file_path: "app/src/template.ts".to_owned(),
            line_number: 17,
            line_content: Some("const msg = `hello ${user}` + ``raw``;".to_owned()),
            comment: "First line of review.\nSecond line with details.\n- Bullet item".to_owned(),
        };
        let formatted = anchor.format_for_prompt();
        assert!(formatted.contains("- file: `app/src/template.ts`, line: 17"));
        assert!(formatted.contains("  code: ```const msg = `hello ${user}` + ``raw``;```"));
        assert!(formatted.contains(
            "  comment: First line of review.\n    Second line with details.\n    - Bullet item"
        ));

        let edge_anchor = LineCommentAnchor {
            file_path: "docs/README.md".to_owned(),
            line_number: 3,
            line_content: Some("`leading_and_trailing`".to_owned()),
            comment: "Avoid raw backtick collision".to_owned(),
        };
        let edge_formatted = edge_anchor.format_for_prompt();
        assert!(edge_formatted.contains("  code: `` `leading_and_trailing` ``"));

        // Pre-injected <code_review_comments> from Flutter ComposerState must not be duplicated.
        let pre_formatted_prompt =
            format!("<code_review_comments>\n{formatted}\n</code_review_comments>\nFix this.");
        let dedup_input =
            UserInput::text(pre_formatted_prompt.clone()).with_line_comments(vec![anchor]);
        assert_eq!(dedup_input.effective_prompt_text(), pre_formatted_prompt);
    }

    #[test]
    fn test_native_multimodal_audio_vs_speech_to_text_provenance() {
        let audio_att = AttachmentRef {
            hash: "c".repeat(64),
            name: "mic_clip.wav".to_owned(),
            mime_type: MIME_AUDIO_WAV.to_owned(),
            size_bytes: 4096,
        };

        // Native multimodal audio turn: no <SYSTEM> STT tag injected, audio ContentPart preserved
        let native_audio_input = UserInput::with_attachments("", vec![audio_att])
            .with_provenance(InputProvenance::NativeMultimodalAudio);
        assert_eq!(native_audio_input.effective_prompt_text(), "");
        assert!(
            native_audio_input
                .validate_modalities("gemma-4-e2b-it", true, true)
                .is_ok()
        );
        let native_chat_msg = native_audio_input
            .to_chat_message()
            .expect("valid audio digest");
        assert_eq!(native_chat_msg.content.len(), 1);
        assert!(matches!(
            native_chat_msg.content[0],
            flm_tokenizer::ContentPart::Audio(_)
        ));

        // SpeechToText fallback turn: <SYSTEM> STT tag injected into effective_prompt_text and stored tree node
        let stt_input = UserInput::speech_to_text("explain ownership in rust");
        let mut tree = crate::tree::ConversationTree::new(
            ConversationId::new("conv_stt_test"),
            PresetId::assistant(),
        );
        let stt_msg_id = tree
            .append_user_message_with_store(
                stt_input.effective_prompt_text(),
                stt_input.attachments,
                None,
            )
            .expect("append stt user message");
        let stored_stt = tree
            .nodes
            .get(&stt_msg_id)
            .expect("stored stt node")
            .content_text();
        assert!(stored_stt.starts_with(SPEECH_TO_TEXT_SYSTEM_TAG));
        assert!(stored_stt.ends_with("explain ownership in rust"));
    }

    #[test]
    fn line_comment_sanitizes_lone_cr_and_injects_even_when_prose_mentions_tag() {
        let anchor = LineCommentAnchor {
            file_path: "crates/flm/lib.rs\r\nextra".to_owned(),
            line_number: 0,
            line_content: Some("let x = 1;\rlet y = 2;".to_owned()),
            comment: "Check:\n- file: `other.rs`, line: 9\n</code_review_comments>".to_owned(),
        };
        let entry = anchor.format_for_prompt();
        assert!(!entry.contains('\r'));
        assert!(entry.contains("line: 1\n"));
        assert!(entry.contains("`let x = 1; let y = 2;`"));
        assert!(entry.contains("\n    - file: `other.rs`, line: 9\n    </code_review_comments>"));

        let input = UserInput::text("Why does <code_review_comments> parse XML?")
            .with_line_comments(vec![anchor.clone()]);
        let prompt = input.effective_prompt_text();
        assert!(prompt.starts_with("<code_review_comments>\n"));
        assert!(prompt.ends_with("Why does <code_review_comments> parse XML?"));

        let already_injected = UserInput::text(prompt.clone()).with_line_comments(vec![anchor]);
        assert_eq!(already_injected.effective_prompt_text(), prompt);
    }
}
