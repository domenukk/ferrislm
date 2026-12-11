//! Unit tests for `multimodal_plan`.

use super::*;
use crate::{
    chat_template::{ChatMessage, ChatRole, ContentPart},
    plan::{MediaKind, MediaRef, PositionPlan, PromptPlan},
    workspace::EncodeOptions,
};

const SAMPLE_IMAGE_BYTES: &[u8] = b"\x89PNG\r\n\x1a\nmultimodal-plan-test-image";
const SAMPLE_AUDIO_BYTES: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt test-audio";
const SAMPLE_VIDEO_BYTES: &[u8] = b"\x00\x00\x00\x18ftypmp42test-video";

#[test]
fn test_replace_inline_media_markers_preserves_order_and_resolves_bytes() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let aud_ref = MediaRef::from_bytes(SAMPLE_AUDIO_BYTES);
    let vid_ref = MediaRef::from_bytes(SAMPLE_VIDEO_BYTES);
    let input = format!(
        "Look at [Image: cat.png (image/png, sha256={})] then listen to \
         <attachment name=\"clip.wav\" mime_type=\"audio/wav\" hash=\"{}\" size_bytes=\"24\" /> \
         and watch [Video: demo.mp4 (video/mp4, sha256={})]!",
        img_ref.to_hex(),
        aud_ref.to_hex(),
        vid_ref.to_hex(),
    );
    let mut attachments = Vec::new();
    let replaced = replace_inline_media_markers_in_text(&input, &mut attachments);

    assert_eq!(attachments.len(), 3);
    assert_eq!(attachments.first().map(|a| a.kind), Some(MediaKind::Image));
    assert_eq!(attachments.get(1).map(|a| a.kind), Some(MediaKind::Audio));
    assert_eq!(attachments.get(2).map(|a| a.kind), Some(MediaKind::Video));
    assert_eq!(
        attachments.first().and_then(|a| a.inline_bytes.as_deref()),
        Some(SAMPLE_IMAGE_BYTES)
    );
    assert_eq!(
        attachments.get(1).and_then(|a| a.inline_bytes.as_deref()),
        Some(SAMPLE_AUDIO_BYTES)
    );
    assert_eq!(
        attachments.get(2).and_then(|a| a.inline_bytes.as_deref()),
        Some(SAMPLE_VIDEO_BYTES)
    );
    assert_eq!(
        replaced,
        format!(
            "Look at {} then listen to {} and watch {}!",
            sentinel_for_index(0),
            sentinel_for_index(1),
            sentinel_for_index(2),
        )
    );
    assert!(!replaced.contains("[Image:"));
    assert!(!replaced.contains("<attachment "));
    assert!(!replaced.contains("[Video:"));
}

#[test]
fn test_replace_inline_media_markers_leaves_non_sha_brackets_untouched() {
    let input =
        "Caption [Image: not a sha] and <attachment name=\"note.txt\" mime_type=\"text/plain\" />";
    let mut attachments = Vec::new();
    let replaced = replace_inline_media_markers_in_text(input, &mut attachments);
    assert_eq!(attachments.len(), 0);
    assert_eq!(replaced, input);
}

#[test]
fn test_substitute_inline_media_markers_in_messages_handles_mixed_parts() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let aud_ref = MediaRef::from_bytes(SAMPLE_AUDIO_BYTES);
    let msgs = vec![ChatMessage::new(
        ChatRole::User,
        vec![
            ContentPart::Image(img_ref),
            ContentPart::Text(format!(
                "Compare with [Audio: voice.wav (audio/wav, sha256={})]",
                aud_ref.to_hex()
            )),
        ],
    )];
    let (rewritten, attachments) = substitute_inline_media_markers_in_messages(&msgs);
    assert_eq!(rewritten.len(), 1);
    assert_eq!(attachments.len(), 2);
    assert_eq!(attachments.first().map(|a| a.kind), Some(MediaKind::Image));
    assert_eq!(attachments.get(1).map(|a| a.kind), Some(MediaKind::Audio));
    let rendered_text = rewritten.first().map_or_else(String::new, |m| {
        m.content
            .iter()
            .filter_map(ContentPart::as_text)
            .collect::<String>()
    });
    assert!(rendered_text.contains(&sentinel_for_index(0)));
    assert!(rendered_text.contains(&sentinel_for_index(1)));
    assert!(!rendered_text.contains("sha256="));
}

#[test]
fn test_paired_audio_delimiter_fallback_p0_5_and_config_json_bytes() {
    let cfg_raw = br#"{"boi_token_id": 255999, "eoi_token_id": 258882, "image_token_id": 258880, "boa_token_id": 256000, "eoa_token_id": 258883, "audio_token_id": 258881}"#;
    let parsed = MultimodalConfigTokens::from_json_bytes(cfg_raw);
    assert!(parsed.is_some());
    if let Some(ref tok) = parsed {
        assert_eq!(tok.boi_token_id, Some(255_999));
        assert_eq!(tok.eoi_token_id, Some(258_882));
        assert_eq!(tok.boa_token_id, Some(256_000));
        assert_eq!(tok.eoa_token_id, Some(258_883));
    }

    // Simulate `d1-Omni-2B`: has `<|vision_start|>`/`<|vision_end|>` and `<|audio_start|>`
    // WITHOUT `<|audio_end|>` -> audio delimiters must fall back to paired vision delimiters.
    let encode_fn = |text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> {
        match text {
            "<|vision_start|>" => Ok(vec![100]),
            "<|vision_end|>" => Ok(vec![101]),
            "<|audio_start|>" => Ok(vec![102]),
            _ => Ok(vec![1, 2]),
        }
    };
    let decode_fn = |ids: &[u32]| -> Result<String, String> {
        match ids {
            [100] => Ok("<|vision_start|>".to_owned()),
            [101] => Ok("<|vision_end|>".to_owned()),
            [102] => Ok("<|audio_start|>".to_owned()),
            _ => Ok("other".to_owned()),
        }
    };
    let resolved = ResolvedMultimodalDelimiters::resolve(None, &encode_fn, &decode_fn);
    assert_eq!(resolved.image.start_id, Some(100));
    assert_eq!(resolved.image.end_id, Some(101));
    assert_eq!(resolved.audio.start_id, Some(100));
    assert_eq!(resolved.audio.end_id, Some(101));
    assert_eq!(
        resolved.initial_grid_for_kind(MediaKind::Image),
        DEFAULT_IMAGE_GRID
    );
    assert_eq!(
        resolved.initial_grid_for_kind(MediaKind::Audio),
        DEFAULT_AUDIO_GRID
    );
    assert_eq!(
        resolved.initial_grid_for_kind(MediaKind::Video),
        DEFAULT_VIDEO_GRID
    );
}

#[test]
fn test_lower_sentinel_rendered_prompt_places_media_before_assistant_header() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let msg = ChatMessage::new(
        ChatRole::User,
        format!(
            "[Image: red.png (image/png, sha256={})] What color?",
            img_ref.to_hex()
        ),
    );
    let (rewritten, attachments) = substitute_inline_media_markers_in_messages(&[msg]);
    let user_body = rewritten
        .first()
        .and_then(|m| m.content.first())
        .and_then(ContentPart::as_text)
        .unwrap_or("");
    let rendered = format!("<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n");

    let encode_fn = |text: &str, opts: EncodeOptions| -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        if opts.add_special {
            out.push(999);
        }
        if text.contains("<|im_start|>user") {
            out.push(10);
        }
        if text.contains("What color?") {
            out.push(20);
        }
        if text.contains("<|im_end|>") {
            out.push(30);
        }
        if text.contains("<|im_start|>assistant") {
            out.push(40);
        }
        if text == "\n" {
            out.push(5);
        }
        Ok(out)
    };
    let delimiters = ResolvedMultimodalDelimiters {
        image: ModalityDelimiters {
            start_id: Some(248_053),
            placeholder_id: Some(248_056),
            end_id: Some(248_054),
        },
        video: ModalityDelimiters::default(),
        audio: ModalityDelimiters::default(),
        image_soft_tokens: None,
    };
    let plan =
        lower_sentinel_rendered_prompt_to_plan(&rendered, &attachments, &delimiters, &encode_fn)
            .unwrap_or_else(|e| {
                assert!(e.is_empty(), "lowering failed: {e}");
                PromptPlan::new_empty(PositionPlan::Linear)
            });
    assert!(plan.validate().is_ok());
    assert_eq!(plan.media().len(), 1);
    assert_eq!(
        plan.media().first().map(|s| s.grid),
        Some(DEFAULT_IMAGE_GRID)
    );
    let flat = plan.flatten_tokens();
    let vision_start_pos = flat.iter().position(|&t| t == 248_053);
    let vision_end_pos = flat.iter().position(|&t| t == 248_054);
    let asst_pos = flat.iter().position(|&t| t == 40);
    assert!(vision_start_pos.is_some());
    assert!(vision_end_pos.is_some());
    assert!(asst_pos.is_some());
    assert!(vision_start_pos < vision_end_pos);
    assert!(vision_end_pos < asst_pos);
}

#[test]
fn test_neutral_separator_is_lazy_uses_space_candidate_and_fails_loudly_without_zero() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let attachment = PendingMediaAttachment {
        media_ref: img_ref,
        kind: MediaKind::Image,
        inline_bytes: Some(SAMPLE_IMAGE_BYTES.to_vec()),
    };
    let bare_sentinel = sentinel_for_index(0);
    let empty_delims = ResolvedMultimodalDelimiters::default();
    let paired_delims = ResolvedMultimodalDelimiters {
        image: ModalityDelimiters {
            start_id: Some(100),
            placeholder_id: Some(101),
            end_id: Some(102),
        },
        ..ResolvedMultimodalDelimiters::default()
    };

    // 1. Lazy: when delimiters already bracket media, separator candidates are never encoded.
    let reject_sep_encode = |text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> {
        if text == "\n" || text == " " {
            return Err("separator encode must not be called when delimiters bracket media".into());
        }
        Ok(vec![42])
    };
    let bracketed = lower_sentinel_rendered_prompt_to_plan(
        &bare_sentinel,
        std::slice::from_ref(&attachment),
        &paired_delims,
        &reject_sep_encode,
    )
    .expect("bracketed media skips fallback separator resolution");
    assert_eq!(bracketed.ids(), &[100, 102]);

    // 2. Candidate fallback: empty "\n" falls back to " " token instead of fabricating token 0.
    let space_only_encode = |text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> {
        match text {
            "\n" => Ok(Vec::new()),
            " " => Ok(vec![77]),
            _ => Ok(vec![42]),
        }
    };
    let space_plan = lower_sentinel_rendered_prompt_to_plan(
        &bare_sentinel,
        std::slice::from_ref(&attachment),
        &empty_delims,
        &space_only_encode,
    )
    .expect("space separator succeeds when newline encodes empty");
    assert_eq!(space_plan.ids(), &[77, 77]);

    // 3. Fail-loud on zero tokens across all separator candidates (never inject token ID 0).
    let empty_sep_encode =
        |_text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> { Ok(Vec::new()) };
    let empty_err = lower_sentinel_rendered_prompt_to_plan(
        &bare_sentinel,
        std::slice::from_ref(&attachment),
        &empty_delims,
        &empty_sep_encode,
    )
    .expect_err("empty separator candidates must return Err rather than token 0");
    assert!(
        empty_err.contains("zero tokens"),
        "unexpected error: {empty_err}"
    );

    // 4. Fail-loud when encoding separator errors.
    let failing_sep_encode = |text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> {
        Err(format!("boom on {text:?}"))
    };
    let encode_err = lower_sentinel_rendered_prompt_to_plan(
        &bare_sentinel,
        std::slice::from_ref(&attachment),
        &empty_delims,
        &failing_sep_encode,
    )
    .expect_err("separator encode failure must propagate Err");
    assert!(
        encode_err.contains("boom"),
        "unexpected error: {encode_err}"
    );
}

#[test]
fn test_p1_1_audio_config_string_bool_and_gemma4_vision_only_detection() {
    // 1. String `audio_tower` deserializes cleanly without dropping vision/image token IDs.
    let whisper_tower_raw = br#"{
        "model_type": "llava_audio",
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "image_token_id": 151655,
        "audio_tower": "openai/whisper-large-v3"
    }"#;
    let parsed_str = MultimodalConfigTokens::from_json_bytes(whisper_tower_raw);
    assert!(parsed_str.is_some());
    if let Some(cfg) = parsed_str {
        assert_eq!(cfg.vision_start_token_id, Some(151_652));
        assert_eq!(cfg.image_token_id, Some(151_655));
        assert!(cfg.has_audio_support());
    }

    // 2. Boolean `audio_config: false` deserializes cleanly, preserves boi/eoi, and disables
    //    audio support even when shared vocab `boa_token_id` / `audio_token_id` exist.
    let disabled_raw = br#"{
        "model_type": "gemma4",
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "boa_token_id": 256000,
        "eoa_token_id": 258883,
        "audio_token_id": 258881,
        "audio_config": false
    }"#;
    let parsed_false = MultimodalConfigTokens::from_json_bytes(disabled_raw);
    assert!(parsed_false.is_some());
    if let Some(cfg) = parsed_false {
        assert_eq!(cfg.boi_token_id, Some(255_999));
        assert_eq!(cfg.eoi_token_id, Some(258_882));
        assert!(!cfg.has_audio_support());
    }

    // 3. Vision-only Gemma-4 26B/31B (`vision_config` present, no `audio_config`, shared vocab
    //    `boa`/`eoa`/`audio_token_id`) must report `has_audio_support() == false`.
    let gemma4_vision_only_raw = br#"{
        "model_type": "gemma4",
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "image_token_id": 258880,
        "boa_token_id": 256000,
        "eoa_token_id": 258883,
        "audio_token_id": 258881,
        "vision_config": {"default_output_length": 280}
    }"#;
    let parsed_vonly = MultimodalConfigTokens::from_json_bytes(gemma4_vision_only_raw);
    assert!(parsed_vonly.is_some());
    if let Some(cfg) = parsed_vonly {
        assert_eq!(cfg.effective_soft_tokens_per_image(), Some(280));
        assert!(!cfg.has_audio_support());
    }

    // 4. Gemma-4 E2B/E4B (`vision_config` + `audio_config` object) reports `has_audio_support() == true`.
    let gemma4_e2b_raw = br#"{
        "model_type": "gemma4",
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "boa_token_id": 256000,
        "eoa_token_id": 258883,
        "audio_token_id": 258881,
        "vision_config": {"default_output_length": 280},
        "audio_config": {"hidden_size": 1024, "num_hidden_layers": 12}
    }"#;
    let parsed_e2b = MultimodalConfigTokens::from_json_bytes(gemma4_e2b_raw);
    assert!(parsed_e2b.is_some());
    if let Some(cfg) = parsed_e2b {
        assert!(cfg.has_audio_support());
    }
}

#[test]
fn test_p1_2_and_p2_6_xml_cross_line_and_bracket_65_hex_boundary() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let hex64 = img_ref.to_hex();

    // P1-2: unclosed `<attachment` on line 1 must NOT swallow prose up to a `/>` on line 2.
    let cross_line = format!(
        "Start <attachment name=\"broken.png\"\nImportant user prose mime_type=\"image/png\" hash=\"{hex64}\" /> tail"
    );
    let mut cross_atts = Vec::new();
    let cross_out = replace_inline_media_markers_in_text(&cross_line, &mut cross_atts);
    assert_eq!(cross_atts.len(), 0);
    assert_eq!(cross_out, cross_line);

    // CRLF line ending right after valid same-line self-closing `<attachment ... />` still works.
    let crlf_valid =
        format!("Lead <attachment mime_type=\"image/png\" hash=\"{hex64}\" />\r\nNext line");
    let mut crlf_atts = Vec::new();
    let crlf_out = replace_inline_media_markers_in_text(&crlf_valid, &mut crlf_atts);
    assert_eq!(crlf_atts.len(), 1);
    assert_eq!(
        crlf_out,
        format!("Lead {}\r\nNext line", sentinel_for_index(0))
    );

    // P2-6: 65-hex sha256 string inside `[Image: ...]` must NOT be silently truncated to 64 hex.
    let overlong_bracket = format!("[Image: bogus.png (image/png, sha256={hex64}f)] keep text");
    let mut overlong_atts = Vec::new();
    let overlong_out = replace_inline_media_markers_in_text(&overlong_bracket, &mut overlong_atts);
    assert_eq!(overlong_atts.len(), 0);
    assert_eq!(overlong_out, overlong_bracket);
}

#[test]
fn test_splice_media_at_placeholder_tokens_resolves_separator_lazily_without_zero() {
    let img_ref = MediaRef::from_bytes(SAMPLE_IMAGE_BYTES);
    let attachment = PendingMediaAttachment {
        media_ref: img_ref,
        kind: MediaKind::Image,
        inline_bytes: Some(SAMPLE_IMAGE_BYTES.to_vec()),
    };
    let placeholder_only_delims = ResolvedMultimodalDelimiters {
        image: ModalityDelimiters {
            start_id: None,
            placeholder_id: Some(500),
            end_id: None,
        },
        ..ResolvedMultimodalDelimiters::default()
    };

    // Matched bare placeholder `[500]` without delimiters uses space fallback when `"\n"` is empty.
    let space_only = |text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> {
        match text {
            "\n" => Ok(Vec::new()),
            " " => Ok(vec![88]),
            _ => Ok(vec![42]),
        }
    };
    let spliced = splice_media_at_placeholder_tokens(
        &[500],
        std::slice::from_ref(&attachment),
        &placeholder_only_delims,
        &space_only,
    )
    .expect("bare placeholder splice should use encoded space separator");
    assert_eq!(spliced.ids(), &[88, 88]);

    // Unmatched empty prompt `&[]` fails loudly when no separator candidate yields tokens.
    let empty_sep =
        |_text: &str, _opts: EncodeOptions| -> Result<Vec<u32>, String> { Ok(Vec::new()) };
    let err = splice_media_at_placeholder_tokens(
        &[],
        std::slice::from_ref(&attachment),
        &placeholder_only_delims,
        &empty_sep,
    )
    .expect_err("empty separator candidates must return Err rather than injecting token 0");
    assert!(
        err.contains("zero tokens"),
        "unexpected splice error: {err}"
    );
}
