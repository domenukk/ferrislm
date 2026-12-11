// verification-level: V5
//! Integration tests for Track L68.B.4 `ContentPart` chat messages and `render_into`.
#![cfg(test)]

use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, ContentPart, EncodeScratch, MediaKind,
    MediaRef, PlanSegment, PromptPlan, Tokenizer,
};

// FIXTURE-DIGEST: SHA-256 of empty bytes for testing MediaRef
const DUMMY_HEX_DIGEST: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

#[test]
fn test_media_ref_hex_and_bytes() {
    let media = MediaRef::from_hex(DUMMY_HEX_DIGEST).expect("valid hex digest");
    assert_eq!(media.to_hex(), DUMMY_HEX_DIGEST);

    let empty_bytes = b"";
    let computed = MediaRef::from_bytes(empty_bytes);
    assert_eq!(computed.to_hex(), DUMMY_HEX_DIGEST);
    assert_eq!(computed, media);
}

#[test]
fn test_chat_message_content_parts() {
    let msg = ChatMessage::user("Hello ferrisLM");
    assert_eq!(msg.role, ChatRole::User);
    assert_eq!(msg.content.len(), 1);
    assert_eq!(msg.text(), "Hello ferrisLM");
    assert_eq!(
        msg.content[0],
        ContentPart::Text("Hello ferrisLM".to_owned())
    );

    let media = MediaRef::from_hex(DUMMY_HEX_DIGEST).expect("valid hex digest");
    let multi = ChatMessage::new(
        ChatRole::User,
        vec![
            ContentPart::text("Look at this:"),
            ContentPart::image(media),
            ContentPart::text("What is it?"),
        ],
    );
    assert_eq!(multi.content.len(), 3);
    assert!(multi.has_media());
    assert_eq!(multi.text(), "Look at this:What is it?");
}

#[test]
fn test_chat_message_serde_compatibility() {
    // 1. JSON string content
    let json_str = r#"{"role":"user","content":"Single text prompt"}"#;
    let parsed: ChatMessage = serde_json::from_str(json_str).expect("deserialize string content");
    assert_eq!(parsed.role, ChatRole::User);
    assert_eq!(parsed.content.len(), 1);
    assert_eq!(parsed.text(), "Single text prompt");

    // 2. JSON array content
    let json_arr = format!(
        r#"{{"role":"user","content":[{{"Text":"Prefix"}},{{"Image":"{DUMMY_HEX_DIGEST}"}}]}}"#
    );
    let parsed_arr: ChatMessage =
        serde_json::from_str(&json_arr).expect("deserialize array content");
    assert_eq!(parsed_arr.content.len(), 2);
    assert_eq!(
        parsed_arr.content[0],
        ContentPart::Text("Prefix".to_owned())
    );
    let media = MediaRef::from_hex(DUMMY_HEX_DIGEST).expect("hex");
    assert_eq!(parsed_arr.content[1], ContentPart::Image(media));
}

#[test]
fn test_chat_template_render_into_text_only_parity() {
    let tpl = ChatTemplate::new();
    let tokenizer = BpeTokenizer::dummy();
    let messages = vec![ChatMessage::user("Hello, ferrisLM!")];

    let rendered_text = tpl.render(&messages, true).expect("render string");
    let expected_tokens = tokenizer.encode(&rendered_text, true).expect("encode");

    let mut plan = PromptPlan::new_empty(flm_tokenizer::PositionPlan::Linear);
    let mut scratch = EncodeScratch::new();
    tpl.render_into(&messages, &mut plan, &mut scratch)
        .expect("render_into");

    assert_eq!(plan.flatten_tokens(), expected_tokens);
    assert_eq!(plan.media().len(), 0);
    assert_eq!(plan.segments().len(), 1);
}

#[test]
fn test_chat_template_render_into_multimodal() {
    let tpl = ChatTemplate::new();
    let media = MediaRef::from_hex(DUMMY_HEX_DIGEST).expect("valid hex");
    let messages = vec![ChatMessage::new(
        ChatRole::User,
        vec![
            ContentPart::text("Explain image:"),
            ContentPart::image(media),
        ],
    )];

    let mut plan = PromptPlan::new_empty(flm_tokenizer::PositionPlan::Linear);
    let mut scratch = EncodeScratch::new();
    tpl.render_into(&messages, &mut plan, &mut scratch)
        .expect("render_into");

    // Plan must have registered the media slot
    assert_eq!(plan.media().len(), 1);
    assert_eq!(plan.media()[0].digest, media.as_bytes());
    assert_eq!(plan.media()[0].kind, MediaKind::Image);

    // Plan must have segments: Text prefix -> Media -> Text suffix
    let has_media_seg = plan
        .segments()
        .iter()
        .any(|seg| matches!(seg, PlanSegment::Media { .. }));
    assert!(has_media_seg, "plan should contain a Media segment");
}
