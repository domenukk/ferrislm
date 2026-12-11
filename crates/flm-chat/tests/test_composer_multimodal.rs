// verification-level: V5
//! Integration tests for Flutter composer multimodal attachment mapping onto `ChatMessage`.
//!
//! Validates TODO L68.B.4: Flutter composer `UserInput` and `AttachmentRef` map onto
//! `flm_tokenizer::ChatMessage` with typed `ContentPart` sequence at the API edge.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_chat::{AttachmentRef, InputProvenance, LineCommentAnchor, UserInput};
use flm_tokenizer::{ChatRole, ContentPart, MediaRef};
use sha2::{Digest, Sha256};

const TEST_PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01";
const TEST_AUDIO_BYTES: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt ";
const TEST_IMAGE_NAME: &str = "screenshot.png";
const TEST_IMAGE_MIME: &str = "image/png";
const TEST_AUDIO_NAME: &str = "voice_prompt.wav";
const TEST_AUDIO_MIME: &str = "audio/wav";
const TEST_VIDEO_NAME: &str = "demo.mp4";
const TEST_VIDEO_MIME: &str = "video/mp4";
const TEST_UNSUPPORTED_MIME: &str = "application/pdf";
const TEST_PROMPT_TEXT: &str = "Review diagram";
const TEST_INVALID_HEX: &str = "not-a-valid-hex-digest";
const TEST_FILE_PATH: &str = "crates/flm-stream/src/slots.rs";
const TEST_COMMENT_TEXT: &str = "Verify bounds check here";
const TEST_LINE_NUMBER: usize = 42;

#[test]
fn test_attachment_ref_to_content_part_modalities() -> Result<(), Box<dyn std::error::Error>> {
    let img_hash = Sha256::digest(TEST_PNG_BYTES);
    let img_media = MediaRef(img_hash.into());
    let img_ref = AttachmentRef {
        hash: img_media.to_hex(),
        name: TEST_IMAGE_NAME.to_owned(),
        mime_type: TEST_IMAGE_MIME.to_owned(),
        size_bytes: TEST_PNG_BYTES.len() as u64,
    };

    assert!(img_ref.is_image());
    assert!(!img_ref.is_audio());
    assert!(!img_ref.is_video());

    let part = img_ref.to_content_part()?;
    match part {
        ContentPart::Image(m) => assert_eq!(m, img_media),
        _ => return Err("expected image content part".into()),
    }

    // Audio modality
    let audio_hash = Sha256::digest(TEST_AUDIO_BYTES);
    let audio_media = MediaRef(audio_hash.into());
    let audio_ref = AttachmentRef {
        hash: audio_media.to_hex(),
        name: TEST_AUDIO_NAME.to_owned(),
        mime_type: TEST_AUDIO_MIME.to_owned(),
        size_bytes: TEST_AUDIO_BYTES.len() as u64,
    };

    assert!(audio_ref.is_audio());
    let audio_part = audio_ref.to_content_part()?;
    match audio_part {
        ContentPart::Audio(m) => assert_eq!(m, audio_media),
        _ => return Err("expected audio content part".into()),
    }

    // Video modality
    let video_ref = AttachmentRef {
        hash: img_media.to_hex(),
        name: TEST_VIDEO_NAME.to_owned(),
        mime_type: TEST_VIDEO_MIME.to_owned(),
        size_bytes: 1024,
    };
    assert!(video_ref.is_video());
    let video_part = video_ref.to_content_part()?;
    match video_part {
        ContentPart::Video(m) => assert_eq!(m, img_media),
        _ => return Err("expected video content part".into()),
    }

    // Unsupported MIME rejects cleanly
    let unsupported_ref = AttachmentRef {
        hash: img_media.to_hex(),
        name: "document.pdf".to_owned(),
        mime_type: TEST_UNSUPPORTED_MIME.to_owned(),
        size_bytes: 2048,
    };
    assert!(unsupported_ref.to_content_part().is_err());

    // Malformed hex rejects cleanly
    let malformed_ref = AttachmentRef {
        hash: TEST_INVALID_HEX.to_owned(),
        name: TEST_IMAGE_NAME.to_owned(),
        mime_type: TEST_IMAGE_MIME.to_owned(),
        size_bytes: 100,
    };
    assert!(malformed_ref.to_content_part().is_err());

    Ok(())
}

#[test]
fn test_user_input_to_chat_message_multimodal() -> Result<(), Box<dyn std::error::Error>> {
    let img_hash = Sha256::digest(TEST_PNG_BYTES);
    let img_media = MediaRef(img_hash.into());
    let img_ref = AttachmentRef {
        hash: img_media.to_hex(),
        name: TEST_IMAGE_NAME.to_owned(),
        mime_type: TEST_IMAGE_MIME.to_owned(),
        size_bytes: TEST_PNG_BYTES.len() as u64,
    };

    let input = UserInput::with_attachments(TEST_PROMPT_TEXT, vec![img_ref]);
    let chat_msg = input.to_chat_message()?;

    assert_eq!(chat_msg.role, ChatRole::User);
    assert_eq!(chat_msg.content.len(), 2);

    match &chat_msg.content[0] {
        ContentPart::Text(t) => assert_eq!(t, TEST_PROMPT_TEXT),
        _ => return Err("expected text part at 0".into()),
    }

    match &chat_msg.content[1] {
        ContentPart::Image(m) => assert_eq!(m, &img_media),
        _ => return Err("expected image part at 1".into()),
    }

    Ok(())
}

#[test]
fn test_user_input_with_line_comments_and_stt() -> Result<(), Box<dyn std::error::Error>> {
    let img_hash = Sha256::digest(TEST_PNG_BYTES);
    let img_media = MediaRef(img_hash.into());
    let img_ref = AttachmentRef {
        hash: img_media.to_hex(),
        name: TEST_IMAGE_NAME.to_owned(),
        mime_type: TEST_IMAGE_MIME.to_owned(),
        size_bytes: TEST_PNG_BYTES.len() as u64,
    };

    let anchor = LineCommentAnchor {
        file_path: TEST_FILE_PATH.to_owned(),
        line_number: TEST_LINE_NUMBER,
        line_content: Some("if x > 10 {".to_owned()),
        comment: TEST_COMMENT_TEXT.to_owned(),
    };

    let input = UserInput::speech_to_text(TEST_PROMPT_TEXT)
        .with_line_comments(vec![anchor])
        .with_provenance(InputProvenance::SpeechToText);

    let mut input_with_att = input;
    input_with_att.attachments = vec![img_ref];

    let chat_msg = input_with_att.to_chat_message()?;
    assert_eq!(chat_msg.role, ChatRole::User);
    assert_eq!(chat_msg.content.len(), 2);

    // Text part contains speech-to-text tag and line review comments
    let prompt_text = chat_msg.text();
    assert!(prompt_text.contains("<SYSTEM>"));
    assert!(prompt_text.contains("<code_review_comments>"));
    assert!(prompt_text.contains(TEST_FILE_PATH));
    assert!(prompt_text.contains(TEST_COMMENT_TEXT));

    match &chat_msg.content[1] {
        ContentPart::Image(m) => assert_eq!(m, &img_media),
        _ => return Err("expected image part at 1".into()),
    }

    Ok(())
}
