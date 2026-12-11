// verification-level: V5
//! Integration tests for multimodal ingress parsing and mapping.
//!
//! Validates TODO L68.B.4: `OpenAI` `image_url` parts, Ollama `images`,
//! and typed `ContentPart` mapping at the flm-serve API edge.
#![cfg(test)]
#![forbid(unsafe_code)]

use base64::prelude::*;
use flm_serve::api::{
    dto::{
        ChatCompletionRequest, IncomingChatMessage, IncomingContentPart, IncomingMessageContent,
        Role,
    },
    prep::parse_incoming_roles,
};
use flm_tokenizer::{ChatRole, ContentPart, MediaRef};
use sha2::{Digest, Sha256};

const TEST_PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01";
const TEST_AUDIO_BYTES: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt ";
const TEST_PROMPT_TEXT: &str = "Inspect image";
const TEST_SYSTEM_TEXT: &str = "System role vision context.";
const TEST_MODEL_ID: &str = "flm-35b";

#[test]
fn test_openai_image_url_data_uri_ingress() -> Result<(), Box<dyn std::error::Error>> {
    let b64 = BASE64_STANDARD.encode(TEST_PNG_BYTES);
    let data_uri = format!("data:image/png;base64,{b64}");
    let expected_hash = Sha256::digest(TEST_PNG_BYTES);
    let expected_media = MediaRef(expected_hash.into());

    let req_json = serde_json::json!({
        "model": TEST_MODEL_ID,
        "messages": [
            {
                "role": "system",
                "content": TEST_SYSTEM_TEXT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": TEST_PROMPT_TEXT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_uri
                        }
                    }
                ]
            }
        ]
    });

    let parsed_req: ChatCompletionRequest = serde_json::from_value(req_json)?;
    assert_eq!(parsed_req.messages.len(), 2);

    let chat_msgs = parse_incoming_roles(&parsed_req.messages);
    assert_eq!(chat_msgs.len(), 2);

    // Verify system message
    assert_eq!(chat_msgs[0].role, ChatRole::System);
    assert_eq!(chat_msgs[0].text(), TEST_SYSTEM_TEXT);

    // Verify user multimodal message
    assert_eq!(chat_msgs[1].role, ChatRole::User);
    assert_eq!(chat_msgs[1].content.len(), 2);

    match &chat_msgs[1].content[0] {
        ContentPart::Text(t) => assert_eq!(t, TEST_PROMPT_TEXT),
        _ => return Err("expected text content part at index 0".into()),
    }

    match &chat_msgs[1].content[1] {
        ContentPart::Image(media) => assert_eq!(media, &expected_media),
        _ => return Err("expected image content part at index 1".into()),
    }

    Ok(())
}

#[test]
fn test_openai_media_refs_hex_and_audio() -> Result<(), Box<dyn std::error::Error>> {
    let audio_hash = Sha256::digest(TEST_AUDIO_BYTES);
    let audio_media = MediaRef(audio_hash.into());
    let hex_digest = audio_media.to_hex();

    let parts = vec![
        IncomingContentPart::Text {
            text: "Listen to this audio clip".to_owned(),
        },
        IncomingContentPart::AudioUrl {
            audio_url: flm_serve::api::dto::AudioUrlPayload { url: hex_digest },
        },
    ];

    let incoming = IncomingChatMessage {
        role: Role::User,
        content: Some(IncomingMessageContent::Parts(parts)),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: None,
        images: None,
    };

    let chat_msgs = parse_incoming_roles(&[incoming]);
    assert_eq!(chat_msgs.len(), 1);
    assert_eq!(chat_msgs[0].content.len(), 2);

    match &chat_msgs[0].content[1] {
        ContentPart::Audio(media) => assert_eq!(media, &audio_media),
        _ => return Err("expected audio content part at index 1".into()),
    }

    Ok(())
}

#[test]
fn test_ollama_images_ingress() -> Result<(), Box<dyn std::error::Error>> {
    let b64_img = BASE64_STANDARD.encode(TEST_PNG_BYTES);
    let expected_hash = Sha256::digest(TEST_PNG_BYTES);
    let expected_media = MediaRef(expected_hash.into());

    let ollama_req_json = serde_json::json!({
        "model": TEST_MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": TEST_PROMPT_TEXT,
                "images": [b64_img]
            }
        ]
    });

    let parsed_req: ChatCompletionRequest = serde_json::from_value(ollama_req_json)?;
    assert_eq!(parsed_req.messages.len(), 1);

    let chat_msgs = parse_incoming_roles(&parsed_req.messages);
    assert_eq!(chat_msgs.len(), 1);
    assert_eq!(chat_msgs[0].role, ChatRole::User);
    assert_eq!(chat_msgs[0].content.len(), 2);

    match &chat_msgs[0].content[0] {
        ContentPart::Text(t) => assert_eq!(t, TEST_PROMPT_TEXT),
        _ => return Err("expected text part at index 0".into()),
    }

    match &chat_msgs[0].content[1] {
        ContentPart::Image(media) => assert_eq!(media, &expected_media),
        _ => return Err("expected image part at index 1".into()),
    }

    Ok(())
}
