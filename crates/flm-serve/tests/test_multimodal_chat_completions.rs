// verification-level: V5
//! Acceptance tests for OpenAI-compatible multimodal `POST /v1/chat/completions` (`L93.C.1`).
//!
//! Verifies that `image_url`, `input_audio`, and `file` content parts parse cleanly,
//! lower into `PromptPlan` with typed `MediaSlot`s and `PlanSegment::Media` spans,
//! and succeed end-to-end over HTTP `POST /v1/chat/completions`.
//!
//! Memory footprint: < 10 MB peak RSS (uses in-memory `MockBackend` and 32-byte synthetic media headers; well below 1 GB `HARD_CEILING_BYTES`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    net::TcpStream,
    sync::Arc,
    time::Duration,
};

use base64::prelude::*;
use flm_serve::{
    ServeConfig, Server,
    api::{
        chat::lower_chat_request_to_prompt_plan,
        dto::{ChatCompletionRequest, ChatCompletionResponse},
        prep::parse_incoming_roles,
    },
};
use flm_testkit::MockBackend;
use flm_tokenizer::{ContentPart, MediaKind};

const TEST_PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01";
const TEST_WAV_BYTES: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00";
const TEST_DOC_TEXT: &str = "fn main() { println!(\"hello multimodal\"); }";

#[test]
fn test_openai_image_input_audio_and_file_parts_lower_into_prompt_plan()
-> Result<(), Box<dyn std::error::Error>> {
    let img_b64 = BASE64_STANDARD.encode(TEST_PNG_BYTES);
    let wav_b64 = BASE64_STANDARD.encode(TEST_WAV_BYTES);
    let doc_b64 = BASE64_STANDARD.encode(TEST_DOC_TEXT.as_bytes());

    let req_json = serde_json::json!({
        "model": "mock-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Analyze this image, audio recording, and Rust source file."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/png;base64,{img_b64}"),
                            "detail": "high"
                        }
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": wav_b64,
                            "format": "wav"
                        }
                    },
                    {
                        "type": "file",
                        "file": {
                            "filename": "main.rs",
                            "file_data": format!("data:text/plain;base64,{doc_b64}")
                        }
                    }
                ]
            }
        ]
    });

    let request: ChatCompletionRequest = serde_json::from_value(req_json)?;
    let chat_msgs = parse_incoming_roles(&request.messages);
    assert_eq!(chat_msgs.len(), 1);
    assert_eq!(chat_msgs[0].content.len(), 4);

    assert!(matches!(chat_msgs[0].content[1], ContentPart::Image(_)));
    assert!(matches!(chat_msgs[0].content[2], ContentPart::Audio(_)));
    match &chat_msgs[0].content[3] {
        ContentPart::Text(file_xml) => {
            assert!(file_xml.contains("<file name=\"main.rs\">"));
            assert!(file_xml.contains(TEST_DOC_TEXT));
        }
        other => return Err(format!("expected file text block, got {other:?}").into()),
    }

    let backend =
        MockBackend::with_responses("mock-model", vec!["Multimodal response ok.".to_owned()]);
    let config = ServeConfig::default();
    let plan = lower_chat_request_to_prompt_plan(&request, &backend, &config)?;

    assert!(plan.has_media());
    assert_eq!(plan.media().len(), 2);
    assert_eq!(plan.media()[0].kind, MediaKind::Image);
    assert_eq!(plan.media()[1].kind, MediaKind::Audio);

    let media_segment_count = plan.segments().iter().filter(|seg| seg.is_media()).count();
    assert_eq!(media_segment_count, 2);
    assert_ne!(plan.ids().len(), 0);

    Ok(())
}

#[test]
fn test_http_post_v1_chat_completions_accepts_multimodal_parts()
-> Result<(), Box<dyn std::error::Error>> {
    let backend =
        MockBackend::with_responses("mock-model", vec!["Processed all 3 modalities.".to_owned()]);
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..ServeConfig::default()
    };
    let server = Arc::new(Server::bind("127.0.0.1:0", Arc::new(backend), config)?);
    let port = server.local_addr()?.port();
    let s_clone = Arc::clone(&server);
    let handle = std::thread::spawn(move || {
        if let Err(err) = s_clone.run_sync() {
            tracing::debug!("Server exited: {err}");
        }
    });

    let mut connected = false;
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            connected = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(connected, "Server failed to accept connections");

    let img_b64 = BASE64_STANDARD.encode(TEST_PNG_BYTES);
    let wav_b64 = BASE64_STANDARD.encode(TEST_WAV_BYTES);
    let payload = serde_json::json!({
        "model": "mock-model",
        "stream": false,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize multimodal inputs"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{img_b64}")}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                    {"type": "file", "file": {"filename": "notes.md", "file_data": "# Architecture Notes"}}
                ]
            }
        ]
    });
    let body = serde_json::to_string(&payload)?;
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.write_all(http_req.as_bytes())?;
    let mut raw_resp = String::new();
    let _bytes_read = stream.read_to_string(&mut raw_resp)?;

    server.shutdown();
    if let Err(err) = handle.join() {
        return Err(format!("Server thread panicked: {err:?}").into());
    }

    assert!(
        raw_resp.starts_with("HTTP/1.1 200 OK"),
        "expected 200 OK, got: {raw_resp}"
    );
    let json_start = raw_resp
        .find("\r\n\r\n")
        .ok_or("missing HTTP header separator")?
        + 4;
    let parsed_resp: ChatCompletionResponse = serde_json::from_str(&raw_resp[json_start..])?;
    assert_eq!(parsed_resp.choices.len(), 1);
    assert_eq!(
        parsed_resp.choices[0].message.content.as_deref(),
        Some("Processed all 3 modalities.")
    );

    Ok(())
}
