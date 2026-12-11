// verification-level: V5
//! Wave-Opt Shard 3 remote wire protocols, MCP HTTPS SSRF guard, and SSE NUL sanitization tests.

use flm_agent::{ContentPart, GenerateRequest, Message, MessageMeta, Role, TokenCount, ToolCallId};
use flm_chat::{
    app::mcp_http_transport::HttpMcpTransport,
    remote_providers::{
        ApiProviderProtocol, ProviderStreamAccumulator, build_anthropic_messages_body_with_context,
        build_gemini_native_body_for_model, build_openai_compatible_body_with_context,
        resolve_gemini_native_sse_url,
    },
    remote_transport::SseLineParser,
    types::MessageId,
};

#[test]
fn test_mcp_http_transport_blocks_https_ssrf_targets_and_allows_loopback() {
    let blocked_urls = [
        "https://169.254.169.254/mcp",
        "https://metadata.google.internal/mcp",
        "https://10.0.0.1/mcp",
        "https://[fe80::1]/mcp",
        "http://example.com/mcp",
    ];
    for url in blocked_urls {
        let err = match HttpMcpTransport::new("test_srv", url, None) {
            Ok(_transport) => panic!("expected SSRF or cleartext rejection for {url}"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("SSRF") || msg.contains("loopback"),
            "unexpected error for {url}: {msg}"
        );
    }

    let loopback = HttpMcpTransport::new("local_srv", "http://127.0.0.1:8787/mcp", None);
    assert!(
        loopback.is_ok(),
        "loopback MCP HTTP transport must remain allowed"
    );
}

#[test]
fn test_gemini_url_rejects_traversal_and_stream_captures_trailing_sig_and_call_id() {
    assert_eq!(
        resolve_gemini_native_sse_url("gemini", "../v1alpha/secret"),
        ""
    );
    assert_eq!(
        resolve_gemini_native_sse_url("gemini", "gemini-2.5-pro?key=injected"),
        ""
    );

    let mut parser = SseLineParser::new();
    let sse_chunk = concat!(
        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[",
        "{\"text\":\"Done thinking.\",\"thoughtSignature\":\"sig_trailing_text\"},",
        "{\"functionCall\":{\"id\":\"gem_call_7\",\"name\":\"read_file\",\"args\":{\"path\":\"README.md\"}},\"thoughtSignature\":\"sig_fc_7\"}",
        "]},\"finishReason\":\"STOP\"}]}\r\n\r\n",
    );
    let frames = parser
        .try_push_bytes(sse_chunk.as_bytes())
        .expect("parse Gemini SSE frame");
    assert_eq!(frames.len(), 1);

    let mut acc = ProviderStreamAccumulator::new();
    let mut events = std::collections::VecDeque::new();
    for frame in &frames {
        acc.process_frame(frame, &mut events);
    }
    let meta = acc.take_provider_reasoning_meta();
    assert_eq!(
        meta.gemini_thought_signature.as_deref(),
        Some("sig_trailing_text"),
        "trailing non-thought text signature must be preserved"
    );
    assert_eq!(meta.gemini_call_thought_signatures.len(), 1);
    assert_eq!(
        meta.gemini_call_thought_signatures[0].call_id.as_deref(),
        Some("gem_call_7")
    );
}

#[test]
fn test_anthropic_omits_thinking_on_unsigned_prior_tool_use_and_strips_xml_tool_calls() {
    let assistant_with_unsigned_tool = Message {
        id: MessageId::new("m_asst_1"),
        role: Role::Assistant,
        content: vec![
            ContentPart::Text(
                "Let me check.\n<tool_call>\n{\"name\":\"ls\",\"arguments\":{}}\n</tool_call>"
                    .to_owned(),
            ),
            ContentPart::ToolCall {
                id: ToolCallId::new("toolu_01"),
                name: "ls".to_owned(),
                arguments: "{}".to_owned(),
            },
        ],
        meta: MessageMeta::default(),
    };
    let tool_reply = Message {
        id: MessageId::new("m_tool_1"),
        role: Role::Tool,
        content: vec![ContentPart::ToolResult {
            id: ToolCallId::new("toolu_01"),
            output: "Cargo.toml".to_owned(),
            is_error: false,
        }],
        meta: MessageMeta::default(),
    };
    let req = GenerateRequest {
        messages: vec![
            Message::new(Role::User, "List repo root"),
            assistant_with_unsigned_tool,
            tool_reply,
            Message::new(Role::User, "Now summarize"),
        ],
        max_tokens: Some(TokenCount::new(4_096)),
        enable_thinking: Some(true),
        temperature: 0.2,
        ..GenerateRequest::default()
    };

    let anthropic_body =
        build_anthropic_messages_body_with_context("claude-sonnet-4-5", &req, 65_536)
            .expect("build Anthropic body");
    assert!(
        !anthropic_body.contains(r#""thinking":{"#),
        "Anthropic thinking must be omitted when prior assistant tool_use lacks signed thinking: {anthropic_body}"
    );
    assert!(
        !anthropic_body.contains("<tool_call>"),
        "residual <tool_call> XML must be stripped from Anthropic assistant text: {anthropic_body}"
    );

    let gemini_body = build_gemini_native_body_for_model("gemini-2.5-flash", &req, 65_536)
        .expect("build Gemini body");
    assert!(
        !gemini_body.contains("<tool_call>"),
        "residual <tool_call> XML must be stripped from Gemini assistant text: {gemini_body}"
    );
}

#[test]
fn test_deepseek_reasoner_emits_empty_reasoning_content_on_assistant_tool_calls() {
    let assistant_tc = Message {
        id: MessageId::new("m_ds_1"),
        role: Role::Assistant,
        content: vec![ContentPart::ToolCall {
            id: ToolCallId::new("call_ds_1"),
            name: "read_file".to_owned(),
            arguments: r#"{"path":"src/lib.rs"}"#.to_owned(),
        }],
        meta: MessageMeta::default(),
    };
    let req = GenerateRequest {
        messages: vec![Message::new(Role::User, "Read lib"), assistant_tc],
        ..GenerateRequest::default()
    };
    let body = build_openai_compatible_body_with_context("deepseek-reasoner", &req, 32_768)
        .expect("build DeepSeek Reasoner body");
    assert_eq!(
        ApiProviderProtocol::OpenAiCompatible,
        ApiProviderProtocol::OpenAiCompatible
    );
    assert!(
        body.contains(r#""reasoning_content":"""#),
        "DeepSeek tool-call assistant turn must include explicit empty reasoning_content: {body}"
    );
}

#[test]
fn test_sse_line_parser_rejects_nul_in_id_and_sanitizes_event_name() {
    let mut parser = SseLineParser::new();
    let raw = "id: good_1\ndata: {\"choices\":[]}\n\nid: bad\0id\nevent: message\0id:spoofed\ndata: {\"choices\":[]}\n\n";
    let frames = parser
        .try_push_bytes(raw.as_bytes())
        .expect("parse SSE stream");
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].event_id(), Some("good_1"));
    assert_eq!(
        frames[1].event_id(),
        None,
        "NUL-containing id: line must be ignored and NUL in event: must not spoof id:"
    );
    assert_eq!(frames[1].event_name(), Some("messageid:spoofed"));
    assert_eq!(parser.last_event_id(), Some("good_1"));
}
