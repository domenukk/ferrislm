// verification-level: V5
//! Acceptance tests for `L83.B.3`:
//!
//! 1. Tool schemas (`ToolSpec`s) appear in the rendered `flm-runtime` prompt (`ChatTemplate::with_tools`)
//!    even when `ToolCallingStyle::None` is set on `messages[0]`, and `AdapterIdentity` SHA-256 digest
//!    is forwarded into `ConfigFingerprint`.
//! 2. `compute_message_boundary_indices_single_pass` computes message boundaries in a single $O(M)$ pass
//!    (`1` pass over the prompt bytes rather than $O(M^2)$ prefix re-tokenizations).
#![cfg(test)]

use flm_agent::{
    ContentPart, Message, MessageId, MessageMeta, Policy, Role, ToolCallingStyle, ToolName,
    ToolSpec, backend::ToolChoice, prompts::render_agent_prompt, registry::ToolRegistry,
};
use flm_runtime::{
    backend::{
        compute_message_boundary_indices_single_pass, format_messages_to_prompt_with_tools,
        stage_request_tools_and_compute_fingerprint,
    },
    prefix_cache::{AdapterIdentity, AdapterSetDigest},
};
use flm_tokenizer::BpeTokenizer;

#[test]
fn test_tool_schemas_appear_in_rendered_runtime_prompt_when_tool_calling_style_none_on_messages_0()
{
    let registry = ToolRegistry::new(Policy::default_desktop());
    // Render `messages[0]` using `ToolCallingStyle::None` (matching `crates/flm-chat/src/turn_prompt.rs:478`).
    let sys_prompt = render_agent_prompt(
        &registry,
        Some("You are an on-device assistant."),
        ToolCallingStyle::None,
    );
    assert!(
        !sys_prompt.full_rendered.contains("weather_forecast"),
        "messages[0] with ToolCallingStyle::None must not inline tool schemas"
    );

    let messages = vec![
        Message {
            id: MessageId::new("sys_0"),
            role: Role::System,
            content: vec![ContentPart::Text(sys_prompt.full_rendered)],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("usr_1"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "What is the weather in Zurich?".to_owned(),
            )],
            meta: MessageMeta::default(),
        },
    ];

    let schema_json: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#,
    )
    .expect("valid tool schema JSON");
    let tool_specs = vec![ToolSpec::new(
        ToolName::new("weather_forecast"),
        "Fetch the 5-day weather forecast for a city",
        schema_json,
    )];

    // 1. Verify 32-byte SHA-256 AdapterIdentity changes ConfigFingerprint and stages tool schemas.
    let adapter_a = AdapterIdentity::None;
    let adapter_b = AdapterIdentity::from_digest(AdapterSetDigest([0x42; 32]));
    let fp_a = stage_request_tools_and_compute_fingerprint(
        &tool_specs,
        Some(&ToolChoice::Auto),
        adapter_a,
    );
    let fp_b = stage_request_tools_and_compute_fingerprint(
        &tool_specs,
        Some(&ToolChoice::Auto),
        adapter_b,
    );
    assert_ne!(
        fp_a, fp_b,
        "distinct 32-byte SHA-256 AdapterIdentity digests must yield distinct ConfigFingerprints"
    );

    // 2. Render via `format_messages_to_prompt_with_tools` (`ChatTemplate::with_tools`) and verify tool schema appears!
    let rendered = format_messages_to_prompt_with_tools(
        "qwen3",
        &messages,
        &tool_specs,
        Some(&ToolChoice::Auto),
        false,
    )
    .expect("render prompt with tools");

    assert!(
        rendered.contains("weather_forecast"),
        "rendered flm-runtime prompt must include tool name `weather_forecast`: {rendered}"
    );
    assert!(
        rendered.contains("Fetch the 5-day weather forecast for a city"),
        "rendered flm-runtime prompt must include tool description: {rendered}"
    );
    assert!(
        rendered.contains(r#""city""#),
        "rendered flm-runtime prompt must include tool parameter schema: {rendered}"
    );
}

#[derive(Debug)]
struct CountingTokenizer {
    inner: BpeTokenizer,
    encoded_bytes: std::sync::atomic::AtomicUsize,
}

impl flm_tokenizer::Tokenizer for CountingTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> flm_common::Result<Vec<u32>> {
        self.encoded_bytes
            .fetch_add(text.len(), std::sync::atomic::Ordering::SeqCst);
        self.inner.encode(text, add_special_tokens)
    }

    fn encode_into(
        &self,
        text: &str,
        options: flm_tokenizer::EncodeOptions,
        scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        self.encoded_bytes
            .fetch_add(text.len(), std::sync::atomic::Ordering::SeqCst);
        self.inner.encode_into(text, options, scratch, out)
    }

    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> flm_common::Result<String> {
        self.inner.decode(ids, skip_special_tokens)
    }

    fn decode_into(
        &self,
        ids: &[u32],
        options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        self.inner.decode_into(ids, options, out)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }
}

#[test]
fn test_message_boundary_tokenization_runs_in_single_o_m_pass() {
    let tok = CountingTokenizer {
        inner: BpeTokenizer::mock(),
        encoded_bytes: std::sync::atomic::AtomicUsize::new(0),
    };
    let messages: Vec<Message> = (0..8usize)
        .map(|i| Message {
            id: MessageId::new(format!("msg_{i}")),
            role: if i == 0 {
                Role::System
            } else if i % 2 == 1 {
                Role::User
            } else {
                Role::Assistant
            },
            content: vec![ContentPart::Text(format!(
                "Turn message number {i} content."
            ))],
            meta: MessageMeta::default(),
        })
        .collect();

    let full_rendered = format_messages_to_prompt_with_tools("qwen3", &messages, &[], None, false)
        .expect("render full prompt");

    let (boundaries, encode_passes) =
        compute_message_boundary_indices_single_pass(&tok, "qwen3", &messages, &[], 4096, false);

    let total_encoded_bytes = tok.encoded_bytes.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        encode_passes, 1,
        "compute_message_boundary_indices_single_pass must tokenize the prompt in 1 O(M) pass"
    );
    assert!(
        total_encoded_bytes <= full_rendered.len(),
        "Single-pass O(M) boundary tokenization must encode each byte at most once (encoded_bytes={total_encoded_bytes} > full_rendered.len()={})",
        full_rendered.len()
    );
    assert_eq!(
        boundaries.len(),
        messages.len() - 1,
        "expected one monotonically increasing token boundary per prefix message"
    );
    for pair in boundaries.windows(2) {
        assert!(
            pair[0] < pair[1],
            "message boundary token indices must be strictly increasing: {boundaries:?}"
        );
    }
}
