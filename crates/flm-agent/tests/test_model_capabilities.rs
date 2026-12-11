// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for `ModelCapabilities` descriptor negotiation, gap badges, bitmasks, and prompt template stability.
//!
//! Verifies:
//! - `ModalitySet` bitmask operators (text, image, audio in/out).
//! - `ModelCapabilities` construction, serialization, and legacy `BackendCaps` conversion.
//! - Capability gap negotiation and `CapabilityBadge` reporting.
//! - Single local residency and context/modality refusal invariants.
//! - Canonical byte-stable agent prompt rendering across `ToolCallingStyle` variants.
#![cfg(test)]

use std::{error::Error, str::FromStr};

use flm_agent::{
    CapabilityBadge, CapabilityError, ContentPart, ExecutionPath, GrammarSupport, Message,
    MessageId, MessageMeta, ModalitySet, ModelCapabilities, ModelRef, Policy, ReasoningSupport,
    Role, TokenCount, ToolCallId, ToolCallingStyle, ToolRegistry, map_agent_messages_to_chat,
    negotiate_capabilities, prompts::DEFAULT_AGENT_NAME, render_agent_prompt, validate_context,
    validate_modality,
};

#[test]
fn test_modality_set_bitmask_operations() {
    let none = ModalitySet::empty();
    assert!(!none.contains_text());
    assert!(!none.contains_image_in());
    assert!(!none.contains_audio_in());
    assert_eq!(none.bits(), 0);

    let text_only = ModalitySet::text_only();
    assert!(text_only.contains_text());
    assert!(!text_only.contains_image_in());
    assert!(!text_only.contains_audio_in());
    assert_eq!(text_only.bits(), ModalitySet::TEXT);

    let vision_text = ModalitySet::vision_and_text();
    assert!(vision_text.contains_text());
    assert!(vision_text.contains_image_in());
    assert!(!vision_text.contains_audio_in());

    let multimodal = ModalitySet::multimodal_all();
    assert!(multimodal.contains_text());
    assert!(multimodal.contains_image_in());
    assert!(multimodal.contains_audio_in());
    assert!(multimodal.contains_image_out());
    assert!(multimodal.contains_audio_out());

    let custom = text_only.union(ModalitySet::from_bits(ModalitySet::IMAGE_IN));
    assert!(custom.contains_text());
    assert!(custom.contains_image_in());
    assert!(!custom.contains_audio_in());
    assert!(custom.contains(text_only));
    assert!(multimodal.contains(custom));
}

#[test]
fn test_model_capabilities_defaults_and_legacy_conversion() {
    let mock = ModelCapabilities::mock_default();
    assert_eq!(mock.tool_calling, ToolCallingStyle::Native);
    assert_eq!(mock.reasoning, ReasoningSupport::SeparateChannel);
    assert_eq!(mock.constrained_decoding, GrammarSupport::FullGrammar);
    assert!(mock.modalities.contains_text());
    assert_eq!(mock.max_context, TokenCount::new(8192));

    let local = ModelCapabilities::local_default(TokenCount::new(16384));
    assert_eq!(local.max_context, TokenCount::new(16384));
    assert!(local.supports_session_reuse());

    let remote = ModelCapabilities::remote_default(TokenCount::new(32768));
    assert_eq!(remote.max_context, TokenCount::new(32768));
    assert!(!remote.supports_session_reuse());

    let backend_caps = local.to_backend_caps(ExecutionPath::GpuVulkan);
    assert_eq!(backend_caps.max_context_length, TokenCount::new(16384));
    assert_eq!(backend_caps.execution_path, ExecutionPath::GpuVulkan);
    assert!(backend_caps.supports_tools);
    assert!(backend_caps.supports_reasoning);

    let from_legacy = ModelCapabilities::from(&backend_caps);
    assert_eq!(from_legacy.max_context, TokenCount::new(16384));
    assert_eq!(from_legacy.tool_calling, ToolCallingStyle::Native);
}

#[test]
fn test_capability_negotiation_full_match() -> Result<(), Box<dyn Error>> {
    let caps = ModelCapabilities::mock_default();
    let badges = negotiate_capabilities(true, ModalitySet::text_only(), 512, &caps)?;
    assert!(badges.contains(&CapabilityBadge::SeparateReasoning));
    assert!(badges.contains(&CapabilityBadge::ConstrainedDecoding));
    assert!(badges.contains(&CapabilityBadge::SessionPrefixCache));
    assert!(!badges.contains(&CapabilityBadge::ToolsViaPrompt));
    Ok(())
}

#[test]
fn test_capability_negotiation_badges_prompted_tools() -> Result<(), Box<dyn Error>> {
    let mut caps = ModelCapabilities::local_default(TokenCount::new(8192));
    caps.tool_calling = ToolCallingStyle::PromptedParser;
    caps.modalities = ModalitySet::vision_and_text();

    let badges = negotiate_capabilities(true, ModalitySet::text_only(), 1024, &caps)?;
    assert!(badges.contains(&CapabilityBadge::ToolsViaPrompt));
    assert!(badges.contains(&CapabilityBadge::VisionMultimodal));
    Ok(())
}

#[test]
fn test_capability_negotiation_refusal_when_unrecoverable() {
    let mut caps = ModelCapabilities::local_default(TokenCount::new(2048));
    caps.tool_calling = ToolCallingStyle::None;

    // Context length exceeded
    let ctx_err = negotiate_capabilities(false, ModalitySet::text_only(), 4096, &caps);
    assert!(matches!(
        ctx_err,
        Err(CapabilityError::ContextExceeded {
            required: 4096,
            max: 2048
        })
    ));

    // Unsupported modality required
    let mod_err = negotiate_capabilities(false, ModalitySet::multimodal_all(), 512, &caps);
    assert!(matches!(
        mod_err,
        Err(CapabilityError::UnsupportedModality { .. })
    ));

    // Tools required on model without tool calling support
    let tool_err = negotiate_capabilities(true, ModalitySet::text_only(), 512, &caps);
    assert!(matches!(
        tool_err,
        Err(CapabilityError::NoToolCallingSupport { .. })
    ));
}

#[test]
fn test_validate_modality_and_context_helpers() {
    let caps = ModelCapabilities::local_default(TokenCount::new(4096));

    assert!(validate_modality(&caps, ModalitySet::text_only()).is_ok());
    assert!(validate_modality(&caps, ModalitySet::multimodal_all()).is_err());

    assert!(validate_context(&caps, 2048).is_ok());
    assert!(validate_context(&caps, 8192).is_err());
}

#[test]
fn test_invariants_and_error_display() {
    let failover_err = CapabilityError::MidTurnFailoverForbidden {
        start_backend: "local".to_owned(),
        requested_backend: "anthropic".to_owned(),
    };
    let err_str = failover_err.to_string();
    assert!(err_str.contains("mid-turn backend failover forbidden"));
    assert!(err_str.contains("local"));
    assert!(err_str.contains("anthropic"));

    let conflict_err = CapabilityError::ResidencyConflict {
        active_model: "qwen-7b".to_owned(),
        requested_model: "llama-8b".to_owned(),
    };
    assert!(
        conflict_err
            .to_string()
            .contains("single local residency conflict")
    );
}

#[test]
fn test_model_ref_display_and_parsing() -> Result<(), Box<dyn Error>> {
    let local_ref = ModelRef::local("edge0-8b");
    assert_eq!(local_ref.to_string(), "local:edge0-8b");
    assert!(local_ref.backend.is_local());

    let remote_ref = ModelRef::remote("anthropic", "claude-3-7-sonnet");
    assert_eq!(remote_ref.to_string(), "anthropic:claude-3-7-sonnet");
    assert!(!remote_ref.backend.is_local());

    let mock_ref = ModelRef::mock("mock-v1");
    assert_eq!(mock_ref.to_string(), "mock:mock-v1");
    assert!(mock_ref.backend.is_mock());

    let parsed = ModelRef::from_str("openai:gpt-4o")?;
    assert_eq!(parsed.backend.as_str(), "openai");
    assert_eq!(parsed.model, "gpt-4o");

    let parsed_local = ModelRef::from_str("my-local-model")?;
    assert_eq!(parsed_local.backend.as_str(), "local");
    assert_eq!(parsed_local.model, "my-local-model");
    Ok(())
}

#[test]
fn test_capability_badge_labels_and_descriptions() {
    let badges = [
        CapabilityBadge::ToolsViaPrompt,
        CapabilityBadge::SeparateReasoning,
        CapabilityBadge::ConstrainedDecoding,
        CapabilityBadge::SessionPrefixCache,
        CapabilityBadge::LocalResident,
        CapabilityBadge::RemoteApi,
        CapabilityBadge::VisionMultimodal,
    ];

    for badge in badges {
        assert_ne!(badge.as_str(), "");
        assert_ne!(badge.label(), "");
        assert_ne!(badge.description(), "");
        assert_eq!(badge.to_string(), badge.label());
    }
}

#[test]
fn test_canonical_prompt_rendering_byte_stability() {
    let registry = ToolRegistry::new(Policy::default());
    let prompt1 = render_agent_prompt(&registry, None, ToolCallingStyle::Native);
    let prompt2 = render_agent_prompt(&registry, None, ToolCallingStyle::Native);

    assert_eq!(prompt1.as_str(), prompt2.as_str());
    // Bind to the constant the template renders from: a literal here only records what the last
    // rename sweep happened to write, which is how this assertion came to demand "Flm Agent".
    assert!(
        prompt1
            .as_str()
            .contains(&format!("You are {DEFAULT_AGENT_NAME}"))
    );
    assert!(prompt1.as_str().contains("<tool_call>"));

    let custom_sys = concat!("You are ", "a specialized code generation engine.");
    let prompt_custom = render_agent_prompt(
        &registry,
        Some(custom_sys),
        ToolCallingStyle::PromptedParser,
    );
    assert!(prompt_custom.as_str().starts_with(custom_sys));
    assert!(prompt_custom.as_str().contains("Available tools:"));
}

#[test]
fn test_map_agent_messages_to_chat_tokens() {
    let msgs = vec![
        Message {
            id: MessageId::new("msg_01"),
            role: Role::User,
            content: vec![ContentPart::Text("Hello agent".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("msg_02"),
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning("thinking about math".to_owned()),
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_01"),
                    name: "calculator".to_owned(),
                    arguments: "{\"expr\":\"2+2\"}".to_owned(),
                },
            ],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("msg_03"),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: ToolCallId::new("call_01"),
                output: "{\"result\":4}".to_owned(),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        },
    ];

    let chat_msgs = map_agent_messages_to_chat(&msgs);
    assert_eq!(chat_msgs.len(), 3);
    let user_text = chat_msgs[0].text();
    let assistant_text = chat_msgs[1].text();
    let tool_text = chat_msgs[2].text();
    assert_eq!(user_text, "Hello agent");
    assert!(assistant_text.contains("<think>thinking about math</think>"));
    assert!(assistant_text.contains("<tool_call>{\"name\":\"calculator\""));
    assert!(tool_text.contains("<tool_response>{\"id\":\"call_01\""));
    assert!(tool_text.contains("{\"result\":4}"));
    assert!(tool_text.contains(",\"is_error\":false}"));
}
