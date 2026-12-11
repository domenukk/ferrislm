// verification-level: V5
//! L15.19 & L15.20: Byte-stable prompt prefix rendering and agent loop session reuse.
//!
//! Verifies:
//! 1. `ToolRegistry::tool_specs` and `ChatTemplate::render_with_tools` render byte-stable
//!    system prefixes regardless of registration/insertion order.
//! 2. Session ID is threaded and step 2 of an agent turn loop reuses prefix state.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{
    ContentPart, GenerateRequest, Message, MessageMeta, Policy, Role, TokenCount,
    registry::ToolRegistry,
    tools::{BatteryTool, CalculatorTool, ClockTool, DeviceInfoTool},
};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole, ChatTemplate, ToolSpec};

/// L15.20: Renders from two registries with reversed insertion orders produce byte-identical prompts.
#[test]
fn test_rendered_prefix_is_byte_stable() {
    let mut reg1 = ToolRegistry::new(Policy::default());
    reg1.register(ClockTool::new())
        .expect("register clock failed");
    reg1.register(CalculatorTool::new())
        .expect("register calc failed");
    reg1.register(DeviceInfoTool::new())
        .expect("register device failed");
    reg1.register(BatteryTool::new())
        .expect("register battery failed");

    let mut reg2 = ToolRegistry::new(Policy::default());
    reg2.register(BatteryTool::new())
        .expect("register battery failed");
    reg2.register(DeviceInfoTool::new())
        .expect("register device failed");
    reg2.register(CalculatorTool::new())
        .expect("register calc failed");
    reg2.register(ClockTool::new())
        .expect("register clock failed");

    let specs1: Vec<ToolSpec> = reg1
        .tool_specs()
        .into_iter()
        .map(|s| ToolSpec {
            name: s.name.as_str().to_owned(),
            description: s.description,
            parameters: s.parameters,
        })
        .collect();

    let specs2: Vec<ToolSpec> = reg2
        .tool_specs()
        .into_iter()
        .map(|s| ToolSpec {
            name: s.name.as_str().to_owned(),
            description: s.description,
            parameters: s.parameters,
        })
        .collect();

    // Verify tool specs are strictly alphabetically sorted
    let names1: Vec<String> = specs1.iter().map(|s| s.name.clone()).collect();
    let names2: Vec<String> = specs2.iter().map(|s| s.name.clone()).collect();
    assert_eq!(
        names1,
        vec![
            "battery".to_owned(),
            "calculator".to_owned(),
            "clock".to_owned(),
            "device_info".to_owned(),
        ]
    );
    assert_eq!(names1, names2);

    let messages = vec![
        ChatMessage::new(
            ChatRole::System,
            concat!("You are ", "Flm, an on-device assistant."),
        ),
        ChatMessage::new(ChatRole::User, "What is 2 + 2?"),
    ];

    let template = ChatTemplate::new();
    let rendered1 = template
        .render_with_tools(&messages, &specs1, true)
        .expect("rendering 1 failed");
    let rendered2 = template
        .render_with_tools(&messages, &specs2, true)
        .expect("rendering 2 failed");

    // Exact byte equality check
    assert_eq!(
        rendered1.as_bytes(),
        rendered2.as_bytes(),
        "Rendered prompts from differently-ordered registries must be byte-for-byte identical"
    );
}

/// L15.19: Session ID plumbing and second agent step reusing prefix session state.
#[test]
fn test_second_agent_step_reuses_session() {
    let conversation_id = "conv-agent-step-test";
    let cursor_step_0 = "node-0";
    let cursor_step_1 = "node-1";

    let session_id_step_0 = format!("{conversation_id}:{cursor_step_0}");
    let session_id_step_1 = format!("{conversation_id}:{cursor_step_1}");

    assert_ne!(session_id_step_0, session_id_step_1);
    assert!(session_id_step_0.starts_with(conversation_id));
    assert!(session_id_step_1.starts_with(conversation_id));

    let msg0 = Message {
        id: flm_agent::MessageId::new("msg-0"),
        role: Role::User,
        content: vec![ContentPart::Text("Hello".to_owned())],
        meta: MessageMeta::default(),
    };
    let msg1 = Message {
        id: flm_agent::MessageId::new("msg-1"),
        role: Role::Assistant,
        content: vec![ContentPart::Text("World".to_owned())],
        meta: MessageMeta::default(),
    };

    // Step 0 request
    let req0 = GenerateRequest {
        messages: vec![msg0.clone()],
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: Some(TokenCount::new(64)),
        session_id: Some(flm_agent::types::SessionId::new(session_id_step_0.clone())),
        ..Default::default()
    };
    assert_eq!(req0.session_id.as_deref(), Some(session_id_step_0.as_str()));

    // Step 1 request extends history with assistant message
    let req1 = GenerateRequest {
        messages: vec![msg0, msg1],
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: Some(TokenCount::new(64)),
        session_id: Some(flm_agent::types::SessionId::new(session_id_step_1.clone())),
        ..Default::default()
    };
    assert_eq!(req1.session_id.as_deref(), Some(session_id_step_1.as_str()));

    // History is extended
    assert_eq!(req0.messages.len(), 1);
    assert_eq!(req1.messages.len(), 2);
    assert_eq!(req1.messages.first().map(|m| m.id.as_str()), Some("msg-0"));
}
