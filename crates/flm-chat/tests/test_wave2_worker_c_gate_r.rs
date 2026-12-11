// verification-level: V5
//! Gate R integration tests for Wave 2 Worker C fixes in `flm-chat`:
//! 1. `LoopVerdict::Abort` emits synthetic error `ChatEvent::ToolResult` pairing every dangling `ToolCall`.
//! 2. `PreToolUseHookVerdict::Inject` surfaces injected text in the tool result and persisted tree.
//! 3. Gemma-4 `<tool_call|>` close tag exits streaming tool-call state (`!parser.is_in_tool_call()`)
//!    and `StepToolCallIds` caches explicit provider IDs across argument deltas.
//! 4. `PresetRegistry::with_defaults()` contains only `assistant` while custom `[agents.<slug>]`
//!    profiles with `max_tokens` register and apply cleanly.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::Future,
    pin::Pin,
    sync::Arc,
};

use flm_agent::{
    ContentPart, ParserDialect, Permission, StreamingToolParser, TokenCount, Tool, ToolCallId,
    ToolError, ToolName, ToolSpec,
    hooks::{HookEvent, HookHandler, HookOutcome, HookSource},
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, MockBackend, ModelStatus, Preset, PresetId,
    PresetRegistry, UserInput,
    events::ChatEvent,
    turn_exec::StepToolCallIds,
    turn_prompt::{derive_turn_session, prepare_turn_request},
};
use flm_config::hooks::HookErrorPolicy;
use serde_json::Value;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const PROBE_TOOL_NAME: &str = "probe_read";
const INJECTED_HOOK_MARKER: &str = "[pre_hook_context] policy-verified-note";

#[derive(Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct ProbeReadArgs {
    key: String,
}

#[derive(Debug)]
struct ProbeReadTool {
    spec: ToolSpec,
}

impl ProbeReadTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec::from_schema::<ProbeReadArgs>(
                ToolName::new(PROBE_TOOL_NAME),
                "Deterministic pure read tool for Gate R loop and hook tests",
            )
            .with_idempotent(true),
        }
    }
}

impl Tool for ProbeReadTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, ToolError>> + Send + 'a>> {
        let key = args
            .get("key")
            .and_then(Value::as_str)
            .unwrap_or("missing")
            .to_owned();
        Box::pin(async move { Ok(Value::String(format!("probe_value:{key}"))) })
    }
}

#[derive(Debug)]
struct InjectPreToolUseHook {
    id: String,
    message: String,
}

impl HookHandler for InjectPreToolUseHook {
    fn source(&self) -> HookSource {
        HookSource::Project
    }

    fn priority(&self) -> i32 {
        10
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::FailTurn
    }

    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        _payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        let msg = self.message.clone();
        Box::pin(async move {
            match event {
                HookEvent::PreToolUse => HookOutcome::Inject { message: msg },
                _ => HookOutcome::Continue,
            }
        })
    }
}

async fn open_ready_app(
    dir: &std::path::Path,
    responses: Vec<String>,
    custom_profile: Option<flm_config::AgentProfileConfig>,
) -> Result<ChatApp, Box<dyn std::error::Error>> {
    let mut cfg = ChatConfig::new(dir);
    cfg.auto_title = false;
    cfg.workdir = dir.to_path_buf();
    cfg.max_turn_tokens = None;
    if let Some(profile) = custom_profile {
        cfg.agent_config.agents.upsert_profile(profile);
    }
    let backend = Arc::new(MockBackend::new(responses, 8192));
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app.register_tool(Arc::new(ProbeReadTool::new()))?;
    Ok(app)
}

#[derive(Debug)]
struct ObservedToolResult {
    ok: bool,
    preview: String,
}

#[tokio::test]
async fn gate_r_loop_abort_pairs_every_dangling_tool_call_with_synthetic_error_result() -> TestResult
{
    let dir = tempfile::tempdir()?;
    // Step 0: fresh call; Step 1: 1st repeat -> Nudge; Step 2: 2nd repeat + trailing sibling call
    // in the same wave -> LoopVerdict::Abort must pair BOTH dangling calls with error ToolResults.
    let responses = vec![
        r#"<tool_call>{"id":"call_step0","name":"probe_read","arguments":{"key":"same"}}</tool_call>"#
            .to_owned(),
        r#"<tool_call>{"id":"call_step1","name":"probe_read","arguments":{"key":"same"}}</tool_call>"#
            .to_owned(),
        concat!(
            r#"<tool_call>{"id":"call_abort_a","name":"probe_read","arguments":{"key":"same"}}</tool_call>"#,
            r#"<tool_call>{"id":"call_abort_b","name":"probe_read","arguments":{"key":"second"}}</tool_call>"#,
        )
        .to_owned(),
    ];
    let app = open_ready_app(dir.path(), responses, None).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Trigger loop abort"))
        .await?;
    let mut streamed_results: HashMap<ToolCallId, ObservedToolResult> = HashMap::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult {
                id, ok, preview, ..
            } => {
                let prev = streamed_results.insert(id, ObservedToolResult { ok, preview });
                assert!(
                    prev.is_none(),
                    "each tool call ID must receive at most one ToolResult"
                );
            }
            ChatEvent::Done { .. } | ChatEvent::Error(_) => break,
            _ => {}
        }
    }

    for abort_id in [
        ToolCallId::new("call_abort_a"),
        ToolCallId::new("call_abort_b"),
    ] {
        let observed = streamed_results
            .get(&abort_id)
            .ok_or_else(|| format!("missing synthetic abort ToolResult for {abort_id}"))?;
        assert!(
            !observed.ok,
            "synthetic abort ToolResult for {abort_id} must have ok=false"
        );
        assert!(
            observed.preview.to_ascii_lowercase().contains("loop")
                || observed.preview.to_ascii_lowercase().contains("aborted"),
            "unexpected abort preview for {abort_id}: {}",
            observed.preview
        );
    }

    let tree = app.get_conversation(&conv_id).await?;
    let mut tool_call_ids = HashSet::new();
    let mut tool_result_ids = HashSet::new();
    for msg in tree.active_messages() {
        for part in &msg.content {
            match part {
                ContentPart::ToolCall { id, .. } => {
                    assert!(
                        tool_call_ids.insert(id.clone()),
                        "duplicate ToolCall id in active messages: {id}"
                    );
                }
                ContentPart::ToolResult { id, .. } => {
                    assert!(
                        tool_result_ids.insert(id.clone()),
                        "duplicate ToolResult id in active messages: {id}"
                    );
                }
                _ => {}
            }
        }
    }
    assert!(
        tool_call_ids.contains(&ToolCallId::new("call_abort_a"))
            && tool_call_ids.contains(&ToolCallId::new("call_abort_b")),
        "aborted step tool calls must be present in tree: {tool_call_ids:?}"
    );
    assert_eq!(
        tool_call_ids, tool_result_ids,
        "every ToolCall in active tree must have a paired ToolResult after LoopVerdict::Abort"
    );
    app.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn gate_r_pre_tool_use_hook_inject_surfaces_text_in_tool_result() -> TestResult {
    let dir = tempfile::tempdir()?;
    let responses = vec![
        r#"<tool_call>{"id":"call_inject_0","name":"probe_read","arguments":{"key":"alpha"}}</tool_call>"#
            .to_owned(),
        "Completed with injected hook context.".to_owned(),
    ];
    let app = open_ready_app(dir.path(), responses, None).await?;
    app.register_hook(Box::new(InjectPreToolUseHook {
        id: "pre_tool_inject_gate_r".to_owned(),
        message: INJECTED_HOOK_MARKER.to_owned(),
    }))
    .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Read alpha with hook"))
        .await?;
    let mut observed_preview: Option<String> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult {
                id, ok, preview, ..
            } if id.as_str() == "call_inject_0" => {
                assert!(ok, "tool call with Inject hook must succeed");
                observed_preview = Some(preview);
            }
            ChatEvent::Done { .. } | ChatEvent::Error(_) => break,
            _ => {}
        }
    }
    let streamed_preview = observed_preview.ok_or("expected ToolResult for call_inject_0")?;
    assert!(
        streamed_preview.contains("probe_value:alpha"),
        "tool output missing from preview: {streamed_preview}"
    );
    assert!(
        streamed_preview.contains(INJECTED_HOOK_MARKER),
        "PreToolUseHookVerdict::Inject message must surface in streamed ToolResult: {streamed_preview}"
    );

    let tree = app.get_conversation(&conv_id).await?;
    let persisted_match = tree.active_messages().iter().any(|msg| {
        msg.content.iter().any(|part| {
            matches!(
                part,
                ContentPart::ToolResult { id, output, is_error, .. }
                    if id.as_str() == "call_inject_0"
                        && !*is_error
                        && output.contains("probe_value:alpha")
                        && output.contains(INJECTED_HOOK_MARKER)
            )
        })
    });
    assert!(
        persisted_match,
        "persisted tree ToolResult must contain PreToolUseHookVerdict::Inject text"
    );
    app.shutdown().await?;
    Ok(())
}

#[test]
fn gate_r_gemma4_close_tag_exits_tool_call_state_and_caches_streaming_ids() {
    let mut parser = StreamingToolParser::new().with_dialect(ParserDialect::Gemma4);
    let open_events = parser.push("<|tool_call>call:probe_read{key:");
    assert!(
        parser.is_in_tool_call(),
        "Gemma-4 parser must be inside tool call before <tool_call|>; events={open_events:?}"
    );
    let close_events = parser.push("<|\"|>alpha<|\"|>}<tool_call|> ready");
    assert!(
        !parser.is_in_tool_call(),
        "Gemma-4 <tool_call|> close tag must exit tool-call state; events={close_events:?}"
    );
    assert!(
        close_events
            .iter()
            .any(|ev| matches!(ev, flm_agent::StreamEvent::ToolCall(delta) if delta.is_complete)),
        "Gemma-4 close tag must emit a completed ToolCall delta: {close_events:?}"
    );
    assert!(
        close_events.iter().any(
            |ev| matches!(ev, flm_agent::StreamEvent::Content(text) if text.contains("ready"))
        ),
        "trailing content after Gemma-4 <tool_call|> must flush cleanly: {close_events:?}"
    );

    let mut step_ids = StepToolCallIds::for_step(2);
    let full_text = r#"<tool_call>{"id":"toolu_cached_99","name":"probe_read","arguments":{"key":"a"}}</tool_call>"#;
    let first = step_ids.resolve_streaming_id(2, full_text);
    assert_eq!(first, ToolCallId::new("toolu_cached_99"));
    // Subsequent deltas for the same call_index return the cached ID without rescanning text.
    let cached = step_ids.resolve_streaming_id(2, "");
    assert_eq!(cached, ToolCallId::new("toolu_cached_99"));
}

#[tokio::test]
async fn gate_r_preset_registry_defaults_to_assistant_only_and_applies_custom_agent_max_tokens()
-> TestResult {
    let registry = PresetRegistry::with_defaults();
    let defaults = registry.list();
    assert_eq!(
        defaults.len(),
        1,
        "PresetRegistry::with_defaults() must contain only assistant, got: {defaults:?}"
    );
    assert_eq!(defaults[0].id, PresetId::assistant());
    for removed in [
        "coder",
        "concise",
        "thinking-on",
        "thinking_on",
        "rust_ace",
        "code_architect",
    ] {
        assert!(
            registry.get(&PresetId::new(removed)).is_none(),
            "removed gimmicky built-in preset '{removed}' must not be in PresetRegistry::with_defaults()"
        );
    }

    let custom_id = PresetId::new("custom_analyst");
    let custom_profile = flm_config::AgentProfileConfig {
        name: "Custom Analyst".to_owned(),
        description: "Focused analytical profile".to_owned(),
        mode: flm_config::AgentProfileMode::Primary,
        model: None,
        temperature: Some(0.15),
        top_p: Some(0.88),
        thinking_budget: Some(1024),
        max_tokens: Some(6144),
        max_steps: Some(7),
        execution_mode: None,
        allow_file_mutations: false,
        allowed_tools: Vec::new(),
        denied_tools: Vec::new(),
        permissions: BTreeMap::new(),
        system_prompt: Some("Analyze invariants with minimal prose.".to_owned()),
        source_path: None,
        isolation: flm_config::AgentIsolationMode::None,
        memory_scope: flm_config::AgentMemoryScope::None,
        background: false,
        effort: None,
    };
    let built = Preset::from_agent_profile(&custom_id, &custom_profile);
    let base = Preset::default_assistant();
    assert_eq!(built.max_tokens, Some(6144));
    assert_eq!(built.top_k, base.top_k);
    assert_eq!(built.min_p, base.min_p);
    assert!(built.thinking_enabled);

    let dir = tempfile::tempdir()?;
    let app = open_ready_app(
        dir.path(),
        vec!["ok".to_owned()],
        Some(flm_config::AgentProfileConfig {
            name: "custom_analyst".to_owned(),
            ..custom_profile
        }),
    )
    .await?;

    let conv_custom = app.create(custom_id.clone()).await?;
    let mut tree_custom = app.get_conversation(&conv_custom).await?;
    tree_custom.append_user_message("Check max_tokens".to_owned(), Vec::new())?;
    let session = derive_turn_session(app.inner(), &custom_id, &tree_custom, None).await;
    let req = prepare_turn_request(app.inner(), &custom_id, &tree_custom, None).await;
    assert_eq!(session.preset.max_tokens, Some(6144));
    assert_eq!(req.max_tokens, Some(TokenCount::new(6144)));
    assert!((req.temperature - 0.15).abs() < 1e-5);
    assert!((req.top_p - 0.88).abs() < 1e-5);
    assert_eq!(req.top_k, base.top_k.map(|k| k as usize));
    assert_eq!(req.min_p, base.min_p);

    // Removed legacy preset slug falls back cleanly to assistant.
    let legacy_id = PresetId::new("rust_ace");
    let conv_legacy = app.create(legacy_id.clone()).await?;
    let mut tree_legacy = app.get_conversation(&conv_legacy).await?;
    tree_legacy.append_user_message("Legacy check".to_owned(), Vec::new())?;
    let legacy_session = derive_turn_session(app.inner(), &legacy_id, &tree_legacy, None).await;
    assert_eq!(legacy_session.preset.id, PresetId::assistant());

    app.shutdown().await?;
    Ok(())
}
