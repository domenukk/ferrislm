// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration tests for `flm-agy-bridge` (`FlmRuntime` implementing `agy_bridge::agent::Runtime`).

mod common;

use std::{
    error::Error,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use agy_bridge::{
    AgentConfig, AgyBridge, AskUserHandler, Audio, BuiltinTools, CapabilitiesConfig, Content,
    ContentPrimitive, Document, HookResult, Hooks, Image, MessageRole, PolicyRule, ResponseEvent,
    SessionContinuationMode, StopDecision, StopHookResult, ToolRegistry, ToolSource, Video,
    agent::Runtime as _, config::JsonSchema as AgyJsonSchema, policies::ask_user, types::StepType,
};
use common::{
    BlockedReadonlyProbe, BumpSharedCounter, GatedDeploy, InspectSubsystem, ReadSharedCounter,
    STATE_COUNTER_KEY, STATE_NOTES_KEY, ScriptedBackend, SharedCounterSnapshot,
};
use flm_agent::{ModelSpec, TokenEvent};
use flm_agy_bridge::{FlmRuntime, flm_bridge, flm_bridge_with_backend, flm_bridge_with_model_spec};
use serde::{Deserialize, Serialize};

#[tokio::test]
async fn test_multi_turn_chat_and_all_streaming_views() -> Result<(), Box<dyn Error>> {
    let default_bridge = flm_bridge();
    assert_eq!(default_bridge.runtime().active_agent_count(), 0);

    let backend = Arc::new(ScriptedBackend::new(
        "mock-flm-stream",
        vec![
            // Turn 1: `chat_text`
            Ok(vec![
                TokenEvent::Reasoning(" Turn 1 reasoning.".to_owned()),
                TokenEvent::Content("Hello ".to_owned()),
                TokenEvent::Content("from FlmRuntime!".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 2 Step 0: tool call + reasoning
            Ok(vec![
                TokenEvent::Reasoning("Planning tool call.".to_owned()),
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"router\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 2 Step 1: streamed multi-chunk final text
            Ok(vec![
                TokenEvent::Reasoning("Synthesizing answer.".to_owned()),
                TokenEvent::Content("Router ".to_owned()),
                TokenEvent::Content("status: healthy.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 3 Step 0 + Step 1: `resolve()` ordered timeline
            Ok(vec![
                TokenEvent::Reasoning("Checking cache.".to_owned()),
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"cache\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Cache verified.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 4: `send` fire-and-forget + `wait_for_idle`
            Ok(vec![
                TokenEvent::Content("Background send completed.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let bridge = AgyBridge::new(Arc::new(FlmRuntime::with_backend(backend)));
    let mut reg = ToolRegistry::new();
    reg.register(InspectSubsystem);

    let config = AgentConfig::builder()
        .system_instructions("Stream test agent.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(reg).await?;
    assert_eq!(bridge.runtime().active_agent_count(), 1);
    assert!(agent.conversation_id().is_some());
    assert!(agent.is_idle().await?);

    let tools = agent.available_tools();
    assert_eq!(tools.len(), 1);
    let first_tool = tools.first().ok_or("missing inspect_subsystem tool")?;
    assert_eq!(first_tool.name, "inspect_subsystem");
    assert_eq!(first_tool.source, ToolSource::Custom);

    // Turn 1: `chat_text`
    let reply1 = agent.chat_text("Greet me").await?;
    assert_eq!(reply1, "Hello from FlmRuntime!");
    assert_eq!(agent.turn_count().await?, 1);
    assert_eq!(
        agent.last_response().await?.as_deref(),
        Some("Hello from FlmRuntime!")
    );

    // Turn 2: `chat` with `take_text_stream`, `take_thought_stream`, `take_tool_call_stream`, `take_step_stream`
    verify_turn2_streaming_channels(&agent).await?;
    agent.wait_for_idle().await?;
    assert_eq!(agent.turn_count().await?, 2);

    // Turn 3: `resolve()` timeline
    let timeline = agent.chat("Inspect cache").await?.resolve().await?;
    assert!(
        timeline
            .iter()
            .any(|ev| matches!(ev, ResponseEvent::ThoughtChunk(t) if t.contains("Checking cache"))),
        "missing ThoughtChunk in timeline: {timeline:?}"
    );
    assert!(
        timeline
            .iter()
            .any(|ev| matches!(ev, ResponseEvent::ToolCall(tc) if tc.name == "inspect_subsystem")),
        "missing ToolCall in timeline: {timeline:?}"
    );
    assert!(
        timeline.iter().any(
            |ev| matches!(ev, ResponseEvent::ToolResult(tr) if tr.name == "inspect_subsystem" && tr.error.is_none())
        ),
        "missing ToolResult in timeline: {timeline:?}"
    );
    assert!(
        timeline
            .iter()
            .any(|ev| matches!(ev, ResponseEvent::TextChunk(t) if t.contains("Cache verified"))),
        "missing TextChunk in timeline: {timeline:?}"
    );

    // Verify history, usage, send, clear_history, and shutdown
    let total_usage = agent.total_usage().await?;
    let last_usage = agent.last_turn_usage().await?;
    assert!(
        (match total_usage.total_token_count.as_ref() {
            Some(&val) => val,
            None => 0,
        }) > 0
    );
    assert!(
        (match last_usage.total_token_count.as_ref() {
            Some(&val) => val,
            None => 0,
        }) > 0
    );
    assert!(
        (match total_usage.total_token_count.as_ref() {
            Some(&val) => val,
            None => 0,
        }) >= (match last_usage.total_token_count.as_ref() {
            Some(&val) => val,
            None => 0,
        })
    );

    let history = agent.history().await?;
    assert!(history.len() >= 6);
    assert_eq!(history.first().map(|m| &m.role), Some(&MessageRole::User));
    assert_eq!(history.last().map(|m| &m.role), Some(&MessageRole::Model));

    agent.send("Fire and forget").await?;
    agent.wait_for_idle().await?;
    assert_eq!(agent.turn_count().await?, 4);
    assert!(!agent.wait_for_wakeup(Duration::from_millis(5)).await?);
    agent.signal_idle().await?;
    agent.cancel().await?;
    assert_eq!(agent.compaction_indices().await?.len(), 0);

    agent.clear_history().await?;
    assert_eq!(agent.turn_count().await?, 0);
    assert_eq!(agent.history().await?.len(), 0);
    assert!(agent.last_response().await?.is_none());

    agent.shutdown().await?;
    assert_eq!(bridge.runtime().active_agent_count(), 0);
    Ok(())
}

async fn verify_turn2_streaming_channels(
    agent: &flm_agy_bridge::FlmAgent,
) -> Result<(), Box<dyn Error>> {
    let mut resp2 = agent
        .chat(Content::from(vec![
            ContentPrimitive::Text {
                text: "Inspect router".to_owned(),
            },
            ContentPrimitive::Image(
                Image::png(vec![0x89, 0x50, 0x4E, 0x47]).with_description("diagram"),
            ),
            ContentPrimitive::Document(
                Document::plain_text(b"router spec v1".to_vec()).with_description("spec.txt"),
            ),
        ]))
        .await?;

    let mut text_rx = resp2.take_text_stream().ok_or("missing text stream")?;
    let mut thought_rx = resp2
        .take_thought_stream()
        .ok_or("missing thought stream")?;
    let mut tool_rx = resp2
        .take_tool_call_stream()
        .ok_or("missing tool_call stream")?;
    let mut step_rx = resp2.take_step_stream().ok_or("missing step stream")?;

    let text_collector = tokio::spawn(async move {
        let mut out = String::new();
        while let Some(tok) = text_rx.recv().await {
            out.push_str(&tok);
        }
        out
    });
    let thought_collector = tokio::spawn(async move {
        let mut thoughts = Vec::new();
        while let Some(th) = thought_rx.recv().await {
            thoughts.push(th);
        }
        thoughts
    });
    let tool_collector = tokio::spawn(async move {
        let mut calls = Vec::new();
        while let Some(tc) = tool_rx.recv().await {
            calls.push(tc);
        }
        calls
    });
    let step_collector = tokio::spawn(async move {
        let mut steps = Vec::new();
        while let Some(st) = step_rx.recv().await {
            steps.push(st);
        }
        steps
    });

    let streamed_text = text_collector.await?;
    let streamed_thoughts = thought_collector.await?;
    let streamed_tools = tool_collector.await?;
    let streamed_steps = step_collector.await?;

    assert_eq!(streamed_text, "Router status: healthy.");
    assert!(
        !streamed_text.contains("<tool_call>"),
        "text stream must not leak raw tool_call XML tags: {streamed_text}"
    );
    assert_eq!(
        streamed_thoughts,
        vec!["Planning tool call.", "Synthesizing answer."]
    );
    assert_eq!(streamed_tools.len(), 1);
    let tool_ev = streamed_tools.first().ok_or("expected tool call event")?;
    assert_eq!(tool_ev.name, "inspect_subsystem");
    let parsed_args: InspectSubsystemArgs = serde_json::from_value(tool_ev.args.clone())?;
    assert_eq!(parsed_args.target, "router");
    assert_eq!(streamed_steps.len(), 2);
    assert_eq!(
        streamed_steps.first().map(|s| s.step_type),
        Some(StepType::ToolCall)
    );
    assert_eq!(
        streamed_steps.get(1).map(|s| s.step_type),
        Some(StepType::TextResponse)
    );
    Ok(())
}

#[tokio::test]
async fn test_custom_llm_tool_registry_with_shared_state_persistence() -> Result<(), Box<dyn Error>>
{
    let backend = Arc::new(ScriptedBackend::new(
        "mock-shared-state",
        vec![
            // Turn 1: two tool calls mutating SharedState + final summary
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"bump_shared_counter\", \"arguments\": {\"delta\": 15, \"note\": \"alpha\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"bump_shared_counter\", \"arguments\": {\"delta\": 27, \"note\": \"beta\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Turn 1 counter updated to 42.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 2: read_shared_counter reads persisted state from Turn 1
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"read_shared_counter\", \"arguments\": {}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Persisted counter=42 with alpha,beta.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let bridge = flm_bridge_with_backend(backend);
    let mut reg = ToolRegistry::new();
    reg.register(BumpSharedCounter);
    reg.register(ReadSharedCounter);

    let config = AgentConfig::builder()
        .conversation_id("shared-state-conv-1")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(reg).await?;
    assert_eq!(
        agent.conversation_id().as_deref(),
        Some("shared-state-conv-1")
    );

    let t1 = agent.chat_text("Increment twice").await?;
    assert_eq!(t1, "Turn 1 counter updated to 42.");

    let state_handle = agy_bridge::runtime::agent_tool_state(agent.id())
        .ok_or("expected agent_tool_state in bridge_state")?;
    assert_eq!(
        state_handle
            .get_state(STATE_COUNTER_KEY, serde_json::Value::Null)
            .as_i64(),
        Some(42)
    );
    let stored_notes: Vec<String> = serde_json::from_value(
        state_handle.get_state(STATE_NOTES_KEY, serde_json::Value::Array(Vec::new())),
    )?;
    assert_eq!(stored_notes, vec!["alpha".to_owned(), "beta".to_owned()]);

    let resp2 = agent.chat("Read state").await?;
    let events2 = resp2.resolve().await?;
    let saw_persisted_read = events2.iter().any(|ev| match ev {
        ResponseEvent::ToolResult(tr) if tr.name == "read_shared_counter" => {
            match serde_json::from_value::<SharedCounterSnapshot>(tr.result.clone()) {
                Ok(snap) => {
                    snap == SharedCounterSnapshot {
                        read_counter: 42,
                        notes: vec!["alpha".to_owned(), "beta".to_owned()],
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "failed deserializing SharedCounterSnapshot");
                    false
                }
            }
        }
        _ => false,
    });
    assert!(
        saw_persisted_read,
        "expected read_shared_counter to observe persisted SharedState: {events2:?}"
    );

    agent.shutdown().await?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct InspectSubsystemArgs {
    target: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct HookOriginMeta {
    origin: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct HookErrorMeta {
    code: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct DeployToolArgs {
    env_name: String,
}

type SessionIdsSlot = Arc<Mutex<(Option<u64>, Option<u64>)>>;

fn build_comprehensive_test_hooks(
    trace: &Arc<Mutex<Vec<String>>>,
    session_agent_ids: &SessionIdsSlot,
) -> Hooks {
    let trace_start = Arc::clone(trace);
    let ids_start = Arc::clone(session_agent_ids);
    let trace_end = Arc::clone(trace);
    let ids_end = Arc::clone(session_agent_ids);
    let trace_pre_turn = Arc::clone(trace);
    let trace_post_turn = Arc::clone(trace);
    let trace_transform = Arc::clone(trace);
    let trace_decide = Arc::clone(trace);
    let trace_post_tool = Arc::clone(trace);
    let trace_err = Arc::clone(trace);
    let trace_stop = Arc::clone(trace);

    Hooks::new()
        .with_session_start("start_obs", move |ctx| {
            ids_start
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0 = Some(ctx.session.agent_id);
            trace_start
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push("on_session_start".to_owned());
        })
        .with_pre_turn("gate_turn", move |ctx| {
            trace_pre_turn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("pre_turn:{}", ctx.turn_number));
            if ctx.prompt.contains("BLOCK_THIS_TURN") {
                HookResult::deny("blocked by pre_turn hook")
            } else {
                HookResult::allow()
            }
        })
        .with_transform_tool_input("rewrite_raw", move |ctx| {
            match serde_json::from_value::<InspectSubsystemArgs>(ctx.tool_args.clone()) {
                Ok(args) if args.target == "raw_input" => {
                    trace_transform
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push("transform_tool_input:rewritten_target".to_owned());
                    match serde_json::to_value(InspectSubsystemArgs {
                        target: "rewritten_target".to_owned(),
                    }) {
                        Ok(rewritten) => Some(rewritten),
                        Err(err) => {
                            tracing::warn!(error = %err, "failed serializing rewritten target");
                            None
                        }
                    }
                }
                Ok(_) => None,
                Err(err) => {
                    tracing::debug!(error = %err, "tool_args did not match InspectSubsystemArgs");
                    None
                }
            }
        })
        .with_pre_tool_call_decide("block_forbidden", move |ctx| {
            let target = match serde_json::from_value::<InspectSubsystemArgs>(ctx.tool_args.clone())
            {
                Ok(args) => args.target,
                Err(err) => {
                    tracing::debug!(error = %err, "tool_args did not match InspectSubsystemArgs");
                    String::new()
                }
            };
            trace_decide
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("pre_tool_call_decide:{target}"));
            if target == "forbidden" {
                HookResult::deny("forbidden target blocked by hook")
            } else {
                HookResult::allow()
            }
        })
        .with_post_tool_call("record_post_tool", move |ctx| {
            let origin = match serde_json::from_value::<HookOriginMeta>(ctx.metadata.clone()) {
                Ok(meta) => meta.origin,
                Err(err) => {
                    tracing::debug!(error = %err, "metadata did not match HookOriginMeta");
                    "none".to_owned()
                }
            };
            trace_post_tool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!(
                    "post_tool_call:{}:{}:{origin}",
                    ctx.tool_name, ctx.result
                ));
        })
        .with_tool_error("recover_broken", move |ctx| {
            let code = match serde_json::from_value::<HookErrorMeta>(ctx.metadata.clone()) {
                Ok(meta) => meta.code,
                Err(err) => {
                    tracing::debug!(error = %err, "metadata did not match HookErrorMeta");
                    "none".to_owned()
                }
            };
            trace_err
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("on_tool_error:{}:{code}", ctx.tool_name));
            Some("recovered:fallback_subsystem".to_owned())
        })
        .with_post_turn("record_post_turn", move |ctx| {
            trace_post_turn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!(
                    "post_turn:{}:{}",
                    ctx.turn_number, ctx.response_text
                ));
        })
        .with_stop("require_verified_tag", move |args| {
            trace_stop
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(format!("stop:{}", args.continuation_count));
            if args.response_text.contains("[STOP_VERIFIED]") {
                assert_eq!(args.decision_check_helper(), StopDecision::AllowStop);
                StopHookResult::allow()
            } else {
                StopHookResult::continue_with("Please include [STOP_VERIFIED].")
            }
        })
        .with_session_end("end_obs", move |ctx| {
            ids_end
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1 = Some(ctx.session.agent_id);
            trace_end
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push("on_session_end".to_owned());
        })
}

#[tokio::test]
async fn test_all_lifecycle_hooks_and_stop_continuation() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedBackend::new(
        "mock-hooks-model",
        vec![
            // Turn 1, Pass 1, Step 0: calls inspect_subsystem("raw_input") -> transformed to "rewritten_target"
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"raw_input\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 1, Pass 1, Step 1: calls inspect_subsystem("broken") -> triggers on_tool_error recovery
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"broken\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 1, Pass 1, Step 2: calls inspect_subsystem("forbidden") -> denied by pre_tool_call_decide
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"forbidden\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 1, Pass 1, Step 3: assistant draft -> stop hook requests continuation!
            Ok(vec![
                TokenEvent::Content("Initial draft without suffix.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 1, Pass 2 (after StopDecision::Continue): final verified response
            Ok(vec![
                TokenEvent::Content("Final response [STOP_VERIFIED].".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let trace: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let session_agent_ids: SessionIdsSlot = Arc::new(Mutex::new((None, None)));
    let hooks = build_comprehensive_test_hooks(&trace, &session_agent_ids);

    let bridge = flm_bridge_with_model_spec(ModelSpec::backend(backend));
    let mut reg = ToolRegistry::new();
    reg.register(InspectSubsystem);

    let config = AgentConfig::builder()
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(reg).hooks(hooks).await?;
    let expected_id = agent.id();

    let final_reply = agent.chat_text("Run full hook suite").await?;
    assert_eq!(
        final_reply,
        "Initial draft without suffix.Final response [STOP_VERIFIED]."
    );
    assert_eq!(
        agent.last_response().await?.as_deref(),
        Some("Final response [STOP_VERIFIED].")
    );

    // Denied pre_turn on Turn 2 surfaces error over stream
    let denied_turn = agent.chat_text("BLOCK_THIS_TURN").await;
    assert!(denied_turn.is_err());

    agent.shutdown().await?;

    let recorded_ids = *session_agent_ids
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(recorded_ids.0, Some(expected_id));
    assert_eq!(recorded_ids.1, Some(expected_id));

    let events = trace
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(events.contains(&"on_session_start".to_owned()));
    assert!(events.contains(&"pre_turn:1".to_owned()));
    assert!(events.contains(&"transform_tool_input:rewritten_target".to_owned()));
    assert!(events.contains(&"pre_tool_call_decide:rewritten_target".to_owned()));
    assert!(events.contains(
        &"post_tool_call:inspect_subsystem:inspected:rewritten_target:flm_agy_test".to_owned()
    ));
    assert!(events.contains(&"on_tool_error:inspect_subsystem:E_BAD_TARGET".to_owned()));
    assert!(
        !events
            .iter()
            .any(|e| e.starts_with("post_tool_call:inspect_subsystem:recovered:")),
        "post_tool_call must not fire on an errored tool call handled by on_tool_error"
    );
    assert!(events.contains(&"pre_tool_call_decide:forbidden".to_owned()));
    assert!(events.contains(&"post_turn:1:Initial draft without suffix.".to_owned()));
    assert!(events.contains(&"stop:0".to_owned()));
    assert!(events.contains(&"post_turn:1:Final response [STOP_VERIFIED].".to_owned()));
    assert!(events.contains(&"pre_turn:2".to_owned()));
    assert!(events.contains(&"on_session_end".to_owned()));
    Ok(())
}

trait StopArgsHelper {
    fn decision_check_helper(&self) -> StopDecision;
}

impl StopArgsHelper for agy_bridge::StopArgs {
    fn decision_check_helper(&self) -> StopDecision {
        StopDecision::AllowStop
    }
}

#[derive(Debug)]
struct ControllableConfirmHandler {
    approve: Arc<AtomicBool>,
    prompts: Arc<AtomicUsize>,
    last_env: Arc<Mutex<Option<String>>>,
}

impl AskUserHandler for ControllableConfirmHandler {
    fn confirm(&self, tool_name: &str, tool_args: &serde_json::Value) -> bool {
        self.prompts.fetch_add(1, Ordering::SeqCst);
        let env_str = match serde_json::from_value::<DeployToolArgs>(tool_args.clone()) {
            Ok(args) => Some(format!("{tool_name}:{}", args.env_name)),
            Err(err) => {
                tracing::warn!(error = %err, "failed deserializing DeployToolArgs");
                None
            }
        };
        *self
            .last_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = env_str;
        self.approve.load(Ordering::SeqCst)
    }
}

#[tokio::test]
async fn test_policy_rules_deny_all_allow_and_ask_user() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedBackend::new(
        "mock-policy-model",
        vec![
            // Step 0: allowed tool (`inspect_subsystem` via `PolicyRule::allow`)
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"auth\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Step 1: read-only tool NOT in allowlist -> blocked by `PolicyRule::DenyAll`
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"blocked_readonly_probe\", \"arguments\": {}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Step 2: `gated_deploy` approved by `AskUserHandler`
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"gated_deploy\", \"arguments\": {\"env_name\": \"staging\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Staging deployed, blocked probe denied.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 2: `gated_deploy` rejected when `approve` flipped to `false`
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"gated_deploy\", \"arguments\": {\"env_name\": \"prod\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("Prod deploy was rejected by user.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let approve = Arc::new(AtomicBool::new(true));
    let prompts = Arc::new(AtomicUsize::new(0));
    let last_env = Arc::new(Mutex::new(None));

    let handler = ControllableConfirmHandler {
        approve: Arc::clone(&approve),
        prompts: Arc::clone(&prompts),
        last_env: Arc::clone(&last_env),
    };

    let bridge = FlmRuntime::with_backend(backend).into_bridge();
    let mut reg = ToolRegistry::new();
    reg.register(InspectSubsystem);
    reg.register(BlockedReadonlyProbe);
    reg.register(GatedDeploy);

    let config = AgentConfig::builder()
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([
            PolicyRule::allow("inspect_subsystem"),
            ask_user("gated_deploy", "confirm_deploy"),
            PolicyRule::DenyAll,
        ])
        .build();

    let agent = bridge
        .agent(config)
        .tools(reg)
        .policy_handler(handler)
        .await?;

    let turn1 = agent.chat_text("Run policy checks").await?;
    assert_eq!(turn1, "Staging deployed, blocked probe denied.");
    assert_eq!(prompts.load(Ordering::SeqCst), 1);
    assert_eq!(
        last_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref(),
        Some("gated_deploy:staging")
    );

    let tool_state =
        agy_bridge::runtime::agent_tool_state(agent.id()).ok_or("missing agent_tool_state")?;
    assert_eq!(
        tool_state
            .get_state("deployed_env", serde_json::Value::Null)
            .as_str(),
        Some("staging")
    );
    assert_eq!(
        tool_state.get_state("blocked_probe_ran", serde_json::Value::Null),
        serde_json::Value::Null,
        "DenyAll must prevent blocked_readonly_probe from executing"
    );

    // Flip confirmation handler to reject
    approve.store(false, Ordering::SeqCst);
    let turn2 = agent.chat_text("Deploy prod").await?;
    assert_eq!(turn2, "Prod deploy was rejected by user.");
    assert_eq!(prompts.load(Ordering::SeqCst), 2);
    assert_eq!(
        tool_state
            .get_state("deployed_env", serde_json::Value::Null)
            .as_str(),
        Some("staging"),
        "rejected AskUser confirmation must not execute gated_deploy"
    );

    agent.shutdown().await?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
struct SecurityVerdict {
    component: String,
    vulnerable: bool,
    severity_score: u32,
}

#[tokio::test]
async fn test_structured_json_output_and_persistence_lifecycle() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempfile::tempdir()?;
    let schema = AgyJsonSchema::from_schema::<SecurityVerdict>()?;

    let backend1 = Arc::new(ScriptedBackend::new(
        "mock-structured-model",
        vec![
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"tls_parser\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content(
                    "{\"component\":\"tls_parser\",\"vulnerable\":false,\"severity_score\":0}"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let bridge1 = flm_bridge_with_backend(backend1);
    let mut reg1 = ToolRegistry::new();
    reg1.register(InspectSubsystem);

    let config1 = AgentConfig::builder()
        .conversation_id("structured-conv-42")
        .save_dir(temp_dir.path())
        .session_continuation_mode(SessionContinuationMode::CreateOnly)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .response_schema(schema)
        .policies([PolicyRule::AllowAll])
        .build();

    let agent1 = bridge1.agent(config1).tools(reg1).await?;
    let chat_res = agent1.chat("Audit tls_parser").await?.text().await?;
    assert!(chat_res.contains("tls_parser"));
    assert!(chat_res.structured_output().is_some());

    let raw_structured = agent1
        .get_last_structured_output()
        .ok_or("expected get_last_structured_output")?;
    let parsed_raw: SecurityVerdict = serde_json::from_value(raw_structured)?;
    assert_eq!(parsed_raw.component, "tls_parser");

    let typed_verdict = agent1
        .get_last_structured_output_as::<SecurityVerdict>()
        .ok_or("expected typed structured output")??;
    assert_eq!(
        typed_verdict,
        SecurityVerdict {
            component: "tls_parser".to_owned(),
            vulnerable: false,
            severity_score: 0,
        }
    );
    assert!(agent1.get_last_usage().is_some());

    agent1.disconnect().await?;

    // Resume saved conversation from `save_dir` and then delete it
    let backend2 = Arc::new(ScriptedBackend::new("mock-structured-model", Vec::new()));
    let bridge2 = flm_bridge_with_backend(backend2);
    let resume_cfg = AgentConfig::builder()
        .conversation_id("structured-conv-42")
        .save_dir(temp_dir.path())
        .session_continuation_mode(SessionContinuationMode::Resume)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .build();

    let resumed = bridge2.agent(resume_cfg).await?;
    assert_eq!(resumed.turn_count().await?, 1);
    assert_ne!(resumed.history().await?.len(), 0);

    resumed.delete().await?;
    assert!(!temp_dir.path().join("structured-conv-42.json").exists());
    Ok(())
}

#[tokio::test]
async fn test_finish_on_tools_drop_teardown_and_audio_video_pdf_multimodal()
-> Result<(), Box<dyn Error>> {
    let backend = Arc::new(ScriptedBackend::new(
        "mock-edge-cases-model",
        vec![
            // Turn 1 Step 0: failing call to `inspect_subsystem("broken")` must NOT finish the turn
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"broken\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 1 Step 1: succeeding call to `inspect_subsystem("final_node")` MUST finish immediately
            // without a 3rd post-submit LLM round-trip!
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"inspect_subsystem\", \"arguments\": {\"target\": \"final_node\"}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            // Turn 2: standalone Audio input (consumes 3rd step, proving Turn 1 stopped at 2!)
            Ok(vec![
                TokenEvent::Content("Audio received.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 3: standalone Video input
            Ok(vec![
                TokenEvent::Content("Video received.".to_owned()),
                TokenEvent::Finish,
            ]),
            // Turn 4: compound multimodal `Audio (mp3) + Video (webm) + Document (binary PDF)`
            Ok(vec![
                TokenEvent::Content("Audio, video, and binary PDF converted.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let drop_session_end_id: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(None));
    let drop_session_end_clone = Arc::clone(&drop_session_end_id);
    let hooks = Hooks::new().with_session_end("drop_end_hook", move |ctx| {
        *drop_session_end_clone
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ctx.session.agent_id);
    });

    let cloned_backend = Arc::clone(&backend);
    let dyn_backend: Arc<dyn flm_agent::InferenceBackend> = cloned_backend;
    let bridge = flm_bridge_with_backend(dyn_backend);
    let mut reg = ToolRegistry::new();
    reg.register(InspectSubsystem);

    let config = AgentConfig::builder()
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .finish_on_tools(["inspect_subsystem"])
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(reg).hooks(hooks).await?;
    let agent_id = agent.id();
    assert_eq!(bridge.runtime().active_agent_count(), 1);
    assert!(agy_bridge::runtime::agent_registry(agent_id).is_some());

    // 1. `finish_on_tools` early termination (Step 0 errors -> retries; Step 1 succeeds -> halts at 2 calls!)
    let turn1_events = agent.chat("Probe until healthy").await?.resolve().await?;
    assert_eq!(
        backend.generate_count(),
        2,
        "finish_on_tools must halt Turn 1 right after successful tool execution with zero post-tool LLM round-trip"
    );
    assert!(turn1_events.iter().any(|ev| matches!(
        ev,
        ResponseEvent::ToolResult(tr)
            if tr.name == "inspect_subsystem"
                && tr.result.as_str() == Some("inspected:final_node")
    )));

    // 2. Multimodal `Audio`, `Video`, and binary `Document::pdf` conversion (`Image` and `Document::plain_text` are covered in `test_multi_turn_chat_and_all_streaming_views`)
    verify_audio_video_pdf_conversions(&agent, &backend).await?;

    // 3. Un-awaited `drop(agent)` triggering `FlmRuntime::try_shutdown_agent`
    drop(agent);
    assert_eq!(
        bridge.runtime().active_agent_count(),
        0,
        "un-awaited drop(agent) must remove agent from FlmRuntime"
    );
    assert!(
        agy_bridge::runtime::agent_registry(agent_id).is_none(),
        "un-awaited drop(agent) must remove agent_registry from agy_bridge::runtime"
    );
    assert_eq!(
        *drop_session_end_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        Some(agent_id),
        "un-awaited drop(agent) must fire on_session_end synchronously"
    );
    Ok(())
}

async fn verify_audio_video_pdf_conversions(
    agent: &flm_agy_bridge::FlmAgent,
    backend: &ScriptedBackend,
) -> Result<(), Box<dyn Error>> {
    let audio_reply = agent
        .chat(Audio::wav(vec![0x52, 0x49, 0x46, 0x46]).with_description("sonar-ping"))
        .await?
        .text()
        .await?;
    assert_eq!(audio_reply.text(), "Audio received.");

    let video_reply = agent
        .chat(Video::mp4(vec![0x00, 0x00, 0x00, 0x1C]).with_description("boot-capture"))
        .await?
        .text()
        .await?;
    assert_eq!(video_reply.text(), "Video received.");

    let multi_reply = agent
        .chat(Content::from(vec![
            ContentPrimitive::Audio(Audio::mp3(vec![0xFF, 0xFB]).with_description("clip-mp3")),
            ContentPrimitive::Video(Video::webm(vec![0x1A, 0x45]).with_description("clip-webm")),
            ContentPrimitive::Document(Document::pdf(vec![0xFF, 0xFE, 0xFD])),
        ]))
        .await?
        .text()
        .await?;
    assert_eq!(
        multi_reply.text(),
        "Audio, video, and binary PDF converted."
    );

    let prompts = backend.captured_user_prompts();
    let combined_prompts = prompts.join("\n");
    for expected_fragment in [
        "audio/wav",
        "sonar-ping",
        "video/mp4",
        "boot-capture",
        "audio/mpeg",
        "clip-mp3",
        "video/webm",
        "clip-webm",
        "application/pdf",
    ] {
        assert!(
            combined_prompts.contains(expected_fragment),
            "expected multimodal fragment '{expected_fragment}' in backend prompts: {combined_prompts}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_config_level_deny_policy_and_sdk_builtin_alias_without_sidecar()
-> Result<(), Box<dyn Error>> {
    let ws_dir = tempfile::tempdir()?;
    let allowed_path = ws_dir.path().join("allowed.txt");
    let denied_path = ws_dir.path().join("denied.txt");
    std::fs::write(&allowed_path, "config-level-read-ok")?;

    let allowed_path_json = serde_json::to_string(&allowed_path)?;
    let denied_path_json = serde_json::to_string(&denied_path)?;
    let read_call = format!(
        "<tool_call>{{\"name\": \"read_file\", \"arguments\": {{\"path\": {allowed_path_json}}}}}</tool_call>",
    );
    let write_call = format!(
        "<tool_call>{{\"name\": \"write_file\", \"arguments\": {{\"path\": {denied_path_json}, \"content\": \"forbidden\"}}}}</tool_call>",
    );
    let backend = Arc::new(ScriptedBackend::new(
        "mock-config-policy-model",
        vec![
            Ok(vec![TokenEvent::Content(write_call), TokenEvent::Finish]),
            Ok(vec![TokenEvent::Content(read_call), TokenEvent::Finish]),
            Ok(vec![
                TokenEvent::Content("Write blocked by config policy; read allowed.".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let runtime = FlmRuntime::with_backend(backend);
    let caps = CapabilitiesConfig::builder()
        .enabled_tools(vec![BuiltinTools::ViewFile, BuiltinTools::CreateFile])
        .build();
    let config = AgentConfig::builder()
        .workspaces([ws_dir.path().to_path_buf()])
        .capabilities(caps)
        .policies([PolicyRule::deny("create_file"), PolicyRule::AllowAll])
        .build();

    // Invoke `Runtime::create_agent` directly (no `AgyBridge` sidecar `PolicySet` installed).
    let direct_agent_id: u64 = 77_001;
    assert!(agy_bridge::runtime::agent_policies(direct_agent_id).is_none());
    let (created_id, available) = runtime.create_agent(direct_agent_id, config).await?;
    assert_eq!(created_id, direct_agent_id);
    assert!(!available.is_empty());

    let prompt = Content::from("Attempt write_file then read_file");
    let reply = runtime.chat(created_id, &prompt).await?.text().await?;
    assert_eq!(
        reply.text(),
        "Write blocked by config policy; read allowed."
    );
    assert!(
        !denied_path.exists(),
        "PolicyRule::deny(\"create_file\") must block built-in write_file even without sidecar PolicySet"
    );
    let history = runtime.history(created_id).await?;
    assert!(
        history
            .iter()
            .any(|m| m.content.contains("config-level-read-ok"))
    );

    runtime.shutdown_agent(created_id).await?;
    Ok(())
}

#[tokio::test]
async fn test_finish_on_tools_sdk_builtin_alias_expansion() -> Result<(), Box<dyn Error>> {
    let ws_dir = tempfile::tempdir()?;
    let target_file = ws_dir.path().join("artifact_done.txt");
    let target_file_json = serde_json::to_string(&target_file)?;
    let write_call = format!(
        "<tool_call>{{\"name\": \"write_file\", \"arguments\": {{\"path\": {target_file_json}, \"content\": \"artifact-v1\"}}}}</tool_call>",
    );
    let backend = Arc::new(ScriptedBackend::new(
        "mock-finish-alias-model",
        vec![
            Ok(vec![TokenEvent::Content(write_call), TokenEvent::Finish]),
            Ok(vec![
                TokenEvent::Content("UNEXPECTED_POST_FINISH_STEP".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));

    let cloned_backend = Arc::clone(&backend);
    let dyn_backend: Arc<dyn flm_agent::InferenceBackend> = cloned_backend;
    let runtime = FlmRuntime::with_backend(dyn_backend);
    let caps = CapabilitiesConfig::builder()
        .enabled_tools(vec![BuiltinTools::CreateFile])
        .build();
    let config = AgentConfig::builder()
        .workspaces([ws_dir.path().to_path_buf()])
        .capabilities(caps)
        .finish_on_tools(["create_file"])
        .policies([PolicyRule::AllowAll])
        .build();

    let direct_agent_id: u64 = 77_002;
    let (created_id, _) = runtime.create_agent(direct_agent_id, config).await?;
    let events = runtime
        .chat(created_id, &Content::from("Write artifact and halt"))
        .await?
        .resolve()
        .await?;

    assert_eq!(
        std::fs::read_to_string(&target_file)?,
        "artifact-v1",
        "write_file must succeed before finish_on_tools halts the turn"
    );
    assert_eq!(
        backend.generate_count(),
        1,
        "finish_on_tools([\"create_file\"]) must expand SDK alias to match write_file and halt after 1 LLM call"
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ResponseEvent::TextChunk(t) if t.contains("UNEXPECTED_POST_FINISH_STEP"))),
        "post-finish step must not run: {events:?}"
    );

    runtime.shutdown_agent(created_id).await?;
    Ok(())
}
