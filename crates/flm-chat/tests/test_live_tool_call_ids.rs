// verification-level: V5
#![forbid(unsafe_code)]
//! Live tool call identity (`L172.C.5`): every streamed `ChatEvent::ToolCall` delta carries the
//! call's final ID and its full registered name, so the `ChatEvent::ToolResult` that ends the call
//! resolves the card the UI opened from the first delta (the Dart `ChatState` matches by exact ID).
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, ToolCallId,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId,
    UserInput,
};

const PROBE_FILE: &str = "probe.txt";
const PROBE_CONTENT: &str = "ferris-ok-42";
const FINAL_ANSWER: &str = "The file says ferris-ok-42.";
const WRITE_TOOL: &str = "file_write";
const READ_TOOL: &str = "file_read";
/// Shared prefix of [`WRITE_TOOL`] and [`READ_TOOL`] that a tokenizer can emit as its own chunk.
const AMBIGUOUS_NAME_PREFIX: &str = "file";
const CONTEXT_TOKENS: u32 = 8192;
const TURN_TIMEOUT: Duration = Duration::from_secs(30);

/// Token chunks for each generation step. Every tool call name is split right after
/// [`AMBIGUOUS_NAME_PREFIX`], the way Bailing streamed `<tool_call>file` + `_write…` on device.
fn scripted_steps() -> VecDeque<Vec<String>> {
    VecDeque::from([
        vec![
            format!("<tool_call>{AMBIGUOUS_NAME_PREFIX}"),
            format!("_write\n<arg_key>path</arg_key>\n<arg_value>{PROBE_FILE}</arg_value>\n"),
            format!(
                "<arg_key>content</arg_key>\n<arg_value>{PROBE_CONTENT}</arg_value>\n</tool_call>"
            ),
        ],
        vec![
            format!("<tool_call>{AMBIGUOUS_NAME_PREFIX}"),
            format!(
                "_read\n<arg_key>path</arg_key>\n<arg_value>{PROBE_FILE}</arg_value>\n</tool_call>"
            ),
        ],
        vec![FINAL_ANSWER.to_owned()],
    ])
}

#[derive(Debug)]
struct ChunkHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for ChunkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

/// Streams one scripted step per `generate` call, one `TokenEvent::Content` per chunk.
#[derive(Debug)]
struct ChunkedStepBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<Vec<String>>>,
}

impl InferenceBackend for ChunkedStepBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let chunks = self
            .steps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| vec![FINAL_ANSWER.to_owned()]);
        let mut events: VecDeque<TokenEvent> =
            chunks.into_iter().map(TokenEvent::Content).collect();
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(ChunkHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

/// What the turn stream showed for one tool call ID, in arrival order.
#[derive(Debug, Default)]
struct ObservedCall {
    live_names: Vec<String>,
    result: Option<(bool, String)>,
}

#[derive(Debug, Default)]
struct ObservedTurn {
    calls: Vec<(ToolCallId, ObservedCall)>,
    done: bool,
}

impl ObservedTurn {
    fn entry(&mut self, id: &ToolCallId) -> &mut ObservedCall {
        let pos = if let Some(pos) = self.calls.iter().position(|(seen, _)| seen == id) {
            pos
        } else {
            self.calls.push((id.clone(), ObservedCall::default()));
            self.calls.len() - 1
        };
        &mut self.calls[pos].1
    }
}

#[tokio::test]
async fn test_live_tool_call_deltas_carry_final_id_and_full_registered_name() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();

    let backend: Arc<dyn InferenceBackend> = Arc::new(ChunkedStepBackend {
        caps: BackendCaps {
            supports_reasoning: false,
            supports_tools: true,
            max_context_length: TokenCount::new(CONTEXT_TOKENS),
            execution_path: ExecutionPath::Mock,
        },
        steps: Mutex::new(scripted_steps()),
    });
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text(format!(
                "Create {PROBE_FILE} containing {PROBE_CONTENT}, then read the file back."
            )),
        )
        .await
        .expect("start turn");

    let mut observed = ObservedTurn::default();
    let collect = async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::ApprovalRequest { id, .. } => {
                    app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                        .await
                        .expect("approve tool call");
                }
                ChatEvent::ToolCall { id, name, .. } => {
                    let call = observed.entry(&id);
                    assert!(
                        call.result.is_none(),
                        "live ToolCall delta for {id:?} arrived after its ToolResult"
                    );
                    call.live_names.push(name.as_str().to_owned());
                }
                ChatEvent::ToolResult {
                    id, ok, preview, ..
                } => {
                    let call = observed.entry(&id);
                    assert!(
                        !call.live_names.is_empty(),
                        "ToolResult {id:?} has no live ToolCall card to resolve"
                    );
                    call.result = Some((ok, preview));
                }
                ChatEvent::Done { .. } => {
                    observed.done = true;
                    break;
                }
                ChatEvent::Error(err) => panic!("turn failed: {err:?}"),
                _ => {}
            }
        }
    };
    tokio::time::timeout(TURN_TIMEOUT, collect)
        .await
        .expect("turn finishes within the timeout");

    assert!(observed.done, "turn must end with Done");
    let expected = [WRITE_TOOL, READ_TOOL];
    assert_eq!(
        observed.calls.len(),
        expected.len(),
        "one live card per tool call, keyed by its final ID: {observed:#?}"
    );
    for ((id, call), expected_name) in observed.calls.iter().zip(expected) {
        assert!(
            call.live_names.iter().all(|name| name == expected_name),
            "every live delta of {id:?} must name {expected_name}, never the prefix \
             {AMBIGUOUS_NAME_PREFIX:?}: {:?}",
            call.live_names
        );
        let Some((ok, preview)) = &call.result else {
            panic!("live card {id:?} ({expected_name}) never received its ToolResult");
        };
        assert!(*ok, "{expected_name} must succeed: {preview}");
    }
    let Some((_, second_call)) = observed.calls.get(1) else {
        panic!("expected second tool call in observed.calls: {observed:#?}");
    };
    let Some((_, read_preview)) = &second_call.result else {
        panic!("expected ToolResult on second tool call: {second_call:#?}");
    };
    assert!(
        read_preview.contains(PROBE_CONTENT),
        "file_read must return the written content: {read_preview}"
    );

    let tree = app
        .get_conversation(&conv_id)
        .await
        .expect("load conversation");
    let mut tree_calls = Vec::new();
    let mut tree_result_ids = Vec::new();
    for node in tree.path_to_cursor() {
        for part in &node.message.content {
            match part {
                ContentPart::ToolCall { id, name, .. } => {
                    tree_calls.push((id.clone(), name.clone()));
                }
                ContentPart::ToolResult { id, .. } => tree_result_ids.push(id.clone()),
                ContentPart::Text(_) | ContentPart::Reasoning(_) => {}
            }
        }
    }
    let live_calls: Vec<(ToolCallId, String)> = observed
        .calls
        .iter()
        .zip(expected)
        .map(|((id, _), name)| (id.clone(), name.to_owned()))
        .collect();
    assert_eq!(
        tree_calls, live_calls,
        "persisted tool calls must keep the live IDs and full names"
    );
    let live_ids: Vec<ToolCallId> = live_calls.into_iter().map(|(id, _)| id).collect();
    assert_eq!(
        tree_result_ids, live_ids,
        "persisted tool results must reference the live tool call IDs"
    );
}
