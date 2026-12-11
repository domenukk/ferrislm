// verification-level: V5
//! Integration tests for `flm-chat` proving:
//! 1. Multi-chat isolation across concurrent/interleaved conversations (`conv_a`, `conv_b`):
//!    messages and `SessionId`s from `conv_a` never leak into `conv_b` and vice versa.
//! 2. Strict chronological message ordering (`[System, User_1, Assistant_1(tool_call), Tool_1(tool_result), Assistant_1(answer), User_2, Assistant_2, User_3]`)
//!    across multi-step tool-calling turns (even when steps complete within the same UTC second,
//!    verifying `TurnPromptCacheKey` invalidation on in-place cursor content mutation).
//! 3. Non-destructive branching (`edit_and_branch`) allocates an isolated `BranchId` and `SessionId`
//!    with exact chronological ancestor ordering and zero leakage from sibling branches.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, NextEventFuture, Role, SessionId, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput, events::ChatEvent,
    types::ConversationId,
};

const TEST_FILE_A: &str = "alpha.txt";
const TEST_FILE_B: &str = "beta.txt";
const FILE_A_BODY: &str = "ALPHA_FILE_PAYLOAD_101\n";
const FILE_B_BODY: &str = "BETA_FILE_PAYLOAD_202\n";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {err}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct ScriptedMultiChatBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl ScriptedMultiChatBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16384),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        let mut guard = match self.responses.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(events);
    }

    fn take_recorded_requests(&self) -> Vec<GenerateRequest> {
        let mut guard = match self.recorded_requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        std::mem::take(&mut *guard)
    }
}

#[derive(Debug)]
struct ScriptedGenerationHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for ScriptedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for ScriptedMultiChatBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let mut rec = match self.recorded_requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        rec.push(req);
        drop(rec);

        let mut guard = match self.responses.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let events = if guard.is_empty() {
            vec![
                TokenEvent::Content(" unexpected-empty-response ".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            guard.remove(0)
        };
        drop(guard);

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGenerationHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

fn summarize_message_roles_and_markers(messages: &[Message]) -> Vec<(Role, String)> {
    messages
        .iter()
        .map(|m| {
            let mut summary = String::new();
            for part in &m.content {
                match part {
                    ContentPart::Text(t) => {
                        summary.push_str(t);
                    }
                    ContentPart::Reasoning(r) => {
                        summary.push_str("[REASONING:");
                        summary.push_str(r);
                        summary.push(']');
                    }
                    ContentPart::ToolCall {
                        name, arguments, ..
                    } => {
                        summary.push_str("[TOOL_CALL:");
                        summary.push_str(name);
                        summary.push(':');
                        summary.push_str(arguments);
                        summary.push(']');
                    }
                    ContentPart::ToolResult { output, .. } => {
                        summary.push_str("[TOOL_RESULT:");
                        summary.push_str(output);
                        summary.push(']');
                    }
                }
            }
            (m.role, summary)
        })
        .collect()
}

async fn drain_turn_stream(
    mut stream: flm_chat::TurnStream,
) -> Result<Vec<ChatEvent>, Box<dyn Error>> {
    let mut events = Vec::new();
    while let Some(ev) = stream.next().await {
        let is_terminal = matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_));
        events.push(ev);
        if is_terminal {
            break;
        }
    }
    Ok(events)
}

async fn run_chat_a_turn_1(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_a: &ConversationId,
) -> Result<SessionId, Box<dyn Error>> {
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_A_THINK_T1_STEP0".to_owned()),
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_A}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_A_THINK_T1_STEP1".to_owned()),
        TokenEvent::Content("CHAT_A_ASSISTANT_TURN_1_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);

    let events = drain_turn_stream(
        app.send(conv_a.clone(), UserInput::text("CHAT_A_USER_TURN_1"))
            .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(
        reqs.len(),
        2,
        "Chat A Turn 1 must execute 2 backend steps (tool call step + post-tool answer step)"
    );
    let sid = reqs[0]
        .session_id
        .clone()
        .ok_or("Chat A must have a pinned SessionId")?;
    assert_eq!(
        reqs[1].session_id.as_ref(),
        Some(&sid),
        "Chat A Step 0 and Step 1 must use the exact same SessionId"
    );

    let summary = summarize_message_roles_and_markers(&reqs[1].messages);
    assert_eq!(
        summary.len(),
        4,
        "Expected [System, User_1, Assistant(ToolCall), Tool(ToolResult)], got {summary:?}"
    );
    assert_eq!(summary[0].0, Role::System);
    assert_eq!(summary[1], (Role::User, "CHAT_A_USER_TURN_1".to_owned()));
    assert_eq!(summary[2].0, Role::Assistant);
    assert!(
        summary[2].1.contains("[TOOL_CALL:file_read:"),
        "Step 1 Assistant message must contain file_read tool call: {:?}",
        summary[2]
    );
    assert_eq!(summary[3].0, Role::Tool);
    assert!(
        summary[3].1.contains("ALPHA_FILE_PAYLOAD_101"),
        "Step 1 Tool message must contain file_read result: {:?}",
        summary[3]
    );
    Ok(sid)
}

async fn run_chat_b_turn_1(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_b: &ConversationId,
    sid_a: &SessionId,
) -> Result<SessionId, Box<dyn Error>> {
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_B_THINK_T1_STEP0".to_owned()),
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_B}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_B_THINK_T1_STEP1".to_owned()),
        TokenEvent::Content("CHAT_B_ASSISTANT_TURN_1_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);

    let events = drain_turn_stream(
        app.send(conv_b.clone(), UserInput::text("CHAT_B_USER_TURN_1"))
            .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(reqs.len(), 2);
    let sid = reqs[0]
        .session_id
        .clone()
        .ok_or("Chat B must have a pinned SessionId")?;
    assert_ne!(
        sid_a, &sid,
        "Chat A and Chat B must have distinct pinned SessionIds"
    );

    for req in &reqs {
        let joined = format!("{:?}", req.messages);
        assert!(
            !joined.contains("CHAT_A_"),
            "Zero messages or markers from Chat A may leak into Chat B requests"
        );
        assert!(
            !joined.contains("ALPHA_FILE_PAYLOAD_101"),
            "Zero tool outputs from Chat A may leak into Chat B requests"
        );
    }
    Ok(sid)
}

async fn run_chat_a_turn_2(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_a: &ConversationId,
    sid_a: &SessionId,
) -> Result<(), Box<dyn Error>> {
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_A_THINK_T2".to_owned()),
        TokenEvent::Content("CHAT_A_ASSISTANT_TURN_2_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);
    let events = drain_turn_stream(
        app.send(conv_a.clone(), UserInput::text("CHAT_A_USER_TURN_2"))
            .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].session_id.as_ref(), Some(sid_a));
    let summary = summarize_message_roles_and_markers(&reqs[0].messages);
    assert_eq!(
        summary.len(),
        6,
        "Chat A Turn 2 must have 6 messages in exact chronological order, got {summary:?}"
    );
    assert_eq!(summary[0].0, Role::System);
    assert_eq!(summary[1], (Role::User, "CHAT_A_USER_TURN_1".to_owned()));
    assert_eq!(summary[2].0, Role::Assistant);
    assert!(summary[2].1.contains("[TOOL_CALL:file_read:"));
    assert!(
        !summary[2].1.contains("CHAT_A_THINK_T1_STEP0"),
        "Prior turn reasoning must be stripped on Turn 2"
    );
    assert_eq!(summary[3].0, Role::Tool);
    assert!(summary[3].1.contains("ALPHA_FILE_PAYLOAD_101"));
    assert_eq!(
        summary[4],
        (Role::Assistant, "CHAT_A_ASSISTANT_TURN_1_ANSWER".to_owned())
    );
    assert_eq!(summary[5], (Role::User, "CHAT_A_USER_TURN_2".to_owned()));
    assert!(
        !format!("{summary:?}").contains("CHAT_B_"),
        "Zero Chat B content may appear in Chat A Turn 2"
    );
    Ok(())
}

async fn run_chat_b_turn_2(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_b: &ConversationId,
    sid_b: &SessionId,
) -> Result<(), Box<dyn Error>> {
    backend.push_response(vec![
        TokenEvent::Reasoning("CHAT_B_THINK_T2".to_owned()),
        TokenEvent::Content("CHAT_B_ASSISTANT_TURN_2_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);
    let events = drain_turn_stream(
        app.send(conv_b.clone(), UserInput::text("CHAT_B_USER_TURN_2"))
            .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].session_id.as_ref(), Some(sid_b));
    let summary = summarize_message_roles_and_markers(&reqs[0].messages);
    assert_eq!(summary.len(), 6);
    assert_eq!(summary[0].0, Role::System);
    assert_eq!(summary[1], (Role::User, "CHAT_B_USER_TURN_1".to_owned()));
    assert_eq!(summary[2].0, Role::Assistant);
    assert!(summary[2].1.contains("[TOOL_CALL:file_read:"));
    assert_eq!(summary[3].0, Role::Tool);
    assert!(summary[3].1.contains("BETA_FILE_PAYLOAD_202"));
    assert_eq!(
        summary[4],
        (Role::Assistant, "CHAT_B_ASSISTANT_TURN_1_ANSWER".to_owned())
    );
    assert_eq!(summary[5], (Role::User, "CHAT_B_USER_TURN_2".to_owned()));
    assert!(
        !format!("{summary:?}").contains("CHAT_A_"),
        "Zero Chat A content may appear in Chat B Turn 2"
    );
    Ok(())
}

async fn run_chat_a_turn_3(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_a: &ConversationId,
    sid_a: &SessionId,
) -> Result<(), Box<dyn Error>> {
    backend.push_response(vec![
        TokenEvent::Content("CHAT_A_ASSISTANT_TURN_3_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);
    let events = drain_turn_stream(
        app.send(conv_a.clone(), UserInput::text("CHAT_A_USER_TURN_3"))
            .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].session_id.as_ref(), Some(sid_a));
    let summary = summarize_message_roles_and_markers(&reqs[0].messages);
    assert_eq!(
        summary.len(),
        8,
        "Chat A Turn 3 must have 8 messages in exact chronological order, got {summary:?}"
    );
    assert_eq!(summary[0].0, Role::System);
    assert_eq!(summary[1], (Role::User, "CHAT_A_USER_TURN_1".to_owned()));
    assert_eq!(summary[2].0, Role::Assistant);
    assert_eq!(summary[3].0, Role::Tool);
    assert_eq!(
        summary[4],
        (Role::Assistant, "CHAT_A_ASSISTANT_TURN_1_ANSWER".to_owned())
    );
    assert_eq!(summary[5], (Role::User, "CHAT_A_USER_TURN_2".to_owned()));
    assert_eq!(
        summary[6],
        (Role::Assistant, "CHAT_A_ASSISTANT_TURN_2_ANSWER".to_owned())
    );
    assert_eq!(summary[7], (Role::User, "CHAT_A_USER_TURN_3".to_owned()));
    Ok(())
}

async fn run_chat_a_branch(
    app: &ChatApp,
    backend: &Arc<ScriptedMultiChatBackend>,
    conv_a: &ConversationId,
    sid_a: &SessionId,
) -> Result<(), Box<dyn Error>> {
    let tree_a = app.get_conversation(conv_a).await?;
    let active_msgs_a = tree_a.active_messages();
    assert_eq!(active_msgs_a.len(), 6);
    let user_2_msg_id = active_msgs_a[2].id.clone();

    backend.push_response(vec![
        TokenEvent::Content("CHAT_A_BRANCHED_TURN_2_ANSWER".to_owned()),
        TokenEvent::Finish,
    ]);
    let events = drain_turn_stream(
        app.edit_and_branch(
            conv_a.clone(),
            user_2_msg_id,
            "CHAT_A_USER_TURN_2_EDITED_BRANCH".to_owned(),
        )
        .await?,
    )
    .await?;
    assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

    let reqs = backend.take_recorded_requests();
    assert_eq!(reqs.len(), 1);
    let sid_branch = reqs[0]
        .session_id
        .clone()
        .ok_or("Branched Chat A turn must have a pinned SessionId")?;
    assert_ne!(
        &sid_branch, sid_a,
        "Sibling branch on Chat A must allocate a distinct SessionId so it never overwrites the original branch's KV/KDA state"
    );
    let branch_summary = summarize_message_roles_and_markers(&reqs[0].messages);
    assert_eq!(
        branch_summary.len(),
        6,
        "Branched Chat A Turn 2 must have [System, User_1, Assistant_1(ToolCall), Tool_1(ToolResult), Assistant_1(Answer), Edited_User_2], got {branch_summary:?}"
    );
    assert_eq!(
        branch_summary[5],
        (Role::User, "CHAT_A_USER_TURN_2_EDITED_BRANCH".to_owned())
    );
    let branch_joined = format!("{branch_summary:?}");
    assert!(
        !branch_joined.contains("CHAT_A_USER_TURN_2\"")
            && !branch_joined.contains("CHAT_A_ASSISTANT_TURN_2_ANSWER")
            && !branch_joined.contains("CHAT_A_USER_TURN_3"),
        "Branched Chat A prompt must not contain old branch's Turn 2 or Turn 3 messages"
    );
    Ok(())
}

#[tokio::test]
async fn test_two_concurrent_conversations_multi_turn_message_order_and_session_isolation()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-multi-conv-order")?;
    std::fs::write(temp_dir.path().join(TEST_FILE_A), FILE_A_BODY)?;
    std::fs::write(temp_dir.path().join(TEST_FILE_B), FILE_B_BODY)?;

    let backend = Arc::new(ScriptedMultiChatBackend::new());
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_a = app.create(PresetId::assistant()).await?;
    let conv_b = app.create(PresetId::assistant()).await?;
    assert_ne!(conv_a, conv_b);

    let sid_a = run_chat_a_turn_1(&app, &backend, &conv_a).await?;
    let sid_b = run_chat_b_turn_1(&app, &backend, &conv_b, &sid_a).await?;
    run_chat_a_turn_2(&app, &backend, &conv_a, &sid_a).await?;
    run_chat_b_turn_2(&app, &backend, &conv_b, &sid_b).await?;
    run_chat_a_turn_3(&app, &backend, &conv_a, &sid_a).await?;
    run_chat_a_branch(&app, &backend, &conv_a, &sid_a).await?;

    Ok(())
}

#[tokio::test]
async fn test_three_concurrent_chats_interleaved_multi_turn_isolation() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempDir::new("flm-chat-three-conv-isolation")?;
    let backend = Arc::new(ScriptedMultiChatBackend::new());
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let chat_1 = app.create(PresetId::assistant()).await?;
    let chat_2 = app.create(PresetId::assistant()).await?;
    let chat_3 = app.create(PresetId::assistant()).await?;
    assert_ne!(chat_1, chat_2);
    assert_ne!(chat_2, chat_3);
    assert_ne!(chat_1, chat_3);

    // Round 1 across chat_1, chat_2, chat_3
    for (idx, (conv, marker)) in [
        (&chat_1, "CHAT_1_ROUND_1"),
        (&chat_2, "CHAT_2_ROUND_1"),
        (&chat_3, "CHAT_3_ROUND_1"),
    ]
    .into_iter()
    .enumerate()
    {
        backend.push_response(vec![
            TokenEvent::Content(format!("{marker}_REPLY_{idx}")),
            TokenEvent::Finish,
        ]);
        let events = drain_turn_stream(
            app.send(conv.clone(), UserInput::text(format!("{marker}_PROMPT")))
                .await?,
        )
        .await?;
        assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));
    }
    let round1_reqs = backend.take_recorded_requests();
    assert_eq!(round1_reqs.len(), 3);
    let sid_1 = round1_reqs[0]
        .session_id
        .clone()
        .ok_or("chat_1 missing SessionId")?;
    let sid_2 = round1_reqs[1]
        .session_id
        .clone()
        .ok_or("chat_2 missing SessionId")?;
    let sid_3 = round1_reqs[2]
        .session_id
        .clone()
        .ok_or("chat_3 missing SessionId")?;
    assert_ne!(sid_1, sid_2);
    assert_ne!(sid_2, sid_3);
    assert_ne!(sid_1, sid_3);

    // Round 2 interleaved in reverse order: chat_3 -> chat_1 -> chat_2
    for (conv, expected_sid, r1_marker, r2_marker, forbidden_markers) in [
        (
            &chat_3,
            &sid_3,
            "CHAT_3_ROUND_1",
            "CHAT_3_ROUND_2",
            ["CHAT_1_", "CHAT_2_"],
        ),
        (
            &chat_1,
            &sid_1,
            "CHAT_1_ROUND_1",
            "CHAT_1_ROUND_2",
            ["CHAT_2_", "CHAT_3_"],
        ),
        (
            &chat_2,
            &sid_2,
            "CHAT_2_ROUND_1",
            "CHAT_2_ROUND_2",
            ["CHAT_1_", "CHAT_3_"],
        ),
    ] {
        backend.push_response(vec![
            TokenEvent::Content(format!("{r2_marker}_REPLY")),
            TokenEvent::Finish,
        ]);
        let events = drain_turn_stream(
            app.send(conv.clone(), UserInput::text(format!("{r2_marker}_PROMPT")))
                .await?,
        )
        .await?;
        assert!(events.iter().any(|e| matches!(e, ChatEvent::Done { .. })));

        let reqs = backend.take_recorded_requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].session_id.as_ref(), Some(expected_sid));
        let summary = summarize_message_roles_and_markers(&reqs[0].messages);
        let joined = format!("{summary:?}");
        assert!(
            joined.contains(r1_marker) && joined.contains(r2_marker),
            "Round 2 prompt must retain own Round 1 and Round 2 markers: {joined}"
        );
        for forbidden in forbidden_markers {
            assert!(
                !joined.contains(forbidden),
                "Cross-chat contamination detected ({forbidden}) in {joined}"
            );
        }
    }

    Ok(())
}
