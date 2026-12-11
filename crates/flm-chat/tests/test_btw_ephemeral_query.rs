// verification-level: V5
//! Acceptance test suite for `/btw <question>` ephemeral side-question mode (`L78.A.2`, `L179.B`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    error::Error,
    sync::{Arc, Mutex, PoisonError},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, SessionId, TokenCount, TokenEvent, ToolSpec,
    backend::PrefixAnchor,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, UserInput,
    slash_commands::SlashCommandOutcome,
    turn_prompt::BTW_SESSION_SCOPE_TAG,
    types::{ConversationId, PresetId},
};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 8192;
const BACKEND_MODEL_ID: &str = "qwen3-8b";
const USER_MSG_1: &str = "Read file crates/flm-cuda/src/lib.rs and check shared memory tiling.";
const ASSISTANT_MSG_1: &str =
    "Understood. Let us examine block tiling and shared memory bank conflicts in crates/flm-cuda.";
const BTW_COMMAND: &str = "/btw what does bank conflict mean in shared memory?";
const BTW_STRAY_TOOL_COMMAND: &str = "/btw try calling a tool";
const BTW_ANSWER: &str = "Shared memory bank conflicts serialize warp accesses targeting distinct addresses in one bank.";
const STRAY_TOOL_REPLY: &str = "Plain text before <tool_call>{\"name\":\"shell\",\"arguments\":{\"command\":\"echo pwn\"}}</tool_call>safe tail.";
const USER_MSG_2: &str = "Now summarize the recommended warp stride.";
const ASSISTANT_MSG_2: &str =
    "Pad shared memory rows by one element to eliminate 32-way conflicts.";

#[derive(Debug)]
struct StreamVecHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for StreamVecHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug, Clone)]
struct RecordedCall {
    session_id: Option<SessionId>,
    messages: Vec<flm_agent::Message>,
    tools: Vec<ToolSpec>,
    tool_choice: Option<flm_agent::ToolChoice>,
    prompt_tokens: Vec<u32>,
    cached_tokens: usize,
}

#[derive(Debug)]
struct PrefixTrackingBackend {
    caps: BackendCaps,
    scripted_replies: Mutex<Vec<String>>,
    session_kv_tokens: Mutex<HashMap<String, Vec<u32>>>,
    forked_pairs: Mutex<Vec<(String, String)>>,
    recorded_calls: Mutex<Vec<RecordedCall>>,
}

impl PrefixTrackingBackend {
    fn new(replies: Vec<&str>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::GpuVulkan,
            },
            scripted_replies: Mutex::new(replies.into_iter().map(str::to_owned).collect()),
            session_kv_tokens: Mutex::new(HashMap::new()),
            forked_pairs: Mutex::new(Vec::new()),
            recorded_calls: Mutex::new(Vec::new()),
        }
    }

    fn render_full_wire_prompt(messages: &[flm_agent::Message], tools: &[ToolSpec]) -> String {
        let mut out = String::new();
        for (idx, msg) in messages.iter().enumerate() {
            let role_tag = match msg.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            out.push_str("<|im_start|>");
            out.push_str(role_tag);
            out.push('\n');
            for part in &msg.content {
                if let ContentPart::Text(t) | ContentPart::Reasoning(t) = part {
                    out.push_str(t);
                }
            }
            if idx == 0 && msg.role == Role::System && !tools.is_empty() {
                out.push_str("\n# Tools\n");
                for spec in tools {
                    out.push_str(spec.name.as_str());
                    out.push(':');
                    out.push_str(&spec.parameters.to_string());
                    out.push('\n');
                }
            }
            out.push_str("<|im_end|>\n");
        }
        out
    }

    fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    fn session_snapshot(&self, sid: &str) -> Option<Vec<u32>> {
        self.session_kv_tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(sid)
            .cloned()
    }

    fn calls(&self) -> Vec<RecordedCall> {
        self.recorded_calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn forks(&self) -> Vec<(String, String)> {
        self.forked_pairs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for PrefixTrackingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        BACKEND_MODEL_ID
    }

    fn snapshot_anchor(&self, session_id: &SessionId) -> Option<PrefixAnchor> {
        let len = self
            .session_kv_tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(session_id.as_str())?
            .len();
        Some(PrefixAnchor {
            session_id: session_id.clone(),
            length: len,
        })
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        let mut kv = self
            .session_kv_tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(parent_tokens) = kv.get(parent.as_str()).cloned() else {
            return false;
        };
        kv.insert(child.as_str().to_owned(), parent_tokens);
        drop(kv);
        self.forked_pairs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((parent.as_str().to_owned(), child.as_str().to_owned()));
        true
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let rendered = Self::render_full_wire_prompt(&req.messages, &req.tools);
        let prompt_tokens = self.tokenize(&rendered);
        let reply_text = {
            let mut replies = self
                .scripted_replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if replies.is_empty() {
                String::new()
            } else {
                replies.remove(0)
            }
        };
        let reply_tokens =
            self.tokenize(&format!("<|im_start|>assistant\n{reply_text}<|im_end|>\n"));

        let cached_tokens = {
            let mut kv = self
                .session_kv_tokens
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let reused = req
                .session_id
                .as_ref()
                .and_then(|sid| kv.get(sid.as_str()))
                .map_or(0, |prev| Self::longest_common_prefix(prev, &prompt_tokens));
            if let Some(ref sid) = req.session_id {
                let mut full_seq = prompt_tokens.clone();
                full_seq.extend_from_slice(&reply_tokens);
                kv.insert(sid.as_str().to_owned(), full_seq);
            }
            reused
        };

        let total_u32 = match u32::try_from(prompt_tokens.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let cached_u32 = match u32::try_from(cached_tokens).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };

        self.recorded_calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(RecordedCall {
                session_id: req.session_id,
                messages: req.messages,
                tools: req.tools,
                tool_choice: req.tool_choice,
                prompt_tokens,
                cached_tokens,
            });

        let events = vec![
            TokenEvent::Prefill {
                cached_tokens: cached_u32,
                processed_tokens: total_u32,
                total_tokens: total_u32,
            },
            TokenEvent::Content(reply_text),
            TokenEvent::Finish,
        ];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StreamVecHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn btw_ephemeral_query_real_prefix_reuse_untouched_parent_and_zero_orphans()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let backend = Arc::new(PrefixTrackingBackend::new(vec![
        ASSISTANT_MSG_1,
        BTW_ANSWER,
        STRAY_TOOL_REPLY,
        ASSISTANT_MSG_2,
    ]));
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    app.set_model_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    )
    .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text(USER_MSG_1))
        .await?;
    while let Some(ev) = stream1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let calls_after_t1 = backend.calls();
    assert_eq!(calls_after_t1.len(), 1);
    let parent_sid = calls_after_t1[0]
        .session_id
        .clone()
        .ok_or("turn 1 must register scoped parent SessionId")?;
    let parent_kv_before_btw = backend
        .session_snapshot(parent_sid.as_str())
        .ok_or("parent KV state resident after turn 1")?;
    let tree_before_btw = app.get_conversation(&conv_id).await?;
    assert_eq!(tree_before_btw.active_messages().len(), 2);

    let mut event_rx = app.subscribe_events();
    let outcome = app.execute_slash_command(&conv_id, BTW_COMMAND).await?;
    let SlashCommandOutcome::BtwAnswer {
        question: _,
        answer,
        reused_prefix_tokens,
        reprefilled_history_tokens,
    } = outcome
    else {
        return Err(format!("expected BtwAnswer, got {outcome:?}").into());
    };
    assert_eq!(answer, BTW_ANSWER);
    assert_eq!(reused_prefix_tokens, parent_kv_before_btw.len());
    assert!(reused_prefix_tokens > 0);
    assert_eq!(reprefilled_history_tokens, 0);

    let calls_after_btw = backend.calls();
    assert_eq!(calls_after_btw.len(), 2);
    let turn1_call = &calls_after_btw[0];
    let btw_call = &calls_after_btw[1];

    assert_eq!(btw_call.messages[0].role, Role::System);
    assert_eq!(btw_call.messages[0].content, turn1_call.messages[0].content);
    assert_ne!(turn1_call.tools.len(), 0);
    assert_eq!(btw_call.tools, turn1_call.tools);
    assert_eq!(btw_call.tool_choice, None);
    assert_eq!(
        btw_call.messages[1].content,
        vec![ContentPart::Text(USER_MSG_1.to_owned())]
    );
    assert_eq!(
        btw_call.messages[2].content,
        vec![ContentPart::Text(ASSISTANT_MSG_1.to_owned())]
    );
    assert_eq!(
        &btw_call.prompt_tokens[..parent_kv_before_btw.len()],
        &parent_kv_before_btw[..]
    );

    let btw_sid = btw_call
        .session_id
        .as_ref()
        .ok_or("/btw must carry forked child SessionId")?;
    assert!(
        btw_sid
            .as_str()
            .starts_with(&format!("{}:{BTW_SESSION_SCOPE_TAG}:", parent_sid.as_str()))
    );
    assert!(!btw_sid.as_str().contains("_btw_ephemeral"));
    assert_eq!(
        backend.forks(),
        vec![(parent_sid.as_str().to_owned(), btw_sid.as_str().to_owned())]
    );

    let mut saw_btw_delta = false;
    loop {
        match event_rx.try_recv() {
            Ok(ChatEvent::BtwStreamDelta { ref text, .. }) => {
                assert_eq!(text, BTW_ANSWER);
                saw_btw_delta = true;
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, "drained event_rx");
                break;
            }
        }
    }
    assert!(saw_btw_delta, "expected ChatEvent::BtwStreamDelta event");

    let stray_outcome = app
        .execute_slash_command(&conv_id, BTW_STRAY_TOOL_COMMAND)
        .await?;
    let SlashCommandOutcome::BtwAnswer {
        answer: stray_answer,
        reused_prefix_tokens: stray_reused,
        ..
    } = stray_outcome
    else {
        return Err("expected BtwAnswer for stray tool reply".into());
    };
    assert_eq!(stray_answer, "Plain text before safe tail.");
    assert!(!stray_answer.contains("<tool_call>"));
    assert_eq!(stray_reused, parent_kv_before_btw.len());
    assert_eq!(backend.calls().len(), 3);

    let parent_kv_after_btw = backend
        .session_snapshot(parent_sid.as_str())
        .ok_or("parent KV still resident")?;
    assert_eq!(parent_kv_after_btw, parent_kv_before_btw);
    let tree_after_btw = app.get_conversation(&conv_id).await?;
    assert_eq!(tree_after_btw.nodes.len(), tree_before_btw.nodes.len());
    assert_eq!(tree_after_btw.cursor, tree_before_btw.cursor);
    assert_eq!(
        tree_after_btw.active_messages(),
        tree_before_btw.active_messages()
    );
    let listed = app.conversations(flm_chat::Page::default()).await?;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, conv_id);
    assert!(
        listed
            .iter()
            .all(|s| !s.id.as_str().contains("btw") && !s.id.as_str().contains("ephemeral"))
    );
    let ephemeral_id = ConversationId::new(format!("{conv_id}_btw_ephemeral"));
    assert!(app.get_conversation(&ephemeral_id).await.is_err());

    let mut stream2 = app.send(conv_id, UserInput::text(USER_MSG_2)).await?;
    while let Some(ev) = stream2.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let all_calls = backend.calls();
    let turn2_call = &all_calls[3];
    assert_eq!(turn2_call.session_id.as_ref(), Some(&parent_sid));
    assert_eq!(turn2_call.cached_tokens, parent_kv_before_btw.len());
    assert_eq!(&turn2_call.messages[..3], &btw_call.messages[..3]);
    Ok(())
}

#[tokio::test]
async fn btw_strips_unexecuted_tool_calls_across_all_supported_dialects_without_execution()
-> Result<(), Box<dyn Error>> {
    let dialect_cases: &[(&str, &str, &str)] = &[
        (
            "Gemma4",
            "Gemma prefix <|tool_call>call:shell{command:<|\"|>echo pwn<|\"|>}<tool_call|>gemma tail.",
            "Gemma prefix gemma tail.",
        ),
        (
            "DeepSeek3",
            "DeepSeek head <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>shell\n```json\n{\"command\":\"echo pwn\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>deepseek tail.",
            "DeepSeek head deepseek tail.",
        ),
        (
            "MiniCpmXml",
            "MiniCPM start <function name=\"shell\"><parameter name=\"command\">echo pwn</parameter></function>minicpm end.",
            "MiniCPM start minicpm end.",
        ),
        (
            "QwenXml",
            "Qwen start <tool_call>\n<function=shell>\n<parameter=command>\necho pwn\n</parameter>\n</function>\n</tool_call>qwen end.",
            "Qwen start qwen end.",
        ),
        (
            "BareQwenFuncXml",
            "Bare start <function=shell><parameter=command>echo pwn</parameter></function>bare end.",
            "Bare start bare end.",
        ),
        (
            "Harmony",
            "<|start|>assistant<|channel|>analysis<|message|>checking tools<|end|><|start|>assistant to=functions.shell<|channel|>commentary<|constrain|>json<|message|>{\"command\":\"echo pwn\"}<|call|><|start|>assistant<|channel|>final<|message|>Harmony clean side answer.<|end|>",
            "Harmony clean side answer.",
        ),
        (
            "Ministral",
            "Ministral lead [TOOL_CALLS][{\"name\":\"shell\",\"arguments\":{\"command\":\"echo pwn\"}}]ministral tail.",
            "Ministral lead ministral tail.",
        ),
        (
            "Bailing",
            "Bailing lead <|tool_code_start|>{\"name\":\"shell\",\"arguments\":{\"command\":\"echo pwn\"}}<|tool_assistantsp_start|>bailing tail.",
            "Bailing lead bailing tail.",
        ),
        (
            "BailingEndTag",
            "Bailing2 lead <|tool_code_start|>{\"name\":\"shell\",\"arguments\":{\"command\":\"echo pwn\"}}<|tool_code_end|>bailing2 tail.",
            "Bailing2 lead bailing2 tail.",
        ),
    ];

    let mut scripted = vec![ASSISTANT_MSG_1];
    scripted.extend(dialect_cases.iter().map(|&(_, raw, _)| raw));

    let dir = tempdir()?;
    let backend = Arc::new(PrefixTrackingBackend::new(scripted));
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    app.set_model_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    )
    .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut s1 = app
        .send(conv_id.clone(), UserInput::text(USER_MSG_1))
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let tree_after_t1 = app.get_conversation(&conv_id).await?;

    for &(dialect_label, _raw, expected_clean) in dialect_cases {
        let cmd = format!("/btw test {dialect_label} sanitization");
        let out = app.execute_slash_command(&conv_id, &cmd).await?;
        let SlashCommandOutcome::BtwAnswer {
            answer,
            reused_prefix_tokens,
            ..
        } = out
        else {
            return Err(format!("expected BtwAnswer for {dialect_label}, got {out:?}").into());
        };
        assert_eq!(
            answer, expected_clean,
            "dialect {dialect_label} tool-call markup was not cleanly stripped"
        );
        assert!(
            !answer.contains("shell") && !answer.contains("echo pwn"),
            "dialect {dialect_label} leaked tool payload in '{answer}'"
        );
        assert!(reused_prefix_tokens > 0, "dialect {dialect_label}");
    }

    // Confirm zero extra backend round-trips (no tool execution) and untouched parent history.
    assert_eq!(backend.calls().len(), 1 + dialect_cases.len());
    let tree_final = app.get_conversation(&conv_id).await?;
    assert_eq!(
        tree_final.active_messages(),
        tree_after_t1.active_messages()
    );
    Ok(())
}

#[tokio::test]
async fn btw_matches_parent_prefix_when_backend_disables_supports_tools()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let mut raw_backend = PrefixTrackingBackend::new(vec![ASSISTANT_MSG_1, BTW_ANSWER]);
    raw_backend.caps.supports_tools = false;
    let backend = Arc::new(raw_backend);
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let backend_clone = Arc::clone(&backend);
    let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    app.set_model_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    )
    .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut s1 = app
        .send(conv_id.clone(), UserInput::text(USER_MSG_1))
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    let out = app.execute_slash_command(&conv_id, BTW_COMMAND).await?;
    let SlashCommandOutcome::BtwAnswer {
        answer,
        reused_prefix_tokens,
        reprefilled_history_tokens,
        ..
    } = out
    else {
        return Err(format!("expected BtwAnswer, got {out:?}").into());
    };
    assert_eq!(answer, BTW_ANSWER);
    let calls = backend.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].tools.len(), 0);
    assert_eq!(calls[1].tools.len(), 0);
    assert_eq!(reused_prefix_tokens, calls[1].cached_tokens);
    assert!(reused_prefix_tokens > 0);
    assert_eq!(reprefilled_history_tokens, 0);
    Ok(())
}
