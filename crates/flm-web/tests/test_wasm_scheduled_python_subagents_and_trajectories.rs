// verification-level: V5
//! Host + real headless Chrome Dedicated Worker (`wasm32`) Gate R verification for:
//! 1. Truly async `wasm32` scheduled Python scripts (`wasm_bindgen_futures::spawn_local`) executing
//!    `llm.complete(...)` and `agent.run(..., wait=True)` over an async `JsFuture`-yielding backend
//!    without blocking the single-threaded browser Dedicated Worker.
//! 2. Automatic `OpfsChatStore` -> `WebTerminalSession` trajectory hydration (`list_trajectories`,
//!    `grep_trajectories`, `conversation_search`, `read_trajectory_slice`) and deletion cleanup.
//! 3. Per-conversation OPFS wakeup pumping (`send_message(to=<opfs_conv_id>)` ->
//!    `flm_pump_shared_terminal_wakeups_json` -> durable `WebPersistedQueuedTurn` in OPFS ->
//!    `chat_store_dequeue_turn` round-trip).
#![cfg(test)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, NextEventFuture, TokenCount, TokenEvent,
    terminal::sandboxed_session::{
        clear_shared_web_terminal_backend, set_shared_web_terminal_backend,
        tick_shared_web_terminal_timers, try_dispatch_web_terminal_rpc,
    },
};
use flm_web::{
    WEB_CHAT_STORE_SCHEMA_VERSION, WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED, WebChatStoreSnapshot,
    WebPersistedConversation, WebPersistedNodeStatus, WebPersistedQueuedTurn,
    WebPersistedSessionState, WebPersistedTrajectoryNode, WebTrajectoryWakeupPumpResponse,
    flm_chat_store_dispatch_json, flm_pump_shared_terminal_wakeups_json,
    pump_shared_web_terminal_wakeups,
};
use futures::future::LocalBoxFuture;
use serde::{Deserialize, Serialize};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

const CONV_ALPHA_ID: &str = "conv-web-sched-alpha";
const CONV_BETA_ID: &str = "conv-web-sched-beta";
const ALPHA_TITLE: &str = "Web Alpha Incident";
const BETA_TITLE: &str = "Web Beta Deployment";
const ALPHA_SENTINEL: &str = "WEB-ALPHA-7731";
const BETA_SENTINEL: &str = "WEB-BETA-4402";
const LLM_TRIGGER_PHRASE: &str = "PING_WEB_ASYNC";
const LLM_REPLY_SENTINEL: &str = "WEB_ASYNC_LLM_OK";
const SUBAGENT_TRIGGER_PHRASE: &str = "Audit WEB-ALPHA-7731";
const SUBAGENT_REPLY_SENTINEL: &str = "WEB_SUBAGENT_AUDIT_OK_7731";
const INJECTED_FOLLOWUP_TEXT: &str = "Scheduled Web follow-up for WEB-ALPHA-7731";
const MODEL_WEB_LOCAL: &str = "web-qwen-local";
const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const RPC_TYPE_CHAT_STORE_SAVE: &str = "chat_store_save";
const RPC_TYPE_CHAT_STORE_UPSERT: &str = "chat_store_upsert";
const RPC_TYPE_CHAT_STORE_DELETE: &str = "chat_store_delete";
const RPC_TYPE_CHAT_STORE_DEQUEUE: &str = "chat_store_dequeue_turn";
const RPC_TYPE_TOOL_CALL: &str = "tool_call";
const TOOL_SCHEDULE: &str = "schedule";
const TOOL_LIST_TRAJECTORIES: &str = "list_trajectories";
const STATUS_OK: &str = "ok";
const ACK_CHAT_STORE: &str = "chat_store_ack";
const SCHED_LABEL_AUDIT: &str = "web-sched-audit";
const SCHEDULED_OK_MARKER: &str = "WEB_SCHED_AUDIT_OK";
const PEER_AGENT_MESSAGE_TAG: &str = "<peer_agent_message";
const JSON_IS_ERROR_TRUE: &str = r#""is_error":true"#;

#[cfg(not(target_arch = "wasm32"))]
fn block_on_local(fut: LocalBoxFuture<'static, ()>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut);
}

fn yield_microtasks() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(target_arch = "wasm32")]
        {
            let promise = js_sys::Promise::resolve(&wasm_bindgen::JsValue::UNDEFINED);
            match wasm_bindgen_futures::JsFuture::from(promise).await {
                Ok(_) => {}
                Err(err) => panic!("microtask yield failed: {err:?}"),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }
    })
}

#[derive(Debug)]
struct AsyncScriptedWebBackend {
    caps: BackendCaps,
    calls: AtomicUsize,
}

impl AsyncScriptedWebBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::CpuReference,
            },
            calls: AtomicUsize::new(0),
        }
    }

    fn reply_for(messages: &[Message]) -> &'static str {
        let mut combined = String::new();
        for msg in messages {
            for part in &msg.content {
                if let ContentPart::Text(text) = part {
                    combined.push_str(text);
                    combined.push('\n');
                }
            }
        }
        if combined.contains(LLM_TRIGGER_PHRASE) {
            LLM_REPLY_SENTINEL
        } else if combined.contains(SUBAGENT_TRIGGER_PHRASE) {
            SUBAGENT_REPLY_SENTINEL
        } else {
            STATUS_OK
        }
    }
}

#[cfg(target_arch = "wasm32")]
async fn yield_via_browser_promise_send() {
    let (tx, rx) = futures::channel::oneshot::channel::<()>();
    wasm_bindgen_futures::spawn_local(async move {
        let promise = js_sys::Promise::resolve(&wasm_bindgen::JsValue::UNDEFINED);
        if let Err(err) = wasm_bindgen_futures::JsFuture::from(promise).await {
            panic!("async browser promise yield failed: {err:?}");
        }
        if tx.send(()).is_err() {
            tracing::trace!("browser promise yield receiver dropped");
        }
    });
    rx.await.expect("browser promise yield sender dropped");
}

#[derive(Debug)]
struct AsyncScriptedWebHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for AsyncScriptedWebHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move {
            #[cfg(not(target_arch = "wasm32"))]
            tokio::task::yield_now().await;
            #[cfg(target_arch = "wasm32")]
            yield_via_browser_promise_send().await;
            next
        })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for AsyncScriptedWebBackend {
    fn model_id(&self) -> &'static str {
        MODEL_WEB_LOCAL
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let reply = Self::reply_for(&req.messages).to_owned();
        Box::pin(async move {
            #[cfg(not(target_arch = "wasm32"))]
            tokio::task::yield_now().await;
            #[cfg(target_arch = "wasm32")]
            yield_via_browser_promise_send().await;
            let mut events = VecDeque::new();
            events.push_back(TokenEvent::Content(reply));
            events.push_back(TokenEvent::Finish);
            let handle: Box<dyn GenerationHandle> = Box::new(AsyncScriptedWebHandle { events });
            Ok(handle)
        })
    }
}

#[derive(Serialize)]
struct ChatStoreSaveReq<'a> {
    #[serde(rename = "type")]
    msg_type: &'a str,
    request_id: u64,
    snapshot: WebChatStoreSnapshot,
}

#[derive(Serialize)]
struct ChatStoreUpsertReq<'a> {
    #[serde(rename = "type")]
    msg_type: &'a str,
    request_id: u64,
    conversation: WebPersistedConversation,
    session: WebPersistedSessionState,
}

#[derive(Serialize)]
struct ChatStoreDeleteReq<'a> {
    #[serde(rename = "type")]
    msg_type: &'a str,
    request_id: u64,
    conversation_id: &'a str,
}

#[derive(Serialize)]
struct ChatStoreDequeueReq<'a> {
    #[serde(rename = "type")]
    msg_type: &'a str,
    request_id: u64,
    conversation_id: &'a str,
}

#[derive(Serialize)]
struct ToolCallReq<'a, P> {
    #[serde(rename = "type")]
    msg_type: &'a str,
    request_id: u64,
    tool_name: &'a str,
    params: P,
}

#[derive(Serialize)]
struct SchedulePythonParams<'a> {
    delay_seconds: u64,
    label: &'a str,
    python_code: &'a str,
}

#[derive(Serialize)]
struct EmptyToolParams {}

#[derive(Deserialize)]
struct ToolCallEnvelope<R> {
    status: String,
    result: R,
}

#[derive(Deserialize)]
struct ScheduleReply {
    status: String,
    fire_at_unix_ms: u64,
}

#[derive(Deserialize)]
struct ListTrajectoriesReply {
    output: String,
}

#[derive(Deserialize)]
struct DequeueTurnResponse {
    conversation_id: String,
    queued_turn: Option<WebPersistedQueuedTurn>,
}

fn build_conversation(
    id: &str,
    title: &str,
    sentinel: &str,
    ts_ms: u64,
) -> WebPersistedConversation {
    WebPersistedConversation {
        id: id.to_owned(),
        title: title.to_owned(),
        created_at_ms: ts_ms,
        updated_at_ms: ts_ms + 1_000,
        active_leaf_id: Some(format!("{id}-a1")),
        nodes: vec![
            WebPersistedTrajectoryNode {
                id: format!("{id}-u1"),
                role: ROLE_USER.to_owned(),
                content: format!("Remember deployment sentinel {sentinel}"),
                status: WebPersistedNodeStatus::Completed,
                created_at_ms: ts_ms,
                ..WebPersistedTrajectoryNode::default()
            },
            WebPersistedTrajectoryNode {
                id: format!("{id}-a1"),
                parent_id: Some(format!("{id}-u1")),
                role: ROLE_ASSISTANT.to_owned(),
                content: format!("Confirmed stored sentinel {sentinel}."),
                status: WebPersistedNodeStatus::Completed,
                created_at_ms: ts_ms + 500,
                model_id: Some(MODEL_WEB_LOCAL.to_owned()),
                ..WebPersistedTrajectoryNode::default()
            },
        ],
        ..WebPersistedConversation::default()
    }
}

fn seed_two_opfs_conversations() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let reset_req = serde_json::to_string(&ChatStoreSaveReq {
            msg_type: RPC_TYPE_CHAT_STORE_SAVE,
            request_id: 1,
            snapshot: WebChatStoreSnapshot {
                schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
                session: WebPersistedSessionState::default(),
                conversations: BTreeMap::new(),
            },
        })
        .expect("serialize reset request");
        let reset_ack = flm_chat_store_dispatch_json(reset_req).await;
        assert!(reset_ack.contains(ACK_CHAT_STORE), "reset ack: {reset_ack}");

        let alpha_conv = build_conversation(
            CONV_ALPHA_ID,
            ALPHA_TITLE,
            ALPHA_SENTINEL,
            1_720_000_000_000,
        );
        let beta_conv =
            build_conversation(CONV_BETA_ID, BETA_TITLE, BETA_SENTINEL, 1_720_000_010_000);

        for (req_id, conv) in [(2_u64, alpha_conv), (3_u64, beta_conv)] {
            let upsert_req = serde_json::to_string(&ChatStoreUpsertReq {
                msg_type: RPC_TYPE_CHAT_STORE_UPSERT,
                request_id: req_id,
                conversation: conv,
                session: WebPersistedSessionState::default(),
            })
            .expect("serialize upsert");
            let ack = flm_chat_store_dispatch_json(upsert_req).await;
            assert!(ack.contains(ACK_CHAT_STORE), "upsert ack: {ack}");
        }
    })
}

fn verify_delete_removes_alpha_and_cleanup() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let del_alpha = serde_json::to_string(&ChatStoreDeleteReq {
            msg_type: RPC_TYPE_CHAT_STORE_DELETE,
            request_id: 12,
            conversation_id: CONV_ALPHA_ID,
        })
        .expect("serialize delete alpha");
        let del_ack = flm_chat_store_dispatch_json(del_alpha).await;
        assert!(del_ack.contains(ACK_CHAT_STORE), "delete ack: {del_ack}");

        let list_req = serde_json::to_string(&ToolCallReq {
            msg_type: RPC_TYPE_TOOL_CALL,
            request_id: 13,
            tool_name: TOOL_LIST_TRAJECTORIES,
            params: EmptyToolParams {},
        })
        .expect("serialize list_trajectories");
        let list_raw =
            try_dispatch_web_terminal_rpc(&list_req).expect("list_trajectories RPC handled");
        let list_env: ToolCallEnvelope<ListTrajectoriesReply> =
            serde_json::from_str(&list_raw).expect("decode list_trajectories");
        assert!(
            !list_env.result.output.contains(CONV_ALPHA_ID),
            "deleted conversation should be removed from mailbox hub: {}",
            list_env.result.output
        );
        assert!(
            list_env.result.output.contains(CONV_BETA_ID),
            "remaining conversation should stay hydrated: {}",
            list_env.result.output
        );

        let del_beta = serde_json::to_string(&ChatStoreDeleteReq {
            msg_type: RPC_TYPE_CHAT_STORE_DELETE,
            request_id: 14,
            conversation_id: CONV_BETA_ID,
        })
        .expect("serialize delete beta");
        let del_beta_ack = flm_chat_store_dispatch_json(del_beta).await;
        assert!(
            del_beta_ack.contains(ACK_CHAT_STORE),
            "delete beta ack: {del_beta_ack}"
        );
        clear_shared_web_terminal_backend();
    })
}

fn run_web_scheduled_python_subagents_and_trajectories() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        seed_two_opfs_conversations().await;

        let backend = Arc::new(AsyncScriptedWebBackend::new());
        let backend_clone = Arc::clone(&backend);
        let backend_dyn: Arc<dyn InferenceBackend> = backend_clone;
        set_shared_web_terminal_backend(backend_dyn);

        let scheduled_python = r#"
listed = tools.list_trajectories()
list_out = listed["output"]
assert "conv-web-sched-alpha" in list_out, list_out
assert "conv-web-sched-beta" in list_out, list_out

grepped = tools.grep_trajectories(pattern="WEB-ALPHA-7731")
assert "conv-web-sched-alpha" in grepped["output"], grepped

search_alpha = tools.conversation_search(query="WEB-ALPHA-7731")
search_beta = tools.conversation_search(query="WEB-BETA-4402")
assert len(search_alpha["results"]) >= 1, search_alpha
assert len(search_beta["results"]) >= 1, search_beta

sliced = tools.read_trajectory_slice(
    trajectory_id="conv-web-sched-alpha",
    start_byte_offset=0,
    max_bytes=2048,
)
assert "WEB-ALPHA-7731" in sliced["content"], sliced

llm_reply = llm.complete("PING_WEB_ASYNC")
assert "WEB_ASYNC_LLM_OK" in str(llm_reply), llm_reply

sub_done = agent.run(
    "Audit WEB-ALPHA-7731",
    role="web_auditor",
    wait=True,
)
assert sub_done["status"] == "completed", sub_done
assert "WEB_SUBAGENT_AUDIT_OK_7731" in str(sub_done.get("output", "")), sub_done

sent = tools.send_message(
    to="conv-web-sched-alpha",
    content="Scheduled Web follow-up for WEB-ALPHA-7731",
)
assert sent["delivered"] is True, sent
print("WEB_SCHED" + "_AUDIT_OK llm=" + str(llm_reply) + " sub=" + str(sub_done.get("output", "")))
"#;

        let sched_req = serde_json::to_string(&ToolCallReq {
            msg_type: RPC_TYPE_TOOL_CALL,
            request_id: 10,
            tool_name: TOOL_SCHEDULE,
            params: SchedulePythonParams {
                delay_seconds: 5,
                label: SCHED_LABEL_AUDIT,
                python_code: scheduled_python,
            },
        })
        .expect("serialize schedule tool call");
        let sched_raw = try_dispatch_web_terminal_rpc(&sched_req).expect("schedule RPC handled");
        let sched_env: ToolCallEnvelope<ScheduleReply> =
            serde_json::from_str(&sched_raw).expect("decode schedule envelope");
        assert_eq!(sched_env.status, STATUS_OK);
        assert_eq!(sched_env.result.status, STATUS_OK);

        // Fire the timer at `fire_at_unix_ms + 100`. On `wasm32`, the scheduled Python script
        // executes asynchronously via `wasm_bindgen_futures::spawn_local`, awaiting both
        // `llm.complete(...)` and `agent.run(..., wait=True)` without blocking the worker.
        let initial_pump =
            pump_shared_web_terminal_wakeups(Some(sched_env.result.fire_at_unix_ms + 100))
                .await
                .expect("initial wakeup pump");
        assert_eq!(
            initial_pump.msg_type,
            WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED
        );

        let mut enqueued_turns = initial_pump.enqueued_turns;
        let mut saw_script_ok = false;
        let mut combined_wakeup_log = String::new();
        for _ in 0..80 {
            if enqueued_turns.is_empty() {
                let raw_pump = flm_pump_shared_terminal_wakeups_json().await;
                let parsed_pump: WebTrajectoryWakeupPumpResponse =
                    serde_json::from_str(&raw_pump).expect("decode wakeup pump json");
                assert_eq!(
                    parsed_pump.msg_type,
                    WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED
                );
                if !parsed_pump.enqueued_turns.is_empty() {
                    enqueued_turns = parsed_pump.enqueued_turns;
                }
            }
            let batch = tick_shared_web_terminal_timers(None);
            if !batch.formatted_prompt_block.is_empty() {
                combined_wakeup_log.push_str(&batch.formatted_prompt_block);
                assert!(
                    !batch.formatted_prompt_block.contains(JSON_IS_ERROR_TRUE),
                    "scheduled Python script returned an error: {}",
                    batch.formatted_prompt_block
                );
                if batch.formatted_prompt_block.contains(SCHEDULED_OK_MARKER) {
                    saw_script_ok = true;
                }
            }
            if saw_script_ok && !enqueued_turns.is_empty() {
                break;
            }
            yield_microtasks().await;
        }

        assert!(
            saw_script_ok,
            "expected {SCHEDULED_OK_MARKER} from async scheduled Python; log={combined_wakeup_log}"
        );
        assert!(
            backend.calls.load(Ordering::SeqCst) >= 2,
            "expected at least 2 async InferenceBackend calls (llm.complete + agent.run(wait=True)), got {}",
            backend.calls.load(Ordering::SeqCst)
        );
        assert_eq!(
            enqueued_turns.len(),
            1,
            "expected exactly 1 OPFS wakeup turn enqueued for {CONV_ALPHA_ID}"
        );
        assert_eq!(enqueued_turns[0].conversation_id, CONV_ALPHA_ID);
        assert!(
            enqueued_turns[0].text.contains(PEER_AGENT_MESSAGE_TAG),
            "expected canonical peer_agent_message envelope, got: {}",
            enqueued_turns[0].text
        );
        assert!(
            enqueued_turns[0].text.contains(INJECTED_FOLLOWUP_TEXT),
            "expected injected followup text, got: {}",
            enqueued_turns[0].text
        );

        // Verify an intermediate UI `chat_store_upsert` (omitting `queued_turns`) preserves
        // the persisted OPFS wakeup turn instead of wiping it before `chat_store_dequeue_turn`.
        let ui_checkpoint_upsert = serde_json::to_string(&ChatStoreUpsertReq {
            msg_type: RPC_TYPE_CHAT_STORE_UPSERT,
            request_id: 109,
            conversation: build_conversation(
                CONV_ALPHA_ID,
                ALPHA_TITLE,
                ALPHA_SENTINEL,
                1_720_000_005_000,
            ),
            session: WebPersistedSessionState::default(),
        })
        .expect("serialize ui checkpoint upsert");
        let ui_ack = flm_chat_store_dispatch_json(ui_checkpoint_upsert).await;
        assert!(ui_ack.contains(ACK_CHAT_STORE), "ui upsert ack: {ui_ack}");

        // Verify the wakeup turn was durably persisted into OPFS and dequeues cleanly.
        let dequeue_req = serde_json::to_string(&ChatStoreDequeueReq {
            msg_type: RPC_TYPE_CHAT_STORE_DEQUEUE,
            request_id: 11,
            conversation_id: CONV_ALPHA_ID,
        })
        .expect("serialize dequeue");
        let dequeue_raw = flm_chat_store_dispatch_json(dequeue_req).await;
        let dequeue_resp: DequeueTurnResponse =
            serde_json::from_str(&dequeue_raw).expect("decode dequeue response");
        assert_eq!(dequeue_resp.conversation_id, CONV_ALPHA_ID);
        let dequeued = dequeue_resp
            .queued_turn
            .expect("expected persisted OPFS wakeup turn for conv-web-sched-alpha");
        assert_eq!(dequeued.id, enqueued_turns[0].id);
        assert!(dequeued.text.contains(INJECTED_FOLLOWUP_TEXT));

        // Confirm subsequent wakeup pump does not re-enqueue anything.
        let second_pump = pump_shared_web_terminal_wakeups(None)
            .await
            .expect("second wakeup pump");
        assert_eq!(second_pump.enqueued_turns.len(), 0);

        verify_delete_removes_alpha_and_cleanup().await;
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn web_scheduled_python_discovers_reads_spawns_subagent_and_messages_opfs_trajectories() {
    block_on_local(run_web_scheduled_python_subagents_and_trajectories());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn web_scheduled_python_discovers_reads_spawns_subagent_and_messages_opfs_trajectories()
-> LocalBoxFuture<'static, ()> {
    run_web_scheduled_python_subagents_and_trajectories()
}
