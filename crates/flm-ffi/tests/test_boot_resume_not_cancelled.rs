// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L80.H.3`: FFI `init_app` must not drop `ResumedTurn.stream` and cancel
//! crash-resumed turns on boot.
//!
//! Verifies that when `init_app` runs against a store directory with an in-flight turn and
//! `DurableGenerationCheckpoint`, the resumed turn's `TurnStream` is forwarded to
//! `CHAT_EVENT_JSON_QUEUE` (and not dropped), allowing the turn to stream to `Done` and persist
//! the completed continuation text into the conversation tree.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, DurableGenerationCheckpoint, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, PresetId, TurnExecutionStatus, TurnId, current_timestamp_secs,
};
use flm_ffi::{AppConfig, get_app, init_app, set_custom_backend, shutdown_app};

#[derive(Debug)]
struct BootContinuationBackend {
    caps: BackendCaps,
}

impl BootContinuationBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct BootContinuationStream {
    idx: AtomicUsize,
}

impl GenerationHandle for BootContinuationStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let current = self.idx.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            const CHUNKS: &[&str] = &[
                "Boot prefix: ",
                "resumed via FFI ",
                "and completed without cancellation.",
            ];
            match current.cmp(&CHUNKS.len()) {
                std::cmp::Ordering::Less => {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    Some(TokenEvent::Content(CHUNKS[current].to_owned()))
                }
                std::cmp::Ordering::Equal => Some(TokenEvent::Finish),
                std::cmp::Ordering::Greater => None,
            }
        })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for BootContinuationBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(BootContinuationStream {
                idx: AtomicUsize::new(0),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_boot_resume_not_cancelled_completes_resumed_node_via_ffi_init_app() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp_dir.path().to_path_buf();

    // 1. Seed an interrupted in-flight turn + checkpoint in `store_dir` before FFI `init_app`.
    let (conv_id, asst_msg_id) = {
        let mut cfg = ChatConfig::new(&store_dir);
        cfg.auto_title = false;
        let app = ChatApp::open(cfg, Arc::new(BootContinuationBackend::new()))
            .await
            .expect("open setup ChatApp");
        app.catalogue()
            .write()
            .await
            .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

        let conv_id = app
            .create(PresetId::assistant())
            .await
            .expect("create conversation");
        let mut tree = app
            .get_conversation(&conv_id)
            .await
            .expect("load conversation");
        let _user_msg = tree
            .append_user_message("Test FFI boot resume".to_owned(), Vec::new())
            .expect("append user message");
        let asst_msg_id = tree
            .append_assistant_message("Boot prefix: ".to_owned())
            .expect("append assistant message");
        if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
            node.execution_status = Some(TurnExecutionStatus::Streaming);
        }

        let turn_id = TurnId::new("turn_ffi_boot_resume_01");
        app.persist_turn_checkpoint_for_resume(
            &conv_id,
            &tree,
            &turn_id,
            "edge0-8b",
            "Boot prefix: ",
        )
        .await
        .expect("persist_turn_checkpoint_for_resume");

        let ckpt = DurableGenerationCheckpoint {
            run_id: turn_id.as_str().to_owned(),
            trajectory_id: conv_id.to_string(),
            turn_index: tree.nodes.len(),
            model_id: "edge0-8b".to_owned(),
            committed_token_count: 4,
            partial_token_ids: vec![1, 2, 3, 4],
            partial_assistant_text: "Boot prefix: ".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: "radix_kv_snap_ffi_boot_01".to_owned(),
            rng_seed_state: 77,
            checkpointed_at_ms: current_timestamp_secs() * 1000,
        };
        app.put_checkpoint(turn_id.as_str(), &ckpt)
            .await
            .expect("put_checkpoint");
        (conv_id, asst_msg_id)
    };

    // 2. Boot the FFI layer via `init_app`, which calls `app.resume_in_flight_turns.await`
    // and attaches the background stream forwarder (`forward_resumed_turn_stream`).
    set_custom_backend(Arc::new(BootContinuationBackend::new()));
    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some(store_dir.join("models").to_string_lossy().into_owned()),
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: None,
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await
    .expect("FFI init_app must succeed");

    // 3. Poll until the resumed turn completes and writes the final node to the store.
    let app = get_app().expect("get_app after init_app");
    if std::env::var("FLM_TEST_INJECT_CANCEL_FAULT").is_ok() {
        let _stopped = app.stop(TurnId::new("turn_ffi_boot_resume_01")).await;
    }
    let mut final_text = String::new();
    let mut completed = false;
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(25)).await;
        if let Some(node) = match app.get_conversation(&conv_id).await {
            Ok(tree) => tree.nodes.get(&asst_msg_id).cloned(),
            Err(_not_ready) => None,
        } && node.execution_status == Some(TurnExecutionStatus::Completed)
        {
            for part in &node.message.content {
                if let ContentPart::Text(t) = part {
                    final_text.push_str(t);
                }
            }
            completed = true;
            break;
        }
    }

    let _shutdown = shutdown_app().await;

    assert!(
        completed,
        "resumed turn on FFI boot must reach TurnExecutionStatus::Completed instead of being cancelled"
    );
    assert_eq!(
        final_text,
        "Boot prefix: resumed via FFI and completed without cancellation."
    );
}
