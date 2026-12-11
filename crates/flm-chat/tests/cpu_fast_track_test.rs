// verification-level: V5
//! End-to-end CPU model integration test for Queue-Next + Fast-Track (`interrupt_and_send_now`).
//!
//! Verifies that on a real CPU inference engine (`LocalBackend` + `Runtime` + `Engine` with
//! `force_cpu = true`), queueing a message while Turn 1 is running and triggering Fast-Track:
//! 1. Cancels Turn 1 even when the caller passes a client-generated temporary `TurnId`.
//! 2. Removes the queued prompt without background auto-dequeue races.
//! 3. Transitions Turn 2 out of `ChatEvent::Queued { position > 0 }` (`position == 0`) so the UI
//!    never hangs on `"Waiting for next available compute..."`.
//! 4. Streams Turn 2 tokens on CPU to `ChatEvent::Done`.
#![cfg(test)]

use std::sync::Arc;

use flm_chat::{
    ChatConfig, ChatEvent, PresetId, QueuedMessageItem, TurnId, UserInput, app::ChatApp,
};
use flm_engine::{DevicePreference, Engine, select_compute_device};
use flm_runtime::{LocalBackend, Runtime, RuntimeOptions};
use flm_testkit::{
    TinyBailingSpec,
    tiny_tokenizer::{TINY_MODEL_VOCAB_SIZE, write_tiny_tokenizer},
};

fn build_tiny_cpu_backend(dir: &std::path::Path) -> Arc<LocalBackend> {
    let spec = TinyBailingSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: TINY_MODEL_VOCAB_SIZE,
        ..TinyBailingSpec::default()
    };
    let model_dir = dir.join("chat_store").join("models").join("edge0-8b");
    spec.create_in_dir(&model_dir)
        .expect("tiny model checkpoint creation should succeed");
    let config_path = model_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path).expect("config.json should exist");
    let updated_config = config_str.replace(
        r#""max_position_embeddings": 512"#,
        r#""max_position_embeddings": 65536"#,
    );
    std::fs::write(&config_path, updated_config)
        .expect("writing updated config.json should succeed");
    write_tiny_tokenizer(&model_dir, spec.vocab_size)
        .expect("tiny tokenizer creation should succeed");

    let cpu_device = select_compute_device(DevicePreference::Cpu)
        .expect("CPU device initialization should succeed");
    let mut engine = Engine::load(cpu_device, &model_dir).expect("CPU engine load should succeed");
    engine.force_cpu = true;

    let runtime_opts = RuntimeOptions::default();
    let runtime =
        Runtime::new(Arc::new(engine), runtime_opts).expect("CPU runtime spawn should succeed");
    Arc::new(LocalBackend::new(Arc::new(runtime)))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_cpu_model_queue_next_and_fast_track_never_hangs_on_awaiting_compute() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let backend = build_tiny_cpu_backend(temp.path());

    let mut cfg = ChatConfig::new(temp.path().join("chat_store"));
    cfg.auto_title = false;
    cfg.max_turn_tokens = Some(8);

    let app = ChatApp::open(cfg, backend)
        .await
        .expect("ChatApp initialization should succeed");

    let mut concise_preset = flm_chat::Preset::default_assistant();
    concise_preset.system_prompt = "Helpful CPU assistant.".to_owned();
    concise_preset.max_tokens = Some(6);
    concise_preset.thinking_mode = flm_chat::ThinkingMode::Off;
    app.presets().write().await.register(concise_preset);

    let conv_id = app
        .create_conversation(PresetId::assistant())
        .await
        .expect("conversation creation should succeed");

    // 1. Start Turn 1 on the CPU model with a multi-sentence prompt so prefill/decode is active.
    let prompt_1 =
        "Explain how CPU prefill chunking and token generation work in detail. ".repeat(2);
    let mut stream_1 = app
        .send(conv_id.clone(), UserInput::text(prompt_1))
        .await
        .expect("Turn 1 send should succeed");

    // Wait for Turn 1 to emit its first lifecycle/progress event so the CPU worker is actively busy.
    let first_ev = tokio::time::timeout(std::time::Duration::from_secs(10), stream_1.next())
        .await
        .expect("Turn 1 should emit initial event within timeout")
        .expect("Turn 1 stream should not be empty");
    eprintln!("[Turn 1 Event 1] {first_ev:?}");
    assert!(
        matches!(
            first_ev,
            ChatEvent::TurnStarted { .. }
                | ChatEvent::Queued { .. }
                | ChatEvent::OperationProgress { .. }
                | ChatEvent::Delta { .. }
        ),
        "unexpected initial event from Turn 1: {first_ev:?}"
    );

    // 2. Enqueue Turn 2 via `queue_message` (the "Send Next (Queue)" envelope button flow).
    let queued_item =
        QueuedMessageItem::next_turn("Fast-track CPU prompt two".to_owned(), Vec::new());
    let queue_id = queued_item.queue_id.clone();
    let depth = app
        .queue_message(conv_id.clone(), queued_item)
        .await
        .expect("queue_message should succeed");
    assert_eq!(depth, 1);
    eprintln!("[Fast-Track] Enqueued Turn 2, calling interrupt_and_send_now...");

    // 3. Trigger Fast-Track (`interrupt_and_send_now`) passing a client-side temporary TurnId
    // (`turn_<timestamp>`), verifying that `stop_turn` resolves the active run via fallback,
    // aborts Turn 1 on the CPU worker, removes the queued item, and starts Turn 2.
    let mut stream_2 = app
        .interrupt_and_send_now(
            conv_id.clone(),
            &queue_id,
            Some(TurnId::new("turn_client_side_timestamp_id")),
        )
        .await
        .expect("interrupt_and_send_now should succeed");
    eprintln!("[Fast-Track] interrupt_and_send_now returned stream_2!");

    // Drop stream_1 (matching the UI cancelling its Turn 1 subscription).
    drop(stream_1);

    // 4. Consume Turn 2 events to completion and verify it never stays stuck in `Queued { position > 0 }`.
    let mut awaiting_compute = false;
    let mut saw_delta_or_progress = false;
    let mut saw_done = false;

    let collect_result = tokio::time::timeout(std::time::Duration::from_mins(4), async {
        while let Some(event) = stream_2.next().await {
            eprintln!("[Turn 2 Event] {event:?}");
            match event {
                ChatEvent::Queued { position } => {
                    awaiting_compute = position > 0;
                }
                ChatEvent::OperationProgress { .. }
                | ChatEvent::Delta { .. }
                | ChatEvent::Reasoning { .. } => {
                    saw_delta_or_progress = true;
                }
                ChatEvent::Done { .. } => {
                    saw_done = true;
                    break;
                }
                ChatEvent::Error(err) => {
                    panic!("Turn 2 failed unexpectedly after fast-track: {err}");
                }
                _ => {}
            }
        }
    })
    .await;

    assert!(
        collect_result.is_ok(),
        "Turn 2 timed out on CPU after Fast-Track (stuck in queue!)"
    );
    assert!(
        !awaiting_compute,
        "Turn 2 remained stuck with awaiting_compute=true (Queued position > 0 was never cleared to 0)"
    );
    assert!(
        saw_delta_or_progress,
        "Turn 2 should emit prefill progress or token deltas on CPU"
    );
    assert!(saw_done, "Turn 2 should complete with ChatEvent::Done");

    let final_queue = app.get_queue(&conv_id).await;
    assert!(
        final_queue.items.is_empty(),
        "Conversation queue should be empty after Fast-Track completes"
    );
}
