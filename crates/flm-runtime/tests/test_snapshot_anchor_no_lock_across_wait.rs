// verification-level: V5
//! Acceptance test for `L97.B.3`: `Runtime::snapshot_anchor` drops `command_tx` mutex guard
//!
//! before blocking on `reply_rx.recv`.
//!
//! Verifies:
//! 1. While Thread A is blocked inside `Runtime::snapshot_anchor` waiting on `reply_rx.recv`
//!    for a pending worker reply, Thread B can concurrently acquire `command_tx` and submit a
//!    second command (`set_thermal_state` / `send_command`) without deadlocking or blocking.
//! 2. Once the worker fulfills the pending `SnapshotAnchor` reply, Thread A wakes and returns
//!    the expected `AnchorSnapshot`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, mpsc as std_mpsc},
    time::Duration,
};

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    AnchorSnapshot, GenerateRequest, Runtime, RuntimeOptions, SessionId, ThermalState,
    WorkerCommand,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;

const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 1;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_TIMEOUT_MS: u64 = 2_000;
const TEST_SESSION_NAME: &str = "session-snapshot-pending";
const TEST_LIVE_SESSION_NAME: &str = "session-live-concurrent";
const TEST_LOGIT_VAL: f32 = 0.75;

fn build_test_engine() -> Option<Arc<Engine>> {
    let Ok(ctx) = Context::new() else {
        return None;
    };
    let context = Arc::new(ctx);
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("parse tiny model config");
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::with_dummy(context, &config, tokenizer).expect("create dummy engine");
    engine.force_cpu = true;
    Some(Arc::new(engine))
}

#[test]
fn test_snapshot_anchor_releases_command_tx_lock_while_reply_is_pending() {
    let Some(engine) = build_test_engine() else {
        return;
    };
    let (runtime, mut command_rx) =
        Runtime::with_command_channel(Arc::clone(&engine), RuntimeOptions::default());
    let runtime = Arc::new(runtime);
    let session_id = SessionId::new(TEST_SESSION_NAME);

    // Spawn Thread A: calls `runtime.snapshot_anchor(&session_id)` and blocks on `reply_rx.recv`.
    let runtime_for_snapshot = Arc::clone(&runtime);
    let session_for_snapshot = session_id.clone();
    let (snapshot_done_tx, snapshot_done_rx) = std_mpsc::sync_channel(1);
    let snapshot_thread = std::thread::spawn(move || {
        let result = runtime_for_snapshot.snapshot_anchor(&session_for_snapshot);
        snapshot_done_tx
            .send(result)
            .expect("send snapshot result to main thread");
    });

    // Wait for `WorkerCommand::SnapshotAnchor` to arrive on `command_rx`.
    // At this point, Thread A has sent the command and is blocked in `reply_rx.recv`.
    // We intentionally hold `reply_tx` without replying yet so the snapshot reply remains pending.
    let first_cmd = command_rx
        .blocking_recv()
        .expect("must receive SnapshotAnchor command");
    let pending_reply_tx = match first_cmd {
        WorkerCommand::SnapshotAnchor {
            session_id: received_sid,
            reply_tx,
        } => {
            assert_eq!(received_sid, session_id);
            reply_tx
        }
        other => panic!("Expected WorkerCommand::SnapshotAnchor first, got {other:?}"),
    };

    // Spawn Thread B while `reply_rx.recv` in `snapshot_anchor` is STILL blocked waiting for `pending_reply_tx`:
    // Thread B submits a second command (`set_thermal_state(ThermalState::Fair)`), which acquires `self.command_tx.lock`.
    // If `snapshot_anchor` held `self.command_tx.lock` across `reply_rx.recv`, Thread B would deadlock here.
    let runtime_for_second_cmd = Arc::clone(&runtime);
    let (second_cmd_done_tx, second_cmd_done_rx) = std_mpsc::sync_channel(1);
    let second_cmd_thread = std::thread::spawn(move || {
        let res = runtime_for_second_cmd.set_thermal_state(ThermalState::Fair);
        second_cmd_done_tx
            .send(res)
            .expect("send second command completion");
    });

    let second_cmd_res = second_cmd_done_rx
        .recv_timeout(Duration::from_millis(TEST_TIMEOUT_MS))
        .expect("Second command submission from another thread must not deadlock while snapshot reply is pending");
    assert!(
        second_cmd_res.is_ok(),
        "Second command submission must succeed while snapshot reply is pending"
    );
    second_cmd_thread
        .join()
        .expect("second command thread must join cleanly");

    // Verify the second command actually entered `command_rx` while `snapshot_anchor` is still waiting.
    let second_cmd = command_rx
        .blocking_recv()
        .expect("must receive second command while snapshot reply is still pending");
    match second_cmd {
        WorkerCommand::SetThermalState { state } => {
            assert_eq!(state, ThermalState::Fair);
        }
        other => panic!("Expected WorkerCommand::SetThermalState second, got {other:?}"),
    }

    // Now fulfill the pending snapshot reply and verify Thread A receives the AnchorSnapshot.
    let mut dummy_state = SessionState::for_model(&engine.model);
    dummy_state.token_history = vec![1, 2, 3];
    let expected_anchor =
        AnchorSnapshot::new_hot(dummy_state, vec![TEST_LOGIT_VAL; TEST_VOCAB_SIZE]);
    pending_reply_tx
        .send(Some(expected_anchor))
        .expect("send pending snapshot reply");

    let received_anchor = snapshot_done_rx
        .recv_timeout(Duration::from_millis(TEST_TIMEOUT_MS))
        .expect("snapshot_anchor thread must complete once reply is sent")
        .expect("snapshot_anchor must return Some(AnchorSnapshot)");
    assert_eq!(
        received_anchor.token_history,
        vec![1, 2, 3],
        "AnchorSnapshot token_history must match worker reply"
    );

    snapshot_thread
        .join()
        .expect("snapshot thread must join cleanly");
}

#[tokio::test]
async fn test_snapshot_anchor_concurrent_submission_on_live_worker() {
    let Some(engine) = build_test_engine() else {
        return;
    };
    let runtime =
        Arc::new(Runtime::new(engine, RuntimeOptions::default()).expect("Runtime::new succeeds"));
    let session_id = SessionId::new(TEST_LIVE_SESSION_NAME);

    let mut handle = runtime
        .submit(GenerateRequest {
            session_id: Some(session_id.clone()),
            prompt_tokens: Some(vec![2, 3, 4, 5]),
            max_tokens: Some(2),
            greedy: true,
            ..Default::default()
        })
        .expect("submit initial generation");
    while handle.recv().await.is_some() {}

    let rt_snapshot = Arc::clone(&runtime);
    let sid_snapshot = session_id.clone();
    let t1 = std::thread::spawn(move || rt_snapshot.snapshot_anchor(&sid_snapshot));

    let rt_cmd = Arc::clone(&runtime);
    let t2 = std::thread::spawn(move || rt_cmd.set_thermal_state(ThermalState::Nominal));

    let cmd_res = t2.join().expect("command thread join");
    assert!(cmd_res.is_ok());
    let snap = t1.join().expect("snapshot thread join");
    assert!(snap.is_some());

    runtime.shutdown();
}
