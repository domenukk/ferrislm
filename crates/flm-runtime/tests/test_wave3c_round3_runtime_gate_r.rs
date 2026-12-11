// verification-level: V5
//! Wave 3C Round-3 end-to-end `Runtime` / `LocalBackend` Gate R integration tests.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use flm_common::GenerationConfig;
use flm_engine::Engine;
use flm_runtime::{
    FinishReason, GenerateRequest, LocalBackend, RuntimeError, RuntimeOptions, Scheduling,
    SessionId, TokenEvent, YieldRequest,
    worker::{
        reset_max_batch_size, set_decode_step_panic_fault_once, set_max_batch_size,
        set_worker_unexpected_exit_fault_once,
    },
};
use flm_testkit::{DEFAULT_SMOKE_SEED, SmokeArchFamily, SmokeCheckpointSpec};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;
use tokio::sync::Mutex;

static ROUND3_GATE_R_LOCK: Mutex<()> = Mutex::const_new(());

fn build_vulkan_smoke_engine(
    arch: SmokeArchFamily,
    force_cpu: bool,
) -> Option<(
    Arc<Engine>,
    Arc<gpu_compute::vulkan::Context>,
    tempfile::TempDir,
)> {
    let vk_ctx = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan context unavailable");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context required: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return None;
        }
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt_path = SmokeCheckpointSpec::new(arch)
        .with_seed(DEFAULT_SMOKE_SEED)
        .create_in_dir(dir.path())
        .expect("smoke checkpoint");
    let vk_arc = Arc::clone(&vk_ctx);
    let dev: Arc<dyn ComputeDevice> = vk_arc;
    let model =
        flm_model::load_model_from_dir_with_arch(dev, &ckpt_path, None).expect("load model");
    let vocab_u32 = u32::try_from(model.config.vocab_size).unwrap_or(1024);
    let mut vocab = flm_tokenizer::bpe_constants::dummy_tokens::build_mock_vocab();
    for extra_id in flm_tokenizer::bpe_constants::dummy_tokens::MOCK_VOCAB_SIZE..vocab_u32 {
        vocab.insert(format!("tok_{extra_id} "), extra_id);
    }
    let tok = BpeTokenizer::from_vocab(
        vocab,
        Some(flm_tokenizer::bpe_constants::dummy_tokens::ROLE_END_ID.get()),
        Some(flm_tokenizer::bpe_constants::dummy_tokens::BOS_ID.get()),
    )
    .with_unk_token(flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID)
    .expect("tokenizer");
    let engine = Engine::new(Arc::new(model), Arc::new(tok), GenerationConfig::default())
        .expect("engine")
        .with_force_cpu(force_cpu);
    Some((Arc::new(engine), vk_ctx, dir))
}

#[tokio::test]
async fn test_gate_r_round3_coalesced_round_robin_panic_and_device_loss_recover_cleanly()
-> Result<(), Box<dyn std::error::Error>> {
    let guard = ROUND3_GATE_R_LOCK.lock().await;
    set_decode_step_panic_fault_once("");
    set_worker_unexpected_exit_fault_once(false);
    reset_max_batch_size();

    let Some((engine, vk_ctx, ckpt_dir)) = build_vulkan_smoke_engine(SmokeArchFamily::Llama, true)
    else {
        drop(guard);
        return Ok(());
    };
    let spill_dir = tempfile::tempdir()?;
    let mut opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        max_active_prefill_slots: 2,
        ..RuntimeOptions::default()
    };
    opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let backend = Arc::new(LocalBackend::from_engine(engine, opts)?);

    // 1. Seed innocent session A, then run concurrent RR streams where stream B panics in coalesced wave
    let sid_seed = SessionId::new("gate-r-r3-seed");
    let mut h_seed = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![11, 12, 13, 14]),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(sid_seed.clone()),
        ..GenerateRequest::default()
    })?;
    while let Some(ev) = h_seed.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }
    assert_eq!(backend.runtime().in_flight_count(), 0);
    assert_eq!(backend.current_stats().active_sessions, 1);

    set_decode_step_panic_fault_once("gate-r-r3-coalesced-panic");
    let mut h_panic = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![21, 22, 23]),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(SessionId::new("gate-r-r3-panic-sid")),
        ..GenerateRequest::default()
    })?;
    let mut saw_panic = false;
    while let Some(ev) = h_panic.recv().await {
        if let TokenEvent::Failed(RuntimeError::WorkerPanicked { message }) = ev {
            assert!(message.contains("gate-r-r3-coalesced-panic"));
            saw_panic = true;
            break;
        }
    }
    assert!(saw_panic, "Panicking RR request must emit WorkerPanicked");
    assert_eq!(
        backend.runtime().in_flight_count(),
        0,
        "in_flight must return to 0 immediately after RR panic"
    );

    // Innocent seeded session `sid_seed` MUST still hit cached prefix on Turn 2 (`cached_tokens >= 4`)!
    let mut h_seed_t2 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![11, 12, 13, 14, 15, 16]),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(sid_seed),
        ..GenerateRequest::default()
    })?;
    let mut t2_cached = 0_u32;
    let mut t2_done = None;
    while let Some(ev) = h_seed_t2.recv().await {
        match ev {
            TokenEvent::Prefilled { cached_tokens, .. } => t2_cached = cached_tokens,
            TokenEvent::Done { reason, .. } => {
                t2_done = Some(reason);
                break;
            }
            TokenEvent::Failed(err) => {
                return Err(format!("Innocent session Turn 2 failed: {err}").into());
            }
            _ => {}
        }
    }
    assert!(
        t2_cached >= 4,
        "Innocent session must stay cached, got {t2_cached}"
    );
    assert!(matches!(
        t2_done,
        Some(FinishReason::Length | FinishReason::Stop)
    ));

    // 2. Trigger Vulkan device loss and verify subsequent request recovers cleanly via recreated engine
    vk_ctx.mark_lost();
    let mut h_lost = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![31, 32, 33]),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    })?;
    let mut saw_lost_failed = false;
    while let Some(ev) = h_lost.recv().await {
        if matches!(ev, TokenEvent::Failed(RuntimeError::DeviceLost(_))) {
            saw_lost_failed = true;
        }
        if matches!(ev, TokenEvent::Done { .. }) {
            break;
        }
    }
    assert!(
        saw_lost_failed,
        "Lost-device turn must emit Failed(DeviceLost)"
    );

    // Synchronous worker-loop barrier ensuring `perform_device_loss_recovery` has completed
    // before submitting the post-recovery generation turn.
    let sync_anchor = backend
        .runtime()
        .snapshot_anchor(&SessionId::new("recovery-sync-barrier"));
    assert!(sync_anchor.is_none());

    backend.yield_slot(YieldRequest {
        session_id: SessionId::new("post-recovery-yield"),
        expected_idle: Some(Duration::from_millis(5)),
    })?;

    let mut h_recovered = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![41, 42, 43]),
        max_tokens: Some(2),
        greedy: true,
        ..GenerateRequest::default()
    })?;
    let mut recovered_done = None;
    while let Some(ev) = h_recovered.recv().await {
        match ev {
            TokenEvent::Done { reason, .. } => {
                recovered_done = Some(reason);
                break;
            }
            TokenEvent::Failed(err) => {
                return Err(format!("Post-recovery request failed: {err}").into());
            }
            _ => {}
        }
    }
    assert!(matches!(
        recovered_done,
        Some(FinishReason::Length | FinishReason::Stop)
    ));
    assert_eq!(backend.runtime().in_flight_count(), 0);

    backend.shutdown();
    set_max_batch_size(8);
    reset_max_batch_size();
    drop(ckpt_dir);
    drop(guard);
    Ok(())
}
