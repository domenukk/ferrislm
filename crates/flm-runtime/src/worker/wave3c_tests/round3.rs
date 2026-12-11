// verification-level: V5
//! White-box unit tests for Wave 3C Round-3 worker runtime hardening (Defects 1–6).

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{Message, Role, TurnId};
use flm_common::GenerationConfig;
use flm_engine::{Engine, PrefillChunkSize, SessionState};
use flm_testkit::{DEFAULT_SMOKE_SEED, SmokeArchFamily, SmokeCheckpointSpec};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;
use tokio::sync::mpsc;

use super::{
    CMD_CHANNEL_CAP, EVENT_CHANNEL_CAP, EXTENDED_TOKENS, PRIOR_TOKENS, TestWorkerHarness,
    build_unit_smoke_engine_for_arch,
};
use crate::{
    config::{RuntimeOptions, Scheduling},
    error::RuntimeError,
    prefix_cache::PrefixHash,
    session::{AnchorSnapshot, SessionEntry},
    tiered_state::{TieredSessionState, WarmStatePayload},
    types::{
        FinishReason, GenerateRequest, SessionExecutionMode, SessionId, TokenEvent, YieldRequest,
    },
    worker::{
        decode_batch::{reset_max_batch_size, set_max_batch_size},
        enqueue_or_handle_command, process_prefill_and_decode_queues,
        set_decode_step_panic_fault_once,
        slice::{
            capture_prior_gpu_rollback_meta, coerce_lost_context_slice_outcome,
            dispatch_sliced_turn, execute_generation_with_queue, has_usable_host_anchor,
            is_usable_device_anchor_slot, is_usable_host_anchor_entry, process_round_robin_queue,
            truncate_gpu_session_to_reused_len, try_restore_gpu_rollback_anchor,
        },
        step_one_interleaved_decode_slice,
        types::{ActiveSliceTask, GenerationTask, WorkerCommand},
    },
};

static UNIT_PANIC_FAULT_LOCK: Mutex<()> = Mutex::new(());

fn try_build_vulkan_smoke_engine(
    arch: SmokeArchFamily,
    force_cpu: bool,
    chunk_tokens: usize,
) -> Option<(
    Arc<Engine>,
    Arc<gpu_compute::vulkan::Context>,
    tempfile::TempDir,
)> {
    let vk_ctx = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan context unavailable in unit test");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context required but failed: {err}"
            );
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
    let chunk_sz = PrefillChunkSize::new(chunk_tokens).expect("valid chunk size");
    let engine = Engine::new(Arc::new(model), Arc::new(tok), GenerationConfig::default())
        .expect("engine")
        .with_force_cpu(force_cpu)
        .with_prefill_chunk_size(chunk_sz);
    Some((Arc::new(engine), vk_ctx, dir))
}

#[test]
fn test_round3_defect1_device_anchor_ring_wraparound_stale_host_step_and_kda_truncation_guards() {
    // Part A: Stale-step Hot and Warm host anchors must be rejected even if token_history.len() == reused_len
    let (bailing_engine, bailing_dir) = build_unit_smoke_engine_for_arch(SmokeArchFamily::Bailing);
    let vocab_size = bailing_engine.model.config.vocab_size;

    let mut stale_hot_state = SessionState::for_model(&bailing_engine.model);
    stale_hot_state.step = EXTENDED_TOKENS.len();
    stale_hot_state.token_history = PRIOR_TOKENS.to_vec();
    let stale_hot_anchor = AnchorSnapshot::new_hot(stale_hot_state, vec![0.3_f32; vocab_size]);
    assert!(
        !is_usable_host_anchor_entry(&stale_hot_anchor, PRIOR_TOKENS.len()),
        "Hot anchor with state.step=6 != reused_len=4 must be rejected"
    );

    let mut stale_warm_src = SessionState::for_model(&bailing_engine.model);
    stale_warm_src.step = EXTENDED_TOKENS.len();
    stale_warm_src.token_history = PRIOR_TOKENS.to_vec();
    let warm_payload = WarmStatePayload::from_hot(&stale_warm_src, &vec![0.4_f32; vocab_size]);
    let stale_warm_anchor = AnchorSnapshot {
        prefix_hash: PrefixHash::from_tokens(&PRIOR_TOKENS),
        token_history: PRIOR_TOKENS.to_vec(),
        tiered_state: TieredSessionState::Warm {
            payload: Box::new(warm_payload),
        },
        device_slot: None,
        logits: vec![0.4_f32; vocab_size],
    };
    assert!(
        !is_usable_host_anchor_entry(&stale_warm_anchor, PRIOR_TOKENS.len()),
        "Warm anchor with payload.step=6 != reused_len=4 must be rejected"
    );
    assert!(
        !has_usable_host_anchor(
            PRIOR_TOKENS.len(),
            &[stale_hot_anchor.clone(), stale_warm_anchor.clone()]
        ),
        "has_usable_host_anchor must reject stale-step Hot/Warm anchors"
    );

    let mut target_st = SessionState::for_model(&bailing_engine.model);
    target_st.step = EXTENDED_TOKENS.len();
    target_st.token_history = EXTENDED_TOKENS.to_vec();
    let mut out_logits = vec![0.0_f32; vocab_size];
    assert!(
        !try_restore_gpu_rollback_anchor(
            &mut target_st,
            PRIOR_TOKENS.len(),
            &mut out_logits,
            &[stale_hot_anchor, stale_warm_anchor],
        ),
        "try_restore_gpu_rollback_anchor must refuse stale-step host anchors instead of forcing session.step = reused_len"
    );

    // Part B: Hybrid KDA session with mutated recurrent state (or live GPU state) without a matching anchor
    // must return false from truncate_gpu_session_to_reused_len rather than leaving corrupted KDA state!
    let mut mutated_kda = false;
    for layer in &mut target_st.model_state.layers {
        if let flm_model::model::LayerState::Kda { ssm, .. } = layer
            && let Some(first) = ssm.state.first_mut()
        {
            *first = 1.25_f32;
            mutated_kda = true;
            break;
        }
    }
    assert!(
        mutated_kda,
        "Bailing smoke model must contain non-empty LayerState::Kda recurrent state"
    );
    assert!(
        !truncate_gpu_session_to_reused_len(
            &mut target_st,
            PRIOR_TOKENS.len(),
            &mut out_logits,
            &[],
        ),
        "Hybrid KDA session without matching anchor must return false to evict rather than truncating only attention KV"
    );
    drop(bailing_dir);

    // Part C: Real Vulkan GPU DeviceAnchorRing wraparound + older valid Hot fallback + capture_prior_gpu_rollback_meta step check
    let Some((gpu_engine, gpu_vk_ctx, gpu_dir)) =
        try_build_vulkan_smoke_engine(SmokeArchFamily::Bailing, false, 64)
    else {
        return;
    };
    let gpu_vocab = gpu_engine.model.config.vocab_size;
    let mut gpu_session = SessionState::for_model(&gpu_engine.model);
    gpu_session.force_cpu = false;
    crate::worker::prepare::attach_engine_resources(&mut gpu_session, &gpu_engine)
        .expect("attach GPU resources");

    // Step mismatch (`session.step == 6 != reused_len == 4`) with no existing anchor must return None
    gpu_session.step = EXTENDED_TOKENS.len();
    gpu_session.token_history = EXTENDED_TOKENS.to_vec();
    assert!(
        capture_prior_gpu_rollback_meta(
            &mut gpu_session,
            PRIOR_TOKENS.len(),
            &vec![0.2_f32; gpu_vocab],
            &[],
        )
        .is_none(),
        "capture_prior_gpu_rollback_meta must refuse live capture when session.step != reused_len"
    );

    // Valid Hot anchor at step = 4, plus valid DeviceAnchorRing capture at step = 4
    let mut valid_hot_src = SessionState::for_model(&gpu_engine.model);
    valid_hot_src.step = PRIOR_TOKENS.len();
    valid_hot_src.token_history = PRIOR_TOKENS.to_vec();
    let mut expected_logits = vec![0.125_f32; gpu_vocab];
    expected_logits[3] = 9.5;
    let older_valid_hot = AnchorSnapshot::new_hot(valid_hot_src, expected_logits.clone());

    gpu_session.step = PRIOR_TOKENS.len();
    gpu_session.token_history = PRIOR_TOKENS.to_vec();
    let captured_slot = gpu_session
        .capture_device_anchor(&expected_logits)
        .expect("capture device anchor at step 4");
    let newer_device_anchor = AnchorSnapshot::new_device(
        PRIOR_TOKENS.to_vec(),
        captured_slot,
        expected_logits,
        &gpu_session,
    );
    assert!(is_usable_device_anchor_slot(
        &gpu_session,
        &newer_device_anchor,
        PRIOR_TOKENS.len()
    ));

    // Overwrite the entire DeviceAnchorRing capacity with captures at step = 6 so `captured_slot` wraps around!
    let ring_cap = gpu_session
        .gpu_state
        .as_ref()
        .expect("gpu_state")
        .anchor_ring()
        .expect("anchor_ring")
        .capacity();
    assert!(ring_cap > 0);
    gpu_session.step = EXTENDED_TOKENS.len();
    gpu_session.token_history = EXTENDED_TOKENS.to_vec();
    let later_logits = vec![0.75_f32; gpu_vocab];
    for _ in 0..=ring_cap {
        let overwritten_slot = gpu_session
            .capture_device_anchor(&later_logits)
            .expect("wrap device anchor ring");
        assert!(overwritten_slot < ring_cap);
    }

    assert!(
        !is_usable_device_anchor_slot(&gpu_session, &newer_device_anchor, PRIOR_TOKENS.len()),
        "Wrapped DeviceAnchorRing slot now holding step=6 must be rejected for reused_len=4"
    );

    // Without host fallback, wrapped device anchor MUST fail rollback cleanly (never restoring step=6 KDA into step=4!)
    let mut restore_buf = vec![0.0_f32; gpu_vocab];
    assert!(
        !try_restore_gpu_rollback_anchor(
            &mut gpu_session,
            PRIOR_TOKENS.len(),
            &mut restore_buf,
            std::slice::from_ref(&newer_device_anchor),
        ),
        "Wrapped device anchor without host fallback must return false instead of corrupting KDA state"
    );

    // With `[older_valid_hot, newer_device_anchor]`, newer wrapped device anchor MUST NOT shadow older_valid_hot!
    let combined_anchors = vec![older_valid_hot, newer_device_anchor];
    assert!(
        try_restore_gpu_rollback_anchor(
            &mut gpu_session,
            PRIOR_TOKENS.len(),
            &mut restore_buf,
            &combined_anchors,
        ),
        "Older valid Hot host anchor must be used when newer device anchor slot wrapped around"
    );
    assert_eq!(gpu_session.step, PRIOR_TOKENS.len());
    assert_eq!(gpu_session.token_history, PRIOR_TOKENS);
    assert!((restore_buf[3] - 9.5).abs() < 1e-5);
    drop(gpu_vk_ctx);
    drop(gpu_dir);
}

#[test]
fn test_round3_defect2_coalesced_rr_device_lost_recovers_and_never_requeues_hollow_task() {
    let batch_guard = UNIT_PANIC_FAULT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_max_batch_size();
    let (outcomes_err, outcomes_yield) = {
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let pair = coerce_lost_context_slice_outcome(true, &tx, FinishReason::Length, true);
        assert!(matches!(
            rx.try_recv(),
            Ok(TokenEvent::Failed(RuntimeError::DeviceLost(_)))
        ));
        pair
    };
    assert_eq!(outcomes_err, FinishReason::Error);
    assert!(!outcomes_yield);

    let (cancel_reason, cancel_yield) = {
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let pair = coerce_lost_context_slice_outcome(true, &tx, FinishReason::Cancelled, true);
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        pair
    };
    assert_eq!(cancel_reason, FinishReason::Cancelled);
    assert!(!cancel_yield);

    let Some((vk_engine, vk_ctx, ckpt_dir)) =
        try_build_vulkan_smoke_engine(SmokeArchFamily::Llama, true, 64)
    else {
        drop(batch_guard);
        return;
    };
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        max_active_prefill_slots: 2,
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::from_engine(vk_engine, ckpt_dir, opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let sid_1 = SessionId::new("d2-coalesced-1");
    let sid_2 = SessionId::new("d2-coalesced-2");
    for sid in [&sid_1, &sid_2] {
        let mut st = SessionState::for_model(&harness.engine.model);
        let mut logits = vec![0.1_f32; vocab_size];
        flm_engine::prefill(
            &harness.engine.model,
            &PRIOR_TOKENS,
            &mut st,
            None,
            &mut logits,
        )
        .expect("seed prefill for coalesced session");
        st.token_history = PRIOR_TOKENS.to_vec();
        logits.fill(0.1_f32);
        logits[6] = 5.0;
        harness.registry.insert_or_update_scoped(
            sid,
            crate::types::PrincipalScope::default(),
            fp,
            st,
            logits,
            Vec::new(),
        );
        assert!(harness.registry.acquire_lease(sid));
    }

    // 2 coalesced RR tasks (`in_flight` starts at 2; once `rx1` observes the batch's sampled Delta,
    // enqueue 1 pending Generate command (`in_flight` += 1) while `try_execute_coalesced_round_robin_wave`
    // is mid-flight so `try_admit_round_robin_work` does NOT preempt the coalesced wave!).
    harness.in_flight.store(2, Ordering::SeqCst);
    let in_flight_for_injector = Arc::clone(&harness.in_flight);
    let (cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);
    let (queued_ev_tx, mut queued_ev_rx) = mpsc::channel(EVENT_CHANNEL_CAP);

    let (tx1, mut rx1) = mpsc::channel(1);
    let (tx2, mut rx2) = mpsc::channel(EVENT_CHANNEL_CAP);
    let mut ws = harness.state();
    for (sid, tx) in [(sid_1, tx1), (sid_2, tx2)] {
        ws.round_robin_queue.push_back(ActiveSliceTask {
            req: Box::new(GenerateRequest {
                prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
                max_tokens: Some(8),
                greedy: true,
                session_id: Some(sid.clone()),
                ..GenerateRequest::default()
            }),
            event_tx: tx,
            cancel_token: Arc::new(AtomicBool::new(false)),
            session_id: sid,
            prompt_tokens_len: PRIOR_TOKENS.len(),
            generated_count: 0,
            reused_tokens: 0,
            fp,
            max_tokens: 8,
            stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
            credits: 2,
            lease_acquired: true,
            prior_snapshot: None,
            prior_gpu_meta: None,
        });
    }

    let mut rx1_events = Vec::new();
    std::thread::scope(|s| {
        let injector = s.spawn(|| {
            while rx1.is_empty() {
                std::thread::yield_now();
            }
            vk_ctx.mark_lost();
            in_flight_for_injector.fetch_add(1, Ordering::SeqCst);
            cmd_tx
                .try_send(WorkerCommand::Generate {
                    turn_id: TurnId::new("d2-pending-cmd"),
                    req: Box::new(GenerateRequest {
                        prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
                        max_tokens: Some(2),
                        ..GenerateRequest::default()
                    }),
                    event_tx: queued_ev_tx,
                    cancel_token: Arc::new(AtomicBool::new(false)),
                    emitted_accepted: true,
                })
                .expect("queue pending generate");
            let mut evs = Vec::new();
            while let Some(ev) = rx1.blocking_recv() {
                let is_done = matches!(ev, TokenEvent::Done { .. });
                evs.push(ev);
                if is_done {
                    break;
                }
            }
            evs
        });
        assert!(process_round_robin_queue(&mut ws, &mut cmd_rx));
        rx1_events = injector.join().expect("d2 injector");
    });

    assert!(
        !ws.engine.model.context.is_lost(),
        "process_round_robin_queue MUST invoke perform_device_loss_recovery after coalesced batch device loss"
    );
    assert!(
        ws.round_robin_queue.is_empty(),
        "Hollow tasks must NEVER be re-queued into round_robin_queue when context_lost is true"
    );
    assert_eq!(
        ws.in_flight.load(Ordering::SeqCst),
        0,
        "All coalesced and drained tasks must settle in_flight to 0 on device loss recovery"
    );

    assert!(
        rx1_events
            .iter()
            .any(|ev| matches!(ev, TokenEvent::Failed(RuntimeError::DeviceLost(_)))),
        "Coalesced task 1 must receive Failed(DeviceLost): {rx1_events:?}"
    );
    assert!(
        rx1_events.iter().any(|ev| matches!(
            ev,
            TokenEvent::Done {
                reason: FinishReason::Error,
                ..
            }
        )),
        "Coalesced task 1 must receive Done(Error): {rx1_events:?}"
    );
    let mut saw_rx2_device_lost = false;
    let mut saw_rx2_done_err = false;
    while let Ok(ev) = rx2.try_recv() {
        match ev {
            TokenEvent::Failed(RuntimeError::DeviceLost(_)) => saw_rx2_device_lost = true,
            TokenEvent::Done {
                reason: FinishReason::Error,
                ..
            } => saw_rx2_done_err = true,
            _ => {}
        }
    }
    assert!(
        saw_rx2_device_lost,
        "Coalesced task 2 must receive Failed(DeviceLost)"
    );
    assert!(
        saw_rx2_done_err,
        "Coalesced task 2 must receive Done(Error)"
    );
    assert!(
        matches!(
            queued_ev_rx.try_recv(),
            Ok(TokenEvent::Failed(RuntimeError::DeviceLost(_)))
        ),
        "Pending command channel must be drained by perform_device_loss_recovery"
    );
    drop(cmd_tx);
    drop(batch_guard);
}

#[test]
fn test_round3_defect3_execute_generation_with_queue_none_rx_decrements_in_flight_on_all_exits() {
    let mut harness = TestWorkerHarness::new(RuntimeOptions::default());
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;
    let sid = SessionId::new("d3-none-rx-sid");

    let mut base_st = SessionState::for_model(&harness.engine.model);
    base_st.step = PRIOR_TOKENS.len();
    base_st.token_history = PRIOR_TOKENS.to_vec();
    let mut logits = vec![0.1_f32; vocab_size];
    logits[5] = 4.0;
    harness.registry.insert_or_update_scoped(
        &sid,
        crate::types::PrincipalScope::default(),
        fp,
        base_st,
        logits,
        Vec::new(),
    );
    assert!(harness.registry.acquire_lease(&sid));

    // Exit 1: Receiver dropped before decode (`emit_prepared_prefill_breakdown` returns false)
    {
        harness.in_flight.store(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let cancel_tok = Arc::new(AtomicBool::new(false));
        let req = GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid.clone()),
            ..GenerateRequest::default()
        };
        let mut ws = harness.state();
        let mut wctx = ws.as_context();
        execute_generation_with_queue(
            &mut wctx,
            None,
            &GenerationTask {
                turn_id: &TurnId::new("d3-closed-rx"),
                req: &req,
                event_tx: &tx,
                cancel_token: &cancel_tok,
            },
        );
    }
    assert_eq!(
        harness.in_flight.load(Ordering::SeqCst),
        0,
        "Closed receiver in prepare_session_state must decrement in_flight to 0"
    );
    assert!(
        harness.registry.get(&sid).is_some_and(SessionEntry::is_hot),
        "Closed receiver in prepare_session_state must roll back pinned session to Hot"
    );
    assert_eq!(
        harness.registry.get(&sid).map(SessionEntry::token_history),
        Some(PRIOR_TOKENS.as_slice())
    );
    assert_eq!(harness.registry.get(&sid).map(|e| e.active_leases), Some(1));

    // Exit 2: Pre-cancelled `cancel_token == true` when `command_rx.is_none()`
    {
        harness.in_flight.store(1, Ordering::SeqCst);
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let cancel_tok = Arc::new(AtomicBool::new(true));
        let req = GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid.clone()),
            ..GenerateRequest::default()
        };
        let mut ws = harness.state();
        let mut wctx = ws.as_context();
        execute_generation_with_queue(
            &mut wctx,
            None,
            &GenerationTask {
                turn_id: &TurnId::new("d3-precancelled"),
                req: &req,
                event_tx: &tx,
                cancel_token: &cancel_tok,
            },
        );
        assert!(matches!(
            rx.try_recv(),
            Ok(TokenEvent::Done {
                reason: FinishReason::Cancelled,
                ..
            })
        ));
    }
    assert_eq!(harness.in_flight.load(Ordering::SeqCst), 0);
    assert!(harness.registry.get(&sid).is_some_and(SessionEntry::is_hot));

    // Exit 3: Mid-prefill cancellation inside `prepare_session_state` (`prefill_with_anchor_boundaries`)
    let sid_msg = SessionId::new("d3-msg-boundary-sid");
    {
        let req = GenerateRequest {
            messages: vec![
                Message::new(Role::System, "tok_11 tok_12"),
                Message::new(Role::User, "tok_13 tok_14 tok_15 tok_16"),
            ],
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid_msg.clone()),
            mode: SessionExecutionMode::Standard,
            ..GenerateRequest::default()
        };
        let rendered = crate::worker::prepare::render_prompt_once(&harness.engine, &req)
            .expect("render prompt");
        let seed_len = rendered
            .message_boundaries
            .first()
            .copied()
            .unwrap_or(1)
            .min(rendered.tokens.len().saturating_sub(1))
            .max(1);
        let seed_prefix = rendered.tokens[..seed_len].to_vec();
        let mut msg_st = SessionState::for_model(&harness.engine.model);
        msg_st.step = seed_prefix.len();
        msg_st.token_history.clone_from(&seed_prefix);
        harness.registry.insert_or_update_scoped(
            &sid_msg,
            crate::types::PrincipalScope::default(),
            fp,
            msg_st,
            vec![0.2_f32; vocab_size],
            Vec::new(),
        );
        assert!(harness.registry.acquire_lease(&sid_msg));

        harness.in_flight.store(1, Ordering::SeqCst);
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let cancel_tok = Arc::new(AtomicBool::new(true));
        let mut ws = harness.state();
        let mut wctx = ws.as_context();
        let prep_out = crate::worker::prepare::prepare_session_state(
            &mut wctx,
            &req,
            &TurnId::new("d3-mid-prepare-cancel"),
            &rendered,
            Duration::from_millis(1),
            &tx,
            &cancel_tok,
        );
        assert!(prep_out.is_none());
        assert!(matches!(
            rx.try_recv(),
            Ok(TokenEvent::Done {
                reason: FinishReason::Cancelled,
                ..
            })
        ));
        assert_eq!(
            harness
                .registry
                .get(&sid_msg)
                .map(SessionEntry::token_history),
            Some(seed_prefix.as_slice())
        );
    }
    assert_eq!(
        harness.in_flight.load(Ordering::SeqCst),
        0,
        "prepare_session_state prefill cancel exit must decrement in_flight to 0"
    );
    assert!(
        harness
            .registry
            .get(&sid_msg)
            .is_some_and(SessionEntry::is_hot)
    );
    assert_eq!(
        harness.registry.get(&sid_msg).map(|e| e.active_leases),
        Some(1)
    );
    harness.registry.release_lease(&sid_msg);
    harness.registry.release_lease(&sid);
}

#[test]
fn test_round3_defect4_mid_rr_panic_preserves_completed_innocent_session_and_exact_in_flight() {
    let fault_guard = UNIT_PANIC_FAULT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_decode_step_panic_fault_once("");
    set_max_batch_size(1);

    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::new(opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let sid_innocent = SessionId::new("d4-innocent-completed");
    let sid_panicking = SessionId::new("d4-panicking-second");
    for sid in [&sid_innocent, &sid_panicking] {
        let mut st = SessionState::for_model(&harness.engine.model);
        st.step = PRIOR_TOKENS.len();
        st.token_history = PRIOR_TOKENS.to_vec();
        let mut logits = vec![0.1_f32; vocab_size];
        logits[6] = 6.0;
        harness.registry.insert_or_update_scoped(
            sid,
            crate::types::PrincipalScope::default(),
            fp,
            st,
            logits,
            Vec::new(),
        );
        assert!(harness.registry.acquire_lease(sid));
    }

    // Both tasks are in-flight (`in_flight == 2`).
    // Task 1 (`sid_innocent`) has `max_tokens = 1` with `tx_a` capacity 1:
    // After passing `take_decode_step_panic_fault()`, it sends Delta_1 (filling `tx_a`) and blocks
    // in `emit_done_event` until our reader arms the panic fault for Task 2 and drains `rx_a`!
    harness.in_flight.store(2, Ordering::SeqCst);
    let (tx_a, mut rx_a) = mpsc::channel(1);
    let (tx_b, mut rx_b) = mpsc::channel(EVENT_CHANNEL_CAP);
    let (cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);

    let mut ws = harness.state();
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
            max_tokens: Some(1),
            greedy: true,
            session_id: Some(sid_innocent.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: tx_a,
        cancel_token: Arc::new(AtomicBool::new(false)),
        session_id: sid_innocent.clone(),
        prompt_tokens_len: PRIOR_TOKENS.len(),
        generated_count: 0,
        reused_tokens: 0,
        fp,
        max_tokens: 1,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid_panicking.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: tx_b,
        cancel_token: Arc::new(AtomicBool::new(false)),
        session_id: sid_panicking.clone(),
        prompt_tokens_len: PRIOR_TOKENS.len(),
        generated_count: 0,
        reused_tokens: 0,
        fp,
        max_tokens: 4,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });

    let mut a_events = Vec::new();
    std::thread::scope(|s| {
        let reader = s.spawn(|| {
            while rx_a.is_empty() {
                std::thread::yield_now();
            }
            set_decode_step_panic_fault_once("d4-second-slice-panic");
            let mut evs = Vec::new();
            while let Some(ev) = rx_a.blocking_recv() {
                let done = matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_));
                evs.push(ev);
                if done {
                    break;
                }
            }
            evs
        });
        assert!(process_prefill_and_decode_queues(&mut ws, &mut cmd_rx));
        a_events = reader.join().expect("innocent reader");
    });

    reset_max_batch_size();
    set_decode_step_panic_fault_once("");
    drop(cmd_tx);
    drop(fault_guard);

    assert_eq!(
        ws.in_flight.load(Ordering::SeqCst),
        0,
        "in_flight must settle to 0 (not double-decremented and not leaked)"
    );
    let innocent_entry = ws
        .session_registry
        .get(&sid_innocent)
        .expect("innocent completed session MUST NOT be evicted by later sibling panic");
    assert!(innocent_entry.is_hot());
    assert_eq!(innocent_entry.active_leases, 0);
    assert!(
        !a_events
            .iter()
            .any(|ev| matches!(ev, TokenEvent::Failed(_))),
        "Innocent completed session must NEVER receive WorkerPanicked: {a_events:?}"
    );
    assert!(
        ws.session_registry.get(&sid_panicking).is_none(),
        "Panicked session must be evicted"
    );
    let mut saw_b_panic = false;
    while let Ok(ev) = rx_b.try_recv() {
        if matches!(
            ev,
            TokenEvent::Failed(RuntimeError::WorkerPanicked { ref message })
                if message.contains("d4-second-slice-panic")
        ) {
            saw_b_panic = true;
        }
    }
    assert!(saw_b_panic, "Panicked sibling must receive WorkerPanicked");
}

#[test]
fn test_round3_defect5_yield_slot_preserves_external_lease_and_interleaved_prunes_cancelled_head() {
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        schedule_in_tool_gap: false,
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::new(opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let sid_ext = SessionId::new("d5-external-leased-sid");
    let sid_head_cancelled = SessionId::new("d5-cancelled-head-sid");
    let sid_second_active = SessionId::new("d5-active-second-sid");

    for sid in [&sid_ext, &sid_head_cancelled, &sid_second_active] {
        let mut st = SessionState::for_model(&harness.engine.model);
        st.step = PRIOR_TOKENS.len();
        st.token_history = PRIOR_TOKENS.to_vec();
        let mut logits = vec![0.1_f32; vocab_size];
        logits[7] = 5.0;
        harness.registry.insert_or_update_scoped(
            sid,
            crate::types::PrincipalScope::default(),
            fp,
            st,
            logits,
            Vec::new(),
        );
    }

    // Hold 1 external lease on `sid_ext` (not in `round_robin_queue`).
    assert!(harness.registry.acquire_lease(&sid_ext));
    assert_eq!(
        harness.registry.get(&sid_ext).map(|e| e.active_leases),
        Some(1)
    );

    let (cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);
    let mut ws = harness.state();
    assert!(enqueue_or_handle_command(
        WorkerCommand::YieldSlot {
            req: YieldRequest {
                session_id: sid_ext.clone(),
                expected_idle: Some(Duration::from_millis(50)),
            },
        },
        &mut ws,
        &mut cmd_rx,
    ));
    assert!(ws.session_registry.is_yielding(&sid_ext));
    assert_eq!(
        ws.session_registry.get(&sid_ext).map(|e| e.active_leases),
        Some(1),
        "YieldSlot MUST NOT decrement an unowned external lease when session has no leased RR task"
    );

    // Part B: Cancelled `round_robin_queue[0]` must be pruned at start of `step_one_interleaved_decode_slice`
    // so `round_robin_queue[1]` steps immediately in the same call!
    assert!(ws.session_registry.acquire_lease(&sid_head_cancelled));
    assert!(ws.session_registry.acquire_lease(&sid_second_active));
    ws.in_flight.store(2, Ordering::SeqCst);

    let (tx0, mut rx0) = mpsc::channel(EVENT_CHANNEL_CAP);
    let (tx1, mut rx1) = mpsc::channel(EVENT_CHANNEL_CAP);
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid_head_cancelled.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: tx0,
        cancel_token: Arc::new(AtomicBool::new(true)),
        session_id: sid_head_cancelled,
        prompt_tokens_len: PRIOR_TOKENS.len(),
        generated_count: 0,
        reused_tokens: PRIOR_TOKENS.len(),
        fp,
        max_tokens: 4,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(sid_second_active.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: tx1,
        cancel_token: Arc::new(AtomicBool::new(false)),
        session_id: sid_second_active,
        prompt_tokens_len: PRIOR_TOKENS.len(),
        generated_count: 0,
        reused_tokens: PRIOR_TOKENS.len(),
        fp,
        max_tokens: 4,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });

    assert!(
        step_one_interleaved_decode_slice(&mut ws),
        "step_one_interleaved_decode_slice must prune cancelled head and step round_robin_queue[1]"
    );
    assert!(matches!(
        rx0.try_recv(),
        Ok(TokenEvent::Done {
            reason: FinishReason::Cancelled,
            ..
        })
    ));
    let mut saw_second_delta = false;
    while let Ok(ev) = rx1.try_recv() {
        if matches!(ev, TokenEvent::Delta { .. } | TokenEvent::Token(_)) {
            saw_second_delta = true;
        }
    }
    assert!(
        saw_second_delta,
        "Active round_robin_queue[1] must decode a token after cancelled head is pruned"
    );
    drop(cmd_tx);
}

#[test]
fn test_round3_defect6_interleaved_prefill_device_lost_emits_failed_device_lost_and_done_error() {
    let Some((vk_engine, vk_ctx, ckpt_dir)) =
        try_build_vulkan_smoke_engine(SmokeArchFamily::Llama, true, 16)
    else {
        return;
    };
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::from_engine(vk_engine, ckpt_dir, opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let bg_sid = SessionId::new("d6-interleaved-bg-sid");
    let mut bg_st = SessionState::for_model(&harness.engine.model);
    bg_st.step = PRIOR_TOKENS.len();
    bg_st.token_history = PRIOR_TOKENS.to_vec();
    let mut bg_logits = vec![0.1_f32; vocab_size];
    bg_logits[5] = 5.0;
    harness.registry.insert_or_update_scoped(
        &bg_sid,
        crate::types::PrincipalScope::default(),
        fp,
        bg_st,
        bg_logits,
        Vec::new(),
    );
    assert!(harness.registry.acquire_lease(&bg_sid));

    // `bg_sid` (in RR queue) + prefilling turn = 2 in_flight.
    harness.in_flight.store(2, Ordering::SeqCst);
    let (bg_tx, mut bg_rx) = mpsc::channel(1);
    let (prefill_tx, mut prefill_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    let (cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);

    let mut ws = harness.state();
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(PRIOR_TOKENS.to_vec()),
            max_tokens: Some(1),
            greedy: true,
            session_id: Some(bg_sid.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: bg_tx,
        cancel_token: Arc::new(AtomicBool::new(false)),
        session_id: bg_sid,
        prompt_tokens_len: PRIOR_TOKENS.len(),
        generated_count: 0,
        reused_tokens: 0,
        fp,
        max_tokens: 1,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });

    let long_prompt: Vec<u32> = (10_u32..50_u32).collect();
    let prefill_req = GenerateRequest {
        prompt_tokens: Some(long_prompt),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(SessionId::new("d6-chunked-prefill-sid")),
        ..GenerateRequest::default()
    };
    let cancel_tok = Arc::new(AtomicBool::new(false));
    let vk_ctx_for_loss = Arc::clone(&vk_ctx);

    std::thread::scope(|s| {
        let loss_injector = s.spawn(move || {
            while bg_rx.is_empty() {
                std::thread::yield_now();
            }
            // `step_one_interleaved_decode_slice` is currently mid-execution inside `after_interleaved_prefill_chunk`!
            vk_ctx_for_loss.mark_lost();
            while let Some(ev) = bg_rx.blocking_recv() {
                if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
                    break;
                }
            }
        });

        dispatch_sliced_turn(
            &mut ws,
            &mut cmd_rx,
            &GenerationTask {
                turn_id: &TurnId::new("d6-prefill-turn"),
                req: &prefill_req,
                event_tx: &prefill_tx,
                cancel_token: &cancel_tok,
            },
            1,
        );
        loss_injector.join().expect("loss injector");
    });
    drop(cmd_tx);

    let mut saw_device_lost_failed = false;
    let mut saw_done_error = false;
    let mut saw_done_cancelled = false;
    while let Ok(ev) = prefill_rx.try_recv() {
        match ev {
            TokenEvent::Failed(RuntimeError::DeviceLost(_)) => saw_device_lost_failed = true,
            TokenEvent::Done {
                reason: FinishReason::Error,
                ..
            } => saw_done_error = true,
            TokenEvent::Done {
                reason: FinishReason::Cancelled,
                ..
            } => saw_done_cancelled = true,
            _ => {}
        }
    }
    assert!(
        saw_device_lost_failed,
        "Interleaved decode device_lost during chunked prefill MUST emit TokenEvent::Failed(DeviceLost)"
    );
    assert!(
        saw_done_error,
        "Interleaved decode device_lost during chunked prefill MUST emit TokenEvent::Done(FinishReason::Error)"
    );
    assert!(
        !saw_done_cancelled,
        "Interleaved decode device_lost during chunked prefill MUST NOT misreport FinishReason::Cancelled"
    );
    assert_eq!(ws.in_flight.load(Ordering::SeqCst), 0);
    assert!(
        !ws.engine.model.context.is_lost(),
        "dispatch_sliced_turn must recover the lost Vulkan context after interleaved prefill device_lost"
    );
}
