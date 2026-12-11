// verification-level: V5
//! Wave R5 Gate R integration suite for coalesced decode batch histogram deduplication
//! (`crates/flm-runtime/src/worker/decode_batch.rs`).
//!
//! Verifies through [`execute_prefilled_coalesced_subagent_wave`] (`process_round_robin_queue` ->
//! `try_execute_coalesced_decode_batch_quantum`) AND end-to-end [`run_worker`]:
//! 1. Multi-step initial subagent wave (`M = 3` concurrent sessions with `generated_count == 0`,
//!    `max_tokens = 4`, `quantum_tokens = 2`): executes `3` batched forward decode steps (producing
//!    tokens 2, 3, 4 after sampling token 1 from prefill) and records exact `count == 3`, `sum == 9`
//!    in [`decode_batch_size_snapshot`] — never inflating `count` by `+1` on the initial wave —
//!    while still incrementing [`coalesced_subagent_wave_reports_count`] by `1` and recording
//!    [`KERNEL_CPU_MOE_REFERENCE`].
//! 2. Single-token prefill-sample-only initial subagent wave (`M = 3` concurrent sessions with
//!    `generated_count == 0`, `max_tokens = 1`, where `steps_dispatched == 0`): records the initial
//!    wave once (`count == 1`, `sum == 3`) and increments [`coalesced_subagent_wave_reports_count`]
//!    by `1`.
//! 3. End-to-end `run_worker` multi-session round-robin execution (`M = 3`, `max_tokens = 4`,
//!    `quantum_tokens = 2`): records exact `count == 2`, `sum == 6` for the `2` batched decode steps
//!    following each session's initial 1-token prefill slice.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use flm_agent::TurnId;
use flm_engine::{Engine, PrefillChunkSize, create_cpu_device};
use flm_model::{ModelConfig, model::MlpModule};
use flm_runtime::{
    FinishReason, GenerateRequest, KERNEL_CPU_MOE_REFERENCE, PrefillAdmissionTracker,
    RuntimeMemoryController, RuntimeOptions, Scheduling, SessionExecutionMode, SessionId,
    StatsCollector, TokenEvent, WorkerCommand,
    lora::AdapterHotSwapManager,
    prefix_cache::PrefixCache,
    telemetry::{DEFAULT_FLIGHT_RECORDER_CAPACITY, FlightRecorder},
    worker::{
        DecodeBatchSizeSnapshot, WorkerLaunchParams,
        decode_batch::{
            coalesced_subagent_wave_reports_count, execute_prefilled_coalesced_subagent_wave,
            last_coalesced_wave_shader_kernel,
        },
        decode_batch_size_snapshot, reset_decode_batch_size_histogram, reset_max_batch_size,
        run_worker,
    },
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

static HISTOGRAM_GATE_R_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static TEST_REGISTRY_SEQ: AtomicU64 = AtomicU64::new(95_000);

const WAVE_SESSIONS: usize = 3;
const QUANTUM_TOKENS: usize = 2;
const MULTI_STEP_MAX_TOKENS: usize = 4;
const SINGLE_TOKEN_MAX_TOKENS: usize = 1;
const EXPECTED_PREFILLED_MULTI_STEP_BATCHES: u64 = 3;
const EXPECTED_PREFILLED_SINGLE_STEP_BATCHES: u64 = 1;
const EXPECTED_WORKER_SLICED_BATCHES: u64 = 2;
const PREFILL_SLOTS: usize = 4;
const PREFILL_CHUNK_TOKENS: usize = 16;
const CHANNEL_CAPACITY: usize = 32;
const TINY_NUM_LAYERS: usize = 2;
const TINY_NUM_EXPERTS: usize = 4;
const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 128;
const TINY_GROUP_SIZE: usize = 64;
const TINY_VOCAB: usize = 256;

const PROMPTS: [&[u32]; WAVE_SESSIONS] = [&[3, 7, 11, 15], &[4, 8, 12, 16], &[5, 9, 13, 17]];

fn build_moe_cpu_engine() -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN,
        intermediate_size: TINY_INTERMEDIATE,
        group_size: TINY_GROUP_SIZE,
        vocab_size: TINY_VOCAB,
    };
    let cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    let device = create_cpu_device();
    let mut model = flm_model::loader::make_dummy_model(device, &cfg);
    if let flm_model::modules::linear::QuantBuffer::Owned(ref mut slice) = model.lm_head.biases
        && let Some(arr) = Arc::get_mut(slice)
        && let Some(filler_rows) = arr.get_mut(5..69)
    {
        filler_rows.fill(half::bf16::from_f32(2.0));
    }
    let mut engine = Engine::new(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        flm_common::GenerationConfig::default(),
    )?;
    engine.force_cpu = true;
    engine.prefill_chunk_size = PrefillChunkSize::new(PREFILL_CHUNK_TOKENS)?;
    assert!(
        engine
            .model
            .layers
            .iter()
            .any(|l| matches!(l.mlp, MlpModule::Moe(_))),
        "TinyModelSpec with 2 layers must contain an MoE layer"
    );
    Ok(Arc::new(engine))
}

fn build_wave_requests(session_prefix: &str, max_tokens: usize) -> Vec<GenerateRequest> {
    PROMPTS
        .into_iter()
        .enumerate()
        .map(|(idx, prompt)| GenerateRequest {
            prompt_tokens: Some(prompt.to_vec()),
            max_tokens: Some(max_tokens),
            greedy: true,
            session_id: Some(SessionId::new(format!("{session_prefix}-{idx}"))),
            mode: SessionExecutionMode::Standard,
            ..GenerateRequest::default()
        })
        .collect()
}

fn assert_wave_events_complete(
    all_events: &[Vec<TokenEvent>],
    expected_deltas: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(all_events.len(), WAVE_SESSIONS);
    for (idx, events) in all_events.iter().enumerate() {
        let mut deltas = 0_usize;
        let mut done_reason = None;
        for ev in events {
            match *ev {
                TokenEvent::Delta { .. } => deltas += 1,
                TokenEvent::Done { reason, .. } => done_reason = Some(reason),
                TokenEvent::Failed(ref err) => {
                    return Err(format!("session {idx} failed unexpectedly: {err}").into());
                }
                _ => {}
            }
        }
        assert_eq!(
            deltas, expected_deltas,
            "session {idx} must emit {expected_deltas} token deltas"
        );
        assert_eq!(
            done_reason,
            Some(FinishReason::Length),
            "session {idx} must finish with FinishReason::Length"
        );
    }
    Ok(())
}

async fn run_end_to_end_worker_wave(
    engine: Arc<Engine>,
    session_prefix: &str,
    max_tokens: usize,
) -> Result<DecodeBatchSizeSnapshot, Box<dyn std::error::Error>> {
    let spill_dir = tempfile::tempdir()?;
    let mut options = RuntimeOptions {
        max_queue_depth: CHANNEL_CAPACITY,
        max_active_prefill_slots: PREFILL_SLOTS,
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: QUANTUM_TOKENS,
        },
        ..RuntimeOptions::default()
    };
    options.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());

    let (command_tx, command_rx) = mpsc::channel(CHANNEL_CAPACITY);
    let mut receivers = Vec::with_capacity(WAVE_SESSIONS);
    for (idx, req) in build_wave_requests(session_prefix, max_tokens)
        .into_iter()
        .enumerate()
    {
        let (event_tx, event_rx) = mpsc::channel(CHANNEL_CAPACITY);
        command_tx
            .send(WorkerCommand::Generate {
                turn_id: TurnId::new(format!("wave-r5-turn-{session_prefix}-{idx}")),
                req: Box::new(req),
                event_tx,
                cancel_token: Arc::new(AtomicBool::new(false)),
                emitted_accepted: false,
            })
            .await
            .map_err(|e| format!("failed to enqueue Generate {idx}: {e}"))?;
        receivers.push(event_rx);
    }

    reset_max_batch_size();
    reset_decode_batch_size_histogram();

    let registry_id = TEST_REGISTRY_SEQ.fetch_add(1, Ordering::Relaxed);
    let shared_engine = Arc::new(RwLock::new(engine));
    let stats = Arc::new(StatsCollector::new());
    let in_flight = Arc::new(AtomicUsize::new(WAVE_SESSIONS));
    let memory_controller = Arc::new(RuntimeMemoryController::new(
        Arc::new(Mutex::new(PrefixCache::host_only())),
        0,
    ));
    let flight_recorder = Arc::new(FlightRecorder::new(DEFAULT_FLIGHT_RECORDER_CAPACITY));
    let prefill_tracker = Arc::new(PrefillAdmissionTracker::new(
        options.effective_prefill_slots(),
    ));
    let lora_manager = Arc::new(AdapterHotSwapManager::new());

    let worker_join = std::thread::spawn(move || {
        run_worker(WorkerLaunchParams {
            registry_id,
            shared_engine: &shared_engine,
            command_rx,
            options: &options,
            stats: &stats,
            in_flight: &in_flight,
            memory_controller: &memory_controller,
            flight_recorder: &flight_recorder,
            prefill_tracker: &prefill_tracker,
            lora_manager: &lora_manager,
        });
    });

    for (idx, mut rx) in receivers.into_iter().enumerate() {
        let mut deltas = 0_usize;
        let mut done_reason = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                TokenEvent::Delta { .. } => deltas += 1,
                TokenEvent::Done { reason, .. } => {
                    done_reason = Some(reason);
                    break;
                }
                TokenEvent::Failed(err) => {
                    return Err(format!("worker session {idx} failed: {err}").into());
                }
                _ => {}
            }
        }
        assert_eq!(deltas, max_tokens);
        assert_eq!(done_reason, Some(FinishReason::Length));
    }

    command_tx
        .send(WorkerCommand::Shutdown)
        .await
        .map_err(|e| format!("failed to send Shutdown: {e}"))?;
    worker_join
        .join()
        .map_err(|payload| format!("worker thread panicked: {payload:?}"))?;

    Ok(decode_batch_size_snapshot())
}

#[tokio::test]
async fn test_wave_r5_decode_batch_histogram_exact_multi_step_and_single_token_waves()
-> Result<(), Box<dyn std::error::Error>> {
    let guard = HISTOGRAM_GATE_R_LOCK.lock().await;
    let engine = build_moe_cpu_engine()?;
    let wave_m_u64 = u64::try_from(WAVE_SESSIONS)?;

    let spill_dir = tempfile::tempdir()?;
    let mut options = RuntimeOptions {
        max_queue_depth: CHANNEL_CAPACITY,
        max_active_prefill_slots: PREFILL_SLOTS,
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: QUANTUM_TOKENS,
        },
        ..RuntimeOptions::default()
    };
    options.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());

    // 1. Multi-step initial subagent wave (`generated_count == 0`, `M = 3`, `max_tokens = 4`, `quantum = 2`):
    //    Token 1 is sampled from prefill; tokens 2, 3, 4 are produced by 3 batched forward steps.
    reset_max_batch_size();
    reset_decode_batch_size_histogram();
    let multi_reports_before = coalesced_subagent_wave_reports_count();
    let multi_events = execute_prefilled_coalesced_subagent_wave(
        &engine,
        &options,
        build_wave_requests("r5-prefilled-multi", MULTI_STEP_MAX_TOKENS),
    )?;
    assert_wave_events_complete(&multi_events, MULTI_STEP_MAX_TOKENS)?;
    let multi_snap = decode_batch_size_snapshot();
    let multi_wave_delta =
        coalesced_subagent_wave_reports_count().saturating_sub(multi_reports_before);

    assert_eq!(
        multi_snap,
        DecodeBatchSizeSnapshot {
            bucket_1: 0,
            bucket_2: 0,
            bucket_4: EXPECTED_PREFILLED_MULTI_STEP_BATCHES,
            bucket_8: EXPECTED_PREFILLED_MULTI_STEP_BATCHES,
            count: EXPECTED_PREFILLED_MULTI_STEP_BATCHES,
            sum: EXPECTED_PREFILLED_MULTI_STEP_BATCHES * wave_m_u64,
        },
        "Gate R: initial subagent wave with steps_dispatched >= 1 double-counted histogram by +1: {multi_snap:?}"
    );
    assert_eq!(
        multi_wave_delta, 1,
        "initial multi-step subagent wave must still record 1 coalesced wave report"
    );
    assert_eq!(
        last_coalesced_wave_shader_kernel(),
        Some(KERNEL_CPU_MOE_REFERENCE)
    );

    // 2. 1-token prefill-sample-only initial subagent wave (`generated_count == 0`, `M = 3`, `max_tokens = 1`):
    //    `continuing_count == 0` -> `steps_dispatched == 0` -> must STILL record 1 batch of size 3!
    reset_decode_batch_size_histogram();
    let single_reports_before = coalesced_subagent_wave_reports_count();
    let single_events = execute_prefilled_coalesced_subagent_wave(
        &engine,
        &options,
        build_wave_requests("r5-prefilled-single", SINGLE_TOKEN_MAX_TOKENS),
    )?;
    assert_wave_events_complete(&single_events, SINGLE_TOKEN_MAX_TOKENS)?;
    let single_snap = decode_batch_size_snapshot();
    let single_wave_delta =
        coalesced_subagent_wave_reports_count().saturating_sub(single_reports_before);

    assert_eq!(
        single_snap,
        DecodeBatchSizeSnapshot {
            bucket_1: 0,
            bucket_2: 0,
            bucket_4: EXPECTED_PREFILLED_SINGLE_STEP_BATCHES,
            bucket_8: EXPECTED_PREFILLED_SINGLE_STEP_BATCHES,
            count: EXPECTED_PREFILLED_SINGLE_STEP_BATCHES,
            sum: EXPECTED_PREFILLED_SINGLE_STEP_BATCHES * wave_m_u64,
        },
        "Gate R: 1-token coalesced wave (steps_dispatched == 0) must record 1 batch of size {WAVE_SESSIONS}: {single_snap:?}"
    );
    assert_eq!(single_wave_delta, 1);
    assert_eq!(
        last_coalesced_wave_shader_kernel(),
        Some(KERNEL_CPU_MOE_REFERENCE)
    );

    // 3. End-to-end `run_worker` concurrent RoundRobin wave (`M = 3`, `max_tokens = 4`, `quantum = 2`):
    let worker_snap =
        run_end_to_end_worker_wave(Arc::clone(&engine), "r5-worker-e2e", MULTI_STEP_MAX_TOKENS)
            .await?;
    assert_eq!(
        worker_snap,
        DecodeBatchSizeSnapshot {
            bucket_1: 0,
            bucket_2: 0,
            bucket_4: EXPECTED_WORKER_SLICED_BATCHES,
            bucket_8: EXPECTED_WORKER_SLICED_BATCHES,
            count: EXPECTED_WORKER_SLICED_BATCHES,
            sum: EXPECTED_WORKER_SLICED_BATCHES * wave_m_u64,
        }
    );

    // 4. Gate R (`P1-1` & `P1-2`):
    //    - `execute_prefilled_coalesced_subagent_wave` with `DEFAULT_MAX_NEW_TOKENS` (`128 > 64`)
    //      must size its per-session event buffer dynamically so all `128` deltas + `Done(Length)`
    //      arrive without self-backpressure abort (`aborted_decode_count()` delta == `0`).
    //    - Dropping the wave's `SessionRegistry` must NOT collide with `registry_id == 1` or wipe
    //      existing context checkpoints registered under `registry_id == 1`.
    let primary_sid = SessionId::new("r5-primary-runtime-ctx-ckpt");
    let primary_scope = flm_runtime::PrincipalScope::default();
    let dummy_state = flm_engine::SessionState::for_model(&engine.model);
    let dummy_logits = vec![0.0_f32; TINY_VOCAB];
    let seeded_ckpt =
        flm_runtime::checkpoint::ContextCheckpoint::capture(&dummy_state, &dummy_logits);
    flm_runtime::checkpoint::store_scoped_session_ctx_checkpoints(
        1,
        &primary_scope,
        &primary_sid,
        vec![seeded_ckpt],
    );

    let aborted_before = flm_runtime::aborted_decode_count();
    let long_max_tokens = flm_runtime::config::DEFAULT_MAX_NEW_TOKENS;
    let mut long_requests = Vec::with_capacity(PROMPTS.len());
    for (idx, prompt) in PROMPTS.into_iter().enumerate() {
        let seed_offset = u64::try_from(idx)?;
        long_requests.push(GenerateRequest {
            prompt_tokens: Some(prompt.to_vec()),
            max_tokens: Some(long_max_tokens),
            greedy: false,
            temperature: 100.0,
            top_k: Some(64),
            top_p: Some(1.0),
            seed: Some(777 + seed_offset),
            session_id: Some(SessionId::new(format!("r5-prefilled-128-{idx}"))),
            mode: SessionExecutionMode::Standard,
            ..GenerateRequest::default()
        });
    }
    let long_events = execute_prefilled_coalesced_subagent_wave(&engine, &options, long_requests)?;
    assert_wave_events_complete(&long_events, long_max_tokens)?;
    assert_eq!(
        flm_runtime::aborted_decode_count(),
        aborted_before,
        "Gate R (P1-2): 128-token prefilled wave must not trigger channel backpressure abort"
    );
    let preserved_ckpts = flm_runtime::checkpoint::get_scoped_session_ctx_checkpoints(
        1,
        &primary_scope,
        &primary_sid,
    );
    assert_eq!(
        preserved_ckpts.len(),
        1,
        "Gate R (P1-1): dropping prefilled wave registry must not wipe registry_id=1 context checkpoints"
    );
    drop(
        flm_runtime::checkpoint::take_scoped_session_ctx_checkpoints(
            1,
            &primary_scope,
            &primary_sid,
        ),
    );

    reset_decode_batch_size_histogram();
    drop(guard);
    Ok(())
}
