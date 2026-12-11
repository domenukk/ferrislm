// verification-level: V5
//! Unit tests for Wave 3C worker scheduling, rollback, and 1:1 lease invariants.

use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_agent::TurnId;
use flm_common::GenerationConfig;
use flm_engine::{Engine, SessionState};
use flm_testkit::{DEFAULT_SMOKE_SEED, SmokeArchFamily, SmokeCheckpointSpec};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

use super::{
    admit_prefill_wave,
    slice::{
        dispatch_sliced_turn, execute_generation_with_queue, fail_popped_slice_task,
        rollback_queued_slice_task,
    },
    step_one_interleaved_decode_slice,
    types::{
        ActiveSliceTask, GenerationTask, PrefillAdmissionQueue, PrefillAdmissionTracker,
        WorkerState,
    },
};
use crate::{
    config::{RuntimeOptions, Scheduling},
    lora::AdapterHotSwapManager,
    memory_pressure::RuntimeMemoryController,
    prefix_cache::{ConfigFingerprint, PrefixCache, PrefixHash},
    session::{AnchorSnapshot, SessionRegistry},
    stats::StatsCollector,
    telemetry::FlightRecorder,
    tiered_state::TieredSessionState,
    types::{
        FinishReason, GenerateRequest, MemoryPressure, ResidencySignature, SessionId, ThermalState,
        TokenEvent,
    },
};

pub(super) const PRIOR_TOKENS: [u32; 4] = [11, 22, 33, 44];
pub(super) const EXTENDED_TOKENS: [u32; 6] = [11, 22, 33, 44, 55, 66];
pub(super) const EVENT_CHANNEL_CAP: usize = 32;
pub(super) const CMD_CHANNEL_CAP: usize = 16;

pub(super) fn build_unit_smoke_engine_for_arch(
    arch: SmokeArchFamily,
) -> (Arc<Engine>, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt_path = SmokeCheckpointSpec::new(arch)
        .with_seed(DEFAULT_SMOKE_SEED)
        .create_in_dir(dir.path())
        .expect("smoke checkpoint");
    let dev = flm_engine::create_cpu_device();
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
    let engine =
        Engine::new(Arc::new(model), Arc::new(tok), GenerationConfig::default()).expect("engine");
    (Arc::new(engine), dir)
}

pub(super) fn build_unit_smoke_engine() -> (Arc<Engine>, tempfile::TempDir) {
    build_unit_smoke_engine_for_arch(SmokeArchFamily::Llama)
}

pub(super) struct TestWorkerHarness {
    pub(super) engine: Arc<Engine>,
    pub(super) shared_engine: Arc<RwLock<Arc<Engine>>>,
    pub(super) registry: SessionRegistry,
    pub(super) options: RuntimeOptions,
    pub(super) stats: StatsCollector,
    pub(super) in_flight: Arc<AtomicUsize>,
    pub(super) flight_recorder: Arc<FlightRecorder>,
    pub(super) lora_manager: Arc<AdapterHotSwapManager>,
    pub(super) tracker: Arc<PrefillAdmissionTracker>,
    _ckpt_dir: tempfile::TempDir,
    _spill_dir: tempfile::TempDir,
}

impl TestWorkerHarness {
    pub(super) fn new(options: RuntimeOptions) -> Self {
        let (engine, ckpt_dir) = build_unit_smoke_engine();
        Self::from_engine(engine, ckpt_dir, options)
    }

    pub(super) fn from_engine(
        engine: Arc<Engine>,
        ckpt_dir: tempfile::TempDir,
        options: RuntimeOptions,
    ) -> Self {
        let spill_dir = tempfile::tempdir().expect("spill tempdir");
        let mut opts = options;
        opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
        let shared_engine = Arc::new(RwLock::new(Arc::clone(&engine)));
        let memory_controller = Arc::new(RuntimeMemoryController::new(
            Arc::new(std::sync::Mutex::new(PrefixCache::host_only())),
            16,
        ));
        let registry = SessionRegistry::new(opts.effective_max_sessions(), opts.session_idle_ttl)
            .with_tiering(opts.state_tiering.clone())
            .with_memory_controller(memory_controller);
        let tracker = Arc::new(PrefillAdmissionTracker::new(opts.effective_prefill_slots()));
        Self {
            engine,
            shared_engine,
            registry,
            options: opts,
            stats: StatsCollector::new(),
            in_flight: Arc::new(AtomicUsize::new(0)),
            flight_recorder: Arc::new(FlightRecorder::new(64)),
            lora_manager: Arc::new(AdapterHotSwapManager::new()),
            tracker,
            _ckpt_dir: ckpt_dir,
            _spill_dir: spill_dir,
        }
    }

    pub(super) fn state(&mut self) -> WorkerState<'_> {
        let prefill_queue = PrefillAdmissionQueue::new(
            self.options.effective_prefill_slots(),
            Arc::clone(&self.tracker),
        );
        let cached_base_template = super::types::CachedBaseChatTemplate::for_engine(&self.engine);
        WorkerState {
            engine: &mut self.engine,
            shared_engine: &self.shared_engine,
            cached_base_template,
            session_registry: &mut self.registry,
            options: &self.options,
            stats: &self.stats,
            in_flight: &self.in_flight,
            memory_pressure: MemoryPressure::Normal,
            thermal_state: ThermalState::Nominal,
            prefill_queue,
            round_robin_queue: VecDeque::new(),
            flight_recorder: &self.flight_recorder,
            lora_manager: &self.lora_manager,
        }
    }

    pub(super) fn fingerprint(&self) -> ConfigFingerprint {
        ConfigFingerprint::from_config(
            &self.engine.model.config,
            None,
            None,
            self.engine.model.config.max_position_embeddings,
        )
    }
}

#[test]
fn test_wave3c_defect1_interleaved_and_popped_slice_failure_rolls_back_and_emits_done_error() {
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::new(opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let sid = SessionId::new("defect1-popped-fail-sid");
    let mut prior_st = SessionState::for_model(&harness.engine.model);
    prior_st.step = PRIOR_TOKENS.len();
    prior_st.token_history = PRIOR_TOKENS.to_vec();
    let prior_logits = vec![0.25_f32; vocab_size];
    harness.registry.insert_or_update_scoped(
        &sid,
        crate::types::PrincipalScope::default(),
        fp,
        prior_st.clone(),
        prior_logits.clone(),
        Vec::new(),
    );
    // Hold 1 external lease + 1 slice lease (`active_leases == 2`), then hollow tiered_state to
    // `Evicted` so `acquire_hot_session` fails post-pop in `step_one_interleaved_decode_slice`.
    assert!(harness.registry.acquire_lease(&sid));
    assert!(harness.registry.acquire_lease(&sid));
    if let Some(entry) = harness.registry.get_mut(&sid) {
        entry.tiered_state = TieredSessionState::Evicted {
            prefix_hash: PrefixHash::from_tokens(&PRIOR_TOKENS),
            history_len: PRIOR_TOKENS.len(),
        };
    }

    harness.in_flight.store(1, Ordering::SeqCst);
    let (event_tx, mut event_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    let cancel_token = Arc::new(AtomicBool::new(false));
    let mut ws = harness.state();
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(4),
            session_id: Some(sid.clone()),
            ..GenerateRequest::default()
        }),
        event_tx,
        cancel_token,
        session_id: sid.clone(),
        prompt_tokens_len: EXTENDED_TOKENS.len(),
        generated_count: 1,
        reused_tokens: PRIOR_TOKENS.len(),
        fp,
        max_tokens: 4,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 1,
        lease_acquired: true,
        prior_snapshot: Some((prior_st, prior_logits, Vec::new())),
        prior_gpu_meta: None,
    });

    assert!(!step_one_interleaved_decode_slice(&mut ws));
    assert_eq!(ws.in_flight.load(Ordering::SeqCst), 0);
    let restored = ws
        .session_registry
        .get(&sid)
        .expect("restored prior session");
    assert!(
        restored.is_hot(),
        "Session must be restored to Hot, not Evicted zombie"
    );
    assert_eq!(restored.token_history(), &PRIOR_TOKENS);
    assert_eq!(
        restored.active_leases, 1,
        "Slice failure must release its own lease once while preserving external lease"
    );

    let mut saw_failed = false;
    let mut saw_done_error = false;
    while let Ok(ev) = event_rx.try_recv() {
        match ev {
            TokenEvent::Failed(_) => saw_failed = true,
            TokenEvent::Done {
                reason: FinishReason::Error,
                ..
            } => saw_done_error = true,
            _ => {}
        }
    }
    assert!(
        saw_failed,
        "Post-pop promotion failure must emit TokenEvent::Failed"
    );
    assert!(
        saw_done_error,
        "Post-pop promotion failure must emit TokenEvent::Done(FinishReason::Error)"
    );

    // Also verify `fail_popped_slice_task` evicts cleanly when `reused_tokens == 0`
    let turn1_sid = SessionId::new("defect1-turn1-evict-sid");
    let st_t1 = SessionState::for_model(&ws.engine.model);
    ws.session_registry
        .insert_or_update(&turn1_sid, st_t1, vec![0.1_f32; vocab_size]);
    assert!(ws.session_registry.acquire_lease(&turn1_sid));
    ws.in_flight.store(1, Ordering::SeqCst);
    let (tx2, mut rx2) = mpsc::channel(EVENT_CHANNEL_CAP);
    fail_popped_slice_task(
        &mut ws,
        ActiveSliceTask {
            req: Box::new(GenerateRequest::default()),
            event_tx: tx2,
            cancel_token: Arc::new(AtomicBool::new(false)),
            session_id: turn1_sid.clone(),
            prompt_tokens_len: 4,
            generated_count: 0,
            reused_tokens: 0,
            fp,
            max_tokens: 4,
            stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
            credits: 1,
            lease_acquired: true,
            prior_snapshot: None,
            prior_gpu_meta: None,
        },
        None,
        Some(crate::error::RuntimeError::InvalidRequest(
            "bad schema".to_owned(),
        )),
    );
    assert!(ws.session_registry.get(&turn1_sid).is_none());
    assert_eq!(ws.in_flight.load(Ordering::SeqCst), 0);
    let mut saw_t1_done = false;
    while let Ok(ev) = rx2.try_recv() {
        if matches!(
            ev,
            TokenEvent::Done {
                reason: FinishReason::Error,
                ..
            }
        ) {
            saw_t1_done = true;
        }
    }
    assert!(saw_t1_done);
}

#[test]
fn test_wave3c_defect2_and_3_same_session_and_disjoint_affinity_wait_in_prefill_queue() {
    let opts = RuntimeOptions {
        scheduling: Scheduling::ResidencyAffinity {
            quantum_tokens: 2,
            min_jaccard: 0.75,
            max_concurrent: 4,
        },
        max_active_prefill_slots: 2,
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::new(opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;

    let active_sid = SessionId::new("affinity-active-sid");
    let disjoint_sid = SessionId::new("affinity-disjoint-sid");
    let compatible_sid = SessionId::new("affinity-compatible-sid");

    for (sid, expert_bit) in [
        (&active_sid, 0usize),
        (&disjoint_sid, 15usize),
        (&compatible_sid, 0usize),
    ] {
        let mut st = SessionState::for_model(&harness.engine.model);
        st.step = PRIOR_TOKENS.len();
        st.token_history = PRIOR_TOKENS.to_vec();
        harness.registry.insert_or_update_scoped(
            sid,
            crate::types::PrincipalScope::default(),
            fp,
            st,
            vec![0.5_f32; vocab_size],
            Vec::new(),
        );
        if let Some(entry) = harness.registry.get_mut(sid) {
            let mut sig = ResidencySignature::empty();
            sig.record_expert(0, expert_bit);
            entry.residency_signature = sig;
        }
    }

    let (_cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);
    let mut ws = harness.state();
    let (active_tx, _active_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    ws.round_robin_queue.push_back(ActiveSliceTask {
        req: Box::new(GenerateRequest {
            session_id: Some(active_sid.clone()),
            ..GenerateRequest::default()
        }),
        event_tx: active_tx,
        cancel_token: Arc::new(AtomicBool::new(false)),
        session_id: active_sid.clone(),
        prompt_tokens_len: 4,
        generated_count: 1,
        reused_tokens: 0,
        fp,
        max_tokens: 8,
        stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
        credits: 2,
        lease_acquired: false,
        prior_snapshot: None,
        prior_gpu_meta: None,
    });

    // Enqueue same-session turn AND disjoint-affinity turn: both must wait (`Some(0)` admitted)
    let (same_tx, _same_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    ws.prefill_queue.enqueue(
        TurnId::new("turn-same-sid"),
        Box::new(GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(2),
            session_id: Some(active_sid),
            ..GenerateRequest::default()
        }),
        same_tx,
        Arc::new(AtomicBool::new(false)),
    );
    let (disjoint_tx, _disjoint_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    ws.prefill_queue.enqueue(
        TurnId::new("turn-disjoint-sid"),
        Box::new(GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(2),
            session_id: Some(disjoint_sid),
            ..GenerateRequest::default()
        }),
        disjoint_tx,
        Arc::new(AtomicBool::new(false)),
    );

    assert!(!super::can_admit_prefill_to_execution(&ws));
    assert_eq!(admit_prefill_wave(&mut ws, &mut cmd_rx), Some(0));
    assert_eq!(ws.prefill_queue.len(), 2);

    // Enqueue a compatible-affinity turn on a distinct session: it IS eligible and admitted!
    let (compat_tx, _compat_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    ws.in_flight.store(1, Ordering::SeqCst);
    ws.prefill_queue.enqueue(
        TurnId::new("turn-compat-sid"),
        Box::new(GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(2),
            greedy: true,
            session_id: Some(compatible_sid.clone()),
            ..GenerateRequest::default()
        }),
        compat_tx,
        Arc::new(AtomicBool::new(false)),
    );
    assert!(super::can_admit_prefill_to_execution(&ws));
    assert_eq!(admit_prefill_wave(&mut ws, &mut cmd_rx), Some(1));
    assert_eq!(
        ws.prefill_queue.len(),
        2,
        "Same-session and disjoint-affinity requests must remain cleanly queued"
    );
    assert!(
        ws.round_robin_queue
            .iter()
            .any(|t| t.session_id == compatible_sid),
        "Compatible-affinity request must enter sliced round_robin_queue instead of exclusive hijack"
    );
}

#[test]
fn test_wave3c_defect4_rollback_queued_slice_task_evicts_non_hot_gpu_session_without_host_anchor() {
    let mut harness = TestWorkerHarness::new(RuntimeOptions::default());
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;
    let sid = SessionId::new("defect4-gpu-non-hot-rollback");

    let mut st = SessionState::for_model(&harness.engine.model);
    st.force_cpu = false;
    st.step = PRIOR_TOKENS.len();
    st.token_history = PRIOR_TOKENS.to_vec();
    let device_only_anchor =
        AnchorSnapshot::new_device(PRIOR_TOKENS.to_vec(), 0, vec![0.5_f32; vocab_size], &st);
    harness.registry.insert_or_update_scoped(
        &sid,
        crate::types::PrincipalScope::default(),
        fp,
        st,
        vec![0.5_f32; vocab_size],
        vec![device_only_anchor.clone()],
    );
    assert!(harness.registry.acquire_lease(&sid));
    if let Some(entry) = harness.registry.get_mut(&sid) {
        entry.tiered_state = TieredSessionState::Evicted {
            prefix_hash: PrefixHash::from_tokens(&PRIOR_TOKENS),
            history_len: PRIOR_TOKENS.len(),
        };
    }

    harness.in_flight.store(1, Ordering::SeqCst);
    let (event_tx, mut event_rx) = mpsc::channel(EVENT_CHANNEL_CAP);
    let mut ws = harness.state();
    rollback_queued_slice_task(
        &mut ws,
        ActiveSliceTask {
            req: Box::new(GenerateRequest {
                session_id: Some(sid.clone()),
                ..GenerateRequest::default()
            }),
            event_tx,
            cancel_token: Arc::new(AtomicBool::new(true)),
            session_id: sid.clone(),
            prompt_tokens_len: EXTENDED_TOKENS.len(),
            generated_count: 1,
            reused_tokens: PRIOR_TOKENS.len(),
            fp,
            max_tokens: 8,
            stream_decoder: crate::worker::reasoning_governor::DecodeStream::new(),
            credits: 1,
            lease_acquired: true,
            prior_snapshot: None,
            prior_gpu_meta: Some((
                PRIOR_TOKENS.len(),
                vec![0.5_f32; vocab_size],
                vec![device_only_anchor],
            )),
        },
    );

    assert!(
        ws.session_registry.get(&sid).is_none(),
        "Non-hot GPU session lacking host anchor must be evicted rather than corrupted into step=4, token_history=[]"
    );
    assert_eq!(ws.in_flight.load(Ordering::SeqCst), 0);
    assert!(matches!(
        event_rx.try_recv(),
        Ok(TokenEvent::Done {
            reason: FinishReason::Cancelled,
            ..
        })
    ));
}

#[test]
fn test_wave3c_defect5_strict_one_to_one_lease_pairing_preserves_external_lease_on_cancel() {
    let opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        ..RuntimeOptions::default()
    };
    let mut harness = TestWorkerHarness::new(opts);
    let fp = harness.fingerprint();
    let vocab_size = harness.engine.model.config.vocab_size;
    let sid = SessionId::new("defect5-leased-cancel-sid");

    let mut base_st = SessionState::for_model(&harness.engine.model);
    base_st.step = PRIOR_TOKENS.len();
    base_st.token_history = PRIOR_TOKENS.to_vec();
    let mut init_logits = vec![0.1_f32; vocab_size];
    init_logits[5] = 4.0;
    harness.registry.insert_or_update_scoped(
        &sid,
        crate::types::PrincipalScope::default(),
        fp,
        base_st,
        init_logits,
        Vec::new(),
    );

    // Acquire 1 external lease; any cancelled turn on `sid` MUST leave `active_leases == 1`!
    assert!(harness.registry.acquire_lease(&sid));
    assert_eq!(harness.registry.get(&sid).map(|e| e.active_leases), Some(1));

    let (_cmd_tx, mut cmd_rx) = mpsc::channel(CMD_CHANNEL_CAP);

    // 1. Exclusive turn cancelled DURING decode (`execute_generation_with_queue(..., None, ...)`)
    {
        harness.in_flight.store(1, Ordering::SeqCst);
        let (tx, mut rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let cancel_tok = Arc::new(AtomicBool::new(false));
        let cancel_on_delta = Arc::clone(&cancel_tok);
        let req = GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(6),
            greedy: true,
            session_id: Some(sid.clone()),
            ..GenerateRequest::default()
        };
        let mut saw_decode_delta = false;
        let mut saw_cancelled_done = false;
        std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let mut got_delta = false;
                let mut got_cancel_done = false;
                while let Some(ev) = rx.blocking_recv() {
                    match ev {
                        TokenEvent::Delta { .. } | TokenEvent::Token(_) => {
                            got_delta = true;
                            cancel_on_delta.store(true, Ordering::Release);
                        }
                        TokenEvent::Done {
                            reason: FinishReason::Cancelled,
                            ..
                        } => {
                            got_cancel_done = true;
                            break;
                        }
                        TokenEvent::Done { .. } | TokenEvent::Failed(_) => break,
                        _ => {}
                    }
                }
                (got_delta, got_cancel_done)
            });
            let mut ctx = harness.state();
            let mut wctx = ctx.as_context();
            execute_generation_with_queue(
                &mut wctx,
                None,
                &GenerationTask {
                    turn_id: &TurnId::new("excl-cancel"),
                    req: &req,
                    event_tx: &tx,
                    cancel_token: &cancel_tok,
                },
            );
            drop(tx);
            let (d, c) = reader.join().expect("decode cancel reader");
            saw_decode_delta = d;
            saw_cancelled_done = c;
        });
        assert!(
            saw_decode_delta,
            "Exclusive turn must enter decode and emit at least 1 delta before cancelling"
        );
        assert!(
            saw_cancelled_done,
            "Mid-decode exclusive cancellation must emit Done(Cancelled)"
        );
    }
    assert_eq!(
        harness.in_flight.load(Ordering::SeqCst),
        0,
        "Exclusive mid-decode cancellation must decrement in_flight back to 0"
    );
    let after_excl = harness
        .registry
        .get(&sid)
        .expect("session preserved after mid-decode cancel");
    assert!(
        after_excl.is_hot(),
        "Exclusive mid-decode cancellation must restore session to Hot tier"
    );
    assert_eq!(
        after_excl.token_history(),
        &PRIOR_TOKENS,
        "Exclusive mid-decode cancellation must roll back token_history to PRIOR_TOKENS"
    );
    assert_eq!(
        after_excl.active_leases, 1,
        "Exclusive cancellation must not double-release and clobber external lease"
    );

    // 2. Sliced turn yielding into round_robin_queue and then cancelled via rollback_queued_slice_task
    {
        harness.in_flight.store(1, Ordering::SeqCst);
        let (tx, _rx) = mpsc::channel(EVENT_CHANNEL_CAP);
        let cancel_tok = Arc::new(AtomicBool::new(false));
        let req = GenerateRequest {
            prompt_tokens: Some(EXTENDED_TOKENS.to_vec()),
            max_tokens: Some(6),
            greedy: true,
            session_id: Some(sid.clone()),
            ..GenerateRequest::default()
        };
        let mut ws = harness.state();
        dispatch_sliced_turn(
            &mut ws,
            &mut cmd_rx,
            &GenerationTask {
                turn_id: &TurnId::new("sliced-cancel"),
                req: &req,
                event_tx: &tx,
                cancel_token: &cancel_tok,
            },
            1,
        );
        assert_eq!(
            ws.session_registry.get(&sid).map(|e| e.active_leases),
            Some(2),
            "Active sliced turn in round_robin_queue must add exactly 1 lease on top of external lease"
        );
        cancel_tok.store(true, Ordering::Release);
        let queued = ws.round_robin_queue.pop_front().expect("queued slice");
        rollback_queued_slice_task(&mut ws, queued);
    }
    assert_eq!(
        harness.registry.get(&sid).map(|e| e.active_leases),
        Some(1),
        "Sliced rollback must release its 1 lease once, preserving external lease == 1"
    );
    assert_eq!(
        harness.registry.demote_unleased_sessions_for_trim(
            crate::memory_pressure::MemoryTrimLevel::RunningCritical
        ),
        0,
        "Session with preserved external lease must remain protected from trim demotion"
    );
    harness.registry.release_lease(&sid);
    assert!(!harness.registry.is_leased(&sid));
}

mod round3;
