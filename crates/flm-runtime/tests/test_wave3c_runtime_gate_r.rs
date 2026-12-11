// verification-level: V5
//! Wave 3C Gate R (Red-Before-Green) verification tests for `flm-runtime`.

use std::sync::{Arc, atomic::AtomicBool};

use flm_agent::TokenCount;
use flm_common::GenerationConfig;
use flm_engine::{Engine, StreamMode, StreamOptions};
use flm_runtime::{
    FinishReason, GenerateRequest, LocalBackend, MemoryTrimLevel, ModelBenchmarkConfig,
    RuntimeOptions, Scheduling, SessionId, StateTieringConfig, TokenEvent, YieldRequest,
    run_model_benchmark, run_model_benchmark_with_engine,
};
use flm_stream::{IoPool, SlotPool, VulkanSlotPool};
use flm_testkit::{DEFAULT_SMOKE_SEED, SmokeArchFamily, SmokeCheckpointSpec};
use flm_tokenizer::BpeTokenizer;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn build_smoke_tokenizer(vocab_size: usize) -> TestResult<Arc<BpeTokenizer>> {
    use flm_tokenizer::bpe_constants::dummy_tokens::{
        BOS_ID, MOCK_VOCAB_SIZE, ROLE_END_ID, UNK_ID, build_mock_vocab,
    };
    let mut vocab = build_mock_vocab();
    let target_u32 = u32::try_from(vocab_size).unwrap_or(MOCK_VOCAB_SIZE);
    for extra_id in MOCK_VOCAB_SIZE..target_u32 {
        vocab.insert(format!("tok_{extra_id} "), extra_id);
    }
    let tok = BpeTokenizer::from_vocab(vocab, Some(ROLE_END_ID.get()), Some(BOS_ID.get()))
        .with_unk_token(UNK_ID)?;
    Ok(Arc::new(tok))
}

fn build_smoke_cpu_engine() -> TestResult<(Arc<Engine>, tempfile::TempDir)> {
    let ckpt_dir = tempfile::tempdir()?;
    let ckpt_path = SmokeCheckpointSpec::new(SmokeArchFamily::Llama)
        .with_seed(DEFAULT_SMOKE_SEED)
        .create_in_dir(ckpt_dir.path())?;
    let dev = flm_engine::create_cpu_device();
    let model = flm_model::load_model_from_dir_with_arch(dev, &ckpt_path, None)?;
    let tokenizer = build_smoke_tokenizer(model.config.vocab_size)?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    Ok((Arc::new(engine), ckpt_dir))
}

fn build_smoke_bailing_cpu_engine() -> TestResult<(Arc<Engine>, tempfile::TempDir)> {
    let ckpt_dir = tempfile::tempdir()?;
    let ckpt_path = SmokeCheckpointSpec::new(SmokeArchFamily::Bailing)
        .with_seed(DEFAULT_SMOKE_SEED)
        .create_in_dir(ckpt_dir.path())?;
    let dev = flm_engine::create_cpu_device();
    let model = flm_model::load_model_from_dir_with_arch(dev, &ckpt_path, None)?;
    let tokenizer = build_smoke_tokenizer(model.config.vocab_size)?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    Ok((Arc::new(engine), ckpt_dir))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_cross_tenant_checkpoint_isolation() -> TestResult {
    let (engine_a, _dir_a) = build_smoke_bailing_cpu_engine()?;
    let (engine_b, _dir_b) = build_smoke_bailing_cpu_engine()?;

    let spill_a = tempfile::tempdir()?;
    let spill_b = tempfile::tempdir()?;

    let mut opts_a = RuntimeOptions::default();
    opts_a.state_tiering.spill_dir = Some(spill_a.path().to_path_buf());
    opts_a.prefix_cache.ctx_checkpoints = 4;
    opts_a.prefix_cache.ctx_checkpoint_interval_tokens = 2;
    opts_a.prefix_cache.min_reused_tokens = TokenCount::new(2);

    let mut opts_b = RuntimeOptions::default();
    opts_b.state_tiering.spill_dir = Some(spill_b.path().to_path_buf());
    opts_b.prefix_cache.ctx_checkpoints = 0;
    opts_b.prefix_cache.min_reused_tokens = TokenCount::new(2);

    let backend_a = LocalBackend::from_engine(engine_a, opts_a)?;
    let backend_b = LocalBackend::from_engine(engine_b, opts_b)?;

    let shared_sid = SessionId::new("wave3c_isolated_runtime_sid");
    // Runtime B (hybrid KDA+MLA, ctx_checkpoints = 0) establishes Turn 1 `[10, 20, 30, 40, 77, 88]`
    let req_b1 = GenerateRequest {
        prompt_tokens: Some(vec![10, 20, 30, 40, 77, 88]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(shared_sid.clone()),
        ..GenerateRequest::default()
    };
    let mut handle_b1 = backend_b.submit(req_b1)?;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(_ev) = handle_b1.recv().await {}
    })
    .await
    .map_err(|elapsed_err| format!("Turn B1 timed out: {elapsed_err}"))?;

    // Runtime A runs `[10, 20, 30, 40]` and stores its pre-generation ctx checkpoint at step 4
    let req_a = GenerateRequest {
        prompt_tokens: Some(vec![10, 20, 30, 40]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(shared_sid.clone()),
        ..GenerateRequest::default()
    };
    let mut handle_a = backend_a.submit(req_a)?;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(_ev) = handle_a.recv().await {}
    })
    .await
    .map_err(|elapsed_err| format!("Turn A timed out: {elapsed_err}"))?;

    // Runtime B submits divergent Turn 2 `[10, 20, 30, 40, 99, 100]` (diverges from B's Turn 1 at idx 4):
    // Because B is hybrid KDA with ctx_checkpoints = 0, B cannot truncate and has NO checkpoint at step 4!
    // If `reused_by_beta >= 4`, B stole Runtime A's private KDA checkpoint!
    let req_b2 = GenerateRequest {
        prompt_tokens: Some(vec![10, 20, 30, 40, 99, 100]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(shared_sid),
        ..GenerateRequest::default()
    };
    let mut handle_b2 = backend_b.submit(req_b2)?;
    let mut reused_by_beta = 0u32;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(ev) = handle_b2.recv().await {
            if let TokenEvent::Prefilled { cached_tokens, .. } = ev {
                reused_by_beta = cached_tokens;
            }
        }
    })
    .await
    .map_err(|elapsed_err| format!("Turn B2 timed out: {elapsed_err}"))?;

    backend_a.shutdown();
    backend_b.shutdown();

    assert!(
        reused_by_beta < 4,
        "Gate R: Independent Runtime/Tenant B stole & restored {reused_by_beta} tokens from Runtime A's process-global SESSION_CTX_CHECKPOINTS!"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_round_robin_cancel_preserves_prior_turn_session_not_evicted_zombie()
-> TestResult {
    let (engine, _ckpt_dir) = build_smoke_cpu_engine()?;
    let spill_dir = tempfile::tempdir()?;
    let mut opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        ..RuntimeOptions::default()
    };
    opts.prefix_cache.min_reused_tokens = TokenCount::new(4);
    opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let backend = LocalBackend::from_engine(engine, opts)?;

    let sid = SessionId::new("rr_cancel_zombie_check");
    // Turn 1: establish Hot session (`hot == 1`, `evicted == 0`)
    let turn1 = GenerateRequest {
        prompt_tokens: Some(vec![11, 22, 33, 44, 55]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(sid.clone()),
        ..GenerateRequest::default()
    };
    let mut h1 = backend.submit(turn1)?;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(_ev) = h1.recv().await {}
    })
    .await
    .map_err(|elapsed_err| format!("Turn 1 timed out: {elapsed_err}"))?;
    let snap_after_t1 = backend.current_stats();
    let tiers_t1 = snap_after_t1.tier_counts.ok_or("missing tier_counts t1")?;
    assert_eq!(tiers_t1.hot, 1);
    assert_eq!(tiers_t1.evicted, 0);

    // Submit a concurrent filler session so RoundRobin interleaves slices of `quantum_tokens = 1`!
    let filler = GenerateRequest {
        prompt_tokens: Some(vec![1, 2, 3, 4]),
        max_tokens: Some(200),
        greedy: true,
        session_id: Some(SessionId::new("rr_filler_session")),
        ..GenerateRequest::default()
    };
    let mut h_filler = backend.submit(filler)?;

    // Turn 2 on `sid`: extends Turn 1 (`reused_tokens >= 5 > 0`), cancel right after first emitted token
    // and drain `h2` until `Done { reason: FinishReason::Cancelled, .. }` arrives deterministically!
    let turn2 = GenerateRequest {
        prompt_tokens: Some(vec![11, 22, 33, 44, 55, 66, 77, 88, 99]),
        max_tokens: Some(200),
        greedy: true,
        session_id: Some(sid.clone()),
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(turn2)?;
    let mut sent_cancel = false;
    let mut cancelled_done_count = 0usize;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(ev) = h2.recv().await {
            match ev {
                TokenEvent::Delta { .. } | TokenEvent::Token(_) if !sent_cancel => {
                    sent_cancel = true;
                    h2.cancel();
                }
                TokenEvent::Done {
                    reason: FinishReason::Cancelled,
                    ..
                } => {
                    cancelled_done_count = cancelled_done_count.saturating_add(1);
                }
                _ => {}
            }
        }
    })
    .await
    .map_err(|elapsed_err| format!("Gate R: Turn 2 recv/cancel deadlocked ({elapsed_err})"))?;
    assert!(
        sent_cancel,
        "Turn 2 must emit at least one token before cancellation"
    );
    assert_eq!(
        cancelled_done_count, 1,
        "Gate R: Cancelled Turn 2 must emit Done(Cancelled) exactly once"
    );

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(_ev) = h_filler.recv().await {}
    })
    .await
    .map_err(|elapsed_err| {
        format!("Gate R: Filler recv deadlocked after Turn 2 cancel ({elapsed_err})")
    })?;

    let snap_after_cancel = backend.current_stats();
    let tiers_after = snap_after_cancel
        .tier_counts
        .ok_or("missing tier_counts after cancel")?;
    assert_eq!(
        tiers_after.evicted, 0,
        "Gate R: Round-robin decode cancel on Turn 2 (reused_tokens > 0) hollowed out SessionEntry into Evicted zombie! tier_counts={tiers_after:?}"
    );
    assert!(
        tiers_after.hot + tiers_after.warm >= 2,
        "Gate R: Both rr_cancel_zombie_check and rr_filler_session must remain Hot/Warm after Turn 2 cancel, got {tiers_after:?}"
    );

    // Turn 3 diverges from cancelled Turn 2 (`101, 102` vs `66, 77, 88, 99`) and MUST reuse Turn 1's 5-token prefix!
    let turn3 = GenerateRequest {
        prompt_tokens: Some(vec![11, 22, 33, 44, 55, 101, 102]),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(sid),
        ..GenerateRequest::default()
    };
    let mut h3 = backend.submit(turn3)?;
    let mut turn3_cached_tokens = 0u32;
    let mut turn3_done_reason = None;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(ev) = h3.recv().await {
            match ev {
                TokenEvent::Prefilled { cached_tokens, .. } => {
                    turn3_cached_tokens = cached_tokens;
                }
                TokenEvent::Done { reason, .. } => {
                    turn3_done_reason = Some(reason);
                }
                TokenEvent::Failed(err) => {
                    panic!("Gate R: Turn 3 failed after Turn 2 rollback: {err}");
                }
                _ => {}
            }
        }
    })
    .await
    .map_err(|elapsed_err| format!("Gate R: Turn 3 timed out ({elapsed_err})"))?;

    backend.shutdown();

    assert!(
        matches!(
            turn3_done_reason,
            Some(FinishReason::Length | FinishReason::Stop)
        ),
        "Turn 3 must finish cleanly, got {turn3_done_reason:?}"
    );
    assert!(
        turn3_cached_tokens >= 5,
        "Gate R: Turn 3 diverging from cancelled Turn 2 must reuse Turn 1 prefix (>= 5 tokens), got cached_tokens={turn3_cached_tokens}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_benchmark_no_fabricated_class_a_and_honest_mmap_stream_mode() -> TestResult {
    let tiny_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flm-tiny");
    let dev = flm_engine::create_cpu_device();
    let mut engine = Engine::load_with_arch(dev, &tiny_dir, None)?;
    if let Some(ref store) = engine.model.expert_store {
        let bundle_bytes = engine.model.expert_bundle_bytes().max(4096);
        let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::new_host(4, bundle_bytes)?);
        let mmap_io = Arc::new(IoPool::new(Arc::clone(store), Arc::clone(&pool), 1));
        engine.slot_pool = Some(pool);
        engine.io_pool = Some(mmap_io);
        engine.is_fully_resident = false;
        engine.stream_options = StreamOptions {
            mode: StreamMode::Verify,
            slots: 4,
            ..StreamOptions::default()
        };
    }
    let engine_arc = Arc::new(engine);
    let cfg = ModelBenchmarkConfig {
        warmup_tokens: 1,
        prompt_tokens: 4,
        decode_tokens: 2,
        ..ModelBenchmarkConfig::default()
    };
    let cancel = AtomicBool::new(false);

    let engine_report = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        run_model_benchmark_with_engine(None, Some(&engine_arc), &cfg, &cancel, |ev| {
            !matches!(ev, flm_runtime::ModelBenchmarkEvent::Cancelled { .. })
        }),
    )
    .await
    .map_err(|elapsed_err| format!("Engine benchmark timed out: {elapsed_err}"))??;
    assert_ne!(
        engine_report.residency_receipt.residency_class, "Class A",
        "Gate R: benchmark_engine fabricated legacy 'Class A' residency class!"
    );
    assert_ne!(
        engine_report.residency_receipt.stream_mode, "DirectIoSlotPool",
        "Gate R: benchmark_engine fabricated 'DirectIoSlotPool' when IoPool uses mmap (direct_io() is None)!"
    );

    let spill_dir = tempfile::tempdir()?;
    let mut rt_opts = RuntimeOptions::default();
    rt_opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(LocalBackend::from_engine(
        Arc::new(Engine::new(
            Arc::clone(&engine_arc.model),
            Arc::new(BpeTokenizer::dummy()),
            GenerationConfig::default(),
        )?),
        rt_opts,
    )?);
    let backend_report = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        run_model_benchmark(Some(&backend), &cfg, &cancel, |ev| {
            !matches!(ev, flm_runtime::ModelBenchmarkEvent::Cancelled { .. })
        }),
    )
    .await
    .map_err(|elapsed_err| format!("Backend benchmark timed out: {elapsed_err}"))??;

    assert_ne!(
        backend_report.residency_receipt.residency_class, "Class A",
        "Gate R: benchmark.rs fabricated 'Class A' residency class!"
    );
    Ok(())
}

#[test]
fn test_gate_r_rolling_prefix_ring_rejects_turn_id_path_traversal() -> TestResult {
    let root = tempfile::tempdir()?;
    let tenant_dir = root.path().join("tenant_alpha");
    let victim_dir = root.path().join("tenant_victim");
    std::fs::create_dir_all(&tenant_dir)?;
    std::fs::create_dir_all(&victim_dir)?;

    let compat = flm_runtime::default_prefix_compatibility_key();
    for bad_id in [
        "",
        ".",
        "..",
        ".dotlead",
        "a..b",
        "/../../../tenant_victim/escape",
        "sub/dir",
        "sub\\dir",
    ] {
        assert!(
            matches!(
                flm_runtime::prefix_cache::RollingPrefixRing::try_new(
                    &tenant_dir,
                    bad_id,
                    compat.clone()
                ),
                Err(flm_runtime::RuntimeError::InvalidRequest(_))
            ),
            "Gate R: RollingPrefixRing::try_new accepted invalid turn_id {bad_id:?}"
        );
        let ring =
            flm_runtime::prefix_cache::RollingPrefixRing::new(&tenant_dir, bad_id, compat.clone());
        assert_eq!(
            ring.slot_path(0).parent(),
            Some(tenant_dir.as_path()),
            "Gate R: RollingPrefixRing::slot_path escaped tenant_dir on {bad_id:?}"
        );
        assert!(
            matches!(
                ring.write_anchor_checkpoint(0, 4),
                Err(flm_runtime::RuntimeError::InvalidRequest(_))
            ),
            "Gate R: write_anchor_checkpoint allowed invalid turn_id {bad_id:?}"
        );
        assert!(
            matches!(
                ring.open_latest_valid(),
                Err(flm_runtime::RuntimeError::InvalidRequest(_))
            ),
            "Gate R: open_latest_valid allowed invalid turn_id {bad_id:?}"
        );
    }
    assert_eq!(std::fs::read_dir(&victim_dir)?.count(), 0);
    Ok(())
}

#[test]
fn test_gate_r_round2_scoped_ctx_checkpoint_tenant_and_registry_isolation() -> TestResult {
    let (engine, _dir) = build_smoke_bailing_cpu_engine()?;
    let reg_a = flm_runtime::SessionRegistry::new(8, std::time::Duration::from_mins(1));
    let mut reg_b = flm_runtime::SessionRegistry::new(8, std::time::Duration::from_mins(1));
    let reg_id_a = reg_a.registry_id();
    let reg_id_b = reg_b.registry_id();
    assert_ne!(reg_id_a, reg_id_b);

    let tenant_a = flm_runtime::PrincipalScope::Tenant("tenant-alpha".to_owned());
    let tenant_b = flm_runtime::PrincipalScope::Tenant("tenant-bravo".to_owned());
    let shared_sid = SessionId::new("round2-isolated-ctx-ckpt-sid");

    let mut st = flm_engine::SessionState::for_model(&engine.model);
    st.step = 16;
    st.token_history = (1..=16).collect();
    let ckpt = flm_runtime::ContextCheckpoint::capture(&st, &[0.25, 0.75]);

    flm_runtime::store_scoped_session_ctx_checkpoints(
        reg_id_a,
        &tenant_a,
        &shared_sid,
        vec![ckpt.clone()],
    );

    // 1. Unscoped get/take MUST NOT read or wipe Tenant A's scoped checkpoint.
    assert!(
        flm_runtime::get_session_ctx_checkpoints(&shared_sid).is_empty(),
        "Gate R: unscoped get_session_ctx_checkpoints leaked Tenant A's scoped checkpoint!"
    );
    assert!(
        flm_runtime::take_session_ctx_checkpoints(&shared_sid).is_empty(),
        "Gate R: unscoped take_session_ctx_checkpoints stole Tenant A's scoped checkpoint!"
    );

    // 2. Tenant B on same registry & Tenant A on different registry MUST NOT read/steal it.
    assert_eq!(
        flm_runtime::get_scoped_session_ctx_checkpoints(reg_id_a, &tenant_b, &shared_sid).len(),
        0
    );
    assert_eq!(
        flm_runtime::take_scoped_session_ctx_checkpoints(reg_id_a, &tenant_b, &shared_sid).len(),
        0
    );
    assert_eq!(
        flm_runtime::take_scoped_session_ctx_checkpoints(reg_id_b, &tenant_a, &shared_sid).len(),
        0
    );

    // 3. Tenant B flooding 48 sessions (> MAX_CTX_CHECKPOINT_SESSIONS = 32) MUST NOT evict Tenant A!
    for i in 0..48usize {
        let flood_sid = SessionId::new(format!("tenant-b-flood-{i}"));
        flm_runtime::store_scoped_session_ctx_checkpoints(
            reg_id_a,
            &tenant_b,
            &flood_sid,
            vec![ckpt.clone()],
        );
    }

    // 4. Registry B trimming/evicting the identical SessionId MUST NOT wipe Registry A / Tenant A!
    let fp = flm_runtime::prefix_cache::ConfigFingerprint::from_config(
        &engine.model.config,
        None,
        None,
        engine.model.config.max_position_embeddings,
    );
    reg_b.insert_or_update_scoped(&shared_sid, tenant_b, fp, st, vec![0.1, 0.9], Vec::new());
    let demoted = reg_b.demote_unleased_sessions_for_trim(MemoryTrimLevel::RunningCritical);
    assert_eq!(demoted, 1);
    assert!(reg_b.evict(&shared_sid));

    let preserved =
        flm_runtime::take_scoped_session_ctx_checkpoints(reg_id_a, &tenant_a, &shared_sid);
    assert_eq!(
        preserved.len(),
        1,
        "Gate R: Tenant A's scoped checkpoint was evicted or wiped by Tenant B / Registry B!"
    );
    assert_eq!(preserved[0].position, 16);

    flm_runtime::clear_registry_ctx_checkpoints(reg_id_a);
    flm_runtime::clear_registry_ctx_checkpoints(reg_id_b);
    Ok(())
}

#[test]
fn test_gate_r_round2_hot_fork_snapshot_propagates_gpu_sync_error() -> TestResult {
    let (engine, _dir) = build_smoke_cpu_engine()?;
    let spill_dir = tempfile::tempdir()?;
    let spill_store = flm_runtime::ColdSpillStore::new(Some(spill_dir.path().to_path_buf()));

    let mut st = flm_engine::SessionState::for_model(&engine.model);
    st.step = 8;
    st.token_history = (1..=8).collect();
    let dev = flm_engine::create_cpu_device();
    let mut found_gqa = false;
    for layer in &mut st.model_state.layers {
        if let flm_model::model::LayerState::Gqa(cache) = layer {
            cache.allocate_device(&*dev, 16)?;
            cache.len = cache.max_seq_len.saturating_add(1);
            found_gqa = true;
            break;
        }
    }
    assert!(found_gqa, "Smoke Llama engine must expose a GQA layer");
    st.mark_device_state_dirty();

    let tiered = flm_runtime::TieredSessionState::new_hot(st, vec![0.25, 0.75]);
    match tiered.fork_snapshot(&spill_store) {
        Err(flm_runtime::RuntimeError::Engine(msg) | flm_runtime::RuntimeError::Internal(msg)) => {
            assert!(
                msg.contains("exceeds max_seq_len"),
                "Unexpected error message: {msg}"
            );
        }
        other => {
            return Err(format!(
                "Gate R: TieredSessionState::fork_snapshot swallowed GPU sync error into {other:?}!"
            )
            .into());
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_back_to_back_same_session_id_round_robin_no_eviction_race() -> TestResult {
    let (engine, _ckpt_dir) = build_smoke_cpu_engine()?;
    let spill_dir = tempfile::tempdir()?;
    let mut opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        max_active_prefill_slots: 2,
        ..RuntimeOptions::default()
    };
    opts.prefix_cache.min_reused_tokens = TokenCount::new(4);
    opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let backend = LocalBackend::from_engine(engine, opts)?;

    let shared_sid = SessionId::new("wave3c_same_sid_back_to_back");
    let filler_sid = SessionId::new("wave3c_same_sid_filler");

    // Submit two active turns with the EXACT SAME `session_id` back-to-back plus an interleaved filler
    // BEFORE draining any stream!
    let h1 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![21, 22, 23, 24, 25]),
        max_tokens: Some(6),
        greedy: true,
        session_id: Some(shared_sid.clone()),
        ..GenerateRequest::default()
    })?;
    let h_filler = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![31, 32, 33, 34]),
        max_tokens: Some(8),
        greedy: true,
        session_id: Some(filler_sid),
        ..GenerateRequest::default()
    })?;
    let h2 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![21, 22, 23, 24, 25, 26, 27]),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(shared_sid),
        ..GenerateRequest::default()
    })?;

    let drain_turn = |mut handle: flm_runtime::GenerationHandle, label: &'static str| async move {
        let mut deltas = 0usize;
        let mut cached = 0u32;
        let mut done_reason = None;
        while let Some(ev) = handle.recv().await {
            match ev {
                TokenEvent::Prefilled { cached_tokens, .. } => cached = cached_tokens,
                TokenEvent::Delta { .. } | TokenEvent::Token(_) => deltas += 1,
                TokenEvent::Done { reason, .. } => done_reason = Some(reason),
                TokenEvent::Failed(err) => {
                    return Err(format!(
                        "Gate R: {label} failed during same-session race: {err}"
                    ));
                }
                _ => {}
            }
        }
        Ok((deltas, cached, done_reason))
    };

    let (r1, filler_res, r2) = tokio::time::timeout(std::time::Duration::from_secs(15), async {
        tokio::join!(
            drain_turn(h1, "turn1"),
            drain_turn(h_filler, "filler"),
            drain_turn(h2, "turn2")
        )
    })
    .await
    .map_err(|elapsed_err| format!("Same-session back-to-back test timed out: {elapsed_err}"))?;

    let (d1, _c1, done1) = r1?;
    let (filler_deltas, _filler_cached, filler_reason) = filler_res?;
    let (d2, c2, done2) = r2?;

    let stats = backend.current_stats();
    backend.shutdown();

    assert_eq!(d1, 6);
    assert_eq!(filler_deltas, 8);
    assert_eq!(d2, 4);
    assert!(matches!(
        done1,
        Some(FinishReason::Length | FinishReason::Stop)
    ));
    assert!(matches!(
        filler_reason,
        Some(FinishReason::Length | FinishReason::Stop)
    ));
    assert!(matches!(
        done2,
        Some(FinishReason::Length | FinishReason::Stop)
    ));
    assert!(
        c2 >= 5,
        "Gate R: Second back-to-back turn on same session_id must serialize after Turn 1 and reuse >= 5 prefix tokens, got {c2}"
    );
    if let Some(tiers) = stats.tier_counts {
        assert_eq!(tiers.evicted, 0);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_control_commands_responsive_when_round_robin_queue_at_max_capacity()
-> TestResult {
    let (engine, _ckpt_dir) = build_smoke_cpu_engine()?;
    let spill_dir = tempfile::tempdir()?;
    let mut opts = RuntimeOptions {
        scheduling: Scheduling::ResidencyAffinity {
            quantum_tokens: 1,
            min_jaccard: 0.0,
            max_concurrent: 2,
        },
        max_active_prefill_slots: 2,
        ..RuntimeOptions::default()
    };
    opts.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    let backend = Arc::new(LocalBackend::from_engine(engine, opts)?);

    // 1. Establish an unleased cached Hot session with a pregen anchor
    let idle_sid = SessionId::new("wave3c_idle_cached_session");
    let mut h_idle = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![41, 42, 43, 44, 45]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(idle_sid.clone()),
        ..GenerateRequest::default()
    })?;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(_ev) = h_idle.recv().await {}
    })
    .await
    .map_err(|elapsed_err| format!("Idle seed turn timed out: {elapsed_err}"))?;

    // 2. Saturate `round_robin_queue` at `max_concurrent == 2` (`!can_admit_more`) with two long streams
    //    plus a 3rd waiting request in `prefill_queue`.
    let mut h_a = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![51, 52, 53, 54]),
        max_tokens: Some(256),
        greedy: true,
        session_id: Some(SessionId::new("wave3c_full_rr_a")),
        ..GenerateRequest::default()
    })?;
    let mut h_b = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![61, 62, 63, 64]),
        max_tokens: Some(256),
        greedy: true,
        session_id: Some(SessionId::new("wave3c_full_rr_b")),
        ..GenerateRequest::default()
    })?;

    // Wait until both A and B have emitted their first token so both reside in `round_robin_queue`
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(ev) = h_a.recv().await {
            if matches!(ev, TokenEvent::Delta { .. } | TokenEvent::Token(_)) {
                break;
            }
        }
        while let Some(ev) = h_b.recv().await {
            if matches!(ev, TokenEvent::Delta { .. } | TokenEvent::Token(_)) {
                break;
            }
        }
    })
    .await
    .map_err(|elapsed_err| format!("Active RR streams failed to start: {elapsed_err}"))?;

    let h_c = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![71, 72, 73, 74]),
        max_tokens: Some(16),
        greedy: true,
        session_id: Some(SessionId::new("wave3c_waiting_prefill_c")),
        ..GenerateRequest::default()
    })?;

    // 3. While `!can_admit_more`, `SnapshotAnchor` and `TrimMemory` MUST execute promptly without starving!
    let snap_anchor = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        backend.runtime().snapshot_anchor_async(&idle_sid),
    )
    .await
    .map_err(|elapsed_err| {
        format!("Gate R: SnapshotAnchor starved while round_robin_queue was full: {elapsed_err}")
    })?;
    assert!(
        snap_anchor.is_some(),
        "Gate R: SnapshotAnchor must return anchor for idle_sid while round_robin_queue is full"
    );

    let backend_trim = Arc::clone(&backend);
    let trim_report = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        tokio::task::spawn_blocking(move || {
            backend_trim.on_trim_memory(MemoryTrimLevel::RunningCritical)
        }),
    )
    .await
    .map_err(|elapsed_err| {
        format!("Gate R: TrimMemory starved while round_robin_queue was full: {elapsed_err}")
    })??;
    assert!(
        trim_report.prefix_entries_evicted >= 1,
        "Gate R: TrimMemory while round_robin_queue is full must demote the unleased session immediately, got {trim_report:?}"
    );

    // 4. `Shutdown` must also terminate the worker promptly while `round_robin_queue` is full!
    h_c.cancel();
    h_a.cancel();
    h_b.cancel();
    let backend_shutdown = Arc::clone(&backend);
    tokio::time::timeout(
        std::time::Duration::from_secs(3),
        tokio::task::spawn_blocking(move || backend_shutdown.shutdown()),
    )
    .await
    .map_err(|elapsed_err| {
        format!("Gate R: Shutdown starved while round_robin_queue was full: {elapsed_err}")
    })??;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gate_r_mid_turn_cancel_lease_accounting_and_cold_spill_integrity() -> TestResult {
    let (engine, _ckpt_dir) = build_smoke_cpu_engine()?;
    let spill_dir = tempfile::tempdir()?;
    let tiering = StateTieringConfig {
        max_hot_sessions: 2,
        max_warm_sessions: 2,
        max_cold_sessions: 8,
        spill_dir: Some(spill_dir.path().to_path_buf()),
    };
    let mut opts = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 1 },
        max_active_prefill_slots: 2,
        state_tiering: tiering,
        ..RuntimeOptions::default()
    };
    opts.prefix_cache.min_reused_tokens = TokenCount::new(4);
    let backend = Arc::new(LocalBackend::from_engine(engine, opts)?);

    // 1. Establish Session A on Turn 1 (`Hot`, unleased once Turn 1 completes)
    let sid_a = SessionId::new("wave3c_lease_cancel_sess_a");
    let mut h_a1 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![81, 82, 83, 84, 85]),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(sid_a.clone()),
        ..GenerateRequest::default()
    })?;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(_ev) = h_a1.recv().await {}
    })
    .await?;

    // 2. Start peer Session B (`max_tokens = 250`) and wait for its first token so B is leased in `round_robin_queue`
    let mut h_b = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![91, 92, 93, 94]),
        max_tokens: Some(250),
        greedy: true,
        session_id: Some(SessionId::new("wave3c_lease_peer_b")),
        ..GenerateRequest::default()
    })?;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(ev) = h_b.recv().await {
            if matches!(ev, TokenEvent::Delta { .. } | TokenEvent::Token(_)) {
                break;
            }
        }
    })
    .await?;

    // 3. Submit Turn 2 on `sid_a` (`max_tokens = 250`), cancel immediately on its first emitted token,
    //    and drain until `Done(Cancelled)` arrives.
    let mut h_a2 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![81, 82, 83, 84, 85, 86, 87]),
        max_tokens: Some(250),
        greedy: true,
        session_id: Some(sid_a.clone()),
        ..GenerateRequest::default()
    })?;
    let mut sent_a2_cancel = false;
    let mut saw_a2_cancelled = false;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(ev) = h_a2.recv().await {
            match ev {
                TokenEvent::Delta { .. } | TokenEvent::Token(_) if !sent_a2_cancel => {
                    sent_a2_cancel = true;
                    h_a2.cancel();
                }
                TokenEvent::Done {
                    reason: FinishReason::Cancelled,
                    ..
                } => {
                    saw_a2_cancelled = true;
                }
                _ => {}
            }
        }
    })
    .await?;
    assert!(
        sent_a2_cancel,
        "Turn A2 must emit at least one token before cancel"
    );
    assert!(saw_a2_cancelled, "Turn A2 must emit Done(Cancelled)");

    // 4. Drain peer B to completion, then verify `on_trim_memory(RunningCritical)` demotes BOTH
    //    now-unleased sessions (`sid_a` rolled back to Turn 1 + `peer_b` completed) — proving exact 1:1
    //    lease release on both cancelled and completed round-robin streams (`active_leases == 0`).
    let mut b_deltas = 1usize;
    let mut b_done = None;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(ev) = h_b.recv().await {
            match ev {
                TokenEvent::Delta { .. } | TokenEvent::Token(_) => b_deltas += 1,
                TokenEvent::Done { reason, .. } => b_done = Some(reason),
                TokenEvent::Failed(err) => {
                    panic!("Peer B failed unexpectedly after sibling cancel: {err}");
                }
                _ => {}
            }
        }
    })
    .await?;
    assert_eq!(b_deltas, 250);
    assert!(matches!(
        b_done,
        Some(FinishReason::Length | FinishReason::Stop)
    ));

    let backend_trim = Arc::clone(&backend);
    let trim = tokio::task::spawn_blocking(move || {
        backend_trim.on_trim_memory(MemoryTrimLevel::RunningCritical)
    })
    .await?;
    assert!(
        trim.prefix_entries_evicted >= 2,
        "Gate R: Both rolled-back sid_a and completed peer_b must hold 0 leaked leases after turn end, got {trim:?}"
    );
    let tiers_after_trim = backend
        .current_stats()
        .tier_counts
        .ok_or("missing tier_counts after trim")?;
    assert_eq!(tiers_after_trim.hot, 0);
    assert_eq!(tiers_after_trim.warm, 0);
    assert_eq!(
        tiers_after_trim.cold, 2,
        "Gate R: Both unleased sessions must demote cleanly to Cold (0 leaked leases), got {tiers_after_trim:?}"
    );

    // 5. Verify YieldSlot responsiveness and Turn 3 recovery on `sid_a` from Cold tier (`cached_tokens >= 5`)
    backend.yield_slot(YieldRequest {
        session_id: sid_a.clone(),
        expected_idle: Some(std::time::Duration::from_millis(5)),
    })?;
    let mut h_a3 = backend.submit(GenerateRequest {
        prompt_tokens: Some(vec![81, 82, 83, 84, 85, 95, 96]),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(sid_a),
        ..GenerateRequest::default()
    })?;
    let mut a3_cached = 0u32;
    let mut a3_done = None;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(ev) = h_a3.recv().await {
            match ev {
                TokenEvent::Prefilled { cached_tokens, .. } => a3_cached = cached_tokens,
                TokenEvent::Done { reason, .. } => a3_done = Some(reason),
                TokenEvent::Failed(err) => panic!("Turn A3 failed after Cold promotion: {err}"),
                _ => {}
            }
        }
    })
    .await?;
    assert!(matches!(
        a3_done,
        Some(FinishReason::Length | FinishReason::Stop)
    ));
    assert!(
        a3_cached >= 5,
        "Gate R: Rolled-back and Cold-demoted Session A must promote cleanly on Turn 3 with >= 5 cached tokens, got {a3_cached}"
    );
    assert_eq!(backend.runtime().in_flight_count(), 0);

    backend.shutdown();
    Ok(())
}
