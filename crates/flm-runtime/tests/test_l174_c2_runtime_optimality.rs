// verification-level: V5
//! Acceptance and optimality tests for `Track L174.C.2` (`crates/flm-runtime`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use flm_agent::TokenCount;
use flm_common::TokenId;
use flm_engine::{Engine, SessionState, create_cpu_device, prefill::prefill};
use flm_model::ModelConfig;
use flm_runtime::{
    ConfigFingerprint, GenerateRequest, GenerationHandle, InterleavedPhase, LocalBackend,
    MultiSessionDecodeSlot, PrincipalScope, RuntimeOptions, Scheduling, SessionExecutionMode,
    SessionId, SessionRegistry, TokenEvent, YieldRequest,
    prefix_cache::{
        AdapterId, AdapterIdentity, AdapterSetDigest, EMPTY_ADAPTER_SET_DIGEST, LayerMask,
        PageDigest, PrefixHash, PrefixMatchDecision, RADIX_BLOCK_TOKENS, ScaleMilli,
        ShardedRadixConfig, ShardedRadixKvCache,
    },
    session::AnchorSnapshot,
    worker::{
        MAX_INTERLEAVED_TIMELINE_EVENTS, coalescing_window_for_engine,
        slice::{prefill_tokens_executed_count, reset_cancellation_telemetry},
        take_interleaved_timeline,
    },
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};

static GLOBAL_TELEMETRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TINY_VOCAB: usize = 256;
const CHUNK_TOKENS_16: usize = 16;
const QUANTUM_TOKENS_2: usize = 2;
const BG_DECODE_TOKENS: usize = 6;
const FG_DECODE_TOKENS: usize = 3;
const TIMELINE_OVERFLOW_EXTRA: usize = 96;
const QUEUE_HEADROOM: usize = 32;
const SLOT_STRIDE: u32 = 4096;
const TENANT_ALPHA: &str = "tenant-alpha";
const TENANT_BETA: &str = "tenant-beta";
const ADAPTER_ALPHA_NAME: &str = "lora-alpha";
const ADAPTER_BETA_NAME: &str = "lora-beta";
const SESSION_BG_ANON: &str = "l174-bg-decode-anon";
const SESSION_BG_WARM: &str = "l174-bg-decode-warm";
const SESSION_WARM: &str = "l174-warm-standard";
const SESSION_TIMELINE: &str = "l174-timeline-cap";
const SESSION_PARENT: &str = "l174-fork-parent";
const SESSION_CHILD: &str = "l174-fork-child";
const SESSION_INCREMENTAL: &str = "l174-incremental-sess";
const SLOT_ALPHA_ID: &str = "slot-a";
const SLOT_BETA_ID: &str = "slot-b";

fn build_cpu_engine(prefill_chunk_tokens: usize) -> (Arc<Engine>, ModelConfig) {
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TINY_VOCAB,
    };
    let cfg = ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config");
    let device = create_cpu_device();
    let mut engine =
        Engine::with_dummy(device, &cfg, Arc::new(BpeTokenizer::dummy())).expect("dummy engine");
    engine.prefill_chunk_size =
        flm_engine::PrefillChunkSize::new(prefill_chunk_tokens).expect("valid chunk size");
    (Arc::new(engine), cfg)
}

fn create_round_robin_backend() -> (LocalBackend, tempfile::TempDir) {
    let spill_tmp = tempfile::tempdir().expect("create isolated spill tempdir");
    let (engine, _) = build_cpu_engine(CHUNK_TOKENS_16);
    let mut options = RuntimeOptions {
        max_queue_depth: MAX_INTERLEAVED_TIMELINE_EVENTS + TIMELINE_OVERFLOW_EXTRA + QUEUE_HEADROOM,
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: QUANTUM_TOKENS_2,
        },
        ..RuntimeOptions::default()
    };
    options.state_tiering.spill_dir = Some(spill_tmp.path().to_path_buf());
    options.prefix_cache.min_reused_tokens = TokenCount::new(1);
    let backend = LocalBackend::from_engine(engine, options).expect("create LocalBackend");
    (backend, spill_tmp)
}

async fn drain_turn(mut handle: GenerationHandle) -> (usize, usize, usize) {
    let (mut deltas, mut prompt_tokens, mut reused_tokens) = (0, 0, 0);
    while let Some(event) = handle.recv().await {
        match event {
            TokenEvent::Delta { .. } => deltas += 1,
            TokenEvent::Done { usage, .. } => {
                prompt_tokens = usage.prompt_tokens as usize;
                reused_tokens = usage.cached_tokens.map_or(0, |c| c as usize);
            }
            TokenEvent::Failed(err) => panic!("generation failed unexpectedly: {err}"),
            _ => {}
        }
    }
    (deltas, prompt_tokens, reused_tokens)
}

fn submit_req(
    backend: &LocalBackend,
    prompt: String,
    max_tokens: usize,
    session_id: Option<SessionId>,
    mode: SessionExecutionMode,
) -> GenerationHandle {
    backend
        .submit(GenerateRequest {
            prompt: Some(prompt),
            max_tokens: Some(max_tokens),
            session_id,
            mode,
            ..GenerateRequest::default()
        })
        .expect("submit GenerateRequest")
}

#[tokio::test]
async fn test_anonymous_interleaved_prefill_never_persists_or_double_prefills() {
    let telemetry_guard = GLOBAL_TELEMETRY_LOCK.lock().await;
    let (backend, spill_tmp) = create_round_robin_backend();
    drop(take_interleaved_timeline());
    reset_cancellation_telemetry();

    let bg_prompt = "background reasoning agent stream ".repeat(2);
    let anon_prompt =
        "anonymous multi chunk ephemeral request with zero registry persistence ".repeat(4);
    let dummy_tok = BpeTokenizer::dummy();
    let expected_bg = dummy_tok.encode(&bg_prompt, true).expect("bg encode").len();
    let expected_anon = dummy_tok
        .encode(&anon_prompt, true)
        .expect("anon encode")
        .len();
    assert!(expected_anon > CHUNK_TOKENS_16 * 2);

    let bg_handle = submit_req(
        &backend,
        bg_prompt,
        BG_DECODE_TOKENS,
        Some(SessionId::new(SESSION_BG_ANON)),
        SessionExecutionMode::Standard,
    );
    let anon_handle = submit_req(
        &backend,
        anon_prompt,
        FG_DECODE_TOKENS,
        None,
        SessionExecutionMode::Anonymous,
    );

    let (anon_deltas, anon_prompt_len, anon_reused) = drain_turn(anon_handle).await;
    let (bg_deltas, bg_prompt_len, bg_reused) = drain_turn(bg_handle).await;
    assert_eq!(
        (anon_deltas, bg_deltas),
        (FG_DECODE_TOKENS, BG_DECODE_TOKENS)
    );
    assert_eq!(
        (anon_reused, bg_reused, anon_prompt_len, bg_prompt_len),
        (0, 0, expected_anon, expected_bg)
    );
    assert_eq!(
        usize::try_from(prefill_tokens_executed_count()).expect("fits usize"),
        expected_bg + expected_anon
    );
    assert_eq!(backend.stats().active_sessions, 1);
    backend.shutdown();
    drop(spill_tmp);
    drop(telemetry_guard);
}

#[tokio::test]
async fn test_standard_interleaved_prefill_reuses_warm_prefix_and_bounds_timeline() {
    let telemetry_guard = GLOBAL_TELEMETRY_LOCK.lock().await;
    let (backend, spill_tmp) = create_round_robin_backend();
    drop(take_interleaved_timeline());

    let warm_sid = SessionId::new(SESSION_WARM);
    let base_prefix = "shared system prefix tokens for warm session reuse ".repeat(3);
    let (_, seed_prompt_len, _) = drain_turn(submit_req(
        &backend,
        base_prefix.clone(),
        1,
        Some(warm_sid.clone()),
        SessionExecutionMode::Standard,
    ))
    .await;
    assert!(seed_prompt_len >= CHUNK_TOKENS_16);

    reset_cancellation_telemetry();
    let extended_prompt = format!(
        "{base_prefix}{}",
        "appended uncached suffix chunk for interleaved turn ".repeat(4)
    );
    let bg_handle = submit_req(
        &backend,
        "concurrent decode worker ".repeat(2),
        BG_DECODE_TOKENS,
        Some(SessionId::new(SESSION_BG_WARM)),
        SessionExecutionMode::Standard,
    );
    let ext_handle = submit_req(
        &backend,
        extended_prompt,
        2,
        Some(warm_sid),
        SessionExecutionMode::Standard,
    );

    let (ext_deltas, ext_prompt_len, ext_reused) = drain_turn(ext_handle).await;
    let (_, bg_prompt_len, _) = drain_turn(bg_handle).await;
    assert_eq!(ext_deltas, 2);
    assert!(ext_reused >= seed_prompt_len);
    assert_eq!(
        usize::try_from(prefill_tokens_executed_count()).expect("fits usize"),
        bg_prompt_len + (ext_prompt_len - ext_reused)
    );

    let total_emitted = MAX_INTERLEAVED_TIMELINE_EVENTS + TIMELINE_OVERFLOW_EXTRA;
    for idx in 0..total_emitted {
        backend
            .yield_slot(YieldRequest {
                session_id: SessionId::new(format!("{SESSION_TIMELINE}-{idx}")),
                expected_idle: Some(Duration::from_millis(5)),
            })
            .expect("yield_slot");
    }
    let (sync_deltas, _, _) = drain_turn(submit_req(
        &backend,
        "barrier".to_owned(),
        1,
        None,
        SessionExecutionMode::Anonymous,
    ))
    .await;
    assert_eq!(sync_deltas, 1);
    backend.shutdown();
    drop(spill_tmp);

    let timeline = take_interleaved_timeline();
    assert_eq!(timeline.len(), MAX_INTERLEAVED_TIMELINE_EVENTS);
    let expected_last = SessionId::new(format!("{SESSION_TIMELINE}-{}", total_emitted - 1));
    assert_eq!(
        timeline.last(),
        Some(&(expected_last, InterleavedPhase::YieldSlotGapFill))
    );
    drop(telemetry_guard);
}

#[test]
fn test_prefix_hash_extend_tokens_and_scale_milli_exact_zero_alloc() {
    let prefix_a = [11_u32, 22, 33, 44, 55];
    let suffix_b = [66_u32, 77, 88, 99];
    let suffix_c = [101_u32, 202, 303];
    let combined_ab: Vec<u32> = [prefix_a.as_slice(), suffix_b.as_slice()].concat();
    let combined_abc: Vec<u32> = [combined_ab.as_slice(), suffix_c.as_slice()].concat();

    assert_eq!(
        PrefixHash::from_tokens(&[]).extend_tokens(&prefix_a),
        PrefixHash::from_tokens(&prefix_a)
    );
    assert_eq!(
        PrefixHash::from_tokens(&prefix_a).extend_tokens(&[]),
        PrefixHash::from_tokens(&prefix_a)
    );
    assert_eq!(
        PrefixHash::from_tokens(&prefix_a).extend_tokens(&suffix_b),
        PrefixHash::from_tokens(&combined_ab)
    );
    assert_eq!(
        PrefixHash::from_tokens(&prefix_a)
            .extend_tokens(&suffix_b)
            .extend_tokens(&suffix_c),
        PrefixHash::from_tokens(&combined_abc)
    );

    let active_adapter = AdapterIdentity::from_adapter_bytes(ADAPTER_ALPHA_NAME.as_bytes());
    assert_eq!(
        PrefixHash::from_tokens_with_adapter(active_adapter, &prefix_a).extend_tokens(&suffix_b),
        PrefixHash::from_tokens_with_adapter(active_adapter, &combined_ab)
    );

    assert_eq!(ScaleMilli::from_scale(0.0).get(), 0);
    assert_eq!(ScaleMilli::from_scale(-0.0).get(), 0);
    assert_eq!(ScaleMilli::from_scale(-1.0).get(), 0);
    assert_eq!(ScaleMilli::from_scale(f32::NAN).get(), 0);
    assert_eq!(ScaleMilli::from_scale(f32::INFINITY).get(), 0);
    assert_eq!(ScaleMilli::from_scale(f32::NEG_INFINITY).get(), 0);
    assert_eq!(ScaleMilli::from_scale(0.0004).get(), 0);
    assert_eq!(ScaleMilli::from_scale(0.0005).get(), 1);
    assert_eq!(ScaleMilli::from_scale(1.0).get(), 1_000);
    assert_eq!(ScaleMilli::from_scale(1.2345).get(), 1_235);
    assert_eq!(ScaleMilli::from_scale(f32::MAX).get(), u32::MAX);
}

fn make_slot<'a>(
    sid: &str,
    tok: u32,
    base_offset: u32,
    state: &'a mut SessionState,
    out_logits: &'a mut [f32],
) -> MultiSessionDecodeSlot<'a> {
    MultiSessionDecodeSlot {
        session_id: SessionId::new(sid),
        token: TokenId::new(tok),
        pos: 4,
        ring_capacity: 0,
        base_offset,
        state,
        out_logits,
    }
}

#[test]
fn test_step_decode_batch_in_place_reuses_scratch_and_matches_logits() {
    let (engine, _) = build_cpu_engine(CHUNK_TOKENS_16);
    let window = coalescing_window_for_engine(&engine);
    let seed_session = |prompt: &[u32]| {
        let mut st = engine.create_session().expect("create_session");
        let mut lg = vec![0.0_f32; TINY_VOCAB];
        prefill(&engine.model, prompt, &mut st, None, &mut lg).expect("prefill");
        (st, lg)
    };
    let (mut alpha_inplace, mut alpha_logits_inplace) = seed_session(&[3_u32, 7, 11, 15]);
    let (mut alpha_full, mut alpha_logits_full) =
        (alpha_inplace.clone(), alpha_logits_inplace.clone());
    let (mut beta_inplace, mut beta_logits_inplace) = seed_session(&[4_u32, 8, 12, 16]);
    let (mut beta_full, mut beta_logits_full) = (beta_inplace.clone(), beta_logits_inplace.clone());

    let in_place_report = {
        let mut slots = [
            make_slot(
                SLOT_ALPHA_ID,
                19,
                0,
                &mut alpha_inplace,
                &mut alpha_logits_inplace,
            ),
            make_slot(
                SLOT_BETA_ID,
                23,
                SLOT_STRIDE,
                &mut beta_inplace,
                &mut beta_logits_inplace,
            ),
        ];
        let mut branch_scratch = Vec::with_capacity(2);
        let scratch_ptr_before = branch_scratch.as_ptr();
        let report = window
            .step_decode_batch_in_place(&engine, &mut slots, &mut branch_scratch)
            .expect("step_decode_batch_in_place");
        assert!(branch_scratch.is_empty());
        assert_eq!(branch_scratch.as_ptr(), scratch_ptr_before);
        report
    };

    let full_report = {
        let mut slots = [
            make_slot(
                SLOT_ALPHA_ID,
                19,
                0,
                &mut alpha_full,
                &mut alpha_logits_full,
            ),
            make_slot(
                SLOT_BETA_ID,
                23,
                SLOT_STRIDE,
                &mut beta_full,
                &mut beta_logits_full,
            ),
        ];
        window
            .step_decode_batch(&engine, &mut slots)
            .expect("step_decode_batch")
    };
    assert_eq!(in_place_report.batch_size_b, full_report.batch_size_b);
    assert_eq!(alpha_logits_inplace, full_report.logits_per_session[0]);
    assert_eq!(beta_logits_inplace, full_report.logits_per_session[1]);
}

#[test]
fn test_sharded_radix_tenant_adapter_isolation_and_chained_refcounts() {
    let cache = ShardedRadixKvCache::new(ShardedRadixConfig {
        num_shards: 1,
        max_blocks_per_shard: 256,
    });
    let tenant_a = PrincipalScope::Tenant(TENANT_ALPHA.to_owned());
    let tenant_b = PrincipalScope::Tenant(TENANT_BETA.to_owned());
    let mk_adapter = |name: &str| {
        AdapterSetDigest::from_active_set(&[(
            AdapterId::new(name.to_owned()),
            ScaleMilli::from_scale(1.0),
            LayerMask::new(0xFFFF),
        )])
    };
    let (adapter_a, adapter_b) = (
        mk_adapter(ADAPTER_ALPHA_NAME),
        mk_adapter(ADAPTER_BETA_NAME),
    );

    let (block0_a, block0_b, block0_unseen, block1_shared) = (
        [10_u32; RADIX_BLOCK_TOKENS],
        [20_u32; RADIX_BLOCK_TOKENS],
        [30_u32; RADIX_BLOCK_TOKENS],
        [99_u32; RADIX_BLOCK_TOKENS],
    );
    let seq_a: Vec<u32> = [block0_a.as_slice(), block1_shared.as_slice()].concat();
    let seq_b: Vec<u32> = [block0_b.as_slice(), block1_shared.as_slice()].concat();
    let seq_unseen: Vec<u32> = [block0_unseen.as_slice(), block1_shared.as_slice()].concat();

    let (inserted, _) = cache
        .insert_chained_blocks_from(&tenant_a, adapter_a, &seq_a, 0, 0)
        .expect("insert seq_a");
    assert_eq!(inserted, 2);
    assert_eq!(
        cache
            .lookup_match_scoped(&tenant_b, adapter_a, &seq_a)
            .expect("tenant_b"),
        PrefixMatchDecision::Miss
    );
    assert_eq!(
        cache
            .lookup_match_scoped(&tenant_a, adapter_b, &seq_a)
            .expect("adapter_b"),
        PrefixMatchDecision::Miss
    );

    let child_query: Vec<u32> = [seq_a.as_slice(), &[77_u32, 88]].concat();
    assert_eq!(
        cache
            .lookup_match_scoped(&tenant_a, adapter_a, &child_query)
            .expect("child"),
        PrefixMatchDecision::Extension {
            reused: TokenCount::new(32)
        }
    );
    assert_eq!(
        cache.retain_prefix_blocks_scoped(&tenant_a, adapter_a, &seq_a),
        2
    );
    assert_eq!(
        cache.block_ref_count_scoped(&tenant_a, adapter_a, &seq_a, 1),
        Some(2)
    );

    let d0_a = PageDigest::from_chained_block(0, &tenant_a, adapter_a, 0, &block0_a);
    let d0_b = PageDigest::from_chained_block(0, &tenant_a, adapter_a, 0, &block0_b);
    assert_ne!(
        PageDigest::from_chained_block(d0_a.0, &tenant_a, adapter_a, 1, &block1_shared),
        PageDigest::from_chained_block(d0_b.0, &tenant_a, adapter_a, 1, &block1_shared)
    );

    cache
        .insert_chained_blocks_from(&tenant_a, adapter_a, &seq_b, 0, 0)
        .expect("seq_b");
    cache
        .insert_chained_blocks_from(&tenant_a, adapter_a, &seq_a, 0, 0)
        .expect("seq_a");
    assert_eq!(
        cache.block_ref_count_scoped(&tenant_a, adapter_a, &seq_a, 1),
        Some(2)
    );
    assert_eq!(
        cache.block_ref_count_scoped(&tenant_a, adapter_a, &seq_b, 1),
        Some(1)
    );
    assert_eq!(
        cache
            .lookup_match_scoped(&tenant_a, adapter_a, &seq_unseen)
            .expect("unseen"),
        PrefixMatchDecision::Miss
    );
}

#[test]
fn test_session_registry_single_snapshot_publish_and_incremental_sharded_blocks() {
    let (_, cfg) = build_cpu_engine(CHUNK_TOKENS_16);
    let mut registry = SessionRegistry::default();
    let scope = PrincipalScope::Tenant(TENANT_ALPHA.to_owned());
    let fp = ConfigFingerprint::with_adapter_digest(0xABCD_1234, EMPTY_ADAPTER_SET_DIGEST);
    let sid = SessionId::new(SESSION_INCREMENTAL);

    let build_state = |tokens: &[u32]| {
        let mut st = SessionState::from_config(&cfg);
        st.token_history = tokens.to_vec();
        st.step = tokens.len();
        st
    };
    let make_anchor =
        |tokens: &[u32]| AnchorSnapshot::new_hot(build_state(tokens), vec![0.0_f32; TINY_VOCAB]);
    let sharded_writes = |reg: &SessionRegistry| {
        reg.sharded_radix_cache()
            .metrics()
            .write_inserts_total
            .load(Ordering::Relaxed)
    };

    let tokens_t1: Vec<u32> = (1_u32..=32).collect();
    let (pubs_0, writes_0) = (
        registry.index_snapshot_publications(),
        sharded_writes(&registry),
    );
    registry.insert_or_update_scoped(
        &sid,
        scope.clone(),
        fp,
        build_state(&tokens_t1),
        vec![0.0; TINY_VOCAB],
        vec![make_anchor(&tokens_t1[..16]), make_anchor(&tokens_t1[..24])],
    );
    assert_eq!(registry.index_snapshot_publications() - pubs_0, 1);
    assert_eq!(sharded_writes(&registry) - writes_0, 2);

    let tokens_t2: Vec<u32> = (1_u32..=64).collect();
    let (pubs_1, writes_1) = (
        registry.index_snapshot_publications(),
        sharded_writes(&registry),
    );
    registry.insert_or_update_scoped(
        &sid,
        scope.clone(),
        fp,
        build_state(&tokens_t2),
        vec![0.0; TINY_VOCAB],
        vec![
            make_anchor(&tokens_t2[..16]),
            make_anchor(&tokens_t2[..32]),
            make_anchor(&tokens_t2[..48]),
        ],
    );
    assert_eq!(registry.index_snapshot_publications() - pubs_1, 1);
    assert_eq!(sharded_writes(&registry) - writes_1, 2);

    let mut tokens_rewound: Vec<u32> = (1_u32..=48).collect();
    tokens_rewound[0] = 999;
    let writes_2 = sharded_writes(&registry);
    registry.insert_or_update_scoped(
        &sid,
        scope.clone(),
        fp,
        build_state(&tokens_rewound),
        vec![0.0; TINY_VOCAB],
        Vec::new(),
    );
    assert_eq!(sharded_writes(&registry) - writes_2, 3);

    let (parent_sid, child_sid) = (
        SessionId::new(SESSION_PARENT),
        SessionId::new(SESSION_CHILD),
    );
    registry.insert_or_update_scoped(
        &parent_sid,
        scope.clone(),
        fp,
        build_state(&tokens_t1),
        vec![0.0; TINY_VOCAB],
        Vec::new(),
    );
    assert!(registry.fork_session_prefix(&parent_sid, &child_sid));
    assert_eq!(
        registry.sharded_radix_cache().block_ref_count_scoped(
            &scope,
            fp.adapter_digest(),
            &tokens_t1,
            0
        ),
        Some(2)
    );
    assert_eq!(
        registry
            .lookup_sharded_prefix_match_scoped(
                &PrincipalScope::Tenant(TENANT_BETA.to_owned()),
                fp,
                &tokens_t1
            )
            .expect("other tenant lookup"),
        PrefixMatchDecision::Miss
    );

    for target in [&sid, &parent_sid, &child_sid] {
        assert!(registry.evict(target));
    }
    assert!(registry.lock_free_prefix_index().is_empty());
}
