// verification-level: V5
//! Acceptance tests for `L83.B.2`:
//!
//! 1. `0` MLA page copies and `0` KDA clones on single-owner turn continuation (`ref_count == 1`, `take_hot_state`).
//! 2. `Arc::ptr_eq` MLA page sharing across `/side`, `/fork`, and `/simplify` multi-branch forks (`0` MLA page copies, `1` KDA clone).
//! 3. `WarmKdaLayer.ssm` `Vec<half::bf16>` (`9.00 MiB`) isolation across forked branches.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_agent::TokenCount;
use flm_common::constants::KDA_STATE_BYTES;
use flm_runtime::{
    PrincipalScope, SessionEntry, SessionId, SessionRegistry, SessionTier,
    prefix_cache::ConfigFingerprint,
    tiered_state::{
        ForkCowMetrics, TieredSessionState, WarmKdaLayer, WarmMlaLayer, WarmStatePayload,
    },
};

#[test]
fn test_cow_pointer_equality_across_side_fork_and_simplify_branches() {
    let original_page: Arc<[f32]> = Arc::from(vec![0.5_f32; 256 * 576].into_boxed_slice());
    let payload = WarmStatePayload {
        step: 16,
        token_history: (1..=16u32).collect(),
        total_layers: 1,
        kda_layers: vec![WarmKdaLayer {
            layer_idx: 0,
            conv_q: vec![0.1; 64],
            conv_k: vec![0.2; 64],
            conv_v: vec![0.3; 64],
            ssm: vec![half::bf16::from_f32(0.25); 1024],
            fp8_anchor: None,
        }],
        mla_layers: vec![WarmMlaLayer {
            layer_idx: 0,
            pages: vec![Arc::clone(&original_page)],
            remainder: vec![],
            dims: flm_model::modules::mla::MlaTokenDims::EDGE0_8B,
            precision: flm_common::KvPrecision::F32,
        }],
        gqa_layers: vec![],
        prev_topk: vec![],
        last_logits_bf16: vec![],
        predicted_experts: std::collections::HashMap::default(),
        predicted_logits: std::collections::HashMap::default(),
        last_hidden: vec![],
        force_cpu: false,
    };

    // Simulate /side, /fork, and /simplify multi-branch forks
    let (side_branch, side_metrics) = payload.fork_branch_cow();
    let (fork_branch, fork_metrics) = payload.fork_branch_cow();
    let (simplify_branch, simplify_metrics) = payload.fork_branch_cow();

    for (label, branch, metrics) in [
        ("/side", &side_branch, side_metrics),
        ("/fork", &fork_branch, fork_metrics),
        ("/simplify", &simplify_branch, simplify_metrics),
    ] {
        assert_eq!(
            metrics,
            ForkCowMetrics {
                mla_page_deep_copies: 0,
                gqa_page_deep_copies: 0,
                kda_state_clones: 1,
            },
            "{label} branch must perform 0 MLA page deep copies and 1 KDA clone"
        );
        assert!(
            Arc::ptr_eq(&branch.mla_layers[0].pages[0], &original_page),
            "{label} branch must preserve Arc::ptr_eq sharing on immutable MLA pages"
        );
    }
}

#[test]
fn test_radix_kv_cache_fork_snapshot_cow_preserves_mla_page_ptr_eq_and_clones_only_kda() {
    let original_page: Arc<[f32]> = Arc::from(vec![0.75_f32; 256 * 576].into_boxed_slice());
    let payload = WarmStatePayload {
        step: 256,
        token_history: (1..=256u32).collect(),
        total_layers: 2,
        kda_layers: vec![WarmKdaLayer {
            layer_idx: 1,
            conv_q: vec![0.1; 64],
            conv_k: vec![0.2; 64],
            conv_v: vec![0.3; 64],
            ssm: vec![half::bf16::from_f32(0.25); 1024],
            fp8_anchor: None,
        }],
        mla_layers: vec![WarmMlaLayer {
            layer_idx: 0,
            pages: vec![Arc::clone(&original_page)],
            remainder: vec![],
            dims: flm_model::modules::mla::MlaTokenDims::EDGE0_8B,
            precision: flm_common::KvPrecision::F32,
        }],
        gqa_layers: vec![],
        prev_topk: vec![],
        last_logits_bf16: vec![],
        predicted_experts: std::collections::HashMap::default(),
        predicted_logits: std::collections::HashMap::default(),
        last_hidden: vec![],
        force_cpu: false,
    };
    let (state, _logits) = payload.into_session_state();

    let mut registry = SessionRegistry::new(8, Duration::from_mins(10));
    let sid = SessionId::new("parent_radix_session");
    let fp = ConfigFingerprint::default();
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        state,
        vec![0.25_f32; 1024],
        Vec::new(),
    );

    let tokens: Vec<u32> = (1..=256u32).collect();
    let adapter_digest = flm_runtime::prefix_cache::AdapterIdentity::None.digest();
    for label in ["/side", "/fork", "/simplify"] {
        let forked = registry
            .radix_cache_mut()
            .fork_snapshot_cow(&tokens, adapter_digest);
        assert!(
            forked.is_some(),
            "{label} fork_snapshot_cow must hit RadixKvCache"
        );
        if let Some((forked_state, forked_logits, _lease, metrics)) = forked {
            assert_eq!(
                metrics,
                ForkCowMetrics {
                    mla_page_deep_copies: 0,
                    gqa_page_deep_copies: 0,
                    kda_state_clones: 1,
                },
                "{label} RadixKvCache fork must record 0 MLA deep copies and 1 KDA clone"
            );
            let flm_model::model::LayerState::Mla(forked_mla) = &forked_state.model_state.layers[0]
            else {
                panic!("Expected LayerState::Mla at layer 0");
            };
            assert!(
                Arc::ptr_eq(&forked_mla.prefix_pages()[0], &original_page),
                "{label} RadixKvCache fork must preserve Arc::ptr_eq directly on MlaKvCache::prefix_pages()"
            );
            assert_eq!(
                forked_mla.host_sealed_entry_float_allocations(),
                0,
                "{label} RadixKvCache fork must perform 0 host float copies for sealed MlaKvPage blocks"
            );
            let forked_warm = WarmStatePayload::from_hot(&forked_state, &forked_logits);
            assert!(
                Arc::ptr_eq(&forked_warm.mla_layers[0].pages[0], &original_page),
                "{label} RadixKvCache fork must preserve Arc::ptr_eq on MlaKvPage"
            );
        }
    }
    let tiered_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tiered_state");
    let forbidden_side_table = ["RETAINED", "MLA", "COW", "PAGES"].join("_");
    let mut scanned_rs_files = 0_usize;
    for entry in std::fs::read_dir(&tiered_dir).expect("read src/tiered_state dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            let tiered_src = std::fs::read_to_string(&path).expect("read tiered_state module file");
            assert!(
                !tiered_src.contains(&forbidden_side_table),
                "{} must have 0 occurrences of {forbidden_side_table}",
                path.display()
            );
            scanned_rs_files += 1;
        }
    }
    assert!(
        scanned_rs_files >= 2,
        "Expected modularized .rs files in src/tiered_state/, found {scanned_rs_files}"
    );
}

#[test]
fn test_single_owner_turn_continuation_performs_zero_mla_and_zero_kda_clones()
-> flm_common::Result<()> {
    let cfg = test_config()?;
    let mut state = flm_engine::SessionState::from_config(&cfg);
    state.step = 16;
    state.token_history = (1..=16u32).collect();

    let mut registry = SessionRegistry::new(8, Duration::from_mins(10));
    let sid = SessionId::new("single_owner_session");
    let fp = ConfigFingerprint::from_raw(0x1234);
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        state,
        vec![0.1_f32; 1024],
        Vec::new(),
    );

    // Extend single-owner session (`ref_count == 1`) with new turn tokens `1..=20`
    let prompt_tokens: Vec<u32> = (1..=20u32).collect();
    let (outcome, metrics) = registry.check_pinned_session_match_take(
        &sid,
        &PrincipalScope::default(),
        fp,
        &prompt_tokens,
        TokenCount::new(1),
    );

    assert!(outcome.decision.is_extension());
    assert!(outcome.state.is_some());
    assert_eq!(
        metrics,
        ForkCowMetrics {
            mla_page_deep_copies: 0,
            gqa_page_deep_copies: 0,
            kda_state_clones: 0,
        },
        "single-owner turn continuation via take_hot_state must perform 0 MLA copies and 0 KDA clones"
    );
    assert_eq!(registry.total_retained_hot_bytes(), 0);
    Ok(())
}

#[test]
fn test_kda_fork_isolation() {
    let kda_layer = WarmKdaLayer {
        layer_idx: 0,
        conv_q: vec![0.0; 100],
        conv_k: vec![0.0; 100],
        conv_v: vec![0.0; 100],
        ssm: vec![half::bf16::from_f32(0.0); KDA_STATE_BYTES >> 2],
        fp8_anchor: None,
    };

    let original = kda_layer.clone();
    let mut forked = kda_layer;

    forked.ssm[0] = half::bf16::from_f32(1.0);

    assert!((f32::from(forked.ssm[0]) - f32::from(original.ssm[0])).abs() > f32::EPSILON);
    assert!((f32::from(original.ssm[0]) - 0.0).abs() < f32::EPSILON);
    assert_eq!(forked.ssm_byte_len(), KDA_STATE_BYTES >> 1);
}

fn test_config() -> flm_common::Result<flm_model::ModelConfig> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    flm_model::ModelConfig::from_json_str(&spec.config_json_string())
}

#[test]
fn test_warm_state_payload_preserves_gqa_and_predictions() -> flm_common::Result<()> {
    let cfg = test_config()?;
    let mut state = flm_engine::SessionState::from_config(&cfg);
    state.step = 2;
    state.token_history = vec![10, 20];
    let mut gqa = flm_model::modules::gqa::GqaKvCache::new(2, 4);
    gqa.push(&[1.0; 8], &[2.0; 8]);
    gqa.push(&[3.0; 8], &[4.0; 8]);
    state.model_state.layers = vec![flm_model::model::LayerState::Gqa(gqa)];
    state.predicted_experts.insert(0, vec![3, 7]);
    state.predicted_logits.insert(0, vec![0.5, 0.25]);

    let warm = WarmStatePayload::from_hot(&state, &[0.125, -0.5]);
    let (restored, logits) = warm.into_session_state();
    drop(logits);

    let forked_gqa = state.fork_cow();
    let gqa_fork_metrics = ForkCowMetrics::from_session_state_fork(&state, &forked_gqa);
    assert_eq!(
        gqa_fork_metrics.kda_state_clones, 0,
        "GQA-only session state fork with zero KDA layers must report 0 KDA clones"
    );

    assert_eq!(restored.step, 2);
    assert_eq!(restored.token_history, vec![10, 20]);
    assert_eq!(restored.predicted_experts.get(&0), Some(&vec![3, 7]));
    assert_eq!(restored.predicted_logits.get(&0), Some(&vec![0.5, 0.25]));
    match &restored.model_state.layers[0] {
        flm_model::model::LayerState::Gqa(cache) => {
            assert_eq!(cache.kv_heads, 2);
            assert_eq!(cache.head_dim, 4);
            assert_eq!(cache.len, 2);
            assert_eq!(cache.k.len(), 16);
            assert_eq!(cache.v.len(), 16);
        }
        other => {
            return Err(flm_common::Error::InvalidShape(format!(
                "Expected LayerState::Gqa, got {other:?}"
            )));
        }
    }
    Ok(())
}

#[test]
fn test_kda_mla_fork_split_survives_park_across_wave() -> flm_common::Result<()> {
    let config = test_config()?;
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        return Ok(());
    };
    let context: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(raw_ctx);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::bpe::BpeTokenizer::dummy());
    let engine = flm_engine::Engine::with_dummy(context, &config, tokenizer)?;

    let original_page: Arc<[f32]> = Arc::from(vec![0.5_f32; 256 * 576].into_boxed_slice());
    let initial_ssm_val = half::bf16::from_f32(0.25);
    let parent_payload = WarmStatePayload {
        step: 32,
        token_history: (1..=32u32).collect(),
        total_layers: 2,
        kda_layers: vec![WarmKdaLayer {
            layer_idx: 0,
            conv_q: vec![0.1; 64],
            conv_k: vec![0.2; 64],
            conv_v: vec![0.3; 64],
            ssm: vec![initial_ssm_val; 1024],
            fp8_anchor: None,
        }],
        mla_layers: vec![WarmMlaLayer {
            layer_idx: 1,
            pages: vec![Arc::clone(&original_page)],
            remainder: vec![],
            dims: flm_model::modules::mla::MlaTokenDims::EDGE0_8B,
            precision: flm_common::KvPrecision::F32,
        }],
        gqa_layers: vec![],
        prev_topk: vec![],
        last_logits_bf16: vec![],
        predicted_experts: std::collections::HashMap::default(),
        predicted_logits: std::collections::HashMap::default(),
        last_hidden: vec![],
        force_cpu: false,
    };

    let fp = ConfigFingerprint::from_raw(0x4242_1337);
    let parent_sid = SessionId::scoped("conv_wave", "parent", &fp);
    let mut registry = SessionRegistry::new(16, Duration::from_mins(10));
    let (parent_state, parent_logits) = parent_payload.clone().into_session_state();
    drop(parent_logits);
    registry.insert_or_update_scoped(
        &parent_sid,
        PrincipalScope::default(),
        fp,
        parent_state,
        vec![0.0_f32; 1024],
        Vec::new(),
    );

    // Fork N=4 sibling worker branches across a subagent wave dispatch
    let wave_worker_count: usize = 4;
    let mut worker_payloads = Vec::with_capacity(wave_worker_count);
    let mut worker_sids = Vec::with_capacity(wave_worker_count);

    for i in 0..wave_worker_count {
        let (worker_payload, metrics) = parent_payload.fork_branch_cow();
        assert_eq!(
            metrics,
            ForkCowMetrics {
                mla_page_deep_copies: 0,
                gqa_page_deep_copies: 0,
                kda_state_clones: 1,
            },
            "Worker {i} fork must perform 0 MLA copies and 1 KDA clone"
        );

        // Pre-park pointer checks:
        // MLA page pointer must be equal to parent's original_page
        assert!(
            Arc::ptr_eq(&worker_payload.mla_layers[0].pages[0], &original_page),
            "Worker {i} must share parent MLA page via Arc::ptr_eq"
        );
        // KDA recurrent state pointer must NOT be equal to parent's SSM
        assert!(
            !std::ptr::eq(
                worker_payload.kda_layers[0].ssm.as_ptr(),
                parent_payload.kda_layers[0].ssm.as_ptr()
            ),
            "Worker {i} KDA recurrent state must NOT point to parent SSM"
        );

        let worker_branch = format!("worker_{i}");
        let worker_sid = SessionId::scoped("conv_wave", &worker_branch, &fp);
        let (worker_state, worker_logits) = worker_payload.clone().into_session_state();
        drop(worker_logits);
        registry.insert_or_update_scoped(
            &worker_sid,
            PrincipalScope::default(),
            fp,
            worker_state,
            vec![0.0_f32; 1024],
            Vec::new(),
        );

        worker_payloads.push(worker_payload);
        worker_sids.push(worker_sid);
    }

    // Verify KDA pointer inequality between distinct sibling workers
    for i in 0..wave_worker_count {
        for j in (i + 1)..wave_worker_count {
            assert!(
                !std::ptr::eq(
                    worker_payloads[i].kda_layers[0].ssm.as_ptr(),
                    worker_payloads[j].kda_layers[0].ssm.as_ptr()
                ),
                "Worker {i} and Worker {j} must have distinct KDA state pointers"
            );
        }
    }

    // Now execute whole-model park: snapshot every session into the tier ladder (Warm)
    let (parked, park_op) = registry
        .park_model_sessions(&engine, "flm-test-model", fp, None)
        .expect("park_model_sessions should succeed");

    assert_eq!(parked.session_ids.len(), 1 + wave_worker_count);
    assert!(park_op.latest_progress().is_some());
    assert!(!engine.has_device_allocations());

    // Verify all sessions are now in Warm tier
    assert_eq!(
        registry.get(&parent_sid).map(SessionEntry::tier),
        Some(SessionTier::Warm)
    );
    for sid in &worker_sids {
        assert_eq!(
            registry.get(sid).map(SessionEntry::tier),
            Some(SessionTier::Warm)
        );
    }

    verify_post_park_mutations_and_isolation(
        &mut registry,
        &worker_sids,
        &parent_sid,
        &original_page,
        initial_ssm_val,
        wave_worker_count,
    )?;

    // Resume parent session and verify zero re-prefill
    let mut dummy_logits = vec![0.0_f32; config.vocab_size];
    let tail_reports = [(&parent_sid, &[][..])];
    let outcomes = registry
        .resume_model_sessions(&engine, fp, &parked, &tail_reports, &mut dummy_logits)
        .expect("resume_model_sessions should succeed");
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].re_prefilled_history_tokens, 0);
    assert_eq!(outcomes[0].tail_tokens_prefilled, 0);
    assert_eq!(
        registry.get(&parent_sid).map(SessionEntry::tier),
        Some(SessionTier::Hot)
    );

    Ok(())
}

fn verify_post_park_mutations_and_isolation(
    registry: &mut SessionRegistry,
    worker_sids: &[SessionId],
    parent_sid: &SessionId,
    original_page: &Arc<[f32]>,
    initial_ssm_val: half::bf16,
    wave_worker_count: usize,
) -> flm_common::Result<()> {
    // Mutate workers independently to prove no cross-branch or parent contamination
    for (i, sid) in worker_sids.iter().enumerate() {
        let entry = registry.get_mut(sid).expect("worker entry must exist");
        if let TieredSessionState::Warm { payload } = &mut entry.tiered_state {
            let step_idx = u16::try_from(i + 1).unwrap_or(1);
            let mutation_val = half::bf16::from_f32(f32::from(step_idx) * 10.0);
            payload.kda_layers[0].ssm[i] = mutation_val;
        } else {
            return Err(flm_common::Error::InvalidShape(
                "expected worker in Warm tier".to_owned(),
            ));
        }
    }

    // Verify parent and worker states post-park and post-mutation
    let parent_entry = registry.get(parent_sid).expect("parent entry must exist");
    let parent_warm = match &parent_entry.tiered_state {
        TieredSessionState::Warm { payload } => payload.as_ref(),
        other => {
            return Err(flm_common::Error::InvalidShape(format!(
                "expected parent in Warm tier, got {other:?}"
            )));
        }
    };

    // Assert parent SSM is completely untouched
    for (k, &ssm_val) in parent_warm.kda_layers[0].ssm.iter().enumerate().take(1024) {
        assert_eq!(
            ssm_val, initial_ssm_val,
            "Parent SSM at offset {k} must remain untouched by worker mutations"
        );
    }

    // Assert each worker has only its own mutation, without cross-branch contamination
    let mut post_park_worker_payloads = Vec::with_capacity(wave_worker_count);
    for (i, sid) in worker_sids.iter().enumerate() {
        let entry = registry.get(sid).expect("worker entry must exist");
        let worker_warm = match &entry.tiered_state {
            TieredSessionState::Warm { payload } => payload.as_ref(),
            other => {
                return Err(flm_common::Error::InvalidShape(format!(
                    "expected worker in Warm tier, got {other:?}"
                )));
            }
        };

        // MLA pointer equality persists across park:
        assert!(
            Arc::ptr_eq(&worker_warm.mla_layers[0].pages[0], original_page),
            "Worker {i} MLA page pointer equality must survive park"
        );
        assert!(
            Arc::ptr_eq(
                &worker_warm.mla_layers[0].pages[0],
                &parent_warm.mla_layers[0].pages[0]
            ),
            "Worker {i} MLA page must remain Arc::ptr_eq with parent post-park"
        );

        // KDA pointer inequality persists across park:
        assert!(
            !std::ptr::eq(
                worker_warm.kda_layers[0].ssm.as_ptr(),
                parent_warm.kda_layers[0].ssm.as_ptr()
            ),
            "Worker {i} KDA SSM pointer must NOT match parent SSM post-park"
        );

        let step_idx = u16::try_from(i + 1).unwrap_or(1);
        let expected_mut = half::bf16::from_f32(f32::from(step_idx) * 10.0);
        assert_eq!(
            worker_warm.kda_layers[0].ssm[i], expected_mut,
            "Worker {i} must see its own mutation at offset {i}"
        );
        for (j, &ssm_val) in worker_warm.kda_layers[0]
            .ssm
            .iter()
            .enumerate()
            .take(wave_worker_count)
        {
            if i != j {
                assert_eq!(
                    ssm_val, initial_ssm_val,
                    "Worker {i} must NOT see Worker {j} mutation at offset {j}"
                );
            }
        }

        // MLA content unaffected
        assert_eq!(
            worker_warm.mla_layers[0].pages[0][0].to_bits(),
            0.5_f32.to_bits()
        );
        post_park_worker_payloads.push(worker_warm.clone());
    }

    // Sibling KDA pointer inequality survives park
    for i in 0..wave_worker_count {
        for j in (i + 1)..wave_worker_count {
            assert!(
                !std::ptr::eq(
                    post_park_worker_payloads[i].kda_layers[0].ssm.as_ptr(),
                    post_park_worker_payloads[j].kda_layers[0].ssm.as_ptr()
                ),
                "Worker {i} and Worker {j} KDA pointers must remain distinct post-park"
            );
        }
    }

    Ok(())
}
