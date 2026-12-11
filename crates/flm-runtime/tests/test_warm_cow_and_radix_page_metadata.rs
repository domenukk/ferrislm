// verification-level: V5
//! Acceptance tests for `L83.B.6`:
//!
//! 1. `Arc::ptr_eq` across `Warm -> Hot` (`reconstruct_mla_layer_cow` / `into_session_state`) and `Hot -> Warm` (`WarmStatePayload::from_hot`) MLA page reconstruction.
//! 2. Zero synthetic `Vec<f32>` float allocations (`synthetic_float_allocations == 0`) inside `KvPageBlock` when registering radix entries (`register_radix_entry` / `insert_or_reuse_prefix`).
//! 3. Ephemeral fork-only `RadixKvCache` lookup (`lookup_prefix_cache: true, persist_session: false`) on non-incognito `title_gen` requests.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_runtime::{
    PrincipalScope, SessionExecutionMode, SessionId, SessionRegistry,
    backend::EphemeralPrefixPolicy,
    prefix_cache::{ConfigFingerprint, RADIX_BLOCK_TOKENS, RadixKvCache},
    tiered_state::{WarmMlaLayer, WarmStatePayload, reconstruct_mla_layer_cow},
};

#[test]
fn test_warm_to_hot_mla_page_reconstruction_preserves_arc_ptr_eq() {
    let token_dim =
        flm_model::constants::MLA_KV_LORA_RANK + flm_model::constants::MLA_QK_ROPE_HEAD_DIM;
    let page_floats = 256 * token_dim;
    let original_page: Arc<[f32]> = Arc::from(
        (0..page_floats)
            .map(|i| {
                f32::from(match u16::try_from(i % 1000).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.001_953_125
            })
            .collect::<Vec<f32>>()
            .into_boxed_slice(),
    );

    let warm_mla = WarmMlaLayer {
        layer_idx: 0,
        pages: vec![Arc::clone(&original_page)],
        remainder: Vec::new(),
        dims: flm_model::modules::mla::MlaTokenDims::EDGE0_8B,
        precision: flm_common::KvPrecision::F32,
    };

    // 1. Verify `reconstruct_mla_layer_cow` preserves exact `Arc<[f32]>` pointer identity
    let (retained_pages, layer_state) = reconstruct_mla_layer_cow(warm_mla.clone());
    drop(layer_state);
    assert_eq!(retained_pages.len(), 1);
    assert!(
        Arc::ptr_eq(&retained_pages[0], &original_page),
        "reconstruct_mla_layer_cow must preserve Arc::ptr_eq with original WarmMlaLayer page"
    );

    // 2. Verify full Warm -> Hot (`into_session_state`) -> Warm (`from_hot`) round-trip preserves `Arc::ptr_eq`
    let warm_payload = WarmStatePayload {
        step: 256,
        token_history: (1..=256u32).collect(),
        total_layers: 1,
        kda_layers: Vec::new(),
        mla_layers: vec![warm_mla],
        gqa_layers: Vec::new(),
        prev_topk: vec![None],
        last_logits_bf16: vec![half::bf16::from_f32(0.5); 64],
        predicted_experts: std::collections::HashMap::default(),
        predicted_logits: std::collections::HashMap::default(),
        last_hidden: vec![],
        force_cpu: false,
    };

    let (hot_state, hot_logits) = warm_payload.into_session_state();
    let re_warmed = WarmStatePayload::from_hot(&hot_state, &hot_logits);
    assert_eq!(re_warmed.mla_layers.len(), 1);
    assert_eq!(re_warmed.mla_layers[0].pages.len(), 1);
    assert!(
        Arc::ptr_eq(&re_warmed.mla_layers[0].pages[0], &original_page),
        "Warm -> Hot -> Warm reconstruction must preserve Arc::ptr_eq on immutable 256-token MLA pages"
    );
}

#[test]
fn test_register_radix_entry_and_kv_page_block_perform_zero_synthetic_vec_f32_allocations() {
    let mut cache = RadixKvCache::new();
    let tokens: Vec<u32> = (1..=u32::try_from(4 * RADIX_BLOCK_TOKENS).expect("u32")).collect();
    let lease = cache.insert_or_reuse_prefix(&tokens, &[0.1_f32; 16], &[0.2_f32; 16]);

    assert_eq!(lease.gqa_pages.len(), 4);
    for page in &lease.gqa_pages {
        assert_eq!(
            page.synthetic_float_allocations(),
            0,
            "KvPageBlock must allocate 0 synthetic Vec<f32> floats (got {})",
            page.synthetic_float_allocations()
        );
        assert_ne!(
            page.page_digest.0, 0,
            "KvPageBlock must populate non-zero PageDigest metadata"
        );
    }

    // Also verify via SessionRegistry::insert_or_update_scoped (`register_radix_entry`)
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let cfg = flm_model::ModelConfig::from_json_str(&spec.config_json_string())
        .expect("parse tiny model config");
    let mut state = flm_engine::SessionState::from_config(&cfg);
    state.step = 32;
    state.token_history = (1..=32u32).collect();

    let mut registry = SessionRegistry::new(4, Duration::from_mins(10));
    let sid = SessionId::new("conv_main");
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        ConfigFingerprint::empty(),
        state,
        vec![0.0; 256],
        Vec::new(),
    );

    let (snap, reg_lease) = registry
        .radix_cache_mut()
        .fork_snapshot(
            &(1..=32u32).collect::<Vec<u32>>(),
            flm_runtime::prefix_cache::EMPTY_ADAPTER_SET_DIGEST,
        )
        .expect("fork registered radix entry");
    drop(snap);
    for page in &reg_lease.gqa_pages {
        assert_eq!(page.synthetic_float_allocations(), 0);
    }

    // Verify title_gen EphemeralPrefixPolicy: non-incognito reuses prefix without persisting session
    let non_incognito_policy = EphemeralPrefixPolicy::for_request(
        Some(&SessionId::new("title_gen:conv_123")),
        SessionExecutionMode::Standard,
    );
    assert!(non_incognito_policy.lookup_prefix_cache);
    assert!(!non_incognito_policy.persist_session);

    let incognito_policy = EphemeralPrefixPolicy::for_request(
        Some(&SessionId::new("title_gen:incognito_99")),
        SessionExecutionMode::Anonymous,
    );
    assert!(!incognito_policy.lookup_prefix_cache);
    assert!(!incognito_policy.persist_session);
}
