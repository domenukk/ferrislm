// verification-level: V5
//! `L149.A.1`: an [`MlaKvCache`] whose token widths differ from `edge0-8b` keeps them through Warm
//! demotion and restore, `CoW` forks and a host → device → host sync.
//!
//! Before `L149.A.1` the cache had no layout: the Warm tier re-split `flm-tiny`'s 80-float
//! (`64/16`) tokens as `512/64` entries, and the third identical `/v1/chat/completions` request
//! panicked in CPU attention (`MlaKvCache token 16 has latent/rope widths 512/64, expected 64/16`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::KvPrecision;
use flm_model::{
    MlaKvCache,
    model::LayerState,
    modules::mla::{MlaTokenDims, PAGE_TOKENS},
};
use flm_runtime::tiered_state::WarmStatePayload;

/// `flm-tiny`'s MLA token widths (`kv_lora_rank = 64`, `qk_rope_head_dim = 16`).
const TINY_DIMS: MlaTokenDims = MlaTokenDims {
    latent: 64,
    rope: 16,
};
/// Sealed pages the fixture fills completely.
const SEALED_PAGES: usize = 2;
/// Tokens left in the unsealed tail.
const TAIL_TOKENS: usize = 2;
/// Two sealed pages plus a partial tail.
const TOKEN_COUNT: usize = SEALED_PAGES * PAGE_TOKENS + TAIL_TOKENS;
/// Device buffer capacity, larger than the fixture so the sync covers a partial buffer.
const DEVICE_CAPACITY_TOKENS: usize = TOKEN_COUNT + PAGE_TOKENS;
/// Lane step of the synthetic values; a power of two keeps every value exact in `f32`.
const LANE_STEP: f32 = 0.007_812_5;
/// Logits carried through the Warm tier alongside the state.
const LAST_LOGITS: [f32; 2] = [0.125, -0.5];

/// Distinct, exactly representable values for token `token` (latent positive, rope negative).
fn token_values(token: usize) -> (Vec<f32>, Vec<f32>) {
    let base = f32::from(u16::try_from(token).expect("fixture token index fits in u16"));
    let lane = |i: usize| f32::from(u16::try_from(i).expect("lane index fits in u16")) * LANE_STEP;
    let latent = (0..TINY_DIMS.latent).map(|i| base + lane(i)).collect();
    let rope = (0..TINY_DIMS.rope).map(|i| -(base + lane(i))).collect();
    (latent, rope)
}

fn tiny_cache(precision: KvPrecision) -> MlaKvCache {
    let mut cache = MlaKvCache::for_dims(TINY_DIMS);
    cache.set_precision(precision);
    for token in 0..TOKEN_COUNT {
        let (latent, rope) = token_values(token);
        cache.push(&latent, &rope);
    }
    assert_eq!(cache.len(), TOKEN_COUNT);
    assert_eq!(
        cache.prefix_pages().len(),
        SEALED_PAGES,
        "fixture must seal two full pages"
    );
    cache
}

/// Assert that `actual` holds exactly the fixture tokens (F32 host precision only).
fn assert_fixture_tokens(label: &str, actual: &MlaKvCache) {
    assert_eq!(actual.token_dims(), TINY_DIMS, "{label}: token dims");
    assert_eq!(actual.len(), TOKEN_COUNT, "{label}: token count");
    let mut scratch = Vec::new();
    let views = actual
        .token_views(TINY_DIMS, &mut scratch)
        .unwrap_or_else(|err| panic!("{label}: host views: {err}"));
    for (token, view) in views.iter().enumerate() {
        let (latent, rope) = token_values(token);
        assert_eq!(
            view.latent,
            latent.as_slice(),
            "{label}: latent of token {token}"
        );
        assert_eq!(view.k_pe, rope.as_slice(), "{label}: rope of token {token}");
    }
}

/// A one-layer session whose only layer is `cache`.
fn session_with(cache: MlaKvCache) -> flm_engine::SessionState {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let config = flm_model::ModelConfig::from_json_str(&spec.config_json_string())
        .expect("tiny model config parses");
    let mut state = flm_engine::SessionState::from_config(&config);
    state.model_state.layers = vec![LayerState::Mla(cache)];
    state
}

fn only_mla_layer<'s>(label: &str, state: &'s flm_engine::SessionState) -> &'s MlaKvCache {
    match state.model_state.layers.as_slice() {
        [LayerState::Mla(cache)] => cache,
        other => panic!("{label}: expected one MLA layer, got {other:?}"),
    }
}

#[test]
fn warm_demotion_and_restore_keep_non_edge0_token_widths() {
    let cache = tiny_cache(KvPrecision::F32);
    let warm = WarmStatePayload::from_hot(&session_with(cache), &LAST_LOGITS);
    let warm_layer = warm.mla_layers.first().expect("one warm MLA layer");
    assert_eq!(
        warm_layer.dims, TINY_DIMS,
        "Warm layer records the token dims"
    );
    assert_eq!(warm_layer.precision, KvPrecision::F32);
    assert_eq!(
        warm_layer.pages.len(),
        SEALED_PAGES,
        "Warm layer records the sealed pages"
    );

    let (forked_warm, metrics) = warm.fork_branch_cow();
    assert_eq!(metrics.mla_page_deep_copies, 0, "CoW fork shares pages");
    let (restored, logits) = warm.into_session_state();
    assert_eq!(logits.len(), LAST_LOGITS.len());
    assert_fixture_tokens("warm restore", only_mla_layer("warm restore", &restored));

    let (restored_fork, fork_logits) = forked_warm.into_session_state();
    assert_eq!(fork_logits.len(), LAST_LOGITS.len());
    assert_fixture_tokens(
        "warm fork restore",
        only_mla_layer("warm fork restore", &restored_fork),
    );
}

#[test]
fn warm_round_trip_keeps_packed_precision_words() {
    let cache = tiny_cache(KvPrecision::Bf16);
    let (pages_before, tail_before) = cache.to_warm_pages();
    assert_eq!(
        pages_before.len(),
        SEALED_PAGES,
        "to_warm_pages preserves sealed pages before demotion"
    );
    let warm = WarmStatePayload::from_hot(&session_with(cache), &LAST_LOGITS);
    let (restored, logits) = warm.into_session_state();
    assert_eq!(logits.len(), LAST_LOGITS.len());
    let restored_cache = only_mla_layer("bf16 warm restore", &restored);

    assert_eq!(restored_cache.precision, KvPrecision::Bf16);
    assert_eq!(restored_cache.token_dims(), TINY_DIMS);
    assert_eq!(restored_cache.len(), TOKEN_COUNT);
    let (pages_after, tail_after) = restored_cache.to_warm_pages();
    assert_eq!(
        pages_after.len(),
        SEALED_PAGES,
        "to_warm_pages preserves sealed pages after restore"
    );
    assert_eq!(pages_after.len(), pages_before.len());
    for (after, before) in pages_after.iter().zip(&pages_before) {
        assert!(
            Arc::ptr_eq(after, before),
            "sealed pages stay shared across the Warm round trip"
        );
    }
    assert_eq!(tail_after, tail_before, "packed tail words survive");
}

#[test]
fn cow_fork_keeps_non_edge0_token_widths() {
    let parent = tiny_cache(KvPrecision::F32);
    let mut fork = parent.fork_cow();
    assert_fixture_tokens("cow fork", &fork);

    let (latent, rope) = token_values(TOKEN_COUNT);
    fork.push(&latent, &rope);
    assert_eq!(fork.len(), TOKEN_COUNT + 1);
    assert_eq!(
        parent.len(),
        TOKEN_COUNT,
        "appending to the fork leaves the parent alone"
    );
    assert_fixture_tokens("cow parent after fork append", &parent);
    let mut scratch = Vec::new();
    let views = fork
        .token_views(TINY_DIMS, &mut scratch)
        .expect("fork host views");
    let appended = views.last().expect("appended token");
    assert_eq!(appended.latent, latent.as_slice());
    assert_eq!(appended.k_pe, rope.as_slice());
}

#[test]
fn device_sync_round_trip_keeps_non_edge0_token_widths() {
    let serial = flm_testkit::gpu::serial_guard();
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(context) => context,
        Err(err) => {
            assert!(
                !flm_testkit::require_gpu_env(),
                "Vulkan is required ({}): {err}",
                flm_testkit::ENV_REQUIRE_GPU
            );
            flm_testkit::warn_no_gpu();
            return;
        }
    };

    let mut cache = tiny_cache(KvPrecision::F32);
    cache
        .allocate_device(&context, DEVICE_CAPACITY_TOKENS)
        .expect("allocate the MLA device buffer");
    let buffer = cache
        .device_buffer
        .clone()
        .expect("device buffer allocated");
    assert_eq!(
        buffer.len(),
        DEVICE_CAPACITY_TOKENS * TINY_DIMS.token_floats(),
        "the device buffer is strided by the cache's own token width"
    );

    let mut restored = MlaKvCache::for_dims(TINY_DIMS);
    restored.device_buffer = Some(buffer);
    restored.max_seq_len = cache.max_seq_len;
    restored
        .sync_from_device(TOKEN_COUNT)
        .expect("read the MLA device buffer back");
    assert_fixture_tokens("device round trip", &restored);
    drop(serial);
}
