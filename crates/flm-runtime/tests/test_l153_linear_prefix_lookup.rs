// verification-level: V5
//! `L153.B.4`: Linear-time prefix lookup verification test.
//!
//! Verifies that:
//! 1. `lookup_longest_prefix_linear` / `find_deepest_usable_radix_node` performs at most `2 * N`
//!    (`<= 65,536`) hash probes for a `32,768`-token miss and calls `fork_snapshot` at most once (`0` on miss).
//! 2. When multiple prefix snapshots exist along a trajectory, a single linear walk finds the deepest
//!    usable radix node and invokes `fork_snapshot` exactly once (`<= 1`).
//! 3. `select_deepest_anchor_binary_search` locates the deepest anchor `<= divergence_offset` in $O(\log A)$
//!    via `binary_search_by_key` over sorted anchor positions.
#![cfg(test)]

use std::sync::Mutex;

use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_runtime::prefix_cache::{
    AdapterIdentity, AdapterSetDigest, RADIX_BLOCK_TOKENS, RadixKvCache,
    compute_rolling_prefix_hashes,
    radix::{compute_rolling_prefix_hashes_with_adapter, select_deepest_anchor_binary_search},
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

const MISS_TOKEN_COUNT: usize = 32_768;
const MAX_PROBES_PER_TOKEN_FACTOR: usize = 2;
const MAX_FORK_SNAPSHOT_CALLS_PER_LOOKUP: u64 = 1;
const SEED_PREFIX_TOKENS_SHORT: usize = 64;
const SEED_PREFIX_TOKENS_DEEP: usize = 256;
const QUERY_TOKENS_LEN: usize = 512;
const VOCAB_SIZE: usize = 1_024;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const NUM_LAYERS: usize = 2;
const ANCHOR_MIN_REUSED: usize = 16;

fn build_tiny_session_state(token_history: Vec<u32>) -> Result<SessionState, String> {
    let tiny = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: 8,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: 64,
        vocab_size: VOCAB_SIZE,
    };
    let json_str = tiny.config_json_string();
    let config = ModelConfig::from_json_str(&json_str).map_err(|e| e.to_string())?;
    let mut state = SessionState::from_config(&config);
    state.token_history = token_history;
    Ok(state)
}

#[test]
fn test_l153_linear_prefix_lookup_32k_miss_probe_bound_and_single_fork() -> Result<(), String> {
    let _guard = TEST_LOCK
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?;
    let mut cache = RadixKvCache::new();
    let digest = AdapterSetDigest::EMPTY;

    // Populate a shared vocabulary edge set so a naive N..1 loop would walk prefix slices repeatedly,
    // while the snapshot at the 32,768-token query trajectory is absent (cache miss).
    let seeded_tokens: Vec<u32> = (0..RADIX_BLOCK_TOKENS)
        .map(|i| u32::try_from(i % 4).map_err(|e| e.to_string()))
        .collect::<Result<Vec<u32>, String>>()?;
    let seeded_state = build_tiny_session_state(seeded_tokens.clone())?;
    let (_seed_hash, _seed_lease) =
        cache.insert_snapshot(&seeded_tokens, digest, seeded_state, vec![0.25_f32; 8]);

    cache.reset_lookup_counters();

    // Construct a 32,768-token prompt whose tokens all exist in `edges` (0, 1, 2, 3 repeating),
    // except no snapshot exists for the 32,768-token trajectory (after diverging at token 16).
    let mut miss_tokens = Vec::with_capacity(MISS_TOKEN_COUNT);
    for idx in 0..MISS_TOKEN_COUNT {
        let tok = u32::try_from((idx + 1) % 4).map_err(|e| e.to_string())?;
        miss_tokens.push(tok);
    }

    let max_allowed_probes =
        u64::try_from(MISS_TOKEN_COUNT.saturating_mul(MAX_PROBES_PER_TOKEN_FACTOR))
            .map_err(|e| e.to_string())?;
    let result = cache.lookup_longest_prefix_linear(&miss_tokens, digest, 1);

    assert!(
        result.forked.is_none(),
        "Expected a miss for divergent 32,768-token prompt, got matched_len={}",
        result.matched_len
    );
    assert!(
        result.hash_probes <= max_allowed_probes,
        "Counted hash probes for 32,768-token miss must be <= 2 * N ({max_allowed_probes}), got {}",
        result.hash_probes
    );
    assert!(
        result.fork_snapshot_calls <= MAX_FORK_SNAPSHOT_CALLS_PER_LOOKUP,
        "fork_snapshot must be called at most once per lookup, got {}",
        result.fork_snapshot_calls
    );
    assert_eq!(
        result.fork_snapshot_calls, 0,
        "On a complete prefix miss, fork_snapshot must be called 0 times"
    );

    Ok(())
}

#[test]
fn test_l153_linear_prefix_lookup_deepest_node_single_fork_and_anchor_binary_search()
-> Result<(), String> {
    let _guard = TEST_LOCK
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?;
    let mut cache = RadixKvCache::new();
    let digest = AdapterSetDigest::EMPTY;

    let full_query: Vec<u32> = (0..QUERY_TOKENS_LEN)
        .map(|i| u32::try_from(i + 10).map_err(|e| e.to_string()))
        .collect::<Result<Vec<u32>, String>>()?;

    let short_prefix = full_query
        .get(..SEED_PREFIX_TOKENS_SHORT)
        .ok_or_else(|| "short slice out of bounds".to_owned())?
        .to_vec();
    let deep_prefix = full_query
        .get(..SEED_PREFIX_TOKENS_DEEP)
        .ok_or_else(|| "deep slice out of bounds".to_owned())?
        .to_vec();

    let state_short = build_tiny_session_state(short_prefix.clone())?;
    let state_deep = build_tiny_session_state(deep_prefix.clone())?;
    let (_h1, _l1) = cache.insert_snapshot(&short_prefix, digest, state_short, vec![1.0_f32; 8]);
    let (_h2, _l2) = cache.insert_snapshot(&deep_prefix, digest, state_deep, vec![2.0_f32; 8]);

    let hashes_none = compute_rolling_prefix_hashes(&full_query);
    let hashes_adapter =
        compute_rolling_prefix_hashes_with_adapter(&full_query, AdapterIdentity::None);
    assert_eq!(hashes_none, hashes_adapter);

    cache.reset_lookup_counters();
    let result = cache.lookup_longest_prefix_linear(&full_query, digest, RADIX_BLOCK_TOKENS);
    assert_eq!(result.matched_len, SEED_PREFIX_TOKENS_DEEP);
    assert!(result.forked.is_some());
    assert_eq!(
        result.fork_snapshot_calls, 1,
        "fork_snapshot must be called exactly once at the deepest usable radix node"
    );
    let max_query_probes =
        u64::try_from(QUERY_TOKENS_LEN.saturating_mul(MAX_PROBES_PER_TOKEN_FACTOR))
            .map_err(|e| e.to_string())?;
    assert!(
        result.hash_probes <= max_query_probes,
        "Linear lookup probes {} exceeded 2 * N ({max_query_probes})",
        result.hash_probes
    );

    // Verify binary search over sorted anchor positions on the pinned path
    let sorted_anchors: [(usize, u32); 5] = [(32, 1), (64, 2), (128, 3), (192, 4), (256, 5)];
    let idx_exact =
        select_deepest_anchor_binary_search(&sorted_anchors, 128, ANCHOR_MIN_REUSED, |a| a.0);
    assert_eq!(idx_exact, Some(2));
    let idx_between =
        select_deepest_anchor_binary_search(&sorted_anchors, 180, ANCHOR_MIN_REUSED, |a| a.0);
    assert_eq!(idx_between, Some(2));
    let idx_below_min =
        select_deepest_anchor_binary_search(&sorted_anchors, 24, ANCHOR_MIN_REUSED, |a| a.0);
    assert_eq!(idx_below_min, None);

    Ok(())
}
