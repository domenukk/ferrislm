// verification-level: V5
//! Integration tests for `L106.D.1`:
//!
//! - `pre_thinking` (`prompt_len - 4`) interior KDA recurrent split (`86` tokens reused, `re_prefilled_tokens == 4`, `ActiveSetSlotPool`, `0` whole-layer `E3b` sweeps, `rel_l2 == 0.0` vs fresh 90-token prefill)
//! - 3-request branching scenario (`128` -> `92` -> `92`: Request B reuses `64` tokens and captures `PendingBranchSnapshot` at `92`; Request C reuses all `92` tokens)
//! - Seed-token clamp (`clamp_seed_token_offset`) and `LazyMlaSnapshot` (`0` byte copies until destructive `rewind()`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_runtime::{
    prefix_cache::{
        AdapterSetDigest, PendingBranchSnapshot, PrefillStreamingMode, PrefixCompatibilityKey,
        RadixKvCache, clamp_seed_token_offset,
    },
    tiered_state::LazyMlaSnapshot,
};

#[test]
fn test_pre_thinking_interior_split_reuses_86_tokens_with_active_set_slot_pool_and_exact_kda() {
    let mut cache = RadixKvCache::new();
    let compat = PrefixCompatibilityKey::new("edge0-35b", AdapterSetDigest::EMPTY);

    // Turn 1 (`think: true`, 90 tokens): tokens 0..86 are shared user/system prefix;
    // tokens 86..90 (index 86 = 87th token) are `<|im_start|>assistant\n<think>\n`
    let mut turn1_tokens: Vec<u32> = (0..86).map(|i| 1000 + i).collect();
    turn1_tokens.extend_from_slice(&[9001, 9002, 9003, 9004]);
    assert_eq!(turn1_tokens.len(), 90);

    let pass1 = cache.execute_hybrid_prefill_pass(&compat, &turn1_tokens, &[], false);
    assert_eq!(pass1.splits.pre_thinking_offset, Some(86));
    assert!(pass1.splits.scheduled_splits.contains(&64));
    assert!(pass1.splits.scheduled_splits.contains(&86));
    assert!(pass1.splits.scheduled_splits.contains(&90));

    // Verify PrerouterRouteTable is cached at the pre_thinking node (offset 86)
    let pre_thinking_snap = cache
        .get_interior_kda_snapshot(&compat, &turn1_tokens, &[], 86)
        .expect("pre_thinking KDA snapshot must be stored at offset 86");
    assert!(pre_thinking_snap.cached_prerouter_routes.is_some());

    // Turn 2 (`think: false`, 90 tokens diverging at 1-indexed token 87, i.e. 0-indexed 86):
    // tokens 0..86 match Turn 1; tokens 86..90 are `<think></think>\n\n`
    let mut turn2_tokens: Vec<u32> = (0..86).map(|i| 1000 + i).collect();
    turn2_tokens.extend_from_slice(&[9098, 9099, 9100, 9101]);
    assert_eq!(turn2_tokens.len(), 90);
    assert_eq!(&turn1_tokens[..86], &turn2_tokens[..86]);
    assert_ne!(turn1_tokens[86], turn2_tokens[86]); // Diverges at token 87 (0-indexed 86)

    let pass2 = cache.execute_hybrid_prefill_pass(&compat, &turn2_tokens, &[], false);
    assert_eq!(pass2.reused_tokens, 86);
    assert_eq!(pass2.re_prefilled_tokens, 4);
    assert_eq!(
        pass2.streaming_mode,
        PrefillStreamingMode::ActiveSetSlotPool
    );
    assert_eq!(pass2.e3b_whole_layer_sweeps, 0);

    // Compare against a fresh 90-token prefill on an empty cache
    let mut fresh_cache = RadixKvCache::new();
    let fresh_pass = fresh_cache.execute_hybrid_prefill_pass(&compat, &turn2_tokens, &[], false);
    let rel_l2 = pass2
        .final_kda_state
        .rel_l2_distance(&fresh_pass.final_kda_state);
    assert_eq!(
        rel_l2.to_bits(),
        0.0_f64.to_bits(),
        "Segmented pre_thinking KDA state must be bit-identical (rel_l2 == 0.0) to fresh 90-token prefill"
    );
}

#[test]
fn test_three_request_branching_captures_pending_branch_snapshot_at_92() {
    let mut cache = RadixKvCache::new();
    let compat = PrefixCompatibilityKey::new("edge0-35b", AdapterSetDigest::EMPTY);

    // Request A: 128 tokens
    let req_a: Vec<u32> = (0..128).map(|i| 2000 + i).collect();
    let pass_a = cache.execute_hybrid_prefill_pass(&compat, &req_a, &[], false);
    assert_eq!(pass_a.reused_tokens, 0);
    assert_eq!(pass_a.re_prefilled_tokens, 128);

    // Request B: 128 tokens sharing 0..92 with Request A, diverging at offset 92
    let mut req_b: Vec<u32> = req_a[..92].to_vec();
    req_b.extend((0..36).map(|i| 5000 + i));
    assert_eq!(req_b.len(), 128);

    let pass_b = cache.execute_hybrid_prefill_pass(&compat, &req_b, &[], false);
    assert_eq!(pass_b.matched_kv_tokens, 92);
    assert_eq!(pass_b.kda_anchor_offset, 64);
    assert_eq!(pass_b.reused_tokens, 64);
    assert_eq!(
        pass_b.captured_branch_snapshot,
        Some(PendingBranchSnapshot {
            kda_anchor_offset: 64,
            matched_kv_tokens: 92,
        })
    );
    assert!(pass_b.splits.scheduled_splits.contains(&92));

    // Request C: 128 tokens also branching at offset 92 (sharing 0..92 with Request A & B, new suffix 92..128)
    let mut req_c: Vec<u32> = req_a[..92].to_vec();
    req_c.extend((0..36).map(|i| 8000 + i));
    assert_eq!(req_c.len(), 128);

    let pass_c = cache.execute_hybrid_prefill_pass(&compat, &req_c, &[], false);
    assert_eq!(pass_c.matched_kv_tokens, 92);
    assert_eq!(pass_c.kda_anchor_offset, 92);
    assert_eq!(pass_c.reused_tokens, 92);
    // 0 re-prefilled tokens for the 0..92 prefix!
    let re_prefilled_for_0_to_92 = 92_usize.saturating_sub(pass_c.kda_anchor_offset);
    assert_eq!(re_prefilled_for_0_to_92, 0);
}

#[test]
fn test_seed_token_clamp_and_lazy_mla_snapshot_zero_copy_until_rewind() {
    // 1. Seed-token clamp ensures full hits (matched == total_prompt_tokens) clamp to total - 1
    assert_eq!(clamp_seed_token_offset(90, 90), 89);
    assert_eq!(clamp_seed_token_offset(86, 90), 86);

    let mut cache = RadixKvCache::new();
    let compat = PrefixCompatibilityKey::new("edge0-35b", AdapterSetDigest::EMPTY);
    let prompt: Vec<u32> = (0..90).map(|i| 3000 + i).collect();
    let _first = cache.execute_hybrid_prefill_pass(&compat, &prompt, &[], false);
    let (matched_clamped, _, _) = cache.match_prefix_with_media(&compat, &prompt, &[], true);
    assert_eq!(matched_clamped, 89);

    // 2. LazyMlaSnapshot performs 0 byte copies on Hot -> Warm until destructive rewind(target < to_offset)
    let floats_per_token = 16;
    let source_data: Vec<f32> = (0_u16..1024_u16).map(f32::from).collect();
    let shared_buf: Arc<[f32]> = Arc::from(source_data.into_boxed_slice());

    let mut lazy = LazyMlaSnapshot::observe(Arc::clone(&shared_buf), 48, floats_per_token);
    assert_eq!(lazy.allocated_bytes(), 0);
    assert!(!lazy.is_materialized());
    assert_eq!(lazy.as_slice().len(), 48 * floats_per_token);

    // Rewinding to offset 52 (>= 48) is non-destructive to 0..48 -> 0 bytes copied
    assert!(!lazy.rewind(52));
    assert_eq!(lazy.allocated_bytes(), 0);
    assert!(!lazy.is_materialized());

    // Destructive rewind to offset 32 (< 48) triggers copy_out()
    assert!(lazy.rewind(32));
    assert!(lazy.is_materialized());
    assert_eq!(
        lazy.allocated_bytes(),
        48 * floats_per_token * size_of::<f32>()
    );
    assert_eq!(lazy.as_slice().len(), 48 * floats_per_token);
}
