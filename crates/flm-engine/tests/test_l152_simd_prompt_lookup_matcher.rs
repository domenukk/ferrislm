// verification-level: V2
//! Integration tests for SIMD-accelerated prompt-lookup drafter n-gram index (`Track L152.C.3`).
#![cfg(test)]

use std::time::Instant;

use flm_engine::speculative::{Drafter, NgramFingerprintTable, PromptLookupDrafter};

fn generate_synthetic_32k_history() -> Vec<u32> {
    // Generate deterministic 32,768-token history with repeating patterns and variable tokens
    let mut history = Vec::with_capacity(32_768);
    for i in 0..32_768_u64 {
        if i.is_multiple_of(100) {
            // Periodic repeating n-gram anchors
            history.push(42);
            history.push(99);
            history.push(101);
            history.push(777);
        } else {
            // Pseudo-random pseudo-unique token IDs
            let shifted = i.wrapping_mul(6_364_136_223_846_793_005) >> 33;
            let pseudo_rand = match u32::try_from(shifted & 0xFFFF_FFFF).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            history.push(1000 + (pseudo_rand % 50_000));
        }
    }
    history.truncate(32_768);
    history
}

#[test]
fn test_simd_find_ngram_matches_parity_with_linear() {
    let history = generate_synthetic_32k_history();

    let test_needles: &[&[u32]] = &[
        &[42],
        &[42, 99],
        &[42, 99, 101],
        &[42, 99, 101, 777],
        &[99, 101, 777],
        &[12345], // absent
    ];

    for &needle in test_needles {
        // SIMD matcher
        let simd_matches = flm_simd::find_ngram_matches_u32(&history, needle);

        // Reference linear scan
        let mut linear_matches = Vec::new();
        if !needle.is_empty() && history.len() >= needle.len() {
            let max_start = history.len() - needle.len();
            for i in 0..=max_start {
                if let Some(sub) = history.get(i..i + needle.len())
                    && sub == needle
                {
                    linear_matches.push(i);
                }
            }
        }

        assert_eq!(
            simd_matches, linear_matches,
            "Mismatch for needle {needle:?}"
        );
    }
}

#[test]
fn test_ngram_fingerprint_table_lookup_accuracy_and_sub_5us_latency() {
    let history = generate_synthetic_32k_history();
    assert_eq!(history.len(), 32_768);

    let mut table = NgramFingerprintTable::default();
    table.build_from_tokens(&history);
    assert!(!table.is_empty());
    assert_eq!(table.len(), 32_766);

    let test_pattern = [42, 99, 101, 777];
    let search_limit = 32_000;

    // Linear reference
    let linear_match = history.get(..search_limit).and_then(|slice| {
        slice
            .windows(test_pattern.len())
            .rposition(|w| w == test_pattern)
    });

    // Accelerated index match
    let indexed_match = table.find_latest_match(&history, &test_pattern, search_limit);
    assert_eq!(indexed_match, linear_match);
    assert!(indexed_match.is_some());

    // Benchmark 1,000 lookups over 32k context to verify < 5us average latency
    let query_count = 1_000_u32;
    let start = Instant::now();
    for _ in 0..query_count {
        let res = table.find_latest_match(&history, &test_pattern, search_limit);
        assert!(res.is_some());
    }
    let elapsed = start.elapsed();
    let per_lookup_micros = elapsed.as_secs_f64() * 1_000_000.0 / f64::from(query_count);

    // Verify sub-5-microsecond latency (< 5.0 us)
    assert!(
        per_lookup_micros < 5.0,
        "Lookup latency {per_lookup_micros:.2} us exceeds 5.0 us target"
    );
}

#[test]
fn test_prompt_lookup_drafter_fingerprint_index_parity() {
    let history = generate_synthetic_32k_history();

    let mut drafter = PromptLookupDrafter::new(4, 1);
    let mut table = NgramFingerprintTable::default();
    table.build_from_tokens(&history);

    let draft_k = 5;

    // Test drafting at context length 5,000, 15,000, and 30,000
    for ctx_len in [5_000, 15_000, 30_000] {
        let test_ctx = &history[..ctx_len];
        let standard_draft = drafter.draft(test_ctx, draft_k);
        let accelerated_draft = drafter.draft_with_index(test_ctx, draft_k, &table);

        assert_eq!(
            accelerated_draft, standard_draft,
            "Draft parity mismatch at context length {ctx_len}"
        );
    }
}

#[test]
fn test_find_latest_match_with_scratch_reuse_and_short_needle_simd() {
    let history = generate_synthetic_32k_history();

    let mut table = NgramFingerprintTable::default();
    table.build_from_tokens(&history);

    let test_pattern = [42, 99, 101, 777];
    let search_limit = 32_000;
    let mut scratch = Vec::with_capacity(64);

    let normal_match =
        table.find_latest_match_with_scratch(&history, &test_pattern, search_limit, &mut scratch);
    assert!(normal_match.is_some());

    let short_match =
        table.find_latest_match_with_scratch(&history, &[42, 99], search_limit, &mut scratch);
    assert!(short_match.is_some());

    table.clear();
    let cleared_match =
        table.find_latest_match_with_scratch(&history, &test_pattern, search_limit, &mut scratch);
    assert!(cleared_match.is_none());
}
