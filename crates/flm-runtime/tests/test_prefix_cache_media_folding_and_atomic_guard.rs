// verification-level: V5
//! Integration tests for `L106.D.2`:
//!
//! - Media Content-Hash Trie Key Folding (`effective_key_tokens`) preventing false-positive `<|image_pad|>` hits
//! - Identical image SHA-256 digests hitting `100%` of the image span
//! - Atomic non-causal media boundary guard (`inside_atomic_media_item` / `rewind_atomic_media_offset`)
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_runtime::prefix_cache::{
    AdapterSetDigest, MEDIA_KEY_TAG, MediaTokenSpan, PrefixCompatibilityKey, RadixKvCache,
    effective_key_tokens, inside_atomic_media_item, rewind_atomic_media_offset,
};

#[test]
fn test_media_folding_distinct_sha256_misses_at_pos_1_and_identical_sha256_hits_full_span() {
    // Token sequence: [10, 32000 x 64, 20] (total 66 tokens; image span at pos = 1, len = 64)
    let mut tokens = Vec::with_capacity(66);
    tokens.push(10_u32);
    tokens.extend(std::iter::repeat_n(32000_u32, 64));
    tokens.push(20_u32);
    assert_eq!(tokens.len(), 66);

    let sha_image_a = [0xAA_u8; 32];
    let sha_image_b = [0xBB_u8; 32];

    let spans_a = [MediaTokenSpan::new(1, 64, sha_image_a)];
    let spans_b = [MediaTokenSpan::new(1, 64, sha_image_b)];

    let keys_a = effective_key_tokens(&tokens, &spans_a);
    let keys_b = effective_key_tokens(&tokens, &spans_b);

    // Outside media span (index 0 and index 65), keys equal raw token IDs
    assert_eq!(keys_a[0], 10);
    assert_eq!(keys_b[0], 10);
    assert_eq!(keys_a[65], 20);
    assert_eq!(keys_b[65], 20);

    // Inside media span (1..65), keys carry MEDIA_KEY_TAG in high 32 bits and differ at pos = 1
    assert_eq!(keys_a[1] >> 32, MEDIA_KEY_TAG);
    assert_eq!(keys_b[1] >> 32, MEDIA_KEY_TAG);
    assert_ne!(keys_a[1], keys_b[1]);

    // 1. Verify RadixKvCache misses at pos = 1 for distinct image SHA-256 digests (0 false positive cache hits)
    let mut cache = RadixKvCache::new();
    let compat = PrefixCompatibilityKey::new("edge0-35b-vl", AdapterSetDigest::EMPTY);
    let _pass_a = cache.execute_hybrid_prefill_pass(&compat, &tokens, &spans_a, false);

    let (matched_distinct, _, _) = cache.match_prefix_with_media(&compat, &tokens, &spans_b, false);
    assert_eq!(
        matched_distinct, 1,
        "Distinct image SHA-256 digests must miss at pos = 1 (matching only token 0 = 10)"
    );

    // 2. Verify identical image SHA-256 digests hit 100% of the image span (all 66 tokens)
    let (matched_identical, _, _) =
        cache.match_prefix_with_media(&compat, &tokens, &spans_a, false);
    assert_eq!(
        matched_identical, 66,
        "Identical image SHA-256 digests must hit 100% of the image span"
    );
}

#[test]
fn test_inside_atomic_media_item_rewinds_partial_match_to_span_pos() {
    let sha_image = [0xCC_u8; 32];
    let spans = [MediaTokenSpan::new(1, 64, sha_image)]; // covers 1..65

    // Boundary points 0, 1 (span.pos), and 65 (span.pos + span.len) are NOT strictly inside the atomic span
    assert!(inside_atomic_media_item(&spans, 0).is_none());
    assert!(inside_atomic_media_item(&spans, 1).is_none());
    assert!(inside_atomic_media_item(&spans, 65).is_none());

    // A match ending at pos + 32 (= 33) inside a 64-token image span is detected and rewound to pos (= 1)
    let mid_offset = 1 + 32;
    let hit_span = inside_atomic_media_item(&spans, mid_offset)
        .expect("pos + 32 must be detected as strictly inside the 64-token media span");
    assert_eq!(hit_span.pos, 1);
    assert_eq!(hit_span.len, 64);

    let rewound = rewind_atomic_media_offset(&spans, mid_offset);
    assert_eq!(
        rewound, 1,
        "Match ending at pos + 32 inside a 64-token image span must rewind restored_offset to pos (1)"
    );
}
