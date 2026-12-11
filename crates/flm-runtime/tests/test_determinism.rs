// verification-level: V5
//!
//!
//! test
#![cfg(test)]
use flm_runtime::prefix_cache::PrefixHash;

#[test]
fn test_determinism_prefix_hash() {
    let seq1 = vec![1, 2, 3];
    let seq2 = vec![1, 2, 3];
    let seq3 = vec![1, 2, 4];

    let h1 = PrefixHash::from_tokens(&seq1);
    let h2 = PrefixHash::from_tokens(&seq2);
    let h3 = PrefixHash::from_tokens(&seq3);

    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
}
