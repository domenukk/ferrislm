// verification-level: V1
//! test
#![cfg(test)]
use std::fs;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::cache::PrefixCompatibilityKey;
use flm_runtime::prefix_cache::io;
use tempfile::tempdir;

#[test]
fn test_fuzz_safetensors_parser_rejection() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("fuzz.flmprefix");
    let mut rng = RomuDuoJrRand::with_seed(12345);

    let key = PrefixCompatibilityKey {
        checkpoint_id: "test".into(),
        config_revision: "test".into(),
        active_lora_map: std::collections::BTreeMap::default(),
        quant_struct: "test".into(),
        dtype_sizes: std::collections::BTreeMap::default(),
        shader_revision_hash: "test".into(),
    };

    for _ in 0..100 {
        let length = usize::try_from(rng.next() % 20000 + 8).unwrap_or(8); // at least 8 bytes for len prefix
        let mut buffer = vec![0u8; length];
        for b in &mut buffer {
            *b = (rng.next() & 0xFF) as u8;
        }

        fs::write(&path, &buffer).unwrap();

        let result = io::load_prefix_std(&path, &key);
        // It must NOT panic!
        assert!(result.is_err(), "Must be error");
        let err_msg = result.unwrap_err().to_string();

        // Assert that the rejected byte offset/error correlates
        let is_valid_err = err_msg.contains("header length")
            || err_msg.contains("Header length")
            || err_msg.contains("Header extends beyond file")
            || err_msg.contains("Failed to parse safetensors header")
            || err_msg.contains("Header JSON is not an object")
            || err_msg.contains("Missing __metadata__")
            || err_msg.contains("length overflows usize")
            || err_msg.contains("Failed to read");
        assert!(is_valid_err, "Unexpected error: {err_msg}");
    }
}
