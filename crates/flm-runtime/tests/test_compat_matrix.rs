// verification-level: V5
//!
//!
//! test compat matrix
#![cfg(test)]
use flm_common::cache::PrefixCompatibilityKey;

#[test]
fn test_compat_matrix_multi_axes() {
    // Basic test
    let base = PrefixCompatibilityKey {
        checkpoint_id: "chk-123".to_owned(),
        config_revision: "rev-456".to_owned(),
        active_lora_map: std::collections::BTreeMap::new(),
        quant_struct: "q4_0".to_owned(),
        dtype_sizes: std::collections::BTreeMap::new(),
        shader_revision_hash: "sha256-abcd".to_owned(),
    };

    assert!(base.validate(&base).is_ok());
}
