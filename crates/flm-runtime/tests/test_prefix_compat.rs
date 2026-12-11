// verification-level: V5
//!
//!
//! test
#![cfg(test)]
use flm_common::cache::{PrefixCompatibilityKey, PrefixKeyError};

#[test]
fn test_prefix_compat_single_field_mismatch() {
    let mut dtype_sizes = std::collections::BTreeMap::new();
    dtype_sizes.insert("f32".to_owned(), 4);

    let base = PrefixCompatibilityKey {
        checkpoint_id: "chk-123".to_owned(),
        config_revision: "rev-456".to_owned(),
        active_lora_map: std::collections::BTreeMap::new(),
        quant_struct: "q4_0".to_owned(),
        dtype_sizes,
        shader_revision_hash: "sha256-abcd".to_owned(),
    };

    let mut keys = vec![];

    let mut m1 = base.clone();
    m1.checkpoint_id = "chk-999".to_owned();
    keys.push(m1);

    let mut m2 = base.clone();
    m2.config_revision = "rev-999".to_owned();
    keys.push(m2);

    let mut m3 = base.clone();
    m3.active_lora_map
        .insert("lora-a".to_owned(), "v1".to_owned());
    keys.push(m3);

    let mut m4 = base.clone();
    m4.quant_struct = "q8_0".to_owned();
    keys.push(m4);

    let mut m5 = base.clone();
    m5.dtype_sizes.insert("f16".to_owned(), 2);
    keys.push(m5);

    let mut m6 = base.clone();
    m6.shader_revision_hash = "sha256-beef".to_owned();
    keys.push(m6);

    for (i, m) in keys.iter().enumerate() {
        let result = base.validate(m);
        assert!(
            matches!(result, Err(PrefixKeyError::Mismatch { .. })),
            "Mismatch un-detected for key: {i}"
        );
    }
}
