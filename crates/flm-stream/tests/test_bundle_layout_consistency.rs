// verification-level: V5
//! Cross-check the documented 8B bundle constants against the derived layout.
//!
//! `flm_stream` exports the packed byte geometry of one 8B expert bundle as constants;
//! the decode graph derives the same geometry for arbitrary models via
//! [`ExpertBundleLayout`]. If the two ever disagree, streamed experts are read from the
//! wrong byte ranges and the residual stream fills with NaN.
#![cfg(test)]

use flm_common::{ExpertBundleLayout, QuantScheme};
use flm_stream::{
    BUNDLE_BYTES, EXPERT_DOWN_B_OFFSET_BYTES, EXPERT_DOWN_S_OFFSET_BYTES,
    EXPERT_DOWN_W_OFFSET_WORDS, EXPERT_GATE_B_OFFSET_BYTES, EXPERT_GATE_S_OFFSET_BYTES,
    EXPERT_GATE_W_OFFSET_WORDS, EXPERT_UP_B_OFFSET_BYTES, EXPERT_UP_S_OFFSET_BYTES,
    EXPERT_UP_W_OFFSET_WORDS,
};

/// Group size of the affine 4-bit quantisation used by the 8B checkpoint.
const GROUP_SIZE: usize = 64;
/// Hidden size of the 8B Bailing `MoE` checkpoint.
const EDGE0_8B_HIDDEN: usize = 1536;
/// Routed-expert intermediate size of the 8B checkpoint.
const EDGE0_8B_INTERMEDIATE: usize = 512;

#[test]
fn derived_layout_matches_exported_8b_constants() {
    let derived = ExpertBundleLayout::new(
        QuantScheme::Affine4Bit {
            group_size: GROUP_SIZE,
        },
        EDGE0_8B_HIDDEN,
        EDGE0_8B_INTERMEDIATE,
    )
    .expect("affine 4-bit expert geometry is supported");

    assert_eq!(derived.up_w_offset_words, EXPERT_UP_W_OFFSET_WORDS);
    assert_eq!(derived.up_s_offset_bytes, EXPERT_UP_S_OFFSET_BYTES);
    assert_eq!(derived.up_b_offset_bytes, EXPERT_UP_B_OFFSET_BYTES);
    assert_eq!(derived.gate_w_offset_words, EXPERT_GATE_W_OFFSET_WORDS);
    assert_eq!(derived.gate_s_offset_bytes, EXPERT_GATE_S_OFFSET_BYTES);
    assert_eq!(derived.gate_b_offset_bytes, EXPERT_GATE_B_OFFSET_BYTES);
    assert_eq!(derived.down_w_offset_words, EXPERT_DOWN_W_OFFSET_WORDS);
    assert_eq!(derived.down_s_offset_bytes, EXPERT_DOWN_S_OFFSET_BYTES);
    assert_eq!(derived.down_b_offset_bytes, EXPERT_DOWN_B_OFFSET_BYTES);
    assert_eq!(usize::try_from(derived.total_bytes), Ok(BUNDLE_BYTES));
}
