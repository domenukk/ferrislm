// verification-level: V5
//! Regression tests for the streamed `MoE` expert bundle byte layout (`docs/design/multi_arch.md` §14.8).
//!
//! The gather kernels address the nine tensors of a paged expert through push-constant
//! offsets. Those offsets are a function of `hidden_size`, `intermediate_size` and the
//! quantisation scheme; pinning them to a single checkpoint's geometry silently
//! corrupts every other model, so these tests assert they actually vary.
#![cfg(test)]

use flm_common::{Error, ExpertBundleLayout, QuantScheme};

/// Group size of the affine 4-bit quantisation used by every shipped checkpoint.
const GROUP_SIZE: usize = 64;

/// Hidden size of the 8B Bailing `MoE` checkpoint.
const EDGE0_8B_HIDDEN: usize = 1536;
/// Hidden size of the 35B Qwen3.5 `MoE` checkpoint.
const EDGE0_35B_HIDDEN: usize = 2048;
/// Routed-expert intermediate size, identical in both shipped checkpoints.
const EXPERT_INTERMEDIATE: usize = 512;

/// Packed bundle length of one 8B expert, as produced by `flm_stream::ExpertStore`.
const EDGE0_8B_BUNDLE_BYTES: u32 = 1_327_104;
/// Packed bundle length of one 35B expert.
const EDGE0_35B_BUNDLE_BYTES: u32 = 1_769_472;

/// Bytes in one 32-bit word, the addressing unit of the packed-weight bindings.
const BYTES_PER_WORD: u32 = 4;

const fn affine4() -> QuantScheme {
    QuantScheme::Affine4Bit {
        group_size: GROUP_SIZE,
    }
}

fn layout(hidden: usize) -> Result<ExpertBundleLayout, Error> {
    ExpertBundleLayout::new(affine4(), hidden, EXPERT_INTERMEDIATE)
}

#[test]
fn layout_matches_packed_up_first_order_for_8b_geometry() -> Result<(), Error> {
    let l = layout(EDGE0_8B_HIDDEN)?;
    assert_eq!(l.up_w_offset_words, 0);
    assert_eq!(l.up_s_offset_bytes, 393_216);
    assert_eq!(l.up_b_offset_bytes, 417_792);
    assert_eq!(l.gate_w_offset_words, 110_592);
    assert_eq!(l.gate_s_offset_bytes, 835_584);
    assert_eq!(l.gate_b_offset_bytes, 860_160);
    assert_eq!(l.down_w_offset_words, 221_184);
    assert_eq!(l.down_s_offset_bytes, 1_277_952);
    assert_eq!(l.down_b_offset_bytes, 1_302_528);
    assert_eq!(l.total_bytes, EDGE0_8B_BUNDLE_BYTES);
    Ok(())
}

#[test]
fn layout_tracks_hidden_size_for_35b_geometry() -> Result<(), Error> {
    let l = layout(EDGE0_35B_HIDDEN)?;
    assert_eq!(l.up_w_offset_words, 0);
    assert_eq!(l.up_s_offset_bytes, 524_288);
    assert_eq!(l.up_b_offset_bytes, 557_056);
    assert_eq!(l.gate_w_offset_words, 147_456);
    assert_eq!(l.gate_s_offset_bytes, 1_114_112);
    assert_eq!(l.gate_b_offset_bytes, 1_146_880);
    assert_eq!(l.down_w_offset_words, 294_912);
    assert_eq!(l.down_s_offset_bytes, 1_703_936);
    assert_eq!(l.down_b_offset_bytes, 1_736_704);
    assert_eq!(l.total_bytes, EDGE0_35B_BUNDLE_BYTES);
    Ok(())
}

#[test]
fn layout_differs_between_checkpoints() -> Result<(), Error> {
    assert_ne!(layout(EDGE0_8B_HIDDEN)?, layout(EDGE0_35B_HIDDEN)?);
    Ok(())
}

#[test]
fn offsets_are_contiguous_and_cover_the_whole_bundle() -> Result<(), Error> {
    for hidden in [EDGE0_8B_HIDDEN, EDGE0_35B_HIDDEN] {
        let l = layout(hidden)?;
        let boundaries = [
            l.up_w_offset_words * BYTES_PER_WORD,
            l.up_s_offset_bytes,
            l.up_b_offset_bytes,
            l.gate_w_offset_words * BYTES_PER_WORD,
            l.gate_s_offset_bytes,
            l.gate_b_offset_bytes,
            l.down_w_offset_words * BYTES_PER_WORD,
            l.down_s_offset_bytes,
            l.down_b_offset_bytes,
            l.total_bytes,
        ];
        for (lhs, rhs) in boundaries.iter().zip(boundaries.iter().skip(1)) {
            assert!(
                lhs < rhs,
                "non-monotonic bundle offsets for hidden={hidden}"
            );
        }
    }
    Ok(())
}

#[test]
fn unsupported_quantisation_schemes_are_rejected() {
    let plain = QuantScheme::Plain {
        dtype: flm_common::DType::F16,
    };
    assert!(
        ExpertBundleLayout::new(plain, EDGE0_8B_HIDDEN, EXPERT_INTERMEDIATE).is_err(),
        "plain (unquantised) experts cannot be addressed by the gather kernels"
    );
    let affine8 = QuantScheme::Affine8Bit {
        group_size: GROUP_SIZE,
    };
    assert!(
        ExpertBundleLayout::new(affine8, EDGE0_8B_HIDDEN, EXPERT_INTERMEDIATE).is_err(),
        "Affine8 experts cannot be packed into 4-bit streamed SlotPool bundles"
    );
    let wrong_group = QuantScheme::Affine4Bit { group_size: 32 };
    assert!(
        ExpertBundleLayout::new(wrong_group, EDGE0_8B_HIDDEN, EXPERT_INTERMEDIATE).is_err(),
        "non-64 group_size cannot be addressed by 64-element streamed gather kernels"
    );
}
