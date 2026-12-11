//! Byte layout of a single streamed `MoE` expert bundle (`docs/design/multi_arch.md` §14.8, §14.9).
//!
//! A streamed expert is paged into one slot of the GPU slot-pool arena as nine
//! contiguous tensors in *up-first* order, matching the host-side packing done by
//! `flm_stream::ExpertStore::bundle_view`:
//!
//! `[up_w, up_s, up_b, gate_w, gate_s, gate_b, down_w, down_s, down_b]`
//!
//! The gather kernels address those tensors through push-constant offsets relative
//! to the start of the slot. Those offsets depend on `hidden_size`,
//! `intermediate_size` and the quantisation scheme, so they must be derived from the
//! model specification rather than hard-coded for one checkpoint.

use serde::{Deserialize, Serialize};

use super::{QuantScheme, WeightPart};
use crate::Error;

/// Bytes in one 32-bit word, the addressing unit of the packed-weight bindings.
const BYTES_PER_WORD: usize = 4;
/// Quantization group size addressed by the streamed 4-bit slot-pool gather kernels (`64`).
const STREAMED_EXPERT_BUNDLE_GROUP_SIZE: usize = 64;
/// Quantization group size addressed by the streamed `MXFP4` slot-pool gather kernels (`32`).
const STREAMED_MXFP4_GROUP_SIZE: usize = 32;

impl QuantScheme {
    /// Byte length of a single row of one [`WeightPart`] for the given `in_features`.
    ///
    /// The sum over [`QuantScheme::parts`] equals [`QuantScheme::row_bytes`].
    #[must_use]
    pub const fn part_row_bytes(&self, part: WeightPart, in_features: usize) -> usize {
        match self {
            Self::Plain { dtype } => match part {
                WeightPart::Weight => in_features.saturating_mul(dtype.size_bytes()),
                WeightPart::Scales | WeightPart::Biases | WeightPart::GIdx => 0,
            },
            Self::Affine4Bit { group_size } | Self::Awq4 { group_size } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                match part {
                    WeightPart::Weight => in_features.div_ceil(2),
                    WeightPart::Scales | WeightPart::Biases => {
                        in_features.div_ceil(gs).saturating_mul(2)
                    }
                    WeightPart::GIdx => 0,
                }
            }
            Self::Affine8Bit { group_size } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                match part {
                    WeightPart::Weight => in_features,
                    WeightPart::Scales | WeightPart::Biases => {
                        in_features.div_ceil(gs).saturating_mul(2)
                    }
                    WeightPart::GIdx => 0,
                }
            }
            Self::Mxfp4 => match part {
                WeightPart::Weight => in_features.div_ceil(2),
                WeightPart::Scales => in_features.div_ceil(32),
                WeightPart::Biases | WeightPart::GIdx => 0,
            },
            Self::Fp8E4m3 { block_size } => {
                let bs = if *block_size == 0 { 1 } else { *block_size };
                match part {
                    WeightPart::Weight => in_features,
                    WeightPart::Scales => in_features.div_ceil(bs).saturating_mul(4),
                    WeightPart::Biases | WeightPart::GIdx => 0,
                }
            }
            Self::Gptq4 {
                group_size,
                act_order,
            } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                match part {
                    WeightPart::Weight => in_features.div_ceil(2),
                    WeightPart::Scales | WeightPart::Biases => {
                        in_features.div_ceil(gs).saturating_mul(2)
                    }
                    WeightPart::GIdx => {
                        if *act_order {
                            in_features.saturating_mul(BYTES_PER_WORD)
                        } else {
                            0
                        }
                    }
                }
            }
            Self::Q4K
            | Self::Iq4Nl
            | Self::Q6K
            | Self::Q5K
            | Self::Q3K
            | Self::Q2K
            | Self::Iq4Xs => match part {
                WeightPart::Weight => self.row_bytes(in_features),
                WeightPart::Scales | WeightPart::Biases | WeightPart::GIdx => 0,
            },
        }
    }
}

/// Byte and word offsets of every tensor inside one packed expert bundle.
///
/// All offsets are relative to the first byte of the owning slot. `*_offset_words`
/// fields address the `array<u32>` weight bindings; `*_offset_bytes` fields address
/// the `f16` scale and bias bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleLayout {
    /// Word offset of the up-projection packed weights.
    pub up_w_offset_words: u32,
    /// Byte offset of the up-projection scales.
    pub up_s_offset_bytes: u32,
    /// Byte offset of the up-projection biases.
    pub up_b_offset_bytes: u32,
    /// Word offset of the gate-projection packed weights.
    pub gate_w_offset_words: u32,
    /// Byte offset of the gate-projection scales.
    pub gate_s_offset_bytes: u32,
    /// Byte offset of the gate-projection biases.
    pub gate_b_offset_bytes: u32,
    /// Word offset of the down-projection packed weights.
    pub down_w_offset_words: u32,
    /// Byte offset of the down-projection scales.
    pub down_s_offset_bytes: u32,
    /// Byte offset of the down-projection biases.
    pub down_b_offset_bytes: u32,
    /// Total bundle length in bytes.
    pub total_bytes: u32,
}

/// Byte lengths of the three tensors of one projection within a bundle.
#[derive(Debug, Clone, Copy)]
struct ProjectionBytes {
    weights: usize,
    scales: usize,
    biases: usize,
}

impl ProjectionBytes {
    /// Byte lengths for a projection of shape `[out_features, in_features]`.
    fn new(quant: QuantScheme, out_features: usize, in_features: usize) -> Self {
        let per_part =
            |part: WeightPart| out_features.saturating_mul(quant.part_row_bytes(part, in_features));
        let raw_scales = per_part(WeightPart::Scales);
        let scales = if matches!(quant, QuantScheme::Mxfp4) {
            raw_scales.next_multiple_of(BYTES_PER_WORD)
        } else {
            raw_scales
        };
        Self {
            weights: per_part(WeightPart::Weight),
            scales,
            biases: per_part(WeightPart::Biases),
        }
    }

    const fn total(self) -> usize {
        self.weights
            .saturating_add(self.scales)
            .saturating_add(self.biases)
    }
}

impl ExpertBundleLayout {
    /// Derive the bundle layout for a `MoE` expert of the given geometry.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `quant` is neither an affine 4-bit (`group_size = 64`) nor
    /// `MXFP4` (`group_size = 32`) scheme, if any tensor is empty, or if a packed-weight tensor
    /// is not 32-bit-word aligned.
    pub fn new(
        quant: QuantScheme,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, Error> {
        match quant {
            QuantScheme::Affine4Bit { group_size } | QuantScheme::Awq4 { group_size }
                if group_size == STREAMED_EXPERT_BUNDLE_GROUP_SIZE => {}
            QuantScheme::Mxfp4 => {
                if hidden_size == 0
                    || intermediate_size == 0
                    || !hidden_size.is_multiple_of(STREAMED_MXFP4_GROUP_SIZE)
                    || !intermediate_size.is_multiple_of(STREAMED_MXFP4_GROUP_SIZE)
                {
                    return Err(Error::Config(format!(
                        "streamed MXFP4 expert bundles require non-zero hidden_size ({hidden_size}) and intermediate_size ({intermediate_size}) divisible by {STREAMED_MXFP4_GROUP_SIZE}"
                    )));
                }
            }
            other => {
                return Err(Error::Config(format!(
                    "streamed expert bundles require 4-bit affine (group_size={STREAMED_EXPERT_BUNDLE_GROUP_SIZE}) or Mxfp4 quantization, got {other:?}"
                )));
            }
        }

        // Gate and up share the shape [intermediate_size, hidden_size]; down is its transpose.
        let gate_up = ProjectionBytes::new(quant, intermediate_size, hidden_size);
        let down = ProjectionBytes::new(quant, hidden_size, intermediate_size);
        if gate_up.total() == 0 || down.total() == 0 {
            return Err(Error::Config(format!(
                "degenerate expert bundle geometry: hidden_size={hidden_size}, intermediate_size={intermediate_size}"
            )));
        }

        let up_s = gate_up.weights;
        let up_b = up_s.saturating_add(gate_up.scales);
        let gate_w = gate_up.total();
        let gate_s = gate_w.saturating_add(gate_up.weights);
        let gate_b = gate_s.saturating_add(gate_up.scales);
        let down_w = gate_w.saturating_add(gate_up.total());
        let down_s = down_w.saturating_add(down.weights);
        let down_b = down_s.saturating_add(down.scales);
        let total = down_b.saturating_add(down.biases);

        Ok(Self {
            up_w_offset_words: to_words(0, "up_proj.weight")?,
            up_s_offset_bytes: to_u32(up_s, "up_proj.scales")?,
            up_b_offset_bytes: to_u32(up_b, "up_proj.biases")?,
            gate_w_offset_words: to_words(gate_w, "gate_proj.weight")?,
            gate_s_offset_bytes: to_u32(gate_s, "gate_proj.scales")?,
            gate_b_offset_bytes: to_u32(gate_b, "gate_proj.biases")?,
            down_w_offset_words: to_words(down_w, "down_proj.weight")?,
            down_s_offset_bytes: to_u32(down_s, "down_proj.scales")?,
            down_b_offset_bytes: to_u32(down_b, "down_proj.biases")?,
            total_bytes: to_u32(total, "bundle")?,
        })
    }
}

/// Convert a byte offset to a 32-bit word offset, rejecting misaligned tensors.
fn to_words(offset_bytes: usize, tensor: &str) -> Result<u32, Error> {
    if !offset_bytes.is_multiple_of(BYTES_PER_WORD) {
        return Err(Error::Config(format!(
            "expert bundle tensor {tensor} starts at byte {offset_bytes}, which is not {BYTES_PER_WORD}-byte aligned"
        )));
    }
    to_u32(offset_bytes.div_euclid(BYTES_PER_WORD), tensor)
}

/// Narrow a bundle offset to the `u32` width used by shader push constants.
fn to_u32(value: usize, tensor: &str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|err| {
        Error::Config(format!(
            "expert bundle offset for {tensor} exceeds u32 range: {err}"
        ))
    })
}
