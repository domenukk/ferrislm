//! Load-time transcoding of GGUF block types that have a decoder but no execution kernel.
//!
//! Every transcode is value-preserving: it changes the container, never a weight.
//! - `TQ1_0` and `TQ2_0` hold the same trits / 2-bit codes and the same `f16` scale as `PTQ1_0` and
//!   `Q2_0`, in another order. They are repacked into those compact formats.
//! - The `IQ1`, `IQ2` and `IQ3` codebooks only contain small integer multiples of a per-group step,
//!   so every weight is an exact 8-bit code on an affine grid with that step.
//!
//! Affine 8-bit costs far more RAM than the file does. [`GgufTranscode::resident_bytes`] is the single
//! source for that cost, so loaders can log it and admit it before allocating.

use flm_common::{Error, Result};
use flm_safetensors::GgufTensorType;

use crate::{
    bonsai_ternary::{
        PTQ1_0_BLOCK_BYTES, PTQ1_0_BLOCK_ELEMS, PTQ1_0_D_OFFSET, Q2_0_BLOCK_BYTES,
        Q2_0_BLOCK_ELEMS, Q2_0_QS_BYTES, quantize_ptq1_0_block,
    },
    gguf_blocks::dequantize_gguf_row,
};

/// Elements per `TQ1_0` / `TQ2_0` super-block.
const TQ_BLOCK_ELEMS: usize = 256;
/// Bytes of a little-endian `f16` block scale.
const SCALE_BYTES: usize = 2;
/// `Q2_0` blocks covering one `TQ2_0` super-block.
const Q2_0_BLOCKS_PER_TQ_BLOCK: usize = TQ_BLOCK_ELEMS.div_euclid(Q2_0_BLOCK_ELEMS);
/// Bytes of one interleaved `TQ2_0` plane.
const TQ2_0_PLANE_BYTES: usize = 32;
/// Two-bit codes stored in one byte.
const CODES_PER_BYTE: usize = 4;
/// Bits of one two-bit code.
const BITS_PER_CODE: usize = 2;
/// Mask of one two-bit code.
const CODE_MASK: u8 = 0b11;
/// Densely packed bytes holding the run of weights at one bit position of a plane.
const TQ2_0_RUN_BYTES: usize = TQ2_0_PLANE_BYTES.div_euclid(CODES_PER_BYTE);
/// Unit scale as little-endian `f16`, so a decoded block yields its bare codes.
const F16_ONE_LE: [u8; SCALE_BYTES] = [0x00, 0x3C];
/// Host bytes of quantization parameters per `Affine8` group: `f32` and `f16` scale and bias.
const AFFINE8_GROUP_PARAM_BYTES: usize = 2 * (size_of::<f32>() + size_of::<u16>());
/// `Affine8` group width of formats with one scale per 32 weights.
const GROUP_32: usize = 32;
/// `Affine8` group width of formats with one scale per 16 weights.
const GROUP_16: usize = 16;

/// Byte offset of the `f16` scale in a `TQ1_0` block.
pub const TQ1_0_SCALE_OFFSET: usize = 52;
/// Byte offset of the `f16` scale in a `TQ2_0` block.
pub const TQ2_0_SCALE_OFFSET: usize = 64;
/// Bytes of a `TQ1_0` block.
const TQ1_0_BLOCK_BYTES: usize = TQ1_0_SCALE_OFFSET + SCALE_BYTES;
/// Bytes of a `TQ2_0` block.
const TQ2_0_BLOCK_BYTES: usize = TQ2_0_SCALE_OFFSET + SCALE_BYTES;

/// How a kernel-less GGUF block type is represented after loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufTranscode {
    /// Repacked into another compact GGUF block type with identical decoded values.
    Repack(GgufTensorType),
    /// Expanded to one 8-bit code per weight plus an affine scale and bias per `group` weights.
    Affine8 {
        /// Weights sharing one scale and bias.
        group: usize,
    },
}

impl GgufTranscode {
    /// The transcode required to execute `ggml_type`, or `None` if it needs none or has none.
    #[must_use]
    pub const fn for_type(ggml_type: GgufTensorType) -> Option<Self> {
        match ggml_type {
            GgufTensorType::Tq1_0 => Some(Self::Repack(GgufTensorType::Ptq1_0)),
            GgufTensorType::Tq2_0 => Some(Self::Repack(GgufTensorType::Q2_0)),
            GgufTensorType::Iq1S
            | GgufTensorType::Iq2Xxs
            | GgufTensorType::Iq3Xxs
            | GgufTensorType::Iq3S => Some(Self::Affine8 { group: GROUP_32 }),
            GgufTensorType::Iq1M | GgufTensorType::Iq2Xs | GgufTensorType::Iq2S => {
                Some(Self::Affine8 { group: GROUP_16 })
            }
            _ => None,
        }
    }

    /// Host RAM the transcoded tensor of `numel` weights occupies.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `numel` is not a whole number of target blocks.
    pub fn resident_bytes(self, numel: usize) -> Result<usize> {
        match self {
            Self::Repack(target) => target.byte_len_for_numel(numel),
            Self::Affine8 { group } => numel
                .div_ceil(group)
                .checked_mul(AFFINE8_GROUP_PARAM_BYTES)
                .and_then(|params| params.checked_add(numel))
                .ok_or_else(|| {
                    Error::Tensor(format!("transcoded size overflow for {numel} weights"))
                }),
        }
    }
}

/// Repacks `TQ1_0` or `TQ2_0` blocks into the [`GgufTranscode::Repack`] target type.
///
/// The scale bits are copied verbatim and the codes are exact, so the result decodes to the same
/// `f32` bits as the source.
///
/// # Errors
/// Returns [`Error::Tensor`] for any other type or if `raw` is not a whole number of blocks.
pub fn repack_ternary_gguf(
    ggml_type: GgufTensorType,
    raw: &[u8],
) -> Result<(GgufTensorType, Vec<u8>)> {
    let (_, _, block_bytes) = ggml_type.block_traits();
    if !raw.len().is_multiple_of(block_bytes) {
        return Err(Error::Tensor(format!(
            "{ggml_type:?} payload of {} bytes is not a multiple of {block_bytes}",
            raw.len()
        )));
    }
    match ggml_type {
        GgufTensorType::Tq1_0 => Ok((GgufTensorType::Ptq1_0, repack_tq1_0(raw)?)),
        GgufTensorType::Tq2_0 => Ok((GgufTensorType::Q2_0, repack_tq2_0(raw))),
        other => Err(Error::Tensor(format!(
            "{other:?} cannot be repacked into a compact ternary type"
        ))),
    }
}

fn repack_tq1_0(raw: &[u8]) -> Result<Vec<u8>> {
    let mut out =
        Vec::with_capacity(raw.len().div_ceil(TQ1_0_BLOCK_BYTES) * PTQ1_0_BLOCK_BYTES * 2);
    let mut trits = [0.0_f32; TQ_BLOCK_ELEMS];
    for block in raw.as_chunks::<TQ1_0_BLOCK_BYTES>().0 {
        // Decoding with a unit scale yields the bare trits, which the PTQ1_0 encoder maps back exactly.
        let mut unit_block = *block;
        let (_, unit_scale) = unit_block.split_at_mut(TQ1_0_SCALE_OFFSET);
        unit_scale.copy_from_slice(&F16_ONE_LE);
        dequantize_gguf_row(GgufTensorType::Tq1_0, &unit_block, &mut trits)?;
        let (_, scale) = block.split_at(TQ1_0_SCALE_OFFSET);
        for part in trits.as_chunks::<PTQ1_0_BLOCK_ELEMS>().0 {
            let packed = quantize_ptq1_0_block(part);
            let (codes, _) = packed.split_at(PTQ1_0_D_OFFSET);
            out.extend_from_slice(codes);
            out.extend_from_slice(scale);
        }
    }
    Ok(out)
}

fn repack_tq2_0(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len().div_ceil(TQ2_0_BLOCK_BYTES);
    let mut out = Vec::with_capacity(blocks * Q2_0_BLOCK_BYTES * Q2_0_BLOCKS_PER_TQ_BLOCK);
    for block in raw.as_chunks::<TQ2_0_BLOCK_BYTES>().0 {
        let (planes, scale) = block.split_at(TQ2_0_SCALE_OFFSET);
        // `TQ2_0` spreads consecutive weights over 32 bytes at one bit position; `Q2_0` packs four
        // consecutive weights into each byte.
        let mut dense = [0_u8; TQ2_0_SCALE_OFFSET];
        let runs = planes
            .as_chunks::<TQ2_0_PLANE_BYTES>()
            .0
            .iter()
            .flat_map(|plane| (0..CODES_PER_BYTE).map(move |pos| (plane, pos * BITS_PER_CODE)));
        for (dst, (plane, shift)) in dense
            .as_chunks_mut::<TQ2_0_RUN_BYTES>()
            .0
            .iter_mut()
            .zip(runs)
        {
            for (byte, sources) in dst.iter_mut().zip(plane.as_chunks::<CODES_PER_BYTE>().0) {
                for (slot, source) in sources.iter().enumerate() {
                    *byte |= ((source >> shift) & CODE_MASK) << (slot * BITS_PER_CODE);
                }
            }
        }
        for codes in dense.as_chunks::<Q2_0_QS_BYTES>().0 {
            out.extend_from_slice(scale);
            out.extend_from_slice(codes);
        }
    }
    out
}
