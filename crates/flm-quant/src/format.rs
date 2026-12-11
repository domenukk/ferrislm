//! 4-bit affine quantization format constants, layout rules, and bit-manipulation primitives.

pub use crate::{
    layout::num_groups,
    plane_split::{
        Affine4BitPlaneSplitBundle, EDGE0_EXPERT_BUNDLE_BYTES,
        EDGE0_EXPERT_BUNDLE_BYTES as L1_SUBBUNDLE_TOTAL_BYTES, EDGE0_EXPERT_NUM_GROUPS,
        EDGE0_EXPERT_TOTAL_WEIGHTS, PLANE_SPLIT_GROUP_SIZE, PLANE0_NORMS_BIASES_BYTES,
        PLANE0_TOTAL_BYTES, PLANE1_EXTRA_SCALE_BYTES, PLANE1_TOTAL_BYTES, Plane0MsbBase,
        Plane1LsbDelta, PlaneSplitScheme, StreamMode as PlaneSplitStreamMode, reconstruct_u4_exact,
        reconstruct_u4_soft_miss,
    },
};

/// Number of bits per quantized weight value.
pub const BITS: usize = 4;

/// Default quantization group size (elements per scale and bias).
pub const GROUP_SIZE: usize = 64;

/// Number of 4-bit nibbles packed into a single 32-bit unsigned integer word.
pub const NIBBLES_PER_U32: usize = 8;

/// Mask for extracting a single 4-bit nibble.
pub const NIBBLE_MASK: u32 = 0x0F;

/// Number of bits per nibble.
pub const NIBBLE_BITS: usize = 4;

/// Number of 32-bit packed words per 64-element quantization group.
pub const WORDS_PER_GROUP: usize = GROUP_SIZE.div_ceil(NIBBLES_PER_U32); // 8

/// Extract a single 4-bit nibble (index 0..8) from a packed 32-bit word.
///
/// Convention: value `j` is stored at bit position `[4j, 4j + 4)`, LSB-first.
#[inline]
#[must_use]
pub const fn unpack_nibble(word: u32, nibble_idx: usize) -> u8 {
    let [b0, b1, b2, b3] = word.to_le_bytes();
    match nibble_idx {
        0 => b0 & 0x0F,
        1 => (b0 >> 4) & 0x0F,
        2 => b1 & 0x0F,
        3 => (b1 >> 4) & 0x0F,
        4 => b2 & 0x0F,
        5 => (b2 >> 4) & 0x0F,
        6 => b3 & 0x0F,
        7 => (b3 >> 4) & 0x0F,
        _ => 0,
    }
}

/// Unpack all 8 nibbles from a 32-bit packed word into an array, LSB-first.
#[inline]
#[must_use]
pub const fn unpack_u32_nibbles(word: u32) -> [u8; NIBBLES_PER_U32] {
    [
        (word & NIBBLE_MASK) as u8,
        ((word >> 4) & NIBBLE_MASK) as u8,
        ((word >> 8) & NIBBLE_MASK) as u8,
        ((word >> 12) & NIBBLE_MASK) as u8,
        ((word >> 16) & NIBBLE_MASK) as u8,
        ((word >> 20) & NIBBLE_MASK) as u8,
        ((word >> 24) & NIBBLE_MASK) as u8,
        ((word >> 28) & NIBBLE_MASK) as u8,
    ]
}

/// Unpack all 8 nibbles from a 32-bit packed word directly into `f32`, LSB-first.
///
/// Enables direct vector `u32 -> f32` conversion (`vcvtdq2ps`) without byte packing overhead.
#[inline]
#[must_use]
pub const fn unpack_u32_nibbles_f32(word: u32) -> [f32; NIBBLES_PER_U32] {
    [
        ((word & NIBBLE_MASK) as u8) as f32,
        (((word >> 4) & NIBBLE_MASK) as u8) as f32,
        (((word >> 8) & NIBBLE_MASK) as u8) as f32,
        (((word >> 12) & NIBBLE_MASK) as u8) as f32,
        (((word >> 16) & NIBBLE_MASK) as u8) as f32,
        (((word >> 20) & NIBBLE_MASK) as u8) as f32,
        (((word >> 24) & NIBBLE_MASK) as u8) as f32,
        (((word >> 28) & NIBBLE_MASK) as u8) as f32,
    ]
}

/// Pack 8 4-bit nibbles into a single 32-bit word, LSB-first.
#[inline]
#[must_use]
pub const fn pack_nibbles(nibbles: [u8; NIBBLES_PER_U32]) -> u32 {
    let [n0, n1, n2, n3, n4, n5, n6, n7] = nibbles;
    let mut word = (n0 & 0x0F) as u32;
    word |= ((n1 & 0x0F) as u32) << 4;
    word |= ((n2 & 0x0F) as u32) << 8;
    word |= ((n3 & 0x0F) as u32) << 12;
    word |= ((n4 & 0x0F) as u32) << 16;
    word |= ((n5 & 0x0F) as u32) << 20;
    word |= ((n6 & 0x0F) as u32) << 24;
    word |= ((n7 & 0x0F) as u32) << 28;
    word
}

/// Number of 8-bit unsigned bytes packed into a single 32-bit unsigned integer word (`Affine8`).
pub const BYTES_PER_U32: usize = 4;

/// Mask for extracting a single 8-bit byte from a packed `u32` word.
pub const BYTE_MASK: u32 = 0xFF;

/// Number of 32-bit packed words per 64-element `Affine8` quantization group (`64 / 4 = 16`).
pub const AFFINE8_WORDS_PER_GROUP: usize = GROUP_SIZE.div_ceil(BYTES_PER_U32); // 16

/// Calculate the number of packed 32-bit words per row for a given 4-bit input dimension.
#[inline]
#[must_use]
pub const fn packed_row_words(in_features: usize) -> usize {
    in_features.div_ceil(NIBBLES_PER_U32)
}

/// Calculate the number of packed 32-bit words per row for a given 8-bit (`Affine8`) input dimension.
#[inline]
#[must_use]
pub const fn packed_affine8_row_words(in_features: usize) -> usize {
    in_features.div_ceil(BYTES_PER_U32)
}

/// Pack 4 8-bit unsigned codes into a single 32-bit word, LSB-first (`u32::from_le_bytes`).
#[inline]
#[must_use]
pub const fn pack_bytes_u32(bytes: [u8; BYTES_PER_U32]) -> u32 {
    u32::from_le_bytes(bytes)
}

/// Unpack all 4 8-bit unsigned codes from a 32-bit packed word, LSB-first (`u32::to_le_bytes`).
#[inline]
#[must_use]
pub const fn unpack_u32_bytes(word: u32) -> [u8; BYTES_PER_U32] {
    word.to_le_bytes()
}

/// Unpack all 4 8-bit unsigned codes from a 32-bit packed word directly into `f32`, LSB-first.
#[inline]
#[must_use]
pub const fn unpack_u32_bytes_f32(word: u32) -> [f32; BYTES_PER_U32] {
    [
        ((word & BYTE_MASK) as u8) as f32,
        (((word >> 8) & BYTE_MASK) as u8) as f32,
        (((word >> 16) & BYTE_MASK) as u8) as f32,
        (((word >> 24) & BYTE_MASK) as u8) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nibble_pack_unpack() {
        let original: [u8; 8] = [0x0, 0x1, 0x2, 0x3, 0xA, 0xB, 0xC, 0xF];
        let packed = pack_nibbles(original);
        assert_eq!(packed, 0xFCBA_3210);

        let unpacked = unpack_u32_nibbles(packed);
        assert_eq!(original, unpacked);

        for (i, &expected) in original.iter().enumerate() {
            assert_eq!(unpack_nibble(packed, i), expected);
        }
        assert_eq!(unpack_nibble(packed, 8), 0);
    }

    #[test]
    fn test_byte_pack_unpack_affine8() {
        let original: [u8; 4] = [0x12, 0x34, 0xAB, 0xFF];
        let packed = pack_bytes_u32(original);
        assert_eq!(packed, 0xFFAB_3412);
        assert_eq!(unpack_u32_bytes(packed), original);
        assert_eq!(
            unpack_u32_bytes_f32(packed).map(f32::to_bits),
            [18.0_f32, 52.0_f32, 171.0_f32, 255.0_f32].map(f32::to_bits)
        );
        assert_eq!(packed_affine8_row_words(64), 16);
    }

    #[test]
    fn test_group_and_word_counts() {
        assert_eq!(num_groups(1536, 64), Ok(24));
        assert_eq!(num_groups(512, 64), Ok(8));
        assert_eq!(packed_row_words(1536), 192);
        assert_eq!(packed_row_words(512), 64);
    }
}
