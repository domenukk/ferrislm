//! Byte classification and scanning primitives for the pre-tokenizer.
//!
//! Three operations, each dispatched through [`SimdBackend`] and each
//! bit-identical to the [`scalar`] definition on every backend:
//!
//! - [`classify_block`] / [`boundary_mask`] / [`classify_and_boundaries`]: map a
//!   [`BLOCK_LEN`]-byte block to [`ByteClass`] lanes and mark where the class
//!   changes, which is where the ASCII fast path of a pre-tokenizer splits.
//! - [`find_first_in_set`]: `memchr`-style search for the first byte in a
//!   [`ByteSet`], used to skip text that cannot start an added token.
//! - [`ascii_only`]: whether a block can take the ASCII fast path at all.

#![forbid(unsafe_code)]

/// The byte classes and the scalar reference classification.
pub mod class;
/// Nibble lookup tables for byte classification.
pub mod nibble_lut;
/// Portable scalar backend.
pub mod scalar;
/// Byte sets for [`find_first_in_set`].
pub mod set;
/// Portable SIMD vector backend powered by [`wide`].
pub mod vector;

pub use class::ByteClass;
pub use set::ByteSet;

use crate::backend::{SimdBackend, active_backend};

/// Bytes per scan block: one 256-bit register, or two 128-bit ones.
pub const BLOCK_LEN: usize = 32;

impl SimdBackend {
    /// Classify every byte of `input` into `out`, on this backend.
    pub fn classify_block(self, input: &[u8; BLOCK_LEN], out: &mut [ByteClass; BLOCK_LEN]) {
        match self {
            Self::Scalar => scalar::classify_block(input, out),
            Self::Wide => vector::classify_block(input, out),
        }
    }

    /// Bit `i` is set iff `classes[i]` differs from its predecessor, `prev`
    /// standing in for the byte before the block; on this backend.
    #[must_use]
    pub fn boundary_mask(self, classes: &[ByteClass; BLOCK_LEN], prev: ByteClass) -> u32 {
        match self {
            Self::Scalar => scalar::boundary_mask(classes, prev),
            Self::Wide => vector::boundary_mask(classes, prev),
        }
    }

    /// [`Self::classify_block`] and [`Self::boundary_mask`] in one pass, which
    /// spares the vector backends a store/reload of the classes.
    #[must_use]
    pub fn classify_and_boundaries(
        self,
        input: &[u8; BLOCK_LEN],
        prev: ByteClass,
        out: &mut [ByteClass; BLOCK_LEN],
    ) -> u32 {
        match self {
            Self::Scalar => scalar::classify_and_boundaries(input, prev, out),
            Self::Wide => vector::classify_and_boundaries(input, prev, out),
        }
    }

    /// Offset of the first byte of `haystack` that is a member of `set`, on this backend.
    #[must_use]
    pub fn find_first_in_set(self, haystack: &[u8], set: &ByteSet) -> Option<usize> {
        match self {
            Self::Scalar => scalar::find_first_in_set(haystack, set),
            Self::Wide => vector::find_first_in_set(haystack, set),
        }
    }

    /// Whether every byte of `block` is ASCII, on this backend.
    #[must_use]
    pub fn ascii_only(self, block: &[u8; BLOCK_LEN]) -> bool {
        match self {
            Self::Scalar => scalar::ascii_only(block),
            Self::Wide => vector::ascii_only(block),
        }
    }
}

/// Classify every byte of `input` into `out`, on [`active_backend`].
#[inline]
pub fn classify_block(input: &[u8; BLOCK_LEN], out: &mut [ByteClass; BLOCK_LEN]) {
    active_backend().classify_block(input, out);
}

/// Bit `i` is set iff `classes[i]` differs from its predecessor, `prev` standing
/// in for the byte before the block; on [`active_backend`].
#[inline]
#[must_use]
pub fn boundary_mask(classes: &[ByteClass; BLOCK_LEN], prev: ByteClass) -> u32 {
    active_backend().boundary_mask(classes, prev)
}

/// [`classify_block`] and [`boundary_mask`] in one pass, on [`active_backend`].
#[inline]
#[must_use]
pub fn classify_and_boundaries(
    input: &[u8; BLOCK_LEN],
    prev: ByteClass,
    out: &mut [ByteClass; BLOCK_LEN],
) -> u32 {
    active_backend().classify_and_boundaries(input, prev, out)
}

/// Offset of the first byte of `haystack` that is a member of `set`, on [`active_backend`].
#[inline]
#[must_use]
pub fn find_first_in_set(haystack: &[u8], set: &ByteSet) -> Option<usize> {
    active_backend().find_first_in_set(haystack, set)
}

/// Whether every byte of `block` is ASCII, on [`active_backend`].
#[inline]
#[must_use]
pub fn ascii_only(block: &[u8; BLOCK_LEN]) -> bool {
    active_backend().ascii_only(block)
}
