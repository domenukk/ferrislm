//! Portable SIMD backend for the byte-scan primitives powered by [`wide::u8x32`].
//!
//! One [`wide::u8x32`] vector holds a whole [`BLOCK_LEN`] block. Classification uses
//! the nibble-LUT scheme documented in [`crate::bytes::nibble_lut`] via [`wide::u8x32::shuffle`];
//! boundaries use lane-shifted comparison; set scanning compares against each needle and
//! folds with bitwise OR.

use wide::u8x32;

use super::{
    BLOCK_LEN, ByteClass, ByteSet,
    nibble_lut::{HIGH_MAP, HIGH_NIBBLE_LUT, LOW_MAP, LOW_NIBBLE_LUT},
    scalar,
    set::Needles,
};
use crate::layout::{NIBBLE_BITS, NIBBLE_MASK};

/// High-bit mask detecting non-ASCII bytes (`>= 0x80`).
const HIGH_BIT_MASK: u8 = 0x80;

/// Shuffle permutation shifting every byte up by one position (`lane i` reads `lane i - 1`).
const SHIFT_UP_ONE_INDICES: u8x32 = u8x32::new([
    0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 27, 28, 29, 30,
]);

/// Selection mask selecting lane 0 (`0xFF` in lane 0, `0x00` in lanes `1..32`).
const LANE_0_SELECT: u8x32 = u8x32::new([
    0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0,
]);

/// Position of the lowest set bit of a non-zero lane mask.
#[inline]
fn lowest_lane(mask: u32) -> usize {
    let [lane, ..] = mask.trailing_zeros().to_le_bytes();
    usize::from(lane)
}

/// Classify every lane of `bytes` into [`ByteClass`] discriminant codes.
#[inline]
fn classify_lanes(bytes: u8x32) -> u8x32 {
    let nibble_mask = u8x32::splat(NIBBLE_MASK);
    let low = bytes & nibble_mask;
    let high = (bytes >> NIBBLE_BITS) & nibble_mask;

    let rect = u8x32::new(LOW_NIBBLE_LUT).shuffle(low) & u8x32::new(HIGH_NIBBLE_LUT).shuffle(high);

    let rect_low = rect & nibble_mask;
    let rect_high = (rect >> NIBBLE_BITS) & nibble_mask;
    let mapped = u8x32::new(LOW_MAP).shuffle(rect_low) | u8x32::new(HIGH_MAP).shuffle(rect_high);

    let no_rectangle = rect.simd_eq(u8x32::ZERO);
    let symbol = u8x32::splat(ByteClass::Symbol.code());
    no_rectangle.bitselect(symbol, mapped)
}

/// Store class codes from a [`u8x32`] vector into `out`.
#[inline]
fn store_classes(out: &mut [ByteClass; BLOCK_LEN], codes: u8x32) {
    *out = codes.to_array().map(ByteClass::from_code);
}

/// Boundary mask of the class codes in `codes`, `prev` preceding lane 0.
#[inline]
fn boundaries(codes: u8x32, prev: ByteClass) -> u32 {
    let shifted = codes.shuffle(SHIFT_UP_ONE_INDICES);
    let predecessors = LANE_0_SELECT.bitselect(u8x32::splat(prev.code()), shifted);
    let unchanged = codes.simd_eq(predecessors);
    !unchanged.to_bitmask()
}

/// Classify every byte of `input` into `out`.
#[inline]
pub fn classify_block(input: &[u8; BLOCK_LEN], out: &mut [ByteClass; BLOCK_LEN]) {
    store_classes(out, classify_lanes(u8x32::new(*input)));
}

/// Bit `i` is set iff `classes[i]` differs from its predecessor (`prev` preceding lane 0).
#[inline]
#[must_use]
pub fn boundary_mask(classes: &[ByteClass; BLOCK_LEN], prev: ByteClass) -> u32 {
    let codes = u8x32::new(classes.map(ByteClass::code));
    boundaries(codes, prev)
}

/// Classify and compute the boundary mask in one pass.
#[inline]
#[must_use]
pub fn classify_and_boundaries(
    input: &[u8; BLOCK_LEN],
    prev: ByteClass,
    out: &mut [ByteClass; BLOCK_LEN],
) -> u32 {
    let codes = classify_lanes(u8x32::new(*input));
    store_classes(out, codes);
    boundaries(codes, prev)
}

/// Offset of the first byte of `haystack` that is a member of `set`.
#[inline]
#[must_use]
pub fn find_first_in_set(haystack: &[u8], set: &ByteSet) -> Option<usize> {
    match set.needles() {
        Needles::Empty => None,
        Needles::One(needles) => scan(haystack, needles, set),
        Needles::Two(needles) => scan(haystack, needles, set),
        Needles::Three(needles) => scan(haystack, needles, set),
        Needles::Four(needles) => scan(haystack, needles, set),
        Needles::Many => scalar::find_first_in_set(haystack, set),
    }
}

/// Whole blocks compared against each needle; the ragged tail is probed with the bitset.
#[inline]
fn scan<const NEEDLES: usize>(
    haystack: &[u8],
    needles: [u8; NEEDLES],
    set: &ByteSet,
) -> Option<usize> {
    let patterns = needles.map(u8x32::splat);
    let (blocks, tail) = haystack.as_chunks::<BLOCK_LEN>();

    for (block_index, block) in blocks.iter().enumerate() {
        let bytes = u8x32::new(*block);
        let hits = patterns
            .iter()
            .fold(u8x32::ZERO, |acc, &pattern| acc | bytes.simd_eq(pattern));
        let mask = hits.to_bitmask();
        if mask != 0 {
            return Some(block_index * BLOCK_LEN + lowest_lane(mask));
        }
    }

    let scanned = blocks.len() * BLOCK_LEN;
    scalar::find_first_in_set(tail, set).map(|offset| scanned + offset)
}

/// Whether every byte of `block` is ASCII (`< 0x80`).
#[inline]
#[must_use]
pub fn ascii_only(block: &[u8; BLOCK_LEN]) -> bool {
    (u8x32::new(*block) & u8x32::splat(HIGH_BIT_MASK)).to_bitmask() == 0
}
