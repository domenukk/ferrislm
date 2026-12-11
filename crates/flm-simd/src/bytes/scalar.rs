//! Portable scalar backend: the definition every vector backend must match bit-for-bit.

use super::{BLOCK_LEN, ByteClass, ByteSet};

/// Classify every byte of `input` into `out`.
pub fn classify_block(input: &[u8; BLOCK_LEN], out: &mut [ByteClass; BLOCK_LEN]) {
    for (class, &byte) in out.iter_mut().zip(input) {
        *class = ByteClass::of(byte);
    }
}

/// Bit `i` is set iff `classes[i]` differs from its predecessor, `prev` standing
/// in for the byte before the block.
#[must_use]
pub fn boundary_mask(classes: &[ByteClass; BLOCK_LEN], prev: ByteClass) -> u32 {
    let mut mask = 0u32;
    let mut last = prev;
    for (lane, &class) in classes.iter().enumerate() {
        if class != last {
            mask |= 1u32 << lane;
        }
        last = class;
    }
    mask
}

/// [`classify_block`] followed by [`boundary_mask`] on the result.
#[must_use]
pub fn classify_and_boundaries(
    input: &[u8; BLOCK_LEN],
    prev: ByteClass,
    out: &mut [ByteClass; BLOCK_LEN],
) -> u32 {
    classify_block(input, out);
    boundary_mask(out, prev)
}

/// Offset of the first byte of `haystack` that is a member of `set`.
#[must_use]
pub fn find_first_in_set(haystack: &[u8], set: &ByteSet) -> Option<usize> {
    haystack.iter().position(|&byte| set.contains(byte))
}

/// Whether every byte of `block` is ASCII.
#[must_use]
pub fn ascii_only(block: &[u8; BLOCK_LEN]) -> bool {
    block.iter().all(u8::is_ascii)
}
