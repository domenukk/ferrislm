//! Portable scalar backend: the definition of the canonical accumulation order.
//!
//! Every other backend is required to reproduce this function bit-for-bit.

use crate::layout::{BLOCK_ELEMS, LANES, WORDS_PER_BLOCK, reduce_lanes, tail_dot, unpack_word};

/// Dot product of `x` with the 4-bit weights packed in `packed`, scalar reference.
///
/// Consumes as many whole blocks as both slices supply, then folds the remainder.
#[must_use]
pub fn group_dot_u4(x: &[f32], packed: &[u32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let (x_blocks, _) = x.as_chunks::<BLOCK_ELEMS>();
    let (word_blocks, _) = packed.as_chunks::<WORDS_PER_BLOCK>();
    let processed_blocks = x_blocks.len().min(word_blocks.len());

    for (x_block, word_block) in x_blocks.iter().zip(word_blocks.iter()) {
        for (x_half, &word) in x_block.as_chunks::<LANES>().0.iter().zip(word_block) {
            for ((lane, value), nibble) in lanes.iter_mut().zip(x_half).zip(unpack_word(word)) {
                *lane += value * nibble;
            }
        }
    }

    tail_dot(
        reduce_lanes(lanes),
        x.get(processed_blocks * BLOCK_ELEMS..).unwrap_or(&[]),
        packed
            .get(processed_blocks * WORDS_PER_BLOCK..)
            .unwrap_or(&[]),
    )
}

/// Simultaneous 4-row dot product of `x` with 4 rows of 4-bit weights (`w0`, `w1`, `w2`, `w3`), scalar reference.
#[must_use]
pub fn group_dot_u4_x4(x: &[f32], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [f32; 4] {
    [
        group_dot_u4(x, w0),
        group_dot_u4(x, w1),
        group_dot_u4(x, w2),
        group_dot_u4(x, w3),
    ]
}

/// Append all start indices in `haystack` where slice matches `needle` into `out`, scalar reference (`L152.C.3`).
pub fn find_ngram_matches_u32_into(haystack: &[u32], needle: &[u32], out: &mut Vec<usize>) {
    out.clear();
    if needle.is_empty() || haystack.len() < needle.len() {
        return;
    }
    let max_start = haystack.len() - needle.len();
    for i in 0..=max_start {
        if let Some(slice) = haystack.get(i..i + needle.len())
            && slice == needle
        {
            out.push(i);
        }
    }
}

/// Find all start indices in `haystack` where slice matches `needle`, scalar reference (`L152.C.3`).
#[must_use]
pub fn find_ngram_matches_u32(haystack: &[u32], needle: &[u32]) -> Vec<usize> {
    let mut matches = Vec::new();
    find_ngram_matches_u32_into(haystack, needle, &mut matches);
    matches
}
