//! Portable SIMD backend powered by [`wide`].
//!
//! Evaluates the canonical 4-bit group dot product using [`wide::u32x8`],
//! [`wide::i32x8`], and [`wide::f32x8`] in safe Rust. Separate
//! multiplication and addition (`acc += values * nibbles`) preserve bitwise-identical
//! IEEE-754 rounding with [`crate::scalar::group_dot_u4`] across x86_64, AArch64,
//! and WebAssembly.

use wide::{f32x8, u32x8};

pub use crate::layout::unpack_word_f32x8;
use crate::layout::{BLOCK_ELEMS, LANES, WORDS_PER_BLOCK, reduce_lanes_f32x8, tail_dot};

/// Dot product of `x` with the 4-bit weights packed in `packed`, evaluated with [`wide::f32x8`].
///
/// Produces bitwise-identical results to [`crate::scalar::group_dot_u4`].
#[inline]
#[must_use]
pub fn group_dot_u4(x: &[f32], packed: &[u32]) -> f32 {
    let mut acc = f32x8::ZERO;

    let (x_blocks, _) = x.as_chunks::<BLOCK_ELEMS>();
    let (word_blocks, _) = packed.as_chunks::<WORDS_PER_BLOCK>();
    let processed_blocks = x_blocks.len().min(word_blocks.len());

    for (x_block, word_block) in x_blocks.iter().zip(word_blocks.iter()) {
        for (&arr, &word) in x_block.as_chunks::<LANES>().0.iter().zip(word_block) {
            let values = f32x8::new(arr);
            let nibbles = unpack_word_f32x8(word);
            acc += values * nibbles;
        }
    }

    tail_dot(
        reduce_lanes_f32x8(acc),
        x.get(processed_blocks * BLOCK_ELEMS..).unwrap_or(&[]),
        packed
            .get(processed_blocks * WORDS_PER_BLOCK..)
            .unwrap_or(&[]),
    )
}

/// Simultaneous 4-row dot product of `x` with 4 rows of 4-bit weights (`w0`, `w1`, `w2`, `w3`).
///
/// Loads each 8-element `f32x8` activation chunk of `x` strictly once into a register and
/// accumulates 4 independent `f32x8` accumulators across the 4 weight rows, cutting activation
/// memory traffic by 4x and breaking the single-accumulator dependency chain while preserving
/// bitwise-identical IEEE-754 parity with [`group_dot_u4`].
#[inline]
#[must_use]
pub fn group_dot_u4_x4(x: &[f32], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [f32; 4] {
    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;
    let mut acc2 = f32x8::ZERO;
    let mut acc3 = f32x8::ZERO;

    let (x_blocks, _) = x.as_chunks::<BLOCK_ELEMS>();
    let (w0_blocks, _) = w0.as_chunks::<WORDS_PER_BLOCK>();
    let (w1_blocks, _) = w1.as_chunks::<WORDS_PER_BLOCK>();
    let (w2_blocks, _) = w2.as_chunks::<WORDS_PER_BLOCK>();
    let (w3_blocks, _) = w3.as_chunks::<WORDS_PER_BLOCK>();
    let processed_blocks = x_blocks
        .len()
        .min(w0_blocks.len())
        .min(w1_blocks.len())
        .min(w2_blocks.len())
        .min(w3_blocks.len());

    for ((((x_block, b0), b1), b2), b3) in x_blocks
        .iter()
        .zip(w0_blocks.iter())
        .zip(w1_blocks.iter())
        .zip(w2_blocks.iter())
        .zip(w3_blocks.iter())
    {
        for ((((&arr, &word0), &word1), &word2), &word3) in x_block
            .as_chunks::<LANES>()
            .0
            .iter()
            .zip(b0)
            .zip(b1)
            .zip(b2)
            .zip(b3)
        {
            let values = f32x8::new(arr);
            acc0 += values * unpack_word_f32x8(word0);
            acc1 += values * unpack_word_f32x8(word1);
            acc2 += values * unpack_word_f32x8(word2);
            acc3 += values * unpack_word_f32x8(word3);
        }
    }

    let x_rem = x.get(processed_blocks * BLOCK_ELEMS..).unwrap_or(&[]);
    let w_offset = processed_blocks * WORDS_PER_BLOCK;
    [
        tail_dot(
            reduce_lanes_f32x8(acc0),
            x_rem,
            w0.get(w_offset..).unwrap_or(&[]),
        ),
        tail_dot(
            reduce_lanes_f32x8(acc1),
            x_rem,
            w1.get(w_offset..).unwrap_or(&[]),
        ),
        tail_dot(
            reduce_lanes_f32x8(acc2),
            x_rem,
            w2.get(w_offset..).unwrap_or(&[]),
        ),
        tail_dot(
            reduce_lanes_f32x8(acc3),
            x_rem,
            w3.get(w_offset..).unwrap_or(&[]),
        ),
    ]
}

/// Vectorized `f32x8` dot product of `a` and `b` using canonical pairwise lane reduction.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = a.get(..len).unwrap_or(&[]);
    let b = b.get(..len).unwrap_or(&[]);
    let mut acc = f32x8::ZERO;
    let (a_chunks, a_rem) = a.as_chunks::<LANES>();
    let (b_chunks, b_rem) = b.as_chunks::<LANES>();
    for (&va, &vb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc += f32x8::new(va) * f32x8::new(vb);
    }
    let mut sum = reduce_lanes_f32x8(acc);
    for (&xa, &xb) in a_rem.iter().zip(b_rem.iter()) {
        sum += xa * xb;
    }
    sum
}

/// Write all start indices in `haystack` where slice matches `needle` into `out` without reallocating `out`'s capacity (`L152.C.3`).
#[inline]
pub fn find_ngram_matches_u32_into(haystack: &[u32], needle: &[u32], out: &mut Vec<usize>) {
    out.clear();
    if needle.is_empty() || haystack.len() < needle.len() {
        return;
    }
    let n_len = needle.len();
    let Some(&first) = needle.first() else {
        return;
    };
    let first_i: wide::i32x8 = bytemuck::cast(u32x8::splat(first));
    let max_start = haystack.len().saturating_sub(n_len);
    let searchable_firsts = max_start.saturating_add(1);
    let Some(first_window) = haystack.get(..searchable_firsts) else {
        return;
    };

    let (chunks, _) = first_window.as_chunks::<LANES>();
    for (chunk_idx, &chunk) in chunks.iter().enumerate() {
        let base = chunk_idx * LANES;
        let h_i: wide::i32x8 = bytemuck::cast(u32x8::new(chunk));
        let mut bits = h_i.simd_eq(first_i).to_bitmask();
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let pos = base + lane;
            if let Some(sub) = haystack.get(pos..pos + n_len)
                && sub == needle
            {
                out.push(pos);
            }
        }
    }

    let mut i = chunks.len() * LANES;
    while i <= max_start {
        if let Some(sub) = haystack.get(i..i + n_len)
            && sub == needle
        {
            out.push(i);
        }
        i += 1;
    }
}

/// Find all start indices in `haystack` where slice matches `needle`, SIMD accelerated with [`wide::u32x8`] (`L152.C.3`).
#[inline]
#[must_use]
pub fn find_ngram_matches_u32(haystack: &[u32], needle: &[u32]) -> Vec<usize> {
    let mut matches = Vec::new();
    find_ngram_matches_u32_into(haystack, needle, &mut matches);
    matches
}
