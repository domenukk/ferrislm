/*! ---
name: addressing
description: "Row bases, group index and slot indirection helpers for ferrisLM"
types:
  - Scalar = enum(f32, f16)
--- */

/// Calculates the group index for a given word index.
fn word_to_group(word_idx: u32, words_per_group: u32) -> u32 {
    return word_idx / words_per_group;
}

/// Calculates the column index for a given word index.
fn word_to_col(word_idx: u32, nibbles_per_word: u32) -> u32 {
    return word_idx * nibbles_per_word;
}

/// Converts unpacked uint value to scalar data type.
fn to_dtype_scalar(val: u32) -> Scalar {
    return Scalar(val);
}

/// Decomposes a flat row-major element index `idx` into `(row, col)`.
fn linear_idx_to_row_col(idx: u32, total_cols: u32) -> vec2<u32> {
    let row = idx / total_cols;
    return vec2<u32>(row, idx - row * total_cols);
}
