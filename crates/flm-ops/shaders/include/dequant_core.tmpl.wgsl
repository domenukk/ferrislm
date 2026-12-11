/*! ---
name: dequant_core
description: "Element-wise affine dequantisation shared by dequant (4-bit nibbles) and qmv_affine8 (8-bit bytes): locates the group scale and bias of a (row, col) element, unpacks its CODE_BITS-wide code from the row-major packed words and reconstructs scale * code + bias. Contract: the including module declares params.in_features and params.total_elements, w_q: array<u32>, scales and biases: array<Scalar>, and out_f32: array<Scalar>."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - CODES_PER_WORD = u32
  - CODE_BITS = u32
--- */

/// Mask selecting one `CODE_BITS`-wide lane of a packed word.
const DEQUANT_CODE_MASK: u32 = (1u << CODE_BITS) - 1u;

/// Maximum representable `u32` flat element index used to guard 2D grid linearisation.
const DEQUANT_MAX_U32_INDEX: u32 = 0xFFFFFFFFu;

/// Dequantises element (`row`, `col`) of a row-major affine-quantised matrix.
fn dequant_affine_at(row: u32, col: u32) -> Scalar {
    let in_feat = params.in_features;
    let group_idx = col / QUANT_GROUP_SIZE;
    let num_groups_per_row = (in_feat + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE;
    let scale = scales[row * num_groups_per_row + group_idx];
    let bias = biases[row * num_groups_per_row + group_idx];

    let u32_per_row = (in_feat + CODES_PER_WORD - 1u) / CODES_PER_WORD;
    let word_idx = col / CODES_PER_WORD;
    let code_idx = col % CODES_PER_WORD;
    let packed = w_q[row * u32_per_row + word_idx];

    let code = (packed >> (code_idx * CODE_BITS)) & DEQUANT_CODE_MASK;
    return scale * Scalar(code) + bias;
}

/// Dequantises flat element `elem_idx` into `out_f32`; indices at or past
/// `params.total_elements` are ignored so a dispatch may over-provision threads.
fn dequant_affine_element(elem_idx: u32) {
    if (elem_idx >= params.total_elements) {
        return;
    }
    let in_feat = params.in_features;
    let row = elem_idx / in_feat;
    let col = elem_idx % in_feat;
    out_f32[elem_idx] = dequant_affine_at(row, col);
}

/// Dequantises the element addressed by a 1D or 2D compute dispatch (`row_stride = num_wg.x * wg_size`),
/// returning early if the linearised index would overflow `u32` or reach `params.total_elements`.
fn dequant_affine_element_2d(gid: vec3<u32>, num_wg: vec3<u32>, wg_size: u32) {
    let row_stride = num_wg.x * wg_size;
    if (gid.y > 0u && row_stride > 0u && gid.y > (DEQUANT_MAX_U32_INDEX - gid.x) / row_stride) {
        return;
    }
    dequant_affine_element(gid.y * row_stride + gid.x);
}
