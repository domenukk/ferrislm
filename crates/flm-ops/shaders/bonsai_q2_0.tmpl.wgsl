/*! ---
name: bonsai_q2_0
description: "PrismML Ternary-Bonsai Q2_0 (64/18B), PQ2_0 (128/34B), PTQ1_0 (128/28B), and Q1_0 (128/18B) dequantization and QMV kernels (Track L207.C)."
params:
  - WORKGROUP_SIZE = u32
  - FORMAT = u32
  - SUBGROUP = bool
  - DEQUANT = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, FORMAT: 0, SUBGROUP: false, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 0, SUBGROUP: true, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 0, SUBGROUP: false, DEQUANT: true }
  - { WORKGROUP_SIZE: 64, FORMAT: 1, SUBGROUP: false, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 1, SUBGROUP: true, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 1, SUBGROUP: false, DEQUANT: true }
  - { WORKGROUP_SIZE: 64, FORMAT: 2, SUBGROUP: false, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 2, SUBGROUP: true, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 2, SUBGROUP: false, DEQUANT: true }
  - { WORKGROUP_SIZE: 64, FORMAT: 3, SUBGROUP: false, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, FORMAT: 3, SUBGROUP: false, DEQUANT: true }
--- */

//!if SUBGROUP && !DEQUANT
enable subgroups;
//!endif

//!if !DEQUANT
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!endif

/// 16-byte WebGPU-aligned push constants matching `flm_ops::kernels::bonsai::BonsaiQmvParams`.
struct BonsaiQmvParams {
    in_dim: u32,
    out_dim: u32,
    row_bytes: u32,
    reserved: u32,
}

var<push_constant> params: BonsaiQmvParams;

//!if FORMAT == 0
const BONSAI_BLOCK_ELEMS: u32 = 64u;
const BONSAI_BLOCK_SHIFT: u32 = 6u;
const BONSAI_BLOCK_BYTES: u32 = 18u;
//!elif FORMAT == 1
const BONSAI_BLOCK_ELEMS: u32 = 128u;
const BONSAI_BLOCK_SHIFT: u32 = 7u;
const BONSAI_BLOCK_BYTES: u32 = 34u;
//!elif FORMAT == 2
const BONSAI_BLOCK_ELEMS: u32 = 128u;
const BONSAI_BLOCK_SHIFT: u32 = 7u;
const BONSAI_BLOCK_BYTES: u32 = 28u;
//!else
const BONSAI_BLOCK_ELEMS: u32 = 128u;
const BONSAI_BLOCK_SHIFT: u32 = 7u;
const BONSAI_BLOCK_BYTES: u32 = 18u;
//!endif

const BONSAI_BLOCK_MASK: u32 = BONSAI_BLOCK_ELEMS - 1u;

@group(0) @binding(0) var<storage, read> in_weights: array<u32>;
//!if DEQUANT
@group(0) @binding(1) var<storage, read_write> out_dequant: array<f32>;
//!else
@group(0) @binding(1) var<storage, read> in_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;
//!endif

fn bonsai_read_u8(byte_off: u32) -> u32 {
    let word = in_weights[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn bonsai_read_f16(byte_off: u32) -> f32 {
    let lo = bonsai_read_u8(byte_off);
    let hi = bonsai_read_u8(byte_off + 1u);
    return unpack2x16float(lo | (hi << 8u)).x;
}

//!if FORMAT == 2
fn ptq1_pow3(n: u32) -> u32 {
    let p01 = select(1u, 3u, n == 1u);
    let p23 = select(9u, 27u, n == 3u);
    let lo4 = select(p01, p23, n >= 2u);
    return select(lo4, 81u, n >= 4u);
}
//!endif

fn bonsai_decode_elem(row_byte_base: u32, col: u32) -> f32 {
    let blk_idx = col >> BONSAI_BLOCK_SHIFT;
    let in_blk = col & BONSAI_BLOCK_MASK;
    let blk_off = row_byte_base + blk_idx * BONSAI_BLOCK_BYTES;
//!if FORMAT == 0 || FORMAT == 1
    let d = bonsai_read_f16(blk_off);
    let qs_byte = bonsai_read_u8(blk_off + 2u + (in_blk >> 2u));
    let code = (qs_byte >> ((in_blk & 3u) * 2u)) & 3u;
    return f32(i32(code) - 1) * d;
//!elif FORMAT == 2
    let d = bonsai_read_f16(blk_off + 26u);
    var raw_byte: u32 = 0u;
    var trit_n: u32 = 0u;
    if (in_blk < 80u) {
        trit_n = in_blk >> 4u;
        raw_byte = bonsai_read_u8(blk_off + (in_blk & 15u));
    } else if (in_blk < 120u) {
        let rel = in_blk - 80u;
        trit_n = rel >> 3u;
        raw_byte = bonsai_read_u8(blk_off + 16u + (rel & 7u));
    } else {
        let rel = in_blk - 120u;
        trit_n = rel >> 1u;
        raw_byte = bonsai_read_u8(blk_off + 24u + (rel & 1u));
    }
    let q = (raw_byte * ptq1_pow3(trit_n)) & 0xFFu;
    let xi = (q * 3u) >> 8u;
    return f32(i32(xi) - 1) * d;
//!else
    let d = bonsai_read_f16(blk_off);
    let qs_byte = bonsai_read_u8(blk_off + 2u + (in_blk >> 3u));
    let bit = (qs_byte >> (in_blk & 7u)) & 1u;
    return select(-d, d, bit != 0u);
//!endif
}

//!if DEQUANT
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn bonsai_dequant_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let total = params.out_dim * params.in_dim;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let row = idx / params.in_dim;
    let col = idx % params.in_dim;
    out_dequant[idx] = bonsai_decode_elem(row * params.row_bytes, col);
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn bonsai_qmv_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let row = wid.x;
    let tid = lid.x;
    let valid_row = row < params.out_dim;
    let row_byte_base = row * params.row_bytes;

    var acc = 0.0;
    if (valid_row) {
        for (var col = tid; col < params.in_dim; col = col + WORKGROUP_SIZE) {
            acc += bonsai_decode_elem(row_byte_base, col) * in_x[col];
        }
    }

//!if SUBGROUP
    let total = wg_reduce_sum_f32(acc, tid, lane_id, sg_size);
//!else
    let total = wg_reduce_sum_f32(acc, tid);
//!endif
    if (valid_row && tid == 0u) {
        out_y[row] = total;
    }
}
//!endif
