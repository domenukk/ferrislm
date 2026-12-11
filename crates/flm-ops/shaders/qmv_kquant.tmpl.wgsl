/*! ---
name: qmv_kquant
description: "Multi-row single-token (M == 1) MMV over native GGUF 256-weight K-quant / I-quant super-blocks (Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS) and 32-weight GGUF blocks (Q4_0, IQ4_NL, Q8_0). Each workgroup processes ROWS_PER_WG output rows simultaneously, sharing each 8-element activation load across all rows in registers before uniform workgroup/subgroup reductions (L148.A.1, L190.C)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - ROWS_PER_WG = u32
  - SUBGROUP = bool
  - WITH_BIAS = bool
  - SUB_BITS = u32
  - HIGH_BITS = u32
  - SCALE_BITS = u32
  - HAS_MIN = bool
  - LUT = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 2, SCALE_BITS: 8, HAS_MIN: false, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 2, SCALE_BITS: 8, HAS_MIN: false, LUT: false }
  - { Scalar: f16, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, WITH_BIAS: true, SUB_BITS: 4, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, WITH_BIAS: false, SUB_BITS: 2, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: false, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 2, SUBGROUP: false, WITH_BIAS: true, SUB_BITS: 2, HIGH_BITS: 0, SCALE_BITS: 4, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 1, SUBGROUP: false, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: false, LUT: true }
--- */

//!include "./include/quant4_in_x.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!include "./include/kquant_common.tmpl.wgsl"
//!include "./include/kquant_block.tmpl.wgsl" with SUB_BITS = SUB_BITS, HIGH_BITS = HIGH_BITS, SCALE_BITS = SCALE_BITS, HAS_MIN = HAS_MIN, LUT = LUT

struct QmvKquantParams {
    out_features: u32,
    in_features: u32,
}

var<push_constant> params: QmvKquantParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<Scalar>;
//!if WITH_BIAS
@group(0) @binding(3) var<storage, read> proj_bias: array<Scalar>;
//!endif

/// Maximum `x` extent of a dispatch grid; row tiles beyond it wrap into `y`.
const MAX_GRID_DIM_X: u32 = 65535u;

/// Raw block-byte word fetch consumed by `kquant_block` (`kq_load_u32` / `kq_load_u16` / `kq_load_u8`).
fn load_w_q_word(word_idx: u32) -> u32 {
    return w_q[word_idx];
}

/// Activations backing the 8 weights of one chunk.
fn load_act8(col: u32) -> Act8 {
    return q4_load_x8(col);
}

//!include "./include/kquant_gemv_core.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE, ROWS_PER_WG = ROWS_PER_WG, SUBGROUP = SUBGROUP

/// Writes one reduced row result into `out_y[out_row]` with optional projection bias.
fn store_qmv_row(out_row: u32, val: f32) {
    if (out_row < params.out_features) {
        var final_val = val;
//!if WITH_BIAS
        final_val = final_val + f32(proj_bias[out_row]);
//!endif
        out_y[out_row] = Scalar(final_val);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmv_kquant_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let wg_idx = wid.x + wid.y * MAX_GRID_DIM_X;
    let base_row = wg_idx * ROWS_PER_WG;
    let base_valid = base_row < params.out_features;

//!if SUBGROUP
    // Keep 64-lane 4-row activation sharing on narrow-subgroup GPUs (`sg_size == 16`, e.g.
    // Mali-G710): 1 row/subgroup drops 4x activation reuse and regressed `Q6_K` `M=1` `312 -> 516 ms`.
    if (sg_size < WORKGROUP_SIZE && sg_size * ROWS_PER_WG == WORKGROUP_SIZE * 2u) {
        let sg_id = tid / sg_size;
        let row0 = base_row + sg_id * 2u;
        let totals2 = kq_gemv_reduce_2rows_sg(
            row0,
            params.out_features,
            params.in_features,
            base_valid,
            lane_id,
            sg_size,
        );
        if (lane_id == 0u) {
            store_qmv_row(row0, totals2.x);
            store_qmv_row(row0 + 1u, totals2.y);
        }
        return;
    }
    let totals = kq_gemv_reduce_rows(base_row, params.out_features, params.in_features, base_valid, tid, lane_id, sg_size);
//!else
    let totals = kq_gemv_reduce_rows(base_row, params.out_features, params.in_features, base_valid, tid);
//!endif

    if (tid == 0u) {
        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            store_qmv_row(base_row + r, totals[r]);
        }
    }
}
