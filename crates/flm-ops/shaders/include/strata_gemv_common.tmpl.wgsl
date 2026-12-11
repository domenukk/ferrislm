/*! ---
name: strata_gemv_common
description: "Shared grid-coordinate unpacking and workgroup-reduced scaled output store for Strata BF16/NVFP4 GEMV kernels."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!include "./wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

const MAX_GRID_DIM_X: u32 = 65535u;

struct StrataGemvCoords {
    out_row: u32,
    batch_idx: u32,
    valid: bool,
}

fn strata_gemv_coords(wid: vec3<u32>, out_features: u32, batch_size: u32) -> StrataGemvCoords {
    let out_row = wid.x + wid.y * MAX_GRID_DIM_X;
    let batch_idx = wid.z;
    let valid = (out_row < out_features) && (batch_idx < batch_size);
    return StrataGemvCoords(out_row, batch_idx, valid);
}

fn strata_gemv_reduce_and_store(
    acc: f32,
    tid: u32,
    coords: StrataGemvCoords,
    out_features: u32,
    scale: f32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
//!if SUBGROUP
    let total = wg_reduce_sum_f32(acc, tid, lane_id, sg_size);
//!else
    let total = wg_reduce_sum_f32(acc, tid);
//!endif
    if (tid == 0u && coords.valid) {
        out_y[coords.batch_idx * out_features + coords.out_row] = total * scale;
    }
}
