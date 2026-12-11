/*! ---
name: rmsnorm_row_prologue
description: "Row geometry and inverse-RMS evaluation shared by the row-wise RMSNorm kernels (norm, norm_gated)."
types:
  - Scalar = enum(f32, f16)
params:
  - SUBGROUP = bool
--- */

struct RmsNormRow {
    tid: u32,
    dim: u32,
    base_idx: u32,
    inv_rms: Scalar,
}

fn evaluate_rmsnorm_row(
    lid: vec3<u32>,
    wid: vec3<u32>,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> RmsNormRow {
    let tid = lid.x;
    let dim = params.hidden_dim;
    let base_idx = wid.x * dim;

//!if SUBGROUP
    let inv_rms = compute_inv_rms(base_idx, dim, tid, lane_id, sg_size, params.eps);
//!else
    let inv_rms = compute_inv_rms(base_idx, dim, tid, params.eps);
//!endif
    return RmsNormRow(tid, dim, base_idx, inv_rms);
}
