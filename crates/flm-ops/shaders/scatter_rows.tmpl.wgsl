/*! ---
name: scatter_rows
description: "Direct on-device row scattering for media embedding splice into residual buffer h"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - RING_WRAP = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f32, WORKGROUP_SIZE: 256, RING_WRAP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, RING_WRAP: true }
--- */

//!if RING_WRAP
struct ScatterRowsParams {
    num_rows: u32,
    hidden_dim: u32,
    cap_rows: u32,
    base_row: u32,
}
//!else
struct ScatterRowsParams {
    num_rows: u32,
    hidden_dim: u32,
}
//!endif

var<push_constant> params: ScatterRowsParams;

@group(0) @binding(0) var<storage, read> src_embeddings: array<Scalar>;
@group(0) @binding(1) var<storage, read> dst_positions: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_h: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn scatter_rows_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let row_idx = wid.y;
    let feat_idx = wid.x * WORKGROUP_SIZE + lid.x;

    if (row_idx >= params.num_rows || feat_idx >= params.hidden_dim) {
        return;
    }

//!if RING_WRAP
    let raw_row = dst_positions[row_idx];
    let slot_row = select(raw_row, raw_row % params.cap_rows, params.cap_rows > 0u);
    let dst_idx = (params.base_row + slot_row) * params.hidden_dim + feat_idx;
    if (dst_idx < arrayLength(&dst_h)) {
        dst_h[dst_idx] = src_embeddings[row_idx * params.hidden_dim + feat_idx];
    }
//!else
    let target_row = dst_positions[row_idx];
    dst_h[target_row * params.hidden_dim + feat_idx] = src_embeddings[row_idx * params.hidden_dim + feat_idx];
//!endif
}
