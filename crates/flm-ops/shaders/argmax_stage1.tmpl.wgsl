/*! ---
name: argmax_stage1
description: "Stage-1 parallel chunk reduction for two-stage fast argmax over large vocabularies."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
--- */

enable subgroups;

struct Stage1Params {
    size: u32,
    chunk_size: u32,
}

var<push_constant> params: Stage1Params;

@group(0) @binding(0) var<storage, read> in_vals: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_idxs: array<u32>;

//!include "./include/argmax_fast_common.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn argmax_stage1_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let tid = lid.x;
    let start = wid.x * params.chunk_size;
    let end = min(start + params.chunk_size, params.size);

    var best_val = NEG_INF;
    var best_idx = INVALID_IDX;

    for (var i = start + tid; i < end; i += WORKGROUP_SIZE) {
        let raw = in_vals[i];
        if (!is_nan_scalar(raw)) {
            let v = f32(raw);
            if (best_idx == INVALID_IDX || v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
    }

    reduce_workgroup_argmax(tid, sg_size, best_val, best_idx);
    if (tid == 0u) {
        out_vals[wid.x] = wg_val[0u];
        out_idxs[wid.x] = wg_idx[0u];
    }
}
