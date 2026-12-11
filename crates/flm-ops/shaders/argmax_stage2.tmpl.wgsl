/*! ---
name: argmax_stage2
description: "Stage-2 final reduction for two-stage fast argmax into either a single token buffer or the readback ring + device token state."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - RING_OUTPUT = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, RING_OUTPUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, RING_OUTPUT: true }
--- */

enable subgroups;

//!if RING_OUTPUT
struct Stage2Params {
    count: u32,
    ring_slot: u32,
}
//!else
struct Stage2Params {
    count: u32,
}
//!endif

var<push_constant> params: Stage2Params;

@group(0) @binding(0) var<storage, read> stage1_vals: array<f32>;
@group(0) @binding(1) var<storage, read> stage1_idxs: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_token: array<u32>;
//!if RING_OUTPUT
@group(0) @binding(3) var<storage, read_write> device_token_state: array<u32>;
//!endif

//!include "./include/argmax_fast_common.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn argmax_stage2_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let tid = lid.x;
    var best_val = NEG_INF;
    var best_idx = INVALID_IDX;
    if (tid < params.count) {
        best_val = stage1_vals[tid];
        best_idx = stage1_idxs[tid];
    }

    reduce_workgroup_argmax(tid, sg_size, best_val, best_idx);
    if (tid == 0u) {
        let fi = wg_idx[0u];
//!if RING_OUTPUT
        out_token[params.ring_slot] = fi;
        if (arrayLength(&device_token_state) >= 2u) {
            device_token_state[0u] = fi;
            device_token_state[1u] = device_token_state[1u] + 1u;
        } else {
            device_token_state[0u] = fi;
        }
//!else
        out_token[0u] = fi;
//!endif
    }
}
