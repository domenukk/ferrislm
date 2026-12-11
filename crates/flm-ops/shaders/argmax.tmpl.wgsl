/*! ---
name: argmax
description: "Greedy token selection kernel with optional mask buffer"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, WITH_MASK: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, WITH_MASK: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, WITH_MASK: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

struct ArgmaxParams {
    size: u32,
}

var<push_constant> argmax_params: ArgmaxParams;

@group(0) @binding(0) var<storage, read> in_logits: array<Logit>;
@group(0) @binding(1) var<storage, read_write> out_idx: array<TokenId>;
//!if WITH_MASK
@group(0) @binding(2) var<storage, read> mask_buffer: array<u32>;
//!endif

var<workgroup> wg_max_val: array<Logit, WORKGROUP_SIZE>;
var<workgroup> wg_max_idx: array<TokenId, WORKGROUP_SIZE>;

//!match Scalar
//!case f16
const NEG_INF: f16 = -65504.0h;
//!case f32
const NEG_INF: f32 = -3.402823466e+38;
//!endmatch

@compute @workgroup_size(WORKGROUP_SIZE)
fn argmax_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let size = argmax_params.size;

    var best_val = NEG_INF;
    var best_idx = 0xFFFFFFFFu;
    var has_valid = false;

    var i = tid;
    while (i < size) {
        let v = in_logits[i];
        var is_allowed = !is_nan(v);
        //!if WITH_MASK
        let word = mask_buffer[i / 32u];
        let bit = 1u << (i % 32u);
        if ((word & bit) == 0u) {
            is_allowed = false;
        }
        //!endif
        if (is_allowed) {
            if (!has_valid || v > best_val) {
                best_val = v;
                best_idx = i;
                has_valid = true;
            }
        }
        i += WORKGROUP_SIZE;
    }

    wg_max_val[tid] = best_val;
    wg_max_idx[tid] = best_idx;
    workgroupBarrier();

    var s = WORKGROUP_SIZE / 2u;
    while (s > 0u) {
        if (tid < s) {
            let other_idx = wg_max_idx[tid + s];
            let other_val = wg_max_val[tid + s];
            if (other_idx != 0xFFFFFFFFu) {
                if (wg_max_idx[tid] == 0xFFFFFFFFu || other_val > wg_max_val[tid]) {
                    wg_max_val[tid] = other_val;
                    wg_max_idx[tid] = other_idx;
                }
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        out_idx[0] = wg_max_idx[0];
    }
}
