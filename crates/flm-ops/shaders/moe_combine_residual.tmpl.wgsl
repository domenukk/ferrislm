/*! ---
name: moe_combine_residual
description: "Zero-ULP fused MoE weighted expert combine + optional un-gated shared expert sum + residual stream add + optional Trap T1 NaN/clip guard. Bit-exact with moe_combine -> add -> clip_nan_guard_inplace."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

/// `MoeCombineResidualParams::flags` bits (`MOE_COMBINE_RESIDUAL_FLAG_*` in `kernels/moe.rs`).
const FLAG_SHARED: u32 = 1u;
const FLAG_GUARD: u32 = 2u;

struct MoeCombineResidualParams {
    total_tokens: u32,
    top_k: u32,
    hidden_dim: u32,
    flags: u32,
    clip_alpha: f32,
    perm_lo: u32,
    perm_hi: u32,
    has_perm: u32,
}

var<push_constant> params: MoeCombineResidualParams;

@group(0) @binding(0) var<storage, read> expert_outputs: array<Scalar>;
@group(0) @binding(1) var<storage, read> weights: array<Scalar>;
@group(0) @binding(2) var<storage, read> shared_out: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> inout_h: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> fire_counter: atomic<u32>;

//!include "./include/moe_combine_core.tmpl.wgsl" with Scalar = Scalar

@compute @workgroup_size(WORKGROUP_SIZE)
fn moe_combine_residual_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_idx = gid.x;
    let hidden_dim = params.hidden_dim;
    if (flat_idx >= params.total_tokens * hidden_dim) {
        return;
    }

    let acc = moe_weighted_expert_sum(
        flat_idx / hidden_dim, flat_idx % hidden_dim, params.top_k, hidden_dim, params.perm_lo, params.perm_hi, params.has_perm,
    );
    // Same rounding order as moe_combine (Accumulate: shared + acc) followed by add (h + mlp).
    var mlp_val = acc;
    if ((params.flags & FLAG_SHARED) != 0u) {
        mlp_val = shared_out[flat_idx] + acc;
    }
    var v = inout_h[flat_idx] + mlp_val;

    if ((params.flags & FLAG_GUARD) != 0u) {
        if (is_nan(v)) {
            v = Scalar(0.0);
            atomicAdd(&fire_counter, 1u);
        } else if (params.clip_alpha > 0.0) {
            let limit = Scalar(params.clip_alpha);
            if (v > limit) {
                v = limit;
                atomicAdd(&fire_counter, 1u);
            } else if (v < -limit) {
                v = -limit;
                atomicAdd(&fire_counter, 1u);
            }
        }
    }
    inout_h[flat_idx] = v;
}
