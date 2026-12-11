/*! ---
name: norm_gated
description: "Fused Gated RMSNorm kernel for ferrisLM (KDA o_norm) Computes out = rmsnorm(x, weight) * sigmoid(gate)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, SUBGROUP: true }
--- */


//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar
//!include "./include/norm_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct NormGatedParams {
    hidden_dim: u32,
    eps: f32,
    use_silu: u32,
}

var<push_constant> params: NormGatedParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_gate: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;

//!include "./include/rmsnorm_row_prologue.tmpl.wgsl" with Scalar = Scalar, SUBGROUP = SUBGROUP

@compute @workgroup_size(WORKGROUP_SIZE)
fn rmsnorm_gated_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    let row = evaluate_rmsnorm_row(lid, wid, lane_id, sg_size);
//!else
    let row = evaluate_rmsnorm_row(lid, wid);
//!endif
    for (var j = row.tid; j < row.dim; j += WORKGROUP_SIZE) {
        let idx = row.base_idx + j;
        out_y[idx] = eval_rmsnorm_gated_elem(
            in_x[idx],
            row.inv_rms,
            in_weight[j],
            in_gate[idx],
            params.use_silu,
        );
    }
}
