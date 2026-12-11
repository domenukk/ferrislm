/*! ---
name: moe_expert_lora
description: "Routed-expert paged LoRA low-rank gather-down and gather-up-add GPU kernels."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - IS_UP_ADD = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, IS_UP_ADD: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, IS_UP_ADD: true }
--- */

struct MoeExpertLoraParams {
    hidden_dim: u32,
    rank: u32,
    num_experts: u32,
    slot_base: u32,
    overwrite: u32,
}

var<push_constant> params: MoeExpertLoraParams;

//!if IS_UP_ADD
@group(0) @binding(0) var<storage, read> in_z: array<Scalar>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> stacked_scaled_b: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> expert_out: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn moe_lora_gather_up_add_kernel(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wid.x * WORKGROUP_SIZE + lid.x;
    let slot_idx = wid.y;
    if (col >= params.hidden_dim) {
        return;
    }
    let out_idx = slot_idx * params.hidden_dim + col;
    let raw_idx = indices[slot_idx];
    if (raw_idx < params.slot_base || (raw_idx - params.slot_base) >= params.num_experts) {
        if (params.overwrite != 0u) {
            expert_out[out_idx] = Scalar(0.0);
        }
        return;
    }
    let exp_id = raw_idx - params.slot_base;
    let b_base = (exp_id * params.hidden_dim + col) * params.rank;
    let z_base = slot_idx * params.rank;
    var acc = 0.0f;
    for (var r = 0u; r < params.rank; r = r + 1u) {
        acc += f32(stacked_scaled_b[b_base + r]) * f32(in_z[z_base + r]);
    }
    if (params.overwrite != 0u) {
        expert_out[out_idx] = Scalar(acc);
    } else {
        expert_out[out_idx] = Scalar(f32(expert_out[out_idx]) + acc);
    }
}
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> stacked_a: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_z: array<Scalar>;

var<workgroup> wg_acc: array<f32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn moe_lora_gather_down_kernel(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r_idx = wid.x;
    let slot_idx = wid.y;
    let tid = lid.x;
    let raw_idx = indices[slot_idx];
    let valid = (r_idx < params.rank)
        && (raw_idx >= params.slot_base)
        && ((raw_idx - params.slot_base) < params.num_experts);
    var acc = 0.0f;
    if (valid) {
        let exp_id = raw_idx - params.slot_base;
        let a_base = (exp_id * params.rank + r_idx) * params.hidden_dim;
        for (var col = tid; col < params.hidden_dim; col = col + WORKGROUP_SIZE) {
            acc += f32(stacked_a[a_base + col]) * f32(in_x[col]);
        }
    }
    wg_acc[tid] = acc;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_acc[tid] += wg_acc[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u && r_idx < params.rank) {
        out_z[slot_idx * params.rank + r_idx] = Scalar(wg_acc[0u]);
    }
}
//!endif
