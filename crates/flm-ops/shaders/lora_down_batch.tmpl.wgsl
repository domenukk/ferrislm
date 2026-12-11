/*! ---
name: lora_down_batch
description: "Stacked per-input LoRA down-projection micro-dispatch (L75.H.5): computes z[0..K_proj * LORA_RANK] = stacked_lora_A[K_proj * LORA_RANK, in_features] @ x[in_features] in a single kernel launch"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - LORA_RANK = u32
  - MAX_STACKED_PROJS = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, LORA_RANK: 16, MAX_STACKED_PROJS: 8 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, LORA_RANK: 16, MAX_STACKED_PROJS: 4 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, LORA_RANK: 16, MAX_STACKED_PROJS: 8 }
--- */

//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false

struct LoraDownBatchParams {
    in_features: u32,
    total_rank_rows: u32,
    out_offset: u32,
    _pad1: u32,
}

var<push_constant> params: LoraDownBatchParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
// stacked_lora_a: [total_rank_rows, in_features] where total_rank_rows = K_proj * LORA_RANK (up to MAX_STACKED_PROJS * LORA_RANK)
@group(0) @binding(1) var<storage, read> stacked_lora_a: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_z: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn lora_down_batch_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let dst_idx = params.out_offset + row;
    let max_rows = MAX_STACKED_PROJS * LORA_RANK;
    if (row >= params.total_rank_rows || dst_idx >= max_rows) {
        return;
    }
    let tid = lid.x;
    let in_feat = params.in_features;
    let a_row_base = row * in_feat;

    var acc = 0.0;
    var k = tid;
    loop {
        if (k >= in_feat) {
            break;
        }
        acc = acc + f32(stacked_lora_a[a_row_base + k]) * f32(in_x[k]);
        k = k + WORKGROUP_SIZE;
    }
    let total = wg_reduce_sum_f32(acc, tid);

    if (tid == 0u) {
        out_z[dst_idx] = total;
    }
}
