/*! ---
name: rmsnorm_qmv
description: "Fused RMSNorm and Quantized 4-bit GEMV decode for ferrisLM Computes y = (rmsnorm(x, norm_weight, eps)) @ W^T for 1 token"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - SUBGROUP = bool
  - ENABLE_LORA_EPILOGUE = bool
  - LORA_RANK = u32
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16, PACKED_SB: true }
  - { Scalar: f32, WORKGROUP_SIZE: 32, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true, ENABLE_LORA_EPILOGUE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, ENABLE_LORA_EPILOGUE: true, LORA_RANK: 16 }
--- */


//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/norm_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!if ENABLE_LORA_EPILOGUE
//!include "./include/lora_epilogue.tmpl.wgsl" with LORA_RANK = LORA_RANK
//!endif

struct RmsnormQmvParams {
    out_features: u32,
    in_features: u32,
    eps: f32,
//!if ENABLE_LORA_EPILOGUE
    lora_scale: f32,
    lora_offset: u32,
//!endif
}

var<push_constant> params: RmsnormQmvParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> norm_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(5) var<storage, read> lora_z: array<f32>;
@group(0) @binding(6) var<storage, read> lora_b: array<Scalar>;
//!endif
//!else
@group(0) @binding(3) var<storage, read> scales: array<Scalar>;
@group(0) @binding(4) var<storage, read> biases: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!if ENABLE_LORA_EPILOGUE
@group(0) @binding(6) var<storage, read> lora_z: array<f32>;
@group(0) @binding(7) var<storage, read> lora_b: array<Scalar>;
//!endif
//!endif

var<private> private_inv_rms: Scalar;

fn load_act8(col: u32) -> Act8 {
    return Act8(
        vec4<Scalar>(
            in_x[col] * private_inv_rms * norm_weight[col],
            in_x[col + 1u] * private_inv_rms * norm_weight[col + 1u],
            in_x[col + 2u] * private_inv_rms * norm_weight[col + 2u],
            in_x[col + 3u] * private_inv_rms * norm_weight[col + 3u],
        ),
        vec4<Scalar>(
            in_x[col + 4u] * private_inv_rms * norm_weight[col + 4u],
            in_x[col + 5u] * private_inv_rms * norm_weight[col + 5u],
            in_x[col + 6u] * private_inv_rms * norm_weight[col + 6u],
            in_x[col + 7u] * private_inv_rms * norm_weight[col + 7u],
        ),
    );
}

//!include "./include/qgemv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP, SUBGROUP = SUBGROUP, IS_MOE = false, USE_Q8_1_ACTIVATION = false, HAS_PACKED_DOT4 = false, USE_TEXEL_BUFFER = false, PACKED_SB = PACKED_SB
//!if !ENABLE_LORA_EPILOGUE && SUBGROUP && WORKGROUP_SIZE == 128 && WORDS_PER_GROUP == 8
//!include "./include/qmv_2row_fast.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn rmsnorm_qmv_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
//!if !ENABLE_LORA_EPILOGUE && SUBGROUP && WORKGROUP_SIZE == 128 && WORDS_PER_GROUP == 8
    let tid = lid.x;
    let in_feat = params.in_features;
    let warp_id = tid >> 5u;
    if (sg_size == 32u) {
        var local_sum_sq = 0.0f;
        for (var i = tid; i < in_feat; i += 128u) {
            let v = f32(in_x[i]);
            local_sum_sq += v * v;
        }
        let sg_sum = subgroupAdd(local_sum_sq);
        if (lane_id == 0u) {
            wg_subgroup_acc_f32[warp_id] = sg_sum;
        }
        workgroupBarrier();
        let total_sq = (((wg_subgroup_acc_f32[0u] + wg_subgroup_acc_f32[1u])
            + wg_subgroup_acc_f32[2u])
            + wg_subgroup_acc_f32[3u]);
        private_inv_rms = Scalar(inverseSqrt(total_sq / f32(in_feat) + params.eps));
    } else {
        private_inv_rms = rms_inv_scale(0u, in_feat, tid, lane_id, sg_size, params.eps);
        workgroupBarrier();
    }
    run_qmv_2row_fast(wid, lid, sg_size);
    return;
//!else
    let out_row = wid.x + wid.y * 65535u;
    let valid_row = out_row < params.out_features;

    let tid = lid.x;
    let in_feat = params.in_features;

//!if SUBGROUP
    private_inv_rms = rms_inv_scale(0u, in_feat, tid, lane_id, sg_size, params.eps);
//!else
    private_inv_rms = rms_inv_scale(0u, in_feat, tid, params.eps);
//!endif

    let num_groups = select(0u, in_feat / QUANT_GROUP_SIZE, valid_row);
    let u32_per_row = in_feat / NIBBLES_PER_WORD;

//!if SUBGROUP
    let total = qgemv_reduce_dense_row(out_row, num_groups, u32_per_row, tid, lane_id, sg_size);
//!else
    let total = qgemv_reduce_dense_row(out_row, num_groups, u32_per_row, tid);
//!endif

    if (tid == 0u && valid_row) {
        var final_val = f32(total);
//!if ENABLE_LORA_EPILOGUE
        final_val = lora_epilogue(out_row, final_val);
//!endif
        out_y[out_row] = Scalar(final_val);
    }
//!endif
}
