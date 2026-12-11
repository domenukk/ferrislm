/*! ---
name: mla_decode_reduce
description: "Head-cooperative Split-K absorbed MLA decode stage 2 (L75.H.4): 16-workgroup online log-sum-exp reduction across sequence splits with fused W_UV[h] lowering"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NUM_HEADS = u32
  - KV_LORA_RANK = u32
  - V_HEAD_DIM = u32
  - HEAD_PROJ_STRIDE = u32
  - V_PROJ_OFFSET = u32
  - TOKENS_PER_SPLIT = u32 := 256
  - SUBGROUP = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, NUM_HEADS: 16, KV_LORA_RANK: 512, V_HEAD_DIM: 128, HEAD_PROJ_STRIDE: 256, V_PROJ_OFFSET: 128, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

const KV_LORA_RANK_V4: u32 = KV_LORA_RANK / 4u;
const SOFTMAX_EPSILON: f32 = 1e-20;
const NEG_INF_F32: f32 = -1e30;
const REDUCE_MODE_LATENT_ONLY: u32 = 1u;

struct MlaReduceParams {
    num_splits: u32,
    num_heads: u32,
    _pad0: u32,
    _pad1: u32,
}

var<push_constant> params: MlaReduceParams;

@group(0) @binding(0) var<storage, read> partial_lse: array<f32>;
@group(0) @binding(1) var<storage, read> partial_latent: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kv_b_proj: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<Scalar>;
//!if INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif

var<workgroup> sh_c_weighted: array<f32, KV_LORA_RANK>;
var<workgroup> sh_global_max: f32;
var<workgroup> sh_global_sum: f32;

fn mla_uv_load_c(k: u32) -> f32 {
    return sh_c_weighted[k];
}

//!include "./include/mla_dense_uv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, SUBGROUP = SUBGROUP

@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_decode_reduce_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
    let tid = lid.x;
//!if INDIRECT_POS
    let seq_len = step_words[1u];
    let max_splits = max(params.num_splits, 1u);
    let tok_per_split = select(TOKENS_PER_SPLIT, params._pad0, params._pad0 > 0u);
    let active_splits = clamp((seq_len + tok_per_split - 1u) / tok_per_split, 1u, max_splits);
//!else
    let active_splits = params.num_splits;
//!endif

    if (tid == 0u) {
        var g_max = NEG_INF_F32;
        if (valid_head) {
            for (var s = 0u; s < active_splits; s = s + 1u) {
                let lse_idx = (s * NUM_HEADS + head) * 2u;
                let s_max = partial_lse[lse_idx];
                g_max = max(g_max, s_max);
            }
        }
        var g_sum = 0.0;
        if (valid_head && g_max > NEG_INF_F32) {
            for (var s = 0u; s < active_splits; s = s + 1u) {
                let lse_idx = (s * NUM_HEADS + head) * 2u;
                let s_max = partial_lse[lse_idx];
                let s_sum = partial_lse[lse_idx + 1u];
                if (s_sum > 0.0) {
                    g_sum = g_sum + s_sum * exp(s_max - g_max);
                }
            }
        }
        sh_global_max = g_max;
        sh_global_sum = g_sum;
    }
    workgroupBarrier();

    let g_max = sh_global_max;
    let inv_denom = 1.0 / (sh_global_sum + SOFTMAX_EPSILON);

    for (var k4 = tid; k4 < KV_LORA_RANK_V4; k4 = k4 + WORKGROUP_SIZE) {
        var acc4 = vec4<f32>(0.0);
        if (valid_head && g_max > NEG_INF_F32) {
            for (var s = 0u; s < active_splits; s = s + 1u) {
                let split_head = s * NUM_HEADS + head;
                let s_max = partial_lse[split_head * 2u];
                let s_sum = partial_lse[split_head * 2u + 1u];
                if (s_sum > 0.0) {
                    acc4 = acc4 + exp(s_max - g_max) * partial_latent[split_head * KV_LORA_RANK_V4 + k4];
                }
            }
        }
        let scaled = acc4 * inv_denom;
        let col = k4 * 4u;
        sh_c_weighted[col + 0u] = scaled.x;
        sh_c_weighted[col + 1u] = scaled.y;
        sh_c_weighted[col + 2u] = scaled.z;
        sh_c_weighted[col + 3u] = scaled.w;
    }
    workgroupBarrier();

    if (params._pad1 == REDUCE_MODE_LATENT_ONLY) {
        if (valid_head) {
            let out_base = head * KV_LORA_RANK;
            for (var k = tid; k < KV_LORA_RANK; k = k + WORKGROUP_SIZE) {
                out_attn[out_base + k] = Scalar(sh_c_weighted[k]);
            }
        }
        return;
    }

    // Coalesced 16-lane cluster W_UV[h] lowering
    let safe_head = select(0u, head, valid_head);
    let v_proj_base = safe_head * HEAD_PROJ_STRIDE + V_PROJ_OFFSET;
//!if SUBGROUP
    mla_dense_lower_uv(
        tid,
        v_proj_base,
        safe_head * V_HEAD_DIM,
        V_HEAD_DIM,
        V_HEAD_DIM,
        valid_head,
        sg_size,
    );
//!else
    mla_dense_lower_uv(tid, v_proj_base, safe_head * V_HEAD_DIM, V_HEAD_DIM, V_HEAD_DIM, valid_head);
//!endif
}
