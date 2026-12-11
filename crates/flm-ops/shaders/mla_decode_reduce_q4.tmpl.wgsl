/*! ---
name: mla_decode_reduce_q4
description: "Coalesced 4-bit stage-2 LSE reduction and W_UV output lowering for Split-K MLA decode"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KV_LORA_RANK = u32
  - QK_NOPE_DIM = u32
  - V_HEAD_DIM = u32
  - SUBGROUP = bool := true
  - TOKENS_PER_SPLIT = u32 := 256
  - INDIRECT_POS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, KV_LORA_RANK: 256, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 256, QK_NOPE_DIM: 128, V_HEAD_DIM: 128, SUBGROUP: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar

const NEG_INF: f32 = -1e30;
const EPS_SUM: f32 = 1e-20;

struct MlaReduceQ4Params {
    num_splits: u32,
    num_heads: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: MlaReduceQ4Params;

@group(0) @binding(0) var<storage, read> partial_lse: array<Scalar>;
@group(0) @binding(1) var<storage, read> partial_latent: array<Scalar>;
@group(0) @binding(2) var<storage, read> kv_b_wq: array<u32>;
@group(0) @binding(3) var<storage, read> kv_b_packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_attn: array<Scalar>;
//!if INDIRECT_POS
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif

var<workgroup> qc: array<Scalar, KV_LORA_RANK>;
var<workgroup> c_weighted: array<Scalar, KV_LORA_RANK>;
var<workgroup> sh_q_nope: array<Scalar, QK_NOPE_DIM>;
var<workgroup> wg_global_m: f32;
var<workgroup> wg_inv_denom: f32;

//!include "./include/mla_q4_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, V_HEAD_DIM = V_HEAD_DIM, SUBGROUP = SUBGROUP

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_decode_reduce_q4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let h = wid.x;
    let tid = lid.x;
    let valid_head = h < params.num_heads;
//!if INDIRECT_POS
    let seq_len = step_words[1u];
    let max_splits = max(params.num_splits, 1u);
    let num_splits = clamp((seq_len + TOKENS_PER_SPLIT - 1u) / TOKENS_PER_SPLIT, 1u, max_splits);
//!else
    let num_splits = params.num_splits;
//!endif
    let num_heads = params.num_heads;

    if (tid == 0u) {
        var global_m: f32 = NEG_INF;
        if (valid_head) {
            for (var s = 0u; s < num_splits; s = s + 1u) {
                let lse_base = (s * num_heads + h) * 2u;
                let m_s = f32(partial_lse[lse_base]);
                let l_s = f32(partial_lse[lse_base + 1u]);
                if (l_s > 0.0 && m_s > global_m) {
                    global_m = m_s;
                }
            }
        }
        var total_l: f32 = 0.0;
        if (valid_head && global_m > NEG_INF) {
            for (var s = 0u; s < num_splits; s = s + 1u) {
                let lse_base = (s * num_heads + h) * 2u;
                let m_s = f32(partial_lse[lse_base]);
                let l_s = f32(partial_lse[lse_base + 1u]);
                if (l_s > 0.0) {
                    total_l = total_l + l_s * exp(m_s - global_m);
                }
            }
        }
        wg_global_m = global_m;
        wg_inv_denom = 1.0 / (total_l + EPS_SUM);
    }
    workgroupBarrier();

    let global_m = wg_global_m;
    let inv_denom = wg_inv_denom;
    for (var col4 = tid * 4u; col4 + 3u < KV_LORA_RANK; col4 = col4 + WORKGROUP_SIZE * 4u) {
        var acc4 = vec4<f32>(0.0);
        if (valid_head && global_m > NEG_INF) {
            for (var s = 0u; s < num_splits; s = s + 1u) {
                let lse_base = (s * num_heads + h) * 2u;
                let m_s = f32(partial_lse[lse_base]);
                let l_s = f32(partial_lse[lse_base + 1u]);
                if (l_s > 0.0) {
                    let w_s = exp(m_s - global_m) * inv_denom;
                    let lat_base = (s * num_heads + h) * KV_LORA_RANK + col4;
                    let lat4 = vec4<f32>(
                        f32(partial_latent[lat_base + 0u]),
                        f32(partial_latent[lat_base + 1u]),
                        f32(partial_latent[lat_base + 2u]),
                        f32(partial_latent[lat_base + 3u]),
                    );
                    acc4 = acc4 + w_s * lat4;
                }
            }
        }
        mla_store_c_weighted4(col4, vec4<Scalar>(acc4));
    }
    workgroupBarrier();

    let v_proj_base = h * (QK_NOPE_DIM + V_HEAD_DIM) + QK_NOPE_DIM;
//!if SUBGROUP
    mla_q4_lower_uv(tid, v_proj_base, h * V_HEAD_DIM, valid_head, sg_size);
//!else
    mla_q4_lower_uv(tid, v_proj_base, h * V_HEAD_DIM, valid_head);
//!endif
}
