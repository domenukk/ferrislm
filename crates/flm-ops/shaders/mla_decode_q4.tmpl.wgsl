/*! ---
name: mla_decode_q4
description: "Coalesced 4-bit Multi-Head Latent Attention (MLA) decode & query absorption kernels"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KV_LORA_RANK = u32
  - LATENT_CACHE_DIM = u32
  - NUM_HEADS = u32
  - QK_HEAD_DIM = u32
  - QK_NOPE_DIM = u32
  - QK_ROPE_DIM = u32
  - V_HEAD_DIM = u32
  - SUBGROUP = bool
  - DSA_INDEXED = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, DSA_INDEXED: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: true, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, DSA_INDEXED: true, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, KV_LORA_RANK: 256, LATENT_CACHE_DIM: 320, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 256, LATENT_CACHE_DIM: 320, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/online_softmax.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

const MLA_Q4_DEFAULT_HEADS: u32 = NUM_HEADS;

struct MlaQ4Params {
    seq_len: u32,
    num_heads: u32,
    scale: f32,
}

var<push_constant> params: MlaQ4Params;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> kv_cache: array<Scalar>;
@group(0) @binding(2) var<storage, read> kv_b_wq: array<u32>;
@group(0) @binding(3) var<storage, read> kv_b_packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_attn: array<Scalar>;
//!if DSA_INDEXED
@group(0) @binding(5) var<storage, read> selected_positions: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(6) var<storage, read> step_words: array<u32>;
//!endif
//!else
//!if INDIRECT_POS
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif
//!endif

//!include "./include/mla_absorbed_core.tmpl.wgsl" with Scalar = Scalar, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, QK_ROPE_DIM = QK_ROPE_DIM
//!include "./include/mla_q4_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, V_HEAD_DIM = V_HEAD_DIM, SUBGROUP = SUBGROUP

fn load_staged_query_tail(tid: u32, q_base: u32, valid: bool) {
    for (var d = tid + WORKGROUP_SIZE; d < QK_NOPE_DIM; d = d + WORKGROUP_SIZE) {
        sh_q_nope[d] = select(Scalar(0.0), in_q[q_base + d], valid);
    }
    for (var r = tid + WORKGROUP_SIZE; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
        sh_q_rope[r] = select(Scalar(0.0), in_q[q_base + QK_NOPE_DIM + r], valid);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
//!if DSA_INDEXED
fn mla_decode_dsa_q4_kernel(
//!else
fn mla_decode_q4_kernel(
//!endif
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let tid = lid.x;
    let active_heads = select(MLA_Q4_DEFAULT_HEADS, params.num_heads, params.num_heads > 0u);
    let valid_head = head < active_heads;
    let q_base = head * QK_HEAD_DIM;
    let head_stride = QK_NOPE_DIM + V_HEAD_DIM;
    let k_proj_base = head * head_stride;
    let v_proj_base = k_proj_base + QK_NOPE_DIM;

    load_staged_query(tid, q_base, valid_head);
    load_staged_query_tail(tid, q_base, valid_head);
    if (tid == 0u) {
        max_score = NEG_INF;
        sum_exp = 0.0;
    }
    workgroupBarrier();

    mla_q4_absorb_uk(tid, k_proj_base);

//!if INDIRECT_POS
//!if DSA_INDEXED
    let history_len = min(params.seq_len, step_words[1u]);
//!else
    let history_len = step_words[1u];
//!endif
//!else
    let history_len = params.seq_len;
//!endif
    let col4 = tid * 4u;
    let single_vec4_per_lane = KV_LORA_RANK <= (WORKGROUP_SIZE * 4u);
    var qc4 = vec4<Scalar>(Scalar(0.0));
    if (single_vec4_per_lane && col4 + 3u < KV_LORA_RANK) {
        qc4 = vec4<Scalar>(
            qc[col4 + 0u],
            qc[col4 + 1u],
            qc[col4 + 2u],
            qc[col4 + 3u],
        );
    } else if (!single_vec4_per_lane) {
        for (var c = tid; c < KV_LORA_RANK; c = c + WORKGROUP_SIZE) {
            c_weighted[c] = Scalar(0.0);
        }
    }
    workgroupBarrier();

    var c_acc = vec4<f32>(0.0);
    let max_cached_tokens = arrayLength(&kv_cache) / LATENT_CACHE_DIM;

    for (var idx = 0u; idx < history_len; idx = idx + 1u) {
//!if DSA_INDEXED
        let idx_ok = idx < arrayLength(&selected_positions);
        let s_clamp = min(idx, max(arrayLength(&selected_positions), 1u) - 1u);
        let step_q4 = resolve_mla_step(selected_positions[s_clamp], idx_ok, valid_head, max_cached_tokens, LATENT_CACHE_DIM);
//!else
        let step_q4 = resolve_mla_step(idx, true, valid_head, max_cached_tokens, LATENT_CACHE_DIM);
//!endif
        var kv4 = vec4<Scalar>(Scalar(0.0));
        var thread_dot = Scalar(0.0);
        if (step_q4.valid_step) {
            if (single_vec4_per_lane) {
                if (col4 + 3u < KV_LORA_RANK) {
                    let r4 = step_q4.cache_row + col4;
                    kv4 = vec4<Scalar>(kv_cache[r4], kv_cache[r4 + 1u], kv_cache[r4 + 2u], kv_cache[r4 + 3u]);
                    thread_dot = dot(qc4, kv4);
                }
            } else {
                for (var c4 = col4; c4 + 3u < KV_LORA_RANK; c4 = c4 + WORKGROUP_SIZE * 4u) {
                    let r4 = step_q4.cache_row + c4;
                    let qv4 = vec4<Scalar>(qc[c4], qc[c4 + 1u], qc[c4 + 2u], qc[c4 + 3u]);
                    let kv_chunk = vec4<Scalar>(kv_cache[r4], kv_cache[r4 + 1u], kv_cache[r4 + 2u], kv_cache[r4 + 3u]);
                    thread_dot = thread_dot + dot(qv4, kv_chunk);
                }
            }
            for (var rp = tid; rp < QK_ROPE_DIM; rp = rp + WORKGROUP_SIZE) {
                thread_dot = thread_dot + sh_q_rope[rp] * kv_cache[step_q4.cache_row + KV_LORA_RANK + rp];
            }
        }

//!if SUBGROUP
        let q4_dot = attention_dot_reduce(thread_dot, tid, lane_id, sg_size);
//!else
        let q4_dot = attention_dot_reduce(thread_dot, tid);
//!endif
        apply_valid_softmax_step(q4_dot, params.scale, step_q4.valid_step, tid);
        if (step_q4.valid_step) {
            if (single_vec4_per_lane) {
                if (col4 + 3u < KV_LORA_RANK) {
                    c_acc = c_acc * wg_alpha + wg_beta * vec4<f32>(kv4);
                }
            } else {
                for (var c = tid; c < KV_LORA_RANK; c = c + WORKGROUP_SIZE) {
                    let prev_c = f32(c_weighted[c]);
                    c_weighted[c] = Scalar(prev_c * wg_alpha + wg_beta * f32(kv_cache[step_q4.cache_row + c]));
                }
            }
        }
        workgroupBarrier();
    }

    let inv_sum_exp = 1.0 / (sum_exp + EPS_SUM);
    if (single_vec4_per_lane) {
        mla_store_c_weighted4(col4, vec4<Scalar>(c_acc * inv_sum_exp));
    } else {
        for (var c = tid; c < KV_LORA_RANK; c = c + WORKGROUP_SIZE) {
            c_weighted[c] = Scalar(f32(c_weighted[c]) * inv_sum_exp);
        }
    }
    workgroupBarrier();

//!if SUBGROUP
    mla_q4_lower_uv(tid, v_proj_base, head * V_HEAD_DIM, valid_head, sg_size);
//!else
    mla_q4_lower_uv(tid, v_proj_base, head * V_HEAD_DIM, valid_head);
//!endif
}

//!if !DSA_INDEXED && !INDIRECT_POS
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_absorb_q_q4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    let tid = lid.x;
    let active_heads = select(MLA_Q4_DEFAULT_HEADS, params.num_heads, params.num_heads > 0u);
    let valid_head = head < active_heads;
    let q_base = head * QK_HEAD_DIM;
    let k_proj_base = head * (QK_NOPE_DIM + V_HEAD_DIM);

    load_staged_query(tid, q_base, valid_head);
    load_staged_query_tail(tid, q_base, valid_head);
    workgroupBarrier();

    mla_q4_absorb_uk(tid, k_proj_base);

    if (valid_head) {
        let out_base = head * LATENT_CACHE_DIM;
        for (var c = tid; c < KV_LORA_RANK; c = c + WORKGROUP_SIZE) {
            out_attn[out_base + c] = qc[c];
        }
        for (var r = tid; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
            out_attn[out_base + KV_LORA_RANK + r] = sh_q_rope[r];
        }
    } else if (params.num_heads == 0u && tid == 0u) {
        out_attn[0] = kv_cache[0];
    }
}
//!endif
