/*! ---
name: mla
description: "Multi-Head Latent Attention decode kernel for ferrisLM Reads from compressed latent KV cache [seq_len, 576] (512 latent + 64 rope) Computes attention for 1 query token [16, 192] against sequence history"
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
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, DSA_INDEXED: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, DSA_INDEXED: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: false, INDIRECT_POS: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: false, DSA_INDEXED: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, SUBGROUP: true, DSA_INDEXED: true, INDIRECT_POS: true }
--- */

const HEAD_PROJ_STRIDE: u32 = QK_NOPE_DIM + V_HEAD_DIM;
const Q_TOK_STRIDE: u32 = NUM_HEADS * QK_HEAD_DIM;
const OUT_TOK_STRIDE: u32 = NUM_HEADS * V_HEAD_DIM;
const ELEMENTS_PER_THREAD: u32 = (KV_LORA_RANK + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;

//!include "./include/online_softmax.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct MlaParams {
    seq_len: u32,
    num_heads: u32,
    scale: f32,
}

var<push_constant> params: MlaParams;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> kv_cache: array<Scalar>;
@group(0) @binding(2) var<storage, read> kv_b_proj: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<Scalar>;
//!if DSA_INDEXED
@group(0) @binding(4) var<storage, read> selected_positions: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif
//!else
//!if INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif
//!endif

//!include "./include/mla_absorbed_core.tmpl.wgsl" with Scalar = Scalar, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, QK_ROPE_DIM = QK_ROPE_DIM

fn mla_uv_load_c(k: u32) -> f32 {
    return f32(c_weighted[k]);
}

//!include "./include/mla_dense_uv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, SUBGROUP = SUBGROUP

fn run_mla_absorbed_attention(
    head: u32,
    tid: u32,
    q_base: u32,
    out_base: u32,
    history_len: u32,
    valid: bool,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    let k_proj_base = head * HEAD_PROJ_STRIDE;
    let v_proj_base = k_proj_base + QK_NOPE_DIM;

    load_staged_query(tid, q_base, valid);
    workgroupBarrier();

    // 1. Compute preprojected query qc[k] = sum_i q_nope[i] * kv_b_proj[k_proj_base + i, k]
    // Strided mapping k_idx = sub * WORKGROUP_SIZE + tid ensures coalesced loads from kv_b_proj.
    var qc_acc: array<Scalar, ELEMENTS_PER_THREAD>;
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        qc_acc[sub] = Scalar(0.0);
    }
    if (valid) {
        for (var i = 0u; i < QK_NOPE_DIM; i = i + 1u) {
            let qv = sh_q_nope[i];
            let row_base = (k_proj_base + i) * KV_LORA_RANK;
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                let k_idx = sub * WORKGROUP_SIZE + tid;
                if (k_idx < KV_LORA_RANK) {
                    qc_acc[sub] += qv * kv_b_proj[row_base + k_idx];
                }
            }
        }
    }
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        let k_idx = sub * WORKGROUP_SIZE + tid;
        if (k_idx < KV_LORA_RANK) {
            qc[k_idx] = qc_acc[sub];
        }
    }
    workgroupBarrier();

    // 2. Initialize online softmax accumulators and register-held c_acc
    if (tid == 0u) {
        max_score = NEG_INF;
        sum_exp = 0.0;
    }
    var c_acc: array<f32, ELEMENTS_PER_THREAD>;
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        c_acc[sub] = 0.0;
    }
    workgroupBarrier();

    // 3. Single-pass online softmax over idx in 0..history_len-1
    let max_cached_tokens = arrayLength(&kv_cache) / LATENT_CACHE_DIM;
    for (var idx = 0u; idx < history_len; idx = idx + 1u) {
//!if DSA_INDEXED
        let idx_ok = idx < arrayLength(&selected_positions);
        let raw_t = select(0u, selected_positions[min(idx, max(arrayLength(&selected_positions), 1u) - 1u)], idx_ok);
        let step_idx = resolve_mla_step(raw_t, idx_ok, valid, max_cached_tokens, LATENT_CACHE_DIM);
//!else
        let step_idx = resolve_mla_step(idx, true, valid, max_cached_tokens, LATENT_CACHE_DIM);
//!endif
        let cache_row = step_idx.cache_row;
        let valid_step = step_idx.valid_step;
        var thread_dot = Scalar(0.0);
        var kv_vals: array<Scalar, ELEMENTS_PER_THREAD>;
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            kv_vals[sub] = Scalar(0.0);
        }
        if (valid_step) {
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                let k_idx = sub * WORKGROUP_SIZE + tid;
                if (k_idx < KV_LORA_RANK) {
                    let kv_v = kv_cache[cache_row + k_idx];
                    kv_vals[sub] = kv_v;
                    thread_dot += qc_acc[sub] * kv_v;
                }
            }
            if (tid < QK_ROPE_DIM) {
                thread_dot += sh_q_rope[tid] * kv_cache[cache_row + KV_LORA_RANK + tid];
            }
        }

//!if SUBGROUP
        let dot_total = attention_dot_reduce(thread_dot, tid, lane_id, sg_size);
//!else
        let dot_total = attention_dot_reduce(thread_dot, tid);
//!endif
        apply_valid_softmax_step(dot_total, params.scale, valid_step, tid);

        if (valid_step) {
            let alpha = wg_alpha;
            let beta = wg_beta;
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                c_acc[sub] = c_acc[sub] * alpha + beta * f32(kv_vals[sub]);
            }
        }
        workgroupBarrier();
    }

    // Normalize accumulated latent values by final sum_exp
    let inv_sum_exp = 1.0 / (sum_exp + EPS_SUM);
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        let k_idx = sub * WORKGROUP_SIZE + tid;
        if (k_idx < KV_LORA_RANK) {
            c_weighted[k_idx] = Scalar(c_acc[sub] * inv_sum_exp);
        }
    }
    workgroupBarrier();

    // 4. Coalesced 16-lane cluster W_UV projection: out[out_base + d] = sum_k kv_b_proj[v_proj_base + d, k] * c_weighted[k]
//!if SUBGROUP
    mla_dense_lower_uv(tid, v_proj_base, out_base, V_HEAD_DIM, V_HEAD_DIM, valid, sg_size);
//!else
    mla_dense_lower_uv(tid, v_proj_base, out_base, V_HEAD_DIM, V_HEAD_DIM, valid);
//!endif
}

//!if DSA_INDEXED
@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_decode_dsa_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
//!if INDIRECT_POS
    let active_selected = min(params.seq_len, step_words[1u]);
//!else
    let active_selected = params.seq_len;
//!endif
    run_mla_absorbed_attention(
        head,
        lid.x,
        head * QK_HEAD_DIM,
        head * V_HEAD_DIM,
        active_selected,
        valid_head,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_decode_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
//!if INDIRECT_POS
    let active_seq_len = step_words[1u];
//!else
    let active_seq_len = params.seq_len;
//!endif
    run_mla_absorbed_attention(
        head,
        lid.x,
        head * QK_HEAD_DIM,
        head * V_HEAD_DIM,
        active_seq_len,
        valid_head,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_prefill_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let cur_pos = wid.y;
    let valid_wg = (head < params.num_heads) && (cur_pos < params.seq_len);
    let history_len = select(0u, cur_pos + 1u, valid_wg);
    run_mla_absorbed_attention(
        head,
        lid.x,
        cur_pos * Q_TOK_STRIDE + head * QK_HEAD_DIM,
        cur_pos * OUT_TOK_STRIDE + head * V_HEAD_DIM,
        history_len,
        valid_wg,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_absorb_q_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
    let tid = lid.x;

    let q_base = head * QK_HEAD_DIM;
    let k_proj_base = head * HEAD_PROJ_STRIDE;
    let dst_base = head * LATENT_CACHE_DIM;

    if (tid == 0u && params.num_heads == 0u) {
        out_attn[0u] = kv_cache[0u];
    }

    if (tid < QK_NOPE_DIM) {
        if (valid_head) {
            sh_q_nope[tid] = in_q[q_base + tid];
        } else {
            sh_q_nope[tid] = Scalar(0.0);
        }
    }
    if (tid < QK_ROPE_DIM && valid_head) {
        out_attn[dst_base + KV_LORA_RANK + tid] = in_q[q_base + QK_NOPE_DIM + tid];
    }
    workgroupBarrier();

    if (valid_head) {
        var qc_acc: array<Scalar, ELEMENTS_PER_THREAD>;
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            qc_acc[sub] = Scalar(0.0);
        }
        for (var i = 0u; i < QK_NOPE_DIM; i = i + 1u) {
            let qv = sh_q_nope[i];
            let row_base = (k_proj_base + i) * KV_LORA_RANK;
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                let k_idx = sub * WORKGROUP_SIZE + tid;
                if (k_idx < KV_LORA_RANK) {
                    qc_acc[sub] += qv * kv_b_proj[row_base + k_idx];
                }
            }
        }
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            let k_idx = sub * WORKGROUP_SIZE + tid;
            if (k_idx < KV_LORA_RANK) {
                out_attn[dst_base + k_idx] = qc_acc[sub];
            }
        }
    }
}
//!endif
