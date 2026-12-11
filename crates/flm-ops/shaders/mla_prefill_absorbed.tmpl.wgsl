/*! ---
name: mla_prefill_absorbed
description: "Multi-token GPU absorbed MLA prefill kernel (1 < T < 170, L110.B.1 / L180.A / L188.D) in both dense and compact Q4 packed_sb variants with register-cached KV tiles and Br x Bc Q-tiling, plus workgroup-cooperative expanded kv_b_proj crossover kernels"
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
  - Q4_KV_B = bool := false
  - SUBGROUP = bool := false
  - TILE_Q = u32 := 1
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128 }
  - { Scalar: f16, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: false, SUBGROUP: true, TILE_Q: 4 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: false, SUBGROUP: false, TILE_Q: 4 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: true, SUBGROUP: true, TILE_Q: 4 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KV_LORA_RANK: 512, LATENT_CACHE_DIM: 576, NUM_HEADS: 16, QK_HEAD_DIM: 192, QK_NOPE_DIM: 128, QK_ROPE_DIM: 64, V_HEAD_DIM: 128, Q4_KV_B: true, SUBGROUP: false, TILE_Q: 4 }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!if Q4_KV_B
//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!endif

const HEAD_PROJ_STRIDE: u32 = QK_NOPE_DIM + V_HEAD_DIM;
const TOTAL_EXPANDED_DIM: u32 = NUM_HEADS * HEAD_PROJ_STRIDE;
const Q_TOK_STRIDE: u32 = NUM_HEADS * QK_HEAD_DIM;
const OUT_TOK_STRIDE: u32 = NUM_HEADS * V_HEAD_DIM;
const ELEMENTS_PER_THREAD: u32 = (KV_LORA_RANK + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
const TILE_KV: u32 = 4u;
const EXP_TILE_KV: u32 = 8u;
const SUB_REDUCE: u32 = 16u;
const TILE_DOTS_LEN: u32 = TILE_KV * WORKGROUP_SIZE;
const TILE_SUB_LEN: u32 = TILE_KV * SUB_REDUCE;
const TILE_SCORES_LEN: u32 = TILE_Q * EXP_TILE_KV;
const EPS_SUM: f32 = 1e-20;
const INITIAL_MAX_SCORE: f32 = -1e30;

struct MlaPrefillAbsorbedParams {
    past_len: u32,
    num_tokens: u32,
    num_heads: u32,
    scale: f32,
}

var<push_constant> params: MlaPrefillAbsorbedParams;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> kv_cache: array<Scalar>;
//!if Q4_KV_B
@group(0) @binding(2) var<storage, read> kv_b_wq: array<u32>;
@group(0) @binding(3) var<storage, read> kv_b_packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_attn: array<Scalar>;
//!else
@group(0) @binding(2) var<storage, read> kv_b_proj: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<Scalar>;
//!endif

//!include "./include/mla_absorbed_core.tmpl.wgsl" with Scalar = Scalar, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, QK_ROPE_DIM = QK_ROPE_DIM

//!if Q4_KV_B
//!include "./include/mla_q4_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, QK_NOPE_DIM = QK_NOPE_DIM, V_HEAD_DIM = V_HEAD_DIM, SUBGROUP = SUBGROUP
//!else
fn mla_uv_load_c(k: u32) -> f32 {
    return f32(c_weighted[k]);
}

//!include "./include/mla_dense_uv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, KV_LORA_RANK = KV_LORA_RANK, SUBGROUP = SUBGROUP
//!endif

var<workgroup> sh_tile_dots: array<f32, TILE_DOTS_LEN>;
var<workgroup> sh_tile_sub: array<f32, TILE_SUB_LEN>;
var<workgroup> sh_tile_scores: array<f32, TILE_SCORES_LEN>;
//!if TILE_Q > 1
var<workgroup> sh_q_tile_nope: array<Scalar, TILE_Q * QK_NOPE_DIM>;
var<workgroup> sh_q_tile_rope: array<Scalar, TILE_Q * QK_ROPE_DIM>;
//!endif

/// Reduces `count <= TILE_KV` rows of `sh_tile_dots[s * WORKGROUP_SIZE + tid]` into
/// `sh_tile_scores[score_base + s]` scaled by `params.scale`.
fn reduce_tile_dots_shared(tid: u32, count: u32, score_base: u32) {
    workgroupBarrier();
    for (var idx = tid; idx < TILE_SUB_LEN; idx = idx + WORKGROUP_SIZE) {
        let s = idx / SUB_REDUCE;
        let lane = idx % SUB_REDUCE;
        var sum: f32 = 0.0;
        if (s < count) {
            let dot_base = s * WORKGROUP_SIZE;
            for (var c = lane; c < WORKGROUP_SIZE; c = c + SUB_REDUCE) {
                sum = sum + sh_tile_dots[dot_base + c];
            }
        }
        sh_tile_sub[idx] = sum;
    }
    workgroupBarrier();
    for (var s = tid; s < TILE_KV; s = s + WORKGROUP_SIZE) {
        var total: f32 = 0.0;
        if (s < count) {
            let sub_base = s * SUB_REDUCE;
            for (var lane = 0u; lane < SUB_REDUCE; lane = lane + 1u) {
                total = total + sh_tile_sub[sub_base + lane];
            }
        }
        sh_tile_scores[score_base + s] = total * params.scale;
    }
    workgroupBarrier();
}

/// Stages `TILE_Q` query rows for `head` starting at `q_base_tok` into shared memory.
fn load_staged_query_tile(tid: u32, head: u32, q_base_tok: u32, valid_head: bool) {
//!if TILE_Q > 1
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let q_tok = q_base_tok + q;
        let valid_q = valid_head && (q_tok < params.num_tokens);
        let q_row = select(0u, q_tok, valid_q) * Q_TOK_STRIDE + head * QK_HEAD_DIM;
        for (var d = tid; d < QK_NOPE_DIM; d = d + WORKGROUP_SIZE) {
            sh_q_tile_nope[q * QK_NOPE_DIM + d] = select(Scalar(0.0), in_q[q_row + d], valid_q);
        }
        for (var r = tid; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
            sh_q_tile_rope[q * QK_ROPE_DIM + r] =
                select(Scalar(0.0), in_q[q_row + QK_NOPE_DIM + r], valid_q);
        }
    }
//!else
    let valid_q = valid_head && (q_base_tok < params.num_tokens);
    let q_row = select(0u, q_base_tok, valid_q) * Q_TOK_STRIDE + head * QK_HEAD_DIM;
    load_staged_query(tid, q_row, valid_q);
    for (var d = tid + WORKGROUP_SIZE; d < QK_NOPE_DIM; d = d + WORKGROUP_SIZE) {
        sh_q_nope[d] = select(Scalar(0.0), in_q[q_row + d], valid_q);
    }
    for (var r = tid + WORKGROUP_SIZE; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
        sh_q_rope[r] = select(Scalar(0.0), in_q[q_row + QK_NOPE_DIM + r], valid_q);
    }
//!endif
    workgroupBarrier();
}

/// Register-cached `Br = TILE_Q`, `Bc = TILE_KV` absorbed FlashAttention over `kv_cache`.
/// Each `kv_cache` latent row is loaded ONCE per `TILE_Q` queries and reused for both `Q·K` and `P·V`.
fn mla_prefill_online_softmax_tiled(
    tid: u32,
    q_base_tok: u32,
    valid_head: bool,
    my_qc: ptr<function, array<f32, TILE_Q * ELEMENTS_PER_THREAD>>,
    my_qr: ptr<function, array<f32, TILE_Q>>,
    lat_acc: ptr<function, array<f32, TILE_Q * ELEMENTS_PER_THREAD>>,
    l_out: ptr<function, array<f32, TILE_Q>>,
//!if SUBGROUP
    sg_lane: u32,
    sg_size: u32,
//!endif
) {
    let past_len = params.past_len;
    let total_seq = past_len + params.num_tokens;
    var m_i: array<f32, TILE_Q>;
    var l_i: array<f32, TILE_Q>;
    var q_causal: array<u32, TILE_Q>;
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        m_i[q] = INITIAL_MAX_SCORE;
        l_i[q] = 0.0;
        let q_tok = q_base_tok + q;
        let q_ok = valid_head && (q_tok < params.num_tokens);
        q_causal[q] = select(0u, min(total_seq, past_len + q_tok + 1u), q_ok);
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            (*lat_acc)[q * ELEMENTS_PER_THREAD + sub] = 0.0;
        }
    }

    let wg_has_any = valid_head && (q_base_tok < params.num_tokens);
    let last_q_tok = min(q_base_tok + TILE_Q, params.num_tokens) - select(0u, 1u, wg_has_any);
    let max_causal_len = select(0u, min(total_seq, past_len + last_q_tok + 1u), wg_has_any);
//!if SUBGROUP
    let use_sg_reduce = (sg_size >= 16u) && (sg_size <= WORKGROUP_SIZE) && ((WORKGROUP_SIZE % sg_size) == 0u);
    let num_sgs = select(1u, WORKGROUP_SIZE / sg_size, use_sg_reduce);
    let sg_id = select(0u, tid / sg_size, use_sg_reduce);
//!endif

    var kv_lat: array<f32, TILE_KV * ELEMENTS_PER_THREAD>;
    var kv_rope: array<f32, TILE_KV>;

    for (var kv_base = 0u; kv_base < max_causal_len; kv_base = kv_base + TILE_KV) {
        let tile_count = min(TILE_KV, max_causal_len - kv_base);

        // Load each KV latent row ONCE into thread-private registers, shared across all TILE_Q queries
        // and reused for both score dot products and weighted value accumulation.
        for (var s = 0u; s < TILE_KV; s = s + 1u) {
            kv_rope[s] = 0.0;
            let row_ok = s < tile_count;
            let cache_row = select(0u, kv_base + s, row_ok) * LATENT_CACHE_DIM;
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                let k_idx = tid + sub * WORKGROUP_SIZE;
                var val: f32 = 0.0;
                if (row_ok && k_idx < KV_LORA_RANK) {
                    val = f32(kv_cache[cache_row + k_idx]);
                }
                kv_lat[s * ELEMENTS_PER_THREAD + sub] = val;
            }
            if (row_ok && tid < QK_ROPE_DIM) {
                kv_rope[s] = f32(kv_cache[cache_row + KV_LORA_RANK + tid]);
            }
        }

//!if SUBGROUP
        if (use_sg_reduce) {
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                let q_off = q * ELEMENTS_PER_THREAD;
                let qr_val = (*my_qr)[q];
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    var partial: f32 = 0.0;
                    let s_off = s * ELEMENTS_PER_THREAD;
                    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                        partial = fma((*my_qc)[q_off + sub], kv_lat[s_off + sub], partial);
                    }
                    if (tid < QK_ROPE_DIM) {
                        partial = fma(qr_val, kv_rope[s], partial);
                    }
                    let sg_sum = subgroupAdd(partial);
                    if (sg_lane == 0u) {
                        sh_tile_dots[(q * TILE_KV + s) * num_sgs + sg_id] = sg_sum;
                    }
                }
            }
            workgroupBarrier();
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                let c_len = q_causal[q];
                if (kv_base < c_len) {
                    var q_scores: array<f32, TILE_KV>;
                    var tile_max = m_i[q];
                    for (var s = 0u; s < tile_count; s = s + 1u) {
                        var total: f32 = 0.0;
                        let base_idx = (q * TILE_KV + s) * num_sgs;
                        for (var g = 0u; g < num_sgs; g = g + 1u) {
                            total = total + sh_tile_dots[base_idx + g];
                        }
                        let sc = total * params.scale;
                        q_scores[s] = sc;
                        if (kv_base + s < c_len) {
                            tile_max = max(tile_max, sc);
                        }
                    }
                    let tile_alpha = exp(m_i[q] - tile_max);
                    l_i[q] = l_i[q] * tile_alpha;
                    m_i[q] = tile_max;
                    let q_off = q * ELEMENTS_PER_THREAD;
                    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                        (*lat_acc)[q_off + sub] = (*lat_acc)[q_off + sub] * tile_alpha;
                    }
                    for (var s = 0u; s < tile_count; s = s + 1u) {
                        if (kv_base + s < c_len) {
                            let beta = exp(q_scores[s] - tile_max);
                            l_i[q] = l_i[q] + beta;
                            let s_off = s * ELEMENTS_PER_THREAD;
                            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                                (*lat_acc)[q_off + sub] =
                                    fma(beta, kv_lat[s_off + sub], (*lat_acc)[q_off + sub]);
                            }
                        }
                    }
                }
            }
            workgroupBarrier();
            continue;
        }
//!endif

        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            let q_off = q * ELEMENTS_PER_THREAD;
            let qr_val = (*my_qr)[q];
            for (var s = 0u; s < TILE_KV; s = s + 1u) {
                var partial: f32 = 0.0;
                if (s < tile_count) {
                    let s_off = s * ELEMENTS_PER_THREAD;
                    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                        partial = fma((*my_qc)[q_off + sub], kv_lat[s_off + sub], partial);
                    }
                    if (tid < QK_ROPE_DIM) {
                        partial = fma(qr_val, kv_rope[s], partial);
                    }
                }
                sh_tile_dots[s * WORKGROUP_SIZE + tid] = partial;
            }
            reduce_tile_dots_shared(tid, tile_count, q * EXP_TILE_KV);
        }

        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            let c_len = q_causal[q];
            if (kv_base < c_len) {
                let sc_base = q * EXP_TILE_KV;
                var tile_max = m_i[q];
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    if (kv_base + s < c_len) {
                        tile_max = max(tile_max, sh_tile_scores[sc_base + s]);
                    }
                }
                let tile_alpha = exp(m_i[q] - tile_max);
                l_i[q] = l_i[q] * tile_alpha;
                m_i[q] = tile_max;
                let q_off = q * ELEMENTS_PER_THREAD;
                for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                    (*lat_acc)[q_off + sub] = (*lat_acc)[q_off + sub] * tile_alpha;
                }
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    if (kv_base + s < c_len) {
                        let beta = exp(sh_tile_scores[sc_base + s] - tile_max);
                        l_i[q] = l_i[q] + beta;
                        let s_off = s * ELEMENTS_PER_THREAD;
                        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                            (*lat_acc)[q_off + sub] =
                                fma(beta, kv_lat[s_off + sub], (*lat_acc)[q_off + sub]);
                        }
                    }
                }
            }
        }
    }

    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        (*l_out)[q] = l_i[q];
    }
}

//!if Q4_KV_B
//!if TILE_Q > 1
/// Coalesced 4-bit `W_UK` absorption sharing each loaded Q4 weight word across `TILE_Q` queries.
fn mla_q4_absorb_uk_tiled(
    tid: u32,
    k_proj_base: u32,
    my_qc: ptr<function, array<f32, TILE_Q * ELEMENTS_PER_THREAD>>,
) {
    if (WORKGROUP_SIZE == 128u && MLA_Q4_WORDS_PER_ROW == 64u && (QK_NOPE_DIM & 1u) == 0u) {
        let w = tid & 63u;
        let half = tid >> 6u;
        let g = w >> 3u;
        var acc_lo: array<vec4<f32>, TILE_Q>;
        var acc_hi: array<vec4<f32>, TILE_Q>;
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            acc_lo[q] = vec4<f32>(0.0);
            acc_hi[q] = vec4<f32>(0.0);
        }

        for (var pair = 0u; pair < (QK_NOPE_DIM >> 1u); pair = pair + 1u) {
            let i = (pair << 1u) + half;
            let row = k_proj_base + i;
            let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
            let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + g];
            let sc = bitcast<f32>(sb << 16u);
            let bi = bitcast<f32>(sb & 0xFFFF0000u);
            let w_lo = vec4<f32>(
                f32(packed & 0xFu) * sc + bi,
                f32((packed >> 4u) & 0xFu) * sc + bi,
                f32((packed >> 8u) & 0xFu) * sc + bi,
                f32((packed >> 12u) & 0xFu) * sc + bi,
            );
            let w_hi = vec4<f32>(
                f32((packed >> 16u) & 0xFu) * sc + bi,
                f32((packed >> 20u) & 0xFu) * sc + bi,
                f32((packed >> 24u) & 0xFu) * sc + bi,
                f32((packed >> 28u) & 0xFu) * sc + bi,
            );
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                let qv = f32(sh_q_tile_nope[q * QK_NOPE_DIM + i]);
                acc_lo[q] = fma(vec4<f32>(qv), w_lo, acc_lo[q]);
                acc_hi[q] = fma(vec4<f32>(qv), w_hi, acc_hi[q]);
            }
        }

        let col_base = w * 8u;
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            if (half == 0u) {
                qc[col_base + 0u] = Scalar(acc_lo[q].x);
                qc[col_base + 1u] = Scalar(acc_lo[q].y);
                qc[col_base + 2u] = Scalar(acc_lo[q].z);
                qc[col_base + 3u] = Scalar(acc_lo[q].w);
                qc[col_base + 4u] = Scalar(acc_hi[q].x);
                qc[col_base + 5u] = Scalar(acc_hi[q].y);
                qc[col_base + 6u] = Scalar(acc_hi[q].z);
                qc[col_base + 7u] = Scalar(acc_hi[q].w);
            }
            workgroupBarrier();
            if (half == 1u) {
                qc[col_base + 0u] = Scalar(f32(qc[col_base + 0u]) + acc_lo[q].x);
                qc[col_base + 1u] = Scalar(f32(qc[col_base + 1u]) + acc_lo[q].y);
                qc[col_base + 2u] = Scalar(f32(qc[col_base + 2u]) + acc_lo[q].z);
                qc[col_base + 3u] = Scalar(f32(qc[col_base + 3u]) + acc_lo[q].w);
                qc[col_base + 4u] = Scalar(f32(qc[col_base + 4u]) + acc_hi[q].x);
                qc[col_base + 5u] = Scalar(f32(qc[col_base + 5u]) + acc_hi[q].y);
                qc[col_base + 6u] = Scalar(f32(qc[col_base + 6u]) + acc_hi[q].z);
                qc[col_base + 7u] = Scalar(f32(qc[col_base + 7u]) + acc_hi[q].w);
            }
            workgroupBarrier();
            for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
                let k_idx = tid + sub * WORKGROUP_SIZE;
                (*my_qc)[q * ELEMENTS_PER_THREAD + sub] =
                    select(0.0, f32(qc[min(k_idx, KV_LORA_RANK - 1u)]), k_idx < KV_LORA_RANK);
            }
            workgroupBarrier();
        }
        return;
    }

    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        for (var d = tid; d < QK_NOPE_DIM; d = d + WORKGROUP_SIZE) {
            sh_q_nope[d] = sh_q_tile_nope[q * QK_NOPE_DIM + d];
        }
        workgroupBarrier();
        mla_q4_absorb_uk(tid, k_proj_base);
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            let k_idx = tid + sub * WORKGROUP_SIZE;
            (*my_qc)[q * ELEMENTS_PER_THREAD + sub] =
                select(0.0, f32(qc[min(k_idx, KV_LORA_RANK - 1u)]), k_idx < KV_LORA_RANK);
        }
        workgroupBarrier();
    }
}
//!endif

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_prefill_absorbed_q4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let q_base_tok = wid.y * TILE_Q;
    let valid_head = head < params.num_heads;
    let tid = lid.x;
    let safe_head = select(0u, head, valid_head);
    let k_proj_base = safe_head * HEAD_PROJ_STRIDE;
    let v_proj_base = k_proj_base + QK_NOPE_DIM;

    load_staged_query_tile(tid, safe_head, q_base_tok, valid_head);

    var my_qc: array<f32, TILE_Q * ELEMENTS_PER_THREAD>;
    var my_qr: array<f32, TILE_Q>;
//!if TILE_Q > 1
    mla_q4_absorb_uk_tiled(tid, k_proj_base, &my_qc);
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let q_ok = valid_head && (q_base_tok + q < params.num_tokens);
        my_qr[q] = select(0.0, f32(sh_q_tile_rope[q * QK_ROPE_DIM + min(tid, QK_ROPE_DIM - 1u)]), q_ok && tid < QK_ROPE_DIM);
    }
//!else
    mla_q4_absorb_uk(tid, k_proj_base);
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        let k_idx = tid + sub * WORKGROUP_SIZE;
        my_qc[sub] = select(0.0, f32(qc[min(k_idx, KV_LORA_RANK - 1u)]), k_idx < KV_LORA_RANK);
    }
    my_qr[0] = select(
        0.0,
        f32(sh_q_rope[min(tid, QK_ROPE_DIM - 1u)]),
        valid_head && (q_base_tok < params.num_tokens) && (tid < QK_ROPE_DIM),
    );
//!endif

    var lat_acc: array<f32, TILE_Q * ELEMENTS_PER_THREAD>;
    var l_out: array<f32, TILE_Q>;
    mla_prefill_online_softmax_tiled(
        tid,
        q_base_tok,
        valid_head,
        &my_qc,
        &my_qr,
        &lat_acc,
        &l_out,
//!if SUBGROUP
        sg_lane,
        sg_size,
//!endif
    );

    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let q_tok = q_base_tok + q;
        let q_valid = valid_head && (q_tok < params.num_tokens);
        let inv_sum_exp = 1.0 / (l_out[q] + EPS_SUM);
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            let k_idx = tid + sub * WORKGROUP_SIZE;
            if (k_idx < KV_LORA_RANK) {
                c_weighted[k_idx] = Scalar(lat_acc[q * ELEMENTS_PER_THREAD + sub] * inv_sum_exp);
            }
        }
        workgroupBarrier();
        let out_base = select(0u, q_tok, q_valid) * OUT_TOK_STRIDE + safe_head * V_HEAD_DIM;
//!if SUBGROUP
        mla_q4_lower_uv(tid, v_proj_base, out_base, q_valid, sg_size);
//!else
        mla_q4_lower_uv(tid, v_proj_base, out_base, q_valid);
//!endif
        workgroupBarrier();
    }
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_prefill_absorbed_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let q_base_tok = wid.y * TILE_Q;
    let valid_head = head < params.num_heads;
    let tid = lid.x;

    let safe_head = select(0u, head, valid_head);
    let k_proj_base = safe_head * HEAD_PROJ_STRIDE;
    let v_proj_base = k_proj_base + QK_NOPE_DIM;

    load_staged_query_tile(tid, safe_head, q_base_tok, valid_head);

    // Step 1: Coalesced batch-absorb Q_nope[TILE_Q, 128] x W_UK[128, 512] -> my_qc[TILE_Q, 4]
    var my_qc: array<f32, TILE_Q * ELEMENTS_PER_THREAD>;
    var my_qr: array<f32, TILE_Q>;
    for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
        let k_idx = tid + sub * WORKGROUP_SIZE;
        var dots: array<f32, TILE_Q>;
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            dots[q] = 0.0;
        }
        if (valid_head && k_idx < KV_LORA_RANK) {
            for (var i = 0u; i < QK_NOPE_DIM; i = i + 1u) {
                let w = f32(kv_b_proj[(k_proj_base + i) * KV_LORA_RANK + k_idx]);
//!if TILE_Q > 1
                for (var q = 0u; q < TILE_Q; q = q + 1u) {
                    dots[q] = fma(f32(sh_q_tile_nope[q * QK_NOPE_DIM + i]), w, dots[q]);
                }
//!else
                dots[0] = fma(f32(sh_q_nope[i]), w, dots[0]);
//!endif
            }
        }
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            my_qc[q * ELEMENTS_PER_THREAD + sub] = dots[q];
        }
    }
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let q_ok = valid_head && (q_base_tok + q < params.num_tokens);
//!if TILE_Q > 1
        my_qr[q] = select(0.0, f32(sh_q_tile_rope[q * QK_ROPE_DIM + min(tid, QK_ROPE_DIM - 1u)]), q_ok && tid < QK_ROPE_DIM);
//!else
        my_qr[q] = select(0.0, f32(sh_q_rope[min(tid, QK_ROPE_DIM - 1u)]), q_ok && tid < QK_ROPE_DIM);
//!endif
    }

    // Step 2: Register-cached Br x Bc online-softmax FlashAttention over latent KV tiles
    var lat_acc: array<f32, TILE_Q * ELEMENTS_PER_THREAD>;
    var l_out: array<f32, TILE_Q>;
    mla_prefill_online_softmax_tiled(
        tid,
        q_base_tok,
        valid_head,
        &my_qc,
        &my_qr,
        &lat_acc,
        &l_out,
//!if SUBGROUP
        sg_lane,
        sg_size,
//!endif
    );

    // Step 3: Coalesced 16-lane cluster W_UV projection -> attn_out[T, 2048]
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let q_tok = q_base_tok + q;
        let q_valid = valid_head && (q_tok < params.num_tokens);
        let inv_sum_exp = 1.0 / (l_out[q] + EPS_SUM);
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            let k_idx = tid + sub * WORKGROUP_SIZE;
            if (k_idx < KV_LORA_RANK) {
                c_weighted[k_idx] = Scalar(lat_acc[q * ELEMENTS_PER_THREAD + sub] * inv_sum_exp);
            }
        }
        workgroupBarrier();
        let out_base = select(0u, q_tok, q_valid) * OUT_TOK_STRIDE + safe_head * V_HEAD_DIM;
//!if SUBGROUP
        mla_dense_lower_uv(tid, v_proj_base, out_base, V_HEAD_DIM, V_HEAD_DIM, q_valid, sg_size);
//!else
        mla_dense_lower_uv(tid, v_proj_base, out_base, V_HEAD_DIM, V_HEAD_DIM, q_valid);
//!endif
        workgroupBarrier();
    }
}

/// Expands latent KV history `kv_cache[0..total_seq, 0..512]` through `kv_b_proj[4096, 512]`
/// into `out_attn` (used as expanded KV buffer `[total_seq, 4096]`) when `num_tokens >= 170`.
/// When `TILE_Q > 1`, shares each `kv_b_proj` read across `TILE_Q` KV tokens using K-sliced staging
/// inside `c_weighted` (zero extra workgroup memory, `TILE_Q`x lower weight traffic).
@compute @workgroup_size(WORKGROUP_SIZE)
fn kv_b_proj_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let col_block = wid.x;
    let kv_pos_base = wid.y * TILE_Q;
    let tid = lid.x;
    let total_seq = params.past_len + params.num_tokens;
    let row_base = col_block * WORKGROUP_SIZE;
    let rem_rows = select(0u, TOTAL_EXPANDED_DIM - row_base, row_base < TOTAL_EXPANDED_DIM);
    let row_count = min(WORKGROUP_SIZE, rem_rows);
    let valid_col = row_base < TOTAL_EXPANDED_DIM;
    let safe_row_base = select(0u, row_base, valid_col);

//!if TILE_Q > 1
    let k_slice = KV_LORA_RANK / TILE_Q;
    if (WORKGROUP_SIZE >= 16u && (k_slice * TILE_Q == KV_LORA_RANK) && (k_slice % 16u == 0u)) {
        let num_clusters = WORKGROUP_SIZE >> 4u;
        let cluster = tid >> 4u;
        let lane = tid & 15u;
        let in_cluster = cluster < num_clusters;
        let rows_per_step = num_clusters * 2u;
        let total_steps = (WORKGROUP_SIZE + rows_per_step - 1u) / rows_per_step;

        for (var uv_step = 0u; uv_step < total_steps; uv_step = uv_step + 1u) {
            let d0 = uv_step * rows_per_step + (cluster << 1u);
            let d1 = d0 + 1u;
            let active_d0 = valid_col && in_cluster && d0 < row_count;
            let active_d1 = active_d0 && (d1 < row_count);
            let r0 = (safe_row_base + select(0u, d0, active_d0)) * KV_LORA_RANK;
            let r1 = (safe_row_base + select(0u, d1, active_d1)) * KV_LORA_RANK;

            var acc0: array<f32, TILE_Q>;
            var acc1: array<f32, TILE_Q>;
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                acc0[q] = 0.0;
                acc1[q] = 0.0;
            }

            for (var kb = 0u; kb < KV_LORA_RANK; kb = kb + k_slice) {
                for (var q = 0u; q < TILE_Q; q = q + 1u) {
                    let kv_pos = kv_pos_base + q;
                    let valid_pos = kv_pos < total_seq;
                    let cache_row = select(0u, kv_pos, valid_pos) * LATENT_CACHE_DIM + kb;
                    for (var kl = tid; kl < k_slice; kl = kl + WORKGROUP_SIZE) {
                        c_weighted[q * k_slice + kl] =
                            select(Scalar(0.0), kv_cache[cache_row + kl], valid_pos);
                    }
                }
                workgroupBarrier();

                if (active_d0) {
                    for (var kl = lane; kl < k_slice; kl = kl + 16u) {
                        let k_glob = kb + kl;
                        let w0 = f32(kv_b_proj[r0 + k_glob]);
                        let w1 = select(0.0, f32(kv_b_proj[r1 + k_glob]), active_d1);
                        for (var q = 0u; q < TILE_Q; q = q + 1u) {
                            let cw = f32(c_weighted[q * k_slice + kl]);
                            acc0[q] = fma(w0, cw, acc0[q]);
                            if (active_d1) {
                                acc1[q] = fma(w1, cw, acc1[q]);
                            }
                        }
                    }
                }
                workgroupBarrier();
            }

            for (var q = 0u; q < TILE_Q; q = q + 1u) {
//!if SUBGROUP
                var sum0 = 0.0f;
                var sum1 = 0.0f;
                if (sg_size >= 16u && (sg_size & 15u) == 0u) {
                    sum0 = mla_uv_sum16(acc0[q]);
                    sum1 = mla_uv_sum16(acc1[q]);
                } else {
                    let red = mla_uv_shared_reduce16(tid, lane, acc0[q], acc1[q]);
                    sum0 = red.x;
                    sum1 = red.y;
                }
//!else
                let red = mla_uv_shared_reduce16(tid, lane, acc0[q], acc1[q]);
                let sum0 = red.x;
                let sum1 = red.y;
//!endif
                let kv_pos = kv_pos_base + q;
                let write_row = (kv_pos < total_seq) && active_d0 && (lane == 0u);
                if (write_row) {
                    let out_base = kv_pos * TOTAL_EXPANDED_DIM + safe_row_base;
                    out_attn[out_base + d0] = Scalar(sum0);
                    out_attn[out_base + select(d0, d1, active_d1)] =
                        Scalar(select(sum0, sum1, active_d1));
                }
            }
        }
        return;
    }
//!endif

    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        let kv_pos = kv_pos_base + q;
        let valid_wg = (kv_pos < total_seq) && valid_col;
        let cache_row = select(0u, kv_pos, valid_wg) * LATENT_CACHE_DIM;
        for (var sub = 0u; sub < ELEMENTS_PER_THREAD; sub = sub + 1u) {
            let k_idx = tid + sub * WORKGROUP_SIZE;
            if (k_idx < KV_LORA_RANK) {
                c_weighted[k_idx] = select(Scalar(0.0), kv_cache[cache_row + k_idx], valid_wg);
            }
        }
        workgroupBarrier();
        let out_base = select(0u, kv_pos, valid_wg) * TOTAL_EXPANDED_DIM + safe_row_base;
//!if SUBGROUP
        mla_dense_lower_uv(tid, safe_row_base, out_base, row_count, WORKGROUP_SIZE, valid_wg, sg_size);
//!else
        mla_dense_lower_uv(tid, safe_row_base, out_base, row_count, WORKGROUP_SIZE, valid_wg);
//!endif
        workgroupBarrier();
    }
}

/// Evaluates multi-token causal attention over pre-expanded KV (`kv_b_proj` output in binding 2)
/// and cached rotary keys (`kv_cache` in binding 1) when `num_tokens >= 170`.
///
/// Workgroup-cooperative Q·K dot product eliminates the 128x redundant per-thread QK loop,
/// and `TILE_Q` shares each loaded expanded K and V row across `TILE_Q` query tokens.
@compute @workgroup_size(WORKGROUP_SIZE)
fn mla_prefill_expanded_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let q_base_tok = wid.y * TILE_Q;
    let valid_head = head < params.num_heads;
    let safe_head = select(0u, head, valid_head);
    let tid = lid.x;

    load_staged_query_tile(tid, safe_head, q_base_tok, valid_head);

    let past_len = params.past_len;
    let total_seq = past_len + params.num_tokens;
    let head_offset = safe_head * HEAD_PROJ_STRIDE;

    var m_i: array<f32, TILE_Q>;
    var l_i: array<f32, TILE_Q>;
    var v_acc: array<f32, TILE_Q>;
    var q_causal: array<u32, TILE_Q>;
    var my_qn: array<f32, TILE_Q>;
    var my_qr: array<f32, TILE_Q>;
    for (var q = 0u; q < TILE_Q; q = q + 1u) {
        m_i[q] = INITIAL_MAX_SCORE;
        l_i[q] = 0.0;
        v_acc[q] = 0.0;
        let q_tok = q_base_tok + q;
        let q_ok = valid_head && (q_tok < params.num_tokens);
        q_causal[q] = select(0u, min(total_seq, past_len + q_tok + 1u), q_ok);
//!if TILE_Q > 1
        my_qn[q] = select(0.0, f32(sh_q_tile_nope[q * QK_NOPE_DIM + min(tid, QK_NOPE_DIM - 1u)]), q_ok && tid < QK_NOPE_DIM);
        my_qr[q] = select(0.0, f32(sh_q_tile_rope[q * QK_ROPE_DIM + min(tid, QK_ROPE_DIM - 1u)]), q_ok && tid < QK_ROPE_DIM);
//!else
        my_qn[q] = select(0.0, f32(sh_q_nope[min(tid, QK_NOPE_DIM - 1u)]), q_ok && tid < QK_NOPE_DIM);
        my_qr[q] = select(0.0, f32(sh_q_rope[min(tid, QK_ROPE_DIM - 1u)]), q_ok && tid < QK_ROPE_DIM);
//!endif
    }

    let wg_has_any = valid_head && (q_base_tok < params.num_tokens);
    let last_q_tok = min(q_base_tok + TILE_Q, params.num_tokens) - select(0u, 1u, wg_has_any);
    let max_causal_len = select(0u, min(total_seq, past_len + last_q_tok + 1u), wg_has_any);
    let fast_single_lane_k = (QK_NOPE_DIM <= WORKGROUP_SIZE) && (QK_ROPE_DIM <= WORKGROUP_SIZE);
//!if SUBGROUP
    let use_sg_reduce = (sg_size >= 16u) && (sg_size <= WORKGROUP_SIZE) && ((WORKGROUP_SIZE % sg_size) == 0u);
    let num_sgs = select(1u, WORKGROUP_SIZE / sg_size, use_sg_reduce);
    let sg_id = select(0u, tid / sg_size, use_sg_reduce);
//!endif

    for (var kv_base = 0u; kv_base < max_causal_len; kv_base = kv_base + EXP_TILE_KV) {
        let tile_count = min(EXP_TILE_KV, max_causal_len - kv_base);

//!if SUBGROUP
        if (use_sg_reduce) {
            for (var s = 0u; s < tile_count; s = s + 1u) {
                let kv_pos = kv_base + s;
                let exp_base = kv_pos * TOTAL_EXPANDED_DIM + head_offset;
                let cache_row = kv_pos * LATENT_CACHE_DIM;
                var partials: array<f32, TILE_Q>;
                for (var q = 0u; q < TILE_Q; q = q + 1u) {
                    partials[q] = 0.0;
                }
                if (fast_single_lane_k) {
                    let kn = select(0.0, f32(kv_b_proj[exp_base + min(tid, QK_NOPE_DIM - 1u)]), tid < QK_NOPE_DIM);
                    let kr = select(0.0, f32(kv_cache[cache_row + KV_LORA_RANK + min(tid, QK_ROPE_DIM - 1u)]), tid < QK_ROPE_DIM);
                    for (var q = 0u; q < TILE_Q; q = q + 1u) {
                        partials[q] = fma(my_qr[q], kr, my_qn[q] * kn);
                    }
                } else {
                    for (var i = tid; i < QK_NOPE_DIM; i = i + WORKGROUP_SIZE) {
                        let kn = f32(kv_b_proj[exp_base + i]);
                        for (var q = 0u; q < TILE_Q; q = q + 1u) {
//!if TILE_Q > 1
                            let qv = f32(sh_q_tile_nope[q * QK_NOPE_DIM + i]);
//!else
                            let qv = f32(sh_q_nope[i]);
//!endif
                            partials[q] = fma(qv, kn, partials[q]);
                        }
                    }
                    for (var r = tid; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
                        let kr = f32(kv_cache[cache_row + KV_LORA_RANK + r]);
                        for (var q = 0u; q < TILE_Q; q = q + 1u) {
//!if TILE_Q > 1
                            let qr = f32(sh_q_tile_rope[q * QK_ROPE_DIM + r]);
//!else
                            let qr = f32(sh_q_rope[r]);
//!endif
                            partials[q] = fma(qr, kr, partials[q]);
                        }
                    }
                }
                for (var q = 0u; q < TILE_Q; q = q + 1u) {
                    let sg_sum = subgroupAdd(partials[q]);
                    if (sg_lane == 0u) {
                        sh_tile_dots[(q * EXP_TILE_KV + s) * num_sgs + sg_id] = sg_sum;
                    }
                }
            }
            workgroupBarrier();

            var q_betas: array<f32, TILE_Q * EXP_TILE_KV>;
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                let c_len = q_causal[q];
                if (kv_base < c_len) {
                    var q_scores: array<f32, EXP_TILE_KV>;
                    var tile_max = m_i[q];
                    for (var s = 0u; s < tile_count; s = s + 1u) {
                        var total: f32 = 0.0;
                        let base_idx = (q * EXP_TILE_KV + s) * num_sgs;
                        for (var g = 0u; g < num_sgs; g = g + 1u) {
                            total = total + sh_tile_dots[base_idx + g];
                        }
                        let sc = total * params.scale;
                        q_scores[s] = sc;
                        if (kv_base + s < c_len) {
                            tile_max = max(tile_max, sc);
                        }
                    }
                    let tile_alpha = exp(m_i[q] - tile_max);
                    l_i[q] = l_i[q] * tile_alpha;
                    m_i[q] = tile_max;
                    v_acc[q] = v_acc[q] * tile_alpha;
                    for (var s = 0u; s < tile_count; s = s + 1u) {
                        var beta: f32 = 0.0;
                        if (kv_base + s < c_len) {
                            beta = exp(q_scores[s] - tile_max);
                            l_i[q] = l_i[q] + beta;
                        }
                        q_betas[q * EXP_TILE_KV + s] = beta;
                    }
                } else {
                    for (var s = 0u; s < tile_count; s = s + 1u) {
                        q_betas[q * EXP_TILE_KV + s] = 0.0;
                    }
                }
            }
            if (tid < V_HEAD_DIM) {
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    let exp_base = (kv_base + s) * TOTAL_EXPANDED_DIM + head_offset;
                    let v_val = f32(kv_b_proj[exp_base + QK_NOPE_DIM + tid]);
                    for (var q = 0u; q < TILE_Q; q = q + 1u) {
                        v_acc[q] = fma(q_betas[q * EXP_TILE_KV + s], v_val, v_acc[q]);
                    }
                }
            }
            workgroupBarrier();
            continue;
        }
//!endif

        // Portable shared-memory reduction fallback (reduces TILE_KV = 4 KV positions per half-tile).
        for (var half_off = 0u; half_off < EXP_TILE_KV; half_off = half_off + TILE_KV) {
            let sub_count = select(0u, min(TILE_KV, tile_count - half_off), half_off < tile_count);
            for (var q = 0u; q < TILE_Q; q = q + 1u) {
                for (var s = 0u; s < TILE_KV; s = s + 1u) {
                    var partial: f32 = 0.0;
                    if (s < sub_count) {
                        let kv_pos = kv_base + half_off + s;
                        let exp_base = kv_pos * TOTAL_EXPANDED_DIM + head_offset;
                        let cache_row = kv_pos * LATENT_CACHE_DIM;
                        if (fast_single_lane_k) {
                            let kn = select(0.0, f32(kv_b_proj[exp_base + min(tid, QK_NOPE_DIM - 1u)]), tid < QK_NOPE_DIM);
                            let kr = select(0.0, f32(kv_cache[cache_row + KV_LORA_RANK + min(tid, QK_ROPE_DIM - 1u)]), tid < QK_ROPE_DIM);
                            partial = fma(my_qr[q], kr, my_qn[q] * kn);
                        } else {
                            for (var i = tid; i < QK_NOPE_DIM; i = i + WORKGROUP_SIZE) {
//!if TILE_Q > 1
                                let qv = f32(sh_q_tile_nope[q * QK_NOPE_DIM + i]);
//!else
                                let qv = f32(sh_q_nope[i]);
//!endif
                                partial = fma(qv, f32(kv_b_proj[exp_base + i]), partial);
                            }
                            for (var r = tid; r < QK_ROPE_DIM; r = r + WORKGROUP_SIZE) {
//!if TILE_Q > 1
                                let qr = f32(sh_q_tile_rope[q * QK_ROPE_DIM + r]);
//!else
                                let qr = f32(sh_q_rope[r]);
//!endif
                                partial = fma(qr, f32(kv_cache[cache_row + KV_LORA_RANK + r]), partial);
                            }
                        }
                    }
                    sh_tile_dots[s * WORKGROUP_SIZE + tid] = partial;
                }
                reduce_tile_dots_shared(tid, sub_count, q * EXP_TILE_KV + half_off);
            }
        }

        var q_betas_fb: array<f32, TILE_Q * EXP_TILE_KV>;
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            let c_len = q_causal[q];
            if (kv_base < c_len) {
                let sc_base = q * EXP_TILE_KV;
                var tile_max = m_i[q];
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    if (kv_base + s < c_len) {
                        tile_max = max(tile_max, sh_tile_scores[sc_base + s]);
                    }
                }
                let tile_alpha = exp(m_i[q] - tile_max);
                l_i[q] = l_i[q] * tile_alpha;
                m_i[q] = tile_max;
                v_acc[q] = v_acc[q] * tile_alpha;
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    var beta: f32 = 0.0;
                    if (kv_base + s < c_len) {
                        beta = exp(sh_tile_scores[sc_base + s] - tile_max);
                        l_i[q] = l_i[q] + beta;
                    }
                    q_betas_fb[q * EXP_TILE_KV + s] = beta;
                }
            } else {
                for (var s = 0u; s < tile_count; s = s + 1u) {
                    q_betas_fb[q * EXP_TILE_KV + s] = 0.0;
                }
            }
        }
        if (tid < V_HEAD_DIM) {
            for (var s = 0u; s < tile_count; s = s + 1u) {
                let exp_base = (kv_base + s) * TOTAL_EXPANDED_DIM + head_offset;
                let v_val = f32(kv_b_proj[exp_base + QK_NOPE_DIM + tid]);
                for (var q = 0u; q < TILE_Q; q = q + 1u) {
                    v_acc[q] = fma(q_betas_fb[q * EXP_TILE_KV + s], v_val, v_acc[q]);
                }
            }
        }
        workgroupBarrier();
    }

    if (valid_head && tid < V_HEAD_DIM) {
        for (var q = 0u; q < TILE_Q; q = q + 1u) {
            let q_tok = q_base_tok + q;
            if (q_tok < params.num_tokens) {
                let inv_sum_exp = 1.0 / (l_i[q] + EPS_SUM);
                out_attn[q_tok * OUT_TOK_STRIDE + safe_head * V_HEAD_DIM + tid] =
                    Scalar(v_acc[q] * inv_sum_exp);
            }
        }
    }
}
//!endif
