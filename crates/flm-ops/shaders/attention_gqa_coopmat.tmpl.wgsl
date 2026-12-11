/*! ---
name: attention_gqa_coopmat
description: "CoopMat-tiled FlashAttention GQA prefill kernel with causal block-mask skipping (ALL_MASKED / UNMASKED / PARTIAL) and full-f32 two-stage online softmax accumulation."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - TILE_BR = u32
  - TILE_BC = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, TILE_BR: 16, TILE_BC: 16 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, TILE_BR: 16, TILE_BC: 16 }
--- */

struct AttentionGqaParams {
    seq_len: u32, num_heads: u32,
    num_kv_heads: u32, head_dim: u32,
    scale: f32, softcap: f32,
    sliding_window: u32, mask_opt_skip_flags: u32,
}

const FA_PARTIAL_TILE: u32 = 0u;
const FA_ALL_MASKED_TILE: u32 = 1u;
const FA_UNMASKED_TILE: u32 = 2u;
const FA_MAX_HEAD_DIM: u32 = 256u;
const FA_TILE_ELEMS: u32 = TILE_BR * TILE_BC;
const FA_COLS_PER_THREAD: u32 = (FA_MAX_HEAD_DIM + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
const FA_ACC_ELEMS: u32 = TILE_BR * FA_COLS_PER_THREAD;
const FA_INIT_MAX: f32 = -1e30;
const FA_INIT_GUARD: f32 = -0.5e30;
const FA_SOFTMAX_EPS: f32 = 1e-20;

var<push_constant> coop_params: AttentionGqaParams;

@group(0) @binding(0) var<storage, read> coop_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> coop_k: array<Scalar>;
@group(0) @binding(2) var<storage, read> coop_v: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> coop_out: array<Scalar>;

var<workgroup> tile_s: array<f32, FA_TILE_ELEMS>;
var<workgroup> row_m_old: array<f32, TILE_BR>;
var<workgroup> row_m_new: array<f32, TILE_BR>;
var<workgroup> row_l: array<f32, TILE_BR>;
var<workgroup> row_rescale: array<f32, TILE_BR>;

fn flash_attn_mask_opt(
    tile_q_start: u32,
    tile_k_start: u32,
    br: u32,
    bc: u32,
    sliding_window: u32,
) -> u32 {
    let q_min = tile_q_start;
    let q_max = tile_q_start + br - 1u;
    let k_min = tile_k_start;
    let k_max = tile_k_start + bc - 1u;

    var status: u32 = FA_PARTIAL_TILE;
    if (k_min > q_max) {
        status = FA_ALL_MASKED_TILE;
    } else if (sliding_window > 0u && q_min >= k_max + sliding_window) {
        status = FA_ALL_MASKED_TILE;
    } else if (k_max <= q_min && (sliding_window == 0u || q_max < k_min + sliding_window)) {
        status = FA_UNMASKED_TILE;
    }
    return status;
}

fn softcap_logit(score: f32, cap: f32) -> f32 {
    var res: f32 = score;
    if (cap > 0.0) {
        let x = clamp(score / cap, -15.0, 15.0);
        let e2x = exp(2.0 * x);
        res = cap * (e2x - 1.0) / (e2x + 1.0);
    }
    return res;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn attention_gqa_coopmat_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head_idx = wid.x;
    let tile_q_idx = wid.y;
    let tid = lid.x;

    let seq_len = coop_params.seq_len;
    let num_heads = coop_params.num_heads;
    let num_kv_heads = coop_params.num_kv_heads;
    let head_dim = min(coop_params.head_dim, FA_MAX_HEAD_DIM);
    if (head_idx >= num_heads || num_kv_heads == 0u) {
        return;
    }

    let tile_q_start = tile_q_idx * TILE_BR;
    if (tile_q_start >= seq_len) {
        return;
    }

    let group_size = num_heads / num_kv_heads;
    let kv_head = head_idx / max(group_size, 1u);
    let q_tok_stride = num_heads * coop_params.head_dim;
    let kv_tok_stride = num_kv_heads * coop_params.head_dim;

    if (tid < TILE_BR) {
        row_m_old[tid] = FA_INIT_MAX;
        row_m_new[tid] = FA_INIT_MAX;
        row_l[tid] = 0.0;
        row_rescale[tid] = 1.0;
    }

    // Running unnormalized output accumulator kept strictly in f32 registers across all KV tiles
    // so Scalar == f16 never truncates mantissa or overflows f16 between tiles (L180.C).
    var acc_tile: array<f32, FA_ACC_ELEMS>;
    for (var ai: u32 = 0u; ai < FA_ACC_ELEMS; ai = ai + 1u) {
        acc_tile[ai] = 0.0;
    }
    workgroupBarrier();

    let num_k_tiles = (seq_len + TILE_BC - 1u) / TILE_BC;
    let allow_skip_masked = (coop_params.mask_opt_skip_flags & FA_ALL_MASKED_TILE) != 0u;
    let allow_fast_unmasked = (coop_params.mask_opt_skip_flags & FA_UNMASKED_TILE) != 0u;

    for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
        let tile_k_start = kt * TILE_BC;
        let tile_status = flash_attn_mask_opt(
            tile_q_start,
            tile_k_start,
            TILE_BR,
            TILE_BC,
            coop_params.sliding_window,
        );

        if (allow_skip_masked && tile_status == FA_ALL_MASKED_TILE) {
            continue;
        }

        // Stage 1: Compute Br x Bc attention score tile S = Q_tile * K_tile^T * scale in f32
        var pair_idx: u32 = tid;
        loop {
            if (pair_idx >= FA_TILE_ELEMS) {
                break;
            }
            let qr = pair_idx / TILE_BC;
            let kc = pair_idx % TILE_BC;
            let q_pos = tile_q_start + qr;
            let k_pos = tile_k_start + kc;

            var score: f32 = FA_INIT_MAX;
            if (q_pos < seq_len && k_pos < seq_len) {
                var masked = false;
                if (!(allow_fast_unmasked && tile_status == FA_UNMASKED_TILE)) {
                    if (k_pos > q_pos) {
                        masked = true;
                    }
                    if (coop_params.sliding_window > 0u && q_pos >= k_pos + coop_params.sliding_window) {
                        masked = true;
                    }
                }
                if (!masked) {
                    let q_base = q_pos * q_tok_stride + head_idx * coop_params.head_dim;
                    let k_base = k_pos * kv_tok_stride + kv_head * coop_params.head_dim;
                    var dot_acc: f32 = 0.0;
                    for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                        dot_acc = dot_acc + f32(coop_q[q_base + d]) * f32(coop_k[k_base + d]);
                    }
                    score = softcap_logit(dot_acc * coop_params.scale, coop_params.softcap);
                }
            }
            tile_s[pair_idx] = score;
            pair_idx = pair_idx + WORKGROUP_SIZE;
        }
        workgroupBarrier();

        // Stage 2: Full-f32 two-stage online softmax update per query row
        if (tid < TILE_BR) {
            let qr = tid;
            let m_prev: f32 = row_m_old[qr];
            var m_curr: f32 = m_prev;
            for (var kc: u32 = 0u; kc < TILE_BC; kc = kc + 1u) {
                let s_val: f32 = tile_s[qr * TILE_BC + kc];
                if (s_val > m_curr) {
                    m_curr = s_val;
                }
            }
            let rescale_prev: f32 = select(0.0, exp(m_prev - m_curr), m_prev > FA_INIT_GUARD);
            var row_sum: f32 = 0.0;
            for (var kc: u32 = 0u; kc < TILE_BC; kc = kc + 1u) {
                let s_val: f32 = tile_s[qr * TILE_BC + kc];
                let p_val: f32 = select(0.0, exp(s_val - m_curr), s_val > FA_INIT_GUARD);
                tile_s[qr * TILE_BC + kc] = p_val;
                row_sum = row_sum + p_val;
            }
            row_m_new[qr] = m_curr;
            row_rescale[qr] = rescale_prev;
            row_l[qr] = rescale_prev * row_l[qr] + row_sum;
            row_m_old[qr] = m_curr;
        }
        workgroupBarrier();

        // Stage 3: Full-f32 accumulate O_tile = diag(rescale) * O_tile + P_tile * V_tile
        for (var qr: u32 = 0u; qr < TILE_BR; qr = qr + 1u) {
            let q_pos = tile_q_start + qr;
            if (q_pos < seq_len) {
                let rescale: f32 = row_rescale[qr];
                let acc_row = qr * FA_COLS_PER_THREAD;
                for (var cs: u32 = 0u; cs < FA_COLS_PER_THREAD; cs = cs + 1u) {
                    let d = tid + cs * WORKGROUP_SIZE;
                    if (d < head_dim) {
                        var acc: f32 = acc_tile[acc_row + cs] * rescale;
                        for (var kc: u32 = 0u; kc < TILE_BC; kc = kc + 1u) {
                            let k_pos = tile_k_start + kc;
                            if (k_pos < seq_len) {
                                let p_val: f32 = tile_s[qr * TILE_BC + kc];
                                let v_base = k_pos * kv_tok_stride + kv_head * coop_params.head_dim;
                                acc = acc + p_val * f32(coop_v[v_base + d]);
                            }
                        }
                        acc_tile[acc_row + cs] = acc;
                    }
                }
            }
        }
        if (kt + 1u < num_k_tiles) {
            workgroupBarrier();
        }
    }

    // Final f32 normalization by 1 / row_l[qr] and single narrowing conversion to Scalar
    for (var qr: u32 = 0u; qr < TILE_BR; qr = qr + 1u) {
        let q_pos = tile_q_start + qr;
        if (q_pos < seq_len) {
            let out_base = q_pos * q_tok_stride + head_idx * coop_params.head_dim;
            let inv_l: f32 = 1.0 / (row_l[qr] + FA_SOFTMAX_EPS);
            let acc_row = qr * FA_COLS_PER_THREAD;
            for (var cs: u32 = 0u; cs < FA_COLS_PER_THREAD; cs = cs + 1u) {
                let d = tid + cs * WORKGROUP_SIZE;
                if (d < head_dim) {
                    let val: f32 = acc_tile[acc_row + cs] * inv_l;
                    coop_out[out_base + d] = Scalar(val);
                }
            }
        }
    }
}
