/*! ---
name: gather_qmm_small_m
description: "Regime A small-batch (M in 2..=8) deduplicated expert-union 4-bit MoE GEMM (L75.I.1) with USE_Q8_1_ACTIVATION specialization (L110.A.2), plus GPU CSR-bucketed large-M MoE prefill kernels (L188.D)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - MAX_M = u32
  - USE_Q8_1_ACTIVATION = bool
  - HAS_PACKED_DOT4 = bool
  - WITH_SLOT_POOL = bool
  - PACKED_SB = bool := false
  - CSR_MODE = u32 := 0
  - ROUTER_MAX_EXPERTS = u32 := 512
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false }
  - { Scalar: f16, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false, PACKED_SB: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: true, PACKED_SB: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 16, USE_Q8_1_ACTIVATION: true, HAS_PACKED_DOT4: true, WITH_SLOT_POOL: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 32, MAX_M: 16, USE_Q8_1_ACTIVATION: true, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false, PACKED_SB: false, CSR_MODE: 3, ROUTER_MAX_EXPERTS: 128 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false, PACKED_SB: false, CSR_MODE: 3, ROUTER_MAX_EXPERTS: 256 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false, PACKED_SB: false, CSR_MODE: 3, ROUTER_MAX_EXPERTS: 512 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, USE_Q8_1_ACTIVATION: false, HAS_PACKED_DOT4: false, WITH_SLOT_POOL: false, PACKED_SB: false, CSR_MODE: 4 }
--- */

//!if CSR_MODE == 3
const ROUTER_MAX_GROUPS: u32 = 32u;
const ROUTER_WG_SIZE: u32 = 128u;
const ROUTER_NEG_INF: f32 = -1e30;

struct MoeBatchedRouterTopkParams {
    m_tokens: u32,
    num_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    router_tok_stride: u32,
    mode_flags: u32,
    routed_scaling: f32,
    router_denom_eps: f32,
}

var<push_constant> params: MoeBatchedRouterTopkParams;

@group(0) @binding(0) var<storage, read> in_logits: array<f32>;
@group(0) @binding(1) var<storage, read> expert_bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<f32>;

var<workgroup> sh_r_raw: array<f32, ROUTER_MAX_EXPERTS>;
var<workgroup> sh_r_sel: array<f32, ROUTER_MAX_EXPERTS>;
var<workgroup> sh_r_grp: array<f32, ROUTER_MAX_GROUPS>;
var<workgroup> sh_r_kept_mask: u32;

/// Batched multi-token MoE router top-k kernel (1 workgroup per token across `M` prefill rows, `L188.D`).
/// Supports both DeepSeek-V3/Bailing sigmoid group-limited routing (Traps T5/T6/T7) and softmax routing.
@compute @workgroup_size(128, 1, 1)
fn moe_batched_router_topk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tok = wid.x;
    if (tok >= params.m_tokens) {
        return;
    }
    let tid = lid.x;
    let n_exp = min(params.num_experts, ROUTER_MAX_EXPERTS);
    let k_count = min(params.top_k, n_exp);
    let is_softmax = (params.mode_flags & 1u) != 0u;
    let norm_topk = (params.mode_flags & 2u) != 0u;
    let has_logit_bias = (params.mode_flags & 4u) != 0u;
    let logit_base = tok * params.num_experts;
    let out_base = tok * max(params.router_tok_stride, k_count);

    for (var e = tid; e < n_exp; e = e + ROUTER_WG_SIZE) {
        var logit = in_logits[logit_base + e];
        if (has_logit_bias) {
            logit = logit + expert_bias[e];
        }
        if (is_softmax) {
            sh_r_raw[e] = logit;
            sh_r_sel[e] = logit;
        } else {
            let score = 1.0 / (1.0 + exp(-logit));
            sh_r_raw[e] = score;
            var sel = score;
            if (!has_logit_bias) {
                sel = sel + expert_bias[e];
            }
            sh_r_sel[e] = sel;
        }
    }
    workgroupBarrier();

    if (is_softmax) {
        if (tid == 0u) {
            if (has_logit_bias) {
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    sh_r_sel[e] = sh_r_raw[e];
                }
                var topk_max = ROUTER_NEG_INF;
                for (var k = 0u; k < k_count; k = k + 1u) {
                    var best_raw = ROUTER_NEG_INF;
                    var best_e: u32 = 0u;
                    for (var e = 0u; e < n_exp; e = e + 1u) {
                        if (sh_r_sel[e] > best_raw) {
                            best_raw = sh_r_sel[e];
                            best_e = e;
                        }
                    }
                    out_indices[out_base + k] = best_e;
                    out_weights[out_base + k] = best_raw;
                    topk_max = max(topk_max, best_raw);
                    sh_r_sel[best_e] = ROUTER_NEG_INF;
                }
                var sel_sum: f32 = 0.0;
                for (var k = 0u; k < k_count; k = k + 1u) {
                    let ev = exp(out_weights[out_base + k] - topk_max);
                    out_weights[out_base + k] = ev;
                    sel_sum = sel_sum + ev;
                }
                let inv_sel = params.routed_scaling / max(sel_sum, params.router_denom_eps);
                for (var k = 0u; k < k_count; k = k + 1u) {
                    out_weights[out_base + k] = out_weights[out_base + k] * inv_sel;
                }
            } else {
                var max_l = ROUTER_NEG_INF;
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    max_l = max(max_l, sh_r_raw[e]);
                }
                var sum_exp: f32 = 0.0;
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    let ev = exp(sh_r_raw[e] - max_l);
                    sh_r_sel[e] = ev;
                    sum_exp = sum_exp + ev;
                }
                let inv_prob = 1.0 / max(sum_exp, params.router_denom_eps);
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    sh_r_sel[e] = sh_r_sel[e] * inv_prob;
                }
                var topk_sum: f32 = 0.0;
                for (var k = 0u; k < k_count; k = k + 1u) {
                    var best_val = ROUTER_NEG_INF;
                    var best_idx: u32 = 0u;
                    for (var e = 0u; e < n_exp; e = e + 1u) {
                        if (sh_r_sel[e] > best_val) {
                            best_val = sh_r_sel[e];
                            best_idx = e;
                        }
                    }
                    out_indices[out_base + k] = best_idx;
                    out_weights[out_base + k] = best_val;
                    topk_sum = topk_sum + best_val;
                    sh_r_sel[best_idx] = ROUTER_NEG_INF;
                }
                let w_scale = select(
                    params.routed_scaling,
                    params.routed_scaling / max(topk_sum, params.router_denom_eps),
                    norm_topk,
                );
                for (var k = 0u; k < k_count; k = k + 1u) {
                    out_weights[out_base + k] = out_weights[out_base + k] * w_scale;
                }
            }
        }
        return;
    }

    let n_group = min(params.n_group, ROUTER_MAX_GROUPS);
    let can_group = (n_group > 1u)
        && (params.topk_group > 0u)
        && (params.topk_group < n_group)
        && (n_exp >= n_group)
        && ((n_exp % n_group) == 0u);
    let exp_per_grp = select(1u, n_exp / max(n_group, 1u), can_group);

    if (can_group) {
        if (tid < n_group) {
            let g_start = tid * exp_per_grp;
            var best_pair = vec2<f32>(ROUTER_NEG_INF, ROUTER_NEG_INF);
            for (var i = 0u; i < exp_per_grp; i = i + 1u) {
                let cand = sh_r_sel[g_start + i];
                let beats_first = cand > best_pair.x;
                let next_second = select(max(best_pair.y, cand), best_pair.x, beats_first);
                best_pair = vec2<f32>(select(best_pair.x, cand, beats_first), next_second);
            }
            sh_r_grp[tid] = select(best_pair.x, best_pair.x + best_pair.y, best_pair.y > ROUTER_NEG_INF);
        }
        workgroupBarrier();

        if (tid == 0u) {
            var kept_bits: u32 = 0u;
            for (var g_pick = 0u; g_pick < params.topk_group; g_pick = g_pick + 1u) {
                var best_g: u32 = 0u;
                var best_sc = ROUTER_NEG_INF;
                for (var g = 0u; g < n_group; g = g + 1u) {
                    if ((kept_bits & (1u << g)) == 0u && sh_r_grp[g] > best_sc) {
                        best_sc = sh_r_grp[g];
                        best_g = g;
                    }
                }
                kept_bits = kept_bits | (1u << best_g);
            }
            sh_r_kept_mask = kept_bits;
        }
        let kept_mask = workgroupUniformLoad(&sh_r_kept_mask);

        for (var e = tid; e < n_exp; e = e + ROUTER_WG_SIZE) {
            if ((kept_mask & (1u << (e / exp_per_grp))) == 0u) {
                sh_r_sel[e] = ROUTER_NEG_INF;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        var weight_sum: f32 = 0.0;
        for (var k = 0u; k < k_count; k = k + 1u) {
            var best_val = ROUTER_NEG_INF;
            var best_idx: u32 = 0u;
            var found = false;
            for (var e = 0u; e < n_exp; e = e + 1u) {
                if (sh_r_sel[e] > best_val) {
                    best_val = sh_r_sel[e];
                    best_idx = e;
                    found = true;
                }
            }
            out_indices[out_base + k] = best_idx;
            let raw_w = select(0.0, sh_r_raw[best_idx], found);
            out_weights[out_base + k] = raw_w;
            weight_sum = weight_sum + raw_w;
            if (found) {
                sh_r_sel[best_idx] = ROUTER_NEG_INF;
            }
        }
        let w_scale = select(
            params.routed_scaling,
            params.routed_scaling / (weight_sum + params.router_denom_eps),
            norm_topk,
        );
        for (var k = 0u; k < k_count; k = k + 1u) {
            out_weights[out_base + k] = out_weights[out_base + k] * w_scale;
        }
    }
}
//!elif CSR_MODE == 4
//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

const COMBINE_FLAG_SHARED: u32 = 1u;
const COMBINE_FLAG_GUARD: u32 = 2u;
const COMBINE_FLAG_SHARED_GATE: u32 = 4u;

struct MoeCsrCombineResidualParams {
    total_tokens: u32,
    top_k: u32,
    hidden_dim: u32,
    router_tok_stride: u32,
    flags: u32,
    clip_alpha: f32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: MoeCsrCombineResidualParams;

@group(0) @binding(0) var<storage, read> expert_outputs: array<Scalar>;
@group(0) @binding(1) var<storage, read> router_weights: array<f32>;
@group(0) @binding(2) var<storage, read> shared_out: array<Scalar>;
@group(0) @binding(3) var<storage, read> shared_gate_logits: array<f32>;
@group(0) @binding(4) var<storage, read_write> inout_h: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> fire_counter: atomic<u32>;

/// Batched strided MoE weighted combine + optional shared expert (with optional sigmoid gate) +
/// residual add + optional Trap T1 clip/NaN guard across all `total_tokens` chunk rows (`L188.D`).
@compute @workgroup_size(256, 1, 1)
fn moe_csr_combine_residual_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat_idx = gid.x;
    let hidden_dim = params.hidden_dim;
    if (flat_idx >= params.total_tokens * hidden_dim) {
        return;
    }
    let tok = flat_idx / hidden_dim;
    let dim = flat_idx % hidden_dim;
    let w_base = tok * max(params.router_tok_stride, params.top_k);
    let exp_tok_base = tok * params.top_k;

    var acc: f32 = 0.0;
    for (var k = 0u; k < params.top_k; k = k + 1u) {
        let w = router_weights[w_base + k];
        if (w != 0.0) {
            acc = acc + w * f32(expert_outputs[(exp_tok_base + k) * hidden_dim + dim]);
        }
    }

    var mlp_val = acc;
    if ((params.flags & COMBINE_FLAG_SHARED) != 0u) {
        var sh_v = f32(shared_out[flat_idx]);
        if ((params.flags & COMBINE_FLAG_SHARED_GATE) != 0u) {
            let g_logit = shared_gate_logits[tok];
            sh_v = sh_v * (1.0 / (1.0 + exp(-g_logit)));
        }
        mlp_val = sh_v + acc;
    }

    var out_val = f32(inout_h[flat_idx]) + mlp_val;
    if ((params.flags & COMBINE_FLAG_GUARD) != 0u) {
        if (is_nan(Scalar(out_val))) {
            out_val = 0.0;
            atomicAdd(&fire_counter, 1u);
        } else if (params.clip_alpha > 0.0) {
            let clamped = clamp(out_val, -params.clip_alpha, params.clip_alpha);
            if (clamped != out_val) {
                out_val = clamped;
                atomicAdd(&fire_counter, 1u);
            }
        }
    }
    inout_h[flat_idx] = Scalar(out_val);
}
//!else
//!if WITH_SLOT_POOL
//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!endif
//!include "./include/qmm_small_m_core.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, MAX_M = MAX_M, IS_MOE = true, USE_Q8_1_ACTIVATION = USE_Q8_1_ACTIVATION, HAS_PACKED_DOT4 = HAS_PACKED_DOT4, PACKED_SB = PACKED_SB

//!include "./include/slot_pool_params_fields.tmpl.wgsl" with LAYOUT = GatherSmallM, HAS_SLOT_POOL = WITH_SLOT_POOL

//!if USE_Q8_1_ACTIVATION
@group(0) @binding(0) var<storage, read> in_q8: array<u32>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
//!endif
@group(0) @binding(1) var<storage, read> unique_expert_slots: array<u32>;
@group(0) @binding(2) var<storage, read> token_expert_mask: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(4) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!if USE_Q8_1_ACTIVATION
@group(0) @binding(6) var<storage, read_write> out_i32: array<i32>;
//!elif WITH_SLOT_POOL
@group(0) @binding(6) var<storage, read> expert_to_slot_buf: array<u32>;
//!endif
//!else
@group(0) @binding(4) var<storage, read> scales: array<Scalar>;
@group(0) @binding(5) var<storage, read> biases: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;
//!if USE_Q8_1_ACTIVATION
@group(0) @binding(7) var<storage, read_write> out_i32: array<i32>;
//!elif WITH_SLOT_POOL
@group(0) @binding(7) var<storage, read> expert_to_slot_buf: array<u32>;
//!endif
//!endif

//!if WITH_SLOT_POOL
//!include "./include/slot_addressing.tmpl.wgsl" with Scalar = Scalar
const SLOT_UNMAPPED: u32 = 0xFFFFFFFFu;
const DEVICE_LUT_MISS_BIT: u32 = 0x80000000u;

/// `SlotPool` twin of `small_m_stage_row_partials`: publishes this thread's partials straight
/// into `wg_acc` so no `array<f32, MAX_M>` value crosses the call (see the note there).
fn slot_pool_small_m_stage_row_partials(
    offsets: SlotOffsets,
    tid: u32,
    m_count: u32,
    active_mask: u32,
) {
    let in_feat = params.in_features;
    let words_per_row = in_feat / SMALL_M_NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;

    var acc: array<f32, MAX_M>;
    for (var m = 0u; m < MAX_M; m = m + 1u) {
        acc[m] = 0.0;
    }

    for (var w_idx = tid; w_idx < words_per_row; w_idx = w_idx + WORKGROUP_SIZE) {
        let col_base = w_idx * SMALL_M_NIBBLES_PER_WORD;
        let g = col_base / QUANT_GROUP_SIZE;
        let scale = f32(slot_bf16(offsets.slot_base_word, offsets.local_s_byte + g * 2u));
        let bias = f32(slot_bf16(offsets.slot_base_word, offsets.local_b_byte + g * 2u));
        let packed = w_q[offsets.base_u32 + w_idx];

        for (var nib = 0u; nib < SMALL_M_NIBBLES_PER_WORD; nib = nib + 1u) {
            let q = f32((packed >> (nib * SMALL_M_NIBBLE_BITS)) & SMALL_M_NIBBLE_MASK);
            let w_val = q * scale + bias;
            let col = col_base + nib;
            for (var m = 0u; m < m_count; m = m + 1u) {
                if ((active_mask & (1u << m)) != 0u) {
                    let x_val = f32(in_x[m * in_feat + col]);
                    acc[m] = acc[m] + x_val * w_val;
                }
            }
        }
    }
    for (var m = 0u; m < m_count; m = m + 1u) {
        wg_acc[m * WORKGROUP_SIZE + tid] = acc[m];
    }
}
//!endif

var<workgroup> sh_small_m_meta: vec4<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_qmm_small_m_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let out_row = wid.x;
    let u_idx = wid.y;
    if (out_row >= params.out_features || u_idx >= params.num_unique_experts) {
        return;
    }

    let tid = lid.x;
    let m_count = min(params.m_tokens, MAX_M);

//!if WITH_SLOT_POOL
    let idx_stride = select(params.top_k, params.router_tok_stride, params.router_tok_stride > 0u);
    let u_storage_idx = select(
        u_idx,
        (u_idx / max(params.top_k, 1u)) * idx_stride + (u_idx % max(params.top_k, 1u)),
        params.top_k > 0u,
    );
    if (tid == 0u) {
        let raw_id = unique_expert_slots[u_storage_idx];
        var is_dup = false;
        var mask: u32 = 0u;
        if (params.top_k > 0u) {
            for (var prev = 0u; prev < u_idx; prev = prev + 1u) {
                let prev_storage_idx = (prev / params.top_k) * idx_stride + (prev % params.top_k);
                if (unique_expert_slots[prev_storage_idx] == raw_id) {
                    is_dup = true;
                    break;
                }
            }
            if (!is_dup) {
                for (var m = 0u; m < m_count; m = m + 1u) {
                    for (var k = 0u; k < params.top_k; k = k + 1u) {
                        if (unique_expert_slots[m * idx_stride + k] == raw_id) {
                            mask = mask | (1u << m);
                        }
                    }
                }
            }
        } else {
            mask = token_expert_mask[u_idx];
        }
        var entry = raw_id;
        if (!is_dup && params.lut_stride > 0u) {
            let lut_idx = params.layer_idx * params.lut_stride + raw_id;
            if (lut_idx < arrayLength(&expert_to_slot_buf)) {
                entry = expert_to_slot_buf[lut_idx];
            } else {
                entry = SLOT_UNMAPPED;
            }
        }
        sh_small_m_meta = vec4<u32>(raw_id, mask, entry, select(0u, 1u, is_dup));
    }
    let tile_meta = workgroupUniformLoad(&sh_small_m_meta);
    let raw_expert_id = tile_meta.x;
    let active_mask = tile_meta.y;
    let lut_entry = tile_meta.z;
    if (tile_meta.w != 0u) {
        return;
    }
    let is_lut_miss = (params.lut_stride > 0u) && ((lut_entry & DEVICE_LUT_MISS_BIT) != 0u);
    let raw_slot = select(lut_entry, SLOT_UNMAPPED, is_lut_miss);
    let use_chunk_mod = (params.slots_per_chunk > 0u)
        && (params.window_base_slot == 0u)
        && (raw_slot >= params.window_slot_count);
    let resolved_slot = select(
        raw_slot,
        select(SLOT_UNMAPPED, raw_slot % params.slots_per_chunk, raw_slot != SLOT_UNMAPPED),
        use_chunk_mod,
    );
    let is_slot_pool = params.slot_stride_words > 0u;
    let within_window = (resolved_slot != SLOT_UNMAPPED)
        && (resolved_slot >= params.window_base_slot)
        && (resolved_slot < params.window_base_slot + params.window_slot_count)
        && (resolved_slot - params.window_base_slot < params.overflow_slot_idx);
    let within_flat = (resolved_slot != SLOT_UNMAPPED)
        && (params.overflow_slot_idx == 0u || resolved_slot <= params.overflow_slot_idx);
    let is_mapped = select(within_flat, within_window, is_slot_pool);

    if (!is_mapped) {
        if (tid == 0u) {
            if (params.top_k > 0u) {
                for (var i = 0u; i < params.num_unique_experts; i = i + 1u) {
                    let i_storage_idx = (i / params.top_k) * idx_stride + (i % params.top_k);
                    if (unique_expert_slots[i_storage_idx] == raw_expert_id) {
                        out_y[i * params.out_features + out_row] = Scalar(0.0);
                    }
                }
            } else {
                let out_stride = params.num_unique_experts * params.out_features;
                for (var m = 0u; m < m_count; m = m + 1u) {
                    if ((active_mask & (1u << m)) != 0u) {
                        out_y[m * out_stride + u_idx * params.out_features + out_row] = Scalar(0.0);
                    }
                }
            }
        }
        return;
    }

    if (is_slot_pool) {
        let local_slot = resolved_slot - params.window_base_slot;
        let words_per_row = params.in_features / SMALL_M_NIBBLES_PER_WORD;
        let groups_per_row = params.in_features / QUANT_GROUP_SIZE;
        let offsets = compute_slot_offsets(
            local_slot,
            params.slot_stride_words,
            params.proj_w_offset_words,
            params.proj_s_offset_bytes,
            params.proj_b_offset_bytes,
            out_row,
            words_per_row,
            groups_per_row,
        );
        slot_pool_small_m_stage_row_partials(offsets, tid, m_count, active_mask);
    } else {
        let slot_idx = resolved_slot;
        let safe_slot = min(slot_idx, params.overflow_slot_idx);
        let expert_slot = select(slot_idx, safe_slot, params.overflow_slot_idx > 0u);
        small_m_stage_row_partials(expert_slot * params.out_features + out_row, tid, m_count, active_mask);
    }
    workgroupBarrier();

    if (tid == 0u) {
        if (params.top_k > 0u) {
            for (var m = 0u; m < m_count; m = m + 1u) {
                if ((active_mask & (1u << m)) != 0u) {
                    let val = Scalar(small_m_token_sum(m));
                    for (var k = 0u; k < params.top_k; k = k + 1u) {
                        let dense_pos = m * params.top_k + k;
                        if (unique_expert_slots[m * idx_stride + k] == raw_expert_id) {
                            out_y[dense_pos * params.out_features + out_row] = val;
                        }
                    }
                }
            }
        } else {
            let out_stride = params.num_unique_experts * params.out_features;
            for (var m = 0u; m < m_count; m = m + 1u) {
                if ((active_mask & (1u << m)) != 0u) {
                    let dst_idx = m * out_stride + u_idx * params.out_features + out_row;
                    out_y[dst_idx] = Scalar(small_m_token_sum(m));
                }
            }
        }
    }
//!else
    if (tid == 0u) {
        sh_small_m_meta = vec4<u32>(unique_expert_slots[u_idx], token_expert_mask[u_idx], 0u, 0u);
    }
    let tile_meta = workgroupUniformLoad(&sh_small_m_meta);
    let slot_idx = tile_meta.x;
    let active_mask = tile_meta.y;
    let safe_slot = min(slot_idx, params.overflow_slot_idx);
    let expert_slot = select(slot_idx, safe_slot, params.overflow_slot_idx > 0u);
    let expert_row = expert_slot * params.out_features + out_row;
    let words_per_row = params.in_features / SMALL_M_NIBBLES_PER_WORD;
    let row_in_bounds = (expert_row + 1u) * words_per_row <= arrayLength(&w_q);
    if (row_in_bounds) {
        small_m_stage_row_partials(expert_row, tid, m_count, active_mask);
    } else {
        for (var m = 0u; m < m_count; m = m + 1u) {
            wg_acc[m * WORKGROUP_SIZE + tid] = 0.0;
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        let out_stride = params.num_unique_experts * params.out_features;
        for (var m = 0u; m < m_count; m = m + 1u) {
            if ((active_mask & (1u << m)) != 0u) {
                let dst_idx = m * out_stride + u_idx * params.out_features + out_row;
                out_y[dst_idx] = Scalar(small_m_token_sum(m));
//!if USE_Q8_1_ACTIVATION
                out_i32[dst_idx] = small_m_token_sum_i32(m);
//!endif
            }
        }
    }
//!endif
}
//!endif
