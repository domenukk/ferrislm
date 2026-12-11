/*! ---
name: inkling_moe_nvfp4
description: "Expert-indexed multi-row NVFP4 (64 weights in 36 bytes = 9 u32 words: 4 UE4M3 scale bytes + 32 packed split-half E2M1 code bytes) MoE gather GEMV (shared or per-slot activation via pad0) and fused SiTU down-projection with 64B LDS E2M1 LUT, per-expert global scale, and multi-bank windowing (Track L200)."
params:
  - WORKGROUP_SIZE = u32
  - ROWS_PER_WG = u32
  - SUBGROUP = bool
  - IS_SITU_DOWN = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SITU_DOWN: false }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, IS_SITU_DOWN: false }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SITU_DOWN: true }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, IS_SITU_DOWN: true }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 8, SUBGROUP: false, IS_SITU_DOWN: false }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 8, SUBGROUP: true, IS_SITU_DOWN: false }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 8, SUBGROUP: false, IS_SITU_DOWN: true }
  - { WORKGROUP_SIZE: 64, ROWS_PER_WG: 8, SUBGROUP: true, IS_SITU_DOWN: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!include "./include/nvfp4.tmpl.wgsl"

/// 48-byte (3 x 16-byte WebGPU uniform aligned) push constants matching `InklingMoeNvfp4Params`.
/// When `IS_SITU_DOWN = false`, `pad0 != 0u` enables per-slot input indexing `in_x[k_idx * in_features..]`.
struct InklingMoeNvfp4Params {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    expert_stride_words: u32,
    bank_base: u32,
    bank_count: u32,
    pad0: u32,
    gate_softcap: f32,
    up_softcap: f32,
    pad1: f32,
    pad2: f32,
}

var<push_constant> params: InklingMoeNvfp4Params;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_nvfp4: array<u32>;
@group(0) @binding(3) var<storage, read> expert_scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

const TANH_CLAMP_LIMIT: f32 = 20.0;
const SIGMOID_CLAMP_LIMIT: f32 = 80.0;

var<workgroup> sh_e2m1: array<f32, NVFP4_E2M1_LUT_LEN>;

fn dot_subblock_lut(q0: u32, q1: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
    var d: f32 = 0.0;
    d = fma(sh_e2m1[q0 & 0x0Fu], x0.x, d);
    d = fma(sh_e2m1[(q0 >> 4u) & 0x0Fu], x2.x, d);
    d = fma(sh_e2m1[(q0 >> 8u) & 0x0Fu], x0.y, d);
    d = fma(sh_e2m1[(q0 >> 12u) & 0x0Fu], x2.y, d);
    d = fma(sh_e2m1[(q0 >> 16u) & 0x0Fu], x0.z, d);
    d = fma(sh_e2m1[(q0 >> 20u) & 0x0Fu], x2.z, d);
    d = fma(sh_e2m1[(q0 >> 24u) & 0x0Fu], x0.w, d);
    d = fma(sh_e2m1[(q0 >> 28u) & 0x0Fu], x2.w, d);

    d = fma(sh_e2m1[q1 & 0x0Fu], x1.x, d);
    d = fma(sh_e2m1[(q1 >> 4u) & 0x0Fu], x3.x, d);
    d = fma(sh_e2m1[(q1 >> 8u) & 0x0Fu], x1.y, d);
    d = fma(sh_e2m1[(q1 >> 12u) & 0x0Fu], x3.y, d);
    d = fma(sh_e2m1[(q1 >> 16u) & 0x0Fu], x1.z, d);
    d = fma(sh_e2m1[(q1 >> 20u) & 0x0Fu], x3.z, d);
    d = fma(sh_e2m1[(q1 >> 24u) & 0x0Fu], x1.w, d);
    d = fma(sh_e2m1[(q1 >> 28u) & 0x0Fu], x3.w, d);
    return d;
}

//!if IS_SITU_DOWN
/// Exact Inkling `SiTU(g, u) = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb)` (raw `sigmoid(g)`).
fn inkling_situ_f32(g: f32, u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let g_sig = 1.0 / (1.0 + exp(-clamp(g, -SIGMOID_CLAMP_LIMIT, SIGMOID_CLAMP_LIMIT)));
    let g_scaled = select(g, gate_cap * tanh(clamp(g / gate_cap, -TANH_CLAMP_LIMIT, TANH_CLAMP_LIMIT)), gate_cap > 0.0);
    let u_scaled = select(u, up_cap * tanh(clamp(u / up_cap, -TANH_CLAMP_LIMIT, TANH_CLAMP_LIMIT)), up_cap > 0.0);
    return (g_scaled * g_sig) * u_scaled;
}
//!endif

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_moe_nvfp4_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let k_idx = wid.y;
    let base_row = wid.x * ROWS_PER_WG;
    let base_valid = (base_row < params.out_features) && (k_idx < params.top_k);
    if (!base_valid) {
        return;
    }

    if (tid < NVFP4_E2M1_LUT_LEN) {
        sh_e2m1[tid] = nvfp4_e2m1_doubled(tid);
    }
    workgroupBarrier();

    let exp_idx = expert_indices[k_idx];
    let is_windowed = params.bank_count > 0u;
    let within_stack = exp_idx < params.num_experts;
    let within_bank = (exp_idx >= params.bank_base)
        && (exp_idx < params.bank_base + params.bank_count)
        && within_stack;
    let is_active = select(within_stack, within_bank, is_windowed);
    let should_write = !is_windowed || !within_stack || within_bank;

    let local_exp = select(exp_idx, exp_idx - params.bank_base, is_windowed && is_active);
    let exp_word_base = select(0u, local_exp * params.expert_stride_words, is_active);
    let safe_exp_idx = select(0u, exp_idx, is_active);
    let exp_scale = select(0.0, expert_scales[safe_exp_idx], is_active);

    let blocks_per_row = select(0u, params.in_features / NVFP4_BLOCK_ELEMS, is_active);
    let row_stride_words = blocks_per_row * NVFP4_BLOCK_WORDS;
    let total_subs = blocks_per_row * NVFP4_SUBBLOCKS;
    let x_slot_base = select(0u, k_idx * params.in_features, params.pad0 != 0u);

    var partials: array<f32, ROWS_PER_WG>;
    for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
        partials[r] = 0.0;
    }

    var sub_unit = tid;
    while (sub_unit < total_subs) {
        let blk_idx = sub_unit >> 2u;
        let sub_idx = sub_unit & 3u;
        let x_sub = blk_idx * NVFP4_BLOCK_ELEMS + sub_idx * NVFP4_SUB_ELEMS;
        let blk_rel = blk_idx * NVFP4_BLOCK_WORDS;
        let scale_shift = sub_idx * 8u;
        let q_off = 1u + sub_idx * 2u;

        // Issue global NVFP4 weight loads BEFORE activation / SiTU ALU so PCIe/GTT fetch latency
        // overlaps completely with `exp`/`tanh` transcendentals on `IS_SITU_DOWN = true`.
        var sw_arr: array<u32, ROWS_PER_WG>;
        var q0_arr: array<u32, ROWS_PER_WG>;
        var q1_arr: array<u32, ROWS_PER_WG>;
        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            let row = base_row + r;
            if (row < params.out_features) {
                let bw = exp_word_base + row * row_stride_words + blk_rel;
                sw_arr[r] = w_nvfp4[bw];
                q0_arr[r] = w_nvfp4[bw + q_off];
                q1_arr[r] = w_nvfp4[bw + q_off + 1u];
            } else {
                sw_arr[r] = 0u;
                q0_arr[r] = 0u;
                q1_arr[r] = 0u;
            }
        }

//!if IS_SITU_DOWN
        let gb = k_idx * (params.in_features * 2u) + x_sub;
        let ub = gb + params.in_features;
        let gc = params.gate_softcap;
        let uc = params.up_softcap;
        let x0 = vec4<f32>(
            inkling_situ_f32(in_x[gb], in_x[ub], gc, uc),
            inkling_situ_f32(in_x[gb + 1u], in_x[ub + 1u], gc, uc),
            inkling_situ_f32(in_x[gb + 2u], in_x[ub + 2u], gc, uc),
            inkling_situ_f32(in_x[gb + 3u], in_x[ub + 3u], gc, uc),
        );
        let x1 = vec4<f32>(
            inkling_situ_f32(in_x[gb + 4u], in_x[ub + 4u], gc, uc),
            inkling_situ_f32(in_x[gb + 5u], in_x[ub + 5u], gc, uc),
            inkling_situ_f32(in_x[gb + 6u], in_x[ub + 6u], gc, uc),
            inkling_situ_f32(in_x[gb + 7u], in_x[ub + 7u], gc, uc),
        );
        let x2 = vec4<f32>(
            inkling_situ_f32(in_x[gb + 8u], in_x[ub + 8u], gc, uc),
            inkling_situ_f32(in_x[gb + 9u], in_x[ub + 9u], gc, uc),
            inkling_situ_f32(in_x[gb + 10u], in_x[ub + 10u], gc, uc),
            inkling_situ_f32(in_x[gb + 11u], in_x[ub + 11u], gc, uc),
        );
        let x3 = vec4<f32>(
            inkling_situ_f32(in_x[gb + 12u], in_x[ub + 12u], gc, uc),
            inkling_situ_f32(in_x[gb + 13u], in_x[ub + 13u], gc, uc),
            inkling_situ_f32(in_x[gb + 14u], in_x[ub + 14u], gc, uc),
            inkling_situ_f32(in_x[gb + 15u], in_x[ub + 15u], gc, uc),
        );
//!else
        let xb = x_slot_base + x_sub;
        let x0 = vec4<f32>(in_x[xb], in_x[xb + 1u], in_x[xb + 2u], in_x[xb + 3u]);
        let x1 = vec4<f32>(in_x[xb + 4u], in_x[xb + 5u], in_x[xb + 6u], in_x[xb + 7u]);
        let x2 = vec4<f32>(in_x[xb + 8u], in_x[xb + 9u], in_x[xb + 10u], in_x[xb + 11u]);
        let x3 = vec4<f32>(in_x[xb + 12u], in_x[xb + 13u], in_x[xb + 14u], in_x[xb + 15u]);
//!endif

        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            let sw = nvfp4_ue4m3_half((sw_arr[r] >> scale_shift) & 0xFFu);
            partials[r] = fma(sw, dot_subblock_lut(q0_arr[r], q1_arr[r], x0, x1, x2, x3), partials[r]);
        }

        sub_unit = sub_unit + WORKGROUP_SIZE;
    }

    let out_base = k_idx * params.out_features;
    for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
//!if SUBGROUP
        let total = wg_reduce_sum_f32(partials[r], tid, lane_id, sg_size);
//!else
        let total = wg_reduce_sum_f32(partials[r], tid);
//!endif
        let row = base_row + r;
        if (tid == 0u && row < params.out_features && should_write) {
            out_y[out_base + row] = select(0.0, total * exp_scale, is_active);
        }
    }
}
