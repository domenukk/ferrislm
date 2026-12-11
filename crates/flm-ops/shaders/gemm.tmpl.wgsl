/*! ---
name: gemm
description: "Workgroup 2D tiled and register-blocked 4-bit affine GEMM for ferrisLM vision tower, prefill, and batched decode"
types:
  - Scalar = enum(f32, f16)
params:
  - TILE_M = u32
  - TILE_N = u32
  - TILE_K = u32
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WITH_BIAS = bool
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WITH_BIAS: false }
  - { Scalar: f32, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WITH_BIAS: true }
  - { Scalar: f16, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WITH_BIAS: true }
  - { Scalar: f32, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WITH_BIAS: false, PACKED_SB: true }
  - { Scalar: f16, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WITH_BIAS: false, PACKED_SB: true }
  - { Scalar: f32, TILE_M: 16, TILE_N: 16, TILE_K: 64, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 4, WITH_BIAS: false }
--- */

struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
}

var<push_constant> params: GemmParams;

@group(0) @binding(0) var<storage, read> in_a: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
//!include "./include/q4_sb_out_bindings.tmpl.wgsl" with Scalar = Scalar, PACKED_SB = PACKED_SB, WITH_BIAS = WITH_BIAS

//!include "./include/gemm_tiled_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD

const TILE_A_SIZE: u32 = TILE_M * TILE_K;
const TILE_W_SIZE: u32 = TILE_N * TILE_K;
const NUM_THREADS: u32 = TILE_M * TILE_N;
const NUM_W_WORDS: u32 = TILE_N * (TILE_K / NIBBLES_PER_WORD);

var<workgroup> tile_a: array<Scalar, TILE_A_SIZE>;
var<workgroup> tile_w: array<Scalar, TILE_W_SIZE>;

@compute @workgroup_size(TILE_N, TILE_M, 1)
fn gemm_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * TILE_N + lid.x;
    let global_m = wid.y * TILE_M + lid.y;
    let global_n = wid.x * TILE_N + lid.x;

    var acc = Scalar(0.0);

    let u32_per_row = params.k / NIBBLES_PER_WORD;
    let cols_n = params.n & GEMM_N_COLS_MASK;
    let accumulate = (params.n & GEMM_ACCUMULATE_FLAG) != 0u;
    let num_groups_per_row = params.k / QUANT_GROUP_SIZE;
    let words_per_tile_k = TILE_K / NIBBLES_PER_WORD;

    for (var k_base = 0u; k_base < params.k; k_base += TILE_K) {
        for (var idx = tid; idx < TILE_A_SIZE; idx += NUM_THREADS) {
            let a_row = idx / TILE_K;
            let a_col = idx % TILE_K;
            let gm = wid.y * TILE_M + a_row;
            let gk = k_base + a_col;
            if (gm < params.m && gk < params.k) {
                tile_a[idx] = in_a[gm * params.k + gk];
            } else {
                tile_a[idx] = Scalar(0.0);
            }
        }

        for (var w_idx = tid; w_idx < NUM_W_WORDS; w_idx += NUM_THREADS) {
            let w_row = w_idx / words_per_tile_k;
            let w_word = w_idx % words_per_tile_k;
            let gn = wid.x * TILE_N + w_row;
            let gk_word = (k_base / NIBBLES_PER_WORD) + w_word;
            let gk = gk_word * NIBBLES_PER_WORD;
            let dst_base = w_row * TILE_K + w_word * NIBBLES_PER_WORD;
//!if NIBBLES_PER_WORD == 4
            var b4 = vec4<f32>(0.0);
            if (gn < cols_n && gk < params.k) {
                let group_idx = gk / QUANT_GROUP_SIZE;
                let sb_val = gemm_load_sb(gn * num_groups_per_row + group_idx);
                let packed = w_q[gn * u32_per_row + gk_word];
                b4 = gemm_dequant_byte4(packed, sb_val.x, sb_val.y);
            }
            tile_w[dst_base + 0u] = Scalar(b4.x);
            tile_w[dst_base + 1u] = Scalar(b4.y);
            tile_w[dst_base + 2u] = Scalar(b4.z);
            tile_w[dst_base + 3u] = Scalar(b4.w);
//!else
            var lo = vec4<f32>(0.0);
            var hi = vec4<f32>(0.0);
            if (gn < cols_n && gk < params.k) {
                let group_idx = gk / QUANT_GROUP_SIZE;
                let sb_val = gemm_load_sb(gn * num_groups_per_row + group_idx);
                let packed = w_q[gn * u32_per_row + gk_word];
                lo = gemm_dequant_nib4(packed, 0u, sb_val.x, sb_val.y);
                hi = gemm_dequant_nib4(packed, 16u, sb_val.x, sb_val.y);
            }
            tile_w[dst_base + 0u] = Scalar(lo.x);
            tile_w[dst_base + 1u] = Scalar(lo.y);
            tile_w[dst_base + 2u] = Scalar(lo.z);
            tile_w[dst_base + 3u] = Scalar(lo.w);
            tile_w[dst_base + 4u] = Scalar(hi.x);
            tile_w[dst_base + 5u] = Scalar(hi.y);
            tile_w[dst_base + 6u] = Scalar(hi.z);
            tile_w[dst_base + 7u] = Scalar(hi.w);
//!endif
        }

        workgroupBarrier();

        let a_offset = lid.y * TILE_K;
        let w_offset = lid.x * TILE_K;
        for (var k = 0u; k < TILE_K; k += 4u) {
            acc += tile_a[a_offset + k] * tile_w[w_offset + k]
                + tile_a[a_offset + k + 1u] * tile_w[w_offset + k + 1u]
                + tile_a[a_offset + k + 2u] * tile_w[w_offset + k + 2u]
                + tile_a[a_offset + k + 3u] * tile_w[w_offset + k + 3u];
        }

        workgroupBarrier();
    }

    if (global_m < params.m && global_n < cols_n) {
//!if WITH_BIAS
        acc += proj_bias[global_n];
//!endif
        let dst_idx = global_m * cols_n + global_n;
        out_c[dst_idx] = select(acc, Scalar(f32(out_c[dst_idx]) + f32(acc)), accumulate);
    }
}

/// Register-blocked 4-bit affine GEMM (`32 x 64` output tile, `4 x 4` f32 accumulator per thread).
@compute @workgroup_size(RB_THREADS)
fn gemm_4bit_tiled_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    gemm_exec_tile_m32x64(tid, wid.y * RB_M32, wid.x * RB_W64_N);
}

/// Register-blocked 4-bit affine GEMM (`16 x 64` output tile, `2 x 4` f32 accumulator per thread).
@compute @workgroup_size(RB_THREADS, 1, 1)
fn gemm_4bit_tiled_m16_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    gemm_exec_tile_m16x64(lid.x, wg_id.y * RB_M16, wg_id.x * RB_W64_N);
}

/// Register-blocked 4-bit affine GEMM (`24 x 64` output tile, `3 x 4` f32 accumulator per thread).
@compute @workgroup_size(RB_THREADS, 1, 1)
fn gemm_4bit_tiled_m24_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    gemm_exec_tile_m24x64(lid.x, wg_id.y * RB_M24, wg_id.x * RB_W64_N);
}

/// Register-blocked 4-bit affine GEMM (`48 x 32` output tile, `3 x 4` f32 accumulator per thread).
@compute @workgroup_size(RB_THREADS, 1, 1)
fn gemm_4bit_tiled_m48_kernel(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    gemm_exec_tile_m48x32(lid.x, wg_id.y * RB_M48, wg_id.x * RB_W32_N);
}
