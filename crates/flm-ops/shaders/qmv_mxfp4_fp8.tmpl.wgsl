/*! ---
name: qmv_mxfp4_fp8
description: "MXFP4 (E2M1 + E8M0) and Block FP8 (E4M3) dequantization and QMV kernels for ferrisLM"
params:
  - WORKGROUP_SIZE = u32
  - IS_FP8 = bool
  - DEQUANT = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, IS_FP8: false, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, IS_FP8: false, DEQUANT: true }
  - { WORKGROUP_SIZE: 64, IS_FP8: true, DEQUANT: false }
  - { WORKGROUP_SIZE: 64, IS_FP8: true, DEQUANT: true }
--- */

//!include "./include/fp8_e4m3.tmpl.wgsl"
//!include "./include/mxfp4_core.tmpl.wgsl"
//!if !DEQUANT
//!include "./include/reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false
//!endif

struct Mxfp4Fp8Params {
    in_dim: u32,
    out_dim: u32,
    group_size: u32,
    _pad: u32,
}

var<push_constant> params: Mxfp4Fp8Params;

//!if IS_FP8

//!if DEQUANT
@group(0) @binding(0) var<storage, read> in_wq: array<u32>;
@group(0) @binding(1) var<storage, read> in_scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_dequant: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn dequant_fp8_e4m3_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let total_elems = params.out_dim * params.in_dim;
    let elem_idx = gid.x;
    if (elem_idx >= total_elems) {
        return;
    }
    let row = elem_idx / params.in_dim;
    let col = elem_idx % params.in_dim;
    let word = in_wq[elem_idx >> 2u];
    let byte_val = (word >> ((col & 3u) * 8u)) & 0xFFu;
    let blocks_per_row = params.in_dim / params.group_size;
    let block_idx = col / params.group_size;
    let scale = in_scales[row * blocks_per_row + block_idx];
    out_dequant[elem_idx] = scale * decode_fp8_e4m3(byte_val);
}
//!else
@group(0) @binding(0) var<storage, read> in_wq: array<u32>;
@group(0) @binding(1) var<storage, read> in_scales: array<f32>;
@group(0) @binding(2) var<storage, read> in_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmv_fp8_e4m3_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.out_dim) {
        return;
    }
    let tid = lid.x;
    let in_dim = params.in_dim;
    let words_per_row = in_dim >> 2u;
    let blocks_per_row = in_dim / params.group_size;
    let words_per_block = params.group_size >> 2u;
    let row_word_base = row * words_per_row;
    let row_scale_base = row * blocks_per_row;

    var acc: f32 = 0.0;
    for (var w = tid; w < words_per_row; w = w + WORKGROUP_SIZE) {
        let word = in_wq[row_word_base + w];
        let block_idx = w / words_per_block;
        let scale = in_scales[row_scale_base + block_idx];
        let x_base = w << 2u;
        let b0 = decode_fp8_e4m3(word & 0xFFu) * in_x[x_base];
        let b1 = decode_fp8_e4m3((word >> 8u) & 0xFFu) * in_x[x_base + 1u];
        let b2 = decode_fp8_e4m3((word >> 16u) & 0xFFu) * in_x[x_base + 2u];
        let b3 = decode_fp8_e4m3((word >> 24u) & 0xFFu) * in_x[x_base + 3u];
        acc += scale * (b0 + b1 + b2 + b3);
    }

    let total = row_reduce_add(acc, tid);
    if (tid == 0u) {
        out_y[row] = total;
    }
}
//!endif

//!else

//!if DEQUANT
@group(0) @binding(0) var<storage, read> in_wq: array<u32>;
@group(0) @binding(1) var<storage, read> in_scales_e8m0: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_dequant: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn dequant_mxfp4_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let total_elems = params.out_dim * params.in_dim;
    let elem_idx = gid.x;
    if (elem_idx >= total_elems) {
        return;
    }
    let row = elem_idx / params.in_dim;
    let col = elem_idx % params.in_dim;
    let word = in_wq[elem_idx >> 3u];
    let nib_idx = col & 7u;
    let code = (word >> (nib_idx * 4u)) & 0x0Fu;

    let groups_per_row = params.in_dim >> 5u;
    let group_idx = col >> 5u;
    let flat_group = row * groups_per_row + group_idx;
    let scale_word = in_scales_e8m0[flat_group >> 2u];
    let e8m0 = (scale_word >> ((flat_group & 3u) * 8u)) & 0xFFu;
    let scale = decode_e8m0(e8m0);

    out_dequant[elem_idx] = scale * decode_e2m1(code);
}
//!else
@group(0) @binding(0) var<storage, read> in_wq: array<u32>;
@group(0) @binding(1) var<storage, read> in_scales_e8m0: array<u32>;
@group(0) @binding(2) var<storage, read> in_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn qmv_mxfp4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    if (row >= params.out_dim) {
        return;
    }
    let tid = lid.x;
    let in_dim = params.in_dim;
    let words_per_row = in_dim >> 3u;
    let groups_per_row = in_dim >> 5u;
    let row_word_base = row * words_per_row;
    let row_group_base = row * groups_per_row;

    var acc: f32 = 0.0;
    for (var w = tid; w < words_per_row; w = w + WORKGROUP_SIZE) {
        let word = in_wq[row_word_base + w];
        let group_idx = w >> 2u;
        let flat_group = row_group_base + group_idx;
        let scale_word = in_scales_e8m0[flat_group >> 2u];
        let e8m0 = (scale_word >> ((flat_group & 3u) * 8u)) & 0xFFu;
        let scale = decode_e8m0(e8m0);
        let x_base = w << 3u;
        var word_dot: f32 = 0.0;
        for (var nib = 0u; nib < 8u; nib = nib + 1u) {
            let code = (word >> (nib * 4u)) & 0x0Fu;
            word_dot += decode_e2m1(code) * in_x[x_base + nib];
        }
        acc += scale * word_dot;
    }

    let total = row_reduce_add(acc, tid);
    if (tid == 0u) {
        out_y[row] = total;
    }
}
//!endif

//!endif
