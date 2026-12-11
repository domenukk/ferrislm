/*! ---
name: strata_nvfp4_gemv
description: "Batched NVFP4 (64 weights in 36 bytes = 9 u32 words: 4 UE4M3 sub-block scale bytes + 32 packed E2M1 code bytes) x F32 -> F32 GEMV for Edge0-145B-NVFP4 and Edge0-120B-NVFP4 latent experts (L189.A). Exact ggml_ue4m3_to_fp32 and split-half sub-block nibble layout."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, SUBGROUP: true }
--- */

//!include "./include/strata_gemv_common.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!include "./include/nvfp4.tmpl.wgsl"

struct StrataNvfp4GemvParams {
    out_features: u32,
    in_features: u32,
    batch_size: u32,
    global_scale: f32,
}

var<push_constant> params: StrataNvfp4GemvParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> w_nvfp4: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn strata_nvfp4_gemv_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let coords = strata_gemv_coords(wid, params.out_features, params.batch_size);
    let blocks_per_row = select(0u, params.in_features / NVFP4_BLOCK_ELEMS, coords.valid);
    let total_subs = blocks_per_row * NVFP4_SUBBLOCKS;
    let row_word_base = coords.out_row * blocks_per_row * NVFP4_BLOCK_WORDS;
    let x_row_base = coords.batch_idx * params.in_features;

    var acc: f32 = 0.0;
    var sub_unit = tid;
    while (sub_unit < total_subs) {
        let blk_idx = sub_unit >> 2u;
        let sub_idx = sub_unit & 3u;
        let blk_word = row_word_base + blk_idx * NVFP4_BLOCK_WORDS;
        let scale_byte = (w_nvfp4[blk_word] >> (sub_idx * 8u)) & 0xFFu;
        let sw = nvfp4_ue4m3_half(scale_byte);
        let q0 = w_nvfp4[blk_word + 1u + sub_idx * 2u];
        let q1 = w_nvfp4[blk_word + 2u + sub_idx * 2u];
        let x_sub = x_row_base + blk_idx * NVFP4_BLOCK_ELEMS + sub_idx * NVFP4_SUB_ELEMS;

        var sub_dot: f32 = 0.0;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let b0 = (q0 >> (j * 8u)) & 0xFFu;
            sub_dot = fma(nvfp4_e2m1_doubled(b0 & 0x0Fu), in_x[x_sub + j], sub_dot);
            sub_dot = fma(nvfp4_e2m1_doubled(b0 >> 4u), in_x[x_sub + j + 8u], sub_dot);

            let b1 = (q1 >> (j * 8u)) & 0xFFu;
            sub_dot = fma(nvfp4_e2m1_doubled(b1 & 0x0Fu), in_x[x_sub + 4u + j], sub_dot);
            sub_dot = fma(nvfp4_e2m1_doubled(b1 >> 4u), in_x[x_sub + 12u + j], sub_dot);
        }
        acc = fma(sw, sub_dot, acc);
        sub_unit = sub_unit + WORKGROUP_SIZE;
    }

//!if SUBGROUP
    strata_gemv_reduce_and_store(acc, tid, coords, params.out_features, params.global_scale, lane_id, sg_size);
//!else
    strata_gemv_reduce_and_store(acc, tid, coords, params.out_features, params.global_scale);
//!endif
}
