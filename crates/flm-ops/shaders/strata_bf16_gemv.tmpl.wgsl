/*! ---
name: strata_bf16_gemv
description: "Batched BF16 x F32 -> F32 GEMV for Strata hyper-connection (hc_down/up/inject), router, GDN alpha/beta, PLE key/value, and Lightning Indexer projections (L189.A). w_bf16 holds row-major little-endian BF16 pairs packed 2 per u32 (in_features even); each workgroup computes one (batch, out_row) scalar with optional post-scale."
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

struct StrataBf16GemvParams {
    out_features: u32,
    in_features: u32,
    batch_size: u32,
    scale: f32,
}

var<push_constant> params: StrataBf16GemvParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> w_bf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_y: array<f32>;

const BF16_SHIFT: u32 = 16u;
const BF16_HI_MASK: u32 = 0xFFFF0000u;

fn unpack_bf16_pair(word: u32) -> vec2<f32> {
    let lo_f = bitcast<f32>(word << BF16_SHIFT);
    let hi_f = bitcast<f32>(word & BF16_HI_MASK);
    return vec2<f32>(lo_f, hi_f);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn strata_bf16_gemv_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
    let tid = lid.x;
    let coords = strata_gemv_coords(wid, params.out_features, params.batch_size);
    let pair_count = select(0u, params.in_features >> 1u, coords.valid);
    let w_row_base = coords.out_row * pair_count;
    let x_row_base = coords.batch_idx * params.in_features;

    var acc: f32 = 0.0;
    var p = tid;
    while (p < pair_count) {
        let w2 = unpack_bf16_pair(w_bf16[w_row_base + p]);
        let col = x_row_base + (p << 1u);
        acc = fma(w2.x, in_x[col], fma(w2.y, in_x[col + 1u], acc));
        p = p + WORKGROUP_SIZE;
    }

//!if SUBGROUP
    strata_gemv_reduce_and_store(acc, tid, coords, params.out_features, params.scale, lane_id, sg_size);
//!else
    strata_gemv_reduce_and_store(acc, tid, coords, params.out_features, params.scale);
//!endif
}
