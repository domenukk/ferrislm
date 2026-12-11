/*! ---
name: prerouter
description: "Prerouter head evaluation (linear_init + fc2(gelu_erf(fc1))) with multi-WG cooperative packed f16x2 GEMV modes (L188.B)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - PREROUTER_HIDDEN_DIM = u32
  - PACKED_F16_FC1 = bool := false
  - PACKED_F16_OUT = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512 }
  - { Scalar: f16, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512, PACKED_F16_FC1: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512, PACKED_F16_OUT: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512, PACKED_F16_FC1: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, PREROUTER_HIDDEN_DIM: 512, PACKED_F16_OUT: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

struct PrerouterParams {
    feat_dim: u32,
    hidden_dim: u32,
    num_experts: u32,
    // Carries `head_offset` in packed-f16 multi-workgroup modes (`PACKED_F16_FC1` / `PACKED_F16_OUT`).
    topk: u32,
}

var<push_constant> params: PrerouterParams;

//!if PACKED_F16_FC1

const F16_ROWS_PER_WG: u32 = 4u;
const F16_K_LANES: u32 = WORKGROUP_SIZE / F16_ROWS_PER_WG;
const F16_PAIR_WIDTH: u32 = 2u;

@group(0) @binding(0) var<storage, read> in_feats: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_fc1_f16x2: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_h1: array<Scalar>;

var<workgroup> reduce_smem: array<f32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn prerouter_fc1_f16_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_in_wg = tid / F16_K_LANES;
    let k_lane = tid - row_in_wg * F16_K_LANES;
    let h = wid.x * F16_ROWS_PER_WG + row_in_wg;
    let batch_idx = wid.y;
    let head_idx = params.topk + batch_idx;

    let feat_words = (params.feat_dim + 1u) / F16_PAIR_WIDTH;
    let feat_offset = batch_idx * params.feat_dim;
    let row_base = (head_idx * params.hidden_dim + h) * feat_words;

    var acc = 0.0;
    if (h < params.hidden_dim && params.feat_dim > 0u) {
        let last_feat = params.feat_dim - 1u;
        for (var w = k_lane; w < feat_words; w = w + F16_K_LANES) {
            let pair = unpack2x16float(w_fc1_f16x2[row_base + w]);
            let i0 = w * F16_PAIR_WIDTH;
            let i1 = i0 + 1u;
            let x0 = f32(in_feats[feat_offset + i0]);
            let x1 = select(0.0, f32(in_feats[feat_offset + min(i1, last_feat)]), i1 < params.feat_dim);
            acc = fma(pair.x, x0, acc);
            acc = fma(pair.y, x1, acc);
        }
    }

    reduce_smem[tid] = acc;
    workgroupBarrier();

    for (var stride = F16_K_LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (k_lane < stride) {
            reduce_smem[tid] = reduce_smem[tid] + reduce_smem[tid + stride];
        }
        workgroupBarrier();
    }

    if (k_lane == 0u && h < params.hidden_dim) {
        out_h1[batch_idx * params.hidden_dim + h] = gelu_erf(Scalar(reduce_smem[tid]));
    }
}

//!else
//!if PACKED_F16_OUT

const F16_ROWS_PER_WG: u32 = 4u;
const F16_K_LANES: u32 = WORKGROUP_SIZE / F16_ROWS_PER_WG;
const F16_PAIR_WIDTH: u32 = 2u;

@group(0) @binding(0) var<storage, read> in_feats: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_h1: array<Scalar>;
@group(0) @binding(2) var<storage, read> w_init_f16x2: array<u32>;
@group(0) @binding(3) var<storage, read> w_fc2_f16x2: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_logits: array<Scalar>;

var<workgroup> reduce_smem: array<f32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn prerouter_out_f16_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_in_wg = tid / F16_K_LANES;
    let k_lane = tid - row_in_wg * F16_K_LANES;
    let e = wid.x * F16_ROWS_PER_WG + row_in_wg;
    let batch_idx = wid.y;
    let head_idx = params.topk + batch_idx;

    let feat_words = (params.feat_dim + 1u) / F16_PAIR_WIDTH;
    let hidden_words = (params.hidden_dim + 1u) / F16_PAIR_WIDTH;
    let feat_offset = batch_idx * params.feat_dim;
    let h1_offset = batch_idx * params.hidden_dim;
    let init_base = (head_idx * params.num_experts + e) * feat_words;
    let fc2_base = (head_idx * params.num_experts + e) * hidden_words;

    var acc = 0.0;
    if (e < params.num_experts) {
        if (params.feat_dim > 0u) {
            let last_feat = params.feat_dim - 1u;
            for (var w = k_lane; w < feat_words; w = w + F16_K_LANES) {
                let pair = unpack2x16float(w_init_f16x2[init_base + w]);
                let i0 = w * F16_PAIR_WIDTH;
                let i1 = i0 + 1u;
                let x0 = f32(in_feats[feat_offset + i0]);
                let x1 = select(0.0, f32(in_feats[feat_offset + min(i1, last_feat)]), i1 < params.feat_dim);
                acc = fma(pair.x, x0, acc);
                acc = fma(pair.y, x1, acc);
            }
        }
        if (params.hidden_dim > 0u) {
            let last_h = params.hidden_dim - 1u;
            for (var w = k_lane; w < hidden_words; w = w + F16_K_LANES) {
                let pair = unpack2x16float(w_fc2_f16x2[fc2_base + w]);
                let h0 = w * F16_PAIR_WIDTH;
                let h1_idx = h0 + 1u;
                let a0 = f32(in_h1[h1_offset + h0]);
                let a1 = select(0.0, f32(in_h1[h1_offset + min(h1_idx, last_h)]), h1_idx < params.hidden_dim);
                acc = fma(pair.x, a0, acc);
                acc = fma(pair.y, a1, acc);
            }
        }
    }

    reduce_smem[tid] = acc;
    workgroupBarrier();

    for (var stride = F16_K_LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (k_lane < stride) {
            reduce_smem[tid] = reduce_smem[tid] + reduce_smem[tid + stride];
        }
        workgroupBarrier();
    }

    if (k_lane == 0u && e < params.num_experts) {
        out_logits[batch_idx * params.num_experts + e] = Scalar(reduce_smem[tid]);
    }
}

//!else

@group(0) @binding(0) var<storage, read> in_feats: array<Scalar>;
@group(0) @binding(1) var<storage, read> w_init: array<Scalar>;
@group(0) @binding(2) var<storage, read> w_fc1: array<Scalar>;
@group(0) @binding(3) var<storage, read> w_fc2: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> out_logits: array<Scalar>;

var<workgroup> h1: array<Scalar, PREROUTER_HIDDEN_DIM>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prerouter_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let tid = lid.x;
    let batch_idx = wid.x;

    let feat_offset = batch_idx * params.feat_dim;
    let fc1_offset = batch_idx * (params.hidden_dim * params.feat_dim);
    let init_offset = batch_idx * (params.num_experts * params.feat_dim);
    let fc2_offset = batch_idx * (params.num_experts * params.hidden_dim);
    let out_offset = batch_idx * params.num_experts;

    // 1. FC1 + GELU: h1 = gelu_erf(w_fc1 @ in_feats)
    for (var h = tid; h < params.hidden_dim; h = h + WORKGROUP_SIZE) {
        var sum = f32(0.0);
        let base_w = fc1_offset + h * params.feat_dim;
        for (var i = 0u; i < params.feat_dim; i = i + 1u) {
            sum += f32(w_fc1[base_w + i]) * f32(in_feats[feat_offset + i]);
        }
        h1[h] = gelu_erf(Scalar(sum));
    }
    workgroupBarrier();

    // 2. linear_init + FC2: logits = (w_init @ in_feats) + (w_fc2 @ h1)
    for (var e = tid; e < params.num_experts; e = e + WORKGROUP_SIZE) {
        var sum_init = f32(0.0);
        let base_init = init_offset + e * params.feat_dim;
        for (var i = 0u; i < params.feat_dim; i = i + 1u) {
            sum_init += f32(w_init[base_init + i]) * f32(in_feats[feat_offset + i]);
        }

        var sum_fc2 = f32(0.0);
        let base_fc2 = fc2_offset + e * params.hidden_dim;
        for (var h = 0u; h < params.hidden_dim; h = h + 1u) {
            sum_fc2 += f32(w_fc2[base_fc2 + h]) * f32(h1[h]);
        }

        out_logits[out_offset + e] = Scalar(sum_init + sum_fc2);
    }
}

//!endif
//!endif

