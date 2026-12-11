/*! ---
name: norm_lowrank_gated
description: "Single-pass fused low-rank gated RMSNorm with 12 KiB shared-memory normed-x caching, parallel-subgroup bottleneck contraction, and coalesced transposed f32 or packed bf16x2 gate weights (Track L201)."
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
  - TRANSPOSED_DOWN = bool
  - PACKED_BF16 = bool
test-matrix:
  - { WORKGROUP_SIZE: 256, SUBGROUP: false, TRANSPOSED_DOWN: false, PACKED_BF16: false }
  - { WORKGROUP_SIZE: 256, SUBGROUP: true, TRANSPOSED_DOWN: false, PACKED_BF16: false }
  - { WORKGROUP_SIZE: 256, SUBGROUP: false, TRANSPOSED_DOWN: true, PACKED_BF16: false }
  - { WORKGROUP_SIZE: 256, SUBGROUP: true, TRANSPOSED_DOWN: true, PACKED_BF16: false }
  - { WORKGROUP_SIZE: 256, SUBGROUP: false, TRANSPOSED_DOWN: true, PACKED_BF16: true }
  - { WORKGROUP_SIZE: 256, SUBGROUP: true, TRANSPOSED_DOWN: true, PACKED_BF16: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

/// 16-byte WebGPU-aligned push constants matching `LowRankGatedNormParams`.
struct LowRankGatedNormParams {
    hidden_dim: u32,
    rank: u32,
    eps: f32,
    gating_weight: f32,
}

var<push_constant> params: LowRankGatedNormParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> in_weight: array<f32>;
//!if PACKED_BF16
@group(0) @binding(2) var<storage, read> in_gate_up: array<u32>;
@group(0) @binding(3) var<storage, read> in_gate_down: array<u32>;
//!else
@group(0) @binding(2) var<storage, read> in_gate_up: array<f32>;
@group(0) @binding(3) var<storage, read> in_gate_down: array<f32>;
//!endif
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

const MAX_LOWRANK_GATE_RANK: u32 = 64u;
/// Maximum `hidden_dim` cached in workgroup memory (`3072 * 4 = 12288 B`, keeping total shared
/// memory at `13568 B <= 16384 B` WebGPU minimum limit while covering GigaChat4 `dim = 2560`).
const LOWRANK_MAX_CACHED_DIM: u32 = 3072u;
const LOWRANK_MIN_PARALLEL_SG: u32 = 16u;
const LOWRANK_SIGMOID_CLAMP: f32 = 80.0;

var<workgroup> sh_h: array<f32, LOWRANK_MAX_CACHED_DIM>;
var<workgroup> sh_u: array<f32, MAX_LOWRANK_GATE_RANK>;

fn lowrank_sigmoid_f32(val: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(val, -LOWRANK_SIGMOID_CLAMP, LOWRANK_SIGMOID_CLAMP)));
}

//!if PACKED_BF16
fn unpack_lowrank_bf16x2(word: u32) -> vec2<f32> {
    return vec2<f32>(
        bitcast<f32>((word & 0xFFFFu) << 16u),
        bitcast<f32>(word & 0xFFFF0000u),
    );
}
//!endif

fn load_normed_elem(tok_base: u32, col: u32, inv_rms: f32, cached: bool) -> f32 {
    if (cached) {
        return sh_h[col];
    }
    return in_x[tok_base + col] * inv_rms * in_weight[col];
}

fn dot_gate_up_strided(
    r: u32,
    dim: u32,
    tok_base: u32,
    inv_rms: f32,
    cached: bool,
    start: u32,
    step: u32,
) -> f32 {
    var dot_acc: f32 = 0.0;
//!if PACKED_BF16
    let half_dim = dim >> 1u;
    let up_row = r * half_dim;
    var pair = start;
    while (pair < half_dim) {
        let gu = unpack_lowrank_bf16x2(in_gate_up[up_row + pair]);
        let col0 = pair << 1u;
        let h0 = load_normed_elem(tok_base, col0, inv_rms, cached);
        let h1 = load_normed_elem(tok_base, col0 + 1u, inv_rms, cached);
        dot_acc = fma(gu.x, h0, fma(gu.y, h1, dot_acc));
        pair = pair + step;
    }
//!else
    let up_row = r * dim;
    var col = start;
    while (col < dim) {
        let h_val = load_normed_elem(tok_base, col, inv_rms, cached);
        dot_acc = fma(in_gate_up[up_row + col], h_val, dot_acc);
        col = col + step;
    }
//!endif
    return dot_acc;
}

/// Computes `y = (rmsnorm(x) * weight) * gating_weight * sigmoid(gate_down @ silu(gate_up @ h))`.
/// Dispatch: `x = num_tokens`, `y = 1`, `z = 1`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn norm_lowrank_gated_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let dim = params.hidden_dim;
    let rank = min(params.rank, MAX_LOWRANK_GATE_RANK);
    let tok_base = wid.x * dim;

    var sum_sq: f32 = 0.0;
    var idx = tid;
    while (idx < dim) {
        let xv = in_x[tok_base + idx];
        sum_sq = fma(xv, xv, sum_sq);
        idx = idx + WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let total_sq = wg_reduce_sum_f32(sum_sq, tid, lane_id, sg_size);
//!else
    let total_sq = wg_reduce_sum_f32(sum_sq, tid);
//!endif
    let denom = f32(max(dim, 1u));
    let inv_rms = select(0.0, inverseSqrt(total_sq / denom + params.eps), dim > 0u);

    let cached = dim <= LOWRANK_MAX_CACHED_DIM;
    if (cached) {
        var c = tid;
        while (c < dim) {
            sh_h[c] = in_x[tok_base + c] * inv_rms * in_weight[c];
            c = c + WORKGROUP_SIZE;
        }
        workgroupBarrier();
    }

//!if SUBGROUP
    let parallel_sg = (sg_size >= LOWRANK_MIN_PARALLEL_SG)
        && (sg_size <= WORKGROUP_SIZE)
        && ((WORKGROUP_SIZE % sg_size) == 0u);
    if (parallel_sg) {
        let sg_id = tid / sg_size;
        let num_sgs = WORKGROUP_SIZE / sg_size;
        var r_base: u32 = 0u;
        while (r_base < rank) {
            let r = r_base + sg_id;
            var dot_acc: f32 = 0.0;
            if (r < rank) {
                dot_acc = dot_gate_up_strided(r, dim, tok_base, inv_rms, cached, lane_id, sg_size);
            }
            let proj_r = subgroupAdd(dot_acc);
            if (r < rank && lane_id == 0u) {
                sh_u[r] = proj_r * lowrank_sigmoid_f32(proj_r);
            }
            r_base = r_base + num_sgs;
        }
    } else {
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let dot_acc = dot_gate_up_strided(
                r,
                dim,
                tok_base,
                inv_rms,
                cached,
                tid,
                WORKGROUP_SIZE,
            );
            let proj_r = wg_reduce_sum_f32(dot_acc, tid, lane_id, sg_size);
            if (tid == 0u) {
                sh_u[r] = proj_r * lowrank_sigmoid_f32(proj_r);
            }
        }
    }
//!else
    for (var r: u32 = 0u; r < rank; r = r + 1u) {
        let dot_acc = dot_gate_up_strided(
            r,
            dim,
            tok_base,
            inv_rms,
            cached,
            tid,
            WORKGROUP_SIZE,
        );
        let proj_r = wg_reduce_sum_f32(dot_acc, tid);
        if (tid == 0u) {
            sh_u[r] = proj_r * lowrank_sigmoid_f32(proj_r);
        }
    }
//!endif
    workgroupBarrier();

    let gw = params.gating_weight;
//!if PACKED_BF16
    let half_dim = dim >> 1u;
    var pair = tid;
    while (pair < half_dim) {
        let col0 = pair << 1u;
        let h0 = load_normed_elem(tok_base, col0, inv_rms, cached);
        let h1 = load_normed_elem(tok_base, col0 + 1u, inv_rms, cached);
        var gate_sum = vec2<f32>(0.0, 0.0);
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            let gd = unpack_lowrank_bf16x2(in_gate_down[r * half_dim + pair]);
            let u_r = vec2<f32>(sh_u[r]);
            gate_sum = fma(gd, u_r, gate_sum);
        }
        out_y[tok_base + col0] = h0 * gw * lowrank_sigmoid_f32(gate_sum.x);
        out_y[tok_base + col0 + 1u] = h1 * gw * lowrank_sigmoid_f32(gate_sum.y);
        pair = pair + WORKGROUP_SIZE;
    }
//!elif TRANSPOSED_DOWN
    var j = tid;
    while (j < dim) {
        let h_j = load_normed_elem(tok_base, j, inv_rms, cached);
        var gate_sum: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            gate_sum = fma(in_gate_down[r * dim + j], sh_u[r], gate_sum);
        }
        out_y[tok_base + j] = h_j * gw * lowrank_sigmoid_f32(gate_sum);
        j = j + WORKGROUP_SIZE;
    }
//!else
    var j = tid;
    while (j < dim) {
        let h_j = load_normed_elem(tok_base, j, inv_rms, cached);
        let down_row = j * params.rank;
        var gate_sum: f32 = 0.0;
        for (var r: u32 = 0u; r < rank; r = r + 1u) {
            gate_sum = fma(in_gate_down[down_row + r], sh_u[r], gate_sum);
        }
        out_y[tok_base + j] = h_j * gw * lowrank_sigmoid_f32(gate_sum);
        j = j + WORKGROUP_SIZE;
    }
//!endif
}
