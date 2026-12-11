/*! ---
name: kda_chunkwise_wy
description: "Chunkwise Parallel WY / UT Transform Kernel for KDA (Qwen3.5-9B) Prefill (L110.C.1)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NUM_HEADS = u32
  - HEAD_DIM = u32
  - CHUNK_SIZE = u32
  - SUBGROUP = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, HEAD_DIM: 128, CHUNK_SIZE: 64, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, HEAD_DIM: 128, CHUNK_SIZE: 64, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NUM_HEADS: 16, HEAD_DIM: 128, CHUNK_SIZE: 32, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, NUM_HEADS: 16, HEAD_DIM: 128, CHUNK_SIZE: 32, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

const KDA_NUM_HEADS: u32 = NUM_HEADS;
const TRIL_SIZE: u32 = (CHUNK_SIZE * (CHUNK_SIZE + 1u)) / 2u;
const MIN_DECAY_FLOOR: f32 = 1e-30;
const SUBGROUP_SCRATCH_SLOTS: u32 = 16u;

struct KdaChunkwiseWyParams {
    num_heads: u32,
    head_dim: u32,
    chunk_start: u32,
    chunk_len: u32,
}

var<push_constant> params: KdaChunkwiseWyParams;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_k: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_v: array<Scalar>;
@group(0) @binding(3) var<storage, read> in_decay: array<Scalar>;
@group(0) @binding(4) var<storage, read> in_beta: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;

/// Packed lower-triangular 64x64 / 32x32 WY matrix (`2080 * 4 = 8320 B` for `CHUNK_SIZE = 64`).
var<workgroup> sh_tril: array<f32, TRIL_SIZE>;
/// Workgroup reduction and broadcast scratch (`128 * 4 = 512 B`).
var<workgroup> sh_red: array<f32, WORKGROUP_SIZE>;

fn tril_idx(row: u32, col: u32) -> u32 {
    return (row * (row + 1u)) / 2u + col;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_chunkwise_wy_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    let sg_lane = lane_id;
//!endif
    let head = wid.x;
    let valid_head = head < min(params.num_heads, NUM_HEADS);
    let h_dim = min(params.head_dim, HEAD_DIM);
    let tid = lid.x;
    let c_len = min(params.chunk_len, CHUNK_SIZE);

    // 1. Compute intra-chunk cumulative log-decay g_{t, tid} along key dimension j = tid
    var g_j: array<f32, CHUNK_SIZE>;
    var acc_log: f32 = 0.0;
    for (var t = 0u; t < c_len; t = t + 1u) {
        let tok = params.chunk_start + t;
        let idx = (tok * params.num_heads + head) * h_dim + tid;
        var d_val: f32 = 1.0;
        if (valid_head && tid < h_dim) {
            d_val = max(f32(in_decay[idx]), MIN_DECAY_FLOOR);
        }
        acc_log = acc_log + log(d_val);
        g_j[t] = acc_log;
    }

    // 2. Form strict lower-triangular decayed key Gram matrix L_{t, tau} = sum_j k_{t,j} * exp(g_{t,j} - g_{tau,j}) * k_{tau,j}
    for (var t = 0u; t < c_len; t = t + 1u) {
        let tok_t = params.chunk_start + t;
        var k_t: f32 = 0.0;
        if (valid_head && tid < h_dim) {
            k_t = f32(in_k[(tok_t * params.num_heads + head) * h_dim + tid]);
        }
        for (var tau = 0u; tau < t; tau = tau + 1u) {
            let tok_tau = params.chunk_start + tau;
            var k_tau: f32 = 0.0;
            if (valid_head && tid < h_dim) {
                k_tau = f32(in_k[(tok_tau * params.num_heads + head) * h_dim + tid]);
            }
            let rel_decay = exp(g_j[t] - g_j[tau]);
            let contrib = select(0.0, k_t * rel_decay * k_tau, valid_head && tid < h_dim);
//!if SUBGROUP
            let sg_sum = subgroupAdd(contrib);
            let sg_idx = tid / sg_size;
            let num_sgs = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
            if (sg_lane == 0u && sg_idx < SUBGROUP_SCRATCH_SLOTS) {
                sh_red[sg_idx] = sg_sum;
            }
            workgroupBarrier();
            if (tid == 0u) {
                var sum_k: f32 = 0.0;
                for (var s = 0u; s < num_sgs; s = s + 1u) {
                    sum_k = sum_k + sh_red[s];
                }
                sh_tril[tril_idx(t, tau)] = sum_k;
            }
            workgroupBarrier();
//!else
            sh_red[tid] = contrib;
            workgroupBarrier();
            for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride = stride >> 1u) {
                if (tid < stride) {
                    sh_red[tid] = sh_red[tid] + sh_red[tid + stride];
                }
                workgroupBarrier();
            }
            if (tid == 0u) {
                sh_tril[tril_idx(t, tau)] = sh_red[0u];
            }
            workgroupBarrier();
//!endif
        }
    }

    // 3. Parallel forward substitution to invert (I + StrictLower(Diag(beta) * L)) into T_wy
    for (var t = 0u; t < c_len; t = t + 1u) {
        let tok_t = params.chunk_start + t;
        var beta_t: f32 = 0.0;
        if (valid_head) {
            beta_t = f32(in_beta[tok_t * params.num_heads + head]);
        }
        if (tid < t) {
            sh_red[tid] = sh_tril[tril_idx(t, tid)];
        }
        workgroupBarrier();

        if (tid == 0u) {
            sh_tril[tril_idx(t, t)] = beta_t;
        }
        for (var tau = tid; tau < t; tau = tau + WORKGROUP_SIZE) {
            var sum_wy: f32 = 0.0;
            for (var m = tau; m < t; m = m + 1u) {
                sum_wy = sum_wy + sh_red[m] * sh_tril[tril_idx(m, tau)];
            }
            // Intra-chunk Householder correction term:
            sh_tril[tril_idx(t, tau)] = -beta_t * sum_wy;
        }
        workgroupBarrier();
    }

    // 4. Value-row parallel Householder projection p_{t, r} = (S_{-1, r} * exp(g_t)) . k_t for row r = tid
    let state_row_base = (head * h_dim + tid) * h_dim;
    var v_minus_p: array<f32, CHUNK_SIZE>;
    for (var t = 0u; t < c_len; t = t + 1u) {
        let tok_t = params.chunk_start + t;
        var k_t_j: f32 = 0.0;
        if (valid_head && tid < h_dim) {
            k_t_j = f32(in_k[(tok_t * params.num_heads + head) * h_dim + tid]);
        }
        sh_red[tid] = exp(g_j[t]) * k_t_j;
        workgroupBarrier();

        if (valid_head && tid < h_dim) {
            var p_t_r: f32 = 0.0;
            for (var j = 0u; j < h_dim; j = j + 1u) {
                p_t_r = p_t_r + state[state_row_base + j] * sh_red[j];
            }
            let v_t_r = f32(in_v[(tok_t * params.num_heads + head) * h_dim + tid]);
            // Inter-chunk Householder state correction (v_t - (S_{-1} * exp(g_t)) @ k_t):
            v_minus_p[t] = v_t_r - p_t_r;
        }
        workgroupBarrier();
    }

    // 5. Apply WY matrix T_wy to obtain exact orthogonalized deltas delta_{t, r} for all t in 0..c_len
    var delta_r: array<f32, CHUNK_SIZE>;
    if (valid_head && tid < h_dim) {
        for (var t = 0u; t < c_len; t = t + 1u) {
            var d_acc: f32 = 0.0;
            for (var tau = 0u; tau <= t; tau = tau + 1u) {
                d_acc = d_acc + sh_tril[tril_idx(t, tau)] * v_minus_p[tau];
            }
            delta_r[t] = d_acc;
        }
    }
    workgroupBarrier();

    // 6. Update inter-chunk state S_{t, r, j} and emit outputs y_{t, r} across the chunk
    for (var t = 0u; t < c_len; t = t + 1u) {
        let tok_t = params.chunk_start + t;
        let h_base = (tok_t * params.num_heads + head) * h_dim;
        let del_t = delta_r[t];

        // Broadcast d_{t, j} and k_{t, j} to update state row r = tid
        if (valid_head && tid < h_dim) {
            sh_red[tid] = f32(in_decay[h_base + tid]);
        } else {
            sh_red[tid] = 1.0;
        }
        workgroupBarrier();
        if (valid_head && tid < h_dim) {
            for (var j = 0u; j < h_dim; j = j + 1u) {
                state[state_row_base + j] = state[state_row_base + j] * sh_red[j];
            }
        }
        workgroupBarrier();

        if (valid_head && tid < h_dim) {
            sh_red[tid] = f32(in_k[h_base + tid]);
        } else {
            sh_red[tid] = 0.0;
        }
        workgroupBarrier();
        if (valid_head && tid < h_dim) {
            for (var j = 0u; j < h_dim; j = j + 1u) {
                state[state_row_base + j] = state[state_row_base + j] + del_t * sh_red[j];
            }
        }
        workgroupBarrier();

        if (valid_head && tid < h_dim) {
            sh_red[tid] = f32(in_q[h_base + tid]);
        } else {
            sh_red[tid] = 0.0;
        }
        workgroupBarrier();
        if (valid_head && tid < h_dim) {
            var y_acc: f32 = 0.0;
            for (var j = 0u; j < h_dim; j = j + 1u) {
                y_acc = y_acc + state[state_row_base + j] * sh_red[j];
            }
            out_y[h_base + tid] = Scalar(y_acc);
        }
        workgroupBarrier();
    }
}
