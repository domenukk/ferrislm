/*! ---
name: kda
description: "Kimi Delta Attention recurrent and prefill chunked scan State S: [NUM_HEADS, HEAD_DIM, HEAD_DIM] Scalar (heads, d_v, d_k)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SUBGROUP: true }
--- */


struct KdaParams {
    num_heads: u32,
    head_dim: u32,
    seq_len: u32,
}

var<push_constant> params: KdaParams;

//!include "./include/kda_recurrent_bindings.tmpl.wgsl" with Scalar = Scalar
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;   // [NUM_HEADS, HEAD_DIM] or [seq_len, NUM_HEADS, HEAD_DIM]

var<workgroup> sh_decay: array<Scalar, WORKGROUP_SIZE>;
var<workgroup> sh_k: array<Scalar, WORKGROUP_SIZE>;
var<workgroup> sh_q: array<Scalar, WORKGROUP_SIZE>;

/// Maximum columns per lane in the coalesced subgroup scan paths (`head_dim <= 8 * sg_size`).
const KDA_SG_MAX_COLS: u32 = 8u;

//!if SUBGROUP
/// Butterfly sum across each independent 32-lane half-subgroup inside wave32 or wave64 (L188.D).
/// XOR masks 16/8/4/2/1 never cross bit 5, so lanes 0..31 and 32..63 reduce independently with 0 barriers.
fn kda_reduce_32_lanes(val: f32) -> f32 {
    var sum = val;
    sum = sum + subgroupShuffleXor(sum, 16u);
    sum = sum + subgroupShuffleXor(sum, 8u);
    sum = sum + subgroupShuffleXor(sum, 4u);
    sum = sum + subgroupShuffleXor(sum, 2u);
    sum = sum + subgroupShuffleXor(sum, 1u);
    return sum;
}

fn kda_step_head_subgroup(
    head: u32,
    valid_head: bool,
    hdim: u32,
    tok_head_base: u32,
    beta_idx: u32,
    tid: u32,
    lane_id: u32,
    sg_size: u32,
) {
    let cols = hdim / sg_size;
    let num_warps = WORKGROUP_SIZE / sg_size;
    let warp_id = tid / sg_size;
    let row_steps = (hdim + num_warps - 1u) / num_warps;
    let head_state_base = head * hdim;

    var dec_r: array<f32, KDA_SG_MAX_COLS>;
    var k_r: array<f32, KDA_SG_MAX_COLS>;
    var q_r: array<f32, KDA_SG_MAX_COLS>;
    for (var c = 0u; c < KDA_SG_MAX_COLS; c = c + 1u) {
        dec_r[c] = 0.0;
        k_r[c] = 0.0;
        q_r[c] = 0.0;
        if (valid_head && c < cols) {
            let col_idx = tok_head_base + lane_id + c * sg_size;
            dec_r[c] = f32(decay[col_idx]);
            k_r[c] = f32(in_k[col_idx]);
            q_r[c] = f32(in_q[col_idx]);
        }
    }
    var b_lane: f32 = 0.0;
    if (valid_head && lane_id == 0u) {
        b_lane = f32(beta[beta_idx]);
    }
    let b_val = subgroupBroadcastFirst(b_lane);

    for (var rs = 0u; rs < row_steps; rs = rs + 1u) {
        let row = rs * num_warps + warp_id;
        let row_active = valid_head && row < hdim;
        let row_base = (head_state_base + row) * hdim;
        var s_dec: array<f32, KDA_SG_MAX_COLS>;
        var kv_part: f32 = 0.0;
        for (var c = 0u; c < KDA_SG_MAX_COLS; c = c + 1u) {
            s_dec[c] = 0.0;
            if (row_active && c < cols) {
                let decayed = f32(state_s[row_base + lane_id + c * sg_size]) * dec_r[c];
                s_dec[c] = decayed;
                kv_part = kv_part + decayed * k_r[c];
            }
        }
        let kv_mem = subgroupAdd(kv_part);
        var d_lane: f32 = 0.0;
        if (row_active && lane_id == 0u) {
            d_lane = (f32(in_v[tok_head_base + row]) - kv_mem) * b_val;
        }
        let delta = subgroupBroadcastFirst(d_lane);
        var out_part: f32 = 0.0;
        for (var c = 0u; c < KDA_SG_MAX_COLS; c = c + 1u) {
            if (row_active && c < cols) {
                let updated = s_dec[c] + delta * k_r[c];
                state_s[row_base + lane_id + c * sg_size] = Scalar(updated);
                out_part = out_part + updated * q_r[c];
            }
        }
        let out_acc = subgroupAdd(out_part);
        if (row_active && lane_id == 0u) {
            out_y[tok_head_base + row] = Scalar(out_acc);
        }
    }
}
//!endif

// 1 workgroup per head (NUM_HEADS workgroups total); coalesced subgroup row reductions when
// SUBGROUP is enabled and head_dim is a multiple of sg_size, portable row-per-thread fallback else.
@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_recurrent_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
    let tid = lid.x;

//!if SUBGROUP
    let raw_hdim = params.head_dim;
    if ((sg_size == 16u || sg_size == 32u || sg_size == 64u)
        && sg_size <= WORKGROUP_SIZE
        && raw_hdim >= sg_size
        && (raw_hdim % sg_size) == 0u
        && (raw_hdim / sg_size) <= KDA_SG_MAX_COLS) {
        kda_step_head_subgroup(
            head,
            valid_head,
            raw_hdim,
            head * raw_hdim,
            head,
            tid,
            lane_id,
            sg_size,
        );
        return;
    }
//!endif

    let head_dim = min(params.head_dim, WORKGROUP_SIZE);
    let state_base = (head * head_dim + tid) * head_dim;
    let head_base = head * head_dim;

    // Cooperatively load decay, in_k, and in_q into workgroup shared memory
    if (tid < head_dim) {
        if (valid_head) {
            sh_decay[tid] = decay[head_base + tid];
            sh_k[tid] = in_k[head_base + tid];
            sh_q[tid] = in_q[head_base + tid];
        } else {
            sh_decay[tid] = Scalar(0.0);
            sh_k[tid] = Scalar(0.0);
            sh_q[tid] = Scalar(0.0);
        }
    }
    workgroupBarrier();

    if (valid_head && tid < head_dim) {
        // 1. Compute decayed state and kv memory in f32 without writing to global memory yet
        var kv_mem: f32 = 0.0;
        for (var col = 0u; col < head_dim; col = col + 1u) {
            let s_idx = state_base + col;
            let decayed = f32(state_s[s_idx]) * f32(sh_decay[col]);
            kv_mem = kv_mem + decayed * f32(sh_k[col]);
        }

        // 2. Compute delta = (v[d_v] - kv_mem) * beta[head]
        let b = f32(beta[head]);
        let delta = (f32(in_v[head_base + tid]) - kv_mem) * b;

        // 3. Fused state update & output projection: single global memory write to state_s
        var out_acc: f32 = 0.0;
        for (var col = 0u; col < head_dim; col = col + 1u) {
            let s_idx = state_base + col;
            let updated = f32(state_s[s_idx]) * f32(sh_decay[col]) + delta * f32(sh_k[col]);
            state_s[s_idx] = Scalar(updated);
            out_acc = out_acc + updated * f32(sh_q[col]);
        }

        out_y[head_base + tid] = Scalar(out_acc);
    }
}

// kda_chunk_kernel:
// Prefill chunked recurrence scanning over T tokens in sequence.
@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_chunk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let valid_head = head < params.num_heads;
    let tid = lid.x;
    let seq_len = params.seq_len;

//!if SUBGROUP
    let raw_hdim = params.head_dim;
    if ((sg_size == 16u || sg_size == 32u || sg_size == 64u)
        && sg_size <= WORKGROUP_SIZE
        && raw_hdim >= sg_size
        && (raw_hdim % sg_size) == 0u
        && (raw_hdim / sg_size) <= KDA_SG_MAX_COLS) {
        let sg_stride = params.num_heads * raw_hdim;
        for (var t = 0u; t < seq_len; t = t + 1u) {
            kda_step_head_subgroup(
                head,
                valid_head,
                raw_hdim,
                t * sg_stride + head * raw_hdim,
                t * params.num_heads + head,
                tid,
                lane_id,
                sg_size,
            );
        }
        return;
    }
//!endif

    let head_dim = min(params.head_dim, WORKGROUP_SIZE);
    let head_stride = params.num_heads * head_dim;
    let state_base = (head * head_dim + tid) * head_dim;

    for (var t = 0u; t < seq_len; t = t + 1u) {
        let tok_head_base = t * head_stride + head * head_dim;
        let beta_idx = t * params.num_heads + head;

        // Cooperatively load decay, in_k, and in_q for token t
        if (tid < head_dim) {
            if (valid_head) {
                sh_decay[tid] = decay[tok_head_base + tid];
                sh_k[tid] = in_k[tok_head_base + tid];
                sh_q[tid] = in_q[tok_head_base + tid];
            } else {
                sh_decay[tid] = Scalar(0.0);
                sh_k[tid] = Scalar(0.0);
                sh_q[tid] = Scalar(0.0);
            }
        }
        workgroupBarrier();

        if (valid_head && tid < head_dim) {
            // 1. Compute decayed state and kv_mem in f32 without intermediate global memory write
            var kv_mem: f32 = 0.0;
            for (var col = 0u; col < head_dim; col = col + 1u) {
                let s_idx = state_base + col;
                let decayed = f32(state_s[s_idx]) * f32(sh_decay[col]);
                kv_mem = kv_mem + decayed * f32(sh_k[col]);
            }

            // 2. Delta
            let b = f32(beta[beta_idx]);
            let delta = (f32(in_v[tok_head_base + tid]) - kv_mem) * b;

            // 3. Fused state update & output projection
            var out_acc: f32 = 0.0;
            for (var col = 0u; col < head_dim; col = col + 1u) {
                let s_idx = state_base + col;
                let updated = f32(state_s[s_idx]) * f32(sh_decay[col]) + delta * f32(sh_k[col]);
                state_s[s_idx] = Scalar(updated);
                out_acc = out_acc + updated * f32(sh_q[col]);
            }

            out_y[tok_head_base + tid] = Scalar(out_acc);
        }
        workgroupBarrier();
    }
}

/// Lanes sharing one state row in `kda_chunk_rows_kernel`; lane `l` keeps columns
/// `l, l + CHUNK_LANES, ...` of the row in registers.
const CHUNK_LANES: u32 = 32u;
/// Largest `head_dim / CHUNK_LANES` the register arrays hold (`head_dim <= 256`).
const CHUNK_MAX_COLS: u32 = 8u;
/// State rows owned by one `kda_chunk_rows_kernel` workgroup.
const CHUNK_ROWS: u32 = WORKGROUP_SIZE / CHUNK_LANES;
/// Workgroup SRAM staging capacity for `(decay, k, q)` tiles (`2` tokens at `head_dim=128`, `1` at `256`).
/// Keeps `kda_chunk_rows_kernel` LDS at `4.1 KB` for full RDNA2/mobile wave occupancy (`L188.D`).
const KDA_STAGE_ELEMS: u32 = 256u;

var<workgroup> sh_kv_partial: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_out_partial: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_delta: array<f32, CHUNK_ROWS>;
var<workgroup> sh_chunk_sg: array<f32, 8>;
var<workgroup> sh_stage_decay: array<f32, KDA_STAGE_ELEMS>;
var<workgroup> sh_stage_k: array<f32, KDA_STAGE_ELEMS>;
var<workgroup> sh_stage_q: array<f32, KDA_STAGE_ELEMS>;

/// Cooperatively stages `tile_t` consecutive tokens of `(decay, in_k, in_q)` for `head` into
/// workgroup SRAM so all `CHUNK_ROWS = 4` state rows share one coalesced global read (`L188.D`).
fn stage_kda_token_tile(
    tid: u32,
    head: u32,
    valid_head: bool,
    head_dim: u32,
    head_stride: u32,
    t_base: u32,
    tile_t: u32,
) {
    let total_elems = tile_t * head_dim;
    for (var idx = tid; idx < total_elems; idx = idx + WORKGROUP_SIZE) {
        let dt = idx / head_dim;
        let col = idx % head_dim;
        let g_idx = (t_base + dt) * head_stride + head * head_dim + col;
        sh_stage_decay[idx] = select(0.0, f32(decay[g_idx]), valid_head);
        sh_stage_k[idx] = select(0.0, f32(in_k[g_idx]), valid_head);
        sh_stage_q[idx] = select(0.0, f32(in_q[g_idx]), valid_head);
    }
    workgroupBarrier();
}

// kda_chunk_rows_kernel:
// The kda_chunk scan (same update rule and layouts) with the state held in registers, multi-token
// cooperative SRAM staging of (decay, k, q) across all CHUNK_ROWS=4 rows, and zero-barrier
// wave32/wave64 subgroup reductions (L188.D).
@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_chunk_rows_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let head_dim = params.head_dim;
    let local_row = lid.x / CHUNK_LANES;
    let lane = lid.x % CHUNK_LANES;
    let row = wid.y * CHUNK_ROWS + local_row;
    let cols = head_dim / CHUNK_LANES;
    let valid_head = head < params.num_heads;
    let in_bounds = valid_head && row < head_dim;
    let state_base = (head * head_dim + row) * head_dim;
    let head_stride = params.num_heads * head_dim;
    let max_tile_t = max(KDA_STAGE_ELEMS / max(head_dim, 1u), 1u);

    var s: array<f32, CHUNK_MAX_COLS>;
    for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
        s[c] = 0.0;
        if (in_bounds && c < cols) {
            s[c] = f32(state_s[state_base + lane + c * CHUNK_LANES]);
        }
    }

//!if SUBGROUP
    if (sg_size == CHUNK_LANES || sg_size == 64u) {
        let is_wave32 = sg_size == CHUNK_LANES;
        for (var t_base = 0u; t_base < params.seq_len; t_base = t_base + max_tile_t) {
            let tile_t = min(max_tile_t, params.seq_len - t_base);
            stage_kda_token_tile(lid.x, head, valid_head, head_dim, head_stride, t_base, tile_t);

            for (var dt = 0u; dt < tile_t; dt = dt + 1u) {
                let t = t_base + dt;
                let tok_head_base = t * head_stride + head * head_dim;
                let stage_base = dt * head_dim;
                var dec: array<f32, CHUNK_MAX_COLS>;
                var key: array<f32, CHUNK_MAX_COLS>;
                var kv_part = 0.0;
                for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                    dec[c] = 0.0;
                    key[c] = 0.0;
                    if (in_bounds && c < cols) {
                        let s_off = stage_base + lane + c * CHUNK_LANES;
                        dec[c] = sh_stage_decay[s_off];
                        key[c] = sh_stage_k[s_off];
                        kv_part = fma(s[c] * dec[c], key[c], kv_part);
                    }
                }
                var kv_mem: f32 = 0.0;
                if (is_wave32) {
                    kv_mem = subgroupAdd(kv_part);
                } else {
                    kv_mem = kda_reduce_32_lanes(kv_part);
                }
                var delta = 0.0;
                if (in_bounds) {
                    delta = (f32(in_v[tok_head_base + row]) - kv_mem)
                        * f32(beta[t * params.num_heads + head]);
                }
                var out_part = 0.0;
                for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                    if (in_bounds && c < cols) {
                        let s_off = stage_base + lane + c * CHUNK_LANES;
                        s[c] = fma(delta, key[c], s[c] * dec[c]);
                        out_part = fma(s[c], sh_stage_q[s_off], out_part);
                    }
                }
                var out_acc: f32 = 0.0;
                if (is_wave32) {
                    out_acc = subgroupAdd(out_part);
                } else {
                    out_acc = kda_reduce_32_lanes(out_part);
                }
                if (lane == 0u && in_bounds) {
                    out_y[tok_head_base + row] = Scalar(out_acc);
                }
            }
            workgroupBarrier();
        }
        for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
            if (in_bounds && c < cols) {
                state_s[state_base + lane + c * CHUNK_LANES] = Scalar(s[c]);
            }
        }
        return;
    } else if (sg_size == 16u) {
        let sg_idx = lid.x >> 4u;
        let sg_lane = lid.x & 15u;
        let row_sg_base = local_row * 2u;
        for (var t_base = 0u; t_base < params.seq_len; t_base = t_base + max_tile_t) {
            let tile_t = min(max_tile_t, params.seq_len - t_base);
            stage_kda_token_tile(lid.x, head, valid_head, head_dim, head_stride, t_base, tile_t);

            for (var dt = 0u; dt < tile_t; dt = dt + 1u) {
                let t = t_base + dt;
                let tok_head_base = t * head_stride + head * head_dim;
                let stage_base = dt * head_dim;
                var dec: array<f32, CHUNK_MAX_COLS>;
                var key: array<f32, CHUNK_MAX_COLS>;
                var kv_part = 0.0;
                for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                    dec[c] = 0.0;
                    key[c] = 0.0;
                    if (in_bounds && c < cols) {
                        let s_off = stage_base + lane + c * CHUNK_LANES;
                        dec[c] = sh_stage_decay[s_off];
                        key[c] = sh_stage_k[s_off];
                        kv_part = fma(s[c] * dec[c], key[c], kv_part);
                    }
                }
                let kv_sg = subgroupAdd(kv_part);
                if (sg_lane == 0u) {
                    sh_chunk_sg[sg_idx] = kv_sg;
                }
                workgroupBarrier();
                let kv_mem = sh_chunk_sg[row_sg_base] + sh_chunk_sg[row_sg_base + 1u];
                var delta = 0.0;
                if (in_bounds) {
                    delta = (f32(in_v[tok_head_base + row]) - kv_mem)
                        * f32(beta[t * params.num_heads + head]);
                }
                var out_part = 0.0;
                for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                    if (in_bounds && c < cols) {
                        let s_off = stage_base + lane + c * CHUNK_LANES;
                        s[c] = fma(delta, key[c], s[c] * dec[c]);
                        out_part = fma(s[c], sh_stage_q[s_off], out_part);
                    }
                }
                let out_sg = subgroupAdd(out_part);
                workgroupBarrier();
                if (sg_lane == 0u) {
                    sh_chunk_sg[sg_idx] = out_sg;
                }
                workgroupBarrier();
                if (lane == 0u && in_bounds) {
                    out_y[tok_head_base + row] =
                        Scalar(sh_chunk_sg[row_sg_base] + sh_chunk_sg[row_sg_base + 1u]);
                }
                workgroupBarrier();
            }
        }
        for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
            if (in_bounds && c < cols) {
                state_s[state_base + lane + c * CHUNK_LANES] = Scalar(s[c]);
            }
        }
        return;
    }
//!endif

    for (var t_base = 0u; t_base < params.seq_len; t_base = t_base + max_tile_t) {
        let tile_t = min(max_tile_t, params.seq_len - t_base);
        stage_kda_token_tile(lid.x, head, valid_head, head_dim, head_stride, t_base, tile_t);

        for (var dt = 0u; dt < tile_t; dt = dt + 1u) {
            let t = t_base + dt;
            let tok_head_base = t * head_stride + head * head_dim;
            let stage_base = dt * head_dim;
            var dec: array<f32, CHUNK_MAX_COLS>;
            var key: array<f32, CHUNK_MAX_COLS>;
            var kv_part = 0.0;
            for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                dec[c] = 0.0;
                key[c] = 0.0;
                if (in_bounds && c < cols) {
                    let s_off = stage_base + lane + c * CHUNK_LANES;
                    dec[c] = sh_stage_decay[s_off];
                    key[c] = sh_stage_k[s_off];
                    kv_part = fma(s[c] * dec[c], key[c], kv_part);
                }
            }
            sh_kv_partial[lid.x] = kv_part;
            workgroupBarrier();

            if (lane == 0u) {
                var kv_mem = 0.0;
                for (var l = 0u; l < CHUNK_LANES; l = l + 1u) {
                    kv_mem += sh_kv_partial[local_row * CHUNK_LANES + l];
                }
                var d = 0.0;
                if (in_bounds) {
                    d = (f32(in_v[tok_head_base + row]) - kv_mem)
                        * f32(beta[t * params.num_heads + head]);
                }
                sh_delta[local_row] = d;
            }
            workgroupBarrier();

            let delta = sh_delta[local_row];
            var out_part = 0.0;
            for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
                if (in_bounds && c < cols) {
                    let s_off = stage_base + lane + c * CHUNK_LANES;
                    s[c] = fma(delta, key[c], s[c] * dec[c]);
                    out_part = fma(s[c], sh_stage_q[s_off], out_part);
                }
            }
            sh_out_partial[lid.x] = out_part;
            workgroupBarrier();

            if (lane == 0u && in_bounds) {
                var out_acc = 0.0;
                for (var l = 0u; l < CHUNK_LANES; l = l + 1u) {
                    out_acc += sh_out_partial[local_row * CHUNK_LANES + l];
                }
                out_y[tok_head_base + row] = Scalar(out_acc);
            }
        }
        workgroupBarrier();
    }

    for (var c = 0u; c < CHUNK_MAX_COLS; c = c + 1u) {
        if (in_bounds && c < cols) {
            state_s[state_base + lane + c * CHUNK_LANES] = Scalar(s[c]);
        }
    }
}
