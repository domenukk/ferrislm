/*! ---
name: inkling_nope_attn
description: "Zero-RoPE F32 KV append and single-pass online-softmax attention with dense 0..N-1 bindings, shared dynamic relative-position bias (d_rel, padded zero far-distance row), learned per-head sinks, and circular SWA windowing for inkling2_loop (Track L200)."
params:
  - WORKGROUP_SIZE = u32
  - IS_APPEND = bool
  - SUBGROUP = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, IS_APPEND: true, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, IS_APPEND: false, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, IS_APPEND: false, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/inkling_nope_common.tmpl.wgsl"

/// 48-byte (3 x 16-byte WebGPU uniform aligned) push constants matching `InklingNopeAttnParams`.
struct InklingNopeAttnParams {
    hdr: InklingNopeAttnHeader,
    kv_base_elems: u32,
    inv_sqrt_d: f32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: InklingNopeAttnParams;

//!if IS_APPEND
@group(0) @binding(0) var<storage, read> k_in: array<f32>;
@group(0) @binding(1) var<storage, read> v_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_cache: array<f32>;

/// Appends one token's `K` and `V` into the logical slot's `F32` KV ring buffer at `query_pos % kv_capacity`.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_kv_append_f32_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let kv_dim = params.hdr.kv_heads * params.hdr.head_dim;
    let i = gid.x;
    if (i >= kv_dim || params.hdr.kv_capacity == 0u) {
        return;
    }
    let slot = params.hdr.query_pos % params.hdr.kv_capacity;
    let dst = params.kv_base_elems + slot * kv_dim + i;
    k_cache[dst] = k_in[i];
    v_cache[dst] = v_in[i];
}
//!else
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> r_buf: array<f32>;
@group(0) @binding(2) var<storage, read> rel_bias: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read> v_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_ctx: array<f32>;

const MAX_D_REL: u32 = 64u;
const MAX_HEAD_DIM: u32 = 256u;

var<workgroup> sh_q: array<f32, MAX_HEAD_DIM>;
var<workgroup> sh_r: array<f32, MAX_D_REL>;
var<workgroup> sh_acc: array<f32, MAX_HEAD_DIM>;

/// Single-pass online-softmax zero-RoPE attention with shared `d_rel` bias and per-head sink.
/// One workgroup per query head (`Dispatch::linear(q_heads)`).
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_nope_attn_f32_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head_dim = params.hdr.head_dim;
    let d_rel = params.hdr.d_rel;
    let qh = wid.x;
    if (qh >= params.hdr.q_heads || head_dim == 0u || head_dim > MAX_HEAD_DIM || d_rel > MAX_D_REL || params.hdr.kv_capacity == 0u) {
        return;
    }

    let kvh = inkling_nope_kv_head(params.hdr.q_heads, params.hdr.kv_heads, qh);
    let kv_row_dim = params.hdr.kv_heads * head_dim;
    let q_base = qh * head_dim;
    let r_base = qh * d_rel;

    var d = tid;
    while (d < head_dim) {
        sh_q[d] = q_buf[q_base + d];
        sh_acc[d] = 0.0;
        d = d + WORKGROUP_SIZE;
    }
    var rd = tid;
    while (rd < d_rel) {
        sh_r[rd] = r_buf[r_base + rd];
        rd = rd + WORKGROUP_SIZE;
    }
    workgroupBarrier();

    // Seed online softmax with the learned per-head attention sink (zero value vector).
    var m = sinks[qh];
    var l: f32 = 1.0;

    let end_exclusive = params.hdr.query_pos + 1u;
    for (var key_pos = params.hdr.start_pos; key_pos < end_exclusive; key_pos = key_pos + 1u) {
        let slot = key_pos % params.hdr.kv_capacity;
        let kv_head_base = params.kv_base_elems + slot * kv_row_dim + kvh * head_dim;

        var part: f32 = 0.0;
        var i = tid;
        while (i < head_dim) {
            part = fma(sh_q[i], k_cache[kv_head_base + i], part);
            i = i + WORKGROUP_SIZE;
        }
        part = part * params.inv_sqrt_d;

        let dist = params.hdr.query_pos - key_pos;
        if (dist < params.hdr.rel_extent) {
            let rb_base = dist * d_rel;
            var ri = tid;
            while (ri < d_rel) {
                part = fma(sh_r[ri], rel_bias[rb_base + ri], part);
                ri = ri + WORKGROUP_SIZE;
            }
        }

//!if SUBGROUP
        let score = wg_reduce_sum_f32(part, tid, lane_id, sg_size);
//!else
        let score = wg_reduce_sum_f32(part, tid);
//!endif

        let step = inkling_online_softmax_step(m, l, score);
        l = step.new_l;
        m = step.new_m;

        var vi = tid;
        while (vi < head_dim) {
            sh_acc[vi] = fma(sh_acc[vi], step.alpha, step.p * v_cache[kv_head_base + vi]);
            vi = vi + WORKGROUP_SIZE;
        }
    }

    let inv_l = 1.0 / max(l, INKLING_SOFTMAX_DENOM_MIN);
    var out_i = tid;
    while (out_i < head_dim) {
        out_ctx[q_base + out_i] = sh_acc[out_i] * inv_l;
        out_i = out_i + WORKGROUP_SIZE;
    }
}
//!endif
