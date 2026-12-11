/*! ---
name: inkling_nope_attn_wht_kv4
description: "Zero-RoPE online-softmax WHT-KV4 attention with single pre-rotated Q, hoisted superblock word loads, 64B LDS Gaussian LUT, shared d_rel bias, learned per-head sinks, optional DC-mean bias folding, and single post-unrotated V accumulation for inkling2_loop (Track L200)."
params:
  - WORKGROUP_SIZE = u32
  - WHT_BLOCK = u32
  - SUBGROUP = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!include "./include/wht_core.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP
//!include "./include/inkling_nope_common.tmpl.wgsl"

/// 48-byte (3 x 16-byte WebGPU uniform aligned) push constants matching `InklingNopeAttnWhtParams`.
struct InklingNopeAttnWhtParams {
    hdr: InklingNopeAttnHeader,
    kv_base_words: u32,
    words_per_head: u32,
    use_dc_mean: u32,
    inv_sqrt_d: f32,
}

var<push_constant> params: InklingNopeAttnWhtParams;

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> r_buf: array<f32>;
@group(0) @binding(2) var<storage, read> rel_bias: array<f32>;
@group(0) @binding(3) var<storage, read> sinks: array<f32>;
@group(0) @binding(4) var<storage, read> dc_mean: array<f32>;
@group(0) @binding(5) var<storage, read> k_kv4_words: array<u32>;
@group(0) @binding(6) var<storage, read> v_kv4_words: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_ctx: array<f32>;

const GAUSS4_LUT_LEN: u32 = 16u;
var<workgroup> sh_gauss4: array<f32, GAUSS4_LUT_LEN>;

/// Single-pass online-softmax zero-RoPE WHT-KV4 attention (`head_dim == WHT_BLOCK == WORKGROUP_SIZE`).
/// Pairs with `wht_kv_pack_kernel` for zero-per-token-WHT decoding and `FLMIKV1` bit-exact layout.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn inkling_nope_attn_wht_kv4_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let qh = wid.x;
    if (qh >= params.hdr.q_heads || params.hdr.head_dim != WHT_BLOCK || params.hdr.kv_capacity == 0u) {
        return;
    }

    if (tid < GAUSS4_LUT_LEN) {
        sh_gauss4[tid] = decode_gauss4(tid);
    }

    let kvh = inkling_nope_kv_head(params.hdr.q_heads, params.hdr.kv_heads, qh);
    let q_base = qh * WHT_BLOCK;
    let q_raw = q_buf[q_base + tid];
    sh_wht[tid] = q_raw;

    var dc_part: f32 = 0.0;
    if (params.use_dc_mean != 0u) {
        dc_part = q_raw * dc_mean[kvh * WHT_BLOCK + tid];
    }
//!if SUBGROUP
    let dc_bias = wg_reduce_sum_f32(dc_part, tid, lane_id, sg_size);
//!else
    let dc_bias = wg_reduce_sum_f32(dc_part, tid);
//!endif
    let scaled_dc_bias = select(0.0, dc_bias * params.inv_sqrt_d, params.use_dc_mean != 0u);

    workgroupBarrier();
//!if SUBGROUP
    wht_rotate_sh(tid, lane_id, sg_size);
//!else
    wht_rotate_sh(tid);
//!endif
    let reg_q_scaled = sh_wht[tid] * params.inv_sqrt_d;
    let has_r = tid < params.hdr.d_rel;
    let r_idx = select(0u, qh * params.hdr.d_rel + tid, has_r);
    let reg_r = select(0.0, r_buf[r_idx], has_r);

    let sb_idx = tid >> 6u;
    let in_sb = tid & 63u;
    let sub_idx = (in_sb >> 5u) & 1u;
    let nib_word_off = 1u + (in_sb >> 3u);
    let nib_shift = (in_sb & 7u) * 4u;
    let sb_word_off = sb_idx * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let words_per_token = params.hdr.kv_heads * params.words_per_head;

    var m = sinks[qh];
    var l: f32 = 1.0;
    var reg_acc: f32 = 0.0;

    let end_exclusive = params.hdr.query_pos + 1u;
    for (var key_pos = params.hdr.start_pos; key_pos < end_exclusive; key_pos = key_pos + 1u) {
        let slot = key_pos % params.hdr.kv_capacity;
        let head_word_base = params.kv_base_words
            + slot * words_per_token
            + kvh * params.words_per_head
            + sb_word_off;

        // Hoist all 4 global u32 loads before LDS LUT decode (avoids s_waitcnt serialization).
        let k_scale_w = k_kv4_words[head_word_base];
        let k_nib_w = k_kv4_words[head_word_base + nib_word_off];
        let v_scale_w = v_kv4_words[head_word_base];
        let v_nib_w = v_kv4_words[head_word_base + nib_word_off];

        let k_sigma = wht_unpack_bf16(k_scale_w, sub_idx);
        let k_val = k_sigma * sh_gauss4[(k_nib_w >> nib_shift) & 0x0Fu];
        let v_sigma = wht_unpack_bf16(v_scale_w, sub_idx);
        let v_val = v_sigma * sh_gauss4[(v_nib_w >> nib_shift) & 0x0Fu];

        let dist = params.hdr.query_pos - key_pos;
        let has_rel = (tid < params.hdr.d_rel) && (dist < params.hdr.rel_extent);
        let rb_idx = select(0u, dist * params.hdr.d_rel + tid, has_rel);
        let rb_val = select(0.0, rel_bias[rb_idx], has_rel);
        let part = fma(reg_q_scaled, k_val, reg_r * rb_val);

//!if SUBGROUP
        let score = wg_reduce_sum_f32(part, tid, lane_id, sg_size) + scaled_dc_bias;
//!else
        let score = wg_reduce_sum_f32(part, tid) + scaled_dc_bias;
//!endif

        let step = inkling_online_softmax_step(m, l, score);
        l = step.new_l;
        reg_acc = fma(reg_acc, step.alpha, step.p * v_val);
        m = step.new_m;
    }

    let inv_l = 1.0 / max(l, INKLING_SOFTMAX_DENOM_MIN);
    sh_wht[tid] = reg_acc * inv_l;
    workgroupBarrier();
//!if SUBGROUP
    wht_unrotate_sh(tid, lane_id, sg_size);
//!else
    wht_unrotate_sh(tid);
//!endif
    out_ctx[q_base + tid] = sh_wht[tid];
}
