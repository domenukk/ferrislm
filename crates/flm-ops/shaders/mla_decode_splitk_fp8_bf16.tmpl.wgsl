/*! ---
name: mla_decode_splitk_fp8_bf16
description: "Vectorized Split-Precision MLA Decode shader (L103.G.1, L188.E) for KvPrecision::MlaLatentFp8RopeBf16 with TILE_KV shared-latent vec4 + subgroup-parallel reduction"
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 128, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/common.tmpl.wgsl" with Scalar = f32
//!include "./include/fp8_e4m3.tmpl.wgsl"
//!include "./include/mla_splitk_common.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE

const SOFTMAX_EPSILON: f32 = 1e-20;

struct MlaSplitKvDecodeParams {
    seq_len: u32,
    latent_dim: u32,
    rope_dim: u32,
    inv_sqrt_d_bits: u32,
}

@group(0) @binding(0) var<storage, read> q_latent: array<f32>;
@group(0) @binding(1) var<storage, read> q_rope: array<f32>;
@group(0) @binding(2) var<storage, read> c_kv_fp8_words: array<u32>;
@group(0) @binding(3) var<storage, read> c_kv_scales: array<f32>;
@group(0) @binding(4) var<storage, read> k_rope_bf16_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_latent_ctx: array<f32>;
var<push_constant> params: MlaSplitKvDecodeParams;

var<workgroup> sh_sg_dots: array<f32, SH_DOTS_LEN>;
var<workgroup> sh_scores: array<f32, TILE_KV>;
var<workgroup> sh_max: f32;
var<workgroup> sh_denom: f32;
var<workgroup> sh_alpha: f32;

fn decode_fp8_e4m3_v4(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        decode_fp8_e4m3(packed & 0xFFu),
        decode_fp8_e4m3((packed >> 8u) & 0xFFu),
        decode_fp8_e4m3((packed >> 16u) & 0xFFu),
        decode_fp8_e4m3((packed >> 24u) & 0xFFu),
    );
}

fn reduce_tile_dots_portable(tid: u32, tile_len: u32, scale_attn: f32) {
    mla_splitk_reduce_tile_dots_portable(tid, tile_len, 0u, scale_attn);
}

fn update_tile_softmax(tid: u32, tile_len: u32) {
    if (tid == 0u) {
        let st = mla_splitk_softmax_tile_weights(0u, tile_len, sh_max, sh_denom);
        sh_max = st.x;
        sh_denom = st.y;
        sh_alpha = st.z;
    }
    workgroupBarrier();
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_decode_splitk_fp8_latent_bf16_rope_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let seq_len = params.seq_len;
    let latent_dim = params.latent_dim;
    let rope_dim = params.rope_dim;
    let scale_attn = bitcast<f32>(params.inv_sqrt_d_bits);
    let latent_words_per_tok = latent_dim / 4u;
    let rope_words_per_tok = rope_dim / 2u;

    if (tid == 0u) {
        sh_max = NEG_INF;
        sh_denom = 0.0;
        sh_alpha = 0.0;
    }
    workgroupBarrier();

//!if SUBGROUP
    let can_fast_sg = sg_size >= 16u
        && (sg_size >= WORKGROUP_SIZE || (WORKGROUP_SIZE % sg_size) == 0u)
        && ((WORKGROUP_SIZE + sg_size - 1u) / sg_size) * TILE_KV <= SH_DOTS_LEN;
    let num_sgs = max(WORKGROUP_SIZE / sg_size, 1u);
    let sg_id = tid / sg_size;
//!endif

    if (latent_words_per_tok <= WORKGROUP_SIZE) {
        let valid_lat = tid < latent_words_per_tok;
        var q_lat4 = vec4<f32>(0.0);
        if (valid_lat) {
            let q_idx = tid * 4u;
            q_lat4 = vec4<f32>(
                q_latent[q_idx],
                q_latent[q_idx + 1u],
                q_latent[q_idx + 2u],
                q_latent[q_idx + 3u],
            );
        }
        var acc4 = vec4<f32>(0.0);
        var kv_lat: array<vec4<f32>, TILE_KV>;

        for (var t0 = 0u; t0 < seq_len; t0 = t0 + TILE_KV) {
            let tile_len = min(TILE_KV, seq_len - t0);
            for (var j = 0u; j < tile_len; j = j + 1u) {
                let tok = t0 + j;
                let c_scale = c_kv_scales[tok];
                let l_base = tok * latent_words_per_tok;
                var kv4 = vec4<f32>(0.0);
                if (valid_lat) {
                    kv4 = decode_fp8_e4m3_v4(c_kv_fp8_words[l_base + tid]) * c_scale;
                }
                kv_lat[j] = kv4;
                var p = dot(q_lat4, kv4);
                let r_base = tok * rope_words_per_tok;
                for (var rw = tid; rw < rope_words_per_tok; rw = rw + WORKGROUP_SIZE) {
                    let packed_r = k_rope_bf16_words[r_base + rw];
                    let r_idx = rw * 2u;
                    p = p
                        + bf16_lo_to_f32(packed_r) * q_rope[r_idx]
                        + bf16_hi_to_f32(packed_r) * q_rope[r_idx + 1u];
                }
//!if SUBGROUP
                if (can_fast_sg) {
                    let sg_sum = subgroupAdd(p);
                    if (lane_id == 0u) {
                        sh_sg_dots[j * num_sgs + sg_id] = sg_sum;
                    }
                } else {
                    sh_sg_dots[j * WORKGROUP_SIZE + tid] = p;
                }
//!else
                sh_sg_dots[j * WORKGROUP_SIZE + tid] = p;
//!endif
            }
            workgroupBarrier();

//!if SUBGROUP
            if (can_fast_sg) {
                if (tid < tile_len) {
                    let base = tid * num_sgs;
                    var total = 0.0f;
                    for (var s = 0u; s < num_sgs; s = s + 1u) {
                        total = total + sh_sg_dots[base + s];
                    }
                    sh_scores[tid] = total * scale_attn;
                }
                workgroupBarrier();
            } else {
                reduce_tile_dots_portable(tid, tile_len, scale_attn);
            }
//!else
            reduce_tile_dots_portable(tid, tile_len, scale_attn);
//!endif

            update_tile_softmax(tid, tile_len);
            acc4 = acc4 * sh_alpha;
            for (var j = 0u; j < tile_len; j = j + 1u) {
                acc4 = acc4 + sh_scores[j] * kv_lat[j];
            }
        }

        let inv_denom = 1.0 / max(sh_denom, SOFTMAX_EPSILON);
        if (valid_lat) {
            let out4 = acc4 * inv_denom;
            let o_idx = tid * 4u;
            out_latent_ctx[o_idx] = out4.x;
            out_latent_ctx[o_idx + 1u] = out4.y;
            out_latent_ctx[o_idx + 2u] = out4.z;
            out_latent_ctx[o_idx + 3u] = out4.w;
        }
        return;
    }

    for (var d = tid; d < latent_dim; d = d + WORKGROUP_SIZE) {
        out_latent_ctx[d] = 0.0;
    }
    workgroupBarrier();

    for (var t0 = 0u; t0 < seq_len; t0 = t0 + TILE_KV) {
        let tile_len = min(TILE_KV, seq_len - t0);
        for (var j = 0u; j < tile_len; j = j + 1u) {
            let tok = t0 + j;
            let c_scale = c_kv_scales[tok];
            let l_base = tok * latent_words_per_tok;
            var p = 0.0f;
            for (var w = tid; w < latent_words_per_tok; w = w + WORKGROUP_SIZE) {
                let q_idx = w * 4u;
                let q4 = vec4<f32>(
                    q_latent[q_idx],
                    q_latent[q_idx + 1u],
                    q_latent[q_idx + 2u],
                    q_latent[q_idx + 3u],
                );
                p = p + dot(q4, decode_fp8_e4m3_v4(c_kv_fp8_words[l_base + w]) * c_scale);
            }
            let r_base = tok * rope_words_per_tok;
            for (var rw = tid; rw < rope_words_per_tok; rw = rw + WORKGROUP_SIZE) {
                let packed_r = k_rope_bf16_words[r_base + rw];
                let r_idx = rw * 2u;
                p = p
                    + bf16_lo_to_f32(packed_r) * q_rope[r_idx]
                    + bf16_hi_to_f32(packed_r) * q_rope[r_idx + 1u];
            }
//!if SUBGROUP
            if (can_fast_sg) {
                let sg_sum = subgroupAdd(p);
                if (lane_id == 0u) {
                    sh_sg_dots[j * num_sgs + sg_id] = sg_sum;
                }
            } else {
                sh_sg_dots[j * WORKGROUP_SIZE + tid] = p;
            }
//!else
            sh_sg_dots[j * WORKGROUP_SIZE + tid] = p;
//!endif
        }
        workgroupBarrier();

//!if SUBGROUP
        if (can_fast_sg) {
            if (tid < tile_len) {
                let base = tid * num_sgs;
                var total = 0.0f;
                for (var s = 0u; s < num_sgs; s = s + 1u) {
                    total = total + sh_sg_dots[base + s];
                }
                sh_scores[tid] = total * scale_attn;
            }
            workgroupBarrier();
        } else {
            reduce_tile_dots_portable(tid, tile_len, scale_attn);
        }
//!else
        reduce_tile_dots_portable(tid, tile_len, scale_attn);
//!endif

        update_tile_softmax(tid, tile_len);
        let alpha = sh_alpha;
        for (var w = tid; w < latent_words_per_tok; w = w + WORKGROUP_SIZE) {
            let o_idx = w * 4u;
            var acc4 = vec4<f32>(
                out_latent_ctx[o_idx],
                out_latent_ctx[o_idx + 1u],
                out_latent_ctx[o_idx + 2u],
                out_latent_ctx[o_idx + 3u],
            ) * alpha;
            for (var j = 0u; j < tile_len; j = j + 1u) {
                let tok = t0 + j;
                let weighted_scale = sh_scores[j] * c_kv_scales[tok];
                let packed = c_kv_fp8_words[tok * latent_words_per_tok + w];
                acc4 = acc4 + decode_fp8_e4m3_v4(packed) * weighted_scale;
            }
            out_latent_ctx[o_idx] = acc4.x;
            out_latent_ctx[o_idx + 1u] = acc4.y;
            out_latent_ctx[o_idx + 2u] = acc4.z;
            out_latent_ctx[o_idx + 3u] = acc4.w;
        }
        workgroupBarrier();
    }

    let inv_denom = 1.0 / max(sh_denom, SOFTMAX_EPSILON);
    for (var d = tid; d < latent_dim; d = d + WORKGROUP_SIZE) {
        out_latent_ctx[d] = out_latent_ctx[d] * inv_denom;
    }
}
