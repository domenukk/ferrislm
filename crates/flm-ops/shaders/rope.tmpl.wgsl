/*! ---
name: rope
description: "Partial rotary position embeddings (interleaved and NeoX layouts) rotary_dim = ROTARY_DIM, θ = ROPE_THETA"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - ROPE_THETA = f32
  - ROTARY_DIM = u32
  - CUSTOM_FREQS = bool
  - ROPE_MODE = u32
  - INDIRECT_POS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 64, CUSTOM_FREQS: false, ROPE_MODE: 0 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 64, CUSTOM_FREQS: false, ROPE_MODE: 0, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 128, CUSTOM_FREQS: false, ROPE_MODE: 1 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 64, CUSTOM_FREQS: true, ROPE_MODE: 1 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 64, CUSTOM_FREQS: true, ROPE_MODE: 0 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROPE_THETA: 6000000.0, ROTARY_DIM: 64, CUSTOM_FREQS: true, ROPE_MODE: 0, INDIRECT_POS: true }
--- */

//!include "./include/rope_core.tmpl.wgsl" with Scalar = Scalar

struct RopeParams {
    total_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    theta: f32,
    mrope_section_0: u32,
    mrope_section_1: u32,
    mrope_section_2: u32,
    mrope_section_3: u32,
    is_imrope: u32,
    freq_scale: f32,
    attn_factor: f32,
    ext_factor: f32,
    corr_dim_0: f32,
    corr_dim_1: f32,
    pos_stride: u32,
}

var<push_constant> params: RopeParams;

@group(0) @binding(0) var<storage, read_write> in_out: array<Scalar>;
//!if CUSTOM_FREQS
@group(0) @binding(1) var<storage, read> inv_freq: array<f32>;
//!if ROPE_MODE == 1
@group(0) @binding(2) var<storage, read> mrope_positions: array<u32>;
//!else
//!if INDIRECT_POS
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif
//!endif
//!else
//!if ROPE_MODE == 1
@group(0) @binding(1) var<storage, read> mrope_positions: array<u32>;
//!else
//!if INDIRECT_POS
@group(0) @binding(1) var<storage, read> step_words: array<u32>;
//!endif
//!endif
//!endif

fn rope_yarn_ramp(low: f32, high: f32, pair_idx: u32) -> f32 {
    let y = (f32(pair_idx) - low) / max(0.001, high - low);
    return 1.0 - min(1.0, max(0.0, y));
}

//!if ROPE_MODE == 1
fn select_mrope_pos(pair_idx: u32, token_idx: u32) -> f32 {
    let stride = select(3u, params.pos_stride, params.pos_stride >= 3u);
    let base_pos_idx = token_idx * stride;
    let pos_t = f32(mrope_positions[base_pos_idx + 0u]);
    let pos_h = f32(mrope_positions[base_pos_idx + 1u]);
    let pos_w = f32(mrope_positions[base_pos_idx + 2u]);
    var pos_e: f32 = 0.0;
    if (stride >= 4u) {
        pos_e = f32(mrope_positions[base_pos_idx + 3u]);
    }

    var s0 = params.mrope_section_0;
    var s1 = params.mrope_section_1;
    var s2 = params.mrope_section_2;
    let s3 = params.mrope_section_3;
    if (s0 == 0u && s1 == 0u && s2 == 0u && s3 == 0u) {
        s0 = 16u;
        s1 = 24u;
        s2 = 24u;
    }

    if (params.is_imrope != 0u) {
        let rem = pair_idx % 3u;
        if (rem == 1u && pair_idx < 3u * s1) {
            return pos_h;
        }
        if (rem == 2u && pair_idx < 3u * s2) {
            return pos_w;
        }
        if (rem == 0u && pair_idx < 3u * s0) {
            return pos_t;
        }
        if (s3 > 0u && pair_idx >= s0 + s1 + s2) {
            return pos_e;
        }
        return pos_t;
    }

    if (s3 > 0u && pair_idx >= s0 + s1 + s2) {
        return pos_e;
    }
    if (pair_idx >= s0 + s1) {
        return pos_w;
    }
    if (pair_idx >= s0) {
        return pos_h;
    }
    return pos_t;
}
//!endif

fn compute_yarn_freq_and_mscale(base_freq: f32, pair_idx: u32) -> vec2<f32> {
    let f_scale = select(1.0, params.freq_scale, params.freq_scale > 0.0);
    var eff_freq = base_freq * f_scale;
    if (params.ext_factor > 0.0) {
        let ramp_mix = rope_yarn_ramp(params.corr_dim_0, params.corr_dim_1, pair_idx) * params.ext_factor;
        eff_freq = (base_freq * f_scale) * (1.0 - ramp_mix) + base_freq * ramp_mix;
    }
    let a_factor = select(1.0, params.attn_factor, params.attn_factor > 0.0);
    var mscale = a_factor;
    if (params.freq_scale > 0.0 && params.freq_scale != 1.0) {
        mscale = a_factor * (1.0 + 0.1 * log(1.0 / params.freq_scale));
    }
    return vec2<f32>(eff_freq, mscale);
}

fn apply_rope_head(token_idx: u32, head_idx: u32, lane_id: u32, is_neox: bool) {
    if (token_idx >= params.total_tokens || head_idx >= params.num_heads) {
        return;
    }
//!if ROPE_MODE == 1
    let active_rotary_dim = ROTARY_DIM;
//!else
    let active_rotary_dim = select(ROTARY_DIM, params.mrope_section_0, params.mrope_section_0 > 0u);
//!endif
    let half_rotary = active_rotary_dim / 2u;
    let theta_val = select(f32(ROPE_THETA), params.theta, params.theta > 0.0f);
    let head_base_idx = (token_idx * params.num_heads + head_idx) * params.head_dim;
    let safe_rope_offset = params.head_dim - min(params.head_dim, active_rotary_dim);
    let rope_start = select(safe_rope_offset, 0u, is_neox);
    let base_idx = head_base_idx + rope_start;

    for (var pair_idx = lane_id; pair_idx < half_rotary; pair_idx += WORKGROUP_SIZE) {
//!if ROPE_MODE == 1
        let pos = select_mrope_pos(pair_idx, token_idx);
//!else
//!if INDIRECT_POS
        let pos = f32(step_words[0u] + token_idx);
//!else
        let pos = f32(params.pos_offset + token_idx);
//!endif
//!endif

//!if CUSTOM_FREQS
        let base_freq = inv_freq[pair_idx];
//!else
        let base_freq = eval_rope_inv_freq(theta_val, pair_idx, active_rotary_dim);
//!endif
        let yarn = compute_yarn_freq_and_mscale(base_freq, pair_idx);
        let sc = rope_sin_cos(yarn.x, pos);
        let cos_val = Scalar(sc.y * yarn.y);
        let sin_val = Scalar(sc.x * yarn.y);

        let idx0 = select(base_idx + 2u * pair_idx, base_idx + pair_idx, is_neox);
        let idx1 = select(idx0 + 1u, base_idx + half_rotary + pair_idx, is_neox);

        let rotated = apply_rotary_pair_scalar(in_out[idx0], in_out[idx1], cos_val, sin_val);
        in_out[idx0] = rotated.x;
        in_out[idx1] = rotated.y;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn rope_interleaved_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    apply_rope_head(wid.x, wid.y, lid.x, false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn rope_neox_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    apply_rope_head(wid.x, wid.y, lid.x, true);
}
