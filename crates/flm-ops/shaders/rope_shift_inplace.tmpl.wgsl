/*! ---
name: rope_shift_inplace
description: "In-place GPU RoPE delta rotation for KV cache context shifting (GQA k and MLA k_pe) with caller-supplied inverse frequencies and pairing layout"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 64 }
--- */

//!include "./include/rope_core.tmpl.wgsl" with Scalar = Scalar

struct RopeShiftInplaceParams {
    start_token: u32,
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rope_offset: u32,
    rotary_dim: u32,
    shift_delta: i32,
    rope_layout: u32,
}

const LAYOUT_NEOX: u32 = 1u;

var<push_constant> params: RopeShiftInplaceParams;

@group(0) @binding(0) var<storage, read_write> in_out: array<Scalar>;
@group(0) @binding(1) var<storage, read> inv_freq: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn rope_shift_inplace_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    if (wid.x >= params.num_tokens || wid.y >= params.num_heads) {
        return;
    }
    let half_rotary = params.rotary_dim >> 1u;
    let delta_f32 = f32(params.shift_delta);
    let actual_token = params.start_token + wid.x;
    let base_idx = (actual_token * params.num_heads + wid.y) * params.head_dim + params.rope_offset;

    for (var pair_idx = lid.x; pair_idx < half_rotary; pair_idx = pair_idx + WORKGROUP_SIZE) {
        let sc = rope_sin_cos(inv_freq[pair_idx], delta_f32);
        var idx0 = base_idx + 2u * pair_idx;
        var idx1 = idx0 + 1u;
        if (params.rope_layout == LAYOUT_NEOX) {
            idx0 = base_idx + pair_idx;
            idx1 = base_idx + half_rotary + pair_idx;
        }
        let rot = apply_rotary_pair_scalar(in_out[idx0], in_out[idx1], Scalar(sc.y), Scalar(sc.x));
        in_out[idx0] = rot.x;
        in_out[idx1] = rot.y;
    }
}
