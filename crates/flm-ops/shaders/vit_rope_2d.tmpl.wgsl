/*! ---
name: vit_rope_2d
description: "2D spatial rotary position embedding (Interleaved and NeoX layouts) for Vision Transformer blocks."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
--- */

//!include "./include/rope_core.tmpl.wgsl" with Scalar = Scalar

struct VitRope2dParams {
    num_tokens: u32,
    head_dim: u32,
    half_dim: u32,
    pair_count: u32,
    layout_mode: u32,
    theta: f32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: VitRope2dParams;

@group(0) @binding(0) var<storage, read_write> q_or_k: array<Scalar>;
@group(0) @binding(1) var<storage, read> coords: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn vit_rope_2d_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_items = params.num_tokens * params.pair_count;
    if (gid.x >= total_items || params.pair_count == 0u || params.half_dim == 0u) {
        return;
    }
    let token_idx = gid.x / params.pair_count;
    let pair_idx = gid.x % params.pair_count;
    let row_base = token_idx * params.head_dim;

    let freq = eval_rope_inv_freq(params.theta, pair_idx, params.half_dim);
    let pos_y = f32(coords[2u * token_idx]);
    let pos_x = f32(coords[2u * token_idx + 1u]);

    let sc_y = rope_sin_cos(freq, pos_y);
    let sin_y = sc_y.x;
    let cos_y = sc_y.y;

    let sc_x = rope_sin_cos(freq, pos_x);
    let sin_x = sc_x.x;
    let cos_x = sc_x.y;

    var y_i0 = row_base + 2u * pair_idx;
    var y_i1 = y_i0 + 1u;
    var x_i0 = row_base + params.half_dim + 2u * pair_idx;
    var x_i1 = x_i0 + 1u;
    if (params.layout_mode == 1u) {
        y_i0 = row_base + pair_idx;
        y_i1 = row_base + pair_idx + params.pair_count;
        x_i0 = row_base + params.half_dim + pair_idx;
        x_i1 = row_base + params.half_dim + pair_idx + params.pair_count;
    }

    let vy0 = f32(q_or_k[y_i0]);
    let vy1 = f32(q_or_k[y_i1]);
    q_or_k[y_i0] = Scalar(vy0 * cos_y - vy1 * sin_y);
    q_or_k[y_i1] = Scalar(vy0 * sin_y + vy1 * cos_y);

    let vx0 = f32(q_or_k[x_i0]);
    let vx1 = f32(q_or_k[x_i1]);
    q_or_k[x_i0] = Scalar(vx0 * cos_x - vx1 * sin_x);
    q_or_k[x_i1] = Scalar(vx0 * sin_x + vx1 * cos_x);
}
