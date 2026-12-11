/*! ---
name: pixel_unshuffle
description: "Pixel unshuffle / spatial merger for multimodal vision tokens"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - MERGE = u32
  - REDUCE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, MERGE: 2, REDUCE: 0 }
  - { Scalar: f32, WORKGROUP_SIZE: 256, MERGE: 2, REDUCE: 1 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, MERGE: 2, REDUCE: 1 }
--- */

struct PixelUnshuffleParams {
    num_output_rows: u32,
    in_dim: u32,
    out_dim: u32,
    merge: u32,
}

var<push_constant> params: PixelUnshuffleParams;

@group(0) @binding(0) var<storage, read> in_tokens: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> out_tokens: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn pixel_unshuffle_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let out_row = wid.y;
    let col = wid.x * WORKGROUP_SIZE + lid.x;

    if (out_row >= params.num_output_rows || col >= params.out_dim) {
        return;
    }

//!if REDUCE == 1
    let merge_sq = MERGE * MERGE;
    let in_base_row = out_row * merge_sq;
    var acc: f32 = 0.0;
    for (var m: u32 = 0u; m < merge_sq; m = m + 1u) {
        acc = acc + f32(in_tokens[(in_base_row + m) * params.in_dim + col]);
    }
    out_tokens[out_row * params.out_dim + col] = Scalar(acc / f32(merge_sq));
//!else
    let merge_sq = MERGE * MERGE;
    let m_idx = col / params.in_dim;
    let in_c = col % params.in_dim;
    let in_row = out_row * merge_sq + m_idx;
    out_tokens[out_row * params.out_dim + col] = in_tokens[in_row * params.in_dim + in_c];
//!endif
}
