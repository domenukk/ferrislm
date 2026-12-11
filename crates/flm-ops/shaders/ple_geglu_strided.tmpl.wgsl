/*! ---
name: ple_geglu_strided
description: "Per-Layer Embedding (PLE) strided GeGLU gating for Gemma-4 / Gemma-3n decoder layers."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
--- */

struct PleGegluStridedParams {
    num_tokens: u32,
    ple_dim: u32,
    num_layers: u32,
    layer_idx: u32,
}

var<push_constant> params: PleGegluStridedParams;

@group(0) @binding(0) var<storage, read_write> gate_inout: array<Scalar>;
@group(0) @binding(1) var<storage, read> ple_proj: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn ple_geglu_strided_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.num_tokens * params.ple_dim;
    let idx = gid.x;
    if (idx >= total || params.ple_dim == 0u) {
        return;
    }
    let tok = idx / params.ple_dim;
    let col = idx - tok * params.ple_dim;
    let ple_idx = (tok * params.num_layers + params.layer_idx) * params.ple_dim + col;
    let g = f32(gate_inout[idx]);
    let inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
    let cx = clamp(inner, -10.0, 10.0);
    let exp2x = exp(2.0 * cx);
    let gelu_g = 0.5 * g * (1.0 + (exp2x - 1.0) / (exp2x + 1.0));
    gate_inout[idx] = Scalar(gelu_g * f32(ple_proj[ple_idx]));
}
