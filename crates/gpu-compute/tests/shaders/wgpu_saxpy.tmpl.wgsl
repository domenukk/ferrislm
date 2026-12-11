/*! ---
name: wgpu_saxpy
description: "out = alpha * x + beta, parameterized by a push constant / uniform block."
--- */

struct SaxpyParams {
    alpha: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}
var<push_constant> params: SaxpyParams;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&x)) {
        return;
    }
    out_y[id.x] = params.alpha * x[id.x] + params.beta;
}
