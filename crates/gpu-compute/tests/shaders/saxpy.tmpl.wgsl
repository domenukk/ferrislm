/*! ---
name: saxpy
description: "out = alpha * x + beta, parameterised by a push constant block. Written with the Vulkan spelling `push_constant`, which `Template` normalises."
--- */

struct Params {
    alpha: f32,
    beta: f32,
}
var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read>       x:   array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&x)) { return; }
    out[id.x] = params.alpha * x[id.x] + params.beta;
}
