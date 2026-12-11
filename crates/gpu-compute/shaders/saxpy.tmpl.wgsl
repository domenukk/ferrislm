/*! ---
name: saxpy
description: "out = alpha * x + y, the 'hello world' of GPU compute. Written with the Vulkan spelling `push_constant`, which `Template` normalises."
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

struct Params {
    alpha: f32,
}
var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read>       x:   array<f32>;
@group(0) @binding(1) var<storage, read>       y:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // `linear` rounds up to whole workgroups, so the tail must be discarded.
    if (id.x >= arrayLength(&out)) { return; }
    out[id.x] = params.alpha * x[id.x] + y[id.x];
}
