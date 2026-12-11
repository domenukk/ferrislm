/*! ---
name: test_l184c_lora_a
description: "First-stage LoRA down-projection test kernel for MoltenVK storage-buffer aliasing parity."
--- */

struct Params {
    in_features: u32,
    rank: u32,
}

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> lora_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> lora_scratch: array<f32>;
var<push_constant> params: Params;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.rank) {
        return;
    }
    var acc: f32 = 0.0;
    let row_base = r * params.in_features;
    for (var k: u32 = 0u; k < params.in_features; k = k + 1u) {
        acc = acc + in_x[k] * lora_a[row_base + k];
    }
    lora_scratch[r] = acc;
}
