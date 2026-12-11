/*! ---
name: test_l184c_lora_b_add
description: "Second-stage LoRA up-projection and residual add test kernel for MoltenVK storage-buffer aliasing parity."
--- */

struct Params {
    out_features: u32,
    rank: u32,
    scale: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> lora_scratch: array<f32>;
@group(0) @binding(1) var<storage, read> lora_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_logits: array<f32>;
var<push_constant> params: Params;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= params.out_features) {
        return;
    }
    var acc: f32 = 0.0;
    let row_base = v * params.rank;
    for (var r: u32 = 0u; r < params.rank; r = r + 1u) {
        acc = acc + lora_scratch[r] * lora_b[row_base + r];
    }
    out_logits[v] = out_logits[v] + acc * params.scale;
}
