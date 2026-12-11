/*! ---
name: causal_conv1d
description: "Fused ELU + causal 1D convolution + bias + optional residual add + clamp for flm-audio SEANet"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 256 }
--- */

// Strictly 32-byte (2 x 16B) uniform block for W3C WebGPU & Vulkan parity.
struct CausalConv1dParams {
    t_len: u32,
    in_ch: u32,
    out_ch: u32,
    k_size: u32,
    // Bit 0: apply ELU to input; Bit 1: add `residual[idx]`; Bit 2: clamp output to [-1.0, 1.0].
    flags: u32,
    grid_stride: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: CausalConv1dParams;
@group(0) @binding(1) var<storage, read> in_x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.grid_stride + gid.x;
    let total = params.t_len * params.out_ch;
    if (idx >= total || params.out_ch == 0u) {
        return;
    }

    let t = idx / params.out_ch;
    let oc = idx - t * params.out_ch;
    let apply_elu = (params.flags & 1u) != 0u;
    let add_res = (params.flags & 2u) != 0u;
    let clamp_out = (params.flags & 4u) != 0u;
    let pad_left = params.k_size - 1u;
    let w_oc_base = oc * params.k_size * params.in_ch;

    var acc: f32 = bias[oc];
    for (var k: u32 = 0u; k < params.k_size; k = k + 1u) {
        if (t + k >= pad_left) {
            let t_in = t + k - pad_left;
            let x_base = t_in * params.in_ch;
            let w_base = w_oc_base + k * params.in_ch;
            for (var ic: u32 = 0u; ic < params.in_ch; ic = ic + 1u) {
                var xv: f32 = in_x[x_base + ic];
                if (apply_elu && xv < 0.0) {
                    xv = exp(xv) - 1.0;
                }
                acc = fma(xv, weight[w_base + ic], acc);
            }
        }
    }

    if (add_res) {
        acc = acc + residual[idx];
    }
    if (clamp_out) {
        acc = clamp(acc, -1.0, 1.0);
    }
    out_y[idx] = acc;
}
