/*! ---
name: causal_conv_transpose1d
description: "Gather-based race-free ELU + causal 1D transposed convolution + bias for flm-audio SEANet"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 256 }
--- */

struct ConvTranspose1dParams {
    t_in_len: u32,
    in_ch: u32,
    out_ch: u32,
    k_size: u32,
    stride: u32,
    // Bit 0: apply ELU to input.
    flags: u32,
    grid_stride: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: ConvTranspose1dParams;
@group(0) @binding(1) var<storage, read> in_x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.grid_stride + gid.x;
    let out_len = params.t_in_len * params.stride;
    let total = out_len * params.out_ch;
    if (idx >= total || params.out_ch == 0u || params.stride == 0u) {
        return;
    }

    let out_t = idx / params.out_ch;
    let oc = idx - out_t * params.out_ch;
    let apply_elu = (params.flags & 1u) != 0u;
    let w_ic_stride = params.k_size * params.out_ch;

    var acc: f32 = bias[oc];
    for (var k: u32 = 0u; k < params.k_size; k = k + 1u) {
        if (out_t >= k) {
            let diff = out_t - k;
            let t_in = diff / params.stride;
            if (t_in * params.stride == diff && t_in < params.t_in_len) {
                let x_base = t_in * params.in_ch;
                let w_k_off = k * params.out_ch + oc;
                for (var ic: u32 = 0u; ic < params.in_ch; ic = ic + 1u) {
                    var xv: f32 = in_x[x_base + ic];
                    if (apply_elu && xv < 0.0) {
                        xv = exp(xv) - 1.0;
                    }
                    acc = fma(xv, weight[ic * w_ic_stride + w_k_off], acc);
                }
            }
        }
    }
    out_y[idx] = acc;
}
