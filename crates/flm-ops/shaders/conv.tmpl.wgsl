/*! ---
name: conv
description: "Causal depthwise short 1D convolution with SiLU for ferrisLM Kernel size = 4, rolling cache state = 3 frames"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KERNEL_SIZE = u32
  - STATE_LEN = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, KERNEL_SIZE: 4, STATE_LEN: 3 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, KERNEL_SIZE: 4, STATE_LEN: 3 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar

struct ConvParams {
    channels: u32,
    seq_len: u32,
}

var<push_constant> params: ConvParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> weight: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> conv_state: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn short_conv1d_decode_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) {
        return;
    }

    let s_base = c * STATE_LEN;
    let w_base = c * KERNEL_SIZE;

    let step = eval_short_conv1d_step(
        conv_state[s_base + 0u],
        conv_state[s_base + 1u],
        conv_state[s_base + 2u],
        in_x[c],
        weight[w_base + 0u],
        weight[w_base + 1u],
        weight[w_base + 2u],
        weight[w_base + 3u],
    );
    out_y[c] = step.out_val;
    conv_state[s_base + 0u] = step.next_s0;
    conv_state[s_base + 1u] = step.next_s1;
    conv_state[s_base + 2u] = step.next_s2;
}

// short_conv1d_prefill_kernel:
// Processes T = params.seq_len tokens for `channels` channels.
// in_x: [seq_len, channels]
// weight: [channels, KERNEL_SIZE]
// conv_state: [channels, STATE_LEN] (initial state on entry, updated to final state on exit)
// out_y: [seq_len, channels]
@compute @workgroup_size(WORKGROUP_SIZE)
fn short_conv1d_prefill_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) {
        return;
    }

    let s_base = c * STATE_LEN;
    let w_base = c * KERNEL_SIZE;

    let w0 = weight[w_base + 0u];
    let w1 = weight[w_base + 1u];
    let w2 = weight[w_base + 2u];
    let w3 = weight[w_base + 3u];

    var s0 = conv_state[s_base + 0u];
    var s1 = conv_state[s_base + 1u];
    var s2 = conv_state[s_base + 2u];

    let channels = params.channels;
    let seq_len = params.seq_len;

    for (var t = 0u; t < seq_len; t = t + 1u) {
        let cur = in_x[t * channels + c];
        let dot = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        out_y[t * channels + c] = silu(dot);

        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    conv_state[s_base + 0u] = s0;
    conv_state[s_base + 1u] = s1;
    conv_state[s_base + 2u] = s2;
}
