/*! ---
name: rvq_project
description: "Batched multi-codebook RVQ lookup and transposed-convolution waveform synthesis for flm-audio"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 256 }
--- */

struct RvqProjectParams {
    num_frames: u32,
    num_quantizers: u32,
    vocab_size: u32,
    latent_dim: u32,
    upsample_stride: u32,
    grid_stride: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: RvqProjectParams;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> codebooks: array<f32>;
@group(0) @binding(3) var<storage, read> conv_weight: array<f32>;
@group(0) @binding(4) var<storage, read> conv_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_pcm: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sample_idx = gid.y * params.grid_stride + gid.x;
    let total = params.num_frames * params.upsample_stride;
    if (sample_idx >= total || params.upsample_stride == 0u || params.vocab_size == 0u) {
        return;
    }

    let frame = sample_idx / params.upsample_stride;
    let s = sample_idx - frame * params.upsample_stride;
    let tok_base = frame * params.num_quantizers;
    let cb_stride = params.vocab_size * params.latent_dim;
    let w_row_base = s * params.latent_dim;

    var acc: f32 = conv_bias[s];
    for (var d: u32 = 0u; d < params.latent_dim; d = d + 1u) {
        var latent_d: f32 = 0.0;
        for (var q: u32 = 0u; q < params.num_quantizers; q = q + 1u) {
            let raw_tok = tokens[tok_base + q];
            if (raw_tok == 0xffffffffu) {
                continue;
            }
            let tok = raw_tok % params.vocab_size;
            latent_d = latent_d + codebooks[q * cb_stride + tok * params.latent_dim + d];
        }
        acc = fma(conv_weight[w_row_base + d], latent_d, acc);
    }
    out_pcm[sample_idx] = clamp(acc, -1.0, 1.0);
}
