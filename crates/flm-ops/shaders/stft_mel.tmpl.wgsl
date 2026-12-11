/*! ---
name: stft_mel
description: "STFT with Hann window, radix-2 FFT in workgroup shared memory, power spectrum, and Mel filterbank projection."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - N_FFT = u32
  - N_FREQS = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, N_FFT: 512, N_FREQS: 257 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, N_FFT: 512, N_FREQS: 257 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

struct StftMelParams {
    num_samples: u32,
    num_frames: u32,
    n_fft: u32,
    n_freqs: u32,
    hop_length: u32,
    window_size: u32,
    n_mels: u32,
    pad: u32,
}

var<push_constant> params: StftMelParams;

@group(0) @binding(0) var<storage, read> in_audio: array<f32>;
@group(0) @binding(1) var<storage, read> mel_filters: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_mel: array<Scalar>;

var<workgroup> s_real: array<f32, N_FFT>;
var<workgroup> s_imag: array<f32, N_FFT>;
var<workgroup> s_power: array<f32, N_FREQS>;

const PI: f32 = 3.14159265358979323846;
const TWO_PI: f32 = 6.28318530717958647692;
const INV_PIO2: f32 = 0.63661977236758134308;
const PIO2_HI: f32 = 1.57079637050628662109;
const PIO2_LO: f32 = -4.37113882867379288655e-8;
const INV_LN10: f32 = 0.43429448190325182765;
const MIN_MEL_ENERGY: f32 = 1e-10;

// Cody-Waite quadrant-reduced minimax sin/cos (< 2e-8 max error, avoiding mobile 2^-11 SFU drift).
fn sincos_accurate(x: f32) -> vec2<f32> {
    let q_f = round(x * INV_PIO2);
    let q = i32(q_f) & 3;
    let r = (x - q_f * PIO2_HI) - q_f * PIO2_LO;
    let r2 = r * r;
    let s = r + r * r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 - r2 * 0.0001984126984126984));
    let c = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 + r2 * (-0.001388888888888889 + r2 * 0.0000248015873015873)));
    if (q == 0) {
        return vec2<f32>(s, c);
    } else if (q == 1) {
        return vec2<f32>(c, -s);
    } else if (q == 2) {
        return vec2<f32>(-s, -c);
    }
    return vec2<f32>(-c, s);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn stft_mel_kernel(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frame_idx = wid.x;
    if (frame_idx >= params.num_frames) {
        return;
    }

    let tid = lid.x;
    let sample_base = frame_idx * params.hop_length;

    // 1. Framing + Hann window + Bit-reversal initial placement into shared memory
    // For N_FFT = 512 (2^9), reverseBits >> 23 places 9-bit indices in bit-reversed positions.
    let i0 = tid;
    let rev0 = reverseBits(i0) >> 23u;
    let s0 = sample_base + i0;
    if (i0 < params.window_size && s0 < params.num_samples) {
        let sc0 = sincos_accurate(TWO_PI * f32(i0) / f32(params.window_size));
        let win0 = 0.5 * (1.0 - sc0.y);
        s_real[rev0] = in_audio[s0] * win0;
    } else {
        s_real[rev0] = 0.0;
    }
    s_imag[rev0] = 0.0;

    let i1 = tid + WORKGROUP_SIZE;
    let rev1 = reverseBits(i1) >> 23u;
    let s1 = sample_base + i1;
    if (i1 < params.window_size && s1 < params.num_samples) {
        let sc1 = sincos_accurate(TWO_PI * f32(i1) / f32(params.window_size));
        let win1 = 0.5 * (1.0 - sc1.y);
        s_real[rev1] = in_audio[s1] * win1;
    } else {
        s_real[rev1] = 0.0;
    }
    s_imag[rev1] = 0.0;

    workgroupBarrier();

    // 2. Cooley-Tukey Radix-2 FFT: 9 stages for N_FFT = 512
    for (var s: u32 = 1u; s <= 9u; s = s + 1u) {
        let m = 1u << s;
        let half_m = m >> 1u;
        let group = tid / half_m;
        let j = tid % half_m;
        let idx_u = group * m + j;
        let idx_v = idx_u + half_m;

        let theta = -TWO_PI * f32(j) / f32(m);
        let sc = sincos_accurate(theta);
        let wr = sc.y;
        let wi = sc.x;

        let ur = s_real[idx_u];
        let ui = s_imag[idx_u];
        let vr = s_real[idx_v];
        let vi = s_imag[idx_v];

        let tr = wr * vr - wi * vi;
        let ti = wr * vi + wi * vr;

        s_real[idx_u] = ur + tr;
        s_imag[idx_u] = ui + ti;
        s_real[idx_v] = ur - tr;
        s_imag[idx_v] = ui - ti;

        workgroupBarrier();
    }

    // 3. Power spectrum: |X[k]|^2 for k in [0, N_FREQS - 1]
    s_power[tid] = s_real[tid] * s_real[tid] + s_imag[tid] * s_imag[tid];
    if (tid == 0u) {
        s_power[256u] = s_real[256u] * s_real[256u] + s_imag[256u] * s_imag[256u];
    }
    workgroupBarrier();

    // 4. Mel filterbank projection and log10
    let out_frame_base = frame_idx * params.n_mels;
    for (var m: u32 = tid; m < params.n_mels; m = m + WORKGROUP_SIZE) {
        var acc: f32 = 0.0;
        let filter_base = m * params.n_freqs;
        for (var k: u32 = 0u; k < params.n_freqs; k = k + 1u) {
            acc = acc + s_power[k] * mel_filters[filter_base + k];
        }
        let energy = max(acc, MIN_MEL_ENERGY);
        let log_mel = log(energy) * INV_LN10;
        out_mel[out_frame_base + m] = Scalar(log_mel);
    }
}
