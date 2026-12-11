/*! ---
name: multimodal_bridges
description: "GPU execution bridges for GenericVisionTower (LayerNorm, activations, spatial unshuffle, average pooling, cross-attention resampler) and Mel-frame normalization."
params:
  - WORKGROUP_SIZE = u32
  - MODE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, MODE: 0 }
  - { WORKGROUP_SIZE: 64, MODE: 1 }
  - { WORKGROUP_SIZE: 64, MODE: 2 }
  - { WORKGROUP_SIZE: 64, MODE: 3 }
  - { WORKGROUP_SIZE: 64, MODE: 4 }
  - { WORKGROUP_SIZE: 64, MODE: 5 }
--- */

//!if MODE == 0
struct MelNormParams {
    num_frames: u32,
    n_mels: u32,
    eps: f32,
    pad0: u32,
}

var<push_constant> params: MelNormParams;

@group(0) @binding(0) var<storage, read> in_mel: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_mel: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mel_frame_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    let bins = params.n_mels;
    if (f >= params.num_frames || bins == 0u) {
        return;
    }
    let base = f * bins;
    let inv_bins = 1.0 / f32(bins);
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < bins; i = i + 1u) {
        sum = sum + in_mel[base + i];
    }
    let mean = sum * inv_bins;
    var var_acc: f32 = 0.0;
    for (var i: u32 = 0u; i < bins; i = i + 1u) {
        let d = in_mel[base + i] - mean;
        var_acc = var_acc + d * d;
    }
    let inv_std = 1.0 / sqrt(var_acc * inv_bins + params.eps);
    for (var i: u32 = 0u; i < bins; i = i + 1u) {
        out_mel[base + i] = (in_mel[base + i] - mean) * inv_std;
    }
}
//!endif

//!if MODE == 1
struct VisionLnParams {
    rows: u32,
    dim: u32,
    has_bias: u32,
    eps: f32,
}

var<push_constant> params: VisionLnParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn generic_vision_ln_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let d = params.dim;
    if (r >= params.rows || d == 0u) {
        return;
    }
    let base = r * d;
    let inv_d = 1.0 / f32(d);
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        sum = sum + in_x[base + i];
    }
    let mean = sum * inv_d;
    var var_acc: f32 = 0.0;
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        let diff = in_x[base + i] - mean;
        var_acc = var_acc + diff * diff;
    }
    let inv_std = 1.0 / sqrt(var_acc * inv_d + params.eps);
    for (var i: u32 = 0u; i < d; i = i + 1u) {
        var v = (in_x[base + i] - mean) * inv_std * weight[i];
        if (params.has_bias != 0u) {
            v = v + bias[i];
        }
        out_y[base + i] = v;
    }
}
//!endif

//!if MODE == 2
struct VisionActParams {
    len: u32,
    mode: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: VisionActParams;

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn generic_vision_act_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    let v = data[idx];
    if (params.mode == 0u) {
        let inner = 0.7978846 * (v + 0.044715 * v * v * v);
        data[idx] = 0.5 * v * (1.0 + tanh(inner));
    } else {
        data[idx] = v / (1.0 + exp(-v));
    }
}
//!endif

//!if MODE == 3
struct SpatialGridParams {
    grid_h: u32,
    grid_w: u32,
    hidden_size: u32,
    scale: u32,
}

var<push_constant> params: SpatialGridParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn generic_unshuffle_2d_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = params.scale;
    if (s == 0u || params.hidden_size == 0u) {
        return;
    }
    let merged_h = params.grid_h / s;
    let merged_w = params.grid_w / s;
    let total_patches = merged_h * merged_w * s * s;
    let dst_patch = gid.x;
    if (dst_patch >= total_patches) {
        return;
    }
    let sub_area = s * s;
    let block_idx = dst_patch / sub_area;
    let sub_idx = dst_patch % sub_area;
    let bh = block_idx / merged_w;
    let bw = block_idx % merged_w;
    let sh = sub_idx / s;
    let sw = sub_idx % s;
    let src_patch = (bh * s + sh) * params.grid_w + (bw * s + sw);
    let d = params.hidden_size;
    for (var c: u32 = 0u; c < d; c = c + 1u) {
        out_y[dst_patch * d + c] = in_x[src_patch * d + c];
    }
}
//!endif

//!if MODE == 4
struct SpatialGridParams {
    grid_h: u32,
    grid_w: u32,
    hidden_size: u32,
    scale: u32,
}

var<push_constant> params: SpatialGridParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn generic_avg_pool_2d_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = params.scale;
    let d = params.hidden_size;
    if (k == 0u || d == 0u) {
        return;
    }
    let out_h = params.grid_h / k;
    let out_w = params.grid_w / k;
    let num_pooled = out_h * out_w;
    let idx = gid.x;
    if (idx >= num_pooled * d) {
        return;
    }
    let cell = idx / d;
    let c = idx % d;
    let oh = cell / out_w;
    let ow = cell % out_w;
    let inv_area = 1.0 / f32(k * k);
    var acc: f32 = 0.0;
    for (var kh: u32 = 0u; kh < k; kh = kh + 1u) {
        for (var kw: u32 = 0u; kw < k; kw = kw + 1u) {
            let src_patch = (oh * k + kh) * params.grid_w + (ow * k + kw);
            acc = acc + in_x[src_patch * d + c] * inv_area;
        }
    }
    out_y[idx] = acc;
}
//!endif

//!if MODE == 5
struct ResamplerParams {
    num_queries: u32,
    num_patches: u32,
    hidden_size: u32,
    scale: f32,
}

var<push_constant> params: ResamplerParams;

@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> kv: array<f32>;
@group(0) @binding(2) var<storage, read_write> attended: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn generic_resampler_attn_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    let d = params.hidden_size;
    let np = params.num_patches;
    if (q_idx >= params.num_queries || d == 0u || np == 0u) {
        return;
    }
    let q_base = q_idx * d;
    var max_s: f32 = -3.402823e38;
    for (var p: u32 = 0u; p < np; p = p + 1u) {
        let k_base = p * d;
        var dot_v: f32 = 0.0;
        for (var c: u32 = 0u; c < d; c = c + 1u) {
            dot_v = dot_v + queries[q_base + c] * kv[k_base + c];
        }
        let s = dot_v * params.scale;
        if (s > max_s) {
            max_s = s;
        }
    }
    var sum_exp: f32 = 0.0;
    for (var p: u32 = 0u; p < np; p = p + 1u) {
        let k_base = p * d;
        var dot_v: f32 = 0.0;
        for (var c: u32 = 0u; c < d; c = c + 1u) {
            dot_v = dot_v + queries[q_base + c] * kv[k_base + c];
        }
        sum_exp = sum_exp + exp(dot_v * params.scale - max_s);
    }
    let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
    for (var c: u32 = 0u; c < d; c = c + 1u) {
        attended[q_base + c] = 0.0;
    }
    for (var p: u32 = 0u; p < np; p = p + 1u) {
        let k_base = p * d;
        var dot_v: f32 = 0.0;
        for (var c: u32 = 0u; c < d; c = c + 1u) {
            dot_v = dot_v + queries[q_base + c] * kv[k_base + c];
        }
        let w = exp(dot_v * params.scale - max_s) * inv_sum;
        for (var c: u32 = 0u; c < d; c = c + 1u) {
            attended[q_base + c] = attended[q_base + c] + w * kv[k_base + c];
        }
    }
}
//!endif
