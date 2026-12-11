/*! ---
name: recurrent_mamba2_kda
description: "Single-token GPU recurrent state-space kernels for Mamba2 SSD (conv1d+SiLU, dt+softplus, SSD step) and KDA trait step."
params:
  - WORKGROUP_SIZE = u32
  - MODE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, MODE: 0 }
  - { WORKGROUP_SIZE: 64, MODE: 1 }
  - { WORKGROUP_SIZE: 64, MODE: 2 }
  - { WORKGROUP_SIZE: 64, MODE: 3 }
  - { WORKGROUP_SIZE: 64, MODE: 4 }
--- */

//!if MODE == 0
struct Mamba2ConvParams {
    d_inner: u32,
    conv_kernel: u32,
    x_conv_offset: u32,
    pad0: u32,
}

var<push_constant> params: Mamba2ConvParams;

@group(0) @binding(0) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(1) var<storage, read> conv_weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_silu: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mamba2_conv_silu_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= params.d_inner || params.conv_kernel < 2u) {
        return;
    }
    let k_len = params.conv_kernel;
    let frames = k_len - 1u;
    let x_ch = proj_buf[params.x_conv_offset + ch];
    let w_base = ch * k_len;

    var sum: f32 = 0.0;
    for (var f: u32 = 0u; f < frames; f = f + 1u) {
        sum = sum + conv_state[f * params.d_inner + ch] * conv_weights[w_base + f];
    }
    sum = sum + x_ch * conv_weights[w_base + frames];

    for (var f: u32 = 0u; f + 1u < frames; f = f + 1u) {
        conv_state[f * params.d_inner + ch] = conv_state[(f + 1u) * params.d_inner + ch];
    }
    conv_state[(frames - 1u) * params.d_inner + ch] = x_ch;
    u_silu[ch] = sum / (1.0 + exp(-sum));
}
//!endif

//!if MODE == 1
struct Mamba2DtParams {
    num_heads: u32,
    head_dim: u32,
    dt_mode: u32,
    dt_in_offset: u32,
    has_dt_in: u32,
    softplus_threshold: f32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: Mamba2DtParams;

@group(0) @binding(0) var<storage, read> u_silu: array<f32>;
@group(0) @binding(1) var<storage, read> dt_proj: array<f32>;
@group(0) @binding(2) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(3) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dt_out: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mamba2_dt_softplus_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if (h >= params.num_heads || params.head_dim == 0u) {
        return;
    }
    let p_dim = params.head_dim;
    let d_inner = params.num_heads * p_dim;
    let h_off = h * p_dim;

    var raw: f32 = 0.0;
    if (params.dt_mode == 1u) {
        let w_off = h * d_inner;
        for (var i: u32 = 0u; i < d_inner; i = i + 1u) {
            raw = raw + dt_proj[w_off + i] * u_silu[i];
        }
    } else if (params.dt_mode == 2u) {
        for (var p: u32 = 0u; p < p_dim; p = p + 1u) {
            raw = raw + dt_proj[h_off + p] * u_silu[h_off + p];
        }
    } else if (params.dt_mode == 3u) {
        let w_h = dt_proj[h];
        var base: f32 = 0.0;
        if (params.has_dt_in != 0u) {
            base = proj_buf[params.dt_in_offset + h];
        } else {
            for (var p: u32 = 0u; p < p_dim; p = p + 1u) {
                base = base + u_silu[h_off + p];
            }
            base = base / f32(p_dim);
        }
        raw = w_h * base;
    } else {
        for (var p: u32 = 0u; p < p_dim; p = p + 1u) {
            raw = raw + u_silu[h_off + p];
        }
        raw = raw / f32(p_dim);
    }

    let dt_pre = raw + dt_bias[h];
    if (dt_pre > params.softplus_threshold) {
        dt_out[h] = dt_pre;
    } else {
        dt_out[h] = log(1.0 + exp(dt_pre));
    }
}
//!endif

//!if MODE == 2
struct Mamba2SsdParams {
    num_heads: u32,
    head_dim: u32,
    d_state: u32,
    has_bc_proj: u32,
    has_z_gate: u32,
    b_offset: u32,
    c_offset: u32,
    inv_sqrt_n: f32,
}

var<push_constant> params: Mamba2SsdParams;

@group(0) @binding(0) var<storage, read> u_silu: array<f32>;
@group(0) @binding(1) var<storage, read> dt_buf: array<f32>;
@group(0) @binding(2) var<storage, read> a_log: array<f32>;
@group(0) @binding(3) var<storage, read> d_skip: array<f32>;
@group(0) @binding(4) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> ssm_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mamba2_ssd_step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let p_dim = params.head_dim;
    let n_dim = params.d_state;
    let d_inner = params.num_heads * p_dim;
    if (idx >= d_inner || p_dim == 0u || n_dim == 0u) {
        return;
    }
    let h = idx / p_dim;
    let p = idx % p_dim;
    let h_off = h * p_dim;
    let s_base = idx * n_dim;

    let dt = dt_buf[h];
    let d_a = exp(dt * (-exp(a_log[h])));
    let u_p = u_silu[idx];
    var acc: f32 = d_skip[h] * u_p;

    for (var n: u32 = 0u; n < n_dim; n = n + 1u) {
        var b_n: f32 = 0.0;
        var c_n: f32 = 0.0;
        if (params.has_bc_proj != 0u) {
            b_n = proj_buf[params.b_offset + h * n_dim + n];
            c_n = proj_buf[params.c_offset + h * n_dim + n];
        } else {
            b_n = u_silu[h_off + ((p + n) % p_dim)] * params.inv_sqrt_n;
            c_n = u_silu[h_off + ((p + 2u * n + 1u) % p_dim)] * params.inv_sqrt_n;
        }
        let s_idx = s_base + n;
        let new_s = ssm_state[s_idx] * d_a + dt * u_p * b_n;
        ssm_state[s_idx] = new_s;
        acc = acc + new_s * c_n;
    }

    if (params.has_z_gate != 0u) {
        let z_val = proj_buf[idx];
        acc = acc * (z_val / (1.0 + exp(-z_val)));
    }
    y_out[idx] = acc;
}
//!endif

//!if MODE == 3
struct KdaTraitParams {
    num_heads: u32,
    head_dim: u32,
    triple_qkv: u32,
    norm_eps: f32,
}

var<push_constant> params: KdaTraitParams;

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> q_norm: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> decay_head: array<f32>;
@group(0) @binding(5) var<storage, read_write> beta_head: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_trait_gating_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    let d = params.head_dim;
    if (h >= params.num_heads || d == 0u) {
        return;
    }
    let d_proj = params.num_heads * d;
    let h_start = h * d;
    let k_base = select(h_start, d_proj + h_start, params.triple_qkv != 0u);
    let v_base = select(h_start, 2u * d_proj + h_start, params.triple_qkv != 0u);

    var q_sq: f32 = 0.0;
    var k_sq: f32 = 0.0;
    var v_sum: f32 = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let qv = x_in[h_start + j];
        let kv = x_in[k_base + j];
        let vv = x_in[v_base + j];
        q_sq = q_sq + qv * qv;
        k_sq = k_sq + kv * kv;
        v_sum = v_sum + vv;
        v_out[h_start + j] = vv;
    }

    let inv_sqrt_d = 1.0 / sqrt(f32(d));
    let q_scale = inv_sqrt_d / sqrt(q_sq + params.norm_eps);
    let k_scale = 1.0 / sqrt(k_sq + params.norm_eps);
    let mean_act = v_sum / f32(d);
    beta_head[h] = 1.0 / (1.0 + exp(-mean_act));
    decay_head[h] = exp(-0.12 * (1.0 + 0.1 * f32(h)));

    for (var j: u32 = 0u; j < d; j = j + 1u) {
        q_norm[h_start + j] = x_in[h_start + j] * q_scale;
        k_norm[h_start + j] = x_in[k_base + j] * k_scale;
    }
}
//!endif

//!if MODE == 4
struct KdaTraitParams {
    num_heads: u32,
    head_dim: u32,
    triple_qkv: u32,
    norm_eps: f32,
}

var<push_constant> params: KdaTraitParams;

@group(0) @binding(0) var<storage, read> q_norm: array<f32>;
@group(0) @binding(1) var<storage, read> k_norm: array<f32>;
@group(0) @binding(2) var<storage, read> v_vec: array<f32>;
@group(0) @binding(3) var<storage, read> decay_head: array<f32>;
@group(0) @binding(4) var<storage, read> beta_head: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_trait_recurrent_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let d = params.head_dim;
    let d_proj = params.num_heads * d;
    if (idx >= d_proj || d == 0u) {
        return;
    }
    let h = idx / d;
    let h_start = h * d;
    let s_base = idx * d;
    let decay = decay_head[h];
    let beta = beta_head[h];

    var v_old: f32 = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        v_old = v_old + state[s_base + j] * decay * k_norm[h_start + j];
    }
    if (v_old != v_old) {
        v_old = 0.0;
    }

    let v_delta = v_vec[idx] - v_old;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let s_idx = s_base + j;
        let new_s = state[s_idx] * decay + beta * v_delta * k_norm[h_start + j];
        state[s_idx] = new_s;
        acc = acc + new_s * q_norm[h_start + j];
    }
    out_y[idx] = acc;
}
//!endif
