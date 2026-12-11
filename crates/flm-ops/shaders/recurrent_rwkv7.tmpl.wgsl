/*! ---
name: recurrent_rwkv7
description: "Single-token GPU recurrent kernels for RWKV-7 (token shift, WKV7 state step, ReLU-squared, and channel-mix finalize)."
params:
  - WORKGROUP_SIZE = u32
  - MODE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, MODE: 0 }
  - { WORKGROUP_SIZE: 64, MODE: 1 }
  - { WORKGROUP_SIZE: 64, MODE: 2 }
  - { WORKGROUP_SIZE: 64, MODE: 3 }
--- */

//!if MODE == 0
struct Rwkv7ShiftParams {
    channels: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

var<push_constant> params: Rwkv7ShiftParams;

@group(0) @binding(0) var<storage, read> cur_x: array<f32>;
@group(0) @binding(1) var<storage, read> mu: array<f32>;
@group(0) @binding(2) var<storage, read_write> shift_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_mixed: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn rwkv7_token_shift_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) {
        return;
    }
    let x_c = cur_x[c];
    let prev = shift_state[c];
    let m = mu[c];
    shift_state[c] = x_c;
    out_mixed[c] = m * x_c + (1.0 - m) * prev;
}
//!endif

//!if MODE == 1
struct Rwkv7WkvStepParams {
    num_heads: u32,
    head_dim: u32,
    inv_sqrt_d: f32,
    sa_alpha: f32,
}

var<push_constant> params: Rwkv7WkvStepParams;

@group(0) @binding(0) var<storage, read> x_mixed: array<f32>;
@group(0) @binding(1) var<storage, read> r_all: array<f32>;
@group(0) @binding(2) var<storage, read> k_all: array<f32>;
@group(0) @binding(3) var<storage, read> v_all: array<f32>;
@group(0) @binding(4) var<storage, read> time_decay: array<f32>;
@group(0) @binding(5) var<storage, read> time_first: array<f32>;
@group(0) @binding(6) var<storage, read_write> wkv_state: array<f32>;
@group(0) @binding(7) var<storage, read_write> wkv_out: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn rwkv7_wkv_step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let d = params.head_dim;
    let channels = params.num_heads * d;
    if (idx >= channels || d == 0u) {
        return;
    }
    let h = idx / d;
    let h_off = h * d;
    let s_base = idx * d;
    let v_i = v_all[idx];

    var sa_dot: f32 = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let next_j = (j + 1u) % d;
        let xm_next = x_mixed[h_off + next_j];
        sa_dot = sa_dot + wkv_state[s_base + j] * (params.sa_alpha * xm_next * params.inv_sqrt_d);
    }

    var y_i: f32 = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let next_j = (j + 1u) % d;
        let b_j = x_mixed[h_off + next_j] * params.inv_sqrt_d;
        let dec_j = time_decay[h_off + j];
        let w_j = exp(-exp(dec_j));
        let r_j = r_all[h_off + j];
        let k_j = k_all[h_off + j];
        let fst_j = time_first[h_off + j];
        let s_old = wkv_state[s_base + j];
        y_i = y_i + (s_old + fst_j * v_i * k_j) * r_j;
        wkv_state[s_base + j] = w_j * s_old + sa_dot * b_j + v_i * k_j;
    }
    wkv_out[idx] = y_i;
}
//!endif

//!if MODE == 2
struct Rwkv7LenParams {
    len: u32,
    has_receptance: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: Rwkv7LenParams;

@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn rwkv7_relu_sq_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let u = max(in_x[i], 0.0);
    out_y[i] = u * u;
}
//!endif

//!if MODE == 3
struct Rwkv7LenParams {
    len: u32,
    has_receptance: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: Rwkv7LenParams;

@group(0) @binding(0) var<storage, read> tm_out: array<f32>;
@group(0) @binding(1) var<storage, read> cm_val: array<f32>;
@group(0) @binding(2) var<storage, read> rec_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn rwkv7_cm_finalize_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.len) {
        return;
    }
    var delta = cm_val[c];
    if (params.has_receptance != 0u) {
        let r = rec_vec[c];
        delta = delta / (1.0 + exp(-r));
    }
    out_y[c] = tm_out[c] + delta;
}
//!endif
