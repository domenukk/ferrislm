/*! ---
name: swiglu
description: "SwiGLU activation kernel for ferrisLM Computes out = silu(gate) * up"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - DOT_GATE = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
  - { Scalar: f32, WORKGROUP_SIZE: 256, DOT_GATE: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!if DOT_GATE
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false
//!endif

struct SwigluParams {
    num_elements: u32,
    mode: u32,
}

var<push_constant> params: SwigluParams;

@group(0) @binding(0) var<storage, read> gate: array<Scalar>;
@group(0) @binding(1) var<storage, read> up: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn swiglu_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
//!if DOT_GATE
    @builtin(local_invocation_id) lid: vec3<u32>,
//!endif
) {
    let idx = gid.x;
    let num_elements = params.num_elements;
    let mode = params.mode;

//!if DOT_GATE
    let tid = lid.x;
    var acc = 0.0f;
    for (var i = tid; i < num_elements; i += WORKGROUP_SIZE) {
        acc += f32(gate[i]) * f32(up[i]);
    }
    let total_dot = wg_reduce_sum_f32(acc, tid);
    if (mode == 1u) {
        let scale = sigmoid(Scalar(total_dot));
        if (idx < num_elements) {
            out_buf[idx] = out_buf[idx] * scale;
        }
        return;
    }
//!endif

    if (mode == 0u) {
        if (idx < num_elements) {
            out_buf[idx] = silu(gate[idx]) * up[idx];
        }
    } else if (mode == 2u) {
        if (idx < num_elements) {
            out_buf[idx] = gelu_tanh(gate[idx]) * up[idx];
        }
    } else if ((mode & 3u) == 3u) {
        let inter = mode >> 3u;
        if (idx < num_elements && inter > 0u) {
            let r = idx / inter;
            let c = idx - r * inter;
            let base = r * (2u * inter) + c;
            let g_val = gate[base];
            let u_val = gate[base + inter];
            if ((mode & 4u) != 0u) {
                out_buf[idx] = gelu_tanh(g_val) * u_val;
            } else {
                out_buf[idx] = silu(g_val) * u_val;
            }
        }
    }
}
