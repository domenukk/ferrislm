/*! ---
name: scale_softcap
description: "In-place scalar multiplication, tanh logit softcapping, and fused scaled residual addition."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - BINARY_ADD = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, BINARY_ADD: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, BINARY_ADD: true }
--- */

struct ScaleSoftcapParams {
    num_elements: u32,
    alpha: f32,
    mode: u32,
    pad: u32,
}

var<push_constant> params: ScaleSoftcapParams;

@group(0) @binding(0) var<storage, read_write> inout_buf: array<Scalar>;
//!if BINARY_ADD
@group(0) @binding(1) var<storage, read> rhs_buf: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn binary_add_scale_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_elements) {
        return;
    }
    inout_buf[idx] = Scalar((f32(inout_buf[idx]) + f32(rhs_buf[idx])) * params.alpha);
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn unary_scale_softcap_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_elements) {
        return;
    }
    let v = f32(inout_buf[idx]);
    if (params.mode == 0u) {
        inout_buf[idx] = Scalar(v * params.alpha);
    } else {
        let cap = params.alpha;
        if (cap > 0.0) {
            let cx = clamp(v / cap, -15.0, 15.0);
            inout_buf[idx] = Scalar(clamp(tanh(cx) * cap, -cap, cap));
        }
    }
}
//!endif
