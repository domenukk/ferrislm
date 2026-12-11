/*! ---
name: elementwise
description: "Elementwise operations and activations for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - CLIP_NAN_GUARD = bool
  - IN_PLACE = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, CLIP_NAN_GUARD: false, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, CLIP_NAN_GUARD: true, IN_PLACE: false }
  - { Scalar: f16, WORKGROUP_SIZE: 256, CLIP_NAN_GUARD: true, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, CLIP_NAN_GUARD: true, IN_PLACE: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, CLIP_NAN_GUARD: true, IN_PLACE: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

struct ElementwiseParams {
    num_elements: u32,
    alpha: f32,
}

var<push_constant> params: ElementwiseParams;

//!if IN_PLACE
@group(0) @binding(0) var<storage, read_write> inout_buf: array<Scalar>;
//!if CLIP_NAN_GUARD
@group(0) @binding(1) var<storage, read_write> fire_counter: atomic<u32>;
//!endif

// Trap T1: In-place hidden-state NaN & clip guard after every layer (zero storage-buffer aliasing)
@compute @workgroup_size(WORKGROUP_SIZE)
fn clip_nan_guard_inplace_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        let v = inout_buf[idx];
        if (is_nan(v)) {
            inout_buf[idx] = Scalar(0.0);
            //!if CLIP_NAN_GUARD
            atomicAdd(&fire_counter, 1u);
            //!endif
        } else if (params.alpha > 0.0) {
            let limit = Scalar(params.alpha);
            if (v > limit) {
                inout_buf[idx] = limit;
                //!if CLIP_NAN_GUARD
                atomicAdd(&fire_counter, 1u);
                //!endif
            } else if (v < -limit) {
                inout_buf[idx] = -limit;
                //!if CLIP_NAN_GUARD
                atomicAdd(&fire_counter, 1u);
                //!endif
            }
        }
    }
}
//!else
@group(0) @binding(0) var<storage, read> in_a: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<Scalar>;
//!if CLIP_NAN_GUARD
@group(0) @binding(2) var<storage, read_write> fire_counter: atomic<u32>;
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn silu_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        out_buf[idx] = silu(in_a[idx]);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gelu_erf_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        out_buf[idx] = gelu_erf(in_a[idx]);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gelu_tanh_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        out_buf[idx] = gelu_tanh(in_a[idx]);
    }
}

// Trap T1: Mandatory hidden-state NaN & clip guard after every layer
// h = where(isnan(h), 0, clamp(h, -alpha, alpha))
@compute @workgroup_size(WORKGROUP_SIZE)
fn clip_nan_guard_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        let v = in_a[idx];
        if (is_nan(v)) {
            out_buf[idx] = Scalar(0.0);
            //!if CLIP_NAN_GUARD
            atomicAdd(&fire_counter, 1u);
            //!endif
        } else if (params.alpha > 0.0) {
            let limit = Scalar(params.alpha);
            if (v > limit) {
                out_buf[idx] = limit;
                //!if CLIP_NAN_GUARD
                atomicAdd(&fire_counter, 1u);
                //!endif
            } else if (v < -limit) {
                out_buf[idx] = -limit;
                //!if CLIP_NAN_GUARD
                atomicAdd(&fire_counter, 1u);
                //!endif
            } else {
                out_buf[idx] = v;
            }
        } else {
            out_buf[idx] = v;
        }
    }
}

// Head-wise output gating: out[idx] *= sigmoid(gate[idx / head_dim])
// When alpha < 0, elementwise offset gating: out[idx] *= sigmoid(in_a[u32(-alpha) + idx])
@compute @workgroup_size(WORKGROUP_SIZE)
fn gate_head_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        if (params.alpha < 0.0) {
            let offset = u32(-params.alpha);
            let g = sigmoid(in_a[offset + idx]);
            out_buf[idx] = out_buf[idx] * g;
        } else {
            let head_dim = u32(params.alpha);
            let head_idx = idx / head_dim;
            let g = sigmoid(in_a[head_idx]);
            out_buf[idx] = out_buf[idx] * g;
        }
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn add_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.num_elements) {
        out_buf[idx] = in_a[idx] + out_buf[idx];
    }
}
//!endif
