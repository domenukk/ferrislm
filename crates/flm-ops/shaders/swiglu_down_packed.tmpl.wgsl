/*! ---
name: swiglu_down_packed
description: "Multi-row (1/2/4 rows per subgroup cluster) SwiGLU / ClampedSwiGLU / GeGLU + 4-bit down-projection with bf16 packed_sb for sg16 (Mali) and sg32."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - USE_GEGLU = bool := false
  - CLAMP_SWIGLU = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, SG16: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, SG16: true, USE_GEGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, USE_GEGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, SG16: true, CLAMP_SWIGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, CLAMP_SWIGLU: true }
--- */

enable subgroups;

//!include "./include/activation.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar

/// WebGPU-aligned 16B (unclamped) or 32B (clamped) push constants.
struct SwigluDownPackedParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    flags: u32,
//!if CLAMP_SWIGLU
    swiglu_limit: f32,
    reserved_0: u32,
    reserved_1: u32,
    reserved_2: u32,
//!endif
}

var<push_constant> params: SwigluDownPackedParams;

@group(0) @binding(0) var<storage, read> gate: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> up: array<vec4<Scalar>>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> fire_counter: atomic<u32>;

//!include "./include/swiglu_down_packed_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SG16 = SG16, USE_GEGLU = USE_GEGLU, CLAMP_SWIGLU = CLAMP_SWIGLU

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn swiglu_down_packed_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    execute_swiglu_down_packed(lid, wid, nwg);
}
