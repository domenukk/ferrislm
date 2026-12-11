/*! ---
name: kda_decode_fused
description: "Fused single-token KDA decode step (short_conv1d + kda_norm_qk + kda_gating + 8-warp coalesced recurrent delta rule + rmsnorm_gated) and standalone 8-warp recurrent + rmsnorm_gated fast path"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - FUSED_PROLOGUE = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, FUSED_PROLOGUE: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, FUSED_PROLOGUE: false }
--- */

//!if FUSED_PROLOGUE
struct KdaDecodeFusedParams {
    num_heads: u32,
    scale: f32,
    qk_eps: f32,
    lower_bound: f32,
    o_norm_eps: f32,
    flags: u32,
    head_dim: u32,
}

var<push_constant> params: KdaDecodeFusedParams;

@group(0) @binding(0) var<storage, read> in_proj_out: array<Scalar>;
@group(0) @binding(1) var<storage, read> q_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> q_state: array<Scalar>;
@group(0) @binding(3) var<storage, read> k_weight: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> k_state: array<Scalar>;
@group(0) @binding(5) var<storage, read> v_weight: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> v_state: array<Scalar>;
@group(0) @binding(7) var<storage, read> a_log: array<f32>;
@group(0) @binding(8) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(9) var<storage, read_write> state_s: array<f32>;
@group(0) @binding(10) var<storage, read> norm_weight: array<Scalar>;
@group(0) @binding(11) var<storage, read_write> out_y: array<Scalar>;
//!else
struct KdaRecurrent8WarpParams {
    num_heads: u32,
    head_dim: u32,
    eps: f32,
    use_silu: u32,
}

var<push_constant> params: KdaRecurrent8WarpParams;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_k: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_v: array<Scalar>;
@group(0) @binding(3) var<storage, read> decay: array<Scalar>;
@group(0) @binding(4) var<storage, read> beta: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> state_s: array<f32>;
@group(0) @binding(6) var<storage, read> norm_weight: array<Scalar>;
@group(0) @binding(7) var<storage, read> in_gate: array<Scalar>;
@group(0) @binding(8) var<storage, read_write> out_y: array<Scalar>;
//!endif

//!include "./include/kda_decode_fused_core.tmpl.wgsl" with Scalar = Scalar, FUSED_PROLOGUE = FUSED_PROLOGUE

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_decode_fused_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_width: u32,
) {
    run_kda_decode_fused_body(lid, wid, sg_lane, sg_width);
}
