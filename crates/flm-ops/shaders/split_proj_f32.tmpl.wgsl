/*! ---
name: split_proj_f32
description: "Batched prefill deinterleaving kernels for concatenated KDA in_proj and GQA QKV GEMM outputs"
params:
  - WORKGROUP_SIZE = u32
  - IS_GQA = bool
test-matrix:
  - { WORKGROUP_SIZE: 256, IS_GQA: false }
  - { WORKGROUP_SIZE: 256, IS_GQA: true }
--- */

//!if IS_GQA
struct SplitGqaParams {
    rows: u32,
    q_dim: u32,
    q_out: u32,
    kv_dim: u32,
    gate_offset: u32,
    gated: u32,
}

var<push_constant> params: SplitGqaParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> qg: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_out: array<f32>;
//!else
struct SplitKdaParams {
    rows: u32,
    proj: u32,
    heads: u32,
    compact_f: u32,
}

var<push_constant> params: SplitKdaParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> q_raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_raw: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_raw: array<f32>;
@group(0) @binding(4) var<storage, read_write> f_raw: array<f32>;
@group(0) @binding(5) var<storage, read_write> g_raw: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_raw: array<f32>;
//!endif

//!include "./include/split_proj_core.tmpl.wgsl" with IS_GQA = IS_GQA

@compute @workgroup_size(WORKGROUP_SIZE)
fn split_proj_f32_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    run_split_proj_f32(gid.x);
}
