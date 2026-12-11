/*! ---
name: gqa_qkv_prep
description: "Fused single-token decode and multi-row batched prefill GQA Q/K RMSNorm + Cody-Waite table RoPE + F32/Bf16 KV-cache write kernels"
params:
  - WORKGROUP_SIZE = u32
  - BATCHED = bool
  - SUBGROUP = bool
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 128, BATCHED: false, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, BATCHED: false, SUBGROUP: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, BATCHED: false, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, BATCHED: false, SUBGROUP: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, BATCHED: true, SUBGROUP: false }
--- */

//!if BATCHED
struct PrepBatchParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    start_pos: u32,
    rows: u32,
    value_offset: u32,
    gate_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
}

var<push_constant> params: PrepBatchParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> qg_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_cache: array<u32>;
//!else
struct PrepParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    k_cache_offset: u32,
    v_cache_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
    pad: u32,
}

//!if INDIRECT_POS
var<push_constant> push_params: PrepParams;
//!else
var<push_constant> params: PrepParams;
//!endif

@group(0) @binding(0) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(5) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_cache: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(7) var<storage, read> step_words: array<u32>;
//!endif
//!endif

//!include "./include/gqa_qkv_prep_core.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE, BATCHED = BATCHED, SUBGROUP = SUBGROUP

@compute @workgroup_size(WORKGROUP_SIZE)
fn gqa_qkv_prep_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP && !BATCHED
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_width: u32,
//!endif
) {
//!if BATCHED
    run_gqa_qkv_prep(lid, wid);
//!else
//!if INDIRECT_POS
    var resolved_params = push_params;
    let cur_pos = step_words[0u];
    let kv_dim = push_params.num_kv_heads * push_params.head_dim;
    let wpt = select(kv_dim, kv_dim / 2u, (push_params.flags & 8u) != 0u);
    let half_words = push_params.v_cache_offset - push_params.k_cache_offset;
    let cap_tokens = select(0u, half_words / wpt, wpt > 0u);
    let slot0 = select(push_params.pos, push_params.pos % cap_tokens, cap_tokens > 0u);
    let cur_slot = select(cur_pos, cur_pos % cap_tokens, cap_tokens > 0u);
    let k_base = push_params.k_cache_offset - slot0 * wpt;
    let v_base = push_params.v_cache_offset - slot0 * wpt;
    resolved_params.pos = cur_pos;
    resolved_params.k_cache_offset = k_base + cur_slot * wpt;
    resolved_params.v_cache_offset = v_base + cur_slot * wpt;
//!else
    let resolved_params = params;
//!endif
//!if SUBGROUP
    run_gqa_qkv_prep(lid, wid, resolved_params, sg_lane, sg_width);
//!else
    run_gqa_qkv_prep(lid, wid, resolved_params);
//!endif
//!endif
}
