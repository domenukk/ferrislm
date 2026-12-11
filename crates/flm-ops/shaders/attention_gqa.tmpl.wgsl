/*! ---
name: attention_gqa
description: "Grouped-Query Attention (GQA/MHA/MQA) decode and prefill kernels for ferrisLM Supports: - Arbitrary num_heads and num_kv_heads - Head dimensions (e.g. 64, 128, 256) - Attention logit softcapping (tanh(score / softcap) * softcap) - Sliding-window causal masking. The attention itself (query staging, online softmax, value accumulation) is include/gqa_core.tmpl.wgsl, shared with the bf16/fp8 cache variants in kv_precision_attn; this file only binds dense f32/f16 K and V."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
  - INDIRECT_POS = bool := false
  - HAS_SINKS = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false, HAS_SINKS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false, INDIRECT_POS: true, HAS_SINKS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true, HAS_SINKS: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true, INDIRECT_POS: true, HAS_SINKS: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SUBGROUP: true }
--- */

//!include "./include/gqa_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP, HAS_SINKS = HAS_SINKS

var<push_constant> params: GqaParams;

@group(0) @binding(0) var<storage, read> in_q: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_k: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_v: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<Scalar>;
//!if HAS_SINKS && INDIRECT_POS
@group(0) @binding(4) var<storage, read> attn_sinks: array<f32>;
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif
//!if HAS_SINKS && !INDIRECT_POS
@group(0) @binding(4) var<storage, read> attn_sinks: array<f32>;
//!endif
//!if !HAS_SINKS && INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif

/// Dense K: element `idx` of the flattened `[seq_len, num_kv_heads, head_dim]` cache.
fn load_k(idx: u32) -> Scalar {
    return in_k[idx];
}

/// Dense V: element `idx` of the flattened `[seq_len, num_kv_heads, head_dim]` cache.
fn load_v(idx: u32) -> Scalar {
    return in_v[idx];
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gqa_decode_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
//!if INDIRECT_POS
    var cfg = params;
    let kv_dim = params.num_kv_heads * params.head_dim;
    let cap_tokens = select(
        0u,
        min(arrayLength(&in_k), arrayLength(&in_v)) / kv_dim,
        kv_dim > 0u,
    );
    cfg.seq_len = select(step_words[1u], min(step_words[1u], cap_tokens), cap_tokens > 0u);
//!else
    let cfg = params;
//!endif
//!if SUBGROUP
    gqa_decode_head(cfg, wid.x, lid.x, lane_id, sg_size);
//!else
    gqa_decode_head(cfg, wid.x, lid.x);
//!endif
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gqa_prefill_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
//!if SUBGROUP
    gqa_prefill_head(params, wid.x, wid.y, lid.x, lane_id, sg_size);
//!else
    gqa_prefill_head(params, wid.x, wid.y, lid.x);
//!endif
}

/// Chunked prefill over a dense cache (`gqa_prefill_chunk_head`): workgroup `(h, r)` attends query
/// head `h` of chunk row `r`, the chunk being the last `num_workgroups.y` tokens of the
/// `params.seq_len`-token history.
@compute @workgroup_size(WORKGROUP_SIZE)
fn gqa_prefill_chunk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    gqa_prefill_chunk_head(params, wid.x, wid.y, num_wg.y, lid.x);
}
