/*! ---
name: slot_pool_params_fields
description: "Module-scope push-constant structs and bindings sharing the canonical MoE slot-pool projection stride/offset/window layout (`gather_qmm_small_m`, `moe_csr`, `swiglu_down_proj`)."
params:
  - LAYOUT = enum(GatherSmallM, GatherCsr, SwigluDown)
  - HAS_SLOT_POOL = bool := true
--- */

//!match LAYOUT
//!case GatherSmallM
struct GatherQmmSmallMParams {
    m_tokens: u32,
    out_features: u32,
    in_features: u32,
    num_unique_experts: u32,
    overflow_slot_idx: u32,
//!case GatherCsr
struct GatherQmmCsrParams {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    input_is_token: u32,
    overflow_slot_idx: u32,
//!case SwigluDown
struct SwigluDownProjParams {
    out_features: u32,
    in_features: u32,
    num_experts: u32,
//!endmatch
//!if match LAYOUT case GatherSmallM | GatherCsr
//!if HAS_SLOT_POOL
    layer_idx: u32,
    lut_stride: u32,
    slots_per_chunk: u32,
//!endif
//!endif
//!if HAS_SLOT_POOL
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
//!endif
//!match LAYOUT
//!case GatherSmallM
//!if HAS_SLOT_POOL
    top_k: u32,
    router_tok_stride: u32,
//!endif
}

var<push_constant> params: GatherQmmSmallMParams;
//!case GatherCsr
    zero_unmapped: u32,
}

var<push_constant> params: GatherQmmCsrParams;
//!case SwigluDown
    overflow_slot_idx: u32,
    swiglu_limit: f32,
    reserved_align: u32,
}

var<push_constant> params: SwigluDownProjParams;
//!endmatch
