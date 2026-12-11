/*! ---
name: gqa_params_header
description: "Module-scope quantized GQA decode push-constant structs sharing the canonical 7-field attention header (`kv_precision_attn` `GqaKvQuantParams` and `wht_kv_attn` `GqaWhtKv4Params`)."
params:
  - IS_WHT_KV4 = bool
--- */

//!if IS_WHT_KV4
/// 64-byte (4 x 16-byte) uniform-aligned push constants matching `GqaWhtKv4Params`.
struct GqaWhtKv4Params {
//!else
/// `attention_gqa`'s push constants followed by the per-tensor cache scales, matching
/// `flm_ops::kernels::kv_precision::GqaKvQuantParams` field for field.
struct GqaKvQuantParams {
//!endif
    seq_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    softcap: f32,
    sliding_window: u32,
//!if IS_WHT_KV4
    flags: u32,
    sink_logit: f32,
    cap_tokens: u32,
    anchor_tokens: u32,
    recent_window: u32,
    page_tokens: u32,
    num_selected_pages: u32,
    selected_pages_stride: u32,
    num_far_pages: u32,
}

var<push_constant> params: GqaWhtKv4Params;
//!else
    k_scale: f32,
    v_scale: f32,
    _pad0: u32,
    _pad1: u32,
    cap_tokens: u32,
}

var<push_constant> params: GqaKvQuantParams;
//!endif
