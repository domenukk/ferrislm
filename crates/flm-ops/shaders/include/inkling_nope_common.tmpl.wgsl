/*! ---
name: inkling_nope_common
description: "Shared 32-byte push-constant header, GQA KV-head resolver, and online-softmax update helper for zero-RoPE Inkling F32 and WHT-KV4 attention kernels (Track L200). Contract: pure."
--- */

const INKLING_SOFTMAX_DENOM_MIN: f32 = 1.0e-30;

/// Common 32-byte (2 x 16-byte aligned) leading header shared by `InklingNopeAttnParams` and
/// `InklingNopeAttnWhtParams`.
struct InklingNopeAttnHeader {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    query_pos: u32,
    start_pos: u32,
    kv_capacity: u32,
}

/// Updated running online-softmax statistics for a single key position.
struct InklingOnlineSoftmaxStep {
    new_m: f32,
    alpha: f32,
    p: f32,
    new_l: f32,
}

/// Maps query head `qh` to its GQA KV head index.
fn inkling_nope_kv_head(q_heads: u32, kv_heads: u32, qh: u32) -> u32 {
    let group_size = max(q_heads / max(kv_heads, 1u), 1u);
    return qh / group_size;
}

/// Computes one numerically stable online-softmax update given running `(m, l)` and new `score`.
fn inkling_online_softmax_step(m: f32, l: f32, score: f32) -> InklingOnlineSoftmaxStep {
    let new_m = max(m, score);
    let alpha = exp(m - new_m);
    let p = exp(score - new_m);
    let new_l = fma(l, alpha, p);
    return InklingOnlineSoftmaxStep(new_m, alpha, p, new_l);
}
