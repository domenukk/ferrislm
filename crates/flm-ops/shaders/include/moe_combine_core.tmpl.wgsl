/*! ---
name: moe_combine_core
description: "Shared weighted top-k routed expert accumulation helper for moe_combine and moe_combine_residual (Golden Rule 19)."
types:
  - Scalar = enum(f32, f16)
--- */

fn moe_weighted_expert_sum(
    token_idx: u32,
    dim_idx: u32,
    top_k: u32,
    hidden_dim: u32,
    perm_lo: u32,
    perm_hi: u32,
    has_perm: u32,
) -> Scalar {
    var acc = Scalar(0.0);
    for (var k = 0u; k < top_k; k = k + 1u) {
        let w = weights[token_idx * top_k + k];
        if (w != Scalar(0.0)) {
            var src_k = k;
            if (has_perm != 0u) {
                let shift = (k & 7u) * 4u;
                let perm_word = select(perm_lo, perm_hi, k >= 8u);
                src_k = (perm_word >> shift) & 0xFu;
            }
            let val = expert_outputs[(token_idx * top_k + src_k) * hidden_dim + dim_idx];
            acc += w * val;
        }
    }
    return acc;
}
