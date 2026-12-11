/*! ---
name: mla_absorbed_core
description: "Workgroup storage declarations and query staging helper for multi-head latent attention (L110.B.1 / Golden Rule 19)"
types:
  - Scalar = enum(f32, f16)
params:
  - KV_LORA_RANK = u32
  - QK_NOPE_DIM = u32
  - QK_ROPE_DIM = u32
--- */

var<workgroup> qc: array<Scalar, KV_LORA_RANK>;
var<workgroup> c_weighted: array<Scalar, KV_LORA_RANK>;
var<workgroup> sh_q_nope: array<Scalar, QK_NOPE_DIM>;
var<workgroup> sh_q_rope: array<Scalar, QK_ROPE_DIM>;

fn load_staged_query(tid: u32, q_base: u32, valid: bool) {
    if (tid < QK_NOPE_DIM) {
        if (valid) {
            sh_q_nope[tid] = in_q[q_base + tid];
        } else {
            sh_q_nope[tid] = Scalar(0.0);
        }
    }
    if (tid < QK_ROPE_DIM) {
        if (valid) {
            sh_q_rope[tid] = in_q[q_base + QK_NOPE_DIM + tid];
        } else {
            sh_q_rope[tid] = Scalar(0.0);
        }
    }
}

struct MlaStepIndex {
    cache_row: u32,
    valid_step: bool,
}

fn resolve_mla_step(
    t: u32,
    idx_ok: bool,
    valid_head: bool,
    max_cached_tokens: u32,
    latent_cache_dim: u32,
) -> MlaStepIndex {
    let ok = valid_head && idx_ok && (t < max_cached_tokens);
    return MlaStepIndex(select(0u, t, ok) * latent_cache_dim, ok);
}
