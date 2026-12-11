//! Multi-Head Latent Attention (`MLA`) weight loader.

use std::sync::Arc;

use flm_common::{MlaSpec, Result};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::{
        constants::{
            PREFIX_ATTN, PREFIX_LAYERS, PREFIX_SELF_ATTN, PROJ_DENSE, PROJ_G, PROJ_KV_A, PROJ_KV_B,
            PROJ_O, PROJ_Q_A, PROJ_Q_B, SUFFIX_KVA_NORM, SUFFIX_QA_NORM, SUFFIX_WEIGHT,
        },
        tensors::{load_quant_linear_with_context, load_rmsnorm},
    },
    maybe_repack_resident_quant_linear,
};
use crate::{
    constants::{
        MLA_KV_LORA_RANK, MLA_Q_LORA_RANK, MLA_QK_NOPE_HEAD_DIM, MLA_QK_ROPE_HEAD_DIM,
        MLA_V_HEAD_DIM, NUM_ATTENTION_HEADS,
    },
    modules::mla::{MlaAttention, MlaProjections},
};

const PREFIX_LANGUAGE_SHORT_LAYERS: &str = "language.model.layers.";

fn resolve_mla_prefix(st: &SafeTensors, l: usize) -> String {
    for cand in [
        format!("language_model.model.layers.{l}{PREFIX_SELF_ATTN}"),
        format!("{PREFIX_LANGUAGE_SHORT_LAYERS}{l}{PREFIX_SELF_ATTN}"),
        format!("{PREFIX_LAYERS}{l}{PREFIX_SELF_ATTN}"),
    ] {
        if st
            .desc(&format!("{cand}{PROJ_Q_A}{SUFFIX_WEIGHT}"))
            .is_some()
        {
            return cand;
        }
    }
    format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}")
}

#[must_use]
const fn resolve_mla_dims(
    mla_spec: Option<&MlaSpec>,
) -> (usize, usize, usize, usize, usize, usize) {
    if let Some(spec) = mla_spec {
        (
            spec.q_lora_rank,
            spec.kv_lora_rank,
            spec.qk_nope_head_dim,
            spec.qk_rope_head_dim,
            spec.v_head_dim,
            spec.num_heads.get(),
        )
    } else {
        (
            MLA_Q_LORA_RANK,
            MLA_KV_LORA_RANK,
            MLA_QK_NOPE_HEAD_DIM,
            MLA_QK_ROPE_HEAD_DIM,
            MLA_V_HEAD_DIM,
            NUM_ATTENTION_HEADS,
        )
    }
}

pub(crate) fn load_mla(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    (mla_spec, rope_theta): (Option<&MlaSpec>, f64),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<MlaAttention> {
    let prefix = resolve_mla_prefix(st, l);
    let (q_lora_rank, kv_lora_rank, nope_head_dim, rope_head_dim, v_head_dim, num_heads) =
        resolve_mla_dims(mla_spec);

    let qk_head_dim = nope_head_dim + rope_head_dim;
    let q_up_out = num_heads * qk_head_dim;
    let kv_down_out = kv_lora_rank + rope_head_dim;
    let kv_up_out = num_heads * (nope_head_dim + v_head_dim);
    let dense_in = num_heads * v_head_dim;

    let sib_ctx = super::sibling_upload_ctx(context);
    let load_ql = |name, in_f, out_f, up_ctx| {
        let ql = load_quant_linear_with_context(
            st,
            &format!("{prefix}{name}"),
            in_f,
            out_f,
            quant_gs,
            up_ctx,
        )?;
        maybe_repack_resident_quant_linear(ql, context)
    };
    let q_down_proj = load_ql(PROJ_Q_A, hidden, q_lora_rank, sib_ctx)?;
    let q_down_norm = load_rmsnorm(st, &format!("{prefix}{SUFFIX_QA_NORM}"), q_lora_rank, eps)?;
    let q_up_proj = load_ql(PROJ_Q_B, q_lora_rank, q_up_out, context)?;
    let kv_down_proj = load_ql(PROJ_KV_A, hidden, kv_down_out, sib_ctx)?;
    let kv_down_norm = load_rmsnorm(st, &format!("{prefix}{SUFFIX_KVA_NORM}"), kv_lora_rank, eps)?;
    let kv_up_proj = load_ql(PROJ_KV_B, kv_lora_rank, kv_up_out, context)?;

    let g_proj = if st
        .desc(&format!("{prefix}{PROJ_G}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        Some(load_ql(PROJ_G, hidden, num_heads, sib_ctx)?)
    } else {
        None
    };

    let dense_proj = if st
        .desc(&format!("{prefix}{PROJ_O}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        PROJ_O
    } else {
        PROJ_DENSE
    };
    let dense = load_ql(dense_proj, dense_in, hidden, context)?;

    MlaAttention::new(
        MlaProjections {
            q_a_proj: q_down_proj,
            q_a_layernorm: q_down_norm,
            q_b_proj: q_up_proj,
            kv_a_proj_with_mqa: kv_down_proj,
            kv_a_layernorm: kv_down_norm,
            kv_b_proj: kv_up_proj,
            g_proj,
            dense,
        },
        rope_theta,
    )
}
