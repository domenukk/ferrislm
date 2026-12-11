//! `DeepSeek-V4` grouped low-rank output projection (`o_a_proj -> o_a_layernorm -> o_b_proj`)
//! and compressed `MQA-512` `wkv` weight loaders (`Track L207.B`).

use std::sync::Arc;

use flm_common::{Error, MlaSpec, Result, RopeSpec, spec::DeepSeekV4AttnSpec};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::{
        constants::{
            PREFIX_ATTN, PREFIX_LAYERS, PREFIX_SELF_ATTN, PROJ_G, PROJ_KV_A, PROJ_KV_B, PROJ_Q_A,
            PROJ_Q_B, SUFFIX_KVA_NORM, SUFFIX_QA_NORM, SUFFIX_WEIGHT,
        },
        tensors::{load_quant_linear_with_context, load_rmsnorm, load_tensor_as_f32},
    },
    maybe_repack_resident_quant_linear, sibling_upload_ctx,
};
use crate::{
    arch::deepseek::hybrid::TENSOR_NAME_WKV,
    model::{
        AttentionModule, DeepSeekV4AttnLayer, DeepSeekV4OProjDown, DeepSeekV4OutputProj,
        arch_ext::DeepSeekV4MqaWkvWeights,
    },
    modules::{
        linear::{QuantBuffer, QuantLinear},
        mla::{MlaAttention, MlaProjections},
        norm::RmsNorm,
    },
};

const PROJ_O_A: &str = "o_a_proj";
const SUFFIX_O_A_NORM: &str = "o_a_layernorm.weight";
const PROJ_O_B: &str = "o_b_proj";

fn resolve_dsv4_attn_prefix(st: &SafeTensors, l: usize) -> String {
    let self_pfx = format!("{PREFIX_LAYERS}{l}{PREFIX_SELF_ATTN}");
    let attn_pfx = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    if st
        .desc(&format!("{self_pfx}{PROJ_Q_A}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        self_pfx
    } else {
        attn_pfx
    }
}

fn load_grouped_o_a_blocks(
    st: &SafeTensors,
    w_name: &str,
    groups: usize,
    rank_per_group: usize,
    in_per_group: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Vec<QuantLinear>> {
    let all_vals = load_tensor_as_f32(st, w_name)?;
    let block_elems = rank_per_group.saturating_mul(in_per_group);
    let expected = groups.saturating_mul(block_elems);
    if all_vals.len() != expected {
        return Err(Error::InvalidShape(format!(
            "DeepSeek-V4 grouped '{w_name}' len {} != expected {expected} ({groups}x{rank_per_group}x{in_per_group})",
            all_vals.len()
        )));
    }
    let gs = quant_gs.min(in_per_group).max(flm_quant::NIBBLES_PER_U32);
    let mut blocks = Vec::with_capacity(groups);
    for group_vals in all_vals.chunks_exact(block_elems) {
        let q4 = flm_quant::quantize_affine4(
            group_vals,
            rank_per_group,
            in_per_group,
            gs,
            flm_quant::Estimator::RoundToNearest,
        )?;
        let scales: Vec<half::bf16> = q4.scales.into_iter().map(half::bf16::from_f32).collect();
        let biases: Vec<half::bf16> = q4.biases.into_iter().map(half::bf16::from_f32).collect();
        let mat = QuantLinear::from_buffers(
            in_per_group,
            rank_per_group,
            gs,
            QuantBuffer::Owned(q4.w_q.into()),
            QuantBuffer::Owned(scales.into()),
            QuantBuffer::Owned(biases.into()),
            None,
        );
        blocks.push(maybe_repack_resident_quant_linear(mat, context)?);
    }
    Ok(blocks)
}

fn load_o_lora_proj(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    hidden: usize,
    dsv4: DeepSeekV4AttnSpec,
    (quant_gs, eps): (usize, f32),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<DeepSeekV4OutputProj> {
    if dsv4.o_groups == 0
        || !dsv4.o_lora_rank.is_multiple_of(dsv4.o_groups)
        || !in_features.is_multiple_of(dsv4.o_groups)
    {
        return Err(Error::InvalidShape(format!(
            "DeepSeek-V4 o_groups {} must divide o_lora_rank ({}) and in_features ({in_features})",
            dsv4.o_groups, dsv4.o_lora_rank
        )));
    }
    let o_a_base = format!("{prefix}{PROJ_O_A}");
    let o_a_w_name = format!("{o_a_base}{SUFFIX_WEIGHT}");
    let o_a_desc = st
        .desc(&o_a_w_name)
        .ok_or_else(|| Error::MissingTensor(o_a_w_name.clone()))?;
    let rank_per_group = dsv4.o_lora_rank.div_euclid(dsv4.o_groups);
    let in_per_group = in_features.div_euclid(dsv4.o_groups);

    let o_down_proj = match o_a_desc.shape.as_slice() {
        [r, c] if *r == dsv4.o_lora_rank && *c == in_features => {
            DeepSeekV4OProjDown::Dense(maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(
                    st,
                    &o_a_base,
                    in_features,
                    dsv4.o_lora_rank,
                    quant_gs,
                    context,
                )?,
                context,
            )?)
        }
        [r, c] if dsv4.o_groups > 1 && *r == dsv4.o_lora_rank && *c == in_per_group => {
            DeepSeekV4OProjDown::Grouped(load_grouped_o_a_blocks(
                st.as_ref(),
                &o_a_w_name,
                dsv4.o_groups,
                rank_per_group,
                in_per_group,
                quant_gs,
                context,
            )?)
        }
        [g, rg, cg] if *g == dsv4.o_groups && *rg == rank_per_group && *cg == in_per_group => {
            DeepSeekV4OProjDown::Grouped(load_grouped_o_a_blocks(
                st.as_ref(),
                &o_a_w_name,
                dsv4.o_groups,
                rank_per_group,
                in_per_group,
                quant_gs,
                context,
            )?)
        }
        other => {
            return Err(Error::InvalidShape(format!(
                "DeepSeek-V4 '{o_a_w_name}' shape {other:?} incompatible with dense [{}, {in_features}] or grouped [{}, {rank_per_group}, {in_per_group}]",
                dsv4.o_lora_rank, dsv4.o_groups
            )));
        }
    };
    let o_a_layernorm = load_rmsnorm(
        st.as_ref(),
        &format!("{prefix}{SUFFIX_O_A_NORM}"),
        dsv4.o_lora_rank,
        eps,
    )?;
    let o_up_proj = maybe_repack_resident_quant_linear(
        load_quant_linear_with_context(
            st,
            &format!("{prefix}{PROJ_O_B}"),
            dsv4.o_lora_rank,
            hidden,
            quant_gs,
            context,
        )?,
        context,
    )?;
    Ok(DeepSeekV4OutputProj {
        o_a_proj: o_down_proj,
        o_a_layernorm,
        o_b_proj: o_up_proj,
        o_groups: dsv4.o_groups,
    })
}

/// Load a `DeepSeek-V4` attention layer (`o_lora_rank` on MLA or compressed `MQA-512` `wkv`).
///
/// # Errors
/// Returns [`flm_common::Error`] if any required projection or normalization weight is missing or invalid.
pub(crate) fn load_deepseek_v4_attn(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    (quant_gs, eps): (usize, f32),
    (mla_spec, dsv4, rope): (&MlaSpec, DeepSeekV4AttnSpec, &RopeSpec),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<(AttentionModule, DeepSeekV4AttnLayer)> {
    let prefix = resolve_dsv4_attn_prefix(st.as_ref(), l);
    let sib_ctx = sibling_upload_ctx(context);
    let load_ql = |name: &str, in_f: usize, out_f: usize, up_ctx| -> Result<QuantLinear> {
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

    let num_heads = mla_spec.num_heads.get();
    let q_lora_rank = mla_spec.q_lora_rank;
    let rope_dim = mla_spec.qk_rope_head_dim;

    if let Some(wkv_head_dim) = dsv4.mqa_wkv_head_dim {
        let qk_dim = wkv_head_dim.saturating_add(rope_dim);
        let q_down_proj = load_ql(PROJ_Q_A, hidden, q_lora_rank, sib_ctx)?;
        let q_a_layernorm = load_rmsnorm(
            st.as_ref(),
            &format!("{prefix}{SUFFIX_QA_NORM}"),
            q_lora_rank,
            eps,
        )?;
        let q_up_proj = load_ql(
            PROJ_Q_B,
            q_lora_rank,
            num_heads.saturating_mul(qk_dim),
            context,
        )?;
        let wkv = load_ql(TENSOR_NAME_WKV, hidden, qk_dim, sib_ctx)?;
        let kv_norm_name = format!("{prefix}{SUFFIX_KVA_NORM}");
        let kv_norm = if st.desc(&kv_norm_name).is_some() {
            Some(load_rmsnorm(st.as_ref(), &kv_norm_name, wkv_head_dim, eps)?)
        } else {
            None
        };
        let o_proj = load_o_lora_proj(
            st,
            &prefix,
            num_heads.saturating_mul(wkv_head_dim),
            hidden,
            dsv4,
            (quant_gs, eps),
            context,
        )?;
        let scale = crate::modules::dim_to_f32_checked(qk_dim).powf(-0.5);
        let rope_inv_freqs =
            flm_ops::kernels::rope::compute_rope_inv_freq(rope_dim, rope.theta, &rope.scaling);

        let zero_lin = || QuantLinear::zeros_with_group_size(0, 0, quant_gs);
        let placeholder_mla = MlaAttention::from_spec(
            MlaProjections {
                q_a_proj: zero_lin(),
                q_a_layernorm: RmsNorm::empty_placeholder(eps),
                q_b_proj: zero_lin(),
                kv_a_proj_with_mqa: zero_lin(),
                kv_a_layernorm: RmsNorm::unity(wkv_head_dim),
                kv_b_proj: zero_lin(),
                g_proj: None,
                dense: zero_lin(),
            },
            mla_spec,
            rope.theta,
        );
        return Ok((
            AttentionModule::Mla(placeholder_mla),
            DeepSeekV4AttnLayer::MqaWkv(Box::new(DeepSeekV4MqaWkvWeights {
                q_a_proj: q_down_proj,
                q_a_layernorm,
                q_b_proj: q_up_proj,
                wkv,
                kv_norm,
                num_heads,
                head_dim: wkv_head_dim,
                qk_rope_head_dim: rope_dim,
                scale,
                rope_inv_freqs,
                rope_style: rope.style,
                o_proj,
            })),
        ));
    }

    let kv_lora_rank = mla_spec.kv_lora_rank;
    let nope_dim = mla_spec.qk_nope_head_dim;
    let v_dim = mla_spec.v_head_dim;
    let q_up_out = num_heads.saturating_mul(nope_dim.saturating_add(rope_dim));
    let kv_down_out = kv_lora_rank.saturating_add(rope_dim);
    let kv_up_out = num_heads.saturating_mul(nope_dim.saturating_add(v_dim));
    let dense_in = num_heads.saturating_mul(v_dim);

    let q_down_proj = load_ql(PROJ_Q_A, hidden, q_lora_rank, sib_ctx)?;
    let q_a_layernorm = load_rmsnorm(
        st.as_ref(),
        &format!("{prefix}{SUFFIX_QA_NORM}"),
        q_lora_rank,
        eps,
    )?;
    let q_up_proj = load_ql(PROJ_Q_B, q_lora_rank, q_up_out, context)?;
    let kv_a_proj_with_mqa = load_ql(PROJ_KV_A, hidden, kv_down_out, sib_ctx)?;
    let kv_a_layernorm = load_rmsnorm(
        st.as_ref(),
        &format!("{prefix}{SUFFIX_KVA_NORM}"),
        kv_lora_rank,
        eps,
    )?;
    let kv_b_proj = load_ql(PROJ_KV_B, kv_lora_rank, kv_up_out, context)?;
    let g_proj = if st
        .desc(&format!("{prefix}{PROJ_G}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        Some(load_ql(PROJ_G, hidden, num_heads, sib_ctx)?)
    } else {
        None
    };
    let o_proj = load_o_lora_proj(
        st,
        &prefix,
        dense_in,
        hidden,
        dsv4,
        (quant_gs, eps),
        context,
    )?;

    let mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: q_down_proj,
            q_a_layernorm,
            q_b_proj: q_up_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            g_proj,
            dense: QuantLinear::zeros_with_group_size(dense_in, hidden, quant_gs),
        },
        mla_spec,
        rope.theta,
    )
    .with_rope_spec(rope);
    Ok((
        AttentionModule::Mla(mla),
        DeepSeekV4AttnLayer::MlaLowRankOut {
            o_proj: Box::new(o_proj),
        },
    ))
}
