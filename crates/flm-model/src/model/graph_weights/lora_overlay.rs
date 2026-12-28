//! Zero-copy `GraphWeights` overlays sharing immutable base device buffers while uploading only
//! active low-rank [`DeviceLoraWeights`] tensors (`L179.A`).

use std::sync::Arc;

use flm_common::LayerIdx;
use gpu_compute::ComputeDevice;

use super::{
    AttentionWeights, DenseWeights, DeviceLoraWeights, ExpertResidency, GqaWeights, GraphWeights,
    KdaWeights, LayerWeights, MlaWeights, MlpWeights,
    attention::{upload_dequantised, upload_kda_lora},
    types::{TensorRole, WeightRef},
};
use crate::{
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{dense_mlp::DenseMlp, gqa::GqaAttention, kda::KdaAttention, mla::MlaAttention},
};

const ERR_LAYER_COUNT_MISMATCH: &str =
    "GraphWeights::upload_lora_overlay layer count disagrees with base GraphWeights";
const ERR_ATTN_KIND_MISMATCH: &str =
    "GraphWeights::upload_lora_overlay attention variant disagrees with base GraphWeights";
const ERR_MLP_KIND_MISMATCH: &str =
    "GraphWeights::upload_lora_overlay MLP variant disagrees with base GraphWeights";

fn overlay_gqa(
    ctx: &dyn ComputeDevice,
    base: &GqaWeights,
    gqa: &GqaAttention,
    idx: LayerIdx,
) -> flm_common::Result<GqaWeights> {
    let q_lora = gqa
        .q_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::GqaQProj)))
        .transpose()?;
    let k_lora = gqa
        .k_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::GqaKProj)))
        .transpose()?;
    let v_lora = gqa
        .v_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::GqaVProj)))
        .transpose()?;
    let o_lora = gqa
        .o_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::GqaOProj)))
        .transpose()?;

    Ok(GqaWeights {
        q: base.q.clone(),
        k: base.k.clone(),
        v: base.v.clone(),
        qkv: base.qkv.clone(),
        o: base.o.clone(),
        q_norm: base.q_norm.clone(),
        k_norm: base.k_norm.clone(),
        o_bias: base.o_bias.clone(),
        attn_sinks: base.attn_sinks.clone(),
        q_lora,
        k_lora,
        v_lora,
        o_lora,
    })
}

fn overlay_kda(
    ctx: &dyn ComputeDevice,
    base: &KdaWeights,
    kda: &KdaAttention,
    idx: LayerIdx,
) -> flm_common::Result<KdaWeights> {
    let loras = upload_kda_lora(ctx, kda, idx)?;
    let has_in_proj_lora = kda.has_active_lora()
        || loras.0.is_some()
        || loras.1.is_some()
        || loras.2.is_some()
        || loras.3.is_some()
        || loras.4.is_some()
        || loras.5.is_some();
    let (in_proj, in_proj_compact_f) = if has_in_proj_lora {
        (None, false)
    } else {
        (base.in_proj.clone(), base.in_proj_compact_f)
    };

    Ok(KdaWeights {
        q: base.q.clone(),
        k: base.k.clone(),
        v: base.v.clone(),
        f: base.f.clone(),
        b: base.b.clone(),
        g: base.g.clone(),
        in_proj,
        in_proj_compact_f,
        o: base.o.clone(),
        q_conv: base.q_conv.clone(),
        k_conv: base.k_conv.clone(),
        v_conv: base.v_conv.clone(),
        a_log: base.a_log.clone(),
        dt_bias: base.dt_bias.clone(),
        o_norm: base.o_norm.clone(),
        q_lora: loras.0,
        k_lora: loras.1,
        v_lora: loras.2,
        f_lora: loras.3,
        b_lora: loras.4,
        g_lora: loras.5,
        o_lora: loras.6,
    })
}

fn overlay_mla(
    ctx: &dyn ComputeDevice,
    base: &MlaWeights,
    mla: &MlaAttention,
    idx: LayerIdx,
) -> flm_common::Result<MlaWeights> {
    let q_up_ref = WeightRef::layer(idx, TensorRole::MlaQbProj);
    let kv_up_ref = WeightRef::layer(idx, TensorRole::MlaKvBProj);
    let g_ref = WeightRef::layer(idx, TensorRole::MlaGProj);
    let dense_ref = WeightRef::layer(idx, TensorRole::MlaDense);

    let q_b_lora = mla
        .q_b_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, q_up_ref))
        .transpose()?;
    let g_lora = mla
        .g_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, g_ref))
        .transpose()?;
    let dense_lora = mla
        .dense_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, dense_ref))
        .transpose()?;

    let any_mla_lora = mla.has_active_lora()
        || mla.g_lora.is_some()
        || q_b_lora.is_some()
        || g_lora.is_some()
        || dense_lora.is_some();
    let (q_kv_a, q_kv_includes_g) = if any_mla_lora {
        (None, false)
    } else {
        (base.q_kv_a.clone(), base.q_kv_includes_g)
    };
    let (kv_b_dense, kv_b) = if mla.kv_b_lora.is_some() {
        let dense = upload_dequantised(ctx, &mla.kv_b_proj, mla.kv_b_lora.as_ref(), kv_up_ref)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(dense.size_bytes());
        (
            super::attention::LazyMlaKvBDense::eager(dense, kv_up_ref),
            None,
        )
    } else {
        (base.kv_b_dense.clone(), base.kv_b.clone())
    };

    Ok(MlaWeights {
        q_a: base.q_a.clone(),
        q_a_norm: base.q_a_norm.clone(),
        q_a_norm_gate: base.q_a_norm_gate.clone(),
        q_b: base.q_b.clone(),
        kv_a: base.kv_a.clone(),
        kv_a_norm: base.kv_a_norm.clone(),
        kv_a_norm_gate: base.kv_a_norm_gate.clone(),
        kv_b_dense,
        kv_b,
        q_kv_a,
        q_kv_includes_g,
        g: base.g.clone(),
        dense: base.dense.clone(),
        dsa: base.dsa.clone(),
        q_b_lora,
        g_lora,
        dense_lora,
        custom_kernels: base.custom_kernels.clone(),
    })
}

fn overlay_dense(
    ctx: &dyn ComputeDevice,
    base: &DenseWeights,
    dense: &DenseMlp,
    idx: LayerIdx,
) -> flm_common::Result<DenseWeights> {
    let gate_lora = dense
        .gate_lora
        .as_ref()
        .map(|l| {
            DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::DenseGateProj))
        })
        .transpose()?;
    let up_lora = dense
        .up_lora
        .as_ref()
        .map(|l| DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::DenseUpProj)))
        .transpose()?;
    let down_lora = dense
        .down_lora
        .as_ref()
        .map(|l| {
            DeviceLoraWeights::upload(ctx, l, WeightRef::layer(idx, TensorRole::DenseDownProj))
        })
        .transpose()?;

    Ok(DenseWeights {
        gate: base.gate.clone(),
        up: base.up.clone(),
        gate_up: base.gate_up.clone(),
        down: base.down.clone(),
        gate_lora,
        up_lora,
        down_lora,
    })
}

fn overlay_layer(
    ctx: &dyn ComputeDevice,
    base: &LayerWeights,
    layer: &DecoderLayer,
) -> flm_common::Result<LayerWeights> {
    let idx = layer.layer_idx;
    let attention = match (&base.attention, &layer.attention) {
        (AttentionWeights::Gqa(bg), AttentionModule::Gqa(gqa)) => {
            AttentionWeights::Gqa(Box::new(overlay_gqa(ctx, bg, gqa, idx)?))
        }
        (AttentionWeights::Kda(bk), AttentionModule::Kda(kda)) => {
            AttentionWeights::Kda(Box::new(overlay_kda(ctx, bk, kda, idx)?))
        }
        (AttentionWeights::Mla(bm), AttentionModule::Mla(mla)) => {
            AttentionWeights::Mla(Box::new(overlay_mla(ctx, bm, mla, idx)?))
        }
        _ => {
            return Err(flm_common::Error::Config(format!(
                "layer {}: {ERR_ATTN_KIND_MISMATCH}",
                idx.get()
            )));
        }
    };
    let mlp = match (&base.mlp, &layer.mlp) {
        (MlpWeights::Dense(bd), MlpModule::Dense(dense)) => {
            MlpWeights::Dense(Box::new(overlay_dense(ctx, bd, dense, idx)?))
        }
        (MlpWeights::Moe(bm), MlpModule::Moe(_)) => MlpWeights::Moe(Box::new((**bm).clone())),
        _ => {
            return Err(flm_common::Error::Config(format!(
                "layer {}: {ERR_MLP_KIND_MISMATCH}",
                idx.get()
            )));
        }
    };
    Ok(LayerWeights {
        input_norm: base.input_norm.clone(),
        input_norm_gate: base.input_norm_gate.clone(),
        post_self_attn_norm: base.post_self_attn_norm.clone(),
        post_self_attn_norm_gate: base.post_self_attn_norm_gate.clone(),
        post_attention_norm: base.post_attention_norm.clone(),
        post_attention_norm_gate: base.post_attention_norm_gate.clone(),
        post_feedforward_norm: base.post_feedforward_norm.clone(),
        post_feedforward_norm_gate: base.post_feedforward_norm_gate.clone(),
        attention,
        mlp,
    })
}

fn strip_layer_loras(layer: &DecoderLayer) -> DecoderLayer {
    let mut clean = layer.clone();
    match &mut clean.attention {
        AttentionModule::Gqa(gqa) => {
            gqa.q_lora = None;
            gqa.k_lora = None;
            gqa.v_lora = None;
            gqa.o_lora = None;
        }
        AttentionModule::Kda(kda) => {
            kda.q_lora = None;
            kda.k_lora = None;
            kda.v_lora = None;
            kda.f_lora = None;
            kda.b_lora = None;
            kda.g_lora = None;
            kda.o_lora = None;
        }
        AttentionModule::Mla(mla) => {
            mla.q_b_lora = None;
            mla.kv_b_lora = None;
            mla.g_lora = None;
            mla.dense_lora = None;
        }
        AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
    }
    match &mut clean.mlp {
        MlpModule::Dense(dense) => {
            dense.gate_lora = None;
            dense.up_lora = None;
            dense.down_lora = None;
        }
        MlpModule::Moe(moe) => {
            moe.shared_gate_lora = None;
            moe.shared_up_lora = None;
            moe.shared_down_lora = None;
            moe.paged_lora_bank = None;
        }
    }
    clean
}

impl GraphWeights {
    /// Build a zero-copy [`GraphWeights`] overlay sharing 100% of immutable base projection, norm,
    /// embedding, `MoE`, and Gemma-4 [`gpu_compute::TypedBuffer`] handles from `base` via `Arc`,
    /// while uploading strictly the low-rank [`DeviceLoraWeights`] active on `model` (`L179.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `model`'s topology differs from `base` or uploading a
    /// low-rank `LoRA` tensor fails.
    pub fn upload_lora_overlay(base: &Self, model: &Model) -> flm_common::Result<Self> {
        if base.layers.len() != model.layers.len() {
            return Err(flm_common::Error::Config(format!(
                "{ERR_LAYER_COUNT_MISMATCH}: base={}, model={}",
                base.layers.len(),
                model.layers.len()
            )));
        }
        let ctx = model.context.as_ref();
        let mut layers = Vec::with_capacity(model.layers.len());
        for (idx, (base_slot, layer)) in base.layers.iter().zip(model.layers.iter()).enumerate() {
            let owns_weights = layer.is_active() && model.weight_layer(idx) == idx;
            match (base_slot, owns_weights) {
                (Some(base_lw), true) => {
                    layers.push(Some(overlay_layer(ctx, base_lw, layer)?));
                }
                (None, false) => layers.push(None),
                _ => {
                    return Err(flm_common::Error::Config(format!(
                        "layer {}: active mask disagrees with base GraphWeights",
                        layer.layer_idx.get()
                    )));
                }
            }
        }
        let lm_head_lora = model
            .lm_head_lora
            .as_ref()
            .map(|lora| DeviceLoraWeights::upload(ctx, lora, WeightRef::model(TensorRole::LmHead)))
            .transpose()?;

        Ok(Self {
            layers,
            stack_loop: base.stack_loop.clone(),
            final_norm: base.final_norm.clone(),
            final_norm_gate: base.final_norm_gate.clone(),
            lm_head: base.lm_head.clone(),
            lm_head_lora,
            word_embeddings: base.word_embeddings.clone(),
            zero_index: base.zero_index.clone(),
            dummy_clip_counter: base.dummy_clip_counter.clone(),
            gemma4: base.gemma4.as_ref().map(Arc::clone),
            embedding_multiplier: model.embedding_multiplier(),
            embedding_norm: base.embedding_norm.clone(),
            residual_multiplier: model.residual_multiplier(),
            logit_scale: model.logit_scale(),
            final_logit_softcapping: model.final_logit_softcapping,
        })
    }

    /// Upload pure base [`GraphWeights`] (all `LoRA` slots cleared) for `model` so an uninitialized
    /// base model `OnceLock` can be populated once and shared across the base model and every
    /// cached `LoRA` overlay without duplicating base VRAM buffers (`L179.A`).
    pub(crate) fn upload_base_stripped(
        model: &Model,
        residency: ExpertResidency,
    ) -> flm_common::Result<Self> {
        let stripped_layers: Vec<DecoderLayer> =
            model.layers.iter().map(strip_layer_loras).collect();
        let mut clean = Model::new(
            Arc::clone(&model.context),
            model.config.clone(),
            model.plans.clone(),
            model.word_embeddings.clone(),
            stripped_layers,
            model.norm.clone(),
            model.lm_head.clone(),
        )
        .with_spec(model.spec().clone());
        clean.expert_store.clone_from(&model.expert_store);
        clean.gemma4_ext.clone_from(&model.gemma4_ext);
        clean.final_logit_softcapping = model.final_logit_softcapping;
        Self::upload_with_residency(&clean, residency)
    }
}
