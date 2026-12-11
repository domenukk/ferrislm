//! `Qwen4-35B-A3B` n-gram `PLE` (`ple_layer_ids`) and sparse Lightning Indexer (`indexer_*`) weight loaders (`Track L207.B`).

use std::sync::Arc;

use flm_common::{AttentionKind, Error, ModelSpec, Result};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    super::tensors::{load_quant_linear_with_context, load_rmsnorm, load_tensor_as_f32},
    maybe_repack_resident_quant_linear,
};
use crate::{
    loader::ActiveLayerMask,
    model::qwen4_ext::{Qwen4IndexerLayer, Qwen4PleLayer},
};

const LAYER_PREFIXES: [&str; 3] = [
    "model.language_model.layers.",
    "model.layers.",
    "language_model.model.layers.",
];

fn resolve_ple_prefix(st: &SafeTensors, l: usize) -> Option<String> {
    for pfx in LAYER_PREFIXES {
        let cand = format!("{pfx}{l}.ple");
        if st.desc(&format!("{cand}.embed.weight")).is_some() {
            return Some(cand);
        }
    }
    None
}

fn resolve_indexer_tensors(st: &SafeTensors, l: usize) -> Option<(String, String, Option<String>)> {
    for pfx in LAYER_PREFIXES {
        let q4 = format!("{pfx}{l}.self_attn.indexer");
        if st.desc(&format!("{q4}.q_proj.weight")).is_some() {
            let weights_base = format!("{q4}.weights_proj");
            let w_opt = st
                .desc(&format!("{weights_base}.weight"))
                .is_some()
                .then_some(weights_base);
            return Some((format!("{q4}.q_proj"), format!("{q4}.k_proj"), w_opt));
        }
        let kolibri_q = format!("{pfx}{l}.self_attn.index_q_proj");
        if st.desc(&format!("{kolibri_q}.weight")).is_some() {
            let kolibri_k = format!("{pfx}{l}.self_attn.index_k_proj");
            let kolibri_w = format!("{pfx}{l}.self_attn.index_weights_proj");
            let w_opt = st
                .desc(&format!("{kolibri_w}.weight"))
                .is_some()
                .then_some(kolibri_w);
            return Some((kolibri_q, kolibri_k, w_opt));
        }
    }
    None
}

/// Load `Qwen4` n-gram `PLE` layers specified by `spec.quirks.qwen4_ple()` across active layers.
///
/// Fails loudly with [`Error::MissingTensor`] if `ple_layer_ids` is configured and required
/// `ple.embed.weight` (or `ple.proj.weight` when `ple_embed_dim != hidden_size`) is missing.
///
/// # Errors
/// Returns [`Error`] when configured `PLE` tensors are missing or mis-shaped.
pub(crate) fn load_qwen4_ple_layers(
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    quant_gs: usize,
    eps: f32,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Vec<Option<Qwen4PleLayer>>> {
    let num_layers = spec.dims.num_hidden_layers;
    let mut out: Vec<Option<Qwen4PleLayer>> = vec![None; num_layers];
    let Some(ple_spec) = spec.quirks.qwen4_ple() else {
        return Ok(out);
    };
    let hidden = spec.dims.hidden_size;
    let ple_dim = ple_spec.ple_embed_dim;

    for &layer_idx in &ple_spec.ple_layer_ids {
        if layer_idx >= num_layers {
            return Err(Error::Config(format!(
                "Qwen4 ple_layer_ids contains out-of-range layer {layer_idx} (num_layers={num_layers})"
            )));
        }
        if !mask.is_layer_active(layer_idx) {
            continue;
        }
        let pfx = resolve_ple_prefix(st.as_ref(), layer_idx).ok_or_else(|| {
            Error::MissingTensor(format!(
                "model.language_model.layers.{layer_idx}.ple.embed.weight"
            ))
        })?;
        let embed_name = format!("{pfx}.embed.weight");
        let embed_desc = st
            .desc(&embed_name)
            .ok_or_else(|| Error::MissingTensor(embed_name.clone()))?;
        let embed = load_tensor_as_f32(st.as_ref(), &embed_name)?;
        let table_size = match embed_desc.shape.as_slice() {
            [rows, cols] if *cols == ple_dim && *rows > 0 => *rows,
            other => {
                return Err(Error::InvalidShape(format!(
                    "Qwen4 PLE '{embed_name}' shape {other:?} incompatible with [table_size, {ple_dim}]"
                )));
            }
        };

        let proj_base = format!("{pfx}.proj");
        let proj = if st.desc(&format!("{proj_base}.weight")).is_some() {
            Some(maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(st, &proj_base, ple_dim, hidden, quant_gs, context)?,
                context,
            )?)
        } else if ple_dim != hidden {
            return Err(Error::MissingTensor(format!("{proj_base}.weight")));
        } else {
            None
        };

        let conv_name = format!("{pfx}.conv.weight");
        let conv_weight = if st.desc(&conv_name).is_some() {
            Some(load_tensor_as_f32(st.as_ref(), &conv_name)?)
        } else {
            None
        };

        let norm_name = format!("{pfx}.norm.weight");
        let norm = if st.desc(&norm_name).is_some() {
            Some(load_rmsnorm(st.as_ref(), &norm_name, hidden, eps)?)
        } else {
            None
        };

        let layer = Qwen4PleLayer {
            table_size,
            ple_embed_dim: ple_dim,
            hidden_size: hidden,
            ngram_size: ple_spec.ngram_size,
            heads_per_ngram: ple_spec.heads_per_ngram,
            conv_kernel_size: ple_spec.ple_conv_kernel_size,
            embed,
            proj,
            conv_weight,
            norm,
        };
        layer.validate()?;
        if let Some(slot) = out.get_mut(layer_idx) {
            *slot = Some(layer);
        }
    }
    Ok(out)
}

/// Load sparse indexer weights (`Qwen4` Lightning Indexer or `Kolibri-1.1` `indexed_attention`)
/// for all active indexed `GQA` layers.
///
/// Fails loudly with [`Error::MissingTensor`] if required indexer projection tensors are absent.
///
/// # Errors
/// Returns [`Error`] when configured indexer tensors are missing or mis-shaped.
pub(crate) fn load_qwen4_indexer_layers(
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Vec<Option<Qwen4IndexerLayer>>> {
    let num_layers = spec.dims.num_hidden_layers;
    let mut out: Vec<Option<Qwen4IndexerLayer>> = vec![None; num_layers];
    let (target_layers, budget, compress_ratio, head_dim, kv_heads, n_heads) =
        if let Some(idx_spec) = spec.quirks.qwen4_indexer() {
            let active_gqa: Vec<usize> = spec
                .layers
                .iter()
                .filter(|plan| {
                    plan.attention == AttentionKind::Gqa
                        && mask.is_layer_active(plan.layer_idx.get())
                })
                .map(|plan| plan.layer_idx.get())
                .collect();
            (
                active_gqa,
                idx_spec.budget,
                idx_spec.compress_ratio,
                idx_spec.head_dim,
                idx_spec.kv_heads,
                idx_spec.n_heads,
            )
        } else if let Some(ia_spec) = spec.quirks.indexed_attention() {
            let active: Vec<usize> = ia_spec
                .indexed_layers
                .iter()
                .copied()
                .filter(|&l| l < num_layers && mask.is_layer_active(l))
                .collect();
            (
                active,
                ia_spec.index_budget,
                ia_spec.compress_ratio.max(1),
                ia_spec.index_head_dim,
                ia_spec.index_kv_heads,
                ia_spec.index_n_heads,
            )
        } else {
            return Ok(out);
        };

    let hidden = spec.dims.hidden_size;
    let q_out = n_heads.saturating_mul(head_dim);
    let k_out = kv_heads.saturating_mul(head_dim);
    let total_indexed_layers = target_layers.len();

    for (indexer_ordinal, layer_idx) in target_layers.into_iter().enumerate() {
        let (q_base, k_base, w_base_opt) = resolve_indexer_tensors(st.as_ref(), layer_idx)
            .ok_or_else(|| {
                Error::MissingTensor(format!(
                    "model.layers.{layer_idx}.self_attn.index_q_proj.weight"
                ))
            })?;
        let q_proj = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(st, &q_base, hidden, q_out, quant_gs, context)?,
            context,
        )?;
        let k_proj = maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(st, &k_base, hidden, k_out, quant_gs, context)?,
            context,
        )?;
        let weights_proj = match w_base_opt {
            Some(weights_base) => Some(maybe_repack_resident_quant_linear(
                load_quant_linear_with_context(
                    st,
                    &weights_base,
                    hidden,
                    n_heads,
                    quant_gs,
                    context,
                )?,
                context,
            )?),
            None => None,
        };
        if let Some(slot) = out.get_mut(layer_idx) {
            *slot = Some(Qwen4IndexerLayer {
                budget,
                compress_ratio,
                head_dim,
                kv_heads,
                n_heads,
                indexer_ordinal,
                total_indexed_layers,
                q_proj,
                k_proj,
                weights_proj,
            });
        }
    }
    Ok(out)
}
