//! Post-upload host RAM reclamation for GPU-resident `RepackedTiles::{Affine8, AffineBits}` and
//! materialized `MLA` `kv_b_proj` weights (`L201`, `-2.55 GiB` `RssAnon` on `GigaChat4-37B-A4B`).

use std::sync::Arc;

use super::{
    AttentionModule, MlpModule, Model,
    graph_weights::{AttentionWeights, GraphWeights, MlpWeights},
};
use crate::modules::linear::{KquantRawMat, KquantWords, QuantBuffer, QuantLinear, RepackedTiles};

fn evict_uploaded_non_affine4_linear(lin: &mut QuantLinear) -> usize {
    let before = lin.resident_weight_bytes();
    let replacement = match lin.repacked_tile_4x8() {
        Some(RepackedTiles::Kquant(mat)) => {
            if mat.raw_byte_len == 0 && mat.w_q.is_empty() {
                return 0;
            }
            if let KquantWords::Mapped {
                store, tensor_name, ..
            } = &mat.w_q
                && let Err(err) = store.advise_tensor_dontneed(tensor_name)
            {
                tracing::debug!(
                    tensor = %tensor_name,
                    error = %err,
                    "Kquant DontNeed advice skipped during host trim"
                );
            }
            Some(RepackedTiles::Kquant(KquantRawMat {
                ggml_type: mat.ggml_type,
                scheme: mat.scheme,
                raw_byte_len: 0,
                w_q: KquantWords::Owned {
                    words: Arc::from([]),
                },
                out_features: mat.out_features,
                in_features: mat.in_features,
            }))
        }
        Some(RepackedTiles::Affine8(mat)) => {
            if mat.w_q.is_empty() && mat.scales.is_empty() && mat.biases.is_empty() {
                return 0;
            }
            Some(RepackedTiles::Affine8(flm_quant::Affine8QuantizedMat {
                w_q: Vec::new(),
                scales: Vec::new(),
                biases: Vec::new(),
                scales_f16: Vec::new(),
                biases_f16: Vec::new(),
                out_features: mat.out_features,
                in_features: mat.in_features,
                group_size: mat.group_size,
            }))
        }
        Some(RepackedTiles::AffineBits(mat)) => {
            if mat.w_q.is_empty() && mat.scales_f16.is_empty() && mat.biases_f16.is_empty() {
                return 0;
            }
            Some(RepackedTiles::AffineBits(
                flm_quant::AffineBitsQuantizedMat {
                    bits: mat.bits,
                    out_features: mat.out_features,
                    in_features: mat.in_features,
                    group_size: mat.group_size,
                    w_q: Vec::new(),
                    scales_f16: Vec::new(),
                    biases_f16: Vec::new(),
                    scales_are_bf16: mat.scales_are_bf16,
                },
            ))
        }
        Some(RepackedTiles::Mxfp4(mat)) => {
            if mat.is_empty() {
                return 0;
            }
            mat.advise_dontneed();
            Some(RepackedTiles::Mxfp4(
                crate::modules::linear::Mxfp4Tile::Owned(flm_quant::Mxfp4QuantizedMat {
                    w_q: Vec::new(),
                    scales_e8m0: Vec::new(),
                    out_features: mat.out_features(),
                    in_features: mat.in_features(),
                }),
            ))
        }
        _ => None,
    };
    if let Some(empty_meta_tile) = replacement {
        let dev_ctx = lin.repacked_compute_device();
        let dev_weights = lin.device_weights.take();
        *lin = match (dev_ctx, dev_weights) {
            (Some(dev), Some(dw)) => {
                QuantLinear::from_repacked_tiles_with_device(empty_meta_tile, &dev, dw)
            }
            (_, dw) => {
                let mut rebuilt = QuantLinear::from_repacked_tiles(empty_meta_tile);
                rebuilt.device_weights = dw;
                rebuilt
            }
        };
        return before.saturating_sub(lin.resident_weight_bytes());
    }
    0
}

fn evict_materialized_kv_b_linear(lin: &mut QuantLinear) -> usize {
    let non_a4 = evict_uploaded_non_affine4_linear(lin);
    if non_a4 > 0 {
        return non_a4;
    }
    let before = lin.resident_weight_bytes();
    if before == 0 {
        return 0;
    }
    let w_len = lin.w_q.len();
    let s_len = lin.scales.len();
    let b_len = lin.biases.len();
    lin.w_q = QuantBuffer::DeviceUploaded { len: w_len };
    lin.scales = QuantBuffer::DeviceUploaded { len: s_len };
    lin.biases = QuantBuffer::DeviceUploaded { len: b_len };
    before.saturating_sub(lin.resident_weight_bytes())
}

fn trim_uploaded_layer(
    layer: &mut super::DecoderLayer,
    lw: &super::graph_weights::LayerWeights,
) -> usize {
    let mut freed = 0usize;
    match (&mut layer.attention, &lw.attention) {
        (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(_)) => {
            for p in [
                &mut gqa.q_proj,
                &mut gqa.k_proj,
                &mut gqa.v_proj,
                &mut gqa.o_proj,
            ] {
                freed = freed.saturating_add(evict_uploaded_non_affine4_linear(p));
            }
        }
        (AttentionModule::Kda(kda), AttentionWeights::Kda(_)) => {
            for p in [
                &mut kda.q_proj,
                &mut kda.k_proj,
                &mut kda.v_proj,
                &mut kda.f_proj,
                &mut kda.b_proj,
                &mut kda.g_proj,
                &mut kda.o_proj,
            ] {
                freed = freed.saturating_add(evict_uploaded_non_affine4_linear(p));
            }
        }
        (AttentionModule::Mla(mla), AttentionWeights::Mla(mw)) => {
            for p in [
                &mut mla.q_a_proj,
                &mut mla.q_b_proj,
                &mut mla.kv_a_proj_with_mqa,
                &mut mla.dense,
            ] {
                freed = freed.saturating_add(evict_uploaded_non_affine4_linear(p));
            }
            if let Some(ref mut g_proj) = mla.g_proj {
                freed = freed.saturating_add(evict_uploaded_non_affine4_linear(g_proj));
            }
            if mw.kv_b.is_some() || mw.kv_b_dense.is_materialized() {
                freed = freed.saturating_add(evict_materialized_kv_b_linear(&mut mla.kv_b_proj));
            }
            if mw.dsa.is_some()
                && let Some(ref mut idx) = mla.dsa_indexer
            {
                for p in [&mut idx.wq_b, &mut idx.wk, &mut idx.weights_proj] {
                    freed = freed.saturating_add(evict_uploaded_non_affine4_linear(p));
                }
            }
        }
        _ => {}
    }
    match (&mut layer.mlp, &lw.mlp) {
        (MlpModule::Dense(dense), MlpWeights::Dense(_)) => {
            freed = freed.saturating_add(evict_uploaded_non_affine4_linear(&mut dense.gate_proj));
            freed = freed.saturating_add(evict_uploaded_non_affine4_linear(&mut dense.up_proj));
            freed = freed.saturating_add(evict_uploaded_non_affine4_linear(&mut dense.down_proj));
        }
        (MlpModule::Moe(moe), MlpWeights::Moe(mw)) => {
            freed =
                freed.saturating_add(evict_uploaded_non_affine4_linear(&mut moe.shared_gate_proj));
            freed =
                freed.saturating_add(evict_uploaded_non_affine4_linear(&mut moe.shared_up_proj));
            freed =
                freed.saturating_add(evict_uploaded_non_affine4_linear(&mut moe.shared_down_proj));
            if mw.experts_gate.w_q.len() > 1 {
                for exp in &mut moe.experts {
                    freed =
                        freed.saturating_add(evict_uploaded_non_affine4_linear(&mut exp.gate_proj));
                    freed =
                        freed.saturating_add(evict_uploaded_non_affine4_linear(&mut exp.up_proj));
                    freed =
                        freed.saturating_add(evict_uploaded_non_affine4_linear(&mut exp.down_proj));
                }
            }
        }
        _ => {}
    }
    freed
}

impl Model {
    /// Frees duplicate host-RAM `RepackedTiles::{Affine8, AffineBits}` and materialized `MLA`
    /// `kv_b_proj` copies across every layer already uploaded into [`Self::cached_graph_weights`],
    /// preserving `word_embeddings` for CPU token gather and non-GPU `lm_head` (`L201`).
    ///
    /// Preserves quantization scheme and shape metadata (`is_non_affine4()`, `model_has_affine_bits_weights`)
    /// so GPU decode, prefill, and replay continue with zero change while reclaiming up to `2.55 GiB`
    /// of `RssAnon` across desktop and mobile worker shards.
    pub fn trim_gpu_uploaded_repacked_host_copies(&mut self) -> usize {
        if crate::modules::linear::is_cpu_reference_device(self.context.as_ref()) {
            return 0;
        }
        let Some(gw): Option<Arc<GraphWeights>> = self.cached_graph_weights.get().cloned() else {
            return 0;
        };
        if self.gemma4_ext.is_some() && gw.gemma4().is_none() {
            tracing::debug!(
                "skipping host trim for Gemma-4 model without uploaded GraphWeights::gemma4()"
            );
            return 0;
        }
        let mut freed = 0usize;
        // Native in-model MTP blocks (`mtp_layers`) execute CPU draft projections against
        // `self.lm_head` (`forward_quant_linear_prefix_rows`), and sharded Gemma-4 heads may
        // fall back to CPU `lm_head` when `with_cpu_only()` or an oversized `Kquant` `lm_head`
        // exceeds `max_storage_buffer_range`, so retain host `lm_head` whenever `mtp_layers` is
        // non-empty or `gemma4_ext` is set.
        if gw.lm_head().w_q.len() > 1 && self.mtp_layers.is_empty() && self.gemma4_ext.is_none() {
            freed = freed.saturating_add(evict_uploaded_non_affine4_linear(&mut self.lm_head));
        }
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            if !layer.is_active() {
                continue;
            }
            match gw.layer(flm_common::LayerIdx::new(idx)) {
                Ok(lw) => {
                    freed = freed.saturating_add(trim_uploaded_layer(layer, lw));
                }
                Err(err) => {
                    tracing::debug!(layer = idx, error = %err, "skipping host trim for unuploaded layer");
                }
            }
        }
        // Trim GPU-uploaded per-layer Gemma-4 PLE gate/projection host copies while keeping
        // `ext.per_layer_embed` (`embed_tokens_per_layer` + `per_layer_model_projection`) resident
        // on the head node for CPU/aux PLE slicing (`L203.G`).
        if let (Some(ext_arc), Some(gw_gemma4)) = (self.gemma4_ext.as_mut(), gw.gemma4()) {
            let ext = Arc::make_mut(ext_arc);
            for (idx, (layer, layer_ext)) in
                self.layers.iter().zip(ext.layers.iter_mut()).enumerate()
            {
                if !layer.is_active() {
                    continue;
                }
                if let Some(gle) = gw_gemma4.layers.get(idx).and_then(Option::as_ref) {
                    if gle.per_layer_input_gate.is_some()
                        && let Some(ref mut gate) = layer_ext.per_layer_input_gate
                    {
                        freed = freed.saturating_add(evict_uploaded_non_affine4_linear(gate));
                    }
                    if gle.per_layer_projection.is_some()
                        && let Some(ref mut proj) = layer_ext.per_layer_projection
                    {
                        freed = freed.saturating_add(evict_uploaded_non_affine4_linear(proj));
                    }
                }
            }
        }
        if freed > 0 {
            tracing::debug!(
                freed_bytes = freed,
                "trimmed duplicate host RepackedTiles copies after GPU GraphWeights upload"
            );
        }
        freed
    }
}
