//! Device synchronization, truncation, restoration, and MoE routing helpers on [`super::state::ModelState`].

use std::{mem::size_of, sync::Arc};

use gpu_compute::ComputeDevice;

use super::state::{LayerState, ModelState};

impl ModelState {
    /// Allocate device memory for all layer states across the model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails on any layer.
    pub fn allocate_device(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        for layer in &mut self.layers {
            layer.allocate_device(context, max_seq_len)?;
        }
        Ok(())
    }

    /// Ensure all layer device KV caches can hold at least `required_seq_len` tokens (up to `max_context_len`),
    /// growing geometrically on demand while preserving `active_seq_len` cached tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or synchronization fails on any layer.
    pub fn ensure_device_capacity(
        &mut self,
        context: &dyn ComputeDevice,
        required_seq_len: usize,
        active_seq_len: usize,
        max_context_len: usize,
    ) -> flm_common::Result<()> {
        for layer in &mut self.layers {
            layer.ensure_device_capacity(
                context,
                required_seq_len,
                active_seq_len,
                max_context_len,
            )?;
        }
        Ok(())
    }

    /// Return the minimum allocated GPU KV cache capacity (`max_seq_len`) across all GQA/MLA layers.
    #[must_use]
    pub fn device_kv_capacity(&self) -> Option<usize> {
        self.layers
            .iter()
            .filter_map(LayerState::device_kv_capacity)
            .min()
    }

    /// Allocate device tensors for all layer states across the model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails on any layer.
    pub fn allocate_device_tensor(
        &mut self,
        context: &Arc<dyn ComputeDevice>,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        for layer in &mut self.layers {
            layer.allocate_device_tensor(context, max_seq_len)?;
        }
        Ok(())
    }

    /// Synchronize all layer host states to device buffers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any layer buffer write fails.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        for layer in &self.layers {
            layer.sync_to_device()?;
        }
        Ok(())
    }

    /// Synchronize all layer device buffers back to host state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any layer buffer read fails.
    pub fn sync_from_device(&mut self, seq_len: usize) -> flm_common::Result<()> {
        self.sync_layers_batched(Some(seq_len))
    }

    /// Synchronize every layer from the device, each attention cache by its OWN cached token count
    /// (the session `step` differs from the cache length for position-compressed prompts).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any layer buffer read fails.
    pub fn sync_from_device_by_cache_len(&mut self) -> flm_common::Result<()> {
        self.sync_layers_batched(None)
    }

    fn sync_layers_batched(&mut self, explicit_seq_len: Option<usize>) -> flm_common::Result<()> {
        use gpu_compute::Binding as _;

        let mut gqa_v_offsets = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            let mut v_off = 0usize;
            match layer {
                LayerState::Gqa(cache) => {
                    let seq_len = explicit_seq_len.unwrap_or_else(|| cache.len());
                    if cache.is_paged_only() {
                        cache.sync_from_device(seq_len)?;
                    } else if cache.device_buffer.is_some() {
                        let is_ring = matches!(
                            cache.effective_layout(cache.max_seq_len),
                            crate::modules::gqa::KvLayout::Ring { window, .. } if window > 0
                        );
                        let read_tokens = if is_ring {
                            seq_len.min(cache.max_seq_len)
                        } else if seq_len > cache.max_seq_len {
                            return Err(flm_common::Error::InvalidShape(format!(
                                "GqaKvCache::sync_from_device seq_len ({seq_len}) exceeds max_seq_len ({})",
                                cache.max_seq_len
                            )));
                        } else {
                            seq_len
                        };
                        let count = cache.words_for_tokens(read_tokens);
                        if count > 0 {
                            v_off = cache.words_for_tokens(cache.max_seq_len);
                            cache.k.resize(count, 0.0);
                            cache.v.resize(count, 0.0);
                            cache.len = seq_len;
                        } else {
                            cache.k.clear();
                            cache.v.clear();
                            cache.len = 0;
                        }
                    }
                }
                LayerState::Mla(cache) => {
                    let count = explicit_seq_len.unwrap_or(cache.entries.len());
                    cache.sync_from_device(count)?;
                }
                LayerState::Mamba2(mamba) => {
                    mamba.sync_from_device()?;
                }
                LayerState::Rwkv7(rwkv) => {
                    rwkv.sync_from_device()?;
                }
                LayerState::Kda { .. } => {}
            }
            gqa_v_offsets.push(v_off);
        }

        let mut reads: Vec<(&dyn gpu_compute::DeviceBuffer, u64, &mut [u8])> =
            Vec::with_capacity(self.layers.len() * 4);
        for (layer, &v_off) in self.layers.iter_mut().zip(&gqa_v_offsets) {
            match layer {
                LayerState::Gqa(cache) => {
                    if let Some(ref buf) = cache.device_buffer
                        && !cache.k.is_empty()
                    {
                        let base_off = buf.offset_bytes();
                        let v_byte_off = base_off.saturating_add((v_off * size_of::<f32>()) as u64);
                        reads.push((
                            buf.buffer(),
                            base_off,
                            bytemuck::cast_slice_mut(&mut cache.k),
                        ));
                        reads.push((
                            buf.buffer(),
                            v_byte_off,
                            bytemuck::cast_slice_mut(&mut cache.v),
                        ));
                    }
                }
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    for conv in [conv_q, conv_k, conv_v] {
                        if let Some(ref buf) = conv.device_buffer
                            && !conv.buffer.is_empty()
                        {
                            reads.push((
                                buf.buffer(),
                                buf.offset_bytes(),
                                bytemuck::cast_slice_mut(&mut conv.buffer),
                            ));
                        }
                    }
                    if let Some(ref buf) = ssm.device_state
                        && !ssm.state.is_empty()
                    {
                        reads.push((
                            buf.buffer(),
                            buf.offset_bytes(),
                            bytemuck::cast_slice_mut(&mut ssm.state),
                        ));
                    }
                }
                LayerState::Mla(_) | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }

        if !reads.is_empty() {
            gpu_compute::read_many_bytes(&mut reads)
                .map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
        }
        Ok(())
    }

    /// Cached token count of every attention layer, in layer order (`None` for recurrent layers).
    #[must_use]
    pub fn attention_cache_lens(&self) -> Vec<Option<usize>> {
        self.layers
            .iter()
            .map(|layer| match layer {
                LayerState::Gqa(cache) => Some(cache.len()),
                LayerState::Mla(cache) => Some(cache.entries.len()),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => None,
            })
            .collect()
    }

    /// Roll attention caches back to lengths captured by [`Self::attention_cache_lens`]
    /// (recurrent layers cannot be rolled back and are left as they are).
    pub fn truncate_attention_caches(&mut self, lens: &[Option<usize>]) {
        for (layer, len) in self.layers.iter_mut().zip(lens) {
            match (layer, len) {
                (LayerState::Gqa(cache), Some(len)) => cache.truncate_tokens(*len),
                (LayerState::Mla(cache), Some(len)) => cache.truncate_tokens(*len),
                _ => {}
            }
        }
        if lens.iter().all(|l| l.is_none_or(|n| n == 0)) {
            self.ple_tok.clear();
            self.qwen4_ple_conv_histories.clear();
        }
    }

    /// Release all per-layer device buffers and tensors while preserving host state.
    pub fn detach_device(&mut self) {
        for layer in &mut self.layers {
            layer.detach_device();
        }
    }

    /// Return whether any layer state currently holds an allocated device buffer or tensor.
    #[must_use]
    pub fn has_device_allocation(&self) -> bool {
        self.layers.iter().any(LayerState::has_device_allocation)
    }

    /// Copy host-side state buffers from `snapshot` into `self` while preserving any
    /// device buffer allocations currently held by `self`.
    pub fn restore_host_from(&mut self, snapshot: &Self) {
        if self.layers.len() == snapshot.layers.len() {
            for (dst, src) in self.layers.iter_mut().zip(&snapshot.layers) {
                dst.restore_host_from(src);
            }
        } else {
            self.layers = snapshot
                .layers
                .iter()
                .map(|l| {
                    let mut c = l.clone();
                    c.detach_device();
                    c
                })
                .collect();
        }
        self.kv_precision = snapshot.kv_precision;
        self.prev_topk.clone_from(&snapshot.prev_topk);
        self.h.clone_from(&snapshot.h);
        self.h_norm.clone_from(&snapshot.h_norm);
        self.h_attn.clone_from(&snapshot.h_attn);
        self.m_in.clone_from(&snapshot.m_in);
        self.h_mlp.clone_from(&snapshot.h_mlp);
        self.last_hidden.clone_from(&snapshot.last_hidden);
        self.final_normed.clone_from(&snapshot.final_normed);
        self.ple_tok.clone_from(&snapshot.ple_tok);
        self.ple_proj.clone_from(&snapshot.ple_proj);
        self.ple_gate.clone_from(&snapshot.ple_gate);
        self.qwen4_ple_conv_histories
            .clone_from(&snapshot.qwen4_ple_conv_histories);
    }

    /// Release host-side CPU shadow allocations (`Vec<f32>`) for all layers that
    /// currently hold active GPU device buffers, reclaiming anonymous heap RAM
    /// (`AnonPages`) while GPU execution is active.
    pub fn release_host_shadow(&mut self) {
        for layer in &mut self.layers {
            layer.release_host_shadow();
        }
    }

    /// Returns `true` when any layer holds device-resident KV tokens whose host shadow
    /// vectors are currently empty (`release_host_shadow` or GPU-only `advance`), requiring
    /// `sync_from_device` before host export, `CoW` fork, or checkpoint restore.
    #[must_use]
    pub fn needs_device_readback(&self) -> bool {
        self.layers.iter().any(|layer| match layer {
            LayerState::Gqa(c) => {
                c.has_device_allocation() && c.len > 0 && (c.k.is_empty() || c.v.is_empty())
            }
            LayerState::Mla(c) => c.has_unbacked_device_tokens(c.len()),
            LayerState::Mamba2(m) => m.has_device_allocation(),
            LayerState::Rwkv7(r) => r.has_device_allocation(),
            LayerState::Kda { .. } => false,
        })
    }
}

/// Record the last token's post-attention `m_in` slice into `layer_m_in[layer_idx]` and update
/// `prev_topk[layer_idx]` / `prev_prev_topk[layer_idx]` in-place without heap reallocations.
pub fn record_cpu_layer_moe_routing(
    mlp: &crate::model::MlpModule,
    layer_idx: usize,
    m_in_batch: &[f32],
    (num_tokens, hidden_dim): (usize, usize),
    (layer_m_in, topk_recycle_pool): (&mut Vec<Vec<f32>>, &mut Vec<Vec<usize>>),
    prev_topk: &mut Vec<Option<Vec<usize>>>,
    prev_prev_topk: &mut Vec<Option<Vec<usize>>>,
) {
    match mlp {
        crate::model::MlpModule::Dense(_) => {
            if let Some(slot) = prev_topk.get_mut(layer_idx)
                && let Some(mut v) = slot.take()
            {
                v.clear();
                topk_recycle_pool.push(v);
            }
        }
        crate::model::MlpModule::Moe(moe) => {
            let last_start = num_tokens.saturating_sub(1).saturating_mul(hidden_dim);
            let Some(last_m_in) = m_in_batch.get(last_start..last_start.saturating_add(hidden_dim))
            else {
                return;
            };
            if layer_m_in.len() <= layer_idx {
                layer_m_in.resize(layer_idx + 1, Vec::new());
            }
            if let Some(dst) = layer_m_in.get_mut(layer_idx) {
                if dst.len() != last_m_in.len() {
                    dst.resize(last_m_in.len(), 0.0);
                }
                dst.copy_from_slice(last_m_in);
            }
            if prev_topk.len() <= layer_idx {
                prev_topk.resize(layer_idx + 1, None);
            }
            if prev_prev_topk.len() <= layer_idx {
                prev_prev_topk.resize(layer_idx + 1, None);
            }
            if let (Some(cur_slot), Some(prev_slot)) = (
                prev_topk.get_mut(layer_idx),
                prev_prev_topk.get_mut(layer_idx),
            ) {
                std::mem::swap(prev_slot, cur_slot);
                let vec = cur_slot.get_or_insert_with(|| {
                    topk_recycle_pool
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(moe.top_k))
                });
                moe.route_expert_indices_into(last_m_in, vec);
            }
        }
    }
}
