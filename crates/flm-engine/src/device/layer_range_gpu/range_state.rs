//! Range-scoped KV/recurrent state, KDA rollback snapshots, and bounded worker checkpoint slots
//! for [`super::GpuLayerRangeResources`] and [`super::super::LocalLayerRangeExecutor`].

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use flm_common::{AttentionSpec, Error, KvPrecision, Result};
use flm_model::{
    model::{AttentionModule, Gemma4ModelExt, LayerState, Model},
    modules::gqa::{
        GqaKvCache, KvPolicy,
        cache::{GqaKvPrecision, try_pack_kv_slice_words, try_unpack_kv_slice_words},
        wht_cache::{pack_gqa_wht_kv4_words, unpack_gqa_wht_kv4_words},
    },
};
use gpu_compute::ComputeDevice;

use super::{
    super::{
        RemoteLayerRangeRequest,
        layer_range::{
            CHECKPOINT_DROP_ALL_SLOTS, LayerRangeAuxiliaryState, MAX_CHECKPOINT_SLOTS_PER_SESSION,
            RangeModelState, SharedKvDonorSlice, downstream_needed_donors,
        },
        layer_range_speculative::INTERNAL_OVERLAP_CHECKPOINT_SLOT,
    },
    FNV1A_64_OFFSET, FNV1A_64_PRIME, LayerRange, MAX_KDA_SNAPSHOT_POSITIONS,
};

fn build_cross_shard_donor_state(
    model: &Model,
    consumer_idx: usize,
    donor_idx: usize,
    kv_precision: KvPrecision,
    max_context_tokens: usize,
    fallback_state: Option<&LayerState>,
) -> Option<LayerState> {
    let mut donor_state = if let Some(consumer_layer) = model.layers.get(consumer_idx)
        && consumer_layer.is_active()
        && let AttentionModule::Gqa(gqa) = &consumer_layer.attention
    {
        LayerState::Gqa(
            GqaKvCache::with_precision(gqa.num_kv_heads, gqa.head_dim, kv_precision)
                .with_policy(KvPolicy::SwaFull(true)),
        )
    } else if let Some(plan) = model.spec().layers.get(donor_idx)
        && let Some(AttentionSpec::Gqa(g)) = model.spec().attn_cfgs.get(plan.attn_cfg.get())
    {
        LayerState::Gqa(
            GqaKvCache::with_precision(g.kv_heads.get(), g.head_dim, kv_precision)
                .with_policy(KvPolicy::SwaFull(true)),
        )
    } else {
        fallback_state.cloned()?
    };
    if !model.context.as_any().is::<flm_ops::CpuDevice>() && max_context_tokens > 0 {
        match donor_state.ensure_device_capacity(model.context.as_ref(), 1, 0, max_context_tokens) {
            Ok(()) => donor_state.release_host_shadow(),
            Err(err) => {
                tracing::warn!(
                    donor_idx,
                    consumer_idx,
                    max_context_tokens,
                    error = %err,
                    "Failed eager GPU device allocation for cross-shard donor KV cache"
                );
            }
        }
    }
    Some(donor_state)
}

impl RangeModelState {
    /// Creates range-scoped model state allocating only for `range` of `model` (plus any cross-shard shared-KV donor layers).
    #[must_use]
    pub fn for_range(
        model: &Model,
        policy: &flm_common::policy::ExecutionPolicy,
        range: LayerRange,
    ) -> Self {
        let mut session = crate::state::SessionState::for_model_with_policy(model, policy);
        session.configure_iswa_ring_layouts(model, 0, false);
        let kv_precision = session.model_state.kv_precision;
        let model_max = model.config.max_position_embeddings.max(1);
        let policy_kv_tokens = policy
            .kv_pages
            .max_pages()
            .saturating_mul(policy.kv_pages.tokens_per_page());
        let max_context_tokens = if policy_kv_tokens > 0 {
            model_max.min(policy_kv_tokens)
        } else {
            model_max
        };
        let mut all_layers = std::mem::take(&mut session.model_state.layers);
        let layers = all_layers.drain(range.start..range.end).collect();
        let mut donor_layers = BTreeMap::new();
        if let Some(ext) = model.gemma4_ext.as_deref() {
            for l_idx in range.start..range.end {
                if let Some(src_idx) = ext.layers.get(l_idx).and_then(|le| le.kv_shared_from)
                    && src_idx < range.start
                    && !donor_layers.contains_key(&src_idx)
                    && let Some(donor_state) = build_cross_shard_donor_state(
                        model,
                        l_idx,
                        src_idx,
                        kv_precision,
                        max_context_tokens,
                        all_layers.get(src_idx),
                    )
                {
                    donor_layers.insert(src_idx, donor_state);
                }
            }
        }
        let shared_kv_mask = (range.start..range.end)
            .map(|l_idx| {
                model
                    .gemma4_ext
                    .as_deref()
                    .and_then(|ext| ext.layers.get(l_idx))
                    .is_some_and(|le| le.kv_shared_from.is_some())
            })
            .collect();
        Self {
            layers,
            donor_layers,
            kda_snapshots: BTreeMap::new(),
            range,
            shared_kv_mask,
            kv_precision,
            max_context_tokens,
        }
    }

    /// Effective maximum fitted context length (in tokens) enforced for this worker range state.
    #[must_use]
    pub fn effective_max_context(&self, model: &Model) -> usize {
        let model_max = model.config.max_position_embeddings.max(1);
        if self.max_context_tokens > 0 {
            model_max.min(self.max_context_tokens)
        } else {
            model_max
        }
    }

    /// Resets all layer states in place without reallocating (`L148.B.2`).
    pub fn reset_in_place(&mut self) {
        self.kda_snapshots.clear();
        for layer in &mut self.layers {
            layer.reset();
            if matches!(
                layer,
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_)
            ) && layer.has_device_allocation()
                && let Err(err) = layer.sync_to_device()
            {
                tracing::warn!(error = %err, "Failed to zero recurrent GPU state on reset_in_place");
            }
        }
        for donor in self.donor_layers.values_mut() {
            donor.reset();
        }
    }

    /// Truncates all layer states in place to `seq_pos` (`L162.C.2`, `L162.F.4`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `seq_pos` exceeds the cached length or a layer cannot truncate.
    pub fn truncate_to(&mut self, seq_pos: usize) -> Result<()> {
        if seq_pos == 0 {
            self.reset_in_place();
            return Ok(());
        }
        self.restore_kda_at_seq_pos(seq_pos)?;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            if self.shared_kv_mask.get(idx).copied() == Some(true)
                || matches!(layer, LayerState::Kda { .. })
            {
                continue;
            }
            layer.truncate_to(seq_pos)?;
        }
        for donor in self.donor_layers.values_mut() {
            donor.truncate_to(seq_pos)?;
        }
        Ok(())
    }

    /// Records per-token KDA state snapshots for `local_idx` starting from `base_seq_pos` (`L162.F.4`).
    pub(in super::super) fn record_kda_layer_snapshots(
        &mut self,
        local_idx: usize,
        base_seq_pos: usize,
        snaps: &[flm_model::modules::kda::KdaSpeculativeStepSnapshot],
    ) {
        for snap in snaps {
            let pos_after = base_seq_pos.saturating_add(snap.step_idx).saturating_add(1);
            self.record_kda_step_snapshot(local_idx, pos_after, snap.clone());
        }
    }

    /// Records a single token step's KDA state snapshot for `local_idx` at `pos_after` (`L162.F.4`).
    pub(in super::super) fn record_kda_step_snapshot(
        &mut self,
        local_idx: usize,
        pos_after: usize,
        snap: flm_model::modules::kda::KdaSpeculativeStepSnapshot,
    ) {
        let entries = self.kda_snapshots.entry(pos_after).or_default();
        if let Some(existing) = entries.iter_mut().find(|(idx, _)| *idx == local_idx) {
            existing.1 = snap;
        } else {
            entries.push((local_idx, snap));
        }
        while self.kda_snapshots.len() > MAX_KDA_SNAPSHOT_POSITIONS {
            let Some(&oldest_pos) = self.kda_snapshots.keys().next() else {
                break;
            };
            self.kda_snapshots.remove(&oldest_pos);
        }
    }

    /// Restores all active `LayerState::Kda` layers to their recorded snapshot at `seq_pos` (`L162.F.4`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if the range contains an active KDA layer and no snapshot
    /// exists for `seq_pos`, or if syncing restored state to the GPU fails.
    pub(in super::super) fn restore_kda_at_seq_pos(&mut self, seq_pos: usize) -> Result<()> {
        let kda_indices: Vec<usize> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(idx, layer)| {
                let is_shared = self.shared_kv_mask.get(idx).copied() == Some(true);
                (!is_shared && matches!(layer, LayerState::Kda { .. })).then_some(idx)
            })
            .collect();
        if kda_indices.is_empty() {
            return Ok(());
        }
        let Some(entries) = self.kda_snapshots.get(&seq_pos) else {
            return Err(Error::InvalidArgument(format!(
                "KDA recurrent layer state cannot truncate_to position {seq_pos}: no snapshot recorded at seq_pos {seq_pos}"
            )));
        };
        for local_idx in kda_indices {
            let Some((_, snap)) = entries.iter().find(|(idx, _)| *idx == local_idx) else {
                return Err(Error::InvalidArgument(format!(
                    "KDA layer local_idx {local_idx} missing snapshot at seq_pos {seq_pos}"
                )));
            };
            if let Some(LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            }) = self.layers.get_mut(local_idx)
            {
                if ssm.state.len() != snap.h.len()
                    || conv_q.buffer.len() != snap.conv_q.len()
                    || conv_k.buffer.len() != snap.conv_k.len()
                    || conv_v.buffer.len() != snap.conv_v.len()
                {
                    return Err(Error::InvalidShape(format!(
                        "KDA snapshot dimension mismatch at local_idx {local_idx}, seq_pos {seq_pos}"
                    )));
                }
                ssm.state.copy_from_slice(&snap.h);
                conv_q.buffer.copy_from_slice(&snap.conv_q);
                conv_k.buffer.copy_from_slice(&snap.conv_k);
                conv_v.buffer.copy_from_slice(&snap.conv_v);
            }
            if let Some(layer) = self.layers.get_mut(local_idx)
                && layer.has_device_allocation()
            {
                layer.sync_to_device()?;
            }
        }
        drop(self.kda_snapshots.split_off(&(seq_pos.saturating_add(1))));
        Ok(())
    }

    /// Captures a host-resident snapshot of this worker's active layer range `start..end`
    /// (KV caches, GDN/KDA recurrent state, short-conv history, and cross-shard donors) at `seq_pos`.
    pub(in super::super) fn capture_checkpoint(
        &mut self,
        seq_pos: usize,
        signature: CheckpointStateSignature,
    ) -> Result<RangeCheckpointSlot> {
        if signature.start_layer != self.range.start
            || signature.end_layer != self.range.end
            || signature.kv_precision != self.kv_precision
        {
            return Err(Error::InvalidShape(format!(
                "checkpoint capture signature {signature:?} mismatches active range {:?} ({:?})",
                self.range, self.kv_precision
            )));
        }
        let mut saved_layers = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            if layer.has_device_allocation() {
                layer.sync_from_device(seq_pos)?;
            }
            let mut host_copy = layer.clone();
            host_copy.detach_device();
            saved_layers.push(host_copy);
        }
        let mut saved_donors = BTreeMap::new();
        for (&src_idx, donor) in &mut self.donor_layers {
            if donor.has_device_allocation() {
                donor.sync_from_device(seq_pos)?;
            }
            let mut donor_copy = donor.clone();
            donor_copy.detach_device();
            saved_donors.insert(src_idx, donor_copy);
        }
        let kda_at_pos = self.kda_snapshots.get(&seq_pos).cloned().or_else(|| {
            let entries: Vec<_> = saved_layers
                .iter()
                .enumerate()
                .filter_map(|(idx, layer)| match layer {
                    LayerState::Kda {
                        conv_q,
                        conv_k,
                        conv_v,
                        ssm,
                    } => Some((
                        idx,
                        flm_model::modules::kda::KdaSpeculativeStepSnapshot {
                            step_idx: 0,
                            h: ssm.state.clone(),
                            conv_q: conv_q.buffer.clone(),
                            conv_k: conv_k.buffer.clone(),
                            conv_v: conv_v.buffer.clone(),
                        },
                    )),
                    _ => None,
                })
                .collect();
            (!entries.is_empty()).then_some(entries)
        });
        Ok(RangeCheckpointSlot {
            signature,
            digest: signature.digest(),
            seq_pos,
            layers: saved_layers,
            donor_layers: saved_donors,
            kda_at_pos,
        })
    }

    /// Restores this worker's active layer range `start..end` and returns the saved `seq_pos`,
    /// validating `expected_sig` before mutating state and re-uploading active GPU layers when needed.
    pub(in super::super) fn restore_checkpoint(
        &mut self,
        slot_data: &RangeCheckpointSlot,
        expected_sig: CheckpointStateSignature,
        gpu_ctx: Option<(&Arc<dyn ComputeDevice>, usize)>,
    ) -> Result<usize> {
        if slot_data.signature != expected_sig || slot_data.digest != expected_sig.digest() {
            return Err(Error::InvalidShape(format!(
                "checkpoint signature mismatch: stored {:?} (0x{:016x}) != expected {expected_sig:?} (0x{:016x})",
                slot_data.signature,
                slot_data.digest,
                expected_sig.digest()
            )));
        }
        if slot_data.layers.len() != self.layers.len() {
            return Err(Error::InvalidShape(format!(
                "checkpoint holds {} layer states, expected {}",
                slot_data.layers.len(),
                self.layers.len()
            )));
        }
        let restored_seq = slot_data.seq_pos;
        let mut restored_layers = Vec::with_capacity(slot_data.layers.len());
        for (idx, saved) in slot_data.layers.iter().enumerate() {
            let mut layer_copy = saved.clone();
            let is_shared_kv_follower = self.shared_kv_mask.get(idx).copied() == Some(true);
            if !is_shared_kv_follower && let Some((ctx, max_context)) = gpu_ctx {
                let effective_max = max_context.max(1);
                if restored_seq > effective_max {
                    return Err(Error::InvalidShape(format!(
                        "checkpoint seq_pos ({restored_seq}) exceeds fitted max_context ({effective_max})"
                    )));
                }
                let req_cap = restored_seq.max(1);
                layer_copy.ensure_device_capacity(
                    ctx.as_ref(),
                    req_cap,
                    restored_seq,
                    effective_max,
                )?;
                if layer_copy.has_device_allocation() {
                    layer_copy.sync_to_device()?;
                }
            }
            restored_layers.push(layer_copy);
        }
        let mut restored_donors = BTreeMap::new();
        for (&src_idx, saved_donor) in &slot_data.donor_layers {
            let mut donor_copy = saved_donor.clone();
            if let Some((ctx, max_context)) = gpu_ctx {
                let effective_max = max_context.max(1);
                if restored_seq > effective_max {
                    return Err(Error::InvalidShape(format!(
                        "checkpoint seq_pos ({restored_seq}) exceeds fitted max_context ({effective_max})"
                    )));
                }
                let req_cap = restored_seq.max(1);
                donor_copy.ensure_device_capacity(
                    ctx.as_ref(),
                    req_cap,
                    restored_seq,
                    effective_max,
                )?;
                if donor_copy.has_device_allocation() {
                    donor_copy.sync_to_device()?;
                    donor_copy.release_host_shadow();
                }
            }
            restored_donors.insert(src_idx, donor_copy);
        }
        self.layers = restored_layers;
        self.donor_layers = restored_donors;
        self.kda_snapshots.clear();
        if let Some(ref kda_entries) = slot_data.kda_at_pos {
            self.kda_snapshots.insert(restored_seq, kda_entries.clone());
        }
        Ok(restored_seq)
    }
}

/// Deterministic compatibility signature guarding worker checkpoint slot save/load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CheckpointStateSignature {
    /// Inclusive first decoder layer stored in the slot.
    pub start_layer: usize,
    /// Exclusive final decoder layer stored in the slot.
    pub end_layer: usize,
    /// Model residual hidden dimension `D`.
    pub hidden_size: usize,
    /// Configured KV cache numeric precision.
    pub kv_precision: KvPrecision,
}

impl CheckpointStateSignature {
    /// Builds the signature for `(range, hidden_size, kv_precision)`.
    #[must_use]
    pub const fn new(range: LayerRange, hidden_size: usize, kv_precision: KvPrecision) -> Self {
        Self {
            start_layer: range.start,
            end_layer: range.end,
            hidden_size,
            kv_precision,
        }
    }

    /// Deterministic 64-bit FNV-1a digest over `(start_layer, end_layer, hidden_size, kv_dtype)`.
    #[must_use]
    pub const fn digest(self) -> u64 {
        use flm_common::KvPrecision;
        let kv_tag: u64 = match self.kv_precision {
            KvPrecision::F32 => 1,
            KvPrecision::Bf16 => 2,
            KvPrecision::Fp8E4m3 => 4,
            KvPrecision::WhtKv4 => 9,
        };
        let words = [
            self.start_layer as u64,
            self.end_layer as u64,
            self.hidden_size as u64,
            kv_tag,
        ];
        let mut h = FNV1A_64_OFFSET;
        let mut rest_words: &[u64] = &words;
        while let [word, tail_w @ ..] = rest_words {
            let bytes = word.to_le_bytes();
            let mut rest_bytes: &[u8] = &bytes;
            while let [byte, tail_b @ ..] = rest_bytes {
                h ^= *byte as u64;
                h = h.wrapping_mul(FNV1A_64_PRIME);
                rest_bytes = tail_b;
            }
            rest_words = tail_w;
        }
        h
    }
}

#[derive(Debug)]
pub(in super::super) struct RangeCheckpointSlot {
    signature: CheckpointStateSignature,
    digest: u64,
    seq_pos: usize,
    layers: Vec<LayerState>,
    donor_layers: BTreeMap<usize, LayerState>,
    kda_at_pos: Option<Vec<(usize, flm_model::modules::kda::KdaSpeculativeStepSnapshot)>>,
}

/// Bounded per-session table of up to [`MAX_CHECKPOINT_SLOTS_PER_SESSION`] (`4`) user worker
/// checkpoints plus a dedicated non-evicting [`INTERNAL_OVERLAP_CHECKPOINT_SLOT`] entry.
#[derive(Debug, Default)]
pub(in super::super) struct SessionCheckpointStore {
    slots: BTreeMap<u16, (RangeCheckpointSlot, u64)>,
    overlap_slot: Option<RangeCheckpointSlot>,
    tick: u64,
}

impl SessionCheckpointStore {
    pub(in super::super) fn insert(&mut self, slot: u16, entry: RangeCheckpointSlot) {
        if slot == INTERNAL_OVERLAP_CHECKPOINT_SLOT {
            self.overlap_slot = Some(entry);
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        if let Some(existing) = self.slots.get_mut(&slot) {
            *existing = (entry, now);
            return;
        }
        while self.slots.len() >= MAX_CHECKPOINT_SLOTS_PER_SESSION {
            let non_pinned = self
                .slots
                .iter()
                .filter(|&(&id, _)| id != 0)
                .min_by_key(|&(_, (_, ts))| *ts)
                .map(|(&id, _)| id);
            let victim = non_pinned.or_else(|| {
                self.slots
                    .iter()
                    .min_by_key(|&(_, (_, ts))| *ts)
                    .map(|(&id, _)| id)
            });
            let Some(victim_slot) = victim else {
                break;
            };
            self.slots.remove(&victim_slot);
        }
        self.slots.insert(slot, (entry, now));
    }

    pub(in super::super) fn get_touch(&mut self, slot: u16) -> Option<&RangeCheckpointSlot> {
        if slot == INTERNAL_OVERLAP_CHECKPOINT_SLOT {
            return self.overlap_slot.as_ref();
        }
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let (entry, ts) = self.slots.get_mut(&slot)?;
        *ts = now;
        Some(entry)
    }

    pub(in super::super) fn drop_slot(&mut self, slot: u16) {
        if slot == CHECKPOINT_DROP_ALL_SLOTS {
            self.slots.clear();
            self.overlap_slot = None;
        } else if slot == INTERNAL_OVERLAP_CHECKPOINT_SLOT {
            self.overlap_slot = None;
        } else {
            self.slots.remove(&slot);
        }
    }

    #[must_use]
    pub(in super::super) fn len(&self) -> usize {
        self.slots.len()
    }
}

fn ensure_layer_kv_ready(
    state: &mut LayerState,
    ctx: &dyn ComputeDevice,
    required_seq_len: usize,
    active_seq_len: usize,
    max_context: usize,
) -> Result<()> {
    state.ensure_device_capacity(ctx, required_seq_len, active_seq_len, max_context)?;
    state.release_host_shadow();
    Ok(())
}

fn pack_kv_channel<'a>(
    cache: &GqaKvCache,
    data: &'a [f32],
    batch_tokens: usize,
) -> Result<Cow<'a, [f32]>> {
    let prec = cache.gqa_precision();
    if prec == GqaKvPrecision::F32 {
        return Ok(Cow::Borrowed(data));
    }
    let words_per_tok = cache.words_for_tokens(1);
    let stride = cache.kv_heads.saturating_mul(cache.raw_head_dim());
    if prec != GqaKvPrecision::WhtKv4
        && cache.words_for_tokens(batch_tokens) == batch_tokens.saturating_mul(words_per_tok)
    {
        return Ok(Cow::Owned(try_pack_kv_slice_words(data, prec)?));
    }
    let mut out = Vec::with_capacity(batch_tokens.saturating_mul(words_per_tok));
    for tok in data.chunks_exact(stride) {
        if prec == GqaKvPrecision::WhtKv4 {
            out.extend(pack_gqa_wht_kv4_words(tok, cache.raw_head_dim())?);
        } else {
            out.extend(try_pack_kv_slice_words(tok, prec)?);
        }
    }
    Ok(Cow::Owned(out))
}

fn unpack_kv_channel(cache: &GqaKvCache, words: &[f32], batch_tokens: usize) -> Result<Vec<f32>> {
    let prec = cache.gqa_precision();
    if prec == GqaKvPrecision::F32 {
        return Ok(words.to_vec());
    }
    let words_per_tok = cache.words_for_tokens(1);
    let stride = cache.kv_heads.saturating_mul(cache.raw_head_dim());
    let total_elems = batch_tokens.saturating_mul(stride);
    if prec != GqaKvPrecision::WhtKv4
        && cache.words_for_tokens(batch_tokens) == batch_tokens.saturating_mul(words_per_tok)
    {
        return try_unpack_kv_slice_words(words, prec, total_elems);
    }
    let mut out = Vec::with_capacity(total_elems);
    for w in words.chunks_exact(words_per_tok) {
        if prec == GqaKvPrecision::WhtKv4 {
            out.extend(unpack_gqa_wht_kv4_words(
                w,
                cache.kv_heads,
                cache.raw_head_dim(),
                stride,
            )?);
        } else {
            out.extend(try_unpack_kv_slice_words(w, prec, stride)?);
        }
    }
    Ok(out)
}

fn upload_one_cross_shard_donor_gpu(
    layer_idx: usize,
    src_idx: usize,
    req: &RemoteLayerRangeRequest,
    in_aux: &LayerRangeAuxiliaryState,
    donor_cache: &mut GqaKvCache,
) -> Result<()> {
    if donor_cache.len() >= req.seq_pos.saturating_add(req.batch_tokens) {
        return Ok(());
    }
    let Some(slice) = in_aux.find_donor(src_idx) else {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: missing cross-shard shared-KV donor slice for donor layer {src_idx} at seq_pos={}, batch_tokens={}",
            req.seq_pos, req.batch_tokens
        )));
    };
    slice.validate()?;
    if slice.seq_pos != req.seq_pos || slice.batch_tokens != req.batch_tokens {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: donor layer {src_idx} slice covers seq_pos={} batch={} but request is seq_pos={} batch={}",
            slice.seq_pos, slice.batch_tokens, req.seq_pos, req.batch_tokens
        )));
    }
    if slice.kv_heads != donor_cache.kv_heads || slice.head_dim != donor_cache.raw_head_dim() {
        return Err(Error::InvalidShape(format!(
            "layer {layer_idx}: donor layer {src_idx} geometry (kv_heads={}, head_dim={}) mismatches cache ({}, {})",
            slice.kv_heads,
            slice.head_dim,
            donor_cache.kv_heads,
            donor_cache.raw_head_dim()
        )));
    }
    if donor_cache.len() != req.seq_pos {
        return Err(Error::InvalidArgument(format!(
            "layer {layer_idx}: donor layer {src_idx} cache len ({}) != expected seq_pos ({})",
            donor_cache.len(),
            req.seq_pos
        )));
    }
    let k_words = pack_kv_channel(donor_cache, &slice.k_data, req.batch_tokens)?;
    let v_words = pack_kv_channel(donor_cache, &slice.v_data, req.batch_tokens)?;
    let word_start = req.seq_pos.saturating_mul(donor_cache.words_for_tokens(1));
    let kv_buf = donor_cache.device_buffer().ok_or_else(|| {
        Error::Compute(format!(
            "layer {layer_idx}: cross-shard donor layer {src_idx} has no GPU device buffer"
        ))
    })?;
    let words_per_half = kv_buf.len().div_euclid(2);
    if word_start.saturating_add(k_words.len().max(v_words.len())) > words_per_half {
        return Err(Error::Compute(format!(
            "layer {layer_idx}: donor layer {src_idx} GPU KV upload exceeds half-buffer capacity {words_per_half}"
        )));
    }
    kv_buf
        .write_at(word_start, &k_words)
        .map_err(|e| Error::Compute(format!("Gemma-4 GPU cross-shard donor K upload: {e}")))?;
    kv_buf
        .write_at(words_per_half.saturating_add(word_start), &v_words)
        .map_err(|e| Error::Compute(format!("Gemma-4 GPU cross-shard donor V upload: {e}")))?;
    for _ in 0..req.batch_tokens {
        donor_cache.advance();
    }
    Ok(())
}

/// Snapshot of pre-request GQA KV lengths across owned layers and cross-shard donors so any
/// mid-request error restores exact pre-request lengths (`Track L203.G`).
#[derive(Debug)]
pub(super) struct Gemma4KvLenSnapshot {
    layers: Vec<usize>,
    donors: Vec<(usize, usize)>,
}

impl RangeModelState {
    /// Captures exact pre-request GQA token lengths for every owned layer and cross-shard donor.
    #[must_use]
    pub(super) fn snapshot_gemma4_kv_lens(&self) -> Gemma4KvLenSnapshot {
        let layers = self
            .layers
            .iter()
            .map(|state| match state {
                LayerState::Gqa(cache) => cache.len(),
                _ => 0,
            })
            .collect();
        let donors = self
            .donor_layers
            .iter()
            .map(|(&idx, state)| {
                let len = match state {
                    LayerState::Gqa(cache) => cache.len(),
                    _ => 0,
                };
                (idx, len)
            })
            .collect();
        Gemma4KvLenSnapshot { layers, donors }
    }

    /// Reverts any partial GQA KV or cross-shard donor advancement recorded during a failed
    /// Gemma-4 GPU range forward back to the exact pre-request lengths in `snapshot`.
    pub(super) fn rollback_gemma4_kv_lens(&mut self, snapshot: &Gemma4KvLenSnapshot) {
        for (state, &prev_len) in self.layers.iter_mut().zip(snapshot.layers.iter()) {
            if let LayerState::Gqa(cache) = state
                && cache.len() > prev_len
            {
                cache.truncate_tokens(prev_len);
            }
        }
        for &(src_idx, prev_len) in &snapshot.donors {
            if let Some(LayerState::Gqa(cache)) = self.donor_layers.get_mut(&src_idx)
                && cache.len() > prev_len
            {
                cache.truncate_tokens(prev_len);
            }
        }
    }

    /// Ensures GPU device KV capacity for every active non-shared layer and referenced
    /// cross-shard donor in `req.start_layer..req.end_layer` (`Track L203.G`).
    pub(super) fn ensure_gemma4_device_kv_capacity(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        req: &RemoteLayerRangeRequest,
        max_context: usize,
    ) -> Result<()> {
        let ctx = model.context.as_ref();
        let req_len = req.seq_pos.saturating_add(req.batch_tokens.max(1));
        let range = self.range;
        let range_start = range.start;
        let mut ensured_donors = Vec::new();
        for layer_idx in req.start_layer..req.end_layer {
            let le = ext.layers.get(layer_idx).ok_or_else(|| {
                Error::Config(format!("layer {layer_idx} missing Gemma4LayerExt"))
            })?;
            if let Some(src_idx) = le.kv_shared_from {
                if src_idx < range_start {
                    if !ensured_donors.contains(&src_idx) {
                        let donor = self.donor_layers.get_mut(&src_idx).ok_or_else(|| {
                            Error::Config(format!(
                                "layer {layer_idx}: cross-shard shared KV donor layer {src_idx} missing from range state {range:?}"
                            ))
                        })?;
                        ensure_layer_kv_ready(donor, ctx, req_len, req.seq_pos, max_context)?;
                        ensured_donors.push(src_idx);
                    }
                } else if src_idx < req.start_layer {
                    let src = self.get_layer_mut(src_idx).ok_or_else(|| {
                        Error::Config(format!("donor layer {src_idx} out of range state bounds"))
                    })?;
                    ensure_layer_kv_ready(src, ctx, req_len, req.seq_pos, max_context)?;
                }
                continue;
            }
            let layer_state = self.get_layer_mut(layer_idx).ok_or_else(|| {
                Error::Config(format!(
                    "layer {layer_idx} out of bounds for range {range:?}"
                ))
            })?;
            ensure_layer_kv_ready(layer_state, ctx, req_len, req.seq_pos, max_context)?;
        }
        Ok(())
    }

    /// Uploads incoming cross-shard `SharedKvDonorSlice` entries from `in_aux` into this stage's
    /// GPU `donor_layers` buffers at `req.seq_pos` (`Track L203.G`).
    pub(super) fn ingest_cross_shard_donors_gpu(
        &mut self,
        ext: &Gemma4ModelExt,
        req: &RemoteLayerRangeRequest,
        in_aux: &LayerRangeAuxiliaryState,
    ) -> Result<()> {
        let mut cross_shard_refs: Vec<(usize, usize)> = Vec::new();
        for layer_idx in req.start_layer..req.end_layer {
            if let Some(src_idx) = ext.layers.get(layer_idx).and_then(|le| le.kv_shared_from)
                && src_idx < self.range.start
                && !cross_shard_refs.iter().any(|&(_, s)| s == src_idx)
            {
                cross_shard_refs.push((layer_idx, src_idx));
            }
        }
        for (layer_idx, src_idx) in cross_shard_refs {
            let Some(LayerState::Gqa(donor_cache)) = self.donor_layers.get_mut(&src_idx) else {
                return Err(Error::Config(format!(
                    "layer {layer_idx}: cross-shard shared KV donor layer {src_idx} missing from range state {:?}",
                    self.range
                )));
            };
            upload_one_cross_shard_donor_gpu(layer_idx, src_idx, req, in_aux, donor_cache)?;
        }
        Ok(())
    }

    /// Reads back only newly written `[seq_pos..seq_pos+batch_tokens)` GPU KV deltas for
    /// downstream-referenced donor layers and slices downstream `PLE` inputs (`Track L203.G`).
    pub(super) fn build_downstream_gemma4_aux_gpu(
        &self,
        ext: &Gemma4ModelExt,
        req: &RemoteLayerRangeRequest,
        in_aux: &LayerRangeAuxiliaryState,
        num_layers: usize,
    ) -> Result<LayerRangeAuxiliaryState> {
        let mut out_aux = LayerRangeAuxiliaryState::default();
        for src_idx in downstream_needed_donors(ext, req.end_layer) {
            if src_idx >= req.start_layer && src_idx < req.end_layer {
                out_aux.upsert_donor(self.extract_donor_slice_gpu(
                    src_idx,
                    req.seq_pos,
                    req.batch_tokens,
                )?);
            } else if let Some(existing) = in_aux.find_donor(src_idx) {
                out_aux.upsert_donor(existing.clone());
            } else {
                return Err(Error::InvalidArgument(format!(
                    "downstream layers >= {} require shared-KV donor layer {src_idx}, which was neither produced in {}..{} nor provided in auxiliary state",
                    req.end_layer, req.start_layer, req.end_layer
                )));
            }
        }
        if let Some(ref ple) = in_aux.ple_slice
            && req.end_layer < num_layers
        {
            out_aux.ple_slice =
                ple.slice_for_range(req.end_layer, ple.end_layer.min(num_layers))?;
        }
        Ok(out_aux)
    }

    fn extract_donor_slice_gpu(
        &self,
        donor_layer_idx: usize,
        seq_pos: usize,
        batch_tokens: usize,
    ) -> Result<SharedKvDonorSlice> {
        let local_idx = donor_layer_idx
            .checked_sub(self.range.start)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "donor layer {donor_layer_idx} < range start {}",
                    self.range.start
                ))
            })?;
        let Some(LayerState::Gqa(cache)) = self.layers.get(local_idx) else {
            return Err(Error::Config(format!(
                "donor layer {donor_layer_idx} is not a GQA KV cache in range {:?}",
                self.range
            )));
        };
        let expected_len = seq_pos.saturating_add(batch_tokens);
        if cache.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "donor layer {donor_layer_idx} cache len ({}) != expected {expected_len}",
                cache.len()
            )));
        }
        let kv_buf = cache.device_buffer().ok_or_else(|| {
            Error::Compute(format!(
                "donor layer {donor_layer_idx} GPU GQA KV cache has no device buffer"
            ))
        })?;
        let words_per_half = kv_buf.len().div_euclid(2);
        let words_per_tok = cache.words_for_tokens(1);
        let word_start = seq_pos.saturating_mul(words_per_tok);
        let delta_words = batch_tokens.saturating_mul(words_per_tok);
        if word_start.saturating_add(delta_words) > words_per_half {
            return Err(Error::Compute(format!(
                "donor layer {donor_layer_idx} GPU KV readback exceeds half-buffer capacity {words_per_half}"
            )));
        }
        let mut k_words = vec![0.0_f32; delta_words];
        let mut v_words = vec![0.0_f32; delta_words];
        kv_buf
            .read_into_at(word_start, &mut k_words)
            .map_err(|e| Error::Compute(format!("Gemma-4 GPU donor K readback: {e}")))?;
        kv_buf
            .read_into_at(words_per_half.saturating_add(word_start), &mut v_words)
            .map_err(|e| Error::Compute(format!("Gemma-4 GPU donor V readback: {e}")))?;
        let slice = SharedKvDonorSlice {
            donor_layer_idx,
            kv_heads: cache.kv_heads,
            head_dim: cache.raw_head_dim(),
            seq_pos,
            batch_tokens,
            k_data: unpack_kv_channel(cache, &k_words, batch_tokens)?,
            v_data: unpack_kv_channel(cache, &v_words, batch_tokens)?,
        };
        slice.validate()?;
        Ok(slice)
    }
}
