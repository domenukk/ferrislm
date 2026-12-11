//! Bounded GPU LRU cache for on-demand routed expert streaming (`StreamedExperts`, `Track L200`).
//!
//! Prevents OOM on single memory-constrained devices (e.g. 12 GB Android phones) by caching only
//! recently used `(physical_layer, expert_idx)` tensors in reusable GPU slot pools populated
//! directly from the zero-copy GGUF mmap.

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{Error, Result, Shape};
use flm_ops::GpuTensor;
use flm_safetensors::GgufTensorType;
use gpu_compute::ComputeDevice;

use super::weights::{GpuExpertBank, StreamedExpertMeta, dtype_ord_key, pack_le_u32_padded};
use crate::modules::looped_core::{
    kv_f32::{ONE_F32, ONE_USIZE, ZERO_USIZE, checked_mul, shape_err},
    safetensors_loader::InklingWeightReader,
};

const BYTES_PER_U32: usize = 4;
const BYTES_PER_U32_U64: u64 = 4;
const BYTES_PER_F32: usize = 4;
const MIN_STORAGE_ALIGNMENT_BYTES: u64 = 4;

/// Diagnostics emitted by `StreamedExpertCache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InklingStreamedCacheStats {
    /// Total expert lookups satisfied from resident GPU slots.
    pub hits: u64,
    /// Total expert lookups uploaded from mmap on cache miss.
    pub misses: u64,
    /// Cumulative bytes uploaded from mmap into GPU slot pools.
    pub uploaded_bytes: u64,
    /// Total GPU pool bytes allocated across all dtype/shape pools.
    pub pool_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PoolKey {
    dtype_key: u8,
    out_features: usize,
    in_features: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ExpertKey {
    phys_layer: usize,
    is_down: bool,
    expert_idx: usize,
}

#[derive(Debug)]
struct SlotMeta {
    occupant: Option<ExpertKey>,
    last_used_tick: u64,
}

#[derive(Debug)]
pub(super) struct ExpertSlotPool {
    pub(super) banks: Vec<GpuExpertBank>,
    pub(super) scales: GpuTensor,
    pub(super) capacity: usize,
    pub(super) stride_words: usize,
    slot_stride_bytes: usize,
    raw_stride_bytes: usize,
    max_per_bank: usize,
    slots: Vec<SlotMeta>,
    resident_map: BTreeMap<ExpertKey, usize>,
    tick: u64,
    pool_bytes: u64,
}

impl ExpertSlotPool {
    fn new(
        dev: &Arc<dyn ComputeDevice>,
        capacity: usize,
        raw_stride_words: usize,
        max_binding_bytes: u64,
    ) -> Result<Self> {
        if capacity == ZERO_USIZE {
            return Err(Error::Config(
                "streamed expert slot pool capacity must be > 0".to_owned(),
            ));
        }
        if raw_stride_words == ZERO_USIZE {
            return Err(shape_err(
                "streamed expert stride_words must be > 0".to_owned(),
            ));
        }
        let raw_stride_bytes =
            checked_mul(raw_stride_words, BYTES_PER_U32, "streamed raw expert bytes")?;
        let align_bytes = dev
            .caps()
            .min_storage_buffer_offset_alignment
            .max(MIN_STORAGE_ALIGNMENT_BYTES);
        let align_words = usize::try_from(align_bytes.div_ceil(BYTES_PER_U32_U64))
            .map_err(|err| {
                shape_err(format!(
                    "min_storage_buffer_offset_alignment overflow: {err}"
                ))
            })?
            .max(ONE_USIZE);
        let stride_words = checked_mul(
            raw_stride_words.div_ceil(align_words),
            align_words,
            "aligned streamed expert stride_words",
        )?;
        let slot_stride_bytes =
            checked_mul(stride_words, BYTES_PER_U32, "streamed slot stride bytes")?;
        let exp_bytes_u64 = u64::try_from(slot_stride_bytes)
            .map_err(|err| shape_err(format!("streamed expert bytes overflow u64: {err}")))?;
        if exp_bytes_u64 > max_binding_bytes {
            return Err(Error::Compute(format!(
                "single streamed expert ({exp_bytes_u64} B) exceeds max_storage_buffer_range ({max_binding_bytes} B)"
            )));
        }
        let max_per_bank = match usize::try_from(max_binding_bytes.div_euclid(exp_bytes_u64)) {
            Ok(v) => v.min(capacity),
            Err(_overflow) => capacity,
        };
        let mut banks = Vec::new();
        let mut pool_bytes: u64 = 0;
        let mut base = ZERO_USIZE;
        while base < capacity {
            let count = (capacity - base).min(max_per_bank);
            let words = checked_mul(count, stride_words, "streamed bank words")?;
            let buf = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([words]))?;
            let bank_bytes_u64 = u64::try_from(checked_mul(words, BYTES_PER_U32, "bank bytes")?)
                .map_err(|err| shape_err(format!("bank bytes overflow: {err}")))?;
            pool_bytes = pool_bytes.saturating_add(bank_bytes_u64);
            banks.push(GpuExpertBank {
                bank_base: base,
                bank_count: count,
                buffer: buf,
            });
            base += count;
        }
        let scales = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([capacity]),
            &vec![ONE_F32; capacity],
        )?;
        let scales_bytes_u64 = u64::try_from(checked_mul(capacity, BYTES_PER_F32, "scales bytes")?)
            .map_err(|err| shape_err(format!("scales bytes overflow: {err}")))?;
        pool_bytes = pool_bytes.saturating_add(scales_bytes_u64);
        let mut slots = Vec::with_capacity(capacity);
        for _slot_idx in 0..capacity {
            slots.push(SlotMeta {
                occupant: None,
                last_used_tick: 0,
            });
        }
        Ok(Self {
            banks,
            scales,
            capacity,
            stride_words,
            slot_stride_bytes,
            raw_stride_bytes,
            max_per_bank,
            slots,
            resident_map: BTreeMap::new(),
            tick: 0,
            pool_bytes,
        })
    }

    fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.occupant = None;
            slot.last_used_tick = 0;
        }
        self.resident_map.clear();
        self.tick = 0;
    }

    fn resolve_batch(
        &mut self,
        reader: &InklingWeightReader,
        phys_layer: usize,
        is_down: bool,
        meta: &StreamedExpertMeta,
        expert_indices: &[u32],
        stats: &mut InklingStreamedCacheStats,
    ) -> Result<Vec<u32>> {
        if self.capacity == ZERO_USIZE || expert_indices.len() > self.capacity {
            return Err(Error::Config(format!(
                "streamed expert cache capacity ({}) must be > 0 and >= top_k ({})",
                self.capacity,
                expert_indices.len()
            )));
        }
        self.tick = self.tick.saturating_add(1);
        let cur_tick = self.tick;

        // First mark any hits with `cur_tick` so subsequent misses cannot evict active slots.
        let mut resolved = vec![None; expert_indices.len()];
        for (pos, &exp_u32) in expert_indices.iter().enumerate() {
            let exp_idx = usize::try_from(exp_u32)
                .map_err(|err| shape_err(format!("expert_idx overflow: {err}")))?;
            if exp_idx >= meta.num_experts {
                return Err(shape_err(format!(
                    "routed expert index {exp_idx} >= {} for '{}'",
                    meta.num_experts, meta.tensor_name
                )));
            }
            let key = ExpertKey {
                phys_layer,
                is_down,
                expert_idx: exp_idx,
            };
            if let Some(&slot_id) = self.resident_map.get(&key) {
                if let Some(sm) = self.slots.get_mut(slot_id) {
                    sm.last_used_tick = cur_tick;
                }
                if let Some(dst) = resolved.get_mut(pos) {
                    *dst = Some(slot_id);
                }
                stats.hits = stats.hits.saturating_add(1);
            }
        }

        let mut out_slots = Vec::with_capacity(expert_indices.len());
        for (pos, &exp_u32) in expert_indices.iter().enumerate() {
            if let Some(Some(slot_id)) = resolved.get(pos).copied() {
                let id_u32 = u32::try_from(slot_id)
                    .map_err(|err| shape_err(format!("slot_id overflow: {err}")))?;
                out_slots.push(id_u32);
                continue;
            }
            let exp_idx = usize::try_from(exp_u32)
                .map_err(|err| shape_err(format!("expert_idx overflow: {err}")))?;
            let key = ExpertKey {
                phys_layer,
                is_down,
                expert_idx: exp_idx,
            };
            // Re-check `resident_map` so duplicate `expert_idx` entries in one batch reuse the
            // slot inserted earlier in this pass instead of creating orphan duplicate slots.
            if let Some(&slot_id) = self.resident_map.get(&key) {
                if let Some(sm) = self.slots.get_mut(slot_id) {
                    sm.last_used_tick = cur_tick;
                }
                stats.hits = stats.hits.saturating_add(1);
                let id_u32 = u32::try_from(slot_id)
                    .map_err(|err| shape_err(format!("slot_id overflow: {err}")))?;
                out_slots.push(id_u32);
                continue;
            }
            let victim = self.pick_lru_unpinned(cur_tick)?;
            if let Some(prev) = self.slots.get(victim).and_then(|s| s.occupant) {
                self.resident_map.remove(&prev);
            }
            let bank_idx = victim.div_euclid(self.max_per_bank);
            let local_slot = victim % self.max_per_bank;
            let bank = self
                .banks
                .get(bank_idx)
                .ok_or_else(|| shape_err("streamed expert bank_idx OOB".to_owned()))?;
            let off_u64 = u64::try_from(checked_mul(
                local_slot,
                self.slot_stride_bytes,
                "streamed slot offset",
            )?)
            .map_err(|err| shape_err(format!("slot offset overflow: {err}")))?;
            let uploaded = if matches!(
                meta.dtype,
                GgufTensorType::F32 | GgufTensorType::BF16 | GgufTensorType::F16
            ) {
                let vals = reader.read_expert_slice_f32(&meta.tensor_name, exp_idx)?;
                let raw_bytes: &[u8] = bytemuck::cast_slice(&vals);
                bank.buffer
                    .device_buffer()
                    .write_bytes(off_u64, raw_bytes)
                    .map_err(|err| Error::Compute(format!("streamed F32 upload failed: {err}")))?;
                raw_bytes.len()
            } else {
                let (raw_slice, _) = reader.read_expert_raw_bytes(&meta.tensor_name, exp_idx)?;
                if raw_slice.len() == self.raw_stride_bytes {
                    bank.buffer
                        .device_buffer()
                        .write_bytes(off_u64, &raw_slice)
                        .map_err(|err| {
                            Error::Compute(format!("streamed expert upload failed: {err}"))
                        })?;
                    raw_slice.len()
                } else {
                    let words = pack_le_u32_padded(&raw_slice);
                    let raw_bytes: &[u8] = bytemuck::cast_slice(&words);
                    bank.buffer
                        .device_buffer()
                        .write_bytes(off_u64, raw_bytes)
                        .map_err(|err| {
                            Error::Compute(format!("streamed padded expert upload failed: {err}"))
                        })?;
                    raw_bytes.len()
                }
            };
            if let Some(ref sc_vec) = meta.nvfp4_scales {
                let sc = *sc_vec
                    .get(exp_idx)
                    .ok_or_else(|| shape_err("streamed NVFP4 scale OOB".to_owned()))?;
                let sc_off = u64::try_from(checked_mul(victim, BYTES_PER_F32, "scale off")?)
                    .map_err(|err| shape_err(format!("scale off overflow: {err}")))?;
                self.scales
                    .device_buffer()
                    .write_bytes(sc_off, &sc.to_le_bytes())
                    .map_err(|err| {
                        Error::Compute(format!("streamed scale upload failed: {err}"))
                    })?;
            }
            if let Some(sm) = self.slots.get_mut(victim) {
                sm.occupant = Some(key);
                sm.last_used_tick = cur_tick;
            }
            self.resident_map.insert(key, victim);
            stats.misses = stats.misses.saturating_add(1);
            let uploaded_u64 = u64::try_from(uploaded)
                .map_err(|err| shape_err(format!("uploaded bytes overflow: {err}")))?;
            stats.uploaded_bytes = stats.uploaded_bytes.saturating_add(uploaded_u64);
            let id_u32 = u32::try_from(victim)
                .map_err(|err| shape_err(format!("victim slot overflow: {err}")))?;
            out_slots.push(id_u32);
        }
        Ok(out_slots)
    }

    fn pick_lru_unpinned(&self, pinned_tick: u64) -> Result<usize> {
        let mut best: Option<(usize, u64)> = None;
        for (idx, meta) in self.slots.iter().enumerate() {
            if meta.occupant.is_none() {
                return Ok(idx);
            }
            if meta.last_used_tick == pinned_tick {
                continue;
            }
            match best {
                None => best = Some((idx, meta.last_used_tick)),
                Some((_, old_tick)) if meta.last_used_tick < old_tick => {
                    best = Some((idx, meta.last_used_tick));
                }
                Some(_) => {}
            }
        }
        best.map(|(idx, _tick)| idx)
            .ok_or_else(|| Error::Compute("all streamed expert cache slots are pinned".to_owned()))
    }
}

/// Collection of dtype/shape-partitioned GPU expert LRU pools.
#[derive(Debug)]
pub(super) struct StreamedExpertCache {
    device: Arc<dyn ComputeDevice>,
    slots_per_pool: usize,
    max_binding_bytes: u64,
    pools: BTreeMap<PoolKey, ExpertSlotPool>,
    stats: InklingStreamedCacheStats,
}

impl StreamedExpertCache {
    pub(super) fn new(
        device: Arc<dyn ComputeDevice>,
        slots_per_pool: usize,
        max_binding_bytes: u64,
    ) -> Result<Self> {
        if slots_per_pool == ZERO_USIZE {
            return Err(Error::Config(
                "streamed expert cache slots_per_pool must be > 0".to_owned(),
            ));
        }
        Ok(Self {
            device,
            slots_per_pool,
            max_binding_bytes,
            pools: BTreeMap::new(),
            stats: InklingStreamedCacheStats::default(),
        })
    }

    pub(super) const fn stats(&self) -> InklingStreamedCacheStats {
        self.stats
    }

    pub(super) const fn reset_stats(&mut self) {
        self.stats.hits = 0;
        self.stats.misses = 0;
        self.stats.uploaded_bytes = 0;
    }

    pub(super) fn reset_contents(&mut self) {
        for pool in self.pools.values_mut() {
            pool.clear();
        }
        self.reset_stats();
    }

    pub(super) fn ensure_and_resolve(
        &mut self,
        reader: &InklingWeightReader,
        phys_layer: usize,
        is_down: bool,
        meta: &StreamedExpertMeta,
        expert_indices: &[u32],
    ) -> Result<(Vec<u32>, &ExpertSlotPool)> {
        if self.slots_per_pool == ZERO_USIZE || self.slots_per_pool < expert_indices.len() {
            return Err(Error::Config(format!(
                "streamed expert cache slots_per_pool ({}) must be > 0 and >= top_k ({})",
                self.slots_per_pool,
                expert_indices.len()
            )));
        }
        let key = PoolKey {
            dtype_key: dtype_ord_key(meta.dtype),
            out_features: meta.out_features,
            in_features: meta.in_features,
        };
        if !self.pools.contains_key(&key) {
            let pool = ExpertSlotPool::new(
                &self.device,
                self.slots_per_pool,
                meta.expert_stride_words,
                self.max_binding_bytes,
            )?;
            self.stats.pool_bytes = self.stats.pool_bytes.saturating_add(pool.pool_bytes);
            self.pools.insert(key, pool);
        }
        let pool = self
            .pools
            .get_mut(&key)
            .ok_or_else(|| shape_err("streamed pool disappeared".to_owned()))?;
        let slot_ids = pool.resolve_batch(
            reader,
            phys_layer,
            is_down,
            meta,
            expert_indices,
            &mut self.stats,
        )?;
        let pool_ref = self
            .pools
            .get(&key)
            .ok_or_else(|| shape_err("streamed pool ref missing".to_owned()))?;
        Ok((slot_ids, pool_ref))
    }
}

#[cfg(test)]
mod tests {
    use flm_ops::CpuDevice;
    use flm_safetensors::{
        GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, build_gguf_v3_bytes,
    };

    use super::*;
    use crate::arch::inkling::{
        GGUF_ARCH_INKLING2_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE, GGUF_KEY_BLOCK_COUNT,
        GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH, GGUF_KEY_EXPERT_COUNT,
        GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
        GGUF_KEY_FEED_FORWARD_LENGTH, GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_HEAD_COUNT,
        GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END,
        GGUF_KEY_LOOP_GATE_RANK, GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING,
        GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
        GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_VOCAB_SIZE,
    };

    fn tiny_unaligned_f32_reader() -> Result<InklingWeightReader> {
        const H: usize = 20;
        const INTER: usize = 10;
        const LAYERS: usize = 2;
        const EXPERTS: usize = 4;
        const TOP_K: usize = 2;
        const VOCAB: usize = 8;
        const QH: usize = 2;
        const KVH: usize = 1;
        const HD: usize = 16;
        const D_REL: usize = 8;
        const REL_EXT: usize = 2;
        const SCONV: usize = 2;
        const GATE_RANK: usize = 8;

        let meta = vec![
            (
                GGUF_KEY_GENERAL_ARCHITECTURE,
                GgufMetadataValue::String(GGUF_ARCH_INKLING2_LOOP.to_owned()),
            ),
            (GGUF_KEY_BLOCK_COUNT, GgufMetadataValue::U32(2)),
            (GGUF_KEY_CONTEXT_LENGTH, GgufMetadataValue::U32(32)),
            (GGUF_KEY_EMBEDDING_LENGTH, GgufMetadataValue::U32(20)),
            (GGUF_KEY_FEED_FORWARD_LENGTH, GgufMetadataValue::U32(10)),
            (
                GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH,
                GgufMetadataValue::U32(10),
            ),
            (GGUF_KEY_HEAD_COUNT, GgufMetadataValue::U32(2)),
            (GGUF_KEY_HEAD_COUNT_KV, GgufMetadataValue::U32(1)),
            (GGUF_KEY_KEY_LENGTH, GgufMetadataValue::U32(16)),
            (GGUF_KEY_RMS_EPSILON, GgufMetadataValue::F32(1.0e-6)),
            (GGUF_KEY_EXPERT_COUNT, GgufMetadataValue::U32(4)),
            (GGUF_KEY_EXPERT_USED_COUNT, GgufMetadataValue::U32(2)),
            (GGUF_KEY_LOOP_COUNT, GgufMetadataValue::U32(2)),
            (GGUF_KEY_LOOP_START, GgufMetadataValue::U32(1)),
            (GGUF_KEY_LOOP_END, GgufMetadataValue::U32(2)),
            (GGUF_KEY_LOOP_GATE_RANK, GgufMetadataValue::U32(8)),
            (GGUF_KEY_LOOP_VARYING, GgufMetadataValue::Bool(false)),
            (GGUF_KEY_VOCAB_SIZE, GgufMetadataValue::U32(8)),
            (GGUF_KEY_ROPE_DIMENSION_COUNT, GgufMetadataValue::U32(0)),
            (GGUF_KEY_SHORTCONV_L_CACHE, GgufMetadataValue::U32(2)),
            (GGUF_KEY_ATTN_RES_BLOCK_SIZE, GgufMetadataValue::U32(1)),
            (GGUF_KEY_RELATIVE_LENGTH, GgufMetadataValue::U32(8)),
            (GGUF_KEY_RELATIVE_EXTENT, GgufMetadataValue::U32(2)),
        ];

        let mut ts: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
        let mut push_f32 = |name: String, dims: &[usize], fill: f32| -> Result<()> {
            let numel: usize = dims.iter().product();
            let mut d64 = Vec::with_capacity(dims.len());
            for &d in dims {
                d64.push(u64::try_from(d).map_err(|err| shape_err(err.to_string()))?);
            }
            let bytes = bytemuck::cast_slice(&vec![fill; numel]).to_vec();
            ts.push((name, d64, GgufTensorType::F32, bytes));
            Ok(())
        };
        push_f32("token_embd.weight".to_owned(), &[H, VOCAB], 0.1)?;
        push_f32("token_embd_norm.weight".to_owned(), &[H], 1.0)?;
        push_f32("output.weight".to_owned(), &[H, VOCAB], 0.1)?;
        push_f32("output_norm.weight".to_owned(), &[H], 1.0)?;
        push_f32("output_res_query.weight".to_owned(), &[H], 0.1)?;
        for layer in 0..LAYERS {
            let p = |sfx: &str| format!("blk.{layer}.{sfx}");
            push_f32(p("attn_q.weight"), &[H, QH * HD], 0.1)?;
            push_f32(p("attn_k.weight"), &[H, KVH * HD], 0.1)?;
            push_f32(p("attn_v.weight"), &[H, KVH * HD], 0.1)?;
            push_f32(p("attn_gate.weight"), &[H, QH * HD], 0.1)?;
            push_f32(p("attn_output.weight"), &[QH * HD, H], 0.1)?;
            push_f32(p("attn_k_conv.weight"), &[SCONV, KVH * HD], 0.1)?;
            push_f32(p("attn_v_conv.weight"), &[SCONV, KVH * HD], 0.1)?;
            push_f32(p("attn_post_conv.weight"), &[SCONV, H], 0.1)?;
            push_f32(p("attn_q_clip.weight"), &[HD, QH], 1.0)?;
            push_f32(p("attn_rel.weight"), &[H, QH * D_REL], 0.1)?;
            push_f32(p("attn_rel_bias.weight"), &[D_REL, REL_EXT], 0.1)?;
            push_f32(p("attn_rel_clip.weight"), &[D_REL, QH], 1.0)?;
            push_f32(p("attn_sink_proj.weight"), &[H, QH], 0.1)?;
            push_f32(p("exp_probs_b.bias"), &[EXPERTS], 0.0)?;
            push_f32(p("ffn_gate_inp.weight"), &[H, EXPERTS], 0.1)?;
            push_f32(p("ffn_down_exps.weight"), &[INTER, H, EXPERTS], 0.2)?;
            push_f32(p("ffn_gate_up_exps.weight"), &[2 * INTER, H, EXPERTS], 0.2)?;
            push_f32(p("ffn_norm.weight"), &[H], 1.0)?;
            push_f32(p("ffn_post_conv.weight"), &[SCONV, H], 0.1)?;
            push_f32(p("ffn_res_query.weight"), &[H], 0.1)?;
            push_f32(p("attn_q_inp_norm.weight"), &[H], 1.0)?;
            push_f32(p("attn_k_inp_norm.weight"), &[H], 1.0)?;
            push_f32(p("attn_v_inp_norm.weight"), &[H], 1.0)?;
            push_f32(p("attn_k_conv_proj.weight"), &[H, SCONV * KVH], 0.1)?;
            push_f32(p("attn_v_conv_proj.weight"), &[H, SCONV * KVH], 0.1)?;
            push_f32(p("attn_res_query.weight"), &[H, 3], 0.1)?;
            if layer == 1 {
                push_f32(p("loop_msg_query.weight"), &[H, 4], 0.1)?;
                for tgt in ["q", "k", "v", "ffn"] {
                    push_f32(
                        format!("blk.{layer}.loop_{tgt}_ctrl_down.weight"),
                        &[2 * H, GATE_RANK],
                        0.1,
                    )?;
                    push_f32(
                        format!("blk.{layer}.loop_{tgt}_ctrl_forget.weight"),
                        &[GATE_RANK, H],
                        0.1,
                    )?;
                    push_f32(
                        format!("blk.{layer}.loop_{tgt}_ctrl_gain.weight"),
                        &[GATE_RANK, H],
                        0.1,
                    )?;
                }
            }
        }
        assert_eq!(TOP_K, 2);
        let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = ts
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
            .collect();
        let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?;
        let store = GgufMappedStore::from_vec(bytes)?;
        Ok(InklingWeightReader::Gguf(
            crate::modules::looped_core::gguf_loader::InklingGgufReader::from_store(store)?,
        ))
    }

    #[test]
    fn expert_slot_pool_aligns_stride_rejects_invalid_capacity_and_handles_duplicate_experts()
    -> Result<()> {
        let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let max_bind = dev.caps().max_storage_buffer_range;

        // Zero capacity fails loudly everywhere.
        assert!(matches!(
            ExpertSlotPool::new(&dev, 0, 200, max_bind),
            Err(Error::Config(_))
        ));
        assert!(matches!(
            StreamedExpertCache::new(Arc::clone(&dev), 0, max_bind),
            Err(Error::Config(_))
        ));

        // 200 words (800 B) must align up to 256 words (1024 B) on 256-byte alignment devices,
        // while keeping raw_stride_bytes == 800 B.
        let mut pool = ExpertSlotPool::new(&dev, 2, 200, max_bind)?;
        assert_eq!(pool.stride_words, 256);
        assert_eq!(pool.slot_stride_bytes, 1024);
        assert_eq!(pool.raw_stride_bytes, 800);

        let reader = tiny_unaligned_f32_reader()?;
        let meta = StreamedExpertMeta {
            tensor_name: "blk.0.ffn_down_exps.weight".to_owned(),
            dtype: GgufTensorType::F32,
            out_features: 20,
            in_features: 10,
            num_experts: 4,
            expert_stride_words: 200,
            nvfp4_scales: None,
        };
        let mut stats = InklingStreamedCacheStats::default();

        // top_k > capacity fails loudly.
        assert!(matches!(
            pool.resolve_batch(&reader, 0, true, &meta, &[0, 1, 2], &mut stats),
            Err(Error::Config(_))
        ));

        // Duplicate expert_idx [0, 0] must reuse a single slot without orphan duplicates.
        let dup_slots = pool.resolve_batch(&reader, 0, true, &meta, &[0, 0], &mut stats)?;
        assert_eq!(dup_slots, vec![0, 0]);
        assert_eq!(pool.resident_map.len(), 1);
        assert_eq!(
            pool.slots.iter().filter(|s| s.occupant.is_some()).count(),
            1
        );
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);

        // Subsequent evictions preserve exact bijective slots <-> resident_map invariant.
        let next_slots = pool.resolve_batch(&reader, 0, true, &meta, &[1, 2], &mut stats)?;
        assert_eq!(next_slots.len(), 2);
        assert_eq!(pool.resident_map.len(), 2);
        for (idx, sm) in pool.slots.iter().enumerate() {
            if let Some(occ) = sm.occupant {
                assert_eq!(pool.resident_map.get(&occ), Some(&idx));
            }
        }

        // StreamedExpertCache rejects slots < top_k and reset_stats preserves pool_bytes & slots.
        let mut small_cache = StreamedExpertCache::new(Arc::clone(&dev), 1, max_bind)?;
        assert!(matches!(
            small_cache.ensure_and_resolve(&reader, 0, true, &meta, &[0, 1]),
            Err(Error::Config(_))
        ));
        let mut cache = StreamedExpertCache::new(dev, 2, max_bind)?;
        let (first_ids, _pool_ref) = cache.ensure_and_resolve(&reader, 0, true, &meta, &[0, 0])?;
        assert_eq!(first_ids, vec![0, 0]);
        let pool_bytes = cache.stats().pool_bytes;
        assert!(pool_bytes > 0);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 1);
        cache.reset_stats();
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().uploaded_bytes, 0);
        assert_eq!(cache.stats().pool_bytes, pool_bytes);
        let (second_ids, _pool_ref2) =
            cache.ensure_and_resolve(&reader, 0, true, &meta, &[0, 0])?;
        assert_eq!(second_ids, vec![0, 0]);
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().hits, 2);
        Ok(())
    }
}
