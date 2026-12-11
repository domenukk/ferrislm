//! Persistent $O(1)$ GPU `DSA` Lightning Indexer key cache and recording (`L172.B.2`).

use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicU64, Ordering},
};

use flm_common::KvPrecision;
use flm_ops::{
    kernels::{
        gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout},
        rope::RopeParams,
    },
    registry::KernelRegistry,
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, DeviceAlloc, Dispatch, Stage, TypedBuffer,
};

use super::{MlaDims, MlaRecordBindings, MlaRecordKernels, NormParams, dim_u32, rope_theta_f32};
use crate::modules::{
    ComputeResultExt, ProjBindings, ProjDispatch, QuantProjBindings,
    gpu_weight_cache::{
        FNV_OFFSET_BASIS, WeakQuantBacking, dequantize_linear_to_f32, fnv_mix_f32_slice,
    },
    mla::{
        MlaAttention,
        cache::MlaKvCache,
        dsa::{DsaLightningIndexer, DsaSpec, IndexerKvCache},
    },
};

/// Scratch bindings for DSA Lightning Indexer Top-K scoring and selection (`L140.B.3`).
#[derive(Debug, Clone, Copy)]
pub struct MlaDsaScratchBindings<'a> {
    /// Query indexer scratch buffer `[H_I * d_I]`.
    pub q_idx: &'a dyn Binding,
    /// Per-head weight scratch buffer `[H_I]`.
    pub w_head: &'a dyn Binding,
    /// Contiguous persistent `f32` cached keys buffer `[capacity * d_I]` (`L172.B.2`).
    pub k_f32: &'a dyn Binding,
    /// Packed fp8 cached keys buffer `[seq_len * (d_I / 4)]`.
    pub k_fp8: &'a dyn Binding,
    /// Per-token fp8 scale buffer `[seq_len]`.
    pub k_scales: &'a dyn Binding,
    /// Per-token index score scratch buffer `[seq_len]`.
    pub scores: &'a dyn Binding,
    /// Selected Top-K positions output buffer `[min(seq_len, index_topk)]`.
    pub out_pos: &'a dyn Binding,
}

impl<'a> MlaDsaScratchBindings<'a> {
    /// Returns the 6-binding array used for DSA index score dispatches.
    #[must_use]
    pub const fn score_bindings(&self) -> [&'a dyn Binding; 6] {
        [
            self.q_idx,
            self.w_head,
            self.k_f32,
            self.k_fp8,
            self.k_scales,
            self.scores,
        ]
    }
}

/// Optional device-resident projection bindings for the DSA Lightning Indexer (`L158.C.2`).
#[derive(Debug, Clone, Copy)]
pub struct MlaDsaProjBindings<'a> {
    /// Query indexer projection (`wq_b`: `q_lora_rank -> H_I * d_I`).
    pub wq_b: QuantProjBindings<'a>,
    /// Key indexer projection (`wk`: `hidden_size -> d_I`).
    pub wk: QuantProjBindings<'a>,
    /// Key indexer `RMSNorm` weight (`k_norm`: `d_I`).
    pub k_norm: &'a dyn Binding,
    /// Per-head weight projection (`weights_proj`: `hidden_size -> H_I`).
    pub weights_proj: QuantProjBindings<'a>,
}

const F32_BYTES: usize = 4;
const SINGLE_ROW: u32 = 1;
const BLOCK_GRANULARITY_TOKEN: u32 = 1;
const MAX_CACHED_DSA_PREFILL_ENTRIES: usize = 32;
const DIM_DSA_Q_IDX: &str = "dsa_q_idx_dim";
const DIM_DSA_POS: &str = "dsa_pos";
const DIM_DSA_SEQ_LEN: &str = "dsa_seq_len";
const DIM_DSA_SELECTED: &str = "dsa_selected_count";
const DIM_DSA_PREFILL_TOKENS: &str = "dsa_prefill_tokens";
const DIM_DSA_HIDDEN: &str = "dsa_hidden_size";
const DIM_DSA_Q_RANK: &str = "dsa_q_lora_rank";
const ERR_INDEXER_SLOT_POISONED: &str = "MlaKvCache lazy_indexer_k_slot mutex poisoned";
const ERR_DSA_PREFILL_CACHE_POISONED: &str = "CACHED_DSA_PREFILL_WEIGHTS mutex poisoned";

static DSA_INDEXER_KEY_COPIES: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative number of GPU indexer key buffer copies recorded via
/// `MlaAttention::record_dsa_scratch_inputs` (`L172.B.2`).
#[must_use]
pub fn dsa_indexer_key_copy_count() -> u64 {
    DSA_INDEXER_KEY_COPIES.load(Ordering::Relaxed)
}

/// Resets the cumulative GPU indexer key buffer copy counter (`L172.B.2`).
pub fn reset_dsa_indexer_key_copy_count() {
    DSA_INDEXER_KEY_COPIES.store(0, Ordering::Relaxed);
}

fn record_single_key_copy(
    cmd: &mut CommandStream,
    src: &dyn Binding,
    src_offset_bytes: u64,
    dst: &dyn Binding,
    dst_offset_bytes: u64,
    size_bytes: u64,
) -> flm_common::Result<()> {
    DSA_INDEXER_KEY_COPIES.fetch_add(1, Ordering::Relaxed);
    cmd.copy_buffer_offsets(src, src_offset_bytes, dst, dst_offset_bytes, size_bytes)
        .compute()
}

struct UploadedDsaPrefillWeights {
    wq_b: TypedBuffer<f32>,
    wk: TypedBuffer<f32>,
    k_norm: TypedBuffer<f32>,
    weights_proj: TypedBuffer<f32>,
}

struct CachedDsaPrefillEntry {
    device: Weak<dyn ComputeDevice>,
    projs: [WeakQuantBacking; 3],
    norm_digest: u64,
    uploaded: Arc<UploadedDsaPrefillWeights>,
}

impl CachedDsaPrefillEntry {
    fn is_alive(&self) -> bool {
        self.device.strong_count() > 0 && self.projs.iter().all(WeakQuantBacking::is_alive)
    }

    fn matches(
        &self,
        dev_weak: &Weak<dyn ComputeDevice>,
        indexer: &DsaLightningIndexer,
        norm_digest: u64,
    ) -> bool {
        Weak::ptr_eq(&self.device, dev_weak)
            && self.norm_digest == norm_digest
            && self.projs[0].matches_linear(&indexer.wq_b)
            && self.projs[1].matches_linear(&indexer.wk)
            && self.projs[2].matches_linear(&indexer.weights_proj)
    }
}

static CACHED_DSA_PREFILL_WEIGHTS: Mutex<Vec<CachedDsaPrefillEntry>> = Mutex::new(Vec::new());

fn get_or_upload_dsa_prefill_weights(
    device: &Arc<dyn ComputeDevice>,
    indexer: &DsaLightningIndexer,
) -> flm_common::Result<Arc<UploadedDsaPrefillWeights>> {
    let dev_weak = Arc::downgrade(device);
    let norm_digest = fnv_mix_f32_slice(FNV_OFFSET_BASIS, &indexer.k_norm.weight);
    {
        let mut guard = CACHED_DSA_PREFILL_WEIGHTS.lock().map_err(|e| {
            flm_common::Error::Compute(format!("{ERR_DSA_PREFILL_CACHE_POISONED}: {e}"))
        })?;
        guard.retain(CachedDsaPrefillEntry::is_alive);
        if let Some(entry) = guard
            .iter()
            .find(|entry| entry.matches(&dev_weak, indexer, norm_digest))
        {
            return Ok(Arc::clone(&entry.uploaded));
        }
    }
    let dev = device.as_ref();
    let wq_b_f32 = dequantize_linear_to_f32(&indexer.wq_b);
    let wk_f32 = dequantize_linear_to_f32(&indexer.wk);
    let weights_proj_f32 = dequantize_linear_to_f32(&indexer.weights_proj);
    let uploaded = Arc::new(UploadedDsaPrefillWeights {
        wq_b: TypedBuffer::<f32>::storage_from(dev, &wq_b_f32).compute()?,
        wk: TypedBuffer::<f32>::storage_from(dev, &wk_f32).compute()?,
        k_norm: TypedBuffer::<f32>::storage_from(dev, &indexer.k_norm.weight).compute()?,
        weights_proj: TypedBuffer::<f32>::storage_from(dev, &weights_proj_f32).compute()?,
    });
    let projs = [
        WeakQuantBacking::from_linear(&indexer.wq_b),
        WeakQuantBacking::from_linear(&indexer.wk),
        WeakQuantBacking::from_linear(&indexer.weights_proj),
    ];
    let mut guard = CACHED_DSA_PREFILL_WEIGHTS.lock().map_err(|e| {
        flm_common::Error::Compute(format!("{ERR_DSA_PREFILL_CACHE_POISONED}: {e}"))
    })?;
    guard.retain(CachedDsaPrefillEntry::is_alive);
    if guard.len() >= MAX_CACHED_DSA_PREFILL_ENTRIES {
        guard.remove(0);
    }
    guard.push(CachedDsaPrefillEntry {
        device: dev_weak,
        projs,
        norm_digest,
        uploaded: Arc::clone(&uploaded),
    });
    drop(guard);
    Ok(uploaded)
}

type LazyIndexerSlot = (Weak<TypedBuffer<f32>>, usize, Arc<TypedBuffer<f32>>);

impl MlaKvCache {
    fn lock_lazy_indexer_slot(&self) -> std::sync::MutexGuard<'_, Option<LazyIndexerSlot>> {
        match self.lazy_indexer_k_slot.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("{ERR_INDEXER_SLOT_POISONED}: {poisoned}");
                poisoned.into_inner()
            }
        }
    }

    pub(crate) fn active_indexer_key_dim(&self) -> Option<usize> {
        if let Some(ref idx) = self.indexer_cache
            && idx.head_dim > 0
        {
            return Some(idx.head_dim);
        }
        {
            let guard = self.lock_lazy_indexer_slot();
            if let Some((_, dim, _)) = *guard
                && dim > 0
            {
                return Some(dim);
            }
        }
        if let Some(ref k_buf) = self.device_indexer_k_buf
            && self.max_seq_len > 0
        {
            let dim = k_buf.len().div_euclid(self.max_seq_len);
            if dim > 0 {
                return Some(dim);
            }
        }
        None
    }

    pub(crate) fn active_device_indexer_k_dim_and_buffer(
        &self,
    ) -> Option<(usize, Arc<TypedBuffer<f32>>)> {
        if !self.has_device_allocation() {
            return None;
        }
        if let Some(ref k_buf) = self.device_indexer_k_buf
            && let Some(dim) = self.active_indexer_key_dim()
        {
            return Some((dim, Arc::clone(k_buf)));
        }
        if let Some(ref kv_buf) = self.device_buffer {
            let guard = self.lock_lazy_indexer_slot();
            if let Some((ref kv_weak, dim, ref k_buf)) = *guard
                && Weak::ptr_eq(kv_weak, &Arc::downgrade(kv_buf))
            {
                return Some((dim, Arc::clone(k_buf)));
            }
        }
        None
    }

    pub(crate) fn has_unbacked_device_indexer_keys(&self, active_seq_len: usize) -> bool {
        if active_seq_len == 0 {
            return false;
        }
        let Some((_, _)) = self.active_device_indexer_k_dim_and_buffer() else {
            return false;
        };
        match self.indexer_cache.as_ref() {
            Some(idx) => idx.len() < active_seq_len,
            None => true,
        }
    }

    fn lock_lazy_dsa_work_slot(
        &self,
    ) -> std::sync::MutexGuard<
        '_,
        Option<(
            Weak<TypedBuffer<f32>>,
            crate::modules::mla::cache::DsaDeviceWorkBuffers,
        )>,
    > {
        match self.lazy_dsa_work_slot.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("{ERR_INDEXER_SLOT_POISONED}: {poisoned}");
                poisoned.into_inner()
            }
        }
    }

    /// Returns reusable device scratch buffers (`scores: [>= seq_len]`, `out_pos: [>= eff_topk]`)
    /// grown in power-of-two steps (`min 256` words) so `DSA` never allocates `O(seq_len)` slices
    /// from the fixed-capacity decode `ScratchArena` (`L201`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device buffer allocation fails.
    pub fn ensure_device_dsa_work_buffers(
        &self,
        context: &dyn ComputeDevice,
        seq_len: usize,
        eff_topk: usize,
    ) -> flm_common::Result<crate::modules::mla::cache::DsaDeviceWorkBuffers> {
        const MIN_DSA_SCORE_CAP: usize = 256;
        const MIN_DSA_TOPK_CAP: usize = 64;
        let need_scores = seq_len.max(1);
        let need_pos = eff_topk.max(1);
        let cur_kv_weak = match self.device_buffer.as_ref() {
            Some(buf) => Arc::downgrade(buf),
            None => Weak::new(),
        };
        let mut guard = self.lock_lazy_dsa_work_slot();
        let same_kv = guard.as_ref().is_some_and(|(kv_weak, _)| {
            self.device_buffer.is_none() || Weak::ptr_eq(kv_weak, &cur_kv_weak)
        });
        if same_kv
            && let Some((_, ref existing)) = *guard
            && existing.scores.len() >= need_scores
            && existing.out_pos.len() >= need_pos
        {
            return Ok(existing.clone());
        }
        let scores = if same_kv
            && let Some((_, ref existing)) = *guard
            && existing.scores.len() >= need_scores
        {
            Arc::clone(&existing.scores)
        } else {
            let cap = need_scores
                .max(MIN_DSA_SCORE_CAP)
                .checked_next_power_of_two()
                .unwrap_or(need_scores)
                .max(self.max_seq_len.min(need_scores.saturating_mul(2)));
            Arc::new(context.storage::<f32>(cap).compute()?)
        };
        let out_pos = if same_kv
            && let Some((_, ref existing)) = *guard
            && existing.out_pos.len() >= need_pos
        {
            Arc::clone(&existing.out_pos)
        } else {
            let cap = need_pos
                .max(MIN_DSA_TOPK_CAP)
                .checked_next_power_of_two()
                .unwrap_or(need_pos);
            Arc::new(context.storage::<u32>(cap).compute()?)
        };
        let built = crate::modules::mla::cache::DsaDeviceWorkBuffers { scores, out_pos };
        *guard = Some((cur_kv_weak, built.clone()));
        drop(guard);
        Ok(built)
    }

    pub(crate) fn reallocate_device_indexer_k_buffer(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
        indexer_dim: Option<usize>,
    ) -> flm_common::Result<()> {
        *self.lock_lazy_indexer_slot() = None;
        *self.lock_lazy_dsa_work_slot() = None;
        self.device_indexer_k_buf = match indexer_dim {
            Some(key_dim) => {
                let elems = max_seq_len.max(1).saturating_mul(key_dim.max(1));
                Some(Arc::new(context.storage::<f32>(elems).compute()?))
            }
            None => None,
        };
        Ok(())
    }

    pub(crate) fn prepare_device_indexer_reallocation(&mut self) {
        let keep_dim = self.active_indexer_key_dim();
        self.device_indexer_k_buf = None;
        *self.lock_lazy_indexer_slot() = None;
        *self.lock_lazy_dsa_work_slot() = None;
        if let Some(dim) = keep_dim
            && self.indexer_cache.is_none()
        {
            self.indexer_cache = Some(IndexerKvCache::new_f32(dim));
        }
    }

    /// Return (or lazily allocate and sync) the contiguous `[capacity, index_head_dim]` GPU key buffer
    /// for the `DSA` Lightning Indexer (`L172.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or initial host-to-device sync fails.
    pub fn ensure_device_indexer_k_buffer(
        &self,
        context: &dyn ComputeDevice,
        index_head_dim: usize,
    ) -> flm_common::Result<Arc<TypedBuffer<f32>>> {
        let key_dim = index_head_dim.max(1);
        let cap = self
            .max_seq_len
            .max(self.entries.len().saturating_add(1))
            .max(1);
        let needed = cap.saturating_mul(key_dim);
        if self.has_device_allocation()
            && let Some(ref k_buf) = self.device_indexer_k_buf
            && k_buf.len() >= needed
        {
            return Ok(Arc::clone(k_buf));
        }
        let mut guard = self
            .lazy_indexer_k_slot
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_INDEXER_SLOT_POISONED}: {e}")))?;
        let cur_kv_weak = match self.device_buffer.as_ref() {
            Some(buf) => Arc::downgrade(buf),
            None => Weak::new(),
        };
        if let Some((ref kv_weak, dim, ref existing)) = *guard
            && dim == key_dim
            && existing.len() >= needed
            && (self.device_buffer.is_none() || Weak::ptr_eq(kv_weak, &cur_kv_weak))
        {
            return Ok(Arc::clone(existing));
        }
        let new_buf = Arc::new(context.storage::<f32>(needed).compute()?);
        if let Some(ref idx_cache) = self.indexer_cache
            && !idx_cache.is_empty()
            && idx_cache.head_dim == key_dim
        {
            let host_keys = idx_cache.dequantize_all_f32();
            let write_elems = host_keys.len().min(needed);
            if let Some(slice) = host_keys.get(..write_elems)
                && !slice.is_empty()
            {
                new_buf.write_at(0, slice).compute()?;
            }
        }
        *guard = Some((cur_kv_weak, key_dim, Arc::clone(&new_buf)));
        drop(guard);
        Ok(new_buf)
    }

    /// Synchronize `seq_len` `DSA` Lightning Indexer keys `[start_pos..start_pos + seq_len]` from
    /// `self.indexer_cache` into the persistent GPU `device_indexer_k_buf` (`L172.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing the contiguous key range to the GPU buffer fails.
    pub fn sync_indexer_keys_range_to_device(
        &self,
        start_pos: usize,
        seq_len: usize,
    ) -> flm_common::Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let Some(ref idx_cache) = self.indexer_cache else {
            return Ok(());
        };
        let Some((key_dim, k_buf)) = self.active_device_indexer_k_dim_and_buffer() else {
            return Ok(());
        };
        if key_dim == 0 || idx_cache.head_dim != key_dim {
            return Ok(());
        }
        let max_rows = k_buf.len().div_euclid(key_dim);
        if start_pos >= max_rows || start_pos >= idx_cache.len() {
            return Ok(());
        }
        let end_pos = start_pos
            .saturating_add(seq_len)
            .min(max_rows)
            .min(idx_cache.len());
        let rows = end_pos.saturating_sub(start_pos);
        if rows == 0 {
            return Ok(());
        }
        let mut flat = vec![0.0_f32; rows.saturating_mul(key_dim)];
        for (offset, row_dst) in flat.chunks_exact_mut(key_dim).enumerate() {
            if !idx_cache.unpack_key_into(start_pos + offset, row_dst) {
                return Ok(());
            }
        }
        k_buf
            .write_at(start_pos.saturating_mul(key_dim), &flat)
            .compute()
    }

    pub(crate) fn sync_indexer_keys_from_device(&mut self, count: usize) -> flm_common::Result<()> {
        let Some((key_dim, k_buf)) = self.active_device_indexer_k_dim_and_buffer() else {
            return Ok(());
        };
        if key_dim == 0 {
            return Ok(());
        }
        let k_rows = count.min(k_buf.len().div_euclid(key_dim));
        if k_rows == 0 {
            return Ok(());
        }
        let mut k_flat = vec![0.0_f32; k_rows.saturating_mul(key_dim)];
        k_buf.read_into_at(0, &mut k_flat).compute()?;
        let precision = match self.indexer_cache.as_ref() {
            Some(existing) => existing.precision,
            None => KvPrecision::F32,
        };
        let mut rebuilt = IndexerKvCache::new(key_dim, precision);
        for key_row in k_flat.chunks_exact(key_dim) {
            rebuilt.push(key_row);
        }
        self.indexer_cache = Some(rebuilt);
        Ok(())
    }

    pub(crate) fn reset_device_indexer_k_buffer(&self) -> flm_common::Result<()> {
        if let Some(ref k_buf) = self.device_indexer_k_buf {
            k_buf.fill(0.0).compute()?;
        }
        let k_lazy = self
            .lock_lazy_indexer_slot()
            .as_ref()
            .map(|(_, _, k)| Arc::clone(k));
        if let Some(k_buf) = k_lazy {
            k_buf.fill(0.0).compute()?;
        }
        let work_lazy = self
            .lock_lazy_dsa_work_slot()
            .as_ref()
            .map(|(_, w)| w.clone());
        if let Some(work) = work_lazy {
            work.scores.fill(0.0).compute()?;
            work.out_pos.fill(0).compute()?;
        }
        Ok(())
    }
}

impl MlaAttention {
    const fn dsa_spec(&self) -> DsaSpec {
        match self.dsa_indexer.as_ref() {
            Some(idx) => idx.spec,
            None => DsaSpec::deepseek_v32_default(),
        }
    }

    /// Populate `dsa_scratch.{q_idx, w_head}` and append ONLY the current step `pos` key row into
    /// `dsa_scratch.k_f32` (`O(1)` single row copy, zero `0..pos` copy loop, `L172.B.2`).
    pub(crate) fn record_dsa_scratch_inputs(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dsa_scratch: &MlaDsaScratchBindings<'_>,
        dims: MlaDims,
        seq_len_usize: usize,
    ) -> flm_common::Result<()> {
        let spec = self.dsa_spec();
        let key_bytes = (spec.key_dim().saturating_mul(F32_BYTES)) as u64;
        let pos_usize = seq_len_usize.saturating_sub(1);
        let pos_u64 = pos_usize as u64;

        if let Some(dsa_proj) = kernels.dsa_proj {
            let q_idx_dim = dim_u32(spec.query_total_dim(), DIM_DSA_Q_IDX)?;
            let pos_u32 = dim_u32(pos_usize, DIM_DSA_POS)?;
            let (k_out, needs_row_append) = match kernels.dsa_k_step {
                Some(k_step) => (k_step, true),
                None if seq_len_usize <= 1 => (dsa_scratch.k_f32, false),
                None => (bindings.scratch.kv_a, true),
            };
            let projs = [
                ProjDispatch {
                    proj: ProjBindings::base(dsa_proj.wq_b),
                    lora: None,
                    input: bindings.scratch.q_normed,
                    output: dsa_scratch.q_idx,
                    in_features: dims.q_rank,
                    out_features: q_idx_dim,
                },
                ProjDispatch {
                    proj: ProjBindings::base(dsa_proj.weights_proj),
                    lora: None,
                    input: bindings.in_x,
                    output: dsa_scratch.w_head,
                    in_features: dims.hidden,
                    out_features: spec.index_n_heads,
                },
                ProjDispatch {
                    proj: ProjBindings::base(dsa_proj.wk),
                    lora: None,
                    input: bindings.in_x,
                    output: k_out,
                    in_features: dims.hidden,
                    out_features: spec.index_head_dim,
                },
            ];
            ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.lora_scratch,
                &projs,
            )?;
            let eps = match self.dsa_indexer.as_ref() {
                Some(idx) => idx.k_norm.eps,
                None => self.kv_a_layernorm.eps,
            };
            let k_norm_params = NormParams {
                hidden_dim: spec.index_head_dim,
                eps,
            };
            cmd.dispatch_with(
                kernels.rmsnorm_inplace,
                Dispatch::x(SINGLE_ROW),
                &[k_out, dsa_proj.k_norm],
                bytemuck::bytes_of(&k_norm_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
            let raw_theta = match self.dsa_indexer.as_ref() {
                Some(idx) => idx.rope_theta,
                None => self.rope_theta,
            };
            let theta_f32 = rope_theta_f32(raw_theta);
            if let Some(idx) = self.dsa_indexer.as_ref()
                && let Some(custom) = idx.custom_rope.as_deref()
            {
                let layout = match custom.style {
                    flm_common::RopeStyle::Interleaved => {
                        flm_ops::kernels::rope::RopeLayout::Interleaved
                    }
                    flm_common::RopeStyle::Neox => flm_ops::kernels::rope::RopeLayout::NeoX,
                };
                let rope_k = crate::modules::gqa::rope_cache::rope_table_kernel(
                    cmd.device(),
                    flm_common::DType::F32,
                    layout,
                )?;
                let inv_buf = custom
                    .device_inv_freqs
                    .buffer_for(cmd.device(), &custom.inv_freqs)?;
                let rotary_u32 = dim_u32(custom.rotary_dim, "dsa_rotary_dim")?;
                let q_rope = RopeParams::table(
                    (SINGLE_ROW, spec.index_n_heads, spec.index_head_dim),
                    pos_u32,
                    rotary_u32,
                    (theta_f32, custom.attention_scaling),
                );
                cmd.dispatch_with(
                    rope_k.as_ref(),
                    Dispatch::new(SINGLE_ROW, spec.index_n_heads, SINGLE_ROW),
                    &[dsa_scratch.q_idx, &inv_buf],
                    bytemuck::bytes_of(&q_rope),
                )
                .compute()?;
                let k_rope = RopeParams::table(
                    (SINGLE_ROW, SINGLE_ROW, spec.index_head_dim),
                    pos_u32,
                    rotary_u32,
                    (theta_f32, custom.attention_scaling),
                );
                cmd.dispatch_with(
                    rope_k.as_ref(),
                    Dispatch::x(SINGLE_ROW),
                    &[k_out, &inv_buf],
                    bytemuck::bytes_of(&k_rope),
                )
                .compute()?;
            } else {
                let mut q_rope = RopeParams::linear(
                    SINGLE_ROW,
                    spec.index_n_heads,
                    spec.index_head_dim,
                    pos_u32,
                    theta_f32,
                );
                q_rope.mrope_section_0 = spec.index_head_dim;
                cmd.dispatch_with(
                    kernels.rope,
                    Dispatch::new(SINGLE_ROW, spec.index_n_heads, SINGLE_ROW),
                    &[dsa_scratch.q_idx],
                    bytemuck::bytes_of(&q_rope),
                )
                .compute()?;
                let mut k_rope = RopeParams::linear(
                    SINGLE_ROW,
                    SINGLE_ROW,
                    spec.index_head_dim,
                    pos_u32,
                    theta_f32,
                );
                k_rope.mrope_section_0 = spec.index_head_dim;
                cmd.dispatch_with(
                    kernels.rope,
                    Dispatch::x(SINGLE_ROW),
                    &[k_out],
                    bytemuck::bytes_of(&k_rope),
                )
                .compute()?;
            }
            if needs_row_append && key_bytes > 0 {
                cmd.barrier(Stage::Compute, Stage::Transfer).compute()?;
                record_single_key_copy(
                    cmd,
                    k_out,
                    0,
                    dsa_scratch.k_f32,
                    pos_u64.saturating_mul(key_bytes),
                    key_bytes,
                )?;
                return cmd.barrier(Stage::Transfer, Stage::Compute).compute();
            }
            return cmd.barrier_compute().compute();
        }

        let q_copy = ((spec.query_total_dim().saturating_mul(F32_BYTES)) as u64)
            .min(u64::from(dims.q_full).saturating_mul(F32_BYTES as u64));
        let w_copy = u64::from(spec.index_n_heads)
            .saturating_mul(F32_BYTES as u64)
            .min(u64::from(dims.q_rank).saturating_mul(F32_BYTES as u64));
        let latent_bytes = u64::from(dims.latent).saturating_mul(F32_BYTES as u64);
        let copy_key_bytes = key_bytes.min(latent_bytes);
        cmd.barrier(Stage::Compute, Stage::Transfer).compute()?;
        if q_copy > 0 {
            cmd.copy_buffer_offsets(bindings.scratch.q_full, 0, dsa_scratch.q_idx, 0, q_copy)
                .compute()?;
        }
        if w_copy > 0 {
            cmd.copy_buffer_offsets(bindings.norms.q_a, 0, dsa_scratch.w_head, 0, w_copy)
                .compute()?;
        }
        if copy_key_bytes > 0 {
            record_single_key_copy(
                cmd,
                bindings.kv_cache,
                pos_u64.saturating_mul(latent_bytes),
                dsa_scratch.k_f32,
                pos_u64.saturating_mul(key_bytes),
                copy_key_bytes,
            )?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute).compute()
    }

    /// Record `num_tokens` `DSA` Lightning Indexer key projections (`wk` + `RMSNorm` + `RoPE`)
    /// directly onto `cmd` from device-resident `x_batch_buf` and append them into persistent
    /// `k_cache_buf` at `[start_pos..start_pos + num_tokens]` with zero host bounce (`L172.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shape conversion, cached weight upload, or command recording fails.
    pub fn prefill_dsa_indexer_keys_gpu(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        (x_batch_buf, k_scratch_buf, k_cache_buf): (&dyn Binding, &dyn Binding, &dyn Binding),
        (start_pos, num_tokens): (usize, usize),
    ) -> flm_common::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let Some(ref indexer) = self.dsa_indexer else {
            return Ok(());
        };
        let uploaded = get_or_upload_dsa_prefill_weights(cmd.device(), indexer)?;
        let key_dim = indexer.spec.key_dim();
        let m_u32 = dim_u32(num_tokens, DIM_DSA_PREFILL_TOKENS)?;
        let k_u32 = dim_u32(self.hidden_size, DIM_DSA_HIDDEN)?;
        let n_u32 = indexer.spec.index_head_dim;
        let start_pos_u32 = dim_u32(start_pos, DIM_DSA_POS)?;

        let gemm_params = GemmF32Params {
            m: m_u32,
            n: n_u32,
            k: k_u32,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            registry.gemm_f32.as_ref(),
            Dispatch::xy(
                n_u32.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[x_batch_buf, &uploaded.wk, k_scratch_buf],
            bytemuck::bytes_of(&gemm_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let norm_params = NormParams {
            hidden_dim: n_u32,
            eps: indexer.k_norm.eps,
        };
        cmd.dispatch_with(
            registry.rmsnorm_inplace.as_ref(),
            Dispatch::linear(m_u32),
            &[k_scratch_buf, &uploaded.k_norm],
            bytemuck::bytes_of(&norm_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let theta_f32 = rope_theta_f32(indexer.rope_theta);
        let mut rope_params =
            RopeParams::linear(m_u32, SINGLE_ROW, n_u32, start_pos_u32, theta_f32);
        rope_params.mrope_section_0 = n_u32;
        cmd.dispatch_with(
            registry.rope_interleaved.as_ref(),
            Dispatch::new(m_u32, SINGLE_ROW, SINGLE_ROW),
            &[k_scratch_buf],
            bytemuck::bytes_of(&rope_params),
        )
        .compute()?;

        let byte_offset = (start_pos.saturating_mul(key_dim).saturating_mul(F32_BYTES)) as u64;
        let copy_bytes = (num_tokens.saturating_mul(key_dim).saturating_mul(F32_BYTES)) as u64;
        cmd.barrier(Stage::Compute, Stage::Transfer).compute()?;
        cmd.copy_buffer_offsets(k_scratch_buf, 0, k_cache_buf, byte_offset, copy_bytes)
            .compute()?;
        cmd.barrier(Stage::Transfer, Stage::Compute).compute()
    }

    /// Record batched `DSA` Lightning Indexer query (`wq_b` + `RoPE`) and head-weight
    /// (`weights_proj`) projections across `num_tokens` rows onto `cmd` (`L172.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shape conversion, cached weight upload, or command recording fails.
    pub fn prefill_dsa_queries_and_weights_gpu(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        (q_normed_buf, x_normed_buf): (&dyn Binding, &dyn Binding),
        (q_idx_batch_buf, w_head_batch_buf): (&dyn Binding, &dyn Binding),
        (start_pos, num_tokens): (usize, usize),
    ) -> flm_common::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let Some(ref indexer) = self.dsa_indexer else {
            return Ok(());
        };
        let uploaded = get_or_upload_dsa_prefill_weights(cmd.device(), indexer)?;
        let spec = indexer.spec;
        let m_u32 = dim_u32(num_tokens, DIM_DSA_PREFILL_TOKENS)?;
        let q_rank_u32 = dim_u32(self.q_a_layernorm.dim, DIM_DSA_Q_RANK)?;
        let q_idx_dim_u32 = dim_u32(spec.query_total_dim(), DIM_DSA_Q_IDX)?;
        let hidden_u32 = dim_u32(self.hidden_size, DIM_DSA_HIDDEN)?;
        let start_pos_u32 = dim_u32(start_pos, DIM_DSA_POS)?;

        let q_gemm = GemmF32Params {
            m: m_u32,
            n: q_idx_dim_u32,
            k: q_rank_u32,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            registry.gemm_f32.as_ref(),
            Dispatch::xy(
                q_idx_dim_u32.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[q_normed_buf, &uploaded.wq_b, q_idx_batch_buf],
            bytemuck::bytes_of(&q_gemm),
        )
        .compute()?;

        let w_gemm = GemmF32Params {
            m: m_u32,
            n: spec.index_n_heads,
            k: hidden_u32,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            registry.gemm_f32.as_ref(),
            Dispatch::xy(
                spec.index_n_heads.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[x_normed_buf, &uploaded.weights_proj, w_head_batch_buf],
            bytemuck::bytes_of(&w_gemm),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let theta_f32 = rope_theta_f32(indexer.rope_theta);
        let mut q_rope = RopeParams::linear(
            m_u32,
            spec.index_n_heads,
            spec.index_head_dim,
            start_pos_u32,
            theta_f32,
        );
        q_rope.mrope_section_0 = spec.index_head_dim;
        cmd.dispatch_with(
            registry.rope_interleaved.as_ref(),
            Dispatch::new(m_u32, spec.index_n_heads, SINGLE_ROW),
            &[q_idx_batch_buf],
            bytemuck::bytes_of(&q_rope),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    /// Record the `DSA` Lightning Indexer GPU score and Top-K selection kernels (`L137.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if command recording or barrier submission fails.
    pub fn record_dsa_indexer_topk(
        &self,
        cmd: &mut CommandStream,
        kernels: (&dyn ComputeKernel, &dyn ComputeKernel),
        score_bindings: [&dyn Binding; 6],
        out_positions: &dyn Binding,
        seq_len: usize,
        use_fp8_cache: bool,
    ) -> flm_common::Result<u32> {
        let (score_kernel, topk_kernel) = kernels;
        let spec = self.dsa_spec();
        let seq_len_u32 = dim_u32(seq_len, DIM_DSA_SEQ_LEN)?;
        let score_params = crate::modules::mla::dsa::DsaIndexScoreParams {
            seq_len: seq_len_u32,
            index_n_heads: spec.index_n_heads,
            index_head_dim: spec.index_head_dim,
            use_fp8_cache: u32::from(use_fp8_cache),
        };
        crate::modules::mla::dsa::record_dsa_index_score(
            cmd,
            score_kernel,
            score_bindings,
            score_params,
        )?;
        let selected_count_u32 = dim_u32(spec.effective_topk(seq_len), DIM_DSA_SELECTED)?;
        let topk_params = crate::modules::mla::dsa::DsaTopkSelectParams {
            seq_len: seq_len_u32,
            index_topk: spec.index_topk,
            block_granularity: BLOCK_GRANULARITY_TOKEN,
            pad0: 0,
        };
        crate::modules::mla::dsa::record_dsa_topk_select(
            cmd,
            topk_kernel,
            score_bindings[5],
            out_positions,
            topk_params,
        )?;
        Ok(selected_count_u32)
    }

    /// Compile both `DSA` Lightning Indexer GPU shaders (`dsa_index_score.tmpl.wgsl` and
    /// `dsa_topk_select.tmpl.wgsl`) on `device` (`L137.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if either shader fails template expansion or compilation.
    pub fn compile_dsa_indexer_kernels(
        device: &dyn ComputeDevice,
    ) -> flm_common::Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
        Ok((
            crate::modules::mla::dsa::compile_dsa_index_score_kernel(device)?,
            crate::modules::mla::dsa::compile_dsa_topk_select_kernel(device)?,
        ))
    }

    /// Compile and dispatch the `DSA` Lightning Indexer score and Top-K selection pipeline on `device`
    /// via [`Self::record_dsa_indexer_topk`] (`L137.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel compilation, buffer allocation, command recording, or readback fails.
    pub fn execute_dsa_indexer_topk_gpu(
        &self,
        device: &Arc<dyn ComputeDevice>,
        q_idx: &[f32],
        w_head: &[f32],
        indexer_cache: &IndexerKvCache,
    ) -> flm_common::Result<Vec<u32>> {
        let seq_len = indexer_cache.len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        let (score_kernel, topk_kernel) = Self::compile_dsa_indexer_kernels(device.as_ref())?;
        let spec = self.dsa_spec();
        let eff_k = spec.effective_topk(seq_len).max(1);
        let dev = device.as_ref();
        let q_buf = TypedBuffer::<f32>::storage_from(dev, q_idx).compute()?;
        let w_buf = TypedBuffer::<f32>::storage_from(dev, w_head).compute()?;
        let use_fp8 = indexer_cache.precision == KvPrecision::Fp8E4m3;
        let f32_host = if use_fp8 {
            vec![0.0_f32; 1]
        } else {
            indexer_cache.dequantize_all_f32()
        };
        let (fp8_words, fp8_scales) = if use_fp8 {
            indexer_cache.packed_fp8_words_and_scales()
        } else {
            (vec![0_u32; 1], vec![1.0_f32; 1])
        };
        let key_f32_buf = TypedBuffer::<f32>::storage_from(dev, &f32_host).compute()?;
        let key_packed_buf = TypedBuffer::<u32>::storage_from(dev, &fp8_words).compute()?;
        let k_scale_buf = TypedBuffer::<f32>::storage_from(dev, &fp8_scales).compute()?;
        let scores_buf = TypedBuffer::<f32>::storage(dev, seq_len).compute()?;
        let out_pos_buf = TypedBuffer::<u32>::storage(dev, eff_k).compute()?;
        let dsa_scratch = MlaDsaScratchBindings {
            q_idx: &q_buf,
            w_head: &w_buf,
            k_f32: &key_f32_buf,
            k_fp8: &key_packed_buf,
            k_scales: &k_scale_buf,
            scores: &scores_buf,
            out_pos: &out_pos_buf,
        };
        let mut cmd = CommandStream::recording(Arc::clone(device)).compute()?;
        let selected_count = self.record_dsa_indexer_topk(
            &mut cmd,
            (score_kernel.as_ref(), topk_kernel.as_ref()),
            dsa_scratch.score_bindings(),
            dsa_scratch.out_pos,
            seq_len,
            use_fp8,
        )?;
        cmd.submit_and_wait().compute()?;
        let mut positions = out_pos_buf.read().compute()?;
        positions.truncate(selected_count as usize);
        Ok(positions)
    }
}
