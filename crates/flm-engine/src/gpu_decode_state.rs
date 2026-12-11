//! GPU resources and device memory allocations for single-token decode execution.

use std::sync::Arc;

use flm_common::{ExpertBundleLayout, memory_budget::DEFAULT_ANCHOR_RING_CAPACITY};
use flm_model::model::{GraphWeights, Model, ScratchRegionPool};
use flm_ops::registry::KernelRegistry;
use gpu_compute::{CommandStream, ComputeKernel, DeviceError, TypedBuffer};

pub use crate::device_anchor_ring::{DeviceAnchorRing, DeviceAnchorSlot, DeviceKdaLayerBuffers};
use crate::state::{
    CLIP_COUNTER_INIT, CommandStreamSlot, MIN_HISTORY_TOKEN_CAPACITY, PendingUnpinStack,
    RouterReadbackState, SINGLE_WORD_CAPACITY,
};

/// GPU resources and device memory allocations for single-token decode execution.
#[derive(Debug)]
pub struct GpuDecodeState {
    /// Reusable primary command list for layer dispatches.
    /// Declared first so any in-flight command buffer waits before device buffers are dropped.
    pub cmd_primary: CommandStreamSlot,
    /// Reusable secondary command list for pre-repair overlapped layer dispatches (`L100.C.1`, `L100.C.2`).
    pub cmd_secondary: CommandStreamSlot,
    /// Compiled kernel registry.
    pub kernels: Arc<KernelRegistry>,
    /// Device-resident weights cache.
    pub weights: Arc<GraphWeights>,
    /// Residual stream buffer `h`, holding intermediate activations across layers.
    pub h_buf: TypedBuffer<f32>,
    /// Scratch activation arena suballocated within each layer for GEMV/attention intermediates.
    pub arena: TypedBuffer<u32>,
    /// Per-sub-region stand-in for [`Self::arena`] on backends that forbid aliased bindings.
    pub scratch_regions: ScratchRegionPool,
    /// Final token vocabulary logits buffer.
    pub out_logits_buf: TypedBuffer<f32>,
    /// Host-readable router indices and weights readback state.
    pub router: RouterReadbackState,
    /// Dedicated device buffer for resident expert slot indices before repair wait (`L100.C.1`).
    pub router_resident_indices: TypedBuffer<u32>,
    /// Dedicated device buffer for resident expert weights before repair wait (`L100.C.1`).
    pub router_resident_weights: TypedBuffer<f32>,
    /// Dedicated device buffer for missing expert slot indices after repair wait (`L100.C.1`).
    pub router_missing_indices: TypedBuffer<u32>,
    /// Dedicated device buffer for missing expert weights after repair wait (`L100.C.1`).
    pub router_missing_weights: TypedBuffer<f32>,
    /// Atomic counter buffer for GPU NaN and hidden clipping clamp guard (Trap T1 / L23.4).
    pub clip_counter_buf: TypedBuffer<u32>,
    /// Single-token input token ID buffer for GPU `embed_gather_4bit` dispatch.
    pub in_token_id_buf: TypedBuffer<u32>,
    /// Single-token greedy argmax result buffer (Trap T11 / L13.45).
    pub out_token_id_buf: TypedBuffer<u32>,
    /// Slot indirection table: maps each layer's expert ID to its assigned slot in `SlotPool`.
    pub expert_to_slot_buf: TypedBuffer<u32>,
    /// Packed byte layout of one streamed expert bundle, or `None` for dense models.
    pub expert_bundle: Option<ExpertBundleLayout>,
    /// Reusable zero-allocation sampling workspace (`L37.1`, `L38.D1-D4`).
    pub sampling_workspace: std::sync::Mutex<crate::sampling::SamplingWorkspace>,
    /// Stack-allocated deferred unpin buffer for in-flight `MoE` layers (`L38.D5`).
    pub pending_unpin_stack: std::sync::Mutex<Option<PendingUnpinStack>>,
    /// Whether greedy argmax 4-byte readback fast path is active (`L38.C1`).
    pub greedy_decode: std::sync::atomic::AtomicBool,
    /// Whether full logits readback and host `summarize` are enabled for debug introspection (`L38.C1-C2`).
    pub debug_introspect_logits: std::sync::atomic::AtomicBool,
    /// Pointer of the last logits buffer populated via 4-byte GPU argmax readback.
    pub last_fast_logits_ptr: std::sync::atomic::AtomicUsize,
    /// Length of the last logits buffer populated via 4-byte GPU argmax readback.
    pub last_fast_logits_len: std::sync::atomic::AtomicUsize,
    /// Last token index written into the fast logits buffer.
    pub last_fast_argmax_idx: std::sync::atomic::AtomicUsize,
    /// Host-writable device buffer holding deduplicated token history for GPU repetition penalty (`L37.2`).
    pub history_tokens_buf: TypedBuffer<u32>,
    /// Compiled GPU stochastic sampling kernel (`L37.2`, `L38.C3`).
    pub stochastic_sample_kernel: Arc<dyn ComputeKernel>,
    /// Device buffer receiving resolved `slot_id`s from `router_resolve_slots_kernel` (`L75.H.1`).
    pub router_slots_buf: TypedBuffer<u32>,
    /// Device buffer receiving `[miss_mask, chunk_mask_lo, chunk_mask_hi]` from `router_resolve_slots_kernel` (`L75.H.1`).
    pub router_masks_buf: TypedBuffer<u32>,
    /// Dedicated device token state buffer for on-GPU `sample_reduce`.
    pub device_token_state_buf: TypedBuffer<u32>,
    /// Compiled GPU `router_resolve_slots_kernel` (`L75.H.1`).
    pub router_resolve_kernel: Arc<dyn ComputeKernel>,
    /// Last `DeviceResidencyLut` generation uploaded into `expert_to_slot_buf` (`L75.H.1`).
    pub synced_lut_generation: std::sync::atomic::AtomicU64,
    /// Active sampling options for GPU finalization (`L37.2`).
    pub sampling_options: std::sync::Mutex<Option<crate::sampling::SamplingOptions>>,
    /// Whether CPU logits readback is required for custom schema/processor constraints.
    pub cpu_logits_required: std::sync::atomic::AtomicBool,
    /// Prerouter device stage for in-stream prerouter evaluation (`L100.B.1`, `L100.B.3`).
    pub prerouter: Option<Arc<crate::prerouter_device::DevicePrerouterStage>>,
    /// End-of-token 832-byte `TokenRoutingSummary` readback buffer (`208` `u32` words = `832 B`, `L103.B.1`).
    pub token_routing_summary_buf: TypedBuffer<u32>,
    /// 3-window miss mask buffer (`W0 = 1..7`, `W1 = 8..15`, `W2 = 16..23`) for `StreamMode::Verify` (`L103.B.1`).
    pub window_miss_mask_buf: TypedBuffer<u32>,
    /// Window-entry activation checkpoint buffer `h_a` (`6 KiB` on `edge0-8b`) for `StreamMode::Verify` (`L103.B.1`).
    pub h_a_checkpoint_buf: TypedBuffer<f32>,
    /// Current token GPU router top-k indices (`[num_layers, top_k]`, `L103.E.1`).
    pub moe_topk_idx: TypedBuffer<u32>,
    /// Previous token GPU router top-k indices (`[num_layers, top_k]`, `L103.E.1`).
    pub prev_token_topk_idx: TypedBuffer<u32>,
    /// Fused `ResidualGateCascade` stage for Layer 0 ($`h_0` \to `L_1..L_3`$) and Layer 3 ($`h_3` \to `L_4..L_7`$) lookahead (`L103.D.1`).
    pub residual_gate_cascade: Option<Arc<crate::prerouter_device::DeviceResidualGateCascade>>,
    /// Reusable GPU prefill/streaming-MoE scratch buffers cached across chunks and decode steps.
    pub(crate) prefill_scratch:
        std::sync::Mutex<Option<crate::prefill::gpu_batched::GpuPrefillScratch>>,
    /// Reusable GPU multi-session lockstep scratch buffers (`L180.E`).
    pub(crate) lockstep_scratch:
        std::sync::Mutex<Option<crate::decode::lockstep_gpu::LockstepGpuScratch>>,
    /// Reusable GPU batched speculative verification scratch buffers (`L180.E`).
    pub(crate) spec_verify_scratch:
        std::sync::Mutex<Option<crate::speculative::gpu_verify::GpuBatchVerifyBuffers>>,
    /// Device-resident anchor ring for zero-host-sync recurrent state and KV rollback (`L153.B.1`).
    pub anchor_ring: std::sync::Mutex<DeviceAnchorRing>,
    /// Session-lifetime reusable pool of GPU KDA snapshot buffers for `StreamMode::Verify` windows.
    pub(crate) kda_window_snapshot_pool:
        std::sync::Mutex<crate::state_machine::record::kda_snapshot::KdaWindowSnapshotPool>,
}

impl GpuDecodeState {
    /// Scratch activation arena capacity in 32-bit words (256 Ki words = 1 MiB).
    pub const DEFAULT_ARENA_WORDS: usize = 256 * 1024;

    /// Computes the worst-case single-token decode activation arena size (in 32-bit words)
    /// for `model`, including maximum split-K MLA attention partials (`MLA_SPLITK_MAX_SPLITS`)
    /// plus full MLP / MoE `expert_out` headroom so long-context decode never exhausts the arena.
    #[must_use]
    pub fn required_arena_words_for_model(model: &Model) -> usize {
        let mut max_mla_heads = 0usize;
        let mut extra_layer_words = 0usize;
        for layer in &model.layers {
            let mut layer_extra = 0usize;
            if let flm_model::model::AttentionModule::Mla(mla) = &layer.attention {
                max_mla_heads = max_mla_heads.max(mla.num_heads);
                let gate_w = mla.g_proj.as_ref().map_or(0, |g| g.out_features);
                let kv_norm_w = if mla.kv_a_layernorm.has_lowrank_gate() {
                    mla.kv_a_layernorm.dim
                } else {
                    0
                };
                let dsa_w = mla.dsa_indexer.as_ref().map_or(0, |idx| {
                    idx.spec
                        .query_total_dim()
                        .saturating_add(idx.spec.index_n_heads as usize)
                        .saturating_add(idx.spec.key_dim().saturating_mul(2))
                });
                layer_extra = layer_extra
                    .saturating_add(gate_w.saturating_add(kv_norm_w).saturating_add(dsa_w));
            }
            if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
                && (moe.swiglu_limit > 0.0
                    || moe.effective_swiglu_variant().is_custom()
                    || moe.has_expert_biases())
            {
                let clamped_w = moe
                    .top_k
                    .saturating_mul(2)
                    .saturating_mul(moe.moe_intermediate_size)
                    .saturating_add(moe.shared_gate_proj.out_features);
                layer_extra = layer_extra.saturating_add(clamped_w);
            }
            extra_layer_words = extra_layer_words.max(layer_extra);
        }
        Self::required_arena_words_for_mla_heads(max_mla_heads).saturating_add(extra_layer_words)
    }

    /// Pure sizing helper computing decode arena capacity (in 32-bit words) for `max_mla_heads`.
    #[must_use]
    pub const fn required_arena_words_for_mla_heads(max_mla_heads: usize) -> usize {
        if max_mla_heads == 0 {
            return Self::DEFAULT_ARENA_WORDS;
        }
        let splitk_words = flm_ops::kernels::mla::MLA_SPLITK_MAX_SPLITS
            .saturating_mul(max_mla_heads)
            .saturating_mul(flm_ops::kernels::mla::MLA_KV_LORA_RANK.saturating_add(2))
            .saturating_add(
                max_mla_heads.saturating_mul(flm_ops::kernels::mla::MLA_LATENT_CACHE_DIM),
            );
        Self::DEFAULT_ARENA_WORDS.saturating_add(splitk_words)
    }
    /// Scratch persistent heap capacity (8 MiB) for zero-syscall decode staging.
    pub const SCRATCH_HEAP_BYTES: u64 = 8 * 1024 * 1024;
    /// Minimum byte capacity for persistently mapped readback heaps.
    pub const READBACK_HEAP_MIN_BYTES: u64 = 1024;
    /// Headroom multiplier for persistently mapped readback heaps.
    pub const READBACK_HEAP_HEADROOM_FACTOR: u64 = 2;
    /// Number of 32-bit words in the router masks buffer.
    pub const ROUTER_MASKS_LEN: usize = 4;
    /// Number of 32-bit words in `device_token_state_buf` (`[token_id, pos_offset]`).
    pub const DEVICE_TOKEN_STATE_WORDS: usize = 2;

    /// Allocate a persistently mapped readback storage buffer when supported by the device, falling back to normal storage.
    pub(crate) fn allocate_readback_buffer<
        T: bytemuck::Pod + gpu_compute::ShaderType + Send + Sync + 'static,
    >(
        ctx: &Arc<dyn gpu_compute::ComputeDevice>,
        count: usize,
    ) -> flm_common::Result<TypedBuffer<T>> {
        #[cfg(not(target_arch = "wasm32"))]
        #[cfg(feature = "vulkan")]
        if ctx.caps().mailbox_support == gpu_compute::MailboxSupport::PersistentlyMapped
            && let Some(vk_ctx) = ctx.as_any().downcast_ref::<gpu_compute::vulkan::Context>()
        {
            let byte_capacity = (count.saturating_mul(size_of::<T>()) as u64)
                .max(Self::READBACK_HEAP_MIN_BYTES)
                .saturating_mul(Self::READBACK_HEAP_HEADROOM_FACTOR);
            let heap = vk_ctx
                .heap(gpu_compute::vulkan::MemoryPolicy::Readback, byte_capacity)
                .map_err(|e| flm_common::Error::Compute(format!("Heap creation failed: {e}")))?;
            let raw_buf = heap
                .alloc_typed::<T>(count, gpu_compute::BindingType::Storage)
                .map_err(|e| flm_common::Error::Compute(format!("Heap alloc failed: {e}")))?;
            return TypedBuffer::from_raw(Arc::new(raw_buf), gpu_compute::BindingType::Storage)
                .map_err(|e| {
                    flm_common::Error::Compute(format!("TypedBuffer::from_raw failed: {e}"))
                });
        }

        TypedBuffer::<T>::storage_host_visible(ctx.as_ref(), count).map_err(|e| {
            flm_common::Error::Compute(format!("TypedBuffer::storage_host_visible failed: {e}"))
        })
    }

    /// Synchronize a target device buffer with the host `DeviceResidencyLut` using delta uploads (`L100.E.1`).
    ///
    /// Tracks per-layer dirty generation: uploads only changed rows (layers) rather than re-uploading
    /// the full table on each generation advance, falling back to a full upload only on
    /// initial synchronization or generation wrap.
    ///
    /// Returns the number of layer rows uploaded.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer write fails.
    pub fn sync_residency_lut_into(
        expert_to_slot_buf: &TypedBuffer<u32>,
        synced_lut_generation: &std::sync::atomic::AtomicU64,
        lut: &flm_stream::DeviceResidencyLut,
    ) -> flm_common::Result<usize> {
        let lut_generation = lut.generation();
        let last_gen = synced_lut_generation.load(std::sync::atomic::Ordering::Acquire);
        if last_gen == lut_generation {
            return Ok(0);
        }

        let cap = expert_to_slot_buf.len();
        let stride = lut.stride();
        let mut uploaded_rows = 0usize;

        if last_gen == 0 || last_gen > lut_generation {
            // Full upload on initial sync or generation counter wrap
            let slice = lut.as_slice();
            if !slice.is_empty() && cap > 0 {
                let write_len = slice.len().min(cap);
                if let Some(sub) = slice.get(..write_len) {
                    expert_to_slot_buf.write(sub).map_err(|e| {
                        flm_common::Error::Compute(format!("LUT upload failed: {e}"))
                    })?;
                    uploaded_rows = lut.num_layers();
                }
            }
        } else {
            // Delta upload: upload only changed rows without heap allocation
            for l in 0..lut.num_layers() {
                let layer = flm_common::LayerIdx::new(l);
                if !lut.is_layer_dirty_since(layer, last_gen) {
                    continue;
                }
                let offset = layer.get().saturating_mul(stride);
                let row = lut.layer_slice(layer);
                if !row.is_empty() && offset.saturating_add(row.len()) <= cap {
                    expert_to_slot_buf.write_at(offset, row).map_err(|e| {
                        flm_common::Error::Compute(format!("LUT delta upload failed: {e}"))
                    })?;
                    uploaded_rows = uploaded_rows.saturating_add(1);
                }
            }
        }

        synced_lut_generation.store(lut_generation, std::sync::atomic::Ordering::Release);
        Ok(uploaded_rows)
    }

    /// Full upload of the host `DeviceResidencyLut` into the target device buffer, bypassing delta upload (`L100.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer write fails.
    pub fn sync_residency_lut_full_into(
        expert_to_slot_buf: &TypedBuffer<u32>,
        synced_lut_generation: &std::sync::atomic::AtomicU64,
        lut: &flm_stream::DeviceResidencyLut,
    ) -> flm_common::Result<usize> {
        let lut_generation = lut.generation();
        let slice = lut.as_slice();
        let cap = expert_to_slot_buf.len();
        let mut uploaded_rows = 0usize;
        if !slice.is_empty() && cap > 0 {
            let write_len = slice.len().min(cap);
            if let Some(sub) = slice.get(..write_len) {
                expert_to_slot_buf
                    .write(sub)
                    .map_err(|e| flm_common::Error::Compute(format!("LUT upload failed: {e}")))?;
                uploaded_rows = lut.num_layers();
            }
        }
        synced_lut_generation.store(lut_generation, std::sync::atomic::Ordering::Release);
        Ok(uploaded_rows)
    }

    /// Synchronize `expert_to_slot_buf` with the host `DeviceResidencyLut` if its generation advanced (`L75.H.1`, `L100.E.1`).
    ///
    /// Tracks per-layer dirty generation: uploads only changed rows (layers) rather than re-uploading
    /// the full table on each generation advance (`L100.E.1`), falling back to a full upload only on
    /// initial synchronization or generation wrap.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer write fails.
    pub fn sync_residency_lut(
        &self,
        lut: &flm_stream::DeviceResidencyLut,
    ) -> flm_common::Result<()> {
        Self::sync_residency_lut_into(&self.expert_to_slot_buf, &self.synced_lut_generation, lut)?;
        Ok(())
    }

    /// Full upload of the host `DeviceResidencyLut` into `expert_to_slot_buf`, bypassing delta upload (`L100.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer write fails.
    pub fn sync_residency_lut_full(
        &self,
        lut: &flm_stream::DeviceResidencyLut,
    ) -> flm_common::Result<()> {
        Self::sync_residency_lut_full_into(
            &self.expert_to_slot_buf,
            &self.synced_lut_generation,
            lut,
        )?;
        Ok(())
    }

    /// Return this session's sampling options for GPU decode finalization (`L80.D.11`).
    ///
    /// A new session starts with [`crate::sampling::SamplingOptions::greedy`]; options never leak
    /// in from other sessions.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the sampling options mutex is poisoned, or
    /// [`flm_common::Error::Config`] if the options were cleared.
    pub fn sampling_options(&self) -> flm_common::Result<crate::sampling::SamplingOptions> {
        let guard = self.sampling_options.lock().map_err(|err| {
            flm_common::Error::Compute(format!("sampling_options mutex poisoned: {err}"))
        })?;
        guard.ok_or_else(|| {
            flm_common::Error::Config(
                "GPU session has no sampling options; call SessionState::set_sampling_options before decoding"
                    .to_owned(),
            )
        })
    }

    /// Check out exclusive ownership of the pre-allocated [`crate::sampling::SamplingWorkspace`] (`L83.A.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the sampling workspace mutex is poisoned.
    pub fn take_sampling_workspace(
        &self,
    ) -> flm_common::Result<crate::sampling::SamplingWorkspace> {
        let mut guard = self.sampling_workspace.lock().map_err(|err| {
            flm_common::Error::Compute(format!("sampling_workspace mutex poisoned: {err}"))
        })?;
        Ok(std::mem::take(&mut *guard))
    }

    /// Return an exclusively owned [`crate::sampling::SamplingWorkspace`] back into `self` (`L83.A.4`).
    pub fn restore_sampling_workspace(&self, ws: crate::sampling::SamplingWorkspace) {
        match self.sampling_workspace.lock() {
            Ok(mut guard) => {
                *guard = ws;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = ws;
            }
        }
    }

    /// Check out exclusive ownership of the deferred [`PendingUnpinStack`] (`L83.A.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the pending unpin stack mutex is poisoned.
    pub fn take_pending_unpin_stack(&self) -> flm_common::Result<Option<PendingUnpinStack>> {
        let mut guard = self.pending_unpin_stack.lock().map_err(|err| {
            flm_common::Error::Compute(format!("pending_unpin_stack mutex poisoned: {err}"))
        })?;
        Ok(guard.take())
    }

    /// Return an exclusively owned [`PendingUnpinStack`] back into `self` (`L83.A.4`).
    pub fn restore_pending_unpin_stack(&self, stack: Option<PendingUnpinStack>) {
        match self.pending_unpin_stack.lock() {
            Ok(mut guard) => {
                *guard = stack;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = stack;
            }
        }
    }

    pub(crate) fn take_prefill_scratch(
        &self,
    ) -> Option<crate::prefill::gpu_batched::GpuPrefillScratch> {
        match self.prefill_scratch.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    pub(crate) fn restore_prefill_scratch(
        &self,
        scratch: crate::prefill::gpu_batched::GpuPrefillScratch,
    ) {
        match self.prefill_scratch.lock() {
            Ok(mut guard) => *guard = Some(scratch),
            Err(poisoned) => *poisoned.into_inner() = Some(scratch),
        }
    }

    pub(crate) fn take_lockstep_scratch(
        &self,
    ) -> Option<crate::decode::lockstep_gpu::LockstepGpuScratch> {
        match self.lockstep_scratch.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    pub(crate) fn restore_lockstep_scratch(
        &self,
        scratch: crate::decode::lockstep_gpu::LockstepGpuScratch,
    ) {
        match self.lockstep_scratch.lock() {
            Ok(mut guard) => *guard = Some(scratch),
            Err(poisoned) => *poisoned.into_inner() = Some(scratch),
        }
    }

    pub(crate) fn take_spec_verify_scratch(
        &self,
    ) -> Option<crate::speculative::gpu_verify::GpuBatchVerifyBuffers> {
        match self.spec_verify_scratch.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    pub(crate) fn restore_spec_verify_scratch(
        &self,
        scratch: crate::speculative::gpu_verify::GpuBatchVerifyBuffers,
    ) {
        match self.spec_verify_scratch.lock() {
            Ok(mut guard) => *guard = Some(scratch),
            Err(poisoned) => *poisoned.into_inner() = Some(scratch),
        }
    }

    fn build_optional_prerouter_stages(
        ctx: &Arc<dyn gpu_compute::ComputeDevice>,
        model: &Model,
        kernels: &Arc<KernelRegistry>,
        weights: &GraphWeights,
    ) -> (
        Option<Arc<crate::prerouter_device::DevicePrerouterStage>>,
        Option<Arc<crate::prerouter_device::DeviceResidualGateCascade>>,
    ) {
        let has_streaming_moe = model.expert_store.is_some()
            || model.layers.iter().enumerate().any(|(idx, layer)| {
                layer.is_active()
                    && match weights.layer(flm_common::LayerIdx::new(idx)) {
                        Ok(lw) => matches!(
                            &lw.mlp,
                            flm_model::model::graph_weights::MlpWeights::Moe(moe) if moe.is_streaming
                        ),
                        Err(err) => {
                            tracing::trace!(layer = idx, error = %err, "skipping inactive layer in streaming MoE check");
                            false
                        }
                    }
            });
        if !model.has_prerouter() && !has_streaming_moe {
            return (None, None);
        }
        let (shared_prerouter, shared_cascade) =
            Self::ensure_model_shared_prerouter_and_cascade(model, kernels);
        let prerouter = match shared_prerouter {
            Some(shared) => {
                match crate::prerouter_device::DevicePrerouterStage::from_shared(ctx, shared) {
                    Ok(stage) => Some(Arc::new(stage)),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "DevicePrerouterStage::from_shared failed; continuing without device prerouter"
                        );
                        None
                    }
                }
            }
            None => None,
        };
        let residual_gate_cascade = match shared_cascade {
            Some(shared) => {
                match crate::prerouter_device::DeviceResidualGateCascade::from_shared(shared) {
                    Ok(cascade) => Some(Arc::new(cascade)),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "DeviceResidualGateCascade::from_shared skipped"
                        );
                        None
                    }
                }
            }
            None => None,
        };
        (prerouter, residual_gate_cascade)
    }

    fn resolve_expert_bundle_layout(
        model: &Model,
    ) -> flm_common::Result<Option<ExpertBundleLayout>> {
        let mut active_moe_count = 0usize;
        let mut all_mxfp4_routed = true;
        let mut has_non_affine4_routed = false;
        for layer in &model.layers {
            if !layer.is_active() {
                continue;
            }
            if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp {
                active_moe_count += 1;
                if !moe.is_mxfp4_experts() {
                    all_mxfp4_routed = false;
                }
                if moe.experts.iter().any(|exp| {
                    exp.gate_proj.is_non_affine4()
                        || exp.up_proj.is_non_affine4()
                        || exp.down_proj.is_non_affine4()
                        || exp.gate_proj.group_size != flm_model::constants::QUANT_GROUP_SIZE
                        || exp.up_proj.group_size != flm_model::constants::QUANT_GROUP_SIZE
                        || exp.down_proj.group_size != flm_model::constants::QUANT_GROUP_SIZE
                }) {
                    has_non_affine4_routed = true;
                }
            }
        }
        if active_moe_count > 0 && all_mxfp4_routed {
            return model.spec().expert_bundle_layout();
        }
        if has_non_affine4_routed {
            return Ok(None);
        }
        if model.expert_store.is_some()
            || matches!(
                model.spec().quant,
                flm_common::QuantScheme::Affine4Bit {
                    group_size: flm_model::constants::QUANT_GROUP_SIZE,
                } | flm_common::QuantScheme::Awq4 {
                    group_size: flm_model::constants::QUANT_GROUP_SIZE,
                } | flm_common::QuantScheme::Mxfp4
            )
        {
            model.spec().expert_bundle_layout()
        } else {
            Ok(None)
        }
    }

    /// Allocate and initialize device decode state for the given model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails or device is lost.
    pub fn with_shared_resources(
        kernels: Arc<KernelRegistry>,
        weights: Arc<GraphWeights>,
        model: &Model,
    ) -> flm_common::Result<Self> {
        Self::with_shared_resources_inner(kernels, weights, model, true)
    }

    fn allocate_router_readback_state(
        ctx: &Arc<dyn gpu_compute::ComputeDevice>,
        model: &Model,
        top_k: usize,
    ) -> flm_common::Result<(RouterReadbackState, usize, usize)> {
        let moe_layer_count = model
            .plans
            .iter()
            .filter(|plan| matches!(plan.mlp, flm_common::MlpKind::Moe))
            .count();
        let min_align_bytes =
            usize::try_from(ctx.caps().min_storage_buffer_offset_alignment.max(16)).unwrap_or(16);
        let align_words = min_align_bytes.div_ceil(size_of::<u32>()).max(1);
        let router_stride = if top_k == 0 {
            0
        } else {
            (top_k * 2)
                .max(crate::decode::helpers::MAX_STACK_ROUTER_READBACK.min(16))
                .next_multiple_of(align_words)
        };
        let router_entries = moe_layer_count
            .saturating_mul(router_stride)
            .max(SINGLE_WORD_CAPACITY);
        let indices = Self::allocate_readback_buffer::<u32>(ctx, router_entries)?;
        let weights = Self::allocate_readback_buffer::<f32>(ctx, router_entries)?;
        Ok((
            RouterReadbackState {
                indices,
                weights,
                stride: router_stride,
            },
            moe_layer_count,
            router_entries,
        ))
    }

    pub(crate) fn with_shared_resources_inner(
        kernels: Arc<KernelRegistry>,
        weights: Arc<GraphWeights>,
        model: &Model,
        prewarm_pipelines: bool,
    ) -> flm_common::Result<Self> {
        let ctx = &model.context;
        let hidden_size = model.config.hidden_size;
        let vocab_size = model.config.vocab_size;
        let top_k = model.spec().num_experts_per_tok();

        let map_err = |e: DeviceError| -> flm_common::Error {
            if ctx.is_lost() || matches!(e, DeviceError::DeviceLost { .. }) {
                flm_common::Error::DeviceLost(format!("compute device lost: {e}"))
            } else {
                flm_common::Error::Compute(format!("GPU buffer allocation failed: {e}"))
            }
        };

        let h_buf = TypedBuffer::<f32>::storage(ctx.as_ref(), hidden_size).map_err(map_err)?;
        let arena_words = Self::required_arena_words_for_model(model);
        let arena = TypedBuffer::<u32>::storage(ctx.as_ref(), arena_words).map_err(map_err)?;
        let out_logits_buf =
            TypedBuffer::<f32>::storage(ctx.as_ref(), vocab_size).map_err(map_err)?;

        let (router, moe_layer_count, router_entries) =
            Self::allocate_router_readback_state(ctx, model, top_k)?;

        let cmd_primary =
            CommandStreamSlot::new(CommandStream::recording(Arc::clone(ctx)).map_err(map_err)?);
        let cmd_secondary =
            CommandStreamSlot::new(CommandStream::recording(Arc::clone(ctx)).map_err(map_err)?);
        let max_stack_rb = crate::decode::helpers::MAX_STACK_ROUTER_READBACK;
        let router_resident_indices =
            TypedBuffer::<u32>::storage(ctx.as_ref(), max_stack_rb).map_err(map_err)?;
        let router_resident_weights =
            TypedBuffer::<f32>::storage(ctx.as_ref(), max_stack_rb).map_err(map_err)?;
        let router_missing_indices =
            TypedBuffer::<u32>::storage(ctx.as_ref(), max_stack_rb).map_err(map_err)?;
        let router_missing_weights =
            TypedBuffer::<f32>::storage(ctx.as_ref(), max_stack_rb).map_err(map_err)?;

        let clip_counter_buf =
            TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), SINGLE_WORD_CAPACITY)
                .map_err(map_err)?;
        clip_counter_buf
            .write(&CLIP_COUNTER_INIT)
            .map_err(map_err)?;

        let in_token_id_buf =
            TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), SINGLE_WORD_CAPACITY)
                .map_err(map_err)?;
        in_token_id_buf.write(&[0u32]).map_err(map_err)?;

        let out_token_id_buf =
            TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), SINGLE_WORD_CAPACITY)
                .map_err(map_err)?;
        out_token_id_buf
            .write(&[flm_model::model::profile::GPU_ARGMAX_INVALID_TOKEN])
            .map_err(map_err)?;

        let num_routed_experts = model.spec().max_routed_experts_per_layer();
        let expert_to_slot_entries = model
            .layers
            .len()
            .max(moe_layer_count)
            .saturating_mul(num_routed_experts)
            .max(SINGLE_WORD_CAPACITY);
        let expert_to_slot_buf =
            TypedBuffer::<u32>::storage(ctx.as_ref(), expert_to_slot_entries).map_err(map_err)?;
        expert_to_slot_buf
            .write(&vec![
                flm_stream::DEVICE_LUT_MISS_BIT;
                expert_to_slot_entries
            ])
            .map_err(map_err)?;
        let router_slots_buf =
            TypedBuffer::<u32>::storage(ctx.as_ref(), router_entries.max(max_stack_rb))
                .map_err(map_err)?;
        let router_masks_buf = {
            let buf = Self::allocate_readback_buffer::<u32>(ctx, Self::ROUTER_MASKS_LEN)?;
            buf.write(&[u32::MAX; Self::ROUTER_MASKS_LEN])
                .map_err(map_err)?;
            buf
        };
        let device_token_state_buf =
            TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), Self::DEVICE_TOKEN_STATE_WORDS)
                .map_err(map_err)?;
        device_token_state_buf
            .write(&[0u32; Self::DEVICE_TOKEN_STATE_WORDS])
            .map_err(map_err)?;
        let router_resolve_kernel = Arc::clone(&kernels.router_resolve_slots);
        let history_cap = model
            .config
            .max_position_embeddings
            .min(model.config.vocab_size.max(MIN_HISTORY_TOKEN_CAPACITY))
            .max(MIN_HISTORY_TOKEN_CAPACITY);
        let history_tokens_buf =
            TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), history_cap).map_err(map_err)?;
        let stochastic_sample_kernel = Arc::clone(&kernels.stochastic_sample);

        let (prerouter, residual_gate_cascade) =
            Self::build_optional_prerouter_stages(ctx, model, &kernels, &weights);

        let summary_moe_layers = model
            .plans
            .iter()
            .filter(|p| matches!(p.mlp, flm_common::MlpKind::Moe))
            .count()
            .max(flm_stream::TOKEN_ROUTING_SUMMARY_MOE_LAYERS);
        let summary_words = 1usize.saturating_add(summary_moe_layers.saturating_mul(9));
        let token_routing_summary_buf = Self::allocate_readback_buffer::<u32>(ctx, summary_words)?;
        token_routing_summary_buf
            .write(&vec![0u32; summary_words])
            .map_err(map_err)?;
        let window_miss_mask_buf = Self::allocate_readback_buffer::<u32>(ctx, 3)?;
        window_miss_mask_buf.write(&[0u32; 3]).map_err(map_err)?;
        let h_a_checkpoint_buf =
            TypedBuffer::<f32>::storage(ctx.as_ref(), hidden_size.max(1)).map_err(map_err)?;
        let topk_hist_words = model.layers.len().saturating_mul(top_k.max(1)).max(1);
        let moe_topk_idx = TypedBuffer::<u32>::storage_host_visible(ctx.as_ref(), topk_hist_words)
            .map_err(map_err)?;
        moe_topk_idx
            .write(&vec![u32::MAX; topk_hist_words])
            .map_err(map_err)?;
        let prev_token_topk_idx =
            TypedBuffer::<u32>::storage(ctx.as_ref(), topk_hist_words).map_err(map_err)?;
        prev_token_topk_idx
            .write(&vec![u32::MAX; topk_hist_words])
            .map_err(map_err)?;

        let anchor_ring = DeviceAnchorRing::new(ctx, model, DEFAULT_ANCHOR_RING_CAPACITY)?;
        let initial_prefill_scratch =
            if prewarm_pipelines && !model.requires_per_token_gpu_prefill() {
                crate::prefill::gpu_batched::prewarm_batched_prefill_pipelines_and_scratch(
                    ctx,
                    model,
                    kernels.as_ref(),
                )
            } else {
                None
            };

        Ok(Self {
            kernels,
            weights,
            h_buf,
            arena,
            scratch_regions: ScratchRegionPool::new(),
            out_logits_buf,
            router,
            cmd_primary,
            cmd_secondary,
            router_resident_indices,
            router_resident_weights,
            router_missing_indices,
            router_missing_weights,
            clip_counter_buf,
            in_token_id_buf,
            out_token_id_buf,
            expert_to_slot_buf,
            expert_bundle: Self::resolve_expert_bundle_layout(model)?,
            sampling_workspace: std::sync::Mutex::new(crate::sampling::SamplingWorkspace::new(
                vocab_size,
            )),
            pending_unpin_stack: std::sync::Mutex::new(None),
            greedy_decode: std::sync::atomic::AtomicBool::new(true),
            debug_introspect_logits: std::sync::atomic::AtomicBool::new(false),
            last_fast_logits_ptr: std::sync::atomic::AtomicUsize::new(0),
            last_fast_logits_len: std::sync::atomic::AtomicUsize::new(0),
            last_fast_argmax_idx: std::sync::atomic::AtomicUsize::new(0),
            history_tokens_buf,
            stochastic_sample_kernel,
            router_slots_buf,
            router_masks_buf,
            device_token_state_buf,
            router_resolve_kernel,
            synced_lut_generation: std::sync::atomic::AtomicU64::new(0),
            sampling_options: std::sync::Mutex::new(Some(
                crate::sampling::SamplingOptions::greedy(),
            )),
            cpu_logits_required: std::sync::atomic::AtomicBool::new(false),
            prerouter,
            token_routing_summary_buf,
            window_miss_mask_buf,
            h_a_checkpoint_buf,
            moe_topk_idx,
            prev_token_topk_idx,
            residual_gate_cascade,
            prefill_scratch: std::sync::Mutex::new(initial_prefill_scratch),
            lockstep_scratch: std::sync::Mutex::new(None),
            spec_verify_scratch: std::sync::Mutex::new(None),
            anchor_ring: std::sync::Mutex::new(anchor_ring),
            kda_window_snapshot_pool: std::sync::Mutex::new(
                crate::state_machine::record::kda_snapshot::KdaWindowSnapshotPool::new(),
            ),
        })
    }

    /// Return a locked reference to the session's device-resident anchor ring (`L153.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the mutex is poisoned.
    pub fn anchor_ring(&self) -> flm_common::Result<std::sync::MutexGuard<'_, DeviceAnchorRing>> {
        self.anchor_ring
            .lock()
            .map_err(|err| flm_common::Error::Compute(format!("anchor_ring mutex poisoned: {err}")))
    }

    /// Allocate and initialize device decode state for the given model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel compilation, weight upload, or buffer allocation fails.
    pub fn new(model: &Model) -> flm_common::Result<Self> {
        let kernels = model.ensure_kernels()?;
        let weights = model.ensure_graph_weights()?;
        Self::with_shared_resources(kernels, weights, model)
    }

    /// Reset per-session device buffers and metadata so a cached [`GpuDecodeState`] can be reused
    /// by a new [`crate::state::SessionState`] without reallocating or re-uploading prerouter/cascade stages.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if resetting any sentinel buffer fails.
    pub fn reset_for_session_reuse(&self) -> flm_common::Result<()> {
        let map_err =
            |e: DeviceError| flm_common::Error::Compute(format!("GPU state reset failed: {e}"));
        self.clip_counter_buf
            .write(&CLIP_COUNTER_INIT)
            .map_err(map_err)?;
        self.in_token_id_buf.write(&[0u32]).map_err(map_err)?;
        self.out_token_id_buf
            .write(&[flm_model::model::profile::GPU_ARGMAX_INVALID_TOKEN])
            .map_err(map_err)?;
        self.router_masks_buf
            .write(&[u32::MAX; Self::ROUTER_MASKS_LEN])
            .map_err(map_err)?;
        self.device_token_state_buf
            .write(&[0u32; Self::DEVICE_TOKEN_STATE_WORDS])
            .map_err(map_err)?;
        self.synced_lut_generation
            .store(0, std::sync::atomic::Ordering::Release);
        let lut_len = self.expert_to_slot_buf.len();
        if lut_len > 0 {
            self.expert_to_slot_buf
                .write(&vec![flm_stream::DEVICE_LUT_MISS_BIT; lut_len])
                .map_err(map_err)?;
        }
        let summary_len = self.token_routing_summary_buf.len();
        if summary_len > 0 {
            self.token_routing_summary_buf
                .write(&vec![0u32; summary_len])
                .map_err(map_err)?;
        }
        self.window_miss_mask_buf
            .write(&[0u32; 3])
            .map_err(map_err)?;
        let topk_len = self.moe_topk_idx.len();
        if topk_len > 0 {
            let empty_topk = vec![u32::MAX; topk_len];
            self.moe_topk_idx.write(&empty_topk).map_err(map_err)?;
            self.prev_token_topk_idx
                .write(&empty_topk)
                .map_err(map_err)?;
        }
        if let Some(ref prerouter) = self.prerouter {
            prerouter.reset_history()?;
        }
        if let Some(ref cascade) = self.residual_gate_cascade {
            cascade.reset_for_session_reuse()?;
        }
        let ord = std::sync::atomic::Ordering::Relaxed;
        self.greedy_decode.store(true, ord);
        self.debug_introspect_logits.store(false, ord);
        self.clear_fast_logits_tracking();
        self.cpu_logits_required.store(false, ord);
        *self
            .sampling_options
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(crate::sampling::SamplingOptions::greedy());
        self.sampling_workspace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset_history();
        *self
            .pending_unpin_stack
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.anchor_ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset_slots();
        Ok(())
    }

    /// Clear tracked 4-byte fast GPU argmax logits pointer metadata so the next fast-readback
    /// write re-initializes the full logits buffer before storing the selected sentinel.
    pub fn clear_fast_logits_tracking(&self) {
        self.last_fast_logits_ptr
            .store(0, std::sync::atomic::Ordering::Release);
        self.last_fast_logits_len
            .store(0, std::sync::atomic::Ordering::Release);
        self.last_fast_argmax_idx
            .store(0, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for GpuDecodeState {
    fn drop(&mut self) {
        crate::decode::replay::evict_replay_for_gpu_state_ptr(std::ptr::from_ref(self) as usize);
    }
}

#[cfg(test)]
mod arena_sizing_tests {
    use super::GpuDecodeState;

    #[test]
    fn required_arena_words_scales_for_max_splitk_mla_and_moe_headroom() {
        assert_eq!(
            GpuDecodeState::required_arena_words_for_mla_heads(0),
            GpuDecodeState::DEFAULT_ARENA_WORDS
        );
        let mla16_words = GpuDecodeState::required_arena_words_for_mla_heads(16);
        let mla16_bytes = mla16_words.saturating_mul(size_of::<u32>());
        // Must comfortably hold max split-K (64 * 16 * 512 * 4 = 2 MiB) plus >= 1 MiB MLP/MoE headroom
        assert!(
            mla16_bytes >= 3 * 1024 * 1024,
            "16-head MLA decode arena ({mla16_bytes} B) must reserve >= 3 MiB for S=64 split-K + MoE expert_out"
        );
    }
}
