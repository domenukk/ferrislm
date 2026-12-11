//! Internal helpers for prefetching, residency resolution, embeddings, and error mapping.

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx};
use flm_model::model::{ForwardParams, ModelState, SlotPoolBinding};
use flm_stream::{Priority, Residency, ResidencyManager};

use crate::state::{GpuDecodeState, SessionState};

/// Maximum number of lookahead prefetch targets stack-allocated to avoid heap churn.
pub const MAX_STACK_PREFETCH_TARGETS: usize = 32;

/// Maximum number of router top-k indices stack-allocated for GPU readback.
pub const MAX_STACK_ROUTER_READBACK: usize = 32;

/// Map a compute error into a domain error, detecting device loss.
#[must_use]
pub fn map_compute_error(
    model: &flm_model::model::Model,
    err: &gpu_compute::DeviceError,
) -> flm_common::Error {
    map_compute_error_device(model.context.as_ref(), err)
}

/// Map a compute error from a [`gpu_compute::ComputeDevice`] into a domain error.
#[must_use]
pub fn map_compute_error_device(
    device: &dyn gpu_compute::ComputeDevice,
    err: &gpu_compute::DeviceError,
) -> flm_common::Error {
    if device.is_lost() || matches!(err, gpu_compute::DeviceError::DeviceLost { .. }) {
        flm_common::Error::DeviceLost(format!("compute device lost: {err}"))
    } else {
        flm_common::Error::Compute(format!("GPU compute operation failed: {err}"))
    }
}

/// Block on a [`gpu_compute::ReadbackTicket`] until its bytes arrive, for `drive_sync`.
///
/// Delegates to [`gpu_compute::ComputeDevice::wait_read`], which parks the thread in the
/// backend's completion primitive instead of polling it (`L89.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the device wait returns an error.
pub fn poll_ticket_blocking(
    device: &dyn gpu_compute::ComputeDevice,
    ticket: gpu_compute::ReadbackTicket,
) -> flm_common::Result<Vec<u8>> {
    device
        .wait_read(ticket)
        .map_err(|err| map_compute_error_device(device, &err))
}

/// Transition an owned [`gpu_compute::CommandStream`] back to idle after an async queue readback (`L83.A.4`).
pub fn mark_cmd_stream_idle(cmd: &mut gpu_compute::CommandStream) {
    let device = Arc::clone(cmd.device());
    *cmd = gpu_compute::CommandStream::new(device);
}

/// Transition `cmd_primary` back to idle after an async queue readback has completed on `wgpu`.
///
/// # Errors
/// Returns [`flm_common::Error`] if `cmd_primary` mutex is poisoned.
pub fn mark_cmd_idle_after_async_readback(gpu: &GpuDecodeState) -> flm_common::Result<()> {
    let mut cmd = gpu.cmd_primary.acquire_mut()?;
    mark_cmd_stream_idle(&mut cmd);
    drop(cmd);
    Ok(())
}

/// Ensure streaming resources (slot pool and residency manager) are initialized (`L80.D.11`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if device slot pool allocation fails.
pub fn try_ensure_streaming_resources(
    model: &flm_model::model::Model,
    state: &mut SessionState,
) -> flm_common::Result<()> {
    if state.is_fully_resident
        || state.coordinator.is_some()
        || (state.slot_pool.is_none() && model.expert_store.is_none())
    {
        return Ok(());
    }
    let planned_policy = crate::stream_init::derive_policy_for_model(
        model,
        flm_common::policy::MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?;
    let options = flm_stream::StreamOptions::from_execution_policy(&planned_policy);
    if state.slot_pool.is_none() && model.expert_store.is_some() {
        let (total_experts, _active_experts_per_token, _max_per_layer) =
            crate::stream_init::compute_expert_counts(model);
        let slot_bytes = model.expert_bundle_bytes();
        let num_slots = options.slots.clamp(1, total_experts.max(1));
        let is_fault_injected = state
            .oracle
            .as_ref()
            .is_some_and(crate::oracle::PrerouterOracle::is_fault_injected);
        if num_slots < total_experts || is_fault_injected {
            let pool = flm_stream::MultiChunkSlotPool::from_device(
                model.context.as_ref(),
                num_slots,
                slot_bytes,
            )
            .map_err(|err| {
                flm_common::Error::Compute(format!("SlotPool device allocation failed: {err}"))
            })?;
            state.slot_pool = Some(Arc::new(pool));
        }
    }
    if let Some(pool) = state.slot_pool.as_ref().map(Arc::clone) {
        let layer_expert_counts = crate::stream_init::model_layer_expert_counts(model);
        let mut residency = state.residency.take().unwrap_or_else(|| {
            ResidencyManager::new_with_topology(pool.num_slots(), &layer_expert_counts)
        });
        if !residency.has_topology() {
            residency.set_layer_topology(&layer_expert_counts);
        }
        if let Err(err) = residency.set_layer_partitions(pool.max_window_slots()) {
            tracing::warn!(
                error = %err,
                "failed to set layer partitions on residency manager"
            );
        }
        let total_experts: usize = layer_expert_counts.iter().sum();
        let is_all_resident = residency.is_fully_resident()
            && (total_experts == 0 || pool.num_slots() >= total_experts);
        let mut options = options;
        if !is_all_resident && options.prefetch_depth == 0 {
            let active_experts = model.spec().active_experts_per_token();
            options.prefetch_depth =
                flm_common::policy::lookahead_depth_for(pool.num_slots(), active_experts);
        }
        let io_pool = if is_all_resident {
            None
        } else {
            state.io_pool.as_ref().map(Arc::clone).or_else(|| {
                let io = model.expert_store.as_ref().map(|store| {
                    let pool_io = Arc::new(flm_stream::IoPool::new(
                        Arc::clone(store),
                        Arc::clone(&pool),
                        flm_stream::io::io_worker_count(store, options.io_threads.max(1)),
                    ));
                    #[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
                    crate::stream_init::maybe_attach_upload_timeline_gate(model, &pool_io);
                    pool_io
                });
                state.io_pool.clone_from(&io);
                io
            })
        };
        let mut coordinator =
            flm_stream::PrefetchCoordinator::with_optional_io(residency, io_pool, pool, &options);
        if let Some(ref shared) = state.shared_residency {
            coordinator.set_shared_residency(Arc::clone(shared), state.session_pin_id);
        }
        let routing_top_k = model.config.num_experts_per_tok;
        if routing_top_k > 0
            && let Err(err) = coordinator.set_routing_top_k(routing_top_k)
        {
            tracing::warn!(
                error = %err,
                routing_top_k,
                "router top_k not applied to lookahead prefetch; budget stays at DEFAULT_ROUTING_TOP_K"
            );
        }
        if is_all_resident {
            coordinator.set_mode(flm_stream::StreamMode::Resident);
        } else if model.expert_store.is_none() {
            coordinator.set_mode(flm_stream::StreamMode::Verify);
        } else if options.mode == flm_stream::StreamMode::Replace {
            coordinator.set_mode(flm_stream::StreamMode::Replace);
        } else if options.mode == flm_stream::StreamMode::SoftMiss {
            coordinator.set_mode(flm_stream::StreamMode::SoftMiss);
        } else {
            coordinator.set_mode(flm_stream::StreamMode::Verify);
        }
        state.coordinator = Some(coordinator);
    }
    Ok(())
}

/// Ensure streaming resources (slot pool and residency manager) are initialized.
pub fn ensure_streaming_resources(model: &flm_model::model::Model, state: &mut SessionState) {
    if let Err(err) = try_ensure_streaming_resources(model, state) {
        tracing::error!(error = %err, "Failed to initialize streaming resources");
    }
}

/// Whether single-token decode needs the dequantized token embedding row on the host (`L100.B.2`).
///
/// No decode-path consumer reads the embedding row from `model_state.h`: the prerouter heads and
/// the oracle read `model_state.last_hidden` (the token-end hidden state, read back on its own),
/// and `model_state.h` is overwritten from `last_hidden` when the token finalizes. The row is
/// therefore gathered on the device whenever the embedding table is device-resident, whether or
/// not an oracle is attached.
pub const DECODE_NEEDS_HOST_EMBEDDING_ROW: bool = false;

/// Returns `true` if `gpu.weights.word_embeddings` can be gathered on the device.
///
/// Requires `gpu.weights.word_embeddings` to be present, the caller not to need the
/// dequantized embedding row on the host, and all three embedding buffers to fit within
/// `max_storage_buffer_binding_size`.
#[must_use]
pub fn can_use_gpu_embed_gather(
    model: &flm_model::model::Model,
    gpu: &GpuDecodeState,
    needs_cpu_hidden: bool,
) -> bool {
    if needs_cpu_hidden {
        return false;
    }
    let Some(embed_weights) = gpu.weights.word_embeddings() else {
        return false;
    };
    if embed_weights.is_non_affine4()
        || model.word_embeddings.is_non_affine4()
        || model.word_embeddings.group_size != flm_model::constants::QUANT_GROUP_SIZE
    {
        return false;
    }
    let max_binding = model.context.caps().max_storage_buffer_range;
    embed_weights.w_q.size_bytes() <= max_binding
        && embed_weights.scale_bias.max_binding_bytes() <= max_binding
}

/// Whether single-token decode gathers the token embedding on the device (`L100.B.2`).
///
/// Shared by the token-id staging in [`prepare_gpu_token_embedding`] and the `embed_gather_4bit`
/// dispatch recorded by the decode state machine so both sides take the same path.
#[must_use]
pub fn decode_uses_gpu_embed_gather(model: &flm_model::model::Model, gpu: &GpuDecodeState) -> bool {
    can_use_gpu_embed_gather(model, gpu, DECODE_NEEDS_HOST_EMBEDDING_ROW)
}

/// Dequantize token embedding row and write it to GPU residual buffer `h_buf`,
/// or stage the 4-byte token ID into `in_token_id_buf` when `word_embeddings` is GPU-resident.
///
/// # Errors
/// Returns [`flm_common::Error`] if token embedding index exceeds bounds or GPU write fails.
pub fn prepare_gpu_token_embedding(
    model: &flm_model::model::Model,
    token: u32,
    state: &mut SessionState,
    gpu: &GpuDecodeState,
) -> flm_common::Result<()> {
    let tok_idx = token as usize;
    if tok_idx >= model.word_embeddings.out_features {
        return Err(flm_common::Error::Tensor(format!(
            "Token id {tok_idx} exceeds embedding table bounds ({})",
            model.word_embeddings.out_features
        )));
    }
    state.model_state.decode_input_token = Some(token);
    if model.gemma4_ext.is_some() {
        flm_model::model::register_arena_in_token_id_buf(
            gpu.arena.device_buffer(),
            &gpu.in_token_id_buf,
        );
    }
    if decode_uses_gpu_embed_gather(model, gpu) {
        return gpu
            .in_token_id_buf
            .write(&[token])
            .map_err(|err| map_compute_error(model, &err));
    }
    if model.gemma4_ext.is_some() {
        gpu.in_token_id_buf
            .write(&[token])
            .map_err(|err| map_compute_error(model, &err))?;
    }

    let hidden_size = model.config.hidden_size;
    state.model_state.ensure_scratch_capacity(hidden_size);
    let h_slice =
        state.model_state.h.get_mut(..hidden_size).ok_or_else(|| {
            flm_common::Error::InvalidShape("Buffer h capacity too small".to_owned())
        })?;
    model.word_embeddings.dequant_row(tok_idx, h_slice);
    log_embedding_row_stats(token, h_slice);

    gpu.h_buf
        .write(h_slice)
        .map_err(|err| map_compute_error(model, &err))
}

/// Emit debug statistics for a dequantized token-embedding row.
fn log_embedding_row_stats(token: u32, row: &[f32]) {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let mut abs_max = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &v in row {
        abs_max = abs_max.max(v.abs());
        sum_sq += f64::from(v) * f64::from(v);
    }
    tracing::debug!(
        token,
        len = row.len(),
        abs_max,
        l2_norm = sum_sq.sqrt(),
        "Dequantized token embedding row"
    );
}

struct PrefetchTargets {
    is_stack: bool,
    target_len: usize,
    heap_targets: Vec<(LayerIdx, ExpertId)>,
}

/// Collect lookahead prefetch targets from staged predictions.
fn collect_prefetch_targets(
    predicted_slice: &[usize],
    consumer_layer: usize,
    stack_targets: &mut [(LayerIdx, ExpertId); MAX_STACK_PREFETCH_TARGETS],
) -> Option<PrefetchTargets> {
    let layer_idx = LayerIdx::new(consumer_layer);
    if predicted_slice.is_empty() {
        return None;
    }
    let target_len = predicted_slice.len();
    if target_len <= MAX_STACK_PREFETCH_TARGETS {
        for (i, &exp) in predicted_slice.iter().enumerate() {
            if let Some(target) = stack_targets.get_mut(i) {
                *target = (layer_idx, ExpertId::new(exp));
            }
        }
        Some(PrefetchTargets {
            is_stack: true,
            target_len,
            heap_targets: Vec::new(),
        })
    } else {
        let heap_targets = predicted_slice
            .iter()
            .map(|&exp| (layer_idx, ExpertId::new(exp)))
            .collect();
        Some(PrefetchTargets {
            is_stack: false,
            target_len,
            heap_targets,
        })
    }
}

/// Trigger speculative lookahead prefetch requests for the given consumer layer.
///
/// # Errors
/// Returns [`flm_common::Error`] if prefetch queueing fails.
pub fn trigger_lookahead_prefetch(
    state: &mut SessionState,
    consumer_layer: usize,
) -> flm_common::Result<()> {
    trigger_lookahead_prefetch_with_model(None, state, consumer_layer)
}

/// Trigger speculative lookahead prefetch requests, uploading in-memory expert bundles when `model` is supplied.
///
/// # Errors
/// Returns [`flm_common::Error`] if prefetch queueing or slot upload fails.
pub fn trigger_lookahead_prefetch_with_model(
    model: Option<&flm_model::model::Model>,
    state: &mut SessionState,
    consumer_layer: usize,
) -> flm_common::Result<()> {
    if !state.is_streaming_active() {
        return Ok(());
    }
    if state.coordinator().is_some_and(|c| {
        c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
    }) {
        return Ok(());
    }

    let mut stack_targets = [(LayerIdx::new(0), ExpertId::new(0)); MAX_STACK_PREFETCH_TARGETS];
    let prefetch_opt = if let Some(polled_slice) = state.take_prediction(consumer_layer) {
        let mut stack_polled = [0usize; MAX_STACK_PREFETCH_TARGETS];
        let copy_len = polled_slice.len().min(MAX_STACK_PREFETCH_TARGETS);
        if let Some(dst) = stack_polled.get_mut(..copy_len)
            && let Some(src) = polled_slice.get(..copy_len)
        {
            dst.copy_from_slice(src);
            collect_prefetch_targets(dst, consumer_layer, &mut stack_targets)
        } else {
            collect_prefetch_targets(polled_slice, consumer_layer, &mut stack_targets)
        }
    } else {
        let fallback_slice = state
            .predicted_experts_for_layer(consumer_layer)
            .unwrap_or(&[]);
        collect_prefetch_targets(fallback_slice, consumer_layer, &mut stack_targets)
    };
    let Some(prefetch) = prefetch_opt else {
        return Ok(());
    };

    let targets = if prefetch.is_stack {
        stack_targets.get(..prefetch.target_len).ok_or_else(|| {
            flm_common::Error::InvalidShape("Slice out of bounds in prefetch targets".to_owned())
        })?
    } else {
        prefetch.heap_targets.as_slice()
    };
    if let Some(coord) = state.coordinator.as_mut() {
        let issued = coord
            .issue_lookahead_prefetch(targets)
            .map_err(|err| flm_common::Error::Compute(format!("Prefetch request failed: {err}")))?;
        if coord.io_pool().is_none()
            && let Some(m) = model
        {
            upload_in_memory_coord_prefetches(m, coord, state.slot_pool.as_ref(), targets)?;
        }
        tracing::trace!(issued, "Issued lookahead prefetch");
        return Ok(());
    }
    let (Some(pool), Some(residency)) = (
        state.slot_pool.as_ref().map(Arc::clone),
        state.residency.as_mut(),
    ) else {
        return Ok(());
    };
    let tickets = residency
        .request(targets, Priority::Normal)
        .map_err(|err| flm_common::Error::Compute(format!("Prefetch request failed: {err}")))?;
    let slot_bytes = pool.slot_bytes() as u64;
    for ticket in tickets {
        if let Some(m) = model
            && let Some(layer) = m.layers.get(ticket.layer.get())
            && let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
            && let Some(expert) = moe.experts.get(ticket.expert.get())
        {
            expert.write_into_slot(pool.as_ref(), ticket.slot)?;
        }
        residency.metrics_mut().bytes_loaded += slot_bytes;
        residency.complete_ticket(ticket);
    }
    Ok(())
}

/// Strongly-typed GPU kernel breakdown stage key (`L38.G4`).
///
/// Variants are ordered alphabetically by their canonical string representation
/// so that `Borrow<str>` preserves `Ord` invariants for `BTreeMap` lookups.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum KernelStage {
    /// Layer attention kernel (`"attention"`).
    Attention,
    /// `MoE` combine reduction (`"combine"`).
    Combine,
    /// Dense MLP kernel (`"dense"`).
    Dense,
    /// Expert-gathered 4-bit GEMV decode kernel (`"expert_gather"`).
    ExpertGather,
    /// Expert-gathered 4-bit GEMV decode kernel alias (`"gather_qmv_4bit"`).
    GatherQmv4Bit,
    /// Output LM head kernel (`"head"`).
    Head,
    /// Normalization and elementwise kernels (`"norm_and_elementwise"`).
    NormAndElementwise,
    /// 4-bit GEMV decode kernel (`"qmv_4bit"`).
    Qmv4Bit,
    /// `MoE` router kernel (`"router"`).
    Router,
    /// Shared expert projection (`"shared_expert"`).
    SharedExpert,
    /// Total elapsed GPU milliseconds (`"total_gpu_ms"`).
    TotalGpuMs,
    /// Unattributed GPU milliseconds (`"unattributed_ms"`).
    UnattributedMs,
}

/// Alias for [`KernelStage`] used in kernel latency breakdown tables.
pub type BreakdownKey = KernelStage;

impl KernelStage {
    /// Return the canonical static string key for this kernel stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Combine => "combine",
            Self::Dense => "dense",
            Self::ExpertGather => "expert_gather",
            Self::GatherQmv4Bit => "gather_qmv_4bit",
            Self::Head => "head",
            Self::NormAndElementwise => "norm_and_elementwise",
            Self::Qmv4Bit => "qmv_4bit",
            Self::Router => "router",
            Self::SharedExpert => "shared_expert",
            Self::TotalGpuMs => "total_gpu_ms",
            Self::UnattributedMs => "unattributed_ms",
        }
    }

    /// Parse a string key into a strongly-typed [`KernelStage`].
    #[must_use]
    pub fn parse_key(key: &str) -> Option<Self> {
        match key {
            "attention" => Some(Self::Attention),
            "combine" => Some(Self::Combine),
            "dense" => Some(Self::Dense),
            "expert_gather" => Some(Self::ExpertGather),
            "gather_qmv_4bit" => Some(Self::GatherQmv4Bit),
            "head" => Some(Self::Head),
            "norm_and_elementwise" => Some(Self::NormAndElementwise),
            "qmv_4bit" => Some(Self::Qmv4Bit),
            "router" => Some(Self::Router),
            "shared_expert" => Some(Self::SharedExpert),
            "total_gpu_ms" => Some(Self::TotalGpuMs),
            "unattributed_ms" => Some(Self::UnattributedMs),
            _ => None,
        }
    }

    /// Convert a raw string-keyed breakdown map into a strongly-typed map.
    #[must_use]
    pub fn from_raw_map(
        raw: &std::collections::BTreeMap<String, f64>,
    ) -> std::collections::BTreeMap<Self, f64> {
        let mut out = std::collections::BTreeMap::new();
        for (k, &v) in raw {
            if let Some(stage) = Self::parse_key(k) {
                out.insert(stage, v);
            }
        }
        out
    }

    /// Convert a strongly-typed breakdown map into a string-keyed map for wire/API compatibility.
    #[must_use]
    pub fn to_string_map(
        typed: &std::collections::BTreeMap<Self, f64>,
    ) -> std::collections::BTreeMap<String, f64> {
        let mut out = std::collections::BTreeMap::new();
        for (&stage, &v) in typed {
            out.insert(stage.as_str().to_owned(), v);
        }
        out
    }
}

impl std::fmt::Display for KernelStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for KernelStage {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for KernelStage {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

/// Stack-allocated deferred unpin buffer eliminating per-layer `Vec<ExpertId>` heap allocation (`L38.D5`).
#[derive(Debug, Clone, Copy)]
pub struct PendingUnpinStack {
    /// Layer index whose routed experts need unpinning.
    pub layer: LayerIdx,
    /// Fixed-capacity stack array of routed expert IDs.
    pub experts: [ExpertId; MAX_STACK_ROUTER_READBACK],
    /// Number of valid entries in `experts`.
    pub count: usize,
}

/// Flush an owned stack-allocated unpin request directly without mutex locking (`L83.A.4`).
pub fn flush_pending_unpin_stack_owned(
    pending: &mut Option<PendingUnpinStack>,
    state: &mut SessionState,
) {
    if let Some(p) = pending.take()
        && let Some(coord) = state.coordinator_mut()
        && let Some(slice) = p.experts.get(..p.count)
    {
        coord.unpin_layer(p.layer, slice);
    }
}

/// Flush any pending stack-allocated unpin request once GPU execution has finished (`L38.D5`, `L80.D.11`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if the pending unpin stack mutex is poisoned.
pub fn try_flush_pending_unpin_stack(
    gpu: &GpuDecodeState,
    state: &mut SessionState,
) -> flm_common::Result<()> {
    let mut guard = gpu.pending_unpin_stack.lock().map_err(|err| {
        flm_common::Error::Compute(format!("pending_unpin_stack mutex poisoned: {err}"))
    })?;
    flush_pending_unpin_stack_owned(&mut guard, state);
    Ok(())
}

/// Flush any pending stack-allocated unpin request once GPU execution has finished (`L38.D5`).
pub fn flush_pending_unpin_stack(gpu: &GpuDecodeState, state: &mut SessionState) {
    if let Err(err) = try_flush_pending_unpin_stack(gpu, state) {
        tracing::error!(error = %err, "Failed to flush pending unpin stack");
    }
}

/// Upload in-memory `moe.experts` bundles into slots newly reserved by a `PrefetchCoordinator`
/// that has no disk-backed `IoPool` (`model.expert_store.is_none()`).
///
/// # Errors
/// Returns [`flm_common::Error`] if writing any expert bundle into `pool` fails.
pub fn upload_in_memory_coord_prefetches(
    model: &flm_model::model::Model,
    coord: &mut flm_stream::PrefetchCoordinator,
    slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>,
    targets: &[(LayerIdx, ExpertId)],
) -> flm_common::Result<()> {
    if model.expert_store.is_some() {
        return Ok(());
    }
    let Some(pool) = slot_pool else {
        return Ok(());
    };
    for layer_group in targets.chunk_by(|a, b| a.0 == b.0) {
        if let Some(&(layer_idx, _)) = layer_group.first() {
            coord.complete_layer_prefetches(layer_idx).map_err(|err| {
                flm_common::Error::Compute(format!("Layer prefetch completion failed: {err}"))
            })?;
        }
    }
    let res = coord.residency();
    for &(layer_idx, expert_id) in targets {
        if let Residency::Resident(slot_id) = res.peek(layer_idx, expert_id)
            && let Some(layer) = model.layers.get(layer_idx.get())
            && let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
            && let Some(expert) = moe.experts.get(expert_id.get())
        {
            expert.write_into_slot(pool.as_ref(), slot_id)?;
        }
    }
    Ok(())
}

fn write_synthetic_expert_bundles(
    model: &flm_model::model::Model,
    state: &SessionState,
    layer_idx: LayerIdx,
    slots: &[flm_common::SlotId],
    experts: &[ExpertId],
) -> flm_common::Result<()> {
    if model.expert_store.is_none()
        && let Some(pool) = state.slot_pool.as_ref()
        && let Some(layer) = model.layers.get(layer_idx.get())
        && let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
    {
        for (&slot_id, &expert_id) in slots.iter().zip(experts.iter()) {
            if let Some(expert) = moe.experts.get(expert_id.get()) {
                expert.write_into_slot(pool.as_ref(), slot_id)?;
            }
        }
    }
    Ok(())
}

fn copy_topk_to_stack<'a, const N: usize>(
    topk_indices: &[u32],
    stack_experts: &'a mut [ExpertId; N],
) -> flm_common::Result<&'a [ExpertId]> {
    let count = topk_indices.len().min(N);
    for (dst, &idx) in stack_experts
        .iter_mut()
        .zip(topk_indices.iter().take(count))
    {
        *dst = ExpertId::new(idx as usize);
    }
    stack_experts.get(..count).ok_or_else(|| {
        flm_common::Error::InvalidShape("topk_indices exceeds stack capacity".to_owned())
    })
}

/// Phase 1 of two-phase residency overlap: pins requested experts and immediately dispatches
/// [`Priority::High`] repair tickets to [`flm_stream::IoPool`] workers before CPU command recording.
///
/// # Errors
/// Returns [`flm_common::Error`] if residency repair request submission fails.
pub fn begin_layer_residency_repairs(
    state: &mut SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
) -> flm_common::Result<Option<flm_stream::PendingLayerRepair>> {
    if !state.is_streaming_active() {
        return Ok(None);
    }
    if state.coordinator().is_some_and(|c| {
        c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
    }) {
        return Ok(None);
    }
    let mut stack_experts = [ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
    let actual_experts = copy_topk_to_stack(topk_indices, &mut stack_experts)?;
    if let Some(coord) = state.coordinator_mut() {
        let pending = coord
            .begin_layer_repairs(layer_idx, actual_experts)
            .map_err(|err| {
                flm_common::Error::Compute(format!("Residency repair start failed: {err}"))
            })?;
        return Ok(Some(pending));
    }
    Ok(None)
}

/// Asynchronously complete pending layer residency repairs (`L67.1.4`).
///
/// # Errors
/// Returns [`flm_common::Error`] if residency completion fails.
pub async fn complete_layer_residency_repairs_async(
    model: &flm_model::model::Model,
    state: &mut SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
    pending: Option<&flm_stream::PendingLayerRepair>,
) -> flm_common::Result<()> {
    if let Some(pending_repair) = pending {
        if let Some(coord) = state.coordinator_mut() {
            coord
                .complete_layer_repairs_async(pending_repair)
                .await
                .map_err(|err| {
                    flm_common::Error::Compute(format!("Residency completion failed: {err}"))
                })?;
        }
        if let Some(slots) = pending_repair
            .resolved_slots
            .get(..pending_repair.slot_count)
        {
            let mut stack_experts = [ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
            let actual_experts = copy_topk_to_stack(topk_indices, &mut stack_experts)?;
            write_synthetic_expert_bundles(model, state, layer_idx, slots, actual_experts)?;
        }
        return Ok(());
    }
    resolve_layer_residency_async(model, state, layer_idx, topk_indices).await
}

/// Asynchronously resolve residency hits, misses, and sync repairs for routed `MoE` experts (`L67.1.4`).
///
/// # Errors
/// Returns [`flm_common::Error`] if residency repair request fails.
pub async fn resolve_layer_residency_async(
    model: &flm_model::model::Model,
    state: &mut SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
) -> flm_common::Result<()> {
    if !state.is_streaming_active() {
        return Ok(());
    }
    if state.coordinator().is_some_and(|c| {
        c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
    }) {
        return Ok(());
    }
    let mut stack_experts = [ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
    let actual_experts = copy_topk_to_stack(topk_indices, &mut stack_experts)?;
    if let Some(coord) = state.coordinator_mut() {
        let slot_vec = coord
            .resolve_layer_experts_async(layer_idx, actual_experts)
            .await
            .map_err(|err| {
                flm_common::Error::Compute(format!("Async residency resolution failed: {err}"))
            })?;
        write_synthetic_expert_bundles(model, state, layer_idx, &slot_vec, actual_experts)?;
    }
    Ok(())
}

/// Completes asynchronous layer residency repairs and expert slot activations.
///
/// # Errors
/// Returns [`flm_common::Error`] if residency completion fails.
pub fn complete_layer_residency_repairs(
    model: &flm_model::model::Model,
    state: &mut SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
    pending: Option<&flm_stream::PendingLayerRepair>,
) -> flm_common::Result<()> {
    if let Some(pending_repair) = pending {
        if let Some(coord) = state.coordinator_mut() {
            coord
                .complete_layer_repairs(pending_repair)
                .map_err(|err| {
                    flm_common::Error::Compute(format!("Residency completion failed: {err}"))
                })?;
        }
        if let Some(slots) = pending_repair
            .resolved_slots
            .get(..pending_repair.slot_count)
        {
            let mut stack_experts = [ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
            let actual_experts = copy_topk_to_stack(topk_indices, &mut stack_experts)?;
            write_synthetic_expert_bundles(model, state, layer_idx, slots, actual_experts)?;
        }
        return Ok(());
    }
    resolve_layer_residency(model, state, layer_idx, topk_indices)
}

/// Resolve residency hits, misses, and sync repairs for routed `MoE` experts without heap allocations (`L38.D5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if residency repair request fails.
pub fn resolve_layer_residency(
    model: &flm_model::model::Model,
    state: &mut SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
) -> flm_common::Result<()> {
    if !state.is_streaming_active() {
        return Ok(());
    }
    if state.coordinator().is_some_and(|c| {
        c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
    }) {
        return Ok(());
    }
    let mut stack_experts = [ExpertId::new(0); flm_stream::MAX_STACK_LAYER_EXPERTS];
    let actual_experts = copy_topk_to_stack(topk_indices, &mut stack_experts)?;
    if let Some(coord) = state.coordinator_mut() {
        let mut stack_slots = [flm_common::SlotId::new(0); flm_stream::MAX_STACK_LAYER_EXPERTS];
        let resolved_count = coord
            .resolve_layer_experts_into(layer_idx, actual_experts, &mut stack_slots)
            .map_err(|err| {
                flm_common::Error::Compute(format!("Residency resolution failed: {err}"))
            })?;
        if let Some(slot_ids) = stack_slots.get(..resolved_count) {
            write_synthetic_expert_bundles(model, state, layer_idx, slot_ids, actual_experts)?;
        }
        return Ok(());
    }

    let mut stack_pred = [0usize; MAX_STACK_PREFETCH_TARGETS];
    let mut pred_len = 0usize;
    let has_pred = if let Some(s) = state.predicted_experts_for_layer(layer_idx.get()) {
        pred_len = s.len().min(MAX_STACK_PREFETCH_TARGETS);
        if let (Some(dst), Some(src)) = (stack_pred.get_mut(..pred_len), s.get(..pred_len)) {
            dst.copy_from_slice(src);
        }
        true
    } else {
        false
    };

    let Some(pool) = state.slot_pool.as_ref().map(Arc::clone) else {
        return Ok(());
    };
    let Some(residency) = state.residency.as_mut() else {
        return Ok(());
    };

    if has_pred && let Some(pred_slice) = stack_pred.get(..pred_len) {
        let wasted = pred_slice
            .iter()
            .filter(|&&p| !topk_indices.iter().any(|&r| r as usize == p))
            .count() as u64;
        residency.metrics_mut().wasted_prefetch += wasted;
    }

    let slot_bytes = pool.slot_bytes() as u64;
    for &idx in topk_indices {
        let expert_id = ExpertId::new(idx as usize);
        let was_predicted = has_pred
            && stack_pred
                .get(..pred_len)
                .is_some_and(|pred_slice| pred_slice.contains(&(idx as usize)));
        match residency.lookup(layer_idx, expert_id) {
            Residency::Resident(_) | Residency::Loading(_) => {
                if was_predicted {
                    residency.metrics_mut().prefetch_hits += 1;
                }
            }
            Residency::Absent => {
                let maybe_ticket = residency
                    .request_single(layer_idx, expert_id, Priority::High)
                    .map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "Residency repair request failed: {err}"
                        ))
                    })?;
                if let Some(ticket) = maybe_ticket {
                    if let Some(layer) = model.layers.get(ticket.layer.get())
                        && let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
                        && let Some(expert) = moe.experts.get(ticket.expert.get())
                    {
                        expert.write_into_slot(pool.as_ref(), ticket.slot)?;
                    }
                    residency.metrics_mut().sync_repairs += 1;
                    residency.metrics_mut().bytes_loaded += slot_bytes;
                    residency.complete_ticket(ticket);
                }
            }
        }
    }
    Ok(())
}

/// Map top-k expert IDs to resident slot IDs in the streaming slot pool.
#[must_use]
pub fn map_resident_slots(
    state: &SessionState,
    layer_idx: LayerIdx,
    topk_indices: &[u32],
    out_slots: &mut [u32],
) -> usize {
    let Some(pool) = state.slot_pool() else {
        return 0;
    };
    let overflow = match u32::try_from(pool.overflow_slot().get()) {
        Ok(v) => v,
        Err(err) => {
            tracing::error!(error = %err, "overflow slot index exceeds u32");
            0
        }
    };
    let count = topk_indices.len().min(out_slots.len());
    if let Some(residency) = state.residency() {
        for (i, &exp_id) in topk_indices.iter().take(count).enumerate() {
            let expert_id = match usize::try_from(exp_id) {
                Ok(v) => ExpertId::new(v),
                Err(err) => {
                    tracing::error!(error = %err, "exp_id exceeds usize");
                    continue;
                }
            };
            let slot = match residency.peek(layer_idx, expert_id) {
                Residency::Resident(slot_id) => match u32::try_from(slot_id.get()) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::error!(error = %err, "slot_id exceeds u32");
                        overflow
                    }
                },
                _ => overflow,
            };
            if let Some(target) = out_slots.get_mut(i) {
                *target = slot;
            }
        }
    } else if let Some(target) = out_slots.get_mut(..count) {
        target.fill(overflow);
    }
    count
}

/// Build forward parameters borrowing GPU resources and model state.
#[must_use]
pub fn forward_params<'a>(
    gpu: &'a GpuDecodeState,
    model_state: &'a ModelState,
    hidden_clip: Option<f32>,
    slot_pool: Option<SlotPoolBinding<'a>>,
    profiler: Option<&'a flm_model::model::DecodeProfiler>,
) -> ForwardParams<'a> {
    flm_model::model::register_arena_in_token_id_buf(
        gpu.arena.device_buffer(),
        &gpu.in_token_id_buf,
    );
    let inline_gpu_sampling_will_run = match crate::sampling::InlineSamplingPlan::for_gpu(gpu) {
        Ok(plan) => plan.dispatches_device_sampler(),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "No inline sampling plan; the forward pass writes the argmax token itself"
            );
            false
        }
    };
    let out_token_id: Option<&dyn gpu_compute::Binding> = if inline_gpu_sampling_will_run {
        None
    } else {
        Some(&gpu.out_token_id_buf)
    };
    ForwardParams {
        kernels: &gpu.kernels,
        weights: &gpu.weights,
        state: model_state,
        h_buf: &gpu.h_buf,
        arena: &gpu.arena,
        region_pool: Some(&gpu.scratch_regions),
        out_logits: &gpu.out_logits_buf,
        hidden_clip,
        clip_counter_buf: Some(&gpu.clip_counter_buf),
        out_token_id,
        slot_pool,
        profiler,
        taps: None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::{ExpertId, LayerIdx, SlotId};
    use flm_model::{Model, ModelConfig};
    use flm_stream::{MultiChunkSlotPool, ResidencyManager, SlotPool, StreamMode};

    use super::ensure_streaming_resources;
    use crate::state::SessionState;

    fn create_test_model_and_store() -> (Model, Arc<flm_stream::ExpertStore>) {
        let mut config =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .expect("TinyModelSpec config parse");
        config.hidden_size = 16;
        config.num_attention_heads = 2;
        config.num_key_value_heads = 2;
        config.head_dim = 8;
        config.intermediate_size = 32;
        config.moe_intermediate_size = 32;
        config.moe_shared_expert_intermediate_size = 32;
        config.vocab_size = 32;
        config.max_position_embeddings = 64;
        config.num_hidden_layers = 24;
        config.first_k_dense_replace = 1;
        config.num_experts = 128;
        config.num_experts_per_tok = 8;

        let device: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::wgpu::WgpuDevice::new()
        {
            Ok(dev) => Arc::new(dev),
            Err(err) => {
                tracing::debug!(error = %err, "WgpuDevice::new failed in test helper; falling back to Vulkan Context");
                let ctx = gpu_compute::vulkan::Context::new().expect("Vulkan context");
                Arc::new(ctx)
            }
        };

        let mut raw_st = Vec::new();
        raw_st.extend_from_slice(&2u64.to_le_bytes());
        raw_st.extend_from_slice(b"{}");
        let source = Box::new(flm_safetensors::SliceSource::new(raw_st));
        let st =
            flm_safetensors::SafeTensors::from_source(source).expect("valid empty safetensors");
        let store = Arc::new(flm_stream::ExpertStore::new(Arc::new(st)));

        let model = Model::zeros(device, &config).with_expert_store(Arc::clone(&store));
        (model, store)
    }

    #[test]
    fn test_ensure_streaming_resources_partial_pool_keeps_io_active() {
        let (model, _store) = create_test_model_and_store();
        let pool: Arc<dyn SlotPool> =
            Arc::new(MultiChunkSlotPool::new_host(100, 1024, 2048).expect("host pool"));
        let layer_counts = crate::stream_init::model_layer_expert_counts(&model);
        let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);

        // Preload 100 experts (pool capacity full, but model is NOT fully resident: 100 / 2944)
        for i in 0..100 {
            residency.mark_resident(LayerIdx::new(1), ExpertId::new(i), SlotId::new(i));
        }
        assert_eq!(residency.num_resident(), 100);
        assert!(!residency.is_fully_resident());

        let mut state = SessionState::from_config(&model.config)
            .with_slot_pool(Arc::clone(&pool))
            .with_residency(residency);

        ensure_streaming_resources(&model, &mut state);

        let coordinator = state.coordinator.as_ref().expect("coordinator initialized");
        assert_eq!(
            coordinator.mode(),
            StreamMode::Verify,
            "partial residency (100 / 2944) must keep StreamMode::Verify"
        );
        assert!(
            coordinator.io_pool().is_some(),
            "IoPool must remain active when not fully resident (100 / 2944)"
        );
        assert!(
            coordinator
                .residency()
                .layer_partition(LayerIdx::new(1))
                .is_some(),
            "Layer partitions must be configured on residency manager"
        );
    }

    #[test]
    fn test_ensure_streaming_resources_all_resident_switches_mode() {
        let (model, _store) = create_test_model_and_store();
        let pool: Arc<dyn SlotPool> =
            Arc::new(MultiChunkSlotPool::new_host(2944, 1024, 2048).expect("host pool"));
        let layer_counts = crate::stream_init::model_layer_expert_counts(&model);
        let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);

        // Preload all 2944 experts across the 23 MoE layers
        let mut slot = 0usize;
        for layer in 1..24 {
            for exp in 0..128 {
                residency.mark_resident(
                    LayerIdx::new(layer),
                    ExpertId::new(exp),
                    SlotId::new(slot),
                );
                slot += 1;
            }
        }
        assert_eq!(residency.num_resident(), 2944);
        assert!(residency.is_fully_resident());

        let mut state = SessionState::from_config(&model.config)
            .with_slot_pool(Arc::clone(&pool))
            .with_residency(residency);

        ensure_streaming_resources(&model, &mut state);

        let coordinator = state.coordinator.as_ref().expect("coordinator initialized");
        assert_eq!(
            coordinator.mode(),
            StreamMode::Resident,
            "full residency (2944 / 2944) must switch to StreamMode::Resident"
        );
        assert!(
            coordinator.io_pool().is_none(),
            "IoPool must be disabled when fully resident"
        );
    }
}
