//! Discrete-GPU `PCIe` `GTT` command-buffer slicing policy preventing Linux `amdgpu` / WDDM
//! `2.0 s` ring TDR (`VK_ERROR_DEVICE_LOST`) when GPU-allocated weights spill beyond on-card
//! `DEVICE_LOCAL` VRAM.

use std::{ops::Range, sync::Arc};

use flm_common::LayerIdx;
use flm_model::model::{
    GraphWeights, Model,
    graph_weights::{AttentionWeights, MlpWeights},
};
use gpu_compute::{DeviceCaps, DeviceKindHint, UploadStrategy};

use super::probe_device_vram_bytes;
use crate::prefill::batched_gemm::AFFINE8_DIRECT_BATCHED_QMV_MAX_M;

/// Maximum discrete-GPU `GTT` weight traffic (`1.25 GiB`) permitted per `vkQueueSubmit`.
///
/// Corresponds to ~180 ms over `PCIe` 4.0×4 (~7 GB/s), preventing Linux `amdgpu` / WDDM `2.0 s`
/// ring TDR timeouts (`VK_ERROR_DEVICE_LOST`).
pub const MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES: u64 = 1_280 * 1024 * 1024;

/// M-tile height used by tiled 4-bit GEMM and integer MMQ prefill kernels (`32` rows/tile),
/// bounding how many passes over a layer's spilled `GTT` weights a `batch_tokens`-row prefill makes.
const PREFILL_WEIGHT_REUSE_TILE_M: usize = 32;

/// Returns `true` when `caps` describes a discrete (non-unified-memory) GPU whose `GTT` spillover
/// traverses a `PCIe` link subject to OS ring TDR timeouts.
#[must_use]
pub const fn is_discrete_non_unified_gpu(caps: &DeviceCaps) -> bool {
    match caps.kind_hint {
        DeviceKindHint::DiscreteGpu => true,
        DeviceKindHint::IntegratedGpu | DeviceKindHint::Cpu => false,
        _ => matches!(caps.upload_strategy, UploadStrategy::StagingBufferCopy),
    }
}

/// Number of `M`-tile weight passes performed by a `batch_tokens`-row batched prefill chunk.
#[must_use]
pub const fn prefill_weight_passes_for_chunk(batch_tokens: usize) -> usize {
    let clamped = if batch_tokens == 0 { 1 } else { batch_tokens };
    clamped.div_ceil(PREFILL_WEIGHT_REUSE_TILE_M)
}

/// Pure discrete-GPU `GTT` command-buffer layer-slicing policy.
///
/// Returns `None` (single submission, zero overhead) on unified-memory devices (`Mali-G710`, Apple
/// Silicon, AMD APU, CPU), when `device_local_vram_bytes` is unreported/zero, when all
/// GPU-allocated weight bytes fit inside `device_local_vram_bytes`, or when total spilled `GTT`
/// traffic across the entire pass fits within [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`].
///
/// When spilled `GTT` traffic exceeds [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`], returns
/// `Some(max_layers)` in `1..num_layers` bounding each `vkQueueSubmit` to at most
/// [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`] of `GTT` weight reads.
#[must_use]
pub fn compute_discrete_gtt_max_layers_per_submit(
    caps: &DeviceCaps,
    device_local_vram_bytes: Option<u64>,
    total_gpu_weight_bytes: u64,
    active_layer_weight_bytes: u64,
    num_layers: usize,
    weight_passes_per_layer: usize,
) -> Option<usize> {
    if !is_discrete_non_unified_gpu(caps) || num_layers <= 1 {
        return None;
    }
    let vram = device_local_vram_bytes.filter(|&bytes| bytes > 0)?;
    if total_gpu_weight_bytes <= vram {
        return None;
    }
    let spilled_bytes = total_gpu_weight_bytes.saturating_sub(vram);
    let passes_u64 = weight_passes_per_layer.max(1) as u64;
    if spilled_bytes.saturating_mul(passes_u64) <= MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES {
        return None;
    }
    let layers_u64 = num_layers as u64;
    let per_layer_bytes = active_layer_weight_bytes
        .max(spilled_bytes)
        .div_ceil(layers_u64)
        .max(1);
    let effective_layer_bytes = per_layer_bytes.saturating_mul(passes_u64).max(1);
    let slice_layers_u64 = MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES
        .div_euclid(effective_layer_bytes)
        .max(1);
    if slice_layers_u64 >= layers_u64 {
        return None;
    }
    match usize::try_from(slice_layers_u64) {
        Ok(max_layers) if max_layers < num_layers => Some(max_layers),
        Ok(_) => None,
        Err(err) => {
            tracing::warn!(
                slice_layers_u64,
                error = %err,
                "discrete GTT slice layer count exceeded usize"
            );
            None
        }
    }
}

/// Pure discrete-GPU `GTT` prefill token-chunk cap when even a single layer's `M`-tile weight
/// passes at `requested_chunk_tokens` would exceed [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`].
///
/// Returns `None` on unified-memory devices, when weights fit inside `device_local_vram_bytes`,
/// or when a single layer at `requested_chunk_tokens` already stays within
/// [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`]. Otherwise returns a power-of-two chunk cap
/// (`>= PREFILL_WEIGHT_REUSE_TILE_M`) strictly smaller than `requested_chunk_tokens` so each
/// single-layer `vkQueueSubmit` stays under the OS `2.0 s` ring TDR ceiling with headroom for
/// attention/KV and auxiliary embedding passes.
#[must_use]
pub fn compute_discrete_gtt_max_prefill_chunk_tokens(
    caps: &DeviceCaps,
    device_local_vram_bytes: Option<u64>,
    total_gpu_weight_bytes: u64,
    active_layer_weight_bytes: u64,
    num_layers: usize,
    requested_chunk_tokens: usize,
) -> Option<usize> {
    if !is_discrete_non_unified_gpu(caps)
        || num_layers == 0
        || requested_chunk_tokens <= PREFILL_WEIGHT_REUSE_TILE_M
    {
        return None;
    }
    let vram = device_local_vram_bytes.filter(|&bytes| bytes > 0)?;
    if total_gpu_weight_bytes <= vram {
        return None;
    }
    let spilled_bytes = total_gpu_weight_bytes.saturating_sub(vram);
    let layers_u64 = num_layers as u64;
    let per_layer_bytes = active_layer_weight_bytes
        .max(spilled_bytes)
        .div_ceil(layers_u64)
        .max(1);
    let requested_passes = prefill_weight_passes_for_chunk(requested_chunk_tokens) as u64;
    if per_layer_bytes.saturating_mul(requested_passes) <= MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES {
        return None;
    }
    let max_passes_u64 = MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES
        .div_euclid(per_layer_bytes)
        .max(1);
    let max_passes = match usize::try_from(max_passes_u64) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(
                max_passes_u64,
                error = %err,
                "discrete GTT prefill chunk pass count exceeded usize"
            );
            return None;
        }
    };
    let raw_tokens = max_passes
        .saturating_mul(PREFILL_WEIGHT_REUSE_TILE_M)
        .max(PREFILL_WEIGHT_REUSE_TILE_M);
    let shift = usize::BITS - 1 - raw_tokens.leading_zeros();
    let capped = (1_usize << shift).max(PREFILL_WEIGHT_REUSE_TILE_M);
    (capped < requested_chunk_tokens).then_some(capped)
}

/// Pure discrete-GPU `GTT` slicing policy for sequential per-token layer-range streams executing
/// `sequential_token_passes` tokens across `range_layers` layers in one command stream.
///
/// Returns `Some(max_layer_steps_per_submit)` in `1..(range_layers * sequential_token_passes)`
/// when spilled `GTT` traffic across the combined stream exceeds
/// [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`], or `None` when a single submission is safe.
#[must_use]
pub fn compute_discrete_gtt_max_layer_steps_for_sequential_stream(
    caps: &DeviceCaps,
    device_local_vram_bytes: Option<u64>,
    total_gpu_weight_bytes: u64,
    range_layer_weight_bytes: u64,
    range_layers: usize,
    sequential_token_passes: usize,
) -> Option<usize> {
    let total_steps = range_layers.saturating_mul(sequential_token_passes.max(1));
    if !is_discrete_non_unified_gpu(caps) || range_layers == 0 || total_steps <= 1 {
        return None;
    }
    let vram = device_local_vram_bytes.filter(|&bytes| bytes > 0)?;
    if total_gpu_weight_bytes <= vram {
        return None;
    }
    let spilled_bytes = total_gpu_weight_bytes.saturating_sub(vram);
    let passes_u64 = sequential_token_passes.max(1) as u64;
    if spilled_bytes.saturating_mul(passes_u64) <= MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES {
        return None;
    }
    let per_layer_bytes = range_layer_weight_bytes
        .max(spilled_bytes)
        .div_ceil(range_layers as u64)
        .max(1);
    let slice_steps_u64 = MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES
        .div_euclid(per_layer_bytes)
        .max(1);
    let total_steps_u64 = total_steps as u64;
    if slice_steps_u64 >= total_steps_u64 {
        return None;
    }
    match usize::try_from(slice_steps_u64) {
        Ok(max_steps) if max_steps < total_steps => Some(max_steps),
        Ok(_) => None,
        Err(err) => {
            tracing::warn!(
                slice_steps_u64,
                error = %err,
                "discrete GTT sequential stream slice count exceeded usize"
            );
            None
        }
    }
}

fn slot_pool_allocated_bytes(slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>) -> u64 {
    slot_pool.map_or(0, |sp| {
        (sp.total_slots() as u64).saturating_mul(sp.stride_bytes() as u64)
    })
}

/// Number of quantized-weight traffic passes performed per `Affine8` layer on a discrete GPU for
/// a `batch_tokens`-row batched prefill chunk.
///
/// Mirrors `record_affine8_gemm_accum`: `M <= AFFINE8_DIRECT_BATCHED_QMV_MAX_M` (`8`) executes
/// batched `qmv_affine8_fast` (`wid.z = M`, `M` weight reads), while larger batches execute
/// zero-scratch register-blocked `gemm_affine8_tiled_m16` (`9..=16`, `1` weight read) or
/// `gemm_affine8_tiled` (`M > 16`, `ceil(M / 32)` weight reads).
#[must_use]
const fn prefill_weight_passes_for_affine8_chunk(batch_tokens: usize) -> usize {
    if batch_tokens <= 1 {
        return 1;
    }
    let direct_cap = AFFINE8_DIRECT_BATCHED_QMV_MAX_M as usize;
    if batch_tokens <= direct_cap {
        return batch_tokens;
    }
    prefill_weight_passes_for_chunk(batch_tokens)
}

fn weights_has_affine8_layer(model: &Model, weights: &GraphWeights) -> bool {
    model.layers.iter().filter(|l| l.is_active()).any(|layer| {
        match weights.layer(layer.layer_idx) {
            Ok(lw) => {
                let attn_a8 = matches!(
                    &lw.attention,
                    AttentionWeights::Gqa(g)
                        if g.q.is_affine8()
                            || g.k.is_affine8()
                            || g.v.is_affine8()
                            || g.o.is_affine8()
                );
                let mlp_a8 = match &lw.mlp {
                    MlpWeights::Dense(d) => {
                        d.gate.is_affine8() || d.up.is_affine8() || d.down.is_affine8()
                    }
                    MlpWeights::Moe(m) => {
                        m.shared_gate.is_affine8()
                            || m.shared_up.is_affine8()
                            || m.shared_down.is_affine8()
                            || m.experts_gate.is_affine8()
                            || m.experts_up.is_affine8()
                            || m.experts_down.is_affine8()
                    }
                };
                attn_a8 || mlp_a8
            }
            Err(err) => {
                tracing::trace!(
                    layer = layer.layer_idx.get(),
                    error = %err,
                    "skipping unavailable layer while checking Affine8 GTT slicing"
                );
                false
            }
        }
    })
}

/// Resolves `max_layers_per_submit` for full-model decode (`batch_tokens = 1`) or batched GPU
/// prefill (`batch_tokens = chunk_len`) using live `DEVICE_LOCAL` VRAM and `GraphWeights` bytes.
#[must_use]
pub fn resolve_discrete_gtt_max_layers_per_submit(
    model: &Model,
    weights: &GraphWeights,
    slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>,
    batch_tokens: usize,
) -> Option<usize> {
    if !is_discrete_non_unified_gpu(model.context.caps()) {
        return None;
    }
    let slot_bytes = slot_pool_allocated_bytes(slot_pool);
    let total_gpu_weight_bytes = weights.streamed_device_bytes().saturating_add(slot_bytes);
    let active_layer_weight_bytes = weights
        .active_layer_device_bytes()
        .saturating_add(slot_bytes);
    let active_layers = model.layers.iter().filter(|l| l.is_active()).count();
    let vram = probe_device_vram_bytes(model.context.as_ref());
    let base_passes = prefill_weight_passes_for_chunk(batch_tokens);
    let weight_passes = if batch_tokens > 1 && weights_has_affine8_layer(model, weights) {
        base_passes.max(prefill_weight_passes_for_affine8_chunk(batch_tokens))
    } else {
        base_passes
    };
    let max_layers = compute_discrete_gtt_max_layers_per_submit(
        model.context.caps(),
        vram,
        total_gpu_weight_bytes,
        active_layer_weight_bytes,
        active_layers,
        weight_passes,
    );
    if let Some(cap) = max_layers {
        tracing::debug!(
            batch_tokens,
            weight_passes,
            max_layers_per_submit = cap,
            active_layers,
            total_gpu_weight_bytes,
            "slicing discrete-GPU GTT command stream"
        );
    }
    max_layers
}

/// Resolves an upper bound on batched GPU prefill chunk tokens when a single layer at
/// `requested_chunk_tokens` would exceed [`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`] on a
/// VRAM-spilled discrete GPU.
#[must_use]
pub fn resolve_discrete_gtt_max_prefill_chunk_tokens(
    model: &Model,
    weights: &GraphWeights,
    slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>,
    requested_chunk_tokens: usize,
) -> Option<usize> {
    if !is_discrete_non_unified_gpu(model.context.caps()) {
        return None;
    }
    let slot_bytes = slot_pool_allocated_bytes(slot_pool);
    let total_gpu_weight_bytes = weights.streamed_device_bytes().saturating_add(slot_bytes);
    let active_layer_weight_bytes = weights
        .active_layer_device_bytes()
        .saturating_add(slot_bytes);
    let active_layers = model.layers.iter().filter(|l| l.is_active()).count();
    let vram = probe_device_vram_bytes(model.context.as_ref());
    let cap = compute_discrete_gtt_max_prefill_chunk_tokens(
        model.context.caps(),
        vram,
        total_gpu_weight_bytes,
        active_layer_weight_bytes,
        active_layers,
        requested_chunk_tokens,
    );
    if let Some(max_tokens) = cap {
        tracing::debug!(
            requested_chunk_tokens,
            max_prefill_chunk_tokens = max_tokens,
            active_layers,
            total_gpu_weight_bytes,
            "capping discrete-GPU GTT prefill chunk size"
        );
    }
    cap
}

/// Resolves `max_layer_steps_per_submit` for a GPU layer-range execution covering `range` across
/// `sequential_token_passes` sequential tokens inside one `CommandStream`.
#[must_use]
pub fn resolve_discrete_gtt_max_layer_steps_for_range(
    model: &Model,
    weights: &GraphWeights,
    slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>,
    range: Range<usize>,
    sequential_token_passes: usize,
) -> Option<usize> {
    if !is_discrete_non_unified_gpu(model.context.caps()) {
        return None;
    }
    let slot_bytes = slot_pool_allocated_bytes(slot_pool);
    let total_gpu_weight_bytes = weights.streamed_device_bytes().saturating_add(slot_bytes);
    let mut range_layer_weight_bytes = slot_bytes;
    for idx in range.clone() {
        match weights.layer(LayerIdx::new(idx)) {
            Ok(lw) => {
                range_layer_weight_bytes =
                    range_layer_weight_bytes.saturating_add(lw.device_bytes());
            }
            Err(err) => {
                tracing::trace!(layer = idx, error = %err, "skipping inactive layer in GTT range byte sum");
            }
        }
    }
    let range_layers = range.end.saturating_sub(range.start);
    let vram = probe_device_vram_bytes(model.context.as_ref());
    compute_discrete_gtt_max_layer_steps_for_sequential_stream(
        model.context.caps(),
        vram,
        total_gpu_weight_bytes,
        range_layer_weight_bytes,
        range_layers,
        sequential_token_passes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn affine8_prefill_passes_match_direct_qmv_and_tiled_gemm_paths() {
        assert_eq!(prefill_weight_passes_for_affine8_chunk(0), 1);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(1), 1);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(6), 6);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(8), 8);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(15), 1);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(32), 1);
        assert_eq!(prefill_weight_passes_for_affine8_chunk(128), 4);
    }

    #[test]
    fn affine8_spilled_discrete_model_slices_for_direct_qmv_and_tiled_gemm() {
        use gpu_compute::ComputeDevice as _;
        let mut caps = flm_ops::CpuDevice::new().caps().clone();
        caps.kind_hint = DeviceKindHint::DiscreteGpu;
        caps.upload_strategy = UploadStrategy::StagingBufferCopy;
        let total = 5_865 * MIB;
        let active = 42 * 85 * MIB;
        assert_eq!(
            compute_discrete_gtt_max_layers_per_submit(
                &caps,
                Some(4 * GIB),
                total,
                active,
                42,
                prefill_weight_passes_for_affine8_chunk(6),
            ),
            Some(2)
        );
        assert_eq!(
            compute_discrete_gtt_max_layers_per_submit(
                &caps,
                Some(4 * GIB),
                total,
                active,
                42,
                prefill_weight_passes_for_affine8_chunk(15),
            ),
            Some(15)
        );
        assert_eq!(
            compute_discrete_gtt_max_layers_per_submit(
                &caps,
                Some(4 * GIB),
                total,
                active,
                42,
                prefill_weight_passes_for_affine8_chunk(128),
            ),
            Some(3)
        );
    }

    #[test]
    fn spilled_discrete_model_caps_prefill_chunk_tokens_when_single_layer_exceeds_slice_budget() {
        use gpu_compute::ComputeDevice as _;
        let mut caps = flm_ops::CpuDevice::new().caps().clone();
        caps.kind_hint = DeviceKindHint::DiscreteGpu;
        caps.upload_strategy = UploadStrategy::StagingBufferCopy;
        let total = 4_295 * MIB;
        let active = 42 * 102 * MIB;
        assert_eq!(
            compute_discrete_gtt_max_prefill_chunk_tokens(
                &caps,
                Some(4 * GIB),
                total,
                active,
                42,
                2048,
            ),
            Some(256)
        );
        assert_eq!(
            compute_discrete_gtt_max_prefill_chunk_tokens(
                &caps,
                Some(4 * GIB),
                total,
                active,
                42,
                256,
            ),
            None
        );
        assert_eq!(
            compute_discrete_gtt_max_prefill_chunk_tokens(
                &caps,
                Some(8 * GIB),
                total,
                active,
                42,
                2048,
            ),
            None
        );
        let mut unified = caps;
        unified.kind_hint = DeviceKindHint::IntegratedGpu;
        assert_eq!(
            compute_discrete_gtt_max_prefill_chunk_tokens(
                &unified,
                Some(4 * GIB),
                total,
                active,
                42,
                2048,
            ),
            None
        );
    }
}
