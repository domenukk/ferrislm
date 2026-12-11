//! Per-layer `MoE` routing history captured on the device during single-token decode
//! (`L103.E.1`, `L164.D.3`).
//!
//! Every `MoE` layer's router writes its top-k expert ids into the shared single-layer
//! `router.indices` buffer, which the next layer overwrites. `record_routed_topk_history_copy`
//! appends a device-side copy of each layer's ids into its own `[layer, top_k]` row of
//! `moe_topk_idx` inside the token's command stream, so the per-layer routing survives to the
//! end of the token without a host fence. Finalization then records exactly the layers whose
//! routing was not already read back per layer, each from its own row — never one layer's ids
//! replicated across all layers.

use flm_common::{LayerIdx, MlpKind};

use crate::{
    decode::helpers::{MAX_STACK_ROUTER_READBACK, map_compute_error},
    state::GpuDecodeState,
    state_machine::machine::DecodeStateMachine,
};

/// Upper bound on decoder layers tracked by one [`RoutedLayerSet`]; a fixed capacity keeps the
/// per-token set allocation-free.
pub const MAX_ROUTED_LAYERS: usize = 256;
/// Bits per word of the [`RoutedLayerSet`] bitmap.
const ROUTED_LAYER_WORD_BITS: usize = u64::BITS as usize;
/// Words backing the [`RoutedLayerSet`] bitmap.
const ROUTED_LAYER_WORDS: usize = MAX_ROUTED_LAYERS.div_ceil(ROUTED_LAYER_WORD_BITS);
/// Bytes of one expert id in the device routing history.
const EXPERT_ID_BYTES: usize = size_of::<u32>();

/// Fixed-capacity set of layers whose `MoE` routing was recorded during the current token.
///
/// Replaces a `u64` mask indexed by `layer & 63`, which aliased layer `l` with `l + 64`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutedLayerSet {
    words: [u64; ROUTED_LAYER_WORDS],
}

impl RoutedLayerSet {
    /// Verify that a model with `num_layers` decoder layers fits the set's capacity.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `num_layers` exceeds [`MAX_ROUTED_LAYERS`].
    pub fn ensure_capacity(num_layers: usize) -> flm_common::Result<()> {
        if num_layers > MAX_ROUTED_LAYERS {
            return Err(flm_common::Error::InvalidShape(format!(
                "model has {num_layers} layers; per-token routing history tracks at most {MAX_ROUTED_LAYERS}"
            )));
        }
        Ok(())
    }

    fn locate(layer: usize) -> flm_common::Result<(usize, u64)> {
        Self::ensure_capacity(layer.saturating_add(1))?;
        Ok((
            layer.div_euclid(ROUTED_LAYER_WORD_BITS),
            1u64 << layer.rem_euclid(ROUTED_LAYER_WORD_BITS),
        ))
    }

    /// Mark `layer` as recorded.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `layer` is outside the set's capacity.
    pub fn insert(&mut self, layer: usize) -> flm_common::Result<()> {
        let (word, bit) = Self::locate(layer)?;
        let slot = self.words.get_mut(word).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!("routed layer word {word} out of range"))
        })?;
        *slot |= bit;
        Ok(())
    }

    /// Whether `layer` was recorded.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `layer` is outside the set's capacity.
    pub fn contains(&self, layer: usize) -> flm_common::Result<bool> {
        let (word, bit) = Self::locate(layer)?;
        let slot = self.words.get(word).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!("routed layer word {word} out of range"))
        })?;
        Ok(slot & bit != 0)
    }

    /// Returns `true` when no layers have been recorded in this set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }
}

/// First element of `layer`'s row in the `[num_layers, row_stride]` device routing history,
/// validated to hold `width` expert ids.
fn history_row(
    layer: usize,
    row_stride: usize,
    width: usize,
    history_len: usize,
) -> flm_common::Result<usize> {
    if width > row_stride {
        return Err(flm_common::Error::InvalidShape(format!(
            "layer {layer} routes top_k {width} but routing history rows hold {row_stride}"
        )));
    }
    let start = layer.checked_mul(row_stride).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!("routing history offset overflow at layer {layer}"))
    })?;
    if start.saturating_add(width) > history_len {
        return Err(flm_common::Error::InvalidShape(format!(
            "routing history row of layer {layer} (top_k {width}) exceeds moe_topk_idx length {history_len}"
        )));
    }
    Ok(start)
}

/// The `MoE` block of `layer`, or a typed error when the layer is missing or dense.
fn moe_block(
    model: &flm_model::model::Model,
    layer: usize,
) -> flm_common::Result<&flm_model::modules::MoeBlock> {
    match model.layers.get(layer).map(|l| &l.mlp) {
        Some(flm_model::MlpModule::Moe(moe)) => Ok(moe),
        Some(flm_model::MlpModule::Dense(_)) => Err(flm_common::Error::InvalidShape(format!(
            "layer {layer} is planned as MoE but holds a dense MLP"
        ))),
        None => Err(flm_common::Error::InvalidShape(format!(
            "layer {layer} out of range for {} layers",
            model.layers.len()
        ))),
    }
}

/// Record a device-side copy of `layer_idx`'s router top-k ids from `router.indices` into its
/// row of `moe_topk_idx`, ordered after the router dispatch and before the next layer's.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if the row does not fit `moe_topk_idx`, or the
/// mapped compute error if recording the copy fails.
pub(crate) fn record_routed_topk_history_copy(
    model: &flm_model::model::Model,
    cmd: &mut gpu_compute::CommandStream,
    gpu: &GpuDecodeState,
    layer_idx: LayerIdx,
) -> flm_common::Result<()> {
    let row_stride = model.config.num_experts_per_tok;
    if row_stride == 0 {
        return Ok(());
    }
    let top_k = moe_block(model, layer_idx.get())?.top_k;
    let start = history_row(layer_idx.get(), row_stride, top_k, gpu.moe_topk_idx.len())?;
    let to_bytes = |elements: usize| {
        u64::try_from(elements.saturating_mul(EXPERT_ID_BYTES)).map_err(|err| {
            flm_common::Error::InvalidShape(format!("routing history byte offset overflow: {err}"))
        })
    };
    let dst_off = to_bytes(start)?;
    let copy_len = to_bytes(top_k)?;
    let map_err = |err| map_compute_error(model, &err);
    cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
        .map_err(map_err)?;
    cmd.copy_buffer_offsets(&gpu.router.indices, 0, &gpu.moe_topk_idx, dst_off, copy_len)
        .map_err(map_err)?;
    cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
        .map_err(map_err)
}

impl DecodeStateMachine<'_> {
    /// Whether any `MoE` layer's routing still has to be recorded from the device history.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if a layer exceeds [`MAX_ROUTED_LAYERS`].
    pub(crate) fn has_unrecorded_moe_layers(&self) -> flm_common::Result<bool> {
        if self.model.config.num_experts_per_tok == 0 {
            return Ok(false);
        }
        for (layer, plan) in self.model.plans.iter().enumerate() {
            if plan.mlp == MlpKind::Moe && !self.routed_layers.contains(layer)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record every `MoE` layer whose routing was not read back per layer from its own row of
    /// the device routing history.
    ///
    /// `staged` holds the whole `moe_topk_idx` buffer when it was read through a readback
    /// ticket; otherwise each row is read directly from the (already fenced) device buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `top_k` exceeds
    /// [`MAX_STACK_ROUTER_READBACK`], a row is missing from `staged`, or a recorded expert id is
    /// outside the layer's expert range (an unwritten row), or the mapped compute error if the
    /// direct device read fails.
    pub(crate) fn record_device_routed_moe_layers(
        &mut self,
        gpu: &GpuDecodeState,
        staged: Option<&[u8]>,
    ) -> flm_common::Result<()> {
        const STACK_HISTORY_WORDS: usize = 1024;
        let row_stride = self.model.config.num_experts_per_tok;
        if row_stride == 0 || !self.has_unrecorded_moe_layers()? {
            return Ok(());
        }
        let model = self.model;
        let history_len = gpu.moe_topk_idx.len();
        let mut stack_history = [0u32; STACK_HISTORY_WORDS];
        let mut heap_history = Vec::new();
        let bulk_words: Option<&[u32]> = if staged.is_none() && history_len > 0 {
            let dst: &mut [u32] = if let Some(s) = stack_history.get_mut(..history_len) {
                s
            } else {
                heap_history.resize(history_len, 0u32);
                heap_history.as_mut_slice()
            };
            gpu.moe_topk_idx
                .read_into(dst)
                .map_err(|err| map_compute_error(model, &err))?;
            Some(dst)
        } else {
            None
        };
        let mut row_words = [0u32; MAX_STACK_ROUTER_READBACK];
        for (layer, plan) in model.plans.iter().enumerate() {
            if plan.mlp != MlpKind::Moe || self.routed_layers.contains(layer)? {
                continue;
            }
            let moe = moe_block(model, layer)?;
            let row = row_words.get_mut(..moe.top_k).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "layer {layer} top_k {} exceeds routing readback capacity {MAX_STACK_ROUTER_READBACK}",
                    moe.top_k
                ))
            })?;
            let start = history_row(layer, row_stride, moe.top_k, history_len)?;
            if let Some(bytes) = staged {
                decode_history_row(bytes, start, row, layer)?;
            } else if let Some(words) = bulk_words
                && let Some(src) = words.get(start..start.saturating_add(moe.top_k))
            {
                row.copy_from_slice(src);
            } else {
                gpu.moe_topk_idx
                    .read_into_at(start, row)
                    .map_err(|err| map_compute_error(model, &err))?;
            }
            let num_experts = u32::try_from(moe.num_experts).map_err(|err| {
                flm_common::Error::InvalidShape(format!(
                    "layer {layer} expert count overflow: {err}"
                ))
            })?;
            if let Some(&bad) = row.iter().find(|&&id| id >= num_experts) {
                return Err(flm_common::Error::InvalidShape(format!(
                    "device routing history of layer {layer} holds expert id {bad} >= num_experts {}",
                    moe.num_experts
                )));
            }
            self.state.model_state.record_layer_topk(layer, row);
            self.routed_layers.insert(layer)?;
        }
        Ok(())
    }
}

/// Decode `dst.len()` little-endian expert ids of `layer` starting at element `start` of a staged
/// `moe_topk_idx` readback.
fn decode_history_row(
    bytes: &[u8],
    start: usize,
    dst: &mut [u32],
    layer: usize,
) -> flm_common::Result<()> {
    let byte_start = start.saturating_mul(EXPERT_ID_BYTES);
    let byte_end = byte_start.saturating_add(dst.len().saturating_mul(EXPERT_ID_BYTES));
    let src = bytes.get(byte_start..byte_end).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "staged routing history of {} bytes misses layer {layer} row bytes {byte_start}..{byte_end}",
            bytes.len()
        ))
    })?;
    let (chunks, _) = src.as_chunks::<EXPERT_ID_BYTES>();
    for (word, chunk) in dst.iter_mut().zip(chunks) {
        *word = u32::from_le_bytes(*chunk);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MAX_ROUTED_LAYERS, RoutedLayerSet, decode_history_row, history_row};

    const ALIASING_STRIDE: usize = 64;
    const LOW_LAYER: usize = 3;
    const TOP_K: usize = 4;
    const NARROW_TOP_K: usize = 2;
    const LAYER: usize = 2;

    #[test]
    fn routed_layer_set_does_not_alias_layers_sixty_four_apart() {
        let mut set = RoutedLayerSet::default();
        set.insert(LOW_LAYER).expect("insert low layer");
        assert!(set.contains(LOW_LAYER).expect("contains low layer"));
        assert!(
            !set.contains(LOW_LAYER + ALIASING_STRIDE)
                .expect("contains aliased layer"),
            "layer {LOW_LAYER} must not mark layer {}",
            LOW_LAYER + ALIASING_STRIDE
        );
    }

    #[test]
    fn routed_layer_set_rejects_layers_beyond_capacity() {
        let mut set = RoutedLayerSet::default();
        assert!(set.insert(MAX_ROUTED_LAYERS).is_err());
        assert!(RoutedLayerSet::ensure_capacity(MAX_ROUTED_LAYERS + 1).is_err());
        RoutedLayerSet::ensure_capacity(MAX_ROUTED_LAYERS).expect("capacity fits");
    }

    #[test]
    fn history_row_rejects_rows_past_buffer_end() {
        assert_eq!(
            history_row(LAYER, TOP_K, TOP_K, (LAYER + 1) * TOP_K).expect("row fits"),
            LAYER * TOP_K
        );
        assert!(history_row(LAYER, TOP_K, TOP_K, (LAYER + 1) * TOP_K - 1).is_err());
        assert_eq!(
            history_row(LAYER, TOP_K, NARROW_TOP_K, LAYER * TOP_K + NARROW_TOP_K)
                .expect("narrower layer row fits"),
            LAYER * TOP_K
        );
        assert!(history_row(LAYER, NARROW_TOP_K, TOP_K, usize::MAX).is_err());
    }

    #[test]
    fn decode_history_row_reads_the_requested_layer_row() {
        let words: Vec<u32> = (0..u32::try_from((LAYER + 1) * TOP_K).expect("fits u32"))
            .map(|w| w.wrapping_mul(7).wrapping_add(3))
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut row = [0u32; TOP_K];
        decode_history_row(&bytes, LAYER * TOP_K, &mut row, LAYER).expect("decode row");
        assert_eq!(row.as_slice(), &words[LAYER * TOP_K..(LAYER + 1) * TOP_K]);
        let truncated = &bytes[..bytes.len() - 1];
        assert!(decode_history_row(truncated, LAYER * TOP_K, &mut row, LAYER).is_err());
    }
}
