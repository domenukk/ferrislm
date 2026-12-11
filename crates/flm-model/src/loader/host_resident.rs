//! Host-resident pinning of a CPU-streamed trunk (`L170.B.2`).
//!
//! When [`super::should_stream_trunk_on_cpu`] keeps the non-expert trunk on storage (iOS without
//! the `extended-virtual-addressing` entitlement), every decode step re-reads every projection
//! through `pread`. On-device telemetry showed the clean page cache retains none of those bytes
//! across tokens (page-cached and `F_NOCACHE` reads run at the same storage-bound throughput), so
//! decode cost is the full trunk size in storage reads per token.
//!
//! Instead, the loader makes projections resident in anonymous memory, in load order (`lm_head`
//! first, then layers `0..N`), while both a budget derived from live available memory at load
//! start and the live available memory itself (re-probed per projection, so allocations made
//! between pins are honoured) keep [`pinning_floor_bytes`] free for the mount fit plan. Resident
//! projections are repacked straight from storage into the CPU tile layout
//! ([`flm_quant::repack_q4_tile_4x8_rows`]) and never re-read; only the remainder keeps
//! streaming. No row-major copy is materialised on the way: Darwin's allocator keeps freed large
//! blocks in the process footprint, so a transient copy would permanently cost its size on iOS.
//! Token-embedding tables are never pinned (one row is read per token). The resident bytes are
//! part of the process footprint before the mount fit plan probes memory, so context and
//! expert-cache planning see them.

use std::{cell::Cell, sync::Arc};

use flm_common::{
    AttentionSpec, ModelSpec, Result,
    memory_budget::{HOST_STREAMED_TRUNK_WORKING_SET_BYTES, LIVE_UMA_HEADROOM_BYTES},
};
use flm_safetensors::SafeTensors;

use crate::{
    loader::layer_mask::ActiveLayerMask,
    modules::linear::{QuantBuffer, QuantLinear, RepackedTiles},
};

/// Context length whose KV / recurrent state stays reserved out of the pinning budget.
const RESERVED_CONTEXT_TOKENS: usize = 4096;
/// Slack above the fit plan's needs for the UI process, the tokenizer, adapters attached after
/// the trunk (e.g. a `LoRA` sidecar), prefill staging, and Jetsam safety.
const PINNING_SLACK_BYTES: u64 = 384 * 1024 * 1024;

/// Pinning progress of the load running on one thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PinState {
    /// Bytes still allowed by the load-start budget.
    remaining_bytes: u64,
    /// Live available memory that must remain after each pin (`0` disables the live check).
    floor_bytes: u64,
    /// Materialised projections still to be loaded, kept free on top of `floor_bytes`.
    pending_materialized_bytes: u64,
    /// Bytes made resident so far.
    pinned_bytes: u64,
    /// Projections made resident so far.
    pinned_projections: u64,
}

impl PinState {
    const IDLE: Self = Self {
        remaining_bytes: 0,
        floor_bytes: 0,
        pending_materialized_bytes: 0,
        pinned_bytes: 0,
        pinned_projections: 0,
    };
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static PIN_STATE: Cell<PinState> = const { Cell::new(PinState::IDLE) };
}

/// Live memory that must stay available after pinning: the mount fit plan's live headroom
/// ([`LIVE_UMA_HEADROOM_BYTES`]), the streamed-trunk working set
/// ([`HOST_STREAMED_TRUNK_WORKING_SET_BYTES`]), the session state of
/// [`RESERVED_CONTEXT_TOKENS`], the minimum `MoE` expert working set, and [`PINNING_SLACK_BYTES`].
#[must_use]
pub(crate) fn pinning_floor_bytes(spec: &ModelSpec) -> u64 {
    let state_bytes = (spec.session_state_bytes(RESERVED_CONTEXT_TOKENS) as u64)
        .saturating_add(spec.recurrent_state_bytes() as u64);
    let expert_floor_bytes =
        (spec.active_experts_per_token() as u64).saturating_mul(spec.expert_bundle_bytes() as u64);
    state_bytes
        .saturating_add(expert_floor_bytes)
        .saturating_add(LIVE_UMA_HEADROOM_BYTES)
        .saturating_add(HOST_STREAMED_TRUNK_WORKING_SET_BYTES)
        .saturating_add(PINNING_SLACK_BYTES)
}

/// Bytes of one row of a 4-bit affine projection: packed words plus `bf16` scales and biases.
fn quant_row_bytes(in_features: usize, group_size: usize) -> u64 {
    let words = in_features.div_ceil(8).saturating_mul(size_of::<u32>());
    let params = in_features
        .div_ceil(group_size.max(1))
        .saturating_mul(2 * size_of::<half::bf16>());
    words.saturating_add(params) as u64
}

/// Resident bytes of the projections the loader must materialise for the active layers of
/// `spec`, because their head-replicated or de-interleaved layout cannot stream from storage:
/// the `q` / `k` / `v` / forget-gate projections of Qwen linear attention and gated
/// full-attention queries. They land during the layer loop, after the first pins.
#[must_use]
pub(crate) fn materialized_projection_bytes(
    spec: &ModelSpec,
    safetensors: &SafeTensors,
    group_size: usize,
    mask: ActiveLayerMask,
) -> u64 {
    let row_bytes = quant_row_bytes(spec.dims.hidden_size, group_size);
    spec.layers
        .iter()
        .filter(|plan| mask.is_layer_active(plan.layer_idx.get()))
        .map(|plan| {
            let layer = plan.layer_idx.get();
            let rows = match spec.attn_cfgs.get(plan.attn_cfg.get()) {
                Some(AttentionSpec::Gqa(gqa)) if gqa.attn_output_gate => gqa
                    .q_heads
                    .get()
                    .saturating_mul(gqa.head_dim)
                    .saturating_mul(2),
                Some(AttentionSpec::Kda(_))
                    if super::layers::is_qwen_linear_attention(safetensors, layer) =>
                {
                    super::qwen_linear::read_qwen_linear_layout(safetensors, layer)
                        .map_or(0, |layout| layout.expanded_rows().saturating_mul(4))
                }
                Some(
                    AttentionSpec::Gqa(_)
                    | AttentionSpec::Kda(_)
                    | AttentionSpec::Mla(_)
                    | AttentionSpec::Mamba2(_)
                    | AttentionSpec::Rwkv7(_),
                )
                | None => 0,
            };
            (rows as u64).saturating_mul(row_bytes)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Bytes of a streamed trunk that may be pinned given `available_bytes` of live memory:
/// everything above [`pinning_floor_bytes`] and the `materialized_bytes` still to be loaded.
#[must_use]
pub(crate) fn pinning_budget_bytes(
    spec: &ModelSpec,
    available_bytes: u64,
    materialized_bytes: u64,
) -> u64 {
    available_bytes
        .saturating_sub(pinning_floor_bytes(spec))
        .saturating_sub(materialized_bytes)
}

/// Pinning budget for the load running on this thread; ends (and reports) when dropped.
#[must_use = "pinning stops as soon as the scope is dropped"]
pub(crate) struct HostPinScope {
    budget_bytes: u64,
    materialized_bytes: u64,
}

impl HostPinScope {
    /// Start pinning up to `budget_bytes` of streamed projections on this thread while live
    /// available memory stays at or above `floor_bytes` plus the not yet loaded share of
    /// `materialized_bytes` (a zero floor skips the live check).
    pub(crate) fn enter(budget_bytes: u64, floor_bytes: u64, materialized_bytes: u64) -> Self {
        PIN_STATE.with(|cell| {
            cell.set(PinState {
                remaining_bytes: budget_bytes,
                floor_bytes,
                pending_materialized_bytes: materialized_bytes,
                ..PinState::IDLE
            });
        });
        Self {
            budget_bytes,
            materialized_bytes,
        }
    }

    /// Start pinning the streamed trunk of `spec` with [`pinning_budget_bytes`] of the live
    /// available memory, keeping the [`pinning_floor_bytes`] live floor and room for the
    /// [`materialized_projection_bytes`] the loader must make resident for the layers in `mask`.
    /// A failed probe keeps the whole trunk streamed.
    pub(crate) fn for_streamed_trunk(
        spec: &ModelSpec,
        safetensors: &SafeTensors,
        group_size: usize,
        mask: ActiveLayerMask,
    ) -> Self {
        let materialized_bytes = materialized_projection_bytes(spec, safetensors, group_size, mask);
        let available = flm_stream::read_mem_available_bytes().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Live memory probe failed; streamed trunk stays unpinned");
            0
        });
        Self::enter(
            pinning_budget_bytes(spec, available, materialized_bytes),
            pinning_floor_bytes(spec),
            materialized_bytes,
        )
    }
}

impl Drop for HostPinScope {
    fn drop(&mut self) {
        let state = PIN_STATE.with(|cell| cell.replace(PinState::IDLE));
        tracing::info!(
            budget_mib = self.budget_bytes >> 20,
            pinned_mib = state.pinned_bytes >> 20,
            unused_mib = state.remaining_bytes >> 20,
            floor_mib = state.floor_bytes >> 20,
            materialized_mib = self.materialized_bytes >> 20,
            pinned_projections = state.pinned_projections,
            "Pinned CPU-streamed trunk projections in RAM"
        );
    }
}

/// Record `bytes` of a materialised projection as loaded, releasing its share of the live floor.
pub(crate) fn note_materialized(bytes: u64) {
    PIN_STATE.with(|cell| {
        let state = cell.get();
        cell.set(PinState {
            pending_materialized_bytes: state.pending_materialized_bytes.saturating_sub(bytes),
            ..state
        });
    });
}

/// Whether live available memory still covers `bytes` on top of the floor of `state`.
fn live_memory_allows(bytes: u64, state: PinState) -> bool {
    if state.floor_bytes == 0 {
        return true;
    }
    let required = bytes
        .saturating_add(state.floor_bytes)
        .saturating_add(state.pending_materialized_bytes);
    match flm_stream::read_mem_available_bytes() {
        Ok(available) => available >= required,
        Err(err) => {
            tracing::debug!(error = %err, "Live memory probe failed; projection stays streamed");
            false
        }
    }
}

/// Copy `buf` into a freshly allocated shared buffer, reading it from storage exactly once.
fn copy_to_owned<T: bytemuck::Pod>(buf: &QuantBuffer<T>) -> Result<QuantBuffer<T>> {
    let mut owned: Arc<[T]> = std::iter::repeat_n(T::zeroed(), buf.len()).collect();
    let dst = Arc::get_mut(&mut owned).ok_or_else(|| {
        flm_common::Error::Tensor("freshly allocated pin buffer is shared".to_owned())
    })?;
    buf.copy_elem_range(0..buf.len(), dst)?;
    Ok(QuantBuffer::Owned(owned))
}

/// Whether `linear` has the shape the CPU 4-row tile layout supports.
fn is_tile_repackable(linear: &QuantLinear) -> bool {
    !linear.w_q.is_empty()
        && linear.out_features > 0
        && linear.in_features.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
        && linear.in_features > 0
        && linear.group_size > 0
        && linear.group_size.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
}

/// Repack a streamed projection straight from storage into a resident CPU tile projection.
fn repack_from_storage(linear: &QuantLinear) -> Result<QuantLinear> {
    let shape =
        flm_quant::QuantizedShape::new(linear.out_features, linear.in_features, linear.group_size);
    let (words_per_row, groups_per_row) = (shape.words_per_row(), shape.groups_per_row());
    let tile = flm_quant::repack_q4_tile_4x8_rows(shape, |rows, w_q, scales, biases| {
        let words =
            rows.start.saturating_mul(words_per_row)..rows.end.saturating_mul(words_per_row);
        let groups =
            rows.start.saturating_mul(groups_per_row)..rows.end.saturating_mul(groups_per_row);
        linear.w_q.copy_elem_range(words, w_q)?;
        linear.scales.copy_elem_range(groups.clone(), scales)?;
        linear.biases.copy_elem_range(groups, biases)
    })?;
    flm_quant::increment_repacked_layout_count();
    linear.w_q.advise_range_dontneed();
    linear.scales.advise_range_dontneed();
    linear.biases.advise_range_dontneed();
    Ok(QuantLinear::from_repacked_tiles(
        RepackedTiles::Affine4Bf16(tile),
    ))
}

/// Read a streamed projection into resident memory: repacked into the CPU tile layout when
/// `repack`, otherwise as row-major owned buffers.
fn make_resident(linear: QuantLinear, repack: bool) -> Result<QuantLinear> {
    if repack {
        return repack_from_storage(&linear);
    }
    let mut pinned = linear;
    pinned.w_q = copy_to_owned(&pinned.w_q)?;
    pinned.scales = copy_to_owned(&pinned.scales)?;
    pinned.biases = copy_to_owned(&pinned.biases)?;
    Ok(pinned)
}

/// Make an unmapped (positional-read) projection resident when the active [`HostPinScope`]
/// budget and live floor still cover it, repacked into the CPU tile layout when supported;
/// otherwise return it unchanged (still streamed).
///
/// # Errors
/// Returns an error if reading the projection from storage fails.
pub(crate) fn pin_if_budget_allows(linear: QuantLinear) -> Result<QuantLinear> {
    if linear.w_q.is_mapped() && linear.scales.is_mapped() && linear.biases.is_mapped() {
        return Ok(linear);
    }
    let bytes =
        (linear.w_q.byte_len() + linear.scales.byte_len() + linear.biases.byte_len()) as u64;
    let state = PIN_STATE.with(Cell::get);
    if bytes == 0 || bytes > state.remaining_bytes || !live_memory_allows(bytes, state) {
        return Ok(linear);
    }
    let repack = flm_quant::cpu_repack_enabled() && is_tile_repackable(&linear);
    let resident = make_resident(linear, repack)?;
    PIN_STATE.with(|cell| {
        cell.set(PinState {
            remaining_bytes: state.remaining_bytes - bytes,
            pinned_bytes: state.pinned_bytes.saturating_add(bytes),
            pinned_projections: state.pinned_projections.saturating_add(1),
            ..state
        });
    });
    Ok(resident)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pin_scope_skips_mapped_and_resets_on_drop() -> Result<()> {
        let scope = HostPinScope::enter(1 << 30, 0, 0);
        let owned = QuantLinear::zeros(64, 8);
        assert!(owned.w_q.is_mapped());
        let same = pin_if_budget_allows(owned)?;
        assert!(same.w_q.is_mapped());
        assert_eq!(
            PIN_STATE.with(Cell::get),
            PinState {
                remaining_bytes: 1 << 30,
                ..PinState::IDLE
            }
        );
        drop(scope);
        assert_eq!(PIN_STATE.with(Cell::get), PinState::IDLE);
        Ok(())
    }

    /// Writes a `rows x in_features` 4-bit affine projection named `proj` with deterministic data.
    fn write_pread_checkpoint(path: &std::path::Path, rows: usize, in_features: usize) {
        use std::io::Write;
        let (words_per_row, groups_per_row) =
            (in_features.div_euclid(8), in_features.div_euclid(64));
        let (words, groups) = (rows * words_per_row, rows * groups_per_row);
        let weights: Vec<u8> = (0..words)
            .flat_map(|i| {
                let word = u32::try_from(i).expect("word index fits in u32");
                word.wrapping_mul(2_654_435_761).to_le_bytes()
            })
            .collect();
        let bf16 = |i: usize| {
            let rem = u8::try_from(i % 17).expect("modulo 17 fits in u8");
            let step = f32::from(rem);
            half::bf16::from_f32(0.001_f32.mul_add(step, 0.01)).to_le_bytes()
        };
        let scales: Vec<u8> = (0..groups).flat_map(bf16).collect();
        let biases: Vec<u8> = (0..groups).flat_map(|i| bf16(i + 5)).collect();
        let (w_end, s_end) = (weights.len(), weights.len() + scales.len());
        let b_end = s_end + biases.len();
        let mut header = format!(
            "{{\"proj.weight\":{{\"dtype\":\"U32\",\"shape\":[{rows},{words_per_row}],\"data_offsets\":[0,{w_end}]}},\
             \"proj.scales\":{{\"dtype\":\"BF16\",\"shape\":[{rows},{groups_per_row}],\"data_offsets\":[{w_end},{s_end}]}},\
             \"proj.biases\":{{\"dtype\":\"BF16\",\"shape\":[{rows},{groups_per_row}],\"data_offsets\":[{s_end},{b_end}]}}}}"
        )
        .into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = std::fs::File::create(path).expect("create checkpoint");
        file.write_all(&(header.len() as u64).to_le_bytes())
            .expect("write len");
        file.write_all(&header).expect("write header");
        for part in [&weights, &scales, &biases] {
            file.write_all(part).expect("write payload");
        }
    }

    /// Opens the deterministic `ROWS x IN` positional-read fixture written by [`write_pread_checkpoint`].
    fn open_pread_fixture(
        dir: &tempfile::TempDir,
        rows: usize,
        in_features: usize,
    ) -> Result<Arc<SafeTensors>> {
        let path = dir.path().join("pin.safetensors");
        write_pread_checkpoint(&path, rows, in_features);
        let source = flm_safetensors::FilePreadSource::open(&path)?;
        Ok(Arc::new(SafeTensors::from_source(Box::new(source))?))
    }

    /// Asserts `got` reproduces the streamed projection's output on a deterministic input.
    fn assert_matches_streamed(streamed: &QuantLinear, got: &QuantLinear, rows: usize, inp: usize) {
        let x: Vec<f32> = (0..inp)
            .map(|i| (f32::from(u8::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.05)
            .collect();
        let (mut want, mut out) = (vec![0.0_f32; rows], vec![0.0_f32; rows]);
        streamed.forward(&x, &mut want);
        got.forward(&x, &mut out);
        for (w, g) in want.iter().zip(&out) {
            assert!(
                (w - g).abs() <= 1e-4 * w.abs().max(1.0),
                "resident {g} vs streamed {w}"
            );
        }
    }

    #[test]
    fn test_pin_repacks_streamed_projection_within_budget_only() -> Result<()> {
        const ROWS: usize = 70;
        const IN: usize = 256;
        let dir = tempfile::tempdir().expect("temp dir");
        let st = open_pread_fixture(&dir, ROWS, IN)?;
        let load = || crate::loader::load_quant_linear(&st, "proj", IN, ROWS, 64);
        let streamed = load()?;
        assert!(
            !streamed.w_q.is_mapped(),
            "fixture must exercise the pread path"
        );
        let bytes = (streamed.w_q.byte_len()
            + streamed.scales.byte_len()
            + streamed.biases.byte_len()) as u64;

        let tight = HostPinScope::enter(bytes - 1, 0, 0);
        let still_streamed = pin_if_budget_allows(load()?)?;
        assert!(!still_streamed.w_q.is_mapped());
        drop(tight);

        let scope = HostPinScope::enter(bytes, 0, 0);
        let pinned = pin_if_budget_allows(load()?)?;
        assert!(
            pinned.repacked_tile_4x8().is_some(),
            "resident projection is repacked straight from storage"
        );
        assert_eq!(
            PIN_STATE.with(Cell::get),
            PinState {
                pinned_bytes: bytes,
                pinned_projections: 1,
                ..PinState::IDLE
            }
        );
        drop(scope);
        assert_matches_streamed(&streamed, &pinned, ROWS, IN);
        Ok(())
    }

    #[test]
    fn test_make_resident_copies_row_major_without_repack() -> Result<()> {
        const ROWS: usize = 64;
        const IN: usize = 256;
        let dir = tempfile::tempdir().expect("temp dir");
        let st = open_pread_fixture(&dir, ROWS, IN)?;
        let load = || crate::loader::load_quant_linear(&st, "proj", IN, ROWS, 64);
        let streamed = load()?;
        let pinned = make_resident(load()?, false)?;
        assert!(pinned.repacked_tile_4x8().is_none());
        assert!(pinned.w_q.is_mapped() && pinned.scales.is_mapped() && pinned.biases.is_mapped());
        assert_matches_streamed(&streamed, &pinned, ROWS, IN);
        Ok(())
    }

    #[test]
    fn test_materialized_reservation_and_row_bytes() {
        // 4096 columns: 512 packed words plus 64 bf16 scales and 64 bf16 biases per row.
        assert_eq!(quant_row_bytes(4096, 64), 2048 + 256);
        let scope = HostPinScope::enter(1 << 30, 1, 5 << 20);
        note_materialized(2 << 20);
        assert_eq!(
            PIN_STATE.with(Cell::get).pending_materialized_bytes,
            3 << 20
        );
        note_materialized(8 << 20);
        assert_eq!(PIN_STATE.with(Cell::get).pending_materialized_bytes, 0);
        drop(scope);
        note_materialized(1);
        assert_eq!(PIN_STATE.with(Cell::get), PinState::IDLE);
    }

    #[test]
    fn test_pin_respects_live_memory_floor() -> Result<()> {
        const ROWS: usize = 64;
        const IN: usize = 256;
        let dir = tempfile::tempdir().expect("temp dir");
        let st = open_pread_fixture(&dir, ROWS, IN)?;
        let load = || crate::loader::load_quant_linear(&st, "proj", IN, ROWS, 64);
        let scope = HostPinScope::enter(1 << 30, u64::MAX >> 1, 0);
        let streamed = pin_if_budget_allows(load()?)?;
        drop(scope);
        assert!(
            !streamed.w_q.is_mapped(),
            "an unreachable live floor keeps the projection streamed"
        );
        Ok(())
    }
}
