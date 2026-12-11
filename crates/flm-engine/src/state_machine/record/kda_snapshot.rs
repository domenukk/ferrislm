//! Pooled GPU recurrent-state snapshot and rollback for hybrid `Kda` layers inside speculative
//! multi-layer `StreamMode::Verify` windows (`L188.C`).
//!
//! `Gqa` and `Mla` attention overwrite a single KV slot at `state.step` and are inherently
//! replay-idempotent. Hybrid `Kda` layers update short convolution rings (`conv_q`, `conv_k`,
//! `conv_v`) and the `[H, D, D]` delta-rule recurrent matrix (`ssm`) in place.
//!
//! [`KdaWindowSnapshotPool`] lives on [`crate::gpu_decode_state::GpuDecodeState`] for the
//! lifetime of the session and reuses at most one window's worth of preallocated GPU snapshot
//! buffers across windows and tokens, eliminating per-token `vkAllocateMemory`/`vkFreeMemory`
//! churn that would otherwise race with concurrent `IoPool` transfer uploads on discrete GPUs.
#![forbid(unsafe_code)]

use core::mem::size_of;
use std::sync::Arc;

use flm_common::AttentionKind;
use flm_model::model::{LayerState, Model, ModelState};
use gpu_compute::{CommandStream, ComputeDevice, Stage, TypedBuffer};

use crate::decode::helpers::map_compute_error;

const FLOAT_BYTES: usize = size_of::<f32>();
const ZERO_BYTE_OFFSET: u64 = 0;

/// One reusable slot of device-side `Kda` recurrent state snapshot buffers (`L188.C`).
#[derive(Debug, Default)]
pub(crate) struct KdaLayerSnapshot {
    active_layer_idx: Option<usize>,
    conv_q: Option<TypedBuffer<f32>>,
    conv_k: Option<TypedBuffer<f32>>,
    conv_v: Option<TypedBuffer<f32>>,
    ssm: Option<TypedBuffer<f32>>,
}

/// Session-lifetime reusable pool of GPU `Kda` window snapshot buffers owned by
/// [`crate::gpu_decode_state::GpuDecodeState`].
#[derive(Debug, Default)]
pub(crate) struct KdaWindowSnapshotPool {
    slots: Vec<KdaLayerSnapshot>,
}

impl KdaWindowSnapshotPool {
    /// Creates an empty pool (slots allocate lazily on the first KDA verify window and are reused
    /// across all subsequent windows and tokens without freeing).
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Marks all pooled slots inactive while retaining their allocated GPU buffers for reuse.
    pub(crate) fn disarm(&mut self) {
        for slot in &mut self.slots {
            slot.active_layer_idx = None;
        }
    }

    /// Capture GPU device-to-device snapshots of all `LayerState::Kda` recurrent buffers within
    /// `start_layer..=end_layer` into reusable pooled slots (`0` allocs after warmup).
    pub(crate) fn record_snapshot(
        &mut self,
        model: &Model,
        model_state: &ModelState,
        cmd: &mut CommandStream,
        start_layer: usize,
        end_layer: usize,
    ) -> flm_common::Result<()> {
        self.disarm();
        let has_kda = (start_layer..=end_layer).any(|l| {
            matches!(
                model_state.layers.get(l),
                Some(LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                }) if conv_q.device_buffer.is_some()
                    || conv_k.device_buffer.is_some()
                    || conv_v.device_buffer.is_some()
                    || ssm.device_state.is_some()
            )
        });
        if !has_kda {
            return Ok(());
        }

        let alloc = model.context.as_ref();
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|err| map_compute_error(model, &err))?;
        let mut slot_cursor = 0usize;
        for layer_idx in start_layer..=end_layer {
            let Some(LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            }) = model_state.layers.get(layer_idx)
            else {
                continue;
            };
            if slot_cursor == self.slots.len() {
                self.slots.push(KdaLayerSnapshot::default());
            }
            let Some(slot) = self.slots.get_mut(slot_cursor) else {
                return Err(flm_common::Error::Compute(
                    "KdaWindowSnapshotPool slot index out of bounds".to_owned(),
                ));
            };
            slot.active_layer_idx = Some(layer_idx);
            ensure_matching_buf(
                alloc,
                model,
                conv_q.device_buffer.as_ref(),
                &mut slot.conv_q,
            )?;
            ensure_matching_buf(
                alloc,
                model,
                conv_k.device_buffer.as_ref(),
                &mut slot.conv_k,
            )?;
            ensure_matching_buf(
                alloc,
                model,
                conv_v.device_buffer.as_ref(),
                &mut slot.conv_v,
            )?;
            ensure_matching_buf(alloc, model, ssm.device_state.as_ref(), &mut slot.ssm)?;
            copy_opt_pair(
                model,
                cmd,
                conv_q.device_buffer.as_deref(),
                slot.conv_q.as_ref(),
            )?;
            copy_opt_pair(
                model,
                cmd,
                conv_k.device_buffer.as_deref(),
                slot.conv_k.as_ref(),
            )?;
            copy_opt_pair(
                model,
                cmd,
                conv_v.device_buffer.as_deref(),
                slot.conv_v.as_ref(),
            )?;
            copy_opt_pair(model, cmd, ssm.device_state.as_deref(), slot.ssm.as_ref())?;
            slot_cursor = slot_cursor.saturating_add(1);
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|err| map_compute_error(model, &err))
    }

    /// Restore GPU `LayerState::Kda` recurrent buffers for all active snapped layers
    /// `>= restore_from_layer` prior to speculative window replay (`L188.C`).
    pub(crate) fn record_rollback(
        &self,
        model: &Model,
        model_state: &ModelState,
        cmd: &mut CommandStream,
        restore_from_layer: usize,
    ) -> flm_common::Result<()> {
        let any_to_restore = self
            .slots
            .iter()
            .any(|s| s.active_layer_idx.is_some_and(|l| l >= restore_from_layer));
        if !any_to_restore {
            return Ok(());
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|err| map_compute_error(model, &err))?;
        for snap in &self.slots {
            let Some(layer_idx) = snap.active_layer_idx else {
                continue;
            };
            if layer_idx < restore_from_layer {
                continue;
            }
            let Some(LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            }) = model_state.layers.get(layer_idx)
            else {
                continue;
            };
            copy_opt_pair(
                model,
                cmd,
                snap.conv_q.as_ref(),
                conv_q.device_buffer.as_deref(),
            )?;
            copy_opt_pair(
                model,
                cmd,
                snap.conv_k.as_ref(),
                conv_k.device_buffer.as_deref(),
            )?;
            copy_opt_pair(
                model,
                cmd,
                snap.conv_v.as_ref(),
                conv_v.device_buffer.as_deref(),
            )?;
            copy_opt_pair(model, cmd, snap.ssm.as_ref(), ssm.device_state.as_deref())?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|err| map_compute_error(model, &err))
    }
}

/// Returns `true` when `kind` is supported inside speculative multi-layer `Verify` windows (`L188.C`).
#[must_use]
pub(crate) const fn is_verify_window_supported_attention(kind: AttentionKind) -> bool {
    matches!(
        kind,
        AttentionKind::Gqa | AttentionKind::Mla | AttentionKind::Kda
    )
}

fn ensure_matching_buf(
    device: &dyn ComputeDevice,
    model: &Model,
    src: Option<&Arc<TypedBuffer<f32>>>,
    dst: &mut Option<TypedBuffer<f32>>,
) -> flm_common::Result<()> {
    let Some(buf) = src else {
        return Ok(());
    };
    if buf.is_empty() {
        return Ok(());
    }
    if dst
        .as_ref()
        .is_some_and(|existing| existing.len() == buf.len())
    {
        return Ok(());
    }
    *dst = Some(
        TypedBuffer::storage(device, buf.len()).map_err(|err| map_compute_error(model, &err))?,
    );
    Ok(())
}

fn copy_opt_pair(
    model: &Model,
    cmd: &mut CommandStream,
    src: Option<&TypedBuffer<f32>>,
    dst: Option<&TypedBuffer<f32>>,
) -> flm_common::Result<()> {
    let (Some(s), Some(d)) = (src, dst) else {
        return Ok(());
    };
    let len = s.len().min(d.len());
    if len == 0 {
        return Ok(());
    }
    let bytes = u64::try_from(len.saturating_mul(FLOAT_BYTES)).map_err(|e| {
        flm_common::Error::InvalidShape(format!("KDA snapshot bytes overflow: {e}"))
    })?;
    cmd.copy_buffer_offsets(s, ZERO_BYTE_OFFSET, d, ZERO_BYTE_OFFSET, bytes)
        .map_err(|err| map_compute_error(model, &err))
}
