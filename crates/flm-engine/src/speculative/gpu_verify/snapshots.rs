//! Device-resident per-step KDA recurrent snapshots and `SessionState::truncate_to` rollback (`L172.C.2`, `L180.E`).

use std::{cell::RefCell, sync::Arc};

use flm_common::Result;
use flm_model::model::{LayerState, Model};
use gpu_compute::{CommandStream, Stage, TypedBuffer};

use crate::{
    decode::helpers::{map_compute_error, map_compute_error_device},
    gpu_decode_state::GpuDecodeState,
    state::SessionState,
};

pub(super) const BYTES_PER_F32: u64 = 4;

const ERR_TRUNCATE_FUTURE: &str =
    "SessionState::truncate_to target position exceeds current session step";
const ERR_MISSING_KDA_SNAPSHOT: &str = "SessionState::truncate_to cannot roll back KDA recurrent layer without an active step snapshot";
const ERR_KDA_DEVICE_BUF_MISSING: &str =
    "KDA recurrent layer is missing its device buffer during GPU speculative verification";

#[derive(Debug)]
pub(crate) struct KdaLayerDeviceSnapshot {
    pub(super) layer_idx: usize,
    pub(super) conv_q: TypedBuffer<f32>,
    pub(super) conv_k: TypedBuffer<f32>,
    pub(super) conv_v: TypedBuffer<f32>,
    pub(super) ssm: TypedBuffer<f32>,
    pub(super) conv_bytes: u64,
    pub(super) ssm_bytes: u64,
}

/// Device-resident per-step KDA recurrent and hidden-state snapshots captured inside the single
/// speculative verification command stream (`L172.C.2`, `L180.E`).
#[derive(Debug)]
pub struct GpuSpeculativeRoundSnapshots {
    pub(super) model_ctx: Arc<dyn gpu_compute::ComputeDevice>,
    pub(super) gpu: Arc<GpuDecodeState>,
    pub(super) base_pos: usize,
    pub(super) hidden_dim: usize,
    pub(super) base_h: Option<Arc<TypedBuffer<f32>>>,
    pub(super) step_h: Vec<Arc<TypedBuffer<f32>>>,
    pub(super) base_last_hidden: Vec<f32>,
    pub(super) step_last_hidden: Vec<Vec<f32>>,
    pub(super) base_kda: Arc<[KdaLayerDeviceSnapshot]>,
    pub(super) step_kda: Vec<Arc<[KdaLayerDeviceSnapshot]>>,
    pub(super) base_prev_topk: Vec<Option<Vec<usize>>>,
    pub(super) base_prev_prev_topk: Vec<Option<Vec<usize>>>,
    pub(super) step_routed_topk: Vec<Vec<Option<Vec<usize>>>>,
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_GPU_SPEC_SNAPSHOTS: RefCell<Option<GpuSpeculativeRoundSnapshots>> =
        const { RefCell::new(None) };
}

/// RAII guard installing [`GpuSpeculativeRoundSnapshots`] for [`SessionState::truncate_to`].
#[derive(Debug)]
pub struct ActiveGpuSpecSnapshotGuard;

impl ActiveGpuSpecSnapshotGuard {
    pub(super) fn install(snapshots: GpuSpeculativeRoundSnapshots) -> Self {
        ACTIVE_GPU_SPEC_SNAPSHOTS.with(|cell| {
            *cell.borrow_mut() = Some(snapshots);
        });
        Self
    }

    /// Explicitly clear the active round snapshots once verification and optional rollback complete.
    pub fn finish(self) {}
}

impl Drop for ActiveGpuSpecSnapshotGuard {
    fn drop(&mut self) {
        ACTIVE_GPU_SPEC_SNAPSHOTS.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

impl SessionState {
    /// Roll back session `step`, `token_history`, host+device `MLA`/`GQA` KV cache cursors, and
    /// device `KDA` recurrent states to `accepted_len` (`L172.C.2`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `accepted_len > self.step` or if KDA device rollback fails.
    pub fn truncate_to(&mut self, accepted_len: usize) -> Result<()> {
        if accepted_len > self.step {
            return Err(flm_common::Error::InvalidArgument(format!(
                "{ERR_TRUNCATE_FUTURE}: target={accepted_len}, current={}",
                self.step
            )));
        }
        if accepted_len == self.step {
            return Ok(());
        }

        for layer in &mut self.model_state.layers {
            match layer {
                LayerState::Gqa(cache) => {
                    if cache.len() > accepted_len {
                        cache.truncate_to(accepted_len)?;
                    }
                }
                LayerState::Mla(cache) => {
                    if cache.len() > accepted_len {
                        cache.truncate_to(accepted_len)?;
                    }
                }
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {
                    if accepted_len == 0 {
                        layer.reset();
                    }
                }
            }
        }

        let has_kda = self
            .model_state
            .layers
            .iter()
            .any(|l| matches!(l, LayerState::Kda { .. }));

        let restored_from_active = ACTIVE_GPU_SPEC_SNAPSHOTS.with(|cell| -> Result<bool> {
            let borrow = cell.borrow();
            let Some(ref snapshots) = *borrow else {
                return Ok(false);
            };
            restore_from_round_snapshots(self, snapshots, accepted_len, has_kda)?;
            Ok(true)
        })?;

        if has_kda && accepted_len > 0 && !restored_from_active {
            restore_kda_from_anchor_ring(self, accepted_len)?;
        }

        self.step = accepted_len;
        if self.token_history.len() > accepted_len {
            self.token_history.truncate(accepted_len);
        }
        self.bump_history_epoch();
        self.prerouter_staged_step = crate::prerouter_device::PrerouterStagedStep::Unstaged;
        self.prerecorded_decode_step = None;
        self.last_sampled_token = None;
        self.clear_fast_logits_cache();
        self.sampling_workspace_owned.reset_history();
        if let Some(ref gpu) = self.gpu_state {
            gpu.sampling_workspace
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .reset_history();
        }
        Ok(())
    }
}

fn restore_kda_from_anchor_ring(state: &mut SessionState, accepted_len: usize) -> Result<()> {
    let Some(gpu) = state.gpu_state.as_ref().map(Arc::clone) else {
        return Err(flm_common::Error::InvalidArgument(format!(
            "{ERR_MISSING_KDA_SNAPSHOT} at step {accepted_len}"
        )));
    };
    let matching_slot = {
        let ring = gpu.anchor_ring()?;
        (0..ring.capacity()).find(|&idx| {
            ring.slot(idx)
                .is_some_and(|s| s.is_valid && s.step == accepted_len)
        })
    };
    let Some(slot_idx) = matching_slot else {
        return Err(flm_common::Error::InvalidArgument(format!(
            "{ERR_MISSING_KDA_SNAPSHOT} at step {accepted_len}"
        )));
    };
    let mut scratch_logits = Vec::new();
    state.restore_device_anchor(slot_idx, &mut scratch_logits)
}

fn restore_from_round_snapshots(
    state: &mut SessionState,
    snapshots: &GpuSpeculativeRoundSnapshots,
    accepted_len: usize,
    has_kda: bool,
) -> Result<()> {
    if accepted_len < snapshots.base_pos {
        return Err(flm_common::Error::InvalidArgument(format!(
            "{ERR_MISSING_KDA_SNAPSHOT}: target={accepted_len} < base_pos={}",
            snapshots.base_pos
        )));
    }
    let offset = accepted_len - snapshots.base_pos;
    if offset == 0 {
        state
            .model_state
            .prev_topk
            .clone_from(&snapshots.base_prev_topk);
        state
            .model_state
            .prev_prev_topk
            .clone_from(&snapshots.base_prev_prev_topk);
    } else if let Some(routed) = snapshots.step_routed_topk.get(offset - 1) {
        if offset == 1 {
            state
                .model_state
                .prev_prev_topk
                .clone_from(&snapshots.base_prev_topk);
        } else if let Some(prev_routed) = snapshots.step_routed_topk.get(offset - 2) {
            state.model_state.prev_prev_topk.clone_from(prev_routed);
        }
        state.model_state.prev_topk.clone_from(routed);
    }

    let target_h = if offset == 0 {
        snapshots.base_h.as_deref()
    } else {
        snapshots.step_h.get(offset - 1).map(Arc::as_ref)
    };
    let target_kda: &[KdaLayerDeviceSnapshot] = if !has_kda || accepted_len == 0 {
        &[]
    } else if offset == 0 {
        snapshots.base_kda.as_ref()
    } else {
        snapshots
            .step_kda
            .get(offset - 1)
            .ok_or_else(|| {
                flm_common::Error::InvalidArgument(format!(
                    "{ERR_MISSING_KDA_SNAPSHOT}: missing step offset {}",
                    offset - 1
                ))
            })?
            .as_ref()
    };

    let host_h_fallback: Option<&[f32]> = if target_h.is_some() {
        None
    } else if offset == 0 {
        (!snapshots.base_last_hidden.is_empty()).then_some(snapshots.base_last_hidden.as_slice())
    } else {
        snapshots
            .step_last_hidden
            .get(offset - 1)
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    };

    if target_kda.is_empty() && target_h.is_none() {
        if let Some(host_h) = host_h_fallback {
            state.model_state.last_hidden.clear();
            state.model_state.last_hidden.extend_from_slice(host_h);
            if host_h.len() == snapshots.hidden_dim
                && snapshots.hidden_dim > 0
                && let Err(err) = snapshots.gpu.h_buf.write(host_h)
            {
                tracing::debug!(error = %err, "truncate_to host last_hidden h_buf write skipped");
            }
        }
        return Ok(());
    }

    let dev = snapshots.model_ctx.as_ref();
    let hidden_bytes = (snapshots.hidden_dim as u64).saturating_mul(BYTES_PER_F32);
    {
        let mut cmd = snapshots.gpu.cmd_primary.acquire_mut()?;
        cmd.reset().map_err(|e| map_compute_error_device(dev, &e))?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error_device(dev, &e))?;
        if let Some(src_h) = target_h
            && hidden_bytes > 0
        {
            cmd.copy_buffer(src_h, &snapshots.gpu.h_buf, hidden_bytes)
                .map_err(|e| map_compute_error_device(dev, &e))?;
        }
        for snap in target_kda {
            let Some(LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            }) = state.model_state.layers.get(snap.layer_idx)
            else {
                return Err(flm_common::Error::InvalidShape(
                    ERR_KDA_DEVICE_BUF_MISSING.to_owned(),
                ));
            };
            let dst_q = conv_q
                .device_buffer()
                .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
            let dst_k = conv_k
                .device_buffer()
                .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
            let dst_v = conv_v
                .device_buffer()
                .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
            let dst_ssm = ssm
                .device_state()
                .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
            if snap.conv_bytes > 0 {
                for (src, dst) in [
                    (&snap.conv_q, dst_q),
                    (&snap.conv_k, dst_k),
                    (&snap.conv_v, dst_v),
                ] {
                    cmd.copy_buffer(src, dst, snap.conv_bytes)
                        .map_err(|e| map_compute_error_device(dev, &e))?;
                }
            }
            if snap.ssm_bytes > 0 {
                cmd.copy_buffer(&snap.ssm, dst_ssm, snap.ssm_bytes)
                    .map_err(|e| map_compute_error_device(dev, &e))?;
            }
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .and_then(|()| cmd.submit_and_wait())
            .map_err(|e| map_compute_error_device(dev, &e))?;
    }
    if target_h.is_some() && snapshots.hidden_dim > 0 {
        if state.model_state.last_hidden.len() != snapshots.hidden_dim {
            state
                .model_state
                .last_hidden
                .resize(snapshots.hidden_dim, 0.0);
        }
        if let Err(err) = snapshots
            .gpu
            .h_buf
            .read_into(&mut state.model_state.last_hidden)
        {
            tracing::debug!(error = %err, "truncate_to last_hidden readback skipped");
        }
    } else if let Some(host_h) = host_h_fallback {
        state.model_state.last_hidden.clear();
        state.model_state.last_hidden.extend_from_slice(host_h);
        if host_h.len() == snapshots.hidden_dim
            && snapshots.hidden_dim > 0
            && let Err(err) = snapshots.gpu.h_buf.write(host_h)
        {
            tracing::debug!(error = %err, "truncate_to host last_hidden h_buf write skipped");
        }
    }
    state.mark_device_state_dirty();
    Ok(())
}

pub(super) fn allocate_kda_snapshot_set(
    model: &Model,
    state: &SessionState,
) -> Result<Vec<KdaLayerDeviceSnapshot>> {
    let ctx = model.context.as_ref();
    let mut out = Vec::new();
    for (layer_idx, layer_state) in state.model_state.layers.iter().enumerate() {
        if let LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } = layer_state
        {
            let alloc = |n: usize| {
                TypedBuffer::<f32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
            };
            out.push(KdaLayerDeviceSnapshot {
                layer_idx,
                conv_q: alloc(conv_q.buffer.len())?,
                conv_k: alloc(conv_k.buffer.len())?,
                conv_v: alloc(conv_v.buffer.len())?,
                ssm: alloc(ssm.state.len())?,
                conv_bytes: (conv_q.buffer.len() as u64).saturating_mul(BYTES_PER_F32),
                ssm_bytes: (ssm.state.len() as u64).saturating_mul(BYTES_PER_F32),
            });
        }
    }
    Ok(out)
}

pub(super) fn record_kda_layer_snapshot_copy(
    cmd: &mut CommandStream,
    model: &Model,
    state: &SessionState,
    snap: &KdaLayerDeviceSnapshot,
) -> Result<()> {
    let Some(LayerState::Kda {
        conv_q,
        conv_k,
        conv_v,
        ssm,
    }) = state.model_state.layers.get(snap.layer_idx)
    else {
        return Err(flm_common::Error::InvalidShape(
            ERR_KDA_DEVICE_BUF_MISSING.to_owned(),
        ));
    };
    let src_q = conv_q
        .device_buffer()
        .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
    let src_k = conv_k
        .device_buffer()
        .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
    let src_v = conv_v
        .device_buffer()
        .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
    let src_ssm = ssm
        .device_state()
        .ok_or_else(|| flm_common::Error::Compute(ERR_KDA_DEVICE_BUF_MISSING.to_owned()))?;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    if snap.conv_bytes > 0 {
        for (src, dst) in [
            (src_q, &snap.conv_q),
            (src_k, &snap.conv_k),
            (src_v, &snap.conv_v),
        ] {
            cmd.copy_buffer(src, dst, snap.conv_bytes)
                .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    if snap.ssm_bytes > 0 {
        cmd.copy_buffer(src_ssm, &snap.ssm, snap.ssm_bytes)
            .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|e| map_compute_error(model, &e))
}
