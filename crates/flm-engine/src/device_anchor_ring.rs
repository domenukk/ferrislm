//! Device-resident anchor ring for zero-host-sync recurrent state and KV rollback (`L153.B.1`).

use std::sync::Arc;

use flm_model::model::{AttentionModule, LayerState, Model};
use gpu_compute::{CommandStream, TypedBuffer};

use crate::{gpu_decode_state::GpuDecodeState, state::SessionState};

/// Buffers holding device-resident recurrent state for a single KDA layer inside an anchor slot (`L153.B.1`).
#[derive(Debug)]
pub struct DeviceKdaLayerBuffers {
    /// Zero-based layer index in `model.layers`.
    pub layer_idx: usize,
    /// Q short-convolution state device buffer (`[proj_dim * 3]`).
    pub conv_q: TypedBuffer<f32>,
    /// K short-convolution state device buffer (`[proj_dim * 3]`).
    pub conv_k: TypedBuffer<f32>,
    /// V short-convolution state device buffer (`[proj_dim * 3]`).
    pub conv_v: TypedBuffer<f32>,
    /// Recurrent $S$ state device buffer (`[num_heads * head_dim * head_dim]`).
    pub ssm: TypedBuffer<f32>,
    /// Number of bytes in each conv buffer.
    pub conv_bytes: u64,
    /// Number of bytes in the ssm buffer.
    pub ssm_bytes: u64,
}

/// A captured snapshot slot inside [`DeviceAnchorRing`] (`L153.B.1`).
#[derive(Debug)]
pub struct DeviceAnchorSlot {
    /// Recurrent state buffers per KDA layer.
    pub kda_layers: Vec<DeviceKdaLayerBuffers>,
    /// Attention KV lengths per layer at the anchor position.
    pub kv_lens: Vec<Option<usize>>,
    /// Host copy of the last logits row at the anchor boundary.
    pub last_logits: Vec<f32>,
    /// Sequence length / token count at anchor.
    pub step: usize,
    /// Token history prefix at the anchor position.
    pub token_history: Vec<u32>,
    /// Whether this slot contains a valid captured anchor.
    pub is_valid: bool,
}

/// Device-resident anchor ring storing recurrent state and KV rollback metadata across `capacity` slots (`L153.B.1`).
///
/// Enables message-boundary anchor snapshotting without host synchronization:
/// - `capture`: records device-to-device buffer copies (`vkCmdCopyBuffer`) from active recurrent buffers
///   into a ring slot without waiting or host syncs (`0` host syncs).
/// - `restore`: copies anchor buffers back into active recurrent buffers and truncates append-only KV caches.
#[derive(Debug)]
pub struct DeviceAnchorRing {
    /// Compute device used to lazily allocate per-slot KDA recurrent buffers on first capture.
    context: Arc<dyn gpu_compute::ComputeDevice>,
    /// `(layer_idx, conv_len, ssm_len)` specifications for each KDA layer in the model.
    kda_layer_specs: Vec<(usize, usize, usize)>,
    /// Maximum number of resident anchor slots.
    capacity: usize,
    /// Anchor slots (KDA device buffers allocated lazily on first capture into a slot).
    slots: Vec<DeviceAnchorSlot>,
    /// Next FIFO insertion slot index ($0 \le \text{write\_cursor} < \text{capacity}$).
    write_cursor: usize,
    /// Total number of captures executed since creation.
    total_captures: usize,
    /// Most recently captured slot index, if any.
    latest_slot: Option<usize>,
}

impl DeviceAnchorRing {
    /// Create a new device anchor ring with `capacity` slots (allocating per-slot KDA buffers lazily on capture).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if initialization fails.
    pub fn new(
        context: &Arc<dyn gpu_compute::ComputeDevice>,
        model: &Model,
        capacity: usize,
    ) -> flm_common::Result<Self> {
        let mut kda_layer_specs = Vec::new();
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            if let AttentionModule::Kda(ref kda) = layer.attention {
                let conv_len =
                    flm_model::constants::KDA_CONV_STATE_FRAMES.saturating_mul(kda.proj_dim);
                let ssm_len = kda
                    .num_heads
                    .saturating_mul(kda.head_dim)
                    .saturating_mul(kda.head_dim);
                kda_layer_specs.push((layer_idx, conv_len, ssm_len));
            }
        }
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(DeviceAnchorSlot {
                kda_layers: Vec::new(),
                kv_lens: Vec::new(),
                last_logits: Vec::new(),
                step: 0,
                token_history: Vec::new(),
                is_valid: false,
            });
        }

        Ok(Self {
            context: Arc::clone(context),
            kda_layer_specs,
            capacity,
            slots,
            write_cursor: 0,
            total_captures: 0,
            latest_slot: None,
        })
    }

    /// Clear all captured slot metadata while preserving any already-allocated KDA device buffers.
    pub fn reset_slots(&mut self) {
        self.write_cursor = 0;
        self.total_captures = 0;
        self.latest_slot = None;
        for slot in &mut self.slots {
            slot.is_valid = false;
            slot.kv_lens.clear();
            slot.last_logits.clear();
            slot.step = 0;
            slot.token_history.clear();
        }
    }

    fn allocate_kda_layers_for_slot(
        context: &dyn gpu_compute::ComputeDevice,
        specs: &[(usize, usize, usize)],
    ) -> flm_common::Result<Vec<DeviceKdaLayerBuffers>> {
        let mut kda_layers = Vec::with_capacity(specs.len());
        for &(layer_idx, conv_len, ssm_len) in specs {
            let conv_bytes = (conv_len.saturating_mul(size_of::<f32>())) as u64;
            let ssm_bytes = (ssm_len.saturating_mul(size_of::<f32>())) as u64;
            let conv_q = TypedBuffer::<f32>::storage(context, conv_len.max(1)).map_err(|e| {
                flm_common::Error::Compute(format!("DeviceAnchorRing conv_q alloc failed: {e}"))
            })?;
            let conv_k = TypedBuffer::<f32>::storage(context, conv_len.max(1)).map_err(|e| {
                flm_common::Error::Compute(format!("DeviceAnchorRing conv_k alloc failed: {e}"))
            })?;
            let conv_v = TypedBuffer::<f32>::storage(context, conv_len.max(1)).map_err(|e| {
                flm_common::Error::Compute(format!("DeviceAnchorRing conv_v alloc failed: {e}"))
            })?;
            let ssm = TypedBuffer::<f32>::storage(context, ssm_len.max(1)).map_err(|e| {
                flm_common::Error::Compute(format!("DeviceAnchorRing ssm alloc failed: {e}"))
            })?;
            kda_layers.push(DeviceKdaLayerBuffers {
                layer_idx,
                conv_q,
                conv_k,
                conv_v,
                ssm,
                conv_bytes,
                ssm_bytes,
            });
        }
        Ok(kda_layers)
    }

    /// Return the ring capacity (number of resident slots).
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Return the total number of captures executed.
    #[must_use]
    pub const fn total_captures(&self) -> usize {
        self.total_captures
    }

    /// Return the most recently captured slot index, if any.
    #[must_use]
    pub const fn latest_slot(&self) -> Option<usize> {
        self.latest_slot
    }

    /// Return a reference to a slot by index, if within capacity.
    #[must_use]
    pub fn slot(&self, idx: usize) -> Option<&DeviceAnchorSlot> {
        self.slots.get(idx)
    }

    /// Record device-to-device buffer copies (`vkCmdCopyBuffer`) from active recurrent buffers
    /// into the next ring slot, plus recording `kv_len` and host copy of the last logits row (`L153.B.1`).
    ///
    /// Adds ZERO host synchronizations (`prefill_host_syncs_total()` delta == 0).
    ///
    /// Returns the captured slot index.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the ring has capacity 0 or if recording buffer copies fails.
    pub fn capture(
        &mut self,
        cmd: &mut CommandStream,
        session: &SessionState,
        last_logits: &[f32],
    ) -> flm_common::Result<usize> {
        if self.capacity == 0 || self.slots.is_empty() {
            return Err(flm_common::Error::Config(
                "DeviceAnchorRing capacity is 0; cannot capture anchor".to_owned(),
            ));
        }

        let slot_idx = self.write_cursor;
        self.write_cursor = (self.write_cursor + 1) % self.capacity;
        self.total_captures = self.total_captures.saturating_add(1);
        self.latest_slot = Some(slot_idx);

        let context = &self.context;
        let specs = &self.kda_layer_specs;
        let slot = self.slots.get_mut(slot_idx).ok_or_else(|| {
            flm_common::Error::InvalidShape("anchor write slot index out of bounds".to_owned())
        })?;
        if slot.kda_layers.is_empty() && !specs.is_empty() {
            slot.kda_layers = Self::allocate_kda_layers_for_slot(context.as_ref(), specs)?;
        }

        if !slot.kda_layers.is_empty() {
            cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
                .map_err(|e| {
                    flm_common::Error::Compute(format!("capture pre-copy barrier failed: {e}"))
                })?;
        }
        for kda_buf in &slot.kda_layers {
            let layer = session
                .model_state
                .layers
                .get(kda_buf.layer_idx)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "session state missing layer index {}",
                        kda_buf.layer_idx
                    ))
                })?;
            let LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer
            else {
                return Err(flm_common::Error::InvalidShape(format!(
                    "layer {} expected LayerState::Kda",
                    kda_buf.layer_idx
                )));
            };

            let src_q = conv_q.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_q missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let src_k = conv_k.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_k missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let src_v = conv_v.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_v missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let src_ssm = ssm.device_state().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} ssm missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;

            let copy_conv_bytes = kda_buf
                .conv_bytes
                .min((src_q.len() * size_of::<f32>()) as u64);
            let copy_ssm_bytes = kda_buf
                .ssm_bytes
                .min((src_ssm.len() * size_of::<f32>()) as u64);

            if copy_conv_bytes > 0 {
                cmd.copy_buffer(src_q, &kda_buf.conv_q, copy_conv_bytes)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!("vkCmdCopyBuffer conv_q failed: {e}"))
                    })?;
                cmd.copy_buffer(src_k, &kda_buf.conv_k, copy_conv_bytes)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!("vkCmdCopyBuffer conv_k failed: {e}"))
                    })?;
                cmd.copy_buffer(src_v, &kda_buf.conv_v, copy_conv_bytes)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!("vkCmdCopyBuffer conv_v failed: {e}"))
                    })?;
            }
            if copy_ssm_bytes > 0 {
                cmd.copy_buffer(src_ssm, &kda_buf.ssm, copy_ssm_bytes)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!("vkCmdCopyBuffer ssm failed: {e}"))
                    })?;
            }
        }
        if !slot.kda_layers.is_empty() {
            cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
                .map_err(|e| {
                    flm_common::Error::Compute(format!("capture post-copy barrier failed: {e}"))
                })?;
        }

        slot.kv_lens = session.model_state.attention_cache_lens();
        slot.last_logits.clear();
        slot.last_logits.extend_from_slice(last_logits);
        slot.step = session.step;
        slot.token_history.clone_from(&session.token_history);
        slot.is_valid = true;

        Ok(slot_idx)
    }

    /// Restore anchor buffers back into active recurrent buffers and truncate append-only
    /// KV caches to the anchor position (`L153.B.1`).
    ///
    /// Copies anchor device buffers into active recurrent buffers via `cmd` (records copies),
    /// rolls back attention cache lengths, and updates session step and token history.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `slot_idx` is invalid or buffer copy fails.
    pub fn restore(
        &self,
        slot_idx: usize,
        cmd: &mut CommandStream,
        session: &mut SessionState,
        logits: &mut [f32],
    ) -> flm_common::Result<()> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!("anchor slot index {slot_idx} out of bounds"))
        })?;
        if !slot.is_valid {
            return Err(flm_common::Error::InvalidShape(format!(
                "anchor slot {slot_idx} contains no valid snapshot"
            )));
        }

        if !slot.kda_layers.is_empty() {
            cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
                .map_err(|e| {
                    flm_common::Error::Compute(format!("restore pre-copy barrier failed: {e}"))
                })?;
        }
        for kda_buf in &slot.kda_layers {
            let layer = session
                .model_state
                .layers
                .get_mut(kda_buf.layer_idx)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "session state missing layer index {}",
                        kda_buf.layer_idx
                    ))
                })?;
            let LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer
            else {
                return Err(flm_common::Error::InvalidShape(format!(
                    "layer {} expected LayerState::Kda",
                    kda_buf.layer_idx
                )));
            };

            let dst_q = conv_q.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_q missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let dst_k = conv_k.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_k missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let dst_v = conv_v.device_buffer().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} conv_v missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let dst_ssm = ssm.device_state().ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "layer {} ssm missing device buffer",
                    kda_buf.layer_idx
                ))
            })?;
            let copy_conv_bytes = kda_buf
                .conv_bytes
                .min((dst_q.len() * size_of::<f32>()) as u64);
            let copy_ssm_bytes = kda_buf
                .ssm_bytes
                .min((dst_ssm.len() * size_of::<f32>()) as u64);
            if copy_conv_bytes > 0 {
                for (src, dst) in [
                    (&kda_buf.conv_q, dst_q),
                    (&kda_buf.conv_k, dst_k),
                    (&kda_buf.conv_v, dst_v),
                ] {
                    cmd.copy_buffer(src, dst, copy_conv_bytes).map_err(|e| {
                        flm_common::Error::Compute(format!("restore copy conv failed: {e}"))
                    })?;
                }
            }
            if copy_ssm_bytes > 0 {
                cmd.copy_buffer(&kda_buf.ssm, dst_ssm, copy_ssm_bytes)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!("restore copy ssm failed: {e}"))
                    })?;
            }
        }
        if !slot.kda_layers.is_empty() {
            cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
                .map_err(|e| {
                    flm_common::Error::Compute(format!("restore post-copy barrier failed: {e}"))
                })?;
        }

        // Truncate append-only KV caches to anchor lengths
        session.model_state.truncate_attention_caches(&slot.kv_lens);

        // Restore step & token history
        session.step = slot.step;
        if session.token_history.len() > slot.step {
            session.token_history.truncate(slot.step);
        } else if session.token_history.len() < slot.token_history.len() {
            session.token_history.clone_from(&slot.token_history);
        }
        session.bump_history_epoch();

        // Restore logits
        if !slot.last_logits.is_empty()
            && logits.len() >= slot.last_logits.len()
            && let Some(target) = logits.get_mut(..slot.last_logits.len())
        {
            target.copy_from_slice(&slot.last_logits);
        }

        session.mark_device_state_dirty();

        Ok(())
    }
}

impl SessionState {
    fn with_primary_cmd<T, F>(
        &mut self,
        gpu: &GpuDecodeState,
        sync: bool,
        count_host_sync: bool,
        f: F,
    ) -> flm_common::Result<T>
    where
        F: FnOnce(&mut CommandStream, &mut Self) -> flm_common::Result<T>,
    {
        let mut owned = self.cmd_primary_owned.take();
        let mut guard = if owned.is_none() {
            Some(gpu.cmd_primary.acquire_mut()?)
        } else {
            None
        };
        let cmd: &mut CommandStream = match (&mut owned, &mut guard) {
            (Some(c), _) => c,
            (None, Some(g)) => g,
            (None, None) => {
                return Err(flm_common::Error::Compute("missing cmd_primary".to_owned()));
            }
        };
        cmd.reset()
            .map_err(|e| flm_common::Error::Compute(format!("cmd.reset failed: {e}")))?;
        let res = f(cmd, self);
        let submit_res = match res {
            Ok(_) if sync => {
                if count_host_sync {
                    crate::inc_prefill_host_syncs();
                }
                cmd.submit_and_wait().map_err(|e| {
                    flm_common::Error::Compute(format!("cmd.submit_and_wait failed: {e}"))
                })
            }
            Ok(_) => cmd
                .submit_async()
                .map_err(|e| flm_common::Error::Compute(format!("cmd.submit_async failed: {e}"))),
            Err(ref record_err) => {
                tracing::debug!(error = %record_err, "skipping command submission after recording error");
                Ok(())
            }
        };
        drop(guard);
        if let Some(c) = owned {
            self.cmd_primary_owned = Some(c);
        }
        let val = res?;
        submit_res?;
        Ok(val)
    }

    /// Capture a device-resident anchor into this session's [`DeviceAnchorRing`] without host sync (`L153.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU execution state is missing or buffer copy recording fails.
    pub fn capture_device_anchor(&mut self, last_logits: &[f32]) -> flm_common::Result<usize> {
        let gpu = Arc::clone(self.gpu_state.as_ref().ok_or_else(|| {
            flm_common::Error::Compute("capture_device_anchor requires active gpu_state".to_owned())
        })?);
        if gpu.anchor_ring()?.kda_layer_specs.is_empty() {
            let mut guard = gpu.cmd_primary.acquire_mut()?;
            return gpu.anchor_ring()?.capture(&mut guard, self, last_logits);
        }
        self.with_primary_cmd(&gpu, false, true, |cmd, state| {
            gpu.anchor_ring()?.capture(cmd, state, last_logits)
        })
    }

    /// Restore a device-resident anchor from [`DeviceAnchorRing`], copying recurrent buffers back
    /// into active state and truncating append-only KV caches to the anchor position (`L153.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU execution state is missing or buffer copy fails.
    pub fn restore_device_anchor(
        &mut self,
        slot_idx: usize,
        logits: &mut [f32],
    ) -> flm_common::Result<()> {
        let gpu = Arc::clone(self.gpu_state.as_ref().ok_or_else(|| {
            flm_common::Error::Compute("restore_device_anchor requires active gpu_state".to_owned())
        })?);
        self.with_primary_cmd(&gpu, true, false, |cmd, state| {
            gpu.anchor_ring()?.restore(slot_idx, cmd, state, logits)
        })
    }
}
