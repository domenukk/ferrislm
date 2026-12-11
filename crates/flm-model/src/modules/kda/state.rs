//! State buffers for KDA convolution and recurrent delta-rule execution.

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::tensor::GpuTensor;
use gpu_compute::{Binding, ComputeDevice, DeviceAlloc, TypedBuffer};

use crate::{
    constants::{
        KDA_CONV_KERNEL_SIZE, KDA_CONV_STATE_FRAMES, KDA_HEAD_DIM, KDA_PROJ_DIM,
        NUM_ATTENTION_HEADS,
    },
    modules::ComputeResultExt,
};

const ERR_CONV_INPUT_DIM_MISMATCH: &str = "KDA conv input dimension mismatch";
const ERR_CONV_WEIGHTS_DIM_MISMATCH: &str = "KDA conv weights dimension mismatch";
const ERR_CONV_OUTPUT_DIM_MISMATCH: &str = "KDA conv output dimension mismatch";

/// Conv state for a single KDA layer: $(kernel\_size - 1) = 3$ frames of 2048 channels.
#[derive(Debug, Clone)]
pub struct KdaConvState {
    /// History buffer of shape `[2048, 3]`.
    pub buffer: Vec<f32>,
    /// Optional device buffer holding the conv history buffer (2048 * 3 floats).
    pub device_buffer: Option<Arc<TypedBuffer<f32>>>,
    /// Optional device tensor holding the conv history buffer of shape `[2048, 3]`.
    pub device_tensor: Option<Arc<GpuTensor>>,
}

impl KdaConvState {
    /// Create a new zero-initialized conv state.
    #[must_use]
    pub fn new() -> Self {
        Self::with_dim(KDA_PROJ_DIM)
    }

    /// Create a new zero-initialized conv state with specified projection dimension.
    #[must_use]
    pub fn with_dim(proj_dim: usize) -> Self {
        Self {
            buffer: vec![0.0f32; KDA_CONV_STATE_FRAMES * proj_dim],
            device_buffer: None,
            device_tensor: None,
        }
    }

    /// Allocate device memory for this conv state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device(&mut self, context: &dyn ComputeDevice) -> flm_common::Result<()> {
        let total_elements = self.buffer.len();
        let buf = context.storage::<f32>(total_elements).compute()?;
        self.device_buffer = Some(Arc::new(buf));
        self.sync_to_device()?;
        Ok(())
    }

    /// Create a new conv state with allocated device buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn with_device_buffer(context: &dyn ComputeDevice) -> flm_common::Result<Self> {
        let mut state = Self::new();
        state.allocate_device(context)?;
        Ok(state)
    }

    /// Create a new conv state with allocated device tensor.
    #[must_use]
    pub fn with_device_tensor(tensor: Arc<GpuTensor>) -> Self {
        Self {
            buffer: vec![0.0f32; KDA_CONV_STATE_FRAMES * KDA_PROJ_DIM],
            device_buffer: None,
            device_tensor: Some(tensor),
        }
    }

    /// Access the device buffer if allocated.
    #[must_use]
    pub fn device_buffer(&self) -> Option<&TypedBuffer<f32>> {
        self.device_buffer.as_deref()
    }

    /// Access the device tensor if allocated.
    #[must_use]
    pub fn device_tensor(&self) -> Option<&GpuTensor> {
        self.device_tensor.as_deref()
    }

    /// Access the device-resident conv state as a generic [`Binding`].
    #[must_use]
    pub fn as_binding(&self) -> Option<&dyn Binding> {
        if let Some(ref buf) = self.device_buffer {
            Some(buf.as_ref())
        } else if let Some(ref tensor) = self.device_tensor {
            Some(tensor.as_ref())
        } else {
            None
        }
    }

    /// Allocate device memory for this conv state using `GpuTensor`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: Arc<dyn ComputeDevice>,
    ) -> flm_common::Result<()> {
        let proj_dim = self.buffer.len().div_euclid(KDA_CONV_STATE_FRAMES);
        let shape = Shape::new(&[KDA_CONV_STATE_FRAMES, proj_dim])?;
        let tensor = GpuTensor::alloc_f32(context, shape)?;
        self.device_tensor = Some(Arc::new(tensor));
        Ok(())
    }

    /// Synchronize host buffer to device.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing to device buffer fails.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_buffer {
            buf.write(&self.buffer).compute()?;
        }
        Ok(())
    }

    /// Synchronize device buffer to host.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading from device buffer fails.
    pub fn sync_from_device(&mut self) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_buffer {
            buf.read_into(&mut self.buffer).compute()?;
        }
        Ok(())
    }

    /// Check if any element in the conv buffer contains NaN values.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        self.buffer.iter().any(|&v| v.is_nan())
    }

    /// Scrub any existing NaNs in the conv history buffer, replacing them with 0.0.
    /// Returns the number of NaN values replaced.
    pub fn scrub_nans(&mut self) -> usize {
        let mut scrubbed = 0;
        for v in &mut self.buffer {
            if v.is_nan() {
                *v = 0.0;
                scrubbed += 1;
            }
        }
        scrubbed
    }

    /// Reset state history back to zeros.
    pub fn reset(&mut self) {
        self.buffer.fill(0.0);
        if let Some(ref buf) = self.device_buffer
            && let Err(e) = buf.fill(0.0)
        {
            tracing::error!("Failed to zero device conv buffer: {e}");
        }
        if let Some(ref tensor) = self.device_tensor
            && let Err(e) = tensor.write_f32(&self.buffer)
        {
            tracing::error!("Failed to zero device conv tensor: {e}");
        }
    }

    /// Update rolling conv state with new frame $x$ and return convolution result with weight
    /// $[2048, 4]$.
    ///
    /// # Panics
    /// Panics if input/output slice lengths do not match `KDA_PROJ_DIM` or weights length is invalid.
    pub fn step(&mut self, x: &[f32], weights: &[f32], out: &mut [f32]) {
        let proj_dim = self.buffer.len().div_euclid(KDA_CONV_STATE_FRAMES);
        assert_eq!(x.len(), proj_dim, "{ERR_CONV_INPUT_DIM_MISMATCH}");
        assert_eq!(
            weights.len(),
            proj_dim * KDA_CONV_KERNEL_SIZE,
            "{ERR_CONV_WEIGHTS_DIM_MISMATCH}"
        );
        assert_eq!(out.len(), proj_dim, "{ERR_CONV_OUTPUT_DIM_MISMATCH}");

        flm_ops::kernels::conv::short_conv1d_decode_cpu(x, weights, &mut self.buffer, out);
    }

    /// Update rolling conv state across a chunk of `seq_len` tokens with weights `[proj_dim, 4]`
    /// via depthwise 1D prefill convolution.
    ///
    /// # Panics
    /// Panics if input/output slice lengths do not match `seq_len * proj_dim` or weights length is invalid.
    pub fn prefill(&mut self, x: &[f32], weights: &[f32], seq_len: usize, out: &mut [f32]) {
        let proj_dim = self.buffer.len().div_euclid(KDA_CONV_STATE_FRAMES);
        assert_eq!(
            x.len(),
            seq_len.saturating_mul(proj_dim),
            "{ERR_CONV_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            weights.len(),
            proj_dim.saturating_mul(KDA_CONV_KERNEL_SIZE),
            "{ERR_CONV_WEIGHTS_DIM_MISMATCH}"
        );
        assert_eq!(
            out.len(),
            seq_len.saturating_mul(proj_dim),
            "{ERR_CONV_OUTPUT_DIM_MISMATCH}"
        );

        flm_ops::kernels::conv::short_conv1d_prefill_cpu(
            x,
            weights,
            &mut self.buffer,
            seq_len,
            proj_dim,
            out,
        );
    }
}

impl Default for KdaConvState {
    fn default() -> Self {
        Self::new()
    }
}

/// Recurrent state for KDA: $[16 \text{ heads}, 128 \times 128] = 262\,144$ f32 floats.
#[derive(Debug, Clone)]
pub struct KdaRecurrentState {
    /// Flattened recurrent state matrices `$S_h \in \mathbb{R}^{128 \times 128}$`.
    pub state: Vec<f32>,
    /// Optional device buffer holding the recurrent state matrices ($16 \times 128 \times 128$ floats).
    pub device_state: Option<Arc<TypedBuffer<f32>>>,
    /// Optional device tensor holding the recurrent state matrices ($16 \times 128 \times 128$ floats).
    pub device_tensor: Option<Arc<GpuTensor>>,
}

impl KdaRecurrentState {
    /// Create a new zero-initialized recurrent state.
    #[must_use]
    pub fn new() -> Self {
        Self::with_dim(NUM_ATTENTION_HEADS, KDA_HEAD_DIM)
    }

    /// Create a new zero-initialized recurrent state with specified head count and head dimension.
    #[must_use]
    pub fn with_dim(num_heads: usize, head_dim: usize) -> Self {
        Self {
            state: vec![0.0f32; num_heads * head_dim * head_dim],
            device_state: None,
            device_tensor: None,
        }
    }

    /// Allocate device memory for this recurrent state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device(&mut self, context: &dyn ComputeDevice) -> flm_common::Result<()> {
        let total_elements = self.state.len();
        let buf = context.storage::<f32>(total_elements).compute()?;
        self.device_state = Some(Arc::new(buf));
        self.sync_to_device()?;
        Ok(())
    }

    /// Create a new recurrent state with allocated device buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn with_device_buffer(context: &dyn ComputeDevice) -> flm_common::Result<Self> {
        let mut ssm = Self::new();
        ssm.allocate_device(context)?;
        Ok(ssm)
    }

    /// Create a new recurrent state with allocated device tensor.
    #[must_use]
    pub fn with_device_tensor(tensor: Arc<GpuTensor>) -> Self {
        Self {
            state: vec![0.0f32; NUM_ATTENTION_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM],
            device_state: None,
            device_tensor: Some(tensor),
        }
    }

    /// Access the device buffer if allocated.
    #[must_use]
    pub fn device_state(&self) -> Option<&TypedBuffer<f32>> {
        self.device_state.as_deref()
    }

    /// Access the device tensor if allocated.
    #[must_use]
    pub fn device_tensor(&self) -> Option<&GpuTensor> {
        self.device_tensor.as_deref()
    }

    /// Access the device-resident recurrent state as a generic [`Binding`].
    #[must_use]
    pub fn as_binding(&self) -> Option<&dyn Binding> {
        if let Some(ref buf) = self.device_state {
            Some(buf.as_ref())
        } else if let Some(ref tensor) = self.device_tensor {
            Some(tensor.as_ref())
        } else {
            None
        }
    }

    /// Allocate device memory for this recurrent state using `GpuTensor`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: Arc<dyn ComputeDevice>,
    ) -> flm_common::Result<()> {
        let total_elements = self.state.len();
        let head_dim = KDA_HEAD_DIM;
        let num_heads = total_elements.div_euclid(head_dim * head_dim);
        let shape = Shape::new(&[num_heads, head_dim, head_dim])?;
        let tensor = GpuTensor::alloc_f32(context, shape)?;
        self.device_tensor = Some(Arc::new(tensor));
        Ok(())
    }

    /// Synchronize host state to device.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing to device buffer fails.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_state {
            buf.write(&self.state).compute()?;
        }
        Ok(())
    }

    /// Synchronize device buffer to host.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading from device buffer fails.
    pub fn sync_from_device(&mut self) -> flm_common::Result<()> {
        if let Some(ref buf) = self.device_state {
            buf.read_into(&mut self.state).compute()?;
        }
        Ok(())
    }

    /// Check if any element in the recurrent state contains NaN values.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        self.state.iter().any(|&v| v.is_nan())
    }

    /// Scrub any existing NaNs in the recurrent state matrices, replacing them with 0.0.
    /// Returns the number of NaN values replaced.
    pub fn scrub_nans(&mut self) -> usize {
        let mut scrubbed = 0;
        for v in &mut self.state {
            if v.is_nan() {
                *v = 0.0;
                scrubbed += 1;
            }
        }
        scrubbed
    }

    /// Reset recurrent state back to zeros.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        if let Some(ref buf) = self.device_state
            && let Err(e) = buf.fill(0.0)
        {
            tracing::error!("Failed to zero device recurrent buffer: {e}");
        }
        if let Some(ref tensor) = self.device_tensor
            && let Err(e) = tensor.write_f32(&self.state)
        {
            tracing::error!("Failed to zero device recurrent tensor: {e}");
        }
    }

    /// Capture the current recurrent state matrix (`h`) and convolution state (`conv`)
    /// into slot `step_idx` ($0 \le \text{step\_idx} \le N$) of [`KdaSpeculativeStateRing`] (`Track L120.D.1`).
    pub fn capture_speculative_step_ring(
        &self,
        conv: &KdaConvState,
        ring: &mut KdaSpeculativeStateRing,
        step_idx: usize,
    ) -> bool {
        ring.capture_step(step_idx, self, conv)
    }

    /// Restore the exact post-token-$a$ recurrent state $S_{t+a}$ (`h`) and convolution state (`conv`)
    /// from [`KdaSpeculativeStateRing`] in $O(1)$ slice copy when $a < N$ draft tokens are accepted (`Track L120.D.1`).
    pub fn rollback_to_accepted_step(
        &mut self,
        conv: &mut KdaConvState,
        ring: &KdaSpeculativeStateRing,
        accepted_count: usize,
    ) -> bool {
        ring.rollback_to_accepted_step(accepted_count, self, conv)
    }
}

impl Default for KdaRecurrentState {
    fn default() -> Self {
        Self::new()
    }
}

/// View of a single captured step snapshot (`S_{t+m}`) inside [`KdaSpeculativeStateRing`] (`Track L120.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct KdaSpeculativeStepSnapshot {
    /// Step index `m` in `0..=N` (`0` is post-anchor `S_t`, `m` is post-draft-token `S_{t+m}`).
    pub step_idx: usize,
    /// Recurrent state matrix snapshot `S_{t+m}` of shape `[H, D, D]`.
    pub h: Vec<f32>,
    /// Primary / Q short-convolution state buffer snapshot.
    pub conv_q: Vec<f32>,
    /// Optional K short-convolution state buffer snapshot.
    pub conv_k: Vec<f32>,
    /// Optional V short-convolution state buffer snapshot.
    pub conv_v: Vec<f32>,
}

impl KdaSpeculativeStepSnapshot {
    /// Restores this captured snapshot back into the Q/K/V convolution states and recurrent SSM state.
    pub fn restore_into(
        &self,
        conv_q: &mut KdaConvState,
        conv_k: &mut KdaConvState,
        conv_v: &mut KdaConvState,
        ssm: &mut KdaRecurrentState,
    ) {
        if ssm.state.len() == self.h.len() {
            ssm.state.copy_from_slice(&self.h);
            if let Err(err) = ssm.sync_to_device() {
                tracing::error!("Failed to sync restored KDA recurrent snapshot to device: {err}");
            }
        }
        for (dst, src, label) in [
            (conv_q, self.conv_q.as_slice(), "conv_q"),
            (conv_k, self.conv_k.as_slice(), "conv_k"),
            (conv_v, self.conv_v.as_slice(), "conv_v"),
        ] {
            if dst.buffer.len() == src.len() {
                dst.buffer.copy_from_slice(src);
                if let Err(err) = dst.sync_to_device() {
                    tracing::error!(
                        label,
                        "Failed to sync restored KDA conv snapshot to device: {err}"
                    );
                }
            }
        }
    }
}

/// Contiguous `1 + N` slot ring buffer storing speculative verification step states
/// (`S_t`, `S_{t+1}`, ..., `S_{t+N}`) for both [`KdaRecurrentState`] (`h`) and [`KdaConvState`] (`Track L120.D.1`).
///
/// Enables `O(1)` contiguous slice restoration (`copy_from_slice`) of the exact post-token-`a`
/// state `S_{t+a}` when `a < N` draft tokens are accepted during batched speculative verification.
#[derive(Debug, Clone)]
pub struct KdaSpeculativeStateRing {
    capacity: usize,
    state_len: usize,
    conv_len: usize,
    h_ring: Vec<f32>,
    conv_q_ring: Vec<f32>,
    conv_k_ring: Vec<f32>,
    conv_v_ring: Vec<f32>,
    populated_mask: Vec<bool>,
}

impl KdaSpeculativeStateRing {
    /// Allocate a new [`KdaSpeculativeStateRing`] capable of holding $1 + N$ (`max_draft_tokens + 1`)
    /// step snapshots of length `state_len` (`h`) and `conv_len` (`KdaConvState`).
    #[must_use]
    pub fn new(max_draft_tokens: usize, state_len: usize, conv_len: usize) -> Self {
        let capacity = max_draft_tokens.saturating_add(1);
        let total_h = capacity.saturating_mul(state_len);
        let total_conv = capacity.saturating_mul(conv_len);
        Self {
            capacity,
            state_len,
            conv_len,
            h_ring: vec![0.0_f32; total_h],
            conv_q_ring: vec![0.0_f32; total_conv],
            conv_k_ring: vec![0.0_f32; total_conv],
            conv_v_ring: vec![0.0_f32; total_conv],
            populated_mask: vec![false; capacity],
        }
    }

    /// Allocate a [`KdaSpeculativeStateRing`] sized directly from an existing [`KdaRecurrentState`] and [`KdaConvState`].
    #[must_use]
    pub fn for_states(
        max_draft_tokens: usize,
        ssm: &KdaRecurrentState,
        conv: &KdaConvState,
    ) -> Self {
        Self::new(max_draft_tokens, ssm.state.len(), conv.buffer.len())
    }

    /// Total number of step slots ($1 + N$) in the ring buffer.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of `f32` elements per recurrent state snapshot (`h`).
    #[must_use]
    pub const fn state_len(&self) -> usize {
        self.state_len
    }

    /// Number of `f32` elements per convolution state snapshot (`conv_state`).
    #[must_use]
    pub const fn conv_len(&self) -> usize {
        self.conv_len
    }

    /// Number of step slots currently populated in the ring buffer.
    #[must_use]
    pub fn populated_steps(&self) -> usize {
        self.populated_mask.iter().filter(|&&b| b).count()
    }

    /// Clear all populated slot markers without deallocating ring storage.
    pub fn reset_ring(&mut self) {
        self.populated_mask.fill(false);
    }

    /// Check whether step slot `step_idx` ($0 \le \text{step\_idx} \le N$) has been captured.
    #[must_use]
    pub fn is_step_populated(&self, step_idx: usize) -> bool {
        matches!(self.populated_mask.get(step_idx), Some(true))
    }

    /// Capture step `step_idx` ($0 \le \text{step\_idx} \le N$) for a single [`KdaRecurrentState`] and [`KdaConvState`].
    pub fn capture_step(
        &mut self,
        step_idx: usize,
        ssm: &KdaRecurrentState,
        conv: &KdaConvState,
    ) -> bool {
        self.capture_step_qkv(step_idx, ssm, conv, conv, conv)
    }

    /// Capture step `step_idx` ($0 \le \text{step\_idx} \le N$) for [`KdaRecurrentState`] and Q/K/V [`KdaConvState`] buffers.
    pub fn capture_step_qkv(
        &mut self,
        step_idx: usize,
        ssm: &KdaRecurrentState,
        conv_q: &KdaConvState,
        conv_k: &KdaConvState,
        conv_v: &KdaConvState,
    ) -> bool {
        if step_idx >= self.capacity
            || ssm.state.len() != self.state_len
            || conv_q.buffer.len() != self.conv_len
            || conv_k.buffer.len() != self.conv_len
            || conv_v.buffer.len() != self.conv_len
        {
            return false;
        }
        let h_start = step_idx.saturating_mul(self.state_len);
        let h_end = h_start.saturating_add(self.state_len);
        let c_start = step_idx.saturating_mul(self.conv_len);
        let c_end = c_start.saturating_add(self.conv_len);

        let (Some(h_dst), Some(q_dst), Some(k_dst), Some(v_dst), Some(pop_slot)) = (
            self.h_ring.get_mut(h_start..h_end),
            self.conv_q_ring.get_mut(c_start..c_end),
            self.conv_k_ring.get_mut(c_start..c_end),
            self.conv_v_ring.get_mut(c_start..c_end),
            self.populated_mask.get_mut(step_idx),
        ) else {
            return false;
        };

        h_dst.copy_from_slice(&ssm.state);
        q_dst.copy_from_slice(&conv_q.buffer);
        k_dst.copy_from_slice(&conv_k.buffer);
        v_dst.copy_from_slice(&conv_v.buffer);
        *pop_slot = true;
        true
    }

    /// Restore the exact post-token-$a$ state $S_{t+a}$ (`accepted_count` $\in 0..=N$) into `ssm` and `conv`
    /// in $O(1)$ slice copy.
    pub fn rollback_to_accepted_step(
        &self,
        accepted_count: usize,
        ssm: &mut KdaRecurrentState,
        conv: &mut KdaConvState,
    ) -> bool {
        if !self.is_step_populated(accepted_count)
            || ssm.state.len() != self.state_len
            || conv.buffer.len() != self.conv_len
        {
            return false;
        }
        let h_start = accepted_count.saturating_mul(self.state_len);
        let h_end = h_start.saturating_add(self.state_len);
        let c_start = accepted_count.saturating_mul(self.conv_len);
        let c_end = c_start.saturating_add(self.conv_len);

        let (Some(h_src), Some(q_src)) = (
            self.h_ring.get(h_start..h_end),
            self.conv_q_ring.get(c_start..c_end),
        ) else {
            return false;
        };

        ssm.state.copy_from_slice(h_src);
        conv.buffer.copy_from_slice(q_src);
        if let Err(err) = ssm.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA recurrent state to device: {err}");
        }
        if let Err(err) = conv.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA conv state to device: {err}");
        }
        true
    }

    /// Restore the exact post-token-$a$ state $S_{t+a}$ (`accepted_count` $\in 0..=N$) into `ssm` and Q/K/V `KdaConvState`s.
    pub fn rollback_to_accepted_step_qkv(
        &self,
        accepted_count: usize,
        ssm: &mut KdaRecurrentState,
        conv_q: &mut KdaConvState,
        conv_k: &mut KdaConvState,
        conv_v: &mut KdaConvState,
    ) -> bool {
        if !self.is_step_populated(accepted_count)
            || ssm.state.len() != self.state_len
            || conv_q.buffer.len() != self.conv_len
            || conv_k.buffer.len() != self.conv_len
            || conv_v.buffer.len() != self.conv_len
        {
            return false;
        }
        let h_start = accepted_count.saturating_mul(self.state_len);
        let h_end = h_start.saturating_add(self.state_len);
        let c_start = accepted_count.saturating_mul(self.conv_len);
        let c_end = c_start.saturating_add(self.conv_len);

        let (Some(h_src), Some(q_src), Some(k_src), Some(v_src)) = (
            self.h_ring.get(h_start..h_end),
            self.conv_q_ring.get(c_start..c_end),
            self.conv_k_ring.get(c_start..c_end),
            self.conv_v_ring.get(c_start..c_end),
        ) else {
            return false;
        };

        ssm.state.copy_from_slice(h_src);
        conv_q.buffer.copy_from_slice(q_src);
        conv_k.buffer.copy_from_slice(k_src);
        conv_v.buffer.copy_from_slice(v_src);
        if let Err(err) = ssm.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA recurrent state to device: {err}");
        }
        if let Err(err) = conv_q.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA conv_q state to device: {err}");
        }
        if let Err(err) = conv_k.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA conv_k state to device: {err}");
        }
        if let Err(err) = conv_v.sync_to_device() {
            tracing::error!("Failed to sync rolled-back KDA conv_v state to device: {err}");
        }
        true
    }

    /// Borrow the recurrent state slice $S_{t+m}$ (`h`) captured at `step_idx`.
    #[must_use]
    pub fn step_h_slice(&self, step_idx: usize) -> Option<&[f32]> {
        if !self.is_step_populated(step_idx) {
            return None;
        }
        let h_start = step_idx.saturating_mul(self.state_len);
        let h_end = h_start.saturating_add(self.state_len);
        self.h_ring.get(h_start..h_end)
    }

    /// Borrow the primary convolution state slice captured at `step_idx`.
    #[must_use]
    pub fn step_conv_slice(&self, step_idx: usize) -> Option<&[f32]> {
        if !self.is_step_populated(step_idx) {
            return None;
        }
        let c_start = step_idx.saturating_mul(self.conv_len);
        let c_end = c_start.saturating_add(self.conv_len);
        self.conv_q_ring.get(c_start..c_end)
    }

    /// Materialize a cloned [`KdaSpeculativeStepSnapshot`] for `step_idx`.
    #[must_use]
    pub fn snapshot_at(&self, step_idx: usize) -> Option<KdaSpeculativeStepSnapshot> {
        if !self.is_step_populated(step_idx) {
            return None;
        }
        let h_start = step_idx.saturating_mul(self.state_len);
        let h_end = h_start.saturating_add(self.state_len);
        let c_start = step_idx.saturating_mul(self.conv_len);
        let c_end = c_start.saturating_add(self.conv_len);

        Some(KdaSpeculativeStepSnapshot {
            step_idx,
            h: self.h_ring.get(h_start..h_end)?.to_vec(),
            conv_q: self.conv_q_ring.get(c_start..c_end)?.to_vec(),
            conv_k: self.conv_k_ring.get(c_start..c_end)?.to_vec(),
            conv_v: self.conv_v_ring.get(c_start..c_end)?.to_vec(),
        })
    }
}

/// Number of KDA recurrent layers in `edge0-8b` (`18` layers).
pub const KDA_NUM_LAYERS_EDGE0_8B: usize = 18;
/// Number of attention heads per KDA layer (`16` heads).
pub const KDA_NUM_HEADS_EDGE0_8B: usize = 16;
/// Elements per KDA head recurrent matrix (`128 * 128 = 16,384`).
pub const KDA_HEAD_MATRIX_ELEMENTS: usize = KDA_HEAD_DIM * KDA_HEAD_DIM;
/// Elements per KDA layer (`16 * 16,384 = 262,144`).
pub const KDA_LAYER_STATE_ELEMENTS: usize = KDA_NUM_HEADS_EDGE0_8B * KDA_HEAD_MATRIX_ELEMENTS;
/// Total elements across all 18 KDA layers (`18 * 262,144 = 4,718,592`).
pub const KDA_TOTAL_STATE_ELEMENTS: usize = KDA_NUM_LAYERS_EDGE0_8B * KDA_LAYER_STATE_ELEMENTS;
/// Full `f32` KDA recurrent state byte footprint (`4,718,592 * 4 B = 18,874,368 B = 18.00 MiB`).
pub const KDA_STATE_F32_BYTES: usize = KDA_TOTAL_STATE_ELEMENTS * 4;
/// Hot `Bf16WithF32Accum` KDA recurrent state byte footprint (`4,718,592 * 2 B = 9,437,184 B = 9.00 MiB`).
pub const KDA_STATE_BF16_HOT_BYTES: usize = KDA_TOTAL_STATE_ELEMENTS * 2;
/// Warm `Fp8E4m3Anchor` KDA recurrent state byte footprint (`4,718,592 B fp8 + 1,152 B f32 scales = 4,719,744 B <= 4,722,688 B`).
pub const KDA_STATE_FP8_ANCHOR_WARM_BYTES: usize =
    KDA_TOTAL_STATE_ELEMENTS + (KDA_NUM_LAYERS_EDGE0_8B * KDA_NUM_HEADS_EDGE0_8B * 4);
/// Maximum Warm `Fp8E4m3Anchor` byte budget (`4,722,688 B = 4.50 MiB` + scale table allowance).
pub const KDA_STATE_FP8_ANCHOR_MAX_BYTES: usize = 4_722_688;

/// Storage precision policy for KDA recurrent state (`L103.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KdaStatePrecision {
    /// Uncompressed 32-bit float recurrent state (`18,874,368 B = 18.00 MiB` across 18 layers).
    F32,
    /// Compressed `bf16` Hot state with `f32` register accumulation (`9,437,184 B = 9.00 MiB`).
    #[default]
    Bf16WithF32Accum,
    /// Symmetric `fp8_e4m3` Warm anchor checkpoint (`4,719,744 B <= 4,722,688 B = 4.50 MiB`).
    Fp8E4m3Anchor,
}

impl KdaStatePrecision {
    /// Total memory footprint in bytes across the 18 KDA layers of `edge0-8b`.
    #[must_use]
    pub const fn total_bytes_18_layers(self) -> usize {
        match self {
            Self::F32 => KDA_STATE_F32_BYTES,
            Self::Bf16WithF32Accum => KDA_STATE_BF16_HOT_BYTES,
            Self::Fp8E4m3Anchor => KDA_STATE_FP8_ANCHOR_WARM_BYTES,
        }
    }
}

/// Multi-layer Hot `Bf16WithF32Accum` KDA recurrent state (`9,437,184 B = 9.00 MiB` across 18 layers, `L103.G.1`).
#[derive(Debug, Clone)]
pub struct KdaBf16HotState {
    /// Number of KDA layers (`18`).
    pub num_layers: usize,
    /// Number of heads per layer (`16`).
    pub num_heads: usize,
    /// Head dimension (`128`).
    pub head_dim: usize,
    /// Flattened `bf16` (`u16`) state `[num_layers, num_heads, head_dim, head_dim]`.
    pub state_bf16: Vec<u16>,
}

impl Default for KdaBf16HotState {
    fn default() -> Self {
        Self::new_18_layers()
    }
}

impl KdaBf16HotState {
    /// Allocate a zero-initialized 18-layer `Bf16WithF32Accum` Hot state (`9,437,184 B = 9.00 MiB`).
    #[must_use]
    pub fn new_18_layers() -> Self {
        Self::with_dimensions(
            KDA_NUM_LAYERS_EDGE0_8B,
            KDA_NUM_HEADS_EDGE0_8B,
            KDA_HEAD_DIM,
        )
    }

    /// Allocate a zero-initialized `Bf16WithF32Accum` state for arbitrary dimensions.
    #[must_use]
    pub fn with_dimensions(num_layers: usize, num_heads: usize, head_dim: usize) -> Self {
        let total_elems = num_layers * num_heads * head_dim * head_dim;
        Self {
            num_layers,
            num_heads,
            head_dim,
            state_bf16: vec![0_u16; total_elems],
        }
    }

    /// Exact memory footprint in bytes (`9,437,184 B = 9.00 MiB` for 18 layers).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        self.state_bf16.len() * 2
    }

    /// Mutable slice of `bf16` words for layer `layer_idx` (`0..self.num_layers`).
    #[must_use]
    pub fn layer_slice_mut(&mut self, layer_idx: usize) -> Option<&mut [u16]> {
        let stride = self.num_heads * self.head_dim * self.head_dim;
        let start = layer_idx.checked_mul(stride)?;
        self.state_bf16.get_mut(start..start + stride)
    }

    /// Snapshot this Hot `Bf16WithF32Accum` state into a Warm `Fp8E4m3Anchor` checkpoint (`<= 4,722,688 B`).
    #[must_use]
    pub fn snapshot_to_fp8_anchor(&self) -> KdaFp8AnchorCheckpoint {
        let head_elems = self.head_dim * self.head_dim;
        let total_heads = self.num_layers * self.num_heads;
        let mut fp8_bytes = Vec::with_capacity(self.state_bf16.len());
        let mut head_scales = Vec::with_capacity(total_heads);

        for head_chunk in self.state_bf16.chunks_exact(head_elems) {
            let mut max_abs = 0.0_f32;
            for &bits in head_chunk {
                let v = flm_quant::bf16_bits_to_f32(bits).abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            let scale = (max_abs / flm_quant::FP8_E4M3_MAX_FINITE).max(1e-12_f32);
            let inv_scale = 1.0_f32 / scale;
            head_scales.push(scale);

            for &bits in head_chunk {
                let v = flm_quant::bf16_bits_to_f32(bits) * inv_scale;
                fp8_bytes.push(flm_quant::f32_to_fp8_e4m3(v));
            }
        }

        KdaFp8AnchorCheckpoint {
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            fp8_data: fp8_bytes,
            head_scales,
        }
    }
}

/// Warm `Fp8E4m3Anchor` checkpoint (`4,719,744 B <= 4,722,688 B = 4.50 MiB` across 18 layers, `L103.G.1`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KdaFp8AnchorCheckpoint {
    /// Number of KDA layers (`18`).
    pub num_layers: usize,
    /// Number of heads per layer (`16`).
    pub num_heads: usize,
    /// Head dimension (`128`).
    pub head_dim: usize,
    /// Symmetric `fp8_e4m3` quantized state elements (`4,718,592 B` for 18 layers).
    pub fp8_data: Vec<u8>,
    /// Per-head `f32` dequantization scale (`18 * 16 = 288` floats = `1,152 B`).
    pub head_scales: Vec<f32>,
}

/// Type alias for a Warm `Fp8E4m3Anchor` KDA state checkpoint (`L103.G.1`).
pub type Fp8E4m3Anchor = KdaFp8AnchorCheckpoint;

impl KdaFp8AnchorCheckpoint {
    /// Quantize a single layer's `f32` or `bf16` recurrent state slice into a 1-layer `Fp8E4m3Anchor` (`262,208 B`).
    #[must_use]
    pub fn from_bf16_layer(state_bf16: &[half::bf16], num_heads: usize, head_dim: usize) -> Self {
        let head_elems = (head_dim * head_dim).max(1);
        let mut fp8_data = Vec::with_capacity(state_bf16.len());
        let mut head_scales = Vec::with_capacity(num_heads.max(1));

        for head_chunk in state_bf16.chunks(head_elems) {
            let mut max_abs = 0.0_f32;
            for &val in head_chunk {
                let abs_v = val.to_f32().abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }
            let scale = (max_abs / flm_quant::FP8_E4M3_MAX_FINITE).max(1e-12_f32);
            let inv_scale = 1.0_f32 / scale;
            head_scales.push(scale);
            for &val in head_chunk {
                fp8_data.push(flm_quant::f32_to_fp8_e4m3(val.to_f32() * inv_scale));
            }
        }

        Self {
            num_layers: 1,
            num_heads,
            head_dim,
            fp8_data,
            head_scales,
        }
    }

    /// Dequantize this `Fp8E4m3Anchor` directly to `f32` recurrent state elements.
    #[must_use]
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let head_elems = (self.head_dim * self.head_dim).max(1);
        let mut out = Vec::with_capacity(self.fp8_data.len());
        for (head_bytes, &scale) in self
            .fp8_data
            .chunks(head_elems)
            .zip(self.head_scales.iter())
        {
            for &b in head_bytes {
                out.push(flm_quant::fp8_e4m3_to_f32(b) * scale);
            }
        }
        out
    }

    /// Total memory footprint of the Warm `Fp8E4m3Anchor` checkpoint in bytes (`4,719,744 B` for 18 layers).
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        self.fp8_data.len() + self.head_scales.len() * 4
    }

    /// Restore this Warm `Fp8E4m3Anchor` checkpoint into a Hot [`KdaBf16HotState`].
    #[must_use]
    pub fn restore_to_bf16_hot(&self) -> KdaBf16HotState {
        let head_elems = self.head_dim * self.head_dim;
        let mut state_bf16 = Vec::with_capacity(self.fp8_data.len());

        for (head_bytes, &scale) in self
            .fp8_data
            .chunks_exact(head_elems)
            .zip(self.head_scales.iter())
        {
            for &b in head_bytes {
                let val = flm_quant::fp8_e4m3_to_f32(b) * scale;
                state_bf16.push(flm_quant::f32_to_bf16_bits(val));
            }
        }

        KdaBf16HotState {
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            state_bf16,
        }
    }
}
