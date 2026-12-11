//! Strongly-typed decode state machine step enum.

use flm_common::{LayerIdx, TokenId};

/// One step of decode. The loop body is platform-independent; only the waiting is not.
///
/// Contains exactly two suspension points:
/// 1. [`DecodeStep::AwaitRouting`]: Awaiting routing indices readback for `MoE` expert prefetch.
/// 2. [`DecodeStep::AwaitToken`]: Awaiting logits / argmax token readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeStep {
    /// Ready to record layer dispatches for layer `LayerIdx`.
    Record(LayerIdx),
    /// Router kernel submitted; awaiting device-to-host readback of routing top-k indices.
    AwaitRouting(LayerIdx),
    /// Forward graph / head dispatches submitted; awaiting device-to-host readback of token logits.
    AwaitToken,
    /// Single-token decode pass completed with token id.
    Done(TokenId),
}

/// Strongly-typed mutable view of a token vocabulary logits buffer (`AGENTS.md` Golden Rule #7).
#[derive(Debug)]
pub struct LogitsMut<'a>(&'a mut [f32]);

impl<'a> LogitsMut<'a> {
    /// Wrap a mutable slice of vocabulary logits.
    #[must_use]
    pub const fn new(slice: &'a mut [f32]) -> Self {
        Self(slice)
    }

    /// Vocabulary capacity (number of token logit slots) in this buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the logits buffer has zero length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Shared view of the underlying `f32` slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f32] {
        self.0
    }

    /// Mutable view of the underlying `f32` slice.
    pub const fn as_mut_slice(&mut self) -> &mut [f32] {
        self.0
    }

    /// Read the logit value for a specific [`TokenId`], if in bounds.
    #[must_use]
    pub fn get(&self, token: TokenId) -> Option<f32> {
        self.0.get(token.get() as usize).copied()
    }

    /// Mutable reference to the logit slot for a specific [`TokenId`], if in bounds.
    pub fn get_mut(&mut self, token: TokenId) -> Option<&mut f32> {
        self.0.get_mut(token.get() as usize)
    }
}

impl<'a> From<&'a mut [f32]> for LogitsMut<'a> {
    fn from(slice: &'a mut [f32]) -> Self {
        Self::new(slice)
    }
}

/// Output destination and execution mode for a single token step (`AGENTS.md` Golden Rule #7).
#[derive(Debug)]
pub enum StepOutput<'a> {
    /// Full decode or final prefill step: computes LM head, reads back logits into buffer,
    /// checks hidden states, and stages prerouter predictions for the next token.
    Logits(LogitsMut<'a>),
    /// Intermediate prefill step: updates KV caches and recurrent state without computing
    /// LM head logits or staging prerouter predictions.
    PrefillIntermediate,
}

impl<'a> StepOutput<'a> {
    /// Construct a [`Self::Logits`] step output from a mutable slice.
    #[must_use]
    pub const fn from_slice(slice: &'a mut [f32]) -> Self {
        Self::Logits(LogitsMut::new(slice))
    }

    /// Returns `true` if this step is an intermediate prefill step that does not produce logits.
    #[must_use]
    pub const fn is_prefill_intermediate(&self) -> bool {
        matches!(self, Self::PrefillIntermediate)
    }

    /// Returns a mutable reference to the output logits slice if in [`Self::Logits`] mode.
    pub const fn logits_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::Logits(logits) => Some(logits.as_mut_slice()),
            Self::PrefillIntermediate => None,
        }
    }

    /// Returns a shared reference to the output logits slice if in [`Self::Logits`] mode.
    #[must_use]
    pub const fn logits(&self) -> Option<&[f32]> {
        match self {
            Self::Logits(logits) => Some(logits.as_slice()),
            Self::PrefillIntermediate => None,
        }
    }
}

/// Execution stage in a layer-partitioned multi-device forward schedule
/// (`docs/design/llama_cpp_parity.md` §2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Stage {
    /// Execute token embedding lookup on `device`.
    Embed {
        /// Device index hosting the embedding table.
        device: usize,
    },
    /// Execute contiguous transformer layers `[start, end)` on `device`.
    LayerRange {
        /// Inclusive starting layer index.
        start: usize,
        /// Exclusive ending layer index.
        end: usize,
        /// Device index executing this layer range.
        device: usize,
    },
    /// Synchronize producer fence on `from` and transfer the `hidden_size * M * 4`-byte residual
    /// activation buffer to `to`.
    DeviceHop {
        /// Producer device index.
        from: usize,
        /// Consumer device index.
        to: usize,
        /// Activation payload size in bytes (`hidden_size * M * 4`).
        bytes: usize,
    },
    /// Execute final `RMSNorm` and `lm_head` projection on `device`.
    Head {
        /// Device index hosting the output head.
        device: usize,
    },
}

/// Builds the ordered sequence of [`Stage`]s (including [`Stage::DeviceHop`] boundaries) for a
/// [`crate::device::DevicePlacementPlan`].
#[must_use]
pub fn build_placement_stages(
    plan: &crate::device::DevicePlacementPlan,
    hidden_size: usize,
    batch_tokens: usize,
) -> Vec<Stage> {
    let hop_bytes = hidden_size
        .saturating_mul(batch_tokens.max(1))
        .saturating_mul(size_of::<f32>());
    let mut stages = Vec::with_capacity(plan.ranges.len().saturating_mul(2).saturating_add(2));
    let mut cur_device = plan.embed_device;
    stages.push(Stage::Embed { device: cur_device });

    for range in &plan.ranges {
        if range.is_empty() {
            continue;
        }
        if cur_device != range.device {
            stages.push(Stage::DeviceHop {
                from: cur_device,
                to: range.device,
                bytes: hop_bytes,
            });
            cur_device = range.device;
        }
        stages.push(Stage::LayerRange {
            start: range.start,
            end: range.end,
            device: range.device,
        });
    }

    if cur_device != plan.head_device {
        stages.push(Stage::DeviceHop {
            from: cur_device,
            to: plan.head_device,
            bytes: hop_bytes,
        });
    }
    stages.push(Stage::Head {
        device: plan.head_device,
    });
    stages
}

/// Executes a [`Stage::DeviceHop`] activation buffer copy of `bytes` from `src_buf` on device
/// `from` to `dst_buf` on device `to`.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if buffer bounds are exceeded or device read/write fails.
pub fn execute_device_hop_buffer(
    src_buf: &dyn gpu_compute::buffer::DeviceBuffer,
    dst_buf: &dyn gpu_compute::buffer::DeviceBuffer,
    bytes: usize,
) -> flm_common::Result<usize> {
    let bytes_u64 = u64::try_from(bytes)
        .map_err(|e| flm_common::Error::InvalidShape(format!("bytes overflow: {e}")))?;
    if bytes_u64 > src_buf.size_bytes() || bytes_u64 > dst_buf.size_bytes() {
        return Err(flm_common::Error::InvalidShape(format!(
            "execute_device_hop_buffer: transfer size {bytes} exceeds src ({}) or dst ({})",
            src_buf.size_bytes(),
            dst_buf.size_bytes()
        )));
    }
    let mut host_stage = vec![0u8; bytes];
    src_buf
        .read_bytes(0, &mut host_stage)
        .map_err(|e| flm_common::Error::Compute(format!("DeviceHop read_bytes failed: {e}")))?;
    dst_buf
        .write_bytes(0, &host_stage)
        .map_err(|e| flm_common::Error::Compute(format!("DeviceHop write_bytes failed: {e}")))?;
    Ok(bytes)
}
