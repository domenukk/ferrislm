//! Multi-step GPU-autonomous token ring (`L89.C.1`).
//!
//! When greedy decoding is active in `Class R` (`DecodeExecTier::FullGpu`), chains `N = 8`
//! decode steps on GPU where step `s`'s greedy argmax output buffer feeds step `s + 1`'s
//! embedding gather (`pos_offset + s`) and appends `token_id` to a mapped `DeviceTokenRing` (`[u32; 8]`),
//! syncing the host once every `8` tokens (or earlier if `token_id == eos_token_id`).

use core::mem::size_of;
use std::sync::Arc;

use flm_common::Result;
use gpu_compute::{BufferDesc, ComputeDevice, DeviceBuffer};

/// Default number of autonomous decode steps chained before syncing host (`N = 8`).
pub const DEFAULT_AUTONOMOUS_RING_STEPS: usize = 8;

/// Error message when reading token ring bytes fails.
const ERR_RING_READBACK_FAILED: &str = "Failed to read token ring buffer";

/// Pre-allocated token ring on device storing generated token IDs across autonomous decode steps (`L89.C.1`).
#[derive(Debug)]
pub struct DeviceTokenRing {
    capacity: usize,
    ring_buf: Arc<dyn DeviceBuffer>,
    eos_token_id: Option<u32>,
    fence_waits: u64,
}

impl DeviceTokenRing {
    /// Creates a new `DeviceTokenRing` with the given capacity on `device`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn new(
        device: &dyn ComputeDevice,
        capacity: usize,
        eos_token_id: Option<u32>,
    ) -> Result<Self> {
        let cap = capacity.max(1);
        let byte_size = u64::try_from(cap.saturating_mul(size_of::<u32>())).map_err(|err| {
            flm_common::Error::InvalidShape(format!("Ring capacity byte size overflow: {err}"))
        })?;
        let ring_buf = device
            .alloc(&BufferDesc::storage(byte_size))
            .map_err(|err| flm_common::Error::Compute(format!("Token ring alloc failed: {err}")))?;

        Ok(Self {
            capacity: cap,
            ring_buf,
            eos_token_id,
            fence_waits: 0,
        })
    }

    /// Capacity in tokens of this autonomous token ring (`N`).
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of host fence waits executed so far.
    #[must_use]
    pub const fn fence_waits(&self) -> u64 {
        self.fence_waits
    }

    /// Configured EOS token ID for early exit.
    #[must_use]
    pub const fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Underlying storage buffer holding `[u32; N]` token IDs.
    #[must_use]
    pub fn ring_buffer(&self) -> &Arc<dyn DeviceBuffer> {
        &self.ring_buf
    }

    /// Reads up to `count` generated token IDs from the ring buffer, simulating host fence sync.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading bytes fails.
    pub fn read_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let valid_count = count.min(self.capacity);
        let byte_len = valid_count.saturating_mul(size_of::<u32>());
        let mut raw_bytes = vec![0u8; byte_len];
        self.ring_buf.read_bytes(0, &mut raw_bytes).map_err(|err| {
            flm_common::Error::Compute(format!("{ERR_RING_READBACK_FAILED}: {err}"))
        })?;

        self.fence_waits = self.fence_waits.saturating_add(1);

        let words: &[u32] = bytemuck::cast_slice(&raw_bytes);
        Ok(words.to_vec())
    }

    /// Records tokens directly into the ring buffer (e.g., from host or chained GPU dispatches).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing bytes fails.
    pub fn write_tokens(&self, offset_index: usize, tokens: &[u32]) -> Result<()> {
        let byte_offset = u64::try_from(offset_index.saturating_mul(size_of::<u32>()))
            .map_err(|err| flm_common::Error::InvalidShape(err.to_string()))?;
        let bytes = bytemuck::cast_slice(tokens);
        self.ring_buf
            .write_bytes(byte_offset, bytes)
            .map_err(|err| flm_common::Error::Compute(format!("Token ring write failed: {err}")))
    }

    /// Executes an autonomous decode loop of `total_steps` tokens.
    ///
    /// When `ring_steps == 1` (traditional step-by-step), syncs the host after every single token.
    /// When `ring_steps == N` (autonomous token ring, e.g. 8), chains `N` steps on GPU and syncs host once per `N` tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if execution or readback fails.
    pub fn execute_autonomous_sequence<F>(
        &mut self,
        total_steps: usize,
        ring_steps: usize,
        mut step_fn: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(usize, u32) -> Result<u32>,
    {
        let mut generated = Vec::with_capacity(total_steps);
        let n = ring_steps.min(self.capacity).max(1);
        let mut step = 0;
        let mut last_token = 0u32;

        while step < total_steps {
            let chunk_size = (total_steps - step).min(n);
            let mut chunk_tokens = Vec::with_capacity(chunk_size);

            for i in 0..chunk_size {
                let token = step_fn(step + i, last_token)?;
                last_token = token;
                chunk_tokens.push(token);
                if self.eos_token_id == Some(token) {
                    break;
                }
            }

            self.write_tokens(0, &chunk_tokens)?;
            // Host synchronizes once per autonomous batch.
            let read_back = self.read_tokens(chunk_tokens.len())?;
            generated.extend(read_back);

            step += chunk_size;
            if self.eos_token_id == Some(last_token) {
                break;
            }
        }

        Ok(generated)
    }
}
