//! Optional GPU attachment helpers for [`PocketTtsModel`] (enabled by feature `gpu`).

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::ComputeDevice;

use super::PocketTtsModel;
use crate::gpu::GpuSeanetDecoder;

impl PocketTtsModel {
    /// Uploads persistent `Mimi` `SEANet` convolutional weights onto `device` so subsequent
    /// [`Self::synthesize`] calls run the 11-pass waveform decoder on the GPU.
    ///
    /// # Errors
    /// Returns [`Error`] if shader compilation, GPU buffer upload, or lock acquisition fails.
    pub fn attach_gpu_device(&self, device: Arc<dyn ComputeDevice>) -> Result<()> {
        let gpu_decoder = Arc::new(GpuSeanetDecoder::new(device, &self.mimi_decoder)?);
        let mut guard = self.gpu_seanet.write().map_err(|err| {
            Error::Compute(format!("PocketTtsModel gpu_seanet lock poisoned: {err}"))
        })?;
        *guard = Some(gpu_decoder);
        drop(guard);
        Ok(())
    }

    /// Initializes the default cross-platform `wgpu` [`ComputeDevice`] (Vulkan, Metal, or DX12)
    /// and attaches it to this [`PocketTtsModel`].
    ///
    /// # Errors
    /// Returns [`Error`] if no compatible `wgpu` adapter is available or weight upload fails.
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    pub fn attach_default_wgpu_device(&self) -> Result<()> {
        let device = crate::gpu::create_default_wgpu_device()?;
        self.attach_gpu_device(device)
    }

    /// Detaches any GPU `SEANet` decoder, returning [`Self::synthesize`] to CPU SIMD execution.
    pub fn clear_gpu_device(&self) {
        match self.gpu_seanet.write() {
            Ok(mut guard) => *guard = None,
            Err(err) => {
                tracing::warn!(error = %err, "PocketTtsModel gpu_seanet write lock poisoned");
            }
        }
    }

    /// Returns `true` when a persistent GPU `SEANet` decoder is attached to this model.
    #[must_use]
    pub fn has_gpu_device(&self) -> bool {
        match self.gpu_seanet.read() {
            Ok(guard) => guard.is_some(),
            Err(err) => {
                tracing::warn!(error = %err, "PocketTtsModel gpu_seanet read lock poisoned");
                false
            }
        }
    }

    #[must_use]
    pub(super) fn decode_latents_with_optional_gpu(
        &self,
        latents: &[f32],
        n_frames: usize,
    ) -> Vec<f32> {
        let gpu_opt = match self.gpu_seanet.read() {
            Ok(guard) => guard.clone(),
            Err(err) => {
                tracing::warn!(error = %err, "PocketTtsModel gpu_seanet read lock poisoned");
                None
            }
        };
        if let Some(gpu) = gpu_opt {
            match self
                .mimi_decoder
                .decode_latents_with_gpu(latents, n_frames, &gpu)
            {
                Ok(pcm) => return pcm,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "GPU SEANet waveform decode failed; falling back to CPU SIMD"
                    );
                }
            }
        }
        self.mimi_decoder.decode_latents(latents, n_frames)
    }
}
