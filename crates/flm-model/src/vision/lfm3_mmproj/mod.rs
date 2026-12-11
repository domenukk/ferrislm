//! Authentic `LFM3-Omni` dual Vision (`lfm3vl`) + Audio (`lfm3a`) GGUF `mmproj` encoders
//! matching `llama.cpp/tools/mtmd/models/lfm3vl.cpp` and `lfm3a.cpp`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod vision;

pub use audio::{
    LFM3_AUDIO_DEFAULT_EPS, LFM3_AUDIO_DEFAULT_MEL_BINS, LFM3_AUDIO_DEFAULT_ROPE_THETA,
    LFM3_AUDIO_DEFAULT_WINDOW, LFM3_AUDIO_HOP_LEN, LFM3_AUDIO_N_FFT, LFM3_AUDIO_SAMPLE_RATE_HZ,
    LFM3_AUDIO_WIN_LEN, Lfm3AudioConfig, Lfm3AudioEncoder, Lfm3AudioLayer, Lfm3AudioOperator,
    Lfm3EncodedAudio, load_lfm3_audio_from_gguf,
};
use flm_common::Result;
pub use vision::{
    LFM3_VISION_DEFAULT_EPS, LFM3_VISION_DEFAULT_IMAGE_MEAN, LFM3_VISION_DEFAULT_IMAGE_STD,
    LFM3_VISION_DEFAULT_ROPE_THETA, LFM3_VISION_PROJECTOR_LN_EPS, Lfm3EncodedImage,
    Lfm3VlVisionConfig, Lfm3VlVisionEncoder, Lfm3VlVisionLayer, Lfm3VlVisionOperator,
    load_lfm3_vision_from_gguf,
};

use super::native_ops::{linear_rows_simd, silu_f32};
use crate::modules::Linear;

/// Shared SwiGLU FFN block used by both `Lfm3VlVisionEncoder` and `Lfm3AudioEncoder`.
#[derive(Debug, Clone)]
pub struct Lfm3SwiGluMlp {
    /// Gate projection `[d -> inter]` (no bias).
    pub gate: Linear,
    /// Up projection `[d -> inter]` (no bias).
    pub up: Linear,
    /// Down projection `[inter -> d]` (no bias).
    pub down: Linear,
}

impl Lfm3SwiGluMlp {
    /// Execute `down(silu(gate(x)) * up(x))` across `rows` tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] on dimension mismatch.
    pub fn forward_rows(
        &self,
        input: &[f32],
        rows: usize,
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        output: &mut [f32],
    ) -> Result<()> {
        linear_rows_simd(&self.gate, input, rows, gate_buf)?;
        linear_rows_simd(&self.up, input, rows, up_buf)?;
        for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
            *g = silu_f32(*g) * u;
        }
        linear_rows_simd(&self.down, gate_buf, rows, output)
    }
}
