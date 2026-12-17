//! On-Device Voice Dictation & Audio Frontend Mel Spectrogram Processing
//!
//! Provides [`AudioMelFrontend`] to convert PCM streams to log-Mel spectrograms
//! and [`AudioEncoderProjector`] to project acoustic frame groups into LLM token spaces (`L115.B.3`).

use thiserror::Error;

/// Minimum energy floor applied before taking `log10` of Mel filterbank sums.
pub const MIN_MEL_ENERGY: f32 = 1e-10;
/// Scale factor in the symmetric Hann window formula `0.5 * (1 - cos(...))`.
pub const HANN_SCALE: f32 = 0.5;
/// Full-circle radians constant `2 * pi` used by Hann window and DFT kernels.
pub const TWO_PI: f32 = 2.0 * std::f32::consts::PI;

/// Audio processing and projection error.
#[derive(Error, Debug)]
pub enum AudioError {
    /// Dimension mismatch for filterbanks or projection weights.
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        got: usize,
    },
    /// The number of frames is incompatible for projection.
    #[error("Invalid mel frame count for projector")]
    InvalidFrameCount,
    /// Invalid audio parameter (e.g., zero hop length, stride, or window size).
    #[error("Invalid audio frontend or projector parameter")]
    InvalidParameter,
    /// A dimension or index exceeded the exact integer representation bound of `f32`.
    #[error("Audio dimension or index exceeds maximum supported u16 range")]
    NumericOverflow,
    /// A slice index or subslice range fell outside buffer bounds.
    #[error("Audio buffer slice out of bounds")]
    BufferOutOfBounds,
    /// GPU compute kernel dispatch or device buffer transfer failure.
    #[error("Audio GPU compute error: {0}")]
    Compute(String),
    /// A required audio codec Cargo feature (such as `media`) was disabled at compile time.
    #[error("Audio feature disabled: {0}")]
    FeatureDisabled(&'static str),
}

/// Converts a `usize` count or index to `f32` losslessly via `u16`.
///
/// # Errors
/// Returns [`AudioError::NumericOverflow`] if `v` exceeds `u16::MAX`.
pub fn usize_to_f32(v: usize) -> Result<f32, AudioError> {
    u16::try_from(v).map(f32::from).map_err(|err| {
        tracing::debug!(value = v, error = %err, "usize_to_f32 overflowed u16");
        AudioError::NumericOverflow
    })
}

/// Converts a `usize` dimension to `u32` for GPU kernel dispatch parameters.
///
/// # Errors
/// Returns [`AudioError::NumericOverflow`] if `v` exceeds `u32::MAX`.
pub fn dim_u32_audio(v: usize) -> Result<u32, AudioError> {
    u32::try_from(v).map_err(|_err| AudioError::NumericOverflow)
}

/// Converts PCM audio into log-Mel spectrogram frames.
#[derive(Debug, Clone)]
pub struct AudioMelFrontend {
    /// Number of Mel bins.
    pub n_mels: usize,
    /// Hop length (stride between frames) in samples.
    pub hop_length: usize,
    /// Window size in samples.
    pub window_size: usize,
    /// FFT size.
    pub n_fft: usize,
    /// Pre-computed Hann window.
    pub window: Vec<f32>,
    /// Mel filterbank matrix of shape `[n_mels, n_fft / 2 + 1]`.
    pub mel_filters: Vec<f32>,
}

impl AudioMelFrontend {
    /// Constructs a new `AudioMelFrontend` and generates the Hann window.
    ///
    /// # Errors
    /// Returns `AudioError` if filter dimensions mismatch or window size overflows `u16`.
    pub fn new(
        n_mels: usize,
        hop_length: usize,
        window_size: usize,
        n_fft: usize,
        mel_filters: Vec<f32>,
    ) -> Result<Self, AudioError> {
        if [hop_length, window_size, n_fft].contains(&0) {
            return Err(AudioError::InvalidParameter);
        }
        let expected_filter_len = n_mels * ((n_fft >> 1) + 1);
        if mel_filters.len() != expected_filter_len {
            return Err(AudioError::DimensionMismatch {
                expected: expected_filter_len,
                got: mel_filters.len(),
            });
        }
        let mut window = vec![0.0f32; window_size];
        let denom = usize_to_f32(window_size.saturating_sub(1))?.max(1.0);
        for (i, w) in window.iter_mut().enumerate() {
            *w = HANN_SCALE * (1.0 - (TWO_PI * usize_to_f32(i)? / denom).cos());
        }
        Ok(Self {
            n_mels,
            hop_length,
            window_size,
            n_fft,
            window,
            mel_filters,
        })
    }

    /// Process PCM audio samples into a flat array of log-Mel spectrogram frames `[num_frames, n_mels]`.
    ///
    /// # Errors
    /// Returns `AudioError` if frame indexing or numeric conversions overflow.
    pub fn process(&self, pcm: &[f32]) -> Result<Vec<f32>, AudioError> {
        if pcm.len() < self.window_size {
            return Ok(Vec::new());
        }
        let num_frames = (pcm.len() - self.window_size)
            .checked_div(self.hop_length)
            .ok_or(AudioError::InvalidParameter)?
            + 1;
        let mut mel_spectrogram = vec![0.0f32; num_frames * self.n_mels];
        let n_freqs = (self.n_fft >> 1) + 1;
        let mut pwr = vec![0.0f32; n_freqs];
        let n_fft_f = usize_to_f32(self.n_fft)?;

        for i in 0..num_frames {
            let start = i * self.hop_length;
            let frame = pcm
                .get(start..start + self.window_size)
                .ok_or(AudioError::BufferOutOfBounds)?;
            let mut windowed = vec![0.0f32; self.n_fft];
            for (dst, (&s, &w)) in windowed.iter_mut().zip(frame.iter().zip(&self.window)) {
                *dst = s * w;
            }
            for (k, k_val) in pwr.iter_mut().enumerate().take(n_freqs) {
                let (mut real, mut imag) = (0.0f32, 0.0f32);
                let angle_mult = -TWO_PI * usize_to_f32(k)? / n_fft_f;
                for (n, &x) in windowed.iter().enumerate() {
                    let angle = angle_mult * usize_to_f32(n)?;
                    real += x * angle.cos();
                    imag += x * angle.sin();
                }
                *k_val = real.hypot(imag);
            }
            let out_frame = mel_spectrogram
                .get_mut(i * self.n_mels..(i + 1) * self.n_mels)
                .ok_or(AudioError::BufferOutOfBounds)?;
            for (m, out_val) in out_frame.iter_mut().enumerate().take(self.n_mels) {
                let flt = self
                    .mel_filters
                    .get(m * n_freqs..(m + 1) * n_freqs)
                    .ok_or(AudioError::BufferOutOfBounds)?;
                let sum = flm_ops::kernels::elementwise::vec_dot_f32_cpu(&pwr, flt);
                *out_val = sum.max(MIN_MEL_ENERGY).log10();
            }
        }
        Ok(mel_spectrogram)
    }

    /// Process PCM audio samples into log-Mel spectrogram frames `[num_frames, n_mels]` on the GPU
    /// via `registry.stft_mel` (`L115.B.3`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if parameter conversion or GPU kernel execution fails.
    pub fn process_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        pcm: &[f32],
    ) -> Result<Vec<f32>, AudioError> {
        if pcm.len() < self.window_size {
            return Ok(Vec::new());
        }
        if self.n_fft != flm_ops::kernels::stft_mel::STFT_MEL_N_FFT as usize {
            return self.process(pcm);
        }
        let num_frames = (pcm.len() - self.window_size)
            .checked_div(self.hop_length)
            .ok_or(AudioError::InvalidParameter)?
            + 1;
        let mut mel_spectrogram = vec![0.0f32; num_frames * self.n_mels];
        let params = flm_ops::kernels::stft_mel::StftMelParams {
            num_samples: dim_u32_audio(pcm.len())?,
            num_frames: dim_u32_audio(num_frames)?,
            n_fft: dim_u32_audio(self.n_fft)?,
            n_freqs: dim_u32_audio((self.n_fft >> 1) + 1)?,
            hop_length: dim_u32_audio(self.hop_length)?,
            window_size: dim_u32_audio(self.window_size)?,
            n_mels: dim_u32_audio(self.n_mels)?,
            pad: 0,
        };
        flm_ops::kernels::stft_mel_gpu_slice(
            &registry.device,
            registry.stft_mel.as_ref(),
            pcm,
            &self.mel_filters,
            &params,
            &mut mel_spectrogram,
        )
        .map_err(|_err| AudioError::InvalidParameter)?;
        Ok(mel_spectrogram)
    }
}

/// Projects downsampled acoustic frames into the LLM token embedding space (`L93.A.1`, `L115.B.3`).
#[derive(Debug, Clone)]
pub struct AudioEncoderProjector {
    /// Number of Mel bins per frame.
    pub n_mels: usize,
    /// Target hidden dimension size of the language model embeddings.
    pub hidden_size: usize,
    /// Number of consecutive Mel frames grouped into one token.
    pub kernel_size: usize,
    /// Stride shift between token groups.
    pub stride: usize,
    /// Linear projection weights of shape `[hidden_size, n_mels * kernel_size]`.
    pub weights: Vec<f32>,
    /// Optional linear projection bias of shape `[hidden_size]`.
    pub bias: Option<Vec<f32>>,
}

impl AudioEncoderProjector {
    /// Constructs a new `AudioEncoderProjector`.
    ///
    /// # Errors
    /// Returns `AudioError` if weights or bias dimensions do not match configuration.
    pub fn new(
        n_mels: usize,
        hidden_size: usize,
        kernel_size: usize,
        stride: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, AudioError> {
        if n_mels == 0 || stride == 0 {
            return Err(AudioError::InvalidParameter);
        }
        let expected_weights = hidden_size * n_mels * kernel_size;
        if weights.len() != expected_weights {
            return Err(AudioError::DimensionMismatch {
                expected: expected_weights,
                got: weights.len(),
            });
        }
        if let Some(ref b) = bias
            && b.len() != hidden_size
        {
            return Err(AudioError::DimensionMismatch {
                expected: hidden_size,
                got: b.len(),
            });
        }
        Ok(Self {
            n_mels,
            hidden_size,
            kernel_size,
            stride,
            weights,
            bias,
        })
    }

    /// Projects incoming mel frames `[num_frames, n_mels]` into `[num_audio_tokens, hidden_size]`.
    ///
    /// # Errors
    /// Returns `AudioError` if slice bounds are invalid.
    pub fn project(&self, mel_frames: &[f32]) -> Result<Vec<f32>, AudioError> {
        let total_frames = mel_frames
            .len()
            .checked_div(self.n_mels)
            .ok_or(AudioError::InvalidParameter)?;
        if total_frames < self.kernel_size {
            return Ok(Vec::new());
        }
        let n_tokens = (total_frames - self.kernel_size)
            .checked_div(self.stride)
            .ok_or(AudioError::InvalidParameter)?
            + 1;
        let mut output = vec![0.0f32; n_tokens * self.hidden_size];
        let in_dim = self.n_mels * self.kernel_size;
        for t in 0..n_tokens {
            let c_start = t * self.stride * self.n_mels;
            let chunk = mel_frames
                .get(c_start..c_start + in_dim)
                .ok_or(AudioError::BufferOutOfBounds)?;
            let out_ptr = output
                .get_mut(t * self.hidden_size..(t + 1) * self.hidden_size)
                .ok_or(AudioError::BufferOutOfBounds)?;
            for (h, dist) in out_ptr.iter_mut().enumerate() {
                let w_row = self
                    .weights
                    .get(h * in_dim..(h + 1) * in_dim)
                    .ok_or(AudioError::BufferOutOfBounds)?;
                let mut sum = flm_ops::kernels::elementwise::vec_dot_f32_cpu(w_row, chunk);
                if let Some(ref b) = self.bias {
                    sum += *b.get(h).ok_or(AudioError::BufferOutOfBounds)?;
                }
                *dist = sum;
            }
        }
        Ok(output)
    }
}
