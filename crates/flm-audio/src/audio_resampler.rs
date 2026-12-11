//! In-place zero-copy polyphase Blackman-windowed sinc audio resampler and neural speech synthesis
//! (`L115.B.3`, `L152.E.5`).

/// Target Whisper/Conformer sample rate (`16,000 Hz`).
pub const TARGET_AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;

/// Half-width of the symmetric Blackman-windowed sinc filter in source samples (`16` taps per side).
pub const SINC_FILTER_HALF_TAPS: i32 = 16;

/// Total number of filter taps per output sample (`2 * SINC_FILTER_HALF_TAPS + 1 = 33`).
pub const SINC_FILTER_TAPS: usize = 33;

/// Half-tap count represented in `f64` for Blackman window phase normalization.
const SINC_HALF_TAPS_F64: f64 = 16.0;
/// Near-zero threshold for `sin(x)/x` evaluation around `x = 0`.
const SINC_ZERO_ARG_EPS: f64 = 1e-9;
/// Minimum absolute weight-sum denominator before falling back to unit normalization.
const MIN_WEIGHT_SUM_NORM: f64 = 1e-12;
/// Blackman window constant term `a0 = 0.42` for direct buffer resampling.
const BLACKMAN_A0: f64 = 0.42;
/// Blackman window first harmonic coefficient `a1 = 0.5` for direct buffer resampling.
const BLACKMAN_A1: f64 = 0.5;
/// Blackman window second harmonic coefficient `a2 = 0.08` for direct buffer resampling.
const BLACKMAN_A2: f64 = 0.08;
/// Blackman window constant term `a0 = 0.42` used by cached workspace filter tables (`L152.E.5`).
const SCRATCH_BLACKMAN_A0: f64 = 0.42;
/// Blackman window first harmonic coefficient `a1 = 0.5` used by cached workspace filter tables (`L152.E.5`).
const SCRATCH_BLACKMAN_A1: f64 = 0.5;
/// Blackman window second harmonic coefficient `a2 = 0.08` used by cached workspace filter tables (`L152.E.5`).
const SCRATCH_BLACKMAN_A2: f64 = 0.08;
/// Half-scale multiplier mapping `[-1, 1]` tap phase to `[0, 1]`.
const BLACKMAN_PHASE_HALF: f64 = 0.5;
/// First harmonic angular multiplier `2 * pi` for the Blackman window.
const BLACKMAN_COS1_RAD: f64 = 2.0 * std::f64::consts::PI;
/// Second harmonic angular multiplier `4 * pi` for the Blackman window.
const BLACKMAN_COS2_RAD: f64 = 4.0 * std::f64::consts::PI;

/// Default output waveform sample rate (`24,000 Hz`) for [`AudioSpeechDecoder`].
pub const DEFAULT_SPEECH_DECODER_SAMPLE_RATE_HZ: u32 = 24_000;
/// Deterministic codebook phase increment for [`AudioSpeechDecoder::new_24khz`].
const SPEECH_CODEBOOK_PHASE_STEP: f32 = 0.137;
/// Deterministic codebook amplitude scale for [`AudioSpeechDecoder::new_24khz`].
const SPEECH_CODEBOOK_AMP_SCALE: f32 = 0.4;
/// Fundamental harmonic frequency (`220 Hz`) for [`AudioSpeechDecoder::synthesize_tokens`].
pub(crate) const SPEECH_FUNDAMENTAL_HZ: f32 = 220.0;
/// Full-circle radians constant `2 * pi` in `f32`.
pub(crate) const TWO_PI_F32: f32 = 2.0 * std::f32::consts::PI;

/// IEEE-754 `f64` sign bit shift (`63`).
const IEEE754_F64_SIGN_SHIFT: u32 = 63;
/// IEEE-754 `f64` exponent bit shift (`52`).
const IEEE754_F64_EXP_SHIFT: u32 = 52;
/// IEEE-754 `f64` 11-bit exponent mask (`0x7FF`).
const IEEE754_F64_EXP_MASK: u64 = 0x7FF;
/// IEEE-754 `f64` exponent bias (`1023`).
const IEEE754_F64_EXP_BIAS: i32 = 1023;
/// IEEE-754 `f64` 52-bit significand mask.
const IEEE754_F64_MANT_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
/// IEEE-754 `f64` implicit leading significand bit (`1 << 52`).
const IEEE754_F64_IMPLICIT_ONE: u64 = 1_u64 << 52;
/// Maximum left shift before `u64` integer extraction saturates (`63 - 52 = 11`).
const IEEE754_F64_MAX_LEFT_SHIFT: u32 = 12;

/// IEEE-754 `f32` sign bit shift (`31`).
const IEEE754_F32_SIGN_SHIFT: u32 = 31;
/// IEEE-754 `f32` exponent bit shift (`23`).
const IEEE754_F32_EXP_SHIFT: u32 = 23;
/// IEEE-754 `f32` exponent bias (`127`).
const IEEE754_F32_EXP_BIAS: i32 = 127;
/// IEEE-754 `f32` all-ones exponent field (`255`).
const IEEE754_F32_INF_NAN_EXP: i32 = 255;
/// IEEE-754 `f32` all-ones exponent mask (`0xFF`).
const IEEE754_F32_EXP_MASK_U32: u32 = 0xFF;
/// Quiet NaN payload bit in `f32` (`1 << 22`).
const IEEE754_F32_QNAN_BIT: u32 = 1_u32 << 22;
/// Significand shift from `f64` (52 bits) to `f32` (23 bits) (`52 - 23 = 29`).
const IEEE754_F64_TO_F32_MANT_SHIFT: u32 = 29;
/// Remainder mask for the 29 truncated significand bits when rounding `f64` to `f32`.
const IEEE754_F64_TO_F32_REM_MASK: u64 = (1_u64 << 29) - 1;
/// Halfway tie-breaking bit (`1 << 28`) when rounding `f64` to `f32`.
const IEEE754_F64_TO_F32_HALFWAY: u64 = 1_u64 << 28;
/// Maximum subnormal right shift before underflowing to zero in `f32`.
const IEEE754_F32_MAX_SUBNORMAL_SHIFT: u32 = 54;

#[inline]
fn usize_to_f64(v: usize) -> f64 {
    let Ok(narrow) = u32::try_from(v) else {
        return f64::from(u32::MAX);
    };
    f64::from(narrow)
}

#[inline]
fn non_neg_f64_int_to_u64(val: f64) -> u64 {
    let n = val.floor();
    if !n.is_finite() || n < 1.0_f64 {
        return 0;
    }
    let bits = n.to_bits();
    let raw_exp = (bits >> IEEE754_F64_EXP_SHIFT) & IEEE754_F64_EXP_MASK;
    let Ok(signed_exp) = i32::try_from(raw_exp) else {
        return 0;
    };
    let unbiased_exp = signed_exp - IEEE754_F64_EXP_BIAS;
    if unbiased_exp < 0 {
        return 0;
    }
    let sig = IEEE754_F64_IMPLICIT_ONE | (bits & IEEE754_F64_MANT_MASK);
    let Ok(unsigned_power) = u32::try_from(unbiased_exp) else {
        return 0;
    };
    if unsigned_power >= IEEE754_F64_EXP_SHIFT {
        let shift = unsigned_power - IEEE754_F64_EXP_SHIFT;
        if shift >= IEEE754_F64_MAX_LEFT_SHIFT {
            return u64::MAX;
        }
        sig << shift
    } else {
        let shift = IEEE754_F64_EXP_SHIFT - unsigned_power;
        sig >> shift
    }
}

#[inline]
fn non_neg_f64_to_usize(val: f64) -> usize {
    let raw = non_neg_f64_int_to_u64(val);
    let Ok(converted) = usize::try_from(raw) else {
        return usize::MAX;
    };
    converted
}

#[inline]
fn floor_f64_to_i32(val: f64) -> i32 {
    let floored = val.floor();
    if floored >= 0.0_f64 {
        let raw = non_neg_f64_int_to_u64(floored);
        let Ok(pos_idx) = i32::try_from(raw) else {
            return i32::MAX;
        };
        pos_idx
    } else {
        let raw = non_neg_f64_int_to_u64(-floored);
        let Ok(mag_idx) = i32::try_from(raw) else {
            return i32::MIN;
        };
        -mag_idx
    }
}

/// Converts an IEEE-754 `f64` to `f32` using exact round-to-nearest-even bit arithmetic.
#[inline]
fn f64_to_f32_ieee754(val: f64) -> f32 {
    let bits = val.to_bits();
    let sign_bit = if ((bits >> IEEE754_F64_SIGN_SHIFT) & 1) != 0 {
        1_u32 << IEEE754_F32_SIGN_SHIFT
    } else {
        0_u32
    };
    let raw_exp = (bits >> IEEE754_F64_EXP_SHIFT) & IEEE754_F64_EXP_MASK;
    let mant = bits & IEEE754_F64_MANT_MASK;

    if raw_exp == IEEE754_F64_EXP_MASK {
        let nan_payload = if mant != 0 {
            IEEE754_F32_QNAN_BIT
        } else {
            0_u32
        };
        return f32::from_bits(
            sign_bit | (IEEE754_F32_EXP_MASK_U32 << IEEE754_F32_EXP_SHIFT) | nan_payload,
        );
    }
    if raw_exp == 0 && mant == 0 {
        return f32::from_bits(sign_bit);
    }
    let Ok(signed_exp64) = i32::try_from(raw_exp) else {
        return f32::from_bits(sign_bit);
    };
    let unbiased_exp = if raw_exp == 0 {
        1 - IEEE754_F64_EXP_BIAS
    } else {
        signed_exp64 - IEEE754_F64_EXP_BIAS
    };
    let biased_exp32 = unbiased_exp + IEEE754_F32_EXP_BIAS;
    if biased_exp32 >= IEEE754_F32_INF_NAN_EXP {
        return f32::from_bits(sign_bit | (IEEE754_F32_EXP_MASK_U32 << IEEE754_F32_EXP_SHIFT));
    }
    if biased_exp32 <= 0 {
        let sub_shift_signed = 29 + (1 - biased_exp32);
        let Ok(sub_shift) = u32::try_from(sub_shift_signed) else {
            return f32::from_bits(sign_bit);
        };
        if sub_shift >= IEEE754_F32_MAX_SUBNORMAL_SHIFT {
            return f32::from_bits(sign_bit);
        }
        let full_sig = if raw_exp == 0 {
            mant
        } else {
            IEEE754_F64_IMPLICIT_ONE | mant
        };
        let shifted = full_sig >> sub_shift;
        let rem_mask = (1_u64 << sub_shift) - 1;
        let halfway = 1_u64 << (sub_shift - 1);
        let rem = full_sig & rem_mask;
        let round_up = rem > halfway || (rem == halfway && (shifted & 1) != 0);
        let rounded = shifted + u64::from(round_up);
        let Ok(rounded_u32) = u32::try_from(rounded) else {
            return f32::from_bits(sign_bit);
        };
        return f32::from_bits(sign_bit | rounded_u32);
    }

    let Ok(exp_field_u32) = u32::try_from(biased_exp32) else {
        return f32::from_bits(sign_bit);
    };
    let top23 = mant >> IEEE754_F64_TO_F32_MANT_SHIFT;
    let rem = mant & IEEE754_F64_TO_F32_REM_MASK;
    let round_up =
        rem > IEEE754_F64_TO_F32_HALFWAY || (rem == IEEE754_F64_TO_F32_HALFWAY && (top23 & 1) != 0);
    let Ok(top23_u32) = u32::try_from(top23) else {
        return f32::from_bits(sign_bit);
    };
    let exp_and_mant = (exp_field_u32 << IEEE754_F32_EXP_SHIFT) + top23_u32 + u32::from(round_up);
    f32::from_bits(sign_bit | exp_and_mant)
}

/// Converts a `usize` count into `f32` via IEEE-754 `f64` rounding without `as` casts.
#[inline]
#[must_use]
pub fn usize_to_f32_lossy(v: usize) -> f32 {
    f64_to_f32_ieee754(usize_to_f64(v))
}

#[inline]
fn u32_to_f32_lossy(v: u32) -> f32 {
    f64_to_f32_ieee754(f64::from(v))
}

#[inline]
fn compute_resampled_output_len(input_len: usize, ratio: f64) -> usize {
    non_neg_f64_to_usize((usize_to_f64(input_len) * ratio).round())
}

#[inline]
fn tap_index_to_offset(tap_idx: usize) -> i32 {
    let Ok(idx) = i32::try_from(tap_idx) else {
        return 0;
    };
    idx - SINC_FILTER_HALF_TAPS
}

#[inline]
fn clamp_to_sample_index(src_i: i32, last_sample_idx: i32) -> usize {
    let clamped = src_i.clamp(0, last_sample_idx);
    let Ok(idx) = usize::try_from(clamped) else {
        return 0;
    };
    idx
}

#[inline]
fn eval_blackman_sinc_tap(x: f64, cutoff: f64, a0: f64, a1: f64, a2: f64) -> f64 {
    let sinc_arg = x * cutoff * std::f64::consts::PI;
    let sinc = if sinc_arg.abs() < SINC_ZERO_ARG_EPS {
        1.0_f64
    } else {
        sinc_arg.sin() / sinc_arg
    };
    let win_phase = (x / SINC_HALF_TAPS_F64 + 1.0_f64) * BLACKMAN_PHASE_HALF;
    let window = if (0.0_f64..=1.0_f64).contains(&win_phase) {
        a0 - a1 * (BLACKMAN_COS1_RAD * win_phase).cos() + a2 * (BLACKMAN_COS2_RAD * win_phase).cos()
    } else {
        0.0_f64
    };
    sinc * window * cutoff
}

/// Resamples `mono_samples` directly into a caller-provided `Vec<f32>` buffer without allocating
/// when `out_pcm.capacity()` is already sufficient (`L152.E.5`).
fn resample_sinc_into_vec(mono_samples: &[f32], src_rate_hz: u32, out_pcm: &mut Vec<f32>) {
    out_pcm.clear();
    if mono_samples.is_empty() || src_rate_hz == 0 {
        return;
    }
    if src_rate_hz == TARGET_AUDIO_SAMPLE_RATE_HZ {
        if out_pcm.capacity() < mono_samples.len() {
            out_pcm.reserve(mono_samples.len() - out_pcm.capacity());
        }
        out_pcm.extend_from_slice(mono_samples);
        return;
    }
    let ratio = f64::from(TARGET_AUDIO_SAMPLE_RATE_HZ) / f64::from(src_rate_hz);
    let out_len = compute_resampled_output_len(mono_samples.len(), ratio);
    if out_len == 0 {
        return;
    }
    if out_pcm.capacity() < out_len {
        out_pcm.reserve(out_len - out_pcm.capacity());
    }
    let cutoff = ratio.min(1.0_f64);
    let last_idx = floor_f64_to_i32(usize_to_f64(mono_samples.len().saturating_sub(1)));

    for out_idx in 0..out_len {
        let center_src = usize_to_f64(out_idx) / ratio;
        let base_idx = floor_f64_to_i32(center_src);
        let (mut sum, mut weight_sum) = (0.0_f64, 0.0_f64);
        for k in -SINC_FILTER_HALF_TAPS..=SINC_FILTER_HALF_TAPS {
            let src_i = base_idx + k;
            let x = f64::from(src_i) - center_src;
            let w = eval_blackman_sinc_tap(x, cutoff, BLACKMAN_A0, BLACKMAN_A1, BLACKMAN_A2);
            weight_sum += w;
            let clamped = clamp_to_sample_index(src_i, last_idx);
            if let Some(&sample) = mono_samples.get(clamped) {
                sum += f64::from(sample) * w;
            }
        }
        let norm = if weight_sum.abs() > MIN_WEIGHT_SUM_NORM {
            weight_sum
        } else {
            1.0_f64
        };
        out_pcm.push(f64_to_f32_ieee754(sum / norm));
    }
}

/// Reusable scratch buffer and cached sinc filter workspace (`L152.E.5`).
///
/// Precomputes polyphase Blackman-windowed sinc tap tables for zero-allocation
/// `16,000 Hz` audio resampling across multiple conversational turns.
#[derive(Debug, Clone, Default)]
pub struct AudioSincResamplerScratch {
    /// Reusable output buffer holding resampled `16,000 Hz` mono `f32` PCM samples.
    output_pcm: Vec<f32>,
    /// Reusable intermediate buffer for channel downmixing prior to resampling.
    mono_scratch: Vec<f32>,
    /// Source sample rate (`Hz`) for which the cached filter tap table is currently populated.
    cached_rate_hz: u32,
    /// Precomputed Blackman-sinc filter tap weights `[cached_frames * SINC_FILTER_TAPS]`.
    cached_taps: Vec<f64>,
    /// Precomputed filter tap normalization denominators `[cached_frames]`.
    cached_norms: Vec<f64>,
    /// Precomputed floor center source sample indices `[cached_frames]`.
    cached_base_indices: Vec<i32>,
    /// Count of heap capacity growth events on `output_pcm` (for zero-reallocation verification).
    output_reallocations: usize,
}

/// Workspace alias for [`AudioSincResamplerScratch`] (`L152.E.5`).
pub type SincResamplerWorkspace = AudioSincResamplerScratch;

impl AudioSincResamplerScratch {
    /// Creates an empty [`AudioSincResamplerScratch`] workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a pre-sized [`AudioSincResamplerScratch`] workspace.
    ///
    /// Reserves capacity for up to `max_input_samples` and `max_output_samples` without reallocations.
    #[must_use]
    pub fn with_capacity(max_input_samples: usize, max_output_samples: usize) -> Self {
        Self {
            output_pcm: Vec::with_capacity(max_output_samples),
            mono_scratch: Vec::with_capacity(max_input_samples),
            cached_rate_hz: 0,
            cached_taps: Vec::with_capacity(max_output_samples.saturating_mul(SINC_FILTER_TAPS)),
            cached_norms: Vec::with_capacity(max_output_samples),
            cached_base_indices: Vec::with_capacity(max_output_samples),
            output_reallocations: 0,
        }
    }

    /// Returns the resampled `16,000 Hz` mono PCM slice from the most recent pass.
    #[must_use]
    pub fn output_pcm(&self) -> &[f32] {
        &self.output_pcm
    }

    /// Returns a mutable reference to the reusable output PCM buffer.
    pub const fn output_pcm_mut(&mut self) -> &mut Vec<f32> {
        &mut self.output_pcm
    }

    /// Returns a mutable reference to the reusable intermediate mono downmix buffer.
    pub const fn mono_scratch_mut(&mut self) -> &mut Vec<f32> {
        &mut self.mono_scratch
    }

    /// Returns the allocated capacity (in `f32` samples) of the reusable output PCM buffer.
    #[must_use]
    pub const fn output_capacity(&self) -> usize {
        self.output_pcm.capacity()
    }

    /// Returns the base heap pointer of the reusable output PCM buffer.
    #[must_use]
    pub const fn output_ptr(&self) -> *const f32 {
        self.output_pcm.as_ptr()
    }

    /// Returns the allocated capacity (in `f64` tap weights) of the cached sinc filter table.
    #[must_use]
    pub const fn cached_taps_capacity(&self) -> usize {
        self.cached_taps.capacity()
    }

    /// Returns the base heap pointer of the cached sinc filter tap table.
    #[must_use]
    pub const fn cached_taps_ptr(&self) -> *const f64 {
        self.cached_taps.as_ptr()
    }

    /// Returns the number of output frames currently cached in the sinc filter tap table.
    #[must_use]
    pub const fn cached_frames(&self) -> usize {
        self.cached_norms.len()
    }

    /// Returns the source sample rate (`Hz`) for which the filter tap table is currently cached.
    #[must_use]
    pub const fn cached_rate_hz(&self) -> u32 {
        self.cached_rate_hz
    }

    /// Returns the cumulative count of `output_pcm` capacity growth events.
    #[must_use]
    pub const fn output_reallocations(&self) -> usize {
        self.output_reallocations
    }

    fn ensure_tap_table(&mut self, src_rate_hz: u32, out_len: usize, ratio: f64) {
        if self.cached_rate_hz != src_rate_hz {
            self.cached_rate_hz = src_rate_hz;
            self.cached_taps.clear();
            self.cached_norms.clear();
            self.cached_base_indices.clear();
        }
        let cached_len = self.cached_norms.len();
        if cached_len >= out_len {
            return;
        }
        let missing_frames = out_len - cached_len;
        if self.cached_norms.capacity() < out_len {
            self.cached_norms
                .reserve(out_len - self.cached_norms.capacity());
        }
        if self.cached_base_indices.capacity() < out_len {
            self.cached_base_indices
                .reserve(out_len - self.cached_base_indices.capacity());
        }
        let total_taps = out_len.saturating_mul(SINC_FILTER_TAPS);
        if self.cached_taps.capacity() < total_taps {
            self.cached_taps
                .reserve(total_taps - self.cached_taps.capacity());
        }
        let cutoff = ratio.min(1.0_f64);
        for frame_offset in 0..missing_frames {
            let out_idx = cached_len + frame_offset;
            let center_src = usize_to_f64(out_idx) / ratio;
            let base_idx = floor_f64_to_i32(center_src);
            let mut weight_sum = 0.0_f64;
            for k in -SINC_FILTER_HALF_TAPS..=SINC_FILTER_HALF_TAPS {
                let src_i = base_idx + k;
                let x = f64::from(src_i) - center_src;
                let w = eval_blackman_sinc_tap(
                    x,
                    cutoff,
                    SCRATCH_BLACKMAN_A0,
                    SCRATCH_BLACKMAN_A1,
                    SCRATCH_BLACKMAN_A2,
                );
                weight_sum += w;
                self.cached_taps.push(w);
            }
            let norm = if weight_sum.abs() > MIN_WEIGHT_SUM_NORM {
                weight_sum
            } else {
                1.0_f64
            };
            self.cached_base_indices.push(base_idx);
            self.cached_norms.push(norm);
        }
    }

    fn convolve_cached_taps(
        mono_samples: &[f32],
        out_len: usize,
        cached_base_indices: &[i32],
        cached_norms: &[f64],
        cached_taps: &[f64],
        output_pcm: &mut Vec<f32>,
    ) {
        let last_idx = floor_f64_to_i32(usize_to_f64(mono_samples.len().saturating_sub(1)));
        for ((&base_idx, &norm), taps_row) in cached_base_indices
            .iter()
            .zip(cached_norms.iter())
            .zip(cached_taps.as_chunks::<SINC_FILTER_TAPS>().0.iter())
            .take(out_len)
        {
            let mut sum = 0.0_f64;
            for (tap_idx, &w) in taps_row.iter().enumerate() {
                let src_i = base_idx + tap_index_to_offset(tap_idx);
                let clamped = clamp_to_sample_index(src_i, last_idx);
                if let Some(&sample) = mono_samples.get(clamped) {
                    sum += f64::from(sample) * w;
                }
            }
            output_pcm.push(f64_to_f32_ieee754(sum / norm));
        }
    }

    /// Resamples `mono_samples` from `src_rate_hz` to `16,000 Hz` into `self.output_pcm`,
    /// reusing both the output PCM buffer and the cached Blackman-sinc filter tap table.
    pub fn resample_in_place(&mut self, mono_samples: &[f32], src_rate_hz: u32) -> &[f32] {
        self.output_pcm.clear();
        if mono_samples.is_empty() || src_rate_hz == 0 {
            return &self.output_pcm;
        }
        if src_rate_hz == TARGET_AUDIO_SAMPLE_RATE_HZ {
            if self.output_pcm.capacity() < mono_samples.len() {
                self.output_pcm
                    .reserve(mono_samples.len() - self.output_pcm.capacity());
                self.output_reallocations += 1;
            }
            self.output_pcm.extend_from_slice(mono_samples);
            return &self.output_pcm;
        }
        let ratio = f64::from(TARGET_AUDIO_SAMPLE_RATE_HZ) / f64::from(src_rate_hz);
        let out_len = compute_resampled_output_len(mono_samples.len(), ratio);
        if out_len == 0 {
            return &self.output_pcm;
        }
        self.ensure_tap_table(src_rate_hz, out_len, ratio);
        if self.output_pcm.capacity() < out_len {
            self.output_pcm
                .reserve(out_len - self.output_pcm.capacity());
            self.output_reallocations += 1;
        }
        Self::convolve_cached_taps(
            mono_samples,
            out_len,
            &self.cached_base_indices,
            &self.cached_norms,
            &self.cached_taps,
            &mut self.output_pcm,
        );
        &self.output_pcm
    }

    /// Resamples the contents of `self.mono_scratch` from `src_rate_hz` to `16,000 Hz` into
    /// `self.output_pcm` without allocating an intermediate mono buffer.
    pub fn resample_mono_scratch_in_place(&mut self, src_rate_hz: u32) -> &[f32] {
        self.output_pcm.clear();
        if self.mono_scratch.is_empty() || src_rate_hz == 0 {
            return &self.output_pcm;
        }
        if src_rate_hz == TARGET_AUDIO_SAMPLE_RATE_HZ {
            if self.output_pcm.capacity() < self.mono_scratch.len() {
                self.output_pcm
                    .reserve(self.mono_scratch.len() - self.output_pcm.capacity());
                self.output_reallocations += 1;
            }
            self.output_pcm.extend_from_slice(&self.mono_scratch);
            return &self.output_pcm;
        }
        let ratio = f64::from(TARGET_AUDIO_SAMPLE_RATE_HZ) / f64::from(src_rate_hz);
        let out_len = compute_resampled_output_len(self.mono_scratch.len(), ratio);
        if out_len == 0 {
            return &self.output_pcm;
        }
        self.ensure_tap_table(src_rate_hz, out_len, ratio);
        if self.output_pcm.capacity() < out_len {
            self.output_pcm
                .reserve(out_len - self.output_pcm.capacity());
            self.output_reallocations += 1;
        }
        Self::convolve_cached_taps(
            &self.mono_scratch,
            out_len,
            &self.cached_base_indices,
            &self.cached_norms,
            &self.cached_taps,
            &mut self.output_pcm,
        );
        &self.output_pcm
    }
}

/// Destination buffer or reusable workspace for in-place `16,000 Hz` sinc resampling (`L152.E.5`).
pub trait SincResampleTarget {
    /// Resamples `mono_samples` from `src_rate_hz` to `16,000 Hz` in place and returns the output slice.
    fn resample_from_mono(&mut self, mono_samples: &[f32], src_rate_hz: u32) -> &[f32];
}

impl SincResampleTarget for AudioSincResamplerScratch {
    #[inline]
    fn resample_from_mono(&mut self, mono_samples: &[f32], src_rate_hz: u32) -> &[f32] {
        self.resample_in_place(mono_samples, src_rate_hz)
    }
}

impl SincResampleTarget for Vec<f32> {
    #[inline]
    fn resample_from_mono(&mut self, mono_samples: &[f32], src_rate_hz: u32) -> &[f32] {
        resample_sinc_into_vec(mono_samples, src_rate_hz, self);
        self.as_slice()
    }
}

/// Resamples mono `f32` audio from `src_rate_hz` to `16,000 Hz` in place (`L152.E.5`).
///
/// Writes into `target` (`&mut AudioSincResamplerScratch` or `&mut Vec<f32>`) with zero
/// heap reallocations once buffer capacity is warmed up.
pub fn resample_sinc_to_16khz_in_place<'a, B: SincResampleTarget>(
    mono_samples: &[f32],
    src_rate_hz: u32,
    target: &'a mut B,
) -> &'a [f32] {
    target.resample_from_mono(mono_samples, src_rate_hz)
}

/// Resamples mono `f32` audio from `src_rate_hz` to `16,000 Hz` (`L115.B.3`, `L152.E.5`).
///
/// Uses a polyphase Blackman-windowed sinc filter with anti-aliasing cutoff.
#[must_use]
pub fn resample_sinc_to_16khz(mono_samples: &[f32], src_rate_hz: u32) -> Vec<f32> {
    let mut out = Vec::new();
    resample_sinc_to_16khz_in_place(mono_samples, src_rate_hz, &mut out);
    out
}

/// Streaming neural speech codec and RVQ vocoder decoder (`L115.B.3`, `L166.B.3`).
///
/// Synthesizes `24,000 Hz` PCM `f32` waveforms from discrete `Qwen3-TTS` / `PocketTTS` `SEANet`
/// or multi-level Residual Vector Quantization (`RVQ`) tokens using checkpoint-backed codebook
/// tables and transposed `Conv1d` upsampling weights.
#[derive(Debug, Clone)]
pub struct AudioSpeechDecoder {
    /// Output waveform sample rate (`24_000 Hz`).
    pub sample_rate_hz: u32,
    /// Samples synthesized per discrete speech codec token (`480` = 20ms at 24 kHz).
    pub upsample_stride: usize,
    /// Primary (level-0) codebook embedding table `[vocab_size, latent_dim]`.
    pub codebook: Vec<f32>,
    /// Multi-level RVQ codebook tables `[num_quantizers][vocab_size * latent_dim]`.
    pub rvq_codebooks: Vec<Vec<f32>>,
    /// Transposed convolution / vocoder projection weights `[upsample_stride, latent_dim]`.
    pub upsample_conv_weight: Vec<f32>,
    /// Transposed convolution / vocoder projection bias `[upsample_stride]`.
    pub upsample_conv_bias: Vec<f32>,
    /// Latent dimension (`latent_dim`).
    pub latent_dim: usize,
}

static SPEECH_VOCODER_REGISTRY: std::sync::OnceLock<std::sync::RwLock<Option<AudioSpeechDecoder>>> =
    std::sync::OnceLock::new();

impl AudioSpeechDecoder {
    /// Register a checkpoint-backed [`AudioSpeechDecoder`] in the process-wide vocoder registry (`L168.A.8`).
    pub fn register_checkpoint_vocoder(decoder: Self) {
        let lock = SPEECH_VOCODER_REGISTRY.get_or_init(|| std::sync::RwLock::new(None));
        match lock.write() {
            Ok(mut guard) => *guard = Some(decoder),
            Err(err) => tracing::warn!(error = %err, "SPEECH_VOCODER_REGISTRY write lock poisoned"),
        }
    }

    /// Retrieve the registered checkpoint [`AudioSpeechDecoder`] if loaded, or fail with [`flm_common::Error::MissingTensor`] (`L168.A.8`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::MissingTensor`] when no checkpoint vocoder weights have been registered.
    pub fn try_from_registered_checkpoint(
        vocab_size: usize,
        latent_dim: usize,
        upsample_stride: usize,
    ) -> flm_common::Result<Self> {
        if let Some(lock) = SPEECH_VOCODER_REGISTRY.get()
            && let Ok(guard) = lock.read()
            && let Some(ref dec) = *guard
            && dec.latent_dim == latent_dim
            && dec.upsample_stride == upsample_stride
            && dec.codebook.len() == vocab_size.saturating_mul(latent_dim)
        {
            return Ok(dec.clone());
        }
        Err(flm_common::Error::MissingTensor(
            "speech_vocoder.rvq.0.weight".to_owned(),
        ))
    }

    /// Construct a deterministic `24,000 Hz` speech decoder for unit tests (`#[cfg(test)]`, `L168.A.8`).
    #[cfg(test)]
    #[must_use]
    pub fn new_test_24khz(vocab_size: usize, latent_dim: usize, upsample_stride: usize) -> Self {
        Self::new_24khz(vocab_size, latent_dim, upsample_stride)
    }

    /// Creates a `24,000 Hz` neural speech decoder, preferring registered checkpoint RVQ weights (`L115.B.3`, `L168.A.8`).
    #[must_use]
    pub fn new_24khz(vocab_size: usize, latent_dim: usize, upsample_stride: usize) -> Self {
        let v = vocab_size.max(1);
        let d = latent_dim.max(1);
        let stride = upsample_stride.max(1);
        match Self::try_from_registered_checkpoint(v, d, stride) {
            Ok(registered) => return registered,
            Err(err) => {
                tracing::debug!(error = %err, "no registered RVQ checkpoint; using harmonic fallback");
            }
        }
        let codebook: Vec<f32> = (0..(v * d))
            .map(|i| {
                (usize_to_f32_lossy(i) * SPEECH_CODEBOOK_PHASE_STEP).sin()
                    * SPEECH_CODEBOOK_AMP_SCALE
            })
            .collect();
        let sr_f = u32_to_f32_lossy(DEFAULT_SPEECH_DECODER_SAMPLE_RATE_HZ);
        let inv_d = 1.0_f32 / usize_to_f32_lossy(d);
        let mut upsample_conv_weight = Vec::with_capacity(stride * d);
        for s in 0..stride {
            let phase = usize_to_f32_lossy(s) / sr_f;
            for h in 0..d {
                let harmonic = usize_to_f32_lossy(h + 1);
                upsample_conv_weight
                    .push((TWO_PI_F32 * SPEECH_FUNDAMENTAL_HZ * harmonic * phase).sin() * inv_d);
            }
        }
        Self {
            sample_rate_hz: DEFAULT_SPEECH_DECODER_SAMPLE_RATE_HZ,
            upsample_stride: stride,
            rvq_codebooks: vec![codebook.clone()],
            codebook,
            upsample_conv_weight,
            upsample_conv_bias: vec![0.0_f32; stride],
            latent_dim: d,
        }
    }

    /// Construct an [`AudioSpeechDecoder`] from explicit checkpoint RVQ codebooks and transposed `Conv1d` vocoder weights (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if any codebook or upsampling projection tensor shape mismatches.
    pub fn from_rvq_checkpoint_weights(
        sample_rate_hz: u32,
        vocab_size: usize,
        latent_dim: usize,
        upsample_stride: usize,
        rvq_codebooks: Vec<Vec<f32>>,
        upsample_conv_weight: Vec<f32>,
        upsample_conv_bias: Vec<f32>,
    ) -> flm_common::Result<Self> {
        let expected_cb_len = vocab_size.saturating_mul(latent_dim);
        let expected_conv_w = upsample_stride.saturating_mul(latent_dim);
        if vocab_size == 0 || latent_dim == 0 || upsample_stride == 0 || rvq_codebooks.is_empty() {
            return Err(flm_common::Error::InvalidShape(
                "AudioSpeechDecoder dimensions must be non-zero".to_owned(),
            ));
        }
        for (q_idx, cb) in rvq_codebooks.iter().enumerate() {
            if cb.len() != expected_cb_len {
                return Err(flm_common::Error::InvalidShape(format!(
                    "RVQ codebook[{q_idx}] length {} != {expected_cb_len}",
                    cb.len()
                )));
            }
        }
        if upsample_conv_weight.len() != expected_conv_w
            || upsample_conv_bias.len() != upsample_stride
        {
            return Err(flm_common::Error::InvalidShape(
                "upsample_conv_weight/bias shape mismatch".to_owned(),
            ));
        }
        let codebook = rvq_codebooks.first().map_or_else(Vec::new, Clone::clone);
        let decoder = Self {
            sample_rate_hz: sample_rate_hz.max(1),
            upsample_stride,
            codebook,
            rvq_codebooks,
            upsample_conv_weight,
            upsample_conv_bias,
            latent_dim,
        };
        Self::register_checkpoint_vocoder(decoder.clone());
        Ok(decoder)
    }
}

pub use crate::rvq_codec::{
    DISCRETE_AUDIO_BOS_TAG, DISCRETE_AUDIO_EOS_TAG, format_discrete_audio_tokens,
    parse_discrete_audio_tokens,
};
