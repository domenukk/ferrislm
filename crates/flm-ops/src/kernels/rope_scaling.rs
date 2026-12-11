//! Host-side inverse frequency table generation for `RoPE` scaling strategies.
//!
//! Every table follows `transformers/modeling_rope_utils.py`; `rotary_dim` is HF's
//! `dim = int(head_dim * partial_rotary_factor)` and each table has `rotary_dim / 2` entries.

use flm_common::spec::RopeScaling;

/// Standard default base frequency theta ($10^4$).
pub const ROPE_THETA_10K: f64 = 10_000.0;

/// `YaRN` guard HF adds to the ramp upper bound when the correction range collapses.
const YARN_RAMP_SINGULARITY_EPS: f64 = 0.001;

/// Exact `f64` value of a small count, accumulated in unit steps (exact below `2^53`).
fn count_f64(count: usize) -> f64 {
    (0..count).fold(0.0, |acc, _| acc + 1.0)
}

/// Round an `f64` `RoPE` quantity to the `f32` precision the kernels consume.
// NOLINT: Inverse frequency values are clamped to single-precision IEEE float
#[expect(
    clippy::cast_possible_truncation,
    reason = "Inverse frequency and cos/sin scaling values fit in single-precision float"
)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

/// Round an `f64` table to the `f32` precision the kernels consume.
fn to_f32_table(values: impl Iterator<Item = f64>) -> Vec<f32> {
    values.map(to_f32).collect()
}

/// `cos` / `sin` magnitude factor of `scaling` ([`RopeScaling::attention_scaling`]) in kernel
/// precision.
#[must_use]
pub const fn rope_attention_scaling(scaling: &RopeScaling) -> f32 {
    to_f32(scaling.attention_scaling())
}

/// Unscaled inverse frequencies `theta^(-2i / rotary_dim)` for `i in 0..rotary_dim / 2`, in `f64`.
fn base_inv_freq(rotary_dim: usize, theta: f64) -> Vec<f64> {
    let dim = count_f64(rotary_dim);
    (0..rotary_dim.div_euclid(2))
        .scan(0.0_f64, |two_i, _| {
            let exponent = *two_i / dim;
            *two_i += 2.0;
            Some(1.0 / theta.powf(exponent))
        })
        .collect()
}

/// Compute host-side inverse frequency table for standard unscaled `RoPE`.
#[must_use]
pub fn compute_inv_freq_standard(rotary_dim: usize, theta: f64) -> Vec<f32> {
    to_f32_table(base_inv_freq(rotary_dim, theta).into_iter())
}

/// Compute host-side inverse frequency table for Linear scaled `RoPE` (`inv_freq / factor`).
#[must_use]
pub fn compute_inv_freq_linear(rotary_dim: usize, theta: f64, factor: f64) -> Vec<f32> {
    to_f32_table(
        base_inv_freq(rotary_dim, theta)
            .into_iter()
            .map(|f| f / factor),
    )
}

/// Parameters of HF `_compute_yarn_parameters` (see [`RopeScaling::Yarn`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnParams {
    /// Context extension factor.
    pub factor: f64,
    /// Pretraining context length.
    pub original_max_position_embeddings: usize,
    /// Rotation count bounding the extrapolation-only band.
    pub beta_fast: f64,
    /// Rotation count bounding the interpolation-only band.
    pub beta_slow: f64,
    /// Round the correction range outward to whole dimensions.
    pub truncate: bool,
}

impl YarnParams {
    /// HF `find_correction_dim`: dimension index whose wavelength completes `num_rotations`
    /// rotations over the original context.
    fn correction_dim(&self, num_rotations: f64, dim: f64, theta: f64) -> f64 {
        let orig = count_f64(self.original_max_position_embeddings);
        (dim * (orig / (num_rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * theta.ln())
    }

    /// HF `find_correction_range`, clamped to `[0, dim - 1]`.
    fn correction_range(&self, dim: f64, theta: f64) -> (f64, f64) {
        let mut low = self.correction_dim(self.beta_fast, dim, theta);
        let mut high = self.correction_dim(self.beta_slow, dim, theta);
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        (low.max(0.0), high.min(dim - 1.0))
    }
}

/// Compute host-side inverse frequency table for `YaRN` scaled `RoPE` (HF `_compute_yarn_parameters`).
///
/// The linear ramp runs over the pair index; pairs below the correction range keep the
/// extrapolated (unscaled) frequency, pairs above it use the interpolated `inv_freq / factor`.
#[must_use]
pub fn compute_inv_freq_yarn(rotary_dim: usize, theta: f64, params: &YarnParams) -> Vec<f32> {
    let dim = count_f64(rotary_dim);
    let (low, high) = params.correction_range(dim, theta);
    let high = if (high - low).abs() > 0.0 {
        high
    } else {
        high + YARN_RAMP_SINGULARITY_EPS
    };
    let values =
        base_inv_freq(rotary_dim, theta)
            .into_iter()
            .scan(0.0_f64, move |pair, extrapolation| {
                let ramp = ((*pair - low) / (high - low)).clamp(0.0, 1.0);
                *pair += 1.0;
                let extrapolation_factor = 1.0 - ramp;
                let interpolation = extrapolation / params.factor;
                Some(
                    interpolation * (1.0 - extrapolation_factor)
                        + extrapolation * extrapolation_factor,
                )
            });
    to_f32_table(values)
}

/// Parameters of HF `_compute_llama3_parameters` (see [`RopeScaling::Llama3`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Llama3Params {
    /// Scaling factor applied to low-frequency components.
    pub factor: f64,
    /// Low frequency factor boundary.
    pub low_freq_factor: f64,
    /// High frequency factor boundary.
    pub high_freq_factor: f64,
    /// Pretraining context length.
    pub original_max_position_embeddings: usize,
}

/// Compute host-side inverse frequency table for Llama-3.1 `RoPE` scaling (HF `_compute_llama3_parameters`).
#[must_use]
pub fn compute_inv_freq_llama3(rotary_dim: usize, theta: f64, params: &Llama3Params) -> Vec<f32> {
    let old_context_len = count_f64(params.original_max_position_embeddings);
    let low_freq_wavelen = old_context_len / params.low_freq_factor;
    let high_freq_wavelen = old_context_len / params.high_freq_factor;
    let values = base_inv_freq(rotary_dim, theta)
        .into_iter()
        .map(|inv_freq| {
            let wavelen = 2.0 * std::f64::consts::PI / inv_freq;
            if wavelen < high_freq_wavelen {
                inv_freq
            } else if wavelen > low_freq_wavelen {
                inv_freq / params.factor
            } else {
                let smooth = (old_context_len / wavelen - params.low_freq_factor)
                    / (params.high_freq_factor - params.low_freq_factor);
                (1.0 - smooth) * inv_freq / params.factor + smooth * inv_freq
            }
        });
    to_f32_table(values)
}

/// Compute host-side inverse frequency table for any specified [`RopeScaling`] strategy.
///
/// The `cos` / `sin` magnitude correction of `YaRN` is not folded into the table; read it from
/// [`RopeScaling::attention_scaling`].
#[must_use]
pub fn compute_rope_inv_freq(rotary_dim: usize, theta: f64, scaling: &RopeScaling) -> Vec<f32> {
    match scaling {
        RopeScaling::None => compute_inv_freq_standard(rotary_dim, theta),
        RopeScaling::Linear { factor } => compute_inv_freq_linear(rotary_dim, theta, *factor),
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            truncate,
            attention_factor: _,
        } => compute_inv_freq_yarn(
            rotary_dim,
            theta,
            &YarnParams {
                factor: *factor,
                original_max_position_embeddings: *original_max_position_embeddings,
                beta_fast: *beta_fast,
                beta_slow: *beta_slow,
                truncate: *truncate,
            },
        ),
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => compute_inv_freq_llama3(
            rotary_dim,
            theta,
            &Llama3Params {
                factor: *factor,
                low_freq_factor: *low_freq_factor,
                high_freq_factor: *high_freq_factor,
                original_max_position_embeddings: *original_max_position_embeddings,
            },
        ),
    }
}
