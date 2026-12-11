//! Rectified-flow scheduling, sinusoidal scalar embedders, and Euler/Heun ODE integration
//! matching `sensenova/SenseNova-U1.6-8B-MoT` (`neo_chat`) (`Track L207.D`).

#![forbid(unsafe_code)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::silu_cpu;

use crate::modules::Linear;

/// Default exponential time-shift lower anchor (`base_shift = 0.5`).
pub const DEFAULT_TIME_SHIFT_BASE: f32 = 0.5;
/// Default exponential time-shift upper anchor (`max_shift = 1.15`).
pub const DEFAULT_TIME_SHIFT_MAX: f32 = 1.15;
/// Reference lower patch sequence length for time-shift interpolation (`256`).
pub const DEFAULT_BASE_IMAGE_SEQ_LEN: usize = 256;
/// Reference upper patch sequence length for time-shift interpolation (`4096`).
pub const DEFAULT_MAX_IMAGE_SEQ_LEN: usize = 4096;
/// Default sinusoidal frequency embedding width (`256`).
pub const DEFAULT_SINUSOIDAL_FREQ_DIM: usize = 256;
/// Default maximum sinusoidal period (`10_000.0`).
pub const DEFAULT_SINUSOIDAL_MAX_PERIOD: f32 = 10_000.0;

const TWO_PI_F32: f32 = 2.0 * std::f32::consts::PI;
const U32_MAX_PLUS_ONE_F64: f64 = 4_294_967_296.0;
const BOX_MULLER_MIN_U: f32 = 1e-7;
const HALF_STEP: f32 = 0.5;
const U16_MAX_F32: f32 = 65_535.0;
const MIN_EPS_T: f32 = 1e-6;
const EMBED_WEIGHT_SCALE: f32 = 0.05;
const EMBED_BIAS_SCALE: f32 = 0.005;

/// Rectified-flow ODE solver selection for [`rectified_flow_integrate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OdeSolverKind {
    /// First-order explicit Euler integration (`x_{k+1} = x_k + dt * v(x_k, t_k)`).
    #[default]
    Euler,
    /// Second-order Heun predictor-corrector integration.
    Heun,
}

/// Resolution-aware exponential time-shift schedule configuration (`base_shift=0.5`, `max_shift=1.15`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeShiftConfig {
    /// Shift parameter $\mu$ at [`Self::base_seq_len`].
    pub base_shift: f32,
    /// Shift parameter $\mu$ at [`Self::max_seq_len`].
    pub max_shift: f32,
    /// Lower reference patch count (`256`).
    pub base_seq_len: usize,
    /// Upper reference patch count (`4096`).
    pub max_seq_len: usize,
}

impl Default for TimeShiftConfig {
    fn default() -> Self {
        Self {
            base_shift: DEFAULT_TIME_SHIFT_BASE,
            max_shift: DEFAULT_TIME_SHIFT_MAX,
            base_seq_len: DEFAULT_BASE_IMAGE_SEQ_LEN,
            max_seq_len: DEFAULT_MAX_IMAGE_SEQ_LEN,
        }
    }
}

fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or_else(
        |err| {
            tracing::trace!(error = %err, "clamping usize to u16 in flow_match");
            U16_MAX_F32
        },
        f32::from,
    )
}

impl TimeShiftConfig {
    /// Compute the resolution-dependent log-SNR shift $\mu$ for `image_seq_len`.
    #[must_use]
    pub fn compute_mu(&self, image_seq_len: usize) -> f32 {
        let base_len = usize_to_f32_clamped(self.base_seq_len);
        let max_len = usize_to_f32_clamped(self.max_seq_len);
        let span = (max_len - base_len).max(1.0);
        let slope = (self.max_shift - self.base_shift) / span;
        let clamped_seq = usize_to_f32_clamped(image_seq_len).clamp(base_len, max_len);
        slope.mul_add(clamped_seq - base_len, self.base_shift)
    }

    /// Apply exponential time shift `exp(mu) / (exp(mu) + (1/t - 1))` preserving endpoints `0.0` and `1.0`.
    #[must_use]
    pub fn shift_timestep(&self, t: f32, image_seq_len: usize) -> f32 {
        if !t.is_finite() || t <= MIN_EPS_T {
            return 0.0;
        }
        if t >= 1.0 - MIN_EPS_T {
            return 1.0;
        }
        let exp_mu = self.compute_mu(image_seq_len).exp();
        let inv_t_minus_one = (1.0 / t) - 1.0;
        (exp_mu / (exp_mu + inv_t_minus_one)).clamp(0.0, 1.0)
    }

    /// Build a descending shifted rectified-flow timestep schedule of length `num_steps + 1`
    /// running from `start_t` (typically `1.0`) down to `0.0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `num_steps == 0` or `start_t` is outside `(0.0, 1.0]`.
    pub fn build_schedule_from(
        &self,
        num_steps: usize,
        image_seq_len: usize,
        start_t: f32,
    ) -> Result<Vec<f32>> {
        if num_steps == 0 {
            return Err(Error::InvalidArgument(
                "Flow-matching num_steps must be greater than zero".to_owned(),
            ));
        }
        if !start_t.is_finite() || start_t <= 0.0 || start_t > 1.0 {
            return Err(Error::InvalidArgument(format!(
                "Flow-matching start_t must lie in (0.0, 1.0], got {start_t}"
            )));
        }
        let steps_f = usize_to_f32_clamped(num_steps);
        let mut schedule = Vec::with_capacity(num_steps.saturating_add(1));
        for idx in 0..=num_steps {
            let linear_t = start_t * (1.0 - (usize_to_f32_clamped(idx) / steps_f));
            schedule.push(self.shift_timestep(linear_t, image_seq_len));
        }
        if let Some(last) = schedule.last_mut() {
            *last = 0.0;
        }
        Ok(schedule)
    }

    /// Build a full descending schedule from `1.0` to `0.0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `num_steps == 0`.
    pub fn build_schedule(&self, num_steps: usize, image_seq_len: usize) -> Result<Vec<f32>> {
        self.build_schedule_from(num_steps, image_seq_len, 1.0)
    }
}

/// Compute a sinusoidal scalar embedding `[cos(v * f_i), sin(v * f_i)]` of width `dim`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `dim == 0` or `max_period <= 1.0`.
pub fn sinusoidal_scalar_embedding(value: f32, dim: usize, max_period: f32) -> Result<Vec<f32>> {
    if dim == 0 || !max_period.is_finite() || max_period <= 1.0 {
        return Err(Error::InvalidShape(format!(
            "Invalid sinusoidal embedding parameters: dim={dim}, max_period={max_period}"
        )));
    }
    let half = dim.div_euclid(2);
    let half_f = usize_to_f32_clamped(half.max(1));
    let neg_ln_period = -max_period.ln();
    let mut out = vec![0.0_f32; dim];
    for i in 0..half {
        let freq = (neg_ln_period * usize_to_f32_clamped(i) / half_f).exp();
        let (sin_v, cos_v) = (value * freq).sin_cos();
        if let Some(slot) = out.get_mut(i) {
            *slot = cos_v;
        }
        if let Some(slot) = out.get_mut(half.saturating_add(i)) {
            *slot = sin_v;
        }
    }
    Ok(out)
}

/// Sinusoidal + 2-layer `SiLU` MLP embedder used for `timestep_embedder` and `noise_scale_embedder`.
#[derive(Debug, Clone)]
pub struct ScalarEmbedderMlp {
    freq_dim: usize,
    max_period: f32,
    fc1: Linear,
    fc2: Linear,
}

impl ScalarEmbedderMlp {
    /// Construct a validated [`ScalarEmbedderMlp`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if linear dimensions do not chain cleanly.
    pub fn new(freq_dim: usize, max_period: f32, fc1: Linear, fc2: Linear) -> Result<Self> {
        if freq_dim == 0 || fc1.in_features != freq_dim || fc2.in_features != fc1.out_features {
            return Err(Error::InvalidShape(format!(
                "ScalarEmbedderMlp mismatch: freq_dim={freq_dim}, fc1=({}, {}), fc2=({}, {})",
                fc1.in_features, fc1.out_features, fc2.in_features, fc2.out_features
            )));
        }
        Ok(Self {
            freq_dim,
            max_period,
            fc1,
            fc2,
        })
    }

    /// Build a deterministic seeded [`ScalarEmbedderMlp`] using `fast_rands`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are zero.
    pub fn from_rng(freq_dim: usize, hidden_dim: usize, rng: &mut RomuDuoJrRand) -> Result<Self> {
        let fc1 = make_seeded_linear(freq_dim, hidden_dim, rng);
        let fc2 = make_seeded_linear(hidden_dim, hidden_dim, rng);
        Self::new(freq_dim, DEFAULT_SINUSOIDAL_MAX_PERIOD, fc1, fc2)
    }

    /// Output hidden dimension of this embedder.
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.fc2.out_features
    }

    pub(super) const fn fc1(&self) -> &Linear {
        &self.fc1
    }

    pub(super) const fn fc2(&self) -> &Linear {
        &self.fc2
    }

    /// Embed scalar `value` (e.g. timestep $t$ or `noise_scale`) into `[hidden_dim]`.
    ///
    /// # Errors
    /// Returns [`Error`] if sinusoidal embedding fails.
    pub fn forward(&self, value: f32) -> Result<Vec<f32>> {
        let sin_emb = sinusoidal_scalar_embedding(value, self.freq_dim, self.max_period)?;
        let mut mid = vec![0.0_f32; self.fc1.out_features];
        self.fc1.forward(&sin_emb, &mut mid);
        for v in &mut mid {
            *v = silu_cpu(*v);
        }
        let mut out = vec![0.0_f32; self.fc2.out_features];
        self.fc2.forward(&mid, &mut out);
        Ok(out)
    }
}

pub(super) fn next_uniform_01(rng: &mut RomuDuoJrRand) -> f32 {
    let hi = u32::try_from(rng.next() >> 32).unwrap_or_else(|err| {
        tracing::trace!(error = %err, "u32 shift conversion");
        0
    });
    let frac = (f64::from(hi) + 0.5) / U32_MAX_PLUS_ONE_F64;
    let as_f32 = flm_common::sampling::f64_to_f32_lossy(frac, 0.5);
    as_f32.clamp(BOX_MULLER_MIN_U, 1.0 - BOX_MULLER_MIN_U)
}

pub(super) fn make_seeded_linear(in_dim: usize, out_dim: usize, rng: &mut RomuDuoJrRand) -> Linear {
    let w: Vec<f32> =
        std::iter::repeat_with(|| (next_uniform_01(rng) - HALF_STEP) * 2.0 * EMBED_WEIGHT_SCALE)
            .take(out_dim.saturating_mul(in_dim))
            .collect();
    let b: Vec<f32> =
        std::iter::repeat_with(|| (next_uniform_01(rng) - HALF_STEP) * 2.0 * EMBED_BIAS_SCALE)
            .take(out_dim)
            .collect();
    Linear::new(in_dim, out_dim, w, Some(b))
}

/// Sample `len` standard normal $N(0, 1)$ latent values deterministically using Box-Muller and `fast_rands`.
#[must_use]
pub fn sample_gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed.max(1));
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_uniform_01(&mut rng);
        let u2 = next_uniform_01(&mut rng);
        let radius = (-2.0_f32 * u1.ln()).sqrt();
        let (sin_theta, cos_theta) = (TWO_PI_F32 * u2).sin_cos();
        out.push(radius * cos_theta);
        if out.len() < len {
            out.push(radius * sin_theta);
        }
    }
    out
}

/// Integrate rectified-flow ODE `dx/dt = v(x, t)` along `schedule` from `schedule[0]` to `schedule[N]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `schedule.len() < 2` or a velocity vector length mismatches `state`.
pub fn rectified_flow_integrate<F>(
    state: &mut [f32],
    schedule: &[f32],
    solver: OdeSolverKind,
    mut velocity_fn: F,
) -> Result<()>
where
    F: FnMut(&[f32], f32) -> Result<Vec<f32>>,
{
    if schedule.len() < 2 {
        return Err(Error::InvalidArgument(
            "Rectified-flow schedule must contain at least 2 timesteps".to_owned(),
        ));
    }
    let mut predictor = if solver == OdeSolverKind::Heun {
        vec![0.0_f32; state.len()]
    } else {
        Vec::new()
    };

    for pair in schedule.windows(2) {
        let (Some(&t_cur), Some(&t_next)) = (pair.first(), pair.get(1)) else {
            return Err(Error::InvalidShape(
                "Rectified-flow schedule window missing endpoints".to_owned(),
            ));
        };
        let dt = t_next - t_cur;
        let v0 = velocity_fn(state, t_cur)?;
        if v0.len() != state.len() {
            return Err(Error::InvalidShape(format!(
                "Velocity length {} != state length {}",
                v0.len(),
                state.len()
            )));
        }
        match solver {
            OdeSolverKind::Euler => {
                for (x, &v) in state.iter_mut().zip(v0.iter()) {
                    *x = dt.mul_add(v, *x);
                }
            }
            OdeSolverKind::Heun => {
                for ((pred, &x), &v) in predictor.iter_mut().zip(state.iter()).zip(v0.iter()) {
                    *pred = dt.mul_add(v, x);
                }
                let v1 = velocity_fn(&predictor, t_next)?;
                if v1.len() != state.len() {
                    return Err(Error::InvalidShape(format!(
                        "Heun corrector velocity length {} != state length {}",
                        v1.len(),
                        state.len()
                    )));
                }
                let half_dt = HALF_STEP * dt;
                for ((x, &v_a), &v_b) in state.iter_mut().zip(v0.iter()).zip(v1.iter()) {
                    *x = half_dt.mul_add(v_a + v_b, *x);
                }
            }
        }
    }
    Ok(())
}
