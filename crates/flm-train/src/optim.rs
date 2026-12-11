//! Optimizer (`AdamW`), closed `LrSchedule` enum, global-norm gradient clipping, micro-batch gradient accumulation, and job-seeded `fast_rands` randomness (`L74.D.1`, `docs/design/training_and_quant.md` §4.5).

use std::f32::consts::PI;

use fast_rands::{Rand, RomuDuoJrRand};
use serde::{Deserialize, Serialize};

/// Default `AdamW` exponential decay rate for the first moment (`beta_1`).
pub const DEFAULT_ADAMW_BETA1: f32 = 0.9;

/// Default `AdamW` exponential decay rate for the second moment (`beta_2`).
pub const DEFAULT_ADAMW_BETA2: f32 = 0.999;

/// Default `AdamW` numerical stability denominator epsilon (`eps`).
pub const DEFAULT_ADAMW_EPS: f32 = 1e-8;

/// Default `AdamW` decoupled weight decay coefficient (`lambda`).
pub const DEFAULT_ADAMW_WEIGHT_DECAY: f32 = 0.01;

/// Default maximum global gradient `L2` norm for clipping.
pub const DEFAULT_MAX_GRAD_NORM: f32 = 1.0;

/// Minimum denominator threshold for global-norm gradient clipping.
pub const MIN_CLIP_DENOM_EPS: f32 = 1e-12;

/// Error returned when `adamw_step` slice lengths do not match or `step == 0`.
pub const ERR_ADAMW_INVALID_ARGS: &str =
    "adamw_step requires matching slice lengths and 1-based step >= 1";

/// Error returned when `MicroBatchAccumulator` receives mismatched tensor counts or lengths.
pub const ERR_ACCUMULATOR_SHAPE_MISMATCH: &str =
    "MicroBatchAccumulator received gradient slices with mismatched count or length";

/// Closed learning-rate schedule enum (`docs/design/training_and_quant.md` §4.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LrSchedule {
    /// Constant learning rate across all steps.
    Constant {
        /// Fixed learning rate.
        lr: f32,
    },
    /// Linear warmup for `warmup_steps` followed by half-cycle cosine decay to `min_lr` at `total_steps`.
    LinearWarmupCosineDecay {
        /// Peak learning rate reached at `step == warmup_steps`.
        peak_lr: f32,
        /// Minimum learning rate floor reached at `step >= total_steps`.
        min_lr: f32,
        /// Number of linear warmup steps from `0.0` to `peak_lr`.
        warmup_steps: u64,
        /// Total scheduled training steps.
        total_steps: u64,
    },
    /// Linear warmup for `warmup_steps` followed by linear decay to `min_lr` at `total_steps`.
    LinearWarmupLinearDecay {
        /// Peak learning rate reached at `step == warmup_steps`.
        peak_lr: f32,
        /// Minimum learning rate floor reached at `step >= total_steps`.
        min_lr: f32,
        /// Number of linear warmup steps from `0.0` to `peak_lr`.
        warmup_steps: u64,
        /// Total scheduled training steps.
        total_steps: u64,
    },
    /// Warmup-Stable-Decay (`WSD`) schedule: linear warmup, constant plateau, then linear decay.
    WarmupStableDecay {
        /// Peak learning rate during the stable plateau.
        peak_lr: f32,
        /// Minimum learning rate floor at the end of decay.
        min_lr: f32,
        /// Number of warmup steps.
        warmup_steps: u64,
        /// Number of constant-plateau steps after warmup.
        stable_steps: u64,
        /// Number of decay steps after the stable plateau.
        decay_steps: u64,
    },
}

fn u64_to_f32_bounded(v: u64) -> f32 {
    let [b0, b1, b2, b3, ..] = v.min(0xFFFF_FFFF).to_le_bytes();
    f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0_f32 + f32::from(u16::from_le_bytes([b0, b1]))
}

impl LrSchedule {
    /// Evaluate the learning rate at zero-based step index `step`.
    #[must_use]
    pub fn lr_at_step(&self, step: u64) -> f32 {
        match *self {
            Self::Constant { lr } => lr,
            Self::LinearWarmupCosineDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if step >= total_steps {
                    return min_lr;
                }
                if warmup_steps > 0 && step < warmup_steps {
                    return peak_lr
                        * (u64_to_f32_bounded(step + 1) / u64_to_f32_bounded(warmup_steps));
                }
                if total_steps <= warmup_steps {
                    return min_lr;
                }
                let decay_span = u64_to_f32_bounded(total_steps - warmup_steps);
                let progress =
                    (u64_to_f32_bounded(step - warmup_steps) / decay_span).clamp(0.0, 1.0);
                let cosine = f32::midpoint(1.0, (PI * progress).cos());
                min_lr + (peak_lr - min_lr) * cosine
            }
            Self::LinearWarmupLinearDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if step >= total_steps {
                    return min_lr;
                }
                if warmup_steps > 0 && step < warmup_steps {
                    return peak_lr
                        * (u64_to_f32_bounded(step + 1) / u64_to_f32_bounded(warmup_steps));
                }
                if total_steps <= warmup_steps {
                    return min_lr;
                }
                let decay_span = u64_to_f32_bounded(total_steps - warmup_steps);
                let progress =
                    (u64_to_f32_bounded(step - warmup_steps) / decay_span).clamp(0.0, 1.0);
                peak_lr - (peak_lr - min_lr) * progress
            }
            Self::WarmupStableDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                stable_steps,
                decay_steps,
            } => {
                if warmup_steps > 0 && step < warmup_steps {
                    return peak_lr
                        * (u64_to_f32_bounded(step + 1) / u64_to_f32_bounded(warmup_steps));
                }
                let stable_end = warmup_steps.saturating_add(stable_steps);
                if step < stable_end {
                    return peak_lr;
                }
                if decay_steps == 0 {
                    return min_lr;
                }
                let decay_step = step.saturating_sub(stable_end);
                if decay_step >= decay_steps {
                    return min_lr;
                }
                let progress = (u64_to_f32_bounded(decay_step) / u64_to_f32_bounded(decay_steps))
                    .clamp(0.0, 1.0);
                peak_lr - (peak_lr - min_lr) * progress
            }
        }
    }
}

/// Hyperparameters for [`AdamWOptimizer`] (`docs/design/training_and_quant.md` §4.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    /// First-moment exponential decay (`beta_1`).
    pub beta1: f32,
    /// Second-moment exponential decay (`beta_2`).
    pub beta2: f32,
    /// Numerical stability epsilon (`eps`).
    pub eps: f32,
    /// Decoupled weight decay coefficient (`lambda`).
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: DEFAULT_ADAMW_BETA1,
            beta2: DEFAULT_ADAMW_BETA2,
            eps: DEFAULT_ADAMW_EPS,
            weight_decay: DEFAULT_ADAMW_WEIGHT_DECAY,
        }
    }
}

/// Fused single-pass `AdamW` update on `f32` master parameters and moment buffers (`m`, `v`).
///
/// Uses 1-based `step` for bias correction (`1 - beta_1^t`, `1 - beta_2^t`).
///
/// # Errors
/// Returns [`ERR_ADAMW_INVALID_ARGS`] if `step == 0` or slice lengths do not match.
pub fn adamw_step_fused(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    config: AdamWConfig,
    step: u64,
) -> Result<(), &'static str> {
    let n = params.len();
    if step == 0 || grads.len() != n || m.len() != n || v.len() != n {
        return Err(ERR_ADAMW_INVALID_ARGS);
    }

    let exp_i32 =
        i32::try_from(step.min(i32::MAX as u64)).map_err(|_err| ERR_ADAMW_INVALID_ARGS)?;
    let bias_corr1 = 1.0_f32 - config.beta1.powi(exp_i32);
    let bias_corr2 = 1.0_f32 - config.beta2.powi(exp_i32);
    let one_minus_b1 = 1.0_f32 - config.beta1;
    let one_minus_b2 = 1.0_f32 - config.beta2;
    let decay_factor = 1.0_f32 - lr * config.weight_decay;

    for (((p, &g), m_val), v_val) in params
        .iter_mut()
        .zip(grads.iter())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        let next_m = config.beta1 * (*m_val) + one_minus_b1 * g;
        let next_v = config.beta2 * (*v_val) + one_minus_b2 * (g * g);
        *m_val = next_m;
        *v_val = next_v;

        let m_hat = next_m / bias_corr1;
        let v_hat = next_v / bias_corr2;
        let p_decayed = (*p) * decay_factor;
        *p = p_decayed - lr * (m_hat / (v_hat.sqrt() + config.eps));
    }

    Ok(())
}

/// Unfused multi-pass CPU reference `AdamW` update for bitwise equivalence verification (`L74.D.1`).
///
/// # Errors
/// Returns [`ERR_ADAMW_INVALID_ARGS`] if `step == 0` or slice lengths do not match.
pub fn adamw_step_unfused_reference(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    config: AdamWConfig,
    step: u64,
) -> Result<(), &'static str> {
    let n = params.len();
    if step == 0 || grads.len() != n || m.len() != n || v.len() != n {
        return Err(ERR_ADAMW_INVALID_ARGS);
    }

    let exp_i32 =
        i32::try_from(step.min(i32::MAX as u64)).map_err(|_err| ERR_ADAMW_INVALID_ARGS)?;
    let bias_corr1 = 1.0_f32 - config.beta1.powi(exp_i32);
    let bias_corr2 = 1.0_f32 - config.beta2.powi(exp_i32);
    let one_minus_b1 = 1.0_f32 - config.beta1;
    let one_minus_b2 = 1.0_f32 - config.beta2;
    let decay_factor = 1.0_f32 - lr * config.weight_decay;

    // Pass 1: update first moment m
    for (m_val, &g) in m.iter_mut().zip(grads.iter()) {
        *m_val = config.beta1 * (*m_val) + one_minus_b1 * g;
    }
    // Pass 2: update second moment v
    for (v_val, &g) in v.iter_mut().zip(grads.iter()) {
        *v_val = config.beta2 * (*v_val) + one_minus_b2 * (g * g);
    }
    // Pass 3: decoupled weight decay + bias-corrected step
    for ((p, &m_val), &v_val) in params.iter_mut().zip(m.iter()).zip(v.iter()) {
        let m_hat = m_val / bias_corr1;
        let v_hat = v_val / bias_corr2;
        let p_decayed = (*p) * decay_factor;
        *p = p_decayed - lr * (m_hat / (v_hat.sqrt() + config.eps));
    }

    Ok(())
}

/// Per-tensor first and second moment buffers (`m`, `v`) in `f32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdamWParamState {
    /// First moment vector (`m_t`).
    pub m: Vec<f32>,
    /// Second moment vector (`v_t`).
    pub v: Vec<f32>,
}

impl AdamWParamState {
    /// Allocate zeroed moment buffers of length `num_elements`.
    #[must_use]
    pub fn zeros(num_elements: usize) -> Self {
        Self {
            m: vec![0.0_f32; num_elements],
            v: vec![0.0_f32; num_elements],
        }
    }
}

/// Stateful `AdamW` optimizer managing `f32` moments across multiple parameter tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdamWOptimizer {
    /// Optimizer hyperparameters.
    pub config: AdamWConfig,
    /// Number of completed optimizer steps (`0` before the first step).
    pub step_count: u64,
    /// Per-parameter-tensor moment states.
    pub states: Vec<AdamWParamState>,
}

impl AdamWOptimizer {
    /// Construct a new [`AdamWOptimizer`] for parameter tensors with the given element counts.
    #[must_use]
    pub fn new(config: AdamWConfig, param_lengths: &[usize]) -> Self {
        let states = param_lengths
            .iter()
            .map(|&len| AdamWParamState::zeros(len))
            .collect();
        Self {
            config,
            step_count: 0,
            states,
        }
    }

    /// Advance `step_count` by 1 and apply the fused `AdamW` update across all `(param, grad)` pairs.
    ///
    /// # Errors
    /// Returns [`ERR_ADAMW_INVALID_ARGS`] if the number of slices or element lengths do not match.
    pub fn step(
        &mut self,
        params: &mut [&mut [f32]],
        grads: &[&[f32]],
        lr: f32,
    ) -> Result<u64, &'static str> {
        if params.len() != self.states.len() || grads.len() != self.states.len() {
            return Err(ERR_ADAMW_INVALID_ARGS);
        }
        let next_step = self.step_count.saturating_add(1);
        for ((p_slice, &g_slice), state) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.states.iter_mut())
        {
            adamw_step_fused(
                p_slice,
                g_slice,
                &mut state.m,
                &mut state.v,
                lr,
                self.config,
                next_step,
            )?;
        }
        self.step_count = next_step;
        Ok(self.step_count)
    }
}

/// Compute the global `L2` norm across a set of gradient tensors.
#[must_use]
pub fn compute_global_grad_norm(grad_slices: &[&[f32]]) -> f32 {
    let mut sum_sq = 0.0_f32;
    for slice in grad_slices {
        for &g in *slice {
            sum_sq += g * g;
        }
    }
    sum_sq.sqrt()
}

/// Clip a set of gradient tensors in-place so their combined global `L2` norm does not exceed `max_norm`.
///
/// Returns `(original_global_norm, scale_factor_applied)`.
pub fn clip_gradients_by_global_norm(grad_slices: &mut [&mut [f32]], max_norm: f32) -> (f32, f32) {
    let mut sum_sq = 0.0_f32;
    for slice in grad_slices.iter() {
        for &g in slice.iter() {
            sum_sq += g * g;
        }
    }
    let global_norm = sum_sq.sqrt();

    if global_norm > max_norm && global_norm > MIN_CLIP_DENOM_EPS {
        let scale = max_norm / (global_norm + MIN_CLIP_DENOM_EPS);
        for slice in grad_slices.iter_mut() {
            for g in slice.iter_mut() {
                *g *= scale;
            }
        }
        (global_norm, scale)
    } else {
        (global_norm, 1.0)
    }
}

/// Accumulates micro-batch gradients so that the effective batch size is decoupled from the micro-batch memory plan (`docs/design/training_and_quant.md` §4.5).
#[derive(Debug, Clone)]
pub struct MicroBatchAccumulator {
    accum_buffers: Vec<Vec<f32>>,
    accumulated_micro_batches: usize,
    target_micro_batches: usize,
}

impl MicroBatchAccumulator {
    /// Allocate a [`MicroBatchAccumulator`] for `param_lengths` over `target_micro_batches >= 1`.
    #[must_use]
    pub fn new(param_lengths: &[usize], target_micro_batches: usize) -> Self {
        let target = target_micro_batches.max(1);
        let accum_buffers = param_lengths.iter().map(|&n| vec![0.0_f32; n]).collect();
        Self {
            accum_buffers,
            accumulated_micro_batches: 0,
            target_micro_batches: target,
        }
    }

    /// Number of micro-batches accumulated toward the current optimizer step.
    #[must_use]
    pub const fn accumulated_micro_batches(&self) -> usize {
        self.accumulated_micro_batches
    }

    /// Target number of micro-batches per effective step.
    #[must_use]
    pub const fn target_micro_batches(&self) -> usize {
        self.target_micro_batches
    }

    /// Returns `true` when `accumulated_micro_batches == target_micro_batches`.
    #[must_use]
    pub const fn is_ready_to_step(&self) -> bool {
        self.accumulated_micro_batches >= self.target_micro_batches
    }

    /// Add one micro-batch's gradients into the accumulation buffers.
    ///
    /// # Errors
    /// Returns [`ERR_ACCUMULATOR_SHAPE_MISMATCH`] if `micro_grads` does not match `accum_buffers`.
    pub fn accumulate(&mut self, micro_grads: &[&[f32]]) -> Result<(), &'static str> {
        if micro_grads.len() != self.accum_buffers.len() {
            return Err(ERR_ACCUMULATOR_SHAPE_MISMATCH);
        }
        for (acc, &mg) in self.accum_buffers.iter_mut().zip(micro_grads.iter()) {
            if acc.len() != mg.len() {
                return Err(ERR_ACCUMULATOR_SHAPE_MISMATCH);
            }
            for (a, &g) in acc.iter_mut().zip(mg.iter()) {
                *a += g;
            }
        }
        self.accumulated_micro_batches += 1;
        Ok(())
    }

    /// Normalize accumulated gradients by `1.0 / accumulated_micro_batches`, clip by `max_grad_norm`,
    /// apply `optimizer.step`, and zero the accumulation buffers.
    ///
    /// Returns `(pre_clip_global_norm, clip_scale, completed_step)`.
    ///
    /// # Errors
    /// Returns an error if `accumulated_micro_batches == 0` or `optimizer.step` fails.
    pub fn finish_step_and_reset(
        &mut self,
        optimizer: &mut AdamWOptimizer,
        params: &mut [&mut [f32]],
        lr: f32,
        max_grad_norm: f32,
    ) -> Result<(f32, f32, u64), &'static str> {
        if self.accumulated_micro_batches == 0 {
            return Err(ERR_ADAMW_INVALID_ARGS);
        }
        let inv_count = 1.0_f32 / u64_to_f32_bounded(self.accumulated_micro_batches as u64);
        for buf in &mut self.accum_buffers {
            for g in buf.iter_mut() {
                *g *= inv_count;
            }
        }

        let mut mut_refs: Vec<&mut [f32]> = self
            .accum_buffers
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect();
        let (orig_norm, clip_scale) = clip_gradients_by_global_norm(&mut mut_refs, max_grad_norm);

        let const_refs: Vec<&[f32]> = self.accum_buffers.iter().map(Vec::as_slice).collect();
        let step_num = optimizer.step(params, &const_refs, lr)?;

        for buf in &mut self.accum_buffers {
            buf.fill(0.0);
        }
        self.accumulated_micro_batches = 0;

        Ok((orig_norm, clip_scale, step_num))
    }

    /// Normalize accumulated micro-batch gradients by `1.0 / accumulated_micro_batches`, reset
    /// the accumulation buffers to zero, and return the averaged per-tensor gradient vectors.
    ///
    /// # Errors
    /// Returns [`ERR_ADAMW_INVALID_ARGS`] if `accumulated_micro_batches == 0`.
    pub fn take_averaged_gradients(&mut self) -> Result<Vec<Vec<f32>>, &'static str> {
        if self.accumulated_micro_batches == 0 {
            return Err(ERR_ADAMW_INVALID_ARGS);
        }
        let inv_count = 1.0_f32 / u64_to_f32_bounded(self.accumulated_micro_batches as u64);
        let mut averaged = Vec::with_capacity(self.accum_buffers.len());
        for buf in &mut self.accum_buffers {
            averaged.push(buf.iter().map(|&g| g * inv_count).collect());
            buf.fill(0.0);
        }
        self.accumulated_micro_batches = 0;
        Ok(averaged)
    }

    /// Live host RAM capacity bytes held by the gradient accumulation buffers.
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        self.accum_buffers
            .iter()
            .map(|b| (b.capacity() * size_of::<f32>()) as u64)
            .sum()
    }
}

/// Deterministic PRNG wrapper seeded from the job record via `fast_rands::RomuDuoJrRand` (`docs/design/training_and_quant.md` §4.5).
#[derive(Debug, Clone)]
pub struct JobSeededRng {
    job_seed: u64,
    draws_taken: u64,
    rng: RomuDuoJrRand,
}

impl JobSeededRng {
    /// Construct a deterministic [`JobSeededRng`] from `job_seed` (`epoch_or_step = 0`).
    #[must_use]
    pub fn new(job_seed: u64) -> Self {
        Self::from_job_seed(job_seed, 0)
    }

    /// Construct a deterministic [`JobSeededRng`] from `job_seed` and `epoch_or_step`.
    #[must_use]
    pub fn from_job_seed(job_seed: u64, epoch_or_step: u64) -> Self {
        let mixed = job_seed.wrapping_add(epoch_or_step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xBF58_476D_1CE4_E5B9;
        Self {
            job_seed,
            draws_taken: 0,
            rng: RomuDuoJrRand::with_seed(mixed.max(1)),
        }
    }

    /// Reconstruct the exact [`JobSeededRng`] state from `(job_seed, draws_taken)` saved in a step checkpoint.
    #[must_use]
    pub fn from_raw_state(job_seed: u64, draws_taken: u64) -> Self {
        let mut out = Self::new(job_seed);
        for _ in 0..draws_taken {
            if out.next_u64() == u64::MAX {
                tracing::trace!("JobSeededRng::from_raw_state replay hit u64::MAX");
            }
        }
        out
    }

    /// Return `(job_seed, draws_taken)` for checkpoint serialization (`L74.D.4`).
    #[must_use]
    pub const fn raw_state(&self) -> (u64, u64) {
        (self.job_seed, self.draws_taken)
    }

    /// Base job seed recorded in the job metadata.
    #[must_use]
    pub const fn job_seed(&self) -> u64 {
        self.job_seed
    }

    /// Draw the next deterministic `u64` word.
    pub fn next_u64(&mut self) -> u64 {
        self.draws_taken = self.draws_taken.saturating_add(1);
        self.rng.next()
    }

    /// Draw a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        let [lo, hi, _, _, _, _, _, _] = self.next_u64().to_le_bytes();
        let raw = u16::from_le_bytes([lo, hi]);
        f32::from(raw) / 65536.0
    }

    /// Draw a uniform `f32` in `[-amplitude, amplitude)` using 16-bit exact step resolution.
    pub fn uniform_signed_f32(&mut self, amplitude: f32) -> f32 {
        let [lo, hi, _, _, _, _, _, _] = self.next_u64().to_le_bytes();
        let raw = u16::from_le_bytes([lo, hi]);
        let unit = (f32::from(raw) / 32768.0) - 1.0;
        unit * amplitude
    }

    /// Deterministically shuffle a slice in-place using Fisher-Yates and `fast_rands::RomuDuoJrRand`.
    pub fn shuffle_slice<T>(&mut self, items: &mut [T]) {
        let len = items.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            let rem = self.next_u64() % ((i + 1) as u64);
            let j = usize::try_from(rem).unwrap_or(0);
            items.swap(i, j);
        }
    }
}
