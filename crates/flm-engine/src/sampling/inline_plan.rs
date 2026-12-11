#![forbid(unsafe_code)]
//! Inline GPU sampler route selection (`L164.C.1`).
//!
//! The decode step can draw its token on the device (repetition penalty, then `stochastic_sample`
//! for top-k, top-p, temperature and Gumbel-max, then the `sample_reduce` argmax) only when every
//! configured stage is expressible by those kernels. Anything else (`min_p`, `typical_p`,
//! `mirostat_v2`, or a caller that needs raw logits) reads the raw logits back and lets the shared
//! host chain select the token. [`InlineSamplingPlan`] is the one place that decision is made; the
//! recorder, the readback scheduler and the forward-pass binding builder all consult it.

use std::sync::atomic::Ordering;

use super::SamplingOptions;
use crate::state::GpuDecodeState;

/// Smallest deviation of a repetition penalty from `1.0` that changes logits.
pub(crate) const REPETITION_PENALTY_EPSILON: f32 = 1e-6;
/// Minimum sampling temperature passed to the device kernel, avoiding division by zero.
const MIN_DEVICE_TEMPERATURE: f32 = 1e-5;
/// Device `top_k` value meaning "disabled" (matches the host chain's `k == 0` no-op).
const DEVICE_TOP_K_DISABLED: u32 = 0;
/// Device `top_p` value meaning "disabled" (the host chain only truncates for `p < 1`).
const DEVICE_TOP_P_DISABLED: f32 = 1.0;

/// Why a decode step's token is selected by the host chain instead of the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostChainReason {
    /// Debug introspection, a schema constraint or a logits processor needs the raw logits.
    RawLogitsRequired,
    /// `min_p` truncation has no device kernel.
    MinP,
    /// Locally typical sampling has no device kernel.
    TypicalP,
    /// Mirostat v2 keeps host-side running state.
    MirostatV2,
}

/// Device stochastic draw parameters, in host-chain order: top-k, top-p, temperature, draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceStochasticParams {
    /// Temperature applied after truncation (clamped to `MIN_DEVICE_TEMPERATURE`).
    pub temperature: f32,
    /// Top-k cutoff (`0` disables).
    pub top_k: u32,
    /// Top-p cutoff over the top-k survivors (`1.0` disables).
    pub top_p: f32,
    /// Base request seed for the per-step Gumbel seed.
    pub seed: Option<u64>,
}

/// Which sampler selects the decode step's token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InlineSampler {
    /// Raw logits are read back and the host chain selects the token.
    HostChain(HostChainReason),
    /// The device argmax (`sample_reduce`) selects the token.
    DeviceArgmax,
    /// The device stochastic kernel perturbs the survivors and the device argmax selects the token.
    DeviceStochastic(DeviceStochasticParams),
}

/// The inline GPU sampling decision for one decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InlineSamplingPlan {
    /// Token selector.
    pub sampler: InlineSampler,
    /// Repetition penalty applied on the device before selection (never set for the host chain,
    /// which applies its own penalties to the raw logits).
    pub repetition_penalty: Option<f32>,
}

impl InlineSamplingPlan {
    /// Decide the sampler for `options`; `raw_logits_required` forces the host chain.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if `top_k` does not fit the device's `u32`.
    pub fn from_options(
        options: &SamplingOptions,
        raw_logits_required: bool,
    ) -> flm_common::Result<Self> {
        let host = |reason| Self {
            sampler: InlineSampler::HostChain(reason),
            repetition_penalty: None,
        };
        if raw_logits_required {
            return Ok(host(HostChainReason::RawLogitsRequired));
        }
        let repetition_penalty = options.repetition_penalty.filter(|&penalty| {
            penalty.is_finite()
                && penalty > 0.0
                && (penalty - 1.0).abs() >= REPETITION_PENALTY_EPSILON
        });
        let is_greedy = options.greedy
            || options.temperature <= 0.0
            || !options.temperature.is_finite()
            || options.top_k == Some(1);
        let sampler = if is_greedy {
            InlineSampler::DeviceArgmax
        } else if options
            .min_p
            .is_some_and(|p| p.is_finite() && p > 0.0 && p < 1.0)
        {
            return Ok(host(HostChainReason::MinP));
        } else if options
            .typical_p
            .is_some_and(|p| p.is_finite() && p > 0.0 && p < 1.0)
        {
            return Ok(host(HostChainReason::TypicalP));
        } else if options.mirostat_v2.is_some() {
            return Ok(host(HostChainReason::MirostatV2));
        } else {
            let top_k = options.top_k.map_or(Ok(DEVICE_TOP_K_DISABLED), |k| {
                u32::try_from(k).map_err(|err| {
                    flm_common::Error::InvalidShape(format!("top_k overflow: {err}"))
                })
            })?;
            InlineSampler::DeviceStochastic(DeviceStochasticParams {
                temperature: options.temperature.max(MIN_DEVICE_TEMPERATURE),
                top_k,
                top_p: options.top_p.unwrap_or(DEVICE_TOP_P_DISABLED),
                seed: options.seed,
            })
        };
        Ok(Self {
            sampler,
            repetition_penalty,
        })
    }

    /// Returns `true` only when `options` requires the host CPU sampler chain (`min_p`, `typical_p`, `mirostat_v2`).
    #[must_use]
    pub fn requires_host_logits(options: &SamplingOptions) -> bool {
        match Self::from_options(options, false) {
            Ok(plan) => matches!(plan.sampler, InlineSampler::HostChain(_)),
            Err(err) => {
                tracing::debug!(error = %err, "InlineSamplingPlan::from_options fallback to host logits");
                true
            }
        }
    }

    /// Decide the sampler for the session's current options and raw-logit requirements.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the session has no sampling options or `top_k` overflows.
    pub(crate) fn for_gpu(gpu: &GpuDecodeState) -> flm_common::Result<Self> {
        let raw_logits_required = gpu.debug_introspect_logits.load(Ordering::Relaxed)
            || gpu.cpu_logits_required.load(Ordering::Relaxed);
        Self::from_options(&gpu.sampling_options()?, raw_logits_required)
    }

    /// Whether the device selects the token (the host only adopts it).
    #[must_use]
    pub const fn samples_on_device(&self) -> bool {
        !matches!(self.sampler, InlineSampler::HostChain(_))
    }

    /// Whether the step records device sampling kernels beyond the plain argmax (repetition
    /// penalty or the stochastic draw), so the forward pass must not write the argmax token itself.
    #[must_use]
    pub const fn dispatches_device_sampler(&self) -> bool {
        self.repetition_penalty.is_some()
            || matches!(self.sampler, InlineSampler::DeviceStochastic(_))
    }

    /// Whether the step reads back only the 4-byte device token instead of the full logits.
    ///
    /// Step 0 of a plain argmax keeps the full readback: the host validates the prefill logits.
    #[must_use]
    pub const fn fast_token_readback(&self, is_step_zero: bool) -> bool {
        self.samples_on_device() && (!is_step_zero || self.dispatches_device_sampler())
    }
}

#[cfg(test)]
mod tests {
    use super::{HostChainReason, InlineSampler, InlineSamplingPlan, SamplingOptions};

    #[test]
    fn noop_min_p_and_typical_p_stay_on_inline_device_sampling() {
        let base = SamplingOptions {
            temperature: 0.7,
            top_k: Some(40),
            top_p: Some(0.95),
            greedy: false,
            ..Default::default()
        };
        for noop_min_p in [Some(0.0), Some(-0.1), Some(1.0), Some(1.5), Some(f32::NAN)] {
            let opts = SamplingOptions {
                min_p: noop_min_p,
                ..base
            };
            let plan = InlineSamplingPlan::from_options(&opts, false).expect("plan");
            assert!(
                matches!(plan.sampler, InlineSampler::DeviceStochastic(_)),
                "no-op min_p={noop_min_p:?} must stay on DeviceStochastic, got {plan:?}"
            );
            assert!(!InlineSamplingPlan::requires_host_logits(&opts));
            assert!(plan.samples_on_device());
        }
        for noop_typical_p in [
            Some(0.0),
            Some(-0.2),
            Some(1.0),
            Some(2.0),
            Some(f32::INFINITY),
        ] {
            let opts = SamplingOptions {
                typical_p: noop_typical_p,
                ..base
            };
            let plan = InlineSamplingPlan::from_options(&opts, false).expect("plan");
            assert!(
                matches!(plan.sampler, InlineSampler::DeviceStochastic(_)),
                "no-op typical_p={noop_typical_p:?} must stay on DeviceStochastic, got {plan:?}"
            );
            assert!(!InlineSamplingPlan::requires_host_logits(&opts));
        }

        let active_min_p = SamplingOptions {
            min_p: Some(0.1),
            ..base
        };
        let min_p_plan = InlineSamplingPlan::from_options(&active_min_p, false).expect("min_p");
        assert_eq!(
            min_p_plan.sampler,
            InlineSampler::HostChain(HostChainReason::MinP)
        );
        assert!(InlineSamplingPlan::requires_host_logits(&active_min_p));

        let active_typical_p = SamplingOptions {
            typical_p: Some(0.95),
            ..base
        };
        let typical_plan =
            InlineSamplingPlan::from_options(&active_typical_p, false).expect("typical_p");
        assert_eq!(
            typical_plan.sampler,
            InlineSampler::HostChain(HostChainReason::TypicalP)
        );
        assert!(InlineSamplingPlan::requires_host_logits(&active_typical_p));
    }
}
