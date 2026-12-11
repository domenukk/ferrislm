//! Sources the [`MatmulPlanTelemetry`] of a benchmark run from the engine's own trace records
//! (`docs/design/llama_cpp_parity.md` §2.2, §8.5, `L148.D.1`).
//!
//! Nothing here resolves a plan: the prefill plan is read from the
//! `GpuPrefillTraceEvent::MatmulPlanSelected` the batched prefill emitted, the decode plan from the
//! `GpuMatmulTraceEvent::MatmulPlanSelected` events the projection dispatchers emitted, the
//! `quantize_q8_1` count from the primary [`gpu_compute::CommandStream`] histogram, and the
//! cooperative-matrix tier from the probed [`gpu_compute::DeviceCaps`]. A run that produced no
//! record yields [`Measured::Unavailable`] with a named reason.

use flm_engine::{
    SessionState,
    prefill::gpu_batched::{GpuPrefillTraceEvent, last_gpu_prefill_trace},
};
use flm_ops::registry::{GpuMatmulTraceEvent, clear_gpu_matmul_trace, gpu_matmul_trace};

use super::{
    mpr::Measured,
    types::{
        CoopmatTier, MATMUL_PLAN_REASON_NO_COMMAND_STREAM, MATMUL_PLAN_REASON_NO_DECODE_TRACE,
        MATMUL_PLAN_REASON_NO_PREFILL_TRACE, MatmulPlanTelemetry, MeasuredMatmulPlan,
    },
};

/// Plan and `quantize_q8_1` dispatch count captured immediately after the timed prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrefillPlanSample {
    /// Last `MatmulPlanSelected` event of the timed prefill.
    pub(crate) plan: Measured<MeasuredMatmulPlan>,
    /// `quantize_q8_1` dispatches in the last prefill command buffer.
    pub(crate) q8_1_quantize_dispatches: Measured<u64>,
}

/// Reads the prefill plan and `quantize_q8_1` dispatch count off the session after `prefill` returned.
///
/// Must run before the first decode step: the decode state machine re-opens the primary
/// [`gpu_compute::CommandStream`], which resets its dispatch histogram.
pub(crate) fn sample_prefill_plan(session: &SessionState) -> PrefillPlanSample {
    let plan = last_gpu_prefill_trace()
        .iter()
        .rev()
        .find_map(|event| match event {
            GpuPrefillTraceEvent::MatmulPlanSelected { chunk_len, plan } => {
                Some(MeasuredMatmulPlan {
                    plan: (*plan).into(),
                    m_tokens: *chunk_len,
                })
            }
            _ => None,
        })
        .map_or_else(
            || Measured::Unavailable {
                reason: MATMUL_PLAN_REASON_NO_PREFILL_TRACE.to_owned(),
            },
            Measured::Value,
        );
    let q8_1_quantize_dispatches = session.cmd_primary_owned.as_ref().map_or_else(
        || Measured::Unavailable {
            reason: MATMUL_PLAN_REASON_NO_COMMAND_STREAM.to_owned(),
        },
        |stream| {
            let count =
                stream.dispatch_count_for(flm_ops::kernels::q8_1::ID_QUANTIZE_Q8_1.as_str());
            Measured::Value(count as u64)
        },
    );
    PrefillPlanSample {
        plan,
        q8_1_quantize_dispatches,
    }
}

/// Clears the thread-local GPU matmul trace so the decode loop's events can be read in isolation.
pub(crate) fn begin_decode_plan_capture() {
    clear_gpu_matmul_trace();
}

/// Reads the last `MatmulPlanSelected` event the decode loop recorded since [`begin_decode_plan_capture`].
pub(crate) fn sample_decode_plan() -> Measured<MeasuredMatmulPlan> {
    gpu_matmul_trace()
        .iter()
        .rev()
        .find_map(|event| match event {
            GpuMatmulTraceEvent::MatmulPlanSelected { m_tokens, plan, .. } => {
                Some(MeasuredMatmulPlan {
                    plan: (*plan).into(),
                    m_tokens: *m_tokens,
                })
            }
            GpuMatmulTraceEvent::WeightBytesUploaded { .. } => None,
        })
        .map_or_else(
            || Measured::Unavailable {
                reason: MATMUL_PLAN_REASON_NO_DECODE_TRACE.to_owned(),
            },
            Measured::Value,
        )
}

/// Assembles the report field from the three per-phase samples and the probed device caps.
pub(crate) fn assemble_matmul_plan_telemetry(
    prefill: PrefillPlanSample,
    decode: Measured<MeasuredMatmulPlan>,
    caps: &gpu_compute::DeviceCaps,
) -> MatmulPlanTelemetry {
    MatmulPlanTelemetry {
        prefill: prefill.plan,
        decode,
        coopmat_tier: Measured::Value(CoopmatTier::from_caps(caps)),
        q8_1_quantize_dispatches: prefill.q8_1_quantize_dispatches,
    }
}
