//! Microbenchmarking and GPU kernel timestamp query profiling.

use std::collections::BTreeMap;

use flm_common::Result;
use flm_engine::{KernelStage, SessionState, decode_step_profiled};

/// Profile GPU decode kernels for one decode token using Vulkan timestamp queries on real weights.
///
/// Returns a map of kernel category names to elapsed milliseconds measured by GPU timestamp queries,
/// or `None` if the compute device does not support timestamp queries.
///
/// # Errors
/// Returns an error if session initialization or decode execution fails.
pub fn profile_decode_step_timestamps(
    model: &flm_model::model::Model,
) -> Result<Option<BTreeMap<String, f64>>> {
    if !model.context.caps().supports_timestamps {
        return Ok(None);
    }

    let mut session = SessionState::for_model(model);
    session.ensure_gpu_state(model)?;
    let mut logits = vec![0.0f32; model.config.vocab_size];
    let typed = decode_step_profiled(model, 1, &mut session, &mut logits)?;
    Ok(typed.as_ref().map(KernelStage::to_string_map))
}

/// Profile GPU decode kernels for one decode token using Vulkan timestamp queries on real weights.
///
/// Alias for [`profile_decode_step_timestamps`] conforming to L13.40.
///
/// # Errors
/// Returns an error if session initialization or decode execution fails.
pub fn record_decode_step_profile(
    model: &flm_model::model::Model,
) -> Result<Option<BTreeMap<String, f64>>> {
    profile_decode_step_timestamps(model)
}
