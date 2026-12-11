//! CPU reference decode execution fallback.

use flm_model::model::Model;

use crate::{
    decode::helpers::ensure_streaming_resources, state::SessionState, state_machine::StepOutput,
};

fn validate_cpu_decode_args(
    model: &Model,
    token: u32,
    state: &SessionState,
    output: &StepOutput<'_>,
) -> flm_common::Result<()> {
    if model.context.is_lost() {
        return Err(flm_common::Error::DeviceLost(
            "Vulkan compute device is lost".to_owned(),
        ));
    }
    let vocab_size = model.config.vocab_size;
    if token as usize >= vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "Token ID {token} is out of bounds for vocabulary size {vocab_size}"
        )));
    }
    if let StepOutput::Logits(slice) = output
        && slice.len() != vocab_size
    {
        return Err(flm_common::Error::InvalidShape(format!(
            "Output logits buffer length ({}) does not match model vocab size ({vocab_size})",
            slice.len()
        )));
    }
    let max_pos = model.config.max_position_embeddings;
    if max_pos > 0 && state.step >= max_pos {
        return Err(flm_common::Error::Tensor(format!(
            "Session step {} reaches or exceeds maximum position embeddings {}",
            state.step, max_pos
        )));
    }
    Ok(())
}

/// Execute CPU reference decode step for single token with explicit [`StepOutput`] mode.
///
/// # Errors
/// Returns [`flm_common::Error::DeviceLost`] if the compute context is lost,
/// [`flm_common::Error::InvalidShape`] if logits slice length does not match vocabulary size, or
/// [`flm_common::Error`] if execution or prefetch fails.
pub fn execute_cpu_decode_with_output(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    output: &mut StepOutput<'_>,
) -> flm_common::Result<()> {
    validate_cpu_decode_args(model, token, state, output)?;
    ensure_streaming_resources(model, state);
    state.step_memory_pressure(model)?;

    if !output.is_prefill_intermediate() {
        state.submit_oracle_features(model)?;

        if state.is_streaming_active() && (state.is_prerouter_staged() || state.oracle.is_some()) {
            state.trigger_prerouter_prefetch_all_with_model(model)?;
        }
    }

    if state.gpu_state.is_some() {
        state.model_state.sync_from_device_by_cache_len()?;
        state.device_state_dirty = crate::state::DeviceSyncState::Clean;
        state.gpu_state = None;
    }

    let token_slice = [token];
    let active_cv = crate::control_vector::active_control_vectors(model, state);
    match output {
        StepOutput::Logits(out_logits) => {
            if let Some(ref cv) = active_cv {
                crate::control_vector::forward_with_control_vectors(
                    model,
                    &token_slice,
                    &mut state.model_state,
                    Some(out_logits.as_mut_slice()),
                    Some(cv),
                )?;
            } else {
                model.forward(
                    &token_slice,
                    &mut state.model_state,
                    out_logits.as_mut_slice(),
                )?;
            }
            if out_logits
                .as_slice()
                .iter()
                .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY)
                || state.model_state.has_nan_after_step(token_slice.len())
            {
                state.handle_nan_poisoning();
                return Err(flm_common::Error::NanPoisoning(
                    "NaN detected in logits or model state during CPU decode".to_owned(),
                ));
            }
        }
        StepOutput::PrefillIntermediate => {
            if let Some(ref cv) = active_cv {
                crate::control_vector::forward_with_control_vectors(
                    model,
                    &token_slice,
                    &mut state.model_state,
                    None,
                    Some(cv),
                )?;
            } else {
                model.forward_layers_only(&token_slice, &mut state.model_state)?;
            }
            if state.model_state.has_nan_after_step(token_slice.len()) {
                state.handle_nan_poisoning();
                return Err(flm_common::Error::NanPoisoning(
                    "NaN detected in model state during intermediate CPU prefill step".to_owned(),
                ));
            }
        }
    }

    if let Some(coord) = state.coordinator_mut() {
        coord.end_token();
    }
    state.step += 1;
    state.token_history.push(token);
    if !output.is_prefill_intermediate() {
        state.stage_prerouter(model);
        state.trigger_prerouter_prefetch_all_with_model(model)?;
    }
    Ok(())
}

/// Execute CPU reference decode step for single token.
///
/// # Errors
/// Returns [`flm_common::Error::DeviceLost`] if the compute context is lost, or
/// [`flm_common::Error`] if execution or prefetch fails.
pub fn execute_cpu_decode(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let mut output = StepOutput::from_slice(out_logits);
    execute_cpu_decode_with_output(model, token, state, &mut output)
}
