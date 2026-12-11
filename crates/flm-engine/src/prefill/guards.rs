//! Session-state guards shared by the prefill paths: the `max_position_embeddings` limit, GPU
//! decode state creation after a host-side prefill, and rollback of an uncommitted chunk.

use flm_model::model::Model;

use crate::state::SessionState;

/// Fail when appending `new_tokens` to `cached_tokens` exceeds `max_position_embeddings`
/// (`0` means unlimited). Applies to every prefill path (GPU, CPU and multimodal).
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] when the limit would be exceeded.
pub(crate) fn ensure_within_max_positions(
    model: &Model,
    cached_tokens: usize,
    new_tokens: usize,
) -> flm_common::Result<()> {
    let max_pos = model.config.max_position_embeddings;
    let required_seq_len = cached_tokens.saturating_add(new_tokens);
    if max_pos > 0 && required_seq_len > max_pos {
        return Err(flm_common::Error::InvalidShape(format!(
            "prefill token sequence length ({required_seq_len}) exceeds max_position_embeddings \
             ({max_pos})"
        )));
    }
    Ok(())
}

/// Whether `model` executes on the host CPU device (or uses runtime extensions / compact
/// `BonsaiTernary` tiles / sub-64 dimensions that route through `Model::forward`/`step_token`
/// instead of 64-group `GraphWeights` GPU decode state).
pub(crate) fn is_cpu_device(model: &Model) -> bool {
    if model.has_runtime_extensions()
        || model
            .context
            .as_ref()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some()
        || model.context.caps().max_workgroup_invocations
            < gpu_compute::caps::MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP
    {
        return true;
    }
    let has_affine8_or_device_weights = model.lm_head.is_non_affine4()
        || model.lm_head.device_weights.is_some()
        || model.word_embeddings.is_non_affine4()
        || model.word_embeddings.device_weights.is_some();
    let min_dim_align = if has_affine8_or_device_weights {
        flm_quant::BYTES_PER_U32
    } else {
        flm_ops::kernels::qgemm::QUANT_GROUP_SIZE
    };
    !model.config.hidden_size.is_multiple_of(min_dim_align)
        || !model.config.intermediate_size.is_multiple_of(min_dim_align)
}

/// Create GPU decode state after a host-side prefill so decode can continue on the device.
///
/// On the CPU device the session switches to CPU decode (`force_cpu`); on a GPU device a failure
/// is returned instead of silently decoding on a session without device state.
///
/// # Errors
/// Returns the [`flm_common::Error`] of [`SessionState::ensure_gpu_state`] on a GPU device.
pub(crate) fn ensure_gpu_state_after_host_prefill(
    model: &Model,
    state: &mut SessionState,
) -> flm_common::Result<()> {
    if is_cpu_device(model) {
        state.force_cpu = true;
        return Ok(());
    }
    let _gpu = state.ensure_gpu_state(model)?;
    Ok(())
}

/// Session bookkeeping captured before a chunk so a failed chunk can be undone.
#[derive(Debug)]
pub(crate) struct ChunkRollback {
    cache_lens: Vec<Option<usize>>,
    step: usize,
    history_len: usize,
}

impl ChunkRollback {
    /// Capture attention cache lengths, `step` and `token_history` length.
    pub(crate) fn capture(state: &SessionState) -> Self {
        Self {
            cache_lens: state.model_state.attention_cache_lens(),
            step: state.step,
            history_len: state.token_history.len(),
        }
    }

    /// Drop everything the chunk appended to the attention caches, `step` and `token_history`.
    /// Recurrent (KDA) state has no rollback and must be treated as poisoned by the caller's error.
    pub(crate) fn restore(&self, state: &mut SessionState) {
        state
            .model_state
            .truncate_attention_caches(&self.cache_lens);
        state.step = self.step;
        state.token_history.truncate(self.history_len);
        state.bump_history_epoch();
    }
}
