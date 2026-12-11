//! Large-M ($M > 8$) batched GEMM execution for dense MLP prefill (`L153.C.3`).

use flm_common::LayerIdx;
use flm_model::model::graph_weights::DenseWeights;
use gpu_compute::{CommandStream, Stage};

use super::{
    GpuChunkExecEnv, GpuPrefillScratch, MAX_UNFLUSHED_CHUNK_TOKENS, QmmSmallMDispatch,
    SMALL_M_MAX_BATCH, dispatch_qmm_small_m_cmd, flush_chunk_cmd_slice_and_poll_cancel,
};
use crate::{
    decode::helpers::{forward_params, map_compute_error},
    state::SessionState,
};

/// Context arguments for [`dispatch_dense_large_m`].
pub(super) struct DenseLargeMArgs<'a> {
    pub cmd: &'a mut CommandStream,
    pub env: &'a GpuChunkExecEnv<'a>,
    pub state: &'a SessionState,
    pub scratch: &'a GpuPrefillScratch,
    pub idx: LayerIdx,
    pub mlp_plan: flm_ops::registry::MatmulPlan,
    pub dense_weights: &'a DenseWeights,
    pub inter_u32: u32,
    pub inter_bytes: u64,
}

/// Dispatches large-M batched GEMM kernel for gate and up projections, then
/// steps through per-token SwiGLU and down projections (`L153.C.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if shape conversion or dispatch recording fails.
pub(super) fn dispatch_dense_large_m(args: DenseLargeMArgs<'_>) -> flm_common::Result<()> {
    let DenseLargeMArgs {
        cmd,
        env,
        state,
        scratch,
        idx,
        mlp_plan,
        dense_weights,
        inter_u32,
        inter_bytes,
    } = args;
    let model = env.model;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    let mut tile_start = 0usize;
    while tile_start < env.m_len {
        let tile_m = (env.m_len - tile_start).min(SMALL_M_MAX_BATCH);
        let tile_m_u32 = u32::try_from(tile_m)
            .map_err(|e| flm_common::Error::InvalidShape(format!("tile_m overflow: {e}")))?;
        if tile_start > 0 {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.copy_buffer_offsets(
            &scratch.m_in_batch_buf,
            (tile_start as u64) * env.hidden_bytes,
            &scratch.m_in_tile_buf,
            0,
            (tile_m as u64) * env.hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
        for (weights, out_buf) in [
            (&dense_weights.gate, &scratch.dense_gate_tile_buf),
            (&dense_weights.up, &scratch.dense_up_tile_buf),
        ] {
            dispatch_qmm_small_m_cmd(
                cmd,
                model,
                mlp_plan,
                flm_ops::registry::MatmulProjectionKind::Mlp,
                env.qmm_small_m_kernel,
                &QmmSmallMDispatch {
                    in_x: &scratch.m_in_tile_buf,
                    weights,
                    out_y: out_buf,
                    m_tokens: tile_m_u32,
                    out_features: inter_u32,
                    in_features: env.hidden_u32,
                },
            )?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        for m in 0..tile_m {
            let t = tile_start + m;
            let h_slice;
            let h_tok: &dyn gpu_compute::Binding = if scratch.h_tokens.len() <= 1 {
                h_slice = scratch
                    .token_h_binding(t, env.hidden_u32 as usize)
                    .map_err(|e| map_compute_error(model, &e))?;
                &h_slice
            } else if let Some(tok) = scratch.h_tokens.get(t) {
                tok
            } else {
                continue;
            };
            cmd.copy_buffer_offsets(
                &scratch.dense_gate_tile_buf,
                (m as u64) * inter_bytes,
                &scratch.dense_gate_tok_buf,
                0,
                inter_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
            cmd.copy_buffer_offsets(
                &scratch.dense_up_tile_buf,
                (m as u64) * inter_bytes,
                &scratch.dense_up_tok_buf,
                0,
                inter_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
            let mut params_t =
                forward_params(env.gpu, &state.model_state, model.hidden_clip, None, None);
            params_t.h_buf = h_tok;
            model.record_layer_dense_from_gate_up(
                cmd,
                &params_t,
                idx,
                &scratch.dense_gate_tok_buf,
                &scratch.dense_up_tok_buf,
            )?;
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            if env.m_len > MAX_UNFLUSHED_CHUNK_TOKENS
                && (t + 1).is_multiple_of(MAX_UNFLUSHED_CHUNK_TOKENS)
                && t + 1 < env.m_len
            {
                flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
            }
        }
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        tile_start += tile_m;
    }
    Ok(())
}
