//! Gemma 4 PLE layer loop, chunk tail finalization, cross-layer lookahead prefetching,
//! and public `run_gpu_batched*` entry points for [`ChunkedPrefill`].

use std::sync::Arc;

use flm_common::LayerIdx;
use flm_model::{
    MlpModule,
    model::{Model, graph_weights::MlpWeights},
};
use gpu_compute::{CommandStream, Stage, TypedBuffer};

use super::{
    gpu_batched::{
        BYTES_PER_F32, ChunkEmbeddingSource, GpuPrefillScratch, GpuPrefillTraceEvent,
        clear_last_gpu_prefill_trace, flush_chunk_cmd_slice_and_poll_cancel, poll_mid_chunk_cancel,
        record_chunk_embed_or_copy, record_chunk_layer_attention, record_chunk_layer_mlp,
        record_gpu_prefill_trace_event,
    },
    gpu_batched_gemma4::{
        Gemma4PleLayerLoopArgs, execute_gemma4_ple_layer_loop_gpu,
        gemma4_requires_per_token_gpu_prefill, run_per_token_gpu_prefill,
    },
    gpu_batched_mlp::PrefillChunkPositions,
    ondemand::{
        compute_session_resident_ratio, execute_whole_layer_streamed_moe,
        has_cold_partition_prefetch_budget, is_prefill_prerouter_enabled,
        issue_boundary_cold_partition_lookahead, record_ondemand_upload_delta,
        will_use_whole_layer_streamed_moe,
    },
};
use crate::{
    GpuDecodeState,
    decode::helpers::{forward_params, map_compute_error, try_ensure_streaming_resources},
    prefill::{
        ChunkedPrefill, PrefillRegime, SMALL_M_MAX_BATCH, chunked::PrefillLayerStage,
        gpu_batched_mlp::GpuChunkExecEnv,
    },
    state::SessionState,
    state_machine::slots::is_state_layer_window_bindable,
};

pub(super) fn finalize_gpu_chunk_tail(
    model: &Model,
    gpu: &GpuDecodeState,
    state: &mut SessionState,
    hidden_dim: usize,
    final_logits: Option<&mut [f32]>,
) -> flm_common::Result<()> {
    let Some(out_logits) = final_logits else {
        return Ok(());
    };
    if let Some(coord) = &mut state.coordinator {
        coord.end_token();
        let calls = coord.residency().metrics().end_token_calls;
        record_gpu_prefill_trace_event(GpuPrefillTraceEvent::PrefillEndTokenCalled {
            total_end_token_calls: calls,
        });
    }
    if state.model_state.last_hidden.len() != hidden_dim {
        state.model_state.last_hidden.resize(hidden_dim, 0.0);
    }
    gpu.h_buf
        .read_into(&mut state.model_state.last_hidden)
        .map_err(|e| map_compute_error(model, &e))?;
    if model.has_prerouter() && is_prefill_prerouter_enabled(state) {
        let device_preds = if let Some(prerouter_stage) = gpu.prerouter.as_ref() {
            Some(prerouter_stage.read_predictions()?)
        } else {
            None
        };
        state.finalize_prefill_decode_step0_predictions(model, device_preds.as_deref())?;
    }
    crate::state::validate_full_vocab_out_logits_buf(model, gpu)?;
    if gpu.out_logits_buf.len() != out_logits.len() {
        return Err(flm_common::Error::InvalidShape(format!(
            "finalize_gpu_chunk_tail: gpu.out_logits_buf length ({}) does not match out_logits length ({})",
            gpu.out_logits_buf.len(),
            out_logits.len(),
        )));
    }
    gpu.out_logits_buf
        .read_into(out_logits)
        .map_err(|e| map_compute_error(model, &e))?;
    Ok(())
}

/// Copies the chunk's last-token hidden state into `gpu.h_buf` and, when logits are requested,
/// records the LM head (plus the fallback device prerouter pass when no per-layer boundary head ran).
fn record_chunk_last_hidden_and_head(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    wants_logits: bool,
    any_device_lookahead_recorded: bool,
) -> flm_common::Result<()> {
    let (model, gpu, m_len, hidden_bytes) = (env.model, env.gpu, env.m_len, env.hidden_bytes);
    let min_align = model
        .context
        .caps()
        .min_storage_buffer_offset_alignment
        .max(16);
    let last_idx = m_len.saturating_sub(1);
    let last_offset = (last_idx as u64) * env.hidden_bytes;
    let last_h_slice;
    let compute_src: Option<&dyn gpu_compute::Binding> = if scratch.h_tokens.len() > 1 {
        match scratch.h_tokens.get(last_idx) {
            Some(b) => Some(b),
            None => None,
        }
    } else if last_offset.is_multiple_of(min_align) {
        last_h_slice = scratch
            .token_h_binding(last_idx, model.config.hidden_size)
            .map_err(|e| map_compute_error(model, &e))?;
        Some(&last_h_slice)
    } else {
        None
    };
    if let Some(src_h) = compute_src {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        let write_kernel =
            flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(cmd.device())?;
        let write_params = flm_ops::kernels::kv_precision::KvCacheWriteF32Params {
            num_elements: env.hidden_u32,
            dst_offset_a: 0,
            dst_offset_b: 0,
            write_second: 0,
        };
        let wg_x = env
            .hidden_u32
            .div_ceil(flm_ops::kernels::kv_precision::KV_CACHE_WRITE_WORKGROUP_SIZE);
        cmd.dispatch_with(
            write_kernel.as_ref(),
            gpu_compute::Dispatch::x(wg_x),
            &[src_h, src_h, &gpu.h_buf],
            bytemuck::bytes_of(&write_params),
        )
        .and_then(|()| cmd.barrier_compute())
        .map_err(|e| map_compute_error(model, &e))?;
    } else {
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.copy_buffer_offsets(
            &scratch.h_batch_buf,
            last_offset,
            &gpu.h_buf,
            0,
            hidden_bytes,
        )
        .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
        .map_err(|e| map_compute_error(model, &e))?;
    }

    if wants_logits {
        let params_head = forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
        model.record_head(cmd, &params_head)?;
        if !any_device_lookahead_recorded
            && is_prefill_prerouter_enabled(state)
            && let Some(prerouter_stage) = gpu.prerouter.as_ref()
        {
            prerouter_stage.record(cmd, &gpu.kernels, &gpu.h_buf)?;
        }
    }
    Ok(())
}

fn resolve_chunk_layer_moe_flags(
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    idx: LayerIdx,
    is_final_chunk: bool,
) -> flm_common::Result<(bool, bool, bool, bool, bool)> {
    let (model, gpu, layer_idx) = (env.model, env.gpu, idx.get());
    let layer = model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let layer_weights = gpu.weights.layer(idx)?;
    let is_moe_layer = matches!(layer.mlp, MlpModule::Moe(_));
    let is_streaming_moe = is_moe_layer
        && (state.is_streaming_active()
            || matches!(&layer_weights.mlp, MlpWeights::Moe(mw) if mw.is_streaming));
    let single_chunk_pool = is_state_layer_window_bindable(state, idx);
    let is_layer_fully_resident = is_moe_layer
        && (state.is_fully_resident
            || state.is_layer_hit_guaranteed(model, idx)
            || !is_streaming_moe
            || (single_chunk_pool
                && state.residency().is_some_and(|res| {
                    res.is_fully_resident()
                        || res.is_layer_fully_resident(layer_idx)
                        || (res.device_lut().stride() > 0
                            && !res
                                .device_lut()
                                .has_any_miss_in_layer(idx, model.config.num_experts))
                })));
    let next_is_streaming_moe = is_final_chunk
        && state.is_streaming_active()
        && !state.is_layer_hit_guaranteed(model, LayerIdx::new(layer_idx + 1))
        && has_cold_partition_prefetch_budget(model, state, layer_idx);
    let needs_pre_mlp_flush = (is_moe_layer && !is_layer_fully_resident) || next_is_streaming_moe;
    Ok((
        is_moe_layer,
        is_streaming_moe,
        is_layer_fully_resident,
        next_is_streaming_moe,
        needs_pre_mlp_flush,
    ))
}

const ANDROID_MULTI_CHUNK_MOE_MAX_UNFLUSHED_TOKEN_LAYERS: usize = 64;
const ANDROID_MOE_MAX_UNFLUSHED_TOKEN_LAYERS: usize = 512;
const DESKTOP_MAX_UNFLUSHED_TOKEN_LAYERS: usize = 2048;

fn update_and_flush_unflushed_layer_budget(
    cmd: &mut CommandStream,
    model: &Model,
    state: &SessionState,
    (layer_idx, m_len, layer_attn_ops, max_unflushed_attn_ops): (usize, usize, u64, u64),
    (has_any_moe_layer, flushed_pre_mlp, gtt_max_layers): (bool, bool, Option<usize>),
    (unflushed_token_layers, unflushed_attn_elem_ops, unflushed_gtt_layers): (
        &mut usize,
        &mut u64,
        &mut usize,
    ),
) -> flm_common::Result<()> {
    let attention_flushed_mid_layer = layer_attn_ops > 0
        && (m_len > super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS
            || layer_attn_ops >= max_unflushed_attn_ops);
    *unflushed_token_layers = if flushed_pre_mlp || attention_flushed_mid_layer {
        m_len
    } else {
        unflushed_token_layers.saturating_add(m_len)
    };
    *unflushed_gtt_layers = if flushed_pre_mlp || attention_flushed_mid_layer {
        1
    } else {
        unflushed_gtt_layers.saturating_add(1)
    };
    *unflushed_attn_elem_ops = if flushed_pre_mlp {
        0
    } else if attention_flushed_mid_layer {
        if m_len > super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS {
            0
        } else {
            max_unflushed_attn_ops
        }
    } else {
        unflushed_attn_elem_ops.saturating_add(layer_attn_ops)
    };
    let is_multi_chunk_moe = has_any_moe_layer
        && state
            .slot_pool()
            .is_some_and(|p| p.num_slots() > p.slots_per_chunk());
    let is_android_spirv = cfg!(target_os = "android") && model.context.supports_spirv();
    let max_unflushed_token_layers = if is_android_spirv && is_multi_chunk_moe {
        ANDROID_MULTI_CHUNK_MOE_MAX_UNFLUSHED_TOKEN_LAYERS
    } else if is_android_spirv {
        ANDROID_MOE_MAX_UNFLUSHED_TOKEN_LAYERS
    } else {
        DESKTOP_MAX_UNFLUSHED_TOKEN_LAYERS
    };
    let hit_gtt_layer_cap = gtt_max_layers.is_some_and(|cap| *unflushed_gtt_layers >= cap);
    if (*unflushed_token_layers >= max_unflushed_token_layers
        || *unflushed_attn_elem_ops >= max_unflushed_attn_ops
        || hit_gtt_layer_cap)
        && layer_idx + 1 < model.layers.len()
    {
        flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        *unflushed_token_layers = 0;
        *unflushed_attn_elem_ops = 0;
        *unflushed_gtt_layers = 0;
    }
    Ok(())
}

fn dispatch_chunk_layer_mlp_adaptive(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    idx: LayerIdx,
    (is_layer_fully_resident, is_streaming_moe, record_host_boundary_topk): (bool, bool, bool),
    chunk_resident_ratio: f64,
) -> flm_common::Result<()> {
    let run_whole_layer = is_streaming_moe
        && !is_layer_fully_resident
        && will_use_whole_layer_streamed_moe(env, state, scratch, idx, chunk_resident_ratio);
    if run_whole_layer
        && let Some(MlpModule::Moe(moe)) = env.model.layers.get(idx.get()).map(|l| &l.mlp)
    {
        return execute_whole_layer_streamed_moe(
            cmd,
            env,
            state,
            scratch,
            idx,
            moe,
            record_host_boundary_topk,
        );
    }
    if is_streaming_moe && !is_layer_fully_resident {
        return record_ondemand_upload_delta(state, |st| {
            record_chunk_layer_mlp(
                cmd,
                env,
                st,
                scratch,
                idx,
                is_layer_fully_resident,
                is_streaming_moe,
            )
        });
    }
    record_chunk_layer_mlp(
        cmd,
        env,
        state,
        scratch,
        idx,
        is_layer_fully_resident,
        is_streaming_moe,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillLookaheadScope {
    /// Production default: evaluate prerouter strictly once on the final prompt chunk boundary (`L192.C`).
    BoundaryOnly,
    /// Layer-hook instrumentation: also seed empty cold slots at intermediate chunk boundaries (`L100.D.2`).
    ChunkColdSlots,
}

fn execute_standard_prefill_layer_loop<F>(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    (is_final_chunk, allow_lookahead): (bool, bool),
    on_layer_stage: &mut F,
) -> flm_common::Result<bool>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let (model, gpu, m_len, hidden_dim) =
        (env.model, env.gpu, env.m_len, env.model.config.hidden_size);
    let has_any_moe_layer = model
        .layers
        .iter()
        .any(|l| matches!(l.mlp, MlpModule::Moe(_)));
    let chunk_resident_ratio = compute_session_resident_ratio(model, state);
    let prerouter_enabled = state.is_streaming_active() && is_prefill_prerouter_enabled(state);
    let max_unflushed_attn_ops = super::gpu_batched_gqa::max_unflushed_attn_elem_ops();
    let gtt_max_layers = crate::state::resolve_discrete_gtt_max_layers_per_submit(
        model,
        &gpu.weights,
        state.slot_pool(),
        m_len,
    );
    let mut unflushed_token_layers = 0usize;
    let mut unflushed_attn_elem_ops = 0u64;
    let mut unflushed_gtt_layers = 0usize;
    let mut residency_lut_synced = false;
    let mut any_device_lookahead_recorded = false;

    for layer_idx in 0..model.layers.len() {
        poll_mid_chunk_cancel()?;
        let idx = LayerIdx::new(layer_idx);
        let layer_attn_ops = super::gpu_batched_gqa::estimate_layer_attention_elem_ops(
            model, layer_idx, state.step, m_len,
        );
        if unflushed_attn_elem_ops > 0
            && unflushed_attn_elem_ops.saturating_add(layer_attn_ops.min(max_unflushed_attn_ops))
                > max_unflushed_attn_ops
        {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
            unflushed_token_layers = 0;
            unflushed_attn_elem_ops = 0;
            unflushed_gtt_layers = 0;
        }
        if state.is_streaming_active()
            && let Some(coord_mut) = state.coordinator_mut()
        {
            coord_mut.complete_layer_prefetches(idx).map_err(|e| {
                flm_common::Error::Compute(format!("complete_layer_prefetches: {e}"))
            })?;
        }
        let (
            is_moe_layer,
            is_streaming_moe,
            is_layer_fully_resident,
            wants_cold_lookahead,
            needs_pre_mlp_flush,
        ) = resolve_chunk_layer_moe_flags(env, state, idx, allow_lookahead)?;

        if is_streaming_moe
            && is_layer_fully_resident
            && !residency_lut_synced
            && let Some(residency) = state.residency()
        {
            gpu.sync_residency_lut(residency.device_lut())?;
            residency_lut_synced = true;
        }

        record_chunk_layer_attention(
            cmd,
            env,
            state,
            scratch,
            idx,
            is_moe_layer,
            is_streaming_moe,
        )?;

        let device_boundary_recorded =
            if prerouter_enabled && let Some(prerouter_stage) = gpu.prerouter.as_ref() {
                let boundary_in = crate::prerouter_device::BoundaryLayerPrerouterInput {
                    owner_layer: layer_idx,
                    is_owner_moe: is_moe_layer,
                    m_in_batch: &scratch.m_in_batch_buf,
                    m_in_tokens: &scratch.m_in_tokens,
                    m_in_align_scratch: &scratch.m_in_tile_buf,
                    indices_tokens: &scratch.indices_tokens,
                    router_tok_stride: scratch.router_tok_stride_elements,
                    m_len,
                    out_chunk_predictions: &scratch.chunk_predictions_buf,
                    moe_topk_idx: &gpu.moe_topk_idx,
                    prev_token_topk_idx: &gpu.prev_token_topk_idx,
                    evaluate_head: is_final_chunk || wants_cold_lookahead,
                };
                prerouter_stage.record_boundary_layer_prerouter(cmd, &gpu.kernels, &boundary_in)?
            } else {
                false
            };
        if device_boundary_recorded {
            any_device_lookahead_recorded = true;
        }

        if needs_pre_mlp_flush {
            crate::inc_prefill_host_syncs();
            cmd.submit_async()
                .and_then(|()| cmd.wait())
                .and_then(|()| cmd.reset())
                .map_err(|e| map_compute_error(model, &e))?;
        }

        let lookahead_scheduled = if wants_cold_lookahead {
            issue_boundary_cold_partition_lookahead(
                model,
                state,
                scratch,
                layer_idx,
                m_len,
                hidden_dim,
                device_boundary_recorded,
            )?
        } else {
            0
        };

        on_layer_stage(
            PrefillLayerStage::BeforeMlp {
                layer_idx,
                lookahead_scheduled,
            },
            state,
        );
        dispatch_chunk_layer_mlp_adaptive(
            cmd,
            env,
            state,
            scratch,
            idx,
            (
                is_layer_fully_resident,
                is_streaming_moe,
                is_final_chunk && prerouter_enabled,
            ),
            chunk_resident_ratio,
        )?;
        record_gpu_prefill_trace_event(GpuPrefillTraceEvent::LayerFinishDispatchRecorded {
            layer_idx,
        });
        on_layer_stage(PrefillLayerStage::AfterMlp { layer_idx }, state);
        update_and_flush_unflushed_layer_budget(
            cmd,
            model,
            state,
            (layer_idx, m_len, layer_attn_ops, max_unflushed_attn_ops),
            (has_any_moe_layer, needs_pre_mlp_flush, gtt_max_layers),
            (
                &mut unflushed_token_layers,
                &mut unflushed_attn_elem_ops,
                &mut unflushed_gtt_layers,
            ),
        )?;
    }
    Ok(any_device_lookahead_recorded)
}

pub(super) fn execute_gpu_layer_loop_chunk<F>(
    env: &GpuChunkExecEnv<'_>,
    (chunk, embed_src, lookahead_scope): (&[u32], ChunkEmbeddingSource<'_>, PrefillLookaheadScope),
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    final_logits: Option<&mut [f32]>,
    on_layer_stage: &mut F,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let (model, gpu, m_len, hidden_dim) =
        (env.model, env.gpu, env.m_len, env.model.config.hidden_size);
    let is_final_chunk = final_logits.is_some();
    let allow_lookahead =
        is_final_chunk || lookahead_scope == PrefillLookaheadScope::ChunkColdSlots;
    let mut cmd = state
        .cmd_primary_owned
        .take()
        .unwrap_or_else(|| CommandStream::new(Arc::clone(&model.context)));
    let rollback = crate::prefill::guards::ChunkRollback::capture(state);
    let run_result = (|| -> flm_common::Result<()> {
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        let scale_embeddings = matches!(embed_src, ChunkEmbeddingSource::GatherTokens);
        record_chunk_embed_or_copy(&mut cmd, env, scratch, chunk, embed_src)?;
        let any_device_lookahead_recorded = if let Some(ref gemma4_ext) = model.gemma4_ext {
            execute_gemma4_ple_layer_loop_gpu(Gemma4PleLayerLoopArgs {
                cmd: &mut cmd,
                env,
                gemma4_ext,
                chunk,
                scale_embeddings,
                state,
                scratch,
                on_layer_stage,
            })?;
            false
        } else {
            execute_standard_prefill_layer_loop(
                &mut cmd,
                env,
                state,
                scratch,
                (is_final_chunk, allow_lookahead),
                on_layer_stage,
            )?
        };

        record_chunk_last_hidden_and_head(
            &mut cmd,
            env,
            state,
            scratch,
            is_final_chunk,
            any_device_lookahead_recorded,
        )?;

        crate::inc_prefill_host_syncs();
        cmd.submit_async()
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.wait().map_err(|e| map_compute_error(model, &e))?;
        if let Some(ref mla_batch) = scratch.mla_batch {
            mla_batch.clear_retired_expanded_kv();
        }

        if model.hidden_clip.is_some() {
            gpu.clip_counter_buf
                .write(&[0u32])
                .map_err(|e| map_compute_error(model, &e))?;
        }

        state.step += m_len;
        state.token_history.extend_from_slice(chunk);
        state.mark_device_state_dirty();

        finalize_gpu_chunk_tail(model, gpu, state, hidden_dim, final_logits)?;
        Ok(())
    })();

    state.cmd_primary_owned = Some(cmd);
    if let Err(ref err) = run_result {
        tracing::debug!(error = %err, "Rolling back GPU prefill chunk state after error");
        rollback.restore(state);
    }
    run_result
}

/// Execute `ChunkedPrefill::run_gpu_batched` across all `0..model.layers.len` layers on `ComputeDevice` (`L83.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU kernel compilation, command recording, or buffer readback fails.
pub fn run_gpu_batched_impl(
    driver: ChunkedPrefill,
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let hook = crate::prefill::chunked::noop_prefill_layer_hook;
    run_gpu_batched_with_output_and_hook(
        driver,
        model,
        (tokens, None, None),
        state,
        (Some(out_logits), PrefillLookaheadScope::BoundaryOnly),
        hook,
    )
}

/// Execute intermediate multi-token GPU prefill chunks without computing `lm_head`, reading back
/// logits, or staging/triggering step-0 prerouter prefetches.
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU kernel compilation, command recording, or residency resolution fails.
pub fn run_gpu_batched_intermediate_impl(
    driver: ChunkedPrefill,
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
) -> flm_common::Result<()> {
    let hook = crate::prefill::chunked::noop_prefill_layer_hook;
    run_gpu_batched_with_output_and_hook(
        driver,
        model,
        (tokens, None, None),
        state,
        (None, PrefillLookaheadScope::BoundaryOnly),
        hook,
    )
}

/// Execute `ChunkedPrefill::run_gpu_batched_with_hook` across all `0..model.layers.len` layers on `ComputeDevice` (`L100.D.1`, `L100.D.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU kernel compilation, command recording, or buffer readback fails.
pub fn run_gpu_batched_with_hook_impl<F>(
    driver: ChunkedPrefill,
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: &mut [f32],
    on_layer_stage: F,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let out = Some(out_logits);
    run_gpu_batched_with_output_and_hook(
        driver,
        model,
        (tokens, None, None),
        state,
        (out, PrefillLookaheadScope::ChunkColdSlots),
        on_layer_stage,
    )
}

/// Execute multi-token GPU batched prefill directly from a device-resident `[total_tokens, hidden_size]`
/// embedding buffer without any host bounce or CPU `forward_with_embeddings` fallback (`L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU execution fails.
pub(crate) fn run_gpu_batched_with_device_embeddings(
    driver: ChunkedPrefill,
    model: &Model,
    tokens: &[u32],
    embeddings_gpu: &flm_ops::tensor::GpuTensor,
    mrope_spec: Option<(&[[u32; 3]], [u32; 3])>,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let hook = crate::prefill::chunked::noop_prefill_layer_hook;
    run_gpu_batched_with_output_and_hook(
        driver,
        model,
        (tokens, Some(embeddings_gpu), mrope_spec),
        state,
        (Some(out_logits), PrefillLookaheadScope::BoundaryOnly),
        hook,
    )
}

type ReplayedChunkSchedule = (
    flm_ops::registry::MatmulPlan,
    Option<Vec<flm_ops::registry::MatmulPlan>>,
);

fn compute_chunk_layer_plans(
    model: &Model,
    state: &SessionState,
    chunk_len: usize,
) -> Vec<flm_ops::registry::MatmulPlan> {
    model
        .layers
        .iter()
        .enumerate()
        .map(|(layer_idx, layer)| {
            let group_size = match &layer.mlp {
                MlpModule::Dense(dense) => dense.gate_proj.group_size,
                MlpModule::Moe(moe) => moe.shared_gate_proj.group_size,
            };
            let scheme = flm_common::WeightScheme::Affine4 {
                group: group_size.max(flm_model::constants::QUANT_GROUP_SIZE),
            };
            crate::prefill::resolve_prefill_mlp_plan(state, Some(layer_idx), chunk_len, scheme)
        })
        .collect()
}

fn resolve_chunk_matmul_plan(
    model: &Model,
    gpu: &GpuDecodeState,
    state: &SessionState,
    chunk_idx: usize,
    chunk_len: usize,
) -> flm_common::Result<ReplayedChunkSchedule> {
    let chunk_size_nz = crate::prefill::PrefillChunkSize::new(chunk_len).map_err(|err| {
        flm_common::Error::InvalidArgument(format!(
            "Invalid non-zero chunk size for prefill chunk {chunk_idx}: {err}"
        ))
    })?;
    let chunk_plan = model.lm_head.matmul_plan(&gpu.kernels, chunk_size_nz.get());
    let layer_plans = compute_chunk_layer_plans(model, state, chunk_len);
    if let Some(&gate_plan) = layer_plans.first() {
        tracing::trace!(
            chunk_len,
            chunk_plan = chunk_plan.as_str(),
            gate_plan = gate_plan.as_str(),
            "selected GPU prefill MatmulPlan"
        );
    }
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::MatmulPlanSelected {
        chunk_len,
        plan: chunk_plan,
    });
    Ok((chunk_plan, Some(layer_plans)))
}

fn resolve_small_m_prefill_kernels(
    model: &Model,
    gpu: &GpuDecodeState,
    tile_m_u32: u32,
    quant_group_size_u32: u32,
) -> flm_common::Result<(
    Arc<dyn gpu_compute::ComputeKernel>,
    Arc<dyn gpu_compute::ComputeKernel>,
)> {
    if model.context.as_any().is::<flm_ops::CpuDevice>() {
        Ok((
            gpu.kernels
                .qmm_small_m_variant(tile_m_u32, quant_group_size_u32)?,
            gpu.kernels
                .gather_qmm_small_m_variant(tile_m_u32, quant_group_size_u32)?,
        ))
    } else {
        Ok((
            gpu.kernels
                .qmm_small_m_packed_variant(tile_m_u32, quant_group_size_u32)?,
            gpu.kernels
                .gather_qmm_small_m_packed_variant(tile_m_u32, quant_group_size_u32)?,
        ))
    }
}

type PrefillInputSpec<'a> = (
    &'a [u32],
    Option<&'a flm_ops::tensor::GpuTensor>,
    Option<(&'a [[u32; 3]], [u32; 3])>,
);

const FALLBACK_MROPE_STORAGE_ALIGNMENT_BYTES: u64 = 256;
const MIN_MROPE_U32_ALIGNMENT_BYTES: u64 = 4;
const COORDS_PER_MROPE_TOKEN: usize = 3;

fn acquire_mrope_chunk_coords_buf(
    model: &Model,
    scratch: &mut GpuPrefillScratch,
    needed_u32: usize,
) -> flm_common::Result<Arc<TypedBuffer<u32>>> {
    if let Some(ref existing) = scratch.mrope_coords_buf
        && existing.len() >= needed_u32
    {
        return Ok(Arc::clone(existing));
    }
    let allocated = Arc::new(
        TypedBuffer::<u32>::storage(model.context.as_ref(), needed_u32.max(1))
            .map_err(|e| map_compute_error(model, &e))?,
    );
    scratch.mrope_coords_buf = Some(Arc::clone(&allocated));
    Ok(allocated)
}

fn upload_aligned_chunk_mrope_coords(
    model: &Model,
    scratch: &mut GpuPrefillScratch,
    coords: &[[u32; 3]],
) -> flm_common::Result<(Arc<TypedBuffer<u32>>, usize, usize)> {
    let sub_block_rows = scratch
        .gqa_batch
        .as_ref()
        .map(|b| b.rows)
        .or_else(|| scratch.mla_batch.as_ref().map(|b| b.rows))
        .unwrap_or(crate::prefill::GQA_BATCH_TOKENS)
        .max(1);
    let raw_align = match model.context.caps().min_storage_buffer_offset_alignment {
        0 => FALLBACK_MROPE_STORAGE_ALIGNMENT_BYTES,
        device_align => device_align,
    }
    .max(MIN_MROPE_U32_ALIGNMENT_BYTES);
    let align_u32 = usize::try_from(raw_align).map_or(64, |b| b.div_ceil(size_of::<u32>()).max(1));
    let sub_block_stride_u32 = (sub_block_rows * COORDS_PER_MROPE_TOKEN)
        .max(1)
        .next_multiple_of(align_u32);
    let num_sub_blocks = coords.len().div_ceil(sub_block_rows).max(1);
    let total_u32 = num_sub_blocks.saturating_mul(sub_block_stride_u32).max(1);
    let mut packed = vec![0_u32; total_u32];
    for (sub_idx, sub_coords) in coords.chunks(sub_block_rows).enumerate() {
        let flat: &[u32] = bytemuck::cast_slice(sub_coords);
        let dst_start = sub_idx.saturating_mul(sub_block_stride_u32);
        let dst = packed
            .get_mut(dst_start..dst_start + flat.len())
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("M-RoPE packed chunk slice OOB".to_owned())
            })?;
        dst.copy_from_slice(flat);
    }
    let buf = acquire_mrope_chunk_coords_buf(model, scratch, total_u32)?;
    buf.write(&packed)
        .map_err(|e| map_compute_error(model, &e))?;
    Ok((buf, sub_block_rows, sub_block_stride_u32))
}

fn prepare_gpu_prefill_capacity(
    model: &Model,
    state: &mut SessionState,
    token_len: usize,
) -> flm_common::Result<Arc<GpuDecodeState>> {
    try_ensure_streaming_resources(model, state)?;
    state.step_memory_pressure(model)?;
    let max_pos = model.config.max_position_embeddings;
    let required_seq_len = state.step.saturating_add(token_len);
    if max_pos > 0 && required_seq_len > max_pos {
        return Err(flm_common::Error::InvalidShape(format!(
            "GPU prefill token sequence length ({required_seq_len}) exceeds max_position_embeddings ({max_pos})"
        )));
    }
    let prev_kv_cap = state.model_state.device_kv_capacity();
    if prev_kv_cap.is_some_and(|cap| required_seq_len.max(1) > cap) {
        state.prerecorded_decode_step = None;
        if let Some(cmd) = &mut state.cmd_secondary_owned
            && cmd.is_recording()
            && let Err(err) = cmd.reset()
        {
            tracing::warn!(error = %err, "Failed resetting cmd_secondary_owned before KV growth");
        }
        crate::decode::replay::check_capacity_growth_and_invalidate(
            prev_kv_cap,
            Some(required_seq_len.max(1)),
        );
    }
    state.model_state.ensure_device_capacity(
        model.context.as_ref(),
        required_seq_len.max(1),
        state.step,
        max_pos.max(1),
    )?;
    let gpu = Arc::clone(state.ensure_gpu_capacity(model, token_len)?);
    state.model_state.release_shared_kv_follower_buffers(model);
    Ok(gpu)
}

fn acquire_batched_prefill_scratch(
    driver: ChunkedPrefill,
    model: &Model,
    gpu: &GpuDecodeState,
    state: &SessionState,
    token_count: usize,
) -> flm_common::Result<(usize, GpuPrefillScratch)> {
    let requested_chunk_len = driver
        .chunk_size()
        .get()
        .max(crate::prefill::active_adaptive_chunk_max_tokens())
        .max(1);
    let chunk_len = crate::state::resolve_discrete_gtt_max_prefill_chunk_tokens(
        model,
        &gpu.weights,
        state.slot_pool(),
        requested_chunk_len,
    )
    .map_or(requested_chunk_len, |cap| requested_chunk_len.min(cap));
    let max_chunk_m = chunk_len.min(token_count).max(1);
    let scratch = match crate::state::take_shared_or_session_prefill_scratch(model, gpu) {
        Some(existing) if existing.max_chunk_m >= max_chunk_m => existing,
        Some(mut existing) => {
            let kernel = existing.gather_qmm_small_m_slot_pool_kernel.take();
            let adaptive_chunk_controller = existing.adaptive_chunk_controller.clone();
            drop(existing);
            let mut next = GpuPrefillScratch::new(model, max_chunk_m)?;
            next.gather_qmm_small_m_slot_pool_kernel = kernel;
            next.adaptive_chunk_controller = adaptive_chunk_controller;
            next
        }
        None => GpuPrefillScratch::new(model, max_chunk_m)?,
    };
    Ok((chunk_len, scratch))
}

fn run_gpu_batched_with_output_and_hook<F>(
    driver: ChunkedPrefill,
    model: &Model,
    (tokens, embeddings_opt, mrope_opt): PrefillInputSpec<'_>,
    state: &mut SessionState,
    (mut out_logits, lookahead_scope): (Option<&mut [f32]>, PrefillLookaheadScope),
    mut on_layer_stage: F,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    if tokens.is_empty() {
        return Ok(());
    }
    clear_last_gpu_prefill_trace();
    let is_gpu_device = !state.force_cpu
        && model
            .context
            .as_ref()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none();
    if !is_gpu_device {
        if let Some(logits) = out_logits {
            return driver.run_with_layer_hook(model, tokens, state, logits, on_layer_stage);
        }
        let mut dummy_logits = vec![0.0_f32; model.config.vocab_size];
        return driver.run_with_layer_hook(model, tokens, state, &mut dummy_logits, on_layer_stage);
    }

    let gpu = prepare_gpu_prefill_capacity(model, state, tokens.len())?;
    let gemma4_per_token =
        model.expert_store.is_none() && gemma4_requires_per_token_gpu_prefill(model, state);
    if (embeddings_opt.is_some() || mrope_opt.is_some())
        && (model.requires_per_token_gpu_prefill() || gemma4_per_token)
    {
        return Err(flm_common::Error::Config(
            "Batched multimodal GPU prefill does not support models or KV precisions requiring per-token GPU prefill"
                .to_owned(),
        ));
    }
    if embeddings_opt.is_none()
        && mrope_opt.is_none()
        && (model.requires_per_token_gpu_prefill() || gemma4_per_token)
    {
        return run_per_token_gpu_prefill(model, tokens, state, out_logits);
    }

    let quant_group_size_u32 = u32::try_from(model.lm_head.group_size).map_err(|e| {
        flm_common::Error::Config(format!(
            "lm_head.group_size ({}) overflows u32: {e}",
            model.lm_head.group_size
        ))
    })?;
    let tile_m_u32 = u32::try_from(SMALL_M_MAX_BATCH).map_err(|e| {
        flm_common::Error::Config(format!(
            "SMALL_M_MAX_BATCH ({SMALL_M_MAX_BATCH}) overflows u32: {e}"
        ))
    })?;
    let (qmm_small_m_kernel, gather_qmm_small_m_kernel) =
        resolve_small_m_prefill_kernels(model, &gpu, tile_m_u32, quant_group_size_u32)?;
    let (chunk_len, mut scratch) =
        acquire_batched_prefill_scratch(driver, model, &gpu, state, tokens.len())?;
    let gather_qmm_small_m_slot_pool_kernel =
        if let Some(cached) = scratch.gather_qmm_small_m_slot_pool_kernel.as_ref() {
            Arc::clone(cached)
        } else {
            let compiled =
                crate::prefill::gpu_batched_mlp::compile_gather_qmm_small_m_slot_pool_packed_kernel(
                    &model.context,
                    tile_m_u32,
                    quant_group_size_u32,
                )?;
            scratch.gather_qmm_small_m_slot_pool_kernel = Some(Arc::clone(&compiled));
            compiled
        };
    let hidden_dim = model.config.hidden_size;
    let hidden_u32 = u32::try_from(hidden_dim)
        .map_err(|e| flm_common::Error::InvalidShape(format!("hidden_size overflow: {e}")))?;
    let hidden_bytes = (hidden_dim * BYTES_PER_F32) as u64;
    crate::prefill::clear_last_prefill_adaptive_chunk_sizes();
    scratch
        .adaptive_chunk_controller
        .sync_driver_chunk_size(driver.chunk_size())?;

    let batch_res = (|| -> flm_common::Result<()> {
        let mut offset = 0usize;
        let mut chunk_idx = 0usize;
        while offset < tokens.len() {
            let step_chunk_len = scratch
                .adaptive_chunk_controller
                .current_chunk_size()
                .get()
                .min(scratch.max_chunk_m)
                .min(chunk_len)
                .max(1);
            let end = offset.saturating_add(step_chunk_len).min(tokens.len());
            let chunk = tokens.get(offset..end).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "prefill token slice {offset}..{end} out of bounds for length {}",
                    tokens.len()
                ))
            })?;
            let is_last_chunk = end == tokens.len();
            crate::prefill::record_observed_adaptive_chunk_size(chunk.len());
            let chunk_start = flm_common::Instant::now();
            let (_chunk_plan, replayed_layer_plans) =
                resolve_chunk_matmul_plan(model, &gpu, state, chunk_idx, chunk.len())?;
            let regime = ChunkedPrefill::classify_regime(chunk.len());
            match regime {
                PrefillRegime::SingleToken
                    if model.expert_store.is_none()
                        && embeddings_opt.is_none()
                        && mrope_opt.is_none() =>
                {
                    let step_logits = if is_last_chunk {
                        out_logits.as_deref_mut()
                    } else {
                        None
                    };
                    run_per_token_gpu_prefill(model, chunk, state, step_logits)?;
                }
                PrefillRegime::SingleToken
                | PrefillRegime::SmallBatch { .. }
                | PrefillRegime::LargeChunk { .. } => {
                    let final_logits = if is_last_chunk {
                        out_logits.as_deref_mut()
                    } else {
                        None
                    };
                    let embed_src = match embeddings_opt {
                        Some(tensor) => ChunkEmbeddingSource::DeviceTensor {
                            embeddings: tensor,
                            row_offset: offset,
                        },
                        None => ChunkEmbeddingSource::GatherTokens,
                    };
                    let uploaded_mrope_buf;
                    let chunk_positions = match mrope_opt {
                        Some((all_coords, sections)) => {
                            let slice = all_coords.get(offset..end).ok_or_else(|| {
                                flm_common::Error::InvalidShape(
                                    "M-RoPE coordinates shorter than prefill tokens".to_owned(),
                                )
                            })?;
                            let (buf, sub_block_rows, sub_block_stride_u32) =
                                upload_aligned_chunk_mrope_coords(model, &mut scratch, slice)?;
                            uploaded_mrope_buf = buf;
                            PrefillChunkPositions::MRope {
                                coords_buf: uploaded_mrope_buf.as_ref(),
                                sub_block_rows,
                                sub_block_stride_u32,
                                sections,
                            }
                        }
                        None => PrefillChunkPositions::Linear,
                    };
                    let env = GpuChunkExecEnv {
                        model,
                        gpu: &gpu,
                        qmm_small_m_kernel: qmm_small_m_kernel.as_ref(),
                        gather_qmm_small_m_kernel: gather_qmm_small_m_kernel.as_ref(),
                        gather_qmm_small_m_slot_pool_kernel: gather_qmm_small_m_slot_pool_kernel
                            .as_ref(),
                        regime,
                        m_len: chunk.len(),
                        hidden_u32,
                        hidden_bytes,
                        cached_layer_plans: replayed_layer_plans.as_deref(),
                        chunk_positions,
                    };
                    execute_gpu_layer_loop_chunk(
                        &env,
                        (chunk, embed_src, lookahead_scope),
                        state,
                        &mut scratch,
                        final_logits,
                        &mut on_layer_stage,
                    )?;
                }
            }
            let step_outcome = scratch
                .adaptive_chunk_controller
                .observe_chunk_latency(chunk.len(), chunk_start.elapsed())?;
            tracing::trace!(
                chunk_idx,
                chunk_tokens = chunk.len(),
                next_chunk_tokens = step_outcome.next_chunk_size.get(),
                adjustment = ?step_outcome.adjustment,
                "observed GPU prefill chunk latency in AdaptivePrefillChunkController"
            );
            offset = end;
            chunk_idx = chunk_idx.saturating_add(1);
        }
        Ok(())
    })();

    crate::state::restore_shared_or_session_prefill_scratch(model, &gpu, scratch);
    batch_res
}
