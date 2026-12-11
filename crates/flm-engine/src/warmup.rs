//! Eager load-time pipeline warmup and verification (`L142.A.2`).
//!
//! Provides `warmup_engine`, `warmup_model`, and `warmup_model_skipping`
//! ensuring zero GPU compute pipeline compilations occur during active token decoding and prompt prefill.

use flm_common::Result;

use crate::{Engine, Model, SessionState, decode::decode_step, prefill::prefill};

/// Eagerly compiles and warms all GPU pipelines, graph weights, and runtime dispatch paths
/// for the given `model` (`L142.A.2`).
///
/// After this function completes, all pipelines required for decoding and prefill have been compiled,
/// and `gpu_compute::device::mark_warmup_complete()` is called. Any subsequent pipeline compile
/// will be reported as an error in debug builds.
///
/// # Errors
/// Returns [`flm_common::Error`] if pipeline compilation or initial warmup forward execution fails.
pub fn warmup_model(model: &Model) -> Result<()> {
    warmup_model_skipping(model, None)
}

const DEFAULT_QUANT_GROUP_SIZE_U32: u32 = 32;
const DEFAULT_SMALL_M_TILE_U32: u32 = 8;
const DEFAULT_WARMUP_TOKEN_U32: u32 = 1;
const SECOND_WARMUP_TOKEN_U32: u32 = 2;

fn warm_lazy_pipeline_groups_parallel(
    kernels: &flm_ops::KernelRegistry,
    skip_family: Option<&str>,
) -> Result<usize> {
    if let Some(skip) = skip_family {
        return kernels.warmup_model_pipelines_skipping(Some(skip));
    }
    std::thread::scope(|scope| -> Result<usize> {
        let non_attn = scope.spawn(|| kernels.warmup_model_pipelines_skipping(Some("attention")));
        let non_moe = scope.spawn(|| kernels.warmup_model_pipelines_skipping(Some("moe")));
        let non_prefill = scope.spawn(|| kernels.warmup_model_pipelines_skipping(Some("prefill")));
        for handle in [non_attn, non_moe, non_prefill] {
            let group_res = handle.join().map_err(|_panic| {
                flm_common::Error::Compute(
                    "parallel warmup_model_pipelines worker thread panicked".to_owned(),
                )
            })?;
            let _count = group_res?;
        }
        kernels.warmup_model_pipelines_skipping(None)
    })
}

/// Eagerly compiles and warms GPU pipelines and runtime state for the given `model`,
/// optionally skipping a kernel family for Gate R proof testing (`L142.A.2`, `L169.B.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if pipeline compilation or initial warmup forward execution fails.
pub fn warmup_model_skipping(model: &Model, skip_family: Option<&str>) -> Result<()> {
    if let Err(err) = warmup_model_with_residency_inner(model, skip_family, false) {
        model.context.reset_transient_caches();
        return Err(err);
    }
    model.context.reclaim_transient_caches();
    gpu_compute::device::mark_warmup_complete();
    Ok(())
}

fn warmup_model_with_residency_inner(
    model: &Model,
    skip_family: Option<&str>,
    force_streaming: bool,
) -> Result<()> {
    if model.has_runtime_extensions() {
        return Ok(());
    }
    let kernels = model.ensure_kernels()?;
    if skip_family.is_none() {
        crate::prefill::gpu_batched::prewarm_metal_simdgroup_tiled_kernels(&model.context);
        drop(kernels.gemm_4bit_tiled_pinned(&model.context)?);
        drop(kernels.gemm_4bit_tiled_m16_pinned(&model.context)?);
        drop(kernels.gemm_4bit_tiled_m24_pinned(&model.context)?);
        drop(kernels.gemm_4bit_tiled_m48_pinned(&model.context)?);
        if model.context.caps().has_integer_dot_product {
            let mmq_packed = kernels.mmq_4bit_packed_kernel()?;
            tracing::trace!(kernel = %mmq_packed.id(), "prewarmed mmq_4bit_packed");
        }
        crate::prefill::batched_gemm::prewarm_split_kernels(&model.context);
    }
    if model.gemma4_ext.is_some() {
        if skip_family.is_none() && model.config.vocab_size > 0 {
            let mut state = SessionState::for_model(model);
            let warmup_context = model.config.max_position_embeddings.clamp(32, 64);
            state.ensure_gpu_capacity(model, warmup_context)?;
            let mut logits = vec![0.0f32; model.config.vocab_size];
            decode_step(model, DEFAULT_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
            state.set_sampling_options(crate::SamplingOptions {
                temperature: 0.0,
                greedy: true,
                ..Default::default()
            });
            decode_step(model, SECOND_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
            state.reset();
            let warmup_prompt = [DEFAULT_WARMUP_TOKEN_U32, SECOND_WARMUP_TOKEN_U32];
            prefill(model, &warmup_prompt, &mut state, None, &mut logits)?;
            state.detach_device_state();
            drop(state);
            crate::prefill::clear_gemma4_prefill_batch_pool();
        }
        return Ok(());
    }
    let has_external_expert_store = model.expert_store.is_some()
        && model.layers.iter().any(|layer| {
            matches!(
                &layer.mlp,
                flm_model::MlpModule::Moe(moe) if moe.experts.is_empty()
            )
        });
    let has_streamed_spec = matches!(
        model.spec().residency,
        flm_common::ResidencyPolicy::StreamedExperts(_)
    );
    let default_residency = if force_streaming || has_streamed_spec || has_external_expert_store {
        flm_model::model::graph_weights::ExpertResidency::Streaming
    } else {
        flm_model::model::graph_weights::ExpertResidency::Static
    };

    let has_moe = model
        .layers
        .iter()
        .any(|layer| matches!(layer.mlp, flm_model::MlpModule::Moe(_)));
    let graph_weights = std::thread::scope(|scope| -> Result<_> {
        let pipeline_handle =
            scope.spawn(|| warm_lazy_pipeline_groups_parallel(&kernels, skip_family));
        let slot_pool_handle = scope.spawn(|| -> Result<()> {
            if skip_family.is_none() && has_moe {
                let quant_group_size_u32 = u32::try_from(model.lm_head.group_size)
                    .unwrap_or(DEFAULT_QUANT_GROUP_SIZE_U32);
                let tile_m_u32 = u32::try_from(crate::prefill::SMALL_M_MAX_BATCH)
                    .unwrap_or(DEFAULT_SMALL_M_TILE_U32);
                let _slot_pool_kernel =
                    crate::prefill::gpu_batched_mlp::compile_gather_qmm_small_m_slot_pool_packed_kernel(
                        &model.context,
                        tile_m_u32,
                        quant_group_size_u32,
                    )?;
            }
            Ok(())
        });
        let gw = model.ensure_graph_weights_with_residency(default_residency)?;
        let _pipelines_warmed = pipeline_handle.join().map_err(|_panic| {
            flm_common::Error::Compute("warmup pipeline group thread panicked".to_owned())
        })??;
        slot_pool_handle.join().map_err(|_panic| {
            flm_common::Error::Compute("warmup slot pool thread panicked".to_owned())
        })??;
        Ok(gw)
    })?;

    let _kv_write_kernel =
        flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(&model.context)?;

    let is_streaming_moe = (0..graph_weights.layer_count()).any(|idx| {
        graph_weights
            .layer(flm_common::LayerIdx::new(idx))
            .is_ok_and(|lw| {
                matches!(
                    &lw.mlp,
                    flm_model::model::graph_weights::MlpWeights::Moe(mw) if mw.is_streaming
                )
            })
    });

    if is_streaming_moe {
        if skip_family.is_none() {
            let (_shared_pre, _shared_cas) =
                crate::state::GpuDecodeState::ensure_model_shared_prerouter_and_cascade(
                    model, &kernels,
                );
            drop(
                crate::prefill::gpu_batched::prewarm_batched_prefill_pipelines_and_scratch(
                    &model.context,
                    model,
                    kernels.as_ref(),
                ),
            );
        }
    } else {
        let mut state = SessionState::for_model(model);
        state.is_fully_resident = true;
        state.force_cpu = false;

        let warmup_context = model.config.max_position_embeddings.clamp(32, 64);
        state.ensure_gpu_capacity(model, warmup_context)?;

        if skip_family.is_none() {
            let mut logits = vec![0.0f32; model.config.vocab_size];
            decode_step(model, DEFAULT_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
            state.set_cpu_logits_required(false);
            decode_step(model, SECOND_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
            state.set_sampling_options(crate::SamplingOptions {
                temperature: 0.0,
                greedy: true,
                ..Default::default()
            });
            decode_step(model, DEFAULT_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
            state.set_sampling_options(crate::SamplingOptions::default());
            state.set_cpu_logits_required(true);

            let warmup_prompt = [DEFAULT_WARMUP_TOKEN_U32, SECOND_WARMUP_TOKEN_U32];
            prefill(model, &warmup_prompt, &mut state, None, &mut logits)?;

            let warmup_prompt_large: Vec<u32> = (1..=16)
                .map(|i| u32::try_from(i % 200 + 1).unwrap_or(DEFAULT_WARMUP_TOKEN_U32))
                .collect();
            state.reset();
            prefill(model, &warmup_prompt_large, &mut state, None, &mut logits)?;
        } else if skip_family == Some("prefill") {
            let mut logits = vec![0.0f32; model.config.vocab_size];
            decode_step(model, DEFAULT_WARMUP_TOKEN_U32, &mut state, &mut logits)?;
        }

        state.detach_device_state();
        drop(state);
    }
    Ok(())
}

fn warmup_streaming_engine_session(engine: &Engine) -> Result<()> {
    let vocab_size = engine.model.config.vocab_size;
    if vocab_size == 0 || engine.slot_pool.is_none() || engine.model.has_runtime_extensions() {
        return Ok(());
    }
    let mut state = engine.create_session()?;
    let warmup_context = engine.model.config.max_position_embeddings.clamp(32, 64);
    state.ensure_gpu_capacity(&engine.model, warmup_context)?;

    let mut logits = vec![0.0f32; vocab_size];
    decode_step(
        &engine.model,
        DEFAULT_WARMUP_TOKEN_U32,
        &mut state,
        &mut logits,
    )?;
    state.set_cpu_logits_required(false);
    decode_step(
        &engine.model,
        SECOND_WARMUP_TOKEN_U32,
        &mut state,
        &mut logits,
    )?;
    state.set_sampling_options(crate::SamplingOptions {
        temperature: 0.0,
        greedy: true,
        ..Default::default()
    });
    decode_step(
        &engine.model,
        DEFAULT_WARMUP_TOKEN_U32,
        &mut state,
        &mut logits,
    )?;
    state.set_sampling_options(crate::SamplingOptions::default());
    state.set_cpu_logits_required(true);

    let warmup_prompt = [DEFAULT_WARMUP_TOKEN_U32, SECOND_WARMUP_TOKEN_U32];
    prefill(&engine.model, &warmup_prompt, &mut state, None, &mut logits)?;

    let warmup_prompt_large: Vec<u32> = (1..=16)
        .map(|i| u32::try_from(i % 200 + 1).unwrap_or(DEFAULT_WARMUP_TOKEN_U32))
        .collect();
    engine.update_live_residency(&state);
    state.detach_device_state();
    drop(state);

    let mut large_state = engine.create_session()?;
    large_state.ensure_gpu_capacity(&engine.model, warmup_context)?;
    prefill(
        &engine.model,
        &warmup_prompt_large,
        &mut large_state,
        None,
        &mut logits,
    )?;

    engine.update_live_residency(&large_state);
    large_state.detach_device_state();
    Ok(())
}

/// Eagerly compiles and warms all GPU pipelines and runtime state for the given `engine` (`L142.A.2`, `L169.B.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if pipeline compilation or initial warmup forward execution fails.
pub fn warmup_engine(engine: &Engine) -> Result<()> {
    warmup_engine_skipping(engine, None)
}

/// Eagerly compiles and warms GPU pipelines and runtime state for the given `engine`,
/// optionally skipping a kernel family for Gate R proof testing (`L142.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if pipeline compilation or initial warmup forward execution fails.
pub fn warmup_engine_skipping(engine: &Engine, skip_family: Option<&str>) -> Result<()> {
    if engine.force_cpu {
        let kernels = engine.model.ensure_kernels()?;
        let _pipelines_warmed = warm_lazy_pipeline_groups_parallel(&kernels, skip_family)?;
        gpu_compute::device::mark_warmup_complete();
        return Ok(());
    }
    let force_streaming = !engine.is_fully_resident || engine.slot_pool.is_some();
    let run_res = (|| -> Result<()> {
        warmup_model_with_residency_inner(&engine.model, skip_family, force_streaming)?;
        if force_streaming && skip_family.is_none() {
            warmup_streaming_engine_session(engine)?;
        }
        Ok(())
    })();
    if let Err(err) = run_res {
        engine.model.context.reset_transient_caches();
        return Err(err);
    }
    engine.model.context.reclaim_transient_caches();
    gpu_compute::device::mark_warmup_complete();
    Ok(())
}
