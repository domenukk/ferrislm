//! End-to-end GPU-resident multimodal `PromptPlan` embedding gather/scatter and batched LLM
//! prefill (`L85.B.5`, `L115.B.1`, `L180.E`).

mod media_encode;

use std::sync::Arc;

use flm_common::Shape;
use flm_model::model::Model;
use flm_ops::tensor::GpuTensor;
pub use media_encode::{
    encode_media_slot_embeddings, encode_media_slot_gpu_tensor,
    rebuild_prompt_plan_with_actual_row_counts, resize_media_grid_to_rows,
    resolve_dynamic_media_plan_and_embeddings,
};

use super::{
    ChunkedPrefill, PrefillChunkSize, derive_effective_prefill_chunk_size, gpu_batched_tail,
    guards, inc_prefill_host_syncs, prefill_tokens_internal,
};
use crate::state::SessionState;

/// Row scatter descriptor for a single [`flm_tokenizer::plan::PlanSegment::Media`] segment (`L85.B.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaSegmentScatter {
    /// Index into [`flm_tokenizer::plan::PromptPlan::media`].
    pub slot_index: usize,
    /// Target residual row indices (`0..plan.len`) where media rows are scattered.
    pub dst_positions: Vec<u32>,
    /// Number of media rows in this segment (`grid.token_count`).
    pub num_rows: usize,
}

/// Batched gather (`Text` + `Repeat`) and scatter (`Media`) schedule compiled from a [`flm_tokenizer::plan::PromptPlan`] (`L85.B.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptPlanGatherScatter {
    /// Token IDs to gather from `word_embeddings` across all `Text` and `Repeat` segments.
    pub gather_tokens: Vec<u32>,
    /// Target residual row indices corresponding to `gather_tokens`.
    pub gather_positions: Vec<u32>,
    /// Ordered scatter descriptors for all `Media` segments.
    pub media_scatters: Vec<MediaSegmentScatter>,
}

/// Compile a [`flm_tokenizer::plan::PromptPlan`] into batched `embed_gather` (`Text` + `Repeat`)
/// and `scatter_rows` (`Media`) descriptors (`L85.B.5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the plan fails validation or if segment indices overflow `u32`.
pub fn collect_prompt_plan_gather_and_scatter(
    plan: &flm_tokenizer::plan::PromptPlan,
) -> flm_common::Result<PromptPlanGatherScatter> {
    plan.validate()?;
    let mut gather_tokens = Vec::with_capacity(plan.len());
    let mut gather_positions = Vec::with_capacity(plan.len());
    let mut media_scatters = Vec::with_capacity(plan.media().len());
    let mut row_cursor = 0usize;

    for seg in plan.segments() {
        match seg {
            flm_tokenizer::plan::PlanSegment::Text { ids } => {
                let start = ids.start as usize;
                let end = ids.end as usize;
                let slice = plan.ids().get(start..end).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "Text segment range {start}..{end} out of bounds for plan ids len {}",
                        plan.ids().len()
                    ))
                })?;
                for (offset, &tok_id) in slice.iter().enumerate() {
                    let pos_u32 = u32::try_from(row_cursor.saturating_add(offset))
                        .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?;
                    gather_tokens.push(tok_id);
                    gather_positions.push(pos_u32);
                }
                row_cursor = row_cursor.saturating_add(slice.len());
            }
            flm_tokenizer::plan::PlanSegment::Repeat { id, count } => {
                let rep_len = *count as usize;
                for offset in 0..rep_len {
                    let pos_u32 = u32::try_from(row_cursor.saturating_add(offset))
                        .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?;
                    gather_tokens.push(*id);
                    gather_positions.push(pos_u32);
                }
                row_cursor = row_cursor.saturating_add(rep_len);
            }
            flm_tokenizer::plan::PlanSegment::Media { slot, grid, .. } => {
                let num_rows = grid.token_count();
                let mut dst_positions = Vec::with_capacity(num_rows);
                for offset in 0..num_rows {
                    let pos_u32 = u32::try_from(row_cursor.saturating_add(offset))
                        .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?;
                    dst_positions.push(pos_u32);
                }
                media_scatters.push(MediaSegmentScatter {
                    slot_index: slot.as_usize(),
                    dst_positions,
                    num_rows,
                });
                row_cursor = row_cursor.saturating_add(num_rows);
            }
        }
    }

    Ok(PromptPlanGatherScatter {
        gather_tokens,
        gather_positions,
        media_scatters,
    })
}

fn text_embed_scale(model: &Model) -> Option<f32> {
    if let Some(ref ext) = model.gemma4_ext {
        Some(ext.embed_scale)
    } else {
        model.embedding_multiplier()
    }
}

fn scale_gpu_rows_inplace(
    model: &Model,
    tensor: &GpuTensor,
    num_elements: usize,
    scale: f32,
) -> flm_common::Result<()> {
    if num_elements == 0 {
        return Ok(());
    }
    let mut cmd = gpu_compute::CommandStream::new(Arc::clone(&model.context));
    cmd.begin()
        .map_err(|err| crate::decode::helpers::map_compute_error(model, &err))?;
    flm_ops::kernels::elementwise::record_scale_inplace_f32(&mut cmd, tensor, num_elements, scale)?;
    cmd.submit_and_wait()
        .map_err(|err| crate::decode::helpers::map_compute_error(model, &err))
}

/// Assemble the residual buffer `out_h` for a [`flm_tokenizer::plan::PromptPlan`] (`L85.B.5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if plan validation fails, `out_h` capacity is too small, or media slot dimensions mismatch.
pub fn assemble_prompt_plan_embeddings(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_embeddings: &[&[f32]],
    out_h: &mut [f32],
) -> flm_common::Result<()> {
    let hidden_dim = model.config.hidden_size;
    let total_elems = plan.len().saturating_mul(hidden_dim);
    let out_len = out_h.len();
    let out_h_prefix = out_h.get_mut(..total_elems).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "assemble_prompt_plan_embeddings output buffer length ({out_len}) < required ({total_elems})"
        ))
    })?;
    let schedule = collect_prompt_plan_gather_and_scatter(plan)?;
    if !schedule.gather_tokens.is_empty() {
        model.word_embeddings.embed_gather(
            &schedule.gather_tokens,
            Some(&schedule.gather_positions),
            out_h_prefix,
        )?;
        if let Some(scale) = text_embed_scale(model) {
            for &pos_u32 in &schedule.gather_positions {
                let row_start = (pos_u32 as usize).saturating_mul(hidden_dim);
                if let Some(row_slice) =
                    out_h_prefix.get_mut(row_start..row_start.saturating_add(hidden_dim))
                {
                    for val in row_slice {
                        *val *= scale;
                    }
                }
            }
        }
    }

    let mut encoded_slot_buf: Vec<f32>;
    for scatter in &schedule.media_scatters {
        let src_slice: &[f32] = if media_embeddings.is_empty() {
            let slot = plan.media().get(scatter.slot_index).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "missing plan.media() slot for index {}",
                    scatter.slot_index
                ))
            })?;
            encoded_slot_buf = encode_media_slot_embeddings(model, slot)?;
            encoded_slot_buf.as_slice()
        } else {
            media_embeddings
                .get(scatter.slot_index)
                .copied()
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "missing media_embeddings entry for slot {}",
                        scatter.slot_index
                    ))
                })?
        };
        flm_ops::kernels::scatter_rows::scatter_rows_cpu(
            src_slice,
            &scatter.dst_positions,
            out_h_prefix,
            scatter.num_rows,
            hidden_dim,
        )?;
    }
    Ok(())
}

static GPU_MULTIMODAL_ASSEMBLE_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static GPU_MULTIMODAL_PREFILL_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Returns the total number of times [`assemble_prompt_plan_embeddings_gpu`] has been invoked (`L115.B.1`).
#[must_use]
pub fn gpu_multimodal_assemble_call_count() -> u64 {
    GPU_MULTIMODAL_ASSEMBLE_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// Alias for [`gpu_multimodal_prefill_call_count`] (`L180.E`).
#[must_use]
pub fn gpu_multimodal_llm_prefill_call_count() -> u64 {
    gpu_multimodal_prefill_call_count()
}

/// Return the total number of GPU-resident multimodal LLM prefill passes executed (`L180.E`).
#[must_use]
pub fn gpu_multimodal_prefill_call_count() -> u64 {
    GPU_MULTIMODAL_PREFILL_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// Reset [`gpu_multimodal_prefill_call_count`] to zero (`L180.E`).
pub fn reset_gpu_multimodal_prefill_call_count() {
    GPU_MULTIMODAL_PREFILL_COUNT.store(0, std::sync::atomic::Ordering::SeqCst);
}

fn can_use_batched_gpu_multimodal_prefill(model: &Model, state: &SessionState) -> bool {
    let has_embeddings = !model.word_embeddings.w_q.is_empty()
        || model.word_embeddings.repacked_tile_4x8().is_some();
    let gemma4_per_token = model.expert_store.is_none()
        && crate::prefill::gpu_batched_gemma4::gemma4_requires_per_token_gpu_prefill(model, state);
    !state.force_cpu
        && !guards::is_cpu_device(model)
        && has_embeddings
        && !model.requires_per_token_gpu_prefill()
        && !gemma4_per_token
}

fn can_use_gpu_multimodal_embed_gather(
    model: &Model,
    cached_embed: Option<&flm_model::model::graph_weights::DeviceQuantWeights>,
) -> bool {
    if model.word_embeddings.is_non_affine4()
        || model.word_embeddings.w_q.is_empty()
        || model.word_embeddings.group_size != flm_model::constants::QUANT_GROUP_SIZE
    {
        return false;
    }
    let caps = model.context.caps();
    let max_binding =
        flm_common::min_nonzero_u64(caps.max_storage_buffer_range, caps.max_buffer_size);
    if max_binding == 0 {
        return false;
    }
    if let Some(ew) = cached_embed {
        !ew.is_non_affine4()
            && ew.w_q.size_bytes() <= max_binding
            && ew.scale_bias.max_binding_bytes() <= max_binding
    } else {
        let w_q_bytes =
            (model.word_embeddings.w_q.len() as u64).saturating_mul(size_of::<u32>() as u64);
        let scales_bytes =
            (model.word_embeddings.scales.len() as u64).saturating_mul(size_of::<f32>() as u64);
        let biases_bytes =
            (model.word_embeddings.biases.len() as u64).saturating_mul(size_of::<f32>() as u64);
        w_q_bytes <= max_binding && scales_bytes <= max_binding && biases_bytes <= max_binding
    }
}

fn gather_text_rows_cpu_and_scatter_gpu(
    model: &Model,
    kernels: &flm_ops::KernelRegistry,
    schedule: &PromptPlanGatherScatter,
    positions_gpu: &GpuTensor,
    out_h_gpu: &GpuTensor,
) -> flm_common::Result<()> {
    let text_rows = schedule.gather_tokens.len();
    let hidden_dim = model.config.hidden_size;
    let mut host_text = vec![0.0_f32; text_rows.saturating_mul(hidden_dim)];
    model
        .word_embeddings
        .embed_gather(&schedule.gather_tokens, None, &mut host_text)?;
    if let Some(scale) = text_embed_scale(model) {
        for val in &mut host_text {
            *val *= scale;
        }
    }
    let host_text_gpu = GpuTensor::from_f32(
        Arc::clone(&model.context),
        Shape::from([text_rows, hidden_dim]),
        &host_text,
    )?;
    flm_ops::kernels::scatter_rows::scatter_rows_gpu(
        kernels.scatter_rows.as_ref(),
        &host_text_gpu,
        positions_gpu,
        out_h_gpu,
        text_rows,
        hidden_dim,
    )
}

/// Assemble the residual buffer `out_h_gpu` directly on device (`L85.B.5`, `L115.B.1`, `L180.E`).
///
/// Dispatches `embed_gather_4bit` (`Text` and `Repeat` segments) when `word_embeddings` is
/// standard 4-bit affine within device storage binding limits (otherwise gathers text rows on CPU
/// and uploads cleanly) and `scatter_rows_gpu` (`Media` segments) into `[plan.len, hidden_size]`
/// without copying media embeddings through host memory.
///
/// # Errors
/// Returns [`flm_common::Error`] if plan validation fails, GPU state cannot be initialized, or kernel dispatch fails.
pub fn assemble_prompt_plan_embeddings_gpu(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_tensors: &[&GpuTensor],
    out_h_gpu: &GpuTensor,
    state: &mut SessionState,
) -> flm_common::Result<()> {
    GPU_MULTIMODAL_ASSEMBLE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let schedule = collect_prompt_plan_gather_and_scatter(plan)?;
    if let Err(err) = state.ensure_gpu_state(model) {
        tracing::debug!(error = %err, "Optional Vulkan mailbox gpu_state unavailable; using model KernelRegistry for GPU PromptPlan gather/scatter");
    }
    let kernels = model.ensure_kernels()?;

    if !schedule.gather_tokens.is_empty() {
        let positions_gpu = GpuTensor::from_u32(
            Arc::clone(&model.context),
            Shape::from([schedule.gather_positions.len()]),
            &schedule.gather_positions,
        )?;
        if model.cached_graph_weights.get().is_none()
            && state.gpu_state.is_none()
            && let Err(err) = model.ensure_graph_weights()
        {
            tracing::debug!(error = %err, "Optional cached_graph_weights init note");
        }
        let cached_embed = model
            .cached_graph_weights
            .get()
            .and_then(|gw| {
                gw.word_embeddings()
                    .or_else(|| model.config.tie_word_embeddings.then(|| gw.lm_head()))
            })
            .or_else(|| {
                state.gpu_state.as_ref().and_then(|gpu| {
                    gpu.weights.word_embeddings().or_else(|| {
                        model
                            .config
                            .tie_word_embeddings
                            .then(|| gpu.weights.lm_head())
                    })
                })
            });
        if can_use_gpu_multimodal_embed_gather(model, cached_embed) {
            gather_text_rows_gpu_affine4(
                model,
                &kernels,
                &schedule,
                cached_embed,
                &positions_gpu,
                out_h_gpu,
            )?;
        } else {
            gather_text_rows_cpu_and_scatter_gpu(
                model,
                &kernels,
                &schedule,
                &positions_gpu,
                out_h_gpu,
            )?;
        }
    }

    scatter_media_segments_gpu(
        model,
        plan,
        &schedule.media_scatters,
        media_tensors,
        &kernels,
        out_h_gpu,
    )
}

fn gather_text_rows_gpu_affine4(
    model: &Model,
    kernels: &flm_ops::KernelRegistry,
    schedule: &PromptPlanGatherScatter,
    cached_embed: Option<&flm_model::model::graph_weights::DeviceQuantWeights>,
    positions_gpu: &GpuTensor,
    out_h_gpu: &GpuTensor,
) -> flm_common::Result<()> {
    let hidden_dim = model.config.hidden_size;
    let tokens_gpu = GpuTensor::from_u32(
        Arc::clone(&model.context),
        Shape::from([schedule.gather_tokens.len()]),
        &schedule.gather_tokens,
    )?;
    let text_rows = schedule.gather_tokens.len();
    let dims = (text_rows, hidden_dim, model.config.vocab_size);
    let text_scale = text_embed_scale(model);
    let temp_text_gpu = if text_scale.is_some() && !schedule.media_scatters.is_empty() {
        Some(GpuTensor::alloc_f32(
            Arc::clone(&model.context),
            Shape::from([text_rows, hidden_dim]),
        )?)
    } else {
        None
    };
    let (gather_dst, gather_pos) = match temp_text_gpu.as_ref() {
        Some(tmp) => (tmp, None),
        None => (out_h_gpu, Some(positions_gpu)),
    };
    if let Some(ew) = cached_embed {
        let w_q_gpu = GpuTensor {
            context: Arc::clone(&model.context),
            storage: Arc::clone(ew.w_q.device_buffer()),
            offset: 0,
            dtype: flm_common::DType::U32,
            shape: Shape::from([ew.w_q.len()]),
        };
        match &ew.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                let packed_sb_gpu = GpuTensor {
                    context: Arc::clone(&model.context),
                    storage: Arc::clone(packed_sb.device_buffer()),
                    offset: 0,
                    dtype: flm_common::DType::U32,
                    shape: Shape::from([packed_sb.len()]),
                };
                let kernel = kernels.embed_gather_4bit_packed_kernel()?;
                flm_ops::kernels::embed_gather::embed_gather_4bit_packed_gpu(
                    kernel,
                    &tokens_gpu,
                    gather_pos,
                    (&w_q_gpu, &packed_sb_gpu),
                    gather_dst,
                    dims,
                )?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => {
                let scales_gpu = GpuTensor {
                    context: Arc::clone(&model.context),
                    storage: Arc::clone(scales.device_buffer()),
                    offset: 0,
                    dtype: flm_common::DType::F32,
                    shape: Shape::from([scales.len()]),
                };
                let biases_gpu = GpuTensor {
                    context: Arc::clone(&model.context),
                    storage: Arc::clone(biases.device_buffer()),
                    offset: 0,
                    dtype: flm_common::DType::F32,
                    shape: Shape::from([biases.len()]),
                };
                flm_ops::kernels::embed_gather::embed_gather_4bit_gpu(
                    kernels.embed_gather_4bit.as_ref(),
                    &tokens_gpu,
                    gather_pos,
                    (&w_q_gpu, &scales_gpu, &biases_gpu),
                    gather_dst,
                    dims,
                )?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "multimodal embed_gather does not support MXFP4 scale buffers".to_owned(),
                ));
            }
        }
    } else {
        let w_q_gpu = if let Some(ref dev_wq) = model.word_embeddings.device_weights {
            GpuTensor {
                context: Arc::clone(&model.context),
                storage: Arc::clone(dev_wq.device_buffer()),
                offset: 0,
                dtype: flm_common::DType::U32,
                shape: Shape::from([dev_wq.len()]),
            }
        } else {
            GpuTensor::from_u32(
                Arc::clone(&model.context),
                Shape::from([model.word_embeddings.w_q.len()]),
                model.word_embeddings.w_q.as_slice(),
            )?
        };
        let scales_f32: Vec<f32> = model
            .word_embeddings
            .scales
            .as_slice()
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let scales_gpu = GpuTensor::from_f32(
            Arc::clone(&model.context),
            Shape::from([scales_f32.len()]),
            &scales_f32,
        )?;
        let biases_f32: Vec<f32> = model
            .word_embeddings
            .biases
            .as_slice()
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let biases_gpu = GpuTensor::from_f32(
            Arc::clone(&model.context),
            Shape::from([biases_f32.len()]),
            &biases_f32,
        )?;
        flm_ops::kernels::embed_gather::embed_gather_4bit_gpu(
            kernels.embed_gather_4bit.as_ref(),
            &tokens_gpu,
            gather_pos,
            (&w_q_gpu, &scales_gpu, &biases_gpu),
            gather_dst,
            dims,
        )?;
    }
    if let Some(scale) = text_scale {
        scale_gpu_rows_inplace(
            model,
            gather_dst,
            text_rows.saturating_mul(hidden_dim),
            scale,
        )?;
        if let Some(ref tmp) = temp_text_gpu {
            flm_ops::kernels::scatter_rows::scatter_rows_gpu(
                kernels.scatter_rows.as_ref(),
                tmp,
                positions_gpu,
                out_h_gpu,
                text_rows,
                hidden_dim,
            )?;
        }
    }
    Ok(())
}

fn scatter_media_segments_gpu(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    scatters: &[MediaSegmentScatter],
    media_tensors: &[&GpuTensor],
    kernels: &flm_ops::KernelRegistry,
    out_h_gpu: &GpuTensor,
) -> flm_common::Result<()> {
    let hidden_dim = model.config.hidden_size;
    for scatter in scatters {
        let owned_media_gpu: Option<GpuTensor>;
        let media_gpu: &GpuTensor = if media_tensors.is_empty() {
            let slot = plan.media().get(scatter.slot_index).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "missing plan.media() slot for index {}",
                    scatter.slot_index
                ))
            })?;
            owned_media_gpu = Some(encode_media_slot_gpu_tensor(model, slot)?);
            owned_media_gpu.as_ref().ok_or_else(|| {
                flm_common::Error::Compute("failed to allocate GPU media tensor".to_owned())
            })?
        } else {
            media_tensors
                .get(scatter.slot_index)
                .copied()
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "missing GPU media tensor for slot {}",
                        scatter.slot_index
                    ))
                })?
        };
        let dst_positions_gpu = GpuTensor::from_u32(
            Arc::clone(&model.context),
            Shape::from([scatter.dst_positions.len()]),
            &scatter.dst_positions,
        )?;
        flm_ops::kernels::scatter_rows::scatter_rows_gpu(
            kernels.scatter_rows.as_ref(),
            media_gpu,
            &dst_positions_gpu,
            out_h_gpu,
            scatter.num_rows,
            hidden_dim,
        )?;
    }
    Ok(())
}

/// Process a [`flm_tokenizer::plan::PromptPlan`] with pre-resident [`GpuTensor`] media embeddings
/// end-to-end on device with zero host embedding bounce or KV sync round-trips (`L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if plan validation fails, `out_logits` length mismatches `vocab_size`,
/// or GPU/CPU forward evaluation fails.
pub fn prefill_plan_with_gpu_media(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_tensors: &[&GpuTensor],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    prefill_plan_with_gpu_media_mrope(
        model,
        plan,
        media_tensors,
        None,
        state,
        chunk_size,
        out_logits,
    )
}

/// Process a [`flm_tokenizer::plan::PromptPlan`] with pre-resident [`GpuTensor`] media embeddings
/// and optional explicit 3D `M-RoPE` section pair widths `[s0, s1, s2]` (`L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if plan validation, coordinate shapes, or GPU execution fails.
pub fn prefill_plan_with_gpu_media_mrope(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_tensors: &[&GpuTensor],
    mrope_sections: Option<[u32; 3]>,
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    plan.validate()?;
    if plan.is_empty() {
        return Ok(());
    }
    if out_logits.len() != model.config.vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "Output logits buffer length ({}) does not match model vocab size ({})",
            out_logits.len(),
            model.config.vocab_size
        )));
    }
    if model.context.is_lost() {
        return Err(flm_common::Error::DeviceLost(
            "Vulkan compute device is lost".to_owned(),
        ));
    }

    let (effective_plan_cow, owned_gpu_media) =
        media_encode::resolve_dynamic_media_plan_and_gpu_tensors(model, plan, media_tensors)?;
    let effective_plan = effective_plan_cow.as_ref();
    let effective_gpu_refs: Vec<&GpuTensor> = if owned_gpu_media.is_empty() {
        media_tensors.to_vec()
    } else {
        owned_gpu_media.iter().collect()
    };

    let mrope_spec = match (mrope_sections, effective_plan.positions().coordinates()) {
        (Some(sections), Some(coords)) => Some((coords, sections)),
        (Some(_), None) => {
            return Err(flm_common::Error::InvalidShape(
                "mrope_sections specified on PromptPlan with Linear PositionPlan".to_owned(),
            ));
        }
        (None, _) => None,
    };

    if effective_plan.media().is_empty() && effective_gpu_refs.is_empty() && mrope_spec.is_none() {
        let tokens_buf;
        let tokens: &[u32] = if let Some(slice) = effective_plan.as_flat_tokens() {
            slice
        } else {
            tokens_buf = effective_plan.flatten_tokens();
            &tokens_buf
        };
        prefill_tokens_internal(model, tokens, state, chunk_size, out_logits)?;
        if effective_plan.positions().is_mrope() {
            state.step = (effective_plan.max_position() as usize).saturating_add(1);
        }
        return Ok(());
    }

    let is_gpu_session = can_use_batched_gpu_multimodal_prefill(model, state);

    if !is_gpu_session {
        let mut host_media: Vec<Vec<f32>> = Vec::with_capacity(effective_gpu_refs.len());
        for &t in &effective_gpu_refs {
            host_media.push(t.read_f32()?);
        }
        let host_refs: Vec<&[f32]> = host_media.iter().map(Vec::as_slice).collect();
        return prefill_plan_cpu_fallback(
            model,
            effective_plan,
            &host_refs,
            mrope_spec,
            state,
            out_logits,
        );
    }

    crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_logits.as_ptr() as usize);
    state.last_sampled_token = None;
    let total_tokens = effective_plan.len();
    let hidden_dim = model.config.hidden_size;

    crate::decode::shift_context_at_position_limit(
        model,
        state,
        crate::decode::ContextShiftTrigger::Prefill,
        total_tokens,
    )?;
    let cached_tokens = state.token_history.len().max(state.step);
    guards::ensure_within_max_positions(model, cached_tokens, total_tokens)?;

    let out_h_gpu = GpuTensor::alloc_f32(
        Arc::clone(&model.context),
        Shape::from([total_tokens, hidden_dim]),
    )?;
    assemble_prompt_plan_embeddings_gpu(
        model,
        effective_plan,
        &effective_gpu_refs,
        &out_h_gpu,
        state,
    )?;

    let effective_chunk_size = derive_effective_prefill_chunk_size(model, chunk_size);
    let flat_tokens = effective_plan.flatten_tokens();
    state.token_history.reserve(flat_tokens.len());
    let prev_cpu_logits_required = state.is_cpu_logits_required();
    state.set_cpu_logits_required(true);

    let gpu_res = gpu_batched_tail::run_gpu_batched_with_device_embeddings(
        ChunkedPrefill::new(effective_chunk_size),
        model,
        &flat_tokens,
        &out_h_gpu,
        mrope_spec,
        state,
        out_logits,
    );
    state.set_cpu_logits_required(prev_cpu_logits_required);
    gpu_res?;

    GPU_MULTIMODAL_PREFILL_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    state.device_state_dirty = crate::state::DeviceSyncState::Dirty;

    if !state.is_resident_mode_fully_resident()
        && !state.is_prerouter_staged()
        && model.has_prerouter()
    {
        state.stage_prerouter(model);
        let prefetched = state.trigger_prerouter_prefetch_all_with_model(model)?;
        tracing::trace!(prefetched, "triggered GPU multimodal prerouter prefetch");
    }

    if effective_plan.positions().is_mrope() {
        state.step = (effective_plan.max_position() as usize).saturating_add(1);
    }
    Ok(())
}

fn upload_host_media_slices_to_gpu(
    model: &Model,
    media_embeddings: &[&[f32]],
) -> flm_common::Result<Vec<GpuTensor>> {
    let hidden_dim = model.config.hidden_size;
    let mut uploaded = Vec::with_capacity(media_embeddings.len());
    for &slice in media_embeddings {
        let rows = slice
            .len()
            .checked_div(hidden_dim.max(1))
            .unwrap_or(1)
            .max(1);
        uploaded.push(GpuTensor::from_f32(
            Arc::clone(&model.context),
            Shape::from([rows, hidden_dim]),
            slice,
        )?);
    }
    Ok(uploaded)
}

fn prefill_plan_cpu_fallback(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_embeddings: &[&[f32]],
    mrope_spec: Option<(&[[u32; 3]], [u32; 3])>,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let hidden_dim = model.config.hidden_size;
    let total_tokens = plan.len();
    let mut assembled_h = vec![0.0_f32; total_tokens.saturating_mul(hidden_dim)];
    let is_raw_cpu_ctx = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some();

    if state.force_cpu || is_raw_cpu_ctx || !can_use_gpu_multimodal_embed_gather(model, None) {
        assemble_prompt_plan_embeddings(model, plan, media_embeddings, &mut assembled_h)?;
    } else {
        let uploaded_media = upload_host_media_slices_to_gpu(model, media_embeddings)?;
        let media_refs: Vec<&GpuTensor> = uploaded_media.iter().collect();
        let out_h_gpu = GpuTensor::alloc_f32(
            Arc::clone(&model.context),
            Shape::from([total_tokens, hidden_dim]),
        )?;
        assemble_prompt_plan_embeddings_gpu(model, plan, &media_refs, &out_h_gpu, state)?;
        assembled_h.copy_from_slice(&out_h_gpu.read_f32()?);
    }

    if state.gpu_state.is_some()
        && state.step > 0
        && state.device_state_dirty == crate::state::DeviceSyncState::Dirty
    {
        inc_prefill_host_syncs();
        state.model_state.sync_from_device(state.step)?;
        state.device_state_dirty = crate::state::DeviceSyncState::Clean;
    }

    let cached_tokens = state.token_history.len().max(state.step);
    guards::ensure_within_max_positions(model, cached_tokens, total_tokens)?;
    let flat_tokens = plan.flatten_tokens();
    state.token_history.extend_from_slice(&flat_tokens);
    model.forward_with_embeddings_mrope(
        &assembled_h,
        &flat_tokens,
        total_tokens,
        mrope_spec,
        &mut state.model_state,
        out_logits,
    )?;
    state.step = state.step.saturating_add(total_tokens);

    if (!state.force_cpu && !is_raw_cpu_ctx) || state.gpu_state.is_some() {
        guards::ensure_gpu_state_after_host_prefill(model, state)?;
        let max_context = model.config.max_position_embeddings.max(1);
        state.model_state.ensure_device_capacity(
            model.context.as_ref(),
            state.step.max(1).min(max_context),
            state.step,
            max_context,
        )?;
        state.model_state.sync_to_device()?;
        state.device_state_dirty = crate::state::DeviceSyncState::Clean;
        if let Some(ref gpu) = state.gpu_state
            && let Some(hidden) = state.model_state.current_hidden_slice(hidden_dim)
            && !hidden.is_empty()
            && let Err(err) = gpu.h_buf.write(hidden)
        {
            tracing::debug!(error = %err, "failed to write final multimodal hidden state to GPU h_buf");
        }
    }

    if model.has_prerouter() {
        state.stage_prerouter(model);
        let prefetched = state.trigger_prerouter_prefetch_all_with_model(model)?;
        tracing::trace!(prefetched, "triggered multimodal prerouter prefetch");
    }
    if plan.positions().is_mrope() {
        state.step = (plan.max_position() as usize).saturating_add(1);
    }
    Ok(())
}

/// Process a [`flm_tokenizer::plan::PromptPlan`] with explicit media slot embeddings
/// via GPU-resident batched `embed_gather` + `scatter_rows` + GPU batched prefill (`L85.B.5`, `L115.B.1`, `L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if plan validation fails, `out_logits` length mismatches vocab size,
/// or forward evaluation fails.
pub fn prefill_plan_with_media(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    media_embeddings: &[&[f32]],
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    plan.validate()?;
    if plan.is_empty() {
        return Ok(());
    }
    if out_logits.len() != model.config.vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "Output logits buffer length ({}) does not match model vocab size ({})",
            out_logits.len(),
            model.config.vocab_size
        )));
    }

    if plan.media().is_empty() && media_embeddings.is_empty() {
        let tokens_buf;
        let tokens: &[u32] = if let Some(slice) = plan.as_flat_tokens() {
            slice
        } else {
            tokens_buf = plan.flatten_tokens();
            &tokens_buf
        };
        prefill_tokens_internal(model, tokens, state, chunk_size, out_logits)?;
        if plan.positions().is_mrope() {
            state.step = (plan.max_position() as usize).saturating_add(1);
        }
        return Ok(());
    }

    let (effective_plan_cow, owned_media) =
        resolve_dynamic_media_plan_and_embeddings(model, plan, media_embeddings)?;
    let effective_plan = effective_plan_cow.as_ref();
    let effective_media_refs: Vec<&[f32]> = if owned_media.is_empty() {
        media_embeddings.to_vec()
    } else {
        owned_media.iter().map(Vec::as_slice).collect()
    };

    let cached_tokens = state.token_history.len().max(state.step);
    guards::ensure_within_max_positions(model, cached_tokens, effective_plan.len())?;

    let is_gpu_session = can_use_batched_gpu_multimodal_prefill(model, state);
    if is_gpu_session {
        let uploaded_media = upload_host_media_slices_to_gpu(model, &effective_media_refs)?;
        let media_refs: Vec<&GpuTensor> = uploaded_media.iter().collect();
        return prefill_plan_with_gpu_media(
            model,
            effective_plan,
            &media_refs,
            state,
            chunk_size,
            out_logits,
        );
    }

    prefill_plan_cpu_fallback(
        model,
        effective_plan,
        &effective_media_refs,
        None,
        state,
        out_logits,
    )
}

/// Process a [`flm_tokenizer::plan::PromptPlan`] in chunks and update session state (`L68.B.1`, `L85.B.5`, `L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the plan fails validation, if `out_logits` length does not
/// match model vocab size, or if model forward evaluation encounters an error.
pub fn prefill_plan(
    model: &Model,
    plan: &flm_tokenizer::plan::PromptPlan,
    state: &mut SessionState,
    chunk_size: Option<PrefillChunkSize>,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    prefill_plan_with_media(model, plan, &[], state, chunk_size, out_logits)
}

impl crate::Engine {
    /// Prefill a [`flm_tokenizer::plan::PromptPlan`] with explicit host media slot embeddings (`L85.B.5`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if plan validation, embedding gather/scatter, or forward evaluation fails.
    pub fn prefill_plan_with_media(
        &self,
        plan: &flm_tokenizer::plan::PromptPlan,
        media_embeddings: &[&[f32]],
        state: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        let res = prefill_plan_with_media(
            &self.model,
            plan,
            media_embeddings,
            state,
            chunk_size.or(Some(self.prefill_chunk_size)),
            out_logits,
        );
        self.update_live_residency(state);
        res
    }

    /// Prefill a [`flm_tokenizer::plan::PromptPlan`] with GPU-resident [`GpuTensor`] media slot
    /// embeddings end-to-end on device with zero host readbacks (`L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if plan validation, embedding gather/scatter, or forward evaluation fails.
    pub fn prefill_plan_with_gpu_media(
        &self,
        plan: &flm_tokenizer::plan::PromptPlan,
        media_tensors: &[&GpuTensor],
        state: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        let res = prefill_plan_with_gpu_media(
            &self.model,
            plan,
            media_tensors,
            state,
            chunk_size.or(Some(self.prefill_chunk_size)),
            out_logits,
        );
        self.update_live_residency(state);
        res
    }
}
