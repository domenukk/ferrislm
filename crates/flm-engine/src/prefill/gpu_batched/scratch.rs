//! Device-resident [`GpuPrefillScratch`] arena and [`TileExpertUnionWorkspace`] (`L153.C.5`, `L180.E`).

use std::sync::Arc;

use flm_model::{MlpModule, model::Model};
use gpu_compute::TypedBuffer;

use crate::{
    decode::helpers::map_compute_error,
    prefill::{CsrExpertBuckets, SMALL_M_MAX_BATCH},
};

const ROUTER_MASKS_BUF_LEN: usize = 4;

/// Total number of dedicated device buffer roles allocated in this prefill scratch arena (`L153.C.5`).
pub const PREFILL_SCRATCH_ROLE_COUNT: usize = 26;

/// Number of dynamically sized token vector roles in the scratch arena (`L153.C.5`).
pub const PREFILL_SCRATCH_DYNAMIC_ROLE_COUNT: usize = 5;

/// Number of fixed single-buffer roles in the scratch arena (`L153.C.5`).
pub const PREFILL_SCRATCH_FIXED_ROLE_COUNT: usize =
    PREFILL_SCRATCH_ROLE_COUNT - PREFILL_SCRATCH_DYNAMIC_ROLE_COUNT;

#[derive(Debug)]
pub(in crate::prefill) struct TileExpertUnionWorkspace {
    pub(in crate::prefill) unique_expert_slots: Vec<u32>,
    pub(in crate::prefill) token_expert_mask: Vec<u32>,
    expert_to_u: Vec<usize>,
    pub(in crate::prefill) slot_to_unique_idx: Vec<usize>,
}

impl TileExpertUnionWorkspace {
    fn new(max_tile_slots: usize, num_experts: usize) -> Self {
        Self {
            unique_expert_slots: Vec::with_capacity(max_tile_slots.max(1)),
            token_expert_mask: Vec::with_capacity(max_tile_slots.max(1)),
            expert_to_u: vec![usize::MAX; num_experts.max(1)],
            slot_to_unique_idx: vec![0usize; max_tile_slots.max(1)],
        }
    }

    pub(in crate::prefill) fn populate_from_tile(
        &mut self,
        top_k_indices_flat: &[u32],
        csr_buckets: Option<&CsrExpertBuckets>,
        tile_start: usize,
        tile_m: usize,
        top_k: usize,
        num_experts: usize,
    ) {
        let tile_end = tile_start + tile_m;
        self.unique_expert_slots.clear();
        self.token_expert_mask.clear();
        self.expert_to_u.fill(usize::MAX);
        self.slot_to_unique_idx.fill(0);

        if let Some(buckets) = csr_buckets {
            for expert_id in 0..num_experts {
                let Some(range) = buckets.expert_range(expert_id) else {
                    continue;
                };
                if range.is_empty() {
                    continue;
                }
                let mut mask = 0u32;
                for &tok_u32 in buckets.token_indices.get(range).unwrap_or(&[]) {
                    let tok = tok_u32 as usize;
                    if tok >= tile_start && tok < tile_end {
                        mask |= 1u32 << (tok - tile_start);
                    }
                }
                if mask != 0 {
                    match u32::try_from(expert_id) {
                        Ok(exp_u32) => {
                            let u_idx = self.unique_expert_slots.len();
                            if let Some(slot) = self.expert_to_u.get_mut(expert_id) {
                                *slot = u_idx;
                            }
                            self.unique_expert_slots.push(exp_u32);
                            self.token_expert_mask.push(mask);
                        }
                        Err(err) => {
                            tracing::warn!(
                                expert_id,
                                error = %err,
                                "CSR expert_id overflows u32; skipping tile expert entry"
                            );
                        }
                    }
                }
            }
        }

        for m in 0..tile_m {
            let tok = tile_start + m;
            for s in 0..top_k {
                let exp = match top_k_indices_flat.get(tok * top_k + s) {
                    Some(&val) => val,
                    None => 0,
                };
                let exp_usize = (exp as usize).min(self.expert_to_u.len().saturating_sub(1));
                let u_idx = if let Some(&existing) = self.expert_to_u.get(exp_usize)
                    && existing != usize::MAX
                {
                    if let Some(m_word) = self.token_expert_mask.get_mut(existing) {
                        *m_word |= 1u32 << m;
                    }
                    existing
                } else {
                    let new_u = self.unique_expert_slots.len();
                    if let Some(slot) = self.expert_to_u.get_mut(exp_usize) {
                        *slot = new_u;
                    }
                    self.unique_expert_slots.push(exp);
                    self.token_expert_mask.push(1u32 << m);
                    new_u
                };
                if let Some(dst) = self.slot_to_unique_idx.get_mut(m * top_k + s) {
                    *dst = u_idx;
                }
            }
        }

        if self.unique_expert_slots.is_empty() {
            self.unique_expert_slots.push(0);
            self.token_expert_mask.push(1);
        }
    }
}

/// Device-resident GPU scratch buffer arena for batched chunked prefill execution (`L153.C.5`).
#[derive(Debug)]
pub struct GpuPrefillScratch {
    /// Maximum chunk token capacity allocated for this scratch arena (`L153.C.5`).
    pub max_chunk_m: usize,
    pub(in crate::prefill) gather_qmm_small_m_slot_pool_kernel:
        Option<Arc<dyn gpu_compute::ComputeKernel>>,
    pub(in crate::prefill) chunk_tokens_buf: TypedBuffer<u32>,
    pub(in crate::prefill) h_batch_buf: TypedBuffer<f32>,
    pub(in crate::prefill) h_tokens: Vec<TypedBuffer<f32>>,
    pub(in crate::prefill) m_in_tokens: Vec<TypedBuffer<f32>>,
    pub(in crate::prefill) mlp_out_tokens: Vec<TypedBuffer<f32>>,
    pub(in crate::prefill) expert_out_tokens: Vec<TypedBuffer<f32>>,
    pub(in crate::prefill) m_in_batch_buf: TypedBuffer<f32>,
    pub(in crate::prefill) m_in_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) indices_tokens: Vec<TypedBuffer<u32>>,
    pub(in crate::prefill) weights_tokens: Vec<TypedBuffer<f32>>,
    pub(in crate::prefill) resolved_slots_tokens: Vec<TypedBuffer<u32>>,
    pub(in crate::prefill) router_masks_buf: TypedBuffer<u32>,
    pub(in crate::prefill) dense_gate_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) dense_up_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) dense_gate_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) dense_up_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) shared_gate_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) shared_up_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) shared_gate_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) shared_up_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) routed_gate_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) routed_up_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) routed_out_tok_buf: TypedBuffer<f32>,
    pub(in crate::prefill) chunk_predictions_buf: TypedBuffer<u32>,
    pub(in crate::prefill) unique_slots_buf: TypedBuffer<u32>,
    pub(in crate::prefill) token_mask_buf: TypedBuffer<u32>,
    pub(in crate::prefill) routed_gate_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) routed_up_tile_buf: TypedBuffer<f32>,
    pub(in crate::prefill) host_h: Vec<f32>,
    pub(in crate::prefill) top_k_indices_flat: Vec<u32>,
    pub(in crate::prefill) union_ws: TileExpertUnionWorkspace,
    pub(in crate::prefill) router_tok_stride_elements: usize,
    pub(in crate::prefill) kda_batch: Option<crate::prefill::gpu_batched_kda::KdaBatchScratch>,
    pub(in crate::prefill) gqa_batch: Option<crate::prefill::gpu_batched_gqa::GqaBatchScratch>,
    pub(in crate::prefill) mla_batch: Option<crate::prefill::gpu_batched_mla::MlaBatchScratch>,
    pub(in crate::prefill) dense_batch: Option<crate::prefill::gpu_batched_mlp::DenseBatchScratch>,
    pub(in crate::prefill) routed_wave_batch:
        Option<crate::prefill::gpu_batched_mlp::RoutedWaveBatchScratch>,
    pub(in crate::prefill) router_batch:
        Option<crate::prefill::gpu_batched_mlp::RouterBatchScratch>,
    pub(in crate::prefill) moe_csr_batch:
        Option<crate::prefill::gpu_batched_mlp::MoeCsrBatchScratch>,
    /// Per-session lazily grown M-RoPE chunk coordinate buffer (exclusively owned by this scratch
    /// arena so concurrent sessions never alias or evict each other's coordinate uploads).
    pub(in crate::prefill) mrope_coords_buf: Option<Arc<TypedBuffer<u32>>>,
    /// Per-arena adaptive prefill chunk size controller (`L153.H.5`).
    pub adaptive_chunk_controller: crate::prefill::AdaptivePrefillChunkController,
}

impl GpuPrefillScratch {
    /// Number of distinct buffer roles allocated by this scratch arena (`L153.C.5`).
    #[must_use]
    pub const fn role_count() -> usize {
        PREFILL_SCRATCH_ROLE_COUNT
    }

    /// Total number of dedicated device buffers allocated by this prefill scratch arena (`L153.C.5`).
    #[must_use]
    pub const fn allocated_buffer_count(&self) -> usize {
        let per_token_h_and_m_in = if self.h_tokens.len() > 1 {
            self.h_tokens.len() + self.m_in_tokens.len()
        } else {
            0
        };
        PREFILL_SCRATCH_FIXED_ROLE_COUNT
            + per_token_h_and_m_in
            + self.mlp_out_tokens.len()
            + self.expert_out_tokens.len()
            + self.indices_tokens.len()
            + self.weights_tokens.len()
            + self.resolved_slots_tokens.len()
    }

    /// Return the total number of allocated GPU buffers in this scratch arena (`L153.C.5`).
    #[must_use]
    pub const fn buffer_count(&self) -> usize {
        self.allocated_buffer_count()
    }

    /// Construct a new prefill scratch arena for `model` with capacity `max_chunk_m` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn new_with_capacity(model: &Model, max_chunk_m: usize) -> flm_common::Result<Self> {
        Self::new(model, max_chunk_m)
    }

    /// Return a sub-buffer binding slice for input activation of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_h_binding(
        &self,
        t: usize,
        hidden_dim: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        gpu_compute::BindingSlice::elements(
            &self.h_batch_buf,
            t.saturating_mul(hidden_dim),
            hidden_dim,
        )
    }

    /// Return a sub-buffer binding slice for intermediate activation of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_m_in_binding(
        &self,
        t: usize,
        hidden_dim: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        gpu_compute::BindingSlice::elements(
            &self.m_in_batch_buf,
            t.saturating_mul(hidden_dim),
            hidden_dim,
        )
    }

    /// Return a sub-buffer binding slice for router indices of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_indices_binding(
        &self,
        t: usize,
        top_k: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        let buf = self
            .indices_tokens
            .first()
            .ok_or(gpu_compute::DeviceError::OutOfBounds {
                offset: 0,
                size: 0,
                buffer_size: 0,
            })?;
        gpu_compute::BindingSlice::elements(
            buf,
            t.saturating_mul(self.router_tok_stride_elements),
            top_k,
        )
    }

    /// Return a sub-buffer binding slice for router weights of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_weights_binding(
        &self,
        t: usize,
        top_k: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        let buf = self
            .weights_tokens
            .first()
            .ok_or(gpu_compute::DeviceError::OutOfBounds {
                offset: 0,
                size: 0,
                buffer_size: 0,
            })?;
        gpu_compute::BindingSlice::elements(
            buf,
            t.saturating_mul(self.router_tok_stride_elements),
            top_k,
        )
    }

    /// Return a sub-buffer binding slice for resolved slots of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_resolved_slots_binding(
        &self,
        t: usize,
        top_k: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        let buf =
            self.resolved_slots_tokens
                .first()
                .ok_or(gpu_compute::DeviceError::OutOfBounds {
                    offset: 0,
                    size: 0,
                    buffer_size: 0,
                })?;
        gpu_compute::BindingSlice::elements(
            buf,
            t.saturating_mul(self.router_tok_stride_elements),
            top_k,
        )
    }

    /// Return a sub-buffer binding slice for MLP output of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_mlp_out_binding(
        &self,
        t: usize,
        hidden_dim: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        let buf = self
            .mlp_out_tokens
            .first()
            .ok_or(gpu_compute::DeviceError::OutOfBounds {
                offset: 0,
                size: 0,
                buffer_size: 0,
            })?;
        gpu_compute::BindingSlice::elements(buf, t.saturating_mul(hidden_dim), hidden_dim)
    }

    /// Return a sub-buffer binding slice for expert output of token `t` (`L153.C.5`).
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if the token offset exceeds buffer capacity.
    pub fn token_expert_out_binding(
        &self,
        t: usize,
        top_k: usize,
        hidden_dim: usize,
    ) -> Result<gpu_compute::BindingSlice<'_>, gpu_compute::DeviceError> {
        let buf = self
            .expert_out_tokens
            .first()
            .ok_or(gpu_compute::DeviceError::OutOfBounds {
                offset: 0,
                size: 0,
                buffer_size: 0,
            })?;
        let per_tok_elems = top_k.saturating_mul(hidden_dim);
        gpu_compute::BindingSlice::elements(buf, t.saturating_mul(per_tok_elems), per_tok_elems)
    }

    pub(in crate::prefill) fn new(model: &Model, max_chunk_m: usize) -> flm_common::Result<Self> {
        let ctx = model.context.as_ref();
        let hidden_dim = model.config.hidden_size.max(1);
        let mut top_k = model.config.num_experts_per_tok.max(1);
        let mut num_experts = model.config.num_experts.max(1);
        let mut max_dense_inter = model.config.intermediate_size.max(1);
        let mut max_shared_inter = model
            .config
            .moe_shared_expert_intermediate_size
            .max(model.config.moe_intermediate_size)
            .max(1);
        let mut max_moe_inter = model.config.moe_intermediate_size.max(1);
        for layer in &model.layers {
            match &layer.mlp {
                MlpModule::Dense(d) => {
                    max_dense_inter = max_dense_inter.max(d.intermediate_size);
                }
                MlpModule::Moe(m) => {
                    top_k = top_k.max(m.top_k);
                    num_experts = num_experts.max(m.num_experts);
                    max_moe_inter = max_moe_inter.max(m.moe_intermediate_size);
                    max_shared_inter = max_shared_inter.max(m.shared_gate_proj.out_features);
                }
            }
        }
        let max_tile_slots = SMALL_M_MAX_BATCH.saturating_mul(top_k).max(1);
        let max_tile_unique = max_tile_slots.min(num_experts).max(1);

        let min_align = crate::prefill::batched_gemm::min_storage_offset_alignment_bytes(ctx);
        let align_elements = (min_align.div_ceil(size_of::<u32>())).max(1);
        let router_tok_stride_elements = top_k.max(1).next_multiple_of(align_elements);

        let chunk_tokens_buf = TypedBuffer::<u32>::storage(ctx, max_chunk_m.max(1))
            .map_err(|e| map_compute_error(model, &e))?;
        let h_batch_buf = TypedBuffer::<f32>::storage(ctx, max_chunk_m * hidden_dim)
            .map_err(|e| map_compute_error(model, &e))?;
        let m_in_batch_buf = TypedBuffer::<f32>::storage(ctx, max_chunk_m * hidden_dim)
            .map_err(|e| map_compute_error(model, &e))?;
        let batch_rows = max_chunk_m;
        let needs_per_token_buffers = max_chunk_m > 1
            && !(hidden_dim.saturating_mul(size_of::<f32>())).is_multiple_of(min_align);
        let h_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<f32>(model, max_chunk_m, hidden_dim)?
        } else {
            vec![h_batch_buf.clone()]
        };
        let m_in_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<f32>(model, max_chunk_m, hidden_dim)?
        } else {
            vec![m_in_batch_buf.clone()]
        };
        let mlp_out_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<f32>(model, max_chunk_m, hidden_dim)?
        } else {
            alloc_token_buffers::<f32>(model, 1.min(max_chunk_m), max_chunk_m * hidden_dim)?
        };
        let expert_out_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<f32>(model, max_chunk_m, top_k * hidden_dim)?
        } else {
            alloc_token_buffers::<f32>(model, 1.min(max_chunk_m), max_chunk_m * top_k * hidden_dim)?
        };
        let m_in_tile_buf = TypedBuffer::<f32>::storage(ctx, SMALL_M_MAX_BATCH * hidden_dim)
            .map_err(|e| map_compute_error(model, &e))?;
        let indices_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<u32>(model, max_chunk_m, top_k)?
        } else {
            alloc_token_buffers::<u32>(
                model,
                1.min(max_chunk_m),
                max_chunk_m * router_tok_stride_elements,
            )?
        };
        let weights_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<f32>(model, max_chunk_m, top_k)?
        } else {
            alloc_token_buffers::<f32>(
                model,
                1.min(max_chunk_m),
                max_chunk_m * router_tok_stride_elements,
            )?
        };
        let resolved_slots_tokens = if needs_per_token_buffers {
            alloc_token_buffers::<u32>(model, max_chunk_m, top_k)?
        } else {
            alloc_token_buffers::<u32>(
                model,
                1.min(max_chunk_m),
                max_chunk_m * router_tok_stride_elements,
            )?
        };
        let dense_tile_cap = max_chunk_m.max(SMALL_M_MAX_BATCH) * max_dense_inter;
        let dense_gate_tile_buf = TypedBuffer::<f32>::storage(ctx, dense_tile_cap)
            .map_err(|e| map_compute_error(model, &e))?;
        let dense_up_tile_buf = TypedBuffer::<f32>::storage(ctx, dense_tile_cap)
            .map_err(|e| map_compute_error(model, &e))?;
        let dense_gate_tok_buf = TypedBuffer::<f32>::storage(ctx, max_dense_inter)
            .map_err(|e| map_compute_error(model, &e))?;
        let dense_up_tok_buf = TypedBuffer::<f32>::storage(ctx, max_dense_inter)
            .map_err(|e| map_compute_error(model, &e))?;

        let shared_gate_tile_buf =
            TypedBuffer::<f32>::storage(ctx, SMALL_M_MAX_BATCH * max_shared_inter)
                .map_err(|e| map_compute_error(model, &e))?;
        let shared_up_tile_buf =
            TypedBuffer::<f32>::storage(ctx, SMALL_M_MAX_BATCH * max_shared_inter)
                .map_err(|e| map_compute_error(model, &e))?;
        let shared_gate_tok_buf = TypedBuffer::<f32>::storage(ctx, max_shared_inter)
            .map_err(|e| map_compute_error(model, &e))?;
        let shared_up_tok_buf = TypedBuffer::<f32>::storage(ctx, max_shared_inter)
            .map_err(|e| map_compute_error(model, &e))?;
        let router_masks_buf = TypedBuffer::<u32>::storage(ctx, ROUTER_MASKS_BUF_LEN)
            .map_err(|e| map_compute_error(model, &e))?;
        let routed_gate_tok_buf = TypedBuffer::<f32>::storage(ctx, top_k * max_moe_inter)
            .map_err(|e| map_compute_error(model, &e))?;
        let routed_up_tok_buf = TypedBuffer::<f32>::storage(ctx, top_k * max_moe_inter)
            .map_err(|e| map_compute_error(model, &e))?;
        let routed_out_tok_buf = TypedBuffer::<f32>::storage(ctx, top_k * hidden_dim)
            .map_err(|e| map_compute_error(model, &e))?;
        let chunk_predictions_buf = TypedBuffer::<u32>::storage(ctx, max_chunk_m * top_k)
            .map_err(|e| map_compute_error(model, &e))?;
        let unique_slots_buf = TypedBuffer::<u32>::storage(ctx, max_tile_slots)
            .map_err(|e| map_compute_error(model, &e))?;
        let token_mask_buf = TypedBuffer::<u32>::storage(ctx, max_tile_slots)
            .map_err(|e| map_compute_error(model, &e))?;
        let routed_tile_cap = (SMALL_M_MAX_BATCH * max_tile_unique * max_moe_inter)
            .max(max_tile_slots * max_moe_inter);
        let routed_gate_tile_buf = TypedBuffer::<f32>::storage(ctx, routed_tile_cap)
            .map_err(|e| map_compute_error(model, &e))?;
        let routed_up_tile_buf = TypedBuffer::<f32>::storage(ctx, routed_tile_cap)
            .map_err(|e| map_compute_error(model, &e))?;

        let host_h = vec![0.0f32; max_chunk_m * hidden_dim];
        let top_k_indices_flat = vec![0u32; max_chunk_m * top_k];
        let union_ws = TileExpertUnionWorkspace::new(max_tile_slots, num_experts);
        let initial_chunk_size = crate::prefill::PrefillChunkSize::new(max_chunk_m.max(1))?;
        let adaptive_chunk_controller = crate::prefill::AdaptivePrefillChunkController::new(
            crate::prefill::AdaptiveChunkConfig::for_driver_chunk_size(initial_chunk_size)?,
        )?;

        Ok(Self {
            max_chunk_m,
            gather_qmm_small_m_slot_pool_kernel: None,
            chunk_tokens_buf,
            h_batch_buf,
            h_tokens,
            m_in_tokens,
            mlp_out_tokens,
            expert_out_tokens,
            m_in_batch_buf,
            m_in_tile_buf,
            indices_tokens,
            weights_tokens,
            resolved_slots_tokens,
            router_masks_buf,
            dense_gate_tile_buf,
            dense_up_tile_buf,
            dense_gate_tok_buf,
            dense_up_tok_buf,
            shared_gate_tile_buf,
            shared_up_tile_buf,
            shared_gate_tok_buf,
            shared_up_tok_buf,
            routed_gate_tok_buf,
            routed_up_tok_buf,
            routed_out_tok_buf,
            chunk_predictions_buf,
            unique_slots_buf,
            token_mask_buf,
            routed_gate_tile_buf,
            routed_up_tile_buf,
            host_h,
            top_k_indices_flat,
            union_ws,
            router_tok_stride_elements,
            kda_batch: crate::prefill::gpu_batched_kda::KdaBatchScratch::for_model(
                model, batch_rows,
            )?,
            gqa_batch: crate::prefill::gpu_batched_gqa::GqaBatchScratch::for_model(
                model, batch_rows,
            )?,
            mla_batch: crate::prefill::gpu_batched_mla::MlaBatchScratch::for_model(
                model, batch_rows,
            )?,
            dense_batch: crate::prefill::gpu_batched_mlp::DenseBatchScratch::for_model(
                model, batch_rows,
            )?,
            routed_wave_batch: crate::prefill::gpu_batched_mlp::RoutedWaveBatchScratch::for_model(
                model, batch_rows,
            )?,
            router_batch: crate::prefill::gpu_batched_mlp::RouterBatchScratch::for_model(
                model, batch_rows,
            )?,
            moe_csr_batch: crate::prefill::gpu_batched_mlp::MoeCsrBatchScratch::for_model(
                model, batch_rows,
            )?,
            mrope_coords_buf: None,
            adaptive_chunk_controller,
        })
    }
}

fn alloc_token_buffers<T: gpu_compute::layout::ShaderType + Send + Sync + 'static>(
    model: &Model,
    count: usize,
    elems_per_tok: usize,
) -> flm_common::Result<Vec<TypedBuffer<T>>> {
    let mut vec = Vec::with_capacity(count);
    for _ in 0..count {
        let buf = TypedBuffer::<T>::storage(model.context.as_ref(), elems_per_tok.max(1))
            .map_err(|e| map_compute_error(model, &e))?;
        vec.push(buf);
    }
    Ok(vec)
}
