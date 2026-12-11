//! Fused two-stage `LoRA` projection-group dispatch helpers for [`ProjDispatch`].

use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use super::{
    BYPASS_RECORD_QMV_PLAN, ComputeResultExt, ERR_EPILOGUE_PLAN, ERR_LORA_BINDINGS_MISSING,
    ERR_LORA_MODULE_MISSING, ERR_LORA_RANK_OVERFLOW, ERR_LORA_SCRATCH_MISSING,
    ERR_SLOT_POOL_ON_DENSE_QMV, MAX_GRID_DIM_X, PackedFallbackKind, ProjDispatch,
    QuantScaleBiasBindings, get_or_compile_packed_qgemv_fallback, infer_affine4_group_size_u32,
};

/// Kernel bundle for recording a projection group with fused two-stage `LoRA` epilogue (`L83.A.3`).
#[derive(Debug, Clone, Copy)]
pub struct FusedLoraProjKernels<'a> {
    /// Standard 4-bit GEMV kernel (`ID_QMV_4BIT`) for base projections without active `LoRA`.
    pub qmv: &'a dyn ComputeKernel,
    /// Stage-1 `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`).
    pub lora_down_batch: &'a dyn ComputeKernel,
    /// Stage-2 fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`).
    pub qmv_lora_epilogue: &'a dyn ComputeKernel,
    /// Fallback `LoRA` down-projection kernel (`ID_GEMV_LORA_A`) for non-standard ranks.
    pub gemv_lora_a: &'a dyn ComputeKernel,
    /// Fallback `LoRA` up-projection accumulate kernel (`ID_GEMV_LORA_B_ADD`) for non-standard ranks.
    pub gemv_lora_b_add: &'a dyn ComputeKernel,
}

impl ProjDispatch<'_> {
    /// Record a single projection using the active or resolved [`flm_ops::registry::MatmulPlan`] (`L83.A.3` / `L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if recording fails.
    pub fn record_fused_proj(
        &self,
        cmd: &mut CommandStream,
        kernels: &FusedLoraProjKernels<'_>,
        lora_scratch: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        self.record_fused_proj_with_plan(cmd, kernels, lora_scratch, plan)
    }

    /// Record a single projection using an explicit resolved [`flm_ops::registry::MatmulPlan`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if recording fails.
    pub fn record_fused_proj_with_plan(
        &self,
        cmd: &mut CommandStream,
        kernels: &FusedLoraProjKernels<'_>,
        lora_scratch: Option<&dyn Binding>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        Self::record_fused_lora_proj_group_with_plan(
            cmd,
            kernels,
            lora_scratch,
            core::slice::from_ref(self),
            plan,
        )
    }

    /// Record a group of projections sharing the same input vector using the active or resolved
    /// [`flm_ops::registry::MatmulPlan`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel identifiers or bindings are invalid or recording fails.
    pub fn record_fused_lora_proj_group(
        cmd: &mut CommandStream,
        kernels: &FusedLoraProjKernels<'_>,
        lora_scratch: Option<&dyn Binding>,
        group: &[Self],
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        Self::record_fused_lora_proj_group_with_plan(cmd, kernels, lora_scratch, group, plan)
    }

    /// Record a group of projections sharing the same input vector using an explicit resolved
    /// [`flm_ops::registry::MatmulPlan`] (`L140.A.1`, `L172.C.1`, `L180.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `plan` is incompatible, kernel identifiers/bindings are invalid, or recording fails.
    pub fn record_fused_lora_proj_group_with_plan(
        cmd: &mut CommandStream,
        kernels: &FusedLoraProjKernels<'_>,
        lora_scratch: Option<&dyn Binding>,
        group: &[Self],
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if group.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(
            kernels.lora_down_batch.id(),
            flm_ops::kernels::gemv_lora::ID_LORA_DOWN_BATCH
        );
        debug_assert_eq!(
            kernels.qmv_lora_epilogue.id(),
            flm_ops::kernels::gemv_lora::ID_QMV_LORA_EPILOGUE
        );
        let fused_rank = flm_ops::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK;
        let rank_u32 = u32::try_from(fused_rank)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_LORA_RANK_OVERFLOW}: {e}")))?;

        let is_item_non_affine4 = |item: &Self| {
            crate::model::graph_weights::is_non_affine4_weight_buffer(item.proj.quant.w_q)
        };
        let mut fused_lora_count = 0u32;
        for item in group {
            if let (Some(delta), Some(_)) = (item.lora, item.proj.lora)
                && delta.rank == fused_rank
                && !is_item_non_affine4(item)
            {
                fused_lora_count = fused_lora_count.saturating_add(1);
            }
        }
        let max_parallel_projs = flm_ops::kernels::gemv_lora::MAX_STACKED_LORA_PROJS;
        let needed_parallel_bytes = u64::from(fused_lora_count)
            .saturating_mul(u64::from(rank_u32))
            .saturating_mul(4);
        let parallel_lora_waves = fused_lora_count > 1
            && fused_lora_count <= max_parallel_projs
            && lora_scratch.is_some_and(|s| s.size_bytes() >= needed_parallel_bytes);

        if parallel_lora_waves {
            let scratch = lora_scratch
                .ok_or_else(|| flm_common::Error::Config(ERR_LORA_SCRATCH_MISSING.to_owned()))?;
            let mut slot_idx = 0u32;
            for item in group {
                if let (Some(delta), Some(factors)) = (item.lora, item.proj.lora)
                    && delta.rank == fused_rank
                    && !is_item_non_affine4(item)
                {
                    if plan != flm_ops::registry::MatmulPlan::Mmv
                        && flm_ops::registry::active_matmul_projection_kind()
                            != flm_ops::registry::MatmulProjectionKind::Attention
                    {
                        return Err(flm_common::Error::Compute(format!(
                            "{ERR_EPILOGUE_PLAN} {plan:?}"
                        )));
                    }
                    let out_offset = slot_idx.saturating_mul(rank_u32);
                    flm_ops::kernels::gemv_lora::record_lora_down_batch_at_offset(
                        cmd,
                        kernels.lora_down_batch,
                        [item.input, factors.a, scratch],
                        (item.in_features, rank_u32, out_offset),
                    )?;
                    slot_idx = slot_idx.saturating_add(1);
                }
            }
            cmd.barrier_compute().compute()?;
        }

        let mut any_two_step_lora = false;
        let mut prev_dispatched_epilogue = false;
        let mut parallel_slot_idx = 0u32;
        for item in group {
            let is_non_affine4 = is_item_non_affine4(item);
            match (item.lora, item.proj.lora) {
                (None, None) => {
                    item.record_qmv(cmd, kernels.qmv, plan)?;
                }
                (Some(delta), Some(factors)) if delta.rank == fused_rank && !is_non_affine4 => {
                    if plan != flm_ops::registry::MatmulPlan::Mmv
                        && flm_ops::registry::active_matmul_projection_kind()
                            != flm_ops::registry::MatmulProjectionKind::Attention
                    {
                        return Err(flm_common::Error::Compute(format!(
                            "{ERR_EPILOGUE_PLAN} {plan:?}"
                        )));
                    }
                    let scratch = lora_scratch.ok_or_else(|| {
                        flm_common::Error::Config(ERR_LORA_SCRATCH_MISSING.to_owned())
                    })?;
                    let lora_offset = if parallel_lora_waves {
                        let off = parallel_slot_idx.saturating_mul(rank_u32);
                        parallel_slot_idx = parallel_slot_idx.saturating_add(1);
                        off
                    } else {
                        if prev_dispatched_epilogue {
                            cmd.barrier_compute().compute()?;
                        }
                        flm_ops::kernels::gemv_lora::record_lora_down_batch(
                            cmd,
                            kernels.lora_down_batch,
                            item.input,
                            factors.a,
                            scratch,
                            item.in_features,
                            rank_u32,
                        )?;
                        cmd.barrier_compute().compute()?;
                        0
                    };
                    let params = flm_ops::kernels::gemv_lora::QmvLoraEpilogueParams {
                        out_features: item.out_features,
                        in_features: item.in_features,
                        lora_scale: delta.scale,
                        lora_offset,
                    };
                    if !BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get) {
                        flm_ops::registry::record_gpu_matmul_plan_selected(
                            flm_ops::registry::active_matmul_projection_kind(),
                            1,
                            plan,
                        );
                    }
                    if !crate::modules::qmv_fast::try_record_qmv_lora_fast(
                        cmd,
                        kernels.qmv_lora_epilogue,
                        item.proj.quant,
                        (item.input, item.output),
                        (scratch, factors.b),
                        &params,
                    )? {
                        item.dispatch_qmv_lora_epilogue_fallback(
                            cmd,
                            kernels.qmv_lora_epilogue,
                            scratch,
                            factors.b,
                            &params,
                        )?;
                    }
                    prev_dispatched_epilogue = true;
                }
                (Some(_), Some(_)) => {
                    item.record_qmv(cmd, kernels.qmv, plan)?;
                    any_two_step_lora = true;
                }
                (Some(_), None) => {
                    return Err(flm_common::Error::Config(
                        ERR_LORA_BINDINGS_MISSING.to_owned(),
                    ));
                }
                (None, Some(_)) => {
                    return Err(flm_common::Error::Config(
                        ERR_LORA_MODULE_MISSING.to_owned(),
                    ));
                }
            }
        }

        cmd.barrier_compute().compute()?;
        if any_two_step_lora {
            for item in group {
                let is_non_affine4 = is_item_non_affine4(item);
                if let Some(delta) = item.lora
                    && (delta.rank != fused_rank || is_non_affine4)
                {
                    item.record_lora(
                        cmd,
                        kernels.gemv_lora_a,
                        kernels.gemv_lora_b_add,
                        lora_scratch,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn dispatch_qmv_lora_epilogue_fallback(
        &self,
        cmd: &mut CommandStream,
        epilogue_kernel: &dyn ComputeKernel,
        scratch: &dyn Binding,
        lora_b: &dyn Binding,
        params: &flm_ops::kernels::gemv_lora::QmvLoraEpilogueParams,
    ) -> flm_common::Result<()> {
        match self.proj.quant.sb {
            QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                let gs = infer_affine4_group_size_u32(self.proj.quant.w_q, packed_sb);
                let fb = get_or_compile_packed_qgemv_fallback(
                    cmd.device(),
                    flm_common::DType::F32,
                    gs,
                    PackedFallbackKind::QmvLora,
                )?;
                let out_feat = params.out_features & flm_ops::kernels::qgemm::QMV_OUT_FEATURES_MASK;
                let grid = if out_feat <= MAX_GRID_DIM_X {
                    Dispatch::new(out_feat, 1, 1)
                } else {
                    Dispatch::new(MAX_GRID_DIM_X, out_feat.div_ceil(MAX_GRID_DIM_X), 1)
                };
                cmd.dispatch_with(
                    fb.as_ref(),
                    grid,
                    &[
                        self.input,
                        self.proj.quant.w_q,
                        packed_sb,
                        self.output,
                        self.input,
                        scratch,
                        lora_b,
                    ],
                    bytemuck::bytes_of(params),
                )
                .compute()
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                let bindings = flm_ops::kernels::gemv_lora::QmvLoraEpilogueBindings {
                    in_x: self.input,
                    w_q: self.proj.quant.w_q,
                    scales,
                    biases,
                    out_y: self.output,
                    proj_bias: self.input,
                    lora_z: scratch,
                    lora_b,
                };
                flm_ops::kernels::gemv_lora::record_qmv_lora_epilogue(
                    cmd,
                    epilogue_kernel,
                    &bindings,
                    params,
                )
            }
            QuantScaleBiasBindings::SlotPool { .. }
            | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => Err(flm_common::Error::Config(
                ERR_SLOT_POOL_ON_DENSE_QMV.to_owned(),
            )),
        }
    }
}
