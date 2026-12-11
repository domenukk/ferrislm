//! On-GPU greedy argmax and candidate top-k sampling reduction recording (`L75.H.5`, `L80.D.5`).

use gpu_compute::{Binding, ComputeKernel, Dispatch};

use super::{recorder::GraphRecorder, types::ScratchRegion};
use crate::{model::Model, modules::ComputeResultExt};

impl GraphRecorder<'_, '_> {
    pub(super) fn record_argmax(
        &mut self,
        model: &Model,
        out_token: &dyn Binding,
    ) -> flm_common::Result<()> {
        let argmax = self.params.kernels.argmax.as_ref();
        let vocab_size = u32::try_from(model.config.vocab_size)
            .map_err(|e| flm_common::Error::InvalidShape(format!("vocab_size overflow: {e}")))?;
        let is_cpu = argmax.as_any().is::<flm_ops::device::cpu::CpuKernel>();
        if !is_cpu
            && crate::modules::argmax_fast::try_record_argmax_fast(
                self.cmd,
                &mut self.scratch,
                self.params.kernels.dtype,
                vocab_size,
                self.params.out_logits,
                out_token,
            )?
        {
            return Ok(());
        }
        let params = flm_ops::kernels::sampling::ArgmaxParams { size: vocab_size };
        self.cmd
            .dispatch_with(
                argmax,
                Dispatch::linear(1),
                &[self.params.out_logits, out_token],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        self.barrier()
    }

    /// Record the on-GPU workgroup top-4 reduction (`ID_SAMPLE_REDUCE`) updating both the
    /// `ReadbackRing` slot and the device-resident `DeviceTokenState` (`L75.H.5`, `L80.D.5`).
    pub(super) fn record_sample_reduce(
        &mut self,
        sample_reduce_kernel: &dyn ComputeKernel,
        candidate_logits: &dyn Binding,
        candidate_indices: &dyn Binding,
        readback_ring_tokens: &dyn Binding,
        device_token_state: &dyn Binding,
        sample_params: &flm_ops::kernels::sampling::SampleReduceParams,
    ) -> flm_common::Result<()> {
        const STAGE1_WORKGROUPS: u32 = 256;
        const STAGE1_THRESHOLD: u32 = 1024;
        debug_assert_eq!(
            sample_reduce_kernel.id(),
            flm_ops::kernels::sampling::ID_SAMPLE_REDUCE
        );
        let is_cpu = sample_reduce_kernel
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        if !is_cpu
            && crate::modules::argmax_fast::try_record_sample_reduce_fast(
                self.cmd,
                &mut self.scratch,
                self.params.kernels.dtype,
                candidate_logits,
                candidate_indices,
                (readback_ring_tokens, device_token_state),
                sample_params,
            )?
        {
            return Ok(());
        }
        if !is_cpu
            && self.params.kernels.dtype == flm_common::DType::F32
            && sample_params.num_candidates > STAGE1_THRESHOLD
        {
            self.scratch.reset();
            let stage1_len = STAGE1_WORKGROUPS as usize;
            if let (Ok(stage1_idxs), Ok(stage1_vals)) = (
                self.scratch
                    .alloc(ScratchRegion::SampleStage1Idxs, stage1_len),
                self.scratch
                    .alloc(ScratchRegion::SampleStage1Vals, stage1_len),
            ) {
                self.cmd
                    .dispatch_with(
                        sample_reduce_kernel,
                        Dispatch::linear(STAGE1_WORKGROUPS),
                        &[
                            candidate_logits,
                            candidate_indices,
                            &stage1_idxs,
                            &stage1_vals,
                        ],
                        bytemuck::bytes_of(sample_params),
                    )
                    .compute()?;
                self.barrier()?;
                let stage2_params = flm_ops::kernels::sampling::SampleReduceParams {
                    num_candidates: STAGE1_WORKGROUPS,
                    ..*sample_params
                };
                self.cmd
                    .dispatch_with(
                        sample_reduce_kernel,
                        Dispatch::linear(1),
                        &[
                            &stage1_vals,
                            &stage1_idxs,
                            readback_ring_tokens,
                            device_token_state,
                        ],
                        bytemuck::bytes_of(&stage2_params),
                    )
                    .compute()?;
                return self.barrier();
            }
        }
        self.cmd
            .dispatch_with(
                sample_reduce_kernel,
                Dispatch::linear(1),
                &[
                    candidate_logits,
                    candidate_indices,
                    readback_ring_tokens,
                    device_token_state,
                ],
                bytemuck::bytes_of(sample_params),
            )
            .compute()?;
        self.barrier()
    }
}
