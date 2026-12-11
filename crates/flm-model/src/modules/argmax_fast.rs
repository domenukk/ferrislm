//! Two-stage parallel GPU `argmax` and `sample_reduce` for large vocabularies (`vocab_size > 4096`),
//! compiled from `argmax_stage1.tmpl.wgsl` and `argmax_stage2.tmpl.wgsl`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_ops::{
    embedded_spirv::resolve_kernel_spec,
    shader::{argmax_stage1, argmax_stage2},
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice,
};

use crate::{
    model::record::{ScratchArena, ScratchRegion},
    modules::{
        ComputeResultExt,
        device_kernel_cache::{CachedKernel, WeakKernelBundle, get_or_compile_per_device},
    },
};

const ARGMAX_FAST_WG_SIZE: u32 = 256;
/// Number of stage-1 workgroups spanning `out_logits`.
pub const ARGMAX_STAGE1_WORKGROUPS: u32 = 256;
const ARGMAX_FAST_MIN_VOCAB: u32 = 4096;
const SAMPLE_REDUCE_STAGE2_BINDINGS: u32 = 4;
const ID_ARGMAX_STAGE1_F32: KernelId = KernelId::new("argmax_stage1_f32");
const ID_ARGMAX_STAGE2_F32: KernelId = KernelId::new("argmax_stage2_f32");
const ID_SAMPLE_REDUCE_STAGE2_F32: KernelId = KernelId::new("sample_reduce_stage2_f32");
const ARGMAX_STAGE1_ENTRY: &str = "argmax_stage1_kernel";
const ARGMAX_STAGE2_ENTRY: &str = "argmax_stage2_kernel";

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ArgmaxStage1Params {
    size: u32,
    chunk_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SampleReduceStage2Params {
    count: u32,
    ring_slot: u32,
}

#[derive(Clone)]
struct ArgmaxFastKernels {
    stage1: Arc<dyn ComputeKernel>,
    stage2_out: Arc<dyn ComputeKernel>,
    sample_reduce_stage2: Arc<dyn ComputeKernel>,
}

#[derive(Clone)]
struct WeakArgmaxFastKernels {
    stage1: CachedKernel,
    stage2_out: CachedKernel,
    sample_reduce_stage2: CachedKernel,
}

impl WeakKernelBundle for WeakArgmaxFastKernels {
    type Strong = ArgmaxFastKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            stage1: CachedKernel::from_arc(&strong.stage1),
            stage2_out: CachedKernel::from_arc(&strong.stage2_out),
            sample_reduce_stage2: CachedKernel::from_arc(&strong.sample_reduce_stage2),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Some(ArgmaxFastKernels {
            stage1: self.stage1.upgrade()?,
            stage2_out: self.stage2_out.upgrade()?,
            sample_reduce_stage2: self.sample_reduce_stage2.upgrade()?,
        })
    }
}

const MIN_ARGMAX_FAST_SUBGROUP_SIZE: u32 = 16;

/// Returns `true` when `caps` unlocks the two-stage parallel subgroup `argmax` and
/// `sample_reduce` kernels (`L196.A`).
#[must_use]
pub const fn device_supports_argmax_fast(caps: &gpu_compute::DeviceCaps) -> bool {
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= MIN_ARGMAX_FAST_SUBGROUP_SIZE
        && caps.max_workgroup_invocations >= ARGMAX_FAST_WG_SIZE
        && caps.max_bindings_per_dispatch >= SAMPLE_REDUCE_STAGE2_BINDINGS
}

/// Pre-compiles the two-stage parallel `argmax` and `sample_reduce` kernels on `device`.
pub fn prewarm_argmax_fast_kernels(device: &Arc<dyn ComputeDevice>) {
    if device_supports_argmax_fast(device.caps())
        && device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none()
        && let Err(err) = get_or_compile_argmax_fast_kernels(device)
    {
        tracing::warn!(error = %err, "failed to prewarm argmax_fast kernels");
    }
}

fn compile_argmax_fast_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<ArgmaxFastKernels> {
    let stage1_tpl = argmax_stage1::Params::builder()
        .scalar(argmax_stage1::Scalar::F32)
        .workgroup_size(ARGMAX_FAST_WG_SIZE)
        .build()
        .template();
    let stage1_spec = resolve_kernel_spec(
        device.as_ref(),
        ID_ARGMAX_STAGE1_F32,
        ARGMAX_STAGE1_ENTRY,
        Some(&stage1_tpl),
        None,
    );
    let stage1 = device
        .compile(&stage1_spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile argmax_stage1: {e}")))?;

    let direct_tpl = argmax_stage2::Params::builder()
        .scalar(argmax_stage2::Scalar::F32)
        .workgroup_size(ARGMAX_FAST_WG_SIZE)
        .ring_output(false)
        .build()
        .template();
    let direct_spec = resolve_kernel_spec(
        device.as_ref(),
        ID_ARGMAX_STAGE2_F32,
        ARGMAX_STAGE2_ENTRY,
        Some(&direct_tpl),
        None,
    );
    let stage2_out = device
        .compile(&direct_spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile argmax_stage2 (direct): {e}")))?;

    let ring_tpl = argmax_stage2::Params::builder()
        .scalar(argmax_stage2::Scalar::F32)
        .workgroup_size(ARGMAX_FAST_WG_SIZE)
        .ring_output(true)
        .build()
        .template();
    let ring_spec = resolve_kernel_spec(
        device.as_ref(),
        ID_SAMPLE_REDUCE_STAGE2_F32,
        ARGMAX_STAGE2_ENTRY,
        Some(&ring_tpl),
        None,
    );
    let sample_reduce_stage2 = device
        .compile(&ring_spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile argmax_stage2 (ring): {e}")))?;

    Ok(ArgmaxFastKernels {
        stage1,
        stage2_out,
        sample_reduce_stage2,
    })
}

fn get_or_compile_argmax_fast_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<ArgmaxFastKernels> {
    static CACHE: PerDevice<WeakArgmaxFastKernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || compile_argmax_fast_kernels(device))
}

/// Records the two-stage `256`-workgroup parallel `argmax` when supported.
pub(crate) fn try_record_argmax_fast(
    cmd: &mut CommandStream,
    scratch: &mut ScratchArena<'_>,
    dtype: flm_common::DType,
    vocab_size: u32,
    in_logits: &dyn Binding,
    out_token: &dyn Binding,
) -> flm_common::Result<bool> {
    let caps = cmd.device().caps();
    if dtype != flm_common::DType::F32
        || vocab_size <= ARGMAX_FAST_MIN_VOCAB
        || !device_supports_argmax_fast(caps)
        || cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some()
    {
        return Ok(false);
    }

    scratch.reset();
    let stage1_len = ARGMAX_STAGE1_WORKGROUPS as usize;
    let (Ok(stage1_vals), Ok(stage1_idxs)) = (
        scratch.alloc(ScratchRegion::SampleStage1Vals, stage1_len),
        scratch.alloc(ScratchRegion::SampleStage1Idxs, stage1_len),
    ) else {
        return Ok(false);
    };

    let kernels = get_or_compile_argmax_fast_kernels(cmd.device())?;
    let chunk_size = vocab_size.div_ceil(ARGMAX_STAGE1_WORKGROUPS);
    let p1 = ArgmaxStage1Params {
        size: vocab_size,
        chunk_size,
    };
    cmd.dispatch_with(
        kernels.stage1.as_ref(),
        Dispatch::linear(ARGMAX_STAGE1_WORKGROUPS),
        &[in_logits, &stage1_vals, &stage1_idxs],
        bytemuck::bytes_of(&p1),
    )
    .compute()?;
    cmd.barrier_compute().compute()?;

    let count = ARGMAX_STAGE1_WORKGROUPS;
    cmd.dispatch_with(
        kernels.stage2_out.as_ref(),
        Dispatch::linear(1),
        &[&stage1_vals, &stage1_idxs, out_token],
        bytemuck::bytes_of(&count),
    )
    .compute()?;
    cmd.barrier_compute().compute()?;
    Ok(true)
}

/// Records the two-stage `256`-workgroup subgroup-accelerated `sample_reduce` over dense `[0..N)`
/// logits when `candidate_indices` is an implicit identity range (`size_bytes < num_candidates * 4`).
pub(crate) fn try_record_sample_reduce_fast(
    cmd: &mut CommandStream,
    scratch: &mut ScratchArena<'_>,
    dtype: flm_common::DType,
    candidate_logits: &dyn Binding,
    candidate_indices: &dyn Binding,
    (readback_ring_tokens, device_token_state): (&dyn Binding, &dyn Binding),
    sample_params: &flm_ops::kernels::sampling::SampleReduceParams,
) -> flm_common::Result<bool> {
    let vocab_size = sample_params.num_candidates;
    let explicit_indices_bytes = u64::from(vocab_size).saturating_mul(4);
    let caps = cmd.device().caps();
    if dtype != flm_common::DType::F32
        || vocab_size <= ARGMAX_FAST_MIN_VOCAB
        || candidate_indices.size_bytes() >= explicit_indices_bytes
        || !device_supports_argmax_fast(caps)
        || cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some()
    {
        return Ok(false);
    }

    scratch.reset();
    let stage1_len = ARGMAX_STAGE1_WORKGROUPS as usize;
    let (Ok(stage1_vals), Ok(stage1_idxs)) = (
        scratch.alloc(ScratchRegion::SampleStage1Vals, stage1_len),
        scratch.alloc(ScratchRegion::SampleStage1Idxs, stage1_len),
    ) else {
        return Ok(false);
    };

    let kernels = get_or_compile_argmax_fast_kernels(cmd.device())?;
    let chunk_size = vocab_size.div_ceil(ARGMAX_STAGE1_WORKGROUPS);
    let p1 = ArgmaxStage1Params {
        size: vocab_size,
        chunk_size,
    };
    cmd.dispatch_with(
        kernels.stage1.as_ref(),
        Dispatch::linear(ARGMAX_STAGE1_WORKGROUPS),
        &[candidate_logits, &stage1_vals, &stage1_idxs],
        bytemuck::bytes_of(&p1),
    )
    .compute()?;
    cmd.barrier_compute().compute()?;

    let p2 = SampleReduceStage2Params {
        count: ARGMAX_STAGE1_WORKGROUPS,
        ring_slot: sample_params.ring_slot,
    };
    cmd.dispatch_with(
        kernels.sample_reduce_stage2.as_ref(),
        Dispatch::linear(1),
        &[
            &stage1_vals,
            &stage1_idxs,
            readback_ring_tokens,
            device_token_state,
        ],
        bytemuck::bytes_of(&p2),
    )
    .compute()?;
    cmd.barrier_compute().compute()?;
    Ok(true)
}
