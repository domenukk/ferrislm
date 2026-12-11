//! Kernel resolution and indirect-position replay dispatch encoding (`L172.A.1`, `L196.A`).

use std::{collections::HashMap, fmt::Display, sync::Arc};

use flm_common::{DType, Error, LayerIdx, Result, WeightScheme};
use flm_model::{
    model::graph_weights::{
        AttentionWeights, get_or_compile_gather_qmv_affine8_kernel,
        get_or_compile_qmv_affine8_kernel, get_or_compile_qmv_kquant_kernel,
    },
    modules::{
        get_or_compile_moe_combine_residual_kernel, get_or_compile_moe_row_cluster_kernels,
        gqa::record::ID_GQA_DECODE_SPLITK_KERNEL,
        qmv_fast::{FastQmvOp, resolve_fast_qmv_kernel},
    },
};
use flm_ops::kernels::{
    affine8::{ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS},
    attention_gqa::{ID_GQA_DECODE, ID_GQA_QKV_PREP_F32},
    elementwise::{
        ID_ADD_SCALE, ID_PLE_GEGLU_STRIDED, ID_SCALE_SOFTCAP, SCALE_SOFTCAP_WORKGROUP_SIZE,
    },
    gemv_lora::ID_QMV_LORA_EPILOGUE,
    kv_precision::{
        ID_KV_CACHE_WRITE_F32, KvCacheWriteF32Params, get_or_compile_kv_cache_write_f32_kernel,
    },
    mla::{ID_MLA_ABSORB_Q_Q4, ID_MLA_DECODE, ID_MLA_DECODE_Q4, get_or_compile_mla_q4_kernels},
    moe::ID_MOE_COMBINE_RESIDUAL,
    moe_mxfp4::{
        ID_GATHER_QMV_MXFP4, ID_GATHER_QMV_MXFP4_BIAS, ID_SWIGLU_DOWN_MXFP4,
        ID_SWIGLU_DOWN_MXFP4_BIAS, get_or_compile_moe_mxfp4_kernel,
    },
    mxfp4_fp8::{ID_QMV_MXFP4, compile_qmv_mxfp4_kernel},
    norm_lowrank_gated::{
        ID_ADD_ROUTED_EXPERT_BIAS, ID_CLAMP_GATE_UP, ID_CLAMPED_SWIGLU, ID_MUL_SIGMOID,
        ID_NORM_LOWRANK_GATED, ID_OAI_SWIGLU, compile_add_routed_expert_bias_kernel,
        compile_oai_swiglu_kernel,
    },
    qgemm::{ID_GATHER_QMV_4BIT_MR16, ID_QMV_4BIT, ID_RMSNORM_QMV, ID_SWIGLU_DOWN_PROJ_MR16},
    qmv_kquant::{
        ID_QMV_IQ4_NL, ID_QMV_IQ4_XS, ID_QMV_Q2_K, ID_QMV_Q3_K, ID_QMV_Q4_0, ID_QMV_Q4_K,
        ID_QMV_Q5_K, ID_QMV_Q6_K, ID_QMV_Q8_0,
    },
    rope::{ID_ROPE_INTERLEAVED, ID_ROPE_NEOX},
    scatter_rows::{SCATTER_ROWS_WORKGROUP_SIZE, ScatterRowsRingParams},
};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::BindingType;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use gpu_compute::BufferRef;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::vulkan::{
    Binding as VkBinding, CommandList, Kernel as VkKernel, Stage as VkStage,
    ash::vk,
    command::SecondaryCommandList,
    trace::{BindingTraceRecord, DispatchTraceRecord},
};
use gpu_compute::{
    ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec, Template, TypedBuffer,
};

use super::indirect::{IndirectCaptureCtx, IndirectMatch, try_record_expanded_indirect};
use crate::gpu_decode_state::GpuDecodeState;

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const CAPTURED_BINDING_ELEM_TYPE: &str = "u8";
const ERR_DECODE_REPLAY: &str = "Decode replay state invalid";
const ROPE_LINEAR_BINDING_COUNT: usize = 1;
const ROPE_TABLE_BINDING_COUNT: usize = 2;
const ATTN_DECODE_BINDING_COUNT: usize = 4;
const MLA_Q4_DECODE_BINDING_COUNT: usize = 5;
const GQA_QKV_PREP_BINDING_COUNT: usize = 7;
const FAST_QMV_BINDING_COUNT: usize = 4;
const FAST_RMSNORM_QMV_BINDING_COUNT: usize = 5;
const FAST_QMV_LORA_BINDING_COUNT: usize = 6;
const DENSE_DOWN_PACKED_BINDING_COUNT: usize = 6;
const DENSE_DOWN_FALLBACK_BINDING_COUNT: usize = 7;
const FAST_SG16_SUBGROUP_SIZE: u32 = 16;
const FAST_SG32_SUBGROUP_SIZE: u32 = 32;
const FAST_SG16_WG_SIZE: u32 = 64;
const FAST_QMV_WG_SIZE: u32 = 128;
const FAST_WIDE_WG_SIZE: u32 = 256;
const KV_WRITE_PARAMS_BYTES: usize = 16;
const AFFINE8_GROUP_SIZES: [usize; 6] = [4, 8, 16, 32, 64, 128];
const ENV_FORCE_SG16_ROWS: &str = "FLM_FORCE_SG16_ROWS";
const ENV_ENABLED_VALUE: &str = "1";
const NAME_DENSE_DOWN_INPLACE: &str = "swiglu_down_proj_dense_inplace";
const NAME_KDA_RECURRENT_8WARP: &str = "kda_recurrent_8warp_f32";
const NAME_KDA_DECODE_FUSED: &str = "kda_decode_fused_f32";
const NAME_ARGMAX_STAGE1: &str = "argmax_stage1_f32";
const NAME_ARGMAX_STAGE2: &str = "argmax_stage2_f32";
const NAME_SAMPLE_REDUCE_STAGE2: &str = "sample_reduce_stage2_f32";
const NAME_GATHER_QMV_AFFINE8: &str = "gather_qmv_affine8";
const NAME_SWIGLU_DOWN_AFFINE8: &str = "swiglu_down_proj_affine8";
const UNARY_SCALE_SOFTCAP_ENTRY: &str = "unary_scale_softcap_kernel";
const BINARY_ADD_SCALE_ENTRY: &str = "binary_add_scale_kernel";
const SCALE_SOFTCAP_BINDING_COUNT: usize = 1;
const ADD_SCALE_BINDING_COUNT: usize = 2;
const PLE_GEGLU_BINDING_COUNT: usize = 2;
const SCALE_SOFTCAP_PUSH_BYTES: usize = 16;
pub(super) const U32_BYTES: usize = size_of::<u32>();

/// Backend-agnostic captured buffer binding descriptor shared by Vulkan and `wgpu` replay.
#[derive(Debug, Clone, Copy)]
pub(super) struct TracedBinding {
    pub(super) buffer_handle: u64,
    pub(super) offset_bytes: u64,
    pub(super) size_bytes: u64,
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    pub(super) binding_type: BindingType,
}

impl TracedBinding {
    #[must_use]
    pub(super) const fn storage(buffer_handle: u64, offset_bytes: u64, size_bytes: u64) -> Self {
        Self {
            buffer_handle,
            offset_bytes,
            size_bytes,
            #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
            binding_type: BindingType::Storage,
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[must_use]
    pub(super) fn from_buffer_ref(br: &BufferRef<'_>) -> Self {
        Self::storage(br.buffer.handle().0, br.offset_bytes, br.len_bytes)
    }

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    #[must_use]
    pub(super) const fn from_vk_rec(r: &BindingTraceRecord) -> Self {
        Self {
            buffer_handle: r.buffer_handle,
            offset_bytes: r.offset_bytes,
            size_bytes: r.size_bytes,
            binding_type: r.binding_type,
        }
    }
}

/// Borrowed view of one traced dispatch shared by Vulkan and `wgpu` replay rewriting.
pub(super) struct TracedDispatch<'a> {
    pub(super) kernel_name: &'a str,
    pub(super) pipeline_id: u64,
    pub(super) grid: [u32; 3],
    pub(super) bindings: &'a [TracedBinding],
    pub(super) push_constants: &'a [u8],
}

/// Owned trace event captured from either Vulkan primary tracing or `wgpu` recorder tracing.
#[derive(Debug)]
pub(super) enum OwnedTraceEvent {
    ComputeBarrier,
    BufferCopy {
        src_handle: u64,
        src_offset_bytes: u64,
        dst_handle: u64,
        dst_offset_bytes: u64,
        size_bytes: u64,
    },
    Dispatch {
        kernel_name: String,
        pipeline_id: u64,
        grid: [u32; 3],
        bindings: Vec<TracedBinding>,
        push_constants: Vec<u8>,
    },
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Unsupported,
}

/// Target command sink encoding a captured & indirect-rewritten decode step (`L196.A`).
pub(super) trait ReplaySink {
    fn barrier_compute(&mut self) -> Result<()>;
    fn copy_buffer_with_barriers(
        &mut self,
        src: TracedBinding,
        dst: TracedBinding,
        size_bytes: u64,
    ) -> Result<()>;
    fn dispatch(
        &mut self,
        kernel: &KArc,
        grid: Dispatch,
        bindings: &[TracedBinding],
        push_constants: &[u8],
    ) -> Result<()>;
    fn recorded_dispatches(&self) -> usize;
    fn lookup_traced_kernel(&self, _pipeline_id: u64) -> Option<KArc> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum FastKernelKind {
    Qmv,
    QmvLora,
    RmsnormQmv,
    GatherQmvMr16,
    SwigluDownProjMr16,
    MoeCombineResidual,
    DenseDownPacked,
    DenseDownFallback,
    KdaRecurrent8Warp,
    KdaDecodeFused,
    ArgmaxStage1,
    ArgmaxStage2,
    SampleReduceStage2,
    ScaleSoftcap,
    AddScale,
    PleGegluStrided,
}

pub(super) type TokenIdRebind = ((u64, u64), TracedBinding);

pub(super) type KArc = Arc<dyn ComputeKernel>;
pub(super) type FBuf = TypedBuffer<f32>;

pub(super) fn vk_err(err: impl Display) -> Error {
    Error::Compute(err.to_string())
}

pub(super) fn err_invalid() -> Error {
    Error::Compute(ERR_DECODE_REPLAY.to_owned())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub(super) fn downcast_cmd(cmd: &mut gpu_compute::CommandStream) -> Result<&mut CommandList> {
    cmd.recorder_any_mut()
        .map_err(vk_err)?
        .downcast_mut::<CommandList>()
        .ok_or_else(err_invalid)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub(super) fn vk_kernel(k: &dyn ComputeKernel) -> Result<&VkKernel> {
    k.as_any()
        .downcast_ref::<VkKernel>()
        .ok_or_else(err_invalid)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy)]
struct VkBufSlice(vk::Buffer, u64, u64, BindingType);

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl VkBufSlice {
    fn from_traced(r: &TracedBinding) -> Self {
        Self(
            vk::Handle::from_raw(r.buffer_handle),
            r.offset_bytes,
            r.size_bytes,
            r.binding_type,
        )
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl VkBinding for VkBufSlice {
    fn binding_type(&self) -> BindingType {
        self.3
    }

    fn raw_buffer(&self) -> vk::Buffer {
        self.0
    }

    fn offset_bytes(&self) -> u64 {
        self.1
    }

    fn size_bytes(&self) -> u64 {
        self.2
    }

    fn element_count(&self) -> usize {
        match usize::try_from(self.2) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "VkBufSlice byte size overflowed usize");
                usize::MAX
            }
        }
    }

    fn element_type_name(&self) -> &'static str {
        CAPTURED_BINDING_ELEM_TYPE
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl ReplaySink for SecondaryCommandList {
    fn barrier_compute(&mut self) -> Result<()> {
        Self::barrier_compute(self).map_err(vk_err)
    }

    fn copy_buffer_with_barriers(
        &mut self,
        src: TracedBinding,
        dst: TracedBinding,
        size_bytes: u64,
    ) -> Result<()> {
        let s = VkBufSlice::from_traced(&src);
        let d = VkBufSlice::from_traced(&dst);
        self.barrier(VkStage::Compute, VkStage::Transfer)
            .map_err(vk_err)?;
        self.copy_buffer(&s, &d, size_bytes).map_err(vk_err)?;
        self.barrier(VkStage::Transfer, VkStage::Compute)
            .map_err(vk_err)
    }

    fn dispatch(
        &mut self,
        kernel: &KArc,
        grid: Dispatch,
        bindings: &[TracedBinding],
        push_constants: &[u8],
    ) -> Result<()> {
        let vk_k = vk_kernel(kernel.as_ref())?;
        let rbs: Vec<VkBufSlice> = bindings.iter().map(VkBufSlice::from_traced).collect();
        let refs: Vec<&dyn VkBinding> = rbs.iter().map(|b| -> &dyn VkBinding { b }).collect();
        self.dispatch_with_push_constants(vk_k, grid, &refs, push_constants)
            .map_err(vk_err)
    }

    fn recorded_dispatches(&self) -> usize {
        Self::recorded_dispatches(self)
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub(super) fn convert_vk_dispatch(d: DispatchTraceRecord) -> OwnedTraceEvent {
    let bindings = d.bindings.iter().map(TracedBinding::from_vk_rec).collect();
    OwnedTraceEvent::Dispatch {
        kernel_name: d.kernel_name,
        pipeline_id: d.pipeline_handle,
        grid: d.grid,
        bindings,
        push_constants: d.push_constants,
    }
}

fn resolve_static_kernel(gpu: &GpuDecodeState, name: &str) -> Option<KArc> {
    if gpu.router_resolve_kernel.id().as_str() == name {
        return Some(Arc::clone(&gpu.router_resolve_kernel));
    }
    let kr = &gpu.kernels;
    for (_, slot) in kr
        .parameterized_sample_reduce
        .iter()
        .chain(&kr.parameterized_lora_down_batch)
    {
        if let Some(k) = slot.get()
            && k.id().as_str() == name
        {
            return Some(Arc::clone(k));
        }
    }
    for (_, slot) in kr
        .parameterized_qmm_small_m
        .iter()
        .chain(&kr.parameterized_gather_qmm_small_m)
    {
        if let Some(k) = slot.get()
            && k.id().as_str() == name
        {
            return Some(Arc::clone(k));
        }
    }
    let pool = [
        &kr.silu,
        &kr.gelu_erf,
        &kr.gelu_tanh,
        &kr.clip_nan_guard,
        &kr.clip_nan_guard_inplace,
        &kr.add,
        &kr.swiglu,
        &kr.rmsnorm,
        &kr.rmsnorm_inplace,
        &kr.fused_add_rms_norm,
        &kr.rmsnorm_gemma,
        &kr.rmsnorm_gated,
        &kr.layernorm,
        &kr.qmv_4bit,
        &kr.qmv_4bit_bias,
        &kr.gather_qmv_4bit,
        &kr.dequant_4bit,
        &kr.quantize_affine4,
        &kr.quantize_affine8,
        &kr.dequant_affine8,
        &kr.qmv_affine8,
        &kr.qmv_affine8_bias,
        &kr.dequant_mxfp4,
        &kr.qmv_mxfp4,
        &kr.dequant_fp8_e4m3,
        &kr.qmv_fp8_e4m3,
        &kr.embed_lookup_4bit,
        &kr.embed_gather_4bit,
        &kr.rmsnorm_qmv,
        &kr.swiglu_down_proj,
        &kr.gemm_4bit,
        &kr.gemm_4bit_bias,
        &kr.mmq_4bit,
        &kr.mmq_4bit_bias,
        &kr.quantize_q8_1,
        &kr.gemm_f32,
        &kr.scatter_rows,
        &kr.gemv_lora_a,
        &kr.gemv_lora_b_add,
        &kr.lora_down_batch,
        &kr.qmv_lora_epilogue,
        &kr.rmsnorm_qmv_lora_epilogue,
        &kr.moe_router,
        &kr.fused_moe_router,
        &kr.router_gemv_logits,
        &kr.router_topk_group_select,
        &kr.softmax_topk,
        &kr.moe_topk_radix_select,
        &kr.sort_by_expert,
        &kr.unsort,
        &kr.moe_combine,
        &kr.prerouter,
        &kr.kda_recurrent,
        &kr.kda_chunk,
        &kr.mla_absorb_q,
        &kr.mla_decode_reduce,
        &kr.mla_prefill,
        &kr.gqa_prefill,
        &kr.short_conv1d_decode,
        &kr.short_conv1d_prefill,
        &kr.argmax,
        &kr.argmax_masked,
        &kr.sample_reduce,
        &kr.router_resolve_slots,
        &kr.stochastic_sample,
        &kr.qmm_small_m,
        &kr.gather_qmm_small_m,
        &kr.repetition_penalty,
        &kr.gate_head,
        &kr.kda_norm_qk,
        &kr.kda_gating,
        &kr.kda_prologue_fused,
        &kr.kda_recurrent_rmsnorm_gated,
    ];
    pool.into_iter().find(|k| k.id().as_str() == name).cloned()
}

fn compile_tpl(
    dev: &dyn ComputeDevice,
    id: KernelId,
    shader_name: &str,
    entry: &'static str,
    tpl: &Template,
) -> Result<KArc> {
    let spec = if dev.supports_spirv()
        && let Some(spv) =
            flm_ops::embedded_spirv::lookup_embedded_for_template(shader_name, entry, tpl)
    {
        KernelSpec::from_spirv(id, spv.words(), spv.bindings(), spv.workgroup_size())
            .with_entry_point(entry)
            .with_push_constant_size(spv.push_constant_size())
    } else {
        KernelSpec::new(id, "")
            .with_entry_point(entry)
            .with_template(tpl)
    };
    dev.compile(&spec).map_err(vk_err)
}

/// `in_features`, the second word of `QmvParams` / `RmsnormQmvParams`.
fn read_qmv_in_features(push: &[u8]) -> Option<u32> {
    let inf = push.get(U32_BYTES..)?.first_chunk::<U32_BYTES>()?;
    Some(u32::from_le_bytes(*inf))
}

fn classify_fast_kernel(name: &str, bind_len: usize) -> Option<FastKernelKind> {
    if name == ID_QMV_4BIT.as_str() && bind_len == FAST_QMV_BINDING_COUNT {
        return Some(FastKernelKind::Qmv);
    }
    if name == ID_QMV_LORA_EPILOGUE.as_str() && bind_len == FAST_QMV_LORA_BINDING_COUNT {
        return Some(FastKernelKind::QmvLora);
    }
    if name == ID_RMSNORM_QMV.as_str() && bind_len == FAST_RMSNORM_QMV_BINDING_COUNT {
        return Some(FastKernelKind::RmsnormQmv);
    }
    if name == ID_GATHER_QMV_4BIT_MR16.as_str() {
        return Some(FastKernelKind::GatherQmvMr16);
    }
    if name == ID_SWIGLU_DOWN_PROJ_MR16.as_str() {
        return Some(FastKernelKind::SwigluDownProjMr16);
    }
    if name == ID_MOE_COMBINE_RESIDUAL.as_str() {
        return Some(FastKernelKind::MoeCombineResidual);
    }
    if name == ID_SCALE_SOFTCAP.as_str() {
        return Some(FastKernelKind::ScaleSoftcap);
    }
    if name == ID_ADD_SCALE.as_str() {
        return Some(FastKernelKind::AddScale);
    }
    if name == ID_PLE_GEGLU_STRIDED.as_str() {
        return Some(FastKernelKind::PleGegluStrided);
    }
    match (name, bind_len) {
        (NAME_DENSE_DOWN_INPLACE, DENSE_DOWN_PACKED_BINDING_COUNT) => {
            Some(FastKernelKind::DenseDownPacked)
        }
        (NAME_DENSE_DOWN_INPLACE, DENSE_DOWN_FALLBACK_BINDING_COUNT) => {
            Some(FastKernelKind::DenseDownFallback)
        }
        (NAME_KDA_RECURRENT_8WARP, _) => Some(FastKernelKind::KdaRecurrent8Warp),
        (NAME_KDA_DECODE_FUSED, _) => Some(FastKernelKind::KdaDecodeFused),
        (NAME_ARGMAX_STAGE1, _) => Some(FastKernelKind::ArgmaxStage1),
        (NAME_ARGMAX_STAGE2, _) => Some(FastKernelKind::ArgmaxStage2),
        (NAME_SAMPLE_REDUCE_STAGE2, _) => Some(FastKernelKind::SampleReduceStage2),
        _ => None,
    }
}

fn device_uses_sg16_rows(dev: &dyn ComputeDevice) -> bool {
    let caps = dev.caps();
    let sg = caps.effective_subgroup_size();
    let forced = std::env::var_os(ENV_FORCE_SG16_ROWS).is_some_and(|v| v == ENV_ENABLED_VALUE);
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && sg >= FAST_SG16_SUBGROUP_SIZE
        && sg.is_multiple_of(FAST_SG16_SUBGROUP_SIZE)
        && caps.max_workgroup_invocations >= FAST_SG16_WG_SIZE
        && (sg == FAST_SG16_SUBGROUP_SIZE || (sg == FAST_SG32_SUBGROUP_SIZE && forced))
}

/// Resolves a classified fast kernel, reusing the decode recorder's own `MoE` kernels so replay
/// binds the identical pipeline (`ROW_LANES`, `Scalar`) the recorded dispatch grid was sized for.
fn resolve_fast_kernel(
    gpu: &GpuDecodeState,
    cache: &mut HashMap<FastKernelKind, KArc>,
    kind: FastKernelKind,
    push: &[u8],
) -> Result<KArc> {
    let kr = &gpu.kernels;
    let qmv_op = match kind {
        FastKernelKind::Qmv => Some(FastQmvOp::Qmv),
        FastKernelKind::QmvLora => Some(FastQmvOp::QmvLora),
        FastKernelKind::RmsnormQmv => Some(FastQmvOp::RmsnormQmv),
        _ => None,
    };
    if let Some(op) = qmv_op {
        let in_features = read_qmv_in_features(push).ok_or_else(err_invalid)?;
        return resolve_fast_qmv_kernel(&kr.device, op, in_features);
    }
    match kind {
        FastKernelKind::GatherQmvMr16 => {
            Ok(get_or_compile_moe_row_cluster_kernels(&kr.device)?.gather_qmv)
        }
        FastKernelKind::SwigluDownProjMr16 => {
            Ok(get_or_compile_moe_row_cluster_kernels(&kr.device)?.swiglu_down_proj)
        }
        FastKernelKind::MoeCombineResidual => {
            get_or_compile_moe_combine_residual_kernel(&kr.device, kr.dtype)
        }
        _ => get_or_compile_fast_kernel(kr.device.as_ref(), cache, kind),
    }
}

fn get_or_compile_fast_kernel(
    dev: &dyn ComputeDevice,
    cache: &mut HashMap<FastKernelKind, KArc>,
    kind: FastKernelKind,
) -> Result<KArc> {
    if let Some(existing) = cache.get(&kind) {
        return Ok(Arc::clone(existing));
    }
    let sg16 = device_uses_sg16_rows(dev);
    let wg = if sg16 {
        FAST_SG16_WG_SIZE
    } else {
        FAST_QMV_WG_SIZE
    };
    let compiled = match kind {
        FastKernelKind::Qmv
        | FastKernelKind::QmvLora
        | FastKernelKind::RmsnormQmv
        | FastKernelKind::GatherQmvMr16
        | FastKernelKind::SwigluDownProjMr16
        | FastKernelKind::MoeCombineResidual => return Err(err_invalid()),
        FastKernelKind::DenseDownPacked => {
            let tpl = flm_ops::shader::swiglu_down_packed::Params::builder()
                .scalar(flm_ops::shader::swiglu_down_packed::Scalar::F32)
                .workgroup_size(wg)
                .sg16(sg16)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::swiglu_down_packed::ENTRY_POINT.into();
            compile_tpl(
                dev,
                KernelId::new(NAME_DENSE_DOWN_INPLACE),
                flm_ops::shader::swiglu_down_packed::NAME,
                ep,
                &tpl,
            )?
        }
        FastKernelKind::DenseDownFallback => {
            let tpl = flm_ops::shader::swiglu_down_dense_inplace::Params::builder()
                .scalar(flm_ops::shader::swiglu_down_dense_inplace::Scalar::F32)
                .workgroup_size(FAST_QMV_WG_SIZE)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::swiglu_down_dense_inplace::ENTRY_POINT.into();
            compile_tpl(
                dev,
                KernelId::new(NAME_DENSE_DOWN_INPLACE),
                flm_ops::shader::swiglu_down_dense_inplace::NAME,
                ep,
                &tpl,
            )?
        }
        FastKernelKind::KdaRecurrent8Warp | FastKernelKind::KdaDecodeFused => {
            let fused = kind == FastKernelKind::KdaDecodeFused;
            let id = KernelId::new(if fused {
                NAME_KDA_DECODE_FUSED
            } else {
                NAME_KDA_RECURRENT_8WARP
            });
            let tpl = flm_ops::shader::kda_decode_fused::Params::builder()
                .scalar(flm_ops::shader::kda_decode_fused::Scalar::F32)
                .workgroup_size(FAST_WIDE_WG_SIZE)
                .fused_prologue(fused)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::kda_decode_fused::ENTRY_POINT.into();
            compile_tpl(dev, id, flm_ops::shader::kda_decode_fused::NAME, ep, &tpl)?
        }
        FastKernelKind::ArgmaxStage1 => {
            let tpl = flm_ops::shader::argmax_stage1::Params::builder()
                .scalar(flm_ops::shader::argmax_stage1::Scalar::F32)
                .workgroup_size(FAST_WIDE_WG_SIZE)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::argmax_stage1::ENTRY_POINT.into();
            compile_tpl(
                dev,
                KernelId::new(NAME_ARGMAX_STAGE1),
                flm_ops::shader::argmax_stage1::NAME,
                ep,
                &tpl,
            )?
        }
        FastKernelKind::ArgmaxStage2 | FastKernelKind::SampleReduceStage2 => {
            let ring_output = kind == FastKernelKind::SampleReduceStage2;
            let id_str = if ring_output {
                NAME_SAMPLE_REDUCE_STAGE2
            } else {
                NAME_ARGMAX_STAGE2
            };
            let tpl = flm_ops::shader::argmax_stage2::Params::builder()
                .scalar(flm_ops::shader::argmax_stage2::Scalar::F32)
                .workgroup_size(FAST_WIDE_WG_SIZE)
                .ring_output(ring_output)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::argmax_stage2::ENTRY_POINT.into();
            compile_tpl(
                dev,
                KernelId::new(id_str),
                flm_ops::shader::argmax_stage2::NAME,
                ep,
                &tpl,
            )?
        }
        FastKernelKind::ScaleSoftcap | FastKernelKind::AddScale => {
            let binary_add = kind == FastKernelKind::AddScale;
            let (id, ep) = if binary_add {
                (ID_ADD_SCALE, BINARY_ADD_SCALE_ENTRY)
            } else {
                (ID_SCALE_SOFTCAP, UNARY_SCALE_SOFTCAP_ENTRY)
            };
            let tpl = flm_ops::shader::scale_softcap::Params::builder()
                .scalar(flm_ops::shader::scale_softcap::Scalar::F32)
                .workgroup_size(SCALE_SOFTCAP_WORKGROUP_SIZE)
                .binary_add(binary_add)
                .build()
                .template();
            let spec = flm_ops::embedded_spirv::resolve_kernel_spec(dev, id, ep, Some(&tpl), None);
            dev.compile(&spec).map_err(vk_err)?
        }
        FastKernelKind::PleGegluStrided => {
            let tpl = flm_ops::shader::ple_geglu_strided::Params::builder()
                .scalar(flm_ops::shader::ple_geglu_strided::Scalar::F32)
                .workgroup_size(SCALE_SOFTCAP_WORKGROUP_SIZE)
                .build()
                .template();
            let ep: &'static str = flm_ops::shader::ple_geglu_strided::ENTRY_POINT.into();
            let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
                dev,
                ID_PLE_GEGLU_STRIDED,
                ep,
                Some(&tpl),
                None,
            );
            dev.compile(&spec).map_err(vk_err)?
        }
    };
    cache.insert(kind, Arc::clone(&compiled));
    Ok(compiled)
}

fn resolve_mla_indirect_kernel(gpu: &GpuDecodeState) -> Result<KArc> {
    for i in 0..gpu.weights.layer_count() {
        let lw = gpu.weights.layer(LayerIdx::new(i))?;
        if let AttentionWeights::Mla(ref mw) = lw.attention
            && let Some(ref c) = mw.custom_kernels
        {
            return Ok(Arc::clone(&c.decode_indirect));
        }
    }
    Ok(Arc::clone(
        &gpu.kernels.decode_indirect_kernels()?.mla_decode,
    ))
}

pub(super) fn emit_scatter(
    sink: &mut dyn ReplaySink,
    ring_k: &KArc,
    pos_b: TracedBinding,
    bs: &[TracedBinding],
    ps: &[u8],
) -> Result<()> {
    let ([b0, b1, b2, ..], Some(raw)) = (bs, ps.get(..KV_WRITE_PARAMS_BYTES)) else {
        return Err(err_invalid());
    };
    let kw: KvCacheWriteF32Params = bytemuck::pod_read_unaligned(raw);
    if kw.num_elements == 0 {
        return Err(err_invalid());
    }
    let grid = Dispatch::xy(kw.num_elements.div_ceil(SCATTER_ROWS_WORKGROUP_SIZE), 1);
    let [sa, sb, df] = [*b0, *b1, *b2];
    if kw.write_second == 0 {
        let row_bytes = u64::from(kw.num_elements).saturating_mul(U32_BYTES as u64);
        let cap_rows = u32::try_from(df.size_bytes.div_euclid(row_bytes)).map_err(vk_err)?;
        if cap_rows == 0 {
            return Err(err_invalid());
        }
        let sp = ScatterRowsRingParams {
            num_rows: 1,
            hidden_dim: kw.num_elements,
            cap_rows,
            base_row: 0,
        };
        sink.dispatch(ring_k, grid, &[sa, pos_b, df], bytemuck::bytes_of(&sp))?;
    } else {
        let half_elems = kw.dst_offset_b.saturating_sub(kw.dst_offset_a);
        if half_elems == 0 || !half_elems.is_multiple_of(kw.num_elements) {
            return Err(err_invalid());
        }
        let cap_rows = half_elems.div_euclid(kw.num_elements);
        let k_sp = ScatterRowsRingParams {
            num_rows: 1,
            hidden_dim: kw.num_elements,
            cap_rows,
            base_row: 0,
        };
        sink.dispatch(ring_k, grid, &[sa, pos_b, df], bytemuck::bytes_of(&k_sp))?;
        let v_sp = ScatterRowsRingParams {
            base_row: cap_rows,
            ..k_sp
        };
        sink.dispatch(ring_k, grid, &[sb, pos_b, df], bytemuck::bytes_of(&v_sp))?;
    }
    Ok(())
}

fn resolve_dynamic_device_kernel(
    gpu: &GpuDecodeState,
    name: &str,
    pipeline_id: u64,
) -> Result<Option<KArc>> {
    let matches_pipe = |k: &KArc| recorded_pipeline_matches(k.as_ref(), pipeline_id);
    if name == ID_KV_CACHE_WRITE_F32.as_str() {
        let k = get_or_compile_kv_cache_write_f32_kernel(&gpu.kernels.device)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_NORM_LOWRANK_GATED.as_str() {
        let k = flm_model::modules::norm::get_or_compile_norm_lowrank_gated_kernel(
            &gpu.kernels.device,
        )?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_CLAMPED_SWIGLU.as_str() {
        let k =
            flm_model::modules::norm::get_or_compile_clamped_swiglu_kernel(&gpu.kernels.device)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_CLAMP_GATE_UP.as_str() {
        let k = flm_model::modules::norm::get_or_compile_clamp_gate_up_kernel(&gpu.kernels.device)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_MUL_SIGMOID.as_str() {
        let k = flm_model::modules::norm::get_or_compile_mul_sigmoid_kernel(&gpu.kernels.device)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_OAI_SWIGLU.as_str() {
        let k = compile_oai_swiglu_kernel(gpu.kernels.device.as_ref())?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_ADD_ROUTED_EXPERT_BIAS.as_str() {
        let k = compile_add_routed_expert_bias_kernel(gpu.kernels.device.as_ref())?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if let Some(scheme) = match name {
        n if n == ID_QMV_Q8_0.as_str() => Some(WeightScheme::Affine8 {
            group: flm_quant::Q8_BLOCK_ELEMS,
        }),
        n if n == ID_QMV_Q4_0.as_str() => Some(WeightScheme::Affine4 {
            group: flm_quant::Q8_BLOCK_ELEMS,
        }),
        n if n == ID_QMV_Q6_K.as_str() => Some(WeightScheme::Q6K),
        n if n == ID_QMV_Q5_K.as_str() => Some(WeightScheme::Q5K),
        n if n == ID_QMV_Q4_K.as_str() => Some(WeightScheme::Q4K),
        n if n == ID_QMV_Q3_K.as_str() => Some(WeightScheme::Q3K),
        n if n == ID_QMV_Q2_K.as_str() => Some(WeightScheme::Q2K),
        n if n == ID_QMV_IQ4_XS.as_str() => Some(WeightScheme::Iq4Xs),
        n if n == ID_QMV_IQ4_NL.as_str() => Some(WeightScheme::Iq4Nl),
        _ => None,
    } {
        let k = get_or_compile_qmv_kquant_kernel(gpu.kernels.device.as_ref(), DType::F32, scheme)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_QMV_MXFP4.as_str() {
        let k = compile_qmv_mxfp4_kernel(gpu.kernels.device.as_ref())?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == ID_GATHER_QMV_MXFP4.as_str()
        || name == ID_GATHER_QMV_MXFP4_BIAS.as_str()
        || name == ID_SWIGLU_DOWN_MXFP4.as_str()
        || name == ID_SWIGLU_DOWN_MXFP4_BIAS.as_str()
    {
        let is_down =
            name == ID_SWIGLU_DOWN_MXFP4.as_str() || name == ID_SWIGLU_DOWN_MXFP4_BIAS.as_str();
        let has_bias =
            name == ID_GATHER_QMV_MXFP4_BIAS.as_str() || name == ID_SWIGLU_DOWN_MXFP4_BIAS.as_str();
        let k = get_or_compile_moe_mxfp4_kernel(&gpu.kernels.device, is_down, has_bias)?;
        return Ok(Some(k).filter(matches_pipe));
    }
    if name == flm_ops::kernels::affine8::ID_QMV_AFFINE8_FAST.as_str() {
        for gs in AFFINE8_GROUP_SIZES {
            match flm_model::model::graph_weights::get_or_compile_qmv_affine8_best(
                gpu.kernels.device.as_ref(),
                gpu.kernels.dtype,
                gs,
                (16, u32::try_from(gs).unwrap_or(64)),
            ) {
                Ok((k, _)) if matches_pipe(&k) => return Ok(Some(k)),
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(
                        group_size = gs,
                        error = %err,
                        "qmv_affine8_fast replay probe skipped"
                    );
                }
            }
        }
    }
    if name == ID_QMV_AFFINE8.as_str() || name == ID_QMV_AFFINE8_BIAS.as_str() {
        let with_bias = name == ID_QMV_AFFINE8_BIAS.as_str();
        for gs in AFFINE8_GROUP_SIZES {
            let candidate = if with_bias {
                flm_ops::kernels::affine8::compile_qmv_affine8_kernel_with_group(
                    gpu.kernels.device.as_ref(),
                    gpu.kernels.dtype,
                    gs,
                    true,
                )
            } else {
                get_or_compile_qmv_affine8_kernel(
                    gpu.kernels.device.as_ref(),
                    gpu.kernels.dtype,
                    gs,
                )
            };
            match candidate {
                Ok(k) if matches_pipe(&k) => return Ok(Some(k)),
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(group_size = gs, error = %err, "qmv_affine8 replay probe skipped");
                }
            }
        }
    }
    if name == NAME_SWIGLU_DOWN_AFFINE8 {
        for gs in AFFINE8_GROUP_SIZES {
            for clamped in [false, true] {
                match flm_model::model::graph_weights::get_or_compile_swiglu_down_affine8_maybe_clamped(
                    gpu.kernels.device.as_ref(),
                    gs,
                    clamped,
                ) {
                    Ok(k) if matches_pipe(&k) => return Ok(Some(k)),
                    Ok(_) => {}
                    Err(err) => {
                        tracing::debug!(
                            kernel = name,
                            group_size = gs,
                            clamped,
                            error = %err,
                            "swiglu_down_affine8 replay probe skipped"
                        );
                    }
                }
            }
        }
    }
    if name == NAME_GATHER_QMV_AFFINE8 {
        for gs in AFFINE8_GROUP_SIZES {
            match get_or_compile_gather_qmv_affine8_kernel(gpu.kernels.device.as_ref(), gs) {
                Ok(k) if matches_pipe(&k) => return Ok(Some(k)),
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(
                        kernel = name,
                        group_size = gs,
                        error = %err,
                        "moe_affine8 replay probe skipped"
                    );
                }
            }
        }
    }
    Ok(None)
}

const fn is_single_variant_elementwise_fast_kernel(
    kind: FastKernelKind,
    bind_len: usize,
    push_len: usize,
) -> bool {
    if push_len != SCALE_SOFTCAP_PUSH_BYTES {
        return false;
    }
    match kind {
        FastKernelKind::ScaleSoftcap => bind_len == SCALE_SOFTCAP_BINDING_COUNT,
        FastKernelKind::AddScale => bind_len == ADD_SCALE_BINDING_COUNT,
        FastKernelKind::PleGegluStrided => bind_len == PLE_GEGLU_BINDING_COUNT,
        _ => false,
    }
}

/// Resolves the exact pipeline a direct (non position-indirect) dispatch bound during capture.
fn resolve_recorded_kernel(
    sink: &dyn ReplaySink,
    gpu: &GpuDecodeState,
    fast_cache: &mut HashMap<FastKernelKind, KArc>,
    bind_len: usize,
    d: &TracedDispatch<'_>,
) -> Result<Option<KArc>> {
    if let Some(traced_k) = sink.lookup_traced_kernel(d.pipeline_id) {
        return Ok(Some(traced_k));
    }
    let name = d.kernel_name;
    let matches_pipe = |k: &KArc| recorded_pipeline_matches(k.as_ref(), d.pipeline_id);
    if name == ID_MLA_ABSORB_Q_Q4.as_str() {
        return Ok(
            Some(get_or_compile_mla_q4_kernels(&gpu.kernels.device)?.absorb_q).filter(matches_pipe),
        );
    }
    if let Some(kind) = classify_fast_kernel(name, bind_len) {
        match resolve_fast_kernel(gpu, fast_cache, kind, d.push_constants) {
            Ok(fast_k)
                if matches_pipe(&fast_k)
                    || is_single_variant_elementwise_fast_kernel(
                        kind,
                        bind_len,
                        d.push_constants.len(),
                    ) =>
            {
                return Ok(Some(fast_k));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(kernel = name, error = %err, "fast kernel candidate skipped during replay resolve");
            }
        }
    }
    if name == NAME_DENSE_DOWN_INPLACE && bind_len == DENSE_DOWN_PACKED_BINDING_COUNT {
        for use_geglu in [false, true] {
            if let Some(packed_k) =
                flm_model::modules::dense_down_fused::resolve_swiglu_down_packed_kernel(
                    &gpu.kernels.device,
                    use_geglu,
                )?
                && matches_pipe(&packed_k)
            {
                return Ok(Some(packed_k));
            }
        }
        let tpl = flm_ops::shader::swiglu_down_dense_inplace::Params::builder()
            .scalar(flm_ops::shader::swiglu_down_dense_inplace::Scalar::F32)
            .workgroup_size(FAST_QMV_WG_SIZE)
            .packed_sb(true)
            .build()
            .template();
        let ep: &'static str = flm_ops::shader::swiglu_down_dense_inplace::ENTRY_POINT.into();
        let fb_k = compile_tpl(
            gpu.kernels.device.as_ref(),
            KernelId::new(NAME_DENSE_DOWN_INPLACE),
            flm_ops::shader::swiglu_down_dense_inplace::NAME,
            ep,
            &tpl,
        )?;
        if matches_pipe(&fb_k) {
            return Ok(Some(fb_k));
        }
    }
    if let Some(packed_embed) = gpu.kernels.embed_gather_4bit_packed_cached()
        && packed_embed.id().as_str() == name
        && matches_pipe(packed_embed)
    {
        return Ok(Some(Arc::clone(packed_embed)));
    }
    for fb_k in
        flm_ops::kernels::qgemm::lookup_cached_packed_qgemv_fallbacks(&gpu.kernels.device, name)
    {
        if matches_pipe(&fb_k) {
            return Ok(Some(fb_k));
        }
    }
    if let Some(static_k) = resolve_static_kernel(gpu, name).filter(matches_pipe) {
        return Ok(Some(static_k));
    }
    if let Some(dyn_k) = resolve_dynamic_device_kernel(gpu, name, d.pipeline_id)? {
        return Ok(Some(dyn_k));
    }
    tracing::debug!(kernel = name, "decode replay bailout on pipeline mismatch");
    Ok(None)
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[must_use]
pub(super) fn wgpu_pipeline_uid(kernel: &dyn ComputeKernel) -> Option<u64> {
    let any = kernel.as_any();
    if let Some(wk) = any.downcast_ref::<gpu_compute::wgpu::WgpuKernel>() {
        return Some(wk.pipeline_uid());
    }
    any.downcast_ref::<Arc<gpu_compute::wgpu::WgpuKernel>>()
        .map(|wk| wk.pipeline_uid())
}

fn recorded_pipeline_matches(kernel: &dyn ComputeKernel, recorded: u64) -> bool {
    if recorded == 0 {
        return true;
    }
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk) = kernel.as_any().downcast_ref::<VkKernel>() {
        return vk::Handle::as_raw(vk.raw_pipeline()) == recorded;
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if let Some(uid) = wgpu_pipeline_uid(kernel) {
        return uid == recorded;
    }
    false
}

/// Shared state threaded through per-dispatch capture rewriting.
pub(super) struct RecordDispatchState<'a> {
    pub(super) sink: &'a mut dyn ReplaySink,
    pub(super) fast_cache: &'a mut HashMap<FastKernelKind, KArc>,
    pub(super) ind_ctx: &'a mut IndirectCaptureCtx,
    pub(super) step_b: TracedBinding,
    pub(super) tok_rebind: Option<TokenIdRebind>,
}

pub(super) fn record_traced_dispatch(
    st: &mut RecordDispatchState<'_>,
    gpu: &GpuDecodeState,
    d: &TracedDispatch<'_>,
) -> Result<bool> {
    match try_record_expanded_indirect(st.sink, gpu, st.ind_ctx, st.step_b, d)? {
        IndirectMatch::Recorded => return Ok(true),
        IndirectMatch::Bailout => return Ok(false),
        IndirectMatch::Unhandled => {}
    }
    let mut rbs: Vec<TracedBinding> = d
        .bindings
        .iter()
        .map(|rec| match st.tok_rebind {
            Some(((src_h, src_off), replacement))
                if rec.buffer_handle == src_h && rec.offset_bytes == src_off =>
            {
                replacement
            }
            _ => *rec,
        })
        .collect();
    let name = d.kernel_name;
    let k_arc = if name == ID_ROPE_INTERLEAVED.as_str() || name == ID_ROPE_NEOX.as_str() {
        let ind = gpu.kernels.decode_indirect_kernels()?;
        let is_neox = name == ID_ROPE_NEOX.as_str();
        match rbs.len() {
            ROPE_LINEAR_BINDING_COUNT => {
                rbs.push(st.step_b);
                Arc::clone(if is_neox {
                    &ind.rope_neox
                } else {
                    &ind.rope_interleaved
                })
            }
            ROPE_TABLE_BINDING_COUNT => {
                rbs.push(st.step_b);
                Arc::clone(if is_neox {
                    &ind.rope_table_neox
                } else {
                    &ind.rope_table_interleaved
                })
            }
            _ => return Ok(false),
        }
    } else if name == ID_GQA_QKV_PREP_F32.as_str() {
        if rbs.len() != GQA_QKV_PREP_BINDING_COUNT {
            return Ok(false);
        }
        rbs.push(st.step_b);
        Arc::clone(&gpu.kernels.decode_indirect_kernels()?.gqa_qkv_prep_f32)
    } else if name == ID_MLA_DECODE_Q4.as_str() {
        if rbs.len() != MLA_Q4_DECODE_BINDING_COUNT {
            return Ok(false);
        }
        rbs.push(st.step_b);
        let q4_k = get_or_compile_mla_q4_kernels(&gpu.kernels.device)?.decode_indirect;
        st.ind_ctx.retain_kernel(&q4_k);
        q4_k
    } else if name == ID_MLA_DECODE.as_str() {
        if rbs.len() != ATTN_DECODE_BINDING_COUNT {
            return Ok(false);
        }
        rbs.push(st.step_b);
        resolve_mla_indirect_kernel(gpu)?
    } else if name == ID_GQA_DECODE.as_str() || name == ID_GQA_DECODE_SPLITK_KERNEL.as_str() {
        if rbs.len() != ATTN_DECODE_BINDING_COUNT {
            return Ok(false);
        }
        rbs.push(st.step_b);
        Arc::clone(&gpu.kernels.decode_indirect_kernels()?.gqa_decode)
    } else if let Some(k) = resolve_recorded_kernel(st.sink, gpu, st.fast_cache, rbs.len(), d)? {
        st.ind_ctx.retain_kernel(&k);
        k
    } else {
        tracing::debug!(kernel = name, "decode replay bailout on unresolved kernel");
        return Ok(false);
    };

    let grid = Dispatch::new(d.grid[0], d.grid[1], d.grid[2]);
    st.sink.dispatch(&k_arc, grid, &rbs, d.push_constants)?;
    Ok(true)
}
