//! Compilation helpers and bundled kernel set for `inkling2_loop` GPU execution (`Track L200`).

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{
    ComputeDevice, ComputeKernel,
    kernel::{KernelId, KernelSpec},
};

use super::{
    ID_INKLING_CTRL_APPLY, ID_INKLING_F32_GEMV, ID_INKLING_KV_APPEND_F32, ID_INKLING_LOGIT_SOFTCAP,
    ID_INKLING_MIX_STATES, ID_INKLING_MOE_COMBINE, ID_INKLING_MOE_NVFP4,
    ID_INKLING_MOE_NVFP4_SITU_DOWN, ID_INKLING_NOPE_ATTN_F32, ID_INKLING_NOPE_ATTN_WHT_KV4,
    ID_INKLING_QK_CLIP_SCALE, ID_INKLING_RMSNORM_ROWS, ID_INKLING_ROUTER_SIGMOID_TOPK,
    ID_INKLING_SCONV_STEP, ID_INKLING_SIGMOID_GATE_MUL, ID_INKLING_SITU_ACT,
    INKLING_ARGMAX_WORKGROUP_SIZE, INKLING_CTRL_APPLY_ENTRY, INKLING_F32_GEMV_ENTRY,
    INKLING_KV_APPEND_F32_ENTRY, INKLING_LOGIT_SOFTCAP_ENTRY, INKLING_MIN_SUBGROUP_SIZE,
    INKLING_MIX_STATES_ENTRY, INKLING_MOE_COMBINE_ENTRY, INKLING_MOE_NVFP4_ENTRY,
    INKLING_MOE_NVFP4_ROWS_PER_WG, INKLING_NOPE_ATTN_F32_ENTRY, INKLING_NOPE_ATTN_WHT_KV4_ENTRY,
    INKLING_QK_CLIP_SCALE_ENTRY, INKLING_RMSNORM_ROWS_ENTRY, INKLING_ROUTER_SIGMOID_TOPK_ENTRY,
    INKLING_SCONV_STEP_ENTRY, INKLING_SIGMOID_GATE_MUL_ENTRY, INKLING_SITU_ACT_ENTRY,
    INKLING_WORKGROUP_SIZE,
};
use crate::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{
        device_error,
        sampling::ID_ARGMAX,
        wht_kv::{WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128},
    },
    shader,
};

const LAYOUT_TWO_IN_ONE_OUT: u32 = 0;
const LAYOUT_ONE_IN_ONE_OUT: u32 = 1;
const LAYOUT_ONE_OUT: u32 = 2;
const LAYOUT_CTRL_APPLY: u32 = 3;
const LAYOUT_SCONV_STEP: u32 = 4;
const LAYOUT_ROUTER_TOPK: u32 = 5;

const ID_ARGMAX_STAGE1_F32: KernelId = KernelId::new("argmax_stage1_f32");
const ID_ARGMAX_STAGE2_F32: KernelId = KernelId::new("argmax_stage2_f32");
const ARGMAX_STAGE1_ENTRY: &str = "argmax_stage1_kernel";
const ARGMAX_STAGE2_ENTRY: &str = "argmax_stage2_kernel";
const ARGMAX_SINGLE_ENTRY: &str = "argmax_kernel";

/// Returns `true` when `device` supports subgroup reductions suitable for Inkling shaders.
#[must_use]
pub fn device_supports_inkling_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= INKLING_MIN_SUBGROUP_SIZE
}

/// Compiled GPU argmax pipeline selected for the target device's subgroup capabilities.
#[derive(Debug, Clone)]
pub enum InklingArgmaxKernels {
    /// Two-stage parallel chunk argmax (`enable subgroups;`).
    TwoStage {
        /// Parallel chunk reduction kernel (`argmax_stage1_kernel`).
        stage1: Arc<dyn ComputeKernel>,
        /// Final single-workgroup reduction kernel (`argmax_stage2_kernel`).
        stage2: Arc<dyn ComputeKernel>,
    },
    /// Portable single-workgroup fallback argmax (no subgroup extension required).
    SingleStage(Arc<dyn ComputeKernel>),
}

/// Complete compiled compute-kernel bundle for native GPU `inkling2_loop` execution.
#[derive(Debug, Clone)]
pub struct InklingKernelSet {
    /// Multi-row `NVFP4` gather GEMV (`IS_SITU_DOWN = false`).
    pub moe_nvfp4: Arc<dyn ComputeKernel>,
    /// Multi-row `NVFP4` fused `SiTU` down-projection (`IS_SITU_DOWN = true`).
    pub moe_nvfp4_situ_down: Arc<dyn ComputeKernel>,
    /// Multi-row `F32` GEMV (`inkling_f32_gemv_kernel`).
    pub f32_gemv: Arc<dyn ComputeKernel>,
    /// Batched weighted/parameter-free `RMSNorm` (`inkling_rmsnorm_rows_kernel`).
    pub rmsnorm_rows: Arc<dyn ComputeKernel>,
    /// Depth-wise `AttnRes` softmax mix (`inkling_mix_states_kernel`).
    pub mix_states: Arc<dyn ComputeKernel>,
    /// Deterministic weighted MoE combine (`inkling_moe_combine_kernel`).
    pub moe_combine: Arc<dyn ComputeKernel>,
    /// Scaled per-head L2 clip + `tau` multiplier (`inkling_qk_clip_scale_kernel`).
    pub qk_clip_scale: Arc<dyn ComputeKernel>,
    /// Standalone `SiTU` activation for K-quant layers (`inkling_situ_act_kernel`).
    pub situ_act: Arc<dyn ComputeKernel>,
    /// Elementwise `out *= sigmoid(gate)` (`inkling_sigmoid_gate_mul_kernel`).
    pub sigmoid_gate_mul: Arc<dyn ComputeKernel>,
    /// In-place final logit softcap (`inkling_logit_softcap_kernel`).
    pub logit_softcap: Arc<dyn ComputeKernel>,
    /// Cross-pass gated control apply (`inkling_ctrl_apply_kernel`).
    pub ctrl_apply: Arc<dyn ComputeKernel>,
    /// Causal short-conv ring step (`inkling_sconv_step_kernel`).
    pub sconv_step: Arc<dyn ComputeKernel>,
    /// Deterministic sigmoid + bias top-K router (`inkling_router_sigmoid_topk_kernel`).
    pub router_sigmoid_topk: Arc<dyn ComputeKernel>,
    /// `F32` zero-RoPE KV ring append (`inkling_kv_append_f32_kernel`).
    pub kv_append_f32: Arc<dyn ComputeKernel>,
    /// `F32` zero-RoPE online-softmax `d_rel` + sink attention (`inkling_nope_attn_f32_kernel`).
    pub nope_attn_f32: Arc<dyn ComputeKernel>,
    /// Greedy GPU argmax pipeline (`TwoStage` when subgroups are available, else `SingleStage`).
    pub argmax: InklingArgmaxKernels,
    /// Whether subgroup-accelerated variants were compiled.
    pub subgroup_enabled: bool,
}

fn compile_spec(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry: &'static str,
    tpl: &wgsl_tmpl::Template,
) -> Result<Arc<dyn ComputeKernel>> {
    let spec: KernelSpec<'_> = resolve_kernel_spec(device, id, entry, Some(tpl), None);
    device.compile(&spec).map_err(|err| {
        let base = device_error(&err);
        Error::Compute(format!("failed to compile {id} ({entry}): {base}"))
    })
}

fn compile_loop_op(
    device: &dyn ComputeDevice,
    id: KernelId,
    entry: &'static str,
    layout: u32,
    subgroup: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::inkling_loop_ops::Params::builder()
        .workgroup_size(INKLING_WORKGROUP_SIZE)
        .layout(layout)
        .subgroup(subgroup)
        .build()
        .template();
    compile_spec(device, id, entry, &tpl)
}

fn compile_moe_nvfp4(
    device: &dyn ComputeDevice,
    is_situ_down: bool,
    subgroup: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let id = if is_situ_down {
        ID_INKLING_MOE_NVFP4_SITU_DOWN
    } else {
        ID_INKLING_MOE_NVFP4
    };
    let tpl = shader::inkling_moe_nvfp4::Params::builder()
        .workgroup_size(INKLING_WORKGROUP_SIZE)
        .rows_per_wg(INKLING_MOE_NVFP4_ROWS_PER_WG)
        .subgroup(subgroup)
        .is_situ_down(is_situ_down)
        .build()
        .template();
    compile_spec(device, id, INKLING_MOE_NVFP4_ENTRY, &tpl)
}

fn compile_argmax(device: &dyn ComputeDevice, subgroup: bool) -> Result<InklingArgmaxKernels> {
    if subgroup {
        let s1_tpl = shader::argmax_stage1::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(INKLING_ARGMAX_WORKGROUP_SIZE)
            .build()
            .template();
        let s2_tpl = shader::argmax_stage2::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(INKLING_ARGMAX_WORKGROUP_SIZE)
            .ring_output(false)
            .build()
            .template();
        let stage1 = compile_spec(device, ID_ARGMAX_STAGE1_F32, ARGMAX_STAGE1_ENTRY, &s1_tpl)?;
        let stage2 = compile_spec(device, ID_ARGMAX_STAGE2_F32, ARGMAX_STAGE2_ENTRY, &s2_tpl)?;
        Ok(InklingArgmaxKernels::TwoStage { stage1, stage2 })
    } else {
        let tpl = shader::argmax::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(INKLING_ARGMAX_WORKGROUP_SIZE)
            .with_mask(false)
            .build()
            .template();
        let kernel = compile_spec(device, ID_ARGMAX, ARGMAX_SINGLE_ENTRY, &tpl)?;
        Ok(InklingArgmaxKernels::SingleStage(kernel))
    }
}

/// Compiles `inkling_nope_attn_wht_kv4_kernel` for `wht_block` (`64` or `128`).
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `wht_block` is neither `64` nor `128`, or
/// [`Error::Compute`] on shader compilation failure.
pub fn compile_inkling_nope_attn_wht_kv4(
    device: &dyn ComputeDevice,
    wht_block: u32,
    force_subgroup: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    if wht_block != WHT_GPU_BLOCK_64 && wht_block != WHT_GPU_BLOCK_128 {
        return Err(Error::InvalidArgument(format!(
            "unsupported inkling WHT_BLOCK {wht_block}: expected {WHT_GPU_BLOCK_64} or {WHT_GPU_BLOCK_128}"
        )));
    }
    let subgroup = match force_subgroup {
        Some(v) => v,
        None => device_supports_inkling_subgroups(device),
    };
    let tpl = shader::inkling_nope_attn_wht_kv4::Params::builder()
        .workgroup_size(wht_block)
        .wht_block(wht_block)
        .subgroup(subgroup)
        .build()
        .template();
    compile_spec(
        device,
        ID_INKLING_NOPE_ATTN_WHT_KV4,
        INKLING_NOPE_ATTN_WHT_KV4_ENTRY,
        &tpl,
    )
}

impl InklingKernelSet {
    /// Compiles the full Inkling kernel set using hardware-detected subgroup support.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if any shader fails to compile on `device`.
    pub fn compile(device: &dyn ComputeDevice) -> Result<Self> {
        Self::compile_with_subgroup(device, None)
    }

    /// Compiles the full Inkling kernel set, optionally overriding `SUBGROUP` for dual-path tests.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if `force_subgroup == Some(true)` on a device lacking subgroups
    /// or if any shader fails to compile.
    pub fn compile_with_subgroup(
        device: &dyn ComputeDevice,
        force_subgroup: Option<bool>,
    ) -> Result<Self> {
        let supported = device_supports_inkling_subgroups(device);
        let subgroup = match force_subgroup {
            Some(true) if !supported => {
                return Err(Error::Compute(
                    "requested subgroup Inkling kernels on device without subgroup arithmetic support"
                        .to_owned(),
                ));
            }
            Some(v) => v,
            None => supported,
        };
        let append_tpl = shader::inkling_nope_attn::Params::builder()
            .workgroup_size(INKLING_WORKGROUP_SIZE)
            .is_append(true)
            .subgroup(false)
            .build()
            .template();
        let attn_tpl = shader::inkling_nope_attn::Params::builder()
            .workgroup_size(INKLING_WORKGROUP_SIZE)
            .is_append(false)
            .subgroup(subgroup)
            .build()
            .template();

        Ok(Self {
            moe_nvfp4: compile_moe_nvfp4(device, false, subgroup)?,
            moe_nvfp4_situ_down: compile_moe_nvfp4(device, true, subgroup)?,
            f32_gemv: compile_loop_op(
                device,
                ID_INKLING_F32_GEMV,
                INKLING_F32_GEMV_ENTRY,
                LAYOUT_TWO_IN_ONE_OUT,
                subgroup,
            )?,
            rmsnorm_rows: compile_loop_op(
                device,
                ID_INKLING_RMSNORM_ROWS,
                INKLING_RMSNORM_ROWS_ENTRY,
                LAYOUT_TWO_IN_ONE_OUT,
                subgroup,
            )?,
            mix_states: compile_loop_op(
                device,
                ID_INKLING_MIX_STATES,
                INKLING_MIX_STATES_ENTRY,
                LAYOUT_TWO_IN_ONE_OUT,
                subgroup,
            )?,
            moe_combine: compile_loop_op(
                device,
                ID_INKLING_MOE_COMBINE,
                INKLING_MOE_COMBINE_ENTRY,
                LAYOUT_TWO_IN_ONE_OUT,
                subgroup,
            )?,
            qk_clip_scale: compile_loop_op(
                device,
                ID_INKLING_QK_CLIP_SCALE,
                INKLING_QK_CLIP_SCALE_ENTRY,
                LAYOUT_ONE_IN_ONE_OUT,
                subgroup,
            )?,
            situ_act: compile_loop_op(
                device,
                ID_INKLING_SITU_ACT,
                INKLING_SITU_ACT_ENTRY,
                LAYOUT_ONE_IN_ONE_OUT,
                subgroup,
            )?,
            sigmoid_gate_mul: compile_loop_op(
                device,
                ID_INKLING_SIGMOID_GATE_MUL,
                INKLING_SIGMOID_GATE_MUL_ENTRY,
                LAYOUT_ONE_IN_ONE_OUT,
                subgroup,
            )?,
            logit_softcap: compile_loop_op(
                device,
                ID_INKLING_LOGIT_SOFTCAP,
                INKLING_LOGIT_SOFTCAP_ENTRY,
                LAYOUT_ONE_OUT,
                false,
            )?,
            ctrl_apply: compile_loop_op(
                device,
                ID_INKLING_CTRL_APPLY,
                INKLING_CTRL_APPLY_ENTRY,
                LAYOUT_CTRL_APPLY,
                false,
            )?,
            sconv_step: compile_loop_op(
                device,
                ID_INKLING_SCONV_STEP,
                INKLING_SCONV_STEP_ENTRY,
                LAYOUT_SCONV_STEP,
                false,
            )?,
            router_sigmoid_topk: compile_loop_op(
                device,
                ID_INKLING_ROUTER_SIGMOID_TOPK,
                INKLING_ROUTER_SIGMOID_TOPK_ENTRY,
                LAYOUT_ROUTER_TOPK,
                false,
            )?,
            kv_append_f32: compile_spec(
                device,
                ID_INKLING_KV_APPEND_F32,
                INKLING_KV_APPEND_F32_ENTRY,
                &append_tpl,
            )?,
            nope_attn_f32: compile_spec(
                device,
                ID_INKLING_NOPE_ATTN_F32,
                INKLING_NOPE_ATTN_F32_ENTRY,
                &attn_tpl,
            )?,
            argmax: compile_argmax(device, subgroup)?,
            subgroup_enabled: subgroup,
        })
    }
}
