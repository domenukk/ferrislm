//! Fused single-token dense `SwiGLU + down_proj` in-place residual accumulate + Trap T1 clip guard.
//!
//! Compiled from `swiglu_down_packed.tmpl.wgsl` (`packed_sb` fast path) and
//! `swiglu_down_dense_inplace.tmpl.wgsl` (fallback separate scales/biases path).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_ops::{
    embedded_spirv::resolve_kernel_spec,
    shader::{swiglu_down_dense_inplace, swiglu_down_packed},
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice,
};

use crate::modules::{
    ComputeResultExt, QuantProjBindings,
    argmax_fast::prewarm_argmax_fast_kernels,
    device_kernel_cache::{
        CachedOptKernel, OptKernelLookup, WeakKernelBundle, get_or_compile_per_device,
    },
    qmv_fast::prewarm_qmv_fast_kernels,
};

const DENSE_DOWN_INPLACE_WG_SIZE: u32 = 128;
const DENSE_DOWN_SG16_WG_SIZE: u32 = 64;
const DENSE_DOWN_SMALL_OUT_THRESHOLD: u32 = 768;
const DENSE_DOWN_QUAD_MIN_OUT: u32 = 2048;
const DENSE_DOWN_QUAD_MIN_IN: u32 = 2048;
const DENSE_DOWN_PACKED_QUAD_MIN_OUT: u32 = 1024;
const DENSE_DOWN_PACKED_QUAD_MIN_IN: u32 = 512;
const DENSE_DOWN_SMALL_ROWS_PER_WG: u32 = 4;
const DENSE_DOWN_MID_ROWS_PER_WG: u32 = 8;
const DENSE_DOWN_WIDE_ROWS_PER_WG: u32 = 16;
const DENSE_DOWN_INPLACE_BINDINGS: u32 = 7;
const DENSE_DOWN_PACKED_BINDINGS: u32 = 6;
const SWIGLU_DOWN_PACKED_FLAG_CLIP: u32 = 1;
const SWIGLU_DOWN_PACKED_FLAG_ACCUMULATE: u32 = 2;
const ID_SWIGLU_DOWN_DENSE_INPLACE: KernelId = KernelId::new("swiglu_down_proj_dense_inplace");
const SWIGLU_DOWN_DENSE_INPLACE_ENTRY: &str = "swiglu_down_proj_dense_inplace_kernel";
const SWIGLU_DOWN_PACKED_ENTRY: &str = "swiglu_down_packed_kernel";

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DenseDownInplaceParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    has_clip: u32,
}

/// Typed dispatch descriptor for single-token `swiglu_down_packed` (`packed_sb` `SG16`/`SG32`).
#[derive(Clone, Copy)]
pub(crate) struct SwigluDownPackedDispatch<'a> {
    pub(crate) dtype: flm_common::DType,
    pub(crate) gate: &'a dyn Binding,
    pub(crate) up: &'a dyn Binding,
    pub(crate) out_y: &'a dyn Binding,
    pub(crate) fire_counter: &'a dyn Binding,
    pub(crate) down_quant: QuantProjBindings<'a>,
    pub(crate) out_features: u32,
    pub(crate) in_features: u32,
    pub(crate) accumulate: bool,
    pub(crate) clip_alpha: Option<f32>,
    pub(crate) emit_barrier: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ClampedDenseDownPackedParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    flags: u32,
    swiglu_limit: f32,
    reserved_0: u32,
    reserved_1: u32,
    reserved_2: u32,
}

const _: () = assert!(size_of::<ClampedDenseDownPackedParams>() == 32);

#[derive(Clone)]
struct DenseDownKernels {
    fallback: Option<Arc<dyn ComputeKernel>>,
    fallback_packed: Option<Arc<dyn ComputeKernel>>,
    packed: Option<Arc<dyn ComputeKernel>>,
    packed_geglu: Option<Arc<dyn ComputeKernel>>,
    packed_clamped: Option<Arc<dyn ComputeKernel>>,
}

#[derive(Clone)]
struct WeakDenseDownKernels {
    fallback: CachedOptKernel,
    fallback_packed: CachedOptKernel,
    packed: CachedOptKernel,
    packed_geglu: CachedOptKernel,
    packed_clamped: CachedOptKernel,
}

impl WeakKernelBundle for WeakDenseDownKernels {
    type Strong = DenseDownKernels;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self {
            fallback: CachedOptKernel::from_option(strong.fallback.as_ref()),
            fallback_packed: CachedOptKernel::from_option(strong.fallback_packed.as_ref()),
            packed: CachedOptKernel::from_option(strong.packed.as_ref()),
            packed_geglu: CachedOptKernel::from_option(strong.packed_geglu.as_ref()),
            packed_clamped: CachedOptKernel::from_option(strong.packed_clamped.as_ref()),
        }
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        let fallback = match self.fallback.upgrade() {
            OptKernelLookup::Absent => None,
            OptKernelLookup::Live(k) => Some(k),
            OptKernelLookup::Expired => return None,
        };
        let fallback_packed = match self.fallback_packed.upgrade() {
            OptKernelLookup::Absent => None,
            OptKernelLookup::Live(k) => Some(k),
            OptKernelLookup::Expired => return None,
        };
        let packed = match self.packed.upgrade() {
            OptKernelLookup::Absent => None,
            OptKernelLookup::Live(k) => Some(k),
            OptKernelLookup::Expired => return None,
        };
        let packed_geglu = match self.packed_geglu.upgrade() {
            OptKernelLookup::Absent => None,
            OptKernelLookup::Live(k) => Some(k),
            OptKernelLookup::Expired => return None,
        };
        let packed_clamped = match self.packed_clamped.upgrade() {
            OptKernelLookup::Absent => None,
            OptKernelLookup::Live(k) => Some(k),
            OptKernelLookup::Expired => return None,
        };
        Some(DenseDownKernels {
            fallback,
            fallback_packed,
            packed,
            packed_geglu,
            packed_clamped,
        })
    }
}

/// Pre-compiles the fused single-token dense `SwiGLU + down_proj` kernels on `device`.
pub fn prewarm_dense_down_inplace_kernel(device: &Arc<dyn ComputeDevice>) {
    prewarm_argmax_fast_kernels(device);
    prewarm_qmv_fast_kernels(device);
    let caps = device.caps();
    let is_gpu = !super::linear::is_cpu_reference_device(device.as_ref());
    if is_gpu
        && flm_ops::kernels::mla::device_supports_mla_q4(caps)
        && let Err(err) = flm_ops::kernels::mla::get_or_compile_mla_q4_kernels(device)
    {
        tracing::warn!(error = %err, "failed to prewarm mla_q4 kernels");
    }
    if is_gpu && flm_ops::metal_decode::supports_metal_decode_msl(device.as_ref()) {
        for kind in [
            flm_ops::metal_decode::MetalQmvKind::SwigluDown {
                mid_wide: false,
                use_geglu: false,
                clamp_swiglu: false,
            },
            flm_ops::metal_decode::MetalQmvKind::SwigluDown {
                mid_wide: true,
                use_geglu: false,
                clamp_swiglu: false,
            },
        ] {
            if let Err(err) = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(device, kind) {
                tracing::warn!(error = %err, ?kind, "failed to prewarm Metal MSL SwiGLU down kernel");
            }
        }
    }
    if caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.max_workgroup_invocations >= DENSE_DOWN_SG16_WG_SIZE
        && caps.max_bindings_per_dispatch >= DENSE_DOWN_PACKED_BINDINGS
        && is_gpu
        && let Err(err) = get_or_compile_dense_down_inplace_kernels(device)
    {
        tracing::warn!(error = %err, "failed to prewarm dense_down_inplace kernels");
    }
}

const SUBGROUP_WIDTH_SG16: u32 = 16;
const SUBGROUP_WIDTH_SG32: u32 = 32;
const SUBGROUP_WIDTH_SG64: u32 = 64;

fn compile_swiglu_down_packed_kernel(
    device: &Arc<dyn ComputeDevice>,
    use_geglu: bool,
    clamp_swiglu: bool,
) -> flm_common::Result<Option<Arc<dyn ComputeKernel>>> {
    let caps = device.caps();
    if caps.max_bindings_per_dispatch < DENSE_DOWN_PACKED_BINDINGS {
        return Ok(None);
    }
    let sg = super::qmv_fast::effective_known_subgroup_size(caps);
    let use_sg16 = super::qmv_fast_sg16::device_supports_sg16_rows(caps)
        && (sg == SUBGROUP_WIDTH_SG16 || super::qmv_fast_sg16::force_sg16_rows());
    let (wg_size, sg16) = if use_sg16 {
        (DENSE_DOWN_SG16_WG_SIZE, true)
    } else if (sg == SUBGROUP_WIDTH_SG32 || sg == SUBGROUP_WIDTH_SG64)
        && caps.max_workgroup_invocations >= DENSE_DOWN_INPLACE_WG_SIZE
    {
        (DENSE_DOWN_INPLACE_WG_SIZE, false)
    } else {
        return Ok(None);
    };
    let tpl = swiglu_down_packed::Params::builder()
        .scalar(swiglu_down_packed::Scalar::F32)
        .workgroup_size(wg_size)
        .sg16(sg16)
        .use_geglu(use_geglu)
        .clamp_swiglu(clamp_swiglu)
        .build()
        .template();
    let spec = resolve_kernel_spec(
        device.as_ref(),
        ID_SWIGLU_DOWN_DENSE_INPLACE,
        SWIGLU_DOWN_PACKED_ENTRY,
        Some(&tpl),
        None,
    );
    let compiled = device.compile(&spec).map_err(|e| {
        if matches!(e, gpu_compute::error::DeviceError::DeviceLost { .. }) {
            flm_common::Error::DeviceLost(e.to_string())
        } else {
            flm_common::Error::Compute(format!("compile swiglu_down_packed: {e}"))
        }
    })?;
    Ok(Some(compiled))
}

/// Resolves the cached `swiglu_down_packed` (`SwiGLU` or `GeGLU`) pipeline for `device` (`L195.A`).
///
/// Shared between the decode recorder and `DecodeReplayCache`.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if shader compilation fails.
pub fn resolve_swiglu_down_packed_kernel(
    device: &Arc<dyn ComputeDevice>,
    use_geglu: bool,
) -> flm_common::Result<Option<Arc<dyn ComputeKernel>>> {
    let caps = device.caps();
    if !caps.subgroup.supports_basic
        || !caps.subgroup.supports_arithmetic
        || caps.max_workgroup_invocations < DENSE_DOWN_SG16_WG_SIZE
        || caps.max_bindings_per_dispatch < DENSE_DOWN_PACKED_BINDINGS
        || super::linear::is_cpu_reference_device(device.as_ref())
    {
        return Ok(None);
    }
    let kernels = get_or_compile_dense_down_inplace_kernels(device)?;
    Ok(if use_geglu {
        kernels.packed_geglu
    } else {
        kernels.packed
    })
}

fn compile_swiglu_down_fallback_kernel(
    device: &Arc<dyn ComputeDevice>,
    packed_sb: bool,
) -> flm_common::Result<Option<Arc<dyn ComputeKernel>>> {
    let caps = device.caps();
    let min_binds = if packed_sb {
        DENSE_DOWN_PACKED_BINDINGS
    } else {
        DENSE_DOWN_INPLACE_BINDINGS
    };
    if caps.max_workgroup_invocations < DENSE_DOWN_INPLACE_WG_SIZE
        || caps.max_bindings_per_dispatch < min_binds
    {
        return Ok(None);
    }
    let tpl = swiglu_down_dense_inplace::Params::builder()
        .scalar(swiglu_down_dense_inplace::Scalar::F32)
        .workgroup_size(DENSE_DOWN_INPLACE_WG_SIZE)
        .packed_sb(packed_sb)
        .build()
        .template();
    let spec = resolve_kernel_spec(
        device.as_ref(),
        ID_SWIGLU_DOWN_DENSE_INPLACE,
        SWIGLU_DOWN_DENSE_INPLACE_ENTRY,
        Some(&tpl),
        None,
    );
    let compiled = device.compile(&spec).map_err(|e| {
        flm_common::Error::Compute(format!(
            "compile {}: {e}",
            ID_SWIGLU_DOWN_DENSE_INPLACE.as_str()
        ))
    })?;
    Ok(Some(compiled))
}

fn get_or_compile_dense_down_inplace_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<DenseDownKernels> {
    static CACHE: PerDevice<WeakDenseDownKernels> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        let fallback = compile_swiglu_down_fallback_kernel(device, false)?;
        let fallback_packed = compile_swiglu_down_fallback_kernel(device, true)?;
        let packed = compile_swiglu_down_packed_kernel(device, false, false)?;
        let packed_geglu = compile_swiglu_down_packed_kernel(device, true, false)?;
        let packed_clamped = compile_swiglu_down_packed_kernel(device, false, true)?;
        Ok(DenseDownKernels {
            fallback,
            fallback_packed,
            packed,
            packed_geglu,
            packed_clamped,
        })
    })
}

/// Records the multi-row `swiglu_down_packed` (`SG16` or `SG32`) kernel when `down_quant.packed_sb`
/// is available.
pub(crate) fn try_record_swiglu_down_packed(
    cmd: &mut CommandStream,
    req: SwigluDownPackedDispatch<'_>,
) -> flm_common::Result<bool> {
    try_record_swiglu_down_packed_with_clamp(cmd, req, false, 0.0)
}

/// Records the multi-row `swiglu_down_packed` (`SwiGLU` or `GeGLU`, `SG16` or `SG32`) kernel when
/// `down_quant.packed_sb` is available (`L195.A`).
pub(crate) fn try_record_swiglu_down_packed_with_geglu(
    cmd: &mut CommandStream,
    req: SwigluDownPackedDispatch<'_>,
    use_geglu: bool,
) -> flm_common::Result<bool> {
    try_record_swiglu_down_packed_with_clamp(cmd, req, use_geglu, 0.0)
}

/// Records the multi-row `swiglu_down_packed` (`SwiGLU`, NaN-preserving `ClampedSwiGLU`, or
/// `GeGLU`) kernel when `down_quant.packed_sb` is available (`L195.A` / `L201`).
pub(crate) fn try_record_swiglu_down_packed_with_clamp(
    cmd: &mut CommandStream,
    req: SwigluDownPackedDispatch<'_>,
    use_geglu: bool,
    swiglu_limit: f32,
) -> flm_common::Result<bool> {
    let use_clamp = swiglu_limit > 0.0;
    if (use_geglu && use_clamp)
        || crate::model::graph_weights::is_non_affine4_weight_buffer(req.down_quant.w_q)
    {
        return Ok(false);
    }
    let caps = cmd.device().caps();
    let out_rows = req.out_features & 0x7FFF_FFFF;
    if req.dtype != flm_common::DType::F32
        || !req.in_features.is_multiple_of(64)
        || !caps.subgroup.supports_basic
        || !caps.subgroup.supports_arithmetic
        || caps.max_workgroup_invocations < DENSE_DOWN_SG16_WG_SIZE
        || caps.max_bindings_per_dispatch < DENSE_DOWN_PACKED_BINDINGS
        || super::linear::is_cpu_reference_device(cmd.device().as_ref())
    {
        return Ok(false);
    }
    let expected_sb_bytes = u64::from(out_rows)
        .saturating_mul(u64::from(req.in_features) >> 6)
        .saturating_mul(4);
    let Some(packed_sb) = req
        .down_quant
        .packed_sb()
        .filter(|sb| sb.size_bytes() == expected_sb_bytes)
    else {
        return Ok(false);
    };
    let mut flags = 0u32;
    if req.clip_alpha.is_some() {
        flags |= SWIGLU_DOWN_PACKED_FLAG_CLIP;
    }
    if req.accumulate {
        flags |= SWIGLU_DOWN_PACKED_FLAG_ACCUMULATE;
    }
    let bind_list = [
        req.gate,
        req.up,
        req.down_quant.w_q,
        packed_sb,
        req.out_y,
        req.fire_counter,
    ];
    let (packed_kernel, grid) = if !super::qmv_fast_sg16::force_sg16_rows()
        && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
    {
        let mid_wide = !use_geglu
            && !use_clamp
            && out_rows >= flm_ops::metal_decode::METAL_QMV_MID_WIDE_MIN_OUT;
        let shape = if mid_wide {
            flm_ops::metal_decode::MetalQmvShape::MidWide
        } else {
            flm_ops::metal_decode::MetalQmvShape::Narrow
        };
        let metal_k = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(
            cmd.device(),
            flm_ops::metal_decode::MetalQmvKind::SwigluDown {
                mid_wide,
                use_geglu,
                clamp_swiglu: use_clamp,
            },
        )?;
        (
            metal_k,
            flm_ops::metal_decode::metal_qmv_grid(out_rows, shape),
        )
    } else {
        let kernels = get_or_compile_dense_down_inplace_kernels(cmd.device())?;
        let selected_opt = if use_clamp {
            &kernels.packed_clamped
        } else if use_geglu {
            &kernels.packed_geglu
        } else {
            &kernels.packed
        };
        let Some(k) = selected_opt else {
            return Ok(false);
        };
        let rows_per_wg = if out_rows >= DENSE_DOWN_PACKED_QUAD_MIN_OUT
            && req.in_features >= DENSE_DOWN_PACKED_QUAD_MIN_IN
        {
            DENSE_DOWN_WIDE_ROWS_PER_WG
        } else if out_rows > DENSE_DOWN_SMALL_OUT_THRESHOLD {
            DENSE_DOWN_MID_ROWS_PER_WG
        } else {
            DENSE_DOWN_SMALL_ROWS_PER_WG
        };
        (
            Arc::clone(k),
            Dispatch::new(out_rows.div_ceil(rows_per_wg), 1, 1),
        )
    };
    if use_clamp {
        let clamped_params = ClampedDenseDownPackedParams {
            out_features: out_rows,
            in_features: req.in_features,
            clip_alpha: req.clip_alpha.unwrap_or(0.0),
            flags,
            swiglu_limit,
            reserved_0: 0,
            reserved_1: 0,
            reserved_2: 0,
        };
        cmd.dispatch_with(
            packed_kernel.as_ref(),
            grid,
            &bind_list,
            bytemuck::bytes_of(&clamped_params),
        )
        .compute()?;
    } else {
        let params = DenseDownInplaceParams {
            out_features: out_rows,
            in_features: req.in_features,
            clip_alpha: req.clip_alpha.unwrap_or(0.0),
            has_clip: flags,
        };
        cmd.dispatch_with(
            packed_kernel.as_ref(),
            grid,
            &bind_list,
            bytemuck::bytes_of(&params),
        )
        .compute()?;
    }
    if req.emit_barrier {
        cmd.barrier_compute().compute()?;
    }
    Ok(true)
}

/// Records the fused `SwiGLU` / `GeGLU` + `down_proj` in-place accumulate + Trap T1 clip guard (`L195.A`).
pub(crate) fn try_record_dense_down_inplace(
    cmd: &mut CommandStream,
    req: SwigluDownPackedDispatch<'_>,
    use_geglu: bool,
) -> flm_common::Result<bool> {
    let is_non_affine4 =
        crate::model::graph_weights::is_non_affine4_weight_buffer(req.down_quant.w_q);
    if is_non_affine4 {
        return Ok(false);
    }
    if try_record_swiglu_down_packed_with_geglu(
        cmd,
        SwigluDownPackedDispatch {
            accumulate: true,
            emit_barrier: true,
            ..req
        },
        use_geglu,
    )? {
        return Ok(true);
    }
    if use_geglu {
        return Ok(false);
    }
    let caps = cmd.device().caps();
    if req.dtype != flm_common::DType::F32
        || !req.in_features.is_multiple_of(64)
        || !caps.subgroup.supports_basic
        || !caps.subgroup.supports_arithmetic
        || caps.max_workgroup_invocations < DENSE_DOWN_INPLACE_WG_SIZE
        || caps.max_bindings_per_dispatch < DENSE_DOWN_INPLACE_BINDINGS
        || super::linear::is_cpu_reference_device(cmd.device().as_ref())
    {
        return Ok(false);
    }

    let kernels = get_or_compile_dense_down_inplace_kernels(cmd.device())?;
    let params = DenseDownInplaceParams {
        out_features: req.out_features,
        in_features: req.in_features,
        clip_alpha: req.clip_alpha.unwrap_or(0.0),
        has_clip: u32::from(req.clip_alpha.is_some()),
    };
    let rows_per_wg = if req.out_features <= DENSE_DOWN_SMALL_OUT_THRESHOLD {
        DENSE_DOWN_SMALL_ROWS_PER_WG
    } else if req.out_features >= DENSE_DOWN_QUAD_MIN_OUT
        && req.in_features >= DENSE_DOWN_QUAD_MIN_IN
    {
        DENSE_DOWN_WIDE_ROWS_PER_WG
    } else {
        DENSE_DOWN_MID_ROWS_PER_WG
    };
    let wgs_x = req.out_features.div_ceil(rows_per_wg);

    match req.down_quant.sb {
        crate::modules::QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
            let Some(fb_packed) = &kernels.fallback_packed else {
                return Ok(false);
            };
            cmd.dispatch_with(
                fb_packed.as_ref(),
                Dispatch::new(wgs_x, 1, 1),
                &[
                    req.gate,
                    req.up,
                    req.down_quant.w_q,
                    packed_sb,
                    req.out_y,
                    req.fire_counter,
                ],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
        crate::modules::QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
            let Some(fallback) = &kernels.fallback else {
                return Ok(false);
            };
            cmd.dispatch_with(
                fallback.as_ref(),
                Dispatch::new(wgs_x, 1, 1),
                &[
                    req.gate,
                    req.up,
                    req.down_quant.w_q,
                    scales,
                    biases,
                    req.out_y,
                    req.fire_counter,
                ],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
        crate::modules::QuantScaleBiasBindings::SlotPool { .. }
        | crate::modules::QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => return Ok(false),
    }
    cmd.barrier_compute().compute()?;
    Ok(true)
}
