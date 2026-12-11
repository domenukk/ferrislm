//! Expert-indexed multi-row native GGUF K-quant / block-quant MoE GPU kernels (`L190.C`).
//!
//! Compiles and records `gather_qmv_kquant_kernel` (routed `gate`/`up`) and
//! `swiglu_down_proj_kquant_kernel` (fused `SwiGLU` + routed/shared `down`) directly onto a
//! caller-provided [`gpu_compute::CommandStream`] with zero per-call buffer allocations and zero
//! host synchronization.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result, WeightScheme};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, layout::ShaderType,
};

use super::qmv_kquant::{
    BYTES_PER_WORD, KquantLayout, QMV_KQUANT_ROWS_PER_WG, QMV_KQUANT_WORKGROUP_SIZE,
    kquant_scalar_bytes, kquant_weight_words,
};
use crate::shader;

/// Kernel identifier for expert-indexed native K-quant MoE `gather_qmv` (`L190.C`).
pub const ID_GATHER_QMV_KQUANT: KernelId = KernelId::new("gather_qmv_kquant");
/// Kernel identifier for expert-indexed native K-quant MoE fused `SwiGLU` `down_proj` (`L190.C`).
pub const ID_SWIGLU_DOWN_KQUANT: KernelId = KernelId::new("swiglu_down_proj_kquant");
/// WGSL entry point for `gather_qmv_kquant_kernel`.
pub const GATHER_QMV_KQUANT_ENTRY: &str = "gather_qmv_kquant_kernel";
/// WGSL entry point for `swiglu_down_proj_kquant_kernel`.
pub const SWIGLU_DOWN_KQUANT_ENTRY: &str = "swiglu_down_proj_kquant_kernel";

const MAX_GRID_DIM_X: u32 = 65_535;
const BYTES_PER_U32: usize = 4;

/// Push constants of `moe_kquant.tmpl.wgsl` (`32` bytes, 16-byte WebGPU uniform aligned, `L190.C`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MoeKquantParams {
    /// Output row count (`N`; bit 31 = accumulate flag).
    pub out_features: u32,
    /// Reduction dimension (`K`, positive multiple of block elements).
    pub in_features: u32,
    /// Number of routed slots (`wid.y < top_k`).
    pub top_k: u32,
    /// Total stacked experts in `w_q` (bounds `expert_indices[k]`).
    pub num_experts: u32,
    /// Aligned `u32` word stride between consecutive experts in `w_q`.
    pub expert_stride_words: u32,
    /// Uniform 16-byte alignment padding word 0.
    pub pad0: u32,
    /// Uniform 16-byte alignment padding word 1.
    pub pad1: u32,
    /// Uniform 16-byte alignment padding word 2.
    pub pad2: u32,
}

/// Geometry of a single stacked native K-quant MoE dispatch (`L190.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeKquantDispatchDims {
    /// Output rows per expert (`N`).
    pub out_features: usize,
    /// Input columns per expert (`K`).
    pub in_features: usize,
    /// Active routed slots (`top_k` or `1` for shared/single matrix).
    pub slots: usize,
    /// Total experts stored in the stacked weight buffer (`>= 1`).
    pub num_experts: usize,
    /// Aligned `u32` word stride between consecutive experts (`0` when `num_experts == 1`).
    pub expert_stride_words: usize,
}

fn scalar_for_dtype(dtype: DType) -> Result<shader::moe_kquant::Scalar> {
    match dtype {
        DType::F32 => Ok(shader::moe_kquant::Scalar::F32),
        DType::F16 => Ok(shader::moe_kquant::Scalar::F16),
        other => Err(Error::InvalidDType(format!(
            "MoE K-quant kernels support only F32 and F16 scalar dtypes, got {other}"
        ))),
    }
}

fn checked_bytes_u64(count: usize, elem_bytes: usize, label: &str) -> Result<u64> {
    let bytes = count.checked_mul(elem_bytes).ok_or_else(|| {
        Error::InvalidShape(format!("MoE K-quant {label} byte count overflows usize"))
    })?;
    u64::try_from(bytes).map_err(|e| {
        Error::InvalidShape(format!("MoE K-quant {label} byte count overflows u64: {e}"))
    })
}

fn compile_moe_kquant_kernel(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
    is_swiglu_down: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let (layout, _block_elems, _bytes_per_block) = KquantLayout::for_gguf_block_scheme(scheme)?;
    let scalar = scalar_for_dtype(dtype)?;
    let subgroup =
        device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;
    let tpl = shader::moe_kquant::Params::builder()
        .scalar(scalar)
        .workgroup_size(QMV_KQUANT_WORKGROUP_SIZE)
        .rows_per_wg(QMV_KQUANT_ROWS_PER_WG)
        .subgroup(subgroup)
        .is_swiglu_down(is_swiglu_down)
        .sub_bits(layout.sub_bits)
        .high_bits(layout.high_bits)
        .scale_bits(layout.scale_bits)
        .has_min(layout.has_min)
        .lut(layout.lut)
        .build()
        .template();
    let (id, entry) = if is_swiglu_down {
        (ID_SWIGLU_DOWN_KQUANT, SWIGLU_DOWN_KQUANT_ENTRY)
    } else {
        (ID_GATHER_QMV_KQUANT, GATHER_QMV_KQUANT_ENTRY)
    };
    let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, entry, Some(&tpl), None);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles `gather_qmv_kquant_kernel` for stacked native K-quant routed `gate`/`up` (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] on unsupported scheme/dtype or [`Error::Compute`] on compilation failure.
pub fn compile_gather_qmv_kquant_kernel(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_moe_kquant_kernel(device, scheme, dtype, false)
}

/// Compiles `swiglu_down_proj_kquant_kernel` for stacked/shared native K-quant fused `SwiGLU` `down_proj` (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] on unsupported scheme/dtype or [`Error::Compute`] on compilation failure.
pub fn compile_swiglu_down_kquant_kernel(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_moe_kquant_kernel(device, scheme, dtype, true)
}

/// Computes the 2D multi-row dispatch grid `(ceil(out_features / 4), slots, 1)` for `moe_kquant` (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `ceil(out_features / 4)` exceeds `65_535`.
pub fn moe_kquant_dispatch_grid(out_features: u32, slots: u32) -> Result<Dispatch> {
    let wgs_x = out_features.div_ceil(QMV_KQUANT_ROWS_PER_WG);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "moe_kquant row workgroups ({wgs_x}) exceed MAX_GRID_DIM_X ({MAX_GRID_DIM_X})"
        )));
    }
    Ok(Dispatch::new(wgs_x, slots, 1))
}

fn validate_moe_kquant_common(
    scheme: WeightScheme,
    dims: MoeKquantDispatchDims,
    bank: Option<(usize, usize)>,
    expert_indices: &dyn Binding,
    w_q: &dyn Binding,
    out_y: &dyn Binding,
    elem_bytes: usize,
) -> Result<(MoeKquantParams, Dispatch)> {
    if dims.num_experts == 0 {
        return Err(Error::InvalidShape(
            "moe_kquant requires num_experts >= 1".to_owned(),
        ));
    }
    let (bank_base, bank_count, stored_experts) = match bank {
        Some((base, count)) => {
            let end = base.checked_add(count).ok_or_else(|| {
                Error::InvalidShape("moe_kquant bank range overflows usize".to_owned())
            })?;
            if count == 0 || end > dims.num_experts {
                return Err(Error::InvalidShape(format!(
                    "moe_kquant bank ({base}..{end}) outside 0..{}",
                    dims.num_experts
                )));
            }
            (base, count, count)
        }
        None => (0, 0, dims.num_experts),
    };
    let expert_words = kquant_weight_words(scheme, dims.out_features, dims.in_features)?;
    if stored_experts > 1 && dims.expert_stride_words < expert_words {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} expert_stride_words ({}) < expert_words ({expert_words})",
            dims.expert_stride_words
        )));
    }
    let need_total_words = if stored_experts == 1 {
        expert_words
    } else {
        stored_experts
            .saturating_sub(1)
            .checked_mul(dims.expert_stride_words)
            .and_then(|base| base.checked_add(expert_words))
            .ok_or_else(|| {
                Error::InvalidShape("moe_kquant stacked w_q word count overflows usize".to_owned())
            })?
    };
    let need_w_bytes = checked_bytes_u64(need_total_words, BYTES_PER_WORD, "w_q")?;
    if w_q.size_bytes() < need_w_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} stacked w_q binding holds {} bytes, need {need_w_bytes} for {stored_experts} experts of ({}, {})",
            w_q.size_bytes(),
            dims.out_features,
            dims.in_features
        )));
    }
    let need_idx_bytes = checked_bytes_u64(dims.slots, BYTES_PER_U32, "expert_indices")?;
    if expert_indices.size_bytes() < need_idx_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} expert_indices binding holds {} bytes, need {need_idx_bytes} for slots={}",
            expert_indices.size_bytes(),
            dims.slots
        )));
    }
    let out_elems = dims.slots.checked_mul(dims.out_features).ok_or_else(|| {
        Error::InvalidShape("moe_kquant out_y element count overflows usize".to_owned())
    })?;
    let need_out_bytes = checked_bytes_u64(out_elems, elem_bytes, "out_y")?;
    if out_y.size_bytes() < need_out_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} out_y binding holds {} bytes, need {need_out_bytes} for slots={} out_features={}",
            out_y.size_bytes(),
            dims.slots,
            dims.out_features
        )));
    }
    let to_u32 = |v: usize, what: &str| {
        u32::try_from(v).map_err(|e| Error::InvalidShape(format!("{what} overflows u32: {e}")))
    };
    let out_u32 = to_u32(dims.out_features, "out_features")?;
    let in_u32 = to_u32(dims.in_features, "in_features")?;
    let slots_u32 = to_u32(dims.slots, "slots")?;
    let num_experts_u32 = to_u32(dims.num_experts, "num_experts")?;
    let stride_u32 = to_u32(dims.expert_stride_words, "expert_stride_words")?;
    let bank_base_u32 = to_u32(bank_base, "bank_base")?;
    let bank_count_u32 = to_u32(bank_count, "bank_count")?;
    let grid = moe_kquant_dispatch_grid(out_u32, slots_u32)?;
    let params = MoeKquantParams {
        out_features: out_u32,
        in_features: in_u32,
        top_k: slots_u32,
        num_experts: num_experts_u32,
        expert_stride_words: stride_u32,
        pad0: bank_base_u32,
        pad1: bank_count_u32,
        pad2: 0,
    };
    Ok((params, grid))
}

/// Records multi-row `gather_qmv_kquant_kernel` onto `stream` over stacked native K-quant experts (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on binding/dimension mismatch or [`Error::Compute`] on recording failure.
pub fn record_gather_qmv_kquant_bindings(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    scheme: WeightScheme,
    dims: MoeKquantDispatchDims,
) -> Result<()> {
    record_gather_qmv_kquant_windowed(stream, kernel, bindings, scheme, dims, None, false)
}

/// Records multi-row `gather_qmv_kquant_kernel` with optional multi-bank `(bank_base, bank_count)`
/// windowing and optional per-slot input activation indexing (`in_x[k * in_features..]`, `L200`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on binding/dimension mismatch or [`Error::Compute`] on recording failure.
pub fn record_gather_qmv_kquant_windowed(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (in_x, expert_indices, w_q, out_y): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    scheme: WeightScheme,
    dims: MoeKquantDispatchDims,
    bank: Option<(usize, usize)>,
    per_slot_input: bool,
) -> Result<()> {
    let elem_bytes = kquant_scalar_bytes(kernel);
    let act_elems = if per_slot_input {
        dims.slots.checked_mul(dims.in_features).ok_or_else(|| {
            Error::InvalidShape("moe_kquant per-slot in_x count overflows usize".to_owned())
        })?
    } else {
        dims.in_features
    };
    let required_act_bytes = checked_bytes_u64(act_elems, elem_bytes, "in_x")?;
    if in_x.size_bytes() < required_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} in_x binding holds {} bytes, need {required_act_bytes} for act_elems={act_elems}",
            in_x.size_bytes(),
        )));
    }
    let (mut params, grid) =
        validate_moe_kquant_common(scheme, dims, bank, expert_indices, w_q, out_y, elem_bytes)?;
    params.pad2 = u32::from(per_slot_input);
    if params.out_features == 0 || params.top_k == 0 {
        return Ok(());
    }
    stream
        .dispatch_pushed(kernel, grid, &[in_x, expert_indices, w_q, out_y], &params)
        .map_err(|e| super::device_error(&e))
}

/// Records multi-row `swiglu_down_proj_kquant_kernel` onto `stream` over stacked/shared native K-quant weights (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on binding/dimension mismatch or [`Error::Compute`] on recording failure.
pub fn record_swiglu_down_kquant_bindings(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (gate, up, expert_indices, w_q, out_y): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
    scheme: WeightScheme,
    dims: MoeKquantDispatchDims,
) -> Result<()> {
    let elem_bytes = kquant_scalar_bytes(kernel);
    let act_elems = dims.slots.checked_mul(dims.in_features).ok_or_else(|| {
        Error::InvalidShape("moe_kquant gate/up element count overflows usize".to_owned())
    })?;
    let need_act_bytes = checked_bytes_u64(act_elems, elem_bytes, "gate/up")?;
    if gate.size_bytes() < need_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} gate binding holds {} bytes, need {need_act_bytes} for slots={} in_features={}",
            gate.size_bytes(),
            dims.slots,
            dims.in_features
        )));
    }
    if up.size_bytes() < need_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} up binding holds {} bytes, need {need_act_bytes} for slots={} in_features={}",
            up.size_bytes(),
            dims.slots,
            dims.in_features
        )));
    }
    let (params, grid) =
        validate_moe_kquant_common(scheme, dims, None, expert_indices, w_q, out_y, elem_bytes)?;
    if params.out_features == 0 || params.top_k == 0 {
        return Ok(());
    }
    stream
        .dispatch_pushed(
            kernel,
            grid,
            &[gate, up, expert_indices, w_q, out_y],
            &params,
        )
        .map_err(|e| super::device_error(&e))
}

#[cfg(test)]
mod tests {
    use gpu_compute::TypedBuffer;

    use super::*;

    #[derive(Debug)]
    struct DummyMoeKquantKernel;

    impl ComputeKernel for DummyMoeKquantKernel {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn id(&self) -> KernelId {
            ID_GATHER_QMV_KQUANT
        }

        fn workgroup_size(&self) -> [u32; 3] {
            [QMV_KQUANT_WORKGROUP_SIZE, 1, 1]
        }

        fn bindings(&self) -> &[gpu_compute::reflect::BindingInfo] {
            &[]
        }

        fn binding_count(&self) -> usize {
            4
        }

        fn push_constant_size(&self) -> u32 {
            32
        }
    }

    #[test]
    fn test_moe_kquant_binding_validation_rejects_undersized_buffers() -> Result<()> {
        const OUT_F: usize = 8;
        const IN_F: usize = 256;
        const SLOTS: usize = 2;
        const NUM_EXPERTS: usize = 4;
        let dev: Arc<dyn ComputeDevice> = Arc::new(crate::CpuDevice::new());
        let exp_words = kquant_weight_words(WeightScheme::Q4K, OUT_F, IN_F)?;
        let stride_words = exp_words.next_multiple_of(64);
        let dims = MoeKquantDispatchDims {
            out_features: OUT_F,
            in_features: IN_F,
            slots: SLOTS,
            num_experts: NUM_EXPERTS,
            expert_stride_words: stride_words,
        };
        let x_ok = TypedBuffer::<f32>::storage(dev.as_ref(), IN_F)
            .map_err(|e| super::super::device_error(&e))?;
        let x_small = TypedBuffer::<f32>::storage(dev.as_ref(), IN_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let act_ok = TypedBuffer::<f32>::storage(dev.as_ref(), SLOTS * IN_F)
            .map_err(|e| super::super::device_error(&e))?;
        let act_small = TypedBuffer::<f32>::storage(dev.as_ref(), SLOTS * IN_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let idx_ok = TypedBuffer::<u32>::storage(dev.as_ref(), SLOTS)
            .map_err(|e| super::super::device_error(&e))?;
        let idx_small = TypedBuffer::<u32>::storage(dev.as_ref(), SLOTS - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let w_ok = TypedBuffer::<u32>::storage(dev.as_ref(), NUM_EXPERTS * stride_words)
            .map_err(|e| super::super::device_error(&e))?;
        let out_ok = TypedBuffer::<f32>::storage(dev.as_ref(), SLOTS * OUT_F)
            .map_err(|e| super::super::device_error(&e))?;
        let out_small = TypedBuffer::<f32>::storage(dev.as_ref(), SLOTS * OUT_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let mut stream = CommandStream::recording(Arc::clone(&dev))
            .map_err(|e| super::super::device_error(&e))?;
        let kernel = DummyMoeKquantKernel;

        let err_x = record_gather_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_small, &idx_ok, &w_ok, &out_ok),
            WeightScheme::Q4K,
            dims,
        )
        .expect_err("undersized in_x must fail");
        assert!(matches!(err_x, Error::InvalidShape(_)));

        let err_idx = record_gather_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_ok, &idx_small, &w_ok, &out_ok),
            WeightScheme::Q4K,
            dims,
        )
        .expect_err("undersized expert_indices must fail");
        assert!(matches!(err_idx, Error::InvalidShape(_)));

        let err_out = record_gather_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_ok, &idx_ok, &w_ok, &out_small),
            WeightScheme::Q4K,
            dims,
        )
        .expect_err("undersized out_y must fail");
        assert!(matches!(err_out, Error::InvalidShape(_)));

        let err_gate = record_swiglu_down_kquant_bindings(
            &mut stream,
            &kernel,
            (&act_small, &act_ok, &idx_ok, &w_ok, &out_ok),
            WeightScheme::Q4K,
            dims,
        )
        .expect_err("undersized gate must fail");
        assert!(matches!(err_gate, Error::InvalidShape(_)));

        let err_up = record_swiglu_down_kquant_bindings(
            &mut stream,
            &kernel,
            (&act_ok, &act_small, &idx_ok, &w_ok, &out_ok),
            WeightScheme::Q4K,
            dims,
        )
        .expect_err("undersized up must fail");
        assert!(matches!(err_up, Error::InvalidShape(_)));
        Ok(())
    }
}
