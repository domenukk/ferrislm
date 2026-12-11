//! Tiled 4-bit GEMM, integer dot-product `MMQ`, and lossless `Affine8` `dequant_affine8 + gemm_f32`
//! recording shared by the batched prefill paths (`L170.B.2`, `L172.C.1`).

mod lora_and_split;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "vulkan"))]
mod tests;

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_model::{
    model::{
        Model,
        graph_weights::{
            DeviceQuantWeights, QuantScaleBiasBuffers, get_or_compile_dequant_affine8_kernel,
            get_or_compile_gemm_affine8_tiled_kernel, lookup_affine8_buffer_group_size,
            lookup_kquant_buffer_scheme,
        },
    },
    modules::{QuantLinear, QuantScaleBiasBindings, RepackedTiles},
};
use flm_ops::{
    coop_matrix_qmm::{
        COOP_MATRIX_TILE_M, COOP_MATRIX_TILE_N, GpuFamilyFastPath, HotKernelOp,
        can_record_coop_matrix_packed, record_coop_matrix_fast_packed_bindings,
        record_coop_matrix_fast_separate_bindings, resolve_hot_kernel_fast_path,
        supports_any_coop_matrix_fast_path,
    },
    kernels::{
        affine8::{DequantAffine8Params, GEMM_AFFINE8_TILED_K_ALIGN, dequant_affine8_dispatch},
        elementwise::ElementwiseParams,
        gemm::{
            GEMM_TILE_M, GEMM_TILE_N, GEMM_TILED_M, GEMM_TILED_M16_M, GEMM_TILED_M16_MAX_ROWS,
            GEMM_TILED_M16_N, GEMM_TILED_M24_M, GEMM_TILED_M24_MAX_ROWS, GEMM_TILED_M24_N,
            GEMM_TILED_M32_MAX_ROWS, GEMM_TILED_M48_M, GEMM_TILED_M48_MAX_ROWS, GEMM_TILED_M48_N,
            GEMM_TILED_N, GemmParams,
        },
        gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout},
        q8_1::{Q8_1_BLOCK_ELEMS, QUANTIZE_Q8_1_WORKGROUP_SIZE, QuantizeQ8_1Params},
        qgemm::{MMQ_TILE_M, MMQ_TILE_N, MmqBlockFormat, MmqParams, QUANT_GROUP_SIZE},
        qmv_kquant::{
            KquantLayout, MMQ_KQUANT_TILE_M, MMQ_KQUANT_TILE_N, MmqKquantParams,
            compile_mmq_kquant_kernel, kquant_row_bytes, mmq_kquant_scratch_words,
        },
    },
    metal_simdgroup::{can_record_metal_simdgroup_packed, record_metal_simdgroup_auto_bindings},
    registry::{
        KernelRegistry, MatmulPlan, MatmulProjectionKind, SMALL_M_MAX,
        active_matmul_projection_kind, record_gpu_matmul_plan_selected,
    },
};
use gpu_compute::{
    Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel, DeviceError, Dispatch,
};
pub(crate) use lora_and_split::{
    aligned_lora_slot_stride, max_lora_rank, prewarm_split_kernels, record_batched_lora_delta,
    record_batched_lora_group, record_split_gqa_qkv, record_split_kda_in_proj,
};

use crate::decode::helpers::map_compute_error;

/// Packed 4-bit nibbles per `u32` weight word.
const NIBBLES_PER_WORD: usize = 8;
const ACCUM_FLAG_BIT: u32 = 0x8000_0000;
const M48_SMALL_N_TILE_CAP: u32 = 24;
const SUPPORTED_AFFINE8_GEMM_GROUPS: [usize; 5] = [4, 8, 16, 32, 64];
pub(super) const GEMM_UNIT_SCALE: f32 = 1.0;
pub(super) const GEMM_ZERO_SCALE: f32 = 0.0;
const ERR_GEMM_DIM: &str = "GEMM dim";
const ERR_KQUANT_CACHE_POISONED: &str = "mmq_kquant kernel cache poisoned";
const BYTES_PER_U32: usize = size_of::<u32>();
const MIN_STORAGE_OFFSET_ALIGN_BYTES: usize = 16;

/// Returns the device storage-buffer offset alignment in bytes (at least 16 B), logging if the
/// platform reports a value exceeding `usize::MAX`.
#[must_use]
pub(crate) fn min_storage_offset_alignment_bytes(device: &dyn ComputeDevice) -> usize {
    let raw = device.caps().min_storage_buffer_offset_alignment;
    match usize::try_from(raw) {
        Ok(val) => val.max(MIN_STORAGE_OFFSET_ALIGN_BYTES),
        Err(err) => {
            tracing::warn!(
                raw_align = raw,
                error = %err,
                "Device min_storage_buffer_offset_alignment overflows usize; falling back to minimum alignment"
            );
            MIN_STORAGE_OFFSET_ALIGN_BYTES
        }
    }
}

static BATCHED_KQUANT_GEMMS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of batched `M > 1` GGUF native K-quant GEMMs recorded through `mmq_kquant` (`L188.D`).
#[must_use]
pub fn batched_kquant_gemms_total() -> u64 {
    BATCHED_KQUANT_GEMMS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Resets [`batched_kquant_gemms_total`] to zero (`L188.D`).
pub fn reset_batched_kquant_gemms_total() {
    BATCHED_KQUANT_GEMMS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Returns `true` when `linear` stores native GGUF K-quant / block-quant weights (`RepackedTiles::Kquant`).
#[must_use]
pub(crate) fn is_kquant_linear(linear: &QuantLinear) -> bool {
    matches!(linear.repacked_tile_4x8(), Some(RepackedTiles::Kquant(_)))
        || linear
            .device_weights
            .as_ref()
            .and_then(|dw| lookup_kquant_buffer_scheme(dw.as_ref()))
            .is_some()
}

/// Returns `true` when `scheme` and `in_features` are valid for batched GPU `mmq_kquant` GEMM (`L188.D`).
#[must_use]
pub(crate) fn kquant_shape_compatible(
    in_features: usize,
    scheme: flm_common::WeightScheme,
) -> bool {
    match KquantLayout::for_gguf_block_scheme(scheme) {
        Ok((_layout, block_elems, _bpb)) => {
            in_features > 0 && in_features.is_multiple_of(block_elems)
        }
        Err(err) => {
            tracing::trace!(?scheme, error = %err, "Weight scheme is not a batched mmq_kquant GGUF layout");
            false
        }
    }
}

/// Returns `true` when `group_size` and `in_features` are valid for lossless `Affine8` GPU GEMM.
#[must_use]
pub(crate) fn affine8_group_shape_compatible(in_features: usize, group_size: usize) -> bool {
    in_features > 0
        && SUPPORTED_AFFINE8_GEMM_GROUPS.contains(&group_size)
        && in_features.is_multiple_of(flm_quant::BYTES_PER_U32)
        && in_features.is_multiple_of(group_size)
}

/// `true` when `linear` fits the tiled `gemm_4bit` kernel (`Affine4`, `gs = 64`), the lossless
/// `dequant_affine8 + gemm_f32` path (`Affine8`), or native GGUF `mmq_kquant` (`Kquant`, `L188.D`).
#[must_use]
pub(crate) fn gemm_compatible(linear: &QuantLinear) -> bool {
    if let Some(RepackedTiles::Kquant(mat)) = linear.repacked_tile_4x8() {
        return kquant_shape_compatible(linear.in_features, mat.scheme);
    }
    if let Some(scheme) = linear
        .device_weights
        .as_ref()
        .and_then(|dw| lookup_kquant_buffer_scheme(dw.as_ref()))
    {
        return kquant_shape_compatible(linear.in_features, scheme);
    }
    if let Some(RepackedTiles::Affine8(mat)) = linear.repacked_tile_4x8() {
        return affine8_group_shape_compatible(linear.in_features, mat.group_size);
    }
    if let Some(group_size) = linear
        .device_weights
        .as_ref()
        .and_then(|dw| lookup_affine8_buffer_group_size(dw.as_ref()))
    {
        return affine8_group_shape_compatible(linear.in_features, group_size);
    }
    !linear.is_non_affine4()
        && linear.in_features > 0
        && linear.group_size == QUANT_GROUP_SIZE
        && linear.in_features.is_multiple_of(QUANT_GROUP_SIZE)
}

/// Packed weight words and scale/bias bindings of one `gemm` weight operand.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmWeights<'a> {
    w_q: &'a dyn Binding,
    sb: QuantScaleBiasBindings<'a>,
}

impl<'a> From<&'a DeviceQuantWeights> for GemmWeights<'a> {
    fn from(weights: &'a DeviceQuantWeights) -> Self {
        Self {
            w_q: weights.w_q.as_ref(),
            sb: match &weights.scale_bias {
                QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                    QuantScaleBiasBindings::PackedBf16x2(packed_sb.as_ref())
                }
                QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
                    QuantScaleBiasBindings::SeparateF32 { scales, biases }
                }
                QuantScaleBiasBuffers::Mxfp4ScalesE8m0(scales) => {
                    QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales.as_ref())
                }
            },
        }
    }
}

#[derive(Debug)]
enum WeightRowsScaleBias<'a> {
    PackedBf16x2(BindingSlice<'a>),
    SeparateF32 {
        scales: BindingSlice<'a>,
        biases: BindingSlice<'a>,
    },
}

/// Output rows `start .. start + count` of a quantised `[n, k]` weight matrix, bound in place.
#[derive(Debug)]
pub(crate) struct WeightRows<'a> {
    w_q: BindingSlice<'a>,
    sb: WeightRowsScaleBias<'a>,
}

impl<'a> WeightRows<'a> {
    /// Bind rows `start .. start + count` of `weights`.
    pub(crate) fn new(
        weights: &'a DeviceQuantWeights,
        (start, count): (usize, usize),
        k: usize,
        alignment: u64,
    ) -> Result<Option<Self>, DeviceError> {
        if let Some(scheme) = weights.kquant_scheme() {
            let row_bytes = match kquant_row_bytes(scheme, k) {
                Ok(bytes) => bytes,
                Err(err) => {
                    tracing::warn!(
                        ?scheme,
                        k,
                        error = %err,
                        "K-quant WeightRows slice incompatible with kquant_row_bytes; falling back"
                    );
                    return Ok(None);
                }
            };
            if !row_bytes.is_multiple_of(BYTES_PER_U32) {
                return Ok(None);
            }
            let start_bytes = match u64::try_from(start.saturating_mul(row_bytes)) {
                Ok(bytes) => bytes,
                Err(err) => {
                    tracing::warn!(
                        start,
                        row_bytes,
                        error = %err,
                        "K-quant WeightRows start offset overflows u64; falling back"
                    );
                    return Ok(None);
                }
            };
            if alignment > 0 && !start_bytes.is_multiple_of(alignment) {
                return Ok(None);
            }
            let words_per_row = row_bytes.div_euclid(BYTES_PER_U32);
            let QuantScaleBiasBuffers::SeparateF32 { scales, biases } = &weights.scale_bias else {
                return Ok(None);
            };
            return Ok(Some(Self {
                w_q: BindingSlice::elements(
                    weights.w_q.as_ref(),
                    start * words_per_row,
                    count * words_per_row,
                )?,
                sb: WeightRowsScaleBias::SeparateF32 {
                    scales: BindingSlice::elements(scales, 0, scales.len().min(1))?,
                    biases: BindingSlice::elements(biases, 0, biases.len().min(1))?,
                },
            }));
        }
        let (words_per_row, groups_per_row) = match weights.affine8_group_size() {
            Some(gs) => (
                k.div_euclid(flm_quant::BYTES_PER_U32),
                k.div_euclid(gs.max(1)),
            ),
            None => (
                k.div_euclid(NIBBLES_PER_WORD),
                k.div_euclid(QUANT_GROUP_SIZE),
            ),
        };
        let aligned = |elements: usize| match u64::try_from(elements.saturating_mul(BYTES_PER_U32))
        {
            Ok(bytes) => alignment == 0 || bytes.is_multiple_of(alignment),
            Err(err) => {
                tracing::warn!(
                    elements,
                    error = %err,
                    "WeightRows element byte offset overflows u64"
                );
                false
            }
        };
        if !aligned(start * words_per_row) || !aligned(start * groups_per_row) {
            return Ok(None);
        }
        let sb = match &weights.scale_bias {
            QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                WeightRowsScaleBias::PackedBf16x2(BindingSlice::elements(
                    packed_sb.as_ref(),
                    start * groups_per_row,
                    count * groups_per_row,
                )?)
            }
            QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
                WeightRowsScaleBias::SeparateF32 {
                    scales: BindingSlice::elements(
                        scales,
                        start * groups_per_row,
                        count * groups_per_row,
                    )?,
                    biases: BindingSlice::elements(
                        biases,
                        start * groups_per_row,
                        count * groups_per_row,
                    )?,
                }
            }
            QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => return Ok(None),
        };
        Ok(Some(Self {
            w_q: BindingSlice::elements(
                weights.w_q.as_ref(),
                start * words_per_row,
                count * words_per_row,
            )?,
            sb,
        }))
    }

    /// The bound rows as a GEMM weight operand.
    pub(crate) fn gemm(&self) -> GemmWeights<'_> {
        GemmWeights {
            w_q: &self.w_q,
            sb: match &self.sb {
                WeightRowsScaleBias::PackedBf16x2(packed_sb) => {
                    QuantScaleBiasBindings::PackedBf16x2(packed_sb)
                }
                WeightRowsScaleBias::SeparateF32 { scales, biases } => {
                    QuantScaleBiasBindings::SeparateF32 { scales, biases }
                }
            },
        }
    }
}

/// Record `output[m, n] = input[m, k] · W[n, k]ᵀ` for `Affine4` or lossless `Affine8` `W`.
pub(crate) fn record_gemm_4bit(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (input, weights, output): (&dyn Binding, GemmWeights<'_>, &dyn Binding),
    (m, n, k): (usize, usize, usize),
) -> flm_common::Result<()> {
    record_gemm_4bit_accum(
        cmd,
        model,
        kernels,
        (input, weights, output),
        (m, n, k),
        false,
    )
}

struct CachedMmqKquantEntry {
    device: Weak<dyn ComputeDevice>,
    scheme: flm_common::WeightScheme,
    dtype: flm_common::DType,
    kernel: Weak<dyn ComputeKernel>,
}

fn get_or_compile_mmq_kquant_kernel(
    device: &Arc<dyn ComputeDevice>,
    scheme: flm_common::WeightScheme,
    dtype: flm_common::DType,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedMmqKquantEntry>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_KQUANT_CACHE_POISONED}: {e}")))?;
        guard.retain(|e| e.device.strong_count() > 0 && e.kernel.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|e| {
                e.scheme == scheme
                    && e.dtype == dtype
                    && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device))
            })
            .and_then(|e| e.kernel.upgrade())
        {
            return Ok(hit);
        }
    }
    let compiled = compile_mmq_kquant_kernel(device.as_ref(), scheme, dtype, false)?;
    let mut guard = mutex
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_KQUANT_CACHE_POISONED}: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0 && e.kernel.strong_count() > 0);
    guard.push(CachedMmqKquantEntry {
        device: Arc::downgrade(device),
        scheme,
        dtype,
        kernel: Arc::downgrade(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

fn record_gemm_plan_trace(kind: MatmulProjectionKind, m: usize, plan: MatmulPlan) {
    if !flm_model::modules::is_bypass_record_qmv_plan() {
        record_gpu_matmul_plan_selected(kind, m, plan);
    }
}

fn aligned_u32_offset(device: &dyn ComputeDevice, min_words: usize) -> usize {
    let min_align = min_storage_offset_alignment_bytes(device);
    let align_words = min_align.div_ceil(BYTES_PER_U32).max(1);
    min_words.max(1).next_multiple_of(align_words)
}

fn dispatch_quantize_q8_1_into(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    input: &dyn Binding,
    out_q8: &dyn Binding,
    (m, k): (usize, usize),
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    let total_elems = m.saturating_mul(k);
    let num_blocks = total_elems.div_ceil(Q8_1_BLOCK_ELEMS);
    let q8_params = QuantizeQ8_1Params {
        num_elements: u32::try_from(total_elems)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))?,
        num_blocks: u32::try_from(num_blocks)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))?,
    };
    let q8_grid = Dispatch::x(
        q8_params
            .num_blocks
            .div_ceil(QUANTIZE_Q8_1_WORKGROUP_SIZE)
            .max(1),
    );
    cmd.barrier_compute().map_err(map)?;
    cmd.dispatch_with(
        kernels.quantize_q8_1.as_ref(),
        q8_grid,
        &[input, out_q8],
        bytemuck::bytes_of(&q8_params),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)
}

fn record_kquant_gemm_accum(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    scheme: flm_common::WeightScheme,
    (input, w_q, output): (&dyn Binding, &dyn Binding, &dyn Binding),
    (m, n, k, m_u32, n_u32, k_u32): (usize, usize, usize, u32, u32, u32),
    accumulate: bool,
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    let device = Arc::clone(cmd.device());
    let mmq_kernel = get_or_compile_mmq_kquant_kernel(&device, scheme, kernels.dtype)?;
    let q8_words = mmq_kquant_scratch_words(m, k);
    let mmq_params = MmqKquantParams {
        m: m_u32,
        n: n_u32,
        k: k_u32,
    };
    let grid = Dispatch::xy(
        n_u32.div_ceil(MMQ_KQUANT_TILE_N),
        m_u32.div_ceil(MMQ_KQUANT_TILE_M),
    );
    if accumulate {
        let total_out = m.saturating_mul(n);
        let total_u32 = u32::try_from(total_out)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))?;
        let add_wg = kernels.add.workgroup_size()[0].max(1);
        let add_params = ElementwiseParams {
            num_elements: total_u32,
            alpha: GEMM_ZERO_SCALE,
        };
        if device.caps().supports_aliased_storage_bindings {
            let tmp_off = aligned_u32_offset(device.as_ref(), q8_words);
            let combined = cmd
                .acquire_transient_storage::<u32>(tmp_off.saturating_add(total_out))
                .map_err(map)?;
            let q8_slice = BindingSlice::elements(&combined, 0, q8_words).map_err(map)?;
            let tmp_slice = BindingSlice::elements(&combined, tmp_off, total_out).map_err(map)?;
            dispatch_quantize_q8_1_into(cmd, model, kernels, input, &q8_slice, (m, k))?;
            cmd.dispatch_with(
                mmq_kernel.as_ref(),
                grid,
                &[&q8_slice, w_q, &tmp_slice],
                bytemuck::bytes_of(&mmq_params),
            )
            .map_err(map)?;
            cmd.barrier_compute().map_err(map)?;
            cmd.dispatch_with(
                kernels.add.as_ref(),
                Dispatch::linear(total_u32.div_ceil(add_wg)),
                &[&tmp_slice, output],
                bytemuck::bytes_of(&add_params),
            )
            .map_err(map)?;
            cmd.barrier_compute().map_err(map)?;
        } else {
            let q8_buf =
                gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), q8_words).map_err(map)?;
            let tmp_buf = gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), total_out)
                .map_err(map)?;
            dispatch_quantize_q8_1_into(cmd, model, kernels, input, &q8_buf, (m, k))?;
            cmd.dispatch_with(
                mmq_kernel.as_ref(),
                grid,
                &[&q8_buf, w_q, &tmp_buf],
                bytemuck::bytes_of(&mmq_params),
            )
            .map_err(map)?;
            cmd.barrier_compute().map_err(map)?;
            cmd.dispatch_with(
                kernels.add.as_ref(),
                Dispatch::linear(total_u32.div_ceil(add_wg)),
                &[&tmp_buf, output],
                bytemuck::bytes_of(&add_params),
            )
            .map_err(map)?;
            cmd.barrier_compute().map_err(map)?;
        }
    } else {
        let x_q8_buf = cmd
            .acquire_transient_storage::<u32>(q8_words)
            .map_err(map)?;
        let q8_slice = BindingSlice::elements(&x_q8_buf, 0, q8_words).map_err(map)?;
        dispatch_quantize_q8_1_into(cmd, model, kernels, input, &q8_slice, (m, k))?;
        cmd.dispatch_with(
            mmq_kernel.as_ref(),
            grid,
            &[&q8_slice, w_q, output],
            bytemuck::bytes_of(&mmq_params),
        )
        .map_err(map)?;
        cmd.barrier_compute().map_err(map)?;
    }
    BATCHED_KQUANT_GEMMS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    record_gemm_plan_trace(active_matmul_projection_kind(), m, MatmulPlan::IntegerMmq);
    Ok(())
}

pub(crate) const AFFINE8_DIRECT_BATCHED_QMV_MAX_M: u32 = 8;

fn record_affine8_gemm_accum(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    group_size: usize,
    (input, weights, output): (&dyn Binding, GemmWeights<'_>, &dyn Binding),
    (n, k, m_u32, n_u32, k_u32): (usize, usize, u32, u32, u32),
    accumulate: bool,
) -> flm_common::Result<()> {
    let QuantScaleBiasBindings::SeparateF32 { scales, biases } = weights.sb else {
        return Err(flm_common::Error::Config(
            "Affine8 batched GEMM requires SeparateF32 scale/bias bindings".to_owned(),
        ));
    };
    let map = |e: DeviceError| map_compute_error(model, &e);
    let is_cpu = cmd.device().as_any().is::<flm_ops::CpuDevice>();
    if !is_cpu && m_u32 <= AFFINE8_DIRECT_BATCHED_QMV_MAX_M {
        let (qmv_kernel, base_grid) =
            flm_model::model::graph_weights::get_or_compile_qmv_affine8_best(
                cmd.device().as_ref(),
                kernels.dtype,
                group_size,
                (n_u32, k_u32),
            )?;
        let params = flm_ops::kernels::affine8::QmvAffine8Params {
            out_features: if accumulate {
                n_u32 | ACCUM_FLAG_BIT
            } else {
                n_u32
            },
            in_features: k_u32,
        };
        let grid = Dispatch::new(base_grid.x, base_grid.y, m_u32);
        cmd.dispatch_with(
            qmv_kernel.as_ref(),
            grid,
            &[input, weights.w_q, scales, biases, output],
            bytemuck::bytes_of(&params),
        )
        .map_err(map)?;
        record_gemm_plan_trace(
            active_matmul_projection_kind(),
            m_u32 as usize,
            MatmulPlan::SmallMMmq,
        );
        return cmd.barrier_compute().map_err(map);
    }
    if !is_cpu && k.is_multiple_of(GEMM_AFFINE8_TILED_K_ALIGN) {
        let m_usize = m_u32 as usize;
        let use_m16 = m_usize <= GEMM_TILED_M16_MAX_ROWS;
        let tiled = get_or_compile_gemm_affine8_tiled_kernel(
            cmd.device().as_ref(),
            kernels.dtype,
            group_size,
            use_m16,
        )?;
        let params = GemmParams {
            m: m_u32,
            n: if accumulate {
                n_u32 | ACCUM_FLAG_BIT
            } else {
                n_u32
            },
            k: k_u32,
        };
        let (tile_n, tile_m) = if use_m16 {
            (GEMM_TILED_M16_N, GEMM_TILED_M16_M)
        } else {
            (GEMM_TILED_N, GEMM_TILED_M)
        };
        let grid = Dispatch::xy(n_u32.div_ceil(tile_n), m_u32.div_ceil(tile_m));
        cmd.dispatch_with(
            tiled.as_ref(),
            grid,
            &[input, weights.w_q, scales, biases, output],
            bytemuck::bytes_of(&params),
        )
        .map_err(map)?;
        record_gemm_plan_trace(
            active_matmul_projection_kind(),
            m_usize,
            MatmulPlan::HandTiledWgsl,
        );
        return cmd.barrier_compute().map_err(map);
    }
    let total_elems = n.saturating_mul(k);
    let total_u32 = u32::try_from(total_elems)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))?;
    let dequant_kernel =
        get_or_compile_dequant_affine8_kernel(cmd.device().as_ref(), kernels.dtype, group_size)?;
    let w_f32_scratch = cmd
        .acquire_transient_storage::<f32>(total_elems)
        .map_err(map)?;
    let w_f32_slice = BindingSlice::elements(&w_f32_scratch, 0, total_elems).map_err(map)?;
    cmd.barrier_compute().map_err(map)?;
    let deq_params = DequantAffine8Params {
        total_elements: total_u32,
        in_features: k_u32,
    };
    let deq_grid = dequant_affine8_dispatch(total_u32);
    cmd.dispatch_with(
        dequant_kernel.as_ref(),
        deq_grid,
        &[weights.w_q, scales, biases, &w_f32_slice],
        bytemuck::bytes_of(&deq_params),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)?;
    let gemm_params = GemmF32Params {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        layout_mode: GemmLayout::NT.as_u32(),
        alpha: GEMM_UNIT_SCALE,
        beta: if accumulate {
            GEMM_UNIT_SCALE
        } else {
            GEMM_ZERO_SCALE
        },
    };
    cmd.dispatch_with(
        kernels.gemm_f32.as_ref(),
        Dispatch::xy(
            n_u32.div_ceil(GEMM_F32_TILE_N),
            m_u32.div_ceil(GEMM_F32_TILE_M),
        ),
        &[input, &w_f32_slice, output],
        bytemuck::bytes_of(&gemm_params),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)
}

const fn is_vulkan_coop_fast_path(fast_path: GpuFamilyFastPath) -> bool {
    fast_path.uses_native_escape_hatch()
        && matches!(
            fast_path,
            GpuFamilyFastPath::VulkanCoopMat16 { .. }
                | GpuFamilyFastPath::VulkanCoopMat2Direct { .. }
        )
}

fn dispatch_mmq_kernel_bindings(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (q8_slice, w_q, sb, dst): (
        &dyn Binding,
        &dyn Binding,
        QuantScaleBiasBindings<'_>,
        &dyn Binding,
    ),
    grid: Dispatch,
    mmq_params: &MmqParams,
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    match sb {
        QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
            let mmq_packed = kernels.mmq_4bit_packed_kernel()?;
            cmd.dispatch_with(
                mmq_packed.as_ref(),
                grid,
                &[q8_slice, w_q, packed_sb, dst],
                bytemuck::bytes_of(mmq_params),
            )
            .map_err(map)
        }
        QuantScaleBiasBindings::SeparateF32 { scales, biases } => cmd
            .dispatch_with(
                kernels.mmq_4bit.as_ref(),
                grid,
                &[q8_slice, w_q, scales, biases, dst],
                bytemuck::bytes_of(mmq_params),
            )
            .map_err(map),
        QuantScaleBiasBindings::SlotPool { .. } | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => {
            Err(flm_common::Error::Config(
                "SlotPool and MXFP4 bindings are unsupported in dense Affine4 MMQ".to_owned(),
            ))
        }
    }
}

fn record_affine4_mmq_accum(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (input, w_q, sb, output): (
        &dyn Binding,
        &dyn Binding,
        QuantScaleBiasBindings<'_>,
        &dyn Binding,
    ),
    (m, n, k, params): (usize, usize, usize, GemmParams),
    accumulate: bool,
    trace_kind: MatmulProjectionKind,
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    let q8_words = mmq_kquant_scratch_words(m, k);
    let n_u32 = params.n & !ACCUM_FLAG_BIT;
    let mmq_params = MmqParams {
        m: params.m,
        n: n_u32,
        k: params.k,
        block_format: MmqBlockFormat::Affine4.as_u32(),
    };
    let grid = Dispatch::xy(n_u32.div_ceil(MMQ_TILE_N), params.m.div_ceil(MMQ_TILE_M));
    if accumulate {
        let total_out = m.saturating_mul(n);
        let tmp_off = aligned_u32_offset(cmd.device().as_ref(), q8_words);
        let combined = cmd
            .acquire_transient_storage::<u32>(tmp_off.saturating_add(total_out))
            .map_err(map)?;
        let q8_slice = BindingSlice::elements(&combined, 0, q8_words).map_err(map)?;
        let tmp_slice = BindingSlice::elements(&combined, tmp_off, total_out).map_err(map)?;
        dispatch_quantize_q8_1_into(cmd, model, kernels, input, &q8_slice, (m, k))?;
        dispatch_mmq_kernel_bindings(
            cmd,
            model,
            kernels,
            (&q8_slice, w_q, sb, &tmp_slice),
            grid,
            &mmq_params,
        )?;
        cmd.barrier_compute().map_err(map)?;
        let total_u32 = u32::try_from(total_out)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))?;
        let add_wg = kernels.add.workgroup_size()[0].max(1);
        let add_params = ElementwiseParams {
            num_elements: total_u32,
            alpha: GEMM_ZERO_SCALE,
        };
        cmd.dispatch_with(
            kernels.add.as_ref(),
            Dispatch::linear(total_u32.div_ceil(add_wg)),
            &[&tmp_slice, output],
            bytemuck::bytes_of(&add_params),
        )
        .map_err(map)?;
        cmd.barrier_compute().map_err(map)?;
    } else {
        let x_q8_buf = cmd
            .acquire_transient_storage::<u32>(q8_words)
            .map_err(map)?;
        let q8_slice = BindingSlice::elements(&x_q8_buf, 0, q8_words).map_err(map)?;
        dispatch_quantize_q8_1_into(cmd, model, kernels, input, &q8_slice, (m, k))?;
        dispatch_mmq_kernel_bindings(
            cmd,
            model,
            kernels,
            (&q8_slice, w_q, sb, output),
            grid,
            &mmq_params,
        )?;
        cmd.barrier_compute().map_err(map)?;
    }
    record_gemm_plan_trace(trace_kind, m, MatmulPlan::IntegerMmq);
    Ok(())
}

fn can_use_affine4_integer_mmq(
    caps: &gpu_compute::DeviceCaps,
    resolved_plan: MatmulPlan,
    m: usize,
    k: usize,
    accumulate: bool,
) -> bool {
    resolved_plan == MatmulPlan::IntegerMmq
        && m > SMALL_M_MAX
        && caps.has_integer_dot_product
        && k.is_multiple_of(QUANT_GROUP_SIZE)
        && (!accumulate || caps.supports_aliased_storage_bindings)
}

fn record_affine4_separate_gemm(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (resolved_plan, fast_path): (MatmulPlan, GpuFamilyFastPath),
    bindings @ [input, w_q, scales, biases, output]: [&dyn Binding; 5],
    (m, n, k, params): (usize, usize, usize, GemmParams),
    accumulate: bool,
) -> flm_common::Result<()> {
    let trace_kind = active_matmul_projection_kind();
    let device = Arc::clone(cmd.device());
    if matches!(
        resolved_plan,
        MatmulPlan::CoopMat16 | MatmulPlan::CoopMat2Direct
    ) && is_vulkan_coop_fast_path(fast_path)
        && !accumulate
        && can_record_coop_matrix_packed(device.as_ref(), (m, n, k, QUANT_GROUP_SIZE))
    {
        let actual = record_coop_matrix_fast_separate_bindings(
            cmd,
            &device,
            bindings,
            (m, n, k, QUANT_GROUP_SIZE),
        )?;
        record_gemm_plan_trace(trace_kind, m, actual);
        return Ok(());
    }
    if resolved_plan == MatmulPlan::SimdgroupMatrix8
        && can_record_metal_simdgroup_packed(device.as_ref(), (m, n, k, QUANT_GROUP_SIZE))
    {
        record_metal_simdgroup_auto_bindings(
            cmd,
            &device,
            &bindings,
            (m, n, k, QUANT_GROUP_SIZE),
            false,
            accumulate,
        )?;
        record_gemm_plan_trace(trace_kind, m, MatmulPlan::SimdgroupMatrix8);
        return Ok(());
    }
    if can_use_affine4_integer_mmq(cmd.device().caps(), resolved_plan, m, k, accumulate) {
        return record_affine4_mmq_accum(
            cmd,
            model,
            kernels,
            (
                input,
                w_q,
                QuantScaleBiasBindings::SeparateF32 { scales, biases },
                output,
            ),
            (m, n, k, params),
            accumulate,
            trace_kind,
        );
    }
    let n_u32 = params.n & !ACCUM_FLAG_BIT;
    let grid = Dispatch::xy(n_u32.div_ceil(GEMM_TILE_N), params.m.div_ceil(GEMM_TILE_M));
    cmd.dispatch_with(
        kernels.gemm_4bit.as_ref(),
        grid,
        &[input, w_q, scales, biases, output],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| map_compute_error(model, &e))?;
    record_gemm_plan_trace(trace_kind, m, MatmulPlan::HandTiledWgsl);
    Ok(())
}

fn record_affine4_packed_gemm(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (resolved_plan, fast_path): (MatmulPlan, GpuFamilyFastPath),
    (input, w_q, packed_sb, output): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    (m, n, k, params): (usize, usize, usize, GemmParams),
    accumulate: bool,
) -> flm_common::Result<()> {
    let trace_kind = active_matmul_projection_kind();
    let device = Arc::clone(cmd.device());
    if matches!(
        resolved_plan,
        MatmulPlan::CoopMat16 | MatmulPlan::CoopMat2Direct
    ) && is_vulkan_coop_fast_path(fast_path)
        && supports_any_coop_matrix_fast_path(device.as_ref())
        && m.is_multiple_of(COOP_MATRIX_TILE_M)
        && n.is_multiple_of(COOP_MATRIX_TILE_N)
        && k.is_multiple_of(QUANT_GROUP_SIZE)
    {
        let actual = record_coop_matrix_fast_packed_bindings(
            cmd,
            &device,
            [input, w_q, packed_sb, output],
            (m, n, k, QUANT_GROUP_SIZE),
            accumulate,
        )?;
        record_gemm_plan_trace(trace_kind, m, actual);
        return Ok(());
    }
    if resolved_plan == MatmulPlan::SimdgroupMatrix8
        && can_record_metal_simdgroup_packed(device.as_ref(), (m, n, k, QUANT_GROUP_SIZE))
    {
        record_metal_simdgroup_auto_bindings(
            cmd,
            &device,
            &[input, w_q, packed_sb, output],
            (m, n, k, QUANT_GROUP_SIZE),
            true,
            accumulate,
        )?;
        record_gemm_plan_trace(trace_kind, m, MatmulPlan::SimdgroupMatrix8);
        return Ok(());
    }
    if can_use_affine4_integer_mmq(cmd.device().caps(), resolved_plan, m, k, accumulate) {
        return record_affine4_mmq_accum(
            cmd,
            model,
            kernels,
            (
                input,
                w_q,
                QuantScaleBiasBindings::PackedBf16x2(packed_sb),
                output,
            ),
            (m, n, k, params),
            accumulate,
            trace_kind,
        );
    }
    let n_u32 = params.n & !ACCUM_FLAG_BIT;
    let m_u32 = params.m;
    let bindings: [&dyn Binding; 4] = [input, w_q, packed_sb, output];
    let recorded = if m <= GEMM_TILED_M16_MAX_ROWS
        || (m > GEMM_TILED_M32_MAX_ROWS
            && m <= GEMM_TILED_M48_MAX_ROWS
            && n_u32.div_ceil(GEMM_TILED_M48_N) < M48_SMALL_N_TILE_CAP)
    {
        let tiled = kernels.gemm_4bit_tiled_m16_pinned(cmd.device())?;
        let grid = Dispatch::xy(
            n_u32.div_ceil(GEMM_TILED_M16_N),
            m_u32.div_ceil(GEMM_TILED_M16_M),
        );
        cmd.dispatch_with(tiled.as_ref(), grid, &bindings, bytemuck::bytes_of(&params))
    } else if m <= GEMM_TILED_M24_MAX_ROWS {
        let tiled = kernels.gemm_4bit_tiled_m24_pinned(cmd.device())?;
        let grid = Dispatch::xy(
            n_u32.div_ceil(GEMM_TILED_M24_N),
            m_u32.div_ceil(GEMM_TILED_M24_M),
        );
        cmd.dispatch_with(tiled.as_ref(), grid, &bindings, bytemuck::bytes_of(&params))
    } else if m > GEMM_TILED_M32_MAX_ROWS && m <= GEMM_TILED_M48_MAX_ROWS {
        let tiled = kernels.gemm_4bit_tiled_m48_pinned(cmd.device())?;
        let grid = Dispatch::xy(
            n_u32.div_ceil(GEMM_TILED_M48_N),
            m_u32.div_ceil(GEMM_TILED_M48_M),
        );
        cmd.dispatch_with(tiled.as_ref(), grid, &bindings, bytemuck::bytes_of(&params))
    } else {
        let tiled = kernels.gemm_4bit_tiled_pinned(cmd.device())?;
        let grid = Dispatch::xy(n_u32.div_ceil(GEMM_TILED_N), m_u32.div_ceil(GEMM_TILED_M));
        cmd.dispatch_with(tiled.as_ref(), grid, &bindings, bytemuck::bytes_of(&params))
    };
    recorded.map_err(|e| map_compute_error(model, &e))?;
    record_gemm_plan_trace(trace_kind, m, MatmulPlan::HandTiledWgsl);
    Ok(())
}

/// Record `output[m, n] = input[m, k] · W[n, k]ᵀ` (or `+=` when `accumulate` is `true`).
pub(crate) fn record_gemm_4bit_accum(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    (input, weights, output): (&dyn Binding, GemmWeights<'_>, &dyn Binding),
    (m, n, k): (usize, usize, usize),
    accumulate: bool,
) -> flm_common::Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let dim = |v: usize| {
        u32::try_from(v)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_GEMM_DIM}: {e}")))
    };
    let m_u32 = dim(m)?;
    let n_u32 = dim(n)?;
    let k_u32 = dim(k)?;

    if let Some(scheme) = lookup_kquant_buffer_scheme(weights.w_q) {
        return record_kquant_gemm_accum(
            cmd,
            model,
            kernels,
            scheme,
            (input, weights.w_q, output),
            (m, n, k, m_u32, n_u32, k_u32),
            accumulate,
        );
    }
    if let Some(group_size) = lookup_affine8_buffer_group_size(weights.w_q) {
        return record_affine8_gemm_accum(
            cmd,
            model,
            kernels,
            group_size,
            (input, weights, output),
            (n, k, m_u32, n_u32, k_u32),
            accumulate,
        );
    }
    let params = GemmParams {
        m: m_u32,
        n: if accumulate {
            n_u32 | ACCUM_FLAG_BIT
        } else {
            n_u32
        },
        k: k_u32,
    };
    let registry_gemm = kernels.gemm_4bit.as_ref();
    if registry_gemm
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>()
    {
        let QuantScaleBiasBindings::SeparateF32 { scales, biases } = weights.sb else {
            return Err(flm_common::Error::Config(
                "CpuKernel gemm_4bit requires SeparateF32 scale/bias bindings".to_owned(),
            ));
        };
        let grid = Dispatch::xy(n_u32.div_ceil(GEMM_TILE_N), m_u32.div_ceil(GEMM_TILE_M));
        return cmd
            .dispatch_with(
                registry_gemm,
                grid,
                &[input, weights.w_q, scales, biases, output],
                bytemuck::bytes_of(&params),
            )
            .map_err(|e| map_compute_error(model, &e));
    }
    let resolved_plan = kernels.matmul_plan(
        m,
        flm_common::WeightScheme::Affine4 {
            group: QUANT_GROUP_SIZE,
        },
    );
    let (hot_op, hot_dim) = if m <= 1 {
        (HotKernelOp::QmvPackedLmHead, k)
    } else {
        (HotKernelOp::GatherQmmTiledGemm, n)
    };
    let fast_path = resolve_hot_kernel_fast_path(hot_op, cmd.device().caps(), m, hot_dim);
    match weights.sb {
        QuantScaleBiasBindings::PackedBf16x2(packed_sb) => record_affine4_packed_gemm(
            cmd,
            model,
            kernels,
            (resolved_plan, fast_path),
            (input, weights.w_q, packed_sb, output),
            (m, n, k, params),
            accumulate,
        ),
        QuantScaleBiasBindings::SeparateF32 { scales, biases } => record_affine4_separate_gemm(
            cmd,
            model,
            kernels,
            (resolved_plan, fast_path),
            [input, weights.w_q, scales, biases, output],
            (m, n, k, params),
            accumulate,
        ),
        QuantScaleBiasBindings::SlotPool { .. } | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => {
            Err(flm_common::Error::Config(
                "SlotPool and MXFP4 bindings are unsupported in dense record_gemm_4bit".to_owned(),
            ))
        }
    }
}
