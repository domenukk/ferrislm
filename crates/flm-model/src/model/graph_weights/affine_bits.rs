//! Cached arbitrary sub-byte MLX affine (`2`, `3`, `5`, and `6` bits) GPU kernel compilation,
//! ABA-safe buffer metadata registry, upload helpers, and command-stream dispatchers (`Track L201`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_ops::kernels::{
    SwigluDownProjParams,
    affine_bits::{
        AffineBitsKernelSpec, AffineBitsLayout, GatherQmvAffineBitsBindings, MoeAffineBitsDims,
        QmvAffineBitsBindings, QmvAffineBitsDims, SwigluDownAffineBitsBindings,
        compile_affine_bits_kernel, record_gather_qmv_affine_bits, record_qmv_affine_bits,
        record_swiglu_down_affine_bits,
    },
    qgemm::{
        GatherQmvParams, ID_GATHER_QMV_4BIT, ID_QMV_4BIT, ID_SWIGLU_DOWN_PROJ,
        QMV_OUT_FEATURES_MASK, SWIGLU_DOWN_ACCUMULATE_OUT_FLAG,
    },
};
use flm_quant::{
    AffineSubByteBits, num_groups, pack_u16_sb_words, packed_affine_bits_row_words,
    packed_affine_bits_sb_words,
};
use gpu_compute::{
    Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel, DeviceBuffer, TypedBuffer,
};

use super::{
    quant::{
        DeviceQuantWeights, QuantScaleBiasBuffers, U32_BYTES,
        affine8::{
            lookup_affine8_buffer_group_size, lookup_kquant_buffer_scheme,
            register_affine8_compute_device, resolve_live_device_weak,
        },
        compute_stacked_experts_per_bank, device_max_ssbo_binding_bytes, upload_expert_banks_with,
    },
    types::{
        QuantExtent, QuantSchemeTag, WeightRef, empty_weight, length_mismatch, unsupported,
        upload_failed,
    },
};
use crate::{
    model::{AttentionModule, MlpModule, Model},
    modules::{
        ProjDispatch, QuantProjBindings,
        linear::{QmvRecordBindings, QuantLinear, RepackedTiles},
    },
};

const SINGLE_DENSE_EXPERTS: usize = 1;
const SINGLE_TOKEN_BATCH: usize = 1;
const ZERO_EXPERT_OFFSET: usize = 0;
const NO_SWIGLU_CLAMP: f32 = 0.0_f32;
const QMV_PUSH_IN_FEATURES_RANGE: std::ops::Range<usize> = 4..8;
const QMV_PUSH_WORD_BYTES: usize = 4;

const ERR_EXPECTED_AFFINE_BITS_TILE: &str =
    "expected RepackedTiles::AffineBits for AffineBits upload";
const ERR_AFFINE_BITS_REQUIRES_SEPARATE_SB: &str =
    "AffineBits GPU dispatch requires separate packed scale/bias bindings";
const ERR_AFFINE_BITS_ACCUMULATE_UNSUPPORTED: &str =
    "AffineBits GPU kernel does not support accumulate_out high-bit flag";
const ERR_AFFINE_BITS_QMV_BINDINGS: &str = "AffineBits QMV dispatch requires 5 storage bindings";
const ERR_AFFINE_BITS_GATHER_BINDINGS: &str =
    "AffineBits gather_qmv dispatch requires 6 storage bindings";
const ERR_AFFINE_BITS_SWIGLU_DOWN_BINDINGS: &str =
    "AffineBits swiglu_down dispatch requires 7 storage bindings";
const ERR_AFFINE_BITS_PUSH_IN_FEATURES: &str =
    "AffineBits QMV push constants missing in_features field";
const ERR_AFFINE_BITS_GATHER_PUSH: &str =
    "AffineBits gather_qmv push constants failed GatherQmvParams decode";
const ERR_AFFINE_BITS_SWIGLU_PUSH: &str =
    "AffineBits swiglu_down push constants failed SwigluDownProjParams decode";
const ERR_AFFINE_BITS_DIM_OVERFLOW: &str = "AffineBits dispatch dimension conversion overflow";
const ERR_AFFINE_BITS_EXPERT_META_MISMATCH: &str =
    "stacked MoE AffineBits experts disagree on bit width, group size, or scale dtype";

/// Metadata registered alongside a device-resident `AffineBits` packed weight buffer (`Track L201`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AffineBitsBufferMeta {
    /// Sub-byte weight quantization bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
    /// `true` when packed `u16` scales/biases carry `BF16` bits; `false` for IEEE-754 `F16`.
    pub scales_bf16: bool,
    /// Input column count (`in_features`).
    pub in_features: usize,
    /// Output row count per matrix or expert (`out_features`).
    pub out_features: usize,
    /// Number of experts stored in this buffer (`1` for dense matrices, `>= 1` for stacked MoE banks).
    pub stored_experts: usize,
}

struct AffineBitsBindingRecord {
    offset_bytes: u64,
    size_bytes: u64,
    dev_buf: Weak<dyn DeviceBuffer>,
    meta: AffineBitsBufferMeta,
}

struct CachedAffineBitsKernel {
    device: Weak<dyn ComputeDevice>,
    spec: AffineBitsKernelSpec,
    kernel: Weak<dyn ComputeKernel>,
}

fn lock_affine_bits_registry() -> std::sync::MutexGuard<'static, Vec<AffineBitsBindingRecord>> {
    static REGISTRY: OnceLock<Mutex<Vec<AffineBitsBindingRecord>>> = OnceLock::new();
    match REGISTRY.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn lock_affine_bits_kernel_cache() -> std::sync::MutexGuard<'static, Vec<CachedAffineBitsKernel>> {
    static KERNELS: OnceLock<Mutex<Vec<CachedAffineBitsKernel>>> = OnceLock::new();
    match KERNELS.get_or_init(|| Mutex::new(Vec::new())).lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Registers a `TypedBuffer<u32>` holding `2`/`3`/`5`/`6`-bit `AffineBits` weights with its
/// [`AffineBitsBufferMeta`].
///
/// Keyed by [`Weak<dyn DeviceBuffer>`] plus `(offset_bytes, size_bytes)` via [`Weak::ptr_eq`] so
/// recycled heap addresses after drop can never alias, and dropped buffers are pruned automatically.
pub fn register_affine_bits_buffer(buf: &TypedBuffer<u32>, meta: AffineBitsBufferMeta) {
    let weak_buf = Arc::downgrade(buf.device_buffer());
    let offset_bytes = buf.offset_bytes();
    let size_bytes = buf.size_bytes();
    let mut guard = lock_affine_bits_registry();
    guard.retain(|rec| {
        rec.dev_buf.strong_count() > 0
            && !(Weak::ptr_eq(&rec.dev_buf, &weak_buf)
                && rec.offset_bytes == offset_bytes
                && rec.size_bytes == size_bytes)
    });
    guard.push(AffineBitsBindingRecord {
        offset_bytes,
        size_bytes,
        dev_buf: weak_buf,
        meta,
    });
}

/// Looks up `Some(AffineBitsBufferMeta)` if `binding` refers to a registered `AffineBits` weight
/// buffer (or sub-slice), pruning any dropped buffer records.
#[must_use]
pub fn lookup_affine_bits_buffer(binding: &dyn Binding) -> Option<AffineBitsBufferMeta> {
    let offset_bytes = binding.offset_bytes();
    let size_bytes = binding.size_bytes();
    let mut guard = lock_affine_bits_registry();
    guard.retain(|rec| rec.dev_buf.strong_count() > 0);
    guard
        .iter()
        .find(|rec| {
            rec.dev_buf
                .upgrade()
                .is_some_and(|live| core::ptr::addr_eq(Arc::as_ptr(&live), binding.buffer()))
                && offset_bytes >= rec.offset_bytes
                && offset_bytes.saturating_add(size_bytes)
                    <= rec.offset_bytes.saturating_add(rec.size_bytes)
        })
        .map(|rec| rec.meta)
}

/// Returns `true` when `w_q` is registered as any non-`Affine4` weight buffer (`AffineBits`,
/// `Affine8`, or `Kquant`), guarding 4-bit-only fast paths from touching it.
#[must_use]
pub fn is_non_affine4_weight_buffer(w_q: &dyn Binding) -> bool {
    lookup_affine_bits_buffer(w_q).is_some()
        || lookup_affine8_buffer_group_size(w_q).is_some()
        || lookup_kquant_buffer_scheme(w_q).is_some()
}

fn get_or_compile_affine_bits_cached(
    device: &dyn ComputeDevice,
    spec: AffineBitsKernelSpec,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let Some(dev_weak) = resolve_live_device_weak(device) else {
        return compile_affine_bits_kernel(device, spec, None);
    };
    {
        let mut guard = lock_affine_bits_kernel_cache();
        guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|c| Weak::ptr_eq(&c.device, &dev_weak) && c.spec == spec)
            .and_then(|c| c.kernel.upgrade())
        {
            return Ok(hit);
        }
    }
    let compiled = compile_affine_bits_kernel(device, spec, None)?;
    let mut guard = lock_affine_bits_kernel_cache();
    guard.retain(|c| c.device.strong_count() > 0 && c.kernel.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|c| Weak::ptr_eq(&c.device, &dev_weak) && c.spec == spec)
        .and_then(|c| c.kernel.upgrade())
    {
        return Ok(hit);
    }
    guard.push(CachedAffineBitsKernel {
        device: dev_weak,
        spec,
        kernel: Arc::downgrade(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Retrieves or compiles a cached dense `qmv_affine_bits` kernel (`LAYOUT = 0`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_qmv_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_affine_bits_cached(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::Qmv,
        },
    )
}

/// Retrieves or compiles a cached routed `MoE` `gather_qmv_affine_bits` kernel (`LAYOUT = 1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_gather_qmv_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_affine_bits_cached(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::GatherQmv,
        },
    )
}

/// Retrieves or compiles a cached fused clamped-`SwiGLU` `swiglu_down_affine_bits` kernel (`LAYOUT = 2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `group_size` is invalid or shader compilation fails.
pub fn get_or_compile_swiglu_down_affine_bits_kernel(
    device: &dyn ComputeDevice,
    bits: AffineSubByteBits,
    group_size: usize,
    scales_bf16: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    get_or_compile_affine_bits_cached(
        device,
        AffineBitsKernelSpec {
            bits,
            group_size,
            scales_bf16,
            layout: AffineBitsLayout::SwigluDown,
        },
    )
}

fn upload_packed_sb_u32_as_f32_buf(
    ctx: &dyn ComputeDevice,
    packed_words: &[u32],
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<f32>> {
    if packed_words.is_empty() {
        return Err(empty_weight(what));
    }
    let bytes = bytemuck::cast_slice::<u32, u8>(packed_words);
    TypedBuffer::<f32>::storage_from_bytes(ctx, bytes)
        .map_err(|err| upload_failed(what, bytes.len(), &err))
}

/// Uploads a single `RepackedTiles::AffineBits` matrix onto `ctx`, packing `u16` `BF16`/`F16`
/// scales and biases into `u32` pairs (`2` per word) and registering its [`AffineBitsBufferMeta`].
pub(super) fn upload_single_affine_bits_matrix(
    ctx: &dyn ComputeDevice,
    linear: &QuantLinear,
    extent: QuantExtent,
    (bits, group_size, scales_bf16): (AffineSubByteBits, usize, bool),
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let Some(RepackedTiles::AffineBits(mat)) = linear.repacked_tile_4x8() else {
        return Err(unsupported(what, ERR_EXPECTED_AFFINE_BITS_TILE));
    };
    if mat.w_q.len() != extent.words {
        return Err(length_mismatch(what, extent.words, mat.w_q.len()));
    }
    if mat.scales_f16.len() != extent.groups {
        return Err(length_mismatch(what, extent.groups, mat.scales_f16.len()));
    }
    if mat.biases_f16.len() != extent.groups {
        return Err(length_mismatch(what, extent.groups, mat.biases_f16.len()));
    }
    let same_device = linear
        .repacked_device_weak()
        .zip(resolve_live_device_weak(ctx))
        .is_some_and(|(lin_dev, ctx_dev)| {
            lin_dev.strong_count() > 0 && Weak::ptr_eq(lin_dev, &ctx_dev)
        });
    let w_q = match linear.device_weights.as_ref() {
        Some(buf) if buf.len() == extent.words && same_device => Arc::clone(buf),
        Some(buf) if buf.len() != extent.words => {
            return Err(length_mismatch(what, extent.words, buf.len()));
        }
        Some(_) | None => {
            let uploaded = TypedBuffer::<u32>::storage_from(ctx, &mat.w_q)
                .map_err(|err| upload_failed(what, extent.words.saturating_mul(U32_BYTES), &err))?;
            flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.size_bytes());
            Arc::new(uploaded)
        }
    };
    let scales_packed = pack_u16_sb_words(&mat.scales_f16);
    let biases_packed = pack_u16_sb_words(&mat.biases_f16);
    let scales = upload_packed_sb_u32_as_f32_buf(ctx, &scales_packed, what)?;
    flm_ops::registry::record_gpu_weight_upload_bytes(scales.size_bytes());
    let biases = upload_packed_sb_u32_as_f32_buf(ctx, &biases_packed, what)?;
    flm_ops::registry::record_gpu_weight_upload_bytes(biases.size_bytes());

    register_affine_bits_buffer(
        &w_q,
        AffineBitsBufferMeta {
            bits,
            group_size,
            scales_bf16,
            in_features: mat.in_features,
            out_features: mat.out_features,
            stored_experts: SINGLE_DENSE_EXPERTS,
        },
    );
    Ok(DeviceQuantWeights {
        w_q,
        scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
        scheme: QuantSchemeTag::AffineBits {
            bits,
            group_size,
            scales_bf16,
        },
        extra_expert_banks: Vec::new(),
    })
}

fn upload_single_affine_bits_expert_bank(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    (bits, group_size, scales_bf16): (AffineSubByteBits, usize, bool),
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let Some(first) = experts.first() else {
        return Err(empty_weight(what));
    };
    let count = experts.len();
    let total_words = extent.words.saturating_mul(count);
    let total_groups = extent.groups.saturating_mul(count);

    let mut w_q_stage: flm_common::Result<()> = Ok(());
    let w_q = TypedBuffer::<u32>::storage_with(ctx, total_words, |dst_words| {
        for (exp_idx, expert) in experts.iter().enumerate() {
            let Some(RepackedTiles::AffineBits(mat)) = expert.repacked_tile_4x8() else {
                w_q_stage = Err(unsupported(what, ERR_EXPECTED_AFFINE_BITS_TILE));
                return;
            };
            if mat.bits != bits
                || mat.group_size != group_size
                || mat.scales_are_bf16 != scales_bf16
            {
                w_q_stage = Err(unsupported(what, ERR_AFFINE_BITS_EXPERT_META_MISMATCH));
                return;
            }
            let start = exp_idx.saturating_mul(extent.words);
            let end = start.saturating_add(extent.words);
            match dst_words.get_mut(start..end) {
                Some(dst_slice) if mat.w_q.len() == extent.words => {
                    dst_slice.copy_from_slice(&mat.w_q);
                }
                Some(_) => {
                    w_q_stage = Err(length_mismatch(what, extent.words, mat.w_q.len()));
                    return;
                }
                None => {
                    w_q_stage = Err(length_mismatch(what, end, dst_words.len()));
                    return;
                }
            }
        }
    })
    .map_err(|err| upload_failed(what, total_words.saturating_mul(U32_BYTES), &err))?;
    w_q_stage?;

    let mut all_scales_u16 = Vec::with_capacity(total_groups);
    let mut all_biases_u16 = Vec::with_capacity(total_groups);
    for expert in experts {
        let Some(RepackedTiles::AffineBits(mat)) = expert.repacked_tile_4x8() else {
            return Err(unsupported(what, ERR_EXPECTED_AFFINE_BITS_TILE));
        };
        if mat.scales_f16.len() != extent.groups {
            return Err(length_mismatch(what, extent.groups, mat.scales_f16.len()));
        }
        if mat.biases_f16.len() != extent.groups {
            return Err(length_mismatch(what, extent.groups, mat.biases_f16.len()));
        }
        all_scales_u16.extend_from_slice(&mat.scales_f16);
        all_biases_u16.extend_from_slice(&mat.biases_f16);
    }
    let scales_packed = pack_u16_sb_words(&all_scales_u16);
    let biases_packed = pack_u16_sb_words(&all_biases_u16);
    let scales = upload_packed_sb_u32_as_f32_buf(ctx, &scales_packed, what)?;
    let biases = upload_packed_sb_u32_as_f32_buf(ctx, &biases_packed, what)?;

    register_affine_bits_buffer(
        &w_q,
        AffineBitsBufferMeta {
            bits,
            group_size,
            scales_bf16,
            in_features: first.in_features,
            out_features: first.out_features,
            stored_experts: count,
        },
    );
    let uploaded = DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
        scheme: QuantSchemeTag::AffineBits {
            bits,
            group_size,
            scales_bf16,
        },
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
    Ok(uploaded)
}

/// Uploads a stacked `MoE` expert table of `RepackedTiles::AffineBits` matrices, partitioning into
/// SSBO-safe banks when required and registering each bank's [`AffineBitsBufferMeta`].
pub(super) fn upload_stacked_affine_bits_experts(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    scheme_params: (AffineSubByteBits, usize, bool),
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let single_sb_bytes = packed_affine_bits_sb_words(extent.groups).saturating_mul(U32_BYTES);
    let single_max_bytes = extent.words.saturating_mul(U32_BYTES).max(single_sb_bytes);
    let experts_per_bank = compute_stacked_experts_per_bank(
        device_max_ssbo_binding_bytes(ctx),
        single_max_bytes,
        experts.len(),
        what,
    )?;
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        upload_single_affine_bits_expert_bank(ctx, bank_experts, extent, scheme_params, what)
    })
}

fn u32_to_usize(value: u32) -> flm_common::Result<usize> {
    usize::try_from(value).map_err(|err| {
        flm_common::Error::InvalidShape(format!("{ERR_AFFINE_BITS_DIM_OVERFLOW}: {err}"))
    })
}

fn check_no_accumulate_flag(raw_out_features: u32) -> flm_common::Result<u32> {
    if (raw_out_features & SWIGLU_DOWN_ACCUMULATE_OUT_FLAG) != 0 {
        return Err(flm_common::Error::Config(
            ERR_AFFINE_BITS_ACCUMULATE_UNSUPPORTED.to_owned(),
        ));
    }
    Ok(raw_out_features & QMV_OUT_FEATURES_MASK)
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_usize(a: usize, b: usize) -> Option<usize> {
    if a == 0 || b == 0 {
        return None;
    }
    (a.div_euclid(gcd_usize(a, b))).checked_mul(b)
}

const fn align_row_step(bytes_per_row: usize, align_bytes: usize) -> usize {
    if bytes_per_row == 0 {
        1
    } else {
        align_bytes.div_euclid(gcd_usize(bytes_per_row, align_bytes))
    }
}

/// Dispatches dense `qmv_affine_bits` across `(out_features, in_features)`, automatically tiling
/// along `out_features` when any binding exceeds `max_storage_buffer_range` (`256 MiB` Android SDK
/// 33, `128 MiB` WebGPU) while keeping `w_q`, packed `scales`/`biases`, and `out_y` byte offsets
/// aligned to `min_storage_buffer_offset_alignment`.
pub(crate) fn record_qmv_affine_bits_maybe_tiled(
    cmd: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &QmvAffineBitsBindings<'_>,
    meta: AffineBitsBufferMeta,
    out_features: usize,
    in_features: usize,
) -> flm_common::Result<()> {
    const SB_ELEM_BYTES: usize = 2;
    let max_range = cmd.device().caps().max_storage_buffer_range;
    let needs_tile = bindings.w_q.size_bytes() > max_range
        || bindings.scales_u32.size_bytes() > max_range
        || bindings.biases_u32.size_bytes() > max_range
        || bindings.out_y.size_bytes() > max_range;
    if !needs_tile {
        let dims = QmvAffineBitsDims::contiguous(
            meta.bits,
            out_features,
            in_features,
            meta.group_size,
            SINGLE_TOKEN_BATCH,
        )?;
        return record_qmv_affine_bits(cmd, kernel, bindings, &dims);
    }

    let row_words = packed_affine_bits_row_words(in_features, meta.bits).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "AffineBits row-tiling invalid {}-bit in_features {in_features}",
            meta.bits.bits()
        ))
    })?;
    let row_groups = num_groups(in_features, meta.group_size)?;
    let offset_granularity =
        crate::model::record::arena::device_storage_offset_alignment(cmd.device().as_ref());
    let align_bytes = usize::try_from(offset_granularity)
        .unwrap_or(U32_BYTES)
        .max(U32_BYTES);

    let row_bytes_w = row_words
        .checked_mul(U32_BYTES)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_AFFINE_BITS_DIM_OVERFLOW.to_owned()))?;
    let row_bytes_sb = row_groups
        .checked_mul(SB_ELEM_BYTES)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_AFFINE_BITS_DIM_OVERFLOW.to_owned()))?;
    let step_w = align_row_step(row_bytes_w, align_bytes);
    let step_sb = align_row_step(row_bytes_sb, align_bytes);
    let step_y = align_row_step(U32_BYTES, align_bytes);
    let block_row_multiple = lcm_usize(step_w, step_sb)
        .and_then(|ab| lcm_usize(ab, step_y))
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_AFFINE_BITS_DIM_OVERFLOW.to_owned()))?;

    let max_row_bytes =
        u64::try_from(row_bytes_w.max(row_bytes_sb).max(U32_BYTES)).map_err(|e| {
            flm_common::Error::InvalidShape(format!("{ERR_AFFINE_BITS_DIM_OVERFLOW}: {e}"))
        })?;
    // Reserve 4 trailing bytes when odd tail groups round up to a full u32 word.
    let usable_range = max_range.saturating_sub(U32_BYTES as u64);
    let fitting_rows =
        usize::try_from(usable_range.div_euclid(max_row_bytes.max(1))).unwrap_or(out_features);
    let rows_per_block = fitting_rows
        .div_euclid(block_row_multiple)
        .saturating_mul(block_row_multiple);
    if rows_per_block == 0 {
        return Err(flm_common::Error::Config(format!(
            "AffineBits single aligned row block ({block_row_multiple} rows x {max_row_bytes} B) exceeds max_storage_buffer_range ({max_range} B)"
        )));
    }

    let mut start_row = 0usize;
    while start_row < out_features {
        let row_count = rows_per_block.min(out_features - start_row);
        let w_sub = BindingSlice::elements(
            bindings.w_q,
            start_row.saturating_mul(row_words),
            row_count.saturating_mul(row_words),
        )
        .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let sb_word_off = start_row.saturating_mul(row_groups).div_euclid(2);
        let sb_word_cnt = packed_affine_bits_sb_words(row_count.saturating_mul(row_groups));
        let s_sub = BindingSlice::elements(bindings.scales_u32, sb_word_off, sb_word_cnt)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let b_sub = BindingSlice::elements(bindings.biases_u32, sb_word_off, sb_word_cnt)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let y_sub = BindingSlice::elements(bindings.out_y, start_row, row_count)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let block_dims = QmvAffineBitsDims::contiguous(
            meta.bits,
            row_count,
            in_features,
            meta.group_size,
            SINGLE_TOKEN_BATCH,
        )?;
        record_qmv_affine_bits(
            cmd,
            kernel,
            &QmvAffineBitsBindings {
                in_x: bindings.in_x,
                w_q: &w_sub,
                scales_u32: &s_sub,
                biases_u32: &b_sub,
                out_y: &y_sub,
            },
            &block_dims,
        )?;
        start_row = start_row.saturating_add(row_count);
    }
    Ok(())
}

/// Dispatches dense `qmv_affine_bits` when `w_q` is registered as `AffineBits`.
///
/// Returns `Ok(true)` if dispatched, `Ok(false)` if `w_q` is not an `AffineBits` buffer.
pub(crate) fn try_record_qmv_affine_bits_raw(
    cmd: &mut CommandStream,
    w_q: &dyn Binding,
    (in_x, scales_u32, biases_u32, out_y): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    (out_features_raw, in_features): (u32, u32),
) -> flm_common::Result<bool> {
    let Some(meta) = lookup_affine_bits_buffer(w_q) else {
        return Ok(false);
    };
    let out_clean = check_no_accumulate_flag(out_features_raw)?;
    register_affine8_compute_device(cmd.device());
    let kernel = get_or_compile_qmv_affine_bits_kernel(
        cmd.device().as_ref(),
        meta.bits,
        meta.group_size,
        meta.scales_bf16,
    )?;
    let bindings = QmvAffineBitsBindings {
        in_x,
        w_q,
        scales_u32,
        biases_u32,
        out_y,
    };
    record_qmv_affine_bits_maybe_tiled(
        cmd,
        kernel.as_ref(),
        &bindings,
        meta,
        u32_to_usize(out_clean)?,
        u32_to_usize(in_features)?,
    )?;
    Ok(true)
}

/// Dispatches `ProjDispatch::record_qmv` through `qmv_affine_bits` when the bound projection is
/// registered as `AffineBits`.
pub(crate) fn try_record_proj_qmv_affine_bits(
    cmd: &mut CommandStream,
    dispatch: &ProjDispatch<'_>,
    plan: flm_ops::registry::MatmulPlan,
    record_plan: bool,
) -> flm_common::Result<bool> {
    let Some(meta) = lookup_affine_bits_buffer(dispatch.proj.quant.w_q) else {
        return Ok(false);
    };
    let (scales_u32, biases_u32) = dispatch.proj.quant.separate_f32_pair().ok_or_else(|| {
        flm_common::Error::Config(ERR_AFFINE_BITS_REQUIRES_SEPARATE_SB.to_owned())
    })?;
    let out_clean = check_no_accumulate_flag(dispatch.out_features)?;
    register_affine8_compute_device(cmd.device());
    let kernel = get_or_compile_qmv_affine_bits_kernel(
        cmd.device().as_ref(),
        meta.bits,
        meta.group_size,
        meta.scales_bf16,
    )?;
    if record_plan {
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::active_matmul_projection_kind(),
            SINGLE_TOKEN_BATCH,
            plan,
        );
    }
    let bindings = QmvAffineBitsBindings {
        in_x: dispatch.input,
        w_q: dispatch.proj.quant.w_q,
        scales_u32,
        biases_u32,
        out_y: dispatch.output,
    };
    record_qmv_affine_bits_maybe_tiled(
        cmd,
        kernel.as_ref(),
        &bindings,
        meta,
        u32_to_usize(out_clean)?,
        u32_to_usize(dispatch.in_features)?,
    )?;
    Ok(true)
}

/// Dispatches `QuantLinear::record_with_plan` through `qmv_affine_bits` (with automatic
/// `max_storage_buffer_range` row-tiling) when `bindings.proj.w_q` is registered as `AffineBits`.
pub(crate) fn try_record_linear_qmv_affine_bits(
    cmd: &mut CommandStream,
    linear: &QuantLinear,
    bindings: &QmvRecordBindings<'_>,
    plan: flm_ops::registry::MatmulPlan,
) -> flm_common::Result<bool> {
    let Some(meta) = lookup_affine_bits_buffer(bindings.proj.w_q) else {
        return Ok(false);
    };
    let (scales_u32, biases_u32) = bindings.proj.separate_f32_pair().ok_or_else(|| {
        flm_common::Error::Config(ERR_AFFINE_BITS_REQUIRES_SEPARATE_SB.to_owned())
    })?;
    register_affine8_compute_device(cmd.device());
    let kernel = get_or_compile_qmv_affine_bits_kernel(
        cmd.device().as_ref(),
        meta.bits,
        meta.group_size,
        meta.scales_bf16,
    )?;
    flm_ops::registry::record_gpu_matmul_plan_selected(
        flm_ops::registry::MatmulProjectionKind::LmHead,
        SINGLE_TOKEN_BATCH,
        plan,
    );
    let qmv_bindings = QmvAffineBitsBindings {
        in_x: bindings.in_x,
        w_q: bindings.proj.w_q,
        scales_u32,
        biases_u32,
        out_y: bindings.out_y,
    };
    record_qmv_affine_bits_maybe_tiled(
        cmd,
        kernel.as_ref(),
        &qmv_bindings,
        meta,
        linear.out_features,
        linear.in_features,
    )?;
    Ok(true)
}

/// Dispatches fused clamped-`SwiGLU` + `down_proj` for `DenseMlp` when `down_quant.w_q` is
/// registered as `AffineBits`.
pub(crate) fn try_record_dense_swiglu_down_affine_bits(
    cmd: &mut CommandStream,
    down_quant: QuantProjBindings<'_>,
    (in_gate, in_up, zero_index, out_y): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    (out_features_raw, in_features): (u32, u32),
    swiglu_limit: f32,
) -> flm_common::Result<bool> {
    let Some(meta) = lookup_affine_bits_buffer(down_quant.w_q) else {
        return Ok(false);
    };
    let (scales_u32, biases_u32) = down_quant.separate_f32_pair().ok_or_else(|| {
        flm_common::Error::Config(ERR_AFFINE_BITS_REQUIRES_SEPARATE_SB.to_owned())
    })?;
    let out_clean = check_no_accumulate_flag(out_features_raw)?;
    register_affine8_compute_device(cmd.device());
    let kernel = get_or_compile_swiglu_down_affine_bits_kernel(
        cmd.device().as_ref(),
        meta.bits,
        meta.group_size,
        meta.scales_bf16,
    )?;
    let dims = MoeAffineBitsDims::contiguous(
        meta.bits,
        (
            u32_to_usize(out_clean)?,
            u32_to_usize(in_features)?,
            meta.group_size,
        ),
        (SINGLE_TOKEN_BATCH, meta.stored_experts, ZERO_EXPERT_OFFSET),
        swiglu_limit,
    )?;
    let bindings = SwigluDownAffineBitsBindings {
        in_gate,
        in_up,
        expert_indices: zero_index,
        w_q: down_quant.w_q,
        scales_u32,
        biases_u32,
        out_y,
    };
    record_swiglu_down_affine_bits(cmd, kernel.as_ref(), &bindings, &dims)?;
    Ok(true)
}

/// Dispatches `ID_QMV_4BIT`, `ID_GATHER_QMV_4BIT`, and `ID_SWIGLU_DOWN_PROJ` row calls from
/// `GraphRecorder::dispatch_rows` through `qmv_affine_bits.tmpl.wgsl` when `w_q` is registered as
/// `AffineBits`.
pub(crate) fn try_record_affine_bits_rows(
    cmd: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    rows: u32,
    slots: u32,
    bindings: &[&dyn Binding],
    push: &[u8],
) -> flm_common::Result<bool> {
    let id = kernel.id();
    if id == ID_QMV_4BIT
        && slots == 1
        && let Some(&w_q) = bindings.get(1)
        && let Some(meta) = lookup_affine_bits_buffer(w_q)
    {
        let [in_x, _, scales_u32, biases_u32, out_y] = *bindings else {
            return Err(flm_common::Error::Config(
                ERR_AFFINE_BITS_QMV_BINDINGS.to_owned(),
            ));
        };
        let in_bytes: [u8; QMV_PUSH_WORD_BYTES] = push
            .get(QMV_PUSH_IN_FEATURES_RANGE)
            .and_then(|s| s.first_chunk::<QMV_PUSH_WORD_BYTES>().copied())
            .ok_or_else(|| {
                flm_common::Error::InvalidShape(ERR_AFFINE_BITS_PUSH_IN_FEATURES.to_owned())
            })?;
        let in_features = u32::from_le_bytes(in_bytes);
        let out_clean = check_no_accumulate_flag(rows)?;
        register_affine8_compute_device(cmd.device());
        let qmv_kernel = get_or_compile_qmv_affine_bits_kernel(
            cmd.device().as_ref(),
            meta.bits,
            meta.group_size,
            meta.scales_bf16,
        )?;
        let dims = QmvAffineBitsDims::contiguous(
            meta.bits,
            u32_to_usize(out_clean)?,
            u32_to_usize(in_features)?,
            meta.group_size,
            SINGLE_TOKEN_BATCH,
        )?;
        record_qmv_affine_bits(
            cmd,
            qmv_kernel.as_ref(),
            &QmvAffineBitsBindings {
                in_x,
                w_q,
                scales_u32,
                biases_u32,
                out_y,
            },
            &dims,
        )?;
        return Ok(true);
    }

    if id == ID_GATHER_QMV_4BIT
        && let Some(&w_q) = bindings.get(2)
        && let Some(meta) = lookup_affine_bits_buffer(w_q)
    {
        let [in_x, expert_indices, _, scales_u32, biases_u32, out_y] = *bindings else {
            return Err(flm_common::Error::Config(
                ERR_AFFINE_BITS_GATHER_BINDINGS.to_owned(),
            ));
        };
        let params: &GatherQmvParams = bytemuck::try_from_bytes(push).map_err(|err| {
            flm_common::Error::InvalidShape(format!("{ERR_AFFINE_BITS_GATHER_PUSH}: {err}"))
        })?;
        let (expert_offset, stored_experts) = if params.window_slot_count > 0 {
            (
                u32_to_usize(params.window_base_slot)?,
                u32_to_usize(params.window_slot_count)?,
            )
        } else {
            (ZERO_EXPERT_OFFSET, meta.stored_experts)
        };
        register_affine8_compute_device(cmd.device());
        let gather_kernel = get_or_compile_gather_qmv_affine_bits_kernel(
            cmd.device().as_ref(),
            meta.bits,
            meta.group_size,
            meta.scales_bf16,
        )?;
        let dims = MoeAffineBitsDims::contiguous(
            meta.bits,
            (
                u32_to_usize(rows)?,
                u32_to_usize(params.in_features)?,
                meta.group_size,
            ),
            (u32_to_usize(slots)?, stored_experts, expert_offset),
            NO_SWIGLU_CLAMP,
        )?
        .with_overflow_slot_idx(params.overflow_slot_idx);
        record_gather_qmv_affine_bits(
            cmd,
            gather_kernel.as_ref(),
            &GatherQmvAffineBitsBindings {
                in_x,
                expert_indices,
                w_q,
                scales_u32,
                biases_u32,
                out_y,
            },
            &dims,
        )?;
        return Ok(true);
    }

    if id == ID_SWIGLU_DOWN_PROJ
        && let Some(&w_q) = bindings.get(3)
        && let Some(meta) = lookup_affine_bits_buffer(w_q)
    {
        let [
            in_gate,
            in_up,
            expert_indices,
            _,
            scales_u32,
            biases_u32,
            out_y,
        ] = *bindings
        else {
            return Err(flm_common::Error::Config(
                ERR_AFFINE_BITS_SWIGLU_DOWN_BINDINGS.to_owned(),
            ));
        };
        let params: &SwigluDownProjParams = bytemuck::try_from_bytes(push).map_err(|err| {
            flm_common::Error::InvalidShape(format!("{ERR_AFFINE_BITS_SWIGLU_PUSH}: {err}"))
        })?;
        let out_clean = check_no_accumulate_flag(params.out_features)?;
        let (expert_offset, stored_experts) = if params.window_slot_count > 0 {
            (
                u32_to_usize(params.window_base_slot)?,
                u32_to_usize(params.window_slot_count)?,
            )
        } else {
            (ZERO_EXPERT_OFFSET, meta.stored_experts)
        };
        register_affine8_compute_device(cmd.device());
        let down_kernel = get_or_compile_swiglu_down_affine_bits_kernel(
            cmd.device().as_ref(),
            meta.bits,
            meta.group_size,
            meta.scales_bf16,
        )?;
        let dims = MoeAffineBitsDims::contiguous(
            meta.bits,
            (
                u32_to_usize(out_clean.min(rows))?,
                u32_to_usize(params.in_features)?,
                meta.group_size,
            ),
            (u32_to_usize(slots)?, stored_experts, expert_offset),
            params.swiglu_limit,
        )?
        .with_overflow_slot_idx(params.overflow_slot_idx);
        record_swiglu_down_affine_bits(
            cmd,
            down_kernel.as_ref(),
            &SwigluDownAffineBitsBindings {
                in_gate,
                in_up,
                expert_indices,
                w_q,
                scales_u32,
                biases_u32,
                out_y,
            },
            &dims,
        )?;
        return Ok(true);
    }

    Ok(false)
}

fn linear_is_affine_bits(linear: &QuantLinear) -> bool {
    matches!(
        linear.repacked_tile_4x8(),
        Some(RepackedTiles::AffineBits(_))
    )
}

/// Returns `true` when `model` carries any `RepackedTiles::AffineBits` weight matrix so GPU
/// prefill and replay paths route through per-token native `AffineBits` decode recording.
#[must_use]
pub fn model_has_affine_bits_weights(model: &Model) -> bool {
    if linear_is_affine_bits(&model.lm_head) || linear_is_affine_bits(&model.word_embeddings) {
        return true;
    }
    model.layers.iter().filter(|l| l.is_active()).any(|layer| {
        let attn_has = match &layer.attention {
            AttentionModule::Gqa(gqa) => {
                linear_is_affine_bits(&gqa.q_proj)
                    || linear_is_affine_bits(&gqa.k_proj)
                    || linear_is_affine_bits(&gqa.v_proj)
                    || linear_is_affine_bits(&gqa.o_proj)
            }
            AttentionModule::Kda(kda) => {
                linear_is_affine_bits(&kda.q_proj)
                    || linear_is_affine_bits(&kda.k_proj)
                    || linear_is_affine_bits(&kda.v_proj)
                    || linear_is_affine_bits(&kda.f_proj)
                    || linear_is_affine_bits(&kda.b_proj)
                    || linear_is_affine_bits(&kda.g_proj)
                    || linear_is_affine_bits(&kda.o_proj)
            }
            AttentionModule::Mla(mla) => {
                linear_is_affine_bits(&mla.q_a_proj)
                    || linear_is_affine_bits(&mla.q_b_proj)
                    || linear_is_affine_bits(&mla.kv_a_proj_with_mqa)
                    || linear_is_affine_bits(&mla.kv_b_proj)
                    || linear_is_affine_bits(&mla.dense)
                    || mla.g_proj.as_ref().is_some_and(linear_is_affine_bits)
                    || mla.dsa_indexer.as_ref().is_some_and(|idx| {
                        linear_is_affine_bits(&idx.wq_b)
                            || linear_is_affine_bits(&idx.wk)
                            || linear_is_affine_bits(&idx.weights_proj)
                    })
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => false,
        };
        let mlp_has = match &layer.mlp {
            MlpModule::Dense(d) => {
                linear_is_affine_bits(&d.gate_proj)
                    || linear_is_affine_bits(&d.up_proj)
                    || linear_is_affine_bits(&d.down_proj)
            }
            MlpModule::Moe(m) => {
                linear_is_affine_bits(&m.shared_gate_proj)
                    || linear_is_affine_bits(&m.shared_up_proj)
                    || linear_is_affine_bits(&m.shared_down_proj)
                    || m.experts.first().is_some_and(|e| {
                        linear_is_affine_bits(&e.gate_proj)
                            || linear_is_affine_bits(&e.up_proj)
                            || linear_is_affine_bits(&e.down_proj)
                    })
            }
        };
        attn_has || mlp_has
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_tracks_and_prunes_dropped_affine_bits_buffers() -> flm_common::Result<()> {
        let cpu_dev = flm_ops::CpuDevice::new();
        let cpu: &dyn ComputeDevice = &cpu_dev;
        let meta = AffineBitsBufferMeta {
            bits: AffineSubByteBits::Six,
            group_size: 64,
            scales_bf16: true,
            in_features: 128,
            out_features: 64,
            stored_experts: 4,
        };
        let probe = TypedBuffer::<u32>::storage_from(cpu, &[0u32; 4])
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        assert_eq!(lookup_affine_bits_buffer(&probe), None);

        let weak_buf = {
            let buf = TypedBuffer::<u32>::storage_from(cpu, &[0u32; 16])
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            register_affine_bits_buffer(&buf, meta);
            assert_eq!(lookup_affine_bits_buffer(&buf), Some(meta));
            assert!(is_non_affine4_weight_buffer(&buf));
            Arc::downgrade(buf.device_buffer())
        };

        assert_eq!(
            weak_buf.strong_count(),
            0,
            "registry must hold only Weak<dyn DeviceBuffer> and never leak dropped buffers"
        );
        // Trigger prune via lookup on an unrelated live buffer.
        assert_eq!(lookup_affine_bits_buffer(&probe), None);
        let remaining = lock_affine_bits_registry()
            .iter()
            .filter(|rec| Weak::ptr_eq(&rec.dev_buf, &weak_buf))
            .count();
        assert_eq!(remaining, 0, "dropped buffer record must be pruned");
        Ok(())
    }
}
