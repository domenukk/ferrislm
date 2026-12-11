//! Device-resident quantized weights and tensor upload helpers (`L153.E.3`, `L172.C.1`, `L180.A`).

pub mod affine8;
mod concat;
pub(crate) mod mxfp4;
mod stacked;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub use affine8::{
    affine8_qmv_dispatch_for_kernel, affine8_row_workgroups_x,
    get_or_compile_dequant_affine8_kernel, get_or_compile_gather_qmv_affine8_kernel,
    get_or_compile_gather_qmv_kquant_kernel, get_or_compile_gemm_affine8_tiled_kernel,
    get_or_compile_qmv_affine8_best, get_or_compile_qmv_affine8_kernel,
    get_or_compile_qmv_kquant_kernel, get_or_compile_swiglu_down_affine8_kernel,
    get_or_compile_swiglu_down_affine8_maybe_clamped, get_or_compile_swiglu_down_kquant_kernel,
    lookup_affine8_buffer_group_size, lookup_kquant_buffer_scheme,
};
use gpu_compute::{ComputeDevice, TypedBuffer};
pub use stacked::{
    StackedQuantizedWeights, compute_stacked_experts_per_bank, upload_stacked_experts_parallel,
    upload_stacked_experts_serial_reference,
};
pub(super) use stacked::{device_max_ssbo_binding_bytes, upload_expert_banks_with};

use super::types::{
    QuantExtent, QuantSchemeTag, WeightRef, empty_weight, length_mismatch, unsupported,
    upload_failed,
};
use crate::modules::{
    bindings::{LoraBindings, ProjBindings, QuantProjBindings, QuantScaleBiasBindings},
    linear::{QuantBuffer, QuantLinear, RepackedTiles},
    norm::RmsNorm,
};

pub(super) const F32_BYTES: usize = 4;
pub(super) const U32_BYTES: usize = 4;
pub(super) const BF16_BYTES: usize = 2;
const SIMD_WIDEN_LANES: usize = 8;
const SIMD_WIDEN_BYTE_CHUNK: usize = SIMD_WIDEN_LANES * BF16_BYTES;
const BF16_TO_F32_BIT_SHIFT: u32 = 16;
const DUMMY_PACKED_SB_UNIT_SCALE_WORD: u32 = 0x0000_3F80;
const UPLOAD_CHUNK_WORDS: usize = 1024 * 1024;
const WIDEN_CHUNK_ELEMS: usize = 1024 * 1024;
const PACK_CHUNK_ELEMS: usize = 1024 * 1024;
const ERR_EXPECTED_AFFINE8_TILE: &str = "expected RepackedTiles::Affine8 for Affine8 upload";
const ERR_EXPECTED_KQUANT_TILE: &str = "expected RepackedTiles::Kquant for Kquant upload";
const ERR_DUMMY_WQ: &str = "dummy w_q allocation failed";
const ERR_DUMMY_PACKED_SB: &str = "dummy packed_sb allocation failed";
const ERR_DUMMY_SCALES: &str = "dummy scales allocation failed";
const ERR_DUMMY_BIASES: &str = "dummy biases allocation failed";
const ERR_LORA_RANK_OVERFLOW: &str = "LoRA rank overflow";
const ERR_LORA_IN_OVERFLOW: &str = "LoRA in_features overflow";
const ERR_LORA_OUT_OVERFLOW: &str = "LoRA out_features overflow";

static PARALLEL_STATIC_UPLOAD_CPU_SCALE_CONVERSION_CALLS: AtomicU64 = AtomicU64::new(0);

/// Returns how many times the legacy serial CPU scale/bias conversion path was invoked (`L153.E.3`).
#[must_use]
pub fn parallel_static_upload_cpu_scale_conversion_call_count() -> u64 {
    PARALLEL_STATIC_UPLOAD_CPU_SCALE_CONVERSION_CALLS.load(Ordering::Relaxed)
}

/// Resets the legacy serial CPU scale/bias conversion counter (`L153.E.3`).
pub fn reset_parallel_static_upload_cpu_scale_conversion_call_count() {
    PARALLEL_STATIC_UPLOAD_CPU_SCALE_CONVERSION_CALLS.store(0, Ordering::Relaxed);
}

pub(super) fn convert_bf16_scales_to_f32_serial_cpu(bf16_bytes: &[u8], out: &mut [f32]) {
    PARALLEL_STATIC_UPLOAD_CPU_SCALE_CONVERSION_CALLS.fetch_add(1, Ordering::Relaxed);
    let pairs = bf16_bytes.as_chunks::<BF16_BYTES>().0;
    for (dst, &chunk) in out.iter_mut().zip(pairs.iter()) {
        *dst = half::bf16::from_le_bytes(chunk).to_f32();
    }
}

pub(super) fn pack_bf16_sb_serial_cpu(scales_bytes: &[u8], biases_bytes: &[u8], out: &mut [u32]) {
    PARALLEL_STATIC_UPLOAD_CPU_SCALE_CONVERSION_CALLS.fetch_add(1, Ordering::Relaxed);
    let s_pairs = scales_bytes.as_chunks::<BF16_BYTES>().0;
    let b_pairs = biases_bytes.as_chunks::<BF16_BYTES>().0;
    for ((dst, &s_pair), &b_pair) in out.iter_mut().zip(s_pairs.iter()).zip(b_pairs.iter()) {
        let s_bits = u32::from(u16::from_le_bytes(s_pair));
        let b_bits = u32::from(u16::from_le_bytes(b_pair));
        *dst = s_bits | (b_bits << BF16_TO_F32_BIT_SHIFT);
    }
}

/// Chunked 8-wide SIMD `bf16 -> f32` slice widening (`L153.E.3`).
pub fn bf16_bytes_to_f32_slice(bf16_bytes: &[u8], out: &mut [f32]) {
    let (byte_blocks, byte_rem) = bf16_bytes.as_chunks::<SIMD_WIDEN_BYTE_CHUNK>();
    let (out_blocks, out_rem) = out.as_chunks_mut::<SIMD_WIDEN_LANES>();
    for (src_block, dst_block) in byte_blocks.iter().zip(out_blocks.iter_mut()) {
        let pairs: &[[u8; BF16_BYTES]; SIMD_WIDEN_LANES] = bytemuck::cast_ref(src_block);
        let bits = pairs.map(|pair| u32::from(u16::from_le_bytes(pair)) << BF16_TO_F32_BIT_SHIFT);
        *dst_block = bytemuck::cast(bits);
    }
    let rem_pairs = byte_rem.as_chunks::<BF16_BYTES>().0;
    for (dst, &pair) in out_rem.iter_mut().zip(rem_pairs.iter()) {
        *dst = f32::from_bits(u32::from(u16::from_le_bytes(pair)) << BF16_TO_F32_BIT_SHIFT);
    }
}

/// Vectorized / GPU-ready `bf16 -> f32` scale widening (`L153.E.3`).
pub fn widen_bf16_scales_gpu_or_simd(bf16_bytes: &[u8], out: &mut [f32]) {
    bf16_bytes_to_f32_slice(bf16_bytes, out);
}

pub(super) fn upload_f32(
    ctx: &dyn ComputeDevice,
    data: &[f32],
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<f32>> {
    if data.is_empty() {
        return Err(empty_weight(what));
    }
    TypedBuffer::<f32>::storage_from(ctx, data)
        .map_err(|e| upload_failed(what, data.len().saturating_mul(F32_BYTES), &e))
}

pub(super) fn upload_norm(
    ctx: &dyn ComputeDevice,
    norm: &RmsNorm,
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<f32>> {
    if norm.weight.len() != norm.dim {
        return Err(length_mismatch(what, norm.dim, norm.weight.len()));
    }
    upload_f32(ctx, &norm.weight, what)
}

pub(super) fn upload_bf16_as_f32(
    ctx: &dyn ComputeDevice,
    data: &QuantBuffer<half::bf16>,
    expected: usize,
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<f32>> {
    if data.len() != expected {
        return Err(length_mismatch(what, expected, data.len()));
    }
    if expected == 0 {
        return Err(empty_weight(what));
    }
    if data.is_mapped() {
        let bytes = data.try_as_bytes()?;
        let buf = TypedBuffer::<f32>::storage_with_chunks(
            ctx,
            expected,
            WIDEN_CHUNK_ELEMS,
            |elem_offset, widened| {
                let byte_start = elem_offset.saturating_mul(BF16_BYTES);
                let byte_end = byte_start.saturating_add(widened.len().saturating_mul(BF16_BYTES));
                if let Some(src_bytes) = bytes.get(byte_start..byte_end) {
                    widen_bf16_scales_gpu_or_simd(src_bytes, widened);
                }
            },
        )
        .map_err(|e| upload_failed(what, expected.saturating_mul(F32_BYTES), &e))?;
        return Ok(buf);
    }

    let mut bf16_scratch = vec![half::bf16::ZERO; expected.min(WIDEN_CHUNK_ELEMS)];
    let mut widen_res = Ok(());
    let buf = TypedBuffer::<f32>::storage_with_chunks(
        ctx,
        expected,
        WIDEN_CHUNK_ELEMS,
        |elem_offset, widened| {
            if widen_res.is_ok() && !widened.is_empty() {
                let count = widened.len();
                let end = elem_offset.saturating_add(count);
                if let Some(dst_bf16) = bf16_scratch.get_mut(..count) {
                    widen_res = data.copy_elem_range(elem_offset..end, dst_bf16);
                    if widen_res.is_ok() {
                        widen_bf16_scales_gpu_or_simd(bytemuck::cast_slice(dst_bf16), widened);
                    }
                }
            }
        },
    )
    .map_err(|e| upload_failed(what, expected.saturating_mul(F32_BYTES), &e))?;
    widen_res?;
    Ok(buf)
}

/// Chunked 8-wide `bf16` `(scales, biases)` -> `u32` `bf16x2` packing (`L180.A`).
pub(super) fn pack_bf16_sb_bytes(scales_bytes: &[u8], biases_bytes: &[u8], out: &mut [u32]) {
    let (s_blocks, s_rem) = scales_bytes.as_chunks::<SIMD_WIDEN_BYTE_CHUNK>();
    let (b_blocks, b_rem) = biases_bytes.as_chunks::<SIMD_WIDEN_BYTE_CHUNK>();
    let (out_blocks, out_rem) = out.as_chunks_mut::<SIMD_WIDEN_LANES>();
    for ((s_blk, b_blk), dst_blk) in s_blocks
        .iter()
        .zip(b_blocks.iter())
        .zip(out_blocks.iter_mut())
    {
        let s_pairs: &[[u8; BF16_BYTES]; SIMD_WIDEN_LANES] = bytemuck::cast_ref(s_blk);
        let b_pairs: &[[u8; BF16_BYTES]; SIMD_WIDEN_LANES] = bytemuck::cast_ref(b_blk);
        for ((dst, &s_p), &b_p) in dst_blk.iter_mut().zip(s_pairs.iter()).zip(b_pairs.iter()) {
            let s_bits = u32::from(u16::from_le_bytes(s_p));
            let b_bits = u32::from(u16::from_le_bytes(b_p));
            *dst = s_bits | (b_bits << BF16_TO_F32_BIT_SHIFT);
        }
    }
    let s_tail = s_rem.as_chunks::<BF16_BYTES>().0;
    let b_tail = b_rem.as_chunks::<BF16_BYTES>().0;
    for ((dst, &s_pair), &b_pair) in out_rem.iter_mut().zip(s_tail.iter()).zip(b_tail.iter()) {
        let s_bits = u32::from(u16::from_le_bytes(s_pair));
        let b_bits = u32::from(u16::from_le_bytes(b_pair));
        *dst = s_bits | (b_bits << BF16_TO_F32_BIT_SHIFT);
    }
}

fn upload_packed_bf16_sb(
    ctx: &dyn ComputeDevice,
    scales: &QuantBuffer<half::bf16>,
    biases: &QuantBuffer<half::bf16>,
    expected: usize,
    what: WeightRef,
) -> flm_common::Result<Arc<TypedBuffer<u32>>> {
    if expected == 0 {
        return Err(empty_weight(what));
    }
    if scales.len() != expected {
        return Err(length_mismatch(what, expected, scales.len()));
    }
    if biases.len() != expected {
        return Err(length_mismatch(what, expected, biases.len()));
    }
    if scales.is_mapped() && biases.is_mapped() {
        let s_bytes = scales.try_as_bytes()?;
        let b_bytes = biases.try_as_bytes()?;
        let buf = TypedBuffer::<u32>::storage_with_chunks(
            ctx,
            expected,
            PACK_CHUNK_ELEMS,
            |elem_offset, dst_words| {
                let byte_start = elem_offset.saturating_mul(BF16_BYTES);
                let byte_end =
                    byte_start.saturating_add(dst_words.len().saturating_mul(BF16_BYTES));
                if let (Some(s_sl), Some(b_sl)) = (
                    s_bytes.get(byte_start..byte_end),
                    b_bytes.get(byte_start..byte_end),
                ) {
                    pack_bf16_sb_bytes(s_sl, b_sl, dst_words);
                }
            },
        )
        .map_err(|e| upload_failed(what, expected.saturating_mul(U32_BYTES), &e))?;
        return Ok(Arc::new(buf));
    }

    let chunk_cap = expected.min(PACK_CHUNK_ELEMS);
    let mut s_scratch = vec![half::bf16::ZERO; chunk_cap];
    let mut b_scratch = vec![half::bf16::ZERO; chunk_cap];
    let mut pack_res = Ok(());
    let buf = TypedBuffer::<u32>::storage_with_chunks(
        ctx,
        expected,
        PACK_CHUNK_ELEMS,
        |elem_offset, dst_words| {
            if pack_res.is_ok() && !dst_words.is_empty() {
                let count = dst_words.len();
                let end = elem_offset.saturating_add(count);
                if let (Some(s_tmp), Some(b_tmp)) =
                    (s_scratch.get_mut(..count), b_scratch.get_mut(..count))
                {
                    pack_res = scales
                        .copy_elem_range(elem_offset..end, s_tmp)
                        .and_then(|()| biases.copy_elem_range(elem_offset..end, b_tmp));
                    if pack_res.is_ok() {
                        pack_bf16_sb_bytes(
                            bytemuck::cast_slice(s_tmp),
                            bytemuck::cast_slice(b_tmp),
                            dst_words,
                        );
                    }
                }
            }
        },
    )
    .map_err(|e| upload_failed(what, expected.saturating_mul(U32_BYTES), &e))?;
    pack_res?;
    Ok(Arc::new(buf))
}

/// Whether host `mmap` pages may be advised `DontNeed` after weight upload (`L153.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPagesReleaseDisposition {
    /// Weights were imported zero-copy via `VK_EXT_external_memory_host`; host pages must remain resident.
    RetainZeroCopyPages,
    /// Weights were copied into a device buffer; host `mmap` pages can be advised `DontNeed`.
    ReleaseDontNeed,
}

/// Attempt zero-copy `VK_EXT_external_memory_host` weight import on unified-memory Vulkan devices.
///
/// # Errors
/// Returns [`flm_common::Error`] if `bytes` is empty, not a multiple of 4 bytes, or allocation/upload fails.
pub fn try_import_or_stage_weight_bytes(
    ctx: &dyn ComputeDevice,
    bytes: &[u8],
    keepalive: Arc<dyn Send + Sync>,
    what: WeightRef,
) -> flm_common::Result<(TypedBuffer<u32>, HostPagesReleaseDisposition)> {
    if bytes.is_empty() {
        return Err(empty_weight(what));
    }
    #[cfg(not(target_arch = "wasm32"))]
    #[cfg(feature = "vulkan")]
    if ctx.caps().upload_strategy == gpu_compute::UploadStrategy::DirectUnified
        && let Some(vk_ctx) = ctx.as_any().downcast_ref::<gpu_compute::vulkan::Context>()
    {
        let policy = vk_ctx.default_host_import_policy();
        let (storage, outcome) = vk_ctx
            .import_or_copy_weight_pages_with_diagnostic(
                policy,
                bytes,
                gpu_compute::vulkan::HostImportExtensionPolicy::UseDeviceCapabilities,
            )
            .map_err(|err| {
                let dev_err = gpu_compute::DeviceError::Backend {
                    message: err.to_string(),
                };
                upload_failed(what, bytes.len(), &dev_err)
            })?;
        let disposition = match outcome {
            gpu_compute::vulkan::HostPointerWeightImportOutcome::ImportedZeroCopy { .. } => {
                HostPagesReleaseDisposition::RetainZeroCopyPages
            }
            gpu_compute::vulkan::HostPointerWeightImportOutcome::FallbackToHostCopy { .. } => {
                HostPagesReleaseDisposition::ReleaseDontNeed
            }
        };
        let storage_arc: Arc<dyn gpu_compute::DeviceBuffer> =
            Arc::new(storage.with_keepalive(keepalive));
        let typed = TypedBuffer::<u32>::from_raw(storage_arc, gpu_compute::BindingType::Storage)
            .map_err(|e| upload_failed(what, bytes.len(), &e))?;
        return Ok((typed, disposition));
    }
    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    drop(keepalive);

    let buf = TypedBuffer::<u32>::storage_from_bytes(ctx, bytes)
        .map_err(|e| upload_failed(what, bytes.len(), &e))?;
    Ok((buf, HostPagesReleaseDisposition::ReleaseDontNeed))
}

/// Compact 4-bit affine matrix `(w_q, packed_sb)` resident on the device without widened `f32`
/// scale/bias buffers, used by coalesced `packed_sb`-only kernels such as `mla_decode_q4`.
#[derive(Debug, Clone)]
pub struct DevicePackedQ4Weights {
    /// Packed 4-bit weight words (`8` nibbles per `u32`).
    pub w_q: Arc<TypedBuffer<u32>>,
    /// Lossless `bf16x2` packed `(scale, bias)` words (`1` `u32` per quantization group).
    pub packed_sb: Arc<TypedBuffer<u32>>,
}

impl DevicePackedQ4Weights {
    /// Upload `(w_q, packed_sb)` for `linear` on GPU devices without allocating widened `f32`
    /// scales or biases; returns `Ok(None)` on `CpuDevice` or non-`Affine4` layers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `linear` has invalid extents or device upload fails.
    pub fn try_upload(
        ctx: &dyn ComputeDevice,
        linear: &QuantLinear,
        what: WeightRef,
    ) -> flm_common::Result<Option<Self>> {
        if crate::modules::linear::is_cpu_reference_device(ctx) {
            return Ok(None);
        }
        let extent = QuantExtent::of(linear, what)?;
        if !matches!(extent.scheme, QuantSchemeTag::Affine4) || extent.groups == 0 {
            return Ok(None);
        }
        let packed_sb =
            upload_packed_bf16_sb(ctx, &linear.scales, &linear.biases, extent.groups, what)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(packed_sb.size_bytes());
        let w_q = match linear.device_weights.as_ref() {
            Some(buf) if buf.len() == extent.words => Arc::clone(buf),
            Some(buf) => return Err(length_mismatch(what, extent.words, buf.len())),
            None => upload_host_w_q_buffer(ctx, linear, extent.words, what)?,
        };
        linear.scales.advise_range_dontneed();
        linear.biases.advise_range_dontneed();
        Ok(Some(Self { w_q, packed_sb }))
    }

    /// Total device bytes held by this compact 4-bit matrix.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.w_q
            .size_bytes()
            .saturating_add(self.packed_sb.size_bytes())
    }
}

/// Strongly-typed group scale and bias buffers for a device-resident quantized matrix (`L180.A`).
#[derive(Debug, Clone)]
pub enum QuantScaleBiasBuffers {
    /// Single-source lossless `bf16x2` packed `(scale, bias)` words (`1` `u32` per quantization group;
    /// `scale` in low 16 bits, `bias` in high 16 bits), used across all `Affine4` GPU kernels.
    PackedBf16x2(Arc<TypedBuffer<u32>>),
    /// Separate `f32` per-group scale and bias buffers, used for `Affine8`, `Kquant`, and `CpuDevice`.
    SeparateF32 {
        /// Per-group scales in `f32`.
        scales: TypedBuffer<f32>,
        /// Per-group biases in `f32`.
        biases: TypedBuffer<f32>,
    },
    /// Packed 4-byte-aligned `E8M0` shared exponent scale words (`4` groups per `u32`) for `MXFP4`.
    Mxfp4ScalesE8m0(Arc<TypedBuffer<u32>>),
}

impl QuantScaleBiasBuffers {
    /// Total device bytes held by these scale/bias buffers.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::PackedBf16x2(packed_sb) => packed_sb.size_bytes(),
            Self::SeparateF32 { scales, biases } => {
                scales.size_bytes().saturating_add(biases.size_bytes())
            }
            Self::Mxfp4ScalesE8m0(scales) => scales.size_bytes(),
        }
    }

    /// Largest single binding byte range required by these scale/bias buffers.
    #[must_use]
    pub fn max_binding_bytes(&self) -> u64 {
        match self {
            Self::PackedBf16x2(packed_sb) => packed_sb.size_bytes(),
            Self::SeparateF32 { scales, biases } => scales.size_bytes().max(biases.size_bytes()),
            Self::Mxfp4ScalesE8m0(scales) => scales.size_bytes(),
        }
    }

    /// Returns `Some(&TypedBuffer<u32>)` when backed by `PackedBf16x2`.
    #[must_use]
    pub fn packed_sb(&self) -> Option<&TypedBuffer<u32>> {
        match self {
            Self::PackedBf16x2(packed_sb) => Some(packed_sb.as_ref()),
            Self::SeparateF32 { .. } | Self::Mxfp4ScalesE8m0(_) => None,
        }
    }

    /// Returns `Some(&TypedBuffer<u32>)` when backed by `Mxfp4ScalesE8m0`.
    #[must_use]
    pub fn mxfp4_scales_e8m0(&self) -> Option<&TypedBuffer<u32>> {
        match self {
            Self::Mxfp4ScalesE8m0(scales) => Some(scales.as_ref()),
            Self::PackedBf16x2(_) | Self::SeparateF32 { .. } => None,
        }
    }

    /// Returns `Some((&scales, &biases))` when backed by `SeparateF32`.
    #[must_use]
    pub const fn separate_f32(&self) -> Option<(&TypedBuffer<f32>, &TypedBuffer<f32>)> {
        match self {
            Self::SeparateF32 { scales, biases } => Some((scales, biases)),
            Self::PackedBf16x2(_) | Self::Mxfp4ScalesE8m0(_) => None,
        }
    }

    /// Borrows these buffers as [`QuantScaleBiasBindings`].
    #[must_use]
    pub fn as_bindings(&self) -> QuantScaleBiasBindings<'_> {
        match self {
            Self::PackedBf16x2(packed_sb) => {
                QuantScaleBiasBindings::PackedBf16x2(packed_sb.as_ref())
            }
            Self::SeparateF32 { scales, biases } => {
                QuantScaleBiasBindings::SeparateF32 { scales, biases }
            }
            Self::Mxfp4ScalesE8m0(scales) => {
                QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales.as_ref())
            }
        }
    }
}

/// One trailing contiguous expert bank `[start_expert..start_expert + expert_count)` within a
/// stacked `MoE` projection partitioned to stay within `max_storage_buffer_range` and `max_buffer_size`.
#[derive(Debug, Clone)]
pub struct StackedExpertBank {
    /// Inclusive first global expert index stored in this bank (`>= 1`).
    pub start_expert: u32,
    /// Number of contiguous experts stored in this bank (`>= 1`).
    pub expert_count: u32,
    /// Zero-offset packed quantized weight buffer for `start_expert..start_expert + expert_count`.
    pub w_q: Arc<TypedBuffer<u32>>,
    /// Zero-offset group scale/bias storage for `start_expert..start_expert + expert_count`.
    pub scale_bias: QuantScaleBiasBuffers,
}

impl StackedExpertBank {
    /// Total device memory held by this bank (`w_q` plus scale/bias buffers).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.w_q
            .size_bytes()
            .saturating_add(self.scale_bias.device_bytes())
    }

    /// Largest single storage-buffer binding byte range in this bank.
    #[must_use]
    pub fn max_binding_bytes(&self) -> u64 {
        self.w_q
            .size_bytes()
            .max(self.scale_bias.max_binding_bytes())
    }

    /// Borrows this bank as [`ExpertBankView`].
    #[must_use]
    pub fn as_view(&self) -> ExpertBankView<'_> {
        ExpertBankView {
            start_expert: self.start_expert,
            expert_count: self.expert_count,
            w_q: self.w_q.as_ref(),
            scale_bias: &self.scale_bias,
        }
    }
}

/// Borrowed zero-offset expert bank `[start_expert..start_expert + expert_count)` yielded by
/// [`DeviceQuantWeights::expert_banks`].
#[derive(Debug, Clone, Copy)]
pub struct ExpertBankView<'a> {
    /// Inclusive first global expert index in this bank.
    pub start_expert: u32,
    /// Number of contiguous experts in this bank (`>= 1`).
    pub expert_count: u32,
    /// Zero-offset packed weight buffer for this bank.
    pub w_q: &'a TypedBuffer<u32>,
    /// Zero-offset scale/bias storage for this bank.
    pub scale_bias: &'a QuantScaleBiasBuffers,
}

impl<'a> ExpertBankView<'a> {
    /// Converts this bank into [`QuantProjBindings`] ready for GPU dispatch.
    #[must_use]
    pub fn proj_bindings(self) -> QuantProjBindings<'a> {
        QuantProjBindings {
            w_q: self.w_q,
            sb: self.scale_bias.as_bindings(),
        }
    }

    /// Largest single storage-buffer binding byte range in this bank.
    #[must_use]
    pub fn max_binding_bytes(self) -> u64 {
        self.w_q
            .size_bytes()
            .max(self.scale_bias.max_binding_bytes())
    }
}

/// One affine-quantized (`Affine4`, lossless `Affine8`, or native `Kquant`) matrix resident on the device (`L180.A`).
#[derive(Debug, Clone)]
pub struct DeviceQuantWeights {
    /// Packed weight words (`8` nibbles/word for `Affine4`, `4` bytes/word for `Affine8`, or super-blocks for `Kquant`).
    pub w_q: Arc<TypedBuffer<u32>>,
    /// Strongly-typed group scale and bias storage (`PackedBf16x2` for `Affine4` on GPU, `SeparateF32` otherwise).
    pub scale_bias: QuantScaleBiasBuffers,
    /// Active quantization scheme (`Affine4` vs `Affine8 { group_size }` vs `Kquant`).
    pub scheme: QuantSchemeTag,
    /// Trailing expert banks when a stacked `MoE` table exceeds `max_storage_buffer_range.min(max_buffer_size)`
    /// (empty on all dense matrices and on stacked `MoE` projections that fit a single SSBO binding).
    pub extra_expert_banks: Vec<StackedExpertBank>,
}

fn upload_host_w_q_buffer(
    ctx: &dyn ComputeDevice,
    linear: &QuantLinear,
    words: usize,
    what: WeightRef,
) -> flm_common::Result<Arc<TypedBuffer<u32>>> {
    if linear.w_q.len() != words {
        return Err(length_mismatch(what, words, linear.w_q.len()));
    }
    if linear.w_q.is_mapped() {
        let bytes = linear.w_q.try_as_bytes()?;
        let keepalive: Arc<dyn Send + Sync> = Arc::new(linear.w_q.clone());
        let (buf, disposition) = try_import_or_stage_weight_bytes(ctx, bytes, keepalive, what)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(buf.size_bytes());
        if matches!(disposition, HostPagesReleaseDisposition::ReleaseDontNeed) {
            linear.w_q.advise_range_dontneed();
        }
        return Ok(Arc::new(buf));
    }
    let mut copy_res = Ok(());
    let buf = TypedBuffer::<u32>::storage_with_chunks(
        ctx,
        words,
        UPLOAD_CHUNK_WORDS,
        |word_offset, dst_words| {
            if copy_res.is_ok() && !dst_words.is_empty() {
                let end = word_offset.saturating_add(dst_words.len());
                copy_res = linear.w_q.copy_elem_range(word_offset..end, dst_words);
            }
        },
    )
    .map_err(|e| upload_failed(what, words.saturating_mul(U32_BYTES), &e))?;
    copy_res?;
    flm_ops::registry::record_gpu_weight_upload_bytes(buf.size_bytes());
    Ok(Arc::new(buf))
}

impl DeviceQuantWeights {
    /// Returns `Some(packed_sb)` when stored in single-source `bf16x2` `packed_sb` format (`Affine4` GPU).
    #[must_use]
    pub const fn packed_sb(&self) -> Option<&Arc<TypedBuffer<u32>>> {
        match &self.scale_bias {
            QuantScaleBiasBuffers::PackedBf16x2(psb) => Some(psb),
            QuantScaleBiasBuffers::SeparateF32 { .. }
            | QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => None,
        }
    }

    /// Returns `Some(scales_e8m0)` when stored in native compact `MXFP4` `E8M0` scale format.
    #[must_use]
    pub const fn mxfp4_scales_e8m0(&self) -> Option<&Arc<TypedBuffer<u32>>> {
        match &self.scale_bias {
            QuantScaleBiasBuffers::Mxfp4ScalesE8m0(scales) => Some(scales),
            QuantScaleBiasBuffers::PackedBf16x2(_) | QuantScaleBiasBuffers::SeparateF32 { .. } => {
                None
            }
        }
    }

    /// Returns `Some((scales, biases))` when stored as separate `f32` buffers (`Affine8`, `Kquant`, `CpuDevice`).
    #[must_use]
    pub const fn separate_f32(&self) -> Option<(&TypedBuffer<f32>, &TypedBuffer<f32>)> {
        match &self.scale_bias {
            QuantScaleBiasBuffers::SeparateF32 { scales, biases } => Some((scales, biases)),
            QuantScaleBiasBuffers::PackedBf16x2(_) | QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                None
            }
        }
    }

    /// Returns `true` when this device weight matrix uses lossless 8-bit `Affine8` encoding.
    #[must_use]
    pub const fn is_affine8(&self) -> bool {
        matches!(self.scheme, QuantSchemeTag::Affine8 { .. })
    }

    /// Returns `true` when this device weight matrix uses native compact `4.25 bpw` `MXFP4` encoding.
    #[must_use]
    pub const fn is_mxfp4(&self) -> bool {
        matches!(self.scheme, QuantSchemeTag::Mxfp4)
    }

    /// Returns `true` when this device weight matrix uses arbitrary sub-byte MLX `AffineBits` encoding.
    #[must_use]
    pub const fn is_affine_bits(&self) -> bool {
        matches!(self.scheme, QuantSchemeTag::AffineBits { .. })
    }

    /// Returns `true` when this device weight matrix uses non-`Affine4` (`Affine8`, `AffineBits`, `Kquant`, or `Mxfp4`) encoding.
    #[must_use]
    pub const fn is_non_affine4(&self) -> bool {
        !matches!(self.scheme, QuantSchemeTag::Affine4)
    }

    /// Returns `Some(group_size)` when encoded as `Affine8`, or `None` otherwise.
    #[must_use]
    pub const fn affine8_group_size(&self) -> Option<usize> {
        match self.scheme {
            QuantSchemeTag::Affine8 { group_size } => Some(group_size),
            QuantSchemeTag::Affine4
            | QuantSchemeTag::AffineBits { .. }
            | QuantSchemeTag::Kquant { .. }
            | QuantSchemeTag::Mxfp4 => None,
        }
    }

    /// Returns `Some(scheme)` when encoded as native 256-weight `Kquant`, or `None` otherwise.
    #[must_use]
    pub const fn kquant_scheme(&self) -> Option<flm_common::WeightScheme> {
        match self.scheme {
            QuantSchemeTag::Kquant { scheme } => Some(scheme),
            QuantSchemeTag::Affine4
            | QuantSchemeTag::Affine8 { .. }
            | QuantSchemeTag::AffineBits { .. }
            | QuantSchemeTag::Mxfp4 => None,
        }
    }

    /// Upload (or adopt) the device-resident form of `linear` (`L172.C.1`, `L180.A`).
    ///
    /// On GPU devices (`Vulkan` / `Wgpu`), `Affine4` matrices allocate ONLY `(w_q, packed_sb)`
    /// (`QuantScaleBiasBuffers::PackedBf16x2`) with zero widened `f32` scale or bias buffers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a constituent tensor is empty, has the wrong length, or fails upload.
    pub fn upload(
        ctx: &dyn ComputeDevice,
        linear: &QuantLinear,
        what: WeightRef,
    ) -> flm_common::Result<Self> {
        let extent = QuantExtent::of(linear, what)?;
        if matches!(extent.scheme, QuantSchemeTag::Mxfp4) {
            return mxfp4::upload_single_mxfp4_matrix(ctx, linear, extent, what);
        }
        if let QuantSchemeTag::AffineBits {
            bits,
            group_size,
            scales_bf16,
        } = extent.scheme
        {
            return super::affine_bits::upload_single_affine_bits_matrix(
                ctx,
                linear,
                extent,
                (bits, group_size, scales_bf16),
                what,
            );
        }
        if let QuantSchemeTag::Kquant { scheme } = extent.scheme {
            let Some(RepackedTiles::Kquant(mat)) = linear.repacked_tile_4x8() else {
                return Err(unsupported(what, ERR_EXPECTED_KQUANT_TILE));
            };
            if mat.w_q.len() != extent.words {
                return Err(length_mismatch(what, extent.words, mat.w_q.len()));
            }
            let same_device = linear
                .repacked_device_weak()
                .zip(affine8::resolve_live_device_weak(ctx))
                .is_some_and(|(lin_dev, ctx_dev)| {
                    lin_dev.strong_count() > 0 && std::sync::Weak::ptr_eq(lin_dev, &ctx_dev)
                });
            let w_q = match linear.device_weights.as_ref() {
                Some(buf) if buf.len() == extent.words && same_device => Arc::clone(buf),
                Some(buf) if buf.len() != extent.words => {
                    return Err(length_mismatch(what, extent.words, buf.len()));
                }
                Some(_) | None => {
                    let uploaded =
                        TypedBuffer::<u32>::storage_from(ctx, &mat.w_q).map_err(|e| {
                            upload_failed(what, extent.words.saturating_mul(U32_BYTES), &e)
                        })?;
                    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.size_bytes());
                    if let crate::modules::linear::KquantWords::Mapped {
                        store, tensor_name, ..
                    } = &mat.w_q
                        && let Err(err) = store.advise_tensor_dontneed(tensor_name)
                    {
                        tracing::debug!(
                            tensor = %tensor_name,
                            error = %err,
                            "Kquant DontNeed advice skipped after GPU upload"
                        );
                    }
                    Arc::new(uploaded)
                }
            };
            let scales = upload_f32(ctx, &[1.0_f32], what)?;
            let biases = upload_f32(ctx, &[0.0_f32], what)?;
            affine8::register_kquant_typed_buffer(&w_q, scheme);
            return Ok(Self {
                w_q,
                scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
                scheme: QuantSchemeTag::Kquant { scheme },
                extra_expert_banks: Vec::new(),
            });
        }
        if let QuantSchemeTag::Affine8 { group_size } = extent.scheme {
            let Some(RepackedTiles::Affine8(mat)) = linear.repacked_tile_4x8() else {
                return Err(unsupported(what, ERR_EXPECTED_AFFINE8_TILE));
            };
            if mat.w_q.len() != extent.words {
                return Err(length_mismatch(what, extent.words, mat.w_q.len()));
            }
            if mat.scales.len() != extent.groups {
                return Err(length_mismatch(what, extent.groups, mat.scales.len()));
            }
            if mat.biases.len() != extent.groups {
                return Err(length_mismatch(what, extent.groups, mat.biases.len()));
            }
            let same_device = linear
                .repacked_device_weak()
                .zip(affine8::resolve_live_device_weak(ctx))
                .is_some_and(|(lin_dev, ctx_dev)| {
                    lin_dev.strong_count() > 0 && std::sync::Weak::ptr_eq(lin_dev, &ctx_dev)
                });
            let w_q = match linear.device_weights.as_ref() {
                Some(buf) if buf.len() == extent.words && same_device => Arc::clone(buf),
                Some(buf) if buf.len() != extent.words => {
                    return Err(length_mismatch(what, extent.words, buf.len()));
                }
                Some(_) | None => {
                    let uploaded =
                        TypedBuffer::<u32>::storage_from(ctx, &mat.w_q).map_err(|e| {
                            upload_failed(what, extent.words.saturating_mul(U32_BYTES), &e)
                        })?;
                    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.size_bytes());
                    Arc::new(uploaded)
                }
            };
            let scales = upload_f32(ctx, &mat.scales, what)?;
            flm_ops::registry::record_gpu_weight_upload_bytes(scales.size_bytes());
            let biases = upload_f32(ctx, &mat.biases, what)?;
            flm_ops::registry::record_gpu_weight_upload_bytes(biases.size_bytes());
            affine8::register_affine8_typed_buffer(&w_q, group_size);
            return Ok(Self {
                w_q,
                scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
                scheme: QuantSchemeTag::Affine8 { group_size },
                extra_expert_banks: Vec::new(),
            });
        }

        let w_q = match linear.device_weights.as_ref() {
            Some(buf) if buf.len() == extent.words => Arc::clone(buf),
            Some(buf) => return Err(length_mismatch(what, extent.words, buf.len())),
            None => upload_host_w_q_buffer(ctx, linear, extent.words, what)?,
        };
        if !crate::modules::linear::is_cpu_reference_device(ctx) {
            let packed_sb =
                upload_packed_bf16_sb(ctx, &linear.scales, &linear.biases, extent.groups, what)?;
            flm_ops::registry::record_gpu_weight_upload_bytes(packed_sb.size_bytes());
            linear.scales.advise_range_dontneed();
            linear.biases.advise_range_dontneed();
            return Ok(Self {
                w_q,
                scale_bias: QuantScaleBiasBuffers::PackedBf16x2(packed_sb),
                scheme: QuantSchemeTag::Affine4,
                extra_expert_banks: Vec::new(),
            });
        }
        let scales = upload_bf16_as_f32(ctx, &linear.scales, extent.groups, what)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(scales.size_bytes());
        linear.scales.advise_range_dontneed();
        let biases = upload_bf16_as_f32(ctx, &linear.biases, extent.groups, what)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(biases.size_bytes());
        linear.biases.advise_range_dontneed();
        Ok(Self {
            w_q,
            scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        })
    }

    pub(super) fn upload_parts_individually(
        ctx: &dyn ComputeDevice,
        parts: &[(&QuantLinear, WeightRef)],
    ) -> flm_common::Result<(Option<Self>, Vec<Self>)> {
        let mut out = Vec::with_capacity(parts.len());
        for &(lin, what) in parts {
            out.push(Self::upload(ctx, lin, what)?);
        }
        Ok((None, out))
    }

    /// Upload a group of sibling projections sharing `in_features` and `group_size` into a
    /// single contiguous `(w_q, packed_sb)` allocation when alignment permits (`L180.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any constituent tensor is empty, has the wrong length, or fails upload.
    pub fn upload_concat_with_views(
        ctx: &dyn ComputeDevice,
        parts: &[(&QuantLinear, WeightRef)],
    ) -> flm_common::Result<(Option<Self>, Vec<Self>)> {
        concat::upload_concat_with_views_impl(ctx, parts)
    }

    /// Upload the expert dimension of a stacked projection in one buffer via parallel staging (`L153.E.3`, `L180.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the bundle is empty, the experts disagree on shape, or upload fails.
    pub fn upload_stacked(
        ctx: &dyn ComputeDevice,
        experts: &[&QuantLinear],
        what: WeightRef,
    ) -> flm_common::Result<Self> {
        upload_stacked_experts_parallel(ctx, experts, what)
    }

    /// Create a minimal 1-element dummy quant weights struct for streaming mode or absent projections.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn dummy(ctx: &dyn ComputeDevice) -> flm_common::Result<Self> {
        let w_q = TypedBuffer::<u32>::storage_from(ctx, &[0u32])
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_DUMMY_WQ}: {e}")))?;
        let scale_bias = if crate::modules::linear::is_cpu_reference_device(ctx) {
            let scales = TypedBuffer::<f32>::storage_from(ctx, &[1.0f32])
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DUMMY_SCALES}: {e}")))?;
            let biases = TypedBuffer::<f32>::storage_from(ctx, &[0.0f32])
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DUMMY_BIASES}: {e}")))?;
            QuantScaleBiasBuffers::SeparateF32 { scales, biases }
        } else {
            let packed_sb =
                TypedBuffer::<u32>::storage_from(ctx, &[DUMMY_PACKED_SB_UNIT_SCALE_WORD]).map_err(
                    |e| flm_common::Error::Compute(format!("{ERR_DUMMY_PACKED_SB}: {e}")),
                )?;
            QuantScaleBiasBuffers::PackedBf16x2(Arc::new(packed_sb))
        };
        Ok(Self {
            w_q: Arc::new(w_q),
            scale_bias,
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        })
    }

    /// Returns `true` when this stacked `MoE` projection is split across multiple SSBO-safe banks.
    #[must_use]
    pub const fn is_expert_banked(&self) -> bool {
        !self.extra_expert_banks.is_empty()
    }

    /// Total number of expert banks backing this projection (`1` when unbanked).
    #[must_use]
    pub const fn expert_bank_count(&self) -> usize {
        self.extra_expert_banks.len().saturating_add(1)
    }

    /// Largest single storage-buffer binding byte range across the primary buffer and all extra banks.
    #[must_use]
    pub fn max_binding_bytes(&self) -> u64 {
        let primary = self
            .w_q
            .size_bytes()
            .max(self.scale_bias.max_binding_bytes());
        self.extra_expert_banks
            .iter()
            .map(StackedExpertBank::max_binding_bytes)
            .fold(primary, u64::max)
    }

    /// Yields all contiguous expert banks `[start_expert..start_expert + expert_count)` partitioning
    /// `0..total_experts` without heap allocation.
    pub fn expert_banks(&self, total_experts: u32) -> impl Iterator<Item = ExpertBankView<'_>> {
        let primary_count = match self.extra_expert_banks.first() {
            Some(second_bank) => second_bank.start_expert,
            None => total_experts,
        };
        let primary = ExpertBankView {
            start_expert: 0,
            expert_count: primary_count,
            w_q: self.w_q.as_ref(),
            scale_bias: &self.scale_bias,
        };
        core::iter::once(primary).chain(
            self.extra_expert_banks
                .iter()
                .map(StackedExpertBank::as_view),
        )
    }

    /// Total device bytes held by this matrix (including `packed_sb`/`scales`/`biases` and any extra expert banks).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let primary = self
            .w_q
            .size_bytes()
            .saturating_add(self.scale_bias.device_bytes());
        self.extra_expert_banks
            .iter()
            .map(StackedExpertBank::device_bytes)
            .fold(primary, u64::saturating_add)
    }

    /// Bindings of this projection together with `lora`, when a delta is loaded for it.
    #[must_use]
    pub fn with_lora<'a>(&'a self, lora: Option<&'a DeviceLoraWeights>) -> ProjBindings<'a> {
        ProjBindings {
            quant: self.into(),
            lora: lora.map(LoraBindings::from),
        }
    }
}

/// Device-resident weights for a single `LoRA` delta adapter ($y \mathrel{+}= \text{scale} \cdot B(A(x))$).
#[derive(Debug)]
pub struct DeviceLoraWeights {
    /// Down-projection matrix $A$ in row-major order ($r \times in\_features$).
    pub lora_a: Arc<TypedBuffer<f32>>,
    /// Up-projection matrix $B$ in row-major order ($out\_features \times r$).
    pub lora_b: TypedBuffer<f32>,
    /// Scaling factor $\alpha / r$ (typically 2.0).
    pub scale: f32,
    /// Rank $r$ (typically 16).
    pub rank: u32,
    /// Number of input features.
    pub in_features: u32,
    /// Number of output features.
    pub out_features: u32,
}

impl DeviceLoraWeights {
    /// Upload the device-resident form of a [`crate::modules::lora::LoraDelta`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if matrix lengths are mismatched or buffer allocation fails.
    pub fn upload(
        ctx: &dyn ComputeDevice,
        lora: &crate::modules::lora::LoraDelta,
        what: WeightRef,
    ) -> flm_common::Result<Self> {
        let expected_a = lora.rank.saturating_mul(lora.in_features);
        if lora.lora_a.len() != expected_a {
            return Err(length_mismatch(what, expected_a, lora.lora_a.len()));
        }
        let expected_b = lora.out_features.saturating_mul(lora.rank);
        if lora.lora_b.len() != expected_b {
            return Err(length_mismatch(what, expected_b, lora.lora_b.len()));
        }
        let buf_a = upload_f32(ctx, &lora.lora_a, what)?;
        let buf_b = upload_f32(ctx, &lora.lora_b, what)?;
        Ok(Self {
            lora_a: Arc::new(buf_a),
            lora_b: buf_b,
            scale: lora.scale,
            rank: u32::try_from(lora.rank)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_LORA_RANK_OVERFLOW}: {e}")))?,
            in_features: u32::try_from(lora.in_features)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_LORA_IN_OVERFLOW}: {e}")))?,
            out_features: u32::try_from(lora.out_features)
                .map_err(|e| flm_common::Error::Config(format!("{ERR_LORA_OUT_OVERFLOW}: {e}")))?,
        })
    }

    /// Total device bytes held by this adapter's weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.lora_a
            .size_bytes()
            .saturating_add(self.lora_b.size_bytes())
    }
}

impl<'a> From<&'a DeviceQuantWeights> for QuantProjBindings<'a> {
    fn from(weights: &'a DeviceQuantWeights) -> Self {
        Self {
            w_q: weights.w_q.as_ref(),
            sb: weights.scale_bias.as_bindings(),
        }
    }
}

impl<'a> From<&'a DeviceLoraWeights> for LoraBindings<'a> {
    fn from(weights: &'a DeviceLoraWeights) -> Self {
        Self {
            a: weights.lora_a.as_ref(),
            b: &weights.lora_b,
        }
    }
}
