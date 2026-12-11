//! Parallel and serial stacked expert weight uploads (`Affine4` `packed_sb` and lossless `Affine8`, `L153.E.3`, `L172.C.1`, `L180.A`).

use std::sync::Arc;

use gpu_compute::{ComputeDevice, TypedBuffer};

use super::{
    BF16_BYTES, DeviceQuantWeights, F32_BYTES, HostPagesReleaseDisposition, QuantScaleBiasBuffers,
    StackedExpertBank, U32_BYTES,
    affine8::{register_affine8_typed_buffer, register_kquant_typed_buffer},
    convert_bf16_scales_to_f32_serial_cpu, pack_bf16_sb_bytes, pack_bf16_sb_serial_cpu,
    try_import_or_stage_weight_bytes, upload_f32, widen_bf16_scales_gpu_or_simd,
};
use crate::{
    model::graph_weights::types::{
        QuantExtent, QuantSchemeTag, WeightRef, empty_weight, length_mismatch, unsupported,
        upload_failed,
    },
    modules::{
        linear::{QuantBuffer, QuantLinear, RepackedTiles},
        moe::kquant_stacked_expert_stride_words,
    },
};

/// Device-resident stacked expert matrix (`[num_experts * out_features, in_features]`).
///
/// Uses single-source `bf16x2` `packed_sb` on GPU for `Affine4` (`L180.A`) and native K-quant
/// blocks with zero `Affine8` widening for GGUF K-quant / block-quant experts (`L190.C`).
pub type StackedQuantizedWeights = DeviceQuantWeights;

const PARALLEL_EXPERT_STAGE_WORKERS: usize = 4;
const ERR_EXPERT_SHAPE_MISMATCH: &str =
    "routed experts of one layer must share a single quantised shape";
const ERR_EXPECTED_AFFINE8_TILE: &str = "expected RepackedTiles::Affine8 for Affine8 expert";
const ERR_EXPECTED_AFFINE_BITS_TILE: &str =
    "expected RepackedTiles::AffineBits for AffineBits expert";
const ERR_EXPECTED_KQUANT_TILE: &str = "expected RepackedTiles::Kquant for Kquant expert";
const ERR_WQ_WORKER_PANIC: &str = "parallel w_q upload worker panicked";
const ERR_SCALES_WORKER_PANIC: &str = "parallel scales upload worker panicked";
const ERR_BF16_STAGE_WORKER_PANIC: &str = "parallel bf16 scale/bias stage worker panicked";
const LOG_RETAINED_ZERO_COPY: &str = "Retained zero-copy host weight pages for stacked experts";
const LOG_MMAP_SLICE_ERR: &str = "failed to create contiguous mmap slice for stacked experts";
const LOG_TARGET_QUANT: &str = "flm_model::quant";

pub(super) fn validate_stacked_experts(
    experts: &[&QuantLinear],
    what: WeightRef,
) -> flm_common::Result<QuantExtent> {
    let Some(first) = experts.first() else {
        return Err(empty_weight(what));
    };
    let extent = QuantExtent::of(first, what)?;
    for expert in experts {
        let expert_ext = QuantExtent::of(expert, what)?;
        if expert.in_features != first.in_features
            || expert.out_features != first.out_features
            || expert.group_size != first.group_size
            || expert_ext.scheme != extent.scheme
        {
            return Err(unsupported(what, ERR_EXPERT_SHAPE_MISMATCH));
        }
        match extent.scheme {
            QuantSchemeTag::Affine8 { .. } => {
                let Some(RepackedTiles::Affine8(mat)) = expert.repacked_tile_4x8() else {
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
            }
            QuantSchemeTag::AffineBits {
                bits,
                group_size,
                scales_bf16,
            } => {
                let Some(RepackedTiles::AffineBits(mat)) = expert.repacked_tile_4x8() else {
                    return Err(unsupported(what, ERR_EXPECTED_AFFINE_BITS_TILE));
                };
                if mat.bits != bits
                    || mat.group_size != group_size
                    || mat.scales_are_bf16 != scales_bf16
                {
                    return Err(unsupported(what, ERR_EXPERT_SHAPE_MISMATCH));
                }
                if mat.w_q.len() != extent.words {
                    return Err(length_mismatch(what, extent.words, mat.w_q.len()));
                }
                if mat.scales_f16.len() != extent.groups {
                    return Err(length_mismatch(what, extent.groups, mat.scales_f16.len()));
                }
                if mat.biases_f16.len() != extent.groups {
                    return Err(length_mismatch(what, extent.groups, mat.biases_f16.len()));
                }
            }
            QuantSchemeTag::Kquant { scheme } => {
                let Some(RepackedTiles::Kquant(mat)) = expert.repacked_tile_4x8() else {
                    return Err(unsupported(what, ERR_EXPECTED_KQUANT_TILE));
                };
                if mat.scheme != scheme {
                    return Err(unsupported(what, ERR_EXPERT_SHAPE_MISMATCH));
                }
                if mat.w_q.len() != extent.words {
                    return Err(length_mismatch(what, extent.words, mat.w_q.len()));
                }
            }
            QuantSchemeTag::Mxfp4 => {
                let Some(RepackedTiles::Mxfp4(mat)) = expert.repacked_tile_4x8() else {
                    return Err(unsupported(
                        what,
                        "expected RepackedTiles::Mxfp4 for MXFP4 expert",
                    ));
                };
                let w_len = mat.w_q_word_len();
                if w_len != extent.words {
                    return Err(length_mismatch(what, extent.words, w_len));
                }
                let expected_scale_bytes = expert
                    .out_features
                    .saturating_mul(expert.in_features.div_euclid(flm_quant::MXFP4_GROUP_SIZE));
                let s_len = mat.scales_byte_len();
                if s_len != expected_scale_bytes {
                    return Err(length_mismatch(what, expected_scale_bytes, s_len));
                }
            }
            QuantSchemeTag::Affine4 => {
                if expert.w_q.len() != extent.words {
                    return Err(length_mismatch(what, extent.words, expert.w_q.len()));
                }
                if expert.scales.len() != extent.groups {
                    return Err(length_mismatch(what, extent.groups, expert.scales.len()));
                }
                if expert.biases.len() != extent.groups {
                    return Err(length_mismatch(what, extent.groups, expert.biases.len()));
                }
            }
        }
    }
    Ok(extent)
}

fn stage_expert_w_q_parallel(
    experts: &[&QuantLinear],
    expert_w_q_bytes: usize,
    w_q_staged: &mut [u8],
    what: WeightRef,
) -> flm_common::Result<()> {
    let expected_total = experts.len().saturating_mul(expert_w_q_bytes);
    if w_q_staged.len() != expected_total {
        return Err(length_mismatch(what, expected_total, w_q_staged.len()));
    }
    let worker_count = experts.len().clamp(1, PARALLEL_EXPERT_STAGE_WORKERS);
    let experts_per_worker = experts.len().div_ceil(worker_count).max(1);
    let bytes_per_worker = experts_per_worker.saturating_mul(expert_w_q_bytes);
    if bytes_per_worker == 0 {
        return Ok(());
    }
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(worker_count);
        for (expert_chunk, dst_chunk) in experts
            .chunks(experts_per_worker)
            .zip(w_q_staged.chunks_mut(bytes_per_worker))
        {
            handles.push(s.spawn(move || -> flm_common::Result<()> {
                for (expert, dst) in expert_chunk
                    .iter()
                    .zip(dst_chunk.chunks_exact_mut(expert_w_q_bytes))
                {
                    expert.w_q.copy_bytes_into(dst)?;
                    expert.w_q.advise_range_dontneed();
                }
                Ok(())
            }));
        }
        let mut first_err: Option<flm_common::Error> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(panic_payload) => {
                    tracing::error!(?panic_payload, "{ERR_WQ_WORKER_PANIC}");
                    if first_err.is_none() {
                        first_err = Some(flm_common::Error::Compute(format!(
                            "{what}: {ERR_WQ_WORKER_PANIC}"
                        )));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    })
}

fn stage_expert_packed_sb_parallel(
    experts: &[&QuantLinear],
    groups_per_expert: usize,
    staged: &mut [u32],
    what: WeightRef,
) -> flm_common::Result<()> {
    let expected_total = experts.len().saturating_mul(groups_per_expert);
    if staged.len() != expected_total {
        return Err(length_mismatch(what, expected_total, staged.len()));
    }
    let worker_count = experts.len().clamp(1, PARALLEL_EXPERT_STAGE_WORKERS);
    let experts_per_worker = experts.len().div_ceil(worker_count).max(1);
    let groups_per_worker = experts_per_worker.saturating_mul(groups_per_expert);
    if groups_per_worker == 0 {
        return Ok(());
    }
    let expected_bytes = groups_per_expert.saturating_mul(BF16_BYTES);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(worker_count);
        for (expert_chunk, dst_chunk) in experts
            .chunks(experts_per_worker)
            .zip(staged.chunks_mut(groups_per_worker))
        {
            handles.push(s.spawn(move || -> flm_common::Result<()> {
                for (expert, dst) in expert_chunk
                    .iter()
                    .zip(dst_chunk.chunks_exact_mut(groups_per_expert))
                {
                    expert
                        .scales
                        .with_bytes(|s_bytes| -> flm_common::Result<()> {
                            if s_bytes.len() != expected_bytes {
                                return Err(length_mismatch(what, expected_bytes, s_bytes.len()));
                            }
                            expert
                                .biases
                                .with_bytes(|b_bytes| -> flm_common::Result<()> {
                                    if b_bytes.len() != expected_bytes {
                                        return Err(length_mismatch(
                                            what,
                                            expected_bytes,
                                            b_bytes.len(),
                                        ));
                                    }
                                    pack_bf16_sb_bytes(s_bytes, b_bytes, dst);
                                    Ok(())
                                })?
                        })??;
                    expert.scales.advise_range_dontneed();
                    expert.biases.advise_range_dontneed();
                }
                Ok(())
            }));
        }
        let mut first_err: Option<flm_common::Error> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(panic_payload) => {
                    tracing::error!(?panic_payload, "{ERR_BF16_STAGE_WORKER_PANIC}");
                    if first_err.is_none() {
                        first_err = Some(flm_common::Error::Compute(format!(
                            "{what}: {ERR_BF16_STAGE_WORKER_PANIC}"
                        )));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    })
}

fn stage_expert_bf16_parallel<F>(
    experts: &[&QuantLinear],
    groups_per_expert: usize,
    staged: &mut [f32],
    what: WeightRef,
    select_buf: F,
) -> flm_common::Result<()>
where
    F: Fn(&QuantLinear) -> &QuantBuffer<half::bf16> + Copy + Send + Sync,
{
    let expected_total = experts.len().saturating_mul(groups_per_expert);
    if staged.len() != expected_total {
        return Err(length_mismatch(what, expected_total, staged.len()));
    }
    let worker_count = experts.len().clamp(1, PARALLEL_EXPERT_STAGE_WORKERS);
    let experts_per_worker = experts.len().div_ceil(worker_count).max(1);
    let groups_per_worker = experts_per_worker.saturating_mul(groups_per_expert);
    if groups_per_worker == 0 {
        return Ok(());
    }
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(worker_count);
        for (expert_chunk, dst_chunk) in experts
            .chunks(experts_per_worker)
            .zip(staged.chunks_mut(groups_per_worker))
        {
            handles.push(s.spawn(move || -> flm_common::Result<()> {
                for (expert, dst) in expert_chunk
                    .iter()
                    .zip(dst_chunk.chunks_exact_mut(groups_per_expert))
                {
                    let buf = select_buf(expert);
                    let expected_bytes = dst.len().saturating_mul(BF16_BYTES);
                    buf.with_bytes(|bytes| -> flm_common::Result<()> {
                        if bytes.len() != expected_bytes {
                            return Err(length_mismatch(what, expected_bytes, bytes.len()));
                        }
                        widen_bf16_scales_gpu_or_simd(bytes, dst);
                        Ok(())
                    })??;
                    buf.advise_range_dontneed();
                }
                Ok(())
            }));
        }
        let mut first_err: Option<flm_common::Error> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(panic_payload) => {
                    tracing::error!(?panic_payload, "{ERR_BF16_STAGE_WORKER_PANIC}");
                    if first_err.is_none() {
                        first_err = Some(flm_common::Error::Compute(format!(
                            "{what}: {ERR_BF16_STAGE_WORKER_PANIC}"
                        )));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    })
}

fn detect_contiguous_w_q_mmap<'a>(
    experts: &'a [&QuantLinear],
    expert_w_q_bytes: usize,
) -> Option<(&'a [u8], Arc<dyn Send + Sync>)> {
    let first = experts.first()?;
    let Ok(expert_w_q_bytes_u64) = u64::try_from(expert_w_q_bytes) else {
        tracing::debug!(expert_w_q_bytes, "expert_w_q_bytes overflowed u64");
        return None;
    };
    if let QuantBuffer::ZeroCopy {
        source, byte_range, ..
    } = &first.w_q
    {
        let mut expected_offset = byte_range.start;
        for expert in experts {
            if let QuantBuffer::ZeroCopy {
                source: cur_src,
                byte_range: cur_range,
                ..
            } = &expert.w_q
            {
                if !Arc::ptr_eq(source, cur_src)
                    || cur_range.start != expected_offset
                    || cur_range.end.saturating_sub(cur_range.start) != expert_w_q_bytes_u64
                {
                    return None;
                }
                expected_offset = expected_offset.saturating_add(expert_w_q_bytes_u64);
            } else {
                return None;
            }
        }
        let full_range = byte_range.start..expected_offset;
        let slice = match source.source().slice_u64(full_range) {
            Ok(sl) => sl,
            Err(e) => {
                tracing::debug!(
                    target: LOG_TARGET_QUANT,
                    error = %e,
                    "{LOG_MMAP_SLICE_ERR}"
                );
                return None;
            }
        };
        let cloned = Arc::clone(source);
        let keepalive: Arc<dyn Send + Sync> = cloned;
        Some((slice, keepalive))
    } else {
        None
    }
}

fn copy_stacked_affine8_slices<T, F>(
    experts: &[&QuantLinear],
    elems_per_expert: usize,
    dst_all: &mut [T],
    what: WeightRef,
    select_slice: F,
) -> flm_common::Result<()>
where
    T: Copy,
    F: Fn(&flm_quant::Affine8QuantizedMat) -> &[T],
{
    let expected_total = experts.len().saturating_mul(elems_per_expert);
    if dst_all.len() != expected_total {
        return Err(length_mismatch(what, expected_total, dst_all.len()));
    }
    for (expert, dst) in experts
        .iter()
        .zip(dst_all.chunks_exact_mut(elems_per_expert))
    {
        let Some(RepackedTiles::Affine8(mat)) = expert.repacked_tile_4x8() else {
            return Err(unsupported(what, ERR_EXPECTED_AFFINE8_TILE));
        };
        let src = select_slice(mat);
        if src.len() != dst.len() {
            return Err(length_mismatch(what, dst.len(), src.len()));
        }
        dst.copy_from_slice(src);
    }
    Ok(())
}

fn copy_stacked_kquant_words(
    experts: &[&QuantLinear],
    expert_words: usize,
    stride_words: usize,
    dst_all: &mut [u32],
    what: WeightRef,
) -> flm_common::Result<()> {
    let expected_total = experts.len().saturating_mul(stride_words);
    if dst_all.len() != expected_total {
        return Err(length_mismatch(what, expected_total, dst_all.len()));
    }
    for (expert, dst_slot) in experts.iter().zip(dst_all.chunks_exact_mut(stride_words)) {
        let Some(RepackedTiles::Kquant(mat)) = expert.repacked_tile_4x8() else {
            return Err(unsupported(what, ERR_EXPECTED_KQUANT_TILE));
        };
        let src: &[u32] = &mat.w_q;
        if src.len() != expert_words {
            return Err(length_mismatch(what, expert_words, src.len()));
        }
        let Some(dst_active) = dst_slot.get_mut(..expert_words) else {
            return Err(length_mismatch(what, expert_words, dst_slot.len()));
        };
        dst_active.copy_from_slice(src);
        if let Some(pad) = dst_slot.get_mut(expert_words..) {
            pad.fill(0);
        }
    }
    Ok(())
}

pub(in crate::model::graph_weights) fn device_max_ssbo_binding_bytes(
    ctx: &dyn ComputeDevice,
) -> u64 {
    let caps = ctx.caps();
    let max_range = if caps.max_storage_buffer_range > 0 {
        caps.max_storage_buffer_range
    } else {
        u64::MAX
    };
    let max_buf = if caps.max_buffer_size > 0 {
        caps.max_buffer_size
    } else {
        u64::MAX
    };
    max_range.min(max_buf)
}

/// Computes the maximum number of contiguous routed experts (`1..=expert_count`) whose stacked
/// buffers each stay strictly within `max_bind_bytes` (`caps.max_storage_buffer_range.min(caps.max_buffer_size)`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `expert_count == 0`, `single_expert_max_bytes` overflows `u64`,
/// or a single expert exceeds `max_bind_bytes`.
pub fn compute_stacked_experts_per_bank(
    max_bind_bytes: u64,
    single_expert_max_bytes: usize,
    expert_count: usize,
    what: WeightRef,
) -> flm_common::Result<usize> {
    if expert_count == 0 {
        return Err(empty_weight(what));
    }
    if single_expert_max_bytes == 0 {
        return Ok(expert_count);
    }
    let single_u64 = u64::try_from(single_expert_max_bytes).map_err(|err| {
        flm_common::Error::InvalidShape(format!(
            "{what}: single-expert byte footprint {single_expert_max_bytes} overflows u64: {err}"
        ))
    })?;
    if single_u64 > max_bind_bytes {
        return Err(flm_common::Error::Compute(format!(
            "{what}: single routed expert requires {single_u64} bytes, exceeding device SSBO binding ceiling {max_bind_bytes} bytes"
        )));
    }
    let fitting_u64 = max_bind_bytes.div_euclid(single_u64);
    let fitting = match usize::try_from(fitting_u64) {
        Ok(v) => v.clamp(1, expert_count),
        Err(err) => {
            tracing::trace!(
                fitting_u64,
                error = %err,
                "stacked experts_per_bank exceeds usize::MAX; clamping to expert_count"
            );
            expert_count
        }
    };
    Ok(fitting)
}

pub(in crate::model::graph_weights) fn upload_expert_banks_with<F>(
    experts: &[&QuantLinear],
    experts_per_bank: usize,
    what: WeightRef,
    mut upload_single_bank: F,
) -> flm_common::Result<DeviceQuantWeights>
where
    F: FnMut(&[&QuantLinear]) -> flm_common::Result<DeviceQuantWeights>,
{
    if experts_per_bank >= experts.len() {
        return upload_single_bank(experts);
    }
    let mut chunks = experts.chunks(experts_per_bank);
    let Some(first_chunk) = chunks.next() else {
        return Err(empty_weight(what));
    };
    let mut primary = upload_single_bank(first_chunk)?;
    let mut cursor = first_chunk.len();
    let extra_cap = experts
        .len()
        .saturating_sub(first_chunk.len())
        .div_ceil(experts_per_bank);
    let mut extra_banks = Vec::with_capacity(extra_cap);
    for chunk in chunks {
        let bank = upload_single_bank(chunk)?;
        let start_expert = u32::try_from(cursor).map_err(|err| {
            flm_common::Error::InvalidShape(format!(
                "{what}: expert bank start {cursor} overflows u32: {err}"
            ))
        })?;
        let expert_count = u32::try_from(chunk.len()).map_err(|err| {
            flm_common::Error::InvalidShape(format!(
                "{what}: expert bank count {} overflows u32: {err}",
                chunk.len()
            ))
        })?;
        extra_banks.push(StackedExpertBank {
            start_expert,
            expert_count,
            w_q: bank.w_q,
            scale_bias: bank.scale_bias,
        });
        cursor = cursor.saturating_add(chunk.len());
    }
    tracing::debug!(
        target: LOG_TARGET_QUANT,
        weight = %what,
        total_experts = experts.len(),
        experts_per_bank,
        bank_count = extra_banks.len().saturating_add(1),
        "Partitioned stacked MoE experts into SSBO-safe device banks"
    );
    primary.extra_expert_banks = extra_banks;
    Ok(primary)
}

fn upload_single_kquant_expert_bank(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    stride_words: usize,
    scheme: flm_common::WeightScheme,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let total_words = stride_words.saturating_mul(experts.len());
    let mut stage_res: flm_common::Result<()> = Ok(());
    let w_q = TypedBuffer::<u32>::storage_with(ctx, total_words, |dst_words| {
        stage_res = copy_stacked_kquant_words(experts, extent.words, stride_words, dst_words, what);
    })
    .map_err(|e| upload_failed(what, total_words.saturating_mul(U32_BYTES), &e))?;
    stage_res?;
    let scales = upload_f32(ctx, &[1.0_f32], what)?;
    let biases = upload_f32(ctx, &[0.0_f32], what)?;
    register_kquant_typed_buffer(&w_q, scheme);
    let uploaded = DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
        scheme: QuantSchemeTag::Kquant { scheme },
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
    Ok(uploaded)
}

fn upload_stacked_kquant_experts(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    scheme: flm_common::WeightScheme,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let stride_words = kquant_stacked_expert_stride_words(ctx, extent.words);
    let max_bind = device_max_ssbo_binding_bytes(ctx);
    let strided_bytes = stride_words.saturating_mul(U32_BYTES);
    let tight_bytes = extent.words.saturating_mul(U32_BYTES);
    let strided_u64 = u64::try_from(strided_bytes).map_err(|err| {
        flm_common::Error::InvalidShape(format!(
            "{what}: kquant strided expert bytes {strided_bytes} overflow u64: {err}"
        ))
    })?;
    let experts_per_bank = if strided_u64 <= max_bind {
        compute_stacked_experts_per_bank(max_bind, strided_bytes, experts.len(), what)?
    } else {
        let _single_check = compute_stacked_experts_per_bank(max_bind, tight_bytes, 1, what)?;
        1
    };
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        let bank_stride = if bank_experts.len() == 1 && strided_u64 > max_bind {
            extent.words
        } else {
            stride_words
        };
        upload_single_kquant_expert_bank(ctx, bank_experts, extent, bank_stride, scheme, what)
    })
}

fn upload_single_affine8_expert_bank(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    group_size: usize,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let count = experts.len();
    let total_words = extent.words.saturating_mul(count);
    let total_groups = extent.groups.saturating_mul(count);
    let mut w_q_stage: flm_common::Result<()> = Ok(());
    let w_q = TypedBuffer::<u32>::storage_with(ctx, total_words, |dst_words| {
        w_q_stage = copy_stacked_affine8_slices(experts, extent.words, dst_words, what, |m| &m.w_q);
    })
    .map_err(|e| upload_failed(what, total_words.saturating_mul(U32_BYTES), &e))?;
    w_q_stage?;
    let mut scales_stage: flm_common::Result<()> = Ok(());
    let scales = TypedBuffer::<f32>::storage_with(ctx, total_groups, |dst_scales| {
        scales_stage =
            copy_stacked_affine8_slices(experts, extent.groups, dst_scales, what, |m| &m.scales);
    })
    .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
    scales_stage?;
    let mut biases_stage: flm_common::Result<()> = Ok(());
    let biases = TypedBuffer::<f32>::storage_with(ctx, total_groups, |dst_biases| {
        biases_stage =
            copy_stacked_affine8_slices(experts, extent.groups, dst_biases, what, |m| &m.biases);
    })
    .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
    biases_stage?;
    register_affine8_typed_buffer(&w_q, group_size);
    let uploaded = DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
        scheme: QuantSchemeTag::Affine8 { group_size },
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
    Ok(uploaded)
}

fn upload_stacked_affine8_experts(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    group_size: usize,
    what: WeightRef,
) -> flm_common::Result<DeviceQuantWeights> {
    let single_max_bytes = extent
        .words
        .saturating_mul(U32_BYTES)
        .max(extent.groups.saturating_mul(F32_BYTES));
    let experts_per_bank = compute_stacked_experts_per_bank(
        device_max_ssbo_binding_bytes(ctx),
        single_max_bytes,
        experts.len(),
        what,
    )?;
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        upload_single_affine8_expert_bank(ctx, bank_experts, extent, group_size, what)
    })
}

fn upload_stacked_w_q_buffer(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    expert_w_q_bytes: usize,
    total_w_q_bytes: usize,
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<u32>> {
    if let Some((contiguous_slice, keepalive)) =
        detect_contiguous_w_q_mmap(experts, expert_w_q_bytes)
        && ctx.can_import_host_pages_zero_copy(contiguous_slice)
    {
        let (buf, disposition) =
            try_import_or_stage_weight_bytes(ctx, contiguous_slice, keepalive, what)?;
        if matches!(
            disposition,
            HostPagesReleaseDisposition::RetainZeroCopyPages
        ) {
            tracing::debug!("{LOG_RETAINED_ZERO_COPY}");
        } else {
            for expert in experts {
                expert.w_q.advise_range_dontneed();
            }
        }
        return Ok(buf);
    }

    let total_words = total_w_q_bytes.div_euclid(U32_BYTES);
    let mut stage_res: flm_common::Result<()> = Ok(());
    let buf = TypedBuffer::<u32>::storage_with(ctx, total_words, |dst_words| {
        stage_res = stage_expert_w_q_parallel(
            experts,
            expert_w_q_bytes,
            bytemuck::cast_slice_mut(dst_words),
            what,
        );
    })
    .map_err(|e| upload_failed(what, total_w_q_bytes, &e))?;
    stage_res?;
    Ok(buf)
}

fn upload_single_affine4_expert_bank_parallel(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    what: WeightRef,
) -> flm_common::Result<StackedQuantizedWeights> {
    let count = experts.len();
    let expert_w_q_bytes = extent.words.saturating_mul(U32_BYTES);
    let total_w_q_bytes = expert_w_q_bytes.saturating_mul(count);
    let total_groups = extent.groups.saturating_mul(count);

    if !crate::modules::linear::is_cpu_reference_device(ctx) {
        let (w_q_res, packed_sb_res) = std::thread::scope(|s| {
            let w_q_handle = s.spawn(move || {
                upload_stacked_w_q_buffer(ctx, experts, expert_w_q_bytes, total_w_q_bytes, what)
            });
            let packed_sb_out = (|| -> flm_common::Result<TypedBuffer<u32>> {
                let mut stage_res: flm_common::Result<()> = Ok(());
                let buf = TypedBuffer::<u32>::storage_with(ctx, total_groups, |psb_staged| {
                    stage_res =
                        stage_expert_packed_sb_parallel(experts, extent.groups, psb_staged, what);
                })
                .map_err(|e| upload_failed(what, total_groups.saturating_mul(U32_BYTES), &e))?;
                stage_res?;
                Ok(buf)
            })();
            let w_q_out: flm_common::Result<TypedBuffer<u32>> = match w_q_handle.join() {
                Ok(res) => res,
                Err(panic_payload) => {
                    tracing::error!(?panic_payload, "{ERR_WQ_WORKER_PANIC}");
                    return Err(flm_common::Error::Compute(format!(
                        "{what}: {ERR_WQ_WORKER_PANIC}"
                    )));
                }
            };
            Ok::<_, flm_common::Error>((w_q_out, packed_sb_out))
        })?;
        let uploaded = DeviceQuantWeights {
            w_q: Arc::new(w_q_res?),
            scale_bias: QuantScaleBiasBuffers::PackedBf16x2(Arc::new(packed_sb_res?)),
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        };
        flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
        return Ok(uploaded);
    }

    let (w_q_res, scales_res, biases_res) = std::thread::scope(|s| {
        let w_q_handle = s.spawn(move || {
            upload_stacked_w_q_buffer(ctx, experts, expert_w_q_bytes, total_w_q_bytes, what)
        });
        let scales_handle = s.spawn(move || {
            let mut stage_res: flm_common::Result<()> = Ok(());
            let buf = TypedBuffer::<f32>::storage_with(ctx, total_groups, |scales_staged| {
                stage_res = stage_expert_bf16_parallel(
                    experts,
                    extent.groups,
                    scales_staged,
                    what,
                    |expert| &expert.scales,
                );
            })
            .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
            stage_res?;
            Ok(buf)
        });
        let biases_out = (|| -> flm_common::Result<TypedBuffer<f32>> {
            let mut stage_res: flm_common::Result<()> = Ok(());
            let buf = TypedBuffer::<f32>::storage_with(ctx, total_groups, |biases_staged| {
                stage_res = stage_expert_bf16_parallel(
                    experts,
                    extent.groups,
                    biases_staged,
                    what,
                    |expert| &expert.biases,
                );
            })
            .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
            stage_res?;
            Ok(buf)
        })();
        let w_q_out: flm_common::Result<TypedBuffer<u32>> = match w_q_handle.join() {
            Ok(res) => res,
            Err(panic_payload) => {
                tracing::error!(?panic_payload, "{ERR_WQ_WORKER_PANIC}");
                return Err(flm_common::Error::Compute(format!(
                    "{what}: {ERR_WQ_WORKER_PANIC}"
                )));
            }
        };
        let scales_out: flm_common::Result<TypedBuffer<f32>> = match scales_handle.join() {
            Ok(res) => res,
            Err(panic_payload) => {
                tracing::error!(?panic_payload, "{ERR_SCALES_WORKER_PANIC}");
                return Err(flm_common::Error::Compute(format!(
                    "{what}: {ERR_SCALES_WORKER_PANIC}"
                )));
            }
        };
        Ok::<_, flm_common::Error>((w_q_out, scales_out, biases_out))
    })?;

    let uploaded = DeviceQuantWeights {
        w_q: Arc::new(w_q_res?),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 {
            scales: scales_res?,
            biases: biases_res?,
        },
        scheme: QuantSchemeTag::Affine4,
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
    Ok(uploaded)
}

/// Parallel static expert staging and upload across scoped workers (`L153.E.3`, `L172.C.1`, `L180.A`).
///
/// On GPU devices (`Vulkan` / `Wgpu`), `Affine4` routed experts allocate ONLY `(w_q, packed_sb)`
/// (`QuantScaleBiasBuffers::PackedBf16x2`), reclaiming `~414 MiB` of widened `f32` scale/bias
/// buffers on 23-layer 128-expert 8B MoE checkpoints. Whenever the full expert stack exceeds
/// `caps.max_storage_buffer_range.min(caps.max_buffer_size)` (e.g. `256 MiB` on ARM Mali or
/// `128 MiB` on `WebGPU`), partitions experts into contiguous zero-offset [`StackedExpertBank`]s.
///
/// # Errors
/// Returns [`flm_common::Error`] if `experts` is empty, shapes mismatch, or device allocation fails.
pub fn upload_stacked_experts_parallel(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    what: WeightRef,
) -> flm_common::Result<StackedQuantizedWeights> {
    let extent = validate_stacked_experts(experts, what)?;
    if let QuantSchemeTag::AffineBits {
        bits,
        group_size,
        scales_bf16,
    } = extent.scheme
    {
        return super::super::affine_bits::upload_stacked_affine_bits_experts(
            ctx,
            experts,
            extent,
            (bits, group_size, scales_bf16),
            what,
        );
    }
    if matches!(extent.scheme, QuantSchemeTag::Mxfp4) {
        return super::mxfp4::upload_stacked_mxfp4_experts(ctx, experts, extent, what);
    }
    if let QuantSchemeTag::Kquant { scheme } = extent.scheme {
        return upload_stacked_kquant_experts(ctx, experts, extent, scheme, what);
    }
    if let QuantSchemeTag::Affine8 { group_size } = extent.scheme {
        return upload_stacked_affine8_experts(ctx, experts, extent, group_size, what);
    }
    if cfg!(target_arch = "wasm32") {
        return upload_stacked_experts_serial_reference(ctx, experts, what);
    }
    let single_max_bytes = extent
        .words
        .saturating_mul(U32_BYTES)
        .max(extent.groups.saturating_mul(F32_BYTES));
    let experts_per_bank = compute_stacked_experts_per_bank(
        device_max_ssbo_binding_bytes(ctx),
        single_max_bytes,
        experts.len(),
        what,
    )?;
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        upload_single_affine4_expert_bank_parallel(ctx, bank_experts, extent, what)
    })
}

fn upload_single_affine4_expert_bank_serial(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    extent: QuantExtent,
    what: WeightRef,
) -> flm_common::Result<StackedQuantizedWeights> {
    let count = experts.len();
    let total_words = extent.words.saturating_mul(count);
    let total_groups = extent.groups.saturating_mul(count);
    let w_q = TypedBuffer::<u32>::storage(ctx, total_words)
        .map_err(|e| upload_failed(what, total_words.saturating_mul(U32_BYTES), &e))?;
    let expert_w_q_bytes = extent.words.saturating_mul(U32_BYTES);
    let expert_sb_bytes = extent.groups.saturating_mul(BF16_BYTES);
    let mut w_scratch = vec![0u8; expert_w_q_bytes];
    let mut w_q_off = 0u64;

    if !crate::modules::linear::is_cpu_reference_device(ctx) {
        let packed_sb = TypedBuffer::<u32>::storage(ctx, total_groups)
            .map_err(|e| upload_failed(what, total_groups.saturating_mul(U32_BYTES), &e))?;
        let mut s_raw = vec![0u8; expert_sb_bytes];
        let mut b_raw = vec![0u8; expert_sb_bytes];
        let mut psb_words = vec![0u32; extent.groups];
        let mut grp_off = 0u64;
        for expert in experts {
            expert.w_q.copy_bytes_into(&mut w_scratch)?;
            w_q.device_buffer()
                .write_bytes(w_q_off, &w_scratch)
                .map_err(|e| upload_failed(what, w_scratch.len(), &e))?;
            w_q_off = w_q_off.saturating_add(w_scratch.len() as u64);

            expert.scales.copy_bytes_into(&mut s_raw)?;
            expert.biases.copy_bytes_into(&mut b_raw)?;
            if cfg!(target_arch = "wasm32") {
                pack_bf16_sb_bytes(&s_raw, &b_raw, &mut psb_words);
            } else {
                pack_bf16_sb_serial_cpu(&s_raw, &b_raw, &mut psb_words);
            }
            let psb_bytes = bytemuck::cast_slice::<u32, u8>(&psb_words);
            packed_sb
                .device_buffer()
                .write_bytes(grp_off, psb_bytes)
                .map_err(|e| upload_failed(what, psb_bytes.len(), &e))?;
            grp_off = grp_off.saturating_add(psb_bytes.len() as u64);
        }
        let uploaded = DeviceQuantWeights {
            w_q: Arc::new(w_q),
            scale_bias: QuantScaleBiasBuffers::PackedBf16x2(Arc::new(packed_sb)),
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        };
        if cfg!(target_arch = "wasm32") {
            flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.device_bytes());
        }
        return Ok(uploaded);
    }

    let scales = TypedBuffer::<f32>::storage(ctx, total_groups)
        .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
    let biases = TypedBuffer::<f32>::storage(ctx, total_groups)
        .map_err(|e| upload_failed(what, total_groups.saturating_mul(F32_BYTES), &e))?;
    let mut sb_raw_scratch = vec![0u8; expert_sb_bytes];
    let mut group_scratch = vec![0.0f32; extent.groups];
    let mut grp_off = 0u64;
    for expert in experts {
        expert.w_q.copy_bytes_into(&mut w_scratch)?;
        w_q.device_buffer()
            .write_bytes(w_q_off, &w_scratch)
            .map_err(|e| upload_failed(what, w_scratch.len(), &e))?;
        w_q_off = w_q_off.saturating_add(w_scratch.len() as u64);

        expert.scales.copy_bytes_into(&mut sb_raw_scratch)?;
        convert_bf16_scales_to_f32_serial_cpu(&sb_raw_scratch, &mut group_scratch);
        let s_bytes = bytemuck::cast_slice::<f32, u8>(&group_scratch);
        scales
            .device_buffer()
            .write_bytes(grp_off, s_bytes)
            .map_err(|e| upload_failed(what, s_bytes.len(), &e))?;

        expert.biases.copy_bytes_into(&mut sb_raw_scratch)?;
        convert_bf16_scales_to_f32_serial_cpu(&sb_raw_scratch, &mut group_scratch);
        let b_bytes = bytemuck::cast_slice::<f32, u8>(&group_scratch);
        biases
            .device_buffer()
            .write_bytes(grp_off, b_bytes)
            .map_err(|e| upload_failed(what, b_bytes.len(), &e))?;
        grp_off = grp_off.saturating_add(b_bytes.len() as u64);
    }
    Ok(DeviceQuantWeights {
        w_q: Arc::new(w_q),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 { scales, biases },
        scheme: QuantSchemeTag::Affine4,
        extra_expert_banks: Vec::new(),
    })
}

/// Serial reference stacked expert upload retained for byte-parity verification (`L153.E.3`, `L180.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `experts` is empty, shapes mismatch, or device upload fails.
#[doc(hidden)]
pub fn upload_stacked_experts_serial_reference(
    ctx: &dyn ComputeDevice,
    experts: &[&QuantLinear],
    what: WeightRef,
) -> flm_common::Result<StackedQuantizedWeights> {
    let extent = validate_stacked_experts(experts, what)?;
    if let QuantSchemeTag::AffineBits {
        bits,
        group_size,
        scales_bf16,
    } = extent.scheme
    {
        return super::super::affine_bits::upload_stacked_affine_bits_experts(
            ctx,
            experts,
            extent,
            (bits, group_size, scales_bf16),
            what,
        );
    }
    if matches!(extent.scheme, QuantSchemeTag::Mxfp4) {
        return super::mxfp4::upload_stacked_mxfp4_experts(ctx, experts, extent, what);
    }
    if let QuantSchemeTag::Kquant { scheme } = extent.scheme {
        return upload_stacked_kquant_experts(ctx, experts, extent, scheme, what);
    }
    if let QuantSchemeTag::Affine8 { group_size } = extent.scheme {
        return upload_stacked_affine8_experts(ctx, experts, extent, group_size, what);
    }
    let single_max_bytes = extent
        .words
        .saturating_mul(U32_BYTES)
        .max(extent.groups.saturating_mul(F32_BYTES));
    let experts_per_bank = compute_stacked_experts_per_bank(
        device_max_ssbo_binding_bytes(ctx),
        single_max_bytes,
        experts.len(),
        what,
    )?;
    upload_expert_banks_with(experts, experts_per_bank, what, |bank_experts| {
        upload_single_affine4_expert_bank_serial(ctx, bank_experts, extent, what)
    })
}
