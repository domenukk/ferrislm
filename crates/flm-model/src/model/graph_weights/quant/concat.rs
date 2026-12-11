//! Contiguous sibling-projection upload (`upload_concat_with_views`) with `sub_view` slices (`L172.C.1`, `L180.A`).

use std::sync::Arc;

use gpu_compute::{ComputeDevice, TypedBuffer};

use super::{
    BF16_BYTES, DeviceQuantWeights, F32_BYTES, QuantScaleBiasBuffers, U32_BYTES,
    affine8::register_affine8_typed_buffer, pack_bf16_sb_bytes, widen_bf16_scales_gpu_or_simd,
};
use crate::{
    model::graph_weights::types::{
        QuantExtent, QuantSchemeTag, WeightRef, length_mismatch, upload_failed,
    },
    modules::linear::{QuantBuffer, QuantLinear, RepackedTiles},
};

const MIN_CONCAT_PARTS: usize = 2;
const MIN_STORAGE_ALIGN_BYTES: u64 = 16;
const CONCAT_CHUNK_ELEMS: usize = 64 * 1024;

pub(super) fn upload_concat_with_views_impl(
    ctx: &dyn ComputeDevice,
    parts: &[(&QuantLinear, WeightRef)],
) -> flm_common::Result<(Option<DeviceQuantWeights>, Vec<DeviceQuantWeights>)> {
    let Some(&(first_lin, first_what)) = parts.first() else {
        return Ok((None, Vec::new()));
    };
    // Concatenated weight buffers are strictly read-only, so binding non-overlapping read-only
    // sub-views (or the full read-only concatenated matrix) never introduces read/write buffer
    // aliasing on WebGPU (`wgpu`) or MoltenVK (`L188.E`).
    if parts.len() < MIN_CONCAT_PARTS {
        return DeviceQuantWeights::upload_parts_individually(ctx, parts);
    }

    let align_bytes = crate::model::record::arena::device_storage_offset_alignment(ctx)
        .max(MIN_STORAGE_ALIGN_BYTES);
    let first_ext = QuantExtent::of(first_lin, first_what)?;
    let mut extents = Vec::with_capacity(parts.len());
    let (mut total_words, mut total_groups) = (0usize, 0usize);
    let mut can_concat = first_lin.in_features > 0 && first_lin.group_size > 0;

    for &(lin, what) in parts {
        let ext = QuantExtent::of(lin, what)?;
        let missing_wq_source =
            matches!(lin.w_q, QuantBuffer::DeviceUploaded { .. }) && lin.device_weights.is_none();
        if missing_wq_source
            || lin.in_features != first_lin.in_features
            || lin.group_size != first_lin.group_size
            || ext.scheme != first_ext.scheme
        {
            can_concat = false;
        } else {
            match ext.scheme {
                QuantSchemeTag::Affine8 { .. } => {
                    if let Some(RepackedTiles::Affine8(mat)) = lin.repacked_tile_4x8() {
                        if mat.w_q.len() != ext.words {
                            return Err(length_mismatch(what, ext.words, mat.w_q.len()));
                        }
                        if mat.scales.len() != ext.groups {
                            return Err(length_mismatch(what, ext.groups, mat.scales.len()));
                        }
                        if mat.biases.len() != ext.groups {
                            return Err(length_mismatch(what, ext.groups, mat.biases.len()));
                        }
                    } else {
                        can_concat = false;
                    }
                }
                QuantSchemeTag::AffineBits { .. }
                | QuantSchemeTag::Kquant { .. }
                | QuantSchemeTag::Mxfp4 => {
                    can_concat = false;
                }
                QuantSchemeTag::Affine4 => {
                    if lin.w_q.len() != ext.words {
                        return Err(length_mismatch(what, ext.words, lin.w_q.len()));
                    }
                    if lin.scales.len() != ext.groups {
                        return Err(length_mismatch(what, ext.groups, lin.scales.len()));
                    }
                    if lin.biases.len() != ext.groups {
                        return Err(length_mismatch(what, ext.groups, lin.biases.len()));
                    }
                }
            }
            let w_byte_off = (total_words as u64).saturating_mul(U32_BYTES as u64);
            let g_byte_off = (total_groups as u64).saturating_mul(U32_BYTES as u64);
            can_concat &=
                w_byte_off.is_multiple_of(align_bytes) && g_byte_off.is_multiple_of(align_bytes);
        }
        total_words = total_words.saturating_add(ext.words);
        total_groups = total_groups.saturating_add(ext.groups);
        extents.push(ext);
    }

    if !can_concat || total_words == 0 || total_groups == 0 {
        return DeviceQuantWeights::upload_parts_individually(ctx, parts);
    }

    if let QuantSchemeTag::Affine8 { group_size } = first_ext.scheme {
        return upload_concat_affine8(
            ctx,
            parts,
            &extents,
            (total_words, total_groups, group_size),
            first_what,
        );
    }

    let w_q_all = TypedBuffer::<u32>::storage(ctx, total_words)
        .map_err(|e| upload_failed(first_what, total_words.saturating_mul(U32_BYTES), &e))?;
    let mut u32_scratch: Vec<u32> = Vec::new();
    let mut bf16_scratch: Vec<half::bf16> = Vec::new();
    let mut bf16_bias_scratch: Vec<half::bf16> = Vec::new();

    if !crate::modules::linear::is_cpu_reference_device(ctx) {
        let packed_sb_all = TypedBuffer::<u32>::storage(ctx, total_groups)
            .map_err(|e| upload_failed(first_what, total_groups.saturating_mul(U32_BYTES), &e))?;
        let mut packed_scratch: Vec<u32> = Vec::new();
        let mut w_cursor = 0usize;
        let mut g_cursor = 0usize;
        let mut children = Vec::with_capacity(parts.len());

        for (&(lin, what), ext) in parts.iter().zip(extents.iter()) {
            write_w_q_slice_at(
                ctx,
                (lin, what),
                (&w_q_all, w_cursor, ext.words),
                CONCAT_CHUNK_ELEMS,
                &mut u32_scratch,
            )?;
            write_packed_sb_at(
                lin,
                what,
                (&packed_sb_all, g_cursor, ext.groups),
                CONCAT_CHUNK_ELEMS,
                (
                    &mut packed_scratch,
                    &mut bf16_scratch,
                    &mut bf16_bias_scratch,
                ),
            )?;
            lin.scales.advise_range_dontneed();
            lin.biases.advise_range_dontneed();

            let w_end = w_cursor + ext.words;
            let g_end = g_cursor + ext.groups;
            let w_sub = w_q_all
                .sub_view(w_cursor..w_end)
                .map_err(|e| upload_failed(what, ext.words.saturating_mul(U32_BYTES), &e))?;
            let psb_sub = packed_sb_all
                .sub_view(g_cursor..g_end)
                .map(Arc::new)
                .map_err(|e| upload_failed(what, ext.groups.saturating_mul(U32_BYTES), &e))?;
            children.push(DeviceQuantWeights {
                w_q: Arc::new(w_sub),
                scale_bias: QuantScaleBiasBuffers::PackedBf16x2(psb_sub),
                scheme: QuantSchemeTag::Affine4,
                extra_expert_banks: Vec::new(),
            });
            w_cursor = w_end;
            g_cursor = g_end;
        }

        let concat = DeviceQuantWeights {
            w_q: Arc::new(w_q_all),
            scale_bias: QuantScaleBiasBuffers::PackedBf16x2(Arc::new(packed_sb_all)),
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        };
        flm_ops::registry::record_gpu_weight_upload_bytes(concat.device_bytes());
        return Ok((Some(concat), children));
    }

    let scales_all = TypedBuffer::<f32>::storage(ctx, total_groups)
        .map_err(|e| upload_failed(first_what, total_groups.saturating_mul(F32_BYTES), &e))?;
    let biases_all = TypedBuffer::<f32>::storage(ctx, total_groups)
        .map_err(|e| upload_failed(first_what, total_groups.saturating_mul(F32_BYTES), &e))?;
    let mut f32_scratch = vec![0.0f32; total_groups.min(CONCAT_CHUNK_ELEMS)];
    let mut w_cursor = 0usize;
    let mut g_cursor = 0usize;
    let mut children = Vec::with_capacity(parts.len());

    for (&(lin, what), ext) in parts.iter().zip(extents.iter()) {
        write_w_q_slice_at(
            ctx,
            (lin, what),
            (&w_q_all, w_cursor, ext.words),
            CONCAT_CHUNK_ELEMS,
            &mut u32_scratch,
        )?;
        for (src_bf16, dst_buf) in [(&lin.scales, &scales_all), (&lin.biases, &biases_all)] {
            write_widened_bf16_slice_at(
                src_bf16,
                what,
                (dst_buf, g_cursor, ext.groups),
                CONCAT_CHUNK_ELEMS,
                (&mut bf16_scratch, &mut f32_scratch),
            )?;
        }

        let w_end = w_cursor + ext.words;
        let g_end = g_cursor + ext.groups;
        let w_sub = w_q_all
            .sub_view(w_cursor..w_end)
            .map_err(|e| upload_failed(what, ext.words.saturating_mul(U32_BYTES), &e))?;
        let s_sub = scales_all
            .sub_view(g_cursor..g_end)
            .map_err(|e| upload_failed(what, ext.groups.saturating_mul(F32_BYTES), &e))?;
        let b_sub = biases_all
            .sub_view(g_cursor..g_end)
            .map_err(|e| upload_failed(what, ext.groups.saturating_mul(F32_BYTES), &e))?;
        children.push(DeviceQuantWeights {
            w_q: Arc::new(w_sub),
            scale_bias: QuantScaleBiasBuffers::SeparateF32 {
                scales: s_sub,
                biases: b_sub,
            },
            scheme: QuantSchemeTag::Affine4,
            extra_expert_banks: Vec::new(),
        });
        w_cursor = w_end;
        g_cursor = g_end;
    }

    let concat = DeviceQuantWeights {
        w_q: Arc::new(w_q_all),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 {
            scales: scales_all,
            biases: biases_all,
        },
        scheme: QuantSchemeTag::Affine4,
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(concat.device_bytes());
    Ok((Some(concat), children))
}

fn upload_concat_affine8(
    ctx: &dyn ComputeDevice,
    parts: &[(&QuantLinear, WeightRef)],
    extents: &[QuantExtent],
    (total_words, total_groups, group_size): (usize, usize, usize),
    first_what: WeightRef,
) -> flm_common::Result<(Option<DeviceQuantWeights>, Vec<DeviceQuantWeights>)> {
    let w_q_all = TypedBuffer::<u32>::storage_with(ctx, total_words, |dst_words| {
        let mut cursor = 0usize;
        for (&(lin, _), ext) in parts.iter().zip(extents.iter()) {
            if let Some(RepackedTiles::Affine8(mat)) = lin.repacked_tile_4x8()
                && let Some(dst) = dst_words.get_mut(cursor..cursor + ext.words)
            {
                dst.copy_from_slice(&mat.w_q);
            }
            cursor = cursor.saturating_add(ext.words);
        }
    })
    .map_err(|e| upload_failed(first_what, total_words.saturating_mul(U32_BYTES), &e))?;
    let scales_all = TypedBuffer::<f32>::storage_with(ctx, total_groups, |dst_scales| {
        let mut cursor = 0usize;
        for (&(lin, _), ext) in parts.iter().zip(extents.iter()) {
            if let Some(RepackedTiles::Affine8(mat)) = lin.repacked_tile_4x8()
                && let Some(dst) = dst_scales.get_mut(cursor..cursor + ext.groups)
            {
                dst.copy_from_slice(&mat.scales);
            }
            cursor = cursor.saturating_add(ext.groups);
        }
    })
    .map_err(|e| upload_failed(first_what, total_groups.saturating_mul(F32_BYTES), &e))?;
    let biases_all = TypedBuffer::<f32>::storage_with(ctx, total_groups, |dst_biases| {
        let mut cursor = 0usize;
        for (&(lin, _), ext) in parts.iter().zip(extents.iter()) {
            if let Some(RepackedTiles::Affine8(mat)) = lin.repacked_tile_4x8()
                && let Some(dst) = dst_biases.get_mut(cursor..cursor + ext.groups)
            {
                dst.copy_from_slice(&mat.biases);
            }
            cursor = cursor.saturating_add(ext.groups);
        }
    })
    .map_err(|e| upload_failed(first_what, total_groups.saturating_mul(F32_BYTES), &e))?;

    register_affine8_typed_buffer(&w_q_all, group_size);
    let scheme = QuantSchemeTag::Affine8 { group_size };
    let mut w_cursor = 0usize;
    let mut g_cursor = 0usize;
    let mut children = Vec::with_capacity(parts.len());

    for (&(_, what), ext) in parts.iter().zip(extents.iter()) {
        let w_end = w_cursor + ext.words;
        let g_end = g_cursor + ext.groups;
        let w_sub = w_q_all
            .sub_view(w_cursor..w_end)
            .map_err(|e| upload_failed(what, ext.words.saturating_mul(U32_BYTES), &e))?;
        let s_sub = scales_all
            .sub_view(g_cursor..g_end)
            .map_err(|e| upload_failed(what, ext.groups.saturating_mul(F32_BYTES), &e))?;
        let b_sub = biases_all
            .sub_view(g_cursor..g_end)
            .map_err(|e| upload_failed(what, ext.groups.saturating_mul(F32_BYTES), &e))?;
        register_affine8_typed_buffer(&w_sub, group_size);
        children.push(DeviceQuantWeights {
            w_q: Arc::new(w_sub),
            scale_bias: QuantScaleBiasBuffers::SeparateF32 {
                scales: s_sub,
                biases: b_sub,
            },
            scheme,
            extra_expert_banks: Vec::new(),
        });
        w_cursor = w_end;
        g_cursor = g_end;
    }

    let concat = DeviceQuantWeights {
        w_q: Arc::new(w_q_all),
        scale_bias: QuantScaleBiasBuffers::SeparateF32 {
            scales: scales_all,
            biases: biases_all,
        },
        scheme,
        extra_expert_banks: Vec::new(),
    };
    flm_ops::registry::record_gpu_weight_upload_bytes(concat.device_bytes());
    Ok((Some(concat), children))
}

fn write_packed_sb_at(
    lin: &QuantLinear,
    what: WeightRef,
    (dst, offset, groups): (&TypedBuffer<u32>, usize, usize),
    chunk_elems: usize,
    (packed_scratch, s_scratch, b_scratch): (
        &mut Vec<u32>,
        &mut Vec<half::bf16>,
        &mut Vec<half::bf16>,
    ),
) -> flm_common::Result<()> {
    let need = groups.min(chunk_elems);
    if packed_scratch.len() < need {
        packed_scratch.resize(need, 0);
    }
    let mapped = lin.scales.is_mapped() && lin.biases.is_mapped();
    if !mapped {
        if s_scratch.len() < need {
            s_scratch.resize(need, half::bf16::ZERO);
        }
        if b_scratch.len() < need {
            b_scratch.resize(need, half::bf16::ZERO);
        }
    }
    let mut off = 0usize;
    while off < groups {
        let count = (groups - off).min(chunk_elems);
        let Some(dst_sl) = packed_scratch.get_mut(..count) else {
            break;
        };
        if mapped {
            let byte_start = off.saturating_mul(BF16_BYTES);
            let byte_end = byte_start.saturating_add(count.saturating_mul(BF16_BYTES));
            if let (Some(s_sl), Some(b_sl)) = (
                lin.scales.try_as_bytes()?.get(byte_start..byte_end),
                lin.biases.try_as_bytes()?.get(byte_start..byte_end),
            ) {
                pack_bf16_sb_bytes(s_sl, b_sl, dst_sl);
            }
        } else if let (Some(s_tmp), Some(b_tmp)) =
            (s_scratch.get_mut(..count), b_scratch.get_mut(..count))
        {
            lin.scales.copy_elem_range(off..off + count, s_tmp)?;
            lin.biases.copy_elem_range(off..off + count, b_tmp)?;
            pack_bf16_sb_bytes(
                bytemuck::cast_slice(s_tmp),
                bytemuck::cast_slice(b_tmp),
                dst_sl,
            );
        }
        dst.write_at(offset + off, dst_sl)
            .map_err(|e| upload_failed(what, count.saturating_mul(U32_BYTES), &e))?;
        off += count;
    }
    Ok(())
}

fn write_w_q_slice_at(
    ctx: &dyn ComputeDevice,
    (lin, what): (&QuantLinear, WeightRef),
    (w_q_all, w_cursor, words): (&TypedBuffer<u32>, usize, usize),
    chunk_elems: usize,
    u32_scratch: &mut Vec<u32>,
) -> flm_common::Result<()> {
    if matches!(lin.w_q, QuantBuffer::DeviceUploaded { .. }) {
        let dev_buf = lin.device_weights.as_ref().ok_or_else(|| {
            flm_common::Error::Compute(format!(
                "missing device_weights backing for DeviceUploaded {what}"
            ))
        })?;
        let copy_bytes = words.saturating_mul(U32_BYTES);
        let len_bytes = u64::try_from(copy_bytes).map_err(|_e| {
            flm_common::Error::InvalidShape(format!("copy byte len overflow for {what}"))
        })?;
        if len_bytes == 0 {
            return Ok(());
        }
        let dst_byte_off = (w_cursor as u64).saturating_mul(U32_BYTES as u64);
        let src_ref = dev_buf.as_buffer_ref();
        if src_ref.len_bytes < len_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "DeviceUploaded source buffer for {what} has {} B < required {len_bytes} B",
                src_ref.len_bytes
            )));
        }
        let dst_base = w_q_all.as_buffer_ref();
        let dst_offset = dst_base
            .offset_bytes
            .checked_add(dst_byte_off)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape(format!("dst offset overflow for {what}"))
            })?;
        let mut rec = ctx
            .recorder()
            .map_err(|e| upload_failed(what, copy_bytes, &e))?;
        rec.copy(
            gpu_compute::buffer::BufferRef {
                buffer: src_ref.buffer,
                offset_bytes: src_ref.offset_bytes,
                len_bytes,
            },
            gpu_compute::buffer::BufferRef {
                buffer: dst_base.buffer,
                offset_bytes: dst_offset,
                len_bytes,
            },
        )
        .map_err(|e| upload_failed(what, copy_bytes, &e))?;
        rec.barrier(
            gpu_compute::recorder::Stage::Transfer,
            gpu_compute::recorder::Stage::Compute,
        )
        .map_err(|e| upload_failed(what, copy_bytes, &e))?;
        let sub = rec
            .submit()
            .map_err(|e| upload_failed(what, copy_bytes, &e))?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut sub = sub;
            sub.wait()
                .map_err(|e| upload_failed(what, copy_bytes, &e))?;
        }
        #[cfg(target_arch = "wasm32")]
        drop(sub);
        return Ok(());
    }
    if lin.w_q.is_mapped() {
        let bytes = lin.w_q.try_as_bytes()?;
        let byte_off = (w_cursor as u64).saturating_mul(U32_BYTES as u64);
        w_q_all
            .device_buffer()
            .write_bytes(byte_off, bytes)
            .map_err(|e| upload_failed(what, bytes.len(), &e))?;
        lin.w_q.advise_range_dontneed();
        return Ok(());
    }
    if u32_scratch.is_empty() {
        u32_scratch.resize(words.min(chunk_elems), 0);
    }
    let mut off = 0usize;
    while off < words {
        let count = (words - off).min(chunk_elems);
        if u32_scratch.len() < count {
            u32_scratch.resize(count, 0);
        }
        if let Some(slice) = u32_scratch.get_mut(..count) {
            lin.w_q.copy_elem_range(off..off + count, slice)?;
            w_q_all
                .write_at(w_cursor + off, slice)
                .map_err(|e| upload_failed(what, count.saturating_mul(U32_BYTES), &e))?;
        }
        off += count;
    }
    Ok(())
}

fn write_widened_bf16_slice_at(
    src_bf16: &QuantBuffer<half::bf16>,
    what: WeightRef,
    (dst_buf, g_cursor, groups): (&TypedBuffer<f32>, usize, usize),
    chunk_elems: usize,
    (bf16_scratch, f32_scratch): (&mut Vec<half::bf16>, &mut [f32]),
) -> flm_common::Result<()> {
    if src_bf16.is_mapped() {
        let bytes = src_bf16.try_as_bytes()?;
        let mut off = 0usize;
        while off < groups {
            let count = (groups - off).min(chunk_elems);
            let byte_start = off.saturating_mul(BF16_BYTES);
            let byte_end = byte_start.saturating_add(count.saturating_mul(BF16_BYTES));
            if let Some(out_slice) = f32_scratch.get_mut(..count) {
                if let Some(src_slice) = bytes.get(byte_start..byte_end) {
                    widen_bf16_scales_gpu_or_simd(src_slice, out_slice);
                }
                dst_buf
                    .write_at(g_cursor + off, out_slice)
                    .map_err(|e| upload_failed(what, count.saturating_mul(F32_BYTES), &e))?;
            }
            off += count;
        }
        src_bf16.advise_range_dontneed();
        return Ok(());
    }
    if bf16_scratch.is_empty() {
        bf16_scratch.resize(groups.min(chunk_elems), half::bf16::ZERO);
    }
    let mut off = 0usize;
    while off < groups {
        let count = (groups - off).min(chunk_elems);
        if bf16_scratch.len() < count {
            bf16_scratch.resize(count, half::bf16::ZERO);
        }
        if let (Some(tmp_bf16), Some(out_slice)) =
            (bf16_scratch.get_mut(..count), f32_scratch.get_mut(..count))
        {
            src_bf16.copy_elem_range(off..off + count, tmp_bf16)?;
            widen_bf16_scales_gpu_or_simd(bytemuck::cast_slice(tmp_bf16), out_slice);
            dst_buf
                .write_at(g_cursor + off, out_slice)
                .map_err(|e| upload_failed(what, count.saturating_mul(F32_BYTES), &e))?;
        }
        off += count;
    }
    Ok(())
}
