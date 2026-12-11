//! Non-aliasing concatenated KDA `in_proj` reconstruction and dedicated scratch cache (`L188.E`).
//!
//! When sibling weights (`[q; k; v; g; f_small; b]` or `[q; k; v; f; g; b]`) live in one
//! read-only concatenated GPU buffer (`upload_concat_with_views`), backends with
//! `supports_aliased_storage_bindings == false` (`wgpu`, `MoltenVK`) can still fuse the six
//! input projections into one QMV dispatch (preserving the `128x` Qwen `f_proj` compaction,
//! `-21.2 MB/tok`) by writing into a dedicated non-aliased `in_proj_out` buffer read as a
//! read-only binding by `kda_decode_fused_kernel`.

use std::sync::{Arc, Mutex, Weak};

use gpu_compute::{
    Binding, ComputeDevice, DeviceBuffer, TypedBuffer,
    layout::{BindingType, TypeLayout},
};

use super::{KdaDims, KdaRecordBindings};
use crate::modules::{
    ComputeResultExt, LoraBindings, LoraDelta, ProjBindings, QuantProjBindings,
    QuantScaleBiasBindings,
};

const BYTES_PER_U32: u64 = 4;
const MAX_CACHED_IN_PROJ_SCRATCH: usize = 64;
const MAX_CACHED_CONCAT_LORA: usize = 64;
const KDA_IN_PROJ_SLOT_COUNT: usize = 6;

/// Zero-copy read-only view over a contiguous byte range of an existing [`Binding`]'s backing buffer.
pub(super) struct BufferSpanBinding<'a> {
    template: &'a dyn Binding,
    offset_bytes: u64,
    size_bytes: u64,
    element_count: usize,
}

impl<'a> BufferSpanBinding<'a> {
    fn from_bytes(
        template: &'a dyn Binding,
        offset_bytes: u64,
        size_bytes: u64,
        elem_stride_bytes: u64,
    ) -> Option<Self> {
        let end = offset_bytes.checked_add(size_bytes)?;
        if end > template.buffer().size_bytes()
            || elem_stride_bytes == 0
            || !size_bytes.is_multiple_of(elem_stride_bytes)
        {
            return None;
        }
        let elem_count = match usize::try_from(size_bytes.div_euclid(elem_stride_bytes)) {
            Ok(n) => n,
            Err(overflow) => {
                tracing::warn!(
                    size_bytes,
                    elem_stride_bytes,
                    error = %overflow,
                    "KDA non-aliased binding span element count overflowed usize"
                );
                return None;
            }
        };
        Some(Self {
            template,
            offset_bytes,
            size_bytes,
            element_count: elem_count,
        })
    }
}

impl Binding for BufferSpanBinding<'_> {
    fn binding_type(&self) -> BindingType {
        self.template.binding_type()
    }

    fn buffer(&self) -> &dyn DeviceBuffer {
        self.template.buffer()
    }

    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn element_layout(&self) -> &'static TypeLayout {
        self.template.element_layout()
    }

    fn element_count(&self) -> usize {
        self.element_count
    }

    fn element_type_name(&self) -> &'static str {
        self.template.element_type_name()
    }
}

pub(super) enum ReconstructedSb<'a> {
    PackedBf16x2(BufferSpanBinding<'a>),
    SeparateF32 {
        scales: BufferSpanBinding<'a>,
        biases: BufferSpanBinding<'a>,
    },
}

/// Reconstructed zero-copy read-only concatenated `[q; k; v; g; f_small; b]` (or full) projection
/// plus an optional compact `f_small` slice for non-subgroup `kda_prologue_fused` fallback.
pub(super) struct ReconstructedKdaInProj<'a> {
    pub(super) w_q: BufferSpanBinding<'a>,
    pub(super) sb: ReconstructedSb<'a>,
    pub(super) total_out_elems: usize,
    pub(super) compact_f: bool,
    pub(super) compact_f_wq: Option<BufferSpanBinding<'a>>,
    pub(super) compact_f_sb: Option<ReconstructedSb<'a>>,
}

impl<'a> ReconstructedKdaInProj<'a> {
    pub(super) fn as_proj_bindings(&'a self) -> ProjBindings<'a> {
        let sb = match &self.sb {
            ReconstructedSb::PackedBf16x2(psb) => QuantScaleBiasBindings::PackedBf16x2(psb),
            ReconstructedSb::SeparateF32 { scales, biases } => {
                QuantScaleBiasBindings::SeparateF32 { scales, biases }
            }
        };
        ProjBindings::base(QuantProjBindings { w_q: &self.w_q, sb })
    }

    pub(super) fn compact_f_proj_bindings(&'a self) -> Option<ProjBindings<'a>> {
        let w_q = self.compact_f_wq.as_ref()?;
        let sb = match self.compact_f_sb.as_ref()? {
            ReconstructedSb::PackedBf16x2(psb) => QuantScaleBiasBindings::PackedBf16x2(psb),
            ReconstructedSb::SeparateF32 { scales, biases } => {
                QuantScaleBiasBindings::SeparateF32 { scales, biases }
            }
        };
        Some(ProjBindings::base(QuantProjBindings { w_q, sb }))
    }
}

fn check_layout_bytes(
    bindings: [&dyn Binding; 5],
    proj_bytes: u64,
    heads_bytes: u64,
    compact_f: bool,
    f_binding: &dyn Binding,
) -> Option<(u64, Option<u64>)> {
    let [q_bind, k_bind, v_bind, g_bind, b_bind] = bindings;
    let base_handle = q_bind.buffer().handle();
    if q_bind.offset_bytes() != 0
        || q_bind.size_bytes() != proj_bytes
        || k_bind.buffer().handle() != base_handle
        || k_bind.offset_bytes() != proj_bytes
        || k_bind.size_bytes() != proj_bytes
        || v_bind.buffer().handle() != base_handle
        || v_bind.offset_bytes() != proj_bytes.checked_mul(2)?
        || v_bind.size_bytes() != proj_bytes
        || g_bind.buffer().handle() != base_handle
        || g_bind.size_bytes() != proj_bytes
        || b_bind.buffer().handle() != base_handle
        || b_bind.size_bytes() != heads_bytes
    {
        return None;
    }
    if compact_f {
        let f_small_off = proj_bytes.checked_mul(4)?;
        let b_off = f_small_off.checked_add(heads_bytes)?;
        let total = b_off.checked_add(heads_bytes)?;
        if g_bind.offset_bytes() == proj_bytes.checked_mul(3)? && b_bind.offset_bytes() == b_off {
            return Some((total, Some(f_small_off)));
        }
        return None;
    }
    let f_off = proj_bytes.checked_mul(3)?;
    let g_off = proj_bytes.checked_mul(4)?;
    let b_off = proj_bytes.checked_mul(5)?;
    let total = b_off.checked_add(heads_bytes)?;
    if f_binding.buffer().handle() == base_handle
        && f_binding.offset_bytes() == f_off
        && f_binding.size_bytes() == proj_bytes
        && g_bind.offset_bytes() == g_off
        && b_bind.offset_bytes() == b_off
    {
        Some((total, None))
    } else {
        None
    }
}

fn try_reconstruct_for_mode<'a>(
    bindings: &KdaRecordBindings<'a>,
    dims: KdaDims,
    compact_f: bool,
) -> Option<ReconstructedKdaInProj<'a>> {
    let p = &bindings.proj;
    if crate::model::graph_weights::lookup_affine_bits_buffer(p.q.quant.w_q).is_some() {
        return None;
    }
    let words_per_row =
        if crate::model::graph_weights::lookup_affine8_buffer_group_size(p.q.quant.w_q).is_some() {
            u64::from(dims.hidden).div_euclid(4)
        } else {
            u64::from(dims.hidden).div_euclid(8)
        };
    let proj_wq = u64::from(dims.proj)
        .checked_mul(words_per_row)?
        .checked_mul(BYTES_PER_U32)?;
    let heads_wq = u64::from(dims.heads)
        .checked_mul(words_per_row)?
        .checked_mul(BYTES_PER_U32)?;
    let (total_wq, f_wq_off) = check_layout_bytes(
        [
            p.q.quant.w_q,
            p.k.quant.w_q,
            p.v.quant.w_q,
            p.g.quant.w_q,
            p.b.quant.w_q,
        ],
        proj_wq,
        heads_wq,
        compact_f,
        p.f.quant.w_q,
    )?;
    let w_q = BufferSpanBinding::from_bytes(p.q.quant.w_q, 0, total_wq, BYTES_PER_U32)?;
    let compact_f_wq = match f_wq_off {
        Some(off) => Some(BufferSpanBinding::from_bytes(
            p.q.quant.w_q,
            off,
            heads_wq,
            BYTES_PER_U32,
        )?),
        None => None,
    };

    let (sb, compact_f_sb) = match (
        p.q.quant.sb,
        p.k.quant.sb,
        p.v.quant.sb,
        p.g.quant.sb,
        p.b.quant.sb,
        p.f.quant.sb,
    ) {
        (
            QuantScaleBiasBindings::PackedBf16x2(qs),
            QuantScaleBiasBindings::PackedBf16x2(ks),
            QuantScaleBiasBindings::PackedBf16x2(vs),
            QuantScaleBiasBindings::PackedBf16x2(gs),
            QuantScaleBiasBindings::PackedBf16x2(bs),
            QuantScaleBiasBindings::PackedBf16x2(fs),
        ) => {
            let proj_sb = qs.size_bytes();
            let heads_sb = bs.size_bytes();
            let (total_sb, f_sb_off) =
                check_layout_bytes([qs, ks, vs, gs, bs], proj_sb, heads_sb, compact_f, fs)?;
            let span = BufferSpanBinding::from_bytes(qs, 0, total_sb, BYTES_PER_U32)?;
            let f_span = match f_sb_off {
                Some(off) => Some(ReconstructedSb::PackedBf16x2(
                    BufferSpanBinding::from_bytes(qs, off, heads_sb, BYTES_PER_U32)?,
                )),
                None => None,
            };
            (ReconstructedSb::PackedBf16x2(span), f_span)
        }
        (
            QuantScaleBiasBindings::SeparateF32 {
                scales: qs,
                biases: qb,
            },
            QuantScaleBiasBindings::SeparateF32 {
                scales: ks,
                biases: kb,
            },
            QuantScaleBiasBindings::SeparateF32 {
                scales: vs,
                biases: vb,
            },
            QuantScaleBiasBindings::SeparateF32 {
                scales: gs,
                biases: gb,
            },
            QuantScaleBiasBindings::SeparateF32 {
                scales: bs,
                biases: bb,
            },
            QuantScaleBiasBindings::SeparateF32 {
                scales: fs,
                biases: fb,
            },
        ) => {
            let proj_sb = qs.size_bytes();
            let heads_sb = bs.size_bytes();
            let (scale_total_bytes, compact_scale_offset) =
                check_layout_bytes([qs, ks, vs, gs, bs], proj_sb, heads_sb, compact_f, fs)?;
            let (bias_total_bytes, compact_bias_offset) =
                check_layout_bytes([qb, kb, vb, gb, bb], proj_sb, heads_sb, compact_f, fb)?;
            let scales = BufferSpanBinding::from_bytes(qs, 0, scale_total_bytes, BYTES_PER_U32)?;
            let biases = BufferSpanBinding::from_bytes(qb, 0, bias_total_bytes, BYTES_PER_U32)?;
            let f_sb = match (compact_scale_offset, compact_bias_offset) {
                (Some(so), Some(bo)) => Some(ReconstructedSb::SeparateF32 {
                    scales: BufferSpanBinding::from_bytes(qs, so, heads_sb, BYTES_PER_U32)?,
                    biases: BufferSpanBinding::from_bytes(qb, bo, heads_sb, BYTES_PER_U32)?,
                }),
                _ => None,
            };
            (ReconstructedSb::SeparateF32 { scales, biases }, f_sb)
        }
        _ => return None,
    };

    let proj_usize = dims.proj as usize;
    let heads_usize = dims.heads as usize;
    let total_out_elems = if compact_f {
        proj_usize
            .checked_mul(4)?
            .checked_add(heads_usize.checked_mul(2)?)?
    } else {
        proj_usize.checked_mul(5)?.checked_add(heads_usize)?
    };
    Some(ReconstructedKdaInProj {
        w_q,
        sb,
        total_out_elems,
        compact_f,
        compact_f_wq,
        compact_f_sb,
    })
}

/// Attempts to reconstruct the contiguous read-only concatenated KDA `in_proj` view from
/// individual projection sub-views without duplicating any device weights (`L188.E`).
pub(super) fn try_reconstruct_concat_in_proj<'a>(
    bindings: &KdaRecordBindings<'a>,
    dims: KdaDims,
    is_qwen: bool,
) -> Option<ReconstructedKdaInProj<'a>> {
    if is_qwen && let Some(compact) = try_reconstruct_for_mode(bindings, dims, true) {
        return Some(compact);
    }
    try_reconstruct_for_mode(bindings, dims, false)
}

struct CachedInProjScratch {
    device: Weak<dyn ComputeDevice>,
    buffer: TypedBuffer<f32>,
}

static KDA_NON_ALIASED_IN_PROJ_SCRATCH: Mutex<Vec<CachedInProjScratch>> = Mutex::new(Vec::new());

/// Returns a dedicated non-aliased `TypedBuffer<f32>` of exact length `elems` on `device`.
///
/// Keyed by [`Weak`] device reference so dropping the device reclaims the buffer with zero cycles.
pub(super) fn get_or_alloc_in_proj_out_scratch(
    device: &Arc<dyn ComputeDevice>,
    elems: usize,
) -> flm_common::Result<TypedBuffer<f32>> {
    let key = Arc::downgrade(device);
    let buffer = {
        let mut guard = KDA_NON_ALIASED_IN_PROJ_SCRATCH.lock().map_err(|err| {
            flm_common::Error::Compute(format!("KDA in_proj scratch cache lock poisoned: {err}"))
        })?;
        guard.retain(|entry| entry.device.strong_count() > 0);
        if let Some(existing) = guard
            .iter()
            .find(|entry| Weak::ptr_eq(&entry.device, &key) && entry.buffer.len() >= elems)
            .map(|entry| entry.buffer.clone())
        {
            existing
        } else {
            let fresh = TypedBuffer::<f32>::storage(device.as_ref(), elems.max(1)).compute()?;
            if let Some(slot) = guard
                .iter_mut()
                .find(|entry| Weak::ptr_eq(&entry.device, &key))
            {
                slot.buffer = fresh.clone();
            } else {
                if guard.len() >= MAX_CACHED_IN_PROJ_SCRATCH {
                    guard.remove(0);
                }
                guard.push(CachedInProjScratch {
                    device: key,
                    buffer: fresh.clone(),
                });
            }
            fresh
        }
    };
    buffer.sub_view(0..elems).compute()
}

/// Concatenated `[q; k; v; f; g; b]` rank-16 `LoRA` factors on device for single-dispatch
/// `lora_down_batch` + strided `metal_qmv_packed` (`MODE = 3`) KDA input projection.
#[derive(Clone)]
pub(super) struct UploadedConcatKdaLora {
    /// Stacked down-projection matrix `[6 * 16, hidden]`.
    pub(super) a_cat: TypedBuffer<f32>,
    /// Stacked pre-scaled up-projection matrix `[5 * proj + heads, 16]` (`B_slot * scale_slot`).
    pub(super) b_cat: TypedBuffer<f32>,
}

type ConcatKdaLoraKey = (
    u32,
    u32,
    u32,
    [(u64, u64, u64, u64, u32); KDA_IN_PROJ_SLOT_COUNT],
);

struct CachedConcatKdaLora {
    device: Weak<dyn ComputeDevice>,
    key: ConcatKdaLoraKey,
    uploaded: UploadedConcatKdaLora,
}

static KDA_CONCAT_LORA_CACHE: Mutex<Vec<CachedConcatKdaLora>> = Mutex::new(Vec::new());

/// Returns cached concatenated `[q; k; v; f; g; b]` rank-16 `LoRA` buffers on `device`, or
/// `Ok(None)` when the layer's `LoRA` adapters do not match the uniform rank-16 layout.
pub(super) fn get_or_upload_concat_in_proj_lora(
    device: &Arc<dyn ComputeDevice>,
    loras: [Option<&LoraDelta>; KDA_IN_PROJ_SLOT_COUNT],
    dev_loras: [Option<LoraBindings<'_>>; KDA_IN_PROJ_SLOT_COUNT],
    dims: KdaDims,
) -> flm_common::Result<Option<UploadedConcatKdaLora>> {
    let rank = flm_ops::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK;
    let hidden = dims.hidden as usize;
    let proj = dims.proj as usize;
    let heads = dims.heads as usize;
    let mut any_active = false;
    let mut slot_keys = [(0u64, 0u64, 0u64, 0u64, 0u32); KDA_IN_PROJ_SLOT_COUNT];
    for (idx, ((slot_key, maybe_delta), maybe_dev)) in
        slot_keys.iter_mut().zip(loras).zip(dev_loras).enumerate()
    {
        let out_rows = if idx < 5 { proj } else { heads };
        match (maybe_delta, maybe_dev) {
            (Some(delta), Some(dev)) => {
                if delta.rank != rank
                    || delta.in_features != hidden
                    || delta.out_features != out_rows
                    || delta.lora_a.len() != rank.saturating_mul(hidden)
                    || delta.lora_b.len() != out_rows.saturating_mul(rank)
                {
                    return Ok(None);
                }
                any_active = true;
                *slot_key = (
                    dev.a.buffer().handle().0,
                    dev.a.offset_bytes(),
                    dev.b.buffer().handle().0,
                    dev.b.offset_bytes(),
                    delta.scale.to_bits(),
                );
            }
            (None, None) => {}
            _ => return Ok(None),
        }
    }
    if !any_active {
        return Ok(None);
    }

    let key: ConcatKdaLoraKey = (dims.hidden, dims.proj, dims.heads, slot_keys);
    let dev_weak = Arc::downgrade(device);
    {
        let mut guard = KDA_CONCAT_LORA_CACHE.lock().map_err(|err| {
            flm_common::Error::Compute(format!("KDA concat LoRA cache lock poisoned: {err}"))
        })?;
        guard.retain(|entry| entry.device.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|entry| Weak::ptr_eq(&entry.device, &dev_weak) && entry.key == key)
        {
            return Ok(Some(hit.uploaded.clone()));
        }
    }

    let a_stride = rank.saturating_mul(hidden);
    let mut a_cat = vec![0.0_f32; KDA_IN_PROJ_SLOT_COUNT.saturating_mul(a_stride)];
    let total_rows = proj.saturating_mul(5).saturating_add(heads);
    let mut b_cat = vec![0.0_f32; total_rows.saturating_mul(rank)];
    for (idx, maybe_delta) in loras.into_iter().enumerate() {
        let Some(delta) = maybe_delta else {
            continue;
        };
        let a_dst = idx.saturating_mul(a_stride);
        if let Some(dst) = a_cat.get_mut(a_dst..a_dst.saturating_add(delta.lora_a.len())) {
            dst.copy_from_slice(&delta.lora_a);
        }
        let b_dst = idx.saturating_mul(proj).saturating_mul(rank);
        if let Some(dst) = b_cat.get_mut(b_dst..b_dst.saturating_add(delta.lora_b.len())) {
            for (out_val, &src_val) in dst.iter_mut().zip(delta.lora_b.iter()) {
                *out_val = src_val * delta.scale;
            }
        }
    }
    let uploaded = UploadedConcatKdaLora {
        a_cat: TypedBuffer::<f32>::storage_from(device.as_ref(), &a_cat).compute()?,
        b_cat: TypedBuffer::<f32>::storage_from(device.as_ref(), &b_cat).compute()?,
    };
    let mut guard = KDA_CONCAT_LORA_CACHE.lock().map_err(|err| {
        flm_common::Error::Compute(format!("KDA concat LoRA cache lock poisoned: {err}"))
    })?;
    guard.retain(|entry| entry.device.strong_count() > 0);
    if !guard
        .iter()
        .any(|entry| Weak::ptr_eq(&entry.device, &dev_weak) && entry.key == key)
    {
        if guard.len() >= MAX_CACHED_CONCAT_LORA {
            guard.remove(0);
        }
        guard.push(CachedConcatKdaLora {
            device: dev_weak,
            key,
            uploaded: uploaded.clone(),
        });
    }
    drop(guard);
    Ok(Some(uploaded))
}
