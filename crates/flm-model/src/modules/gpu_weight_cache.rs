//! Shared FNV-1a weight/LoRA digests, weak `QuantLinear` backing keys, and host `f32`
//! dequantization helpers for per-device GPU weight caches (`L172.B.2`).

use std::{
    ops::Range,
    sync::{Arc, Weak},
};

use gpu_compute::TypedBuffer;

use crate::{
    constants::NIBBLES_PER_U32,
    modules::{
        linear::{QuantBuffer, QuantLinear, RepackedTiles},
        lora::LoraDelta,
    },
};

/// 64-bit FNV-1a offset basis.
pub(crate) const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime multiplier.
pub(crate) const FNV_PRIME: u64 = 0x0100_0000_01b3;

const NIBBLE_BITS: usize = 4;
const NIBBLE_MASK: u32 = 0x0F;

/// Mixes a 64-bit word (little-endian bytes) into an FNV-1a `hash`.
#[inline]
pub(crate) fn fnv_mix_u64(mut hash: u64, word: u64) -> u64 {
    for b in word.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Mixes the length and IEEE-754 bit patterns of an `f32` slice into an FNV-1a `hash`.
#[inline]
pub(crate) fn fnv_mix_f32_slice(mut hash: u64, values: &[f32]) -> u64 {
    hash = fnv_mix_u64(hash, values.len() as u64);
    for &v in values {
        hash = fnv_mix_u64(hash, u64::from(v.to_bits()));
    }
    hash
}

/// Mixes an optional [`LoraDelta`] (dimensions, rank, scale, `lora_a`, and `lora_b`) into `hash`.
pub(crate) fn fnv_mix_lora(mut hash: u64, delta: Option<&LoraDelta>) -> u64 {
    match delta {
        None => fnv_mix_u64(hash, 0),
        Some(d) => {
            hash = fnv_mix_u64(hash, 1);
            hash = fnv_mix_u64(hash, d.in_features as u64);
            hash = fnv_mix_u64(hash, d.out_features as u64);
            hash = fnv_mix_u64(hash, d.rank as u64);
            hash = fnv_mix_u64(hash, u64::from(d.scale.to_bits()));
            hash = fnv_mix_f32_slice(hash, &d.lora_a);
            fnv_mix_f32_slice(hash, &d.lora_b)
        }
    }
}

/// Weak identity handle to a [`QuantLinear`]'s backing weight allocation so per-device GPU caches
/// evict automatically without ABA hazards on heap reallocation.
pub(crate) enum WeakQuantBacking {
    Owned(Weak<[u32]>),
    Repacked(Weak<RepackedTiles>),
    ZeroCopy(Weak<flm_safetensors::SafeTensors>, Range<u64>),
    Device(Weak<TypedBuffer<u32>>),
    Empty(usize),
}

impl WeakQuantBacking {
    #[must_use]
    pub(crate) fn from_linear(linear: &QuantLinear) -> Self {
        match &linear.w_q {
            QuantBuffer::Owned(arc) => Self::Owned(Arc::downgrade(arc)),
            QuantBuffer::RepackedTile4x8 { tile, .. } => Self::Repacked(Arc::downgrade(tile)),
            QuantBuffer::ZeroCopy {
                source, byte_range, ..
            } => Self::ZeroCopy(Arc::downgrade(source), byte_range.clone()),
            QuantBuffer::DeviceUploaded { len } => match linear.device_weights.as_ref() {
                Some(buf) => Self::Device(Arc::downgrade(buf)),
                None => Self::Empty(*len),
            },
        }
    }

    #[must_use]
    pub(crate) fn is_alive(&self) -> bool {
        match self {
            Self::Owned(w) => w.strong_count() > 0,
            Self::Repacked(w) => w.strong_count() > 0,
            Self::ZeroCopy(w, _) => w.strong_count() > 0,
            Self::Device(w) => w.strong_count() > 0,
            Self::Empty(_) => true,
        }
    }

    #[must_use]
    pub(crate) fn matches_linear(&self, linear: &QuantLinear) -> bool {
        match (self, &linear.w_q) {
            (Self::Owned(w), QuantBuffer::Owned(arc)) => Weak::ptr_eq(w, &Arc::downgrade(arc)),
            (Self::Repacked(w), QuantBuffer::RepackedTile4x8 { tile, .. }) => {
                Weak::ptr_eq(w, &Arc::downgrade(tile))
            }
            (
                Self::ZeroCopy(w, range),
                QuantBuffer::ZeroCopy {
                    source, byte_range, ..
                },
            ) => Weak::ptr_eq(w, &Arc::downgrade(source)) && range == byte_range,
            (Self::Device(w), QuantBuffer::DeviceUploaded { .. }) => {
                match linear.device_weights.as_ref() {
                    Some(buf) => Weak::ptr_eq(w, &Arc::downgrade(buf)),
                    None => false,
                }
            }
            (Self::Empty(a), QuantBuffer::DeviceUploaded { len }) => {
                linear.device_weights.is_none() && a == len
            }
            _ => false,
        }
    }
}

/// Dequantizes `linear` into a dense row-major `[out_features, in_features]` `f32` matrix for
/// `GemmLayout::NT` GPU dispatch when native 4-bit `Affine4` `gs=64` GEMM is inapplicable.
#[must_use]
pub(crate) fn dequantize_linear_to_f32(linear: &QuantLinear) -> Vec<f32> {
    let in_feat = linear.in_features;
    let out_feat = linear.out_features;
    let has_non_affine4 = linear
        .repacked_tile_4x8()
        .is_some_and(|t| !matches!(t, RepackedTiles::Affine4Bf16(_)));
    if !has_non_affine4
        && linear.group_size > 0
        && in_feat.is_multiple_of(NIBBLES_PER_U32)
        && in_feat.is_multiple_of(linear.group_size)
    {
        let words_per_row = in_feat.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = in_feat.div_euclid(linear.group_size);
        let w_q = linear.w_q.as_slice();
        let scales = linear.scales.as_slice();
        let biases = linear.biases.as_slice();
        if w_q.len() == out_feat.saturating_mul(words_per_row)
            && scales.len() == out_feat.saturating_mul(groups_per_row)
            && biases.len() == out_feat.saturating_mul(groups_per_row)
            && words_per_row > 0
            && groups_per_row > 0
        {
            let mut dense = vec![0.0_f32; out_feat.saturating_mul(in_feat)];
            for (((row_dst, row_w), row_s), row_b) in dense
                .chunks_exact_mut(in_feat)
                .zip(w_q.chunks_exact(words_per_row))
                .zip(scales.chunks_exact(groups_per_row))
                .zip(biases.chunks_exact(groups_per_row))
            {
                for (col, dst) in row_dst.iter_mut().enumerate() {
                    let g = col.div_euclid(linear.group_size);
                    if let (Some(&word), Some(s_val), Some(b_val)) = (
                        row_w.get(col.div_euclid(NIBBLES_PER_U32)),
                        row_s.get(g),
                        row_b.get(g),
                    ) {
                        let shift = (col.rem_euclid(NIBBLES_PER_U32)) * NIBBLE_BITS;
                        let q = ((word >> shift) & NIBBLE_MASK) as u8;
                        *dst = f32::from(q).mul_add(s_val.to_f32(), b_val.to_f32());
                    }
                }
            }
            return dense;
        }
    }
    let mut identity = vec![0.0_f32; in_feat.saturating_mul(in_feat)];
    for (i, row) in identity.chunks_exact_mut(in_feat).enumerate() {
        if let Some(diag) = row.get_mut(i) {
            *diag = 1.0;
        }
    }
    let mut transposed = vec![0.0_f32; in_feat.saturating_mul(out_feat)];
    linear.forward_batch(&identity, in_feat, &mut transposed);
    let mut dense = vec![0.0_f32; out_feat.saturating_mul(in_feat)];
    for (col, src_col) in transposed.chunks_exact(out_feat).enumerate() {
        for (dst_row, &val) in dense.chunks_exact_mut(in_feat).zip(src_col.iter()) {
            if let Some(dst) = dst_row.get_mut(col) {
                *dst = val;
            }
        }
    }
    dense
}
