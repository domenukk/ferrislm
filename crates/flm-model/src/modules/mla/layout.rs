//! Per-token layout of cached MLA latent KV entries (`L149.A.1`).
//!
//! A cached MLA token is the compressed latent (`kv_lora_rank` floats) followed by the shared rotary
//! key (`qk_rope_head_dim` floats). Host entries store each half packed under the cache's
//! [`KvPrecision`] (one stored `f32` word holds 1, 2 or 4 elements), sealed pages and Warm-tier
//! remainders concatenate those stored words, and device buffers hold the unpacked `f32` layout the
//! GPU kernels index ([`MlaTokenDims::token_floats`] floats per token).
//!
//! The dims come from the loaded model ([`super::MlaAttention::token_dims`]). Deriving widths from
//! `edge0-8b` constants silently corrupts every other MLA model: `64/16` tokens were re-split as
//! `512/64` after a Warm-tier round trip.

use flm_common::KvPrecision;
use flm_ops::kernels::kv_precision::{
    pack_kv_bf16_words, unpack_kv_bf16_words, unpack_kv_fp8_e4m3_words,
};
use serde::{Deserialize, Serialize};

use crate::constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM};

/// Elements packed into one stored `f32` word under [`KvPrecision::Bf16`].
const BF16_ELEMENTS_PER_WORD: usize = 2;
/// Elements packed into one stored `f32` word under [`KvPrecision::Fp8E4m3`].
const FP8_ELEMENTS_PER_WORD: usize = 4;
/// Per-element scale of the host `fp8_e4m3` packing (values are stored unscaled).
const FP8_UNIT_SCALE: f32 = 1.0;
/// Width of one `fp8_e4m3` byte lane inside a packed word.
const FP8_LANE_BITS: u32 = 8;

/// Width of one cached MLA token: compressed latent followed by the rotary key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MlaTokenDims {
    /// Compressed latent width ($d_{c,kv}$ = `kv_lora_rank`).
    pub latent: usize,
    /// Rotary key width ($d_{h,rope}$ = `qk_rope_head_dim`).
    pub rope: usize,
}

/// Canonical type alias for [`MlaTokenDims`] (`L149.A.1`).
pub type MlaKvLayout = MlaTokenDims;

impl MlaTokenDims {
    /// Dims of the `edge0-8b` target model (`512` latent + `64` rotary floats per token).
    pub const EDGE0_8B: Self = Self {
        latent: MLA_KV_LORA_RANK,
        rope: MLA_QK_ROPE_HEAD_DIM,
    };

    /// Floats per cached token (`latent + rope`), the device buffer stride.
    #[must_use]
    pub const fn token_floats(self) -> usize {
        self.latent + self.rope
    }

    /// Stored `f32` words per token for the latent and rotary halves under `precision`.
    #[must_use]
    pub const fn stored_widths(self, precision: KvPrecision) -> (usize, usize) {
        (
            stored_words(self.latent, precision),
            stored_words(self.rope, rope_precision(precision)),
        )
    }

    /// Stored `f32` words per token under `precision`, the sealed-page and Warm-remainder stride.
    #[must_use]
    pub const fn stored_token_floats(self, precision: KvPrecision) -> usize {
        let (latent, rope) = self.stored_widths(precision);
        latent + rope
    }
}

/// Effective storage precision for the decoupled rotary key (`k_rope`) half (`Bf16` under `WhtKv4`).
#[must_use]
pub(crate) const fn rope_precision(precision: KvPrecision) -> KvPrecision {
    match precision {
        KvPrecision::WhtKv4 => KvPrecision::Bf16,
        KvPrecision::F32 | KvPrecision::Bf16 | KvPrecision::Fp8E4m3 => precision,
    }
}

/// Number of stored `f32` words holding `elements` values under `precision`.
const fn stored_words(elements: usize, precision: KvPrecision) -> usize {
    match precision {
        KvPrecision::F32 => elements,
        KvPrecision::Bf16 => elements.div_ceil(BF16_ELEMENTS_PER_WORD),
        KvPrecision::Fp8E4m3 => elements.div_ceil(FP8_ELEMENTS_PER_WORD),
        KvPrecision::WhtKv4 => flm_common::wht_kv4_words_for_elements(elements),
    }
}

/// Pack `values` into stored words under `precision` (identity for [`KvPrecision::F32`]).
///
/// # Errors
///
/// Returns [`flm_common::Error`] if `values.len()` is incompatible with `WhtKv4` block dimensions.
pub(crate) fn pack_kv_words(
    values: &[f32],
    precision: KvPrecision,
) -> flm_common::Result<Vec<f32>> {
    Ok(match precision {
        KvPrecision::F32 => values.to_vec(),
        KvPrecision::Bf16 => pack_kv_bf16_words(values)
            .into_iter()
            .map(f32::from_bits)
            .collect(),
        KvPrecision::Fp8E4m3 => values
            .chunks(FP8_ELEMENTS_PER_WORD)
            .map(|lanes| {
                let word = lanes.iter().zip(0_u32..).fold(0_u32, |acc, (&v, lane)| {
                    acc | (u32::from(flm_quant::f32_to_fp8_e4m3(v)) << (lane * FP8_LANE_BITS))
                });
                f32::from_bits(word)
            })
            .collect(),
        KvPrecision::WhtKv4 => {
            if values.is_empty() {
                return Ok(Vec::new());
            }
            let block_size =
                flm_quant::wht_kv::select_wht_block_size(values.len()).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "MLA WHT-KV4 pack len {} is not divisible by 16",
                        values.len()
                    ))
                })?;
            let mut packed = vec![0_u32; flm_common::wht_kv4_words_for_elements(values.len())];
            flm_quant::wht_kv::pack_wht_kv4_row(values, None, block_size, &mut packed)
                .map_err(|err| flm_common::Error::Compute(format!("MLA WHT-KV4 pack: {err}")))?;
            packed.into_iter().map(f32::from_bits).collect()
        }
    })
}

/// Unpack `elements` values from stored `words` under `precision` (identity for [`KvPrecision::F32`]).
///
/// # Errors
///
/// Returns [`flm_common::Error`] if `elements` is incompatible with `WhtKv4` or `words` is undersized.
pub(crate) fn unpack_kv_words(
    words: &[f32],
    elements: usize,
    precision: KvPrecision,
) -> flm_common::Result<Vec<f32>> {
    Ok(match precision {
        KvPrecision::F32 => words.iter().copied().take(elements).collect(),
        KvPrecision::Bf16 => {
            let raw: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            unpack_kv_bf16_words(&raw, elements)
        }
        KvPrecision::Fp8E4m3 => {
            let raw: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            unpack_kv_fp8_e4m3_words(&raw, FP8_UNIT_SCALE, elements)
        }
        KvPrecision::WhtKv4 => {
            if elements == 0 {
                return Ok(Vec::new());
            }
            let block_size =
                flm_quant::wht_kv::select_wht_block_size(elements).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "MLA WHT-KV4 unpack len {elements} is not divisible by 16"
                    ))
                })?;
            let raw: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            let mut out = vec![0.0_f32; elements];
            flm_quant::wht_kv::unpack_wht_kv4_row(&raw, None, elements, block_size, &mut out)
                .map_err(|err| flm_common::Error::Compute(format!("MLA WHT-KV4 unpack: {err}")))?;
            out
        }
    })
}

/// Packs one split-precision MLA token (`latent` + `rope`), keeping `rope` in `Bf16` under `WhtKv4`.
///
/// # Errors
///
/// Returns [`flm_common::Error`] if `latent.len()` is incompatible with `WhtKv4` block dimensions.
pub(crate) fn pack_mla_token_words(
    latent: &[f32],
    rope: &[f32],
    precision: KvPrecision,
) -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
    Ok((
        pack_kv_words(latent, precision)?,
        pack_kv_words(rope, rope_precision(precision))?,
    ))
}

/// Unpacks one split-precision MLA token (`latent_words` + `rope_words`) back to `(latent, rope)` `f32`.
///
/// # Errors
///
/// Returns [`flm_common::Error`] if `dims.latent` is incompatible with `WhtKv4` or word slices are undersized.
pub(crate) fn unpack_mla_token_words(
    latent_words: &[f32],
    rope_words: &[f32],
    dims: MlaTokenDims,
    precision: KvPrecision,
) -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
    Ok((
        unpack_kv_words(latent_words, dims.latent, precision)?,
        unpack_kv_words(rope_words, dims.rope, rope_precision(precision))?,
    ))
}
