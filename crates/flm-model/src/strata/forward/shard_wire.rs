//! Vectorized `f32`/`bf16`/`q8_0` activation wire framing for multi-device Strata shards.
//!
//! Encodes and decodes single-token ([`StrataShardActivationPacket`]) and batched multi-token
//! ([`StrataShardBatchPacket`]) Hyper-Connection + PLE frames using `wide` SIMD (`f32x8`/`i32x8`/
//! `u32x8`) and bulk `bytemuck` copies directly into pre-sized byte buffers.

use flm_common::{Error, Result};
use flm_quant::convert::{bf16_bits_to_f32, f32_to_bf16_bits};
use wide::{f32x8, i32x8, u32x8};

/// Wire magic (`"STSH"`) for serialized [`StrataShardActivationPacket`] frames.
const SHARD_PACKET_MAGIC: [u8; 4] = *b"STSH";
/// Wire magic (`"STSB"`) for serialized [`StrataShardBatchPacket`] multi-token frames.
const SHARD_BATCH_MAGIC: [u8; 4] = *b"STSB";
/// Exact `f32` shard activation wire dtype tag (`1`).
pub const WIRE_DTYPE_F32: u8 = 1;
/// Rounded `bf16` shard activation wire dtype tag (`2`).
pub const WIRE_DTYPE_BF16: u8 = 2;
/// Block-quantized `q8_0` (`f16` scale + `32` `i8` quants) shard activation wire dtype tag (`3`).
pub const WIRE_DTYPE_Q8_0: u8 = 3;

pub(super) const WIRE_HEADER_BYTES: usize = 20;
const BATCH_WIRE_HEADER_BYTES: usize = 24;
const F32_ELEM_BYTES: usize = 4;
const BF16_ELEM_BYTES: usize = 2;
pub(super) const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_SCALE_BYTES: usize = 2;
pub(super) const Q8_0_BLOCK_BYTES: usize = Q8_0_SCALE_BYTES + Q8_0_BLOCK_ELEMS;
const Q8_0_MAX_QUANT: f32 = 127.0;
const Q8_0_MIN_QUANT: f32 = -127.0;
const SIMD_LANES: usize = 8;
const BF16_SIMD_BYTES: usize = SIMD_LANES * BF16_ELEM_BYTES;
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_EXP_BITS: u32 = 0x7F80_0000;
const F32_SIGN_BIT_SHIFT: u32 = 31;
const BF16_SHIFT: u32 = 16;
const BF16_ROUND_BIAS_BASE: u32 = 0x0000_7FFF;
const BF16_QUIET_NAN_BIT: u32 = 0x0040;
const LOW_U16_MASK: u32 = 0xFFFF;
const HEADER_DTYPE_OFFSET: usize = 4;
const HEADER_FIELD0_OFFSET: usize = 8;
const HEADER_FIELD1_OFFSET: usize = 12;
const HEADER_FIELD2_OFFSET: usize = 16;
const HEADER_FIELD3_OFFSET: usize = 20;

#[inline]
pub(super) const fn q8_0_encoded_bytes(elem_count: usize) -> usize {
    elem_count
        .div_ceil(Q8_0_BLOCK_ELEMS)
        .saturating_mul(Q8_0_BLOCK_BYTES)
}

fn encode_f32_slice(values: &[f32], out: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(bytemuck::cast_slice(values));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &val in values {
            out.extend_from_slice(&val.to_bits().to_le_bytes());
        }
    }
}

fn encode_f32_payload(first: &[f32], second: &[f32], out: &mut Vec<u8>) {
    encode_f32_slice(first, out);
    encode_f32_slice(second, out);
}

fn encode_bf16_slice(values: &[f32], dst: &mut [u8]) {
    let (in_chunks, in_tail) = values.as_chunks::<SIMD_LANES>();
    let (out_chunks, out_tail) = dst.as_chunks_mut::<BF16_SIMD_BYTES>();

    let abs_mask = u32x8::splat(F32_ABS_MASK);
    let inf_bits = u32x8::splat(F32_INF_EXP_BITS);
    let round_base = u32x8::splat(BF16_ROUND_BIAS_BASE);
    let one = u32x8::ONE;
    let qnan_bit = u32x8::splat(BF16_QUIET_NAN_BIT);

    for (in_blk, out_blk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        let bits: u32x8 = bytemuck::cast(*in_blk);
        let abs_bits = bits & abs_mask;
        let is_nan_bit = (inf_bits - abs_bits) >> F32_SIGN_BIT_SHIFT;
        let nan_mask = u32x8::ZERO - is_nan_bit;
        let upper = bits >> BF16_SHIFT;
        let lsb = upper & one;
        let rounded = (bits + round_base + lsb) >> BF16_SHIFT;
        let quiet_nan = upper | qnan_bit;
        let words = ((nan_mask & quiet_nan) | (!nan_mask & rounded)).to_array();
        let u16s: [u16; SIMD_LANES] = words.map(|w| {
            let [b0, b1, _, _] = (w & LOW_U16_MASK).to_le_bytes();
            u16::from_le_bytes([b0, b1]).to_le()
        });
        *out_blk = bytemuck::cast(u16s);
    }

    let (tail_pairs, _rem) = out_tail.as_chunks_mut::<BF16_ELEM_BYTES>();
    for (&val, pair) in in_tail.iter().zip(tail_pairs.iter_mut()) {
        *pair = f32_to_bf16_bits(val).to_le_bytes();
    }
}

fn encode_bf16_payload(first: &[f32], second: &[f32], out: &mut Vec<u8>) {
    let first_bytes = first.len().saturating_mul(BF16_ELEM_BYTES);
    let second_bytes = second.len().saturating_mul(BF16_ELEM_BYTES);
    let base = out.len();
    out.resize(
        base.saturating_add(first_bytes)
            .saturating_add(second_bytes),
        0,
    );
    if let Some(dst_first) = out.get_mut(base..base + first_bytes) {
        encode_bf16_slice(first, dst_first);
    }
    if let Some(dst_second) = out.get_mut(base + first_bytes..base + first_bytes + second_bytes) {
        encode_bf16_slice(second, dst_second);
    }
}

#[inline]
fn simd_quantize_q8_lane(v: f32x8, inv_v: f32x8, min_v: f32x8, max_v: f32x8) -> [u8; SIMD_LANES] {
    let clamped = (v * inv_v).max(min_v).min(max_v);
    let ints = clamped.round_int().to_array();
    ints.map(|q| {
        let [lo, _, _, _] = q.to_le_bytes();
        lo
    })
}

fn compute_q8_block_scale(amax: f32) -> (half::f16, f32) {
    let raw_scale = amax / Q8_0_MAX_QUANT;
    let candidate = half::f16::from_f32(raw_scale);
    let scale_f16 = if candidate.is_finite() {
        candidate
    } else {
        half::f16::MAX
    };
    let eff_scale = scale_f16.to_f32();
    let inv_scale = if eff_scale > 0.0 {
        1.0 / eff_scale
    } else {
        0.0
    };
    (scale_f16, inv_scale)
}

fn encode_q8_0_block_32(
    src: &[f32; Q8_0_BLOCK_ELEMS],
    dst: &mut [u8; Q8_0_BLOCK_BYTES],
) -> Result<()> {
    let (lanes, _) = src.as_chunks::<SIMD_LANES>();
    let [a0, a1, a2, a3] = lanes else {
        return Err(Error::InvalidShape(
            "internal q8_0 32-elem split failure".to_owned(),
        ));
    };
    let v0 = f32x8::new(*a0);
    let v1 = f32x8::new(*a1);
    let v2 = f32x8::new(*a2);
    let v3 = f32x8::new(*a3);

    // Fast SIMD finiteness check: if any lane is NaN or +/-Inf, the sum is non-finite.
    let sum_check = ((v0 + v1) + (v2 + v3)).reduce_add();
    if !sum_check.is_finite() && src.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidShape(
            "cannot encode non-finite activation value in q8_0 shard wire frame".to_owned(),
        ));
    }

    let vmax = v0.abs().max(v1.abs()).max(v2.abs()).max(v3.abs());
    let amax = vmax.to_array().into_iter().fold(0.0_f32, f32::max);
    let (scale_f16, inv_scale) = compute_q8_block_scale(amax);
    let [s0, s1] = scale_f16.to_bits().to_le_bytes();
    dst[0] = s0;
    dst[1] = s1;

    let inv_v = f32x8::splat(inv_scale);
    let min_v = f32x8::splat(Q8_0_MIN_QUANT);
    let max_v = f32x8::splat(Q8_0_MAX_QUANT);
    let q_groups = [
        simd_quantize_q8_lane(v0, inv_v, min_v, max_v),
        simd_quantize_q8_lane(v1, inv_v, min_v, max_v),
        simd_quantize_q8_lane(v2, inv_v, min_v, max_v),
        simd_quantize_q8_lane(v3, inv_v, min_v, max_v),
    ];
    if let Some(q_dst) = dst.get_mut(Q8_0_SCALE_BYTES..Q8_0_BLOCK_BYTES) {
        let (dst_lanes, _) = q_dst.as_chunks_mut::<SIMD_LANES>();
        for (slot, group) in dst_lanes.iter_mut().zip(q_groups.iter()) {
            *slot = *group;
        }
    }
    Ok(())
}

fn encode_q8_0_slice(values: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let encoded_len = q8_0_encoded_bytes(values.len());
    if encoded_len == 0 {
        return Ok(());
    }
    let base = out.len();
    out.resize(base.saturating_add(encoded_len), 0);
    let dst = out
        .get_mut(base..base + encoded_len)
        .ok_or_else(|| Error::InvalidShape("q8_0 encode output slice out of bounds".to_owned()))?;
    let (src_full, src_rem) = values.as_chunks::<Q8_0_BLOCK_ELEMS>();
    let (dst_blocks, _dst_rem) = dst.as_chunks_mut::<Q8_0_BLOCK_BYTES>();

    for (src_blk, dst_blk) in src_full.iter().zip(dst_blocks.iter_mut()) {
        encode_q8_0_block_32(src_blk, dst_blk)?;
    }
    if !src_rem.is_empty()
        && let Some(tail_dst) = dst_blocks.get_mut(src_full.len())
    {
        let mut padded = [0.0_f32; Q8_0_BLOCK_ELEMS];
        if let Some(head) = padded.get_mut(..src_rem.len()) {
            head.copy_from_slice(src_rem);
        }
        encode_q8_0_block_32(&padded, tail_dst)?;
    }
    Ok(())
}

fn decode_q8_0_slice(bytes: &[u8], elem_count: usize) -> Result<Vec<f32>> {
    let expected = q8_0_encoded_bytes(elem_count);
    if bytes.len() != expected {
        return Err(Error::InvalidShape(format!(
            "q8_0 shard slice {} B != expected {expected} B for {elem_count} elems",
            bytes.len()
        )));
    }
    let mut out = vec![0.0_f32; elem_count];
    let (blocks, _rem) = bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (out_full, out_tail) = out.as_chunks_mut::<Q8_0_BLOCK_ELEMS>();

    for (block, dst_blk) in blocks.iter().zip(out_full.iter_mut()) {
        let [s0, s1, quants @ ..] = block;
        let scale = half::f16::from_bits(u16::from_le_bytes([*s0, *s1])).to_f32();
        if !scale.is_finite() {
            return Err(Error::InvalidShape(
                "non-finite f16 block scale in q8_0 shard wire frame".to_owned(),
            ));
        }
        let scale_v = f32x8::splat(scale);
        let (q_chunks, _) = quants.as_chunks::<SIMD_LANES>();
        let (d_chunks, _) = dst_blk.as_chunks_mut::<SIMD_LANES>();
        for (qc, dc) in q_chunks.iter().zip(d_chunks.iter_mut()) {
            let widened = i32x8::new(qc.map(|b| i32::from(b.cast_signed())));
            *dc = (widened.round_float() * scale_v).to_array();
        }
    }

    if !out_tail.is_empty()
        && let Some(last_block) = blocks.get(out_full.len())
    {
        let [s0, s1, quants @ ..] = last_block;
        let scale = half::f16::from_bits(u16::from_le_bytes([*s0, *s1])).to_f32();
        if !scale.is_finite() {
            return Err(Error::InvalidShape(
                "non-finite f16 block scale in q8_0 shard wire frame".to_owned(),
            ));
        }
        for (dst, &raw_q) in out_tail.iter_mut().zip(quants.iter()) {
            *dst = f32::from(raw_q.cast_signed()) * scale;
        }
    }
    Ok(out)
}

fn decode_bf16_slice(bytes: &[u8], elem_count: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; elem_count];
    let (in_chunks, in_tail) = bytes.as_chunks::<BF16_SIMD_BYTES>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<SIMD_LANES>();
    for (in_blk, out_blk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        let u16s: [u16; SIMD_LANES] = bytemuck::cast(*in_blk);
        let shifted = u32x8::new(u16s.map(|w| u32::from(u16::from_le(w)))) << BF16_SHIFT;
        *out_blk = bytemuck::cast(shifted);
    }
    let (tail_pairs, _) = in_tail.as_chunks::<BF16_ELEM_BYTES>();
    for (pair, dst) in tail_pairs.iter().zip(out_tail.iter_mut()) {
        *dst = bf16_bits_to_f32(u16::from_le_bytes(*pair));
    }
    out
}

fn decode_f32_slice(bytes: &[u8], elem_count: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; elem_count];
    #[cfg(target_endian = "little")]
    {
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let (quads, _) = bytes.as_chunks::<F32_ELEM_BYTES>();
        for (quad, dst) in quads.iter().zip(out.iter_mut()) {
            *dst = f32::from_bits(u32::from_le_bytes(*quad));
        }
    }
    out
}

fn decode_payload_pair(
    dtype: u8,
    body: &[u8],
    res_len: usize,
    ple_len: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let total_elems = res_len
        .checked_add(ple_len)
        .ok_or_else(|| Error::InvalidShape("shard packet element count overflow".to_owned()))?;
    match dtype {
        WIRE_DTYPE_BF16 => {
            let expected = total_elems
                .checked_mul(BF16_ELEM_BYTES)
                .ok_or_else(|| Error::InvalidShape("bf16 shard body byte overflow".to_owned()))?;
            if body.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "bf16 shard packet body {} B != expected {expected} B",
                    body.len()
                )));
            }
            let res_bytes = res_len.saturating_mul(BF16_ELEM_BYTES);
            let Some((res_slice, ple_slice)) = body.split_at_checked(res_bytes) else {
                return Err(Error::InvalidShape(
                    "bf16 shard body split out of bounds".to_owned(),
                ));
            };
            Ok((
                decode_bf16_slice(res_slice, res_len),
                decode_bf16_slice(ple_slice, ple_len),
            ))
        }
        WIRE_DTYPE_F32 => {
            let expected = total_elems
                .checked_mul(F32_ELEM_BYTES)
                .ok_or_else(|| Error::InvalidShape("f32 shard body byte overflow".to_owned()))?;
            if body.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "f32 shard packet body {} B != expected {expected} B",
                    body.len()
                )));
            }
            let res_bytes = res_len.saturating_mul(F32_ELEM_BYTES);
            let Some((res_slice, ple_slice)) = body.split_at_checked(res_bytes) else {
                return Err(Error::InvalidShape(
                    "f32 shard body split out of bounds".to_owned(),
                ));
            };
            Ok((
                decode_f32_slice(res_slice, res_len),
                decode_f32_slice(ple_slice, ple_len),
            ))
        }
        WIRE_DTYPE_Q8_0 => {
            let res_bytes = q8_0_encoded_bytes(res_len);
            let ple_bytes = q8_0_encoded_bytes(ple_len);
            let expected = res_bytes
                .checked_add(ple_bytes)
                .ok_or_else(|| Error::InvalidShape("q8_0 shard body byte overflow".to_owned()))?;
            if body.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "q8_0 shard packet body {} B != expected {expected} B",
                    body.len()
                )));
            }
            let Some((res_slice, ple_slice)) = body.split_at_checked(res_bytes) else {
                return Err(Error::InvalidShape(
                    "q8_0 shard body split out of bounds".to_owned(),
                ));
            };
            let residual_hc = decode_q8_0_slice(res_slice, res_len)?;
            let ple_emb = decode_q8_0_slice(ple_slice, ple_len)?;
            Ok((residual_hc, ple_emb))
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported shard wire dtype tag {other}"
        ))),
    }
}

fn checked_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|err| Error::InvalidShape(format!("{label} overflows u32: {err}")))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let slice = buf
        .get(off..off + F32_ELEM_BYTES)
        .ok_or_else(|| Error::InvalidShape("header u32 out of bounds".to_owned()))?;
    let mut arr = [0u8; F32_ELEM_BYTES];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

/// Inter-device single-token activation handoff between contiguous `qwen4exp` layer shards (`[start..end)`).
#[derive(Debug, Clone, PartialEq)]
pub struct StrataShardActivationPacket {
    /// Sequence token position (`0`-indexed).
    pub pos: usize,
    /// Flattened `hc_count * n_embd` Hyper-Connection residual streams.
    pub residual_hc: Vec<f32>,
    /// Token-level gathered 3-gram PLE embedding (`len == n_embd`, empty when model has no PLE).
    pub ple_emb: Vec<f32>,
}

impl StrataShardActivationPacket {
    fn write_header(&self, dtype: u8, payload_cap: usize) -> Result<Vec<u8>> {
        let pos_u32 = checked_u32(self.pos, "shard pos")?;
        let res_len = checked_u32(self.residual_hc.len(), "residual_hc len")?;
        let ple_len = checked_u32(self.ple_emb.len(), "ple_emb len")?;
        let mut out = Vec::with_capacity(WIRE_HEADER_BYTES.saturating_add(payload_cap));
        out.extend_from_slice(&SHARD_PACKET_MAGIC);
        out.extend_from_slice(&[dtype, 0, 0, 0]);
        out.extend_from_slice(&pos_u32.to_le_bytes());
        out.extend_from_slice(&res_len.to_le_bytes());
        out.extend_from_slice(&ple_len.to_le_bytes());
        Ok(out)
    }

    /// Encode this activation handoff as a compact little-endian `bf16` wire frame (`~25 KiB` on `145B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions exceed `u32::MAX`.
    pub fn encode_wire_bf16(&self) -> Result<Vec<u8>> {
        let elems = self.residual_hc.len().saturating_add(self.ple_emb.len());
        let mut out = self.write_header(WIRE_DTYPE_BF16, elems.saturating_mul(BF16_ELEM_BYTES))?;
        encode_bf16_payload(&self.residual_hc, &self.ple_emb, &mut out);
        Ok(out)
    }

    /// Encode this activation handoff as an exact little-endian `f32` wire frame (`~50 KiB` on `145B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions exceed `u32::MAX`.
    pub fn encode_wire_f32(&self) -> Result<Vec<u8>> {
        let elems = self.residual_hc.len().saturating_add(self.ple_emb.len());
        let mut out = self.write_header(WIRE_DTYPE_F32, elems.saturating_mul(F32_ELEM_BYTES))?;
        encode_f32_payload(&self.residual_hc, &self.ple_emb, &mut out);
        Ok(out)
    }

    /// Encode this activation handoff as a compact block-quantized `q8_0` wire frame
    /// (`32`-element blocks of `f16` scale + `32` `i8` quants, `~13.3 KiB` on `145B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions exceed `u32::MAX` or values are non-finite.
    pub fn encode_wire_q8_0(&self) -> Result<Vec<u8>> {
        let payload_bytes = q8_0_encoded_bytes(self.residual_hc.len())
            .saturating_add(q8_0_encoded_bytes(self.ple_emb.len()));
        let mut out = self.write_header(WIRE_DTYPE_Q8_0, payload_bytes)?;
        encode_q8_0_slice(&self.residual_hc, &mut out)?;
        encode_q8_0_slice(&self.ple_emb, &mut out)?;
        Ok(out)
    }

    /// Decode an `f32`, `bf16`, or `q8_0` wire frame produced by `encode_wire_*`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidDType`] on truncated or malformed frames.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self> {
        let hdr = bytes.get(..WIRE_HEADER_BYTES).ok_or_else(|| {
            Error::InvalidShape("truncated StrataShardActivationPacket header".to_owned())
        })?;
        if hdr.get(..SHARD_PACKET_MAGIC.len()) != Some(SHARD_PACKET_MAGIC.as_slice()) {
            return Err(Error::InvalidShape(
                "invalid StrataShardActivationPacket magic".to_owned(),
            ));
        }
        let dtype = *hdr.get(HEADER_DTYPE_OFFSET).unwrap_or(&0);
        let pos = read_u32_le(hdr, HEADER_FIELD0_OFFSET)? as usize;
        let res_len = read_u32_le(hdr, HEADER_FIELD1_OFFSET)? as usize;
        let ple_len = read_u32_le(hdr, HEADER_FIELD2_OFFSET)? as usize;
        let body = bytes.get(WIRE_HEADER_BYTES..).unwrap_or(&[]);
        let (residual_hc, ple_emb) = decode_payload_pair(dtype, body, res_len, ple_len)?;
        Ok(Self {
            pos,
            residual_hc,
            ple_emb,
        })
    }
}

/// Batched multi-token activation handoff between contiguous `qwen4exp` layer shards for prefill
/// chunks and multi-token speculative draft verification across phone pipelines.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataShardBatchPacket {
    /// Sequence position of the first token in the batch (`0`-indexed).
    pub start_pos: usize,
    /// Number of contiguous tokens carried in this packet (`>= 1`).
    pub batch_tokens: usize,
    /// Per-token flattened Hyper-Connection stream width (`hc_count * n_embd`).
    pub hc_dim: usize,
    /// Per-token gathered 3-gram PLE embedding width (`n_embd`, or `0` when unused/stripped).
    pub ple_dim: usize,
    /// Flattened `[batch_tokens, hc_dim]` Hyper-Connection residual buffer.
    pub residual_hc: Vec<f32>,
    /// Flattened `[batch_tokens, ple_dim]` PLE embedding buffer (empty when `ple_dim == 0`).
    pub ple_emb: Vec<f32>,
}

impl StrataShardBatchPacket {
    pub(super) fn validate_shape(&self) -> Result<(usize, usize)> {
        if self.batch_tokens == 0 || self.hc_dim == 0 {
            return Err(Error::InvalidShape(format!(
                "StrataShardBatchPacket requires non-zero batch_tokens ({}) and hc_dim ({})",
                self.batch_tokens, self.hc_dim
            )));
        }
        let expected_res = self
            .batch_tokens
            .checked_mul(self.hc_dim)
            .ok_or_else(|| Error::InvalidShape("batch residual_hc size overflow".to_owned()))?;
        let expected_ple = self
            .batch_tokens
            .checked_mul(self.ple_dim)
            .ok_or_else(|| Error::InvalidShape("batch ple_emb size overflow".to_owned()))?;
        if self.residual_hc.len() != expected_res {
            return Err(Error::InvalidShape(format!(
                "batch residual_hc len {} != batch_tokens ({}) * hc_dim ({})",
                self.residual_hc.len(),
                self.batch_tokens,
                self.hc_dim
            )));
        }
        if self.ple_emb.len() != expected_ple {
            return Err(Error::InvalidShape(format!(
                "batch ple_emb len {} != batch_tokens ({}) * ple_dim ({})",
                self.ple_emb.len(),
                self.batch_tokens,
                self.ple_dim
            )));
        }
        Ok((expected_res, expected_ple))
    }

    fn write_header(&self, dtype: u8, payload_cap: usize) -> Result<Vec<u8>> {
        let start_u32 = checked_u32(self.start_pos, "batch start_pos")?;
        let tokens_u32 = checked_u32(self.batch_tokens, "batch_tokens")?;
        let hc_u32 = checked_u32(self.hc_dim, "batch hc_dim")?;
        let ple_u32 = checked_u32(self.ple_dim, "batch ple_dim")?;
        let mut out = Vec::with_capacity(BATCH_WIRE_HEADER_BYTES.saturating_add(payload_cap));
        out.extend_from_slice(&SHARD_BATCH_MAGIC);
        out.extend_from_slice(&[dtype, 0, 0, 0]);
        out.extend_from_slice(&start_u32.to_le_bytes());
        out.extend_from_slice(&tokens_u32.to_le_bytes());
        out.extend_from_slice(&hc_u32.to_le_bytes());
        out.extend_from_slice(&ple_u32.to_le_bytes());
        Ok(out)
    }

    /// Encode this multi-token batch handoff as a lossless little-endian `f32` wire frame.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid shape or `u32` header field overflow.
    pub fn encode_wire_f32(&self) -> Result<Vec<u8>> {
        let (res_len, ple_len) = self.validate_shape()?;
        let elems = res_len.saturating_add(ple_len);
        let mut out = self.write_header(WIRE_DTYPE_F32, elems.saturating_mul(F32_ELEM_BYTES))?;
        encode_f32_payload(&self.residual_hc, &self.ple_emb, &mut out);
        Ok(out)
    }

    /// Encode this multi-token batch handoff as a little-endian `bf16` wire frame.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid shape or `u32` header field overflow.
    pub fn encode_wire_bf16(&self) -> Result<Vec<u8>> {
        let (res_len, ple_len) = self.validate_shape()?;
        let elems = res_len.saturating_add(ple_len);
        let mut out = self.write_header(WIRE_DTYPE_BF16, elems.saturating_mul(BF16_ELEM_BYTES))?;
        encode_bf16_payload(&self.residual_hc, &self.ple_emb, &mut out);
        Ok(out)
    }

    /// Encode this multi-token batch handoff as a compact `q8_0` (`f16` scale + `32` `i8`) wire frame.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid shape, `u32` overflow, or non-finite values.
    pub fn encode_wire_q8_0(&self) -> Result<Vec<u8>> {
        let (res_len, ple_len) = self.validate_shape()?;
        let payload_bytes = q8_0_encoded_bytes(res_len).saturating_add(q8_0_encoded_bytes(ple_len));
        let mut out = self.write_header(WIRE_DTYPE_Q8_0, payload_bytes)?;
        encode_q8_0_slice(&self.residual_hc, &mut out)?;
        encode_q8_0_slice(&self.ple_emb, &mut out)?;
        Ok(out)
    }

    /// Decode a batched wire frame produced by [`Self::encode_wire_f32`], [`Self::encode_wire_bf16`],
    /// or [`Self::encode_wire_q8_0`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidDType`] on truncated or malformed frames.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self> {
        let hdr = bytes.get(..BATCH_WIRE_HEADER_BYTES).ok_or_else(|| {
            Error::InvalidShape("truncated StrataShardBatchPacket header".to_owned())
        })?;
        if hdr.get(..SHARD_BATCH_MAGIC.len()) != Some(SHARD_BATCH_MAGIC.as_slice()) {
            return Err(Error::InvalidShape(
                "invalid StrataShardBatchPacket magic".to_owned(),
            ));
        }
        let dtype = *hdr.get(HEADER_DTYPE_OFFSET).unwrap_or(&0);
        let start_pos = read_u32_le(hdr, HEADER_FIELD0_OFFSET)? as usize;
        let batch_tokens = read_u32_le(hdr, HEADER_FIELD1_OFFSET)? as usize;
        let hc_dim = read_u32_le(hdr, HEADER_FIELD2_OFFSET)? as usize;
        let ple_dim = read_u32_le(hdr, HEADER_FIELD3_OFFSET)? as usize;
        if batch_tokens == 0 || hc_dim == 0 {
            return Err(Error::InvalidShape(
                "batch shard wire frame must have batch_tokens >= 1 and hc_dim >= 1".to_owned(),
            ));
        }
        let res_len = batch_tokens
            .checked_mul(hc_dim)
            .ok_or_else(|| Error::InvalidShape("batch residual_hc length overflow".to_owned()))?;
        let ple_len = batch_tokens
            .checked_mul(ple_dim)
            .ok_or_else(|| Error::InvalidShape("batch ple_emb length overflow".to_owned()))?;
        let body = bytes.get(BATCH_WIRE_HEADER_BYTES..).unwrap_or(&[]);
        let (residual_hc, ple_emb) = decode_payload_pair(dtype, body, res_len, ple_len)?;
        Ok(Self {
            start_pos,
            batch_tokens,
            hc_dim,
            ple_dim,
            residual_hc,
            ple_emb,
        })
    }
}
