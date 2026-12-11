//! 64-byte aligned binary `.flmprefix` codec and zero-copy `MmapColdSpillView` for [`super::ColdSpillStore`] (`L180.F`).
//!
//! Eliminates `serde_json` and scalar byte loops from cold-spill persistence: every typed tensor
//! slice (`u32`, `half::bf16`, `f32`, `u8`) is written at a 64-byte aligned offset via
//! [`bytemuck::cast_slice`] and borrowed zero-copy on reload directly from the memory-mapped
//! `.flmprefix` payload with strict magic, version, alignment, and XXH3-64 checksum validation.

use std::{collections::HashMap, path::Path, sync::Arc};

use flm_model::modules::{kda::Fp8E4m3Anchor, mla::MlaKvLayout};

use crate::{
    RuntimeError,
    prefix_cache::io::MmapPrefixEntry,
    tiered_state::{WarmGqaLayer, WarmKdaLayer, WarmMlaLayer, WarmStatePayload},
};

/// 8-byte binary header magic identifying 64-byte aligned zero-copy cold-spill payloads (`v2`).
pub const COLD_SPILL_BINARY_MAGIC: [u8; 8] = *b"FLMB\x02\x00\x00\x00";

/// Byte alignment enforced on every header, directory, and typed tensor section (`64` bytes).
pub const COLD_SPILL_ALIGNMENT_BYTES: usize = 64;

const COLD_SPILL_FORMAT_VERSION: u32 = 2;
const FLAG_FORCE_CPU: u32 = 1;
const FP8_NONE_SENTINEL: u64 = u64::MAX;

const TAG_TOKEN_HISTORY: u32 = 1;
const TAG_LAST_LOGITS_BF16: u32 = 2;
const TAG_LAST_HIDDEN: u32 = 3;
const TAG_PREV_TOPK_FLAT: u32 = 4;
const TAG_PREDICTED_EXPERTS_FLAT: u32 = 5;
const TAG_PREDICTED_LOGIT_VEC: u32 = 6;
const TAG_KDA_META: u32 = 10;
const TAG_KDA_CONV_Q: u32 = 11;
const TAG_KDA_CONV_K: u32 = 12;
const TAG_KDA_CONV_V: u32 = 13;
const TAG_KDA_SSM_BF16: u32 = 14;
const TAG_KDA_FP8_DATA: u32 = 15;
const TAG_KDA_FP8_SCALES: u32 = 16;
const TAG_MLA_META: u32 = 20;
const TAG_MLA_PAGE: u32 = 21;
const TAG_MLA_REMAINDER: u32 = 22;
const TAG_GQA_META: u32 = 30;
const TAG_GQA_K: u32 = 31;
const TAG_GQA_V: u32 = 32;

/// Fixed 64-byte header at offset `0..64` of a `v2` cold-spill `.flmprefix` payload (`L180.F`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColdSpillBinaryHeader {
    /// Magic tag (`COLD_SPILL_BINARY_MAGIC`).
    pub magic: [u8; 8],
    /// Format version (`2`).
    pub version: u32,
    /// Bitflags (`FLAG_FORCE_CPU`).
    pub flags: u32,
    /// Session decode step.
    pub step: u64,
    /// Total model layers.
    pub total_layers: u64,
    /// Number of KDA layer blocks.
    pub num_kda_layers: u32,
    /// Number of MLA layer blocks.
    pub num_mla_layers: u32,
    /// Number of GQA layer blocks.
    pub num_gqa_layers: u32,
    /// Number of predicted logit entries.
    pub num_predicted_logits: u32,
    /// XXH3-64 checksum over `payload_bytes[64..]`.
    pub body_xxh3: u64,
    /// 64-byte aligned byte offset of [`ColdSpillDirectoryHeader`].
    pub directory_offset: u64,
}

const _: () = assert!(size_of::<ColdSpillBinaryHeader>() == COLD_SPILL_ALIGNMENT_BYTES);

/// Fixed 64-byte section directory header located at `header.directory_offset`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColdSpillDirectoryHeader {
    /// Number of [`ColdSpillSliceRecord`] entries immediately following this header.
    pub record_count: u64,
    /// Number of `prev_topk` outer slots encoded.
    pub prev_topk_slots: u64,
    /// Number of `predicted_experts` map entries encoded.
    pub predicted_experts_entries: u64,
    /// Reserved zero padding to 64 bytes.
    pub reserved: [u64; 5],
}

const _: () = assert!(size_of::<ColdSpillDirectoryHeader>() == COLD_SPILL_ALIGNMENT_BYTES);

/// Fixed 32-byte descriptor for one 64-byte aligned tensor or metadata record (`L180.F`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColdSpillSliceRecord {
    /// 64-byte aligned start offset inside `payload_bytes`.
    pub byte_offset: u64,
    /// Element count of the typed slice (or auxiliary geometry word for metadata records).
    pub elem_count: u64,
    /// Section tag (`TAG_*`).
    pub tag: u32,
    /// Auxiliary 32-bit field (layer index, precision code, or page count).
    pub aux_u32: u32,
    /// Auxiliary 64-bit field (secondary dimension or key).
    pub aux_u64: u64,
}

const _: () = assert!(size_of::<ColdSpillSliceRecord>() == 32);

const fn precision_to_code(p: flm_common::KvPrecision) -> u32 {
    match p {
        flm_common::KvPrecision::F32 => 0,
        flm_common::KvPrecision::Bf16 => 1,
        flm_common::KvPrecision::Fp8E4m3 => 2,
        flm_common::KvPrecision::WhtKv4 => 3,
    }
}

fn code_to_precision(code: u32, path: &Path) -> Result<flm_common::KvPrecision, RuntimeError> {
    match code {
        0 => Ok(flm_common::KvPrecision::F32),
        1 => Ok(flm_common::KvPrecision::Bf16),
        2 => Ok(flm_common::KvPrecision::Fp8E4m3),
        3 => Ok(flm_common::KvPrecision::WhtKv4),
        other => Err(RuntimeError::CorruptedPrefix(format!(
            "Invalid KvPrecision code {other} in {}",
            path.display()
        ))),
    }
}

fn pad_to_64(buf: &mut Vec<u8>) {
    let rem = buf.len() % COLD_SPILL_ALIGNMENT_BYTES;
    if rem != 0 {
        buf.resize(buf.len() + (COLD_SPILL_ALIGNMENT_BYTES - rem), 0);
    }
}

fn to_u64(val: usize) -> Result<u64, RuntimeError> {
    u64::try_from(val).map_err(|e| RuntimeError::Internal(format!("u64 conversion overflow: {e}")))
}

fn to_u32(val: usize) -> Result<u32, RuntimeError> {
    u32::try_from(val).map_err(|e| RuntimeError::Internal(format!("u32 conversion overflow: {e}")))
}

fn to_usize(val: u64, path: &Path) -> Result<usize, RuntimeError> {
    usize::try_from(val).map_err(|e| {
        RuntimeError::CorruptedPrefix(format!(
            "u64 offset/length {val} overflows usize in {}: {e}",
            path.display()
        ))
    })
}

fn append_pod_slice<T: bytemuck::NoUninit>(
    out: &mut Vec<u8>,
    records: &mut Vec<ColdSpillSliceRecord>,
    slice: &[T],
    tag: u32,
    aux_u32: u32,
    aux_u64: u64,
) -> Result<(), RuntimeError> {
    pad_to_64(out);
    let byte_offset = to_u64(out.len())?;
    let elem_count = to_u64(slice.len())?;
    let raw_bytes: &[u8] = bytemuck::cast_slice(slice);
    out.extend_from_slice(raw_bytes);
    records.push(ColdSpillSliceRecord {
        byte_offset,
        elem_count,
        tag,
        aux_u32,
        aux_u64,
    });
    Ok(())
}

/// Encode a [`WarmStatePayload`] into a 64-byte aligned zero-JSON binary buffer (`L180.F`).
pub(super) fn encode_aligned_warm_payload(
    payload: &WarmStatePayload,
) -> Result<Vec<u8>, RuntimeError> {
    let mut out = vec![0_u8; size_of::<ColdSpillBinaryHeader>()];
    let mut records = Vec::new();

    append_pod_slice(
        &mut out,
        &mut records,
        &payload.token_history,
        TAG_TOKEN_HISTORY,
        0,
        0,
    )?;
    let logits_u16: &[u16] = bytemuck::cast_slice(&payload.last_logits_bf16);
    append_pod_slice(
        &mut out,
        &mut records,
        logits_u16,
        TAG_LAST_LOGITS_BF16,
        0,
        0,
    )?;
    append_pod_slice(
        &mut out,
        &mut records,
        &payload.last_hidden,
        TAG_LAST_HIDDEN,
        0,
        0,
    )?;

    let topk_flat = payload.flatten_prev_topk()?;
    append_pod_slice(&mut out, &mut records, &topk_flat, TAG_PREV_TOPK_FLAT, 0, 0)?;

    let (pred_exp_entries, pred_exp_flat) = payload.flatten_predicted_experts()?;
    append_pod_slice(
        &mut out,
        &mut records,
        &pred_exp_flat,
        TAG_PREDICTED_EXPERTS_FLAT,
        0,
        0,
    )?;

    let mut pred_logit_keys: Vec<usize> = payload.predicted_logits.keys().copied().collect();
    pred_logit_keys.sort_unstable();
    for &key in &pred_logit_keys {
        let vals = payload
            .predicted_logits
            .get(&key)
            .map_or(&[][..], Vec::as_slice);
        append_pod_slice(
            &mut out,
            &mut records,
            vals,
            TAG_PREDICTED_LOGIT_VEC,
            0,
            to_u64(key)?,
        )?;
    }

    encode_layer_records(&mut out, &mut records, payload)?;

    pad_to_64(&mut out);
    let directory_offset = to_u64(out.len())?;
    let dir_header = ColdSpillDirectoryHeader {
        record_count: to_u64(records.len())?,
        prev_topk_slots: to_u64(payload.prev_topk.len())?,
        predicted_experts_entries: to_u64(pred_exp_entries)?,
        reserved: [0_u64; 5],
    };
    out.extend_from_slice(bytemuck::bytes_of(&dir_header));
    out.extend_from_slice(bytemuck::cast_slice(&records));
    pad_to_64(&mut out);

    let body_slice = out.get(size_of::<ColdSpillBinaryHeader>()..).unwrap_or(&[]);
    let body_xxh3 = xxhash_rust::xxh3::xxh3_64(body_slice);
    let header = ColdSpillBinaryHeader {
        magic: COLD_SPILL_BINARY_MAGIC,
        version: COLD_SPILL_FORMAT_VERSION,
        flags: if payload.force_cpu { FLAG_FORCE_CPU } else { 0 },
        step: to_u64(payload.step)?,
        total_layers: to_u64(payload.total_layers)?,
        num_kda_layers: to_u32(payload.kda_layers.len())?,
        num_mla_layers: to_u32(payload.mla_layers.len())?,
        num_gqa_layers: to_u32(payload.gqa_layers.len())?,
        num_predicted_logits: to_u32(pred_logit_keys.len())?,
        body_xxh3,
        directory_offset,
    };
    if let Some(hdr_dst) = out.get_mut(..size_of::<ColdSpillBinaryHeader>()) {
        hdr_dst.copy_from_slice(bytemuck::bytes_of(&header));
    }
    Ok(out)
}

fn encode_layer_records(
    out: &mut Vec<u8>,
    records: &mut Vec<ColdSpillSliceRecord>,
    payload: &WarmStatePayload,
) -> Result<(), RuntimeError> {
    for kda in &payload.kda_layers {
        let layer_u32 = to_u32(kda.layer_idx)?;
        let (fp8_meta_a, fp8_meta_b) = match &kda.fp8_anchor {
            Some(anc) => {
                let packed_lh = (to_u64(anc.num_layers)? << 32) | to_u64(anc.num_heads)?;
                (packed_lh, to_u64(anc.head_dim)?)
            }
            None => (FP8_NONE_SENTINEL, 0),
        };
        records.push(ColdSpillSliceRecord {
            byte_offset: 0,
            elem_count: fp8_meta_a,
            tag: TAG_KDA_META,
            aux_u32: layer_u32,
            aux_u64: fp8_meta_b,
        });
        append_pod_slice(out, records, &kda.conv_q, TAG_KDA_CONV_Q, layer_u32, 0)?;
        append_pod_slice(out, records, &kda.conv_k, TAG_KDA_CONV_K, layer_u32, 0)?;
        append_pod_slice(out, records, &kda.conv_v, TAG_KDA_CONV_V, layer_u32, 0)?;
        let ssm_u16: &[u16] = bytemuck::cast_slice(&kda.ssm);
        append_pod_slice(out, records, ssm_u16, TAG_KDA_SSM_BF16, layer_u32, 0)?;
        if let Some(anc) = &kda.fp8_anchor {
            append_pod_slice(out, records, &anc.fp8_data, TAG_KDA_FP8_DATA, layer_u32, 0)?;
            append_pod_slice(
                out,
                records,
                &anc.head_scales,
                TAG_KDA_FP8_SCALES,
                layer_u32,
                0,
            )?;
        }
    }

    for mla in &payload.mla_layers {
        let layer_u32 = to_u32(mla.layer_idx)?;
        let packed_dims = (to_u64(mla.dims.latent)? << 32) | to_u64(mla.dims.rope)?;
        let packed_meta =
            (u64::from(precision_to_code(mla.precision)) << 32) | to_u64(mla.pages.len())?;
        records.push(ColdSpillSliceRecord {
            byte_offset: 0,
            elem_count: packed_dims,
            tag: TAG_MLA_META,
            aux_u32: layer_u32,
            aux_u64: packed_meta,
        });
        for page in &mla.pages {
            append_pod_slice(out, records, page, TAG_MLA_PAGE, layer_u32, 0)?;
        }
        append_pod_slice(
            out,
            records,
            &mla.remainder,
            TAG_MLA_REMAINDER,
            layer_u32,
            0,
        )?;
    }

    for gqa in &payload.gqa_layers {
        let layer_u32 = to_u32(gqa.layer_idx)?;
        let packed_geom = (to_u64(gqa.kv_heads)? << 32) | to_u64(gqa.head_dim)?;
        let packed_seq = (to_u64(gqa.len)? << 32) | to_u64(gqa.max_seq_len)?;
        records.push(ColdSpillSliceRecord {
            byte_offset: u64::from(precision_to_code(gqa.precision)),
            elem_count: packed_geom,
            tag: TAG_GQA_META,
            aux_u32: layer_u32,
            aux_u64: packed_seq,
        });
        append_pod_slice(out, records, &gqa.k, TAG_GQA_K, layer_u32, 0)?;
        append_pod_slice(out, records, &gqa.v, TAG_GQA_V, layer_u32, 0)?;
    }
    Ok(())
}

/// Zero-copy borrowed FP8 anchor slice view `(num_layers, num_heads, head_dim, fp8_data, head_scales)`.
pub type ZeroCopyFp8AnchorView<'a> = (usize, usize, usize, &'a [u8], &'a [f32]);

/// Zero-copy borrowed KDA layer slice view inside an [`MmapColdSpillView`] (`L180.F`).
#[derive(Debug, Clone, Copy)]
pub struct ZeroCopyKdaLayerView<'a> {
    /// Model layer index.
    pub layer_idx: usize,
    /// Borrowed `conv_q` `f32` slice.
    pub conv_q: &'a [f32],
    /// Borrowed `conv_k` `f32` slice.
    pub conv_k: &'a [f32],
    /// Borrowed `conv_v` `f32` slice.
    pub conv_v: &'a [f32],
    /// Borrowed `bf16` recurrent state slice.
    pub ssm: &'a [half::bf16],
    /// Optional borrowed `(num_layers, num_heads, head_dim, fp8_data, head_scales)` tuple.
    pub fp8_anchor: Option<ZeroCopyFp8AnchorView<'a>>,
}

type DecodedWarmLayers = (Vec<WarmKdaLayer>, Vec<WarmMlaLayer>, Vec<WarmGqaLayer>);

/// Borrowed 64-byte aligned cold-spill / warm-payload view over `bytes` (`L180.F`, `L181.A`).
struct AlignedWarmPayloadView<'a> {
    bytes: &'a [u8],
    path: &'a Path,
    header: ColdSpillBinaryHeader,
    dir_header: ColdSpillDirectoryHeader,
    records_offset: usize,
    record_count: usize,
}

impl<'a> AlignedWarmPayloadView<'a> {
    fn parse(bytes: &'a [u8], path: &'a Path) -> Result<Self, RuntimeError> {
        let hdr_bytes = bytes
            .get(..size_of::<ColdSpillBinaryHeader>())
            .ok_or_else(|| {
                RuntimeError::CorruptedPrefix(format!(
                    "Cold spill payload shorter than 64-byte header in {}",
                    path.display()
                ))
            })?;
        let header =
            *bytemuck::try_from_bytes::<ColdSpillBinaryHeader>(hdr_bytes).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "Unaligned ColdSpillBinaryHeader in {}: {e}",
                    path.display()
                ))
            })?;
        if header.magic != COLD_SPILL_BINARY_MAGIC {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Invalid cold-spill magic {:?} in {}",
                header.magic,
                path.display()
            )));
        }
        if header.version != COLD_SPILL_FORMAT_VERSION {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Unsupported cold-spill format version {} in {}",
                header.version,
                path.display()
            )));
        }
        let body = bytes
            .get(size_of::<ColdSpillBinaryHeader>()..)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Missing cold-spill body".to_owned()))?;
        let actual_xxh3 = xxhash_rust::xxh3::xxh3_64(body);
        if actual_xxh3 != header.body_xxh3 {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Cold-spill body_xxh3 mismatch in {}: expected {:016x}, got {actual_xxh3:016x}",
                path.display(),
                header.body_xxh3
            )));
        }
        let dir_off = to_usize(header.directory_offset, path)?;
        if !dir_off.is_multiple_of(COLD_SPILL_ALIGNMENT_BYTES) {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Unaligned directory_offset {dir_off} in {}",
                path.display()
            )));
        }
        let dir_end = dir_off
            .checked_add(size_of::<ColdSpillDirectoryHeader>())
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Directory header overflow".to_owned()))?;
        let dir_slice = bytes.get(dir_off..dir_end).ok_or_else(|| {
            RuntimeError::CorruptedPrefix(format!(
                "Truncated directory header in {}",
                path.display()
            ))
        })?;
        let dir_header =
            *bytemuck::try_from_bytes::<ColdSpillDirectoryHeader>(dir_slice).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "Unaligned ColdSpillDirectoryHeader in {}: {e}",
                    path.display()
                ))
            })?;
        let record_count = to_usize(dir_header.record_count, path)?;
        let records_bytes_len = record_count
            .checked_mul(size_of::<ColdSpillSliceRecord>())
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Records byte len overflow".to_owned()))?;
        let records_end = dir_end
            .checked_add(records_bytes_len)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Records end overflow".to_owned()))?;
        let padded_end = records_end.next_multiple_of(COLD_SPILL_ALIGNMENT_BYTES);
        if padded_end != bytes.len() {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Cold-spill trailing or truncated directory records ({padded_end} != {}) in {}",
                bytes.len(),
                path.display()
            )));
        }
        Ok(Self {
            bytes,
            path,
            header,
            dir_header,
            records_offset: dir_end,
            record_count,
        })
    }

    fn records(&self) -> Result<&'a [ColdSpillSliceRecord], RuntimeError> {
        let end = self.records_offset + self.record_count * size_of::<ColdSpillSliceRecord>();
        let raw = self.bytes.get(self.records_offset..end).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Directory records slice out of bounds".to_owned())
        })?;
        bytemuck::try_cast_slice(raw)
            .map_err(|e| RuntimeError::CorruptedPrefix(format!("Unaligned directory records: {e}")))
    }

    fn slice_pod<T: bytemuck::AnyBitPattern>(
        &self,
        rec: &ColdSpillSliceRecord,
        expected_tag: u32,
    ) -> Result<&'a [T], RuntimeError> {
        if rec.tag != expected_tag {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Expected record tag {expected_tag}, got {} in {}",
                rec.tag,
                self.path.display()
            )));
        }
        let off = to_usize(rec.byte_offset, self.path)?;
        if !off.is_multiple_of(COLD_SPILL_ALIGNMENT_BYTES) {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Section tag {expected_tag} at offset {off} violates 64-byte alignment in {}",
                self.path.display()
            )));
        }
        let count = to_usize(rec.elem_count, self.path)?;
        if count == 0 {
            return Ok(&[]);
        }
        let byte_len = count.checked_mul(size_of::<T>()).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Typed slice byte length overflow".to_owned())
        })?;
        let end = off.checked_add(byte_len).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Typed slice end offset overflow".to_owned())
        })?;
        let raw = self.bytes.get(off..end).ok_or_else(|| {
            RuntimeError::CorruptedPrefix(format!(
                "Truncated typed slice (tag {expected_tag}) in {}",
                self.path.display()
            ))
        })?;
        bytemuck::try_cast_slice(raw).map_err(|e| {
            RuntimeError::CorruptedPrefix(format!(
                "Unaligned typed slice (tag {expected_tag}) in {}: {e}",
                self.path.display()
            ))
        })
    }

    fn slice_bf16(
        &self,
        rec: &ColdSpillSliceRecord,
        expected_tag: u32,
    ) -> Result<&'a [half::bf16], RuntimeError> {
        let u16_slice: &'a [u16] = self.slice_pod(rec, expected_tag)?;
        bytemuck::try_cast_slice(u16_slice)
            .map_err(|e| RuntimeError::CorruptedPrefix(format!("bf16 slice cast error: {e}")))
    }

    fn find_nth_meta_cursor(
        &self,
        recs: &'a [ColdSpillSliceRecord],
        meta_tag: u32,
        target_idx: usize,
        label: &str,
    ) -> Result<(usize, &'a ColdSpillSliceRecord), RuntimeError> {
        let mut seen = 0usize;
        let mut cursor = 0usize;
        while let Some(rec) = recs.get(cursor) {
            if rec.tag == meta_tag {
                if seen == target_idx {
                    return Ok((cursor, rec));
                }
                seen += 1;
                let step = match meta_tag {
                    TAG_MLA_META => 2 + to_usize(rec.aux_u64 & 0xFFFF_FFFF, self.path)?,
                    TAG_KDA_META => {
                        if rec.elem_count == FP8_NONE_SENTINEL {
                            5
                        } else {
                            7
                        }
                    }
                    _ => 3,
                };
                cursor += step;
                continue;
            }
            cursor += 1;
        }
        Err(RuntimeError::CorruptedPrefix(format!(
            "{label} entry {target_idx} not found"
        )))
    }

    fn record_at<'r>(
        recs: &'r [ColdSpillSliceRecord],
        idx: usize,
        msg: &'static str,
    ) -> Result<&'r ColdSpillSliceRecord, RuntimeError> {
        recs.get(idx)
            .ok_or_else(|| RuntimeError::CorruptedPrefix(msg.to_owned()))
    }

    fn token_history(&self) -> Result<&'a [u32], RuntimeError> {
        let recs = self.records()?;
        self.slice_pod(
            Self::record_at(recs, 0, "Missing token_history")?,
            TAG_TOKEN_HISTORY,
        )
    }

    fn last_logits_bf16(&self) -> Result<&'a [half::bf16], RuntimeError> {
        let recs = self.records()?;
        self.slice_bf16(
            Self::record_at(recs, 1, "Missing last_logits_bf16")?,
            TAG_LAST_LOGITS_BF16,
        )
    }

    fn last_hidden(&self) -> Result<&'a [f32], RuntimeError> {
        let recs = self.records()?;
        self.slice_pod(
            Self::record_at(recs, 2, "Missing last_hidden")?,
            TAG_LAST_HIDDEN,
        )
    }

    fn mla_page_slice(
        &self,
        mla_entry_idx: usize,
        page_idx: usize,
    ) -> Result<&'a [f32], RuntimeError> {
        let recs = self.records()?;
        let (cursor, meta) = self.find_nth_meta_cursor(recs, TAG_MLA_META, mla_entry_idx, "MLA")?;
        let page_count = to_usize(meta.aux_u64 & 0xFFFF_FFFF, self.path)?;
        if page_idx >= page_count {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "MLA page index {page_idx} >= {page_count}"
            )));
        }
        let page_rec = Self::record_at(recs, cursor + 1 + page_idx, "Missing MLA page record")?;
        self.slice_pod(page_rec, TAG_MLA_PAGE)
    }

    fn kda_layer_view(
        &self,
        kda_entry_idx: usize,
    ) -> Result<ZeroCopyKdaLayerView<'a>, RuntimeError> {
        let recs = self.records()?;
        let (cursor, _) = self.find_nth_meta_cursor(recs, TAG_KDA_META, kda_entry_idx, "KDA")?;
        Ok(self.decode_kda_view_at(recs, cursor)?.0)
    }

    fn gqa_kv_slices(&self, gqa_entry_idx: usize) -> Result<(&'a [f32], &'a [f32]), RuntimeError> {
        let recs = self.records()?;
        let (cursor, _) = self.find_nth_meta_cursor(recs, TAG_GQA_META, gqa_entry_idx, "GQA")?;
        let keys = self.slice_pod(
            Self::record_at(recs, cursor + 1, "Missing GQA K")?,
            TAG_GQA_K,
        )?;
        let vals = self.slice_pod(
            Self::record_at(recs, cursor + 2, "Missing GQA V")?,
            TAG_GQA_V,
        )?;
        Ok((keys, vals))
    }

    fn decode_kda_view_at(
        &self,
        recs: &[ColdSpillSliceRecord],
        cursor: usize,
    ) -> Result<(ZeroCopyKdaLayerView<'a>, usize), RuntimeError> {
        let meta = Self::record_at(recs, cursor, "Truncated KDA metadata record")?;
        let cq = self.slice_pod(
            Self::record_at(recs, cursor + 1, "Missing conv_q")?,
            TAG_KDA_CONV_Q,
        )?;
        let ck = self.slice_pod(
            Self::record_at(recs, cursor + 2, "Missing conv_k")?,
            TAG_KDA_CONV_K,
        )?;
        let cv = self.slice_pod(
            Self::record_at(recs, cursor + 3, "Missing conv_v")?,
            TAG_KDA_CONV_V,
        )?;
        let ssm = self.slice_bf16(
            Self::record_at(recs, cursor + 4, "Missing KDA ssm")?,
            TAG_KDA_SSM_BF16,
        )?;
        let (fp8_anchor, consumed) = if meta.elem_count == FP8_NONE_SENTINEL {
            (None, 5)
        } else {
            let nl = to_usize(meta.elem_count >> 32, self.path)?;
            let nh = to_usize(meta.elem_count & 0xFFFF_FFFF, self.path)?;
            let hd = to_usize(meta.aux_u64, self.path)?;
            let fp8_data = self.slice_pod(
                Self::record_at(recs, cursor + 5, "Missing fp8_data")?,
                TAG_KDA_FP8_DATA,
            )?;
            let scales = self.slice_pod(
                Self::record_at(recs, cursor + 6, "Missing fp8 head_scales")?,
                TAG_KDA_FP8_SCALES,
            )?;
            (Some((nl, nh, hd, fp8_data, scales)), 7)
        };
        Ok((
            ZeroCopyKdaLayerView {
                layer_idx: meta.aux_u32 as usize,
                conv_q: cq,
                conv_k: ck,
                conv_v: cv,
                ssm,
                fp8_anchor,
            },
            cursor + consumed,
        ))
    }

    fn to_warm_payload(&self) -> Result<WarmStatePayload, RuntimeError> {
        let recs = self.records()?;
        let topk_rec = recs
            .get(3)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("Missing prev_topk record".to_owned()))?;
        let exp_rec = recs.get(4).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Missing predicted_experts record".to_owned())
        })?;
        let token_history = self.token_history()?.to_vec();
        let last_logits_bf16 = self.last_logits_bf16()?.to_vec();
        let last_hidden = self.last_hidden()?.to_vec();
        let topk_flat: &[u64] = self.slice_pod(topk_rec, TAG_PREV_TOPK_FLAT)?;
        let prev_topk = WarmStatePayload::unflatten_prev_topk(
            topk_flat,
            to_usize(self.dir_header.prev_topk_slots, self.path)?,
            self.path,
        )?;
        let exp_flat: &[u64] = self.slice_pod(exp_rec, TAG_PREDICTED_EXPERTS_FLAT)?;
        let predicted_experts = WarmStatePayload::unflatten_predicted_experts(
            exp_flat,
            to_usize(self.dir_header.predicted_experts_entries, self.path)?,
            self.path,
        )?;

        let mut cursor = 5usize;
        let num_pred_logits = self.header.num_predicted_logits as usize;
        let mut predicted_logits = HashMap::with_capacity(num_pred_logits);
        for _ in 0..num_pred_logits {
            let rec = recs.get(cursor).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated predicted_logits record".to_owned())
            })?;
            let key = to_usize(rec.aux_u64, self.path)?;
            let vals: &[f32] = self.slice_pod(rec, TAG_PREDICTED_LOGIT_VEC)?;
            predicted_logits.insert(key, vals.to_vec());
            cursor += 1;
        }

        let (kda_layers, mla_layers, gqa_layers) = self.decode_owned_layers(recs, cursor)?;

        Ok(WarmStatePayload {
            step: to_usize(self.header.step, self.path)?,
            token_history,
            total_layers: to_usize(self.header.total_layers, self.path)?,
            kda_layers,
            mla_layers,
            gqa_layers,
            prev_topk,
            last_logits_bf16,
            predicted_experts,
            predicted_logits,
            last_hidden,
            force_cpu: (self.header.flags & FLAG_FORCE_CPU) != 0,
        })
    }

    fn decode_owned_layers(
        &self,
        recs: &[ColdSpillSliceRecord],
        mut cursor: usize,
    ) -> Result<DecodedWarmLayers, RuntimeError> {
        let mut kda_layers = Vec::with_capacity(self.header.num_kda_layers as usize);
        for _ in 0..self.header.num_kda_layers {
            let (view, next_cursor) = self.decode_kda_view_at(recs, cursor)?;
            cursor = next_cursor;
            let fp8_anchor = view
                .fp8_anchor
                .map(|(nl, nh, hd, data, scales)| Fp8E4m3Anchor {
                    num_layers: nl,
                    num_heads: nh,
                    head_dim: hd,
                    fp8_data: data.to_vec(),
                    head_scales: scales.to_vec(),
                });
            kda_layers.push(WarmKdaLayer {
                layer_idx: view.layer_idx,
                conv_q: view.conv_q.to_vec(),
                conv_k: view.conv_k.to_vec(),
                conv_v: view.conv_v.to_vec(),
                ssm: view.ssm.to_vec(),
                fp8_anchor,
            });
        }

        let mut mla_layers = Vec::with_capacity(self.header.num_mla_layers as usize);
        for _ in 0..self.header.num_mla_layers {
            let meta = recs.get(cursor).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated MLA metadata record".to_owned())
            })?;
            if meta.tag != TAG_MLA_META {
                return Err(RuntimeError::CorruptedPrefix(
                    "Expected TAG_MLA_META".to_owned(),
                ));
            }
            let latent = to_usize(meta.elem_count >> 32, self.path)?;
            let rope = to_usize(meta.elem_count & 0xFFFF_FFFF, self.path)?;
            let prec_code = u32::try_from(meta.aux_u64 >> 32).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "Invalid MLA KvPrecision code in {}: {e}",
                    self.path.display()
                ))
            })?;
            let precision = code_to_precision(prec_code, self.path)?;
            let page_count = to_usize(meta.aux_u64 & 0xFFFF_FFFF, self.path)?;
            cursor += 1;
            let mut pages = Vec::with_capacity(page_count);
            for _ in 0..page_count {
                let page_rec = recs.get(cursor).ok_or_else(|| {
                    RuntimeError::CorruptedPrefix("Truncated MLA page record".to_owned())
                })?;
                let page_slice: &[f32] = self.slice_pod(page_rec, TAG_MLA_PAGE)?;
                pages.push(Arc::from(page_slice.to_vec().into_boxed_slice()));
                cursor += 1;
            }
            let rem_rec = recs.get(cursor).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated MLA remainder record".to_owned())
            })?;
            let rem_slice: &[f32] = self.slice_pod(rem_rec, TAG_MLA_REMAINDER)?;
            cursor += 1;
            mla_layers.push(WarmMlaLayer {
                layer_idx: meta.aux_u32 as usize,
                pages,
                remainder: rem_slice.to_vec(),
                dims: MlaKvLayout { latent, rope },
                precision,
            });
        }

        let mut gqa_layers = Vec::with_capacity(self.header.num_gqa_layers as usize);
        for gqa_entry_idx in 0..(self.header.num_gqa_layers as usize) {
            let meta = recs.get(cursor).ok_or_else(|| {
                RuntimeError::CorruptedPrefix("Truncated GQA metadata record".to_owned())
            })?;
            if meta.tag != TAG_GQA_META {
                return Err(RuntimeError::CorruptedPrefix(
                    "Expected TAG_GQA_META".to_owned(),
                ));
            }
            let prec_code = u32::try_from(meta.byte_offset).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!(
                    "Invalid GQA KvPrecision code in {}: {e}",
                    self.path.display()
                ))
            })?;
            let precision = code_to_precision(prec_code, self.path)?;
            let kv_heads = to_usize(meta.elem_count >> 32, self.path)?;
            let head_dim = to_usize(meta.elem_count & 0xFFFF_FFFF, self.path)?;
            let len = to_usize(meta.aux_u64 >> 32, self.path)?;
            let max_seq_len = to_usize(meta.aux_u64 & 0xFFFF_FFFF, self.path)?;
            let (k_slice, v_slice) = self.gqa_kv_slices(gqa_entry_idx)?;
            if precision == flm_common::KvPrecision::WhtKv4 {
                let words_per_tok = precision.words_for_elements(kv_heads.saturating_mul(head_dim));
                if k_slice.len() != v_slice.len()
                    || (words_per_tok > 0 && !k_slice.len().is_multiple_of(words_per_tok))
                {
                    return Err(RuntimeError::CorruptedPrefix(format!(
                        "Invalid WHT-KV4 GQA slice lengths (k={}, v={}, words_per_tok={words_per_tok}) in {}",
                        k_slice.len(),
                        v_slice.len(),
                        self.path.display()
                    )));
                }
            }
            cursor += 3;
            gqa_layers.push(WarmGqaLayer {
                layer_idx: meta.aux_u32 as usize,
                kv_heads,
                head_dim,
                len,
                k: k_slice.to_vec(),
                v: v_slice.to_vec(),
                max_seq_len,
                precision,
            });
        }

        if cursor != recs.len() {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Trailing unread cold-spill records ({cursor} != {}) in {}",
                recs.len(),
                self.path.display()
            )));
        }
        Ok((kda_layers, mla_layers, gqa_layers))
    }
}

/// Decode an owned [`WarmStatePayload`] from a 64-byte aligned binary buffer (`COLD_SPILL_BINARY_MAGIC`),
/// failing loudly with [`RuntimeError::CorruptedPrefix`] on invalid magic, version, checksum, or truncation (`L181.A`).
pub(super) fn decode_aligned_warm_payload(bytes: &[u8]) -> Result<WarmStatePayload, RuntimeError> {
    const IN_MEMORY_LABEL: &str = "<warm_payload>";
    if bytes.is_empty() || !bytes.len().is_multiple_of(COLD_SPILL_ALIGNMENT_BYTES) {
        return Err(RuntimeError::CorruptedPrefix(format!(
            "Invalid WarmStatePayload binary length {} (must be non-empty multiple of {COLD_SPILL_ALIGNMENT_BYTES})",
            bytes.len()
        )));
    }
    let label = Path::new(IN_MEMORY_LABEL);
    if bytes.as_ptr().addr().is_multiple_of(align_of::<u64>()) {
        return AlignedWarmPayloadView::parse(bytes, label)?.to_warm_payload();
    }
    let mut aligned_words = vec![0_u64; bytes.len().div_ceil(size_of::<u64>())];
    let aligned_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_words);
    if let Some(dst) = aligned_bytes.get_mut(..bytes.len()) {
        dst.copy_from_slice(bytes);
    }
    let slice = aligned_bytes.get(..bytes.len()).ok_or_else(|| {
        RuntimeError::CorruptedPrefix("Failed slicing aligned WarmStatePayload buffer".to_owned())
    })?;
    AlignedWarmPayloadView::parse(slice, label)?.to_warm_payload()
}

/// Memory-mapped zero-copy cold-spill view backed by `memmap2` via [`MmapPrefixEntry`] (`L180.F`).
#[derive(Debug)]
pub struct MmapColdSpillView {
    entry: MmapPrefixEntry,
    path: std::path::PathBuf,
    header: ColdSpillBinaryHeader,
    dir_header: ColdSpillDirectoryHeader,
    records_offset: usize,
    record_count: usize,
}

impl MmapColdSpillView {
    pub(super) fn open(entry: MmapPrefixEntry, path: &Path) -> Result<Self, RuntimeError> {
        let parsed = AlignedWarmPayloadView::parse(entry.payload_bytes()?, path)?;
        let (header, dir_header, records_offset, record_count) = (
            parsed.header,
            parsed.dir_header,
            parsed.records_offset,
            parsed.record_count,
        );
        Ok(Self {
            entry,
            path: path.to_path_buf(),
            header,
            dir_header,
            records_offset,
            record_count,
        })
    }

    fn as_view(&self) -> Result<AlignedWarmPayloadView<'_>, RuntimeError> {
        Ok(AlignedWarmPayloadView {
            bytes: self.entry.payload_bytes()?,
            path: &self.path,
            header: self.header,
            dir_header: self.dir_header,
            records_offset: self.records_offset,
            record_count: self.record_count,
        })
    }

    /// Validated 64-byte file header.
    #[must_use]
    pub const fn header(&self) -> &ColdSpillBinaryHeader {
        &self.header
    }

    /// Address range `[start..end)` of the memory-mapped `.flmprefix` payload region.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the underlying `.flmprefix` payload slice is invalid.
    pub fn payload_addr_range(&self) -> Result<std::ops::Range<usize>, RuntimeError> {
        let bytes = self.entry.payload_bytes()?;
        let start = bytes.as_ptr().addr();
        Ok(start..start.saturating_add(bytes.len()))
    }

    /// Zero-copy borrowed `token_history` slice directly from the memory-mapped `.flmprefix` file.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if the record is missing, truncated, or unaligned.
    pub fn token_history(&self) -> Result<&[u32], RuntimeError> {
        self.as_view()?.token_history()
    }

    /// Zero-copy borrowed `last_logits_bf16` slice directly from the memory-mapped `.flmprefix` file.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if the record is missing, truncated, or unaligned.
    pub fn last_logits_bf16(&self) -> Result<&[half::bf16], RuntimeError> {
        self.as_view()?.last_logits_bf16()
    }

    /// Zero-copy borrowed `last_hidden` slice directly from the memory-mapped `.flmprefix` file.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if the record is missing, truncated, or unaligned.
    pub fn last_hidden(&self) -> Result<&[f32], RuntimeError> {
        self.as_view()?.last_hidden()
    }

    /// Zero-copy borrowed MLA page slice (`&[f32]`) for `(mla_entry_idx, page_idx)`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if indices are out of bounds or slice alignment fails.
    pub fn mla_page_slice(
        &self,
        mla_entry_idx: usize,
        page_idx: usize,
    ) -> Result<&[f32], RuntimeError> {
        self.as_view()?.mla_page_slice(mla_entry_idx, page_idx)
    }

    /// Zero-copy borrowed KDA layer view for `kda_entry_idx`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if `kda_entry_idx` is missing or records are truncated.
    pub fn kda_layer_view(
        &self,
        kda_entry_idx: usize,
    ) -> Result<ZeroCopyKdaLayerView<'_>, RuntimeError> {
        self.as_view()?.kda_layer_view(kda_entry_idx)
    }

    /// Zero-copy borrowed `(k, v)` `f32` slices for `gqa_entry_idx` directly from the memory-mapped `.flmprefix` file.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if `gqa_entry_idx` is missing or records are truncated.
    pub fn gqa_kv_slices(&self, gqa_entry_idx: usize) -> Result<(&[f32], &[f32]), RuntimeError> {
        self.as_view()?.gqa_kv_slices(gqa_entry_idx)
    }

    /// Reconstruct an owned [`WarmStatePayload`] from the validated zero-copy slices.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if any section record is truncated or invalid.
    pub fn to_warm_payload(&self) -> Result<WarmStatePayload, RuntimeError> {
        self.as_view()?.to_warm_payload()
    }
}
