//! GGUF v3 in-memory image builder and `Q2_0` mainline vs legacy group-128 size validation.

use flm_common::{Error, Result};

use super::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMetadataValue, GgufTensorType,
    GgufWireHeader, PQ2_0_BLOCK_BYTES, PQ2_0_BLOCK_ELEMS, PQ2_0_BLOCK_SHIFT,
};

/// Validates a `Q2_0` (type `42`) byte length against mainline group-64 sizing (`18 B / 64 elems`).
///
/// Explicitly rejects deprecated legacy group-128 type-42 payloads (`34 B / 128 elems`).
///
/// # Errors
/// Returns [`Error::Tensor`] if `numel` is not divisible by `64` or `actual_bytes` mismatches.
pub fn validate_q2_0_tensor_byte_len(numel: usize, actual_bytes: usize) -> Result<()> {
    let expected = GgufTensorType::Q2_0.byte_len_for_numel(numel)?;
    if actual_bytes == expected {
        return Ok(());
    }
    let legacy_group128 = numel
        .is_multiple_of(PQ2_0_BLOCK_ELEMS)
        .then(|| (numel >> PQ2_0_BLOCK_SHIFT) * PQ2_0_BLOCK_BYTES);
    if legacy_group128 == Some(actual_bytes) {
        return Err(Error::Tensor(format!(
            "GGUF Q2_0 (type 42) tensor with {numel} elems has deprecated legacy group-128 byte length {actual_bytes} B (expected {expected} B for mainline group-64 Q2_0; re-tag group-128 as PQ2_0 type 142)"
        )));
    }
    Err(Error::Tensor(format!(
        "GGUF Q2_0 (type 42) tensor byte length {actual_bytes} B != expected {expected} B for {numel} elems"
    )))
}

pub(crate) fn push_gguf_str(buf: &mut Vec<u8>, s: &str) -> Result<()> {
    let len_u64 = u64::try_from(s.len())
        .map_err(|e| Error::Tensor(format!("string length overflow: {e}")))?;
    buf.extend_from_slice(&len_u64.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Build a canonical GGUF v3 binary image in memory from metadata and tensor payloads (`L115.C.2`).
///
/// # Errors
/// Returns [`Error::Tensor`] if any tensor payload length mismatches its declared type and shape.
pub fn build_gguf_v3_bytes(
    metadata: &[(&str, GgufMetadataValue)],
    tensors: &[(&str, &[u64], GgufTensorType, &[u8])],
    alignment: usize,
) -> Result<Vec<u8>> {
    let eff_align = alignment.max(GGUF_DEFAULT_ALIGNMENT);
    let mut buf = Vec::new();
    let tensor_count_u64 =
        u64::try_from(tensors.len()).map_err(|e| Error::Tensor(format!("tensor_count: {e}")))?;
    let meta_count_u64 =
        u64::try_from(metadata.len()).map_err(|e| Error::Tensor(format!("kv_count: {e}")))?;
    let wire_header = GgufWireHeader {
        magic: *GGUF_MAGIC,
        version_le: GGUF_VERSION_V3.to_le(),
        tensor_count_le: tensor_count_u64.to_le(),
        metadata_kv_count_le: meta_count_u64.to_le(),
    };
    buf.extend_from_slice(bytemuck::bytes_of(&wire_header));

    for (k, v) in metadata {
        crate::writer::gguf::write_metadata_entry(&mut buf, k, v)?;
    }

    let mut rel_offset = 0usize;
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    for &(name, dims, gtype, payload) in tensors {
        let mut numel = 1usize;
        for &d in dims {
            let d_usize =
                usize::try_from(d).map_err(|e| Error::Tensor(format!("GGUF dim overflow: {e}")))?;
            numel = numel.saturating_mul(d_usize);
        }
        let expected_bytes = gtype.byte_len_for_numel(numel)?;
        if payload.len() != expected_bytes {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' payload length {} != expected {expected_bytes}",
                payload.len()
            )));
        }
        rel_offset = rel_offset.next_multiple_of(eff_align);
        rel_offsets.push(rel_offset);
        push_gguf_str(&mut buf, name)?;
        let dims_len_u32 = u32::try_from(dims.len())
            .map_err(|e| Error::Tensor(format!("GGUF dims rank overflow: {e}")))?;
        buf.extend_from_slice(&dims_len_u32.to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&gtype.to_u32().to_le_bytes());
        let rel_off_u64 =
            u64::try_from(rel_offset).map_err(|e| Error::Tensor(format!("rel_offset: {e}")))?;
        buf.extend_from_slice(&rel_off_u64.to_le_bytes());
        rel_offset += payload.len();
    }

    let data_start = buf.len().next_multiple_of(eff_align);
    buf.resize(data_start, 0);
    for ((_, _, _, payload), &off) in tensors.iter().zip(rel_offsets.iter()) {
        let target_pos = data_start + off;
        if buf.len() < target_pos {
            buf.resize(target_pos, 0);
        }
        buf.extend_from_slice(payload);
    }
    Ok(buf)
}
