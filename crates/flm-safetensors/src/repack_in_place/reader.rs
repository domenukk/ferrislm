//! File I/O, 2-slot ping-pong WAL recovery journal, and reader re-exports for `repack_in_place` (`L103.A.1`).

use std::{
    fs::{self, File},
    io::Read,
    path::Path,
};

use flm_common::{Error, Result};
use sha2::{Digest, Sha256};

use super::{HEADER_PAD_BYTE, REPACK_WAL_MAGIC, WAL_HEADER_BYTES};
use crate::header::Header;
pub use crate::repack_readers::{PackedBundleDirectReader, ResidentScaleVectoredReader};

pub(super) const WAL_PHASE_CYCLE: u8 = 0;
pub(super) const WAL_PHASE_RELOCATE: u8 = 1;
pub(super) const WAL_PHASE_HEADER: u8 = 2;

const WAL_PREFIX_BYTES: usize = 88;
const SHA256_READ_BUF_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub(super) struct WalRecord {
    pub(super) seq: u64,
    pub(super) slot_stride: u64,
    pub(super) max_wal_bytes: u64,
    pub(super) max_chunk: u64,
    pub(super) phase: u8,
    pub(super) layer_idx: u32,
    pub(super) cycle_idx: u32,
    pub(super) step_idx: u32,
    pub(super) dst_block_idx: u32,
    pub(super) unit_bytes: u32,
    pub(super) relocate_dst_offset: u64,
    pub(super) packed_payload_base: u64,
    pub(super) packed_total_bytes: u64,
    pub(super) leader_block: Vec<u8>,
    pub(super) payload_block: Vec<u8>,
}

fn compute_wal_checksum(header_prefix: &[u8], leader: &[u8], payload: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &b in header_prefix
        .iter()
        .chain(leader.iter())
        .chain(payload.iter())
    {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct RepackWalHeaderPrefixWire {
    magic: [u8; 8],
    seq_le: [u8; 8],
    slot_stride_le: [u8; 8],
    max_wal_bytes_le: [u8; 8],
    max_chunk_le: [u8; 8],
    relocate_dst_offset_le: [u8; 8],
    packed_payload_base_le: [u8; 8],
    packed_total_bytes_le: [u8; 8],
    layer_idx_le: [u8; 4],
    cycle_idx_le: [u8; 4],
    step_idx_le: [u8; 4],
    dst_block_idx_le: [u8; 4],
    unit_bytes_le: [u8; 4],
    phase: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct RepackWalHeaderWire {
    prefix: RepackWalHeaderPrefixWire,
    checksum_le: [u8; 8],
}

pub(super) fn encode_compact_packed_header(packed_header_bytes: &[u8]) -> Result<Vec<u8>> {
    let prefix = packed_header_bytes
        .get(..crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES)
        .ok_or_else(|| {
            Error::Header("packed_header_bytes shorter than 8-byte prefix".to_owned())
        })?;
    let json_padded = packed_header_bytes
        .get(crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES..)
        .ok_or_else(|| Error::Header("packed_header_bytes missing JSON body".to_owned()))?;
    let trimmed_len = match json_padded.iter().rposition(|&b| b != HEADER_PAD_BYTE) {
        Some(pos) => pos + 1,
        None => 0,
    };
    let trimmed_json = json_padded
        .get(..trimmed_len)
        .ok_or_else(|| Error::Header("trimmed JSON slice out of bounds".to_owned()))?;
    let mut out = Vec::with_capacity(crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES + trimmed_len);
    out.extend_from_slice(prefix);
    out.extend_from_slice(trimmed_json);
    Ok(out)
}

pub(super) fn decode_compact_packed_header(
    compact: &[u8],
    packed_payload_base: u64,
) -> Result<Vec<u8>> {
    let prefix_slice = compact
        .get(..crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES)
        .ok_or_else(|| Error::Header("WAL compact header shorter than 8-byte prefix".to_owned()))?;
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(prefix_slice);
    let recorded_json_len = u64::from_le_bytes(len_arr);
    let expected_total = recorded_json_len
        .checked_add(crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES as u64)
        .ok_or_else(|| Error::Header("WAL header length overflow".to_owned()))?;
    if expected_total != packed_payload_base {
        return Err(Error::Header(format!(
            "WAL header length mismatch: prefix says {expected_total}, expected {packed_payload_base}"
        )));
    }
    let total_usize = usize::try_from(packed_payload_base)
        .map_err(|e| Error::Header(format!("WAL packed_payload_base conversion: {e}")))?;
    if compact.len() > total_usize {
        return Err(Error::Header(
            "WAL compact header exceeds packed_payload_base".to_owned(),
        ));
    }
    let mut full = Vec::with_capacity(total_usize);
    full.extend_from_slice(compact);
    full.resize(total_usize, HEADER_PAD_BYTE);
    Ok(full)
}

pub(super) fn write_wal_record(wal_file: &File, rec: &WalRecord) -> Result<u64> {
    if rec.seq == 0 {
        return Err(Error::Header("WAL record sequence must be >= 1".to_owned()));
    }
    let prefix = RepackWalHeaderPrefixWire {
        magic: REPACK_WAL_MAGIC,
        seq_le: rec.seq.to_le_bytes(),
        slot_stride_le: rec.slot_stride.to_le_bytes(),
        max_wal_bytes_le: rec.max_wal_bytes.to_le_bytes(),
        max_chunk_le: rec.max_chunk.to_le_bytes(),
        relocate_dst_offset_le: rec.relocate_dst_offset.to_le_bytes(),
        packed_payload_base_le: rec.packed_payload_base.to_le_bytes(),
        packed_total_bytes_le: rec.packed_total_bytes.to_le_bytes(),
        layer_idx_le: rec.layer_idx.to_le_bytes(),
        cycle_idx_le: rec.cycle_idx.to_le_bytes(),
        step_idx_le: rec.step_idx.to_le_bytes(),
        dst_block_idx_le: rec.dst_block_idx.to_le_bytes(),
        unit_bytes_le: rec.unit_bytes.to_le_bytes(),
        phase: rec.phase,
        reserved: [0u8; 3],
    };
    let checksum = compute_wal_checksum(
        bytemuck::bytes_of(&prefix),
        &rec.leader_block,
        &rec.payload_block,
    );
    let wire = RepackWalHeaderWire {
        prefix,
        checksum_le: checksum.to_le_bytes(),
    };

    let record_bytes = WAL_HEADER_BYTES
        .checked_add(rec.leader_block.len())
        .and_then(|v| v.checked_add(rec.payload_block.len()))
        .ok_or_else(|| Error::Header("WAL record byte length overflow".to_owned()))?;
    if (record_bytes as u64) > rec.slot_stride {
        return Err(Error::Header(format!(
            "WAL record length {record_bytes} exceeds slot_stride {}",
            rec.slot_stride
        )));
    }

    let slot_idx = (rec.seq - 1) & 1;
    let slot_offset = slot_idx
        .checked_mul(rec.slot_stride)
        .ok_or_else(|| Error::Header("WAL slot offset overflow".to_owned()))?;

    let mut slot_buf = Vec::with_capacity(record_bytes);
    slot_buf.extend_from_slice(bytemuck::bytes_of(&wire));
    slot_buf.extend_from_slice(&rec.leader_block);
    slot_buf.extend_from_slice(&rec.payload_block);

    write_at_all(wal_file, slot_offset, &slot_buf)?;
    wal_file.sync_data()?;
    rec.slot_stride
        .checked_mul(2)
        .ok_or_else(|| Error::Header("WAL total size overflow".to_owned()))
}

fn parse_wal_slot(slot_bytes: &[u8], expected_slot_stride: u64) -> Result<WalRecord> {
    let hdr_slice = slot_bytes
        .get(..WAL_HEADER_BYTES)
        .ok_or_else(|| Error::Header("WAL slot shorter than header".to_owned()))?;
    let wire = bytemuck::try_from_bytes::<RepackWalHeaderWire>(hdr_slice)
        .map_err(|e| Error::Header(format!("wal header layout: {e}")))?;
    if wire.prefix.magic != REPACK_WAL_MAGIC {
        return Err(Error::Header("Invalid .repack.wal magic header".to_owned()));
    }
    let seq = u64::from_le_bytes(wire.prefix.seq_le);
    if seq == 0 {
        return Err(Error::Header(
            "Unwritten .repack.wal slot (seq=0)".to_owned(),
        ));
    }
    let slot_stride = u64::from_le_bytes(wire.prefix.slot_stride_le);
    if slot_stride != expected_slot_stride {
        return Err(Error::Header(format!(
            "WAL slot_stride {slot_stride} mismatches file slot stride {expected_slot_stride}"
        )));
    }
    let max_wal_bytes = u64::from_le_bytes(wire.prefix.max_wal_bytes_le);
    let max_chunk = u64::from_le_bytes(wire.prefix.max_chunk_le);
    let relocate_dst_offset = u64::from_le_bytes(wire.prefix.relocate_dst_offset_le);
    let packed_payload_base = u64::from_le_bytes(wire.prefix.packed_payload_base_le);
    let packed_total_bytes = u64::from_le_bytes(wire.prefix.packed_total_bytes_le);
    let phase = wire.prefix.phase;
    let layer_idx = u32::from_le_bytes(wire.prefix.layer_idx_le);
    let cycle_idx = u32::from_le_bytes(wire.prefix.cycle_idx_le);
    let step_idx = u32::from_le_bytes(wire.prefix.step_idx_le);
    let dst_block_idx = u32::from_le_bytes(wire.prefix.dst_block_idx_le);
    let unit_bytes = u32::from_le_bytes(wire.prefix.unit_bytes_le);
    let stored_checksum = u64::from_le_bytes(wire.checksum_le);

    let u_len = usize::try_from(unit_bytes)
        .map_err(|e| Error::Header(format!("wal unit_bytes conversion: {e}")))?;
    let (leader_len, payload_len) = match phase {
        WAL_PHASE_CYCLE => (u_len, u_len),
        WAL_PHASE_RELOCATE | WAL_PHASE_HEADER => (0usize, u_len),
        other => return Err(Error::Header(format!("Unknown .repack.wal phase {other}"))),
    };
    let leader_end = WAL_HEADER_BYTES
        .checked_add(leader_len)
        .ok_or_else(|| Error::Header("wal leader_end overflow".to_owned()))?;
    let payload_end = leader_end
        .checked_add(payload_len)
        .ok_or_else(|| Error::Header("wal payload_end overflow".to_owned()))?;
    let leader_block = slot_bytes
        .get(WAL_HEADER_BYTES..leader_end)
        .ok_or_else(|| Error::Header("Truncated .repack.wal leader block".to_owned()))?
        .to_vec();
    let payload_block = slot_bytes
        .get(leader_end..payload_end)
        .ok_or_else(|| Error::Header("Truncated .repack.wal payload block".to_owned()))?
        .to_vec();
    let prefix_slice = slot_bytes
        .get(..WAL_PREFIX_BYTES)
        .ok_or_else(|| Error::Header("wal prefix slice".to_owned()))?;
    if stored_checksum != compute_wal_checksum(prefix_slice, &leader_block, &payload_block) {
        return Err(Error::Header(
            "Corrupted .repack.wal record checksum".to_owned(),
        ));
    }
    Ok(WalRecord {
        seq,
        slot_stride,
        max_wal_bytes,
        max_chunk,
        phase,
        layer_idx,
        cycle_idx,
        step_idx,
        dst_block_idx,
        unit_bytes,
        relocate_dst_offset,
        packed_payload_base,
        packed_total_bytes,
        leader_block,
        payload_block,
    })
}

pub(super) fn read_wal_record(wal_path: &Path) -> Result<Option<WalRecord>> {
    if !wal_path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(wal_path)?;
    if bytes.len() < WAL_HEADER_BYTES * 2 || !bytes.len().is_multiple_of(2) {
        return Err(Error::Header(format!(
            "Invalid or truncated .repack.wal file length: {} bytes",
            bytes.len()
        )));
    }
    let slot_stride_usize = bytes.len() >> 1;
    let slot_stride_u64 = slot_stride_usize as u64;
    let slot0_slice = bytes
        .get(..slot_stride_usize)
        .ok_or_else(|| Error::Header("wal slot 0 slice".to_owned()))?;
    let slot1_slice = bytes
        .get(slot_stride_usize..)
        .ok_or_else(|| Error::Header("wal slot 1 slice".to_owned()))?;

    match (
        parse_wal_slot(slot0_slice, slot_stride_u64),
        parse_wal_slot(slot1_slice, slot_stride_u64),
    ) {
        (Ok(r0), Ok(r1)) => {
            if r1.seq > r0.seq {
                Ok(Some(r1))
            } else {
                Ok(Some(r0))
            }
        }
        (Ok(r0), Err(err1)) => {
            tracing::debug!(
                error = %err1,
                seq = r0.seq,
                "Slot 1 in .repack.wal not committed; recovering from intact Slot 0"
            );
            Ok(Some(r0))
        }
        (Err(err0), Ok(r1)) => {
            tracing::debug!(
                error = %err0,
                seq = r1.seq,
                "Slot 0 in .repack.wal not committed; recovering from intact Slot 1"
            );
            Ok(Some(r1))
        }
        (Err(err0), Err(err1)) => Err(Error::Header(format!(
            "No valid recovery record in .repack.wal (slot 0: {err0}; slot 1: {err1})"
        ))),
    }
}

pub(crate) fn read_at_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)?;
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
    }
    Ok(())
}

pub(super) fn write_at_all(file: &File, offset: u64, buf: &[u8]) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)?;
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(buf)?;
    }
    Ok(())
}

pub(crate) fn read_file_header(file: &File, total_file_bytes: u64) -> Result<Header> {
    let mut prefix_buf = [0u8; crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES];
    read_at_exact(file, 0, &mut prefix_buf)?;
    let prefix = crate::SafetensorsHeaderPrefix::parse_prefix(&prefix_buf)?;
    let header_len = usize::try_from(prefix.header_json_len())
        .map_err(|e| Error::Header(format!("Header length overflow: {e}")))?;
    let total_hdr_bytes = crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES
        .checked_add(header_len)
        .ok_or_else(|| Error::Header("Header total byte length overflow".to_owned()))?;
    let mut header_bytes = vec![0u8; total_hdr_bytes];
    read_at_exact(file, 0, &mut header_bytes)?;
    Header::parse_with_u64_len(&header_bytes, total_file_bytes)
}

pub(super) fn u64_to_f64(val: u64) -> Result<f64> {
    let hi = u32::try_from(val >> 32).map_err(|e| Error::Header(e.to_string()))?;
    let lo = u32::try_from(val & 0xFFFF_FFFF).map_err(|e| Error::Header(e.to_string()))?;
    Ok(f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo)))
}

pub(super) fn compute_file_sha256_hex(path: &Path) -> Result<String> {
    let (mut f, mut hasher, mut buf) = (
        File::open(path)?,
        Sha256::new(),
        vec![0u8; SHA256_READ_BUF_BYTES],
    );
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}
