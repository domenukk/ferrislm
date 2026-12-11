// verification-level: V5
//! Zero-`RssAnon` audit test for 4096-byte safetensors weight alignment (`L43.5`).
//!
//! Verifies that reading typed tensor slices and per-expert rows from a 4096-byte-aligned
//! safetensors checkpoint (both memory-mapped via `MmapSource` and in-memory via `SliceSource`)
//! always takes the `Cow::Borrowed` zero-copy path (`UNALIGNED_HEAP_FALLBACKS == 0`), contributing
//! zero bytes to `RssAnon`.
#![cfg(test)]

use std::{borrow::Cow, io::Write, sync::Mutex};

use flm_safetensors::{
    PAGE_SIZE, SafeTensors, alignment_telemetry, cast_slice_aligned, reset_alignment_telemetry,
};

static TELEMETRY_MUTEX: Mutex<()> = Mutex::new(());

/// Build a synthetic 4096-byte aligned safetensors archive containing:
/// - `dense_weight`: `F32` tensor `[1024]` (4096 bytes) at payload offset `[0, 4096)`
/// - `scale_weight`: `U64` tensor `[512]` (4096 bytes) at payload offset `[4096, 8192)`
/// - `expert_gate_w`: `U32` stacked tensor `[4, 1024]` (4 experts * 4096 bytes = 16384 bytes) at `[8192, 24576)`
fn build_4096_aligned_safetensors_bytes() -> flm_common::Result<Vec<u8>> {
    let raw_header = r#"{"__metadata__":{"format":"pt","alignment":"4096"},"dense_weight":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]},"scale_weight":{"dtype":"U32","shape":[1024],"data_offsets":[4096,8192]},"expert_gate_w":{"dtype":"U32","shape":[4,1024],"data_offsets":[8192,24576]}}"#;
    let raw_header_bytes = raw_header.as_bytes();

    // Pad header JSON with trailing spaces so `8 + header_len == 4096` (payload_base = 4096)
    let target_header_len = PAGE_SIZE - 8;
    assert!(
        raw_header_bytes.len() <= target_header_len,
        "Raw header exceeds 4088 bytes"
    );
    let mut padded_header = Vec::with_capacity(target_header_len);
    padded_header.extend_from_slice(raw_header_bytes);
    padded_header.resize(target_header_len, b' ');

    let header_len_u64 = u64::try_from(padded_header.len())
        .map_err(|err| flm_common::Error::Header(format!("Header len u64: {err}")))?;
    let total_payload_bytes = 24_576usize;
    let mut archive = Vec::with_capacity(PAGE_SIZE + total_payload_bytes);
    archive.extend_from_slice(&header_len_u64.to_le_bytes());
    archive.extend_from_slice(&padded_header);
    assert_eq!(
        archive.len(),
        PAGE_SIZE,
        "Payload base must start at exact 4096-byte page boundary"
    );

    // Fill payload with deterministic pattern
    for i in 0..total_payload_bytes {
        let byte = u8::try_from(i % 251)
            .map_err(|err| flm_common::Error::Tensor(format!("Byte conversion error: {err}")))?;
        archive.push(byte);
    }
    assert_eq!(archive.len(), PAGE_SIZE + total_payload_bytes);
    Ok(archive)
}

#[test]
fn test_4096_aligned_safetensors_zero_rss_anon_fallbacks() {
    let _guard = TELEMETRY_MUTEX.lock().expect("telemetry mutex lock");

    let archive_bytes =
        build_4096_aligned_safetensors_bytes().expect("build 4096 aligned safetensors bytes");

    // 1. Verify zero-copy borrows on SliceSource (in-memory 4096-byte aligned buffer)
    reset_alignment_telemetry();
    let st_slice =
        SafeTensors::from_bytes(&archive_bytes).expect("parse 4096-aligned SliceSource archive");
    assert_eq!(st_slice.header().payload_base, PAGE_SIZE);

    let dense_f32: Cow<'_, [f32]> = st_slice
        .tensor_typed("dense_weight")
        .expect("read dense_weight as f32");
    assert!(
        matches!(dense_f32, Cow::Borrowed(_)),
        "dense_weight must take Cow::Borrowed zero-copy path"
    );
    assert_eq!(
        (dense_f32.as_ptr() as usize) % PAGE_SIZE,
        0,
        "dense_weight slice pointer must be 4096-byte aligned"
    );
    assert_eq!(dense_f32.len(), 1024);

    let scale_u64: Cow<'_, [u64]> = st_slice
        .tensor_typed("scale_weight")
        .expect("read scale_weight as u64");
    assert!(
        matches!(scale_u64, Cow::Borrowed(_)),
        "scale_weight must take Cow::Borrowed zero-copy path"
    );
    assert_eq!(
        (scale_u64.as_ptr() as usize) % PAGE_SIZE,
        0,
        "scale_weight slice pointer must be 4096-byte aligned"
    );
    assert_eq!(scale_u64.len(), 512);

    for expert_idx in 0..4usize {
        let row_u32: Cow<'_, [u32]> = st_slice
            .row_typed("expert_gate_w", expert_idx)
            .expect("read expert row as u32");
        assert!(
            matches!(row_u32, Cow::Borrowed(_)),
            "expert {expert_idx} row must take Cow::Borrowed zero-copy path"
        );
        assert_eq!(
            (row_u32.as_ptr() as usize) % PAGE_SIZE,
            0,
            "expert {expert_idx} row pointer must be 4096-byte aligned"
        );
        assert_eq!(row_u32.len(), 1024);
    }

    let (slice_borrows, slice_fallbacks) = alignment_telemetry();
    assert_eq!(
        slice_borrows, 6,
        "Expected exactly 6 zero-copy aligned borrows on SliceSource"
    );
    assert_eq!(
        slice_fallbacks, 0,
        "Expected 0 unaligned heap fallbacks (Cow::Owned) on 4096-byte aligned SliceSource"
    );

    // 2. Verify zero-copy borrows on MmapSource (OS memory-mapped file)
    let mut temp_file = tempfile::NamedTempFile::new().expect("create temp safetensors file");
    temp_file
        .write_all(&archive_bytes)
        .expect("write archive bytes to temp file");
    temp_file.flush().expect("flush temp file");

    reset_alignment_telemetry();
    let st_mmap = SafeTensors::open(temp_file.path()).expect("open 4096-aligned MmapSource file");
    assert_eq!(st_mmap.header().payload_base, PAGE_SIZE);

    let mmap_dense: Cow<'_, [f32]> = st_mmap
        .tensor_typed("dense_weight")
        .expect("mmap read dense_weight");
    assert!(matches!(mmap_dense, Cow::Borrowed(_)));
    assert_eq!((mmap_dense.as_ptr() as usize) % PAGE_SIZE, 0);

    let mmap_scale: Cow<'_, [u64]> = st_mmap
        .tensor_typed("scale_weight")
        .expect("mmap read scale_weight");
    assert!(matches!(mmap_scale, Cow::Borrowed(_)));
    assert_eq!((mmap_scale.as_ptr() as usize) % PAGE_SIZE, 0);

    for expert_idx in 0..4usize {
        let mmap_row: Cow<'_, [u32]> = st_mmap
            .row_typed("expert_gate_w", expert_idx)
            .expect("mmap read expert row");
        assert!(matches!(mmap_row, Cow::Borrowed(_)));
        assert_eq!((mmap_row.as_ptr() as usize) % PAGE_SIZE, 0);
    }

    let (mmap_borrows, mmap_fallbacks) = alignment_telemetry();
    assert_eq!(
        mmap_borrows, 6,
        "Expected exactly 6 zero-copy aligned borrows on MmapSource"
    );
    assert_eq!(
        mmap_fallbacks, 0,
        "Expected 0 unaligned heap fallbacks (Cow::Owned) on 4096-byte aligned MmapSource"
    );

    // 3. Negative control: verify unaligned slice triggers Cow::Owned and increments fallback telemetry
    reset_alignment_telemetry();
    let unaligned_buf = [0u8; 32];
    let unaligned_slice = &unaligned_buf[1..17];
    let fallback_cow: Cow<'_, [u64]> =
        cast_slice_aligned(unaligned_slice).expect("cast unaligned u64 slice");
    assert!(
        matches!(fallback_cow, Cow::Owned(_)),
        "Unaligned slice must fall back to Cow::Owned"
    );
    let (neg_borrows, neg_fallbacks) = alignment_telemetry();
    assert_eq!(neg_borrows, 0);
    assert_eq!(
        neg_fallbacks, 1,
        "Telemetry must record unaligned heap fallback"
    );
}
