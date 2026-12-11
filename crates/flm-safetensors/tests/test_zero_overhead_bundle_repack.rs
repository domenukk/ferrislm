// verification-level: V8
//! Integration tests for `L103.A.1`:
//! - Mode 2: `repack_safetensors_in_place` (`<= 1.003x` peak disk space, 16 KiB alignment, `.repack.wal` crash recovery)
//! - Mode 3: `ResidentScaleVectoredReader` (pinned scale/bias RAM tables + 3-slice 16 KiB-aligned vectored read)
//! - `PackedBundleDirectReader` (1-syscall contiguous bundle read on `EXPERT_BUNDLE_PACKED`)
#![cfg(test)]

use std::{collections::BTreeMap, fs, path::Path};

use flm_common::{DType, Result};
use flm_safetensors::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, Header, META_BUNDLE_LAYOUT_KEY,
    META_BUNDLE_LAYOUT_PACKED, PackedBundleDirectReader, REPACK_WAL_SUFFIX, RepackInPlaceOptions,
    ResidentScaleVectoredReader, repack_safetensors_in_place,
    repack_safetensors_in_place_with_options,
};
use tempfile::tempdir;

const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 4;

/// Component byte sizes per expert chosen so that:
/// - `up_w = 16_384`, `gate_w = 16_384`, `down_w = 16_384` (each weight slice is 16 KiB aligned!)
/// - `up_s = 2_048`, `up_b = 2_048`, `gate_s = 2_048`, `gate_b = 2_048`, `down_s = 4_096`, `down_b = 4_096`
/// - `raw_bundle_bytes = 65_536` (`4 * 16_384`, exact multiple of 16 KiB!)
const COMP_SLICE_BYTES: [usize; 9] = [
    16_384, // up_proj.weight
    2_048,  // up_proj.scales
    2_048,  // up_proj.biases
    16_384, // gate_proj.weight
    2_048,  // gate_proj.scales
    2_048,  // gate_proj.biases
    16_384, // down_proj.weight
    4_096,  // down_proj.scales
    4_096,  // down_proj.biases
];

const BUNDLE_BYTES_PER_EXPERT: usize = 65_536;

fn deterministic_slice_bytes(layer: usize, comp: usize, expert: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let seed = ((layer as u64) * 97)
        .wrapping_add((comp as u64) * 31)
        .wrapping_add((expert as u64) * 13);
    for (i, slot) in out.iter_mut().enumerate() {
        let v = seed
            .wrapping_add(i as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        *slot = ((v >> 24) & 0xFF) as u8;
    }
    out
}

fn expected_expert_bundle_bytes(layer: usize, expert: usize) -> Vec<u8> {
    let mut bundle = Vec::with_capacity(BUNDLE_BYTES_PER_EXPERT);
    for (comp_idx, &slice_len) in COMP_SLICE_BYTES.iter().enumerate() {
        let slice = deterministic_slice_bytes(layer, comp_idx, expert, slice_len);
        bundle.extend_from_slice(&slice);
    }
    bundle
}

/// Write a 16 KiB-header-aligned `SEPARATE` `[9, E, slice_k]` safetensors file to `path`.
fn write_synthetic_separate_safetensors(path: &Path) -> Result<u64> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0u64;
    let mut payload_bytes = Vec::new();

    for layer in 0..NUM_LAYERS {
        for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
            .iter()
            .zip(COMP_SLICE_BYTES.iter())
            .enumerate()
        {
            let tensor_bytes_len = (NUM_EXPERTS * slice_len) as u64;
            let begin = cursor;
            let end = begin + tensor_bytes_len;
            cursor = end;

            let name = format!("model.layers.{layer}.mlp.experts.{suffix}");
            let entry_val = serde_json::json!({
                "dtype": DType::U8.as_safetensors_str(),
                "shape": [NUM_EXPERTS, slice_len],
                "data_offsets": [begin, end],
            });
            root.insert(name, entry_val);

            for expert in 0..NUM_EXPERTS {
                let slice = deterministic_slice_bytes(layer, comp_idx, expert, slice_len);
                payload_bytes.extend_from_slice(&slice);
            }
        }
    }

    let mut json_bytes =
        serde_json::to_vec(&root).map_err(|e| flm_common::Error::Header(e.to_string()))?;
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or(16_384);
    let target_header_len = align_usize.saturating_sub(8);
    json_bytes.resize(target_header_len, b' ');

    let mut full_file = Vec::with_capacity(align_usize + payload_bytes.len());
    full_file.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    full_file.extend_from_slice(&json_bytes);
    full_file.extend_from_slice(&payload_bytes);

    fs::write(path, &full_file)?;
    Ok(full_file.len() as u64)
}

#[test]
fn test_mode2_in_place_repack_and_mode3_vectored_reader_parity() -> Result<()> {
    let dir = tempdir()?;
    let separate_path = dir.path().join("model_separate.safetensors");
    let inplace_path = dir.path().join("model_inplace.safetensors");

    let initial_bytes = write_synthetic_separate_safetensors(&separate_path)?;
    fs::copy(&separate_path, &inplace_path)?;

    // 1. Mode 3: Open `ResidentScaleVectoredReader` on the un-repacked `SEPARATE` file
    let vectored_reader = ResidentScaleVectoredReader::open(&separate_path)?;
    assert_eq!(
        vectored_reader.resident_scales_and_biases_bytes(),
        NUM_LAYERS * NUM_EXPERTS * (2_048 * 4 + 4_096 * 2)
    );

    // 2. Mode 2: Run `repack_safetensors_in_place` on `inplace_path`
    let receipt = repack_safetensors_in_place(&inplace_path)?;
    assert_eq!(receipt.file_bytes, initial_bytes);
    assert!(
        receipt.peak_disk_overhead_ratio <= 1.003,
        "peak_disk_overhead_ratio {} exceeded 1.003x limit",
        receipt.peak_disk_overhead_ratio
    );
    assert!(!receipt.recovered_from_wal);
    assert_eq!(receipt.layers_repacked, NUM_LAYERS);
    assert!(receipt.cycles_executed > 0);

    // Verify `.repack.wal` was removed after completion
    let wal_path = dir
        .path()
        .join(format!("model_inplace.safetensors{REPACK_WAL_SUFFIX}"));
    assert!(!wal_path.exists());

    // 3. Parse the repacked header and verify 16 KiB alignment
    let packed_bytes = fs::read(&inplace_path)?;
    let packed_header = Header::parse_with_u64_len(&packed_bytes, packed_bytes.len() as u64)?;
    assert!(
        packed_header.is_aligned_to(usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or(16_384))
    );
    assert_eq!(
        packed_header
            .metadata
            .get(META_BUNDLE_LAYOUT_KEY)
            .map(String::as_str),
        Some(META_BUNDLE_LAYOUT_PACKED)
    );

    // 4. Open `PackedBundleDirectReader` on `inplace_path` and compare every `(layer, expert)` bundle
    // against both `expected_expert_bundle_bytes` and `ResidentScaleVectoredReader`
    let direct_reader = PackedBundleDirectReader::open(&inplace_path)?;
    let mut direct_buf = vec![0u8; BUNDLE_BYTES_PER_EXPERT];
    let mut vectored_buf = vec![0u8; BUNDLE_BYTES_PER_EXPERT];

    for layer in 0..NUM_LAYERS {
        for expert in 0..NUM_EXPERTS {
            let expected = expected_expert_bundle_bytes(layer, expert);

            let direct_report = direct_reader.read_expert_bundle(layer, expert, &mut direct_buf)?;
            assert_eq!(direct_report.logical_vectored_calls, 1);
            assert_eq!(direct_report.iovec_count, 1);
            assert!(direct_report.all_weight_slices_16k_aligned);
            assert_eq!(direct_buf, expected);

            let vec_report =
                vectored_reader.read_expert_bundle(layer, expert, &mut vectored_buf)?;
            assert_eq!(vec_report.logical_vectored_calls, 1);
            assert_eq!(vec_report.iovec_count, 3);
            assert_eq!(vec_report.disk_syscalls_for_scales_and_biases, 0);
            assert!(vec_report.all_weight_slices_16k_aligned);
            assert_eq!(vectored_buf, expected);
        }
    }

    Ok(())
}

#[test]
fn test_mode2_mid_layer_crash_wal_recovery_is_idempotent() -> Result<()> {
    let dir = tempdir()?;
    let clean_path = dir.path().join("clean.safetensors");
    let crash_path = dir.path().join("crash.safetensors");

    let initial_bytes = write_synthetic_separate_safetensors(&clean_path)?;
    fs::copy(&clean_path, &crash_path)?;

    // Run clean uninterrupted in-place repack for reference SHA-256
    let clean_receipt = repack_safetensors_in_place(&clean_path)?;

    // Inject a mid-layer crash after 5 WAL steps on `crash_path`
    let crash_opts = RepackInPlaceOptions {
        crash_after_wal_steps: Some(5),
        max_wal_fraction_bps: 25,
    };
    let crash_res = repack_safetensors_in_place_with_options(&crash_path, &crash_opts);
    assert!(
        crash_res.is_err(),
        "expected simulated mid-layer crash error"
    );

    let wal_path = dir
        .path()
        .join(format!("crash.safetensors{REPACK_WAL_SUFFIX}"));
    assert!(
        wal_path.exists(),
        ".repack.wal must remain on disk after mid-layer crash"
    );
    let wal_size = fs::metadata(&wal_path)?.len();
    assert!(
        (initial_bytes + wal_size) * 1000 <= initial_bytes * 1003,
        "disk footprint during crash ({} + {} = {}) exceeded 1.003x of {}",
        initial_bytes,
        wal_size,
        initial_bytes + wal_size,
        initial_bytes
    );

    // Now re-run `repack_safetensors_in_place(&crash_path)` to recover from `.repack.wal`
    let recovered_receipt = repack_safetensors_in_place(&crash_path)?;
    assert!(
        recovered_receipt.recovered_from_wal,
        "must report recovery from .repack.wal"
    );
    assert!(recovered_receipt.peak_disk_overhead_ratio <= 1.003);
    assert!(
        !wal_path.exists(),
        ".repack.wal must be deleted after recovery"
    );

    // Recovered file must be 100% bit-identical to the clean uninterrupted run
    assert_eq!(recovered_receipt.sha256_hex, clean_receipt.sha256_hex);
    let clean_bytes = fs::read(&clean_path)?;
    let recovered_bytes = fs::read(&crash_path)?;
    assert_eq!(recovered_bytes, clean_bytes);

    let mut map_check = BTreeMap::new();
    map_check.insert("sha256", recovered_receipt.sha256_hex);
    assert_eq!(map_check.len(), 1);

    Ok(())
}

/// Non-16KiB-aligned component slice sizes per expert (`raw_bundle_bytes = 20_736`, padded to `32_768`).
const UNPADDED_COMP_SLICE_BYTES: [usize; 9] = [
    6_144, // up_proj.weight
    384,   // up_proj.scales
    384,   // up_proj.biases
    6_144, // gate_proj.weight
    384,   // gate_proj.scales
    384,   // gate_proj.biases
    6_144, // down_proj.weight
    384,   // down_proj.scales
    384,   // down_proj.biases
];

const PADDED_BUNDLE_STRIDE: usize = 32_768;
const PASSTHROUGH_EMBED_BYTES: usize = 5_120;
const PASSTHROUGH_GATE_BYTES: usize = 1_536;
const PASSTHROUGH_HEAD_BYTES: usize = 5_120;

fn deterministic_passthrough_bytes(tag: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for (i, slot) in out.iter_mut().enumerate() {
        let v = tag
            .wrapping_mul(131)
            .wrapping_add(i as u64)
            .wrapping_mul(0x517c_c1b7_2722_0a95);
        *slot = ((v >> 32) & 0xFF) as u8;
    }
    out
}

fn expected_padded_expert_bundle_bytes(layer: usize, expert: usize) -> Vec<u8> {
    let mut bundle = Vec::with_capacity(PADDED_BUNDLE_STRIDE);
    for (comp_idx, &slice_len) in UNPADDED_COMP_SLICE_BYTES.iter().enumerate() {
        let slice = deterministic_slice_bytes(layer, comp_idx, expert, slice_len);
        bundle.extend_from_slice(&slice);
    }
    bundle.resize(PADDED_BUNDLE_STRIDE, 0);
    bundle
}

fn push_unaligned_tensor(
    root: &mut serde_json::Map<String, serde_json::Value>,
    cursor: &mut u64,
    payload_bytes: &mut Vec<u8>,
    name: String,
    bytes: &[u8],
) -> (u64, u64) {
    let begin = *cursor;
    let end = begin + (bytes.len() as u64);
    *cursor = end;
    root.insert(
        name,
        serde_json::json!({
            "dtype": DType::U8.as_safetensors_str(),
            "shape": [1usize, bytes.len()],
            "data_offsets": [begin, end],
        }),
    );
    payload_bytes.extend_from_slice(bytes);
    (begin, end)
}

/// Write an unpadded (non-16KiB-aligned header & payload) `SEPARATE` safetensors fixture with
/// passthrough tensors before, between, and after MoE layers plus non-16KiB-multiple bundles.
fn write_unaligned_separate_safetensors(path: &Path) -> Result<()> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0u64;
    let mut payload_bytes = Vec::new();

    let embed_bytes = deterministic_passthrough_bytes(1, PASSTHROUGH_EMBED_BYTES);
    push_unaligned_tensor(
        &mut root,
        &mut cursor,
        &mut payload_bytes,
        "model.embed_tokens.weight".to_owned(),
        &embed_bytes,
    );

    for layer in 0..NUM_LAYERS {
        for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
            .iter()
            .zip(UNPADDED_COMP_SLICE_BYTES.iter())
            .enumerate()
        {
            let tensor_bytes_len = (NUM_EXPERTS * slice_len) as u64;
            let begin = cursor;
            let end = begin + tensor_bytes_len;
            cursor = end;
            let name = format!("model.layers.{layer}.mlp.experts.{suffix}");
            root.insert(
                name,
                serde_json::json!({
                    "dtype": DType::U8.as_safetensors_str(),
                    "shape": [NUM_EXPERTS, slice_len],
                    "data_offsets": [begin, end],
                }),
            );
            for expert in 0..NUM_EXPERTS {
                let slice = deterministic_slice_bytes(layer, comp_idx, expert, slice_len);
                payload_bytes.extend_from_slice(&slice);
            }
        }
        let gate_bytes =
            deterministic_passthrough_bytes(100 + (layer as u64), PASSTHROUGH_GATE_BYTES);
        push_unaligned_tensor(
            &mut root,
            &mut cursor,
            &mut payload_bytes,
            format!("model.layers.{layer}.mlp.gate.weight"),
            &gate_bytes,
        );
    }

    let head_bytes = deterministic_passthrough_bytes(999, PASSTHROUGH_HEAD_BYTES);
    push_unaligned_tensor(
        &mut root,
        &mut cursor,
        &mut payload_bytes,
        "lm_head.weight".to_owned(),
        &head_bytes,
    );

    // Intentionally DO NOT pad the JSON header to 16 KiB!
    let json_bytes =
        serde_json::to_vec(&root).map_err(|e| flm_common::Error::Header(e.to_string()))?;
    assert!(
        !(8 + json_bytes.len()).is_multiple_of(16_384),
        "fixture header must NOT be 16 KiB aligned"
    );

    let mut full_file = Vec::with_capacity(8 + json_bytes.len() + payload_bytes.len());
    full_file.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    full_file.extend_from_slice(&json_bytes);
    full_file.extend_from_slice(&payload_bytes);
    fs::write(path, &full_file)?;
    Ok(())
}

#[test]
fn test_gate_r_non_16kib_aligned_checkpoint_preserves_passthrough_and_padded_bundles() -> Result<()>
{
    let dir = tempdir()?;
    let clean_path = dir.path().join("unaligned_clean.safetensors");
    let crash_reloc_path = dir.path().join("unaligned_crash_reloc.safetensors");
    let crash_cycle_path = dir.path().join("unaligned_crash_cycle.safetensors");

    write_unaligned_separate_safetensors(&clean_path)?;
    fs::copy(&clean_path, &crash_reloc_path)?;
    fs::copy(&clean_path, &crash_cycle_path)?;

    let clean_receipt = repack_safetensors_in_place(&clean_path)?;
    assert_eq!(clean_receipt.layers_repacked, NUM_LAYERS);

    let packed_bytes = fs::read(&clean_path)?;
    let packed_header = Header::parse_with_u64_len(&packed_bytes, packed_bytes.len() as u64)?;
    assert!(packed_header.is_aligned_to(16_384));

    let read_tensor = |name: &str| -> Result<&[u8]> {
        let info = packed_header
            .tensor_infos
            .get(name)
            .ok_or_else(|| flm_common::Error::Header(format!("missing tensor {name}")))?;
        let base = usize::try_from(packed_header.payload_base_u64)
            .map_err(|e| flm_common::Error::Header(e.to_string()))?;
        let start = base
            + usize::try_from(info.data_offsets.0)
                .map_err(|e| flm_common::Error::Header(e.to_string()))?;
        let end = base
            + usize::try_from(info.data_offsets.1)
                .map_err(|e| flm_common::Error::Header(e.to_string()))?;
        packed_bytes
            .get(start..end)
            .ok_or_else(|| flm_common::Error::Header(format!("slice out of bounds for {name}")))
    };

    assert_eq!(
        read_tensor("model.embed_tokens.weight")?,
        deterministic_passthrough_bytes(1, PASSTHROUGH_EMBED_BYTES).as_slice()
    );
    for layer in 0..NUM_LAYERS {
        let expected_gate =
            deterministic_passthrough_bytes(100 + (layer as u64), PASSTHROUGH_GATE_BYTES);
        assert_eq!(
            read_tensor(&format!("model.layers.{layer}.mlp.gate.weight"))?,
            expected_gate.as_slice()
        );
    }
    assert_eq!(
        read_tensor("lm_head.weight")?,
        deterministic_passthrough_bytes(999, PASSTHROUGH_HEAD_BYTES).as_slice()
    );

    let direct_reader = PackedBundleDirectReader::open(&clean_path)?;
    let mut direct_buf = vec![0u8; PADDED_BUNDLE_STRIDE];
    for layer in 0..NUM_LAYERS {
        for expert in 0..NUM_EXPERTS {
            let expected = expected_padded_expert_bundle_bytes(layer, expert);
            let rep = direct_reader.read_expert_bundle(layer, expert, &mut direct_buf)?;
            assert!(rep.all_weight_slices_16k_aligned);
            assert_eq!(
                direct_buf, expected,
                "corrupted bundle at layer={layer}, expert={expert}"
            );
        }
    }

    // Crash recovery during Phase 1 relocation and Phase 2 cycle transpose
    for (step_lim, p) in [(2usize, &crash_reloc_path), (20usize, &crash_cycle_path)] {
        let opts = RepackInPlaceOptions {
            crash_after_wal_steps: Some(step_lim),
            max_wal_fraction_bps: 25,
        };
        assert!(repack_safetensors_in_place_with_options(p, &opts).is_err());
        let recovered = repack_safetensors_in_place(p)?;
        assert!(recovered.recovered_from_wal);
        assert_eq!(recovered.sha256_hex, clean_receipt.sha256_hex);
    }

    Ok(())
}

#[test]
fn test_gate_r_empty_or_truncated_wal_fails_loudly() -> Result<()> {
    let dir = tempdir()?;
    let empty_wal_model = dir.path().join("empty_wal.safetensors");
    let trunc_wal_model = dir.path().join("trunc_wal.safetensors");

    write_synthetic_separate_safetensors(&empty_wal_model)?;
    fs::copy(&empty_wal_model, &trunc_wal_model)?;

    let empty_wal_path = dir
        .path()
        .join(format!("empty_wal.safetensors{REPACK_WAL_SUFFIX}"));
    fs::write(&empty_wal_path, b"")?;
    let empty_res = repack_safetensors_in_place(&empty_wal_model);
    assert!(
        matches!(empty_res, Err(flm_common::Error::Header(_))),
        "0-byte .repack.wal on disk must fail loudly with Error::Header, got {empty_res:?}"
    );

    let trunc_wal_path = dir
        .path()
        .join(format!("trunc_wal.safetensors{REPACK_WAL_SUFFIX}"));
    fs::write(&trunc_wal_path, b"FLMWAL01truncated")?;
    let trunc_res = repack_safetensors_in_place(&trunc_wal_model);
    assert!(
        matches!(trunc_res, Err(flm_common::Error::Header(_))),
        "truncated .repack.wal on disk must fail loudly with Error::Header, got {trunc_res:?}"
    );

    Ok(())
}

#[test]
fn test_gate_r_options_locked_recovery_and_ping_pong_torn_slot() -> Result<()> {
    let dir = tempdir()?;
    let clean_path = dir.path().join("opts_clean.safetensors");
    let crash_cycle_path = dir.path().join("opts_crash_cycle.safetensors");
    let crash_reloc_path = dir.path().join("opts_crash_reloc.safetensors");
    let torn_slot_path = dir.path().join("torn_slot.safetensors");

    write_unaligned_separate_safetensors(&clean_path)?;
    fs::copy(&clean_path, &crash_cycle_path)?;
    fs::copy(&clean_path, &crash_reloc_path)?;
    fs::copy(&clean_path, &torn_slot_path)?;

    let clean_receipt = repack_safetensors_in_place(&clean_path)?;

    // 1. Crash with large `max_wal_fraction_bps = 400` (larger `max_chunk` & `unit_bytes`),
    // then recover with default `max_wal_fraction_bps = 25` — recovery MUST lock to the WAL's recorded parameters!
    for (step_lim, p) in [(2usize, &crash_reloc_path), (12usize, &crash_cycle_path)] {
        let wide_opts = RepackInPlaceOptions {
            crash_after_wal_steps: Some(step_lim),
            max_wal_fraction_bps: 400,
        };
        assert!(repack_safetensors_in_place_with_options(p, &wide_opts).is_err());
        let recovered = repack_safetensors_in_place(p)?;
        assert!(recovered.recovered_from_wal);
        assert_eq!(
            recovered.sha256_hex, clean_receipt.sha256_hex,
            "options-mismatched WAL recovery corrupted output at step_lim={step_lim}"
        );
    }

    // 2. Simulate a torn write on the NEXT ping-pong WAL slot before its data write hits the checkpoint:
    // Run 4 steps (populating both Slot 0 and Slot 1, with step 4 as the latest committed step),
    // then corrupt the OLDER slot to simulate step 5 tearing mid-WAL-write before touching `torn_slot.safetensors`.
    let four_step_opts = RepackInPlaceOptions {
        crash_after_wal_steps: Some(4),
        max_wal_fraction_bps: 100,
    };
    assert!(repack_safetensors_in_place_with_options(&torn_slot_path, &four_step_opts).is_err());
    let torn_wal_path = dir
        .path()
        .join(format!("torn_slot.safetensors{REPACK_WAL_SUFFIX}"));
    let mut wal_bytes = fs::read(&torn_wal_path)?;
    assert!(
        wal_bytes.len() >= 192 && wal_bytes.len().is_multiple_of(2),
        "expected 2-slot ping-pong .repack.wal, got {} bytes",
        wal_bytes.len()
    );
    // Step 1->slot 0, Step 2->slot 1, Step 3->slot 0, Step 4->slot 1.
    // Step 5 would overwrite slot 0: corrupt slot 0 header/payload to simulate mid-write power loss!
    for slot0_byte in wal_bytes.iter_mut().take(32) {
        *slot0_byte = 0xAA;
    }
    fs::write(&torn_wal_path, &wal_bytes)?;

    let recovered_torn = repack_safetensors_in_place(&torn_slot_path)?;
    assert!(recovered_torn.recovered_from_wal);
    assert_eq!(recovered_torn.sha256_hex, clean_receipt.sha256_hex);

    // 3. Test WAL_PHASE_HEADER crash recovery when offset 0 of `.safetensors` is torn/corrupted mid-commit!
    let header_crash_path = dir.path().join("header_crash.safetensors");
    write_synthetic_separate_safetensors(&header_crash_path)?;
    let clean_aligned_path = dir.path().join("header_clean.safetensors");
    fs::copy(&header_crash_path, &clean_aligned_path)?;
    let clean_aligned_receipt = repack_safetensors_in_place(&clean_aligned_path)?;

    // With max_wal_fraction_bps = 10_000 (large unit_bytes = 2_048, 128 blocks/layer -> 127 steps/layer * 2 + 1 header step = 255),
    // find the exact WAL_PHASE_HEADER step by binary/linear probing on small step count:
    let mut lo = 1usize;
    let mut hi = 512usize;
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        let probe_path = dir.path().join(format!("probe_{mid}.safetensors"));
        fs::copy(&clean_aligned_path, &probe_path)?; // dummy init
        write_synthetic_separate_safetensors(&probe_path)?;
        let probe_opts = RepackInPlaceOptions {
            crash_after_wal_steps: Some(mid),
            max_wal_fraction_bps: 10_000,
        };
        match repack_safetensors_in_place_with_options(&probe_path, &probe_opts) {
            Ok(_) => hi = mid,
            Err(err) => {
                assert_ne!(err.to_string(), "");
                lo = mid + 1;
            }
        }
    }
    let header_step = lo - 1;
    let hdr_crash_opts = RepackInPlaceOptions {
        crash_after_wal_steps: Some(header_step),
        max_wal_fraction_bps: 10_000,
    };
    assert!(repack_safetensors_in_place_with_options(&header_crash_path, &hdr_crash_opts).is_err());
    let raw_torn = fs::read(&header_crash_path)?;
    assert!(
        Header::parse_with_u64_len(&raw_torn, raw_torn.len() as u64).is_err(),
        "offset-0 header must be genuinely torn after WAL_PHASE_HEADER simulated crash"
    );
    let recovered_hdr = repack_safetensors_in_place(&header_crash_path)?;
    assert!(recovered_hdr.recovered_from_wal);
    assert_eq!(recovered_hdr.sha256_hex, clean_aligned_receipt.sha256_hex);

    Ok(())
}

#[test]
fn test_gate_r_interleaved_passthrough_rejected_in_plan_before_touching_disk() -> Result<()> {
    let dir = tempdir()?;
    let bad_path = dir.path().join("interleaved_bad.safetensors");

    let mut root = serde_json::Map::new();
    let mut cursor = 0u64;
    let mut payload = Vec::new();
    for (comp_idx, &suffix) in COMPONENT_SUFFIXES_UP_FIRST.iter().enumerate() {
        let len = NUM_EXPERTS * UNPADDED_COMP_SLICE_BYTES[comp_idx];
        let begin = cursor;
        let end = begin + (len as u64);
        cursor = end;
        root.insert(
            format!("model.layers.0.mlp.experts.{suffix}"),
            serde_json::json!({
                "dtype": DType::U8.as_safetensors_str(),
                "shape": [NUM_EXPERTS, UNPADDED_COMP_SLICE_BYTES[comp_idx]],
                "data_offsets": [begin, end],
            }),
        );
        payload.resize(payload.len() + len, 0x11);
        if comp_idx == 0 {
            let pt_begin = cursor;
            let pt_end = pt_begin + 256;
            cursor = pt_end;
            root.insert(
                "model.interleaved_passthrough.weight".to_owned(),
                serde_json::json!({
                    "dtype": DType::U8.as_safetensors_str(),
                    "shape": [1usize, 256usize],
                    "data_offsets": [pt_begin, pt_end],
                }),
            );
            payload.resize(payload.len() + 256, 0x22);
        }
    }
    let json_bytes =
        serde_json::to_vec(&root).map_err(|e| flm_common::Error::Header(e.to_string()))?;
    let mut full = Vec::with_capacity(8 + json_bytes.len() + payload.len());
    full.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    full.extend_from_slice(&json_bytes);
    full.extend_from_slice(&payload);
    fs::write(&bad_path, &full)?;
    let orig_len = fs::metadata(&bad_path)?.len();

    let res = repack_safetensors_in_place(&bad_path);
    assert!(matches!(res, Err(flm_common::Error::Header(_))));
    assert_eq!(
        fs::metadata(&bad_path)?.len(),
        orig_len,
        "failed plan must not extend file length via set_len"
    );
    let bad_wal = dir
        .path()
        .join(format!("interleaved_bad.safetensors{REPACK_WAL_SUFFIX}"));
    assert!(
        !bad_wal.exists(),
        "failed plan must not create .repack.wal on disk"
    );
    Ok(())
}
