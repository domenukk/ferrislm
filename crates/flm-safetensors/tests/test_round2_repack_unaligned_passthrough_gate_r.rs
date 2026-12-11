// verification-level: V5
//! Round-2 Gate R regression test for `flm-safetensors`:
//! Verifies that `build_expert_bundle_packed_plan` and `repack_safetensors_in_place` do NOT take
//! the zero-shift `can_preserve_exact_offsets` shortcut when the source header and MoE layers are
//! 16 KiB aligned but a trailing passthrough tensor starts at an unaligned payload offset.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{fs, path::Path};

use flm_common::{DType, Result};
use flm_safetensors::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, Header, PackedBundleDirectReader,
    SafeTensors, build_expert_bundle_packed_plan, repack_safetensors_in_place,
};
use tempfile::tempdir;

const NUM_EXPERTS: usize = 4;
const UNALIGNED_PASSTHROUGH_BYTES: usize = 128;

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

fn deterministic_bytes(tag: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0_u8; len];
    for (idx, slot) in out.iter_mut().enumerate() {
        let mixed = tag
            .wrapping_add(idx as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        *slot = ((mixed >> 24) & 0xFF) as u8;
    }
    out
}

fn write_aligned_moe_with_unaligned_passthrough(path: &Path) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0_u64;
    let mut payload = Vec::new();

    for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
        .iter()
        .zip(COMP_SLICE_BYTES.iter())
        .enumerate()
    {
        let tensor_len = (NUM_EXPERTS * slice_len) as u64;
        let begin = cursor;
        let end = begin + tensor_len;
        cursor = end;

        let name = format!("model.layers.0.mlp.experts.{suffix}");
        root.insert(
            name,
            serde_json::json!({
                "dtype": DType::U8.as_safetensors_str(),
                "shape": [NUM_EXPERTS, slice_len],
                "data_offsets": [begin, end],
            }),
        );
        for expert in 0..NUM_EXPERTS {
            let tag = ((comp_idx as u64) << 8) | (expert as u64);
            payload.extend_from_slice(&deterministic_bytes(tag, slice_len));
        }
    }

    // First passthrough starts at 262_144 (16 KiB-aligned), length 128 bytes.
    let embed_bytes = deterministic_bytes(0xA001, UNALIGNED_PASSTHROUGH_BYTES);
    let embed_start = cursor;
    let embed_end = embed_start + (UNALIGNED_PASSTHROUGH_BYTES as u64);
    cursor = embed_end;
    root.insert(
        "model.embed_tokens.weight".to_owned(),
        serde_json::json!({
            "dtype": DType::U8.as_safetensors_str(),
            "shape": [UNALIGNED_PASSTHROUGH_BYTES],
            "data_offsets": [embed_start, embed_end],
        }),
    );
    payload.extend_from_slice(&embed_bytes);

    // Second passthrough starts at 262_272 (NOT 16 KiB-aligned!).
    let norm_bytes = deterministic_bytes(0xB002, UNALIGNED_PASSTHROUGH_BYTES);
    let norm_start = cursor;
    let norm_end = norm_start + (UNALIGNED_PASSTHROUGH_BYTES as u64);
    assert!(
        !norm_start.is_multiple_of(EXPERT_BUNDLE_ALIGNMENT),
        "fixture precondition: second passthrough must start at an unaligned offset"
    );
    root.insert(
        "model.norm.weight".to_owned(),
        serde_json::json!({
            "dtype": DType::U8.as_safetensors_str(),
            "shape": [UNALIGNED_PASSTHROUGH_BYTES],
            "data_offsets": [norm_start, norm_end],
        }),
    );
    payload.extend_from_slice(&norm_bytes);

    let mut json_bytes =
        serde_json::to_vec(&root).map_err(|e| flm_common::Error::Header(e.to_string()))?;
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT)
        .map_err(|e| flm_common::Error::Header(e.to_string()))?;
    let target_header_len = align_usize - 8;
    json_bytes.resize(target_header_len, b' ');

    let mut full_file = Vec::with_capacity(align_usize + payload.len());
    full_file.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    full_file.extend_from_slice(&json_bytes);
    full_file.extend_from_slice(&payload);

    fs::write(path, &full_file)?;
    Ok((embed_bytes, norm_bytes))
}

#[test]
fn test_gate_r_repack_in_place_16k_header_16k_moe_unaligned_passthrough() -> Result<()> {
    let dir = tempdir()?;
    let model_path = dir.path().join("model.safetensors");
    let (expected_embed, expected_norm) =
        write_aligned_moe_with_unaligned_passthrough(&model_path)?;

    let raw_before = fs::read(&model_path)?;
    let header_before = Header::parse_with_u64_len(&raw_before, raw_before.len() as u64)?;
    assert_eq!(header_before.payload_base_u64, EXPERT_BUNDLE_ALIGNMENT);

    let plan = build_expert_bundle_packed_plan(&header_before)?;
    assert!(
        !plan.is_zero_shift_in_place(),
        "plan must NOT preserve unaligned passthrough tensor offsets"
    );
    for pt in &plan.passthrough_tensors {
        assert!(
            pt.dst_data_offsets
                .0
                .is_multiple_of(EXPERT_BUNDLE_ALIGNMENT),
            "passthrough '{}' dst offset {} is not 16 KiB aligned",
            pt.name,
            pt.dst_data_offsets.0
        );
    }

    let receipt = repack_safetensors_in_place(&model_path)?;
    assert_eq!(receipt.layers_repacked, 1);

    let raw_after = fs::read(&model_path)?;
    let header_after = Header::parse_with_u64_len(&raw_after, raw_after.len() as u64)?;
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT)
        .map_err(|e| flm_common::Error::Header(e.to_string()))?;
    assert!(
        header_after.is_aligned_to(align_usize),
        "repacked safetensors file must have all tensors 16 KiB-aligned"
    );

    let st = SafeTensors::open(&model_path)?;
    assert_eq!(
        st.bytes("model.embed_tokens.weight")?,
        expected_embed.as_slice()
    );
    assert_eq!(st.bytes("model.norm.weight")?, expected_norm.as_slice());

    let direct_reader = PackedBundleDirectReader::open(&model_path)?;
    let mut bundle = vec![0_u8; BUNDLE_BYTES_PER_EXPERT];
    for expert in 0..NUM_EXPERTS {
        let report = direct_reader.read_expert_bundle(0, expert, &mut bundle)?;
        assert!(report.all_weight_slices_16k_aligned);
        let mut expected_bundle = Vec::with_capacity(BUNDLE_BYTES_PER_EXPERT);
        for (comp_idx, &slice_len) in COMP_SLICE_BYTES.iter().enumerate() {
            let tag = ((comp_idx as u64) << 8) | (expert as u64);
            expected_bundle.extend_from_slice(&deterministic_bytes(tag, slice_len));
        }
        assert_eq!(bundle, expected_bundle);
    }
    Ok(())
}
