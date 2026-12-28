//! Unit tests for GGUF v3 parsing, `PrismML` ternary/2-bit types, and legacy type-42 rejection.

use super::{builder::push_gguf_str, *};

#[test]
fn test_l174_a2_gguf_v3_metadata_uint8_float64_uint32_array() -> Result<()> {
    let entries = [
        ("test.u8", GgufMetadataValue::U8(42)),
        ("test.i8", GgufMetadataValue::I8(-7)),
        ("test.u16", GgufMetadataValue::U16(1024)),
        ("test.i16", GgufMetadataValue::I16(-512)),
        ("test.i64", GgufMetadataValue::I64(-9_000_000_000)),
        ("test.f64", GgufMetadataValue::F64(1.25e-12)),
        (
            "test.u32_arr",
            GgufMetadataValue::U32Array(vec![10, 20, 30]),
        ),
        (
            "test.nested",
            GgufMetadataValue::Array(vec![GgufMetadataValue::U8Array(vec![1, 2])]),
        ),
    ];
    let raw = build_gguf_v3_bytes(&entries, &[], GGUF_DEFAULT_ALIGNMENT)?;
    let store = GgufMappedStore::from_vec(raw)?;
    assert_eq!(
        store.metadata().get("test.u8"),
        Some(&GgufMetadataValue::U8(42))
    );
    assert_eq!(
        store.metadata().get("test.f64"),
        Some(&GgufMetadataValue::F64(1.25e-12))
    );
    assert_eq!(
        store.metadata().get("test.u32_arr"),
        Some(&GgufMetadataValue::U32Array(vec![10, 20, 30]))
    );
    Ok(())
}

#[test]
fn test_l174_a2_oom_rejects_huge_tensor_count_on_24_byte_header() {
    let hdr = GgufWireHeader {
        magic: *GGUF_MAGIC,
        version_le: GGUF_VERSION_V3.to_le(),
        tensor_count_le: 1_000_000_000_u64.to_le(),
        metadata_kv_count_le: 0_u64.to_le(),
    };
    let bytes = bytemuck::bytes_of(&hdr).to_vec();
    assert_eq!(bytes.len(), 24);
    match GgufMappedStore::from_vec(bytes) {
        Ok(_store) => assert_eq!("Ok", "Err(exceeds remaining)"),
        Err(err) => assert!(
            err.to_string().contains("exceeds remaining"),
            "expected OOM budget error, got: {err}"
        ),
    }
}

#[test]
fn test_l207_prism_tensor_types_roundtrip_and_reject_legacy_q2_0_group128() -> Result<()> {
    assert_eq!(GgufTensorType::from_u32(41)?, GgufTensorType::Q1_0);
    assert_eq!(GgufTensorType::from_u32(42)?, GgufTensorType::Q2_0);
    assert_eq!(GgufTensorType::from_u32(142)?, GgufTensorType::Pq2_0);
    assert_eq!(GgufTensorType::from_u32(143)?, GgufTensorType::Ptq1_0);

    assert_eq!(GgufTensorType::Q1_0.block_traits(), (128, 7, 18));
    assert_eq!(GgufTensorType::Q2_0.block_traits(), (64, 6, 18));
    assert_eq!(GgufTensorType::Pq2_0.block_traits(), (128, 7, 34));
    assert_eq!(GgufTensorType::Ptq1_0.block_traits(), (128, 7, 28));

    // Official Q2_0 group-64 (128 elems -> 2 blocks * 18 B = 36 B) passes validation.
    validate_q2_0_tensor_byte_len(128, 36)?;
    // Deprecated legacy group-128 type-42 (128 elems -> 34 B) must be rejected loudly.
    let legacy_err = validate_q2_0_tensor_byte_len(128, 34)
        .expect_err("legacy group-128 type-42 byte size must fail");
    assert!(
        legacy_err.to_string().contains("legacy group-128"),
        "expected legacy group-128 diagnostic, got: {legacy_err}"
    );

    // Construct a GGUF v3 archive whose second tensor begins at legacy group-128 offset
    // (2048 elems * 34 / 128 = 544 B) while official Q2_0 requires 576 B -> overlap rejection.
    let mut raw = Vec::new();
    let hdr = GgufWireHeader {
        magic: *GGUF_MAGIC,
        version_le: GGUF_VERSION_V3.to_le(),
        tensor_count_le: 2_u64.to_le(),
        metadata_kv_count_le: 0_u64.to_le(),
    };
    raw.extend_from_slice(bytemuck::bytes_of(&hdr));
    // Tensor 0: 2048 elems, type 42, rel_offset 0
    push_gguf_str(&mut raw, "blk.0.legacy_q2.weight")?;
    raw.extend_from_slice(&1_u32.to_le_bytes());
    raw.extend_from_slice(&2048_u64.to_le_bytes());
    raw.extend_from_slice(&42_u32.to_le_bytes());
    raw.extend_from_slice(&0_u64.to_le_bytes());
    // Tensor 1: 64 elems, type 0 (F32 = 256 B), rel_offset 544 (legacy group-128 stride!)
    push_gguf_str(&mut raw, "blk.0.next.weight")?;
    raw.extend_from_slice(&1_u32.to_le_bytes());
    raw.extend_from_slice(&64_u64.to_le_bytes());
    raw.extend_from_slice(&0_u32.to_le_bytes());
    raw.extend_from_slice(&544_u64.to_le_bytes());
    let data_start = raw.len().next_multiple_of(GGUF_DEFAULT_ALIGNMENT);
    raw.resize(data_start + 544 + 256, 0);

    let overlap_err = GgufMappedStore::from_vec(raw)
        .expect_err("overlapping legacy group-128 type-42 GGUF must fail");
    assert!(
        overlap_err.to_string().contains("overlaps")
            && overlap_err.to_string().contains("legacy group-128"),
        "expected Q2_0 overlap / legacy group-128 error, got: {overlap_err}"
    );
    Ok(())
}

#[test]
fn trailing_unit_dimensions_do_not_change_a_shape() -> Result<()> {
    let payload = [0_u8; 6 * size_of::<f32>()];
    let shapes: [(&str, &[u64], &[u64]); 5] = [
        ("matrix_4d", &[2, 3, 1, 1], &[2, 3]),
        ("matrix_2d", &[2, 3], &[2, 3]),
        ("vector_4d", &[6, 1, 1, 1], &[6]),
        ("inner_unit", &[1, 6, 1, 1], &[1, 6]),
        ("stacked", &[2, 1, 3, 1], &[2, 1, 3]),
    ];
    let mut tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = shapes
        .iter()
        .map(|(name, dims, _)| (*name, *dims, GgufTensorType::F32, payload.as_slice()))
        .collect();
    tensors.push(("scalar", &[1, 1, 1, 1], GgufTensorType::F32, &[0; 4]));
    let raw = build_gguf_v3_bytes(&[], &tensors, GGUF_DEFAULT_ALIGNMENT)?;
    let store = GgufMappedStore::from_vec(raw)?;
    for (name, _, expected) in shapes
        .iter()
        .copied()
        .chain([("scalar", &[][..], &[1][..])])
    {
        let desc = store
            .tensors()
            .get(name)
            .ok_or_else(|| Error::Tensor(format!("missing {name}")))?;
        assert_eq!(desc.dimensions, expected, "{name}");
    }
    Ok(())
}
