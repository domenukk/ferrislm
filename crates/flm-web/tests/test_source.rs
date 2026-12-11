// verification-level: V5
//! Unit tests for [`OpfsSource`] in flm-web.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_safetensors::SafeTensors;
use flm_web::{OpfsSource, OpfsSyncHandle};

#[test]
fn test_opfs_source_read_exact_at() {
    let raw_data = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
    let handle = OpfsSyncHandle::new_mock(raw_data);
    let source = OpfsSource::new("weights.safetensors", handle).expect("OpfsSource::new");

    assert_eq!(source.file_name(), "weights.safetensors");
    assert_eq!(flm_safetensors::ByteSource::len(&source), 8);
    assert!(!flm_safetensors::ByteSource::is_empty(&source));
    assert!(flm_safetensors::ByteSource::as_slice(&source).is_none());

    let mut buf = [0u8; 4];
    flm_safetensors::ByteSource::read_exact_at(&source, 2, &mut buf).expect("read_exact_at");
    assert_eq!(buf, [30, 40, 50, 60]);

    // Out-of-bounds read must return error
    let err = flm_safetensors::ByteSource::read_exact_at(&source, 6, &mut buf)
        .expect_err("OOB should fail");
    assert!(matches!(err, flm_common::Error::Tensor(_)));
}

#[test]
fn test_opfs_source_with_safetensors() {
    let header_json = r#"{"__metadata__":{"model":"flm-web-tiny"},"token_embd.weight":{"dtype":"U8","shape":[2,2],"data_offsets":[0,4]}}"#;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).expect("header_len u64");

    let mut full_archive = Vec::new();
    full_archive.extend_from_slice(&header_len.to_le_bytes());
    full_archive.extend_from_slice(header_bytes);
    full_archive.extend_from_slice(&[1u8, 2, 3, 4]);

    let handle = OpfsSyncHandle::new_mock(full_archive);
    let source = OpfsSource::new("model.safetensors", handle).expect("OpfsSource::new");

    let st = SafeTensors::from_source(Box::new(source)).expect("SafeTensors from OpfsSource");
    assert_eq!(st.len(), 1);
    assert_eq!(st.metadata().get("model"), Some(&"flm-web-tiny".to_owned()));

    let mut tensor_buf = [0u8; 4];
    st.read_tensor_exact("token_embd.weight", &mut tensor_buf)
        .expect("read_tensor_exact");
    assert_eq!(tensor_buf, [1, 2, 3, 4]);

    let mut row_buf = [0u8; 2];
    st.read_row_exact("token_embd.weight", 0usize, &mut row_buf)
        .expect("read_row_exact 0");
    assert_eq!(row_buf, [1, 2]);

    st.read_row_exact("token_embd.weight", 1usize, &mut row_buf)
        .expect("read_row_exact 1");
    assert_eq!(row_buf, [3, 4]);
}

#[test]
fn test_opfs_source_64bit_offset_safety() {
    let raw_data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    let handle = OpfsSyncHandle::new_mock(raw_data);
    let source = OpfsSource::new("weights_64bit.safetensors", handle).expect("OpfsSource::new");

    assert_eq!(source.total_bytes(), 8u64);

    let mut buf = [0u8; 4];
    // Offset > 4 GiB (5 GB) must fail with clean bounds error without 32-bit truncation
    let err_5gb = source
        .read_exact_at_u64(5_000_000_000u64, &mut buf)
        .expect_err("5 GB offset should fail bounds check");
    assert!(matches!(err_5gb, flm_common::Error::Tensor(_)));
    assert!(err_5gb.to_string().contains("out of bounds"));

    // Near u64::MAX offset must fail overflow protection
    let err_overflow = source
        .read_exact_at_u64(u64::MAX - 2, &mut buf)
        .expect_err("u64::MAX offset should fail overflow check");
    assert!(matches!(err_overflow, flm_common::Error::Tensor(_)));
    assert!(err_overflow.to_string().contains("overflowed u64"));
}

fn create_synthetic_safetensors_bytes(tensor_name: &str, tensor_data: &[u8]) -> Vec<u8> {
    let header_json = format!(
        r#"{{"__metadata__":{{"format":"pt"}},"{tensor_name}":{{"dtype":"U8","shape":[{}],"data_offsets":[0,{}]}}}}"#,
        tensor_data.len(),
        tensor_data.len()
    );
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).expect("header_len u64");

    let mut full_archive = Vec::new();
    full_archive.extend_from_slice(&header_len.to_le_bytes());
    full_archive.extend_from_slice(header_bytes);
    full_archive.extend_from_slice(tensor_data);
    full_archive
}

#[test]
fn test_opfs_byte_source_reads_above_4gib_offsets() {
    const FOUR_GIB_OFFSET: u64 = 0x1_0000_0000;

    let shard0_bytes = create_synthetic_safetensors_bytes("dummy_low", &[1, 2, 3, 4]);
    let shard1_bytes = create_synthetic_safetensors_bytes("tensor_above_4gib", &[42, 43, 44, 45]);

    let h0 = OpfsSyncHandle::new_mock(shard0_bytes);
    let s0 = OpfsSource::new_with_virtual_len("shard0.safetensors", h0, FOUR_GIB_OFFSET);

    let h1 = OpfsSyncHandle::new_mock(shard1_bytes);
    let s1 = OpfsSource::new("shard1.safetensors", h1).expect("create shard1 OpfsSource");

    let st = SafeTensors::from_sharded_sources(vec![s0, s1], std::collections::BTreeMap::new())
        .expect("build sharded SafeTensors");

    let range = st
        .tensor_file_range_u64("tensor_above_4gib")
        .expect("tensor range for tensor_above_4gib");
    assert!(
        range.start > FOUR_GIB_OFFSET,
        "Tensor start offset {} must be strictly greater than 4 GiB",
        range.start
    );

    let mut tensor_buf = [0u8; 4];
    st.read_tensor_exact("tensor_above_4gib", &mut tensor_buf)
        .expect("read tensor at > 4 GiB offset");
    assert_eq!(tensor_buf, [42, 43, 44, 45]);

    // Ensure weights are not memory-mapped or held in full in memory
    assert_eq!(st.as_slice().len(), 0);
}

#[test]
fn test_opfs_sparse_mock_reads_above_4gib() {
    const HIGH_OFFSET: u64 = 4_500_000_000;
    const VIRTUAL_SIZE: u64 = 5_000_000_000;

    let payload = vec![77u8, 88, 99, 111];
    let handle = OpfsSyncHandle::new_mock_sparse(VIRTUAL_SIZE, vec![(HIGH_OFFSET, payload)]);
    assert_eq!(handle.get_size().expect("get_size"), VIRTUAL_SIZE);

    let mut buf = [0u8; 4];
    let read_bytes = handle
        .read_at(HIGH_OFFSET, &mut buf)
        .expect("read_at high offset");
    assert_eq!(read_bytes, 4);
    assert_eq!(buf, [77, 88, 99, 111]);

    let source =
        OpfsSource::new("sparse_model.safetensors", handle).expect("OpfsSource from sparse");
    assert_eq!(flm_safetensors::ByteSource::len(&source), VIRTUAL_SIZE);

    let mut source_buf = [0u8; 4];
    flm_safetensors::ByteSource::read_exact_at(&source, HIGH_OFFSET, &mut source_buf)
        .expect("source read_exact_at");
    assert_eq!(source_buf, [77, 88, 99, 111]);
}
