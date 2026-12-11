// verification-level: V5
//! Integration tests for flm-safetensors.
#![cfg(test)]

use std::io::Write;

use flm_common::DType;
use flm_safetensors::{Advice, SafeTensors};

#[test]
fn test_synthetic_safetensors_roundtrip() {
    let temp_path = std::env::temp_dir().join(format!(
        "test_safetensors_{}.safetensors",
        std::process::id()
    ));
    let mut temp = std::fs::File::create(&temp_path).expect("Failed to create tempfile");
    let header_json = r#"{
        "__metadata__": {"model_type": "flm-test"},
        "expert.gate": {
            "dtype": "U32",
            "shape": [4, 2],
            "data_offsets": [0, 32]
        }
    }"#;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    temp.write_all(&header_len.to_le_bytes()).unwrap();
    temp.write_all(header_bytes).unwrap();

    // 4 experts, 2 words each = 8 words = 32 bytes
    let payload: Vec<u32> = (0..8).collect();
    let payload_bytes = bytemuck_or_le_bytes(&payload);
    temp.write_all(&payload_bytes).unwrap();
    temp.flush().unwrap();
    drop(temp);

    let st = SafeTensors::open(&temp_path).expect("Failed to open SafeTensors");
    assert_eq!(st.len(), 1);
    assert_eq!(st.metadata().get("model_type").unwrap(), "flm-test");

    let desc = st.desc("expert.gate").expect("Tensor not found");
    assert_eq!(desc.dtype, DType::U32);
    assert_eq!(desc.shape.as_slice(), &[4, 2]);
    assert_eq!(desc.byte_size(), 32);

    let all_bytes = st.bytes("expert.gate").expect("Failed to read bytes");
    assert_eq!(all_bytes.len(), 32);

    // Test row_bytes for each expert (4 experts, 8 bytes each = 2 u32 words)
    for i in 0..4 {
        let row = st.row_bytes("expert.gate", i).expect("Failed row_bytes");
        assert_eq!(row.len(), 8);
        let w0 = u32::from_le_bytes(row[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(row[4..8].try_into().unwrap());
        assert_eq!(w0, u32::try_from(i * 2).unwrap());
        assert_eq!(w1, u32::try_from(i * 2 + 1).unwrap());
    }

    // Out of bounds expert index
    assert!(st.row_bytes("expert.gate", 4).is_err());

    // Advise and warm
    let range = st.tensor_file_range("expert.gate").unwrap();
    st.advise(range.clone(), Advice::Sequential).unwrap();
    st.warm(range);
}

fn bytemuck_or_le_bytes(u32s: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(u32s.len() * 4);
    for &x in u32s {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[test]
fn test_real_model_safetensors_inventory() {
    let temp_dir_path =
        std::env::temp_dir().join(format!("flm-safetensors-test-{:?}", std::process::id()));
    std::fs::create_dir_all(&temp_dir_path).unwrap();
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 2,
        ..Default::default()
    };
    assert!(spec.fits_test_bounds());
    let checkpoint_path = spec
        .create_in_dir(&temp_dir_path)
        .unwrap()
        .join("model.safetensors");

    let st = SafeTensors::open(&checkpoint_path).expect("Failed to open model.safetensors");
    assert!(st.as_slice().len() <= flm_testkit::MAX_TEST_BUFFER_BYTES);

    let expert_gate = "model.layers.1.mlp.experts.gate_proj.weight";
    let desc = st
        .desc(expert_gate)
        .expect("expert gate_proj not found in synthetic");
    assert_eq!(desc.dtype, DType::U32);

    let row127 = st
        .row_bytes(expert_gate, 127)
        .expect("row_bytes expert 127");
    assert_eq!(row127.len(), 128 * 8 * 4);
    std::fs::remove_dir_all(&temp_dir_path).unwrap();
}

fn create_synthetic_file(header_json: &str, payload_len: usize) -> Vec<u8> {
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;
    let mut data = Vec::with_capacity(8 + header_bytes.len() + payload_len);
    data.extend_from_slice(&header_len.to_le_bytes());
    data.extend_from_slice(header_bytes);
    data.resize(8 + header_bytes.len() + payload_len, 0u8);
    data
}

#[test]
fn test_hardened_header_rejects_truncated_file() {
    use flm_safetensors::header::Header;
    let bytes = [0u8; 7];
    let err = Header::parse(&bytes, bytes.len()).expect_err("file < 8 bytes must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_header_longer_than_file() {
    use flm_safetensors::header::Header;
    let mut bytes = vec![0u8; 20];
    let header_len: u64 = 1000;
    bytes[0..8].copy_from_slice(&header_len.to_le_bytes());
    let err = Header::parse(&bytes, bytes.len()).expect_err("header extending past file must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_header_exceeding_max_limit() {
    use flm_safetensors::{MAX_HEADER_BYTES, header::Header};
    let mut bytes = vec![0u8; 16];
    let header_len: u64 = (MAX_HEADER_BYTES as u64) + 1;
    bytes[0..8].copy_from_slice(&header_len.to_le_bytes());
    let err = Header::parse(&bytes, usize::MAX).expect_err("header exceeding max must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_malformed_json() {
    use flm_safetensors::header::Header;
    let malformed = "{ this is not valid json }";
    let data = create_synthetic_file(malformed, 0);
    let err = Header::parse(&data, data.len()).expect_err("malformed json must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_begin_greater_than_end() {
    use flm_safetensors::header::Header;
    let json = r#"{"t": {"dtype": "F32", "shape": [1], "data_offsets": [10, 4]}}"#;
    let data = create_synthetic_file(json, 20);
    let err = Header::parse(&data, data.len()).expect_err("begin > end must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_overlapping_tensors() {
    use flm_safetensors::header::Header;
    let json = r#"{
        "t1": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "t2": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}
    }"#;
    let data = create_synthetic_file(json, 32);
    let err = Header::parse(&data, data.len()).expect_err("overlapping tensors must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_offset_beyond_file_size() {
    use flm_safetensors::header::Header;
    let json = r#"{"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}"#;
    // Provide only 8 bytes of payload instead of required 16
    let data = create_synthetic_file(json, 8);
    let err = Header::parse(&data, data.len()).expect_err("offsets beyond file size must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_byte_size_mismatch() {
    use flm_safetensors::header::Header;
    // shape [4] of F32 requires 16 bytes, but offsets span only 8 bytes
    let json = r#"{"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}"#;
    let data = create_synthetic_file(json, 8);
    let err = Header::parse(&data, data.len()).expect_err("byte size mismatch must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_hardened_header_rejects_unsupported_dtype() {
    use flm_safetensors::header::Header;
    let json = r#"{"t": {"dtype": "FLOAT64_UNSUPPORTED", "shape": [1], "data_offsets": [0, 8]}}"#;
    let data = create_synthetic_file(json, 8);
    let err = Header::parse(&data, data.len()).expect_err("unsupported dtype must fail");
    assert!(matches!(err, flm_common::Error::Header(_)));
}

#[test]
fn test_row_bytes_error_modes() {
    let temp_path = std::env::temp_dir().join(format!(
        "test_safetensors_errors_{}.safetensors",
        std::process::id()
    ));
    let mut temp = std::fs::File::create(&temp_path).expect("create temp");
    let header_json = r#"{
        "scalar_t": {
            "dtype": "F32",
            "shape": [],
            "data_offsets": [0, 4]
        },
        "stacked_t": {
            "dtype": "U32",
            "shape": [4, 2],
            "data_offsets": [4, 36]
        }
    }"#;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;
    temp.write_all(&header_len.to_le_bytes()).unwrap();
    temp.write_all(header_bytes).unwrap();
    temp.write_all(&[0u8; 36]).unwrap();
    temp.flush().unwrap();
    drop(temp);

    let st = SafeTensors::open(&temp_path).expect("open SafeTensors");

    // Slicing scalar tensor must error
    let err_scalar = st
        .row_bytes("scalar_t", 0)
        .expect_err("scalar row_bytes should fail");
    assert!(matches!(err_scalar, flm_common::Error::Tensor(_)));

    // Out of bounds expert id (shape has 4 experts: valid 0..3, 4 is out of bounds)
    let err_oob = st
        .row_bytes("stacked_t", 4)
        .expect_err("oob expert should fail");
    assert!(matches!(err_oob, flm_common::Error::Tensor(_)));

    // Unknown tensor
    let err_unknown = st
        .row_bytes("non_existent", 0)
        .expect_err("unknown tensor should fail");
    assert!(matches!(err_unknown, flm_common::Error::Tensor(_)));
}

#[test]
fn test_unaligned_header_len_slice_casting() {
    let temp_path = std::env::temp_dir().join(format!(
        "test_safetensors_unaligned_{}.safetensors",
        std::process::id()
    ));
    let mut temp = std::fs::File::create(&temp_path).expect("create temp");

    // Construct a JSON header with an unaligned length (e.g. 105 bytes, 105 % 4 != 0)
    // 8 + 105 = 113, so payload starts at offset 113 (odd, unaligned to 4/8 bytes)
    let base_json = r#"{"__metadata__":{"pad":"12345"},"weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    let mut header_json = base_json.to_owned();
    while header_json.len().is_multiple_of(4) {
        header_json.push(' ');
    }
    let header_len = header_json.len();
    assert_ne!(
        header_len % 4,
        0,
        "header_len must not be 4-byte aligned for this test"
    );

    temp.write_all(&(header_len as u64).to_le_bytes()).unwrap();
    temp.write_all(header_json.as_bytes()).unwrap();

    let floats: [f32; 4] = [1.25, -3.5, 42.0, 0.0625];
    let float_bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    temp.write_all(&float_bytes).unwrap();
    temp.flush().unwrap();
    drop(temp);

    let st = SafeTensors::open(&temp_path).expect("open unaligned SafeTensors");
    assert_eq!(st.len(), 1);

    let typed = st
        .tensor_typed::<f32>("weight")
        .expect("tensor_typed succeeds on unaligned header");
    assert_eq!(typed.as_ref(), &floats);
}

#[test]
fn test_unaligned_advise_range() {
    let temp_path = std::env::temp_dir().join(format!(
        "test_safetensors_advise_{}.safetensors",
        std::process::id()
    ));
    let mut temp = std::fs::File::create(&temp_path).expect("create temp");
    let dummy_data = vec![0u8; 16384];
    temp.write_all(&dummy_data).unwrap();
    temp.flush().unwrap();
    drop(temp);

    let file = std::fs::File::open(&temp_path).expect("open file");
    // SAFETY: Read-only memory map for testing
    let mmap = unsafe { memmap2::Mmap::map(&file).expect("mmap") };

    // Advise an unaligned range (start = 123, end = 5000)
    let res = flm_safetensors::advise_range(&mmap, 123..5000, Advice::WillNeed);
    assert!(res.is_ok());
}

#[test]
fn test_inspect_edge0_35b_tensors() {
    let spec = flm_testkit::TinyModelSpec::default();
    assert!(spec.fits_test_bounds());
    let bytes = spec.generate_safetensors_bytes();
    let st = SafeTensors::from_bytes(&bytes).expect("open tiny model bytes");
    for k in [
        "model.word_embeddings.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.gate.weight",
    ] {
        let desc = st.desc(k).expect("expected tensor in TinyModelSpec");
        assert!(desc.byte_size() <= flm_testkit::MAX_TEST_BUFFER_BYTES);
    }
}
