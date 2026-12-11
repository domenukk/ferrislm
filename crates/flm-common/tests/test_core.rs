// verification-level: V5
//! Comprehensive integration tests for `flm-common`.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{DType, GenerationConfig, ParseDigestError, Shape, TensorDesc, WeightDigest};

#[test]
fn test_shape_ranks_and_strides() {
    // 0-D (Scalar)
    let s0 = Shape::empty();
    assert_eq!(s0.rank(), 0);
    assert_eq!(s0.numel(), Ok(1));
    let empty_usize: &[usize] = &[];
    assert_eq!(s0.as_slice(), empty_usize);
    assert_eq!(
        s0.strides().expect("scalar strides").as_slice(),
        empty_usize
    );

    // 1-D
    let s1 = Shape::new(&[42]).expect("1D shape");
    assert_eq!(s1.rank(), 1);
    assert_eq!(s1.numel(), Ok(42));
    assert_eq!(s1.as_slice(), &[42]);
    assert_eq!(s1.strides().expect("1D strides").as_slice(), &[1]);
    assert_eq!(s1[0], 42);

    // 2-D
    let s2 = Shape::new(&[7, 13]).expect("2D shape");
    assert_eq!(s2.rank(), 2);
    assert_eq!(s2.numel(), Ok(91));
    assert_eq!(s2.as_slice(), &[7, 13]);
    assert_eq!(s2.strides().expect("2D strides").as_slice(), &[13, 1]);

    // 3-D
    let s3 = Shape::new(&[2, 5, 11]).expect("3D shape");
    assert_eq!(s3.rank(), 3);
    assert_eq!(s3.numel(), Ok(110));
    assert_eq!(s3.strides().expect("3D strides").as_slice(), &[55, 11, 1]);

    // 4-D
    let s4 = Shape::new(&[2, 3, 4, 5]).expect("4D shape");
    assert_eq!(s4.rank(), 4);
    assert_eq!(s4.numel(), Ok(120));
    assert_eq!(
        s4.strides().expect("4D strides").as_slice(),
        &[60, 20, 5, 1]
    );

    // 6-D (Max inline dims)
    let s6 = Shape::new(&[1, 2, 3, 4, 5, 6]).expect("6D shape");
    assert_eq!(s6.rank(), 6);
    assert_eq!(s6.numel(), Ok(720));

    // 7-D exceeds MAX_DIMS -> must fail
    let err7 = Shape::new(&[1, 2, 3, 4, 5, 6, 7]).expect_err("7D must fail");
    assert_eq!(
        err7,
        flm_common::ShapeError::TooManyDimensions { actual: 7, max: 6 }
    );
}

#[test]
fn test_shape_serde_roundtrip() {
    let s = Shape::new(&[128, 512, 192]).expect("shape");
    let json = serde_json::to_string(&s).expect("serialize shape");
    assert_eq!(json, "[128,512,192]");

    let deserialized: Shape = serde_json::from_str(&json).expect("deserialize shape");
    assert_eq!(s, deserialized);

    // Deserialize invalid length array (> 6 dims)
    let invalid_json = "[1, 2, 3, 4, 5, 6, 7]";
    let err: Result<Shape, _> = serde_json::from_str(invalid_json);
    assert!(err.is_err());
}

#[test]
fn test_dtype_properties() {
    let cases = [
        (DType::F32, 4, "F32"),
        (DType::F16, 2, "F16"),
        (DType::BF16, 2, "BF16"),
        (DType::U32, 4, "U32"),
        (DType::I32, 4, "I32"),
        (DType::U8, 1, "U8"),
    ];

    for (dt, size, name) in cases {
        assert_eq!(dt.size_bytes(), size);
        assert_eq!(dt.as_safetensors_str(), name);
        assert_eq!(DType::from_safetensors_str(name), Some(dt));
    }

    assert_eq!(DType::from_safetensors_str("INVALID"), None);
}

#[test]
fn test_tensor_desc_calculations() {
    let desc = TensorDesc::new(
        "model.layers.1.mlp.experts.gate_proj.weight",
        DType::U32,
        Shape::new(&[128, 512, 192]).expect("shape"),
        (1000, 1000 + 128 * 512 * 192 * 4),
    );

    assert_eq!(desc.numel(), Ok(128 * 512 * 192));
    assert_eq!(desc.byte_size(), 128 * 512 * 192 * 4);
    assert_eq!(desc.expected_byte_size(), Ok(128 * 512 * 192 * 4));
    assert_eq!(desc.data_range(), 1000..1000 + 128 * 512 * 192 * 4);
}

#[test]
fn test_shape_integer_overflow() {
    let overflow_shape = Shape::new(&[usize::MAX, 2]).expect("valid 2D shape");
    assert_eq!(
        overflow_shape.numel(),
        Err(flm_common::ShapeError::NumelOverflow)
    );

    let stride_overflow = Shape::new(&[2, usize::MAX]).expect("valid 2D shape");
    assert_eq!(
        stride_overflow.strides(),
        Err(flm_common::ShapeError::StrideOverflow { dim: 0 })
    );

    let byte_overflow = Shape::new(&[usize::MAX]).expect("valid 1D shape");
    assert_eq!(
        byte_overflow.byte_size(2),
        Err(flm_common::ShapeError::ByteSizeOverflow {
            numel: usize::MAX,
            element_size: 2,
        })
    );
}

#[test]
fn test_parse_real_generation_config() {
    let gen_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/generation_config.json");
    if !gen_path.exists() {
        eprintln!("Skipping generation_config test: {gen_path:?} does not exist");
        return;
    }

    let gen_config =
        GenerationConfig::from_file(&gen_path).expect("Failed to parse generation_config.json");
    assert!((gen_config.temperature - 1.0).abs() < f64::EPSILON);
    assert!((gen_config.top_p - 0.95).abs() < 1e-6);
    assert_eq!(gen_config.top_k, 20);
}

#[test]
fn test_weight_digest_properties_and_serde() {
    // Default and Zero sentinels
    assert_eq!(WeightDigest::DEFAULT.as_bytes(), &[0xAA; 32]);
    assert_eq!(WeightDigest::ZERO.as_bytes(), &[0x00; 32]);
    assert_eq!(WeightDigest::default(), WeightDigest::ZERO);

    // Const constructor and roundtrips
    let raw = [0x42u8; 32];
    let digest = WeightDigest::new(raw);
    assert_eq!(digest.into_inner(), raw);
    assert_eq!(*digest, raw);
    assert_eq!(<WeightDigest as AsRef<[u8; 32]>>::as_ref(&digest), &raw);
    assert_eq!(<WeightDigest as AsRef<[u8]>>::as_ref(&digest), &raw[..]);

    // Hex representation
    let hex_bytes = digest.to_hex();
    assert_eq!(hex_bytes.len(), 64);
    let hex_str = std::str::from_utf8(&hex_bytes).expect("valid utf8");
    assert_eq!(hex_str, "42".repeat(32));

    let hex_upper = digest.to_hex_upper();
    let hex_upper_str = std::str::from_utf8(&hex_upper).expect("valid utf8");
    assert_eq!(hex_upper_str, "42".repeat(32));

    // Display and LowerHex formatting
    assert_eq!(format!("{digest}"), hex_str);
    assert_eq!(format!("{digest:x}"), hex_str);
    assert_eq!(format!("{digest:X}"), hex_upper_str);

    // Parsing
    let parsed = WeightDigest::parse_hex(hex_str).expect("parsed hex");
    assert_eq!(parsed, digest);

    let parsed_upper =
        WeightDigest::parse_hex(&"42".repeat(32).to_ascii_uppercase()).expect("parsed uppercase");
    assert_eq!(parsed_upper, digest);

    let parsed_from_str: WeightDigest = hex_str.parse().expect("from_str");
    assert_eq!(parsed_from_str, digest);

    // Parse errors
    let err_len = WeightDigest::parse_hex("abcd");
    assert_eq!(
        err_len,
        Err(ParseDigestError::InvalidLength {
            expected: 64,
            actual: 4,
        })
    );

    let mut invalid_char_str = "0".repeat(64);
    invalid_char_str.replace_range(10..11, "g");
    let err_char = WeightDigest::parse_hex(&invalid_char_str);
    assert_eq!(
        err_char,
        Err(ParseDigestError::InvalidHex {
            char: 'g',
            index: 10,
        })
    );

    // Serde JSON string roundtrip
    let json = serde_json::to_string(&digest).expect("serialize json");
    assert_eq!(json, format!("\"{hex_str}\""));
    let de_digest: WeightDigest = serde_json::from_str(&json).expect("deserialize json");
    assert_eq!(de_digest, digest);

    // Serde JSON array-of-bytes compatibility
    let json_seq = serde_json::to_string(&raw).expect("serialize seq");
    let de_from_seq: WeightDigest = serde_json::from_str(&json_seq).expect("deserialize from seq");
    assert_eq!(de_from_seq, digest);
}
