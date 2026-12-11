// verification-level: V1
//! Fuzz and untrusted boundary verification for `flm-safetensors` (`docs/security_model.md` §2, §7, L25.10, L25.11).
#![cfg(test)]

use flm_common::Error;
use flm_safetensors::{MAX_HEADER_BYTES, SafeTensors, header::Header};

fn build_raw_safetensors(header_json: &str, payload_len: usize) -> Vec<u8> {
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;
    let mut data = Vec::with_capacity(8 + header_bytes.len() + payload_len);
    data.extend_from_slice(&header_len.to_le_bytes());
    data.extend_from_slice(header_bytes);
    data.resize(8 + header_bytes.len() + payload_len, 0u8);
    data
}

use fast_rands::{Rand, RomuDuoJrRand};
use flm_testkit::rng::fill_bytes;

#[test]
fn fuzz_safetensors_header() {
    let mut rng = RomuDuoJrRand::with_seed(0x4242_1337_0102_0304);

    // 1. Fuzz on purely random byte sequences of various lengths
    let test_lengths = [0, 1, 7, 8, 9, 15, 16, 32, 64, 128, 512, 1024, 4096, 16384];
    for &len in &test_lengths {
        for _ in 0..20 {
            let mut buf = vec![0u8; len];
            fill_bytes(&mut rng, &mut buf);
            let total_file_len = if len == 0 {
                0
            } else {
                rng.below_or_zero(len.saturating_mul(2))
            };
            let res = Header::parse(&buf, total_file_len);
            if let Err(err) = res {
                assert!(matches!(err, Error::Header(_)));
            }
        }
    }

    // 2. Fuzz with structured mutations on a valid header template
    let valid_base = r#"{"__metadata__":{"model_type":"flm"},"tensor_a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let base_file = build_raw_safetensors(valid_base, 16);
    assert!(Header::parse(&base_file, base_file.len()).is_ok());

    for _ in 0..500 {
        let mut mutated = base_file.clone();
        let num_mutations = rng.between(1, 5);
        for _ in 0..num_mutations {
            let idx = rng.below_or_zero(mutated.len());
            if let Some(byte_ref) = mutated.get_mut(idx) {
                let [byte_val, ..] = rng.next().to_le_bytes();
                *byte_ref = byte_val;
            }
        }
        let total_len = mutated.len();
        let res = Header::parse(&mutated, total_len);
        if let Err(err) = res {
            assert!(matches!(err, Error::Header(_)));
        }
    }

    // 3. Fuzz pathological and adversarial JSON structures
    let adversarial_payloads = [
        "",
        "{",
        "}",
        "[]",
        r#""string_root""#,
        "12345",
        "true",
        "null",
        r#"{"__metadata__": null}"#,
        r#"{"tensor": null}"#,
        r#"{"tensor": {"dtype": null, "shape": null, "data_offsets": null}}"#,
        r#"{"tensor": {"dtype": "F32", "shape": ["not_a_number"], "data_offsets": [0, 4]}}"#,
        r#"{"tensor": {"dtype": "F32", "shape": [1], "data_offsets": "not_a_tuple"}}"#,
        r#"{"tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}"#,
        r#"{"tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4, 8]}}"#,
        r#"{"": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}}"#,
        r#"{"nested": {"deep": {"deeper": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}}}"#,
    ];

    for payload in adversarial_payloads {
        let file_bytes = build_raw_safetensors(payload, 32);
        let res = Header::parse(&file_bytes, file_bytes.len());
        if let Err(err) = res {
            assert!(matches!(err, Error::Header(_)));
        }
    }
}

#[test]
fn test_header_offsets_reject_overflow() {
    // 1. begin > end
    let json_inverted = r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [16, 4]}}"#;
    let file = build_raw_safetensors(json_inverted, 32);
    let err = Header::parse(&file, file.len()).expect_err("begin > end must error");
    assert!(matches!(err, Error::Header(_)));
    assert!(err.to_string().contains("begin > end"));

    // 2. Offsets exceeding total file length
    let json_oob = r#"{"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}"#;
    let file_too_short = build_raw_safetensors(json_oob, 8);
    let err_oob = Header::parse(&file_too_short, file_too_short.len())
        .expect_err("offset beyond file must error");
    assert!(matches!(err_oob, Error::Header(_)));
    assert!(err_oob.to_string().contains("extends beyond file bounds"));

    // 3. Overlapping tensor intervals
    let json_overlap = r#"{
        "w1": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "w2": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}
    }"#;
    let file_overlap = build_raw_safetensors(json_overlap, 32);
    let err_overlap = Header::parse(&file_overlap, file_overlap.len())
        .expect_err("overlapping tensors must error");
    assert!(matches!(err_overlap, Error::Header(_)));
    assert!(err_overlap.to_string().contains("Overlapping"));

    // 4. Header length exceeding MAX_HEADER_BYTES
    let mut header_len_overflow = vec![0u8; 16];
    let bad_len = (MAX_HEADER_BYTES as u64).saturating_add(1);
    header_len_overflow[0..8].copy_from_slice(&bad_len.to_le_bytes());
    let err_max = Header::parse(&header_len_overflow, usize::MAX)
        .expect_err("header exceeding max must error");
    assert!(matches!(err_max, Error::Header(_)));
    assert!(err_max.to_string().contains("exceeds maximum allowed size"));

    // 5. Header length claims to be larger than the file length
    let mut header_past_eof = vec![0u8; 16];
    let bad_len_eof: u64 = 1024;
    header_past_eof[0..8].copy_from_slice(&bad_len_eof.to_le_bytes());
    let err_eof =
        Header::parse(&header_past_eof, 16).expect_err("header extending beyond file must error");
    assert!(matches!(err_eof, Error::Header(_)));
}

#[test]
fn test_shape_mismatch_is_typed_error() {
    let tensor_name = "model.layers.0.mlp.experts.gate_proj.weight";
    let json_mismatch = format!(
        r#"{{"{tensor_name}": {{"dtype": "U32", "shape": [128, 512, 192], "data_offsets": [0, 37]}}}}"#
    );
    let file = build_raw_safetensors(&json_mismatch, 37);
    let err = Header::parse(&file, file.len()).expect_err("shape mismatch must fail");

    assert!(matches!(err, Error::Header(_)));
    let err_msg = err.to_string();
    assert!(
        err_msg.contains(tensor_name),
        "Error message '{err_msg}' must name the mismatched tensor '{tensor_name}'"
    );
    assert!(
        err_msg.contains("Byte size mismatch"),
        "Error message '{err_msg}' must indicate byte size mismatch"
    );

    let open_res = SafeTensors::from_bytes(&file);
    assert!(open_res.is_err());
    let open_err = open_res.unwrap_err();
    assert!(open_err.to_string().contains(tensor_name));
}
