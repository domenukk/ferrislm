// verification-level: V5
//! Comprehensive robustness tests.
//!
//! Asserts clean `Result::Err` handling (never panic, never segfault, never UB) for:
//! 1. Truncated safetensors files (0 bytes, partial header, partial payload)
//! 2. Overlapping / out-of-bounds byte offsets
//! 3. Missing critical tensors during model loading
//! 4. Malformed config.json (wrong architecture, invalid numbers, syntax errors)
#![cfg(test)]

use std::collections::BTreeMap;

use flm_common::Error;
use flm_model::{
    ModelConfig,
    weights::{WeightError, WeightMap},
};
use flm_safetensors::SafeTensors;
use serde_json::json;

/// Helper to generate a minimal valid safetensors file with a single dummy tensor.
fn make_safetensors_bytes(
    tensors: &[(&str, &str, Vec<usize>, usize, usize)],
    total_file_payload: usize,
) -> Vec<u8> {
    let mut header: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    header.insert("__metadata__".to_owned(), json!({"model_type": "flm-test"}));

    for (name, dtype, shape, start, end) in tensors {
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_json = match serde_json::to_string(&header) {
        Ok(json) => json,
        Err(err) => {
            tracing::error!("header serialization error: {err}");
            String::new()
        }
    };
    let header_bytes = header_json.as_bytes();
    let header_len = match u64::try_from(header_bytes.len()) {
        Ok(len) => len,
        Err(err) => {
            tracing::error!("header length conversion error: {err}");
            0
        }
    };

    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_file_payload);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.resize(out.len() + total_file_payload, 0u8);
    out
}

// =========================================================================
// Category 1: Truncated safetensors files
// =========================================================================

#[test]
fn test_robustness_truncated_safetensors_zero_bytes() {
    let empty: &[u8] = &[];
    let res = SafeTensors::from_bytes(empty);
    assert!(
        res.is_err(),
        "Zero-byte safetensors file must return clean Err"
    );
    match res.unwrap_err() {
        Error::Header(msg) => assert!(msg.contains("too small") || msg.contains("< 8")),
        other => panic!("Expected Error::Header, got {other:?}"),
    }
}

#[test]
fn test_robustness_truncated_safetensors_incomplete_length_prefix() {
    for len in 1..8 {
        let truncated = vec![0u8; len];
        let res = SafeTensors::from_bytes(&truncated);
        assert!(
            res.is_err(),
            "Buffer shorter than 8-byte prefix must return Err"
        );
    }
}

#[test]
fn test_robustness_truncated_safetensors_header_larger_than_file() {
    let mut bytes = Vec::new();
    // Claim header is 10,000 bytes long, but file only has 16 bytes total
    let declared_header_len = 10_000u64;
    bytes.extend_from_slice(&declared_header_len.to_le_bytes());
    bytes.extend_from_slice(b"{\"dummy\":1}");

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Header length exceeding file size must return clean Err"
    );
    match res.unwrap_err() {
        Error::Header(msg) => {
            assert!(msg.contains("extends beyond file") || msg.contains("exceeds"));
        }
        other => panic!("Expected Error::Header, got {other:?}"),
    }
}

#[test]
fn test_robustness_truncated_safetensors_payload_shorter_than_offsets() {
    // Header claims tensor is at offset 0..64, but file provides only 16 bytes of payload
    let bytes = make_safetensors_bytes(
        &[("test.weight", "F32", vec![4, 4], 0, 64)],
        16, // only 16 bytes payload, but 64 needed
    );

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Tensor data offset beyond total file length must return clean Err"
    );
}

#[test]
fn test_robustness_truncated_safetensors_corrupted_json() {
    let mut bytes = Vec::new();
    let malformed_json = b"{\"not_closed\": 123,";
    let header_len = malformed_json.len() as u64;
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(malformed_json);

    let res = SafeTensors::from_bytes(&bytes);
    assert!(res.is_err(), "Malformed JSON header must return clean Err");
}

// =========================================================================
// Category 2: Overlapping / out-of-bounds byte offsets
// =========================================================================

#[test]
fn test_robustness_offsets_begin_greater_than_end() {
    let bytes = make_safetensors_bytes(
        &[("bad.tensor", "F32", vec![4], 100, 50)], // 100 > 50!
        200,
    );

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Offsets with begin > end must return clean Err"
    );
    match res.unwrap_err() {
        Error::Header(msg) => assert!(msg.contains("begin") || msg.contains('>')),
        other => panic!("Expected Error::Header, got {other:?}"),
    }
}

#[test]
fn test_robustness_offsets_beyond_file_size() {
    let bytes = make_safetensors_bytes(
        &[("oob.tensor", "F32", vec![4], 100, 500)], // 500 exceeds payload 200
        200,
    );

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Offsets beyond total file size must return clean Err"
    );
}

#[test]
fn test_robustness_overlapping_tensor_ranges() {
    // Tensor A occupies bytes 0..64, Tensor B occupies bytes 32..96 (overlapping at 32..64)
    let bytes = make_safetensors_bytes(
        &[
            ("tensor.a", "F32", vec![4, 4], 0, 64),
            ("tensor.b", "F32", vec![4, 4], 32, 96),
        ],
        128,
    );

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Overlapping tensor byte ranges must return clean Err"
    );
    match res.unwrap_err() {
        Error::Header(msg) => assert!(msg.contains("Overlapping") || msg.contains("overlap")),
        other => panic!("Expected Error::Header, got {other:?}"),
    }
}

#[test]
fn test_robustness_declared_size_mismatch() {
    // Tensor claims shape [4, 4] of F32 (16 * 4 = 64 bytes), but offset is 0..32 (32 bytes)
    let bytes = make_safetensors_bytes(&[("mismatch.tensor", "F32", vec![4, 4], 0, 32)], 64);

    let res = SafeTensors::from_bytes(&bytes);
    assert!(
        res.is_err(),
        "Mismatched declared byte size must return clean Err"
    );
    match res.unwrap_err() {
        Error::Header(msg) => assert!(msg.contains("size mismatch") || msg.contains("bytes")),
        other => panic!("Expected Error::Header, got {other:?}"),
    }
}

// =========================================================================
// Category 3: Missing critical tensors in model loading
// =========================================================================

#[test]
fn test_robustness_model_loading_missing_word_embeddings() {
    let spec = flm_testkit::TinyModelSpec::default();
    let config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("Valid synthetic config");

    // Safetensors that only contains norm, missing word embeddings
    let norm_bytes = 64 * 2;
    let bytes = make_safetensors_bytes(
        &[("model.norm.weight", "BF16", vec![64], 0, norm_bytes)],
        norm_bytes,
    );
    let st = SafeTensors::from_bytes(&bytes).expect("Valid safetensors archive");

    let res = WeightMap::validate(&st, &config);
    assert!(
        res.is_err(),
        "Loading model missing word embeddings must return clean Err"
    );
    match res.unwrap_err() {
        WeightError::MissingTensor { name, reason: _ } => {
            assert_eq!(name, "model.word_embeddings.weight");
        }
        other => panic!("Expected WeightError::MissingTensor, got {other:?}"),
    }
}

#[test]
fn test_robustness_model_loading_missing_layer_attention() {
    let spec = flm_testkit::TinyModelSpec::default();
    let config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("Valid synthetic config");

    let full_bytes = spec.generate_safetensors_bytes();
    let st = SafeTensors::from_bytes(&full_bytes).expect("Valid synthetic safetensors");

    let res = WeightMap::validate(&st, &config);
    assert!(
        res.is_err(),
        "Missing attention projections must return WeightError::MissingTensor"
    );
    match res.unwrap_err() {
        WeightError::MissingTensor { name, reason: _ } => {
            assert!(
                name.contains("attention") || name.contains("proj"),
                "Expected missing attention/projection tensor, got '{name}'"
            );
        }
        other => panic!("Expected MissingTensor, got {other:?}"),
    }
}

#[test]
fn test_robustness_model_loading_missing_lm_head() {
    let spec = flm_testkit::TinyModelSpec::default();
    let config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("Valid synthetic config");

    let full_bytes = spec.generate_safetensors_bytes();
    let st = SafeTensors::from_bytes(&full_bytes).expect("Valid synthetic safetensors");

    let mut header: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut total_payload = 0;
    for (name, desc) in st.tensors() {
        if name == "lm_head.weight" {
            // Omit lm_head!
            continue;
        }
        header.insert(
            name.clone(),
            json!({
                "dtype": desc.dtype.as_safetensors_str(),
                "shape": desc.shape.as_slice(),
                "data_offsets": [desc.data_offsets.0, desc.data_offsets.1]
            }),
        );
        total_payload = total_payload.max(desc.data_offsets.1);
    }

    let header_json = serde_json::to_string(&header).unwrap();
    let header_len = header_json.len() as u64;
    let mut corrupt_bytes = Vec::new();
    corrupt_bytes.extend_from_slice(&header_len.to_le_bytes());
    corrupt_bytes.extend_from_slice(header_json.as_bytes());
    corrupt_bytes.resize(corrupt_bytes.len() + total_payload, 0u8);

    let corrupt_st = SafeTensors::from_bytes(&corrupt_bytes).unwrap();
    let res = WeightMap::validate(&corrupt_st, &config);
    assert!(
        res.is_err(),
        "Missing lm_head must return WeightError::MissingTensor"
    );
    match res.unwrap_err() {
        WeightError::MissingTensor { name, .. } => {
            assert_eq!(name, "lm_head.weight");
        }
        other => panic!("Expected MissingTensor for lm_head, got {other:?}"),
    }
}

// =========================================================================
// Category 4: Malformed config.json (wrong architecture, invalid numbers)
// =========================================================================

#[test]
fn test_robustness_config_json_wrong_architecture() {
    let raw_json = r#"{
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_experts": 8,
        "vocab_size": 256,
        "eos_token_id": 255,
        "first_k_dense_replace": 1,
        "layer_group_size": 2,
        "head_dim": 32,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "moe_intermediate_size": 128,
        "moe_shared_expert_intermediate_size": 128,
        "n_group": 2,
        "num_experts_per_tok": 2,
        "num_key_value_heads": 2,
        "qk_head_dim": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rotary_dim": 16,
        "routed_scaling_factor": 2.5,
        "score_function": "sigmoid",
        "topk_group": 2,
        "topk_method": "group_limited_greedy",
        "v_head_dim": 32
    }"#;

    let config = ModelConfig::from_json_str(raw_json).expect("Parsed config struct");
    // Verify that the architecture is indeed not an Flm / Bailing architecture:
    let is_flm_arch = config
        .architectures
        .iter()
        .any(|a| a == "FlmForCausalLM" || a == "BailingMoeForCausalLM");
    assert!(
        !is_flm_arch,
        "Wrong architecture 'LlamaForCausalLM' should not be accepted as Flm"
    );
}

#[test]
fn test_robustness_config_json_negative_numbers() {
    // Negative hidden_size must fail deserialization because hidden_size is usize
    let bad_json = r#"{
        "hidden_size": -64,
        "vocab_size": 256,
        "num_hidden_layers": 2
    }"#;

    let res = ModelConfig::from_json_str(bad_json);
    assert!(
        res.is_err(),
        "Negative integer for unsigned field must return clean Err"
    );
    match res.unwrap_err() {
        Error::Json(e) => assert!(e.to_string().contains("invalid")),
        Error::Config(msg) => assert!(msg.contains("invalid")),
        other => panic!("Expected Error::Json or Error::Config, got {other:?}"),
    }
}

#[test]
fn test_robustness_config_json_string_instead_of_number() {
    let bad_json = r#"{
        "hidden_size": "sixty-four",
        "vocab_size": 256,
        "num_hidden_layers": 2
    }"#;

    let res = ModelConfig::from_json_str(bad_json);
    assert!(
        res.is_err(),
        "String value for numeric field must return clean Err"
    );
    match res.unwrap_err() {
        Error::Json(_) | Error::Config(_) => (),
        other => panic!("Expected Error::Json or Error::Config, got {other:?}"),
    }
}

#[test]
fn test_robustness_config_json_missing_required_fields() {
    let incomplete_json = r#"{
        "hidden_size": 64
    }"#;

    let res = ModelConfig::from_json_str(incomplete_json);
    assert!(
        res.is_err(),
        "Config missing required fields must return clean Err"
    );
    match res.unwrap_err() {
        Error::Json(e) => assert!(e.to_string().contains("missing field")),
        Error::Config(msg) => assert!(msg.contains("missing field")),
        other => panic!("Expected Error::Json or Error::Config, got {other:?}"),
    }
}

#[test]
fn test_robustness_config_json_truncated_syntax_error() {
    let broken_json = r#"{"hidden_size": 64, "vocab_size": "#;

    let res = ModelConfig::from_json_str(broken_json);
    assert!(
        res.is_err(),
        "Truncated JSON syntax error must return clean Err"
    );
}
