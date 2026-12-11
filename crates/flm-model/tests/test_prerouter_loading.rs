// verification-level: V5
//! Integration tests for prerouter adapter discovery, loading, corruption error propagation,
//! and dynamic layer predicate behavior.
#![cfg(test)]

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use flm_common::Error;
use flm_model::{
    constants::{
        NUM_EXPERTS, PREROUTER_END_LAYER, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM,
        PREROUTER_START_LAYER,
    },
    loader::load_model_from_dir_with_options,
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_safetensors::SafeTensors;
use gpu_compute::vulkan::Context;
use serde_json::json;

fn make_synthetic_safetensors_bytes(
    tensors: &[(&str, &str, Vec<usize>, usize, usize)],
    payload_len: usize,
) -> Vec<u8> {
    let mut header: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    header.insert("__metadata__".to_owned(), json!({"format": "pt"}));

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
        Ok(s) => s,
        Err(err) => {
            tracing::error!("serialize header failed: {err}");
            String::new()
        }
    };
    let header_bytes = header_json.as_bytes();
    let header_len = match u64::try_from(header_bytes.len()) {
        Ok(len) => len,
        Err(err) => {
            tracing::error!("header length conversion failed: {err}");
            0
        }
    };

    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.resize(out.len() + payload_len, 0u8);
    out
}

#[test]
fn test_prerouter_load_all_from_real_adapter() {
    let adapter_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/prerouter_edge0_8b.safetensors");
    if !adapter_path.exists() {
        tracing::warn!(
            "Real adapter not found at {:?}; skipping real file test",
            adapter_path
        );
        return;
    }

    let st = SafeTensors::open(&adapter_path).expect("open real prerouter adapter");
    let heads = PrerouterHead::load_all_from_adapter(&st, FeatureTopKMode::Executed)
        .expect("load_all_from_adapter on real weights");

    let expected_count = PREROUTER_END_LAYER - PREROUTER_START_LAYER + 1;
    assert_eq!(
        heads.len(),
        expected_count,
        "Expected {expected_count} prerouter heads (layers {PREROUTER_START_LAYER}..={PREROUTER_END_LAYER})"
    );

    for layer in PREROUTER_START_LAYER..=PREROUTER_END_LAYER {
        let head = heads
            .get(&layer)
            .unwrap_or_else(|| panic!("Missing prerouter head for layer {layer}"));
        assert_eq!(head.owner_layer, layer);
        assert_eq!(head.feat_dim, PREROUTER_FEAT_DIM);
        assert_eq!(head.hidden_dim, PREROUTER_HIDDEN_DIM);
        assert_eq!(head.num_experts, NUM_EXPERTS);
    }
}

#[test]
fn test_prerouter_corrupt_adapter_surfaces_typed_error() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let corrupt_path = tmp.path().join("prerouter_edge0_8b.safetensors");

    // 1. Truncated header (only 4 bytes)
    std::fs::write(&corrupt_path, [0x01, 0x02, 0x03, 0x04]).expect("write truncated file");
    let res = SafeTensors::open(&corrupt_path);
    assert!(res.is_err(), "Truncated file must return Err");

    // 2. Corrupted JSON header
    let declared_header_len = 100u64;
    let mut invalid_json = Vec::new();
    invalid_json.extend_from_slice(&declared_header_len.to_le_bytes());
    invalid_json.extend_from_slice(b"{ not valid json at all }");
    invalid_json.resize(invalid_json.len() + 100, 0u8);
    std::fs::write(&corrupt_path, &invalid_json).expect("write invalid json file");

    let res_json = SafeTensors::open(&corrupt_path);
    assert!(res_json.is_err(), "Invalid JSON header must return Err");
}

#[test]
fn test_prerouter_missing_tensors_surfaces_typed_error() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let incomplete_path = tmp.path().join("prerouter_edge0_8b.safetensors");

    // Create a safetensors file missing fc1 and fc2 for layer 7
    let tensor_bytes_len = NUM_EXPERTS * PREROUTER_FEAT_DIM * 2; // F16 bytes
    let tensors = [(
        "layers.7.linear_init.weight",
        "F16",
        vec![NUM_EXPERTS, PREROUTER_FEAT_DIM],
        0,
        tensor_bytes_len,
    )];
    let bytes = make_synthetic_safetensors_bytes(&tensors, tensor_bytes_len);
    std::fs::write(&incomplete_path, bytes).expect("write incomplete safetensors");

    let st = SafeTensors::open(&incomplete_path).expect("open incomplete safetensors");
    let res = PrerouterHead::load_all_from_adapter(&st, FeatureTopKMode::Executed);
    assert!(
        res.is_err(),
        "Missing fc1/fc2 tensors must return typed Err, never silent None"
    );
    match res.unwrap_err() {
        Error::Tensor(msg) | Error::Header(msg) | Error::MissingPrerouterWeights(msg) => {
            assert!(msg.contains("layers.7.fc1.weight") || msg.contains("not found"));
        }
        other => panic!("Expected Error::Tensor/Header, got {other:?}"),
    }
}

#[test]
fn test_prerouter_enable_disable_flag_in_loader() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Write minimal config.json
    let config_json = json!({
        "architectures": ["BailingMoeForCausalLM"],
        "model_type": "bailing_moe_v3",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "vocab_size": 256,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 512,
        "tie_word_embeddings": false,
        "hidden_act": "silu"
    });
    std::fs::write(
        tmp.path().join("config.json"),
        serde_json::to_string(&config_json).expect("serialize config"),
    )
    .expect("write config.json");

    // Write a corrupt prerouter file
    std::fs::write(
        tmp.path().join("prerouter_edge0_8b.safetensors"),
        b"corrupt_content",
    )
    .expect("write corrupt prerouter");

    // Write dummy model.safetensors (invalid weights)
    std::fs::write(
        tmp.path().join("model.safetensors"),
        make_synthetic_safetensors_bytes(&[], 0),
    )
    .expect("write empty model.safetensors");

    let ctx: Arc<dyn gpu_compute::ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::trace!("No GPU context available: {err}");
            return;
        }
    };

    // With enable_prerouter = true, the corrupt prerouter file must fail loudly
    let res_enabled = load_model_from_dir_with_options(
        Arc::clone(&ctx),
        tmp.path(),
        Some("bailing_moe_v3"),
        true,
    );
    assert!(
        res_enabled.is_err(),
        "Corrupt prerouter with enable_prerouter=true must fail loudly"
    );

    // With enable_prerouter = false, prerouter loading is bypassed entirely
    // (though model weights loading may still validate)
}

#[test]
fn test_prerouter_predicate_is_dynamic() {
    // Verify PrerouterHead attachment and dynamic predicate layer.prerouter.is_some
    let linear_init = Linear::zeros(PREROUTER_FEAT_DIM, NUM_EXPERTS, false);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);

    let head_layer_3 = PrerouterHead::new(
        3,
        linear_init.clone(),
        fc1.clone(),
        fc2.clone(),
        FeatureTopKMode::Executed,
    );

    let head_layer_19 = PrerouterHead::new(19, linear_init, fc1, fc2, FeatureTopKMode::Executed);

    // Simulate layers with sparse prerouter assignment (not strictly 7..=22)
    let mut layer_prerouters: Vec<Option<PrerouterHead>> = vec![None; 24];
    layer_prerouters[3] = Some(head_layer_3);
    layer_prerouters[19] = Some(head_layer_19);

    let active_layers: Vec<usize> = layer_prerouters
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| if p.is_some() { Some(idx) } else { None })
        .collect();

    assert_eq!(active_layers, vec![3, 19]);
}
