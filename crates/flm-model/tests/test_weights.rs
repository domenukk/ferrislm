// verification-level: V5
//! Tests for `WeightMap` and checkpoint validation against Flm-8B.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{DType, Shape};
use flm_model::{ModelConfig, weights::WeightMap};
use flm_safetensors::SafeTensors;

fn get_model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b")
}

#[test]
fn test_weight_map_validation_against_real_checkpoint() {
    let temp_dir = tempfile::tempdir().expect("must create temp dir for tiny model");
    let real_dir = get_model_dir();
    let use_real =
        flm_testkit::real_weights_enabled() && real_dir.join("model.safetensors").exists();
    let model_dir = if use_real {
        real_dir
    } else {
        let spec = flm_testkit::tiny::TinyBailingSpec {
            num_layers: 24,
            hidden_size: 1536,
            ..Default::default()
        };
        spec.create_in_dir(temp_dir.path()).unwrap()
    };

    let config_path = model_dir.join("config.json");
    let model_path = model_dir.join("model.safetensors");

    let config = ModelConfig::from_file(&config_path).expect("Must parse config.json");
    let safetensors = SafeTensors::open(&model_path).expect("Must open model.safetensors");

    let weight_map = WeightMap::validate(&safetensors, &config)
        .expect("Startup weight validation must succeed on real model.safetensors");

    // Check resolution of canonical and logical names
    assert_eq!(
        weight_map.resolve("model.norm.weight"),
        Some("model.norm.weight")
    );
    assert_eq!(weight_map.resolve("norm.weight"), Some("model.norm.weight"));
    assert_eq!(
        weight_map.resolve("embed_tokens.weight"),
        Some("model.word_embeddings.weight")
    );
    assert_eq!(
        weight_map.resolve("layer[0].input_layernorm.weight"),
        Some("model.layers.0.input_layernorm.weight")
    );
    assert_eq!(
        weight_map.resolve("layer[3].attention.dense.weight"),
        Some("model.layers.3.attention.dense.weight")
    );
    assert_eq!(
        weight_map.resolve("layer[3].attn.dense.weight"),
        Some("model.layers.3.attention.dense.weight")
    );
    assert_eq!(
        weight_map.resolve("layer[1].mlp.experts.gate_proj.weight"),
        Some("model.layers.1.mlp.experts.gate_proj.weight")
    );
    assert_eq!(
        weight_map.resolve("layer[1].mlp.gate.weight"),
        Some("model.layers.1.mlp.gate.weight")
    );
}

#[test]
fn test_trap_t10_router_is_plain_bf16_not_quantised() {
    let temp_dir = tempfile::tempdir().expect("must create temp dir for tiny model");
    let real_dir = get_model_dir();
    let use_real =
        flm_testkit::real_weights_enabled() && real_dir.join("model.safetensors").exists();
    let model_dir = if use_real {
        real_dir
    } else {
        let spec = flm_testkit::tiny::TinyBailingSpec {
            num_layers: 24,
            hidden_size: 1536,
            ..Default::default()
        };
        spec.create_in_dir(temp_dir.path()).unwrap()
    };

    let model_path = model_dir.join("model.safetensors");

    let safetensors = SafeTensors::open(&model_path).expect("Must open model.safetensors");

    // Check all 23 MoE layers: router gate.weight MUST be plain BF16
    for l in 1..24 {
        let key = format!("model.layers.{l}.mlp.gate.weight");
        let desc = safetensors
            .desc(&key)
            .unwrap_or_else(|| panic!("Missing {key}"));

        assert_eq!(
            desc.dtype,
            DType::BF16,
            "Trap T10: router '{key}' must be BF16, found {:?}",
            desc.dtype
        );
        assert_eq!(
            desc.shape,
            Shape::from([128, 1536]),
            "Trap T10: router '{key}' shape must be [128, 1536]"
        );
    }
}

#[test]
fn test_dead_pregate_tensors_skipped_by_weight_map() {
    let model_dir = get_model_dir();
    let config_path = model_dir.join("config.json");

    if !config_path.exists() {
        return;
    }

    let config = ModelConfig::from_file(&config_path).expect("Must parse config.json");
    let expected =
        WeightMap::expected_tensors_for_config(&config).expect("Must resolve expected tensors");

    // Assert that NONE of the 66 dead in-checkpoint mlp.pregate.* tensors are expected
    for exp in &expected {
        let name = &exp.name;
        assert!(
            !exp.name.contains("pregate"),
            "Dead checkpoint pregate tensor '{name}' must not be in expected tensors (L4.11)"
        );
    }
}

#[test]
fn test_unsupported_architecture_fails_loudly() {
    let unknown_arch = flm_common::ArchId::new("unknown_nonexistent_architecture");
    let res = WeightMap::resolve_namer(unknown_arch);
    assert!(
        res.is_err(),
        "WeightMap::resolve_namer must fail loudly with typed ModelError for unsupported architectures"
    );
    match res.unwrap_err() {
        flm_model::ModelError::UnsupportedArchitecture(arch) => {
            assert_eq!(arch, unknown_arch);
        }
        other => panic!("Expected ModelError::UnsupportedArchitecture, got {other:?}"),
    }
}
