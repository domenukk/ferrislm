// verification-level: V5
//! Architecture registry adversarial tests (L12.10–L12.16, L12.17–L12.21).
#![cfg(test)]

use std::{collections::HashSet, path::PathBuf};

use flm_common::{ArchId, ModelSpec};
use flm_model::{
    WeightMap,
    arch::{
        ArchError, ArchRegistry, Architecture, BailingArch, BailingNamer, Confidence, Detection,
        RejectReason, TensorNamer, TensorRole, WeightPart,
    },
};
use flm_safetensors::SafeTensors;

fn base_bailing_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["BailingMoeV3ForCausalLM"],
        "hidden_size": 1536,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "vocab_size": 157_184,
        "head_dim": 128,
        "hidden_act": "silu",
        "intermediate_size": 4608,
        "eos_token_id": 156_895,
        "first_k_dense_replace": 1,
        "layer_group_size": 4,
        "max_position_embeddings": 131_072,
        "moe_intermediate_size": 512,
        "moe_shared_expert_intermediate_size": 512,
        "n_group": 8,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_key_value_heads": 16,
        "qk_head_dim": 192,
        "rms_norm_eps": 1e-6,
        "rope_theta": 6_000_000.0,
        "rotary_dim": 64,
        "routed_scaling_factor": 2.5,
        "score_function": "sigmoid",
        "topk_group": 4,
        "topk_method": "noaux_tc",
        "v_head_dim": 128
    })
}

#[test]
fn test_exact_match_bailing() {
    let json = base_bailing_config();

    let arch = ArchRegistry::resolve(None, &json).expect("bailing config should resolve");
    assert_eq!(arch.id(), ArchId::BAILING);

    let detection = arch.detect(&json);
    assert_eq!(detection, Detection::Claim(Confidence::Exact));

    let spec = arch.spec(&json).expect("spec should succeed");
    assert_eq!(spec.dims.hidden_size, 1536);
    assert_eq!(spec.dims.num_hidden_layers, 24);

    let namer = arch.namer();
    let expected = WeightMap::expected_tensors(&spec, namer);
    assert_eq!(expected.len(), 1130);
}

#[test]
fn test_real_model_config_resolution() {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if !config_path.exists() {
        return;
    }

    let config_bytes = std::fs::read(&config_path).expect("read real config.json");
    let json: serde_json::Value =
        serde_json::from_slice(&config_bytes).expect("parse real config.json");

    let arch = ArchRegistry::resolve(None, &json).expect("resolve real config.json");
    assert_eq!(arch.id(), ArchId::BAILING);

    let spec = arch.spec(&json).expect("spec on real config");
    assert_eq!(spec.dims.hidden_size, 1536);
    assert_eq!(spec.layers.len(), 24);

    let tensors = WeightMap::expected_tensors(&spec, arch.namer());
    // 1 embedding + 1 norm + 1 lm_head + 21 layer 0 dense + 23 MoE layers * 48 = 1130
    assert_eq!(tensors.len(), 1130);
}

#[test]
fn test_explicit_arch_selection() {
    let json = base_bailing_config();

    // Explicit valid architecture alias "bailing"
    let arch = ArchRegistry::resolve(Some("bailing"), &json).expect("explicit arch found");
    assert_eq!(arch.id(), ArchId::BAILING);

    // Explicit valid architecture canonical "bailing_moe_v3"
    let arch_v3 =
        ArchRegistry::resolve(Some("bailing_moe_v3"), &json).expect("explicit arch found");
    assert_eq!(arch_v3.id(), ArchId::BAILING);

    // Explicit invalid architecture
    let err = ArchRegistry::resolve(Some("nonexistent_arch"), &json).unwrap_err();
    match err {
        ArchError::ExplicitArchNotFound {
            requested,
            available,
        } => {
            assert_eq!(requested, "nonexistent_arch");
            assert!(available.contains(&ArchId::BAILING));
        }
        _ => panic!("Expected ExplicitArchNotFound, got: {err:?}"),
    }
}

/// Mock architecture adapter that always claims `Confidence::Exact` for testing L12.12.
#[derive(Debug)]
struct MockConflictingExactArch;

impl Architecture for MockConflictingExactArch {
    fn id(&self) -> ArchId {
        ArchId::new("mock_conflicting_exact")
    }

    fn detect(&self, _config_json: &serde_json::Value) -> Detection {
        Detection::Claim(Confidence::Exact)
    }

    fn spec(&self, config_json: &serde_json::Value) -> Result<ModelSpec, ArchError> {
        BailingArch.spec(config_json)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &BailingNamer
    }
}

/// L12.12: Two `Confidence::Exact` claims must return `Err(ArchError::MultipleExactMatches)`.
#[test]
fn test_l12_12_multiple_exact_matches() {
    let json = base_bailing_config();
    let conflicting_arch = MockConflictingExactArch;
    let adapters: [&(dyn Architecture + '_); 2] = [&BailingArch, &conflicting_arch];

    let err = ArchRegistry::resolve_with_adapters(None, &json, &adapters).unwrap_err();
    match err {
        ArchError::MultipleExactMatches(matches) => {
            assert_eq!(matches.len(), 2);
            assert!(matches.contains(&ArchId::BAILING));
            assert!(matches.contains(&MockConflictingExactArch.id()));
        }
        _ => panic!("Expected MultipleExactMatches, got: {err:?}"),
    }
}

/// Mock architecture adapter that rejects with a specific reason for testing L12.13.
#[derive(Debug)]
struct MockRejectingArch {
    id: ArchId,
    reason: RejectReason,
}

impl Architecture for MockRejectingArch {
    fn id(&self) -> ArchId {
        self.id
    }

    fn detect(&self, _config_json: &serde_json::Value) -> Detection {
        Detection::Reject(self.reason.clone())
    }

    fn spec(&self, config_json: &serde_json::Value) -> Result<ModelSpec, ArchError> {
        BailingArch.spec(config_json)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &BailingNamer
    }
}

/// L12.13: An unrecognised `config.json` fails to load with a list of what each adapter rejected and why.
#[test]
fn test_l12_13_unrecognised_config_fails_with_rejection_reasons() {
    let json = serde_json::json!({
        "architectures": ["UnknownForeignModelForCausalLM"],
        "hidden_size": 2048
    });

    // 1. Built-in registry with adapter rejections
    let err = ArchRegistry::resolve(None, &json).unwrap_err();
    match err {
        ArchError::NoAdapterMatched(rejections) => {
            assert_eq!(rejections.len(), ArchRegistry::builtin().len());
            let bailing = rejections
                .iter()
                .find(|(id, _)| *id == ArchId::BAILING)
                .expect("bailing adapter present in rejections");
            match &bailing.1 {
                RejectReason::MismatchedArchitecture(reason) => {
                    assert!(reason.contains("Missing 'Bailing'"));
                }
                _ => panic!("Expected MismatchedArchitecture, got: {:?}", bailing.1),
            }
        }
        _ => panic!("Expected NoAdapterMatched, got: {err:?}"),
    }

    // 2. Multi-adapter registry showing per-adapter rejection reasons
    let mock_a = MockRejectingArch {
        id: ArchId::new("mock_llama"),
        reason: RejectReason::MismatchedArchitecture("Not a Llama model".to_owned()),
    };
    let mock_b = MockRejectingArch {
        id: ArchId::new("mock_qwen"),
        reason: RejectReason::MissingRequiredField("missing qwen_field".to_owned()),
    };
    let mock_c = MockRejectingArch {
        id: ArchId::new("mock_custom"),
        reason: RejectReason::Custom("unsupported attention variant".to_owned()),
    };

    let adapters: [&(dyn Architecture + '_); 4] = [&BailingArch, &mock_a, &mock_b, &mock_c];
    let multi_err = ArchRegistry::resolve_with_adapters(None, &json, &adapters).unwrap_err();

    match multi_err {
        ArchError::NoAdapterMatched(rejections) => {
            assert_eq!(rejections.len(), 4);
            assert_eq!(rejections[0].0, ArchId::BAILING);
            assert_eq!(rejections[1].0, ArchId::new("mock_llama"));
            assert_eq!(rejections[2].0, ArchId::new("mock_qwen"));
            assert_eq!(rejections[3].0, ArchId::new("mock_custom"));

            assert_eq!(
                rejections[1].1,
                RejectReason::MismatchedArchitecture("Not a Llama model".to_owned())
            );
            assert_eq!(
                rejections[2].1,
                RejectReason::MissingRequiredField("missing qwen_field".to_owned())
            );
            assert_eq!(
                rejections[3].1,
                RejectReason::Custom("unsupported attention variant".to_owned())
            );
        }
        _ => panic!("Expected NoAdapterMatched with 4 rejections, got: {multi_err:?}"),
    }
}

/// L12.16: An unsupported config field raises `UnsupportedFeature` during `spec` rather than silently defaulting.
#[test]
fn test_l12_16_unsupported_features() {
    let test_cases = [
        ("use_nGPT", serde_json::json!(true), "true"),
        ("use_qkv_bias", serde_json::json!(true), "true"),
        ("num_nextn_predict_layers", serde_json::json!(2), "2"),
        ("use_kda_lora", serde_json::json!(true), "true"),
        ("use_mla_nope", serde_json::json!(true), "true"),
        ("mtp_use_kda", serde_json::json!(true), "true"),
        ("value_norm", serde_json::json!(true), "true"),
        ("num_kv_heads_for_linear_attn", serde_json::json!(4), "4"),
        ("scale_router_input", serde_json::json!(true), "true"),
        ("use_attention_residual", serde_json::json!(true), "true"),
        ("use_latent_moe", serde_json::json!(true), "true"),
        (
            "use_power_adaptive_activation",
            serde_json::json!(true),
            "true",
        ),
    ];

    for (field_name, field_val, expected_val_str) in test_cases {
        let mut json = base_bailing_config();
        json.as_object_mut()
            .unwrap()
            .insert(field_name.to_owned(), field_val);

        // Architecture is claimed because explicit architecture array matches Bailing
        let arch = ArchRegistry::resolve(None, &json).expect("should resolve bailing adapter");
        let err = arch.spec(&json).unwrap_err();
        match err {
            ArchError::UnsupportedFeature {
                arch: err_arch,
                feature,
                value,
            } => {
                assert_eq!(err_arch, ArchId::BAILING, "Testing field: {field_name}");
                assert_eq!(feature, field_name, "Testing field: {field_name}");
                assert_eq!(value, expected_val_str, "Testing field: {field_name}");
            }
            _ => panic!("Expected UnsupportedFeature for '{field_name}', got: {err:?}"),
        }
    }
}

/// `Ling-3.3-flash` declares the parameters of features it switches off; the reference reads them only
/// behind their switches.
#[test]
fn bailing_accepts_parameters_of_disabled_features() -> Result<(), ArchError> {
    let mut json = base_bailing_config();
    let plain = ArchRegistry::resolve(None, &json)?.spec(&json)?;
    let disabled = serde_json::json!({
        "use_attention_residual": false,
        "attention_residual_block_size": 0,
        "attn_res_split_attn_mlp": false,
        "use_latent_moe": false,
        "latent_moe_scale_factor": 4.0,
        "latent_moe_route_on_latent": false,
        "use_power_adaptive_activation": false,
        "power_adaptive_m": 2.5,
    });
    if let (Some(config), Some(extra)) = (json.as_object_mut(), disabled.as_object()) {
        config.extend(extra.clone());
    }
    assert_eq!(ArchRegistry::resolve(None, &json)?.spec(&json)?, plain);
    Ok(())
}

/// `matryoshka_dimensions` (`WeMM-Embedding`) only advertises truncation widths.
#[test]
fn qwen_ignores_advertised_truncation_widths() -> Result<(), ArchError> {
    let mut json = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "max_position_embeddings": 512,
        "vocab_size": 128,
    });
    let plain = ArchRegistry::resolve(None, &json)?.spec(&json)?;
    if let Some(config) = json.as_object_mut() {
        config.insert(
            "matryoshka_dimensions".to_owned(),
            serde_json::json!([16, 32, 64]),
        );
    }
    assert_eq!(ArchRegistry::resolve(None, &json)?.spec(&json)?, plain);
    Ok(())
}

#[test]
fn test_unknown_field_rejection() {
    let mut json = base_bailing_config();
    json.as_object_mut().unwrap().insert(
        "completely_unknown_unrecognized_setting".to_owned(),
        serde_json::json!(42),
    );

    let arch = ArchRegistry::resolve(None, &json).expect("should resolve bailing adapter");
    let err = arch.spec(&json).unwrap_err();
    match err {
        ArchError::UnsupportedFeature {
            arch,
            feature,
            value,
        } => {
            assert_eq!(arch, ArchId::BAILING);
            assert_eq!(feature, "completely_unknown_unrecognized_setting");
            assert_eq!(value, "42");
        }
        _ => panic!("Expected UnsupportedFeature for unknown field, got: {err:?}"),
    }
}

/// Mock architecture adapter that always claims `Confidence::Heuristic`.
#[derive(Debug)]
struct MockHeuristicArch {
    id: ArchId,
}

impl Architecture for MockHeuristicArch {
    fn id(&self) -> ArchId {
        self.id
    }

    fn detect(&self, _config_json: &serde_json::Value) -> Detection {
        Detection::Claim(Confidence::Heuristic)
    }

    fn spec(&self, config_json: &serde_json::Value) -> Result<ModelSpec, ArchError> {
        BailingArch.spec(config_json)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &BailingNamer
    }
}

#[test]
fn test_confidence_heuristic_and_multiple_heuristics() {
    // Config without explicit architectures array -> BailingArch claims Heuristic
    let mut json = base_bailing_config();
    json.as_object_mut()
        .unwrap()
        .insert("architectures".to_owned(), serde_json::json!([]));

    let detection = BailingArch.detect(&json);
    assert_eq!(detection, Detection::Claim(Confidence::Heuristic));

    // Single heuristic match resolves successfully
    let arch = ArchRegistry::resolve(None, &json).expect("single heuristic should resolve");
    assert_eq!(arch.id(), ArchId::BAILING);

    // Multiple heuristic matches trigger MultipleHeuristicMatches error
    let mock_heuristic = MockHeuristicArch {
        id: ArchId::new("mock_heuristic_a"),
    };
    let adapters: [&(dyn Architecture + '_); 2] = [&BailingArch, &mock_heuristic];

    let err = ArchRegistry::resolve_with_adapters(None, &json, &adapters).unwrap_err();
    match err {
        ArchError::MultipleHeuristicMatches(matches) => {
            assert_eq!(matches.len(), 2);
            assert!(matches.contains(&ArchId::BAILING));
            assert!(matches.contains(&ArchId::new("mock_heuristic_a")));
        }
        _ => panic!("Expected MultipleHeuristicMatches, got: {err:?}"),
    }
}

#[test]
fn test_missing_required_field_rejection() {
    let mut json = base_bailing_config();
    // Remove explicit architectures array to test heuristic detection failure
    json.as_object_mut()
        .unwrap()
        .insert("architectures".to_owned(), serde_json::json!([]));
    // Remove required field hidden_size
    json.as_object_mut().unwrap().remove("hidden_size");

    let err = ArchRegistry::resolve(None, &json).unwrap_err();
    match err {
        ArchError::NoAdapterMatched(rejections) => {
            assert_eq!(rejections.len(), ArchRegistry::builtin().len());
            let bailing = rejections
                .iter()
                .find(|(id, _)| *id == ArchId::BAILING)
                .expect("bailing adapter present in rejections");
            match &bailing.1 {
                RejectReason::MissingRequiredField(msg) => {
                    assert!(msg.contains("missing field `hidden_size`"));
                }
                _ => panic!("Expected MissingRequiredField, got: {:?}", bailing.1),
            }
        }
        _ => panic!("Expected NoAdapterMatched, got: {err:?}"),
    }
}

#[test]
fn test_invalid_json_root_parse_error() {
    let json = serde_json::json!([1, 2, 3]);
    let err = ArchRegistry::resolve(None, &json).unwrap_err();
    match err {
        ArchError::NoAdapterMatched(rejections) => {
            assert_eq!(rejections.len(), ArchRegistry::builtin().len());
            assert!(rejections.iter().any(|(id, _)| *id == ArchId::BAILING));
        }
        _ => panic!("Expected NoAdapterMatched, got: {err:?}"),
    }

    // Direct spec call produces ParseError
    let spec_err = BailingArch.spec(&json).unwrap_err();
    match spec_err {
        ArchError::ParseError { arch, err } => {
            assert_eq!(arch, ArchId::BAILING);
            assert!(err.contains("must be a JSON object"));
        }
        _ => panic!("Expected ParseError, got: {spec_err:?}"),
    }
}

/// L12.21: Name-table completeness test: every `TensorRole` the spec can produce resolves,
/// and every checkpoint key is claimed by exactly one role (catches typos in both directions).
#[test]
fn test_l12_21_name_table_completeness() {
    let json = base_bailing_config();
    let arch = ArchRegistry::resolve(None, &json).expect("resolve bailing");
    let spec = arch.spec(&json).expect("spec");

    let namer = arch.namer();
    let expected = WeightMap::expected_tensors(&spec, namer);

    // Assert total count matches expected 1130
    assert_eq!(expected.len(), 1130);

    // Verify all generated tensor names are non-empty and uniquely claimed (no duplicate keys)
    let mut seen_names = HashSet::with_capacity(expected.len());
    for tensor in &expected {
        assert!(
            !tensor.name.is_empty(),
            "Expected tensor name cannot be empty"
        );
        let inserted = seen_names.insert(tensor.name.clone());
        assert!(
            inserted,
            "Duplicate expected tensor key detected: {}",
            tensor.name
        );
    }

    // Verify individual role mapping consistency
    assert_eq!(
        namer
            .name(TensorRole::TokenEmbedding, WeightPart::Weight)
            .map(|n| n.0),
        Some("model.word_embeddings.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::FinalNorm, WeightPart::Weight)
            .map(|n| n.0),
        Some("model.norm.weight".to_owned())
    );
    assert_eq!(namer.name(TensorRole::FinalNorm, WeightPart::Scales), None);
    assert_eq!(
        namer
            .name(TensorRole::LayerInputNorm(0), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.0.input_layernorm.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::KdaQProj(0), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.0.attention.q_proj.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::MlaQaProj(3), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.3.attention.q_a_proj.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::DenseGateProj(0), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.0.mlp.gate_proj.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::MoeRouterGate(1), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.1.mlp.gate.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(TensorRole::MoeExpertsGateProj(1), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.1.mlp.experts.gate_proj.weight".to_owned())
    );

    // If real checkpoint is present on disk, verify full bidirectional claim coverage
    let model_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/model.safetensors");
    if model_path.exists() {
        let safetensors = SafeTensors::open(&model_path).expect("open model.safetensors");
        let header_names: Vec<&str> = safetensors.tensor_names().collect();

        // 1. Check that every expected tensor exists in the real checkpoint
        for exp in &expected {
            assert!(
                header_names.iter().any(|&k| k == exp.name),
                "Expected tensor '{}' missing in checkpoint header",
                exp.name
            );
        }

        // 2. Check that every tensor in checkpoint (except known dead pregate tensors) is claimed
        for name in &header_names {
            if name.contains("pregate") {
                continue;
            }
            assert!(
                seen_names.contains(*name),
                "Unclaimed checkpoint tensor key detected: {name}"
            );
        }
    }
}

#[test]
fn test_trending_huggingface_8b_9b_and_local_models() {
    // 1. Verify all local downloaded models on disk (models/edge0-8b, models/edge0-35b, models/flm-tiny)
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    for (dir_name, allowed_archs) in [
        ("edge0-8b", &[ArchId::BAILING][..]),
        ("edge0-35b", &[ArchId::QWEN35_MOE][..]),
        ("flm-tiny", &[ArchId::BAILING, ArchId::QWEN2][..]),
    ] {
        let cfg_path = models_dir.join(dir_name).join("config.json");
        if cfg_path.exists() {
            let bytes = std::fs::read(&cfg_path).expect("read local model config.json");
            let json: serde_json::Value =
                serde_json::from_slice(&bytes).expect("parse local model config.json");
            let arch = ArchRegistry::resolve(None, &json)
                .unwrap_or_else(|e| panic!("failed resolving {dir_name}: {e}"));
            assert!(
                allowed_archs.contains(&arch.id()),
                "mismatch for {dir_name}: got {:?}, expected one of {allowed_archs:?}",
                arch.id()
            );
            let spec = arch
                .spec(&json)
                .unwrap_or_else(|e| panic!("failed building spec for {dir_name}: {e}"));
            assert!(spec.dims.hidden_size > 0);
            assert_ne!(spec.layers.len(), 0);
        }
    }

    // 2. Verify trending Hugging Face 8B / 9B model configs with real HF metadata fields
    let qwen3_8b_hf = serde_json::json!({
        "_name_or_path": "Qwen/Qwen3-8B",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 151_643,
        "eos_token_id": 151_645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 40_960,
        "max_window_layers": 36,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_scaling": null,
        "rope_theta": 1_000_000.0,
        "sliding_window": null,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.51.0",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": 151_936
    });
    let qwen_arch = ArchRegistry::resolve(None, &qwen3_8b_hf).expect("resolve Qwen/Qwen3-8B");
    assert_eq!(qwen_arch.id(), ArchId::QWEN3);
    let qwen_spec = qwen_arch
        .spec(&qwen3_8b_hf)
        .expect("spec for Qwen/Qwen3-8B");
    assert_eq!(qwen_spec.dims.hidden_size, 4096);
    assert_eq!(qwen_spec.dims.num_hidden_layers, 36);

    let llama3_1_8b_hf = serde_json::json!({
        "_name_or_path": "meta-llama/Llama-3.1-8B-Instruct",
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 128_000,
        "eos_token_id": [128_001, 128_008, 128_009],
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "max_position_embeddings": 131_072,
        "mlp_bias": false,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.43.0",
        "use_cache": true,
        "vocab_size": 128_256
    });
    let llama_arch =
        ArchRegistry::resolve(None, &llama3_1_8b_hf).expect("resolve Llama-3.1-8B-Instruct");
    assert_eq!(llama_arch.id(), ArchId::LLAMA);
    let llama_spec = llama_arch
        .spec(&llama3_1_8b_hf)
        .expect("spec for Llama-3.1-8B-Instruct");
    assert_eq!(llama_spec.dims.hidden_size, 4096);
    assert_eq!(llama_spec.dims.num_hidden_layers, 32);

    let gemma4_e4b_hf = serde_json::json!({
        "_name_or_path": "google/gemma-4-E4B-it",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "bos_token_id": 2,
        "eos_token_id": [1, 106],
        "pad_token_id": 0,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.52.0",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 34,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "per_layer_input_dim": 256,
            "vocab_size": 262_144,
            "vocab_size_per_layer_input": 262_144,
            "max_position_embeddings": 131_072,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10_000.0,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
            "hidden_activation": "gelu_pytorch_tanh",
            "tie_word_embeddings": true
        },
        "vision_config": {
            "hidden_size": 1152,
            "image_size": 896,
            "patch_size": 14
        },
        "audio_config": {
            "hidden_size": 1024
        }
    });
    let gemma4_arch =
        ArchRegistry::resolve(None, &gemma4_e4b_hf).expect("resolve google/gemma-4-E4B-it");
    assert_eq!(gemma4_arch.id(), ArchId::GEMMA2);
    let gemma4_spec = gemma4_arch
        .spec(&gemma4_e4b_hf)
        .expect("spec for google/gemma-4-E4B-it");
    assert_eq!(gemma4_spec.dims.hidden_size, 2560);
    assert_eq!(gemma4_spec.dims.num_hidden_layers, 34);
    assert_eq!(gemma4_spec.dims.max_position_embeddings, 131_072);
}

#[test]
fn test_gemma4_e4b_on_disk_checkpoint_load_and_forward() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-e4b");
    if !model_dir.join("model.safetensors").exists() {
        return;
    }

    let device: std::sync::Arc<dyn gpu_compute::device::ComputeDevice> =
        std::sync::Arc::new(flm_ops::CpuDevice::new());
    let model = flm_model::load_model_from_dir(device, &model_dir)
        .expect("load_model_from_dir should succeed on models/gemma-4-e4b");
    assert_eq!(model.spec().arch, ArchId::GEMMA2);
    assert_eq!(model.spec().dims.hidden_size, 2560);
    assert_eq!(model.spec().dims.num_hidden_layers, 42);
    assert_eq!(model.spec().dims.vocab_size, 262_144);
    assert_eq!(model.layers.len(), 42);

    // Run a real forward pass on BOS token (2) + token 235284 ('2')
    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; 262_144];
    model
        .forward(&[2, 235_284], &mut state, &mut logits)
        .expect("forward pass on Gemma 4 E4B should succeed");
    assert!(
        logits.iter().all(|x| x.is_finite()),
        "all 262144 logits from Gemma 4 E4B forward pass must be finite"
    );
    let top_token = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .expect("logits non-empty");
    println!(
        "Gemma 4 E4B forward pass succeeded! Top next token id after [2, 235284]: {top_token}"
    );
}

#[test]
fn test_minicpm5_2b_on_disk_checkpoint_load_and_forward() {
    use flm_tokenizer::{BpeTokenizer, Tokenizer};

    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/minicpm5-2b");
    if !model_dir.join("model.safetensors").exists() {
        return;
    }

    let tok = BpeTokenizer::from_directory(&model_dir)
        .expect("BpeTokenizer::from_directory should succeed on models/minicpm5-2b");
    let chat_prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let prompt_ids = tok
        .encode(chat_prompt, true)
        .expect("encode ChatML prompt with MiniCPM5-2B tokenizer");
    println!("MiniCPM5-2B encoded prompt_ids: {prompt_ids:?}");
    assert!(
        !prompt_ids.is_empty(),
        "encoded MiniCPM5-2B tokens must not be empty"
    );
    assert!(
        prompt_ids.contains(&130_072) && prompt_ids.contains(&130_073),
        "expected ChatML special tokens <|im_start|> (130072) and <|im_end|> (130073) in {prompt_ids:?}"
    );

    let device: std::sync::Arc<dyn gpu_compute::device::ComputeDevice> =
        std::sync::Arc::new(flm_ops::CpuDevice::new());
    let model = flm_model::load_model_from_dir(device, &model_dir)
        .expect("load_model_from_dir should succeed on models/minicpm5-2b");
    assert_eq!(model.spec().arch, ArchId::LLAMA);
    assert_eq!(model.spec().dims.hidden_size, 2048);
    assert_eq!(model.spec().dims.num_hidden_layers, 42);
    assert_eq!(model.spec().dims.vocab_size, 130_560);
    assert_eq!(model.layers.len(), 42);

    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; 130_560];
    model
        .forward(&prompt_ids, &mut state, &mut logits)
        .expect("forward pass on MiniCPM5-2B should succeed");
    assert!(
        logits.iter().all(|x| x.is_finite()),
        "all 130560 logits from MiniCPM5-2B forward pass must be finite"
    );

    let mut generated = Vec::new();
    let mut next_tok = u32::try_from(
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .expect("logits non-empty"),
    )
    .expect("token id fits in u32");
    generated.push(next_tok);

    for _ in 0..7 {
        model
            .forward(&[next_tok], &mut state, &mut logits)
            .expect("decode step on MiniCPM5-2B should succeed");
        next_tok = u32::try_from(
            logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i)
                .expect("logits non-empty"),
        )
        .expect("token id fits in u32");
        generated.push(next_tok);
    }

    let decoded = tok
        .decode(&generated, false)
        .expect("decode generated MiniCPM5-2B tokens");
    println!(
        "MiniCPM5-2B 8-token greedy generation after ChatML prompt: ids={generated:?} text={decoded:?}"
    );
    assert!(
        decoded.to_ascii_lowercase().contains("paris"),
        "expected MiniCPM5-2B greedy continuation to mention Paris, got {decoded:?}"
    );
}

#[test]
fn test_deepseek_v3_first_k_dense_replace_and_per_expert_namer() {
    use flm_common::MlpKind;

    let json = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "vocab_size": 102_400,
        "intermediate_size": 10944,
        "moe_intermediate_size": 1408,
        "n_routed_experts": 64,
        "n_shared_experts": 2,
        "num_experts_per_tok": 6,
        "first_k_dense_replace": 2,
        "moe_layer_freq": 1,
        "norm_topk_prob": true,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "n_group": 8,
        "topk_group": 4,
        "routed_scaling_factor": 2.5,
        "q_lora_rank": 512,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 16384
    });

    let arch = ArchRegistry::resolve(None, &json).expect("resolve DeepseekV3ForCausalLM");
    assert_eq!(arch.id(), ArchId::DEEPSEEK_V3);
    let spec = arch.spec(&json).expect("spec DeepseekV3ForCausalLM");
    assert_eq!(spec.layers.len(), 4);
    assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
    assert_eq!(spec.layers[1].mlp, MlpKind::Dense);
    assert_eq!(spec.layers[2].mlp, MlpKind::Moe);
    assert_eq!(spec.layers[3].mlp, MlpKind::Moe);

    let namer = arch.namer();
    assert_eq!(
        namer
            .name(
                TensorRole::MoeExpertGateProj {
                    layer: 2,
                    expert: 7
                },
                WeightPart::Weight
            )
            .map(|n| n.as_str().to_owned()),
        Some("model.layers.2.mlp.experts.7.gate_proj.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(
                TensorRole::MoeExpertUpProj {
                    layer: 2,
                    expert: 7
                },
                WeightPart::Weight
            )
            .map(|n| n.as_str().to_owned()),
        Some("model.layers.2.mlp.experts.7.up_proj.weight".to_owned())
    );
    assert_eq!(
        namer
            .name(
                TensorRole::MoeExpertDownProj {
                    layer: 2,
                    expert: 7
                },
                WeightPart::Weight
            )
            .map(|n| n.as_str().to_owned()),
        Some("model.layers.2.mlp.experts.7.down_proj.weight".to_owned())
    );
}
