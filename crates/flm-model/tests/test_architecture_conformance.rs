// verification-level: V6
//! Architecture conformance test harness.
//!
//! Validates all registered `Architecture` adapters against gates C1–C7 of `docs/design/multi_arch.md` §14.12
//! using synthetic checkpoint generators from `flm_testkit::tiny`.
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_common::{ArchId, AttentionSpec, MlpSpec, ModelSpec, ResidencyPolicy, StreamOptions};
use flm_model::{
    WeightMap,
    arch::{
        ARCH_ID_GLM4_MOE, ARCH_ID_LFM2_MOE, ARCH_ID_LLAMA4, ARCH_ID_NEMOTRON_H, ArchError,
        ArchRegistry, Architecture, Confidence, Detection,
    },
};
use flm_safetensors::SafeTensors;
use flm_testkit::tiny::{
    GemmaVariant, LlamaVariant, QwenVariant, TinyBailingSpec, TinyDeepSeekSpec, TinyGemmaSpec,
    TinyLlamaSpec, TinyMixtralSpec, TinyQwenSpec,
};
use tempfile::TempDir;

/// Metadata and generator function for an architecture under conformance testing.
struct ConformanceTarget {
    arch_id: ArchId,
    name: &'static str,
    is_dense: bool,
    generator: fn(&Path) -> std::io::Result<(serde_json::Value, PathBuf)>,
}

fn generate_bailing(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyBailingSpec::default();
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_qwen2(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyQwenSpec::new(QwenVariant::Qwen2);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_qwen3(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyQwenSpec::new(QwenVariant::Qwen3);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_qwen3_moe(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyQwenSpec::new(QwenVariant::Qwen3Moe);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_qwen35_moe(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyQwenSpec::new(QwenVariant::Qwen35Moe);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_qwen36_35b(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyQwenSpec::new(QwenVariant::Qwen36_35B);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_llama(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_llama4(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama4);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_nemotron_h(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::NemotronH);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_lfm2_moe(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Lfm2Moe);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_glm4_moe(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Glm4Moe);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_mistral(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Mistral);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_mixtral(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyMixtralSpec::default();
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_deepseek(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyDeepSeekSpec::default();
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_gemma(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyGemmaSpec::new(GemmaVariant::Gemma);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

fn generate_gemma2(dir: &Path) -> std::io::Result<(serde_json::Value, PathBuf)> {
    let spec = TinyGemmaSpec::new(GemmaVariant::Gemma2);
    let model_dir = spec.create_in_dir(dir)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).map_err(std::io::Error::other)?;
    Ok((config_json, model_dir))
}

const CONFORMANCE_TARGETS: &[ConformanceTarget] = &[
    ConformanceTarget {
        arch_id: ArchId::BAILING,
        name: "bailing_moe_v3",
        is_dense: false,
        generator: generate_bailing,
    },
    ConformanceTarget {
        arch_id: ArchId::QWEN2,
        name: "qwen2",
        is_dense: true,
        generator: generate_qwen2,
    },
    ConformanceTarget {
        arch_id: ArchId::QWEN3,
        name: "qwen3",
        is_dense: true,
        generator: generate_qwen3,
    },
    ConformanceTarget {
        arch_id: ArchId::QWEN3_MOE,
        name: "qwen3_moe",
        is_dense: false,
        generator: generate_qwen3_moe,
    },
    ConformanceTarget {
        arch_id: ArchId::QWEN35_MOE,
        name: "qwen3_5_moe",
        is_dense: false,
        generator: generate_qwen35_moe,
    },
    ConformanceTarget {
        arch_id: ArchId::QWEN36_35B,
        name: "qwen3_6_35b",
        is_dense: false,
        generator: generate_qwen36_35b,
    },
    ConformanceTarget {
        arch_id: ArchId::LLAMA,
        name: "llama",
        is_dense: true,
        generator: generate_llama,
    },
    ConformanceTarget {
        arch_id: ARCH_ID_LLAMA4,
        name: "llama4",
        is_dense: true,
        generator: generate_llama4,
    },
    ConformanceTarget {
        arch_id: ARCH_ID_NEMOTRON_H,
        name: "nemotron_h",
        is_dense: true,
        generator: generate_nemotron_h,
    },
    ConformanceTarget {
        arch_id: ARCH_ID_LFM2_MOE,
        name: "lfm2_moe",
        is_dense: true,
        generator: generate_lfm2_moe,
    },
    ConformanceTarget {
        arch_id: ARCH_ID_GLM4_MOE,
        name: "glm4_moe",
        is_dense: true,
        generator: generate_glm4_moe,
    },
    ConformanceTarget {
        arch_id: ArchId::MISTRAL,
        name: "mistral",
        is_dense: true,
        generator: generate_mistral,
    },
    ConformanceTarget {
        arch_id: ArchId::MIXTRAL,
        name: "mixtral",
        is_dense: false,
        generator: generate_mixtral,
    },
    ConformanceTarget {
        arch_id: ArchId::DEEPSEEK_V3,
        name: "deepseek_v3",
        is_dense: false,
        generator: generate_deepseek,
    },
    ConformanceTarget {
        arch_id: ArchId::GEMMA,
        name: "gemma",
        is_dense: true,
        generator: generate_gemma,
    },
    ConformanceTarget {
        arch_id: ArchId::GEMMA2,
        name: "gemma2",
        is_dense: true,
        generator: generate_gemma2,
    },
];

/// Gate C1: Detection claim verification.
/// Native adapters must claim `Confidence::Exact` (and compatibility-approximation adapters
/// `llama4`/`nemotron_h`/`lfm2_moe` claim `Confidence::Heuristic`), and auto-detection via
/// `ArchRegistry::resolve(None, config_json)` must uniquely resolve to `target.arch_id`.
fn check_gate_c1(
    target: &ConformanceTarget,
    adapter: &dyn Architecture,
    config_json: &serde_json::Value,
) {
    let expected_confidence = if matches!(
        target.arch_id,
        ARCH_ID_LLAMA4 | ARCH_ID_NEMOTRON_H | ARCH_ID_LFM2_MOE
    ) {
        Confidence::Heuristic
    } else {
        Confidence::Exact
    };
    let detection = adapter.detect(config_json);
    assert_eq!(
        detection,
        Detection::Claim(expected_confidence),
        "Gate C1 failed for {}: adapter did not claim {expected_confidence:?}",
        target.name
    );

    let resolved = ArchRegistry::resolve(None, config_json)
        .unwrap_or_else(|err| panic!("Gate C1 failed to auto-resolve {}: {err}", target.name));
    assert_eq!(
        resolved.id(),
        target.arch_id,
        "Gate C1 failed for {}: auto-resolved arch ID {} != {}",
        target.name,
        resolved.id(),
        target.arch_id
    );
}

/// Gate C2: Specification round-trip and unsupported feature detection.
fn check_gate_c2(
    target: &ConformanceTarget,
    adapter: &dyn Architecture,
    config_json: &serde_json::Value,
) -> Result<ModelSpec, Box<dyn std::error::Error>> {
    let spec = adapter.spec(config_json)?;

    // Serde roundtrip
    let json_str = serde_json::to_string(&spec)?;
    let deserialized: ModelSpec = serde_json::from_str(&json_str)?;
    assert_eq!(
        spec, deserialized,
        "Gate C2 failed for {}: ModelSpec did not roundtrip identically through serde",
        target.name
    );

    // Unsupported feature detection (must not silently default)
    let mut mut_json = config_json.clone();
    if let Some(obj) = mut_json.as_object_mut() {
        obj.insert(
            "unsupported_conformance_feature_probe".to_owned(),
            serde_json::json!(true),
        );
    }
    let res = adapter.spec(&mut_json);
    assert!(
        res.is_err(),
        "Gate C2 failed for {}: unsupported field was silently accepted",
        target.name
    );
    if let Err(err) = res {
        match err {
            ArchError::UnsupportedFeature { feature, .. } => {
                assert_eq!(
                    feature, "unsupported_conformance_feature_probe",
                    "Gate C2 failed: wrong unsupported feature reported"
                );
            }
            other => {
                assert!(
                    matches!(other, ArchError::UnsupportedFeature { .. }),
                    "Gate C2 failed for {}: expected UnsupportedFeature, got: {other:?}",
                    target.name
                );
            }
        }
    }

    Ok(spec)
}

/// Gate C3: Weight map resolution & safetensors completeness.
fn check_gate_c3(
    target: &ConformanceTarget,
    adapter: &dyn Architecture,
    spec: &ModelSpec,
    model_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let weights_path = model_dir.join("model.safetensors");
    let safetensors = SafeTensors::open(&weights_path)?;

    let namer = adapter.namer();
    let weight_map = WeightMap::validate_with_namer(&safetensors, spec, namer)
        .map_err(|e| format!("Gate C3 failed for {}: WeightMap error: {e:?}", target.name))?;

    let expected = WeightMap::expected_tensors(spec, namer);
    assert!(
        !expected.is_empty(),
        "Gate C3 failed for {}: expected tensors is empty",
        target.name
    );

    for exp in &expected {
        let resolved = weight_map.resolve(&exp.name);
        assert!(
            resolved.is_some(),
            "Gate C3 failed for {}: expected tensor '{}' not resolved in WeightMap",
            target.name,
            exp.name
        );
    }
    Ok(())
}

/// Gate C4: Kernel & primitive configuration matching.
fn check_gate_c4(target: &ConformanceTarget, spec: &ModelSpec) {
    assert!(spec.dims.hidden_size > 0, "Hidden size must be > 0");
    assert!(spec.dims.vocab_size > 0, "Vocab size must be > 0");
    assert!(spec.dims.num_hidden_layers > 0, "Layer count must be > 0");

    assert!(
        !spec.attn_cfgs.is_empty(),
        "Gate C4 failed for {}: attention configs empty",
        target.name
    );
    for attn in &spec.attn_cfgs {
        match attn {
            AttentionSpec::Gqa(gqa) => {
                assert!(gqa.q_heads.get() > 0);
                assert!(gqa.kv_heads.get() > 0);
                assert!(gqa.head_dim > 0);
            }
            AttentionSpec::Mla(mla) => {
                assert!(mla.q_lora_rank > 0);
                assert!(mla.kv_lora_rank > 0);
                assert!(mla.num_heads.get() > 0);
            }
            AttentionSpec::Kda(kda) => {
                assert!(kda.conv_kernel_size > 0);
                assert!(kda.head_dim > 0);
                assert!(kda.num_heads.get() > 0);
            }
            AttentionSpec::Mamba2(m2) => {
                assert!(m2.conv_kernel_size >= 2);
                assert!(m2.d_state > 0);
                assert!(m2.head_dim > 0);
                assert!(m2.num_heads.get() > 0);
            }
            AttentionSpec::Rwkv7(r7) => {
                assert!(r7.head_dim > 0);
                assert!(r7.num_heads.get() > 0);
            }
        }
    }

    assert!(
        !spec.mlp_cfgs.is_empty(),
        "Gate C4 failed for {}: MLP configs empty",
        target.name
    );
    for mlp in &spec.mlp_cfgs {
        match mlp {
            MlpSpec::Dense(dense) => {
                assert!(dense.intermediate > 0);
            }
            MlpSpec::Moe(moe) => {
                assert!(moe.intermediate > 0);
                assert!(moe.n_routed.get() > 0);
                assert!(moe.top_k.get() > 0);
            }
        }
    }

    assert!(spec.rope.theta > 0.0);
    assert!(spec.norm.eps > 0.0);
}

/// Gate C5: Layer plan structure.
fn check_gate_c5(target: &ConformanceTarget, spec: &ModelSpec) {
    assert_eq!(
        spec.layers.len(),
        spec.dims.num_hidden_layers,
        "Gate C5 failed for {}: layer plan length mismatch",
        target.name
    );

    for (idx, layer) in spec.layers.iter().enumerate() {
        assert_eq!(
            layer.layer_idx.get(),
            idx,
            "Gate C5 failed for {}: non-sequential layer index at pos {idx}",
            target.name
        );
        assert!(
            layer.attn_cfg.get() < spec.attn_cfgs.len(),
            "Gate C5 failed for {}: layer {idx} attn_cfg out of bounds",
            target.name
        );
        assert!(
            layer.mlp_cfg.get() < spec.mlp_cfgs.len(),
            "Gate C5 failed for {}: layer {idx} mlp_cfg out of bounds",
            target.name
        );
    }
}

/// Gate C6: Execution / dimension dataflow validation.
fn check_gate_c6(target: &ConformanceTarget, spec: &ModelSpec) {
    let hidden = spec.dims.hidden_size;
    let in_features = hidden;
    let row_bytes = spec.quant.row_bytes(in_features);
    assert!(
        row_bytes > 0,
        "Gate C6 failed for {}: quant row bytes must be positive",
        target.name
    );

    for (i, layer) in spec.layers.iter().enumerate() {
        let attn_opt = spec.attn_cfgs.get(layer.attn_cfg.get());
        assert!(attn_opt.is_some(), "Gate C6 layer {i}: missing attn_cfg");
        let Some(attn) = attn_opt else {
            continue;
        };

        let mlp_opt = spec.mlp_cfgs.get(layer.mlp_cfg.get());
        assert!(mlp_opt.is_some(), "Gate C6 layer {i}: missing mlp_cfg");
        let Some(mlp) = mlp_opt else {
            continue;
        };
        match attn {
            AttentionSpec::Gqa(gqa) => {
                assert_eq!(
                    gqa.q_heads.get() * gqa.head_dim,
                    hidden,
                    "Gate C6 layer {i}: Q heads * head_dim must equal hidden_size for standard GQA"
                );
            }
            AttentionSpec::Mla(mla) => {
                assert!(mla.num_heads.get() > 0);
            }
            AttentionSpec::Kda(kda) => {
                assert!(kda.num_heads.get() > 0);
            }
            AttentionSpec::Mamba2(m2) => {
                assert!(m2.num_heads.get() > 0);
            }
            AttentionSpec::Rwkv7(r7) => {
                assert!(r7.num_heads.get() > 0);
            }
        }
        match mlp {
            MlpSpec::Dense(dense) => assert!(dense.intermediate >= hidden),
            MlpSpec::Moe(moe) => assert!(moe.intermediate > 0),
        }
    }
}

/// Gate C7: Residency policy & streaming validation.
fn check_gate_c7(target: &ConformanceTarget, spec: &ModelSpec) {
    assert_eq!(
        spec.is_dense(),
        target.is_dense,
        "Gate C7 failed for {}: spec.is_dense() does not match target.is_dense",
        target.name
    );

    if target.is_dense {
        assert_eq!(
            spec.residency,
            ResidencyPolicy::Resident,
            "Gate C7 failed for {}: dense models must default to ResidencyPolicy::Resident",
            target.name
        );
        assert_eq!(
            spec.expert_bundle_bytes(),
            0,
            "Gate C7 failed for {}: dense model expert bundle bytes must be 0",
            target.name
        );
        assert!(
            spec.validate_streaming().is_ok(),
            "Gate C7 failed for {}: valid resident policy rejected",
            target.name
        );

        // Attempting to stream a dense model must be a hard error (docs/design/multi_arch.md §14.2)
        let mut streamed_spec = spec.clone();
        streamed_spec.residency = ResidencyPolicy::StreamedExperts(StreamOptions::default());
        let res = streamed_spec.validate_streaming();
        assert!(
            res.is_err(),
            "Gate C7 failed for {}: streaming on dense model was not rejected",
            target.name
        );
        if let Err(err) = res {
            assert!(
                err.to_string().contains("not supported for dense models"),
                "Gate C7 failed for {}: error message did not explain dense streaming prohibition: {err}",
                target.name
            );
        }
    } else {
        assert!(
            matches!(spec.residency, ResidencyPolicy::StreamedExperts(_)),
            "Gate C7 failed for {}: sparse MoE models must default to ResidencyPolicy::StreamedExperts",
            target.name
        );
        assert!(
            spec.expert_bundle_bytes() > 0,
            "Gate C7 failed for {}: sparse MoE expert bundle bytes must be > 0",
            target.name
        );
        assert!(
            spec.validate_streaming().is_ok(),
            "Gate C7 failed for {}: streaming policy validation failed for MoE model",
            target.name
        );
    }
}

/// Parameterised conformance suite executing Gates C1–C7 against all target architectures.
#[test]
fn test_architecture_conformance_gates_c1_to_c7() -> Result<(), Box<dyn std::error::Error>> {
    for target in CONFORMANCE_TARGETS {
        let temp_dir = TempDir::new()?;
        let (config_json, model_dir) = (target.generator)(temp_dir.path())?;

        let adapter = ArchRegistry::resolve(Some(target.name), &config_json)?;
        assert_eq!(adapter.id(), target.arch_id);

        check_gate_c1(target, adapter, &config_json);
        let spec = check_gate_c2(target, adapter, &config_json)?;
        check_gate_c3(target, adapter, &spec, &model_dir)?;
        check_gate_c4(target, &spec);
        check_gate_c5(target, &spec);
        check_gate_c6(target, &spec);
        check_gate_c7(target, &spec);
    }
    Ok(())
}

/// L12.54: CI / Build Assertion: adding an `Architecture` impl without a tiny model and conformance entry fails the build.
#[test]
fn test_all_builtin_architectures_have_conformance_coverage() {
    let builtin_adapters = ArchRegistry::builtin();
    let target_arch_ids: Vec<ArchId> = CONFORMANCE_TARGETS.iter().map(|t| t.arch_id).collect();

    assert_eq!(
        builtin_adapters.len(),
        CONFORMANCE_TARGETS.len(),
        "The number of registered builtin adapters ({}) does not match the conformance test target count ({}). Did you add an adapter without registering it in CONFORMANCE_TARGETS?",
        builtin_adapters.len(),
        CONFORMANCE_TARGETS.len()
    );

    for &adapter in builtin_adapters {
        let id = adapter.id();
        assert!(
            target_arch_ids.contains(&id),
            "Architecture adapter '{id}' ({adapter:?}) is registered in ArchRegistry::builtin() but is MISSING from CONFORMANCE_TARGETS in test_architecture_conformance.rs (L12.54). Every adapter must have a tiny generator and conformance test."
        );
    }
}
