// verification-level: V5
#![forbid(unsafe_code)]
//! Shared descriptors, synthetic configs, and model builders for 4-tier inference tests.

use std::sync::Arc;

use flm_common::ArchId;
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::ComputeDevice;

pub(crate) const TIER_TINY_ALIAS: &str = "qwen3.5-0.8b";
pub(crate) const TIER_SMALL_ALIAS: &str = "qwen3.5-4b";
pub(crate) const TIER_MEDIUM_ALIAS: &str = "edge0-8b";
pub(crate) const TIER_LARGE_ALIAS: &str = "edge0-35b";

pub(crate) const TIER_TINY_REPO: &str = "mlx-community/Qwen3.5-0.8B-MLX-4bit";
pub(crate) const TIER_SMALL_REPO: &str = "mlx-community/Qwen3.5-4B-MLX-4bit";
pub(crate) const TIER_MEDIUM_REPO: &str = "Edge0/Edge0-8B-A1B-preview";
pub(crate) const TIER_LARGE_REPO: &str = "Edge0/Edge0-35B-A3B-preview";

pub(crate) const QWEN3_5_TINY_SYNTH_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "quantization": { "group_size": 64, "bits": 4 },
    "text_config": {
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

pub(crate) const QWEN3_5_SMALL_SYNTH_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "quantization": { "group_size": 64, "bits": 4 },
    "text_config": {
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "intermediate_size": 384,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

pub(crate) const QWEN3_6_35B_LARGE_SYNTH_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_6_35BForConditionalGeneration"],
    "model_type": "qwen3_6_35b",
    "quantization": { "group_size": 64, "bits": 4 },
    "text_config": {
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TierSynthKind {
    Qwen35Tiny,
    Qwen35Small,
    Edge0Medium8B,
    Edge0Large35B,
}

#[derive(Debug, Clone)]
pub(crate) struct TierTestDescriptor {
    pub(crate) tier_alias: &'static str,
    pub(crate) repo_id: &'static str,
    pub(crate) expected_arch: ArchId,
    pub(crate) synth_kind: TierSynthKind,
    pub(crate) seed: u64,
}

pub(crate) const FOUR_TIER_DESCRIPTORS: [TierTestDescriptor; 4] = [
    TierTestDescriptor {
        tier_alias: TIER_TINY_ALIAS,
        repo_id: TIER_TINY_REPO,
        expected_arch: ArchId::QWEN3,
        synth_kind: TierSynthKind::Qwen35Tiny,
        seed: 0xA160_0001,
    },
    TierTestDescriptor {
        tier_alias: TIER_SMALL_ALIAS,
        repo_id: TIER_SMALL_REPO,
        expected_arch: ArchId::QWEN3,
        synth_kind: TierSynthKind::Qwen35Small,
        seed: 0xA160_0002,
    },
    TierTestDescriptor {
        tier_alias: TIER_MEDIUM_ALIAS,
        repo_id: TIER_MEDIUM_REPO,
        expected_arch: ArchId::BAILING,
        synth_kind: TierSynthKind::Edge0Medium8B,
        seed: 0xA160_0003,
    },
    TierTestDescriptor {
        tier_alias: TIER_LARGE_ALIAS,
        repo_id: TIER_LARGE_REPO,
        expected_arch: ArchId::QWEN36_35B,
        synth_kind: TierSynthKind::Edge0Large35B,
        seed: 0xA160_0004,
    },
];

pub(crate) fn build_tier_model_config(desc: &TierTestDescriptor) -> ModelConfig {
    match desc.synth_kind {
        TierSynthKind::Qwen35Tiny => ModelConfig::from_json_str(QWEN3_5_TINY_SYNTH_CONFIG_JSON)
            .expect("Qwen3.5 Tiny synth config JSON must parse"),
        TierSynthKind::Qwen35Small => ModelConfig::from_json_str(QWEN3_5_SMALL_SYNTH_CONFIG_JSON)
            .expect("Qwen3.5 Small synth config JSON must parse"),
        TierSynthKind::Edge0Medium8B => {
            let spec = TinyModelSpec {
                num_layers: 4,
                num_experts: 8,
                ..Default::default()
            };
            let mut config = ModelConfig::from_json_str(&spec.config_json_string())
                .expect("Edge0-8B Medium synth config JSON must parse");
            config.max_position_embeddings = 4096;
            config.num_experts_per_tok = 2;
            config
        }
        TierSynthKind::Edge0Large35B => {
            ModelConfig::from_json_str(QWEN3_6_35B_LARGE_SYNTH_CONFIG_JSON)
                .expect("Qwen3.6-35B Large synth config JSON must parse")
        }
    }
}

pub(crate) fn build_seeded_tier_model(
    device: Arc<dyn ComputeDevice>,
    desc: &TierTestDescriptor,
) -> Model {
    let config = build_tier_model_config(desc);
    let spec = config.to_spec();
    let model =
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, desc.seed)
            .with_spec(spec);
    assert_eq!(
        model.spec().arch,
        desc.expected_arch,
        "{} ({}): model spec arch mismatch",
        desc.tier_alias,
        desc.repo_id
    );
    model
}
