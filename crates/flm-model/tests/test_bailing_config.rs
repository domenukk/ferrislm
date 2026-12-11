// verification-level: V5
//! Tests for `BailingConfig` parsing and layer execution planning.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{AttentionKind, CfgIdx, Error, MlpKind};
use flm_model::BailingConfig;

#[test]
fn test_parse_real_bailing_config() {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if !config_path.exists() {
        eprintln!("Skipping real config test: {config_path:?} does not exist");
        return;
    }

    let config = BailingConfig::from_file(&config_path).expect("Failed to parse real config.json");

    // Exact constants from docs/design/target_model.md §2.1
    assert_eq!(config.hidden_size, 1536);
    assert_eq!(config.intermediate_size, 4608);
    assert_eq!(config.moe_intermediate_size, 512);
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.num_attention_heads, 16);
    assert_eq!(config.num_key_value_heads, 16);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.layer_group_size, 4);
    assert_eq!(config.first_k_dense_replace, 1);
    assert_eq!(config.num_experts, 128);
    assert_eq!(config.num_experts_per_tok, 8);
    assert_eq!(config.n_group, 8);
    assert_eq!(config.topk_group, 4);
    assert!((config.routed_scaling_factor - 2.5).abs() < f64::EPSILON);
    assert!(config.norm_topk_prob);
    assert!(config.moe_router_enable_expert_bias);
    assert!((config.kda_lower_bound - (-5.0)).abs() < f64::EPSILON);
    assert!(config.kda_safe_gate);

    // Quantization configuration
    let quant = config.quant_config().expect("Missing quantization config");
    assert_eq!(quant.bits, 4);
    assert_eq!(quant.group_size, 64);
    assert_eq!(quant.mode, "affine");
}

#[test]
fn test_layer_plan_exact_architecture() {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if !config_path.exists() {
        return;
    }
    let config = BailingConfig::from_file(&config_path).expect("parse config");
    let plans = config.layer_plans();

    assert_eq!(plans.len(), 24);

    let mla_layers = [3, 7, 11, 15, 19, 23];
    for p in &plans {
        let idx = p.layer_idx.get();

        // Attention check: MLA at (layer + 1) % 4 == 0
        if mla_layers.contains(&idx) {
            assert_eq!(p.attention, AttentionKind::Mla, "Layer {idx} should be MLA");
            assert_eq!(p.attn_cfg, CfgIdx::new(1));
        } else {
            assert_eq!(p.attention, AttentionKind::Kda, "Layer {idx} should be KDA");
            assert_eq!(p.attn_cfg, CfgIdx::new(0));
        }

        // MLP check: Layer 0 dense, 1..23 MoE
        if idx == 0 {
            assert_eq!(p.mlp, MlpKind::Dense, "Layer 0 should be Dense");
            assert_eq!(p.mlp_cfg, CfgIdx::new(0));
        } else {
            assert_eq!(p.mlp, MlpKind::Moe, "Layer {idx} should be MoE");
            assert_eq!(p.mlp_cfg, CfgIdx::new(1));
        }

        // Formatting
        let display = format!("{p}");
        assert!(display.contains(&format!("Layer {idx}:")));
    }
}

#[test]
fn test_custom_layer_plans() {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if !config_path.exists() {
        return;
    }
    // Synthetic model with first_k_dense_replace = 3 and layer_group_size = 2
    let mut config = BailingConfig::from_file(&config_path).expect("config");
    config.num_hidden_layers = 6;
    config.first_k_dense_replace = 3;
    config.layer_group_size = 2;

    let plans = config.layer_plans();
    assert_eq!(plans.len(), 6);

    // Dense at 0, 1, 2; MoE at 3, 4, 5
    for p in &plans[..3] {
        assert_eq!(p.mlp, MlpKind::Dense);
    }
    for p in &plans[3..6] {
        assert_eq!(p.mlp, MlpKind::Moe);
    }

    // MLA at (i+1)%2 == 0 => layers 1, 3, 5
    // KDA at layers 0, 2, 4
    for (i, p) in plans.iter().enumerate() {
        if (i + 1) % 2 == 0 {
            assert_eq!(p.attention, AttentionKind::Mla);
        } else {
            assert_eq!(p.attention, AttentionKind::Kda);
        }
    }
}

#[test]
fn test_config_parsing_error_handling() {
    // Malformed JSON
    let err = BailingConfig::from_json_str("{ unquoted_key: 123 }").expect_err("malformed JSON");
    assert!(matches!(err, Error::Json(_)));

    // Empty object missing required fields
    let err2 = BailingConfig::from_json_str("{}").expect_err("missing required fields");
    assert!(matches!(err2, Error::Config(_) | Error::Json(_)));
}
