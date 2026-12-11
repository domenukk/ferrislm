// verification-level: V5
//! L12.9: `ModelSpec` round-trip, deduplication, and parity tests against `BailingConfig`.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{
    ActKind, ArchId, AttentionKind, AttentionSpec, CfgIdx, DType, HeadCount, MlpSpec, ModelSpec,
    NormKind, RopeScaling, RopeStyle, RoutingSpec,
};
use flm_model::BailingConfig;

fn real_config() -> Option<BailingConfig> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if path.exists() {
        BailingConfig::from_file(&path).ok()
    } else {
        None
    }
}

#[test]
fn test_bailing_config_to_spec_reproduces_24_layer_plans_exactly() {
    let Some(config) = real_config() else {
        return;
    };

    let spec = config.to_spec();
    let expected_plans = config.layer_plans();

    assert_eq!(spec.layers.len(), 24);
    assert_eq!(expected_plans.len(), 24);
    assert_eq!(spec.layers, expected_plans);

    // Verify each layer's exact layout and configuration indices
    let mla_layers = [3, 7, 11, 15, 19, 23];
    for (i, plan) in spec.layers.iter().enumerate() {
        assert_eq!(plan.layer_idx.get(), i);

        if mla_layers.contains(&i) {
            assert_eq!(plan.attention, AttentionKind::Mla, "Layer {i} must be MLA");
            assert_eq!(plan.attn_cfg, CfgIdx::new(1));
        } else {
            assert_eq!(plan.attention, AttentionKind::Kda, "Layer {i} must be KDA");
            assert_eq!(plan.attn_cfg, CfgIdx::new(0));
        }

        if i == 0 {
            assert_eq!(
                plan.mlp,
                flm_common::MlpKind::Dense,
                "Layer 0 must be Dense MLP"
            );
            assert_eq!(plan.mlp_cfg, CfgIdx::new(0));
        } else {
            assert_eq!(
                plan.mlp,
                flm_common::MlpKind::Moe,
                "Layer {i} must be MoE MLP"
            );
            assert_eq!(plan.mlp_cfg, CfgIdx::new(1));
        }
    }
}

#[test]
fn test_bailing_config_to_spec_dedup_cfgs() -> Result<(), Box<dyn std::error::Error>> {
    let Some(config) = real_config() else {
        return Ok(());
    };

    let spec = config.to_spec();

    // Exactly 2 deduplicated attention configurations (KDA and MLA)
    assert_eq!(spec.attn_cfgs.len(), 2);
    let AttentionSpec::Kda(kda) = &spec.attn_cfgs[0] else {
        return Err("Expected attn_cfgs[0] to be Kda".into());
    };
    assert_eq!(kda.num_heads, HeadCount::new(16));
    assert_eq!(kda.head_dim, 128);
    assert_eq!(kda.conv_kernel_size, 4);
    assert_eq!(kda.conv_dim, 2048);

    let AttentionSpec::Mla(mla) = &spec.attn_cfgs[1] else {
        return Err("Expected attn_cfgs[1] to be Mla".into());
    };
    assert_eq!(mla.q_lora_rank, 256);
    assert_eq!(mla.kv_lora_rank, 512);
    assert_eq!(mla.qk_nope_head_dim, 128);
    assert_eq!(mla.qk_rope_head_dim, 64);
    assert_eq!(mla.v_head_dim, 128);
    assert_eq!(mla.num_heads, HeadCount::new(16));

    // Exactly 2 deduplicated MLP configurations (Dense and MoE)
    assert_eq!(spec.mlp_cfgs.len(), 2);
    let MlpSpec::Dense(dense) = &spec.mlp_cfgs[0] else {
        return Err("Expected mlp_cfgs[0] to be Dense".into());
    };
    assert_eq!(dense.intermediate, 4608);
    assert_eq!(dense.act, ActKind::Silu);

    let MlpSpec::Moe(moe) = &spec.mlp_cfgs[1] else {
        return Err("Expected mlp_cfgs[1] to be Moe".into());
    };
    assert_eq!(moe.n_routed.get(), 128);
    assert_eq!(moe.top_k.get(), 8);
    assert_eq!(moe.intermediate, 512);
    assert_eq!(moe.act, ActKind::Silu);

    assert!(moe.shared.is_some(), "shared expert must be present");
    if let Some(shared) = &moe.shared {
        assert_eq!(shared.intermediate, 512);
        assert!(!shared.gated, "Bailing shared expert is ungated (Trap T3)");
    }

    let RoutingSpec::SigmoidGroupTopK(r) = &moe.routing else {
        return Err("Expected SigmoidGroupTopK routing".into());
    };
    assert_eq!(r.n_group, 8);
    assert_eq!(r.topk_group, 4);
    assert!(r.expert_bias);
    assert!((r.scaling - 2.5).abs() < f32::EPSILON);
    assert!(r.norm_topk);

    Ok(())
}

#[test]
fn test_bailing_config_to_spec_dims_and_quirks() {
    let Some(config) = real_config() else {
        return;
    };

    let spec = config.to_spec();

    assert_eq!(spec.arch, ArchId::BAILING);
    assert_eq!(spec.dims.hidden_size, 1536);
    assert_eq!(spec.dims.vocab_size, 157_184);
    assert_eq!(spec.dims.num_hidden_layers, 24);
    assert!(!spec.dims.tie_word_embeddings);

    assert_eq!(spec.norm.kind, NormKind::RmsNorm);
    assert!((spec.norm.eps - 1e-6).abs() < f64::EPSILON);

    assert_eq!(spec.rope.style, RopeStyle::Interleaved);
    assert!((spec.rope.theta - 6_000_000.0).abs() < f64::EPSILON);
    assert!((spec.rope.partial_rotary_factor - 0.5).abs() < f64::EPSILON);
    assert_eq!(spec.rope.scaling, RopeScaling::None);

    assert_eq!(spec.quirks.hidden_clip, Some(1000.0));
    assert!(spec.quirks.first_token_greedy);
    assert_eq!(spec.quirks.router_dtype, DType::BF16);
    assert!(spec.quirks.pregate_inference);
    assert_eq!(spec.quirks.kda_lower_bound, Some(-5.0));
}

#[test]
fn test_model_spec_serde_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let Some(config) = real_config() else {
        return Ok(());
    };

    let spec = config.to_spec();
    let json = serde_json::to_string(&spec)?;
    let back: ModelSpec = serde_json::from_str(&json)?;

    assert_eq!(spec, back);
    Ok(())
}

#[test]
fn test_bailing_config_serde_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let Some(config) = real_config() else {
        return Ok(());
    };

    let json = serde_json::to_string(&config)?;
    let back: BailingConfig = serde_json::from_str(&json)?;

    assert_eq!(config, back);
    Ok(())
}

#[test]
fn test_from_conversions_parity() {
    let Some(config) = real_config() else {
        return;
    };

    let spec_method = config.to_spec();
    let spec_from_ref: ModelSpec = (&config).into();
    let spec_from_val: ModelSpec = config.into();

    assert_eq!(spec_method, spec_from_ref);
    assert_eq!(spec_method, spec_from_val);
}
