// verification-level: V5
//! Tests for Mixtral-8x7B `PerExpert` layout, softmax routing, and engine support.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    ArchId, AttentionKind, CfgIdx, ExpertCount, ExpertLayout, LayerIdx, LayerPlan, MlpKind,
    RoutingSpec,
};
use flm_model::{
    ModelConfig,
    arch::registry::ArchRegistry,
    model::{AttentionModule, DecoderLayer, MlpModule, Model, ModelState},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use gpu_compute::vulkan::Context;

fn mixtral_test_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MixtralForCausalLM"],
        "model_type": "mixtral",
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "intermediate_size": 2048,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 1024,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 32768
    })
}

#[test]
fn test_mixtral_spec_resolution_per_expert() {
    let json = mixtral_test_config();
    let arch = ArchRegistry::resolve(None, &json).expect("resolve mixtral");
    assert_eq!(arch.id(), ArchId::MIXTRAL);

    let spec = arch.spec(&json).expect("spec mixtral");
    assert_eq!(spec.dims.hidden_size, 1024);
    assert_eq!(spec.dims.num_hidden_layers, 2);
    assert_eq!(spec.expert_layout(), ExpertLayout::PerExpert);

    for (i, plan) in spec.layers.iter().enumerate() {
        assert_eq!(plan.mlp, MlpKind::Moe);
        let cfg = spec.mlp_cfgs.get(plan.mlp_cfg.get()).expect("mlp cfg");
        let flm_common::MlpSpec::Moe(moe) = cfg else {
            panic!("Expected MoeSpec for layer {i}");
        };
        assert_eq!(moe.n_routed, ExpertCount::new(8));
        assert_eq!(moe.top_k, ExpertCount::new(2));
        assert_eq!(moe.layout, ExpertLayout::PerExpert);
        assert!(moe.shared.is_none(), "Mixtral has no shared expert");
        assert!(
            matches!(moe.routing, RoutingSpec::SoftmaxTopK(_)),
            "Mixtral must use SoftmaxTopK routing"
        );
    }
}

fn make_dummy_quant(in_f: usize, out_f: usize) -> QuantLinear {
    QuantLinear::zeros(in_f, out_f)
}

fn create_mixtral_moe_block(
    hidden_size: usize,
    intermediate: usize,
    num_experts: usize,
) -> MoeBlock {
    let mut experts = Vec::with_capacity(num_experts);
    for i in 0..num_experts {
        experts.push(ExpertBundle::new(
            i,
            make_dummy_quant(hidden_size, intermediate),
            make_dummy_quant(hidden_size, intermediate),
            make_dummy_quant(intermediate, hidden_size),
        ));
    }

    let mut block = MoeBlock::new(
        vec![0.05f32; num_experts * hidden_size],
        vec![0.0f32; num_experts],
        QuantLinear::zeros(0, 0),
        QuantLinear::zeros(0, 0),
        QuantLinear::zeros(0, 0),
        experts,
    )
    .expect("valid test MoE dimensions");
    block.top_k = 2;
    block.is_softmax_routing = true;
    block
}

#[test]
fn test_mixtral_moe_block_softmax_routing_cpu() {
    let hidden_size = 256;
    let intermediate = 512;
    let num_experts = 8;

    let moe = create_mixtral_moe_block(hidden_size, intermediate, num_experts);
    assert!(moe.is_softmax_routing);
    assert_eq!(moe.num_experts, 8);
    assert_eq!(moe.top_k, 2);
    assert_eq!(moe.shared_gate_proj.out_features, 0);

    let in_x = vec![0.1f32; hidden_size];
    let mut out_y = vec![0.0f32; hidden_size];
    moe.forward(&in_x, &mut out_y);

    assert_eq!(out_y.len(), hidden_size);
    assert!(out_y.iter().all(|v| v.is_finite()));

    // Verify router_softmax_topk_cpu directly
    let mut logits = vec![0.0f32; num_experts];
    moe.compute_router_logits(&in_x, &mut logits);
    let mut out_indices = vec![0u32; moe.top_k];
    let mut out_weights = vec![0.0f32; moe.top_k];
    flm_ops::kernels::moe::router_softmax_topk_cpu(
        &logits,
        moe.top_k,
        true,
        &mut out_indices,
        &mut out_weights,
    );

    assert_eq!(out_indices.len(), 2);
    assert_eq!(out_weights.len(), 2);
    assert!((out_indices[0] as usize) < num_experts);
    assert!((out_indices[1] as usize) < num_experts);
    assert_ne!(out_indices[0], out_indices[1]);

    // Softmax Top-2 weights must sum to 1.0
    let weight_sum: f32 = out_weights.iter().sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-5,
        "Softmax weights must sum to 1.0, got {weight_sum}"
    );
}

#[test]
fn test_mixtral_end_to_end_forward_execution() {
    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device context required");
        return;
    };
    let ctx = Arc::new(c);

    let hidden_size = 256;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 64;
    let intermediate = 512;
    let num_experts = 8;
    let vocab_size = 128;
    let num_layers = 2;

    let mut plans = Vec::new();
    let mut layers = Vec::new();

    for l in 0..num_layers {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);

        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads,
                num_kv_heads,
                head_dim,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 1_000_000.0,
                rope_style: flm_common::RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_dummy_quant(hidden_size, num_heads * head_dim),
                k_proj: make_dummy_quant(hidden_size, num_kv_heads * head_dim),
                v_proj: make_dummy_quant(hidden_size, num_kv_heads * head_dim),
                o_proj: make_dummy_quant(num_heads * head_dim, hidden_size),
                q_norm: None,
                k_norm: None,
            },
        );

        let moe = create_mixtral_moe_block(hidden_size, intermediate, num_experts);

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(hidden_size),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: RmsNorm::unity(hidden_size),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Moe(moe),
            prerouter: None,
        });
    }

    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path).expect("Parse base config");
    config.hidden_size = hidden_size;
    config.num_hidden_layers = num_layers;
    config.num_attention_heads = num_heads;
    config.num_key_value_heads = num_kv_heads;
    config.intermediate_size = intermediate;
    config.num_experts = num_experts;
    config.num_experts_per_tok = 2;
    config.vocab_size = vocab_size;

    let word_embeddings = make_dummy_quant(hidden_size, vocab_size);
    let norm = RmsNorm::unity(hidden_size);
    let lm_head = make_dummy_quant(hidden_size, vocab_size);

    let model = Model::new(ctx, config, plans, word_embeddings, layers, norm, lm_head);

    let mut state = ModelState::from_plans(&model.plans);
    let tokens = [12u32, 34u32];
    let mut logits = vec![0.0f32; vocab_size];

    let res = model.forward(&tokens, &mut state, &mut logits);
    assert!(res.is_ok(), "Mixtral forward execution failed: {res:?}");
    assert_eq!(logits.len(), vocab_size);
    assert!(logits.iter().all(|x| !x.is_nan()));
}
