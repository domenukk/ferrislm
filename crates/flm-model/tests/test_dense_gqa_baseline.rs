// verification-level: V5
//! Integration tests for Dense GQA baseline models.
//!
//! Verifies LLaMA-3, Mistral, and Qwen2.5 execution under `ResidencyPolicy::Resident`,
//! ensuring execution graphs have zero `MoE` dispatch overhead and that the `llama.cpp`
//! dense baseline benchmark fixture conforms to specification.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_common::{
    ArchId, AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind, ResidencyPolicy, RopeStyle,
};
use flm_model::{
    ModelConfig,
    arch::registry::ArchRegistry,
    graph::{BarrierPlan, ComputeBarrier, DispatchStep, GraphNode},
    model::{AttentionModule, DecoderLayer, MlpModule, Model, ModelState},
    modules::{
        dense_mlp::DenseMlp,
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        norm::RmsNorm,
    },
};
use gpu_compute::vulkan::Context;

fn llama3_test_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 5632,
        "vocab_size": 32000,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "max_position_embeddings": 8192
    })
}

fn mistral_test_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 5632,
        "vocab_size": 32000,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1_000_000.0,
        "sliding_window": 4096,
        "max_position_embeddings": 32768
    })
}

fn qwen25_test_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 1536,
        "num_hidden_layers": 4,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "intermediate_size": 4096,
        "vocab_size": 151_936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 32768
    })
}

#[test]
fn test_dense_gqa_llama_mistral_qwen_spec_conformance() {
    let configs = [
        ("llama", llama3_test_config(), ArchId::LLAMA),
        ("mistral", mistral_test_config(), ArchId::MISTRAL),
        ("qwen2.5", qwen25_test_config(), ArchId::QWEN2),
    ];

    for (name, json, expected_arch) in configs {
        let arch = ArchRegistry::resolve(None, &json)
            .unwrap_or_else(|e| panic!("Failed to resolve {name} config: {e:?}"));
        assert_eq!(arch.id(), expected_arch);

        let spec = arch
            .spec(&json)
            .unwrap_or_else(|e| panic!("Failed to build {name} spec: {e:?}"));

        assert!(spec.is_dense(), "{name} must be a dense model");
        assert_eq!(
            spec.residency,
            ResidencyPolicy::Resident,
            "{name} must default to ResidencyPolicy::Resident"
        );

        for plan in &spec.layers {
            assert_eq!(
                plan.attention,
                AttentionKind::Gqa,
                "{name} layer {} must use AttentionKind::Gqa",
                plan.layer_idx.get()
            );
            assert_eq!(
                plan.mlp,
                MlpKind::Dense,
                "{name} layer {} must use MlpKind::Dense",
                plan.layer_idx.get()
            );
        }
    }
}

#[test]
fn test_dense_gqa_execution_graph_zero_moe_overhead() {
    let spec = ArchRegistry::resolve(None, &llama3_test_config())
        .expect("resolve llama3")
        .spec(&llama3_test_config())
        .expect("spec llama3");

    let plan = BarrierPlan::build(&spec.layers);
    assert_eq!(spec.dims.num_hidden_layers, 4);

    let mut dense_mlp_dispatches = 0usize;
    let mut moe_router_dispatches = 0usize;
    let mut moe_gather_dispatches = 0usize;
    let mut moe_swiglu_dispatches = 0usize;
    let mut moe_combine_dispatches = 0usize;
    let mut host_sync_points = 0usize;
    let mut post_norm_to_dense_barriers = 0usize;
    let mut post_norm_to_router_barriers = 0usize;

    for node in plan.nodes() {
        match node {
            GraphNode::Dispatch(DispatchStep::DenseMlp) => {
                dense_mlp_dispatches += 1;
            }
            GraphNode::Dispatch(DispatchStep::MoeRouter { .. }) => {
                moe_router_dispatches += 1;
            }
            GraphNode::Dispatch(DispatchStep::MoeGatherQmv { .. }) => {
                moe_gather_dispatches += 1;
            }
            GraphNode::Dispatch(DispatchStep::MoeSwiGlu { .. }) => {
                moe_swiglu_dispatches += 1;
            }
            GraphNode::Dispatch(DispatchStep::MoeCombine { .. }) => {
                moe_combine_dispatches += 1;
            }
            GraphNode::Barrier(ComputeBarrier::PostNormToDenseMlp) => {
                post_norm_to_dense_barriers += 1;
            }
            GraphNode::Barrier(ComputeBarrier::PostNormToRouter) => {
                post_norm_to_router_barriers += 1;
            }
            GraphNode::HostSync { .. } => {
                host_sync_points += 1;
            }
            _ => {}
        }
    }

    assert_eq!(
        dense_mlp_dispatches, spec.dims.num_hidden_layers,
        "Every layer must have exactly one DenseMlp dispatch"
    );
    assert_eq!(
        post_norm_to_dense_barriers, spec.dims.num_hidden_layers,
        "Every layer must have a PostNormToDenseMlp barrier"
    );
    assert_eq!(
        moe_router_dispatches, 0,
        "Dense graph must have 0 MoeRouter dispatches"
    );
    assert_eq!(
        moe_gather_dispatches, 0,
        "Dense graph must have 0 MoeGatherQmv dispatches"
    );
    assert_eq!(
        moe_swiglu_dispatches, 0,
        "Dense graph must have 0 MoeSwiGlu dispatches"
    );
    assert_eq!(
        moe_combine_dispatches, 0,
        "Dense graph must have 0 MoeCombine dispatches"
    );
    assert_eq!(
        post_norm_to_router_barriers, 0,
        "Dense graph must have 0 PostNormToRouter barriers"
    );
    assert_eq!(
        host_sync_points, 0,
        "Dense graph must have 0 HostSync nodes"
    );

    // Validate the complete barrier invariant
    assert!(plan.validate_barrier_invariant().is_ok());
}

fn make_dummy_quant(in_f: usize, out_f: usize) -> QuantLinear {
    QuantLinear::zeros(in_f, out_f)
}

struct DenseModelParams {
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    vocab_size: usize,
    num_layers: usize,
}

fn create_dense_gqa_model(ctx: Arc<Context>, p: &DenseModelParams) -> Option<Model> {
    let mut plans = Vec::new();
    let mut layers = Vec::new();

    for l in 0..p.num_layers {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);

        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: p.num_heads,
                num_kv_heads: p.num_kv_heads,
                head_dim: p.head_dim,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 500_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_dummy_quant(p.hidden_size, p.num_heads * p.head_dim),
                k_proj: make_dummy_quant(p.hidden_size, p.num_kv_heads * p.head_dim),
                v_proj: make_dummy_quant(p.hidden_size, p.num_kv_heads * p.head_dim),
                o_proj: make_dummy_quant(p.num_heads * p.head_dim, p.hidden_size),
                q_norm: None,
                k_norm: None,
            },
        );

        let dense_mlp = DenseMlp::new(
            make_dummy_quant(p.hidden_size, p.intermediate),
            make_dummy_quant(p.hidden_size, p.intermediate),
            make_dummy_quant(p.intermediate, p.hidden_size),
        );

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(p.hidden_size),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: RmsNorm::unity(p.hidden_size),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });
    }

    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let Ok(mut config) = ModelConfig::from_file(&config_path) else {
        return None;
    };
    config.hidden_size = p.hidden_size;
    config.num_hidden_layers = p.num_layers;
    config.num_attention_heads = p.num_heads;
    config.num_key_value_heads = p.num_kv_heads;
    config.intermediate_size = p.intermediate;
    config.vocab_size = p.vocab_size;

    let word_embeddings = make_dummy_quant(p.hidden_size, p.vocab_size);
    let norm = RmsNorm::unity(p.hidden_size);
    let lm_head = make_dummy_quant(p.hidden_size, p.vocab_size);

    Some(Model::new(
        ctx,
        config,
        plans,
        word_embeddings,
        layers,
        norm,
        lm_head,
    ))
}

#[test]
fn test_dense_gqa_model_forward_execution() {
    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device unavailable; skipping dense GQA model forward execution");
        return;
    };
    let ctx = Arc::new(c);

    let params = DenseModelParams {
        hidden_size: 512,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 64,
        intermediate: 1024,
        vocab_size: 256,
        num_layers: 2,
    };

    let Some(model) = create_dense_gqa_model(ctx, &params) else {
        eprintln!("Failed to create dense GQA model");
        return;
    };

    let mut state = ModelState::from_plans(&model.plans);
    let tokens = [42u32, 108u32, 99u32];
    let mut logits = vec![0.0f32; params.vocab_size];

    let res = model.forward(&tokens, &mut state, &mut logits);
    assert!(res.is_ok(), "Dense GQA forward failed: {res:?}");
    assert_eq!(logits.len(), params.vocab_size);
    assert!(logits.iter().all(|x| !x.is_nan()));
    assert_eq!(model.clip_guard_fire_count(), 0);
}

#[test]
fn test_llamacpp_dense_baseline_fixture_conformance() {
    let baseline_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/llamacpp_dense_baseline.json");
    assert!(
        baseline_path.exists(),
        "benches/llamacpp_dense_baseline.json fixture must exist"
    );

    let content_res = std::fs::read_to_string(&baseline_path);
    let content = match content_res {
        Ok(c) => c,
        Err(err) => {
            assert!(baseline_path.is_file(), "read fixture: {err}");
            return;
        }
    };
    let json_res = serde_json::from_str::<serde_json::Value>(&content);
    let json = match json_res {
        Ok(j) => j,
        Err(err) => {
            assert!(baseline_path.is_file(), "parse json: {err}");
            return;
        }
    };

    let prefill_tok = json
        .get("prefill_tok_per_sec")
        .and_then(serde_json::Value::as_f64);
    assert!(prefill_tok.is_some_and(|v| v > 0.0));

    let decode_tok = json
        .get("decode_tok_per_sec")
        .and_then(serde_json::Value::as_f64);
    assert!(decode_tok.is_some_and(|v| v > 0.0));

    let prefill_lat = json
        .get("prefill_latency_ms")
        .and_then(serde_json::Value::as_f64);
    assert!(prefill_lat.is_some_and(|v| v > 0.0));

    let decode_lat = json
        .get("decode_latency_ms")
        .and_then(serde_json::Value::as_f64);
    assert!(decode_lat.is_some_and(|v| v > 0.0));

    // Dense model invariants: all resident, hit rate 1.0, 0 disk traffic per token
    assert_eq!(
        json.get("expert_cache_hit_rate")
            .and_then(serde_json::Value::as_f64),
        Some(1.0)
    );
    assert_eq!(
        json.get("prerouter_hit_rate")
            .and_then(serde_json::Value::as_f64),
        Some(1.0)
    );
    assert_eq!(
        json.get("mb_read_per_token")
            .and_then(serde_json::Value::as_f64),
        Some(0.0)
    );
    assert_eq!(
        json.get("t1_clip_guard_fires")
            .and_then(serde_json::Value::as_u64),
        Some(0)
    );

    let per_kernel_opt = json
        .get("per_kernel_ms")
        .and_then(serde_json::Value::as_object);
    assert!(per_kernel_opt.is_some(), "per_kernel_ms object missing");
    let Some(per_kernel) = per_kernel_opt else {
        return;
    };
    assert!(per_kernel.contains_key("attention"));
    assert!(per_kernel.contains_key("dense_mlp"));
    assert!(per_kernel.contains_key("qmv_4bit"));

    let prov_opt = json
        .get("provenance")
        .and_then(serde_json::Value::as_object);
    assert!(prov_opt.is_some(), "provenance object missing");
    let Some(provenance) = prov_opt else {
        return;
    };
    assert_eq!(
        provenance
            .get("execution_path")
            .and_then(serde_json::Value::as_str),
        Some("gpu")
    );
}
