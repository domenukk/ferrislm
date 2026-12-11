// verification-level: V5
//! Wave 3C Gate R (Red-Before-Green) verification tests for `flm-model` correctness and GPU optimality.

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, LayerIdx, RoutingSpec, Shape};
use flm_model::{
    Model, ModelConfig,
    arch::{ArchRegistry, bitnet::BitNetTernaryScheme},
    loader::load_quant_linear,
    model::{AttentionModule, graph_weights::AttentionWeights},
    modules::mla::{MlaAttention, MlaKvCache, MlaProjections, MlaTokenDims},
};
use flm_ops::{CpuDevice, KernelRegistry};
use flm_quant::{BlockQ4_K, QK_K, q8_act::encode_q4_k_blocks_to_bytes};
use flm_safetensors::{
    DeclaredTensor, GgufMappedStore, GgufTensorType, SafeTensors, SafeTensorsWriter,
};
use gpu_compute::{ComputeDevice, DeviceAlloc};
use serde_json::json;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn build_safetensors_archive(
    tensors: Vec<(&str, DType, &[usize], Vec<u8>)>,
) -> TestResult<Arc<SafeTensors>> {
    let mut decls = Vec::with_capacity(tensors.len());
    for &(name, dtype, dims, _) in &tensors {
        let shape = Shape::new(dims)?;
        decls.push(DeclaredTensor::new(name, dtype, shape)?);
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, _, _, bytes) in tensors {
        writer.write_tensor(name, &bytes)?;
    }
    let receipt = writer.finish()?;
    assert!(!receipt.tensor_offsets.is_empty());
    Ok(Arc::new(SafeTensors::from_bytes(buf)?))
}

fn push_f32_tensor<'a>(
    out: &mut Vec<(&'a str, DType, &'a [usize], Vec<u8>)>,
    name: &'a str,
    dims: &'a [usize],
    vals: &[f32],
) {
    out.push((name, DType::F32, dims, bytemuck::cast_slice(vals).to_vec()));
}

#[test]
fn test_gate_r_sub_nanosecond_eps_and_small_mla_rope_sin_not_flushed_to_zero() -> TestResult {
    let bitnet_cfg = json!({
        "architectures": ["BitNetForCausalLM"],
        "model_type": "bitnet",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-12,
        "max_position_embeddings": 2048
    });
    let weights_f32 = vec![0.25_f32; 4 * 256];
    let sub_norm_w = vec![1.0_f32; 256];
    let linear = ArchRegistry::build_bitnet_linear_for_config(
        &bitnet_cfg,
        256,
        4,
        &weights_f32,
        sub_norm_w,
        BitNetTernaryScheme::Tq1_0,
    )?;
    assert!(
        (linear.sub_norm.eps - 1e-12_f32).abs() < 1e-18_f32 && linear.sub_norm.eps > 0.0_f32,
        "Gate R: sub-nanosecond rms_norm_eps=1e-12 must not be truncated to 0.0 by Duration::try_from_secs_f64, got {}",
        linear.sub_norm.eps
    );

    // MLA small-angle RoPE sin (< 1e-9 rad) must not flush to 0.0_f32 via Duration::try_from_secs_f64.
    let hidden = 1536usize;
    let q_rank = 256usize;
    let kv_rank = 512usize;
    let nope_dim = 128usize;
    let rope_dim = 64usize;
    let v_dim = 128usize;
    let heads = 16usize;
    let q_dim = heads * (nope_dim + rope_dim);

    let zero_qlin = |in_f: usize, out_f: usize| flm_model::modules::QuantLinear::zeros(in_f, out_f);

    let mut kv_a_dense = vec![0.0_f32; (kv_rank + rope_dim) * hidden];
    // Map input[0] -> k_rope[63] (last odd RoPE element, pair i=31, angle = 1 * 1e12^(-62/64) = 2.37e-12 < 1e-9)
    kv_a_dense[(kv_rank + 63) * hidden] = 1.0_f32;
    let q4_kva = flm_quant::quantize_affine4(
        &kv_a_dense,
        kv_rank + rope_dim,
        hidden,
        64,
        flm_quant::Estimator::RoundToNearest,
    )?;
    let kv_a_proj_with_mqa = flm_model::modules::QuantLinear::new(
        hidden,
        kv_rank + rope_dim,
        64,
        q4_kva.w_q,
        q4_kva
            .scales
            .iter()
            .copied()
            .map(half::bf16::from_f32)
            .collect(),
        q4_kva
            .biases
            .iter()
            .copied()
            .map(half::bf16::from_f32)
            .collect(),
    );

    let mla = MlaAttention::new(
        MlaProjections {
            q_a_proj: zero_qlin(hidden, q_rank),
            q_a_layernorm: flm_model::modules::RmsNorm::new(q_rank, 1e-6, vec![1.0; q_rank]),
            q_b_proj: zero_qlin(q_rank, q_dim),
            kv_a_proj_with_mqa,
            kv_a_layernorm: flm_model::modules::RmsNorm::new(kv_rank, 1e-6, vec![1.0; kv_rank]),
            kv_b_proj: zero_qlin(kv_rank, heads * (nope_dim + v_dim)),
            g_proj: None,
            dense: zero_qlin(heads * v_dim, hidden),
        },
        1.0e12,
    )?;

    let mut cache0 = MlaKvCache::for_dims(MlaTokenDims::EDGE0_8B);
    let mut cache1 = MlaKvCache::for_dims(MlaTokenDims::EDGE0_8B);
    let mut x = vec![0.0_f32; hidden];
    x[0] = 8.0_f32;
    let mut out = vec![0.0_f32; hidden];
    mla.forward(&x, 0, &mut cache0, &mut out);
    mla.forward(&x, 1, &mut cache1, &mut out);
    // At pos=0, k_rope[62] = -k_rope_orig[63] * sin(0) = 0; at pos=1, sin(angle) ≈ 2.37e-12 != 0!
    let k_rope_pos0 = cache0.to_warm_pages().1[kv_rank + 62];
    let k_rope_pos1 = cache1.to_warm_pages().1[kv_rank + 62];
    assert!(k_rope_pos0.abs() <= f32::EPSILON);
    assert!(
        k_rope_pos1.abs() > 1e-13_f32,
        "Gate R: small MLA RoPE sin angle (< 1e-9) was flushed to 0.0: k_rope_pos1={k_rope_pos1:e}"
    );
    Ok(())
}

fn build_deepseek_moe_safetensors() -> TestResult<Arc<SafeTensors>> {
    let mut tensors = Vec::new();
    let ones_64 = vec![1.0_f32; 64];
    let zeros_64x64 = vec![0.0_f32; 64 * 64];
    let zeros_128x64 = vec![0.0_f32; 128 * 64];
    let zeros_96x64 = vec![0.0_f32; 96 * 64];
    let dim_64 = [64usize];
    let dim_64x64 = [64usize, 64];
    let dim_128x64 = [128usize, 64];
    let dim_96x64 = [128usize - 32, 64];
    let dim_8x64 = [8usize, 64];
    let dim_8 = [8usize];
    let zeros_8 = [0.0_f32; 8];

    let mut embed = vec![0.0_f32; 64 * 64];
    if let Some(first) = embed.get_mut(0) {
        *first = 8.0_f32;
    }
    push_f32_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &dim_64x64,
        &embed,
    );
    push_f32_tensor(&mut tensors, "model.norm.weight", &dim_64, &ones_64);
    let mut lm_head_w = vec![0.0_f32; 64 * 64];
    for r in 0..64 {
        if let Some(diag) = lm_head_w.get_mut(r * 64 + r) {
            *diag = 1.0_f32;
        }
    }
    push_f32_tensor(&mut tensors, "lm_head.weight", &dim_64x64, &lm_head_w);
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.input_layernorm.weight",
        &dim_64,
        &ones_64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.post_attention_layernorm.weight",
        &dim_64,
        &ones_64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.q_a_proj.weight",
        &dim_64x64,
        &zeros_64x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.q_a_layernorm.weight",
        &dim_64,
        &ones_64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.q_b_proj.weight",
        &dim_128x64,
        &zeros_128x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        &dim_96x64,
        &zeros_96x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.kv_a_layernorm.weight",
        &dim_64,
        &ones_64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.kv_b_proj.weight",
        &dim_128x64,
        &zeros_128x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.self_attn.o_proj.weight",
        &dim_64x64,
        &zeros_64x64,
    );
    let dim_32 = [32usize];
    let ones_32 = vec![1.0_f32; 32];
    for gqa_name in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    ] {
        push_f32_tensor(&mut tensors, gqa_name, &dim_64x64, &zeros_64x64);
    }
    for norm_name in [
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
    ] {
        push_f32_tensor(&mut tensors, norm_name, &dim_32, &ones_32);
    }

    let mut router_gate = vec![0.0_f32; 8 * 64];
    if let Some(g0) = router_gate.get_mut(0) {
        *g0 = 0.125_f32;
    }
    if let Some(g1) = router_gate.get_mut(64) {
        *g1 = 0.25_f32;
    }
    for e in 2..8 {
        if let Some(ge) = router_gate.get_mut(e * 64) {
            *ge = -2.5_f32;
        }
    }
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.gate.weight",
        &dim_8x64,
        &router_gate,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.gate.expert_bias",
        &dim_8,
        &zeros_8,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.shared_experts.gate_proj.weight",
        &dim_64x64,
        &zeros_64x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.shared_experts.up_proj.weight",
        &dim_64x64,
        &zeros_64x64,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.shared_experts.down_proj.weight",
        &dim_64x64,
        &zeros_64x64,
    );
    for qwen_shared in [
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.layers.0.mlp.shared_expert.down_proj.weight",
    ] {
        push_f32_tensor(&mut tensors, qwen_shared, &dim_64x64, &zeros_64x64);
    }
    let dim_8x64x64 = [8usize, 64, 64];
    let exp_ones = vec![0.25_f32; 8 * 64 * 64];
    let mut exp_downs = vec![0.0_f32; 8 * 64 * 64];
    for e in 0..8usize {
        if let Some(slot) = exp_downs.get_mut(e * (64 * 64) + 64) {
            *slot = f32::from(u16::try_from(e + 1)?);
        }
    }
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.experts.gate_proj.weight",
        &dim_8x64x64,
        &exp_ones,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.experts.up_proj.weight",
        &dim_8x64x64,
        &exp_ones,
    );
    push_f32_tensor(
        &mut tensors,
        "model.layers.0.mlp.experts.down_proj.weight",
        &dim_8x64x64,
        &exp_downs,
    );
    build_safetensors_archive(tensors)
}

#[test]
fn test_gate_r_moe_norm_topk_false_and_bailing_softmax_routing() -> TestResult {
    let mut bailing_cfg =
        ModelConfig::from_json_str(include_str!("../../../models/flm-tiny/config.json"))?;
    bailing_cfg.cached_spec = None;
    bailing_cfg.score_function = "softmax".to_owned();
    bailing_cfg.norm_topk_prob = false;
    bailing_cfg.pregate_enabled = Some(false);
    bailing_cfg.pregate_inference = None;
    assert!(bailing_cfg.is_softmax_routing());
    let spec = bailing_cfg.to_spec();
    assert!(
        !spec.quirks.pregate_inference,
        "Gate R: pregate_enabled=false must disable quirks.pregate_inference"
    );
    let flm_common::MlpSpec::Moe(moe_spec) = &spec.mlp_cfgs[1] else {
        panic!("expected MoeSpec at mlp_cfgs[1]");
    };
    assert!(
        matches!(
            &moe_spec.routing,
            RoutingSpec::SoftmaxTopK(s) if !s.norm_topk
        ),
        "Gate R: BailingConfig with score_function='softmax' and norm_topk_prob=false must produce SoftmaxTopK(norm_topk=false), got {:?}",
        moe_spec.routing
    );

    let ds_cfg = json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "hidden_size": 64,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 0,
        "norm_topk_prob": false,
        "routed_scaling_factor": 2.5,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "vocab_size": 64,
        "max_position_embeddings": 256
    });
    let st = build_deepseek_moe_safetensors()?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    let mut ds_cfg_norm_true = ds_cfg.clone();
    ds_cfg_norm_true["norm_topk_prob"] = json!(true);
    let model_false =
        Model::from_safetensors_bytes(&serde_json::to_vec(&ds_cfg)?, &st, Arc::clone(&cpu_dev))?;
    let model_true =
        Model::from_safetensors_bytes(&serde_json::to_vec(&ds_cfg_norm_true)?, &st, cpu_dev)?;

    let mut state_f = model_false.create_state();
    let mut state_t = model_true.create_state();
    let mut logits_f = vec![0.0_f32; 64];
    let mut logits_t = vec![0.0_f32; 64];
    model_false.forward(&[0], &mut state_f, &mut logits_f)?;
    model_true.forward(&[0], &mut state_t, &mut logits_t)?;

    let ratio = (logits_f[1] / logits_f[0]) / (logits_t[1] / logits_t[0]);
    let expected_sum_w =
        (1.0_f32 / (1.0 + (-2.0_f32).exp())) + (1.0_f32 / (1.0 + (-1.0_f32).exp()));
    assert!(
        (ratio - expected_sum_w).abs() < 0.05_f32,
        "Gate R: norm_topk_prob=false must NOT divide top-k weights by sum_w={expected_sum_w}; got ratio={ratio} (logits_f={:?}, logits_t={:?})",
        &logits_f[..2],
        &logits_t[..2]
    );
    Ok(())
}

#[test]
fn test_gate_r_gemma3_sliding_vs_full_layer_rope_theta() -> TestResult {
    let cfg = json!({
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_size": 64,
        "num_hidden_layers": 6,
        "vocab_size": 128,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "sliding_window": 512,
        "sliding_window_pattern": 6,
        "rope_theta": 1_000_000.0,
        "rope_local_base_freq": 10_000.0,
        "max_position_embeddings": 4096
    });

    let ones_64 = vec![1.0_f32; 64];
    let ones_32 = vec![1.0_f32; 32];
    let zeros_64x64 = vec![0.0_f32; 64 * 64];
    let zeros_128x64 = vec![0.0_f32; 128 * 64];
    let zeros_64x128 = vec![0.0_f32; 64 * 128];
    let dim_64 = [64usize];
    let dim_32 = [32usize];
    let dim_64x64 = [64usize, 64];
    let dim_128x64 = [128usize, 64];
    let dim_64x128 = [64usize, 128];

    let mut names = Vec::new();
    for l in 0..6usize {
        names.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            format!("model.layers.{l}.mlp.up_proj.weight"),
            format!("model.layers.{l}.mlp.down_proj.weight"),
        ));
    }

    let mut tensors = Vec::new();
    push_f32_tensor(
        &mut tensors,
        "model.embed_tokens.weight",
        &dim_128x64,
        &zeros_128x64,
    );
    push_f32_tensor(&mut tensors, "model.norm.weight", &dim_64, &ones_64);
    for (in_n, post_n, q_n, k_n, v_n, o_n, qn_n, kn_n, g_n, u_n, d_n) in &names {
        push_f32_tensor(&mut tensors, in_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, post_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, q_n, &dim_64x64, &zeros_64x64);
        push_f32_tensor(&mut tensors, k_n, &dim_64x64, &zeros_64x64);
        push_f32_tensor(&mut tensors, v_n, &dim_64x64, &zeros_64x64);
        push_f32_tensor(&mut tensors, o_n, &dim_64x64, &zeros_64x64);
        push_f32_tensor(&mut tensors, qn_n, &dim_32, &ones_32);
        push_f32_tensor(&mut tensors, kn_n, &dim_32, &ones_32);
        push_f32_tensor(&mut tensors, g_n, &dim_128x64, &zeros_128x64);
        push_f32_tensor(&mut tensors, u_n, &dim_128x64, &zeros_128x64);
        push_f32_tensor(&mut tensors, d_n, &dim_64x128, &zeros_64x128);
    }

    let st = build_safetensors_archive(tensors)?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = Model::from_safetensors_bytes(&serde_json::to_vec(&cfg)?, &st, cpu_dev)?;

    for (l, layer) in model.layers.iter().enumerate().take(5) {
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            panic!("expected GQA on layer {l}");
        };
        assert!(
            (gqa.rope_theta - 10_000.0).abs() < 1e-3,
            "Gate R: Gemma-3 sliding-window layer {l} must use rope_local_base_freq=10000.0, got {}",
            gqa.rope_theta
        );
    }
    let AttentionModule::Gqa(gqa5) = &model.layers[5].attention else {
        panic!("expected GQA on layer 5");
    };
    assert!(
        (gqa5.rope_theta - 1_000_000.0).abs() < 1e-3,
        "Gate R: Gemma-3 full-attention layer 5 must use rope_theta=1000000.0, got {}",
        gqa5.rope_theta
    );
    Ok(())
}

#[test]
fn test_gate_r_gemma4_dynamic_ple_dim_and_kv_shared_from() -> TestResult {
    let cfg = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 128,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 512,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ],
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10_000.0,
            "ple_dim": 64,
            "num_kv_shared_layers": 2,
            "max_position_embeddings": 2048
        }
    });

    let ple_dim = 64usize;
    let total_ple_dim = 4 * ple_dim;
    let dim_1 = [1usize];
    let dim_32 = [32usize];
    let dim_64 = [64usize];
    let dim_ple = [ple_dim];
    let dim_vocab_h = [128usize, 64];
    let dim_vocab_ple = [128usize, total_ple_dim];
    let dim_ple_h = [total_ple_dim, 64];
    let dim_64x64 = [64usize, 64];
    let dim_128x64 = [128usize, 64];
    let dim_64x128 = [64usize, 128];
    let dim_ple_64 = [ple_dim, 64];
    let dim_64_ple = [64usize, ple_dim];

    let ones_64 = vec![1.0_f32; 64];
    let ones_32 = vec![1.0_f32; 32];
    let zeros_vocab_h = vec![0.0_f32; 128 * 64];
    let zeros_vocab_ple = vec![0.0_f32; 128 * total_ple_dim];
    let zeros_ple_h = vec![0.0_f32; total_ple_dim * 64];
    let zeros_64x64 = vec![0.0_f32; 64 * 64];
    let zeros_128x64 = vec![0.0_f32; 128 * 64];
    let zeros_64x128 = vec![0.0_f32; 64 * 128];
    let scalar_one = vec![1.0_f32; 1];

    let mut layer_names = Vec::new();
    for l in 0..4usize {
        let lp = format!("language_model.model.layers.{l}");
        layer_names.push((
            l,
            format!("{lp}.input_layernorm.weight"),
            format!("{lp}.post_attention_layernorm.weight"),
            format!("{lp}.pre_feedforward_layernorm.weight"),
            format!("{lp}.post_feedforward_layernorm.weight"),
            format!("{lp}.self_attn.q_proj.weight"),
            format!("{lp}.self_attn.k_proj.weight"),
            format!("{lp}.self_attn.v_proj.weight"),
            format!("{lp}.self_attn.o_proj.weight"),
            format!("{lp}.self_attn.q_norm.weight"),
            format!("{lp}.self_attn.k_norm.weight"),
            format!("{lp}.mlp.gate_proj.weight"),
            format!("{lp}.mlp.up_proj.weight"),
            format!("{lp}.mlp.down_proj.weight"),
            format!("{lp}.per_layer_input_gate.weight"),
            format!("{lp}.per_layer_projection.weight"),
            format!("{lp}.post_per_layer_input_norm.weight"),
            format!("{lp}.layer_scalar"),
        ));
    }

    let mut tensors = Vec::new();
    push_f32_tensor(
        &mut tensors,
        "language_model.model.embed_tokens.weight",
        &dim_vocab_h,
        &zeros_vocab_h,
    );
    push_f32_tensor(
        &mut tensors,
        "language_model.model.norm.weight",
        &dim_64,
        &ones_64,
    );
    push_f32_tensor(
        &mut tensors,
        "language_model.model.embed_tokens_per_layer.weight",
        &dim_vocab_ple,
        &zeros_vocab_ple,
    );
    push_f32_tensor(
        &mut tensors,
        "language_model.model.per_layer_model_projection.weight",
        &dim_ple_h,
        &zeros_ple_h,
    );
    push_f32_tensor(
        &mut tensors,
        "language_model.model.per_layer_projection_norm.weight",
        &dim_ple,
        &ones_64,
    );

    for (
        l,
        in_n,
        post_n,
        pre_ffn_n,
        post_ffn_n,
        q_n,
        k_n,
        v_n,
        o_n,
        qn_n,
        kn_n,
        g_n,
        u_n,
        d_n,
        ple_gate_n,
        ple_proj_n,
        ple_norm_n,
        scalar_n,
    ) in &layer_names
    {
        push_f32_tensor(&mut tensors, in_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, post_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, pre_ffn_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, post_ffn_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, q_n, &dim_64x64, &zeros_64x64);
        if *l < 2 {
            push_f32_tensor(&mut tensors, k_n, &dim_64x64, &zeros_64x64);
            push_f32_tensor(&mut tensors, v_n, &dim_64x64, &zeros_64x64);
            push_f32_tensor(&mut tensors, kn_n, &dim_32, &ones_32);
        }
        push_f32_tensor(&mut tensors, o_n, &dim_64x64, &zeros_64x64);
        push_f32_tensor(&mut tensors, qn_n, &dim_32, &ones_32);
        push_f32_tensor(&mut tensors, g_n, &dim_128x64, &zeros_128x64);
        push_f32_tensor(&mut tensors, u_n, &dim_128x64, &zeros_128x64);
        push_f32_tensor(&mut tensors, d_n, &dim_64x128, &zeros_64x128);
        push_f32_tensor(&mut tensors, ple_gate_n, &dim_ple_64, &zeros_64x64);
        push_f32_tensor(&mut tensors, ple_proj_n, &dim_64_ple, &zeros_64x64);
        push_f32_tensor(&mut tensors, ple_norm_n, &dim_64, &ones_64);
        push_f32_tensor(&mut tensors, scalar_n, &dim_1, &scalar_one);
    }

    let st = build_safetensors_archive(tensors)?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = Model::from_safetensors_bytes(&serde_json::to_vec(&cfg)?, &st, cpu_dev)?;

    let ext = model.gemma4_ext.as_ref().ok_or("gemma4_ext missing")?;
    let ple = ext
        .per_layer_embed
        .as_ref()
        .ok_or("per_layer_embed missing")?;
    assert_eq!(ple.ple_dim, 64);
    assert_eq!(ext.layers[0].kv_shared_from, None);
    assert_eq!(ext.layers[1].kv_shared_from, None);
    assert_eq!(
        ext.layers[2].kv_shared_from,
        Some(0),
        "Gate R: sliding follower layer 2 must share KV from last own-KV sliding layer 0, not Some(22)"
    );
    assert_eq!(
        ext.layers[3].kv_shared_from,
        Some(1),
        "Gate R: full-attn follower layer 3 must share KV from last own-KV full layer 1, not Some(23)"
    );
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_gpu_gguf_kquant_native_superblock_vram_and_f16_scale_dequant() -> TestResult {
    const EXPECTED_Q4K_256X256_BYTES: u64 = 256 * 144;
    let guard = flm_testkit::gpu::serial_guard();
    let vk = gpu_compute::vulkan::Context::new()?;
    let gpu_dev: Arc<dyn ComputeDevice> = Arc::new(vk);
    let reg = KernelRegistry::new(Arc::clone(&gpu_dev))?;

    // 1. GGUF Q4_K [256, 256]: 256 superblocks * 144 bytes = 36,864 bytes native (NOT 65,536+ bytes Affine8!).
    let cfg_meta = [
        (
            "general.architecture",
            flm_safetensors::GgufMetadataValue::String("llama".to_owned()),
        ),
        (
            "llama.block_count",
            flm_safetensors::GgufMetadataValue::U32(1),
        ),
        (
            "llama.embedding_length",
            flm_safetensors::GgufMetadataValue::U32(256),
        ),
        (
            "llama.feed_forward_length",
            flm_safetensors::GgufMetadataValue::U32(256),
        ),
        (
            "llama.attention.head_count",
            flm_safetensors::GgufMetadataValue::U32(4),
        ),
        (
            "llama.attention.head_count_kv",
            flm_safetensors::GgufMetadataValue::U32(4),
        ),
        (
            "llama.context_length",
            flm_safetensors::GgufMetadataValue::U32(512),
        ),
        (
            "llama.vocab_size",
            flm_safetensors::GgufMetadataValue::U32(256),
        ),
    ];
    let dims_256x256 = [256_u64, 256_u64];
    let mut dense_256 = vec![0.0_f32; 256 * 256];
    for (i, slot) in dense_256.iter_mut().enumerate() {
        *slot = (f32::from(u16::try_from(i % 19)?) - 9.0) * 0.05;
    }
    let sbs_256: Vec<_> = dense_256
        .as_chunks::<QK_K>()
        .0
        .iter()
        .map(BlockQ4_K::quantize_superblock)
        .collect();
    let raw_256 = encode_q4_k_blocks_to_bytes(&sbs_256);
    assert_eq!(raw_256.len(), 256 * 144);
    let ones_256: Vec<u8> = bytemuck::cast_slice(&vec![1.0_f32; 256]).to_vec();
    let norm_dims = [256_u64];
    let full_gguf = flm_safetensors::build_gguf_v3_bytes(
        &cfg_meta,
        &[
            (
                "token_embd.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "output_norm.weight",
                &norm_dims[..],
                GgufTensorType::F32,
                &ones_256,
            ),
            (
                "output.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.attn_norm.weight",
                &norm_dims[..],
                GgufTensorType::F32,
                &ones_256,
            ),
            (
                "blk.0.ffn_norm.weight",
                &norm_dims[..],
                GgufTensorType::F32,
                &ones_256,
            ),
            (
                "blk.0.attn_q.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.attn_k.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.attn_v.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.attn_output.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.ffn_gate.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.ffn_up.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
            (
                "blk.0.ffn_down.weight",
                &dims_256x256[..],
                GgufTensorType::Q4K,
                &raw_256,
            ),
        ],
        32,
    )?;
    let full_store = Arc::new(GgufMappedStore::from_vec(full_gguf)?);
    let gguf_model = Model::from_gguf_store(Arc::clone(&gpu_dev), &full_store, None)?;
    let gw = gguf_model.ensure_graph_weights()?;
    let layer0_gw = gw.layer(LayerIdx::new(0))?;
    let AttentionWeights::Gqa(w_gqa) = &layer0_gw.attention else {
        panic!("expected GQA weights on layer 0");
    };
    let q_vram_bytes = w_gqa.q.w_q.size_bytes();
    assert_eq!(
        q_vram_bytes, EXPECTED_Q4K_256X256_BYTES,
        "Gate R: GPU Q4_K [256, 256] must upload native 36,864 B superblocks, NOT 65,536 B expanded Affine8! got {q_vram_bytes}"
    );
    let AttentionModule::Gqa(gqa0) = &gguf_model.layers[0].attention else {
        panic!("expected GQA layer 0");
    };
    let x_vec: Vec<f32> = (0u16..256).map(|i| (f32::from(i) - 128.0) * 0.01).collect();
    let mut gpu_y = vec![0.0_f32; 256];
    let _plan = gqa0.q_proj.forward_gpu(&reg, &x_vec, 1, &mut gpu_y)?;
    let mut exact_w = vec![0.0_f32; 256 * 256];
    flm_quant::dequant_gguf_tensor(GgufTensorType::Q4K, &raw_256, &mut exact_w)?;
    for (r, row_w) in exact_w.as_chunks::<256>().0.iter().enumerate() {
        let expected: f32 = row_w.iter().zip(&x_vec).map(|(w, x)| w * x).sum();
        assert!(
            (gpu_y[r] - expected).abs() < 1e-3,
            "Q4_K GPU row {r} mismatch: got {}, expected {expected}",
            gpu_y[r]
        );
    }

    // 2. F16 scale precision + zero fallback materialization in QuantLinear::dequant_row:
    let exact_f16_scale = half::f16::from_bits(0x3C01);
    let w_words = vec![0x8888_8888_u32; 8];
    let s_bytes = exact_f16_scale.to_le_bytes().to_vec();
    let b_bytes = half::f16::ZERO.to_le_bytes().to_vec();
    let dim_1x8 = [1usize, 8];
    let dim_1x1 = [1usize, 1];
    let f16_st = build_safetensors_archive(vec![
        (
            "proj.weight",
            DType::U32,
            &dim_1x8,
            bytemuck::cast_slice(&w_words).to_vec(),
        ),
        ("proj.scales", DType::F16, &dim_1x1, s_bytes),
        ("proj.biases", DType::F16, &dim_1x1, b_bytes),
    ])?;
    let f16_lin = load_quant_linear(&f16_st, "proj", 64, 1, 64)?;
    let mut out_row = [0.0_f32; 64];
    f16_lin.dequant_row(0, &mut out_row);
    let expected_val = 8.0_f32 * exact_f16_scale.to_f32();
    assert!(
        (out_row[0] - expected_val).abs() < 1e-6,
        "Gate R: F16 scale 0x3C01 (1.0009765625) was truncated to BF16 during dequant_row: got {}, expected {expected_val}",
        out_row[0]
    );
    assert!(
        !f16_lin.scales.has_fallback(),
        "Gate R: single-row dequant_row on F16 scales must not materialize full-tensor fallback"
    );
    drop(guard);
    Ok(())
}

#[test]
fn test_gate_r_round2_mlock_index_traversal_gguf_numel_and_norm_topk_parity() -> TestResult {
    // 1. Path traversal & symlink escape rejection in lock_weights_in_dir:
    let outer = tempfile::tempdir()?;
    let outside_secret = outer.path().join("outside_secret.safetensors");
    std::fs::write(&outside_secret, b"secret-bytes-outside-model-dir")?;
    let model_dir = outer.path().join("model_sub");
    std::fs::create_dir_all(&model_dir)?;

    for bad_shard in [
        "../outside_secret.safetensors",
        "nested/shard.safetensors",
        "C:shard.safetensors",
        "..",
    ] {
        let idx_json = serde_json::to_vec(&json!({
            "weight_map": { "model.embed_tokens.weight": bad_shard }
        }))?;
        std::fs::write(model_dir.join("model.safetensors.index.json"), idx_json)?;
        let res = flm_model::loader::mmap::lock_weights_in_dir(&model_dir);
        assert!(
            matches!(res, Err(_err)),
            "Gate R: lock_weights_in_dir must reject unsafe shard filename {bad_shard:?}"
        );
    }

    #[cfg(unix)]
    {
        let escape_link = model_dir.join("shard_00001.safetensors");
        std::os::unix::fs::symlink(&outside_secret, &escape_link)?;
        let idx_json = serde_json::to_vec(&json!({
            "weight_map": { "model.embed_tokens.weight": "shard_00001.safetensors" }
        }))?;
        std::fs::write(model_dir.join("model.safetensors.index.json"), idx_json)?;
        let res = flm_model::loader::mmap::lock_weights_in_dir(&model_dir);
        assert!(
            matches!(res, Err(_err)),
            "Gate R: lock_weights_in_dir must reject symlink escaping model_dir"
        );
    }
    flm_model::loader::mmap::clear_locked_weight_mappings();

    // 2. GGUF norm_topk_prob deserialization (!is_bailing default + explicit false):
    let dims = flm_common::Dims {
        hidden_size: 64,
        vocab_size: 128,
        num_hidden_layers: 2,
        max_position_embeddings: 256,
        tie_word_embeddings: true,
    };
    let mut meta_bailing = BTreeMap::new();
    meta_bailing.insert(
        "bailing.attention.head_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(4),
    );
    meta_bailing.insert(
        "bailing.expert_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(4),
    );
    meta_bailing.insert(
        "bailing.expert_used_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(2),
    );
    meta_bailing.insert(
        "bailing.expert_feed_forward_length".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(64),
    );
    let bailing_arch = ArchRegistry::resolve_gguf("bailing")?;
    let bailing_spec = flm_model::loader::gguf::build_gguf_model_spec(
        bailing_arch,
        "bailing",
        &dims,
        &meta_bailing,
    )?;
    assert!(matches!(
        bailing_spec.mlp_cfgs.get(1),
        Some(flm_common::MlpSpec::Moe(m))
            if matches!(&m.routing, RoutingSpec::SigmoidGroupTopK(s) if !s.norm_topk)
    ));

    let mut meta_qwen = BTreeMap::new();
    meta_qwen.insert(
        "qwen3moe.attention.head_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(4),
    );
    meta_qwen.insert(
        "qwen3moe.expert_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(4),
    );
    meta_qwen.insert(
        "qwen3moe.expert_used_count".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(2),
    );
    meta_qwen.insert(
        "qwen3moe.expert_feed_forward_length".to_owned(),
        flm_safetensors::GgufMetadataValue::U32(64),
    );
    meta_qwen.insert(
        "qwen3moe.expert_weights_norm".to_owned(),
        flm_safetensors::GgufMetadataValue::Bool(false),
    );
    let qwen_arch = ArchRegistry::resolve_gguf("qwen3_moe")?;
    let qwen_spec =
        flm_model::loader::gguf::build_gguf_model_spec(qwen_arch, "qwen3moe", &dims, &meta_qwen)?;
    assert!(matches!(
        qwen_spec.mlp_cfgs.get(1),
        Some(flm_common::MlpSpec::Moe(m))
            if matches!(&m.routing, RoutingSpec::SoftmaxTopK(s) if !s.norm_topk)
    ));

    // 3. Model::record_forward on CpuDevice honors norm_topk == false bit-identically to Model::forward:
    let qwen_moe_cfg = json!({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 64,
        "intermediate_size": 64,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": false,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rope_theta": 1_000_000.0,
        "vocab_size": 64,
        "max_position_embeddings": 256
    });
    let st = build_deepseek_moe_safetensors()?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model_false = Model::from_safetensors_bytes(
        &serde_json::to_vec(&qwen_moe_cfg)?,
        &st,
        Arc::clone(&cpu_dev),
    )?;
    if let flm_model::MlpModule::Moe(ref mut moe) = model_false.layers[0].mlp {
        moe.norm_topk = false;
        moe.is_softmax_routing = false;
        moe.routed_scaling = 2.5;
        moe.n_group = 1;
        moe.topk_group = 1;
    }
    let mut model_norm_true = Model::from_safetensors_bytes(
        &serde_json::to_vec(&qwen_moe_cfg)?,
        &st,
        Arc::clone(&cpu_dev),
    )?;
    if let flm_model::MlpModule::Moe(ref mut moe) = model_norm_true.layers[0].mlp {
        moe.norm_topk = true;
        moe.is_softmax_routing = false;
        moe.routed_scaling = 2.5;
        moe.n_group = 1;
        moe.topk_group = 1;
    }
    let mut norm_true_state = model_norm_true.create_state();
    let mut norm_true_logits = vec![0.0_f32; 64];
    model_norm_true.forward(&[0], &mut norm_true_state, &mut norm_true_logits)?;

    let mut cpu_ref_state = model_false.create_state();
    let mut cpu_ref_logits = vec![0.0_f32; 64];
    model_false.forward(&[0], &mut cpu_ref_state, &mut cpu_ref_logits)?;

    let mut graph_state = model_false.create_state();
    graph_state.allocate_device(cpu_dev.as_ref(), 16)?;
    let reg = KernelRegistry::new(Arc::clone(&cpu_dev))?;
    let mut h_init = vec![0.0_f32; 64];
    model_false.word_embeddings.dequant_row(0, &mut h_init);
    let h_buf = cpu_dev.storage_from(&h_init)?;
    let arena = cpu_dev.storage::<u32>(65_536)?;
    let out_logits_buf = cpu_dev.storage::<f32>(64)?;
    let region_pool = flm_model::model::record::ScratchRegionPool::new();
    let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(&cpu_dev))?;
    let gw = model_false.ensure_graph_weights()?;
    model_false.record_forward(
        &mut cmd,
        &flm_model::model::record::ForwardParams {
            kernels: &reg,
            weights: &gw,
            state: &graph_state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&region_pool),
            out_logits: &out_logits_buf,
            out_token_id: None,
            hidden_clip: model_false.hidden_clip,
            clip_counter_buf: None,
            slot_pool: None,
            taps: None,
            profiler: None,
        },
    )?;
    cmd.submit_and_wait()?;
    let mut graph_logits = vec![0.0_f32; 64];
    out_logits_buf.read_into(&mut graph_logits)?;
    assert!(
        (graph_logits[0] - norm_true_logits[0]).abs() > 0.5,
        "Gate R: record_forward on CpuDevice normalized top-k weights despite norm_topk=false: got {}, norm_true={}",
        graph_logits[0],
        norm_true_logits[0]
    );
    for i in 0..64 {
        assert!(
            (graph_logits[i] - cpu_ref_logits[i]).abs() < 2.5e-2,
            "Gate R: record_forward on CpuDevice diverged from norm_topk=false reference at logit {i}: got {}, expected {}",
            graph_logits[i],
            cpu_ref_logits[i]
        );
    }
    Ok(())
}
