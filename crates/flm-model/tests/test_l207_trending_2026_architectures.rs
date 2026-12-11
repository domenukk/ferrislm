// verification-level: V5
#![forbid(unsafe_code)]
//! Track L207.B integration & Gate R behavioral tests for late-2026 trending architectures:
//! 1. `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`, 4-stream HC + 3:1 KDA/GQA + 256x8 MoE + PLE)
//! 2. `openbmb/MiniCPM5-15B-A2.5B` (`minicpm5_moe`, gated attention + `PerExpert` MoE, `SafeTensors` & GGUF)
//! 3. `Amazon-FMR/Ergo` (`ergo`, fused `wqkv`/`up_proj`, `MXFP4`, `post_*_residual.scale`, `moe_expert_output_rms_norm`)
//! 4. `google/gemma-4-12B-it` (`gemma4_unified` / `gemma4_unified_text`, `attention_k_eq_v`, `global_head_dim=512`, `ple=0`)
//! 5. `GLM-5.3-Flash` (`glm5_next`) real multi-stream Sinkhorn `mHC` forward pass & Birkhoff invariants
//! 6. `LiquidAI/LFM3` (`lfm3`/`lfm3_omni`/`lfm3_audio`) `conv_L_cache = 7` + zero-tail partial `RoPE` + sandwich norms
//! 7. `DeepSeek-V4` `o_lora_rank` (`o_a_proj -> o_a_layernorm -> o_b_proj`) & compressed `MQA-512` `wkv`
#![cfg(test)]

mod l207_support;

use std::sync::Arc;

use flm_common::{
    ArchId, AttentionKind, AttentionSpec, MlpKind, MlpSpec, QuantScheme, RoutingSpec,
    spec::{HyperConnectionKind, Lfm3Modality, compute_zero_tail_partial_rope_inv_freq},
};
use flm_model::{ArchRegistry, Model, modules::mhc::MhcStreamState};
use flm_safetensors::GgufMappedStore;
use l207_support::{
    MAX_ABS_DIFF_TOL, MUTATION_DIFF_MIN, TestResult,
    builders::{
        build_ergo_tiny_entries, build_minicpm5_entries, build_minicpm5_gguf_bytes,
        build_qwen4_tiny_entries,
    },
    builders_runtime::{
        build_dsv4_mla_olora_entries, build_dsv4_wkv_entries, build_ergo_all_mxfp4_entries,
        build_gemma4_unified_entries, build_glm5_mhc_entries, build_lfm3_entries,
        push_qwen4_ple_and_indexer_entries,
    },
    cpu_device, load_model_from_entries, max_abs_diff, push_bf16, push_f32_vals,
    run_forward_tokens,
};
use serde_json::{Value, json};

#[test]
fn test_qwen4_35b_a3b_config_loading_4stream_hc_forward_and_gate_r() -> TestResult {
    let layer_types: Vec<&str> = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let mut live_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 40,
            "full_attention_interval": 4, "hidden_size": 2048, "head_dim": 256,
            "num_attention_heads": 16, "num_key_value_heads": 2, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_value_head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "hc_count": 4, "hc_lowrank": 256, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
            "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4, "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                "mrope_interleaved": true, "mrope_section": [11, 11, 10]
            },
            "max_position_embeddings": 1048576, "vocab_size": 248320
        }
    }"#,
    )?;
    live_cfg["text_config"]["layer_types"] = json!(layer_types);
    let adapter = ArchRegistry::resolve(None, &live_cfg)?;
    assert_eq!(adapter.id(), ArchId::QWEN4_MOE);
    let spec = adapter.spec(&live_cfg)?;
    assert_eq!(
        (
            spec.dims.hidden_size,
            spec.dims.num_hidden_layers,
            spec.dims.vocab_size
        ),
        (2048, 40, 248_320)
    );
    assert_eq!(
        spec.layers
            .iter()
            .filter(|l| l.attention == AttentionKind::Kda)
            .count(),
        30
    );
    assert_eq!(
        spec.layers
            .iter()
            .filter(|l| l.attention == AttentionKind::Gqa)
            .count(),
        10
    );
    assert!(matches!(
        &spec.attn_cfgs[0],
        AttentionSpec::Gqa(g) if g.attn_output_gate && g.head_dim == 256
    ));
    assert!(matches!(
        spec.quirks.hyper_connection(),
        Some(hc) if hc.num_streams == 4 && hc.kind == HyperConnectionKind::LowRankHc { lowrank: 256 }
    ));
    let idx = spec.quirks.qwen4_indexer().expect("Qwen4 indexer spec");
    assert_eq!(
        (
            idx.budget,
            idx.compress_ratio,
            idx.head_dim,
            idx.kv_heads,
            idx.n_heads
        ),
        (2048, 4, 128, 1, 4)
    );
    let ple = spec.quirks.qwen4_ple().expect("Qwen4 PLE spec");
    assert_eq!(
        (
            ple.ple_layer_ids.as_slice(),
            ple.ngram_size,
            ple.heads_per_ngram
        ),
        ([2].as_slice(), 3, 8)
    );

    let tiny_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4, "hidden_size": 64, "head_dim": 16,
            "num_attention_heads": 4, "num_key_value_heads": 2, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "hc_count": 4, "hc_lowrank": 8, "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.5,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "max_position_embeddings": 1024, "vocab_size": 48, "torch_dtype": "bfloat16"
        }
    }"#,
    )?;
    let model_a = load_model_from_entries(
        &tiny_cfg,
        &build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 0.25),
    )?;
    assert!(model_a.mhc_ext.is_some());
    let logits_a = run_forward_tokens(&model_a, &[1, 5, 9])?;
    assert!(logits_a.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: mutating block_inject_weight changes logits.
    let model_b = load_model_from_entries(
        &tiny_cfg,
        &build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 2.5),
    )?;
    assert!(
        max_abs_diff(&logits_a, &run_forward_tokens(&model_b, &[1, 5, 9])?) > MUTATION_DIFF_MIN
    );
    Ok(())
}

#[test]
fn test_minicpm5_15b_a25b_safetensors_gguf_forward_and_gate_r() -> TestResult {
    let live_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["MiniCPM5MoeForCausalLM"], "model_type": "minicpm5_moe",
        "num_hidden_layers": 28, "hidden_size": 2048, "intermediate_size": 8192,
        "moe_intermediate_size": 512, "n_routed_experts": 160, "n_shared_experts": 1,
        "num_experts_per_tok": 16, "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "max_position_embeddings": 524288,
        "vocab_size": 130560, "use_gated_attention": true
    }"#,
    )?;
    let adapter = ArchRegistry::resolve(None, &live_cfg)?;
    assert_eq!(adapter.id(), ArchId::MINICPM5_MOE);
    let spec = adapter.spec(&live_cfg)?;
    assert_eq!(
        (
            spec.dims.hidden_size,
            spec.dims.num_hidden_layers,
            spec.dims.vocab_size
        ),
        (2048, 28, 130_560)
    );
    assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
    assert!(spec.layers[1..].iter().all(|l| l.mlp == MlpKind::Moe));
    assert!(matches!(
        &spec.attn_cfgs[0],
        AttentionSpec::Gqa(g) if g.attn_output_gate && g.q_heads.get() == 32 && g.kv_heads.get() == 2
    ));
    assert!(matches!(
        &spec.mlp_cfgs[0],
        MlpSpec::Moe(m) if m.n_routed.get() == 160 && m.top_k.get() == 16 && m.layout == flm_common::ExpertLayout::PerExpert
    ));

    // Dense MiniCPM5-2B must continue resolving to ArchId::LLAMA.
    let dense_minicpm5: Value = serde_json::from_str(
        r#"{
        "architectures": ["MiniCPM5ForCausalLM"], "model_type": "minicpm5",
        "hidden_size": 2048, "num_hidden_layers": 24, "vocab_size": 122753,
        "intermediate_size": 5632, "num_attention_heads": 16, "num_key_value_heads": 4,
        "max_position_embeddings": 32768
    }"#,
    )?;
    assert_eq!(
        ArchRegistry::resolve(None, &dense_minicpm5)?.id(),
        ArchId::LLAMA
    );

    let tiny_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["MiniCPM5MoeForCausalLM"], "model_type": "minicpm5_moe",
        "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 64,
        "moe_intermediate_size": 64, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "max_position_embeddings": 1024,
        "vocab_size": 48, "use_gated_attention": true, "torch_dtype": "bfloat16"
    }"#,
    )?;
    let model_a = load_model_from_entries(
        &tiny_cfg,
        &build_minicpm5_entries(64, 48, 64, 64, 4, 2.0, 0.2),
    )?;
    let logits_a = run_forward_tokens(&model_a, &[2, 7, 11])?;
    assert!(logits_a.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: flip e_score_correction_bias -> changes routed experts -> changes logits.
    let model_b = load_model_from_entries(
        &tiny_cfg,
        &build_minicpm5_entries(64, 48, 64, 64, 4, -2.0, 0.2),
    )?;
    assert!(
        max_abs_diff(&logits_a, &run_forward_tokens(&model_b, &[2, 7, 11])?) > MUTATION_DIFF_MIN
    );

    // GGUF load + forward for minicpm5_moe.
    let store = Arc::new(GgufMappedStore::from_vec(build_minicpm5_gguf_bytes()?)?);
    let gguf_model = Model::from_gguf_store(cpu_device(), &store, None)?;
    assert_eq!(gguf_model.spec().arch, ArchId::MINICPM5_MOE);
    assert!(
        run_forward_tokens(&gguf_model, &[2, 7])?
            .iter()
            .any(|&v| v.abs() > 1e-6)
    );
    Ok(())
}

#[test]
fn test_amazon_fmr_ergo_mxfp4_fused_residual_scales_expert_output_norm_and_gate_r() -> TestResult {
    let live_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "num_hidden_layers": 64,
        "hidden_size": 8192, "first_dense_intermediate_size": 32768, "intermediate_size": 4096,
        "moe_intermediate_size": 4096, "shared_intermediate_size": 8192, "num_dense_blocks": 1,
        "num_experts": 256, "num_experts_per_tok": 8, "moe_routing_method": "sigmoid_topk",
        "moe_routed_scaling_factor": 2.8284271247461903, "moe_expert_output_rms_norm": true,
        "global_attention_every_n_layers": 4, "local_attention_window": 512,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "rms_norm_eps": 1e-12, "rope_theta": 1000000.0, "max_position_embeddings": 1048576,
        "vocab_size": 262144, "quantization_config": {"quant_method": "mxfp4"}
    }"#,
    )?;
    let adapter = ArchRegistry::resolve(None, &live_cfg)?;
    assert_eq!(adapter.id(), ArchId::ERGO);
    let spec = adapter.spec(&live_cfg)?;
    assert_eq!(spec.quant, QuantScheme::Mxfp4);
    assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
    assert_eq!(
        spec.layers.iter().filter(|l| l.mlp == MlpKind::Moe).count(),
        63
    );
    assert_eq!(spec.attn_cfgs.len(), 2);
    assert_eq!(
        spec.layers.iter().filter(|l| l.attn_cfg.get() == 1).count(),
        16
    );
    assert!((spec.norm.eps - 1e-12).abs() < 1e-18);
    assert!(
        spec.quirks
            .ergo()
            .is_some_and(|e| e.moe_expert_output_rms_norm && e.post_residual_scales)
    );

    let tiny_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "num_hidden_layers": 2,
        "hidden_size": 64, "first_dense_intermediate_size": 64, "intermediate_size": 64,
        "moe_intermediate_size": 64, "shared_intermediate_size": 64, "num_dense_blocks": 1,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_routing_method": "sigmoid_topk",
        "moe_routed_scaling_factor": 2.8284271247461903, "moe_expert_output_rms_norm": true,
        "global_attention_every_n_layers": 2, "local_attention_window": 16,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-12, "rope_theta": 1000000.0, "max_position_embeddings": 1024,
        "vocab_size": 48, "quantization_config": {"quant_method": "mxfp4"}
    }"#,
    )?;
    let model_base = load_model_from_entries(&tiny_cfg, &build_ergo_tiny_entries(1.0, 1.0, 1.0))?;
    if let flm_model::MlpModule::Moe(ref moe) = model_base.layers[1].mlp {
        assert!(
            moe.is_mxfp4_experts(),
            "Ergo routed experts must load natively as MXFP4"
        );
    } else {
        panic!("Ergo layer 1 must be MoE");
    }
    let logits_base = run_forward_tokens(&model_base, &[1, 3, 5])?;
    assert!(logits_base.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: post_attention_residual.scale, post_ffn_residual.scale, and expert_output_norm.scale.
    for (attn_s, ffn_s, exp_s) in [(2.5, 1.0, 1.0), (1.0, 2.5, 1.0), (1.0, 1.0, 3.0)] {
        let mutated =
            load_model_from_entries(&tiny_cfg, &build_ergo_tiny_entries(attn_s, ffn_s, exp_s))?;
        assert!(
            max_abs_diff(&logits_base, &run_forward_tokens(&mutated, &[1, 3, 5])?)
                > MUTATION_DIFF_MIN
        );
    }
    Ok(())
}

#[test]
fn test_gemma4_12b_it_unified_k_eq_v_zero_ple_and_softcap() -> TestResult {
    let layer_types: Vec<&str> = (0..48)
        .map(|i| {
            if (i + 1) % 6 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let live_cfg = json!({
        "architectures": ["Gemma4UnifiedForConditionalGeneration"], "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_unified_text", "num_hidden_layers": 48, "layer_types": layer_types,
            "hidden_size": 3840, "intermediate_size": 15_360, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 256, "global_head_dim": 512,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
            "sliding_window": 1024, "final_logit_softcapping": 30.0, "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10_000.0, "max_position_embeddings": 131_072, "vocab_size": 262_144
        }
    });
    let adapter = ArchRegistry::resolve(None, &live_cfg)?;
    assert_eq!(adapter.id(), ArchId::GEMMA2);
    let spec = adapter.spec(&live_cfg)?;
    assert_eq!(
        (
            spec.dims.hidden_size,
            spec.dims.num_hidden_layers,
            spec.dims.vocab_size
        ),
        (3840, 48, 262_144)
    );
    assert_eq!(
        spec.layers.iter().filter(|l| l.attn_cfg.get() == 0).count(),
        40
    );
    assert_eq!(
        spec.layers.iter().filter(|l| l.attn_cfg.get() == 1).count(),
        8
    );
    assert!(matches!(
        &spec.attn_cfgs[0],
        AttentionSpec::Gqa(g) if g.head_dim == 256 && g.sliding_window.is_some()
    ));
    assert!(matches!(
        &spec.attn_cfgs[1],
        AttentionSpec::Gqa(g) if g.head_dim == 512 && g.sliding_window.is_none()
    ));
    let g4u = spec.quirks.gemma4_unified().expect("Gemma4UnifiedSpec");
    assert!(g4u.attention_k_eq_v);
    assert_eq!(
        (
            g4u.global_head_dim,
            g4u.hidden_size_per_layer_input,
            g4u.num_kv_shared_layers
        ),
        (512, 0, 0)
    );
    assert_eq!(g4u.final_logit_softcapping, Some(30.0));
    assert_eq!(
        ArchRegistry::resolve(None, &live_cfg["text_config"])?.id(),
        ArchId::GEMMA2
    );

    let tiny_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Gemma4UnifiedForConditionalGeneration"], "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_unified_text", "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"], "hidden_size": 64,
            "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "global_head_dim": 32, "attention_k_eq_v": true,
            "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0, "sliding_window": 8,
            "final_logit_softcapping": 30.0, "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0, "max_position_embeddings": 512,
            "vocab_size": 48, "tie_word_embeddings": true
        }
    }"#,
    )?;
    let model = load_model_from_entries(&tiny_cfg, &build_gemma4_unified_entries())?;
    assert!(
        model
            .gemma4_ext
            .as_ref()
            .is_some_and(|ext| ext.per_layer_embed.is_none()),
        "hidden_size_per_layer_input=0 must produce per_layer_embed=None"
    );
    assert!(
        !model.requires_per_token_gpu_prefill(),
        "Gemma-4 with gemma4_ext handles final_logit_softcapping inside batched GPU prefill"
    );
    let logits = run_forward_tokens(&model, &[1, 4, 8])?;
    assert!(logits.iter().all(|&v| v.abs() < 30.0));
    Ok(())
}

#[test]
fn test_glm5_next_sinkhorn_mhc_multi_stream_forward_parity_and_gate_r() -> TestResult {
    let cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text", "hidden_size": 64, "num_hidden_layers": 2,
            "vocab_size": 48, "intermediate_size": 64, "moe_intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 4, "q_lora_rank": 64,
            "kv_lora_rank": 64, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
            "v_head_dim": 16, "n_routed_experts": 4, "n_shared_experts": 1,
            "num_experts_per_tok": 2, "first_k_dense_replace": 2, "mhc": true, "hc_mult": 4,
            "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "max_position_embeddings": 512, "torch_dtype": "bfloat16"
        }
    }"#,
    )?;
    let model_a = load_model_from_entries(&cfg, &build_glm5_mhc_entries(-0.9))?;
    let mhc = model_a.mhc_ext.as_ref().expect("mhc_ext must be attached");
    assert_eq!(mhc.spec.hc_mult, 4);

    // Verify Sinkhorn Birkhoff doubly-stochastic invariant on loaded site weights.
    let mut embed = vec![0.0_f32; 64];
    model_a
        .word_embeddings
        .embed_gather(&[3], None, &mut embed)?;
    let streams = MhcStreamState::init_from_embedding(&embed, 4)?;
    let mut branch_in = vec![0.0_f32; 64];
    let coeffs = mhc.layers[0]
        .attn
        .mix_pre(&streams, &mhc.spec, &mut branch_in)?;
    let dev = coeffs.max_birkhoff_deviation(4)?;
    assert!(
        dev < MAX_ABS_DIFF_TOL,
        "Sinkhorn Birkhoff deviation {dev} exceeded {MAX_ABS_DIFF_TOL}"
    );

    let logits_a = run_forward_tokens(&model_a, &[3, 7])?;
    assert!(logits_a.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: mutate mHC residual logits b_res off-diagonal -> measurably changes logits.
    let model_b = load_model_from_entries(&cfg, &build_glm5_mhc_entries(1.2))?;
    assert!(max_abs_diff(&logits_a, &run_forward_tokens(&model_b, &[3, 7])?) > MUTATION_DIFF_MIN);
    Ok(())
}

fn lfm3_tiny_cfg(mt: &str, arch_tag: &str) -> Value {
    json!({
        "architectures": [arch_tag], "model_type": mt, "hidden_size": 64, "intermediate_size": 64,
        "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "vocab_size": 48, "max_position_embeddings": 1024, "conv_L_cache": 7,
        "use_sandwich_norm": true, "sliding_window": 8,
        "layer_types": ["conv", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 256,
                "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5
            },
            "sliding_attention": {
                "rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.5
            }
        }
    })
}

#[test]
fn test_lfm3_conv7_zero_tail_rope_sandwich_norms_and_modalities() -> TestResult {
    // 1. Verify zero-tail partial RoPE math: denominator = full head_dim (16), tail [4..8] == 0.0.
    let zt = compute_zero_tail_partial_rope_inv_freq(16, 10_000.0, 0.5)?;
    assert_eq!(zt.len(), 8);
    for (i, &freq) in zt.iter().take(4).enumerate() {
        let expected = 1.0_f64 / 10_000.0_f64.powf(f64::from(u32::try_from(2 * i)?) / 16.0);
        assert!(
            (f64::from(freq) - expected).abs() < 1e-6,
            "pair {i}: {freq} != {expected}"
        );
    }
    assert!(zt[4..].iter().all(|&f| f == 0.0_f32));

    // 2. Verify lfm3 / lfm3_omni / lfm3_audio resolution.
    for (mt, arch_tag, expected_mod) in [
        ("lfm3", "Lfm3ForCausalLM", Lfm3Modality::Text),
        (
            "lfm3_omni",
            "Lfm3OmniForConditionalGeneration",
            Lfm3Modality::Omni,
        ),
        (
            "lfm3_audio",
            "Lfm3AudioForConditionalGeneration",
            Lfm3Modality::Audio,
        ),
    ] {
        let cfg = lfm3_tiny_cfg(mt, arch_tag);
        let adapter = ArchRegistry::resolve(None, &cfg)?;
        assert_eq!(adapter.id(), ArchId::LFM3);
        let spec = adapter.spec(&cfg)?;
        let lfm3_ext = spec.quirks.lfm3().expect("Lfm3ConvSpec");
        assert_eq!(
            (
                lfm3_ext.conv_l_cache,
                lfm3_ext.use_sandwich_norm,
                lfm3_ext.modality
            ),
            (7, true, expected_mod)
        );
    }

    // 3. Synthetic LFM3 load + 7-token forward proving real 7-tap receptive field & sandwich norms.
    let cfg = lfm3_tiny_cfg("lfm3", "Lfm3ForCausalLM");
    let model_a = load_model_from_entries(&cfg, &build_lfm3_entries(0.0, 1.0))?;
    let model_b = load_model_from_entries(&cfg, &build_lfm3_entries(2.0, 1.0))?;
    let t0_a = run_forward_tokens(&model_a, &[4])?;
    let t0_b = run_forward_tokens(&model_b, &[4])?;
    assert!(
        max_abs_diff(&t0_a, &t0_b) < 1e-5,
        "tap-0 mutation must not affect token 0"
    );
    let seq7 = [4, 5, 6, 7, 8, 9, 10];
    assert!(
        max_abs_diff(
            &run_forward_tokens(&model_a, &seq7)?,
            &run_forward_tokens(&model_b, &seq7)?
        ) > MUTATION_DIFF_MIN,
        "conv_L_cache=7 tap-0 mutation must affect 7th token output"
    );
    let model_sw = load_model_from_entries(&cfg, &build_lfm3_entries(0.0, 2.5))?;
    assert!(max_abs_diff(&t0_a, &run_forward_tokens(&model_sw, &[4])?) > MUTATION_DIFF_MIN);
    Ok(())
}

#[test]
fn test_deepseek_v4_o_lora_rank_and_mqa_wkv_forward_and_gate_r() -> TestResult {
    // 1. Compressed MQA-512 `wkv` + `o_lora_rank` (no `kv_lora_rank`).
    let wkv_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "hidden_size": 64, "head_dim": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 1, "intermediate_size": 64, "moe_intermediate_size": 64,
        "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "first_k_dense_replace": 1, "q_lora_rank": 64, "o_lora_rank": 64, "o_groups": 2,
        "qk_rope_head_dim": 8, "scoring_func": "sigmoid", "max_position_embeddings": 512,
        "vocab_size": 48, "torch_dtype": "bfloat16"
    }"#,
    )?;
    let model_a = load_model_from_entries(&wkv_cfg, &build_dsv4_wkv_entries(1.0, 0.25))?;
    let logits_a = run_forward_tokens(&model_a, &[1, 6, 12])?;
    assert!(logits_a.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: mutate o_a_layernorm weight and wkv weight scale.
    for (o_norm, wkv_s) in [(3.0, 0.25), (1.0, 0.9)] {
        let m = load_model_from_entries(&wkv_cfg, &build_dsv4_wkv_entries(o_norm, wkv_s))?;
        assert!(max_abs_diff(&logits_a, &run_forward_tokens(&m, &[1, 6, 12])?) > MUTATION_DIFF_MIN);
    }

    // 2. Standard MLA + `o_lora_rank`.
    let mla_olora_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 4, "intermediate_size": 64, "moe_intermediate_size": 64,
        "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "first_k_dense_replace": 1, "q_lora_rank": 64, "kv_lora_rank": 64,
        "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
        "o_lora_rank": 64, "o_groups": 2, "scoring_func": "sigmoid",
        "max_position_embeddings": 512, "vocab_size": 48, "torch_dtype": "bfloat16"
    }"#,
    )?;
    let mla_model = load_model_from_entries(&mla_olora_cfg, &build_dsv4_mla_olora_entries())?;
    assert!(
        run_forward_tokens(&mla_model, &[2, 9])?
            .iter()
            .any(|&v| v.abs() > 1e-6)
    );

    // 3. Gate R on `o_groups`: o_groups=1 vs o_groups=2 MUST produce distinct grouped-RMSNorm logits!
    let mut wkv_cfg_g1 = wkv_cfg.clone();
    wkv_cfg_g1["o_groups"] = json!(1);
    let model_g1 = load_model_from_entries(&wkv_cfg_g1, &build_dsv4_wkv_entries(1.0, 0.25))?;
    let logits_g1 = run_forward_tokens(&model_g1, &[1, 6, 12])?;
    assert!(
        max_abs_diff(&logits_a, &logits_g1) > MUTATION_DIFF_MIN,
        "DeepSeek-V4 o_groups=1 vs o_groups=2 must change grouped low-rank output"
    );

    // 4. Compact block-diagonal grouped `o_a_proj` [o_lora_rank, in_features / o_groups] loads & runs!
    let mut grouped_entries = build_dsv4_wkv_entries(1.0, 0.25);
    grouped_entries.retain(|(name, _, _, _)| name != "model.layers.0.self_attn.o_a_proj.weight");
    push_bf16(
        &mut grouped_entries,
        "model.layers.0.self_attn.o_a_proj.weight",
        vec![64, 64],
        13,
        0.2,
    );
    let model_compact = load_model_from_entries(&wkv_cfg, &grouped_entries)?;
    assert!(
        run_forward_tokens(&model_compact, &[1, 6, 12])?
            .iter()
            .any(|&v| v.abs() > 1e-6)
    );

    // 5. Invalid non-dividing `o_groups` fails loudly!
    let mut bad_groups_cfg = wkv_cfg;
    bad_groups_cfg["o_groups"] = json!(3);
    assert!(
        ArchRegistry::resolve(None, &bad_groups_cfg)?
            .spec(&bad_groups_cfg)
            .is_err()
    );

    // 6. `scoring_func: "softmax"` emits `RoutingSpec::SoftmaxTopK` (NOT SigmoidGroupTopK)!
    let mut dsv4_softmax = mla_olora_cfg;
    dsv4_softmax["scoring_func"] = json!("softmax");
    let ds_spec = ArchRegistry::resolve(None, &dsv4_softmax)?.spec(&dsv4_softmax)?;
    assert!(matches!(
        &ds_spec.mlp_cfgs[0],
        MlpSpec::Moe(m) if matches!(m.routing, RoutingSpec::SoftmaxTopK(_))
    ));
    Ok(())
}

#[test]
fn test_l207_qwen4_ple_indexer_and_strict_hc_validation() -> TestResult {
    // Qwen4: PLE + Lightning Indexer live execution & Gate R + strict missing/truncated HC errors.
    let q4_ext_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4, "hidden_size": 64, "head_dim": 16,
            "num_attention_heads": 4, "num_key_value_heads": 2, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "hc_count": 4, "hc_lowrank": 8, "output_gate_type": "sigmoid",
            "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 4,
            "ple_embed_dim": 64, "ple_conv_kernel_size": 4,
            "indexer_budget": 4, "indexer_compress_ratio": 2,
            "indexer_head_dim": 8, "indexer_kv_heads": 1, "indexer_n_heads": 2,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "max_position_embeddings": 1024, "vocab_size": 48, "torch_dtype": "bfloat16"
        }
    }"#,
    )?;
    let mut e_base = build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 0.25);
    push_qwen4_ple_and_indexer_entries(&mut e_base, "model.language_model", 64, 0.3, 0.4);
    let q4_base = load_model_from_entries(&q4_ext_cfg, &e_base)?;
    let seq6 = [1, 4, 7, 10, 13, 16];
    let q4_logits = run_forward_tokens(&q4_base, &seq6)?;
    assert!(q4_logits.iter().any(|&v| v.abs() > 1e-6));

    // Gate R: mutating Qwen4 PLE embed weights measurably changes logits.
    let mut e_ple = build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 0.25);
    push_qwen4_ple_and_indexer_entries(&mut e_ple, "model.language_model", 64, 2.5, 0.4);
    assert!(
        max_abs_diff(
            &q4_logits,
            &run_forward_tokens(&load_model_from_entries(&q4_ext_cfg, &e_ple)?, &seq6)?
        ) > MUTATION_DIFF_MIN
    );

    // Gate R: mutating Qwen4 Lightning Indexer q_proj flips sparse top-budget selection -> changes logits.
    let mut e_idx = build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 0.25);
    push_qwen4_ple_and_indexer_entries(&mut e_idx, "model.language_model", 64, 0.3, -1.8);
    assert!(
        max_abs_diff(
            &q4_logits,
            &run_forward_tokens(&load_model_from_entries(&q4_ext_cfg, &e_idx)?, &seq6)?
        ) > MUTATION_DIFF_MIN
    );

    // Unwrapped `model.layers.` prefix works cleanly for Qwen4 HC + PLE + Indexer.
    let e_unwrapped: Vec<_> = e_base
        .iter()
        .map(|(n, dt, s, b)| {
            (
                n.replace("model.language_model.", "model."),
                *dt,
                s.clone(),
                b.clone(),
            )
        })
        .collect();
    let q4_unwrapped = load_model_from_entries(&q4_ext_cfg, &e_unwrapped)?;
    assert!(max_abs_diff(&q4_logits, &run_forward_tokens(&q4_unwrapped, &seq6)?) < 1e-5);

    // Strict fail-loud: missing mlp_hyper_connection, missing PLE, or truncated input_mix_weight_up must error!
    let mut e_missing_mlp_hc = e_base.clone();
    e_missing_mlp_hc.retain(|(n, _, _, _)| !n.contains("layers.0.mlp_hyper_connection"));
    assert!(load_model_from_entries(&q4_ext_cfg, &e_missing_mlp_hc).is_err());

    let mut e_bad_up = e_base;
    e_bad_up.retain(|(n, _, _, _)| {
        n != "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight"
    });
    push_bf16(
        &mut e_bad_up,
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        vec![8, 8],
        20,
        0.1,
    );
    assert!(load_model_from_entries(&q4_ext_cfg, &e_bad_up).is_err());
    Ok(())
}

#[test]
fn test_l207_minicpm5_ergo_mxfp4_and_gpu_extension_routing() -> TestResult {
    // 1. MiniCPM5: `scoring_func: "softmax"` -> SoftmaxTopK, strict gated-Q shape, deinterleaved `q_bias`.
    let mut mc_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["MiniCPM5MoeForCausalLM"], "model_type": "minicpm5_moe",
        "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 64,
        "moe_intermediate_size": 64, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "max_position_embeddings": 1024,
        "vocab_size": 48, "use_gated_attention": true, "scoring_func": "softmax"
    }"#,
    )?;
    let mc_spec = ArchRegistry::resolve(None, &mc_cfg)?.spec(&mc_cfg)?;
    assert!(matches!(
        &mc_spec.mlp_cfgs[0],
        MlpSpec::Moe(m) if matches!(m.routing, RoutingSpec::SoftmaxTopK(_))
    ));
    mc_cfg["scoring_func"] = json!("sigmoid");

    // Single-width q_proj with use_gated_attention=true MUST fail loudly (no silent fallback!).
    let mut mc_bad_q = build_minicpm5_entries(64, 48, 64, 64, 4, 2.0, 0.2);
    mc_bad_q.retain(|(n, _, _, _)| n != "model.layers.0.self_attn.q_proj.weight");
    push_bf16(
        &mut mc_bad_q,
        "model.layers.0.self_attn.q_proj.weight",
        vec![64, 64],
        10,
        0.2,
    );
    assert!(load_model_from_entries(&mc_cfg, &mc_bad_q).is_err());

    // Deinterleaved gated `q_bias`: mutating interleaved head-0 gate slot [16..32] shifts gate -> changes logits!
    let mut mc_bias_a = build_minicpm5_entries(64, 48, 64, 64, 4, 2.0, 0.2);
    let mut raw_qb_a = vec![0.0_f32; 128];
    raw_qb_a[16..32].fill(-4.0);
    push_f32_vals(
        &mut mc_bias_a,
        "model.layers.0.self_attn.q_proj.bias",
        vec![128],
        &raw_qb_a,
    );
    let mc_model_a = load_model_from_entries(&mc_cfg, &mc_bias_a)?;
    if let flm_model::AttentionModule::Gqa(ref gqa) = mc_model_a.layers[0].attention {
        let qb = gqa.q_bias.as_ref().expect("deinterleaved q_bias attached");
        assert!(
            (qb[64] - (-4.0)).abs() < 1e-6,
            "head-0 gate bias must land at offset q_dim=64"
        );
        assert!(
            qb[16].abs() < 1e-6,
            "head-1 Q bias must stay 0.0 after deinterleaving"
        );
    }
    let mut mc_bias_b = build_minicpm5_entries(64, 48, 64, 64, 4, 2.0, 0.2);
    let mut raw_qb_b = vec![0.0_f32; 128];
    raw_qb_b[16..32].fill(4.0);
    push_f32_vals(
        &mut mc_bias_b,
        "model.layers.0.self_attn.q_proj.bias",
        vec![128],
        &raw_qb_b,
    );
    assert!(
        max_abs_diff(
            &run_forward_tokens(&mc_model_a, &[2, 7])?,
            &run_forward_tokens(&load_model_from_entries(&mc_cfg, &mc_bias_b)?, &[2, 7])?
        ) > MUTATION_DIFF_MIN
    );

    // 3. Ergo: all-projection MXFP4 + `softmax_topk` honors `moe_routed_scaling_factor`
    let ergo_soft_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "num_hidden_layers": 2,
        "hidden_size": 64, "first_dense_intermediate_size": 64, "intermediate_size": 64,
        "moe_intermediate_size": 64, "shared_intermediate_size": 64, "num_dense_blocks": 1,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_routing_method": "softmax_topk",
        "moe_routed_scaling_factor": 2.8284271247461903, "moe_expert_output_rms_norm": true,
        "global_attention_every_n_layers": 2, "local_attention_window": 16,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "rms_norm_eps": 1e-12, "rope_theta": 1000000.0, "max_position_embeddings": 1024,
        "vocab_size": 48, "quantization_config": {"quant_method": "mxfp4"}
    }"#,
    )?;
    let ergo_mx = load_model_from_entries(&ergo_soft_cfg, &build_ergo_all_mxfp4_entries())?;
    if let flm_model::MlpModule::Moe(ref moe) = ergo_mx.layers[1].mlp {
        assert!(moe.is_softmax_routing);
        assert!((moe.routed_scaling - 2.828_427_f32).abs() < 1e-4);
        assert!(moe.is_mxfp4_experts());
    } else {
        panic!("Ergo layer 1 must be MoE");
    }
    assert!(
        run_forward_tokens(&ergo_mx, &[1, 3, 5])?
            .iter()
            .any(|&v| v.abs() > 1e-6)
    );

    // 4. `step_token_gpu` / `forward_recurrent_gpu` route `has_runtime_extensions()` with exact CPU parity
    let reg = flm_ops::registry::KernelRegistry::new(cpu_device())?;
    let mut ref_state = ergo_mx.create_state();
    let mut routed_state = ergo_mx.create_state();
    let mut ref_logits = vec![0.0_f32; 48];
    let mut routed_logits = vec![0.0_f32; 48];
    ergo_mx.forward(&[1, 3], &mut ref_state, &mut ref_logits)?;
    ergo_mx.forward_recurrent_gpu(&reg, &[1, 3], &mut routed_state, &mut routed_logits)?;
    assert!(max_abs_diff(&ref_logits, &routed_logits) < 1e-6);
    ergo_mx.step_token(5, &mut ref_state, Some(&mut ref_logits))?;
    ergo_mx.step_token_gpu(&reg, 5, &mut routed_state, Some(&mut routed_logits))?;
    assert!(max_abs_diff(&ref_logits, &routed_logits) < 1e-6);
    Ok(())
}

#[test]
fn test_l207_qwen4_multi_ple_layer_conv_histories_stay_isolated() -> TestResult {
    let qwen_cfg: Value = serde_json::from_str(
        r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4, "hidden_size": 64, "head_dim": 16,
            "num_attention_heads": 4, "num_key_value_heads": 2, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
            "hc_count": 4, "hc_lowrank": 8, "output_gate_type": "sigmoid",
            "ple_layer_ids": [1, 2], "ngram_size": 3, "heads_per_ngram": 4,
            "ple_embed_dim": 64, "ple_conv_kernel_size": 4,
            "indexer_budget": 4, "indexer_compress_ratio": 2,
            "indexer_head_dim": 8, "indexer_kv_heads": 1, "indexer_n_heads": 2,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "max_position_embeddings": 1024, "vocab_size": 48, "torch_dtype": "bfloat16"
        }
    }"#,
    )?;
    let mut entries = build_qwen4_tiny_entries(64, 48, 64, 4, 4, 8, 0.25);
    push_qwen4_ple_and_indexer_entries(&mut entries, "model.language_model", 64, 0.3, 0.4);
    let ple1 = "model.language_model.layers.1.ple";
    push_bf16(
        &mut entries,
        format!("{ple1}.embed.weight"),
        vec![16, 64],
        202,
        0.9,
    );
    let mut conv1 = vec![0.0_f32; 64 * 4];
    for ch in 0..64 {
        conv1[ch * 4 + 1] = 0.4;
        conv1[ch * 4 + 3] = 0.6;
    }
    push_f32_vals(
        &mut entries,
        format!("{ple1}.conv.weight"),
        vec![64, 1, 4],
        &conv1,
    );
    push_f32_vals(
        &mut entries,
        format!("{ple1}.norm.weight"),
        vec![64],
        &vec![1.0_f32; 64],
    );
    let model = load_model_from_entries(&qwen_cfg, &entries)?;
    let ple_layers = &model
        .arch_ext
        .as_ref()
        .expect("arch_ext attached")
        .qwen4_ple_layers;
    assert!(ple_layers[1].is_some() && ple_layers[2].is_some());

    let mut state = model.create_state();
    let mut logits_a = vec![0.0_f32; 48];
    model.forward(&[1, 3, 5, 7], &mut state, &mut logits_a)?;
    assert_eq!(state.qwen4_ple_conv_histories.len(), 2);
    let h1 = state
        .qwen4_ple_conv_histories
        .get(&1)
        .expect("layer 1 hist");
    let h2 = state
        .qwen4_ple_conv_histories
        .get(&2)
        .expect("layer 2 hist");
    assert_eq!(h1.len(), h2.len());
    assert!(
        max_abs_diff(h1, h2) > 1e-4,
        "distinct PLE layers must preserve independent conv histories"
    );

    // Forking state preserves independent PLE conv histories across branches.
    let forked = state.fork_cow();
    assert_eq!(
        forked.qwen4_ple_conv_histories,
        state.qwen4_ple_conv_histories
    );

    // Resetting state must clear both PLE conv histories cleanly for bit-exact replay.
    state.reset();
    assert!(state.qwen4_ple_conv_histories.is_empty());
    let mut logits_b = vec![0.0_f32; 48];
    model.forward(&[1, 3, 5, 7], &mut state, &mut logits_b)?;
    assert!(max_abs_diff(&logits_a, &logits_b) < 1e-6);
    Ok(())
}
