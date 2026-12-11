// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for 2026 trending `HuggingFace` model architectures:
//! - `DeepSeek-V4-Flash`, `DeepSeek-V4.1-Flash` (nested `text_config` + DSA), `DeepSeek-V3.2`
//! - `GLM-5.3` (`GlmMoeDsaForCausalLM`) & `GLM-5.3-Flash` (`Glm5NextForConditionalGeneration`)
//! - `MiMo-V2.6-Flash-RL` (`MiMoV2ForCausalLM`, `layernorm_epsilon`, hybrid SWA fields)
//! - `Prism-Hadamard-Qwen3.5` (`prism_hadamard_qwen35`) & `Qwen2.5-VL` (`qwen2_5_vl`)
//! - `Gemma-4-31B-it` & `Gemma-4-E2B` (`Gemma4ForConditionalGeneration`, PLE, dual-RoPE)
//! - `MiniCPM5-2B` (`MiniCPM5ForCausalLM`, `scale_emb`, `scale_depth`, `dim_model_base`)
#![cfg(test)]

use flm_common::{
    ArchId, AttentionKind, AttentionSpec, CfgIdx, MlpKind, MlpSpec, NormKind, QuantScheme,
    RopeScaling,
};
use flm_model::{
    ArchError, ArchRegistry, Architecture, Confidence, Detection, ModelState, RejectReason,
    TensorRole, WeightPart,
    arch::{
        ARCH_ID_GRANITE, DEEPSEEK_NAMER, DeepSeekArch, Glm4MoeArch, IndexKpoolSpec,
        MODEL_TYPE_BAILING_HYBRID, MODEL_TYPE_BAILING_MOE_V3_VL, MODEL_TYPE_GLM4_MOE_LITE,
        Qwen3Arch, SinkhornMhcSpec, gemma_layer_rope_theta, sqrtsoftplus, sqrtsoftplus_f32,
    },
};
use serde_json::json;

#[test]
fn test_deepseek_v4_and_v41_flash_nested_text_config_and_dsa() {
    let v4_cfg = json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "vocab_size": 129_280,
        "intermediate_size": 6144,
        "moe_intermediate_size": 1024,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 64,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 65536
    });

    let adapter = ArchRegistry::resolve(None, &v4_cfg).expect("resolve DeepSeek-V4");
    assert_eq!(adapter.id(), ArchId::DEEPSEEK_V3);
    assert_eq!(adapter.detect(&v4_cfg), Detection::Claim(Confidence::Exact));
    let spec = adapter.spec(&v4_cfg).expect("parse DeepSeek-V4 spec");
    assert_eq!(spec.dims.hidden_size, 2048);
    assert_eq!(spec.dims.num_hidden_layers, 4);
    assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
    assert_eq!(spec.layers[1].mlp, MlpKind::Moe);
    assert_eq!(spec.layers[1].attention, AttentionKind::Mla);

    // DeepSeek-V4.1-Flash with nested `text_config` and Dynamic Sparse Attention (DSA) indexer fields
    let v41_nested_cfg = json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v4_1",
        "vision_config": {
            "hidden_size": 1152
        },
        "text_config": {
            "model_type": "deepseek_v4_1",
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 256,
            "intermediate_size": 256,
            "moe_intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 64,
            "q_lora_rank": 96,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 16,
            "v_head_dim": 32,
            "n_routed_experts": 8,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "index_n_heads": 64,
            "index_head_dim": 128,
            "index_topk": 2048,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096
        }
    });

    let v41_adapter =
        ArchRegistry::resolve(None, &v41_nested_cfg).expect("resolve DeepSeek-V4.1-Flash");
    assert_eq!(v41_adapter.id(), ArchId::DEEPSEEK_V3);
    let v41_spec = v41_adapter
        .spec(&v41_nested_cfg)
        .expect("parse nested DeepSeek-V4.1-Flash spec");
    assert_eq!(v41_spec.dims.hidden_size, 128);
    assert_eq!(v41_spec.dims.vocab_size, 256);
    assert_eq!(v41_spec.dims.num_hidden_layers, 2);

    let state = ModelState::from_spec(&v41_spec);
    assert_eq!(state.layers.len(), 2);
    let q_a_name = v41_adapter
        .namer()
        .name(TensorRole::MlaQaProj(0), WeightPart::Weight)
        .expect("MLA q_a_proj weight name");
    assert!(q_a_name.as_str().contains("q_a_proj"));
}

#[test]
fn test_deepseek_v32_and_glm_53_dsa_and_glm5_next_resolution() {
    let v32_cfg = json!({
        "architectures": ["DeepseekV32ForCausalLM"],
        "model_type": "deepseek_v32",
        "hidden_size": 7168,
        "num_hidden_layers": 3,
        "vocab_size": 129_280,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 1,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 2048,
        "max_position_embeddings": 163_840
    });
    let adapter = ArchRegistry::resolve(None, &v32_cfg).expect("resolve DeepSeek-V3.2");
    assert_eq!(adapter.id(), ArchId::DEEPSEEK_V3);
    let spec = adapter.spec(&v32_cfg).expect("spec DeepSeek-V3.2");
    assert_eq!(spec.dims.hidden_size, 7168);

    // zai-org/GLM-5.3 (GlmMoeDsaForCausalLM)
    let glm53_cfg = json!({
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "hidden_size": 5120,
        "num_hidden_layers": 3,
        "vocab_size": 151_552,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 128,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 1,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "max_position_embeddings": 131_072
    });
    let glm_adapter = ArchRegistry::resolve(None, &glm53_cfg).expect("resolve GLM-5.3");
    assert_eq!(glm_adapter.id(), ArchId::DEEPSEEK_V3);
    let glm_spec = glm_adapter.spec(&glm53_cfg).expect("spec GLM-5.3");
    assert_eq!(glm_spec.dims.vocab_size, 151_552);

    // zai-org/GLM-5.3-Flash (Glm5NextForConditionalGeneration with nested text_config)
    let glm53_flash_cfg = json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "vision_config": { "hidden_size": 1024 },
        "text_config": {
            "model_type": "glm_moe_dsa",
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "vocab_size": 151_552,
            "intermediate_size": 6144,
            "moe_intermediate_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "kv_lora_rank": 512,
            "q_lora_rank": 1024,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 64,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "first_k_dense_replace": 1,
            "max_position_embeddings": 131_072
        }
    });
    let flash_adapter =
        ArchRegistry::resolve(None, &glm53_flash_cfg).expect("resolve GLM-5.3-Flash");
    assert_eq!(flash_adapter.id(), ArchId::DEEPSEEK_V3);
    let flash_spec = flash_adapter
        .spec(&glm53_flash_cfg)
        .expect("spec GLM-5.3-Flash");
    assert_eq!(flash_spec.dims.hidden_size, 2048);
}

#[test]
fn test_mimo_v26_flash_rl_and_prism_hadamard_qwen35_resolution() {
    let mimo_cfg = json!({
        "architectures": ["MiMoV2ForCausalLM"],
        "model_type": "mimo_v2",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 256,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "layernorm_epsilon": 1e-6,
        "hybrid_layer_pattern": [0, 1],
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 32,
        "swa_rope_theta": 10000.0,
        "swa_qk_nope_head_dim": 16,
        "swa_v_head_dim": 32,
        "max_position_embeddings": 32768
    });

    let adapter = ArchRegistry::resolve(None, &mimo_cfg).expect("resolve MiMo-V2.6-Flash-RL");
    assert_eq!(adapter.id(), ArchId::QWEN35_MOE);
    let spec = adapter
        .spec(&mimo_cfg)
        .expect("parse MiMo-V2.6-Flash-RL spec");
    assert!((spec.norm.eps - 1e-6).abs() < 1e-12);
    assert_eq!(spec.dims.hidden_size, 128);
    let state = ModelState::from_spec(&spec);
    assert_eq!(state.layers.len(), 2);

    // Prism-Hadamard-Qwen3.5 heuristic model_type detection
    let prism_cfg = json!({
        "model_type": "prism_hadamard_qwen35",
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "vocab_size": 151_936,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32768
    });
    let prism_adapter =
        ArchRegistry::resolve(None, &prism_cfg).expect("resolve prism_hadamard_qwen35");
    assert_eq!(prism_adapter.id(), ArchId::QWEN3);
}

#[test]
fn test_gemma4_31b_and_e2b_ple_and_minicpm5_resolution() {
    let gemma4_cfg = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "vision_config": { "hidden_size": 1152 },
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2048,
            "num_hidden_layers": 6,
            "vocab_size": 262_144,
            "intermediate_size": 8192,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "global_head_dim": 256,
            "num_global_key_value_heads": 4,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262_144,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131_072
        }
    });

    let gemma4_adapter = ArchRegistry::resolve(None, &gemma4_cfg).expect("resolve Gemma-4");
    assert_eq!(gemma4_adapter.id(), ArchId::GEMMA2);
    let gemma4_spec = gemma4_adapter.spec(&gemma4_cfg).expect("spec Gemma-4");
    assert_eq!(gemma4_spec.norm.kind, NormKind::RmsNorm);
    assert_eq!(gemma4_spec.attn_cfgs.len(), 2);
    assert!((gemma_layer_rope_theta(&gemma4_cfg, 0) - 10_000.0).abs() < 1e-6);
    assert!((gemma_layer_rope_theta(&gemma4_cfg, 5) - 1_000_000.0).abs() < 1e-6);

    // openbmb/MiniCPM5-2B
    let minicpm5_cfg = json!({
        "architectures": ["MiniCPM5ForCausalLM"],
        "model_type": "minicpm5",
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "vocab_size": 122_753,
        "intermediate_size": 5632,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-5,
        "scale_emb": 12.0,
        "scale_depth": 1.4,
        "dim_model_base": 256,
        "max_position_embeddings": 32768
    });
    let minicpm_adapter = ArchRegistry::resolve(None, &minicpm5_cfg).expect("resolve MiniCPM5-2B");
    assert_eq!(minicpm_adapter.id(), ArchId::LLAMA);
    let minicpm_spec = minicpm_adapter.spec(&minicpm5_cfg).expect("spec MiniCPM5");
    assert_eq!(minicpm_spec.dims.vocab_size, 122_753);
}

/// Live `Qwen/Qwen3.8-27B` & `llamaindex/OCRia-1` `config.json` schema.
const QWEN38_LIVE_CFG_JSON: &str = r#"{
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "language_model_only": false,
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "tie_word_embeddings": false,
    "transformers_version": "5.8.0.dev0",
    "vision_config": {"model_type": "qwen3_5", "hidden_size": 1152},
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "attn_output_gate": true,
        "output_gate_type": "swish",
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "vocab_size": 248320,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10]
        }
    }
}"#;

/// Live `XingChen-AGI/Xing4.1-Preview` `config.json` schema.
const XING41_LIVE_CFG_JSON: &str = r#"{
    "architectures": ["DeepseekV32ForCausalLM"],
    "model_type": "Xing4.1-Preview",
    "auto_map": {
        "AutoConfig": "configuration_deepseek.DeepseekV3Config",
        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV3ForCausalLM"
    },
    "hidden_size": 4096,
    "intermediate_size": 18432,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 4,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "kv_lora_rank": 512,
    "q_lora_rank": 1536,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "n_group": 1,
    "topk_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "num_experts_per_tok": 8,
    "first_k_dense_replace": 3,
    "moe_layer_freq": 1,
    "ep_size": 1,
    "index_head_dim": 128,
    "index_n_heads": 64,
    "index_topk": 2048,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "norm_topk_prob": true,
    "routed_scaling_factor": 2.5,
    "rms_norm_eps": 1e-5,
    "rope_theta": 100000,
    "rope_scaling": {
        "type": "yarn",
        "factor": 32.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 32768
    },
    "max_position_embeddings": 1048576,
    "vocab_size": 131072,
    "dtype": "bfloat16",
    "transformers_version": "5.15.0"
}"#;

/// Live `ibm-granite/granite-docling-v2-2b` `config.json` schema.
const GRANITE_DOCLING_LIVE_CFG_JSON: &str = r#"{
    "architectures": ["GraniteDoclingForConditionalGeneration"],
    "model_type": "granite_docling",
    "dtype": "bfloat16",
    "image_token_id": 100337,
    "tie_word_embeddings": true,
    "vision_config": {"model_type": "granite_docling_vision", "hidden_size": 1152},
    "text_config": {
        "model_type": "granite_docling_text",
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "embedding_multiplier": 12.0,
        "residual_multiplier": 0.22,
        "attention_multiplier": 0.0078125,
        "logits_scaling": 8.0,
        "max_position_embeddings": 131072,
        "vocab_size": 133800,
        "tie_word_embeddings": true,
        "num_mtp_layers": 3,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}
    }
}"#;

/// Live `inclusionAI/LingSante-3.1-flash` `config.json` schema.
const BAILING_LIVE_CFG_JSON: &str = r#"{
    "architectures": ["BailingMoeV3ForCausalLM"],
    "model_type": "bailing_hybrid",
    "eos_token_id": 156895,
    "first_k_dense_replace": 4,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 10240,
    "kv_lora_rank": 512,
    "layer_group_size": 8,
    "max_position_embeddings": 262144,
    "moe_intermediate_size": 1280,
    "moe_shared_expert_intermediate_size": 1280,
    "n_group": 8,
    "no_kda_lora": true,
    "norm_topk_prob": true,
    "num_attention_heads": 64,
    "num_experts": 512,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 72,
    "num_key_value_heads": 64,
    "num_shared_experts": 1,
    "partial_rotary_factor": 0.5,
    "q_lora_rank": 1536,
    "qk_head_dim": 192,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-6,
    "rope_interleave": true,
    "rope_theta": 6000000,
    "rotary_dim": 64,
    "routed_scaling_factor": 2.5,
    "score_function": "sigmoid",
    "scoring_func": "sigmoid",
    "short_conv_kernel_size": 4,
    "tie_word_embeddings": false,
    "topk_group": 4,
    "topk_method": "noaux_tc",
    "use_qk_norm": true,
    "v_head_dim": 128,
    "vocab_size": 157184
}"#;

#[test]
fn test_dec_2026_live_supported_qwen38_ocria_xing41_and_granite_docling()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Qwen/Qwen3.8-27B & llamaindex/OCRia-1 live schema (`Qwen3_5ForConditionalGeneration`)
    let qwen38_cfg: serde_json::Value = serde_json::from_str(QWEN38_LIVE_CFG_JSON)?;
    let qwen_adapter = ArchRegistry::resolve(None, &qwen38_cfg)?;
    assert_eq!(qwen_adapter.id(), ArchId::QWEN3);
    let qwen_spec = qwen_adapter.spec(&qwen38_cfg)?;
    assert_eq!(qwen_spec.dims.hidden_size, 5120);
    assert_eq!(qwen_spec.attn_cfgs.len(), 2);

    // 2. nvidia/Qwen3.8-27B-NVFP4-QAD adds ModelOpt `quantization_config`
    let mut nvfp4_cfg = qwen38_cfg;
    if let Some(obj) = nvfp4_cfg.as_object_mut() {
        obj.insert(
            "quantization_config".to_owned(),
            json!({"quant_method": "modelopt", "quant_algo": "NVFP4"}),
        );
    }
    let nvfp4_adapter = ArchRegistry::resolve(None, &nvfp4_cfg)?;
    assert_eq!(nvfp4_adapter.id(), ArchId::QWEN3);
    let nvfp4_spec = nvfp4_adapter.spec(&nvfp4_cfg)?;
    assert_eq!(nvfp4_spec.dims.vocab_size, 248_320);

    // 3. XingChen-AGI/Xing4.1-Preview live schema (`DeepseekV32ForCausalLM` + `auto_map` + YaRN)
    let xing41_cfg: serde_json::Value = serde_json::from_str(XING41_LIVE_CFG_JSON)?;
    let xing_adapter = ArchRegistry::resolve(None, &xing41_cfg)?;
    assert_eq!(xing_adapter.id(), ArchId::DEEPSEEK_V3);
    let xing_spec = xing_adapter.spec(&xing41_cfg)?;
    assert_eq!(xing_spec.dims.hidden_size, 4096);
    assert_eq!(xing_spec.dims.vocab_size, 131_072);

    // 4. ibm-granite/granite-docling-v2-2b live schema (`GraniteDoclingForConditionalGeneration`)
    let granite_docling_cfg: serde_json::Value =
        serde_json::from_str(GRANITE_DOCLING_LIVE_CFG_JSON)?;
    let gd_adapter = ArchRegistry::resolve(None, &granite_docling_cfg)?;
    assert_eq!(gd_adapter.id(), ARCH_ID_GRANITE);
    let gd_spec = gd_adapter.spec(&granite_docling_cfg)?;
    assert_eq!(gd_spec.dims.hidden_size, 2048);
    assert_eq!(gd_spec.dims.num_hidden_layers, 24);
    assert_eq!(gd_spec.dims.vocab_size, 133_800);
    assert!(gd_spec.dims.tie_word_embeddings);
    assert_eq!(gd_spec.quirks.embedding_multiplier(), Some(12.0));
    assert_eq!(gd_spec.quirks.residual_multiplier(), Some(0.22));
    assert_eq!(gd_spec.quirks.attention_multiplier(), Some(0.007_812_5));
    assert_eq!(gd_spec.quirks.logit_scale(), Some(0.125));
    assert!((gd_spec.rope.theta - 10_000_000.0).abs() < f64::EPSILON);

    // 5. inclusionAI/LingSante-3.1-flash (`BailingMoeV3ForCausalLM` / `bailing_hybrid`)
    let mut bailing_cfg: serde_json::Value = serde_json::from_str(BAILING_LIVE_CFG_JSON)?;
    let bailing_adapter = ArchRegistry::resolve(None, &bailing_cfg)?;
    assert_eq!(bailing_adapter.id(), ArchId::BAILING);
    let bailing_spec = bailing_adapter.spec(&bailing_cfg)?;
    assert_eq!(bailing_spec.dims.num_hidden_layers, 72);
    if let Some(obj) = bailing_cfg.as_object_mut() {
        obj.insert("rope_scaling".to_owned(), serde_json::Value::Null);
    }
    let bailing_null_rope = bailing_adapter.spec(&bailing_cfg)?;
    assert_eq!(bailing_null_rope.rope.scaling, RopeScaling::None);
    if let Some(obj) = bailing_cfg.as_object_mut() {
        obj.insert(
            "rope_scaling".to_owned(),
            json!({"type": "dynamic", "factor": 2.0}),
        );
    }
    assert!(matches!(
        bailing_adapter.spec(&bailing_cfg),
        Err(ArchError::UnsupportedFeature { arch, ref feature, .. })
            if arch == ArchId::BAILING && feature == "rope_scaling"
    ));
    Ok(())
}

/// Unimplemented late-2026 trending configs as `(label, config, expected unsupported feature)`.
fn unimplemented_late_2026_cases() -> [(&'static str, serde_json::Value, &'static str); 6] {
    [
        (
            "ERNIE-5.5-Flash-Preview",
            json!({
                "architectures": ["Ernie5_5_MoeForCausalLM"],
                "model_type": "ernie5_5_moe",
                "hidden_act": "situ"
            }),
            "hidden_act",
        ),
        (
            "Raon-1-mini",
            json!({
                "architectures": ["Raon1MiniForCausalLM"],
                "model_type": "raon1_mini",
                "hidden_act": "situ"
            }),
            "hidden_act",
        ),
        (
            "UnknownGatedNorm-37B",
            json!({
                "architectures": ["UnknownGatedNormForCausalLM"],
                "model_type": "unknown_gated_norm",
                "norm_type": "GatedNorm"
            }),
            "norm_type",
        ),
        (
            "InfiX-V1-base",
            json!({
                "architectures": ["InfixV1ForCausalLM"],
                "model_type": "infix_v1",
                "swa_head_dim": 192,
                "swa_v_head_dim": 128,
                "softmax_type": "learnable"
            }),
            "softmax_type",
        ),
        (
            "InfiX-V1-base-heterogeneous-swa",
            json!({
                "architectures": ["InfixV1ForCausalLM"],
                "model_type": "infix_v1",
                "swa_head_dim": 192,
                "swa_v_head_dim": 128
            }),
            "swa_head_dim",
        ),
        (
            "UnknownConv7Model-1.7B",
            json!({
                "architectures": ["UnknownConv7ForCausalLM"],
                "model_type": "unknown_conv7",
                "conv_L_cache": 7,
                "use_sandwich_norm": true
            }),
            "conv_L_cache",
        ),
    ]
}

#[test]
fn test_dec_2026_looped_and_novel_architectures_rejected_with_unsupported_feature() {
    // 1. thinkingmachines/Inkling-2-Mini (loop_config + d_rel zero-RoPE bias)
    let inkling_cfg = json!({
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201_024,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 6,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    });
    let inkling_adapter = ArchRegistry::resolve(None, &inkling_cfg)
        .expect("InklingLoopArch should resolve inkling2_loop exact match");
    assert_eq!(
        inkling_adapter.id(),
        flm_model::arch::inkling::ARCH_ID_INKLING2_LOOP
    );

    // 2. sensenova/SenseNova-Loop-9B (`loop_settings` wrapping `qwen3_5_text`)
    let sensenova_cfg = json!({
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "model_type": "sensenova_loop",
        "attn_implementation": "sdpa",
        "loop_settings": {"start": 4, "end": 28, "counts": [2], "eval_count": 2},
        "mhc": {"start": 4, "end": 28, "streams": 2, "iterations": 20},
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 248_320
        }
    });
    let sensenova_adapter = ArchRegistry::resolve(None, &sensenova_cfg)
        .expect("SenseNovaLoopArch should resolve sensenova_loop exact match");
    assert_eq!(
        sensenova_adapter.id(),
        flm_model::arch::inkling::ARCH_ID_SENSENOVA_LOOP
    );
    assert!(matches!(
        Qwen3Arch.detect(&sensenova_cfg),
        Detection::Reject(RejectReason::UnsupportedField { ref field, .. }) if field == "loop_settings"
    ));
    assert!(matches!(
        Qwen3Arch.spec(&sensenova_cfg),
        Err(ArchError::UnsupportedFeature { arch, ref feature, .. })
            if arch == ArchId::QWEN3 && feature == "loop_settings"
    ));

    // Even a Qwen3_5ForConditionalGeneration config carrying `loop_settings` MUST be rejected!
    let looped_qwen = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "loop_settings": {"start": 2, "end": 10, "counts": [2], "eval_count": 2},
        "text_config": {"model_type": "qwen3_5_text", "hidden_size": 256, "num_hidden_layers": 12}
    });
    assert!(matches!(
        Qwen3Arch.detect(&looped_qwen),
        Detection::Reject(RejectReason::UnsupportedField { ref field, .. }) if field == "loop_settings"
    ));
    assert!(matches!(
        ArchRegistry::resolve(None, &looped_qwen),
        Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "loop_settings"
    ));

    // 3. deepseek-ai/DeepSeek-V4.1-Flash-1017 live non-MLA config (`o_lora_rank`, no `kv_lora_rank`, `sqrtsoftplus`)
    let live_dsv41_cfg = json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129_280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "scoring_func": "sqrtsoftplus",
            "max_position_embeddings": 1_048_576
        }
    });
    let dsv41_adapter =
        ArchRegistry::resolve(None, &live_dsv41_cfg).expect("DeepSeekArch claims DeepseekV41");
    assert!(matches!(
        dsv41_adapter.spec(&live_dsv41_cfg),
        Err(ArchError::UnsupportedFeature { arch, ref feature, .. })
            if arch == ArchId::DEEPSEEK_V3 && feature == "scoring_func"
    ));
    let mut live_dsv41_sigmoid = live_dsv41_cfg;
    if let Some(tc) = live_dsv41_sigmoid
        .get_mut("text_config")
        .and_then(serde_json::Value::as_object_mut)
    {
        tc.insert("scoring_func".to_owned(), json!("sigmoid"));
    }
    assert_dsv4(dsv41_adapter, &live_dsv41_sigmoid, (1024, 8, Some(512)));

    // 4. Other unimplemented late-2026 trending configs fail loudly with typed UnsupportedFeature.
    let unimplemented_cases = unimplemented_late_2026_cases();

    for (label, cfg, expected_feature) in unimplemented_cases {
        let res = ArchRegistry::resolve(None, &cfg);
        assert!(
            matches!(
                res,
                Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == expected_feature
            ),
            "{label}: expected UnsupportedFeature('{expected_feature}'), got {res:?}"
        );
    }

    // 5. Track L208.C promoted late-2026 architectures resolve to dedicated adapters.
    for (cfg, expected_id) in [
        (
            json!({"architectures": ["Kolibri1_1ForCausalLM"], "model_type": "kolibri1_1"}),
            ArchId::KOLIBRI,
        ),
        (
            json!({"architectures": ["OlmicroForCausalLM"], "model_type": "olmicro"}),
            ArchId::OLMICRO,
        ),
        (
            json!({"architectures": ["AionInstructForCausalLM"], "model_type": "aion_instruct"}),
            ArchId::AION,
        ),
    ] {
        assert_eq!(
            ArchRegistry::resolve(None, &cfg)
                .expect("L208.C adapter should resolve")
                .id(),
            expected_id
        );
    }
}

/// Live `zai-org/GLM-4.7-Flash` `config.json` (`Glm4MoeLiteForCausalLM`, `glm4_moe_lite`, 47L MLA).
const GLM47_FLASH_LIVE_CFG_JSON: &str = r#"{
    "architectures": ["Glm4MoeLiteForCausalLM"], "model_type": "glm4_moe_lite",
    "attention_bias": false, "attention_dropout": 0.0, "hidden_act": "silu",
    "pad_token_id": 154820, "eos_token_id": [154820, 154827, 154829],
    "hidden_size": 2048, "intermediate_size": 10240, "moe_intermediate_size": 1536,
    "max_position_embeddings": 202752, "topk_method": "noaux_tc", "norm_topk_prob": true,
    "num_attention_heads": 20, "num_key_value_heads": 20, "n_group": 1, "topk_group": 1,
    "n_routed_experts": 64, "n_shared_experts": 1, "routed_scaling_factor": 1.8,
    "num_experts_per_tok": 4, "first_k_dense_replace": 1, "num_hidden_layers": 47,
    "num_nextn_predict_layers": 1, "partial_rotary_factor": 1.0, "rms_norm_eps": 1e-05,
    "rope_scaling": null, "rope_theta": 1000000, "tie_word_embeddings": false,
    "dtype": "bfloat16", "transformers_version": "5.0.0rc0", "q_lora_rank": 768,
    "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64,
    "v_head_dim": 256, "vocab_size": 154880
}"#;

#[test]
fn test_glm47_flash_glm4_moe_lite_live_config_and_partial_rotary_validation()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg: serde_json::Value = serde_json::from_str(GLM47_FLASH_LIVE_CFG_JSON)?;
    assert!(matches!(Glm4MoeArch.detect(&cfg), Detection::Reject(_)));
    let adapter = ArchRegistry::resolve(None, &cfg)?;
    assert_eq!(adapter.id(), ArchId::DEEPSEEK_V3);
    assert_eq!(
        ArchRegistry::resolve(Some(MODEL_TYPE_GLM4_MOE_LITE), &cfg)?.id(),
        ArchId::DEEPSEEK_V3
    );
    assert_eq!(
        ArchRegistry::resolve_gguf(MODEL_TYPE_GLM4_MOE_LITE)?.id(),
        ArchId::DEEPSEEK_V3
    );
    let spec = adapter.spec(&cfg)?;
    assert_eq!(spec.dims.num_hidden_layers, 47);
    assert_eq!(spec.layers.len(), 47);
    assert!(
        spec.layers
            .iter()
            .all(|l| l.attention == AttentionKind::Mla)
    );
    assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
    assert!(spec.layers[1..].iter().all(|l| l.mlp == MlpKind::Moe));
    match &spec.attn_cfgs[0] {
        AttentionSpec::Mla(mla) => {
            assert_eq!(
                (mla.kv_lora_rank, mla.q_lora_rank, mla.num_heads.get()),
                (512, 768, 20)
            );
            assert_eq!(
                (mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.v_head_dim),
                (192, 64, 256)
            );
        }
        other => panic!("expected MLA spec, got {other:?}"),
    }
    match &spec.mlp_cfgs[0] {
        MlpSpec::Moe(moe) => {
            assert_eq!((moe.n_routed.get(), moe.top_k.get()), (64, 4));
            assert_eq!(moe.shared.as_ref().map(|s| s.intermediate), Some(1536));
        }
        MlpSpec::Dense(other) => panic!("expected MoE spec, got Dense({other:?})"),
    }
    assert!((spec.rope.partial_rotary_factor - 1.0).abs() < f64::EPSILON);
    cfg["partial_rotary_factor"] = json!(0.5);
    assert!((adapter.spec(&cfg)?.rope.partial_rotary_factor - 0.5).abs() < f64::EPSILON);
    for bad in [json!(0.0), json!(-0.25), json!(1.25), json!("invalid")] {
        cfg["partial_rotary_factor"] = bad.clone();
        assert!(
            matches!(adapter.spec(&cfg), Err(ArchError::ParseError { arch, .. }) if arch == ArchId::DEEPSEEK_V3),
            "expected ParseError for partial_rotary_factor={bad}"
        );
    }
    Ok(())
}

const GLM53_FLASH_BASE_JSON: &str = r#"{
    "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
    "image_token_id": 154854, "video_token_id": 154855, "image_start_token_id": 154830,
    "image_end_token_id": 154831, "video_start_token_id": 154832, "video_end_token_id": 154833,
    "tie_word_embeddings": false, "transformers_version": "5.16.0",
    "vision_config": {"model_type": "glm5_next_vision", "hidden_size": 1024},
    "text_config": {
        "model_type": "glm5_next_text", "attention_bias": false, "attention_dropout": 0.0,
        "dtype": "bfloat16", "eos_token_id": [154820, 154827, 154829], "pad_token_id": 154820,
        "first_k_dense_replace": 3, "hc_eps": 1e-6, "hc_mult": 4, "hc_sinkhorn_iters": 20,
        "head_dim": 0, "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 12288,
        "index_head_dim": 128, "index_kpool": 4, "index_kpool_always_select_tail": true,
        "index_kpool_compress": true, "index_n_heads": 32, "index_topk": 2048,
        "index_share_for_mtp_iteration": true, "indexer_rope_interleave": true,
        "kv_lora_rank": 512,
        "linear_attn_config": {
            "num_heads": 64, "gate_lower_bound": -5.0, "head_dim": 128,
            "short_conv_kernel_size": 4
        },
        "max_position_embeddings": 1048576, "mhc": true, "mla_use_nope": true,
        "moe_intermediate_size": 2048, "moe_router_dtype": "float32", "n_group": 1,
        "n_routed_experts": 288, "n_shared_experts": 1, "norm_topk_prob": true,
        "num_attention_heads": 64, "num_experts_per_tok": 8, "num_hidden_layers": 45,
        "num_key_value_heads": 64, "num_nextn_predict_layers": 1, "output_router_logits": false,
        "q_lora_rank": 1536, "qk_head_dim": 256, "qk_nope_head_dim": 256, "qk_rope_head_dim": 0,
        "rms_norm_eps": 1e-5, "routed_scaling_factor": 2.5, "router_aux_loss_coef": 0.001,
        "scoring_func": "sigmoid", "swiglu_limit": 10.0, "tie_word_embeddings": false,
        "topk_group": 1, "topk_method": "noaux_tc", "use_cache": true, "v_head_dim": 256,
        "vocab_size": 154880
    }
}"#;

fn live_glm53_flash_config() -> serde_json::Value {
    let full_attn_layers: Vec<usize> = (0..45).filter(|&i| (i + 1) % 4 == 0).collect();
    let kda_layers: Vec<usize> = (0..45).filter(|&i| (i + 1) % 4 != 0).collect();
    let layer_types: Vec<&str> = (0..45)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let mlp_layer_types: Vec<&str> = (0..45)
        .map(|i| if i < 3 { "dense" } else { "sparse" })
        .collect();
    let mut cfg: serde_json::Value =
        serde_json::from_str(GLM53_FLASH_BASE_JSON).expect("valid GLM-5.3-Flash JSON");
    cfg["text_config"]["indexer_types"] = json!(vec!["full"; 45]);
    cfg["text_config"]["layer_types"] = json!(layer_types);
    cfg["text_config"]["mlp_layer_types"] = json!(mlp_layer_types);
    cfg["text_config"]["linear_attn_config"]["kda_layers"] = json!(kda_layers);
    cfg["text_config"]["linear_attn_config"]["full_attn_layers"] = json!(full_attn_layers);
    cfg
}

fn assert_unsup(adapter: &dyn Architecture, cfg: &serde_json::Value, expected: &str, sub: &str) {
    match adapter.spec(cfg) {
        Err(ArchError::UnsupportedFeature {
            arch,
            feature,
            value,
        }) => {
            assert_eq!((arch, feature.as_str()), (adapter.id(), expected));
            assert!(
                sub.is_empty() || value.contains(sub),
                "expected '{sub}' in '{value}'"
            );
        }
        other => panic!("expected UnsupportedFeature('{expected}'), got {other:?}"),
    }
}

fn assert_dsv4(a: &dyn Architecture, c: &serde_json::Value, w: (usize, usize, Option<usize>)) {
    let spec = a.spec(c).expect("DeepSeek-V4 supported");
    let v = spec.quirks.deepseek_v4_attn().expect("DeepSeekV4AttnSpec");
    assert_eq!((v.o_lora_rank, v.o_groups, v.mqa_wkv_head_dim), w);
}

#[test]
fn test_glm53_flash_glm5_next_hybrid_plan_sinkhorn_mhc_and_fail_loud_spec()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = live_glm53_flash_config();
    let adapter = ArchRegistry::resolve(None, &cfg)?;
    assert_eq!(adapter.id(), ArchId::DEEPSEEK_V3);
    let mhc = adapter.spec(&cfg)?.quirks.hyper_connection().copied();
    assert_eq!(mhc.map(|h| h.num_streams), Some(4));
    let plan = DeepSeekArch.parse_plan(&cfg)?;
    let layers = &plan.spec.layers;
    assert_eq!(layers.len(), 45);
    assert_eq!(
        layers
            .iter()
            .filter(|l| l.attention == AttentionKind::Kda && l.attn_cfg == CfgIdx::new(1))
            .count(),
        34
    );
    let mla_indices: Vec<usize> = layers
        .iter()
        .filter(|l| l.attention == AttentionKind::Mla && l.attn_cfg == CfgIdx::new(0))
        .map(|l| l.layer_idx.get())
        .collect();
    assert_eq!(mla_indices, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]);
    assert_eq!(layers.iter().filter(|l| l.mlp == MlpKind::Dense).count(), 3);
    assert_eq!(layers.iter().filter(|l| l.mlp == MlpKind::Moe).count(), 42);
    assert_eq!(plan.spec.quirks.kda_lower_bound, Some(-5.0));
    match (&plan.spec.attn_cfgs[0], &plan.spec.attn_cfgs[1]) {
        (AttentionSpec::Mla(mla), AttentionSpec::Kda(kda)) => {
            assert_eq!((mla.qk_rope_head_dim, mla.qk_nope_head_dim), (0, 256));
            assert_eq!((mla.kv_lora_rank, kda.num_heads.get()), (512, 64));
            assert_eq!(
                (kda.head_dim, kda.conv_kernel_size, kda.conv_dim),
                (128, 4, 8192)
            );
        }
        other => panic!("expected (NoPE MLA, KDA), got {other:?}"),
    }
    assert!(plan.hybrid.mla_use_nope);
    assert_eq!(plan.hybrid.swiglu_limit, Some(10.0));
    let kpool = plan.hybrid.index_kpool.expect("expected IndexKpoolSpec");
    assert_eq!(
        kpool,
        IndexKpoolSpec {
            index_kpool: 4,
            always_select_tail: true,
            compress: true,
        }
    );
    let mhc: SinkhornMhcSpec = plan.hybrid.mhc.expect("expected SinkhornMhcSpec");
    assert_eq!((mhc.hc_mult, mhc.sinkhorn_iters, mhc.eps), (4, 20, 1e-6));
    let logits = [
        500.0, 501.2, 499.4, 500.3, 498.8, 500.9, 501.5, 499.7, 501.1, 499.2, 500.0, 500.8, 499.5,
        500.4, 499.9, 501.3,
    ];
    let ds = mhc.project_doubly_stochastic(&logits)?;
    assert!(ds.len() == 16 && ds.iter().all(|&v| v.is_finite() && v > 0.0));
    for r in 0..4 {
        assert!((ds[r * 4..(r + 1) * 4].iter().sum::<f64>() - 1.0).abs() < 1e-4);
        assert!(((0..4).map(|c| ds[c * 4 + r]).sum::<f64>() - 1.0).abs() < 1e-4);
    }
    assert!(mhc.project_doubly_stochastic(&[0.0; 3]).is_err());

    let mut no_mhc = cfg;
    no_mhc["text_config"]["mhc"] = json!(false);
    assert_eq!(adapter.spec(&no_mhc)?.attn_cfgs.len(), 2);
    let mut missing_la = no_mhc.clone();
    missing_la["text_config"]
        .as_object_mut()
        .expect("text_config")
        .remove("linear_attn_config");
    assert!(matches!(
        adapter.spec(&missing_la),
        Err(ArchError::ParseError {
            arch: ArchId::DEEPSEEK_V3,
            ..
        })
    ));
    let mut bad_layer = no_mhc;
    bad_layer["text_config"]["layer_types"][0] = json!("unknown_attention_kind");
    assert_unsup(adapter, &bad_layer, "layer_types", "");
    Ok(())
}

const LING32_AIR_BASE_JSON: &str = r#"{
    "model_type": "bailing_moe_v3_vl", "architectures": ["BailingMoeV3VLForConditionalGeneration"],
    "auto_map": {"AutoConfig": "configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig", "AutoModelForCausalLM": "modeling_bailing_moe_v3_vl.BailingMoeV3VLForConditionalGeneration"},
    "dtype": "bfloat16", "transformers_version": "4.56.2", "tie_word_embeddings": false,
    "norm_query_embeds": false, "image_token_id": 157157, "video_token_id": 156909,
    "vision_start_token_id": 157158, "vision_end_token_id": 157159,
    "video_start_token_id": 157160, "video_end_token_id": 157161,
    "vision_config": {"model_type": "qwen3_moe_vit", "depth": 27, "hidden_size": 1152},
    "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128], "modules_to_not_convert": ["model.visual", "lm_head"]},
    "text_config": {
        "model_type": "bailing_hybrid", "num_hidden_layers": 42, "hidden_size": 2560,
        "intermediate_size": 6144, "eos_token_id": 156895, "pad_token_id": 156892,
        "first_k_dense_replace": 2, "max_position_embeddings": 262144, "moe_intermediate_size": 768,
        "num_experts_per_tok": 8, "num_attention_heads": 32, "q_lora_rank": null,
        "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "num_experts": 512, "num_key_value_heads": 32, "rope_theta": 6000000,
        "mrope_section": [8, 12, 12], "rms_norm_eps": 1e-6, "head_dim": 128, "vocab_size": 157184,
        "partial_rotary_factor": 0.5, "router_dtype": "fp32", "moe_router_enable_expert_bias": true,
        "routed_scaling_factor": 2.5, "n_group": 8, "topk_group": 4, "use_qk_norm": true,
        "score_function": "sigmoid", "moe_shared_expert_intermediate_size": 768,
        "layer_group_size": 6, "group_norm_size": 1, "linear_silu": true, "rotary_dim": 64,
        "use_mla_nope": false, "short_conv_kernel_size": 4,
        "gated_attention_proj_granularity_type": "head_wise", "no_kda_lora": true,
        "kda_safe_gate": true, "kda_lower_bound": -5.0, "norm_topk_prob": true,
        "num_nextn_predict_layers": 1
    }
}"#;

#[test]
fn test_ling_32_air_and_lingsante_31_flash_live_bailing_configs()
-> Result<(), Box<dyn std::error::Error>> {
    let mut ling32_cfg: serde_json::Value = serde_json::from_str(LING32_AIR_BASE_JSON)?;
    let mut expert_limits = vec![0; 35];
    expert_limits.extend(vec![4; 7]);
    let mut share_limits = vec![0; 34];
    share_limits.extend(vec![5; 6]);
    share_limits.extend(vec![7; 2]);
    ling32_cfg["text_config"]["expert_swiglu_limit_list"] = json!(expert_limits);
    ling32_cfg["text_config"]["share_expert_swiglu_limit_list"] = json!(share_limits);

    let adapter = ArchRegistry::resolve(None, &ling32_cfg)?;
    assert_eq!(adapter.id(), ArchId::BAILING);
    assert_eq!(
        ArchRegistry::resolve(Some(MODEL_TYPE_BAILING_MOE_V3_VL), &ling32_cfg)?.id(),
        ArchId::BAILING
    );
    assert_eq!(
        ArchRegistry::resolve(Some(MODEL_TYPE_BAILING_HYBRID), &ling32_cfg)?.id(),
        ArchId::BAILING
    );
    let spec = adapter.spec(&ling32_cfg)?;
    assert_eq!(
        (spec.dims.num_hidden_layers, spec.dims.hidden_size),
        (42, 2560)
    );
    assert_eq!(spec.quant, QuantScheme::Fp8E4m3 { block_size: 128 });
    assert_eq!(spec.quirks.kda_lower_bound, Some(-5.0));
    assert_eq!(
        spec.layers
            .iter()
            .filter(|l| l.attention == AttentionKind::Kda)
            .count(),
        35
    );
    assert_eq!(
        spec.layers
            .iter()
            .filter(|l| l.attention == AttentionKind::Mla)
            .count(),
        7
    );
    assert!(
        matches!(&spec.attn_cfgs[1], AttentionSpec::Mla(m) if m.kv_lora_rank == 512 && m.q_lora_rank == 0)
    );
    assert!(
        matches!(&spec.mlp_cfgs[1], MlpSpec::Moe(m) if m.n_routed.get() == 512 && m.top_k.get() == 8)
    );

    let mut bad_nqe = ling32_cfg.clone();
    bad_nqe["norm_query_embeds"] = json!(true);
    assert_unsup(adapter, &bad_nqe, "norm_query_embeds", "");
    let mut bad_gran = ling32_cfg.clone();
    bad_gran["text_config"]["gated_attention_proj_granularity_type"] = json!("element_wise");
    assert_unsup(
        adapter,
        &bad_gran,
        "gated_attention_proj_granularity_type",
        "",
    );
    let mut bad_mrope = ling32_cfg.clone();
    bad_mrope["text_config"]["mrope_section"] = json!([8, 8, 8]);
    assert!(matches!(
        adapter.spec(&bad_mrope),
        Err(ArchError::ParseError {
            arch: ArchId::BAILING,
            ..
        })
    ));
    let mut unknown_nested = ling32_cfg;
    unknown_nested["text_config"]["unrecognized_future_flag"] = json!(true);
    assert_unsup(adapter, &unknown_nested, "unrecognized_future_flag", "");

    let mut lingsante_cfg: serde_json::Value = serde_json::from_str(BAILING_LIVE_CFG_JSON)?;
    lingsante_cfg["rope_scaling"] = serde_json::Value::Null;
    lingsante_cfg["quantization_config"] = json!({"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]});
    let ls_spec = adapter.spec(&lingsante_cfg)?;
    assert_eq!(ls_spec.dims.num_hidden_layers, 72);
    assert_eq!(ls_spec.rope.scaling, RopeScaling::None);
    assert_eq!(ls_spec.quant, QuantScheme::Fp8E4m3 { block_size: 128 });
    Ok(())
}

#[test]
fn test_deepseek_v4_flash_0731_sqrtsoftplus_wkv_and_o_lora_rank()
-> Result<(), Box<dyn std::error::Error>> {
    assert!((sqrtsoftplus(0.0) - 2.0_f64.ln().sqrt()).abs() < 1e-12);
    assert!((sqrtsoftplus(2.5) - 2.5_f64.exp().ln_1p().sqrt()).abs() < 1e-12);
    assert!((sqrtsoftplus(1000.0) - 1000.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(sqrtsoftplus(-1000.0), 0.0);
    assert!((sqrtsoftplus_f32(100.0_f32) - 10.0_f32).abs() < 1e-5);
    assert_eq!(
        DEEPSEEK_NAMER
            .mqa_wkv_proj_name(0, WeightPart::Weight)
            .as_str(),
        "model.layers.0.self_attn.wkv.weight"
    );

    let mut dsv4_cfg: serde_json::Value = serde_json::from_str(
        r#"{
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "hidden_size": 4096, "head_dim": 512, "num_hidden_layers": 43, "num_hash_layers": 3,
        "num_attention_heads": 64, "num_key_value_heads": 1, "num_nextn_predict_layers": 1,
        "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
        "num_experts_per_tok": 6, "q_lora_rank": 1024, "o_lora_rank": 1024, "o_groups": 8,
        "qk_rope_head_dim": 64, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
        "index_head_dim": 128, "index_n_heads": 64, "index_topk": 512,
        "scoring_func": "sqrtsoftplus", "sliding_window": 128, "swiglu_limit": 10.0,
        "max_position_embeddings": 1048576, "vocab_size": 129280
    }"#,
    )?;
    let adapter = ArchRegistry::resolve(None, &dsv4_cfg)?;
    assert_unsup(adapter, &dsv4_cfg, "scoring_func", "sqrtsoftplus");
    dsv4_cfg["scoring_func"] = json!("sigmoid");
    assert_dsv4(adapter, &dsv4_cfg, (1024, 8, Some(512)));
    for (k, v) in [
        ("kv_lora_rank", 512),
        ("qk_nope_head_dim", 128),
        ("v_head_dim", 128),
    ] {
        dsv4_cfg[k] = json!(v);
    }
    assert_dsv4(adapter, &dsv4_cfg, (1024, 8, None));
    let gc4 = json!({"architectures": ["GigaChat4ForCausalLM"], "model_type": "gigachat4", "norm_type": "GatedNorm"});
    assert_eq!(
        ArchRegistry::resolve(None, &gc4)?.id(),
        flm_model::arch::gigachat4::ARCH_ID_GIGACHAT4
    );
    Ok(())
}
