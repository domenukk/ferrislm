// verification-level: V5
//! Integration tests for `L137.G.1` (`docs/design/llama_cpp_parity.md` §7.1–§7.2, §8.5):
//! 1. Bidirectional Encoder & Cross-Encoder Reranker architecture families (`bert`, `modern-bert`,
//!    `nomic-bert`, `nomic-bert-moe`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`, `neo-bert`,
//!    `gemma-embedding`, `llama-embed`, `t5encoder`) with non-causal attention masks, pooling
//!    (`CLS`, `Mean`, `Last`) + L2 normalization, and sequence classification heads.
//! 2. Dense, MoE, and `BitNet` (`b1.58` `TQ1_0`/`TQ2_0` + `sub_norm`) architecture adapters
//!    (`phi3`, `phimoe`, `granite`, `granite-moe`, `olmo2`, `olmoe`, `smollm3`, `exaone4`,
//!    `glm4`, `glm4_moe`, `cohere2`, `ernie4-5`, `minimax-m2`, `kimi-k3`, `hunyuan-moe`,
//!    `mistral3`, `mistral4`, `bitnet`, `dots1`, `seed-oss`, `plamo2`).
//! 3. `RecurrentLayerState` trait (`step_token`, `step_chunk`, `snapshot_bytes`, `restore_bytes`,
//!    `reset`, `state_bytes`) for `KdaRecurrentState` (`qwen3next` / `qwen35` / `kimi-linear`),
//!    `Mamba2SsdState` (`mamba2` / `jamba` / `falcon-h1` / `granite-hybrid` / `nemotron-h`), and
//!    `Rwkv7State` (`rwkv6` / `rwkv7` / `lfm2`).
#![cfg(test)]

use std::collections::HashMap;

use flm_common::{ArchId, AttentionKind, ExpertLayout, MlpKind, MlpSpec, Result};
use flm_model::{
    arch::{
        ARCH_ID_BERT, ARCH_ID_BITNET, ARCH_ID_COHERE2, ARCH_ID_COHERE2_MOE, ARCH_ID_DOTS1,
        ARCH_ID_ERNIE4_5, ARCH_ID_ERNIE4_5_MOE, ARCH_ID_EUROBERT, ARCH_ID_EXAONE_MOE,
        ARCH_ID_EXAONE4, ARCH_ID_FALCON_H1, ARCH_ID_GEMMA_EMBEDDING, ARCH_ID_GLM4,
        ARCH_ID_GLM4_MOE, ARCH_ID_GRANITE, ARCH_ID_GRANITE_HYBRID, ARCH_ID_GRANITE_MOE,
        ARCH_ID_HUNYUAN_MOE, ARCH_ID_JAMBA, ARCH_ID_JINA_BERT_V2, ARCH_ID_JINA_BERT_V3,
        ARCH_ID_KIMI_K3, ARCH_ID_KIMI_LINEAR, ARCH_ID_LFM2, ARCH_ID_LFM2_MOE, ARCH_ID_LLAMA_EMBED,
        ARCH_ID_MAMBA2, ARCH_ID_MINIMAX_M2, ARCH_ID_MISTRAL3, ARCH_ID_MISTRAL4,
        ARCH_ID_MODERN_BERT, ARCH_ID_NEMOTRON_H, ARCH_ID_NEO_BERT, ARCH_ID_NOMIC_BERT,
        ARCH_ID_NOMIC_BERT_MOE, ARCH_ID_OLMO2, ARCH_ID_OLMOE, ARCH_ID_PHI3, ARCH_ID_PHIMOE,
        ARCH_ID_PLAMO2, ARCH_ID_QWEN3_NEXT, ARCH_ID_RWKV6, ARCH_ID_RWKV7, ARCH_ID_SEED_OSS,
        ARCH_ID_SMOLLM3, ARCH_ID_T5_ENCODER, ArchRegistry, BITNET_NAMER, BitNetTernaryScheme,
        ENCODER_NAMER, TensorNamer, TensorRole, WeightPart, cohere2_logit_scale,
        extract_encoder_metadata, extract_granite_scaling, smollm3_is_nope_layer,
    },
    modules::{
        AttentionMaskMode, KdaRecurrentState, Mamba2SsdState, PoolingMode, RecurrentLayerState,
        Rwkv7State, SequenceClassifierHead, pool_and_normalize,
    },
};
use flm_quant::QK_K;
use serde_json::json;

fn verify_encoder_case(
    expected_id: ArchId,
    explicit_name: &str,
    cfg: &serde_json::Value,
    expected_labels: usize,
) -> Result<()> {
    let resolved = ArchRegistry::resolve(None, cfg)
        .unwrap_or_else(|e| panic!("auto-resolve failed for {expected_id}: {e}"));
    assert_eq!(resolved.id(), expected_id);

    let by_name = ArchRegistry::resolve(Some(explicit_name), cfg)
        .unwrap_or_else(|e| panic!("explicit resolve failed for {explicit_name}: {e}"));
    assert_eq!(by_name.id(), expected_id);

    let spec = resolved
        .spec(cfg)
        .unwrap_or_else(|e| panic!("spec failed for {expected_id}: {e}"));
    assert_eq!(spec.dims.hidden_size, 64);
    assert_eq!(spec.dims.num_hidden_layers, 2);

    let meta = extract_encoder_metadata(expected_id, cfg)
        .unwrap_or_else(|e| panic!("extract_encoder_metadata failed for {expected_id}: {e}"));
    assert!(!meta.causal, "encoder {expected_id} must be non-causal");
    assert_eq!(meta.mask_mode, AttentionMaskMode::Bidirectional);
    assert_eq!(meta.num_labels, expected_labels);

    let model = ArchRegistry::build_encoder_for_config(None, cfg)
        .unwrap_or_else(|e| panic!("build_encoder_for_config failed for {expected_id}: {e}"));
    assert!(!model.config.mask_mode.is_causal());
    assert_eq!(model.config.mask_mode, AttentionMaskMode::Bidirectional);

    let emb = model.encode_pooled(&[1, 5, 9, 12], None, None, None)?;
    assert_eq!(emb.len(), 64);
    let norm_sq: f32 = emb.iter().map(|v| v * v).sum();
    assert!(
        (norm_sq - 1.0).abs() < 1e-4,
        "pooled embedding for {expected_id} must be L2-normalized, got norm^2={norm_sq}"
    );

    if expected_labels > 0 {
        let score = model.score_sequence(&[1, 5, 9, 12], None)?;
        assert!(score.is_finite());
    }
    Ok(())
}

#[test]
fn test_encoder_and_reranker_arch_adapters_resolve_and_extract_metadata() -> Result<()> {
    let cases = [
        (
            ARCH_ID_BERT,
            "bert",
            json!({
                "architectures": ["BertForSequenceClassification"],
                "model_type": "bert",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512,
                "max_position_embeddings": 256,
                "num_labels": 1
            }),
            1usize,
        ),
        (
            ARCH_ID_MODERN_BERT,
            "modern-bert",
            json!({
                "architectures": ["ModernBertModel"],
                "model_type": "modernbert",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512,
                "max_position_embeddings": 1024
            }),
            0usize,
        ),
        (
            ARCH_ID_NOMIC_BERT,
            "nomic-bert",
            json!({
                "architectures": ["NomicBertModel"],
                "model_type": "nomic_bert",
                "n_embd": 64,
                "n_layer": 2,
                "n_head": 4,
                "n_inner": 128,
                "vocab_size": 512,
                "n_positions": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_NOMIC_BERT_MOE,
            "nomic-bert-moe",
            json!({
                "architectures": ["NomicBertMoeModel"],
                "model_type": "nomic-bert-moe",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512,
                "num_experts": 4,
                "moe_top_k": 2
            }),
            0usize,
        ),
        (
            ARCH_ID_JINA_BERT_V2,
            "jina-bert-v2",
            json!({
                "architectures": ["JinaBertForSequenceClassification"],
                "model_type": "jina-bert-v2",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512,
                "num_labels": 2
            }),
            2usize,
        ),
        (
            ARCH_ID_JINA_BERT_V3,
            "jina-bert-v3",
            json!({
                "architectures": ["XLMRobertaLoRA"],
                "model_type": "jina-bert-v3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_EUROBERT,
            "eurobert",
            json!({
                "architectures": ["EuroBertModel"],
                "model_type": "eurobert",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_NEO_BERT,
            "neo-bert",
            json!({
                "architectures": ["NeoBERT"],
                "model_type": "neobert",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_GEMMA_EMBEDDING,
            "gemma-embedding",
            json!({
                "architectures": ["GemmaEmbeddingModel"],
                "model_type": "gemma_embedding",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_LLAMA_EMBED,
            "llama-embed",
            json!({
                "architectures": ["LlamaBidirectionalModel"],
                "model_type": "llama-embed",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
        (
            ARCH_ID_T5_ENCODER,
            "t5encoder",
            json!({
                "architectures": ["T5EncoderModel"],
                "model_type": "t5encoder",
                "d_model": 64,
                "num_layers": 2,
                "num_heads": 4,
                "d_ff": 128,
                "vocab_size": 512
            }),
            0usize,
        ),
    ];

    for (expected_id, explicit_name, cfg, expected_labels) in &cases {
        verify_encoder_case(*expected_id, explicit_name, cfg, *expected_labels)?;
    }

    // Verify EncoderNamer maps classifier.weight, classifier.bias, and pooler.dense
    assert_eq!(
        ENCODER_NAMER
            .name(TensorRole::ClassifierHead, WeightPart::Weight)
            .map(|n| n.0),
        Some("classifier.weight".to_owned())
    );
    assert_eq!(
        ENCODER_NAMER
            .name(TensorRole::ClassifierHead, WeightPart::Biases)
            .map(|n| n.0),
        Some("classifier.bias".to_owned())
    );
    assert_eq!(
        ENCODER_NAMER
            .name(TensorRole::PoolerDense, WeightPart::Weight)
            .map(|n| n.0),
        Some("pooler.dense.weight".to_owned())
    );

    Ok(())
}

#[test]
fn test_bidirectional_attention_pooling_modes_and_classifier_head() -> Result<()> {
    let encoder_cfg = json!({
        "architectures": ["ModernBertForSequenceClassification"],
        "model_type": "modernbert",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "vocab_size": 128,
        "max_position_embeddings": 64,
        "num_labels": 2
    });
    let bi_model = ArchRegistry::build_encoder_for_config(None, &encoder_cfg)
        .expect("build bidirectional encoder model");
    let causal_model = bi_model.clone().with_mask_mode(AttentionMaskMode::Causal);

    // Under bidirectional mask, changing token at index 3 must affect hidden state at index 0 (CLS).
    let h_bi_a = bi_model.forward_hidden(&[2, 10, 20, 30], None)?;
    let h_bi_b = bi_model.forward_hidden(&[2, 10, 20, 99], None)?;
    let cls_diff_bi: f32 = h_bi_a[0..32]
        .iter()
        .zip(&h_bi_b[0..32])
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        cls_diff_bi > 1e-4,
        "bidirectional encoder CLS token must attend to future tokens (diff={cls_diff_bi})"
    );

    // Under causal mask, changing token at index 3 must NOT affect hidden state at index 0.
    let h_causal_a = causal_model.forward_hidden(&[2, 10, 20, 30], None)?;
    let h_causal_b = causal_model.forward_hidden(&[2, 10, 20, 99], None)?;
    let cls_diff_causal: f32 = h_causal_a[0..32]
        .iter()
        .zip(&h_causal_b[0..32])
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        cls_diff_causal < 1e-6,
        "causal encoder token 0 must not depend on token 3 (diff={cls_diff_causal})"
    );

    // Verify PoolingMode::{Cls, Mean, Last} and L2 normalization via pool_and_normalize
    let hidden = vec![
        3.0_f32, 0.0, 0.0, 0.0, // token 0
        0.0_f32, 4.0, 0.0, 0.0, // token 1
        0.0_f32, 0.0, 5.0, 0.0, // token 2
    ];
    let cls_norm = pool_and_normalize(&hidden, 3, 4, None, PoolingMode::Cls, true)?;
    assert_eq!(cls_norm, vec![1.0, 0.0, 0.0, 0.0]);

    let last_norm = pool_and_normalize(&hidden, 3, 4, None, PoolingMode::Last, true)?;
    assert_eq!(last_norm, vec![0.0, 0.0, 1.0, 0.0]);

    let mean_raw = pool_and_normalize(&hidden, 3, 4, None, PoolingMode::Mean, false)?;
    assert!((mean_raw[0] - 1.0).abs() < 1e-6);
    assert!((mean_raw[1] - 4.0 / 3.0).abs() < 1e-6);
    assert!((mean_raw[2] - 5.0 / 3.0).abs() < 1e-6);

    // Verify SequenceClassifierHead (classifier.weight, classifier.bias) and from_named_tensors
    let mut tensor_map = HashMap::new();
    tensor_map.insert(
        "classifier.weight".to_owned(),
        vec![0.5_f32, -0.5, 1.0, 2.0, -1.0, 0.25, 0.0, 0.5],
    );
    tensor_map.insert("classifier.bias".to_owned(), vec![0.1_f32, -0.2]);
    let head = SequenceClassifierHead::from_named_tensors(4, 2, &tensor_map)?
        .expect("resolve classifier.weight and classifier.bias");
    let logits = head.forward(&[2.0, 1.0, -1.0, 0.5])?;
    assert_eq!(logits.len(), 2);
    // label 0: 0.5*2 + (-0.5)*1 + 1.0*(-1) + 2.0*0.5 + 0.1 = 0.6
    assert!((logits[0] - 0.6).abs() < 1e-6);
    // label 1: -1.0*2 + 0.25*1 + 0.0*(-1) + 0.5*0.5 - 0.2 = -1.7
    assert!((logits[1] - (-1.7)).abs() < 1e-6);
    let relevance = head.score_relevance(&[2.0, 1.0, -1.0, 0.5])?;
    assert!((relevance - (-2.3)).abs() < 1e-6);

    Ok(())
}

fn verify_family_spec(
    expected_id: ArchId,
    explicit_tag: &str,
    cfg: &serde_json::Value,
    expected_mlp_kind: MlpKind,
) {
    let adapter = ArchRegistry::resolve(None, cfg)
        .unwrap_or_else(|e| panic!("auto-resolve failed for {expected_id}: {e}"));
    assert_eq!(adapter.id(), expected_id);

    let by_tag = ArchRegistry::resolve(Some(explicit_tag), cfg)
        .unwrap_or_else(|e| panic!("explicit resolve failed for {explicit_tag}: {e}"));
    assert_eq!(by_tag.id(), expected_id);

    let spec = adapter
        .spec(cfg)
        .unwrap_or_else(|e| panic!("spec failed for {expected_id}: {e}"));
    assert_eq!(spec.dims.hidden_size, 128);
    assert_eq!(spec.layers[0].mlp, expected_mlp_kind);

    if expected_id == ARCH_ID_MINIMAX_M2 || expected_id == ARCH_ID_PHIMOE {
        match &spec.mlp_cfgs[0] {
            MlpSpec::Moe(moe) => assert_eq!(moe.layout, ExpertLayout::PerExpert),
            other @ MlpSpec::Dense(_) => {
                panic!("expected MoeSpec for {expected_id}, got {other:?}")
            }
        }
    }
}

#[test]
fn test_dense_and_moe_architecture_families_resolve_and_build_specs_part1() {
    let families = [
        (
            ARCH_ID_PHI3,
            "phi3",
            json!({
                "architectures": ["Phi3ForCausalLM"],
                "model_type": "phi3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_PHIMOE,
            "phimoe",
            json!({
                "architectures": ["PhimoeForCausalLM"],
                "model_type": "phimoe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_GRANITE,
            "granite",
            json!({
                "architectures": ["GraniteForCausalLM"],
                "model_type": "granite",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "embedding_multiplier": 12.0,
                "residual_multiplier": 0.22,
                "attention_multiplier": 0.007_812_5,
                "logits_scaling": 16.0
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_GRANITE_MOE,
            "granite-moe",
            json!({
                "architectures": ["GraniteMoeForCausalLM"],
                "model_type": "granitemoe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_OLMO2,
            "olmo2",
            json!({
                "architectures": ["Olmo2ForCausalLM"],
                "model_type": "olmo2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_OLMOE,
            "olmoe",
            json!({
                "architectures": ["OlmoeForCausalLM"],
                "model_type": "olmoe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_SMOLLM3,
            "smollm3",
            json!({
                "architectures": ["SmolLM3ForCausalLM"],
                "model_type": "smollm3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "no_rope_layer_interval": 2
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_EXAONE4,
            "exaone4",
            json!({
                "architectures": ["Exaone4ForCausalLM"],
                "model_type": "exaone4",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_EXAONE_MOE,
            "exaone-moe",
            json!({
                "architectures": ["ExaoneMoeForCausalLM"],
                "model_type": "exaone_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_experts": 8
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_GLM4,
            "glm4",
            json!({
                "architectures": ["Glm4ForCausalLM"],
                "model_type": "glm4",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_GLM4_MOE,
            "glm4-moe",
            json!({
                "architectures": ["Glm4MoeForCausalLM"],
                "model_type": "glm4_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "max_position_embeddings": 4096,
                "num_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
    ];

    for (expected_id, explicit_tag, cfg, expected_mlp_kind) in &families {
        verify_family_spec(*expected_id, explicit_tag, cfg, *expected_mlp_kind);
    }
}

#[test]
fn test_dense_and_moe_architecture_families_resolve_and_build_specs_part2() {
    let families = [
        (
            ARCH_ID_COHERE2,
            "cohere2",
            json!({
                "architectures": ["Cohere2ForCausalLM"],
                "model_type": "cohere2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "logit_scale": 0.0625
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_COHERE2_MOE,
            "cohere2moe",
            json!({
                "architectures": ["Cohere2MoeForCausalLM"],
                "model_type": "cohere2_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_experts": 8
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_ERNIE4_5,
            "ernie4-5",
            json!({
                "architectures": ["Ernie4_5ForCausalLM"],
                "model_type": "ernie4_5",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_ERNIE4_5_MOE,
            "ernie4-5-moe",
            json!({
                "architectures": ["Ernie4_5_MoeForCausalLM"],
                "model_type": "ernie4_5_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_experts": 8
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_MINIMAX_M2,
            "minimax-m2",
            json!({
                "architectures": ["MiniMaxM2ForCausalLM"],
                "model_type": "minimax_m2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_KIMI_K3,
            "kimi-k3",
            json!({
                "architectures": ["KimiK3ForCausalLM"],
                "model_type": "kimi_k3",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_HUNYUAN_MOE,
            "hunyuan-moe",
            json!({
                "architectures": ["HunYuanMoEV1ForCausalLM"],
                "model_type": "hunyuan_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "num_experts": 8,
                "moe_k": 2
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_MISTRAL3,
            "mistral3",
            json!({
                "architectures": ["Mistral3ForConditionalGeneration"],
                "model_type": "mistral3",
                "text_config": {
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "vocab_size": 1024
                }
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_MISTRAL4,
            "mistral4",
            json!({
                "architectures": ["Mistral4ForCausalLM"],
                "model_type": "mistral4",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_DOTS1,
            "dots1",
            json!({
                "architectures": ["Dots1ForCausalLM"],
                "model_type": "dots1",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024,
                "n_routed_experts": 8
            }),
            MlpKind::Moe,
        ),
        (
            ARCH_ID_SEED_OSS,
            "seed-oss",
            json!({
                "architectures": ["SeedOssForCausalLM"],
                "model_type": "seed_oss",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
        (
            ARCH_ID_PLAMO2,
            "plamo2",
            json!({
                "architectures": ["Plamo2ForCausalLM"],
                "model_type": "plamo2",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 1024
            }),
            MlpKind::Dense,
        ),
    ];

    for (expected_id, explicit_tag, cfg, expected_mlp_kind) in &families {
        verify_family_spec(*expected_id, explicit_tag, cfg, *expected_mlp_kind);
    }

    // Verify Granite multipliers, Cohere2 logit_scale, and SmolLM3 periodic NoPE helper functions
    let granite_cfg = json!({
        "embedding_multiplier": 12.0,
        "residual_multiplier": 0.22,
        "attention_multiplier": 0.007_812_5,
        "logits_scaling": 16.0
    });
    let g_scale = extract_granite_scaling(&granite_cfg);
    assert!((g_scale.embedding_multiplier - 12.0).abs() < 1e-6);
    assert!((g_scale.logits_scaling - 16.0).abs() < 1e-6);

    let cohere_cfg = json!({ "logit_scale": 0.0625 });
    assert!((cohere2_logit_scale(&cohere_cfg) - 0.0625).abs() < 1e-6);

    let smol_cfg = json!({ "no_rope_layer_interval": 4 });
    assert!(!smollm3_is_nope_layer(&smol_cfg, 2));
    assert!(smollm3_is_nope_layer(&smol_cfg, 3));
}

#[test]
fn test_bitnet_ternary_tq1_0_tq2_0_and_sub_norm_scaling() -> Result<()> {
    let bitnet_cfg = json!({
        "architectures": ["BitnetForCausalLM"],
        "model_type": "bitnet",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5
    });

    let adapter = ArchRegistry::resolve(None, &bitnet_cfg).expect("resolve bitnet");
    assert_eq!(adapter.id(), ARCH_ID_BITNET);
    assert_eq!(
        BITNET_NAMER
            .name(TensorRole::BitNetAttnSubNorm(0), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.0.self_attn.attn_sub_norm.weight".to_owned())
    );
    assert_eq!(
        BITNET_NAMER
            .name(TensorRole::BitNetFfnSubNorm(1), WeightPart::Weight)
            .map(|n| n.0),
        Some("model.layers.1.mlp.ffn_sub_norm.weight".to_owned())
    );

    // Construct a 2-row x 256-col ternary matrix in both TQ1_0 and TQ2_0
    let mut weight_rows = vec![0.0_f32; 2 * QK_K];
    for c in 0..QK_K {
        weight_rows[c] = if c % 3 == 0 {
            1.0
        } else if c % 3 == 1 {
            -1.0
        } else {
            0.0
        };
        weight_rows[QK_K + c] = if c % 2 == 0 { 1.0 } else { -1.0 };
    }

    for scheme in [BitNetTernaryScheme::Tq1_0, BitNetTernaryScheme::Tq2_0] {
        let linear = ArchRegistry::build_bitnet_linear_for_config(
            &bitnet_cfg,
            QK_K,
            2,
            &weight_rows,
            vec![2.0_f32; QK_K],
            scheme,
        )
        .expect("build BitNetLinear with sub_norm");

        let x: Vec<f32> = (0..QK_K)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut y = vec![0.0_f32; 2];
        linear.forward(&x, &mut y)?;
        assert!(y[0].is_finite() && y[1].is_finite());
        assert!(
            y[1] > 400.0,
            "expected large positive response for aligned ternary row under {scheme:?}, got {}",
            y[1]
        );

        let mut y_batch = vec![0.0_f32; 2];
        linear.forward_batch(&x, 1, &mut y_batch)?;
        assert_eq!(y, y_batch);
    }

    Ok(())
}

#[test]
fn test_recurrent_and_hybrid_adapters_resolve_and_build_specs() {
    let recurrent_configs = [
        (
            ARCH_ID_QWEN3_NEXT,
            "qwen3next",
            "kda",
            json!({
                "architectures": ["Qwen3NextForCausalLM"],
                "model_type": "qwen3_next",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_KIMI_LINEAR,
            "kimi-linear",
            "kda",
            json!({
                "architectures": ["KimiLinearForCausalLM"],
                "model_type": "kimi_linear",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_MAMBA2,
            "mamba2",
            "mamba2_ssd",
            json!({
                "architectures": ["Mamba2ForCausalLM"],
                "model_type": "mamba2",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_JAMBA,
            "jamba",
            "mamba2_ssd",
            json!({
                "architectures": ["JambaForCausalLM"],
                "model_type": "jamba",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512,
                "num_experts": 4
            }),
        ),
        (
            ARCH_ID_FALCON_H1,
            "falcon-h1",
            "mamba2_ssd",
            json!({
                "architectures": ["FalconH1ForCausalLM"],
                "model_type": "falcon_h1",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_GRANITE_HYBRID,
            "granite-hybrid",
            "mamba2_ssd",
            json!({
                "architectures": ["GraniteMoeHybridForCausalLM"],
                "model_type": "granitemoehybrid",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_NEMOTRON_H,
            "nemotron-h",
            "mamba2_ssd",
            json!({
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512,
                "max_position_embeddings": 4096
            }),
        ),
        (
            ARCH_ID_RWKV6,
            "rwkv6",
            "rwkv7",
            json!({
                "architectures": ["Rwkv6ForCausalLM"],
                "model_type": "rwkv6",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_RWKV7,
            "rwkv7",
            "rwkv7",
            json!({
                "architectures": ["Rwkv7ForCausalLM"],
                "model_type": "rwkv7",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_LFM2,
            "lfm2",
            "rwkv7",
            json!({
                "architectures": ["Lfm2ForCausalLM"],
                "model_type": "lfm2",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512
            }),
        ),
        (
            ARCH_ID_LFM2_MOE,
            "lfm2-moe",
            "rwkv7",
            json!({
                "architectures": ["Lfm2MoeForCausalLM"],
                "model_type": "lfm2_moe",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "vocab_size": 512,
                "max_position_embeddings": 4096,
                "num_experts": 4,
                "num_experts_per_tok": 2
            }),
        ),
    ];

    for (expected_id, explicit_tag, expected_family, cfg) in recurrent_configs {
        let adapter = ArchRegistry::resolve(None, &cfg)
            .unwrap_or_else(|e| panic!("auto-resolve failed for {expected_id}: {e}"));
        assert_eq!(adapter.id(), expected_id);

        let by_tag = ArchRegistry::resolve(Some(explicit_tag), &cfg)
            .unwrap_or_else(|e| panic!("explicit resolve failed for {explicit_tag}: {e}"));
        assert_eq!(by_tag.id(), expected_id);

        let spec = adapter
            .spec(&cfg)
            .unwrap_or_else(|e| panic!("spec failed for {expected_id}: {e}"));
        if expected_id == ARCH_ID_MAMBA2 {
            assert_eq!(spec.layers[0].attention, AttentionKind::Mamba2);
        } else if expected_id == ARCH_ID_RWKV6 || expected_id == ARCH_ID_RWKV7 {
            assert_eq!(spec.layers[0].attention, AttentionKind::Rwkv7);
        }

        let state =
            ArchRegistry::build_recurrent_state_for_config(None, &cfg).unwrap_or_else(|e| {
                panic!("build_recurrent_state_for_config failed for {expected_id}: {e}")
            });
        assert_eq!(state.family_name(), expected_family);
        assert!(state.state_bytes() > 0);
        assert_eq!(state.bytes(), state.state_bytes());
    }
}

#[test]
fn test_recurrent_layer_state_trait_token_chunk_and_snapshot_parity() -> Result<()> {
    // Verify step_token == step_chunk and snapshot/restore/reset determinism for all 3 state types:
    // 1. KdaRecurrentState
    // 2. Mamba2SsdState
    // 3. Rwkv7State
    let num_heads = 2;
    let head_dim = 4;
    let d_inner = num_heads * head_dim; // 8
    let seq_len = 3;

    let mut states_a: Vec<Box<dyn RecurrentLayerState>> = vec![
        Box::new(KdaRecurrentState::with_dim(num_heads, head_dim)),
        Box::new(Mamba2SsdState::with_conv_kernel(num_heads, head_dim, 4, 3)),
        Box::new(Rwkv7State::new(num_heads, head_dim)),
    ];
    let mut states_b: Vec<Box<dyn RecurrentLayerState>> = vec![
        Box::new(KdaRecurrentState::with_dim(num_heads, head_dim)),
        Box::new(Mamba2SsdState::with_conv_kernel(num_heads, head_dim, 4, 3)),
        Box::new(Rwkv7State::new(num_heads, head_dim)),
    ];

    let x_seq: Vec<f32> = (0..seq_len * d_inner)
        .map(|i| {
            let i_u8 = match u8::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(i_u8) * 0.19).sin() + 0.25
        })
        .collect();

    for (state_tok, state_chunk) in states_a.iter_mut().zip(states_b.iter_mut()) {
        assert!(state_tok.state_bytes() > 0);
        let mut out_tok = vec![0.0_f32; seq_len * d_inner];
        let mut snap_after_t0 = Vec::new();

        for t in 0..seq_len {
            let v_off = t * d_inner;
            state_tok.step_token(
                &x_seq[v_off..v_off + d_inner],
                &mut out_tok[v_off..v_off + d_inner],
            )?;
            if t == 0 {
                snap_after_t0 = state_tok.snapshot_bytes();
            }
        }

        let mut out_chunk = vec![0.0_f32; seq_len * d_inner];
        state_chunk.step_chunk(&x_seq, seq_len, &mut out_chunk)?;

        for (a, b) in out_tok.iter().zip(&out_chunk) {
            assert!(
                (a - b).abs() < 1e-6,
                "step_token vs step_chunk mismatch for {}: {a} != {b}",
                state_tok.family_name()
            );
        }
        assert_eq!(state_tok.snapshot_bytes(), state_chunk.snapshot_bytes());

        // Restore snapshot taken after t=0 and replay t=1..seq_len via advance_batch
        let final_snapshot = state_tok.snapshot();
        state_tok.restore(&snap_after_t0)?;
        let mut replay_out = vec![0.0_f32; (seq_len - 1) * d_inner];
        state_tok.advance_batch(&x_seq[d_inner..], seq_len - 1, &mut replay_out)?;
        for (a, b) in replay_out.iter().zip(&out_tok[d_inner..]) {
            assert!(
                (a - b).abs() < 1e-6,
                "snapshot restore replay mismatch for {}: {a} != {b}",
                state_tok.family_name()
            );
        }
        assert_eq!(state_tok.snapshot(), final_snapshot);

        // Reset zeroes all state bytes
        state_tok.reset();
        assert!(state_tok.snapshot_bytes().iter().all(|&b| b == 0));
    }

    Ok(())
}
