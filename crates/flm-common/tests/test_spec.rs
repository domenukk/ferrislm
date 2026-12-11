// verification-level: V5
//! Comprehensive unit and integration tests for canonical model spec types in `flm-common`.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{
    AttentionKind, DType, ExpertCount, HeadCount, LayerIdx, LayerPlan, MlpKind, QuantConfig,
    WindowSize,
    spec::{
        ARCH_BAILING, ARCH_DEEPSEEK_V3, ARCH_GEMMA, ARCH_GEMMA2, ARCH_LLAMA, ARCH_MIXTRAL,
        ARCH_PHI, ARCH_QWEN2, ARCH_QWEN3, ARCH_QWEN3_MOE, ARCH_QWEN35_MOE, ARCH_QWEN36_35B,
        ActKind, ArchId, ArchQuirks, AttentionSpec, BundleView, CfgIdx, DEFAULT_HIDDEN_CLIP,
        DenseMlpSpec, Dims, ExpertLayout, FIELD_HIDDEN_SIZE, GqaSpec, KdaSpec, MlaSpec, MlpSpec,
        ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, RawConfig, ResidencyPolicy,
        RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec,
        SigmoidTopKSpec, SoftmaxTopKSpec, StreamOptions, WeightPart,
    },
};

#[test]
fn test_arch_id_constants_and_serde() {
    let bailing = ArchId::BAILING;
    assert_eq!(bailing.as_str(), ARCH_BAILING);
    assert_eq!(bailing.to_string(), ARCH_BAILING);

    assert_eq!(ArchId::from_known_str(ARCH_BAILING), Some(ArchId::BAILING));
    assert_eq!(ArchId::from_known_str(ARCH_LLAMA), Some(ArchId::LLAMA));
    assert_eq!(ArchId::from_known_str(ARCH_QWEN2), Some(ArchId::QWEN2));
    assert_eq!(ArchId::from_known_str(ARCH_QWEN3), Some(ArchId::QWEN3));
    assert_eq!(
        ArchId::from_known_str(ARCH_QWEN35_MOE),
        Some(ArchId::QWEN35_MOE)
    );
    assert_eq!(
        ArchId::from_known_str(ARCH_QWEN36_35B),
        Some(ArchId::QWEN36_35B)
    );
    assert_eq!(
        ArchId::from_known_str(ARCH_QWEN3_MOE),
        Some(ArchId::QWEN3_MOE)
    );
    assert_eq!(ArchId::from_known_str(ARCH_MIXTRAL), Some(ArchId::MIXTRAL));
    assert_eq!(
        ArchId::from_known_str(ARCH_DEEPSEEK_V3),
        Some(ArchId::DEEPSEEK_V3)
    );
    assert_eq!(ArchId::from_known_str(ARCH_GEMMA), Some(ArchId::GEMMA));
    assert_eq!(ArchId::from_known_str(ARCH_GEMMA2), Some(ArchId::GEMMA2));
    assert_eq!(ArchId::from_known_str(ARCH_PHI), Some(ArchId::PHI));
    assert_eq!(ArchId::from_known_str("unknown_arch"), None);

    // Serde round-trip
    let json = serde_json::to_string(&bailing).expect("serialize arch_id");
    assert_eq!(json, format!("\"{ARCH_BAILING}\""));
    let deserialized: ArchId = serde_json::from_str(&json).expect("deserialize arch_id");
    assert_eq!(bailing, deserialized);

    // Reject unknown architecture on deserialize without memory leaks
    let unknown_json = "\"unknown_architecture_xyz\"";
    let err: Result<ArchId, _> = serde_json::from_str(unknown_json);
    assert!(err.is_err());

    // Reject oversized arch_id string (> MAX_ARCH_ID_LEN) without unbounded allocation
    let oversized = format!("\"{}\"", "a".repeat(128));
    let err: Result<ArchId, _> = serde_json::from_str(&oversized);
    assert!(err.is_err());
}

#[test]
fn test_cfg_idx_methods_and_conversions() {
    let idx = CfgIdx::new(5);
    assert_eq!(idx.get(), 5);
    assert_eq!(idx.0, 5);
    assert_eq!(idx.to_string(), "5");
    assert_eq!(usize::from(idx), 5);
    assert_eq!(u16::from(idx), 5);
    assert_eq!(CfgIdx::from(5u16), idx);

    let json = serde_json::to_string(&idx).expect("serialize CfgIdx");
    assert_eq!(json, "5");
    let back: CfgIdx = serde_json::from_str(&json).expect("deserialize CfgIdx");
    assert_eq!(idx, back);
}

#[test]
fn test_dims_equality_and_serde() {
    let dims = Dims {
        hidden_size: 1536,
        vocab_size: 157_184,
        num_hidden_layers: 24,
        max_position_embeddings: 8192,
        tie_word_embeddings: false,
    };
    let json = serde_json::to_string(&dims).expect("serialize Dims");
    let back: Dims = serde_json::from_str(&json).expect("deserialize Dims");
    assert_eq!(dims, back);
}

#[test]
fn test_attention_spec_variants_and_serde() {
    let gqa = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(32),
        kv_heads: HeadCount::new(8),
        head_dim: 128,
        qkv_bias: false,
        qk_norm: Some(NormKind::RmsNorm),
        sliding_window: Some(WindowSize::new(4096)),
        logit_softcap: Some(50.0),
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });

    let mla = AttentionSpec::Mla(MlaSpec {
        q_lora_rank: 256,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        num_heads: HeadCount::new(16),
    });

    let kda = AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount::new(16),
        head_dim: 128,
        conv_kernel_size: 4,
        conv_dim: 2048,
    });

    for spec in &[gqa, mla, kda] {
        let json = serde_json::to_string(spec).expect("serialize attention spec");
        let back: AttentionSpec = serde_json::from_str(&json).expect("deserialize attention spec");
        assert_eq!(*spec, back);
    }
}

#[test]
fn test_mlp_and_routing_spec_variants() {
    let dense = MlpSpec::Dense(DenseMlpSpec {
        intermediate: 4608,
        act: ActKind::Silu,
    });

    let moe = MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(128),
        top_k: ExpertCount::new(8),
        shared: Some(SharedExpertSpec {
            intermediate: 512,
            gated: false,
        }),
        intermediate: 512,
        act: ActKind::Swiglu,
        routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group: 8,
            topk_group: 4,
            expert_bias: true,
            scaling: 2.5,
            norm_topk: true,
        })),
        layout: ExpertLayout::Stacked,
    });

    let moe_softmax = MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(8),
        top_k: ExpertCount::new(2),
        shared: None,
        intermediate: 14336,
        act: ActKind::Swiglu,
        routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
        layout: ExpertLayout::PerExpert,
    });

    let moe_sigmoid = MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(8),
        top_k: ExpertCount::new(2),
        shared: None,
        intermediate: 14336,
        act: ActKind::Swiglu,
        routing: RoutingSpec::SigmoidTopK(Box::new(SigmoidTopKSpec { norm_topk: true })),
        layout: ExpertLayout::PerExpert,
    });

    for mlp in &[dense, moe, moe_softmax, moe_sigmoid] {
        let json = serde_json::to_string(mlp).expect("serialize mlp spec");
        let back: MlpSpec = serde_json::from_str(&json).expect("deserialize mlp spec");
        assert_eq!(*mlp, back);
    }
}

#[test]
fn test_rope_and_norm_spec_variants() {
    let rope_interleaved = RopeSpec {
        theta: 6_000_000.0,
        style: RopeStyle::Interleaved,
        partial_rotary_factor: 0.5,
        scaling: RopeScaling::None,
    };

    let rope_neox_llama3 = RopeSpec {
        theta: 500_000.0,
        style: RopeStyle::Neox,
        partial_rotary_factor: 1.0,
        scaling: RopeScaling::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        },
    };

    let norm_rms = NormSpec {
        eps: 1e-6,
        kind: NormKind::RmsNorm,
    };
    let norm_gemma = NormSpec {
        eps: 1e-6,
        kind: NormKind::GemmaRmsNorm,
    };
    let norm_layer = NormSpec {
        eps: 1e-5,
        kind: NormKind::LayerNorm,
    };

    let json_rope = serde_json::to_string(&rope_interleaved).expect("serialize rope");
    let back_rope: RopeSpec = serde_json::from_str(&json_rope).expect("deserialize rope");
    assert_eq!(rope_interleaved, back_rope);

    let json_llama3 = serde_json::to_string(&rope_neox_llama3).expect("serialize llama3 rope");
    let back_llama3: RopeSpec =
        serde_json::from_str(&json_llama3).expect("deserialize llama3 rope");
    assert_eq!(rope_neox_llama3, back_llama3);

    for n in &[norm_rms, norm_gemma, norm_layer] {
        let json_norm = serde_json::to_string(n).expect("serialize norm");
        let back_norm: NormSpec = serde_json::from_str(&json_norm).expect("deserialize norm");
        assert_eq!(*n, back_norm);
    }
}

#[test]
fn test_quant_scheme_and_residency_policy() {
    let q_affine = QuantScheme::Affine4Bit { group_size: 64 };
    let q_plain = QuantScheme::Plain { dtype: DType::BF16 };
    let q_gptq = QuantScheme::Gptq4 {
        group_size: 128,
        act_order: true,
    };
    let q_awq = QuantScheme::Awq4 { group_size: 128 };

    let quant_cfg = QuantConfig {
        group_size: 64,
        bits: 4,
        mode: "affine".to_owned(),
    };
    assert_eq!(QuantScheme::from(quant_cfg), q_affine);

    for q in &[&q_affine, &q_plain, &q_gptq, &q_awq] {
        let json = serde_json::to_string(q).expect("serialize quant scheme");
        let back: QuantScheme = serde_json::from_str(&json).expect("deserialize quant scheme");
        assert_eq!(**q, back);
    }

    // Test QuantScheme::parts
    assert_eq!(
        q_affine.parts(),
        &[WeightPart::Weight, WeightPart::Scales, WeightPart::Biases]
    );
    assert_eq!(q_plain.parts(), &[WeightPart::Weight]);
    assert_eq!(
        q_gptq.parts(),
        &[
            WeightPart::Weight,
            WeightPart::Scales,
            WeightPart::Biases,
            WeightPart::GIdx
        ]
    );
    assert_eq!(
        q_awq.parts(),
        &[WeightPart::Weight, WeightPart::Scales, WeightPart::Biases]
    );

    // Test QuantScheme::row_bytes
    // For in_features = 1536, group_size = 64: weights = 768, groups = 24, scales = 48, biases = 48 -> 864
    assert_eq!(q_affine.row_bytes(1536), 864);
    assert_eq!(q_plain.row_bytes(1536), 1536 * 2);
    // GPTQ with act_order adds in_features * 4
    assert_eq!(q_gptq.row_bytes(1536), 768 + 12 * 2 + 12 * 2 + 1536 * 4);
    // AWQ with group_size 128: weights = 768, groups = 12, scales = 24, biases = 24 -> 816
    assert_eq!(q_awq.row_bytes(1536), 816);

    let res_resident = ResidencyPolicy::Resident;
    let res_streamed = ResidencyPolicy::StreamedExperts(StreamOptions {
        slots: 64,
        io_threads: 4,
        prefetch_depth: 1,
        prefill_whole_layer: true,
        prefill_layers: None,
        warm_on_start: true,
        pin_predicted: true,
        history_slots: false,
    });

    for r in &[res_resident, res_streamed] {
        let json = serde_json::to_string(r).expect("serialize residency");
        let back: ResidencyPolicy = serde_json::from_str(&json).expect("deserialize residency");
        assert_eq!(*r, back);
    }
}

#[test]
fn test_arch_quirks_defaults_and_roundtrip() {
    let default_quirks = ArchQuirks::default();
    assert_eq!(default_quirks.hidden_clip, None);
    assert!(!default_quirks.first_token_greedy);
    assert_eq!(default_quirks.router_dtype, DType::BF16);
    assert!(!default_quirks.pregate_inference);
    assert!(!default_quirks.skip_prefill_router);
    assert_eq!(default_quirks.kda_lower_bound, None);

    let bailing_quirks = ArchQuirks {
        hidden_clip: Some(1000.0),
        first_token_greedy: true,
        router_dtype: DType::BF16,
        pregate_inference: false,
        skip_prefill_router: true,
        kda_lower_bound: Some(-5.0),
        scaling: None,
    };

    let json = serde_json::to_string(&bailing_quirks).expect("serialize quirks");
    let back: ArchQuirks = serde_json::from_str(&json).expect("deserialize quirks");
    assert_eq!(bailing_quirks, back);

    // ArchQuirks::for_arch verifies defaults for Bailing and Qwen families (Trap T1)
    let bailing_for_arch = ArchQuirks::for_arch(ArchId::BAILING);
    assert_eq!(bailing_for_arch.hidden_clip, Some(DEFAULT_HIDDEN_CLIP));
    assert!(bailing_for_arch.first_token_greedy);
    assert!(bailing_for_arch.pregate_inference);

    let qwen35_for_arch = ArchQuirks::for_arch(ArchId::QWEN35_MOE);
    assert_eq!(qwen35_for_arch.hidden_clip, Some(DEFAULT_HIDDEN_CLIP));
    assert!(!qwen35_for_arch.first_token_greedy);

    let qwen36_for_arch = ArchQuirks::for_arch(ArchId::QWEN36_35B);
    assert_eq!(qwen36_for_arch.hidden_clip, Some(DEFAULT_HIDDEN_CLIP));

    let qwen3_moe_for_arch = ArchQuirks::for_arch(ArchId::QWEN3_MOE);
    assert_eq!(qwen3_moe_for_arch.hidden_clip, Some(DEFAULT_HIDDEN_CLIP));

    let llama_for_arch = ArchQuirks::for_arch(ArchId::LLAMA);
    assert_eq!(llama_for_arch.hidden_clip, None);

    let gemma_for_arch = ArchQuirks::for_arch(ArchId::GEMMA);
    assert_eq!(gemma_for_arch.hidden_clip, None);
}

fn sample_bailing_spec() -> ModelSpec {
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            hidden_size: 1536,
            vocab_size: 157_184,
            num_hidden_layers: 2,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers: vec![
            LayerPlan {
                layer_idx: LayerIdx::new(0),
                attention: AttentionKind::Kda,
                attn_cfg: CfgIdx::new(0),
                mlp: MlpKind::Dense,
                mlp_cfg: CfgIdx::new(0),
            },
            LayerPlan {
                layer_idx: LayerIdx::new(1),
                attention: AttentionKind::Mla,
                attn_cfg: CfgIdx::new(1),
                mlp: MlpKind::Moe,
                mlp_cfg: CfgIdx::new(1),
            },
        ],
        attn_cfgs: vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(16),
                head_dim: 128,
                conv_kernel_size: 4,
                conv_dim: 2048,
            }),
            AttentionSpec::Mla(MlaSpec {
                q_lora_rank: 256,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                num_heads: HeadCount::new(16),
            }),
        ],
        mlp_cfgs: vec![
            MlpSpec::Dense(DenseMlpSpec {
                intermediate: 4608,
                act: ActKind::Silu,
            }),
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(128),
                top_k: ExpertCount::new(8),
                shared: Some(SharedExpertSpec {
                    intermediate: 512,
                    gated: false,
                }),
                intermediate: 512,
                act: ActKind::Swiglu,
                routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                    n_group: 8,
                    topk_group: 4,
                    expert_bias: true,
                    scaling: 2.5,
                    norm_topk: true,
                })),
                layout: ExpertLayout::Stacked,
            }),
        ],
        rope: RopeSpec {
            theta: 6_000_000.0,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 0.5,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-6,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::StreamedExperts(StreamOptions {
            slots: 64,
            io_threads: 4,
            prefetch_depth: 1,
            prefill_whole_layer: true,
            prefill_layers: None,
            warm_on_start: true,
            pin_predicted: true,
            history_slots: false,
        }),
        quirks: ArchQuirks {
            hidden_clip: Some(1000.0),
            first_token_greedy: true,
            router_dtype: DType::BF16,
            pregate_inference: false,
            skip_prefill_router: false,
            kda_lower_bound: Some(-5.0),
            scaling: None,
        },
    }
}

#[test]
fn test_model_spec_full_construction_and_serde() {
    let spec = sample_bailing_spec();

    let json = serde_json::to_string(&spec).expect("serialize model spec");
    let back: ModelSpec = serde_json::from_str(&json).expect("deserialize model spec");
    assert_eq!(spec, back);

    // Helpers test
    assert_eq!(spec.expert_bundle_bytes(), 1_327_104);
    assert!(!spec.is_dense());
    assert_eq!(spec.n_routed(), 128);
    assert!(spec.validate_streaming().is_ok());
}

#[test]
fn test_bundle_view_methods() {
    let p1 = [1u8, 2, 3];
    let p2 = [4u8, 5];
    let p3 = [6u8, 7, 8, 9];
    let bundle = BundleView::new(
        vec![&p1, &p2, &p3],
        ExpertLayout::Stacked,
        QuantScheme::Plain { dtype: DType::F32 },
    );
    assert_eq!(bundle.len(), 3);
    assert!(!bundle.is_empty());
    assert_eq!(bundle.total_bytes(), 9);
    assert_eq!(bundle[0], &[1u8, 2, 3]);
    assert_eq!(bundle[1], &[4u8, 5]);
    assert_eq!(bundle[2], &[6u8, 7, 8, 9]);

    let mut dst = [0u8; 9];
    let copied = bundle.copy_to(&mut dst);
    assert_eq!(copied, 9);
    assert_eq!(dst, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn test_dense_model_streaming_validation_error() {
    let dense_spec = ModelSpec {
        arch: ArchId::LLAMA,
        dims: Dims {
            hidden_size: 4096,
            vocab_size: 32000,
            num_hidden_layers: 32,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers: vec![],
        attn_cfgs: vec![],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: 11008,
            act: ActKind::Silu,
        })],
        rope: RopeSpec {
            theta: 10000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-5,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Plain { dtype: DType::BF16 },
        residency: ResidencyPolicy::StreamedExperts(StreamOptions::default()),
        quirks: ArchQuirks::default(),
    };

    assert!(dense_spec.is_dense());
    assert_eq!(dense_spec.n_routed(), 0);
    assert_eq!(dense_spec.expert_bundle_bytes(), 0);
    let err = dense_spec.validate_streaming().unwrap_err();
    assert!(
        err.to_string()
            .contains("Streaming residency is not supported for dense models")
    );
}

#[test]
fn test_raw_config_from_synthetic_slice() {
    let json_bytes = br#"{
        "model_type": "bailing_moe_v3",
        "architectures": ["BailingMoeV3ForCausalLM"],
        "hidden_size": 1536,
        "num_hidden_layers": 24,
        "vocab_size": 157184,
        "intermediate_size": 4608,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 131072,
        "tie_word_embeddings": false,
        "hidden_act": "silu",
        "custom_extra_param": 42,
        "custom_flag": true,
        "custom_str": "val"
    }"#;

    let raw = RawConfig::from_slice(json_bytes).expect("parse RawConfig from slice");
    assert_eq!(raw.model_type.as_deref(), Some("bailing_moe_v3"));
    assert_eq!(raw.architectures, vec!["BailingMoeV3ForCausalLM"]);
    assert_eq!(raw.hidden_size, 1536);
    assert_eq!(raw.num_hidden_layers, 24);
    assert_eq!(raw.vocab_size, 157_184);
    assert_eq!(raw.intermediate_size, Some(4608));
    assert_eq!(raw.num_attention_heads, 16);
    assert_eq!(raw.num_key_value_heads, Some(16));
    assert_eq!(raw.head_dim, Some(128));
    assert_eq!(raw.rms_norm_eps, Some(1e-6));
    assert_eq!(raw.max_position_embeddings, Some(131_072));
    assert!(!raw.tie_word_embeddings);
    assert_eq!(raw.hidden_act.as_deref(), Some("silu"));

    // Helper getters
    assert_eq!(raw.get_u64("custom_extra_param"), Some(42));
    assert_eq!(raw.get_usize("custom_extra_param"), Some(42));
    assert_eq!(raw.get_bool("custom_flag"), Some(true));
    assert_eq!(raw.get_str("custom_str"), Some("val"));
    assert_eq!(raw.get("missing_key"), None);
    assert_eq!(raw.get_u64(FIELD_HIDDEN_SIZE), Some(1536));
    assert_eq!(raw.raw_map().len(), 16);
}

#[test]
fn test_raw_config_from_real_file() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    if path.exists() {
        let raw = RawConfig::from_file(&path).expect("parse real config.json as RawConfig");
        assert_eq!(raw.architectures, vec!["BailingMoeV3ForCausalLM"]);
        assert_eq!(raw.hidden_size, 1536);
        assert_eq!(raw.num_hidden_layers, 24);
        assert_eq!(raw.vocab_size, 157_184);
        assert_eq!(raw.num_attention_heads, 16);
        assert_eq!(raw.num_key_value_heads, Some(16));
        assert_eq!(raw.head_dim, Some(128));
        assert_eq!(raw.hidden_act.as_deref(), Some("silu"));
        assert!(!raw.tie_word_embeddings);

        // Specific bailing properties present in raw map
        assert_eq!(raw.get_usize("first_k_dense_replace"), Some(1));
        assert_eq!(raw.get_usize("num_experts"), Some(128));
        assert_eq!(raw.get_usize("num_experts_per_tok"), Some(8));
        assert_eq!(raw.get_usize("layer_group_size"), Some(4));
        assert_eq!(raw.get_bool("kda_safe_gate"), Some(true));
        assert_eq!(raw.get_f64("kda_lower_bound"), Some(-5.0));
    }
}

#[test]
fn test_l144_a_3_weight_scheme_and_quant_scheme_lossless_roundtrip() {
    use flm_common::WeightScheme;

    let test_cases: Vec<(QuantScheme, WeightScheme)> = vec![
        (
            QuantScheme::Plain { dtype: DType::BF16 },
            WeightScheme::Plain,
        ),
        (
            QuantScheme::Affine4Bit { group_size: 64 },
            WeightScheme::Affine4 { group: 64 },
        ),
        (
            QuantScheme::Affine8Bit { group_size: 128 },
            WeightScheme::Affine8 { group: 128 },
        ),
        (
            QuantScheme::Gptq4 {
                group_size: 64,
                act_order: true,
            },
            WeightScheme::Gptq4 {
                group: 64,
                act_order: true,
            },
        ),
        (
            QuantScheme::Awq4 { group_size: 32 },
            WeightScheme::Awq4 { group: 32 },
        ),
        (QuantScheme::Mxfp4, WeightScheme::Mxfp4),
        (
            QuantScheme::Fp8E4m3 { block_size: 64 },
            WeightScheme::Fp8E4m3 { block: 64 },
        ),
        (QuantScheme::Q4K, WeightScheme::Q4K),
        (QuantScheme::Iq4Nl, WeightScheme::Iq4Nl),
        (QuantScheme::Q6K, WeightScheme::Q6K),
        (QuantScheme::Q5K, WeightScheme::Q5K),
        (QuantScheme::Q3K, WeightScheme::Q3K),
        (QuantScheme::Q2K, WeightScheme::Q2K),
        (QuantScheme::Iq4Xs, WeightScheme::Iq4Xs),
    ];

    for (quant, weight) in test_cases {
        assert_eq!(WeightScheme::from(quant), weight);
        assert_eq!(quant.to_weight_scheme(), weight);
        assert_eq!(QuantScheme::from(weight), quant);
        assert_eq!(QuantScheme::from(quant.to_weight_scheme()), quant);
        assert_eq!(
            WeightScheme::from(weight.to_quant_scheme_with_dtype(DType::BF16)),
            weight
        );
        assert_ne!(quant.parts().len(), 0);
        assert!(quant.row_bytes(256) > 0);
        assert!(quant.max_single_tensor_row_bytes(256) > 0);
    }

    let plain_f32 = QuantScheme::Plain { dtype: DType::F32 };
    let weight_plain = plain_f32.to_weight_scheme();
    assert_eq!(weight_plain, WeightScheme::Plain);
    assert_eq!(
        weight_plain.to_quant_scheme_with_dtype(DType::F32),
        plain_f32
    );
}
