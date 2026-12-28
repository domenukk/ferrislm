use super::{
    enrich_summary_from_config_json, parse_hub_model_single_json, parse_hub_models_search_json,
};
use crate::search::{FlmCompatibilityVerdict, HubSearchQuery, HubSortOrder, ModelSizeBucket};

#[test]
fn test_enrich_summary_from_config_json_upgrades_inspect_required_and_context() {
    let single_api_json = br#"{
        "id": "custom-org/mystery-vlm-4b",
        "downloads": 42,
        "likes": 7,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors"]
    }"#;
    let mut summary =
        parse_hub_model_single_json(single_api_json).expect("valid single model json");
    assert_eq!(
        summary.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );
    assert!(!summary.modalities.supports_vision);

    let cfg_bytes = br#"{
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "max_position_embeddings": 131072,
        "vision_config": {"image_size": 896},
        "quantization_config": {"bits": 4}
    }"#;
    enrich_summary_from_config_json(&mut summary, cfg_bytes);
    assert_eq!(
        summary.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gemma4".to_owned(),
            bits: 4,
        }
    );
    assert!(summary.modalities.supports_vision);
    assert_eq!(summary.context_length(), Some(131_072));
    assert_eq!(
        summary.formatted_context_length().as_deref(),
        Some("128K ctx")
    );
    assert_eq!(summary.architecture_label().as_deref(), Some("gemma4"));
    assert_eq!(summary.formatted_quantization().as_deref(), Some("4-bit"));
    assert!(summary.device_fit.is_some());
}

#[test]
fn test_rich_card_data_latest_size_sorts_and_custom_size_ranges() {
    assert_eq!(
        HubSortOrder::from_cli_str("latest").expect("latest sort"),
        HubSortOrder::CreatedAt
    );
    assert_eq!(
        HubSortOrder::from_cli_str("smallest").expect("smallest sort"),
        HubSortOrder::SizeAsc
    );
    assert_eq!(
        HubSortOrder::from_cli_str("largest").expect("largest sort"),
        HubSortOrder::SizeDesc
    );

    let range = ModelSizeBucket::from_cli_str("2b..10b").expect("2b..10b range");
    assert!(range.matches(Some(4_000_000_000)));
    assert!(range.matches(Some(8_000_000_000)));
    assert!(!range.matches(Some(800_000_000)));
    assert!(!range.matches(Some(35_000_000_000)));

    let le4 = ModelSizeBucket::from_cli_str("<=4b").expect("<=4b bound");
    assert!(le4.matches(Some(2_000_000_000)));
    assert!(!le4.matches(Some(8_000_000_000)));

    let payload = br#"[
        {
            "id": "org/alpha-35b-a3b-4bit",
            "downloads": 50000,
            "likes": 900,
            "trendingScore": 80.0,
            "createdAt": "2026-11-10T00:00:00Z",
            "tags": ["safetensors", "text-generation"],
            "siblings": [
                {"rfilename": "model-00001-of-00002.safetensors", "size": 9200000000},
                {"rfilename": "model-00002-of-00002.safetensors", "size": 9200000000}
            ],
            "config": {
                "model_type": "qwen3_moe",
                "max_position_embeddings": 262144,
                "quantization_config": {"bits": 4}
            },
            "cardData": {
                "description": "Sparse 35B mixture-of-experts model activating 3B parameters per token for coding and tool use.",
                "license": "apache-2.0",
                "base_model": "Qwen/Qwen3-35B-A3B",
                "language": ["en", "zh"]
            }
        },
        {
            "id": "org/beta-2b-instruct",
            "downloads": 12000,
            "likes": 310,
            "trendingScore": 45.0,
            "createdAt": "2026-11-20T00:00:00Z",
            "tags": ["safetensors", "text-generation", "license:mit"],
            "siblings": [
                {"rfilename": "model.safetensors", "size": 1600000000}
            ],
            "config": {
                "model_type": "qwen3",
                "text_config": {"max_position_embeddings": 32768},
                "quantization_config": {"bits": 4}
            }
        }
    ]"#;

    let mut q = HubSearchQuery {
        include_pinned: false,
        sort: HubSortOrder::SizeAsc,
        ..HubSearchQuery::default()
    };
    let by_smallest = parse_hub_models_search_json(payload, &q).expect("size asc");
    assert_eq!(by_smallest.len(), 2);
    assert_eq!(by_smallest[0].repo_id, "org/beta-2b-instruct");
    assert_eq!(
        by_smallest[0].formatted_context_length().as_deref(),
        Some("32K ctx")
    );
    assert_eq!(
        by_smallest[0].formatted_disk_size().as_deref(),
        Some("1.6 GB")
    );

    q.sort = HubSortOrder::SizeDesc;
    let by_largest = parse_hub_models_search_json(payload, &q).expect("size desc");
    let big = &by_largest[0];
    assert_eq!(big.repo_id, "org/alpha-35b-a3b-4bit");
    assert_eq!(big.formatted_params_with_active(), "35.0B (3.0B active)");
    assert_eq!(big.formatted_quantization().as_deref(), Some("4-bit"));
    assert_eq!(big.formatted_disk_size().as_deref(), Some("18.4 GB"));
    assert_eq!(big.formatted_context_length().as_deref(), Some("256K ctx"));
    assert_eq!(big.shard_count(), Some(2));
    assert_eq!(big.license().as_deref(), Some("apache-2.0"));
    assert_eq!(big.base_model().as_deref(), Some("Qwen/Qwen3-35B-A3B"));
    assert_eq!(big.languages(), vec!["en".to_owned(), "zh".to_owned()]);
    assert!(
        big.card_summary()
            .is_some_and(|s| s.contains("Sparse 35B mixture-of-experts"))
    );
    let spec = big.concise_spec_line();
    assert!(spec.contains("35.0B (3.0B active)"), "spec={spec}");
    assert!(spec.contains("4-bit"), "spec={spec}");
    assert!(spec.contains("18.4 GB"), "spec={spec}");
    assert!(spec.contains("256K ctx"), "spec={spec}");
    assert!(spec.contains("qwen3_moe"), "spec={spec}");
    assert!(spec.contains("apache-2.0"), "spec={spec}");

    q.sort = HubSortOrder::CreatedAt;
    let by_latest = parse_hub_models_search_json(payload, &q).expect("latest");
    assert_eq!(by_latest[0].repo_id, "org/beta-2b-instruct");
}

#[test]
fn test_quant_bits_from_hint_late_2026_formats() {
    use super::compat::quant_bits_from_hint;

    let cases: &[(&str, Option<u8>)] = &[
        ("NVFP4", Some(4)),
        ("nvfp4", Some(4)),
        ("NVFP4-QAD", Some(4)),
        ("MXFP4", Some(4)),
        ("MXFP4_MOE", Some(4)),
        ("FP4", Some(4)),
        ("MXFP8", Some(8)),
        ("FP8", Some(8)),
        ("FP8_E4M3", Some(8)),
        ("F8_E4M3", Some(8)),
        ("FP8_E5M2", Some(8)),
        ("Q1_0", Some(1)),
        ("IQ1_M", Some(1)),
        ("TQ1_0", Some(1)),
        ("TQ1", Some(1)),
        ("PTQ1_0", Some(1)),
        ("TQ2_0", Some(2)),
        ("TQ2", Some(2)),
        ("PQ2_0", Some(2)),
        ("Q2_0", Some(2)),
        ("UD-Q4_K_XL", Some(4)),
        ("UD_IQ1_S", Some(1)),
        ("GSQ-RCO-IQ2_S", Some(2)),
        ("GSQ-RCO-IQ1_M", Some(1)),
        ("GSQ-RCO-IQ3_S", Some(3)),
        ("GSQ-Q2_K_XL", Some(2)),
        ("GSQ4", Some(4)),
        ("GSQ", None),
        ("BF16", None),
        ("FP16", None),
        ("F32", None),
        ("", None),
    ];

    for &(hint, expected) in cases {
        assert_eq!(
            quant_bits_from_hint(Some(hint)),
            expected,
            "unexpected bit width for quant hint '{hint}'"
        );
    }
    assert_eq!(quant_bits_from_hint(None), None);
}

#[test]
fn test_mxfp4_gguf_filename_unlocks_gpt_oss_20b_as_supported_quantized() {
    let raw = br#"{
        "id": "unsloth/gpt-oss-20b-GGUF",
        "gguf": {"architecture": "gpt-oss"},
        "downloads": 320000,
        "likes": 1500,
        "pipeline_tag": "text-generation",
        "tags": ["gguf", "gpt_oss", "unsloth"],
        "siblings": [
            {"rfilename": "gpt-oss-20b-F16.gguf", "size": 42000000000},
            {"rfilename": "gpt-oss-20b-MXFP4.gguf", "size": 12109566560}
        ]
    }"#;
    let summary = parse_hub_model_single_json(raw).expect("parse gpt-oss mxfp4 gguf");
    assert_eq!(
        summary.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gpt_oss".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(summary.quantization_hint.as_deref(), Some("MXFP4"));
    assert_eq!(summary.estimated_disk_bytes, Some(12_109_566_560));

    // Lowercase mxfp4 filename & list-only MXFP4 (4.25 bpw = 17 bytes per 32 weights).
    let lowercase_raw = br#"{
        "id": "community/gpt-oss-20b-GGUF",
        "gguf": {"architecture": "gpt-oss"},
        "pipeline_tag": "text-generation",
        "tags": ["gguf", "gpt_oss"],
        "siblings": [
            {"rfilename": "gpt-oss-20b-mxfp4.gguf", "size": 11500000000}
        ]
    }"#;
    let lower_summary = parse_hub_model_single_json(lowercase_raw).expect("parse lower mxfp4");
    assert_eq!(
        lower_summary.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gpt_oss".to_owned(),
            bits: 4,
        }
    );

    let list_only_mxfp4 = br#"{
        "id": "openai/gpt-oss-20b-MXFP4",
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "gpt_oss", "mxfp4"],
        "config": {"model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}},
        "siblings": []
    }"#;
    let list_summary = parse_hub_model_single_json(list_only_mxfp4).expect("parse list mxfp4");
    assert_eq!(
        list_summary.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gpt_oss".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        list_summary.estimated_disk_bytes,
        Some(crate::gguf_header::ggml_mxfp4_byte_len(20_000_000_000))
    );
}

#[test]
fn test_list_search_classifies_prism_hadamard_by_declared_architecture_only() {
    assert_eq!(
        super::normalize_arch_token("prism_hadamard_qwen35"),
        Some("prism_hadamard_qwen")
    );
    assert_eq!(
        super::normalize_arch_token("prism-ml/prism-hadamard-qwen3.5-27b"),
        None
    );

    let payload = br#"[
        {
            "id": "prism-ml/Prism-Hadamard-Qwen3.5-27B",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "prism_hadamard_qwen35"],
            "config": {"model_type": "prism_hadamard_qwen35"},
            "siblings": []
        },
        {
            "id": "prism-ml/Prism-Hadamard-Qwen3.5-27B-ListOnly",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors"],
            "siblings": []
        },
        {
            "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            "gguf": {"architecture": "qwen35"},
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "2-bit", "ternary", "base_model:Qwen/Qwen3.8-27B"],
            "siblings": []
        },
        {
            "id": "prism-ml/Ternary-Bonsai-2.5-27B",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "ternary"],
            "siblings": []
        }
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query).expect("parse list");
    assert_eq!(items.len(), 4);
    let family = |id: &str| {
        let item = items
            .iter()
            .find(|m| m.repo_id == id)
            .unwrap_or_else(|| panic!("missing {id}"));
        match &item.compatibility {
            FlmCompatibilityVerdict::Supported { arch }
            | FlmCompatibilityVerdict::SupportedQuantized { arch, .. } => Some(arch.clone()),
            FlmCompatibilityVerdict::InspectRequired => None,
            FlmCompatibilityVerdict::Unsupported { reason } => panic!("{id}: {reason}"),
        }
    };
    assert_eq!(
        family("prism-ml/Prism-Hadamard-Qwen3.5-27B").as_deref(),
        Some("prism_hadamard_qwen")
    );
    assert_eq!(
        family("prism-ml/Ternary-Bonsai-2.5-27B-GGUF").as_deref(),
        Some("qwen3")
    );
    for undeclared in [
        "prism-ml/Prism-Hadamard-Qwen3.5-27B-ListOnly",
        "prism-ml/Ternary-Bonsai-2.5-27B",
    ] {
        assert_eq!(family(undeclared), None, "{undeclared}");
    }
}

#[test]
fn test_inkling2_safetensors_allows_gguf_modelopt_unquantized_and_rejects_mlx_and_oq4e() {
    let payload = br#"[
        {
            "id": "unsloth/Inkling-2-Mini-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "inkling2_loop"],
            "siblings": [{"rfilename": "Inkling-2-Mini-UD-Q4_K_M.gguf", "size": 16610000000}],
            "config": {"model_type": "inkling2_loop"}
        },
        {
            "id": "thinkingmachines/Inkling-2-Mini",
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "inkling2_loop", "modelopt", "nvfp4"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4000000000}],
            "config": {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
        },
        {
            "id": "thinkingmachines/Inkling-2-Mini-MXFP8",
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "inkling2_loop", "modelopt", "mxfp8"],
            "siblings": [{"rfilename": "model-00001-of-00006.safetensors", "size": 4000000000}],
            "config": {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt", "quant_algo": "MXFP8"}}
        },
        {
            "id": "thinkingmachines/Inkling-2-Mini-BF16",
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "inkling2_loop", "bf16"],
            "siblings": [{"rfilename": "model-00001-of-00012.safetensors", "size": 4000000000}],
            "config": {"model_type": "inkling2_loop"}
        },
        {
            "id": "mlx-community/Inkling-2-Mini-4bit",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "mlx", "4-bit", "inkling2_loop"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4000000000}],
            "config": {"model_type": "inkling2_loop", "quantization": {"mode": "affine", "bits": 4, "group_size": 64}}
        },
        {
            "id": "community/Inkling-2-Mini-MLX-ListOnly",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "mlx", "4-bit"],
            "siblings": []
        },
        {
            "id": "community/Inkling-2-Mini-oq4e",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "inkling2_loop", "oq4e"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4000000000}],
            "config": {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "oq4e"}}
        }
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query).expect("parse inkling variants");
    let find = |id: &str| {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .expect("missing fixture")
    };

    assert_eq!(
        find("unsloth/Inkling-2-Mini-GGUF"),
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        find("thinkingmachines/Inkling-2-Mini"),
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        find("thinkingmachines/Inkling-2-Mini-MXFP8"),
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 8,
        }
    );
    assert_eq!(
        find("thinkingmachines/Inkling-2-Mini-BF16"),
        FlmCompatibilityVerdict::Supported {
            arch: "inkling2_loop".to_owned(),
        }
    );

    assert!(matches!(
        find("mlx-community/Inkling-2-Mini-4bit"),
        FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("MLX affine")
    ));
    assert!(matches!(
        find("community/Inkling-2-Mini-MLX-ListOnly"),
        FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("MLX affine")
    ));
    assert!(matches!(
        find("community/Inkling-2-Mini-oq4e"),
        FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("oq4e")
    ));
}

#[test]
fn test_enrich_resolves_model_max_length_and_text_config_fallbacks() {
    let raw = br#"{
        "id": "thinkingmachines/Inkling-2-Mini",
        "downloads": 120000,
        "likes": 7051,
        "pipeline_tag": "image-text-to-text",
        "tags": ["safetensors", "inkling2_loop", "modelopt", "nvfp4"]
    }"#;
    let mut summary = parse_hub_model_single_json(raw).expect("parse inkling");
    assert_eq!(summary.context_length(), None);

    enrich_summary_from_config_json(
        &mut summary,
        br#"{
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {"model_max_length": 1048576}
        }"#,
    );
    assert_eq!(summary.context_length(), Some(1_048_576));
    assert_eq!(
        summary.formatted_context_length().as_deref(),
        Some("1M ctx")
    );

    let mut top_level = parse_hub_model_single_json(raw).expect("parse top-level");
    enrich_summary_from_config_json(
        &mut top_level,
        br#"{"model_type": "inkling2_loop", "model_max_length": 262144}"#,
    );
    assert_eq!(top_level.context_length(), Some(262_144));

    let mut text_seq = parse_hub_model_single_json(raw).expect("parse text seq");
    enrich_summary_from_config_json(
        &mut text_seq,
        br#"{"model_type": "inkling2_loop", "text_config": {"seq_length": 65536}}"#,
    );
    assert_eq!(text_seq.context_length(), Some(65_536));
}

#[test]
fn test_supports_ternary_bonsai_q2_and_rejects_exl2_exl3_and_speculative_draft_repos() {
    let payload = br#"[
        {
            "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            "gguf": {"architecture": "qwen35"},
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "gguf:q2_0", "base_model:Qwen/Qwen3.8-27B"],
            "siblings": [{"rfilename": "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "size": 9200000000}]
        },
        {
            "id": "grant-ai/Inkling-2-Mini-EXL3",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "inkling2_loop", "exl3"],
            "siblings": [{"rfilename": "output.safetensors", "size": 7500000000}],
            "config": {"model_type": "inkling2_loop"}
        },
        {
            "id": "community/Qwen3.5-9B-EXL2-4.5bpw",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "exllamav2"],
            "siblings": []
        },
        {
            "id": "incoai/Inkling-2-Mini-DFlash2",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "inkling2_loop"],
            "siblings": [{"rfilename": "model.safetensors", "size": 600000000}],
            "config": {"model_type": "inkling2_loop"}
        },
        {
            "id": "z-lab/Qwen3-8B-DFlash",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "qwen3"],
            "siblings": [{"rfilename": "model.safetensors", "size": 450000000}]
        },
        {
            "id": "community/Qwen3-8B-EAGLE3",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "qwen3"],
            "siblings": []
        }
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query).expect("parse payload");
    assert_eq!(items.len(), 6);
    for item in &items {
        if item.repo_id == "prism-ml/Ternary-Bonsai-2.5-27B-GGUF" {
            assert_eq!(
                item.compatibility,
                FlmCompatibilityVerdict::SupportedQuantized {
                    arch: "qwen3".to_owned(),
                    bits: 2,
                }
            );
        } else {
            assert!(
                matches!(
                    item.compatibility,
                    FlmCompatibilityVerdict::Unsupported { .. }
                ),
                "expected Unsupported for {}, got {:?}",
                item.repo_id,
                item.compatibility
            );
        }
    }
}

#[test]
fn test_l207_trending_families_and_output_modalities_supported_while_diffusers_fail_closed() {
    let payload = br#"[
        {"id":"Qwen/Qwen4-35B-A3B","pipeline_tag":"image-text-to-text","tags":["safetensors","qwen4_moe"],"siblings":[{"rfilename":"model-00001-of-00008.safetensors"}],"config":{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"]}},
        {"id":"unsloth/Qwen4-35B-A3B-GGUF","gguf":{"architecture":"qwen4exp"},"pipeline_tag":"text-generation","tags":["gguf","unsloth"],"siblings":[{"rfilename":"Qwen4-35B-A3B-Q4_K_M.gguf","size":21000000000}]},
        {"id":"ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF","gguf":{"architecture":"qwen4exp"},"pipeline_tag":"text-generation","tags":["gguf"],"siblings":[{"rfilename":"Qwen4-35B-A3B-GSQ-RCO-IQ2_S.gguf","size":12000000000}]},
        {"id":"openbmb/MiniCPM5-15B-A2.5B","pipeline_tag":"text-generation","tags":["safetensors","minicpm5_moe"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"minicpm5_moe","architectures":["MiniCPM5MoeForCausalLM"]}},
        {"id":"Amazon-FMR/Ergo","pipeline_tag":"text-generation","tags":["safetensors","ergo"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"ergo","architectures":["ErgoForCausalLM"]}},
        {"id":"google/gemma-4-12B-it","pipeline_tag":"image-text-to-text","tags":["safetensors","gemma4_unified"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"gemma4_unified","architectures":["Gemma4UnifiedForConditionalGeneration"]}},
        {"id":"zai-org/GLM-5.3-Flash","pipeline_tag":"text-generation","tags":["safetensors","glm5_next"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}},
        {"id":"sensenova/SenseNova-Loop-9B","pipeline_tag":"image-text-to-text","tags":["safetensors","sensenova_loop","looped-transformer"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"sensenova_loop","architectures":["SenseNovaLoopForConditionalGeneration"]}},
        {"id":"LiquidAI/LFM3-Omni-2B","pipeline_tag":"any-to-any","tags":["safetensors","lfm3_omni"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"lfm3_omni","architectures":["Lfm3OmniForConditionalGeneration"]}},
        {"id":"LiquidAI/LFM3-Audio-2B","pipeline_tag":"audio-text-to-text","tags":["safetensors","lfm3_audio"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"lfm3_audio","architectures":["Lfm3AudioForConditionalGeneration"]}},
        {"id":"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice","pipeline_tag":"text-to-speech","tags":["safetensors","qwen3_tts"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3_tts","architectures":["Qwen3TtsForConditionalGeneration"]}},
        {"id":"sensenova/SenseNova-U1.6-8B-MoT","pipeline_tag":"text-to-image","tags":["safetensors","neo_chat"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"neo_chat","architectures":["NeoChatForConditionalGeneration"]}},
        {"id":"black-forest-labs/FLUX.2-dev","pipeline_tag":"text-to-image","tags":["diffusers","safetensors"],"siblings":[{"rfilename":"flux.safetensors"}],"config":{"architectures":["FluxPipeline"]}},
        {"id":"Wan-AI/Wan2.2-T2V-14B","pipeline_tag":"text-to-video","tags":["diffusers","safetensors"],"siblings":[{"rfilename":"wan.safetensors"}],"config":{"architectures":["WanPipeline"]}}
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 30,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query).expect("parse trending payload");
    let find = |id: &str| {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .unwrap_or_else(|| panic!("missing {id}"))
    };

    for (id, expected_arch) in [
        ("Qwen/Qwen4-35B-A3B", "qwen4_moe"),
        ("openbmb/MiniCPM5-15B-A2.5B", "minicpm5_moe"),
        ("Amazon-FMR/Ergo", "ergo"),
        ("google/gemma-4-12B-it", "gemma4_unified"),
        ("zai-org/GLM-5.3-Flash", "glm5_next"),
        ("sensenova/SenseNova-Loop-9B", "sensenova_loop"),
        ("LiquidAI/LFM3-Omni-2B", "lfm3_omni"),
        ("LiquidAI/LFM3-Audio-2B", "lfm3_audio"),
    ] {
        let item = find(id);
        assert!(
            matches!(
                item.compatibility,
                FlmCompatibilityVerdict::Supported { ref arch }
                    | FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
                    if arch == expected_arch
            ),
            "expected supported arch '{expected_arch}' for {id}, got {:?}",
            item.compatibility
        );
    }

    // The GGUF loader has no adapter for the `qwen4exp` these files declare.
    for id in [
        "unsloth/Qwen4-35B-A3B-GGUF",
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    ] {
        assert_eq!(
            find(id).compatibility,
            FlmCompatibilityVerdict::InspectRequired,
            "{id}"
        );
    }

    // `qwen3_tts` and `neo_chat` are now registered in `flm-model`'s `ArchRegistry` (`L208.C`)
    // and report honest `Supported` verdicts alongside their native output modality flags.
    for (id, expected_arch) in [
        ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3_tts"),
        ("sensenova/SenseNova-U1.6-8B-MoT", "neo_chat"),
    ] {
        assert_eq!(
            find(id).compatibility,
            FlmCompatibilityVerdict::Supported {
                arch: expected_arch.to_owned(),
            },
            "expected Supported({expected_arch}) for {id}"
        );
    }

    assert!(find("LiquidAI/LFM3-Omni-2B").modalities.supports_audio_out);
    assert!(find("LiquidAI/LFM3-Audio-2B").modalities.supports_audio_out);
    assert!(
        find("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
            .modalities
            .supports_audio_out
    );
    assert!(
        find("sensenova/SenseNova-U1.6-8B-MoT")
            .modalities
            .supports_image_out
    );
    let neo_json = serde_json::to_string(find("sensenova/SenseNova-U1.6-8B-MoT"))
        .expect("serialize HubModelSummary JSON");
    assert!(neo_json.contains("\"supports_vision\":true"), "{neo_json}");
    assert!(
        neo_json.contains("\"supports_image_out\":true"),
        "{neo_json}"
    );
    let tts_json = serde_json::to_string(find("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
        .expect("serialize HubModelSummary JSON");
    assert!(
        tts_json.contains("\"supports_audio_out\":true"),
        "{tts_json}"
    );

    // Pure diffusers must stay fail-closed Unsupported!
    for diff_id in ["black-forest-labs/FLUX.2-dev", "Wan-AI/Wan2.2-T2V-14B"] {
        assert!(
            matches!(
                find(diff_id).compatibility,
                FlmCompatibilityVerdict::Unsupported { .. }
            ),
            "pure diffusers {diff_id} must remain Unsupported, got {:?}",
            find(diff_id).compatibility
        );
    }
}

#[test]
fn test_lazy_mmproj_does_not_inflate_gguf_text_ram_sizing_on_mobile_budget() {
    const PIXEL_FOLD_AVAIL_7_3_GIB: u64 = 7_838_315_315;
    const PIXEL_FOLD_TOTAL_12_GIB: u64 = 12 * 1_073_741_824;
    const QWEN35_9B_TEXT_BYTES: u64 = 5_680_000_000;
    const QWEN35_MMPROJ_BYTES: u64 = 921_000_000;

    let siblings = vec![
        super::HubSiblingWire {
            rfilename: "Qwen3.5-9B-Q4_K_M.gguf".to_owned(),
            size: Some(QWEN35_9B_TEXT_BYTES),
            lfs: None,
        },
        super::HubSiblingWire {
            rfilename: "mmproj-BF16.gguf".to_owned(),
            size: Some(QWEN35_MMPROJ_BYTES),
            lfs: None,
        },
    ];

    // Total download disk estimate retains paired mmproj for honest storage reporting.
    let disk_bytes = super::sizing::infer_estimated_disk_bytes(
        &siblings,
        None,
        None,
        Some(9_000_000_000),
        Some("Q4_K_M"),
        None,
    );
    assert_eq!(disk_bytes, Some(QWEN35_9B_TEXT_BYTES + QWEN35_MMPROJ_BYTES));

    // Text-only RAM estimate excludes unloaded lazy mmproj so 5.68 GB text fits on 7.3 GiB Pixel Fold.
    let text_ram_bytes =
        super::sizing::infer_estimated_text_ram_bytes(&siblings, Some("Q4_K_M"), disk_bytes);
    assert_eq!(text_ram_bytes, Some(QWEN35_9B_TEXT_BYTES));

    let fold_profile = crate::sizing::HardwareFitProfile::new(
        PIXEL_FOLD_AVAIL_7_3_GIB,
        PIXEL_FOLD_TOTAL_12_GIB,
        None,
        1,
    );
    let fit_text_only = crate::sizing::DeviceFitSummary::estimate_for_hardware(
        Some(9_000_000_000),
        text_ram_bytes,
        "unsloth/Qwen3.5-9B-GGUF",
        &["gguf".to_owned(), "qwen35".to_owned()],
        fold_profile,
    );
    assert!(
        matches!(
            fit_text_only,
            crate::sizing::DeviceFitSummary::ClassADenseResident { .. }
        ),
        "5.68 GB Qwen3.5-9B text GGUF must fit on 7.3 GiB Pixel Fold without lazy mmproj inflation, got {fit_text_only:?}"
    );
}

#[test]
fn test_gguf_estimated_disk_bytes_sums_selected_sharded_quant_and_excludes_sidecars() {
    const QWEN4_UD_SHARD1_BYTES: u64 = 24_720_000_000;
    const QWEN4_UD_SHARD2_BYTES: u64 = 11_520_000_000;
    const QWEN4_EXPECTED_UD_TOTAL_BYTES: u64 = QWEN4_UD_SHARD1_BYTES + QWEN4_UD_SHARD2_BYTES;
    const TERNARY_PRIMARY_BYTES: u64 = 7_673_194_848;
    const TERNARY_MTP_BYTES: u64 = 7_910_000_000;

    let qwen4_with_lfs_sizes = br#"{
        "id": "unsloth/Qwen4-35B-A3B-GGUF",
        "gguf": {"architecture": "qwen4exp"},
        "pipeline_tag": "text-generation",
        "tags": ["gguf", "unsloth", "qwen4_moe"],
        "siblings": [
            {"rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": 0, "lfs": {"size": 24720000000}},
            {"rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "lfs": {"size": 11520000000}},
            {"rfilename": "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "size": 25000000000},
            {"rfilename": "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "size": 15000000000},
            {"rfilename": "MTP/dflash-Qwen4-35B-A3B-BF16.gguf", "size": 1500000000},
            {"rfilename": "Qwen4-35B-A3B-UD-Q4_K_XL-mtp.gguf", "size": 4000000000}
        ]
    }"#;
    let qwen4_summary =
        parse_hub_model_single_json(qwen4_with_lfs_sizes).expect("parse sharded Qwen4 GGUF");
    assert_eq!(
        qwen4_summary.quantization_hint.as_deref(),
        Some("UD-Q4_K_XL")
    );
    assert_eq!(
        qwen4_summary.estimated_disk_bytes,
        Some(QWEN4_EXPECTED_UD_TOTAL_BYTES)
    );
    assert!(!super::summary_needs_gguf_tree_sizing(&qwen4_summary));

    let bonsai_with_mtp = format!(
        r#"{{
            "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "ternary", "base_model:Qwen/Qwen3.8-27B"],
            "siblings": [
                {{"rfilename": "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "size": {TERNARY_PRIMARY_BYTES}}},
                {{"rfilename": "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", "size": {TERNARY_MTP_BYTES}}}
            ]
        }}"#
    );
    let bonsai_summary = parse_hub_model_single_json(bonsai_with_mtp.as_bytes())
        .expect("parse Ternary-Bonsai GGUF with MTP sidecar");
    assert_eq!(bonsai_summary.quantization_hint.as_deref(), Some("Q2_0"));
    assert_eq!(
        bonsai_summary.estimated_disk_bytes,
        Some(TERNARY_PRIMARY_BYTES)
    );

    // List-only response omitting sibling byte sizes falls back to heuristic, then upgrades
    // to exact selected shard sum when enriched from repository tree entries.
    let qwen4_list_only = br#"{
        "id": "unsloth/Qwen4-35B-A3B-GGUF",
        "gguf": {"architecture": "qwen4exp"},
        "pipeline_tag": "text-generation",
        "tags": ["gguf", "unsloth", "qwen4_moe"],
        "siblings": [
            {"rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
            {"rfilename": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"}
        ]
    }"#;
    let mut list_summary =
        parse_hub_model_single_json(qwen4_list_only).expect("parse list-only Qwen4 GGUF");
    assert_eq!(
        list_summary.estimated_disk_bytes,
        Some(super::sizing::estimate_quantized_param_bytes(
            35_000_000_000,
            Some(4)
        ))
    );
    assert!(super::summary_needs_gguf_tree_sizing(&list_summary));

    let tree_entries = vec![
        crate::types::RepoTreeEntry {
            entry_type: crate::types::TreeEntryType::File,
            oid: String::new(),
            size: QWEN4_UD_SHARD1_BYTES,
            path: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf".to_owned(),
            lfs: None,
        },
        crate::types::RepoTreeEntry {
            entry_type: crate::types::TreeEntryType::File,
            oid: String::new(),
            size: QWEN4_UD_SHARD2_BYTES,
            path: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf".to_owned(),
            lfs: None,
        },
        crate::types::RepoTreeEntry {
            entry_type: crate::types::TreeEntryType::File,
            oid: String::new(),
            size: 1_500_000_000,
            path: "MTP/dflash-Qwen4-35B-A3B-BF16.gguf".to_owned(),
            lfs: None,
        },
    ];
    super::enrich_summary_from_repo_tree(&mut list_summary, &tree_entries);
    assert_eq!(
        list_summary.estimated_disk_bytes,
        Some(QWEN4_EXPECTED_UD_TOTAL_BYTES)
    );
    assert!(!super::summary_needs_gguf_tree_sizing(&list_summary));
}

#[test]
fn test_hub_wire_parses_gated_variants_and_sibling_file_presence() {
    use crate::search::{HubGatedAccess, HubRepoFilePresence};

    let payload = br#"[
        {
            "id": "org/public-with-files",
            "gated": false,
            "tags": ["safetensors"],
            "siblings": [
                {"rfilename": "config.json", "size": 512},
                {"rfilename": "README.md", "size": 1024},
                {"rfilename": "model.safetensors", "size": 1000000}
            ]
        },
        {
            "id": "org/gguf-without-config-or-readme",
            "gated": "auto",
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "Model-Q4_K_M.gguf", "size": 4000000000}
            ]
        },
        {
            "id": "org/manual-gated-no-siblings",
            "gated": "manual",
            "tags": ["safetensors"],
            "siblings": []
        },
        {
            "id": "org/bool-gated",
            "gated": true,
            "tags": ["safetensors"]
        }
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query).expect("parse gated payload");
    let find = |id: &str| {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .unwrap_or_else(|| panic!("missing {id}"))
    };

    let public_with_files = find("org/public-with-files");
    assert_eq!(public_with_files.repo_access.gated, HubGatedAccess::Public);
    assert!(!public_with_files.is_gated());
    assert_eq!(
        public_with_files.repo_access.config_json,
        HubRepoFilePresence::Present
    );
    assert_eq!(
        public_with_files.repo_access.readme_md,
        HubRepoFilePresence::Present
    );

    let gguf_auto = find("org/gguf-without-config-or-readme");
    assert_eq!(gguf_auto.repo_access.gated, HubGatedAccess::Auto);
    assert!(gguf_auto.is_gated());
    assert_eq!(
        gguf_auto.repo_access.config_json,
        HubRepoFilePresence::Absent
    );
    assert_eq!(gguf_auto.repo_access.readme_md, HubRepoFilePresence::Absent);

    let manual = find("org/manual-gated-no-siblings");
    assert_eq!(manual.repo_access.gated, HubGatedAccess::Manual);
    assert!(manual.is_gated());
    assert_eq!(manual.repo_access.config_json, HubRepoFilePresence::Unknown);
    assert_eq!(manual.repo_access.readme_md, HubRepoFilePresence::Unknown);

    let bool_gated = find("org/bool-gated");
    assert_eq!(bool_gated.repo_access.gated, HubGatedAccess::Gated);
    assert!(bool_gated.is_gated());
}

#[test]
fn test_enrich_summary_from_config_json_preserves_sized_gguf_device_fit_and_recomputes_when_needed()
{
    const PIXEL_FOLD_AVAIL_7_3_GIB: u64 = 7_838_315_315;
    const PIXEL_FOLD_TOTAL_12_GIB: u64 = 12 * 1_073_741_824;
    const QWEN35_9B_TEXT_BYTES: u64 = 5_680_000_000;
    const QWEN35_MMPROJ_BYTES: u64 = 921_000_000;

    let raw = format!(
        r#"{{
            "id": "unsloth/Qwen3.5-9B-GGUF",
            "pipeline_tag": "image-text-to-text",
            "tags": ["gguf", "qwen35"],
            "siblings": [
                {{"rfilename": "Qwen3.5-9B-Q4_K_M.gguf", "size": {QWEN35_9B_TEXT_BYTES}}},
                {{"rfilename": "mmproj-BF16.gguf", "size": {QWEN35_MMPROJ_BYTES}}}
            ]
        }}"#
    );
    let mut summary =
        parse_hub_model_single_json(raw.as_bytes()).expect("parse sized GGUF with mmproj");
    assert_eq!(
        summary.estimated_disk_bytes,
        Some(QWEN35_9B_TEXT_BYTES + QWEN35_MMPROJ_BYTES)
    );

    // Pin a text-only mobile DeviceFitSummary (no lazy mmproj inflation).
    let fold_profile = crate::sizing::HardwareFitProfile::new(
        PIXEL_FOLD_AVAIL_7_3_GIB,
        PIXEL_FOLD_TOTAL_12_GIB,
        None,
        1,
    );
    let text_only_fit = crate::sizing::DeviceFitSummary::estimate_for_hardware(
        summary.parameter_count,
        Some(QWEN35_9B_TEXT_BYTES),
        &summary.repo_id,
        &summary.tags,
        fold_profile,
    );
    summary.device_fit = Some(text_only_fit.clone());

    enrich_summary_from_config_json(
        &mut summary,
        br#"{"model_type":"qwen3_5","max_position_embeddings":131072}"#,
    );
    assert_eq!(summary.context_length(), Some(131_072));
    assert_eq!(
        summary.estimated_disk_bytes,
        Some(QWEN35_9B_TEXT_BYTES + QWEN35_MMPROJ_BYTES)
    );
    assert_eq!(
        summary.device_fit,
        Some(text_only_fit),
        "already-sized GGUF summary must keep its text-only device_fit without lazy mmproj inflation"
    );

    // When device_fit is None, config.json enrichment must populate it.
    summary.device_fit = None;
    enrich_summary_from_config_json(
        &mut summary,
        br#"{"model_type":"qwen3_5","max_position_embeddings":131072}"#,
    );
    assert!(summary.device_fit.is_some());

    // When MLX affine config genuinely refines disk bytes, device_fit is recomputed.
    let mut mlx_summary = parse_hub_model_single_json(
        br#"{
            "id": "mlx-community/Qwen3-4B-MLX-4bit",
            "config": {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "mlx", "4-bit"],
            "siblings": []
        }"#,
    )
    .expect("parse MLX list summary");
    let before_bytes = mlx_summary.estimated_disk_bytes;
    enrich_summary_from_config_json(
        &mut mlx_summary,
        br#"{"model_type":"qwen3","quantization":{"bits":4,"group_size":32}}"#,
    );
    assert_ne!(
        mlx_summary.estimated_disk_bytes, before_bytes,
        "group_size=32 MLX affine formula must refine fallback param estimate"
    );
    assert!(mlx_summary.device_fit.is_some());
}

#[test]
fn test_enrich_summary_from_repo_tree_excludes_lora_ggufs_and_upgrades_generic_quant_hint() {
    const SHARD1_BYTES: u64 = 12_000_000_000;
    const SHARD2_BYTES: u64 = 8_000_000_000;
    const MMPROJ_BYTES: u64 = 900_000_000;
    const LORA_BYTES: u64 = 120_000_000;

    let mut summary = parse_hub_model_single_json(
        br#"{
            "id": "community/Qwen4-35B-A3B-4bit-GGUF",
            "gguf": {"architecture": "qwen4exp"},
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "4-bit", "qwen4_moe"],
            "siblings": []
        }"#,
    )
    .expect("parse generic 4bit GGUF list summary");
    assert_eq!(summary.quantization_hint.as_deref(), Some("4bit"));
    assert!(super::summary_needs_gguf_tree_sizing(&summary));

    let make_entry = |path: &str, size: u64| crate::types::RepoTreeEntry {
        entry_type: crate::types::TreeEntryType::File,
        oid: String::new(),
        size,
        path: path.to_owned(),
        lfs: None,
    };
    let tree_entries = vec![
        make_entry("lora-Q4_K_M.gguf", LORA_BYTES),
        make_entry("Qwen4-35B-A3B-lora-Q4_K_M.gguf", LORA_BYTES),
        make_entry("Qwen4-35B-A3B_lora_Q4_K_M.gguf", LORA_BYTES),
        make_entry("adapter_model-Q4_K_M.gguf", LORA_BYTES),
        make_entry(
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            SHARD1_BYTES,
        ),
        make_entry(
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            SHARD2_BYTES,
        ),
        make_entry("mmproj-BF16.gguf", MMPROJ_BYTES),
    ];

    super::enrich_summary_from_repo_tree(&mut summary, &tree_entries);
    assert_eq!(
        summary.quantization_hint.as_deref(),
        Some("UD-Q4_K_XL"),
        "generic 4bit hint must upgrade to selected canonical GGUF quant tag"
    );
    assert!(
        summary.tags.iter().any(|t| t == "gguf_quant:UD-Q4_K_XL"),
        "tags must include gguf_quant:UD-Q4_K_XL, got {:?}",
        summary.tags
    );
    assert_eq!(
        summary.estimated_disk_bytes,
        Some(SHARD1_BYTES + SHARD2_BYTES + MMPROJ_BYTES),
        "LoRA/adapter GGUFs must be excluded from tree sizing and selection"
    );
    assert!(!super::summary_needs_gguf_tree_sizing(&summary));

    // When only LoRA/adapter GGUFs exist, estimate_selected_gguf_tree_bytes returns None.
    let lora_only = vec![
        make_entry("lora-Q4_K_M.gguf", LORA_BYTES),
        make_entry("model-lora.gguf", LORA_BYTES),
        make_entry("model_lora.gguf", LORA_BYTES),
        make_entry("adapter_model.gguf", LORA_BYTES),
    ];
    assert_eq!(
        super::sizing::estimate_selected_gguf_tree_bytes(&lora_only, None),
        None
    );
}
