// verification-level: V5
//! Acceptance and regression tests for `L198`: late-2026 Hugging Face trending model compatibility
//! classification, structural looped-transformer rejection, single-file `.strata` rejection,
//! zero-collision `ArchRegistry` parity in `normalize_arch_token`, and low-bit/NVFP4 quantization.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::error::Error;

use flm_get::{
    FlmCompatibilityVerdict, HubModelSummary, HubSearchQuery, RepoTreeEntry, TreeEntryType,
    enrich_summary_from_config_json, normalize_arch_token, parse_hub_model_single_json,
    parse_hub_models_search_json,
    strata_pack::{CheckpointPackKind, classify_repo_checkpoint_kind},
};

fn tree_entry(path: &str, size: u64) -> RepoTreeEntry {
    RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: String::new(),
        size,
        path: path.to_owned(),
        lfs: None,
    }
}

#[test]
fn test_looped_transformers_rejected_structurally_without_hardcoding() -> Result<(), Box<dyn Error>>
{
    let payload = br#"[
        {
            "id": "thinkingmachines/Inkling-2-Mini",
            "downloads": 120000,
            "likes": 7051,
            "trendingScore": 980.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "inkling2_loop", "moe", "modelopt"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4000000000}],
            "config": {
                "model_type": "inkling2_loop",
                "architectures": ["Inkling2LoopForConditionalGeneration"]
            }
        },
        {
            "id": "sensenova/SenseNova-Loop-9B",
            "downloads": 45000,
            "likes": 931,
            "trendingScore": 820.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "sensenova_loop", "looped-transformer", "qwen3_5", "mhc"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4500000000}],
            "config": {
                "model_type": "sensenova_loop",
                "architectures": ["SenseNovaLoopForConditionalGeneration"]
            }
        },
        {
            "id": "generic-org/Synthetic-Recurrent-Model",
            "downloads": 1000,
            "likes": 50,
            "trendingScore": 100.0,
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "qwen3"],
            "siblings": [{"rfilename": "model.safetensors", "size": 2000000000}],
            "config": {
                "model_type": "novel_core_loop",
                "architectures": ["NovelCoreLoopForCausalLM"]
            }
        }
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let summaries = parse_hub_models_search_json(payload, &query)?;
    assert_eq!(summaries.len(), 3);
    for item in &summaries {
        if item.repo_id == "thinkingmachines/Inkling-2-Mini" {
            assert!(
                matches!(
                    item.compatibility,
                    FlmCompatibilityVerdict::Supported { ref arch }
                        | FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
                        if arch == "inkling2_loop"
                ),
                "SafeTensors/modelopt inkling2_loop must be supported, got {:?}",
                item.compatibility
            );
        } else if item.repo_id == "sensenova/SenseNova-Loop-9B" {
            assert!(
                matches!(
                    item.compatibility,
                    FlmCompatibilityVerdict::Supported { ref arch }
                        | FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
                        if arch == "sensenova_loop"
                ),
                "sensenova_loop must be supported in L207, got {:?}",
                item.compatibility
            );
        } else {
            assert!(
                matches!(
                    item.compatibility,
                    FlmCompatibilityVerdict::Unsupported { ref reason }
                        if reason.to_ascii_lowercase().contains("looped")
                ),
                "expected unknown looped transformer Unsupported for {}, got {:?}",
                item.repo_id,
                item.compatibility
            );
        }
    }

    // `compatible_only: true` must omit unknown looped transformers while retaining `inkling2_loop` & `sensenova_loop`.
    let compat_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let filtered = parse_hub_models_search_json(payload, &compat_query)?;
    let filtered_ids: Vec<&str> = filtered.iter().map(|m| m.repo_id.as_str()).collect();
    assert_eq!(
        filtered_ids,
        vec![
            "thinkingmachines/Inkling-2-Mini",
            "sensenova/SenseNova-Loop-9B"
        ],
        "unexpected compatible looped list: {filtered:?}"
    );

    // GGUF-only repo without config starts as InspectRequired, then transitions to
    // SupportedQuantized for `inkling2_loop` and `sensenova_loop`, while unknown looped GGUFs stay Unsupported.
    let gguf_raw = br#"{
        "id": "unsloth/Inkling-2-Mini-GGUF",
        "downloads": 4560000,
        "likes": 890,
        "pipeline_tag": "image-text-to-text",
        "tags": ["gguf", "unsloth", "moe", "base_model:thinkingmachines/Inkling-2-Mini"],
        "siblings": [
            {"rfilename": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "size": 9500000000}
        ]
    }"#;
    let mut gguf_summary = parse_hub_model_single_json(gguf_raw)?;
    assert_eq!(
        gguf_summary.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );
    enrich_summary_from_config_json(
        &mut gguf_summary,
        br#"{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}"#,
    );
    assert_eq!(
        gguf_summary.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 4,
        },
        "enriched inkling2_loop GGUF must be SupportedQuantized"
    );
    let mut other_loop_gguf = parse_hub_model_single_json(gguf_raw)?;
    enrich_summary_from_config_json(
        &mut other_loop_gguf,
        br#"{"model_type":"novel_core_loop","architectures":["NovelCoreLoopForCausalLM"]}"#,
    );
    assert!(
        matches!(
            other_loop_gguf.compatibility,
            FlmCompatibilityVerdict::Unsupported { ref reason }
                if reason.to_ascii_lowercase().contains("looped")
        ),
        "enriched unknown looped GGUF must remain Unsupported, got {:?}",
        other_loop_gguf.compatibility
    );
    Ok(())
}

#[test]
fn test_single_file_strata_archives_rejected_and_distinct_from_strata_pack()
-> Result<(), Box<dyn Error>> {
    // 1. Live single-file `.strata` repo for a looped model.
    let inkling_strata = br#"{
        "id": "strata-engine/Inkling-2-Mini-Strata",
        "downloads": 50000,
        "likes": 420,
        "pipeline_tag": "image-text-to-text",
        "tags": ["inkling2_loop", "strata", "looped-transformer"],
        "siblings": [
            {"rfilename": "Inkling-2-Mini-SQ-10.strata", "size": 4200000000},
            {"rfilename": "Inkling-2-Mini-SQ-20.strata", "size": 6800000000},
            {"rfilename": "README.md", "size": 4096}
        ],
        "config": {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"]
        }
    }"#;
    let summary = parse_hub_model_single_json(inkling_strata)?;
    assert!(
        matches!(
            summary.compatibility,
            FlmCompatibilityVerdict::Unsupported { .. }
        ),
        "expected Unsupported for Inkling-2-Mini-Strata, got {:?}",
        summary.compatibility
    );

    // 2. Even for a supported architecture (`qwen3`), single-file `.strata` archives must be
    // rejected explicitly rather than confused with multi-file `StrataPack` or `SafeTensors`.
    let qwen_strata = br#"{
        "id": "strata-engine/Qwen3-27B-Strata",
        "downloads": 12000,
        "likes": 150,
        "pipeline_tag": "text-generation",
        "tags": ["strata", "qwen3_5", "safetensors"],
        "siblings": [
            {"rfilename": "Qwen3-27B-SQ-15.strata", "size": 9100000000},
            {"rfilename": "config.json", "size": 2048}
        ],
        "config": {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"]
        }
    }"#;
    let qwen_summary = parse_hub_model_single_json(qwen_strata)?;
    assert!(
        matches!(
            qwen_summary.compatibility,
            FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains(".strata")
        ),
        "expected explicit .strata Unsupported reason, got {:?}",
        qwen_summary.compatibility
    );

    // 3. Structural repo-tree classifier must return `None` for `.strata` files while keeping
    // `Some(CheckpointPackKind::StrataPack)` for real multi-file packs.
    let single_file_tree = vec![
        tree_entry("Inkling-2-Mini-SQ-10.strata", 4_200_000_000),
        tree_entry("config.json", 2_048),
    ];
    assert_eq!(classify_repo_checkpoint_kind(&single_file_tree), None);

    let multi_file_pack = vec![
        tree_entry("index.txt", 128),
        tree_entry("native_experts.txt", 512),
        tree_entry("model-skeleton.gguf", 1_000_000),
        tree_entry("experts.bin", 4_000_000),
    ];
    assert_eq!(
        classify_repo_checkpoint_kind(&multi_file_pack),
        Some(CheckpointPackKind::StrataPack)
    );
    Ok(())
}

#[test]
fn test_dec_2026_supported_trending_models_and_nvfp4_rejection() -> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"Qwen/Qwen3.8-27B","downloads":4950000,"likes":22177,"pipeline_tag":"image-text-to-text","tags":["transformers","safetensors","qwen3_5"],"siblings":[{"rfilename":"model-00001-of-00012.safetensors","size":4500000000}],"config":{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}},
        {"id":"nvidia/Qwen3.8-27B-NVFP4-QAD","downloads":380000,"likes":1400,"pipeline_tag":"text-generation","tags":["safetensors","qwen3_5","NVFP4","nvfp4","8-bit","modelopt"],"siblings":[{"rfilename":"model-00001-of-00004.safetensors","size":4200000000}],"config":{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}},
        {"id":"llamaindex/OCRia-1","downloads":210000,"likes":950,"pipeline_tag":"image-text-to-text","tags":["transformers","safetensors","qwen3_5"],"siblings":[{"rfilename":"model.safetensors","size":8000000000}],"config":{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}},
        {"id":"inclusionAI/LingSante-3.1-flash","downloads":95000,"likes":620,"pipeline_tag":"text-generation","tags":["transformers","safetensors","bailing_hybrid","fp8"],"siblings":[{"rfilename":"model-00001-of-00020.safetensors","size":4800000000}],"config":{"model_type":"bailing_hybrid","architectures":["BailingMoeV3ForCausalLM"]}},
        {"id":"XingChen-AGI/Xing4.1-Preview","downloads":65000,"likes":510,"pipeline_tag":"text-generation","tags":["transformers","safetensors","Xing4.1-Preview"],"siblings":[{"rfilename":"model-00001-of-00040.safetensors","size":4900000000}],"config":{"model_type":"Xing4.1-Preview","architectures":["DeepseekV32ForCausalLM"]}},
        {"id":"ibm-granite/granite-docling-v2-2b","downloads":180000,"likes":740,"pipeline_tag":"image-text-to-text","tags":["transformers","safetensors","granite_docling","granite"],"siblings":[{"rfilename":"model.safetensors","size":4600000000}],"config":{"model_type":"granite_docling","architectures":["GraniteDoclingForConditionalGeneration"]}},
        {"id":"prism-ml/Ternary-Bonsai-2.5-27B-GGUF","gguf":{"architecture":"qwen35"},"downloads":793000,"likes":1200,"pipeline_tag":"text-generation","tags":["llama.cpp","gguf","ternary","base_model:Qwen/Qwen3.8-27B"],"siblings":[{"rfilename":"Ternary-Bonsai-2.5-27B-PTQ1_0.gguf","size":6500000000}]}
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let find = |id: &str| -> Result<FlmCompatibilityVerdict, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .ok_or_else(|| format!("missing {id}"))
    };

    assert_eq!(
        find("Qwen/Qwen3.8-27B")?,
        FlmCompatibilityVerdict::Supported {
            arch: "qwen3".to_owned(),
        }
    );
    assert!(
        matches!(
            find("nvidia/Qwen3.8-27B-NVFP4-QAD")?,
            FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("NVFP4")
        ),
        "SafeTensors NVFP4 checkpoint must be rejected as Unsupported"
    );
    assert_eq!(
        find("llamaindex/OCRia-1")?,
        FlmCompatibilityVerdict::Supported {
            arch: "qwen3".to_owned(),
        }
    );
    assert_eq!(
        find("inclusionAI/LingSante-3.1-flash")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "bailing".to_owned(),
            bits: 8,
        }
    );
    assert_eq!(
        find("XingChen-AGI/Xing4.1-Preview")?,
        FlmCompatibilityVerdict::Supported {
            arch: "deepseek".to_owned(),
        }
    );
    assert_eq!(
        find("ibm-granite/granite-docling-v2-2b")?,
        FlmCompatibilityVerdict::Supported {
            arch: "granite".to_owned(),
        }
    );
    assert_eq!(
        find("prism-ml/Ternary-Bonsai-2.5-27B-GGUF")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 1,
        }
    );
    Ok(())
}

#[test]
fn test_unimplemented_late_2026_models_never_falsely_claimed_supported()
-> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"baidu/ERNIE-5.5-Flash-Preview","pipeline_tag":"text-generation","tags":["transformers","safetensors","ernie5_5_moe","fp8"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"ernie5_5_moe","architectures":["Ernie5_5_MoeForCausalLM"]}},
        {"id":"KRAFTON/Raon-1-mini","pipeline_tag":"text-generation","tags":["transformers","safetensors","raon1_mini","mxfp8"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"raon1_mini","architectures":["Raon1MiniForCausalLM"]}},
        {"id":"nvidia/Nemotron-H-Omni-8B","pipeline_tag":"image-text-to-text","tags":["transformers","safetensors","nemotron_h_omni"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"nemotron_h_omni","architectures":["NemotronHOmniForConditionalGeneration"]}},
        {"id":"InfiX-ai/InfiX-V1-base","pipeline_tag":"text-generation","tags":["transformers","safetensors","infix_v1"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"infix_v1","architectures":["InfixV1ForCausalLM"]}},
        {"id":"Aleph-Alpha/Kolibri-1.1","pipeline_tag":"text-generation","tags":["vllm","safetensors","kolibri1_1"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"kolibri1_1","architectures":["Kolibri1_1ForCausalLM"]}},
        {"id":"allenai/olmicro-2.7b-base","pipeline_tag":"text-generation","tags":["transformers","safetensors","olmicro","olmo","gated-deltanet"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"olmicro","architectures":["OlmicroForCausalLM"]}},
        {"id":"microsoft/Aion-1.0-Instruct-2.3B","pipeline_tag":"text-generation","tags":["transformers","safetensors","aion_instruct"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"aion_instruct","architectures":["AionInstructForCausalLM"]}},
        {"id":"LiquidAI/LFM3-1.7B","pipeline_tag":"text-generation","tags":["transformers","safetensors","lfm3"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"lfm3","architectures":["Lfm3ForCausalLM"]}},
        {"id":"custom-org/Derived-From-Qwen3-Unimplemented","pipeline_tag":"text-generation","tags":["safetensors","base_model:Qwen/Qwen3.8-27B"],"siblings":[{"rfilename":"model.safetensors","size":1000000}],"config":{"model_type":"custom_novel_arch","architectures":["CustomNovelArchForCausalLM"]}}
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    assert_eq!(items.len(), 9);
    let supported_l208: &[(&str, &str)] = &[
        ("LiquidAI/LFM3-1.7B", "lfm3"),
        ("microsoft/Aion-1.0-Instruct-2.3B", "aion"),
        ("InfiX-ai/InfiX-V1-base", "infix"),
        ("Aleph-Alpha/Kolibri-1.1", "kolibri"),
        ("allenai/olmicro-2.7b-base", "olmicro"),
    ];
    for item in &items {
        if let Some(&(_, expected_arch)) = supported_l208
            .iter()
            .find(|&&(repo, _)| repo == item.repo_id)
        {
            assert_eq!(
                item.compatibility,
                FlmCompatibilityVerdict::Supported {
                    arch: expected_arch.to_owned(),
                },
                "{} is supported in L208",
                item.repo_id
            );
            continue;
        }
        if item.repo_id == "nvidia/Nemotron-H-Omni-8B" {
            assert!(
                matches!(
                    item.compatibility,
                    FlmCompatibilityVerdict::Unsupported { .. }
                ),
                "unimplemented Nemotron-H-Omni must fail closed as Unsupported, got {:?}",
                item.compatibility
            );
            continue;
        }
        assert_eq!(
            item.compatibility,
            FlmCompatibilityVerdict::InspectRequired,
            "unimplemented model {} must not be claimed Supported, got {:?}",
            item.repo_id,
            item.compatibility
        );
    }
    Ok(())
}

#[test]
fn test_normalize_arch_token_full_registry_coverage_and_no_false_collisions() {
    let expected_matches: &[(&str, &str)] = &[
        ("ernie4_5", "ernie4_5"),
        ("ernie4_5forcausallm", "ernie4_5"),
        ("ernie4_5_moe", "ernie4_5_moe"),
        ("ernie4_5_moeforcausallm", "ernie4_5_moe"),
        ("olmo", "olmo2"),
        ("olmo2", "olmo2"),
        ("olmoe", "olmoe"),
        ("granite", "granite"),
        ("granite_docling", "granite"),
        ("granitedoclingforconditionalgeneration", "granite"),
        ("granite_moe", "granite_moe"),
        ("granitemoesharedforcausallm", "granite_moe"),
        ("granite_hybrid", "granite_hybrid"),
        ("granitemoehybridforcausallm", "granite_hybrid"),
        ("cohere", "cohere2"),
        ("model_type:cohere", "cohere2"),
        ("cohere2", "cohere2"),
        ("cohereforcausallm", "cohere2"),
        ("cohere2moe", "cohere2_moe"),
        ("exaone", "exaone4"),
        ("exaone4", "exaone4"),
        ("exaone_moe", "exaone_moe"),
        ("minimax_m2", "minimax_m2"),
        ("minimaxm2forcausallm", "minimax_m2"),
        ("kimi_k3", "kimi_k3"),
        ("kimi_k2", "kimi_k3"),
        ("kimi_linear", "kimi_linear"),
        ("hunyuan_moe", "hunyuan_moe"),
        ("hunyuan_v1_moe", "hunyuan_moe"),
        ("jamba", "jamba"),
        ("falcon_h1", "falcon_h1"),
        ("falcon_mamba", "falcon_h1"),
        ("mamba2", "mamba2"),
        ("mamba", "mamba2"),
        ("rwkv6", "rwkv6"),
        ("finch", "rwkv6"),
        ("rwkv7", "rwkv7"),
        ("arwkv7", "rwkv7"),
        ("goose", "rwkv7"),
        ("dots1", "dots1"),
        ("dots1forcausallm", "dots1"),
        ("seed_oss", "seed_oss"),
        ("seed-oss", "seed_oss"),
        ("plamo2", "plamo2"),
        ("plamo3forcausallm", "plamo2"),
        ("gpt_oss", "gpt_oss"),
        ("qwen3_next", "qwen3_next"),
        ("qwen3nextforcausallm", "qwen3_next"),
        ("bitnet", "bitnet"),
        ("phimoe", "phimoe"),
        ("glm4", "glm4"),
        ("chatglm", "glm4"),
        ("smollm3", "smollm3"),
        ("gigachat4", "gigachat4"),
        ("gigachat4forcausallm", "gigachat4"),
        ("olmicro", "olmicro"),
        ("infix_v1", "infix"),
        ("kolibri1_1", "kolibri"),
        ("aion_instruct", "aion"),
    ];

    for &(token, arch) in expected_matches {
        assert_eq!(
            normalize_arch_token(token),
            Some(arch),
            "expected normalize_arch_token('{token}') == Some('{arch}')"
        );
    }

    let must_not_match: &[&str] = &[
        "baidu/ernie-4.5-0.3b-pt",
        "allenai/olmo-2-1124-7b",
        "allenai/olmoe-1b-7b-0924",
        "cohereforai/c4ai-command-r-plus",
        "coherelabs/c4ai-command-a-03-2025",
        "lgai-exaone/exaone-4.0-32b",
        "openai/gpt-oss-20b",
        "microsoft/bitnet-b1.58-2b-4t",
        "ai-sage/gigachat4-37b-a4b",
        "xylolabs/gigachat4-37b-a4b-mlx-4bit",
        "ai-sage/gigachat4-37b-a4b-gguf",
        "allenai/olmicro-2.7b-base",
        "ernie5_5_moe",
        "ernie5_5_moeforcausallm",
        "baidu/ernie-5.5-flash-preview",
        "coherelabs/tiny-aya-3b",
        "org/command-agent-7b",
        "lgai-exaone/exaone-5.0-32b",
        "minimax/minimax-speech-02",
        "moonshotai/kimi-audio-7b",
        "tencent/hunyuan-video",
        "org/dots10-7b",
        "org/goose-agent",
        "org/finch-tools",
        "org/falcon-7b",
        "org/vision-mamba",
        "llama.cpp",
        "raon1_mini",
        "nemotron_h_omni",
        "nemotronhomniforconditionalgeneration",
        "nvidia/nemotron-h-omni-8b",
        "gigachat3",
    ];

    for &token in must_not_match {
        assert_eq!(
            normalize_arch_token(token),
            None,
            "'{token}' is not a declared architecture name"
        );
    }
    assert_eq!(normalize_arch_token("inkling2_loop"), Some("inkling2_loop"));
}

#[test]
fn test_l198_glm47_flash_glm53_flash_mhc_and_ling32_air_compat() -> Result<(), Box<dyn Error>> {
    assert_eq!(normalize_arch_token("glm4_moe_lite"), Some("deepseek"));
    assert_eq!(
        normalize_arch_token("glm4moeliteforcausallm"),
        Some("deepseek")
    );
    assert_eq!(normalize_arch_token("bailing_moe_v3_vl"), Some("bailing"));
    assert_eq!(
        normalize_arch_token("bailingmoev3vlforconditionalgeneration"),
        Some("bailing")
    );
    assert_eq!(normalize_arch_token("glm5_next"), Some("glm5_next"));
    assert_eq!(normalize_arch_token("glm5_next_text"), Some("glm5_next"));
    assert_eq!(
        normalize_arch_token("glm5nextforconditionalgeneration"),
        Some("glm5_next")
    );

    let payload = br#"[
        {
            "id": "zai-org/GLM-4.7-Flash",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "glm4_moe_lite"],
            "siblings": [{"rfilename": "model-00001-of-00008.safetensors", "size": 4000000000}],
            "config": {"model_type": "glm4_moe_lite", "architectures": ["Glm4MoeLiteForCausalLM"]}
        },
        {
            "id": "zai-org/GLM-5.3-Flash",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "glm5_next", "fp8"],
            "siblings": [{"rfilename": "model-00001-of-00064.safetensors", "size": 5000000000}],
            "config": {"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}
        },
        {
            "id": "inclusionAI/Ling-3.2-air",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "bailing_moe_v3_vl", "fp8"],
            "siblings": [{"rfilename": "model-00001-of-00024.safetensors", "size": 5000000000}],
            "config": {"model_type": "bailing_moe_v3_vl", "architectures": ["BailingMoeV3VLForConditionalGeneration"]}
        }
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let find = |id: &str| -> Result<FlmCompatibilityVerdict, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .ok_or_else(|| format!("missing {id}"))
    };

    assert_eq!(
        find("zai-org/GLM-4.7-Flash")?,
        FlmCompatibilityVerdict::Supported {
            arch: "deepseek".to_owned(),
        }
    );
    assert_eq!(
        find("zai-org/GLM-5.3-Flash")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "glm5_next".to_owned(),
            bits: 8,
        }
    );
    assert_eq!(
        find("inclusionAI/Ling-3.2-air")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "bailing".to_owned(),
            bits: 8,
        }
    );

    let compat_only = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let runnable = parse_hub_models_search_json(payload, &compat_only)?;
    let runnable_ids: Vec<&str> = runnable.iter().map(|m| m.repo_id.as_str()).collect();
    assert!(runnable_ids.contains(&"zai-org/GLM-4.7-Flash"));
    assert!(runnable_ids.contains(&"inclusionAI/Ling-3.2-air"));
    assert!(runnable_ids.contains(&"zai-org/GLM-5.3-Flash"));
    Ok(())
}

#[test]
fn test_l200_inkling2_loop_gguf_supported_while_safetensors_and_other_loops_unsupported()
-> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"unsloth/Inkling-2-Mini-GGUF","downloads":50000,"likes":1200,"trendingScore":910.0,"pipeline_tag":"text-generation","tags":["gguf","inkling2_loop","looped-transformer","moe"],"siblings":[{"rfilename":"Inkling-2-Mini-UD-Q4_K_M.gguf","size":16610000000}],"config":{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}},
        {"id":"thinkingmachines/Inkling-2-Mini","downloads":120000,"likes":7051,"trendingScore":980.0,"pipeline_tag":"image-text-to-text","tags":["transformers","safetensors","inkling2_loop","moe","modelopt"],"siblings":[{"rfilename":"model-00001-of-00004.safetensors","size":4000000000}],"config":{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}},
        {"id":"sensenova/SenseNova-Loop-9B-GGUF","downloads":15000,"likes":300,"trendingScore":400.0,"pipeline_tag":"text-generation","tags":["gguf","sensenova_loop","looped-transformer"],"siblings":[{"rfilename":"SenseNova-Loop-9B-Q4_K_M.gguf","size":5800000000}],"config":{"model_type":"sensenova_loop","architectures":["SenseNovaLoopForConditionalGeneration"]}},
        {"id":"generic-org/Synthetic-Recurrent-Model-GGUF","downloads":500,"likes":20,"trendingScore":50.0,"pipeline_tag":"text-generation","tags":["gguf"],"siblings":[{"rfilename":"model-Q4_K_M.gguf","size":2000000000}],"config":{"model_type":"novel_core_loop","architectures":["NovelCoreLoopForCausalLM"]}}
    ]"#;
    let all_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &all_query)?;
    let verdict = |id: &str| -> Result<FlmCompatibilityVerdict, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .ok_or_else(|| format!("missing {id}"))
    };
    assert!(matches!(
        verdict("unsloth/Inkling-2-Mini-GGUF")?,
        FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
            | FlmCompatibilityVerdict::Supported { ref arch }
            if arch == "inkling2_loop"
    ));
    assert!(matches!(
        verdict("thinkingmachines/Inkling-2-Mini")?,
        FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
            | FlmCompatibilityVerdict::Supported { ref arch }
            if arch == "inkling2_loop"
    ));
    assert_eq!(
        verdict("sensenova/SenseNova-Loop-9B-GGUF")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "sensenova_loop".to_owned(),
            bits: 4,
        }
    );
    assert!(matches!(
        verdict("generic-org/Synthetic-Recurrent-Model-GGUF")?,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));

    let compat_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let runnable = parse_hub_models_search_json(payload, &compat_query)?;
    let ids: Vec<&str> = runnable.iter().map(|m| m.repo_id.as_str()).collect();
    assert!(ids.contains(&"unsloth/Inkling-2-Mini-GGUF"));
    assert!(ids.contains(&"thinkingmachines/Inkling-2-Mini"));
    assert!(ids.contains(&"sensenova/SenseNova-Loop-9B-GGUF"));
    assert_eq!(ids.len(), 3);
    Ok(())
}

#[test]
fn test_l200_inkling2_loop_fail_closed_safetensors_and_stray_gguf_tag_regressions()
-> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"org/Inkling-Bare-Tag-No-Config","downloads":1200,"likes":50,"pipeline_tag":"text-generation","tags":["safetensors","inkling2_loop"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}]},
        {"id":"org/Inkling2-Loop","downloads":1100,"likes":45,"pipeline_tag":"text-generation","tags":[],"siblings":[{"rfilename":"model.safetensors","size":4000000000}]},
        {"id":"org/Inkling-SafeTensors-Stray-Gguf-Tag","downloads":1000,"likes":40,"pipeline_tag":"text-generation","tags":["safetensors","gguf"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}],"config":{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}},
        {"id":"org/Inkling-SafeTensors-Plus-Lora-Gguf","downloads":900,"likes":35,"pipeline_tag":"text-generation","tags":["safetensors","gguf"],"siblings":[{"rfilename":"model.safetensors","size":4000000000},{"rfilename":"lora.gguf","size":120000000}],"config":{"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]}},
        {"id":"org/SenseNova-Bare-Tag-No-Config","downloads":800,"likes":30,"pipeline_tag":"text-generation","tags":["safetensors","sensenova_loop"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}]},
        {"id":"unsloth/Inkling-2-Mini-GGUF","gguf":{"architecture":"inkling2_loop"},"downloads":50000,"likes":1200,"pipeline_tag":"text-generation","tags":["gguf","inkling2_loop"],"siblings":[{"rfilename":"Inkling-2-Mini-UD-Q4_K_M.gguf","size":16610000000}]},
        {"id":"community/Inkling-2-Mini-GGUF-ListHit","gguf":{"architecture":"inkling2_loop"},"downloads":5000,"likes":120,"pipeline_tag":"text-generation","tags":["gguf","inkling2_loop"],"siblings":[]}
    ]"#;

    let all_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &all_query)?;
    let verdict = |id: &str| -> Result<FlmCompatibilityVerdict, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .ok_or_else(|| format!("missing {id}"))
    };

    // A name or a free-form tag is not evidence of an architecture.
    for undeclared_id in [
        "org/Inkling-Bare-Tag-No-Config",
        "org/Inkling2-Loop",
        "org/SenseNova-Bare-Tag-No-Config",
    ] {
        assert_eq!(
            verdict(undeclared_id)?,
            FlmCompatibilityVerdict::InspectRequired,
            "{undeclared_id}"
        );
    }

    for supported_st_id in [
        "org/Inkling-SafeTensors-Stray-Gguf-Tag",
        "org/Inkling-SafeTensors-Plus-Lora-Gguf",
    ] {
        let v = verdict(supported_st_id)?;
        assert_eq!(
            v,
            FlmCompatibilityVerdict::Supported {
                arch: "inkling2_loop".to_owned(),
            },
            "SafeTensors inkling2_loop {supported_st_id} must be Supported, got {v:?}"
        );
    }

    assert_eq!(
        verdict("unsloth/Inkling-2-Mini-GGUF")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        verdict("community/Inkling-2-Mini-GGUF-ListHit")?,
        FlmCompatibilityVerdict::Supported {
            arch: "inkling2_loop".to_owned(),
        }
    );

    let compat_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let runnable = parse_hub_models_search_json(payload, &compat_query)?;
    let runnable_ids: Vec<&str> = runnable.iter().map(|m| m.repo_id.as_str()).collect();
    assert!(runnable_ids.contains(&"unsloth/Inkling-2-Mini-GGUF"));
    assert!(runnable_ids.contains(&"community/Inkling-2-Mini-GGUF-ListHit"));
    assert!(runnable_ids.contains(&"org/SenseNova-Bare-Tag-No-Config"));
    assert_eq!(runnable_ids.len(), 7);
    Ok(())
}

#[test]
fn test_l201_gigachat4_supported_and_unknown_gated_norm_rejected() -> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"ai-sage/GigaChat4-37B-A4B","downloads":120000,"likes":850,"pipeline_tag":"text-generation","tags":["safetensors","gigachat4","fp8"],"siblings":[{"rfilename":"model-00001-of-00008.safetensors"}],"config":{"model_type":"gigachat4","architectures":["GigaChat4ForCausalLM"],"norm_type":"GatedNorm"}},
        {"id":"ai-sage/GigaChat4-37B-A4B-BF16","downloads":40000,"likes":300,"pipeline_tag":"text-generation","tags":["safetensors","gigachat4","bf16"],"siblings":[{"rfilename":"model-00001-of-00016.safetensors"}],"config":{"model_type":"gigachat4","architectures":["GigaChat4ForCausalLM"],"norm_type":"GatedNorm"}},
        {"id":"Xylolabs/GigaChat4-37B-A4B-MLX-4bit","downloads":25000,"likes":180,"pipeline_tag":"text-generation","tags":["safetensors","mlx","gigachat4"],"safetensors":{"total":37471467328,"parameters":{"U32":37443993600,"BF16":27473728}},"siblings":[{"rfilename":"model-00001-of-00005.safetensors"}],"config":{"model_type":"gigachat4","architectures":["GigaChat4ForCausalLM"],"norm_type":"GatedNorm","quantization":{"bits":4}}},
        {"id":"ai-sage/GigaChat4-37B-A4B-GGUF","gguf":{"architecture":"gigachat4"},"downloads":60000,"likes":420,"pipeline_tag":"text-generation","tags":["gguf","gigachat4"],"siblings":[{"rfilename":"GigaChat4-37B-A4B-Q4_K_M.gguf","size":21500000000}]},
        {"id":"unknown-org/Novel-GatedNorm-7B","downloads":5000,"likes":90,"pipeline_tag":"text-generation","tags":["safetensors","novel_arch"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"novel_arch","architectures":["NovelArchForCausalLM"],"norm_type":"GatedNorm"}},
        {"id":"custom-org/Qwen3-GatedNorm-Fork-8B","downloads":1200,"likes":30,"pipeline_tag":"text-generation","tags":["safetensors","qwen3"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"norm_type":"GatedNorm"}}
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let find = |id: &str| -> Result<&HubModelSummary, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .ok_or_else(|| format!("missing {id}"))
    };
    assert_eq!(
        find("ai-sage/GigaChat4-37B-A4B")?.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gigachat4".to_owned(),
            bits: 8,
        }
    );
    assert_eq!(
        find("ai-sage/GigaChat4-37B-A4B-BF16")?.compatibility,
        FlmCompatibilityVerdict::Supported {
            arch: "gigachat4".to_owned(),
        }
    );
    let mlx4 = find("Xylolabs/GigaChat4-37B-A4B-MLX-4bit")?;
    assert_eq!(
        mlx4.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gigachat4".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(mlx4.parameter_count, Some(37_471_467_328));
    assert_eq!(mlx4.estimated_disk_bytes, Some(20_649_143_936));
    assert_eq!(mlx4.formatted_quantization().as_deref(), Some("4-bit"));
    assert!(
        matches!(
            find("ai-sage/GigaChat4-37B-A4B-GGUF")?.compatibility,
            FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("GGUF")
        ),
        "GGUF-only gigachat4 repos must be rejected as Unsupported until GGUF loader exists"
    );
    for rejected in [
        "unknown-org/Novel-GatedNorm-7B",
        "custom-org/Qwen3-GatedNorm-Fork-8B",
    ] {
        let verdict = &find(rejected)?.compatibility;
        assert!(
            matches!(verdict, FlmCompatibilityVerdict::Unsupported { reason } if reason.contains("GatedNorm")),
            "expected GatedNorm Unsupported for {rejected}, got {verdict:?}"
        );
    }
    let compat_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let runnable_ids: Vec<String> = parse_hub_models_search_json(payload, &compat_query)?
        .into_iter()
        .map(|m| m.repo_id)
        .collect();
    assert_eq!(runnable_ids.len(), 3);
    assert!(
        !runnable_ids
            .iter()
            .any(|id| id.contains("GatedNorm") || id.ends_with("-GGUF"))
    );

    let mut enriched = parse_hub_model_single_json(
        br#"{"id":"mystery-org/Unknown-Model-7B","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}]}"#,
    )?;
    assert_eq!(
        enriched.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );
    enrich_summary_from_config_json(
        &mut enriched,
        br#"{"model_type":"other_model","architectures":["OtherForCausalLM"],"norm_type":"GatedNorm"}"#,
    );
    assert!(matches!(
        enriched.compatibility,
        FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("GatedNorm")
    ));
    Ok(())
}

#[test]
fn test_l201_mlx_arbitrary_bit_widths_and_disk_size_estimates() -> Result<(), Box<dyn Error>> {
    let payload = br#"[
        {"id":"lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit","pipeline_tag":"text-generation","tags":["safetensors","mlx","qwen3_moe","base_model:Qwen/Qwen3.6-35B-A3B-4bit"],"safetensors":{"total":35107181936,"parameters":{"U32":34659450880,"BF16":447731056}},"siblings":[{"rfilename":"model-00001-of-00006.safetensors"}],"config":{"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"],"quantization":{"bits":6}}},
        {"id":"lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit-Fallback","pipeline_tag":"text-generation","tags":["safetensors","mlx","qwen3_moe"],"siblings":[{"rfilename":"model-00001-of-00006.safetensors"}],"config":{"model_type":"qwen3"}},
        {"id":"mlx-community/gemma-4-26b-a4b-it-8bit","pipeline_tag":"image-text-to-text","tags":["safetensors","mlx","gemma4"],"safetensors":{"total":25805936206,"parameters":{"U32":25235685376,"BF16":570250830}},"siblings":[{"rfilename":"model-00001-of-00006.safetensors"}],"config":{"model_type":"gemma4","architectures":["Gemma4ForConditionalGeneration"],"quantization":{"bits":8}}},
        {"id":"mlx-community/gemma-4-26b-a4b-it-8bit-Fallback","pipeline_tag":"image-text-to-text","tags":["safetensors","mlx","gemma4"],"siblings":[{"rfilename":"model-00001-of-00006.safetensors"}],"config":{"model_type":"gemma4"}},
        {"id":"mlx-community/GLM-4.7-Flash-6bit","pipeline_tag":"text-generation","tags":["safetensors","mlx","glm4_moe_lite","base_model:zai-org/GLM-4.7-Flash-4bit"],"safetensors":{"total":29900000000,"parameters":{"U32":29500000000,"BF16":400000000}},"siblings":[{"rfilename":"model-00001-of-00005.safetensors"}],"config":{"model_type":"glm4_moe_lite","architectures":["Glm4MoeLiteForCausalLM"]}},
        {"id":"mlx-community/Qwen3-8B-MLX-2bit","pipeline_tag":"text-generation","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}},
        {"id":"mlx-community/Qwen3-8B-MLX-3bit","pipeline_tag":"text-generation","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}},
        {"id":"mlx-community/Qwen3-8B-MLX-5bit","pipeline_tag":"text-generation","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}},
        {"id":"org/Qwen3-8B-CfgBitsOnly","pipeline_tag":"text-generation","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","quantization":{"bits":5}}},
        {"id":"org/Qwen3-8B-16bit-NoCollision","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}},
        {"id":"org/Qwen3-8B-32bit-NoCollision","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}}
    ]"#;
    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let find = |id: &str| -> Result<&HubModelSummary, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .ok_or_else(|| format!("missing {id}"))
    };

    let quant_cases: &[(&str, &str, &str, u8, u64)] = &[
        (
            "lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit",
            "6bit",
            "qwen3_moe",
            6,
            28_969_617_325,
        ),
        (
            "lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit-Fallback",
            "6bit",
            "qwen3",
            6,
            28_350_000_000,
        ),
        (
            "mlx-community/gemma-4-26b-a4b-it-8bit",
            "8bit",
            "gemma4",
            8,
            27_637_971_305,
        ),
        (
            "mlx-community/gemma-4-26b-a4b-it-8bit-Fallback",
            "8bit",
            "gemma4",
            8,
            27_300_000_000,
        ),
        (
            "mlx-community/GLM-4.7-Flash-6bit",
            "6bit",
            "deepseek",
            6,
            24_695_000_000,
        ),
        (
            "mlx-community/Qwen3-8B-MLX-2bit",
            "2bit",
            "qwen3",
            2,
            2_480_000_000,
        ),
        (
            "mlx-community/Qwen3-8B-MLX-3bit",
            "3bit",
            "qwen3",
            3,
            3_520_000_000,
        ),
        (
            "mlx-community/Qwen3-8B-MLX-5bit",
            "5bit",
            "qwen3",
            5,
            5_520_000_000,
        ),
        (
            "org/Qwen3-8B-CfgBitsOnly",
            "5bit",
            "qwen3",
            5,
            5_520_000_000,
        ),
    ];
    for &(id, hint, arch, bits, expected_bytes) in quant_cases {
        let entry = find(id)?;
        assert_eq!(entry.quantization_hint.as_deref(), Some(hint), "repo={id}");
        assert_eq!(
            entry.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: arch.to_owned(),
                bits,
            },
            "repo={id}"
        );
        assert!(
            entry.compatibility.badge().contains(&format!("{bits}-bit")),
            "repo={id}"
        );
        assert_eq!(
            entry.estimated_disk_bytes,
            Some(expected_bytes),
            "repo={id}"
        );
    }
    assert_eq!(
        find("mlx-community/gemma-4-26b-a4b-it-8bit")?
            .formatted_quantization()
            .as_deref(),
        Some("8-bit")
    );
    for unquantized_id in [
        "org/Qwen3-8B-16bit-NoCollision",
        "org/Qwen3-8B-32bit-NoCollision",
    ] {
        let entry = find(unquantized_id)?;
        assert_eq!(entry.quantization_hint, None, "repo={unquantized_id}");
        assert_eq!(
            entry.compatibility,
            FlmCompatibilityVerdict::Supported {
                arch: "qwen3".to_owned(),
            },
            "repo={unquantized_id}"
        );
        assert_eq!(
            entry.estimated_disk_bytes,
            Some(16_000_000_000),
            "repo={unquantized_id}"
        );
    }
    Ok(())
}

#[test]
fn test_l201_strict_quant_gigachat4_flags_enrichment_downgrade_and_exact_mlx_sizing()
-> Result<(), Box<dyn Error>> {
    // 1. SafeTensors NVFP4 (via config), invalid MLX affine group_size / packing, and invalid gigachat4 flags.
    let bad_configs: &[(&str, &str)] = &[
        (
            r#"{"id":"org/Qwen3-8B-NVFP4Cfg","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","quantization_config":{"quant_algo":"NVFP4"}}}"#,
            "NVFP4",
        ),
        (
            r#"{"id":"org/Qwen3-8B-BadGs16","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","quantization":{"mode":"affine","bits":4,"group_size":16}}}"#,
            "group_size=16",
        ),
        (
            r#"{"id":"org/Qwen3-8B-BadOverrideGs","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","quantization":{"mode":"affine","bits":4,"group_size":64,"lm_head":{"mode":"affine","bits":4,"group_size":256}}}}"#,
            "group_size=256",
        ),
        (
            r#"{"id":"org/GC4-BadNorm","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat-4","norm_type":"RMSNorm"}}"#,
            "norm_type",
        ),
        (
            r#"{"id":"org/GC4-BadLayerNorm","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat_4","norm_type":"GatedNorm","layernorm_type":"post_only"}}"#,
            "layernorm_type",
        ),
        (
            r#"{"id":"org/GC4-BadLinearAttn","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","norm_type":"GatedNorm","linear_attention_type":"Mamba2"}}"#,
            "linear_attention_type",
        ),
        (
            r#"{"id":"org/GC4-SharedSigmoid","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","use_shared_expert_sigmoid":true}}"#,
            "use_shared_expert_sigmoid",
        ),
        (
            r#"{"id":"org/GC4-TiedEmbed","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","tie_word_embeddings":true}}"#,
            "tie_word_embeddings",
        ),
        (
            r#"{"id":"org/GC4-NoShortConv","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","linear_use_short_conv":false}}"#,
            "linear_use_short_conv",
        ),
        (
            r#"{"id":"org/GC4-BadNGroup","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","n_group":8}}"#,
            "n_group",
        ),
        (
            r#"{"id":"org/GC4-BadTopkGroup","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","topk_group":4}}"#,
            "topk_group",
        ),
    ];
    for &(raw_json, expected_substr) in bad_configs {
        let summary = parse_hub_model_single_json(raw_json.as_bytes())?;
        assert!(
            matches!(
                summary.compatibility,
                FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains(expected_substr)
            ),
            "expected Unsupported containing '{expected_substr}' for {}, got {:?}",
            summary.repo_id,
            summary.compatibility
        );
    }

    // 2. `gigachat4` with valid flags remains Supported, and `enrich_summary_from_config_json`
    // unconditionally downgrades listed `Supported` matches when config.json has unsupported flags.
    let valid_flags = parse_hub_model_single_json(
        br#"{"id":"org/GigaChat-4-37B","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4","norm_type":"GatedNorm","layernorm_type":"pre_post","linear_attention_type":"GigaChat4GatedDeltaNet","use_shared_expert_sigmoid":false,"tie_word_embeddings":false,"linear_use_short_conv":true,"n_group":1,"topk_group":1}}"#,
    )?;
    assert_eq!(
        valid_flags.compatibility,
        FlmCompatibilityVerdict::Supported {
            arch: "gigachat4".to_owned(),
        }
    );
    let mut listed_supported = parse_hub_model_single_json(
        br#"{"id":"ai-sage/GigaChat4-37B-A4B-Custom","tags":["safetensors"],"siblings":[{"rfilename":"m.safetensors"}],"config":{"model_type":"gigachat4"}}"#,
    )?;
    assert_eq!(
        listed_supported.compatibility,
        FlmCompatibilityVerdict::Supported {
            arch: "gigachat4".to_owned(),
        }
    );
    enrich_summary_from_config_json(
        &mut listed_supported,
        br#"{"model_type":"gigachat4","tie_word_embeddings":true}"#,
    );
    assert!(
        matches!(
            listed_supported.compatibility,
            FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("tie_word_embeddings")
        ),
        "enrich must downgrade a listed Supported to Unsupported: {:?}",
        listed_supported.compatibility
    );

    // 3. Exact MLX affine group_size={32,64,128} formula + real GigaChat4-37B-A4B-4bit mixed-precision sizing (~22.29 GB).
    for (gs, expected_bytes) in [
        (32u32, 625_000_000u64),
        (64u32, 562_500_000u64),
        (128u32, 531_250_000u64),
    ] {
        let raw = format!(
            r#"{{"id":"mlx-community/Qwen3-1B-4bit","tags":["safetensors","mlx"],"siblings":[{{"rfilename":"m.safetensors"}}],"config":{{"model_type":"qwen3","quantization":{{"mode":"affine","bits":4,"group_size":{gs}}}}}}}"#
        );
        let s = parse_hub_model_single_json(raw.as_bytes())?;
        assert_eq!(s.estimated_disk_bytes, Some(expected_bytes), "gs={gs}");
    }

    let real_cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/gigachat4-37b-a4b-4bit/config.json");
    if real_cfg_path.is_file() {
        let cfg_str = std::fs::read_to_string(&real_cfg_path)?;
        let hub_json = format!(
            r#"{{"id":"Xylolabs/GigaChat4-37B-A4B-MLX-4bit","tags":["safetensors","mlx","gigachat4"],"safetensors":{{"total":37471467328,"parameters":{{"U32":37443993600,"BF16":27473728}}}},"siblings":[{{"rfilename":"model-00001-of-00005.safetensors"}}],"config":{cfg_str}}}"#
        );
        let real_summary = parse_hub_model_single_json(hub_json.as_bytes())?;
        assert_eq!(
            real_summary.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "gigachat4".to_owned(),
                bits: 4,
            }
        );
        let est = real_summary
            .estimated_disk_bytes
            .expect("GigaChat4 mixed-precision disk estimate");
        let actual: u64 = 22_286_232_120;
        let diff_pct = est.abs_diff(actual).saturating_mul(100).div_euclid(actual);
        assert!(
            diff_pct <= 2,
            "GigaChat4 mixed-precision estimate {est} must be within 2% of actual {actual} ({diff_pct}%)"
        );
    }
    Ok(())
}
