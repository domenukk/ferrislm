// verification-level: V5
//! Gate R behavioral acceptance tests for `flm-get` empirical discovery fixes:
//! 1. `Edge0-35B-A3B-preview` & `Edge0-8B-A1B-preview` list + config enrichment not falsely rejected
//!    as PEFT/LoRA adapters while genuine adapters remain rejected.
//! 2. Raw `<style>` / `<script>` / `<svg>` blocks and CSS-rule lines stripped from model cards.
//! 3. Late-2026 unimplemented architectures (`qwen4*`, `minicpm5*`, `deepseek_v41*`) and `PQ2_0`
//!    custom ternary GGUF quants rejected, while `StrataPack` `NVFP4`/`q3k` and `SafeTensors`/`modelopt`
//!    `inkling2_loop` checkpoints are supported.
//! 4. Multi-commit Git LFS `usedStorage` bloat bypassed in favor of `safetensors.parameters` and
//!    quantized parameter estimates.
//! 5. Jargon-free streamed fit badge, `StrataPack` streaming fit across 8.5G/16G/51G budgets,
//!    active-parameter resident MoE throughput estimates, and quantization bandwidth efficiency.
//! 6. Expanded first-party short aliases in `resolve_short_alias`.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::error::Error;

use flm_get::{
    DeviceFitSummary, FlmCompatibilityVerdict, HubModelSummary, HubSearchQuery, OptimalRankContext,
    enrich_summary_from_config_json, extract_model_card_summary, format_compact_fit_label,
    normalize_arch_token, parse_hub_model_single_json, parse_hub_models_search_json,
    resolve_short_alias, score_model_optimal,
};

const TEST_NOW_EPOCH_SECS: i64 = 1_796_342_400; // 2026-12-04T00:00:00Z
const GIB: u64 = 1_024 * 1_024 * 1_024;
const BUDGET_4_GIB: u64 = 4 * GIB;
const BUDGET_8_5_GIB: u64 = 9_126_805_504; // 8.5 GiB
const BUDGET_16_GIB: u64 = 16 * GIB;
const BUDGET_51_GIB: u64 = 51 * GIB;
const STRATA_RESIDENT_MB: u64 = 7_680;

fn find_mut<'a>(
    list: &'a mut [HubModelSummary],
    id: &str,
) -> Result<&'a mut HubModelSummary, String> {
    list.iter_mut()
        .find(|m| m.repo_id == id)
        .ok_or_else(|| format!("missing {id}"))
}

#[test]
fn gate_r_edge0_list_and_enrich_not_rejected_as_peft_lora_while_real_adapters_rejected()
-> Result<(), Box<dyn Error>> {
    let list_payload = br#"[
        {
            "id": "Edge0/Edge0-35B-A3B-preview",
            "config": {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"]},
            "downloads": 85000,
            "likes": 1900,
            "trendingScore": 420.0,
            "pipeline_tag": "image-text-to-text",
            "tags": [
                "safetensors", "mlx", "4-bit", "edge0", "prerouter", "shards:4",
                "lora", "base_model:adapter:Qwen/Qwen3.5-35B-A3B"
            ],
            "safetensors": {
                "total": 34700000000,
                "parameters": {"U32": 34000000000, "BF16": 700000000}
            },
            "siblings": []
        },
        {
            "id": "Edge0/Edge0-8B-A1B-preview",
            "config": {"architectures": ["BailingMoeV3ForCausalLM"]},
            "downloads": 62000,
            "likes": 1150,
            "trendingScore": 310.0,
            "pipeline_tag": "text-generation",
            "tags": [
                "safetensors", "mlx", "4-bit", "lora",
                "base_model:adapter:Qwen/Qwen3-8B-Base"
            ],
            "safetensors": {
                "total": 8000000000,
                "parameters": {"U32": 7800000000, "BF16": 200000000}
            },
            "siblings": []
        },
        {
            "id": "harness-hub/Qwen3.8-27B-pi-adapted",
            "downloads": 95000,
            "likes": 880,
            "trendingScore": 999.0,
            "pipeline_tag": "image-text-to-text",
            "tags": [
                "peft", "safetensors", "lora",
                "base_model:Qwen/Qwen3.8-27B",
                "base_model:adapter:Qwen/Qwen3.8-27B"
            ],
            "siblings": []
        },
        {
            "id": "poseljacob/Inkling-2-Mini-tweet-v5",
            "downloads": 500,
            "likes": 12,
            "trendingScore": 40.0,
            "pipeline_tag": "text-generation",
            "tags": [
                "peft", "safetensors", "lora",
                "base_model:adapter:thinkingmachines/Inkling-2-Mini"
            ],
            "safetensors": {
                "total": 18000000,
                "parameters": {"BF16": 18000000}
            },
            "siblings": [
                {"rfilename": "adapter_config.json", "size": 1024},
                {"rfilename": "adapter_model.safetensors", "size": 36000000}
            ]
        }
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 10,
        ..HubSearchQuery::default()
    };
    let mut items = parse_hub_models_search_json(list_payload, &query)?;

    {
        let edge35 = find_mut(&mut items, "Edge0/Edge0-35B-A3B-preview")?;
        assert_eq!(
            edge35.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "qwen3_moe".to_owned(),
                bits: 4,
            },
            "Edge0-35B list hit must not be falsely rejected as PEFT/LoRA"
        );
        enrich_summary_from_config_json(
            edge35,
            br#"{"model_type":"qwen3_moe","max_position_embeddings":262144,"quantization":{"bits":4,"group_size":64}}"#,
        );
        assert_eq!(
            edge35.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "qwen3_moe".to_owned(),
                bits: 4,
            },
            "Edge0-35B must remain SupportedQuantized after config.json enrichment"
        );
    }

    {
        let edge8 = find_mut(&mut items, "Edge0/Edge0-8B-A1B-preview")?;
        assert_eq!(
            edge8.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "bailing".to_owned(),
                bits: 4,
            },
            "Edge0-8B list hit must not be falsely rejected as PEFT/LoRA"
        );
        enrich_summary_from_config_json(
            edge8,
            br#"{"architectures":["BailingMoeV3ForCausalLM"],"max_position_embeddings":131072,"quantization":{"bits":4,"group_size":64}}"#,
        );
        assert_eq!(
            edge8.compatibility,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "bailing".to_owned(),
                bits: 4,
            },
            "Edge0-8B must remain SupportedQuantized after config.json enrichment"
        );
    }

    for adapter_id in [
        "harness-hub/Qwen3.8-27B-pi-adapted",
        "poseljacob/Inkling-2-Mini-tweet-v5",
    ] {
        let adapter = find_mut(&mut items, adapter_id)?;
        assert!(
            matches!(
                adapter.compatibility,
                FlmCompatibilityVerdict::Unsupported { ref reason } if reason.contains("PEFT/LoRA")
            ),
            "genuine adapter {adapter_id} must stay Unsupported, got {:?}",
            adapter.compatibility
        );
        assert_eq!(
            adapter.shard_count(),
            None,
            "adapter {adapter_id} must not receive a primary safetensors shard tag"
        );
    }
    Ok(())
}

fn assert_l207_arch_token_normalizations() {
    for (token, expected_arch) in [
        ("qwen4_moe", "qwen4_moe"),
        ("qwen4_exp", "qwen4_exp"),
        ("qwen4moeforcausallm", "qwen4_moe"),
        ("minicpm5", "minicpm"),
        ("minicpm5_moe", "minicpm5_moe"),
        ("minicpm5moeforcausallm", "minicpm5_moe"),
    ] {
        assert_eq!(
            normalize_arch_token(token),
            Some(expected_arch),
            "supported L207 arch token '{token}' must normalize to '{expected_arch}'"
        );
    }
    for unimplemented_token in ["deepseek_v41", "deepseek-v4.1", "deepseekv41forcausallm"] {
        assert_eq!(
            normalize_arch_token(unimplemented_token),
            None,
            "unimplemented arch token '{unimplemented_token}' must not normalize to a supported family"
        );
    }
}

#[test]
fn gate_r_late_2026_arch_and_quant_verdicts_and_safetensors_inkling2() -> Result<(), Box<dyn Error>>
{
    assert_l207_arch_token_normalizations();

    let payload = br#"[
        {
            "id": "Qwen/Qwen4-35B-A3B",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "qwen4_moe"],
            "siblings": [{"rfilename": "model-00001-of-00008.safetensors", "size": 4500000000}],
            "config": {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"]}
        },
        {
            "id": "unsloth/Qwen4-35B-A3B-GGUF",
            "gguf": {"architecture": "qwen4exp"},
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "unsloth"],
            "siblings": [{"rfilename": "Qwen4-35B-A3B-Q4_K_M.gguf", "size": 21000000000}],
            "config": {}
        },
        {
            "id": "Qwen/Qwen3.8-Flash-Next",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "qwen4_exp"],
            "siblings": [{"rfilename": "model-00001-of-00030.safetensors", "size": 4800000000}],
            "config": {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]}
        },
        {
            "id": "Edge0/Edge0-145B-q3k",
            "gguf": {"architecture": "qwen4exp"},
            "pipeline_tag": "text-generation",
            "tags": ["edge0", "gguf", "latent-moe", "base_model:Qwen/Qwen3.8-Flash-Next"],
            "siblings": [
                {"rfilename": "model-skeleton.gguf", "size": 4200000000},
                {"rfilename": "experts.bin", "size": 62000000000},
                {"rfilename": "index.txt", "size": 256},
                {"rfilename": "native_experts.txt", "size": 2048}
            ],
            "config": {}
        },
        {
            "id": "Edge0/Edge0-145B-NVFP4",
            "gguf": {"architecture": "qwen4exp"},
            "pipeline_tag": "text-generation",
            "tags": ["edge0", "gguf", "latent-moe", "nvfp4", "base_model:Qwen/Qwen3.8-Flash-Next"],
            "siblings": [
                {"rfilename": "model-skeleton.gguf", "size": 4200000000},
                {"rfilename": "experts.bin", "size": 74000000000},
                {"rfilename": "index.txt", "size": 256},
                {"rfilename": "native_experts.txt", "size": 2048}
            ],
            "config": {}
        },
        {
            "id": "Edge0/Edge0-120B-NVFP4",
            "gguf": {"architecture": "qwen4exp"},
            "pipeline_tag": "text-generation",
            "tags": ["edge0", "gguf", "latent-moe", "nvfp4"],
            "siblings": [{"rfilename": "model-skeleton.gguf"}, {"rfilename": "experts.bin"}]
        },
        {
            "id": "openbmb/MiniCPM5-15B-A2.5B",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "minicpm5_moe"],
            "siblings": [{"rfilename": "model-00001-of-00006.safetensors", "size": 4800000000}],
            "config": {"model_type": "minicpm5_moe", "architectures": ["MiniCPM5MoeForCausalLM"]}
        },
        {
            "id": "deepseek-ai/DeepSeek-V4.1-Flash",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "deepseek_v41"],
            "siblings": [{"rfilename": "model-00001-of-00020.safetensors", "size": 4800000000}],
            "config": {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"]}
        },
        {
            "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            "gguf": {"architecture": "qwen35"},
            "pipeline_tag": "text-generation",
            "tags": ["llama.cpp", "gguf", "ternary", "base_model:Qwen/Qwen3.8-27B"],
            "siblings": [
                {"rfilename": "Ternary-Bonsai-2.5-27B-PQ2_0.gguf", "size": 7200000000},
                {"rfilename": "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", "size": 750000000}
            ]
        },
        {
            "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF-ListOnly",
            "gguf": {"architecture": "qwen35"},
            "pipeline_tag": "text-generation",
            "tags": ["llama.cpp", "gguf", "ternary", "base_model:Qwen/Qwen3.8-27B"],
            "siblings": []
        },
        {
            "id": "thinkingmachines/Inkling-2-Mini",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "inkling2_loop", "moe", "modelopt", "8-bit", "nvfp4"],
            "siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 4000000000}],
            "config": {
                "model_type": "inkling2_loop",
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
            }
        },
        {
            "id": "thinkingmachines/Inkling-2-Mini-MXFP8",
            "pipeline_tag": "image-text-to-text",
            "tags": ["transformers", "safetensors", "inkling2_loop", "moe", "modelopt", "8-bit"],
            "siblings": [{"rfilename": "model-00001-of-00006.safetensors", "size": 4000000000}],
            "config": {
                "model_type": "inkling2_loop",
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "MXFP8"}
            }
        }
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 30,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let verdict = |id: &str| -> Result<FlmCompatibilityVerdict, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .map(|m| m.compatibility.clone())
            .ok_or_else(|| format!("missing {id}"))
    };

    for (supported_id, expected_arch) in [
        ("Qwen/Qwen4-35B-A3B", "qwen4_moe"),
        ("Qwen/Qwen3.8-Flash-Next", "qwen4_exp"),
        ("openbmb/MiniCPM5-15B-A2.5B", "minicpm5_moe"),
        ("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "qwen3"),
        ("prism-ml/Ternary-Bonsai-2.5-27B-GGUF-ListOnly", "qwen3"),
    ] {
        let v = verdict(supported_id)?;
        assert!(
            matches!(
                v,
                FlmCompatibilityVerdict::Supported { ref arch }
                    | FlmCompatibilityVerdict::SupportedQuantized { ref arch, .. }
                    if arch == expected_arch
            ),
            "expected Supported({expected_arch}) for {supported_id}, got {v:?}"
        );
    }
    // The GGUF loader has no adapter for the declared `qwen4exp`.
    assert_eq!(
        verdict("unsloth/Qwen4-35B-A3B-GGUF")?,
        FlmCompatibilityVerdict::InspectRequired
    );
    assert!(
        matches!(
            verdict("deepseek-ai/DeepSeek-V4.1-Flash")?,
            FlmCompatibilityVerdict::Unsupported { .. }
        ),
        "deepseek_v41 remains Unsupported"
    );

    assert!(
        matches!(
            verdict("Edge0/Edge0-145B-q3k")?,
            FlmCompatibilityVerdict::SupportedQuantized { ref arch, bits: 3 }
                | FlmCompatibilityVerdict::Supported { ref arch }
                if arch == "qwen4_exp"
        ),
        "Edge0-145B-q3k StrataPack must stay supported, got {:?}",
        verdict("Edge0/Edge0-145B-q3k")?
    );
    for strata_nvfp4 in ["Edge0/Edge0-145B-NVFP4", "Edge0/Edge0-120B-NVFP4"] {
        assert_eq!(
            verdict(strata_nvfp4)?,
            FlmCompatibilityVerdict::SupportedQuantized {
                arch: "qwen4_exp".to_owned(),
                bits: 4,
            },
            "StrataPack NVFP4 repo {strata_nvfp4} must be SupportedQuantized(qwen4_exp, 4)"
        );
    }
    assert_eq!(
        verdict("thinkingmachines/Inkling-2-Mini")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        verdict("thinkingmachines/Inkling-2-Mini-MXFP8")?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "inkling2_loop".to_owned(),
            bits: 8,
        }
    );
    Ok(())
}

#[test]
fn gate_r_sizing_ignores_multi_commit_lfs_used_storage_bloat() -> Result<(), Box<dyn Error>> {
    // 1. Multi-dtype MLX safetensors metadata must beat bloated historical LFS usedStorage.
    let gemma_mlx = parse_hub_model_single_json(
        br#"{
            "id": "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
            "config": {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]},
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "mlx", "4-bit", "gemma4"],
            "usedStorage": 9450000000,
            "safetensors": {
                "total": 8000000000,
                "parameters": {"U32": 6400000000, "BF16": 1600000000}
            },
            "siblings": []
        }"#,
    )?;
    let gemma_bytes = gemma_mlx
        .estimated_disk_bytes
        .ok_or("missing gemma disk bytes")?;
    assert!(
        gemma_bytes < 7_200_000_000,
        "expected safetensors.parameters estimate (~6.72 GB) ahead of bloated 9.45 GB usedStorage, got {gemma_bytes}"
    );

    // 2. When usedStorage exceeds 2x the quantized parameter estimate (e.g. 99.5 GB vs ~14.3 GB),
    // prefer the quantized parameter estimate over historical LFS bloat.
    let otel_bloated = parse_hub_model_single_json(
        br#"{
            "id": "org/OTel-2.0-Decision-26B-A4B-4bit",
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "mlx", "4-bit", "qwen3_moe"],
            "usedStorage": 99500000000,
            "siblings": []
        }"#,
    )?;
    let otel_bytes = otel_bloated
        .estimated_disk_bytes
        .ok_or("missing otel disk bytes")?;
    assert!(
        (13_500_000_000..=15_500_000_000).contains(&otel_bytes),
        "expected ~14.3 GB quantized param estimate instead of 99.5 GB LFS bloat, got {otel_bytes}"
    );
    Ok(())
}

#[test]
fn gate_r_jargon_free_badge_strata_streaming_fit_and_quant_efficiency() -> Result<(), Box<dyn Error>>
{
    // 1. User-facing streamed fit badge has zero "Class S MoE" / "SlotPool" jargon.
    let streamed_badge = DeviceFitSummary::ClassSStreamedMoe {
        slot_pool_mb: STRATA_RESIDENT_MB,
        estimated_tok_s: 14.0,
    }
    .badge();
    assert_eq!(streamed_badge, "Streams in 7.5 GB RAM • ~14 tok/s");
    assert!(!streamed_badge.contains("Class S MoE"));
    assert!(!streamed_badge.contains("SlotPool"));

    // 2. StrataPack (Edge0-145B-q3k, ~66 GiB) streams in >= 7.5 GiB budgets and rejects 4 GiB.
    let strata_tags = vec![
        "edge0".to_owned(),
        "gguf".to_owned(),
        "latent-moe".to_owned(),
    ];
    let fit_8_5g = DeviceFitSummary::estimate(
        Some(145_000_000_000),
        Some(66 * GIB),
        "Edge0/Edge0-145B-q3k",
        &strata_tags,
        8_704,
    );
    assert!(
        matches!(
            fit_8_5g,
            DeviceFitSummary::ClassSStreamedMoe {
                slot_pool_mb: STRATA_RESIDENT_MB,
                ..
            }
        ),
        "StrataPack on 8.5 GiB must be ClassSStreamedMoe(7680 MB), got {fit_8_5g:?}"
    );
    let fit_4g = DeviceFitSummary::estimate(
        Some(145_000_000_000),
        Some(66 * GIB),
        "Edge0/Edge0-145B-q3k",
        &strata_tags,
        4_096,
    );
    assert!(
        matches!(fit_4g, DeviceFitSummary::ExceedsBudget { .. }),
        "StrataPack on 4 GiB (< 7.5 GiB resident floor) must ExceedsBudget, got {fit_4g:?}"
    );

    // 3. Resident sparse MoE throughput reflects active params (A3B/A4B), not full 35B dense size.
    let resident_edge35 = DeviceFitSummary::estimate(
        Some(34_700_000_000),
        Some(19_100_000_000),
        "Edge0/Edge0-35B-A3B-preview",
        &["qwen3_moe".to_owned()],
        32_768,
    );
    let resident_dense32 = DeviceFitSummary::estimate(
        Some(32_000_000_000),
        Some(18_500_000_000),
        "Qwen/Qwen3-32B-MLX-4bit",
        &["qwen3".to_owned()],
        32_768,
    );
    match (resident_edge35, resident_dense32) {
        (
            DeviceFitSummary::ClassADenseResident {
                estimated_tok_s: moe_tps,
                ..
            },
            DeviceFitSummary::ClassADenseResident {
                estimated_tok_s: dense_tps,
                ..
            },
        ) => {
            assert!(
                moe_tps > 30.0 && moe_tps > dense_tps * 2.5,
                "resident 35B-A3B MoE ({moe_tps} tok/s) must be much faster than dense 32B ({dense_tps} tok/s)"
            );
        }
        other => panic!("expected resident ClassADenseResident for both on 32 GiB, got {other:?}"),
    }

    // 4. StrataPack compact fit label and ranking fit_component across 8.5G / 16G / 51G / 4G.
    let strata_summary = parse_hub_model_single_json(
        br#"{
            "id": "Edge0/Edge0-145B-q3k",
            "gguf": {"architecture": "qwen4exp"},
            "downloads": 50000,
            "likes": 900,
            "trendingScore": 300.0,
            "createdAt": "2026-11-28T00:00:00Z",
            "lastModified": "2026-12-01T00:00:00Z",
            "usedStorage": 70866960384,
            "pipeline_tag": "text-generation",
            "tags": ["edge0", "gguf", "latent-moe", "base_model:Qwen/Qwen3.8-Flash-Next"],
            "siblings": []
        }"#,
    )?;
    assert_eq!(
        format_compact_fit_label(&strata_summary, Some(BUDGET_8_5_GIB)),
        "stream"
    );
    assert_eq!(
        format_compact_fit_label(&strata_summary, Some(BUDGET_16_GIB)),
        "stream"
    );
    assert_eq!(
        format_compact_fit_label(&strata_summary, Some(BUDGET_51_GIB)),
        "stream"
    );
    assert!(
        format_compact_fit_label(&strata_summary, Some(BUDGET_4_GIB)).contains("OOM"),
        "4 GiB budget cannot fit 7.5 GiB StrataPack resident trunk"
    );
    let score_8_5g = score_model_optimal(
        &strata_summary,
        &OptimalRankContext::new(Some(BUDGET_8_5_GIB), 1, TEST_NOW_EPOCH_SECS),
    );
    let score_16g = score_model_optimal(
        &strata_summary,
        &OptimalRankContext::new(Some(BUDGET_16_GIB), 1, TEST_NOW_EPOCH_SECS),
    );
    let score_51g = score_model_optimal(
        &strata_summary,
        &OptimalRankContext::new(Some(BUDGET_51_GIB), 3, TEST_NOW_EPOCH_SECS),
    );
    assert!(
        score_8_5g.fit_component >= 0.65,
        "StrataPack on 8.5G should have healthy streamed fit, got {}",
        score_8_5g.fit_component
    );
    assert!(
        score_16g.fit_component > score_8_5g.fit_component
            && score_51g.fit_component > score_16g.fit_component,
        "more expert cache headroom must monotonically improve StrataPack fit: 8.5G={} 16G={} 51G={}",
        score_8_5g.fit_component,
        score_16g.fit_component,
        score_51g.fit_component
    );

    // 5. Quantization efficiency strictly favors 4-bit > 8-bit > 2-bit > BF16 unquantized.
    let q4 = parse_hub_model_single_json(
        br#"{
            "id": "org/SameModel-27B-4bit",
            "downloads": 50000, "likes": 500, "trendingScore": 100.0,
            "createdAt": "2026-11-25T00:00:00Z", "lastModified": "2026-11-28T00:00:00Z",
            "tags": ["safetensors", "qwen3", "4-bit"],
            "config": {"model_type": "qwen3", "max_position_embeddings": 131072, "quantization": {"bits": 4}}
        }"#,
    )?;
    let q8 = parse_hub_model_single_json(
        br#"{
            "id": "org/SameModel-27B-8bit",
            "downloads": 50000, "likes": 500, "trendingScore": 100.0,
            "createdAt": "2026-11-25T00:00:00Z", "lastModified": "2026-11-28T00:00:00Z",
            "tags": ["safetensors", "qwen3", "8-bit"],
            "config": {"model_type": "qwen3", "max_position_embeddings": 131072, "quantization": {"bits": 8}}
        }"#,
    )?;
    let q2 = parse_hub_model_single_json(
        br#"{
            "id": "org/SameModel-27B-2bit",
            "downloads": 50000, "likes": 500, "trendingScore": 100.0,
            "createdAt": "2026-11-25T00:00:00Z", "lastModified": "2026-11-28T00:00:00Z",
            "tags": ["safetensors", "qwen3", "2-bit"],
            "config": {"model_type": "qwen3", "max_position_embeddings": 131072, "quantization": {"bits": 2}}
        }"#,
    )?;
    let bf16 = parse_hub_model_single_json(
        br#"{
            "id": "org/SameModel-27B-BF16",
            "downloads": 50000, "likes": 500, "trendingScore": 100.0,
            "createdAt": "2026-11-25T00:00:00Z", "lastModified": "2026-11-28T00:00:00Z",
            "tags": ["safetensors", "qwen3", "bf16"],
            "config": {"model_type": "qwen3", "max_position_embeddings": 131072}
        }"#,
    )?;
    let ctx = OptimalRankContext::new(None, 1, TEST_NOW_EPOCH_SECS);
    let e4 = score_model_optimal(&q4, &ctx).efficiency_component;
    let e8 = score_model_optimal(&q8, &ctx).efficiency_component;
    let e2 = score_model_optimal(&q2, &ctx).efficiency_component;
    let e16 = score_model_optimal(&bf16, &ctx).efficiency_component;
    assert!(
        e4 > e8 && e8 > e2 && e2 > e16,
        "quant efficiency ordering violated: 4bit={e4}, 8bit={e8}, 2bit={e2}, bf16={e16}"
    );
    Ok(())
}

#[test]
fn gate_r_model_card_strips_style_script_svg_and_css_lines() {
    let edge0_readme = "<style>\n.edge0-card :where(p,span,small,strong,b,summary,div,nav,li,td,th) {font-family:inherit; color:#111; margin: 0; padding: 0; line-height: 1.5;}\n</style>\n\nEdge0-145B is a sparse latent Mixture-of-Experts model.";
    assert_eq!(
        extract_model_card_summary(edge0_readme).as_deref(),
        Some("Edge0-145B is a sparse latent Mixture-of-Experts model.")
    );
}

#[test]
fn gate_r_expanded_first_party_short_aliases() {
    let expected: &[(&str, &str)] = &[
        ("edge0-120b", "Edge0/Edge0-120B-q3k"),
        ("edge0-120b-nvfp4", "Edge0/Edge0-120B-NVFP4"),
        ("edge0-145b", "Edge0/Edge0-145B-q3k"),
        ("edge0-145b-nvfp4", "Edge0/Edge0-145B-NVFP4"),
        ("gemma-4-e2b", "mlx-community/gemma-4-e2b-it-4bit"),
        ("gemma-4-e4b", "lmstudio-community/gemma-4-E4B-it-MLX-4bit"),
        ("qwen3.5-9b", "lmstudio-community/Qwen3.5-9B-MLX-4bit"),
        ("qwen3.8-27b", "lmstudio-community/Qwen3.8-27B-MLX-4bit"),
        ("inkling-2-mini", "unsloth/Inkling-2-Mini-GGUF"),
        ("gigachat4-37b", "Xylolabs/GigaChat4-37B-A4B-MLX-4bit"),
    ];
    for &(alias, repo) in expected {
        assert_eq!(
            resolve_short_alias(alias),
            Some(repo),
            "expected short alias '{alias}' -> '{repo}'"
        );
    }
    for bare in ["145b", "120b", "145b-nvfp4", "120b-nvfp4"] {
        assert_eq!(resolve_short_alias(bare), None);
    }
}
