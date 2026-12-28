#![cfg(test)]

use super::{hub::map_hub_summary_to_dto, manage::map_hub_progress, *};
use crate::api::dto::DownloadProgress;

#[test]
fn map_hub_progress_emits_initial_downloading_frame_on_fetching_manifest() {
    let mapped = map_hub_progress(flm_get::HubDownloadProgress::FetchingManifest {
        repo: "Qwen/Qwen3.5-2B".to_owned(),
    });
    assert!(matches!(
        mapped,
        Some(DownloadProgress::Downloading {
            done_bytes: 0,
            total_bytes: 0,
            ..
        })
    ));
}

#[test]
fn l165_f_compute_hub_model_info_and_capability_badges_for_official_models() {
    let hub_payload = br#"[
        {
            "id": "Edge0/Edge0-8B-A1B-preview",
            "author": "Edge0",
            "downloads": 50000,
            "likes": 450,
            "trendingScore": 80.0,
            "pipeline_tag": "any-to-any",
            "tags": ["safetensors", "qwen3_moe", "4-bit", "code", "thinking", "tools"],
            "config": {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]},
            "safetensors": {"total": 7923998112, "parameters": {"U32": 7000000000, "BF16": 300000000}}
        },
        {
            "id": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
            "author": "mlx-community",
            "downloads": 210000,
            "likes": 410,
            "trendingScore": 140.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "qwen3_5", "4-bit"],
            "config": {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]},
            "safetensors": {"total": 852985920, "parameters": {"U32": 751894528, "BF16": 101091104}}
        }
    ]"#;
    let officials =
        flm_get::parse_hub_models_search_json(hub_payload, &flm_get::HubSearchQuery::default())
            .expect("parse hub models");
    assert_ne!(officials.len(), 0);

    let edge0_8b = officials
        .iter()
        .find(|m| m.repo_id.to_ascii_lowercase().contains("edge0-8b"))
        .or_else(|| officials.first())
        .expect("official catalog must contain edge0-8b");

    let info = compute_hub_model_info_from_summary(edge0_8b, &[], 8192);
    assert_eq!(info.repo_id, edge0_8b.repo_id);
    assert_eq!(info.architecture_family, "qwen3_moe");
    assert_eq!(info.formatted_params, "7.9B");
    assert!(info.quantization_scheme.contains("4-bit"));
    assert!(info.context_length_tokens >= 4096);
    assert!(info.estimated_disk_bytes > 0);
    assert!(info.estimated_ram_bytes > 0);
    assert!(info.capability_badges.contains(&"vision".to_owned()));
    assert!(info.capability_badges.contains(&"thinking".to_owned()));
    assert!(info.capability_badges.contains(&"tools".to_owned()));
    assert!(info.capability_badges.contains(&"code".to_owned()));
    assert!(info.capability_badges.contains(&"moe".to_owned()));
    assert!(info.capability_badges.contains(&"audio".to_owned()));
    assert!(
        info.shard_files.is_empty(),
        "unprobed repo_files must not fabricate shard sizes"
    );

    let probed_tree = flm_get::parse_repo_tree_or_revision_json(
            br#"[
                {"type": "file", "oid": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3", "size": 1420, "path": "config.json"},
                {"type": "file", "oid": "1111111111111111111111111111111111111111", "size": 2250000000, "path": "model-00001-of-00002.safetensors", "lfs": {"oid": "0101010101010101010101010101010101010101010101010101010101010101", "size": 2250000000}}
            ]"#,
            "tree_api",
        )
        .expect("parse probed tree");
    let probed_info = compute_hub_model_info_from_summary(edge0_8b, &probed_tree, 8192);
    assert_eq!(probed_info.shard_files.len(), 2);
    assert!(
        probed_info
            .shard_files
            .iter()
            .any(|s| s.kind == "weights" && s.size_bytes == 2_250_000_000)
    );
    assert!(
        probed_info
            .shard_files
            .iter()
            .any(|s| s.path == "config.json" && s.size_bytes == 1_420)
    );

    let summary_dto = map_hub_summary_to_dto(edge0_8b.clone());
    let ffi_sheet = get_hub_model_info_sheet(summary_dto, 8192);
    assert_eq!(ffi_sheet.repo_id, edge0_8b.repo_id);
    assert_eq!(ffi_sheet.architecture_family, "qwen3_moe");
    assert_eq!(ffi_sheet.shard_files.len(), 0);

    let qwen_small = officials
        .iter()
        .find(|m| {
            m.parameter_count
                .is_some_and(|p| p <= FAST_COMPACT_MAX_PARAMS)
        })
        .expect("official catalog must contain a fast/compact model");
    let small_badges = derive_hub_capability_badges(qwen_small);
    assert!(
        small_badges.contains(&"fast".to_owned()),
        "compact model must receive 'fast' capability badge: {small_badges:?}"
    );
}

#[test]
fn l165_f_extract_params_and_map_hub_summary_enriches_unknown_params() {
    let extracted = extract_params_from_name_or_tags("Qwen/Qwen3-4B-Instruct", &[]);
    assert_eq!(extracted, Some(4_000_000_000));
    assert_eq!(format_parameter_count(extracted), "4.0B");

    let single_json = br#"{
        "id": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "author": "mlx-community",
        "pipeline_tag": "image-text-to-text",
        "tags": ["safetensors", "qwen3_5", "4-bit"]
    }"#;
    let mut raw = flm_get::parse_hub_model_single_json(single_json).expect("parse single model");
    raw.parameter_count = None;
    raw.formatted_params = "Unknown".to_owned();
    let dto = map_hub_summary_to_dto(raw);
    assert_ne!(dto.formatted_params, "Unknown");
    assert!(dto.estimated_disk_bytes.unwrap_or(0) > 0);
}

#[test]
fn l165_f_hub_search_extracts_multi_dtype_safetensors_active_moe_params_and_license() {
    let payload = br#"[
        {
            "id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "author": "deepseek-ai",
            "downloads": 51911,
            "likes": 2350,
            "trendingScore": 845.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "deepseek_v41", "8-bit", "fp8", "license:mit"],
            "lastModified": "2026-10-17T10:00:00.000Z",
            "safetensors": {
                "total": 763000000000,
                "parameters": {
                    "BF16": 12000000000,
                    "F32": 1000000000,
                    "F8_E4M3": 700000000000,
                    "I8": 50000000000
                }
            },
            "config": {
                "model_type": "deepseek_v41"
            }
        },
        {
            "id": "meta-models/Muse-Spark-Open-816B-A42B",
            "author": "meta-models",
            "downloads": 5270,
            "likes": 530,
            "trendingScore": 410.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "license:apache-2.0"]
        }
    ]"#;
    let query = flm_get::HubSearchQuery {
        include_pinned: false,
        ..flm_get::HubSearchQuery::default()
    };
    let parsed =
        flm_get::parse_hub_models_search_json(payload, &query).expect("parse hub models json");
    assert_eq!(parsed.len(), 2);

    let ds = parsed
        .iter()
        .find(|m| m.model_type().as_deref() == Some("deepseek_v41"))
        .expect("deepseek_v41 entry present");
    assert_eq!(ds.formatted_params, "763.0B");
    assert_eq!(
        ds.formatted_tensor_dtypes().as_deref(),
        Some("BF16 \u{00B7} F32 \u{00B7} F8_E4M3 \u{00B7} I8")
    );
    assert_eq!(ds.license().as_deref(), Some("mit"));
    assert_eq!(ds.model_type().as_deref(), Some("deepseek_v41"));
    assert!(ds.relative_updated_label().is_some());

    let muse = parsed
        .iter()
        .find(|m| m.repo_id.contains("Muse-Spark"))
        .expect("Muse-Spark entry present");
    assert_eq!(muse.formatted_params, "816.0B");
    assert_eq!(muse.active_parameter_count(), Some(42_000_000_000));
    assert_eq!(muse.formatted_active_params().as_deref(), Some("A42.0B"));
    assert_eq!(muse.license().as_deref(), Some("apache-2.0"));
}
