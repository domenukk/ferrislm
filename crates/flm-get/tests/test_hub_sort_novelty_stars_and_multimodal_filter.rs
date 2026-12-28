// verification-level: V5
//! Integration tests for `L115.A.1`: `HubSortOrder::CreatedAt` (`Novelty`) + `BreakoutVelocity` + `"stars"`,
//! `HubModalityFilter` (`MultimodalAny`, `Vision`, `Audio`, `Video`, `Omni`, `TextOnly`),
//! `expand[]=createdAt`, `ModelModalityCapabilities`, and `DeviceFitSummary`.
#![forbid(unsafe_code)]
#![cfg(test)]

use flm_get::{
    DeviceFitSummary, HubError, HubModalityFilter, HubModelSummary, HubProvider, HubSearchQuery,
    HubSortOrder, ModelModalityCapabilities, ModelSizeBucket, build_hub_search_url,
    compute_breakout_velocity, merge_and_dedup_multimodal_summaries, parse_hub_models_search_json,
};

#[test]
fn test_hub_sort_order_from_cli_str_novelty_stars_velocity() {
    assert_eq!(
        HubSortOrder::from_cli_str("trending").expect("trending"),
        HubSortOrder::Trending
    );
    assert_eq!(
        HubSortOrder::from_cli_str("stars").expect("stars"),
        HubSortOrder::Likes
    );
    assert_eq!(
        HubSortOrder::from_cli_str("likes").expect("likes"),
        HubSortOrder::Likes
    );
    assert_eq!(
        HubSortOrder::from_cli_str("novelty").expect("novelty"),
        HubSortOrder::CreatedAt
    );
    assert_eq!(
        HubSortOrder::from_cli_str("newest").expect("newest"),
        HubSortOrder::CreatedAt
    );
    assert_eq!(
        HubSortOrder::from_cli_str("created_at").expect("created_at"),
        HubSortOrder::CreatedAt
    );
    assert_eq!(
        HubSortOrder::from_cli_str("downloads").expect("downloads"),
        HubSortOrder::Downloads
    );
    assert_eq!(
        HubSortOrder::from_cli_str("velocity").expect("velocity"),
        HubSortOrder::BreakoutVelocity
    );
}

#[test]
fn test_hub_search_filters_reject_invalid_values_with_specific_error() {
    let sort_err = HubSortOrder::from_cli_str("bogus_sort").expect_err("invalid sort must fail");
    assert!(
        matches!(
            sort_err,
            HubError::InvalidSearchFilter {
                filter: "sort order",
                ..
            }
        ),
        "expected InvalidSearchFilter for sort order, got: {sort_err:?}"
    );
    assert!(
        !sort_err.to_string().contains("repository identifier"),
        "sort error must not claim invalid repository identifier: {sort_err}"
    );

    let size_err = ModelSizeBucket::from_cli_str("999b").expect_err("invalid size must fail");
    assert!(
        matches!(
            size_err,
            HubError::InvalidSearchFilter {
                filter: "size bucket",
                ..
            }
        ),
        "expected InvalidSearchFilter for size bucket, got: {size_err:?}"
    );

    let modality_err =
        HubModalityFilter::from_cli_str("smell").expect_err("invalid modality must fail");
    assert!(
        matches!(
            modality_err,
            HubError::InvalidSearchFilter {
                filter: "modality filter",
                ..
            }
        ),
        "expected InvalidSearchFilter for modality filter, got: {modality_err:?}"
    );
}

#[test]
fn test_build_hub_search_url_emits_created_at_and_modality_params() {
    let query = HubSearchQuery {
        sort: HubSortOrder::CreatedAt,
        modality_filter: HubModalityFilter::Vision,
        ..HubSearchQuery::default()
    };
    let url = build_hub_search_url(&HubProvider::HuggingFace, &query);
    assert!(
        url.contains("sort=createdAt"),
        "expected sort=createdAt in {url}"
    );
    assert!(
        url.contains("expand[]=createdAt"),
        "expected expand[]=createdAt in {url}"
    );
    assert!(
        url.contains("pipeline_tag=image-text-to-text"),
        "expected pipeline_tag=image-text-to-text in {url}"
    );
    assert!(
        url.contains("filter=vision"),
        "expected filter=vision in {url}"
    );
}

#[test]
fn test_multimodal_filter_and_sort_classification_without_false_positives() {
    let json_payload = br#"[
        {
            "id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "downloads": 420000,
            "likes": 850,
            "trendingScore": 45.0,
            "pipeline_tag": "image-text-to-text",
            "createdAt": "2026-08-10T12:00:00.000Z",
            "tags": ["safetensors", "image-text-to-text", "qwen2_vl"],
            "config": {
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"]
            }
        },
        {
            "id": "Qwen/Qwen3-VL-4B-Instruct",
            "downloads": 190000,
            "likes": 920,
            "trendingScore": 88.0,
            "pipeline_tag": "video-text-to-text",
            "createdAt": "2026-09-20T09:00:00.000Z",
            "tags": ["safetensors", "video-text-to-text", "qwen3_vl"],
            "config": {
                "model_type": "qwen3_vl",
                "architectures": ["Qwen3VLForConditionalGeneration"]
            }
        },
        {
            "id": "google/gemma-3-4b-it",
            "downloads": 310000,
            "likes": 610,
            "trendingScore": 35.0,
            "pipeline_tag": "image-text-to-text",
            "createdAt": "2026-07-01T00:00:00.000Z",
            "tags": ["safetensors", "gemma3"],
            "config": {
                "model_type": "gemma3",
                "architectures": ["Gemma3ForConditionalGeneration"]
            }
        },
        {
            "id": "google/gemma-4-e4b-it",
            "downloads": 280000,
            "likes": 740,
            "trendingScore": 72.0,
            "pipeline_tag": "image-text-to-text",
            "createdAt": "2026-09-15T00:00:00.000Z",
            "tags": ["safetensors", "gemma4"],
            "config": {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"]
            }
        },
        {
            "id": "mistralai/Pixtral-12B-2409",
            "downloads": 150000,
            "likes": 530,
            "trendingScore": 28.0,
            "pipeline_tag": "image-text-to-text",
            "createdAt": "2026-06-15T00:00:00.000Z",
            "tags": ["safetensors", "pixtral"],
            "config": {
                "model_type": "pixtral",
                "architectures": ["PixtralForConditionalGeneration"]
            }
        },
        {
            "id": "openai/whisper-large-v3-turbo",
            "downloads": 910000,
            "likes": 1240,
            "trendingScore": 64.0,
            "pipeline_tag": "automatic-speech-recognition",
            "createdAt": "2026-05-01T00:00:00.000Z",
            "tags": ["safetensors", "whisper", "audio-text-to-text"],
            "config": {
                "model_type": "whisper",
                "architectures": ["WhisperForConditionalGeneration"]
            }
        },
        {
            "id": "Qwen/Qwen2.5-Omni-7B",
            "downloads": 230000,
            "likes": 1100,
            "trendingScore": 91.0,
            "pipeline_tag": "any-to-any",
            "createdAt": "2026-09-22T00:00:00.000Z",
            "tags": ["safetensors", "any-to-any", "omni"],
            "config": {
                "model_type": "qwen2_5_omni",
                "architectures": ["Qwen2_5OmniForConditionalGeneration"]
            }
        },
        {
            "id": "acme/vllm-omnistack-vl-35b-text-only",
            "downloads": 50000,
            "likes": 120,
            "trendingScore": 12.0,
            "pipeline_tag": "text-generation",
            "createdAt": "2026-09-23T00:00:00.000Z",
            "tags": ["safetensors", "llama"],
            "config": {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"]
            }
        }
    ]"#;

    let mm_query = HubSearchQuery {
        modality_filter: HubModalityFilter::MultimodalAny,
        sort: HubSortOrder::CreatedAt,
        include_pinned: false,
        ..HubSearchQuery::default()
    };
    let mm_results = parse_hub_models_search_json(json_payload, &mm_query).expect("parse mm");
    assert_eq!(mm_results.len(), 7);
    assert!(
        !mm_results
            .iter()
            .any(|m| m.repo_id == "acme/vllm-omnistack-vl-35b-text-only"),
        "text-only model with vl/omni/35b substrings must NOT match MultimodalAny"
    );
    // CreatedAt sort puts 2026-09-22 (Qwen2.5-Omni-7B) first among multimodal models
    assert_eq!(mm_results[0].repo_id, "Qwen/Qwen2.5-Omni-7B");
    // Qwen3-VL is newer than Gemma 4, but no adapter claims its class, so it ranks below.
    assert_eq!(mm_results[1].repo_id, "google/gemma-4-e4b-it");
    assert!(mm_results[0].device_fit.is_some());

    // Verify Omni filter only returns Qwen2.5-Omni-7B
    let omni_query = HubSearchQuery {
        modality_filter: HubModalityFilter::Omni,
        include_pinned: false,
        ..HubSearchQuery::default()
    };
    let omni_results = parse_hub_models_search_json(json_payload, &omni_query).expect("parse omni");
    assert_eq!(omni_results.len(), 1);
    assert_eq!(omni_results[0].repo_id, "Qwen/Qwen2.5-Omni-7B");
    assert!(omni_results[0].modalities.supports_vision);
    assert!(omni_results[0].modalities.supports_audio);
    assert!(omni_results[0].modalities.supports_video);

    // Verify Audio filter returns Whisper + Qwen2.5-Omni
    let audio_query = HubSearchQuery {
        modality_filter: HubModalityFilter::Audio,
        include_pinned: false,
        ..HubSearchQuery::default()
    };
    let audio_results =
        parse_hub_models_search_json(json_payload, &audio_query).expect("parse audio");
    assert_eq!(audio_results.len(), 2);

    // Verify BreakoutVelocity ranks newly released high-likes models ahead of older models
    let v_new = compute_breakout_velocity(920, Some("2026-09-20T09:00:00.000Z"));
    let v_old = compute_breakout_velocity(1240, Some("2026-05-01T00:00:00.000Z"));
    assert!(
        v_new > v_old,
        "expected new model velocity ({v_new}) > old model velocity ({v_old})"
    );

    // Verify multi-pipeline deduplication preserves sort order
    let deduped: Vec<HubModelSummary> = merge_and_dedup_multimodal_summaries(
        vec![mm_results, audio_results],
        &HubSearchQuery {
            modality_filter: HubModalityFilter::MultimodalAny,
            sort: HubSortOrder::Likes,
            include_pinned: false,
            ..HubSearchQuery::default()
        },
    );
    assert_eq!(deduped.len(), 7);
    // Whisper has more likes, but no adapter claims it, so supported models rank first.
    assert_eq!(deduped[0].repo_id, "Qwen/Qwen2.5-Omni-7B");

    // Verify DeviceFitSummary streamed MoE vs resident Dense
    let fit_moe = DeviceFitSummary::estimate(
        Some(35_000_000_000),
        Some(19_250_000_000),
        "Edge0/Edge0-35B-A3B",
        &["qwen3_moe".to_owned()],
        8192,
    );
    assert!(matches!(
        fit_moe,
        DeviceFitSummary::ClassSStreamedMoe { .. }
    ));
    let badge = fit_moe.badge();
    assert!(
        badge.contains("Streams in") && badge.contains("GB RAM"),
        "expected clean user-facing streamed fit badge, got {badge}"
    );
    assert!(!badge.contains("Class S MoE"));
    assert!(!badge.contains("SlotPool"));
    let caps = ModelModalityCapabilities::from_metadata("acme/vllm-omnistack-vl-35b-text-only", "");
    assert!(!caps.is_multimodal());
}
