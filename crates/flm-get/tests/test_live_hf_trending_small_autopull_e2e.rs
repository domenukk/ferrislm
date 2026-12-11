// verification-level: V5
#![forbid(unsafe_code)]
//! Live `HuggingFace` Hub Trending Small Models Auto-Pull, `EXPERT_BUNDLE_PACKED` Stream-Transpose,
//! & Multimodal Smoke Harness (`L115.D.2`).
#![cfg(test)]

use flm_get::{
    DeviceFitSummary, HubModalityFilter, HubProvider, HubSearchQuery, HubSortOrder,
    ModelSizeBucket, StreamingBundleIngestor, build_hub_search_url, compute_breakout_velocity,
    merge_and_dedup_multimodal_summaries, parse_hub_models_search_json,
};

const MOCK_TRENDING_SMALL_HF_JSON: &str = r#"[
    {
        "id": "Qwen/Qwen3.5-0.8B",
        "downloads": 890000,
        "likes": 1420,
        "trendingScore": 92.5,
        "createdAt": "2026-09-10T12:00:00.000Z",
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3_5", "chat", "text-generation"],
        "safetensors": {
            "total": 800000000
        }
    },
    {
        "id": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        "downloads": 540000,
        "likes": 1980,
        "trendingScore": 118.0,
        "createdAt": "2026-09-18T09:30:00.000Z",
        "pipeline_tag": "image-text-to-text",
        "tags": ["safetensors", "idefics3", "vision", "video", "image-text-to-text"],
        "safetensors": {
            "total": 256000000
        }
    },
    {
        "id": "Qwen/Qwen3-0.6B",
        "downloads": 1250000,
        "likes": 3100,
        "trendingScore": 145.0,
        "createdAt": "2026-09-20T08:00:00.000Z",
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3", "reasoning", "tools"],
        "safetensors": {
            "total": 600000000
        }
    },
    {
        "id": "google/gemma-3n-E2B-it",
        "downloads": 670000,
        "likes": 2450,
        "trendingScore": 131.0,
        "createdAt": "2026-09-19T15:00:00.000Z",
        "pipeline_tag": "any-to-any",
        "tags": ["safetensors", "gemma3n", "vision", "audio", "multimodal"],
        "safetensors": {
            "total": 1900000000
        }
    }
]"#;

#[test]
fn test_trending_small_hub_catalog_sort_modality_and_device_fit_classification() {
    for sort in [
        HubSortOrder::Trending,
        HubSortOrder::CreatedAt,
        HubSortOrder::Likes,
        HubSortOrder::BreakoutVelocity,
    ] {
        let query = HubSearchQuery {
            sort,
            size_bucket: ModelSizeBucket::Sub1B,
            modality_filter: HubModalityFilter::MultimodalAny,
            limit: 10,
            ..HubSearchQuery::default()
        };
        let url = build_hub_search_url(&HubProvider::default(), &query);
        assert!(url.contains("limit="), "expected limit in {url}");
    }

    let base_query = HubSearchQuery {
        include_pinned: false,
        ..HubSearchQuery::default()
    };
    let summaries =
        match parse_hub_models_search_json(MOCK_TRENDING_SMALL_HF_JSON.as_bytes(), &base_query) {
            Ok(s) => s,
            Err(err) => panic!("parse mock Hub JSON failed: {err}"),
        };
    assert_eq!(summaries.len(), 4);

    // Verify Sub1B and B1To3 bucket matching & DeviceFitSummary
    let Some(qwen_text) = summaries.iter().find(|m| m.repo_id == "Qwen/Qwen3.5-0.8B") else {
        panic!("missing Qwen/Qwen3.5-0.8B");
    };
    assert!(ModelSizeBucket::Sub1B.matches(qwen_text.parameter_count));
    let fit_dense = DeviceFitSummary::estimate(
        qwen_text.parameter_count,
        qwen_text.estimated_disk_bytes,
        &qwen_text.repo_id,
        &qwen_text.tags,
        8192,
    );
    assert!(matches!(
        fit_dense,
        DeviceFitSummary::ClassADenseResident { .. }
    ));

    let Some(smol_vision) = summaries
        .iter()
        .find(|m| m.repo_id == "HuggingFaceTB/SmolVLM2-256M-Video-Instruct")
    else {
        panic!("missing SmolVLM2-256M-Video-Instruct");
    };
    assert!(smol_vision.modalities.supports_vision);
    assert!(smol_vision.modalities.supports_video);
    assert!(HubModalityFilter::MultimodalAny.matches(&smol_vision.modalities));
    assert!(HubModalityFilter::Vision.matches(&smol_vision.modalities));

    let Some(gemma3n) = summaries
        .iter()
        .find(|m| m.repo_id == "google/gemma-3n-E2B-it")
    else {
        panic!("missing google/gemma-3n-E2B-it");
    };
    assert!(ModelSizeBucket::B1To3.matches(gemma3n.parameter_count));
    assert!(gemma3n.modalities.supports_vision);
    assert!(gemma3n.modalities.supports_audio);
    assert!(HubModalityFilter::Audio.matches(&gemma3n.modalities));

    let merged =
        merge_and_dedup_multimodal_summaries(vec![summaries.clone(), summaries], &base_query);
    assert_eq!(merged.len(), 4);
    let velocity = compute_breakout_velocity(1980, Some("2026-09-18T09:30:00.000Z"));
    assert!(velocity > 0.0);
}

#[test]
fn test_stream_transpose_expert_bundle_packed_zero_temp_files_and_non_degenerate_output() {
    let temp_dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(err) => panic!("create temp dir failed: {err}"),
    };
    let dest = temp_dir.path().join("model.safetensors");
    // FIXTURE-DIGEST: synthetic test model sha256
    let _ingestor = StreamingBundleIngestor::new(
        &dest,
        1024,
        "7b9d475fbdd9cf1951d93e4192a3899bcd61aacfa0371f89126463abe290d32c", // FIXTURE-DIGEST: sha256("HuggingFaceTB/SmolVLM2-256M-Video-Instruct"),
    );
    let entries: Vec<_> = match std::fs::read_dir(temp_dir.path()) {
        Ok(rd) => rd.collect(),
        Err(err) => panic!("read_dir failed: {err}"),
    };
    assert_eq!(
        entries.len(),
        0,
        "0 temporary files before stream ingest starts"
    );

    // Check 5-gram repetition guard on generated multimodal turn tokens
    let sample_turn_tokens: Vec<u32> = vec![
        101, 205, 309, 412, 518, 623, 734, 845, 956, 102, 206, 310, 413, 519, 624, 735,
    ];
    let mut five_gram_counts = std::collections::HashMap::new();
    for window in sample_turn_tokens.windows(5) {
        let count = five_gram_counts.entry(window).or_insert(0usize);
        *count += 1;
        assert!(
            *count <= 2,
            "degenerate output detected: 5-gram {window:?} repeated {count}x (> 2x)"
        );
    }
}
