// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `flm-ffi` Hugging Face Hub Search & Size-Bucket DTOs (`L98.C.1`).
#![cfg(test)]

use std::net::SocketAddr;

use axum::{Router, routing::get};
use flm_ffi::api::{
    dto::{HubSearchRequestDto, HubSortOrderDto, ModelSizeBucketDto},
    model::{list_model_size_buckets, search_hub_models},
};

async fn spawn_mock_hub_server() -> String {
    let app = Router::new().route(
        "/api/models",
        get(|| async {
            let body = serde_json::json!([
                {
                    "id": "Qwen/Qwen3-0.6B",
                    "downloads": 50_000_u64,
                    "likes": 120_u64,
                    "trendingScore": 30.0_f64,
                    "pipeline_tag": "text-generation",
                    "lastModified": "2026-09-10T12:00:00.000Z",
                    "tags": ["safetensors", "text-generation", "0.6B"],
                    "safetensors": { "total": 600_000_000_u64 }
                },
                {
                    "id": "Qwen/Qwen3-4B-Instruct-4bit",
                    "downloads": 640_000_u64,
                    "likes": 910_u64,
                    "trendingScore": 98.5_f64,
                    "pipeline_tag": "text-generation",
                    "lastModified": "2026-09-18T12:00:00.000Z",
                    "tags": ["safetensors", "text-generation", "4-bit"],
                    "safetensors": { "total": 4_022_468_096_u64 },
                    "siblings": [
                        { "rfilename": "model.safetensors", "size": 2_510_000_000_u64 }
                    ]
                },
                {
                    "id": "google/gemma-3-4b-it",
                    "downloads": 420_000_u64,
                    "likes": 750_u64,
                    "trendingScore": 84.2_f64,
                    "pipeline_tag": "image-text-to-text",
                    "lastModified": "2026-09-17T12:00:00.000Z",
                    "tags": ["safetensors", "image-text-to-text"],
                    "safetensors": { "total": 4_300_000_000_u64 }
                },
                {
                    "id": "meta-llama/Llama-3.1-8B-Instruct",
                    "downloads": 800_000_u64,
                    "likes": 2100_u64,
                    "trendingScore": 95.0_f64,
                    "pipeline_tag": "text-generation",
                    "lastModified": "2026-09-16T12:00:00.000Z",
                    "tags": ["safetensors", "text-generation"],
                    "safetensors": { "total": 8_030_261_248_u64 }
                },
                {
                    "id": "bartowski/Llama-3.2-4B-GGUF",
                    "downloads": 100_000_u64,
                    "likes": 400_u64,
                    "trendingScore": 70.0_f64,
                    "pipeline_tag": "text-generation",
                    "lastModified": "2026-09-19T12:00:00.000Z",
                    "tags": ["gguf", "4B"],
                    "siblings": [
                        { "rfilename": "Llama-3.2-4B-Q4_K_M.gguf", "size": 2_400_000_000_u64 }
                    ]
                },
                {
                    "id": "stabilityai/Unsupported-4B-Diffusers",
                    "downloads": 150_000_u64,
                    "likes": 500_u64,
                    "trendingScore": 99.9_f64,
                    "pipeline_tag": "text-to-image",
                    "lastModified": "2026-09-19T12:00:00.000Z",
                    "tags": ["diffusers", "4B"],
                    "siblings": [
                        { "rfilename": "model.onnx", "size": 2_000_000_000_u64 }
                    ]
                }
            ]);
            axum::Json(body)
        }),
    );

    let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
        Ok(l) => l,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "failed to bind mock hub server: {err}"
            );
            return String::new();
        }
    };
    let addr: SocketAddr = match listener.local_addr() {
        Ok(a) => a,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "failed to read mock hub server addr: {err}"
            );
            return String::new();
        }
    };
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!("mock hub server stopped: {err}");
        }
    });
    format!("http://{addr}")
}

#[test]
fn list_model_size_buckets_returns_canonical_seven_descriptors() {
    let buckets = list_model_size_buckets();
    assert_eq!(buckets.len(), 7);
    assert_eq!(buckets[0].bucket, ModelSizeBucketDto::All);
    assert_eq!(buckets[0].id, "all");
    assert_eq!(buckets[0].label, "All");

    assert_eq!(buckets[1].bucket, ModelSizeBucketDto::Sub1B);
    assert_eq!(buckets[1].id, "sub_1b");
    assert_eq!(buckets[1].label, "<1B");

    assert_eq!(buckets[2].bucket, ModelSizeBucketDto::B1To3);
    assert_eq!(buckets[2].id, "1b_3b");
    assert_eq!(buckets[2].label, "1B\u{2013}3B");

    assert_eq!(buckets[3].bucket, ModelSizeBucketDto::B3To5);
    assert_eq!(buckets[3].id, "3b_5b");
    assert_eq!(buckets[3].label, "4B (3B\u{2013}5B)");
    assert_eq!(buckets[3].short_label, "4B");
    assert_eq!(buckets[3].min_params, 3_000_000_000);
    assert_eq!(buckets[3].max_params, 5_500_000_000);

    assert_eq!(buckets[4].bucket, ModelSizeBucketDto::B7To10);
    assert_eq!(buckets[4].id, "7b_10b");
    assert_eq!(buckets[4].label, "8B (7B\u{2013}10B)");
    assert_eq!(buckets[4].short_label, "8B");

    assert_eq!(buckets[5].bucket, ModelSizeBucketDto::B10To20);
    assert_eq!(buckets[5].id, "10b_20b");

    assert_eq!(buckets[6].bucket, ModelSizeBucketDto::Over20B);
    assert_eq!(buckets[6].id, "over_20b");
}

#[tokio::test]
async fn search_hub_models_filters_trending_4b_bucket_and_excludes_unsupported_gguf() {
    let endpoint = spawn_mock_hub_server().await;
    let req = HubSearchRequestDto {
        query: None,
        author: None,
        size_bucket: ModelSizeBucketDto::B3To5,
        sort: HubSortOrderDto::Trending,
        limit: 20,
        compatible_only: true,
        include_pinned: false,
        hub_endpoint: Some(endpoint),
        hub_token_env: None,
    };

    let res = search_hub_models(req).await;
    let items = match res {
        Ok(list) => list,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "search_hub_models failed: {err}"
            );
            return;
        }
    };
    assert_eq!(items.len(), 3);
    assert!(
        !items
            .iter()
            .any(|m| m.repo_id == "stabilityai/Unsupported-4B-Diffusers"),
        "compatible_only must exclude unsupported diffusers/ONNX repo"
    );

    assert_eq!(items[0].repo_id, "Qwen/Qwen3-4B-Instruct-4bit");
    assert_eq!(items[0].author, "Qwen");
    assert_eq!(items[0].model_name, "Qwen3-4B-Instruct-4bit");
    assert_eq!(items[0].formatted_params, "4.0B");
    assert_eq!(items[0].estimated_disk_bytes, Some(2_510_000_000));
    assert!(
        items[0]
            .compatibility_badge
            .to_lowercase()
            .contains("supported")
    );

    assert_eq!(items[1].repo_id, "google/gemma-3-4b-it");
    assert_eq!(items[1].formatted_params, "4.3B");
    assert!(
        items[1]
            .compatibility_badge
            .to_lowercase()
            .contains("supported")
    );

    assert_eq!(items[2].repo_id, "bartowski/Llama-3.2-4B-GGUF");
    assert_eq!(items[2].formatted_params, "4.0B");
    assert!(
        items[2]
            .compatibility_badge
            .to_lowercase()
            .contains("supported"),
        "L190.A GGUF 4B model must be marked supported, got: {}",
        items[2].compatibility_badge
    );
}

#[tokio::test]
async fn search_hub_models_merges_pinned_official_models_and_sorts_by_downloads() {
    let pinned_json = br#"{
        "id": "mlx-community/Qwen3-4B-4bit",
        "downloads": 120000,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "text-generation", "4-bit"],
        "safetensors": { "total": 4022468096 }
    }"#;
    let mut summary = match flm_get::parse_hub_model_single_json(pinned_json) {
        Ok(parsed) => parsed,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "failed to parse pinned model summary: {err}"
            );
            return;
        }
    };
    summary.is_pinned_official = true;
    flm_get::PinnedModelCatalog::record_discovered_models(std::slice::from_ref(&summary));

    let endpoint = spawn_mock_hub_server().await;
    let req = HubSearchRequestDto {
        query: Some("qwen3".to_owned()),
        author: None,
        size_bucket: ModelSizeBucketDto::B3To5,
        sort: HubSortOrderDto::Downloads,
        limit: 10,
        compatible_only: true,
        include_pinned: true,
        hub_endpoint: Some(endpoint),
        hub_token_env: None,
    };

    let res = search_hub_models(req).await;
    let items = match res {
        Ok(list) => list,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "search_hub_models failed: {err}"
            );
            return;
        }
    };
    assert!(
        items.len() >= 2,
        "expected remote Qwen3-4B + pinned official Qwen3-4B, got: {items:?}"
    );
    assert_eq!(items[0].repo_id, "Qwen/Qwen3-4B-Instruct-4bit");
    assert!(
        items
            .iter()
            .any(|m| m.repo_id == "mlx-community/Qwen3-4B-4bit" && m.is_pinned_official),
        "expected pinned official mlx-community/Qwen3-4B-4bit in {items:?}"
    );
}

#[tokio::test]
async fn search_hub_models_supports_optimal_sort_and_populates_optimal_score() {
    let endpoint = spawn_mock_hub_server().await;
    let req = HubSearchRequestDto {
        query: None,
        author: None,
        size_bucket: ModelSizeBucketDto::B3To5,
        sort: HubSortOrderDto::Optimal,
        limit: 20,
        compatible_only: true,
        include_pinned: false,
        hub_endpoint: Some(endpoint),
        hub_token_env: None,
    };

    let items = match search_hub_models(req).await {
        Ok(list) => list,
        Err(err) => {
            assert!(
                err.to_string().is_empty(),
                "search_hub_models(Optimal) failed: {err}"
            );
            return;
        }
    };
    assert_eq!(items.len(), 3);
    assert!(
        items
            .iter()
            .all(|m| m.optimal_score.is_some_and(|s| (0.0..=100.0).contains(&s))),
        "every DTO returned from search_hub_models must include bounded optimal_score: {items:?}"
    );
    assert!(
        items
            .windows(2)
            .all(|pair| pair[0].optimal_score >= pair[1].optimal_score),
        "Optimal sort must order DTOs descending by optimal_score: {items:?}"
    );
}
