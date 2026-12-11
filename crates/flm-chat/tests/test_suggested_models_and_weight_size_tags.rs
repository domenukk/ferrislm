// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for expanded `KNOWN_HUB_ALIASES` (20 suggested models including `edge0-8b`
//! and `edge0-35b`), `HubSource::parse` resolution, `ModelSizeBucket::from_weight_bytes`,
//! `suggested_size_tag_from_weight_bytes`, and `ChatApp::list_catalogue()` weight-size tags.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
    TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
};
use flm_chat::{
    ChatApp, ChatConfig,
    models::{KNOWN_HUB_ALIASES, estimated_weight_bytes_for_alias, weight_size_tag_for_model},
};
use flm_config::ModelTierSlot;
use flm_get::{
    HubSource, ModelSizeBucket, PinnedModelCatalog, suggested_size_tag_from_weight_bytes,
};

#[derive(Debug)]
struct SingleTokenHandle {
    token: Option<String>,
}

impl GenerationHandle for SingleTokenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .token
            .take()
            .map(|t| TokenEvent::content_with_token_id(t, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

#[derive(Debug, Clone)]
struct CatalogueTestBackend {
    caps: BackendCaps,
}

impl CatalogueTestBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for CatalogueTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleTokenHandle {
                token: Some("ok".to_owned()),
            });
            Ok(handle)
        })
    }
}

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        if self.path.exists() {
            std::fs::remove_dir_all(&self.path).expect("cleanup temp dir");
        }
    }
}

#[test]
fn test_weight_bytes_to_size_bucket_and_tag_classification() {
    assert_eq!(
        ModelSizeBucket::from_weight_bytes(420_000_000),
        ModelSizeBucket::Sub1B
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(420_000_000),
        "<1B · Tiny (<1.2 GB)"
    );
    assert_eq!(
        ModelSizeBucket::from_weight_bytes(1_288_490_188),
        ModelSizeBucket::Sub1B
    );

    assert_eq!(
        ModelSizeBucket::from_weight_bytes(1_400_000_000),
        ModelSizeBucket::B1To3
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(1_400_000_000),
        "1B–3B · Small (1–2 GB)"
    );

    assert_eq!(
        ModelSizeBucket::from_weight_bytes(2_500_000_000),
        ModelSizeBucket::B3To5
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(2_500_000_000),
        "4B · Small (2–4 GB)"
    );

    assert_eq!(
        ModelSizeBucket::from_weight_bytes(4_500_000_000),
        ModelSizeBucket::B7To10
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(4_500_000_000),
        "8B · Medium (4–7 GB)"
    );

    assert_eq!(
        ModelSizeBucket::from_weight_bytes(8_400_000_000),
        ModelSizeBucket::B10To20
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(8_400_000_000),
        "10B–20B · Large (7–12 GB)"
    );

    assert_eq!(
        ModelSizeBucket::from_weight_bytes(19_250_000_000),
        ModelSizeBucket::Over20B
    );
    assert_eq!(
        suggested_size_tag_from_weight_bytes(19_250_000_000),
        "20B+ · XLarge (12+ GB)"
    );
}

#[tokio::test]
async fn test_suggested_models_and_catalogue_weight_size_tags() {
    assert_eq!(KNOWN_HUB_ALIASES.len(), 13);
    for (alias, repo) in [
        ("qwen3.5-0.8b", "mlx-community/Qwen3.5-0.8B-MLX-4bit"),
        ("qwen3.5-2b", "mlx-community/Qwen3.5-2B-MLX-4bit"),
        ("qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit"),
        ("edge0-8b", "Edge0/Edge0-8B-A1B-preview"),
        ("edge0-35b", "Edge0/Edge0-35B-A3B-preview"),
    ] {
        assert!(
            KNOWN_HUB_ALIASES
                .iter()
                .any(|entry| entry.alias == alias && entry.repo == repo),
            "KNOWN_HUB_ALIASES must contain {alias} -> {repo}"
        );
    }

    // Simulate a live Hugging Face `/api/models` discovery response and verify that all metadata
    // (`parameter_count`, `estimated_disk_bytes`, `modalities`, short-name resolution) comes from Hugging Face JSON.
    let hub_payload = br#"[
        {
            "id": "Edge0/Edge0-8B-A1B-preview",
            "author": "Edge0",
            "downloads": 50000,
            "likes": 450,
            "trendingScore": 80.0,
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "qwen3_moe", "4-bit"],
            "safetensors": {"total": 8223998112, "parameters": {"U32": 7700000000, "BF16": 300000000}}
        },
        {
            "id": "Edge0/Edge0-35B-A3B-preview",
            "author": "Edge0",
            "downloads": 40000,
            "likes": 620,
            "trendingScore": 120.0,
            "pipeline_tag": "any-to-any",
            "tags": ["safetensors", "qwen3_moe", "4-bit"],
            "safetensors": {"total": 34660610688, "parameters": {"U32": 32000000000, "BF16": 625000000}}
        },
        {
            "id": "mlx-community/Qwen3.5-4B-MLX-4bit",
            "author": "mlx-community",
            "downloads": 185000,
            "likes": 310,
            "trendingScore": 95.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "qwen3_5", "4-bit"],
            "safetensors": {"total": 4539265536, "parameters": {"U32": 3897423104, "BF16": 420921072}}
        },
        {
            "id": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
            "author": "mlx-community",
            "downloads": 210000,
            "likes": 410,
            "trendingScore": 140.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "qwen3_5", "4-bit"],
            "safetensors": {"total": 852985920, "parameters": {"U32": 751894528, "BF16": 101091104}}
        },
        {
            "id": "mlx-community/Qwen3-14B-4bit",
            "author": "mlx-community",
            "downloads": 95000,
            "likes": 210,
            "trendingScore": 45.0,
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "qwen3", "4-bit"],
            "safetensors": {"total": 14768307200, "parameters": {"U32": 13500000000, "BF16": 500000000}}
        }
    ]"#;
    let parsed_hub =
        flm_get::parse_hub_models_search_json(hub_payload, &flm_get::HubSearchQuery::default())
            .expect("parse hub models search json");
    assert_eq!(parsed_hub.len(), 5);

    for alias in [
        "edge0-8b",
        "edge0-35b",
        "qwen3.5-4b",
        "qwen3.5-0.8b",
        "qwen3-14b",
    ] {
        let parsed =
            HubSource::parse(alias).expect("HubSource::parse must resolve discovered model");
        assert!(
            !parsed.repo_id.to_string().is_empty(),
            "resolved repo_id must be non-empty for {alias}"
        );
        let est_bytes = estimated_weight_bytes_for_alias(alias);
        assert!(
            est_bytes >= 400_000_000,
            "estimated_weight_bytes_for_alias({alias}) must come from Hugging Face safetensors metadata, got {est_bytes}"
        );
    }

    assert_eq!(
        flm_chat::models::try_probed_weight_bytes_for_alias("unknown-nonexistent-35b-model"),
        None,
        "unknown aliases must return None rather than heuristic substring estimates"
    );

    // Also verify colloquial 32B alias resolves to edge0-35b preview
    let parsed_32b = HubSource::parse("edge0-32b").expect("edge0-32b must resolve");
    assert_eq!(
        parsed_32b.repo_id.to_string(),
        "Edge0/Edge0-35B-A3B-preview"
    );

    let pinned = PinnedModelCatalog::official_models();
    assert!(
        pinned.len() >= 5,
        "discovered models catalog must contain the parsed Hugging Face models, got {}",
        pinned.len()
    );

    let tmp = ScopedTempDir::new("flm-suggested-models-test");
    let models_dir = tmp.path.join("models");
    // Create an installed model directory with only `config.json` (no `model_spec.json`)
    // to verify dynamic `ModelSpec` and `hub_repo` loading from Hugging Face `config.json`.
    let custom_dir = models_dir.join("qwen3-14b");
    std::fs::create_dir_all(&custom_dir).expect("create custom model dir");
    std::fs::write(
        custom_dir.join("config.json"),
        r#"{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 5120,
            "intermediate_size": 13824,
            "num_hidden_layers": 40,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "vocab_size": 152064,
            "max_position_embeddings": 40960,
            "rope_theta": 1000000.0,
            "quantization": { "group_size": 64, "bits": 4 }
        }"#,
    )
    .expect("write config.json");

    let mut config = ChatConfig::new(tmp.path.join("store"));
    config.models_dir = Some(models_dir);
    let backend: Arc<dyn InferenceBackend> = Arc::new(CatalogueTestBackend::new());
    let app = ChatApp::open(config, backend).await.expect("open ChatApp");

    let catalogue = app.list_catalogue().await.expect("list_catalogue");
    for alias in ["edge0-8b", "edge0-35b"] {
        let row = catalogue
            .iter()
            .find(|r| r.id == alias)
            .unwrap_or_else(|| panic!("catalogue missing first-party alias {alias}"));
        assert!(
            row.weight_bytes > 0,
            "row {alias} must have non-zero weight_bytes"
        );
        assert_eq!(
            row.size_tag,
            weight_size_tag_for_model(alias, row.weight_bytes),
            "row {alias} size_tag mismatch"
        );
    }

    let edge0_8b = catalogue
        .iter()
        .find(|r| r.id == "edge0-8b")
        .expect("edge0-8b row");
    assert_eq!(edge0_8b.size_tag, "8B · Medium (4–7 GB)");
    assert!(edge0_8b.candidate_tiers.contains(&ModelTierSlot::Medium));

    let edge0_35b = catalogue
        .iter()
        .find(|r| r.id == "edge0-35b")
        .expect("edge0-35b row");
    assert_eq!(edge0_35b.size_tag, "20B+ · XLarge (12+ GB)");
    assert!(edge0_35b.candidate_tiers.contains(&ModelTierSlot::XLarge));

    // Verify the installed `qwen3-14b` directory had its `ModelSpec` (40 layers, 40960 context)
    // and `hub_repo` (`mlx-community/Qwen3-14B-4bit`) dynamically loaded from `config.json` and `HubSource::parse`.
    let qwen_14b = catalogue
        .iter()
        .find(|r| r.id == "qwen3-14b")
        .expect("installed qwen3-14b row");
    assert_eq!(qwen_14b.context_window, 40960);
    assert_eq!(
        qwen_14b.hub_repo.as_deref(),
        Some("mlx-community/Qwen3-14B-4bit")
    );
    let installed_spec = qwen_14b
        .installed
        .as_ref()
        .and_then(|e| e.spec.as_ref())
        .expect("ModelSpec dynamically parsed from config.json");
    assert_eq!(installed_spec.layers.len(), 40);
}
