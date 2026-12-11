// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and acceptance tests for `L144.B.1`:
//! Hugging Face Hub `hf://<org>/<repo>[:<QUANT>]` quantization tag resolution,
//! split shard collection, multimodal projector pairing, candidate listing on ambiguity,
//! and offline socket-free rejection.
#![cfg(test)]

mod common;

use std::net::SocketAddr;

use axum::{
    Router,
    body::Body,
    extract::Path as AxumPath,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    HubClient, HubError, ModelSourceUri, RepoId,
    hub::{
        extract_quant_tag, extract_shard_index, is_gguf_file, is_mmproj_file, strip_shard_suffix,
    },
};

fn sample_tree_json() -> String {
    r#"[
  {
    "type": "file",
    "oid": "1111111111111111111111111111111111111111",
    "size": 128,
    "path": "README.md"
  },
  {
    "type": "file",
    "oid": "2222222222222222222222222222222222222222",
    "size": 4096,
    "path": "config.json"
  },
  {
    "type": "file",
    "oid": "3333333333333333333333333333333333333333",
    "size": 4294967296,
    "path": "Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"
  },
  {
    "type": "file",
    "oid": "4444444444444444444444444444444444444444",
    "size": 8589934592,
    "path": "qwen2.5-7b-instruct-q8_0.gguf"
  },
  {
    "type": "file",
    "oid": "5555555555555555555555555555555555555555",
    "size": 2147483648,
    "path": "deepseek-v2-lite.Q4_0-00001-of-00004.gguf"
  },
  {
    "type": "file",
    "oid": "6666666666666666666666666666666666666666",
    "size": 2147483648,
    "path": "deepseek-v2-lite.Q4_0-00002-of-00004.gguf"
  },
  {
    "type": "file",
    "oid": "7777777777777777777777777777777777777777",
    "size": 2147483648,
    "path": "deepseek-v2-lite.Q4_0-00003-of-00004.gguf"
  },
  {
    "type": "file",
    "oid": "8888888888888888888888888888888888888888",
    "size": 2147483648,
    "path": "deepseek-v2-lite.Q4_0-00004-of-00004.gguf"
  },
  {
    "type": "file",
    "oid": "9999999999999999999999999999999999999999",
    "size": 536870912,
    "path": "mmproj-model-f16.gguf"
  }
]"#
    .to_owned()
}

async fn handle_tree_api(
    AxumPath((_owner, _repo, _rev)): AxumPath<(String, String, String)>,
) -> Response {
    (
        StatusCode::OK,
        [("content-type", "application/json")],
        Body::from(sample_tree_json()),
    )
        .into_response()
}

async fn spawn_hf_test_server() -> Result<SocketAddr, std::io::Error> {
    let app = Router::new().route(
        "/api/models/{owner}/{repo}/tree/{rev}",
        get(handle_tree_api),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!("Test fixture server error: {err}");
        }
    });
    Ok(addr)
}

#[tokio::test]
async fn test_exact_quant_tag_resolution_case_insensitive() {
    let addr = spawn_hf_test_server()
        .await
        .expect("spawn test fixture server");
    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let repo_id = RepoId::new("test-org", "test-repo").expect("valid repo");

    // Case 1: Exact uppercase tag Q4_K_M
    let selected_q4km = client
        .resolve_hf_quant(&repo_id, Some("Q4_K_M"), None)
        .await
        .expect("resolve Q4_K_M");
    assert_eq!(selected_q4km.quant_tag, "Q4_K_M");
    assert_eq!(selected_q4km.model_files.len(), 1);
    assert_eq!(
        selected_q4km.model_files[0].path,
        "Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"
    );
    assert!(!selected_q4km.is_sharded());

    // Case 2: Exact lowercase tag q8_0 matching Q8_0
    let selected_q80 = client
        .resolve_hf_quant(&repo_id, Some("q8_0"), None)
        .await
        .expect("resolve q8_0 case-insensitively");
    assert_eq!(selected_q80.quant_tag, "Q8_0");
    assert_eq!(selected_q80.model_files.len(), 1);
    assert_eq!(
        selected_q80.model_files[0].path,
        "qwen2.5-7b-instruct-q8_0.gguf"
    );
}

#[tokio::test]
async fn test_split_shard_collection_sorted_order() {
    let addr = spawn_hf_test_server()
        .await
        .expect("spawn test fixture server");
    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let repo_id = RepoId::new("test-org", "test-repo").expect("valid repo");

    // DeepSeek V2 Lite shards: 4 shards of Q4_0
    let selected = client
        .resolve_hf_quant(&repo_id, Some("Q4_0"), None)
        .await
        .expect("resolve sharded Q4_0");

    assert_eq!(selected.quant_tag, "Q4_0");
    assert!(selected.is_sharded());
    // Gate R check: all 4 shards must be present
    assert_eq!(selected.model_files.len(), 4);

    let paths: Vec<&str> = selected.file_paths();
    assert_eq!(
        paths,
        vec![
            "deepseek-v2-lite.Q4_0-00001-of-00004.gguf",
            "deepseek-v2-lite.Q4_0-00002-of-00004.gguf",
            "deepseek-v2-lite.Q4_0-00003-of-00004.gguf",
            "deepseek-v2-lite.Q4_0-00004-of-00004.gguf",
        ]
    );

    // Verify shard indices are strictly increasing 1, 2, 3, 4
    for (i, file) in selected.model_files.iter().enumerate() {
        let expected_idx = i + 1;
        let actual_idx = extract_shard_index(&file.path).expect("shard index exists");
        assert_eq!(actual_idx, expected_idx);
    }
}

#[tokio::test]
async fn test_sibling_mmproj_discovery_and_pairing() {
    let addr = spawn_hf_test_server()
        .await
        .expect("spawn test fixture server");
    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let repo_id = RepoId::new("test-org", "test-repo").expect("valid repo");

    let selected = client
        .resolve_hf_quant(&repo_id, Some("Q4_K_M"), None)
        .await
        .expect("resolve with mmproj pairing");

    assert!(selected.mmproj_file.is_some());
    let mmproj = selected.mmproj_file.as_ref().expect("mmproj present");
    assert_eq!(mmproj.path, "mmproj-model-f16.gguf");
    assert_eq!(mmproj.size, 536_870_912);

    let all_entries = selected.all_entries();
    assert_eq!(all_entries.len(), 2);
    assert_eq!(all_entries[0].path, "Meta-Llama-3-8B-Instruct.Q4_K_M.gguf");
    assert_eq!(all_entries[1].path, "mmproj-model-f16.gguf");

    let download_entries = flm_get::hub::collect_download_entries(&selected);
    assert_eq!(download_entries.len(), 2);
    assert_eq!(
        download_entries[0].path,
        "Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"
    );
    assert_eq!(download_entries[1].path, "mmproj-model-f16.gguf");
}

#[tokio::test]
async fn test_ambiguous_tag_error_lists_candidate_filenames() {
    let addr = spawn_hf_test_server()
        .await
        .expect("spawn test fixture server");
    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let repo_id = RepoId::new("test-org", "test-repo").expect("valid repo");

    // Case 1: Non-existent quant tag Q99
    let err = client
        .resolve_hf_quant(&repo_id, Some("Q99"), None)
        .await
        .expect_err("Q99 does not exist, must error");

    match err {
        HubError::AmbiguousQuantTag {
            tag,
            repo,
            candidates,
        } => {
            assert_eq!(tag, "Q99");
            assert_eq!(repo, "test-org/test-repo");
            assert_ne!(candidates.len(), 0);
            assert!(candidates.contains(&"Meta-Llama-3-8B-Instruct.Q4_K_M.gguf".to_owned()));
            assert!(candidates.contains(&"qwen2.5-7b-instruct-q8_0.gguf".to_owned()));
            assert!(candidates.contains(&"deepseek-v2-lite.Q4_0-00001-of-00004.gguf".to_owned()));
            // Projector files must be excluded from model candidates
            assert!(!candidates.contains(&"mmproj-model-f16.gguf".to_owned()));
        }
        other => panic!("expected AmbiguousQuantTag, got: {other:?}"),
    }

    // Case 2: No quant specified when repo has multiple quants (Q4_K_M, Q8_0, Q4_0)
    let err_none = client
        .resolve_hf_quant(&repo_id, None, None)
        .await
        .expect_err("multiple quants present with no tag specified, must error");

    match err_none {
        HubError::AmbiguousQuantTag {
            tag,
            repo,
            candidates,
        } => {
            assert_eq!(tag, "");
            assert_eq!(repo, "test-org/test-repo");
            assert!(candidates.len() >= 6);
        }
        other => panic!("expected AmbiguousQuantTag, got: {other:?}"),
    }
}

#[tokio::test]
async fn test_offline_mode_rejection_without_opening_sockets() {
    // Configure client with offline = true and an invalid loopback port that has no listener
    let mut config = common::hermetic_config();
    config.offline = true;
    config.endpoint_override = Some("http://127.0.0.1:1".to_owned());
    let client = HubClient::with_config(config);

    let repo_id = RepoId::new("test-org", "test-repo").expect("valid repo");

    let err = client
        .resolve_hf_quant(&repo_id, Some("Q4_K_M"), None)
        .await
        .expect_err("offline client must fail immediately without socket connection");

    assert!(err.is_offline(), "error must be offline rejection");
    match err {
        HubError::Offline { url, reason } => {
            assert!(url.contains("test-org/test-repo"));
            assert!(reason.contains("offline airplane mode"));
        }
        other => panic!("expected HubError::Offline, got: {other:?}"),
    }
}

#[tokio::test]
async fn test_model_source_uri_parsing_and_resolution() {
    let addr = spawn_hf_test_server()
        .await
        .expect("spawn test fixture server");
    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    // Parse hf:// URI with quant tag
    let uri_str = "hf://test-org/test-repo:Q4_K_M";
    let uri = ModelSourceUri::parse(uri_str).expect("valid hf URI");
    assert!(uri.is_hf());
    assert_eq!(uri.quant(), Some("Q4_K_M"));
    assert_eq!(
        uri.repo_id(),
        Some(&RepoId::new("test-org", "test-repo").expect("valid repo"))
    );

    // Resolve via ModelSourceUri
    let selected = client
        .resolve_model_source_uri(&uri)
        .await
        .expect("resolve model source uri");
    assert_eq!(selected.quant_tag, "Q4_K_M");
    assert_eq!(selected.model_files.len(), 1);

    // Parse ollama URI
    let ollama_uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/llama3:8b")
        .expect("valid ollama URI");
    assert!(ollama_uri.is_ollama());
    assert_eq!(ollama_uri.quant(), Some("8b"));

    // Parse local path URI
    let local_uri = ModelSourceUri::parse("file://models/llama.gguf").expect("valid local URI");
    assert!(local_uri.is_local());
    assert_eq!(
        local_uri
            .local_path()
            .map(|p| p.to_string_lossy().to_string()),
        Some("models/llama.gguf".to_owned())
    );
}

#[test]
fn test_utility_extractors() {
    assert!(is_gguf_file("model.gguf"));
    assert!(is_gguf_file("path/to/MODEL.GGUF"));
    assert!(!is_gguf_file("model.safetensors"));

    assert!(is_mmproj_file("mmproj-model-f16.gguf"));
    assert!(is_mmproj_file("models/mmproj-f16.gguf"));
    assert!(!is_mmproj_file("model.Q4_K_M.gguf"));

    assert_eq!(
        extract_quant_tag("Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"),
        Some("Q4_K_M".to_owned())
    );
    assert_eq!(
        extract_quant_tag("qwen2.5-7b-instruct-q8_0.gguf"),
        Some("Q8_0".to_owned())
    );
    assert_eq!(
        extract_quant_tag("deepseek.IQ4_XS.gguf"),
        Some("IQ4_XS".to_owned())
    );
    assert_eq!(extract_quant_tag("README.md"), None);
    assert_eq!(extract_quant_tag("mmproj-model-f16.gguf"), None);

    assert_eq!(
        strip_shard_suffix("model.Q4_0-00001-of-00004"),
        "model.Q4_0"
    );
}
