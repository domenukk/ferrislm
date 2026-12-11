// verification-level: V5
//! Integration tests for `flm-get` URL parsing, HTTP Range resumption, and LFS SHA-256 verification.
//!
//! Every test runs against an in-process fixture server or an injected mock transport; none of
//! them opens a socket to a real hub (`L84.D.5`).
#![cfg(test)]
mod common;

use std::{net::SocketAddr, sync::Arc};

use ::axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    HubClient, HubDownloadProgress, HubError, HubProvider, HubSource,
    constants::{
        DEFAULT_HF_OWNER, FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER, FILE_VERIFIED_MANIFEST,
    },
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
#[test]
fn test_hub_source_parsing_url_and_shorthand() {
    let url = "https://huggingface.co/Edge0/Edge0-35B-A3B-preview/tree/main";
    let parsed = HubSource::parse(url).expect("parse HF tree URL");
    assert_eq!(parsed.provider, HubProvider::HuggingFace);
    assert_eq!(parsed.repo_id.owner(), DEFAULT_HF_OWNER);
    assert_eq!(parsed.repo_id.name(), "Edge0-35B-A3B-preview");
    assert_eq!(parsed.revision.as_str(), "main");
    let resolve_url = "https://huggingface.co/Edge0/Edge0-35B-A3B-preview/resolve/v2.1";
    let parsed_res = HubSource::parse(resolve_url).expect("parse HF resolve URL");
    assert_eq!(parsed_res.revision.as_str(), "v2.1");
    let short = HubSource::parse("Edge0/Edge0-35B-A3B-preview@dev").expect("parse shorthand");
    assert_eq!(short.repo_id.owner(), DEFAULT_HF_OWNER);
    assert_eq!(short.repo_id.name(), "Edge0-35B-A3B-preview");
    assert_eq!(short.revision.as_str(), "dev");
    let alias = HubSource::parse("edge0-35b").expect("parse short alias");
    assert_eq!(alias.repo_id.owner(), DEFAULT_HF_OWNER);
    assert_eq!(alias.repo_id.name(), "Edge0-35B-A3B-preview");
    let alias_32 = HubSource::parse("edge0-32b").expect("parse short alias 32b");
    assert_eq!(alias_32.repo_id.owner(), DEFAULT_HF_OWNER);
    assert_eq!(alias_32.repo_id.name(), "Edge0-35B-A3B-preview");
    let alias_bare_35 = HubSource::parse("35b").expect("parse bare 35b alias");
    assert_eq!(alias_bare_35.repo_id.owner(), DEFAULT_HF_OWNER);
    assert_eq!(alias_bare_35.repo_id.name(), "Edge0-35B-A3B-preview");
    // Security: reject path traversal
    assert!(HubSource::parse("../etc/passwd").is_err());
    assert!(HubSource::parse("owner/../repo").is_err());
}
#[derive(Clone)]
struct MockServerState {
    config_bytes: Vec<u8>,
    weights_bytes: Vec<u8>,
    weights_sha256: String,
    corrupt_weights: bool,
}
async fn handle_tree(State(state): State<Arc<MockServerState>>) -> Response {
    let config_oid = flm_get::verify::compute_git_blob_sha1_hex(&state.config_bytes);
    let tree_json = format!(
        r#"[
  {{
    "type": "file",
    "oid": "{}",
    "size": {},
    "path": "config.json"
  }},
  {{
    "type": "file",
    "oid": "2222222222222222222222222222222222222222",
    "size": {},
    "lfs": {{
      "oid": "{}",
      "size": {},
      "pointerSize": 130
    }},
    "path": "model.safetensors"
  }}
]"#,
        config_oid,
        state.config_bytes.len(),
        state.weights_bytes.len(),
        state.weights_sha256,
        state.weights_bytes.len()
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(tree_json),
    )
        .into_response()
}
async fn handle_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
    State(state): State<Arc<MockServerState>>,
) -> Response {
    let payload: Vec<u8> = match file_path.as_str() {
        "config.json" => state.config_bytes.clone(),
        "model.safetensors" => {
            let mut b = state.weights_bytes.clone();
            if state.corrupt_weights
                && !b.is_empty()
                && let Some(first) = b.first_mut()
            {
                *first ^= 0xFF;
            }
            b
        }
        _ => {
            return (StatusCode::NOT_FOUND, Body::from("not found")).into_response();
        }
    };
    if let Some(range_val) = headers.get(header::RANGE).and_then(|h| h.to_str().ok())
        && let Some(prefix) = range_val.strip_prefix("bytes=")
        && let Some((start_str, _)) = prefix.split_once('-')
        && let Ok(start) = start_str.parse::<usize>()
    {
        if start >= payload.len() {
            return (
                StatusCode::RANGE_NOT_SATISFIABLE,
                Body::from("range not satisfiable"),
            )
                .into_response();
        }
        let slice = payload.get(start..).map_or_else(Vec::new, <[u8]>::to_vec);
        let content_range = format!("bytes {}-{}/{}", start, payload.len() - 1, payload.len());
        return (
            StatusCode::PARTIAL_CONTENT,
            [(header::CONTENT_RANGE, content_range)],
            Body::from(slice),
        )
            .into_response();
    }
    (StatusCode::OK, Body::from(payload)).into_response()
}
async fn spawn_mock_hub(
    corrupt_weights: bool,
) -> Result<(SocketAddr, Arc<MockServerState>), std::io::Error> {
    let config_bytes = br#"{"architectures":["LlamaForCausalLM"]}"#.to_vec();
    let header = br#"{"metadata":{}}"#.to_vec();
    let n = header.len() as u64;
    let mut weights_bytes = Vec::new();
    weights_bytes.extend(&n.to_le_bytes());
    weights_bytes.extend(&header);
    weights_bytes.extend((0..4096u32).flat_map(u32::to_le_bytes));
    let mut hasher = Sha256::new();
    hasher.update(&weights_bytes);
    let weights_sha256 = hex::encode(hasher.finalize());
    let state = Arc::new(MockServerState {
        config_bytes,
        weights_bytes,
        weights_sha256,
        corrupt_weights,
    });
    let app = Router::new()
        .route("/api/models/{owner}/{repo}/tree/{rev}", get(handle_tree))
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*file_path}",
            get(handle_resolve),
        )
        .with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(e) = ::axum::serve(listener, app).await {
            tracing::error!("mock axum server error: {e}");
        }
    });
    Ok((addr, state))
}
#[tokio::test]
async fn test_download_and_range_resume_and_verification() {
    let (addr, state) = spawn_mock_hub(false).await.expect("spawn mock hub");
    let base_url = format!("http://{addr}");
    let source = HubSource::parse(&format!("{base_url}/test-org/test-model/tree/main"))
        .expect("parse mock url");
    let temp = tempdir().expect("create tempdir");
    let models_dir = temp.path();
    let target_dir = models_dir.join("test-model");
    std::fs::create_dir_all(&target_dir).expect("create target dir");
    // Pre-populate a partial download (.part file with first 1024 bytes) to test HTTP Range resume
    let part_path = target_dir.join("model.safetensors.part");
    std::fs::write(&part_path, &state.weights_bytes[..1024]).expect("write partial weights");
    let client = HubClient::with_config(common::hermetic_config());
    let mut progress_events = Vec::new();
    let result_dir = client
        .download_repo(&source, models_dir, None, |progress| {
            progress_events.push(progress);
        })
        .await
        .expect("download_repo succeeds");
    assert_eq!(result_dir, target_dir);
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(!target_dir.join(FILE_FAILED_MARKER).exists());
    assert!(target_dir.join(FILE_VERIFIED_MANIFEST).exists());
    assert!(!part_path.exists());
    let final_config = std::fs::read(target_dir.join("config.json")).expect("read final config");
    assert_eq!(final_config, state.config_bytes);
    let final_weights =
        std::fs::read(target_dir.join("model.safetensors")).expect("read final weights");
    assert_eq!(final_weights, state.weights_bytes);
    assert!(
        progress_events
            .iter()
            .any(|p| matches!(p, HubDownloadProgress::Ready { .. }))
    );
}
#[tokio::test]
async fn test_sha256_mismatch_fails_and_writes_failed_marker() {
    let (addr, _state) = spawn_mock_hub(true).await.expect("spawn mock hub");
    let base_url = format!("http://{addr}");
    let source = HubSource::parse(&format!("{base_url}/test-org/test-model/tree/main"))
        .expect("parse mock url");
    let temp = tempdir().expect("create tempdir");
    let models_dir = temp.path();
    let client = HubClient::with_config(common::hermetic_config());
    let res = client
        .download_repo(&source, models_dir, None, |_progress| {})
        .await;
    assert!(matches!(res, Err(HubError::ChecksumMismatch { .. })));
    let target_dir = models_dir.join("test-model");
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(target_dir.join(FILE_FAILED_MARKER).exists());
}
async fn spawn_sharded_mock_hub() -> Result<SocketAddr, std::io::Error> {
    let header = br#"{"__metadata":{}}"#.to_vec();
    let n = header.len() as u64;
    let mut shard1 = Vec::new();
    shard1.extend(&n.to_le_bytes());
    shard1.extend(&header);
    shard1.extend(vec![0xAA; 2048]);

    let mut shard2 = Vec::new();
    shard2.extend(&n.to_le_bytes());
    shard2.extend(&header);
    shard2.extend(vec![0xBB; 2048]);
    let index_bytes = br#"{"weight_map":{"w1":"model-00001-of-00002.safetensors","w2":"model-00002-of-00002.safetensors"}}"#.to_vec();
    let mut h1 = Sha256::new();
    h1.update(&shard1);
    let sha1 = hex::encode(h1.finalize());
    let mut h2 = Sha256::new();
    h2.update(&shard2);
    let sha2 = hex::encode(h2.finalize());
    let index_oid = flm_get::verify::compute_git_blob_sha1_hex(&index_bytes);
    let tree_json = format!(
        r#"[
  {{
    "type": "file",
    "oid": "{}",
    "size": {},
    "path": "model.safetensors.index.json"
  }},
  {{
    "type": "file",
    "oid": "2222222222222222222222222222222222222222",
    "size": {},
    "lfs": {{ "oid": "{}", "size": {}, "pointerSize": 130 }},
    "path": "model-00001-of-00002.safetensors"
  }},
  {{
    "type": "file",
    "oid": "3333333333333333333333333333333333333333",
    "size": {},
    "lfs": {{ "oid": "{}", "size": {}, "pointerSize": 130 }},
    "path": "model-00002-of-00002.safetensors"
  }}
]"#,
        index_oid,
        index_bytes.len(),
        shard1.len(),
        sha1,
        shard1.len(),
        shard2.len(),
        sha2,
        shard2.len()
    );
    let app = Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            get(move || {
                let body = tree_json.clone();
                async move {
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        Body::from(body),
                    )
                        .into_response()
                }
            }),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*file_path}",
            get(
                move |AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(
                    String,
                    String,
                    String,
                    String,
                )>| {
                    let s1 = shard1.clone();
                    let s2 = shard2.clone();
                    let idx = index_bytes.clone();
                    async move {
                        let bytes = match file_path.as_str() {
                            "model.safetensors.index.json" => idx,
                            "model-00001-of-00002.safetensors" => s1,
                            "model-00002-of-00002.safetensors" => s2,
                            _ => {
                                return (StatusCode::NOT_FOUND, Body::empty()).into_response();
                            }
                        };
                        (StatusCode::OK, Body::from(bytes)).into_response()
                    }
                },
            ),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(e) = ::axum::serve(listener, app).await {
            tracing::error!("mock sharded axum server error: {e}");
        }
    });
    Ok(addr)
}
#[tokio::test]
async fn test_sharded_repository_download_and_cached_re_run() {
    let addr = spawn_sharded_mock_hub()
        .await
        .expect("spawn sharded mock hub");
    let source = HubSource::parse(&format!("http://{addr}/test-org/sharded-test/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("tempdir");
    let client = HubClient::with_config(common::hermetic_config());
    let dir = client
        .download_repo(&source, temp.path(), None, |_p| {})
        .await
        .expect("first download succeeds");
    assert!(dir.join("model.safetensors.index.json").exists());
    assert!(dir.join("model-00001-of-00002.safetensors").exists());
    assert!(dir.join("model-00002-of-00002.safetensors").exists());
    assert!(dir.join(FILE_VERIFIED_MANIFEST).exists());
    // Second run must hit verified manifest cache and succeed cleanly
    let dir2 = client
        .download_repo(&source, temp.path(), None, |_p| {})
        .await
        .expect("cached re-run succeeds");
    assert_eq!(dir, dir2);
}
/// Serves an `Edge0/Edge0-35B-A3B-preview`-shaped tree (safetensors index plus four LFS shards
/// with SHA-256 digests) from an in-process server, replacing the former live `huggingface.co`
/// query (`L84.D.5`).
async fn spawn_edge0_35b_shaped_tree_server() -> Result<SocketAddr, std::io::Error> {
    const SHARD_COUNT: usize = 4;
    const SHARD_BYTES: usize = 4096;
    let mut entries = vec![
        r#"{"type":"file","oid":"1111111111111111111111111111111111111111","size":64,"path":"model.safetensors.index.json"}"#.to_owned(),
    ];
    for shard in 1..=SHARD_COUNT {
        let sha256 = format!("{shard:064x}");
        entries.push(format!(
            r#"{{"type":"file","oid":"{shard:040x}","size":{SHARD_BYTES},"lfs":{{"oid":"{sha256}","size":{SHARD_BYTES},"pointerSize":134}},"path":"model-{shard:05}-of-{SHARD_COUNT:05}.safetensors"}}"#
        ));
    }
    let tree_json = format!("[{}]", entries.join(","));
    let app = Router::new().route(
        "/api/models/{owner}/{repo}/tree/{rev}",
        get(move || {
            let body = tree_json.clone();
            async move {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    Body::from(body),
                )
                    .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(e) = ::axum::serve(listener, app).await {
            tracing::error!("mock tree axum server error: {e}");
        }
    });
    Ok(addr)
}
#[tokio::test]
async fn test_hf_tree_manifest_edge0_35b_shape_from_fixture() {
    let addr = spawn_edge0_35b_shaped_tree_server()
        .await
        .expect("spawn tree fixture server");
    let source = HubSource::parse(&format!(
        "http://{addr}/Edge0/Edge0-35B-A3B-preview/tree/main"
    ))
    .expect("parse fixture tree URL");
    let client = HubClient::with_config(common::hermetic_config());
    let files = client
        .list_repo_files(&source)
        .await
        .expect("query fixture repo tree manifest");
    assert!(
        files
            .iter()
            .any(|f| f.path == "model.safetensors.index.json"),
        "expected sharded safetensors index in Edge0-35B-A3B-preview manifest"
    );
    assert!(
        files
            .iter()
            .any(|f| f.path == "model-00001-of-00004.safetensors" && f.expected_sha256().is_some()),
        "expected shard 1 with LFS SHA-256 in Edge0-35B-A3B-preview manifest"
    );
    assert!(
        files
            .iter()
            .any(|f| f.path == "model-00004-of-00004.safetensors" && f.expected_sha256().is_some()),
        "expected shard 4 with LFS SHA-256 in Edge0-35B-A3B-preview manifest"
    );
}
#[tokio::test]
async fn test_resume_from_partial_dest_and_complete_full_part_without_416() {
    let (addr, state) = spawn_mock_hub(false).await.expect("spawn mock hub");
    let base_url = format!("http://{addr}");
    let source = HubSource::parse(&format!("{base_url}/test-org/test-model/tree/main"))
        .expect("parse mock url");
    let temp = tempdir().expect("create tempdir");
    let models_dir = temp.path();
    let target_dir = models_dir.join("test-model");
    std::fs::create_dir_all(&target_dir).expect("create target dir");
    // 1. Write an un-suffixed partial destination file for config.json (half its bytes)
    let half_config = state.config_bytes.len() >> 1;
    std::fs::write(
        target_dir.join("config.json"),
        &state.config_bytes[..half_config],
    )
    .expect("write partial config.json");
    // 2. Write a 100%-complete .part file for model.safetensors (simulating interruption before final rename).
    // If the client attempted a Range request starting at `len`, the server would return 416 Range Not Satisfiable.
    let part_path = target_dir.join("model.safetensors.part");
    std::fs::write(&part_path, &state.weights_bytes).expect("write complete .part file");
    let client = HubClient::with_config(common::hermetic_config());
    let result_dir = client
        .download_repo(&source, models_dir, None, |_progress| {})
        .await
        .expect("download_repo succeeds by adopting partial dest and completing full .part");
    assert_eq!(result_dir, target_dir);
    assert!(!part_path.exists());
    assert_eq!(
        std::fs::read(target_dir.join("config.json")).expect("read config.json"),
        state.config_bytes
    );
    assert_eq!(
        std::fs::read(target_dir.join("model.safetensors")).expect("read model.safetensors"),
        state.weights_bytes
    );
}
#[cfg(unix)]
#[test]
fn test_check_disk_budget() {
    let temp = tempdir().expect("tempdir");
    let res =
        HubClient::with_config(common::hermetic_config()).check_disk_budget(temp.path(), 1024);
    assert!(res.is_ok(), "Small size should pass");
    let res = HubClient::with_config(common::hermetic_config())
        .check_disk_budget(temp.path(), u64::MAX >> 1);
    assert!(
        matches!(res, Err(HubError::InsufficientDiskSpace { .. })),
        "Huge size should fail"
    );
}

#[tokio::test]
async fn test_safetensors_padding() {
    let header = br#"{"keys": "values"}"#.to_vec();
    let n = header.len() as u64;
    let mut st_content = Vec::new();
    st_content.extend(&n.to_le_bytes());
    st_content.extend(&header);
    st_content.extend(&[0x11, 0x22, 0x33, 0x44]); // weights

    let tree_json = format!(
        r#"[{{
            "type": "file",
            "oid": "1111111111111111111111111111111111111111",
            "size": {},
            "lfs": {{ "oid": "b53f112c18fcf4c6ae2176d36b494822ed75fd1099140ce741ed5fc346ac2dc3", "size": {}, "pointerSize": 130 }},
            "path": "model.safetensors"
        }}]"#,
        st_content.len(),
        st_content.len()
    );

    let app = ::axum::Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            ::axum::routing::get(move || {
                let body = tree_json.clone();
                async move {
                    (
                        ::axum::http::StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        ::axum::body::Body::from(body),
                    )
                        .into_response()
                }
            }),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*file_path}",
            ::axum::routing::get(move || {
                let st = st_content.clone();
                async move {
                    (::axum::http::StatusCode::OK, ::axum::body::Body::from(st)).into_response()
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        ::axum::serve(listener, app).await.unwrap();
    });

    let source = HubSource::parse(&format!("http://{addr}/test-org/st-test/tree/main")).unwrap();
    let temp = tempdir().unwrap();
    let client = HubClient::with_config(common::hermetic_config());

    let dir = client
        .download_repo(&source, temp.path(), None, |progress| {
            tracing::trace!(?progress, "download progress");
        })
        .await
        .unwrap();
    let file = dir.join("model.safetensors");
    let content = std::fs::read(&file).unwrap();

    // Check if lengths are aligned
    let len_prefix = u64::from_le_bytes(content[0..8].try_into().unwrap());
    assert_eq!((8 + len_prefix) % 4096, 0);
    assert!(content.ends_with(&[0x11, 0x22, 0x33, 0x44]));
}

#[derive(Debug)]
struct MockSeamTransport {
    tree_url: String,
    tree_json: Vec<u8>,
    resolve_url: String,
    resolve_payload: Vec<u8>,
}

impl flm_get::HubTransport for MockSeamTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        _auth: Option<&'a flm_get::HubToken>,
    ) -> flm_get::BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        Box::pin(async move {
            if url == self.tree_url {
                Ok(self.tree_json.clone())
            } else if url == self.resolve_url {
                Ok(self.resolve_payload.clone())
            } else {
                Err(HubError::Http {
                    status: 404,
                    url: url.to_owned(),
                    message: "Not Found".to_owned(),
                })
            }
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _req_headers: &'a flm_get::RangeRequestHeaders,
        _auth: Option<&'a flm_get::HubToken>,
        sink: flm_get::ChunkSink<'a>,
    ) -> flm_get::BoxFuture<'a, flm_get::Result<flm_get::RangeResponseMeta>> {
        Box::pin(async move {
            if url == self.resolve_url {
                sink(&self.resolve_payload)?;
                Ok(flm_get::RangeResponseMeta {
                    status: flm_get::RangeStatus::Ok200,
                    etag: Some("\"mock-etag\"".to_owned()),
                    content_range_total: Some(self.resolve_payload.len() as u64),
                })
            } else {
                Err(HubError::Http {
                    status: 404,
                    url: url.to_owned(),
                    message: "Not Found".to_owned(),
                })
            }
        })
    }
}

#[tokio::test]
async fn test_hub_client_with_custom_transport() {
    let source = HubSource::parse("https://huggingface.co/test-org/custom-test/tree/main").unwrap();
    let tree_url = source
        .provider
        .api_tree_url(&source.repo_id, &source.revision);
    let resolve_url =
        source
            .provider
            .resolve_file_url(&source.repo_id, &source.revision, "config.json");

    let tree_json = br#"[
      {
        "type": "file",
        "oid": "1111111111111111111111111111111111111111",
        "size": 20,
        "path": "config.json"
      }
    ]"#
    .to_vec();
    let resolve_payload = b"{\"model_type\":\"flm\"}".to_vec();

    let transport = Arc::new(MockSeamTransport {
        tree_url,
        tree_json,
        resolve_url,
        resolve_payload: resolve_payload.clone(),
    });

    let client = HubClient::with_transport(common::hermetic_config(), transport);

    // 1. Test list_repo_files via injected transport
    let files = client.list_repo_files(&source).await.unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, "config.json");
    assert_eq!(files[0].size, 20);

    // 2. Test resolve via injected transport
    let content = client.resolve(&source, "config.json").await.unwrap();
    assert_eq!(content, resolve_payload);
}

#[derive(Debug)]
struct GatedMockTransport {
    valid_token: String,
    tree_url: String,
    tree_json: Vec<u8>,
    resolve_url: String,
    resolve_payload: Vec<u8>,
}

impl flm_get::HubTransport for GatedMockTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        auth: Option<&'a flm_get::HubToken>,
    ) -> flm_get::BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        Box::pin(async move {
            let is_authed = auth.is_some_and(|t| t.as_str() == self.valid_token);
            if !is_authed {
                return Err(HubError::Http {
                    status: 401,
                    url: url.to_owned(),
                    message: "Unauthorized: gated repository access required".to_owned(),
                });
            }
            if url == self.tree_url {
                Ok(self.tree_json.clone())
            } else if url == self.resolve_url {
                Ok(self.resolve_payload.clone())
            } else {
                Err(HubError::Http {
                    status: 404,
                    url: url.to_owned(),
                    message: "Not Found".to_owned(),
                })
            }
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _req_headers: &'a flm_get::RangeRequestHeaders,
        auth: Option<&'a flm_get::HubToken>,
        sink: flm_get::ChunkSink<'a>,
    ) -> flm_get::BoxFuture<'a, flm_get::Result<flm_get::RangeResponseMeta>> {
        Box::pin(async move {
            let is_authed = auth.is_some_and(|t| t.as_str() == self.valid_token);
            if !is_authed {
                return Err(HubError::Http {
                    status: 401,
                    url: url.to_owned(),
                    message: "Unauthorized: gated repository access required".to_owned(),
                });
            }
            if url == self.resolve_url {
                sink(&self.resolve_payload)?;
                Ok(flm_get::RangeResponseMeta {
                    status: flm_get::RangeStatus::Ok200,
                    etag: Some("\"gated-etag\"".to_owned()),
                    content_range_total: Some(self.resolve_payload.len() as u64),
                })
            } else {
                Err(HubError::Http {
                    status: 404,
                    url: url.to_owned(),
                    message: "Not Found".to_owned(),
                })
            }
        })
    }
}

#[test]
fn test_hub_token_debug_and_display_redaction() {
    let secret = "hf_secret_confidential_token_98765";
    let token = flm_get::HubToken::new(secret);
    assert_eq!(
        format!("{token:?}"),
        "HubToken(***)",
        "HubToken Debug must print HubToken(***)"
    );
    assert_eq!(
        format!("{token}"),
        "HubToken(***)",
        "HubToken Display must print HubToken(***)"
    );
    assert_eq!(token.as_str(), secret);
    assert_eq!(token.bearer_header_value(), format!("Bearer {secret}"));
}

#[tokio::test]
async fn test_gated_repo_fixture_returns_auth_required() {
    let source =
        HubSource::parse("https://huggingface.co/gated-org/secret-model/tree/main").unwrap();
    let tree_url = source
        .provider
        .api_tree_url(&source.repo_id, &source.revision);
    let resolve_url =
        source
            .provider
            .resolve_file_url(&source.repo_id, &source.revision, "config.json");

    let tree_json = br#"[
      {
        "type": "file",
        "oid": "1111111111111111111111111111111111111111",
        "size": 20,
        "path": "config.json"
      }
    ]"#
    .to_vec();
    let resolve_payload = b"{\"model_type\":\"gated-flm\"}".to_vec();

    let transport = Arc::new(GatedMockTransport {
        valid_token: "hf_valid_token_abc".to_owned(),
        tree_url,
        tree_json,
        resolve_url,
        resolve_payload: resolve_payload.clone(),
    });

    // 1. Unauthenticated client fails with HubError::AuthRequired
    let unauthed_client = HubClient::with_transport(common::hermetic_config(), transport.clone());
    let err_list = unauthed_client.list_repo_files(&source).await.unwrap_err();
    match err_list {
        HubError::AuthRequired { ref repo } => assert_eq!(repo, "gated-org/secret-model"),
        other => panic!("Expected HubError::AuthRequired, got: {other:?}"),
    }

    let err_resolve = unauthed_client
        .resolve(&source, "config.json")
        .await
        .unwrap_err();
    match err_resolve {
        HubError::AuthRequired { ref repo } => assert_eq!(repo, "gated-org/secret-model"),
        other => panic!("Expected HubError::AuthRequired, got: {other:?}"),
    }

    // 2. Authenticated client with valid token succeeds
    let authed_config = common::hermetic_config()
        .with_hub_token(Some(flm_get::HubToken::new("hf_valid_token_abc")));
    let authed_client = HubClient::with_transport(authed_config, transport);

    let files = authed_client.list_repo_files(&source).await.unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, "config.json");

    let payload = authed_client.resolve(&source, "config.json").await.unwrap();
    assert_eq!(payload, resolve_payload);
}
