// verification-level: V5
//! SEC-22 & BUG-05 security regression tests for `flm-get`:
//! 1. `OllamaModelRef::base_url` never downgrades non-loopback `host:port` or `localhost.evil` to `http://`.
//! 2. `HubToken` (`HF_TOKEN`) is never leaked to Ollama, `ModelScope`, or arbitrary third-party hosts.
//! 3. `resolve_ollama_model_source` entries carry valid 64-char SHA-256 `ArtefactDigest` metadata.
//! 4. `verify_lfs_sha256: false` never poisons `.flm_verified.json` with unverified LFS SHA-256 records.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_get::{
    ArtefactDigest, BoxFuture, ChunkSink, HubClient, HubClientConfig, HubProvider, HubSource,
    HubToken, HubTransport, OllamaModelRef, RangeRequestHeaders, RangeResponseMeta, RangeStatus,
    RepoId, RepoTreeEntry, Result, Revision, TreeEntryType, VerifiedManifest,
    fetch_ollama_manifest,
    ollama::{OllamaLayerDescriptor, OllamaLayerKind, OllamaManifest},
    resolve_ollama_model_source,
    types::LfsPointer,
    uri::ModelSourceUri,
    validate_endpoint_url,
};
#[cfg(unix)]
use flm_get::{HubError, pull_ollama_model};

#[derive(Debug, Default)]
struct AuthRecordingTransport {
    requests: Mutex<Vec<(String, bool)>>,
    ollama_manifest_json: Vec<u8>,
    tree_json: Vec<u8>,
}

impl HubTransport for AuthRecordingTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            self.requests
                .lock()
                .expect("lock requests")
                .push((url.to_owned(), auth.is_some()));
            if url.contains("/manifests/") {
                Ok(self.ollama_manifest_json.clone())
            } else if url.contains("/api/models/") && url.contains("/tree/") {
                Ok(self.tree_json.clone())
            } else {
                Ok(b"{}".to_vec())
            }
        })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _req_headers: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            self.requests
                .lock()
                .expect("lock requests")
                .push((url.to_owned(), auth.is_some()));
            sink(b"payload")?;
            Ok(RangeResponseMeta {
                status: RangeStatus::from_http_status(200).expect("status 200"),
                etag: None,
                content_range_total: Some(7),
            })
        })
    }
}

#[test]
fn ollama_host_with_port_or_spoofed_prefix_never_downgrades_to_plaintext_http() {
    let custom_port_uri =
        ModelSourceUri::parse("ollama://registry.company.internal:8443/team/model:latest")
            .expect("parse custom port ollama URI");
    let custom_ref = OllamaModelRef::from_uri(&custom_port_uri).expect("build OllamaModelRef");
    assert_eq!(
        custom_ref.base_url(None),
        "https://registry.company.internal:8443",
        "non-loopback host:port must use HTTPS instead of downgrading to plaintext HTTP"
    );

    let spoof_localhost_uri =
        ModelSourceUri::parse("ollama://localhost.evil.example/team/model:latest")
            .expect("parse spoofed localhost URI");
    let spoof_ref = OllamaModelRef::from_uri(&spoof_localhost_uri).expect("build spoofed ref");
    assert_eq!(
        spoof_ref.base_url(None),
        "https://localhost.evil.example",
        "localhost.evil.example must not match loopback http exemption"
    );

    let real_loopback_uri = ModelSourceUri::parse("ollama://127.0.0.1:11434/library/qwen:latest")
        .expect("parse loopback URI");
    let loopback_ref = OllamaModelRef::from_uri(&real_loopback_uri).expect("loopback ref");
    assert_eq!(loopback_ref.base_url(None), "http://127.0.0.1:11434");

    // Finding 7: Userinfo / query / fragment / percent-encoding / malformed host downgrade MUST be rejected!
    for downgrade_uri in [
        "ollama://localhost:80@evil.com/library/model:latest",
        "ollama://127.0.0.1@evil.com/library/model:latest",
        "ollama://evil.com?x=1/library/model:latest",
        "ollama://evil.com#frag/library/model:latest",
        "ollama://evil%2ecom/library/model:latest",
        "ollama://registry.ollama.ai/library/mod?q=1:latest",
        "ollama://registry.ollama.ai/library/mod%2f..:latest",
    ] {
        let parse_err = ModelSourceUri::parse(downgrade_uri)
            .expect_err("Finding 7: URI bypassed parse_ollama validation!");
        assert_ne!(parse_err.to_string(), "");
    }
    let crafted_userinfo = ModelSourceUri::Ollama {
        host: Some("localhost:80@evil.com".to_owned()),
        namespace: Some("library".to_owned()),
        model: "qwen".to_owned(),
        tag: Some("latest".to_owned()),
    };
    let ref_err = OllamaModelRef::from_uri(&crafted_userinfo)
        .expect_err("Finding 7: OllamaModelRef::from_uri accepted userinfo host downgrade!");
    assert_ne!(ref_err.to_string(), "");
}

#[tokio::test]
async fn hub_token_never_leaks_to_ollama_modelscope_or_third_party_endpoints() {
    let sha_hex = "ab".repeat(32);
    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![OllamaLayerDescriptor {
            media_type: OllamaLayerKind::Model.media_type().to_owned(),
            digest: format!("sha256:{sha_hex}"),
            size: 1024,
            from: None,
        }],
    };
    let transport = Arc::new(AuthRecordingTransport {
        requests: Mutex::new(Vec::new()),
        ollama_manifest_json: serde_json::to_vec(&manifest).expect("serialize manifest"),
        tree_json: Vec::new(),
    });
    let cfg = HubClientConfig::default().with_hub_token(Some(HubToken::new("hf_top_secret_token")));
    let client = HubClient::with_transport(cfg, transport.clone());

    // 1. Official Hugging Face HTTPS MUST receive token.
    let hf_src = HubSource::new(
        HubProvider::HuggingFace,
        RepoId::new("org", "model").expect("repo"),
        Revision::default(),
    );
    let hf_bytes = client
        .resolve(&hf_src, "config.json")
        .await
        .expect("resolve hf");
    assert_eq!(hf_bytes, b"{}");

    // 2. Ollama registry MUST NOT receive HF_TOKEN.
    let ollama_uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/model:latest")
        .expect("ollama uri");
    let ollama_ref = OllamaModelRef::from_uri(&ollama_uri).expect("ollama ref");
    let parsed_manifest = fetch_ollama_manifest(&client, &ollama_ref)
        .await
        .expect("fetch ollama manifest");
    assert_eq!(parsed_manifest.layers.len(), 1);

    // 3. ModelScope MUST NOT receive HF_TOKEN.
    let ms_src = HubSource::new(
        HubProvider::ModelScope,
        RepoId::new("org", "model").expect("repo"),
        Revision::default(),
    );
    let ms_bytes = client
        .resolve(&ms_src, "config.json")
        .await
        .expect("resolve modelscope");
    assert_eq!(ms_bytes, b"{}");

    // 4. Third-party Custom host (not matching endpoint_override) MUST NOT receive HF_TOKEN.
    let evil_src =
        HubSource::parse("https://evil.example/org/model").expect("parse third-party source");
    let evil_bytes = client
        .resolve(&evil_src, "config.json")
        .await
        .expect("resolve custom");
    assert_eq!(evil_bytes, b"{}");

    let recorded = transport.requests.lock().expect("lock recorded").clone();
    assert_eq!(recorded.len(), 4);
    assert!(
        recorded[0].1,
        "Official Hugging Face request should carry HubToken: {:?}",
        recorded[0]
    );
    for (url, had_token) in &recorded[1..] {
        assert!(
            !had_token,
            "HF_TOKEN leaked to non-HuggingFace endpoint '{url}'"
        );
    }

    // Finding 8: When `endpoint_override` is configured, private mirror token MUST NEVER fall through to `huggingface.co`,
    // non-443 ports or `@` userinfo on default HF hosts MUST NOT receive token, and `validate_endpoint_url` MUST reject `@`/`?`/`#`!
    let mirror_cfg = HubClientConfig::default()
        .with_hub_token(Some(HubToken::new("corp_mirror_secret")))
        .with_endpoint("https://hf-mirror.corp.internal")
        .expect("valid mirror endpoint");
    assert!(
        mirror_cfg
            .hub_token_for_url("https://hf-mirror.corp.internal/org/model/resolve/main/config.json")
            .is_some()
    );
    assert_eq!(
        mirror_cfg.hub_token_for_url("https://huggingface.co/org/model/resolve/main/config.json"),
        None,
        "Finding 8: private mirror token leaked to public huggingface.co when endpoint_override was set!"
    );

    let default_hf_cfg =
        HubClientConfig::default().with_hub_token(Some(HubToken::new("hf_default_secret")));
    assert_eq!(
        default_hf_cfg.hub_token_for_url("https://huggingface.co:8443/org/model"),
        None,
        "Finding 8: HF token leaked to non-443 port on huggingface.co!"
    );
    assert_eq!(
        default_hf_cfg.hub_token_for_url("https://attacker@huggingface.co/org/model"),
        None,
        "Finding 8: HF token leaked to URL with '@' userinfo authority!"
    );
    for invalid_ep in [
        "https://user:pass@mirror.example",
        "https://mirror.example?leak=1",
        "https://mirror.example#frag",
    ] {
        let ep_err = validate_endpoint_url(invalid_ep)
            .expect_err("Finding 8: validate_endpoint_url accepted invalid endpoint!");
        assert_ne!(ep_err.to_string(), "");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn ollama_pull_streams_via_range_transport_and_refuses_dangling_symlink_blob_overwrite() {
    #[derive(Debug)]
    struct StreamingOnlyOllamaTransport {
        manifest_json: Vec<u8>,
        blob_payload: Vec<u8>,
    }

    impl HubTransport for StreamingOnlyOllamaTransport {
        fn get_json<'a>(
            &'a self,
            url: &'a str,
            _auth: Option<&'a HubToken>,
        ) -> BoxFuture<'a, Result<Vec<u8>>> {
            Box::pin(async move {
                if url.contains("/blobs/") {
                    return Err(HubError::InvalidUrl {
                        url: url.to_owned(),
                        reason: "Finding 9: Ollama weight blobs must use get_range_streaming, never 64 MiB-capped get_json!",
                    });
                }
                Ok(self.manifest_json.clone())
            })
        }

        fn get_range_streaming<'a>(
            &'a self,
            _url: &'a str,
            _req_headers: &'a RangeRequestHeaders,
            _auth: Option<&'a HubToken>,
            sink: ChunkSink<'a>,
        ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
            Box::pin(async move {
                for chunk in self.blob_payload.chunks(4096) {
                    sink(chunk)?;
                }
                Ok(RangeResponseMeta {
                    status: RangeStatus::from_http_status(200).expect("status 200"),
                    etag: None,
                    content_range_total: Some(self.blob_payload.len() as u64),
                })
            })
        }
    }

    let blob_payload = vec![b'G'; 16 * 1024];
    let sha_hex = {
        use sha2::{Digest as _, Sha256};
        let mut h = Sha256::new();
        h.update(&blob_payload);
        hex::encode(h.finalize())
    };
    let manifest_json = format!(
        "{{\"schemaVersion\":2,\"layers\":[{{\"mediaType\":\"application/vnd.ollama.image.model\",\"digest\":\"sha256:{sha_hex}\",\"size\":{}}}]}}",
        blob_payload.len()
    )
    .into_bytes();

    let transport = Arc::new(StreamingOnlyOllamaTransport {
        manifest_json,
        blob_payload: blob_payload.clone(),
    });
    let client = HubClient::with_transport(HubClientConfig::default(), transport);
    let uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/streamed:latest")
        .expect("parse uri");

    // 1. Dangling symlink at `blobs/sha256-<hex>` -> outside victim path MUST be rejected without writing outside!
    let outside = tempfile::tempdir().expect("outside");
    let outside_target = outside.path().join("pwned_outside.bin");
    let dest_sym = tempfile::tempdir().expect("dest_sym");
    std::fs::create_dir_all(dest_sym.path().join("blobs")).expect("mkdir blobs");
    std::os::unix::fs::symlink(
        &outside_target,
        dest_sym
            .path()
            .join("blobs")
            .join(format!("sha256-{sha_hex}")),
    )
    .expect("create dangling blob symlink");

    let sym_err = pull_ollama_model(&client, &uri, dest_sym.path())
        .await
        .expect_err("Finding 9: dangling blob symlink must fail pull_ollama_model");
    assert!(
        !sym_err.to_string().is_empty() && !outside_target.exists(),
        "Finding 9: pull_ollama_model wrote through dangling blob symlink to external target!"
    );

    // 2. Clean destination streams blob via `get_range_streaming` without calling `get_json` on `/blobs/`!
    let dest_clean = tempfile::tempdir().expect("dest_clean");
    let pulled = pull_ollama_model(&client, &uri, dest_clean.path())
        .await
        .expect("Finding 9: streaming Ollama blob pull must succeed via get_range_streaming");
    let model_path = pulled.model_path.expect("model_path populated");
    assert_eq!(
        std::fs::read(&model_path).expect("read streamed blob"),
        blob_payload
    );
}

#[tokio::test]
async fn ollama_resolved_entries_pass_64_char_sha256_artefact_digest_validation() {
    let model_sha = "cd".repeat(32);
    let proj_sha = "ef".repeat(32);
    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![
            OllamaLayerDescriptor {
                media_type: OllamaLayerKind::Model.media_type().to_owned(),
                digest: format!("sha256:{model_sha}"),
                size: 4096,
                from: None,
            },
            OllamaLayerDescriptor {
                media_type: OllamaLayerKind::Projector.media_type().to_owned(),
                digest: format!("sha256:{proj_sha}"),
                size: 2048,
                from: None,
            },
        ],
    };
    let transport = Arc::new(AuthRecordingTransport {
        requests: Mutex::new(Vec::new()),
        ollama_manifest_json: serde_json::to_vec(&manifest).expect("serialize"),
        tree_json: Vec::new(),
    });
    let client = HubClient::with_transport(HubClientConfig::default(), transport);
    let uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/vl:latest").expect("uri");
    let selected = resolve_ollama_model_source(&client, &uri)
        .await
        .expect("resolve ollama model source");

    let model_digest = selected.model_files[0]
        .artefact_digest()
        .expect("64-char Ollama model SHA-256 must pass artefact_digest()");
    assert_eq!(model_digest, ArtefactDigest::Sha256(model_sha));

    let proj_digest = selected
        .mmproj_file
        .as_ref()
        .expect("projector present")
        .artefact_digest()
        .expect("64-char Ollama projector SHA-256 must pass artefact_digest()");
    assert_eq!(proj_digest, ArtefactDigest::Sha256(proj_sha));
}

#[tokio::test]
async fn unverified_lfs_mode_never_poisons_flm_verified_json_with_corrupt_files() {
    let temp = tempfile::tempdir().expect("tempdir");
    let target_folder = temp.path().join("model");
    std::fs::create_dir_all(&target_folder).expect("mkdir");
    let corrupt_bytes = b"corrupt_on_disk_bytes";
    std::fs::write(target_folder.join("model.safetensors"), corrupt_bytes).expect("write corrupt");

    let fake_expected_sha = "12".repeat(32);
    let tree_json = vec![RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: "1111111111111111111111111111111111111111".to_owned(),
        size: corrupt_bytes.len() as u64,
        path: "model.safetensors".to_owned(),
        lfs: Some(LfsPointer {
            oid: fake_expected_sha,
            size: corrupt_bytes.len() as u64,
            pointer_size: None,
        }),
    }];

    let transport = Arc::new(AuthRecordingTransport {
        requests: Mutex::new(Vec::new()),
        ollama_manifest_json: Vec::new(),
        tree_json: serde_json::to_vec(&tree_json).expect("tree json"),
    });
    let cfg = HubClientConfig::default().with_verify_lfs_sha256(false);
    let client = HubClient::with_transport(cfg, transport);
    let src = HubSource::new(
        HubProvider::HuggingFace,
        RepoId::new("org", "model").expect("repo"),
        Revision::default(),
    );

    let out_dir = client
        .download_repo(&src, temp.path(), Some("model"), |_p| {})
        .await
        .expect("download_repo with verify_lfs_sha256=false");
    let verified_path = out_dir.join(".flm_verified.json");
    if verified_path.exists() {
        let raw = std::fs::read_to_string(&verified_path).expect("read .flm_verified.json");
        let parsed = VerifiedManifest::from_json_str(&raw).expect("parse VerifiedManifest");
        let tree_entries = flm_get::types::parse_repo_tree_or_revision_json(
            &serde_json::to_vec(&tree_json).expect("vec"),
            "test",
        )
        .expect("entries");
        assert!(
            !parsed.is_verified(&tree_entries[0], corrupt_bytes.len() as u64),
            ".flm_verified.json was poisoned with unverified LFS SHA-256 record!"
        );
    }
}

#[test]
fn child_helper_malformed_hf_endpoint_blocks_token() {
    if std::env::var_os("FLM_TEST_MALFORMED_HF_ENDPOINT_CHILD").is_none() {
        return;
    }
    let cfg = HubClientConfig::default();
    assert_eq!(
        cfg.hub_token_for_url("https://huggingface.co/org/model/resolve/main/config.json"),
        None,
        "Item 7: malformed HF_ENDPOINT reset endpoint_override to None and leaked corporate HF_TOKEN to huggingface.co!"
    );
}

#[cfg(unix)]
#[derive(Debug)]
struct OversizedStreamTransport {
    manifest_json: Vec<u8>,
    chunks_delivered: std::sync::atomic::AtomicUsize,
}

#[cfg(unix)]
impl HubTransport for OversizedStreamTransport {
    fn get_json<'a>(
        &'a self,
        _url: &'a str,
        _auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move { Ok(self.manifest_json.clone()) })
    }

    fn get_range_streaming<'a>(
        &'a self,
        _url: &'a str,
        _req_headers: &'a RangeRequestHeaders,
        _auth: Option<&'a HubToken>,
        sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta>> {
        Box::pin(async move {
            for _ in 0..10 {
                let _prev = self
                    .chunks_delivered
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                sink(&[b'X'; 32])?;
            }
            Ok(RangeResponseMeta {
                status: RangeStatus::from_http_status(200).expect("200"),
                etag: None,
                content_range_total: Some(320),
            })
        })
    }
}

#[cfg(unix)]
#[tokio::test]
async fn gate_r_item7_malformed_hf_endpoint_never_leaks_token_and_ollama_aborts_oversized_stream() {
    // 1. Malformed `HF_ENDPOINT` + `HF_TOKEN` in process env MUST NOT leak token to `huggingface.co`!
    let exe = std::env::current_exe().expect("current test binary");
    let child = std::process::Command::new(exe)
        .arg("--exact")
        .arg("child_helper_malformed_hf_endpoint_blocks_token")
        .arg("--nocapture")
        .env("FLM_TEST_MALFORMED_HF_ENDPOINT_CHILD", "1")
        .env("HF_ENDPOINT", "corp-mirror.internal:8443")
        .env("HF_TOKEN", "hf_corp_private_mirror_secret")
        .output()
        .expect("spawn malformed HF_ENDPOINT child test");
    assert!(
        child.status.success(),
        "Item 7: malformed HF_ENDPOINT token leak check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );

    // 2. `StreamingBundleIngestor` MUST reject symlinks on `dest_path`, parent, and `cursor_path()`!
    let outside = tempfile::tempdir().expect("outside");
    let victim_cursor = outside.path().join("victim_cursor.bin");
    std::fs::write(&victim_cursor, [0xAAu8; 64]).expect("write victim");
    let ingest_dir = tempfile::tempdir().expect("ingest_dir");
    let dest_path = ingest_dir.path().join("bundle.safetensors");
    let cursor_path = std::path::PathBuf::from(format!("{}.repack.cursor", dest_path.display()));
    std::os::unix::fs::symlink(&victim_cursor, &cursor_path).expect("symlink cursor_path");

    let mut ingestor =
        flm_get::bundle_ingest::StreamingBundleIngestor::new(&dest_path, 1024, "ab".repeat(32));
    let load_res = ingestor.load_cursor();
    assert!(
        matches!(load_res, Err(_err)),
        "Item 7: StreamingBundleIngestor::load_cursor followed symlink cursor_path!"
    );
    let dummy_cursor = flm_get::bundle_ingest::RepackCursor::new(64, 0, [0u32; 8]);
    let save_res = ingestor.save_cursor(&dummy_cursor);
    assert!(
        matches!(save_res, Err(_err)),
        "Item 7: StreamingBundleIngestor::save_cursor overwrote symlink cursor_path!"
    );

    // 3. `ollama_pull_io` `sink_fn` MUST abort immediately as soon as `new_downloaded_len > layer.size`!
    let sha_hex = "cd".repeat(32);
    let manifest_json = format!(
        "{{\"schemaVersion\":2,\"layers\":[{{\"mediaType\":\"application/vnd.ollama.image.model\",\"digest\":\"sha256:{sha_hex}\",\"size\":16}}]}}"
    )
    .into_bytes();
    let transport = Arc::new(OversizedStreamTransport {
        manifest_json,
        chunks_delivered: std::sync::atomic::AtomicUsize::new(0),
    });
    let dyn_transport: Arc<dyn HubTransport> = transport.clone();
    let client = HubClient::with_transport(HubClientConfig::default(), dyn_transport);
    let uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/oversized:latest")
        .expect("parse uri");
    let out_dir = tempfile::tempdir().expect("out_dir");
    let pull_res = pull_ollama_model(&client, &uri, out_dir.path()).await;
    assert!(
        matches!(pull_res, Err(_err)),
        "Item 7: oversized Ollama stream must fail"
    );
    let delivered = transport
        .chunks_delivered
        .load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        delivered, 1,
        "Item 7: Ollama sink_fn failed to abort on first oversized chunk (delivered {delivered} chunks before failing)!"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn gate_r_r3_4_ollama_zero_size_manifest_layer_aborts_on_first_nonempty_chunk() {
    let sha_hex = "ef".repeat(32);
    let manifest_json = format!(
        "{{\"schemaVersion\":2,\"layers\":[{{\"mediaType\":\"application/vnd.ollama.image.model\",\"digest\":\"sha256:{sha_hex}\",\"size\":0}}]}}"
    )
    .into_bytes();
    let transport = Arc::new(OversizedStreamTransport {
        manifest_json,
        chunks_delivered: std::sync::atomic::AtomicUsize::new(0),
    });
    let dyn_transport: Arc<dyn HubTransport> = transport.clone();
    let client = HubClient::with_transport(HubClientConfig::default(), dyn_transport);
    let uri = ModelSourceUri::parse("ollama://registry.ollama.ai/library/zerosize:latest")
        .expect("parse uri");
    let out_dir = tempfile::tempdir().expect("out_dir");
    let pull_err = pull_ollama_model(&client, &uri, out_dir.path())
        .await
        .expect_err(
            "Round-3 Fix 4: size:0 manifest streaming non-empty chunks must fail immediately",
        );
    assert!(
        pull_err
            .to_string()
            .contains("exceeded declared manifest size"),
        "Round-3 Fix 4: expected manifest size bound error, got: {pull_err}"
    );
    let delivered = transport
        .chunks_delivered
        .load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        delivered, 1,
        "Round-3 Fix 4: size:0 Ollama layer allowed {delivered} chunks instead of aborting on chunk 1!"
    );
}
