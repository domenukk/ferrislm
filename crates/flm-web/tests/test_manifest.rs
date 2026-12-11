// verification-level: V5
//! Integration tests for [`ModelManifest`] and quota arithmetic.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{ModelArtefact, ModelManifest, WebError, resolve_manifest_url};

const fn valid_sha256() -> &'static str {
    // FIXTURE-DIGEST: legitimate test vector
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}

#[test]
fn test_manifest_serde_roundtrip() {
    let artefact1 = ModelArtefact::new("weights_000.safetensors", 1024, valid_sha256());
    let artefact2 = ModelArtefact::new("weights_001.safetensors", 2048, valid_sha256());
    let manifest = ModelManifest::new(
        "edge0-8b-web",
        "q4_k_s",
        vec![artefact1.clone(), artefact2.clone()],
    );

    assert_eq!(manifest.total_bytes, 3072);
    let json_str = manifest.to_json_string().expect("serialize manifest");

    let parsed = ModelManifest::from_json_str(&json_str).expect("deserialize manifest");
    assert_eq!(manifest, parsed);
    assert_eq!(parsed.model_id, "edge0-8b-web");
    assert_eq!(parsed.quant_scheme, "q4_k_s");
    assert_eq!(parsed.artefacts.len(), 2);
    assert_eq!(
        parsed.find_artefact("weights_000.safetensors"),
        Some(&artefact1)
    );
    assert_eq!(
        parsed.find_artefact("weights_001.safetensors"),
        Some(&artefact2)
    );
    assert_eq!(parsed.find_artefact("nonexistent"), None);
}

#[test]
fn test_manifest_serde_alias_artifacts() {
    let json_str = concat!(
        r#"{"model_id": "edge0-8b-aliased", "quant_scheme": "q4_k_s", "total_bytes": 100, "artifacts": [{"relative_path": "shards/shard0.safetensors", "size_bytes": 100, "#,
        // FIXTURE-DIGEST: legitimate test vector
        r#""sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}]}"#
    );

    let manifest = ModelManifest::from_json_str(json_str).expect("parse aliased manifest");
    assert_eq!(manifest.model_id, "edge0-8b-aliased");
    assert_eq!(manifest.artefacts.len(), 1);
    assert_eq!(
        manifest.artefacts[0].relative_path,
        "shards/shard0.safetensors"
    );
}

#[test]
fn test_manifest_validation_rejects_empty_fields() {
    // Empty model ID
    let err = ModelManifest::new(
        "",
        "q4_k_s",
        vec![ModelArtefact::new("w.bin", 10, valid_sha256())],
    )
    .validate()
    .expect_err("Empty model_id must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Empty quant scheme
    let err = ModelManifest::new(
        "model-1",
        "",
        vec![ModelArtefact::new("w.bin", 10, valid_sha256())],
    )
    .validate()
    .expect_err("Empty quant_scheme must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Empty artefacts
    let err = ModelManifest::new("model-1", "q4_k_s", Vec::new())
        .validate()
        .expect_err("Empty artefacts must fail");
    assert!(matches!(err, WebError::Manifest(_)));
}

#[test]
fn test_manifest_validation_rejects_total_size_mismatch() {
    let artefact = ModelArtefact::new("shard.safetensors", 500, valid_sha256());
    let manifest = ModelManifest::with_explicit_total("model-1", "q4_k_s", 600, vec![artefact]);
    let err = manifest.validate().expect_err("Size mismatch must fail");
    assert!(matches!(err, WebError::Manifest(msg) if msg.contains("does not match sum")));
}

#[test]
fn test_artefact_validation_rejects_invalid_paths_and_hashes() {
    // Empty path
    let err = ModelArtefact::new("", 100, valid_sha256())
        .validate()
        .expect_err("Empty relative path must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Absolute path
    let err = ModelArtefact::new("/root/file.safetensors", 100, valid_sha256())
        .validate()
        .expect_err("Absolute path must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Path traversal
    let err = ModelArtefact::new("../escaped.safetensors", 100, valid_sha256())
        .validate()
        .expect_err("Path traversal must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Zero size
    let err = ModelArtefact::new("file.safetensors", 0, valid_sha256())
        .validate()
        .expect_err("Zero size must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Invalid SHA-256 length
    let err = ModelArtefact::new("file.safetensors", 100, "abc123")
        .validate()
        .expect_err("Short hash must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Non-hex SHA-256 characters
    let non_hex = "g".repeat(64);
    let err = ModelArtefact::new("file.safetensors", 100, non_hex)
        .validate()
        .expect_err("Non-hex hash must fail");
    assert!(matches!(err, WebError::Manifest(_)));
}

#[test]
fn test_artefact_url_resolution() {
    let artefact = ModelArtefact::new("layers/layer0.safetensors", 1024, valid_sha256());

    // Standard HTTPS base
    let resolved = artefact
        .resolve_url("https://models.example.com")
        .expect("resolve_url");
    assert_eq!(
        resolved,
        "https://models.example.com/layers/layer0.safetensors"
    );

    // Trailing slash on base URL
    let resolved = artefact
        .resolve_url("https://models.example.com/")
        .expect("resolve_url");
    assert_eq!(
        resolved,
        "https://models.example.com/layers/layer0.safetensors"
    );

    // Same-origin relative path prefix
    let resolved = artefact.resolve_url("/models/v1").expect("resolve_url");
    assert_eq!(resolved, "/models/v1/layers/layer0.safetensors");

    // Empty base URL must error
    let err = artefact
        .resolve_url("")
        .expect_err("empty base URL must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Unsupported scheme must error
    let err = artefact
        .resolve_url("ftp://models.example.com")
        .expect_err("ftp scheme must fail");
    assert!(matches!(err, WebError::Manifest(_)));

    // Manifest resolve_artefact_url helper
    let manifest = ModelManifest::new("test", "q4_k_s", vec![artefact]);
    let url = manifest
        .resolve_artefact_url("https://example.org", 0)
        .expect("resolve_artefact_url");
    assert_eq!(url, "https://example.org/layers/layer0.safetensors");

    let err = manifest
        .resolve_artefact_url("https://example.org", 1)
        .expect_err("out of bounds");
    assert!(matches!(err, WebError::Manifest(_)));
}

#[test]
fn test_manifest_missing_bytes_arithmetic() {
    let a1 = ModelArtefact::new("shard1.bin", 100, valid_sha256());
    let a2 = ModelArtefact::new("shard2.bin", 200, valid_sha256());
    let a3 = ModelArtefact::new("shard3.bin", 300, valid_sha256());
    let manifest = ModelManifest::new("multi-shard", "q4", vec![a1, a2, a3]);

    assert_eq!(manifest.total_bytes, 600);

    // 1. All missing (nothing cached)
    let missing = manifest.missing_bytes(|_path| None);
    assert_eq!(missing, 600);
    assert!(!manifest.is_cached_complete(|_path| None));

    // 2. Partial cache: shard1 complete (100/100), shard2 partial (50/200), shard3 missing (0/300)
    let missing = manifest.missing_bytes(|path| match path {
        "shard1.bin" => Some(100),
        "shard2.bin" => Some(50),
        _ => None,
    });
    // Missing = 0 + (200 - 50) + 300 = 450
    assert_eq!(missing, 450);
    assert!(!manifest.is_cached_complete(|path| match path {
        "shard1.bin" => Some(100),
        "shard2.bin" => Some(50),
        _ => None,
    }));

    // 3. Fully complete cache
    let missing = manifest.missing_bytes(|path| match path {
        "shard1.bin" => Some(100),
        "shard2.bin" => Some(200),
        "shard3.bin" => Some(300),
        _ => None,
    });
    assert_eq!(missing, 0);
    assert!(manifest.is_cached_complete(|path| match path {
        "shard1.bin" => Some(100),
        "shard2.bin" => Some(200),
        "shard3.bin" => Some(300),
        _ => None,
    }));
}

#[test]
fn test_manifest_quota_headroom_arithmetic() {
    let a1 = ModelArtefact::new("shard1.bin", 100, valid_sha256());
    let a2 = ModelArtefact::new("shard2.bin", 200, valid_sha256());
    let a3 = ModelArtefact::new("shard3.bin", 300, valid_sha256());
    let manifest = ModelManifest::new("multi-shard", "q4", vec![a1, a2, a3]);

    // Sufficient quota for missing 450 bytes
    let headroom = manifest
        .required_quota_headroom(500, |path| match path {
            "shard1.bin" => Some(100),
            "shard2.bin" => Some(50),
            _ => None,
        })
        .expect("sufficient quota");
    assert_eq!(headroom, 450);

    // Insufficient quota (available 400 < missing 450)
    let err = manifest
        .required_quota_headroom(400, |path| match path {
            "shard1.bin" => Some(100),
            "shard2.bin" => Some(50),
            _ => None,
        })
        .expect_err("insufficient quota must fail");
    assert!(matches!(
        err,
        WebError::QuotaExceeded {
            required_bytes: 450,
            available_bytes: 400,
        }
    ));

    // Fully cached model with 0 available space must succeed because missing_bytes is 0
    let headroom = manifest
        .required_quota_headroom(0, |path| match path {
            "shard1.bin" => Some(100),
            "shard2.bin" => Some(200),
            "shard3.bin" => Some(300),
            _ => None,
        })
        .expect("fully cached model requires 0 quota");
    assert_eq!(headroom, 0);
}

#[test]
fn test_resolve_manifest_url() {
    assert_eq!(
        resolve_manifest_url("https://huggingface.co/v1"),
        "https://huggingface.co/v1/manifest.json"
    );
    assert_eq!(
        resolve_manifest_url("https://huggingface.co/v1/"),
        "https://huggingface.co/v1/manifest.json"
    );
    assert_eq!(
        resolve_manifest_url("https://huggingface.co/custom_manifest.json"),
        "https://huggingface.co/custom_manifest.json"
    );
    assert_eq!(
        resolve_manifest_url("/app/model_manifest.json"),
        "/app/model_manifest.json"
    );
}

#[test]
fn test_manifest_serde_alias_name_and_quant() {
    let json_str = concat!(
        r#"{"name": "flm-aliased-name", "quant": "q4_k_s", "total_bytes": 100, "artifacts": [{"relative_path": "shard0.safetensors", "size_bytes": 100, "#,
        // FIXTURE-DIGEST: legitimate test vector
        r#""sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}]}"#
    );

    let manifest = ModelManifest::from_json_str(json_str).expect("parse aliased manifest");
    assert_eq!(manifest.model_id, "flm-aliased-name");
    assert_eq!(manifest.quant_scheme, "q4_k_s");
    assert_eq!(manifest.artefacts.len(), 1);
}

#[tokio::test]
async fn test_model_manifest_remote_or_default_native() {
    let err = ModelManifest::remote_or_default(None)
        .await
        .expect_err("no manifest");
    assert!(matches!(err, WebError::Manifest(_)));

    // Some(valid_json_string) -> parsed manifest
    let test_manifest = ModelManifest::new(
        "edge0-tiny-web",
        "q4_k_s",
        vec![ModelArtefact::new(
            "model.safetensors",
            1024,
            valid_sha256(),
        )],
    );
    let valid_json = test_manifest.to_json_string().expect("to_json_string");
    let parsed = ModelManifest::remote_or_default(Some(&valid_json))
        .await
        .expect("parsed from inline json");
    assert_eq!(parsed.model_id, "edge0-tiny-web");

    // Some(non_existent_url_or_path) -> typed error
    let err = ModelManifest::remote_or_default(Some("http://invalid.url/missing.json"))
        .await
        .expect_err("non-wasm fetch should error");
    assert!(matches!(err, WebError::Manifest(_)));
}

#[test]
fn test_non_lfs_artefacts_are_verified_not_dropped() {
    let tree_json = br#"[
        {
            "type": "file",
            "oid": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3",
            "size": 142,
            "path": "config.json"
        },
        {
            "type": "file",
            "oid": "0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33",
            "size": 512,
            "path": "tokenizer.json"
        },
        {
            "type": "file",
            "oid": "1111111111111111111111111111111111111111",
            "size": 4096,
            "path": "model.safetensors",
            "lfs": {
                "oid": "0101010101010101010101010101010101010101010101010101010101010101",
                "size": 4096
            }
        }
    ]"#;
    let entries = flm_get::types::parse_repo_tree_or_revision_json(tree_json, "tree_api")
        .expect("parse entries");
    let manifest =
        ModelManifest::from_hub_entries("test-model", &entries).expect("manifest from entries");

    // All 3 files must be present
    assert_eq!(manifest.artefacts.len(), 3);
    let cfg = manifest
        .find_artefact("config.json")
        .expect("config.json present");
    assert_eq!(cfg.size_bytes, 142);
    assert_eq!(cfg.sha256, "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3");

    let tok = manifest
        .find_artefact("tokenizer.json")
        .expect("tokenizer.json present");
    assert_eq!(tok.size_bytes, 512);
    assert_eq!(tok.sha256, "0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33");

    let weights = manifest
        .find_artefact("model.safetensors")
        .expect("weights present");
    assert_eq!(weights.size_bytes, 4096);
    assert_eq!(weights.sha256, "01".repeat(32));

    // Entry with neither digest yields UndigestedArtefact
    let missing_digest_json =
        br#"[{"type": "file", "oid": "", "size": 10, "path": "config.json"}]"#;
    let err = flm_get::types::parse_repo_tree_or_revision_json(missing_digest_json, "tree_api")
        .expect_err("entry with neither digest must return UndigestedArtefact");
    assert!(matches!(
        err,
        flm_get::HubError::UndigestedArtefact { path } if path == "config.json"
    ));
}
