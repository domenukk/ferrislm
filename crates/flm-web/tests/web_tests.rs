// verification-level: V5
//! Tests for web.
#![cfg(test)]
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_download_hub_repo_manifest_generation() {
    let source = flm_get::types::HubSource::parse("Edge0/Edge0-35B-A3B-preview@main").unwrap();
    let client = flm_get::HubClient::new();
    let entries = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(async { client.list_repo_files(&source).await.unwrap() });
    let manifest = flm_web::manifest::ModelManifest::from_hub_entries("test", &entries).unwrap();
    assert!(
        manifest
            .artefacts
            .iter()
            .any(|a| a.relative_path == "model-00001-of-00004.safetensors")
    );
    assert_eq!(manifest.quant_scheme, "hub");
}
