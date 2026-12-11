// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test suite for `L40.10` (Hub/CLI portion): Offline airplane-mode and
//! unreachable network behaviour.
//!
//! Verifies that `fetch_manifest`, `resolve`, and `download` fail loudly and visibly
//! within bounded timeout (`< 2s`) with typed `OfflineError` / `NetworkUnreachableError`
//! and never silently degrade to empty/mock weights or hang indefinitely.
#![cfg(test)]

mod common;

use std::time::{Duration, Instant};

use flm_get::{
    HubClient, HubError, HubSource,
    constants::{FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER},
};
use tempfile::tempdir;

#[tokio::test]
async fn test_offline_airplane_mode_flag_fails_loudly_under_2s() {
    let config = common::hermetic_config()
        .with_offline(true)
        .with_request_timeout_ms(500)
        .with_max_retries(1);
    let client = HubClient::with_config(config);

    let source = HubSource::parse("https://huggingface.co/Edge0/Edge0-8B-A1B-preview/tree/main")
        .expect("parse hub source");
    let temp = tempdir().expect("create tempdir");

    // 1. fetch_manifest in offline airplane mode
    let start_manifest = Instant::now();
    let manifest_res = client.fetch_manifest(&source).await;
    let elapsed_manifest = start_manifest.elapsed();
    assert!(
        elapsed_manifest < Duration::from_secs(2),
        "fetch_manifest must fail in < 2s in offline mode, took {elapsed_manifest:?}"
    );
    let Err(manifest_err) = manifest_res else {
        panic!("fetch_manifest must fail in offline mode");
    };
    assert!(
        manifest_err.is_offline(),
        "expected offline error, got {manifest_err:?}"
    );
    assert!(
        manifest_err.is_network_unreachable(),
        "offline error must be classified as network unreachable"
    );
    assert!(matches!(manifest_err, HubError::Offline { .. }));

    // 2. resolve in offline airplane mode
    let start_resolve = Instant::now();
    let resolve_res = client.resolve(&source, "model.safetensors").await;
    let elapsed_resolve = start_resolve.elapsed();
    assert!(
        elapsed_resolve < Duration::from_secs(2),
        "resolve must fail in < 2s in offline mode, took {elapsed_resolve:?}"
    );
    let Err(resolve_err) = resolve_res else {
        panic!("resolve must fail in offline mode");
    };
    assert!(resolve_err.is_offline());
    assert!(resolve_err.is_network_unreachable());

    // 3. download in offline airplane mode
    let start_download = Instant::now();
    let download_res = client.download(&source, temp.path()).await;
    let elapsed_download = start_download.elapsed();
    assert!(
        elapsed_download < Duration::from_secs(2),
        "download must fail in < 2s in offline mode, took {elapsed_download:?}"
    );
    let Err(download_err) = download_res else {
        panic!("download must fail in offline mode");
    };
    assert!(download_err.is_offline());
    assert!(download_err.is_network_unreachable());

    // Verify fail-closed state on disk: zero weight files, no .downloading marker, .failed marker present
    let target_dir = temp.path().join("Edge0-8B-A1B-preview");
    assert!(
        !target_dir.join("model.safetensors").exists(),
        "offline failure must never create empty or mock model.safetensors weights"
    );
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(
        target_dir.join(FILE_FAILED_MARKER).exists(),
        "offline failure must record .failed marker visibly"
    );
}

#[tokio::test]
async fn test_unreachable_loopback_port_fails_loudly_under_2s() {
    // Bind an ephemeral port and immediately drop the listener so connection is refused
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let closed_addr = listener.local_addr().expect("get local addr");
    drop(listener);

    let source = HubSource::parse(&format!(
        "http://{closed_addr}/flm/unreachable-model/tree/main"
    ))
    .expect("parse source");

    let config = common::hermetic_config()
        .with_request_timeout_ms(500)
        .with_retry_backoff_ms(10)
        .with_max_retries(1);
    let client = HubClient::with_config(config);
    let temp = tempdir().expect("create tempdir");

    // 1. fetch_manifest against unreachable port
    let start_manifest = Instant::now();
    let manifest_res = client.fetch_manifest(&source).await;
    let elapsed_manifest = start_manifest.elapsed();
    assert!(
        elapsed_manifest < Duration::from_secs(2),
        "fetch_manifest must fail within < 2s, took {elapsed_manifest:?}"
    );
    let Err(manifest_err) = manifest_res else {
        panic!("fetch_manifest must fail on unreachable port");
    };
    assert!(
        manifest_err.is_network_unreachable(),
        "expected network unreachable error, got {manifest_err:?}"
    );

    // 2. resolve against unreachable port
    let start_resolve = Instant::now();
    let resolve_res = client.resolve(&source, "config.json").await;
    let elapsed_resolve = start_resolve.elapsed();
    assert!(
        elapsed_resolve < Duration::from_secs(2),
        "resolve must fail within < 2s, took {elapsed_resolve:?}"
    );
    let Err(resolve_err) = resolve_res else {
        panic!("resolve must fail on unreachable port");
    };
    assert!(resolve_err.is_network_unreachable());

    // 3. download against unreachable port
    let start_download = Instant::now();
    let download_res = client.download(&source, temp.path()).await;
    let elapsed_download = start_download.elapsed();
    assert!(
        elapsed_download < Duration::from_secs(2),
        "download must fail within < 2s, took {elapsed_download:?}"
    );
    let Err(download_err) = download_res else {
        panic!("download must fail on unreachable port");
    };
    assert!(download_err.is_network_unreachable());

    let target_dir = temp.path().join("unreachable-model");
    assert!(
        !target_dir.join("model.safetensors").exists(),
        "must never silently degrade to empty/mock weights"
    );
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(target_dir.join(FILE_FAILED_MARKER).exists());
}

#[tokio::test]
async fn test_unresponsive_blackhole_timeout_fails_loudly_under_2s() {
    // Spawn a blackhole TCP listener that accepts connections and hangs without sending bytes
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind blackhole port");
    let blackhole_addr = listener.local_addr().expect("get local addr");

    tokio::spawn(async move {
        while let Ok((_socket, _peer)) = listener.accept().await {
            // Hold connection open silently to simulate unresponsive DNS/blackhole
            tokio::time::sleep(Duration::from_secs(10)).await;
        }
    });

    let source = HubSource::parse(&format!(
        "http://{blackhole_addr}/flm/blackhole-model/tree/main"
    ))
    .expect("parse source");

    let config = common::hermetic_config()
        .with_request_timeout_ms(300)
        .with_retry_backoff_ms(10)
        .with_max_retries(1);
    let client = HubClient::with_config(config);
    let temp = tempdir().expect("create tempdir");

    let start = Instant::now();
    let res = client.download(&source, temp.path()).await;
    let elapsed = start.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "blackhole download must fail within < 2s bounded timeout, took {elapsed:?}"
    );
    let Err(err) = res else {
        panic!("blackhole download must fail");
    };
    assert!(
        err.is_network_unreachable(),
        "expected network unreachable error on timeout, got {err:?}"
    );

    let target_dir = temp.path().join("blackhole-model");
    assert!(!target_dir.join("model.safetensors").exists());
    assert!(target_dir.join(FILE_FAILED_MARKER).exists());
}
