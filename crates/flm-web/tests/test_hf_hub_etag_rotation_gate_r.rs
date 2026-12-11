// verification-level: V5
//! Gate R integration tests for `flm-web` `HfHubBrowserClient` `If-Range` `ETag` rotation:
//! Verifies that resuming a partial OPFS download sends `If-Range: <cached_etag>`, and when the
//! server responds `HTTP 200 OK` with a rotated `ETag` and updated payload (per RFC 9110 §13.1.5),
//! `HfHubBrowserClient` cleanly truncates the stale `.part` file, restarts from byte `0`, and
//! verifies the updated SHA-256 digest instead of failing with `RangeNotSupported`.
#![cfg(all(test, not(target_arch = "wasm32")))]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_web::{
    download::DownloadConfig,
    hf_hub::{HfHubBrowserClient, HfRepoSpec, compute_sha256_hex},
    opfs_handle::{clear_mock_files, lock_mock_test, open_opfs_file},
};

#[tokio::test]
async fn test_hf_hub_native_transport_sends_if_range_and_resets_on_200_etag_rotation() {
    let _guard = lock_mock_test();
    clear_mock_files();

    let v1_weights = vec![0x41_u8; 8192];
    let v2_weights: Vec<u8> = (0..8192_u32)
        .map(|i| u8::try_from((i * 19 + 5) % 251).expect("fits u8"))
        .collect();
    let v2_sha = compute_sha256_hex(&v2_weights);
    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let config_sha = compute_sha256_hex(&config_bytes);

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hf server");
    let addr = listener.local_addr().expect("local_addr");
    listener
        .set_nonblocking(true)
        .expect("set nonblocking listener");

    let observed_if_range = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let observed_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let stop = Arc::new(AtomicBool::new(false));

    let obs_if_range_c = Arc::clone(&observed_if_range);
    let obs_range_c = Arc::clone(&observed_ranges);
    let stop_c = Arc::clone(&stop);
    let v1_c = v1_weights.clone();
    let v2_c = v2_weights.clone();
    let cfg_c = config_bytes.clone();
    let v2_sha_c = v2_sha.clone();
    let cfg_sha_c = config_sha.clone();

    let server_thread = std::thread::spawn(move || {
        let mut weights_call_idx = 0usize;
        while !stop_c.load(Ordering::Acquire) {
            let (mut stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(err) => {
                    tracing::debug!(error = %err, "accept error in mock hf server");
                    break;
                }
            };
            stream
                .set_nonblocking(false)
                .expect("blocking accepted stream");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).expect("read request line") == 0 {
                continue;
            }
            let path = req_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
            let mut range_hdr: Option<String> = None;
            let mut if_range_hdr: Option<String> = None;
            loop {
                let mut line = String::new();
                let n = reader.read_line(&mut line).expect("read header");
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("range") {
                        range_hdr = Some(v.trim().to_owned());
                    } else if k.trim().eq_ignore_ascii_case("if-range") {
                        if_range_hdr = Some(v.trim().to_owned());
                    }
                }
            }

            if path.contains("/api/models/") {
                let body = serde_json::json!({
                    "id": "Ferris/web-etag-rotate",
                    "sha": "deadbeef",
                    "siblings": [
                        {
                            "rfilename": "config.json",
                            "size": cfg_c.len(),
                            "lfs": { "oid": cfg_sha_c, "size": cfg_c.len() }
                        },
                        {
                            "rfilename": "model.safetensors",
                            "size": v2_c.len(),
                            "lfs": { "oid": v2_sha_c, "size": v2_c.len() }
                        }
                    ]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).expect("write api json");
                continue;
            }

            if path.ends_with("/config.json") {
                let head = format!(
                    "HTTP/1.1 200 OK\r\nETag: \"etag-cfg\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    cfg_c.len()
                );
                stream.write_all(head.as_bytes()).expect("write cfg head");
                stream.write_all(&cfg_c).expect("write cfg body");
                continue;
            }

            obs_range_c.lock().expect("lock range").push(range_hdr);
            obs_if_range_c
                .lock()
                .expect("lock if_range")
                .push(if_range_hdr);

            let call = weights_call_idx;
            weights_call_idx += 1;
            if call == 0 {
                // Attempt 1: serve first 4096 bytes of v1 with ETag "etag-v1", then close early
                let slice = &v1_c[..4096];
                let head = format!(
                    "HTTP/1.1 206 Partial Content\r\nETag: \"etag-v1\"\r\nContent-Range: bytes 0-4095/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    v1_c.len(),
                    slice.len()
                );
                stream
                    .write_all(head.as_bytes())
                    .expect("write call 0 head");
                stream.write_all(slice).expect("write call 0 slice");
            } else {
                // Attempt 2: upstream rotated to "etag-v2"! Because client sent Range + If-Range: "etag-v1",
                // server responds 200 OK with full v2 payload and new ETag "etag-v2".
                let head = format!(
                    "HTTP/1.1 200 OK\r\nETag: \"etag-v2\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    v2_c.len()
                );
                stream
                    .write_all(head.as_bytes())
                    .expect("write call 1 head");
                stream.write_all(&v2_c).expect("write call 1 body");
            }
        }
    });

    let dl_cfg = DownloadConfig {
        allow_unpersisted: true,
        max_retries: 3,
        retry_backoff_ms: 10,
        range_slice_bytes: Some(4096),
        ..DownloadConfig::default()
    };
    let client = HfHubBrowserClient::new().with_download_config(dl_cfg);
    let spec = HfRepoSpec::new("Ferris/web-etag-rotate").with_base_url(format!("http://{addr}"));

    let manifest = client
        .download_repo_to_opfs(&spec, |_p| {})
        .await
        .expect("HfHubBrowserClient must send If-Range and truncate/restart on 200 ETag rotation");

    stop.store(true, Ordering::Release);
    server_thread.join().expect("join server thread");

    let opfs_key = spec.opfs_file_key("model.safetensors");
    assert!(manifest.files.contains_key(&opfs_key));

    let if_ranges = observed_if_range.lock().expect("if_ranges").clone();
    assert!(
        if_ranges
            .iter()
            .any(|h| h.as_deref() == Some("\"etag-v1\"")),
        "Resume request must send If-Range: \"etag-v1\", observed: {if_ranges:?}"
    );

    let handle = open_opfs_file(&opfs_key, false)
        .await
        .expect("open committed OPFS file");
    let mut actual = vec![0_u8; v2_weights.len()];
    let n = handle.read_at(0, &mut actual).expect("read OPFS file");
    handle.close();
    assert_eq!(n, v2_weights.len());
    assert_eq!(actual, v2_weights);
}

#[test]
fn gate_r_p0_4_and_p2_7_fetch_transport_maps_stream_stalls_to_network_and_rejects_feb_31() {
    let stall_err = flm_web::hf_hub::transport::map_fetch_failure_to_hub_error(
        "https://huggingface.co/Ferris/model/resolve/main/model.safetensors",
        "ReadableStream chunk read",
        "ReadableStream chunk read stalled for more than 12000ms",
    );
    assert!(
        matches!(stall_err, flm_get::HubError::Network { .. }),
        "JS fetch / ReadableStream stall must map to retryable HubError::Network, got {stall_err:?}"
    );
    assert_eq!(
        flm_web::hf_hub::parse_retry_after_ms("Sun, 31 Feb 2027 08:49:37 GMT", 60_000),
        None
    );
    assert_eq!(
        flm_web::hf_hub::parse_retry_after_ms("Wed, 31 Apr 2027 08:49:37 GMT", 60_000),
        None
    );
}
