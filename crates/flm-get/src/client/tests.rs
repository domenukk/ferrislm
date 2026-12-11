//! Unit tests for `HubClient` range-resume, retry, and concurrent download locking.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use super::*;
use crate::verify::{PartTransferMeta, write_part_meta_sidecar};

async fn handle_resume_test_connection(
    mut socket: tokio::net::TcpStream,
    payload: Vec<u8>,
    sha: String,
    resume_offset: usize,
    attempts: Arc<AtomicUsize>,
    ranges: Arc<Mutex<Vec<String>>>,
) {
    let mut buf = vec![0u8; 4096];
    let n = match socket.read(&mut buf).await {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(error = %err, "test server socket read failed");
            return;
        }
    };
    if n == 0 {
        return;
    }
    let req = String::from_utf8_lossy(buf.get(..n).unwrap_or(&buf));
    let first_line = req.lines().next().unwrap_or("");

    if first_line.contains("/api/models/test-org/test-model/tree/") {
        let body = format!(
            r#"[{{"type":"file","path":"weights.bin","size":{},"lfs":{{"oid":"{}","size":{}}}}}]"#,
            payload.len(),
            sha,
            payload.len()
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        if let Err(err) = socket.write_all(resp.as_bytes()).await {
            tracing::debug!(error = %err, "test server tree write error");
        }
        return;
    }

    if first_line.contains("/resolve/") && first_line.contains("weights.bin") {
        let range_line = req
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("range:"))
            .map_or_else(String::new, |l| l.trim().to_owned());
        match ranges.lock() {
            Ok(mut guard) => guard.push(range_line),
            Err(err) => {
                tracing::debug!(error = %err, "test server ranges lock poisoned");
            }
        }

        let attempt_no = attempts.fetch_add(1, Ordering::SeqCst);
        if attempt_no == 0 {
            let body = "Upstream shard temporarily unavailable";
            let resp = format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            if let Err(err) = socket.write_all(resp.as_bytes()).await {
                tracing::debug!(error = %err, "test server 503 write error");
            }
            return;
        }

        let tail = payload.get(resume_offset..).unwrap_or(&[]);
        let header = format!(
            "HTTP/1.1 206 Partial Content\r\nETag: \"{sha}\"\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            resume_offset,
            payload.len().saturating_sub(1),
            payload.len(),
            tail.len()
        );
        if let Err(err) = socket.write_all(header.as_bytes()).await {
            tracing::debug!(error = %err, "test server 206 header write error");
            return;
        }
        if let Err(err) = socket.write_all(tail).await {
            tracing::debug!(error = %err, "test server 206 body write error");
        }
    }
}

#[tokio::test]
async fn test_download_repo_resumes_from_part_and_reports_retry_and_continue_status() {
    let full_payload: Vec<u8> = (0u8..64u8).map(|i| b'A' + (i % 26)).collect();
    let resume_offset: usize = 16;
    let full_sha256 = hex::encode(Sha256::digest(&full_payload));

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local TCP server");
    let addr = listener.local_addr().expect("local addr");
    let base_url = format!("http://{addr}");

    let file_attempt_counter = Arc::new(AtomicUsize::new(0));
    let observed_range_headers: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let server_payload = full_payload.clone();
    let server_sha = full_sha256.clone();
    let server_attempts = Arc::clone(&file_attempt_counter);
    let server_ranges = Arc::clone(&observed_range_headers);

    let server_task = tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            tokio::spawn(handle_resume_test_connection(
                socket,
                server_payload.clone(),
                server_sha.clone(),
                resume_offset,
                Arc::clone(&server_attempts),
                Arc::clone(&server_ranges),
            ));
        }
    });

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let models_dir = temp_dir.path();
    let target_dir = models_dir.join("test-org--test-model");
    tokio::fs::create_dir_all(&target_dir)
        .await
        .expect("create target dir");

    let part_path = target_dir.join("weights.bin.part");
    tokio::fs::write(&part_path, &full_payload[..resume_offset])
        .await
        .expect("write partial .part file");
    let meta = PartTransferMeta {
        etag: Some(format!("\"{full_sha256}\"")),
        expected_size: full_payload.len() as u64,
        committed_bytes: resume_offset as u64,
    };
    write_part_meta_sidecar(&part_path, &meta).await;

    let mut cfg = HubClientConfig::default()
        .with_endpoint(&base_url)
        .expect("endpoint");
    cfg.retry_backoff_ms = 20;
    cfg.max_retries = 3;
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("test-org/test-model").expect("parse HubSource");

    let recorded_events: Arc<Mutex<Vec<HubDownloadProgress>>> = Arc::new(Mutex::new(Vec::new()));
    let events_clone = Arc::clone(&recorded_events);

    let result_dir = client
        .download_repo(
            &source,
            models_dir,
            Some("test-org--test-model"),
            move |ev| match events_clone.lock() {
                Ok(mut guard) => guard.push(ev),
                Err(err) => {
                    tracing::debug!(error = %err, "recorded_events lock poisoned");
                }
            },
        )
        .await
        .expect("download_repo should succeed after resuming and retrying");

    server_task.abort();

    let final_bytes = tokio::fs::read(result_dir.join("weights.bin"))
        .await
        .expect("read final downloaded weights.bin");
    assert_eq!(final_bytes, full_payload);

    let ranges = observed_range_headers
        .lock()
        .expect("lock observed_range_headers")
        .clone();
    assert!(
        ranges.iter().any(|r| r.contains("bytes=16-")),
        "expected HTTP Range: bytes=16- header on continuation, got {ranges:?}"
    );

    let events = recorded_events
        .lock()
        .expect("lock recorded_events")
        .clone();
    assert_resume_and_retry_events(&events);
}

fn assert_resume_and_retry_events(events: &[HubDownloadProgress]) {
    assert!(
        events.iter().any(|e| {
            matches!(e, HubDownloadProgress::Resuming { .. })
                && e.format_cli_line()
                    .contains("↻ [flm-get · Resume 1/1] Continuing [1/1] weights.bin")
                && e.format_cli_line().contains("(25.0% on disk)")
        }),
        "expected HubDownloadProgress::Resuming event with 25.0% CLI line, got {events:?}"
    );

    assert!(
        events.iter().any(|e| {
            matches!(e, HubDownloadProgress::Retrying { .. })
                && e.is_degraded_or_retrying()
                && e.format_cli_line().starts_with(
                    "⚠ [flm-get · Retry 1/3] Server unavailable / stream interrupted on weights.bin"
                )
        }),
        "expected HubDownloadProgress::Retrying event on HTTP 503, got {events:?}"
    );

    assert!(
        events
            .iter()
            .any(|e| matches!(e, HubDownloadProgress::Ready { .. })),
        "expected HubDownloadProgress::Ready event"
    );
}

#[tokio::test]
async fn test_concurrent_download_repo_with_cancel_returns_download_in_progress_without_deleting_part_file()
 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let base_url = format!("http://{}", listener.local_addr().expect("addr"));
    let entered_server = Arc::new(tokio::sync::Notify::new());
    let release_server = Arc::new(tokio::sync::Notify::new());
    let (entered_clone, release_clone) = (Arc::clone(&entered_server), Arc::clone(&release_server));
    let server_task = tokio::spawn(async move {
        match listener.accept().await {
            Ok((mut socket, _)) => {
                let mut buf = [0u8; 512];
                let bytes_read = socket
                    .read(&mut buf)
                    .await
                    .expect("read client HTTP request");
                assert!(bytes_read > 0, "expected non-empty HTTP request");
                entered_clone.notify_one();
                release_clone.notified().await;
            }
            Err(err) => panic!("mock listener accept failed: {err}"),
        }
    });
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let models_dir = temp_dir.path();
    let folder_name = "test-org--test-model";
    let target_dir = models_dir.join(folder_name);
    tokio::fs::create_dir_all(&target_dir).await.expect("mkdir");
    let part_path = target_dir.join("weights.bin.part");
    let active_part_bytes = b"active_in_flight_part_payload";
    tokio::fs::write(&part_path, active_part_bytes)
        .await
        .expect("seed .part");
    let mut cfg = HubClientConfig::default()
        .with_endpoint(&base_url)
        .expect("endpoint");
    cfg.max_retries = 0;
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("test-org/test-model").expect("parse HubSource");
    let (client_first, source_first, models_dir_first) =
        (client.clone(), source.clone(), models_dir.to_path_buf());
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let first_task = tokio::spawn(async move {
        client_first
            .download_repo_with_cancel(
                &source_first,
                &models_dir_first,
                Some(folder_name),
                DownloadCancel::from_watch(cancel_rx),
                |_progress| {},
            )
            .await
    });
    entered_server.notified().await;
    let second_res = client
        .download_repo_with_cancel(
            &source,
            models_dir,
            Some(folder_name),
            DownloadCancel::never(),
            |_progress| {},
        )
        .await;
    assert!(
        matches!(second_res, Err(HubError::DownloadInProgress { ref repo, .. }) if repo == "test-org/test-model"),
        "expected HubError::DownloadInProgress on concurrent download, got {second_res:?}"
    );
    let surviving_part = tokio::fs::read(&part_path).await.expect("read .part");
    assert_eq!(surviving_part.as_slice(), active_part_bytes);
    cancel_tx.send_replace(true);
    release_server.notify_waiters();
    server_task.abort();
    let first_outcome = first_task
        .await
        .expect("join cancelled first download task");
    assert!(
        matches!(
            first_outcome,
            Err(HubError::Cancelled { .. } | HubError::Network { .. })
        ),
        "expected HubError::Cancelled or closed-socket HubError::Network on aborted first download task, got {first_outcome:?}"
    );
}
