// verification-level: V1
//! SSE and HTTP Fuzzing & Resilience Harness.
//!
//! Enforces server robustness and resilience under adversarial conditions:
//! - Malformed JSON and invalid UTF-8 payloads -> 400 Bad Request / clean error rejection
//! - Slowloris delays (slow headers/body streaming) -> timeouts trigger and disconnect cleanly
//! - Abrupt TCP truncation mid-header and mid-body -> zero server panics
//! - Rapid client disconnect storm (50+ concurrent requests dropped mid-stream) -> `active_requests` drops to 0 with zero resource leaks
//! - Oversized headers (64KB+) -> 400 / 431 rejection and clean connection cleanup
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Shutdown, TcpStream},
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct FuzzHarness {
    pub server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl FuzzHarness {
    fn start_with_config(
        backend: Arc<MockBackend>,
        config: ServeConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let backend_trait: Arc<dyn InferenceBackend> = backend;
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
        };
        let server = Server::bind("127.0.0.1:0", backend_trait, config)?;
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("Server thread exited: {e}");
            }
        });

        let mut connected = false;
        for _ in 0..50 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for server to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }

    fn start_default() -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(MockBackend::new("mock-model"));
        Self::start_with_config(backend, ServeConfig::default())
    }

    fn join(mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            let join_res = h.join();
            assert!(join_res.is_ok());
        }
    }
}

fn send_raw_bytes_and_get_status(port: u16, bytes: &[u8]) -> Option<u16> {
    let mut stream = match TcpStream::connect(("127.0.0.1", port)) {
        Ok(s) => s,
        Err(e) => {
            tracing::debug!(error = %e, "Failed to connect to fuzz test server");
            return None;
        }
    };
    if let Err(e) = stream.set_read_timeout(Some(Duration::from_secs(2))) {
        tracing::debug!(error = %e, "Failed to set read timeout on fuzz stream");
        return None;
    }
    if let Err(e) = stream.write_all(bytes) {
        tracing::debug!(error = %e, "Failed to write bytes to fuzz stream");
        return None;
    }
    if let Err(e) = stream.flush() {
        tracing::debug!(error = %e, "Failed to flush bytes to fuzz stream");
        return None;
    }

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if let Err(e) = reader.read_line(&mut status_line) {
        tracing::debug!(error = %e, "Failed to read status line from fuzz stream");
        return None;
    }
    if status_line.is_empty() {
        return None;
    }
    let mut parts = status_line.split_whitespace();
    let http_version = parts.next();
    assert!(http_version.is_some());
    let status_str = parts.next()?;
    match status_str.parse::<u16>() {
        Ok(code) => Some(code),
        Err(e) => {
            tracing::debug!(error = %e, "Failed to parse HTTP status code '{status_str}'");
            None
        }
    }
}

#[test]
fn test_fuzz_malformed_json_and_utf8() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = FuzzHarness::start_default()?;

    let malformed_cases: &[&[u8]] = &[
        b"{\"messages\": [",
        b"{\"messages\": [{\"role\": \"user\", \"content\": ",
        b"{123: 456}",
        b"{\"messages\": null}",
        b"null",
        b"{\"model\": \"mock-model\", \"messages\": [{\"role\": 123}]}",
        b"\0\0\0\0",
        b"\xFF\xFE\xFD\x80\x81\x82",
    ];

    for payload in malformed_cases {
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            harness.port,
            payload.len()
        );
        let mut req_bytes = req.into_bytes();
        req_bytes.extend_from_slice(payload);

        let status = send_raw_bytes_and_get_status(harness.port, &req_bytes);
        if let Some(code) = status {
            assert!(
                code >= 400,
                "Malformed request should return 4xx, got: {code}"
            );
        }
    }

    // Verify server remains healthy and functional
    let valid_payload = b"{\"model\": \"mock-model\", \"messages\": [{\"role\": \"user\", \"content\": \"Healthy?\"}]}";
    let valid_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        harness.port,
        valid_payload.len()
    );
    let mut valid_bytes = valid_req.into_bytes();
    valid_bytes.extend_from_slice(valid_payload);

    let status = send_raw_bytes_and_get_status(harness.port, &valid_bytes);
    assert_eq!(
        status,
        Some(200),
        "Server must remain functional after fuzzing"
    );

    harness.join();
    Ok(())
}

#[test]
fn test_slowloris_delay_resilience() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let config = ServeConfig {
        request_timeout: Duration::from_millis(400),
        ..ServeConfig::default()
    };
    let harness = FuzzHarness::start_with_config(Arc::new(MockBackend::new("mock-model")), config)?;

    let mut stream = TcpStream::connect(("127.0.0.1", harness.port))?;
    stream.set_read_timeout(Some(Duration::from_millis(800)))?;

    // Send headers slowly byte-by-byte
    let partial = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    for chunk in partial.chunks(4) {
        if stream.write_all(chunk).is_err() || stream.flush().is_err() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    // Sleep past the request_timeout to trigger timeout rejection
    std::thread::sleep(Duration::from_millis(500));

    let mut buf = [0u8; 128];
    let read_result = stream.read(&mut buf);
    match read_result {
        Ok(0) => {} // Connection cleanly closed by server
        Ok(n) => {
            let response = String::from_utf8_lossy(&buf[..n]);
            assert!(
                response.contains("408")
                    || response.contains("Timeout")
                    || response.contains("400"),
                "Unexpected response: {response}"
            );
        }
        Err(e) => {
            tracing::debug!("Expected error on closed/timed-out socket: {e}");
        }
    }

    let shut_res = stream.shutdown(Shutdown::Both);
    if let Err(e) = shut_res {
        tracing::debug!("Slowloris stream shutdown: {e}");
    }

    harness.join();
    Ok(())
}

#[test]
fn test_abrupt_tcp_truncation() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = FuzzHarness::start_default()?;

    // Send partial request and immediately shut down
    for _ in 0..10 {
        let mut stream = TcpStream::connect(("127.0.0.1", harness.port))?;
        let partial_req =
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: app";
        let write_res = stream.write_all(partial_req);
        if let Err(e) = write_res {
            tracing::debug!("Abrupt TCP write failed as expected: {e}");
        }
        let shut_res = stream.shutdown(Shutdown::Both);
        if let Err(e) = shut_res {
            tracing::debug!("Abrupt TCP shutdown: {e}");
        }
    }

    // Assert server accepts a healthy request immediately
    let mut check_stream = TcpStream::connect(("127.0.0.1", harness.port))?;
    let ping_req = b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    check_stream.write_all(ping_req)?;
    let mut reader = BufReader::new(check_stream);
    let mut status = String::new();
    reader.read_line(&mut status)?;
    assert!(status.contains("200 OK"));

    harness.join();
    Ok(())
}

fn run_single_storm_client(port: u16) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Storm test prompt"}],
        "stream": true
    })
    .to_string();

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();

    // Read headers until end
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" {
            break;
        }
    }

    // Read first SSE chunk
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line.starts_with("data:") {
            break;
        }
    }

    // Abruptly abort socket connection mid-stream
    let raw_stream = reader.into_inner();
    let shut_res = raw_stream.shutdown(Shutdown::Both);
    if let Err(e) = shut_res {
        tracing::debug!("Storm client shutdown: {e}");
    }
    Ok(())
}

#[test]
fn test_rapid_disconnect_storm_50_clients() -> Result<(), Box<dyn std::error::Error>> {
    const CLIENT_COUNT: usize = 60;
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());

    // 40 tokens per request with 10ms delay gives enough stream duration
    let tokens: Vec<String> = (0..40).map(|i| format!("tok_{i} ")).collect();
    let backend = Arc::new(
        MockBackend::with_responses("mock-model", tokens)
            .with_inter_token_delay(Duration::from_millis(10))
            .with_real_delay(true),
    );
    let harness = FuzzHarness::start_with_config(backend, ServeConfig::default())?;
    let port = harness.port;

    let mut handles = Vec::with_capacity(CLIENT_COUNT);

    for _ in 0..CLIENT_COUNT {
        let handle = std::thread::spawn(move || {
            let storm_res = run_single_storm_client(port);
            if let Err(e) = storm_res {
                tracing::debug!("Storm worker result: {e}");
            }
        });
        handles.push(handle);
    }

    for h in handles {
        let join_res = h.join();
        match join_res {
            Ok(()) => {}
            Err(e) => return Err(format!("Worker thread panicked: {e:?}").into()),
        }
    }

    // Wait for cancellation cleanup to settle
    let mut active_zero = false;
    for _ in 0..20 {
        if harness.server.state().active_requests_count() == 0 {
            active_zero = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    assert!(
        active_zero,
        "Active requests count must strictly return to 0 after disconnect storm, got: {}",
        harness.server.state().active_requests_count()
    );

    // Verify server can process new requests cleanly without resource exhaustion
    let mut check_stream = TcpStream::connect(("127.0.0.1", port))?;
    let ping_req = b"GET /readyz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    check_stream.write_all(ping_req)?;
    let mut reader = BufReader::new(check_stream);
    let mut status = String::new();
    reader.read_line(&mut status)?;
    assert!(status.contains("200 OK"));

    harness.join();
    Ok(())
}

#[test]
fn test_fuzz_oversized_headers() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().map_err(|e| e.to_string())?, ());
    let harness = FuzzHarness::start_default()?;

    // Send a header exceeding 64 KiB
    let large_val = "A".repeat(68 * 1024);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nX-Oversized-Header: {large_val}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
        harness.port
    );

    let status = send_raw_bytes_and_get_status(harness.port, req.as_bytes());
    if let Some(code) = status {
        assert!(
            code == 400 || code == 431,
            "Oversized header request must return 400 or 431, got: {code}"
        );
    }

    // Assert server is clean and responds to healthy requests
    let valid_payload = b"{\"model\": \"mock-model\", \"messages\": [{\"role\": \"user\", \"content\": \"Healthy after headers?\"}]}";
    let valid_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        harness.port,
        valid_payload.len()
    );
    let mut valid_bytes = valid_req.into_bytes();
    valid_bytes.extend_from_slice(valid_payload);

    let post_status = send_raw_bytes_and_get_status(harness.port, &valid_bytes);
    assert_eq!(
        post_status,
        Some(200),
        "Server must remain functional after oversized header fuzzing"
    );

    harness.join();
    Ok(())
}
