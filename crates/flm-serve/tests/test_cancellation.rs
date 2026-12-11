// verification-level: V5
//! Integration tests for Client Disconnect Cancellation.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TestHarness {
    server: Arc<Server>,
    pub port: u16,
    pub backend: Arc<MockBackend>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestHarness {
    fn start(backend: Arc<MockBackend>) -> Result<Self, Box<dyn std::error::Error>> {
        let backend_trait: Arc<dyn InferenceBackend> = backend.clone();
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..ServeConfig::default()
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
            backend,
            handle: Some(handle),
        })
    }
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

fn send_stream_request_and_await_first_chunk(
    port: u16,
    path: &str,
    payload: &serde_json::Value,
) -> Result<TcpStream, Box<dyn std::error::Error>> {
    let body_str = serde_json::to_string(payload)?;
    let len = body_str.len();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }

    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line.starts_with("data:") {
            break;
        }
    }

    Ok(reader.into_inner())
}

#[test]
fn test_disconnect_cancels_chat_stream_within_one_token() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let prev_grace = flm_serve::StreamReplayHub::global().reconnect_grace_period();
    flm_serve::StreamReplayHub::global().set_reconnect_grace_period(Duration::ZERO);

    // Configure backend to emit 30 tokens with a 25ms delay per token
    let words = vec![(0..30).fold(String::new(), |mut acc, i| {
        use std::fmt::Write as _;
        write!(acc, "word{i} ").expect("write word");
        acc
    })];
    let backend = Arc::new(
        MockBackend::with_responses("mock-model", words)
            .with_inter_token_delay(Duration::from_millis(25))
            .with_real_delay(true),
    );
    let harness = TestHarness::start(backend).unwrap();

    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true
    });
    let stream =
        send_stream_request_and_await_first_chunk(harness.port, "/v1/chat/completions", &payload)
            .unwrap();

    // Abruptly shut down the client socket to trigger disconnect cancellation
    stream
        .shutdown(std::net::Shutdown::Both)
        .expect("shutdown socket");
    drop(stream);

    // Wait up to 1s for cancellation to propagate and generator worker to halt
    let mut active_zero = false;
    for _ in 0..40 {
        if harness.server.state().active_requests_count() == 0 {
            active_zero = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    // Active requests counter must return to 0
    assert!(
        active_zero,
        "Active request count should return to 0 after disconnect, got: {}",
        harness.server.state().active_requests_count()
    );

    let mut backend_cancelled = false;
    for _ in 0..40 {
        if harness.backend.was_cancelled() {
            backend_cancelled = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        backend_cancelled,
        "Backend must be cancelled when client disconnects"
    );

    let cursor = harness.backend.cursor();
    flm_serve::StreamReplayHub::global().set_reconnect_grace_period(prev_grace);
    assert!(
        cursor <= 3,
        "Backend must terminate within <= 1 token boundary, got cursor {cursor}"
    );
}

#[test]
fn test_disconnect_cancels_completions_stream() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    let words = vec![(0..30).fold(String::new(), |mut acc, i| {
        use std::fmt::Write as _;
        write!(acc, "token{i} ").expect("write token");
        acc
    })];
    let backend = Arc::new(
        MockBackend::with_responses("mock-model", words)
            .with_inter_token_delay(Duration::from_millis(25))
            .with_real_delay(true),
    );
    let harness = TestHarness::start(backend).unwrap();

    let payload = serde_json::json!({
        "model": "mock-model",
        "prompt": "Complete this story",
        "stream": true
    });
    let stream =
        send_stream_request_and_await_first_chunk(harness.port, "/v1/completions", &payload)
            .unwrap();

    // Abruptly shut down the client socket to trigger disconnect cancellation
    stream
        .shutdown(std::net::Shutdown::Both)
        .expect("shutdown socket");

    let mut active_zero = false;
    for _ in 0..40 {
        if harness.server.state().active_requests_count() == 0 {
            active_zero = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    assert!(
        active_zero,
        "Active request count should return to 0 after disconnect, got: {}",
        harness.server.state().active_requests_count()
    );
    assert!(
        harness.backend.was_cancelled(),
        "Backend must be cancelled when client disconnects"
    );
    let cursor = harness.backend.cursor();
    assert!(
        cursor <= 3,
        "Backend must terminate within <= 1 token boundary, got cursor {cursor}"
    );
}
