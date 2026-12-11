// verification-level: V5
//! Integration tests for Log Hygiene & Secret Redaction.
#![cfg(test)]

use std::{
    fmt::Write as _,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;
use tracing_subscriber::layer::SubscriberExt;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Clone, Default)]
struct LogCapture {
    logs: Arc<Mutex<Vec<String>>>,
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for LogCapture {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct Visitor(String);
        impl tracing::field::Visit for Visitor {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                assert!(write!(self.0, " {}={value:?}", field.name()).is_ok());
            }
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                assert!(write!(self.0, " {}={value}", field.name()).is_ok());
            }
        }
        let mut visitor = Visitor(format!("{}:", event.metadata().level()));
        event.record(&mut visitor);
        let mut lock = self.logs.lock().unwrap_or_else(PoisonError::into_inner);
        lock.push(visitor.0);
    }
}

struct TestHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestHarness {
    fn start(config: ServeConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = Arc::new(MockBackend::new("mock-model"));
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

fn send_raw_http(
    port: u16,
    req: &str,
) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("Invalid status line: {status_line}"))?
        .parse()?;

    let mut headers = String::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(content_length);
        }
        headers.push_str(&line);
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body).into_owned();

    Ok((status_code, headers, body_str))
}

#[test]
fn test_log_hygiene_no_api_key_or_prompt_leaks() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    let capture = LogCapture::default();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    let sub_guard = tracing::subscriber::set_default(subscriber);

    let secret_key = "super-secret-api-key-99999";
    let secret_prompt = "confidential-financial-data-12345";

    let config = ServeConfig {
        api_key: Some(secret_key.to_owned()),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let payload = serde_json::json!({
        "model": "mock-model",
        "messages": [
            {"role": "user", "content": secret_prompt}
        ]
    });
    let body_str = serde_json::to_string(&payload).unwrap();
    let len = body_str.len();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret_key}\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n{body_str}"
    );

    let (code, headers, body) = send_raw_http(harness.port, &req).unwrap();
    assert_eq!(code, 200, "Request should succeed");
    assert_ne!(body, "");
    assert!(headers.to_ascii_lowercase().contains("x-request-id:"));

    let captured = capture.logs.lock().unwrap().clone();
    for line in captured {
        // Assert API key never appears anywhere in logs
        assert!(
            !line.contains(secret_key),
            "API key was leaked into logs: {line}"
        );
        // Assert prompt text does not appear in INFO, WARN, or ERROR logs
        if line.starts_with("INFO") || line.starts_with("WARN") || line.starts_with("ERROR") {
            assert!(
                !line.contains(secret_prompt),
                "User prompt was leaked into {line}"
            );
        }
    }
    assert_ne!(size_of_val(&sub_guard), usize::MAX);
}
