// verification-level: V5
//! Integration tests for x-flm-session header plumbing and cached token telemetry.
//!
//! Verifies:
//! 1. `x-flm-session` header is accepted and echoed on chat completions.
//! 2. Unpinned requests have a generated/derived session header in the response.
//! 3. `prompt_tokens_details.cached_tokens` is accurately returned in usage payloads.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{ServeConfig, Server, names::HEADER_FLM_SESSION};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TestServerHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestServerHarness {
    fn start(model_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let backend = MockBackend::new(model_name);
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..ServeConfig::default()
        };
        let server = Server::bind("127.0.0.1:0", Arc::new(backend), config)?;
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

impl Drop for TestServerHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            let join_res = h.join();
            if let Err(e) = join_res {
                tracing::warn!("join server thread failed: {e:?}");
            }
        }
    }
}

type HttpResponseTuple = (u16, Vec<(String, String)>, String);

fn execute_http_request(
    port: u16,
    req: &str,
) -> Result<HttpResponseTuple, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;

    let status_code: u16 = match status_line.split_whitespace().nth(1) {
        Some(code_str) => code_str.parse()?,
        None => return Err("No status code in response".into()),
    };

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let trimmed = line.trim_end();
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "content-length" {
                match val.parse::<usize>() {
                    Ok(len) => content_length = Some(len),
                    Err(err) => tracing::warn!("Failed to parse content-length: {err}"),
                }
            }
            headers.push((key, val));
        }
    }

    let body = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).to_string()
    } else {
        let mut b = String::new();
        reader.read_to_string(&mut b)?;
        b
    };

    Ok((status_code, headers, body))
}

#[test]
fn test_session_header_round_trip_pinned() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start("flm-test")?;
    let pinned_session = "test-pinned-session-42";

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 10
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         {}: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str.len(),
        HEADER_FLM_SESSION,
        pinned_session,
        body_str
    );

    let (code, headers, body) = execute_http_request(harness.port, &req)?;
    assert_eq!(
        code, 200,
        "POST /v1/chat/completions returned {code}: {body}"
    );

    let session_header = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(HEADER_FLM_SESSION))
        .map(|(_, v)| v.as_str());
    assert_eq!(
        session_header,
        Some(pinned_session),
        "Response must echo back the pinned session header"
    );

    let parsed: serde_json::Value = serde_json::from_str(&body)?;
    let usage = &parsed["usage"];
    assert!(usage.is_object(), "Usage object must be present: {body}");
    assert!(
        usage.get("prompt_tokens_details").is_none(),
        "Uncached request must omit prompt_tokens_details rather than fabricating Some(0): {body}"
    );
    Ok(())
}

#[derive(Debug)]
struct CachedPrefixBackend {
    inner: MockBackend,
    cached_prefix_tokens: usize,
}

impl flm_serve::InferenceBackend for CachedPrefixBackend {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        self.inner.chat_template_style()
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        self.inner.model_descriptor()
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.inner.encode(prompt, add_special)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.inner.decode(tokens)
    }

    fn default_gen_config(&self) -> flm_common::GenerationConfig {
        self.inner.default_gen_config()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&flm_common::GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }

    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        if session_id == Some("test-cached-session") {
            Some(self.cached_prefix_tokens)
        } else {
            None
        }
    }

    fn max_context_length(&self) -> Option<usize> {
        self.inner.max_context_length()
    }

    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }
}

#[test]
fn test_session_header_reports_real_cached_prefix_tokens() -> Result<(), Box<dyn std::error::Error>>
{
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let backend = CachedPrefixBackend {
        inner: MockBackend::new("flm-test"),
        cached_prefix_tokens: 7,
    };
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..ServeConfig::default()
    };
    let server = Server::bind("127.0.0.1:0", Arc::new(backend), config)?;
    let port = server.local_addr()?.port();
    let server_arc = Arc::new(server);
    let s_clone = Arc::clone(&server_arc);
    let handle = std::thread::spawn(move || {
        if let Err(e) = s_clone.run_sync() {
            tracing::debug!("Server exited: {e}");
        }
    });

    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Hello cached world"}],
        "max_tokens": 10
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         {}: test-cached-session\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        port,
        body_str.len(),
        HEADER_FLM_SESSION,
        body_str
    );

    let (code, _headers, body) = execute_http_request(port, &req)?;
    server_arc.shutdown();
    if let Err(e) = handle.join() {
        tracing::warn!("Server thread join failed: {e:?}");
    }

    assert_eq!(
        code, 200,
        "POST /v1/chat/completions returned {code}: {body}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
        serde_json::json!(7),
        "Real KV prefix cache hits must be reported in prompt_tokens_details.cached_tokens: {body}"
    );
    Ok(())
}

#[test]
fn test_session_header_unpinned_has_generated_session() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let harness = TestServerHarness::start("flm-test")?;

    let payload = serde_json::json!({
        "model": "flm-test",
        "messages": [{"role": "user", "content": "Unpinned conversation test"}],
        "max_tokens": 10
    });
    let body_str = payload.to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        harness.port,
        body_str.len(),
        body_str
    );

    let (code, headers, body) = execute_http_request(harness.port, &req)?;
    assert_eq!(
        code, 200,
        "POST /v1/chat/completions returned {code}: {body}"
    );

    let session_header = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(HEADER_FLM_SESSION))
        .map(|(_, v)| v.as_str());
    assert!(
        session_header.is_some_and(|s| !s.is_empty()),
        "Unpinned requests must receive a generated session header in response"
    );
    Ok(())
}
