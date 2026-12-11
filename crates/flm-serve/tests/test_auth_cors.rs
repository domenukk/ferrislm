// verification-level: V5
//! Integration tests for Authentication and CORS allowlist.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{InferenceBackend, ServeConfig, ServeOptions, Server};
use flm_testkit::MockBackend;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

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
fn test_auth_enforcement_bearer_token() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        api_key: Some("secret-test-token-12345".to_owned()),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    // 1. Request to /v1/models without auth -> 401
    let (code, headers_no_auth, body) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    assert_ne!(headers_no_auth, "");
    assert_eq!(code, 401, "Expected 401 without auth header, got {code}");
    assert!(body.contains("auth_error") || body.contains("authentication"));

    // 2. Request with invalid token -> 401
    let (code, headers_wrong, body_wrong) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\n\r\n",
    )
    .unwrap();
    assert_ne!(headers_wrong, "");
    assert_eq!(code, 401, "Expected 401 with wrong key, got {code}");
    assert!(body_wrong.contains("auth_error") || body_wrong.contains("Invalid"));

    // 3. Request with valid token -> 200
    let (code, headers_valid, body) = send_raw_http(
        harness.port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-test-token-12345\r\n\r\n",
    )
    .unwrap();
    assert_ne!(headers_valid, "");
    assert_eq!(code, 200, "Expected 200 with valid key, got {code}");
    assert!(body.contains("mock-model"));

    // 4. Probes are exempted from auth
    let (code, headers_health, body_health) = send_raw_http(
        harness.port,
        "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    assert!(!headers_health.is_empty() && !body_health.is_empty());
    assert_eq!(code, 200, "Expected 200 for /health without auth");

    let (code, headers_ready, body_ready) = send_raw_http(
        harness.port,
        "GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    assert!(!headers_ready.is_empty() && !body_ready.is_empty());
    assert_eq!(code, 200, "Expected 200 for /readyz without auth");
}

#[test]
fn test_api_key_resolution_from_file_and_env() -> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. Test resolution from key file
    let tmp_dir = std::env::temp_dir();
    let key_file = tmp_dir.join(format!("flm_test_key_{}.txt", std::process::id()));
    std::fs::write(&key_file, "  secret-from-file-key \n")?;

    let opts = ServeOptions {
        api_key_file: Some(key_file.clone()),
        ..ServeOptions::default()
    };
    let cfg = ServeConfig::from_options(opts)?;
    assert_eq!(cfg.api_key.as_deref(), Some("secret-from-file-key"));
    std::fs::remove_file(key_file)?;

    // 2. Test resolution from FLM_API_KEY environment variable
    // SAFETY: Environment variable is set in single-threaded test context.
    unsafe {
        std::env::set_var("FLM_API_KEY", "secret-from-env-var");
    }
    let opts = ServeOptions::default();
    let cfg = ServeConfig::from_options(opts)?;
    assert_eq!(cfg.api_key.as_deref(), Some("secret-from-env-var"));
    // SAFETY: Environment variable is removed in single-threaded test context.
    unsafe {
        std::env::remove_var("FLM_API_KEY");
    }
    Ok(())
}

#[test]
fn test_bind_address_security_policy() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    // Non-loopback host without key and without insecure_no_auth must be rejected
    let opts = ServeOptions {
        host: Some("0.0.0.0".to_owned()),
        insecure_no_auth: false,
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_err());

    let opts = ServeOptions {
        host: Some("192.168.1.50".to_owned()),
        insecure_no_auth: false,
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_err());

    // Non-loopback with insecure_no_auth must be accepted
    let opts = ServeOptions {
        host: Some("0.0.0.0".to_owned()),
        insecure_no_auth: true,
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_ok());

    // Loopback without auth is accepted
    let opts = ServeOptions {
        host: Some("127.0.0.1".to_owned()),
        insecure_no_auth: false,
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_ok());
}

#[test]
fn test_cors_allowlist_and_wildcard_rules() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. Wildcard origin WITH API key must be rejected by ServeConfig::from_options
    let opts = ServeOptions {
        cors_origins: vec!["*".to_owned()],
        ..ServeOptions::default()
    };
    // If env key is set, it fails
    // SAFETY: Environment variable is set in single-threaded test context.
    unsafe {
        std::env::set_var("FLM_API_KEY", "any-key");
    }
    assert!(
        ServeConfig::from_options(opts).is_err(),
        "Wildcard CORS with API key must fail"
    );
    // SAFETY: Environment variable is removed in single-threaded test context.
    unsafe {
        std::env::remove_var("FLM_API_KEY");
    }

    // 2. Specific allowed origin preflight test
    let config = ServeConfig {
        cors_origins: vec!["https://app.example.com".to_owned()],
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    let preflight_req = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example.com\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: content-type,authorization\r\n\r\n";
    let (code, headers, body) = send_raw_http(harness.port, preflight_req).unwrap();
    assert!(
        body.is_empty(),
        "OPTIONS preflight body must be empty: {body}"
    );
    assert!(code == 200 || code == 204, "Preflight status code {code}");
    let headers_lower = headers.to_ascii_lowercase();
    assert!(
        headers_lower.contains("access-control-allow-origin: https://app.example.com"),
        "Headers missing allow-origin: {headers}"
    );
    assert!(
        headers_lower.contains("x-request-id"),
        "Headers missing x-request-id: {headers}"
    );

    // 3. Disallowed origin preflight
    let disallowed_req = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://malicious.site\r\nAccess-Control-Request-Method: POST\r\n\r\n";
    let (dis_code, dis_headers, dis_body) = send_raw_http(harness.port, disallowed_req).unwrap();
    assert!(
        dis_body.is_empty(),
        "Disallowed preflight body must be empty: {dis_body}"
    );
    assert!(dis_code == 200 || dis_code == 204 || dis_code == 403 || dis_code == 400);
    let dis_headers_lower = dis_headers.to_ascii_lowercase();
    assert!(
        !dis_headers_lower.contains("access-control-allow-origin: https://malicious.site"),
        "Disallowed origin was echoed in CORS headers: {dis_headers}"
    );
}

#[test]
fn test_auth_path_traversal_prevention() {
    let _test_lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let config = ServeConfig {
        api_key: Some("secret-test-token-12345".to_owned()),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(config).unwrap();

    // 1. Path traversal attempting to bypass auth via /health/../v1/models
    let (code, _headers, body) = send_raw_http(
        harness.port,
        "GET /health/../v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    assert_eq!(
        code, 401,
        "Path traversal /health/../v1/models must be 401 Unauthorized: {body}"
    );

    // 2. Path traversal via /readyz/../v1/chat/completions
    let (code, _headers, body) = send_raw_http(
        harness.port,
        "POST /readyz/../v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )
    .unwrap();
    assert_eq!(
        code, 401,
        "Path traversal /readyz/../v1/chat/completions must be 401: {body}"
    );

    // 3. Dot-slash attempts /./v1/models
    let (code, _headers, body) = send_raw_http(
        harness.port,
        "GET /./v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .unwrap();
    assert_eq!(code, 401, "Normalized /./v1/models must be 401: {body}");
}
