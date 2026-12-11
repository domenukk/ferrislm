// verification-level: V5
//! Integration tests for Per-API-Key / Per-Tenant Quotas & Expert-Thrash Rate Limiter (`L76.F.2`).
//!
//! Verifies `docs/design/serve.md` §16.9.1, §16.9.4, and §16.9.5:
//! 1. Default per-tenant server quotas (`max_concurrent_active_sessions = 2`, `max_queued_sessions = 16`,
//!    `max_retained_sessions = 64`, RPM/TPM, and `ExpertBytesRead`).
//! 2. Active session slot gating (`max_concurrent_active_sessions`), FIFO prefill admission queueing
//!    (`max_queued_sessions`), `429 Too Many Requests` with calculated `Retry-After: <secs>`, and
//!    strict cross-key isolation (saturated key never degrades other keys).
//! 3. `max_retained_sessions` LRU eviction of oldest idle sessions per tenant and `404 Not Found`
//!    on cross-tenant `x-flm-session` access.
//! 4. Per-key RPM and TPM rate limits returning `429` + `Retry-After`.
//! 5. `ExpertBytesRead` thrash detection throttling only the offending key with `429` + `Retry-After`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_common::GenerationConfig;
use flm_runtime::{
    SessionId,
    tenant::{
        DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS, DEFAULT_MAX_QUEUED_SESSIONS,
        DEFAULT_MAX_RETAINED_SESSIONS, DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE,
        DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE, TenantServerQuotas,
    },
};
use flm_serve::{
    InferenceBackend, NamedApiKey, ServeConfig, Server, TokenQuotaPolicy,
    names::{HEADER_FLM_SESSION, HEADER_RETRY_AFTER},
    server::{
        ERROR_CODE_EXPERT_THRASH_THROTTLED, ERROR_CODE_TENANT_QUEUE_EXCEEDED,
        ERROR_CODE_TENANT_RATE_LIMIT_EXCEEDED, HEADER_EXPERT_BYTES_READ,
        HEADER_TENANT_RETAINED_SESSIONS,
    },
};

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const MODEL_ID: &str = "flm-quota-test";
const ADAPTER_ID: &str = "cpu_reference_adapter";
const KEY_ALICE_NAME: &str = "alice";
const KEY_ALICE_SECRET: &str = "flm_sk_alice_quota_secret_01";
const KEY_BOB_NAME: &str = "bob";
const KEY_BOB_SECRET: &str = "flm_sk_bob_quota_secret_02";
const KEY_CHARLIE_NAME: &str = "charlie";
const KEY_CHARLIE_SECRET: &str = "flm_sk_charlie_quota_secret_03";
const TEST_CHAT_MESSAGE: &str = "ping";
const MOCK_GENERATED_TOKEN: &str = "pong";
const TEST_CHARLIE_TPM_LIMIT: u64 = 10;

#[derive(Debug)]
struct GatedTestBackend {
    hold_alice: AtomicBool,
    alice_in_flight: AtomicUsize,
    gate_mutex: Mutex<()>,
    gate_cvar: Condvar,
}

impl GatedTestBackend {
    fn new(hold_alice: bool) -> Self {
        Self {
            hold_alice: AtomicBool::new(hold_alice),
            alice_in_flight: AtomicUsize::new(0),
            gate_mutex: Mutex::new(()),
            gate_cvar: Condvar::new(),
        }
    }

    fn release_alice(&self) {
        self.hold_alice.store(false, Ordering::Release);
        self.gate_cvar.notify_all();
    }

    fn alice_in_flight_count(&self) -> usize {
        self.alice_in_flight.load(Ordering::Acquire)
    }
}

impl InferenceBackend for GatedTestBackend {
    fn model_name(&self) -> &str {
        MODEL_ID
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        Ok(flm_serve::backend::ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        flm_serve::backend::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![10, 20, 30, 40, 50, 60])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(MOCK_GENERATED_TOKEN.to_owned())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if self.hold_alice.load(Ordering::Acquire) {
            self.alice_in_flight.fetch_add(1, Ordering::AcqRel);
            let mut guard = match self.gate_mutex.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while self.hold_alice.load(Ordering::Acquire) {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let rem = deadline.saturating_duration_since(now);
                let (next_guard, _) = match self.gate_cvar.wait_timeout(guard, rem) {
                    Ok(pair) => pair,
                    Err(p) => p.into_inner(),
                };
                guard = next_guard;
            }
            drop(guard);
            self.alice_in_flight.fetch_sub(1, Ordering::AcqRel);
        }

        let cont = callback(MOCK_GENERATED_TOKEN, 1)?;
        assert!(cont, "token callback should continue");
        Ok(MOCK_GENERATED_TOKEN.to_owned())
    }

    fn adapter_name(&self) -> String {
        ADAPTER_ID.to_owned()
    }
}

struct ServerTestHarness {
    pub server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ServerTestHarness {
    fn start(
        backend: Arc<GatedTestBackend>,
        named_keys: Vec<NamedApiKey>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            named_api_keys: named_keys,
            max_queue_depth: 64,
            ..ServeConfig::default()
        };
        let backend_trait: Arc<dyn InferenceBackend> = backend;
        let server = Server::bind("127.0.0.1:0", backend_trait, config)?;
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let server_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(err) = server_clone.run_sync() {
                tracing::debug!("Server exited: {err}");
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
        assert!(connected, "Server must accept connections within 500ms");

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }
}

impl Drop for ServerTestHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("Server thread join error: {e:?}");
        }
    }
}

type HttpReply = (u16, Vec<(String, String)>, String);

fn send_http_request(
    port: u16,
    method: &str,
    path: &str,
    bearer_secret: &str,
    extra_headers: &[(&str, &str)],
    json_body: Option<&str>,
) -> Result<HttpReply, Box<dyn std::error::Error>> {
    use std::fmt::Write as _;

    let body_str = json_body.unwrap_or("");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {bearer_secret}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n",
        body_str.len()
    );
    for &(k, v) in extra_headers {
        write!(req, "{k}: {v}\r\n").expect("write HTTP header");
    }
    req.push_str("\r\n");
    req.push_str(body_str);

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("Malformed HTTP status line: {status_line}"))?
        .parse()?;

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.trim_end().split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "content-length"
                && let Ok(len) = val.parse::<usize>()
            {
                content_length = Some(len);
            }
            headers.push((key, val));
        }
    }

    let body = if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        let mut b = String::new();
        reader.read_to_string(&mut b)?;
        b
    };

    Ok((status_code, headers, body))
}

fn build_chat_body() -> Result<String, serde_json::Error> {
    let payload = serde_json::json!({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": TEST_CHAT_MESSAGE}],
        "max_tokens": 4
    });
    serde_json::to_string(&payload)
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

#[test]
fn test_default_tenant_quotas_and_per_key_scope_initialization()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let defaults = TenantServerQuotas::default();
    assert_eq!(
        defaults.max_concurrent_active_sessions,
        DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS
    );
    assert_eq!(defaults.max_concurrent_active_sessions, 2);
    assert_eq!(defaults.max_queued_sessions, DEFAULT_MAX_QUEUED_SESSIONS);
    assert_eq!(defaults.max_queued_sessions, 16);
    assert_eq!(
        defaults.max_retained_sessions,
        DEFAULT_MAX_RETAINED_SESSIONS
    );
    assert_eq!(defaults.max_retained_sessions, 64);
    assert_eq!(
        defaults.rate_limit_requests_per_minute,
        Some(DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE)
    );
    assert_eq!(
        defaults.rate_limit_tokens_per_minute,
        Some(DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE)
    );

    let key_alice = NamedApiKey::new(KEY_ALICE_NAME, KEY_ALICE_SECRET)?;
    let key_bob = NamedApiKey::new(KEY_BOB_NAME, KEY_BOB_SECRET)?;
    let backend = Arc::new(GatedTestBackend::new(false));
    let harness = ServerTestHarness::start(backend, vec![key_alice, key_bob])?;

    let scope_alice = harness
        .server
        .tenant_scope_for_key(KEY_ALICE_NAME)
        .ok_or("Missing TenantScope for alice")?;
    let policy_alice = harness
        .server
        .tenant_policy_for_key(KEY_ALICE_NAME)
        .ok_or("Missing PerKeyTenantPolicy for alice")?;
    assert_eq!(policy_alice.tenant_id, scope_alice.id());
    assert_eq!(policy_alice.quotas, defaults);
    let scope_bob = harness
        .server
        .tenant_scope_for_key(KEY_BOB_NAME)
        .ok_or("Missing TenantScope for bob")?;

    assert_ne!(
        scope_alice.id(),
        scope_bob.id(),
        "Each NamedApiKey must map to a distinct TenantId"
    );
    assert_ne!(
        scope_alice.prefix_scope(),
        scope_bob.prefix_scope(),
        "Each TenantScope must isolate its prefix cache scope"
    );
    assert_eq!(
        scope_alice.server_quotas().max_concurrent_active_sessions,
        2
    );
    assert_eq!(scope_alice.server_quotas().max_queued_sessions, 16);
    assert_eq!(scope_alice.server_quotas().max_retained_sessions, 64);

    Ok(())
}

#[test]
fn test_per_key_quota_limits_active_and_queued_with_429_retry_after_and_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let key_alice = NamedApiKey::new(KEY_ALICE_NAME, KEY_ALICE_SECRET)?;
    let key_bob = NamedApiKey::new(KEY_BOB_NAME, KEY_BOB_SECRET)?;
    let backend = Arc::new(GatedTestBackend::new(true));
    let harness = ServerTestHarness::start(Arc::clone(&backend), vec![key_alice, key_bob])?;

    // Configure alice with max_concurrent_active_sessions = 2, max_queued_sessions = 2
    let alice_quotas = TenantServerQuotas {
        max_concurrent_active_sessions: 2,
        max_queued_sessions: 2,
        ..TenantServerQuotas::default()
    };
    let scope_alice = harness
        .server
        .set_key_tenant_quotas(KEY_ALICE_NAME, alice_quotas)
        .ok_or("Failed to configure alice tenant quotas")?;

    let chat_body = build_chat_body()?;
    let port = harness.port;

    // Spawn 2 active requests for alice (they will block in GatedTestBackend)
    let mut alice_handles = Vec::new();
    for _ in 0..2 {
        let body_clone = chat_body.clone();
        alice_handles.push(std::thread::spawn(move || {
            send_http_request(
                port,
                "POST",
                "/v1/chat/completions",
                KEY_ALICE_SECRET,
                &[],
                Some(&body_clone),
            )
            .map_or(500, |(code, _, _)| code)
        }));
    }

    // Wait until both active requests are in flight inside GatedTestBackend
    let mut reached_active = false;
    for _ in 0..100 {
        if backend.alice_in_flight_count() == 2 && scope_alice.active_sessions_count() == 2 {
            reached_active = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        reached_active,
        "Expected 2 active sessions for alice, got in_flight={} active={}",
        backend.alice_in_flight_count(),
        scope_alice.active_sessions_count()
    );

    // Spawn 2 queued requests for alice (filling max_queued_sessions = 2)
    for _ in 0..2 {
        let body_clone = chat_body.clone();
        alice_handles.push(std::thread::spawn(move || {
            send_http_request(
                port,
                "POST",
                "/v1/chat/completions",
                KEY_ALICE_SECRET,
                &[],
                Some(&body_clone),
            )
            .map_or(500, |(code, _, _)| code)
        }));
    }

    // Wait until alice's queue reaches max_queued_sessions = 2
    let mut reached_queued = false;
    for _ in 0..100 {
        if scope_alice.queued_sessions_count() == 2 {
            reached_queued = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        reached_queued,
        "Expected 2 queued sessions for alice, got {}",
        scope_alice.queued_sessions_count()
    );

    // 5th request for alice exceeds max_queued_sessions (2) -> must immediately return 429 + Retry-After
    let (code_overflow, headers_overflow, body_overflow) = send_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_overflow, 429,
        "Request exceeding max_queued_sessions must return 429 Too Many Requests: {body_overflow}"
    );
    let retry_after_str = find_header(&headers_overflow, HEADER_RETRY_AFTER)
        .ok_or("429 response must include Retry-After header")?;
    let retry_after_val: u64 = retry_after_str.parse()?;
    assert!(
        retry_after_val >= 1,
        "Calculated Retry-After must be >= 1 second, got {retry_after_val}"
    );
    assert!(
        body_overflow.contains(ERROR_CODE_TENANT_QUEUE_EXCEEDED),
        "429 body must carry '{ERROR_CODE_TENANT_QUEUE_EXCEEDED}' code: {body_overflow}"
    );

    // While alice is completely saturated (2 active + 2 queued + 429), bob's request must succeed!
    // Release gate for bob by disabling hold_alice before bob's generation or using GET /v1/models
    let (code_bob_models, _, body_bob_models) =
        send_http_request(port, "GET", "/v1/models", KEY_BOB_SECRET, &[], None)?;
    assert_eq!(
        code_bob_models, 200,
        "Bob must not be degraded or queued behind Alice's saturated scope: {body_bob_models}"
    );

    // Now release the backend gate so Alice's 2 active and 2 queued requests complete
    backend.release_alice();

    let (code_bob_chat, _, body_bob_chat) = send_http_request(
        port,
        "POST",
        "/v1/chat/completions",
        KEY_BOB_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_bob_chat, 200,
        "Bob's chat completion must succeed: {body_bob_chat}"
    );

    for handle in alice_handles {
        let status = handle
            .join()
            .map_err(|_unused| "Alice worker thread panicked")?;
        assert_eq!(
            status, 200,
            "All admitted active and queued requests for Alice must complete with 200 OK"
        );
    }

    assert_eq!(scope_alice.active_sessions_count(), 0);
    assert_eq!(scope_alice.queued_sessions_count(), 0);
    assert_eq!(scope_alice.stats().throttled_requests, 1);

    Ok(())
}

#[test]
fn test_max_retained_sessions_eviction_and_cross_tenant_session_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let key_alice = NamedApiKey::new(KEY_ALICE_NAME, KEY_ALICE_SECRET)?;
    let key_bob = NamedApiKey::new(KEY_BOB_NAME, KEY_BOB_SECRET)?;
    let backend = Arc::new(GatedTestBackend::new(false));
    let harness = ServerTestHarness::start(backend, vec![key_alice, key_bob])?;

    // Set Alice's max_retained_sessions to 3
    let alice_quotas = TenantServerQuotas {
        max_retained_sessions: 3,
        ..TenantServerQuotas::default()
    };
    let scope_alice = harness
        .server
        .set_key_tenant_quotas(KEY_ALICE_NAME, alice_quotas)
        .ok_or("Failed to set alice retained sessions quota")?;

    let chat_body = build_chat_body()?;
    let sessions = ["sess-a-1", "sess-a-2", "sess-a-3", "sess-a-4"];

    for sid in sessions {
        let (code, headers, body) = send_http_request(
            harness.port,
            "POST",
            "/v1/chat/completions",
            KEY_ALICE_SECRET,
            &[(HEADER_FLM_SESSION, sid)],
            Some(&chat_body),
        )?;
        assert_eq!(code, 200, "Session {sid} request failed: {body}");
        let retained_hdr = find_header(&headers, HEADER_TENANT_RETAINED_SESSIONS)
            .ok_or("Missing x-flm-tenant-retained-sessions header")?;
        let retained_count: usize = retained_hdr.parse()?;
        assert!(
            retained_count <= 3,
            "Retained sessions ({retained_count}) must never exceed max_retained_sessions (3)"
        );
    }

    // Oldest idle session ("sess-a-1") must have been evicted to keep retained count at 3
    assert_eq!(scope_alice.retained_sessions_count(), 3);
    assert!(
        !scope_alice.has_session(&SessionId::new("sess-a-1")),
        "Oldest idle session 'sess-a-1' must be evicted when 4th session is retained"
    );
    assert!(scope_alice.has_session(&SessionId::new("sess-a-2")));
    assert!(scope_alice.has_session(&SessionId::new("sess-a-3")));
    assert!(scope_alice.has_session(&SessionId::new("sess-a-4")));
    assert_eq!(scope_alice.stats().evicted_sessions, 1);

    // Bob attempts to use Alice's retained session "sess-a-4" -> must return 404 Not Found (never 200 or 403)
    let (bob_code, _, bob_body) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_BOB_SECRET,
        &[(HEADER_FLM_SESSION, "sess-a-4")],
        Some(&chat_body),
    )?;
    assert_eq!(
        bob_code, 404,
        "Cross-tenant access to Alice's session must return 404 Not Found: {bob_body}"
    );

    // Alice can still use her own session "sess-a-4"
    let (alice_code, _, alice_body) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[(HEADER_FLM_SESSION, "sess-a-4")],
        Some(&chat_body),
    )?;
    assert_eq!(
        alice_code, 200,
        "Alice must still resolve her own session: {alice_body}"
    );

    Ok(())
}

#[test]
fn test_per_key_rpm_and_tpm_limits_return_429_with_retry_after()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let key_alice =
        NamedApiKey::new(KEY_ALICE_NAME, KEY_ALICE_SECRET)?.with_quota(TokenQuotaPolicy {
            rpm: Some(2),
            ..TokenQuotaPolicy::default()
        });
    let key_charlie =
        NamedApiKey::new(KEY_CHARLIE_NAME, KEY_CHARLIE_SECRET)?.with_quota(TokenQuotaPolicy {
            tpm: Some(TEST_CHARLIE_TPM_LIMIT),
            ..TokenQuotaPolicy::default()
        });
    let key_bob = NamedApiKey::new(KEY_BOB_NAME, KEY_BOB_SECRET)?;
    let backend = Arc::new(GatedTestBackend::new(false));
    let harness = ServerTestHarness::start(backend, vec![key_alice, key_charlie, key_bob])?;
    let chat_body = build_chat_body()?;

    // Alice: 2 requests succeed within RPM=2, 3rd returns 429 + Retry-After
    for attempt in 1..=2 {
        let (code, _, body) = send_http_request(
            harness.port,
            "POST",
            "/v1/chat/completions",
            KEY_ALICE_SECRET,
            &[],
            Some(&chat_body),
        )?;
        assert_eq!(code, 200, "Alice request {attempt} should succeed: {body}");
    }

    let (code_rpm, headers_rpm, body_rpm) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_rpm, 429,
        "Alice 3rd request must be rate-limited by RPM=2: {body_rpm}"
    );
    let rpm_retry: u64 = find_header(&headers_rpm, HEADER_RETRY_AFTER)
        .ok_or("RPM 429 response must include Retry-After header")?
        .parse()?;
    assert!(rpm_retry >= 1);
    assert!(body_rpm.contains(ERROR_CODE_TENANT_RATE_LIMIT_EXCEEDED));

    // Charlie: 1st request consumes 7 tokens (6 prompt + 1 completion), exceeding TPM=10 on 2nd request
    let (code_c1, _, body_c1) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_CHARLIE_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_c1, 200,
        "Charlie 1st request should succeed: {body_c1}"
    );

    let (charlie_status, charlie_headers, charlie_body) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_CHARLIE_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(
        charlie_status, 429,
        "Charlie 2nd request must be rate-limited by TPM: {charlie_body}"
    );
    let tpm_retry: u64 = find_header(&charlie_headers, HEADER_RETRY_AFTER)
        .ok_or("TPM 429 response must include Retry-After header")?
        .parse()?;
    assert!(tpm_retry >= 1);

    // Bob remains unaffected while both Alice and Charlie are rate-limited
    let (code_bob, _, body_bob) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_BOB_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(code_bob, 200, "Bob must succeed: {body_bob}");

    Ok(())
}

#[test]
fn test_expert_bytes_thrash_limiter_throttles_only_offender_with_429_retry_after()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let key_alice = NamedApiKey::new(KEY_ALICE_NAME, KEY_ALICE_SECRET)?;
    let key_bob = NamedApiKey::new(KEY_BOB_NAME, KEY_BOB_SECRET)?;
    let backend = Arc::new(GatedTestBackend::new(false));
    let harness = ServerTestHarness::start(backend, vec![key_alice, key_bob])?;

    let thrash_quotas = TenantServerQuotas {
        max_expert_bytes_per_request: Some(1_000),
        max_expert_bytes_per_minute: Some(2_000),
        ..TenantServerQuotas::default()
    };
    let scope_alice = harness
        .server
        .set_key_tenant_quotas(KEY_ALICE_NAME, thrash_quotas.clone())
        .ok_or("Failed to set alice expert bytes quota")?;
    let scope_bob = harness
        .server
        .set_key_tenant_quotas(KEY_BOB_NAME, thrash_quotas)
        .ok_or("Failed to set bob expert bytes quota")?;

    let chat_body = build_chat_body()?;

    // 1. Alice sends a single request exceeding max_expert_bytes_per_request (1500 > 1000) -> 429 + Retry-After
    let (code_req_thrash, headers_req_thrash, body_req_thrash) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[(HEADER_EXPERT_BYTES_READ, "1500")],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_req_thrash, 429,
        "Single request exceeding max_expert_bytes_per_request must return 429: {body_req_thrash}"
    );
    let retry_req: u64 = find_header(&headers_req_thrash, HEADER_RETRY_AFTER)
        .ok_or("Expert thrash 429 must include Retry-After header")?
        .parse()?;
    assert!(retry_req >= 1);
    assert!(
        body_req_thrash.contains(ERROR_CODE_EXPERT_THRASH_THROTTLED),
        "429 body must contain '{ERROR_CODE_EXPERT_THRASH_THROTTLED}': {body_req_thrash}"
    );

    // 2. Alice sends two requests of 900 expert bytes each (1800 <= 2000) -> both 200 OK
    for _ in 0..2 {
        let (code_ok, _, body_ok) = send_http_request(
            harness.port,
            "POST",
            "/v1/chat/completions",
            KEY_ALICE_SECRET,
            &[(HEADER_EXPERT_BYTES_READ, "900")],
            Some(&chat_body),
        )?;
        assert_eq!(code_ok, 200, "Alice 900B request should succeed: {body_ok}");
    }
    assert_eq!(scope_alice.stats().expert_bytes_read, 1_800);

    // 3. Alice sends 3rd request of 400 bytes (projected 2200 > 2000 per-minute cap) -> 429 + Retry-After
    let (code_min_thrash, headers_min_thrash, body_min_thrash) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[(HEADER_EXPERT_BYTES_READ, "400")],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_min_thrash, 429,
        "Cumulative expert bytes exceeding per-minute cap must return 429: {body_min_thrash}"
    );
    let retry_min: u64 = find_header(&headers_min_thrash, HEADER_RETRY_AFTER)
        .ok_or("Per-minute expert thrash 429 must include Retry-After header")?
        .parse()?;
    assert!(retry_min >= 1);
    assert!(body_min_thrash.contains(ERROR_CODE_EXPERT_THRASH_THROTTLED));

    // 4. Also record 300 bytes via server API so Alice's recorded total (2100) is above 2000;
    //    even a 0-header request from Alice is now throttled for the remainder of the minute
    let updated_bytes = harness
        .server
        .record_key_expert_bytes(KEY_ALICE_NAME, 300)
        .ok_or("record_key_expert_bytes failed")?;
    assert_eq!(updated_bytes, 2_100);

    let (code_after_record, _, _) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_ALICE_SECRET,
        &[],
        Some(&chat_body),
    )?;
    assert_eq!(code_after_record, 429);

    // 5. Well-behaved tenant Bob is completely unaffected and serves requests normally
    let (code_bob, headers_bob, body_bob) = send_http_request(
        harness.port,
        "POST",
        "/v1/chat/completions",
        KEY_BOB_SECRET,
        &[(HEADER_EXPERT_BYTES_READ, "500")],
        Some(&chat_body),
    )?;
    assert_eq!(
        code_bob, 200,
        "Bob must not be throttled by Alice's expert-thrash violation: {body_bob}"
    );
    assert_eq!(
        find_header(&headers_bob, HEADER_EXPERT_BYTES_READ),
        Some("500")
    );
    assert_eq!(scope_bob.stats().throttled_requests, 0);
    assert_eq!(scope_bob.stats().expert_bytes_read, 500);
    assert_eq!(scope_alice.stats().throttled_requests, 3);

    Ok(())
}
