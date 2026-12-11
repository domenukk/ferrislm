// verification-level: V5
//! Acceptance test suite for `L104.A.2`:
//! - `FailoverPolicy` (`StrictRemote` vs `FallbackToLocalOnQuotaOrOffline`) in `BackendRouter`
//! - Automatic seamless failover to local `MockBackend` when primary `RemoteHttpBackend` returns
//!   `HTTP 402`, `429 (insufficient_quota)`, or times out (`Offline`), recording
//!   `RemoteConnectionState::FellBackToLocal { reason }`.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::{
    Router, body::Body, extract::State, http::StatusCode, response::Response, routing::post,
};
use flm_agent::{GenerateRequest, InferenceBackend, Message, TokenEvent};
use flm_chat::backend::{
    BackendRouter, BackendTarget, FailoverPolicy, MockBackend, RemoteConnectionState,
    RemoteHttpBackend, ReqwestTransport, RetryPolicy,
};

#[derive(Clone)]
struct FailoverServerState {
    status: StatusCode,
    body: &'static str,
    calls: Arc<AtomicUsize>,
}

async fn failover_handler(State(st): State<FailoverServerState>) -> Response {
    st.calls.fetch_add(1, Ordering::SeqCst);
    let mut resp = Response::new(Body::from(st.body));
    *resp.status_mut() = st.status;
    resp
}

async fn spawn_status_server(
    status: StatusCode,
    body: &'static str,
) -> std::io::Result<(String, Arc<AtomicUsize>)> {
    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/v1/chat/completions", post(failover_handler))
        .with_state(FailoverServerState {
            status,
            body,
            calls: Arc::clone(&calls),
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if axum::serve(listener, app).await.is_err() {
            tracing::trace!("failover server exited");
        }
    });
    Ok((format!("http://{addr}/v1/chat/completions"), calls))
}

async fn collect_handle_text(mut handle: Box<dyn flm_agent::GenerationHandle>) -> String {
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(c) = ev {
            out.push_str(&c);
        }
    }
    out
}

#[tokio::test]
async fn test_hybrid_quota_and_offline_failover_to_local_mock_backend() {
    // 1. Primary remote returns HTTP 402 Payment Required -> automatic failover to local MockBackend
    let (url_402, calls_402) = spawn_status_server(
        StatusCode::PAYMENT_REQUIRED,
        r#"{"error":{"message":"Billing hard limit reached","code":"billing_hard_limit_reached"}}"#,
    )
    .await
    .expect("spawn 402 server");

    let local_mock = Arc::new(MockBackend::new(
        vec![
            "Local on-device response after 402!".to_owned(),
            "Local on-device response after 429 quota!".to_owned(),
            "Local on-device response after offline timeout!".to_owned(),
        ],
        8192,
    ));
    let remote_402 = Arc::new(RemoteHttpBackend::new(
        url_402,
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    ));

    let router = BackendRouter::new(local_mock.clone())
        .with_failover_policy(FailoverPolicy::FallbackToLocalOnQuotaOrOffline)
        .with_remote_subagent_backend(Arc::clone(&remote_402));
    router
        .switch_backend(BackendTarget::Remote(remote_402.clone()))
        .expect("switch to remote_402");

    let req = GenerateRequest {
        messages: vec![Message::user("Run turn with fallback")],
        ..GenerateRequest::default()
    };
    let handle1 = router
        .generate(req.clone())
        .await
        .expect("must fall back to local MockBackend on HTTP 402");
    let text1 = collect_handle_text(handle1).await;
    assert_eq!(text1, "Local on-device response after 402!");
    assert_eq!(calls_402.load(Ordering::SeqCst), 1);
    assert!(router.connection_state().is_fell_back_to_local());
    assert!(remote_402.connection_state().is_fell_back_or_quota_check());
    assert!(
        router.quota_exhausted_models().contains("gpt-4o"),
        "BackendRouter must record quota-exhausted remote model ID after HTTP 402"
    );

    // 2. Primary remote returns HTTP 429 (insufficient_quota) -> automatic failover in 0 retries
    let (url_429, calls_429) = spawn_status_server(
        StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":{"message":"Insufficient quota","code":"insufficient_quota"}}"#,
    )
    .await
    .expect("spawn 429 server");
    let remote_429 = Arc::new(RemoteHttpBackend::new(
        url_429,
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    ));
    router
        .switch_backend(BackendTarget::Remote(remote_429))
        .expect("switch to remote_429");

    let handle2 = router
        .generate(req.clone())
        .await
        .expect("must fall back to local MockBackend on 429 insufficient_quota");
    let text2 = collect_handle_text(handle2).await;
    assert_eq!(text2, "Local on-device response after 429 quota!");
    assert_eq!(calls_429.load(Ordering::SeqCst), 1);
    assert!(matches!(
        router.connection_state(),
        RemoteConnectionState::FellBackToLocal { .. }
    ));

    // 3. Primary remote is unreachable / times out -> automatic failover to local MockBackend
    let remote_offline = Arc::new(
        RemoteHttpBackend::new(
            "http://127.0.0.1:9/v1/chat/completions",
            "gpt-4o",
            Arc::new(ReqwestTransport::new()),
        )
        .with_retry_policy(RetryPolicy {
            base_delay_ms: 5,
            max_single_delay_ms: 10,
            max_retry_duration_ms: 25,
            max_attempts: 2,
            stream_chunk_idle_timeout_ms: 50,
        }),
    );
    router
        .switch_backend(BackendTarget::Remote(remote_offline.clone()))
        .expect("switch to remote_offline");

    let handle3 = router
        .generate(req.clone())
        .await
        .expect("must fall back to local MockBackend when remote is offline");
    let text3 = collect_handle_text(handle3).await;
    assert_eq!(text3, "Local on-device response after offline timeout!");
    assert!(router.connection_state().is_fell_back_to_local());

    // 4. StrictRemote policy must NOT fall back and must return Err
    router.set_failover_policy(FailoverPolicy::StrictRemote);
    let strict_res = router.generate(req).await;
    assert!(strict_res.is_err());
}

trait ConnectionStateTestExt {
    fn is_fell_back_or_quota_check(&self) -> bool;
}

impl ConnectionStateTestExt for RemoteConnectionState {
    fn is_fell_back_or_quota_check(&self) -> bool {
        self.is_fell_back_to_local() || self.is_quota_exhausted()
    }
}
