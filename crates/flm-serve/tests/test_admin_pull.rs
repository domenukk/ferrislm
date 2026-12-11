// verification-level: V5
//! Tests for the `/v1/models/pull` route: it stays registered but always refuses with a
//! typed 501 (`L84.E.2`), and the bearer-auth layer still runs in front of it.
#![cfg(test)]
use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_serve::{config::ServeConfig, router::build_router, state::AppState};
use tower::ServiceExt;

fn make_mock_state(api_key: Option<String>) -> Arc<AppState> {
    let config = ServeConfig {
        api_key,
        ..Default::default()
    };

    let backend = Arc::new(flm_testkit::MockBackend::new("empty"));

    Arc::new(AppState::new(backend, config))
}

#[tokio::test]
async fn test_admin_pull_auth_required() {
    let state = make_mock_state(None);
    let app = build_router(state);

    // Without an API key the route is reachable and refuses with the typed 501.
    let req = Request::builder()
        .method("POST")
        .uri("/v1/models/pull")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"name": "edge0-8b"}"#))
        .unwrap();

    let response = app.clone().oneshot(req).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);

    // With API key, unauthenticated request should be Unauthorized
    let state_auth = make_mock_state(Some("secret".to_owned()));
    let app_auth = build_router(state_auth);

    let req_unauth = Request::builder()
        .method("POST")
        .uri("/v1/models/pull")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"name": "test-repo"}"#))
        .unwrap();
    let response_unauth = app_auth.clone().oneshot(req_unauth).await.unwrap();
    assert_eq!(response_unauth.status(), StatusCode::UNAUTHORIZED);

    // With API key, an authenticated request passes the auth layer and reaches the refusal.
    let req_auth = Request::builder()
        .method("POST")
        .uri("/v1/models/pull")
        .header("content-type", "application/json")
        .header("Authorization", "Bearer secret")
        .body(Body::from(r#"{"name": "edge0-8b"}"#))
        .unwrap();
    let response_auth = app_auth.clone().oneshot(req_auth).await.unwrap();
    assert_eq!(response_auth.status(), StatusCode::NOT_IMPLEMENTED);
}
