// verification-level: V5
//! Integration tests for `LoRA` hot-swap and flight recorder endpoints in flm-serve.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::telemetry::FlightRecorderSnapshot;
use flm_serve::{
    ServeConfig,
    api::lora::{ListLoraResponse, LoadLoraResponse, UnloadLoraResponse},
    router::build_router,
    state::AppState,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

#[tokio::test]
async fn test_lora_and_flight_recorder_endpoints_lifecycle() {
    let lora_dir = tempfile::tempdir().expect("create lora tempdir");
    let backend = Arc::new(MockBackend::new("mock-model"));
    let state = Arc::new(
        AppState::new(backend, ServeConfig::default()).with_lora_dir(lora_dir.path().to_path_buf()),
    );
    let app = build_router(state);

    // 1. Initial lora list is empty
    let req = Request::builder()
        .method("GET")
        .uri("/v1/lora/list")
        .body(Body::empty())
        .expect("build list request");
    let resp = app.clone().oneshot(req).await.expect("oneshot list");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 8192)
        .await
        .expect("read body");
    let list_res: ListLoraResponse = serde_json::from_slice(&bytes).expect("parse list response");
    assert_eq!(list_res.total, 0);
    assert_eq!(list_res.adapters.len(), 0);

    // 2. Load adapter
    let adapter_path = lora_dir.path().join("test_serve_adapter.safetensors");
    {
        let header_json = br#"{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[4,64],"data_offsets":[0,1024]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[64,4],"data_offsets":[1024,2048]}}"#;
        let header_len = (header_json.len() as u64).to_le_bytes();
        let mut bytes = Vec::with_capacity(8 + header_json.len() + 2048);
        bytes.extend_from_slice(&header_len);
        bytes.extend_from_slice(header_json);
        bytes.resize(bytes.len() + 2048, 0u8);
        std::fs::write(&adapter_path, bytes).expect("write test safetensors");
    }

    let load_body = serde_json::json!({
        "name": "adapter_code_expert",
        "path": adapter_path,
        "target_layers": [0, 1, 2]
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/lora/load")
        .header("content-type", "application/json")
        .body(Body::from(load_body.to_string()))
        .expect("build load request");
    let resp = app.clone().oneshot(req).await.expect("oneshot load");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 8192)
        .await
        .expect("read body");
    let load_res: LoadLoraResponse = serde_json::from_slice(&bytes).expect("parse load response");
    assert!(load_res.success);
    assert_eq!(load_res.adapter.name, "adapter_code_expert");
    assert_eq!(load_res.adapter.target_layers, vec![0, 1, 2]);

    // 3. List contains 1 adapter
    let req = Request::builder()
        .method("GET")
        .uri("/v1/lora/list")
        .body(Body::empty())
        .expect("build list request");
    let resp = app.clone().oneshot(req).await.expect("oneshot list");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 8192)
        .await
        .expect("read body");
    let list_res: ListLoraResponse = serde_json::from_slice(&bytes).expect("parse list response");
    assert_eq!(list_res.total, 1);
    assert_eq!(list_res.adapters[0].name, "adapter_code_expert");

    // 4. Inspect flight recorder
    let req = Request::builder()
        .method("GET")
        .uri("/v1/telemetry/flight_recorder")
        .body(Body::empty())
        .expect("build flight recorder request");
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot flight recorder");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 16384)
        .await
        .expect("read body");
    let snap: FlightRecorderSnapshot =
        serde_json::from_slice(&bytes).expect("parse flight recorder snapshot");
    assert_eq!(snap.events.len(), 1);

    // 5. Unload adapter
    let unload_body = serde_json::json!({
        "name": "adapter_code_expert"
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/lora/unload")
        .header("content-type", "application/json")
        .body(Body::from(unload_body.to_string()))
        .expect("build unload request");
    let resp = app.clone().oneshot(req).await.expect("oneshot unload");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 8192)
        .await
        .expect("read body");
    let unload_res: UnloadLoraResponse =
        serde_json::from_slice(&bytes).expect("parse unload response");
    assert!(unload_res.success);
    assert_eq!(unload_res.name, "adapter_code_expert");

    // 6. List is empty again
    let req = Request::builder()
        .method("GET")
        .uri("/v1/lora/list")
        .body(Body::empty())
        .expect("build list request");
    let resp = app.clone().oneshot(req).await.expect("oneshot list");
    let bytes = axum::body::to_bytes(resp.into_body(), 8192)
        .await
        .expect("read body");
    let list_res: ListLoraResponse = serde_json::from_slice(&bytes).expect("parse list response");
    assert_eq!(list_res.total, 0);

    // 7. Unload unknown adapter returns 404
    let unload_unknown = serde_json::json!({
        "name": "does_not_exist"
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/lora/unload")
        .header("content-type", "application/json")
        .body(Body::from(unload_unknown.to_string()))
        .expect("build unload unknown request");
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot unload unknown");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // 8. Flight recorder has 2 events (load + unload)
    let req = Request::builder()
        .method("GET")
        .uri("/v1/telemetry/flight_recorder")
        .body(Body::empty())
        .expect("build flight recorder request");
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot flight recorder");
    let bytes = axum::body::to_bytes(resp.into_body(), 16384)
        .await
        .expect("read body");
    let snap: FlightRecorderSnapshot =
        serde_json::from_slice(&bytes).expect("parse flight recorder snapshot");
    assert_eq!(snap.events.len(), 2);

    // 9. Clear flight recorder via DELETE
    let req = Request::builder()
        .method("DELETE")
        .uri("/v1/telemetry/flight_recorder")
        .body(Body::empty())
        .expect("build clear request");
    let resp = app.clone().oneshot(req).await.expect("oneshot clear");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);

    // 10. Flight recorder snapshot is now empty
    let req = Request::builder()
        .method("GET")
        .uri("/v1/telemetry/flight_recorder")
        .body(Body::empty())
        .expect("build flight recorder request");
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot flight recorder");
    let bytes = axum::body::to_bytes(resp.into_body(), 16384)
        .await
        .expect("read body");
    let snap: FlightRecorderSnapshot =
        serde_json::from_slice(&bytes).expect("parse flight recorder snapshot");
    assert_eq!(snap.events.len(), 0);
}
