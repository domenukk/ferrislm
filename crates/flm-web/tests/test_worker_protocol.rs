// verification-level: V5
//! Integration tests for Worker protocol serialization and dispatch in flm-web.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};
use flm_web::{WebGpuCapabilityStatus, WorkerHost, WorkerRequest, WorkerResponse};

fn create_test_message(id: &str, text: &str) -> Message {
    Message {
        id: MessageId(id.to_owned()),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }
}

#[test]
fn test_worker_request_response_serde_roundtrip() {
    let req = WorkerRequest::Generate {
        request_id: 42,
        messages: vec![create_test_message("msg-42", "Hello Flm")],
        temperature: 0.7,
        top_p: 0.9,
        top_k: Some(40),
        max_tokens: Some(128),
        seed: Some(1337),
        session_id: None,
        enable_thinking: Some(true),
        reasoning_budget: Some(256),
        client_handles_tool_calls: false,
    };

    let serialized = serde_json::to_string(&req).expect("serialize WorkerRequest");
    let deserialized: WorkerRequest =
        serde_json::from_str(&serialized).expect("deserialize WorkerRequest");
    assert_eq!(req, deserialized);

    let resp = WorkerResponse::TokenChunk {
        request_id: 42,
        text: "Hi there!".to_owned(),
        is_reasoning: false,
    };
    let serialized_resp = serde_json::to_string(&resp).expect("serialize WorkerResponse");
    let deserialized_resp: WorkerResponse =
        serde_json::from_str(&serialized_resp).expect("deserialize WorkerResponse");
    assert_eq!(resp, deserialized_resp);
    assert_eq!(resp.request_id(), Some(42));

    let probe_resp = WorkerResponse::ProbeResult(WebGpuCapabilityStatus::Supported);
    assert_eq!(probe_resp.request_id(), None);
}

#[test]
fn test_worker_request_download_hf_model_token_redaction() {
    let secret = "hf_super_secret_token_123456789";
    let req = WorkerRequest::DownloadHfModel {
        request_id: 100,
        repo_id: "private-org/secret-model".to_owned(),
        revision: Some("main".to_owned()),
        hf_token: Some(secret.to_owned()),
        base_url: None,
    };

    let debug_str = format!("{req:?}");
    assert!(
        debug_str.contains("HubToken(***)"),
        "WorkerRequest Debug output must contain HubToken(***)"
    );
    assert!(
        !debug_str.contains(secret),
        "WorkerRequest Debug output must NOT leak raw secret token"
    );
}

#[tokio::test]
async fn test_worker_host_generate_uninitialized_fails() {
    let mut host = WorkerHost::new();
    let mut uninit_responses = Vec::new();
    let res = host
        .handle_request(
            WorkerRequest::Generate {
                request_id: 1,
                messages: vec![create_test_message("msg-1", "test")],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                max_tokens: None,
                seed: None,
                session_id: None,
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            |r| uninit_responses.push(r),
        )
        .await;
    assert!(res.is_err());
    assert_eq!(uninit_responses.len(), 1);
    assert!(matches!(
        uninit_responses.first(),
        Some(WorkerResponse::Error { request_id: 1, .. })
    ));
}

#[tokio::test]
async fn test_worker_host_initialize_without_verified_dir_fails() {
    let mut host = WorkerHost::new();
    let mut init_responses = Vec::new();
    let init_res = host
        .handle_request(
            WorkerRequest::Initialize {
                model_name: "flm-tiny".to_owned(),
                max_context_length: Some(4096),
            },
            |r| init_responses.push(r),
        )
        .await;
    assert!(init_res.is_err());
    assert_eq!(init_responses.len(), 1);
    assert!(matches!(
        init_responses.first(),
        Some(WorkerResponse::InitResult {
            success: false,
            error: Some(err_msg),
        }) if err_msg.contains("VERIFY_FAILED")
    ));

    let mut gen_responses = Vec::new();
    let gen_res = host
        .handle_request(
            WorkerRequest::Generate {
                request_id: 2,
                messages: vec![create_test_message("msg-2", "streaming SSD experts")],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                max_tokens: None,
                seed: None,
                session_id: None,
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            |r| gen_responses.push(r),
        )
        .await;
    assert!(gen_res.is_err());
    assert_eq!(gen_responses.len(), 1);
    assert!(matches!(
        gen_responses.first(),
        Some(WorkerResponse::Error { request_id: 2, .. })
    ));
}

#[tokio::test]
async fn test_worker_host_probe() {
    let mut host = WorkerHost::new();
    let mut probe_responses = Vec::new();
    let probe_res = host
        .handle_request(WorkerRequest::Probe, |r| probe_responses.push(r))
        .await;
    assert!(probe_res.is_ok());
    assert_eq!(probe_responses.len(), 1);
    assert!(matches!(
        probe_responses.first(),
        Some(WorkerResponse::ProbeResult(_))
    ));
}
