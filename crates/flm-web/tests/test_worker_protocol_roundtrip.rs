// verification-level: V5
//! Round-trip conformance test across all `WorkerRequest` and `WorkerResponse` variants (`L67.6.2`).
//!
//! Asserts that:
//! 1. Every `WorkerRequest` and `WorkerResponse` variant serializes with `snake_case` `"type"` tags
//!    matching the generated Dart worker protocol (`app/lib/src/core/services/worker_protocol_generated.dart`).
//! 2. Canonical Dart-emitted JSON payloads deserialize into exact `WorkerRequest` / `WorkerResponse` structs
//!    and round-trip back to identical JSON values.
//! 3. Legacy `PascalCase` `"type"` tags (`"Initialize"`, `"DownloadHfModel"`, `"InitResult"`, `"TokenChunk"`)
//!    are rejected by `serde_json`.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};
use flm_web::{
    DownloadProgress, OpfsCachedModelEntry, WebGpuCapabilityStatus, WorkerRequest, WorkerResponse,
    WorkerToolCallItem,
};
use serde_json::Value;

fn sample_user_message() -> Message {
    Message {
        id: MessageId("msg_42".to_owned()),
        role: Role::User,
        content: vec![ContentPart::Text("Explain MoE routing".to_owned())],
        meta: MessageMeta::default(),
    }
}

#[test]
fn test_all_worker_request_variants_roundtrip_and_match_dart_canonical_json() {
    let cases: Vec<(WorkerRequest, &str, &str)> = vec![
        (
            WorkerRequest::Initialize {
                model_name: "edge0-8b".to_owned(),
                max_context_length: Some(4096),
            },
            "initialize",
            r#"{"type":"initialize","model_name":"edge0-8b","max_context_length":4096}"#,
        ),
        (
            WorkerRequest::Generate {
                request_id: 42,
                messages: vec![sample_user_message()],
                temperature: 0.7,
                top_p: 0.9,
                top_k: None,
                max_tokens: Some(256),
                seed: None,
                session_id: None,
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            "generate",
            r#"{"type":"generate","request_id":42,"messages":[{"id":"msg_42","role":"User","content":[{"Text":"Explain MoE routing"}],"meta":{"token_count":null,"model":null,"created_at":null,"stats":null,"parent":null}}],"temperature":0.7,"top_p":0.9,"max_tokens":256}"#,
        ),
        (
            WorkerRequest::Generate {
                request_id: 43,
                messages: vec![sample_user_message()],
                temperature: 0.7,
                top_p: 0.9,
                top_k: None,
                max_tokens: Some(256),
                seed: None,
                session_id: Some("conv_tab_7".to_owned()),
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            "generate",
            r#"{"type":"generate","request_id":43,"messages":[{"id":"msg_42","role":"User","content":[{"Text":"Explain MoE routing"}],"meta":{"token_count":null,"model":null,"created_at":null,"stats":null,"parent":null}}],"temperature":0.7,"top_p":0.9,"max_tokens":256,"session_id":"conv_tab_7"}"#,
        ),
        (
            WorkerRequest::Generate {
                request_id: 44,
                messages: vec![sample_user_message()],
                temperature: 0.6,
                top_p: 0.85,
                top_k: Some(32),
                max_tokens: Some(512),
                seed: Some(9001),
                session_id: Some("conv_tab_8".to_owned()),
                enable_thinking: Some(true),
                reasoning_budget: Some(256),
                client_handles_tool_calls: true,
            },
            "generate",
            r#"{"type":"generate","request_id":44,"messages":[{"id":"msg_42","role":"User","content":[{"Text":"Explain MoE routing"}],"meta":{"token_count":null,"model":null,"created_at":null,"stats":null,"parent":null}}],"temperature":0.6,"top_p":0.85,"top_k":32,"max_tokens":512,"seed":9001,"session_id":"conv_tab_8","enable_thinking":true,"reasoning_budget":256,"client_handles_tool_calls":true}"#,
        ),
        (
            WorkerRequest::Abort { request_id: 42 },
            "abort",
            r#"{"type":"abort","request_id":42}"#,
        ),
        (WorkerRequest::Probe, "probe", r#"{"type":"probe"}"#),
        (
            WorkerRequest::DownloadHfModel {
                request_id: 7,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
                revision: Some("main".to_owned()),
                hf_token: Some("hf_secret".to_owned()),
                base_url: None,
            },
            "download_hf_model",
            r#"{"type":"download_hf_model","request_id":7,"repo_id":"Edge0-AI/edge0-8b","revision":"main","hf_token":"hf_secret","base_url":null}"#,
        ),
        (
            WorkerRequest::ListCachedOpfsModels { request_id: 8 },
            "list_cached_opfs_models",
            r#"{"type":"list_cached_opfs_models","request_id":8}"#,
        ),
        (
            WorkerRequest::DeleteOpfsModel {
                request_id: 9,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
            },
            "delete_opfs_model",
            r#"{"type":"delete_opfs_model","request_id":9,"repo_id":"Edge0-AI/edge0-8b"}"#,
        ),
    ];

    for (variant, expected_tag, dart_json) in cases {
        let rust_serialized =
            serde_json::to_string(&variant).expect("serialize WorkerRequest variant");
        let rust_val: Value =
            serde_json::from_str(&rust_serialized).expect("parse rust_serialized JSON");
        assert_eq!(
            rust_val.get("type").and_then(Value::as_str),
            Some(expected_tag)
        );

        let from_dart: WorkerRequest =
            serde_json::from_str(dart_json).expect("deserialize Dart canonical JSON in Rust");
        assert_eq!(from_dart, variant);
    }
}

#[test]
fn test_all_worker_response_variants_roundtrip_and_match_dart_canonical_json() {
    let cases: Vec<(WorkerResponse, &str, &str)> = vec![
        (
            WorkerResponse::InitResult {
                success: true,
                error: None,
            },
            "init_result",
            r#"{"type":"init_result","success":true,"error":null}"#,
        ),
        (
            WorkerResponse::TokenChunk {
                request_id: 42,
                text: "ferrisLM ".to_owned(),
                is_reasoning: false,
            },
            "token_chunk",
            r#"{"type":"token_chunk","request_id":42,"text":"ferrisLM ","is_reasoning":false}"#,
        ),
        (
            WorkerResponse::ToolCalls {
                request_id: 42,
                calls: vec![WorkerToolCallItem {
                    id: "call_1".to_owned(),
                    name: "web_search".to_owned(),
                    arguments_json: r#"{"query":"ferrisLM"}"#.to_owned(),
                }],
            },
            "tool_calls",
            r#"{"type":"tool_calls","request_id":42,"calls":[{"id":"call_1","name":"web_search","arguments_json":"{\"query\":\"ferrisLM\"}"}]}"#,
        ),
        (
            WorkerResponse::Finish {
                request_id: 42,
                reason: "stop".to_owned(),
            },
            "finish",
            r#"{"type":"finish","request_id":42,"reason":"stop"}"#,
        ),
        (
            WorkerResponse::Error {
                request_id: 42,
                error: "OOM".to_owned(),
            },
            "error",
            r#"{"type":"error","request_id":42,"error":"OOM"}"#,
        ),
        (
            WorkerResponse::ProbeResult(WebGpuCapabilityStatus::QuotaRefused {
                required_bytes: 4_972_000_000,
                available_bytes: 2_000_000_000,
            }),
            "probe_result",
            r#"{"type":"probe_result","status":"quota_refused","required_bytes":4972000000,"available_bytes":2000000000}"#,
        ),
        (
            WorkerResponse::DownloadProgress {
                request_id: 7,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
                progress: DownloadProgress::Downloading {
                    done_bytes: 1024,
                    total_bytes: 2048,
                    bytes_per_s: 512.0,
                    eta_secs: Some(2),
                },
            },
            "download_progress",
            r#"{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Downloading":{"done_bytes":1024,"total_bytes":2048,"bytes_per_s":512.0,"eta_secs":2}}}"#,
        ),
        (
            WorkerResponse::DownloadProgress {
                request_id: 7,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
                progress: DownloadProgress::Verifying {
                    bytes_done: 2048,
                    bytes_total: 2048,
                },
            },
            "download_progress",
            r#"{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Verifying":{"bytes_done":2048,"bytes_total":2048}}}"#,
        ),
        (
            WorkerResponse::DownloadProgress {
                request_id: 7,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
                progress: DownloadProgress::Ready {
                    path: "opfs://models/Edge0-AI/edge0-8b".to_owned(),
                    bytes_on_disk: 2048,
                },
            },
            "download_progress",
            r#"{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Ready":{"path":"opfs://models/Edge0-AI/edge0-8b","bytes_on_disk":2048}}}"#,
        ),
        (
            WorkerResponse::CachedModelsList {
                request_id: 8,
                models: vec![OpfsCachedModelEntry {
                    repo_id: "Edge0-AI/edge0-8b".to_owned(),
                    total_bytes: 4_972_000_000,
                    verified_files: 4,
                }],
            },
            "cached_models_list",
            r#"{"type":"cached_models_list","request_id":8,"models":[{"repo_id":"Edge0-AI/edge0-8b","total_bytes":4972000000,"verified_files":4}]}"#,
        ),
        (
            WorkerResponse::ModelDeleted {
                request_id: 9,
                repo_id: "Edge0-AI/edge0-8b".to_owned(),
            },
            "model_deleted",
            r#"{"type":"model_deleted","request_id":9,"repo_id":"Edge0-AI/edge0-8b"}"#,
        ),
    ];

    for (variant, expected_tag, dart_json) in cases {
        let rust_serialized =
            serde_json::to_string(&variant).expect("serialize WorkerResponse variant");
        let rust_val: Value =
            serde_json::from_str(&rust_serialized).expect("parse rust_serialized JSON");
        assert_eq!(
            rust_val.get("type").and_then(Value::as_str),
            Some(expected_tag)
        );

        let from_dart: WorkerResponse =
            serde_json::from_str(dart_json).expect("deserialize Dart canonical JSON in Rust");
        assert_eq!(from_dart, variant);
    }
}

#[test]
fn test_pascal_case_tags_are_rejected_by_worker_protocol() {
    let legacy_requests = [
        r#"{"type":"Initialize","model_name":"edge0-8b"}"#,
        r#"{"type":"DownloadHfModel","request_id":1,"repo_id":"Edge0-AI/edge0-8b"}"#,
        r#"{"type":"Generate","request_id":1,"messages":[],"temperature":0.7,"top_p":0.9}"#,
    ];
    for payload in legacy_requests {
        let res = serde_json::from_str::<WorkerRequest>(payload);
        assert!(
            res.is_err(),
            "Expected PascalCase WorkerRequest payload to be rejected: {payload}"
        );
    }

    let legacy_responses = [
        r#"{"type":"InitResult","success":true,"error":null}"#,
        r#"{"type":"TokenChunk","request_id":1,"text":"hi","is_reasoning":false}"#,
    ];
    for payload in legacy_responses {
        let res = serde_json::from_str::<WorkerResponse>(payload);
        assert!(
            res.is_err(),
            "Expected PascalCase WorkerResponse payload to be rejected: {payload}"
        );
    }
}

#[test]
fn test_worker_rpc_generate_accepts_optional_top_k_and_seed() {
    let without_extras =
        r#"{"type":"generate","request_id":10,"messages":[],"temperature":0.7,"top_p":0.9}"#;
    let parsed_default = flm_web::parse_worker_rpc_request(without_extras)
        .expect("parse legacy generate payload without top_k/seed")
        .into_dispatch();
    assert!(matches!(
        parsed_default,
        flm_web::WorkerRpcDispatch::Worker(WorkerRequest::Generate {
            request_id: 10,
            top_k: None,
            seed: None,
            client_handles_tool_calls: false,
            ..
        })
    ));

    let with_extras = r#"{"type":"generate","request_id":11,"messages":[],"temperature":0.5,"top_p":0.8,"top_k":48,"max_tokens":128,"seed":777,"client_handles_tool_calls":true}"#;
    let parsed_custom = flm_web::parse_worker_rpc_request(with_extras)
        .expect("parse generate payload with top_k and seed")
        .into_dispatch();
    assert!(matches!(
        parsed_custom,
        flm_web::WorkerRpcDispatch::Worker(WorkerRequest::Generate {
            request_id: 11,
            top_k: Some(48),
            max_tokens: Some(128),
            seed: Some(777),
            client_handles_tool_calls: true,
            ..
        })
    ));

    let tool_calls_resp = WorkerResponse::ToolCalls {
        request_id: 55,
        calls: vec![WorkerToolCallItem {
            id: "call_55".to_owned(),
            name: "read_file".to_owned(),
            arguments_json: r#"{"path":"README.md"}"#.to_owned(),
        }],
    };
    assert_eq!(tool_calls_resp.request_id(), Some(55));
}
