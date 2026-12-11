//! Out-of-band asynchronous Web Worker RPC dispatchers that execute without mutably borrowing
//! [`crate::BrowserWorkerRuntime`] (`chat_store_*` OPFS persistence and stateless Hugging Face Hub
//! model discovery).

use serde::Deserialize;

use crate::{
    chat_store::{WebControlRequest, WebControlResponse},
    error::WebError,
    protocol::WorkerRequest,
    rpc::{WorkerRpcDispatch, parse_worker_rpc_request},
};

/// `request_id` carried by error envelopes when a request payload has no explicit `request_id`;
/// mirrors the JS worker's diagnostic sentinel (`WebWorkerTransportException.diagnosticRequestId`).
pub(crate) const DIRECT_EXPORT_REQUEST_ID: u64 = 0;

const OOB_SERIALIZE_RESPONSE_ERROR_PREFIX: &str = "Failed to serialize WebControlResponse JSON";

/// Minimal strongly-typed envelope used to recover `request_id` when full RPC deserialization
/// fails on an otherwise valid JSON object.
#[derive(Deserialize)]
struct RequestIdEnvelope {
    #[serde(default)]
    request_id: Option<u64>,
}

fn extract_request_id_or_default(request_json: &str) -> u64 {
    match serde_json::from_str::<RequestIdEnvelope>(request_json) {
        Ok(envelope) => match envelope.request_id {
            Some(id) => id,
            None => DIRECT_EXPORT_REQUEST_ID,
        },
        Err(err) => {
            tracing::debug!(
                error = %err,
                "Unable to recover request_id from malformed OOB RPC payload"
            );
            DIRECT_EXPORT_REQUEST_ID
        }
    }
}

fn dispatch_request_id(dispatch: &WorkerRpcDispatch) -> u64 {
    match dispatch {
        WorkerRpcDispatch::Control(control_req) => match control_req.request_id() {
            Some(id) => id,
            None => DIRECT_EXPORT_REQUEST_ID,
        },
        WorkerRpcDispatch::Worker(worker_req) => match worker_req {
            WorkerRequest::Generate { request_id, .. }
            | WorkerRequest::Abort { request_id }
            | WorkerRequest::DownloadHfModel { request_id, .. }
            | WorkerRequest::ListCachedOpfsModels { request_id }
            | WorkerRequest::DeleteOpfsModel { request_id, .. }
            | WorkerRequest::RenderMarkdown { request_id, .. }
            | WorkerRequest::RenderHighlightedCode { request_id, .. }
            | WorkerRequest::ConfigSnapshot { request_id }
            | WorkerRequest::ConfigApplyKeyValues { request_id, .. }
            | WorkerRequest::BenchKvCache { request_id, .. } => *request_id,
            WorkerRequest::Initialize { .. } | WorkerRequest::Probe => DIRECT_EXPORT_REQUEST_ID,
        },
        WorkerRpcDispatch::AppSsot(_) | WorkerRpcDispatch::SandboxedTerminal => {
            DIRECT_EXPORT_REQUEST_ID
        }
    }
}

/// Target-neutral single-pass `chat_store_*` RPC dispatcher backed by [`crate::OpfsChatStore`] (`L181.C`).
///
/// # Errors
/// Returns `(request_id, WebError)` if deserialization fails, the request is not a `chat_store_*`
/// operation, or OPFS persistence fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn dispatch_chat_store_rpc_json(request_json: &str) -> Result<String, (u64, WebError)> {
    let parsed = parse_worker_rpc_request(request_json)
        .map_err(|err| (extract_request_id_or_default(request_json), err))?;
    match parsed.into_dispatch() {
        WorkerRpcDispatch::Control(control_req) if control_req.is_chat_store_op() => {
            let req_id = match control_req.request_id() {
                Some(val) => val,
                None => DIRECT_EXPORT_REQUEST_ID,
            };
            let resp = crate::chat_store::dispatch_shared_chat_store_request(*control_req)
                .await
                .map_err(|err| (req_id, err))?;
            serde_json::to_string(&resp).map_err(|err| {
                (
                    req_id,
                    WebError::Worker(format!("{OOB_SERIALIZE_RESPONSE_ERROR_PREFIX}: {err}")),
                )
            })
        }
        other => Err((
            dispatch_request_id(&other),
            WebError::Worker(format!(
                "Expected chat_store_* RPC request, got non-chat-store payload: {other:?}"
            )),
        )),
    }
}

/// Target-neutral stateless Hugging Face Hub search RPC dispatcher (`search_hub_models`).
///
/// Executes pure browser `fetch` discovery without borrowing [`crate::BrowserWorkerRuntime`],
/// WebGPU, or OPFS so Hub browsing never blocks behind active downloads, initialization, or
/// generation turns.
///
/// # Errors
/// Returns `(request_id, WebError)` preserving the request's `request_id` if deserialization fails,
/// the payload is not a `search_hub_models` request, Hub search fails, or JSON encoding fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn dispatch_hub_search_rpc_json(request_json: &str) -> Result<String, (u64, WebError)> {
    let parsed = parse_worker_rpc_request(request_json)
        .map_err(|err| (extract_request_id_or_default(request_json), err))?;
    match parsed.into_dispatch() {
        WorkerRpcDispatch::Control(control_req) => match *control_req {
            WebControlRequest::SearchHubModels { request_id, params } => {
                let models = super::worker_hub_search::execute_web_hub_search(params)
                    .await
                    .map_err(|err| (request_id, err))?;
                let resp = WebControlResponse::HubModelsList { request_id, models };
                serde_json::to_string(&resp).map_err(|err| {
                    (
                        request_id,
                        WebError::Worker(format!("{OOB_SERIALIZE_RESPONSE_ERROR_PREFIX}: {err}")),
                    )
                })
            }
            other_control => {
                let req_id = match other_control.request_id() {
                    Some(id) => id,
                    None => DIRECT_EXPORT_REQUEST_ID,
                };
                Err((
                    req_id,
                    WebError::Worker(format!(
                        "Expected search_hub_models RPC request, got non-hub-search control payload: {other_control:?}"
                    )),
                ))
            }
        },
        other => Err((
            dispatch_request_id(&other),
            WebError::Worker(format!(
                "Expected search_hub_models RPC request, got non-hub-search payload: {other:?}"
            )),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DIRECT_EXPORT_REQUEST_ID, dispatch_chat_store_rpc_json, dispatch_hub_search_rpc_json,
    };
    use crate::{
        WorkerResponse, error::WebError, flm_chat_store_dispatch_json, flm_hub_search_dispatch_json,
    };

    #[tokio::test]
    async fn test_dispatch_hub_search_rpc_json_rejects_non_search_and_preserves_request_id() {
        // 1. Non-search Control payload preserves its explicit request_id.
        let (ctrl_req_id, ctrl_err) =
            dispatch_hub_search_rpc_json(r#"{"type":"chat_store_list","request_id":77}"#)
                .await
                .expect_err("chat_store_list must be rejected by hub search dispatcher");
        assert_eq!(ctrl_req_id, 77);
        assert!(
            matches!(ctrl_err, WebError::Worker(ref msg) if msg.contains("search_hub_models")),
            "unexpected error: {ctrl_err:?}"
        );

        // 2. Non-search Worker payload with request_id preserves its explicit request_id.
        let (worker_req_id, worker_err) =
            dispatch_hub_search_rpc_json(r#"{"type":"list_cached_opfs_models","request_id":88}"#)
                .await
                .expect_err("list_cached_opfs_models must be rejected by hub search dispatcher");
        assert_eq!(worker_req_id, 88);
        assert!(
            matches!(worker_err, WebError::Worker(ref msg) if msg.contains("search_hub_models")),
            "unexpected error: {worker_err:?}"
        );

        // 3. Non-search payload without request_id falls back to diagnostic request_id 0.
        let (probe_req_id, probe_err) = dispatch_hub_search_rpc_json(r#"{"type":"probe"}"#)
            .await
            .expect_err("probe must be rejected by hub search dispatcher");
        assert_eq!(probe_req_id, DIRECT_EXPORT_REQUEST_ID);
        assert!(
            matches!(probe_err, WebError::Worker(ref msg) if msg.contains("search_hub_models")),
            "unexpected error: {probe_err:?}"
        );

        // 4. Malformed JSON fails with diagnostic request_id 0.
        let (parse_req_id, parse_err) = dispatch_hub_search_rpc_json(r#"{"not_valid_json"#)
            .await
            .expect_err("malformed JSON must fail");
        assert_eq!(parse_req_id, DIRECT_EXPORT_REQUEST_ID);
        assert!(matches!(parse_err, WebError::Worker(_)));

        // 5. Valid search_hub_models payload (both `type` and `control_op`) failing filter
        //    validation inside `execute_web_hub_search` preserves the exact request_id.
        let (filter_req_id, filter_err) = dispatch_hub_search_rpc_json(
            r#"{"type":"search_hub_models","request_id":99,"size_bucket":"not_a_valid_bucket"}"#,
        )
        .await
        .expect_err("invalid size_bucket must fail hub search");
        assert_eq!(filter_req_id, 99);
        assert!(
            matches!(filter_err, WebError::Worker(ref msg) if msg.contains("invalid Hub size filter")),
            "unexpected error: {filter_err:?}"
        );

        // 6. WASM export wrapper encodes error into WorkerResponse::Error preserving request_id.
        let wrapped_json = flm_hub_search_dispatch_json(
            r#"{"control_op":"search_hub_models","request_id":105,"sort":"bogus_sort"}"#.to_owned(),
        )
        .await;
        let parsed: WorkerResponse =
            serde_json::from_str(&wrapped_json).expect("valid WorkerResponse::Error envelope");
        assert!(
            matches!(
                parsed,
                WorkerResponse::Error {
                    request_id: 105,
                    ref error,
                } if error.contains("invalid Hub sort order")
            ),
            "unexpected wrapped response: {parsed:?}"
        );
    }

    #[tokio::test]
    async fn test_oob_dispatch_recovers_request_id_on_parse_error_and_redacts_tokens() {
        // 1. Hub search parse failure with valid request_id recovers exact request_id.
        let (bad_limit_id, bad_limit_err) = dispatch_hub_search_rpc_json(
            r#"{"type":"search_hub_models","request_id":4242,"limit":"not_a_number"}"#,
        )
        .await
        .expect_err("non-numeric limit must fail deserialization");
        assert_eq!(bad_limit_id, 4242);
        assert!(matches!(bad_limit_err, WebError::Worker(_)));

        let wrapped_hub = flm_hub_search_dispatch_json(
            r#"{"type":"unknown_oob_variant","request_id":4243}"#.to_owned(),
        )
        .await;
        let parsed_hub: WorkerResponse =
            serde_json::from_str(&wrapped_hub).expect("valid WorkerResponse::Error envelope");
        assert!(
            matches!(
                parsed_hub,
                WorkerResponse::Error {
                    request_id: 4243,
                    ..
                }
            ),
            "unexpected hub parse error envelope: {parsed_hub:?}"
        );

        // 2. Chat store parse failure with valid request_id recovers exact request_id.
        let (missing_field_id, missing_field_err) =
            dispatch_chat_store_rpc_json(r#"{"type":"chat_store_get","request_id":5151}"#)
                .await
                .expect_err("missing conversation_id must fail deserialization");
        assert_eq!(missing_field_id, 5151);
        assert!(matches!(missing_field_err, WebError::Worker(_)));

        let wrapped_chat = flm_chat_store_dispatch_json(
            r#"{"type":"chat_store_get","request_id":5152}"#.to_owned(),
        )
        .await;
        let parsed_chat: WorkerResponse =
            serde_json::from_str(&wrapped_chat).expect("valid WorkerResponse::Error envelope");
        assert!(
            matches!(
                parsed_chat,
                WorkerResponse::Error {
                    request_id: 5152,
                    ..
                }
            ),
            "unexpected chat store parse error envelope: {parsed_chat:?}"
        );

        // 3. Chat store parse failure without request_id falls back to DIRECT_EXPORT_REQUEST_ID.
        let (no_id, no_id_err) = dispatch_chat_store_rpc_json(r#"{"type":"unknown_op"}"#)
            .await
            .expect_err("unknown op must fail");
        assert_eq!(no_id, DIRECT_EXPORT_REQUEST_ID);
        assert!(matches!(no_id_err, WebError::Worker(_)));

        // 4. Mismatched search_hub_models payload sent to chat_store dispatcher redacts hf_token.
        let secret = "hf_secret_oob_mismatch_token_7744";
        let (mismatch_id, mismatch_err) = dispatch_chat_store_rpc_json(&format!(
            r#"{{"type":"search_hub_models","request_id":6161,"hf_token":"{secret}"}}"#
        ))
        .await
        .expect_err("search_hub_models must be rejected by chat_store dispatcher");
        assert_eq!(mismatch_id, 6161);
        let msg = mismatch_err.to_string();
        assert!(
            msg.contains("HubToken(***)"),
            "mismatch error must contain redacted token marker: {msg}"
        );
        assert!(
            !msg.contains(secret),
            "mismatch error must never leak raw hf_token: {msg}"
        );
    }
}
