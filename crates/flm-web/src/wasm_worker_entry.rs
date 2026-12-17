//! Dedicated Web Worker WASM entrypoint (`BrowserWorkerRuntime`, `L66.5`, `docs/design/web_engine.md` §13.5).

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::markdown_wasm::direct_export_error_json;
pub use crate::{
    markdown_wasm::{
        flm_classify_ascii_art, flm_dispose_markdown_stream, flm_expand_inline_math_json,
        flm_extract_reader_markdown_json, flm_highlight_file_json, flm_parse_latex_json,
        flm_parse_markdown_json, flm_parse_markdown_streaming_delta_json,
        flm_parse_markdown_streaming_json,
    },
    worker::oob_dispatch::{dispatch_chat_store_rpc_json, dispatch_hub_search_rpc_json},
};

/// Compute the 64-character lowercase hexadecimal SHA-256 digest of `bytes` using Rust `sha2` (`flm-web`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_compute_sha256_hex(bytes: &[u8]) -> String {
    crate::hf_hub::compute_sha256_hex(bytes)
}

/// Dispatch a browser terminal, agent tool-call, Python `MontyRepl` script, or VFS JSON RPC request.
///
/// Executes synchronously against the shared Rust `WebTerminalSession` (`flm-box` + `MontyRepl` + `InMemoryBoxVfs`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_terminal_dispatch_json(request_json: &str) -> String {
    crate::terminal::dispatch_web_terminal_rpc(request_json)
}

/// Advance the shared browser terminal timer wheel when timers are armed during idle periods.
///
/// Returns `true` if any due wakeup is now queued in the session inbox.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_tick_shared_terminal_timers() -> bool {
    flm_agent::terminal::sandboxed_session::advance_shared_web_terminal_timers(None)
}

const OOB_OP_WAKEUP_PUMP: &str = "wakeup_pump";

/// Advances the shared browser terminal timer wheel and durably enqueues any pending
/// cross-trajectory peer messages into [`crate::OpfsChatStore`].
///
/// Returns a JSON-serialized [`crate::WebTrajectoryWakeupPumpResponse`] (or a structured error
/// envelope on OPFS failure).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn flm_pump_shared_terminal_wakeups_json() -> String {
    match crate::chat_store::pump_shared_web_terminal_wakeups(None).await {
        Ok(resp) => serde_json::to_string(&resp).unwrap_or_else(|ser_err| {
            direct_export_error_json(format!("{OOB_OP_WAKEUP_PUMP} encode err: {ser_err}"))
        }),
        Err(err) => encode_oob_rpc_error_json(OOB_OP_WAKEUP_PUMP, 0, &err),
    }
}

/// Dispatch an out-of-band worker control signal synchronously without borrowing [`BrowserWorkerRuntime`] mutably.
///
/// Supports `pause_turn`, `resume_turn`, `query_turn_paused`, active `abort`, and terminal/VFS RPCs.
///
/// Returns `Some(response_json)` if the request was handled synchronously (an empty string `""` when
/// an active in-flight request was flagged to abort and will emit its own `Finish` event), or `None`
/// if the request should be queued onto the async [`BrowserWorkerRuntime`] dispatch chain.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_worker_control_signal_json(request_json: &str) -> Option<String> {
    crate::worker::try_dispatch_worker_control_signal_json(request_json)
}

/// Web WASM dispatcher for SSH Key Vault and Jujutsu/Git VCS operations
/// matching the native `flm_ffi_ssh_vault_dispatch` JSON contract.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_ssh_vault_dispatch_json(request_json: &str) -> String {
    crate::ssh_vault_wasm::dispatch_ssh_vault_json(request_json)
}

const OOB_OP_CHAT_STORE: &str = "chat_store";
const OOB_OP_HUB_SEARCH: &str = "hub_search";

fn encode_oob_rpc_error_json(op_label: &str, request_id: u64, err: &WebError) -> String {
    let err_env = WorkerResponse::Error {
        request_id,
        error: err.to_string(),
    };
    serde_json::to_string(&err_env).unwrap_or_else(|ser_err| {
        direct_export_error_json(format!("{op_label} error ({err}); encode err: {ser_err}"))
    })
}

/// Dispatch a `chat_store_*` JSON RPC directly against the shared [`crate::OpfsChatStore`] (`L181.C`).
///
/// Executes without mutably borrowing [`BrowserWorkerRuntime`] during active WebGPU generation
/// or model downloads, resolving with a serialized [`crate::WebControlResponse`] or a typed
/// [`WorkerResponse::Error`] envelope carrying the request's `request_id`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn flm_chat_store_dispatch_json(request_json: String) -> String {
    match dispatch_chat_store_rpc_json(&request_json).await {
        Ok(resp_json) => resp_json,
        Err((request_id, err)) => encode_oob_rpc_error_json(OOB_OP_CHAT_STORE, request_id, &err),
    }
}

/// Dispatch a stateless Hugging Face Hub `search_hub_models` JSON RPC out-of-band without mutably
/// borrowing [`BrowserWorkerRuntime`], WebGPU, or OPFS.
///
/// Resolves with a serialized [`crate::WebControlResponse::HubModelsList`] or a typed
/// [`WorkerResponse::Error`] envelope carrying the request's `request_id`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn flm_hub_search_dispatch_json(request_json: String) -> String {
    match dispatch_hub_search_rpc_json(&request_json).await {
        Ok(resp_json) => resp_json,
        Err((request_id, err)) => encode_oob_rpc_error_json(OOB_OP_HUB_SEARCH, request_id, &err),
    }
}

use crate::{
    error::{Result, WebError},
    hf_hub::HfHubBrowserClient,
    protocol::{
        InitRequestCorrelation, WorkerRequest, WorkerResponse, encode_worker_response_json,
    },
    rpc::{WorkerRpcDispatch, parse_worker_rpc_request},
    storage::shared_worker_opfs_multiplexer,
    worker::WorkerHost,
};

/// Dedicated Web Worker runtime bridging JS `onmessage` and `BroadcastChannel` RPCs
/// to [`WorkerHost`] and [`HfHubBrowserClient`] (`L66.5`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Debug)]
pub struct BrowserWorkerRuntime {
    host: WorkerHost,
    hf_client: HfHubBrowserClient,
}

impl Default for BrowserWorkerRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        tail_expr_drop_order,
        reason = "wasm_bindgen procedural macro expansion for async method uses BorrowRefMut in tail expression"
    )
)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl BrowserWorkerRuntime {
    /// Create a new [`BrowserWorkerRuntime`] with default [`WorkerHost`] and [`HfHubBrowserClient`].
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            static PANIC_HOOK_INIT: std::sync::Once = std::sync::Once::new();
            PANIC_HOOK_INIT.call_once(|| {
                std::panic::set_hook(Box::new(|info| {
                    web_sys::console::error_1(&JsValue::from_str(&format!(
                        "[flm_wasm_panic] {info}"
                    )));
                }));
            });
            if flm_common::sys_mem::host_reported_memory().is_none() {
                crate::memory_budget::report_browser_memory_to_planner();
            }
        }
        let shared_mux = shared_worker_opfs_multiplexer();
        Self {
            host: WorkerHost::new().with_opfs_multiplexer(std::sync::Arc::clone(&shared_mux)),
            hf_client: HfHubBrowserClient::with_multiplexer(shared_mux),
        }
    }

    /// Handle an incoming JSON [`WorkerRequest`] from the browser Web Worker and invoke
    /// `on_response_js(response_json)` for each emitted [`WorkerResponse`].
    ///
    /// # Errors
    /// Returns a JavaScript error value if deserializing `request_json` or executing the request fails.
    #[cfg(target_arch = "wasm32")]
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "js_sys::Function and JsFuture are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_message_json(
        &mut self,
        request_json: String,
        on_response_js: js_sys::Function,
    ) -> std::result::Result<(), JsValue> {
        let mut js_call_err: Option<JsValue> = None;
        let res = self
            .handle_message_str(&request_json, |resp_json| {
                if js_call_err.is_none() {
                    let arg = JsValue::from_str(&resp_json);
                    if let Err(err) = on_response_js.call1(&JsValue::NULL, &arg) {
                        js_call_err = Some(err);
                    }
                }
            })
            .await;

        if let Some(err) = js_call_err {
            return Err(err);
        }
        res.map_err(|err| JsValue::from_str(&err.to_string()))
    }
}

impl BrowserWorkerRuntime {
    /// Construct a [`BrowserWorkerRuntime`] with pre-configured [`WorkerHost`] and [`HfHubBrowserClient`].
    #[must_use]
    pub const fn with_clients(host: WorkerHost, hf_client: HfHubBrowserClient) -> Self {
        Self { host, hf_client }
    }

    /// Mutable access to the underlying [`HfHubBrowserClient`].
    pub const fn hf_client_mut(&mut self) -> &mut HfHubBrowserClient {
        &mut self.hf_client
    }

    /// Shared access to the underlying [`HfHubBrowserClient`].
    #[must_use]
    pub const fn hf_client(&self) -> &HfHubBrowserClient {
        &self.hf_client
    }

    /// Shared access to the underlying [`WorkerHost`].
    #[must_use]
    pub const fn host(&self) -> &WorkerHost {
        &self.host
    }

    /// Mutable access to the underlying [`WorkerHost`].
    pub const fn host_mut(&mut self) -> &mut WorkerHost {
        &mut self.host
    }

    /// Queue a [`WorkerRequest`] into the worker host queue (`L67.2.5`).
    pub fn queue_request(&self, request: WorkerRequest) {
        self.host.queue_request(request);
    }

    fn release_backend_if_loaded_matches(&mut self, repo_id: &str) -> bool {
        let matches_loaded = self
            .host
            .model_name()
            .is_some_and(|loaded| crate::hf_hub::registry::repo_ids_match(loaded, repo_id));
        if matches_loaded {
            self.host.release_backend();
            flm_engine::prefill::clear_gemma4_prefill_batch_pool();
            flm_engine::decode::replay::reset_decode_replay_cache();
        }
        matches_loaded
    }

    /// Target-neutral JSON message dispatcher running on both native and `wasm32` (`L66.5`).
    ///
    /// # Errors
    /// Returns [`WebError`] if `request_json` cannot be parsed or request execution fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and worker callbacks are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_message_str(
        &mut self,
        request_json: &str,
        mut on_response_json: impl FnMut(String) + crate::worker::WorkerCallbackSend,
    ) -> Result<()> {
        let parsed = parse_worker_rpc_request(request_json)?;
        match parsed.into_dispatch() {
            WorkerRpcDispatch::AppSsot(ssot_req) => {
                on_response_json(crate::terminal::execute_app_ssot_rpc(&ssot_req));
                Ok(())
            }
            WorkerRpcDispatch::SandboxedTerminal => {
                let resp_json =
                    flm_agent::terminal::sandboxed_session::try_dispatch_web_terminal_rpc(
                        request_json,
                    )
                    .ok_or_else(|| {
                        WebError::Worker("Sandboxed terminal RPC returned no response".to_owned())
                    })?;
                on_response_json(resp_json);
                Ok(())
            }
            WorkerRpcDispatch::Control(control_req) => {
                let mut serialize_error: Option<WebError> = None;
                let exec_res = self
                    .host
                    .handle_control_request(*control_req, |resp| {
                        if serialize_error.is_none() {
                            match serde_json::to_string(&resp) {
                                Ok(json_str) => on_response_json(json_str),
                                Err(err) => {
                                    serialize_error = Some(WebError::Worker(format!(
                                        "Failed to serialize WebControlResponse JSON: {err}"
                                    )));
                                }
                            }
                        }
                    })
                    .await;
                if let Some(ser_err) = serialize_error {
                    return Err(ser_err);
                }
                exec_res
            }
            WorkerRpcDispatch::Worker(request) => {
                let init_ctx = InitRequestCorrelation::from_request_json(&request, request_json);
                let mut serialize_error: Option<WebError> = None;
                let exec_res = self
                    .handle_request(request, |resp| {
                        if serialize_error.is_none() {
                            match encode_worker_response_json(&resp, init_ctx.as_ref()) {
                                Ok(json_str) => on_response_json(json_str),
                                Err(err) => {
                                    serialize_error = Some(WebError::Worker(format!(
                                        "Failed to serialize WorkerResponse JSON: {err}"
                                    )));
                                }
                            }
                        }
                    })
                    .await;
                if let Some(ser_err) = serialize_error {
                    return Err(ser_err);
                }
                exec_res
            }
        }
    }

    /// Dispatch a typed [`WorkerRequest`] across [`HfHubBrowserClient`] and [`WorkerHost`].
    ///
    /// # Errors
    /// Returns [`WebError`] on model acquisition, OPFS, or engine failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and worker callbacks are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_request(
        &mut self,
        request: WorkerRequest,
        mut on_response: impl FnMut(WorkerResponse) + crate::worker::WorkerCallbackSend,
    ) -> Result<()> {
        match request {
            WorkerRequest::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            } => {
                let released_active = self.release_backend_if_loaded_matches(&repo_id);
                tracing::debug!(
                    repo = %repo_id,
                    released_active,
                    "Evaluated active backend release before downloading HF model"
                );
                self.host.close_model_opfs_handles(&repo_id);
                if let Err(err) = self
                    .hf_client
                    .opfs_multiplexer()
                    .close_model_files(&repo_id)
                {
                    tracing::debug!(
                        repo = %repo_id,
                        error = %err,
                        "Failed closing hf_client model files before download"
                    );
                }
                self.host
                    .execute_download_with_client(
                        &self.hf_client,
                        request_id,
                        &repo_id,
                        (
                            revision.as_deref(),
                            hf_token.as_deref(),
                            base_url.as_deref(),
                        ),
                        &mut on_response,
                    )
                    .await
            }
            WorkerRequest::ListCachedOpfsModels { request_id } => {
                match self.hf_client.list_cached_models().await {
                    Ok(models) => {
                        on_response(WorkerResponse::CachedModelsList { request_id, models });
                        Ok(())
                    }
                    Err(err) => {
                        on_response(WorkerResponse::Error {
                            request_id,
                            error: err.to_string(),
                        });
                        Err(err)
                    }
                }
            }
            WorkerRequest::DeleteOpfsModel {
                request_id,
                repo_id,
            } => {
                if let Some(aborted_req_id) = self.host.abort_turn(&repo_id) {
                    tracing::debug!(
                        aborted_req_id,
                        repo = %repo_id,
                        "Aborted active worker turn before deleting OPFS model"
                    );
                }
                let released_active = self.release_backend_if_loaded_matches(&repo_id);
                tracing::debug!(
                    repo = %repo_id,
                    released_active,
                    "Evaluated active backend release before deleting OPFS model"
                );
                self.host.close_model_opfs_handles(&repo_id);
                if let Err(err) = self
                    .hf_client
                    .opfs_multiplexer()
                    .close_model_files(&repo_id)
                {
                    tracing::debug!(repo = %repo_id, error = %err, "Failed closing hf_client model files before delete");
                }
                match self.hf_client.delete_cached_model(&repo_id).await {
                    Ok(()) => {
                        on_response(WorkerResponse::ModelDeleted {
                            request_id,
                            repo_id,
                        });
                        Ok(())
                    }
                    Err(err) => {
                        on_response(WorkerResponse::Error {
                            request_id,
                            error: err.to_string(),
                        });
                        Err(err)
                    }
                }
            }
            other => self.host.handle_request(other, on_response).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        WebControlRequest,
        hf_hub::compute_sha256_hex,
        markdown_wasm::direct_export_json,
        opfs_handle::{clear_mock_files, lock_mock_test},
        worker::oob_dispatch::DIRECT_EXPORT_REQUEST_ID,
    };

    #[tokio::test]
    async fn test_browser_worker_runtime_json_dispatch_download_list_delete() -> Result<()> {
        let _test_lock = lock_mock_test();
        clear_mock_files();

        let mut runtime = BrowserWorkerRuntime::new();
        let cfg_bytes = br#"{"model_type":"bailing_moe_v3"}"#.to_vec();
        let tok_bytes = br#"{"version":"1.0"}"#.to_vec();
        let st_bytes = vec![0x42u8; 1024];
        let st_sha = compute_sha256_hex(&st_bytes);
        let api_json = format!(
            concat!(
                r#"{{"id":"FerrisLM/worker-test","siblings":["#,
                r#"{{"rfilename":"config.json","size":{}}},"#,
                r#"{{"rfilename":"tokenizer.json","size":{}}},"#,
                r#"{{"rfilename":"model.safetensors","lfs":{{"oid":"{}","size":1024}}}}]}}"#,
            ),
            cfg_bytes.len(),
            tok_bytes.len(),
            st_sha,
        );

        runtime
            .hf_client()
            .register_mock_api_json("FerrisLM/worker-test", api_json)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("config.json", cfg_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("tokenizer.json", tok_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("model.safetensors", st_bytes)?;

        // 1. DownloadHfModel via JSON string
        let req_dl = serde_json::to_string(&WorkerRequest::DownloadHfModel {
            request_id: 101,
            repo_id: "FerrisLM/worker-test".to_owned(),
            revision: Some("main".to_owned()),
            hf_token: None,
            base_url: None,
        })
        .map_err(|e| WebError::Worker(format!("serialize dl req: {e}")))?;

        let mut dl_responses = Vec::new();
        runtime
            .handle_message_str(&req_dl, |resp_str| {
                let parsed: WorkerResponse =
                    serde_json::from_str(&resp_str).expect("valid WorkerResponse JSON");
                dl_responses.push(parsed);
            })
            .await?;

        assert!(dl_responses.iter().any(|r| matches!(
            r,
            WorkerResponse::DownloadProgress {
                request_id: 101,
                ..
            }
        )));
        assert!(dl_responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Finish {
                request_id: 101,
                ..
            }
        )));

        // 2. ListCachedOpfsModels via JSON string
        let req_list =
            serde_json::to_string(&WorkerRequest::ListCachedOpfsModels { request_id: 102 })
                .map_err(|e| WebError::Worker(format!("serialize list req: {e}")))?;

        let mut list_responses = Vec::new();
        runtime
            .handle_message_str(&req_list, |resp_str| {
                let parsed: WorkerResponse =
                    serde_json::from_str(&resp_str).expect("valid WorkerResponse JSON");
                list_responses.push(parsed);
            })
            .await?;

        assert_eq!(list_responses.len(), 1);
        match &list_responses[0] {
            WorkerResponse::CachedModelsList { request_id, models } => {
                assert_eq!(*request_id, 102);
                assert_eq!(models.len(), 1);
                assert_eq!(models[0].repo_id, "FerrisLM/worker-test");
                assert_eq!(models[0].verified_files, 3);
            }
            other => panic!("Unexpected response: {other:?}"),
        }

        // 3. DeleteOpfsModel via JSON string
        let delete_req_json = serde_json::to_string(&WorkerRequest::DeleteOpfsModel {
            request_id: 103,
            repo_id: "FerrisLM/worker-test".to_owned(),
        })
        .map_err(|e| WebError::Worker(format!("serialize del req: {e}")))?;

        let mut delete_responses = Vec::new();
        runtime
            .handle_message_str(&delete_req_json, |resp_str| {
                let parsed: WorkerResponse =
                    serde_json::from_str(&resp_str).expect("valid WorkerResponse JSON");
                delete_responses.push(parsed);
            })
            .await?;

        assert_eq!(
            delete_responses,
            vec![WorkerResponse::ModelDeleted {
                request_id: 103,
                repo_id: "FerrisLM/worker-test".to_owned(),
            }]
        );

        Ok(())
    }

    /// Payload whose serialisation always fails, to exercise the error-envelope path.
    struct FailingPayload;

    impl serde::Serialize for FailingPayload {
        fn serialize<S: serde::Serializer>(
            &self,
            _serializer: S,
        ) -> core::result::Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("payload refuses to serialise"))
        }
    }

    #[test]
    fn test_direct_export_serialisation_failure_yields_error_envelope() {
        let json = direct_export_json(&FailingPayload, "FailingPayload");
        let parsed: WorkerResponse =
            serde_json::from_str(&json).expect("error envelope is valid WorkerResponse JSON");
        match parsed {
            WorkerResponse::Error { request_id, error } => {
                assert_eq!(request_id, DIRECT_EXPORT_REQUEST_ID);
                assert!(error.contains("FailingPayload"), "{error}");
                assert!(error.contains("payload refuses to serialise"), "{error}");
            }
            other => panic!("expected WorkerResponse::Error, got {other:?}"),
        }
    }

    #[test]
    fn test_direct_exports_return_typed_json_not_error_envelopes() {
        let markdown = "# h\n\n```rust\nfn x() {}\n```\n";
        let parsed: flm_markdown::MdDocument =
            serde_json::from_str(&flm_parse_markdown_json(markdown))
                .expect("MdDocument JSON round-trips");
        assert_eq!(parsed, flm_markdown::parse(markdown));

        let lines: Vec<flm_markdown::HighlightedLine> =
            serde_json::from_str(&flm_highlight_file_json("rust", "fn x() {}\n"))
                .expect("Vec<HighlightedLine> JSON round-trips");
        assert!(
            lines
                .iter()
                .flat_map(|line| line.spans.iter())
                .any(|span| span.kind == flm_markdown::TokenKind::Keyword)
        );

        let extracted: flm_markdown::ExtractedWebDocument = serde_json::from_str(
            &flm_extract_reader_markdown_json("https://example.com/a", "<p>hello</p>"),
        )
        .expect("ExtractedWebDocument JSON round-trips");
        assert!(extracted.markdown.contains("hello"), "{extracted:?}");

        let streamed: flm_markdown::EnrichedDocument = serde_json::from_str(
            &flm_parse_markdown_streaming_json("# Stream\n\n$$\\frac{a}{b}$$"),
        )
        .expect("EnrichedDocument streaming JSON round-trips");
        assert_eq!(streamed.blocks.len(), 2);

        let math_node: flm_markdown::MathNode =
            serde_json::from_str(&flm_parse_latex_json(r"\frac{x}{y}"))
                .expect("MathNode JSON round-trips");
        assert!(matches!(math_node, flm_markdown::MathNode::Fraction { .. }));

        let expanded: Vec<flm_markdown::EnrichedInline> =
            serde_json::from_str(&flm_expand_inline_math_json(r"Let $\alpha = 1$"))
                .expect("Vec<EnrichedInline> JSON round-trips");
        assert!(
            expanded
                .iter()
                .any(|i| matches!(i, flm_markdown::EnrichedInline::Math { .. }))
        );

        assert!(flm_classify_ascii_art(0, "ascii"));
        assert!(!flm_classify_ascii_art(0, "rust"));
    }

    #[tokio::test]
    async fn test_multi_conversation_turn_controls_and_opfs_chat_store_persistence() -> Result<()> {
        let _test_lock = lock_mock_test();
        clear_mock_files();

        let mut runtime = BrowserWorkerRuntime::new();
        runtime.host().register_turn_request("turn-conv-a", 10);
        runtime.host().register_turn_request("turn-conv-b", 20);

        // Pausing conv-a must not pause conv-b.
        let pause_a = serde_json::to_string(&WebControlRequest::PauseTurn {
            request_id: Some(10),
            turn_id: Some("turn-conv-a".to_owned()),
        })
        .expect("serialize pause_a");
        runtime
            .handle_message_str(&pause_a, |msg| assert_ne!(msg, ""))
            .await?;
        assert!(runtime.host().is_request_paused(10));
        assert!(runtime.host().is_turn_paused("turn-conv-a"));
        assert!(!runtime.host().is_request_paused(20));
        assert!(!runtime.host().is_turn_paused("turn-conv-b"));

        // Resuming conv-a clears only conv-a's pause flag.
        let resume_a = serde_json::to_string(&WebControlRequest::ResumeTurn {
            request_id: Some(10),
            turn_id: Some("turn-conv-a".to_owned()),
        })
        .expect("serialize resume_a");
        runtime
            .handle_message_str(&resume_a, |msg| assert_ne!(msg, ""))
            .await?;
        assert!(!runtime.host().is_request_paused(10));
        assert!(!runtime.host().is_turn_paused("turn-conv-a"));

        // Persist a conversation with an InProgress node and queued turn to OPFS, then reload & recover.
        let conv = crate::WebPersistedConversation {
            id: "conv-a".to_owned(),
            title: "Concurrency & Reload Test".to_owned(),
            created_at_ms: 1_000,
            updated_at_ms: 2_000,
            is_pinned: true,
            is_archived: false,
            unread_count: 1,
            active_leaf_id: Some("node-2".to_owned()),
            active_turn_id: Some("turn-conv-a".to_owned()),
            is_turn_paused: true,
            nodes: vec![
                crate::WebPersistedTrajectoryNode {
                    id: "node-1".to_owned(),
                    role: "user".to_owned(),
                    content: "Hello".to_owned(),
                    status: crate::WebPersistedNodeStatus::Completed,
                    created_at_ms: 1_000,
                    ..crate::WebPersistedTrajectoryNode::default()
                },
                crate::WebPersistedTrajectoryNode {
                    id: "node-2".to_owned(),
                    parent_id: Some("node-1".to_owned()),
                    role: "assistant".to_owned(),
                    content: "Partial stream before reload".to_owned(),
                    reasoning_trace: Some("Partial thought".to_owned()),
                    status: crate::WebPersistedNodeStatus::InProgress,
                    created_at_ms: 1_500,
                    model_id: Some("qwen3".to_owned()),
                    completion_token_count: Some(12),
                    ..crate::WebPersistedTrajectoryNode::default()
                },
            ],
            queued_turns: vec![crate::WebPersistedQueuedTurn {
                id: "q-1".to_owned(),
                conversation_id: "conv-a".to_owned(),
                text: "Queued follow-up".to_owned(),
                image_paths: Vec::new(),
                queued_at_ms: 1_800,
                is_steering: false,
            }],
            active_branch: Some("main".to_owned()),
            preset: Some("assistant".to_owned()),
        };

        let upsert_req = serde_json::to_string(&WebControlRequest::UpsertConversation {
            request_id: 501,
            conversation: conv,
            session: Some(crate::WebPersistedSessionState {
                active_conversation_id: Some("conv-a".to_owned()),
                selected_model_id: Some("qwen3".to_owned()),
                is_right_inspector_open: true,
                composer_draft: "draft".to_owned(),
                ..crate::WebPersistedSessionState::default()
            }),
        })
        .expect("serialize upsert");
        let mut upsert_responses = Vec::new();
        runtime
            .handle_message_str(&upsert_req, |msg| upsert_responses.push(msg))
            .await?;
        assert_eq!(upsert_responses.len(), 1);
        assert_eq!(
            serde_json::from_str::<crate::WebControlResponse>(&upsert_responses[0])
                .expect("valid ChatStoreAck"),
            crate::WebControlResponse::ChatStoreAck { request_id: 501 }
        );
        assert!(
            runtime
                .host()
                .opfs_multiplexer()
                .has_cached_handle(crate::DEFAULT_WEB_CHAT_STORE_PATH),
            "OpfsChatStore handle must be registered in active worker OpfsHandleMultiplexer"
        );
        drop(runtime);

        // Simulate browser reload with a fresh runtime reading from OPFS with recover_in_flight = true.
        let mut reloaded_runtime = BrowserWorkerRuntime::new();
        let load_req = serde_json::to_string(&WebControlRequest::LoadChatStoreSnapshot {
            request_id: 502,
            recover_in_flight: true,
        })
        .expect("serialize load");
        let mut loaded_snap: Option<crate::WebChatStoreSnapshot> = None;
        reloaded_runtime
            .handle_message_str(&load_req, |resp_json| {
                let parsed: crate::WebControlResponse =
                    serde_json::from_str(&resp_json).expect("valid WebControlResponse");
                if let crate::WebControlResponse::ChatStoreSnapshotReady { snapshot, .. } = parsed {
                    loaded_snap = Some(snapshot);
                }
            })
            .await?;

        let snap = loaded_snap.expect("loaded snapshot");
        assert_eq!(
            snap.session.active_conversation_id.as_deref(),
            Some("conv-a")
        );
        let recovered_conv = snap.conversations.get("conv-a").expect("conv-a in store");
        assert!(recovered_conv.active_turn_id.is_none());
        assert!(!recovered_conv.is_turn_paused);
        assert_eq!(recovered_conv.queued_turns.len(), 1);
        assert_eq!(recovered_conv.queued_turns[0].text, "Queued follow-up");
        assert_eq!(
            recovered_conv.nodes[1].status,
            crate::WebPersistedNodeStatus::Interrupted
        );
        assert_eq!(
            recovered_conv.nodes[1].content,
            "Partial stream before reload"
        );
        assert_eq!(recovered_conv.nodes[1].completion_token_count, Some(12));
        assert_eq!(snap.session.composer_draft, "draft");
        assert!(
            reloaded_runtime
                .host()
                .opfs_multiplexer()
                .has_cached_handle(crate::DEFAULT_WEB_CHAT_STORE_PATH),
            "OpfsChatStore handle must remain registered in shared worker OpfsHandleMultiplexer"
        );
        reloaded_runtime.host_mut().release_backend();
        assert!(
            reloaded_runtime
                .host()
                .opfs_multiplexer()
                .has_cached_handle(crate::DEFAULT_WEB_CHAT_STORE_PATH),
            "release_backend() must preserve persistent OpfsChatStore handle"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_shared_opfs_multiplexer_wires_download_quanta_and_shard_reads() -> Result<()> {
        use flm_safetensors::ByteSource;

        let _test_lock = lock_mock_test();
        clear_mock_files();

        let mut runtime = BrowserWorkerRuntime::new();
        let cfg_bytes = br#"{"model_type":"bailing_moe_v3"}"#.to_vec();
        let tok_bytes = br#"{"version":"1.0"}"#.to_vec();
        let st_bytes = vec![0xA5u8; crate::OPFS_WRITE_QUANTUM_BYTES + 1024];
        let st_sha = compute_sha256_hex(&st_bytes);

        let api_json = format!(
            r#"{{
                "id": "FerrisLM/mux-test",
                "siblings": [
                    {{ "rfilename": "config.json", "size": {} }},
                    {{ "rfilename": "tokenizer.json", "size": {} }},
                    {{
                        "rfilename": "model.safetensors",
                        "lfs": {{ "oid": "{st_sha}", "size": {} }}
                    }}
                ]
            }}"#,
            cfg_bytes.len(),
            tok_bytes.len(),
            st_bytes.len()
        );
        runtime
            .hf_client()
            .register_mock_api_json("FerrisLM/mux-test", api_json)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("config.json", cfg_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("tokenizer.json", tok_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("model.safetensors", st_bytes.clone())?;

        let req_dl = serde_json::to_string(&WorkerRequest::DownloadHfModel {
            request_id: 201,
            repo_id: "FerrisLM/mux-test".to_owned(),
            revision: Some("main".to_owned()),
            hf_token: None,
            base_url: None,
        })
        .map_err(|e| WebError::Worker(format!("serialize dl req: {e}")))?;
        runtime.handle_message_str(&req_dl, |_resp| {}).await?;

        let mux = std::sync::Arc::clone(runtime.host().opfs_multiplexer());
        let stats_after_dl = mux.stats();
        assert!(
            stats_after_dl.p2_download_writes >= 3,
            "expected multiplexed download writes >= 3, got {stats_after_dl:?}"
        );
        assert!(
            stats_after_dl.p2_write_quanta_committed >= 4,
            "expected multi-quantum 256 KiB commits >= 4, got {stats_after_dl:?}"
        );

        let shard_src = crate::OpfsByteSource::open_with_multiplexer(
            "FerrisLM__mux-test__model.safetensors",
            std::sync::Arc::clone(&mux),
        )
        .await
        .map_err(WebError::from)?;
        let mut probe = vec![0u8; 64];
        shard_src
            .read_exact_at(crate::OPFS_WRITE_QUANTUM_BYTES as u64, &mut probe)
            .map_err(WebError::from)?;
        assert_eq!(probe, vec![0xA5u8; 64]);
        assert!(
            mux.stats().p0_critical_reads >= 1,
            "OpfsSource::open_with_multiplexer must route shard reads through P0 multiplexer"
        );

        runtime.host_mut().release_backend();
        assert!(
            !mux.has_cached_handle("FerrisLM__mux-test__model.safetensors"),
            "release_backend() must deterministically close multiplexed model shard handles"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_delete_and_download_unloaded_model_preserves_loaded_backend() -> Result<()> {
        let _test_lock = lock_mock_test();
        clear_mock_files();

        let mut runtime = BrowserWorkerRuntime::new();
        runtime.host_mut().model_name = Some("Org/Model-A".to_owned());
        runtime.host_mut().backend = Some(crate::WebLocalBackend::new());

        let cfg_bytes = br#"{"model_type":"bailing_moe_v3"}"#.to_vec();
        let tok_bytes = br#"{"version":"1.0"}"#.to_vec();
        let st_bytes = vec![0x33u8; 512];
        let st_sha = compute_sha256_hex(&st_bytes);
        let make_api = |id: &str| {
            format!(
                concat!(
                    r#"{{"id":"{id}","siblings":["#,
                    r#"{{"rfilename":"config.json","size":{}}},"#,
                    r#"{{"rfilename":"tokenizer.json","size":{}}},"#,
                    r#"{{"rfilename":"model.safetensors","lfs":{{"oid":"{st_sha}","size":{}}}}}"#,
                    r#"]}}"#,
                ),
                cfg_bytes.len(),
                tok_bytes.len(),
                st_bytes.len(),
                id = id,
                st_sha = st_sha,
            )
        };
        runtime
            .hf_client()
            .register_mock_api_json("Org/Model-B", make_api("Org/Model-B"))?;
        runtime
            .hf_client()
            .register_mock_api_json("org/model-a", make_api("Org/Model-A"))?;
        runtime
            .hf_client()
            .register_mock_file_bytes("config.json", cfg_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("tokenizer.json", tok_bytes)?;
        runtime
            .hf_client()
            .register_mock_file_bytes("model.safetensors", st_bytes)?;

        // 1. Downloading unloaded Model B must keep active Model A loaded.
        runtime
            .handle_request(
                WorkerRequest::DownloadHfModel {
                    request_id: 301,
                    repo_id: "Org/Model-B".to_owned(),
                    revision: Some("main".to_owned()),
                    hf_token: None,
                    base_url: None,
                },
                |_resp| {},
            )
            .await?;
        assert_eq!(runtime.host().model_name(), Some("Org/Model-A"));
        assert!(runtime.host().backend().is_some());

        // 2. Deleting unloaded Model B must NOT release active Model A.
        let mut del_b_events = Vec::new();
        runtime
            .handle_request(
                WorkerRequest::DeleteOpfsModel {
                    request_id: 302,
                    repo_id: "Org/Model-B".to_owned(),
                },
                |resp| del_b_events.push(resp),
            )
            .await?;
        assert_eq!(
            del_b_events,
            vec![WorkerResponse::ModelDeleted {
                request_id: 302,
                repo_id: "Org/Model-B".to_owned(),
            }]
        );
        assert_eq!(runtime.host().model_name(), Some("Org/Model-A"));
        assert!(runtime.host().backend().is_some());

        // 3. Re-downloading matching Model A (case-insensitive) must release active Model A.
        runtime
            .handle_request(
                WorkerRequest::DownloadHfModel {
                    request_id: 303,
                    repo_id: "org/model-a".to_owned(),
                    revision: Some("main".to_owned()),
                    hf_token: None,
                    base_url: None,
                },
                |_resp| {},
            )
            .await?;
        assert_eq!(runtime.host().model_name(), None);
        assert!(runtime.host().backend().is_none());

        // 4. Deleting loaded Model A via sanitized prefix must release active Model A.
        runtime.host_mut().model_name = Some("Org/Model-A".to_owned());
        runtime.host_mut().backend = Some(crate::WebLocalBackend::new());
        runtime
            .handle_request(
                WorkerRequest::DeleteOpfsModel {
                    request_id: 304,
                    repo_id: "org__model-a".to_owned(),
                },
                |_resp| {},
            )
            .await?;
        assert_eq!(runtime.host().model_name(), None);
        assert!(runtime.host().backend().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn test_initialize_handle_message_str_correlates_request_id_and_model_name() {
        #[derive(serde::Deserialize)]
        struct InitEnvelope {
            #[serde(rename = "type")]
            kind: String,
            success: bool,
            #[serde(default)]
            request_id: Option<u64>,
            #[serde(default)]
            model_name: Option<String>,
        }

        let _test_lock = lock_mock_test();
        clear_mock_files();

        let mut runtime = BrowserWorkerRuntime::new();
        let req_json = r#"{"type":"initialize","model_name":"os/web-prompt-api","max_context_length":2048,"request_id":91}"#;
        let mut emitted = Vec::new();
        let res = runtime
            .handle_message_str(req_json, |resp_str| emitted.push(resp_str))
            .await;
        assert!(
            res.is_err(),
            "os/web-prompt-api is unavailable on native test host"
        );
        assert_eq!(emitted.len(), 1);
        let parsed: InitEnvelope =
            serde_json::from_str(&emitted[0]).expect("valid correlated init_result JSON");
        assert_eq!(parsed.kind, "init_result");
        assert!(!parsed.success);
        assert_eq!(parsed.request_id, Some(91));
        assert_eq!(parsed.model_name.as_deref(), Some("os/web-prompt-api"));
    }
}
