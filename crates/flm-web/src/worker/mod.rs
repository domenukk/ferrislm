//! Web Worker entry point and request dispatch loop (`L21.16`, `L67.3.1`, `L67.3.3`, `Wave 3D`).

mod kv_bench;
pub mod oob_dispatch;
mod opfs_ops;
pub mod os_prompt_api;
mod tool_loop;
pub mod worker_control;
pub mod worker_hub_search;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    GenerateRequest, GenerationHandle, Message, RunPriority, SessionExecutionMode, TokenCount,
    TokenEvent, ToolCallDelta, agent_loop::LoopDetector,
};
use flm_engine::YieldBudget;
use gpu_compute::{
    ComputeDevice,
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};
pub use oob_dispatch::{dispatch_chat_store_rpc_json, dispatch_hub_search_rpc_json};
pub use opfs_ops::WorkerCallbackSend;
pub use os_prompt_api::{
    DEFAULT_WEB_PROMPT_API_CONTEXT_TOKENS, WEB_PROMPT_API_MODEL_ID, WEB_PROMPT_API_SYSTEM_SLUG,
    WebPromptApiAvailability, extract_prompt_api_messages, is_web_prompt_api_model_id,
    probe_web_prompt_api_availability, stream_web_prompt_api_completion,
};
#[cfg(test)]
use tool_loop::is_mutating_browser_tool;
pub use worker_control::try_dispatch_worker_control_signal_json;
use worker_control::{WorkerTurnControlRegistry, shared_turn_control_registry};

use crate::{
    backend::WebLocalBackend,
    chat_store::OpfsChatStore,
    error::{EngineComponent, Result, WebError},
    probe::{CapabilityProbe, ProbeOptions},
    protocol::{WorkerRequest, WorkerResponse},
    storage::OpfsHandleMultiplexer,
    verified_dir::VerifiedOpfsModelDir,
};

/// Reason reported to the frontend when a generation stream ends via abort.
const FINISH_REASON_ABORT: &str = "abort";

/// Reason reported to the frontend when a generation stream ends normally.
const FINISH_REASON_STOP: &str = "stop";

/// Reason reported to the frontend when generation stops with structured tool calls (`L173`).
pub const FINISH_REASON_TOOL_CALLS: &str = "tool_calls";

/// Reason reported to the frontend when a model download completes.
const FINISH_REASON_DOWNLOAD_COMPLETE: &str = "download_complete";

/// Maximum multi-step agentic tool-call rounds executed inside a single `WorkerHost::handle_generate` turn.
const MAX_WORKER_TOOL_LOOP_STEPS: usize = 4;

const DEFAULT_MODEL_SESSION_TAG: &str = "default";
const HTTP_URL_PREFIX: &str = "http://";
const HTTPS_URL_PREFIX: &str = "https://";

fn derive_worker_session_id(
    model_name: Option<&str>,
    explicit_session_id: Option<&str>,
    request_id: u64,
) -> flm_agent::types::SessionId {
    let model_tag = model_name.unwrap_or(DEFAULT_MODEL_SESSION_TAG);
    match explicit_session_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sid) => flm_agent::types::SessionId::new(format!("web-worker-{model_tag}-conv-{sid}")),
        None => {
            flm_agent::types::SessionId::new(format!("web-worker-{model_tag}-req-{request_id}"))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolLoopAuthority {
    WorkerAutonomous,
    ClientOrchestrated,
}

#[derive(Debug, Clone, Copy)]
struct WorkerGenerateSampling {
    max_tokens: Option<u32>,
    temperature: f32,
    top_p: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    enable_thinking: Option<bool>,
    reasoning_budget: Option<u32>,
    tool_authority: ToolLoopAuthority,
}

struct WorkerTurnExecCtx<'a> {
    request_id: u64,
    tool_authority: ToolLoopAuthority,
    abort_flag: &'a AtomicBool,
}

/// Web Worker engine host managing generation requests and message dispatch (`L67.3.1`, `L67.2.5`, `L108.C.1`).
#[derive(Debug, Clone)]
pub struct WorkerHost {
    pub(crate) turn_controls: Arc<Mutex<WorkerTurnControlRegistry>>,
    pub(crate) opfs_multiplexer: Arc<OpfsHandleMultiplexer>,
    pub(crate) model_name: Option<String>,
    pub(crate) device: Option<Arc<WgpuDevice>>,
    pub(crate) backend: Option<WebLocalBackend>,
    pub(crate) pending_requests: Arc<Mutex<VecDeque<WorkerRequest>>>,
    pub(crate) config_engine: Option<Arc<flm_config::HotReloadConfigEngine>>,
    pub(crate) chat_store: Option<Arc<OpfsChatStore>>,
    pub(crate) session_pinned_tools: Arc<Mutex<tool_loop::SessionPinnedToolsCache>>,
}

impl Default for WorkerHost {
    fn default() -> Self {
        Self::with_shared_controls()
    }
}

impl WorkerHost {
    /// Create a new worker host instance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a pre-initialized [`flm_config::HotReloadConfigEngine`] backed by [`crate::OpfsConfigStore`] (`L108.C.1`).
    #[must_use]
    pub fn with_config_engine(mut self, engine: Arc<flm_config::HotReloadConfigEngine>) -> Self {
        self.config_engine = Some(engine);
        self
    }

    /// Attaches a pre-initialized [`OpfsChatStore`].
    #[must_use]
    pub fn with_chat_store(mut self, store: Arc<OpfsChatStore>) -> Self {
        self.chat_store = Some(store);
        self
    }

    /// Attaches an explicit [`OpfsHandleMultiplexer`] governing worker OPFS handles (`L181.C`).
    #[must_use]
    pub fn with_opfs_multiplexer(mut self, multiplexer: Arc<OpfsHandleMultiplexer>) -> Self {
        self.opfs_multiplexer = multiplexer;
        self
    }

    /// Returns the shared [`OpfsHandleMultiplexer`] governing worker OPFS handles (`L181.C`).
    #[must_use]
    pub const fn opfs_multiplexer(&self) -> &Arc<OpfsHandleMultiplexer> {
        &self.opfs_multiplexer
    }

    /// Construct `WorkerHost` with a pre-initialized [`WgpuDevice`] but no model loaded.
    #[must_use]
    pub fn with_device(device: Arc<WgpuDevice>) -> Self {
        let backend = WebLocalBackend::with_device(Arc::clone(&device));
        Self {
            turn_controls: shared_turn_control_registry(),
            opfs_multiplexer: crate::storage::shared_worker_opfs_multiplexer(),
            model_name: None,
            device: Some(device),
            backend: Some(backend),
            pending_requests: Arc::new(Mutex::new(VecDeque::new())),
            config_engine: None,
            chat_store: None,
            session_pinned_tools: Arc::new(Mutex::new(
                tool_loop::SessionPinnedToolsCache::default(),
            )),
        }
    }

    /// Construct `WorkerHost` with a pre-configured [`WebLocalBackend`] (`L67.2.5`).
    #[must_use]
    pub fn with_backend(backend: WebLocalBackend) -> Self {
        let device = backend.device().cloned();
        flm_agent::terminal::sandboxed_session::set_shared_web_terminal_backend(Arc::new(
            backend.clone(),
        ));
        Self {
            turn_controls: shared_turn_control_registry(),
            opfs_multiplexer: crate::storage::shared_worker_opfs_multiplexer(),
            model_name: None,
            device,
            backend: Some(backend),
            pending_requests: Arc::new(Mutex::new(VecDeque::new())),
            config_engine: None,
            chat_store: None,
            session_pinned_tools: Arc::new(Mutex::new(
                tool_loop::SessionPinnedToolsCache::default(),
            )),
        }
    }

    /// Return a reference to the active [`WebLocalBackend`], if any (`L67.5.1`).
    #[must_use]
    pub const fn backend(&self) -> Option<&WebLocalBackend> {
        self.backend.as_ref()
    }

    /// Queue an incoming [`WorkerRequest`] into this host's pending queue (`L67.2.5`).
    pub fn queue_request(&self, request: WorkerRequest) {
        if let WorkerRequest::Abort { request_id } = &request
            && self.abort_request(*request_id)
        {
            tracing::debug!(
                request_id = *request_id,
                "Signaled abort for active request in queue_request"
            );
        }
        let mut queue = match self.pending_requests.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        queue.push_back(request);
    }

    /// Drain all pending [`WorkerRequest`]s from the host's queue (`L67.2.5`).
    #[must_use]
    pub fn drain_pending_requests(&self) -> VecDeque<WorkerRequest> {
        match self.pending_requests.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }

    /// The WebGPU device this host initialized, if any.
    #[must_use]
    pub const fn device(&self) -> Option<&Arc<WgpuDevice>> {
        self.device.as_ref()
    }

    /// The model name this host was initialized with, if any.
    #[must_use]
    pub fn model_name(&self) -> Option<&str> {
        self.model_name.as_deref()
    }

    fn report_init_failure(
        on_response: &mut impl FnMut(WorkerResponse),
        err: WebError,
    ) -> WebError {
        on_response(WorkerResponse::InitResult {
            success: false,
            error: Some(err.to_string()),
        });
        err
    }

    fn report_request_failure(
        on_response: &mut impl FnMut(WorkerResponse),
        request_id: u64,
        err: WebError,
    ) -> WebError {
        on_response(WorkerResponse::Error {
            request_id,
            error: err.to_string(),
        });
        err
    }

    /// Process a single incoming [`WorkerRequest`] and emit responses via callback.
    ///
    /// # Errors
    /// Returns `WebError::Worker`, `WebError::Capability`, or `WebError::Engine` on host failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_request(
        &mut self,
        request: WorkerRequest,
        on_response: impl FnMut(WorkerResponse) + WorkerCallbackSend,
    ) -> Result<()> {
        self.handle_request_with_progress(request, on_response, |_, _| true)
            .await
    }

    /// Process a single incoming [`WorkerRequest`] and deliver prefill progress telemetry (`L67.2.5`).
    ///
    /// # Errors
    /// Returns `WebError::Worker`, `WebError::Capability`, or `WebError::Engine` on host failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_request_with_progress<P>(
        &mut self,
        request: WorkerRequest,
        mut on_response: impl FnMut(WorkerResponse) + WorkerCallbackSend,
        on_progress: P,
    ) -> Result<()>
    where
        P: FnMut(usize, usize) -> bool + WorkerCallbackSend,
    {
        match request {
            WorkerRequest::Initialize {
                model_name,
                max_context_length,
            } => {
                self.handle_initialize(&model_name, max_context_length, &mut on_response)
                    .await
            }
            WorkerRequest::Probe => {
                if let Some((crumb, action)) =
                    crate::memory_budget::apply_prior_load_death_cap_from_opfs(
                        &self.opfs_multiplexer,
                        None,
                    )
                    .await
                {
                    tracing::info!(
                        model = %crumb.model_id,
                        deaths = crumb.consecutive_deaths,
                        ?action,
                        "Applied startup OPFS load-death memory cap during Probe"
                    );
                }
                let status = CapabilityProbe::new()
                    .run_probe(&ProbeOptions::default())
                    .await;
                on_response(WorkerResponse::ProbeResult(status));
                Ok(())
            }
            WorkerRequest::Abort { request_id } => {
                self.handle_abort(request_id, &mut on_response);
                Ok(())
            }
            WorkerRequest::Generate {
                request_id,
                messages,
                max_tokens,
                temperature,
                top_p,
                top_k,
                seed,
                session_id,
                enable_thinking,
                reasoning_budget,
                client_handles_tool_calls,
            } => {
                let tool_authority = if client_handles_tool_calls {
                    ToolLoopAuthority::ClientOrchestrated
                } else {
                    ToolLoopAuthority::WorkerAutonomous
                };
                self.handle_generate(
                    request_id,
                    messages,
                    session_id.as_deref(),
                    WorkerGenerateSampling {
                        max_tokens,
                        temperature,
                        top_p,
                        top_k,
                        seed,
                        enable_thinking,
                        reasoning_budget,
                        tool_authority,
                    },
                    &mut on_response,
                    on_progress,
                )
                .await
            }
            WorkerRequest::DownloadHfModel {
                request_id,
                repo_id,
                revision,
                hf_token,
                base_url,
            } => {
                if self.model_name.as_deref() == Some(repo_id.as_str()) {
                    self.release_backend();
                } else {
                    self.close_model_opfs_handles(&repo_id);
                }
                self.handle_download(
                    request_id,
                    &repo_id,
                    revision.as_deref(),
                    hf_token.as_deref(),
                    base_url.as_deref(),
                    &mut on_response,
                )
                .await
            }
            WorkerRequest::ListCachedOpfsModels { request_id } => {
                self.handle_list_cached(request_id, &mut on_response).await
            }
            WorkerRequest::DeleteOpfsModel {
                request_id,
                repo_id,
            } => {
                if let Some(aborted_req_id) = self.abort_turn(&repo_id) {
                    tracing::debug!(
                        aborted_req_id,
                        repo = %repo_id,
                        "Aborted active download turn before deleting OPFS model"
                    );
                }
                if self.model_name.as_deref() == Some(repo_id.as_str()) {
                    self.release_backend();
                } else {
                    self.close_model_opfs_handles(&repo_id);
                }
                self.handle_delete_cached(request_id, &repo_id, &mut on_response)
                    .await
            }
            WorkerRequest::RenderMarkdown { request_id, text } => {
                Self::emit_markdown_document(request_id, &text, &mut on_response);
                Ok(())
            }
            WorkerRequest::RenderHighlightedCode {
                request_id,
                language,
                code,
            } => {
                Self::emit_highlighted_code(request_id, &language, &code, &mut on_response);
                Ok(())
            }
            WorkerRequest::ConfigSnapshot { request_id } => {
                self.handle_config_snapshot(request_id, &mut on_response)
                    .await
            }
            WorkerRequest::ConfigApplyKeyValues {
                request_id,
                entries,
            } => {
                let patches =
                    Self::parse_config_key_value_patches(request_id, entries, &mut on_response)?;
                self.apply_config_patches(request_id, &patches, &mut on_response)
                    .await
            }
            WorkerRequest::BenchKvCache {
                request_id,
                seq_lens,
                reps,
                warmup,
            } => {
                self.handle_bench_kv_cache(request_id, seq_lens, reps, warmup, &mut on_response)
                    .await
            }
        }
    }

    fn emit_markdown_document(
        request_id: u64,
        text: &str,
        on_response: &mut impl FnMut(WorkerResponse),
    ) {
        on_response(WorkerResponse::MarkdownDocument {
            request_id,
            document: flm_markdown::parse(text),
        });
    }

    fn emit_highlighted_code(
        request_id: u64,
        language: &str,
        code: &str,
        on_response: &mut impl FnMut(WorkerResponse),
    ) {
        on_response(WorkerResponse::HighlightedCode {
            request_id,
            lines: flm_markdown::highlight_source_file(language, code),
        });
    }

    pub(crate) fn close_model_opfs_handles(&self, model_name: &str) {
        if let Err(err) = self.opfs_multiplexer.close_model_files(model_name) {
            tracing::debug!(model = %model_name, error = %err, "Failed closing host multiplexer model files");
        }
        crate::storage::close_worker_handles_for_model(model_name);
    }

    /// Drops the active [`WebLocalBackend`] (if any) and deterministically closes open worker
    /// OPFS `FileSystemSyncAccessHandle` locks (`L177.B.2`, `L181.C`).
    pub fn release_backend(&mut self) {
        let prev_model = self.model_name.take();
        let prev_backend = self.backend.take();
        flm_agent::terminal::sandboxed_session::clear_shared_web_terminal_backend();
        if let Some(backend) = prev_backend {
            backend.reclaim_transient_caches();
        }
        match self.session_pinned_tools.lock() {
            Ok(mut guard) => guard.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        if let Some(ref model_id) = prev_model {
            self.close_model_opfs_handles(model_id);
        }
        if let Err(err) = self
            .opfs_multiplexer
            .close_files_matching(|key| !crate::storage::is_persistent_worker_store_key(key))
        {
            tracing::debug!(error = %err, "opfs_multiplexer model handle release skipped locked file");
        }
        crate::storage::close_unlocked_worker_handles();
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn handle_initialize(
        &mut self,
        model_name: &str,
        max_context_length: Option<usize>,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()> {
        if is_web_prompt_api_model_id(model_name) {
            self.release_backend();
            return match probe_web_prompt_api_availability().await {
                WebPromptApiAvailability::Available { .. } => {
                    self.model_name = Some(model_name.to_owned());
                    on_response(WorkerResponse::InitResult {
                        success: true,
                        error: None,
                    });
                    Ok(())
                }
                WebPromptApiAvailability::Unavailable { reason, detail } => {
                    Err(Self::report_init_failure(
                        on_response,
                        WebError::Capability(format!(
                            "os/web-prompt-api unavailable ({reason}): {detail}"
                        )),
                    ))
                }
            };
        }
        if self.model_name.as_deref() == Some(model_name)
            && let Some(existing) = &mut self.backend
            && existing.is_loaded()
        {
            existing.set_max_context_length(max_context_length);
            on_response(WorkerResponse::InitResult {
                success: true,
                error: None,
            });
            return Ok(());
        }
        self.release_backend();
        tracing::info!(
            model = %model_name,
            ?max_context_length,
            "Initializing in-browser inference worker"
        );
        let device = match self.device.as_ref().filter(|dev| !dev.is_lost()).cloned() {
            Some(existing) => existing,
            None => match WgpuDevice::new_async(WgpuDeviceOptions::default()).await {
                Ok(dev) => Arc::new(dev),
                Err(err) => {
                    return Err(Self::report_init_failure(
                        on_response,
                        WebError::Capability(format!("WebGPU initialization failed: {err}")),
                    ));
                }
            },
        };

        let is_remote_http_url =
            model_name.starts_with(HTTP_URL_PREFIX) || model_name.starts_with(HTTPS_URL_PREFIX);
        let backend = if is_remote_http_url {
            match WebLocalBackend::from_remote_http_strata_url(model_name, Arc::clone(&device)) {
                Ok(backend) => backend.with_max_context_length(max_context_length),
                Err(err) => {
                    return Err(Self::report_init_failure(
                        on_response,
                        WebError::Engine(format!("LOAD_FAILED: {err}")),
                    ));
                }
            }
        } else {
            let verified_dir = match VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(
                model_name,
                &self.opfs_multiplexer,
            )
            .await
            {
                Ok(dir) => dir,
                Err(err) => {
                    self.close_model_opfs_handles(model_name);
                    return Err(Self::report_init_failure(
                        on_response,
                        WebError::Manifest(format!("VERIFY_FAILED: {err}")),
                    ));
                }
            };

            match WebLocalBackend::from_verified_opfs_dir_with_multiplexer(
                &verified_dir,
                Arc::clone(&device),
                &self.opfs_multiplexer,
            )
            .await
            {
                Ok(backend) => backend.with_max_context_length(max_context_length),
                Err(err) => {
                    self.close_model_opfs_handles(model_name);
                    return Err(Self::report_init_failure(
                        on_response,
                        WebError::Engine(format!("LOAD_FAILED: {err}")),
                    ));
                }
            }
        };

        flm_agent::terminal::sandboxed_session::set_shared_web_terminal_backend(Arc::new(
            backend.clone(),
        ));
        self.device = Some(device);
        self.backend = Some(backend);
        self.model_name = Some(model_name.to_owned());
        on_response(WorkerResponse::InitResult {
            success: true,
            error: None,
        });
        Ok(())
    }

    fn handle_abort(&self, request_id: u64, on_response: &mut impl FnMut(WorkerResponse)) {
        if self.abort_request(request_id) {
            on_response(WorkerResponse::Finish {
                request_id,
                reason: FINISH_REASON_ABORT.to_owned(),
            });
        }
    }

    fn build_request_yield_budget(
        &self,
        request_id: u64,
        abort_flag: &Arc<AtomicBool>,
        pause_flag: &Arc<AtomicBool>,
    ) -> YieldBudget {
        let pending_ref = Arc::clone(&self.pending_requests);
        let controls_ref = Arc::clone(&self.turn_controls);
        let flag_ref = Arc::clone(abort_flag);
        YieldBudget::default_budget()
            .with_abort_flag(Arc::clone(abort_flag))
            .with_pause_flag(Arc::clone(pause_flag))
            .with_drain_handler(Arc::new(move || {
                let mut queue = match pending_ref.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let mut abort_requested = false;
                let mut remaining = VecDeque::with_capacity(queue.len());
                while let Some(pending_req) = queue.pop_front() {
                    match pending_req {
                        WorkerRequest::Abort {
                            request_id: target_id,
                        } => {
                            if target_id == request_id {
                                flag_ref.store(true, Ordering::SeqCst);
                                abort_requested = true;
                            } else {
                                let mut reg = match controls_ref.lock() {
                                    Ok(g) => g,
                                    Err(p) => p.into_inner(),
                                };
                                if let Some(other_flag) = reg.active_aborts.get(&target_id) {
                                    other_flag.store(true, Ordering::SeqCst);
                                } else {
                                    reg.pre_aborted_requests.insert(target_id);
                                }
                            }
                        }
                        other => remaining.push_back(other),
                    }
                }
                *queue = remaining;
                drop(queue);
                if abort_requested {
                    return false;
                }
                !flag_ref.load(Ordering::SeqCst)
            }))
    }

    /// Resolves and pins the session-scoped alphabetically sorted browser [`flm_agent::ToolSpec`]
    /// list for `session_key`, enforcing canonical `[tools].enabled_tools` alias filtering.
    #[must_use]
    pub fn resolve_tools_for_session(
        &self,
        session_key: &str,
        messages: &[Message],
    ) -> Vec<flm_agent::ToolSpec> {
        let enabled = self.config_engine.as_ref().map(|cfg_engine| {
            cfg_engine
                .current_snapshot()
                .config
                .tools
                .effective_tool_entries()
        });
        self.resolve_tools_for_session_with_enabled(session_key, messages, enabled.as_ref())
    }

    fn resolve_tools_for_session_with_enabled(
        &self,
        session_key: &str,
        messages: &[Message],
        enabled_entries: Option<&std::collections::BTreeMap<String, bool>>,
    ) -> Vec<flm_agent::ToolSpec> {
        let mut cache = match self.session_pinned_tools.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let resolved = cache.resolve_or_pin(session_key, messages, enabled_entries);
        drop(cache);
        resolved
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web worker closures are !Send on wasm32 single-threaded runtime"
        )
    )]
    async fn handle_generate<P>(
        &self,
        request_id: u64,
        mut messages: Vec<Message>,
        explicit_session_id: Option<&str>,
        sampling: WorkerGenerateSampling,
        on_response: &mut impl FnMut(WorkerResponse),
        mut on_progress: P,
    ) -> Result<()>
    where
        P: FnMut(usize, usize) -> bool,
    {
        let WorkerGenerateSampling {
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            enable_thinking,
            reasoning_budget,
            tool_authority,
        } = sampling;
        if self
            .model_name
            .as_deref()
            .is_some_and(is_web_prompt_api_model_id)
        {
            let (abort_flag, _pause_flag, was_pre_aborted) =
                self.register_request_controls(request_id);
            if was_pre_aborted {
                self.unregister_request_controls(request_id);
                on_response(WorkerResponse::Finish {
                    request_id,
                    reason: FINISH_REASON_ABORT.to_owned(),
                });
                return Ok(());
            }
            let res = stream_web_prompt_api_completion(
                &messages,
                temperature,
                max_tokens,
                &abort_flag,
                |delta| {
                    on_response(WorkerResponse::TokenChunk {
                        request_id,
                        text: delta,
                        is_reasoning: false,
                    });
                },
            )
            .await;
            self.unregister_request_controls(request_id);
            return match res {
                Ok(_full) => {
                    let reason = if abort_flag.load(Ordering::Acquire) {
                        FINISH_REASON_ABORT
                    } else {
                        FINISH_REASON_STOP
                    };
                    on_response(WorkerResponse::Finish {
                        request_id,
                        reason: reason.to_owned(),
                    });
                    Ok(())
                }
                Err(err) => Err(Self::report_request_failure(on_response, request_id, err)),
            };
        }
        let Some(active_backend) = self.backend.clone() else {
            return Err(Self::report_request_failure(
                on_response,
                request_id,
                WebError::EngineNotInitialised {
                    missing: EngineComponent::Device,
                },
            ));
        };
        if !active_backend.is_loaded() {
            return Err(Self::report_request_failure(
                on_response,
                request_id,
                WebError::EngineNotInitialised {
                    missing: EngineComponent::Engine,
                },
            ));
        }

        let (abort_flag, pause_flag, was_pre_aborted) = self.register_request_controls(request_id);
        if was_pre_aborted {
            self.unregister_request_controls(request_id);
            on_response(WorkerResponse::Finish {
                request_id,
                reason: FINISH_REASON_ABORT.to_owned(),
            });
            return Ok(());
        }

        let mut budget = self.build_request_yield_budget(request_id, &abort_flag, &pause_flag);
        let worker_session_id =
            derive_worker_session_id(self.model_name.as_deref(), explicit_session_id, request_id);
        let mut effective_top_k = top_k.filter(|&k| k > 0);
        let mut effective_seed = seed;
        let enabled_tools = if let Some(ref cfg_engine) = self.config_engine {
            let cfg_snap = cfg_engine.current_snapshot();
            tool_loop::prepend_active_preset_system_prompt(&cfg_snap.config, &mut messages);
            if effective_top_k.is_none() {
                effective_top_k = cfg_snap.config.sampling.top_k.filter(|&k| k > 0);
            }
            if effective_seed.is_none() {
                effective_seed = cfg_snap.config.sampling.seed;
            }
            Some(cfg_snap.config.tools.effective_tool_entries())
        } else {
            None
        };
        let tools = self.resolve_tools_for_session_with_enabled(
            worker_session_id.as_str(),
            &messages,
            enabled_tools.as_ref(),
        );
        let effective_reasoning_budget = reasoning_budget.map(|budget_u32| {
            usize::try_from(budget_u32).unwrap_or_else(|err| {
                tracing::debug!(
                    budget = budget_u32,
                    error = %err,
                    "reasoning_budget exceeded usize::MAX; clamping"
                );
                usize::MAX
            })
        });
        let gen_req = GenerateRequest {
            messages,
            temperature,
            top_p,
            repetition_penalty: None,
            top_k: effective_top_k,
            min_p: None,
            enable_thinking,
            reasoning_budget: effective_reasoning_budget,
            max_tokens: max_tokens.map(TokenCount::new),
            session_id: Some(worker_session_id),
            priority: RunPriority::Interactive,
            mode: SessionExecutionMode::Standard,
            partial_token_ids: None,
            seed: effective_seed,
            tools,
            tool_choice: None,
            grammar_schema: None,
        };
        let generation_result = Self::execute_generation_async_with_budget(
            &active_backend,
            WorkerTurnExecCtx {
                request_id,
                tool_authority,
                abort_flag: &abort_flag,
            },
            gen_req,
            &mut budget,
            &mut on_progress,
            on_response,
        )
        .await;
        self.unregister_request_controls(request_id);
        generation_result
    }

    /// Executes completed structured browser [`ToolCallDelta`]s via [`crate::terminal::dispatch_web_terminal_rpc`] (`L173`, `Wave 3D`).
    #[must_use]
    pub fn execute_parsed_browser_tool_calls(
        request_id: u64,
        tool_calls: &[ToolCallDelta],
    ) -> Vec<String> {
        tool_loop::execute_parsed_browser_tool_calls_with_abort(request_id, tool_calls, None)
    }

    async fn execute_generation_async_with_budget<P>(
        backend: &WebLocalBackend,
        exec_ctx: WorkerTurnExecCtx<'_>,
        mut loop_req: GenerateRequest,
        budget: &mut YieldBudget,
        on_progress: &mut P,
        on_response: &mut impl FnMut(WorkerResponse),
    ) -> Result<()>
    where
        P: FnMut(usize, usize) -> bool,
    {
        let request_id = exec_ctx.request_id;
        let abort_flag = exec_ctx.abort_flag;
        let client_handles_tool_calls =
            exec_ctx.tool_authority == ToolLoopAuthority::ClientOrchestrated;
        flm_agent::terminal::sandboxed_session::clear_shared_web_terminal_turn_taint();
        let mut loop_detector = LoopDetector::new();
        let mut finish_reason = FINISH_REASON_STOP;
        for step in 0..MAX_WORKER_TOOL_LOOP_STEPS {
            if abort_flag.load(Ordering::Acquire) {
                finish_reason = FINISH_REASON_ABORT;
                break;
            }
            worker_control::append_shared_terminal_wakeups(
                request_id,
                step,
                &mut loop_req.messages,
            );
            let mut step_text = String::new();
            let mut repetition_detector = flm_agent::agent_loop::TextRepetitionDetector::new();
            let mut repetition_stopped = false;
            let mut handle = backend
                .execute_generation_pipeline_streaming_unbuffered(
                    &loop_req,
                    budget,
                    &mut *on_progress,
                    |ev| {
                        if abort_flag.load(Ordering::Acquire) || repetition_stopped {
                            return false;
                        }
                        match ev {
                            TokenEvent::Content(text) => {
                                step_text.push_str(&text);
                                let hit = repetition_detector.push(&text);
                                on_response(WorkerResponse::TokenChunk {
                                    request_id,
                                    text,
                                    is_reasoning: false,
                                });
                                if hit.is_some() {
                                    repetition_stopped = true;
                                    return false;
                                }
                            }
                            TokenEvent::Reasoning(text) => {
                                let hit = repetition_detector.push(&text);
                                on_response(WorkerResponse::TokenChunk {
                                    request_id,
                                    text,
                                    is_reasoning: true,
                                });
                                if hit.is_some() {
                                    repetition_stopped = true;
                                    return false;
                                }
                            }
                            _ => {}
                        }
                        !abort_flag.load(Ordering::Acquire)
                    },
                )
                .await?;

            if abort_flag.load(Ordering::Acquire) || (handle.is_aborted() && !repetition_stopped) {
                handle.abort();
                on_response(WorkerResponse::Finish {
                    request_id,
                    reason: FINISH_REASON_ABORT.to_owned(),
                });
                return Ok(());
            }

            let completed_calls: Vec<ToolCallDelta> = handle
                .take_tool_calls()
                .into_iter()
                .filter(|c| c.is_complete && c.name.is_some())
                .collect();
            if completed_calls.is_empty() || repetition_stopped {
                if !repetition_stopped
                    && step + 1 < MAX_WORKER_TOOL_LOOP_STEPS
                    && worker_control::continue_with_post_step_wakeups(
                        request_id,
                        step,
                        &step_text,
                        &mut loop_req.messages,
                    )
                {
                    continue;
                }
                finish_reason = FINISH_REASON_STOP;
                break;
            }

            if tool_loop::should_delegate_tool_calls_to_client(
                client_handles_tool_calls,
                &completed_calls,
                cfg!(target_arch = "wasm32"),
            ) {
                let calls = tool_loop::to_worker_tool_call_items(request_id, &completed_calls);
                if !calls.is_empty() {
                    on_response(WorkerResponse::ToolCalls { request_id, calls });
                    on_response(WorkerResponse::Finish {
                        request_id,
                        reason: FINISH_REASON_TOOL_CALLS.to_owned(),
                    });
                    return Ok(());
                }
            }

            if let Some(reason) = tool_loop::process_step_tool_calls(
                tool_loop::ToolLoopStepContext { request_id, step },
                step_text,
                &completed_calls,
                abort_flag,
                &mut loop_detector,
                &mut loop_req.messages,
            ) {
                finish_reason = reason;
                break;
            }
        }

        let final_reason = if abort_flag.load(Ordering::Acquire) {
            FINISH_REASON_ABORT
        } else {
            finish_reason
        };
        on_response(WorkerResponse::Finish {
            request_id,
            reason: final_reason.to_owned(),
        });
        Ok(())
    }
}
