//! Full-stack Embedded Agent SDK (`flm_chat::sdk`).
//!
//! Combines `flm_agent::sdk` (`Agent`, `AgentBuilder`, `AgyBridge`, `#[llm_tool]`, `Hooks`,
//! `PolicyRule`) with native local GPU/CPU weight loading (`flm-engine` + `flm-runtime`),
//! automatic Hugging Face Hub model downloading (`flm-get`), and [`crate::ChatApp::from_model_spec`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{Arc, OnceLock},
    time::Duration,
};

pub use flm_agent::sdk::{
    ANTHROPIC_MESSAGES_URL, Agent, AgentBehavior, AgentBuilder, AgentConfig, AgentConfigBuilder,
    AgentHandle, AgentId, AgyBridge, AgyBridgeBuilder, AskUserHandler, AsyncAskUserHandler, Audio,
    AvailableTool, BackendLogLevel, BudgetConfig, BuiltinTools, CANDIDATE_LOCAL_PROXY_PORTS,
    CapabilitiesConfig, CapabilitiesConfigBuilder, ChatResponseHandle, ChatResult,
    CompactionConfig, ComputeDevicePreference, Content, ContentPrimitive, ContextCategoryKind,
    ContextDrilldownDetail, ContextInspectorReport, ContextItemTokenUsage, ContextSegmentSlice,
    ContextTurnTokenUsage, ContextVisualization, ConversationMessage, CustomBackendSpec,
    DEFAULT_COMPACTION_TOKEN_THRESHOLD, DEFAULT_LOCAL_PROXY_URL, DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_REMOTE_CONTEXT_LENGTH, Document, ENV_LOCAL_PROXY_URLS, EmbeddedAgent, Error,
    FailoverBackend, GEMINI_V1BETA_BASE_URL, GeminiConfig, GenerationConfig, HookCallback,
    HookEntry, HookPoint, HookResult, HookSet, Hooks, HubModelSpec, Image, InlineSkill,
    IntoAgentTools, JsonSchema, LocalModelSpec, McpServer, McpSseServer, McpStdioServer,
    McpStreamableHttpServer, MessageRole, Modality, ModalityTokenCount, ModelBackendLoader,
    ModelConfig, ModelEntry, ModelSpec, OPENAI_CHAT_COMPLETIONS_URL, OnCompactionContext,
    OnInteractionContext, OnSessionEndContext, OnSessionStartContext, OnToolErrorContext,
    PROXY_MANAGED_AUTH_SENTINEL, PolicyDecision, PolicyRule, PolicySet, PostToolCallContext,
    PostTurnContext, PreToolCallContext, PreToolCallDecideContext, PreTurnContext, RemoteModelSpec,
    RemoteProtocol, ResponseEvent, RetryConfig, RunCommandConfig, RuntimeConfig, SdkAgentConfig,
    SdkRemoteBackend, ServiceTier, SessionContext, SessionContinuationMode, Step, StopArgs,
    StopDecision, StopHookResult, StopReason, StreamChunk, SubagentConfig, SubagentSkillsConfig,
    SystemInstructionSection, SystemInstructions, ThinkingLevel, ToolErrorContext,
    ToolExecutionTraceLog, ToolSource, TriggerConfig, TriggerEntry, TriggerSet, UsageMetadata,
    Video, WorkflowProgress, ask_user, config, confirm_run_command, content,
    discover_healthy_local_proxy, env_var, error, format_bytes_compact, hooks,
    is_permanent_model_error, llm_prompt, llm_resource, llm_tool, load_dotenv, mcp, policies,
    prelude, probe_local_proxy_port, register_model_backend_loader,
    registered_model_backend_loader, resolve_model_spec_with_fallbacks, resolve_single_model_spec,
    safe_defaults, streaming, strip_custom_model_prefix, tools, triggers,
};

#[cfg(not(target_arch = "wasm32"))]
use crate::{ChatApp, ChatConfig, ChatError, DEFAULT_MODEL_NAME, ModelStatus};

/// Default models directory relative to `~/.local/share/flm/models` when `HubModelSpec::cache_dir` is omitted.
pub const DEFAULT_HUB_CACHE_SUBDIR: &str = ".local/share/flm/models";

const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";
#[cfg(not(target_arch = "wasm32"))]
const FILE_CONFIG_JSON: &str = "config.json";
#[cfg(not(target_arch = "wasm32"))]
const URI_PREFIX_OLLAMA: &str = "ollama://";
#[cfg(not(target_arch = "wasm32"))]
const SAFETENSORS_EXT: &str = ".safetensors";
#[cfg(not(target_arch = "wasm32"))]
const PART_FILE_EXT: &str = ".part";

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HubNetworkDownloadPolicy {
    AllowNetworkDownload,
    OfflineLocalOnly,
}

/// Default [`ModelBackendLoader`] backed by `flm-engine` + `flm-runtime` (local weights),
/// `flm-get` (Hugging Face Hub downloads), and [`crate::RemoteHttpBackend`] (remote SSE).
#[derive(Debug, Clone, Default)]
pub struct ChatModelBackendLoader;

impl ModelBackendLoader for ChatModelBackendLoader {
    fn load_backend<'a>(
        &'a self,
        spec: &'a ModelSpec,
    ) -> Pin<
        Box<dyn Future<Output = Result<Arc<dyn flm_agent::InferenceBackend>, String>> + Send + 'a>,
    > {
        Box::pin(async move { load_model_backend(spec).await })
    }
}

/// Installs [`ChatModelBackendLoader`] as the process-wide [`ModelBackendLoader`] so that
/// [`Agent::builder()`] and [`AgyBridge`] can load [`ModelSpec::LocalPath`] and [`ModelSpec::Hub`]
/// directly in code.
pub fn install_default_model_loader() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        register_model_backend_loader(Arc::new(ChatModelBackendLoader));
    });
}

/// Creates a new [`AgentBuilder`] with [`ChatModelBackendLoader`] automatically installed so
/// `.local_model_path(...)` and `.hub_model(...)` work with zero manual setup.
#[must_use]
pub fn agent_builder() -> AgentBuilder {
    install_default_model_loader();
    Agent::builder()
}

/// Creates a new [`AgyBridgeBuilder`] with [`ChatModelBackendLoader`] automatically installed so
/// [`ModelSpec::LocalPath`] and [`ModelSpec::Hub`] work with zero manual setup.
#[must_use]
pub fn bridge_builder() -> AgyBridgeBuilder {
    install_default_model_loader();
    AgyBridge::builder()
}

/// Loads any [`ModelSpec`] (`LocalPath`, `Hub`, `Remote`, or `Backend`) into a ready
/// `Arc<dyn InferenceBackend>`.
///
/// Automatically installs [`ChatModelBackendLoader`] on first call.
///
/// # Errors
/// Returns an error string if weight downloading, local GPU/CPU engine loading, or remote transport
/// configuration fails.
pub async fn load_model_backend(
    spec: &ModelSpec,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    install_default_model_loader();
    #[cfg(not(target_arch = "wasm32"))]
    {
        load_model_backend_with_policy(spec, &[], HubNetworkDownloadPolicy::AllowNetworkDownload)
            .await
    }
    #[cfg(target_arch = "wasm32")]
    {
        let result = match spec {
            ModelSpec::Backend(custom) => Ok(Arc::clone(&custom.backend)),
            ModelSpec::Remote(remote_spec) => Ok(build_chat_remote_backend(remote_spec)),
            ModelSpec::LocalPath(local_spec) => Err(format!(
                "filesystem local model path '{}' is not supported on wasm32",
                local_spec.path.display()
            )),
            ModelSpec::Hub(hub_spec) => Err(format!(
                "Hub filesystem model download for '{}' requires non-wasm32 target",
                hub_spec.repo_or_alias
            )),
        };
        std::future::ready(result).await
    }
}

/// Synchronously loads `spec` without performing any network downloads from Hugging Face or Ollama.
///
/// Checks `extra_models_dirs` (such as `<store_dir>/models`) before the standard Hub cache
/// directory and requires verified local weight files (never accepting a bare `config.json`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_model_spec_sync_offline_only(
    spec: &ModelSpec,
    extra_models_dirs: &[PathBuf],
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    if let ModelSpec::Backend(custom) = spec {
        return Ok(Arc::clone(&custom.backend));
    }
    let spec_cloned = spec.clone();
    let dirs_cloned = extra_models_dirs.to_vec();
    let join_res = std::thread::scope(|s| {
        s.spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|err| err.to_string())?;
            rt.block_on(load_model_backend_with_policy(
                &spec_cloned,
                &dirs_cloned,
                HubNetworkDownloadPolicy::OfflineLocalOnly,
            ))
        })
        .join()
    });
    match join_res {
        Ok(res) => res,
        Err(_panic) => Err("Tier 1 offline model mount worker thread panicked".to_owned()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_model_backend_with_policy(
    spec: &ModelSpec,
    extra_models_dirs: &[PathBuf],
    download_policy: HubNetworkDownloadPolicy,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    match spec {
        ModelSpec::Backend(custom) => Ok(Arc::clone(&custom.backend)),
        ModelSpec::Remote(remote_spec) => Ok(build_chat_remote_backend(remote_spec)),
        ModelSpec::LocalPath(local_spec) => {
            if download_policy == HubNetworkDownloadPolicy::OfflineLocalOnly
                && local_spec.path.is_dir()
                && !dir_has_installed_weight_files(&local_spec.path)
            {
                return Err(format!(
                    "local model directory '{}' does not contain verified weight files (offline-only background mode refuses download)",
                    local_spec.path.display()
                ));
            }
            #[cfg(feature = "local-inference")]
            {
                load_local_spec_backend(local_spec).await
            }
            #[cfg(not(feature = "local-inference"))]
            {
                err_local_inference_disabled(local_spec)
            }
        }
        ModelSpec::Hub(hub_spec) => {
            load_hub_spec_backend_with_policy(hub_spec, extra_models_dirs, download_policy).await
        }
    }
}

fn build_chat_remote_backend(
    remote_spec: &RemoteModelSpec,
) -> Arc<dyn flm_agent::InferenceBackend> {
    let idle_ms = remote_spec.idle_timeout_ms.max(500);
    let connect_dur = Duration::from_millis(remote_spec.connect_timeout_ms.max(100));
    let idle_dur = Duration::from_millis(idle_ms);
    let transport = Arc::new(
        crate::remote_transport::ReqwestTransport::new()
            .with_connect_timeout(connect_dur)
            .with_chunk_idle_timeout(idle_dur),
    );
    let protocol = match remote_spec.protocol {
        RemoteProtocol::Auto => crate::remote_providers::ApiProviderProtocol::Auto,
        RemoteProtocol::OpenAiCompatible => {
            crate::remote_providers::ApiProviderProtocol::OpenAiCompatible
        }
        RemoteProtocol::GeminiNative => crate::remote_providers::ApiProviderProtocol::GeminiNative,
        RemoteProtocol::AnthropicMessages => {
            crate::remote_providers::ApiProviderProtocol::AnthropicMessages
        }
    };
    let retry_policy = crate::remote_transport::RetryPolicy {
        stream_chunk_idle_timeout_ms: idle_ms,
        ..crate::remote_transport::RetryPolicy::default()
    };
    let mut backend = crate::remote_transport::RemoteHttpBackend::new(
        remote_spec.endpoint_url.clone(),
        remote_spec.model_id.clone(),
        transport,
    )
    .with_protocol(protocol)
    .with_retry_policy(retry_policy);
    if let Some(flm_mode) = remote_spec.flm_serve {
        backend = backend.with_flm_serve_mode(flm_mode);
    }
    if let Some(key) = remote_spec.resolve_api_key() {
        backend = backend.with_api_key(key);
    }
    Arc::new(backend)
}

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
async fn load_local_spec_backend(
    local_spec: &LocalModelSpec,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    let path = local_spec.path.clone();
    if !path.exists() {
        return Err(format!(
            "local model path does not exist: '{}'",
            path.display()
        ));
    }
    let resolved_id = local_spec.resolved_model_id();
    let device_pref = match local_spec.device {
        ComputeDevicePreference::Auto => flm_engine::device::DevicePreference::Auto,
        ComputeDevicePreference::Vulkan => flm_engine::device::DevicePreference::Vulkan,
        ComputeDevicePreference::Wgpu => flm_engine::device::DevicePreference::Wgpu,
        ComputeDevicePreference::Cpu => flm_engine::device::DevicePreference::Cpu,
    };
    let ctx_override = local_spec.context_length.map(|c| c as usize);
    let slots_override = local_spec.max_slots;

    tokio::task::spawn_blocking(move || {
        load_local_dir_blocking(
            &path,
            &resolved_id,
            device_pref,
            ctx_override,
            slots_override,
        )
    })
    .await
    .map_err(|join_err| format!("local model load worker panicked: {join_err}"))?
}

#[cfg(all(not(target_arch = "wasm32"), not(feature = "local-inference")))]
fn err_local_inference_disabled(
    local_spec: &LocalModelSpec,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    Err(format!(
        "local model '{}' requires flm-chat `local-inference` feature; use ModelSpec::Remote or enable `local-inference`",
        local_spec.path.display()
    ))
}

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
fn load_local_dir_blocking(
    model_dir: &Path,
    resolved_model_id: &str,
    device_pref: flm_engine::device::DevicePreference,
    context_override: Option<usize>,
    slots_override: Option<usize>,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    let device = flm_engine::device::select_compute_device(device_pref)
        .map_err(|e| format!("failed initializing compute device ({device_pref:?}): {e}"))?;
    let mut engine = flm_engine::Engine::load(device, model_dir).map_err(|e| {
        format!(
            "failed loading model weights from '{}': {e}",
            model_dir.display()
        )
    })?;
    if matches!(device_pref, flm_engine::device::DevicePreference::Cpu) {
        engine.force_cpu = true;
    }

    let mem_cfg = flm_engine::load_memory_config_from_dir(model_dir);
    let mut shape = flm_common::SessionShape::from_memory_config(&mem_cfg);
    if let Some(ctx_len) = context_override {
        shape.max_context_tokens = ctx_len;
    }
    let mut plan = engine.derive_execution_plan(&shape).map_err(|e| {
        format!(
            "failed deriving execution plan for '{}': {e}",
            model_dir.display()
        )
    })?;
    if let Some(slots) = slots_override {
        plan.slot_pool_size = slots.max(1);
    }
    if let Err(err) = engine.preload_gpu() {
        tracing::warn!(
            path = %model_dir.display(),
            error = %err,
            "preload_gpu warning during SDK local model load"
        );
    }
    let mut options = flm_runtime::config::RuntimeOptions::from_plan(&plan);
    options.state_tiering.spill_dir = Some(
        flm_config::security::resolve_writable_temp_dir().join(flm_runtime::SESSION_SPILL_DIR_NAME),
    );
    let local_backend = flm_runtime::backend::LocalBackend::from_engine(Arc::new(engine), options)
        .map_err(|e| {
            format!(
                "failed starting LocalBackend runtime for '{}': {e}",
                model_dir.display()
            )
        })?
        .with_model_id(resolved_model_id);
    Ok(Arc::new(local_backend))
}

/// Resolves the Hugging Face Hub models cache directory for `hub_spec`.
///
/// Checks `HubModelSpec::cache_dir`, `FLM_MODELS_DIR`, and [`flm_config::security::resolve_home_dir`]
/// (`HOME`, `USERPROFILE` on Windows, and configured mobile fallback home directories).
#[must_use]
pub fn resolve_hub_cache_dir(hub_spec: &HubModelSpec) -> PathBuf {
    hub_spec
        .cache_dir
        .clone()
        .or_else(|| std::env::var_os(ENV_FLM_MODELS_DIR).map(PathBuf::from))
        .unwrap_or_else(|| flm_config::security::resolve_home_dir().join(DEFAULT_HUB_CACHE_SUBDIR))
}

#[cfg(not(target_arch = "wasm32"))]
fn dir_has_primary_gguf_file(dir: &Path) -> bool {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "Failed reading Hub cache dir for GGUF probe");
            return false;
        }
    };
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                let path = entry.path();
                if path.is_file()
                    && let Some(name) = path.file_name().and_then(|n| n.to_str())
                    && flm_get::is_gguf_file(name)
                    && !flm_get::is_mmproj_file(name)
                {
                    return true;
                }
            }
            Err(err) => {
                tracing::trace!(path = %dir.display(), error = %err, "Skipping unreadable entry in Hub cache dir");
            }
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn build_sdk_hub_client(hub_spec: &HubModelSpec) -> Result<flm_get::HubClient, String> {
    let mut hub_cfg = flm_get::HubClientConfig::default();
    if let Some(ref tok_env) = hub_spec.token_env {
        hub_cfg = hub_cfg
            .with_token_from_env(tok_env)
            .map_err(|e| format!("failed reading Hub token env '{tok_env}': {e}"))?;
    }
    if let Some(ref ep) = hub_spec.endpoint {
        hub_cfg = hub_cfg
            .with_endpoint(ep)
            .map_err(|e| format!("invalid Hub mirror endpoint '{ep}': {e}"))?;
    }
    Ok(flm_get::HubClient::with_config(hub_cfg))
}

#[cfg(not(target_arch = "wasm32"))]
fn dir_has_installed_weight_files(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join(crate::FILE_DOWNLOADING_MARKER).exists()
        || dir.join(crate::FILE_FAILED_MARKER).exists()
    {
        return false;
    }
    if flm_get::is_strata_pack_dir(dir) {
        return flm_get::inspect_local_strata_pack(dir)
            .is_some_and(|summary| summary.is_complete());
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(
                path = %dir.display(),
                error = %err,
                "Failed reading model directory for weight verification"
            );
            return false;
        }
    };
    let mut has_primary_gguf = false;
    let mut has_safetensors = false;
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let lower = name.to_ascii_lowercase();
                if lower.ends_with(PART_FILE_EXT) {
                    return false;
                }
                if flm_get::is_gguf_file(name) && !flm_get::is_mmproj_file(name) {
                    has_primary_gguf = true;
                }
                if lower.ends_with(SAFETENSORS_EXT) {
                    has_safetensors = true;
                }
            }
            Err(err) => {
                tracing::trace!(
                    path = %dir.display(),
                    error = %err,
                    "Skipping unreadable entry during weight verification"
                );
            }
        }
    }
    let has_config =
        dir.join(FILE_CONFIG_JSON).is_file() || dir.join(crate::FILE_MODEL_SPEC).is_file();
    has_primary_gguf || (has_config && has_safetensors)
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_installed_local_hub_dir(
    search_roots: &[PathBuf],
    primary_folder: &str,
    repo_or_alias: &str,
    require_gguf_only: bool,
) -> Option<PathBuf> {
    let mut folder_candidates = Vec::new();
    let trimmed_primary = primary_folder.trim();
    if !trimmed_primary.is_empty() {
        folder_candidates.push(trimmed_primary.to_owned());
    }
    for alias_cand in flm_get::candidate_folder_names(repo_or_alias) {
        if !folder_candidates
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&alias_cand))
        {
            folder_candidates.push(alias_cand);
        }
    }
    let matches_dir = |candidate: &Path| -> bool {
        if require_gguf_only {
            dir_has_primary_gguf_file(candidate)
        } else {
            dir_has_installed_weight_files(candidate)
        }
    };
    for root in search_roots {
        if !root.is_dir() {
            continue;
        }
        for folder in &folder_candidates {
            if Path::new(folder).components().any(|comp| {
                matches!(
                    comp,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            }) {
                continue;
            }
            let direct = root.join(folder);
            if matches_dir(&direct) {
                return Some(direct);
            }
        }
        let entries = match std::fs::read_dir(root) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(
                    root = %root.display(),
                    error = %err,
                    "Skipping unreadable local models root"
                );
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::trace!(
                        root = %root.display(),
                        error = %err,
                        "Skipping unreadable entry in local models root"
                    );
                    continue;
                }
            };
            let path = entry.path();
            if let Some(dir_name) = path.file_name().and_then(|n| n.to_str())
                && folder_candidates
                    .iter()
                    .any(|cand| dir_name.eq_ignore_ascii_case(cand))
                && matches_dir(&path)
            {
                return Some(path);
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn format_search_roots(roots: &[PathBuf]) -> String {
    roots
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_hub_spec_backend_with_policy(
    hub_spec: &HubModelSpec,
    extra_models_dirs: &[PathBuf],
    download_policy: HubNetworkDownloadPolicy,
) -> Result<Arc<dyn flm_agent::InferenceBackend>, String> {
    if !cfg!(feature = "local-inference") {
        return Err(format!(
            "Hub model '{}' requires flm-chat `local-inference` feature; use ModelSpec::Remote or enable `local-inference`",
            hub_spec.repo_or_alias
        ));
    }
    let cache_dir = resolve_hub_cache_dir(hub_spec);
    let mut search_roots = Vec::with_capacity(extra_models_dirs.len() + 1);
    for dir in extra_models_dirs {
        if !search_roots.iter().any(|existing| existing == dir) {
            search_roots.push(dir.clone());
        }
    }
    if !search_roots.iter().any(|existing| existing == &cache_dir) {
        search_roots.push(cache_dir.clone());
    }

    let model_dir = if hub_spec.repo_or_alias.trim().starts_with(URI_PREFIX_OLLAMA) {
        let uri = flm_get::ModelSourceUri::parse(&hub_spec.repo_or_alias)
            .map_err(|e| format!("invalid Ollama model URI '{}': {e}", hub_spec.repo_or_alias))?;
        let model_ref = flm_get::OllamaModelRef::from_uri(&uri)
            .map_err(|e| format!("invalid Ollama model URI '{}': {e}", hub_spec.repo_or_alias))?;
        let local_folder = model_ref.local_dir_name();
        if let Some(existing_dir) = resolve_installed_local_hub_dir(
            &search_roots,
            &local_folder,
            &hub_spec.repo_or_alias,
            true,
        ) {
            existing_dir
        } else {
            if download_policy == HubNetworkDownloadPolicy::OfflineLocalOnly {
                return Err(format!(
                    "model '{}' is not installed locally (searched: {}); offline-only background mode refuses network download",
                    hub_spec.repo_or_alias,
                    format_search_roots(&search_roots)
                ));
            }
            std::fs::create_dir_all(&cache_dir).map_err(|e| {
                format!(
                    "failed creating Hub cache directory '{}': {e}",
                    cache_dir.display()
                )
            })?;
            let candidate_dir = cache_dir.join(local_folder);
            let client = build_sdk_hub_client(hub_spec)?;
            flm_get::pull_ollama_model(&client, &uri, &candidate_dir)
                .await
                .map_err(|e| {
                    format!(
                        "failed pulling Ollama model '{}': {e}",
                        hub_spec.repo_or_alias
                    )
                })?;
            candidate_dir
        }
    } else {
        let (source, requested_quant) =
            flm_get::hub::split_hf_source_and_quant(&hub_spec.repo_or_alias).map_err(|e| {
                format!(
                    "invalid Hugging Face Hub repository or alias '{}': {e}",
                    hub_spec.repo_or_alias
                )
            })?;
        let is_short_alias =
            !hub_spec.repo_or_alias.contains('/') && !hub_spec.repo_or_alias.contains(':');
        let folder_override = is_short_alias.then_some(hub_spec.repo_or_alias.as_str());
        let folder_name = folder_override.unwrap_or_else(|| source.repo_id.folder_name());

        if let Some(existing_dir) = resolve_installed_local_hub_dir(
            &search_roots,
            folder_name,
            &hub_spec.repo_or_alias,
            false,
        ) {
            existing_dir
        } else {
            if download_policy == HubNetworkDownloadPolicy::OfflineLocalOnly {
                return Err(format!(
                    "model '{}' is not installed locally with verified weights (searched: {}); offline-only background mode refuses network download",
                    hub_spec.repo_or_alias,
                    format_search_roots(&search_roots)
                ));
            }
            std::fs::create_dir_all(&cache_dir).map_err(|e| {
                format!(
                    "failed creating Hub cache directory '{}': {e}",
                    cache_dir.display()
                )
            })?;
            let client = build_sdk_hub_client(hub_spec)?;
            let (downloaded_dir, _selected_gguf) = client
                .download_model_with_quant_cancel(
                    &source,
                    requested_quant.as_deref(),
                    &cache_dir,
                    folder_override,
                    flm_get::DownloadCancel::never(),
                    |_prog| {},
                )
                .await
                .map_err(|e| {
                    format!(
                        "failed downloading model '{}' from Hugging Face Hub: {e}",
                        hub_spec.repo_or_alias
                    )
                })?;
            downloaded_dir
        }
    };

    let local_spec = LocalModelSpec {
        path: model_dir,
        model_id: Some(hub_spec.repo_or_alias.clone()),
        architecture: None,
        device: hub_spec.device,
        context_length: hub_spec.context_length,
        max_slots: hub_spec.max_slots,
        generation: hub_spec.generation.clone(),
    };
    #[cfg(feature = "local-inference")]
    {
        load_local_spec_backend(&local_spec).await
    }
    #[cfg(not(feature = "local-inference"))]
    {
        err_local_inference_disabled(&local_spec)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ChatApp {
    /// Opens a full [`ChatApp`] directly from a [`ChatConfig`] and a programmatic [`ModelSpec`]
    /// (`ModelSpec::local_path`, `ModelSpec::hub`, `ModelSpec::remote`, `ModelSpec::openai`,
    /// `ModelSpec::gemini`, `ModelSpec::anthropic`, or `ModelSpec::backend`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading the model backend or opening the store fails.
    pub async fn from_model_spec(config: ChatConfig, spec: ModelSpec) -> Result<Self, ChatError> {
        install_default_model_loader();
        let model_id = spec.model_id();
        let backend = load_model_backend(&spec)
            .await
            .map_err(|details| ChatError::Internal { details })?;
        let app = Self::open(config, backend).await?;
        let target_model_id = if model_id.is_empty() {
            DEFAULT_MODEL_NAME
        } else {
            model_id.as_str()
        };
        app.set_model_status(target_model_id, ModelStatus::Ready, None)
            .await;
        Ok(app)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    const SUBPROC_FLAG_ENV: &str = "FLM_L177_A1_USERPROFILE_CHILD";
    const FAKE_USERPROFILE_VALUE: &str = "/tmp/flm_l177_a1_fake_windows_userprofile";

    #[test]
    fn resolve_hub_cache_dir_uses_userprofile_when_home_unset()
    -> Result<(), Box<dyn std::error::Error>> {
        if std::env::var_os(SUBPROC_FLAG_ENV).is_some() {
            let spec = HubModelSpec::new("qwen3.5-4b");
            let resolved = resolve_hub_cache_dir(&spec);
            assert_eq!(
                resolved,
                PathBuf::from(FAKE_USERPROFILE_VALUE).join(DEFAULT_HUB_CACHE_SUBDIR)
            );
            return Ok(());
        }
        let exe = std::env::current_exe()?;
        let output = std::process::Command::new(exe)
            .arg("--exact")
            .arg("sdk::tests::resolve_hub_cache_dir_uses_userprofile_when_home_unset")
            .arg("--nocapture")
            .env(SUBPROC_FLAG_ENV, "1")
            .env_remove("HOME")
            .env_remove(ENV_FLM_MODELS_DIR)
            .env("USERPROFILE", FAKE_USERPROFILE_VALUE)
            .output()?;
        assert!(
            output.status.success(),
            "child test failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[cfg(not(feature = "local-inference"))]
    #[tokio::test]
    async fn pure_agent_mode_rejects_local_specs_and_runs_custom_backend()
    -> Result<(), Box<dyn std::error::Error>> {
        let local_err = load_model_backend(&ModelSpec::local_path("/nonexistent/model.gguf"))
            .await
            .err()
            .ok_or("expected local_path to fail without local-inference")?;
        assert!(
            local_err.contains("local-inference"),
            "expected actionable local-inference hint, got: {local_err}"
        );

        let hub_err = load_model_backend(&ModelSpec::hub("qwen3.5-4b"))
            .await
            .err()
            .ok_or("expected hub spec to fail without local-inference")?;
        assert!(
            hub_err.contains("local-inference"),
            "expected actionable local-inference hint for Hub spec, got: {hub_err}"
        );

        let dir = tempfile::tempdir()?;
        let cfg = ChatConfig::new(dir.path().join("store"));
        let backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(crate::MockBackend::new(
            vec!["pure-agent ok".to_owned()],
            4_096,
        ));
        let app = ChatApp::from_model_spec(cfg, ModelSpec::backend(backend)).await?;
        let conv_id = app
            .create_conversation(crate::types::PresetId::assistant())
            .await?;
        let mut stream = app
            .send(conv_id.clone(), crate::types::UserInput::text("ping"))
            .await?;
        let mut streamed_text = String::new();
        let mut observed_events = Vec::new();
        while let Some(ev) = stream.next().await {
            if let crate::ChatEvent::Delta { ref text } = ev {
                streamed_text.push_str(text);
            }
            observed_events.push(ev);
        }
        assert!(
            streamed_text.contains("pure-agent ok"),
            "expected streamed reply in pure-agent mode, got: {streamed_text:?} (events: {observed_events:?})"
        );
        Ok(())
    }
}
