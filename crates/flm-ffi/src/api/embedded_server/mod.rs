#![forbid(unsafe_code)]
//! Thin FFI controller for the embedded on-device compute-sharing server (`L106.I`, `L181.A`).

use std::{
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use flm_chat::ChatError;
#[flutter_rust_bridge::frb(ignore)]
pub use flm_serve::backend::flm_tokenizer::BpeTokenizer;
#[flutter_rust_bridge::frb(ignore)]
pub use flm_serve::embedded::{
    AppServeBackendAdapter, EmbeddedServerMobilePolicyDto, MobileAdmissionDecision,
    MobileDeviceTelemetryDto, MountedModelMetadata, embedded_gpu_prewake_opt_in,
    evaluate_mobile_admission_policy, get_embedded_server_mobile_admission_decision,
    is_gpu_prewake_permitted, resolve_mounted_model_metadata, set_embedded_gpu_prewake_opt_in,
    set_embedded_server_mobile_policy, update_embedded_server_mobile_telemetry,
    validate_loopback_mcp_bearer_token,
};
use flm_serve::{
    InferenceBackend as ServeInferenceBackend, NamedApiKey, PlatformComputeSharingSupport, Server,
    embedded::{
        build_embedded_router, discover_host_network_interfaces, wrap_embedded_router_with_mcp_auth,
    },
    state::TrajectoryStoreAttachment,
};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

pub use crate::names::{
    ERR_EMBEDDED_CHAT_TEMPLATE_UNDETECTED, ERR_EMBEDDED_MODEL_METADATA_UNREADABLE,
    ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY,
};
use crate::{
    names::TARGET_FLM_FFI,
    state::{get_app, get_or_create_backend, run_boundary_async, run_boundary_sync},
};

/// Default minimum unplugged battery percentage (`15%`) before speculative depth clamping and admission rejection (`L106.I.2`).
pub const DEFAULT_MIN_BATTERY_PERCENT: u8 = 15;
/// Android `PowerManager.THERMAL_STATUS_SEVERE` (`4`) threshold (`L106.I.2`).
pub const THERMAL_STATUS_SEVERE: u8 = 4;
/// Android `PowerManager.THERMAL_STATUS_CRITICAL` (`5`) threshold (`L106.I.2`).
pub const THERMAL_STATUS_CRITICAL: u8 = 5;
/// Default `Retry-After` header value (`30` seconds) returned on `503 Service Unavailable` (`L106.I.2`).
pub const DEFAULT_MOBILE_RETRY_AFTER_SECS: u32 = 30;

pub mod cluster_peers;
pub use cluster_peers::*;
pub mod diagnostics;
pub use diagnostics::*;
mod routes;
pub use routes::*;

/// Summary of a named API key without exposing the raw secret token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedApiKeySummaryDto {
    #[doc = "Human-readable key name."]
    pub name: String,
    #[doc = "Redacted key fingerprint."]
    pub fingerprint: String,
}
/// Newly generated or configured named API key (includes secret at creation time).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedApiKeyDto {
    #[doc = "Human-readable key name."]
    pub name: String,
    #[doc = "Secret bearer token."]
    pub secret: String,
    #[doc = "Redacted key fingerprint."]
    pub fingerprint: String,
    #[doc = "Formatted name=secret spec string."]
    pub spec: String,
}
impl From<&NamedApiKey> for NamedApiKeyDto {
    fn from(key: &NamedApiKey) -> Self {
        Self {
            name: key.name.clone(),
            secret: key.secret.clone(),
            fingerprint: key.fingerprint(),
            spec: key.to_spec_string(),
        }
    }
}
impl From<&NamedApiKey> for NamedApiKeySummaryDto {
    fn from(key: &NamedApiKey) -> Self {
        Self {
            name: key.name.clone(),
            fingerprint: key.fingerprint(),
        }
    }
}
/// Platform capability matrix for on-device compute sharing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformComputeSharingSupportDto {
    #[doc = "Platform lifecycle model identifier."]
    pub lifecycle_model: String,
    #[doc = "Whether TCP loopback serving is supported."]
    pub supports_tcp_loopback: bool,
    #[doc = "Whether Unix domain socket serving is supported."]
    pub supports_unix_domain_socket: bool,
    #[doc = "Whether browser `MessageChannel` serving is supported."]
    pub supports_web_message_channel: bool,
    #[doc = "Maximum Unix domain socket path byte length."]
    pub max_unix_socket_path_bytes: usize,
}
impl From<PlatformComputeSharingSupport> for PlatformComputeSharingSupportDto {
    fn from(caps: PlatformComputeSharingSupport) -> Self {
        Self {
            lifecycle_model: caps.lifecycle_model.to_owned(),
            supports_tcp_loopback: caps.tcp_loopback,
            supports_unix_domain_socket: caps.unix_domain_socket,
            supports_web_message_channel: caps.web_message_channel,
            max_unix_socket_path_bytes: flm_serve::MAX_UNIX_SOCKET_PATH_BYTES,
        }
    }
}
/// Configuration for starting the embedded on-device compute-sharing server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedServerConfigDto {
    #[doc = "Bind host address."]
    pub host: String,
    #[doc = "Bind TCP port (0 for ephemeral)."]
    pub port: u16,
    #[doc = "Whether Unix domain socket listener is enabled."]
    pub enable_unix_socket: bool,
    #[doc = "Optional custom Unix domain socket path."]
    pub unix_socket_path: Option<String>,
    #[doc = "Whether same-UID Unix domain socket peers are trusted."]
    pub unix_socket_trust_local_user: bool,
    #[doc = "Authorized named API key specs."]
    pub named_api_key_specs: Vec<String>,
    #[doc = "Allowed CORS origins."]
    pub cors_origins: Vec<String>,
    #[doc = "Optional active model identifier."]
    pub model_id: Option<String>,
}
impl Default for EmbeddedServerConfigDto {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 0,
            enable_unix_socket: cfg!(unix),
            unix_socket_path: None,
            unix_socket_trust_local_user: true,
            named_api_key_specs: Vec::new(),
            cors_origins: Vec::new(),
            model_id: None,
        }
    }
}
/// Live status snapshot of the embedded on-device compute-sharing server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedServerStatusDto {
    #[doc = "Whether the embedded server is currently running."]
    pub running: bool,
    #[doc = "Bound TCP base URL when running."]
    pub tcp_base_url: Option<String>,
    #[doc = "Bound Unix domain socket URI when running."]
    pub unix_socket_uri: Option<String>,
    #[doc = "Bound Unix domain socket filesystem path."]
    pub unix_socket_path: Option<String>,
    #[doc = "Active served model identifier."]
    pub model_id: Option<String>,
    #[doc = "Whether same-UID Unix domain socket peers are trusted."]
    pub unix_socket_trust_local_user: bool,
    #[doc = "Authorized named API key summaries."]
    pub authorized_keys: Vec<NamedApiKeySummaryDto>,
}

impl EmbeddedServerStatusDto {
    const fn stopped() -> Self {
        Self {
            running: false,
            tcp_base_url: None,
            unix_socket_uri: None,
            unix_socket_path: None,
            model_id: None,
            unix_socket_trust_local_user: false,
            authorized_keys: Vec::new(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct EmbeddedWorkerHandle {
    executor: Arc<flm_engine::device::LocalLayerRangeExecutor>,
    cli_gpu_prewake: bool,
}

struct ActiveEmbeddedServer {
    server: Arc<Server>,
    shutdown_tx: watch::Sender<bool>,
    unix_socket_file: Option<PathBuf>,
    status: EmbeddedServerStatusDto,
    advertised_urls: Vec<String>,
    env_snippets: Vec<String>,
    #[cfg(not(target_arch = "wasm32"))]
    worker_executor: Option<EmbeddedWorkerHandle>,
}

static EMBEDDED_SERVER_STATE: OnceLock<Mutex<Option<ActiveEmbeddedServer>>> = OnceLock::new();

fn server_state_mutex() -> &'static Mutex<Option<ActiveEmbeddedServer>> {
    EMBEDDED_SERVER_STATE.get_or_init(|| Mutex::new(None))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn sync_active_embedded_gpu_prewake() {
    let guard = server_state_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(worker) = guard
        .as_ref()
        .and_then(|active| active.worker_executor.as_ref())
    {
        worker
            .executor
            .set_gpu_prewake(worker.cli_gpu_prewake || embedded_gpu_prewake_opt_in());
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) fn sync_active_embedded_gpu_prewake() {}

#[cfg(not(target_arch = "wasm32"))]
fn wrap_mobile_worker_layer_range(
    base: Arc<dyn ServeInferenceBackend>,
) -> (Arc<dyn ServeInferenceBackend>, Option<EmbeddedWorkerHandle>) {
    let placement = active_placement_config();
    flm_serve::embedded::set_embedded_paired_peer_count(placement.peers.len());
    let Some(spec) = placement.layer_range else {
        return (base, None);
    };
    let Some(local) = crate::state::get_local_backend() else {
        return (base, None);
    };
    let engine = local.engine();
    let max_sessions = placement
        .max_worker_sessions
        .unwrap_or(flm_config::placement::DEFAULT_MAX_WORKER_SESSIONS);
    match flm_engine::device::LocalLayerRangeExecutor::new(
        Arc::clone(&engine.model),
        flm_engine::device::LayerRange {
            start: spec.start,
            end: spec.end,
            device: 0,
        },
        engine.policy.clone(),
    ) {
        Ok(mut exec) => {
            let cli_opt_in = placement.gpu_prewake;
            let prewake_active = cli_opt_in || embedded_gpu_prewake_opt_in();
            exec = exec.with_max_sessions(max_sessions);
            if prewake_active {
                exec = exec.with_gpu_prewake(true);
            }
            let exec_arc = Arc::new(exec);
            tracing::info!(
                target: TARGET_FLM_FFI,
                start = spec.start,
                end = spec.end,
                max_sessions,
                gpu_prewake = prewake_active,
                "Embedded mobile server exposing GPU/CPU layer-range worker shard"
            );
            let exec_for_backend = Arc::clone(&exec_arc);
            let wrapped = Arc::new(flm_serve::api::layer_range::LayerRangeServingBackend::new(
                base,
                exec_for_backend,
            ));
            (
                wrapped,
                Some(EmbeddedWorkerHandle {
                    executor: exec_arc,
                    cli_gpu_prewake: cli_opt_in,
                }),
            )
        }
        Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                start = spec.start,
                end = spec.end,
                error = %err,
                "Could not attach layer-range worker shard to embedded server; serving standard routes"
            );
            (base, None)
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn wrap_mobile_worker_layer_range(
    base: Arc<dyn ServeInferenceBackend>,
) -> (Arc<dyn ServeInferenceBackend>, ()) {
    (base, ())
}

/// Queries the current platform's on-device compute-sharing transport support.
/// # Errors
/// Returns [`ChatError::Internal`] only if a panic is caught across the FFI boundary.
pub fn get_platform_compute_sharing_support() -> Result<PlatformComputeSharingSupportDto, ChatError>
{
    run_boundary_sync(|| Ok(PlatformComputeSharingSupport::current().into()))
}

/// Generates a new deterministic [`NamedApiKeyDto`] (`flm_sk_<32-hex>`) for a named user or client app.
/// # Errors
/// Returns [`ChatError::MalformedId`] if `client_name` is empty or invalid.
pub fn generate_named_api_key(client_name: String, seed: u64) -> Result<NamedApiKeyDto, ChatError> {
    run_boundary_sync(move || {
        let key = NamedApiKey::generate(&client_name, seed).map_err(|err| {
            ChatError::InvalidArgument {
                reason: err.to_string(),
            }
        })?;
        Ok(NamedApiKeyDto::from(&key))
    })
}

/// Starts (or restarts) the embedded on-device compute-sharing server exposing the active backend.
/// # Errors
/// Returns [`ChatError`] if the host IP, named API keys, or socket bindings are invalid.
pub async fn start_embedded_server(
    config: EmbeddedServerConfigDto,
) -> Result<EmbeddedServerStatusDto, ChatError> {
    run_boundary_async(|| async move {
        stop_active_server_internal();
        let parsed_host: IpAddr =
            config
                .host
                .parse()
                .map_err(|err| ChatError::InvalidArgument {
                    reason: format!("Invalid host IP address '{}': {err}", config.host),
                })?;
        let named_api_keys = parse_named_api_key_specs(&config.named_api_key_specs)?;
        let resolved_unix_path = resolve_embedded_unix_socket_path(&config);
        let resolved_model_id = resolve_embedded_model_id(&config).await;
        let agent_backend = get_or_create_backend();
        let mounted_dir = crate::state::get_mounted_model_dir();
        let mounted = resolve_mounted_model_metadata(&resolved_model_id, mounted_dir.as_deref())?;
        let base_serve_backend: Arc<dyn ServeInferenceBackend> = Arc::new(
            AppServeBackendAdapter::new(agent_backend, resolved_model_id.clone(), mounted)
                .with_chunk_token_buf_pool(
                    crate::state::take_chunk_token_buf,
                    crate::state::return_chunk_token_buf,
                ),
        );
        let (serve_backend, worker_executor) = wrap_mobile_worker_layer_range(base_serve_backend);
        #[cfg(target_arch = "wasm32")]
        let () = worker_executor;

        let serve_config = build_embedded_serve_config(
            &config,
            named_api_keys.clone(),
            resolved_unix_path.clone(),
        )?;
        let serve_api_key = serve_config.api_key.clone();
        let trajectory_store = match get_app() {
            Ok(app) => TrajectoryStoreAttachment::Attached(app),
            Err(err) => {
                tracing::debug!(error = %err, "get_app unavailable for trajectory store attachment; starting with NotAttached");
                TrajectoryStoreAttachment::NotAttached
            }
        };
        let bind_addr = SocketAddr::new(parsed_host, config.port).to_string();
        let server = Arc::new(
            Server::bind_with_trajectory_store(
                &bind_addr,
                serve_backend,
                serve_config,
                trajectory_store,
            )
            .map_err(|err| ChatError::Internal {
                details: format!("Failed to bind embedded TCP listener on {bind_addr}: {err}"),
            })?,
        );
        let local_addr = server.local_addr().map_err(|err| ChatError::Internal {
            details: format!("Failed to query bound TCP address: {err}"),
        })?;
        let std_tcp = server.take_std_listener().ok_or_else(|| ChatError::Internal {
            details: "Embedded server TCP listener was already taken".to_owned(),
        })?;
        #[cfg(unix)]
        let std_unix = server.take_std_unix_listener();
        let tcp_base_url = format!("http://{local_addr}");
        let unix_socket_path_str = resolved_unix_path.as_ref().map(|p| p.display().to_string());
        let unix_socket_uri = unix_socket_path_str.as_ref().map(|p| format!("unix://{p}"));
        let interfaces = discover_host_network_interfaces();
        let advertised_urls =
            build_advertised_urls_for_interfaces(&config.host, local_addr.port(), &interfaces);
        let primary_url = advertised_urls
            .iter()
            .find(|u| !u.contains("127.0.0.1"))
            .unwrap_or(&tcp_base_url);
        let connection_snippet = ConnectionSnippet::from_keys(primary_url, &named_api_keys);
        let env_snippets = connection_snippet.render_snippets(&named_api_keys);
        let authorized_keys: Vec<NamedApiKeySummaryDto> = named_api_keys
            .iter()
            .map(NamedApiKeySummaryDto::from)
            .collect();
        let status = EmbeddedServerStatusDto {
            running: true,
            tcp_base_url: Some(tcp_base_url),
            unix_socket_uri,
            unix_socket_path: unix_socket_path_str,
            model_id: Some(resolved_model_id),
            unix_socket_trust_local_user: config.unix_socket_trust_local_user,
            authorized_keys,
        };
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let router = wrap_embedded_router_with_mcp_auth(
            build_embedded_router(&server),
            serve_api_key,
            Arc::from(named_api_keys),
            config.unix_socket_trust_local_user,
        );
        *server_state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ActiveEmbeddedServer {
            server,
            shutdown_tx,
            unix_socket_file: resolved_unix_path,
            status: status.clone(),
            advertised_urls,
            env_snippets,
            #[cfg(not(target_arch = "wasm32"))]
            worker_executor,
        });

        spawn_embedded_server_listeners(
            std_tcp,
            #[cfg(unix)]
            std_unix,
            router,
            shutdown_rx,
        );

        Ok(status)
    })
    .await
}

/// Stops the embedded on-device compute-sharing server if it is running.
/// # Errors
/// Returns [`ChatError::Internal`] only if a panic is caught across the FFI boundary.
pub fn stop_embedded_server() -> Result<EmbeddedServerStatusDto, ChatError> {
    run_boundary_sync(|| {
        stop_active_server_internal();
        set_embedded_gpu_prewake_opt_in(false);
        Ok(EmbeddedServerStatusDto::stopped())
    })
}

/// Returns the current live status of the embedded on-device compute-sharing server.
/// # Errors
/// Returns [`ChatError::Internal`] only if a panic is caught across the FFI boundary.
pub fn get_embedded_server_status() -> Result<EmbeddedServerStatusDto, ChatError> {
    run_boundary_sync(|| {
        let guard = server_state_mutex()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(guard
            .as_ref()
            .map_or_else(EmbeddedServerStatusDto::stopped, |a| a.status.clone()))
    })
}

pub(crate) fn release_embedded_server_for_teardown() {
    stop_active_server_internal();
}

fn stop_active_server_internal() {
    let taken = server_state_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(active) = taken {
        let paired_count = list_paired_mesh_nodes().map_or(0, |n| n.len());
        tracing::debug!(
            target: TARGET_FLM_FFI,
            urls = active.advertised_urls.len(),
            snippets = active.env_snippets.len(),
            paired = paired_count,
            "stopping embedded server"
        );
        if let Err(err) = active.shutdown_tx.send(true) {
            tracing::debug!(target: TARGET_FLM_FFI, "embedded server shutdown watch send: {err}");
        }
        active.server.shutdown();
        if let Some(sock_path) = active.unix_socket_file.filter(|p| Path::new(p).exists())
            && let Err(err) = std::fs::remove_file(&sock_path)
        {
            tracing::debug!(target: TARGET_FLM_FFI, path = %sock_path.display(), "cleaned up socket: {err}");
        }
    }
}

#[cfg(test)]
mod tests;
