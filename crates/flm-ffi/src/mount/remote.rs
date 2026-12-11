#![forbid(unsafe_code)]
//! Remote backend configuration resolution, origin isolation, URL validation, and mounting.

use std::sync::Arc;

use flm_chat::{ChatApp, ChatError};

use crate::names::ROUTING_DEFAULT_LOCAL;

static REMOTE_MOUNT_IN_FLIGHT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

struct RemoteMountInFlightGuard;

impl RemoteMountInFlightGuard {
    fn enter() -> Self {
        REMOTE_MOUNT_IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self
    }
}

impl Drop for RemoteMountInFlightGuard {
    fn drop(&mut self) {
        REMOTE_MOUNT_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Returns `true` while a [`mount_remote_backend`] call is actively in flight.
#[must_use]
pub(crate) fn is_remote_mount_in_flight() -> bool {
    REMOTE_MOUNT_IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) > 0
}

/// Parsed HTTP/HTTPS origin `(scheme, host, port)` with loopback classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHttpOrigin {
    pub(crate) scheme: String,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) is_loopback: bool,
}

/// Resolved remote backend configuration together with cross-origin credential isolation metadata.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedRemoteMountSpec {
    pub(crate) config: flm_config::RemoteBackendConfig,
    pub(crate) suppress_ambient_credentials: bool,
}

/// Validates a remote HTTP/HTTPS endpoint URL via [`flm_chat::remote_providers::parse_endpoint_url`]
/// and enforces loopback-only cleartext HTTP when credentials are present.
pub(crate) fn validate_remote_mount_endpoint(
    raw_url: &str,
    has_credentials: bool,
) -> Result<ParsedHttpOrigin, ChatError> {
    let parsed = flm_chat::remote_providers::parse_endpoint_url(raw_url).map_err(|err| {
        ChatError::InvalidArgument {
            reason: format!("invalid remote endpoint URL: {err}"),
        }
    })?;
    let is_loopback = parsed.is_loopback_host();
    if has_credentials
        && parsed.scheme == flm_chat::remote_providers::EndpointScheme::Http
        && !is_loopback
    {
        return Err(ChatError::InvalidArgument {
            reason: "refusing to mount remote backend with API credentials over non-loopback cleartext HTTP; use https:// or a loopback host".to_owned(),
        });
    }
    let port = parsed.effective_port();
    Ok(ParsedHttpOrigin {
        scheme: parsed.scheme.as_str().to_owned(),
        host: parsed.canonical_host,
        port,
        is_loopback,
    })
}

fn endpoints_match_origin_and_target(candidate_url: &str, base_url: &str) -> bool {
    let Ok(cand_origin) = validate_remote_mount_endpoint(candidate_url, false) else {
        return false;
    };
    let Ok(base_origin) = validate_remote_mount_endpoint(base_url, false) else {
        return false;
    };
    if cand_origin != base_origin {
        return false;
    }
    let cand_norm = crate::api::app::normalize_remote_url(candidate_url);
    let base_norm = crate::api::app::normalize_remote_url(base_url);
    cand_norm == base_norm
        || candidate_url.trim().trim_end_matches('/') == base_url.trim().trim_end_matches('/')
}

/// Selects the primary [`flm_config::RemoteBackendConfig`] using the canonical precedence order:
/// 1. `b.id == config.routing.default` (when `config.routing.default != "local"`),
/// 2. `b.id == IMPLICIT_REMOTE_BACKEND_ID` (`"remote"`),
/// 3. `config.backends.remote.first()`.
#[must_use]
pub(crate) fn select_primary_remote_backend(
    config: &flm_config::FlmConfig,
) -> Option<&flm_config::RemoteBackendConfig> {
    let routing_default = config.routing.default.trim();
    if !routing_default.is_empty()
        && !routing_default.eq_ignore_ascii_case(ROUTING_DEFAULT_LOCAL)
        && let Some(matched) = config
            .backends
            .remote
            .iter()
            .find(|b| b.id.trim() == routing_default)
    {
        return Some(matched);
    }
    config
        .backends
        .remote
        .iter()
        .find(|b| b.id == flm_config::patch::IMPLICIT_REMOTE_BACKEND_ID)
        .or_else(|| config.backends.remote.first())
}

/// Resolves the effective [`flm_config::RemoteBackendConfig`] for `mount_remote_backend`, clearing
/// inherited `api_key`, `api_key_ref`, and `provider` whenever `url` overrides the base endpoint
/// to a different origin/endpoint without explicit credentials.
pub(crate) fn resolve_remote_backend_config_for_mount(
    app: &Arc<ChatApp>,
    url: &str,
    auth_token: Option<&str>,
) -> Result<ResolvedRemoteMountSpec, ChatError> {
    let snap = app.config_service().snapshot()?;
    let trimmed_url = url.trim();
    let explicit_token = auth_token.map(str::trim).filter(|s| !s.is_empty());

    let base_entry = select_primary_remote_backend(&snap.config);
    let base_resolved_endpoint = base_entry.map_or_else(
        String::new,
        flm_config::RemoteBackendConfig::resolved_endpoint,
    );

    let mut remote_cfg = base_entry
        .cloned()
        .unwrap_or_else(|| flm_config::RemoteBackendConfig {
            id: flm_config::patch::IMPLICIT_REMOTE_BACKEND_ID.to_owned(),
            ..flm_config::RemoteBackendConfig::default()
        });

    let endpoint_overridden = !trimmed_url.is_empty()
        && !endpoints_match_origin_and_target(trimmed_url, &base_resolved_endpoint);

    if endpoint_overridden {
        flm_config::patch::IMPLICIT_REMOTE_BACKEND_ID.clone_into(&mut remote_cfg.id);
        remote_cfg.api_key = None;
        remote_cfg.api_key_ref = None;
        remote_cfg.provider = None;
    }

    if !trimmed_url.is_empty() {
        trimmed_url.clone_into(&mut remote_cfg.endpoint);
    }
    if let Some(token) = explicit_token {
        remote_cfg.api_key = Some(token.to_owned());
        remote_cfg.api_key_ref = None;
    }

    if remote_cfg.resolved_default_model().is_none() {
        populate_catalogue_fallback(&snap.config, &mut remote_cfg, endpoint_overridden);
    }

    let suppress_ambient_credentials = endpoint_overridden
        && explicit_token.is_none()
        && remote_cfg.api_key.is_none()
        && remote_cfg.api_key_ref.is_none();

    Ok(ResolvedRemoteMountSpec {
        config: remote_cfg,
        suppress_ambient_credentials,
    })
}

fn populate_catalogue_fallback(
    config: &flm_config::FlmConfig,
    remote_cfg: &mut flm_config::RemoteBackendConfig,
    endpoint_overridden: bool,
) {
    let target_endpoint = remote_cfg.resolved_endpoint();
    let target_clean = target_endpoint.trim();

    let catalogue_match = config
        .model_tiers
        .remote_models
        .iter()
        .find(|entry| {
            !target_clean.is_empty()
                && endpoints_match_origin_and_target(target_clean, &entry.resolved_endpoint_url())
                && !entry.resolved_remote_model_id().is_empty()
        })
        .or_else(|| {
            if endpoint_overridden {
                return None;
            }
            [
                flm_config::ModelTierSlot::LargeCloud,
                flm_config::ModelTierSlot::SmallCloud,
            ]
            .into_iter()
            .filter_map(|slot| config.model_tiers.active.get(slot))
            .find_map(|active_id| {
                config.model_tiers.remote_models.iter().find(|entry| {
                    entry.resolved_id() == active_id
                        && !entry.resolved_remote_model_id().is_empty()
                        && (target_clean.is_empty()
                            || endpoints_match_origin_and_target(
                                target_clean,
                                &entry.resolved_endpoint_url(),
                            ))
                })
            })
        });

    if let Some(entry) = catalogue_match {
        remote_cfg.default_model = Some(entry.resolved_remote_model_id().to_owned());
        if remote_cfg.endpoint.trim().is_empty() {
            remote_cfg.endpoint = entry.resolved_endpoint_url();
        }
        if remote_cfg.provider.is_none() {
            remote_cfg.provider = Some(entry.preset.as_str().to_owned());
        }
        if remote_cfg.api_key.is_none()
            && remote_cfg.api_key_ref.is_none()
            && let Some(key) = entry.resolve_api_key()
        {
            remote_cfg.api_key = Some(key);
        }
    }
}

fn remote_spec_has_credentials(spec: &ResolvedRemoteMountSpec, auth_token: Option<&str>) -> bool {
    if auth_token.is_some_and(|t| !t.trim().is_empty()) {
        return true;
    }
    if spec
        .config
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty())
        || spec.config.api_key_ref.is_some()
    {
        return true;
    }
    !spec.suppress_ambient_credentials
        && spec
            .config
            .resolve_api_key()
            .is_some_and(|k| !k.trim().is_empty())
}

#[cfg(not(target_arch = "wasm32"))]
fn build_remote_http_backend(
    spec: &ResolvedRemoteMountSpec,
    transport: Arc<dyn flm_chat::HttpClientTransport>,
) -> Result<flm_chat::RemoteHttpBackend, ChatError> {
    if !spec.suppress_ambient_credentials {
        return flm_chat::RemoteHttpBackend::from_remote_config(&spec.config, transport)
            .map_err(Into::into);
    }
    let model_id = spec.config.require_default_model()?;
    let raw_endpoint = spec.config.resolved_endpoint();
    let normalized = crate::api::app::normalize_remote_url(&raw_endpoint);
    let normalized_endpoint = if normalized.is_empty() {
        raw_endpoint
    } else {
        normalized
    };
    Ok(
        flm_chat::RemoteHttpBackend::new(normalized_endpoint, model_id, transport)
            .with_protocol(flm_chat::remote_providers::ApiProviderProtocol::Auto),
    )
}

/// Mounts a remote inference backend into the active [`ChatApp`] using HTTP/SSE (`RemoteHttpBackend::from_remote_config`).
///
/// Eagerly validates the endpoint URL scheme/authority, rejects non-loopback cleartext `http://`
/// when credentials are present, clears inherited credentials on cross-origin URL overrides, and
/// fails loudly with [`ChatError::Config`] if no explicit remote model identifier is configured.
///
/// # Errors
/// Returns [`ChatError`] if the URL is invalid/insecure, no remote model is configured, or mounting fails.
pub async fn mount_remote_backend(
    app: &Arc<ChatApp>,
    url: String,
    auth_token: Option<String>,
) -> Result<(), ChatError> {
    let preflight_spec = resolve_remote_backend_config_for_mount(app, &url, auth_token.as_deref())?;
    let preflight_creds = remote_spec_has_credentials(&preflight_spec, auth_token.as_deref());
    if !url.trim().is_empty() {
        validate_remote_mount_endpoint(url.trim(), preflight_creds)?;
    }
    let preflight_endpoint = preflight_spec.config.resolved_endpoint();
    validate_remote_mount_endpoint(&preflight_endpoint, preflight_creds)?;
    let preflight_model_id = preflight_spec.config.require_default_model()?;
    if preflight_model_id.is_empty() {
        return Err(ChatError::Config {
            details: "remote backend default_model must not be empty".to_owned(),
        });
    }

    let in_flight_guard = RemoteMountInFlightGuard::enter();
    let remote_gen = super::next_model_selection_generation();
    let mount_guard = super::MOUNT_MUTEX
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    if remote_gen != super::current_model_selection_generation() {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            remote_gen,
            "skipping superseded mount_remote_backend after newer explicit model selection"
        );
        drop(mount_guard);
        drop(in_flight_guard);
        return Ok(());
    }

    let spec = resolve_remote_backend_config_for_mount(app, &url, auth_token.as_deref())?;
    let has_credentials = remote_spec_has_credentials(&spec, auth_token.as_deref());

    if !url.trim().is_empty() {
        validate_remote_mount_endpoint(url.trim(), has_credentials)?;
    }
    let resolved_endpoint = spec.config.resolved_endpoint();
    validate_remote_mount_endpoint(&resolved_endpoint, has_credentials)?;

    #[cfg(not(target_arch = "wasm32"))]
    {
        let configured_model_id = spec.config.require_default_model()?.to_owned();
        let transport = Arc::new(flm_chat::ReqwestTransport::new());
        let remote = build_remote_http_backend(&spec, transport)?;

        if crate::state::get_local_backend().is_some()
            || super::lifecycle::get_strata_backend().is_some()
        {
            super::teardown_mounted_local_backend(app).await;
        }

        let remote_backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(remote);
        crate::state::set_custom_backend(Arc::clone(&remote_backend));
        app.clear_local_backends(Arc::clone(&remote_backend))?;
        app.switch_backend(flm_chat::BackendTarget::Remote(remote_backend))?;
        app.set_model_status(&configured_model_id, flm_chat::ModelStatus::Ready, None)
            .await;
        app.set_default_preset_model(&configured_model_id).await;
        drop(mount_guard);
        drop(in_flight_guard);
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        drop(mount_guard);
        drop(in_flight_guard);
        if app.models_dir().as_os_str().is_empty() {
            return Err(ChatError::Internal {
                details: "Remote backend not supported on wasm32 yet".to_owned(),
            });
        }
        Err(ChatError::Internal {
            details: "Remote backend not supported on wasm32 yet".to_owned(),
        })
    }
}
