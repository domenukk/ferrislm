//! `OpenAI`-compatible models listing and lookup endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.3: `GET /v1/models` and `GET /v1/models/{id}`.
//! `POST /v1/models/pull` is registered but always refuses (`L84.E.2`).

#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{Path, State},
    http::HeaderMap,
    response::{Json, Response},
};

use crate::{
    api::dto::{ModelEntry, ModelListResponse},
    cluster_pool::LOCAL_CLUSTER_NODE_SLUG,
    error::ApiError,
    names,
    state::AppState,
};

async fn collect_cluster_model_entries(state: &AppState, headers: &HeaderMap) -> Vec<ModelEntry> {
    let now = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(err) => {
            tracing::warn!(error = %err, "system time before UNIX epoch");
            0
        }
    };

    let mut entries: Vec<ModelEntry> = state
        .backend
        .hosted_model_entries()
        .into_iter()
        .map(|hosted| ModelEntry {
            id: hosted.id,
            object: names::OBJECT_MODEL.to_owned(),
            created: now,
            owned_by: names::DEFAULT_OWNED_BY.to_owned(),
            flm_cluster_nodes: vec![LOCAL_CLUSTER_NODE_SLUG.to_owned()],
            capabilities: hosted.capabilities,
        })
        .collect();
    if entries.is_empty() {
        entries.push(ModelEntry {
            id: state.backend.model_name().to_owned(),
            object: names::OBJECT_MODEL.to_owned(),
            created: now,
            owned_by: names::DEFAULT_OWNED_BY.to_owned(),
            flm_cluster_nodes: vec![LOCAL_CLUSTER_NODE_SLUG.to_owned()],
            capabilities: None,
        });
    }

    // Honour `x-flm-hop` so peer-to-peer `/v1/models` probes report only the local node's model
    // and never trigger mutual catalog recursion.
    if headers.contains_key(names::HEADER_FLM_HOP) {
        return entries;
    }

    if !entries
        .iter()
        .any(|e| e.id.eq_ignore_ascii_case(flm_common::tiers::SELECTOR_AUTO))
    {
        entries.push(ModelEntry {
            id: flm_common::tiers::SELECTOR_AUTO.to_owned(),
            object: names::OBJECT_MODEL.to_owned(),
            created: now,
            owned_by: names::DEFAULT_OWNED_BY.to_owned(),
            flm_cluster_nodes: vec![LOCAL_CLUSTER_NODE_SLUG.to_owned()],
            capabilities: None,
        });
    }

    if !state.cluster_pool.has_routing_peers() {
        return entries;
    }

    let peers = state.cluster_pool.refresh_peers_cached().await;
    for peer in peers {
        if !peer.is_routing_candidate() {
            continue;
        }
        let peer_slug = peer.slug().to_owned();
        for model_id in peer.hosted_models {
            let trimmed = model_id.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(existing) = entries.iter_mut().find(|e| e.id == trimmed) {
                if !existing.flm_cluster_nodes.iter().any(|n| n == &peer_slug) {
                    existing.flm_cluster_nodes.push(peer_slug.clone());
                }
            } else {
                entries.push(ModelEntry {
                    id: trimmed.to_owned(),
                    object: names::OBJECT_MODEL.to_owned(),
                    created: now,
                    owned_by: names::DEFAULT_OWNED_BY.to_owned(),
                    flm_cluster_nodes: vec![peer_slug.clone()],
                    capabilities: None,
                });
            }
        }
    }

    entries
}

/// Handle `GET /v1/models` request (`L162.B.1`).
pub async fn handle_get_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Json<ModelListResponse> {
    let data = collect_cluster_model_entries(&state, &headers).await;
    Json(ModelListResponse {
        object: names::OBJECT_LIST.to_owned(),
        data,
    })
}

/// Handle `GET /v1/models/{id}` request (`L162.B.1`).
///
/// # Errors
/// Returns [`ApiError::NotFound`] if the requested model identifier does not match local or healthy cluster peers.
pub async fn handle_get_model_by_id(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(model_id): Path<String>,
) -> Result<Json<ModelEntry>, ApiError> {
    let entries = collect_cluster_model_entries(&state, &headers).await;
    if let Some(entry) = entries.into_iter().find(|e| e.id == model_id) {
        Ok(Json(entry))
    } else {
        Err(ApiError::not_found(format!(
            "{}: '{model_id}'",
            names::MSG_MODEL_NOT_FOUND
        )))
    }
}

/// Handle `POST /v1/models/pull` by refusing exactly like `POST /api/pull` (`L84.E.2`).
///
/// The server never downloads or writes model files (`docs/design/serve.md` §16.7: no request
/// field names a filesystem path and no endpoint can write to disk); downloads are the job of
/// `flm download` / the app. The route stays registered so clients receive a typed 501
/// instead of a 404. The request body is intentionally not parsed: the refusal does not
/// depend on it.
///
/// # Errors
/// Always returns [`ApiError::NotImplemented`] with [`names::ERR_MSG_PULL_UNSUPPORTED`].
pub async fn handle_post_model_pull() -> Result<Response, ApiError> {
    Err(ApiError::not_implemented(names::ERR_MSG_PULL_UNSUPPORTED))
}

/// Request payload for `POST /v1/flm/models/probe-remote` (`L116.D.1`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProbeRemoteModelRequest {
    /// Cloud provider preset (`google`, `anthropic`, `openai`, `mistral`, `openrouter`, `groq`, `deepseek`, `flm_serve`, `custom`).
    pub preset: String,
    /// Optional endpoint URL override.
    #[serde(default)]
    pub endpoint_url: String,
    /// Explicit remote model identifier configured by the caller.
    pub remote_model_id: String,
    /// Optional API key or `env:VAR` reference.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional custom display name.
    #[serde(default)]
    pub custom_display_name: Option<String>,
}

/// Request payload for `POST /v1/flm/models/add-remote` (`L116.D.1`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AddRemoteCatalogueModelRequest {
    /// Cloud provider preset (`google`, `anthropic`, `openai`, `mistral`, `openrouter`, `groq`, `deepseek`, `flm_serve`, `custom`).
    #[serde(default)]
    pub preset: String,
    /// Remote model identifier.
    #[serde(alias = "model", alias = "model_id")]
    pub remote_model_id: String,
    /// Optional custom endpoint URL override.
    #[serde(default, alias = "endpoint")]
    pub endpoint_url: String,
    /// Optional API key reference.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional user display name.
    #[serde(default)]
    pub display_name: Option<String>,
    /// Optional active cloud tier slot (`small_cloud` or `large_cloud`, or alias `fast` / `smart`).
    #[serde(default, alias = "tier")]
    pub assign_active_tier: Option<String>,
    /// Optional special use-case tags (`general_chat`, `coding`, `tool_use`, `vision_understanding`, etc.).
    #[serde(default)]
    pub use_case_tags: Vec<String>,
}

/// Request payload for `POST /v1/flm/models/set-tier` (`L116.D.1`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SetActiveTierModelRequest {
    /// Target tier slot (`tiny`, `small`, `large`, `small_cloud`, `large_cloud`, or alias `fast`).
    pub tier: String,
    /// Model ID to assign, or `None` to clear the slot.
    #[serde(default, alias = "model")]
    pub model_id: Option<String>,
}

/// Request payload for `POST /v1/flm/tiers/schedule-turn` (`L116.D.1`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScheduleTurnWithPreAgentRequest {
    /// User prompt text.
    #[serde(alias = "prompt", alias = "input", alias = "query")]
    pub user_request: String,
    /// Optional cloud policy (`auto`, `disable_cloud`, `force_cloud_with_pre_agent`).
    #[serde(default)]
    pub cloud_policy: Option<String>,
    /// Optional pinned model ID (`PinModel`).
    #[serde(default)]
    pub pin_model_id: Option<String>,
    /// Optional pinned tier slot (`PinTier`).
    #[serde(default)]
    pub pin_tier: Option<String>,
    /// Estimated prompt token count.
    #[serde(default = "default_estimated_prompt_tokens")]
    pub estimated_prompt_tokens: usize,
}

const fn default_estimated_prompt_tokens() -> usize {
    128
}

fn parse_cloud_preset_slug(raw: &str) -> Result<flm_common::tiers::CloudProviderPreset, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "preset must not be empty; specify an explicit provider preset (e.g. 'openai', 'anthropic', 'google', 'flm_serve', or 'custom')",
        ));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "google" | "gemini" => Ok(flm_common::tiers::CloudProviderPreset::Google),
        "anthropic" | "claude" => Ok(flm_common::tiers::CloudProviderPreset::Anthropic),
        "openai" | "gpt" => Ok(flm_common::tiers::CloudProviderPreset::OpenAi),
        "mistral" | "pixtral" | "codestral" => Ok(flm_common::tiers::CloudProviderPreset::Mistral),
        "openrouter" => Ok(flm_common::tiers::CloudProviderPreset::OpenRouter),
        "groq" => Ok(flm_common::tiers::CloudProviderPreset::Groq),
        "deepseek" => Ok(flm_common::tiers::CloudProviderPreset::DeepSeek),
        "flm_serve" | "flm-serve" | "peer" => Ok(flm_common::tiers::CloudProviderPreset::FlmServe),
        "custom" => Ok(flm_common::tiers::CloudProviderPreset::Custom),
        other => Err(ApiError::bad_request(format!(
            "unknown cloud provider preset '{other}'"
        ))),
    }
}

fn reject_secret_reference_in_http_api_key(api_key: Option<&str>) -> Result<(), ApiError> {
    let Some(raw) = api_key.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("env:") || lower.starts_with("keychain:") || lower.starts_with("file:") {
        return Err(ApiError::bad_request(
            "api_key over HTTP must be a literal credential, never a host secret reference ('env:', 'keychain:', 'file:')",
        ));
    }
    Ok(())
}

/// Validate `endpoint_url` against strict non-global SSRF rules and return the resolved
/// `(host_without_brackets, Vec<SocketAddr>)` for DNS-pinned outbound connections.
///
/// # Errors
/// Returns [`ApiError`] if `endpoint_url` is malformed or resolves to any non-global IP or blocked hostname.
pub async fn validate_remote_endpoint_ssrf(
    endpoint_url: &str,
) -> Result<Vec<std::net::SocketAddr>, ApiError> {
    let (_host, addrs) = resolve_validated_remote_endpoint(endpoint_url).await?;
    Ok(addrs)
}

async fn resolve_validated_remote_endpoint(
    endpoint_url: &str,
) -> Result<(String, Vec<std::net::SocketAddr>), ApiError> {
    let trimmed = endpoint_url.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("endpoint_url must not be empty"));
    }
    let (after_scheme, default_port) = if let Some(r) = trimmed.strip_prefix("https://") {
        (r, 443u16)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (r, 80u16)
    } else {
        return Err(ApiError::bad_request(
            "endpoint_url must start with https:// or http://",
        ));
    };
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(ApiError::bad_request(
            "endpoint_url contains an invalid host authority or forbidden userinfo",
        ));
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((v6_host, after_bracket)) = rest.split_once(']') else {
            return Err(ApiError::bad_request(
                "unclosed IPv6 bracket in endpoint_url",
            ));
        };
        let port = if let Some(p_str) = after_bracket.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|err| ApiError::bad_request(format!("invalid endpoint port: {err}")))?
        } else {
            default_port
        };
        (v6_host, port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|err| ApiError::bad_request(format!("invalid endpoint port: {err}")))?;
        (h, port)
    } else {
        (authority, default_port)
    };
    if host.is_empty() || flm_config::ssrf::is_ssrf_blocked_hostname(host) {
        return Err(ApiError::forbidden(format!(
            "endpoint_url host '{host}' is blocked by SSRF policy"
        )));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(host) {
        if flm_config::ssrf::is_non_global_ip(&ip) {
            return Err(ApiError::forbidden(format!(
                "endpoint_url host '{host}' resolved to non-global IP '{ip}'"
            )));
        }
        return Ok((host.to_owned(), vec![std::net::SocketAddr::new(ip, port)]));
    }
    let resolved_addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|err| {
            ApiError::forbidden(format!(
                "DNS resolution failed for endpoint_url host '{host}': {err}"
            ))
        })?
        .collect();
    if resolved_addrs.is_empty() {
        return Err(ApiError::forbidden(format!(
            "endpoint_url host '{host}' resolved to zero addresses"
        )));
    }
    for addr in &resolved_addrs {
        if flm_config::ssrf::is_non_global_ip(&addr.ip()) {
            return Err(ApiError::forbidden(format!(
                "endpoint_url host '{host}' resolved to SSRF-blocked IP '{}'",
                addr.ip()
            )));
        }
    }
    Ok((host.to_owned(), resolved_addrs))
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
async fn fetch_pinned_probe_metadata_json(
    preset: flm_common::tiers::CloudProviderPreset,
    discovery_url: &str,
    host: &str,
    pinned_addrs: &[std::net::SocketAddr],
    api_key: Option<&str>,
) -> Result<String, String> {
    const MAX_PROBE_BODY_BYTES: usize = 2 * 1024 * 1024;
    use futures::StreamExt as _;

    if let Err(err) = rustls::crypto::aws_lc_rs::default_provider().install_default() {
        tracing::trace!(error = ?err, "rustls default crypto provider already installed");
    }
    let mut builder = reqwest::Client::builder()
        .timeout(std::time::Duration::from_millis(
            flm_chat::remote_providers::MODEL_PROBE_TIMEOUT_MS,
        ))
        .redirect(reqwest::redirect::Policy::none());
    if host.parse::<std::net::IpAddr>().is_err() {
        builder = builder.resolve_to_addrs(host, pinned_addrs);
    }
    let client = builder
        .build()
        .map_err(|err| format!("failed building pinned reqwest client: {err}"))?;
    let mut req = client
        .get(discovery_url)
        .header("Accept-Encoding", "identity");
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        match preset {
            flm_common::tiers::CloudProviderPreset::Google => {
                req = req.header("x-goog-api-key", key);
            }
            flm_common::tiers::CloudProviderPreset::Anthropic => {
                req = req
                    .header(flm_chat::remote_providers::ANTHROPIC_API_KEY_HEADER, key)
                    .header(
                        flm_chat::remote_providers::ANTHROPIC_API_VERSION_HEADER,
                        flm_chat::remote_providers::ANTHROPIC_API_VERSION_2023_06_01,
                    );
            }
            flm_common::tiers::CloudProviderPreset::OpenAi
            | flm_common::tiers::CloudProviderPreset::Mistral
            | flm_common::tiers::CloudProviderPreset::OpenRouter
            | flm_common::tiers::CloudProviderPreset::Groq
            | flm_common::tiers::CloudProviderPreset::DeepSeek
            | flm_common::tiers::CloudProviderPreset::FlmServe
            | flm_common::tiers::CloudProviderPreset::Custom => {
                req = req.bearer_auth(key);
            }
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|err| format!("pinned probe request failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("pinned probe returned HTTP {}", resp.status()));
    }
    if let Some(len) = resp.content_length()
        && len > MAX_PROBE_BODY_BYTES as u64
    {
        return Err(format!(
            "probe Content-Length {len} exceeds {MAX_PROBE_BODY_BYTES}"
        ));
    }
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("probe body stream error: {e}"))?;
        if buf.len().saturating_add(chunk.len()) > MAX_PROBE_BODY_BYTES {
            return Err("probe response body exceeded byte limit".to_owned());
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in probe response: {e}"))
}

/// Handle `POST /v1/flm/models/probe-remote` (`L116.D.1`).
///
/// # Errors
/// Returns [`ApiError`] if `remote_model_id` or `preset` is invalid, `api_key` attempts host secret
/// exfiltration, or `endpoint_url` violates SSRF policy.
#[cfg(not(target_arch = "wasm32"))]
pub async fn handle_probe_remote_model(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<ProbeRemoteModelRequest>,
) -> Result<Json<flm_chat::remote_providers::ProbedRemoteModelCapabilities>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids /v1/flm/models/probe-remote",
        ));
    }
    if req.remote_model_id.trim().is_empty() {
        return Err(ApiError::bad_request(
            "remote_model_id must not be empty for /v1/flm/models/probe-remote",
        ));
    }
    reject_secret_reference_in_http_api_key(req.api_key.as_deref())?;
    let preset = parse_cloud_preset_slug(&req.preset)?;
    let fallback = flm_chat::remote_providers::ProbedRemoteModelCapabilities::from_inferred(
        preset,
        &req.endpoint_url,
        &req.remote_model_id,
        req.custom_display_name.as_deref(),
    );
    let discovery_url = preset.models_discovery_url(&req.endpoint_url, &req.remote_model_id);
    let pinned_target = if req.endpoint_url.trim().is_empty() {
        match resolve_validated_remote_endpoint(&discovery_url).await {
            Ok(resolved) => Some(resolved),
            Err(err) => {
                tracing::debug!(error = %err, "default provider endpoint DNS unavailable during probe; using inferred capabilities");
                None
            }
        }
    } else {
        if !matches!(
            preset,
            flm_common::tiers::CloudProviderPreset::Custom
                | flm_common::tiers::CloudProviderPreset::FlmServe
        ) && req.api_key.as_deref().is_none_or(|k| k.trim().is_empty())
        {
            return Err(ApiError::bad_request(
                "custom endpoint_url override on a named cloud preset requires an explicit literal api_key",
            ));
        }
        let resolved = resolve_validated_remote_endpoint(&discovery_url).await?;
        crate::middleware::tls::validate_transport_url(
            &discovery_url,
            state.config.allow_insecure_transport,
        )?;
        Some(resolved)
    };

    #[cfg(feature = "client")]
    if let Some((host, pinned_addrs)) = pinned_target {
        match fetch_pinned_probe_metadata_json(
            preset,
            &discovery_url,
            &host,
            &pinned_addrs,
            req.api_key.as_deref(),
        )
        .await
        {
            Ok(body) => {
                if let Some(probed) = flm_chat::remote_providers::parse_provider_model_metadata_json(
                    preset,
                    &req.endpoint_url,
                    &req.remote_model_id,
                    req.custom_display_name.as_deref(),
                    &body,
                ) {
                    flm_config::cache_probed_cloud_model_metadata(
                        preset,
                        &req.remote_model_id,
                        flm_config::InferredCloudModelMetadata {
                            context_window: probed.context_window,
                            modalities: flm_config::model_tiers::CloudModalitySupport {
                                vision: probed.supports_vision,
                                audio: probed.supports_audio,
                                video: probed.supports_video,
                            },
                            supports_tools: probed.supports_tools,
                            supports_thinking: probed.supports_thinking,
                            suggested_tier: probed.suggested_tier,
                            cost_per_m_input_usd: probed.cost_per_m_input_usd,
                            cost_per_m_output_usd: probed.cost_per_m_output_usd,
                        },
                    );
                    return Ok(Json(probed));
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, url = %discovery_url, "pinned remote model probe failed; falling back to inferred capabilities");
            }
        }
    }
    #[cfg(not(feature = "client"))]
    if let Some((_host, _addrs)) = pinned_target {}

    Ok(Json(fallback))
}

fn parse_tier_slot_or_alias(
    raw: &str,
    prefer_cloud: bool,
) -> Result<flm_common::tiers::ModelTierSlot, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fast" => Ok(if prefer_cloud {
            flm_common::tiers::ModelTierSlot::SmallCloud
        } else {
            flm_common::tiers::ModelTierSlot::Tiny
        }),
        "smart" | "reasoning" => Ok(if prefer_cloud {
            flm_common::tiers::ModelTierSlot::LargeCloud
        } else {
            flm_common::tiers::ModelTierSlot::Large
        }),
        other => other.parse::<flm_common::tiers::ModelTierSlot>(),
    }
}

/// Response payload returned by `POST /v1/flm/models/add-remote` (`L116.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AddRemoteCatalogueModelResponse {
    /// Registered model identifier in the remote catalogue.
    pub id: String,
    /// Human-readable display label resolved for this remote model.
    pub display_name: String,
    /// Active cloud tier slot assigned to this model, if requested.
    pub assigned_active_tier: Option<String>,
}

/// Handle `POST /v1/flm/models/add-remote` (`L116.D.1`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if tier or tag arguments are invalid.
#[cfg(not(target_arch = "wasm32"))]
pub async fn handle_add_remote_catalogue_model(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<AddRemoteCatalogueModelRequest>,
) -> Result<Json<AddRemoteCatalogueModelResponse>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids /v1/flm/models/add-remote",
        ));
    }
    if req.remote_model_id.trim().is_empty() {
        return Err(ApiError::bad_request("remote_model_id must not be empty"));
    }
    reject_secret_reference_in_http_api_key(req.api_key.as_deref())?;
    let preset = parse_cloud_preset_slug(&req.preset)?;
    let has_explicit_key = req.api_key.as_deref().is_some_and(|k| !k.trim().is_empty());
    let has_custom_endpoint = !req.endpoint_url.trim().is_empty();
    if matches!(
        preset,
        flm_common::tiers::CloudProviderPreset::Custom
            | flm_common::tiers::CloudProviderPreset::FlmServe
    ) && !has_custom_endpoint
    {
        return Err(ApiError::bad_request(
            "endpoint_url is required when preset is 'custom' or 'flm_serve'",
        ));
    }
    let mut entry = flm_config::RemoteModelEntryConfig::from_preset(
        preset,
        &req.remote_model_id,
        req.api_key,
        req.display_name,
    )
    .map_err(|e| ApiError::bad_request(e.to_string()))?;
    if has_custom_endpoint {
        let custom_ep = req.endpoint_url.trim();
        let default_host = crate::config::extract_host_from_url(&entry.endpoint_url);
        let override_host = crate::config::extract_host_from_url(custom_ep);
        if default_host != override_host && !has_explicit_key {
            return Err(ApiError::bad_request(
                "overriding endpoint_url host on a cloud preset requires an explicit literal api_key (prevents ambient env: key exfiltration)",
            ));
        }
        custom_ep.clone_into(&mut entry.endpoint_url);
    }
    let _resolved_addrs = validate_remote_endpoint_ssrf(&entry.endpoint_url).await?;
    crate::middleware::tls::validate_transport_url(
        &entry.endpoint_url,
        state.config.allow_insecure_transport,
    )?;
    if !req.use_case_tags.is_empty() {
        let mut tags = std::collections::BTreeSet::new();
        for raw in &req.use_case_tags {
            let tag = raw
                .parse::<flm_common::tiers::ModelUseCaseTag>()
                .map_err(ApiError::bad_request)?;
            tags.insert(tag);
        }
        entry.use_case_tags = tags;
    }
    let active_slot = match req
        .assign_active_tier
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(s) => {
            let slot = parse_tier_slot_or_alias(s, true).map_err(ApiError::bad_request)?;
            if !slot.is_cloud() {
                return Err(ApiError::bad_request(format!(
                    "remote model `{}` can only be assigned to `small_cloud` or `large_cloud`, not `{}`",
                    entry.id, slot
                )));
            }
            Some(slot)
        }
        None => None,
    };
    let resolved_display_name = entry.resolved_display_name();
    let model_id = if let crate::state::TrajectoryStoreAttachment::Attached(ref app) =
        state.trajectory_store
    {
        app.upsert_remote_catalogue_model(entry, active_slot)
            .await
            .map_err(|e| ApiError::bad_request(e.to_string()))?
    } else {
        entry.id.clone()
    };
    Ok(Json(AddRemoteCatalogueModelResponse {
        id: model_id,
        display_name: resolved_display_name,
        assigned_active_tier: active_slot.map(|slot| slot.as_str().to_owned()),
    }))
}

/// Handle `POST /v1/flm/models/set-tier` (`L116.D.1`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if the tier slot or locality check fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn handle_set_active_tier_model(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<SetActiveTierModelRequest>,
) -> Result<Json<flm_common::tiers::ActiveTierRoster>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids POST /v1/flm/models/set-tier",
        ));
    }
    let slot = parse_tier_slot_or_alias(&req.tier, false).map_err(ApiError::bad_request)?;
    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store {
        let roster = app
            .assign_active_tier_model(slot, req.model_id)
            .await
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        return Ok(Json(roster));
    }
    let mut roster = flm_common::tiers::ActiveTierRoster::default();
    let model_opt = req.model_id.filter(|s| !s.trim().is_empty());
    roster
        .set_active(slot, model_opt, slot.is_cloud())
        .map_err(ApiError::bad_request)?;
    Ok(Json(roster))
}

/// Handle `POST /v1/flm/tiers/schedule-turn` (`L116.D.1`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if the directive or tier scheduling fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn handle_schedule_turn_with_pre_agent(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<ScheduleTurnWithPreAgentRequest>,
) -> Result<Json<flm_common::tiers::TurnScheduleTrace>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids POST /v1/flm/tiers/schedule-turn",
        ));
    }
    let directive = if let Some(model_id) = req
        .pin_model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        flm_common::tiers::TurnRoutingDirective::PinModel {
            model_id: model_id.to_owned(),
            thinking_override: None,
        }
    } else if let Some(tier_str) = req
        .pin_tier
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let tier = parse_tier_slot_or_alias(tier_str, false).map_err(ApiError::bad_request)?;
        flm_common::tiers::TurnRoutingDirective::PinTier {
            tier,
            thinking_override: None,
        }
    } else {
        let policy = match req
            .cloud_policy
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(raw) => raw
                .parse::<flm_common::tiers::TurnCloudPolicy>()
                .map_err(ApiError::bad_request)?,
            None => flm_common::tiers::TurnCloudPolicy::Auto,
        };
        flm_common::tiers::TurnRoutingDirective::SmartSchedule {
            cloud_policy: policy,
        }
    };

    let trace = execute_turn_schedule_trace(
        &state,
        &req.user_request,
        directive,
        req.estimated_prompt_tokens,
    )
    .await?;
    Ok(Json(trace))
}

async fn execute_turn_schedule_trace(
    state: &AppState,
    user_request: &str,
    directive: flm_common::tiers::TurnRoutingDirective,
    estimated_prompt_tokens: usize,
) -> Result<flm_common::tiers::TurnScheduleTrace, ApiError> {
    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store {
        let plan = app
            .schedule_turn_with_pre_agent(user_request, directive, estimated_prompt_tokens)
            .await
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        let target_model = &plan.final_model_id;
        let mounted = match app.mount_tier_target_backend(target_model) {
            Ok(flag) => flag,
            Err(err) => {
                tracing::debug!(
                    target_model = %target_model,
                    error = %err,
                    "mount_tier_target_backend returned non-mounted status"
                );
                false
            }
        };
        if !mounted
            && !flm_config::is_os_system_model_id(target_model)
            && app.resolve_remote_or_peer_backend(target_model).is_none()
            && app.inner().active_turns.lock().await.is_empty()
            && let Some(mounter) = app.local_model_mounter()
            && let Err(err) = mounter.mount_local_model(app, target_model).await
        {
            tracing::warn!(
                target_model = %target_model,
                error = %err,
                "failed to mount routed local model during HTTP API auto-routing"
            );
        }
        return Ok(plan.trace);
    }

    let mut roster = flm_common::tiers::ActiveTierRoster::default();
    let backend_model = state.backend.model_name().to_owned();
    roster
        .set_active(
            flm_common::tiers::ModelTierSlot::Small,
            Some(backend_model.clone()),
            false,
        )
        .map_err(ApiError::bad_request)?;
    let snapshot = flm_runtime::SchedulerRuntimeSnapshot {
        roster,
        smart_scheduler_enabled: true,
        coalesce_in_flight_prefill: true,
        reuse_resident_model: true,
        dynamic_free_prefill_upgrade: true,
        active_local_model_id: Some(backend_model),
        in_flight_agent_count: usize::try_from(
            state
                .active_requests
                .load(std::sync::atomic::Ordering::Relaxed),
        )
        .unwrap_or_else(|_err| usize::default()),
        in_flight_prefill_tokens: 0,
        prefill_chunk_capacity: flm_runtime::DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
        is_offline: false,
        ..flm_runtime::SchedulerRuntimeSnapshot::default()
    };
    let admission = flm_runtime::SmartTierScheduler::plan_initial_admission(
        &snapshot,
        directive,
        estimated_prompt_tokens,
    )
    .map_err(ApiError::bad_request)?;
    let final_plan = flm_runtime::SmartTierScheduler::finalize_execution_plan(
        &snapshot,
        &admission,
        None,
        0,
        estimated_prompt_tokens,
    );
    Ok(final_plan.trace)
}

/// Resolves a routed model selector (`"auto"`, `"auto:local"`, `"auto:cloud"`, `"tier:<slot>"`)
/// on an incoming HTTP API request into a concrete model and [`flm_common::tiers::TurnScheduleTrace`].
///
/// Returns `Ok(None)` when `raw_model` is `None` or names a concrete model directly.
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if `x-flm-cloud-policy` or the routed tier cannot be scheduled.
pub async fn resolve_routed_model_selector(
    state: &AppState,
    headers: &HeaderMap,
    raw_model: Option<&str>,
    user_request: &str,
    estimated_prompt_tokens: usize,
) -> Result<Option<flm_common::tiers::TurnScheduleTrace>, ApiError> {
    let header_policy = match headers.get(names::HEADER_FLM_CLOUD_POLICY) {
        Some(val) => {
            let s = val.to_str().map_err(|err| {
                ApiError::bad_request(format!(
                    "invalid UTF-8 in x-flm-cloud-policy request header: {err}"
                ))
            })?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(
                    trimmed
                        .parse::<flm_common::tiers::TurnCloudPolicy>()
                        .map_err(ApiError::bad_request)?,
                )
            }
        }
        None => None,
    };
    let Some(raw) = raw_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let selector = flm_common::tiers::ModelSelector::parse(raw).map_err(ApiError::bad_request)?;
    let directive = match selector {
        flm_common::tiers::ModelSelector::Auto(cloud_policy) => {
            let effective_policy = header_policy.unwrap_or(cloud_policy);
            flm_common::tiers::TurnRoutingDirective::SmartSchedule {
                cloud_policy: effective_policy,
            }
        }
        flm_common::tiers::ModelSelector::Tier(tier) => {
            flm_common::tiers::TurnRoutingDirective::PinTier {
                tier,
                thinking_override: None,
            }
        }
        flm_common::tiers::ModelSelector::Model(_) => return Ok(None),
    };
    let trace = execute_turn_schedule_trace(
        state,
        user_request,
        directive,
        estimated_prompt_tokens.max(16),
    )
    .await?;
    Ok(Some(trace))
}

/// Stamps `x-flm-routed-model`, `x-flm-routing-tier`, and `x-flm-routing-badge` headers onto `resp`.
pub fn stamp_routing_trace_headers(
    resp: &mut Response,
    trace: &flm_common::tiers::TurnScheduleTrace,
) {
    match http::HeaderValue::from_str(&trace.final_model_id) {
        Ok(val) => {
            resp.headers_mut()
                .insert(names::HEADER_FLM_ROUTED_MODEL, val);
        }
        Err(err) => {
            tracing::debug!(error = %err, "Skipping invalid x-flm-routed-model header value");
        }
    }
    if let Some(tier) = trace.final_tier {
        match http::HeaderValue::from_str(tier.as_str()) {
            Ok(val) => {
                resp.headers_mut()
                    .insert(names::HEADER_FLM_ROUTING_TIER, val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "Skipping invalid x-flm-routing-tier header value");
            }
        }
    }
    let ascii_badge = sanitize_http_header_ascii(&trace.routing_summary_badge);
    if !ascii_badge.is_empty() {
        match http::HeaderValue::from_str(&ascii_badge) {
            Ok(val) => {
                resp.headers_mut()
                    .insert(names::HEADER_FLM_ROUTING_BADGE, val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "Skipping invalid x-flm-routing-badge header value");
            }
        }
    }
}

fn sanitize_http_header_ascii(raw: &str) -> String {
    let normalized = raw.replace('\u{00B7}', "|").replace('\u{2192}', "->");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        if matches!(ch, ' '..='~') {
            out.push(ch);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use axum::response::IntoResponse;
    use flm_common::GenerationConfig;

    use super::*;
    use crate::{
        backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
        config::ServeConfig,
    };

    #[derive(Debug)]
    struct TestBackend;

    impl InferenceBackend for TestBackend {
        fn model_name(&self) -> &'static str {
            "flm-mock"
        }

        fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
            Ok(ChatTemplateStyle::Bailing)
        }

        fn model_descriptor(&self) -> ModelDescriptor {
            ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            None
        }

        fn adapter_name(&self) -> String {
            "Test Adapter".to_owned()
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2, 3])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok("ok".to_owned())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
        }

        fn generate_stream(
            &self,
            _prompt: &str,
            _config: Option<&GenerationConfig>,
            _max_tokens: Option<usize>,
            _seed: Option<u64>,
            _greedy: bool,
            callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
        ) -> Result<String, String> {
            if !callback("ok", 1)? {
                return Ok("aborted".to_owned());
            }
            Ok("ok".to_owned())
        }
    }

    #[tokio::test]
    async fn resolve_routed_model_selector_and_stamp_headers() {
        let backend = Arc::new(TestBackend);
        let state = AppState::new(backend, ServeConfig::default());
        let headers = HeaderMap::new();

        // 1. Concrete model name returns Ok(None) (not routed)
        let concrete =
            resolve_routed_model_selector(&state, &headers, Some("flm-mock"), "Hello there!", 16)
                .await
                .expect("concrete selector");
        assert!(concrete.is_none());

        // 2. "auto" resolves through SmartTierScheduler and returns a TurnScheduleTrace
        let auto_trace =
            resolve_routed_model_selector(&state, &headers, Some("auto"), "Hello there!", 16)
                .await
                .expect("auto selector")
                .expect("must produce trace");
        assert_eq!(auto_trace.final_model_id, "flm-mock");
        assert_eq!(
            auto_trace.final_tier,
            Some(flm_common::tiers::ModelTierSlot::Small)
        );

        // 3. "auto:local" and "tier:small" resolve cleanly
        let auto_local = resolve_routed_model_selector(
            &state,
            &headers,
            Some("auto:local"),
            "Explain ownership",
            32,
        )
        .await
        .expect("auto:local selector")
        .expect("must produce trace");
        assert_eq!(auto_local.final_model_id, "flm-mock");

        let tier_small = resolve_routed_model_selector(
            &state,
            &headers,
            Some("tier:small"),
            "Explain ownership",
            32,
        )
        .await
        .expect("tier:small selector")
        .expect("must produce trace");
        assert_eq!(tier_small.final_model_id, "flm-mock");

        // 4. stamp_routing_trace_headers attaches x-flm-routed-model, x-flm-routing-tier, x-flm-routing-badge
        let mut resp = "ok".into_response();
        stamp_routing_trace_headers(&mut resp, &auto_trace);
        assert_eq!(
            resp.headers()
                .get(names::HEADER_FLM_ROUTED_MODEL)
                .map(|v| v.to_str().expect("ASCII routed-model header")),
            Some("flm-mock")
        );
        assert_eq!(
            resp.headers()
                .get(names::HEADER_FLM_ROUTING_TIER)
                .map(|v| v.to_str().expect("ASCII routing-tier header")),
            Some("small")
        );
        assert!(
            resp.headers()
                .get(names::HEADER_FLM_ROUTING_BADGE)
                .is_some()
        );

        // 5. GET /v1/models includes both physical model and "auto"
        let models = collect_cluster_model_entries(&state, &headers).await;
        assert!(models.iter().any(|m| m.id == "flm-mock"));
        assert!(models.iter().any(|m| m.id == "auto"));
    }
}
