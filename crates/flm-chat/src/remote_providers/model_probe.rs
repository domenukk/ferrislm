#![forbid(unsafe_code)]
//! Live API metadata auto-discovery for cloud and remote models.
//!
//! Provides `probe_remote_model_capabilities` and `parse_provider_model_metadata_json`
//! for `Google Gemini`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, and `flm-serve`.

use std::{collections::BTreeSet, time::Duration};

use flm_config::{
    infer_known_cloud_model_metadata,
    tiers::{CloudProviderPreset, ModelTierSlot, ModelUseCaseTag},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::remote_providers::{
    ANTHROPIC_API_KEY_HEADER, ANTHROPIC_API_VERSION_2023_06_01, ANTHROPIC_API_VERSION_HEADER,
};

/// Timeout (`15,000 ms`) for live `/models` metadata introspection requests over mobile/cellular links.
pub const MODEL_PROBE_TIMEOUT_MS: u64 = 15_000;

const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(25);
const PROBE_TCP_KEEPALIVE: Duration = Duration::from_secs(15);

/// Discovered or inferred capabilities and context size for a remote cloud model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbedRemoteModelCapabilities {
    /// Canonical catalogue identifier (`"{preset}/{remote_model_id}"`).
    pub catalogue_id: String,
    /// Provider model slug configured by the caller.
    pub remote_model_id: String,
    /// Resolved friendly display name (`"{host}/{remote_model_id}"` or API `displayName`).
    pub display_name: String,
    /// Context window in tokens (`inputTokenLimit` / `max_context_length`).
    pub context_window: u32,
    /// Supports image/vision inputs.
    pub supports_vision: bool,
    /// Supports audio/voice inputs.
    pub supports_audio: bool,
    /// Supports video inputs.
    pub supports_video: bool,
    /// Supports tool/function calling.
    pub supports_tools: bool,
    /// Supports `<think>` / reasoning tokens.
    pub supports_thinking: bool,
    /// Suggested active cloud tier (`SmallCloud` vs `LargeCloud`).
    pub suggested_tier: ModelTierSlot,
    /// Automatically derived special use-case tags.
    pub suggested_tags: BTreeSet<ModelUseCaseTag>,
    /// Approximate input cost in USD per 1M tokens.
    pub cost_per_m_input_usd: f32,
    /// Approximate output cost in USD per 1M tokens.
    pub cost_per_m_output_usd: f32,
    /// Whether metadata was verified against a live HTTP response from the provider endpoint.
    pub verified_from_live_api: bool,
}

impl ProbedRemoteModelCapabilities {
    /// Constructs baseline capabilities using deterministic family inference (offline-safe).
    #[must_use]
    pub fn from_inferred(
        preset: CloudProviderPreset,
        endpoint_url: &str,
        remote_model_id: &str,
        custom_display_name: Option<&str>,
    ) -> Self {
        let clean_slug = remote_model_id.trim();
        let eff_endpoint = if endpoint_url.trim().is_empty() {
            preset.default_endpoint()
        } else {
            endpoint_url.trim()
        };
        let inferred = infer_known_cloud_model_metadata(preset, clean_slug);
        let display_name = custom_display_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || CloudProviderPreset::fallback_display_name(eff_endpoint, clean_slug),
                ToOwned::to_owned,
            );
        let suggested_tags = ModelUseCaseTag::derive_default_tags(
            clean_slug,
            inferred.supports_vision(),
            inferred.supports_audio(),
            inferred.supports_tools,
        );
        Self {
            catalogue_id: format!("{}/{clean_slug}", preset.as_str()),
            remote_model_id: clean_slug.to_owned(),
            display_name,
            context_window: inferred.context_window,
            supports_vision: inferred.supports_vision(),
            supports_audio: inferred.supports_audio(),
            supports_video: inferred.supports_video(),
            supports_tools: inferred.supports_tools,
            supports_thinking: inferred.supports_thinking,
            suggested_tier: inferred.suggested_tier,
            suggested_tags,
            cost_per_m_input_usd: inferred.cost_per_m_input_usd,
            cost_per_m_output_usd: inferred.cost_per_m_output_usd,
            verified_from_live_api: false,
        }
    }
}

fn locate_model_object<'a>(root: &'a Value, model_id: &str) -> Option<&'a Value> {
    let clean_target = model_id.trim().trim_start_matches("models/");
    if root.get("inputTokenLimit").is_some()
        || root.get("max_context_length").is_some()
        || root.get("context_length").is_some()
    {
        return Some(root);
    }
    let array = root
        .get("data")
        .and_then(Value::as_array)
        .or_else(|| root.get("models").and_then(Value::as_array))?;
    array.iter().find(|item| {
        let id_str = item
            .get("id")
            .or_else(|| item.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let clean_id = id_str.trim().trim_start_matches("models/");
        clean_id.eq_ignore_ascii_case(clean_target)
    })
}

/// Parses provider `/models` JSON payload (`Google Gemini`, `Mistral`, `OpenRouter`, `OpenAI`, `Anthropic`, `flm-serve`)
/// and enriches [`ProbedRemoteModelCapabilities`].
#[must_use]
pub fn parse_provider_model_metadata_json(
    preset: CloudProviderPreset,
    endpoint_url: &str,
    remote_model_id: &str,
    custom_display_name: Option<&str>,
    json_str: &str,
) -> Option<ProbedRemoteModelCapabilities> {
    let root: Value = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(
                error = %err,
                model_id = %remote_model_id,
                "failed to parse provider model metadata JSON"
            );
            return None;
        }
    };
    let model_obj = locate_model_object(&root, remote_model_id)?;
    let mut probed = ProbedRemoteModelCapabilities::from_inferred(
        preset,
        endpoint_url,
        remote_model_id,
        custom_display_name,
    );

    if let Some(ctx) = model_obj
        .get("inputTokenLimit")
        .or_else(|| model_obj.get("max_context_length"))
        .or_else(|| model_obj.get("context_length"))
        .or_else(|| model_obj.get("context_window"))
        .and_then(Value::as_u64)
        .map(|v| match u32::try_from(v).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        })
        .filter(|&v| v > 0 && v < u32::MAX)
    {
        probed.context_window = ctx;
    }

    if custom_display_name.is_none_or(|s| s.trim().is_empty())
        && let Some(api_title) = model_obj
            .get("displayName")
            .or_else(|| model_obj.get("display_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        api_title.clone_into(&mut probed.display_name);
    }

    if let Some(caps) = model_obj.get("capabilities").and_then(Value::as_object) {
        if let Some(vision) = caps.get("vision").and_then(Value::as_bool) {
            probed.supports_vision = vision;
        }
        if let Some(tools) = caps
            .get("function_calling")
            .or_else(|| caps.get("tools"))
            .and_then(Value::as_bool)
        {
            probed.supports_tools = tools;
        }
        if let Some(audio) = caps.get("audio").and_then(Value::as_bool) {
            probed.supports_audio = audio;
        }
    }

    if let Some(thinking) = model_obj.get("thinking").and_then(Value::as_bool) {
        probed.supports_thinking = thinking;
    }

    if let Some(modalities) = model_obj
        .get("architecture")
        .and_then(|a| a.get("input_modalities"))
        .and_then(Value::as_array)
    {
        let mod_strs: Vec<&str> = modalities.iter().filter_map(Value::as_str).collect();
        probed.supports_vision = mod_strs.iter().any(|m| *m == "image" || *m == "vision");
        probed.supports_audio = mod_strs.contains(&"audio");
        probed.supports_video = mod_strs.contains(&"video");
    }

    probed.suggested_tags = ModelUseCaseTag::derive_default_tags(
        &probed.remote_model_id,
        probed.supports_vision,
        probed.supports_audio,
        probed.supports_tools,
    );
    probed.verified_from_live_api = true;
    Some(probed)
}

/// Validates a model-probe URL and refuses cleartext `http://` when `api_key` is present on a
/// non-loopback host, returning `(normalized_url, host_without_brackets, effective_port)`.
///
/// # Errors
/// Returns an error string if `url` is malformed or would transmit `api_key` in cleartext over non-loopback HTTP.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate_probe_endpoint_transport(
    url: &str,
    api_key: Option<&str>,
) -> Result<(String, String, u16), String> {
    let parsed = super::parse_endpoint_url(url).map_err(|err| format!("probe {err}"))?;
    let has_api_key = api_key.map(str::trim).is_some_and(|k| !k.is_empty());
    if has_api_key && parsed.scheme == super::EndpointScheme::Http && !parsed.is_loopback_host() {
        return Err(format!(
            "refusing to transmit API credentials over non-loopback cleartext HTTP during model probe to '{}'; use https:// or a loopback host",
            parsed.canonical_host
        ));
    }
    Ok((
        parsed.to_normalized_url(),
        parsed.host_without_brackets().to_owned(),
        parsed.effective_port(),
    ))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) async fn resolve_ssrf_safe_probe_addrs(
    url: &str,
    api_key: Option<&str>,
) -> Result<(String, String, Vec<std::net::SocketAddr>), String> {
    resolve_ssrf_safe_probe_addrs_with_options(url, api_key, false).await
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn resolve_ssrf_safe_probe_addrs_with_options(
    url: &str,
    api_key: Option<&str>,
    allow_loopback: bool,
) -> Result<(String, String, Vec<std::net::SocketAddr>), String> {
    let (normalized_url, host, port) = validate_probe_endpoint_transport(url, api_key)?;
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(&host) {
        if !(allow_loopback && ip.is_loopback()) && flm_config::ssrf::is_non_global_ip(&ip) {
            return Err(format!("SSRF blocked probe IP {ip} for '{host}'"));
        }
        return Ok((
            normalized_url,
            host,
            vec![std::net::SocketAddr::new(ip, port)],
        ));
    }
    let is_loopback_name = allow_loopback
        && (host.eq_ignore_ascii_case("localhost")
            || host.to_ascii_lowercase().ends_with(".localhost"));
    if !is_loopback_name && flm_config::ssrf::is_ssrf_blocked_hostname(&host) {
        return Err(format!("SSRF blocked probe hostname '{host}'"));
    }
    let resolved: Vec<std::net::SocketAddr> = tokio::time::timeout(
        DNS_LOOKUP_TIMEOUT,
        tokio::net::lookup_host((host.as_str(), port)),
    )
    .await
    .map_err(|elapsed| format!("DNS resolution timed out after {elapsed} for '{host}:{port}'"))?
    .map_err(|e| format!("DNS resolution failed for '{host}:{port}': {e}"))?
    .collect();
    if resolved.is_empty() {
        return Err(format!(
            "DNS resolution returned 0 addresses for '{host}:{port}'"
        ));
    }
    for addr in &resolved {
        let ip = addr.ip();
        if !(allow_loopback && ip.is_loopback()) && flm_config::ssrf::is_non_global_ip(&ip) {
            return Err(format!("SSRF blocked resolved IP {ip} for '{host}'"));
        }
    }
    Ok((normalized_url, host, resolved))
}

const MAX_MODEL_PROBE_BODY_BYTES: usize = 2 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
async fn read_bounded_probe_body_text(resp: reqwest::Response) -> Result<String, String> {
    if let Some(content_len) = resp.content_length()
        && content_len > MAX_MODEL_PROBE_BODY_BYTES as u64
    {
        return Err(format!(
            "remote model probe Content-Length {content_len} exceeds {MAX_MODEL_PROBE_BODY_BYTES} byte limit"
        ));
    }
    let is_gzip = match resp.headers().get("content-encoding") {
        Some(val) => match val.to_str() {
            Ok(enc) => crate::remote_transport::gzip_stream::is_gzip_content_encoding(Some(enc)),
            Err(err) => {
                tracing::trace!(error = %err, "non-ASCII content-encoding header in model probe");
                false
            }
        },
        None => false,
    };
    crate::remote_transport::gzip_stream::read_bounded_response_utf8(
        resp,
        is_gzip,
        MAX_MODEL_PROBE_BODY_BYTES,
        Duration::from_millis(MODEL_PROBE_TIMEOUT_MS),
    )
    .await
    .map_err(|err| format!("remote model probe body error: {err}"))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn send_pinned_model_probe_request(
    preset: CloudProviderPreset,
    normalized_url: &str,
    host: &str,
    resolved_addrs: &[std::net::SocketAddr],
    api_key: Option<&str>,
) -> Result<String, String> {
    if let Err(err) = rustls::crypto::aws_lc_rs::default_provider().install_default() {
        tracing::trace!(error = ?err, "rustls default crypto provider already installed");
    }
    let mut client_builder = reqwest::Client::builder()
        .timeout(Duration::from_millis(MODEL_PROBE_TIMEOUT_MS))
        .pool_idle_timeout(PROBE_POOL_IDLE_TIMEOUT)
        .tcp_keepalive(PROBE_TCP_KEEPALIVE)
        .redirect(reqwest::redirect::Policy::none());
    if host.parse::<std::net::IpAddr>().is_err() {
        client_builder = client_builder.resolve_to_addrs(host, resolved_addrs);
    }
    let client = client_builder
        .build()
        .map_err(|err| format!("failed to build reqwest client for remote model probe: {err}"))?;

    let mut req = client
        .get(normalized_url)
        .header("Accept-Encoding", "gzip, identity");
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        match preset {
            CloudProviderPreset::Google => {
                req = req.header("x-goog-api-key", key);
            }
            CloudProviderPreset::Anthropic => {
                req = req.header(ANTHROPIC_API_KEY_HEADER, key).header(
                    ANTHROPIC_API_VERSION_HEADER,
                    ANTHROPIC_API_VERSION_2023_06_01,
                );
            }
            CloudProviderPreset::OpenAi
            | CloudProviderPreset::Mistral
            | CloudProviderPreset::OpenRouter
            | CloudProviderPreset::Groq
            | CloudProviderPreset::DeepSeek
            | CloudProviderPreset::FlmServe
            | CloudProviderPreset::Custom => {
                req = req.bearer_auth(key);
            }
        }
    }

    let resp = req
        .send()
        .await
        .map_err(|err| format!("remote model probe network error for '{normalized_url}': {err}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "remote model probe non-200 status {} for '{normalized_url}'",
            resp.status()
        ));
    }
    read_bounded_probe_body_text(resp).await
}

/// Queries the remote provider's `/models` endpoint once without falling back to inferred metadata.
///
/// Performs a single DNS resolution with pinned socket addresses and a `15 s` timeout, failing
/// loudly on transport/SSRF violations, HTTP/network errors, or unrecognized model payloads.
///
/// # Errors
/// Returns a descriptive diagnostic string containing the SSRF/transport reason or `"probe failed: ..."`
/// when live verification fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn probe_remote_model_capabilities_strict(
    preset: CloudProviderPreset,
    endpoint_url: &str,
    remote_model_id: &str,
    api_key: Option<&str>,
    custom_display_name: Option<&str>,
) -> Result<ProbedRemoteModelCapabilities, String> {
    let raw_url = preset.models_discovery_url(endpoint_url, remote_model_id);
    let allow_loopback = matches!(preset, CloudProviderPreset::FlmServe)
        && super::parse_endpoint_url(&raw_url).is_ok_and(|p| p.is_loopback_host());
    let (normalized_url, host, resolved_addrs) =
        match resolve_ssrf_safe_probe_addrs_with_options(&raw_url, api_key, allow_loopback).await {
            Ok(triple) => triple,
            Err(reason) => {
                tracing::warn!(
                    url = %raw_url,
                    %reason,
                    "Refusing remote model probe due to SSRF/transport security policy"
                );
                return Err(reason);
            }
        };

    let body =
        send_pinned_model_probe_request(preset, &normalized_url, &host, &resolved_addrs, api_key)
            .await
            .map_err(|err| {
                tracing::debug!(error = %err, url = %normalized_url, "remote model probe failed");
                format!(
                    "probe failed for '{}' at '{}': {err}",
                    remote_model_id.trim(),
                    normalized_url
                )
            })?;

    let Some(probed) = parse_provider_model_metadata_json(
        preset,
        endpoint_url,
        remote_model_id,
        custom_display_name,
        &body,
    ) else {
        return Err(format!(
            "probe failed: model '{}' not verified in live response from '{}'",
            remote_model_id.trim(),
            normalized_url
        ));
    };

    flm_config::cache_probed_cloud_model_metadata(
        preset,
        remote_model_id,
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
    Ok(probed)
}

/// Queries the remote provider's `/models` endpoint (with a `15 s` timeout) to auto-discover
/// `context_window` and multimodal capabilities, gracefully falling back to deterministic family metadata.
#[cfg(not(target_arch = "wasm32"))]
pub async fn probe_remote_model_capabilities(
    preset: CloudProviderPreset,
    endpoint_url: &str,
    remote_model_id: &str,
    api_key: Option<&str>,
    custom_display_name: Option<&str>,
) -> ProbedRemoteModelCapabilities {
    match probe_remote_model_capabilities_strict(
        preset,
        endpoint_url,
        remote_model_id,
        api_key,
        custom_display_name,
    )
    .await
    {
        Ok(probed) => probed,
        Err(reason) => {
            tracing::trace!(
                model = %remote_model_id.trim(),
                %reason,
                "falling back to inferred remote model capabilities after strict probe error"
            );
            ProbedRemoteModelCapabilities::from_inferred(
                preset,
                endpoint_url,
                remote_model_id,
                custom_display_name,
            )
        }
    }
}
