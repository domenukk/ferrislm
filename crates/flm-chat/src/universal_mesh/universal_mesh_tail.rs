//! Tail submodule of `universal_mesh`: in-process MCP transport, `MeshPairingUri` (`flm-node://pair`),
//! `McpConfig` peripheral node registry, and Axum reverse MCP tunnel routes (`L138.C.1`).

use std::{collections::BTreeMap, convert::Infallible, fmt, str::FromStr, sync::Arc};

use axum::{
    Json, Router,
    extract::{Query as AxumQuery, State as AxumState},
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
    routing::{get, post},
};
pub use flm_agent::mcp::{
    DEFAULT_MESH_HOST_DEVICE_TOOLS, FORBIDDEN_DANGEROUS_MESH_TOOLS, MESH_NODE_SERVER_PREFIX,
    MESH_ROUTE_REGISTER, MESH_ROUTE_RESPOND, MESH_ROUTE_TUNNEL, MeshToolDescriptor,
    MeshTunnelRegisterRequest, MeshTunnelRegisterResponse, MeshTunnelRespondAck,
    MeshTunnelRespondRequest, ReverseMcpTunnelClient, ReverseMcpTunnelHub, ReverseMcpTunnelSession,
    is_safe_mesh_peripheral_tool, mesh_node_server_id, normalize_mesh_node_slug,
    strip_dangerous_mesh_tools,
};
use flm_agent::{
    ContentPart, GenerateRequest, Message, Role,
    mcp::{McpError, McpServerAdapter},
};
use flm_config::{
    FlmConfig, SecretRef,
    mcp::{McpConfig, McpServerConfig, McpTransportConfig},
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, LayerRangeSpec, PLACEMENT_LAYER_RANGE_KEY,
        validate_peer_url,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{UniversalPeerNode, wire::MeshHttpErrorEnvelope};

/// Canonical URI prefix for peripheral mesh node pairing (`flm-node://pair`).
pub const MESH_PAIRING_URI_PREFIX: &str = "flm-node://pair";

/// Description prefix stored on `McpServerConfig::description` for paired mesh nodes.
const MESH_DESCRIPTION_PREFIX: &str = "flm-mesh-node:";

/// Prefix used to derive an environment variable name for a paired peer's Bearer token.
const PEER_TOKEN_ENV_PREFIX: &str = "FLM_PEER_TOKEN_";

/// Suffix stripped from an MCP endpoint URL to obtain the peer's base HTTP URL.
const MCP_PATH_SUFFIX: &str = "/mcp";

/// Strongly-typed `flm-node://pair` URI for pairing a remote `UniversalPeerNode` / `EmbeddedServer` (`docs/design/personal_assistant_and_channels.md` §4.1, `L138.C.1`, `L162.A.1`).
///
/// Format:
/// `flm-node://pair?endpoint=https://192.168.1.42:8080/mcp&token=<token>&name=<node_slug>&fp=<sha256_cert_fingerprint>&roles=routing,pipeline,mcp`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshPairingUri {
    /// Normalized node slug (e.g. `"pixel9"`, `"macbook"`).
    pub node_slug: String,
    /// Full HTTP/HTTPS Streamable HTTP MCP endpoint URL (e.g. `"https://192.168.1.42:8080/mcp"`).
    pub endpoint: String,
    /// Bearer authentication token or secret reference (`token=<token>`).
    pub token: String,
    /// Optional SHA-256 TLS certificate fingerprint (`fp=<sha256_cert_fingerprint>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_cert_fingerprint: Option<String>,
    /// Safe `HostDeviceBridge` tools exposed by this node.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Cluster roles enabled for this peer (`routing`, `pipeline`, `mcp`, `L162.A.1`).
    #[serde(default)]
    pub roles: ClusterPeerRoles,
    /// Optional contiguous layer range advertised by this peer (`layers=start..end`, `L162.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_range: Option<LayerRangeSpec>,
}

impl MeshPairingUri {
    /// Constructs and validates a new [`MeshPairingUri`] with default safe `HostDeviceBridge` capabilities
    /// and all cluster roles (`routing`, `pipeline`, `mcp`) enabled.
    ///
    /// # Errors
    /// Returns a descriptive error string if `node_slug`, `endpoint`, or `token` is invalid.
    pub fn new(
        node_slug: impl Into<String>,
        endpoint: impl Into<String>,
        token: impl Into<String>,
    ) -> Result<Self, String> {
        let slug = normalize_mesh_node_slug(&node_slug.into())?;
        let normalized_endpoint = normalize_mcp_endpoint(&endpoint.into())?;
        let trimmed_token = token.into().trim().to_owned();
        let uri = Self {
            node_slug: slug,
            endpoint: normalized_endpoint,
            token: trimmed_token,
            sha256_cert_fingerprint: None,
            capabilities: DEFAULT_MESH_HOST_DEVICE_TOOLS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            roles: ClusterPeerRoles::all(),
            layer_range: None,
        };
        uri.validate()?;
        Ok(uri)
    }

    /// Attaches an optional SHA-256 certificate fingerprint (`fp=<sha256_cert_fingerprint>`).
    #[must_use]
    pub fn with_cert_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        let trimmed = fingerprint.into().trim().to_owned();
        self.sha256_cert_fingerprint = (!trimmed.is_empty()).then_some(trimmed);
        self
    }

    /// Overrides the advertised capability tool list, automatically stripping any `Permission::Dangerous` tools.
    #[must_use]
    pub fn with_capabilities(mut self, capabilities: Vec<String>) -> Self {
        self.capabilities = strip_dangerous_mesh_tools(capabilities);
        self
    }

    /// Overrides the enabled [`ClusterPeerRoles`] for this paired node (`L162.A.1`).
    #[must_use]
    pub const fn with_roles(mut self, roles: ClusterPeerRoles) -> Self {
        self.roles = roles;
        self
    }

    /// Attaches an optional contiguous [`LayerRangeSpec`] (`layers=start..end`, `L162.E.1`).
    #[must_use]
    pub const fn with_layer_range(mut self, layer_range: Option<LayerRangeSpec>) -> Self {
        self.layer_range = layer_range;
        self
    }

    /// Converts this [`MeshPairingUri`] into a [`ClusterPeerConfig`] for `[[placement.peers]]` (`L162.A.1`).
    ///
    /// Derives the base HTTP URL by stripping a trailing `/mcp` if present, and maps `token` to a
    /// [`SecretRef`] (`env:...` or `keychain:...`, or a deterministic `env:FLM_PEER_TOKEN_<SLUG>`
    /// pointer when a raw bearer token is supplied).
    ///
    /// # Errors
    /// Returns a descriptive error string if the URI or derived peer URL/secret reference is invalid.
    pub fn to_cluster_peer_config(&self) -> Result<ClusterPeerConfig, String> {
        self.validate()?;
        let slug = normalize_mesh_node_slug(&self.node_slug)?;
        let trimmed_ep = self.endpoint.trim().trim_end_matches('/');
        let base_url = trimmed_ep
            .strip_suffix(MCP_PATH_SUFFIX)
            .unwrap_or(trimmed_ep)
            .trim_end_matches('/')
            .to_owned();
        validate_peer_url(&base_url).map_err(|e| e.to_string())?;
        let trimmed_tok = self.token.trim();
        let token_ref = if trimmed_tok.starts_with("env:") || trimmed_tok.starts_with("keychain:") {
            Some(
                trimmed_tok
                    .parse::<SecretRef>()
                    .map_err(|e| e.to_string())?,
            )
        } else if matches!(
            trimmed_tok.to_ascii_lowercase().as_str(),
            "none" | "no-auth"
        ) {
            None
        } else {
            let env_var = format!(
                "{PEER_TOKEN_ENV_PREFIX}{}",
                slug.to_ascii_uppercase().replace('-', "_")
            );
            Some(SecretRef::env(env_var))
        };
        Ok(ClusterPeerConfig {
            name: slug,
            url: base_url,
            token_ref,
            tls_cert_fp: self.sha256_cert_fingerprint.clone(),
            roles: self.roles,
            layer_range: self.layer_range,
        })
    }

    /// Validates all fields of this [`MeshPairingUri`].
    ///
    /// # Errors
    /// Returns an error string if the slug, endpoint URL, token, certificate fingerprint, roles, or capability list is invalid.
    pub fn validate(&self) -> Result<(), String> {
        if normalize_mesh_node_slug(&self.node_slug)?.is_empty()
            || normalize_mcp_endpoint(&self.endpoint)?.is_empty()
        {
            return Err("mesh pairing node_slug and endpoint must be non-empty".to_owned());
        }
        if self.token.trim().is_empty() || self.token.chars().any(char::is_whitespace) {
            return Err(
                "mesh pairing token must be a non-empty string without whitespace".to_owned(),
            );
        }
        if let Some(ref fp) = self.sha256_cert_fingerprint {
            validate_cert_fingerprint(fp)?;
        }
        if !self.roles.any_enabled() {
            return Err(
                "mesh pairing URI must enable at least one cluster role (routing, pipeline, or mcp)"
                    .to_owned(),
            );
        }
        if let Some(range) = self.layer_range
            && range.is_empty()
        {
            return Err(format!(
                "mesh pairing URI layer_range '{range}' must have start < end"
            ));
        }
        for cap in &self.capabilities {
            if !is_safe_mesh_peripheral_tool(cap) {
                return Err(format!(
                    "dangerous tool '{cap}' is forbidden in MeshPairingUri capabilities"
                ));
            }
        }
        Ok(())
    }

    /// Parses a `flm-node://pair?...` URI string into a validated [`MeshPairingUri`].
    ///
    /// Redacts any `token=...` query values from all returned error strings (`B-04`).
    ///
    /// # Errors
    /// Returns a descriptive error string (with token values redacted) if the scheme or query parameters are missing or invalid.
    pub fn parse(raw: &str) -> Result<Self, String> {
        Self::parse_inner(raw).map_err(|err| redact_pairing_uri_tokens_in_text(&err))
    }

    fn parse_inner(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let query = trimmed
            .strip_prefix("flm-node://pair?")
            .or_else(|| trimmed.strip_prefix("flm-node://pair/?"))
            .or_else(|| trimmed.strip_prefix("flm://node?"))
            .or_else(|| trimmed.strip_prefix("flm://node/?"))
            .ok_or_else(|| {
                let safe_uri = redact_pairing_uri_tokens_in_text(trimmed);
                format!(
                    "invalid mesh pairing URI '{safe_uri}': must start with 'flm-node://pair?' (or 'flm://node?')"
                )
            })?;

        let mut endpoint: Option<String> = None;
        let mut token: Option<String> = None;
        let mut name: Option<String> = None;
        let mut fp: Option<String> = None;
        let mut caps: Option<Vec<String>> = None;
        let mut roles = ClusterPeerRoles::all();
        let mut layer_range: Option<LayerRangeSpec> = None;

        for pair in query.split('&') {
            if pair.trim().is_empty() {
                continue;
            }
            let (raw_k, raw_v) = pair.split_once('=').ok_or_else(|| {
                let safe_pair = redact_malformed_query_pair(pair);
                format!("malformed query parameter '{safe_pair}' in mesh pairing URI")
            })?;
            let key = raw_k.trim().to_ascii_lowercase();
            let val = percent_decode(raw_v.trim());
            match key.as_str() {
                "endpoint" | "url" => endpoint = Some(val),
                "token" => token = Some(val),
                "name" | "node" | "slug" => name = Some(val),
                "fp" | "fingerprint" if !val.trim().is_empty() => {
                    fp = Some(val);
                }
                "caps" | "capabilities" => {
                    let parsed_caps: Vec<String> = val
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect();
                    caps = Some(strip_dangerous_mesh_tools(parsed_caps));
                }
                "roles" | "role" => {
                    roles = ClusterPeerRoles::parse_query_value(&val)
                        .map_err(|err| redact_secret_value_if_present(err, token.as_deref()))?;
                }
                "layers" | "layer_range" if !val.trim().is_empty() => {
                    layer_range = Some(
                        LayerRangeSpec::parse(&val, PLACEMENT_LAYER_RANGE_KEY).map_err(|e| {
                            redact_secret_value_if_present(e.to_string(), token.as_deref())
                        })?,
                    );
                }
                _ => {}
            }
        }

        let raw_name =
            name.ok_or_else(|| "missing 'name' parameter in flm-node://pair URI".to_owned())?;
        let raw_endpoint = endpoint
            .ok_or_else(|| "missing 'endpoint' parameter in flm-node://pair URI".to_owned())?;
        let raw_token =
            token.ok_or_else(|| "missing 'token' parameter in flm-node://pair URI".to_owned())?;

        let slug = normalize_mesh_node_slug(&raw_name)
            .map_err(|err| redact_secret_value_if_present(err, Some(raw_token.as_str())))?;
        let normalized_endpoint = normalize_mcp_endpoint(&raw_endpoint)
            .map_err(|err| redact_secret_value_if_present(err, Some(raw_token.as_str())))?;
        let effective_caps = caps.unwrap_or_else(|| {
            DEFAULT_MESH_HOST_DEVICE_TOOLS
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        });

        let uri = Self {
            node_slug: slug,
            endpoint: normalized_endpoint,
            token: raw_token.trim().to_owned(),
            sha256_cert_fingerprint: fp,
            capabilities: effective_caps,
            roles,
            layer_range,
        };
        uri.validate()
            .map_err(|err| redact_secret_value_if_present(err, Some(uri.token.as_str())))?;
        Ok(uri)
    }

    /// Formats this [`MeshPairingUri`] as a canonical `flm-node://pair?endpoint=...&token=...&name=...&roles=...` string.
    #[must_use]
    pub fn to_uri_string(&self) -> String {
        let mut out = format!(
            "{MESH_PAIRING_URI_PREFIX}?endpoint={}&token={}&name={}",
            percent_encode_query_delimiters(&self.endpoint),
            percent_encode_query_delimiters(&self.token),
            percent_encode_query_delimiters(&self.node_slug)
        );
        if let Some(ref fp) = self.sha256_cert_fingerprint {
            out.push_str("&fp=");
            out.push_str(&percent_encode_query_delimiters(fp));
        }
        let encoded_caps = self
            .capabilities
            .iter()
            .map(|c| percent_encode_query_delimiters(c))
            .collect::<Vec<_>>()
            .join(",");
        out.push_str("&caps=");
        out.push_str(&encoded_caps);
        out.push_str("&roles=");
        out.push_str(&self.roles.to_query_value());
        if let Some(range) = self.layer_range {
            out.push_str("&layers=");
            out.push_str(&range.to_string());
        }
        out
    }

    /// Returns the `McpConfig::servers` key (`node_<slug>`) for this paired node.
    #[must_use]
    pub fn server_id(&self) -> String {
        mesh_node_server_id(&self.node_slug)
    }

    /// Returns the safe `HostDeviceBridge` tool names exposed by this node.
    #[must_use]
    pub fn safe_exposed_tools(&self) -> Vec<String> {
        let base = if self.capabilities.is_empty() {
            DEFAULT_MESH_HOST_DEVICE_TOOLS
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        } else {
            self.capabilities.clone()
        };
        strip_dangerous_mesh_tools(base)
    }

    /// Returns the canonical bridged tool names (`mcp__<node_slug>__<tool_name>`) for this node.
    #[must_use]
    pub fn canonical_tool_names(&self) -> Vec<String> {
        self.safe_exposed_tools()
            .into_iter()
            .map(|tool| format!("mcp__{}__{tool}", self.node_slug))
            .collect()
    }
}

impl fmt::Display for MeshPairingUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uri_string())
    }
}

impl FromStr for MeshPairingUri {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Summary of a paired peripheral mesh node stored in [`McpConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedMeshNodeSummary {
    /// Canonical node slug (e.g. `"pixel9"`).
    pub node_slug: String,
    /// Server key in `McpConfig::servers` (`"node_pixel9"`).
    pub server_id: String,
    /// Streamable HTTP MCP endpoint URL.
    pub endpoint: String,
    /// Optional SHA-256 TLS certificate fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_cert_fingerprint: Option<String>,
    /// Safe `HostDeviceBridge` tools enabled for this node.
    pub exposed_tools: Vec<String>,
    /// Canonical bridged tool names (`mcp__<node_slug>__<tool_name>`).
    pub canonical_tool_names: Vec<String>,
}

/// Generates a validated `flm-node://pair?...` URI string from its components (`L138.C.1`).
///
/// # Errors
/// Returns a descriptive error string if any parameter fails validation.
pub fn generate_mesh_pairing_uri(
    node_slug: &str,
    endpoint: &str,
    token: &str,
    sha256_cert_fingerprint: Option<&str>,
) -> Result<String, String> {
    let (resolved_slug, resolved_endpoint, resolved_token) =
        if node_slug.trim().starts_with("http://") || node_slug.trim().starts_with("https://") {
            (token, node_slug, endpoint)
        } else {
            (node_slug, endpoint, token)
        };
    let mut uri = MeshPairingUri::new(resolved_slug, resolved_endpoint, resolved_token)?;
    if let Some(fp) = sha256_cert_fingerprint.filter(|s| !s.trim().is_empty()) {
        uri = uri.with_cert_fingerprint(fp);
    }
    uri.validate()?;
    Ok(uri.to_uri_string())
}

/// Registers a [`MeshPairingUri`] into [`McpConfig::servers`] under `node_<slug>`.
///
/// Configures Streamable HTTP transport (`McpTransportConfig::Http`), Bearer token, optional SHA-256
/// certificate fingerprint, and safe `HostDeviceBridge` tool overrides (`Permission::Dangerous`
/// tools explicitly disabled).
///
/// # Errors
/// Returns an error string if `uri` validation or `McpConfig::upsert_server` fails.
pub fn pair_mesh_node_into_mcp_config(
    config: &mut McpConfig,
    uri: &MeshPairingUri,
) -> Result<PairedMeshNodeSummary, String> {
    uri.validate()?;
    let server_id = uri.server_id();
    let exposed_tools = uri.safe_exposed_tools();
    let canonical_tool_names = uri.canonical_tool_names();

    let mut tool_overrides = BTreeMap::new();
    for tool in &exposed_tools {
        tool_overrides.insert(tool.clone(), true);
    }
    for dangerous in FORBIDDEN_DANGEROUS_MESH_TOOLS {
        tool_overrides.insert((*dangerous).to_owned(), false);
    }

    let description =
        encode_mesh_node_description(&uri.node_slug, uri.sha256_cert_fingerprint.as_deref());
    let slug_for_env = normalize_mesh_node_slug(&uri.node_slug)?;
    let trimmed_tok = uri.token.trim();
    let mcp_auth_token = if trimmed_tok.starts_with("env:") || trimmed_tok.starts_with("keychain:")
    {
        Some(trimmed_tok.to_owned())
    } else if matches!(
        trimmed_tok.to_ascii_lowercase().as_str(),
        "none" | "no-auth"
    ) {
        None
    } else {
        Some(format!(
            "env:{PEER_TOKEN_ENV_PREFIX}{}",
            slug_for_env.to_ascii_uppercase().replace('-', "_")
        ))
    };

    let server_cfg = McpServerConfig {
        id: server_id.clone(),
        enabled: true,
        transport: McpTransportConfig::Http {
            url: uri.endpoint.clone(),
            auth_token: mcp_auth_token,
        },
        tool_overrides,
        description: Some(description),
    };
    config
        .upsert_server(server_cfg)
        .map_err(|e| e.to_string())?;

    Ok(PairedMeshNodeSummary {
        node_slug: uri.node_slug.clone(),
        server_id,
        endpoint: uri.endpoint.clone(),
        sha256_cert_fingerprint: uri.sha256_cert_fingerprint.clone(),
        exposed_tools,
        canonical_tool_names,
    })
}

/// Alias for [`pair_mesh_node_into_mcp_config`] registering a paired peer in [`McpConfig`] (`L162.A.1`).
///
/// # Errors
/// Returns an error string if `uri` validation or `McpConfig::upsert_server` fails.
pub fn register_paired_peer_in_config(
    config: &mut McpConfig,
    uri: &MeshPairingUri,
) -> Result<PairedMeshNodeSummary, String> {
    pair_mesh_node_into_mcp_config(config, uri)
}

/// Registers `uri` in `config.mcp` and `config.placement.peers` (`L162.A.1`).
///
/// Updates in-place when a peer with the same `name` already exists.
///
/// # Errors
/// Returns a descriptive error string if `uri` is invalid or `config` validation fails.
pub fn register_cluster_peer_in_config(
    config: &mut FlmConfig,
    uri: &MeshPairingUri,
) -> Result<ClusterPeerConfig, String> {
    let peer = uri.to_cluster_peer_config()?;
    if uri.roles.mcp_tools {
        let summary = register_paired_peer_in_config(&mut config.mcp, uri)?;
        tracing::debug!(server_id = %summary.server_id, "Registered paired cluster MCP node");
    } else if remove_paired_mesh_node(&mut config.mcp, &peer.name) {
        tracing::debug!(peer = %peer.name, "Removed MCP server entry for non-MCP cluster peer");
    }
    if uri.roles.request_routing || uri.roles.layer_range_worker {
        if let Some(existing) = config
            .placement
            .peers
            .iter_mut()
            .find(|p| p.name == peer.name)
        {
            *existing = peer.clone();
        } else {
            config.placement.peers.push(peer.clone());
        }
    } else {
        config.placement.peers.retain(|p| p.name != peer.name);
    }
    config.placement.validate().map_err(|e| e.to_string())?;
    Ok(peer)
}

/// Removes a paired cluster peer by `<name>` or `node_<name>` from both `config.placement.peers`
/// and `config.mcp.servers` (`L162.A.1`).
pub fn remove_cluster_peer_from_config(config: &mut FlmConfig, name_or_server_id: &str) -> bool {
    let trimmed = name_or_server_id.trim();
    if trimmed.is_empty() {
        return false;
    }
    let slug = trimmed
        .strip_prefix(MESH_NODE_SERVER_PREFIX)
        .unwrap_or(trimmed);
    let before_len = config.placement.peers.len();
    config
        .placement
        .peers
        .retain(|p| p.name != slug && p.name != trimmed);
    let removed_placement = config.placement.peers.len() < before_len;
    let removed_mcp = remove_paired_mesh_node(&mut config.mcp, trimmed);
    removed_placement || removed_mcp
}

/// Parses `raw_uri` (`flm-node://pair?...`) and registers the node into `config`.
///
/// # Errors
/// Returns an error string if parsing or registration fails.
pub fn pair_mesh_node_uri(
    config: &mut McpConfig,
    raw_uri: &str,
) -> Result<PairedMeshNodeSummary, String> {
    let uri = MeshPairingUri::parse(raw_uri)?;
    pair_mesh_node_into_mcp_config(config, &uri)
}

/// Lists all paired peripheral mesh nodes (`node_<slug>`) currently configured in `config`.
#[must_use]
pub fn list_paired_mesh_nodes(config: &McpConfig) -> Vec<PairedMeshNodeSummary> {
    let mut nodes = Vec::new();
    for (server_id, server_cfg) in &config.servers {
        let is_mesh_node = server_id.starts_with(MESH_NODE_SERVER_PREFIX)
            || server_cfg
                .description
                .as_deref()
                .is_some_and(|d| d.starts_with(MESH_DESCRIPTION_PREFIX));
        if !is_mesh_node {
            continue;
        }
        let McpTransportConfig::Http { url, .. } = &server_cfg.transport else {
            continue;
        };
        let (decoded_slug, fp) =
            decode_mesh_node_description(server_id, server_cfg.description.as_deref());
        let mut exposed_tools: Vec<String> = server_cfg
            .tool_overrides
            .iter()
            .filter(|&(k, &enabled)| enabled && is_safe_mesh_peripheral_tool(k))
            .map(|(k, _)| k.clone())
            .collect();
        if exposed_tools.is_empty() {
            exposed_tools = DEFAULT_MESH_HOST_DEVICE_TOOLS
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
        }
        let canonical_tool_names = exposed_tools
            .iter()
            .map(|t| format!("mcp__{decoded_slug}__{t}"))
            .collect();
        nodes.push(PairedMeshNodeSummary {
            node_slug: decoded_slug,
            server_id: server_id.clone(),
            endpoint: url.clone(),
            sha256_cert_fingerprint: fp,
            exposed_tools,
            canonical_tool_names,
        });
    }
    nodes
}

/// Removes a paired mesh node from `config` by either `<node_slug>` or `node_<slug>`.
pub fn remove_paired_mesh_node(config: &mut McpConfig, node_slug_or_server_id: &str) -> bool {
    let trimmed = node_slug_or_server_id.trim();
    if trimmed.is_empty() {
        return false;
    }
    let prefixed = mesh_node_server_id(trimmed);
    let removed_prefixed = config.remove_server(&prefixed);
    let removed_raw = if prefixed == trimmed {
        false
    } else {
        config.remove_server(trimmed)
    };
    removed_prefixed || removed_raw
}

fn encode_mesh_node_description(node_slug: &str, fp: Option<&str>) -> String {
    match fp {
        Some(fingerprint) if !fingerprint.trim().is_empty() => {
            format!(
                "{MESH_DESCRIPTION_PREFIX}slug={node_slug};transport=streamable_http;fp={fingerprint}"
            )
        }
        _ => format!("{MESH_DESCRIPTION_PREFIX}slug={node_slug};transport=streamable_http"),
    }
}

fn decode_mesh_node_description(
    server_id: &str,
    description: Option<&str>,
) -> (String, Option<String>) {
    let fallback_slug = server_id
        .strip_prefix(MESH_NODE_SERVER_PREFIX)
        .unwrap_or(server_id)
        .to_owned();
    let Some(desc) = description.and_then(|d| d.strip_prefix(MESH_DESCRIPTION_PREFIX)) else {
        return (fallback_slug, None);
    };
    let mut slug = fallback_slug;
    let mut fp = None;
    for part in desc.split(';') {
        if let Some(s) = part.strip_prefix("slug=")
            && !s.trim().is_empty()
        {
            s.trim().clone_into(&mut slug);
        } else if let Some(f) = part.strip_prefix("fp=")
            && !f.trim().is_empty()
        {
            fp = Some(f.trim().to_owned());
        }
    }
    (slug, fp)
}

fn normalize_mcp_endpoint(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err("mesh endpoint URL must be a non-empty URL without whitespace".to_owned());
    }
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| {
            format!("mesh endpoint URL '{trimmed}' must start with 'http://' or 'https://'")
        })?;
    let (authority, path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    if authority.is_empty() {
        return Err(format!("mesh endpoint URL '{trimmed}' has an empty host"));
    }
    if path.is_empty() || path == "/" {
        Ok(format!("{}/mcp", trimmed.trim_end_matches('/')))
    } else {
        Ok(trimmed.to_owned())
    }
}

fn validate_cert_fingerprint(fp: &str) -> Result<(), String> {
    let trimmed = fp.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    let cleaned: String = hex_part.chars().filter(|&c| c != ':').collect();
    if cleaned.len() < 16 || !cleaned.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid SHA-256 certificate fingerprint '{fp}': expected hex digest"
        ));
    }
    Ok(())
}

fn percent_encode_query_delimiters(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '&' => out.push_str("%26"),
            '=' => out.push_str("%3D"),
            '#' => out.push_str("%23"),
            '+' => out.push_str("%2B"),
            other => out.push(other),
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        if b == b'%'
            && let (Some(&b_hi), Some(&b_lo)) = (bytes.get(i + 1), bytes.get(i + 2))
            && let (Some(hi), Some(lo)) = ((b_hi as char).to_digit(16), (b_lo as char).to_digit(16))
        {
            let nibble_hi = (hi & 0x0f) as u8;
            let nibble_lo = (lo & 0x0f) as u8;
            out.push((nibble_hi << 4) | nibble_lo);
            i += 3;
            continue;
        } else if b == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// -----------------------------------------------------------------------------------------------
// Axum Reverse MCP Tunnel Routes (`/v1/flm/mesh/{register,tunnel,respond}`)
// -----------------------------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct TunnelQueryParams {
    node: String,
    #[serde(default)]
    token: Option<String>,
}

fn extract_bearer_header(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().map_or(None, |s| Some(s.to_owned())))
}

/// Builds a self-contained Axum [`Router`] mounting the Reverse MCP Tunnel routes:
/// - `POST /v1/flm/mesh/register`
/// - `GET /v1/flm/mesh/tunnel`
/// - `POST /v1/flm/mesh/respond`
pub fn mesh_reverse_tunnel_router(hub: Arc<ReverseMcpTunnelHub>) -> Router {
    Router::new()
        .route(MESH_ROUTE_REGISTER, post(http_mesh_tunnel_register))
        .route(MESH_ROUTE_TUNNEL, get(http_mesh_tunnel_sse))
        .route(MESH_ROUTE_RESPOND, post(http_mesh_tunnel_respond))
        .with_state(hub)
}

async fn http_mesh_tunnel_register(
    AxumState(hub): AxumState<Arc<ReverseMcpTunnelHub>>,
    headers: HeaderMap,
    Json(mut req): Json<MeshTunnelRegisterRequest>,
) -> impl IntoResponse {
    if req.auth_token.is_none() {
        req.auth_token = extract_bearer_header(&headers);
    }
    match hub.register_node(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(MeshHttpErrorEnvelope::from_message(err.to_string())),
        )
            .into_response(),
    }
}

async fn http_mesh_tunnel_sse(
    AxumState(hub): AxumState<Arc<ReverseMcpTunnelHub>>,
    headers: HeaderMap,
    AxumQuery(query): AxumQuery<TunnelQueryParams>,
) -> impl IntoResponse {
    let token = query.token.or_else(|| extract_bearer_header(&headers));
    let mut rx = match hub.open_tunnel_stream(&query.node, token.as_deref()) {
        Ok(rx) => rx,
        Err(err) => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(MeshHttpErrorEnvelope::from_message(err.to_string())),
            )
                .into_response();
        }
    };
    let stream = async_stream_from_receiver(&mut rx, query.node);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn async_stream_from_receiver(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<
        flm_agent::mcp::transport::jsonrpc::JsonRpcRequest,
    >,
    node_slug: String,
) -> impl futures::Stream<Item = Result<SseEvent, Infallible>> + Send + 'static {
    let owned_rx = {
        let (_dummy_tx, dummy_rx) = tokio::sync::mpsc::unbounded_channel();
        std::mem::replace(rx, dummy_rx)
    };
    futures::stream::unfold(
        (owned_rx, Some(node_slug)),
        |(mut receiver, mut initial_banner)| async move {
            if let Some(slug) = initial_banner.take() {
                let ev = SseEvent::default().event("connected").data(slug);
                return Some((Ok(ev), (receiver, None)));
            }
            let req = receiver.recv().await?;
            let payload = match serde_json::to_string(&req) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing JsonRpcRequest for reverse tunnel SSE");
                    return None;
                }
            };
            Some((Ok(SseEvent::default().data(payload)), (receiver, None)))
        },
    )
}

async fn http_mesh_tunnel_respond(
    AxumState(hub): AxumState<Arc<ReverseMcpTunnelHub>>,
    headers: HeaderMap,
    Json(mut payload): Json<MeshTunnelRespondRequest>,
) -> impl IntoResponse {
    if payload.auth_token.is_none() {
        payload.auth_token = extract_bearer_header(&headers);
    }
    match hub.submit_response(payload) {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(MeshHttpErrorEnvelope::from_message(err.to_string())),
        )
            .into_response(),
    }
}

impl UniversalPeerNode {
    /// Dials out from this peripheral [`UniversalPeerNode`] to a remote hub (`hub_base_url`),
    /// registering its safe `ToolRegistry` tools (`Permission::Dangerous` stripped) and servicing
    /// incoming `tools/call` requests over the NAT-traversing Reverse MCP Tunnel (`L138.C.1`).
    ///
    /// # Errors
    /// Returns [`McpError`] if registration or opening the reverse tunnel stream fails.
    pub async fn dial_reverse_tunnel(
        &self,
        hub_base_url: &str,
        auth_token: Option<String>,
    ) -> Result<ReverseMcpTunnelSession, McpError> {
        let registry = if self.effective_mcp_config().expose_builtin_tools_as_server {
            (*self.app.inner.tools()).clone()
        } else {
            flm_agent::ToolRegistry::new(flm_agent::Policy::default_desktop())
        };
        let adapter = Arc::new(McpServerAdapter::new(registry));
        let mut client = ReverseMcpTunnelClient::new(self.node_label(), hub_base_url, adapter)?
            .with_extra_tool_specs(Self::mcp_tool_specs());
        if let Some(tok) = auth_token {
            client = client.with_auth_token(tok);
        }
        client.connect().await
    }
}

fn redact_secret_value_if_present(err: String, maybe_secret: Option<&str>) -> String {
    if let Some(secret) = maybe_secret.map(str::trim).filter(|s| !s.is_empty()) {
        err.replace(secret, "[REDACTED]")
    } else {
        err
    }
}

fn redact_malformed_query_pair(pair: &str) -> String {
    let lower = pair.trim().to_ascii_lowercase();
    if lower.starts_with("token") {
        "token=[REDACTED]".to_owned()
    } else {
        pair.to_owned()
    }
}

fn redact_pairing_uri_tokens_in_text(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor < input.len() {
        let Some(slice_lower) = lower.get(cursor..) else {
            break;
        };
        let next_eq = slice_lower.find("token=");
        let next_enc = slice_lower.find("token%3d");
        let matched = match (next_eq, next_enc) {
            (Some(a), Some(b)) => {
                if a <= b {
                    Some((a, 6usize))
                } else {
                    Some((b, 8usize))
                }
            }
            (Some(a), None) => Some((a, 6usize)),
            (None, Some(b)) => Some((b, 8usize)),
            (None, None) => None,
        };
        let Some((rel_pos, prefix_len)) = matched else {
            if let Some(rest) = input.get(cursor..) {
                out.push_str(rest);
            }
            break;
        };
        let abs_pos = cursor.saturating_add(rel_pos);
        let boundary_ok = abs_pos == 0
            || input
                .as_bytes()
                .get(abs_pos.saturating_sub(1))
                .is_some_and(|&b| matches!(b, b'?' | b'&' | b'\'' | b'"' | b' '));
        if !boundary_ok {
            let advance = abs_pos.saturating_add(prefix_len);
            if let Some(seg) = input.get(cursor..advance) {
                out.push_str(seg);
            }
            cursor = advance;
            continue;
        }
        if let Some(before) = input.get(cursor..abs_pos) {
            out.push_str(before);
        }
        out.push_str("token=[REDACTED]");
        let val_start = abs_pos.saturating_add(prefix_len);
        let val_end = input
            .get(val_start..)
            .and_then(|s| s.find(['&', '#', '\'', '"', ' ', '\t', '\r', '\n']))
            .map_or(input.len(), |off| val_start.saturating_add(off));
        cursor = val_end;
    }
    out
}

pub(super) fn parse_incoming_wire_request(
    body_json: &str,
    is_gemini_native: bool,
) -> Result<GenerateRequest, String> {
    let val: Value =
        serde_json::from_str(body_json).map_err(|e| format!("invalid JSON request body: {e}"))?;
    let mut messages = Vec::new();
    if is_gemini_native {
        if let Some(sys_parts) = val
            .get("systemInstruction")
            .and_then(|s| s.get("parts"))
            .and_then(Value::as_array)
        {
            for p in sys_parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    messages.push(Message::new(Role::System, t));
                }
            }
        }
        if let Some(contents) = val.get("contents").and_then(Value::as_array) {
            for c in contents {
                let role = match c.get("role").and_then(Value::as_str).unwrap_or("user") {
                    "model" | "assistant" => Role::Assistant,
                    _ => Role::User,
                };
                if let Some(parts) = c.get("parts").and_then(Value::as_array) {
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            messages.push(Message::new(role, t));
                        }
                    }
                }
            }
        }
    } else if let Some(arr) = val.get("messages").and_then(Value::as_array) {
        for m in arr {
            let role = match m.get("role").and_then(Value::as_str).unwrap_or("user") {
                "system" => Role::System,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => Role::User,
            };
            if let Some(content) = m.get("content").and_then(Value::as_str) {
                if role == Role::Tool {
                    let id = m
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("call_0");
                    messages.push(Message {
                        id: flm_agent::MessageId::new("peer_tool"),
                        role: Role::Tool,
                        content: vec![ContentPart::ToolResult {
                            id: flm_agent::ToolCallId::new(id),
                            output: content.to_owned(),
                            is_error: false,
                        }],
                        meta: flm_agent::MessageMeta::default(),
                    });
                } else {
                    messages.push(Message::new(role, content));
                }
            }
        }
    }
    Ok(GenerateRequest {
        messages,
        ..Default::default()
    })
}
