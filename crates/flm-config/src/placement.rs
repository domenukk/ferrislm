#![forbid(unsafe_code)]
//! `[placement]` section of `agent.toml`: layer-range pipeline placement across HTTP peers
//! (`L148.B.1`).
//!
//! Two roles read this section:
//!
//! * **Worker** (`flm serve --layers a..b` or `[placement] layer_range = "a..b"`): the local
//!   server executes only transformer layers `a..b` and exposes them on
//!   `POST /v1/flm/layer-range/forward` behind the normal auth middleware.
//! * **Head** (`[placement] remote = [{ url, layers = "a..b" }]`): the local server embeds,
//!   forwards each declared range to its peer over HTTP, runs the remaining layers locally and
//!   applies the LM head. Remote layers count as zero local resident bytes in the fit planner.
//!
//! Ranges are half-open `start..end` in model layer indices. Peer tokens are always
//! [`SecretRef`] pointers (`env:VAR` / `keychain:KEY`); literals are rejected at parse time.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{error::ConfigError, secrets::SecretRef};

/// Dotted key of `[placement].layer_range` in diagnostics.
pub const PLACEMENT_LAYER_RANGE_KEY: &str = "placement.layer_range";
/// Dotted key of `[placement].remote[*].url` in diagnostics.
pub const PLACEMENT_REMOTE_URL_KEY: &str = "placement.remote.url";
/// Dotted key of `[placement].remote[*].layers` in diagnostics.
pub const PLACEMENT_REMOTE_LAYERS_KEY: &str = "placement.remote.layers";
/// Dotted key of `[placement].peers[*].name` in diagnostics.
pub const PLACEMENT_PEERS_NAME_KEY: &str = "placement.peers.name";
/// Dotted key of `[placement].peers[*].roles` in diagnostics.
pub const PLACEMENT_PEERS_ROLES_KEY: &str = "placement.peers.roles";
/// Dotted key of `[placement].peers[*].url` in diagnostics.
pub const PLACEMENT_PEERS_URL_KEY: &str = "placement.peers.url";
/// Dotted key of `[placement].activation_dtype` in diagnostics.
pub const PLACEMENT_ACTIVATION_DTYPE_KEY: &str = "placement.activation_dtype";
/// Dotted key of `[placement].topology` in diagnostics.
pub const PLACEMENT_TOPOLOGY_KEY: &str = "placement.topology";
/// Dotted key of `[placement].ring_transport` in diagnostics.
pub const PLACEMENT_RING_TRANSPORT_KEY: &str = "placement.ring_transport";
/// Dotted key of `[placement].prefill_microbatch_tokens` in diagnostics.
pub const PLACEMENT_PREFILL_MICROBATCH_KEY: &str = "placement.prefill_microbatch_tokens";
/// Dotted key of `[placement].max_worker_sessions` in diagnostics.
pub const PLACEMENT_MAX_WORKER_SESSIONS_KEY: &str = "placement.max_worker_sessions";

/// Dotted key of `[placement].wire_keepalive_ms` in diagnostics.
pub const PLACEMENT_WIRE_KEEPALIVE_KEY: &str = "placement.wire_keepalive_ms";
/// Dotted key of `[placement].worker_request_timeout_secs` in diagnostics.
pub const PLACEMENT_WORKER_REQUEST_TIMEOUT_KEY: &str = "placement.worker_request_timeout_secs";
/// Default prefill micro-batch size (in tokens) for wavefront pipelining across multi-phone rings.
pub const DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS: usize = 256;
/// Default maximum concurrent session KV/recurrent state slots retained per worker shard (LRU).
pub const DEFAULT_MAX_WORKER_SESSIONS: usize = 8;
/// Default active ring WebSocket Wi-Fi power-save keep-alive interval in milliseconds.
pub const DEFAULT_RING_KEEPALIVE_MS: u16 = 8;
/// Maximum permitted `[placement].wire_keepalive_ms` setting in milliseconds.
pub const MAX_RING_KEEPALIVE_MS: u16 = 1_000;
/// Maximum permitted `[placement].worker_request_timeout_secs` override (`1` hour).
pub const MAX_WORKER_REQUEST_TIMEOUT_SECS: u64 = 3_600;

/// Hop count at or above which [`WireActivationDType::Auto`] promotes large wire frames to `q8_0`
/// (saving ~3.8x airtime vs `f32` and ~1.9x vs `bf16` on 9..64-phone Wi-Fi/LAN rings).
pub const Q8_0_AUTO_HOP_THRESHOLD: usize = 9;
/// Minimum `bf16` payload byte length above which [`WireActivationDType::Auto`] uses `q8_0`.
pub const Q8_0_AUTO_MIN_FRAME_BYTES: usize = 16_384;
/// Canonical query token for the data-parallel request routing role (`PAIR`).
pub const ROLE_TOKEN_ROUTING: &str = "routing";
/// Canonical query token for the layer-range pipeline worker role.
pub const ROLE_TOKEN_PIPELINE: &str = "pipeline";
/// Canonical query token for the peripheral MCP tool server role.
pub const ROLE_TOKEN_MCP: &str = "mcp";
/// Separator between role tokens in `roles=routing,pipeline,mcp`.
pub const ROLE_QUERY_SEPARATOR: char = ',';
/// Separator between the start and end of a textual layer range (`"0..16"`).
pub const LAYER_RANGE_SEPARATOR: &str = "..";
/// Human-readable format expected for a textual layer range, used in diagnostics.
const LAYER_RANGE_EXPECTED: &str = "half-open range `start..end` with start < end";
/// Human-readable format expected for a cluster peer name slug.
const PEER_NAME_EXPECTED: &str =
    "non-empty normalized slug containing only ASCII letters, digits, '-' or '_'";
/// Human-readable format expected for cluster peer roles.
const PEER_ROLES_EXPECTED: &str = "at least one enabled cluster role (routing, pipeline, or mcp)";
/// URL scheme prefixes accepted for `[placement].remote[*].url` and `[placement].peers[*].url`.
const ACCEPTED_PEER_URL_SCHEMES: [&str; 2] = ["http://", "https://"];

const fn default_role_enabled() -> bool {
    true
}

const fn default_p2p_shard_sharing() -> bool {
    true
}

/// Cluster routing mode for `[placement].routing_mode` (`L162.A.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterRoutingMode {
    /// Automatically route whole requests via `PAIR` when models fit on one node, or use
    /// layer-range pipeline sharding when `[placement].remote` is active.
    #[default]
    Auto,
    /// Force Tier 1 data-parallel `PAIR` request routing across healthy peers.
    DataParallelPair,
    /// Force Tier 2 pipeline-parallel layer-range sharding.
    LayerRangePipeline,
}

impl ClusterRoutingMode {
    /// Returns the canonical `snake_case` wire string for this routing mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DataParallelPair => "data_parallel_pair",
            Self::LayerRangePipeline => "layer_range_pipeline",
        }
    }
}

impl fmt::Display for ClusterRoutingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Wire activation precision between distributed pipeline stages (`[placement].activation_dtype`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireActivationDType {
    /// Automatically choose wire precision by cluster size (`bf16` for <= 8 hops, `q8_0` for >= 9 hops).
    #[default]
    Auto,
    /// Lossless IEEE-754 32-bit float (`4 B/elem`).
    F32,
    /// Brain float 16 (`2 B/elem`, 2x smaller than `f32`).
    Bf16,
    /// IEEE-754 half precision (`2 B/elem`, 2x smaller than `f32`).
    F16,
    /// Block-quantized symmetric 8-bit (`34 B` per 32 elems, ~3.76x smaller than `f32`).
    #[serde(rename = "q8_0")]
    Q8_0,
}

impl WireActivationDType {
    /// Canonical wire/config spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Returns `true` when set to [`Self::Auto`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Resolves [`Self::Auto`] into a concrete wire format given the number of remote hops.
    #[must_use]
    pub const fn resolve_for_hop_count(self, remote_hops: usize) -> Self {
        match self {
            Self::Auto => {
                if remote_hops == 0 {
                    Self::F32
                } else if remote_hops >= Q8_0_AUTO_HOP_THRESHOLD {
                    Self::Q8_0
                } else {
                    Self::Bf16
                }
            }
            explicit => explicit,
        }
    }

    /// Resolves [`Self::Auto`] into a concrete wire format given both `remote_hops` and the frame's
    /// `activation_elems` (`batch_tokens * hidden_size`).
    ///
    /// Small decode frames (`<= Q8_0_AUTO_MIN_FRAME_BYTES` as `bf16`, i.e. single-token decode for
    /// `D <= 8192`) stay in [`Self::Bf16`] for zero block-quantization overhead and minimal
    /// rounding drift, while multi-token verify batches, multi-stream HC frames, and prefill
    /// micro-batches above `16 KiB` automatically promote to [`Self::Q8_0`] on `>= 9`-hop rings.
    #[must_use]
    pub const fn resolve_for_payload(self, remote_hops: usize, activation_elems: usize) -> Self {
        match self {
            Self::Auto => {
                if remote_hops == 0 {
                    Self::F32
                } else if remote_hops >= Q8_0_AUTO_HOP_THRESHOLD
                    && activation_elems.saturating_mul(2) > Q8_0_AUTO_MIN_FRAME_BYTES
                {
                    Self::Q8_0
                } else {
                    Self::Bf16
                }
            }
            explicit => explicit,
        }
    }

    /// Parses a CLI or TOML token (`auto`, `f32`, `bf16`, `f16`, `q8_0`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] on unknown tokens.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "f32" | "fp32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" | "int8" => Ok(Self::Q8_0),
            _ => Err(ConfigError::InvalidValue {
                key: PLACEMENT_ACTIVATION_DTYPE_KEY.to_owned(),
                value: raw.to_owned(),
                expected: "one of: auto, f32, bf16, f16, q8_0".to_owned(),
            }),
        }
    }
}

impl fmt::Display for WireActivationDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Multi-hop pipeline transport topology (`[placement].topology`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineTopology {
    /// Automatically daisy-chain contiguous remote peers into a peer-to-peer ring when supported.
    #[default]
    Auto,
    /// Explicit peer-to-peer daisy-chained ring (`head -> phone_1 -> ... -> phone_N -> head`).
    Ring,
    /// Hub-and-spoke dispatch where the head invokes each stage sequentially (ideal for per-stage
    /// hot-standby failover and parallel wavefront prefill scheduling from the coordinator).
    Star,
}

impl PipelineTopology {
    /// Canonical wire/config spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ring => "ring",
            Self::Star => "star",
        }
    }

    /// Returns `true` when set to [`Self::Auto`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Returns `true` when single-step decode should coalesce contiguous remote stages into a ring hop chain.
    #[must_use]
    pub const fn uses_ring_chaining(self) -> bool {
        matches!(self, Self::Auto | Self::Ring)
    }

    /// Parses a CLI or TOML token (`auto`, `ring`, `star`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] on unknown tokens.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ring" | "daisy" | "chain" => Ok(Self::Ring),
            "star" | "hub" | "direct" => Ok(Self::Star),
            _ => Err(ConfigError::InvalidValue {
                key: PLACEMENT_TOPOLOGY_KEY.to_owned(),
                value: raw.to_owned(),
                expected: "one of: auto, ring, star".to_owned(),
            }),
        }
    }
}

impl fmt::Display for PipelineTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Wire transport protocol for distributed ring forwarding (`[placement].ring_transport`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RingTransportMode {
    /// Prefer persistent binary WebSocket with direct `Tail -> Head` return when `hops >= 1`,
    /// falling back cleanly to `binary_chain` and then `http` when peers reject upgrades or direct return.
    #[default]
    Auto,
    /// Require persistent binary WebSocket one-way ring streaming with direct `Tail -> Head` return.
    BinaryDirect,
    /// Require persistent multiplexed binary WebSocket ring chaining without a separate return URL.
    BinaryChain,
    /// Force legacy `POST /v1/flm/layer-range/forward` (or `/v1/flm/strata-shard/forward`) HTTP/1.1 hops.
    Http,
}

impl RingTransportMode {
    /// Canonical `snake_case` wire and TOML spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::BinaryDirect => "binary_direct",
            Self::BinaryChain => "binary_chain",
            Self::Http => "http",
        }
    }

    /// Returns `true` when set to [`Self::Auto`].
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Returns `true` when persistent binary WebSocket transport is permitted.
    #[must_use]
    pub const fn allows_binary_ws(self) -> bool {
        matches!(self, Self::Auto | Self::BinaryDirect | Self::BinaryChain)
    }

    /// Returns `true` when direct `Tail -> Head` one-way return should be attempted.
    #[must_use]
    pub const fn attempts_direct_return(self) -> bool {
        matches!(self, Self::Auto | Self::BinaryDirect)
    }

    /// Returns `true` when fallback to `binary_chain` and `http` is permitted on peer incompatibility.
    #[must_use]
    pub const fn allows_fallback(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Parses a CLI or TOML token (`auto`, `binary_direct`, `binary_chain`, `http`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] on unknown tokens.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "binary_direct" | "binary-direct" | "ws_direct" | "ws-direct" => Ok(Self::BinaryDirect),
            "binary_chain" | "binary-chain" | "ws_chain" | "ws-chain" | "ws" => {
                Ok(Self::BinaryChain)
            }
            "http" | "http1" => Ok(Self::Http),
            _ => Err(ConfigError::InvalidValue {
                key: PLACEMENT_RING_TRANSPORT_KEY.to_owned(),
                value: raw.to_owned(),
                expected: "one of: auto, binary_direct, binary_chain, http".to_owned(),
            }),
        }
    }
}

impl fmt::Display for RingTransportMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Role capabilities enabled for a paired cluster peer (`L162.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterPeerRoles {
    /// Tier 1 data-parallel request routing (`POST /v1/chat/completions`, `POST /v1/completions`).
    #[serde(default = "default_role_enabled")]
    pub request_routing: bool,
    /// Tier 2 pipeline-parallel layer-range execution (`POST /v1/flm/layer-range/forward`).
    #[serde(default = "default_role_enabled")]
    pub layer_range_worker: bool,
    /// Peripheral MCP tool server registration (`POST /mcp` in `[mcp.servers]`).
    #[serde(default = "default_role_enabled")]
    pub mcp_tools: bool,
}

impl Default for ClusterPeerRoles {
    fn default() -> Self {
        Self::all()
    }
}

impl ClusterPeerRoles {
    /// Returns a [`ClusterPeerRoles`] with all three cluster roles enabled (`routing`, `pipeline`, `mcp`).
    #[must_use]
    pub const fn all() -> Self {
        Self {
            request_routing: true,
            layer_range_worker: true,
            mcp_tools: true,
        }
    }

    /// Returns a [`ClusterPeerRoles`] with only the `pipeline` (`layer_range_worker`) role enabled (`L162.E.1`).
    #[must_use]
    pub const fn pipeline_only() -> Self {
        Self {
            request_routing: false,
            layer_range_worker: true,
            mcp_tools: false,
        }
    }

    /// Returns `true` when at least one role is enabled.
    #[must_use]
    pub const fn any_enabled(&self) -> bool {
        self.request_routing || self.layer_range_worker || self.mcp_tools
    }

    /// Returns the ordered list of enabled canonical role tokens (`"routing"`, `"pipeline"`, `"mcp"`).
    #[must_use]
    pub fn enabled_tokens(&self) -> Vec<&'static str> {
        let mut tokens = Vec::with_capacity(3);
        if self.request_routing {
            tokens.push(ROLE_TOKEN_ROUTING);
        }
        if self.layer_range_worker {
            tokens.push(ROLE_TOKEN_PIPELINE);
        }
        if self.mcp_tools {
            tokens.push(ROLE_TOKEN_MCP);
        }
        tokens
    }

    /// Formats the enabled roles as a canonical comma-separated query value (e.g. `"routing,pipeline,mcp"`).
    #[must_use]
    pub fn to_query_value(&self) -> String {
        self.enabled_tokens().join(",")
    }

    /// Parses a comma-separated `roles=...` query value (e.g. `"routing,pipeline,mcp"`).
    ///
    /// # Errors
    /// Returns a descriptive error string if `raw` is empty, contains an unknown role token,
    /// or enables zero roles.
    pub fn parse_query_value(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!(
                "empty cluster roles value: expected {PEER_ROLES_EXPECTED}"
            ));
        }
        let mut roles = Self {
            request_routing: false,
            layer_range_worker: false,
            mcp_tools: false,
        };
        for part in trimmed.split(ROLE_QUERY_SEPARATOR) {
            let token = part.trim().to_ascii_lowercase();
            if token.is_empty() {
                continue;
            }
            match token.as_str() {
                "routing" | "request_routing" | "pair" => {
                    roles.request_routing = true;
                }
                "pipeline" | "layer_range" | "layer_range_worker" | "layers" => {
                    roles.layer_range_worker = true;
                }
                "mcp" | "mcp_tools" | "tools" => {
                    roles.mcp_tools = true;
                }
                "all" => {
                    roles = Self::all();
                }
                other => {
                    return Err(format!(
                        "unknown cluster peer role '{other}': expected routing, pipeline, or mcp"
                    ));
                }
            }
        }
        if !roles.any_enabled() {
            return Err(format!(
                "cluster peer roles '{raw}' did not enable any role: expected {PEER_ROLES_EXPECTED}"
            ));
        }
        Ok(roles)
    }
}

/// Unified cluster peer configuration entry in `[[placement.peers]]` (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterPeerConfig {
    /// Unique normalized peer slug (e.g. `"mac-studio"`, `"workstation-b"`).
    pub name: String,
    /// Absolute `http(s)` base URL of the peer `flm serve` instance (e.g. `"http://192.168.1.42:8080"`).
    pub url: String,
    /// Optional Bearer token reference presented to the peer's auth middleware (`env:VAR` or `keychain:KEY`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ref: Option<SecretRef>,
    /// Optional SHA-256 TLS certificate fingerprint (`fp=<sha256>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls_cert_fp: Option<String>,
    /// Enabled cluster roles for this peer (`routing`, `pipeline`, `mcp`).
    #[serde(default)]
    pub roles: ClusterPeerRoles,
    /// Optional contiguous layer range served by this peer when `roles.layer_range_worker` is enabled (`L162.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_range: Option<LayerRangeSpec>,
}

/// Half-open transformer layer range `start..end` in model layer indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LayerRangeSpec {
    /// First layer index executed (inclusive).
    pub start: usize,
    /// One past the last layer index executed (exclusive).
    pub end: usize,
}

impl LayerRangeSpec {
    /// Parses `"start..end"` into a range; both bounds are decimal integers with `start < end`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] under `key` when the text is malformed or empty.
    pub fn parse(text: &str, key: &str) -> Result<Self, ConfigError> {
        let invalid = || ConfigError::InvalidValue {
            key: key.to_owned(),
            value: text.to_owned(),
            expected: LAYER_RANGE_EXPECTED.to_owned(),
        };
        let (start_text, end_text) = text
            .trim()
            .split_once(LAYER_RANGE_SEPARATOR)
            .ok_or_else(invalid)?;
        let start: usize = start_text.trim().parse().map_err(|_err| invalid())?;
        let end: usize = end_text.trim().parse().map_err(|_err| invalid())?;
        if start >= end {
            return Err(invalid());
        }
        Ok(Self { start, end })
    }

    /// Number of layers covered by the range.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// `true` when the range covers no layers (never true for a parsed range).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// `true` when `self` and `other` share at least one layer index.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

impl fmt::Display for LayerRangeSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{LAYER_RANGE_SEPARATOR}{}", self.start, self.end)
    }
}

impl Serialize for LayerRangeSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for LayerRangeSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Self::parse(&text, PLACEMENT_LAYER_RANGE_KEY).map_err(serde::de::Error::custom)
    }
}

/// One remote peer serving a contiguous layer range on the head's behalf.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteLayerRangePeerConfig {
    /// Absolute `http(s)` base URL of the peer `flm serve` instance.
    pub url: String,
    /// Layer range executed by the peer (`"a..b"`).
    pub layers: LayerRangeSpec,
    /// Optional Bearer token reference presented to the peer's auth middleware.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ref: Option<SecretRef>,
}

/// Primary pipeline worker plus zero or more hot-standby failover replicas serving the exact same
/// contiguous [`LayerRangeSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRangeReplicaGroup {
    /// Contiguous decoder layer range served by every peer in this group.
    pub layers: LayerRangeSpec,
    /// Primary worker contacted first in steady-state execution.
    pub primary: RemoteLayerRangePeerConfig,
    /// Ordered hot-standby replicas sharing `layers` (promoted automatically if `primary` fails).
    pub standbys: Vec<RemoteLayerRangePeerConfig>,
}

/// `[placement]` section: worker layer range, cluster routing mode, transport policy, and peers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementConfig {
    /// Worker role: only these layers are executed and exposed on the layer-range endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_range: Option<LayerRangeSpec>,
    /// Cluster routing mode (`auto`, `data_parallel_pair`, or `layer_range_pipeline`, `L162.A.1`).
    #[serde(default)]
    pub routing_mode: ClusterRoutingMode,
    /// Wire activation dtype across pipeline hops (`auto`, `f32`, `bf16`, `f16`, `q8_0`).
    #[serde(default, skip_serializing_if = "WireActivationDType::is_default")]
    pub activation_dtype: WireActivationDType,
    /// Pipeline transport topology (`auto`, `ring`, `star`).
    #[serde(default, skip_serializing_if = "PipelineTopology::is_default")]
    pub topology: PipelineTopology,
    /// Wire transport protocol for ring hops (`auto`, `binary_direct`, `binary_chain`, `http`).
    #[serde(default, skip_serializing_if = "RingTransportMode::is_default")]
    pub ring_transport: RingTransportMode,
    /// Optional micro-batch size (in tokens) for wavefront pipelined prompt prefill across workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_microbatch_tokens: Option<usize>,
    /// Optional LRU session cap per worker shard (`DEFAULT_MAX_WORKER_SESSIONS` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_worker_sessions: Option<usize>,
    /// Strictly opt-in GPU pre-wake hint for plugged-in paired cluster workers (`false` by default).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gpu_prewake: bool,
    /// Optional active ring WebSocket keep-alive interval in ms (`None` -> `8`, `Some(0)` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_keepalive_ms: Option<u16>,
    /// Optional explicit per-stage/chain worker request timeout in seconds (`1..=3600`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_request_timeout_secs: Option<u64>,
    /// Enables authenticated LAN P2P model shard byte-range serving within configured `models_dir`.
    #[serde(
        default = "default_p2p_shard_sharing",
        skip_serializing_if = "Clone::clone"
    )]
    pub p2p_shard_sharing: bool,
    /// Head role: peers that execute the listed ranges remotely.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remote: Vec<RemoteLayerRangePeerConfig>,
    /// Unified cluster peers (`[[placement.peers]]`, `L162.A.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peers: Vec<ClusterPeerConfig>,
}

impl Default for PlacementConfig {
    fn default() -> Self {
        Self {
            layer_range: None,
            routing_mode: ClusterRoutingMode::Auto,
            activation_dtype: WireActivationDType::Auto,
            topology: PipelineTopology::Auto,
            ring_transport: RingTransportMode::Auto,
            prefill_microbatch_tokens: None,
            max_worker_sessions: None,
            gpu_prewake: false,
            wire_keepalive_ms: None,
            worker_request_timeout_secs: None,
            p2p_shard_sharing: default_p2p_shard_sharing(),
            remote: Vec::new(),
            peers: Vec::new(),
        }
    }
}

impl PlacementConfig {
    /// `true` when the section carries no user settings (worker and head roles both off).
    #[must_use]
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    /// Effective active ring WebSocket keep-alive interval in milliseconds (`0` = disabled).
    #[must_use]
    pub const fn effective_wire_keepalive_ms(&self) -> u16 {
        match self.wire_keepalive_ms {
            Some(ms) => ms,
            None => DEFAULT_RING_KEEPALIVE_MS,
        }
    }

    /// Returns grouped primary + hot-standby failover replicas for each remote layer range, sorted
    /// by ascending `layers.start`. Multiple `[[placement.peers]]` sharing an identical
    /// `layer_range` form one replica group (first declared peer = primary, remaining = standbys).
    #[must_use]
    pub fn effective_layer_range_replica_groups(&self) -> Vec<LayerRangeReplicaGroup> {
        let mut groups: Vec<LayerRangeReplicaGroup> = Vec::new();
        let candidates: Vec<RemoteLayerRangePeerConfig> = if self.remote.is_empty() {
            self.peers
                .iter()
                .filter(|peer| peer.roles.layer_range_worker)
                .filter_map(|peer| {
                    peer.layer_range.map(|layers| RemoteLayerRangePeerConfig {
                        url: peer.url.clone(),
                        layers,
                        token_ref: peer.token_ref.clone(),
                    })
                })
                .collect()
        } else {
            self.remote.clone()
        };
        for cand in candidates {
            if let Some(existing) = groups.iter_mut().find(|g| g.layers == cand.layers) {
                existing.standbys.push(cand);
            } else {
                groups.push(LayerRangeReplicaGroup {
                    layers: cand.layers,
                    primary: cand,
                    standbys: Vec::new(),
                });
            }
        }
        groups.sort_by_key(|g| g.layers.start);
        groups
    }

    /// Returns the effective primary remote layer-range peers (one per unique `layer_range`):
    /// explicit `[placement].remote` entries take precedence, falling back to `[[placement.peers]]`
    /// entries with `roles.layer_range_worker` and `layer_range = Some(..)` (`L162.E.1`).
    #[must_use]
    pub fn effective_remote_layer_range_peers(&self) -> Vec<RemoteLayerRangePeerConfig> {
        if !self.remote.is_empty() {
            return self.remote.clone();
        }
        let mut primaries: Vec<RemoteLayerRangePeerConfig> = Vec::new();
        for peer in &self.peers {
            if !peer.roles.layer_range_worker {
                continue;
            }
            let Some(layers) = peer.layer_range else {
                continue;
            };
            if primaries.iter().any(|existing| existing.layers == layers) {
                continue;
            }
            primaries.push(RemoteLayerRangePeerConfig {
                url: peer.url.clone(),
                layers,
                token_ref: peer.token_ref.clone(),
            });
        }
        primaries
    }

    /// Validates peer URLs, range disjointness (permitting exact-range hot-standby replicas across
    /// distinct endpoints in `[[placement.peers]]`), micro-batch/session caps, and peer names.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] naming the offending key when validation fails.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.prefill_microbatch_tokens == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: PLACEMENT_PREFILL_MICROBATCH_KEY.to_owned(),
                value: "0".to_owned(),
                expected: "positive token count (>= 1)".to_owned(),
            });
        }
        if self.max_worker_sessions == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: PLACEMENT_MAX_WORKER_SESSIONS_KEY.to_owned(),
                value: "0".to_owned(),
                expected: "positive session count (>= 1)".to_owned(),
            });
        }
        if let Some(ms) = self.wire_keepalive_ms
            && ms > MAX_RING_KEEPALIVE_MS
        {
            return Err(ConfigError::InvalidValue {
                key: PLACEMENT_WIRE_KEEPALIVE_KEY.to_owned(),
                value: ms.to_string(),
                expected: format!("keep-alive interval in 0..={MAX_RING_KEEPALIVE_MS} ms"),
            });
        }
        if let Some(secs) = self.worker_request_timeout_secs
            && (secs == 0 || secs > MAX_WORKER_REQUEST_TIMEOUT_SECS)
        {
            return Err(ConfigError::InvalidValue {
                key: PLACEMENT_WORKER_REQUEST_TIMEOUT_KEY.to_owned(),
                value: secs.to_string(),
                expected: format!("timeout in 1..={MAX_WORKER_REQUEST_TIMEOUT_SECS} seconds"),
            });
        }
        for (index, peer) in self.remote.iter().enumerate() {
            validate_peer_url(&peer.url)?;
            for earlier in self.remote.iter().take(index) {
                if earlier.layers.overlaps(&peer.layers) {
                    return Err(ConfigError::InvalidValue {
                        key: PLACEMENT_REMOTE_LAYERS_KEY.to_owned(),
                        value: peer.layers.to_string(),
                        expected: format!(
                            "range disjoint from every other remote peer (overlaps {})",
                            earlier.layers
                        ),
                    });
                }
            }
        }
        for (index, peer) in self.peers.iter().enumerate() {
            validate_peer_name(&peer.name)?;
            validate_peer_url(&peer.url)?;
            if !peer.roles.any_enabled() {
                return Err(ConfigError::InvalidValue {
                    key: PLACEMENT_PEERS_ROLES_KEY.to_owned(),
                    value: "none".to_owned(),
                    expected: PEER_ROLES_EXPECTED.to_owned(),
                });
            }
            if let Some(range) = peer.layer_range
                && range.is_empty()
            {
                return Err(ConfigError::InvalidValue {
                    key: PLACEMENT_LAYER_RANGE_KEY.to_owned(),
                    value: range.to_string(),
                    expected: LAYER_RANGE_EXPECTED.to_owned(),
                });
            }
            for earlier in self.peers.iter().take(index) {
                if earlier.name == peer.name {
                    return Err(ConfigError::InvalidValue {
                        key: PLACEMENT_PEERS_NAME_KEY.to_owned(),
                        value: peer.name.clone(),
                        expected: format!(
                            "unique peer name across [placement].peers (duplicate '{}')",
                            peer.name
                        ),
                    });
                }
                if let (Some(earlier_range), Some(peer_range)) =
                    (earlier.layer_range, peer.layer_range)
                    && earlier.roles.layer_range_worker
                    && peer.roles.layer_range_worker
                    && earlier_range.overlaps(&peer_range)
                {
                    if earlier_range == peer_range {
                        if earlier.url.trim_end_matches('/') == peer.url.trim_end_matches('/') {
                            return Err(ConfigError::InvalidValue {
                                key: PLACEMENT_PEERS_URL_KEY.to_owned(),
                                value: peer.url.clone(),
                                expected: format!(
                                    "distinct endpoint URL for hot-standby replica serving {peer_range}"
                                ),
                            });
                        }
                    } else {
                        return Err(ConfigError::InvalidValue {
                            key: PLACEMENT_REMOTE_LAYERS_KEY.to_owned(),
                            value: peer_range.to_string(),
                            expected: format!(
                                "disjoint range or identical standby replica range (partially overlaps {earlier_range})"
                            ),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Validates a cluster peer name as a non-empty normalized slug (`[a-zA-Z0-9_-]+`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] for `placement.peers.name` otherwise.
pub fn validate_peer_name(name: &str) -> Result<(), ConfigError> {
    let trimmed = name.trim();
    let valid = !trimmed.is_empty()
        && trimmed == name
        && trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !valid {
        return Err(ConfigError::InvalidValue {
            key: PLACEMENT_PEERS_NAME_KEY.to_owned(),
            value: name.to_owned(),
            expected: PEER_NAME_EXPECTED.to_owned(),
        });
    }
    Ok(())
}

/// Validates a peer URL as an absolute `http://` or `https://` URL with a non-empty host and
/// no whitespace.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] for `placement.remote.url` otherwise.
pub fn validate_peer_url(url: &str) -> Result<(), ConfigError> {
    let invalid = |expected: &str| ConfigError::InvalidValue {
        key: PLACEMENT_REMOTE_URL_KEY.to_owned(),
        value: url.to_owned(),
        expected: expected.to_owned(),
    };
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(invalid("absolute http(s) URL without whitespace"));
    }
    let Some(rest) = ACCEPTED_PEER_URL_SCHEMES
        .iter()
        .find_map(|scheme| trimmed.strip_prefix(scheme))
    else {
        return Err(invalid("URL starting with http:// or https://"));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.starts_with(':') {
        return Err(invalid("URL with a non-empty host"));
    }
    let hostname = if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((ipv6_host, after_bracket)) = bracketed.split_once(']') else {
            return Err(invalid("URL with a valid bracketed IPv6 host"));
        };
        if !after_bracket.is_empty() && !after_bracket.starts_with(':') {
            return Err(invalid("URL with a valid bracketed IPv6 host"));
        }
        ipv6_host
    } else {
        authority
            .split_once(':')
            .map_or(authority, |(host_part, _port)| host_part)
    };
    if hostname.is_empty() {
        return Err(invalid("URL with a non-empty host"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RANGE_TEXT: &str = "4..12";
    const RANGE_START: usize = 4;
    const RANGE_END: usize = 12;
    const RANGE_LEN: usize = 8;

    #[test]
    fn parses_and_displays_round_trip() {
        let range = LayerRangeSpec::parse(RANGE_TEXT, PLACEMENT_LAYER_RANGE_KEY)
            .unwrap_or_else(|err| panic!("range parse failed: {err}"));
        assert_eq!(range.start, RANGE_START);
        assert_eq!(range.end, RANGE_END);
        assert_eq!(range.len(), RANGE_LEN);
        assert_eq!(range.to_string(), RANGE_TEXT);
    }

    #[test]
    fn rejects_malformed_ranges() {
        for text in ["", "4", "12..4", "4..4", "a..b", "4-12"] {
            assert!(
                LayerRangeSpec::parse(text, PLACEMENT_LAYER_RANGE_KEY).is_err(),
                "{text:?} must be rejected"
            );
        }
    }

    #[test]
    fn toml_round_trip_and_validation() {
        let toml_text = r#"
layer_range = "0..2"
[[remote]]
url = "http://127.0.0.1:9001"
layers = "2..4"
token_ref = "env:FLM_PEER_TOKEN"
"#;
        let parsed: PlacementConfig =
            toml::from_str(toml_text).unwrap_or_else(|err| panic!("toml parse failed: {err}"));
        parsed
            .validate()
            .unwrap_or_else(|err| panic!("validate failed: {err}"));
        assert_eq!(
            parsed.layer_range,
            Some(LayerRangeSpec { start: 0, end: 2 })
        );
        assert_eq!(parsed.remote.len(), 1);
        let encoded =
            toml::to_string(&parsed).unwrap_or_else(|err| panic!("toml encode failed: {err}"));
        let decoded: PlacementConfig =
            toml::from_str(&encoded).unwrap_or_else(|err| panic!("toml re-parse failed: {err}"));
        assert_eq!(decoded, parsed);
    }

    #[test]
    fn rejects_overlapping_peers_and_bad_urls() {
        let overlapping = PlacementConfig {
            remote: vec![
                RemoteLayerRangePeerConfig {
                    url: "http://a".to_owned(),
                    layers: LayerRangeSpec { start: 0, end: 4 },
                    token_ref: None,
                },
                RemoteLayerRangePeerConfig {
                    url: "http://b".to_owned(),
                    layers: LayerRangeSpec { start: 3, end: 6 },
                    token_ref: None,
                },
            ],
            ..Default::default()
        };
        assert!(overlapping.validate().is_err());
        let bad_url = PlacementConfig {
            remote: vec![RemoteLayerRangePeerConfig {
                url: "ftp://a".to_owned(),
                layers: LayerRangeSpec { start: 0, end: 4 },
                token_ref: None,
            }],
            ..Default::default()
        };
        assert!(bad_url.validate().is_err());
        for invalid_peer_url in [
            "ftp://a",
            "http://",
            "https://",
            "http:///path",
            "http://:8080",
            "https://:443/v1",
            "http://?query=1",
            "http://#fragment",
            "http://[]:8080",
        ] {
            assert!(
                validate_peer_url(invalid_peer_url).is_err(),
                "expected invalid peer URL {invalid_peer_url:?} to be rejected"
            );
        }
        assert!(validate_peer_url("http://[::1]:8080/v1").is_ok());
    }

    #[test]
    fn cluster_peer_roles_and_peers_validation() {
        let all = ClusterPeerRoles::all();
        assert!(all.any_enabled());
        assert_eq!(all.to_query_value(), "routing,pipeline,mcp");
        let parsed = ClusterPeerRoles::parse_query_value("routing,pipeline")
            .unwrap_or_else(|err| panic!("parse_query_value failed: {err}"));
        assert!(parsed.request_routing);
        assert!(parsed.layer_range_worker);
        assert!(!parsed.mcp_tools);
        assert_eq!(parsed.to_query_value(), "routing,pipeline");
        assert!(ClusterPeerRoles::parse_query_value("").is_err());
        assert!(ClusterPeerRoles::parse_query_value("unknown").is_err());

        let valid_cfg = PlacementConfig {
            routing_mode: ClusterRoutingMode::DataParallelPair,
            peers: vec![ClusterPeerConfig {
                name: "node-b".to_owned(),
                url: "http://192.168.1.42:8080".to_owned(),
                token_ref: Some(SecretRef::env("FLM_PEER_TOKEN_NODE_B")),
                tls_cert_fp: None,
                roles: parsed,
                layer_range: Some(LayerRangeSpec { start: 2, end: 4 }),
            }],
            ..Default::default()
        };
        valid_cfg
            .validate()
            .unwrap_or_else(|err| panic!("valid cluster peer failed validation: {err}"));
        let effective = valid_cfg.effective_remote_layer_range_peers();
        assert_eq!(effective.len(), 1);
        assert_eq!(effective[0].url, "http://192.168.1.42:8080");
        assert_eq!(effective[0].layers, LayerRangeSpec { start: 2, end: 4 });

        let dup_cfg = PlacementConfig {
            peers: vec![valid_cfg.peers[0].clone(), valid_cfg.peers[0].clone()],
            ..Default::default()
        };
        assert!(dup_cfg.validate().is_err());

        let no_roles_cfg = PlacementConfig {
            peers: vec![ClusterPeerConfig {
                roles: ClusterPeerRoles {
                    request_routing: false,
                    layer_range_worker: false,
                    mcp_tools: false,
                },
                ..valid_cfg.peers[0].clone()
            }],
            ..Default::default()
        };
        assert!(no_roles_cfg.validate().is_err());
    }

    #[test]
    fn ring_transport_mode_parse_and_toml_round_trip() {
        for (token, expected) in [
            ("auto", RingTransportMode::Auto),
            ("binary_direct", RingTransportMode::BinaryDirect),
            ("binary-direct", RingTransportMode::BinaryDirect),
            ("binary_chain", RingTransportMode::BinaryChain),
            ("binary-chain", RingTransportMode::BinaryChain),
            ("http", RingTransportMode::Http),
        ] {
            let parsed = RingTransportMode::parse(token)
                .unwrap_or_else(|err| panic!("RingTransportMode::parse({token:?}) failed: {err}"));
            assert_eq!(parsed, expected);
            assert_eq!(
                RingTransportMode::parse(expected.as_str())
                    .unwrap_or_else(|err| panic!("canonical re-parse failed: {err}")),
                expected
            );
            assert_eq!(expected.to_string(), expected.as_str());
        }
        assert!(RingTransportMode::parse("quic").is_err());
        assert!(RingTransportMode::parse("").is_err());

        let default_cfg = PlacementConfig::default();
        assert_eq!(default_cfg.ring_transport, RingTransportMode::Auto);
        assert!(default_cfg.ring_transport.is_default());
        assert!(default_cfg.ring_transport.allows_binary_ws());
        assert!(default_cfg.ring_transport.attempts_direct_return());
        assert!(default_cfg.ring_transport.allows_fallback());
        let default_toml = toml::to_string(&default_cfg)
            .unwrap_or_else(|err| panic!("default encode failed: {err}"));
        assert!(
            !default_toml.contains("ring_transport"),
            "default Auto must be omitted via skip_serializing_if: {default_toml}"
        );

        for mode in [
            RingTransportMode::BinaryDirect,
            RingTransportMode::BinaryChain,
            RingTransportMode::Http,
        ] {
            let cfg = PlacementConfig {
                ring_transport: mode,
                ..PlacementConfig::default()
            };
            let encoded =
                toml::to_string(&cfg).unwrap_or_else(|err| panic!("toml encode failed: {err}"));
            assert!(encoded.contains(mode.as_str()));
            let decoded: PlacementConfig =
                toml::from_str(&encoded).unwrap_or_else(|err| panic!("toml decode failed: {err}"));
            assert_eq!(decoded, cfg);
            assert_eq!(decoded.ring_transport, mode);
            assert!(!mode.allows_fallback());
        }
        assert!(!RingTransportMode::Http.allows_binary_ws());
        assert!(!RingTransportMode::BinaryChain.attempts_direct_return());
    }

    #[test]
    fn byte_aware_auto_dtype_and_opt_in_controls() {
        assert_eq!(
            WireActivationDType::Auto.resolve_for_payload(0, 65_536),
            WireActivationDType::F32
        );
        assert_eq!(
            WireActivationDType::Auto.resolve_for_payload(20, 8_192),
            WireActivationDType::Bf16
        );
        assert_eq!(
            WireActivationDType::Auto.resolve_for_payload(20, 8_193),
            WireActivationDType::Q8_0
        );
        assert_eq!(
            WireActivationDType::Auto.resolve_for_payload(8, 65_536),
            WireActivationDType::Bf16
        );
        let def = PlacementConfig::default();
        assert!(!def.gpu_prewake);
        assert!(def.p2p_shard_sharing);
        assert_eq!(def.effective_wire_keepalive_ms(), DEFAULT_RING_KEEPALIVE_MS);
        let bad = PlacementConfig {
            wire_keepalive_ms: Some(MAX_RING_KEEPALIVE_MS + 1),
            ..PlacementConfig::default()
        };
        assert!(bad.validate().is_err());
        for invalid_secs in [0, MAX_WORKER_REQUEST_TIMEOUT_SECS + 1] {
            let bad_to = PlacementConfig {
                worker_request_timeout_secs: Some(invalid_secs),
                ..PlacementConfig::default()
            };
            assert!(bad_to.validate().is_err());
        }
        let valid_to = PlacementConfig {
            worker_request_timeout_secs: Some(900),
            ..PlacementConfig::default()
        };
        assert!(valid_to.validate().is_ok());
        let encoded = toml::to_string(&valid_to)
            .unwrap_or_else(|err| panic!("encode timeout config failed: {err}"));
        assert!(encoded.contains("worker_request_timeout_secs = 900"));
        let decoded: PlacementConfig = toml::from_str(&encoded)
            .unwrap_or_else(|err| panic!("decode timeout config failed: {err}"));
        assert_eq!(decoded, valid_to);
    }
}
