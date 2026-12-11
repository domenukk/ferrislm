//! Strong types, request specifications, and event frames for `flm-runtime`.

#![forbid(unsafe_code)]

use std::time::Duration;

use flm_agent::{Message, Role, TokenCount, TurnId};
use flm_common::TokenId;
pub use flm_config::{RunPriority, SessionExecutionMode};
use serde::{Deserialize, Serialize};

use crate::{config::DEFAULT_MAX_NEW_TOKENS, error::RuntimeError, prefix_cache::ConfigFingerprint};

/// Strongly-typed unique session identifier (e.g. pinned session via `x-flm-session`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionId(String);

impl SessionId {
    /// Construct a new strongly-typed `SessionId`.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Construct a strongly-typed `SessionId` strictly scoped by `(ConversationId, BranchId, ConfigFingerprint)`
    ///
    /// (`docs/design/serve.md` §16.4.7 extension-only invariant).
    #[must_use]
    pub fn scoped(conv_id: &str, branch_id: &str, fingerprint: &ConfigFingerprint) -> Self {
        Self(format!("{conv_id}:{branch_id}:{:016x}", fingerprint.get()))
    }

    /// Access the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if this `SessionId` encodes or matches `fingerprint` (`L100.D.1`).
    #[must_use]
    pub fn matches_fingerprint(&self, fingerprint: &ConfigFingerprint) -> bool {
        let expected_hex = format!("{:016x}", fingerprint.get());
        self.0.ends_with(&format!(":{expected_hex}")) || self.0.contains(&expected_hex)
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for SessionId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for SessionId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl flm_stream::SessionPinScope for SessionId {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        self.0.as_str().session_pin_key()
    }
}

impl flm_stream::SessionPinScope for &SessionId {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        self.0.as_str().session_pin_key()
    }
}

/// Principal security scope for prefix cache multi-tenant isolation (`docs/design/serve.md` §16.4.7, §16.7).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PrincipalScope {
    /// Single-user loopback / local process scope.
    #[default]
    Loopback,
    /// Authenticated tenant / API key scope.
    ApiKey(String),
    /// Explicit tenant / client identifier scope.
    Tenant(String),
}

impl PrincipalScope {
    /// Alias for the unauthenticated public / loopback scope (`docs/design/serve.md` §16.9.1).
    pub const PUBLIC: Self = Self::Loopback;

    /// Create scope from an optional API key or header string.
    #[must_use]
    pub fn from_api_key(key: Option<&str>) -> Self {
        match key {
            Some(k) if !k.is_empty() => Self::ApiKey(k.to_owned()),
            _ => Self::Loopback,
        }
    }
}

/// Prefix reuse policy (`docs/design/serve.md` §16.4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PrefixReuse {
    /// Prefix caching and recurrent state reuse enabled.
    #[default]
    Enabled,
    /// Prefix caching disabled.
    Disabled,
}

impl PrefixReuse {
    /// Returns true if prefix reuse is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Prefix cache lookup mode (`docs/design/serve.md` §16.4.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PrefixLookup {
    /// Both pinned session and prefix hash matching within scope.
    #[default]
    ExactAndInferred,
    /// Pinned sessions only via `x-flm-session`.
    PinnedOnly,
}

/// Prefix cache configuration options (`docs/design/serve.md` §16.4.6, §16.4.7).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCacheOptions {
    /// Reuse policy.
    pub reuse: PrefixReuse,
    /// Lookup strategy.
    pub lookup: PrefixLookup,
    /// Maximum recurrent-state checkpoints (anchors) per session.
    pub max_anchors_per_session: usize,
    /// Minimum reused token threshold.
    pub min_reused_tokens: TokenCount,
    /// Maximum periodic SWA and recurrent context checkpoints retained per session (`0` disables, `L145.A.2`).
    #[serde(default, alias = "swa_checkpoints")]
    pub ctx_checkpoints: usize,
    /// Token interval between periodic SWA and recurrent context checkpoints (`L145.A.2`).
    #[serde(default)]
    pub ctx_checkpoint_interval_tokens: usize,
}

impl Default for PrefixCacheOptions {
    fn default() -> Self {
        Self {
            reuse: PrefixReuse::Enabled,
            lookup: PrefixLookup::ExactAndInferred,
            max_anchors_per_session: 4,
            min_reused_tokens: TokenCount::new(1),
            ctx_checkpoints: crate::config::DEFAULT_CTX_CHECKPOINTS,
            ctx_checkpoint_interval_tokens: crate::config::DEFAULT_CTX_CHECKPOINT_INTERVAL_TOKENS,
        }
    }
}

const MAX_RESIDENCY_SIGNATURE_LAYERS_U16: u16 = 64;
const MAX_RESIDENCY_EXPERTS_PER_LAYER_U16: u16 = 256;

/// Default expert capacity tracked in bitset per layer.
pub const RESIDENCY_EXPERTS_PER_LAYER: usize = 128;
/// Maximum number of layers supported in fixed-size [`ResidencySignature`] storage (`L83.F.2`).
pub const MAX_RESIDENCY_SIGNATURE_LAYERS: usize = MAX_RESIDENCY_SIGNATURE_LAYERS_U16 as usize;
/// Maximum number of experts per layer supported in [`ResidencySignature`] storage (`2 * 128 = 256`, `L83.F.2`).
pub const MAX_RESIDENCY_EXPERTS_PER_LAYER: usize = MAX_RESIDENCY_EXPERTS_PER_LAYER_U16 as usize;

/// Residency signature bitset tracking touched experts per layer, dynamically sized from [`flm_common::spec::ModelSpec`] (`L83.F.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencySignature {
    layers: [[u128; 2]; MAX_RESIDENCY_SIGNATURE_LAYERS],
    num_layers: u16,
    num_experts: u16,
}

impl Serialize for ResidencySignature {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let active_len = (self.num_layers as usize).min(MAX_RESIDENCY_SIGNATURE_LAYERS);
        let slice = self.layers.get(..active_len).unwrap_or(&[]);
        (self.num_layers, self.num_experts, slice).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ResidencySignature {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let (num_layers, num_experts, vec): (u16, u16, Vec<[u128; 2]>) =
            Deserialize::deserialize(deserializer)?;
        let mut sig = Self::with_dimensions(num_layers as usize, num_experts as usize);
        for (dst, src) in sig.layers.iter_mut().zip(vec) {
            *dst = src;
        }
        Ok(sig)
    }
}

impl Default for ResidencySignature {
    fn default() -> Self {
        Self::empty()
    }
}

impl ResidencySignature {
    /// Construct an empty residency signature.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            layers: [[0u128; 2]; MAX_RESIDENCY_SIGNATURE_LAYERS],
            num_layers: MAX_RESIDENCY_SIGNATURE_LAYERS_U16,
            num_experts: MAX_RESIDENCY_EXPERTS_PER_LAYER_U16,
        }
    }

    /// Construct an empty residency signature dynamically sized for `(num_layers, num_experts)` (`L83.F.2`).
    #[must_use]
    pub fn with_dimensions(num_layers: usize, num_experts: usize) -> Self {
        let clamped_layers = num_layers.clamp(1, MAX_RESIDENCY_SIGNATURE_LAYERS);
        let clamped_experts = num_experts.clamp(1, MAX_RESIDENCY_EXPERTS_PER_LAYER);
        Self {
            layers: [[0u128; 2]; MAX_RESIDENCY_SIGNATURE_LAYERS],
            num_layers: u16::try_from(clamped_layers).unwrap_or(MAX_RESIDENCY_SIGNATURE_LAYERS_U16),
            num_experts: u16::try_from(clamped_experts)
                .unwrap_or(MAX_RESIDENCY_EXPERTS_PER_LAYER_U16),
        }
    }

    /// Construct an empty residency signature dynamically sized from `spec` (`num_hidden_layers * num_experts`, `L83.F.2`).
    #[must_use]
    pub fn from_model_spec(spec: &flm_common::spec::ModelSpec) -> Self {
        let num_layers = spec.layers.len().max(1);
        let max_experts = spec
            .mlp_cfgs
            .iter()
            .filter_map(|cfg| match cfg {
                flm_common::spec::MlpSpec::Moe(moe) => Some(moe.n_routed.get()),
                flm_common::spec::MlpSpec::Dense(_) => None,
            })
            .max()
            .unwrap_or(RESIDENCY_EXPERTS_PER_LAYER);
        Self::with_dimensions(num_layers, max_experts)
    }

    /// Dynamic layer capacity (`num_hidden_layers`).
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers as usize
    }

    /// Dynamic expert capacity per layer (`num_experts`).
    #[must_use]
    pub const fn num_experts(&self) -> usize {
        self.num_experts as usize
    }

    /// Dynamic total bit capacity (`num_hidden_layers * num_experts`) (`L83.F.2`).
    #[must_use]
    pub const fn total_bits(&self) -> usize {
        (self.num_layers as usize).saturating_mul(self.num_experts as usize)
    }

    /// Mark an expert as touched at the given layer index.
    pub fn record_expert(&mut self, layer: usize, expert: usize) {
        if layer < (self.num_layers as usize).min(MAX_RESIDENCY_SIGNATURE_LAYERS)
            && expert < (self.num_experts as usize).min(MAX_RESIDENCY_EXPERTS_PER_LAYER)
            && let Some(words) = self.layers.get_mut(layer)
            && let Some(mask) = words.get_mut(expert >> 7)
        {
            *mask |= 1u128 << (expert & 127);
        }
    }

    /// Mark an expert as touched using strongly-typed identifiers (`L83.F.2`).
    pub fn mark_expert(&mut self, layer: flm_common::LayerIdx, expert: flm_common::ExpertId) {
        self.record_expert(layer.get(), expert.get());
    }

    /// Update signature by recording all touched experts from model state's previous top-k routing indices.
    pub fn update_from_model_state(&mut self, model_state: &flm_model::model::ModelState) {
        if model_state.prev_topk.len() > self.num_layers as usize {
            let new_layers = model_state
                .prev_topk
                .len()
                .min(MAX_RESIDENCY_SIGNATURE_LAYERS);
            self.num_layers = u16::try_from(new_layers).unwrap_or(self.num_layers);
        }
        for (layer_idx, maybe_topk) in model_state.prev_topk.iter().enumerate() {
            if let Some(topk) = maybe_topk {
                for &expert in topk {
                    if expert >= self.num_experts as usize
                        && expert < MAX_RESIDENCY_EXPERTS_PER_LAYER
                    {
                        self.num_experts = u16::try_from((expert + 1).next_power_of_two())
                            .unwrap_or(self.num_experts);
                    }
                    self.record_expert(layer_idx, expert);
                }
            }
        }
    }

    /// Check if an expert was recorded at the given layer index.
    #[must_use]
    pub fn has_expert(&self, layer: usize, expert: usize) -> bool {
        if layer < (self.num_layers as usize).min(MAX_RESIDENCY_SIGNATURE_LAYERS)
            && expert < (self.num_experts as usize).min(MAX_RESIDENCY_EXPERTS_PER_LAYER)
        {
            self.layers
                .get(layer)
                .and_then(|words| words.get(expert >> 7))
                .is_some_and(|mask| (mask & (1u128 << (expert & 127))) != 0)
        } else {
            false
        }
    }

    /// Total number of touched `(layer, expert)` bits set in this signature.
    #[must_use]
    pub fn count_touched_experts(&self) -> usize {
        let active_layers = (self.num_layers as usize).min(MAX_RESIDENCY_SIGNATURE_LAYERS);
        self.layers
            .iter()
            .take(active_layers)
            .map(|words| (words[0].count_ones() + words[1].count_ones()) as usize)
            .sum()
    }

    /// Compute Jaccard overlap: `|A ∩ B| / |A ∪ B|` across all active layers.
    #[must_use]
    pub fn jaccard_overlap(&self, other: &Self) -> f32 {
        let active_layers = self
            .num_layers
            .max(other.num_layers)
            .min(MAX_RESIDENCY_SIGNATURE_LAYERS_U16) as usize;
        let mut intersection: u32 = 0;
        let mut union_count: u32 = 0;
        for (a, b) in self
            .layers
            .iter()
            .zip(other.layers.iter())
            .take(active_layers)
        {
            intersection = intersection
                .saturating_add((a[0] & b[0]).count_ones())
                .saturating_add((a[1] & b[1]).count_ones());
            union_count = union_count
                .saturating_add((a[0] | b[0]).count_ones())
                .saturating_add((a[1] | b[1]).count_ones());
        }
        match (u16::try_from(intersection), u16::try_from(union_count)) {
            (Ok(inter), Ok(u_cnt)) if u_cnt > 0 => f32::from(inter) / f32::from(u_cnt),
            _ => 0.0,
        }
    }

    /// Whether any expert is set in this signature.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let active_layers = (self.num_layers as usize).min(MAX_RESIDENCY_SIGNATURE_LAYERS);
        self.layers
            .iter()
            .take(active_layers)
            .all(|words| words[0] == 0 && words[1] == 0)
    }
}

/// Lifecycle tier of a session state (`docs/design/serve.md` §16.4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionTier {
    /// Hot: In-memory f32 state resident in device/host memory (18 MiB KDA + conv state).
    #[default]
    Hot,
    /// Warm: In-memory bf16 state (halves recurrent state from 18 MiB -> 9 MiB).
    Warm,
    /// `YieldedToChildren`: Demoted while child subagents execute (`L83.B.5`).
    YieldedToChildren,
    /// Cold: Spilled to disk temporary content-addressed storage.
    Cold,
    /// Evicted: In-memory and on-disk payload dropped, rolling prefix hash retained for re-prefill.
    Evicted,
}

/// Memory pressure level signaling system memory constraints (`docs/design/serve.md` §16.4.5).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPressure {
    /// Normal memory conditions: all tiers operate according to configured limits.
    #[default]
    Normal,
    /// Moderate memory pressure: Demote older Hot sessions to Warm tier.
    Moderate,
    /// Critical memory pressure: Demote Warm sessions to Cold tier (disk), and oldest Cold to Evicted tier.
    Critical,
}

impl MemoryPressure {
    /// Convert runtime memory pressure to the core planner representation.
    #[must_use]
    pub const fn to_core_pressure(self) -> flm_common::MemoryPressure {
        match self {
            Self::Normal => flm_common::MemoryPressure::Normal,
            Self::Moderate => flm_common::MemoryPressure::Moderate,
            Self::Critical => flm_common::MemoryPressure::Critical,
        }
    }
}

impl From<MemoryPressure> for flm_common::MemoryPressure {
    fn from(p: MemoryPressure) -> Self {
        p.to_core_pressure()
    }
}

impl From<flm_common::MemoryPressure> for MemoryPressure {
    fn from(p: flm_common::MemoryPressure) -> Self {
        match p {
            flm_common::MemoryPressure::Normal => Self::Normal,
            flm_common::MemoryPressure::Moderate => Self::Moderate,
            flm_common::MemoryPressure::Critical => Self::Critical,
        }
    }
}

/// Thermal throttling state reported by device telemetry or OS hooks (`docs/design/serve.md` §16.4.5).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    /// Nominal thermal conditions: full concurrency permitted.
    #[default]
    Nominal,
    /// Fair thermal state: light load, full concurrency maintained.
    Fair,
    /// Serious thermal throttling: concurrency throttled towards 1 (serial execution).
    Serious,
    /// Critical thermal throttling: strict serial execution, no interleaving allowed.
    Critical,
}

/// Breakdown of session counts across lifecycle tiers (`docs/design/serve.md` §16.4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TierCounts {
    /// Count of sessions in Hot (f32 in-memory) tier.
    pub hot: usize,
    /// Count of sessions in Warm (bf16 in-memory) tier.
    pub warm: usize,
    /// Count of sessions in Cold (disk spill) tier.
    pub cold: usize,
    /// Count of sessions in Evicted (prefix-hash retained) tier.
    pub evicted: usize,
}

impl TierCounts {
    /// Total count of all managed sessions across all tiers.
    #[must_use]
    pub const fn total(self) -> usize {
        self.hot + self.warm + self.cold + self.evicted
    }
}

/// Explicit yield request signaling that a session is entering an idle gap (e.g. executing a tool).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct YieldRequest {
    /// Session yielding its execution slot.
    pub session_id: SessionId,
    /// Estimated idle duration if known.
    pub expected_idle: Option<Duration>,
}

impl YieldRequest {
    /// Construct a new yield request for a session ID.
    #[must_use]
    pub const fn new(session_id: SessionId, expected_idle: Option<Duration>) -> Self {
        Self {
            session_id,
            expected_idle,
        }
    }
}

/// Model metadata reported by the backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Canonical model identifier name.
    pub name: String,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum context window length in tokens.
    pub max_context_length: TokenCount,
    /// Hidden embedding dimension size.
    pub hidden_size: usize,
    /// Number of transformer layers in the model graph.
    pub num_layers: usize,
}

/// Backend capabilities reported via the seam.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCaps {
    /// Whether native reasoning (`<think>` channel) is supported.
    pub supports_reasoning: bool,
    /// Whether native tool calling is supported.
    pub supports_tools: bool,
    /// Maximum context length in tokens.
    pub max_context_length: TokenCount,
    /// Telemetry stats frequency supported in Hz.
    pub stats_cadence_hz: u32,
}

/// Token usage summary returned on completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Usage {
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: u32,
    /// Number of output tokens generated during decode.
    pub completion_tokens: u32,
    /// Total tokens processed.
    pub total_tokens: u32,
    /// Number of prompt tokens reused from prefix cache (prefill skipped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
}

/// Reason generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Reached end-of-sequence token or stop token.
    Stop,
    /// Reached maximum token limit.
    Length,
    /// Model emitted tool call.
    ToolCalls,
    /// Generation was cancelled by client.
    Cancelled,
    /// Generation stopped due to an error.
    Error,
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stop => f.write_str("stop"),
            Self::Length => f.write_str("length"),
            Self::ToolCalls => f.write_str("tool_calls"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Error => f.write_str("error"),
        }
    }
}

/// Real-time inference statistics frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct StatsFrame {
    /// Current decode throughput in tokens per second.
    pub tokens_per_second: f32,
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Average inter-token latency in milliseconds.
    pub inter_token_latency_ms: f32,
    /// Number of currently active sessions in memory.
    pub active_sessions: usize,
    /// Current request queue depth.
    pub queue_depth: usize,
    /// Estimated memory bytes occupied by active sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    /// Current memory pressure status level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pressure: Option<MemoryPressure>,
    /// Current thermal throttling state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_state: Option<ThermalState>,
    /// Breakdown of sessions across lifecycle tiers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_counts: Option<TierCounts>,
    /// Cumulative tokens skipped via prefix cache reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_reused_tokens: Option<u64>,
    /// Prefix cache hit ratio (0.0 to 1.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hit_ratio: Option<f32>,
    /// Active checkpointed anchor count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_count: Option<usize>,
    /// Cumulative prefix divergence count across all roles (`L153.F.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_divergence_total: Option<u64>,
    /// Cumulative prefix divergence count for system role (`L153.F.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_divergence_system: Option<u64>,
    /// Cumulative prefix divergence count for user role (`L153.F.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_divergence_user: Option<u64>,
    /// Cumulative prefix divergence count for assistant role (`L153.F.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_divergence_assistant: Option<u64>,
    /// Cumulative prefix divergence count for tool role (`L153.F.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_divergence_tool: Option<u64>,
}

/// Generation request submitted to the runtime.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// Optional conversation turn identifier.
    pub turn_id: Option<TurnId>,
    /// Optional pinned session identifier (`docs/design/serve.md` §16.4).
    pub session_id: Option<SessionId>,
    /// Principal security scope for tenant isolation (`docs/design/serve.md` §16.4.7).
    pub scope: PrincipalScope,
    /// Optional configuration fingerprint identifying model, quant, `LoRA`.
    pub config_fingerprint: Option<ConfigFingerprint>,
    /// Optional key for staged request tools (`L153.A.4`).
    pub staged_tools_key: Option<crate::worker::staged_tools::StagedToolsKey>,
    /// Optional request-scoped immutable `Arc<[ToolSpec]>` declarations (`L180.F`).
    pub scoped_tools: Option<std::sync::Arc<[flm_agent::ToolSpec]>>,
    /// Optional raw text prompt.
    pub prompt: Option<String>,
    /// Optional pre-tokenized token IDs.
    pub prompt_tokens: Option<Vec<u32>>,
    /// Optional conversation messages.
    pub messages: Vec<Message>,
    /// Sampling temperature (0.0 = greedy).
    pub temperature: f32,
    /// Top-P nucleus sampling threshold.
    pub top_p: Option<f32>,
    /// Top-K sampling threshold.
    pub top_k: Option<usize>,
    /// Repetition penalty factor.
    pub repetition_penalty: Option<f32>,
    /// Optional random seed for deterministic sampling.
    pub seed: Option<u64>,
    /// Whether to force greedy sampling for all steps.
    pub greedy: bool,
    /// Maximum tokens to generate.
    pub max_tokens: Option<usize>,
    /// List of token IDs that trigger termination.
    pub stop_tokens: Vec<u32>,
    /// Scheduling priority class for multi-agent concurrency ladder (`docs/design/serve.md` §16.4, `docs/agent_core.md` §7.3).
    pub priority: RunPriority,
    /// Session execution mode (Standard, Anonymous, Yolo).
    pub mode: SessionExecutionMode,
    /// Optional explicit reasoning (`<think>`) override.
    pub enable_thinking: Option<bool>,
    /// Active tool declarations forwarded to the runtime chat template (`L85.B.2`).
    pub tools: Vec<flm_agent::ToolSpec>,
    /// Optional tool choice constraint forwarded to the runtime chat template (`L85.B.2`).
    pub tool_choice: Option<flm_agent::backend::ToolChoice>,
    /// Optional JSON schema string for grammar-constrained decode (`L76.F.6`).
    pub grammar_schema: Option<String>,
    /// Optional min-p truncation threshold.
    pub min_p: Option<f32>,
    /// Optional locally typical sampling threshold.
    pub typical_p: Option<f32>,
    /// Optional Mirostat v2 target surprise `tau`.
    pub mirostat_tau: Option<f32>,
    /// Optional caller cap on reasoning (`<think>`) tokens for thinking requests.
    ///
    /// The decode-level reasoning governor force-closes the think block after
    /// `min(reasoning_budget, model-size default)` reasoning tokens (see
    /// [`crate::worker::reasoning_governor`]); `None` uses the model-size default.
    pub reasoning_budget: Option<usize>,
    /// Optional explicit per-request `LoRA` / `aLoRA` adapter overrides (`L179.A`).
    ///
    /// - `None`: inherit globally active adapters in [`crate::lora::AdapterHotSwapManager`].
    /// - `Some(empty)`: run strictly on base weights (`AdapterIdentity::None`).
    /// - `Some(entries)`: validate and apply the specified `{ id, scale }` adapters.
    pub lora_adapters: Option<Vec<crate::lora::RequestLoraAdapter>>,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            turn_id: None,
            session_id: None,
            scope: PrincipalScope::default(),
            config_fingerprint: None,
            staged_tools_key: None,
            scoped_tools: None,
            prompt: None,
            prompt_tokens: None,
            messages: Vec::new(),
            temperature: 0.7,
            top_p: Some(0.95),
            top_k: Some(40),
            repetition_penalty: None,
            seed: None,
            greedy: false,
            max_tokens: Some(DEFAULT_MAX_NEW_TOKENS),
            stop_tokens: Vec::new(),
            priority: RunPriority::Background,
            mode: SessionExecutionMode::Standard,
            enable_thinking: None,
            tools: Vec::new(),
            tool_choice: None,
            grammar_schema: None,
            min_p: None,
            typical_p: None,
            mirostat_tau: None,
            reasoning_budget: None,
            lora_adapters: None,
        }
    }
}

impl GenerateRequest {
    /// Create a new request from a string prompt.
    #[must_use]
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: Some(prompt.into()),
            ..Self::default()
        }
    }

    /// Create a new request from pre-tokenized IDs.
    #[must_use]
    pub fn from_tokens(tokens: Vec<u32>) -> Self {
        Self {
            prompt_tokens: Some(tokens),
            ..Self::default()
        }
    }

    /// Create a new request from a list of agent messages.
    #[must_use]
    pub fn from_messages(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }

    /// Pin request to an explicit session ID.
    #[must_use]
    pub fn with_session_id(mut self, session_id: SessionId) -> Self {
        self.session_id = Some(session_id);
        self
    }

    /// Set principal scope for multi-tenant isolation.
    #[must_use]
    pub fn with_scope(mut self, scope: PrincipalScope) -> Self {
        self.scope = scope;
        self
    }

    /// Set explicit configuration fingerprint.
    #[must_use]
    pub const fn with_config_fingerprint(mut self, fp: ConfigFingerprint) -> Self {
        self.config_fingerprint = Some(fp);
        self
    }

    /// Set scheduling priority.
    #[must_use]
    pub const fn with_priority(mut self, priority: RunPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Set session execution mode.
    #[must_use]
    pub const fn with_mode(mut self, mode: SessionExecutionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set explicit per-request `LoRA` / `aLoRA` adapter overrides (`L179.A`).
    #[must_use]
    pub fn with_lora_adapters(mut self, adapters: Vec<crate::lora::RequestLoraAdapter>) -> Self {
        self.lora_adapters = Some(adapters);
        self
    }
}

/// Default estimated wait per queued request in milliseconds when no prior TTFT sample exists (`L76.F.4`).
pub const DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS: u64 = 100;

/// Time-to-first-token phase breakdown per request (`docs/design/time_to_first_token.md` §9.1, `L153.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtftBreakdown {
    /// Wall-clock time spent mounting weights or loading models (0 if already mounted).
    pub mount: Duration,
    /// Wall-clock time spent waiting for background warm-up to finish.
    pub warm_up_wait: Duration,
    /// Wall-clock time spent rendering chat template and tokenizing prompt text.
    pub prepare: Duration,
    /// Wall-clock time spent looking up reusable prefix in session registry.
    pub prefix_lookup: Duration,
    /// Wall-clock time spent taking, attaching, or restoring session state.
    pub restore: Duration,
    /// Wall-clock time spent in prompt prefill GPU compute slices.
    pub prefill: Duration,
    /// Wall-clock time spent sampling the first completion token.
    pub first_sample: Duration,
    /// Total prompt token count.
    pub prompt_tokens: u32,
    /// Number of prompt tokens reused from prefix cache.
    pub reused_tokens: u32,
    /// Prefix cache reuse classification outcome.
    pub reuse_outcome: ReuseOutcome,
    /// Number of shader or pipeline compiles triggered during this request.
    pub pipeline_compiles: u32,
    /// Number of host-GPU synchronizations performed during prefill.
    pub host_syncs: u32,
    /// Number of prefill chunks processed.
    pub prefill_chunks: u32,
}

/// Prefix cache reuse outcome classification (`docs/design/time_to_first_token.md` §9.1, `L153.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReuseOutcome {
    /// Exact prefix extension of a cached session.
    Extension,
    /// Restored from an anchor checkpoint at the given position.
    AnchorRestore {
        /// Anchor position in tokens.
        anchor_position: u32,
    },
    /// History was truncated to common prefix length.
    Truncated {
        /// Number of common prefix tokens retained.
        common: u32,
    },
    /// Shared prefix forked across different sessions.
    CrossSessionFork,
    /// Prefix divergence detected at index with role.
    Miss {
        /// Token index where divergence occurred.
        divergence_index: u32,
        /// Role at the point of divergence.
        divergence_role: Role,
    },
    /// Cold start with zero prefix reuse.
    Cold,
}

/// Token events streamed across the async boundary (`docs/runtime.md`, `docs/design/serve.md` §16.3, `L76.F.4`).
#[derive(Debug, Clone, PartialEq)]
pub enum TokenEvent {
    /// Request was accepted into queue with position and estimated wait (`L76.F.4`).
    Accepted {
        /// Current position in admission queue (0 = currently executing).
        queue_pos: u32,
        /// Estimated wait time in milliseconds before prefill begins.
        estimated_wait_ms: u64,
    },
    /// Live queue position update emitted as earlier requests drain (`L76.F.4`).
    QueuePositionUpdate {
        /// Updated position in admission queue (0 = dequeued for execution).
        queue_pos: u32,
        /// Updated estimated wait time in milliseconds.
        estimated_wait_ms: u64,
    },
    /// Request is queued with position.
    Queued {
        /// Current position in admission queue.
        queue_pos: u32,
    },
    /// Prefill phase started with total prompt token count and cached prefix count (`L76.F.4`).
    PrefillStarted {
        /// Total prompt tokens in the request.
        total_tokens: u32,
        /// Prompt tokens reused from the prefix cache (`0` if cold).
        cached_tokens: u32,
    },
    /// Chunked prefill progress emitted at every chunk boundary (`<= 256` tokens) (`L76.F.4`).
    PrefillProgress {
        /// Cumulative prompt tokens processed so far (including cached prefix tokens).
        processed_tokens: u32,
        /// Alias for `processed_tokens` (`docs/runtime.md`, `docs/design/serve.md`).
        prefilled_tokens: u32,
        /// Total prompt tokens in the turn.
        total_tokens: u32,
        /// Completion percentage (`0.0..=100.0`).
        pct: f32,
        /// Elapsed prefill time in milliseconds.
        elapsed_ms: f32,
        /// Effective prefill throughput in tokens per second.
        tokens_per_sec: f32,
    },
    /// Prefill completed with prompt token count, cached tokens, TTFT, and throughput (`L76.F.4`).
    Prefilled {
        /// Number of prompt tokens processed.
        prompt_tokens: TokenCount,
        /// Number of prompt tokens reused from prefix cache.
        cached_tokens: u32,
        /// Time to first token duration.
        ttft: Duration,
        /// Time to first token in milliseconds.
        ttft_ms: f32,
        /// Prefill throughput in tokens per second.
        prefill_tokens_per_sec: f32,
    },
    /// Next generated text delta token.
    Delta {
        /// Detokenized text piece.
        text: String,
        /// Generated token ID.
        token: TokenId,
        /// Optional log probability.
        logprob: Option<f32>,
    },
    /// Visible decode token text (`L76.F.4`).
    Token(String),
    /// Separate reasoning channel output (e.g. `<think>` block content).
    Reasoning {
        /// Reasoning text snippet.
        text: String,
    },
    /// Tool execution yield event signaling expected idle gap.
    Yielded {
        /// Expected duration of the tool execution idle gap.
        expected_idle: Option<Duration>,
    },
    /// Periodic 10 Hz (`100ms`) telemetry stats frame (`L76.F.4`).
    Stats(StatsFrame),
    /// Generation successfully completed.
    Done {
        /// Reason for termination.
        reason: FinishReason,
        /// Total token usage metrics including cached tokens.
        usage: Usage,
    },
    /// Generation finished with terminal reason and final telemetry snapshot (`L76.F.4`).
    Finished {
        /// Reason for termination.
        reason: FinishReason,
        /// Final telemetry stats snapshot at completion.
        stats: StatsFrame,
    },
    /// Generation failed with a strongly-typed runtime error.
    Failed(RuntimeError),
    /// Detailed phase timing and prefix reuse breakdown before first token emission (`L153.F.1`).
    TtftBreakdown {
        /// Time-to-first-token breakdown metrics across mount, prepare, lookup, restore, prefill, sample.
        breakdown: TtftBreakdown,
    },
}

impl TokenEvent {
    /// Construct a [`TokenEvent::Accepted`] frame (`L76.F.4`).
    #[must_use]
    pub const fn accepted(queue_pos: u32, estimated_wait_ms: u64) -> Self {
        Self::Accepted {
            queue_pos,
            estimated_wait_ms,
        }
    }

    /// Construct a [`TokenEvent::QueuePositionUpdate`] frame (`L76.F.4`).
    #[must_use]
    pub const fn queue_position_update(queue_pos: u32, estimated_wait_ms: u64) -> Self {
        Self::QueuePositionUpdate {
            queue_pos,
            estimated_wait_ms,
        }
    }

    /// Construct a [`TokenEvent::PrefillStarted`] frame (`L76.F.4`).
    #[must_use]
    pub const fn prefill_started(total_tokens: u32, cached_tokens: u32) -> Self {
        Self::PrefillStarted {
            total_tokens,
            cached_tokens,
        }
    }

    /// Construct a [`TokenEvent::PrefillProgress`] frame (`L76.F.4`).
    #[must_use]
    pub fn prefill_progress(
        processed_tokens: u32,
        total_tokens: u32,
        elapsed_ms: f32,
        tokens_per_sec: f32,
    ) -> Self {
        let pct = if total_tokens > 0 {
            let ratio = flm_common::sampling::f64_to_f32_lossy(
                (f64::from(processed_tokens) / f64::from(total_tokens)) * 100.0,
                0.0,
            );
            ratio.clamp(0.0, 100.0)
        } else {
            100.0
        };
        Self::PrefillProgress {
            processed_tokens,
            prefilled_tokens: processed_tokens,
            total_tokens,
            pct,
            elapsed_ms,
            tokens_per_sec,
        }
    }

    /// Construct a [`TokenEvent::Prefilled`] frame (`L76.F.4`).
    #[must_use]
    pub fn prefilled(prompt_tokens: TokenCount, cached_tokens: u32, ttft: Duration) -> Self {
        let ttft_ms = (ttft.as_secs_f32() * 1000.0).max(0.001);
        let prefill_tokens_per_sec = flm_common::sampling::f64_to_f32_lossy(
            f64::from(prompt_tokens.get().max(1)) / f64::from((ttft_ms / 1000.0).max(1e-6)),
            0.0,
        );
        Self::Prefilled {
            prompt_tokens,
            cached_tokens,
            ttft,
            ttft_ms,
            prefill_tokens_per_sec,
        }
    }

    /// Construct a [`TokenEvent::Reasoning`] frame (`L76.F.4`).
    #[must_use]
    pub fn reasoning(text: impl Into<String>) -> Self {
        Self::Reasoning { text: text.into() }
    }

    /// Construct a [`TokenEvent::Token`] frame (`L76.F.4`).
    #[must_use]
    pub fn token(text: impl Into<String>) -> Self {
        Self::Token(text.into())
    }

    /// Construct a [`TokenEvent::Finished`] frame (`L76.F.4`).
    #[must_use]
    pub const fn finished(reason: FinishReason, stats: StatsFrame) -> Self {
        Self::Finished { reason, stats }
    }

    /// Construct a [`TokenEvent::TtftBreakdown`] frame (`L153.F.1`).
    #[must_use]
    pub const fn ttft_breakdown(breakdown: TtftBreakdown) -> Self {
        Self::TtftBreakdown { breakdown }
    }
}
