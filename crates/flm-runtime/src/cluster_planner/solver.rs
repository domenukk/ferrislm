#![forbid(unsafe_code)]
//! Exact `O(P * L^2)` fewest-hops & min-max bottleneck solver for 1..=64 phone inference clusters.
//!
//! Computes contiguous layer-range partitions, fewest-hop active rings, hot-standby failover
//! replica promotion, flash-storage-aware `qwen4exp` PLE placement, post-load-crash share caps,
//! mobile browser memory ceilings, and validated `[placement]` configurations.

use flm_config::{
    FlmConfig,
    error::ConfigError,
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, DEFAULT_MAX_WORKER_SESSIONS,
        DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS, LayerRangeSpec, PipelineTopology,
        PlacementConfig, RingTransportMode, WireActivationDType,
    },
    secrets::SecretRef,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{
    assignments::AssignmentBuilder,
    load_guard::{MAX_RECOVERABLE_LOAD_DEATHS, MobileBrowserKind},
    model_profile::ModelShardingProfile,
    perf::{
        GIB_F64, NATIVE_MTP_MULTI_LAYER_SPEEDUP_X, NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X,
        build_mobile_storage_buffer_advisories, compute_perf_estimate, validate_plan_inputs,
    },
    solver_dp::{
        DpConstraints, HeadStageBudget, MtpSolveContext, apply_crash_and_browser_caps,
        solve_stage_ranges_dp, solve_with_mtp_and_ple,
    },
    u64_to_f64,
};

/// Maximum number of phones supported in a single planned ring/star cluster (`64`).
pub const MAX_CLUSTER_PLAN_NODES: usize = 64;
/// Binary mebibyte (`1024 * 1024` bytes).
pub const BYTES_PER_MIB_U64: u64 = 1024 * 1024;
/// Binary gibibyte (`1024^3` bytes).
pub const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
/// Default effective LPDDR5X memory bandwidth for a flagship phone (`55.0 GB/s`).
pub const DEFAULT_PHONE_MEM_BW_GBPS: f64 = 55.0;
/// Default peer-to-peer Wi-Fi 6/7 or USB-LAN round-trip latency per hop (`1.5 ms`).
pub const DEFAULT_PHONE_LINK_RTT_MS: f64 = 1.5;
/// Default sustained peer-to-peer Wi-Fi 6/7 or USB-LAN throughput (`800.0 Mbps`).
pub const DEFAULT_PHONE_LINK_MBPS: f64 = 800.0;
/// Default target context window (`32,768` tokens).
pub const DEFAULT_PLAN_CONTEXT_LEN: usize = 32_768;
/// Default bytes per cached KV element (`2` for `bf16` / `f16`; use `1` for `q8` KV).
pub const DEFAULT_PLAN_KV_ELEM_BYTES: usize = 2;
/// Default per-phone runtime, scratch, and Vulkan/HTTP buffer reserve (`256 MiB`).
pub const DEFAULT_PLAN_RUNTIME_OVERHEAD_BYTES: u64 = 256 * BYTES_PER_MIB_U64;
/// Default speculative draft lookahead (`K = 4`) for analytical throughput estimation.
pub const DEFAULT_PLAN_SPECULATIVE_DRAFT_K: usize = 4;
/// Default prompt length (`4,096` tokens) for analytical sequential vs wavefront TTFT estimation.
pub const DEFAULT_PLAN_PROMPT_TOKENS: usize = 4096;
/// Conservative single-SSBO mobile Vulkan `VkPhysicalDeviceLimits::maxStorageBufferRange` ceiling
/// (`1 GiB`) across Android Adreno/Mali GPUs; shards larger than this bind per-layer/chunked SSBOs.
pub const MOBILE_VULKAN_MAX_STORAGE_BUFFER_RANGE_BYTES: u64 = BYTES_PER_GIB;

const DEFAULT_NODE_NAME: &str = "phone-00";
const DEFAULT_NODE_URL: &str = "http://127.0.0.1:8080";

const fn default_mtp_speedup_one() -> f64 {
    1.0
}

const fn default_minimize_hops_true() -> bool {
    true
}

/// Hardware, flash-storage, GPU-binding, and crash-history specification of one candidate node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhoneNodeSpec {
    /// Unique normalized peer slug (e.g. `"phone-00"`).
    pub name: String,
    /// Absolute `http(s)` base URL where `flm serve` listens on this phone.
    pub url: String,
    /// Optional secret reference (`env:VAR` / `keychain:KEY`) for peer authentication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ref: Option<SecretRef>,
    /// Usable RAM / unified memory budget available to `flm serve` in bytes.
    pub usable_ram_bytes: u64,
    /// Sustained DRAM read bandwidth in `GB/s` (defaults to [`DEFAULT_PHONE_MEM_BW_GBPS`]).
    pub mem_bw_gbps: f64,
    /// One-hop network RTT in milliseconds (defaults to [`DEFAULT_PHONE_LINK_RTT_MS`]).
    pub link_rtt_ms: f64,
    /// Sustained network link throughput in `Mbps` (defaults to [`DEFAULT_PHONE_LINK_MBPS`]).
    pub link_mbps: f64,
    /// Whether this node is eligible to serve as the API head (`embed_tokens` + `lm_head`).
    pub is_head_candidate: bool,
    /// Free flash/SSD storage bytes available for shard downloads (crucial for `28.8 GiB` PLE).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_bytes: Option<u64>,
    /// GPU `maxStorageBufferBindingSize` / `maxStorageBufferRange` ceiling in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_binding_bytes: Option<u64>,
    /// Mobile browser tab classification when this peer runs inside iOS Safari or Android WebGPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_mobile_browser: Option<MobileBrowserKind>,
    /// Consecutive un-cleared model-load kills (`shard_load_breadcrumb.json`) observed on startup.
    #[serde(default)]
    pub prior_load_deaths: u8,
    /// Optional explicit safe memory pledge cap in bytes (e.g. from prior load-death recovery).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_pledge_cap_bytes: Option<u64>,
}

impl Default for PhoneNodeSpec {
    fn default() -> Self {
        Self {
            name: DEFAULT_NODE_NAME.to_owned(),
            url: DEFAULT_NODE_URL.to_owned(),
            token_ref: None,
            usable_ram_bytes: 0,
            mem_bw_gbps: DEFAULT_PHONE_MEM_BW_GBPS,
            link_rtt_ms: DEFAULT_PHONE_LINK_RTT_MS,
            link_mbps: DEFAULT_PHONE_LINK_MBPS,
            is_head_candidate: true,
            free_disk_bytes: None,
            max_storage_binding_bytes: None,
            is_mobile_browser: None,
            prior_load_deaths: 0,
            safe_pledge_cap_bytes: None,
        }
    }
}

impl PhoneNodeSpec {
    /// Constructs a [`PhoneNodeSpec`] with standard flagship LPDDR5X and Wi-Fi 6/7 link defaults.
    #[must_use]
    pub fn new(name: impl Into<String>, url: impl Into<String>, usable_ram_bytes: u64) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            usable_ram_bytes,
            ..Self::default()
        }
    }

    /// Returns the pre-crash RAM ceiling after applying `safe_pledge_cap_bytes` and mobile browser
    /// per-tab ceilings (`1.0 GiB` iOS Safari; `0.5 / 1.0 / 2.0 GiB` Android browser).
    #[must_use]
    pub fn browser_and_pledge_capped_ram_bytes(&self) -> u64 {
        let mut cap = self.usable_ram_bytes;
        if let Some(pledge_cap) = self.safe_pledge_cap_bytes {
            cap = cap.min(pledge_cap);
        }
        if let Some(browser) = self.is_mobile_browser {
            cap = cap.min(browser.tab_memory_ceiling_bytes());
        }
        cap
    }

    /// Effective usable RAM bytes after applying mobile browser caps, `safe_pledge_cap_bytes`, and
    /// `prior_load_deaths` (`0` when `prior_load_deaths >= 2`, halved when `prior_load_deaths == 1`).
    #[must_use]
    pub fn effective_usable_ram_bytes(&self) -> u64 {
        if self.prior_load_deaths >= MAX_RECOVERABLE_LOAD_DEATHS {
            return 0;
        }
        let base = self.browser_and_pledge_capped_ram_bytes();
        if self.prior_load_deaths == 1 && self.safe_pledge_cap_bytes.is_none() {
            base.div_euclid(2)
        } else {
            base
        }
    }

    /// Returns `true` when repeated load kills disqualify this node from hosting model layers.
    #[must_use]
    pub const fn is_excluded_by_load_crashes(&self) -> bool {
        self.prior_load_deaths >= MAX_RECOVERABLE_LOAD_DEATHS
    }
}

/// Role policy for the cluster's entry-point head phone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadRoleMode {
    /// Head phone hosts `embed_tokens` + `lm_head` AND the opening decoder layer range `0..k`.
    #[default]
    Hybrid,
    /// Thin coordinator head hosts strictly `embed_tokens` + `lm_head` (`0` decoder layers);
    /// worker phones tile the entire `0..num_layers` stack.
    CoordinatorOnly,
}

/// Tuning knobs and constraints for [`solve_multi_phone_cluster_plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterPlanOptions {
    /// Target sequence context window in tokens.
    pub context_len: usize,
    /// Bytes per cached KV scalar (`2` for `bf16`/`f16`, `1` for `q8`).
    pub kv_bytes_per_elem: usize,
    /// Concurrent active session state slots budgeted on each phone.
    pub max_sessions: usize,
    /// Fixed runtime + activation scratch overhead reserved per phone in bytes.
    pub runtime_overhead_bytes_per_node: u64,
    /// Whether the head phone also executes initial decoder layers or acts as coordinator-only.
    pub head_mode: HeadRoleMode,
    /// Requested wire activation dtype (`Auto` resolves to `q8_0` at `>= 9` remote hops).
    pub activation_dtype: WireActivationDType,
    /// Pipeline dispatch topology (`Auto` / `Ring` vs `Star`).
    pub topology: PipelineTopology,
    /// Micro-batch token count for concurrent wavefront prompt prefill.
    pub prefill_microbatch_tokens: usize,
    /// Speculative draft token count `K` for batched `M = K + 1` decode estimation.
    pub speculative_draft_k: usize,
    /// Representative prompt token count for TTFT speedup estimation.
    pub prompt_tokens_estimate: usize,
    /// Automatically promote surplus eligible phones to hot-standby failover replicas.
    pub assign_spare_nodes_as_standbys: bool,
    /// Order worker phones by descending `usable_ram_bytes` then `mem_bw_gbps` (`false` preserves
    /// caller-declared physical ring order when all phones are needed).
    #[serde(default)]
    pub sort_nodes_by_ram: bool,
    /// Pack active layers onto the fewest highest-RAM / fastest phones `K <= N` that fit the full
    /// model + KV + MTP without offloading, promoting the remaining `N - K` phones to hot-standby
    /// failover replicas (`false` spreads layers across all eligible phones; CLI `--use-all-nodes`).
    #[serde(default = "default_minimize_hops_true")]
    pub minimize_hops: bool,
}

impl Default for ClusterPlanOptions {
    fn default() -> Self {
        Self {
            context_len: DEFAULT_PLAN_CONTEXT_LEN,
            kv_bytes_per_elem: DEFAULT_PLAN_KV_ELEM_BYTES,
            max_sessions: 1,
            runtime_overhead_bytes_per_node: DEFAULT_PLAN_RUNTIME_OVERHEAD_BYTES,
            head_mode: HeadRoleMode::Hybrid,
            activation_dtype: WireActivationDType::Auto,
            topology: PipelineTopology::Auto,
            prefill_microbatch_tokens: DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS,
            speculative_draft_k: DEFAULT_PLAN_SPECULATIVE_DRAFT_K,
            prompt_tokens_estimate: DEFAULT_PLAN_PROMPT_TOKENS,
            assign_spare_nodes_as_standbys: true,
            sort_nodes_by_ram: false,
            minimize_hops: true,
        }
    }
}

/// Assigned execution role of a phone in a solved [`MultiPhoneClusterPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum PlannedNodeRole {
    /// Head node hosting embeddings, output head, and local opening layers `0..k` (`Hybrid`).
    HeadAndPrimary {
        /// Zero-based pipeline stage index (`0`).
        stage_index: usize,
    },
    /// Thin coordinator head hosting strictly embeddings and output head (`0` decoder layers).
    HeadCoordinator,
    /// Primary worker phone serving a contiguous decoder layer shard.
    PrimaryWorker {
        /// Zero-based pipeline stage index in `0..active_stage_count`.
        stage_index: usize,
    },
    /// Hot-standby spare phone mirroring `primary_name`'s exact layer range for instant failover.
    #[serde(alias = "hot_standby_spare")]
    StandbyReplica {
        /// Name of the primary worker phone protected by this hot-standby spare.
        primary_name: String,
    },
    /// Idle spare / ask-only guest phone left out of active ring stages.
    #[serde(alias = "idle_spare")]
    Spare,
}

impl PlannedNodeRole {
    /// Returns `true` when this node is a promoted hot-standby failover spare.
    #[must_use]
    pub const fn is_hot_standby_spare(&self) -> bool {
        matches!(self, Self::StandbyReplica { .. })
    }

    /// Returns `true` when this node is an unassigned idle spare or crash-excluded guest.
    #[must_use]
    pub const fn is_idle_spare(&self) -> bool {
        matches!(self, Self::Spare)
    }
}

/// Concrete memory, disk, bandwidth, layer-range, ring-neighbor, and shard assignment for a phone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedPhoneAssignment {
    /// Peer slug of the phone.
    pub name: String,
    /// Base HTTP(S) URL of the phone.
    pub url: String,
    /// Optional auth token reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ref: Option<SecretRef>,
    /// Assigned role (`HeadAndPrimary`, `HeadCoordinator`, `PrimaryWorker`, `StandbyReplica`, `Spare`).
    pub role: PlannedNodeRole,
    /// Contiguous layer range loaded on this phone (`None` for `HeadCoordinator` and `Spare`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<LayerRangeSpec>,
    /// Immediate `O(1)` next-hop worker URL for daisy-chained ring forwarding (`None` on leaf/head).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_ring_hop_url: Option<String>,
    /// Effective usable RAM capacity on this phone in bytes (after browser & post-crash caps).
    pub usable_ram_bytes: u64,
    /// Resident model weight bytes placed on this phone (including embed/head on head node).
    pub resident_weight_bytes: u64,
    /// Additional flash disk bytes occupied by `per_layer_token_embd` (`28.8 GiB` on `blk.1` owner).
    #[serde(default)]
    pub ple_disk_bytes: u64,
    /// KV + recurrent session state bytes budgeted on this phone at target context length.
    pub state_bytes: u64,
    /// Runtime and activation scratch overhead reserved on this phone.
    pub overhead_bytes: u64,
    /// Total committed RAM (`resident_weight_bytes + state_bytes + overhead_bytes`).
    pub total_used_bytes: u64,
    /// Remaining free RAM headroom (`usable_ram_bytes - total_used_bytes`).
    pub headroom_bytes: u64,
    /// Active weight bytes read per single-token decode step on this phone.
    pub active_bytes_per_token: u64,
    /// Estimated per-token DRAM-bound compute time on this phone in milliseconds.
    pub estimated_compute_ms_per_token: f64,
    /// Minimal subset of checkpoint shard filenames this phone must store locally.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_files: Vec<String>,
}

/// Analytical end-to-end latency, throughput, wire-payload, and prefill speedup estimates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPerfEstimate {
    /// Concrete wire activation dtype selected for remote hops (`q8_0` at `>= 9` remote hops).
    pub resolved_activation_dtype: WireActivationDType,
    /// Number of active primary pipeline stages covering `0..num_layers`.
    pub active_pipeline_stages: usize,
    /// Number of remote worker stages invoked per token.
    pub remote_stage_count: usize,
    /// Number of hot-standby failover replicas assigned across remote stages.
    pub standby_replica_count: usize,
    /// Single-token activation wire payload per hop in bytes.
    pub decode_wire_bytes_per_hop: u64,
    /// Single micro-batch activation wire payload per hop during wavefront prefill in bytes.
    pub prefill_microbatch_wire_bytes_per_hop: u64,
    /// Total ring/star network latency (RTT + serialization) per decode step in milliseconds.
    pub ring_network_ms_per_step: f64,
    /// Slowest single phone's compute latency per decode token in milliseconds (`max_i`).
    pub bottleneck_compute_ms_per_token: f64,
    /// Sum of compute latency across all pipeline stages + head for one decode token (`sum_i`).
    pub total_stage_compute_ms_per_token: f64,
    /// Estimated single-stream non-speculative decode throughput (`tok/s`).
    pub estimated_decode_tok_per_s: f64,
    /// Analytical native in-model `MTP` decode speedup multiplier (`1.0`, `~2.1x`, or `~2.6x`).
    #[serde(default = "default_mtp_speedup_one")]
    pub native_mtp_speedup_x: f64,
    /// Estimated decode throughput (`tok/s`) using zero-hop native in-model `MTP` on the head.
    #[serde(default)]
    pub estimated_native_mtp_tok_per_s: f64,
    /// Estimated single-stream speculative decode throughput (`tok/s`) with batched verification.
    pub estimated_speculative_tok_per_s: f64,
    /// Estimated prompt TTFT under naive sequential chunked prefill in milliseconds.
    pub estimated_prefill_ttft_sequential_ms: f64,
    /// Estimated prompt TTFT under concurrent wavefront micro-batch pipelining in milliseconds.
    pub estimated_prefill_ttft_pipelined_ms: f64,
    /// Analytical wavefront prefill speedup factor (`sequential_ms / pipelined_ms`).
    pub prefill_pipeline_speedup_x: f64,
}

/// Complete solved multi-phone placement and performance report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiPhoneClusterPlan {
    /// Model name from the input [`ModelShardingProfile`].
    pub model_name: String,
    /// Canonical model architecture identifier.
    pub architecture: String,
    /// Total decoder layers partitioned (`0..num_layers`).
    pub num_layers: usize,
    /// Effective bits per weight assumed in this plan.
    pub bits_per_weight: f64,
    /// Zero-based decoder layers holding `per_layer_token_embd` (empty if none).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ple_layers: Vec<usize>,
    /// Planner options used to generate this solution.
    pub options: ClusterPlanOptions,
    /// Name of the selected head phone.
    pub head_node_name: String,
    /// `true` when the head phone keeps the native `MTP` / `nextn` predictor resident.
    #[serde(default)]
    pub mtp_enabled_on_head: bool,
    /// Ordered per-phone assignments (head, primary stages in layer order, standbys, idle spares).
    pub assignments: Vec<PlannedPhoneAssignment>,
    /// Analytical network, memory-bandwidth, speculative decode, and wavefront prefill estimates.
    pub perf: ClusterPerfEstimate,
    /// Hardware, storage, crash-recovery, and context advisories.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub advisories: Vec<String>,
}

impl MultiPhoneClusterPlan {
    /// Emits a validated head-node [`PlacementConfig`] with all primary and hot-standby replica
    /// entries populated in `[[placement.peers]]` (grouped via `effective_layer_range_replica_groups`).
    ///
    /// # Errors
    /// Returns [`ClusterPlanError::InvalidConfig`] if validation fails.
    pub fn to_head_placement_config(&self) -> Result<PlacementConfig, ClusterPlanError> {
        let mut peers = Vec::new();
        for node in &self.assignments {
            if matches!(
                node.role,
                PlannedNodeRole::PrimaryWorker { .. } | PlannedNodeRole::StandbyReplica { .. }
            ) && let Some(layers) = node.layers
            {
                peers.push(ClusterPeerConfig {
                    name: node.name.clone(),
                    url: node.url.clone(),
                    token_ref: node.token_ref.clone(),
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(layers),
                });
            }
        }
        let routing_mode = if peers.is_empty() {
            ClusterRoutingMode::Auto
        } else {
            ClusterRoutingMode::LayerRangePipeline
        };
        let session_cap = self.options.max_sessions.max(DEFAULT_MAX_WORKER_SESSIONS);
        let config = PlacementConfig {
            layer_range: None,
            routing_mode,
            activation_dtype: self.options.activation_dtype,
            topology: self.options.topology,
            ring_transport: RingTransportMode::Auto,
            prefill_microbatch_tokens: Some(self.options.prefill_microbatch_tokens.max(1)),
            max_worker_sessions: Some(session_cap),
            remote: Vec::new(),
            peers,
            ..PlacementConfig::default()
        };
        config
            .validate()
            .map_err(|source| ClusterPlanError::InvalidConfig { source })?;
        Ok(config)
    }

    /// Serializes the head-node `[placement]` configuration as ready-to-use `agent.toml` text.
    ///
    /// # Errors
    /// Returns [`ClusterPlanError::InvalidConfig`] if validation or TOML serialization fails.
    pub fn to_head_placement_toml(&self) -> Result<String, ClusterPlanError> {
        let placement = self.to_head_placement_config()?;
        let cfg = FlmConfig {
            placement,
            ..FlmConfig::default()
        };
        cfg.to_toml()
            .map_err(|source| ClusterPlanError::InvalidConfig { source })
    }

    /// Emits a validated worker-side [`PlacementConfig`] for `worker_name` carrying its exact
    /// `layer_range` and single `O(1)` downstream ring neighbor (plus its hot-standby replicas).
    ///
    /// # Errors
    /// Returns [`ClusterPlanError`] if `worker_name` is missing, not a worker/standby, or invalid.
    pub fn to_worker_placement_config(
        &self,
        worker_name: &str,
    ) -> Result<PlacementConfig, ClusterPlanError> {
        let target = self
            .assignments
            .iter()
            .find(|a| a.name == worker_name)
            .ok_or_else(|| ClusterPlanError::InvalidInput {
                reason: format!("phone '{worker_name}' not found in cluster plan"),
            })?;
        let layers = target
            .layers
            .ok_or_else(|| ClusterPlanError::InvalidInput {
                reason: format!("phone '{worker_name}' has no assigned worker layer range"),
            })?;
        let mut peers = Vec::new();
        if let Some(ref next_url) = target.next_ring_hop_url
            && let Some(next_primary) = self.assignments.iter().find(|a| &a.url == next_url)
        {
            peers.push(ClusterPeerConfig {
                name: next_primary.name.clone(),
                url: next_primary.url.clone(),
                token_ref: next_primary.token_ref.clone(),
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: next_primary.layers,
            });
            for standby in &self.assignments {
                if matches!(
                    &standby.role,
                    PlannedNodeRole::StandbyReplica { primary_name } if primary_name == &next_primary.name
                ) {
                    peers.push(ClusterPeerConfig {
                        name: standby.name.clone(),
                        url: standby.url.clone(),
                        token_ref: standby.token_ref.clone(),
                        tls_cert_fp: None,
                        roles: ClusterPeerRoles::pipeline_only(),
                        layer_range: standby.layers,
                    });
                }
            }
        }
        // Register the head node with `request_routing = true` (`layer_range_worker = false`,
        // `layer_range = None`) so tail-to-head `binary_direct` return frames and fast worker
        // error delivery pass `ring_return`'s SSRF allowlist while preserving O(1) stage groups.
        if let Some(head) = self.assignments.iter().find(|a| {
            matches!(
                a.role,
                PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::HeadCoordinator
            )
        }) && head.url != target.url
            && !peers.iter().any(|existing| existing.url == head.url)
        {
            peers.push(ClusterPeerConfig {
                name: head.name.clone(),
                url: head.url.clone(),
                token_ref: head.token_ref.clone(),
                tls_cert_fp: None,
                roles: ClusterPeerRoles {
                    request_routing: true,
                    layer_range_worker: false,
                    mcp_tools: false,
                },
                layer_range: None,
            });
        }
        let session_cap = self.options.max_sessions.max(DEFAULT_MAX_WORKER_SESSIONS);
        let config = PlacementConfig {
            layer_range: Some(layers),
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: self.options.activation_dtype,
            topology: self.options.topology,
            ring_transport: RingTransportMode::Auto,
            prefill_microbatch_tokens: None,
            max_worker_sessions: Some(session_cap),
            remote: Vec::new(),
            peers,
            ..PlacementConfig::default()
        };
        config
            .validate()
            .map_err(|source| ClusterPlanError::InvalidConfig { source })?;
        Ok(config)
    }
}

/// Typed error returned when a phone cluster plan cannot be solved or validated.
#[derive(Debug, Error)]
pub enum ClusterPlanError {
    /// Invalid node list, duplicate names, zero layers, or exceeding `MAX_CLUSTER_PLAN_NODES`.
    #[error("invalid cluster plan input: {reason}")]
    InvalidInput {
        /// Actionable explanation of the invalid parameter.
        reason: String,
    },
    /// Invalid peer name, URL, or generated `[placement]` configuration.
    #[error("invalid cluster peer configuration: {source}")]
    InvalidConfig {
        /// Underlying config validation failure.
        #[source]
        source: ConfigError,
    },
    /// No phone with `is_head_candidate = true` has enough RAM for embeddings + output head.
    #[error(
        "no head-eligible phone can fit embeddings + LM head + overhead ({required_gib:.2} GiB needed; largest candidate has {max_candidate_gib:.2} GiB)"
    )]
    HeadCapacityExceeded {
        /// Required head RAM in GiB.
        required_gib: f64,
        /// Largest head-candidate RAM in GiB.
        max_candidate_gib: f64,
    },
    /// No phone has enough free flash storage (+ RAM) to hold `per_layer_token_embd` + layer weights.
    #[error("{message}")]
    InsufficientPleDiskSpace {
        /// Zero-based decoder layers requiring `per_layer_token_embd`.
        ple_layers: Vec<usize>,
        /// Byte size of `per_layer_token_embd` alone.
        ple_table_bytes: u64,
        /// Total free disk bytes required (`ple_table_bytes + weight_disk_bytes`).
        required_disk_bytes: u64,
        /// Largest `free_disk_bytes` reported across candidate nodes.
        max_free_disk_bytes: u64,
        /// Human-readable actionable error message naming `per_layer_token_embd`.
        message: String,
    },
    /// Target context length overflows a GPU `max_storage_binding_bytes` limit across candidates.
    #[error("{message}")]
    StorageBindingExceeded {
        /// Requested context length in tokens.
        requested_context_len: usize,
        /// Maximum context length supported by the tightest device's GPU binding limit.
        max_supported_context_len: usize,
        /// Human-readable actionable explanation.
        message: String,
    },
    /// The fleet's combined or per-phone RAM cannot fit the model at the requested precision/context.
    #[error("{message}")]
    InsufficientClusterMemory {
        /// Total required RAM across weights, state cache, and per-node overhead in bytes.
        required_bytes: u64,
        /// Total usable RAM across the supplied phone fleet in bytes.
        available_bytes: u64,
        /// Recommended quantization label that would fit (e.g. `"Q3_K (3.44 bpw)"`), if any.
        recommended_quant: Option<String>,
        /// Minimum number of `12 GiB` phones required at current precision and context.
        min_phones_12gb: usize,
        /// Minimum number of `16 GiB` phones required at current precision and context.
        min_phones_16gb: usize,
        /// Human-readable actionable diagnostic summary.
        message: String,
    },
}

impl From<ClusterPlanError> for flm_common::Error {
    fn from(err: ClusterPlanError) -> Self {
        Self::Config(err.to_string())
    }
}

pub(super) struct LayerPrefixSums {
    pub(super) resident: Vec<u64>,
    active: Vec<u64>,
    state: Vec<u64>,
}

impl LayerPrefixSums {
    fn build(profile: &ModelShardingProfile, opts: &ClusterPlanOptions) -> Self {
        let n = profile.layers.len();
        let mut resident = Vec::with_capacity(n + 1);
        let mut active = Vec::with_capacity(n + 1);
        let mut state = Vec::with_capacity(n + 1);
        resident.push(0);
        active.push(0);
        state.push(0);
        let sessions = opts.max_sessions.max(1);
        let kv_elem = opts.kv_bytes_per_elem.max(1);
        let (mut acc_r, mut acc_a, mut acc_s) = (0_u64, 0_u64, 0_u64);
        for layer in &profile.layers {
            acc_r = acc_r.saturating_add(layer.resident_weight_bytes);
            acc_a = acc_a.saturating_add(layer.active_weight_bytes_per_token);
            acc_s = acc_s.saturating_add(layer.state_bytes_for_context(
                opts.context_len,
                kv_elem,
                sessions,
            ));
            resident.push(acc_r);
            active.push(acc_a);
            state.push(acc_s);
        }
        Self {
            resident,
            active,
            state,
        }
    }

    pub(super) fn range_resident(&self, start: usize, end: usize) -> u64 {
        prefix_slice_diff(&self.resident, start, end)
    }

    pub(super) fn range_active(&self, start: usize, end: usize) -> u64 {
        prefix_slice_diff(&self.active, start, end)
    }

    pub(super) fn range_state(&self, start: usize, end: usize) -> u64 {
        prefix_slice_diff(&self.state, start, end)
    }
}

fn prefix_slice_diff(prefix: &[u64], start: usize, end: usize) -> u64 {
    let hi = prefix.get(end).map_or(0, |&v| v);
    let lo = prefix.get(start).map_or(0, |&v| v);
    hi.saturating_sub(lo)
}

const fn effective_ssbo_sort_key(node: &PhoneNodeSpec) -> (bool, u64) {
    match node.max_storage_binding_bytes {
        Some(limit) => (false, limit),
        None => (true, 0),
    }
}

fn compare_nodes_desc(nodes: &[PhoneNodeSpec], a: usize, b: usize) -> std::cmp::Ordering {
    match (nodes.get(a), nodes.get(b)) {
        (Some(na), Some(nb)) => nb
            .usable_ram_bytes
            .cmp(&na.usable_ram_bytes)
            .then_with(|| effective_ssbo_sort_key(nb).cmp(&effective_ssbo_sort_key(na)))
            .then_with(|| nb.mem_bw_gbps.total_cmp(&na.mem_bw_gbps))
            .then_with(|| a.cmp(&b)),
        _ => a.cmp(&b),
    }
}

/// Solves an exact layer-range partition across `1..=64` heterogeneous phones.
///
/// # Errors
/// Returns [`ClusterPlanError`] on invalid inputs, missing head/PLE capacity, or insufficient RAM.
pub fn solve_multi_phone_cluster_plan(
    profile: &ModelShardingProfile,
    raw_nodes: &[PhoneNodeSpec],
    opts: &ClusterPlanOptions,
) -> Result<MultiPhoneClusterPlan, ClusterPlanError> {
    validate_plan_inputs(profile, raw_nodes, opts)?;

    let (eff_nodes, excluded_indices, mut advisories) =
        apply_crash_and_browser_caps(profile, raw_nodes, opts);
    let nodes = eff_nodes.as_slice();

    let num_layers = profile.layers.len();
    let head_fixed_weights = profile
        .embed_weight_bytes
        .saturating_add(profile.head_weight_bytes);
    let head_min_bytes = head_fixed_weights.saturating_add(opts.runtime_overhead_bytes_per_node);

    let head_orig_idx = select_head_node(nodes, opts.head_mode, head_min_bytes)?;
    let head_node = nodes
        .get(head_orig_idx)
        .ok_or_else(|| ClusterPlanError::InvalidInput {
            reason: "selected head node index out of bounds".to_owned(),
        })?;

    let mut worker_indices: Vec<usize> = (0..nodes.len())
        .filter(|&idx| idx != head_orig_idx && !excluded_indices.contains(&idx))
        .collect();
    if opts.head_mode == HeadRoleMode::CoordinatorOnly && worker_indices.is_empty() {
        return Err(ClusterPlanError::InvalidInput {
            reason: "CoordinatorOnly head mode requires at least 2 eligible nodes (1 head + >= 1 worker)"
                .to_owned(),
        });
    }
    if opts.sort_nodes_by_ram {
        worker_indices.sort_by(|&a, &b| compare_nodes_desc(nodes, a, b));
    }

    let build_stage_order = |workers: &[usize]| -> Vec<usize> {
        let mut order = Vec::with_capacity(workers.len() + 1);
        if opts.head_mode == HeadRoleMode::Hybrid {
            order.push(head_orig_idx);
        }
        order.extend_from_slice(workers);
        order
    };

    let psum = LayerPrefixSums::build(profile, opts);
    let mut stage_node_indices = build_stage_order(&worker_indices);

    let head_active_read = if profile.tie_word_embeddings {
        profile
            .embed_weight_bytes
            .saturating_add(profile.head_weight_bytes)
    } else {
        profile.head_weight_bytes
    };

    // When `minimize_hops` is active on an unsorted heterogeneous fleet, rank workers highest-RAM
    // / widest-SSBO / fastest first whenever a strict subset `K < N` can host the full model.
    let full_constraints = DpConstraints {
        enforce_disk: true,
        enforce_binding: true,
    };
    if opts.minimize_hops && opts.assign_spare_nodes_as_standbys && !opts.sort_nodes_by_ram {
        let mut sorted_workers = worker_indices.clone();
        sorted_workers.sort_by(|&a, &b| compare_nodes_desc(nodes, a, b));
        let sorted_stages = build_stage_order(&sorted_workers);
        if let Some(sorted_ranges) = solve_stage_ranges_dp(
            profile,
            nodes,
            &sorted_stages,
            &psum,
            opts,
            HeadStageBudget {
                fixed_weights: head_fixed_weights,
                active_read: head_active_read,
            },
            full_constraints,
        ) && sorted_ranges.len() < sorted_stages.len()
        {
            stage_node_indices = sorted_stages;
        }
    }

    let has_mtp = profile.mtp_layers > 0 && profile.mtp_bytes > 0;
    let head_weights_with_mtp = head_fixed_weights.saturating_add(profile.mtp_bytes);
    let coord_fits_mtp = head_weights_with_mtp.saturating_add(opts.runtime_overhead_bytes_per_node)
        <= head_node.usable_ram_bytes;

    let (stage_ranges, mtp_enabled_on_head, effective_head_weights) = solve_with_mtp_and_ple(
        &MtpSolveContext {
            profile,
            nodes,
            stage_node_indices: &stage_node_indices,
            psum: &psum,
            opts,
            head_fixed_weights,
            head_active_read,
            head_weights_with_mtp,
            has_mtp,
            coord_fits_mtp,
        },
        &mut advisories,
    )?;

    let assignments = AssignmentBuilder {
        profile,
        nodes,
        raw_nodes,
        excluded_indices: &excluded_indices,
        opts,
        psum: &psum,
        head_orig_idx,
        head_fixed_weights: effective_head_weights,
        head_active_read,
        mtp_enabled_on_head,
        stage_node_indices: &stage_node_indices,
        stage_ranges: &stage_ranges,
    }
    .build();
    let perf = compute_perf_estimate(
        profile,
        nodes,
        head_node,
        &assignments,
        opts,
        mtp_enabled_on_head,
    );
    advisories.extend(build_mobile_storage_buffer_advisories(&assignments));
    if has_mtp && !mtp_enabled_on_head {
        let mtp_gib = u64_to_f64(profile.mtp_bytes) / GIB_F64;
        let speedup = if profile.mtp_layers >= 2 {
            NATIVE_MTP_MULTI_LAYER_SPEEDUP_X
        } else {
            NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X
        };
        advisories.push(format!(
            "native MTP head ({mtp_gib:.2} GiB across {} layer(s)) omitted on '{}' due to tight RAM headroom; pass `--mtp-draft-tokens 0` or add head RAM to unlock {speedup:.1}x native MTP speedup",
            profile.mtp_layers, head_node.name
        ));
    }

    Ok(MultiPhoneClusterPlan {
        model_name: profile.model_name.clone(),
        architecture: profile.architecture.clone(),
        num_layers,
        bits_per_weight: profile.bits_per_weight,
        ple_layers: profile.ple_layers.clone(),
        options: opts.clone(),
        head_node_name: head_node.name.clone(),
        mtp_enabled_on_head,
        assignments,
        perf,
        advisories,
    })
}

pub(super) fn select_head_node(
    nodes: &[PhoneNodeSpec],
    head_mode: HeadRoleMode,
    head_min_bytes: u64,
) -> Result<usize, ClusterPlanError> {
    let mut max_candidate = 0_u64;
    let mut has_candidate = false;
    let mut eligible: Vec<usize> = Vec::new();
    for (idx, node) in nodes.iter().enumerate() {
        if node.is_head_candidate && !node.is_excluded_by_load_crashes() {
            has_candidate = true;
            let eff_ram = node.effective_usable_ram_bytes();
            max_candidate = max_candidate.max(eff_ram);
            if eff_ram >= head_min_bytes {
                eligible.push(idx);
            }
        }
    }
    if !has_candidate {
        return Err(ClusterPlanError::InvalidInput {
            reason: "at least one non-excluded phone node must have is_head_candidate = true"
                .to_owned(),
        });
    }
    let req_gib = u64_to_f64(head_min_bytes) / GIB_F64;
    let max_cand_gib = u64_to_f64(max_candidate) / GIB_F64;
    if eligible.is_empty() {
        return Err(ClusterPlanError::HeadCapacityExceeded {
            required_gib: req_gib,
            max_candidate_gib: max_cand_gib,
        });
    }
    match head_mode {
        HeadRoleMode::Hybrid => eligible
            .into_iter()
            .min_by(|&a, &b| compare_nodes_desc(nodes, a, b))
            .ok_or(ClusterPlanError::HeadCapacityExceeded {
                required_gib: req_gib,
                max_candidate_gib: max_cand_gib,
            }),
        HeadRoleMode::CoordinatorOnly => eligible
            .into_iter()
            .min_by(|&a, &b| match (nodes.get(a), nodes.get(b)) {
                (Some(na), Some(nb)) => na
                    .usable_ram_bytes
                    .cmp(&nb.usable_ram_bytes)
                    .then_with(|| a.cmp(&b)),
                _ => a.cmp(&b),
            })
            .ok_or(ClusterPlanError::HeadCapacityExceeded {
                required_gib: req_gib,
                max_candidate_gib: max_cand_gib,
            }),
    }
}
