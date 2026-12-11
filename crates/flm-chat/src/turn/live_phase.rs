//! Live inference and transport execution phases streamed from the Rust engine.

use flm_config::ModelRuntimeFamily;
use serde::{Deserialize, Serialize};

use crate::remote_transport::RemoteConnectionState;

/// Live inference and transport execution phase streamed from the Rust engine.
///
/// Spans all three runtime families (`LocalWeights`, `OsSystem`, `CloudApi`) to surface
/// exact underneath execution states, server backoff/retry loops, and local compute stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "phase_kind", rename_all = "snake_case")]
pub enum LiveInferencePhase {
    /// Mounting or initializing GPU compute device and local safetensors weights.
    MountingWeights {
        /// Active local model identifier.
        model_id: String,
        /// Current mount stage label.
        stage: String,
        /// Completed stage units or bytes.
        done_units: u64,
        /// Total expected units or bytes.
        total_units: u64,
    },
    /// Warming up compute pipelines and compiling initial kernels (`L153.E.1`).
    WarmingUp {
        /// Current warm-up stage label.
        stage: String,
        /// Completed pipeline compiles.
        done_units: u32,
        /// Total expected pipelines.
        total_units: u32,
    },
    /// Tokenizing prompt text and multimodal attachments.
    TokenizingPrompt {
        /// Number of prompt tokens encoded.
        token_count: u32,
    },
    /// Restoring prefix from prefix cache radix trie (`L153.E.1`).
    RestoringPrefix {
        /// Number of tokens reused from cache.
        reused: u32,
    },
    /// Checking radix prefix cache and prefilling KV state.
    PrefillingKvCache {
        /// Tokens processed so far.
        processed_tokens: u32,
        /// Total prompt tokens to prefill.
        total_tokens: u32,
        /// Radix KV cache hit ratio (`0.0..=1.0`).
        kv_cache_hit_rate: f32,
    },
    /// Routing MoE top-k experts and executing synchronous repair I/O if needed.
    RoutingMoeExperts {
        /// Active layer index (`0..total_layers`).
        layer: u32,
        /// Total decoder layers in model.
        total_layers: u32,
        /// Number of non-resident experts loaded from disk/OPFS on this step.
        repair_io_loads: u32,
    },
    /// Autoregressively decoding output tokens.
    DecodingTokens {
        /// Tokens generated so far in this turn.
        generated_tokens: u32,
        /// Instantaneous decode speed in tokens per second.
        tokens_per_sec: f32,
    },
    /// Summarizing and compacting older conversation turns in the context window.
    CompactingContext {
        /// Token count before compaction.
        before_tokens: u32,
        /// Target token budget after compaction.
        target_tokens: u32,
    },
    /// Executing 0-byte app RAM pre-agent triage and tier routing on the OS system NPU.
    PreAgentTriage {
        /// Router model identifier (e.g. `"os/apple-foundation-models"`).
        router_model_id: String,
        /// OS provider label (e.g. `"Apple FoundationModels (Apple Intelligence ANE)"`).
        provider_label: String,
    },
    /// Dispatching prompt and streaming tokens on an OS-provided system NPU session (`0 B` app RAM).
    OsNpuInferring {
        /// Canonical OS system model identifier (e.g. `"os/apple-foundation-models"`).
        model_id: String,
        /// OS provider label (e.g. `"Apple FoundationModels (Apple Intelligence ANE)"`).
        provider_label: String,
        /// Native OS system model identifier (e.g. `"com.apple.foundationmodels.system"`).
        system_model_id: String,
    },
    /// Establishing initial HTTP/SSE connection to a remote or cloud server (`CloudApi` / `flm-serve`).
    ConnectingToServer {
        /// Target endpoint URL.
        endpoint: String,
        /// Target remote model identifier.
        model_id: String,
    },
    /// Remote server unavailable or SSE stream stalled; currently waiting in an exponential backoff retry loop.
    ServerBackoffRetry {
        /// Target endpoint URL.
        endpoint: String,
        /// Target remote model identifier.
        model_id: String,
        /// Current retry attempt (`1..=max_attempts`).
        attempt: u32,
        /// Configured maximum retry attempts.
        max_attempts: u32,
        /// Planned wait duration before next retry attempt in milliseconds.
        next_retry_in_ms: u64,
        /// Total wall-clock time elapsed in the retry loop in milliseconds.
        elapsed_ms: u64,
        /// Configured hard retry deadline in milliseconds.
        max_retry_duration_ms: u64,
        /// Concrete diagnostic reason (e.g. `"HTTP 503 Service Unavailable"`).
        reason: String,
    },
    /// Remote server returned `HTTP 429` rate limit; waiting out `Retry-After` window.
    ServerRateLimited {
        /// Target endpoint URL.
        endpoint: String,
        /// Target remote model identifier.
        model_id: String,
        /// Parsed `Retry-After` delay in milliseconds.
        retry_after_ms: u64,
        /// Current retry attempt.
        attempt: u32,
        /// Configured maximum retry attempts.
        max_attempts: u32,
    },
    /// Remote server quota or reachability exhausted; automatically failing over to an on-device model.
    ServerFailoverToLocal {
        /// Primary remote model identifier that failed.
        from_model_id: String,
        /// Fallback on-device model identifier receiving the turn.
        to_model_id: String,
        /// Reason the remote server triggered local failover.
        reason: String,
    },
    /// Remote endpoint unreachable after exhausting retry deadline or attempts.
    ServerUnreachable {
        /// Target endpoint URL.
        endpoint: String,
        /// Concrete diagnostic failure reason.
        reason: String,
    },
    /// Invoking an `#[llm_tool]` tool execution.
    ExecutingTool {
        /// Name of the invoked tool.
        tool_name: String,
        /// Target path, URL, or query summary.
        target: String,
    },
    /// Spawning an asynchronous subagent run.
    SpawningSubagent {
        /// Subagent run identifier.
        run_id: String,
        /// Subagent role title.
        role: String,
        /// Bound model identifier (e.g. `"edge0-8b"`).
        model_id: String,
    },
    /// Waiting for an active subagent or background task wakeup.
    AwaitingSubagent {
        /// Subagent run identifier.
        run_id: String,
        /// Subagent role title.
        role: String,
    },
}

impl LiveInferencePhase {
    /// Alias for [`Self::phase_kind_str`].
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        self.phase_kind_str()
    }

    /// Returns the canonical `snake_case` discriminator for this phase variant.
    #[must_use]
    pub const fn phase_kind_str(&self) -> &'static str {
        match self {
            Self::MountingWeights { .. } => "mounting_weights",
            Self::WarmingUp { .. } => "warming_up",
            Self::TokenizingPrompt { .. } => "tokenizing_prompt",
            Self::RestoringPrefix { .. } => "restoring_prefix",
            Self::PrefillingKvCache { .. } => "prefilling_kv_cache",
            Self::RoutingMoeExperts { .. } => "routing_moe_experts",
            Self::DecodingTokens { .. } => "decoding_tokens",
            Self::CompactingContext { .. } => "compacting_context",
            Self::PreAgentTriage { .. } => "pre_agent_triage",
            Self::OsNpuInferring { .. } => "os_npu_inferring",
            Self::ConnectingToServer { .. } => "connecting_to_server",
            Self::ServerBackoffRetry { .. } => "server_backoff_retry",
            Self::ServerRateLimited { .. } => "server_rate_limited",
            Self::ServerFailoverToLocal { .. } => "server_failover_to_local",
            Self::ServerUnreachable { .. } => "server_unreachable",
            Self::ExecutingTool { .. } => "executing_tool",
            Self::SpawningSubagent { .. } => "spawning_subagent",
            Self::AwaitingSubagent { .. } => "awaiting_subagent",
        }
    }

    /// Returns `true` when this phase represents a server backoff, rate-limit wait, failover, or offline state.
    #[must_use]
    pub const fn is_degraded_or_retrying(&self) -> bool {
        matches!(
            self,
            Self::ServerBackoffRetry { .. }
                | Self::ServerRateLimited { .. }
                | Self::ServerFailoverToLocal { .. }
                | Self::ServerUnreachable { .. }
        )
    }

    /// Returns `(attempt, max_attempts, next_retry_in_ms)` when the phase is in a retry/backoff or rate-limit loop.
    #[must_use]
    pub const fn retry_metadata(&self) -> Option<(u32, u32, u64)> {
        match self {
            Self::ServerBackoffRetry {
                attempt,
                max_attempts,
                next_retry_in_ms,
                ..
            } => Some((*attempt, *max_attempts, *next_retry_in_ms)),
            Self::ServerRateLimited {
                attempt,
                max_attempts,
                retry_after_ms,
                ..
            } => Some((*attempt, *max_attempts, *retry_after_ms)),
            _ => None,
        }
    }

    /// Returns a compact badge label suitable for UI chips and CLI brackets.
    #[must_use]
    pub fn badge_label(&self) -> String {
        match self {
            Self::MountingWeights { .. } => "Mounting Weights".to_owned(),
            Self::WarmingUp { .. } => "Warming Up".to_owned(),
            Self::TokenizingPrompt { .. } => "Tokenizing".to_owned(),
            Self::RestoringPrefix { reused } => format!("Cache Hit ({reused})"),
            Self::PrefillingKvCache {
                processed_tokens,
                total_tokens,
                ..
            } => {
                if *total_tokens > 0 {
                    let pct =
                        (u64::from(*processed_tokens) * 100).div_euclid(u64::from(*total_tokens));
                    format!("KV Prefill {pct}%")
                } else {
                    "KV Prefill".to_owned()
                }
            }
            Self::RoutingMoeExperts {
                layer,
                total_layers,
                ..
            } => format!("MoE {}/{total_layers}", layer.saturating_add(1)),
            Self::DecodingTokens { tokens_per_sec, .. } => {
                if *tokens_per_sec > 0.0 {
                    format!("Decoding {tokens_per_sec:.1} tok/s")
                } else {
                    "Decoding".to_owned()
                }
            }
            Self::CompactingContext { .. } => "Compacting".to_owned(),
            Self::PreAgentTriage { .. } => "Pre-Agent NPU".to_owned(),
            Self::OsNpuInferring { .. } => "OS System NPU".to_owned(),
            Self::ConnectingToServer { .. } => "Connecting".to_owned(),
            Self::ServerBackoffRetry {
                attempt,
                max_attempts,
                ..
            } => format!("Retry {attempt}/{max_attempts}"),
            Self::ServerRateLimited {
                attempt,
                max_attempts,
                ..
            } => format!("Rate Limited {attempt}/{max_attempts}"),
            Self::ServerFailoverToLocal { .. } => "Local Failover".to_owned(),
            Self::ServerUnreachable { .. } => "Server Offline".to_owned(),
            Self::ExecutingTool { tool_name, .. } => format!("Tool: {tool_name}"),
            Self::SpawningSubagent { .. } => "Spawning Agent".to_owned(),
            Self::AwaitingSubagent { .. } => "Awaiting Agent".to_owned(),
        }
    }

    /// Formats a human-readable live status string shared between Flutter UI and `flm-cli`.
    #[must_use]
    pub fn format_status_line(&self) -> String {
        match self {
            Self::MountingWeights {
                model_id,
                stage,
                done_units,
                total_units,
            } => {
                if *total_units > 0 {
                    format!("Mounting {model_id}: {stage} ({done_units}/{total_units})...")
                } else {
                    format!("Mounting {model_id}: {stage}...")
                }
            }
            Self::WarmingUp {
                stage,
                done_units,
                total_units,
            } => {
                if *total_units > 0 {
                    format!("Warming up: {stage} ({done_units}/{total_units})...")
                } else {
                    format!("Warming up: {stage}...")
                }
            }
            Self::TokenizingPrompt { token_count } => {
                format!("Tokenizing prompt ({token_count} tokens)...")
            }
            Self::RestoringPrefix { reused } => {
                format!("Restoring prefix ({reused} tokens reused from cache)...")
            }
            Self::PrefillingKvCache {
                processed_tokens,
                total_tokens,
                kv_cache_hit_rate,
            } => {
                let hit_pct = kv_cache_hit_rate * 100.0;
                if hit_pct >= 0.5 {
                    format!("{processed_tokens}/{total_tokens} tokens · {hit_pct:.0}% cache hit")
                } else if *total_tokens > 0 {
                    format!("{processed_tokens}/{total_tokens} tokens")
                } else {
                    "Preparing context...".to_owned()
                }
            }
            Self::RoutingMoeExperts {
                layer,
                total_layers,
                repair_io_loads,
            } => {
                if *repair_io_loads > 0 {
                    format!(
                        "Routing MoE layer {}/{total_layers} ({repair_io_loads} expert slot repair I/O)...",
                        layer + 1
                    )
                } else {
                    format!(
                        "Routing MoE layer {}/{total_layers} (100% resident hit)...",
                        layer + 1
                    )
                }
            }
            Self::DecodingTokens {
                generated_tokens,
                tokens_per_sec,
            } => {
                format!("Decoding token #{generated_tokens} ({tokens_per_sec:.1} tok/s)...")
            }
            Self::CompactingContext {
                before_tokens,
                target_tokens,
            } => {
                format!("Compacting context window ({before_tokens} -> {target_tokens} tokens)...")
            }
            Self::PreAgentTriage {
                router_model_id,
                provider_label,
            } => {
                format!("Triage routing on {provider_label} ({router_model_id} · 0 B app RAM)...")
            }
            Self::OsNpuInferring {
                provider_label,
                system_model_id,
                ..
            } => {
                format!("Running on {provider_label} ({system_model_id} · 0 B app RAM)...")
            }
            Self::ConnectingToServer { endpoint, model_id } => {
                format!("Connecting to {model_id} ({endpoint})...")
            }
            Self::ServerBackoffRetry {
                attempt,
                max_attempts,
                next_retry_in_ms,
                reason,
                ..
            } => {
                format!(
                    "Server unavailable ({reason}) — retry {attempt}/{max_attempts} in {next_retry_in_ms}ms..."
                )
            }
            Self::ServerRateLimited {
                retry_after_ms,
                attempt,
                max_attempts,
                ..
            } => {
                format!(
                    "Server rate-limited (HTTP 429) — retry {attempt}/{max_attempts} after {retry_after_ms}ms..."
                )
            }
            Self::ServerFailoverToLocal {
                from_model_id,
                to_model_id,
                reason,
            } => {
                format!(
                    "Remote {from_model_id} unavailable ({reason}) — failing over to local {to_model_id}..."
                )
            }
            Self::ServerUnreachable { endpoint, reason } => {
                format!("Server unreachable at {endpoint}: {reason}")
            }
            Self::ExecutingTool { tool_name, target } => {
                format!("Executing tool `{tool_name}` ({target})...")
            }
            Self::SpawningSubagent { role, model_id, .. } => {
                format!("Spawning subagent '{role}' on {model_id}...")
            }
            Self::AwaitingSubagent { role, .. } => {
                format!("Awaiting subagent '{role}' report...")
            }
        }
    }

    /// Formats an optional secondary detail line (e.g. elapsed retry deadline, endpoint URL, or RAM footprint).
    #[must_use]
    pub fn format_detail_line(&self) -> Option<String> {
        match self {
            Self::ServerBackoffRetry {
                endpoint,
                elapsed_ms,
                max_retry_duration_ms,
                next_retry_in_ms,
                ..
            } => {
                let to_s = |ms: u64| match u32::try_from(ms) {
                    Ok(v) => f64::from(v) / 1000.0,
                    Err(_overflow) => f64::from(u32::MAX) / 1000.0,
                };
                let elapsed_s = to_s(*elapsed_ms);
                let max_s = to_s(*max_retry_duration_ms);
                let next_s = to_s(*next_retry_in_ms);
                Some(format!(
                    "Backoff {next_s:.1}s · Elapsed {elapsed_s:.1}s / {max_s:.0}s · {endpoint}"
                ))
            }
            Self::ServerRateLimited {
                endpoint,
                retry_after_ms,
                ..
            } => {
                let wait_s = match u32::try_from(*retry_after_ms) {
                    Ok(v) => f64::from(v) / 1000.0,
                    Err(_overflow) => f64::from(u32::MAX) / 1000.0,
                };
                Some(format!("Retry-After {wait_s:.1}s · {endpoint}"))
            }
            Self::ServerFailoverToLocal {
                from_model_id,
                to_model_id,
                ..
            } => Some(format!("Failover {from_model_id} -> {to_model_id}")),
            Self::OsNpuInferring {
                system_model_id, ..
            } => Some(format!("OS System NPU · {system_model_id} · 0 B app RAM")),
            Self::PreAgentTriage {
                router_model_id, ..
            } => Some(format!(
                "Pre-Agent Router · {router_model_id} · 0 B app RAM"
            )),
            _ => None,
        }
    }

    /// Maps a [`RemoteConnectionState`] transition into a [`LiveInferencePhase`].
    #[must_use]
    pub fn from_remote_connection_state(
        state: &RemoteConnectionState,
        endpoint: &str,
        model_id: &str,
        reason_override: Option<&str>,
    ) -> Option<Self> {
        match state {
            RemoteConnectionState::Connected => None,
            RemoteConnectionState::Connecting => Some(Self::ConnectingToServer {
                endpoint: endpoint.to_owned(),
                model_id: model_id.to_owned(),
            }),
            RemoteConnectionState::Reconnecting {
                attempt,
                max_attempts,
                next_retry_in_ms,
                elapsed_ms,
                max_retry_duration_ms,
            } => Some(Self::ServerBackoffRetry {
                endpoint: endpoint.to_owned(),
                model_id: model_id.to_owned(),
                attempt: *attempt,
                max_attempts: *max_attempts,
                next_retry_in_ms: *next_retry_in_ms,
                elapsed_ms: *elapsed_ms,
                max_retry_duration_ms: *max_retry_duration_ms,
                reason: reason_override
                    .filter(|s| !s.is_empty())
                    .unwrap_or("transient server / stream interruption")
                    .to_owned(),
            }),
            RemoteConnectionState::RateLimited {
                retry_after_ms,
                attempt,
            } => Some(Self::ServerRateLimited {
                endpoint: endpoint.to_owned(),
                model_id: model_id.to_owned(),
                retry_after_ms: retry_after_ms.unwrap_or(1_000),
                attempt: *attempt,
                max_attempts: crate::remote_transport::DEFAULT_RETRY_MAX_ATTEMPTS,
            }),
            RemoteConnectionState::FellBackToLocal { reason } => {
                Some(Self::ServerFailoverToLocal {
                    from_model_id: model_id.to_owned(),
                    to_model_id: "local_failover".to_owned(),
                    reason: reason.clone(),
                })
            }
            RemoteConnectionState::QuotaExhausted { reason }
            | RemoteConnectionState::Offline { reason } => Some(Self::ServerUnreachable {
                endpoint: endpoint.to_owned(),
                reason: reason.clone(),
            }),
            RemoteConnectionState::DegradedMobileLink { reason } => {
                Some(Self::ServerBackoffRetry {
                    endpoint: endpoint.to_owned(),
                    model_id: model_id.to_owned(),
                    attempt: 1,
                    max_attempts: crate::remote_transport::DEFAULT_RETRY_MAX_ATTEMPTS,
                    next_retry_in_ms: 500,
                    elapsed_ms: 0,
                    max_retry_duration_ms: crate::remote_transport::DEFAULT_RETRY_MAX_DURATION_MS,
                    reason: reason.clone(),
                })
            }
        }
    }
}

/// Unified snapshot of the active runtime execution phase emitted via `ChatEvent::LivePhaseChanged`.
///
/// Every human-readable badge (`family_badge_label`, `composite_badge_label`), status line (`status_line`),
/// secondary detail line (`detail`), and CLI warning/progress line (`cli_line`) is computed in Rust so
/// `flm-cli` and Flutter UI render a single source of truth without duplicating formatting logic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LivePhaseSnapshot {
    /// Active model identifier (e.g. `"edge0-8b"`, `"os/apple-foundation-models"`, `"cloud/gemini-2.5-flash"`).
    pub model_id: String,
    /// Runtime execution family (`OsSystem`, `LocalWeights`, `CloudApi`).
    pub runtime_family: ModelRuntimeFamily,
    /// Human-readable runtime family badge (`"On-Device OS (ANE/NPU)"`, `"Local Weights"`, `"Cloud API"`).
    pub family_badge_label: String,
    /// Active inference or transport phase.
    pub phase: LiveInferencePhase,
    /// Machine-readable phase kind discriminator (`phase.phase_kind_str()`).
    pub phase_kind: String,
    /// Compact phase badge label (e.g. `"KV Prefill 50%"`, `"Retry 2/6"`, `"OS System NPU"`).
    pub badge_label: String,
    /// Combined family + phase badge label (e.g. `"Cloud API · Retry 2/6"`, `"On-Device OS (ANE/NPU) · Apple FoundationModels (ANE)"`).
    pub composite_badge_label: String,
    /// Primary human-readable status line.
    pub status_line: String,
    /// Optional secondary detail line.
    pub detail: Option<String>,
    /// Complete Rust-formatted CLI line (`"⚠ [cloud_api · Retry 2/6] ..."` when degraded/retrying, or `"[local_weights · ...] ..."`).
    pub cli_line: String,
    /// True when the phase indicates server backoff/retry, rate-limiting, failover, or unreachable endpoint.
    pub is_degraded_or_retrying: bool,
    /// Current retry attempt number (`1..=max_attempts`), if in a retry or rate-limit phase.
    pub attempt: Option<u32>,
    /// Maximum retry attempts allowed by policy, if in a retry or rate-limit phase.
    pub max_attempts: Option<u32>,
    /// Milliseconds until the next retry attempt, if in a retry or rate-limit phase.
    pub next_retry_in_ms: Option<u64>,
    /// Elapsed milliseconds spent in the current retry budget, if applicable.
    pub elapsed_ms: Option<u64>,
    /// Maximum retry window duration in milliseconds, if applicable.
    pub max_retry_duration_ms: Option<u64>,
}

impl LivePhaseSnapshot {
    /// Constructs a [`LivePhaseSnapshot`] from a model ID and [`LiveInferencePhase`], inferring [`ModelRuntimeFamily`] from `model_id` (`CloudApi` if server phase).
    #[must_use]
    pub fn from_phase(model_id: impl Into<String>, phase: LiveInferencePhase) -> Self {
        let model_id = model_id.into();
        let family = match &phase {
            LiveInferencePhase::ConnectingToServer { .. }
            | LiveInferencePhase::ServerBackoffRetry { .. }
            | LiveInferencePhase::ServerRateLimited { .. }
            | LiveInferencePhase::ServerFailoverToLocal { .. }
            | LiveInferencePhase::ServerUnreachable { .. } => ModelRuntimeFamily::CloudApi,
            LiveInferencePhase::OsNpuInferring { .. }
            | LiveInferencePhase::PreAgentTriage { .. } => ModelRuntimeFamily::OsSystem,
            _ => ModelRuntimeFamily::from_model_id(&model_id),
        };
        Self::from_phase_with_family(model_id, family, phase)
    }

    /// Constructs a [`LivePhaseSnapshot`] from a model ID, explicit [`ModelRuntimeFamily`], and [`LiveInferencePhase`].
    #[must_use]
    pub fn from_phase_with_family(
        model_id: impl Into<String>,
        runtime_family: ModelRuntimeFamily,
        phase: LiveInferencePhase,
    ) -> Self {
        let family_badge_label = runtime_family.display_badge().to_owned();
        let phase_kind = phase.phase_kind_str().to_owned();
        let badge_label = phase.badge_label();
        let composite_badge_label = if badge_label.is_empty() {
            family_badge_label.clone()
        } else {
            format!("{family_badge_label} · {badge_label}")
        };
        let status_line = phase.format_status_line();
        let detail = phase.format_detail_line();
        let is_degraded_or_retrying = phase.is_degraded_or_retrying();
        let (attempt, max_attempts, next_retry_in_ms) = match phase.retry_metadata() {
            Some((a, m, n)) => (Some(a), Some(m), Some(n)),
            None => (None, None, None),
        };
        let (elapsed_ms, max_retry_duration_ms) = match &phase {
            LiveInferencePhase::ServerBackoffRetry {
                elapsed_ms,
                max_retry_duration_ms,
                ..
            } => (Some(*elapsed_ms), Some(*max_retry_duration_ms)),
            _ => (None, None),
        };
        let prefix = if is_degraded_or_retrying { "⚠ " } else { "" };
        let cli_line = if let Some(ref det) = detail {
            format!("{prefix}[{composite_badge_label}] {status_line} ({det})")
        } else {
            format!("{prefix}[{composite_badge_label}] {status_line}")
        };

        Self {
            model_id: model_id.into(),
            runtime_family,
            family_badge_label,
            phase,
            phase_kind,
            badge_label,
            composite_badge_label,
            status_line,
            detail,
            cli_line,
            is_degraded_or_retrying,
            attempt,
            max_attempts,
            next_retry_in_ms,
            elapsed_ms,
            max_retry_duration_ms,
        }
    }

    /// Returns the canonical Rust-computed CLI status/warning line (`⚠ [cloud_api · Retry 2/6] ...` or `[os_system · ...] ...`).
    #[must_use]
    pub fn format_cli_line(&self) -> String {
        self.cli_line.clone()
    }
}
