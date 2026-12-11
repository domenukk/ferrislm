//! Prometheus metric names, descriptions, and type descriptors (`L145.B.1`).
//!
//! Enforces `docs/design/llama_cpp_parity_ecosystem.md` §7.2: strongly-typed [`MetricName`]
//! enum carrying Prometheus [`MetricType`], help text, canonical `flm_*` name, and optional
//! `llamacpp:*` counterpart.

#![forbid(unsafe_code)]

use std::fmt;

/// Prometheus exposition metric type (`L145.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricType {
    /// Instantaneous value that can go up and down (`gauge`).
    Gauge,
    /// Monotonically non-decreasing cumulative counter (`counter`).
    Counter,
    /// Bucketed latency or batch-size distribution (`histogram`).
    Histogram,
}

impl MetricType {
    /// Return the canonical Prometheus `# TYPE` keyword.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gauge => "gauge",
            Self::Counter => "counter",
            Self::Histogram => "histogram",
        }
    }
}

impl fmt::Display for MetricType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Speculative decoding drafter kind label (`drafter="<kind>"`, `L145.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrafterKind {
    /// Multi-Token Prediction head (`mtp`).
    Mtp,
    /// Companion draft model (`draft_model`).
    DraftModel,
    /// N-gram lookup drafter (`ngram`).
    Ngram,
}

impl DrafterKind {
    /// Exhaustive list of supported drafter kinds in deterministic exposition order.
    pub const ALL: &'static [Self] = &[Self::Mtp, Self::DraftModel, Self::Ngram];

    /// Return the Prometheus `drafter` label value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::DraftModel => "draft_model",
            Self::Ngram => "ngram",
        }
    }
}

impl fmt::Display for DrafterKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical Prometheus metric descriptor for `flm-serve` (`L145.B.1`).
///
/// Every variant carries:
/// - [`MetricName::flm_name`]: the canonical `flm_*` series identifier.
/// - [`MetricName::metric_type`]: the Prometheus [`MetricType`] (`gauge`, `counter`, `histogram`).
/// - [`MetricName::help`]: the `# HELP` description string.
/// - [`MetricName::llamacpp_name`]: the optional upstream `llamacpp:*` counterpart emitted when
///   `[serve.metrics] llamacpp_names = true` (`docs/design/llama_cpp_parity_ecosystem.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricName {
    /// Server liveness indicator (`flm_up`).
    Up,
    /// Requests currently being processed (`flm_active_requests` / `llamacpp:requests_processing`).
    ActiveRequests,
    /// Requests currently deferred waiting for a slot (`flm_requests_deferred` / `llamacpp:requests_deferred`).
    DeferredRequests,
    /// Active stateful conversation sessions (`flm_sessions_active`).
    SessionsActive,
    /// Admission queue depth (`flm_queue_depth`).
    QueueDepth,
    /// Total inference requests completed (`flm_requests_total`).
    RequestsTotal,
    /// Total completion tokens generated (`flm_tokens_generated_total` / `llamacpp:tokens_predicted_total`).
    TokensGeneratedTotal,
    /// Cumulative seconds spent in token generation (`flm_tokens_predicted_seconds_total` / `llamacpp:tokens_predicted_seconds_total`).
    TokensPredictedSecondsTotal,
    /// Average decode throughput in tokens/sec (`flm_predicted_tokens_seconds` / `llamacpp:predicted_tokens_seconds`).
    PredictedTokensPerSecond,
    /// Total prompt tokens evaluated (`flm_prompt_tokens_total` / `llamacpp:prompt_tokens_total`).
    PromptTokensTotal,
    /// Cumulative seconds spent in prompt evaluation (`flm_prompt_seconds_total` / `llamacpp:prompt_seconds_total`).
    PromptSecondsTotal,
    /// Average prompt evaluation throughput in tokens/sec (`flm_prompt_tokens_seconds` / `llamacpp:prompt_tokens_seconds`).
    PromptTokensPerSecond,
    /// Total prompt tokens satisfied from cache (`flm_prompt_tokens_cached_total` / `llamacpp:prompt_tokens_cached_total`).
    PromptTokensCachedTotal,
    /// Total prefix cache lookup hits (`flm_prefix_cache_hits_total`).
    PrefixCacheHitsTotal,
    /// Total prefix cache lookup misses (`flm_prefix_cache_misses_total`).
    PrefixCacheMissesTotal,
    /// Total prompt tokens skipped via prefix cache reuse (`flm_prefix_cache_reused_tokens_total`).
    PrefixCacheReusedTokensTotal,
    /// Total decode forward-pass calls (`flm_decode_calls_total` / `llamacpp:n_decode_total`).
    DecodeCallsTotal,
    /// Average busy sessions per decode call (`flm_busy_sessions_per_decode` / `llamacpp:n_busy_slots_per_decode`).
    BusySessionsPerDecode,
    /// High-water mark of context tokens processed (`flm_n_tokens_max` / `llamacpp:n_tokens_max`).
    MaxTokens,
    /// Speculative draft tokens proposed per drafter kind (`flm_spec_decode_draft_tokens_total` / `llamacpp:spec_decode_num_draft_tokens_total`).
    SpecDecodeDraftTokensTotal,
    /// Speculative draft tokens accepted per drafter kind (`flm_spec_decode_accepted_tokens_total` / `llamacpp:spec_decode_num_accepted_tokens_total`).
    SpecDecodeAcceptedTokensTotal,
    /// Speculative drafting rounds executed (`flm_spec_decode_drafts_total` / `llamacpp:spec_decode_num_drafts_total`).
    SpecDecodeDraftsTotal,
    /// Speculative draft tokens accepted per draft position (`flm_spec_decode_accepted_tokens_per_pos_total` / `llamacpp:spec_decode_num_accepted_tokens_per_pos_total`).
    SpecDecodeAcceptedTokensPerPosTotal,
    /// Current adaptive speculative decoding governor draft length (`flm_spec_decode_governor_draft_len`).
    SpecDecodeGovernorDraftLen,
    /// Histogram of multi-session decode batch sizes (`flm_decode_batch_size`).
    DecodeBatchSize,
    /// Histogram of time-to-first-token latency in seconds (`flm_time_to_first_token_seconds`).
    TimeToFirstTokenSeconds,
    /// Histogram of inter-token decode latency in seconds (`flm_inter_token_latency_seconds`).
    InterTokenLatencySeconds,
    /// Histogram of admission queue wait duration in seconds (`flm_queue_wait_seconds`).
    QueueWaitSeconds,
}

impl MetricName {
    /// Exhaustive slice of all canonical [`MetricName`] variants.
    pub const ALL: &'static [Self] = &[
        Self::Up,
        Self::ActiveRequests,
        Self::DeferredRequests,
        Self::SessionsActive,
        Self::QueueDepth,
        Self::RequestsTotal,
        Self::TokensGeneratedTotal,
        Self::TokensPredictedSecondsTotal,
        Self::PredictedTokensPerSecond,
        Self::PromptTokensTotal,
        Self::PromptSecondsTotal,
        Self::PromptTokensPerSecond,
        Self::PromptTokensCachedTotal,
        Self::PrefixCacheHitsTotal,
        Self::PrefixCacheMissesTotal,
        Self::PrefixCacheReusedTokensTotal,
        Self::DecodeCallsTotal,
        Self::BusySessionsPerDecode,
        Self::MaxTokens,
        Self::SpecDecodeDraftTokensTotal,
        Self::SpecDecodeAcceptedTokensTotal,
        Self::SpecDecodeDraftsTotal,
        Self::SpecDecodeAcceptedTokensPerPosTotal,
        Self::SpecDecodeGovernorDraftLen,
        Self::DecodeBatchSize,
        Self::TimeToFirstTokenSeconds,
        Self::InterTokenLatencySeconds,
        Self::QueueWaitSeconds,
    ];

    /// Return the canonical `flm_*` Prometheus metric name.
    #[must_use]
    pub const fn flm_name(self) -> &'static str {
        match self {
            Self::Up => "flm_up",
            Self::ActiveRequests => "flm_active_requests",
            Self::DeferredRequests => "flm_requests_deferred",
            Self::SessionsActive => "flm_sessions_active",
            Self::QueueDepth => "flm_queue_depth",
            Self::RequestsTotal => "flm_requests_total",
            Self::TokensGeneratedTotal => "flm_tokens_generated_total",
            Self::TokensPredictedSecondsTotal => "flm_tokens_predicted_seconds_total",
            Self::PredictedTokensPerSecond => "flm_predicted_tokens_seconds",
            Self::PromptTokensTotal => "flm_prompt_tokens_total",
            Self::PromptSecondsTotal => "flm_prompt_seconds_total",
            Self::PromptTokensPerSecond => "flm_prompt_tokens_seconds",
            Self::PromptTokensCachedTotal => "flm_prompt_tokens_cached_total",
            Self::PrefixCacheHitsTotal => "flm_prefix_cache_hits_total",
            Self::PrefixCacheMissesTotal => "flm_prefix_cache_misses_total",
            Self::PrefixCacheReusedTokensTotal => "flm_prefix_cache_reused_tokens_total",
            Self::DecodeCallsTotal => "flm_decode_calls_total",
            Self::BusySessionsPerDecode => "flm_busy_sessions_per_decode",
            Self::MaxTokens => "flm_n_tokens_max",
            Self::SpecDecodeDraftTokensTotal => "flm_spec_decode_draft_tokens_total",
            Self::SpecDecodeAcceptedTokensTotal => "flm_spec_decode_accepted_tokens_total",
            Self::SpecDecodeDraftsTotal => "flm_spec_decode_drafts_total",
            Self::SpecDecodeAcceptedTokensPerPosTotal => {
                "flm_spec_decode_accepted_tokens_per_pos_total"
            }
            Self::SpecDecodeGovernorDraftLen => "flm_spec_decode_governor_draft_len",
            Self::DecodeBatchSize => "flm_decode_batch_size",
            Self::TimeToFirstTokenSeconds => "flm_time_to_first_token_seconds",
            Self::InterTokenLatencySeconds => "flm_inter_token_latency_seconds",
            Self::QueueWaitSeconds => "flm_queue_wait_seconds",
        }
    }

    /// Return the Prometheus [`MetricType`] for this metric.
    #[must_use]
    pub const fn metric_type(self) -> MetricType {
        match self {
            Self::Up
            | Self::ActiveRequests
            | Self::DeferredRequests
            | Self::SessionsActive
            | Self::QueueDepth
            | Self::PredictedTokensPerSecond
            | Self::PromptTokensPerSecond
            | Self::BusySessionsPerDecode
            | Self::MaxTokens
            | Self::SpecDecodeGovernorDraftLen => MetricType::Gauge,
            Self::RequestsTotal
            | Self::TokensGeneratedTotal
            | Self::TokensPredictedSecondsTotal
            | Self::PromptTokensTotal
            | Self::PromptSecondsTotal
            | Self::PromptTokensCachedTotal
            | Self::PrefixCacheHitsTotal
            | Self::PrefixCacheMissesTotal
            | Self::PrefixCacheReusedTokensTotal
            | Self::DecodeCallsTotal
            | Self::SpecDecodeDraftTokensTotal
            | Self::SpecDecodeAcceptedTokensTotal
            | Self::SpecDecodeDraftsTotal
            | Self::SpecDecodeAcceptedTokensPerPosTotal => MetricType::Counter,
            Self::DecodeBatchSize
            | Self::TimeToFirstTokenSeconds
            | Self::InterTokenLatencySeconds
            | Self::QueueWaitSeconds => MetricType::Histogram,
        }
    }

    /// Return the `# HELP` description string for this metric.
    #[must_use]
    pub const fn help(self) -> &'static str {
        match self {
            Self::Up => {
                "Operational status of Flm serving runtime (1 = healthy, 0 = shutting down)"
            }
            Self::ActiveRequests => "Number of active inference requests currently in progress",
            Self::DeferredRequests => {
                "Number of requests currently deferred or waiting for a decode slot"
            }
            Self::SessionsActive => "Number of currently active conversation sessions in memory",
            Self::QueueDepth => "Number of requests currently queued waiting for an inference slot",
            Self::RequestsTotal => {
                "Total number of HTTP and WebSocket inference requests completed"
            }
            Self::TokensGeneratedTotal => "Total number of completion tokens generated",
            Self::TokensPredictedSecondsTotal => {
                "Cumulative wall-clock seconds spent in token generation (decode)"
            }
            Self::PredictedTokensPerSecond => "Average decode throughput in tokens per second",
            Self::PromptTokensTotal => concat!("", "Total number of prompt tokens evaluated"),
            Self::PromptSecondsTotal => {
                "Cumulative wall-clock seconds spent in prompt evaluation (prefill)"
            }
            Self::PromptTokensPerSecond => {
                "Average prompt evaluation throughput in tokens per second"
            }
            Self::PromptTokensCachedTotal => {
                "Total number of prompt tokens satisfied from the prefix or chunk cache"
            }
            Self::PrefixCacheHitsTotal => "Total number of prefix cache lookup hits",
            Self::PrefixCacheMissesTotal => "Total number of prefix cache lookup misses",
            Self::PrefixCacheReusedTokensTotal => {
                "Total prompt tokens skipped via prefix cache reuse"
            }
            Self::DecodeCallsTotal => "Total number of decode forward-pass invocations",
            Self::BusySessionsPerDecode => {
                "Average number of active sessions batched per decode call"
            }
            Self::MaxTokens => {
                "High-water mark of total context tokens processed in a single request"
            }
            Self::SpecDecodeDraftTokensTotal => {
                "Total number of speculative draft tokens proposed, labeled by drafter kind"
            }
            Self::SpecDecodeAcceptedTokensTotal => {
                "Total number of speculative draft tokens accepted, labeled by drafter kind"
            }
            Self::SpecDecodeDraftsTotal => "Total number of speculative drafting rounds executed",
            Self::SpecDecodeAcceptedTokensPerPosTotal => {
                "Total number of speculative draft tokens accepted at each draft position"
            }
            Self::SpecDecodeGovernorDraftLen => {
                "Current adaptive speculative decoding governor draft length K"
            }
            Self::DecodeBatchSize => "Histogram of observed multi-session decode batch sizes",
            Self::TimeToFirstTokenSeconds => {
                "Histogram of time-to-first-token (TTFT) latency in seconds"
            }
            Self::InterTokenLatencySeconds => {
                "Histogram of inter-token decode latency (ITL) in seconds"
            }
            Self::QueueWaitSeconds => {
                "Histogram of request admission queue wait duration in seconds"
            }
        }
    }

    /// Return the upstream `llamacpp:*` counterpart series name (`docs/design/llama_cpp_parity_ecosystem.md` §7.2), if any.
    #[must_use]
    pub const fn llamacpp_name(self) -> Option<&'static str> {
        match self {
            Self::PromptTokensTotal => Some("llamacpp:prompt_tokens_total"),
            Self::PromptSecondsTotal => Some("llamacpp:prompt_seconds_total"),
            Self::TokensGeneratedTotal => Some("llamacpp:tokens_predicted_total"),
            Self::TokensPredictedSecondsTotal => Some("llamacpp:tokens_predicted_seconds_total"),
            Self::PromptTokensPerSecond => Some("llamacpp:prompt_tokens_seconds"),
            Self::PredictedTokensPerSecond => Some("llamacpp:predicted_tokens_seconds"),
            Self::PromptTokensCachedTotal => Some("llamacpp:prompt_tokens_cached_total"),
            Self::ActiveRequests => Some("llamacpp:requests_processing"),
            Self::DeferredRequests => Some("llamacpp:requests_deferred"),
            Self::DecodeCallsTotal => Some("llamacpp:n_decode_total"),
            Self::BusySessionsPerDecode => Some("llamacpp:n_busy_slots_per_decode"),
            Self::MaxTokens => Some("llamacpp:n_tokens_max"),
            Self::SpecDecodeDraftTokensTotal => Some("llamacpp:spec_decode_num_draft_tokens_total"),
            Self::SpecDecodeAcceptedTokensTotal => {
                Some("llamacpp:spec_decode_num_accepted_tokens_total")
            }
            Self::SpecDecodeDraftsTotal => Some("llamacpp:spec_decode_num_drafts_total"),
            Self::SpecDecodeAcceptedTokensPerPosTotal => {
                Some("llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
            }
            Self::Up
            | Self::SessionsActive
            | Self::QueueDepth
            | Self::RequestsTotal
            | Self::PrefixCacheHitsTotal
            | Self::PrefixCacheMissesTotal
            | Self::PrefixCacheReusedTokensTotal
            | Self::SpecDecodeGovernorDraftLen
            | Self::DecodeBatchSize
            | Self::TimeToFirstTokenSeconds
            | Self::InterTokenLatencySeconds
            | Self::QueueWaitSeconds => None,
        }
    }

    /// Return all 16 upstream `llamacpp:*` series names defined across [`MetricName::ALL`].
    #[must_use]
    pub fn upstream_llamacpp_names() -> Vec<&'static str> {
        Self::ALL
            .iter()
            .filter_map(|metric| metric.llamacpp_name())
            .collect()
    }
}

impl fmt::Display for MetricName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.flm_name())
    }
}

/// Active requests gauge metric name.
pub const METRIC_ACTIVE_REQUESTS: &str = MetricName::ActiveRequests.flm_name();
/// Total requests counter metric name.
pub const METRIC_REQUESTS_TOTAL: &str = MetricName::RequestsTotal.flm_name();
/// Total tokens generated counter metric name.
pub const METRIC_TOKENS_GENERATED_TOTAL: &str = MetricName::TokensGeneratedTotal.flm_name();
/// Total prompt tokens processed counter metric name.
pub const METRIC_PROMPT_TOKENS_TOTAL: &str = MetricName::PromptTokensTotal.flm_name();
/// Server liveness indicator gauge metric name.
pub const METRIC_UP: &str = MetricName::Up.flm_name();
/// Active sessions gauge metric name.
pub const METRIC_SESSIONS_ACTIVE: &str = MetricName::SessionsActive.flm_name();
/// Queue depth gauge metric name.
pub const METRIC_QUEUE_DEPTH: &str = MetricName::QueueDepth.flm_name();
/// Total prefix cache prompt tokens reused metric name.
pub const METRIC_PREFIX_REUSED_TOKENS_TOTAL: &str =
    MetricName::PrefixCacheReusedTokensTotal.flm_name();
/// Total prefix cache hits metric name.
pub const METRIC_PREFIX_HITS_TOTAL: &str = MetricName::PrefixCacheHitsTotal.flm_name();
/// Total prefix cache misses metric name.
pub const METRIC_PREFIX_MISSES_TOTAL: &str = MetricName::PrefixCacheMissesTotal.flm_name();
/// Decode batch size histogram metric name (`L140.B.2`).
pub const METRIC_DECODE_BATCH_SIZE: &str = MetricName::DecodeBatchSize.flm_name();
/// Adaptive speculative decoding governor draft length gauge metric name (`L152.C.2`).
pub const METRIC_SPEC_DECODE_GOVERNOR_DRAFT_LEN: &str =
    MetricName::SpecDecodeGovernorDraftLen.flm_name();

/// Help text for active requests metric.
pub const METRIC_HELP_ACTIVE_REQUESTS: &str = MetricName::ActiveRequests.help();
/// Help text for total requests metric.
pub const METRIC_HELP_REQUESTS_TOTAL: &str = MetricName::RequestsTotal.help();
/// Help text for total tokens generated metric.
pub const METRIC_HELP_TOKENS_GENERATED_TOTAL: &str = MetricName::TokensGeneratedTotal.help();
/// Help text for total prompt tokens metric.
pub const METRIC_HELP_PROMPT_TOKENS_TOTAL: &str = MetricName::PromptTokensTotal.help();
/// Help text for server up metric.
pub const METRIC_HELP_UP: &str = MetricName::Up.help();
/// Help text for active sessions metric.
pub const METRIC_HELP_SESSIONS_ACTIVE: &str = MetricName::SessionsActive.help();
/// Help text for queue depth metric.
pub const METRIC_HELP_QUEUE_DEPTH: &str = MetricName::QueueDepth.help();
/// Help text for prefix reused tokens metric.
pub const METRIC_HELP_PREFIX_REUSED_TOKENS: &str = MetricName::PrefixCacheReusedTokensTotal.help();
/// Help text for prefix cache hits metric.
pub const METRIC_HELP_PREFIX_HITS: &str = MetricName::PrefixCacheHitsTotal.help();
/// Help text for prefix cache misses metric.
pub const METRIC_HELP_PREFIX_MISSES: &str = MetricName::PrefixCacheMissesTotal.help();
/// Help text for decode batch size histogram (`L140.B.2`).
pub const METRIC_HELP_DECODE_BATCH_SIZE: &str = MetricName::DecodeBatchSize.help();
/// Help text for adaptive speculative decoding governor draft length (`L152.C.2`).
pub const METRIC_HELP_SPEC_DECODE_GOVERNOR_DRAFT_LEN: &str =
    MetricName::SpecDecodeGovernorDraftLen.help();

/// Prometheus metric type string for gauge.
pub const METRIC_TYPE_GAUGE: &str = MetricType::Gauge.as_str();
/// Prometheus metric type string for counter.
pub const METRIC_TYPE_COUNTER: &str = MetricType::Counter.as_str();
/// Prometheus metric type string for histogram.
pub const METRIC_TYPE_HISTOGRAM: &str = MetricType::Histogram.as_str();
