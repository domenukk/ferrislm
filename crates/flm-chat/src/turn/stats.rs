//! Statistics aggregation, rolling telemetry windows, and lifetime performance tracking.

use std::collections::VecDeque;

use tokio::sync::RwLock;

use crate::types::{StatsFrame, TurnStats, Usage};

/// Default capacity for the rolling sample window (number of turn samples).
pub const DEFAULT_ROLLING_WINDOW_CAPACITY: usize = 64;

/// Individual recorded turn sample for rolling telemetry computation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TurnSample {
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Generation decode rate in tokens per second.
    pub decode_tok_s: f32,
    /// Inter-token latency in milliseconds.
    pub inter_token_latency_ms: f32,
    /// Total duration of the turn in milliseconds.
    pub duration_ms: f32,
    /// Number of tokens generated in this turn.
    pub tokens_generated: u32,
    /// Number of prompt tokens ingested in this turn.
    pub prompt_tokens: u32,
    /// Prefill throughput in tokens per second.
    pub prefill_tok_s: f32,
}

/// Cumulative aggregate counters tracking lifetime or per-conversation metrics.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub struct AggregateStats {
    /// Total completed turns processed.
    pub total_turns: u64,
    /// Total prompt tokens processed during prefill.
    pub total_prompt_tokens: u64,
    /// Total completion tokens generated during decode.
    pub total_completion_tokens: u64,
    /// Total tokens processed across prefill and decode.
    pub total_tokens: u64,
    /// Total generation wall time across all turns in milliseconds.
    pub total_duration_ms: f64,
    /// Total tool call invocations dispatched.
    pub total_tool_calls: u64,
    /// Cumulative mean time to first token in milliseconds.
    pub avg_ttft_ms: f32,
    /// Cumulative mean decode rate in tokens per second.
    pub avg_decode_tok_s: f32,
}

impl AggregateStats {
    /// Ingests a completed turn's stats and usage, updating cumulative counters and running averages.
    pub fn record_turn(&mut self, stats: &TurnStats, usage: &Usage) {
        let prev_turns = self.total_turns;
        self.total_turns = self.total_turns.saturating_add(1);

        self.total_prompt_tokens = self
            .total_prompt_tokens
            .saturating_add(u64::from(usage.prompt_tokens));
        self.total_completion_tokens = self
            .total_completion_tokens
            .saturating_add(u64::from(usage.completion_tokens));
        self.total_tokens = self
            .total_tokens
            .saturating_add(u64::from(usage.total_tokens));
        self.total_duration_ms += f64::from(stats.total_duration_ms);
        self.total_tool_calls = self
            .total_tool_calls
            .saturating_add(u64::from(stats.tool_call_count));

        let turns_f32 =
            u16::try_from(self.total_turns).map_or_else(|_err| f32::from(u16::MAX), f32::from);
        let prev_f32 = u16::try_from(prev_turns).map_or_else(|_err| f32::from(u16::MAX), f32::from);

        if turns_f32 > 0.0 {
            self.avg_ttft_ms = ((self.avg_ttft_ms * prev_f32) + stats.ttft_ms) / turns_f32;
            self.avg_decode_tok_s =
                ((self.avg_decode_tok_s * prev_f32) + stats.decode_tok_s) / turns_f32;
        }
    }
}

/// Bounded sliding window tracking recent latency and throughput samples for real-time telemetry.
#[derive(Debug, Clone)]
pub struct RollingStatsWindow {
    capacity: usize,
    samples: VecDeque<TurnSample>,
}

impl RollingStatsWindow {
    /// Creates a new rolling sample window with the given maximum sample depth.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
        }
    }

    /// Records a new sample into the sliding window, ejecting the oldest sample if capacity is exceeded.
    pub fn record_sample(
        &mut self,
        ttft_ms: f32,
        decode_tok_s: f32,
        duration_ms: f32,
        tokens_generated: u32,
    ) {
        self.record_sample_with_prefill(ttft_ms, decode_tok_s, duration_ms, tokens_generated, 0);
    }

    /// Records a new turn sample including prompt tokens to compute prefill throughput (`prefill_tok_s`) (`L76.D.2`).
    pub fn record_sample_with_prefill(
        &mut self,
        ttft_ms: f32,
        decode_tok_s: f32,
        duration_ms: f32,
        tokens_generated: u32,
        prompt_tokens: u32,
    ) {
        let inter_token_latency_ms = if decode_tok_s > 0.0 {
            1000.0 / decode_tok_s
        } else {
            0.0
        };
        let prefill_tok_s = if ttft_ms > 0.0 && prompt_tokens > 0 {
            let prompt_f32 =
                u16::try_from(prompt_tokens).map_or_else(|_err| f32::from(u16::MAX), f32::from);
            prompt_f32 / (ttft_ms / 1000.0)
        } else {
            0.0
        };

        let sample = TurnSample {
            ttft_ms,
            decode_tok_s,
            inter_token_latency_ms,
            duration_ms,
            tokens_generated,
            prompt_tokens,
            prefill_tok_s,
        };

        if self.samples.len() >= self.capacity {
            let popped = self.samples.pop_front();
            debug_assert!(popped.is_some());
        }
        self.samples.push_back(sample);
    }

    /// Computes the arithmetic mean TTFT across recorded samples in the window.
    #[must_use]
    pub fn average_ttft(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples.iter().map(|s| s.ttft_ms).sum();
        let count = u16::try_from(self.samples.len()).map_or(1.0, f32::from);
        sum / count
    }

    /// Computes the arithmetic mean decoding throughput in tokens per second across window samples.
    #[must_use]
    pub fn average_decode_tok_s(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples.iter().map(|s| s.decode_tok_s).sum();
        let count = u16::try_from(self.samples.len()).map_or(1.0, f32::from);
        sum / count
    }

    /// Computes the arithmetic mean inter-token latency across window samples.
    #[must_use]
    pub fn average_inter_token_latency(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples.iter().map(|s| s.inter_token_latency_ms).sum();
        let count = u16::try_from(self.samples.len()).map_or(1.0, f32::from);
        sum / count
    }

    /// Computes the arithmetic mean prefill throughput (`tokens/s`) across window samples with `prefill_tok_s > 0` (`L76.D.2`).
    #[must_use]
    pub fn average_prefill_tok_s(&self) -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_u16;
        for s in &self.samples {
            if s.prefill_tok_s > 0.0 {
                sum += s.prefill_tok_s;
                count = count.saturating_add(1);
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / f32::from(count)
        }
    }

    fn sorted_inter_token_latencies(&self) -> Vec<f32> {
        let mut vals: Vec<f32> = self
            .samples
            .iter()
            .map(|s| s.inter_token_latency_ms)
            .filter(|&v| v > 0.0)
            .collect();
        vals.sort_by(f32::total_cmp);
        vals
    }

    /// Computes the median (p50) inter-token latency in milliseconds across window samples (`L76.D.2`).
    #[must_use]
    pub fn inter_token_latency_p50_ms(&self) -> f32 {
        let sorted = self.sorted_inter_token_latencies();
        if sorted.is_empty() {
            return 0.0;
        }
        let last = sorted.len().saturating_sub(1);
        let idx = last.div_euclid(2);
        sorted.get(idx).copied().unwrap_or(0.0)
    }

    /// Computes the 95th-percentile (p95) inter-token latency in milliseconds across window samples (`L76.D.2`).
    #[must_use]
    pub fn inter_token_latency_p95_ms(&self) -> f32 {
        let sorted = self.sorted_inter_token_latencies();
        if sorted.is_empty() {
            return 0.0;
        }
        let last = sorted.len().saturating_sub(1);
        let idx = (last.saturating_mul(95).saturating_add(50)).div_euclid(100);
        sorted.get(idx).copied().unwrap_or(0.0)
    }

    /// Returns the number of samples currently held in the window.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Produces a real-time `StatsFrame` aggregating window performance and concurrent session counts.
    #[must_use]
    pub fn current_frame(&self, active_sessions: usize, queue_depth: usize) -> StatsFrame {
        self.current_frame_with_capacity(
            active_sessions,
            queue_depth,
            flm_common::ContextCapacity::Unavailable {
                reason: flm_common::ContextCapacityUnavailable::ModelNotAttached,
            },
        )
    }

    /// Produces a real-time `StatsFrame` with an explicit model-derived [`flm_common::ContextCapacity`].
    #[must_use]
    pub fn current_frame_with_capacity(
        &self,
        active_sessions: usize,
        queue_depth: usize,
        context_budget: flm_common::ContextCapacity,
    ) -> StatsFrame {
        let host_rss_bytes = match flm_common::probe_process_peak_rss_bytes().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        StatsFrame {
            tokens_per_second: self.average_decode_tok_s(),
            ttft_ms: self.average_ttft(),
            inter_token_latency_ms: self.average_inter_token_latency(),
            inter_token_latency_p50_ms: self.inter_token_latency_p50_ms(),
            inter_token_latency_p95_ms: self.inter_token_latency_p95_ms(),
            prefill_tokens_per_second: self.average_prefill_tok_s(),
            active_sessions,
            queue_depth,
            context_budget,
            host_rss_bytes,
            ..Default::default()
        }
    }
}

#[derive(Debug)]
struct StatsTrackerInner {
    lifetime: AggregateStats,
    rolling: RollingStatsWindow,
    turn_tokens_in: u32,
    turn_tokens_out: u32,
    turn_tokens_total: u32,
    conv_tokens_in: u32,
    conv_tokens_out: u32,
    conv_tokens_total: u32,
    context_used: u32,
    context_budget: flm_common::ContextCapacity,
    compaction_count: u32,
    memory_reclaimed_bytes: u64,
}

impl StatsTrackerInner {
    fn build_frame(&self, active_sessions: usize, queue_depth: usize) -> StatsFrame {
        let mut frame = self.rolling.current_frame_with_capacity(
            active_sessions,
            queue_depth,
            self.context_budget,
        );
        frame.turn_tokens_in = self.turn_tokens_in;
        frame.turn_tokens_out = self.turn_tokens_out;
        frame.turn_tokens_total = self.turn_tokens_total;
        frame.conv_tokens_in = self.conv_tokens_in;
        frame.conv_tokens_out = self.conv_tokens_out;
        frame.conv_tokens_total = self.conv_tokens_total;
        frame.lifetime_tokens_in = self.lifetime.total_prompt_tokens;
        frame.lifetime_tokens_out = self.lifetime.total_completion_tokens;
        frame.lifetime_tokens_total = self.lifetime.total_tokens;
        frame.context_used = self.context_used;
        frame.context_budget = self.context_budget;
        frame.compaction_count = self.compaction_count;
        frame.memory_reclaimed_bytes = self.memory_reclaimed_bytes;
        frame
    }
}

/// Thread-safe coordinator managing lifetime aggregate statistics and real-time sliding windows.
#[derive(Debug)]
pub struct StatsTracker {
    inner: RwLock<StatsTrackerInner>,
}

impl StatsTracker {
    /// Creates a new `StatsTracker` with the default rolling window capacity and `Unavailable` context capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_ROLLING_WINDOW_CAPACITY)
    }

    /// Creates a new `StatsTracker` initialized with the model-derived capacity from [`flm_agent::BackendCaps`] (`L114.A.2`).
    #[must_use]
    pub fn with_backend_caps(caps: &flm_agent::BackendCaps) -> Self {
        Self::with_context_capacity(DEFAULT_ROLLING_WINDOW_CAPACITY, caps.context_capacity())
    }

    /// Creates a new `StatsTracker` with the specified rolling window capacity and `Unavailable` context capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_context_capacity(
            capacity,
            flm_common::ContextCapacity::Unavailable {
                reason: flm_common::ContextCapacityUnavailable::ModelNotAttached,
            },
        )
    }

    /// Creates a new `StatsTracker` with the specified rolling window capacity and [`flm_common::ContextCapacity`].
    #[must_use]
    pub fn with_context_capacity(
        capacity: usize,
        context_budget: flm_common::ContextCapacity,
    ) -> Self {
        Self {
            inner: RwLock::new(StatsTrackerInner {
                lifetime: AggregateStats::default(),
                rolling: RollingStatsWindow::new(capacity),
                turn_tokens_in: 0,
                turn_tokens_out: 0,
                turn_tokens_total: 0,
                conv_tokens_in: 0,
                conv_tokens_out: 0,
                conv_tokens_total: 0,
                context_used: 0,
                context_budget,
                compaction_count: 0,
                memory_reclaimed_bytes: 0,
            }),
        }
    }

    /// Records a completed turn, updating lifetime aggregates, conversation counters, and sliding window samples (`L76.D.2`).
    pub async fn record_turn(
        &self,
        stats: &TurnStats,
        usage: &Usage,
        active_sessions: usize,
        queue_depth: usize,
    ) -> StatsFrame {
        let mut guard = self.inner.write().await;
        guard.lifetime.record_turn(stats, usage);
        guard.rolling.record_sample_with_prefill(
            stats.ttft_ms,
            stats.decode_tok_s,
            stats.total_duration_ms,
            usage.completion_tokens,
            usage.prompt_tokens,
        );
        guard.turn_tokens_in = usage.prompt_tokens;
        guard.turn_tokens_out = usage.completion_tokens;
        guard.turn_tokens_total = usage.total_tokens;
        guard.conv_tokens_in = guard.conv_tokens_in.saturating_add(usage.prompt_tokens);
        guard.conv_tokens_out = guard
            .conv_tokens_out
            .saturating_add(usage.completion_tokens);
        guard.conv_tokens_total = guard.conv_tokens_in.saturating_add(guard.conv_tokens_out);
        guard.context_used = guard.conv_tokens_total;
        guard.build_frame(active_sessions, queue_depth)
    }

    /// Estimated MLA KV-cache footprint reclaimed per compacted token (`6,912 B/token`).
    pub const KV_BYTES_PER_COMPACTED_TOKEN: u64 = 6912;

    /// Records a context compaction event and updates `compaction_count`, `memory_reclaimed_bytes`, and `context_used` (`L76.D.2`).
    pub async fn record_compaction(
        &self,
        reclaimed_bytes: u64,
        context_used_after: u32,
        active_sessions: usize,
        queue_depth: usize,
    ) -> StatsFrame {
        let mut guard = self.inner.write().await;
        guard.compaction_count = guard.compaction_count.saturating_add(1);
        guard.memory_reclaimed_bytes = guard.memory_reclaimed_bytes.saturating_add(reclaimed_bytes);
        guard.context_used = context_used_after;
        guard.build_frame(active_sessions, queue_depth)
    }

    /// Synchronously records a context compaction event when the stats tracker write lock is uncontended.
    pub fn record_compaction_sync(
        &self,
        reclaimed_bytes: u64,
        context_used_after: u32,
        active_sessions: usize,
        queue_depth: usize,
    ) -> Option<StatsFrame> {
        match self.inner.try_write() {
            Ok(mut guard) => {
                guard.compaction_count = guard.compaction_count.saturating_add(1);
                guard.memory_reclaimed_bytes =
                    guard.memory_reclaimed_bytes.saturating_add(reclaimed_bytes);
                guard.context_used = context_used_after;
                Some(guard.build_frame(active_sessions, queue_depth))
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "stats tracker write lock contended during sync compaction update"
                );
                None
            }
        }
    }

    /// Returns a copy of cumulative lifetime metrics.
    pub async fn lifetime_stats(&self) -> AggregateStats {
        self.inner.read().await.lifetime
    }

    /// Returns the current telemetry frame computed over recent samples.
    pub async fn live_frame(&self, active_sessions: usize, queue_depth: usize) -> StatsFrame {
        self.inner
            .read()
            .await
            .build_frame(active_sessions, queue_depth)
    }
}

impl Default for StatsTracker {
    fn default() -> Self {
        Self::new()
    }
}
