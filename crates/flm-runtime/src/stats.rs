#![forbid(unsafe_code)]
//! Host-side telemetry metrics collection and `StatsFrame` emission.
//!
//! ### Telemetry Invariant (`docs/design/application_surface.md` §19.7)
//! Telemetry and stats collection must **never add host<->GPU synchronizations**.
//! All metrics are derived purely from host-side atomic timers and counters.

use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

use flm_agent::Role;

use crate::types::{MemoryPressure, StatsFrame, ThermalState, TierCounts};

const PRESSURE_NORMAL: usize = 0;
const PRESSURE_MODERATE: usize = 1;
const PRESSURE_CRITICAL: usize = 2;

const THERMAL_NOMINAL: usize = 0;
const THERMAL_FAIR: usize = 1;
const THERMAL_SERIOUS: usize = 2;
const THERMAL_CRITICAL: usize = 3;

const NANOS_PER_SECOND_F64: f64 = 1_000_000_000.0;
const NANOS_PER_MILLI_F64: f64 = 1_000_000.0;
const U32_SCALE_F64: f64 = 4_294_967_296.0;

fn u64_to_f64_pair(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * U32_SCALE_F64
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
}

/// Host-side atomic statistics collector with zero GPU synchronization overhead.
#[derive(Debug, Default)]
pub struct StatsCollector {
    total_prompt_tokens: AtomicU64,
    total_prefill_duration_nanos: AtomicU64,
    total_completion_tokens: AtomicU64,
    total_decode_duration_nanos: AtomicU64,
    last_ttft_nanos: AtomicU64,
    last_prompt_tokens: AtomicUsize,
    last_inter_token_nanos: AtomicU64,
    active_sessions: AtomicUsize,
    queue_depth: AtomicUsize,
    memory_bytes: AtomicU64,
    memory_pressure: AtomicUsize,
    thermal_state: AtomicUsize,
    hot_sessions: AtomicUsize,
    warm_sessions: AtomicUsize,
    cold_sessions: AtomicUsize,
    evicted_sessions: AtomicUsize,
    prefix_reused_tokens: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_cache_misses: AtomicU64,
    total_anchors: AtomicUsize,
    worker_restarts: AtomicU64,
    prefix_divergence_system: AtomicU64,
    prefix_divergence_user: AtomicU64,
    prefix_divergence_assistant: AtomicU64,
    prefix_divergence_tool: AtomicU64,
}

impl StatsCollector {
    /// Create a new initialized `StatsCollector`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a worker thread restart after an unexpected exit and return the updated total (`L149.B.1`).
    pub fn record_worker_restart(&self) -> u64 {
        self.worker_restarts
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    }

    /// Return the cumulative number of worker thread restarts recorded by this collector (`L149.B.1`).
    #[must_use]
    pub fn worker_restarts_total(&self) -> u64 {
        self.worker_restarts.load(Ordering::Relaxed)
    }

    /// Record a completed prompt prefill phase.
    pub fn record_prefill(&self, prompt_tokens: usize, ttft: Duration) {
        let nanos = match u64::try_from(ttft.as_nanos()) {
            Ok(n) => n,
            Err(err) => {
                tracing::warn!(error = %err, "TTFT duration overflowed u64 nanos, clamping");
                u64::MAX
            }
        };
        self.last_ttft_nanos.store(nanos, Ordering::Relaxed);
        self.last_prompt_tokens
            .store(prompt_tokens, Ordering::Relaxed);
        let tokens_u64 = match u64::try_from(prompt_tokens) {
            Ok(t) => t,
            Err(err) => {
                tracing::warn!(error = %err, "Prompt token count overflowed u64, clamping");
                u64::MAX
            }
        };
        self.total_prompt_tokens
            .fetch_add(tokens_u64, Ordering::Relaxed);
        self.total_prefill_duration_nanos
            .fetch_add(nanos, Ordering::Relaxed);
    }

    /// Record a prefix cache hit with the count of reused tokens.
    pub fn record_prefix_reuse(&self, reused_tokens: u64) {
        self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
        self.prefix_reused_tokens
            .fetch_add(reused_tokens, Ordering::Relaxed);
    }

    /// Record a prefix cache lookup miss.
    pub fn record_prefix_miss(&self) {
        self.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a prefix cache divergence at a message of the given role (`L153.F.2`).
    pub fn record_prefix_divergence(&self, role: Role) {
        match role {
            Role::System => {
                self.prefix_divergence_system
                    .fetch_add(1, Ordering::Relaxed);
            }
            Role::User => {
                self.prefix_divergence_user.fetch_add(1, Ordering::Relaxed);
            }
            Role::Assistant => {
                self.prefix_divergence_assistant
                    .fetch_add(1, Ordering::Relaxed);
            }
            Role::Tool => {
                self.prefix_divergence_tool.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Query the cumulative prefix divergence count for a specific role (`L153.F.2`).
    #[must_use]
    pub fn prefix_divergence_total(&self, role: Role) -> u64 {
        match role {
            Role::System => self.prefix_divergence_system.load(Ordering::Relaxed),
            Role::User => self.prefix_divergence_user.load(Ordering::Relaxed),
            Role::Assistant => self.prefix_divergence_assistant.load(Ordering::Relaxed),
            Role::Tool => self.prefix_divergence_tool.load(Ordering::Relaxed),
        }
    }

    /// Query the cumulative prefix divergence count across all roles (`L153.F.2`).
    #[must_use]
    pub fn total_prefix_divergences(&self) -> u64 {
        self.prefix_divergence_total(Role::System)
            .saturating_add(self.prefix_divergence_total(Role::User))
            .saturating_add(self.prefix_divergence_total(Role::Assistant))
            .saturating_add(self.prefix_divergence_total(Role::Tool))
    }

    /// Return the cumulative number of prompt tokens reused via prefix caching.
    #[must_use]
    pub fn total_reused_tokens(&self) -> u64 {
        self.prefix_reused_tokens.load(Ordering::Relaxed)
    }

    /// Return the number of prompt tokens in the most recent prefill phase.
    #[must_use]
    pub fn last_prompt_tokens(&self) -> usize {
        self.last_prompt_tokens.load(Ordering::Relaxed)
    }

    /// Return the cumulative count of prompt tokens processed.
    #[must_use]
    pub fn total_prompt_tokens(&self) -> u64 {
        self.total_prompt_tokens.load(Ordering::Relaxed)
    }

    /// Computes live host-side `(pp_tok_s, tg_tok_s)` directly from cumulative atomic prefill and
    /// decode counters with zero GPU synchronization (`L194.B`).
    ///
    /// Each element returns `None` until at least `1` token and `> 0` nanoseconds have been recorded.
    #[must_use]
    pub fn measured_prefill_and_decode_tok_s(&self) -> (Option<f32>, Option<f32>) {
        let compute_rate = |tokens: u64, nanos: u64| -> Option<f32> {
            if tokens == 0 || nanos == 0 {
                return None;
            }
            let secs = u64_to_f64_pair(nanos) / NANOS_PER_SECOND_F64;
            if !secs.is_finite() || secs <= 0.0 {
                return None;
            }
            let rate = flm_common::sampling::f64_to_f32_lossy(u64_to_f64_pair(tokens) / secs, 0.0);
            (rate.is_finite() && rate > 0.0).then_some(rate)
        };
        let prompt_tokens = self.total_prompt_tokens.load(Ordering::Relaxed);
        let prefill_nanos = self.total_prefill_duration_nanos.load(Ordering::Relaxed);
        let completion_tokens = self.total_completion_tokens.load(Ordering::Relaxed);
        let decode_nanos = self.total_decode_duration_nanos.load(Ordering::Relaxed);
        (
            compute_rate(prompt_tokens, prefill_nanos),
            compute_rate(completion_tokens, decode_nanos),
        )
    }

    /// Record a single-token decode step duration.
    pub fn record_decode_step(&self, step_latency: Duration, num_tokens: u32) {
        let nanos = match u64::try_from(step_latency.as_nanos()) {
            Ok(n) => n,
            Err(err) => {
                tracing::warn!(error = %err, "Step latency overflowed u64 nanos, clamping");
                u64::MAX
            }
        };
        self.last_inter_token_nanos.store(nanos, Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(u64::from(num_tokens), Ordering::Relaxed);
        self.total_decode_duration_nanos
            .fetch_add(nanos, Ordering::Relaxed);
    }

    /// Update the current admission queue depth.
    pub fn set_queue_depth(&self, depth: usize) {
        self.queue_depth.store(depth, Ordering::Relaxed);
    }

    /// Update the number of active sessions in memory.
    pub fn set_active_sessions(&self, count: usize) {
        self.active_sessions.store(count, Ordering::Relaxed);
    }

    /// Update total estimated memory usage in bytes.
    pub fn set_memory_bytes(&self, bytes: u64) {
        self.memory_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Update total active anchor checkpoint count.
    pub fn set_anchor_count(&self, count: usize) {
        self.total_anchors.store(count, Ordering::Relaxed);
    }

    /// Update the reported memory pressure status level.
    pub fn set_memory_pressure(&self, level: MemoryPressure) {
        let val = match level {
            MemoryPressure::Normal => PRESSURE_NORMAL,
            MemoryPressure::Moderate => PRESSURE_MODERATE,
            MemoryPressure::Critical => PRESSURE_CRITICAL,
        };
        self.memory_pressure.store(val, Ordering::Relaxed);
    }

    /// Update the reported thermal state.
    pub fn set_thermal_state(&self, state: ThermalState) {
        let val = match state {
            ThermalState::Nominal => THERMAL_NOMINAL,
            ThermalState::Fair => THERMAL_FAIR,
            ThermalState::Serious => THERMAL_SERIOUS,
            ThermalState::Critical => THERMAL_CRITICAL,
        };
        self.thermal_state.store(val, Ordering::Relaxed);
    }

    /// Update the counts of sessions across tiers.
    pub fn set_tier_counts(&self, counts: TierCounts) {
        self.hot_sessions.store(counts.hot, Ordering::Relaxed);
        self.warm_sessions.store(counts.warm, Ordering::Relaxed);
        self.cold_sessions.store(counts.cold, Ordering::Relaxed);
        self.evicted_sessions
            .store(counts.evicted, Ordering::Relaxed);
    }

    /// Produce a point-in-time snapshot telemetry [`StatsFrame`].
    #[must_use]
    pub fn snapshot(&self) -> StatsFrame {
        use flm_common::sampling::f64_to_f32_lossy;
        let total_tokens = self.total_completion_tokens.load(Ordering::Relaxed);
        let total_nanos = self.total_decode_duration_nanos.load(Ordering::Relaxed);
        let ttft_nanos = self.last_ttft_nanos.load(Ordering::Relaxed);
        let inter_nanos = self.last_inter_token_nanos.load(Ordering::Relaxed);
        let sessions = self.active_sessions.load(Ordering::Relaxed);
        let depth = self.queue_depth.load(Ordering::Relaxed);
        let mem = self.memory_bytes.load(Ordering::Relaxed);
        let reused_tokens = self.prefix_reused_tokens.load(Ordering::Relaxed);
        let hits = self.prefix_cache_hits.load(Ordering::Relaxed);
        let misses = self.prefix_cache_misses.load(Ordering::Relaxed);
        let total_lookups = hits.saturating_add(misses);
        let anchors = self.total_anchors.load(Ordering::Relaxed);

        let tokens_per_second = if total_nanos > 0 && total_tokens > 0 {
            f64_to_f32_lossy(
                u64_to_f64_pair(total_tokens)
                    / (u64_to_f64_pair(total_nanos) / NANOS_PER_SECOND_F64),
                0.0,
            )
        } else if inter_nanos > 0 {
            f64_to_f32_lossy(NANOS_PER_SECOND_F64 / u64_to_f64_pair(inter_nanos), 0.0)
        } else {
            0.0
        };

        let ttft_ms = f64_to_f32_lossy(u64_to_f64_pair(ttft_nanos) / NANOS_PER_MILLI_F64, 0.0);
        let inter_token_latency_ms =
            f64_to_f32_lossy(u64_to_f64_pair(inter_nanos) / NANOS_PER_MILLI_F64, 0.0);

        let memory_pressure = match self.memory_pressure.load(Ordering::Relaxed) {
            PRESSURE_MODERATE => Some(MemoryPressure::Moderate),
            PRESSURE_CRITICAL => Some(MemoryPressure::Critical),
            _ => Some(MemoryPressure::Normal),
        };

        let thermal_state = match self.thermal_state.load(Ordering::Relaxed) {
            THERMAL_FAIR => Some(ThermalState::Fair),
            THERMAL_SERIOUS => Some(ThermalState::Serious),
            THERMAL_CRITICAL => Some(ThermalState::Critical),
            _ => Some(ThermalState::Nominal),
        };

        let tier_counts = Some(TierCounts {
            hot: self.hot_sessions.load(Ordering::Relaxed),
            warm: self.warm_sessions.load(Ordering::Relaxed),
            cold: self.cold_sessions.load(Ordering::Relaxed),
            evicted: self.evicted_sessions.load(Ordering::Relaxed),
        });

        let prefix_hit_ratio = if total_lookups > 0 {
            Some(f64_to_f32_lossy(
                u64_to_f64_pair(hits) / u64_to_f64_pair(total_lookups),
                0.0,
            ))
        } else {
            None
        };

        let div_system = self.prefix_divergence_total(Role::System);
        let div_user = self.prefix_divergence_total(Role::User);
        let div_assistant = self.prefix_divergence_total(Role::Assistant);
        let div_tool = self.prefix_divergence_total(Role::Tool);
        let total_divergences = div_system
            .saturating_add(div_user)
            .saturating_add(div_assistant)
            .saturating_add(div_tool);

        StatsFrame {
            tokens_per_second,
            ttft_ms,
            inter_token_latency_ms,
            active_sessions: sessions,
            queue_depth: depth,
            memory_bytes: if mem > 0 { Some(mem) } else { None },
            memory_pressure,
            thermal_state,
            tier_counts,
            prefix_reused_tokens: if reused_tokens > 0 {
                Some(reused_tokens)
            } else {
                None
            },
            prefix_hit_ratio,
            anchor_count: if anchors > 0 { Some(anchors) } else { None },
            prefix_divergence_total: if total_divergences > 0 {
                Some(total_divergences)
            } else {
                None
            },
            prefix_divergence_system: if div_system > 0 {
                Some(div_system)
            } else {
                None
            },
            prefix_divergence_user: if div_user > 0 { Some(div_user) } else { None },
            prefix_divergence_assistant: if div_assistant > 0 {
                Some(div_assistant)
            } else {
                None
            },
            prefix_divergence_tool: if div_tool > 0 { Some(div_tool) } else { None },
        }
    }

    /// Format a human-readable telemetry summary including prefix divergence counts (`L153.F.2`).
    #[must_use]
    pub fn format_stats_summary(&self) -> String {
        let frame = self.snapshot();
        let sys = self.prefix_divergence_total(Role::System);
        let user = self.prefix_divergence_total(Role::User);
        let ast = self.prefix_divergence_total(Role::Assistant);
        let tool = self.prefix_divergence_total(Role::Tool);
        let reused = match frame.prefix_reused_tokens.as_ref() {
            Some(&val) => val,
            None => 0,
        };
        format!(
            "tok/s={:.1} ttft={:.1}ms sessions={} qdepth={} reused={} div[sys={} usr={} ast={} tool={}]",
            frame.tokens_per_second,
            frame.ttft_ms,
            frame.active_sessions,
            frame.queue_depth,
            reused,
            sys,
            user,
            ast,
            tool,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stats_collector_prefix_divergence_per_role() {
        let stats = StatsCollector::new();
        assert_eq!(stats.prefix_divergence_total(Role::System), 0);
        assert_eq!(stats.prefix_divergence_total(Role::User), 0);
        assert_eq!(stats.prefix_divergence_total(Role::Assistant), 0);
        assert_eq!(stats.prefix_divergence_total(Role::Tool), 0);
        assert_eq!(stats.total_prefix_divergences(), 0);

        let initial_frame = stats.snapshot();
        assert_eq!(initial_frame.prefix_divergence_total, None);
        assert_eq!(initial_frame.prefix_divergence_system, None);

        stats.record_prefix_divergence(Role::System);
        stats.record_prefix_divergence(Role::System);
        stats.record_prefix_divergence(Role::Assistant);
        stats.record_prefix_divergence(Role::User);
        stats.record_prefix_divergence(Role::Tool);

        assert_eq!(stats.prefix_divergence_total(Role::System), 2);
        assert_eq!(stats.prefix_divergence_total(Role::User), 1);
        assert_eq!(stats.prefix_divergence_total(Role::Assistant), 1);
        assert_eq!(stats.prefix_divergence_total(Role::Tool), 1);
        assert_eq!(stats.total_prefix_divergences(), 5);

        let snapshot = stats.snapshot();
        assert_eq!(snapshot.prefix_divergence_total, Some(5));
        assert_eq!(snapshot.prefix_divergence_system, Some(2));
        assert_eq!(snapshot.prefix_divergence_user, Some(1));
        assert_eq!(snapshot.prefix_divergence_assistant, Some(1));
        assert_eq!(snapshot.prefix_divergence_tool, Some(1));

        let summary = stats.format_stats_summary();
        assert!(summary.contains("div[sys=2 usr=1 ast=1 tool=1]"));
    }

    #[test]
    fn test_stats_collector_measured_prefill_and_decode_tok_s() {
        let stats = StatsCollector::new();
        assert_eq!(stats.measured_prefill_and_decode_tok_s(), (None, None));

        // Zero-duration and zero-token observations stay unmeasured (`None`).
        stats.record_prefill(128, Duration::ZERO);
        stats.record_decode_step(Duration::from_millis(10), 0);
        assert_eq!(stats.measured_prefill_and_decode_tok_s(), (None, None));

        // 512 prompt tokens in 500 ms -> 1024.0 pp tok/s, decode still unmeasured.
        stats.record_prefill(384, Duration::from_millis(500));
        let (pp_only, tg_none) = stats.measured_prefill_and_decode_tok_s();
        assert!(tg_none.is_none());
        let pp_val = pp_only.expect("prefill rate should be measured");
        assert!(
            (pp_val - 1024.0).abs() < 1e-2,
            "expected ~1024.0, got {pp_val}"
        );

        // 100 completion tokens across 2.0 s total decode (10ms + 1990ms) -> 50.0 tg tok/s.
        stats.record_decode_step(Duration::from_millis(1990), 100);
        let (pp_both, tg_both) = stats.measured_prefill_and_decode_tok_s();
        let pp_final = pp_both.expect("prefill rate should remain measured");
        let tg_final = tg_both.expect("decode rate should now be measured");
        assert!((pp_final - 1024.0).abs() < 1e-2);
        assert!(
            (tg_final - 50.0).abs() < 1e-2,
            "expected ~50.0, got {tg_final}"
        );
    }
}
