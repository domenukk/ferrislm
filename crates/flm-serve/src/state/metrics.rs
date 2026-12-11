//! Prometheus latency histograms and runtime telemetry accounting on [`AppState`].

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use super::{AppState, KV_BYTES_PER_RUNTIME_SESSION};

/// Default upper bounds in seconds for Prometheus latency histograms (`TTFT`, `ITL`, `queue_wait`, `L145.B.1`).
pub const LATENCY_HISTOGRAM_BUCKETS_SECS: [(f64, &str); 11] = [
    (0.005, "0.005"),
    (0.01, "0.01"),
    (0.025, "0.025"),
    (0.05, "0.05"),
    (0.1, "0.1"),
    (0.25, "0.25"),
    (0.5, "0.5"),
    (1.0, "1"),
    (2.5, "2.5"),
    (5.0, "5"),
    (10.0, "10"),
];

/// Lock-free atomic Prometheus latency histogram in seconds (`L145.B.1`).
#[derive(Debug, Default)]
pub struct LatencyHistogram {
    buckets: [AtomicU64; 11],
    count: AtomicU64,
    sum_nanos: AtomicU64,
}

/// Snapshot of a [`LatencyHistogram`] for Prometheus exposition (`L145.B.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct LatencyHistogramSnapshot {
    /// Cumulative sample counts for each upper bound in [`LATENCY_HISTOGRAM_BUCKETS_SECS`].
    pub cumulative_buckets: [u64; 11],
    /// Total number of observed samples (`+Inf` bucket and `_count`).
    pub count: u64,
    /// Cumulative sum of observed sample durations in seconds (`_sum`).
    pub sum_seconds: f64,
}

fn secs_to_nanos_saturating(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    let nanos = std::time::Duration::from_secs_f64(secs.min(1_000_000_000.0)).as_nanos();
    match u64::try_from(nanos).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }
}

const fn sanitize_positive_f64(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn usize_to_u64_logged(value: usize, field: &'static str, fallback: u64) -> u64 {
    u64::try_from(value).unwrap_or_else(|err| {
        tracing::debug!(error = %err, field, "usize to u64 conversion overflow");
        fallback
    })
}

impl LatencyHistogram {
    /// Record an observed latency sample in seconds (`L145.B.1`).
    pub fn observe_seconds(&self, seconds: f64) {
        let s = if seconds.is_finite() && seconds >= 0.0 {
            seconds
        } else {
            0.0
        };
        for (bucket, (bound, _)) in self
            .buckets
            .iter()
            .zip(LATENCY_HISTOGRAM_BUCKETS_SECS.iter())
        {
            if s <= *bound {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let nanos = secs_to_nanos_saturating(s);
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    /// Take a monotonic snapshot of this histogram (`L145.B.1`).
    #[must_use]
    pub fn snapshot(&self) -> LatencyHistogramSnapshot {
        let mut cumulative_buckets = [0u64; 11];
        let mut prev = 0u64;
        for (dst, bucket) in cumulative_buckets.iter_mut().zip(self.buckets.iter()) {
            let val = bucket.load(Ordering::Relaxed).max(prev);
            *dst = val;
            prev = val;
        }
        let count = self.count.load(Ordering::Relaxed).max(prev);
        let sum_nanos = self.sum_nanos.load(Ordering::Relaxed);
        let sum_seconds = std::time::Duration::from_nanos(sum_nanos).as_secs_f64();
        LatencyHistogramSnapshot {
            cumulative_buckets,
            count,
            sum_seconds,
        }
    }
}

impl AppState {
    /// Return the cumulative number of completed requests.
    #[must_use]
    pub fn total_requests_count(&self) -> u64 {
        self.total_requests.load(Ordering::Relaxed)
    }

    /// Return the cumulative number of completion tokens generated.
    #[must_use]
    pub fn total_completion_tokens_count(&self) -> u64 {
        self.total_completion_tokens.load(Ordering::Relaxed)
    }

    /// Return the cumulative number of prompt tokens evaluated.
    #[must_use]
    pub fn total_prompt_tokens_count(&self) -> u64 {
        self.total_prompt_tokens.load(Ordering::Relaxed)
    }

    /// Increment active requests and total requests counters.
    pub fn track_request_start(&self) {
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement active requests counter.
    pub fn track_request_end(&self) {
        if let Err(e) =
            self.active_requests
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |val| {
                    Some(val.saturating_sub(1))
                })
        {
            tracing::warn!("Failed to decrement active requests counter: {e}");
        }
    }

    /// Record live generation latency and throughput from a completed or streaming turn (`L174.D.1`).
    pub fn record_generation_metrics(
        &self,
        ttft_ms: f64,
        inter_token_latency_ms: f64,
        tokens_per_second: f64,
    ) {
        self.last_ttft_ms_bits
            .store(sanitize_positive_f64(ttft_ms).to_bits(), Ordering::Relaxed);
        self.last_inter_token_latency_ms_bits.store(
            sanitize_positive_f64(inter_token_latency_ms).to_bits(),
            Ordering::Relaxed,
        );
        self.last_tokens_per_second_bits.store(
            sanitize_positive_f64(tokens_per_second).to_bits(),
            Ordering::Relaxed,
        );
    }

    /// Return the latest live decode throughput in tokens/second (`0.0` when unmeasured).
    #[must_use]
    pub fn live_tokens_per_second(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref rt) = self.runtime {
            let stats = rt.stats();
            if stats.tokens_per_second > 0.0 {
                return f64::from(stats.tokens_per_second);
            }
        }
        sanitize_positive_f64(f64::from_bits(
            self.last_tokens_per_second_bits.load(Ordering::Relaxed),
        ))
    }

    /// Return the latest live time-to-first-token in milliseconds (`0.0` when unmeasured).
    #[must_use]
    pub fn live_ttft_ms(&self) -> f64 {
        sanitize_positive_f64(f64::from_bits(
            self.last_ttft_ms_bits.load(Ordering::Relaxed),
        ))
    }

    /// Return the latest live inter-token latency in milliseconds (`0.0` when unmeasured).
    #[must_use]
    pub fn live_inter_token_latency_ms(&self) -> f64 {
        sanitize_positive_f64(f64::from_bits(
            self.last_inter_token_latency_ms_bits
                .load(Ordering::Relaxed),
        ))
    }

    /// Return the observed decode batch size telemetry histogram snapshot (`L140.B.2`).
    #[must_use]
    pub fn decode_batch_size_histogram(&self) -> flm_runtime::worker::DecodeBatchSizeSnapshot {
        flm_runtime::worker::decode_batch_size_snapshot()
    }

    /// Return the live memory pool usage in bytes across resident model weights, active in-flight KV blocks,
    /// active runtime sessions, and currently loaded `LoRA` adapters (`L174.D.1`).
    #[must_use]
    pub fn live_memory_pool_used_bytes(&self) -> u64 {
        let base = self.memory_pool_used_bytes.load(Ordering::Acquire);
        let in_flight_kv = self.active_kv_used_bytes.load(Ordering::Acquire);
        #[cfg(not(target_arch = "wasm32"))]
        let runtime_bytes = self.runtime.as_ref().map_or(0, |rt| {
            usize_to_u64_logged(rt.stats().active_sessions, "active_sessions", 0)
                .saturating_mul(KV_BYTES_PER_RUNTIME_SESSION)
        });
        #[cfg(target_arch = "wasm32")]
        let runtime_bytes = 0u64;
        #[cfg(not(target_arch = "wasm32"))]
        let lora_bytes: u64 = self
            .lora_manager
            .list_adapters()
            .iter()
            .map(|a| usize_to_u64_logged(a.total_weight_bytes, "lora_total_weight_bytes", 0))
            .sum();
        #[cfg(target_arch = "wasm32")]
        let lora_bytes = 0u64;
        base.saturating_add(in_flight_kv)
            .saturating_add(runtime_bytes)
            .saturating_add(lora_bytes)
    }

    /// Add prompt tokens to cumulative counter.
    pub fn track_prompt_tokens(&self, count: usize) {
        self.total_prompt_tokens.fetch_add(
            usize_to_u64_logged(count, "prompt_tokens", 0),
            Ordering::Relaxed,
        );
    }

    /// Add completion tokens to cumulative counter.
    pub fn track_completion_tokens(&self, count: usize) {
        self.total_completion_tokens.fetch_add(
            usize_to_u64_logged(count, "completion_tokens", 0),
            Ordering::Relaxed,
        );
    }

    /// Add reused prefix tokens to cumulative counter and increment hit counter.
    pub fn track_prefix_reuse(&self, reused: usize) {
        self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
        self.total_prefix_reused_tokens.fetch_add(
            usize_to_u64_logged(reused, "prefix_reused_tokens", 0),
            Ordering::Relaxed,
        );
    }

    /// Increment prefix cache miss counter.
    pub fn track_prefix_miss(&self) {
        self.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Return the cumulative number of prompt tokens reused via prefix caching.
    #[must_use]
    pub fn total_prefix_reused_tokens_count(&self) -> u64 {
        self.total_prefix_reused_tokens.load(Ordering::Relaxed)
    }

    /// Return the cumulative number of prefix cache hits.
    #[must_use]
    pub fn total_prefix_hits_count(&self) -> u64 {
        self.prefix_cache_hits.load(Ordering::Relaxed)
    }

    /// Return the cumulative number of prefix cache misses.
    #[must_use]
    pub fn total_prefix_misses_count(&self) -> u64 {
        self.prefix_cache_misses.load(Ordering::Relaxed)
    }

    /// Record a completed or chunked turn's [`crate::api::llamacpp_dto::LlamaCppTimings`] and queue wait duration (`L145.B.1`).
    pub fn record_turn_timings(
        &self,
        timings: &crate::api::llamacpp_dto::LlamaCppTimings,
        queue_wait_secs: f64,
    ) {
        let prompt_secs = (timings.prompt_ms / 1000.0).max(0.0);
        let decode_secs = (timings.predicted_ms / 1000.0).max(0.0);
        let prompt_nanos = secs_to_nanos_saturating(prompt_secs);
        let decode_nanos = secs_to_nanos_saturating(decode_secs);

        self.total_prompt_nanos
            .fetch_add(prompt_nanos, Ordering::Relaxed);
        self.total_decode_nanos
            .fetch_add(decode_nanos, Ordering::Relaxed);
        self.ttft_histogram.observe_seconds(prompt_secs);
        self.queue_wait_histogram
            .observe_seconds(queue_wait_secs.max(0.0));

        if timings.predicted_n > 0 {
            let predicted_n_f64 = u32::try_from(timings.predicted_n)
                .map_or_else(|_err| f64::from(u32::MAX), f64::from);
            self.itl_histogram
                .observe_seconds(decode_secs / predicted_n_f64);
            let calls = usize_to_u64_logged(timings.predicted_n, "predicted_n", 1);
            self.total_decode_calls.fetch_add(calls, Ordering::Relaxed);
            let active = self.active_requests.load(Ordering::Relaxed).max(1);
            self.total_busy_sessions_decode_sum
                .fetch_add(calls.saturating_mul(active), Ordering::Relaxed);
        }

        let context_tokens = timings
            .cache_n
            .saturating_add(timings.prompt_n)
            .saturating_add(timings.predicted_n);
        self.max_tokens_observed.fetch_max(
            usize_to_u64_logged(context_tokens, "context_tokens", 0),
            Ordering::Relaxed,
        );

        if timings.draft_n > 0 && self.spec_draft_tokens_total() == 0 {
            let drafted = usize_to_u64_logged(timings.draft_n, "draft_n", 0);
            let accepted = usize_to_u64_logged(timings.draft_n_accepted, "draft_n_accepted", 0);
            self.record_speculative_draft(crate::names::DrafterKind::Mtp, drafted, accepted);
        }
    }

    /// Record a speculative drafting round for `kind` (`L145.B.1`).
    pub fn record_speculative_draft(
        &self,
        kind: crate::names::DrafterKind,
        drafted: u64,
        accepted: u64,
    ) {
        let idx = Self::drafter_index(kind);
        if let Some(slot) = self.spec_draft_tokens.get(idx) {
            slot.fetch_add(drafted, Ordering::Relaxed);
        }
        let clamped_accepted = accepted.min(drafted);
        if let Some(slot) = self.spec_accepted_tokens.get(idx) {
            slot.fetch_add(clamped_accepted, Ordering::Relaxed);
        }
        self.spec_drafts_total.fetch_add(1, Ordering::Relaxed);
        let max_pos = usize::try_from(clamped_accepted)
            .unwrap_or_else(|err| {
                tracing::debug!(error = %err, "clamped_accepted usize conversion overflow");
                0
            })
            .min(self.spec_accepted_per_pos.len());
        for slot in self.spec_accepted_per_pos.iter().take(max_pos) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Return cumulative seconds spent in prompt evaluation (`L145.B.1`).
    #[must_use]
    pub fn prompt_seconds_total(&self) -> f64 {
        std::time::Duration::from_nanos(self.total_prompt_nanos.load(Ordering::Relaxed))
            .as_secs_f64()
    }

    /// Return cumulative seconds spent in token generation / decode (`L145.B.1`).
    #[must_use]
    pub fn decode_seconds_total(&self) -> f64 {
        std::time::Duration::from_nanos(self.total_decode_nanos.load(Ordering::Relaxed))
            .as_secs_f64()
    }

    /// Return average prompt evaluation throughput in tokens/sec (`L145.B.1`).
    #[must_use]
    pub fn prompt_tokens_per_second(&self) -> f64 {
        let secs = self.prompt_seconds_total();
        let tokens = std::time::Duration::from_secs(self.total_prompt_tokens_count()).as_secs_f64();
        if secs > 0.0 { tokens / secs } else { 0.0 }
    }

    /// Return average decode throughput in tokens/sec (`L145.B.1`).
    #[must_use]
    pub fn predicted_tokens_per_second(&self) -> f64 {
        let secs = self.decode_seconds_total();
        let tokens =
            std::time::Duration::from_secs(self.total_completion_tokens_count()).as_secs_f64();
        if secs > 0.0 {
            tokens / secs
        } else {
            self.live_tokens_per_second()
        }
    }

    /// Return total decode forward-pass invocations (`L145.B.1`).
    #[must_use]
    pub fn decode_calls_total(&self) -> u64 {
        let local_calls = self.total_decode_calls.load(Ordering::Relaxed);
        let batch_snap = self.decode_batch_size_histogram();
        local_calls.max(batch_snap.count)
    }

    /// Return average busy sessions batched per decode call (`L145.B.1`).
    #[must_use]
    pub fn busy_sessions_per_decode(&self) -> f64 {
        let batch_snap = self.decode_batch_size_histogram();
        if batch_snap.count > 0 {
            let sum_f64 = std::time::Duration::from_secs(batch_snap.sum).as_secs_f64();
            let count_f64 = std::time::Duration::from_secs(batch_snap.count).as_secs_f64();
            return sum_f64 / count_f64;
        }
        let calls = self.total_decode_calls.load(Ordering::Relaxed);
        let sum = self.total_busy_sessions_decode_sum.load(Ordering::Relaxed);
        if calls > 0 {
            let sum_f64 = std::time::Duration::from_secs(sum).as_secs_f64();
            let calls_f64 = std::time::Duration::from_secs(calls).as_secs_f64();
            sum_f64 / calls_f64
        } else {
            0.0
        }
    }

    /// Return current number of deferred requests (`L145.B.1`).
    #[must_use]
    pub fn deferred_requests_count(&self) -> u64 {
        let explicit = self.deferred_requests.load(Ordering::Relaxed);
        let queued = usize_to_u64_logged(self.queue_depth(), "queue_depth", 0);
        explicit.max(queued)
    }

    /// Return high-water mark of context tokens processed (`L145.B.1`).
    #[must_use]
    pub fn max_tokens_count(&self) -> u64 {
        self.max_tokens_observed.load(Ordering::Relaxed)
    }

    const fn drafter_index(kind: crate::names::DrafterKind) -> usize {
        match kind {
            crate::names::DrafterKind::Mtp => 0,
            crate::names::DrafterKind::DraftModel => 1,
            crate::names::DrafterKind::Ngram => 2,
        }
    }

    /// Return speculative draft tokens proposed for `kind` (`L145.B.1`).
    #[must_use]
    pub fn spec_draft_tokens_by_kind(&self, kind: crate::names::DrafterKind) -> u64 {
        self.spec_draft_tokens
            .get(Self::drafter_index(kind))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Return speculative draft tokens accepted for `kind` (`L145.B.1`).
    #[must_use]
    pub fn spec_accepted_tokens_by_kind(&self, kind: crate::names::DrafterKind) -> u64 {
        self.spec_accepted_tokens
            .get(Self::drafter_index(kind))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Return total speculative draft tokens proposed across all drafter kinds (`L145.B.1`).
    #[must_use]
    pub fn spec_draft_tokens_total(&self) -> u64 {
        self.spec_draft_tokens
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .sum()
    }

    /// Return total speculative draft tokens accepted across all drafter kinds (`L145.B.1`).
    #[must_use]
    pub fn spec_accepted_tokens_total(&self) -> u64 {
        self.spec_accepted_tokens
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .sum()
    }

    /// Return total speculative drafting rounds executed (`L145.B.1`).
    #[must_use]
    pub fn spec_drafts_total_count(&self) -> u64 {
        self.spec_drafts_total.load(Ordering::Relaxed)
    }

    /// Return snapshot of speculative accepted tokens per draft position (`pos="0..3"`, `L145.B.1`).
    #[must_use]
    pub fn spec_accepted_per_pos_snapshot(&self) -> [u64; 4] {
        std::array::from_fn(|idx| {
            self.spec_accepted_per_pos
                .get(idx)
                .map_or(0, |c| c.load(Ordering::Relaxed))
        })
    }
}
