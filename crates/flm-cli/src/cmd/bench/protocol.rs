//! Canonical comparison benchmark protocol specification and reconciliation harness.
//!
//! Implements the shared prefill, warmup, and timed decode benchmark protocol
//! to prevent hand-authored or diverging benchmark measurements (Golden Rules 2 & 8).

use serde::{Deserialize, Serialize};

/// Benchmark protocol specification version string.
pub const PROTOCOL_SPEC_VERSION: &str = "1.0.0";

/// Canonical prompt for 35B tier benchmark.
pub const PROMPT_EDGE0_35B: &str = concat!(
    "",
    "什么是混合专家模型（MoE）？它和普通 Transformer 有什么区别？"
);

/// Canonical prompt for 8B tier benchmark.
pub const PROMPT_EDGE0_8B: &str = "9.11 和 9.8 哪个大？请仔细比较。";

/// Canonical default fallback prompt for general benchmarks.
pub const DEFAULT_BENCH_PROMPT: &str = "什么是混合专家模型（MoE）？简单介绍一下。";

/// Synthetic long prompt Chinese paragraph component (~3k tokens when repeated 40x).
pub const LONG_PROMPT_PARA_ZH: &str = concat!(
    "",
    "流式推理框架的设计要点在于把磁盘带宽、缓存层级与计算核心三者重叠起来。混合专家模型每一层只在少数专家上激活，路由器给出的稀疏选择恰好为按需加载提供了天然的批粒度。若能在前一步的隐状态基础上预判下一步的专家集合，固态硬盘的读取延迟就能被计算完全掩盖，这对边缘设备上的大模型部署具有直接意义。"
);

/// Synthetic long prompt English paragraph component (~3k tokens when repeated 40x).
pub const LONG_PROMPT_PARA_EN: &str = concat!(
    "",
    "The design of a streaming inference framework hinges on overlapping disk bandwidth, cache hierarchy, and compute. A mixture-of-experts layer activates only a handful of experts per token, and the router sparsity provides a natural granularity for on-demand loading. If the expert set of the next step can be predicted from the previous hidden state, SSD read latency hides behind compute entirely, which matters for large-model deployment on edge hardware."
);

/// Default number of repeated benchmark rounds for warmup and steady-state stabilization.
pub const DEFAULT_BENCH_ROUNDS: usize = 2;

/// Default number of untimed warmup tokens (dominated by cold-starts) before timed decoding.
pub const DEFAULT_BENCH_WARMUP_TOKENS: usize = 10;

/// Default number of timed decode tokens.
pub const DEFAULT_BENCH_TIMED_TOKENS: usize = 200;
/// Default number of decode tokens profiled with GPU timestamp queries after the timed window.
pub const DEFAULT_BENCH_PROFILED_TOKENS: usize = 8;

/// Default generation temperature for benchmark runs.
pub const DEFAULT_BENCH_TEMPERATURE: f32 = 0.7;

/// Default Top-K filtering for benchmark runs.
pub const DEFAULT_BENCH_TOP_K: usize = 64;

/// Default Top-P nucleus filtering for benchmark runs.
pub const DEFAULT_BENCH_TOP_P: f32 = 0.95;

/// Default repetition penalty for benchmark runs.
pub const DEFAULT_BENCH_REPETITION_PENALTY: f32 = 1.0;

/// Default slot capacity for LRU streaming benchmarks (`L79.C.3`).
pub use flm_config::DEFAULT_BENCH_SLOTS;

/// Number of paragraph alternations in the long-context prompt.
pub const LONG_PROMPT_PARAGRAPH_COUNT: usize = 40;

/// Builds the synthetic ~3k-token alternating-paragraph long-context benchmark prompt.
#[must_use]
pub fn build_long_context_prompt() -> String {
    let mut prompt = String::from("请仔细阅读以下材料并用一句话总结其核心思想：");
    for i in 0..LONG_PROMPT_PARAGRAPH_COUNT {
        if i > 0 {
            prompt.push(' ');
        }
        if i % 2 == 0 {
            prompt.push_str(LONG_PROMPT_PARA_ZH);
        } else {
            prompt.push_str(LONG_PROMPT_PARA_EN);
        }
    }
    prompt
}

/// Returns the canonical prompt for a given model tier identifier.
#[must_use]
pub fn prompt_for_tier(tier: &str) -> &'static str {
    match tier {
        "edge0-35b" => PROMPT_EDGE0_35B,
        "edge0-8b" => PROMPT_EDGE0_8B,
        _ => DEFAULT_BENCH_PROMPT,
    }
}

/// Fully parameterized and serializable benchmark protocol specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkProtocolSpec {
    /// Protocol spec version.
    pub version: String,
    /// Model tier or architecture name.
    pub tier: String,
    /// Text prompt used for prefill.
    pub prompt: String,
    /// Number of untimed warmup tokens before timed decoding window.
    pub warmup_tokens: usize,
    /// Number of timed decode tokens generated.
    pub timed_tokens: usize,
    /// Number of execution rounds.
    pub rounds: usize,
    /// Temperature for sampling.
    pub temperature: f32,
    /// Top-K cutoff.
    pub top_k: usize,
    /// Top-P nucleus sampling threshold.
    pub top_p: f32,
    /// Repetition penalty factor.
    pub repetition_penalty: f32,
    /// GPU slot pool LRU capacity.
    pub slot_capacity: usize,
    /// Optional random seed for reproducible sampling.
    pub seed: Option<u64>,
}

impl BenchmarkProtocolSpec {
    /// Create a standard protocol specification for a tier with default parameters.
    #[must_use]
    pub fn standard_for_tier(tier: impl Into<String>) -> Self {
        let tier_str = tier.into();
        let prompt = prompt_for_tier(&tier_str).to_owned();
        Self {
            version: PROTOCOL_SPEC_VERSION.to_owned(),
            tier: tier_str,
            prompt,
            warmup_tokens: DEFAULT_BENCH_WARMUP_TOKENS,
            timed_tokens: DEFAULT_BENCH_TIMED_TOKENS,
            rounds: DEFAULT_BENCH_ROUNDS,
            temperature: DEFAULT_BENCH_TEMPERATURE,
            top_k: DEFAULT_BENCH_TOP_K,
            top_p: DEFAULT_BENCH_TOP_P,
            repetition_penalty: DEFAULT_BENCH_REPETITION_PENALTY,
            slot_capacity: DEFAULT_BENCH_SLOTS,
            seed: None,
        }
    }

    /// Create a long-context protocol specification (~3k tokens prefill).
    #[must_use]
    pub fn long_context_for_tier(tier: impl Into<String>) -> Self {
        let mut spec = Self::standard_for_tier(tier);
        spec.prompt = build_long_context_prompt();
        spec
    }
}

/// Single run cycle metrics under the protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolRoundMetrics {
    /// Round index (0-based).
    pub round: usize,
    /// Prefill duration in seconds.
    pub prefill_sec: f64,
    /// Timed decode duration in seconds.
    pub decode_sec: f64,
    /// Number of prefill tokens.
    pub prefill_tokens: usize,
    /// Number of decoded tokens.
    pub decode_tokens: usize,
    /// Prefill throughput in tokens per second.
    pub prefill_tok_per_sec: f64,
    /// Decode throughput in tokens per second.
    pub decode_tok_per_sec: f64,
    /// Peak active allocated memory in Megabytes.
    pub peak_memory_mb: f64,
}

/// Reconciled multi-round benchmark report conforming to the protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolBenchmarkResult {
    /// Specification used for this benchmark run.
    pub spec: BenchmarkProtocolSpec,
    /// Measured rounds.
    pub rounds: Vec<ProtocolRoundMetrics>,
    /// Mean decode throughput across completed rounds.
    pub mean_decode_tok_per_sec: f64,
    /// Mean prefill throughput across completed rounds.
    pub mean_prefill_tok_per_sec: f64,
    /// Peak memory observed across all rounds in Megabytes.
    pub peak_memory_mb: f64,
}

impl ProtocolBenchmarkResult {
    /// Compute summary statistics across completed rounds.
    #[must_use]
    pub fn from_rounds(spec: BenchmarkProtocolSpec, rounds: Vec<ProtocolRoundMetrics>) -> Self {
        let count_u32 = u32::try_from(rounds.len().max(1)).unwrap_or_else(|err| {
            tracing::debug!(error = %err, len = rounds.len(), "Round count overflowed u32; defaulting to 1");
            1u32
        });
        let count = f64::from(count_u32);
        let sum_decode_tps: f64 = rounds.iter().map(|r| r.decode_tok_per_sec).sum();
        let sum_prefill_tps: f64 = rounds.iter().map(|r| r.prefill_tok_per_sec).sum();
        let peak_mem = rounds
            .iter()
            .map(|r| r.peak_memory_mb)
            .fold(0.0f64, f64::max);

        Self {
            spec,
            rounds,
            mean_decode_tok_per_sec: sum_decode_tps / count,
            mean_prefill_tok_per_sec: sum_prefill_tps / count,
            peak_memory_mb: peak_mem,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_protocol_spec_defaults() {
        let spec_8b = BenchmarkProtocolSpec::standard_for_tier("edge0-8b");
        assert_eq!(spec_8b.version, PROTOCOL_SPEC_VERSION);
        assert_eq!(spec_8b.warmup_tokens, 10);
        assert_eq!(spec_8b.timed_tokens, 200);
        assert_eq!(spec_8b.slot_capacity, 64);
        assert_eq!(spec_8b.prompt, PROMPT_EDGE0_8B);

        let spec_35b = BenchmarkProtocolSpec::standard_for_tier("edge0-35b");
        assert_eq!(spec_35b.prompt, PROMPT_EDGE0_35B);
    }

    #[test]
    fn test_long_context_prompt_construction() {
        let long_spec = BenchmarkProtocolSpec::long_context_for_tier("edge0-8b");
        assert!(long_spec.prompt.starts_with("请仔细阅读以下材料"));
        assert!(long_spec.prompt.contains("流式推理框架"));
        assert!(long_spec.prompt.contains("The design of a streaming"));
    }

    #[test]
    fn test_protocol_result_aggregation() {
        let spec = BenchmarkProtocolSpec::standard_for_tier("edge0-8b");
        let rounds = vec![
            ProtocolRoundMetrics {
                round: 0,
                prefill_sec: 0.10,
                decode_sec: 5.0,
                prefill_tokens: 20,
                decode_tokens: 100,
                prefill_tok_per_sec: 200.0,
                decode_tok_per_sec: 20.0,
                peak_memory_mb: 850.0,
            },
            ProtocolRoundMetrics {
                round: 1,
                prefill_sec: 0.10,
                decode_sec: 4.0,
                prefill_tokens: 20,
                decode_tokens: 100,
                prefill_tok_per_sec: 200.0,
                decode_tok_per_sec: 25.0,
                peak_memory_mb: 870.0,
            },
        ];
        let res = ProtocolBenchmarkResult::from_rounds(spec, rounds);
        assert!((res.mean_decode_tok_per_sec - 22.5).abs() < 1e-6);
        assert!((res.mean_prefill_tok_per_sec - 200.0).abs() < 1e-6);
        assert!((res.peak_memory_mb - 870.0).abs() < 1e-6);
    }
}
