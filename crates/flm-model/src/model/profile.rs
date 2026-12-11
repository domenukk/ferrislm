//! GPU decode execution profiler and category constants.

use std::{collections::BTreeMap, sync::Mutex};

/// Sentinel value returned by GPU argmax kernel when input is NaN or invalid.
pub const GPU_ARGMAX_INVALID_TOKEN: u32 = flm_common::TokenId::INVALID.get();

/// Maximum stack-allocated capacity for router top-k readback indices.
pub const STACK_ROUTER_INDICES_CAP: usize = 512;

/// Maximum number of Vulkan timestamp queries allocated per decoder layer (`L169.C.2`).
pub const MAX_TIMESTAMPS_PER_LAYER: u32 = 18;

/// Timestamp query label for start of token decode execution.
pub const TS_DECODE_START: &str = "decode_start";
/// Timestamp query label for end of token decode execution.
pub const TS_DECODE_END: &str = "decode_end";
/// Timestamp query label for start of LM head projection.
pub const TS_HEAD_START: &str = "head_start";
/// Timestamp query label for end of LM head projection.
pub const TS_HEAD_END: &str = "head_end";

/// Key for attention kernel latency breakdown.
pub const KEY_ATTENTION: &str = "attention";
/// Key for attention Q/K/V projection sub-span latency breakdown (`L169.C.2`).
pub const KEY_ATTN_QKV_PROJ: &str = "attn_qkv_proj";
/// Key for attention Q/K norm, `RoPE`, and KV cache write sub-span latency breakdown (`L169.C.2`).
pub const KEY_ATTN_ROPE_KV: &str = "attn_rope_kv";
/// Key for attention core SDPA / MLA decode sub-span latency breakdown (`L169.C.2`).
pub const KEY_ATTN_CORE: &str = "attn_core";
/// Key for attention O / dense output projection sub-span latency breakdown (`L169.C.2`).
pub const KEY_ATTN_O_PROJ: &str = "attn_o_proj";
/// Disjoint attention sub-span keys that partition [`KEY_ATTENTION`] (`L169.C.2`).
pub const ATTN_SUBSPAN_KEYS: [&str; 4] = [
    KEY_ATTN_QKV_PROJ,
    KEY_ATTN_ROPE_KV,
    KEY_ATTN_CORE,
    KEY_ATTN_O_PROJ,
];
/// Key for `MoE` router kernel latency breakdown.
pub const KEY_ROUTER: &str = "router";
/// Key for expert-gathered 4-bit GEMV decode kernel latency breakdown.
pub const KEY_EXPERT_GATHER: &str = "expert_gather";
/// Key for shared expert projection latency breakdown.
pub const KEY_SHARED_EXPERT: &str = "shared_expert";
/// Key for `MoE` combine reduction latency breakdown.
pub const KEY_COMBINE: &str = "combine";
/// Key for expert-gathered 4-bit GEMV decode kernel latency breakdown (alias / legacy).
pub const KEY_GATHER_QMV_4BIT: &str = "gather_qmv_4bit";
/// Key for 4-bit GEMV decode kernel latency breakdown.
pub const KEY_QMV_4BIT: &str = "qmv_4bit";
/// Key for normalization and elementwise kernels latency breakdown.
pub const KEY_NORM_AND_ELEMENTWISE: &str = "norm_and_elementwise";
/// Key for unattributed latency in decode step breakdown.
pub const KEY_UNATTRIBUTED_MS: &str = "unattributed_ms";
/// Key for total GPU elapsed milliseconds in decode step breakdown.
pub const KEY_TOTAL_GPU_MS: &str = "total_gpu_ms";

/// Key for dense MLP latency breakdown.
pub const KEY_DENSE: &str = "dense";
/// Key for language model head latency breakdown.
pub const KEY_HEAD: &str = "head";

/// Measured, disjoint GPU span keys that partition [`KEY_TOTAL_GPU_MS`].
///
/// Together with [`KEY_UNATTRIBUTED_MS`] (GPU time inside the decode step not covered by any
/// span) they sum to the total.
///
/// The remaining keys in [`DecodeProfiler::summarize`] are derived aliases kept for legacy
/// baseline tables and must not be summed or presented as kernels: [`KEY_QMV_4BIT`]
/// (`dense + head + shared_expert`), [`KEY_GATHER_QMV_4BIT`] (`max(expert_gather, moe)`), and
/// [`KEY_NORM_AND_ELEMENTWISE`] (a copy of [`KEY_UNATTRIBUTED_MS`]; norms are not timed).
pub const DISJOINT_MEASURED_KERNEL_KEYS: [&str; 8] = [
    KEY_ATTENTION,
    KEY_ROUTER,
    KEY_EXPERT_GATHER,
    KEY_SHARED_EXPERT,
    KEY_COMBINE,
    KEY_DENSE,
    KEY_HEAD,
    KEY_UNATTRIBUTED_MS,
];

/// Floor [`DecodeProfiler::summarize`] applies to every category; values at or below it mean
/// "not measured / did not run".
pub const BREAKDOWN_FLOOR_MS: f64 = 0.001;

/// Timestamp query label for start of layer attention kernel.
pub const TS_ATTN_START: &str = "attn_start";
/// Timestamp query label for end of layer attention Q/K/V projections (`L169.C.2`).
pub const TS_ATTN_QKV_END: &str = "attn_qkv_end";
/// Timestamp query label for end of layer attention Q/K norm, `RoPE`, and KV cache write (`L169.C.2`).
pub const TS_ATTN_ROPE_KV_END: &str = "attn_rope_kv_end";
/// Timestamp query label for end of layer attention core SDPA / MLA decode (`L169.C.2`).
pub const TS_ATTN_CORE_END: &str = "attn_core_end";
/// Timestamp query label for end of layer attention kernel.
pub const TS_ATTN_END: &str = "attn_end";
/// Timestamp query label for start of dense MLP kernel.
pub const TS_DENSE_START: &str = "dense_start";
/// Timestamp query label for end of dense MLP kernel.
pub const TS_DENSE_END: &str = "dense_end";
/// Timestamp query label for start of `MoE` router kernel.
pub const TS_ROUTER_START: &str = "router_start";
/// Timestamp query label for end of `MoE` router kernel.
pub const TS_ROUTER_END: &str = "router_end";
/// Timestamp query label for start of shared expert kernel.
pub const TS_SHARED_EXPERT_START: &str = "shared_expert_start";
/// Timestamp query label for end of shared expert kernel.
pub const TS_SHARED_EXPERT_END: &str = "shared_expert_end";
/// Timestamp query label for start of expert gather kernel.
pub const TS_EXPERT_GATHER_START: &str = "expert_gather_start";
/// Timestamp query label for end of expert gather kernel.
pub const TS_EXPERT_GATHER_END: &str = "expert_gather_end";
/// Timestamp query label for start of `MoE` combine kernel.
pub const TS_COMBINE_START: &str = "combine_start";
/// Timestamp query label for end of `MoE` combine kernel.
pub const TS_COMBINE_END: &str = "combine_end";
/// Timestamp query label for start of `MoE` expert dispatch and `SwiGLU` down-projection (legacy).
pub const TS_MOE_START: &str = "moe_start";
/// Timestamp query label for end of `MoE` expert dispatch and `SwiGLU` down-projection (legacy).
pub const TS_MOE_END: &str = "moe_end";

/// Category of kernel execution measured during GPU decode profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecodeKernelCategory {
    /// Attention computation (MLA / KDA / GQA projections and recurrent/KV state update).
    Attention,
    /// Attention Q/K/V projection sub-span (`L169.C.2`).
    AttnQkvProj,
    /// Attention Q/K norm, `RoPE`, and KV cache write sub-span (`L169.C.2`).
    AttnRopeKv,
    /// Attention core SDPA / MLA decode and output gate sub-span (`L169.C.2`).
    AttnCore,
    /// Attention output (`o_proj` / `dense`) projection sub-span (`L169.C.2`).
    AttnOProj,
    /// `MoE` router dispatch and top-k selection.
    Router,
    /// Expert gather QMV projection.
    ExpertGather,
    /// Shared expert projection.
    SharedExpert,
    /// `MoE` combine reduction.
    Combine,
    /// `MoE` computation (legacy / combined span).
    Moe,
    /// Dense MLP layer computation.
    Dense,
    /// Output language model head projection and argmax.
    Head,
}

/// Intermediate timestamp query indices recorded inside an attention layer (`L169.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSubspanQueries {
    /// Timestamp query index after Q/K/V projections (`TS_ATTN_QKV_END`).
    pub qkv_end: u32,
    /// Timestamp query index after Q/K norm, `RoPE`, and KV cache write (`TS_ATTN_ROPE_KV_END`).
    pub rope_kv_end: u32,
    /// Timestamp query index after core SDPA / MLA decode and output gating (`TS_ATTN_CORE_END`).
    pub core_end: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttentionSubspanScope {
    Inactive,
    ActivePending,
    ActiveRecorded(AttentionSubspanQueries),
}

std::thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_ATTN_SUBSPAN_SCOPE: std::cell::Cell<AttentionSubspanScope> =
        const { std::cell::Cell::new(AttentionSubspanScope::Inactive) };
}

/// Returns `true` when the current thread is inside [`with_attention_subspan_scope`] with profiling enabled.
#[must_use]
pub fn is_attention_subspan_profiling_active() -> bool {
    ACTIVE_ATTN_SUBSPAN_SCOPE.with(|cell| !matches!(cell.get(), AttentionSubspanScope::Inactive))
}

/// Record the three intermediate attention sub-span query indices for the active layer scope.
pub fn set_active_attention_subspan_queries(queries: AttentionSubspanQueries) {
    ACTIVE_ATTN_SUBSPAN_SCOPE.with(|cell| {
        if !matches!(cell.get(), AttentionSubspanScope::Inactive) {
            cell.set(AttentionSubspanScope::ActiveRecorded(queries));
        }
    });
}

/// Execute `f` within an attention sub-span profiling scope when `enabled` is `true`,
/// returning any [`AttentionSubspanQueries`] recorded by `GqaAttention` or `MlaAttention`.
pub fn with_attention_subspan_scope<T, F>(
    enabled: bool,
    f: F,
) -> (T, Option<AttentionSubspanQueries>)
where
    F: FnOnce() -> T,
{
    if !enabled {
        return (f(), None);
    }
    let prev =
        ACTIVE_ATTN_SUBSPAN_SCOPE.with(|cell| cell.replace(AttentionSubspanScope::ActivePending));
    let out = f();
    let captured = match ACTIVE_ATTN_SUBSPAN_SCOPE.with(|cell| cell.replace(prev)) {
        AttentionSubspanScope::ActiveRecorded(queries) => Some(queries),
        AttentionSubspanScope::Inactive | AttentionSubspanScope::ActivePending => None,
    };
    (out, captured)
}

/// A timed execution span recorded via Vulkan query pool indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSpan {
    /// Category of kernel operation.
    pub category: DecodeKernelCategory,
    /// Starting Vulkan query pool index.
    pub start_query: u32,
    /// Ending Vulkan query pool index.
    pub end_query: u32,
}

/// Zero-allocation decode profiler accumulating GPU timestamp query spans.
#[derive(Debug, Default)]
pub struct DecodeProfiler {
    spans: Mutex<Vec<DecodeSpan>>,
    accumulated_ms: Mutex<BTreeMap<DecodeKernelCategory, f64>>,
    total_gpu_ms: Mutex<f64>,
    decode_start: Mutex<Option<u32>>,
    decode_end: Mutex<Option<u32>>,
}

impl Clone for DecodeProfiler {
    fn clone(&self) -> Self {
        let spans = match self.spans.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let accumulated_ms = match self.accumulated_ms.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let total_gpu_ms = match self.total_gpu_ms.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        let decode_start = match self.decode_start.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        let decode_end = match self.decode_end.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        Self {
            spans: Mutex::new(spans),
            accumulated_ms: Mutex::new(accumulated_ms),
            total_gpu_ms: Mutex::new(total_gpu_ms),
            decode_start: Mutex::new(decode_start),
            decode_end: Mutex::new(decode_end),
        }
    }
}

impl DecodeProfiler {
    /// Create a new profiler reserving capacity for typical layer counts.
    #[must_use]
    pub fn new() -> Self {
        let cap = usize::try_from(MAX_TIMESTAMPS_PER_LAYER).map_or(64, |n| n * 4);
        Self {
            spans: Mutex::new(Vec::with_capacity(cap)),
            accumulated_ms: Mutex::new(BTreeMap::new()),
            total_gpu_ms: Mutex::new(0.0),
            decode_start: Mutex::new(None),
            decode_end: Mutex::new(None),
        }
    }

    /// Set query index for start of decode token step.
    pub fn set_decode_start(&self, query: u32) {
        let mut start = match self.decode_start.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *start = Some(query);
    }

    /// Set query index for end of decode token step.
    pub fn set_decode_end(&self, query: u32) {
        let mut end = match self.decode_end.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *end = Some(query);
    }

    /// Record a timed query span for a kernel category.
    pub fn record_span(&self, category: DecodeKernelCategory, start_query: u32, end_query: u32) {
        let mut spans = match self.spans.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        spans.push(DecodeSpan {
            category,
            start_query,
            end_query,
        });
    }

    /// Accumulate execution results from a completed command list.
    pub fn accumulate_command_results(&self, results: &[(String, f64)]) {
        {
            let mut spans = match self.spans.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut acc = match self.accumulated_ms.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for span in spans.drain(..) {
                let start_ms = results
                    .get(span.start_query as usize)
                    .map_or(0.0, |(_, ms)| *ms);
                let end_ms = results
                    .get(span.end_query as usize)
                    .map_or(0.0, |(_, ms)| *ms);
                let duration = (end_ms - start_ms).max(0.0);
                *acc.entry(span.category).or_insert(0.0) += duration;
            }
        }

        let decode_start = match self.decode_start.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        let decode_end = match self.decode_end.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        if let (Some(s), Some(e)) = (decode_start, decode_end) {
            let start_ms = results.get(s as usize).map_or(0.0, |(_, ms)| *ms);
            let end_ms = results.get(e as usize).map_or(0.0, |(_, ms)| *ms);
            let dur = (end_ms - start_ms).max(0.0);
            let mut total = match self.total_gpu_ms.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *total += dur;
        } else if let (Some(first), Some(last)) = (results.first(), results.last()) {
            let dur = (last.1 - first.1).max(0.0);
            let mut total = match self.total_gpu_ms.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *total += dur;
        }
    }

    /// Aggregate millisecond timings across recorded spans into a breakdown map.
    #[must_use]
    pub fn summarize(&self, results: &[(String, f64)]) -> BTreeMap<String, f64> {
        if !results.is_empty() {
            self.accumulate_command_results(results);
        }

        let acc = match self.accumulated_ms.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let (attn_total, attn_qkv_total, attn_rope_kv_total, attn_core_total, attn_o_proj_total) =
            extract_attention_totals(&acc);
        let router_total = acc
            .get(&DecodeKernelCategory::Router)
            .copied()
            .unwrap_or(0.0);
        let gather_total = acc
            .get(&DecodeKernelCategory::ExpertGather)
            .copied()
            .unwrap_or(0.0);
        let shared_total = acc
            .get(&DecodeKernelCategory::SharedExpert)
            .copied()
            .unwrap_or(0.0);
        let combine_total = acc
            .get(&DecodeKernelCategory::Combine)
            .copied()
            .unwrap_or(0.0);
        let dense_total = acc
            .get(&DecodeKernelCategory::Dense)
            .copied()
            .unwrap_or(0.0);
        let head_total = acc.get(&DecodeKernelCategory::Head).copied().unwrap_or(0.0);
        let moe_total = acc.get(&DecodeKernelCategory::Moe).copied().unwrap_or(0.0);

        let moe_aggregate = if moe_total > 0.0 {
            moe_total
        } else {
            router_total + gather_total + shared_total + combine_total
        };

        let accounted = attn_total + moe_aggregate + dense_total + head_total;
        let total_recorded = match self.total_gpu_ms.lock() {
            Ok(g) => *g,
            Err(poisoned) => *poisoned.into_inner(),
        };
        let total_gpu = total_recorded.max(accounted);
        let unattributed = (total_gpu - accounted).max(0.0);

        let mut breakdown = BTreeMap::new();
        breakdown.insert(KEY_ATTENTION.to_owned(), attn_total.max(BREAKDOWN_FLOOR_MS));
        breakdown.insert(
            KEY_ATTN_QKV_PROJ.to_owned(),
            attn_qkv_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_ATTN_ROPE_KV.to_owned(),
            attn_rope_kv_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_ATTN_CORE.to_owned(),
            attn_core_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_ATTN_O_PROJ.to_owned(),
            attn_o_proj_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(KEY_ROUTER.to_owned(), router_total.max(BREAKDOWN_FLOOR_MS));
        breakdown.insert(
            KEY_EXPERT_GATHER.to_owned(),
            gather_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_SHARED_EXPERT.to_owned(),
            shared_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_COMBINE.to_owned(),
            combine_total.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_GATHER_QMV_4BIT.to_owned(),
            (gather_total.max(moe_aggregate)).max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_QMV_4BIT.to_owned(),
            (dense_total + head_total + shared_total).max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(KEY_DENSE.to_owned(), dense_total.max(BREAKDOWN_FLOOR_MS));
        breakdown.insert(KEY_HEAD.to_owned(), head_total.max(BREAKDOWN_FLOOR_MS));
        breakdown.insert(
            KEY_NORM_AND_ELEMENTWISE.to_owned(),
            unattributed.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_UNATTRIBUTED_MS.to_owned(),
            unattributed.max(BREAKDOWN_FLOOR_MS),
        );
        breakdown.insert(
            KEY_TOTAL_GPU_MS.to_owned(),
            total_gpu.max(BREAKDOWN_FLOOR_MS),
        );

        breakdown
    }
}

fn extract_attention_totals(
    acc: &BTreeMap<DecodeKernelCategory, f64>,
) -> (f64, f64, f64, f64, f64) {
    let qkv = acc
        .get(&DecodeKernelCategory::AttnQkvProj)
        .copied()
        .unwrap_or(0.0);
    let rope_kv = acc
        .get(&DecodeKernelCategory::AttnRopeKv)
        .copied()
        .unwrap_or(0.0);
    let core = acc
        .get(&DecodeKernelCategory::AttnCore)
        .copied()
        .unwrap_or(0.0);
    let o_proj = acc
        .get(&DecodeKernelCategory::AttnOProj)
        .copied()
        .unwrap_or(0.0);
    let subspans_sum = qkv + rope_kv + core + o_proj;
    let legacy = acc
        .get(&DecodeKernelCategory::Attention)
        .copied()
        .unwrap_or(0.0);
    let attn_total = if subspans_sum > 0.0 {
        subspans_sum
    } else {
        legacy
    };
    (attn_total, qkv, rope_kv, core, o_proj)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE_MS: f64 = 1e-9;

    #[test]
    fn test_attention_subspans_sum_to_attention_and_partition_total() {
        let profiler = DecodeProfiler::new();
        profiler.set_decode_start(0);
        profiler.record_span(DecodeKernelCategory::Attention, 1, 5);
        profiler.record_span(DecodeKernelCategory::AttnQkvProj, 1, 2);
        profiler.record_span(DecodeKernelCategory::AttnRopeKv, 2, 3);
        profiler.record_span(DecodeKernelCategory::AttnCore, 3, 4);
        profiler.record_span(DecodeKernelCategory::AttnOProj, 4, 5);
        profiler.record_span(DecodeKernelCategory::Dense, 6, 7);
        profiler.record_span(DecodeKernelCategory::Head, 8, 9);
        profiler.set_decode_end(10);

        let results = vec![
            (TS_DECODE_START.to_owned(), 0.0),
            (TS_ATTN_START.to_owned(), 0.5),
            (TS_ATTN_QKV_END.to_owned(), 2.0),
            (TS_ATTN_ROPE_KV_END.to_owned(), 2.8),
            (TS_ATTN_CORE_END.to_owned(), 5.3),
            (TS_ATTN_END.to_owned(), 6.5),
            (TS_DENSE_START.to_owned(), 7.0),
            (TS_DENSE_END.to_owned(), 10.0),
            (TS_HEAD_START.to_owned(), 10.2),
            (TS_HEAD_END.to_owned(), 11.7),
            (TS_DECODE_END.to_owned(), 12.0),
        ];

        let summary = profiler.summarize(&results);
        let qkv = summary
            .get(KEY_ATTN_QKV_PROJ)
            .copied()
            .expect("attn_qkv_proj present");
        let rope_kv = summary
            .get(KEY_ATTN_ROPE_KV)
            .copied()
            .expect("attn_rope_kv present");
        let core = summary
            .get(KEY_ATTN_CORE)
            .copied()
            .expect("attn_core present");
        let o_proj = summary
            .get(KEY_ATTN_O_PROJ)
            .copied()
            .expect("attn_o_proj present");
        let attn = summary
            .get(KEY_ATTENTION)
            .copied()
            .expect("attention present");

        assert!((qkv - 1.5).abs() <= TOLERANCE_MS);
        assert!((rope_kv - 0.8).abs() <= TOLERANCE_MS);
        assert!((core - 2.5).abs() <= TOLERANCE_MS);
        assert!((o_proj - 1.2).abs() <= TOLERANCE_MS);
        assert!((attn - 6.0).abs() <= TOLERANCE_MS);

        let subspan_sum: f64 = ATTN_SUBSPAN_KEYS
            .iter()
            .map(|k| summary.get(*k).copied().expect("subspan key"))
            .sum();
        assert!(
            (subspan_sum - attn).abs() <= TOLERANCE_MS,
            "attention sub-spans {subspan_sum} must sum to attention {attn}"
        );

        let active_disjoint_sum: f64 = DISJOINT_MEASURED_KERNEL_KEYS
            .iter()
            .map(|k| {
                let v = summary.get(*k).copied().expect("disjoint key");
                if v <= BREAKDOWN_FLOOR_MS { 0.0 } else { v }
            })
            .sum();
        let total_gpu = summary
            .get(KEY_TOTAL_GPU_MS)
            .copied()
            .expect("total_gpu_ms");
        assert!(
            (active_disjoint_sum - total_gpu).abs() <= TOLERANCE_MS,
            "disjoint measured keys {active_disjoint_sum} must sum to total_gpu_ms {total_gpu}"
        );
    }
}
