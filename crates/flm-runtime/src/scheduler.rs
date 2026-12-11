#![forbid(unsafe_code)]
//! Scheduling policies, residency gating, and tool-gap coordination (`docs/design/serve.md` §16.4.2–§16.4.3).

use std::time::Duration;

use flm_engine::Engine;

use crate::{
    config::{RuntimeOptions, Scheduling},
    pressure::max_allowed_concurrency,
    types::{ResidencySignature, ThermalState},
};

/// Residency-aware admission gate enforcing safe expert pool limits (`docs/design/serve.md` §16.4).
#[derive(Debug, Clone, Copy)]
pub struct ResidencyGate;

impl ResidencyGate {
    /// Compute the required free slots threshold across routed MoE layers: `moe_layers * topk * safety_margin`.
    #[must_use]
    pub fn required_slots(engine: &Engine, safety_margin: usize) -> usize {
        let total_layers = engine.model.config.num_hidden_layers;
        let dense_layers = engine.model.config.first_k_dense_replace.min(total_layers);
        let moe_layers = total_layers.saturating_sub(dense_layers).max(1);
        let top_k = engine.model.config.num_experts_per_tok.max(8);
        moe_layers
            .saturating_mul(top_k)
            .saturating_mul(safety_margin.max(1))
    }

    /// Check whether residency and concurrency conditions permit interleaving concurrent streams.
    #[must_use]
    pub fn can_interleave(
        engine: &Engine,
        options: &RuntimeOptions,
        thermal_state: ThermalState,
        active_streams: usize,
    ) -> bool {
        let max_allowed = match options.scheduling {
            Scheduling::Exclusive => 1,
            Scheduling::RoundRobin { .. } => {
                let configured = options.effective_round_robin_concurrency();
                max_allowed_concurrency(thermal_state, configured)
            }
            Scheduling::ResidencyAffinity { max_concurrent, .. } => {
                max_allowed_concurrency(thermal_state, max_concurrent)
            }
        };

        if active_streams >= max_allowed {
            return false;
        }

        if let Some(ref slot_pool) = engine.slot_pool {
            let required = Self::required_slots(engine, options.pressure_policy.safety_margin);
            if slot_pool.num_slots() < required {
                tracing::debug!(
                    available_slots = slot_pool.num_slots(),
                    required_slots = required,
                    "Residency gate: refusing to interleave due to insufficient slots"
                );
                return false;
            }
        }

        true
    }

    /// Check whether residency affinity conditions allow interleaving a candidate session with active streams.
    ///
    /// Autoregressive Safety Invariant (`docs/design/serve.md` §16.4.2): If all populated signatures are disjoint
    /// (overlap < `min_jaccard`), the scheduler strictly degenerates to `Exclusive` execution to prevent expert thrashing.
    #[must_use]
    pub fn allows_affinity(
        scheduling: Scheduling,
        candidate_sig: &ResidencySignature,
        active_signatures: &[ResidencySignature],
    ) -> bool {
        Self::allows_affinity_iter(scheduling, candidate_sig, active_signatures.iter())
    }

    /// Zero-allocation iterator variant of [`Self::allows_affinity`] (`docs/design/serve.md` §16.4.2).
    #[must_use]
    pub fn allows_affinity_iter<I, B>(
        scheduling: Scheduling,
        candidate_sig: &ResidencySignature,
        active_signatures: I,
    ) -> bool
    where
        I: IntoIterator<Item = B>,
        B: std::borrow::Borrow<ResidencySignature>,
    {
        match scheduling {
            Scheduling::Exclusive => false,
            Scheduling::RoundRobin { .. } => true,
            Scheduling::ResidencyAffinity { min_jaccard, .. } => {
                if candidate_sig.is_empty() {
                    return true;
                }
                let mut any_non_empty = false;
                let mut max_overlap = 0.0f32;
                for sig_item in active_signatures {
                    let sig = sig_item.borrow();
                    if !sig.is_empty() {
                        any_non_empty = true;
                        max_overlap = max_overlap.max(candidate_sig.jaccard_overlap(sig));
                    }
                }
                !any_non_empty || max_overlap >= min_jaccard
            }
        }
    }
}

/// Token quantum policy helper for decode loop execution slices.
#[derive(Debug, Clone, Copy)]
pub struct QuantumPolicy {
    quantum_tokens: usize,
}

impl QuantumPolicy {
    /// Create a quantum policy from scheduling configuration.
    #[must_use]
    pub fn from_scheduling(scheduling: Scheduling) -> Self {
        let quantum_tokens = match scheduling {
            Scheduling::Exclusive => usize::MAX,
            Scheduling::RoundRobin { quantum_tokens }
            | Scheduling::ResidencyAffinity { quantum_tokens, .. } => quantum_tokens.max(1),
        };
        Self { quantum_tokens }
    }

    /// Number of tokens allowed in a single decode slice before yielding.
    #[must_use]
    pub const fn quantum_tokens(self) -> usize {
        self.quantum_tokens
    }

    /// Whether this policy requires time-slicing.
    #[must_use]
    pub const fn is_time_sliced(self) -> bool {
        self.quantum_tokens < usize::MAX
    }
}

/// Execution tier defining residency properties for chunked prefill interleaving (`docs/design/target_model.md` §2.11.3, `docs/design/serve.md` §16.9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HardwareTier {
    /// Tier 1: All weights & KV resident in GPU memory.
    Tier1Resident,
    /// Tier 2: Model resident in GPU + fast unified host/staging memory.
    Tier2Staged,
    /// Tier 3: Streaming `MoE` where weights are streamed from disk/SSD per layer.
    Tier3Streaming,
}

/// Chunked prefill configuration and residency interleaving policy (`docs/design/serve.md` §16.9.2).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChunkedPrefillPolicy {
    /// Maximum number of prompt tokens evaluated per chunk (default: 512).
    pub prefill_chunk_tokens: usize,
    /// Target maximum time between tokens SLO.
    pub max_time_between_tokens: Duration,
}

impl Default for ChunkedPrefillPolicy {
    fn default() -> Self {
        Self {
            prefill_chunk_tokens: 512,
            max_time_between_tokens: Duration::from_millis(50),
        }
    }
}

impl ChunkedPrefillPolicy {
    /// Create a new chunked prefill policy.
    #[must_use]
    pub const fn new(prefill_chunk_tokens: usize, max_time_between_tokens: Duration) -> Self {
        Self {
            prefill_chunk_tokens,
            max_time_between_tokens,
        }
    }

    /// Check whether interleaving decode steps between prefill chunks is permitted (`docs/design/serve.md` §16.9.2).
    ///
    /// Permitted on Tier 1 / Tier 2 where weights are resident; strictly refused on Tier 3 (streaming `MoE`)
    /// to preserve layers-outer prefill execution without evicting streaming expert blocks.
    #[must_use]
    pub const fn allows_interleaving(&self, tier: HardwareTier) -> bool {
        match tier {
            HardwareTier::Tier1Resident | HardwareTier::Tier2Staged => true,
            HardwareTier::Tier3Streaming => false,
        }
    }

    /// Zero-allocation iterator over `(start, end)` chunk token ranges for a sequence of `total_tokens`.
    pub fn chunk_ranges(
        &self,
        total_tokens: usize,
    ) -> impl Iterator<Item = (usize, usize)> + Clone {
        let chunk_size = self.prefill_chunk_tokens.max(1);
        let num_chunks = total_tokens.div_ceil(chunk_size);
        (0..num_chunks).map(move |idx| {
            let start = idx * chunk_size;
            let end = (start + chunk_size).min(total_tokens);
            (start, end)
        })
    }

    /// Split a prompt sequence of `total_tokens` into chunk token slices `(start, end)`.
    #[must_use]
    pub fn plan_chunks(&self, total_tokens: usize) -> Vec<(usize, usize)> {
        self.chunk_ranges(total_tokens).collect()
    }
}

/// Default `1 GiB` VRAM safety headroom when fitting `mmproj` on GPU (`ollama:llm/llama_server.go:706-745`).
pub const DEFAULT_MMPROJ_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;

/// Synthetic worst-case vision token count for a `2048x2048` image grid (`32x32` spatial stride = `4096` tokens).
pub const VISION_2048_SYNTHETIC_TOKENS: usize = 4096;

/// Placement decision for multimodal projector (`mmproj`) weights during 3-phase `Fit -> Alloc -> Commit` (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmprojPlacement {
    /// Both LLM and `mmproj` weights + worst-case vision graph fit within free GPU VRAM.
    GpuResident,
    /// `Fit` detected a VRAM overflow with `mmproj` on GPU and automatically offloaded `mmproj` to CPU RAM.
    CpuOffload,
}

/// Phase in Ollama's 3-phase `Fit -> Alloc -> Commit` memory reservation protocol (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationPhase {
    /// Phase 1: Dry-run worst-case graph and weight memory sizing before touching `vkAllocateMemory`.
    Fit,
    /// Phase 2: Worst-case compute graph & KV arena reservation.
    Alloc,
    /// Phase 3: Final weight commitment onto GPU / CPU placement.
    Commit,
}

/// Specification for a 3-phase `Fit -> Alloc -> Commit` dry-run memory reservation (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorstCaseGraphSpec {
    /// Available free GPU VRAM in bytes.
    pub free_vram_bytes: u64,
    /// LLM backbone weight footprint in bytes.
    pub llm_weight_bytes: u64,
    /// Multimodal projector (`mmproj`) weight footprint in bytes.
    pub mmproj_weight_bytes: u64,
    /// Worst-case compute graph + activation arena footprint (`prefill_batch_size` + `2048x2048` synthetic vision tokens + `parallel_decode_slots`).
    pub worst_case_graph_bytes: u64,
    /// Optional extra GPU VRAM safety headroom required when keeping `mmproj` on GPU.
    pub headroom_bytes: u64,
}

impl WorstCaseGraphSpec {
    /// Construct a 3-phase memory fit specification with explicit byte budgets.
    #[must_use]
    pub const fn new(
        free_vram_bytes: u64,
        llm_weight_bytes: u64,
        mmproj_weight_bytes: u64,
        worst_case_graph_bytes: u64,
    ) -> Self {
        Self {
            free_vram_bytes,
            llm_weight_bytes,
            mmproj_weight_bytes,
            worst_case_graph_bytes,
            headroom_bytes: 0,
        }
    }

    /// Attach an additional VRAM safety headroom requirement when `mmproj` is kept on GPU.
    #[must_use]
    pub const fn with_headroom_bytes(mut self, headroom_bytes: u64) -> Self {
        self.headroom_bytes = headroom_bytes;
        self
    }
}

/// Outcome of a successful 3-phase `Fit -> Alloc -> Commit` worst-case graph reservation (`L110.M.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorstCaseGraphReservation {
    /// Final completed phase (`AllocationPhase::Commit`).
    pub phase: AllocationPhase,
    /// Selected placement for the `mmproj` multimodal projector (`GpuResident` vs `CpuOffload`).
    pub mmproj_placement: MmprojPlacement,
    /// Total bytes committed on GPU (`llm_weight_bytes + worst_case_graph_bytes [+ mmproj_weight_bytes]`).
    pub gpu_committed_bytes: u64,
    /// Bytes offloaded to CPU RAM (`mmproj_weight_bytes` when `MmprojPlacement::CpuOffload`).
    pub cpu_offloaded_bytes: u64,
    /// Bytes of GPU VRAM overflow caught during the dry-run `Fit` phase before `vkAllocateMemory` OOM.
    pub gpu_overflow_avoided_bytes: u64,
    /// Reserved worst-case graph bytes on GPU.
    pub worst_case_graph_bytes: u64,
}

/// Error returned when even after `MmprojPlacement::CpuOffload` the LLM + worst-case graph exceeds free VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorstCaseGraphFitError {
    /// Phase in which reservation failed (`AllocationPhase::Fit`).
    pub phase: AllocationPhase,
    /// Minimum required GPU bytes after CPU offload fallback.
    pub required_gpu_bytes: u64,
    /// Available free GPU VRAM bytes.
    pub free_vram_bytes: u64,
}

impl std::fmt::Display for WorstCaseGraphFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "worst-case graph Fit failed in {:?}: required {} bytes > free VRAM {} bytes",
            self.phase, self.required_gpu_bytes, self.free_vram_bytes
        )
    }
}

impl std::error::Error for WorstCaseGraphFitError {}

/// Run Ollama's 3-phase `Fit -> Alloc -> Commit` worst-case graph memory reservation (`L110.M.1`).
///
/// # Errors
///
/// Returns [`WorstCaseGraphFitError`] if `llm_weight_bytes + worst_case_graph_bytes > free_vram_bytes`.
pub const fn reserve_worst_case_graph(
    spec: &WorstCaseGraphSpec,
) -> Result<WorstCaseGraphReservation, WorstCaseGraphFitError> {
    let gpu_with_mmproj = spec
        .llm_weight_bytes
        .saturating_add(spec.mmproj_weight_bytes)
        .saturating_add(spec.worst_case_graph_bytes)
        .saturating_add(spec.headroom_bytes);

    if gpu_with_mmproj <= spec.free_vram_bytes {
        return Ok(WorstCaseGraphReservation {
            phase: AllocationPhase::Commit,
            mmproj_placement: MmprojPlacement::GpuResident,
            gpu_committed_bytes: spec
                .llm_weight_bytes
                .saturating_add(spec.mmproj_weight_bytes)
                .saturating_add(spec.worst_case_graph_bytes),
            cpu_offloaded_bytes: 0,
            gpu_overflow_avoided_bytes: 0,
            worst_case_graph_bytes: spec.worst_case_graph_bytes,
        });
    }

    let overflow_bytes = gpu_with_mmproj.saturating_sub(spec.free_vram_bytes);
    let gpu_without_mmproj = spec
        .llm_weight_bytes
        .saturating_add(spec.worst_case_graph_bytes);

    if gpu_without_mmproj <= spec.free_vram_bytes {
        return Ok(WorstCaseGraphReservation {
            phase: AllocationPhase::Commit,
            mmproj_placement: MmprojPlacement::CpuOffload,
            gpu_committed_bytes: gpu_without_mmproj,
            cpu_offloaded_bytes: spec.mmproj_weight_bytes,
            gpu_overflow_avoided_bytes: overflow_bytes,
            worst_case_graph_bytes: spec.worst_case_graph_bytes,
        });
    }

    Err(WorstCaseGraphFitError {
        phase: AllocationPhase::Fit,
        required_gpu_bytes: gpu_without_mmproj,
        free_vram_bytes: spec.free_vram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantum_policy() {
        let exclusive = QuantumPolicy::from_scheduling(Scheduling::Exclusive);
        assert_eq!(exclusive.quantum_tokens(), usize::MAX);
        assert!(!exclusive.is_time_sliced());

        let rr = QuantumPolicy::from_scheduling(Scheduling::RoundRobin { quantum_tokens: 8 });
        assert_eq!(rr.quantum_tokens(), 8);
        assert!(rr.is_time_sliced());
    }
}
