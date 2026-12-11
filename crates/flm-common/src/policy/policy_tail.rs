//! Feasibility floor derivation, streaming slot-pool sizing, `plan_with_config`,
//! GPU routing summaries, UMA allocation accounting, and unit tests for `policy`.

use serde::{Deserialize, Serialize};

use super::{
    ByteSize, ConfigError, DEFAULT_ACTIVATION_ARENA_BYTES, DEFAULT_TOKENS_PER_PAGE, DeviceProfile,
    ExecutionPolicy, FeasibilityFloor, KvPrecision, MAX_ACTIVE_PREFETCH_DEPTH,
    MIN_ACTIVE_PREFETCH_DEPTH, MemoryArchitecture, MemoryBudget, MemoryConfig, MemoryPressure,
    MlaForm, PageBudget, QuantPolicy, Scheduling, SessionShape, SlotCapacity, SpeculationPolicy,
    StorageProfile, ThermalState, UNIFIED_PRELOAD_STAGING_HEADROOM_SHIFT, WeightScheme,
    derive_io_threads, derive_memory_budget,
};
use crate::spec::{ModelSpec, ResidencyPolicy, StreamOptions};

/// Compute the exact arithmetic feasibility floor for a model and session shape.
#[must_use]
pub fn compute_feasibility_floor(
    model: &ModelSpec,
    shape: &SessionShape,
    io_threads: usize,
) -> FeasibilityFloor {
    let non_expert_resident_bytes = model.non_expert_resident_bytes() as u64;
    let min_slots = model.min_slots() as u64;
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let min_slots_bytes = min_slots.saturating_mul(bundle_bytes);
    let recurrent_state_bytes =
        (model.recurrent_state_bytes() as u64).saturating_mul(shape.active_sessions as u64);
    let activation_arena_bytes =
        DEFAULT_ACTIVATION_ARENA_BYTES.saturating_mul(shape.active_sessions as u64);
    let io_staging_bytes = (io_threads as u64).saturating_mul(bundle_bytes);

    let total_floor_bytes = non_expert_resident_bytes
        .saturating_add(min_slots_bytes)
        .saturating_add(recurrent_state_bytes)
        .saturating_add(activation_arena_bytes)
        .saturating_add(io_staging_bytes);

    FeasibilityFloor {
        non_expert_resident_bytes,
        min_slots_bytes,
        recurrent_state_bytes,
        activation_arena_bytes,
        io_staging_bytes,
        total_floor_bytes,
    }
}

/// Universal Regime S slot budget numerator (`2` -> `2 / 5 = 0.40`, `L76.E.1`).
pub const UNIVERSAL_REGIME_S_BUDGET_NUMERATOR: u64 = 2;
/// Universal Regime S slot budget denominator (`5` -> `2 / 5 = 0.40`, `L76.E.1`).
pub const UNIVERSAL_REGIME_S_BUDGET_DENOMINATOR: u64 = 5;
/// Unified-memory Regime S slot budget numerator (`4` -> `4 / 5 = 0.80`, `L76.E.6`).
///
/// On unified-memory architectures (`MemoryArchitecture::Unified`), wired GPU `SlotPool` buffers
/// and the OS `mmap` page cache share physical LPDDR DRAM; allocating `80%` (`4/5`) of `net_avail`
/// (`>= 2,200` slots / `~4.13 GiB` Tier-1 `SlotPool` on `16 GiB`) with `warm_on_start = false`
/// maximizes resident MoE experts (`~63` hot experts/layer across all 39 layers) with zero Tier-2 `RssFile` duplication.
pub const UNIFIED_REGIME_S_BUDGET_NUMERATOR: u64 = 4;
/// Unified-memory Regime S slot budget denominator (`5` -> `4 / 5 = 0.80`, `L76.E.6`).
pub const UNIFIED_REGIME_S_BUDGET_DENOMINATOR: u64 = 5;
/// Alignment stride in bytes for slot pool buffers (`256` B).
const SLOT_POOL_STRIDE_ALIGN_BYTES: u64 = 256;

/// Compute the model-wide multi-layer topology floor `S_floor = active_experts_per_token * 2` (`L76.E.1`).
#[must_use]
pub fn topology_slot_floor(model: &ModelSpec) -> usize {
    if model.is_dense() {
        0
    } else {
        model
            .active_experts_per_token()
            .saturating_mul(2)
            .max(model.min_slots())
    }
}

fn effective_unified_avail_bytes(
    profile: &DeviceProfile,
    memory_budget: &MemoryBudget,
    config: &MemoryConfig,
) -> (u64, u64, u64) {
    let avail = memory_budget.usable_pool_bytes;
    if matches!(profile.memory.architecture, MemoryArchitecture::Discrete)
        && profile.memory.device_local_budget_bytes > 0
    {
        let vram_avail = profile.memory.device_local_budget_bytes.max(avail);
        return (vram_avail, 0, avail);
    }
    let raw_avail = profile.memory.available_budget_bytes.max(avail);
    let host_reserve = config
        .host_reserve_bytes
        .map_or(memory_budget.host_reserve.max, ByteSize::as_bytes);
    let pre_reserved_ceiling = profile.memory.total_ram_bytes.saturating_sub(host_reserve);
    let host_avail = if matches!(profile.memory.architecture, MemoryArchitecture::Unified)
        && config.host_reserve_bytes.is_none()
        && raw_avail <= pre_reserved_ceiling
        && profile.memory.total_ram_bytes > raw_avail
    {
        raw_avail
            .saturating_add(host_reserve)
            .min(profile.memory.total_ram_bytes)
    } else {
        raw_avail
    };
    let effective_avail = if config.host_reserve_bytes.is_some() {
        avail
    } else {
        host_avail.saturating_sub(host_reserve).max(avail)
    };
    (host_avail, host_reserve, effective_avail)
}

fn compute_candidate_slots(
    profile: &DeviceProfile,
    floor: &FeasibilityFloor,
    memory_budget: &MemoryBudget,
    bundle_bytes: u64,
    total_experts: usize,
    min_slots: usize,
    config: &MemoryConfig,
) -> usize {
    let safe_bundle = bundle_bytes.max(1);
    let aligned_stride = safe_bundle.next_multiple_of(SLOT_POOL_STRIDE_ALIGN_BYTES);
    let (host_avail, host_reserve, effective_avail) =
        effective_unified_avail_bytes(profile, memory_budget, config);
    let max_fit_bytes = effective_avail.saturating_sub(floor.non_expert_reserve_bytes());
    let max_fit_slots = (match usize::try_from(max_fit_bytes.div_euclid(aligned_stride)) {
        Ok(val) => val,
        Err(_overflow) => total_experts,
    })
    .max(min_slots)
    .min(total_experts);

    let mut candidate_slots = if let Some(max_bytes) = config.expert_cache_max_bytes {
        let configured_slots = match usize::try_from(max_bytes.as_bytes().div_euclid(safe_bundle)) {
            Ok(val) => val,
            Err(_overflow) => total_experts,
        };
        configured_slots.clamp(min_slots.min(total_experts), max_fit_slots)
    } else {
        let kv_cache = config
            .kv_cache_max_bytes
            .map_or_else(|| floor.non_expert_reserve_bytes(), ByteSize::as_bytes);
        let net_avail = host_avail
            .saturating_sub(host_reserve)
            .saturating_sub(kv_cache);
        let (default_num, default_den) = match profile.memory.architecture {
            MemoryArchitecture::Unified => (
                UNIFIED_REGIME_S_BUDGET_NUMERATOR,
                UNIFIED_REGIME_S_BUDGET_DENOMINATOR,
            ),
            MemoryArchitecture::Discrete => (
                UNIVERSAL_REGIME_S_BUDGET_NUMERATOR,
                UNIVERSAL_REGIME_S_BUDGET_DENOMINATOR,
            ),
        };
        let slot_pool_budget = if let Some(frac) = config.expert_cache_fraction {
            frac.scale_bytes(net_avail)
        } else if net_avail == 0 && max_fit_bytes > 0 {
            max_fit_bytes
        } else {
            net_avail
                .saturating_mul(default_num)
                .div_euclid(default_den)
        };
        let regime_s_slots = match usize::try_from(slot_pool_budget.div_euclid(safe_bundle)) {
            Ok(val) => val,
            Err(_overflow) => total_experts,
        };
        regime_s_slots.clamp(min_slots.min(total_experts), max_fit_slots)
    };

    match profile.memory.pressure {
        MemoryPressure::Critical => {
            candidate_slots = min_slots.min(total_experts);
        }
        MemoryPressure::Moderate => {
            let halved = candidate_slots >> 1;
            candidate_slots = halved.max(min_slots.min(total_experts));
        }
        MemoryPressure::Normal => {}
    }
    candidate_slots
}

/// How many layers of lookahead prefetch a slot pool of `candidate_slots` can sustain (`L183.C`).
#[must_use]
pub fn lookahead_depth_for(candidate_slots: usize, active_experts: usize) -> usize {
    let active = active_experts.max(1);
    let layers_held = candidate_slots.div_euclid(active);
    layers_held
        .saturating_sub(1)
        .clamp(MIN_ACTIVE_PREFETCH_DEPTH, MAX_ACTIVE_PREFETCH_DEPTH)
}

/// Storage-bandwidth-adjusted lookahead prefetch depth (`[1, MAX_ACTIVE_PREFETCH_DEPTH]`) for a
/// streamed MoE `SlotPool` holding `candidate_slots < total_routed_experts` (`L183.C`).
#[must_use]
pub fn lookahead_depth_for_storage(
    candidate_slots: usize,
    active_experts: usize,
    storage: &StorageProfile,
) -> usize {
    let base = lookahead_depth_for(candidate_slots, active_experts);
    if storage.sequential_read_bytes_per_sec >= 5_000_000_000 {
        base.saturating_add(1)
            .clamp(MIN_ACTIVE_PREFETCH_DEPTH, MAX_ACTIVE_PREFETCH_DEPTH)
    } else if storage.sequential_read_bytes_per_sec < 2_000_000_000 {
        base.saturating_sub(1)
            .clamp(MIN_ACTIVE_PREFETCH_DEPTH, MAX_ACTIVE_PREFETCH_DEPTH)
    } else {
        base
    }
}

fn derive_stream_parameters(
    profile: &DeviceProfile,
    model: &ModelSpec,
    floor: &FeasibilityFloor,
    memory_budget: &MemoryBudget,
    config: &MemoryConfig,
    io_threads: usize,
) -> (ResidencyPolicy, SlotCapacity) {
    if model.is_dense() {
        return (ResidencyPolicy::Resident, SlotCapacity::AllResident(0));
    }

    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let total_experts = model.total_routed_experts();
    let all_experts_bytes = (total_experts as u64).saturating_mul(bundle_bytes);
    let (_host_avail, _host_reserve, avail) =
        effective_unified_avail_bytes(profile, memory_budget, config);

    let resident_all_needed = floor
        .non_expert_reserve_bytes()
        .saturating_add(all_experts_bytes);

    let one_layer_experts_bytes =
        (model.max_routed_experts_per_layer() as u64).saturating_mul(bundle_bytes);
    let unified_staging_surcharge =
        (all_experts_bytes >> UNIFIED_PRELOAD_STAGING_HEADROOM_SHIFT).min(one_layer_experts_bytes);
    let full_residency_threshold = match profile.memory.architecture {
        MemoryArchitecture::Discrete => resident_all_needed,
        MemoryArchitecture::Unified => {
            resident_all_needed.saturating_add(unified_staging_surcharge)
        }
    };

    if avail >= full_residency_threshold
        && config.expert_cache_max_bytes.is_none()
        && config.expert_cache_fraction.is_none()
        && profile.memory.pressure == MemoryPressure::Normal
    {
        return (
            ResidencyPolicy::Resident,
            SlotCapacity::AllResident(total_experts),
        );
    }

    let min_slots = topology_slot_floor(model).max(floor.min_slots(model.expert_bundle_bytes()));
    let candidate_slots = compute_candidate_slots(
        profile,
        floor,
        memory_budget,
        bundle_bytes,
        total_experts,
        min_slots,
        config,
    );

    let prefetch_depth = match profile.thermal.state {
        ThermalState::Critical => 0,
        _ => lookahead_depth_for_storage(
            candidate_slots,
            model.active_experts_per_token(),
            &profile.storage,
        ),
    };

    let stream_options = StreamOptions {
        slots: candidate_slots,
        io_threads,
        prefetch_depth,
        prefill_whole_layer: true,
        prefill_layers: None,
        warm_on_start: !matches!(profile.memory.architecture, MemoryArchitecture::Unified),
        pin_predicted: true,
        history_slots: false,
    };

    (
        ResidencyPolicy::StreamedExperts(stream_options),
        SlotCapacity::Auto(candidate_slots),
    )
}

pub(super) fn plan_from_budget(
    profile: &DeviceProfile,
    model: &ModelSpec,
    shape: &SessionShape,
    config: &MemoryConfig,
    memory_budget: MemoryBudget,
) -> ExecutionPolicy {
    let io_threads = derive_io_threads(profile);
    let floor = compute_feasibility_floor(model, shape, io_threads);
    let (residency, slots) =
        derive_stream_parameters(profile, model, &floor, &memory_budget, config, io_threads);
    let base_max_pages = shape
        .max_context_tokens
        .div_ceil(DEFAULT_TOKENS_PER_PAGE)
        .saturating_mul(shape.active_sessions);
    let max_pages = match profile.memory.pressure {
        MemoryPressure::Normal => base_max_pages,
        MemoryPressure::Moderate => (base_max_pages >> 1).max(1),
        MemoryPressure::Critical => (base_max_pages >> 2).max(1),
    };
    ExecutionPolicy {
        residency,
        slots,
        kv_pages: PageBudget::Auto {
            max_pages,
            tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
        },
        attention: MlaForm::from_query_count(shape.expected_query_count),
        speculation: SpeculationPolicy::Off,
        quant: QuantPolicy {
            weight: WeightScheme::from(model.quant),
            kv: KvPrecision::Bf16,
            sparse_kv: super::SparseKvPolicy::default(),
        },
        scheduling: if shape.active_sessions > 1 {
            Scheduling::RoundRobin
        } else {
            Scheduling::Exclusive
        },
        floor,
        memory_budget,
        io_threads,
    }
}

/// Derive the total, pure, side-effect-free execution policy with an explicit [`MemoryConfig`] (`docs/design/memory_budget_and_hot_path.md` §1.2).
///
/// # Errors
/// Returns [`ConfigError::MemoryBudgetExceedsDevice`] if any configured `[memory]` field exceeds
/// the measured device capacity.
pub fn plan_with_config(
    profile: &DeviceProfile,
    model: &ModelSpec,
    shape: &SessionShape,
    config: &MemoryConfig,
) -> Result<ExecutionPolicy, ConfigError> {
    let memory_budget = derive_memory_budget(profile, model, config)?;
    Ok(plan_from_budget(
        profile,
        model,
        shape,
        config,
        memory_budget,
    ))
}

/// Number of MoE layers captured in [`TokenRoutingSummary`] (`23`, `L103.B.1`).
pub const TOKEN_ROUTING_SUMMARY_MOE_LAYERS: usize = 23;
/// Exact byte size of [`TokenRoutingSummary`] (`4 + 23 * 36 = 832` bytes, `L103.B.1`).
pub const TOKEN_ROUTING_SUMMARY_BYTES: usize = 832;

/// Per-layer routing summary (`36 B`) written by the GPU during single-submission `StreamMode::SoftMiss` decode (`L103.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LayerRoutingSummary {
    /// Routed top-8 expert IDs for this MoE layer.
    pub top_k_ids: [u32; 8],
    /// Bitmask of `top_k` slots that missed in `DeviceResidencyLut` (`bit k == 1` on miss).
    pub miss_mask: u32,
}

/// Complete single-token GPU routing summary buffer (`832 B`) mapped once after Layer 23 (`L103.B.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenRoutingSummary {
    /// Sampled next token ID from `lm_head` argmax / sampler.
    pub sampled_token_id: u32,
    /// Per-layer routing summaries across all 23 MoE layers (`23 * 36 = 828 B`).
    pub layers: [LayerRoutingSummary; TOKEN_ROUTING_SUMMARY_MOE_LAYERS],
}

impl TokenRoutingSummary {
    /// Construct an empty zero-initialized [`TokenRoutingSummary`] (`832 B`).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            sampled_token_id: 0,
            layers: [LayerRoutingSummary {
                top_k_ids: [0; 8],
                miss_mask: 0,
            }; TOKEN_ROUTING_SUMMARY_MOE_LAYERS],
        }
    }
}

impl Default for TokenRoutingSummary {
    fn default() -> Self {
        Self::empty()
    }
}

/// Empirical Linux UMA allocation accounting classification (`L103.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UmaAllocationAccounting {
    /// Driver allocations are billed to process `RssAnon` (`delta_rss_anon >= 50%` of allocation).
    ProcessAnonBilled,
    /// Driver allocations reside in kernel DMA-BUF / KGSL pools outside process `RssAnon`.
    DriverCarveout,
}

/// Derive `(tier1_slot_pool_bytes, tier2_rss_file_budget_bytes)` under UMA allocation accounting (`L103.C.1`).
#[must_use]
pub fn plan_uma_tier_budgets(
    accounting: UmaAllocationAccounting,
    avail_bytes: u64,
    non_expert_bytes: u64,
    lmkd_safety_reserve_bytes: u64,
    process_anon_cap_bytes: u64,
) -> (u64, u64) {
    let total_budget = avail_bytes
        .saturating_sub(non_expert_bytes)
        .saturating_sub(lmkd_safety_reserve_bytes);
    match accounting {
        UmaAllocationAccounting::ProcessAnonBilled => {
            let tier1_max = process_anon_cap_bytes
                .saturating_sub(non_expert_bytes)
                .min(total_budget);
            (tier1_max, total_budget.saturating_sub(tier1_max))
        }
        UmaAllocationAccounting::DriverCarveout => (total_budget, 0),
    }
}

/// Host OS memory-pressure notification source (`L111.A.3`).
pub trait PressureSource: Send + Sync {
    /// Poll the current host memory pressure state without blocking.
    fn poll_pressure(&self) -> MemoryPressure;
}

/// Pure-Rust classifier mapping a Win32 `QueryMemoryResourceNotification` result into [`MemoryPressure`] (`L111.A.3`).
#[must_use]
pub const fn classify_windows_resource_notification(
    query_succeeded: bool,
    low_memory_signaled: i32,
) -> MemoryPressure {
    if query_succeeded && low_memory_signaled != 0 {
        MemoryPressure::Critical
    } else {
        MemoryPressure::Normal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        plan::{ExecutionPlan, HostCapabilities, HostTier},
        spec::*,
    };

    fn build_spec(
        vocab: usize,
        hidden: usize,
        layers: usize,
        experts: usize,
        top_k: usize,
    ) -> ModelSpec {
        let layer_plans = (0..layers)
            .map(|l| {
                crate::plan::LayerPlan::new(
                    crate::types::LayerIdx::new(l),
                    crate::plan::AttentionKind::Gqa,
                    CfgIdx::new(0),
                    crate::plan::MlpKind::Moe,
                    CfgIdx::new(0),
                )
            })
            .collect();
        ModelSpec {
            arch: ArchId::BAILING,
            dims: Dims {
                vocab_size: vocab,
                hidden_size: hidden,
                num_hidden_layers: layers,
                max_position_embeddings: 8192,
                tie_word_embeddings: false,
            },
            norm: NormSpec {
                kind: NormKind::RmsNorm,
                eps: 1e-6,
            },
            attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
                q_heads: crate::HeadCount::new(1),
                kv_heads: crate::HeadCount::new(1),
                head_dim: 128,
                qkv_bias: false,
                qk_norm: None,
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            })],
            mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
                n_routed: crate::ExpertCount::new(experts),
                top_k: crate::ExpertCount::new(top_k),
                intermediate: 512,
                shared: Some(SharedExpertSpec {
                    intermediate: 512,
                    gated: true,
                }),
                routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
                layout: ExpertLayout::Stacked,
                act: ActKind::Swiglu,
            })],
            layers: layer_plans,
            rope: RopeSpec {
                theta: 10000.0,
                style: RopeStyle::Neox,
                partial_rotary_factor: 1.0,
                scaling: RopeScaling::None,
            },
            quant: QuantScheme::Affine4Bit { group_size: 64 },
            residency: ResidencyPolicy::Resident,
            quirks: ArchQuirks::for_arch(ArchId::BAILING),
        }
    }

    const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
    const RAM_MATRIX_GIB: [u64; 5] = [4, 6, 8, 12, 16];
    const TEST_BINDING_LIMIT_BYTES: u64 = 4 * BYTES_PER_GIB;
    const TEST_TOP_K: usize = 8;

    #[test]
    fn lookahead_depth_tracks_the_slot_budget() {
        assert_eq!(
            lookahead_depth_for(TEST_TOP_K, TEST_TOP_K),
            MIN_ACTIVE_PREFETCH_DEPTH
        );
        assert_eq!(lookahead_depth_for(3 * TEST_TOP_K, TEST_TOP_K), 2);
        assert_eq!(lookahead_depth_for(4 * TEST_TOP_K, TEST_TOP_K), 3);
        assert_eq!(
            lookahead_depth_for(1024 * TEST_TOP_K, TEST_TOP_K),
            MAX_ACTIVE_PREFETCH_DEPTH
        );
    }

    #[test]
    fn tier_and_slot_pool_grow_monotonically_with_ram() {
        let (shape, small) = (
            SessionShape::default(),
            build_spec(128_000, 1792, 24, 128, TEST_TOP_K),
        );
        let mut previous_small: Option<(HostTier, usize)> = None;
        for gib in RAM_MATRIX_GIB {
            let caps = HostCapabilities {
                device_memory_bytes: gib * BYTES_PER_GIB,
                max_storage_buffer_binding_size: TEST_BINDING_LIMIT_BYTES,
                max_buffer_size: TEST_BINDING_LIMIT_BYTES,
                unified_memory: true,
            };
            let small_plan = ExecutionPlan::derive(&small, &caps, &shape).expect("plan small tier");
            if let Some((prev_tier, prev_slots)) = previous_small {
                assert!(small_plan.tier >= prev_tier && small_plan.slot_pool_size >= prev_slots);
            }
            previous_small = Some((small_plan.tier, small_plan.slot_pool_size));
        }
    }
}
