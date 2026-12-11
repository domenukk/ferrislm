//! Hardware memory fitness of a model checkpoint for the current device (`L150.D.2`).
//!
//! Pure computation shared by the app FFI (`flm-ffi` catalogue DTOs), the smart tier scheduler
//! (`flm-chat`, which must never route to a model that cannot be loaded) and the HTTP server.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{
    WeightScheme,
    constants::{GIB, MIB},
    memory_budget::{FitPlan, FitStatus, FitTarget},
    plan::{AttentionKind, LayerPlan, MlpKind},
    policy::{
        DeviceProfile, KvPrecision, MemoryArchitecture, MemoryPressure, MemoryProfile,
        default_host_reserve_bytes,
    },
    spec::{
        ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaSpec, MlpSpec,
        ModelSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec,
        RopeStyle,
    },
    types::{HeadCount, LayerIdx},
};

/// Default device RAM budget in bytes (`8 GiB`) when no explicit host memory probe is available (`L150.D.2`).
pub const DEFAULT_FITNESS_RAM_BUDGET_BYTES: u64 = 8 * GIB;

/// Comfortable post-reserve memory utilization numerator (`3/5 == 60%`) (`L150.D.2`).
pub const COMFORTABLE_FIT_UTILIZATION_NUMERATOR: u64 = 3;

/// Comfortable post-reserve memory utilization denominator (`3/5 == 60%`) (`L150.D.2`).
pub const COMFORTABLE_FIT_UTILIZATION_DENOMINATOR: u64 = 5;

/// Resident weight threshold in bytes (`15 GiB`) at or above which a checkpoint is treated as a frontier tier (`L150.D.2`).
pub const FRONTIER_MODEL_WEIGHT_FLOOR_BYTES: u64 = 15 * 1_024 * 1_024 * 1_024;

/// Resident spine + `SlotPool` weight footprint in bytes (`3.1 GB`) for Class S Streamed MoE models (`edge0-35b`) when full disk weights exceed RAM (`L150.D.2`).
pub const CLASS_S_STREAMED_MOE_RESIDENT_WEIGHT_BYTES: u64 = 3_100_000_000;

const OS_OR_CLOUD_CAPABILITY_SCORE: u32 = 10;
const SUB_1B_BASE_CAPABILITY_SCORE: u32 = 100;
const ONE_TO_THREE_B_BASE_CAPABILITY_SCORE: u32 = 200;
const DEFAULT_FOUR_B_BASE_CAPABILITY_SCORE: u32 = 300;
const FOUR_B_BASE_CAPABILITY_SCORE: u32 = 320;
const EIGHT_B_BASE_CAPABILITY_SCORE: u32 = 410;
const TWELVE_B_BASE_CAPABILITY_SCORE: u32 = 450;
const FRONTIER_BASE_CAPABILITY_SCORE: u32 = 500;

const BAND_CAPABILITY_WEIGHT_STEP_BYTES: u64 = 256 * MIB;
const BAND_CAPABILITY_PARAM_MILLIONS_STEP: u64 = 500;
const MAX_BAND_CAPABILITY_BONUS: u64 = 38;
const MAX_BAND_CAPABILITY_BONUS_U32: u32 = 38;

const PARAM_MILLIONS_PER_BILLION: u64 = 1_000;
const MAX_FRONTIER_PRIMARY_BONUS: u64 = 400;
const MAX_FRONTIER_PRIMARY_BONUS_U32: u32 = 400;
const FRONTIER_SECONDARY_WEIGHT_DIVISOR_BYTES: u64 = 4 * GIB;
const MAX_FRONTIER_SECONDARY_BONUS: u64 = 64;
const MAX_FRONTIER_SECONDARY_BONUS_U32: u32 = 64;

/// Minimum pipelined expert layer window depth (`3` layers) for tight streamed MoE fitness evaluation.
pub const MIN_STREAMED_MOE_WINDOW_LAYERS: usize = 3;

/// Hardware memory fit verdict derived from [`FitPlan::solve`] (`L150.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitnessVerdict {
    /// Fits comfortably within the memory budget.
    Fit,
    /// Fits with reduced context/chunk/precision or tight headroom.
    Tight,
    /// Exceeds the memory budget even at the minimum session floor.
    Oom,
}

/// Result of [`evaluate_model_fitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFitness {
    /// Resolved verdict.
    pub verdict: FitnessVerdict,
    /// Planned context length in tokens.
    pub planned_context_len: usize,
    /// Planned prefill chunk size in tokens.
    pub planned_prefill_chunk: usize,
    /// Resident weight footprint in bytes.
    pub resident_weight_bytes: u64,
    /// Planned KV + recurrent cache allocation in bytes.
    pub kv_cache_bytes: u64,
    /// Total planned memory footprint in bytes.
    pub total_planned_bytes: u64,
    /// Budget in bytes after the host reserve safety margin.
    pub available_budget_bytes: u64,
    /// Shortfall in bytes when `verdict == Oom` (`0` otherwise).
    pub shortfall_bytes: u64,
    /// Relative capability score of the inferred archetype (higher is more capable).
    pub capability_score: u32,
    /// Whether the checkpoint is frontier-sized (`>= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES`).
    pub is_frontier: bool,
}

impl ModelFitness {
    /// Returns `true` unless the model would not fit at all.
    #[must_use]
    pub const fn can_load(&self) -> bool {
        !matches!(self.verdict, FitnessVerdict::Oom)
    }
}

#[derive(Debug, Clone, Copy)]
struct InferredFitnessArchetype {
    default_weight_bytes: u64,
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    target_context_len: usize,
    capability_score: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FitnessSizeBand {
    Sub1B,
    OneToThreeB,
    FourB,
    EightB,
    TwelveB,
    Frontier,
    DefaultFourB,
}

fn parse_generic_param_millions(lower: &str) -> Option<u64> {
    for raw_token in lower.split(['/', '-', '_', ' ', ':', ',', '(', ')']) {
        let token = raw_token.trim().trim_matches('.');
        if token.is_empty() {
            continue;
        }
        let cleaned = token
            .strip_prefix('e')
            .or_else(|| token.strip_prefix('v'))
            .or_else(|| token.strip_prefix('~'))
            .unwrap_or(token);
        if let Some(num_str) = cleaned.strip_suffix('b') {
            if let Some((int_part, frac_part)) = num_str.split_once('.') {
                if let (Ok(major), Ok(frac)) = (int_part.parse::<u64>(), frac_part.parse::<u64>()) {
                    let scale = 10u64.pow(u32::try_from(frac_part.len()).unwrap_or(1));
                    return Some(
                        major
                            .saturating_mul(1000)
                            .saturating_add(frac.saturating_mul(1000).div_euclid(scale.max(1))),
                    );
                }
            } else {
                match num_str.parse::<u64>() {
                    Ok(major) if (1..=1000).contains(&major) => {
                        return Some(major.saturating_mul(1000));
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::trace!(error = %err, num_str, "failed to parse major as u64");
                    }
                }
            }
        }
        if let Some(num_str) = token.strip_suffix('m') {
            match num_str.parse::<u64>() {
                Ok(millions) if (50..=999).contains(&millions) => {
                    return Some(millions);
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, num_str, "failed to parse millions as u64");
                }
            }
        }
    }
    None
}

fn classify_fitness_size_band(lower: &str, weight_bytes: u64) -> FitnessSizeBand {
    if weight_bytes >= MIB {
        return match weight_bytes {
            0..1_000_000_000 => FitnessSizeBand::Sub1B,
            1_000_000_000..2_200_000_000 => FitnessSizeBand::OneToThreeB,
            2_200_000_000..3_800_000_000 => FitnessSizeBand::FourB,
            3_800_000_000..6_500_000_000 => FitnessSizeBand::EightB,
            6_500_000_000..FRONTIER_MODEL_WEIGHT_FLOOR_BYTES => FitnessSizeBand::TwelveB,
            _ => FitnessSizeBand::Frontier,
        };
    }
    if let Some(param_millions) = parse_generic_param_millions(lower) {
        return match param_millions {
            0..=1_199 => FitnessSizeBand::Sub1B,
            1_200..=3_200 => FitnessSizeBand::OneToThreeB,
            3_201..=5_999 => FitnessSizeBand::FourB,
            6_000..=10_500 => FitnessSizeBand::EightB,
            10_501..=20_500 => FitnessSizeBand::TwelveB,
            _ => FitnessSizeBand::Frontier,
        };
    }
    if weight_bytes > 0 {
        return FitnessSizeBand::Sub1B;
    }
    FitnessSizeBand::DefaultFourB
}

fn saturating_u64_to_u32(val: u64, cap: u32) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v.min(cap),
        Err(err) => {
            tracing::debug!(error = %err, val, cap, "capability score bonus overflowed u32");
            cap
        }
    }
}

fn score_band_capability(base_score: u32, lower: &str, weight_bytes: u64) -> u32 {
    let raw = if weight_bytes >= MIB {
        weight_bytes.div_euclid(BAND_CAPABILITY_WEIGHT_STEP_BYTES)
    } else {
        match parse_generic_param_millions(lower) {
            Some(millions) => millions.div_euclid(BAND_CAPABILITY_PARAM_MILLIONS_STEP),
            None => 0,
        }
    };
    let bonus = saturating_u64_to_u32(
        raw.min(MAX_BAND_CAPABILITY_BONUS),
        MAX_BAND_CAPABILITY_BONUS_U32,
    );
    base_score.saturating_add(bonus)
}

fn score_frontier_capability(base_score: u32, lower: &str, weight_bytes: u64) -> u32 {
    let param_billions = match parse_generic_param_millions(lower) {
        Some(millions) => millions.div_euclid(PARAM_MILLIONS_PER_BILLION),
        None => 0,
    };
    let weight_gib = weight_bytes.div_euclid(GIB);
    let primary_raw = param_billions
        .max(weight_gib)
        .min(MAX_FRONTIER_PRIMARY_BONUS);
    let secondary_raw = weight_bytes
        .div_euclid(FRONTIER_SECONDARY_WEIGHT_DIVISOR_BYTES)
        .min(MAX_FRONTIER_SECONDARY_BONUS);
    let primary = saturating_u64_to_u32(primary_raw, MAX_FRONTIER_PRIMARY_BONUS_U32);
    let secondary = saturating_u64_to_u32(secondary_raw, MAX_FRONTIER_SECONDARY_BONUS_U32);
    base_score.saturating_add(primary).saturating_add(secondary)
}

fn infer_fitness_archetype(
    model_id: &str,
    weight_bytes: u64,
    num_hidden_layers: Option<usize>,
) -> InferredFitnessArchetype {
    let lower = model_id.trim().to_ascii_lowercase();
    if lower.starts_with("os/") || lower.starts_with("cloud:") {
        return InferredFitnessArchetype {
            default_weight_bytes: 0,
            num_layers: num_hidden_layers.unwrap_or(1),
            hidden_size: 1024,
            intermediate_size: 2048,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            target_context_len: 8192,
            capability_score: OS_OR_CLOUD_CAPABILITY_SCORE,
        };
    }

    let band = classify_fitness_size_band(&lower, weight_bytes);
    match band {
        FitnessSizeBand::Sub1B => InferredFitnessArchetype {
            default_weight_bytes: 420_000_000,
            num_layers: num_hidden_layers.unwrap_or(28),
            hidden_size: 1024,
            intermediate_size: 3072,
            q_heads: 16,
            kv_heads: 4,
            head_dim: 64,
            target_context_len: 4096,
            capability_score: score_band_capability(
                SUB_1B_BASE_CAPABILITY_SCORE,
                &lower,
                weight_bytes,
            ),
        },
        FitnessSizeBand::OneToThreeB => InferredFitnessArchetype {
            default_weight_bytes: 1_900_000_000,
            num_layers: num_hidden_layers.unwrap_or(28),
            hidden_size: 2048,
            intermediate_size: 5632,
            q_heads: 16,
            kv_heads: 4,
            head_dim: 128,
            target_context_len: 4096,
            capability_score: score_band_capability(
                ONE_TO_THREE_B_BASE_CAPABILITY_SCORE,
                &lower,
                weight_bytes,
            ),
        },
        FitnessSizeBand::EightB => InferredFitnessArchetype {
            default_weight_bytes: 4_500_000_000,
            num_layers: num_hidden_layers.unwrap_or(32),
            hidden_size: 4096,
            intermediate_size: 12288,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            target_context_len: 8192,
            capability_score: score_band_capability(
                EIGHT_B_BASE_CAPABILITY_SCORE,
                &lower,
                weight_bytes,
            ),
        },
        FitnessSizeBand::TwelveB => InferredFitnessArchetype {
            default_weight_bytes: 7_200_000_000,
            num_layers: num_hidden_layers.unwrap_or(40),
            hidden_size: 4608,
            intermediate_size: 14336,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            target_context_len: 8192,
            capability_score: score_band_capability(
                TWELVE_B_BASE_CAPABILITY_SCORE,
                &lower,
                weight_bytes,
            ),
        },
        FitnessSizeBand::Frontier => InferredFitnessArchetype {
            default_weight_bytes: 19_250_000_000,
            num_layers: num_hidden_layers.unwrap_or(40),
            hidden_size: 5120,
            intermediate_size: 16384,
            q_heads: 40,
            kv_heads: 8,
            head_dim: 128,
            target_context_len: 8192,
            capability_score: score_frontier_capability(
                FRONTIER_BASE_CAPABILITY_SCORE,
                &lower,
                weight_bytes,
            ),
        },
        FitnessSizeBand::FourB | FitnessSizeBand::DefaultFourB => InferredFitnessArchetype {
            default_weight_bytes: 2_650_000_000,
            num_layers: num_hidden_layers.unwrap_or(36),
            hidden_size: 2560,
            intermediate_size: 6912,
            q_heads: 32,
            kv_heads: 4,
            head_dim: 128,
            target_context_len: 4096,
            capability_score: score_band_capability(
                if matches!(band, FitnessSizeBand::FourB) {
                    FOUR_B_BASE_CAPABILITY_SCORE
                } else {
                    DEFAULT_FOUR_B_BASE_CAPABILITY_SCORE
                },
                &lower,
                weight_bytes,
            ),
        },
    }
}

fn build_model_spec_from_archetype(arch: InferredFitnessArchetype) -> ModelSpec {
    let q_heads = HeadCount::new(arch.q_heads);
    let kv_heads = HeadCount::new(arch.kv_heads);
    let num_layers = arch.num_layers.max(1);
    let mut layers = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(layer_idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        });
    }
    ModelSpec {
        arch: ArchId::QWEN3,
        dims: Dims {
            hidden_size: arch.hidden_size,
            vocab_size: 32_768,
            num_hidden_layers: num_layers,
            max_position_embeddings: arch.target_context_len,
            tie_word_embeddings: true,
        },
        layers,
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads,
            kv_heads,
            head_dim: arch.head_dim,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: crate::spec::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: arch.intermediate_size,
            act: ActKind::Swiglu,
        })],
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-6,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::from(WeightScheme::affine4_default()),
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::QWEN3),
    }
}

fn streamed_moe_resident_weight_floor(lower_id: &str, weight_bytes: u64) -> Option<u64> {
    if lower_id.contains("edge0-35b")
        || lower_id.contains("edge0-32b")
        || lower_id.contains("a3b")
        || lower_id.contains("a4b")
        || (lower_id.contains("moe") && weight_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES)
    {
        return Some(CLASS_S_STREAMED_MOE_RESIDENT_WEIGHT_BYTES.min(weight_bytes));
    }
    None
}

const fn map_fit_plan_to_verdict_and_shortfall(
    plan: &FitPlan,
    used_class_s_streaming: bool,
) -> (FitnessVerdict, u64) {
    match &plan.status {
        FitStatus::DoesNotFit {
            shortfall_bytes, ..
        } => (FitnessVerdict::Oom, *shortfall_bytes),
        FitStatus::FitsReduced { .. } => (FitnessVerdict::Tight, 0),
        FitStatus::Fits => {
            let exceeds_comfortable = used_class_s_streaming
                || plan
                    .total_planned_bytes
                    .saturating_mul(COMFORTABLE_FIT_UTILIZATION_DENOMINATOR)
                    > plan
                        .available_bytes
                        .saturating_mul(COMFORTABLE_FIT_UTILIZATION_NUMERATOR);
            if exceeds_comfortable {
                (FitnessVerdict::Tight, 0)
            } else {
                (FitnessVerdict::Fit, 0)
            }
        }
    }
}

fn resolve_effective_fitness_budget(budget_bytes: u64) -> u64 {
    if budget_bytes > 0 {
        budget_bytes
    } else {
        let current_rss = crate::host_os::probe_in_process_peak_rss_bytes().unwrap_or(0);
        load_budget_bytes(current_rss)
    }
}

/// Computes the effective resident weight footprint in bytes for a model checkpoint given its
/// on-disk size (`disk_usage_bytes`) and optional [`ModelSpec`].
///
/// For Mixture-of-Experts (`MlpKind::Moe`) checkpoints, only the non-expert spine plus the
/// bounded active expert `SlotPool` (`1 GiB`) is held resident in GPU/unified memory, whereas
/// dense checkpoints require their full weight footprint.
#[must_use]
pub fn effective_resident_weight_bytes_for_spec(
    disk_usage_bytes: u64,
    spec: Option<&ModelSpec>,
) -> u64 {
    if let Some(s) = spec {
        let non_expert = match u64::try_from(s.non_expert_resident_bytes()) {
            Ok(b) => b,
            Err(err) => {
                tracing::debug!(error = %err, "non_expert_resident_bytes exceeded u64 limit");
                disk_usage_bytes
            }
        };
        let is_moe = s.layers.iter().any(|l| matches!(l.mlp, MlpKind::Moe));
        if is_moe {
            return non_expert
                .saturating_add(GIB)
                .min(disk_usage_bytes.max(non_expert));
        }
        if non_expert > 0 {
            return non_expert.max(disk_usage_bytes);
        }
    }
    disk_usage_bytes
}

/// Evaluates hardware memory fitness for `model_id` using its optional [`ModelSpec`] to account
/// for MoE resident spine + `SlotPool` memory while preserving full-checkpoint capability scoring.
#[must_use]
pub fn evaluate_model_fitness_with_spec(
    model_id: &str,
    disk_usage_bytes: u64,
    spec: Option<&ModelSpec>,
    budget_bytes: u64,
) -> ModelFitness {
    evaluate_model_fitness_with_resident_floor(model_id, disk_usage_bytes, spec, None, budget_bytes)
}

fn solve_fitness_at_structural_resident_floor(
    model_id: &str,
    disk_usage_bytes: u64,
    floor_bytes: u64,
    spec: Option<&ModelSpec>,
    budget_bytes: u64,
) -> ModelFitness {
    let lower_id = model_id.trim().to_ascii_lowercase();
    let effective_budget = resolve_effective_fitness_budget(budget_bytes);
    let safety_margin_bytes = default_host_reserve_bytes(effective_budget)
        .max(crate::memory_budget::LIVE_UMA_HEADROOM_BYTES);
    let num_layers = spec.map(|s| s.dims.num_hidden_layers);
    let disk_arch = infer_fitness_archetype(&lower_id, disk_usage_bytes, num_layers);
    let owned_spec;
    let model_spec = if let Some(s) = spec {
        s
    } else {
        owned_spec = build_model_spec_from_archetype(disk_arch);
        &owned_spec
    };
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: effective_budget,
            available_budget_bytes: effective_budget,
            device_local_budget_bytes: effective_budget,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let mut target = FitTarget::for_model(model_spec);
    target.target_context_len = disk_arch.target_context_len;
    target.resident_weight_bytes = floor_bytes;
    target.allocated_expert_cache_bytes = Some(0);
    target.target_kv_precision = KvPrecision::Bf16;
    target.safety_margin_bytes = safety_margin_bytes;

    let plan = FitPlan::solve(&profile, model_spec, &target);
    let (verdict, shortfall_bytes) = map_fit_plan_to_verdict_and_shortfall(&plan, true);
    ModelFitness {
        verdict,
        planned_context_len: plan.context_len,
        planned_prefill_chunk: plan.prefill_chunk,
        resident_weight_bytes: plan.resident_weight_bytes,
        kv_cache_bytes: plan.kv_cache_bytes,
        total_planned_bytes: plan.total_planned_bytes,
        available_budget_bytes: plan.available_bytes,
        shortfall_bytes,
        capability_score: disk_arch.capability_score,
        is_frontier: disk_usage_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES
            || disk_arch.default_weight_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES,
    }
}

/// Evaluates hardware memory fitness for `model_id` with an optional structural resident floor (`L193.A`).
///
/// Accounts for [`ModelSpec`] MoE residency and `structural_resident_min_bytes` (`StrataPack`
/// `LowRamStream` floor or `MlpKind::Moe` spine + `SlotPool` floor).
#[must_use]
pub fn evaluate_model_fitness_with_resident_floor(
    model_id: &str,
    disk_usage_bytes: u64,
    spec: Option<&ModelSpec>,
    structural_resident_min_bytes: Option<u64>,
    budget_bytes: u64,
) -> ModelFitness {
    let num_layers = spec.map(|s| s.dims.num_hidden_layers);
    let effective_resident = effective_resident_weight_bytes_for_spec(disk_usage_bytes, spec);
    let valid_floor = structural_resident_min_bytes
        .filter(|&floor_bytes| floor_bytes > 0 && floor_bytes < disk_usage_bytes);
    let mut fit = evaluate_model_fitness_internal(
        model_id,
        effective_resident,
        num_layers,
        budget_bytes,
        valid_floor.is_none(),
    );
    if matches!(fit.verdict, FitnessVerdict::Oom)
        && let Some(s) = spec
        && !s.is_dense()
    {
        let min_moe_resident = match u64::try_from(
            s.non_expert_resident_bytes()
                .saturating_add(s.min_slots().saturating_mul(s.expert_bundle_bytes())),
        ) {
            Ok(b) => b,
            Err(err) => {
                tracing::debug!(error = %err, "min_moe_resident calculation exceeded u64 limit");
                effective_resident
            }
        };
        if min_moe_resident < effective_resident {
            fit = evaluate_model_fitness_internal(
                model_id,
                min_moe_resident,
                num_layers,
                budget_bytes,
                valid_floor.is_none(),
            );
        }
        if matches!(fit.verdict, FitnessVerdict::Oom) {
            let shared_min_slots = s
                .num_experts_per_tok()
                .saturating_mul(2)
                .max(crate::policy::MIN_SLOTS);
            let streamed_trunk_resident = match u64::try_from(
                s.non_expert_resident_bytes()
                    .div_euclid(2)
                    .saturating_add(shared_min_slots.saturating_mul(s.expert_bundle_bytes())),
            ) {
                Ok(v) => v,
                Err(_overflow) => min_moe_resident,
            };
            if streamed_trunk_resident < min_moe_resident {
                fit = evaluate_model_fitness_internal(
                    model_id,
                    streamed_trunk_resident,
                    num_layers,
                    budget_bytes,
                    valid_floor.is_none(),
                );
                if matches!(fit.verdict, FitnessVerdict::Fit) {
                    fit.verdict = FitnessVerdict::Tight;
                }
            }
        }
    }
    if matches!(fit.verdict, FitnessVerdict::Oom)
        && let Some(floor_bytes) = valid_floor
    {
        fit = solve_fitness_at_structural_resident_floor(
            model_id,
            disk_usage_bytes,
            floor_bytes,
            spec,
            budget_bytes,
        );
    }
    if disk_usage_bytes > effective_resident || disk_usage_bytes > fit.resident_weight_bytes {
        let disk_arch = infer_fitness_archetype(model_id, disk_usage_bytes, num_layers);
        fit.capability_score = fit.capability_score.max(disk_arch.capability_score);
        if disk_usage_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES {
            fit.is_frontier = true;
        }
    }
    fit
}

/// Evaluates hardware memory fitness for `model_id` against `budget_bytes` (`0` = probe host RAM).
#[must_use]
pub fn evaluate_model_fitness(
    model_id: &str,
    weight_bytes: u64,
    num_hidden_layers: Option<usize>,
    budget_bytes: u64,
) -> ModelFitness {
    evaluate_model_fitness_internal(
        model_id,
        weight_bytes,
        num_hidden_layers,
        budget_bytes,
        true,
    )
}

fn evaluate_model_fitness_internal(
    model_id: &str,
    weight_bytes: u64,
    num_hidden_layers: Option<usize>,
    budget_bytes: u64,
    allow_heuristic_moe_floor: bool,
) -> ModelFitness {
    let lower_id = model_id.trim().to_ascii_lowercase();
    let budget_bytes = resolve_effective_fitness_budget(budget_bytes);
    let safety_margin_bytes = default_host_reserve_bytes(budget_bytes);

    let archetype = infer_fitness_archetype(&lower_id, weight_bytes, num_hidden_layers);
    if lower_id.starts_with("os/") || lower_id.starts_with("cloud:") {
        return ModelFitness {
            verdict: FitnessVerdict::Fit,
            planned_context_len: 8192,
            planned_prefill_chunk: 2048,
            resident_weight_bytes: 0,
            kv_cache_bytes: 0,
            total_planned_bytes: 0,
            available_budget_bytes: budget_bytes.saturating_sub(safety_margin_bytes),
            shortfall_bytes: 0,
            capability_score: archetype.capability_score,
            is_frontier: false,
        };
    }

    let resolved_weight_bytes = if weight_bytes > 0 {
        weight_bytes
    } else {
        archetype.default_weight_bytes
    };
    let spec = build_model_spec_from_archetype(archetype);
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: budget_bytes,
            available_budget_bytes: budget_bytes,
            device_local_budget_bytes: budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let mut target = FitTarget::for_model(&spec);
    target.target_context_len = archetype.target_context_len;
    target.resident_weight_bytes = resolved_weight_bytes;
    target.target_kv_precision = KvPrecision::Bf16;
    target.safety_margin_bytes = safety_margin_bytes;

    let initial_plan = FitPlan::solve(&profile, &spec, &target);
    let (plan, used_class_s_streaming) = if allow_heuristic_moe_floor
        && matches!(initial_plan.status, FitStatus::DoesNotFit { .. })
        && let Some(streamed_resident_bytes) =
            streamed_moe_resident_weight_floor(&lower_id, resolved_weight_bytes)
    {
        target.resident_weight_bytes = streamed_resident_bytes;
        (FitPlan::solve(&profile, &spec, &target), true)
    } else {
        (initial_plan, false)
    };

    let (verdict, shortfall_bytes) =
        map_fit_plan_to_verdict_and_shortfall(&plan, used_class_s_streaming);
    let effective_weight = weight_bytes.max(plan.resident_weight_bytes);
    ModelFitness {
        verdict,
        planned_context_len: plan.context_len,
        planned_prefill_chunk: plan.prefill_chunk,
        resident_weight_bytes: plan.resident_weight_bytes,
        kv_cache_bytes: plan.kv_cache_bytes,
        total_planned_bytes: plan.total_planned_bytes,
        available_budget_bytes: plan.available_bytes,
        shortfall_bytes,
        capability_score: archetype.capability_score,
        is_frontier: effective_weight >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES
            || archetype.default_weight_bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES,
    }
}

/// Memory budget for deciding whether a model can be **loaded now** by this process.
///
/// = memory currently available to the process (`MemAvailable`, macOS VM stats, or the iOS Jetsam
/// headroom from `os_proc_available_memory`) **plus** the weights of the model that would be
/// unloaded to make room (`resident_weight_bytes`), capped at physical RAM. Using total RAM instead
/// over-promises on phones, where the per-app limit is far below physical memory.
#[must_use]
pub fn load_budget_bytes(resident_weight_bytes: u64) -> u64 {
    crate::sys_mem::probe_host_memory().map_or(DEFAULT_FITNESS_RAM_BUDGET_BYTES, |m| {
        load_budget_from(m.total_bytes, m.available_bytes, resident_weight_bytes)
    })
}

/// Pure form of [`load_budget_bytes`] for tests.
#[must_use]
pub const fn load_budget_from(
    total_bytes: u64,
    available_bytes: u64,
    resident_weight_bytes: u64,
) -> u64 {
    let budget = available_bytes.saturating_add(resident_weight_bytes);
    let capped = if total_bytes > 0 && budget > total_bytes {
        total_bytes
    } else {
        budget
    };
    if capped < MIB { MIB } else { capped }
}

#[cfg(test)]
mod tests;
