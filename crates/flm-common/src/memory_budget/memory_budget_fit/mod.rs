//! Closed-form pre-load memory fit solver (`FitPlan`, `FitTarget`, `FitStatus`, `ExtraModel`, `docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).

mod dip;

pub use dip::{
    InitialStreamResidencyMode, LiveMemoryDipInput, LiveMemoryDipResolution,
    MIN_RECLAIMABLE_CACHE_FOR_DIP_CREDIT_BYTES, PrerouterPresence,
    RECLAIMABLE_CACHE_DIP_CREDIT_DEN, RECLAIMABLE_CACHE_DIP_CREDIT_NUM, STARTUP_DIP_TRIGGER_DEN,
    STARTUP_DIP_TRIGGER_NUM, STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH,
    STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH, SlotBudgetPolicy, StreamedPrefetchResolution,
    is_live_avail_dipped, resolve_dip_resilient_live_avail_bytes,
    resolve_post_preload_prefetch_depth,
};
use flm_config::UnitFraction;
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_PREFILL_CHUNK, GIB_BYTES, PREFILL_CHUNK_CLASS_S_MAX, PREFILL_CHUNK_CLASS_S_MIN,
    PREFILL_CHUNK_LOW_VRAM, PREFILL_CHUNK_MEDIUM_VRAM, default_host_reserve_bytes,
    derive_io_threads,
};
use crate::{
    policy::{DeviceProfile, MemoryArchitecture},
    spec::ModelSpec,
};

/// Minimum context length floor in tokens for automatic parameter fitting (`L137.B.2`).
pub const FIT_MIN_CONTEXT_LEN: usize = 512;

/// Live unified-memory headroom [`crate::host_capabilities`] withholds from the planner budget
/// when it measures live available memory (iOS, Android, simulated budgets).
pub const LIVE_UMA_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Planned anonymous working set of a non-expert trunk streamed from storage on CPU (`L170.B.2`).
///
/// Covers per-thread row-chunk staging, `BlockQ8_1` activations, norms, and logits. The streamed
/// weights themselves live in the clean OS page cache, outside the budgeted process footprint.
pub const HOST_STREAMED_TRUNK_WORKING_SET_BYTES: u64 = 128 * 1024 * 1024;

/// Candidate prefill chunk step-down ladder in tokens (`L137.B.2`).
pub const FIT_PREFILL_CHUNK_LADDER: [usize; 6] = [
    DEFAULT_PREFILL_CHUNK,
    PREFILL_CHUNK_MEDIUM_VRAM,
    PREFILL_CHUNK_LOW_VRAM,
    256,
    PREFILL_CHUNK_CLASS_S_MAX,
    PREFILL_CHUNK_CLASS_S_MIN,
];

/// Outcome of closed-form pre-load parameter fitting (`docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitStatus {
    /// Target parameters fit within available device memory without any reduction.
    Fits,
    /// Target parameters fit after stepping down context length, prefill chunk, KV precision, or expert cache slots.
    FitsReduced {
        /// Requested initial context length in tokens.
        from_context_len: usize,
        /// Fitted context length in tokens.
        to_context_len: usize,
        /// Requested initial prefill chunk size in tokens.
        from_prefill_chunk: usize,
        /// Fitted prefill chunk size in tokens.
        to_prefill_chunk: usize,
        /// Requested initial KV cache precision.
        from_kv_precision: crate::policy::KvPrecision,
        /// Fitted KV cache precision.
        to_kv_precision: crate::policy::KvPrecision,
        /// Ordered human-readable descriptions of each step-down stage applied.
        step_downs_applied: Vec<String>,
    },
    /// Model and minimum session floor exceed available device memory even at minimum parameters.
    DoesNotFit {
        /// Bytes by which the minimum required footprint exceeds `available_bytes`.
        shortfall_bytes: u64,
        /// Total minimum required bytes at the step-down floor.
        required_bytes: u64,
        /// Available device memory budget in bytes after safety margin.
        available_bytes: u64,
    },
}

/// Companion draft or sidecar model memory descriptor for [`FitPlan::solve`] (`docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ExtraModel {
    /// Resident weight footprint of the companion model in bytes.
    pub weight_bytes: u64,
    /// Per-token KV/recurrent state footprint of the companion model in bytes.
    pub kv_bytes_per_token: u64,
    /// Whether the companion model shares the base model's trunk weights (e.g. self-speculative or MTP sidecar).
    pub shares_model: bool,
}

/// Target session and residency parameters for [`FitPlan::solve`] (`docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitTarget {
    /// Desired context length in tokens before step-down.
    pub target_context_len: usize,
    /// Minimum acceptable context length in tokens (`>= 512`).
    pub min_context_len: usize,
    /// Desired prefill chunk size in tokens before step-down.
    pub target_prefill_chunk: usize,
    /// Minimum acceptable prefill chunk size in tokens (`>= 16`).
    pub min_prefill_chunk: usize,
    /// Desired KV cache precision before step-down.
    pub target_kv_precision: crate::policy::KvPrecision,
    /// Number of concurrent active sessions (`>= 1`).
    pub active_sessions: usize,
    /// Explicit resident non-expert weight bytes (when `0`, derived from `ModelSpec::non_expert_resident_bytes`).
    pub resident_weight_bytes: u64,
    /// Optional companion draft or MTP models co-resident with the primary model.
    pub extra_models: Vec<ExtraModel>,
    /// Explicit safety margin subtracted from the usable device pool in bytes.
    pub safety_margin_bytes: u64,
    /// Number of periodic SWA and recurrent context checkpoints retained per session (`L145.A.2`).
    #[serde(default)]
    pub ctx_checkpoints: usize,
    /// Number of transformer layers executed on remote layer-range peers (`L148.B.1`).
    ///
    /// Remote layers contribute zero local resident weight and zero local KV bytes; the planner
    /// scales both by `(model.layers.len() - remote_layers) / model.layers.len()`. Clamped to the
    /// model's layer count.
    #[serde(default)]
    pub remote_layers: usize,
    /// Bytes of an expert slot pool that is already allocated when the plan is solved.
    ///
    /// When set, the plan keeps the expert cache fixed at this size instead of planning a
    /// hypothetical one, so the context step-down sees the memory that is really left.
    #[serde(default)]
    pub allocated_expert_cache_bytes: Option<u64>,
}

impl Default for FitTarget {
    fn default() -> Self {
        Self {
            target_context_len: 4096,
            min_context_len: FIT_MIN_CONTEXT_LEN,
            target_prefill_chunk: DEFAULT_PREFILL_CHUNK,
            min_prefill_chunk: PREFILL_CHUNK_CLASS_S_MIN,
            target_kv_precision: crate::policy::KvPrecision::Bf16,
            active_sessions: 1,
            resident_weight_bytes: 0,
            extra_models: Vec::new(),
            safety_margin_bytes: 0,
            ctx_checkpoints: 0,
            remote_layers: 0,
            allocated_expert_cache_bytes: None,
        }
    }
}

/// Scale `bytes` by the fraction of `model` layers that stay local (`L148.B.1`).
///
/// Handles models where a subset of layers are served by remote peers.
/// With no remote layers (or a layer-less model) `bytes` is returned unchanged;
/// with every layer remote the result is zero.
#[must_use]
pub fn scale_bytes_to_local_layers(bytes: u64, model: &ModelSpec, remote_layers: usize) -> u64 {
    let total_layers = model.layers.len();
    if remote_layers == 0 || total_layers == 0 {
        return bytes;
    }
    let local_layers = total_layers.saturating_sub(remote_layers);
    let numerator = u128::from(bytes).saturating_mul(match u128::try_from(local_layers).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let denominator = u128::try_from(total_layers).map_or(1, |v| v.max(1));
    match u64::try_from(numerator.div_ceil(denominator)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }
}

impl FitTarget {
    /// Construct a default [`FitTarget`] derived from `model`'s header specification (`L137.B.2`).
    #[must_use]
    pub fn for_model(model: &ModelSpec) -> Self {
        let max_pos = model.max_position_embeddings();
        let target_context_len = if max_pos > 0 {
            max_pos.max(FIT_MIN_CONTEXT_LEN)
        } else {
            4096
        };
        let resident_weight_bytes = match u64::try_from(model.non_expert_resident_bytes()).as_ref()
        {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        };
        Self {
            target_context_len,
            resident_weight_bytes,
            ..Self::default()
        }
    }
}

/// Closed-form pre-load memory fit plan (`docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitPlan {
    /// Fit outcome (`Fits`, `FitsReduced`, or `DoesNotFit`).
    pub status: FitStatus,
    /// Planned context length in tokens.
    pub context_len: usize,
    /// Planned prefill chunk size in tokens.
    pub prefill_chunk: usize,
    /// Planned KV cache precision.
    pub kv_precision: crate::policy::KvPrecision,
    /// Planned expert cache slot pool allocation in bytes.
    pub expert_cache_bytes: u64,
    /// Planned KV + recurrent state cache allocation in bytes across active sessions.
    pub kv_cache_bytes: u64,
    /// Planned I/O staging and prefill activation scratch allocation in bytes.
    pub io_staging_bytes: u64,
    /// Host RAM reserve watermark in bytes.
    pub host_reserve_bytes: u64,
    /// Planned resident non-expert model weight bytes.
    pub resident_weight_bytes: u64,
    /// Planned companion draft/sidecar model weight + KV bytes.
    pub extra_models_bytes: u64,
    /// Sum of all planned device allocations (`resident_weight_bytes + extra_models_bytes + kv_cache_bytes + io_staging_bytes + expert_cache_bytes`).
    pub total_planned_bytes: u64,
    /// Available device-local budget in bytes after subtracting `safety_margin_bytes`.
    pub available_bytes: u64,
}

/// Compute the byte footprint of `ctx_checkpoints` periodic SWA ring and recurrent checkpoints across `active_sessions` (`L145.A.2`).
#[must_use]
pub fn compute_ctx_checkpoint_bytes(
    model: &ModelSpec,
    ctx_checkpoints: usize,
    kv_precision: crate::policy::KvPrecision,
    active_sessions: usize,
) -> u64 {
    if ctx_checkpoints == 0 {
        return 0;
    }
    let recurrent_bytes = match u64::try_from(model.recurrent_state_bytes()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let mut swa_ring_bytes = 0_u64;
    for plan in &model.layers {
        if let Some(crate::spec::AttentionSpec::Gqa(gqa)) = model.attn_cfgs.get(plan.attn_cfg.get())
            && let Some(win) = gqa.sliding_window
        {
            let win_u64 = match u64::try_from(win.get()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
            let per_tok_bytes = match u64::try_from(
                kv_precision.bytes_for_elements(kv_dim).saturating_mul(2),
            ) {
                Ok(val) => val,
                Err(err) => {
                    tracing::warn!(error = %err, kv_dim, "SWA KV per-token byte conversion overflow");
                    u64::MAX
                }
            };
            let layer_bytes = win_u64.saturating_mul(per_tok_bytes);
            swa_ring_bytes = swa_ring_bytes.saturating_add(layer_bytes);
        }
    }
    let per_ckpt = recurrent_bytes.saturating_add(swa_ring_bytes);
    let ckpts_u64 = match u64::try_from(ctx_checkpoints).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let sessions_u64 = match u64::try_from(active_sessions.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    per_ckpt
        .saturating_mul(ckpts_u64)
        .saturating_mul(sessions_u64)
}

const KV_ELEM_BYTES_F32: u64 = 4;
const KV_ELEM_BYTES_BF16: u64 = 2;
const KV_ELEM_BYTES_FP8: u64 = 1;

const fn mla_rope_elem_bytes_u64(kv_precision: crate::policy::KvPrecision) -> u64 {
    match kv_precision {
        crate::policy::KvPrecision::F32 => KV_ELEM_BYTES_F32,
        // Split-precision MLA keeps `qk_rope_head_dim` at BF16 (2 B/elem) for FP8 and WHT-KV4.
        crate::policy::KvPrecision::Bf16
        | crate::policy::KvPrecision::Fp8E4m3
        | crate::policy::KvPrecision::WhtKv4 => KV_ELEM_BYTES_BF16,
    }
}

fn mla_layer_kv_bytes_per_token(
    mla: &crate::spec::MlaSpec,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    if kv_precision == crate::policy::KvPrecision::WhtKv4 {
        let bytes =
            crate::policy::mla_wht_kv4_bytes_per_token(mla.kv_lora_rank, mla.qk_rope_head_dim);
        return match u64::try_from(bytes) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, bytes, "MLA WHT-KV4 byte conversion overflow");
                u64::MAX
            }
        };
    }
    let latent_elem_bytes = match kv_precision {
        crate::policy::KvPrecision::F32 => KV_ELEM_BYTES_F32,
        crate::policy::KvPrecision::Bf16 => KV_ELEM_BYTES_BF16,
        crate::policy::KvPrecision::Fp8E4m3 | crate::policy::KvPrecision::WhtKv4 => {
            KV_ELEM_BYTES_FP8
        }
    };
    let latent_bytes = (match u64::try_from(mla.kv_lora_rank).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
    .saturating_mul(latent_elem_bytes);
    let rope_bytes = (match u64::try_from(mla.qk_rope_head_dim).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
    .saturating_mul(mla_rope_elem_bytes_u64(kv_precision));
    latent_bytes.saturating_add(rope_bytes)
}

fn model_attention_kv_bytes_per_token(
    model: &ModelSpec,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    use crate::spec::AttentionSpec;
    let mut per_token = 0_u64;
    for plan in &model.layers {
        if let Some(attn) = model.attn_cfgs.get(plan.attn_cfg.get()) {
            let layer_bytes = match attn {
                AttentionSpec::Gqa(gqa) => {
                    let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                    let bytes = kv_precision.bytes_for_elements(kv_dim).saturating_mul(2);
                    match u64::try_from(bytes) {
                        Ok(val) => val,
                        Err(err) => {
                            tracing::warn!(error = %err, bytes, "GQA KV byte conversion overflow");
                            u64::MAX
                        }
                    }
                }
                AttentionSpec::Mla(mla) => mla_layer_kv_bytes_per_token(mla, kv_precision),
                AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => 0,
            };
            per_token = per_token.saturating_add(layer_bytes);
        }
    }
    per_token
}

fn compute_model_kv_bytes(
    model: &ModelSpec,
    context_len: usize,
    kv_precision: crate::policy::KvPrecision,
    active_sessions: usize,
    ctx_checkpoints: usize,
) -> u64 {
    let recurrent_bytes = match u64::try_from(model.recurrent_state_bytes()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let ctx_u64 = match u64::try_from(context_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let scaled_kv_bytes =
        ctx_u64.saturating_mul(model_attention_kv_bytes_per_token(model, kv_precision));
    let per_session = scaled_kv_bytes.saturating_add(recurrent_bytes);
    let sessions_u64 = match u64::try_from(active_sessions.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    let ckpt_bytes =
        compute_ctx_checkpoint_bytes(model, ctx_checkpoints, kv_precision, active_sessions);
    sessions_u64
        .saturating_mul(per_session)
        .saturating_add(ckpt_bytes)
}

fn compute_extra_models_bytes(
    extra_models: &[ExtraModel],
    resident_weight_bytes: u64,
    context_len: usize,
    active_sessions: usize,
) -> u64 {
    let ctx_u64 = match u64::try_from(context_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let sessions_u64 = match u64::try_from(active_sessions.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    let mut total = 0_u64;
    for extra in extra_models {
        let shared_full = extra.shares_model
            && resident_weight_bytes > 0
            && extra.weight_bytes >= resident_weight_bytes;
        let extra_w = if shared_full { 0 } else { extra.weight_bytes };
        let extra_kv = ctx_u64
            .saturating_mul(extra.kv_bytes_per_token)
            .saturating_mul(sessions_u64);
        total = total.saturating_add(extra_w).saturating_add(extra_kv);
    }
    total
}

fn compute_io_and_prefill_staging_bytes(
    model: &ModelSpec,
    floor_io_staging_bytes: u64,
    floor_arena_bytes: u64,
    prefill_chunk: usize,
) -> u64 {
    let hidden_u64 = match u64::try_from(model.dims.hidden_size).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let chunk_u64 = match u64::try_from(prefill_chunk).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 16,
    };
    let prefill_scratch_bytes = chunk_u64.saturating_mul(hidden_u64).saturating_mul(16);
    floor_io_staging_bytes
        .saturating_add(floor_arena_bytes)
        .saturating_add(prefill_scratch_bytes)
}

const fn kv_precision_step_down_ladder(
    start: crate::policy::KvPrecision,
) -> &'static [crate::policy::KvPrecision] {
    use crate::policy::KvPrecision;
    match start {
        KvPrecision::F32 => &[KvPrecision::F32, KvPrecision::Bf16, KvPrecision::Fp8E4m3],
        KvPrecision::Bf16 => &[KvPrecision::Bf16, KvPrecision::Fp8E4m3],
        KvPrecision::Fp8E4m3 => &[KvPrecision::Fp8E4m3],
        KvPrecision::WhtKv4 => &[KvPrecision::WhtKv4],
    }
}

struct SolvedFit {
    ctx: usize,
    chunk: usize,
    kv_precision: crate::policy::KvPrecision,
    expert_cache_bytes: u64,
    extra_models_bytes: u64,
    kv_cache_bytes: u64,
    io_staging_bytes: u64,
    total_planned_bytes: u64,
    step_downs_applied: Vec<String>,
}

impl SolvedFit {
    fn refresh(
        &mut self,
        eval_total: &impl Fn(usize, usize, crate::policy::KvPrecision, u64) -> (u64, u64, u64, u64),
    ) {
        (
            self.extra_models_bytes,
            self.kv_cache_bytes,
            self.io_staging_bytes,
            self.total_planned_bytes,
        ) = eval_total(
            self.ctx,
            self.chunk,
            self.kv_precision,
            self.expert_cache_bytes,
        );
    }
}

#[derive(Clone, Copy)]
struct StepDownLimits {
    start_ctx: usize,
    min_ctx: usize,
    max_binding_ctx: usize,
    start_chunk: usize,
    min_chunk: usize,
    start_kv: crate::policy::KvPrecision,
    start_expert: u64,
    min_expert: u64,
    total_routed_bytes: u64,
    available_bytes: u64,
    discrete_low_vram: bool,
    streaming_moe: bool,
}

fn max_single_layer_kv_bytes_per_token(
    model: &ModelSpec,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    use crate::spec::AttentionSpec;
    let mut max_per_token = 0_u64;
    for plan in &model.layers {
        if let Some(attn) = model.attn_cfgs.get(plan.attn_cfg.get()) {
            let per_token = match attn {
                AttentionSpec::Gqa(gqa) => {
                    let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                    match u64::try_from(kv_precision.bytes_for_elements(kv_dim)).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }
                }
                AttentionSpec::Mla(mla) => mla_layer_kv_bytes_per_token(mla, kv_precision),
                AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => 0,
            };
            max_per_token = max_per_token.max(per_token);
        }
    }
    max_per_token
}

/// Budgets below this are tight (phone-class) for the MoE step-down ladder.
const TIGHT_FIT_BUDGET_BYTES: u64 = 2_400 * 1024 * 1024;

/// Context window the MoE ladder protects on budgets of at least [`TIGHT_FIT_BUDGET_BYTES`].
const ROOMY_BUDGET_CONTEXT_FLOOR: usize = 8192;

/// Context windows, largest first, the MoE ladder protects on tight budgets when the model's KV for
/// that window is cheap (see [`TIGHT_BUDGET_CONTEXT_KV_SHARE_SHIFT`]).
const TIGHT_BUDGET_CONTEXT_FLOORS: [usize; 2] = [8192, 4096];

/// Context window the MoE ladder protects on tight budgets when no larger floor is cheap enough.
const TIGHT_BUDGET_MIN_CONTEXT_FLOOR: usize = 2048;

/// A tight-budget context floor is cheap when its KV takes at most `budget >> 3` (one eighth).
const TIGHT_BUDGET_CONTEXT_KV_SHARE_SHIFT: u32 = 3;

/// Context window the MoE ladder keeps before trimming expert cache slots, per model.
///
/// Roomy budgets keep [`ROOMY_BUDGET_CONTEXT_FLOOR`]. Tight budgets keep the largest of
/// [`TIGHT_BUDGET_CONTEXT_FLOORS`] whose KV (`floor_kv_bytes`, this model's cost for that many
/// tokens) fits in an eighth of the budget, else [`TIGHT_BUDGET_MIN_CONTEXT_FLOOR`]. Models with
/// mostly linear attention therefore keep a usable agent context on phones, while KV-heavy models
/// keep their expert slots.
fn healthy_context_floor(available_bytes: u64, floor_kv_bytes: impl Fn(usize) -> u64) -> usize {
    if available_bytes >= TIGHT_FIT_BUDGET_BYTES {
        return ROOMY_BUDGET_CONTEXT_FLOOR;
    }
    let cheap_kv_bytes = available_bytes >> TIGHT_BUDGET_CONTEXT_KV_SHARE_SHIFT;
    TIGHT_BUDGET_CONTEXT_FLOORS
        .into_iter()
        .find(|&floor| floor_kv_bytes(floor) <= cheap_kv_bytes)
        .unwrap_or(TIGHT_BUDGET_MIN_CONTEXT_FLOOR)
}

/// Returns the healthy protected context token floor for `model` under `available_bytes`,
/// capped at the model's trained context length.
#[must_use]
pub fn context_floor_tokens(
    model: &ModelSpec,
    available_bytes: u64,
    kv_precision: crate::policy::KvPrecision,
) -> usize {
    let kv_bytes = |tokens: usize| compute_model_kv_bytes(model, tokens, kv_precision, 1, 0);
    let base_kv_bytes = kv_bytes(0);
    let floor = healthy_context_floor(available_bytes, |tokens| {
        kv_bytes(tokens).saturating_sub(base_kv_bytes)
    });
    let max_positions = model.max_position_embeddings();
    if max_positions > 0 {
        floor.min(max_positions.max(FIT_MIN_CONTEXT_LEN))
    } else {
        floor
    }
}

/// Attention-KV bytes of one session at the context window the MoE ladder protects for `model`.
///
/// The window is `healthy_context_floor` for an `available_bytes` budget, capped at the model's
/// trained context. Recurrent state is excluded; the feasibility floor already counts it.
///
/// The expert slot pool is allocated before the mount plan is solved. Reserving this first keeps
/// the plan from crushing the context to fit next to a pool that already holds the memory.
#[must_use]
pub fn context_floor_reserve_bytes(
    model: &ModelSpec,
    available_bytes: u64,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    let kv_bytes = |tokens: usize| compute_model_kv_bytes(model, tokens, kv_precision, 1, 0);
    let base_kv_bytes = kv_bytes(0);
    let tokens = context_floor_tokens(model, available_bytes, kv_precision);
    kv_bytes(tokens).saturating_sub(base_kv_bytes)
}

/// Runtime GPU prefill scratch and decode workspace headroom (`128 MiB`) withheld when
/// trimming soft expert cache slots on tight unified or sub-4 GiB discrete VRAM budgets.
const RUNTIME_SCRATCH_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;

/// Dedicated discrete VRAM ceiling (`4 GiB`, e.g. `AMD Radeon PRO W6400` `3.98 GiB`) at or
/// below which streaming MoE prefill chunks step down from `2048` to `1024` and soft expert
/// slot trimming preserves [`RUNTIME_SCRATCH_HEADROOM_BYTES`].
const DISCRETE_LOW_VRAM_BUDGET_BYTES: u64 = 4 * GIB_BYTES;

fn trim_expert_cache_to_fit(
    expert_cache_bytes: u64,
    limits: StepDownLimits,
    total_planned_bytes: u64,
    model: &ModelSpec,
) -> u64 {
    let available_bytes = limits.available_bytes;
    let min_expert = limits.min_expert;
    let non_expert_total = total_planned_bytes.saturating_sub(expert_cache_bytes);
    let bundle_u64 = u64::try_from(model.expert_bundle_bytes()).map_or(1, |v| v.max(1));
    let runtime_scratch_headroom =
        if available_bytes < TIGHT_FIT_BUDGET_BYTES || limits.discrete_low_vram {
            RUNTIME_SCRATCH_HEADROOM_BYTES
        } else {
            0
        };
    let target_avail = available_bytes.saturating_sub(runtime_scratch_headroom);
    if target_avail > non_expert_total {
        let headroom = target_avail.saturating_sub(non_expert_total);
        headroom
            .saturating_sub(headroom % bundle_u64)
            .clamp(min_expert, expert_cache_bytes)
    } else if available_bytes > non_expert_total {
        let headroom = available_bytes.saturating_sub(non_expert_total);
        headroom
            .saturating_sub(headroom % bundle_u64)
            .clamp(min_expert, expert_cache_bytes)
    } else {
        min_expert
    }
}

fn apply_moe_healthy_floor_step_down(
    solved: &mut SolvedFit,
    limits: StepDownLimits,
    model: &ModelSpec,
    eval_total: &impl Fn(usize, usize, crate::policy::KvPrecision, u64) -> (u64, u64, u64, u64),
) {
    let available_bytes = limits.available_bytes;
    let base_kv_bytes = eval_total(
        0,
        limits.min_chunk,
        solved.kv_precision,
        solved.expert_cache_bytes,
    )
    .1;
    let target_floor = healthy_context_floor(available_bytes, |floor| {
        eval_total(
            floor,
            solved.chunk.min(floor),
            solved.kv_precision,
            solved.expert_cache_bytes,
        )
        .1
        .saturating_sub(base_kv_bytes)
    });
    let healthy_ctx_floor = target_floor.clamp(limits.min_ctx, limits.start_ctx);
    let healthy_chunk_floor = PREFILL_CHUNK_LOW_VRAM.min(solved.ctx).max(limits.min_chunk);
    while (eval_total(
        solved.ctx,
        solved
            .chunk
            .min(PREFILL_CHUNK_LOW_VRAM)
            .min(solved.ctx)
            .max(limits.min_chunk),
        solved.kv_precision,
        solved.expert_cache_bytes,
    )
    .3 > available_bytes
        || solved.ctx > limits.max_binding_ctx)
        && solved.ctx > healthy_ctx_floor
    {
        let next_ctx = (solved.ctx >> 1).max(healthy_ctx_floor);
        if next_ctx == solved.ctx {
            break;
        }
        solved.ctx = next_ctx;
    }
    let is_streaming_tight_discrete = limits.discrete_low_vram
        && (limits.streaming_moe
            || (limits.total_routed_bytes > 0
                && solved.expert_cache_bytes < limits.total_routed_bytes));
    let chunk_cap = if is_streaming_tight_discrete {
        PREFILL_CHUNK_MEDIUM_VRAM.min(solved.ctx)
    } else {
        solved.ctx
    };
    solved.chunk = solved.chunk.min(chunk_cap).max(limits.min_chunk);
    solved.refresh(eval_total);
    if solved.total_planned_bytes > available_bytes && solved.chunk > healthy_chunk_floor {
        let floor = PREFILL_CHUNK_LOW_VRAM.min(solved.ctx).max(limits.min_chunk);
        for &cand in &FIT_PREFILL_CHUNK_LADDER {
            let bounded = cand.clamp(floor, solved.ctx.max(floor));
            if bounded < solved.chunk {
                solved.chunk = bounded;
                solved.refresh(eval_total);
                if solved.total_planned_bytes <= available_bytes {
                    break;
                }
            }
        }
    }
    let needs_expert_trim = solved.total_planned_bytes > available_bytes
        || (limits.discrete_low_vram
            && solved
                .total_planned_bytes
                .saturating_add(RUNTIME_SCRATCH_HEADROOM_BYTES)
                > available_bytes);
    if needs_expert_trim && solved.expert_cache_bytes > limits.min_expert {
        solved.expert_cache_bytes = trim_expert_cache_to_fit(
            solved.expert_cache_bytes,
            limits,
            solved.total_planned_bytes,
            model,
        );
        solved.refresh(eval_total);
    }
    if solved.total_planned_bytes > available_bytes {
        let chunk_floor =
            PREFILL_CHUNK_CLASS_S_MAX.clamp(limits.min_chunk, solved.ctx.max(limits.min_chunk));
        for &cand in &FIT_PREFILL_CHUNK_LADDER {
            let bounded = cand.clamp(chunk_floor, solved.ctx.max(chunk_floor));
            if bounded < solved.chunk {
                solved.chunk = bounded;
                solved.refresh(eval_total);
                if solved.total_planned_bytes <= available_bytes {
                    break;
                }
            }
        }
    }
}

fn apply_step_down_ladder(
    limits: StepDownLimits,
    model: &ModelSpec,
    eval_total: &impl Fn(usize, usize, crate::policy::KvPrecision, u64) -> (u64, u64, u64, u64),
) -> SolvedFit {
    let mut solved = SolvedFit {
        ctx: limits.start_ctx,
        chunk: limits.start_chunk,
        kv_precision: limits.start_kv,
        expert_cache_bytes: limits.start_expert,
        extra_models_bytes: 0,
        kv_cache_bytes: 0,
        io_staging_bytes: 0,
        total_planned_bytes: 0,
        step_downs_applied: Vec::new(),
    };
    solved.refresh(eval_total);
    let before_ctx = solved.ctx;
    let before_chunk = solved.chunk;
    let before_expert = solved.expert_cache_bytes;
    let min_ctx = limits.min_ctx;
    let min_chunk = limits.min_chunk;
    let available_bytes = limits.available_bytes;

    // For MoE models, preserve `healthy_context_floor` (attention-only KV cost) and a healthy
    // (<= 512, untouched below that) prefill chunk while trimming soft expert cache slots.
    // Once the expert pool reaches its floor (including floor-clamped or pre-allocated pools)
    // and the plan is still over budget, step `prefill_chunk` down to the `Class S` maximum
    // (64) before crushing `context_len` below `healthy_context_floor`.
    if !model.is_dense() {
        apply_moe_healthy_floor_step_down(&mut solved, limits, model, eval_total);
    }

    while (solved.total_planned_bytes > available_bytes || solved.ctx > limits.max_binding_ctx)
        && solved.ctx > min_ctx
    {
        let next_ctx = (solved.ctx >> 1).max(min_ctx);
        if next_ctx == solved.ctx {
            break;
        }
        solved.ctx = next_ctx;
        solved.chunk = solved.chunk.min(solved.ctx).max(min_chunk);
        solved.refresh(eval_total);
    }
    if solved.ctx != before_ctx {
        solved
            .step_downs_applied
            .push(format!("context_len: {before_ctx} -> {}", solved.ctx));
    }

    if solved.total_planned_bytes > available_bytes && solved.chunk > min_chunk {
        for &cand in &FIT_PREFILL_CHUNK_LADDER {
            let bounded = cand.clamp(min_chunk, solved.ctx);
            if bounded < solved.chunk {
                solved.chunk = bounded;
                solved.refresh(eval_total);
                if solved.total_planned_bytes <= available_bytes {
                    break;
                }
            }
        }
        if solved.total_planned_bytes > available_bytes && solved.chunk > min_chunk {
            solved.chunk = min_chunk;
            solved.refresh(eval_total);
        }
    }
    if solved.chunk != before_chunk {
        solved
            .step_downs_applied
            .push(format!("prefill_chunk: {before_chunk} -> {}", solved.chunk));
    }

    step_down_kv_and_expert(&mut solved, limits, before_expert, model, eval_total);
    solved
}

fn step_down_kv_and_expert(
    solved: &mut SolvedFit,
    limits: StepDownLimits,
    before_expert: u64,
    model: &ModelSpec,
    eval_total: &impl Fn(usize, usize, crate::policy::KvPrecision, u64) -> (u64, u64, u64, u64),
) {
    let available_bytes = limits.available_bytes;
    if solved.total_planned_bytes > available_bytes {
        let before_kv = solved.kv_precision;
        for &cand_kv in kv_precision_step_down_ladder(limits.start_kv) {
            if cand_kv != solved.kv_precision {
                solved.kv_precision = cand_kv;
                solved.refresh(eval_total);
                if solved.total_planned_bytes <= available_bytes {
                    break;
                }
            }
        }
        if solved.kv_precision != before_kv {
            solved.step_downs_applied.push(format!(
                "kv_precision: {before_kv:?} -> {:?}",
                solved.kv_precision
            ));
        }
    }

    let needs_expert_trim = solved.total_planned_bytes > available_bytes
        || (limits.discrete_low_vram
            && solved
                .total_planned_bytes
                .saturating_add(RUNTIME_SCRATCH_HEADROOM_BYTES)
                > available_bytes);
    if needs_expert_trim && solved.expert_cache_bytes > limits.min_expert {
        solved.expert_cache_bytes = trim_expert_cache_to_fit(
            solved.expert_cache_bytes,
            limits,
            solved.total_planned_bytes,
            model,
        );
        solved.refresh(eval_total);
    }
    if solved.expert_cache_bytes != before_expert {
        solved.step_downs_applied.push(format!(
            "expert_cache_bytes: {before_expert} -> {}",
            solved.expert_cache_bytes
        ));
    }
}

fn derive_step_down_limits(
    profile: &DeviceProfile,
    target: &FitTarget,
    model: &ModelSpec,
    available_bytes: u64,
    resident_weight_bytes: u64,
    min_slots_bytes: u64,
) -> StepDownLimits {
    let min_ctx = target
        .min_context_len
        .max(FIT_MIN_CONTEXT_LEN)
        .min(target.target_context_len.max(FIT_MIN_CONTEXT_LEN));
    let start_ctx = target.target_context_len.max(min_ctx);
    let start_kv = target.target_kv_precision;
    let max_kv_per_token = max_single_layer_kv_bytes_per_token(model, start_kv);
    let max_binding_ctx = if profile.limits.max_storage_buffer_range > 0 && max_kv_per_token > 0 {
        usize::try_from(
            profile
                .limits
                .max_storage_buffer_range
                .div_euclid(max_kv_per_token),
        )
        .map_or(usize::MAX, |v| v.max(FIT_MIN_CONTEXT_LEN))
    } else {
        usize::MAX
    };
    let min_chunk = target
        .min_prefill_chunk
        .max(PREFILL_CHUNK_CLASS_S_MIN)
        .min(target.target_prefill_chunk.max(PREFILL_CHUNK_CLASS_S_MIN))
        .min(min_ctx);
    let start_chunk = target.target_prefill_chunk.max(min_chunk).min(start_ctx);
    let total_routed_bytes = if model.is_dense() {
        0_u64
    } else {
        (match u64::try_from(model.total_routed_experts()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .saturating_mul(match u64::try_from(model.expert_bundle_bytes()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
    };
    let (start_expert, min_expert) = if model.is_dense() {
        (0_u64, 0_u64)
    } else if let Some(allocated) = target.allocated_expert_cache_bytes {
        (allocated, allocated)
    } else {
        let unpressured = UnitFraction::DEFAULT
            .scale_bytes(available_bytes)
            .clamp(min_slots_bytes, total_routed_bytes.max(min_slots_bytes));
        (unpressured, min_slots_bytes)
    };
    let discrete_low_vram = matches!(profile.memory.architecture, MemoryArchitecture::Discrete)
        && (available_bytes <= DISCRETE_LOW_VRAM_BUDGET_BYTES
            || profile.memory.effective_device_local_budget_bytes()
                <= DISCRETE_LOW_VRAM_BUDGET_BYTES);
    let streaming_moe = !model.is_dense()
        && (resident_weight_bytes.saturating_add(total_routed_bytes) > available_bytes
            || target
                .allocated_expert_cache_bytes
                .is_some_and(|allocated| allocated < total_routed_bytes));
    StepDownLimits {
        start_ctx,
        min_ctx,
        max_binding_ctx,
        start_chunk,
        min_chunk,
        start_kv,
        start_expert,
        min_expert,
        total_routed_bytes,
        available_bytes,
        discrete_low_vram,
        streaming_moe,
    }
}

fn build_fit_status(solved: &mut SolvedFit, limits: StepDownLimits) -> FitStatus {
    let available_bytes = limits.available_bytes;
    if solved.total_planned_bytes > available_bytes {
        FitStatus::DoesNotFit {
            shortfall_bytes: solved.total_planned_bytes.saturating_sub(available_bytes),
            required_bytes: solved.total_planned_bytes,
            available_bytes,
        }
    } else if solved.step_downs_applied.is_empty()
        && solved.ctx == limits.start_ctx
        && solved.chunk == limits.start_chunk
        && solved.kv_precision == limits.start_kv
    {
        FitStatus::Fits
    } else {
        FitStatus::FitsReduced {
            from_context_len: limits.start_ctx,
            to_context_len: solved.ctx,
            from_prefill_chunk: limits.start_chunk,
            to_prefill_chunk: solved.chunk,
            from_kv_precision: limits.start_kv,
            to_kv_precision: solved.kv_precision,
            step_downs_applied: std::mem::take(&mut solved.step_downs_applied),
        }
    }
}

impl FitPlan {
    /// Solve a closed-form pre-load [`FitPlan`] from device memory, model specification, and target parameters (`docs/design/llama_cpp_parity.md` §3.7, `L137.B.2`).
    #[must_use]
    pub fn solve(profile: &DeviceProfile, model: &ModelSpec, target: &FitTarget) -> Self {
        let host_reserve_bytes = default_host_reserve_bytes(profile.memory.total_ram_bytes);
        let dev_local = profile.memory.effective_device_local_budget_bytes();
        let avail_budget = profile.memory.available_budget_bytes;
        let raw_free_bytes = if avail_budget > 0 {
            dev_local.min(avail_budget)
        } else {
            dev_local
        };
        let available_bytes = raw_free_bytes.saturating_sub(target.safety_margin_bytes);
        let active_sessions = target.active_sessions.max(1);
        let min_ctx = target
            .min_context_len
            .max(FIT_MIN_CONTEXT_LEN)
            .min(target.target_context_len.max(FIT_MIN_CONTEXT_LEN));
        let start_ctx = target.target_context_len.max(min_ctx);

        let shape = crate::policy::SessionShape {
            max_context_tokens: start_ctx,
            batch_size: 1,
            active_sessions,
            expected_query_count: 1,
        };
        let floor =
            crate::policy::compute_feasibility_floor(model, &shape, derive_io_threads(profile));
        let full_resident_weight_bytes = if target.resident_weight_bytes > 0 {
            target.resident_weight_bytes
        } else {
            floor.non_expert_resident_bytes
        };
        let resident_weight_bytes =
            scale_bytes_to_local_layers(full_resident_weight_bytes, model, target.remote_layers);
        let limits = derive_step_down_limits(
            profile,
            target,
            model,
            available_bytes,
            resident_weight_bytes,
            floor.min_slots_bytes,
        );

        let eval_total = |c_ctx: usize,
                          c_chunk: usize,
                          c_kv: crate::policy::KvPrecision,
                          c_expert: u64| {
            let extra_b = compute_extra_models_bytes(
                &target.extra_models,
                resident_weight_bytes,
                c_ctx,
                active_sessions,
            );
            let kv_b = scale_bytes_to_local_layers(
                compute_model_kv_bytes(model, c_ctx, c_kv, active_sessions, target.ctx_checkpoints),
                model,
                target.remote_layers,
            );
            let io_b = compute_io_and_prefill_staging_bytes(
                model,
                floor.io_staging_bytes,
                floor.activation_arena_bytes,
                c_chunk,
            );
            let total = resident_weight_bytes
                .saturating_add(extra_b)
                .saturating_add(kv_b)
                .saturating_add(io_b)
                .saturating_add(c_expert);
            (extra_b, kv_b, io_b, total)
        };

        let mut solved = apply_step_down_ladder(limits, model, &eval_total);
        let status = build_fit_status(&mut solved, limits);

        Self {
            status,
            context_len: solved.ctx,
            prefill_chunk: solved.chunk,
            kv_precision: solved.kv_precision,
            expert_cache_bytes: solved.expert_cache_bytes,
            kv_cache_bytes: solved.kv_cache_bytes,
            io_staging_bytes: solved.io_staging_bytes,
            host_reserve_bytes,
            resident_weight_bytes,
            extra_models_bytes: solved.extra_models_bytes,
            total_planned_bytes: solved.total_planned_bytes,
            available_bytes,
        }
    }
}

#[cfg(test)]
mod tests;
