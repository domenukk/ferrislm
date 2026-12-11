#![forbid(unsafe_code)]
//! GPU storage-binding-aware context window ladder (`[8K, 16K, 32K, 64K, 128K]`) for
//! multi-phone cluster planning.
//!
//! Ensures no device is dealt a context window whose per-layer single K/V storage buffer exceeds
//! its WebGPU/Vulkan `max_storage_binding_bytes`, selects the longest ladder step that fits
//! without adding an extra ring hop, and automatically steps down with a clear plain-English
//! advisory when cluster memory or GPU binding limits are slightly short.

use serde::{Deserialize, Serialize};

use super::{
    model_profile::{LayerStateKind, ModelShardingProfile},
    solver::{
        BYTES_PER_MIB_U64, ClusterPlanError, ClusterPlanOptions, MultiPhoneClusterPlan,
        PhoneNodeSpec, solve_multi_phone_cluster_plan,
    },
    u64_to_f64,
};

/// Standard context-window ladder steps evaluated by [`plan_context_ladder`].
pub const CONTEXT_LADDER_STEPS: [usize; 5] = [8_192, 16_384, 32_768, 65_536, 131_072];
/// Maximum context step on the standard ladder (`131,072` tokens).
pub const MAX_CONTEXT_LADDER_STEP: usize = 131_072;
/// Default WebGPU `maxStorageBufferBindingSize` floor (`128 MiB`).
pub const WEBGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES: u64 = 128 * BYTES_PER_MIB_U64;
/// Conservative mobile Vulkan `maxStorageBufferRange` tier (`256 MiB`).
pub const MOBILE_VULKAN_256MIB_BINDING_BYTES: u64 = 256 * BYTES_PER_MIB_U64;

const MIB_F64: f64 = 1_048_576.0;

/// Outcome of evaluating a single step in [`CONTEXT_LADDER_STEPS`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextLadderStepOutcome {
    /// Candidate context length in tokens.
    pub context_len: usize,
    /// Whether the fleet fits cleanly at this context length within all GPU binding limits.
    pub feasible: bool,
    /// Number of active primary pipeline stages when feasible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_pipeline_stages: Option<usize>,
    /// Number of remote sequential hops when feasible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_stage_count: Option<usize>,
    /// Plain-English reason when infeasible (e.g. binding limit or memory shortage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
}

/// Solved cluster plan selected from [`CONTEXT_LADDER_STEPS`] alongside step evaluation telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextLadderPlan {
    /// Originally requested target context window (`base_opts.context_len`).
    pub requested_context_len: usize,
    /// Final chosen context window in tokens.
    pub selected_context_len: usize,
    /// Tightest per-node GPU storage-binding context ceiling across the fleet, if any node declared
    /// `max_storage_binding_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_node_binding_max_ctx: Option<usize>,
    /// `true` when `selected_context_len < requested_context_len` due to RAM or binding limits.
    pub stepped_down: bool,
    /// `true` when `selected_context_len > requested_context_len` at zero additional active hops.
    pub promoted_without_extra_hops: bool,
    /// Ordered evaluation trace across [`CONTEXT_LADDER_STEPS`].
    pub steps: Vec<ContextLadderStepOutcome>,
    /// Concrete solved placement at `selected_context_len` (with any ladder advisory appended).
    pub plan: MultiPhoneClusterPlan,
}

/// Single per-layer GPU storage buffer binding byte size for `context_len` tokens.
///
/// Measures `K` or `V` individually for GQA, the joint latent buffer for MLA, and constant
/// recurrent state for GDN/Mamba.
#[must_use]
pub const fn single_layer_kv_binding_bytes(
    kind: LayerStateKind,
    context_len: usize,
    kv_elem_bytes: usize,
) -> u64 {
    let elem = if kv_elem_bytes == 0 { 2 } else { kv_elem_bytes } as u64;
    let ctx = context_len as u64;
    match kind {
        LayerStateKind::Mla { latent_dim } => {
            (latent_dim as u64).saturating_mul(elem).saturating_mul(ctx)
        }
        LayerStateKind::LinearRecurrent { fixed_state_bytes } => fixed_state_bytes,
        LayerStateKind::KvAttention {
            kv_heads,
            head_dim,
            sliding_window,
        } => {
            let effective_ctx = match sliding_window {
                Some(win) if win > 0 && (win as u64) < ctx => win as u64,
                _ => ctx,
            };
            (kv_heads as u64)
                .saturating_mul(head_dim as u64)
                .saturating_mul(elem)
                .saturating_mul(effective_ctx)
        }
    }
}

/// Returns `true` when every layer inside `[start, end)` fits its per-layer KV/state storage
/// binding within `max_storage_binding_bytes` at `context_len`.
#[must_use]
pub fn range_fits_storage_binding_limit(
    profile: &ModelShardingProfile,
    start: usize,
    end: usize,
    context_len: usize,
    kv_elem_bytes: usize,
    max_storage_binding_bytes: u64,
) -> bool {
    if max_storage_binding_bytes == 0 {
        return false;
    }
    let capped_end = end.min(profile.layers.len());
    for idx in start..capped_end {
        if let Some(layer) = profile.layers.get(idx)
            && single_layer_kv_binding_bytes(layer.attention_kind, context_len, kv_elem_bytes)
                > max_storage_binding_bytes
        {
            return false;
        }
    }
    true
}

/// Computes the maximum context length (in tokens) that a GPU with `max_storage_binding_bytes`
/// can host across any layer of `profile` without overflowing a single K/V storage buffer binding.
#[must_use]
pub fn max_ctx_for_binding_limit(
    profile: &ModelShardingProfile,
    max_storage_binding_bytes: u64,
    kv_elem_bytes: usize,
) -> usize {
    if max_storage_binding_bytes == 0 {
        return 0;
    }
    let elem = kv_elem_bytes.max(1) as u64;
    let model_cap = if profile.max_position_embeddings > 0 {
        profile.max_position_embeddings
    } else {
        MAX_CONTEXT_LADDER_STEP
    };
    let mut max_ctx = model_cap;
    for layer in &profile.layers {
        match layer.attention_kind {
            LayerStateKind::LinearRecurrent { fixed_state_bytes } => {
                if fixed_state_bytes > max_storage_binding_bytes {
                    return 0;
                }
            }
            LayerStateKind::Mla { latent_dim } => {
                let per_tok = (latent_dim as u64).saturating_mul(elem);
                if per_tok > 0 {
                    let allowed = u64_cap_to_usize(max_storage_binding_bytes.div_euclid(per_tok));
                    max_ctx = max_ctx.min(allowed);
                }
            }
            LayerStateKind::KvAttention {
                kv_heads,
                head_dim,
                sliding_window,
            } => {
                let per_tok = (kv_heads as u64)
                    .saturating_mul(head_dim as u64)
                    .saturating_mul(elem);
                if per_tok == 0 {
                    continue;
                }
                let raw_allowed = u64_cap_to_usize(max_storage_binding_bytes.div_euclid(per_tok));
                // A bounded sliding-window layer never allocates past `win` tokens, so if `win`
                // itself fits inside the binding limit it does not constrain global context.
                if let Some(win) = sliding_window
                    && win > 0
                    && win <= raw_allowed
                {
                    continue;
                }
                max_ctx = max_ctx.min(raw_allowed);
            }
        }
    }
    max_ctx
}

fn u64_cap_to_usize(val: u64) -> usize {
    match usize::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "clamping binding token cap to usize::MAX");
            usize::MAX
        }
    }
}

/// Evaluates [`CONTEXT_LADDER_STEPS`] (`[8_192, 16_384, 32_768, 65_536, 131_072]`) against fleet
/// RAM and per-node `max_storage_binding_bytes`:
///
/// 1. Never assigns any phone a context exceeding its `max_storage_binding_bytes`.
/// 2. Picks the longest ladder step that fits without adding an extra active pipeline stage over
///    the requested/default context.
/// 3. Automatically steps down (`128K -> 64K -> 32K -> 16K -> 8K`) with a clear plain-English
///    advisory when cluster memory or GPU storage bindings fall short of `base_opts.context_len`.
///
/// # Errors
/// Returns [`ClusterPlanError`] if input validation fails or even the lowest step cannot fit.
pub fn plan_context_ladder(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    base_opts: &ClusterPlanOptions,
) -> Result<ContextLadderPlan, ClusterPlanError> {
    let requested = base_opts.context_len.max(1);
    let kv_elem = base_opts.kv_bytes_per_elem.max(1);
    let model_cap = if profile.max_position_embeddings > 0 {
        profile.max_position_embeddings
    } else {
        MAX_CONTEXT_LADDER_STEP
    };

    let mut tightest_binding: Option<(usize, String, u64)> = None;
    for node in nodes {
        if let Some(limit_bytes) = node.max_storage_binding_bytes {
            let node_max = max_ctx_for_binding_limit(profile, limit_bytes, kv_elem);
            let replace = match tightest_binding {
                None => true,
                Some((prev_ctx, _, _)) => node_max < prev_ctx,
            };
            if replace {
                tightest_binding = Some((node_max, node.name.clone(), limit_bytes));
            }
        }
    }
    let min_node_binding_max_ctx = tightest_binding.as_ref().map(|(ctx, _, _)| *ctx);

    let mut steps = Vec::with_capacity(CONTEXT_LADDER_STEPS.len());
    let mut solved_steps: Vec<(usize, MultiPhoneClusterPlan)> = Vec::new();

    for &step_ctx in &CONTEXT_LADDER_STEPS {
        if step_ctx > model_cap {
            steps.push(ContextLadderStepOutcome {
                context_len: step_ctx,
                feasible: false,
                active_pipeline_stages: None,
                remote_stage_count: None,
                rejection_reason: Some(format!(
                    "exceeds model maximum context length ({model_cap} tokens)"
                )),
            });
            continue;
        }
        let mut step_opts = base_opts.clone();
        step_opts.context_len = step_ctx;
        match solve_multi_phone_cluster_plan(profile, nodes, &step_opts) {
            Ok(plan) => {
                steps.push(ContextLadderStepOutcome {
                    context_len: step_ctx,
                    feasible: true,
                    active_pipeline_stages: Some(plan.perf.active_pipeline_stages),
                    remote_stage_count: Some(plan.perf.remote_stage_count),
                    rejection_reason: None,
                });
                solved_steps.push((step_ctx, plan));
            }
            Err(
                ClusterPlanError::InvalidInput { .. }
                | ClusterPlanError::InvalidConfig { .. }
                | ClusterPlanError::HeadCapacityExceeded { .. }
                | ClusterPlanError::InsufficientPleDiskSpace { .. },
            ) => {
                return solve_multi_phone_cluster_plan(profile, nodes, base_opts).map(|plan| {
                    ContextLadderPlan {
                        requested_context_len: requested,
                        selected_context_len: requested,
                        min_node_binding_max_ctx,
                        stepped_down: false,
                        promoted_without_extra_hops: false,
                        steps: Vec::new(),
                        plan,
                    }
                });
            }
            Err(err) => {
                steps.push(ContextLadderStepOutcome {
                    context_len: step_ctx,
                    feasible: false,
                    active_pipeline_stages: None,
                    remote_stage_count: None,
                    rejection_reason: Some(err.to_string()),
                });
            }
        }
    }

    // If caller passed a custom non-ladder context (e.g. 4,096), include it as fallback baseline.
    let exact_requested_plan =
        if !CONTEXT_LADDER_STEPS.contains(&requested) && requested <= model_cap {
            solve_multi_phone_cluster_plan(profile, nodes, base_opts).ok_plan()
        } else {
            solved_steps
                .iter()
                .find(|(ctx, _)| *ctx == requested)
                .map(|(_, p)| p.clone())
        };

    if let Some(base_plan) = exact_requested_plan {
        let base_stages = base_plan.perf.active_pipeline_stages;
        let mut chosen_ctx = requested;
        let mut chosen_plan = base_plan;
        for (cand_ctx, cand_plan) in &solved_steps {
            if *cand_ctx > chosen_ctx && cand_plan.perf.active_pipeline_stages <= base_stages {
                chosen_ctx = *cand_ctx;
                chosen_plan = cand_plan.clone();
            }
        }
        let promoted = chosen_ctx > requested;
        return Ok(ContextLadderPlan {
            requested_context_len: requested,
            selected_context_len: chosen_ctx,
            min_node_binding_max_ctx,
            stepped_down: false,
            promoted_without_extra_hops: promoted,
            steps,
            plan: chosen_plan,
        });
    }

    // Requested context did not fit: step down to the highest feasible step `< requested`.
    if let Some((fallback_ctx, mut fallback_plan)) = solved_steps
        .into_iter()
        .rev()
        .find(|(ctx, _)| *ctx < requested)
    {
        let advisory = build_step_down_advisory(requested, fallback_ctx, tightest_binding.as_ref());
        fallback_plan.advisories.push(advisory);
        return Ok(ContextLadderPlan {
            requested_context_len: requested,
            selected_context_len: fallback_ctx,
            min_node_binding_max_ctx,
            stepped_down: true,
            promoted_without_extra_hops: false,
            steps,
            plan: fallback_plan,
        });
    }

    // Zero ladder steps succeeded — surface the exact diagnostic error for the requested context.
    let err = match solve_multi_phone_cluster_plan(profile, nodes, base_opts) {
        Ok(plan) => {
            return Ok(ContextLadderPlan {
                requested_context_len: requested,
                selected_context_len: requested,
                min_node_binding_max_ctx,
                stepped_down: false,
                promoted_without_extra_hops: false,
                steps,
                plan,
            });
        }
        Err(e) => e,
    };
    Err(err)
}

trait ResultPlanExt {
    fn ok_plan(self) -> Option<MultiPhoneClusterPlan>;
}

impl ResultPlanExt for Result<MultiPhoneClusterPlan, ClusterPlanError> {
    fn ok_plan(self) -> Option<MultiPhoneClusterPlan> {
        match self {
            Ok(plan) => Some(plan),
            Err(err) => {
                tracing::debug!(error = %err, "Requested context did not fit directly; evaluating step-down ladder");
                None
            }
        }
    }
}

fn build_step_down_advisory(
    requested: usize,
    selected: usize,
    tightest_binding: Option<&(usize, String, u64)>,
) -> String {
    if let Some((max_ctx, node_name, limit_bytes)) = tightest_binding
        && *max_ctx < requested
    {
        let limit_mib = u64_to_f64(*limit_bytes) / MIB_F64;
        return format!(
            "Reduced context window from {requested} to {selected} tokens to stay within the {limit_mib:.0} MiB GPU buffer limit on '{node_name}'."
        );
    }
    format!(
        "Reduced context window from {requested} to {selected} tokens so all model layers and KV cache fit in device memory."
    )
}
