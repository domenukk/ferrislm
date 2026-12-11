#![forbid(unsafe_code)]
//! Dynamic-programming stage solver, fewest-hops stage selection, and crash/browser cap helpers.

use flm_config::placement::LayerRangeSpec;

use super::{
    ctx_ladder::{max_ctx_for_binding_limit, range_fits_storage_binding_limit},
    load_guard::{PostCrashShareDecision, compute_post_crash_pledge_cap},
    model_profile::ModelShardingProfile,
    perf::{GIB_F64, build_insufficient_memory_error, bytes_to_compute_ms},
    ple_placement::{
        build_ple_disk_error, node_has_disk_for, place_ple_table, required_stage_disk_bytes,
    },
    solver::{ClusterPlanError, ClusterPlanOptions, HeadRoleMode, LayerPrefixSums, PhoneNodeSpec},
    u64_to_f64,
};

const BOTTLENECK_TIE_TOLERANCE: f64 = 1.02;
/// Per-phone comfortable memory utilization ceiling (`80%`) when packing onto fewest ring hops so
/// active phones retain >= 20% OS/LMK safety headroom whenever additional fleet phones are free.
const MINIMIZE_HOPS_COMFORT_UTIL_CAP: f64 = 0.80;
const DP_COST_EPSILON: f64 = 1e-9;
const DP_BALANCE_EPSILON: f64 = 1e-9;
const DP_SSBO_EPSILON: f64 = 1e-9;
/// Cap on `max_storage_binding_bytes` used for DP tie-break scoring (`64 GiB`) so uncapped
/// desktop peers compare cleanly against mobile Vulkan limits without `f64` precision loss.
const MAX_SSBO_SCORE_CAP_BYTES: u64 = 64 * 1_073_741_824;

#[derive(Clone, Copy)]
pub(super) struct DpConstraints {
    pub(super) enforce_disk: bool,
    pub(super) enforce_binding: bool,
}

#[derive(Clone, Copy)]
pub(super) struct HeadStageBudget {
    pub(super) fixed_weights: u64,
    pub(super) active_read: u64,
}

#[derive(Clone, Copy)]
struct DpCandidateScore {
    cost: f64,
    balance: f64,
    peak_util: f64,
    ssbo_score: f64,
}

pub(super) struct MtpSolveContext<'a> {
    pub(super) profile: &'a ModelShardingProfile,
    pub(super) nodes: &'a [PhoneNodeSpec],
    pub(super) stage_node_indices: &'a [usize],
    pub(super) psum: &'a LayerPrefixSums,
    pub(super) opts: &'a ClusterPlanOptions,
    pub(super) head_fixed_weights: u64,
    pub(super) head_active_read: u64,
    pub(super) head_weights_with_mtp: u64,
    pub(super) has_mtp: bool,
    pub(super) coord_fits_mtp: bool,
}

struct SolveMtpOutcome {
    ranges: Vec<LayerRangeSpec>,
    mtp_enabled: bool,
    head_weights: u64,
}

/// Applies mobile browser tab ceilings and `compute_post_crash_pledge_cap` to produce effective
/// per-node specs plus human-readable advisories.
pub(super) fn apply_crash_and_browser_caps(
    profile: &ModelShardingProfile,
    raw_nodes: &[PhoneNodeSpec],
    opts: &ClusterPlanOptions,
) -> (Vec<PhoneNodeSpec>, Vec<usize>, Vec<String>) {
    let min_layer_bytes = match profile.layers.iter().map(|l| l.resident_weight_bytes).min() {
        Some(bytes) => bytes.max(1),
        None => 1,
    };
    let mut effective = Vec::with_capacity(raw_nodes.len());
    let mut excluded_indices = Vec::new();
    let mut advisories = Vec::new();

    for (idx, orig) in raw_nodes.iter().enumerate() {
        let mut node = orig.clone();
        let capped = orig.browser_and_pledge_capped_ram_bytes();
        if let Some(browser) = orig.is_mobile_browser
            && capped < orig.usable_ram_bytes
        {
            let cap_gib = u64_to_f64(capped) / GIB_F64;
            advisories.push(format!(
                "Capped browser peer '{}' memory share at {cap_gib:.2} GiB ({browser:?} tab limit).",
                orig.name
            ));
        }
        if orig.prior_load_deaths > 0 {
            let layer_budget = capped.saturating_sub(opts.runtime_overhead_bytes_per_node);
            let est_layers = match usize::try_from(layer_budget.div_euclid(min_layer_bytes)) {
                Ok(count) => count,
                Err(_overflow) => usize::MAX,
            };
            match compute_post_crash_pledge_cap(
                est_layers,
                min_layer_bytes,
                layer_budget,
                orig.prior_load_deaths,
            ) {
                PostCrashShareDecision::Unchanged => {
                    node.usable_ram_bytes = capped;
                }
                PostCrashShareDecision::ReducedBytes(reduced_layer_bytes) => {
                    let with_overhead = reduced_layer_bytes
                        .saturating_add(opts.runtime_overhead_bytes_per_node)
                        .min(capped);
                    node.usable_ram_bytes = with_overhead;
                    node.safe_pledge_cap_bytes = Some(with_overhead);
                    let cap_gib = u64_to_f64(with_overhead) / GIB_F64;
                    advisories.push(format!(
                        "Halved memory share on '{}' to {cap_gib:.2} GiB after a prior interrupted model load.",
                        orig.name
                    ));
                }
                PostCrashShareDecision::ExcludeWorker => {
                    node.usable_ram_bytes = 0;
                    node.is_head_candidate = false;
                    excluded_indices.push(idx);
                    advisories.push(format!(
                        "Left '{}' out as an ask-only spare after {} interrupted model loads.",
                        orig.name, orig.prior_load_deaths
                    ));
                }
            }
        } else {
            node.usable_ram_bytes = capped;
        }
        effective.push(node);
    }
    (effective, excluded_indices, advisories)
}

fn try_solve_dp_or_diagnose(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    stage_node_indices: &[usize],
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
    head_budget: HeadStageBudget,
    advisories: &mut Vec<String>,
) -> Result<Vec<LayerRangeSpec>, ClusterPlanError> {
    let binding_only = DpConstraints {
        enforce_disk: false,
        enforce_binding: true,
    };
    let strict = DpConstraints {
        enforce_disk: true,
        enforce_binding: true,
    };

    if profile.ple_table_bytes > 0
        && nodes.iter().any(|n| n.free_disk_bytes.is_some())
        && let Some(mut raw_ranges) = solve_stage_ranges_dp(
            profile,
            nodes,
            stage_node_indices,
            psum,
            opts,
            head_budget,
            binding_only,
        )
    {
        match place_ple_table(
            profile,
            nodes,
            stage_node_indices,
            &mut raw_ranges,
            psum,
            opts,
            head_budget.fixed_weights,
        ) {
            Ok(ple_notes) => {
                advisories.extend(ple_notes);
                return Ok(raw_ranges);
            }
            Err(nudge_err) => {
                tracing::debug!(error = %nudge_err, "Adjacent PLE boundary nudge insufficient; running disk-constrained DP");
            }
        }
        if let Some(disk_ranges) = solve_stage_ranges_dp(
            profile,
            nodes,
            stage_node_indices,
            psum,
            opts,
            head_budget,
            strict,
        ) {
            let ple_gib = u64_to_f64(profile.ple_table_bytes) / GIB_F64;
            advisories.push(format!(
                "Placed per_layer_token_embd ({ple_gib:.1} GiB) on a device with sufficient free storage."
            ));
            return Ok(disk_ranges);
        }
        let mut min_ple_layer_bytes = u64::MAX;
        for &idx in &profile.ple_layers {
            if let Some(layer) = profile.layers.get(idx) {
                min_ple_layer_bytes = min_ple_layer_bytes.min(layer.resident_weight_bytes);
            }
        }
        if min_ple_layer_bytes == u64::MAX {
            min_ple_layer_bytes = 0;
        }
        return Err(build_ple_disk_error(
            profile,
            nodes,
            profile.ple_table_bytes.saturating_add(min_ple_layer_bytes),
        ));
    }

    if let Some(ranges) = solve_stage_ranges_dp(
        profile,
        nodes,
        stage_node_indices,
        psum,
        opts,
        head_budget,
        strict,
    ) {
        return Ok(ranges);
    }

    let ram_only = DpConstraints {
        enforce_disk: false,
        enforce_binding: false,
    };
    if nodes.iter().any(|n| n.max_storage_binding_bytes.is_some())
        && solve_stage_ranges_dp(
            profile,
            nodes,
            stage_node_indices,
            psum,
            opts,
            head_budget,
            ram_only,
        )
        .is_some()
    {
        let kv_elem = opts.kv_bytes_per_elem.max(1);
        let mut max_supported = usize::MAX;
        for node in nodes {
            if let Some(limit) = node.max_storage_binding_bytes {
                max_supported =
                    max_supported.min(max_ctx_for_binding_limit(profile, limit, kv_elem));
            }
        }
        if max_supported == usize::MAX {
            max_supported = 0;
        }
        return Err(ClusterPlanError::StorageBindingExceeded {
            requested_context_len: opts.context_len,
            max_supported_context_len: max_supported,
            message: format!(
                "context length {} exceeds GPU storage buffer binding limit across cluster devices (maximum supported context: {max_supported} tokens)",
                opts.context_len
            ),
        });
    }

    Err(build_insufficient_memory_error(profile, nodes, psum, opts))
}

pub(super) fn solve_with_mtp_and_ple(
    ctx: &MtpSolveContext<'_>,
    advisories: &mut Vec<String>,
) -> Result<(Vec<LayerRangeSpec>, bool, u64), ClusterPlanError> {
    let base_head = HeadStageBudget {
        fixed_weights: ctx.head_fixed_weights,
        active_read: ctx.head_active_read,
    };
    let mtp_head = HeadStageBudget {
        fixed_weights: ctx.head_weights_with_mtp,
        active_read: ctx.head_active_read,
    };
    let outcome = if !ctx.has_mtp {
        let ranges = try_solve_dp_or_diagnose(
            ctx.profile,
            ctx.nodes,
            ctx.stage_node_indices,
            ctx.psum,
            ctx.opts,
            base_head,
            advisories,
        )?;
        SolveMtpOutcome {
            ranges,
            mtp_enabled: false,
            head_weights: ctx.head_fixed_weights,
        }
    } else if ctx.opts.head_mode == HeadRoleMode::CoordinatorOnly {
        let ranges = try_solve_dp_or_diagnose(
            ctx.profile,
            ctx.nodes,
            ctx.stage_node_indices,
            ctx.psum,
            ctx.opts,
            base_head,
            advisories,
        )?;
        let head_weights = if ctx.coord_fits_mtp {
            ctx.head_weights_with_mtp
        } else {
            ctx.head_fixed_weights
        };
        SolveMtpOutcome {
            ranges,
            mtp_enabled: ctx.coord_fits_mtp,
            head_weights,
        }
    } else {
        let mut mtp_notes = Vec::new();
        match try_solve_dp_or_diagnose(
            ctx.profile,
            ctx.nodes,
            ctx.stage_node_indices,
            ctx.psum,
            ctx.opts,
            mtp_head,
            &mut mtp_notes,
        ) {
            Ok(ranges) => {
                advisories.extend(mtp_notes);
                SolveMtpOutcome {
                    ranges,
                    mtp_enabled: true,
                    head_weights: ctx.head_weights_with_mtp,
                }
            }
            Err(ClusterPlanError::InsufficientClusterMemory { .. }) => {
                let ranges = try_solve_dp_or_diagnose(
                    ctx.profile,
                    ctx.nodes,
                    ctx.stage_node_indices,
                    ctx.psum,
                    ctx.opts,
                    base_head,
                    advisories,
                )?;
                SolveMtpOutcome {
                    ranges,
                    mtp_enabled: false,
                    head_weights: ctx.head_fixed_weights,
                }
            }
            Err(other) => return Err(other),
        }
    };
    Ok((outcome.ranges, outcome.mtp_enabled, outcome.head_weights))
}

fn node_ssbo_score_per_layer(node: &PhoneNodeSpec) -> f64 {
    let eff = match node.max_storage_binding_bytes {
        Some(limit) => limit.min(MAX_SSBO_SCORE_CAP_BYTES),
        None => MAX_SSBO_SCORE_CAP_BYTES,
    };
    u64_to_f64(eff) / GIB_F64
}

fn is_better_dp_candidate(
    cand: DpCandidateScore,
    best: DpCandidateScore,
    prefer_comfortable_util: bool,
) -> bool {
    if prefer_comfortable_util {
        let cand_comfy = cand.peak_util <= MINIMIZE_HOPS_COMFORT_UTIL_CAP;
        let best_comfy = best.peak_util <= MINIMIZE_HOPS_COMFORT_UTIL_CAP;
        if cand_comfy != best_comfy {
            return cand_comfy;
        }
    }
    if cand.cost + DP_COST_EPSILON < best.cost {
        return true;
    }
    if (cand.cost - best.cost).abs() > DP_COST_EPSILON {
        return false;
    }
    if cand.balance + DP_BALANCE_EPSILON < best.balance {
        return true;
    }
    if (cand.balance - best.balance).abs() > DP_BALANCE_EPSILON {
        return false;
    }
    cand.ssbo_score > best.ssbo_score + DP_SSBO_EPSILON
}

pub(super) fn solve_stage_ranges_dp(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    stage_node_indices: &[usize],
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
    head_budget: HeadStageBudget,
    constraints: DpConstraints,
) -> Option<Vec<LayerRangeSpec>> {
    let num_layers = psum.resident.len().saturating_sub(1);
    let max_k = stage_node_indices.len().min(num_layers);
    let stride = num_layers + 1;
    let kv_elem = opts.kv_bytes_per_elem.max(1);
    let prefer_comfy = opts.minimize_hops && opts.assign_spare_nodes_as_standbys;
    let mut dp = vec![f64::INFINITY; (max_k + 1) * stride];
    let mut dp_mem_balance = vec![f64::INFINITY; (max_k + 1) * stride];
    let mut dp_max_util = vec![f64::INFINITY; (max_k + 1) * stride];
    let mut dp_ssbo_score = vec![f64::NEG_INFINITY; (max_k + 1) * stride];
    let mut split_prev = vec![0usize; (max_k + 1) * stride];
    if let Some(first_dp) = dp.first_mut() {
        *first_dp = 0.0;
    }
    if let Some(first_bal) = dp_mem_balance.first_mut() {
        *first_bal = 0.0;
    }
    if let Some(first_util) = dp_max_util.first_mut() {
        *first_util = 0.0;
    }
    if let Some(first_ssbo) = dp_ssbo_score.first_mut() {
        *first_ssbo = 0.0;
    }
    for k in 1..=max_k {
        let stage_idx = k - 1;
        let Some(&orig_node_idx) = stage_node_indices.get(stage_idx) else {
            continue;
        };
        let Some(node) = nodes.get(orig_node_idx) else {
            continue;
        };
        let is_hybrid_head = opts.head_mode == HeadRoleMode::Hybrid && stage_idx == 0;
        let fixed_resident = if is_hybrid_head {
            head_budget
                .fixed_weights
                .saturating_add(opts.runtime_overhead_bytes_per_node)
        } else {
            opts.runtime_overhead_bytes_per_node
        };
        if fixed_resident >= node.usable_ram_bytes {
            continue;
        }
        let layer_ram_cap = node.usable_ram_bytes.saturating_sub(fixed_resident);
        let usable_f64 = u64_to_f64(node.usable_ram_bytes.max(1));
        let stage_ssbo_per_layer = node_ssbo_score_per_layer(node);
        let stage_head_active = if is_hybrid_head {
            head_budget.active_read
        } else {
            0
        };
        for l in k..=num_layers {
            let prev_min = k - 1;
            let mut best = DpCandidateScore {
                cost: f64::INFINITY,
                balance: f64::INFINITY,
                peak_util: f64::INFINITY,
                ssbo_score: f64::NEG_INFINITY,
            };
            let mut best_prev = prev_min;
            let mut p = l - 1;
            loop {
                let needed = psum
                    .range_resident(p, l)
                    .saturating_add(psum.range_state(p, l));
                if needed > layer_ram_cap {
                    break;
                }
                if constraints.enforce_binding
                    && let Some(binding_cap) = node.max_storage_binding_bytes
                    && !range_fits_storage_binding_limit(
                        profile,
                        p,
                        l,
                        opts.context_len,
                        kv_elem,
                        binding_cap,
                    )
                {
                    break;
                }
                let disk_ok = !constraints.enforce_disk
                    || node_has_disk_for(
                        node,
                        required_stage_disk_bytes(
                            profile,
                            psum,
                            p,
                            l,
                            is_hybrid_head,
                            head_budget.fixed_weights,
                        ),
                    );
                let prev_idx = (k - 1) * stride + p;
                let prev_cost = dp.get(prev_idx).map_or(f64::INFINITY, |&v| v);
                if disk_ok && prev_cost.is_finite() {
                    let stage_active = psum.range_active(p, l).saturating_add(stage_head_active);
                    let candidate =
                        prev_cost.max(bytes_to_compute_ms(stage_active, node.mem_bw_gbps));
                    let util = u64_to_f64(fixed_resident.saturating_add(needed)) / usable_f64;
                    let peak_util = dp_max_util
                        .get(prev_idx)
                        .map_or(f64::INFINITY, |&v| v)
                        .max(util);
                    let balance =
                        dp_mem_balance.get(prev_idx).map_or(f64::INFINITY, |&v| v) + util * util;
                    let stage_layers_f64 = u64_to_f64(l.saturating_sub(p) as u64);
                    let ssbo_score = dp_ssbo_score
                        .get(prev_idx)
                        .map_or(f64::NEG_INFINITY, |&v| v)
                        + stage_layers_f64 * stage_ssbo_per_layer;
                    let cand = DpCandidateScore {
                        cost: candidate,
                        balance,
                        peak_util,
                        ssbo_score,
                    };
                    if is_better_dp_candidate(cand, best, prefer_comfy) {
                        best = cand;
                        best_prev = p;
                    }
                }
                if p == prev_min {
                    break;
                }
                p -= 1;
            }
            let cell = k * stride + l;
            if let Some(s) = dp.get_mut(cell) {
                *s = best.cost;
            }
            if let Some(s) = dp_mem_balance.get_mut(cell) {
                *s = best.balance;
            }
            if let Some(s) = dp_max_util.get_mut(cell) {
                *s = best.peak_util;
            }
            if let Some(s) = dp_ssbo_score.get_mut(cell) {
                *s = best.ssbo_score;
            }
            if let Some(s) = split_prev.get_mut(cell) {
                *s = best_prev;
            }
        }
    }
    let chosen_k = choose_optimal_stage_count(
        &dp,
        &dp_max_util,
        stride,
        num_layers,
        max_k,
        opts.assign_spare_nodes_as_standbys,
        opts.minimize_hops,
    )?;
    let mut stage_ranges = vec![LayerRangeSpec { start: 0, end: 1 }; chosen_k];
    let mut cur_end = num_layers;
    for k in (1..=chosen_k).rev() {
        let start = split_prev.get(k * stride + cur_end).map_or(0, |&v| v);
        if let Some(slot) = stage_ranges.get_mut(k - 1) {
            *slot = LayerRangeSpec {
                start,
                end: cur_end,
            };
        }
        cur_end = start;
    }
    Some(stage_ranges)
}

fn choose_optimal_stage_count(
    dp: &[f64],
    dp_max_util: &[f64],
    stride: usize,
    num_layers: usize,
    max_k: usize,
    assign_spare_as_standbys: bool,
    minimize_hops: bool,
) -> Option<usize> {
    let mut best_bottleneck = f64::INFINITY;
    let mut min_feasible_k = None;
    let mut min_comfortable_k = None;
    let mut max_feasible_k = None;
    for k in 1..=max_k {
        let cell = k * stride + num_layers;
        let val = dp.get(cell).map_or(f64::INFINITY, |&v| v);
        if val.is_finite() {
            if min_feasible_k.is_none() {
                min_feasible_k = Some(k);
            }
            let peak_util = dp_max_util.get(cell).map_or(f64::INFINITY, |&v| v);
            if min_comfortable_k.is_none() && peak_util <= MINIMIZE_HOPS_COMFORT_UTIL_CAP {
                min_comfortable_k = Some(k);
            }
            best_bottleneck = best_bottleneck.min(val);
            max_feasible_k = Some(k);
        }
    }
    if !best_bottleneck.is_finite() {
        return None;
    }
    if minimize_hops && assign_spare_as_standbys {
        return min_comfortable_k.or(min_feasible_k);
    }
    if assign_spare_as_standbys {
        let threshold = best_bottleneck * BOTTLENECK_TIE_TOLERANCE;
        (1..=max_k).find(|&k| {
            dp.get(k * stride + num_layers)
                .map_or(f64::INFINITY, |&v| v)
                <= threshold
        })
    } else {
        max_feasible_k
    }
}
