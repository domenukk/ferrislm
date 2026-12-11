#![forbid(unsafe_code)]
//! Flash-storage-aware `per_layer_token_embd` (`place_ple_table`) verification and boundary
//! nudging for `qwen4exp` (`Qwen 3.8 Flash Next`) multi-phone cluster planning.

use flm_config::placement::LayerRangeSpec;

use super::{
    ctx_ladder::range_fits_storage_binding_limit,
    model_profile::ModelShardingProfile,
    perf::GIB_F64,
    solver::{ClusterPlanError, ClusterPlanOptions, HeadRoleMode, LayerPrefixSums, PhoneNodeSpec},
    u64_to_f64,
};

/// Total on-disk checkpoint bytes required on a stage phone hosting `[start, end)`.
#[must_use]
pub(super) fn required_stage_disk_bytes(
    profile: &ModelShardingProfile,
    psum: &LayerPrefixSums,
    start: usize,
    end: usize,
    is_hybrid_head: bool,
    head_fixed_weights: u64,
) -> u64 {
    let base_weights = if is_hybrid_head {
        head_fixed_weights.saturating_add(psum.range_resident(start, end))
    } else {
        psum.range_resident(start, end)
    };
    if profile.range_contains_ple_layer(start, end) {
        base_weights.saturating_add(profile.ple_table_bytes)
    } else {
        base_weights
    }
}

/// Returns `true` when `node`'s reported `free_disk_bytes` (if any) holds `required_disk_bytes`.
#[must_use]
pub(super) const fn node_has_disk_for(node: &PhoneNodeSpec, required_disk_bytes: u64) -> bool {
    match node.free_disk_bytes {
        Some(free) => free >= required_disk_bytes,
        None => true,
    }
}

fn stage_fits_ram_disk_and_binding(
    profile: &ModelShardingProfile,
    node: &PhoneNodeSpec,
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
    range: LayerRangeSpec,
    is_hybrid_head: bool,
    head_fixed_weights: u64,
) -> bool {
    if range.start >= range.end {
        return false;
    }
    let fixed_ram = if is_hybrid_head {
        head_fixed_weights.saturating_add(opts.runtime_overhead_bytes_per_node)
    } else {
        opts.runtime_overhead_bytes_per_node
    };
    let ram_needed = fixed_ram
        .saturating_add(psum.range_resident(range.start, range.end))
        .saturating_add(psum.range_state(range.start, range.end));
    // `nodes` passed into `place_ple_table` are already capped once by
    // `apply_crash_and_browser_caps`; avoid calling `effective_usable_ram_bytes()` a second time.
    if ram_needed > node.usable_ram_bytes {
        return false;
    }
    let disk_needed = required_stage_disk_bytes(
        profile,
        psum,
        range.start,
        range.end,
        is_hybrid_head,
        head_fixed_weights,
    );
    if !node_has_disk_for(node, disk_needed) {
        return false;
    }
    if let Some(binding_cap) = node.max_storage_binding_bytes
        && !range_fits_storage_binding_limit(
            profile,
            range.start,
            range.end,
            opts.context_len,
            opts.kv_bytes_per_elem.max(1),
            binding_cap,
        )
    {
        return false;
    }
    true
}

/// Verifies that every stage holding a `ple_layers` decoder layer (e.g. `blk.1` in `qwen4exp`)
/// has `free_disk_bytes >= ple_table_bytes + weight_disk_bytes`.
///
/// If the initially chosen stage (commonly Phone 0 or Phone 1) lacks sufficient free flash
/// storage, nudges the adjacent stage boundary so `ple_layer` lands on whichever neighbor has
/// both flash disk capacity AND RAM headroom; otherwise returns a clear actionable
/// [`ClusterPlanError::InsufficientPleDiskSpace`] naming `per_layer_token_embd`.
pub(super) fn place_ple_table(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    stage_node_indices: &[usize],
    stage_ranges: &mut [LayerRangeSpec],
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
    head_fixed_weights: u64,
) -> Result<Vec<String>, ClusterPlanError> {
    let mut advisories = Vec::new();
    if profile.ple_table_bytes == 0 || profile.ple_layers.is_empty() {
        return Ok(advisories);
    }

    for stage_idx in 0..stage_ranges.len() {
        let Some(cur_range) = stage_ranges.get(stage_idx).copied() else {
            continue;
        };
        if !profile.range_contains_ple_layer(cur_range.start, cur_range.end) {
            continue;
        }
        let Some(&orig_idx) = stage_node_indices.get(stage_idx) else {
            continue;
        };
        let Some(node) = nodes.get(orig_idx) else {
            continue;
        };
        let is_hybrid_head = opts.head_mode == HeadRoleMode::Hybrid && stage_idx == 0;
        let req_disk = required_stage_disk_bytes(
            profile,
            psum,
            cur_range.start,
            cur_range.end,
            is_hybrid_head,
            head_fixed_weights,
        );
        if node_has_disk_for(node, req_disk) {
            continue;
        }

        // Try nudging boundary with right neighbor (`stage_idx + 1`) so PLE layer moves right.
        let mut nudged = false;
        if let (Some(right_range), Some(&right_orig)) = (
            stage_ranges.get(stage_idx + 1).copied(),
            stage_node_indices.get(stage_idx + 1),
        ) && let Some(right_node) = nodes.get(right_orig)
        {
            for split in ((cur_range.start + 1)..cur_range.end).rev() {
                let cand_left = LayerRangeSpec {
                    start: cur_range.start,
                    end: split,
                };
                let cand_right = LayerRangeSpec {
                    start: split,
                    end: right_range.end,
                };
                if profile.range_contains_ple_layer(cand_left.start, cand_left.end) {
                    continue;
                }
                if stage_fits_ram_disk_and_binding(
                    profile,
                    node,
                    psum,
                    opts,
                    cand_left,
                    is_hybrid_head,
                    head_fixed_weights,
                ) && stage_fits_ram_disk_and_binding(
                    profile,
                    right_node,
                    psum,
                    opts,
                    cand_right,
                    false,
                    head_fixed_weights,
                ) {
                    if let Some(slot) = stage_ranges.get_mut(stage_idx) {
                        *slot = cand_left;
                    }
                    if let Some(slot) = stage_ranges.get_mut(stage_idx + 1) {
                        *slot = cand_right;
                    }
                    let ple_gib = u64_to_f64(profile.ple_table_bytes) / GIB_F64;
                    advisories.push(format!(
                        "Moved per_layer_token_embd ({ple_gib:.1} GiB) from '{}' to '{}' ({cand_right}) to fit available storage.",
                        node.name, right_node.name
                    ));
                    nudged = true;
                    break;
                }
            }
        }

        // Otherwise try nudging boundary with left neighbor (`stage_idx - 1`) so PLE moves left.
        if !nudged
            && stage_idx > 0
            && let (Some(left_range), Some(&left_orig)) = (
                stage_ranges.get(stage_idx - 1).copied(),
                stage_node_indices.get(stage_idx - 1),
            )
            && let Some(left_node) = nodes.get(left_orig)
        {
            let left_is_head = opts.head_mode == HeadRoleMode::Hybrid && stage_idx - 1 == 0;
            for split in (cur_range.start + 1)..cur_range.end {
                let cand_left = LayerRangeSpec {
                    start: left_range.start,
                    end: split,
                };
                let cand_right = LayerRangeSpec {
                    start: split,
                    end: cur_range.end,
                };
                if profile.range_contains_ple_layer(cand_right.start, cand_right.end) {
                    continue;
                }
                if stage_fits_ram_disk_and_binding(
                    profile,
                    left_node,
                    psum,
                    opts,
                    cand_left,
                    left_is_head,
                    head_fixed_weights,
                ) && stage_fits_ram_disk_and_binding(
                    profile,
                    node,
                    psum,
                    opts,
                    cand_right,
                    false,
                    head_fixed_weights,
                ) {
                    if let Some(slot) = stage_ranges.get_mut(stage_idx - 1) {
                        *slot = cand_left;
                    }
                    if let Some(slot) = stage_ranges.get_mut(stage_idx) {
                        *slot = cand_right;
                    }
                    let ple_gib = u64_to_f64(profile.ple_table_bytes) / GIB_F64;
                    advisories.push(format!(
                        "Moved per_layer_token_embd ({ple_gib:.1} GiB) from '{}' to '{}' ({cand_left}) to fit available storage.",
                        node.name, left_node.name
                    ));
                    nudged = true;
                    break;
                }
            }
        }

        if !nudged {
            return Err(build_ple_disk_error(profile, nodes, req_disk));
        }
    }

    Ok(advisories)
}

pub(super) fn build_ple_disk_error(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    required_disk_bytes: u64,
) -> ClusterPlanError {
    let max_free_disk_bytes = nodes
        .iter()
        .filter_map(|n| n.free_disk_bytes)
        .fold(0_u64, u64::max);
    let ple_gib = u64_to_f64(profile.ple_table_bytes) / GIB_F64;
    let req_gib = u64_to_f64(required_disk_bytes) / GIB_F64;
    let max_free_gib = u64_to_f64(max_free_disk_bytes) / GIB_F64;
    let layers_label = profile
        .ple_layers
        .iter()
        .map(|idx| format!("blk.{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    let message = format!(
        "model '{}' requires {req_gib:.2} GiB ({required_disk_bytes} bytes) of free storage on one device to hold per_layer_token_embd ({ple_gib:.2} GiB / {} bytes for {layers_label}) plus assigned layer weights, but the largest free disk reported is {max_free_gib:.2} GiB ({max_free_disk_bytes} bytes); free storage on one device or pair a device with >= {req_gib:.1} GiB free",
        profile.model_name, profile.ple_table_bytes
    );
    ClusterPlanError::InsufficientPleDiskSpace {
        ple_layers: profile.ple_layers.clone(),
        ple_table_bytes: profile.ple_table_bytes,
        required_disk_bytes,
        max_free_disk_bytes,
        message,
    }
}
