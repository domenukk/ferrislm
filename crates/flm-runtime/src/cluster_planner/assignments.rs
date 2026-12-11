#![forbid(unsafe_code)]
//! Primary stage, hot-standby replica, and idle-spare node assignment builder for [`super::solver`].

use std::collections::BTreeSet;

use flm_config::placement::LayerRangeSpec;

use super::{
    ctx_ladder::range_fits_storage_binding_limit,
    model_profile::ModelShardingProfile,
    perf::bytes_to_compute_ms,
    ple_placement::node_has_disk_for,
    solver::{
        ClusterPlanOptions, HeadRoleMode, LayerPrefixSums, PhoneNodeSpec, PlannedNodeRole,
        PlannedPhoneAssignment,
    },
};

pub(super) struct AssignmentBuilder<'a> {
    pub(super) profile: &'a ModelShardingProfile,
    pub(super) nodes: &'a [PhoneNodeSpec],
    pub(super) raw_nodes: &'a [PhoneNodeSpec],
    pub(super) excluded_indices: &'a [usize],
    pub(super) opts: &'a ClusterPlanOptions,
    pub(super) psum: &'a LayerPrefixSums,
    pub(super) head_orig_idx: usize,
    pub(super) head_fixed_weights: u64,
    pub(super) head_active_read: u64,
    pub(super) mtp_enabled_on_head: bool,
    pub(super) stage_node_indices: &'a [usize],
    pub(super) stage_ranges: &'a [LayerRangeSpec],
}

impl AssignmentBuilder<'_> {
    pub(super) fn build(&self) -> Vec<PlannedPhoneAssignment> {
        let chosen_k = self.stage_ranges.len();
        let overhead = self.opts.runtime_overhead_bytes_per_node;
        let mut assignments = Vec::with_capacity(self.nodes.len());

        if self.opts.head_mode == HeadRoleMode::CoordinatorOnly
            && let Some(head) = self.nodes.get(self.head_orig_idx)
        {
            let total_used = self.head_fixed_weights.saturating_add(overhead);
            let mut head_shards = BTreeSet::new();
            head_shards.extend(self.profile.embed_shard_files.iter().cloned());
            head_shards.extend(self.profile.head_shard_files.iter().cloned());
            if self.mtp_enabled_on_head {
                head_shards.extend(self.profile.mtp_shard_files.iter().cloned());
            }
            let first_worker_url = self
                .stage_node_indices
                .first()
                .and_then(|&idx| self.nodes.get(idx))
                .map(|n| n.url.clone());
            assignments.push(PlannedPhoneAssignment {
                name: head.name.clone(),
                url: head.url.clone(),
                token_ref: head.token_ref.clone(),
                role: PlannedNodeRole::HeadCoordinator,
                layers: None,
                next_ring_hop_url: first_worker_url,
                usable_ram_bytes: head.usable_ram_bytes,
                resident_weight_bytes: self.head_fixed_weights,
                ple_disk_bytes: 0,
                state_bytes: 0,
                overhead_bytes: overhead,
                total_used_bytes: total_used,
                headroom_bytes: head.usable_ram_bytes.saturating_sub(total_used),
                active_bytes_per_token: self.head_active_read,
                estimated_compute_ms_per_token: bytes_to_compute_ms(
                    self.head_active_read,
                    head.mem_bw_gbps,
                ),
                shard_files: head_shards.into_iter().collect(),
            });
        }

        for (stage_idx, &range) in self.stage_ranges.iter().enumerate() {
            let Some(&orig_idx) = self.stage_node_indices.get(stage_idx) else {
                continue;
            };
            let Some(node) = self.nodes.get(orig_idx) else {
                continue;
            };
            let is_hybrid_head = self.opts.head_mode == HeadRoleMode::Hybrid && stage_idx == 0;
            let layer_res = self.psum.range_resident(range.start, range.end);
            let layer_act = self.psum.range_active(range.start, range.end);
            let state_bytes = self.psum.range_state(range.start, range.end);
            let ple_disk_bytes = if self
                .profile
                .range_contains_ple_layer(range.start, range.end)
            {
                self.profile.ple_table_bytes
            } else {
                0
            };
            let resident = if is_hybrid_head {
                self.head_fixed_weights.saturating_add(layer_res)
            } else {
                layer_res
            };
            let active = if is_hybrid_head {
                self.head_active_read.saturating_add(layer_act)
            } else {
                layer_act
            };
            let total_used = resident
                .saturating_add(state_bytes)
                .saturating_add(overhead);
            let next_ring_hop_url =
                if self.opts.topology.uses_ring_chaining() && stage_idx + 1 < chosen_k {
                    self.stage_node_indices
                        .get(stage_idx + 1)
                        .and_then(|&next_orig| self.nodes.get(next_orig))
                        .map(|next_node| next_node.url.clone())
                } else {
                    None
                };
            let role = if is_hybrid_head {
                PlannedNodeRole::HeadAndPrimary { stage_index: 0 }
            } else {
                PlannedNodeRole::PrimaryWorker {
                    stage_index: stage_idx,
                }
            };
            assignments.push(PlannedPhoneAssignment {
                name: node.name.clone(),
                url: node.url.clone(),
                token_ref: node.token_ref.clone(),
                role,
                layers: Some(range),
                next_ring_hop_url,
                usable_ram_bytes: node.usable_ram_bytes,
                resident_weight_bytes: resident,
                ple_disk_bytes,
                state_bytes,
                overhead_bytes: overhead,
                total_used_bytes: total_used,
                headroom_bytes: node.usable_ram_bytes.saturating_sub(total_used),
                active_bytes_per_token: active,
                estimated_compute_ms_per_token: bytes_to_compute_ms(active, node.mem_bw_gbps),
                shard_files: collect_shard_files(
                    self.profile,
                    range,
                    is_hybrid_head,
                    is_hybrid_head && self.mtp_enabled_on_head,
                ),
            });
        }

        let primary_worker_positions: Vec<usize> = assignments
            .iter()
            .enumerate()
            .filter_map(|(pos, item)| {
                matches!(item.role, PlannedNodeRole::PrimaryWorker { .. }).then_some(pos)
            })
            .collect();
        let mut replica_counts = vec![0usize; assignments.len()];

        for &spare_orig_idx in self.stage_node_indices.iter().skip(chosen_k) {
            let Some(spare) = self.nodes.get(spare_orig_idx) else {
                continue;
            };
            let target_pos = if self.opts.assign_spare_nodes_as_standbys {
                select_standby_target(
                    self.profile,
                    &assignments,
                    &primary_worker_positions,
                    &replica_counts,
                    spare,
                    self.opts,
                )
            } else {
                None
            };

            if let Some(primary_pos) = target_pos
                && let Some(primary) = assignments.get(primary_pos).cloned()
            {
                if let Some(cnt) = replica_counts.get_mut(primary_pos) {
                    *cnt = cnt.saturating_add(1);
                }
                let compute_ms =
                    bytes_to_compute_ms(primary.active_bytes_per_token, spare.mem_bw_gbps);
                assignments.push(PlannedPhoneAssignment {
                    name: spare.name.clone(),
                    url: spare.url.clone(),
                    token_ref: spare.token_ref.clone(),
                    role: PlannedNodeRole::StandbyReplica {
                        primary_name: primary.name,
                    },
                    layers: primary.layers,
                    next_ring_hop_url: primary.next_ring_hop_url,
                    usable_ram_bytes: spare.usable_ram_bytes,
                    resident_weight_bytes: primary.resident_weight_bytes,
                    ple_disk_bytes: primary.ple_disk_bytes,
                    state_bytes: primary.state_bytes,
                    overhead_bytes: primary.overhead_bytes,
                    total_used_bytes: primary.total_used_bytes,
                    headroom_bytes: spare
                        .usable_ram_bytes
                        .saturating_sub(primary.total_used_bytes),
                    active_bytes_per_token: primary.active_bytes_per_token,
                    estimated_compute_ms_per_token: compute_ms,
                    shard_files: primary.shard_files,
                });
            } else {
                assignments.push(build_idle_spare_assignment(spare, spare.usable_ram_bytes));
            }
        }

        for &excl_idx in self.excluded_indices {
            if let Some(raw) = self.raw_nodes.get(excl_idx) {
                assignments.push(build_idle_spare_assignment(raw, 0));
            }
        }

        assignments
    }
}

fn build_idle_spare_assignment(
    node: &PhoneNodeSpec,
    usable_ram_bytes: u64,
) -> PlannedPhoneAssignment {
    PlannedPhoneAssignment {
        name: node.name.clone(),
        url: node.url.clone(),
        token_ref: node.token_ref.clone(),
        role: PlannedNodeRole::Spare,
        layers: None,
        next_ring_hop_url: None,
        usable_ram_bytes,
        resident_weight_bytes: 0,
        ple_disk_bytes: 0,
        state_bytes: 0,
        overhead_bytes: 0,
        total_used_bytes: 0,
        headroom_bytes: usable_ram_bytes,
        active_bytes_per_token: 0,
        estimated_compute_ms_per_token: 0.0,
        shard_files: Vec::new(),
    }
}

fn select_standby_target(
    profile: &ModelShardingProfile,
    assignments: &[PlannedPhoneAssignment],
    primary_worker_positions: &[usize],
    replica_counts: &[usize],
    spare: &PhoneNodeSpec,
    opts: &ClusterPlanOptions,
) -> Option<usize> {
    let kv_elem = opts.kv_bytes_per_elem.max(1);
    primary_worker_positions
        .iter()
        .copied()
        .filter(|&pos| {
            let Some(item) = assignments.get(pos) else {
                return false;
            };
            if item.total_used_bytes > spare.usable_ram_bytes {
                return false;
            }
            let req_disk = item
                .resident_weight_bytes
                .saturating_add(item.ple_disk_bytes);
            if !node_has_disk_for(spare, req_disk) {
                return false;
            }
            if let (Some(binding_cap), Some(range)) = (spare.max_storage_binding_bytes, item.layers)
                && !range_fits_storage_binding_limit(
                    profile,
                    range.start,
                    range.end,
                    opts.context_len,
                    kv_elem,
                    binding_cap,
                )
            {
                return false;
            }
            true
        })
        .min_by(|&a, &b| {
            let cnt_a = replica_counts.get(a).map_or(usize::MAX, |&c| c);
            let cnt_b = replica_counts.get(b).map_or(usize::MAX, |&c| c);
            cnt_a
                .cmp(&cnt_b)
                .then_with(|| match (assignments.get(a), assignments.get(b)) {
                    (Some(pa), Some(pb)) => pb
                        .total_used_bytes
                        .cmp(&pa.total_used_bytes)
                        .then_with(|| pa.headroom_bytes.cmp(&pb.headroom_bytes))
                        .then_with(|| {
                            pb.estimated_compute_ms_per_token
                                .total_cmp(&pa.estimated_compute_ms_per_token)
                        }),
                    _ => a.cmp(&b),
                })
        })
}

fn collect_shard_files(
    profile: &ModelShardingProfile,
    range: LayerRangeSpec,
    include_embed_and_head: bool,
    include_mtp: bool,
) -> Vec<String> {
    let mut set = BTreeSet::new();
    if include_embed_and_head {
        set.extend(profile.embed_shard_files.iter().cloned());
        set.extend(profile.head_shard_files.iter().cloned());
    }
    if include_mtp {
        set.extend(profile.mtp_shard_files.iter().cloned());
    }
    if profile.range_contains_ple_layer(range.start, range.end) {
        set.extend(profile.ple_shard_files.iter().cloned());
    }
    for idx in range.start..range.end {
        if let Some(layer) = profile.layers.get(idx) {
            set.extend(layer.shard_files.iter().cloned());
        }
    }
    set.into_iter().collect()
}
