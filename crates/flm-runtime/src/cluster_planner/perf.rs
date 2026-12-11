//! Analytical ring/star network latency, decode/speculative throughput, wavefront prefill TTFT,
//! and actionable insufficient-memory diagnostics for [`super::solver`].

use std::collections::BTreeSet;

use flm_config::placement::{validate_peer_name, validate_peer_url};

use super::{
    f64_to_u64_ceil,
    model_profile::{
        BITS_PER_WEIGHT_FP8, BITS_PER_WEIGHT_IQ4_XS, BITS_PER_WEIGHT_Q2_K, BITS_PER_WEIGHT_Q3_K,
        BITS_PER_WEIGHT_Q4_K, BITS_PER_WEIGHT_Q5_K, BITS_PER_WEIGHT_Q6_K, BITS_PER_WEIGHT_Q8_0,
        ModelShardingProfile,
    },
    solver::{
        BYTES_PER_GIB, ClusterPerfEstimate, ClusterPlanError, ClusterPlanOptions, HeadRoleMode,
        LayerPrefixSums, MAX_CLUSTER_PLAN_NODES, MOBILE_VULKAN_MAX_STORAGE_BUFFER_RANGE_BYTES,
        PhoneNodeSpec, PlannedNodeRole, PlannedPhoneAssignment, select_head_node,
    },
    u64_to_f64, usize_to_f64,
};
use crate::layer_range_placement::resolve_wire_activation_dtype;

/// Conservative per-step draft acceptance probability (`0.70`) for speculative throughput estimation.
const SPECULATIVE_ACCEPTANCE_RATE: f64 = 0.70;
/// Analytical decode throughput multiplier for 1-layer native in-model `MTP` (`~2.1x`).
pub const NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X: f64 = 2.1;
/// Analytical decode throughput multiplier for multi-layer (`>= 2`) native in-model `MTP` (`~2.6x`).
pub const NATIVE_MTP_MULTI_LAYER_SPEEDUP_X: f64 = 2.6;
/// Identity multiplier when native `MTP` is absent or disabled on the head phone (`1.0x`).
const NATIVE_MTP_DISABLED_SPEEDUP_X: f64 = 1.0;
/// Reference phone RAM sizes (`12 GiB` and `16 GiB`) reported in insufficient-RAM diagnostics.
const REF_PHONE_12G_BYTES: u64 = 12 * BYTES_PER_GIB;
const REF_PHONE_16G_BYTES: u64 = 16 * BYTES_PER_GIB;
pub(super) const GIB_F64: f64 = 1_073_741_824.0;

#[must_use]
const fn resolve_native_mtp_speedup_x(mtp_enabled_on_head: bool, mtp_layers: usize) -> f64 {
    if !mtp_enabled_on_head || mtp_layers == 0 {
        NATIVE_MTP_DISABLED_SPEEDUP_X
    } else if mtp_layers >= 2 {
        NATIVE_MTP_MULTI_LAYER_SPEEDUP_X
    } else {
        NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X
    }
}

/// Converts DRAM traffic `bytes` at `mem_bw_gbps` (`10^9 B/s`) into milliseconds (`bytes / (bw * 10^6)`).
#[must_use]
pub(super) fn bytes_to_compute_ms(bytes: u64, mem_bw_gbps: f64) -> f64 {
    u64_to_f64(bytes) / (mem_bw_gbps.max(0.1) * 1_000_000.0)
}

pub(super) fn compute_perf_estimate(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    head_node: &PhoneNodeSpec,
    assignments: &[PlannedPhoneAssignment],
    opts: &ClusterPlanOptions,
    mtp_enabled_on_head: bool,
) -> ClusterPerfEstimate {
    let primary_stages: Vec<&PlannedPhoneAssignment> = assignments
        .iter()
        .filter(|a| {
            matches!(
                a.role,
                PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::PrimaryWorker { .. }
            )
        })
        .collect();
    let remote_stages: Vec<&PlannedPhoneAssignment> = assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::PrimaryWorker { .. }))
        .collect();
    let standby_replica_count = assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::StandbyReplica { .. }))
        .count();

    let remote_stage_count = remote_stages.len();
    let resolved_activation_dtype = opts
        .activation_dtype
        .resolve_for_hop_count(remote_stage_count);
    let engine_dtype = resolve_wire_activation_dtype(opts.activation_dtype, remote_stage_count);
    let hidden = profile.wire_residual_dim();
    let mb_tokens = opts.prefill_microbatch_tokens.max(1);
    let decode_wire_bytes_per_hop = engine_dtype.wire_byte_len(hidden) as u64;
    let prefill_microbatch_wire_bytes_per_hop =
        engine_dtype.wire_byte_len(mb_tokens.saturating_mul(hidden)) as u64;

    let hop_latency_ms = |node: &PhoneNodeSpec, wire_bytes: u64| -> f64 {
        let bits = u64_to_f64(wire_bytes) * 8.0;
        let xfer_ms = bits / (node.link_mbps.max(1.0) * 1_000.0);
        node.link_rtt_ms + xfer_ms
    };
    let find_node = |name: &str| -> &PhoneNodeSpec {
        nodes.iter().find(|n| n.name == name).unwrap_or(head_node)
    };

    let (ring_network_ms_per_step, ring_chunk_net_ms, max_single_hop_chunk_net_ms) =
        if remote_stage_count == 0 {
            (0.0, 0.0, 0.0)
        } else if opts.topology.uses_ring_chaining() {
            let mut dec_sum = 0.0_f64;
            let mut chunk_sum = 0.0_f64;
            let mut chunk_max = 0.0_f64;
            for rs in &remote_stages {
                let spec = find_node(&rs.name);
                dec_sum += hop_latency_ms(spec, decode_wire_bytes_per_hop);
                let c_ms = hop_latency_ms(spec, prefill_microbatch_wire_bytes_per_hop);
                chunk_sum += c_ms;
                chunk_max = chunk_max.max(c_ms);
            }
            dec_sum += hop_latency_ms(head_node, decode_wire_bytes_per_hop);
            let ret_chunk = hop_latency_ms(head_node, prefill_microbatch_wire_bytes_per_hop);
            chunk_sum += ret_chunk;
            chunk_max = chunk_max.max(ret_chunk);
            (dec_sum, chunk_sum, chunk_max)
        } else {
            let mut dec_sum = 0.0_f64;
            let mut chunk_sum = 0.0_f64;
            let mut chunk_max = 0.0_f64;
            for rs in &remote_stages {
                let spec = find_node(&rs.name);
                dec_sum += 2.0 * hop_latency_ms(spec, decode_wire_bytes_per_hop);
                let c_ms = 2.0 * hop_latency_ms(spec, prefill_microbatch_wire_bytes_per_hop);
                chunk_sum += c_ms;
                chunk_max = chunk_max.max(c_ms);
            }
            (dec_sum, chunk_sum, chunk_max)
        };

    let bottleneck_compute_ms_per_token = primary_stages
        .iter()
        .fold(0.0_f64, |acc, s| acc.max(s.estimated_compute_ms_per_token));
    let coord_head_ms = assignments
        .iter()
        .find(|a| matches!(a.role, PlannedNodeRole::HeadCoordinator))
        .map_or(0.0, |a| a.estimated_compute_ms_per_token);
    let total_stage_compute_ms_per_token = primary_stages.iter().fold(coord_head_ms, |acc, s| {
        acc + s.estimated_compute_ms_per_token
    });

    let decode_step_ms = (total_stage_compute_ms_per_token + ring_network_ms_per_step).max(1e-6);
    let estimated_decode_tok_per_s = 1_000.0 / decode_step_ms;

    let native_mtp_speedup_x =
        resolve_native_mtp_speedup_x(mtp_enabled_on_head, profile.mtp_layers);
    let estimated_native_mtp_tok_per_s = estimated_decode_tok_per_s * native_mtp_speedup_x;

    let estimated_speculative_tok_per_s = if opts.speculative_draft_k == 0 {
        estimated_native_mtp_tok_per_s
    } else {
        let k_capped = u32::try_from(opts.speculative_draft_k.min(32)).unwrap_or(32);
        let mut expected_tokens = 0.0_f64;
        let mut prob = 1.0_f64;
        for _step in 0..=k_capped {
            expected_tokens += prob;
            prob *= SPECULATIVE_ACCEPTANCE_RATE;
        }
        let batch_m = opts.speculative_draft_k.saturating_add(1);
        let spec_wire = engine_dtype.wire_byte_len(batch_m.saturating_mul(hidden)) as u64;
        let spec_net_ms = if remote_stage_count == 0 {
            0.0
        } else {
            let mult = if opts.topology.uses_ring_chaining() {
                1.0
            } else {
                2.0
            };
            let sum = remote_stages.iter().fold(0.0_f64, |acc, rs| {
                acc + mult * hop_latency_ms(find_node(&rs.name), spec_wire)
            });
            if opts.topology.uses_ring_chaining() {
                sum + hop_latency_ms(head_node, spec_wire)
            } else {
                sum
            }
        };
        let batch_compute_factor = 1.0 + 0.12 * f64::from(k_capped);
        let spec_step_ms =
            (total_stage_compute_ms_per_token * batch_compute_factor + spec_net_ms).max(1e-6);
        let base_spec = (expected_tokens * 1_000.0) / spec_step_ms;
        if mtp_enabled_on_head && profile.mtp_layers >= 2 {
            base_spec.max(estimated_native_mtp_tok_per_s).max(
                base_spec * (NATIVE_MTP_MULTI_LAYER_SPEEDUP_X / NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X),
            )
        } else if mtp_enabled_on_head && profile.mtp_layers > 0 {
            base_spec.max(estimated_native_mtp_tok_per_s)
        } else {
            base_spec
        }
    };

    let head_lm_read = if profile.tie_word_embeddings {
        profile
            .embed_weight_bytes
            .saturating_add(profile.head_weight_bytes)
    } else {
        profile.head_weight_bytes
    };
    let head_lm_ms = bytes_to_compute_ms(head_lm_read, head_node.mem_bw_gbps);
    let stage_layer_ms = |s: &PlannedPhoneAssignment| -> f64 {
        if matches!(s.role, PlannedNodeRole::HeadAndPrimary { .. }) {
            (s.estimated_compute_ms_per_token - head_lm_ms).max(0.0)
        } else {
            s.estimated_compute_ms_per_token
        }
    };
    let bottleneck_layer_ms = primary_stages
        .iter()
        .fold(0.0_f64, |acc, s| acc.max(stage_layer_ms(s)));
    let total_layer_ms = primary_stages
        .iter()
        .fold(0.0_f64, |acc, s| acc + stage_layer_ms(s));

    let prompt_tokens = opts.prompt_tokens_estimate.max(1);
    let num_microbatches = prompt_tokens.div_ceil(mb_tokens);
    let effective_mb = usize_to_f64(prompt_tokens.min(mb_tokens));
    let chunk_compute_scale = 1.0 + 0.15 * effective_mb;
    let total_chunk_compute_ms = total_layer_ms * chunk_compute_scale;
    let bottleneck_chunk_compute_ms = bottleneck_layer_ms * chunk_compute_scale;
    let single_chunk_end_to_end_ms = total_chunk_compute_ms + ring_chunk_net_ms;
    let estimated_prefill_ttft_sequential_ms =
        usize_to_f64(num_microbatches) * single_chunk_end_to_end_ms + head_lm_ms;
    let estimated_prefill_ttft_pipelined_ms = if num_microbatches <= 1 || primary_stages.len() <= 1
    {
        estimated_prefill_ttft_sequential_ms
    } else {
        let steady_cycle_ms = bottleneck_chunk_compute_ms + max_single_hop_chunk_net_ms;
        single_chunk_end_to_end_ms
            + usize_to_f64(num_microbatches.saturating_sub(1)) * steady_cycle_ms
            + head_lm_ms
    };
    let prefill_pipeline_speedup_x = if estimated_prefill_ttft_pipelined_ms > 0.0 {
        estimated_prefill_ttft_sequential_ms / estimated_prefill_ttft_pipelined_ms
    } else {
        1.0
    };

    ClusterPerfEstimate {
        resolved_activation_dtype,
        active_pipeline_stages: primary_stages.len(),
        remote_stage_count,
        standby_replica_count,
        decode_wire_bytes_per_hop,
        prefill_microbatch_wire_bytes_per_hop,
        ring_network_ms_per_step,
        bottleneck_compute_ms_per_token,
        total_stage_compute_ms_per_token,
        estimated_decode_tok_per_s,
        native_mtp_speedup_x,
        estimated_native_mtp_tok_per_s,
        estimated_speculative_tok_per_s,
        estimated_prefill_ttft_sequential_ms,
        estimated_prefill_ttft_pipelined_ms,
        prefill_pipeline_speedup_x,
    }
}

pub(super) fn build_insufficient_memory_error(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
) -> ClusterPlanError {
    let num_layers = profile.layers.len();
    let total_weights = profile.total_resident_weight_bytes();
    let total_state = psum.range_state(0, num_layers);
    let node_count_u64 = (nodes.len().min(num_layers.saturating_add(1))) as u64;
    let total_overhead = opts
        .runtime_overhead_bytes_per_node
        .saturating_mul(node_count_u64);
    let required_bytes = total_weights
        .saturating_add(total_state)
        .saturating_add(total_overhead);
    let available_bytes = nodes.iter().fold(0_u64, |acc, n| {
        acc.saturating_add(n.effective_usable_ram_bytes())
    });

    let recommended_quant = recommend_fitting_quantization(profile, nodes, opts);
    let min_phones_12gb = estimate_min_homogeneous_phones(profile, psum, opts, REF_PHONE_12G_BYTES);
    let min_phones_16gb = estimate_min_homogeneous_phones(profile, psum, opts, REF_PHONE_16G_BYTES);

    let req_gib = u64_to_f64(required_bytes) / GIB_F64;
    let avail_gib = u64_to_f64(available_bytes) / GIB_F64;
    let quant_hint = match &recommended_quant {
        Some(q) => format!("re-quantize to {q}"),
        None => "use lower-bit quantization (e.g. Q2_K / Q3_K) or reduce context length".to_owned(),
    };
    let phones_12_str = if min_phones_12gb == usize::MAX {
        "N/A (single layer exceeds 12 GiB)".to_owned()
    } else {
        format!("{min_phones_12gb} x 12 GiB phones")
    };
    let phones_16_str = if min_phones_16gb == usize::MAX {
        "N/A (single layer exceeds 16 GiB)".to_owned()
    } else {
        format!("{min_phones_16gb} x 16 GiB phones")
    };
    let message = format!(
        "model '{}' ({:.2} bpw, ctx={}) requires {:.1} GiB (weights + state + overhead), exceeding feasible capacity across {} phones ({:.1} GiB usable total); recommendation: {quant_hint}, or scale cluster to at least {phones_16_str} ({phones_12_str})",
        profile.model_name,
        profile.bits_per_weight,
        opts.context_len,
        req_gib,
        nodes.len(),
        avail_gib,
    );

    ClusterPlanError::InsufficientClusterMemory {
        required_bytes,
        available_bytes,
        recommended_quant,
        min_phones_12gb,
        min_phones_16gb,
        message,
    }
}

fn recommend_fitting_quantization(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    opts: &ClusterPlanOptions,
) -> Option<String> {
    const CANDIDATES: [(&str, f64); 8] = [
        ("Q8_0 (8.50 bpw)", BITS_PER_WEIGHT_Q8_0),
        ("FP8 (8.00 bpw)", BITS_PER_WEIGHT_FP8),
        ("Q6_K (6.56 bpw)", BITS_PER_WEIGHT_Q6_K),
        ("Q5_K (5.50 bpw)", BITS_PER_WEIGHT_Q5_K),
        ("Q4_K (4.50 bpw)", BITS_PER_WEIGHT_Q4_K),
        ("IQ4_XS (4.25 bpw)", BITS_PER_WEIGHT_IQ4_XS),
        ("Q3_K (3.44 bpw)", BITS_PER_WEIGHT_Q3_K),
        ("Q2_K (2.63 bpw)", BITS_PER_WEIGHT_Q2_K),
    ];
    let cur_bpw = profile.bits_per_weight.max(0.1);
    for (label, cand_bpw) in CANDIDATES {
        if cand_bpw >= cur_bpw {
            continue;
        }
        let ratio = cand_bpw / cur_bpw;
        if greedy_fits_with_weight_scale(profile, nodes, opts, ratio) {
            return Some(label.to_owned());
        }
    }
    None
}

fn greedy_fits_with_weight_scale(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    opts: &ClusterPlanOptions,
    weight_ratio: f64,
) -> bool {
    let scale = |b: u64| f64_to_u64_ceil(u64_to_f64(b) * weight_ratio);
    let head_fixed = scale(profile.embed_weight_bytes)
        .saturating_add(scale(profile.head_weight_bytes))
        .saturating_add(opts.runtime_overhead_bytes_per_node);
    let Ok(head_idx) = select_head_node(nodes, opts.head_mode, head_fixed) else {
        return false;
    };
    let mut workers: Vec<u64> = nodes
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != head_idx)
        .map(|(_, n)| n.effective_usable_ram_bytes())
        .collect();
    workers.sort_unstable_by(|a, b| b.cmp(a));

    let mut caps = Vec::with_capacity(nodes.len());
    if opts.head_mode == HeadRoleMode::Hybrid
        && let Some(head_node) = nodes.get(head_idx)
    {
        caps.push(
            head_node
                .effective_usable_ram_bytes()
                .saturating_sub(head_fixed),
        );
    }
    for ram in workers {
        if ram > opts.runtime_overhead_bytes_per_node {
            caps.push(ram.saturating_sub(opts.runtime_overhead_bytes_per_node));
        }
    }

    let sessions = opts.max_sessions.max(1);
    let kv_elem = opts.kv_bytes_per_elem.max(1);
    let mut layer_idx = 0usize;
    for cap in caps {
        let mut used = 0_u64;
        while let Some(layer) = profile.layers.get(layer_idx) {
            let cost = scale(layer.resident_weight_bytes)
                .saturating_add(layer.state_bytes_for_context(opts.context_len, kv_elem, sessions));
            if used.saturating_add(cost) > cap {
                break;
            }
            used = used.saturating_add(cost);
            layer_idx = layer_idx.saturating_add(1);
        }
        if layer_idx >= profile.layers.len() {
            return true;
        }
    }
    false
}

fn estimate_min_homogeneous_phones(
    profile: &ModelShardingProfile,
    psum: &LayerPrefixSums,
    opts: &ClusterPlanOptions,
    phone_ram_bytes: u64,
) -> usize {
    let overhead = opts.runtime_overhead_bytes_per_node;
    let head_fixed = profile
        .embed_weight_bytes
        .saturating_add(profile.head_weight_bytes)
        .saturating_add(overhead);
    if phone_ram_bytes < head_fixed || phone_ram_bytes <= overhead {
        return usize::MAX;
    }
    let worker_cap = phone_ram_bytes.saturating_sub(overhead);
    let num_layers = profile.layers.len();

    let mut phones = 1usize;
    let mut layer_idx = 0usize;
    if opts.head_mode == HeadRoleMode::Hybrid {
        let head_cap = phone_ram_bytes.saturating_sub(head_fixed);
        let mut used = 0_u64;
        while layer_idx < num_layers {
            let cost = psum
                .range_resident(layer_idx, layer_idx + 1)
                .saturating_add(psum.range_state(layer_idx, layer_idx + 1));
            if used.saturating_add(cost) > head_cap {
                break;
            }
            used = used.saturating_add(cost);
            layer_idx += 1;
        }
    }
    while layer_idx < num_layers {
        let first_cost = psum
            .range_resident(layer_idx, layer_idx + 1)
            .saturating_add(psum.range_state(layer_idx, layer_idx + 1));
        if first_cost > worker_cap {
            return usize::MAX;
        }
        phones = phones.saturating_add(1);
        let mut used = first_cost;
        layer_idx += 1;
        while layer_idx < num_layers {
            let cost = psum
                .range_resident(layer_idx, layer_idx + 1)
                .saturating_add(psum.range_state(layer_idx, layer_idx + 1));
            if used.saturating_add(cost) > worker_cap {
                break;
            }
            used = used.saturating_add(cost);
            layer_idx += 1;
        }
    }
    phones
}

pub(super) fn build_mobile_storage_buffer_advisories(
    assignments: &[PlannedPhoneAssignment],
) -> Vec<String> {
    let mut exceeding_nodes = 0usize;
    let mut max_shard_weights = 0_u64;
    for node in assignments {
        if node.resident_weight_bytes > MOBILE_VULKAN_MAX_STORAGE_BUFFER_RANGE_BYTES {
            exceeding_nodes = exceeding_nodes.saturating_add(1);
            max_shard_weights = max_shard_weights.max(node.resident_weight_bytes);
        }
    }
    if exceeding_nodes == 0 {
        return Vec::new();
    }
    let max_gib = u64_to_f64(max_shard_weights) / GIB_F64;
    let ssbo_gib = u64_to_f64(MOBILE_VULKAN_MAX_STORAGE_BUFFER_RANGE_BYTES) / GIB_F64;
    vec![format!(
        "{exceeding_nodes} phone(s) hold up to {max_gib:.2} GiB resident weights (> {ssbo_gib:.2} GiB mobile Vulkan maxStorageBufferRange); bind weights per-layer/per-chunk SSBO rather than one monolithic buffer"
    )]
}

pub(super) fn validate_plan_inputs(
    profile: &ModelShardingProfile,
    nodes: &[PhoneNodeSpec],
    opts: &ClusterPlanOptions,
) -> Result<(), ClusterPlanError> {
    if profile.layers.is_empty() {
        return Err(ClusterPlanError::InvalidInput {
            reason: "model profile must have at least 1 decoder layer".to_owned(),
        });
    }
    if nodes.is_empty() {
        return Err(ClusterPlanError::InvalidInput {
            reason: "phone fleet must contain at least 1 node".to_owned(),
        });
    }
    if nodes.len() > MAX_CLUSTER_PLAN_NODES {
        return Err(ClusterPlanError::InvalidInput {
            reason: format!(
                "phone fleet has {} nodes, exceeding maximum supported ring size ({MAX_CLUSTER_PLAN_NODES})",
                nodes.len()
            ),
        });
    }
    if opts.prefill_microbatch_tokens == 0 {
        return Err(ClusterPlanError::InvalidInput {
            reason: "prefill_microbatch_tokens must be >= 1".to_owned(),
        });
    }
    if opts.kv_bytes_per_elem == 0 {
        return Err(ClusterPlanError::InvalidInput {
            reason: "kv_bytes_per_elem must be >= 1".to_owned(),
        });
    }
    let mut seen_names = BTreeSet::new();
    let mut seen_urls = BTreeSet::new();
    for node in nodes {
        validate_peer_name(&node.name)
            .map_err(|source| ClusterPlanError::InvalidConfig { source })?;
        validate_peer_url(&node.url)
            .map_err(|source| ClusterPlanError::InvalidConfig { source })?;
        if !seen_names.insert(node.name.as_str()) {
            return Err(ClusterPlanError::InvalidInput {
                reason: format!("duplicate phone node name '{}'", node.name),
            });
        }
        let norm_url = node.url.trim_end_matches('/');
        if !seen_urls.insert(norm_url) {
            return Err(ClusterPlanError::InvalidInput {
                reason: format!("duplicate phone node URL '{}'", node.url),
            });
        }
        if !node.mem_bw_gbps.is_finite() || node.mem_bw_gbps <= 0.0 {
            return Err(ClusterPlanError::InvalidInput {
                reason: format!(
                    "phone '{}' must have positive finite mem_bw_gbps, got {}",
                    node.name, node.mem_bw_gbps
                ),
            });
        }
        if !node.link_rtt_ms.is_finite() || node.link_rtt_ms < 0.0 {
            return Err(ClusterPlanError::InvalidInput {
                reason: format!(
                    "phone '{}' must have non-negative finite link_rtt_ms, got {}",
                    node.name, node.link_rtt_ms
                ),
            });
        }
        if !node.link_mbps.is_finite() || node.link_mbps <= 0.0 {
            return Err(ClusterPlanError::InvalidInput {
                reason: format!(
                    "phone '{}' must have positive finite link_mbps, got {}",
                    node.name, node.link_mbps
                ),
            });
        }
    }
    Ok(())
}
