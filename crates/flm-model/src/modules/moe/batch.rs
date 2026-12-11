//! Batched Mixture of Experts execution with pre-allocated CSR workspace.
//!
//! Windowed LBA-Ordered & Residency-Partitioned CSR Expert Execution (`L83.A.7`),
//! and Residency-Aware Cold-Tail Bucket Pruning (`PrefillTailPolicy`) & Dynamic Top-$p$ (`RoutingSpec`) (`L83.A.9`).

use flm_common::{ExpertId, LayerIdx};
use flm_stream::{ExpertStore, IoPool, ResidencyManager};

use crate::modules::moe::{
    ERR_EXPERT_COUNT_EXCEEDS_CSR_CAPACITY, MAX_EXPERTS, MoeBlock, MoeScratch, TokenSlotAssignment,
    WindowedBatchTelemetry, route_tokens_internal,
    scratch::{
        WorkerRoutingSlices, ensure_worker_expert_scratch_warmed, with_worker_expert_scratch,
        with_worker_routing_scratch,
    },
};

const SYNTHETIC_EXPERT_BUNDLE_STRIDE_BYTES: u64 = 3_670_016;

/// Minimum hidden dimension where CPU `MoE` expert evaluation fans out across worker threads (`L175.A.1`).
pub const MIN_PARALLEL_EXPERT_HIDDEN_SIZE: usize = 256;

pub(super) fn forward_hybrid_cold_moe_impl(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    residency: &mut ResidencyManager,
    tracker: &mut flm_stream::EwmaPromotionTracker,
    out_batch: &mut [f32],
) -> flm_stream::Result<flm_stream::HybridMoeStepTelemetry> {
    let routed_per_token = block.route_batch_with_policies(x_batch, num_tokens, None);
    let bundle_refs: Vec<flm_stream::ExpertBundleRef<'_>> = block
        .experts
        .iter()
        .map(super::ExpertBundle::as_bundle_ref)
        .collect();
    let shared_bundle = flm_stream::ExpertBundleRef {
        bit_width: 4,
        gate_w: block.shared_gate_proj.w_q.as_bytes(),
        gate_s: block.shared_gate_proj.scales.as_bytes(),
        gate_b: block.shared_gate_proj.biases.as_bytes(),
        up_w: block.shared_up_proj.w_q.as_bytes(),
        up_s: block.shared_up_proj.scales.as_bytes(),
        up_b: block.shared_up_proj.biases.as_bytes(),
        down_w: block.shared_down_proj.w_q.as_bytes(),
        down_s: block.shared_down_proj.scales.as_bytes(),
        down_b: block.shared_down_proj.biases.as_bytes(),
    };
    let group_size = block
        .experts
        .first()
        .map_or(flm_stream::DEFAULT_HYBRID_GROUP_SIZE, |e| {
            e.up_proj.group_size
        });
    let layer_view = flm_stream::HybridMoeLayerView {
        layer: block.layer_id,
        bundles: &bundle_refs,
        shared_bundle: Some(&shared_bundle),
        dims: flm_stream::HybridMoeDims::new(
            block.hidden_size,
            block.moe_intermediate_size,
            group_size,
        ),
    };
    flm_stream::execute_hybrid_moe_step(
        layer_view,
        &routed_per_token,
        x_batch,
        residency,
        tracker,
        &block.hybrid_execution_policy,
        out_batch,
    )
}

fn evaluate_experts_csr(
    block: &MoeBlock,
    num_tokens: usize,
    batch: &mut crate::modules::moe::MoeBatchScratch,
    filter: Option<&[ExpertId]>,
) {
    let Some(offsets) = batch.expert_offsets.get(..=block.num_experts) else {
        return;
    };
    if block.hidden_size >= MIN_PARALLEL_EXPERT_HIDDEN_SIZE {
        let max_inter_len = num_tokens.saturating_mul(block.moe_intermediate_size);
        ensure_worker_expert_scratch_warmed(block, num_tokens);
        let gathered_x_arena = &batch.gathered_x_arena;
        let exp_out_arena = &mut batch.exp_out_arena;
        flm_common::parallel_scoped::scoped_offset_ranges_mut(
            exp_out_arena,
            offsets,
            block.hidden_size,
            |exp_id| {
                exp_id < block.experts.len()
                    && filter.is_none_or(|allowed| allowed.iter().any(|id| id.get() == exp_id))
            },
            |exp_id, exp_out| {
                let (Some(&start_u32), Some(&end_u32), Some(expert)) = (
                    offsets.get(exp_id),
                    offsets.get(exp_id + 1),
                    block.experts.get(exp_id),
                ) else {
                    return;
                };
                let start_slot = start_u32 as usize;
                let end_slot = end_u32 as usize;
                let m = end_slot.saturating_sub(start_slot);
                if m == 0 {
                    return;
                }
                let Some(gathered_in) = gathered_x_arena
                    .get(start_slot * block.hidden_size..end_slot * block.hidden_size)
                else {
                    return;
                };
                let inter_len = m
                    .saturating_mul(expert.gate_proj.out_features)
                    .max(max_inter_len);
                with_worker_expert_scratch(inter_len, |gate, up, inter| {
                    expert.forward_batch_single_thread_with_scratch_variant(
                        gathered_in,
                        m,
                        block.effective_swiglu_variant(),
                        (gate, up, inter),
                        exp_out,
                    );
                });
            },
        );
        return;
    }

    for (exp_id, expert) in block.experts.iter().enumerate() {
        if filter.is_some_and(|allowed| !allowed.iter().any(|id| id.get() == exp_id)) {
            continue;
        }
        let (Some(&start_u32), Some(&end_u32)) = (offsets.get(exp_id), offsets.get(exp_id + 1))
        else {
            continue;
        };
        let start_slot = start_u32 as usize;
        let end_slot = end_u32 as usize;
        let m = end_slot.saturating_sub(start_slot);
        if m == 0 {
            continue;
        }
        let (Some(gathered_in), Some(exp_out)) = (
            batch
                .gathered_x_arena
                .get(start_slot * block.hidden_size..end_slot * block.hidden_size),
            batch
                .exp_out_arena
                .get_mut(start_slot * block.hidden_size..end_slot * block.hidden_size),
        ) else {
            continue;
        };
        expert.forward_batch_single_thread_with_scratch_variant(
            gathered_in,
            m,
            block.effective_swiglu_variant(),
            (
                &mut batch.expert_gate,
                &mut batch.expert_up,
                &mut batch.expert_inter,
            ),
            exp_out,
        );
    }
}

/// Batched `MoE` forward pass across `num_tokens` tokens, grouping routed tokens by expert ID
/// via pre-allocated CSR scratch and direct weighted scatter-scale-add with zero dynamic heap allocations.
///
/// # Panics
/// Panics if `x_batch.len != num_tokens * block.hidden_size` or `out_batch.len != num_tokens * block.hidden_size`.
pub fn forward_batch(block: &MoeBlock, x_batch: &[f32], num_tokens: usize, out_batch: &mut [f32]) {
    let mut scratch = block.locked_scratch();
    forward_batch_with_scratch(block, x_batch, num_tokens, &mut scratch, out_batch);
}

/// Batched `MoE` forward pass using caller-provided scratch to avoid locking.
///
/// # Panics
/// Panics if `x_batch.len != num_tokens * block.hidden_size` or `out_batch.len != num_tokens * block.hidden_size`.
pub fn forward_batch_with_scratch(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    scratch: &mut MoeScratch,
    out_batch: &mut [f32],
) {
    assert_eq!(x_batch.len(), num_tokens.saturating_mul(block.hidden_size));
    assert_eq!(
        out_batch.len(),
        num_tokens.saturating_mul(block.hidden_size)
    );
    if num_tokens == 0 {
        return;
    }

    if let Some(ref ctx) = block.streaming_context {
        let mut residency_guard = match ctx.residency.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut params = StreamingBatchParams {
            residency: &mut residency_guard,
            store: ctx.store.as_deref(),
            io_pool: ctx.io_pool.as_deref(),
        };
        let telemetry = forward_batch_streaming_with_scratch(
            block,
            x_batch,
            num_tokens,
            &mut params,
            scratch,
            out_batch,
        );
        drop(residency_guard);
        let mut tel_guard = match ctx.last_telemetry.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *tel_guard = telemetry;
        drop(tel_guard);
        return;
    }

    if num_tokens == 1
        && block.routing_spec.is_exact_top_k(block.top_k)
        && block.prefill_tail_policy.is_disabled()
    {
        block.forward_with_scratch(x_batch, None, scratch, out_batch);
        return;
    }

    if !block.routing_spec.is_exact_top_k(block.top_k) || !block.prefill_tail_policy.is_disabled() {
        let mut dummy_residency =
            ResidencyManager::new_with_topology(block.num_experts, &[block.num_experts]);
        let mut params = StreamingBatchParams {
            residency: &mut dummy_residency,
            store: None,
            io_pool: None,
        };
        let telemetry = forward_batch_streaming_with_scratch(
            block,
            x_batch,
            num_tokens,
            &mut params,
            scratch,
            out_batch,
        );
        tracing::trace!(
            resident = telemetry.resident_bucket_count,
            pruned = telemetry.pruned_cold_expert_buckets,
            "Executed policy-routed MoE batch"
        );
        return;
    }

    forward_batch_csr_with_scratch(block, x_batch, num_tokens, scratch, out_batch);
}

fn route_single_token_into_slots(
    block: &MoeBlock,
    x_tok: &[f32],
    tok_slots: &mut [TokenSlotAssignment],
) {
    with_worker_routing_scratch(
        block.num_experts,
        block.n_group,
        block.top_k,
        |WorkerRoutingSlices {
             logits,
             indices,
             weights,
             router,
             ..
         }| {
            block.compute_router_logits(x_tok, logits);
            block.route_topk_into(logits, indices, weights, router);
            for (slot, (&exp_id, &w)) in
                tok_slots.iter_mut().zip(indices.iter().zip(weights.iter()))
            {
                let tok_idx = match u32::try_from(exp_id) {
                    Ok(val) => val,
                    Err(err) => {
                        assert_eq!(exp_id, 0, "routed expert ID {exp_id} overflows u32: {err}");
                        0
                    }
                };
                *slot = TokenSlotAssignment { tok_idx, weight: w };
            }
        },
    );
}

fn route_tokens_csr_batch(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    routing: &mut crate::modules::moe::RoutingScratch,
    batch: &mut crate::modules::moe::MoeBatchScratch,
) {
    if let Some(counts) = batch.expert_counts.get_mut(..block.num_experts) {
        counts.fill(0);
    }

    let total_slots = num_tokens.saturating_mul(block.top_k);
    if num_tokens > 1
        && block.top_k > 0
        && let Some(slots) = batch.flat_token_slots.get_mut(..total_slots)
    {
        ensure_worker_expert_scratch_warmed(block, num_tokens);
        flm_common::parallel_scoped::scoped_chunks_mut(slots, block.top_k, |tok_idx, tok_slots| {
            let Some(x_tok) =
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size)
            else {
                return;
            };
            route_single_token_into_slots(block, x_tok, tok_slots);
        });
        for (flat_idx, slot) in slots.iter().enumerate() {
            let exp_id = slot.tok_idx as usize;
            if let Some(dst_idx) = batch.selected_indices.get_mut(flat_idx) {
                *dst_idx = exp_id;
            }
            if let Some(dst_w) = batch.selected_weights.get_mut(flat_idx) {
                *dst_w = slot.weight;
            }
            if exp_id < block.num_experts
                && let Some(count) = batch.expert_counts.get_mut(exp_id)
            {
                *count += 1;
            }
        }
        return;
    }

    for (x_tok, (tok_indices, tok_weights)) in x_batch
        .chunks_exact(block.hidden_size)
        .take(num_tokens)
        .zip(
            batch
                .selected_indices
                .chunks_exact_mut(block.top_k)
                .zip(batch.selected_weights.chunks_exact_mut(block.top_k)),
        )
    {
        let Some(logits) = batch.computed_logits.get_mut(..block.num_experts) else {
            return;
        };
        block.compute_router_logits(x_tok, logits);
        block.route_topk_into(logits, tok_indices, tok_weights, &mut routing.router);

        for &exp_id in tok_indices.iter() {
            if exp_id < block.num_experts
                && let Some(count) = batch.expert_counts.get_mut(exp_id)
            {
                *count += 1;
            }
        }
    }
}

fn forward_batch_csr_with_scratch(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    scratch: &mut MoeScratch,
    out_batch: &mut [f32],
) {
    assert!(
        block.num_experts <= MAX_EXPERTS,
        "{ERR_EXPERT_COUNT_EXCEEDS_CSR_CAPACITY}"
    );

    let shared_inter = block.shared_gate_proj.out_features;
    let dims = block.scratch_dims();
    let reallocated = scratch.batch.ensure_for(
        num_tokens,
        dims.num_experts,
        dims.top_k,
        dims.hidden_size,
        block.moe_intermediate_size,
        shared_inter,
    );
    if reallocated {
        tracing::debug!(
            num_tokens,
            bytes = scratch.batch.heap_bytes(),
            "Batch scratch resized"
        );
    }

    let MoeScratch {
        ref mut routing,
        ref mut batch,
        ..
    } = *scratch;

    route_tokens_csr_batch(block, x_batch, num_tokens, routing, batch);

    if let Some(first_offset) = batch.expert_offsets.first_mut() {
        *first_offset = 0;
    }
    for e in 0..block.num_experts {
        let prev = match batch.expert_offsets.get(e) {
            Some(&val) => val,
            None => 0,
        };
        let cnt = match batch.expert_counts.get(e) {
            Some(&val) => val,
            None => 0,
        };
        if let Some(next_slot) = batch.expert_offsets.get_mut(e + 1) {
            *next_slot = prev + cnt;
        }
    }

    let mut curr_offsets = [0u32; MAX_EXPERTS];
    if let (Some(dst), Some(src)) = (
        curr_offsets.get_mut(..block.num_experts),
        batch.expert_offsets.get(..block.num_experts),
    ) {
        dst.copy_from_slice(src);
    }

    for tok_idx in 0..num_tokens {
        for slot_idx in 0..block.top_k {
            let flat_idx = tok_idx * block.top_k + slot_idx;
            let (Some(&exp_id), Some(&weight)) = (
                batch.selected_indices.get(flat_idx),
                batch.selected_weights.get(flat_idx),
            ) else {
                continue;
            };
            if exp_id < block.num_experts
                && let Some(curr) = curr_offsets.get_mut(exp_id)
            {
                let write_pos = *curr as usize;
                *curr += 1;
                if let Some(sel_slot) = batch.selected_indices.get_mut(flat_idx) {
                    *sel_slot = write_pos;
                }
                if let Some(slot_out) = batch.flat_token_slots.get_mut(write_pos) {
                    *slot_out = TokenSlotAssignment {
                        tok_idx: match u32::try_from(tok_idx).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        },
                        weight,
                    };
                }
            }
        }
    }

    for e in 0..block.num_experts {
        let (Some(&start_u32), Some(&end_u32)) =
            (batch.expert_offsets.get(e), batch.expert_offsets.get(e + 1))
        else {
            continue;
        };
        let start_slot = start_u32 as usize;
        let end_slot = end_u32 as usize;
        for slot in start_slot..end_slot {
            let Some(assign) = batch.flat_token_slots.get(slot) else {
                continue;
            };
            let tok_idx = assign.tok_idx as usize;
            if let (Some(src), Some(dst)) = (
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
                batch
                    .gathered_x_arena
                    .get_mut(slot * block.hidden_size..(slot + 1) * block.hidden_size),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }

    evaluate_experts_csr(block, num_tokens, batch, None);

    out_batch.fill(0.0);
    for tok_idx in 0..num_tokens {
        let Some(out_tok) =
            out_batch.get_mut(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size)
        else {
            continue;
        };
        for slot_idx in 0..block.top_k {
            let flat_idx = tok_idx * block.top_k + slot_idx;
            let (Some(&arena_slot), Some(&weight)) = (
                batch.selected_indices.get(flat_idx),
                batch.selected_weights.get(flat_idx),
            ) else {
                continue;
            };
            let Some(exp_row) = batch
                .exp_out_arena
                .get(arena_slot * block.hidden_size..(arena_slot + 1) * block.hidden_size)
            else {
                continue;
            };
            for (o, &eo) in out_tok.iter_mut().zip(exp_row.iter()) {
                *o += weight * eo;
            }
        }
    }

    execute_shared_expert_batch(block, x_batch, num_tokens, batch, out_batch);
}

/// Execution parameters for streaming batch MoE execution (`L83.A.7`).
#[derive(Debug)]
pub struct StreamingBatchParams<'a> {
    /// Mutable residency manager tracking LRU and disk faults.
    pub residency: &'a mut ResidencyManager,
    /// Optional underlying storage for cold expert weight paging.
    pub store: Option<&'a ExpertStore>,
    /// Optional thread pool for async prefetch I/O.
    pub io_pool: Option<&'a IoPool>,
}

/// Windowed LBA-Ordered & Residency-Partitioned CSR `MoE` execution (`L83.A.7` & `L83.A.9`).
pub fn forward_batch_streaming(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    residency: &mut ResidencyManager,
    store: Option<&ExpertStore>,
    io_pool: Option<&IoPool>,
    out_batch: &mut [f32],
) -> WindowedBatchTelemetry {
    let mut scratch = block.locked_scratch();
    let mut params = StreamingBatchParams {
        residency,
        store,
        io_pool,
    };
    forward_batch_streaming_with_scratch(
        block,
        x_batch,
        num_tokens,
        &mut params,
        &mut scratch,
        out_batch,
    )
}

/// Windowed LBA-Ordered & Residency-Partitioned CSR `MoE` execution with caller-provided scratch.
/// Windowed streaming MoE forward execution.
///
/// # Panics
/// Panics if `x_batch.len != num_tokens * block.hidden_size` or `out_batch.len != num_tokens * block.hidden_size`.
pub fn forward_batch_streaming_with_scratch(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    params: &mut StreamingBatchParams<'_>,
    scratch: &mut MoeScratch,
    out_batch: &mut [f32],
) -> WindowedBatchTelemetry {
    let StreamingBatchParams {
        residency,
        store,
        io_pool: _,
    } = params;
    let store = *store;
    assert_eq!(x_batch.len(), num_tokens.saturating_mul(block.hidden_size));
    assert_eq!(
        out_batch.len(),
        num_tokens.saturating_mul(block.hidden_size)
    );
    let mut telemetry = WindowedBatchTelemetry::default();
    if num_tokens == 0 {
        return telemetry;
    }

    assert!(
        block.num_experts <= MAX_EXPERTS,
        "{ERR_EXPERT_COUNT_EXCEEDS_CSR_CAPACITY}"
    );

    let (token_routes, pruned_cold_buckets) =
        route_tokens_internal(block, x_batch, num_tokens, Some(residency));
    telemetry.pruned_cold_expert_buckets = pruned_cold_buckets;

    let shared_inter = block.shared_gate_proj.out_features;
    let dims = block.scratch_dims();
    if scratch.batch.ensure_for(
        num_tokens,
        dims.num_experts,
        dims.top_k,
        dims.hidden_size,
        block.moe_intermediate_size,
        shared_inter,
    ) {
        tracing::debug!(
            num_tokens,
            bytes = scratch.batch.heap_bytes(),
            "Streaming batch scratch resized"
        );
    }

    let batch = &mut scratch.batch;
    if let Some(counts) = batch.expert_counts.get_mut(..block.num_experts) {
        counts.fill(0);
    }

    for (idxs, _) in &token_routes {
        for &exp_id in idxs {
            if exp_id < block.num_experts
                && let Some(cnt) = batch.expert_counts.get_mut(exp_id)
            {
                *cnt += 1;
            }
        }
    }

    if let Some(first) = batch.expert_offsets.first_mut() {
        *first = 0;
    }
    for e in 0..block.num_experts {
        let prev = match batch.expert_offsets.get(e) {
            Some(&v) => v,
            None => 0,
        };
        let cnt = match batch.expert_counts.get(e) {
            Some(&v) => v,
            None => 0,
        };
        if let Some(next) = batch.expert_offsets.get_mut(e + 1) {
            *next = prev + cnt;
        }
    }

    let mut curr_offsets = [0u32; MAX_EXPERTS];
    if let (Some(dst), Some(src)) = (
        curr_offsets.get_mut(..block.num_experts),
        batch.expert_offsets.get(..block.num_experts),
    ) {
        dst.copy_from_slice(src);
    }

    if let Some(indices) = batch
        .selected_indices
        .get_mut(..num_tokens.saturating_mul(block.top_k))
    {
        indices.fill(usize::MAX);
    }
    if let Some(weights) = batch
        .selected_weights
        .get_mut(..num_tokens.saturating_mul(block.top_k))
    {
        weights.fill(0.0);
    }

    for (tok_idx, (idxs, weights)) in token_routes.iter().enumerate() {
        for (slot_idx, (&exp_id, &raw_w)) in idxs.iter().zip(weights.iter()).enumerate() {
            if exp_id < block.num_experts
                && let Some(curr) = curr_offsets.get_mut(exp_id)
            {
                let write_pos = *curr as usize;
                *curr += 1;
                let tok_idx_u32 = match u32::try_from(tok_idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                if let Some(slot) = batch.flat_token_slots.get_mut(write_pos) {
                    *slot = TokenSlotAssignment {
                        tok_idx: tok_idx_u32,
                        weight: raw_w,
                    };
                }
                if slot_idx < block.top_k {
                    let flat_idx = tok_idx * block.top_k + slot_idx;
                    if let Some(sel_slot) = batch.selected_indices.get_mut(flat_idx) {
                        *sel_slot = write_pos;
                    }
                    if let Some(sel_w) = batch.selected_weights.get_mut(flat_idx) {
                        *sel_w = raw_w;
                    }
                }
            }
        }
    }

    for e in 0..block.num_experts {
        let (Some(&start_u32), Some(&end_u32)) =
            (batch.expert_offsets.get(e), batch.expert_offsets.get(e + 1))
        else {
            continue;
        };
        let start_slot = start_u32 as usize;
        let end_slot = end_u32 as usize;
        for slot in start_slot..end_slot {
            let Some(&assign) = batch.flat_token_slots.get(slot) else {
                continue;
            };
            let tok_idx = assign.tok_idx as usize;
            let (Some(src), Some(dst)) = (
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
                batch
                    .gathered_x_arena
                    .get_mut(slot * block.hidden_size..(slot + 1) * block.hidden_size),
            ) else {
                continue;
            };
            dst.copy_from_slice(src);
        }
    }

    let active_experts: Vec<ExpertId> = (0..block.num_experts)
        .filter(|&e| batch.expert_counts.get(e).is_some_and(|&c| c > 0))
        .map(ExpertId::new)
        .collect();

    let (resident_buckets, missing_buckets) =
        residency.partition_active_experts(block.layer_id, &active_experts);
    telemetry.resident_bucket_count = resident_buckets.len();
    telemetry.unique_cold_expert_loads = missing_buckets.len();

    evaluate_experts_csr(block, num_tokens, batch, Some(&resident_buckets));

    if !missing_buckets.is_empty() {
        execute_missing_windows_streaming(
            block,
            store,
            residency,
            batch,
            &missing_buckets,
            &mut telemetry,
        );
    }

    scatter_expert_outputs_to_batch(block, num_tokens, batch, out_batch);
    execute_shared_expert_batch(block, x_batch, num_tokens, batch, out_batch);
    telemetry
}

fn scatter_expert_outputs_to_batch(
    block: &MoeBlock,
    num_tokens: usize,
    batch: &crate::modules::moe::MoeBatchScratch,
    out_batch: &mut [f32],
) {
    out_batch.fill(0.0);
    for tok_idx in 0..num_tokens {
        let Some(out_tok) =
            out_batch.get_mut(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size)
        else {
            continue;
        };
        for slot_idx in 0..block.top_k {
            let flat_idx = tok_idx * block.top_k + slot_idx;
            let (Some(&arena_slot), Some(&weight)) = (
                batch.selected_indices.get(flat_idx),
                batch.selected_weights.get(flat_idx),
            ) else {
                continue;
            };
            if arena_slot == usize::MAX || weight == 0.0 {
                continue;
            }
            let Some(exp_row) = batch
                .exp_out_arena
                .get(arena_slot * block.hidden_size..(arena_slot + 1) * block.hidden_size)
            else {
                continue;
            };
            for (dst, &src) in out_tok.iter_mut().zip(exp_row.iter()) {
                *dst += weight * src;
            }
        }
    }
}

fn execute_missing_windows_streaming(
    block: &MoeBlock,
    store: Option<&ExpertStore>,
    residency: &mut ResidencyManager,
    batch: &mut crate::modules::moe::MoeBatchScratch,
    missing_buckets: &[ExpertId],
    telemetry: &mut WindowedBatchTelemetry,
) {
    let window_cap = residency.ephemeral_window_size().max(1);

    let mut missing_with_lba: Vec<(ExpertId, u64)> = missing_buckets
        .iter()
        .copied()
        .map(|exp_id| {
            let lba =
                match store.and_then(
                    |s| match s.bundle_offset_bytes_u64(block.layer_id, exp_id) {
                        Ok(offset) => Some(offset),
                        Err(err) => {
                            tracing::trace!("bundle offset error: {err}");
                            None
                        }
                    },
                ) {
                    Some(offset) => offset,
                    None => {
                        ((block.layer_id.get() * block.num_experts + exp_id.get()) as u64)
                            * SYNTHETIC_EXPERT_BUNDLE_STRIDE_BYTES
                    }
                };
            (exp_id, lba)
        })
        .collect();
    missing_with_lba.sort_by_key(|&(_, lba)| lba);

    for window in missing_with_lba.chunks(window_cap) {
        telemetry.window_count += 1;
        let win_ids: Vec<ExpertId> = window.iter().map(|&(id, _)| id).collect();

        let win_offsets: Vec<u64> = if let Some(expert_store) = store {
            let win_pairs: Vec<(LayerIdx, ExpertId)> = win_ids
                .iter()
                .map(|&exp_id| (block.layer_id, exp_id))
                .collect();
            match expert_store.prefetch_window(&win_pairs) {
                Ok(bundles) => bundles.iter().map(|b| b.offset).collect(),
                Err(err) => {
                    tracing::debug!("prefetch window fallback: {err}");
                    window.iter().map(|&(_, lba)| lba).collect()
                }
            }
        } else {
            window.iter().map(|&(_, lba)| lba).collect()
        };
        telemetry.window_offsets.push(win_offsets);

        for &exp_id in &win_ids {
            match residency.admit_and_pin_ephemeral(block.layer_id, exp_id) {
                Ok(_slot) => {
                    telemetry.peak_pinned_slots =
                        telemetry.peak_pinned_slots.max(residency.num_pinned());
                }
                Err(err) => {
                    tracing::warn!("residency pinning failed: {err}");
                    telemetry.slot_exhausted_errors += 1;
                }
            }
        }

        let max_slots = batch
            .expert_offsets
            .get(block.num_experts)
            .map_or(0usize, |&v| v as usize);
        evaluate_experts_csr(block, max_slots.max(1), batch, Some(&win_ids));

        residency.unpin_layer_experts(block.layer_id, &win_ids);
    }
}

fn execute_shared_expert_batch(
    block: &MoeBlock,
    x_batch: &[f32],
    num_tokens: usize,
    batch: &mut crate::modules::moe::MoeBatchScratch,
    out_batch: &mut [f32],
) {
    let shared_inter = block.shared_gate_proj.out_features;
    if shared_inter == 0 {
        return;
    }
    let total_shared_inter = num_tokens * shared_inter;
    let total_hidden = num_tokens * block.hidden_size;

    if let (Some(gate_buf), Some(up_buf)) = (
        batch.shared_gate.get_mut(..total_shared_inter),
        batch.shared_up.get_mut(..total_shared_inter),
    ) {
        crate::modules::linear::QuantLinear::forward_group(
            [&block.shared_gate_proj, &block.shared_up_proj],
            x_batch,
            num_tokens,
            [gate_buf, up_buf],
        );
    }
    if let (Some(gate_buf), Some(up_buf)) = (
        batch.shared_gate.get_mut(..total_shared_inter),
        batch.shared_up.get(..total_shared_inter),
    ) {
        let variant = block.effective_swiglu_variant();
        if variant.is_custom() {
            for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g = flm_ops::kernels::norm_lowrank_gated::swiglu_variant_scalar(variant, *g, u);
            }
        } else {
            flm_ops::kernels::elementwise::swiglu_inplace_cpu(gate_buf, up_buf);
        }
    }
    if let (Some(gate_buf), Some(out_buf)) = (
        batch.shared_gate.get(..total_shared_inter),
        batch.shared_out.get_mut(..total_hidden),
    ) {
        block
            .shared_down_proj
            .forward_batch(gate_buf, num_tokens, out_buf);
    }

    if let Some(ref gate_vec) = block.shared_expert_gate {
        for tok_idx in 0..num_tokens {
            let (Some(x_tok), Some(sh_row), Some(out_tok)) = (
                x_batch.get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
                batch
                    .shared_out
                    .get(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
                out_batch.get_mut(tok_idx * block.hidden_size..(tok_idx + 1) * block.hidden_size),
            ) else {
                continue;
            };
            let dot: f32 = x_tok
                .iter()
                .zip(gate_vec.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let scale = 1.0 / (1.0 + (-dot).exp());
            for (dst, &src) in out_tok.iter_mut().zip(sh_row.iter()) {
                *dst += scale * src;
            }
        }
    } else if let Some(sh_out) = batch.shared_out.get(..total_hidden) {
        for (dst, &src) in out_batch.iter_mut().zip(sh_out.iter()) {
            *dst += src;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_expert_csr_bit_exact_parity_with_single_token() {
        let hidden = MIN_PARALLEL_EXPERT_HIDDEN_SIZE;
        let inter = 256usize;
        let num_experts = 16usize;
        let top_k = 4usize;
        let num_tokens = 8usize;

        let mut block = MoeBlock::zeros(hidden, inter, num_experts, top_k);
        for (idx, w) in block.gate_weight.iter_mut().enumerate() {
            let phase = u16::try_from(idx % 37).expect("phase fits u16");
            *w = (f32::from(phase) - 18.0) * 0.01;
        }
        let words_per_hidden = hidden.div_euclid(8);
        let groups_per_hidden = hidden.div_euclid(64);
        let words_per_inter = inter.div_euclid(8);
        let groups_per_inter = inter.div_euclid(64);
        for (exp_idx, exp) in block.experts.iter_mut().enumerate() {
            let exp_u32 = u32::try_from(exp_idx + 1).expect("exp_idx fits u32");
            let scale_val = f32::from(u8::try_from(exp_idx + 1).expect("exp_idx fits u8")) * 0.02;
            let scale_bf16 = half::bf16::from_f32(scale_val);
            let bias_bf16 = half::bf16::from_f32(-scale_val * 4.0);
            exp.gate_proj = crate::modules::linear::QuantLinear::new(
                hidden,
                inter,
                64,
                vec![0x9653_1248_u32 ^ exp_u32; words_per_hidden * inter],
                vec![scale_bf16; groups_per_hidden * inter],
                vec![bias_bf16; groups_per_hidden * inter],
            );
            exp.up_proj = crate::modules::linear::QuantLinear::new(
                hidden,
                inter,
                64,
                vec![0x7531_ECA8_u32 ^ exp_u32; words_per_hidden * inter],
                vec![half::bf16::from_f32(scale_val * 0.8); groups_per_hidden * inter],
                vec![half::bf16::from_f32(-scale_val * 3.0); groups_per_hidden * inter],
            );
            exp.down_proj = crate::modules::linear::QuantLinear::new(
                inter,
                hidden,
                64,
                vec![0x2468_ACE0_u32 ^ exp_u32; words_per_inter * hidden],
                vec![half::bf16::from_f32(scale_val * 0.5); groups_per_inter * hidden],
                vec![half::bf16::from_f32(-scale_val * 2.0); groups_per_inter * hidden],
            );
        }

        let x_batch: Vec<f32> = (0..num_tokens * hidden)
            .map(|i| {
                let phase = u16::try_from(i % 53).expect("phase fits u16");
                (f32::from(phase) - 26.0) * 0.03
            })
            .collect();
        let mut batch_out = vec![0.0f32; num_tokens * hidden];
        forward_batch(&block, &x_batch, num_tokens, &mut batch_out);

        let mut single_out = vec![0.0f32; num_tokens * hidden];
        for (x_tok, out_tok) in x_batch
            .chunks_exact(hidden)
            .zip(single_out.chunks_exact_mut(hidden))
        {
            block.forward(x_tok, out_tok);
        }

        for (i, (&b, &s)) in batch_out.iter().zip(single_out.iter()).enumerate() {
            assert_eq!(
                b.to_bits(),
                s.to_bits(),
                "0-ULP mismatch at element {i}: batch={b} vs single={s}"
            );
        }

        let batch_routes = block.route_batch_with_policies(&x_batch, num_tokens, None);
        assert_eq!(batch_routes.len(), num_tokens);
        for (tok_idx, x_tok) in x_batch.chunks_exact(hidden).enumerate() {
            let single_route = block.route_batch_with_policies(x_tok, 1, None);
            assert_eq!(
                batch_routes[tok_idx], single_route[0],
                "parallel token router mismatch at token {tok_idx}"
            );
        }
    }
}
