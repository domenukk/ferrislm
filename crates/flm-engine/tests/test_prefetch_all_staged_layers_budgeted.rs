// verification-level: V5
//! Acceptance test for `L100.A.1`: at the token boundary `trigger_prerouter_prefetch_all` tickets
//! every staged consumer layer nearest-first under a slot budget instead of truncating the staged
//! layers to `prefetch_depth`.
//!
//! Tickets are observed through the coordinator's residency: a predicted expert that received a
//! ticket is `Residency::Loading` right after the boundary call, one that did not stays `Absent`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, Residency, ResidencyManager, SlotPool, StreamOptions,
    VulkanSlotPool,
    prefetch::boundary::{MAX_BOUNDARY_PREFETCH_TICKETS, PREFETCH_SLOT_RESERVE},
};
use gpu_compute::vulkan::Context;

/// Layers of the synthetic model: owners `7..=22` stage predictions for consumers `8..=23`.
const NUM_LAYERS: usize = 24;
/// First consumer layer with a staged prediction.
const FIRST_CONSUMER_LAYER: usize = 8;
/// Number of consumer layers with a staged prediction.
const NUM_STAGED_LAYERS: usize = 16;
/// Routed experts per MoE layer in the residency topology.
const EXPERTS_PER_LAYER: usize = 32;
/// Predicted experts per consumer layer (the router `top_k` the coordinator budgets with).
const TOP_K: usize = 4;
/// Layers the constrained budget must cover exactly.
const NEAREST_LAYERS_IN_BUDGET: usize = 3;
/// Slot pool that comfortably fits every staged prediction plus the reserve.
const AMPLE_SLOTS: usize = 128;
/// Reserve the coordinator keeps for demand repairs at this `TOP_K`.
const EFFECTIVE_RESERVE: usize = if PREFETCH_SLOT_RESERVE > TOP_K {
    PREFETCH_SLOT_RESERVE
} else {
    TOP_K
};
/// Pool size whose budget above the reserve is exactly `NEAREST_LAYERS_IN_BUDGET × TOP_K`.
const BUDGETED_SLOTS: usize = NEAREST_LAYERS_IN_BUDGET * TOP_K + EFFECTIVE_RESERVE;
/// First layer whose experts fill the pool in the steady-state scenario.
const FILLER_FIRST_LAYER: usize = 1;
/// Synthetic model geometry (only the layer count matters for `SessionState::from_config`).
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;
/// One worker keeps the (deliberately failing) background loads out of the way.
const IO_THREADS: usize = 1;

const _: () = assert!(
    NUM_STAGED_LAYERS * TOP_K <= MAX_BOUNDARY_PREFETCH_TICKETS,
    "the ample scenario must fit into one boundary batch"
);
const _: () = assert!(
    NUM_STAGED_LAYERS * TOP_K + EFFECTIVE_RESERVE <= AMPLE_SLOTS,
    "the ample pool must hold every staged prediction plus the reserve"
);
const _: () = assert!(
    FIRST_CONSUMER_LAYER + NUM_STAGED_LAYERS <= NUM_LAYERS,
    "staged consumers must exist in the synthetic model"
);
const _: () = assert!(
    (FIRST_CONSUMER_LAYER - FILLER_FIRST_LAYER) * EXPERTS_PER_LAYER >= AMPLE_SLOTS,
    "steady-state fillers must come from layers below the first consumer"
);

/// Consumer layers with a staged prediction, nearest first.
fn staged_consumer_layers() -> impl Iterator<Item = usize> {
    FIRST_CONSUMER_LAYER..FIRST_CONSUMER_LAYER + NUM_STAGED_LAYERS
}

/// Deterministic per-layer prediction: `TOP_K` distinct experts shifted by the layer index.
fn predicted_experts(layer: usize) -> Vec<usize> {
    (0..TOP_K)
        .map(|slot| (layer + slot) % EXPERTS_PER_LAYER)
        .collect()
}

fn empty_expert_store() -> Arc<ExpertStore> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(b"{}");
    let safetensors = SafeTensors::from_bytes(raw).expect("empty safetensors header parses");
    Arc::new(ExpertStore::new(Arc::new(safetensors)))
}

fn synthetic_config() -> ModelConfig {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: EXPERTS_PER_LAYER,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config parses")
}

/// Residency topology: layer 0 is dense, every other layer routes `EXPERTS_PER_LAYER` experts.
fn residency_with_topology(num_slots: usize) -> ResidencyManager {
    let mut counts = [EXPERTS_PER_LAYER; NUM_LAYERS];
    counts[0] = 0;
    ResidencyManager::new_with_topology(num_slots, &counts)
}

/// Session with a streaming coordinator over `residency` and a prediction staged for every
/// consumer layer, ready for the token-boundary prefetch call.
fn session_with_staged_predictions(residency: ResidencyManager) -> SessionState {
    let ctx = Context::new().expect("Vulkan (Lavapipe) context");
    let options = StreamOptions {
        slots: AMPLE_SLOTS,
        ..StreamOptions::default()
    };
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(&ctx, &options).expect("slot pool"));
    let io_pool = Arc::new(IoPool::new(
        empty_expert_store(),
        Arc::clone(&slot_pool),
        IO_THREADS,
    ));
    let mut coordinator = PrefetchCoordinator::new(residency, io_pool, slot_pool, &options);
    coordinator
        .set_routing_top_k(TOP_K)
        .expect("routing top_k within the stack bound");

    let mut state = SessionState::from_config(&synthetic_config()).with_coordinator(coordinator);
    for layer in staged_consumer_layers() {
        state
            .predicted_experts
            .insert(layer, predicted_experts(layer));
    }
    state
}

fn residency_of(state: &SessionState) -> &ResidencyManager {
    state
        .coordinator
        .as_ref()
        .expect("session carries a coordinator")
        .residency()
}

/// `true` when every predicted expert of `layer` holds an in-flight ticket.
fn layer_fully_ticketed(state: &SessionState, layer: usize) -> bool {
    let residency = residency_of(state);
    predicted_experts(layer).into_iter().all(|expert| {
        matches!(
            residency.peek(LayerIdx::new(layer), ExpertId::new(expert)),
            Residency::Loading(_)
        )
    })
}

/// `true` when no predicted expert of `layer` was touched by the boundary prefetch.
fn layer_untouched(state: &SessionState, layer: usize) -> bool {
    let residency = residency_of(state);
    predicted_experts(layer).into_iter().all(|expert| {
        matches!(
            residency.peek(LayerIdx::new(layer), ExpertId::new(expert)),
            Residency::Absent
        )
    })
}

#[test]
fn ample_slots_ticket_every_staged_consumer_layer() {
    let mut state = session_with_staged_predictions(residency_with_topology(AMPLE_SLOTS));
    let free_before = residency_of(&state).free_count();

    let issued = state
        .trigger_prerouter_prefetch_all()
        .expect("boundary prefetch succeeds");

    assert_eq!(
        issued,
        NUM_STAGED_LAYERS * TOP_K,
        "every predicted expert of every staged layer must receive a ticket"
    );
    for layer in staged_consumer_layers() {
        assert!(
            layer_fully_ticketed(&state, layer),
            "consumer layer {layer} must be ticketed at the token boundary"
        );
    }
    assert_eq!(
        residency_of(&state).free_count(),
        free_before - issued,
        "each ticket must claim exactly one free slot"
    );
}

#[test]
fn budget_of_three_top_k_tickets_exactly_the_three_nearest_layers() {
    let mut state = session_with_staged_predictions(residency_with_topology(BUDGETED_SLOTS));

    let issued = state
        .trigger_prerouter_prefetch_all()
        .expect("boundary prefetch succeeds");

    assert_eq!(
        issued,
        NEAREST_LAYERS_IN_BUDGET * TOP_K,
        "the budget above the reserve is exactly {NEAREST_LAYERS_IN_BUDGET} layers of {TOP_K}"
    );
    for layer in staged_consumer_layers().take(NEAREST_LAYERS_IN_BUDGET) {
        assert!(
            layer_fully_ticketed(&state, layer),
            "nearest consumer layer {layer} must be ticketed"
        );
    }
    for layer in staged_consumer_layers().skip(NEAREST_LAYERS_IN_BUDGET) {
        assert!(
            layer_untouched(&state, layer),
            "consumer layer {layer} lies beyond the budget and must stay absent"
        );
    }
    assert_eq!(
        residency_of(&state).free_count(),
        EFFECTIVE_RESERVE,
        "the reserve must remain free for High-priority demand repairs"
    );
}

#[test]
fn steady_state_pool_full_of_unpinned_residents_still_tickets_every_layer() {
    let mut residency = residency_with_topology(AMPLE_SLOTS);
    let filler_keys = (FILLER_FIRST_LAYER..FIRST_CONSUMER_LAYER)
        .flat_map(|layer| (0..EXPERTS_PER_LAYER).map(move |expert| (layer, expert)));
    for (slot, (layer, expert)) in filler_keys.take(AMPLE_SLOTS).enumerate() {
        residency.mark_resident(
            LayerIdx::new(layer),
            ExpertId::new(expert),
            SlotId::new(slot),
        );
    }
    assert_eq!(residency.free_count(), 0, "the pool must start full");
    let mut state = session_with_staged_predictions(residency);

    let issued = state
        .trigger_prerouter_prefetch_all()
        .expect("boundary prefetch evicts unpinned residents");

    assert_eq!(
        issued,
        NUM_STAGED_LAYERS * TOP_K,
        "unpinned residents are evictable budget, not a reason to skip layers"
    );
    for layer in staged_consumer_layers() {
        assert!(
            layer_fully_ticketed(&state, layer),
            "consumer layer {layer} must be ticketed from evicted slots"
        );
    }
    assert_eq!(
        residency_of(&state).num_resident(),
        AMPLE_SLOTS - issued,
        "each ticket must evict exactly one unpinned resident"
    );
}
