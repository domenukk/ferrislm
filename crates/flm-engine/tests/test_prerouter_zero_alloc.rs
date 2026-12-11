// verification-level: V5
//! Zero-allocation `PreparedGraph::try_take_into` and UMA Coprocessor Bridge tests (`L75.H.6`).
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_engine::oracle::{PrerouterOracle, PrerouterRoutingConfig};
use flm_ops::graph::{CpuGraph, PrerouterWeights};
use graph_device::{Deadline, OracleTier, PreparedGraph, Ticket};

struct CountingAllocator;

static TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to std::alloc::System while incrementing an atomic counter when enabled.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards exact layout to System allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwards exact pointer and layout to System allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

const NUM_POLLS: usize = 32;

#[test]
fn test_prerouter_try_take_into_zero_alloc_32_polls() {
    let weights = Arc::new(PrerouterWeights::conformance());
    let feat_dim = weights.feat_dim;
    let num_experts = weights.num_experts;

    let graph: Arc<dyn PreparedGraph> =
        Arc::new(CpuGraph::new(Arc::clone(&weights)).expect("CpuGraph init must succeed"));
    let mut oracle = PrerouterOracle::new(Arc::clone(&graph), OracleTier::Tier4CpuScalarReference);

    let features: Vec<f32> = (0..feat_dim)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.01)
                .sin()
        })
        .collect();
    let mut tickets: Vec<Ticket> = Vec::with_capacity(NUM_POLLS);

    // Pre-submit 32 jobs and wait briefly for the background worker to complete them so
    // the 32 hot-path `try_take_into` polls measure strictly the polling & output write path.
    for _ in 0..NUM_POLLS {
        let ticket = graph
            .submit(&features, Some(Deadline::from_millis(5_000)))
            .expect("submit must succeed");
        tickets.push(ticket);
    }

    // Wait until all 32 tickets report ready
    for &ticket in &tickets {
        for _ in 0..500 {
            if graph.is_ready(ticket).unwrap_or(false) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            graph.is_ready(ticket).expect("is_ready must succeed"),
            "ticket {ticket:?} must complete before zero-alloc poll measurement"
        );
    }

    // Ensure background worker thread has completely finished processing the batch and parked on recv()
    std::thread::sleep(Duration::from_millis(10));

    let mut scratch_prerouter_logits = vec![0.0f32; num_experts];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING_ENABLED.store(true, Ordering::SeqCst);

    for &ticket in &tickets {
        let ready = graph
            .try_take_into(ticket, &mut scratch_prerouter_logits)
            .expect("try_take_into must succeed");
        assert!(ready, "ticket must be ready");
    }

    TRACKING_ENABLED.store(false, Ordering::SeqCst);
    let total_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        total_allocs, 0,
        "PreparedGraph::try_take_into across {NUM_POLLS} polls must perform 0 heap allocations (got {total_allocs})"
    );
    assert!(
        scratch_prerouter_logits.iter().any(|&v| v != 0.0),
        "scratch_prerouter_logits must be populated with non-zero logits"
    );

    // Also verify PrerouterOracle::try_take_into end-to-end
    let _ticket = oracle
        .submit_features(8, &features, Some(Deadline::from_millis(5_000)))
        .expect("oracle submit_features must succeed");
    for _ in 0..500 {
        if oracle.is_ready(8).unwrap_or(false) {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let took = oracle
        .try_take_into(8, &mut scratch_prerouter_logits)
        .expect("oracle try_take_into must succeed");
    assert!(took, "PrerouterOracle::try_take_into must return true");
}

/// Consumer layers with one in-flight ticket each; one `take_prediction` per layer per round.
const NUM_LAYERS: usize = NUM_POLLS;
/// `is_ready` polls (1 ms apart) before a ticket is declared stuck.
const READY_POLL_LIMIT: usize = 500;
/// Submission deadline generous enough that a loaded host never expires a ticket.
const SUBMIT_DEADLINE_MS: u64 = 5_000;

/// Submits `features` for every layer and waits (test-only sleep) until every ticket is ready,
/// so the measured `take_prediction` calls exercise only the poll-and-resolve path.
fn submit_all_and_wait(oracle: &mut PrerouterOracle, features: &[f32]) {
    for layer in 0..NUM_LAYERS {
        let ticket = oracle
            .submit_features(
                layer,
                features,
                Some(Deadline::from_millis(SUBMIT_DEADLINE_MS)),
            )
            .expect("submit_features must succeed");
        assert!(
            ticket.is_some(),
            "oracle without a graph cannot be measured"
        );
    }
    for layer in 0..NUM_LAYERS {
        for _ in 0..READY_POLL_LIMIT {
            if oracle.is_ready(layer).unwrap_or(false) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            oracle.is_ready(layer).expect("is_ready must succeed"),
            "layer {layer} must complete before the measured polls"
        );
    }
}

#[test]
fn test_prerouter_take_prediction_zero_alloc_32_polls() {
    let weights = Arc::new(PrerouterWeights::conformance());
    let feat_dim = weights.feat_dim;
    let num_experts = weights.num_experts;

    let graph: Arc<dyn PreparedGraph> =
        Arc::new(CpuGraph::new(Arc::clone(&weights)).expect("CpuGraph init must succeed"));
    let mut oracle = PrerouterOracle::new(graph, OracleTier::Tier4CpuScalarReference);
    oracle.set_routing_config(PrerouterRoutingConfig {
        num_experts,
        ..PrerouterRoutingConfig::default()
    });
    let selected_experts = oracle.routing_config().selected_experts();

    let features: Vec<f32> = (0..feat_dim)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.01)
                .sin()
        })
        .collect();

    // Warm-up round: the first resolution of each layer creates its retained prediction slot.
    submit_all_and_wait(&mut oracle, &features);
    for layer in 0..NUM_LAYERS {
        assert!(
            oracle.take_prediction(layer).is_some(),
            "warm-up take_prediction({layer}) must resolve"
        );
    }

    // Measured round: every layer is resubmitted (superseding its slot) and complete, then only
    // the production entry point runs while the allocator is counted.
    submit_all_and_wait(&mut oracle, &features);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING_ENABLED.store(true, Ordering::SeqCst);

    let mut resolved = 0_usize;
    for layer in 0..NUM_LAYERS {
        if oracle.take_prediction(layer).is_some() {
            resolved += 1;
        }
    }

    TRACKING_ENABLED.store(false, Ordering::SeqCst);
    let total_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        resolved, NUM_LAYERS,
        "every measured take_prediction must resolve a completed ticket"
    );
    assert_eq!(
        total_allocs, 0,
        "PrerouterOracle::take_prediction across {NUM_POLLS} polls must perform 0 heap allocations (got {total_allocs})"
    );
    for layer in 0..NUM_LAYERS {
        let preds = oracle
            .predicted_experts_for_layer(layer)
            .expect("resolved layer must expose its prediction");
        assert_eq!(
            preds.len(),
            selected_experts,
            "layer {layer} selection width"
        );
        assert!(
            preds.iter().all(|&expert| expert < num_experts),
            "layer {layer} predicted an expert outside 0..{num_experts}: {preds:?}"
        );
        let logits = oracle
            .raw_logits_for_layer(layer)
            .expect("resolved layer must expose its logits");
        assert_eq!(logits.len(), num_experts, "layer {layer} logits width");
        assert!(
            logits.iter().any(|&v| v != 0.0),
            "layer {layer} logits must be populated by the graph"
        );
    }
}
