// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L109.B.1`: Three-Tier Demand-Paged Background Service Backend
//! (`LazyHeadlessServiceBackend`).
#![cfg(test)]

use std::sync::Arc;

use flm_chat::{
    HeadlessBackgroundWorker,
    background_service_budget::{
        BackgroundServiceError, DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES,
        DEMAND_PAGED_TIER1_SLOT_BUFFERS, DEMAND_PAGED_TIER1_WEIGHTS_BYTES, HeadlessServiceTier,
        LazyHeadlessServiceBackend,
    },
};
use flm_config::FlmConfig;

#[tokio::test]
async fn pure_monty_python_script_executes_at_tier0_with_zero_mapped_weights() {
    let dir = tempfile::tempdir().expect("tempdir");
    let worker = Box::pin(HeadlessBackgroundWorker::open(
        dir.path(),
        FlmConfig::default(),
    ))
    .await
    .expect("open headless worker");
    let lazy = worker.lazy_backend();

    assert_eq!(lazy.active_tier(), HeadlessServiceTier::Tier0ZeroWeight);
    assert_eq!(lazy.model_weights_mapped_bytes(), 0);
    assert_eq!(lazy.gpu_allocations_bytes(), 0);
    assert_eq!(lazy.slot_pool_buffers_allocated(), 0);

    let (py_res, metrics) = worker
        .execute_background_python_script("print('tier0_monty_ok')\n")
        .await
        .expect("execute background python script");

    assert!(
        py_res.stdout.contains("tier0_monty_ok"),
        "expected stdout to contain 'tier0_monty_ok', got {:?}",
        py_res.stdout
    );
    assert_eq!(metrics.model_weights_mapped_bytes, 0);
    assert_eq!(metrics.slot_pool_buffers_allocated, 0);

    // Verify the monty script completed while staying strictly in Tier 0 with 0 mapped weight bytes.
    assert_eq!(lazy.active_tier(), HeadlessServiceTier::Tier0ZeroWeight);
    assert_eq!(lazy.model_weights_mapped_bytes(), 0);
    assert_eq!(
        lazy.peak_model_weights_mapped_bytes(),
        0,
        "pure monty scripts must never map model weights"
    );
    assert_eq!(
        lazy.peak_gpu_allocations_bytes(),
        0,
        "pure monty scripts must never allocate GPU compute buffers"
    );
    assert_eq!(lazy.promotion_count(), 0);
}

#[tokio::test]
async fn agent_prompt_promotes_to_tier1_with_min_slots_and_releases_post_batch_resources() {
    let mut cfg = FlmConfig::default();
    cfg.execution.background_service_ram_limit_mb = 256;
    let lazy = Arc::new(LazyHeadlessServiceBackend::new(cfg));

    assert_eq!(lazy.active_tier(), HeadlessServiceTier::Tier0ZeroWeight);
    assert_eq!(lazy.model_weights_mapped_bytes(), 0);
    assert_eq!(lazy.gpu_allocations_bytes(), 0);
    assert_eq!(lazy.slot_pool_buffers_allocated(), 0);

    lazy.promote_to_tier1()
        .expect("promote LazyHeadlessServiceBackend to Tier 1");

    // Verify Tier 1 promotion occurred with MIN_SLOTS (4) and mapped model weights.
    assert_eq!(
        lazy.active_tier(),
        HeadlessServiceTier::Tier1DemandPagedCompute
    );
    assert_eq!(lazy.promotion_count(), 1);
    assert_eq!(
        lazy.model_weights_mapped_bytes(),
        DEMAND_PAGED_TIER1_WEIGHTS_BYTES
    );
    assert_eq!(
        lazy.peak_model_weights_mapped_bytes(),
        DEMAND_PAGED_TIER1_WEIGHTS_BYTES
    );
    assert_eq!(
        lazy.gpu_allocations_bytes(),
        DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES
    );
    assert_eq!(
        lazy.peak_gpu_allocations_bytes(),
        DEMAND_PAGED_TIER1_GPU_ALLOC_BYTES
    );
    assert_eq!(
        lazy.slot_pool_buffers_allocated(),
        DEMAND_PAGED_TIER1_SLOT_BUFFERS
    );
    assert_eq!(
        lazy.peak_slot_pool_buffers_allocated(),
        DEMAND_PAGED_TIER1_SLOT_BUFFERS
    );

    // Release post-batch resources: must shrink buffers and unmap weights back to Tier 0.
    lazy.release_post_batch_resources();
    assert_eq!(lazy.post_batch_release_count(), 1);
    assert_eq!(
        lazy.active_tier(),
        HeadlessServiceTier::Tier0ZeroWeight,
        "post-batch release must return backend to Tier 0"
    );
    assert_eq!(
        lazy.model_weights_mapped_bytes(),
        0,
        "post-batch release must unmap all model weight pages"
    );
    assert_eq!(
        lazy.gpu_allocations_bytes(),
        0,
        "post-batch release must free all GPU buffer allocations"
    );
    assert_eq!(lazy.slot_pool_buffers_allocated(), 0);
}

#[tokio::test]
async fn low_memory_defers_to_tier2_foreground_notification_queue_without_promoting() {
    let lazy = Arc::new(LazyHeadlessServiceBackend::with_default_config());
    lazy.set_ios_background_gate_closed(true);
    assert!(lazy.is_ios_background_gate_closed());

    let promote_res = lazy.promote_to_tier1();
    assert!(matches!(
        promote_res,
        Err(BackgroundServiceError::IosBackgroundGpuDisallowed)
    ));

    // Verify 0 promotions and 0 mapped weight bytes while setting tier to Tier2DeferredForeground.
    assert_eq!(lazy.promotion_count(), 0);
    assert_eq!(lazy.peak_model_weights_mapped_bytes(), 0);
    assert_eq!(lazy.model_weights_mapped_bytes(), 0);
    assert_eq!(lazy.gpu_allocations_bytes(), 0);
    assert_eq!(lazy.slot_pool_buffers_allocated(), 0);
    assert_eq!(
        lazy.active_tier(),
        HeadlessServiceTier::Tier2DeferredForeground,
        "deferred task must set tier to Tier2DeferredForeground"
    );
}
