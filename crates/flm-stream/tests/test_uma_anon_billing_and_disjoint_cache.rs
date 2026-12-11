// verification-level: V5
//! Acceptance test for `L103.C.1`: UMA Vulkan Anonymous-Page Billing Probe &
//! Disjoint Two-Tier Cache Architecture (`UmaAllocationAccounting` & `ResidencyManager`).
#![cfg(test)]

use flm_common::{
    ExpertId, LayerIdx, SlotId,
    policy::{UmaAllocationAccounting as CoreUmaAllocationAccounting, plan_uma_tier_budgets},
};
use flm_stream::{
    ResidencyManager,
    meminfo::{
        AnonBillingProbeSample, TENSOR_G5_16GB_BASE_ANON_BYTES, TENSOR_G5_16GB_HEADROOM_BYTES,
        TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES, TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
        UmaAllocationAccounting, probe_vulkan_anon_billing,
    },
    store::BUNDLE_BYTES,
};

const PROBE_SIZE_BYTES: u64 = 64 * 1024 * 1024;
const RSS_ANON_BEFORE_BYTES: u64 = 512 * 1024 * 1024;
const RSS_ANON_AFTER_MALI_BYTES: u64 = RSS_ANON_BEFORE_BYTES + 60 * 1024 * 1024;
const RSS_ANON_AFTER_DMABUF_BYTES: u64 = RSS_ANON_BEFORE_BYTES + 2 * 1024 * 1024;
const TOTAL_PROMOTION_EVICTION_STEPS: usize = 1_000;

#[test]
fn test_uma_anon_billing_probe_and_disjoint_tier1_tier2_cache() {
    let mali_sample = AnonBillingProbeSample {
        rss_anon_before_bytes: RSS_ANON_BEFORE_BYTES,
        rss_anon_after_bytes: RSS_ANON_AFTER_MALI_BYTES,
        probe_allocation_bytes: PROBE_SIZE_BYTES,
    };
    let mali_accounting = match probe_vulkan_anon_billing(Some(mali_sample)) {
        Ok(val) => val,
        Err(err) => panic!("probe_vulkan_anon_billing failed: {err}"),
    };
    assert_eq!(mali_accounting, UmaAllocationAccounting::BilledToRssAnon);

    let dmabuf_sample = AnonBillingProbeSample {
        rss_anon_before_bytes: RSS_ANON_BEFORE_BYTES,
        rss_anon_after_bytes: RSS_ANON_AFTER_DMABUF_BYTES,
        probe_allocation_bytes: PROBE_SIZE_BYTES,
    };
    let dmabuf_accounting = match probe_vulkan_anon_billing(Some(dmabuf_sample)) {
        Ok(val) => val,
        Err(err) => panic!("probe_vulkan_anon_billing failed: {err}"),
    };
    assert_eq!(dmabuf_accounting, UmaAllocationAccounting::GraphicsOrDmaBuf);

    let (core_tier1, core_tier2) = plan_uma_tier_budgets(
        CoreUmaAllocationAccounting::ProcessAnonBilled,
        TENSOR_G5_16GB_HEADROOM_BYTES,
        TENSOR_G5_16GB_BASE_ANON_BYTES,
        0,
        TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES + TENSOR_G5_16GB_BASE_ANON_BYTES,
    );
    assert_eq!(core_tier1, TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES);
    assert!(core_tier2 > TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES);

    let mut mgr = ResidencyManager::new_with_topology(16, &[0, 128, 128]);
    mgr.set_tier2_rss_file_budget(64 * (BUNDLE_BYTES as u64), BUNDLE_BYTES);

    for step in 0..TOTAL_PROMOTION_EVICTION_STEPS {
        let layer = LayerIdx::new(1 + (step % 2));
        let expert = ExpertId::new(step % 64);
        let slot = SlotId::new(step % 16);
        mgr.mark_resident(layer, expert, slot);
        assert_eq!(
            mgr.disjoint_intersection_count(),
            0,
            "strict disjointness |tier1 ∩ tier2| == 0 violated at step {step}"
        );
    }

    assert!(!mgr.tier2_warm_experts().is_empty());
    mgr.set_tier2_rss_file_budget(0, BUNDLE_BYTES);
    assert!(mgr.tier2_warm_experts().is_empty());
}
