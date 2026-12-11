// verification-level: V5
//! Integration tests for `L103.C.1`:
//! - [`UmaAllocationAccounting`] (`GraphicsOrDmaBuf` vs `BilledToRssAnon`) and [`probe_vulkan_anon_billing`].
//! - [`AdaptiveBudgetController::recompute_tier_targets`] (`80%` `SlotPool` / `0%` `RssFile` on
//!   `GraphicsOrDmaBuf`; `min(0.75 * Headroom, 0.80 * (mem_not_visible_bytes - base_anon_bytes))`
//!   `<= 3,840 MiB` on a 16 GB Tensor G5 profile with remainder assigned to `RssFile` on `BilledToRssAnon`).
//! - Inclusive-disjoint eviction/promotion in [`VulkanSlotPool`]: promoting `(layer, expert)` into
//!   Tier-1 `SlotPool` evicts/unmaps its Tier-2 page, and evicting a warm expert from `SlotPool`
//!   demotes it into Tier-2 (`tier1_set.intersection(&tier2_set).count() == 0`).
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::Result as SafeTensorsResult;
use flm_safetensors::{Advice, ByteSource};
use flm_stream::slots::{
    AdaptiveBudgetController, AnonBillingProbeSample, SlotId, TENSOR_G5_16GB_BASE_ANON_BYTES,
    TENSOR_G5_16GB_HEADROOM_BYTES, TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES,
    TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES, UmaAllocationAccounting, VulkanSlotPool,
    parse_proc_status_rss_anon_bytes, probe_vulkan_anon_billing,
};

const MIB_BYTES: u64 = 1024 * 1024;
const GIB_BYTES: u64 = 1024 * MIB_BYTES;
const TEST_SLOT_BYTES: usize = 4096;
const TEST_POOL_SLOTS: usize = 16;
const SIMULATION_STEPS: usize = 256;

#[derive(Debug)]
struct TrackingMmapSource {
    data: Vec<u8>,
    dontneed_calls: AtomicUsize,
    willneed_calls: AtomicUsize,
}

impl TrackingMmapSource {
    fn new(size_bytes: usize) -> Self {
        Self {
            data: vec![0xA5; size_bytes],
            dontneed_calls: AtomicUsize::new(0),
            willneed_calls: AtomicUsize::new(0),
        }
    }
}

impl ByteSource for TrackingMmapSource {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> SafeTensorsResult<()> {
        let start = usize::try_from(offset)
            .map_err(|e| flm_common::Error::Tensor(format!("Offset overflow: {e}")))?;
        let end = start.saturating_add(buf.len());
        let slice = self
            .data
            .get(start..end)
            .ok_or_else(|| flm_common::Error::Tensor("Out of bounds read".to_owned()))?;
        buf.copy_from_slice(slice);
        Ok(())
    }

    fn warm(&self, _range: std::ops::Range<usize>) {
        self.willneed_calls.fetch_add(1, Ordering::SeqCst);
    }

    fn advise(&self, _range: std::ops::Range<usize>, advice: Advice) -> SafeTensorsResult<()> {
        match advice {
            Advice::DontNeed => {
                self.dontneed_calls.fetch_add(1, Ordering::SeqCst);
            }
            Advice::WillNeed | Advice::Sequential | Advice::Normal | Advice::Random => {
                self.willneed_calls.fetch_add(1, Ordering::SeqCst);
            }
        }
        Ok(())
    }
}

#[test]
fn test_probe_vulkan_anon_billing_classification_and_proc_status_parsing() -> flm_stream::Result<()>
{
    let status_sample = "\
Name:\tflm\n\
VmPeak:\t 1245184 kB\n\
VmRSS:\t  524288 kB\n\
RssAnon:\t  327680 kB\n\
RssFile:\t  196608 kB\n";
    let parsed_anon = parse_proc_status_rss_anon_bytes(status_sample)?;
    assert_eq!(parsed_anon, 327_680 * 1024);

    // 1. DMA-BUF / Graphics driver (Adreno, Mali, Apple Silicon): 16 MiB unified buffer adds 0 B to RssAnon.
    let dmabuf_sample = AnonBillingProbeSample {
        rss_anon_before_bytes: 320 * MIB_BYTES,
        rss_anon_after_bytes: 320 * MIB_BYTES + 256 * 1024,
        probe_allocation_bytes: 16 * MIB_BYTES,
    };
    let dmabuf_accounting = probe_vulkan_anon_billing(Some(dmabuf_sample))?;
    assert_eq!(dmabuf_accounting, UmaAllocationAccounting::GraphicsOrDmaBuf);

    // 2. Tensor G5 PowerVR driver (`vulkan.powervr.so`): 16 MiB unified buffer bills 16 MiB to RssAnon.
    let powervr_sample = AnonBillingProbeSample {
        rss_anon_before_bytes: 320 * MIB_BYTES,
        rss_anon_after_bytes: 336 * MIB_BYTES,
        probe_allocation_bytes: 16 * MIB_BYTES,
    };
    let powervr_accounting = probe_vulkan_anon_billing(Some(powervr_sample))?;
    assert_eq!(powervr_accounting, UmaAllocationAccounting::BilledToRssAnon);

    // 3. Live /proc/self/status probe on current Linux host.
    let live_accounting = probe_vulkan_anon_billing(None)?;
    assert!(matches!(
        live_accounting,
        UmaAllocationAccounting::BilledToRssAnon
            | UmaAllocationAccounting::GraphicsOrDmaBuf
            | UmaAllocationAccounting::XnuPhysFootprint
    ));
    Ok(())
}

#[test]
fn test_adaptive_budget_controller_recompute_tier_targets() {
    // Case 1: GraphicsOrDmaBuf (Apple Silicon, Mali, Adreno) -> 80% SlotPool / 0% RssFile.
    let mut dmabuf_ctrl = AdaptiveBudgetController::new(
        UmaAllocationAccounting::GraphicsOrDmaBuf,
        10 * GIB_BYTES,
        5 * GIB_BYTES,
        320 * MIB_BYTES,
    );
    let dmabuf_targets =
        dmabuf_ctrl.recompute_tier_targets(10 * GIB_BYTES, 5 * GIB_BYTES, 320 * MIB_BYTES);
    assert_eq!(dmabuf_targets.slot_pool_bytes, 8 * GIB_BYTES);
    assert_eq!(dmabuf_targets.rss_file_bytes, 0);

    // Case 2: BilledToRssAnon on 16 GB Tensor G5 profile:
    // Headroom = 10 GiB (10,240 MiB -> 0.75 * Headroom = 7,680 MiB)
    // mem_not_visible_bytes = 5,120 MiB (5 GiB), base_anon_bytes = 320 MiB
    // 0.80 * (5,120 - 320) = 0.80 * 4,800 MiB = 3,840 MiB (<= 3,840 MiB).
    // Remainder assigned to RssFile: 10,240 MiB - 3,840 MiB = 6,400 MiB.
    let mut g5_ctrl = AdaptiveBudgetController::tensor_g5_16gb();
    let g5_targets = g5_ctrl.recompute_tier_targets(
        TENSOR_G5_16GB_HEADROOM_BYTES,
        TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
        TENSOR_G5_16GB_BASE_ANON_BYTES,
    );
    assert!(
        g5_targets.slot_pool_bytes <= TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES,
        "Expected SlotPool <= 3,840 MiB on 16 GB Tensor G5, got {} B",
        g5_targets.slot_pool_bytes
    );
    assert_eq!(g5_targets.slot_pool_bytes, 3_840 * MIB_BYTES);
    assert_eq!(
        g5_targets.rss_file_bytes,
        TENSOR_G5_16GB_HEADROOM_BYTES - g5_targets.slot_pool_bytes
    );
    assert_eq!(g5_targets.rss_file_bytes, 6_400 * MIB_BYTES);

    // Verify when 0.75 * Headroom is smaller than 0.80 * (mem_not_visible - base_anon).
    let constrained_targets = g5_ctrl.recompute_tier_targets(
        4_000 * MIB_BYTES,
        TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
        TENSOR_G5_16GB_BASE_ANON_BYTES,
    );
    assert_eq!(constrained_targets.slot_pool_bytes, 3_000 * MIB_BYTES);
    assert_eq!(constrained_targets.rss_file_bytes, 1_000 * MIB_BYTES);
}

#[test]
fn test_inclusive_disjoint_eviction_and_promotion_in_slots() -> flm_stream::Result<()> {
    let pool = VulkanSlotPool::new_host(TEST_POOL_SLOTS, TEST_SLOT_BYTES)?;
    pool.set_tier2_capacity_bundles(64)?;
    let source = Arc::new(TrackingMmapSource::new(256 * TEST_SLOT_BYTES));
    let bundle_payload = vec![0x5Au8; TEST_SLOT_BYTES];

    // Seed initial experts (layer 1, experts 0..32) into Tier-2 RssFile.
    for expert_id in 0..32u32 {
        let inserted = pool.seed_tier2_expert(1, expert_id)?;
        assert!(inserted);
    }
    assert_eq!(pool.tier1_set()?.len(), 0);
    assert_eq!(pool.tier2_set()?.len(), 32);
    assert_eq!(pool.tier_intersection_count()?, 0);

    // Promote (1, 0..16) into Tier-1 SlotPool slots 0..16:
    // Each promotion MUST evict/unmap its Tier-2 page so tier1_set ∩ tier2_set == ∅.
    for slot_idx in 0..TEST_POOL_SLOTS {
        let expert_id = u32::try_from(slot_idx).map_err(|e| {
            flm_stream::StreamError::IoTask(format!("expert_id conversion failed: {e}"))
        })?;
        let byte_start = slot_idx * TEST_SLOT_BYTES;
        let range = byte_start..byte_start + TEST_SLOT_BYTES;
        let displaced = pool.promote_expert_to_tier1(
            1,
            expert_id,
            SlotId(slot_idx),
            Some(&bundle_payload),
            Some((source.as_ref(), range)),
        )?;
        assert_eq!(displaced, None);

        let tier1_set = pool.tier1_set()?;
        let tier2_set = pool.tier2_set()?;
        assert!(tier1_set.contains(&(1, expert_id)));
        assert!(!tier2_set.contains(&(1, expert_id)));
        assert_eq!(tier1_set.intersection(&tier2_set).count(), 0);
    }
    assert_eq!(
        source.dontneed_calls.load(Ordering::SeqCst),
        TEST_POOL_SLOTS
    );

    // Explicitly evict a warm expert (1, 0) from Tier-1 SlotPool:
    // MUST remove (1, 0) from Tier-1 and demote it into Tier-2 RssFile.
    let freed_slot =
        pool.evict_expert_from_tier1(1, 0, Some((source.as_ref(), 0..TEST_SLOT_BYTES)))?;
    assert_eq!(freed_slot, Some(SlotId(0)));
    {
        let tier1_set = pool.tier1_set()?;
        let tier2_set = pool.tier2_set()?;
        assert!(!tier1_set.contains(&(1, 0)));
        assert!(tier2_set.contains(&(1, 0)));
        assert_eq!(tier1_set.intersection(&tier2_set).count(), 0);
    }
    assert!(source.willneed_calls.load(Ordering::SeqCst) >= 1);

    // Run 256 churn steps of promotions and evictions across layers 1..=23 and verify
    // `tier1_set.intersection(&tier2_set).count() == 0` after every step.
    for step in 0..SIMULATION_STEPS {
        let layer_idx = (step % 23) + 1;
        let expert_id = u32::try_from(step % 48).map_err(|e| {
            flm_stream::StreamError::IoTask(format!("step expert_id conversion: {e}"))
        })?;
        let target_slot = SlotId(step % TEST_POOL_SLOTS);
        let offset = (step % 64) * TEST_SLOT_BYTES;
        let range = offset..offset + TEST_SLOT_BYTES;

        let displaced = pool.promote_expert_to_tier1(
            layer_idx,
            expert_id,
            target_slot,
            Some(&bundle_payload),
            Some((source.as_ref(), range.clone())),
        )?;
        let tier1_set = pool.tier1_set()?;
        let tier2_set = pool.tier2_set()?;
        assert_eq!(
            tier1_set.intersection(&tier2_set).count(),
            0,
            "Disjoint invariant violated at step {step} after promotion"
        );
        if let Some(displaced_key) = displaced {
            assert!(!tier1_set.contains(&displaced_key));
            assert!(tier2_set.contains(&displaced_key));
        }

        if step % 3 == 0 {
            let evicted_slot =
                pool.evict_expert_from_tier1(layer_idx, expert_id, Some((source.as_ref(), range)))?;
            assert_eq!(evicted_slot, Some(target_slot));
            let tier1_after = pool.tier1_set()?;
            let tier2_after = pool.tier2_set()?;
            assert!(!tier1_after.contains(&(layer_idx, expert_id)));
            assert!(tier2_after.contains(&(layer_idx, expert_id)));
            assert_eq!(
                tier1_after.intersection(&tier2_after).count(),
                0,
                "Disjoint invariant violated at step {step} after eviction"
            );
        }
    }

    Ok(())
}
