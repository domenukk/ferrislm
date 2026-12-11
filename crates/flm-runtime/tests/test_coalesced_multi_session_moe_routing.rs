// verification-level: V5
//! Integration test for Track `L103.H.3`: `--moe-prefetch` / `--slot-budget-mb` wiring
//!
//! in `RuntimeOptions` and coalesced multi-session MoE expert routing (union of E_{s,l} across sessions)
//! via `BatchCoalescingWindow` (`ContinuousBatchScheduler`).
//!
//! Peak RSS memory footprint: < 8 MiB (lightweight 64-dim MoE gate + residency structures).
#![cfg(test)]

use std::{str::FromStr, sync::Arc};

use flm_common::{ExpertId, LayerIdx};
use flm_runtime::{
    ContinuousBatchScheduler, KERNEL_UNBOUND_SYNTHETIC, RuntimeOptions, slot_budget_from_mib,
};
use flm_stream::{
    MoePrefetchStrategy, PrefetchCoordinator, Priority, ResidencyManager, StreamOptions,
    VulkanSlotPool,
};

const EXPECTED_96_MIB_SLOTS: usize = 75;
const MIN_REQUIRED_REDUCTION_FACTOR: f64 = 2.2;
const MAX_ALLOWED_LOGIT_DIFF: f32 = 1.0e-5;
const SUBAGENT_WAVE_M: usize = 4;

#[test]
fn test_slot_budget_mb_96_evaluates_exact_75_slots_and_runtime_options() -> flm_stream::Result<()> {
    // 1. Verify `--slot-budget-mb 96` converts `96 * 1024 * 1024 / BUNDLE_BYTES (1_327_104)` -> 75 slots.
    let slots_96 = slot_budget_from_mib(96);
    assert_eq!(
        slots_96, EXPECTED_96_MIB_SLOTS,
        "`--slot-budget-mb 96` must evaluate to exact 75-slot budget (96 MiB / 1,327,104 B)"
    );

    let opts = RuntimeOptions {
        moe_prefetch_strategy: MoePrefetchStrategy::from_str("async-early-gate")?,
        slot_budget_mb: Some(96),
        ..RuntimeOptions::default()
    };
    assert_eq!(opts.slot_budget_slots(), Some(EXPECTED_96_MIB_SLOTS));
    assert_eq!(
        opts.moe_prefetch_strategy,
        MoePrefetchStrategy::AsyncEarlyGate
    );

    // 2. Verify `MoePrefetchStrategy` wire names (`disabled`, `lookahead-gate`, `async-early-gate`)
    // and `StreamOptions` / `PrefetchCoordinator` production initialization.
    for (wire_name, expected) in [
        ("disabled", MoePrefetchStrategy::Disabled),
        ("none", MoePrefetchStrategy::Disabled),
        ("lookahead-gate", MoePrefetchStrategy::LookaheadGate),
        ("depth-1", MoePrefetchStrategy::LookaheadGate),
        ("async-early-gate", MoePrefetchStrategy::AsyncEarlyGate),
        ("early-async", MoePrefetchStrategy::AsyncEarlyGate),
        ("adaptive", MoePrefetchStrategy::AsyncEarlyGate),
    ] {
        let parsed = MoePrefetchStrategy::from_str(wire_name)?;
        assert_eq!(parsed, expected);

        let rt_opts = RuntimeOptions {
            moe_prefetch_strategy: parsed,
            slot_budget_mb: Some(96),
            ..RuntimeOptions::default()
        };
        let stream_opts = StreamOptions {
            slots: rt_opts.slot_budget_slots().unwrap_or(32),
            ..StreamOptions::default()
        };

        let pool = Arc::new(VulkanSlotPool::new_host(stream_opts.slots, 64)?);
        let mut coord = PrefetchCoordinator::with_optional_io(
            ResidencyManager::new(stream_opts.slots),
            None,
            pool,
            &stream_opts,
        );
        coord.set_strategy(rt_opts.moe_prefetch_strategy);
        assert_eq!(
            coord.strategy(),
            expected,
            "PrefetchCoordinator initialized from RuntimeOptions must honour {expected:?}"
        );
    }

    Ok(())
}

#[test]
fn test_coalesced_multi_session_moe_routing_deduplicates_expert_transfers() -> flm_stream::Result<()>
{
    let mut mgr = ResidencyManager::new(16);
    let layer = LayerIdx::new(3);

    // Three concurrent sessions route to overlapping experts at layer 3:
    // Session A: {0, 1, 2, 3}
    // Session B: {1, 2, 4, 5}
    // Session C: {0, 2, 5, 6}
    // Raw sum of requests = 12, whereas the deduplicated union is {0, 1, 2, 3, 4, 5, 6} = 7 unique experts.
    let session_a = vec![
        (layer, ExpertId::new(0)),
        (layer, ExpertId::new(1)),
        (layer, ExpertId::new(2)),
        (layer, ExpertId::new(3)),
    ];
    let session_b = vec![
        (layer, ExpertId::new(1)),
        (layer, ExpertId::new(2)),
        (layer, ExpertId::new(4)),
        (layer, ExpertId::new(5)),
    ];
    let session_c = vec![
        (layer, ExpertId::new(0)),
        (layer, ExpertId::new(2)),
        (layer, ExpertId::new(5)),
        (layer, ExpertId::new(6)),
    ];

    let tickets = mgr.request_coalesced_multi_session_experts(
        &[session_a, session_b, session_c],
        Priority::High,
    )?;

    // Exactly 7 DMA tickets must be issued (one per unique expert in the union), eliminating 5 duplicate loads.
    assert_eq!(tickets.len(), 7);
    for t in tickets {
        mgr.complete_ticket(t);
    }

    for expert_idx in 0..=6 {
        assert!(
            mgr.get_resident_slot(layer, ExpertId::new(expert_idx))
                .is_some(),
            "Expert {expert_idx} must be resident after coalesced union completion"
        );
    }

    // Subsequent coalesced request for any subset of {0..=6} must issue 0 new DMA tickets.
    let repeat_tickets = mgr.request_coalesced_multi_session_experts(
        &[vec![(layer, ExpertId::new(2)), (layer, ExpertId::new(5))]],
        Priority::High,
    )?;
    assert_eq!(repeat_tickets.len(), 0);

    Ok(())
}

#[test]
fn test_batch_coalescing_window_4_subagent_streams_reduces_cold_reads_and_matches_logits()
-> flm_runtime::Result<()> {
    // 3. Coalescing 4 concurrent subagent decode streams reduces unique cold expert bundle reads
    // per layer by >= 2.2x compared to 4 serial round_robin_queue turns while matching serial logits within 1e-5.
    let scheduler = ContinuousBatchScheduler::new();
    let subagent_inputs = scheduler.build_subagent_wave_hidden_states(SUBAGENT_WAVE_M);
    assert_eq!(subagent_inputs.len(), SUBAGENT_WAVE_M);

    let report =
        scheduler.compare_coalesced_vs_serial_round_robin("edge0-35b", &subagent_inputs)?;

    assert_eq!(report.batch_m, SUBAGENT_WAVE_M);
    assert_eq!(report.shader_kernel, KERNEL_UNBOUND_SYNTHETIC);
    assert!(
        report.cold_read_reduction_factor >= MIN_REQUIRED_REDUCTION_FACTOR,
        "Expected cold expert bundle read reduction factor >= {MIN_REQUIRED_REDUCTION_FACTOR}x for 4 coalesced subagent streams, got {:.2}x (serial={:.2}, coalesced={:.2})",
        report.cold_read_reduction_factor,
        report.serial_cold_bundle_reads_per_layer,
        report.coalesced_cold_bundle_reads_per_layer
    );
    assert!(
        report.max_logit_abs_diff <= MAX_ALLOWED_LOGIT_DIFF,
        "Expected coalesced vs serial logits max abs diff <= {MAX_ALLOWED_LOGIT_DIFF}, got {}",
        report.max_logit_abs_diff
    );
    assert_eq!(report.coalesced_logits.len(), SUBAGENT_WAVE_M);
    assert_eq!(report.serial_logits.len(), SUBAGENT_WAVE_M);

    Ok(())
}
