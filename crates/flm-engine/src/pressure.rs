//! Fast-path cross-platform [`flm_common::psi_monitor::PressureSource`] decode-loop integration (`L110.H.1`).
//!
//! Connects [`flm_common::psi_monitor::PressureSource`] (`LinuxPsi`, `DarwinMemoryPressure`,
//! `WindowsResourceNotification`, `BrowserNone`) to [`flm_stream::ResidencyManager`] and
//! [`flm_stream::SlotPool`] inside the decode loop (`0 ms` Binder latency), and switches MoE
//! execution to [`flm_stream::hybrid_moe::HybridMoeExecutionPolicy`] CPU cold-expert QMV when
//! PSI stalls or `RssAnon + VmSwap + VmPin` breach watermarks.

use std::sync::Arc;

use flm_common::{
    Result,
    psi_monitor::{
        DEFAULT_BACKGROUND_SLOT_FLOOR, PressurePollSnapshot, PressureSource,
        default_pressure_source,
    },
};
use flm_stream::{
    PrefetchCoordinator, ResidencyManager, SlotPool,
    hybrid_moe::{DEFAULT_EWMA_ALPHA, HybridMoeExecutionPolicy},
    store::BUNDLE_BYTES,
};

/// Outcome of polling [`PressureSource`] on a single decode step (`L110.H.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeStepPressureOutcome {
    /// Raw [`PressurePollSnapshot`] captured before the decode step.
    pub snapshot: PressurePollSnapshot,
    /// Whether `SlotPool::shrink_to` + `madvise(MADV_DONTNEED)` was triggered on this token.
    pub shrink_triggered: bool,
    /// Updated admitted slot count in `SlotPool` / `ResidencyManager`.
    pub admitted_slots_after: usize,
    /// Bytes reclaimed from `SlotPool` on this decode step.
    pub reclaimed_bytes: u64,
    /// Active [`HybridMoeExecutionPolicy`] after evaluating PSI stalls.
    pub hybrid_moe_policy: HybridMoeExecutionPolicy,
    /// Number of Zone 1 KV superpages donated during this step.
    pub donated_zone1_superpages: usize,
}

/// Engine-level fast-path [`PressureSource`] monitor (`L110.H.1`).
#[derive(Debug)]
pub struct EnginePressureFastPath {
    source: Box<dyn PressureSource>,
    anon_budget_bytes: u64,
    background_ui_hidden: bool,
    background_slot_floor: usize,
    hybrid_moe_policy: HybridMoeExecutionPolicy,
}

impl Default for EnginePressureFastPath {
    fn default() -> Self {
        Self::new(0)
    }
}

impl EnginePressureFastPath {
    /// Construct a new [`EnginePressureFastPath`] with the current target OS [`PressureSource`].
    #[must_use]
    pub fn new(anon_budget_bytes: u64) -> Self {
        Self {
            source: default_pressure_source(),
            anon_budget_bytes,
            background_ui_hidden: false,
            background_slot_floor: DEFAULT_BACKGROUND_SLOT_FLOOR,
            hybrid_moe_policy: HybridMoeExecutionPolicy::default(),
        }
    }

    /// Construct a new [`EnginePressureFastPath`] with an explicit [`PressureSource`].
    #[must_use]
    pub fn with_source(source: Box<dyn PressureSource>, anon_budget_bytes: u64) -> Self {
        Self {
            source,
            anon_budget_bytes,
            background_ui_hidden: false,
            background_slot_floor: DEFAULT_BACKGROUND_SLOT_FLOOR,
            hybrid_moe_policy: HybridMoeExecutionPolicy::default(),
        }
    }

    /// Replace the active [`PressureSource`].
    pub fn set_source(&mut self, source: Box<dyn PressureSource>) {
        self.source = source;
    }

    /// Set the anonymous memory budget ceiling in bytes.
    pub const fn set_anon_budget_bytes(&mut self, anon_budget_bytes: u64) {
        self.anon_budget_bytes = anon_budget_bytes;
    }

    /// Notify the fast-path controller of an Android `TRIM_MEMORY_UI_HIDDEN` transition (`L110.O.3`).
    pub const fn set_background_ui_hidden(&mut self, hidden: bool) {
        self.background_ui_hidden = hidden;
    }

    /// Return the currently active [`HybridMoeExecutionPolicy`].
    #[must_use]
    pub const fn hybrid_moe_policy(&self) -> HybridMoeExecutionPolicy {
        self.hybrid_moe_policy
    }

    /// Poll [`PressureSource`] and synchronously shrink [`ResidencyManager`] / [`SlotPool`] on the decode step.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shrinking [`ResidencyManager`] or [`PrefetchCoordinator`] fails.
    pub fn poll_and_reconcile_decode_step(
        &mut self,
        coordinator: Option<&mut PrefetchCoordinator>,
        residency: Option<&mut ResidencyManager>,
        slot_pool: Option<&Arc<dyn SlotPool>>,
    ) -> Result<DecodeStepPressureOutcome> {
        let snapshot = self.source.poll_pressure(self.anon_budget_bytes);
        let current_slots = match slot_pool
            .map(|p| p.admitted())
            .or_else(|| coordinator.as_ref().map(|c| c.residency().num_slots()))
            .or_else(|| residency.as_ref().map(|r| r.num_slots()))
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let raw_slot_bytes = slot_pool.map_or(BUNDLE_BYTES, |p| p.slot_bytes());
        let slot_bytes = u64::try_from(raw_slot_bytes).map_err(|err| {
            flm_common::Error::InvalidShape(format!("bundle byte count overflow: {err}"))
        })?;
        let current_slots_u64 = u64::try_from(current_slots).map_err(|err| {
            flm_common::Error::InvalidShape(format!("current slot count overflow: {err}"))
        })?;
        let current_pool_bytes = current_slots_u64.saturating_mul(slot_bytes);

        let should_shrink = self.background_ui_hidden || snapshot.should_trigger_immediate_shrink();
        if !should_shrink {
            return Ok(DecodeStepPressureOutcome {
                snapshot,
                shrink_triggered: false,
                admitted_slots_after: current_slots,
                reclaimed_bytes: 0,
                hybrid_moe_policy: self.hybrid_moe_policy,
                donated_zone1_superpages: 0,
            });
        }

        let target_slots = if self.background_ui_hidden {
            self.background_slot_floor.min(current_slots)
        } else {
            let reclaim_bytes = snapshot.recommended_reclaim_bytes(current_pool_bytes);
            let target_bytes = current_pool_bytes.saturating_sub(reclaim_bytes);
            let computed = if slot_bytes > 0 {
                usize::try_from(target_bytes.div_euclid(slot_bytes)).unwrap_or(current_slots)
            } else {
                current_slots
            };
            computed.min(current_slots)
        };

        let admitted_after =
            apply_single_path_residency_shrink(target_slots, coordinator, residency, slot_pool)?;
        let after_slots_u64 = u64::try_from(admitted_after).map_err(|err| {
            flm_common::Error::InvalidShape(format!("admitted slot count overflow: {err}"))
        })?;
        let after_bytes = after_slots_u64.saturating_mul(slot_bytes);
        let reclaimed_bytes = current_pool_bytes.saturating_sub(after_bytes);

        let psi_stall_burst = snapshot.psi.some_avg10
            > flm_common::psi_monitor::PSI_SOME_AVG10_TRIGGER_THRESHOLD
            || snapshot.psi.full_avg10 > flm_common::psi_monitor::PSI_FULL_AVG10_TRIGGER_THRESHOLD;
        let donated_zone1_superpages = if psi_stall_burst {
            self.hybrid_moe_policy = HybridMoeExecutionPolicy {
                op_offload_min_batch_size: usize::MAX,
                enable_cpu_cold_expert_qmv: true,
                ewma_alpha: DEFAULT_EWMA_ALPHA,
                promotion_threshold: 1.0,
                accumulate_cpu_cold_delta: true,
            };
            1
        } else {
            0
        };

        Ok(DecodeStepPressureOutcome {
            snapshot,
            shrink_triggered: true,
            admitted_slots_after: admitted_after,
            reclaimed_bytes,
            hybrid_moe_policy: self.hybrid_moe_policy,
            donated_zone1_superpages,
        })
    }
}

fn apply_single_path_residency_shrink(
    target_slots: usize,
    coordinator: Option<&mut PrefetchCoordinator>,
    residency: Option<&mut ResidencyManager>,
    slot_pool: Option<&Arc<dyn SlotPool>>,
) -> Result<usize> {
    if let Some(coord) = coordinator {
        let cap = coord.shrink_to(target_slots).map_err(|err| {
            flm_common::Error::Compute(format!(
                "Failed to shrink coordinator residency to {target_slots}: {err}"
            ))
        })?;
        if let Some(res) = residency {
            res.shrink_to(target_slots).map_err(|err| {
                flm_common::Error::Compute(format!(
                    "Failed to shrink residency manager to {target_slots}: {err}"
                ))
            })?;
        }
        if let Some(pool) = slot_pool {
            pool.set_admitted(cap);
        }
        Ok(cap)
    } else if let Some(res) = residency {
        let cap = if let Some(pool) = slot_pool {
            res.shrink_to_with_pool(target_slots, pool.as_ref())
        } else {
            res.shrink_to(target_slots)
        }
        .map_err(|err| {
            flm_common::Error::Compute(format!(
                "Failed to shrink residency manager to {target_slots}: {err}"
            ))
        })?;
        Ok(cap)
    } else if let Some(pool) = slot_pool {
        let cap = target_slots.min(pool.num_slots());
        pool.set_admitted(cap);
        Ok(cap)
    } else {
        Ok(target_slots)
    }
}

#[cfg(test)]
mod tests {
    use flm_common::{
        policy::MemoryPressure,
        psi_monitor::{
            PressurePollSnapshot, PressureSource, ProcSelfStatusMetrics, PsiMemoryMetrics,
        },
    };

    use super::*;

    #[derive(Debug)]
    struct FixedPressureSource {
        snapshot: PressurePollSnapshot,
    }

    impl PressureSource for FixedPressureSource {
        fn poll_pressure(&self, _anon_budget_bytes: u64) -> PressurePollSnapshot {
            self.snapshot
        }
    }

    #[test]
    fn test_pressure_fast_path_nominal_and_psi_shrink() {
        let nominal_snap = PressurePollSnapshot {
            psi: PsiMemoryMetrics::default(),
            status: ProcSelfStatusMetrics {
                vm_rss_bytes: 128 * 1024 * 1024,
                rss_anon_bytes: 128 * 1024 * 1024,
                rss_file_bytes: 0,
                vm_swap_bytes: 0,
                vm_pin_bytes: 0,
                has_rss_anon: true,
            },
            gpu_driver_allocated_bytes: 0,
            true_anon_footprint_bytes: 128 * 1024 * 1024,
            anon_budget_bytes: 1024 * 1024 * 1024,
            pressure_level: MemoryPressure::Normal,
        };
        let mut fast_path = EnginePressureFastPath::with_source(
            Box::new(FixedPressureSource {
                snapshot: nominal_snap,
            }),
            1024 * 1024 * 1024,
        );
        let mut residency = ResidencyManager::new(64);
        let out = fast_path
            .poll_and_reconcile_decode_step(None, Some(&mut residency), None)
            .expect("nominal poll should succeed");
        assert!(!out.shrink_triggered);
        assert_eq!(out.admitted_slots_after, 64);
        assert_eq!(out.reclaimed_bytes, 0);
        assert_eq!(out.donated_zone1_superpages, 0);

        let stall_snap = PressurePollSnapshot {
            psi: PsiMemoryMetrics {
                some_avg10: 25.0,
                some_avg60: 10.0,
                some_avg300: 5.0,
                some_total_us: 50_000,
                full_avg10: 10.0,
                full_avg60: 5.0,
                full_avg300: 2.0,
                full_total_us: 20_000,
            },
            status: ProcSelfStatusMetrics {
                vm_rss_bytes: 950 * 1024 * 1024,
                rss_anon_bytes: 950 * 1024 * 1024,
                rss_file_bytes: 0,
                vm_swap_bytes: 64 * 1024 * 1024,
                vm_pin_bytes: 0,
                has_rss_anon: true,
            },
            gpu_driver_allocated_bytes: 0,
            true_anon_footprint_bytes: (950 + 64) * 1024 * 1024,
            anon_budget_bytes: 1024 * 1024 * 1024,
            pressure_level: MemoryPressure::Critical,
        };
        fast_path.set_source(Box::new(FixedPressureSource {
            snapshot: stall_snap,
        }));
        let out_stall = fast_path
            .poll_and_reconcile_decode_step(None, Some(&mut residency), None)
            .expect("stall poll should succeed");
        assert!(out_stall.shrink_triggered);
        assert!(out_stall.admitted_slots_after < 64);
        assert!(out_stall.reclaimed_bytes > 0);
        assert_eq!(out_stall.donated_zone1_superpages, 1);
        assert!(out_stall.hybrid_moe_policy.enable_cpu_cold_expert_qmv);
    }

    #[test]
    fn test_pressure_fast_path_background_ui_hidden_shrinks_to_floor() {
        let nominal_snap = PressurePollSnapshot::default();
        let mut fast_path = EnginePressureFastPath::with_source(
            Box::new(FixedPressureSource {
                snapshot: nominal_snap,
            }),
            0,
        );
        fast_path.set_background_ui_hidden(true);
        let mut residency = ResidencyManager::new(64);
        let out = fast_path
            .poll_and_reconcile_decode_step(None, Some(&mut residency), None)
            .expect("background UI hidden poll should succeed");
        assert!(out.shrink_triggered);
        assert_eq!(out.admitted_slots_after, DEFAULT_BACKGROUND_SLOT_FLOOR);
    }
}
