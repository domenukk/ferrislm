//! Engine-level memory pressure controller (`docs/design/memory_budget_and_hot_path.md` §1.5, `L75.G.2`).
//!
//! Translates [`flm_common::policy::MemoryPressure`] transitions (`Moderate`, `Critical`, `Normal`)
//! into single-planner slot capacity re-evaluation via [`flm_common::policy::plan_with_config`], invoking
//! [`flm_stream::ResidencyManager::shrink_to`] within one decode step and restoring the baseline
//! capacity via [`flm_stream::ResidencyManager::restore_base_slot_pool_cap`] after
//! [`flm_common::policy::PRESSURE_RECOVERY_MS`] of continuous [`flm_common::policy::MemoryPressure::Normal`].

use std::sync::Arc;

use flm_common::policy::{
    DeviceProfile, MemoryConfig, MemoryPressure, PRESSURE_RECOVERY_MS, SessionShape,
    plan_with_config,
};
use flm_model::model::Model;
use flm_stream::{PrefetchCoordinator, ResidencyManager, SlotPool};

/// Fast-path cross-platform [`flm_common::psi_monitor::PressureSource`] decode-loop integration (`L110.H.1`).
pub use crate::pressure::{self, DecodeStepPressureOutcome, EnginePressureFastPath};

/// Monotonic timestamp threshold (in ms) below which timestamps are treated as synthetic mock clocks.
pub const SYNTHETIC_CLOCK_THRESHOLD_MS: u64 = 1_000_000_000_000;

/// Per-session and engine memory pressure residency controller (`L75.G.2`).
#[derive(Debug, Clone, Default)]
pub struct EngineMemoryPressureController {
    current_pressure: MemoryPressure,
    normal_since_ms: Option<u64>,
    clock_ms: u64,
    shrunk_cap: Option<usize>,
    profile_override: Option<DeviceProfile>,
    use_wall_clock: bool,
    fast_path: Option<Arc<std::sync::Mutex<EnginePressureFastPath>>>,
}

impl EngineMemoryPressureController {
    /// Construct a new controller in [`MemoryPressure::Normal`] state at `0 ms`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_pressure: MemoryPressure::Normal,
            normal_since_ms: Some(0),
            clock_ms: 0,
            shrunk_cap: None,
            profile_override: None,
            use_wall_clock: true,
            fast_path: None,
        }
    }

    /// Access or lazily initialize the attached [`EnginePressureFastPath`] OS pressure poller (`L110.H.1`).
    #[must_use]
    pub fn ensure_fast_path(&mut self) -> Arc<std::sync::Mutex<EnginePressureFastPath>> {
        Arc::clone(self.fast_path.get_or_insert_with(|| {
            Arc::new(std::sync::Mutex::new(EnginePressureFastPath::default()))
        }))
    }

    /// Notify the attached [`EnginePressureFastPath`] of an Android `TRIM_MEMORY_UI_HIDDEN` transition (`L110.O.3`).
    pub fn set_background_ui_hidden(&mut self, hidden: bool) {
        let fp = self.ensure_fast_path();
        match fp.lock() {
            Ok(mut guard) => guard.set_background_ui_hidden(hidden),
            Err(poison) => poison.into_inner().set_background_ui_hidden(hidden),
        }
    }

    /// Attach an explicit [`DeviceProfile`] baseline used when re-running [`flm_common::policy::plan_with_config`] under pressure.
    #[must_use]
    pub const fn with_profile(mut self, profile: DeviceProfile) -> Self {
        self.profile_override = Some(profile);
        self
    }

    /// Set or replace the baseline [`DeviceProfile`] used for pressure planning.
    pub const fn set_profile(&mut self, profile: DeviceProfile) {
        self.profile_override = Some(profile);
    }

    /// Return the currently active [`MemoryPressure`] state.
    #[must_use]
    pub const fn current_pressure(&self) -> MemoryPressure {
        self.current_pressure
    }

    /// Return the current monotonic clock timestamp in milliseconds.
    #[must_use]
    pub const fn clock_ms(&self) -> u64 {
        self.clock_ms
    }

    /// Return the timestamp (ms) since when Normal pressure has been active, if any.
    #[must_use]
    pub const fn normal_since_ms(&self) -> Option<u64> {
        self.normal_since_ms
    }

    /// Advance the controller's monotonic clock to `now_ms`.
    pub const fn advance_clock(&mut self, now_ms: u64) {
        if now_ms < SYNTHETIC_CLOCK_THRESHOLD_MS {
            self.use_wall_clock = false;
            self.clock_ms = now_ms;
        } else if now_ms > self.clock_ms {
            self.clock_ms = now_ms;
        }
    }

    /// Set a [`MemoryPressure`] state transition at `now_ms`.
    pub const fn set_pressure(&mut self, pressure: MemoryPressure, now_ms: u64) {
        if now_ms < SYNTHETIC_CLOCK_THRESHOLD_MS {
            self.use_wall_clock = false;
            self.clock_ms = now_ms;
        } else if now_ms >= self.clock_ms {
            self.clock_ms = now_ms;
        }
        match pressure {
            MemoryPressure::Normal => {
                if !matches!(self.current_pressure, MemoryPressure::Normal)
                    || self.normal_since_ms.is_none()
                {
                    self.normal_since_ms = Some(self.clock_ms);
                }
            }
            MemoryPressure::Moderate | MemoryPressure::Critical => {
                self.normal_since_ms = None;
            }
        }
        self.current_pressure = pressure;
    }

    /// Compute the target slot count planned by [`flm_common::policy::plan_with_config`] for `pressure`.
    #[must_use]
    pub fn planned_slots_for_pressure(&self, model: &Model, pressure: MemoryPressure) -> usize {
        let mut profile = self
            .profile_override
            .clone()
            .unwrap_or_else(|| crate::stream_init::build_device_profile_for_model(model, pressure));
        profile.memory.pressure = pressure;
        let config = MemoryConfig::default();
        let shape = SessionShape::from_memory_config(&config);
        plan_with_config(&profile, model.spec(), &shape, &config)
            .map_or(0, |policy| policy.slots.count())
    }

    /// Reconcile [`PrefetchCoordinator`], [`ResidencyManager`], and [`SlotPool`] against the active
    /// [`MemoryPressure`] state before a decode step executes (`L75.G.2`).
    ///
    /// - Under [`MemoryPressure::Moderate`] or [`MemoryPressure::Critical`], re-runs [`flm_common::policy::plan_with_config`]
    ///   with the pressured [`DeviceProfile`] and calls [`PrefetchCoordinator::shrink_to`] /
    ///   [`ResidencyManager::shrink_to`] so [`SlotPool::admitted`] drops to the planned slot count
    ///   within one decode step.
    /// - Under [`MemoryPressure::Normal`], once `clock_ms - normal_since_ms >= PRESSURE_RECOVERY_MS`,
    ///   calls [`PrefetchCoordinator::restore_base_slot_pool_cap`] /
    ///   [`ResidencyManager::restore_base_slot_pool_cap`] to restore the baseline slot capacity.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shrinking or restoring residency fails.
    pub fn step_residency(
        &mut self,
        model: &Model,
        coordinator: Option<&mut PrefetchCoordinator>,
        residency: Option<&mut ResidencyManager>,
        slot_pool: Option<&Arc<dyn SlotPool>>,
    ) -> flm_common::Result<usize> {
        if self.use_wall_clock {
            let wall_ms = flm_common::Clock::now_epoch_ms();
            if wall_ms > self.clock_ms {
                self.clock_ms = wall_ms;
            }
        }
        match self.current_pressure {
            MemoryPressure::Moderate | MemoryPressure::Critical => {
                let planned_slots = self.planned_slots_for_pressure(model, self.current_pressure);
                let admitted = if let Some(coord) = coordinator {
                    let cap = coord.shrink_to(planned_slots).map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "Failed to shrink coordinator residency under {:?}: {err}",
                            self.current_pressure
                        ))
                    })?;
                    if let Some(res) = residency {
                        res.shrink_to(planned_slots).map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "Failed to shrink residency manager under {:?}: {err}",
                                self.current_pressure
                            ))
                        })?;
                    }
                    cap
                } else if let Some(res) = residency {
                    if let Some(pool) = slot_pool {
                        res.shrink_to_with_pool(planned_slots, pool.as_ref())
                    } else {
                        res.shrink_to(planned_slots)
                    }
                    .map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "Failed to shrink residency manager under {:?}: {err}",
                            self.current_pressure
                        ))
                    })?
                } else if let Some(pool) = slot_pool {
                    let cap = planned_slots.min(pool.num_slots());
                    pool.set_admitted(cap);
                    cap
                } else {
                    planned_slots
                };
                self.shrunk_cap = Some(admitted);
                self.normal_since_ms = None;
                Ok(admitted)
            }
            MemoryPressure::Normal => {
                let should_restore = self.shrunk_cap.is_some()
                    && self.normal_since_ms.is_some_and(|since| {
                        self.clock_ms.saturating_sub(since) >= PRESSURE_RECOVERY_MS
                    });
                if should_restore {
                    let restored = if let Some(coord) = coordinator {
                        let cap = coord.restore_base_slot_pool_cap().map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "Failed to restore base slot pool cap on coordinator: {err}"
                            ))
                        })?;
                        if let Some(res) = residency {
                            res.restore_base_slot_pool_cap().map_err(|err| {
                                flm_common::Error::Compute(format!(
                                    "Failed to restore base slot pool cap on residency manager: {err}"
                                ))
                            })?;
                        }
                        cap
                    } else if let Some(res) = residency {
                        let cap = res.restore_base_slot_pool_cap().map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "Failed to restore base slot pool cap on residency manager: {err}"
                            ))
                        })?;
                        if let Some(pool) = slot_pool {
                            pool.set_admitted(cap);
                        }
                        cap
                    } else if let Some(pool) = slot_pool {
                        let cap = pool.num_slots();
                        pool.set_admitted(cap);
                        cap
                    } else {
                        0
                    };
                    self.shrunk_cap = None;
                    return Ok(restored);
                }
                let fp = self.ensure_fast_path();
                let mut fp_guard = match fp.lock() {
                    Ok(g) => g,
                    Err(poison) => poison.into_inner(),
                };
                let outcome =
                    fp_guard.poll_and_reconcile_decode_step(coordinator, residency, slot_pool)?;
                drop(fp_guard);
                if outcome.shrink_triggered {
                    self.shrunk_cap = Some(outcome.admitted_slots_after);
                    self.normal_since_ms = None;
                } else if self.normal_since_ms.is_none() {
                    self.normal_since_ms = Some(self.clock_ms);
                }
                Ok(outcome.admitted_slots_after)
            }
        }
    }
}

impl crate::Engine {
    /// Apply a live [`MemoryConfig`] update to the running [`crate::Engine`], dynamically resizing
    /// `ResidencyManager`, `SlotPool`, and `MemoryBudget` in-place with zero model reload (`L115.E.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if budget derivation or slot resizing fails.
    pub fn apply_live_memory_config(
        &mut self,
        cfg: &MemoryConfig,
    ) -> flm_common::Result<flm_common::policy::MemoryBudget> {
        let (pressure, profile_override) = match self.memory_controller.lock() {
            Ok(ctrl) => (ctrl.current_pressure(), ctrl.profile_override.clone()),
            Err(poisoned) => {
                let ctrl = poisoned.into_inner();
                (ctrl.current_pressure(), ctrl.profile_override.clone())
            }
        };
        let profile = profile_override.unwrap_or_else(|| {
            crate::stream_init::build_device_profile_for_model(&self.model, pressure)
        });
        let spec = self.model.spec();
        let budget = flm_common::policy::derive_memory_budget(&profile, spec, cfg)
            .map_err(|err| flm_common::Error::Config(err.to_string()))?;
        let template_admitted = if let Some(ref mut res) = self.residency_template {
            let slots = res
                .resize_pool_to_budget(&budget)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            Some(slots)
        } else {
            None
        };
        let shared_admitted = if let Some(ref shared) = self.shared_residency {
            let mut guard = match shared.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let slots = guard
                .resize_pool_to_budget(&budget)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            drop(guard);
            Some(slots)
        } else {
            None
        };
        let mut live_guard = self.live_residency.lock().map_err(|_err| {
            flm_common::Error::Compute("live_residency mutex poisoned".to_owned())
        })?;
        let live_admitted = if let Some(ref mut res) = *live_guard {
            let slots = res
                .resize_pool_to_budget(&budget)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            Some(slots)
        } else {
            None
        };
        drop(live_guard);
        let target_admitted = live_admitted.or(shared_admitted).or(template_admitted);
        if let (Some(slots), Some(pool)) = (target_admitted, self.slot_pool.as_ref()) {
            pool.set_admitted(slots.min(pool.num_slots()));
        }
        Ok(budget)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use flm_common::{
        policy::PRESSURE_RECOVERY_MS,
        psi_monitor::{
            PressurePollSnapshot, PressureSource, ProcSelfStatusMetrics, PsiMemoryMetrics,
        },
    };
    use flm_model::ModelConfig;
    use flm_testkit::TinyModelSpec;

    use super::*;

    const BASE_SLOTS: usize = 64;
    const SLOT_BYTES: usize = 64;
    const ANON_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;
    const POST_PRELOAD_START_MS: u64 = PRESSURE_RECOVERY_MS + 3_000;
    const TOKEN_INTERVAL_MS: u64 = 20;

    #[derive(Debug)]
    struct TogglePsiSource {
        spiking: Arc<AtomicBool>,
    }

    impl PressureSource for TogglePsiSource {
        fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
            if self.spiking.load(Ordering::Acquire) {
                PressurePollSnapshot {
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
                        vm_swap_bytes: 0,
                        vm_pin_bytes: 0,
                        has_rss_anon: true,
                    },
                    gpu_driver_allocated_bytes: 0,
                    true_anon_footprint_bytes: 950 * 1024 * 1024,
                    anon_budget_bytes,
                    pressure_level: MemoryPressure::Critical,
                }
            } else {
                PressurePollSnapshot {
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
                    anon_budget_bytes,
                    pressure_level: MemoryPressure::Normal,
                }
            }
        }
    }

    fn build_cpu_tiny_model() -> Model {
        let config = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
            .expect("tiny config parses");
        let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        Model::zeros(device, &config)
    }

    #[test]
    fn test_fast_path_psi_shrink_resets_normal_since_ms_and_prevents_one_token_thrash() {
        let model = build_cpu_tiny_model();
        let spiking = Arc::new(AtomicBool::new(true));
        let mut controller = EngineMemoryPressureController::new();
        {
            let fp = controller.ensure_fast_path();
            let mut guard = fp.lock().expect("fast_path lock");
            guard.set_anon_budget_bytes(ANON_BUDGET_BYTES);
            guard.set_source(Box::new(TogglePsiSource {
                spiking: Arc::clone(&spiking),
            }));
        }

        let pool: Arc<dyn SlotPool> = Arc::new(
            flm_stream::VulkanSlotPool::new_host(BASE_SLOTS, SLOT_BYTES).expect("host slot pool"),
        );
        let mut residency = ResidencyManager::new(BASE_SLOTS);

        // Simulate preload taking > PRESSURE_RECOVERY_MS while `normal_since_ms` began at Some(0).
        controller.advance_clock(POST_PRELOAD_START_MS);
        let after_tok0 = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("token 0 PSI shrink");
        assert!(
            after_tok0 < BASE_SLOTS,
            "PSI spike must shrink admitted slots below {BASE_SLOTS}, got {after_tok0}"
        );
        assert_eq!(
            controller.normal_since_ms(),
            None,
            "fast-path PSI shrink must reset normal_since_ms to None"
        );

        // Next token 20ms later with PSI still active: must NOT restore to BASE_SLOTS.
        controller.advance_clock(POST_PRELOAD_START_MS + TOKEN_INTERVAL_MS);
        let after_tok1 = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("token 1 PSI steady");
        assert!(
            after_tok1 < BASE_SLOTS,
            "consecutive token under PSI must stay shrunk (no grow->shrink thrash), got {after_tok1}"
        );
        assert_eq!(controller.normal_since_ms(), None);

        // PSI clears on token 2: starts hysteresis window at `quiet_start_ms`, still shrunk.
        spiking.store(false, Ordering::Release);
        let quiet_start_ms = POST_PRELOAD_START_MS + TOKEN_INTERVAL_MS * 2;
        controller.advance_clock(quiet_start_ms);
        let after_tok2 = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("token 2 PSI cleared");
        assert_eq!(after_tok2, after_tok1);
        assert_eq!(controller.normal_since_ms(), Some(quiet_start_ms));

        // 1ms before PRESSURE_RECOVERY_MS expires: must remain shrunk.
        controller.advance_clock(quiet_start_ms + PRESSURE_RECOVERY_MS - 1);
        let before_recovery = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("step before recovery");
        assert_eq!(before_recovery, after_tok1);

        // Another transient PSI spike mid-recovery resets the hysteresis timer back to None.
        spiking.store(true, Ordering::Release);
        let second_spike_ms = quiet_start_ms + PRESSURE_RECOVERY_MS - 1;
        controller.advance_clock(second_spike_ms);
        let after_second_spike = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("second PSI spike");
        assert!(after_second_spike <= after_tok1);
        assert_eq!(controller.normal_since_ms(), None);

        // Clear PSI again and verify restoration only after a full PRESSURE_RECOVERY_MS window.
        spiking.store(false, Ordering::Release);
        let second_quiet_ms = second_spike_ms + TOKEN_INTERVAL_MS;
        controller.advance_clock(second_quiet_ms);
        let still_shrunk = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("second quiet start");
        assert_eq!(still_shrunk, after_second_spike);
        assert_eq!(controller.normal_since_ms(), Some(second_quiet_ms));

        controller.advance_clock(second_quiet_ms + PRESSURE_RECOVERY_MS);
        let restored = controller
            .step_residency(&model, None, Some(&mut residency), Some(&pool))
            .expect("post-hysteresis restore");
        assert_eq!(restored, BASE_SLOTS);
        assert_eq!(pool.admitted(), BASE_SLOTS);
    }
}
