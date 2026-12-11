#![forbid(unsafe_code)]
//! Android `onTrimMemory` lifecycle bridge and runtime memory controller (`docs/android.md` §1.3.4, `L43.3`).
//!
//! Bridges `ComponentCallbacks2.onTrimMemory(level)` over FFI into `flm-runtime`, immediately:
//! 1. Flushing host-resident prefix/scratch caches (`PrefixCache::evict_host_ram_entries`),
//! 2. Issuing `MADV_DONTNEED` (`advise(Advice::DontNeed)`) across open `MmapSource` shards to release
//!    OS page cache (`RssFile`) before Android 17 enforces the 50% `memNotVisible` ceiling, and
//! 3. Re-planning `SlotPool` target residency through the attached [`Engine`]
//!    (`Engine::apply_memory_pressure(MemoryPressure::Critical)`) while strictly preserving active
//!    generation state (`active_generation_preserved = true`). With no engine attached the cap is
//!    left unchanged and [`SlotPoolTrimOutcome::NoEngineAttached`] is recorded (`L80.C.2`: no
//!    blind halving of a counter).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use flm_engine::Engine;
use flm_safetensors::{
    Advice,
    source::{ByteSource, MmapSource},
};
use serde::{Deserialize, Serialize};

use crate::{error::RuntimeError, prefix_cache::PrefixCache, types::MemoryPressure};

/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE` constant (`5`).
pub const ANDROID_TRIM_MEMORY_RUNNING_MODERATE: i32 = 5;
/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW` constant (`10`).
pub const ANDROID_TRIM_MEMORY_RUNNING_LOW: i32 = 10;
/// Android `ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL` constant (`15`).
pub const ANDROID_TRIM_MEMORY_RUNNING_CRITICAL: i32 = 15;
/// Android `ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN` constant (`20`).
pub const ANDROID_TRIM_MEMORY_UI_HIDDEN: i32 = 20;
/// Android `ComponentCallbacks2.TRIM_MEMORY_BACKGROUND` constant (`40`).
pub const ANDROID_TRIM_MEMORY_BACKGROUND: i32 = 40;
/// Android `ComponentCallbacks2.TRIM_MEMORY_MODERATE` constant (`60`).
pub const ANDROID_TRIM_MEMORY_MODERATE: i32 = 60;
/// Android `ComponentCallbacks2.TRIM_MEMORY_COMPLETE` constant (`80`).
pub const ANDROID_TRIM_MEMORY_COMPLETE: i32 = 80;

/// Diagnostic logged when an aggressive trim arrives with no [`Engine`] attached (`L80.C.2`).
pub const TRIM_NO_ENGINE_ATTACHED_MSG: &str = "Aggressive memory trim with no Engine attached: SlotPool cap left unchanged (no re-plan possible)";

/// Outcome of the `SlotPool` contraction step of an aggressive trim (`L80.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotPoolTrimOutcome {
    /// An attached [`Engine`] re-planned residency under `MemoryPressure::Critical` and the cap was set to the planned slot count.
    EngineReplanned {
        /// Planned target `SlotPool` residency cap (in slots).
        target_slot_pool_cap: usize,
    },
    /// No [`Engine`] was attached, so no re-plan was possible; the cap was left at its current value.
    NoEngineAttached {
        /// Unchanged current `SlotPool` residency cap (in slots).
        current_slot_pool_cap: usize,
    },
}

impl SlotPoolTrimOutcome {
    /// Target `SlotPool` residency cap in effect after the contraction step.
    #[must_use]
    pub const fn target_slot_pool_cap(self) -> usize {
        match self {
            Self::EngineReplanned {
                target_slot_pool_cap,
            } => target_slot_pool_cap,
            Self::NoEngineAttached {
                current_slot_pool_cap,
            } => current_slot_pool_cap,
        }
    }
}

/// Strongly-typed Android `ComponentCallbacks2` memory trim levels (`docs/android.md` §1.3.4, `L43.3`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MemoryTrimLevel {
    /// `TRIM_MEMORY_RUNNING_MODERATE` (5): device beginning to run low on memory while app is running.
    RunningModerate = ANDROID_TRIM_MEMORY_RUNNING_MODERATE,
    /// `TRIM_MEMORY_RUNNING_LOW` (10): device running much lower on memory while app is running.
    RunningLow = ANDROID_TRIM_MEMORY_RUNNING_LOW,
    /// `TRIM_MEMORY_RUNNING_CRITICAL` (15): device running extremely low on memory while app is running.
    RunningCritical = ANDROID_TRIM_MEMORY_RUNNING_CRITICAL,
    /// `TRIM_MEMORY_UI_HIDDEN` (20): UI is hidden (`memVisible` -> `memNotVisible` 50% cliff).
    UiHidden = ANDROID_TRIM_MEMORY_UI_HIDDEN,
    /// `TRIM_MEMORY_BACKGROUND` (40): process has entered background LRU list.
    Background = ANDROID_TRIM_MEMORY_BACKGROUND,
    /// `TRIM_MEMORY_MODERATE` (60).
    Moderate = ANDROID_TRIM_MEMORY_MODERATE,
    /// `TRIM_MEMORY_COMPLETE` (80).
    Complete = ANDROID_TRIM_MEMORY_COMPLETE,
}

impl MemoryTrimLevel {
    /// Convert this trim level to its integer Android `ComponentCallbacks2` constant.
    #[must_use]
    pub const fn as_android_int(self) -> i32 {
        self as i32
    }

    /// Alias returning the integer Android `ComponentCallbacks2` constant.
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Returns `true` if this level requires immediate cache eviction, `MADV_DONTNEED`, and a `SlotPool` re-plan.
    #[must_use]
    pub const fn requires_aggressive_reclaim(self) -> bool {
        !matches!(self, Self::RunningModerate | Self::RunningLow)
    }

    /// Returns `true` if `SlotPool` residency should be re-planned under `MemoryPressure::Critical` on the attached engine.
    #[must_use]
    pub const fn should_contract_slot_pool(self) -> bool {
        self.requires_aggressive_reclaim()
    }

    /// Map Android trim level to internal runtime [`MemoryPressure`] tier policy.
    #[must_use]
    pub const fn to_runtime_memory_pressure(self) -> MemoryPressure {
        match self {
            Self::RunningModerate | Self::RunningLow | Self::UiHidden => MemoryPressure::Moderate,
            Self::RunningCritical | Self::Background | Self::Moderate | Self::Complete => {
                MemoryPressure::Critical
            }
        }
    }
}

impl TryFrom<i32> for MemoryTrimLevel {
    type Error = RuntimeError;

    fn try_from(level: i32) -> Result<Self, Self::Error> {
        match level {
            ANDROID_TRIM_MEMORY_RUNNING_MODERATE => Ok(Self::RunningModerate),
            ANDROID_TRIM_MEMORY_RUNNING_LOW => Ok(Self::RunningLow),
            ANDROID_TRIM_MEMORY_RUNNING_CRITICAL => Ok(Self::RunningCritical),
            ANDROID_TRIM_MEMORY_UI_HIDDEN => Ok(Self::UiHidden),
            ANDROID_TRIM_MEMORY_BACKGROUND => Ok(Self::Background),
            ANDROID_TRIM_MEMORY_MODERATE => Ok(Self::Moderate),
            ANDROID_TRIM_MEMORY_COMPLETE => Ok(Self::Complete),
            other => Err(RuntimeError::InvalidRequest(format!(
                "Unrecognized Android ComponentCallbacks2 trim memory level: {other}"
            ))),
        }
    }
}

/// Telemetry report detailing actions taken during an `on_trim_memory` callback (`L43.3`, `L177.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryTrimReport {
    /// Number of host-resident prefix or scratch cache entries evicted from anonymous RAM (`RssAnon`).
    pub prefix_entries_evicted: usize,
    /// Total bytes across open `MmapSource` shards advised with `MADV_DONTNEED` (`RssFile` page cache released).
    pub madvise_bytes_reclaimed: usize,
    /// Clamped target `SlotPool` residency capacity (in slots) after trim.
    pub target_slot_pool_cap: usize,
    /// Clamped target `SlotPool` residency capacity in bytes (`target_slot_pool_cap * slot_bytes`, or `0` when no `Engine` is attached).
    #[serde(default)]
    pub target_slot_pool_bytes: u64,
    /// Whether active generation state (ongoing turns and session KV caches) was strictly preserved without loss.
    pub active_generation_preserved: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixPageReclaim {
    HostOnly,
    HostAndMadvise,
}

fn usize_to_u64_logged(value: usize, label: &'static str) -> u64 {
    match u64::try_from(value) {
        Ok(converted) => converted,
        Err(err) => {
            tracing::warn!(error = %err, value, label, "usize->u64 conversion overflowed");
            u64::MAX
        }
    }
}

fn compute_target_slot_pool_bytes(engine_opt: Option<&Engine>, target_slot_pool_cap: usize) -> u64 {
    let Some(engine) = engine_opt else {
        return 0;
    };
    let slot_bytes = engine.slot_pool.as_ref().map_or_else(
        || engine.model.expert_bundle_bytes(),
        |pool| pool.slot_bytes(),
    );
    usize_to_u64_logged(target_slot_pool_cap, "target_slot_pool_cap")
        .saturating_mul(usize_to_u64_logged(slot_bytes, "slot_bytes"))
}

/// Controller coordinating zero-`RssAnon` prefix cache eviction, `MADV_DONTNEED` page reclamation,
///
/// and `SlotPool` residency clamping across `LocalBackend`, `Runtime`, and `SessionRegistry`.
#[derive(Debug)]
pub struct RuntimeMemoryController {
    prefix_cache: Arc<Mutex<PrefixCache>>,
    slot_pool_cap: Arc<AtomicUsize>,
    base_slot_pool_cap: usize,
    mmap_sources: Arc<Mutex<Vec<Arc<MmapSource>>>>,
}

impl RuntimeMemoryController {
    /// Create a new `RuntimeMemoryController` managing the given `PrefixCache` and initial slot pool capacity.
    #[must_use]
    pub fn new(prefix_cache: Arc<Mutex<PrefixCache>>, initial_slot_pool_cap: usize) -> Self {
        Self {
            prefix_cache,
            slot_pool_cap: Arc::new(AtomicUsize::new(initial_slot_pool_cap)),
            base_slot_pool_cap: initial_slot_pool_cap,
            mmap_sources: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Access the managed [`PrefixCache`].
    #[must_use]
    pub const fn prefix_cache(&self) -> &Arc<Mutex<PrefixCache>> {
        &self.prefix_cache
    }

    /// Query the current target `SlotPool` residency capacity (in slots).
    #[must_use]
    pub fn slot_pool_cap(&self) -> usize {
        self.slot_pool_cap.load(Ordering::SeqCst)
    }

    /// Set the current target `SlotPool` residency capacity (in slots).
    pub fn set_slot_pool_cap(&self, slots: usize) {
        self.slot_pool_cap.store(slots, Ordering::SeqCst);
    }

    /// Restore the `SlotPool` target capacity to its initial foreground baseline.
    pub fn restore_base_slot_pool_cap(&self) {
        self.restore_base_slot_pool_cap_with_engine(None);
    }

    /// Restore the `SlotPool` target capacity to its initial foreground baseline and synchronize an attached [`Engine`].
    pub fn restore_base_slot_pool_cap_with_engine(&self, engine_opt: Option<&Engine>) {
        let cap = engine_opt.map_or(self.base_slot_pool_cap, Engine::restore_base_slot_pool_cap);
        self.slot_pool_cap.store(cap, Ordering::SeqCst);
    }

    /// Register an open [`MmapSource`] shard so that `on_trim_memory` issues `MADV_DONTNEED` across it.
    pub fn register_mmap_source(&self, source: Arc<MmapSource>) {
        match self.mmap_sources.lock() {
            Ok(mut guard) => guard.push(source),
            Err(poison) => {
                tracing::error!(error = %poison, "Mmap sources lock poisoned during registration");
                poison.into_inner().push(source);
            }
        }
    }

    /// Re-plan `SlotPool` residency under `MemoryPressure::Critical` on the attached [`Engine`], or
    ///
    /// leave the cap unchanged when no engine is attached (`L80.C.2`: never halve a bare counter).
    #[must_use]
    pub fn contract_slot_pool(&self, engine_opt: Option<&Engine>) -> SlotPoolTrimOutcome {
        if let Some(engine) = engine_opt {
            let target_slot_pool_cap =
                engine.apply_memory_pressure(flm_common::policy::MemoryPressure::Critical);
            self.slot_pool_cap
                .store(target_slot_pool_cap, Ordering::SeqCst);
            SlotPoolTrimOutcome::EngineReplanned {
                target_slot_pool_cap,
            }
        } else {
            let current_slot_pool_cap = self.slot_pool_cap.load(Ordering::SeqCst);
            tracing::warn!(current_slot_pool_cap, "{TRIM_NO_ENGINE_ATTACHED_MSG}");
            SlotPoolTrimOutcome::NoEngineAttached {
                current_slot_pool_cap,
            }
        }
    }

    /// Execute memory trim actions for `level` without an attached `Engine`.
    #[must_use]
    pub fn on_trim_memory(&self, level: MemoryTrimLevel) -> MemoryTrimReport {
        self.execute_trim(level, None, 0)
    }

    fn evict_prefix_cache_for_trim(&self, mode: PrefixPageReclaim) -> (usize, usize) {
        let mut guard = match self.prefix_cache.lock() {
            Ok(g) => g,
            Err(poison) => {
                tracing::error!(error = %poison, "PrefixCache lock poisoned during trim");
                poison.into_inner()
            }
        };
        let evicted = guard.evict_host_ram_entries();
        let reclaimed = match mode {
            PrefixPageReclaim::HostAndMadvise => guard.advise_dontneed_all(),
            PrefixPageReclaim::HostOnly => 0,
        };
        drop(guard);
        (evicted, reclaimed)
    }

    fn reclaim_mmap_pages(&self, engine_opt: Option<&Engine>) -> usize {
        let mut reclaimed = 0usize;
        if let Some(engine) = engine_opt {
            reclaimed = reclaimed.saturating_add(engine.model.release_safetensors_page_cache());
        }
        let sources_guard = match self.mmap_sources.lock() {
            Ok(g) => g,
            Err(poison) => {
                tracing::error!(error = %poison, "Mmap sources lock poisoned during trim");
                poison.into_inner()
            }
        };
        for src in sources_guard.iter() {
            let len = match usize::try_from(src.len()) {
                Ok(n) => n,
                Err(err) => {
                    tracing::debug!(error = %err, "MmapSource length overflowed usize during trim");
                    continue;
                }
            };
            if len > 0 {
                match src.advise(0..len, Advice::DontNeed) {
                    Ok(()) => reclaimed = reclaimed.saturating_add(len),
                    Err(err) => {
                        tracing::debug!(error = %err, "Registered MmapSource madvise DontNeed warning");
                    }
                }
            }
        }
        drop(sources_guard);
        reclaimed
    }

    /// Execute memory trim actions for `level`, optionally advising an attached [`Engine`]'s expert store
    /// and incorporating `extra_evicted` session entries.
    #[must_use]
    pub fn execute_trim(
        &self,
        level: MemoryTrimLevel,
        engine_opt: Option<&Engine>,
        extra_evicted: usize,
    ) -> MemoryTrimReport {
        if let Some(engine) = engine_opt {
            engine.set_background_ui_hidden(matches!(
                level,
                MemoryTrimLevel::UiHidden
                    | MemoryTrimLevel::Background
                    | MemoryTrimLevel::Moderate
                    | MemoryTrimLevel::Complete
            ));
        }
        if level.requires_aggressive_reclaim() {
            let (evicted, cache_reclaimed) =
                self.evict_prefix_cache_for_trim(PrefixPageReclaim::HostAndMadvise);
            let mmap_reclaimed = self.reclaim_mmap_pages(engine_opt);
            flm_engine::prefill::clear_gemma4_prefill_batch_pool();
            if let Some(engine) = engine_opt {
                engine.model.context.reclaim_transient_caches();
            }
            let target_slot_pool_cap = self.contract_slot_pool(engine_opt).target_slot_pool_cap();
            let target_slot_pool_bytes =
                compute_target_slot_pool_bytes(engine_opt, target_slot_pool_cap);
            MemoryTrimReport {
                prefix_entries_evicted: extra_evicted.saturating_add(evicted),
                madvise_bytes_reclaimed: cache_reclaimed.saturating_add(mmap_reclaimed),
                target_slot_pool_cap,
                target_slot_pool_bytes,
                active_generation_preserved: true,
            }
        } else {
            let (evicted, _) = self.evict_prefix_cache_for_trim(PrefixPageReclaim::HostOnly);
            let target_slot_pool_cap = self.slot_pool_cap.load(Ordering::SeqCst);
            let target_slot_pool_bytes =
                compute_target_slot_pool_bytes(engine_opt, target_slot_pool_cap);
            MemoryTrimReport {
                prefix_entries_evicted: extra_evicted.saturating_add(evicted),
                madvise_bytes_reclaimed: 0,
                target_slot_pool_cap,
                target_slot_pool_bytes,
                active_generation_preserved: true,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use flm_engine::Engine;
    use flm_model::ModelConfig;
    use flm_tokenizer::BpeTokenizer;

    use super::{MemoryTrimLevel, RuntimeMemoryController, SlotPoolTrimOutcome};
    use crate::prefix_cache::PrefixCache;

    const INITIAL_SLOT_CAP: usize = 64;

    fn controller() -> RuntimeMemoryController {
        RuntimeMemoryController::new(
            Arc::new(Mutex::new(PrefixCache::host_only())),
            INITIAL_SLOT_CAP,
        )
    }

    fn create_test_engine() -> Option<Arc<Engine>> {
        let context = match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => Arc::new(ctx),
            Err(err) => {
                tracing::warn!(error = %err, "Vulkan compute context initialization failed");
                return None;
            }
        };
        let spec = flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 1,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 1024,
        };
        let config = ModelConfig::from_json_str(&spec.config_json_string())
            .expect("tiny model spec config JSON must parse");
        let tokenizer = Arc::new(BpeTokenizer::dummy());
        match Engine::with_dummy(context, &config, tokenizer) {
            Ok(engine) => Some(Arc::new(engine)),
            Err(err) => {
                tracing::debug!(error = %err, "Engine::with_dummy unavailable in memory_pressure test");
                None
            }
        }
    }

    #[test]
    fn critical_trim_without_engine_leaves_slot_pool_cap_unchanged() {
        let ctl = controller();
        for level in [
            MemoryTrimLevel::UiHidden,
            MemoryTrimLevel::RunningCritical,
            MemoryTrimLevel::Background,
            MemoryTrimLevel::Complete,
        ] {
            let report = ctl.on_trim_memory(level);
            assert_eq!(
                report.target_slot_pool_cap, INITIAL_SLOT_CAP,
                "{level:?}: no engine attached must not change the reported cap"
            );
            assert_eq!(
                report.target_slot_pool_bytes, 0,
                "{level:?}: no engine attached must report 0 target_slot_pool_bytes"
            );
            assert_eq!(
                ctl.slot_pool_cap(),
                INITIAL_SLOT_CAP,
                "{level:?}: no engine attached must not change the stored cap"
            );
            assert!(report.active_generation_preserved);
        }
        assert_eq!(
            ctl.contract_slot_pool(None),
            SlotPoolTrimOutcome::NoEngineAttached {
                current_slot_pool_cap: INITIAL_SLOT_CAP
            }
        );
        assert_eq!(ctl.slot_pool_cap(), INITIAL_SLOT_CAP);
    }

    #[test]
    fn critical_trim_with_engine_replans_via_apply_memory_pressure() {
        let Some(engine) = create_test_engine() else {
            tracing::warn!("no Vulkan device; skipping engine re-plan trim test");
            return;
        };
        let expected = engine.apply_memory_pressure(flm_common::policy::MemoryPressure::Critical);
        let sentinel = expected.saturating_add(1).saturating_mul(2);
        let ctl = controller();
        ctl.set_slot_pool_cap(sentinel);

        let outcome = ctl.contract_slot_pool(Some(&engine));
        assert_eq!(
            outcome,
            SlotPoolTrimOutcome::EngineReplanned {
                target_slot_pool_cap: expected
            }
        );
        assert_eq!(ctl.slot_pool_cap(), expected);

        ctl.set_slot_pool_cap(sentinel);
        let report = ctl.execute_trim(MemoryTrimLevel::RunningCritical, Some(&engine), 0);
        assert_eq!(report.target_slot_pool_cap, expected);
        let expected_slot_bytes = engine.slot_pool.as_ref().map_or_else(
            || engine.model.expert_bundle_bytes(),
            |pool| pool.slot_bytes(),
        );
        let expected_pool_bytes = u64::try_from(expected)
            .expect("expected cap u64")
            .saturating_mul(u64::try_from(expected_slot_bytes).expect("slot bytes u64"));
        assert_eq!(report.target_slot_pool_bytes, expected_pool_bytes);
        assert_eq!(ctl.slot_pool_cap(), expected);
        assert_ne!(
            report.target_slot_pool_cap,
            sentinel >> 1,
            "must not be a blind halving"
        );
    }
}
