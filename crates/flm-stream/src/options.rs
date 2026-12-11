//! Streaming configuration options.

/// Baseline slot capacity used for unit test defaults (256 slots).
const TEST_DEFAULT_STREAM_SLOTS: usize = 256;

/// Default number of expert bundle slots in the GPU LRU pool (test-only `L75.H.2`).
#[cfg(test)]
pub const DEFAULT_STREAM_SLOTS: usize = TEST_DEFAULT_STREAM_SLOTS;

/// Policy governing how the expert LRU slot pool capacity in [`StreamOptions`] was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SlotSizingPolicy {
    /// Default state: auto-size unless `slots` was explicitly modified via struct literal.
    #[default]
    DefaultAuto,
    /// Explicitly request dynamic post-load memory auto-sizing (`flm` CLI/runtime default when `--slots` is omitted).
    DynamicAuto,
    /// Explicitly pin the slot pool to a fixed slot count (`--slots N`).
    Explicit,
}

/// Resolved instruction for how streaming init must treat [`StreamOptions::slots`].
///
/// Distinct from [`SlotSizingPolicy`], which records *who* chose the value; this records *what the
/// engine must do about it*, and exists so that streaming init cannot re-plan over a value that a
/// planner already produced (`docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSizingDecision {
    /// Use [`StreamOptions::slots`] as requested, clamped only to the experts the model actually has.
    HonourRequested,
    /// No caller decided; derive the slot count from the loaded model's device profile.
    DeriveFromModel,
}

/// Options configuring the expert streaming and LRU cache engine.
#[derive(Debug, Clone)]
pub struct StreamOptions /* options */ {
    /// Residency mode for expert streaming (default: `StreamMode::Verify`).
    pub mode: crate::prefetch::StreamMode,
    /// Number of expert bundle slots in the GPU LRU pool (derived by `flm_common::policy::plan_with_config`).
    pub slots: usize,
    /// Policy governing whether `slots` is derived from policy or explicitly pinned.
    pub slot_sizing: SlotSizingPolicy,
    /// Number of worker threads for background IO and memcpy (default: 4).
    pub io_threads: usize,
    /// Number of tokens of lookahead prefetch (default: 1).
    pub prefetch_depth: usize,
    /// Whether to load the entire layer during prefill (default: true).
    pub prefill_whole_layer: bool,
    /// Optional limit on how many layers use whole-layer prefill.
    pub prefill_layers: Option<u32>,
    /// Sequential read touch on startup to populate OS page cache (default: true).
    pub warm_on_start: bool,
    /// Pin predicted experts in the LRU pool so they cannot be evicted (default: true).
    pub pin_predicted: bool,
    /// Opt-in flag to enable legacy history slot staging on non-consumer layers (default: false).
    pub history_slots: bool,
    /// Cross-layer speculative MoE expert prefetch strategy (`L103.H.3`).
    pub strategy: crate::prefetch::MoePrefetchStrategy,
    /// Whether end-of-token `TokenRoutingSummary` soft-miss slot repair via background `IoPool` is enabled (`L115.A.4`).
    pub soft_miss_async_slot_repair: bool,
}

impl Default for StreamOptions /* default */ {
    fn default() -> Self {
        Self {
            mode: crate::prefetch::StreamMode::Verify,
            slots: TEST_DEFAULT_STREAM_SLOTS,
            slot_sizing: SlotSizingPolicy::DefaultAuto,
            io_threads: 4,
            prefetch_depth: 1,
            prefill_whole_layer: true,
            prefill_layers: None,
            warm_on_start: true,
            pin_predicted: true,
            history_slots: false,
            strategy: crate::prefetch::MoePrefetchStrategy::default(),
            soft_miss_async_slot_repair: true,
        }
    }
}

impl StreamOptions /* methods */ {
    /// Configure whether end-of-token `TokenRoutingSummary` soft-miss background slot repair is active (`L115.A.4`).
    #[must_use]
    pub const fn with_soft_miss_async_slot_repair(mut self, enabled: bool) -> Self {
        self.soft_miss_async_slot_repair = enabled;
        self
    }

    /// Override the streaming execution mode (`L118.B.1`).
    #[must_use]
    pub const fn with_mode(mut self, mode: crate::prefetch::StreamMode) -> Self {
        self.mode = mode;
        self
    }

    /// Construct [`StreamOptions`] directly from an [`flm_common::policy::ExecutionPolicy`] (`docs/design/memory_budget_and_hot_path.md` §1.2).
    #[must_use]
    pub fn from_execution_policy(policy: &flm_common::policy::ExecutionPolicy) -> Self {
        let core_opts = policy.stream_options();
        let mode = match policy.residency {
            flm_common::ResidencyPolicy::Resident => crate::prefetch::StreamMode::Resident,
            flm_common::ResidencyPolicy::StreamedExperts(_) => {
                crate::prefetch::StreamMode::SoftMiss
            }
        };
        Self {
            mode,
            slots: core_opts.slots.max(crate::tuning::MIN_SLOTS),
            slot_sizing: SlotSizingPolicy::DynamicAuto,
            io_threads: core_opts.io_threads,
            prefetch_depth: core_opts.prefetch_depth,
            prefill_whole_layer: core_opts.prefill_whole_layer,
            prefill_layers: core_opts.prefill_layers,
            warm_on_start: core_opts.warm_on_start,
            pin_predicted: core_opts.pin_predicted,
            history_slots: core_opts.history_slots,
            strategy: crate::prefetch::MoePrefetchStrategy::default(),
            soft_miss_async_slot_repair: true,
        }
    }

    /// Default per-slot byte budget when not overridden by a model's [`flm_common::ModelSpec::expert_bundle_bytes`].
    #[must_use]
    pub const fn default_slot_bytes(&self) -> usize {
        crate::store::BUNDLE_BYTES
    }

    /// Construct [`StreamOptions`] from a [`flm_common::StreamOptions`] specification.
    #[must_use]
    pub const fn from_core_options(core_opts: &flm_common::StreamOptions) -> Self {
        Self {
            mode: crate::prefetch::StreamMode::SoftMiss,
            slots: core_opts.slots,
            slot_sizing: SlotSizingPolicy::Explicit,
            io_threads: core_opts.io_threads,
            prefetch_depth: core_opts.prefetch_depth,
            prefill_whole_layer: core_opts.prefill_whole_layer,
            prefill_layers: core_opts.prefill_layers,
            warm_on_start: core_opts.warm_on_start,
            pin_predicted: core_opts.pin_predicted,
            history_slots: core_opts.history_slots,
            strategy: crate::prefetch::MoePrefetchStrategy::LookaheadGate,
            soft_miss_async_slot_repair: true,
        }
    }

    /// Pin `slots` to an explicit override (`SlotSizingPolicy::Explicit`) and clamp to hardware bounds.
    pub fn set_explicit_slots(&mut self, slots: usize) {
        self.slots = slots;
        self.slot_sizing = SlotSizingPolicy::Explicit;
        self.clamp_slots();
    }

    /// Mark `slots` as dynamically auto-sized (`SlotSizingPolicy::DynamicAuto`) with `initial_slots` as the pre-load ceiling.
    pub const fn set_dynamic_auto_slots(&mut self, initial_slots: usize) {
        self.slots = initial_slots;
        self.slot_sizing = SlotSizingPolicy::DynamicAuto;
    }

    /// Resolve how the engine must interpret [`StreamOptions::slots`] at streaming-init time.
    ///
    /// `DynamicAuto` and `Explicit` both mean "a caller already decided": the former via the single
    /// authoritative `ExecutionPlan::derive` planner call
    /// (`docs/design/memory_budget_and_hot_path.md` §1.2), the latter via an operator override
    /// (`--slots N`). Only an untouched [`SlotSizingPolicy::DefaultAuto`] leaves the decision to the
    /// engine, which is the one case where no planner has run yet.
    #[must_use]
    pub const fn slot_sizing_decision(&self) -> SlotSizingDecision {
        match self.slot_sizing {
            SlotSizingPolicy::DefaultAuto if self.slots == TEST_DEFAULT_STREAM_SLOTS => {
                SlotSizingDecision::DeriveFromModel
            }
            SlotSizingPolicy::DefaultAuto
            | SlotSizingPolicy::DynamicAuto
            | SlotSizingPolicy::Explicit => SlotSizingDecision::HonourRequested,
        }
    }

    /// Returns whether this configuration uses an auto-sizing policy (`DefaultAuto` or `DynamicAuto`).
    #[must_use]
    pub const fn is_auto_sizing_enabled(&self) -> bool {
        matches!(
            self.slot_sizing,
            SlotSizingPolicy::DefaultAuto | SlotSizingPolicy::DynamicAuto
        )
    }

    /// Clamp `slots` within hardware and model specification bounds (`L80.C.4`).
    pub fn clamp_slots_for_spec(&mut self, spec: &flm_common::spec::ModelSpec) {
        self.clamp_slots_for_bundle(spec.expert_bundle_bytes());
    }

    /// Clamp slot capacity to valid bounds `[MIN_SLOTS, MAX_SLOTS]` and prevent `> 2 GiB` (`i32::MAX`) contiguous SPIR-V allocations.
    pub fn clamp_slots(&mut self) {
        self.clamp_slots_for_bundle(crate::store::BUNDLE_BYTES);
    }

    /// Clamp slot capacity to valid bounds `[MIN_SLOTS, MAX_SLOTS]` and prevent `> 2 GiB` (`i32::MAX`) contiguous SPIR-V allocations
    /// based on the model's actual expert bundle size in bytes.
    pub fn clamp_slots_for_bundle(&mut self, bundle_bytes: usize) {
        self.slots = self
            .slots
            .clamp(crate::tuning::MIN_SLOTS, crate::tuning::MAX_SLOTS);

        let bundle_bytes = bundle_bytes.max(1);
        let max_safe_slots = usize::try_from(i32::MAX)
            .unwrap_or(0usize)
            .div_euclid(bundle_bytes)
            .saturating_sub(1);
        if self.slots > max_safe_slots {
            self.slots = max_safe_slots;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_execution_policy_adopts_planned_slots_and_io_threads() {
        let profile = flm_common::policy::DeviceProfile {
            memory: flm_common::policy::MemoryProfile {
                total_ram_bytes: 16 * flm_common::policy::GIB_BYTES,
                available_budget_bytes: 8 * flm_common::policy::GIB_BYTES,
                device_local_budget_bytes: 8 * flm_common::policy::GIB_BYTES,
                pressure: flm_common::policy::MemoryPressure::Normal,
                architecture: flm_common::policy::MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            storage: flm_common::probe_storage_profile(std::path::Path::new(".")),
            compute: flm_common::policy::ComputeProfile::default(),
            limits: flm_common::policy::DeviceLimits::default(),
            thermal: flm_common::policy::ThermalProfile::default(),
        };
        let spec = flm_common::ModelSpec {
            arch: flm_common::ArchId::BAILING,
            dims: flm_common::Dims {
                vocab_size: 128_000,
                hidden_size: 1792,
                num_hidden_layers: 24,
                max_position_embeddings: 8192,
                tie_word_embeddings: false,
            },
            norm: flm_common::NormSpec {
                kind: flm_common::NormKind::RmsNorm,
                eps: 1e-6,
            },
            attn_cfgs: vec![],
            mlp_cfgs: vec![],
            layers: vec![],
            rope: flm_common::RopeSpec {
                theta: 10000.0,
                style: flm_common::RopeStyle::Neox,
                partial_rotary_factor: 1.0,
                scaling: flm_common::RopeScaling::None,
            },
            quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
            residency: flm_common::ResidencyPolicy::Resident,
            quirks: flm_common::ArchQuirks::for_arch(flm_common::ArchId::BAILING),
        };
        let policy = flm_common::policy::plan_with_config(
            &profile,
            &spec,
            &flm_common::policy::SessionShape::default(),
            &flm_common::policy::MemoryConfig::default(),
        )
        .expect("valid execution policy");
        let opts = StreamOptions::from_execution_policy(&policy);
        assert_eq!(
            opts.slots,
            policy.slots.count().max(crate::tuning::MIN_SLOTS)
        );
        assert_eq!(opts.io_threads, policy.io_threads);
    }

    fn qwen36_35b_spec() -> flm_common::spec::ModelSpec {
        flm_common::spec::ModelSpec {
            arch: flm_common::ArchId::QWEN36_35B,
            dims: flm_common::Dims {
                vocab_size: 248_320,
                hidden_size: 2048,
                num_hidden_layers: 40,
                max_position_embeddings: 8192,
                tie_word_embeddings: false,
            },
            norm: flm_common::NormSpec {
                kind: flm_common::NormKind::RmsNorm,
                eps: 1e-6,
            },
            attn_cfgs: vec![],
            mlp_cfgs: vec![flm_common::spec::MlpSpec::Moe(flm_common::spec::MoeSpec {
                n_routed: flm_common::types::ExpertCount::new(256),
                top_k: flm_common::types::ExpertCount::new(8),
                intermediate: 512,
                shared: Some(flm_common::spec::SharedExpertSpec {
                    intermediate: 512,
                    gated: true,
                }),
                routing: flm_common::spec::RoutingSpec::SoftmaxTopK(Box::new(
                    flm_common::spec::SoftmaxTopKSpec { norm_topk: true },
                )),
                layout: flm_common::spec::ExpertLayout::Stacked,
                act: flm_common::spec::ActKind::Swiglu,
            })],
            layers: vec![],
            rope: flm_common::RopeSpec {
                theta: 10_000_000.0,
                style: flm_common::RopeStyle::Neox,
                partial_rotary_factor: 0.25,
                scaling: flm_common::RopeScaling::None,
            },
            quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
            residency: flm_common::ResidencyPolicy::Resident,
            quirks: flm_common::ArchQuirks::for_arch(flm_common::ArchId::QWEN36_35B),
        }
    }

    #[test]
    fn test_clamp_slots_respects_i32_max_spirv_offset() {
        let spec = qwen36_35b_spec();
        let bundle_bytes = spec.expert_bundle_bytes();
        let max_safe_slots = usize::try_from(i32::MAX)
            .unwrap_or(0usize)
            .div_euclid(bundle_bytes)
            - 1;
        let mut opts = StreamOptions {
            slots: 100_000,
            ..Default::default()
        };
        opts.clamp_slots_for_spec(&spec);
        assert_eq!(opts.slots, max_safe_slots);
        assert!(i32::try_from((opts.slots + 1) * bundle_bytes).is_ok());
    }

    #[test]
    fn test_clamp_slots_for_bundle_35b() {
        const BUNDLE_35B: usize = 1_769_472;
        let max_safe_slots = usize::try_from(i32::MAX)
            .unwrap_or(0usize)
            .div_euclid(BUNDLE_35B)
            - 1;
        let mut opts = StreamOptions {
            slots: 100_000,
            ..Default::default()
        };
        opts.clamp_slots_for_bundle(BUNDLE_35B);
        assert_eq!(opts.slots, max_safe_slots);
        assert!(i32::try_from((opts.slots + 1) * BUNDLE_35B).is_ok());
    }

    #[test]
    fn test_slot_sizing_policy_transitions() {
        let mut opts = StreamOptions::default();
        assert_eq!(opts.slot_sizing, SlotSizingPolicy::DefaultAuto);
        assert!(opts.is_auto_sizing_enabled());

        opts.set_dynamic_auto_slots(640);
        assert_eq!(opts.slot_sizing, SlotSizingPolicy::DynamicAuto);
        assert!(opts.is_auto_sizing_enabled());
        assert_eq!(opts.slots, 640);

        opts.set_explicit_slots(128);
        assert_eq!(opts.slot_sizing, SlotSizingPolicy::Explicit);
        assert!(!opts.is_auto_sizing_enabled());
        assert_eq!(opts.slots, 128);
    }

    #[test]
    fn test_stream_options_from_execution_policy_defaults_class_s_to_soft_miss() {
        const TOTAL_RAM_GIB: u64 = 16;
        const AVAILABLE_BUDGET_GIB: u64 = 8;
        let profile = flm_common::policy::DeviceProfile {
            memory: flm_common::policy::MemoryProfile {
                total_ram_bytes: TOTAL_RAM_GIB * flm_common::policy::GIB_BYTES,
                available_budget_bytes: AVAILABLE_BUDGET_GIB * flm_common::policy::GIB_BYTES,
                device_local_budget_bytes: AVAILABLE_BUDGET_GIB * flm_common::policy::GIB_BYTES,
                pressure: flm_common::policy::MemoryPressure::Normal,
                architecture: flm_common::policy::MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            storage: flm_common::probe_storage_profile(std::path::Path::new(".")),
            compute: flm_common::policy::ComputeProfile::default(),
            limits: flm_common::policy::DeviceLimits::default(),
            thermal: flm_common::policy::ThermalProfile::default(),
        };
        let mut spec = qwen36_35b_spec();
        spec.residency =
            flm_common::ResidencyPolicy::StreamedExperts(flm_common::StreamOptions::default());
        let mut policy = flm_common::policy::plan_with_config(
            &profile,
            &spec,
            &flm_common::policy::SessionShape::default(),
            &flm_common::policy::MemoryConfig::default(),
        )
        .expect("valid execution policy");
        policy.residency =
            flm_common::ResidencyPolicy::StreamedExperts(flm_common::StreamOptions::default());

        let class_s_opts = StreamOptions::from_execution_policy(&policy);
        assert_eq!(class_s_opts.mode, crate::prefetch::StreamMode::SoftMiss);

        let verify_override = class_s_opts.with_mode(crate::prefetch::StreamMode::Verify);
        assert_eq!(verify_override.mode, crate::prefetch::StreamMode::Verify);

        let core_derived = StreamOptions::from_core_options(&flm_common::StreamOptions::default());
        assert_eq!(core_derived.mode, crate::prefetch::StreamMode::SoftMiss);
        assert_eq!(
            core_derived
                .with_mode(crate::prefetch::StreamMode::Verify)
                .mode,
            crate::prefetch::StreamMode::Verify
        );

        policy.residency = flm_common::ResidencyPolicy::Resident;
        let resident_opts = StreamOptions::from_execution_policy(&policy);
        assert_eq!(resident_opts.mode, crate::prefetch::StreamMode::Resident);
        assert_eq!(
            StreamOptions::default().mode,
            crate::prefetch::StreamMode::Verify
        );
    }
}
