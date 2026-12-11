//! Immutable [`ExecutionPlan`] derivation and residency reconciliation (`DESIGN.md` §1.6.4).

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    ExecutionClass, HOST_TIER_T1_MAX_BYTES, HostCapabilities, HostTier,
    MeasuredHitRateDistribution, OperatingPoint, compute_kv_budget_bytes,
};
use crate::{
    policy::SlotCapacity,
    spec::{ResidencyPolicy, StreamOptions},
};

/// Immutable execution plan derived once at model load from a model spec, host capabilities, and session shape (`DESIGN.md` §1.6.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    /// Derived execution class (`S`, `R`, or `D`).
    pub class: ExecutionClass,
    /// Host memory tier (`T0`, `T1`, `T2`, or `T3`).
    pub tier: HostTier,
    /// Assigned expert slot pool capacity (`0` for Class D, `total_routed_experts` for Class R, bounded working set for Class S).
    pub slot_pool_size: usize,
    /// Lookahead prefetch depth (`0` for Class D and Class R).
    pub prefetch_depth: usize,
    /// Total KV / latent cache budget in bytes.
    pub kv_budget_bytes: u64,
    /// Underlying execution policy governing scheduling, quantization, and paging.
    pub policy: crate::policy::ExecutionPolicy,
}

fn validate_caps_against_floor(
    model: &crate::spec::ModelSpec,
    caps: &HostCapabilities,
    shape: &crate::policy::SessionShape,
    floor: &crate::policy::FeasibilityFloor,
    kv_precision: crate::policy::KvPrecision,
) -> crate::error::Result<()> {
    use crate::error::{Error, ShortfallKind};

    let required_single_buffer =
        super::caps::max_required_single_buffer_bytes_for_kv(model, shape, kv_precision);
    let required_single_binding =
        super::caps::max_required_single_binding_bytes_for_kv(model, shape, kv_precision);

    if caps.device_memory_bytes < floor.total_floor_bytes {
        return Err(Error::PlanShortfall {
            kind: ShortfallKind::DeviceMemory,
            required_bytes: floor.total_floor_bytes,
            available_bytes: caps.device_memory_bytes,
            shortfall_bytes: floor
                .total_floor_bytes
                .saturating_sub(caps.device_memory_bytes),
        });
    }

    let effective_binding = caps.effective_single_buffer_limit_bytes();
    if effective_binding < required_single_binding {
        return Err(Error::PlanShortfall {
            kind: ShortfallKind::MaxStorageBufferBinding,
            required_bytes: required_single_binding,
            available_bytes: effective_binding,
            shortfall_bytes: required_single_binding.saturating_sub(effective_binding),
        });
    }

    if caps.max_buffer_size < required_single_buffer {
        return Err(Error::PlanShortfall {
            kind: ShortfallKind::MaxBufferSize,
            required_bytes: required_single_buffer,
            available_bytes: caps.max_buffer_size,
            shortfall_bytes: required_single_buffer.saturating_sub(caps.max_buffer_size),
        });
    }
    Ok(())
}

/// Construct a [`crate::policy::DeviceProfile`] from measured [`HostCapabilities`] and real
/// physical `total_ram_bytes`, preventing double-subtraction of `host_reserve` on unified memory.
#[must_use]
pub fn build_device_profile_from_caps_with_total_ram(
    caps: &HostCapabilities,
    total_ram_bytes: u64,
) -> crate::policy::DeviceProfile {
    use crate::policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, ThermalProfile,
    };

    let effective_total = total_ram_bytes.max(caps.device_memory_bytes);
    let max_buffer_size = if caps.max_buffer_size > 0 {
        caps.max_buffer_size
    } else {
        caps.max_storage_buffer_binding_size
    };
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: effective_total,
            available_budget_bytes: caps.device_memory_bytes,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: if caps.unified_memory {
                MemoryArchitecture::Unified
            } else {
                MemoryArchitecture::Discrete
            },
            reclaimable_breakdown: None,
        },
        storage: crate::storage_probe::probe_storage_profile(std::path::Path::new(".")),
        compute: ComputeProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: caps.effective_single_buffer_limit_bytes(),
            max_buffer_size,
            ..DeviceLimits::default()
        },
        thermal: ThermalProfile::default(),
    }
}

/// Construct a [`crate::policy::DeviceProfile`] from measured [`HostCapabilities`].
#[must_use]
pub fn build_device_profile_from_caps(caps: &HostCapabilities) -> crate::policy::DeviceProfile {
    build_device_profile_from_caps_with_total_ram(caps, caps.device_memory_bytes)
}

impl ExecutionPlan {
    /// Derive a strongly-typed [`ExecutionPlan`] from model specification, measured host capabilities, and session shape (`DESIGN.md` §1.6.4).
    ///
    /// # Errors
    /// Fails loudly with [`crate::error::Error::PlanShortfall`] naming the exact shortfall if `caps` cannot satisfy
    /// the model's arithmetic feasibility floor or single-buffer binding limits (`L41.2`).
    /// Never silently downgrades context length, tier, or falls back to CPU.
    pub fn derive(
        model: &crate::spec::ModelSpec,
        caps: &HostCapabilities,
        shape: &crate::policy::SessionShape,
    ) -> crate::error::Result<Self> {
        Self::derive_with_total_ram(model, caps, shape, caps.device_memory_bytes)
    }

    /// Derive an [`ExecutionPlan`] using the host's real physical `total_ram_bytes` so unified-memory
    /// planners do not double-subtract `host_reserve` from an already-reserved `caps.device_memory_bytes`.
    ///
    /// # Errors
    /// Fails loudly with [`crate::error::Error::PlanShortfall`] naming the exact shortfall if `caps` cannot satisfy
    /// the model's arithmetic feasibility floor or single-buffer binding limits.
    pub fn derive_with_total_ram(
        model: &crate::spec::ModelSpec,
        caps: &HostCapabilities,
        shape: &crate::policy::SessionShape,
        total_ram_bytes: u64,
    ) -> crate::error::Result<Self> {
        Self::derive_with_total_ram_and_kv_precision(
            model,
            caps,
            shape,
            total_ram_bytes,
            crate::policy::KvPrecision::Bf16,
        )
    }

    /// Derive an [`ExecutionPlan`] honoring both physical `total_ram_bytes` and `kv_precision`.
    ///
    /// # Errors
    /// Fails loudly with [`crate::error::Error::PlanShortfall`] if memory or buffer limits fail.
    pub fn derive_with_total_ram_and_kv_precision(
        model: &crate::spec::ModelSpec,
        caps: &HostCapabilities,
        shape: &crate::policy::SessionShape,
        total_ram_bytes: u64,
        kv_precision: crate::policy::KvPrecision,
    ) -> crate::error::Result<Self> {
        use crate::policy::{DEFAULT_IO_THREADS, compute_feasibility_floor};

        let floor = compute_feasibility_floor(model, shape, DEFAULT_IO_THREADS);
        validate_caps_against_floor(model, caps, shape, &floor, kv_precision)?;

        let profile = build_device_profile_from_caps_with_total_ram(caps, total_ram_bytes);

        let mut policy = crate::policy::plan_with_config(
            &profile,
            model,
            shape,
            &crate::policy::MemoryConfig::default(),
        )?;

        let (class, tier, slot_pool_size, prefetch_depth) = if model.is_dense() {
            policy.residency = ResidencyPolicy::Resident;
            policy.slots = SlotCapacity::AllResident(0);
            (ExecutionClass::Dense, caps.tier(), 0, 0)
        } else {
            let total_experts = model.total_routed_experts();
            let bundle_bytes = model.expert_bundle_bytes();
            let min_slots = floor.min_slots(bundle_bytes);
            if matches!(policy.residency, ResidencyPolicy::Resident) {
                (ExecutionClass::ResidentMoe, HostTier::T3, total_experts, 0)
            } else {
                let stream_options = policy.stream_options();
                let assigned_slots = stream_options.slots;
                let span = total_experts.saturating_sub(min_slots);
                let achieved_extra = assigned_slots.saturating_sub(min_slots);
                let span_tier = if achieved_extra.saturating_mul(3) < span {
                    HostTier::T0
                } else if achieved_extra.saturating_mul(3) < span.saturating_mul(2) {
                    HostTier::T1
                } else {
                    HostTier::T2
                };
                let effective_tier = if caps.device_memory_bytes >= HOST_TIER_T1_MAX_BYTES {
                    HostTier::T2
                } else {
                    span_tier
                };
                (
                    ExecutionClass::StreamedMoe,
                    effective_tier,
                    assigned_slots,
                    stream_options.prefetch_depth,
                )
            }
        };

        let kv_budget_bytes = compute_kv_budget_bytes(model, &policy, shape);

        Ok(Self {
            class,
            tier,
            slot_pool_size,
            prefetch_depth,
            kv_budget_bytes,
            policy,
        })
    }

    /// Derive an [`ExecutionPlan`] with `caps` calibrated to simulate a target [`HostTier`] for CI tier matrix testing (`L41.7`).
    ///
    /// # Errors
    /// Returns [`crate::error::Error::PlanShortfall`] if the simulated tier's memory cannot satisfy the model's feasibility floor.
    pub fn derive_for_tier_override(
        model: &crate::spec::ModelSpec,
        caps: &HostCapabilities,
        shape: &crate::policy::SessionShape,
        tier: HostTier,
    ) -> crate::error::Result<Self> {
        if model.is_dense() {
            let mut plan = Self::derive(model, &caps.with_capped_memory_tier(tier), shape)?;
            plan.tier = tier;
            return Ok(plan);
        }

        let floor = crate::policy::compute_feasibility_floor(
            model,
            shape,
            crate::policy::DEFAULT_IO_THREADS,
        );
        let total_experts = model.total_routed_experts();
        let bundle_bytes_usize = model.expert_bundle_bytes();
        let bundle_bytes = bundle_bytes_usize as u64;
        let all_experts_bytes = (total_experts as u64).saturating_mul(bundle_bytes);
        let resident_all_needed = floor
            .non_expert_reserve_bytes()
            .saturating_add(all_experts_bytes);
        let one_layer_experts_bytes =
            (model.max_routed_experts_per_layer() as u64).saturating_mul(bundle_bytes);
        let unified_staging_surcharge = (all_experts_bytes
            >> crate::policy::UNIFIED_PRELOAD_STAGING_HEADROOM_SHIFT)
            .min(one_layer_experts_bytes);
        let full_residency_threshold = if caps.unified_memory {
            resident_all_needed.saturating_add(unified_staging_surcharge)
        } else {
            resident_all_needed
        }
        .max(floor.total_floor_bytes.saturating_add(bundle_bytes.max(1)));

        let max_stream_budget = full_residency_threshold.saturating_sub(bundle_bytes);
        let stream_budget_span = max_stream_budget.saturating_sub(floor.total_floor_bytes);

        let sim_memory = match tier {
            HostTier::T0 => floor
                .total_floor_bytes
                .saturating_add(stream_budget_span >> 2),
            HostTier::T1 => floor
                .total_floor_bytes
                .saturating_add(stream_budget_span >> 1),
            HostTier::T2 => floor
                .total_floor_bytes
                .saturating_add(stream_budget_span.saturating_mul(3) >> 2),
            HostTier::T3 => full_residency_threshold.saturating_add(bundle_bytes),
        };

        let mut sim_caps = *caps;
        sim_caps.device_memory_bytes = sim_memory;
        let mut plan = Self::derive(model, &sim_caps, shape)?;
        plan.tier = tier;
        if tier == HostTier::T3 {
            plan.class = ExecutionClass::ResidentMoe;
            plan.slot_pool_size = total_experts;
            plan.prefetch_depth = 0;
            plan.policy.residency = ResidencyPolicy::Resident;
            plan.policy.slots = SlotCapacity::AllResident(total_experts);
        } else if matches!(plan.class, ExecutionClass::ResidentMoe) {
            plan.class = ExecutionClass::StreamedMoe;
            let min_slots = floor.min_slots(bundle_bytes_usize);
            let bounded_slots = if total_experts > min_slots {
                let extra = total_experts.saturating_sub(min_slots);
                match tier {
                    HostTier::T0 => min_slots,
                    HostTier::T1 => min_slots.saturating_add(extra >> 1),
                    HostTier::T2 => min_slots.saturating_add((extra.saturating_mul(3)) >> 2),
                    HostTier::T3 => total_experts,
                }
            } else {
                match tier {
                    HostTier::T0 => (total_experts >> 2).max(1),
                    HostTier::T1 => (total_experts >> 1).max(1),
                    HostTier::T2 => ((total_experts.saturating_mul(3)) >> 2).max(1),
                    HostTier::T3 => total_experts,
                }
            };
            plan.slot_pool_size = bounded_slots;
            let prefetch = if plan.prefetch_depth < 1 {
                1
            } else {
                plan.prefetch_depth
            };
            plan.prefetch_depth = prefetch;
            let mut opts = StreamOptions::with_slots(bounded_slots);
            opts.prefetch_depth = prefetch;
            plan.policy.residency = ResidencyPolicy::StreamedExperts(opts);
            plan.policy.slots = SlotCapacity::Auto(bounded_slots);
        }
        Ok(plan)
    }

    /// Override the slot pool capacity (e.g. when user passes `--slots` on CLI or when post-trunk
    /// allocation realizes fewer slots than `total_routed_experts`, `L183.C`).
    #[must_use]
    pub const fn with_slot_pool_override(mut self, slot_pool_size: usize) -> Self {
        let prev_slots = self.slot_pool_size;
        self.slot_pool_size = slot_pool_size;
        if slot_pool_size < prev_slots && matches!(self.class, ExecutionClass::ResidentMoe) {
            self.class = ExecutionClass::StreamedMoe;
            let prefetch = if self.prefetch_depth < 1 {
                crate::policy::MIN_ACTIVE_PREFETCH_DEPTH
            } else {
                self.prefetch_depth
            };
            self.prefetch_depth = prefetch;
            let mut opts = StreamOptions::with_slots(slot_pool_size);
            opts.io_threads = self.policy.io_threads;
            opts.prefetch_depth = prefetch;
            self.policy.residency = ResidencyPolicy::StreamedExperts(opts);
        } else if let ResidencyPolicy::StreamedExperts(ref mut opts) = self.policy.residency {
            opts.slots = slot_pool_size;
            if opts.prefetch_depth == 0 && slot_pool_size > 0 {
                opts.prefetch_depth = crate::policy::MIN_ACTIVE_PREFETCH_DEPTH;
                self.prefetch_depth = crate::policy::MIN_ACTIVE_PREFETCH_DEPTH;
            }
        }
        self.policy.slots = SlotCapacity::Auto(slot_pool_size);
        self
    }

    /// Return the measured device memory byte count used to derive this plan's [`HostTier`] (`L79.C.3`).
    #[must_use]
    pub const fn tier_basis_bytes(&self) -> u64 {
        self.policy.memory_budget.usable_pool_bytes
    }

    /// Return the allocated KV cache budget in tokens derived by `plan_with_config` (`L79.C.3`).
    #[must_use]
    pub fn kv_budget_tokens(&self) -> u32 {
        let total = self
            .policy
            .kv_pages
            .max_pages()
            .saturating_mul(self.policy.kv_pages.tokens_per_page());
        saturating_usize_to_u32(total)
    }

    /// Reconcile [`ExecutionPlan`] with the post-load [`ResidencyPolicy`] and actual `ResidencyManager::num_slots` (`L79.C.3`).
    ///
    /// Per `docs/design/conformance_and_benchmarks.md` §9.12.1, `ExecutionClass::ResidentMoe` (`R`)
    /// is `ExecutionClass::StreamedMoe` (`S`) with a pool that holds all routed experts and never evicts.
    #[must_use]
    pub const fn with_resolved_residency(
        mut self,
        resolved_slots: usize,
        total_routed_experts: usize,
    ) -> Self {
        if matches!(self.class, ExecutionClass::Dense) || total_routed_experts == 0 {
            self.class = ExecutionClass::Dense;
            self.slot_pool_size = 0;
            self.prefetch_depth = 0;
            self.policy.residency = ResidencyPolicy::Resident;
            self.policy.slots = SlotCapacity::AllResident(0);
        } else if resolved_slots >= total_routed_experts {
            self.class = ExecutionClass::ResidentMoe;
            self.slot_pool_size = resolved_slots;
            self.prefetch_depth = 0;
            self.policy.residency = ResidencyPolicy::Resident;
            self.policy.slots = SlotCapacity::AllResident(resolved_slots);
        } else {
            self.class = ExecutionClass::StreamedMoe;
            self.slot_pool_size = resolved_slots;
            if let ResidencyPolicy::StreamedExperts(ref mut opts) = self.policy.residency {
                opts.slots = resolved_slots;
            }
            self.policy.slots = SlotCapacity::Auto(resolved_slots);
        }
        self
    }

    /// Populate an [`OperatingPoint`] from this resolved [`ExecutionPlan`] and `ResidencyManager::num_slots` (`L79.C.3`).
    #[must_use]
    pub fn resolve_operating_point(
        &self,
        resolved_slots: usize,
        total_routed_experts: usize,
        prerouter_active: bool,
        measured_h: MeasuredHitRateDistribution,
    ) -> OperatingPoint {
        let resolved = self
            .clone()
            .with_resolved_residency(resolved_slots, total_routed_experts);
        let prefetch_depth = if prerouter_active
            && matches!(resolved.class, ExecutionClass::StreamedMoe)
            && resolved.prefetch_depth > 0
        {
            Some(saturating_usize_to_u32(resolved.prefetch_depth))
        } else {
            None
        };
        OperatingPoint {
            execution_class: resolved.class,
            host_tier: resolved.tier,
            tier_basis_bytes: resolved.tier_basis_bytes(),
            slot_pool_size: saturating_usize_to_u32(resolved.slot_pool_size),
            prefetch_depth,
            kv_budget_tokens: resolved.kv_budget_tokens(),
            measured_h,
        }
    }

    /// Format a concise single-line banner summary reporting class, tier, slot pool size, prefetch depth, and KV budget (`L41.4`).
    #[must_use]
    pub fn banner_summary(&self) -> String {
        format!(
            "ExecutionPlan: class={} ({}) | tier={} | slot_pool_size={} | prefetch_depth={} | kv_budget_bytes={}",
            self.class.code(),
            self.class.as_str(),
            self.tier.as_str(),
            self.slot_pool_size,
            self.prefetch_depth,
            self.kv_budget_bytes,
        )
    }
}

fn saturating_usize_to_u32(val: usize) -> u32 {
    match u32::try_from(val).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }
}

impl fmt::Display for ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.banner_summary())
    }
}
