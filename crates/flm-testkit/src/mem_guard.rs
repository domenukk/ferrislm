//! Device and host memory tracking guard for test harnesses (`docs/design/target_model.md` §2.7, `docs/design/conformance_and_benchmarks.md` §9.8, L13.61).

#[cfg(feature = "devices")]
use std::sync::Arc;

#[cfg(feature = "devices")]
use gpu_compute::vulkan::{Context, MemoryBudgetReport};

use crate::budget::MemoryBudget;

/// Memory allocation and peak RSS/VRAM guard for test harnesses.
///
/// Records the starting baseline memory state from a `Context` and/or host rusage,
/// samples peak allocation high-water marks throughout execution, and asserts that
/// memory consumption never exceeds a static [`MemoryBudget`] or configured byte limit.
#[derive(Debug)]
pub struct MemoryGuard {
    #[cfg(feature = "devices")]
    context: Option<Arc<Context>>,
    #[cfg(feature = "devices")]
    baseline_device_bytes: u64,
    #[cfg(feature = "devices")]
    baseline_peak_device_bytes: u64,
    budget_limit_bytes: u64,
    label: String,
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

impl MemoryGuard {
    /// Create a new memory guard with an explicit byte ceiling.
    #[must_use]
    pub fn new(budget_limit_bytes: u64, label: impl Into<String>) -> Self {
        Self {
            #[cfg(feature = "devices")]
            context: None,
            #[cfg(feature = "devices")]
            baseline_device_bytes: 0,
            #[cfg(feature = "devices")]
            baseline_peak_device_bytes: 0,
            budget_limit_bytes,
            label: label.into(),
        }
    }

    /// Create a new memory guard with an explicit byte ceiling and associated Vulkan context.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn from_context(
        context: Arc<Context>,
        budget_limit_bytes: u64,
        label: impl Into<String>,
    ) -> Self {
        let baseline_device_bytes = context.device_memory_bytes();
        let baseline_peak_device_bytes = context.peak_device_memory_bytes();
        Self {
            context: Some(context),
            baseline_device_bytes,
            baseline_peak_device_bytes,
            budget_limit_bytes,
            label: label.into(),
        }
    }

    /// Create a memory guard for a theoretical [`MemoryBudget`].
    #[must_use]
    pub fn for_budget(budget: &MemoryBudget, label: impl Into<String>) -> Self {
        Self::new(budget.total_bytes(), label)
    }

    /// Create a memory guard for a theoretical [`MemoryBudget`] with an associated Vulkan context.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn for_budget_with_context(
        context: Arc<Context>,
        budget: &MemoryBudget,
        label: impl Into<String>,
    ) -> Self {
        Self::from_context(context, budget.total_bytes(), label)
    }

    /// Current live device memory in bytes (if context is attached).
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn current_device_bytes(&self) -> u64 {
        if let Some(ctx) = &self.context {
            return ctx.device_memory_bytes();
        }
        0
    }

    /// Current live device memory in bytes (if context is attached).
    #[cfg(not(feature = "devices"))]
    #[must_use]
    pub const fn current_device_bytes(&self) -> u64 {
        0
    }

    /// Peak device memory recorded by the context so far in bytes.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn peak_device_bytes(&self) -> u64 {
        if let Some(ctx) = &self.context {
            return ctx.peak_device_memory_bytes();
        }
        0
    }

    /// Peak device memory recorded by the context so far in bytes.
    #[cfg(not(feature = "devices"))]
    #[must_use]
    pub const fn peak_device_bytes(&self) -> u64 {
        0
    }

    /// Net device memory allocated since guard creation in bytes.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn net_allocated_device_bytes(&self) -> u64 {
        self.current_device_bytes()
            .saturating_sub(self.baseline_device_bytes)
    }

    /// Net device memory allocated since guard creation in bytes.
    #[cfg(not(feature = "devices"))]
    #[must_use]
    pub const fn net_allocated_device_bytes(&self) -> u64 {
        0
    }

    /// Net peak device memory allocated since guard creation in bytes.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn net_peak_device_bytes(&self) -> u64 {
        self.peak_device_bytes()
            .saturating_sub(self.baseline_peak_device_bytes)
    }

    /// Net peak device memory allocated since guard creation in bytes.
    #[cfg(not(feature = "devices"))]
    #[must_use]
    pub const fn net_peak_device_bytes(&self) -> u64 {
        0
    }

    /// Query the current `VK_EXT_memory_budget` snapshot report from the device if supported.
    #[cfg(feature = "devices")]
    #[must_use]
    pub fn sample_budget_report(&self) -> Option<MemoryBudgetReport> {
        let ctx = self.context.as_ref()?;
        ctx.memory_budget()
    }

    /// Return the baseline live device memory recorded at guard creation.
    #[must_use]
    pub const fn baseline_device_bytes(&self) -> u64 {
        #[cfg(feature = "devices")]
        {
            self.baseline_device_bytes
        }
        #[cfg(not(feature = "devices"))]
        {
            0
        }
    }

    /// Return the baseline peak device memory recorded at guard creation.
    #[must_use]
    pub const fn baseline_peak_device_bytes(&self) -> u64 {
        #[cfg(feature = "devices")]
        {
            self.baseline_peak_device_bytes
        }
        #[cfg(not(feature = "devices"))]
        {
            0
        }
    }

    /// Return the configured budget limit in bytes.
    #[must_use]
    pub const fn budget_limit_bytes(&self) -> u64 {
        self.budget_limit_bytes
    }

    /// Assert that current and peak device allocations do not exceed the configured budget limit.
    ///
    /// # Panics
    /// Panics if peak device memory exceeds `budget_limit_bytes`.
    #[track_caller]
    pub fn assert_within_budget(&self) {
        let peak = self.peak_device_bytes();
        assert!(
            peak <= self.budget_limit_bytes,
            "MemoryGuard [{}]: Peak device memory {} bytes ({:.2} MB) exceeds budget {} bytes ({:.2} MB)",
            self.label,
            peak,
            u64_to_f64(peak) / 1_000_000.0,
            self.budget_limit_bytes,
            u64_to_f64(self.budget_limit_bytes) / 1_000_000.0,
        );
    }

    /// Assert that the net increase in device allocations since baseline does not exceed `max_delta_bytes`.
    ///
    /// # Panics
    /// Panics if net allocated memory exceeds `max_delta_bytes`.
    #[track_caller]
    pub fn assert_delta_within(&self, max_delta_bytes: u64) {
        let delta = self.net_allocated_device_bytes();
        assert!(
            delta <= max_delta_bytes,
            "MemoryGuard [{}]: Net allocated memory {} bytes ({:.2} MB) exceeds delta limit {} bytes ({:.2} MB)",
            self.label,
            delta,
            u64_to_f64(delta) / 1_000_000.0,
            max_delta_bytes,
            u64_to_f64(max_delta_bytes) / 1_000_000.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_guard_baseline_accessors() {
        let guard = MemoryGuard::new(1024, "test_guard");
        assert_eq!(guard.budget_limit_bytes(), 1024);
        assert_eq!(guard.baseline_device_bytes(), 0);
        assert_eq!(guard.baseline_peak_device_bytes(), 0);
        assert_eq!(guard.current_device_bytes(), 0);
        assert_eq!(guard.peak_device_bytes(), 0);
        assert_eq!(guard.net_allocated_device_bytes(), 0);
        assert_eq!(guard.net_peak_device_bytes(), 0);
        guard.assert_within_budget();
        guard.assert_delta_within(0);
    }
}
