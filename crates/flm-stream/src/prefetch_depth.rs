//! Adaptive prefetch depth controller for lookahead expert streaming (`L100.E.2`).
//!
//! Dynamically adjusts lookahead prefetch depth within `[MIN_PREFETCH_DEPTH, MAX_PREFETCH_DEPTH]`
//! based on runtime demand miss feedback and free slot reserves.

use flm_common::{MAX_ACTIVE_PREFETCH_DEPTH, MIN_ACTIVE_PREFETCH_DEPTH};

/// Minimum allowed lookahead prefetch depth (1 layer).
pub const MIN_PREFETCH_DEPTH: usize = MIN_ACTIVE_PREFETCH_DEPTH;

/// Maximum allowed lookahead prefetch depth (4 layers).
pub const MAX_PREFETCH_DEPTH: usize = MAX_ACTIVE_PREFETCH_DEPTH;

/// Free slot reserve threshold required before increasing prefetch depth (8 slots, `L100.E.2`).
pub const PREFETCH_SLOT_RESERVE: usize = 8;

/// Adaptive controller that adjusts lookahead prefetch depth based on observed misses
/// and available free slots (`L100.E.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchDepthController {
    current_depth: usize,
    min_depth: usize,
    max_depth: usize,
    slot_reserve: usize,
}

impl Default for PrefetchDepthController {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefetchDepthController {
    /// Creates a new controller initialized to [`MIN_PREFETCH_DEPTH`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_depth: MIN_PREFETCH_DEPTH,
            min_depth: MIN_PREFETCH_DEPTH,
            max_depth: MAX_PREFETCH_DEPTH,
            slot_reserve: PREFETCH_SLOT_RESERVE,
        }
    }

    /// Creates a new controller with an explicit initial prefetch depth, clamped to `[min, max]`.
    #[must_use]
    pub const fn with_initial_depth(depth: usize) -> Self {
        let clamped = if depth < MIN_PREFETCH_DEPTH {
            MIN_PREFETCH_DEPTH
        } else if depth > MAX_PREFETCH_DEPTH {
            MAX_PREFETCH_DEPTH
        } else {
            depth
        };
        Self {
            current_depth: clamped,
            min_depth: MIN_PREFETCH_DEPTH,
            max_depth: MAX_PREFETCH_DEPTH,
            slot_reserve: PREFETCH_SLOT_RESERVE,
        }
    }

    /// Creates a controller with custom bounds and slot reserve.
    #[must_use]
    pub const fn with_bounds_and_reserve(
        initial_depth: usize,
        min_depth: usize,
        max_depth: usize,
        slot_reserve: usize,
    ) -> Self {
        let clamped = if initial_depth < min_depth {
            min_depth
        } else if initial_depth > max_depth {
            max_depth
        } else {
            initial_depth
        };
        Self {
            current_depth: clamped,
            min_depth,
            max_depth,
            slot_reserve,
        }
    }

    /// Returns the current prefetch depth.
    #[must_use]
    pub const fn current_depth(&self) -> usize {
        self.current_depth
    }

    /// Returns the minimum allowed prefetch depth.
    #[must_use]
    pub const fn min_depth(&self) -> usize {
        self.min_depth
    }

    /// Returns the maximum allowed prefetch depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Returns the free slot reserve threshold.
    #[must_use]
    pub const fn slot_reserve(&self) -> usize {
        self.slot_reserve
    }

    /// Explicitly sets the prefetch depth, clamping to `[min_depth, max_depth]`.
    pub fn set_depth(&mut self, depth: usize) {
        self.current_depth = depth.clamp(self.min_depth, self.max_depth);
    }

    /// Observes demand misses and available free slots, potentially increasing prefetch depth (`L100.E.2`).
    ///
    /// If `demand_misses > 0` and `free_slots > PREFETCH_SLOT_RESERVE`, prefetch depth is raised by 1,
    /// bounded above by `MAX_PREFETCH_DEPTH`.
    ///
    /// Returns `true` if prefetch depth was increased.
    pub fn record_demand_misses(&mut self, demand_misses: usize, free_slots: usize) -> bool {
        if demand_misses > 0
            && free_slots > self.slot_reserve
            && self.current_depth < self.max_depth
        {
            self.current_depth = (self.current_depth + 1).min(self.max_depth);
            true
        } else {
            false
        }
    }

    /// Observes unused evictions of prefetched experts, lowering prefetch depth (`L100.E.2`).
    ///
    /// If `unused_evictions > 0`, prefetch depth is reduced by 1, bounded below by `MIN_PREFETCH_DEPTH`.
    ///
    /// Returns `true` if prefetch depth was decreased.
    pub fn record_unused_evictions(&mut self, unused_evictions: usize) -> bool {
        if unused_evictions > 0 && self.current_depth > self.min_depth {
            self.current_depth = self.current_depth.saturating_sub(1).max(self.min_depth);
            true
        } else {
            false
        }
    }

    /// Combined feedback step handling demand misses and unused evictions (`L100.E.2`).
    ///
    /// If `unused_evictions > 0`, decreases prefetch depth. Otherwise if `demand_misses > 0`
    /// and `free_slots > slot_reserve`, increases prefetch depth.
    ///
    /// Returns the resulting prefetch depth.
    pub fn update(
        &mut self,
        demand_misses: usize,
        unused_evictions: usize,
        free_slots: usize,
    ) -> usize {
        if unused_evictions > 0 {
            self.record_unused_evictions(unused_evictions);
        } else if demand_misses > 0 {
            self.record_demand_misses(demand_misses, free_slots);
        }
        self.current_depth
    }
}
