#![forbid(unsafe_code)]
//! Pressure and thermal response policies (`docs/design/serve.md` §16.4.5).
//!
//! Enforces honest degradation under device constraints:
//! 1. Memory pressure (`Moderate`, `Critical`) triggers automatic tier demotion (Hot -> Warm -> Cold -> Evicted).
//! 2. Thermal throttling reduces concurrent request interleaving towards 1 without modifying user parameters.

use crate::types::{MemoryPressure, ThermalState};

/// Calculate maximum allowed concurrent active streams given the current thermal state.
///
/// Under sustained thermal throttling (`Serious` or `Critical`), concurrency is throttled
/// towards 1 to prevent device thermal trip, while preserving sampling parameters,
/// top-p, and context length unchanged (`docs/design/serve.md` §16.4.5).
#[must_use]
pub fn max_allowed_concurrency(thermal_state: ThermalState, configured_max: usize) -> usize {
    match thermal_state {
        ThermalState::Nominal | ThermalState::Fair => configured_max.max(1),
        ThermalState::Serious => 2.min(configured_max).max(1),
        ThermalState::Critical => 1,
    }
}

/// Target tier distribution policy under memory pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PressureTarget {
    /// Maximum hot sessions allowed under this pressure level.
    pub max_hot: usize,
    /// Maximum warm sessions allowed under this pressure level.
    pub max_warm: usize,
}

impl PressureTarget {
    /// Compute pressure targets from the current memory pressure level and base limits.
    #[must_use]
    pub const fn for_pressure(
        level: MemoryPressure,
        base_max_hot: usize,
        base_max_warm: usize,
    ) -> Self {
        match level {
            MemoryPressure::Normal => Self {
                max_hot: base_max_hot,
                max_warm: base_max_warm,
            },
            MemoryPressure::Moderate => Self {
                max_hot: if base_max_hot < 1 { base_max_hot } else { 1 },
                max_warm: base_max_warm,
            },
            MemoryPressure::Critical => Self {
                max_hot: 0,
                max_warm: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thermal_concurrency_throttling() {
        assert_eq!(max_allowed_concurrency(ThermalState::Nominal, 4), 4);
        assert_eq!(max_allowed_concurrency(ThermalState::Fair, 4), 4);
        assert_eq!(max_allowed_concurrency(ThermalState::Serious, 4), 2);
        assert_eq!(max_allowed_concurrency(ThermalState::Critical, 4), 1);
        assert_eq!(max_allowed_concurrency(ThermalState::Serious, 1), 1);
    }

    #[test]
    fn test_pressure_targets_ladder() {
        let normal = PressureTarget::for_pressure(MemoryPressure::Normal, 4, 8);
        assert_eq!(normal.max_hot, 4);
        assert_eq!(normal.max_warm, 8);

        let moderate = PressureTarget::for_pressure(MemoryPressure::Moderate, 4, 8);
        assert_eq!(moderate.max_hot, 1);
        assert_eq!(moderate.max_warm, 8);

        let critical = PressureTarget::for_pressure(MemoryPressure::Critical, 4, 8);
        assert_eq!(critical.max_hot, 0);
        assert_eq!(critical.max_warm, 0);
    }
}
