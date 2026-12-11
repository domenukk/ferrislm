//! Workgroup counts and grid dimensions for compute dispatches.

#![forbid(unsafe_code)]

/// The number of workgroups to launch on each axis.
///
/// Note that this counts *workgroups*, not individual threads: a `Dispatch` of `x: 4`
/// against a shader declaring `@workgroup_size(64)` runs 256 invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dispatch {
    /// Workgroups on the x axis.
    pub x: u32,
    /// Workgroups on the y axis.
    pub y: u32,
    /// Workgroups on the z axis.
    pub z: u32,
}

impl Dispatch {
    /// A 3D grid of workgroups.
    #[must_use]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// A 1D row of `x` workgroups.
    #[must_use]
    pub const fn x(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// A 1D row of `x` workgroups (convenience alias for [`Self::x`]).
    #[must_use]
    pub const fn linear(x: u32) -> Self {
        Self::x(x)
    }

    /// A 2D grid of `x` by `y` workgroups.
    #[must_use]
    pub const fn xy(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// Returns `true` if any axis is zero, meaning no work would be performed.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.x == 0 || self.y == 0 || self.z == 0
    }

    /// Total number of workgroups launched.
    ///
    /// Returned as a `u128` because three `u32` axes can exceed `u64::MAX`, and a
    /// saturated or wrapped total would be incorrect.
    #[must_use]
    pub const fn total(self) -> u128 {
        (self.x as u128) * (self.y as u128) * (self.z as u128)
    }
}

/// Rounds `items` up to a whole number of workgroups of `group` threads.
///
/// Rounding up means the last workgroup may be partially idle, so shaders must guard
/// against out-of-range invocations.
///
/// Returns 0 if `group` is zero.
#[must_use]
pub const fn workgroups_for(items: u32, group: u32) -> u32 {
    if group == 0 { 0 } else { items.div_ceil(group) }
}

/// Rounds `items` up to a whole number of workgroups, returning `None` if `group == 0`.
#[must_use]
pub const fn checked_workgroups_for(items: u32, group: u32) -> Option<u32> {
    if group == 0 {
        None
    } else {
        Some(items.div_ceil(group))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_dispatch_sets_y_and_z_to_one() {
        let d = Dispatch::linear(16);
        assert_eq!(d.x, 16);
        assert_eq!(d.y, 1);
        assert_eq!(d.z, 1);
        assert_eq!(d.total(), 16);
        assert!(!d.is_empty());
    }

    #[test]
    fn empty_dispatch_detected() {
        assert!(Dispatch::new(0, 1, 1).is_empty());
        assert!(Dispatch::new(1, 0, 1).is_empty());
        assert!(Dispatch::new(1, 1, 0).is_empty());
    }

    #[test]
    fn workgroups_for_rounds_up() {
        assert_eq!(workgroups_for(0, 64), 0);
        assert_eq!(workgroups_for(1, 64), 1);
        assert_eq!(workgroups_for(64, 64), 1);
        assert_eq!(workgroups_for(65, 64), 2);
        assert_eq!(workgroups_for(10, 0), 0);
    }

    #[test]
    fn checked_workgroups_for_behavior() {
        assert_eq!(checked_workgroups_for(65, 64), Some(2));
        assert_eq!(checked_workgroups_for(64, 64), Some(1));
        assert_eq!(checked_workgroups_for(0, 64), Some(0));
        assert_eq!(checked_workgroups_for(10, 0), None);
    }
}
