//! Host-shareable WGSL stride-padded vector types (`array<vec3<T>, N>`).
//!
//! Per W3C WGSL §14.4.1, `vec3<f32>` / `vec3<u32>` / `vec3<i32>` has size `12` and alignment `16`
//! (yielding an array element stride of `16` bytes), while `vec3<f16>` has size `6` and alignment
//! `8` (yielding an array element stride of `8` bytes). Because standard Rust `[f32; 3]` has size
//! `12` and alignment `4`, `[[f32; 3]; N]` cannot match WGSL's array layout.
//!
//! [`PaddedVec3`] and [`PaddedVec3F16`] encode the exact 4-lane WGSL element stride with explicit
//! zeroed tail padding (`0` uninitialized bytes, `#![forbid(unsafe_code)]`) so generated structs
//! containing `array<vec3<T>, N>` match `naga` and WebGPU/Vulkan buffer layouts byte-for-byte.

/// Stride-padded 16-byte mirror of a WGSL `vec3<f32>`, `vec3<u32>`, or `vec3<i32>` array element.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PaddedVec3<T> {
    /// Active `(x, y, z)` lanes at byte offsets `0..12`.
    pub xyz: [T; 3],
    /// Explicit 4-byte WGSL stride padding lane at byte offset `12..16`.
    pub pad: T,
}

impl<T: Copy> PaddedVec3<T> {
    /// Returns the `[x, y, z]` components, discarding the stride padding lane.
    #[must_use]
    pub const fn to_array(self) -> [T; 3] {
        self.xyz
    }
}

/// WGSL 32-bit lane scalar (`f32`, `u32`, `i32`, or a `#[repr(transparent)]` newtype) usable
/// inside [`PaddedVec3`].
pub trait PaddedLane: Copy {
    /// Zero value stored into the explicit 4-byte WGSL stride-padding lane.
    const ZERO: Self;
}

impl PaddedLane for f32 {
    const ZERO: Self = 0.0;
}

impl PaddedLane for u32 {
    const ZERO: Self = 0;
}

impl PaddedLane for i32 {
    const ZERO: Self = 0;
}

impl<T: PaddedLane> PaddedVec3<T> {
    /// Creates a zero-padded `vec3<T>` array element with automatic lane type inference.
    #[must_use]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self {
            xyz: [x, y, z],
            pad: T::ZERO,
        }
    }

    /// Creates a zero-padded `vec3<T>` from `[x, y, z]`.
    #[must_use]
    pub const fn from_array(xyz: [T; 3]) -> Self {
        Self { xyz, pad: T::ZERO }
    }

    /// Broadcasts `value` across `(x, y, z)` with zero padding.
    #[must_use]
    pub const fn splat(value: T) -> Self {
        Self::new(value, value, value)
    }
}

impl<T: PaddedLane> From<[T; 3]> for PaddedVec3<T> {
    fn from(xyz: [T; 3]) -> Self {
        Self::from_array(xyz)
    }
}

impl<T: Copy> From<PaddedVec3<T>> for [T; 3] {
    fn from(v: PaddedVec3<T>) -> Self {
        v.xyz
    }
}

/// Stride-padded 8-byte mirror of a WGSL `vec3<f16>` (`vec3h`) array element (IEEE-754 `binary16` bits).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PaddedVec3F16 {
    /// Active `(x, y, z)` half-precision bit lanes at byte offsets `0..6`.
    pub xyz: [u16; 3],
    /// Explicit 2-byte WGSL stride padding lane at byte offset `6..8`.
    pub pad: u16,
}

impl PaddedVec3F16 {
    /// Creates a zero-padded `vec3<f16>` array element from raw IEEE-754 `f16` bits.
    #[must_use]
    pub const fn new(x_bits: u16, y_bits: u16, z_bits: u16) -> Self {
        Self {
            xyz: [x_bits, y_bits, z_bits],
            pad: 0,
        }
    }

    /// Creates a zero-padded `vec3<f16>` from `[x_bits, y_bits, z_bits]`.
    #[must_use]
    pub const fn from_array(xyz: [u16; 3]) -> Self {
        Self { xyz, pad: 0 }
    }

    /// Returns the `[x_bits, y_bits, z_bits]` components, discarding padding.
    #[must_use]
    pub const fn to_array(self) -> [u16; 3] {
        self.xyz
    }
}

impl From<[u16; 3]> for PaddedVec3F16 {
    fn from(xyz: [u16; 3]) -> Self {
        Self::from_array(xyz)
    }
}

impl From<PaddedVec3F16> for [u16; 3] {
    fn from(v: PaddedVec3F16) -> Self {
        v.xyz
    }
}

const _: () = {
    assert!(size_of::<PaddedVec3<f32>>() == 16);
    assert!(align_of::<PaddedVec3<f32>>() == 16);
    assert!(size_of::<PaddedVec3<u32>>() == 16);
    assert!(align_of::<PaddedVec3<u32>>() == 16);
    assert!(size_of::<PaddedVec3<i32>>() == 16);
    assert!(align_of::<PaddedVec3<i32>>() == 16);
    assert!(size_of::<PaddedVec3F16>() == 8);
    assert!(align_of::<PaddedVec3F16>() == 8);
};
