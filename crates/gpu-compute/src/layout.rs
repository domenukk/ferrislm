//! Memory layout descriptions shared by Rust types and shader interfaces.

#![forbid(unsafe_code)]

use bytemuck::Pod;

const WGSL_U8: &str = "u8";
const WGSL_I32: &str = "i32";
const WGSL_U32: &str = "u32";
const WGSL_F16: &str = "f16";
const WGSL_F32: &str = "f32";
const WGSL_F64: &str = "f64";
const WGSL_ATOMIC: &str = "atomic";
const WGSL_VEC: &str = "vec";
const WGSL_MAT: &str = "mat";
const WGSL_ARRAY: &str = "array";
const SEPARATOR_FIELDS: &str = ", ";

use serde::{Deserialize, Serialize};

pub use crate::reflect::{BindingInfo, ReflectedMember, ReflectedType};

/// The kind of descriptor a resource is bound as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindingType {
    /// Storage buffer (`var<storage, read_write>` or generic storage buffer).
    Storage,
    /// Read-only storage buffer (`var<storage, read>`), used by precompiled SPIR-V metadata so
    /// [`crate::stream::HazardTracker`] treats the binding as [`crate::stream::BufferAccess::Read`].
    StorageReadOnly,
    /// Uniform buffer (`var<uniform>`).
    Uniform,
    /// Storage 2D image (`var tex: texture_storage_2d<..., write>`).
    StorageImage2D,
    /// Sampled 2D image (`var tex: texture_2d<f32>`).
    SampledImage2D,
    /// Sampled 3D image (`var tex: texture_3d<f32>`).
    SampledImage3D,
    /// Texture sampler (`var samp: sampler`).
    Sampler,
}

impl BindingType {
    /// Returns `true` if this binding type represents a buffer (`Storage`, `StorageReadOnly`, or `Uniform`).
    #[must_use]
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::Storage | Self::StorageReadOnly | Self::Uniform)
    }

    /// Returns `true` if this binding type is written to by default.
    #[must_use]
    pub const fn is_write_default(self) -> bool {
        matches!(self, Self::Storage | Self::StorageImage2D)
    }

    /// Normalizes [`Self::StorageReadOnly`] to [`Self::Storage`] for descriptor class comparisons.
    #[must_use]
    pub const fn canonical_descriptor_kind(self) -> Self {
        match self {
            Self::StorageReadOnly => Self::Storage,
            other => other,
        }
    }
}

/// How the bits of a scalar are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScalarKind {
    /// Signed integer, WGSL `i32`.
    Sint,
    /// Unsigned integer, WGSL `u32`.
    Uint,
    /// Floating point number, WGSL `f16`/`f32`/`f64`.
    Float,
}

/// A scalar type: how to interpret the bits, and how many bytes of them there are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Scalar {
    /// How the bits are interpreted.
    pub kind: ScalarKind,
    /// Size in bytes.
    pub width: usize,
}

impl Scalar {
    /// Creates a new scalar type descriptor.
    #[must_use]
    pub const fn new(kind: ScalarKind, width: usize) -> Self {
        Self { kind, width }
    }

    /// WGSL `f32`.
    pub const F32: Self = Self::new(ScalarKind::Float, 4);
    /// WGSL `i32`.
    pub const I32: Self = Self::new(ScalarKind::Sint, 4);
    /// WGSL `u32`.
    pub const U32: Self = Self::new(ScalarKind::Uint, 4);
    /// Byte / `u8`.
    pub const U8: Self = Self::new(ScalarKind::Uint, 1);
    /// 16-bit unsigned integer / raw `f16` bits (`u16`).
    pub const U16: Self = Self::new(ScalarKind::Uint, 2);
    /// WGSL `f16`.
    pub const F16: Self = Self::new(ScalarKind::Float, 2);

    /// The WGSL spelling of this scalar, for diagnostics.
    #[must_use]
    pub fn wgsl_name(self) -> String {
        let name = match (self.kind, self.width) {
            (ScalarKind::Uint, 1) => WGSL_U8,
            (ScalarKind::Uint, 2) => "u16",
            (ScalarKind::Sint, 4) => WGSL_I32,
            (ScalarKind::Uint, 4) => WGSL_U32,
            (ScalarKind::Float, 2) => WGSL_F16,
            (ScalarKind::Float, 4) => WGSL_F32,
            (ScalarKind::Float, 8) => WGSL_F64,
            (kind, width) => return format!("{kind:?}<{width} bytes>"),
        };
        name.to_owned()
    }
}

/// One field of a [`TypeLayout::Struct`].
#[derive(Debug, Clone, Copy)]
pub struct Member {
    /// Field name, used in diagnostics.
    pub name: &'static str,
    /// Byte offset from the start of the struct.
    pub offset: usize,
    /// Layout of the field itself.
    pub ty: &'static TypeLayout,
}

/// The byte-level shape of a type.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum TypeLayout {
    /// A single scalar value.
    Scalar(Scalar),
    /// An atomic scalar.
    Atomic(Scalar),
    /// A WGSL `vecN<T>` vector (2 to 4 components).
    Vector {
        /// Number of components (2, 3, or 4).
        components: u8,
        /// Underlying scalar type.
        scalar: Scalar,
    },
    /// A WGSL `matCxR<T>` matrix with column stride.
    Matrix {
        /// Number of columns.
        columns: u8,
        /// Number of rows.
        rows: u8,
        /// Underlying scalar type.
        scalar: Scalar,
        /// Byte stride between adjacent columns.
        column_stride: usize,
    },
    /// A homogeneous array sequence.
    Array {
        /// Element type layout descriptor.
        element: &'static Self,
        /// Array length, or `None` for runtime-sized arrays.
        len: Option<usize>,
        /// Byte stride between adjacent array elements.
        stride: usize,
    },
    /// A user-defined structure.
    Struct {
        /// Structure type name.
        name: &'static str,
        /// Structure member list.
        members: &'static [Member],
        /// Total structure byte size including tail padding.
        size: usize,
        /// Structure alignment requirement.
        align: usize,
    },
}

impl TypeLayout {
    /// Total size in bytes, or `None` for a runtime-sized array.
    #[must_use]
    pub fn size(&self) -> Option<usize> {
        match self {
            Self::Scalar(s) | Self::Atomic(s) => Some(s.width),
            Self::Vector {
                components: c,
                scalar: s,
            } => Some(usize::from(*c) * s.width),
            Self::Matrix {
                columns: c,
                column_stride: cs,
                ..
            } => Some(usize::from(*c) * cs),
            Self::Array { len, stride, .. } => len.map(|n| n * stride),
            Self::Struct { size, .. } => Some(*size),
        }
    }

    /// A short WGSL-flavoured description, for error messages.
    #[must_use]
    pub fn describe(&self) -> String {
        match *self {
            Self::Scalar(s) => s.wgsl_name(),
            Self::Atomic(s) => format!("{WGSL_ATOMIC}<{}>", s.wgsl_name()),
            Self::Vector { components, scalar } => {
                format!("{WGSL_VEC}{components}<{}>", scalar.wgsl_name())
            }
            Self::Matrix {
                columns,
                rows,
                scalar,
                ..
            } => {
                let name = scalar.wgsl_name();
                format!("{WGSL_MAT}{columns}x{rows}<{name}>")
            }
            Self::Array { element, len, .. } => match len {
                Some(n) => format!("{WGSL_ARRAY}<{}, {n}>", element.describe()),
                None => format!("{WGSL_ARRAY}<{}>", element.describe()),
            },
            Self::Struct { name, .. } => name.to_owned(),
        }
    }

    /// Spells out a struct's field offsets.
    #[must_use]
    pub fn describe_fields(&self) -> String {
        let Self::Struct {
            name,
            members,
            size,
            ..
        } = self
        else {
            return self.describe();
        };
        let fields: Vec<String> = members
            .iter()
            .map(|m| format!("{}: {} @{}", m.name, m.ty.describe(), m.offset))
            .collect();
        format!(
            "{name} {{ {} }} ({size} bytes)",
            fields.join(SEPARATOR_FIELDS)
        )
    }
}

/// A Rust type whose memory layout is known and can be checked against a shader.
///
/// Implementors promise that [`Self::LAYOUT`] describes the in-memory layout of `Self`
/// exactly. That promise is a *correctness* contract, not a soundness one: `LAYOUT` is
/// consumed only by binding validation and diagnostics, so a wrong layout surfaces as a
/// reported binding mismatch rather than undefined behaviour. Every byte-level
/// reinterpretation goes through the [`Pod`] supertrait, which carries the unsafe
/// contract.
///
/// Prefer `#[derive(ShaderType)]`, which takes every offset from `offset_of!` and the
/// size and alignment from `size_of`/`align_of`, so the description cannot disagree
/// with the type the compiler laid out.
pub trait ShaderType: Pod {
    /// The layout of this type.
    const LAYOUT: TypeLayout;
}

/// Derives [`ShaderType`] for a `#[repr(C)]` struct.
///
/// Every field offset comes from [`core::mem::offset_of!`], so the generated layout cannot
/// drift from the type it describes.
///
/// Re-exported here so that a single `use gpu_compute::layout::ShaderType;` brings both the
/// trait and its derive into scope.
pub use gpu_compute_derive::ShaderType;

macro_rules! impl_scalar {
    ($ty:ty, $scalar:expr) => {
        impl ShaderType for $ty {
            const LAYOUT: TypeLayout = TypeLayout::Scalar($scalar);
        }
    };
}

impl_scalar!(f32, Scalar::F32);
impl_scalar!(i32, Scalar::I32);
impl_scalar!(u32, Scalar::U32);
impl_scalar!(u16, Scalar::U16);
impl_scalar!(u8, Scalar::U8);

#[cfg(feature = "half")]
impl_scalar!(half::f16, Scalar::F16);

// `[T; N]` is N contiguous elements with stride equal to `size_of::<T>`.
impl<T: ShaderType, const N: usize> ShaderType for [T; N] {
    const LAYOUT: TypeLayout = TypeLayout::Array {
        element: &T::LAYOUT,
        len: Some(N),
        stride: size_of::<T>(),
    };
}

#[cfg(test)]
mod tests {
    use super::{Scalar, ScalarKind, ShaderType, TypeLayout};

    #[test]
    fn scalars_report_their_own_width() {
        assert_eq!(f32::LAYOUT.size(), Some(4));
        assert_eq!(u32::LAYOUT.size(), Some(4));
        assert_eq!(i32::LAYOUT.size(), Some(4));
    }

    #[test]
    fn scalars_describe_themselves_in_wgsl_spelling() {
        assert_eq!(f32::LAYOUT.describe(), "f32");
        assert_eq!(u32::LAYOUT.describe(), "u32");
        assert_eq!(i32::LAYOUT.describe(), "i32");
    }

    #[test]
    fn arrays_carry_length_and_stride() {
        let TypeLayout::Array { len, stride, .. } = <[f32; 4]>::LAYOUT else {
            panic!("an array type must produce an array layout");
        };
        assert_eq!(len, Some(4));
        assert_eq!(stride, 4);
        assert_eq!(<[f32; 4]>::LAYOUT.size(), Some(16));
    }

    #[test]
    fn nested_arrays_nest_their_layouts() {
        let TypeLayout::Array { element, len, .. } = <[[u32; 2]; 3]>::LAYOUT else {
            panic!("an array type must produce an array layout");
        };
        assert_eq!(len, Some(3));
        assert_eq!(element.size(), Some(8));
        assert_eq!(<[[u32; 2]; 3]>::LAYOUT.size(), Some(24));
    }

    #[test]
    fn arrays_describe_themselves_with_their_length() {
        assert_eq!(<[f32; 4]>::LAYOUT.describe(), "array<f32, 4>");
    }

    #[test]
    fn vectors_describe_themselves_in_wgsl_spelling() {
        let vec3 = TypeLayout::Vector {
            components: 3,
            scalar: Scalar::F32,
        };
        assert_eq!(vec3.describe(), "vec3<f32>");
        assert_eq!(vec3.size(), Some(12));
    }

    #[test]
    fn matrix_size_follows_column_stride_not_row_count() {
        let mat3x3 = TypeLayout::Matrix {
            columns: 3,
            rows: 3,
            scalar: Scalar::F32,
            column_stride: 16,
        };
        assert_eq!(mat3x3.size(), Some(48));
        assert_eq!(mat3x3.describe(), "mat3x3<f32>");
    }

    #[test]
    fn runtime_sized_arrays_have_no_size() {
        let runtime = TypeLayout::Array {
            element: &f32::LAYOUT,
            len: None,
            stride: 4,
        };
        assert_eq!(runtime.size(), None);
        assert_eq!(runtime.describe(), "array<f32>");
    }

    #[test]
    fn scalars_of_an_unspellable_width_still_name_themselves() {
        let odd = Scalar {
            kind: ScalarKind::Uint,
            width: 3,
        };
        assert_eq!(odd.wgsl_name(), "Uint<3 bytes>");
    }
}
