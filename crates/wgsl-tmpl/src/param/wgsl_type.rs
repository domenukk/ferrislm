//! WGSL/MSL/GLSL shader type identifiers (`WgslType`) and bitmask coverage sets (`WgslTypeSet`).

use core::{fmt, str::FromStr};

use super::UnknownToken;

/// A WGSL scalar, vector, or matrix type a [`super::TypeParam`] can be bound to.
///
/// This is the value side of a type parameter: `Scalar` declared as `enum(f32, f16)` is
/// bound to `WgslType::F16` (`alias Scalar = f16;`), `Pixel` declared as
/// `enum(vec4<f32>, vec4<f16>)` is bound to `WgslType::Vec4F32`, and `TileMat` declared
/// as `enum(mat4x4<f32>, mat4x4<f16>)` is bound to `WgslType::Mat4x4F16`.
///
/// `bf16` (`bfloat` in MSL, `bfloat16_t` in GLSL/`VK_KHR_shader_bfloat16`) is supported
/// for multi-dialect templates targeting Metal or Vulkan cooperative/bfloat16 pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WgslType {
    /// 32-bit IEEE-754 floating point (`f32`).
    F32,
    /// 16-bit IEEE-754 floating point (`f16`). Requires the `enable f16;` extension directive.
    F16,
    /// 16-bit brain floating point (`bf16` / MSL `bfloat` / GLSL `bfloat16_t`).
    Bf16,
    /// 32-bit signed integer (`i32`).
    I32,
    /// 32-bit unsigned integer (`u32`).
    U32,
    /// Boolean (`bool`).
    Bool,
    /// 2-element 32-bit float vector (`vec2<f32>`).
    Vec2F32,
    /// 3-element 32-bit float vector (`vec3<f32>`).
    Vec3F32,
    /// 4-element 32-bit float vector (`vec4<f32>`).
    Vec4F32,
    /// 2-element 16-bit float vector (`vec2<f16>`). Requires `enable f16;`.
    Vec2F16,
    /// 3-element 16-bit float vector (`vec3<f16>`). Requires `enable f16;`.
    Vec3F16,
    /// 4-element 16-bit float vector (`vec4<f16>`). Requires `enable f16;`.
    Vec4F16,
    /// 2-element bfloat16 vector (`vec2<bf16>` / MSL `bfloat2`).
    Vec2Bf16,
    /// 3-element bfloat16 vector (`vec3<bf16>` / MSL `bfloat3`).
    Vec3Bf16,
    /// 4-element bfloat16 vector (`vec4<bf16>` / MSL `bfloat4`).
    Vec4Bf16,
    /// 2-element 32-bit signed integer vector (`vec2<i32>`).
    Vec2I32,
    /// 3-element 32-bit signed integer vector (`vec3<i32>`).
    Vec3I32,
    /// 4-element 32-bit signed integer vector (`vec4<i32>`).
    Vec4I32,
    /// 2-element 32-bit unsigned integer vector (`vec2<u32>`).
    Vec2U32,
    /// 3-element 32-bit unsigned integer vector (`vec3<u32>`).
    Vec3U32,
    /// 4-element 32-bit unsigned integer vector (`vec4<u32>`).
    Vec4U32,
    /// 2×2 32-bit float matrix (`mat2x2<f32>`).
    Mat2x2F32,
    /// 2×3 32-bit float matrix (`mat2x3<f32>`).
    Mat2x3F32,
    /// 2×4 32-bit float matrix (`mat2x4<f32>`).
    Mat2x4F32,
    /// 3×2 32-bit float matrix (`mat3x2<f32>`).
    Mat3x2F32,
    /// 3×3 32-bit float matrix (`mat3x3<f32>`).
    Mat3x3F32,
    /// 3×4 32-bit float matrix (`mat3x4<f32>`).
    Mat3x4F32,
    /// 4×2 32-bit float matrix (`mat4x2<f32>`).
    Mat4x2F32,
    /// 4×3 32-bit float matrix (`mat4x3<f32>`).
    Mat4x3F32,
    /// 4×4 32-bit float matrix (`mat4x4<f32>`).
    Mat4x4F32,
    /// 2×2 16-bit float matrix (`mat2x2<f16>`). Requires `enable f16;`.
    Mat2x2F16,
    /// 2×3 16-bit float matrix (`mat2x3<f16>`). Requires `enable f16;`.
    Mat2x3F16,
    /// 2×4 16-bit float matrix (`mat2x4<f16>`). Requires `enable f16;`.
    Mat2x4F16,
    /// 3×2 16-bit float matrix (`mat3x2<f16>`). Requires `enable f16;`.
    Mat3x2F16,
    /// 3×3 16-bit float matrix (`mat3x3<f16>`). Requires `enable f16;`.
    Mat3x3F16,
    /// 3×4 16-bit float matrix (`mat3x4<f16>`). Requires `enable f16;`.
    Mat3x4F16,
    /// 4×2 16-bit float matrix (`mat4x2<f16>`). Requires `enable f16;`.
    Mat4x2F16,
    /// 4×3 16-bit float matrix (`mat4x3<f16>`). Requires `enable f16;`.
    Mat4x3F16,
    /// 4×4 16-bit float matrix (`mat4x4<f16>`). Requires `enable f16;`.
    Mat4x4F16,
}

impl WgslType {
    /// Every WGSL type a [`super::TypeParam`] domain can be drawn from.
    ///
    /// Written out rather than counted, so adding a variant is a compile error here and
    /// not a silently wrong answer wherever exhaustiveness of a domain is asked about.
    pub const ALL: &'static [Self] = &[
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::I32,
        Self::U32,
        Self::Bool,
        Self::Vec2F32,
        Self::Vec3F32,
        Self::Vec4F32,
        Self::Vec2F16,
        Self::Vec3F16,
        Self::Vec4F16,
        Self::Vec2Bf16,
        Self::Vec3Bf16,
        Self::Vec4Bf16,
        Self::Vec2I32,
        Self::Vec3I32,
        Self::Vec4I32,
        Self::Vec2U32,
        Self::Vec3U32,
        Self::Vec4U32,
        Self::Mat2x2F32,
        Self::Mat2x3F32,
        Self::Mat2x4F32,
        Self::Mat3x2F32,
        Self::Mat3x3F32,
        Self::Mat3x4F32,
        Self::Mat4x2F32,
        Self::Mat4x3F32,
        Self::Mat4x4F32,
        Self::Mat2x2F16,
        Self::Mat2x3F16,
        Self::Mat2x4F16,
        Self::Mat3x2F16,
        Self::Mat3x3F16,
        Self::Mat3x4F16,
        Self::Mat4x2F16,
        Self::Mat4x3F16,
        Self::Mat4x4F16,
    ];

    /// Returns the canonical WGSL spelling of the type.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::Bool => "bool",
            Self::Vec2F32 => "vec2<f32>",
            Self::Vec3F32 => "vec3<f32>",
            Self::Vec4F32 => "vec4<f32>",
            Self::Vec2F16 => "vec2<f16>",
            Self::Vec3F16 => "vec3<f16>",
            Self::Vec4F16 => "vec4<f16>",
            Self::Vec2Bf16 => "vec2<bf16>",
            Self::Vec3Bf16 => "vec3<bf16>",
            Self::Vec4Bf16 => "vec4<bf16>",
            Self::Vec2I32 => "vec2<i32>",
            Self::Vec3I32 => "vec3<i32>",
            Self::Vec4I32 => "vec4<i32>",
            Self::Vec2U32 => "vec2<u32>",
            Self::Vec3U32 => "vec3<u32>",
            Self::Vec4U32 => "vec4<u32>",
            Self::Mat2x2F32 => "mat2x2<f32>",
            Self::Mat2x3F32 => "mat2x3<f32>",
            Self::Mat2x4F32 => "mat2x4<f32>",
            Self::Mat3x2F32 => "mat3x2<f32>",
            Self::Mat3x3F32 => "mat3x3<f32>",
            Self::Mat3x4F32 => "mat3x4<f32>",
            Self::Mat4x2F32 => "mat4x2<f32>",
            Self::Mat4x3F32 => "mat4x3<f32>",
            Self::Mat4x4F32 => "mat4x4<f32>",
            Self::Mat2x2F16 => "mat2x2<f16>",
            Self::Mat2x3F16 => "mat2x3<f16>",
            Self::Mat2x4F16 => "mat2x4<f16>",
            Self::Mat3x2F16 => "mat3x2<f16>",
            Self::Mat3x3F16 => "mat3x3<f16>",
            Self::Mat3x4F16 => "mat3x4<f16>",
            Self::Mat4x2F16 => "mat4x2<f16>",
            Self::Mat4x3F16 => "mat4x3<f16>",
            Self::Mat4x4F16 => "mat4x4<f16>",
        }
    }

    /// Returns the Metal Shading Language (MSL) spelling of the type.
    #[must_use]
    pub const fn as_msl_str(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::I32 => "int",
            Self::U32 => "uint",
            Self::Bool => "bool",
            Self::Vec2F32 => "float2",
            Self::Vec3F32 => "float3",
            Self::Vec4F32 => "float4",
            Self::Vec2F16 => "half2",
            Self::Vec3F16 => "half3",
            Self::Vec4F16 => "half4",
            Self::Vec2Bf16 => "bfloat2",
            Self::Vec3Bf16 => "bfloat3",
            Self::Vec4Bf16 => "bfloat4",
            Self::Vec2I32 => "int2",
            Self::Vec3I32 => "int3",
            Self::Vec4I32 => "int4",
            Self::Vec2U32 => "uint2",
            Self::Vec3U32 => "uint3",
            Self::Vec4U32 => "uint4",
            Self::Mat2x2F32 => "float2x2",
            Self::Mat2x3F32 => "float2x3",
            Self::Mat2x4F32 => "float2x4",
            Self::Mat3x2F32 => "float3x2",
            Self::Mat3x3F32 => "float3x3",
            Self::Mat3x4F32 => "float3x4",
            Self::Mat4x2F32 => "float4x2",
            Self::Mat4x3F32 => "float4x3",
            Self::Mat4x4F32 => "float4x4",
            Self::Mat2x2F16 => "half2x2",
            Self::Mat2x3F16 => "half2x3",
            Self::Mat2x4F16 => "half2x4",
            Self::Mat3x2F16 => "half3x2",
            Self::Mat3x3F16 => "half3x3",
            Self::Mat3x4F16 => "half3x4",
            Self::Mat4x2F16 => "half4x2",
            Self::Mat4x3F16 => "half4x3",
            Self::Mat4x4F16 => "half4x4",
        }
    }

    /// Returns the GLSL 460 (`VK_KHR_cooperative_matrix` / `GL_EXT_shader_explicit_arithmetic_types`)
    /// spelling of the type.
    #[must_use]
    pub const fn as_glsl_str(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "float16_t",
            Self::Bf16 => "bfloat16_t",
            Self::I32 => "int",
            Self::U32 => "uint",
            Self::Bool => "bool",
            Self::Vec2F32 => "vec2",
            Self::Vec3F32 => "vec3",
            Self::Vec4F32 => "vec4",
            Self::Vec2F16 => "f16vec2",
            Self::Vec3F16 => "f16vec3",
            Self::Vec4F16 => "f16vec4",
            Self::Vec2Bf16 => "bf16vec2",
            Self::Vec3Bf16 => "bf16vec3",
            Self::Vec4Bf16 => "bf16vec4",
            Self::Vec2I32 => "ivec2",
            Self::Vec3I32 => "ivec3",
            Self::Vec4I32 => "ivec4",
            Self::Vec2U32 => "uvec2",
            Self::Vec3U32 => "uvec3",
            Self::Vec4U32 => "uvec4",
            Self::Mat2x2F32 => "mat2x2",
            Self::Mat2x3F32 => "mat2x3",
            Self::Mat2x4F32 => "mat2x4",
            Self::Mat3x2F32 => "mat3x2",
            Self::Mat3x3F32 => "mat3x3",
            Self::Mat3x4F32 => "mat3x4",
            Self::Mat4x2F32 => "mat4x2",
            Self::Mat4x3F32 => "mat4x3",
            Self::Mat4x4F32 => "mat4x4",
            Self::Mat2x2F16 => "f16mat2x2",
            Self::Mat2x3F16 => "f16mat2x3",
            Self::Mat2x4F16 => "f16mat2x4",
            Self::Mat3x2F16 => "f16mat3x2",
            Self::Mat3x3F16 => "f16mat3x3",
            Self::Mat3x4F16 => "f16mat3x4",
            Self::Mat4x2F16 => "f16mat4x2",
            Self::Mat4x3F16 => "f16mat4x3",
            Self::Mat4x4F16 => "f16mat4x4",
        }
    }

    /// Returns `true` if a WGSL module using this type must declare `enable f16;`.
    #[must_use]
    pub const fn requires_f16_enable(self) -> bool {
        matches!(
            self,
            Self::F16
                | Self::Vec2F16
                | Self::Vec3F16
                | Self::Vec4F16
                | Self::Mat2x2F16
                | Self::Mat2x3F16
                | Self::Mat2x4F16
                | Self::Mat3x2F16
                | Self::Mat3x3F16
                | Self::Mat3x4F16
                | Self::Mat4x2F16
                | Self::Mat4x3F16
                | Self::Mat4x4F16
        )
    }

    /// Returns the Rust enum variant identifier corresponding to this type in generated code.
    #[must_use]
    pub const fn rust_variant_ident(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "Bf16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::Bool => "Bool",
            Self::Vec2F32 => "Vec2F32",
            Self::Vec3F32 => "Vec3F32",
            Self::Vec4F32 => "Vec4F32",
            Self::Vec2F16 => "Vec2F16",
            Self::Vec3F16 => "Vec3F16",
            Self::Vec4F16 => "Vec4F16",
            Self::Vec2Bf16 => "Vec2Bf16",
            Self::Vec3Bf16 => "Vec3Bf16",
            Self::Vec4Bf16 => "Vec4Bf16",
            Self::Vec2I32 => "Vec2I32",
            Self::Vec3I32 => "Vec3I32",
            Self::Vec4I32 => "Vec4I32",
            Self::Vec2U32 => "Vec2U32",
            Self::Vec3U32 => "Vec3U32",
            Self::Vec4U32 => "Vec4U32",
            Self::Mat2x2F32 => "Mat2x2F32",
            Self::Mat2x3F32 => "Mat2x3F32",
            Self::Mat2x4F32 => "Mat2x4F32",
            Self::Mat3x2F32 => "Mat3x2F32",
            Self::Mat3x3F32 => "Mat3x3F32",
            Self::Mat3x4F32 => "Mat3x4F32",
            Self::Mat4x2F32 => "Mat4x2F32",
            Self::Mat4x3F32 => "Mat4x3F32",
            Self::Mat4x4F32 => "Mat4x4F32",
            Self::Mat2x2F16 => "Mat2x2F16",
            Self::Mat2x3F16 => "Mat2x3F16",
            Self::Mat2x4F16 => "Mat2x4F16",
            Self::Mat3x2F16 => "Mat3x2F16",
            Self::Mat3x3F16 => "Mat3x3F16",
            Self::Mat3x4F16 => "Mat3x4F16",
            Self::Mat4x2F16 => "Mat4x2F16",
            Self::Mat4x3F16 => "Mat4x3F16",
            Self::Mat4x4F16 => "Mat4x4F16",
        }
    }

    /// The bit that stands for this type in a [`WgslTypeSet`].
    pub(crate) const fn bit(self) -> u64 {
        match self {
            Self::F32 => 1 << 0,
            Self::F16 => 1 << 1,
            Self::Bf16 => 1 << 2,
            Self::I32 => 1 << 3,
            Self::U32 => 1 << 4,
            Self::Bool => 1 << 5,
            Self::Vec2F32 => 1 << 6,
            Self::Vec3F32 => 1 << 7,
            Self::Vec4F32 => 1 << 8,
            Self::Vec2F16 => 1 << 9,
            Self::Vec3F16 => 1 << 10,
            Self::Vec4F16 => 1 << 11,
            Self::Vec2Bf16 => 1 << 12,
            Self::Vec3Bf16 => 1 << 13,
            Self::Vec4Bf16 => 1 << 14,
            Self::Vec2I32 => 1 << 15,
            Self::Vec3I32 => 1 << 16,
            Self::Vec4I32 => 1 << 17,
            Self::Vec2U32 => 1 << 18,
            Self::Vec3U32 => 1 << 19,
            Self::Vec4U32 => 1 << 20,
            Self::Mat2x2F32 => 1 << 21,
            Self::Mat2x3F32 => 1 << 22,
            Self::Mat2x4F32 => 1 << 23,
            Self::Mat3x2F32 => 1 << 24,
            Self::Mat3x3F32 => 1 << 25,
            Self::Mat3x4F32 => 1 << 26,
            Self::Mat4x2F32 => 1 << 27,
            Self::Mat4x3F32 => 1 << 28,
            Self::Mat4x4F32 => 1 << 29,
            Self::Mat2x2F16 => 1 << 30,
            Self::Mat2x3F16 => 1 << 31,
            Self::Mat2x4F16 => 1 << 32,
            Self::Mat3x2F16 => 1 << 33,
            Self::Mat3x3F16 => 1 << 34,
            Self::Mat3x4F16 => 1 << 35,
            Self::Mat4x2F16 => 1 << 36,
            Self::Mat4x3F16 => 1 << 37,
            Self::Mat4x4F16 => 1 << 38,
        }
    }
}

/// A set of [`WgslType`]s, small enough to be a 64-bit bitmask.
///
/// Tracks which variants the `//!case` arms of a `//!match` have covered without
/// allocating per arm.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WgslTypeSet(u64);

impl WgslTypeSet {
    /// Adds `ty` to the set.
    pub const fn insert(&mut self, ty: WgslType) {
        self.0 |= ty.bit();
    }

    /// Returns `true` if `ty` is in the set.
    #[must_use]
    pub const fn contains(self, ty: WgslType) -> bool {
        self.0 & ty.bit() != 0
    }

    /// Returns `true` if every type in `domain` is in the set.
    #[must_use]
    pub fn covers(self, domain: &[WgslType]) -> bool {
        domain.iter().all(|&ty| self.contains(ty))
    }

    /// Returns the types in `domain` that are not in the set, in domain order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn missing_from(self, domain: &[WgslType]) -> impl Iterator<Item = WgslType> {
        domain.iter().copied().filter(move |&ty| !self.contains(ty))
    }
}

impl fmt::Display for WgslType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl WgslType {
    /// Parses a canonical WGSL/MSL/GLSL type token without allocating on miss.
    #[must_use]
    pub(crate) fn parse_opt(s: &str) -> Option<Self> {
        match s.trim() {
            "f32" => Some(Self::F32),
            "f16" => Some(Self::F16),
            "bf16" | "bfloat" => Some(Self::Bf16),
            "i32" => Some(Self::I32),
            "u32" => Some(Self::U32),
            "bool" => Some(Self::Bool),
            "vec2<f32>" => Some(Self::Vec2F32),
            "vec3<f32>" => Some(Self::Vec3F32),
            "vec4<f32>" => Some(Self::Vec4F32),
            "vec2<f16>" => Some(Self::Vec2F16),
            "vec3<f16>" => Some(Self::Vec3F16),
            "vec4<f16>" => Some(Self::Vec4F16),
            "vec2<bf16>" | "vec2<bfloat>" => Some(Self::Vec2Bf16),
            "vec3<bf16>" | "vec3<bfloat>" => Some(Self::Vec3Bf16),
            "vec4<bf16>" | "vec4<bfloat>" => Some(Self::Vec4Bf16),
            "vec2<i32>" => Some(Self::Vec2I32),
            "vec3<i32>" => Some(Self::Vec3I32),
            "vec4<i32>" => Some(Self::Vec4I32),
            "vec2<u32>" => Some(Self::Vec2U32),
            "vec3<u32>" => Some(Self::Vec3U32),
            "vec4<u32>" => Some(Self::Vec4U32),
            "mat2x2<f32>" => Some(Self::Mat2x2F32),
            "mat2x3<f32>" => Some(Self::Mat2x3F32),
            "mat2x4<f32>" => Some(Self::Mat2x4F32),
            "mat3x2<f32>" => Some(Self::Mat3x2F32),
            "mat3x3<f32>" => Some(Self::Mat3x3F32),
            "mat3x4<f32>" => Some(Self::Mat3x4F32),
            "mat4x2<f32>" => Some(Self::Mat4x2F32),
            "mat4x3<f32>" => Some(Self::Mat4x3F32),
            "mat4x4<f32>" => Some(Self::Mat4x4F32),
            "mat2x2<f16>" => Some(Self::Mat2x2F16),
            "mat2x3<f16>" => Some(Self::Mat2x3F16),
            "mat2x4<f16>" => Some(Self::Mat2x4F16),
            "mat3x2<f16>" => Some(Self::Mat3x2F16),
            "mat3x3<f16>" => Some(Self::Mat3x3F16),
            "mat3x4<f16>" => Some(Self::Mat3x4F16),
            "mat4x2<f16>" => Some(Self::Mat4x2F16),
            "mat4x3<f16>" => Some(Self::Mat4x3F16),
            "mat4x4<f16>" => Some(Self::Mat4x4F16),
            _ => None,
        }
    }
}

impl FromStr for WgslType {
    type Err = UnknownToken;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_opt(s).ok_or_else(|| UnknownToken {
            token: s.trim().to_owned(),
        })
    }
}
