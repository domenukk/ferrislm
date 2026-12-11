//! Strongly-typed shader hardware capability flags, explicit fallback selection,
//! and multi-tier fallback verification helpers.
//!
//! Shaders often pair hardware-accelerated fast paths (`f16`, `subgroups`, `subgroup_matrix`,
//! `packed_4x8_integer_dot_product`, Vulkan `push_constants`) with portable baseline paths
//! (`f32`, workgroup shared memory, WebGPU uniform buffers). This module provides:
//!
//! 1. [`ShaderFeature`] and [`DeviceFeatures`] — a zero-allocation `const`-constructible
//!    capability bitset with built-in hardware downgrade presets ([`DeviceFeatures::STANDARD_WGSL_TIERS`],
//!    [`DeviceFeatures::STANDARD_WESL_TIERS`]).
//! 2. [`detect_required_features`] — static extraction of every feature an expanded WGSL,
//!    WESL, MSL, or GLSL module requires under a given [`TargetDialect`].
//! 3. [`select_best_from_table`] and [`select_and_expand`] — explicit, observable fallback
//!    selection that records every skipped fast path and its exact missing [`DeviceFeatures`],
//!    failing loudly with [`ErrorKind::NoSupportedFallback`] if no variant fits.
//! 4. [`verify_fallback_tiers`] and [`wesl_feature_matrix`] — deterministic test harnesses that
//!    sweep hardware capability ladders and WESL `@if`/`@elif`/`@else` feature combinations to
//!    verify that no fallback leaks an unsupported extension or intrinsic.

use core::fmt;

use crate::{
    dialect::{
        ExpandedShader, TargetDialect, has_glsl_push_constant, has_msl_push_constant_buffer,
        has_wgsl_push_constants,
    },
    error::{Error, ErrorKind, Result},
    names::{is_identifier_char, is_identifier_start},
    param::{WgslExtension, WgslLanguageExtension},
    synth::scan_directives_for_dialect,
};

/// Maximum number of WESL `@if` feature flags expanded exhaustively (`2^8 = 256` combinations)
/// by [`wesl_feature_matrix`] before switching to a bounded deterministic covering matrix.
pub const MAX_EXHAUSTIVE_WESL_FEATURES: usize = 8;

/// Separator joining feature names when formatting [`DeviceFeatures`].
const FEATURE_LIST_SEP: &str = ", ";

/// Label rendered by [`DeviceFeatures::fmt`] when zero optional features are required.
const PORTABLE_BASELINE_LABEL: &str = "none (portable baseline)";

/// One optional GPU shader capability required by an expanded shader variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderFeature {
    /// 16-bit IEEE-754 floating point (`enable f16;` in WGSL/WESL, `half` in MSL, `float16_t` in GLSL).
    F16,
    /// 16-bit brain floating point (`bfloat` in MSL, `bfloat16_t` in GLSL).
    Bf16,
    /// Subgroup/wave/simdgroup built-ins and intrinsics (`enable subgroups;` in WGSL/WESL).
    Subgroups,
    /// Cooperative / subgroup / simdgroup matrix multiply-accumulate intrinsics.
    SubgroupMatrix,
    /// `requires packed_4x8_integer_dot_product;` (`dot4I8Packed`, `dot4U8Packed`, `pack4x*`, `unpack4x*`).
    Packed4x8IntegerDotProduct,
    /// `requires unrestricted_pointer_parameters;` (`ptr<storage|uniform|workgroup, ...>` params).
    UnrestrictedPointerParameters,
    /// `requires pointer_composite_access;` (direct `p[i]` / `p.field` on pointers).
    PointerCompositeAccess,
    /// Native push-constant / immediate block (`var<immediate>` in Vulkan, `layout(push_constant)` in GLSL,
    /// `constant T& [[buffer(N)]]` in MSL).
    ///
    /// Lowering to [`TargetDialect::WebGpu`] or [`TargetDialect::Wesl`] converts
    /// `var<push_constant>` into a standard `@group(G) @binding(B) var<uniform>`, so those
    /// dialects do not require `PushConstants`.
    PushConstants,
    /// W3C WGSL `enable dual_source_blending;`.
    DualSourceBlending,
    /// W3C WGSL `enable clip_distances;`.
    ClipDistances,
    /// W3C WGSL `requires readonly_and_readwrite_storage_textures;` (`textureBarrier()` and
    /// `read` / `read_write` storage textures).
    ReadWriteStorageTextures,
    /// Bindless resource arrays (`binding_array<...>`).
    BindingArray,
    /// 64-bit integer scalars or atomics (`i64`, `u64`, `atomic<i64>`, `atomic<u64>`, `int64_t`, `uint64_t`).
    ShaderInt64,
    /// 64-bit IEEE-754 floating point (`f64`, `float64_t`, `double`).
    ShaderFloat64,
    /// Any additional vendor-specific, experimental, or unrecognized `enable <ext>;` directive,
    /// preventing non-baseline shaders from ever masquerading as [`DeviceFeatures::WEBGPU_BASELINE`].
    VendorExtension,
}

impl ShaderFeature {
    /// Every [`ShaderFeature`] variant in canonical bit order.
    pub const ALL: [Self; 15] = [
        Self::F16,
        Self::Bf16,
        Self::Subgroups,
        Self::SubgroupMatrix,
        Self::Packed4x8IntegerDotProduct,
        Self::UnrestrictedPointerParameters,
        Self::PointerCompositeAccess,
        Self::PushConstants,
        Self::DualSourceBlending,
        Self::ClipDistances,
        Self::ReadWriteStorageTextures,
        Self::BindingArray,
        Self::ShaderInt64,
        Self::ShaderFloat64,
        Self::VendorExtension,
    ];

    /// Unique single-bit mask representing this capability inside [`DeviceFeatures`].
    #[must_use]
    pub const fn mask(self) -> u32 {
        match self {
            Self::F16 => 1 << 0,
            Self::Bf16 => 1 << 1,
            Self::Subgroups => 1 << 2,
            Self::SubgroupMatrix => 1 << 3,
            Self::Packed4x8IntegerDotProduct => 1 << 4,
            Self::UnrestrictedPointerParameters => 1 << 5,
            Self::PointerCompositeAccess => 1 << 6,
            Self::PushConstants => 1 << 7,
            Self::DualSourceBlending => 1 << 8,
            Self::ClipDistances => 1 << 9,
            Self::ReadWriteStorageTextures => 1 << 10,
            Self::BindingArray => 1 << 11,
            Self::ShaderInt64 => 1 << 12,
            Self::ShaderFloat64 => 1 << 13,
            Self::VendorExtension => 1 << 14,
        }
    }

    /// Canonical identifier for diagnostics and capability tables.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Subgroups => "subgroups",
            Self::SubgroupMatrix => "chromium_experimental_subgroup_matrix",
            Self::Packed4x8IntegerDotProduct => "packed_4x8_integer_dot_product",
            Self::UnrestrictedPointerParameters => "unrestricted_pointer_parameters",
            Self::PointerCompositeAccess => "pointer_composite_access",
            Self::PushConstants => "push_constants",
            Self::DualSourceBlending => "dual_source_blending",
            Self::ClipDistances => "clip_distances",
            Self::ReadWriteStorageTextures => "readonly_and_readwrite_storage_textures",
            Self::BindingArray => "binding_array",
            Self::ShaderInt64 => "shader_int64",
            Self::ShaderFloat64 => "shader_float64",
            Self::VendorExtension => "vendor_extension",
        }
    }

    /// Maps a [`WgslExtension`] to its corresponding [`ShaderFeature`].
    #[must_use]
    pub const fn from_extension(ext: WgslExtension) -> Self {
        match ext {
            WgslExtension::F16 => Self::F16,
            WgslExtension::Subgroups => Self::Subgroups,
            WgslExtension::SubgroupMatrix => Self::SubgroupMatrix,
        }
    }

    /// Maps a [`WgslLanguageExtension`] to its corresponding [`ShaderFeature`].
    #[must_use]
    pub const fn from_language_extension(ext: WgslLanguageExtension) -> Self {
        match ext {
            WgslLanguageExtension::Packed4x8IntegerDotProduct => Self::Packed4x8IntegerDotProduct,
            WgslLanguageExtension::UnrestrictedPointerParameters => {
                Self::UnrestrictedPointerParameters
            }
            WgslLanguageExtension::PointerCompositeAccess => Self::PointerCompositeAccess,
        }
    }
}

impl From<WgslExtension> for ShaderFeature {
    fn from(ext: WgslExtension) -> Self {
        Self::from_extension(ext)
    }
}

impl From<WgslLanguageExtension> for ShaderFeature {
    fn from(ext: WgslLanguageExtension) -> Self {
        Self::from_language_extension(ext)
    }
}

impl fmt::Display for ShaderFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Mask of all defined [`ShaderFeature`] bits.
const ALL_FEATURE_BITS: u32 = ShaderFeature::F16.mask()
    | ShaderFeature::Bf16.mask()
    | ShaderFeature::Subgroups.mask()
    | ShaderFeature::SubgroupMatrix.mask()
    | ShaderFeature::Packed4x8IntegerDotProduct.mask()
    | ShaderFeature::UnrestrictedPointerParameters.mask()
    | ShaderFeature::PointerCompositeAccess.mask()
    | ShaderFeature::PushConstants.mask()
    | ShaderFeature::DualSourceBlending.mask()
    | ShaderFeature::ClipDistances.mask()
    | ShaderFeature::ReadWriteStorageTextures.mask()
    | ShaderFeature::BindingArray.mask()
    | ShaderFeature::ShaderInt64.mask()
    | ShaderFeature::ShaderFloat64.mask()
    | ShaderFeature::VendorExtension.mask();

/// Named target-device profile pairing a [`TargetDialect`] with an available [`DeviceFeatures`] set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeatureTier {
    /// Short stable label for logs and test failure reports (e.g. `"webgpu_baseline"`).
    pub name: &'static str,
    /// Backend dialect compiled on this tier.
    pub dialect: TargetDialect,
    /// Capabilities available on the simulated or physical device.
    pub available: DeviceFeatures,
}

impl FeatureTier {
    /// Constructs a named [`FeatureTier`].
    #[must_use]
    pub const fn new(
        name: &'static str,
        dialect: TargetDialect,
        available: DeviceFeatures,
    ) -> Self {
        Self {
            name,
            dialect,
            available,
        }
    }
}

/// Compact `const`-constructible bitset of [`ShaderFeature`] flags representing either
/// what a shader variant requires or what a runtime GPU device supports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceFeatures(u32);

impl DeviceFeatures {
    /// Strict portable W3C WebGPU baseline: zero optional extensions or push constants.
    pub const WEBGPU_BASELINE: Self = Self(0);

    /// WebGPU with `shader-f16` (`enable f16;`) only.
    pub const WEBGPU_F16: Self = Self::WEBGPU_BASELINE.with(ShaderFeature::F16);

    /// WebGPU with `shader-f16` and `subgroups`.
    pub const WEBGPU_SUBGROUPS: Self = Self::WEBGPU_F16.with(ShaderFeature::Subgroups);

    /// Modern desktop/mobile WebGPU: `f16`, `subgroups`, pointer language extensions, and packed 4×8 dot.
    pub const WEBGPU_MODERN: Self = Self::WEBGPU_SUBGROUPS
        .with(ShaderFeature::Packed4x8IntegerDotProduct)
        .with(ShaderFeature::UnrestrictedPointerParameters)
        .with(ShaderFeature::PointerCompositeAccess);

    /// Portable Vulkan baseline (push constants + pointer language extensions, without `f16` or `subgroups`).
    pub const VULKAN_PORTABLE: Self = Self::WEBGPU_BASELINE
        .with(ShaderFeature::PushConstants)
        .with(ShaderFeature::UnrestrictedPointerParameters)
        .with(ShaderFeature::PointerCompositeAccess);

    /// Standard Vulkan 1.3 compute device (`push_constants`, `f16`, `subgroups`, packed dot, pointer exts).
    pub const VULKAN_COMPUTE: Self = Self::WEBGPU_MODERN.with(ShaderFeature::PushConstants);

    /// Apple Silicon Metal 3.1 capability set (`push_constants`, `f16`, `bf16`, `subgroups`, `subgroup_matrix`).
    pub const METAL_APPLE_SILICON: Self = Self::WEBGPU_BASELINE
        .with(ShaderFeature::PushConstants)
        .with(ShaderFeature::F16)
        .with(ShaderFeature::Bf16)
        .with(ShaderFeature::Subgroups)
        .with(ShaderFeature::SubgroupMatrix);

    /// Every supported [`ShaderFeature`] enabled.
    pub const ALL: Self = Self(ALL_FEATURE_BITS);

    /// Standard 6-step WGSL hardware downgrade ladder from full Vulkan down to strict WebGPU baseline.
    pub const STANDARD_WGSL_TIERS: &'static [FeatureTier] = &[
        FeatureTier::new("vulkan_all", TargetDialect::Vulkan, Self::ALL),
        FeatureTier::new(
            "vulkan_compute",
            TargetDialect::Vulkan,
            Self::VULKAN_COMPUTE,
        ),
        FeatureTier::new(
            "vulkan_portable",
            TargetDialect::Vulkan,
            Self::VULKAN_PORTABLE,
        ),
        FeatureTier::new("webgpu_modern", TargetDialect::WebGpu, Self::WEBGPU_MODERN),
        FeatureTier::new("webgpu_f16", TargetDialect::WebGpu, Self::WEBGPU_F16),
        FeatureTier::new(
            "webgpu_baseline",
            TargetDialect::WebGpu,
            Self::WEBGPU_BASELINE,
        ),
    ];

    /// Standard 4-step WESL hardware downgrade ladder down to strict WebGPU baseline.
    pub const STANDARD_WESL_TIERS: &'static [FeatureTier] = &[
        FeatureTier::new("wesl_modern", TargetDialect::Wesl, Self::WEBGPU_MODERN),
        FeatureTier::new(
            "wesl_subgroups",
            TargetDialect::Wesl,
            Self::WEBGPU_SUBGROUPS,
        ),
        FeatureTier::new("wesl_f16", TargetDialect::Wesl, Self::WEBGPU_F16),
        FeatureTier::new("wesl_baseline", TargetDialect::Wesl, Self::WEBGPU_BASELINE),
    ];

    /// Empty feature set (alias of [`Self::WEBGPU_BASELINE`]).
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Reconstructs a [`DeviceFeatures`] set from raw bits, masking off undefined bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & ALL_FEATURE_BITS)
    }

    /// Returns the raw bit representation of this set.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no optional features are present (portable baseline).
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the number of enabled [`ShaderFeature`] flags in this set.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Returns a copy with `feature` enabled.
    #[must_use]
    pub const fn with(self, feature: ShaderFeature) -> Self {
        Self(self.0 | feature.mask())
    }

    /// Returns a copy with `feature` cleared.
    #[must_use]
    pub const fn without(self, feature: ShaderFeature) -> Self {
        Self(self.0 & !feature.mask())
    }

    /// Enables or leaves cleared `feature` according to runtime capability boolean `enabled`.
    #[must_use]
    pub const fn with_if(self, feature: ShaderFeature, enabled: bool) -> Self {
        if enabled { self.with(feature) } else { self }
    }

    /// Bitwise union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection of `self` and `other`.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `true` if `feature` is present in `self`.
    #[must_use]
    pub const fn contains(self, feature: ShaderFeature) -> bool {
        (self.0 & feature.mask()) != 0
    }

    /// Returns `true` when a device with capabilities `self` satisfies every feature in `required`.
    #[must_use]
    pub const fn supports(self, required: Self) -> bool {
        (required.0 & !self.0) == 0
    }

    /// Returns the subset of features in `self` that are absent from `available`.
    #[must_use]
    pub const fn missing_from(self, available: Self) -> Self {
        Self(self.0 & !available.0)
    }

    /// Returns [`TargetDialect::Vulkan`] when `self` supports [`ShaderFeature::PushConstants`],
    /// and [`TargetDialect::WebGpu`] otherwise.
    #[must_use]
    pub const fn recommended_wgsl_dialect(self) -> TargetDialect {
        if self.contains(ShaderFeature::PushConstants) {
            TargetDialect::Vulkan
        } else {
            TargetDialect::WebGpu
        }
    }

    /// Iterates every [`ShaderFeature`] present in `self` in canonical order.
    pub fn iter(self) -> impl Iterator<Item = ShaderFeature> {
        ShaderFeature::ALL
            .into_iter()
            .filter(move |&feat| self.contains(feat))
    }
}

impl fmt::Display for DeviceFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str(PORTABLE_BASELINE_LABEL);
        }
        let mut first = true;
        for feat in self.iter() {
            if !first {
                f.write_str(FEATURE_LIST_SEP)?;
            }
            f.write_str(feat.as_str())?;
            first = false;
        }
        Ok(())
    }
}

/// Inspects an expanded shader and returns the exact [`DeviceFeatures`] required to compile and
/// execute it under `dialect`.
///
/// For WESL shaders containing `@if(...)`-gated extensions, only **unconditional** module
/// requirements are included (since link-time feature disabling strips conditional items).
#[must_use]
pub fn detect_required_features(source: &str, dialect: TargetDialect) -> DeviceFeatures {
    match dialect {
        TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => {
            let scanned = scan_directives_for_dialect(source, TargetDialect::Wesl);
            let mut feats = DeviceFeatures::empty();
            for ext in scanned
                .already_enabled
                .into_iter()
                .chain(scanned.required_enable)
            {
                feats = feats.with(ShaderFeature::from_extension(ext));
            }
            for req in scanned
                .already_required
                .into_iter()
                .chain(scanned.required_requires)
            {
                feats = feats.with(ShaderFeature::from_language_extension(req));
            }
            for ext in scanned.extra_unconditional_enables {
                match ext.as_str() {
                    "dual_source_blending" => feats = feats.with(ShaderFeature::DualSourceBlending),
                    "clip_distances" => feats = feats.with(ShaderFeature::ClipDistances),
                    "subgroups_f16" => {
                        feats = feats
                            .with(ShaderFeature::Subgroups)
                            .with(ShaderFeature::F16);
                    }
                    _ => feats = feats.with(ShaderFeature::VendorExtension),
                }
            }
            for req in scanned.extra_unconditional_requires {
                if req == "readonly_and_readwrite_storage_textures" {
                    feats = feats.with(ShaderFeature::ReadWriteStorageTextures);
                }
            }
            feats = feats.union(scan_extra_wgsl_body_features(&scanned.unconditional_body));
            if dialect == TargetDialect::Vulkan
                && has_wgsl_push_constants(&scanned.unconditional_body)
            {
                feats = feats.with(ShaderFeature::PushConstants);
            }
            feats
        }
        TargetDialect::Msl => {
            let clean = strip_c_comments_and_strings(source);
            let mut feats = DeviceFeatures::empty();
            scan_c_tokens(&clean, |ident, is_call| {
                if matches!(
                    ident,
                    "half"
                        | "half2"
                        | "half3"
                        | "half4"
                        | "packed_half2"
                        | "packed_half3"
                        | "packed_half4"
                        | "half2x2"
                        | "half2x3"
                        | "half2x4"
                        | "half3x2"
                        | "half3x3"
                        | "half3x4"
                        | "half4x2"
                        | "half4x3"
                        | "half4x4"
                ) {
                    feats = feats.with(ShaderFeature::F16);
                } else if matches!(
                    ident,
                    "bfloat"
                        | "bfloat2"
                        | "bfloat3"
                        | "bfloat4"
                        | "packed_bfloat2"
                        | "packed_bfloat3"
                        | "packed_bfloat4"
                ) {
                    feats = feats.with(ShaderFeature::Bf16);
                } else if ident.starts_with("simdgroup_matrix")
                    || ident.starts_with("simdgroup_float")
                    || ident.starts_with("simdgroup_half")
                    || ident.starts_with("simdgroup_bfloat")
                    || (is_call && ident.starts_with("simdgroup_"))
                {
                    feats = feats
                        .with(ShaderFeature::Subgroups)
                        .with(ShaderFeature::SubgroupMatrix);
                } else if is_call && (ident.starts_with("simd_") || ident.starts_with("quad_")) {
                    feats = feats.with(ShaderFeature::Subgroups);
                } else if matches!(ident, "long" | "ulong" | "int64_t" | "uint64_t") {
                    feats = feats.with(ShaderFeature::ShaderInt64);
                }
            });
            if contains_half_float_literal(&clean, false) {
                feats = feats.with(ShaderFeature::F16);
            }
            if has_msl_push_constant_buffer(&clean) {
                feats = feats.with(ShaderFeature::PushConstants);
            }
            feats
        }
        TargetDialect::Glsl => {
            let clean = strip_c_comments_and_strings(source);
            let mut feats = DeviceFeatures::empty();
            scan_c_tokens(&clean, |ident, is_call| {
                if matches!(
                    ident,
                    "float16_t"
                        | "f16vec2"
                        | "f16vec3"
                        | "f16vec4"
                        | "GL_EXT_shader_explicit_arithmetic_types_float16"
                        | "GL_AMD_gpu_shader_half_float"
                ) || ident.starts_with("f16mat")
                {
                    feats = feats.with(ShaderFeature::F16);
                } else if matches!(
                    ident,
                    "bfloat16_t" | "bf16vec2" | "bf16vec3" | "bf16vec4" | "GL_EXT_bfloat16"
                ) {
                    feats = feats.with(ShaderFeature::Bf16);
                } else if ident.starts_with("GL_KHR_shader_subgroup")
                    || ident.starts_with("gl_Subgroup")
                    || (is_call && ident.starts_with("subgroup"))
                {
                    feats = feats.with(ShaderFeature::Subgroups);
                } else if ident.starts_with("GL_KHR_cooperative_matrix")
                    || ident.starts_with("GL_NV_cooperative_matrix")
                    || ident.starts_with("coopmat")
                    || ident.starts_with("fcoopmat")
                {
                    feats = feats.with(ShaderFeature::SubgroupMatrix);
                } else if ident == "GL_EXT_integer_dot_product"
                    || (is_call && ident.starts_with("dotPacked4x8"))
                {
                    feats = feats.with(ShaderFeature::Packed4x8IntegerDotProduct);
                } else if matches!(
                    ident,
                    "int64_t" | "uint64_t" | "GL_EXT_shader_explicit_arithmetic_types_int64"
                ) {
                    feats = feats.with(ShaderFeature::ShaderInt64);
                } else if matches!(ident, "double" | "float64_t" | "dvec2" | "dvec3" | "dvec4")
                    || ident.starts_with("dmat")
                {
                    feats = feats.with(ShaderFeature::ShaderFloat64);
                }
            });
            if contains_half_float_literal(&clean, true) {
                feats = feats.with(ShaderFeature::F16);
            }
            if has_glsl_push_constant(&clean) {
                feats = feats.with(ShaderFeature::PushConstants);
            }
            feats
        }
    }
}

/// Scans comment- and `@if`-stripped unconditional WGSL/WESL text for non-baseline built-ins and
/// types (`textureBarrier`, `read`/`read_write` storage textures, `binding_array`, `i64`/`u64`,
/// `f64`, and lowered `alias T = bf16` / `vecN<bf16>`).
fn scan_extra_wgsl_body_features(body: &str) -> DeviceFeatures {
    let mut feats = DeviceFeatures::empty();
    let mut idx = 0_usize;
    while let Some(tail) = body.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if !is_identifier_start(ch) {
            idx = idx.saturating_add(ch.len_utf8());
            continue;
        }
        let start = idx;
        idx = idx.saturating_add(ch.len_utf8());
        while let Some(next_ch) = body.get(idx..).and_then(|s| s.chars().next())
            && is_identifier_char(next_ch)
        {
            idx = idx.saturating_add(next_ch.len_utf8());
        }
        let Some(ident) = body.get(start..idx) else {
            continue;
        };
        let prev_non_ws = body
            .get(..start)
            .and_then(|h| h.trim_end().chars().next_back());
        if prev_non_ws == Some('.') {
            continue;
        }
        let after = body.get(idx..).unwrap_or("").trim_start();
        match ident {
            "textureBarrier" if after.starts_with('(') => {
                feats = feats.with(ShaderFeature::ReadWriteStorageTextures);
            }
            "binding_array" if after.starts_with('<') => {
                feats = feats.with(ShaderFeature::BindingArray);
            }
            "i64" | "u64" => {
                feats = feats.with(ShaderFeature::ShaderInt64);
            }
            "f64" => {
                feats = feats.with(ShaderFeature::ShaderFloat64);
            }
            "bf16" | "bfloat"
                if matches!(prev_non_ws, Some('<' | '=' | ':'))
                    && (after.starts_with(';')
                        || after.starts_with('>')
                        || after.starts_with(',')) =>
            {
                feats = feats.with(ShaderFeature::Bf16);
            }
            _ if ident.starts_with("texture_storage_") && after.starts_with('<') => {
                if let Some((inside, _)) = after.strip_prefix('<').and_then(|s| s.split_once('>'))
                    && let Some((_, access)) = inside.rsplit_once(',')
                    && matches!(access.trim(), "read" | "read_write")
                {
                    feats = feats.with(ShaderFeature::ReadWriteStorageTextures);
                }
            }
            _ => {}
        }
    }
    feats
}

/// Strips non-nesting C/MSL/GLSL `/* ... */` block comments, `// ...` line comments, and
/// `"..."` / `'...'` string and character literals (replacing them with single spaces).
pub(crate) fn strip_c_comments_and_strings(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '/' {
            if chars.peek() == Some(&'/') {
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
                continue;
            }
            if chars.peek() == Some(&'*') {
                chars.next();
                let mut prev_star = false;
                for c in chars.by_ref() {
                    if prev_star && c == '/' {
                        break;
                    }
                    prev_star = c == '*';
                }
                out.push(' ');
                continue;
            }
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut escaped = false;
            for c in chars.by_ref() {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == quote {
                    break;
                }
            }
            out.push(' ');
            continue;
        }
        out.push(ch);
    }
    out
}

/// Visits non-member C/MSL/GLSL identifiers in comment/string-stripped text, supplying whether
/// each identifier is immediately invoked as `ident(...)`.
fn scan_c_tokens(clean: &str, mut visit: impl FnMut(&str, bool)) {
    let mut idx = 0_usize;
    while let Some(tail) = clean.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if !is_identifier_start(ch) {
            idx = idx.saturating_add(ch.len_utf8());
            continue;
        }
        let start = idx;
        idx = idx.saturating_add(ch.len_utf8());
        while let Some(next_ch) = clean.get(idx..).and_then(|s| s.chars().next())
            && is_identifier_char(next_ch)
        {
            idx = idx.saturating_add(next_ch.len_utf8());
        }
        let prev = clean
            .get(..start)
            .and_then(|h| h.trim_end().chars().next_back());
        if prev == Some('.') {
            continue;
        }
        if let Some(ident) = clean.get(start..idx) {
            let is_call = clean
                .get(idx..)
                .is_some_and(|t| t.trim_start().starts_with('('));
            visit(ident, is_call);
        }
    }
}

/// Detects MSL `1.0h` / `.5h` or GLSL `1.0hf` / `.5hf` half-float numeric literals in
/// comment/string-stripped text (ignoring hex integer digits like `0x0h`).
fn contains_half_float_literal(clean: &str, glsl_hf: bool) -> bool {
    let bytes = clean.as_bytes();
    let mut idx = 0_usize;
    while idx < bytes.len() {
        let b = bytes.get(idx).copied().unwrap_or(0);
        let is_lead_dot = b == b'.'
            && bytes
                .get(idx.saturating_add(1))
                .is_some_and(u8::is_ascii_digit);
        if !b.is_ascii_digit() && !is_lead_dot {
            idx = idx.saturating_add(1);
            continue;
        }
        if idx > 0
            && bytes
                .get(idx.saturating_sub(1))
                .is_some_and(|&p| is_identifier_char(char::from(p)))
        {
            idx = idx.saturating_add(1);
            continue;
        }
        let is_hex = b == b'0'
            && bytes
                .get(idx.saturating_add(1))
                .is_some_and(|&n| n == b'x' || n == b'X');
        let mut saw_float_punct = is_lead_dot;
        if is_hex {
            idx = idx.saturating_add(2);
            while let Some(&c) = bytes.get(idx) {
                if c.is_ascii_hexdigit() || c == b'.' {
                    saw_float_punct |= c == b'.';
                    idx = idx.saturating_add(1);
                } else if c == b'p' || c == b'P' {
                    saw_float_punct = true;
                    idx = idx.saturating_add(1);
                    if bytes.get(idx).is_some_and(|&s| s == b'+' || s == b'-') {
                        idx = idx.saturating_add(1);
                    }
                    while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
                        idx = idx.saturating_add(1);
                    }
                    break;
                } else {
                    break;
                }
            }
        } else {
            while let Some(&c) = bytes.get(idx) {
                if c.is_ascii_digit() || c == b'.' {
                    saw_float_punct |= c == b'.';
                    idx = idx.saturating_add(1);
                } else if c == b'e' || c == b'E' {
                    saw_float_punct = true;
                    idx = idx.saturating_add(1);
                    if bytes.get(idx).is_some_and(|&s| s == b'+' || s == b'-') {
                        idx = idx.saturating_add(1);
                    }
                    while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
                        idx = idx.saturating_add(1);
                    }
                    break;
                } else {
                    break;
                }
            }
        }
        if saw_float_punct {
            let suffix = clean.get(idx..).unwrap_or("");
            let hit = if glsl_hf {
                (suffix.starts_with("hf") || suffix.starts_with("HF"))
                    && suffix
                        .as_bytes()
                        .get(2)
                        .is_none_or(|&n| !is_identifier_char(char::from(n)))
            } else {
                (suffix.starts_with('h') || suffix.starts_with('H'))
                    && suffix
                        .as_bytes()
                        .get(1)
                        .is_none_or(|&n| !is_identifier_char(char::from(n)))
            };
            if hit {
                return true;
            }
        }
    }
    false
}

/// One higher-priority candidate skipped during explicit fallback resolution, paired with the
/// exact [`DeviceFeatures`] absent on the target device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedCandidate<P> {
    /// Skipped candidate parameters.
    pub params: P,
    /// Zero-based index of this candidate in the preference slice.
    pub index: usize,
    /// Non-empty set of required capabilities missing from the target device.
    pub missing: DeviceFeatures,
}

/// Explicit, inspectable result of choosing the highest-priority shader variant supported by a
/// device's [`DeviceFeatures`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackSelection<P> {
    /// Selected compatible shader parameters.
    pub chosen: P,
    /// Zero-based index of `chosen` in the evaluated preference slice.
    pub index: usize,
    /// Exact [`DeviceFeatures`] required by `chosen`.
    pub required_features: DeviceFeatures,
    /// Every higher-priority candidate skipped before `chosen`, with its missing capabilities.
    pub skipped: Vec<SkippedCandidate<P>>,
}

impl<P> FallbackSelection<P> {
    /// Returns `true` when the top-priority candidate (`index == 0`) was selected directly.
    #[must_use]
    pub const fn is_primary(&self) -> bool {
        self.index == 0
    }

    /// Returns `true` when at least one higher-priority fast path was skipped due to missing features.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        !self.skipped.is_empty()
    }
}

/// Verified outcome of resolving and expanding a shader for one simulated [`FeatureTier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierSelection<P> {
    /// Target hardware capability tier verified.
    pub tier: FeatureTier,
    /// Explicit fallback decision for this tier.
    pub selection: FallbackSelection<P>,
    /// Expanded and dialect-lowered shader source for `selection.chosen`.
    pub expanded: ExpandedShader,
    /// Statically verified features required by `expanded` (guaranteed `<= tier.available`).
    pub actual_features: DeviceFeatures,
}

/// Selects the first entry in `matrix` whose precomputed `point_features[i]` is satisfied by
/// `available`, recording all skipped fast paths without allocating or expanding shader text.
///
/// # Errors
///
/// Returns [`ErrorKind::NoSupportedFallback`] when no entry in `matrix` fits `available`.
pub fn select_best_from_table<P: Copy>(
    shader: &str,
    matrix: &[P],
    point_features: &[DeviceFeatures],
    available: DeviceFeatures,
) -> Result<FallbackSelection<P>> {
    if matrix.len() != point_features.len() {
        return Err(Error::new(
            shader,
            0,
            ErrorKind::InvalidHeaderSyntax {
                message: format!(
                    "`select_best_from_table` length mismatch on `{shader}`: {} candidates vs {} feature entries",
                    matrix.len(),
                    point_features.len()
                ),
            },
        ));
    }
    let mut skipped = Vec::new();
    for (idx, (&params, &req)) in matrix.iter().zip(point_features.iter()).enumerate() {
        let missing = req.missing_from(available);
        if missing.is_empty() {
            return Ok(FallbackSelection {
                chosen: params,
                index: idx,
                required_features: req,
                skipped,
            });
        }
        skipped.push(SkippedCandidate {
            params,
            index: idx,
            missing,
        });
    }
    let missing_summary = format_skipped_summary(&skipped);
    Err(Error::new(
        shader,
        0,
        ErrorKind::NoSupportedFallback {
            shader: shader.to_owned(),
            available: available.to_string(),
            missing_summary,
        },
    ))
}

/// Evaluates `candidates` in priority order by expanding each candidate for `dialect` until one's
/// [`detect_required_features`] fits `available`.
///
/// # Errors
///
/// Propagates any template expansion error, or returns [`ErrorKind::NoSupportedFallback`] if
/// every candidate requires at least one feature missing from `available`.
pub fn select_and_expand<P, F>(
    shader: &str,
    candidates: &[P],
    available: DeviceFeatures,
    dialect: TargetDialect,
    mut expand_fn: F,
) -> Result<(FallbackSelection<P>, ExpandedShader)>
where
    P: Copy,
    F: FnMut(P, TargetDialect) -> Result<ExpandedShader>,
{
    let mut skipped = Vec::new();
    for (idx, &params) in candidates.iter().enumerate() {
        let expanded = expand_fn(params, dialect)?;
        let req = detect_required_features(expanded.as_str(), dialect);
        let missing = req.missing_from(available);
        if missing.is_empty() {
            return Ok((
                FallbackSelection {
                    chosen: params,
                    index: idx,
                    required_features: req,
                    skipped,
                },
                expanded,
            ));
        }
        skipped.push(SkippedCandidate {
            params,
            index: idx,
            missing,
        });
    }
    let missing_summary = format_skipped_summary(&skipped);
    Err(Error::new(
        shader,
        0,
        ErrorKind::NoSupportedFallback {
            shader: shader.to_owned(),
            available: available.to_string(),
            missing_summary,
        },
    ))
}

/// Sweeps every [`FeatureTier`] in `tiers`, verifying that `candidates` provides a valid,
/// leak-free specialization for every hardware profile down to the lowest baseline tier.
///
/// # Errors
///
/// Returns an [`Error`] if any tier fails expansion or lacks a compatible fallback variant.
pub fn verify_fallback_tiers<P, F>(
    shader: &str,
    candidates: &[P],
    tiers: &[FeatureTier],
    mut expand_fn: F,
) -> Result<Vec<TierSelection<P>>>
where
    P: Copy,
    F: FnMut(P, TargetDialect) -> Result<ExpandedShader>,
{
    let mut out = Vec::with_capacity(tiers.len());
    for &tier in tiers {
        let (selection, expanded) = select_and_expand(
            shader,
            candidates,
            tier.available,
            tier.dialect,
            &mut expand_fn,
        )?;
        let actual_features = detect_required_features(expanded.as_str(), tier.dialect);
        let leaked = actual_features.missing_from(tier.available);
        if !leaked.is_empty() {
            return Err(Error::new(
                shader,
                0,
                ErrorKind::NoSupportedFallback {
                    shader: shader.to_owned(),
                    available: format!("{} ({})", tier.name, tier.available),
                    missing_summary: format!("leaked unsupported features: {leaked}"),
                },
            ));
        }
        out.push(TierSelection {
            tier,
            selection,
            expanded,
            actual_features,
        });
    }
    Ok(out)
}

/// Builds a deterministic test matrix of WESL `@if`/`@elif` feature-flag assignments.
///
/// - For `features.is_empty()`: returns `[vec![]]`.
/// - For `1..=8` features ([`MAX_EXHAUSTIVE_WESL_FEATURES`]): returns the full exhaustive `2^N`
///   Boolean truth table.
/// - For `> 8` features: returns a bounded `2 * N + 2` covering suite (all disabled, all enabled,
///   each single flag enabled alone, and each single flag disabled alone) so every positive and
///   negated `@if` / `@elif` / `@else` branch is exercised without combinatorial blowup.
#[must_use]
pub fn wesl_feature_matrix<F: Copy>(features: &[F]) -> Vec<Vec<(F, bool)>> {
    let n = features.len();
    if n == 0 {
        return vec![Vec::new()];
    }
    if n <= MAX_EXHAUSTIVE_WESL_FEATURES {
        let total = 1_usize << n;
        let mut matrix = Vec::with_capacity(total);
        for mask in 0..total {
            let row = features
                .iter()
                .enumerate()
                .map(|(bit, &feat)| (feat, ((mask >> bit) & 1) != 0))
                .collect();
            matrix.push(row);
        }
        return matrix;
    }

    let mut matrix = Vec::with_capacity(n.saturating_mul(2).saturating_add(2));
    matrix.push(features.iter().map(|&f| (f, false)).collect());
    matrix.push(features.iter().map(|&f| (f, true)).collect());
    for target in 0..n {
        matrix.push(
            features
                .iter()
                .enumerate()
                .map(|(i, &f)| (f, i == target))
                .collect(),
        );
        matrix.push(
            features
                .iter()
                .enumerate()
                .map(|(i, &f)| (f, i != target))
                .collect(),
        );
    }
    matrix
}

fn format_skipped_summary<P>(skipped: &[SkippedCandidate<P>]) -> String {
    if skipped.is_empty() {
        return "no candidates provided".to_owned();
    }
    skipped
        .iter()
        .map(|s| format!("#{} missing [{}]", s.index, s.missing))
        .collect::<Vec<_>>()
        .join("; ")
}
