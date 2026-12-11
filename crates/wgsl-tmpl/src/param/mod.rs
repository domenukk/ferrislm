//! The strongly-typed parameter model: WGSL types, scalar types, value constraints,
//! pipeline overrides, and WGSL extension/language-extension directives.
//!
//! A frontmatter declaration is one of three kinds, distinguished by the shader construct
//! it lowers to when a [`crate::Template`] is expanded:
//!
//! - a **type parameter** ([`TypeParam`], declared under `types:`) lowers to `alias Name = f16;`
//!   (WGSL), `using Name = half;` (MSL), or `#define Name float16_t` (GLSL), bound to one
//!   [`WgslType`] out of a closed, declared domain;
//! - a **value parameter** ([`ValueParam`], declared under `params:`) lowers to
//!   `const NAME: u32 = 256u;` (WGSL), `constant uint NAME = 256u;` (MSL), or
//!   `const uint NAME = 256u;` (GLSL), optionally constrained by a closed integer
//!   `enum(...)` domain or range bound `lo..=hi` / `lo..hi`;
//! - a **pipeline override** ([`OverrideParam`], declared under `overrides:`) lowers to
//!   `@id(N) override NAME: bool = false;` (WGSL), `constant bool NAME [[function_constant(N)]];`
//!   (MSL), or `layout(constant_id = N) const bool NAME = false;` (GLSL).

mod scalar;
mod wgsl_type;

use core::{cmp::Ordering, fmt, str::FromStr};

pub use scalar::{F16_MAX_FINITE, ScalarType, ScalarValue, SpecConstantBytes, f32_to_f16_bits};
pub use wgsl_type::{WgslType, WgslTypeSet};

/// Separates variants when a domain is formatted for a diagnostic.
const VARIANT_SEPARATOR: &str = ", ";

/// Prefix opening an `enum(...)` domain annotation (shared with `tmpl-core`).
pub(crate) const DOMAIN_ENUM_OPEN: &str = tmpl_core::constraint::ENUM_OPEN;

/// Suffix closing an `enum(...)` domain annotation (shared with `tmpl-core`).
pub(crate) const DOMAIN_ENUM_CLOSE: char = tmpl_core::constraint::DOMAIN_CLOSE;

/// Inclusive range operator spelling (`lo..=hi`, shared with `tmpl-core`).
pub(crate) const RANGE_INCLUSIVE_SEP: &str = tmpl_core::constraint::RANGE_INCLUSIVE;

/// Exclusive range operator spelling (`lo..hi`, shared with `tmpl-core`).
pub(crate) const RANGE_EXCLUSIVE_SEP: &str = tmpl_core::constraint::RANGE_EXCLUSIVE;

/// Maximum cardinality of an integer range domain expanded for static unreachable-branch analysis.
pub(crate) const MAX_FINITE_RANGE_ENUMERATION: usize = 256;

/// Keyword introducing a user-defined struct variant inside a `types:` `enum(...)` domain
/// (e.g. `types: - Payload = enum(vec4<f32>, struct PackedTile)`).
pub(crate) const DOMAIN_STRUCT_PREFIX: &str = "struct";

/// One resolved binding of a frontmatter `types:` parameter.
///
/// Covers both built-in [`WgslType`] variants (`f32`, `vec4<f16>`, `mat4x4<f32>`, …) and
/// user-defined shader `struct` identifiers (`struct PackedTile` -> `alias Payload = PackedTile;`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypeBinding {
    /// Built-in scalar, vector, or matrix type.
    Builtin(WgslType),
    /// User-defined `struct` or imported WESL type identifier.
    Struct(String),
}

impl TypeBinding {
    /// Returns the WGSL/WESL type identifier written on the right-hand side of `alias Name = ...;`.
    #[must_use]
    pub const fn as_wgsl_str(&self) -> &str {
        match self {
            Self::Builtin(ty) => ty.as_str(),
            Self::Struct(name) => name.as_str(),
        }
    }

    /// Returns the Metal Shading Language spelling written in `using Name = ...;`.
    #[must_use]
    pub const fn as_msl_str(&self) -> &str {
        match self {
            Self::Builtin(ty) => ty.as_msl_str(),
            Self::Struct(name) => name.as_str(),
        }
    }

    /// Returns the GLSL spelling written in `#define Name ...`.
    #[must_use]
    pub const fn as_glsl_str(&self) -> &str {
        match self {
            Self::Builtin(ty) => ty.as_glsl_str(),
            Self::Struct(name) => name.as_str(),
        }
    }

    /// Formats this variant as written in a frontmatter `enum(...)` domain (`f32` or `struct Foo`).
    #[must_use]
    pub fn domain_spelling(&self) -> String {
        match self {
            Self::Builtin(ty) => ty.as_str().to_owned(),
            Self::Struct(name) => format!("{DOMAIN_STRUCT_PREFIX} {name}"),
        }
    }

    /// Returns `true` when lowering this binding requires `enable f16;` in WGSL/WESL.
    #[must_use]
    pub const fn requires_f16_enable(&self) -> bool {
        match self {
            Self::Builtin(ty) => ty.requires_f16_enable(),
            Self::Struct(_) => false,
        }
    }

    /// Returns the `PascalCase` Rust enum variant identifier emitted for this binding.
    #[must_use]
    pub fn rust_variant_ident(&self) -> String {
        match self {
            Self::Builtin(ty) => ty.rust_variant_ident().to_owned(),
            Self::Struct(name) => crate::reflect::sanitized_type_variant_ident(name),
        }
    }
}

impl From<WgslType> for TypeBinding {
    fn from(ty: WgslType) -> Self {
        Self::Builtin(ty)
    }
}

impl fmt::Display for TypeBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_wgsl_str())
    }
}

/// A type parameter declared under `types:`, bound to one [`WgslType`] or declared `struct`
/// from a closed domain.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeParam {
    /// Declaration name, in `PascalCase` (see [`crate::names::Case`]).
    pub name: String,
    /// Built-in [`WgslType`] variants in the declared domain.
    pub variants: Vec<WgslType>,
    /// User-defined `struct <Ident>` variants in the declared domain (`enum(struct A, struct B)`).
    pub struct_variants: Vec<String>,
    /// Default built-in type used when the caller binds nothing.
    pub default: Option<WgslType>,
    /// Default user-defined struct variant used when `:= struct Foo` / `:= Foo` was declared.
    pub default_struct: Option<String>,
    /// 1-based line of the declaration, for diagnostics.
    pub line: usize,
}

impl TypeParam {
    /// Returns `true` if built-in `candidate` is inside the declared domain.
    #[must_use]
    pub fn accepts(&self, candidate: WgslType) -> bool {
        self.variants.contains(&candidate)
    }

    /// Returns `true` if user-defined struct `name` is inside [`Self::struct_variants`].
    #[must_use]
    pub fn accepts_struct(&self, name: &str) -> bool {
        self.struct_variants.iter().any(|s| s == name)
    }

    /// Returns `true` if `candidate` (built-in or struct) is inside the declared domain.
    #[must_use]
    pub fn accepts_binding(&self, candidate: &TypeBinding) -> bool {
        match candidate {
            TypeBinding::Builtin(ty) => self.accepts(*ty),
            TypeBinding::Struct(name) => self.accepts_struct(name),
        }
    }

    /// Returns `true` when this type parameter includes at least one `struct <Ident>` variant.
    #[must_use]
    pub const fn has_struct_variants(&self) -> bool {
        !self.struct_variants.is_empty()
    }

    /// Returns `true` when `self` and `other` declare the exact same built-in and struct variants.
    #[must_use]
    pub fn same_domain(&self, other: &Self) -> bool {
        self.variants == other.variants && self.struct_variants == other.struct_variants
    }

    /// Returns `true` when every variant of `self` is accepted by `target`.
    #[must_use]
    pub fn is_subset_of(&self, target: &Self) -> bool {
        self.variants.iter().all(|&ty| target.accepts(ty))
            && self
                .struct_variants
                .iter()
                .all(|s| target.accepts_struct(s))
    }

    /// Returns the unified default [`TypeBinding`], if any default (`:= ...`) was declared.
    #[must_use]
    pub fn default_binding(&self) -> Option<TypeBinding> {
        if let Some(ty) = self.default {
            Some(TypeBinding::Builtin(ty))
        } else {
            self.default_struct.clone().map(TypeBinding::Struct)
        }
    }

    /// Returns all declared variants (built-ins followed by `struct` variants) in order.
    #[must_use]
    pub fn all_bindings(&self) -> Vec<TypeBinding> {
        self.variants
            .iter()
            .copied()
            .map(TypeBinding::Builtin)
            .chain(
                self.struct_variants
                    .iter()
                    .cloned()
                    .map(TypeBinding::Struct),
            )
            .collect()
    }

    /// Formats the declared domain for a diagnostic, e.g. `f32, f16` or `vec4<f32>, struct Tile`.
    #[must_use]
    pub fn domain(&self) -> String {
        format_full_domain(&self.variants, &self.struct_variants)
    }

    /// Formats the declared domain as `enum(...)`.
    #[must_use]
    pub fn domain_enum(&self) -> String {
        format!("{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}", self.domain())
    }
}

/// Formats built-in and user-defined struct variants as a comma-separated list.
#[must_use]
pub(crate) fn format_full_domain(variants: &[WgslType], struct_variants: &[String]) -> String {
    variants
        .iter()
        .map(|v| v.as_str().to_owned())
        .chain(
            struct_variants
                .iter()
                .map(|s| format!("{DOMAIN_STRUCT_PREFIX} {s}")),
        )
        .collect::<Vec<_>>()
        .join(VARIANT_SEPARATOR)
}

/// Formats built-in and struct variants as `enum(...)`.
#[must_use]
pub(crate) fn format_full_domain_enum(variants: &[WgslType], struct_variants: &[String]) -> String {
    format!(
        "{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
        format_full_domain(variants, struct_variants)
    )
}

/// Formats a slice of [`ScalarValue`] variants as a comma-separated list, e.g. `16, 32, 64`.
#[must_use]
pub(crate) fn format_value_domain(variants: &[ScalarValue]) -> String {
    variants
        .iter()
        .map(|v| format_bare_scalar(*v))
        .collect::<Vec<_>>()
        .join(VARIANT_SEPARATOR)
}

/// Formats a slice of symbolic enum variant names as a comma-separated list, e.g. `Normal, Multiply`.
#[must_use]
pub(crate) fn format_symbolic_domain(variants: &[String]) -> String {
    variants.join(VARIANT_SEPARATOR)
}

/// Formats the module-scope shader `const` name emitted for one symbolic enum variant
/// (`BlendMode::Multiply` -> `BLEND_MODE_MULTIPLY`, inline `FILTER` `Linear` -> `FILTER_LINEAR`).
#[must_use]
pub fn symbolic_variant_const_name(owner: &str, owner_is_type: bool, variant: &str) -> String {
    let prefix = if owner_is_type {
        crate::names::Case::Pascal.to_screaming_snake_case(owner)
    } else {
        owner.to_owned()
    };
    let suffix = crate::names::Case::Pascal.to_screaming_snake_case(variant);
    format!("{prefix}_{suffix}")
}

/// A reusable symbolic unit enum declared under `types:` (matching `md-tmpl`), e.g.
/// `- BlendMode = enum(Normal, Multiply, Screen)`.
///
/// Referenced by name in `params:` or `consts:` (`- BLEND = BlendMode := Normal`) and across
/// templates (`- BLEND = common.BlendMode`), generating a `#[repr(u32)] pub enum BlendMode` in
/// Rust and sequential `0u..N` `const BLEND_MODE_<VARIANT>: u32` constants in shader code.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolicEnum {
    /// Enum type name, in `PascalCase`.
    pub name: String,
    /// Ordered `PascalCase` unit variant names; variant at `i` has GPU discriminant `i as u32`.
    pub variants: Vec<String>,
    /// 1-based line of the declaration, for diagnostics.
    pub line: usize,
}

/// Converts a `usize` discriminant index to `u32`, logging if out of range.
#[must_use]
pub(crate) fn usize_to_u32_opt(idx: usize) -> Option<u32> {
    match u32::try_from(idx) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::warn!("wgsl-tmpl: symbolic enum index {idx} exceeds u32::MAX: {err}");
            None
        }
    }
}

/// Converts a `u32` discriminant index to `usize`, logging if out of range.
#[must_use]
pub(crate) fn u32_to_usize_opt(idx: u32) -> Option<usize> {
    match usize::try_from(idx) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::warn!("wgsl-tmpl: symbolic enum discriminant {idx} exceeds usize::MAX: {err}");
            None
        }
    }
}

impl SymbolicEnum {
    /// Returns the zero-based `u32` discriminant for `variant`, if declared.
    #[must_use]
    pub fn index_of(&self, variant: &str) -> Option<u32> {
        self.variants
            .iter()
            .position(|v| v == variant)
            .and_then(usize_to_u32_opt)
    }

    /// Formats the variant list as `Normal, Multiply, Screen`.
    #[must_use]
    pub fn domain(&self) -> String {
        format_symbolic_domain(&self.variants)
    }

    /// Formats the enum domain as `enum(Normal, Multiply, Screen)`.
    #[must_use]
    pub fn domain_enum(&self) -> String {
        format!("{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}", self.domain())
    }
}

/// Formats a [`ScalarValue`] without WGSL `u`/`i` suffixes for frontmatter diagnostics.
#[must_use]
pub(crate) fn format_bare_scalar(value: ScalarValue) -> String {
    match value {
        ScalarValue::U32(v) => v.to_string(),
        ScalarValue::I32(v) => v.to_string(),
        ScalarValue::F32(v) | ScalarValue::F16(v) => format!("{v:?}"),
        ScalarValue::Bool(v) => v.to_string(),
    }
}

/// Optional value-domain restriction on a [`ValueParam`].
#[derive(Debug, Clone, Default, PartialEq)]
pub enum ValueConstraint {
    /// Any finite value of the declared [`ScalarType`].
    #[default]
    Unconstrained,
    /// Closed finite set of integer literals (`u32 enum(16, 32, 64)` or `i32 enum(-1, 0, 1)`).
    Enum(Vec<ScalarValue>),
    /// Closed finite set of `PascalCase` unit variants (`enum(Normal, Multiply)` or a `types:`
    /// [`SymbolicEnum`] alias), lowered to sequential `0u..N` `u32` discriminants.
    Symbolic {
        /// `Some("BlendMode")` when declared via a named `types:` enum alias, `None` when inline.
        type_name: Option<String>,
        /// Ordered `PascalCase` unit variant names.
        variants: Vec<String>,
    },
    /// Bounded numeric interval (`u32(1..=256)`, `u32(1..256)`, `f32(0.0..=1.0)`).
    Range {
        /// Inclusive lower bound.
        min: ScalarValue,
        /// Upper bound (inclusive when `inclusive_max == true`, exclusive otherwise).
        max: ScalarValue,
        /// `true` for `..=`, `false` for `..`.
        inclusive_max: bool,
    },
}

impl ValueConstraint {
    /// Returns `true` when this constraint is a named or inline [`Self::Symbolic`] unit enum.
    #[must_use]
    pub const fn is_symbolic(&self) -> bool {
        matches!(self, Self::Symbolic { .. })
    }

    /// Returns the ordered symbolic variant slice if this is [`Self::Symbolic`].
    #[must_use]
    pub fn symbolic_variants(&self) -> Option<&[String]> {
        match self {
            Self::Symbolic { variants, .. } => Some(variants),
            Self::Unconstrained | Self::Enum(_) | Self::Range { .. } => None,
        }
    }

    /// Resolves a symbolic variant name to its zero-based `u32` discriminant.
    #[must_use]
    pub fn symbolic_index(&self, variant: &str) -> Option<u32> {
        let variants = self.symbolic_variants()?;
        let idx = variants.iter().position(|v| v == variant)?;
        usize_to_u32_opt(idx)
    }

    /// Resolves a `ScalarValue::U32(idx)` back to its symbolic variant name.
    #[must_use]
    pub fn symbolic_variant(&self, value: ScalarValue) -> Option<&str> {
        let ScalarValue::U32(idx) = value else {
            return None;
        };
        let pos = u32_to_usize_opt(idx)?;
        self.symbolic_variants()?.get(pos).map(String::as_str)
    }

    /// Returns `true` when `candidate` satisfies this constraint.
    #[must_use]
    pub fn accepts(&self, candidate: ScalarValue) -> bool {
        match self {
            Self::Unconstrained => true,
            Self::Enum(variants) => variants.contains(&candidate),
            Self::Symbolic { variants, .. } => match candidate {
                ScalarValue::U32(idx) => usize::try_from(idx).is_ok_and(|pos| pos < variants.len()),
                ScalarValue::I32(_)
                | ScalarValue::F32(_)
                | ScalarValue::F16(_)
                | ScalarValue::Bool(_) => false,
            },
            Self::Range {
                min,
                max,
                inclusive_max,
            } => {
                let ge_min = matches!(
                    candidate.partial_cmp(min),
                    Some(Ordering::Greater | Ordering::Equal)
                );
                let le_max = if *inclusive_max {
                    matches!(
                        candidate.partial_cmp(max),
                        Some(Ordering::Less | Ordering::Equal)
                    )
                } else {
                    matches!(candidate.partial_cmp(max), Some(Ordering::Less))
                };
                ge_min && le_max
            }
        }
    }

    /// Returns `true` when every value accepted by `self` is also accepted by `target`.
    ///
    /// Symbolic enums never implicitly coerce to or from numeric `u32` constraints; a symbolic
    /// enum forwards into another symbolic enum iff every one of its variant names appears in
    /// `target`'s variant list (translated by variant name at include-expansion time).
    #[must_use]
    pub fn is_subset_of(&self, target: &Self) -> bool {
        match (self, target) {
            (Self::Symbolic { variants: ours, .. }, Self::Symbolic { variants: dst, .. }) => {
                ours.iter().all(|v| dst.iter().any(|d| d == v))
            }
            (Self::Symbolic { .. }, _)
            | (_, Self::Symbolic { .. })
            | (Self::Unconstrained, Self::Enum(_) | Self::Range { .. })
            | (Self::Range { .. }, Self::Enum(_)) => false,
            (_, Self::Unconstrained) => true,
            (Self::Enum(ours), other) => ours.iter().all(|&v| other.accepts(v)),
            (
                Self::Range {
                    min: a_min,
                    max: a_max,
                    inclusive_max: a_inc,
                },
                Self::Range {
                    min: b_min,
                    max: b_max,
                    inclusive_max: b_inc,
                },
            ) => {
                let min_ok = matches!(
                    a_min.partial_cmp(b_min),
                    Some(Ordering::Greater | Ordering::Equal)
                );
                let max_ok = match a_max.partial_cmp(b_max) {
                    Some(Ordering::Less) => true,
                    Some(Ordering::Equal) => *b_inc || !*a_inc,
                    Some(Ordering::Greater) | None => false,
                };
                min_ok && max_ok
            }
        }
    }

    /// Formats a `(min, max, inclusive_max)` range bound string (`min..=max` or `min..max`).
    #[must_use]
    pub fn format_range(min: ScalarValue, max: ScalarValue, inclusive_max: bool) -> String {
        let op = if inclusive_max {
            RANGE_INCLUSIVE_SEP
        } else {
            RANGE_EXCLUSIVE_SEP
        };
        format!("{}{op}{}", format_bare_scalar(min), format_bare_scalar(max))
    }

    /// Formats the constraint for diagnostics (e.g. `enum(16, 32, 64)`, `enum(Normal, Multiply)`, or `1..=256`).
    #[must_use]
    pub fn describe(&self) -> Option<String> {
        match self {
            Self::Unconstrained => None,
            Self::Enum(variants) => Some(format!(
                "{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
                format_value_domain(variants)
            )),
            Self::Symbolic {
                type_name: Some(name),
                variants,
            } => Some(format!(
                "{name} ({DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE})",
                format_symbolic_domain(variants)
            )),
            Self::Symbolic {
                type_name: None,
                variants,
            } => Some(format!(
                "{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
                format_symbolic_domain(variants)
            )),
            Self::Range {
                min,
                max,
                inclusive_max,
            } => Some(Self::format_range(*min, *max, *inclusive_max)),
        }
    }
}

/// A value parameter declared under `params:`, lowered to a WGSL `const`.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueParam {
    /// Declaration name, in `SCREAMING_SNAKE_CASE` (see [`crate::names::Case`]).
    pub name: String,
    /// The declared scalar type.
    pub ty: ScalarType,
    /// Optional closed-domain `enum(...)` or range bound `(min..=max)`.
    pub constraint: ValueConstraint,
    /// Value used when the caller binds nothing. `None` makes the parameter required.
    pub default: Option<ScalarValue>,
    /// 1-based line of the declaration, for diagnostics.
    pub line: usize,
}

impl ValueParam {
    /// Returns `true` when `candidate` has the right [`ScalarType`] and satisfies [`Self::constraint`].
    #[must_use]
    pub fn accepts(&self, candidate: ScalarValue) -> bool {
        candidate.ty() == self.ty && self.constraint.accepts(candidate)
    }

    /// Formats the declared type with any constraint, e.g. `u32`, `u32 enum(16, 32, 64)`, or `u32(1..=256)`.
    #[must_use]
    pub fn type_description(&self) -> String {
        match &self.constraint {
            ValueConstraint::Unconstrained => self.ty.as_str().to_owned(),
            ValueConstraint::Enum(variants) => format!(
                "{} {DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
                self.ty,
                format_value_domain(variants)
            ),
            ValueConstraint::Symbolic { .. } => self
                .constraint
                .describe()
                .unwrap_or_else(|| self.ty.as_str().to_owned()),
            ValueConstraint::Range { .. } => match self.constraint.describe() {
                Some(range) => format!("{}({range})", self.ty),
                None => self.ty.as_str().to_owned(),
            },
        }
    }

    /// Enumerates all legal values when this parameter has a small finite domain.
    #[must_use]
    pub(crate) fn finite_domain(&self) -> Option<Vec<ScalarValue>> {
        finite_domain_of(self.ty, &self.constraint)
    }
}

/// Enumerates all legal values when `(ty, constraint)` has a small finite domain
/// (`bool`, `enum(...)`, symbolic `enum(...)`, or an integer range of cardinality `<= MAX_FINITE_RANGE_ENUMERATION`).
#[must_use]
pub(crate) fn finite_domain_of(
    ty: ScalarType,
    constraint: &ValueConstraint,
) -> Option<Vec<ScalarValue>> {
    match (ty, constraint) {
        (ScalarType::Bool, ValueConstraint::Unconstrained) => {
            Some(vec![ScalarValue::Bool(false), ScalarValue::Bool(true)])
        }
        (_, ValueConstraint::Enum(variants)) => Some(variants.clone()),
        (ScalarType::U32, ValueConstraint::Symbolic { variants, .. }) => {
            if variants.len() <= MAX_FINITE_RANGE_ENUMERATION {
                (0..variants.len())
                    .map(|i| usize_to_u32_opt(i).map(ScalarValue::U32))
                    .collect()
            } else {
                None
            }
        }
        (
            ScalarType::U32,
            ValueConstraint::Range {
                min: ScalarValue::U32(lo),
                max: ScalarValue::U32(hi),
                inclusive_max,
            },
        ) => {
            let end = if *inclusive_max {
                *hi
            } else {
                hi.checked_sub(1)?
            };
            let count = u64::from(end).checked_sub(u64::from(*lo))?.checked_add(1)?;
            if usize::try_from(count).is_ok_and(|n| n <= MAX_FINITE_RANGE_ENUMERATION) {
                Some((*lo..=end).map(ScalarValue::U32).collect())
            } else {
                None
            }
        }
        (
            ScalarType::I32,
            ValueConstraint::Range {
                min: ScalarValue::I32(lo),
                max: ScalarValue::I32(hi),
                inclusive_max,
            },
        ) => {
            let end = if *inclusive_max {
                *hi
            } else {
                hi.checked_sub(1)?
            };
            let count = i64::from(end).checked_sub(i64::from(*lo))?.checked_add(1)?;
            if usize::try_from(count).is_ok_and(|n| n <= MAX_FINITE_RANGE_ENUMERATION) {
                Some((*lo..=end).map(ScalarValue::I32).collect())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// An immutable compile-time constant declared under `consts:` (matching `md-tmpl`).
///
/// Always carries an explicit `:= value`, lowers to a shader `const NAME: T = value;` and a Rust
/// `pub const NAME: T = value;`, is available in `//!if`/`//!match`/`//!assert`/`//!include` and
/// across templates as `stem.NAME`, and is **not** a caller-supplied field on generated `Params`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstParam {
    /// Constant name, in `SCREAMING_SNAKE_CASE`.
    pub name: String,
    /// Declared scalar type (`u32` for symbolic enum constants).
    pub ty: ScalarType,
    /// Optional domain constraint (e.g. [`ValueConstraint::Symbolic`] or [`ValueConstraint::Range`]).
    pub constraint: ValueConstraint,
    /// Resolved compile-time value (always present on `consts:`).
    pub value: ScalarValue,
    /// 1-based line of the declaration, for diagnostics.
    pub line: usize,
}

/// Formats a scalar type paired with a [`ValueConstraint`] for diagnostics.
#[must_use]
fn format_constrained_type(ty: ScalarType, constraint: &ValueConstraint) -> String {
    match constraint {
        ValueConstraint::Unconstrained => ty.as_str().to_owned(),
        ValueConstraint::Enum(variants) => format!(
            "{ty} {DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
            format_value_domain(variants)
        ),
        ValueConstraint::Symbolic { .. } => constraint
            .describe()
            .unwrap_or_else(|| ty.as_str().to_owned()),
        ValueConstraint::Range { .. } => match constraint.describe() {
            Some(range) => format!("{ty}({range})"),
            None => ty.as_str().to_owned(),
        },
    }
}

impl ConstParam {
    /// Returns the bound symbolic variant name when this constant has a [`ValueConstraint::Symbolic`] type.
    #[must_use]
    pub fn symbolic_variant(&self) -> Option<&str> {
        self.constraint.symbolic_variant(self.value)
    }

    /// Formats the declared type with any constraint (e.g. `u32` or `BlendMode (enum(Normal, Multiply))`).
    #[must_use]
    pub fn type_description(&self) -> String {
        format_constrained_type(self.ty, &self.constraint)
    }
}

/// A pipeline-overridable constant declared under `overrides:`.
///
/// Unlike `params:` (which lower to compile-time folded `const`), `overrides:` lower to
/// pipeline specialization constants (`@id(N) override` in WGSL, `[[function_constant(N)]]`
/// in MSL, `layout(constant_id = N) const` in GLSL) for runtime flags, enums, and bounded
/// tuning scalars that do not govern static array bounds or `//!if` conditional compilation.
#[derive(Debug, Clone, PartialEq)]
pub struct OverrideParam {
    /// Declaration name, in `SCREAMING_SNAKE_CASE`.
    pub name: String,
    /// Numeric specialization constant ID (`@id(N)` / `constant_id` / `function_constant(N)`).
    pub id: u32,
    /// Declared scalar type (`u32`, `i32`, `f32`, `f16`, `bool`; `u32` for symbolic enums).
    pub ty: ScalarType,
    /// Optional domain constraint (symbolic enum, integer enum, or numeric range).
    pub constraint: ValueConstraint,
    /// Optional default initializer value.
    pub default: Option<ScalarValue>,
    /// 1-based line of the declaration, for diagnostics.
    pub line: usize,
}

impl OverrideParam {
    /// Returns the default symbolic variant name when this override has a [`ValueConstraint::Symbolic`]
    /// constraint and declares a default.
    #[must_use]
    pub fn default_symbolic_variant(&self) -> Option<&str> {
        self.constraint.symbolic_variant(self.default?)
    }

    /// Formats the declared type with any constraint (e.g. `f32(0.0..=4.0)` or `BlendMode`).
    #[must_use]
    pub fn type_description(&self) -> String {
        format_constrained_type(self.ty, &self.constraint)
    }
}

/// Static reflection metadata for one pipeline-overridable constant emitted into generated
/// Rust modules (`pub const OVERRIDES: &[OverrideSpec]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverrideSpec {
    /// Shader identifier (`SCREAMING_SNAKE_CASE`).
    pub name: &'static str,
    /// Numeric specialization constant ID (`@id(N)` / `VkSpecializationInfo::constantID` / `function_constant(N)`).
    pub id: u32,
    /// Scalar type of the specialization constant.
    pub ty: ScalarType,
    /// Optional default initializer value.
    pub default: Option<ScalarValue>,
}

/// An identifier that is not a recognized WGSL type or scalar type token.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnknownToken {
    /// The unrecognized token as written.
    pub token: String,
}

impl fmt::Display for UnknownToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown WGSL token {:?}", self.token)
    }
}

impl core::error::Error for UnknownToken {}

/// A literal that does not parse as a value of its declared [`ScalarType`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueError {
    /// The declared type the literal was checked against.
    pub expected: ScalarType,
    /// The literal as written.
    pub actual: String,
}

impl fmt::Display for ValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid {} literal {:?}", self.expected, self.actual)
    }
}

impl core::error::Error for ValueError {}

/// A WGSL `enable` extension (`enable <ext>;`) synthesized into the module prologue when
/// the expanded shader module requires it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WgslExtension {
    /// `enable f16;` — 16-bit IEEE-754 floating-point type (`f16` / `h` suffix).
    F16,
    /// `enable subgroups;` — W3C WGSL core subgroup built-in values and intrinsics.
    Subgroups,
    /// `enable chromium_experimental_subgroup_matrix;` — subgroup matrix load/multiply/store intrinsics.
    SubgroupMatrix,
}

impl WgslExtension {
    /// Every supported [`WgslExtension`] variant in canonical prologue emission order.
    pub const ALL: [Self; 3] = [Self::F16, Self::Subgroups, Self::SubgroupMatrix];

    /// The WGSL spelling of every supported extension, in the same order as [`Self::ALL`].
    pub const SPELLINGS: [&'static str; 3] =
        ["f16", "subgroups", "chromium_experimental_subgroup_matrix"];

    /// The WGSL token that names this extension in `enable <ext>;`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Subgroups => "subgroups",
            Self::SubgroupMatrix => "chromium_experimental_subgroup_matrix",
        }
    }

    /// Returns the complete WGSL `enable <ext>;` directive line as a static string slice
    /// (without trailing newline).
    #[must_use]
    pub const fn directive_str(self) -> &'static str {
        match self {
            Self::F16 => "enable f16;",
            Self::Subgroups => "enable subgroups;",
            Self::SubgroupMatrix => "enable chromium_experimental_subgroup_matrix;",
        }
    }

    /// Renders the complete WGSL `enable <ext>;` directive line (without trailing newline).
    #[must_use]
    pub fn render_directive(self) -> String {
        self.directive_str().to_owned()
    }
}

impl fmt::Display for WgslExtension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WgslExtension {
    type Err = UnknownToken;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "f16" => Ok(Self::F16),
            "subgroups" => Ok(Self::Subgroups),
            "chromium_experimental_subgroup_matrix" => Ok(Self::SubgroupMatrix),
            other => Err(UnknownToken {
                token: other.to_owned(),
            }),
        }
    }
}

/// A W3C WGSL language extension (`requires <ext>;`) synthesized into the module prologue
/// when the expanded shader uses features gated by that language extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WgslLanguageExtension {
    /// `requires packed_4x8_integer_dot_product;` — `dot4I8Packed` / `dot4U8Packed`.
    Packed4x8IntegerDotProduct,
    /// `requires unrestricted_pointer_parameters;` — `ptr<storage|uniform|workgroup, ...>` parameters.
    UnrestrictedPointerParameters,
    /// `requires pointer_composite_access;` — direct `p[i]` / `p.field` access on pointer parameters.
    PointerCompositeAccess,
}

impl WgslLanguageExtension {
    /// Every supported [`WgslLanguageExtension`] in canonical prologue emission order.
    pub const ALL: [Self; 3] = [
        Self::Packed4x8IntegerDotProduct,
        Self::UnrestrictedPointerParameters,
        Self::PointerCompositeAccess,
    ];

    /// The WGSL token that names this language extension in `requires <ext>;`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Packed4x8IntegerDotProduct => "packed_4x8_integer_dot_product",
            Self::UnrestrictedPointerParameters => "unrestricted_pointer_parameters",
            Self::PointerCompositeAccess => "pointer_composite_access",
        }
    }

    /// Returns the complete WGSL `requires <ext>;` directive line (without trailing newline).
    #[must_use]
    pub const fn directive_str(self) -> &'static str {
        match self {
            Self::Packed4x8IntegerDotProduct => "requires packed_4x8_integer_dot_product;",
            Self::UnrestrictedPointerParameters => "requires unrestricted_pointer_parameters;",
            Self::PointerCompositeAccess => "requires pointer_composite_access;",
        }
    }
}

impl fmt::Display for WgslLanguageExtension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WgslLanguageExtension {
    type Err = UnknownToken;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            "packed_4x8_integer_dot_product" => Ok(Self::Packed4x8IntegerDotProduct),
            "unrestricted_pointer_parameters" => Ok(Self::UnrestrictedPointerParameters),
            "pointer_composite_access" => Ok(Self::PointerCompositeAccess),
            other => Err(UnknownToken {
                token: other.to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests;
