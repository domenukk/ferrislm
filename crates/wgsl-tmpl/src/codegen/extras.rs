//! Code generation for typed `Overrides`, `bounds`, `Params::validate`, cached expansion,
//! hardware capability fallbacks, `WeslFeature` enums, and typed `binding_slots`.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    INDENT, Kernel, MAX_STRUCT_BOOLS, NAME_CONST, PARAMS_TYPE, TEST_MATRIX_CONST,
    lower::{Field, RangeSpec, UNRAWABLE_KEYWORDS, is_rust_keyword},
};
use crate::{
    features::DeviceFeatures,
    header::{SourceLanguage, source_language},
    names::Case,
    param::{ScalarType, ValueConstraint},
    reflect::{BindingSlot, ident_to_rust_pascal},
};

/// Name of the generated per-kernel pipeline overrides builder struct.
pub(crate) const OVERRIDES_TYPE: &str = "Overrides";

/// Name of the generated per-kernel WESL feature-flag enum.
pub(crate) const WESL_FEATURE_TYPE: &str = "WeslFeature";

/// Name of the generated per-kernel WESL feature-flag slice constant.
pub(crate) const WESL_FEATURES_CONST: &str = "WESL_FEATURES";

/// Name of the generated per-point required features constant.
pub(crate) const POINT_REQUIRED_FEATURES_CONST: &str = "POINT_REQUIRED_FEATURES";

/// Name of the generated per-point WebGPU required features constant.
pub(crate) const POINT_WEBGPU_REQUIRED_FEATURES_CONST: &str = "POINT_WEBGPU_REQUIRED_FEATURES";

/// Name of the generated portable-fallback indicator constant.
pub(crate) const HAS_PORTABLE_FALLBACK_CONST: &str = "HAS_PORTABLE_FALLBACK";

fn safe_override_field_ident(raw_name: &str, used: &mut BTreeSet<String>) -> String {
    let snake = Case::ScreamingSnake.to_snake_case(raw_name);
    let base = if matches!(
        snake.as_str(),
        "new"
            | "validate"
            | "is_valid"
            | "is_empty"
            | "to_id_values"
            | "try_to_id_values"
            | "to_wgpu_constants"
            | "try_to_wgpu_constants"
            | "fingerprint_128"
    ) || UNRAWABLE_KEYWORDS.contains(&snake.as_str())
    {
        format!("{snake}_override")
    } else if is_rust_keyword(&snake) {
        format!("r#{snake}")
    } else {
        snake
    };
    if used.insert(base.clone()) {
        return base;
    }
    let clean = base.strip_prefix("r#").unwrap_or(&base);
    let mut suffix = 2_usize;
    loop {
        let candidate = format!("{clean}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

/// Renders `pub mod override_ids` and strongly-typed `pub struct Overrides` when `kernel`
/// declares at least one `overrides:` specialization constant.
#[must_use]
pub(super) fn render_typed_overrides(kernel: &Kernel<'_>, extra_derives: &str) -> String {
    if kernel.header.overrides.is_empty() {
        return String::new();
    }

    let mut id_consts = Vec::with_capacity(kernel.header.overrides.len());
    let mut struct_fields = Vec::with_capacity(kernel.header.overrides.len());
    let mut field_idents = Vec::with_capacity(kernel.header.overrides.len());
    let mut setters = Vec::with_capacity(kernel.header.overrides.len());
    let mut validate_checks = Vec::new();
    let mut valid_exprs = Vec::new();
    let mut id_pushes = Vec::with_capacity(kernel.header.overrides.len());
    let mut wgpu_pushes = Vec::with_capacity(kernel.header.overrides.len());
    let mut used_fields = BTreeSet::new();
    let mut has_float = false;
    let mut bool_count = 0_usize;
    let unit = kernel.unit;

    for ov in kernel.header.overrides.values() {
        let name = &ov.name;
        let id_lit = crate::names::format_u32_literal(ov.id);
        let line_lit = crate::names::format_usize_literal(ov.line);
        let field_id = safe_override_field_ident(name, &mut used_fields);
        field_idents.push(field_id.clone());

        let (rust_ty, value_expr) = override_rust_type_and_expr(ov);

        if ov.ty == ScalarType::F16 || ov.ty == ScalarType::F32 {
            has_float = true;
            push_override_float_check(
                unit,
                name,
                &line_lit,
                &field_id,
                ov.ty == ScalarType::F16,
                &mut valid_exprs,
                &mut validate_checks,
            );
        }
        push_override_range_check(
            ov,
            unit,
            &line_lit,
            &field_id,
            &mut valid_exprs,
            &mut validate_checks,
        );
        if ov.ty == ScalarType::Bool {
            bool_count = bool_count.saturating_add(1);
        }
        let scalar_ctor = scalar_value_variant(ov.ty);
        let ty_doc = ov.type_description();
        id_consts.push(format!(
            "{INDENT}/// Constant ID (`@id({id_lit})`) for `override {name}: {ty_doc}`.\n\
             {INDENT}pub const {name}: u32 = {id_lit}u32;",
        ));
        struct_fields.push(format!(
            "{INDENT}/// Optional override for `@id({id_lit}) override {name}: {ty_doc}`.\n\
             {INDENT}pub {field_id}: ::core::option::Option<{rust_ty}>,",
        ));
        setters.push(format!(
            "{INDENT}/// Sets `@id({id_lit}) override {name}: {ty_doc}`.\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub const fn {field_id}(mut self, value: {rust_ty}) -> Self {{\n\
             {INDENT}{INDENT}self.{field_id} = ::core::option::Option::Some(value);\n\
             {INDENT}{INDENT}self\n\
             {INDENT}}}",
        ));
        id_pushes.push(format!(
            "{INDENT}{INDENT}if let ::core::option::Option::Some(v) = self.{field_id} {{\n\
             {INDENT}{INDENT}{INDENT}out.push((override_ids::{name}, ::wgsl_tmpl::ScalarValue::{scalar_ctor}({value_expr})));\n\
             {INDENT}{INDENT}}}"
        ));
        let id_key_str = ov.id.to_string();
        wgpu_pushes.push(format!(
            "{INDENT}{INDENT}if let ::core::option::Option::Some(v) = self.{field_id} {{\n\
             {INDENT}{INDENT}{INDENT}out.push(({id_key_str:?}, ::wgsl_tmpl::ScalarValue::{scalar_ctor}({value_expr}).to_wgpu_constant_f64()));\n\
             {INDENT}{INDENT}}}"
        ));
    }

    let eq_derive = if has_float { "" } else { ", Eq, Hash" };
    let expect_bools = if bool_count > MAX_STRUCT_BOOLS {
        let attr_open = concat!("#", "[expect(");
        format!(
            "{attr_open}clippy::struct_excessive_bools, reason = \"mirrors template overrides\")]\n"
        )
    } else {
        String::new()
    };
    let is_empty_body = field_idents
        .iter()
        .map(|fid| format!("self.{fid}.is_none()"))
        .collect::<Vec<_>>()
        .join(" && ");
    let is_valid_body = match valid_exprs.as_slice() {
        [] => "true".to_owned(),
        [single] => single.clone(),
        many => many
            .iter()
            .map(|e| format!("({e})"))
            .collect::<Vec<_>>()
            .join("\n            && "),
    };

    format!(
        "\n/// Named `@id(N)` specialization-constant IDs for this template's `overrides:`.\n\
         pub mod override_ids {{\n\
         {ids}\n\
         }}\n\n\
         /// Strongly-typed pipeline specialization-constant overrides for `{unit}`.\n\
         ///\n\
         /// Fields left as `None` keep the shader's declared default (or remain unset).\n\
         {expect_bools}\
         #[derive(Debug, Clone, Copy, Default, PartialEq{eq_derive}{extra_derives})]\n\
         pub struct {OVERRIDES_TYPE} {{\n\
         {fields}\n\
         }}\n\n\
         impl {OVERRIDES_TYPE} {{\n\
         {INDENT}/// Creates an empty [`{OVERRIDES_TYPE}`] set with all constants left at shader defaults.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn new() -> Self {{\n\
         {INDENT}{INDENT}Self {{\n\
         {nones}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\n\
         {setters}\n\n\
         {INDENT}/// Returns `true` when no override constants have been explicitly set.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn is_empty(&self) -> bool {{\n\
         {INDENT}{INDENT}{is_empty_body}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Returns `true` when every populated override is finite and within its declared range.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn is_valid(&self) -> bool {{\n\
         {INDENT}{INDENT}{is_valid_body}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Exports populated overrides as `(constant_id, ScalarValue)` pairs.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn to_id_values(self) -> ::std::vec::Vec<(u32, ::wgsl_tmpl::ScalarValue)> {{\n\
         {INDENT}{INDENT}let mut out = ::std::vec::Vec::new();\n\
         {id_pushes}\n\
         {INDENT}{INDENT}out\n\
         {INDENT}}}\n\n\
         {INDENT}/// Validates float finiteness and declared ranges, then exports `(constant_id, ScalarValue)` pairs.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::NonFiniteValue`] or [`::wgsl_tmpl::ErrorKind::ValueOutOfRange`].\n\
         {INDENT}pub fn try_to_id_values(self) -> ::wgsl_tmpl::Result<::std::vec::Vec<(u32, ::wgsl_tmpl::ScalarValue)>> {{\n\
         {INDENT}{INDENT}::core::result::Result::Ok(self.validate()?.to_id_values())\n\
         {INDENT}}}\n\n\
         {INDENT}/// Exports populated overrides as `(\"<id>\", f64)` pairs per W3C WebGPU §10.2.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn to_wgpu_constants(self) -> ::std::vec::Vec<(&'static str, f64)> {{\n\
         {INDENT}{INDENT}let mut out = ::std::vec::Vec::new();\n\
         {wgpu_pushes}\n\
         {INDENT}{INDENT}out\n\
         {INDENT}}}\n\n\
         {INDENT}/// Validates float finiteness and declared ranges, then exports `(\"<id>\", f64)` WebGPU pairs.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::NonFiniteValue`] or [`::wgsl_tmpl::ErrorKind::ValueOutOfRange`].\n\
         {INDENT}pub fn try_to_wgpu_constants(self) -> ::wgsl_tmpl::Result<::std::vec::Vec<(&'static str, f64)>> {{\n\
         {INDENT}{INDENT}::core::result::Result::Ok(self.validate()?.to_wgpu_constants())\n\
         {INDENT}}}\n\n\
         {INDENT}/// Validates that every populated override is finite (within `±65504.0` for `f16`) and\n\
         {INDENT}/// satisfies any declared numeric range constraint.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::NonFiniteValue`] or [`::wgsl_tmpl::ErrorKind::ValueOutOfRange`].\n\
         {INDENT}pub {validate_const}fn validate(self) -> ::wgsl_tmpl::Result<Self> {{\n\
         {validate_body}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Deterministic 128-bit digest of all populated overrides for pipeline caching.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn fingerprint_128(self) -> u128 {{\n\
         {INDENT}{INDENT}::wgsl_tmpl::overrides_fingerprint_128(&self.to_id_values())\n\
         {INDENT}}}\n\
         }}\n",
        ids = id_consts.join("\n"),
        fields = struct_fields.join("\n"),
        nones = field_idents
            .iter()
            .map(|fid| format!("{INDENT}{INDENT}{INDENT}{fid}: ::core::option::Option::None,"))
            .collect::<Vec<_>>()
            .join("\n"),
        setters = setters.join("\n\n"),
        id_pushes = id_pushes.join("\n"),
        wgpu_pushes = wgpu_pushes.join("\n"),
        validate_const = if validate_checks.is_empty() {
            "const "
        } else {
            ""
        },
        validate_body = if validate_checks.is_empty() {
            format!("{INDENT}{INDENT}::core::result::Result::Ok(self)")
        } else {
            format!(
                "{}\n{INDENT}{INDENT}::core::result::Result::Ok(self)",
                validate_checks.join("\n")
            )
        },
    )
}

fn override_rust_type_and_expr(ov: &crate::param::OverrideParam) -> (String, &'static str) {
    match &ov.constraint {
        ValueConstraint::Symbolic { type_name, .. } => {
            let en = type_name
                .clone()
                .unwrap_or_else(|| super::lower::screaming_to_pascal(&ov.name));
            (en, "v.get()")
        }
        ValueConstraint::Enum(_) => (super::lower::screaming_to_pascal(&ov.name), "v.get()"),
        ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {
            (ov.ty.as_rust_str().to_owned(), "v")
        }
    }
}

const fn scalar_value_variant(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::U32 => "U32",
        ScalarType::I32 => "I32",
        ScalarType::F32 => "F32",
        ScalarType::F16 => "F16",
        ScalarType::Bool => "Bool",
    }
}

fn push_override_float_check(
    unit: &str,
    name: &str,
    line_lit: &str,
    field_id: &str,
    is_f16: bool,
    valid_exprs: &mut Vec<String>,
    validate_checks: &mut Vec<String>,
) {
    let (ok_cond, bad_cond) = if is_f16 {
        (
            "v.is_finite() && v.abs() <= ::wgsl_tmpl::param::F16_MAX_FINITE",
            "!v.is_finite() || v.abs() > ::wgsl_tmpl::param::F16_MAX_FINITE",
        )
    } else {
        ("v.is_finite()", "!v.is_finite()")
    };
    valid_exprs.push(format!(
        "match self.{field_id} {{ ::core::option::Option::Some(v) => {ok_cond}, ::core::option::Option::None => true }}"
    ));
    validate_checks.push(format!(
        "{INDENT}{INDENT}if let ::core::option::Option::Some(v) = self.{field_id}\n\
         {INDENT}{INDENT}{INDENT}&& ({bad_cond})\n\
         {INDENT}{INDENT}{{\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
         {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::NonFiniteValue {{\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {name:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{v}}\"),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
         {INDENT}{INDENT}{INDENT}));\n\
         {INDENT}{INDENT}}}"
    ));
}

fn push_override_range_check(
    ov: &crate::param::OverrideParam,
    unit: &str,
    line_lit: &str,
    field_id: &str,
    valid_exprs: &mut Vec<String>,
    validate_checks: &mut Vec<String>,
) {
    let ValueConstraint::Range {
        min,
        max,
        inclusive_max,
    } = ov.constraint
    else {
        return;
    };
    let name = &ov.name;
    let min_lit = min.to_rust_literal();
    let max_lit = max.to_rust_literal();
    let op = if inclusive_max { "<=" } else { "<" };
    let range_label = ValueConstraint::format_range(min, max, inclusive_max);
    valid_exprs.push(format!(
        "match self.{field_id} {{ ::core::option::Option::Some(v) => v >= {min_lit} && v {op} {max_lit}, ::core::option::Option::None => true }}"
    ));
    validate_checks.push(format!(
        "{INDENT}{INDENT}if let ::core::option::Option::Some(v) = self.{field_id}\n\
         {INDENT}{INDENT}{INDENT}&& !(v >= {min_lit} && v {op} {max_lit})\n\
         {INDENT}{INDENT}{{\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
         {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::ValueOutOfRange {{\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {name:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{v}}\"),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}range: {range_label:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
         {INDENT}{INDENT}{INDENT}));\n\
         {INDENT}{INDENT}}}"
    ));
}

/// Renders `pub mod bounds` exposing named `<PARAM>_MIN` and `<PARAM>_MAX` constants for every
/// range-bounded `params:` declaration so host and shader code share one source of truth.
#[must_use]
pub(super) fn render_param_bounds_mod(kernel: &Kernel<'_>) -> String {
    let mut lines = Vec::new();
    let mut push_bound = |name: &str, ty: ScalarType, constraint: &ValueConstraint| {
        if let ValueConstraint::Range {
            min,
            max,
            inclusive_max,
        } = *constraint
        {
            let rust_ty = ty.as_rust_str();
            let min_lit = min.to_rust_literal();
            let max_lit = max.to_rust_literal();
            let max_kind = if inclusive_max {
                "Inclusive upper"
            } else {
                "Exclusive upper"
            };
            lines.push(format!(
                "{INDENT}/// Inclusive lower bound of `{name}`.\n\
                 {INDENT}pub const {name}_MIN: {rust_ty} = {min_lit};\n\
                 {INDENT}/// {max_kind} bound of `{name}`.\n\
                 {INDENT}pub const {name}_MAX: {rust_ty} = {max_lit};"
            ));
        }
    };
    for vp in kernel.header.params.values() {
        push_bound(&vp.name, vp.ty, &vp.constraint);
    }
    for ov in kernel.header.overrides.values() {
        push_bound(&ov.name, ov.ty, &ov.constraint);
    }
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "/// Declared numeric range bounds for this template's `params:` and `overrides:`.\n\
         pub mod bounds {{\n\
         {}\n\
         }}\n\n",
        lines.join("\n")
    )
}

/// Renders `Params::validate(self) -> Result<Self>` for eager typed float/range checking.
#[must_use]
pub(super) fn render_validate_method(unit: &str, fields: &[Field]) -> String {
    let mut checks = Vec::new();
    for field in fields {
        let ident = &field.ident;
        let raw = &field.raw_name;
        let line_lit = crate::names::format_usize_literal(field.line);
        if field.is_f16 {
            checks.push(format!(
                "{INDENT}{INDENT}if !self.{ident}.is_finite() || self.{ident}.abs() > ::wgsl_tmpl::param::F16_MAX_FINITE {{\n\
                 {INDENT}{INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::NonFiniteValue {{\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {raw:?}.to_owned(),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{}}\", self.{ident}),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
                 {INDENT}{INDENT}{INDENT}));\n\
                 {INDENT}{INDENT}}}"
            ));
        } else if field.blocks_eq {
            checks.push(format!(
                "{INDENT}{INDENT}if !self.{ident}.is_finite() {{\n\
                 {INDENT}{INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::NonFiniteValue {{\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {raw:?}.to_owned(),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{}}\", self.{ident}),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
                 {INDENT}{INDENT}{INDENT}));\n\
                 {INDENT}{INDENT}}}"
            ));
        }
        if let Some(RangeSpec {
            ref check_expr,
            ref range_label,
        }) = field.range_spec
        {
            checks.push(format!(
                "{INDENT}{INDENT}if !({check_expr}) {{\n\
                 {INDENT}{INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::ValueOutOfRange {{\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {raw:?}.to_owned(),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{}}\", self.{ident}),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}range: {range_label:?}.to_owned(),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
                 {INDENT}{INDENT}{INDENT}));\n\
                 {INDENT}{INDENT}}}"
            ));
        }
    }

    let body = if checks.is_empty() {
        format!("{INDENT}{INDENT}::core::result::Result::Ok(self)")
    } else {
        format!(
            "{}\n{INDENT}{INDENT}::core::result::Result::Ok(self)",
            checks.join("\n")
        )
    };

    let const_kw = if checks.is_empty() { "const " } else { "" };
    format!(
        "{INDENT}/// Validates float finiteness and declared numeric range bounds without expanding.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::NonFiniteValue`] or\n\
         {INDENT}/// [`::wgsl_tmpl::ErrorKind::ValueOutOfRange`] on violation.\n\
         {INDENT}pub {const_kw}fn validate(self) -> ::wgsl_tmpl::Result<Self> {{\n\
         {body}\n\
         {INDENT}}}\n"
    )
}

/// Renders cached expansion and hardware capability query/fallback helpers inside `impl Params`.
#[must_use]
pub(super) fn render_params_cache_and_feature_methods(default_dialect_path: &str) -> String {
    format!(
        "\n{INDENT}/// Expands through [`::wgsl_tmpl::global_expansion_cache`], returning a zero-copy\n\
         {INDENT}/// `Arc<str>` [`::wgsl_tmpl::CachedShader`] on repeated specializations.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand`].\n\
         {INDENT}pub fn expand_cached(self) -> ::wgsl_tmpl::Result<::wgsl_tmpl::CachedShader> {{\n\
         {INDENT}{INDENT}self.expand_cached_for({default_dialect_path})\n\
         {INDENT}}}\n\n\
         {INDENT}/// Expands for `dialect` through [`::wgsl_tmpl::global_expansion_cache`].\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn expand_cached_for(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::CachedShader> {{\n\
         {INDENT}{INDENT}self.template().expand_cached_for(dialect)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Expands for `dialect` using an isolated [`::wgsl_tmpl::ExpansionCache`].\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn expand_cached_in(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}cache: &::wgsl_tmpl::ExpansionCache,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::CachedShader> {{\n\
         {INDENT}{INDENT}self.template().expand_cached_in(cache, dialect)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Computes the [`::wgsl_tmpl::DeviceFeatures`] required by `(self, dialect)`.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn required_features(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::DeviceFeatures> {{\n\
         {INDENT}{INDENT}self.expand_cached_for(dialect).map(|c| c.required_features())\n\
         {INDENT}}}\n\n\
         {INDENT}/// Returns `true` when a device with `available` supports `(self, dialect)`.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn is_supported_on(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}available: ::wgsl_tmpl::DeviceFeatures,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<bool> {{\n\
         {INDENT}{INDENT}self.required_features(dialect).map(|req| available.supports(req))\n\
         {INDENT}}}\n\n\
         {INDENT}/// Selects the first specialization in `candidates` supported on `(available, dialect)`,\n\
         {INDENT}/// recording all skipped fast paths and their missing features.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::NoSupportedFallback`] if no candidate fits.\n\
         {INDENT}pub fn select_from(\n\
         {INDENT}{INDENT}candidates: &[Self],\n\
         {INDENT}{INDENT}available: ::wgsl_tmpl::DeviceFeatures,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<(\n\
         {INDENT}{INDENT}::wgsl_tmpl::FallbackSelection<Self>,\n\
         {INDENT}{INDENT}::wgsl_tmpl::ExpandedShader,\n\
         {INDENT})> {{\n\
         {INDENT}{INDENT}::wgsl_tmpl::select_and_expand({NAME_CONST}, candidates, available, dialect, Self::expand_for)\n\
         {INDENT}}}\n"
    )
}

/// Renders a dialect-compatibility guard ensuring e.g. `.tmpl.metal` is never expanded as WebGPU.
#[must_use]
pub(super) fn render_dialect_guard(unit: &str, lang: SourceLanguage, indent: &str) -> String {
    let (pat, allowed_desc) = match lang {
        SourceLanguage::Wgsl => (
            "::wgsl_tmpl::TargetDialect::Vulkan | ::wgsl_tmpl::TargetDialect::WebGpu | ::wgsl_tmpl::TargetDialect::Wesl",
            "Vulkan, WebGpu, or Wesl",
        ),
        SourceLanguage::Wesl => (
            "::wgsl_tmpl::TargetDialect::Wesl | ::wgsl_tmpl::TargetDialect::WebGpu | ::wgsl_tmpl::TargetDialect::Vulkan",
            "Wesl (or WebGpu/Vulkan when import-free)",
        ),
        SourceLanguage::Msl => ("::wgsl_tmpl::TargetDialect::Msl", "Msl"),
        SourceLanguage::Glsl => ("::wgsl_tmpl::TargetDialect::Glsl", "Glsl"),
    };
    let wesl_import_guard = if lang == SourceLanguage::Wesl {
        format!(
            "{indent}if !WESL_IMPORTS.is_empty() && dialect != ::wgsl_tmpl::TargetDialect::Wesl {{\n\
             {indent}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
             {indent}{INDENT}{INDENT}{unit:?},\n\
             {indent}{INDENT}{INDENT}0usize,\n\
             {indent}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::InvalidWeslImport {{\n\
             {indent}{INDENT}{INDENT}{INDENT}message: ::std::format!(\n\
             {indent}{INDENT}{INDENT}{INDENT}{INDENT}\"WESL template with `import` statements requires `TargetDialect::Wesl`, got `{{dialect:?}}`\",\n\
             {indent}{INDENT}{INDENT}{INDENT}),\n\
             {indent}{INDENT}{INDENT}}},\n\
             {indent}{INDENT}));\n\
             {indent}}}\n"
        )
    } else {
        String::new()
    };
    format!(
        "{indent}if !::core::matches!(dialect, {pat}) {{\n\
         {indent}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
         {indent}{INDENT}{INDENT}{unit:?},\n\
         {indent}{INDENT}{INDENT}0usize,\n\
         {indent}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::InvalidHeaderSyntax {{\n\
         {indent}{INDENT}{INDENT}{INDENT}message: ::std::format!(\n\
         {indent}{INDENT}{INDENT}{INDENT}{INDENT}\"incompatible target dialect `{{dialect:?}}` for `{unit}` (expected {allowed_desc})\",\n\
         {indent}{INDENT}{INDENT}{INDENT}),\n\
         {indent}{INDENT}{INDENT}}},\n\
         {indent}{INDENT}));\n\
         {indent}}}\n\
         {wesl_import_guard}"
    )
}

/// Renders module-level `select_best_supported` and `verify_fallback_tiers` functions over `TEST_MATRIX`.
#[must_use]
pub(super) fn render_module_fallback_fns(kernel: &Kernel<'_>) -> String {
    let lang = source_language(kernel.unit).unwrap_or(SourceLanguage::Wgsl);
    let guard = render_dialect_guard(kernel.unit, lang, INDENT);
    let table_expr = match lang {
        SourceLanguage::Wgsl | SourceLanguage::Wesl => format!(
            "match dialect {{\n\
             {INDENT}{INDENT}::wgsl_tmpl::TargetDialect::WebGpu | ::wgsl_tmpl::TargetDialect::Wesl => {POINT_WEBGPU_REQUIRED_FEATURES_CONST},\n\
             {INDENT}{INDENT}_ => {POINT_REQUIRED_FEATURES_CONST},\n\
             {INDENT}}}"
        ),
        SourceLanguage::Msl | SourceLanguage::Glsl => POINT_REQUIRED_FEATURES_CONST.to_owned(),
    };

    format!(
        "\n/// Selects the highest-priority [`{TEST_MATRIX_CONST}`] point supported by `(available, dialect)`\n\
         /// using build-time precomputed feature requirements.\n\
         ///\n\
         /// # Errors\n\
         ///\n\
         /// Returns [`::wgsl_tmpl::ErrorKind::NoSupportedFallback`] when no matrix point fits.\n\
         pub fn select_best_supported(\n\
         {INDENT}available: ::wgsl_tmpl::DeviceFeatures,\n\
         {INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         ) -> ::wgsl_tmpl::Result<::wgsl_tmpl::FallbackSelection<{PARAMS_TYPE}>> {{\n\
         {guard}\
         {INDENT}let table = {table_expr};\n\
         {INDENT}::wgsl_tmpl::select_best_from_table({NAME_CONST}, {TEST_MATRIX_CONST}, table, available)\n\
         }}\n\n\
         /// Verifies that [`{TEST_MATRIX_CONST}`] resolves to a leak-free supported variant across\n\
         /// every hardware profile in `tiers` (e.g. [`::wgsl_tmpl::DeviceFeatures::STANDARD_WGSL_TIERS`]).\n\
         ///\n\
         /// # Errors\n\
         ///\n\
         /// Returns an error if any tier fails expansion or lacks a compatible fallback.\n\
         pub fn verify_fallback_tiers(\n\
         {INDENT}tiers: &[::wgsl_tmpl::FeatureTier],\n\
         ) -> ::wgsl_tmpl::Result<::std::vec::Vec<::wgsl_tmpl::TierSelection<{PARAMS_TYPE}>>> {{\n\
         {INDENT}::wgsl_tmpl::verify_fallback_tiers({NAME_CONST}, {TEST_MATRIX_CONST}, tiers, {PARAMS_TYPE}::expand_for)\n\
         }}\n"
    )
}

/// Renders `pub const POINT_REQUIRED_FEATURES`, `POINT_WEBGPU_REQUIRED_FEATURES`, and
/// `HAS_PORTABLE_FALLBACK`.
#[must_use]
pub(crate) fn render_point_feature_consts(
    primary_features: &[DeviceFeatures],
    webgpu_features: &[DeviceFeatures],
    has_portable_fallback: bool,
) -> String {
    let fmt_slice = |items: &[DeviceFeatures]| -> String {
        if items.is_empty() {
            "&[]".to_owned()
        } else {
            let parts: Vec<String> = items
                .iter()
                .map(|f| {
                    let bits = crate::names::format_u32_literal(f.bits());
                    format!("::wgsl_tmpl::DeviceFeatures::from_bits_truncate({bits}u32)")
                })
                .collect();
            format!("&[{}]", parts.join(", "))
        }
    };
    let prim_str = fmt_slice(primary_features);
    let wgpu_str = fmt_slice(webgpu_features);
    format!(
        "/// Hardware [`::wgsl_tmpl::DeviceFeatures`] required by each [`TEST_MATRIX`] point\n\
         /// under the template's default dialect.\n\
         pub const {POINT_REQUIRED_FEATURES_CONST}: &[::wgsl_tmpl::DeviceFeatures] = {prim_str};\n\n\
         /// Hardware [`::wgsl_tmpl::DeviceFeatures`] required by each [`TEST_MATRIX`] point\n\
         /// under WebGPU / WESL lowering.\n\
         pub const {POINT_WEBGPU_REQUIRED_FEATURES_CONST}: &[::wgsl_tmpl::DeviceFeatures] = {wgpu_str};\n\n\
         /// `true` when at least one [`TEST_MATRIX`] point requires zero optional GPU features\n\
         /// on [`::wgsl_tmpl::DeviceFeatures::WEBGPU_BASELINE`].\n\
         pub const {HAS_PORTABLE_FALLBACK_CONST}: bool = {has_portable_fallback};\n\n"
    )
}

/// Renders `pub const WESL_FEATURES` and (when non-empty) a strongly-typed `pub enum WeslFeature`
/// with `ALL`, `as_str`, and deterministic `matrix()` test-combination generation.
#[must_use]
pub(crate) fn render_wesl_features_section(
    wesl_features: &[String],
    extra_derives: &str,
) -> String {
    let slice_str = if wesl_features.is_empty() {
        "&[]".to_owned()
    } else {
        let lits: Vec<String> = wesl_features.iter().map(|f| format!("{f:?}")).collect();
        format!("&[{}]", lits.join(", "))
    };
    let mut out = format!(
        "/// WESL link-time `@if` / `@elif` feature-flag identifiers used by this shader.\n\
         pub const {WESL_FEATURES_CONST}: &[&str] = {slice_str};\n\n"
    );
    if wesl_features.is_empty() {
        return out;
    }

    let mut used = BTreeSet::new();
    let mut variant_defs = Vec::with_capacity(wesl_features.len());
    let mut all_elems = Vec::with_capacity(wesl_features.len());
    let mut str_arms = Vec::with_capacity(wesl_features.len());
    let mut pairs = Vec::with_capacity(wesl_features.len());

    for flag in wesl_features {
        let mut base = ident_to_rust_pascal(flag);
        if base.is_empty()
            || base == "Self"
            || base.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            base.insert_str(0, "Feat");
        }
        let variant = if used.insert(base.clone()) {
            base
        } else {
            let mut idx = 2_usize;
            loop {
                let candidate = format!("{base}{idx}");
                if used.insert(candidate.clone()) {
                    break candidate;
                }
                idx = idx.saturating_add(1);
            }
        };
        variant_defs.push(format!(
            "{INDENT}/// WESL `@if({flag})` feature flag.\n{INDENT}{variant},"
        ));
        all_elems.push(format!("Self::{variant}"));
        str_arms.push(format!(
            "{INDENT}{INDENT}{INDENT}Self::{variant} => {flag:?},"
        ));
        pairs.push((variant, flag.clone()));
    }
    let display_and_parse =
        super::enums::render_enum_display_and_from_str(WESL_FEATURE_TYPE, &pairs, false);

    let enum_block = format!(
        "/// Strongly-typed WESL `@if` / `@elif` feature-flag selector for this shader.\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash{extra_derives})]\n\
         pub enum {WESL_FEATURE_TYPE} {{\n\
         {variants}\n\
         }}\n\n\
         impl {WESL_FEATURE_TYPE} {{\n\
         {INDENT}/// Every WESL feature flag referenced by this shader in declaration order.\n\
         {INDENT}pub const ALL: &'static [Self] = &[{all}];\n\n\
         {INDENT}/// Every WESL feature-flag name in declaration order (matching `md-tmpl`).\n\
         {INDENT}pub const VARIANT_NAMES: &'static [&'static str] = {slice_str};\n\n\
         {INDENT}/// Canonical feature-flag identifier expected by a WESL compiler.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn as_str(self) -> &'static str {{\n\
         {INDENT}{INDENT}match self {{\n\
         {arms}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Returns a deterministic Boolean assignment matrix covering [`Self::ALL`]\n\
         {INDENT}/// (exhaustive `2^N` up to 8 flags; bounded covering suite above 8).\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn matrix() -> ::std::vec::Vec<::std::vec::Vec<(Self, bool)>> {{\n\
         {INDENT}{INDENT}::wgsl_tmpl::wesl_feature_matrix(Self::ALL)\n\
         {INDENT}}}\n\
         }}\n\n\
         {display_and_parse}\n\
         impl ::core::convert::AsRef<str> for {WESL_FEATURE_TYPE} {{\n\
         {INDENT}fn as_ref(&self) -> &str {{\n\
         {INDENT}{INDENT}self.as_str()\n\
         {INDENT}}}\n\
         }}\n\n\
         impl ::core::convert::From<{WESL_FEATURE_TYPE}> for &'static str {{\n\
         {INDENT}fn from(feature: {WESL_FEATURE_TYPE}) -> Self {{\n\
         {INDENT}{INDENT}feature.as_str()\n\
         {INDENT}}}\n\
         }}\n\n",
        variants = variant_defs.join("\n"),
        all = all_elems.join(", "),
        arms = str_arms.join("\n"),
    );
    out.push_str(&enum_block);
    out
}

/// Renders `pub mod binding_slots` exposing full strongly-typed [`BindingSlot`] constants
/// (`group`, `binding`, and `access`) alongside `pub mod bindings`.
#[must_use]
pub(crate) fn render_binding_slots_mod(
    named: &[(String, BindingSlot)],
    ident_fn: fn(&str) -> String,
) -> String {
    if named.is_empty() {
        return String::new();
    }
    let mut by_ident: BTreeMap<String, Option<(&str, BindingSlot)>> = BTreeMap::new();
    let mut order = Vec::new();
    for (name, slot) in named {
        let upper = ident_fn(name);
        match by_ident.get_mut(&upper) {
            None => {
                order.push(upper.clone());
                by_ident.insert(upper, Some((name.as_str(), *slot)));
            }
            Some(entry) => {
                if let Some((_, prev)) = *entry
                    && prev != *slot
                {
                    *entry = None;
                }
            }
        }
    }
    let mut lines = Vec::new();
    for upper in order {
        if let Some(Some((name, slot))) = by_ident.get(&upper) {
            let g_lit = crate::names::format_u32_literal(slot.group);
            let b_lit = crate::names::format_u32_literal(slot.binding);
            let acc = slot.access.rust_variant();
            lines.push(format!(
                "{INDENT}/// Typed descriptor slot for `{name}` (`@group({g_lit}) @binding({b_lit})`).\n\
                 {INDENT}pub const {upper}: ::wgsl_tmpl::BindingSlot = ::wgsl_tmpl::BindingSlot {{ group: {g_lit}, binding: {b_lit}, access: ::wgsl_tmpl::BindingAccess::{acc} }};"
            ));
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "/// Strongly-typed [`::wgsl_tmpl::BindingSlot`] constants (`group`, `binding`, `access`).\n\
         pub mod binding_slots {{\n\
         {}\n\
         }}\n\n",
        lines.join("\n")
    )
}
