//! Declaration lowering and Rust identifier collision/keyword hygiene.

use std::collections::BTreeMap;

use super::{
    ALL_KERNEL_SOURCES_CONST, ALL_KERNELS_CONST, BINDINGS_CONST, DESCRIPTION_CONST,
    ENTRY_POINT_CONST, ENTRY_POINT_TYPE, ENTRY_POINTS_CONST, FRAGMENTS_CONST,
    KERNEL_MATRIX_ENTRY_TYPE, Kernel, NAME_CONST, NAMED_BINDINGS_CONST, OVERRIDES_CONST,
    PARAMS_BUILDER_TYPE, PARAMS_TYPE, POINT_BINDINGS_CONST, POINT_PUSH_CONSTANT_BYTES_CONST,
    PRECOMPILED_POINTS_CONST, PUSH_CONSTANT_BYTES_CONST, SOURCE_CONST, TEST_MATRIX_CONST,
    WESL_IMPORTS_CONST,
    extras::{
        HAS_PORTABLE_FALLBACK_CONST, OVERRIDES_TYPE, POINT_REQUIRED_FEATURES_CONST,
        POINT_WEBGPU_REQUIRED_FEATURES_CONST, WESL_FEATURE_TYPE, WESL_FEATURES_CONST,
    },
};
use crate::{
    error::{Error, ErrorKind, Result},
    names::Case,
    param::{ScalarType, ScalarValue, TypeParam, ValueConstraint, ValueParam},
};

/// Every item name a generated module defines for itself.
///
/// A declaration that lowers to one of these would shadow it, so it is rejected instead.
const GENERATED_ITEM_NAMES: &[&str] = &[
    PARAMS_TYPE,
    PARAMS_BUILDER_TYPE,
    KERNEL_MATRIX_ENTRY_TYPE,
    SOURCE_CONST,
    NAME_CONST,
    DESCRIPTION_CONST,
    FRAGMENTS_CONST,
    ALL_KERNEL_SOURCES_CONST,
    ALL_KERNELS_CONST,
    TEST_MATRIX_CONST,
    BINDINGS_CONST,
    NAMED_BINDINGS_CONST,
    WESL_IMPORTS_CONST,
    WESL_FEATURES_CONST,
    WESL_FEATURE_TYPE,
    OVERRIDES_CONST,
    OVERRIDES_TYPE,
    PUSH_CONSTANT_BYTES_CONST,
    POINT_BINDINGS_CONST,
    POINT_PUSH_CONSTANT_BYTES_CONST,
    POINT_REQUIRED_FEATURES_CONST,
    POINT_WEBGPU_REQUIRED_FEATURES_CONST,
    HAS_PORTABLE_FALLBACK_CONST,
    PRECOMPILED_POINTS_CONST,
    ENTRY_POINTS_CONST,
    ENTRY_POINT_CONST,
    ENTRY_POINT_TYPE,
];

/// Generated field/method names reserved on `ParamsBuilder` (`build(self)`).
const RESERVED_BUILDER_FIELD_NAMES: &[&str] = &["build"];

/// Prefix that turns a Rust keyword back into a usable identifier.
const RAW_IDENT_PREFIX: &str = "r#";

/// Underscore, the only non-alphanumeric character a lowered identifier may contain.
const UNDERSCORE: char = '_';

/// Standalone underscore placeholder cannot name a Rust module (`pub mod _ {}`).
const WILDCARD_IDENT: &str = "_";

/// Rust keywords, reserved words included, that a lowered declaration could collide with.
///
/// Re-exported from [`tmpl_core::ident::RUST_KEYWORDS`] (strictly sorted).
#[cfg(test)]
pub(super) use tmpl_core::ident::RUST_KEYWORDS;
pub(crate) use tmpl_core::ident::is_rust_keyword;

/// The keywords that have no raw-identifier spelling, so a collision is unrecoverable.
pub(super) const UNRAWABLE_KEYWORDS: &[&str] = &["crate", "self", "super"];

/// Reason attached to [`ErrorKind::ReservedRustName`] for an unrawable keyword.
const REASON_UNRAWABLE: &str = "a Rust keyword with no raw-identifier spelling";

/// Reason attached to [`ErrorKind::ReservedRustName`] for a missing frontmatter block.
pub(super) const REASON_NO_METADATA: &str =
    "template has no frontmatter block to take a description from";

/// Reason attached to [`ErrorKind::ReservedRustName`] for a generated item name.
const REASON_GENERATED_ITEM: &str = "the generated module already defines an item by that name";

/// Reason attached to [`ErrorKind::ReservedRustName`] for a `ParamsBuilder` method collision.
const REASON_BUILDER_METHOD: &str =
    "collides with the generated `ParamsBuilder::build(self)` finalizing method";

/// Lowered range check expression and formatted label for a range-bounded `params:` field.
pub(super) struct RangeSpec {
    /// Boolean expression evaluating `true` when `self.<ident>` is within bounds.
    pub(super) check_expr: String,
    /// Human-readable range label (e.g. `"1..=256"`).
    pub(super) range_label: String,
}

/// One lowered declaration: everything the struct, its docs, and its binding need.
pub(super) struct Field {
    /// Original frontmatter declaration name (`Scalar`, `WORKGROUP_SIZE`).
    pub(super) raw_name: String,
    /// 1-based frontmatter line number for `Params::validate` diagnostics.
    pub(super) line: usize,
    /// Whether this field is a `types:` declaration (`true`) or `params:` (`false`).
    pub(super) is_type: bool,
    /// Rust enum type name when this `params:` field is a closed-domain `enum(...)`.
    pub(super) value_enum_type: Option<String>,
    /// Rust field identifier, raw-escaped where a keyword demands it.
    pub(super) ident: String,
    /// Rust type of the field.
    pub(super) ty: String,
    /// Default expression when the declaration has `:= DEFAULT`.
    pub(super) default: Option<String>,
    /// The `Template` setter call that binds this field.
    pub(super) binding: String,
    /// Optional range-check metadata for `Params::is_valid` and `Params::validate`.
    pub(super) range_spec: Option<RangeSpec>,
    /// The field's doc comment.
    pub(super) doc: String,
    /// Whether the field's type forbids deriving `Eq`, which only float fields do.
    pub(super) blocks_eq: bool,
    /// Whether the field is an `f16` value parameter (`|v| <= 65504.0`).
    pub(super) is_f16: bool,
    /// Whether the field is a `bool`, for the `clippy::struct_excessive_bools` budget.
    pub(super) is_bool: bool,
}

/// Converts a `SCREAMING_SNAKE_CASE` parameter name (`WORKGROUP_SIZE`) into a `PascalCase`
/// Rust enum identifier (`WorkgroupSize`).
pub(crate) fn screaming_to_pascal(name: &str) -> String {
    tmpl_core::ident::to_rust_pascal_case(name)
}

/// Generated private constant prefixes emitted by layout and precompiled-point reflection.
const GENERATED_CONST_PREFIXES: &[&str] = &["POINT_BINDINGS_SET_", "PRECOMPILED_SHARED_"];

fn is_reserved_generated_item(ident: &str) -> bool {
    GENERATED_ITEM_NAMES.contains(&ident)
        || GENERATED_CONST_PREFIXES
            .iter()
            .any(|prefix| ident.starts_with(prefix))
}

fn claim_generated_type(
    unit: &str,
    claimed_types: &mut BTreeMap<String, (bool, String)>,
    type_ident: String,
    source_decl: &str,
    is_named_sym: bool,
) -> Result<()> {
    if is_reserved_generated_item(&type_ident) {
        return Err(reserved(unit, source_decl, REASON_GENERATED_ITEM));
    }
    if let Some((prev_named_sym, prev_decl)) = claimed_types.get(&type_ident) {
        if *prev_named_sym && is_named_sym {
            return Ok(());
        }
        return Err(Error::new(
            unit,
            0,
            ErrorKind::FieldCollision {
                field: type_ident,
                first: prev_decl.clone(),
                second: source_decl.to_owned(),
            },
        ));
    }
    claimed_types.insert(type_ident, (is_named_sym, source_decl.to_owned()));
    Ok(())
}

/// Lowers every declaration of `kernel` into a [`Field`], rejecting Rust-level clashes.
pub(super) fn lower_fields(kernel: &Kernel<'_>) -> Result<Vec<Field>> {
    let unit = kernel.name;
    let mut fields = Vec::with_capacity(kernel.header.types.len() + kernel.header.params.len());
    let mut claimed: BTreeMap<String, String> = BTreeMap::new();
    let mut claimed_types: BTreeMap<String, (bool, String)> = BTreeMap::new();

    for param in kernel.header.types.values() {
        claim_generated_type(
            unit,
            &mut claimed_types,
            param.name.clone(),
            &param.name,
            false,
        )?;
        let ident = claim(unit, &param.name, Case::Pascal, &mut claimed)?;
        fields.push(lower_type_param(ident, param));
    }
    for sym in kernel.header.enums.values() {
        claim_generated_type(unit, &mut claimed_types, sym.name.clone(), &sym.name, true)?;
    }
    for constant in kernel.header.consts.values() {
        if is_reserved_generated_item(&constant.name) {
            return Err(reserved(unit, &constant.name, REASON_GENERATED_ITEM));
        }
        match &constant.constraint {
            ValueConstraint::Symbolic {
                type_name: None, ..
            } => {
                claim_generated_type(
                    unit,
                    &mut claimed_types,
                    screaming_to_pascal(&constant.name),
                    &constant.name,
                    false,
                )?;
            }
            ValueConstraint::Symbolic {
                type_name: Some(enum_name),
                ..
            } => {
                let norm = crate::reflect::ident_to_rust_pascal(enum_name);
                if norm != *enum_name {
                    return Err(reserved(unit, enum_name, REASON_GENERATED_ITEM));
                }
                claim_generated_type(
                    unit,
                    &mut claimed_types,
                    enum_name.clone(),
                    &constant.name,
                    true,
                )?;
            }
            ValueConstraint::Unconstrained
            | ValueConstraint::Enum(_)
            | ValueConstraint::Range { .. } => {}
        }
    }
    for param in kernel.header.params.values() {
        if is_reserved_generated_item(&param.name) {
            return Err(reserved(unit, &param.name, REASON_GENERATED_ITEM));
        }
        match &param.constraint {
            ValueConstraint::Enum(_)
            | ValueConstraint::Symbolic {
                type_name: None, ..
            } => {
                claim_generated_type(
                    unit,
                    &mut claimed_types,
                    screaming_to_pascal(&param.name),
                    &param.name,
                    false,
                )?;
            }
            ValueConstraint::Symbolic {
                type_name: Some(enum_name),
                ..
            } => {
                let norm = crate::reflect::ident_to_rust_pascal(enum_name);
                if norm != *enum_name {
                    return Err(reserved(unit, enum_name, REASON_GENERATED_ITEM));
                }
                claim_generated_type(
                    unit,
                    &mut claimed_types,
                    enum_name.clone(),
                    &param.name,
                    true,
                )?;
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
        let ident = claim(unit, &param.name, Case::ScreamingSnake, &mut claimed)?;
        fields.push(lower_value_param(ident, param));
    }
    for ov in kernel.header.overrides.values() {
        if is_reserved_generated_item(&ov.name) {
            return Err(reserved(unit, &ov.name, REASON_GENERATED_ITEM));
        }
        match &ov.constraint {
            ValueConstraint::Enum(_)
            | ValueConstraint::Symbolic {
                type_name: None, ..
            } => {
                claim_generated_type(
                    unit,
                    &mut claimed_types,
                    screaming_to_pascal(&ov.name),
                    &ov.name,
                    false,
                )?;
            }
            ValueConstraint::Symbolic {
                type_name: Some(enum_name),
                ..
            } => {
                let norm = crate::reflect::ident_to_rust_pascal(enum_name);
                if norm != *enum_name {
                    return Err(reserved(unit, enum_name, REASON_GENERATED_ITEM));
                }
                claim_generated_type(unit, &mut claimed_types, enum_name.clone(), &ov.name, true)?;
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
    }
    Ok(fields)
}

/// Lowers one `types:` declaration.
fn lower_type_param(ident: String, param: &TypeParam) -> Field {
    let name = &param.name;
    let domain = param.domain();
    let default = param
        .default_binding()
        .map(|variant| format!("{name}::{}", variant.rust_variant_ident()));
    let binding = if param.has_struct_variants() {
        format!(".define_type_binding({name:?}, self.{ident}.to_type_binding())")
    } else {
        format!(".define_type({name:?}, self.{ident}.to_wgsl_type())")
    };
    let doc = format!(
        "`types:` — `{name} = enum({domain})`, declared at line {}.",
        param.line
    );

    Field {
        raw_name: name.clone(),
        line: param.line,
        is_type: true,
        value_enum_type: None,
        ident,
        ty: name.clone(),
        default,
        binding,
        range_spec: None,
        doc,
        blocks_eq: false,
        is_f16: false,
        is_bool: false,
    }
}

/// Lowers one `params:` declaration.
fn lower_value_param(ident: String, param: &ValueParam) -> Field {
    let name = &param.name;
    let suffix = param.default.map_or_else(String::new, |value| {
        format!(" := {}", value.to_wgsl_literal())
    });
    let doc = format!(
        "`params:` — `{name} = {}{suffix}`, declared at line {}.",
        param.type_description(),
        param.line
    );

    if matches!(param.constraint, ValueConstraint::Enum(_)) {
        let enum_name = screaming_to_pascal(name);
        let default = param.default.and_then(|val| {
            val.rust_value_variant_ident()
                .map(|v| format!("{enum_name}::{v}"))
        });
        let binding = format!(".{}({name:?}, self.{ident}.get())", define_method(param.ty));
        return Field {
            raw_name: name.clone(),
            line: param.line,
            is_type: false,
            value_enum_type: Some(enum_name.clone()),
            ident,
            ty: enum_name,
            default,
            binding,
            range_spec: None,
            doc,
            blocks_eq: false,
            is_f16: false,
            is_bool: false,
        };
    }

    if let ValueConstraint::Symbolic { type_name, .. } = &param.constraint {
        let enum_name = type_name
            .clone()
            .unwrap_or_else(|| screaming_to_pascal(name));
        let suffix = param
            .default
            .and_then(|v| param.constraint.symbolic_variant(v))
            .map_or_else(String::new, |var| format!(" := {var}"));
        let sym_doc = format!(
            "`params:` — `{name} = {}{suffix}`, declared at line {}.",
            param.type_description(),
            param.line
        );
        let default = param
            .default
            .and_then(|v| param.constraint.symbolic_variant(v))
            .map(|var| format!("{enum_name}::{}", crate::reflect::ident_to_rust_pascal(var)));
        let binding = format!(".define_enum({name:?}, self.{ident}.as_str())");
        return Field {
            raw_name: name.clone(),
            line: param.line,
            is_type: false,
            value_enum_type: Some(enum_name.clone()),
            ident,
            ty: enum_name,
            default,
            binding,
            range_spec: None,
            doc: sym_doc,
            blocks_eq: false,
            is_f16: false,
            is_bool: false,
        };
    }

    let range_spec = match param.constraint {
        ValueConstraint::Range {
            min,
            max,
            inclusive_max,
        } => {
            let min_lit = min.to_rust_literal();
            let max_lit = max.to_rust_literal();
            let op = if inclusive_max { "<=" } else { "<" };
            Some(RangeSpec {
                check_expr: format!("self.{ident} >= {min_lit} && self.{ident} {op} {max_lit}"),
                range_label: ValueConstraint::format_range(min, max, inclusive_max),
            })
        }
        ValueConstraint::Unconstrained
        | ValueConstraint::Enum(_)
        | ValueConstraint::Symbolic { .. } => None,
    };

    let ty = param.ty.as_rust_str();
    let default = param.default.map(ScalarValue::to_rust_literal);
    let binding = format!(".{}({name:?}, self.{ident})", define_method(param.ty));

    Field {
        raw_name: name.clone(),
        line: param.line,
        is_type: false,
        value_enum_type: None,
        ident,
        ty: ty.to_owned(),
        default,
        binding,
        range_spec,
        doc,
        blocks_eq: matches!(param.ty, ScalarType::F32 | ScalarType::F16),
        is_f16: param.ty == ScalarType::F16,
        is_bool: matches!(param.ty, ScalarType::Bool),
    }
}

/// Returns the [`crate::Template`] setter that binds a value of this type.
const fn define_method(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::U32 => "define_u32",
        ScalarType::I32 => "define_i32",
        ScalarType::F32 => "define_f32",
        ScalarType::F16 => "define_f16",
        ScalarType::Bool => "define_bool",
    }
}

/// Lowers `declared` to a Rust field name and reserves it, or reports why it cannot.
fn claim(
    unit: &str,
    declared: &str,
    case: Case,
    claimed: &mut BTreeMap<String, String>,
) -> Result<String> {
    let field = case.to_snake_case(declared);
    if UNRAWABLE_KEYWORDS.contains(&field.as_str()) {
        return Err(reserved(unit, declared, REASON_UNRAWABLE));
    }
    if RESERVED_BUILDER_FIELD_NAMES.contains(&field.as_str()) {
        return Err(reserved(unit, declared, REASON_BUILDER_METHOD));
    }
    if let Some(first) = claimed.insert(field.clone(), declared.to_owned()) {
        return Err(Error::new(
            unit,
            0,
            ErrorKind::FieldCollision {
                first,
                second: declared.to_owned(),
                field,
            },
        ));
    }
    Ok(raw_ident(&field))
}

/// Validates that `stem` is a legal Rust module identifier (lowercase ASCII + digits + `_`,
/// not `_`, and not an unrawable keyword such as `crate`, `self`, or `super`).
pub(crate) fn validate_module_ident(stem: &str) -> Result<()> {
    let well_formed = stem != WILDCARD_IDENT
        && stem
            .chars()
            .next()
            .is_some_and(|first| first.is_ascii_lowercase() || first == UNDERSCORE)
        && stem
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == UNDERSCORE);
    if !well_formed {
        return Err(Error::new(
            stem,
            0,
            ErrorKind::NotARustModule {
                name: stem.to_owned(),
            },
        ));
    }
    if UNRAWABLE_KEYWORDS.contains(&stem) {
        return Err(reserved(stem, stem, REASON_UNRAWABLE));
    }
    Ok(())
}

/// Returns the Rust module identifier for a shader stem or outer module name.
pub(crate) fn rust_module_ident(stem: &str) -> Result<String> {
    validate_module_ident(stem)?;
    Ok(raw_ident(stem))
}

/// Escapes `ident` as a raw identifier when it is a Rust keyword, leaving it alone otherwise.
fn raw_ident(ident: &str) -> String {
    if is_rust_keyword(ident) {
        format!("{RAW_IDENT_PREFIX}{ident}")
    } else {
        ident.to_owned()
    }
}

/// Builds an [`ErrorKind::ReservedRustName`], resolving the lowered spelling for the message.
pub(super) fn reserved(unit: &str, declared: &str, reason: &'static str) -> Error {
    let lowered = if GENERATED_ITEM_NAMES.contains(&declared) {
        declared.to_owned()
    } else {
        declared.to_ascii_lowercase()
    };
    Error::new(
        unit,
        0,
        ErrorKind::ReservedRustName {
            name: declared.to_owned(),
            lowered,
            reason,
        },
    )
}
