//! Parsers for GPU type domains, symbolic unit enums, constrained scalar types, and literals.

use core::cmp::Ordering;
use std::collections::BTreeMap;

use super::{DIAGNOSTIC_SEPARATOR, Header, LIST_SEPARATOR, include_stem, syntax};
use crate::{
    error::{Error, ErrorKind, Result},
    names::{self, Case},
    param::{
        DOMAIN_ENUM_CLOSE, DOMAIN_ENUM_OPEN, DOMAIN_STRUCT_PREFIX, RANGE_EXCLUSIVE_SEP,
        RANGE_INCLUSIVE_SEP, ScalarType, ScalarValue, SymbolicEnum, TypeBinding, TypeParam,
        ValueConstraint, WgslType, format_full_domain_enum, format_symbolic_domain,
    },
};

/// Diagnostic and type context for parsing or coercing a value into a declared parameter/constant.
#[derive(Clone, Copy)]
pub(super) struct ValueTarget<'a> {
    pub(super) unit: &'a str,
    pub(super) line: usize,
    pub(super) name: &'a str,
    pub(super) ty: ScalarType,
    pub(super) constraint: &'a ValueConstraint,
}

/// Result of parsing a `types:` right-hand side.
pub(super) enum ParsedTypeItem {
    /// GPU type parameter (`alias Name = ...;`).
    GpuType(Vec<WgslType>, Vec<String>),
    /// Reusable `md-tmpl`-style symbolic unit enum (`enum(Normal, Multiply)`).
    Symbolic(Vec<String>),
}

/// Validates a referenced `consts:` / `params:` value when chained into `name := REF`, translating
/// symbolic enum variants by name rather than raw index.
pub(super) fn coerce_referenced_value(
    target: ValueTarget<'_>,
    source_constraint: &ValueConstraint,
    source_value: ScalarValue,
    raw: &str,
    matrix_domain_errors: bool,
) -> Result<ScalarValue> {
    if let ValueConstraint::Symbolic {
        type_name: dst_ty,
        variants,
    } = target.constraint
    {
        let nominal_compatible = match (source_constraint, dst_ty) {
            (
                ValueConstraint::Symbolic {
                    type_name: Some(src_name),
                    ..
                },
                Some(dst_name),
            ) => src_name == dst_name,
            _ => true,
        };
        if nominal_compatible
            && let Some(var_name) = source_constraint.symbolic_variant(source_value)
            && let Some(idx) = target.constraint.symbolic_index(var_name)
        {
            return Ok(ScalarValue::U32(idx));
        }
        return Err(Error::new(
            target.unit,
            target.line,
            ErrorKind::InvalidDefault {
                name: target.name.to_owned(),
                expected: target.constraint.describe().unwrap_or_else(|| {
                    format!(
                        "{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
                        format_symbolic_domain(variants)
                    )
                }),
                actual: raw.to_owned(),
            },
        ));
    }
    if source_constraint.is_symbolic() || source_value.ty() != target.ty {
        let expected = target
            .constraint
            .describe()
            .unwrap_or_else(|| target.ty.to_string());
        return Err(Error::new(
            target.unit,
            target.line,
            ErrorKind::InvalidDefault {
                name: target.name.to_owned(),
                expected,
                actual: raw.to_owned(),
            },
        ));
    }
    if !target.constraint.accepts(source_value) {
        if matrix_domain_errors {
            return parse_literal_for_constraint(
                target,
                &crate::param::format_bare_scalar(source_value),
                true,
            );
        }
        let expected = target
            .constraint
            .describe()
            .unwrap_or_else(|| target.ty.to_string());
        return Err(Error::new(
            target.unit,
            target.line,
            ErrorKind::InvalidDefault {
                name: target.name.to_owned(),
                expected,
                actual: raw.to_owned(),
            },
        ));
    }
    Ok(source_value)
}

/// Parses a literal or symbolic variant against `target`.
pub(super) fn parse_literal_for_constraint(
    target: ValueTarget<'_>,
    raw: &str,
    matrix_domain_errors: bool,
) -> Result<ScalarValue> {
    let ValueTarget {
        unit,
        line,
        name,
        ty,
        constraint,
    } = target;
    let trimmed = raw.trim();
    if let ValueConstraint::Symbolic { variants, .. } = constraint {
        if let Some(idx) = constraint.symbolic_index(trimmed) {
            return Ok(ScalarValue::U32(idx));
        }
        let kind = if matrix_domain_errors && Case::Pascal.matches(trimmed) {
            ErrorKind::ValueNotInDomain {
                name: name.to_owned(),
                actual: trimmed.to_owned(),
                domain: format_symbolic_domain(variants),
            }
        } else {
            ErrorKind::InvalidDefault {
                name: name.to_owned(),
                expected: format!(
                    "{DOMAIN_ENUM_OPEN}{}{DOMAIN_ENUM_CLOSE}",
                    format_symbolic_domain(variants)
                ),
                actual: trimmed.to_owned(),
            }
        };
        return Err(Error::new(unit, line, kind));
    }

    let parsed = ty.parse_value(trimmed).map_err(|err| {
        Error::new(
            unit,
            line,
            ErrorKind::InvalidDefault {
                name: name.to_owned(),
                expected: err.expected.to_string(),
                actual: err.actual,
            },
        )
    })?;
    if !constraint.accepts(parsed) {
        let kind = if matrix_domain_errors {
            match constraint {
                ValueConstraint::Enum(variants) => ErrorKind::ValueNotInDomain {
                    name: name.to_owned(),
                    actual: crate::param::format_bare_scalar(parsed),
                    domain: crate::param::format_value_domain(variants),
                },
                ValueConstraint::Range {
                    min,
                    max,
                    inclusive_max,
                } => ErrorKind::ValueOutOfRange {
                    name: name.to_owned(),
                    actual: crate::param::format_bare_scalar(parsed),
                    range: ValueConstraint::format_range(*min, *max, *inclusive_max),
                },
                ValueConstraint::Unconstrained | ValueConstraint::Symbolic { .. } => {
                    ErrorKind::InvalidDefault {
                        name: name.to_owned(),
                        expected: ty.to_string(),
                        actual: trimmed.to_owned(),
                    }
                }
            }
        } else {
            ErrorKind::InvalidDefault {
                name: name.to_owned(),
                expected: constraint.describe().unwrap_or_else(|| ty.to_string()),
                actual: trimmed.to_owned(),
            }
        };
        return Err(Error::new(unit, line, kind));
    }
    Ok(parsed)
}

/// Parses a list of `PascalCase` symbolic enum variants inside `enum(...)`.
fn parse_symbolic_variant_list(
    unit: &str,
    line: usize,
    name: &str,
    inner: &str,
) -> Result<Vec<String>> {
    let mut variants: Vec<String> = Vec::new();
    for token in inner.split(LIST_SEPARATOR).map(str::trim) {
        if token.is_empty() {
            continue;
        }
        if !Case::Pascal.matches(token) {
            return Err(syntax(
                unit,
                line,
                format!(
                    "symbolic enum `{name}` variant `{token}` must be `PascalCase` (for integer value enums write `u32 enum(...)`; for GPU type aliases declare under `types:`)"
                ),
            ));
        }
        if names::is_reserved(token) || crate::wesl::is_forbidden_feature_ident(token) {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::ReservedName {
                    name: token.to_owned(),
                },
            ));
        }
        let rust_var = crate::reflect::ident_to_rust_pascal(token);
        if let Some(prev) = variants
            .iter()
            .find(|prev| *prev == token || crate::reflect::ident_to_rust_pascal(prev) == rust_var)
        {
            return Err(syntax(
                unit,
                line,
                if prev == token {
                    format!("symbolic enum `{name}` repeats variant `{token}`")
                } else {
                    format!(
                        "symbolic enum `{name}` variants `{prev}` and `{token}` collide on normalized Rust variant `{rust_var}`"
                    )
                },
            ));
        }
        variants.push(token.to_owned());
    }
    if variants.is_empty() {
        return Err(syntax(
            unit,
            line,
            format!("`{name}` declares an empty `enum()` domain"),
        ));
    }
    Ok(variants)
}

/// Parses a `params:` or `consts:` type annotation into `(ScalarType, ValueConstraint)`.
pub(super) fn parse_value_type_and_constraint(
    unit: &str,
    line: usize,
    name: &str,
    annotation: &str,
    local_enums: &BTreeMap<String, SymbolicEnum>,
    local_types: &BTreeMap<String, TypeParam>,
    known: &BTreeMap<String, Header>,
) -> Result<(ScalarType, ValueConstraint)> {
    let trimmed = annotation.trim();

    if let Some(inner) = trimmed
        .strip_prefix(DOMAIN_ENUM_OPEN)
        .and_then(|s| s.strip_suffix(DOMAIN_ENUM_CLOSE))
    {
        let variants = parse_symbolic_variant_list(unit, line, name, inner)?;
        return Ok((
            ScalarType::U32,
            ValueConstraint::Symbolic {
                type_name: None,
                variants,
            },
        ));
    }

    if let Some(sym) = local_enums.get(trimmed) {
        return Ok((
            ScalarType::U32,
            ValueConstraint::Symbolic {
                type_name: Some(sym.name.clone()),
                variants: sym.variants.clone(),
            },
        ));
    }
    if local_types.contains_key(trimmed) {
        return Err(syntax(
            unit,
            line,
            format!(
                "`{name}` uses `{trimmed}`, which is a GPU type parameter (`alias`), not a symbolic value enum; use `{trimmed}` directly as a shader type"
            ),
        ));
    }

    if let Some((raw_stem, item_name)) = super::reload::split_cross_template_ref(trimmed) {
        let stem = include_stem(raw_stem);
        let Some(target_header) = known.get(stem) else {
            return Err(syntax(
                unit,
                line,
                format!(
                    "referenced parameter `{trimmed}` stems from `{stem}`, which is not registered or known"
                ),
            ));
        };
        if let Some(target_enum) = target_header.enums.get(item_name) {
            return Ok((
                ScalarType::U32,
                ValueConstraint::Symbolic {
                    type_name: Some(target_enum.name.clone()),
                    variants: target_enum.variants.clone(),
                },
            ));
        }
        if let Some(target_param) = target_header.params.get(item_name) {
            return Ok((target_param.ty, target_param.constraint.clone()));
        }
        if let Some(target_const) = target_header.consts.get(item_name) {
            return Ok((target_const.ty, target_const.constraint.clone()));
        }
        if let Some(target_ov) = target_header.overrides.get(item_name) {
            return Ok((target_ov.ty, target_ov.constraint.clone()));
        }
        return Err(syntax(
            unit,
            line,
            format!(
                "template `{stem}` does not declare a symbolic enum, parameter, constant, or override named `{item_name}`"
            ),
        ));
    }

    if let Some((ty_tok, rest)) = trimmed.split_once(char::is_whitespace) {
        let rest = rest.trim();
        if let Some(inner) = rest
            .strip_prefix(DOMAIN_ENUM_OPEN)
            .and_then(|s| s.strip_suffix(DOMAIN_ENUM_CLOSE))
        {
            let ty = parse_scalar_type_or_err(unit, line, name, ty_tok)?;
            if !matches!(ty, ScalarType::U32 | ScalarType::I32) {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "`{name}` uses closed-domain value `enum(...)` on `{ty}`; only `u32` and `i32` support value enums"
                    ),
                ));
            }
            let mut variants: Vec<ScalarValue> = Vec::new();
            for token in inner.split(LIST_SEPARATOR).map(str::trim) {
                if token.is_empty() {
                    continue;
                }
                let val = ty.parse_value(token).map_err(|err| {
                    syntax(
                        unit,
                        line,
                        format!(
                            "`{name}` lists invalid `{ty}` literal {:?} in value enum",
                            err.actual
                        ),
                    )
                })?;
                if !variants.contains(&val) {
                    variants.push(val);
                }
            }
            if variants.is_empty() {
                return Err(syntax(
                    unit,
                    line,
                    format!("`{name}` declares an empty value `enum()` domain"),
                ));
            }
            return Ok((ty, ValueConstraint::Enum(variants)));
        }
    }

    if let Some((ty_tok, after_open)) = trimmed.split_once('(')
        && let Some(inner) = after_open.strip_suffix(')')
    {
        let ty = parse_scalar_type_or_err(unit, line, name, ty_tok.trim())?;
        if ty == ScalarType::Bool {
            return Err(syntax(
                unit,
                line,
                format!("`{name}` cannot declare a numeric range on `bool`"),
            ));
        }
        let (lo_raw, hi_raw, inclusive_max) = if let Some((lo, hi)) =
            inner.split_once(RANGE_INCLUSIVE_SEP)
        {
            (lo.trim(), hi.trim(), true)
        } else if let Some((lo, hi)) = inner.split_once(RANGE_EXCLUSIVE_SEP) {
            (lo.trim(), hi.trim(), false)
        } else {
            return Err(syntax(
                unit,
                line,
                format!("`{name}` range annotation {annotation:?} must use `lo..=hi` or `lo..hi`"),
            ));
        };
        let min = ty.parse_value(lo_raw).map_err(|err| {
            syntax(
                unit,
                line,
                format!(
                    "`{name}` range lower bound {:?} is not a valid `{ty}` literal",
                    err.actual
                ),
            )
        })?;
        let max = ty.parse_value(hi_raw).map_err(|err| {
            syntax(
                unit,
                line,
                format!(
                    "`{name}` range upper bound {:?} is not a valid `{ty}` literal",
                    err.actual
                ),
            )
        })?;
        let valid_order = if inclusive_max {
            matches!(
                min.partial_cmp(&max),
                Some(Ordering::Less | Ordering::Equal)
            )
        } else {
            matches!(min.partial_cmp(&max), Some(Ordering::Less))
        };
        if !valid_order {
            return Err(syntax(
                unit,
                line,
                format!(
                    "`{name}` range `{inner}` is empty (lower bound must not exceed upper bound)"
                ),
            ));
        }
        return Ok((
            ty,
            ValueConstraint::Range {
                min,
                max,
                inclusive_max,
            },
        ));
    }

    let ty = parse_scalar_type_or_err(unit, line, name, trimmed)?;
    Ok((ty, ValueConstraint::Unconstrained))
}

fn parse_scalar_type_or_err(
    unit: &str,
    line: usize,
    name: &str,
    token: &str,
) -> Result<ScalarType> {
    token.parse::<ScalarType>().map_err(|unknown| {
        Error::new(
            unit,
            line,
            ErrorKind::UnknownParamType {
                name: name.to_owned(),
                token: unknown.token,
                expected: ScalarType::SPELLINGS.join(DIAGNOSTIC_SEPARATOR),
            },
        )
    })
}

fn is_gpu_type_domain_token(token: &str) -> bool {
    WgslType::parse_opt(token).is_some()
        || token
            .strip_prefix(DOMAIN_STRUCT_PREFIX)
            .is_some_and(|r| r.starts_with(char::is_whitespace))
}

/// Parses a `types:` right-hand side into either a GPU [`TypeParam`] domain or a reusable
/// [`SymbolicEnum`].
pub(super) fn parse_type_or_symbolic_domain(
    unit: &str,
    line: usize,
    name: &str,
    annotation: &str,
    known: &BTreeMap<String, Header>,
) -> Result<ParsedTypeItem> {
    if let Some(inner) = annotation
        .strip_prefix(DOMAIN_ENUM_OPEN)
        .and_then(|rest| rest.strip_suffix(DOMAIN_ENUM_CLOSE))
    {
        let tokens: Vec<&str> = inner
            .split(LIST_SEPARATOR)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(Error::new(
                unit,
                line,
                ErrorKind::EmptyTypeDomain {
                    name: name.to_owned(),
                },
            ));
        }
        // When every token is `PascalCase` and none is a built-in `WgslType` or `struct <Ident>`,
        // parse as a symbolic enum so reserved variants (`Default`, `Array`) raise `ReservedName`.
        if tokens
            .iter()
            .all(|t| !is_gpu_type_domain_token(t) && Case::Pascal.matches(t))
        {
            return parse_symbolic_variant_list(unit, line, name, inner)
                .map(ParsedTypeItem::Symbolic);
        }

        let mut variants = Vec::new();
        let mut struct_variants: Vec<String> = Vec::new();
        for token in tokens {
            if let Some(after_kw) = token.strip_prefix(DOMAIN_STRUCT_PREFIX)
                && after_kw.starts_with(char::is_whitespace)
            {
                let struct_name = after_kw.trim();
                if struct_name == name {
                    return Err(syntax(
                        unit,
                        line,
                        format!(
                            "type parameter `{name}` cannot include self-referential `struct {struct_name}` in its domain"
                        ),
                    ));
                }
                if !names::is_identifier(struct_name)
                    || names::is_reserved(struct_name)
                    || crate::wesl::is_forbidden_feature_ident(struct_name)
                {
                    return Err(Error::new(
                        unit,
                        line,
                        ErrorKind::UnknownDomainType {
                            name: name.to_owned(),
                            token: token.to_owned(),
                        },
                    ));
                }
                if !struct_variants.iter().any(|s| s == struct_name) {
                    struct_variants.push(struct_name.to_owned());
                }
                continue;
            }
            let variant = token.parse::<WgslType>().map_err(|unknown| {
                Error::new(
                    unit,
                    line,
                    ErrorKind::UnknownDomainType {
                        name: name.to_owned(),
                        token: unknown.token,
                    },
                )
            })?;
            if !variants.contains(&variant) {
                variants.push(variant);
            }
        }
        let mut seen_rust_variants: BTreeMap<String, String> = BTreeMap::new();
        for &v in &variants {
            seen_rust_variants.insert(v.rust_variant_ident().to_owned(), v.as_str().to_owned());
        }
        for st in &struct_variants {
            let rust_id = TypeBinding::Struct(st.clone()).rust_variant_ident();
            if let Some(prev_src) =
                seen_rust_variants.insert(rust_id.clone(), format!("struct {st}"))
            {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "type parameter `{name}` domain items `{prev_src}` and `struct {st}` collide on generated Rust enum variant `{name}::{rust_id}`"
                    ),
                ));
            }
        }
        return Ok(ParsedTypeItem::GpuType(variants, struct_variants));
    }

    if let Some((raw_stem, type_name)) = super::reload::split_cross_template_ref(annotation) {
        let stem = include_stem(raw_stem);
        if let Some(target_header) = known.get(stem) {
            if let Some(target_type) = target_header.types.get(type_name) {
                return Ok(ParsedTypeItem::GpuType(
                    target_type.variants.clone(),
                    target_type.struct_variants.clone(),
                ));
            }
            if let Some(target_enum) = target_header.enums.get(type_name) {
                return Ok(ParsedTypeItem::Symbolic(target_enum.variants.clone()));
            }
            return Err(syntax(
                unit,
                line,
                format!("template `{stem}` does not declare a type or enum named `{type_name}`"),
            ));
        }
        return Err(syntax(
            unit,
            line,
            format!(
                "referenced type `{annotation}` stems from `{stem}`, which is not registered or known"
            ),
        ));
    }

    Err(syntax(
        unit,
        line,
        format!(
            "`{name}` must declare its domain as `{DOMAIN_ENUM_OPEN}...{DOMAIN_ENUM_CLOSE}` or `<stem>.<Type>`, found {annotation:?}"
        ),
    ))
}

/// Parses a type parameter's `:= DEFAULT` (or `test-matrix:` value) and checks it is inside
/// `(variants, struct_variants)`, accepting both `struct Foo` and bare `Foo` for struct variants.
pub(super) fn parse_domain_binding_default(
    unit: &str,
    line: usize,
    name: &str,
    variants: &[WgslType],
    struct_variants: &[String],
    raw: &str,
) -> Result<TypeBinding> {
    let trimmed = raw.trim();
    let invalid = || {
        Error::new(
            unit,
            line,
            ErrorKind::InvalidDefault {
                name: name.to_owned(),
                expected: format_full_domain_enum(variants, struct_variants),
                actual: trimmed.to_owned(),
            },
        )
    };
    if let Some(after_kw) = trimmed.strip_prefix(DOMAIN_STRUCT_PREFIX)
        && after_kw.starts_with(char::is_whitespace)
    {
        let st = after_kw.trim();
        return if struct_variants.iter().any(|s| s == st) {
            Ok(TypeBinding::Struct(st.to_owned()))
        } else {
            Err(invalid())
        };
    }
    if struct_variants.iter().any(|s| s == trimmed) {
        return Ok(TypeBinding::Struct(trimmed.to_owned()));
    }
    let default = trimmed.parse::<WgslType>().map_err(|_e| invalid())?;
    if variants.contains(&default) {
        Ok(TypeBinding::Builtin(default))
    } else {
        Err(invalid())
    }
}
