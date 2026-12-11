//! Build-time checking of `//!include "..." with K = V` clauses against the target
//! fragment's declarations, using only the two headers involved.
//!
//! [`crate::scope::resolve_include_argument`] does the same job at run time against a
//! bound scope. Here nothing is bound, but the *kind* and *type* of every name are known
//! from the headers, and those decide everything except the one case that genuinely
//! needs a value: a type parameter forwarded from a wider domain into a narrower one.
//! That case is rejected outright, so no run-time narrowing can ever fail.

use crate::{
    error::{Error, ErrorKind, Result},
    header::Header,
    param::{ConstParam, ScalarType, ScalarValue, TypeParam, ValueParam, WgslType},
    placeholder::render_names,
    walk::Site,
};

/// Scalar types tried, in this order, to read a bare literal for a diagnostic.
///
/// `bool` first so `true` is described as a `bool` literal; then the integer types, so
/// `64` reads as `u32` before `f32` also accepts it.
const LITERAL_TYPES: [ScalarType; 5] = [
    ScalarType::Bool,
    ScalarType::U32,
    ScalarType::I32,
    ScalarType::F32,
    ScalarType::F16,
];

/// What the right-hand side of a `with K = V` is, read against the including unit.
enum Supplied<'h> {
    /// A WGSL type name such as `f16`.
    TypeLiteral(WgslType),
    /// A literal of some scalar type such as `64` or `true`.
    Literal(ScalarValue),
    /// A `types:` declaration of the including unit, forwarded by name.
    CallerType(&'h TypeParam),
    /// A `params:` declaration of the including unit, forwarded by name.
    CallerValue(&'h ValueParam),
    /// A `consts:` declaration of the including unit, forwarded by name.
    CallerConst(&'h ConstParam),
    /// Nothing the including unit declares and no literal at all.
    Undeclared,
}

impl<'h> Supplied<'h> {
    /// Classifies `value` against `caller`'s declarations.
    fn classify(caller: &'h Header, value: &str) -> Self {
        match value.parse::<WgslType>() {
            Ok(ty) => return Self::TypeLiteral(ty),
            Err(err) => {
                tracing::trace!("wgsl-tmpl: {value:?} is not a WgslType literal ({err:?})");
            }
        }
        for ty in LITERAL_TYPES {
            match ty.parse_value(value) {
                Ok(literal) => return Self::Literal(literal),
                Err(err) => {
                    tracing::trace!("wgsl-tmpl: {value:?} did not match {ty:?} literal ({err:?})");
                }
            }
        }
        if let Some(declaration) = caller.types.get(value) {
            return Self::CallerType(declaration);
        }
        if let Some(declaration) = caller.params.get(value) {
            return Self::CallerValue(declaration);
        }
        if let Some(constant) = caller.consts.get(value) {
            return Self::CallerConst(constant);
        }
        Self::Undeclared
    }

    /// Describes what was supplied, for the `found` side of a mismatch diagnostic.
    fn describe(&self, value: &str) -> String {
        match self {
            Self::TypeLiteral(ty) => format!("the type `{ty}`"),
            Self::Literal(literal) => format!("the {} literal `{value}`", literal.ty()),
            Self::CallerType(declaration) => {
                format!(
                    "`{value}`, a type parameter over {}",
                    declaration.domain_enum()
                )
            }
            Self::CallerValue(declaration) => {
                format!(
                    "`{value}`, a {} value parameter",
                    declaration.type_description()
                )
            }
            Self::CallerConst(constant) => {
                format!("`{value}`, a {} constant", constant.type_description())
            }
            Self::Undeclared => format!("`{value}`"),
        }
    }
}

/// Checks every binding of one `//!include` line, then that nothing required is missing.
///
/// `caller` is the unit containing the `//!include`; `fragment` is the target's header.
///
/// # Errors
///
/// Returns [`ErrorKind::UndeclaredIncludeBinding`] for a `K` the fragment does not
/// declare, [`ErrorKind::UnresolvableIncludeBinding`] for a `V` that is neither a literal
/// nor a declaration of the caller, [`ErrorKind::TypeNotInDomain`] for a type name outside
/// `K`'s domain, [`ErrorKind::IncludeBindingMismatch`] for a `V` of the wrong kind, type,
/// or domain, and [`ErrorKind::MissingBinding`] for a required declaration the clause
/// leaves out. All are attributed to the `//!include` line.
pub(crate) fn check_include_bindings(
    at: Site<'_>,
    target: &str,
    caller: &Header,
    fragment: &Header,
    bindings: &[(&str, &str)],
) -> Result<()> {
    for (idx, &(param, value)) in bindings.iter().enumerate() {
        if bindings
            .get(..idx)
            .is_some_and(|prev| prev.iter().any(|&(seen, _)| seen == param))
        {
            return Err(at.error(ErrorKind::DuplicateIncludeBinding {
                include: target.to_owned(),
                param: param.to_owned(),
            }));
        }
        if let Some(declaration) = fragment.types.get(param) {
            check_type_binding(at, target, caller, declaration, value)?;
        } else if let Some(declaration) = fragment.params.get(param) {
            check_value_binding(at, target, caller, declaration, value)?;
        } else {
            return Err(at.error(ErrorKind::UndeclaredIncludeBinding {
                include: target.to_owned(),
                param: param.to_owned(),
                declared: render_names(fragment.caller_param_names()),
            }));
        }
    }
    check_required(at, fragment, bindings)
}

/// Checks `with <TypeParam> = value`.
fn check_type_binding(
    at: Site<'_>,
    target: &str,
    caller: &Header,
    declaration: &TypeParam,
    value: &str,
) -> Result<()> {
    let trimmed = value.trim();
    if let Some(after_kw) = trimmed.strip_prefix(crate::param::DOMAIN_STRUCT_PREFIX)
        && after_kw.starts_with(char::is_whitespace)
    {
        let st = after_kw.trim();
        return if declaration.accepts_struct(st) {
            Ok(())
        } else {
            Err(at.error(ErrorKind::TypeNotInDomain {
                name: declaration.name.clone(),
                actual: st.to_owned(),
                domain: declaration.domain(),
            }))
        };
    }
    let supplied = Supplied::classify(caller, trimmed);
    match supplied {
        Supplied::TypeLiteral(ty) if declaration.accepts(ty) => Ok(()),
        Supplied::TypeLiteral(ty) => Err(at.error(ErrorKind::TypeNotInDomain {
            name: declaration.name.clone(),
            actual: ty.as_str().to_owned(),
            domain: declaration.domain(),
        })),
        Supplied::CallerType(forwarded) if forwarded.is_subset_of(declaration) => Ok(()),
        Supplied::Undeclared if declaration.accepts_struct(trimmed) => Ok(()),
        Supplied::Undeclared => Err(unresolvable(
            at,
            target,
            &declaration.name,
            value,
            declaration.domain_enum(),
        )),
        Supplied::CallerType(_)
        | Supplied::Literal(_)
        | Supplied::CallerValue(_)
        | Supplied::CallerConst(_) => Err(mismatch(
            at,
            target,
            &declaration.name,
            declaration.domain_enum(),
            supplied.describe(value),
        )),
    }
}

/// Checks `with <VALUE_PARAM> = value`.
fn check_value_binding(
    at: Site<'_>,
    target: &str,
    caller: &Header,
    declaration: &ValueParam,
    value: &str,
) -> Result<()> {
    let trimmed = value.trim();
    if let crate::param::ValueConstraint::Symbolic { variants, .. } = &declaration.constraint {
        let supplied = Supplied::classify(caller, trimmed);
        return match supplied {
            Supplied::CallerValue(forwarded)
                if forwarded.constraint.is_subset_of(&declaration.constraint) =>
            {
                Ok(())
            }
            Supplied::CallerConst(constant) => match constant.symbolic_variant() {
                Some(v) if variants.iter().any(|d| d == v) => Ok(()),
                Some(v) => Err(at.error(ErrorKind::ValueNotInDomain {
                    name: declaration.name.clone(),
                    actual: v.to_owned(),
                    domain: crate::param::format_symbolic_domain(variants),
                })),
                None => Err(mismatch(
                    at,
                    target,
                    &declaration.name,
                    declaration.type_description(),
                    supplied.describe(value),
                )),
            },
            Supplied::Undeclared if variants.iter().any(|v| v == trimmed) => Ok(()),
            Supplied::Undeclared if crate::names::Case::Pascal.matches(trimmed) => {
                Err(at.error(ErrorKind::ValueNotInDomain {
                    name: declaration.name.clone(),
                    actual: trimmed.to_owned(),
                    domain: crate::param::format_symbolic_domain(variants),
                }))
            }
            Supplied::Undeclared => Err(unresolvable(
                at,
                target,
                &declaration.name,
                value,
                declaration.type_description(),
            )),
            Supplied::CallerValue(_)
            | Supplied::CallerType(_)
            | Supplied::TypeLiteral(_)
            | Supplied::Literal(_) => Err(mismatch(
                at,
                target,
                &declaration.name,
                declaration.type_description(),
                supplied.describe(value),
            )),
        };
    }

    match declaration.ty.parse_value(trimmed) {
        Ok(parsed) => {
            if declaration.constraint.accepts(parsed) {
                return Ok(());
            }
            return Err(at.error(match &declaration.constraint {
                crate::param::ValueConstraint::Enum(variants) => ErrorKind::ValueNotInDomain {
                    name: declaration.name.clone(),
                    actual: crate::param::format_bare_scalar(parsed),
                    domain: crate::param::format_value_domain(variants),
                },
                crate::param::ValueConstraint::Range {
                    min,
                    max,
                    inclusive_max,
                } => ErrorKind::ValueOutOfRange {
                    name: declaration.name.clone(),
                    actual: crate::param::format_bare_scalar(parsed),
                    range: crate::param::ValueConstraint::format_range(*min, *max, *inclusive_max),
                },
                crate::param::ValueConstraint::Unconstrained
                | crate::param::ValueConstraint::Symbolic { .. } => {
                    ErrorKind::IncludeBindingMismatch {
                        include: target.to_owned(),
                        param: declaration.name.clone(),
                        expected: declaration.type_description(),
                        found: format!("`{value}`"),
                    }
                }
            }));
        }
        Err(parse_err) => {
            tracing::trace!(
                param = declaration.name,
                value,
                error = ?parse_err,
                "wgsl-tmpl: value binding did not parse as declared literal type; classifying against caller header"
            );
        }
    }
    let supplied = Supplied::classify(caller, trimmed);
    match supplied {
        Supplied::CallerValue(forwarded)
            if forwarded.ty == declaration.ty
                && !forwarded.constraint.is_symbolic()
                && forwarded.constraint.is_subset_of(&declaration.constraint) =>
        {
            Ok(())
        }
        Supplied::CallerConst(constant)
            if constant.ty == declaration.ty
                && !constant.constraint.is_symbolic()
                && declaration.constraint.accepts(constant.value) =>
        {
            Ok(())
        }
        Supplied::Undeclared => Err(unresolvable(
            at,
            target,
            &declaration.name,
            value,
            declaration.type_description(),
        )),
        Supplied::CallerValue(_)
        | Supplied::CallerConst(_)
        | Supplied::CallerType(_)
        | Supplied::TypeLiteral(_)
        | Supplied::Literal(_) => Err(mismatch(
            at,
            target,
            &declaration.name,
            declaration.type_description(),
            supplied.describe(value),
        )),
    }
}

/// Requires every fragment declaration without a default to appear in the clause.
fn check_required(at: Site<'_>, fragment: &Header, bindings: &[(&str, &str)]) -> Result<()> {
    let bound = |name: &str| bindings.iter().any(|&(param, _value)| param == name);
    for (name, declaration) in &fragment.types {
        if declaration.default_binding().is_none() && !bound(name) {
            return Err(at.error(ErrorKind::MissingBinding {
                name: name.clone(),
                expected: declaration.domain_enum(),
            }));
        }
    }
    for (name, declaration) in &fragment.params {
        if declaration.default.is_none() && !bound(name) {
            return Err(at.error(ErrorKind::MissingBinding {
                name: name.clone(),
                expected: declaration.ty.to_string(),
            }));
        }
    }
    Ok(())
}

/// Builds the "neither a literal nor a declaration of the caller" error.
fn unresolvable(at: Site<'_>, target: &str, param: &str, value: &str, expected: String) -> Error {
    at.error(ErrorKind::UnresolvableIncludeBinding {
        include: target.to_owned(),
        param: param.to_owned(),
        value: value.to_owned(),
        expected,
    })
}

/// Builds the "declared by the caller, but cannot fit" error.
fn mismatch(at: Site<'_>, target: &str, param: &str, expected: String, found: String) -> Error {
    at.error(ErrorKind::IncludeBindingMismatch {
        include: target.to_owned(),
        param: param.to_owned(),
        expected,
        found,
    })
}

#[cfg(test)]
mod tests {
    use super::check_include_bindings;
    use crate::{error::ErrorKind, header::Header, walk::Site};

    const CALLER: &str = "\
/*! ---
name: caller
description: d
types:
  - Scalar = enum(f32, f16)
  - Wide = enum(f32, f16, i32)
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
--- */
";

    const FRAGMENT: &str = "\
/*! ---
name: fragment
description: d
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - WITH_RMS = bool := false
--- */
";

    fn check(bindings: &[(&str, &str)]) -> Result<(), ErrorKind> {
        let caller = Header::parse("caller.tmpl.wgsl", CALLER).unwrap();
        let fragment = Header::parse("fragment.tmpl.wgsl", FRAGMENT).unwrap();
        let at = Site {
            unit: "caller.tmpl.wgsl",
            line: 11,
        };
        check_include_bindings(at, "fragment", &caller, &fragment, bindings)
            .map_err(|err| err.kind().clone())
    }

    #[test]
    fn accepts_literals_and_forwarded_names_of_the_right_shape() {
        check(&[("Scalar", "f16"), ("WORKGROUP_SIZE", "64")]).unwrap();
        check(&[("Scalar", "Scalar"), ("WORKGROUP_SIZE", "WORKGROUP_SIZE")]).unwrap();
        check(&[
            ("Scalar", "Scalar"),
            ("WORKGROUP_SIZE", "256u"),
            ("WITH_RMS", "WITH_MASK"),
        ])
        .unwrap();
        check(&[
            ("Scalar", "Scalar"),
            ("WORKGROUP_SIZE", "256u"),
            ("WITH_RMS", "true"),
        ])
        .unwrap();
    }

    #[test]
    fn requires_every_declaration_without_a_default() {
        assert!(matches!(
            check(&[("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::MissingBinding { name, expected } if name == "Scalar" && expected == "enum(f32, f16)"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32")]).unwrap_err(),
            ErrorKind::MissingBinding { name, expected } if name == "WORKGROUP_SIZE" && expected == "u32"
        ));
    }

    #[test]
    fn rejects_undeclared_and_unresolvable_bindings() {
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "64"), ("NOPE", "1")]).unwrap_err(),
            ErrorKind::UndeclaredIncludeBinding { param, .. } if param == "NOPE"
        ));
        assert!(matches!(
            check(&[
                ("Scalar", "f32"),
                ("Scalar", "f16"),
                ("WORKGROUP_SIZE", "64"),
            ])
            .unwrap_err(),
            ErrorKind::DuplicateIncludeBinding { include, param }
                if include == "fragment" && param == "Scalar"
        ));
        assert!(matches!(
            check(&[("Scalar", "Elem"), ("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::UnresolvableIncludeBinding { param, value, .. }
                if param == "Scalar" && value == "Elem"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "LANES")]).unwrap_err(),
            ErrorKind::UnresolvableIncludeBinding { param, value, .. }
                if param == "WORKGROUP_SIZE" && value == "LANES"
        ));
    }

    #[test]
    fn rejects_values_of_the_wrong_kind_type_or_domain() {
        assert!(matches!(
            check(&[("Scalar", "Wide"), ("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, expected, found, .. }
                if param == "Scalar"
                    && expected == "enum(f32, f16)"
                    && found == "`Wide`, a type parameter over enum(f32, f16, i32)"
        ));
        assert!(matches!(
            check(&[("Scalar", "u32"), ("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::TypeNotInDomain { name, actual, .. } if name == "Scalar" && actual == "u32"
        ));
        assert!(matches!(
            check(&[("Scalar", "64"), ("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "Scalar" && found == "the u32 literal `64`"
        ));
        assert!(matches!(
            check(&[("Scalar", "WORKGROUP_SIZE"), ("WORKGROUP_SIZE", "64")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "Scalar" && found == "`WORKGROUP_SIZE`, a u32 value parameter"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "WITH_MASK")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, expected, found, .. }
                if param == "WORKGROUP_SIZE"
                    && expected == "u32"
                    && found == "`WITH_MASK`, a bool value parameter"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "true")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "WORKGROUP_SIZE" && found == "the bool literal `true`"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "-1")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "WORKGROUP_SIZE" && found == "the i32 literal `-1`"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "Scalar")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "WORKGROUP_SIZE" && found == "`Scalar`, a type parameter over enum(f32, f16)"
        ));
        assert!(matches!(
            check(&[("Scalar", "f32"), ("WORKGROUP_SIZE", "f32")]).unwrap_err(),
            ErrorKind::IncludeBindingMismatch { param, found, .. }
                if param == "WORKGROUP_SIZE" && found == "the type `f32`"
        ));
    }
}
