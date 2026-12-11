//! Binding a caller's arguments against a unit's declarations.
//!
//! Every unit — the entry point and each `//!include` — is bound independently. A unit
//! sees exactly the arguments its caller passed plus its own defaults, and nothing else;
//! `md-tmpl` calls this explicit passing, and it is what stops a fragment from silently
//! depending on whichever kernel happened to include it first.
//!
//! Binding is where three of the four ways to get parameters wrong are caught: a
//! declaration with no default that nobody passed ([`ErrorKind::MissingBinding`]), an
//! argument the unit does not declare ([`ErrorKind::UnknownBinding`]), and an argument of
//! the wrong kind, type, or domain ([`ErrorKind::BindingKindMismatch`],
//! [`ErrorKind::ValueTypeMismatch`], [`ErrorKind::TypeNotInDomain`]). The fourth — a
//! declaration nobody uses — is caught by [`crate::header::Unreferenced`] during the body
//! walk.

use std::{borrow::Cow, collections::BTreeMap};

use crate::{
    condition::{Bindings, Resolution},
    error::{Error, ErrorKind, Result},
    header::Header,
    param::{ScalarType, ScalarValue, WgslType},
    placeholder::render_names,
    synth::{Declaration, Prologue},
};

/// Separates a name from its value in the cache key that deduplicates include expansions.
const SIGNATURE_ASSIGN: char = '=';

/// Terminates one entry in that cache key.
const SIGNATURE_END: char = ';';

/// The arguments a caller passes to one unit.
///
/// Types and values are separate namespaces here for the same reason they are separate
/// frontmatter sections: a type parameter is bound to a [`WgslType`] and a value
/// parameter to a [`ScalarValue`], and no conversion between them is ever meaningful.
///
/// Names are borrowed — from the `'static` constants a generated `Params::template`
/// passes, or from the `//!include` line that bound them — so binding copies nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Arguments<'a> {
    /// Built-in bindings for `types:` declarations.
    pub(crate) types: BTreeMap<Cow<'a, str>, WgslType>,
    /// User-defined struct bindings for `types:` declarations.
    pub(crate) struct_types: BTreeMap<Cow<'a, str>, Cow<'a, str>>,
    /// Variant-name bindings for symbolic `enum(...)` `params:` declarations.
    pub(crate) enums: BTreeMap<Cow<'a, str>, Cow<'a, str>>,
    /// Bindings for scalar/numeric `params:` declarations.
    pub(crate) values: BTreeMap<Cow<'a, str>, ScalarValue>,
}

/// One resolved argument, in whichever namespace its parameter was declared.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Argument {
    /// Binds a `types:` declaration to a built-in [`WgslType`].
    Type(WgslType),
    /// Binds a `types:` declaration to a user-defined struct identifier.
    StructType(String),
    /// Binds a symbolic `enum(...)` `params:` declaration by variant name.
    Enum(String),
    /// Binds a scalar/numeric `params:` declaration.
    Value(ScalarValue),
}

impl<'a> Arguments<'a> {
    /// Records `argument` under `name`, replacing an earlier binding of the same name.
    pub(crate) fn insert(&mut self, name: impl Into<Cow<'a, str>>, argument: Argument) {
        let key = name.into();
        match argument {
            Argument::Type(ty) => {
                self.struct_types.remove(&key);
                self.types.insert(key, ty);
            }
            Argument::StructType(st) => {
                self.types.remove(&key);
                self.struct_types.insert(key, Cow::Owned(st));
            }
            Argument::Enum(variant) => {
                self.values.remove(&key);
                self.enums.insert(key, Cow::Owned(variant));
            }
            Argument::Value(value) => {
                self.enums.remove(&key);
                self.values.insert(key, value);
            }
        }
    }
}

/// The fully resolved parameters a unit's body is expanded against.
///
/// Unlike [`Arguments`], a scope is total: every declaration the unit makes has a value,
/// because binding either found one or failed. Names are borrowed from the header that
/// declared them.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Scope<'h> {
    /// Header whose declarations created this scope (used for `//!if match ...` evaluation).
    pub(crate) header: Option<&'h Header>,
    /// Resolved built-in `types:` declarations.
    pub(crate) types: BTreeMap<&'h str, WgslType>,
    /// Resolved user-defined struct `types:` declarations.
    pub(crate) struct_types: BTreeMap<&'h str, String>,
    /// Resolved symbolic `enum(...)` variant names (`params:` and `consts:`).
    pub(crate) symbolic: BTreeMap<&'h str, &'h str>,
    /// Resolved `params:` and `consts:` scalar values.
    pub(crate) values: BTreeMap<&'h str, ScalarValue>,
    /// Declared `overrides:` names mapped to their optional pipeline default (cannot appear in `//!if` / `//!assert` conditions).
    pub(crate) overrides: BTreeMap<&'h str, Option<ScalarValue>>,
}

/// A bound scope is what an `//!if` is evaluated against during expansion.
impl Bindings for Scope<'_> {
    fn resolve(&self, name: &str) -> Resolution {
        let is_symbolic = self.symbolic.contains_key(name);
        Resolution::classify_with_override(
            if is_symbolic {
                None
            } else {
                self.values.get(name).copied()
            },
            is_symbolic || self.types.contains_key(name) || self.struct_types.contains_key(name),
            self.overrides.contains_key(name),
        )
    }

    fn eval_match(&self, param: &str, variants: &[&str]) -> core::result::Result<bool, ErrorKind> {
        let Some(header) = self.header else {
            return Err(ErrorKind::UndeclaredTypeParam {
                name: param.to_owned(),
                declared: render_names(core::iter::empty::<&str>()),
            });
        };
        let subject = if let Some(&ty) = self.types.get(param) {
            crate::condition::MatchSubject::BuiltinType(ty)
        } else if let Some(st) = self.struct_types.get(param) {
            crate::condition::MatchSubject::StructType(st.as_str())
        } else if let Some(&v) = self.values.get(param) {
            crate::condition::MatchSubject::Value(v)
        } else {
            crate::condition::MatchSubject::Unbound
        };
        crate::condition::eval_match_against_header(header, param, variants, subject)
    }

    fn value_names(&self) -> impl Iterator<Item = &str> {
        self.values
            .keys()
            .copied()
            .filter(|name| !self.symbolic.contains_key(name))
    }
}

impl Scope<'_> {
    /// Renders the scope as the strings a `//!panic` or `//!assert` message can interpolate.
    pub(crate) fn panic_values(&self) -> BTreeMap<String, String> {
        let types = self
            .types
            .iter()
            .map(|(&name, ty)| (name.to_owned(), ty.as_str().to_owned()));
        let struct_types = self
            .struct_types
            .iter()
            .map(|(&name, st)| (name.to_owned(), st.clone()));
        let values = self.values.iter().map(|(&name, value)| {
            let rendered = self
                .symbolic
                .get(name)
                .map_or_else(|| value.to_wgsl_literal(), |&var| var.to_owned());
            (name.to_owned(), rendered)
        });
        let overrides = self.overrides.iter().map(|(&name, default)| {
            let rendered = default.map_or_else(
                || format!("<override {name}>"),
                ScalarValue::to_wgsl_literal,
            );
            (name.to_owned(), rendered)
        });
        types
            .chain(struct_types)
            .chain(values)
            .chain(overrides)
            .collect()
    }

    /// Builds the key that deduplicates repeated expansions of one include.
    ///
    /// Two `//!include`s of the same fragment with identical arguments expand once;
    /// with different arguments they would contribute contradictory module-scope
    /// declarations, which [`Prologue::declare`] reports.
    pub(crate) fn signature(&self) -> String {
        let mut out = String::new();
        for (name, ty) in &self.types {
            out.push_str(name);
            out.push(SIGNATURE_ASSIGN);
            out.push_str(ty.as_str());
            out.push(SIGNATURE_END);
        }
        for (name, st) in &self.struct_types {
            out.push_str(name);
            out.push(SIGNATURE_ASSIGN);
            out.push_str("struct ");
            out.push_str(st);
            out.push(SIGNATURE_END);
        }
        for (name, value) in &self.values {
            out.push_str(name);
            out.push(SIGNATURE_ASSIGN);
            out.push_str(&value.to_wgsl_literal());
            out.push(SIGNATURE_END);
        }
        out
    }
}

/// Where the arguments being bound came from, so a binding error points at the caller.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Caller<'a> {
    /// The [`crate::Template`] builder itself; there is no template line to blame, so
    /// errors fall back to the declaration they concern.
    Root,
    /// An `//!include` directive in another unit.
    Include {
        /// The unit containing the `//!include`.
        unit: &'a str,
        /// One-based line of the `//!include`.
        line: usize,
        /// The include target as written.
        target: &'a str,
    },
}

impl Caller<'_> {
    /// Attributes `kind` to the call site, falling back to a declaration in `unit`.
    fn error(&self, unit: &str, declaration_line: usize, kind: ErrorKind) -> Error {
        match *self {
            Self::Root => Error::new(unit, declaration_line, kind),
            Self::Include { unit, line, .. } => Error::new(unit, line, kind),
        }
    }

    /// Builds the "this unit does not declare that" error for the calling convention.
    fn unknown(&self, name: &str, declared: String) -> ErrorKind {
        match *self {
            Self::Root => ErrorKind::UnknownBinding {
                name: name.to_owned(),
                declared,
            },
            Self::Include { target, .. } => ErrorKind::UndeclaredIncludeBinding {
                include: target.to_owned(),
                param: name.to_owned(),
                declared,
            },
        }
    }
}

fn reject_non_type_target(
    unit: &str,
    header: &Header,
    caller: &Caller<'_>,
    name: &str,
    actual: String,
) -> Result<()> {
    if let Some(declaration) = header.params.get(name) {
        return Err(caller.error(
            unit,
            declaration.line,
            ErrorKind::BindingKindMismatch {
                name: name.to_owned(),
                expected: format!("value parameter `{}`", declaration.type_description()),
                actual,
            },
        ));
    }
    if let Some(sym) = header.enums.get(name) {
        return Err(caller.error(
            unit,
            sym.line,
            ErrorKind::BindingKindMismatch {
                name: name.to_owned(),
                expected: format!(
                    "symbolic enum type definition `{}` (bind a `params:` entry with `define_enum`)",
                    sym.domain_enum()
                ),
                actual,
            },
        ));
    }
    if let Some(c) = header.consts.get(name) {
        return Err(caller.error(
            unit,
            c.line,
            ErrorKind::BindingKindMismatch {
                name: name.to_owned(),
                expected: format!("immutable `consts:` constant `{}`", c.type_description()),
                actual,
            },
        ));
    }
    if let Some(ov) = header.overrides.get(name) {
        return Err(caller.error(
            unit,
            ov.line,
            ErrorKind::BindingKindMismatch {
                name: name.to_owned(),
                expected: format!("pipeline override `{}`", ov.ty),
                actual,
            },
        ));
    }
    if !header.types.contains_key(name) {
        return Err(caller.error(
            unit,
            header.end_line,
            caller.unknown(name, render_names(header.caller_param_names())),
        ));
    }
    Ok(())
}

/// Rejects undeclared bindings and bindings passed through the wrong namespace.
fn validate_argument_namespaces(
    unit: &str,
    header: &Header,
    arguments: &Arguments<'_>,
    caller: &Caller<'_>,
) -> Result<()> {
    for (name, &ty) in &arguments.types {
        reject_non_type_target(
            unit,
            header,
            caller,
            name.as_ref(),
            format!("the type `{ty}`"),
        )?;
    }
    for (name, st) in &arguments.struct_types {
        reject_non_type_target(
            unit,
            header,
            caller,
            name.as_ref(),
            format!("the struct type `{st}`"),
        )?;
    }

    for (name, variant) in &arguments.enums {
        if let Some(sym) = header.enums.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                sym.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!(
                        "symbolic enum type `{}` (bind the `params:` entry instead)",
                        sym.domain_enum()
                    ),
                    actual: format!("enum variant `{variant}`"),
                },
            ));
        }
        if let Some(ov) = header.overrides.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                ov.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("pipeline override `{}`", ov.ty),
                    actual: format!("enum variant `{variant}`"),
                },
            ));
        }
        if let Some(declaration) = header.types.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                declaration.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("type parameter {}", declaration.domain_enum()),
                    actual: format!("enum variant `{variant}`"),
                },
            ));
        }
        if let Some(c) = header.consts.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                c.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("immutable `consts:` constant `{}`", c.type_description()),
                    actual: format!("enum variant `{variant}`"),
                },
            ));
        }
        match header.params.get(name.as_ref()) {
            Some(vp) if vp.constraint.is_symbolic() => {}
            Some(vp) => {
                return Err(caller.error(
                    unit,
                    vp.line,
                    ErrorKind::BindingKindMismatch {
                        name: name.as_ref().to_owned(),
                        expected: format!("value parameter `{}`", vp.type_description()),
                        actual: format!("symbolic enum variant `{variant}`"),
                    },
                ));
            }
            None => {
                return Err(caller.error(
                    unit,
                    header.end_line,
                    caller.unknown(name.as_ref(), render_names(header.caller_param_names())),
                ));
            }
        }
    }

    for (name, &value) in &arguments.values {
        if let Some(declaration) = header.types.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                declaration.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("type parameter {}", declaration.domain_enum()),
                    actual: format!("a value of type `{}`", value.ty()),
                },
            ));
        }
        if let Some(c) = header.consts.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                c.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("immutable `consts:` constant `{}`", c.type_description()),
                    actual: format!("a value of type `{}`", value.ty()),
                },
            ));
        }
        if let Some(ov) = header.overrides.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                ov.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("pipeline override `{}`", ov.ty),
                    actual: format!("a value of type `{}`", value.ty()),
                },
            ));
        }
        if let Some(sym) = header.enums.get(name.as_ref()) {
            return Err(caller.error(
                unit,
                sym.line,
                ErrorKind::BindingKindMismatch {
                    name: name.as_ref().to_owned(),
                    expected: format!("symbolic enum type `{}`", sym.domain_enum()),
                    actual: format!("a value of type `{}`", value.ty()),
                },
            ));
        }
        if let Some(vp) = header.params.get(name.as_ref()) {
            if vp.constraint.is_symbolic() {
                return Err(caller.error(
                    unit,
                    vp.line,
                    ErrorKind::BindingKindMismatch {
                        name: name.as_ref().to_owned(),
                        expected: format!(
                            "symbolic enum `{}` (bind with `Template::define_enum`)",
                            vp.type_description()
                        ),
                        actual: format!("a raw `{}` value", value.ty()),
                    },
                ));
            }
        } else {
            return Err(caller.error(
                unit,
                header.end_line,
                caller.unknown(name.as_ref(), render_names(header.caller_param_names())),
            ));
        }
    }

    Ok(())
}

/// Resolves `arguments` against `header`'s declarations and records the WGSL they lower to.
///
/// # Errors
///
/// Returns an [`Error`] if an argument names an undeclared parameter, crosses parameter
/// namespaces (`types:` vs `params:`), leaves a declaration without a default unbound,
/// passes a value of the wrong type or non-finite `f32`, passes a type outside its
/// declared domain, or produces a declaration that contradicts one another unit already
/// contributed.
pub(crate) fn bind<'h>(
    unit: &str,
    header: &'h Header,
    arguments: &Arguments<'_>,
    caller: &Caller<'_>,
    prologue: &mut Prologue,
) -> Result<Scope<'h>> {
    validate_argument_namespaces(unit, header, arguments, caller)?;

    let mut scope = Scope {
        header: Some(header),
        ..Scope::default()
    };

    for (name, declaration) in &header.types {
        let bound = if let Some(&ty) = arguments.types.get(name.as_str()) {
            crate::param::TypeBinding::Builtin(ty)
        } else if let Some(st) = arguments.struct_types.get(name.as_str()) {
            crate::param::TypeBinding::Struct(st.as_ref().to_owned())
        } else {
            declaration.default_binding().ok_or_else(|| {
                caller.error(
                    unit,
                    declaration.line,
                    ErrorKind::MissingBinding {
                        name: name.clone(),
                        expected: declaration.domain_enum(),
                    },
                )
            })?
        };
        if !declaration.accepts_binding(&bound) {
            return Err(caller.error(
                unit,
                declaration.line,
                ErrorKind::TypeNotInDomain {
                    name: name.clone(),
                    actual: bound.as_wgsl_str().to_owned(),
                    domain: declaration.domain(),
                },
            ));
        }
        match bound {
            crate::param::TypeBinding::Builtin(ty) => {
                prologue.declare(unit, declaration.line, name, Declaration::Alias(ty))?;
                scope.types.insert(name.as_str(), ty);
            }
            crate::param::TypeBinding::Struct(st) => {
                prologue.declare(
                    unit,
                    declaration.line,
                    name,
                    Declaration::StructAlias(st.clone()),
                )?;
                scope.struct_types.insert(name.as_str(), st);
            }
        }
    }

    for (enum_name, sym) in &header.enums {
        prologue.declare_symbolic_variants(
            unit,
            sym.line,
            enum_name,
            Some(enum_name.as_str()),
            &sym.variants,
        )?;
    }

    for (name, constant) in &header.consts {
        if let crate::param::ValueConstraint::Symbolic {
            type_name,
            variants,
        } = &constant.constraint
        {
            prologue.declare_symbolic_variants(
                unit,
                constant.line,
                name,
                type_name.as_deref(),
                variants,
            )?;
            if let Some(var_name) = constant.constraint.symbolic_variant(constant.value) {
                scope.symbolic.insert(name.as_str(), var_name);
            }
        }
        prologue.declare(
            unit,
            constant.line,
            name,
            Declaration::Const(constant.value),
        )?;
        scope.values.insert(name.as_str(), constant.value);
    }

    for (name, declaration) in &header.params {
        bind_value_param(
            unit,
            name,
            declaration,
            arguments,
            caller,
            prologue,
            &mut scope,
        )?;
    }

    for (name, ov) in &header.overrides {
        if let crate::param::ValueConstraint::Symbolic {
            type_name,
            variants,
        } = &ov.constraint
        {
            prologue.declare_symbolic_variants(
                unit,
                ov.line,
                name,
                type_name.as_deref(),
                variants,
            )?;
        }
        let glsl_fallback = match &ov.constraint {
            crate::param::ValueConstraint::Enum(vs) => vs.first().copied(),
            crate::param::ValueConstraint::Range { min, .. } => Some(*min),
            crate::param::ValueConstraint::Unconstrained
            | crate::param::ValueConstraint::Symbolic { .. } => None,
        };
        prologue.declare(
            unit,
            ov.line,
            name,
            Declaration::Override {
                id: ov.id,
                ty: ov.ty,
                default: ov.default,
                glsl_fallback,
            },
        )?;
        scope.overrides.insert(name.as_str(), ov.default);
    }

    Ok(scope)
}

/// Binds a single `params:` entry (symbolic enum or constrained scalar) into `prologue` and `scope`.
fn bind_value_param<'h>(
    unit: &str,
    name: &'h str,
    declaration: &'h crate::param::ValueParam,
    arguments: &Arguments<'_>,
    caller: &Caller<'_>,
    prologue: &mut Prologue,
    scope: &mut Scope<'h>,
) -> Result<()> {
    if let crate::param::ValueConstraint::Symbolic {
        type_name,
        variants,
    } = &declaration.constraint
    {
        let bound = if let Some(raw_variant) = arguments.enums.get(name) {
            let idx = declaration
                .constraint
                .symbolic_index(raw_variant.as_ref())
                .ok_or_else(|| {
                    caller.error(
                        unit,
                        declaration.line,
                        ErrorKind::ValueNotInDomain {
                            name: name.to_owned(),
                            actual: raw_variant.as_ref().to_owned(),
                            domain: crate::param::format_symbolic_domain(variants),
                        },
                    )
                })?;
            ScalarValue::U32(idx)
        } else {
            declaration.default.ok_or_else(|| {
                caller.error(
                    unit,
                    declaration.line,
                    ErrorKind::MissingBinding {
                        name: name.to_owned(),
                        expected: declaration.type_description(),
                    },
                )
            })?
        };
        prologue.declare_symbolic_variants(
            unit,
            declaration.line,
            name,
            type_name.as_deref(),
            variants,
        )?;
        prologue.declare(unit, declaration.line, name, Declaration::Const(bound))?;
        if let Some(var_name) = declaration.constraint.symbolic_variant(bound) {
            scope.symbolic.insert(name, var_name);
        }
        scope.values.insert(name, bound);
        return Ok(());
    }

    let bound = match arguments.values.get(name) {
        Some(&bound) => bound,
        None => declaration.default.ok_or_else(|| {
            caller.error(
                unit,
                declaration.line,
                ErrorKind::MissingBinding {
                    name: name.to_owned(),
                    expected: declaration.ty.to_string(),
                },
            )
        })?,
    };
    if bound.ty() != declaration.ty {
        return Err(caller.error(
            unit,
            declaration.line,
            ErrorKind::ValueTypeMismatch {
                name: name.to_owned(),
                expected: declaration.ty,
                actual: bound.ty(),
            },
        ));
    }
    if !bound.is_finite() {
        return Err(caller.error(
            unit,
            declaration.line,
            ErrorKind::NonFiniteValue {
                name: name.to_owned(),
                actual: match bound {
                    ScalarValue::F32(v) | ScalarValue::F16(v) => v.to_string(),
                    other => other.to_wgsl_literal(),
                },
            },
        ));
    }
    if !declaration.constraint.accepts(bound) {
        return Err(caller.error(
            unit,
            declaration.line,
            match &declaration.constraint {
                crate::param::ValueConstraint::Enum(variants) => ErrorKind::ValueNotInDomain {
                    name: name.to_owned(),
                    actual: crate::param::format_bare_scalar(bound),
                    domain: crate::param::format_value_domain(variants),
                },
                crate::param::ValueConstraint::Symbolic { variants, .. } => {
                    ErrorKind::ValueNotInDomain {
                        name: name.to_owned(),
                        actual: crate::param::format_bare_scalar(bound),
                        domain: crate::param::format_symbolic_domain(variants),
                    }
                }
                crate::param::ValueConstraint::Range {
                    min,
                    max,
                    inclusive_max,
                } => ErrorKind::ValueOutOfRange {
                    name: name.to_owned(),
                    actual: crate::param::format_bare_scalar(bound),
                    range: crate::param::ValueConstraint::format_range(*min, *max, *inclusive_max),
                },
                crate::param::ValueConstraint::Unconstrained => ErrorKind::ValueTypeMismatch {
                    name: name.to_owned(),
                    expected: declaration.ty,
                    actual: bound.ty(),
                },
            },
        ));
    }
    prologue.declare(unit, declaration.line, name, Declaration::Const(bound))?;
    scope.values.insert(name, bound);
    Ok(())
}

/// Resolves one `//!include "..." with PARAM = VALUE` right-hand side.
///
/// `VALUE` is a literal of the parameter's own type when it parses as one, and otherwise
/// a name looked up in the *calling* unit's scope — evaluated there, not in the callee,
/// which is what makes `with Scalar = Scalar` mean "forward my `Scalar`".
///
/// # Errors
///
/// Returns an [`Error`] if `param` is not declared by the include, if `value` is neither a
/// literal nor a name in `parent`, or if the name it resolves to has the wrong type.
pub(crate) fn resolve_include_argument(
    header: &Header,
    parent: &Scope<'_>,
    caller: &Caller<'_>,
    unit: &str,
    param: &str,
    value: &str,
) -> Result<Argument> {
    if let Some(declaration) = header.types.get(param) {
        if let Some(after_kw) = value
            .trim()
            .strip_prefix(crate::param::DOMAIN_STRUCT_PREFIX)
            && after_kw.starts_with(char::is_whitespace)
        {
            return Ok(Argument::StructType(after_kw.trim().to_owned()));
        }
        if let Some(ty) = WgslType::parse_opt(value) {
            return Ok(Argument::Type(ty));
        }
        if let Some(&ty) = parent.types.get(value) {
            return Ok(Argument::Type(ty));
        }
        if let Some(st) = parent.struct_types.get(value) {
            return Ok(Argument::StructType(st.clone()));
        }
        if declaration.accepts_struct(value) {
            return Ok(Argument::StructType(value.to_owned()));
        }
        return Err(unresolvable(
            caller,
            unit,
            declaration.line,
            param,
            value,
            declaration.domain_enum(),
        ));
    }

    if let Some(declaration) = header.params.get(param) {
        if let crate::param::ValueConstraint::Symbolic { variants, .. } = &declaration.constraint {
            let trimmed = value.trim();
            if let Some(&forwarded) = parent.symbolic.get(trimmed) {
                return Ok(Argument::Enum(forwarded.to_owned()));
            }
            if !parent.types.contains_key(trimmed) && !parent.struct_types.contains_key(trimmed) {
                if variants.iter().any(|v| v == trimmed) {
                    return Ok(Argument::Enum(trimmed.to_owned()));
                }
                if crate::names::Case::Pascal.matches(trimmed) {
                    return Err(caller.error(
                        unit,
                        declaration.line,
                        ErrorKind::ValueNotInDomain {
                            name: declaration.name.clone(),
                            actual: trimmed.to_owned(),
                            domain: crate::param::format_symbolic_domain(variants),
                        },
                    ));
                }
            }
            return Err(unresolvable(
                caller,
                unit,
                declaration.line,
                param,
                value,
                declaration.type_description(),
            ));
        }
        let resolved = resolve_value(declaration.ty, parent, value).ok_or_else(|| {
            unresolvable(
                caller,
                unit,
                declaration.line,
                param,
                value,
                declaration.ty.to_string(),
            )
        })?;
        return Ok(Argument::Value(resolved));
    }

    Err(caller.error(
        unit,
        header.end_line,
        caller.unknown(param, render_names(header.caller_param_names())),
    ))
}

/// Parses `value` as a `ty` literal, or looks it up as a non-symbolic `ty`-typed name in `parent`.
fn resolve_value(ty: ScalarType, parent: &Scope<'_>, value: &str) -> Option<ScalarValue> {
    match ty.parse_value(value) {
        Ok(val) => Some(val),
        Err(parse_err) => {
            tracing::trace!(
                "wgsl-tmpl: {value:?} not a literal {ty:?} ({parse_err}); checking parent scope"
            );
            if parent.symbolic.contains_key(value) {
                return None;
            }
            parent
                .values
                .get(value)
                .copied()
                .filter(|bound| bound.ty() == ty)
        }
    }
}

/// Builds the "neither a literal nor a binding in scope" error.
fn unresolvable(
    caller: &Caller<'_>,
    unit: &str,
    declaration_line: usize,
    param: &str,
    value: &str,
    expected: String,
) -> Error {
    let include = match *caller {
        Caller::Root => unit.to_owned(),
        Caller::Include { target, .. } => target.to_owned(),
    };
    caller.error(
        unit,
        declaration_line,
        ErrorKind::UnresolvableIncludeBinding {
            include,
            param: param.to_owned(),
            value: value.to_owned(),
            expected,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{Argument, Arguments, Caller, Scope, bind, resolve_include_argument};
    use crate::{
        condition::{Bindings, Resolution},
        error::ErrorKind,
        header::Header,
        param::{ScalarValue, WgslType},
        synth::Prologue,
    };

    const SOURCE: &str = "\
/*! ---
name: unit
description: d
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
--- */
alias Logit = Scalar;
const LANES: u32 = WORKGROUP_SIZE;
//!if WITH_MASK
//!endif
";

    fn header() -> Header {
        Header::parse("<test>", SOURCE).unwrap()
    }

    fn bind_with<'h>(
        header: &'h Header,
        arguments: &Arguments<'_>,
    ) -> Result<Scope<'h>, ErrorKind> {
        let mut prologue = Prologue::default();
        bind("<test>", header, arguments, &Caller::Root, &mut prologue)
            .map_err(|err| err.kind().clone())
    }

    fn complete() -> Arguments<'static> {
        let mut arguments = Arguments::default();
        arguments.insert("Scalar", Argument::Type(WgslType::F16));
        arguments.insert("WORKGROUP_SIZE", Argument::Value(ScalarValue::U32(256)));
        arguments
    }

    #[test]
    fn binds_arguments_and_falls_back_to_defaults() {
        let header = header();
        let scope = bind_with(&header, &complete()).unwrap();
        assert_eq!(scope.types["Scalar"], WgslType::F16);
        assert_eq!(scope.values["WORKGROUP_SIZE"], ScalarValue::U32(256));
        assert_eq!(scope.values["WITH_MASK"], ScalarValue::Bool(false));
        assert_eq!(
            scope.value_names().collect::<Vec<_>>(),
            ["WITH_MASK", "WORKGROUP_SIZE"]
        );
        assert_eq!(
            scope.resolve("WITH_MASK"),
            Resolution::Value(ScalarValue::Bool(false))
        );
        assert_eq!(scope.resolve("Scalar"), Resolution::TypeParam);
        assert_eq!(scope.resolve("NOPE"), Resolution::Undeclared);
        assert_eq!(
            scope.signature(),
            "Scalar=f16;WITH_MASK=false;WORKGROUP_SIZE=256u;"
        );
    }

    #[test]
    fn rejects_unpassed_unknown_and_mistyped_arguments() {
        let header = header();
        assert!(matches!(
            bind_with(&header, &Arguments::default()).unwrap_err(),
            ErrorKind::MissingBinding { name, .. } if name == "Scalar"
        ));

        let mut unknown = complete();
        unknown.insert("NOPE", Argument::Value(ScalarValue::U32(1)));
        assert!(matches!(
            bind_with(&header, &unknown).unwrap_err(),
            ErrorKind::UnknownBinding { name, .. } if name == "NOPE"
        ));

        let mut mistyped = complete();
        mistyped.insert("WORKGROUP_SIZE", Argument::Value(ScalarValue::Bool(true)));
        assert!(matches!(
            bind_with(&header, &mistyped).unwrap_err(),
            ErrorKind::ValueTypeMismatch { name, .. } if name == "WORKGROUP_SIZE"
        ));

        let mut outside = complete();
        outside.insert("Scalar", Argument::Type(WgslType::U32));
        assert!(matches!(
            bind_with(&header, &outside).unwrap_err(),
            ErrorKind::TypeNotInDomain { name, .. } if name == "Scalar"
        ));
    }

    #[test]
    fn rejects_cross_namespace_bindings_for_required_and_defaulted_params() {
        let defaulted_src = "\
/*! ---
name: unit
description: d
types:
  - Scalar = enum(f32, f16) := f32
params:
  - WORKGROUP_SIZE = u32 := 64
--- */
alias Logit = Scalar;
const LANES: u32 = WORKGROUP_SIZE;
";
        let defaulted = Header::parse("<test>", defaulted_src).unwrap();

        let mut value_for_defaulted_type = Arguments::default();
        value_for_defaulted_type.insert("Scalar", Argument::Value(ScalarValue::U32(999)));
        assert!(matches!(
            bind_with(&defaulted, &value_for_defaulted_type).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, expected, actual }
                if name == "Scalar"
                    && expected == "type parameter enum(f32, f16)"
                    && actual == "a value of type `u32`"
        ));

        let mut type_for_defaulted_value = Arguments::default();
        type_for_defaulted_value.insert("WORKGROUP_SIZE", Argument::Type(WgslType::F16));
        assert!(matches!(
            bind_with(&defaulted, &type_for_defaulted_value).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, expected, actual }
                if name == "WORKGROUP_SIZE"
                    && expected == "value parameter `u32`"
                    && actual == "the type `f16`"
        ));

        let required = header();

        let mut value_for_required_type = Arguments::default();
        value_for_required_type.insert("Scalar", Argument::Value(ScalarValue::U32(999)));
        value_for_required_type.insert("WORKGROUP_SIZE", Argument::Value(ScalarValue::U32(64)));
        assert!(matches!(
            bind_with(&required, &value_for_required_type).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, .. } if name == "Scalar"
        ));

        let mut type_for_required_value = Arguments::default();
        type_for_required_value.insert("Scalar", Argument::Type(WgslType::F32));
        type_for_required_value.insert("WORKGROUP_SIZE", Argument::Type(WgslType::F16));
        assert!(matches!(
            bind_with(&required, &type_for_required_value).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, .. } if name == "WORKGROUP_SIZE"
        ));

        let mut both_type_and_stray_value = complete();
        both_type_and_stray_value.insert("Scalar", Argument::Value(ScalarValue::U32(999)));
        assert!(matches!(
            bind_with(&required, &both_type_and_stray_value).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, .. } if name == "Scalar"
        ));

        let mut both_value_and_stray_type = complete();
        both_value_and_stray_type.insert("WORKGROUP_SIZE", Argument::Type(WgslType::F16));
        assert!(matches!(
            bind_with(&required, &both_value_and_stray_type).unwrap_err(),
            ErrorKind::BindingKindMismatch { name, .. } if name == "WORKGROUP_SIZE"
        ));
    }

    #[test]
    fn rejects_non_finite_f32_bindings() {
        let src = "\
/*! ---
name: unit
description: d
params:
  - SCALE = f32
--- */
const S: f32 = SCALE;
";
        let header = Header::parse("<test>", src).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut args = Arguments::default();
            args.insert("SCALE", Argument::Value(ScalarValue::F32(bad)));
            assert!(
                matches!(
                    bind_with(&header, &args).unwrap_err(),
                    ErrorKind::NonFiniteValue { name, .. } if name == "SCALE"
                ),
                "non-finite value {bad} must be rejected"
            );
        }
    }

    #[test]
    fn include_arguments_accept_literals_and_forwarded_names() {
        let header = header();
        let parent = bind_with(&header, &complete()).unwrap();
        let caller = Caller::Include {
            unit: "<parent>",
            line: 7,
            target: "unit",
        };
        let resolve = |param, value| {
            resolve_include_argument(&header, &parent, &caller, "unit", param, value)
        };

        assert_eq!(
            resolve("Scalar", "f32").unwrap(),
            Argument::Type(WgslType::F32)
        );
        assert_eq!(
            resolve("Scalar", "Scalar").unwrap(),
            Argument::Type(WgslType::F16)
        );
        assert_eq!(
            resolve("WORKGROUP_SIZE", "64").unwrap(),
            Argument::Value(ScalarValue::U32(64))
        );
        assert_eq!(
            resolve("WORKGROUP_SIZE", "WORKGROUP_SIZE").unwrap(),
            Argument::Value(ScalarValue::U32(256))
        );

        assert!(matches!(
            resolve("WORKGROUP_SIZE", "WITH_MASK").unwrap_err().kind(),
            ErrorKind::UnresolvableIncludeBinding { .. }
        ));
        assert!(matches!(
            resolve("NOPE", "1").unwrap_err().kind(),
            ErrorKind::UndeclaredIncludeBinding { param, .. } if param == "NOPE"
        ));
    }
}
