//! Pre-typed, constant-folded condition IR for [`super::CompiledTemplate`].
//!
//! Converts a parsed [`Condition`] (after validating it against a [`Header`]) into an owned,
//! `Send + Sync + 'static` tree where every numeric/boolean literal is pre-parsed into a
//! [`ScalarValue`], every `consts:` reference is folded to its constant value, and every inline
//! `match PARAM case A | B` is lowered into an `O(1)` [`WgslTypeSet`] / discriminant test.

use crate::{
    condition::{ArithOp, Comparison, Condition, apply_arith_display},
    error::ErrorKind,
    header::Header,
    param::{
        DOMAIN_STRUCT_PREFIX, ScalarType, ScalarValue, ValueConstraint, WgslType, WgslTypeSet,
        format_full_domain, format_symbolic_domain, format_value_domain,
    },
    placeholder::render_names,
    scope::Scope,
};

/// Pre-resolved `match PARAM case A | B` predicate.
#[derive(Debug, Clone)]
pub(super) enum CompiledMatch {
    /// Folded at compile time when `PARAM` is an immutable `consts:` symbolic or integer enum.
    Constant(bool),
    /// Match over a `types:` parameter: `O(1)` bitset check for built-ins plus optional structs.
    Type {
        param: Box<str>,
        builtins: WgslTypeSet,
        structs: Box<[Box<str>]>,
    },
    /// Match over a `params:` integer `enum(...)`.
    Value {
        param: Box<str>,
        values: Box<[ScalarValue]>,
    },
    /// Match over a `params:` symbolic unit `enum(...)`, comparing `u32` discriminant indices.
    Symbolic {
        param: Box<str>,
        discriminants: Box<[u32]>,
    },
}

impl CompiledMatch {
    pub(super) fn eval(&self, scope: &Scope<'_>) -> bool {
        match self {
            Self::Constant(v) => *v,
            Self::Type {
                param,
                builtins,
                structs,
            } => {
                if let Some(&ty) = scope.types.get(param.as_ref()) {
                    return builtins.contains(ty);
                }
                if let Some(st) = scope.struct_types.get(param.as_ref()) {
                    return structs.iter().any(|cand| cand.as_ref() == st.as_str());
                }
                false
            }
            Self::Value { param, values } => scope
                .values
                .get(param.as_ref())
                .is_some_and(|bound| values.contains(bound)),
            Self::Symbolic {
                param,
                discriminants,
            } => matches!(
                scope.values.get(param.as_ref()),
                Some(ScalarValue::U32(d)) if discriminants.contains(d)
            ),
        }
    }
}

/// Type-checked, literal-preparsed boolean/arithmetic condition node.
#[derive(Debug, Clone)]
pub(super) enum CompiledCond {
    /// Constant scalar or boolean (folded from a literal or frontmatter `consts:`).
    Const(ScalarValue),
    /// Live runtime `params:` lookup (with known `ScalarType`).
    Param { name: Box<str>, ty: ScalarType },
    /// Pre-resolved `match PARAM case ...`.
    Match(CompiledMatch),
    /// Logical negation (`!inner`).
    Not(Box<Self>),
    /// Short-circuiting logical conjunction (`left && right`).
    And(Box<Self>, Box<Self>),
    /// Short-circuiting logical disjunction (`left || right`).
    Or(Box<Self>, Box<Self>),
    /// Binary arithmetic (`+`, `-`, `*`, `/`, `%`), retaining display text for `DivisionByZero`.
    Arith {
        op: ArithOp,
        left: Box<Self>,
        right: Box<Self>,
        display: Box<str>,
    },
    /// Binary comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`).
    Compare {
        op: Comparison,
        left: Box<Self>,
        right: Box<Self>,
    },
}

impl CompiledCond {
    /// Type-checks `cond` against `header` and lowers it into a [`CompiledCond`], folding pure
    /// constant sub-expressions immediately.
    pub(super) fn compile(cond: &Condition<'_>, header: &Header) -> Result<Self, ErrorKind> {
        // Run the canonical type-checker first so every diagnostic matches `walk` verbatim.
        cond.check(header)?;
        Self::lower(cond, header, None)
    }

    fn lower(
        cond: &Condition<'_>,
        header: &Header,
        expected_ty: Option<ScalarType>,
    ) -> Result<Self, ErrorKind> {
        match cond {
            Condition::Param(name) => {
                if let Some(c) = header.consts.get(*name) {
                    return Ok(Self::Const(c.value));
                }
                if let Some(p) = header.params.get(*name) {
                    return Ok(Self::Param {
                        name: (*name).into(),
                        ty: p.ty,
                    });
                }
                Err(ErrorKind::UndeclaredConditionParam {
                    name: (*name).to_owned(),
                    declared: String::new(),
                })
            }
            Condition::Literal(raw) => {
                let Some(ty) = expected_ty else {
                    return Err(ErrorKind::ConstantCondition {
                        literal: (*raw).to_owned(),
                    });
                };
                let parsed =
                    ty.parse_value(raw)
                        .map_err(|_err| ErrorKind::ConditionLiteralMismatch {
                            literal: (*raw).to_owned(),
                            expected: ty,
                            other: String::new(),
                        })?;
                Ok(Self::Const(parsed))
            }
            Condition::Match { param, variants } => {
                let cm = compile_match(header, param, variants)?;
                if let CompiledMatch::Constant(b) = cm {
                    Ok(Self::Const(ScalarValue::Bool(b)))
                } else {
                    Ok(Self::Match(cm))
                }
            }
            Condition::Not(inner) => {
                let sub = Self::lower(inner, header, None)?;
                if let Self::Const(v) = sub {
                    Ok(Self::Const(ScalarValue::Bool(!v.is_truthy())))
                } else {
                    Ok(Self::Not(Box::new(sub)))
                }
            }
            Condition::And(lhs, rhs) => {
                let l = Self::lower(lhs, header, None)?;
                let r = Self::lower(rhs, header, None)?;
                match (&l, &r) {
                    (Self::Const(lv), _) if !lv.is_truthy() => {
                        Ok(Self::Const(ScalarValue::Bool(false)))
                    }
                    (Self::Const(lv), Self::Const(rv)) => Ok(Self::Const(ScalarValue::Bool(
                        lv.is_truthy() && rv.is_truthy(),
                    ))),
                    (Self::Const(_), _) => Ok(r),
                    _ => Ok(Self::And(Box::new(l), Box::new(r))),
                }
            }
            Condition::Or(lhs, rhs) => {
                let l = Self::lower(lhs, header, None)?;
                let r = Self::lower(rhs, header, None)?;
                match (&l, &r) {
                    (Self::Const(lv), _) if lv.is_truthy() => {
                        Ok(Self::Const(ScalarValue::Bool(true)))
                    }
                    (Self::Const(lv), Self::Const(rv)) => Ok(Self::Const(ScalarValue::Bool(
                        lv.is_truthy() || rv.is_truthy(),
                    ))),
                    (Self::Const(_), _) => Ok(r),
                    _ => Ok(Self::Or(Box::new(l), Box::new(r))),
                }
            }
            Condition::Arith { op, left, right } => {
                let pair_ty = infer_operand_type(left, header)
                    .or_else(|| infer_operand_type(right, header))
                    .or(expected_ty);
                let l = Self::lower(left, header, pair_ty)?;
                let r = Self::lower(right, header, pair_ty)?;
                let display = cond.to_string();
                if let (Self::Const(lv), Self::Const(rv)) = (&l, &r) {
                    match apply_arith_display(*op, *lv, *rv, &display) {
                        Ok(folded) => return Ok(Self::Const(folded)),
                        Err(err) => {
                            // Keep non-literal constant division-by-zero deferred to runtime so
                            // `DENOM != 0 && 16 / DENOM == 4` short-circuits cleanly when `DENOM := 0`.
                            let expr_text = display.as_str();
                            tracing::trace!(
                                expr = %expr_text,
                                error = %err,
                                "deferring constant div/rem failure to short-circuited runtime node"
                            );
                        }
                    }
                }
                Ok(Self::Arith {
                    op: *op,
                    left: Box::new(l),
                    right: Box::new(r),
                    display: display.into_boxed_str(),
                })
            }
            Condition::Compare { op, left, right } => {
                let pair_ty =
                    infer_operand_type(left, header).or_else(|| infer_operand_type(right, header));
                let l = Self::lower(left, header, pair_ty)?;
                let r = Self::lower(right, header, pair_ty)?;
                if let (Self::Const(lv), Self::Const(rv)) = (&l, &r) {
                    return Ok(Self::Const(ScalarValue::Bool(op.holds(lv.partial_cmp(rv)))));
                }
                Ok(Self::Compare {
                    op: *op,
                    left: Box::new(l),
                    right: Box::new(r),
                })
            }
        }
    }

    /// Evaluates this condition to a boolean against a bound [`Scope`].
    pub(super) fn eval_bool(&self, scope: &Scope<'_>) -> Result<bool, ErrorKind> {
        self.eval_value(scope).map(ScalarValue::is_truthy)
    }

    fn eval_value(&self, scope: &Scope<'_>) -> Result<ScalarValue, ErrorKind> {
        match self {
            Self::Const(v) => Ok(*v),
            Self::Param { name, ty } => Ok(scope
                .values
                .get(name.as_ref())
                .copied()
                .unwrap_or_else(|| ty.witness())),
            Self::Match(m) => Ok(ScalarValue::Bool(m.eval(scope))),
            Self::Not(inner) => Ok(ScalarValue::Bool(!inner.eval_value(scope)?.is_truthy())),
            Self::And(lhs, rhs) => {
                if !lhs.eval_value(scope)?.is_truthy() {
                    return Ok(ScalarValue::Bool(false));
                }
                Ok(ScalarValue::Bool(rhs.eval_value(scope)?.is_truthy()))
            }
            Self::Or(lhs, rhs) => {
                if lhs.eval_value(scope)?.is_truthy() {
                    return Ok(ScalarValue::Bool(true));
                }
                Ok(ScalarValue::Bool(rhs.eval_value(scope)?.is_truthy()))
            }
            Self::Arith {
                op,
                left,
                right,
                display,
            } => {
                let lv = left.eval_value(scope)?;
                let rv = right.eval_value(scope)?;
                apply_arith_display(*op, lv, rv, &display.as_ref())
            }
            Self::Compare { op, left, right } => {
                let lv = left.eval_value(scope)?;
                let rv = right.eval_value(scope)?;
                Ok(ScalarValue::Bool(op.holds(lv.partial_cmp(&rv))))
            }
        }
    }
}

/// Infers the concrete [`ScalarType`] of a non-literal condition sub-expression.
fn infer_operand_type(cond: &Condition<'_>, header: &Header) -> Option<ScalarType> {
    match cond {
        Condition::Param(name) => header
            .params
            .get(*name)
            .map(|p| p.ty)
            .or_else(|| header.consts.get(*name).map(|c| c.ty)),
        Condition::Match { .. }
        | Condition::Not(_)
        | Condition::And(_, _)
        | Condition::Or(_, _)
        | Condition::Compare { .. } => Some(ScalarType::Bool),
        Condition::Arith { left, right, .. } => {
            infer_operand_type(left, header).or_else(|| infer_operand_type(right, header))
        }
        Condition::Literal(_) => None,
    }
}

/// Pre-resolves `variants` against `header`'s declared domain for `param` (shared by inline
/// `match X case ...`, `//!match X case ...`, and `//!case ...`).
pub(super) fn compile_match(
    header: &Header,
    param: &str,
    variants: &[&str],
) -> Result<CompiledMatch, ErrorKind> {
    if let Some(tp) = header.types.get(param) {
        let mut builtins = WgslTypeSet::default();
        let mut structs = Vec::new();
        for &raw in variants {
            let struct_cand = raw
                .strip_prefix(DOMAIN_STRUCT_PREFIX)
                .filter(|r| r.starts_with(char::is_whitespace))
                .map_or(raw, str::trim);
            if tp.struct_variants.iter().any(|s| s == struct_cand) {
                structs.push(struct_cand.into());
                continue;
            }
            let parsed = match raw.parse::<WgslType>() {
                Ok(ty) if tp.accepts(ty) => ty,
                _ => {
                    return Err(ErrorKind::UnknownMatchVariant {
                        param: param.to_owned(),
                        variant: raw.to_owned(),
                        expected: format_full_domain(&tp.variants, &tp.struct_variants),
                    });
                }
            };
            builtins.insert(parsed);
        }
        return Ok(CompiledMatch::Type {
            param: param.into(),
            builtins,
            structs: structs.into_boxed_slice(),
        });
    }
    if let Some(constraint) = header.value_constraint_of(param) {
        match constraint {
            ValueConstraint::Enum(domain) => {
                let (ty, fixed_const) = if let Some(p) = header.params.get(param) {
                    (p.ty, None)
                } else if let Some(c) = header.consts.get(param) {
                    (c.ty, Some(c.value))
                } else {
                    (ScalarType::U32, None)
                };
                let mut vals = Vec::with_capacity(variants.len());
                for &raw in variants {
                    let parsed =
                        ty.parse_value(raw)
                            .map_err(|_e| ErrorKind::UnknownMatchVariant {
                                param: param.to_owned(),
                                variant: raw.to_owned(),
                                expected: format_value_domain(domain),
                            })?;
                    if !domain.contains(&parsed) {
                        return Err(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                            expected: format_value_domain(domain),
                        });
                    }
                    vals.push(parsed);
                }
                if let Some(cv) = fixed_const {
                    return Ok(CompiledMatch::Constant(vals.contains(&cv)));
                }
                return Ok(CompiledMatch::Value {
                    param: param.into(),
                    values: vals.into_boxed_slice(),
                });
            }
            ValueConstraint::Symbolic {
                variants: domain, ..
            } => {
                let mut discs = Vec::with_capacity(variants.len());
                for &raw in variants {
                    let Some(idx) = constraint.symbolic_index(raw) else {
                        return Err(ErrorKind::UnknownMatchVariant {
                            param: param.to_owned(),
                            variant: raw.to_owned(),
                            expected: format_symbolic_domain(domain),
                        });
                    };
                    discs.push(idx);
                }
                if let Some(c) = header.consts.get(param) {
                    let matched = matches!(c.value, ScalarValue::U32(d) if discs.contains(&d));
                    return Ok(CompiledMatch::Constant(matched));
                }
                return Ok(CompiledMatch::Symbolic {
                    param: param.into(),
                    discriminants: discs.into_boxed_slice(),
                });
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {}
        }
    }
    let is_matchable = |c: &ValueConstraint| {
        matches!(
            c,
            ValueConstraint::Enum(_) | ValueConstraint::Symbolic { .. }
        )
    };
    let declared = render_names(
        header
            .types
            .keys()
            .map(String::as_str)
            .chain(
                header
                    .consts
                    .iter()
                    .filter_map(|(k, c)| is_matchable(&c.constraint).then_some(k.as_str())),
            )
            .chain(
                header
                    .params
                    .iter()
                    .filter_map(|(k, p)| is_matchable(&p.constraint).then_some(k.as_str())),
            ),
    );
    Err(ErrorKind::UndeclaredTypeParam {
        name: param.to_owned(),
        declared,
    })
}
