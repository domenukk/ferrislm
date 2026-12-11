//! Checked compile-time constant expression evaluation for frontmatter initializers.
//!
//! Evaluates arithmetic (`+`, `-`, `*`, `/`, `%`, unary `-`, `( ... )`) and boolean
//! (`||`, `&&`, `!`, `==`, `!=`, `<`, `<=`, `>`, `>=`) initializers in `consts:`, `params:`,
//! `overrides:`, `test-defaults:`, and `test-matrix:` over literals, earlier local `consts:`
//! (plus earlier defaulted `params:` in `params:` defaults), and cross-template `<stem>.<CONST>`
//! references. Every integer step uses checked arithmetic (`u32`/`i32` overflow and division by
//! zero fail loudly), and every floating-point step rejects non-finite results (plus values
//! exceeding [`F16_MAX_FINITE`] for `f16`).

mod lex;

use core::cmp::Ordering;
use std::collections::BTreeMap;

use lex::{classify_number_hint, classify_unsigned_number_hint};
pub(super) use lex::{collect_expr_ref_stems, is_disguised_arith_stem, looks_like_const_expr};

use super::{
    Header,
    domains::{ValueTarget, parse_literal_for_constraint},
    include_stem,
    items::InitMode,
    reload::split_cross_template_ref,
    syntax,
};
use crate::{
    error::{Error, ErrorKind, Result},
    param::{F16_MAX_FINITE, ScalarType, ScalarValue, ValueConstraint, format_bare_scalar},
};

/// Maximum parenthesis / operator nesting depth before failing cleanly without stack overflow.
const MAX_CONST_EXPR_DEPTH: usize = 64;

/// Evaluates a compound initializer expression for `target`, enforcing domain constraints.
pub(super) fn eval_const_initializer(
    header: &mut Header,
    target: ValueTarget<'_>,
    raw: &str,
    known: &BTreeMap<String, Header>,
    mode: InitMode,
) -> Result<ScalarValue> {
    if target.constraint.is_symbolic() {
        return Err(syntax(
            target.unit,
            target.line,
            format!(
                "symbolic enum `{}` cannot be initialized by a compound expression {raw:?}; name a variant or constant directly",
                target.name
            ),
        ));
    }
    let mut referenced_consts = Vec::new();
    let value = {
        let mut parser = ConstExprParser {
            header,
            known,
            target,
            mode,
            full: raw.trim(),
            cursor: raw.trim(),
            skip_eval: false,
            referenced_consts: &mut referenced_consts,
        };
        let evaluated = match target.ty {
            ScalarType::Bool => ScalarValue::Bool(parser.parse_bool_or(0)?),
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 | ScalarType::F16 => {
                parser.parse_typed_arith(target.ty, 0)?
            }
        };
        parser.skip_ws();
        if !parser.cursor.is_empty() {
            return Err(parser.err(format!(
                "unexpected trailing tokens {:?} in constant expression {:?}",
                parser.cursor, parser.full
            )));
        }
        evaluated
    };
    if !target.constraint.accepts(value) {
        if mode == InitMode::MatrixEntry {
            return parse_literal_for_constraint(target, &format_bare_scalar(value), true);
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
                actual: format!("{} (= {})", raw.trim(), format_bare_scalar(value)),
            },
        ));
    }
    for name in referenced_consts {
        header.frontmatter_used_consts.insert(name);
    }
    Ok(value)
}

/// Comparison operator inside a boolean constant expression.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    const fn apply(self, ord: Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, Ordering::Equal),
            Self::Ne => !matches!(ord, Ordering::Equal),
            Self::Lt => matches!(ord, Ordering::Less),
            Self::Le => matches!(ord, Ordering::Less | Ordering::Equal),
            Self::Gt => matches!(ord, Ordering::Greater),
            Self::Ge => matches!(ord, Ordering::Greater | Ordering::Equal),
        }
    }
}

/// Additive operator in a numeric constant expression.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AddOp {
    Add,
    Sub,
}

/// Multiplicative operator in a numeric constant expression.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MulOp {
    Mul,
    Div,
    Rem,
}

/// Recursive-descent parser and checked evaluator for frontmatter constant expressions.
struct ConstExprParser<'a> {
    header: &'a Header,
    known: &'a BTreeMap<String, Header>,
    target: ValueTarget<'a>,
    mode: InitMode,
    full: &'a str,
    cursor: &'a str,
    /// `true` while validating the short-circuited RHS of `false && rhs` or `true || rhs`.
    skip_eval: bool,
    referenced_consts: &'a mut Vec<String>,
}

impl<'a> ConstExprParser<'a> {
    fn err(&self, message: String) -> Error {
        syntax(self.target.unit, self.target.line, message)
    }

    fn check_depth(&self, depth: usize) -> Result<usize> {
        let next = depth.saturating_add(1);
        if next > MAX_CONST_EXPR_DEPTH {
            return Err(self.err(format!(
                "constant expression for `{}` exceeds maximum nesting depth ({MAX_CONST_EXPR_DEPTH})",
                self.target.name
            )));
        }
        Ok(next)
    }

    fn skip_ws(&mut self) {
        self.cursor = self.cursor.trim_start();
    }

    fn eat_exact(&mut self, token: &str) -> bool {
        self.skip_ws();
        if let Some(rest) = self.cursor.strip_prefix(token) {
            self.cursor = rest;
            true
        } else {
            false
        }
    }

    fn parse_typed_arith(&mut self, ty: ScalarType, depth: usize) -> Result<ScalarValue> {
        let next = self.check_depth(depth)?;
        let mut lhs = self.parse_mul(ty, next)?;
        loop {
            self.skip_ws();
            let op = if self.eat_exact("+") {
                AddOp::Add
            } else if self.eat_exact("-") {
                AddOp::Sub
            } else {
                break;
            };
            let rhs = self.parse_mul(ty, next)?;
            lhs = self.apply_add(lhs, op, rhs)?;
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, ty: ScalarType, depth: usize) -> Result<ScalarValue> {
        let next = self.check_depth(depth)?;
        let mut lhs = self.parse_unary(ty, next)?;
        loop {
            self.skip_ws();
            let op = if self.eat_exact("*") {
                MulOp::Mul
            } else if self.eat_exact("/") {
                MulOp::Div
            } else if self.eat_exact("%") {
                MulOp::Rem
            } else {
                break;
            };
            let rhs = self.parse_unary(ty, next)?;
            lhs = self.apply_mul(lhs, op, rhs)?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, ty: ScalarType, depth: usize) -> Result<ScalarValue> {
        let next = self.check_depth(depth)?;
        self.skip_ws();
        if self.eat_exact("-") {
            if ty == ScalarType::U32 {
                return Err(self.err(format!(
                    "cannot negate unsigned `u32` operand in initializer for `{}`",
                    self.target.name
                )));
            }
            self.skip_ws();
            // Handle `-2147483648` (`i32::MIN`) directly when `-` precedes a numeric literal.
            if ty == ScalarType::I32
                && self
                    .cursor
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_digit)
            {
                let lit = self.take_number_token();
                let combined = format!("-{lit}");
                return ScalarType::I32.parse_value(&combined).map_err(|e| {
                    self.err(format!(
                        "invalid `i32` literal {:?} in initializer for `{}`",
                        e.actual, self.target.name
                    ))
                });
            }
            let inner = self.parse_unary(ty, next)?;
            return self.apply_neg(inner);
        }
        if self.eat_exact("(") {
            let val = self.parse_typed_arith(ty, next)?;
            if !self.eat_exact(")") {
                return Err(self.err(format!(
                    "unclosed `(` in constant expression {:?} for `{}`",
                    self.full, self.target.name
                )));
            }
            return Ok(val);
        }
        self.parse_numeric_atom(ty)
    }

    fn parse_numeric_atom(&mut self, expected_ty: ScalarType) -> Result<ScalarValue> {
        self.skip_ws();
        if self.cursor.is_empty() {
            return Err(self.err(format!(
                "unexpected end of constant expression {:?} for `{}`",
                self.full, self.target.name
            )));
        }
        if let Some(ref_tok) = self.try_take_ref_token() {
            let (val, constraint) = self.lookup_ref(ref_tok)?;
            if constraint.is_symbolic() {
                return Err(self.err(format!(
                    "symbolic enum `{ref_tok}` cannot be used in arithmetic for `{}`",
                    self.target.name
                )));
            }
            if val.ty() != expected_ty {
                return Err(self.err(format!(
                    "type mismatch in initializer for `{}`: `{ref_tok}` has type `{}`, expected `{expected_ty}`",
                    self.target.name,
                    val.ty()
                )));
            }
            return Ok(val);
        }
        let lit = self.take_number_token();
        if lit.is_empty() {
            return Err(self.err(format!(
                "expected `{expected_ty}` literal or constant name at {:?} in initializer for `{}`",
                self.cursor, self.target.name
            )));
        }
        expected_ty.parse_value(lit).map_err(|e| {
            self.err(format!(
                "invalid `{expected_ty}` literal {:?} in initializer for `{}`",
                e.actual, self.target.name
            ))
        })
    }

    fn parse_bool_or(&mut self, depth: usize) -> Result<bool> {
        let next = self.check_depth(depth)?;
        let mut acc = self.parse_bool_and(next)?;
        while self.eat_exact("||") {
            if acc {
                let prev = self.skip_eval;
                self.skip_eval = true;
                let _checked = self.parse_bool_and(next)?;
                self.skip_eval = prev;
            } else {
                acc = self.parse_bool_and(next)?;
            }
        }
        Ok(acc)
    }

    fn parse_bool_and(&mut self, depth: usize) -> Result<bool> {
        let next = self.check_depth(depth)?;
        let mut acc = self.parse_bool_not(next)?;
        while self.eat_exact("&&") {
            if acc {
                acc = self.parse_bool_not(next)?;
            } else {
                let prev = self.skip_eval;
                self.skip_eval = true;
                let _checked = self.parse_bool_not(next)?;
                self.skip_eval = prev;
            }
        }
        Ok(acc)
    }

    fn parse_bool_not(&mut self, depth: usize) -> Result<bool> {
        let next = self.check_depth(depth)?;
        self.skip_ws();
        // Guard against consuming the `!` of `!=`.
        if self.cursor.starts_with('!') && !self.cursor.starts_with("!=") {
            self.cursor = &self.cursor[1..];
            return Ok(!self.parse_bool_not(next)?);
        }
        self.parse_bool_atom(next)
    }

    fn parse_bool_atom(&mut self, depth: usize) -> Result<bool> {
        let next = self.check_depth(depth)?;
        self.skip_ws();
        // If a parenthesised group resolves cleanly as a boolean and is not followed by an
        // arithmetic or comparison operator, accept it; otherwise backtrack and parse a comparison.
        if self.cursor.starts_with('(') {
            let saved = self.cursor;
            let saved_refs = self.referenced_consts.len();
            self.cursor = &self.cursor[1..];
            match self.parse_bool_or(next) {
                Ok(b) if self.eat_exact(")") => {
                    self.skip_ws();
                    if self.peek_cmp_op().is_none() {
                        return Ok(b);
                    }
                    let op = self.take_cmp_op()?;
                    if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                        return Err(self.err(format!(
                            "ordering operator is not valid on `bool` in initializer for `{}`",
                            self.target.name
                        )));
                    }
                    let rhs = self.parse_bool_not(next)?;
                    return Ok(if op == CmpOp::Eq { b == rhs } else { b != rhs });
                }
                Ok(_) => {}
                Err(probe_err) => {
                    tracing::trace!(
                        error = %probe_err,
                        "backtracking parenthesised group from bool to numeric comparison"
                    );
                }
            }
            self.cursor = saved;
            self.referenced_consts.truncate(saved_refs);
        }

        // Check whether this atom is a standalone bool literal/ref or the LHS of a comparison.
        let saved = self.cursor;
        if let Some(tok) = self.try_take_ref_token() {
            if tok == "true" || tok == "false" {
                let lhs = tok == "true";
                if let Some(op) = self.take_optional_cmp_op() {
                    if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                        return Err(self.err(format!(
                            "ordering operator is not valid on `bool` in initializer for `{}`",
                            self.target.name
                        )));
                    }
                    let rhs = self.parse_bool_not(next)?;
                    return Ok(if op == CmpOp::Eq {
                        lhs == rhs
                    } else {
                        lhs != rhs
                    });
                }
                return Ok(lhs);
            }
            let (val, constraint) = self.lookup_ref(tok)?;
            if constraint.is_symbolic() {
                let op = self.take_cmp_op()?;
                if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                    return Err(self.err(format!(
                        "symbolic enum `{tok}` only supports `==` and `!=` in initializer for `{}`",
                        self.target.name
                    )));
                }
                let Some(rhs_tok) = self.try_take_ref_token() else {
                    return Err(self.err(format!(
                        "expected variant name on right-hand side of `{tok}` comparison in initializer for `{}`",
                        self.target.name
                    )));
                };
                let rhs_idx = if let Some(idx) = constraint.symbolic_index(rhs_tok) {
                    ScalarValue::U32(idx)
                } else {
                    let (rv, rc) = self.lookup_ref(rhs_tok)?;
                    if let (
                        ValueConstraint::Symbolic {
                            type_name: Some(lhs_ty),
                            ..
                        },
                        ValueConstraint::Symbolic {
                            type_name: Some(rhs_ty),
                            ..
                        },
                    ) = (&constraint, &rc)
                        && lhs_ty != rhs_ty
                    {
                        return Err(self.err(format!(
                            "cannot compare `{tok}` (`{lhs_ty}`) with `{rhs_tok}` (`{rhs_ty}`)"
                        )));
                    }
                    let Some(vname) = rc.symbolic_variant(rv) else {
                        return Err(
                            self.err(format!("`{rhs_tok}` is not a valid variant for `{tok}`"))
                        );
                    };
                    let Some(idx) = constraint.symbolic_index(vname) else {
                        return Err(
                            self.err(format!("variant `{vname}` is not in the domain of `{tok}`"))
                        );
                    };
                    ScalarValue::U32(idx)
                };
                return Ok(if op == CmpOp::Eq {
                    val == rhs_idx
                } else {
                    val != rhs_idx
                });
            }
            if val.ty() == ScalarType::Bool {
                if let Some(op) = self.take_optional_cmp_op() {
                    if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                        return Err(self.err(format!(
                            "ordering operator is not valid on `bool` in initializer for `{}`",
                            self.target.name
                        )));
                    }
                    let rhs = self.parse_bool_not(next)?;
                    let lhs = val == ScalarValue::Bool(true);
                    return Ok(if op == CmpOp::Eq {
                        lhs == rhs
                    } else {
                        lhs != rhs
                    });
                }
                return Ok(val == ScalarValue::Bool(true));
            }
            // Numeric reference starting a comparison like `TILE * 2 >= 128`: backtrack and parse LHS with `val.ty()`.
            let inferred_ty = val.ty();
            self.cursor = saved;
            return self.parse_numeric_comparison(inferred_ty, next);
        }

        // Numeric literal or parenthesised arithmetic expression starting a comparison: infer type.
        let inferred_ty = self.infer_comparison_type(saved)?;
        self.cursor = saved;
        self.parse_numeric_comparison(inferred_ty, next)
    }

    fn parse_numeric_comparison(&mut self, ty: ScalarType, depth: usize) -> Result<bool> {
        let lhs = self.parse_typed_arith(ty, depth)?;
        let op = self.take_cmp_op()?;
        let rhs = self.parse_typed_arith(ty, depth)?;
        let Some(ord) = compare_scalars(lhs, rhs) else {
            return Err(self.err(format!(
                "incomparable values in boolean initializer for `{}`",
                self.target.name
            )));
        };
        Ok(op.apply(ord))
    }

    /// Infers the operand [`ScalarType`] across BOTH sides of a comparison (`0 < -1`,
    /// `0 < LIMIT`, `(10 - 2) == 8u`, `0x1e == 30`), prioritizing referenced constants' exact types.
    fn infer_comparison_type(&mut self, slice: &'a str) -> Result<ScalarType> {
        let mut scan = slice;
        let mut paren_depth = 0_usize;
        let mut expect_operand = true;
        let mut literal_hint: Option<ScalarType> = None;
        let saved_refs = self.referenced_consts.len();

        while !scan.is_empty() {
            scan = scan.trim_start();
            if paren_depth == 0 && (scan.starts_with("&&") || scan.starts_with("||")) {
                break;
            }
            if scan.starts_with(')') {
                if paren_depth == 0 {
                    break;
                }
                paren_depth = paren_depth.saturating_sub(1);
                expect_operand = false;
                scan = &scan[1..];
                continue;
            }
            if scan.starts_with('(') {
                paren_depth = paren_depth.saturating_add(1);
                expect_operand = true;
                scan = &scan[1..];
                continue;
            }
            if let Some(len) = ["==", "!=", "<=", ">=", "<", ">"]
                .iter()
                .find_map(|op| scan.starts_with(op).then_some(op.len()))
            {
                expect_operand = true;
                scan = &scan[len..];
                continue;
            }
            if matches!(scan.as_bytes().first(), Some(b'+' | b'*' | b'/' | b'%')) {
                expect_operand = true;
                scan = &scan[1..];
                continue;
            }
            if scan.starts_with('-') {
                let is_unary = expect_operand;
                scan = scan[1..].trim_start();
                if is_unary && scan.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    let prev_cursor = self.cursor;
                    self.cursor = scan;
                    let num = self.take_number_token();
                    scan = self.cursor;
                    self.cursor = prev_cursor;
                    literal_hint = literal_hint.or_else(|| Some(classify_number_hint(num, true)));
                    expect_operand = false;
                } else {
                    expect_operand = true;
                }
                continue;
            }
            let prev_cursor = self.cursor;
            self.cursor = scan;
            if let Some(ref_tok) = self.try_take_ref_token() {
                scan = self.cursor;
                self.cursor = prev_cursor;
                let (val, _c) = self.lookup_ref(ref_tok)?;
                self.referenced_consts.truncate(saved_refs);
                if val.ty() != ScalarType::Bool {
                    return Ok(val.ty());
                }
                expect_operand = false;
                continue;
            }
            let num = self.take_number_token();
            scan = self.cursor;
            self.cursor = prev_cursor;
            if num.is_empty() {
                break;
            }
            if let Some(h) = classify_unsigned_number_hint(num) {
                literal_hint = Some(h);
            }
            expect_operand = false;
        }
        self.referenced_consts.truncate(saved_refs);
        Ok(literal_hint.unwrap_or(ScalarType::U32))
    }

    fn peek_cmp_op(&self) -> Option<(CmpOp, usize)> {
        let s = self.cursor.trim_start();
        if s.starts_with("==") {
            Some((CmpOp::Eq, 2))
        } else if s.starts_with("!=") {
            Some((CmpOp::Ne, 2))
        } else if s.starts_with("<=") {
            Some((CmpOp::Le, 2))
        } else if s.starts_with(">=") {
            Some((CmpOp::Ge, 2))
        } else if s.starts_with('<') {
            Some((CmpOp::Lt, 1))
        } else if s.starts_with('>') {
            Some((CmpOp::Gt, 1))
        } else {
            None
        }
    }

    fn take_optional_cmp_op(&mut self) -> Option<CmpOp> {
        self.skip_ws();
        let (op, len) = self.peek_cmp_op()?;
        self.cursor = &self.cursor[len..];
        Some(op)
    }

    fn take_cmp_op(&mut self) -> Result<CmpOp> {
        self.take_optional_cmp_op().ok_or_else(|| {
            self.err(format!(
                "expected comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`) at {:?} in initializer for `{}`",
                self.cursor, self.target.name
            ))
        })
    }

    fn lookup_ref(&mut self, token: &str) -> Result<(ScalarValue, ValueConstraint)> {
        if let Some(c) = self.header.consts.get(token) {
            self.referenced_consts.push(token.to_owned());
            return Ok((c.value, c.constraint.clone()));
        }
        if let Some(p) = self.header.params.get(token) {
            if self.mode == InitMode::ParamDefault
                && let Some(def) = p.default
            {
                return Ok((def, p.constraint.clone()));
            }
            return Err(self.err(format!(
                "`{}` initializer cannot reference caller parameter `{token}`; only literals and `consts:` may appear here",
                self.target.name
            )));
        }
        if let Some((raw_stem, const_name)) = split_cross_template_ref(token) {
            let stem = include_stem(raw_stem);
            let Some(target_header) = self.known.get(stem) else {
                return Err(self.err(format!(
                    "referenced constant `{token}` stems from `{stem}`, which is not registered or known"
                )));
            };
            let Some(tc) = target_header.consts.get(const_name) else {
                return Err(self.err(format!(
                    "template `{stem}` does not declare a constant `{const_name}` under `consts:`"
                )));
            };
            return Ok((tc.value, tc.constraint.clone()));
        }
        Err(self.err(format!(
            "unknown constant `{token}` in initializer expression {:?} for `{}`",
            self.full, self.target.name
        )))
    }

    fn apply_neg(&self, val: ScalarValue) -> Result<ScalarValue> {
        if self.skip_eval {
            return Ok(val.ty().witness());
        }
        match val {
            ScalarValue::I32(v) => v.checked_neg().map(ScalarValue::I32).ok_or_else(|| {
                self.err(format!(
                    "signed `i32` overflow negating `{v}` in initializer for `{}`",
                    self.target.name
                ))
            }),
            ScalarValue::F32(v) => self.check_f32(-v),
            ScalarValue::F16(v) => self.check_f16(-v),
            ScalarValue::U32(_) | ScalarValue::Bool(_) => Err(self.err(format!(
                "unary `-` is not valid on `{}` in initializer for `{}`",
                val.ty(),
                self.target.name
            ))),
        }
    }

    fn apply_add(&self, lhs: ScalarValue, op: AddOp, rhs: ScalarValue) -> Result<ScalarValue> {
        if self.skip_eval && lhs.ty() == rhs.ty() {
            return Ok(lhs.ty().witness());
        }
        match (lhs, op, rhs) {
            (ScalarValue::U32(a), AddOp::Add, ScalarValue::U32(b)) => {
                a.checked_add(b).map(ScalarValue::U32).ok_or_else(|| {
                    self.err(format!(
                        "`u32` overflow computing `{a} + {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::U32(a), AddOp::Sub, ScalarValue::U32(b)) => {
                a.checked_sub(b).map(ScalarValue::U32).ok_or_else(|| {
                    self.err(format!(
                        "`u32` underflow computing `{a} - {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::I32(a), AddOp::Add, ScalarValue::I32(b)) => {
                a.checked_add(b).map(ScalarValue::I32).ok_or_else(|| {
                    self.err(format!(
                        "`i32` overflow computing `{a} + {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::I32(a), AddOp::Sub, ScalarValue::I32(b)) => {
                a.checked_sub(b).map(ScalarValue::I32).ok_or_else(|| {
                    self.err(format!(
                        "`i32` overflow computing `{a} - {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::F32(a), AddOp::Add, ScalarValue::F32(b)) => self.check_f32(a + b),
            (ScalarValue::F32(a), AddOp::Sub, ScalarValue::F32(b)) => self.check_f32(a - b),
            (ScalarValue::F16(a), AddOp::Add, ScalarValue::F16(b)) => self.check_f16(a + b),
            (ScalarValue::F16(a), AddOp::Sub, ScalarValue::F16(b)) => self.check_f16(a - b),
            _ => Err(self.err(format!(
                "incompatible operands in initializer for `{}`",
                self.target.name
            ))),
        }
    }

    fn apply_mul(&self, lhs: ScalarValue, op: MulOp, rhs: ScalarValue) -> Result<ScalarValue> {
        if self.skip_eval && lhs.ty() == rhs.ty() {
            return Ok(lhs.ty().witness());
        }
        match (lhs, op, rhs) {
            (ScalarValue::U32(a), MulOp::Mul, ScalarValue::U32(b)) => {
                a.checked_mul(b).map(ScalarValue::U32).ok_or_else(|| {
                    self.err(format!(
                        "`u32` overflow computing `{a} * {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::U32(a), MulOp::Div, ScalarValue::U32(b)) => {
                if b == 0 {
                    return Err(self.err(format!(
                        "division by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                a.checked_div(b).map(ScalarValue::U32).ok_or_else(|| {
                    self.err(format!(
                        "`u32` overflow computing `{a} / {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::U32(a), MulOp::Rem, ScalarValue::U32(b)) => {
                if b == 0 {
                    return Err(self.err(format!(
                        "remainder by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                a.checked_rem(b).map(ScalarValue::U32).ok_or_else(|| {
                    self.err(format!(
                        "`u32` overflow computing `{a} % {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::I32(a), MulOp::Mul, ScalarValue::I32(b)) => {
                a.checked_mul(b).map(ScalarValue::I32).ok_or_else(|| {
                    self.err(format!(
                        "`i32` overflow computing `{a} * {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::I32(a), MulOp::Div, ScalarValue::I32(b)) => {
                if b == 0 {
                    return Err(self.err(format!(
                        "division by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                a.checked_div(b).map(ScalarValue::I32).ok_or_else(|| {
                    self.err(format!(
                        "`i32` overflow computing `{a} / {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::I32(a), MulOp::Rem, ScalarValue::I32(b)) => {
                if b == 0 {
                    return Err(self.err(format!(
                        "remainder by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                a.checked_rem(b).map(ScalarValue::I32).ok_or_else(|| {
                    self.err(format!(
                        "`i32` overflow computing `{a} % {b}` in initializer for `{}`",
                        self.target.name
                    ))
                })
            }
            (ScalarValue::F32(a), MulOp::Mul, ScalarValue::F32(b)) => self.check_f32(a * b),
            (ScalarValue::F32(a), MulOp::Div, ScalarValue::F32(b)) => {
                if b == 0.0 {
                    return Err(self.err(format!(
                        "division by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                self.check_f32(a / b)
            }
            (ScalarValue::F32(a), MulOp::Rem, ScalarValue::F32(b)) => {
                if b == 0.0 {
                    return Err(self.err(format!(
                        "remainder by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                self.check_f32(a % b)
            }
            (ScalarValue::F16(a), MulOp::Mul, ScalarValue::F16(b)) => self.check_f16(a * b),
            (ScalarValue::F16(a), MulOp::Div, ScalarValue::F16(b)) => {
                if b == 0.0 {
                    return Err(self.err(format!(
                        "division by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                self.check_f16(a / b)
            }
            (ScalarValue::F16(a), MulOp::Rem, ScalarValue::F16(b)) => {
                if b == 0.0 {
                    return Err(self.err(format!(
                        "remainder by zero in initializer for `{}`",
                        self.target.name
                    )));
                }
                self.check_f16(a % b)
            }
            _ => Err(self.err(format!(
                "incompatible operands in initializer for `{}`",
                self.target.name
            ))),
        }
    }

    fn check_f32(&self, value: f32) -> Result<ScalarValue> {
        if !value.is_finite() {
            return Err(self.err(format!(
                "`f32` constant expression for `{}` overflowed to a non-finite value (`{value}`)",
                self.target.name
            )));
        }
        Ok(ScalarValue::F32(value))
    }

    fn check_f16(&self, value: f32) -> Result<ScalarValue> {
        if !value.is_finite() || value.abs() > F16_MAX_FINITE {
            return Err(self.err(format!(
                "`f16` constant expression for `{}` produced `{value}`, outside finite `f16` range `[-{F16_MAX_FINITE}, {F16_MAX_FINITE}]`",
                self.target.name
            )));
        }
        Ok(ScalarValue::F16(value))
    }
}

fn compare_scalars(lhs: ScalarValue, rhs: ScalarValue) -> Option<Ordering> {
    match (lhs, rhs) {
        (ScalarValue::U32(a), ScalarValue::U32(b)) => Some(a.cmp(&b)),
        (ScalarValue::I32(a), ScalarValue::I32(b)) => Some(a.cmp(&b)),
        (ScalarValue::F32(a), ScalarValue::F32(b)) | (ScalarValue::F16(a), ScalarValue::F16(b)) => {
            a.partial_cmp(&b)
        }
        _ => None,
    }
}
