//! `//!if`, `//!elif`, and `//!assert` conditions: boolean, arithmetic, and `match` expressions
//! over the unit's declared parameters and constants.
//!
//! ```text
//! or             := and ( "||" and )*
//! and            := comparison ( "&&" comparison )*
//! comparison     := additive [ ( "==" | "!=" | "<" | ">" | "<=" | ">=" ) additive ]
//! additive       := multiplicative ( ( "+" | "-" ) multiplicative )*
//! multiplicative := unary ( ( "*" | "/" | "%" ) unary )*
//! unary          := "!" unary | primary
//! primary        := "(" or ")"
//!                 | "match" NAME "case" VARIANT ( "|" VARIANT )*
//!                 | NAME
//!                 | LITERAL
//! ```
//!
//! Precedence, tightest first: `!`, `*`/`/`/`%`, `+`/`-`, comparisons, `&&`, `||`.
//! Comparisons do not chain: `A < B < C` is a syntax error. Truthiness and inline boolean
//! `match NAME case VariantA | VariantB` follow `md-tmpl` directly.

mod parser;
mod reachability;

use core::{cmp::Ordering, fmt};

pub(crate) use reachability::{MatchSubject, eval_match_against_header, is_branch_satisfiable};

use crate::{
    error::ErrorKind,
    param::{ScalarType, ScalarValue},
    placeholder::render_names,
};

/// Logical conjunction.
pub(super) const AND: &str = "&&";

/// Logical disjunction.
pub(super) const OR: &str = "||";

/// Case-pattern alternator inside `match X case A | B`.
pub(super) const CASE_ALT: char = '|';

/// Keyword opening an inline boolean `match` expression (`md-tmpl` parity).
pub(super) const KW_MATCH: &str = "match";

/// Keyword introducing variants in an inline boolean `match` expression (`md-tmpl` parity).
pub(super) const KW_CASE: &str = "case";

/// Logical negation, `md-tmpl`'s `!`.
pub(super) const NOT: char = '!';

/// Opens a grouping.
pub(super) const OPEN: char = '(';

/// Closes a grouping.
pub(super) const CLOSE: char = ')';

/// Sign of a negative numeric literal or subtraction operator.
pub(super) const MINUS: char = '-';

/// Addition operator.
pub(super) const PLUS: char = '+';

/// Multiplication operator.
pub(super) const STAR: char = '*';

/// Division operator.
pub(super) const SLASH: char = '/';

/// Modulo operator.
pub(super) const PERCENT: char = '%';

/// Separates the integer and fractional digits of a numeric literal.
pub(super) const DECIMAL_POINT: char = '.';

/// Maximum Cartesian product size explored when proving branch reachability over finite domains.
pub(super) const MAX_FINITE_PRODUCT_STATES: usize =
    tmpl_core::reachability::MAX_FINITE_PRODUCT_STATES;

/// Why a condition failed to parse.
///
/// Carried by [`ErrorKind::ConditionSyntax`], next to the condition text.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ConditionSyntaxError {
    /// `//!if` with nothing after it.
    #[error("the condition is empty")]
    Empty,

    /// A character that begins no token, such as a lone `&`, `=`, or leading `+`.
    #[error("unexpected character `{0}`")]
    UnexpectedCharacter(char),

    /// A run of literal-like characters outside the decimal/scientific/hex numeric grammar.
    #[error(
        "`{0}` is not a numeric literal; expected decimal (`-?[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?`) or hex (`-?0x[0-9a-fA-F]+`)"
    )]
    InvalidNumber(String),

    /// An operator or `)` where an operand should begin.
    #[error(
        "expected a parameter, a literal, `match`, `!`, or `(`, found `{0}`{hint}",
        hint = crate::error::condition_token_hint(.0)
    )]
    UnexpectedToken(String),

    /// The condition ended where an operand should begin.
    #[error(
        "expected a parameter, a literal, `match`, `!`, or `(`, found the end of the condition"
    )]
    UnexpectedEnd,

    /// A `(` that is never closed.
    #[error("`(` without a matching `)`")]
    UnclosedParenthesis,

    /// A token after a complete condition, such as a stray `)` or a second name.
    #[error(
        "unexpected `{0}` after a complete condition{hint}",
        hint = crate::error::condition_token_hint(.0)
    )]
    TrailingToken(String),

    /// A second comparison operator, as in `A < B < C`.
    #[error("comparisons do not chain; group one side in parentheses")]
    ChainedComparison,
}

/// A comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Comparison {
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

impl Comparison {
    /// Every operator, two-character spellings first, so `<=` is never lexed as `<` followed by `=`.
    pub(super) const LEXING_ORDER: [Self; 6] =
        [Self::Eq, Self::Ne, Self::Le, Self::Ge, Self::Lt, Self::Gt];

    /// The operator as written.
    pub(super) const fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    /// Whether the operator needs an order, which `bool` operands do not have.
    const fn is_ordering(self) -> bool {
        !matches!(self, Self::Eq | Self::Ne)
    }

    /// Applies the operator to the outcome of [`PartialOrd::partial_cmp`].
    pub(crate) fn holds(self, ordering: Option<Ordering>) -> bool {
        match self {
            Self::Eq => ordering == Some(Ordering::Equal),
            Self::Ne => ordering != Some(Ordering::Equal),
            Self::Lt => ordering == Some(Ordering::Less),
            Self::Le => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
            Self::Gt => ordering == Some(Ordering::Greater),
            Self::Ge => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
        }
    }
}

impl fmt::Display for Comparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// A binary arithmetic operator inside a condition or `//!assert` expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Rem,
}

impl ArithOp {
    /// The operator spelling.
    pub(super) const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
        }
    }

    /// Binding tightness of this operator.
    const fn tightness(self) -> Tightness {
        match self {
            Self::Add | Self::Sub => Tightness::Additive,
            Self::Mul | Self::Div | Self::Rem => Tightness::Multiplicative,
        }
    }
}

impl fmt::Display for ArithOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// A parsed `//!if` / `//!elif` / `//!assert` condition, borrowing its names from the source line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Condition<'a> {
    /// A declared value parameter or constant, evaluated to its bound value.
    Param(&'a str),
    /// A literal, typed by the parameter it is combined with and an error elsewhere.
    Literal(&'a str),
    /// Inline boolean pattern match: `match PARAM case A | B` (matching `md-tmpl`).
    Match {
        /// Type parameter, symbolic enum, or closed-domain integer enum being tested.
        param: &'a str,
        /// One or more `|`-separated variant patterns.
        variants: Vec<&'a str>,
    },
    /// `!x`, the negated truthiness of `x`.
    Not(Box<Self>),
    /// `left arith_op right`.
    Arith {
        /// The arithmetic operator (`+`, `-`, `*`, `/`, `%`).
        op: ArithOp,
        /// The left operand.
        left: Box<Self>,
        /// The right operand.
        right: Box<Self>,
    },
    /// `left op right`.
    Compare {
        /// The comparison operator.
        op: Comparison,
        /// The left operand.
        left: Box<Self>,
        /// The right operand.
        right: Box<Self>,
    },
    /// `left && right`.
    And(Box<Self>, Box<Self>),
    /// `left || right`.
    Or(Box<Self>, Box<Self>),
}

/// What a name in a condition resolves to in some unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Resolution {
    /// A value parameter or constant, with its bound value (or type witness).
    Value(ScalarValue),
    /// A `types:` parameter or symbolic `enum(...)`, matched via `match X case ...`.
    TypeParam,
    /// A pipeline `overrides:` declaration, which has no expansion-time value.
    Override,
    /// Nothing the unit declares.
    Undeclared,
}

impl Resolution {
    /// Classifies a name from the declaration tables of a unit.
    #[cfg(test)]
    pub(crate) const fn classify(value: Option<ScalarValue>, is_type_param: bool) -> Self {
        Self::classify_with_override(value, is_type_param, false)
    }

    /// Classifies a name from `params:`/`consts:`, `types:`/symbolic enums, and `overrides:`.
    pub(crate) const fn classify_with_override(
        value: Option<ScalarValue>,
        is_type_param: bool,
        is_override: bool,
    ) -> Self {
        match value {
            Some(value) => Self::Value(value),
            None if is_type_param => Self::TypeParam,
            None if is_override => Self::Override,
            None => Self::Undeclared,
        }
    }
}

/// The declarations a condition is evaluated against.
pub(crate) trait Bindings {
    /// Resolves one name.
    fn resolve(&self, name: &str) -> Resolution;

    /// Validates and evaluates an inline `match <param> case <variants>` expression.
    fn eval_match(&self, param: &str, _variants: &[&str]) -> Result<bool, ErrorKind> {
        Err(ErrorKind::UndeclaredTypeParam {
            name: param.to_owned(),
            declared: render_names(core::iter::empty::<&str>()),
        })
    }

    /// Every value parameter name, for the undeclared-name diagnostic.
    fn value_names(&self) -> impl Iterator<Item = &str>;
}

impl<'a> Condition<'a> {
    /// Parses a condition, rejecting anything outside the grammar.
    pub(crate) fn parse(source: &'a str) -> Result<Self, ConditionSyntaxError> {
        parser::parse_condition(source)
    }

    /// Visits every parameter/constant the condition names, in source order, for the unused check.
    pub(crate) fn for_each_param(&self, visit: &mut impl FnMut(&'a str)) {
        match self {
            Self::Param(name) | Self::Match { param: name, .. } => visit(name),
            Self::Literal(_) => {}
            Self::Not(inner) => inner.for_each_param(visit),
            Self::Arith { left, right, .. }
            | Self::Compare { left, right, .. }
            | Self::And(left, right)
            | Self::Or(left, right) => {
                left.for_each_param(visit);
                right.for_each_param(visit);
            }
        }
    }

    /// Evaluates the condition to its truth value against live bindings.
    pub(crate) fn holds(&self, bindings: &impl Bindings) -> Result<bool, ErrorKind> {
        self.evaluate(bindings, false).map(ScalarValue::is_truthy)
    }

    /// Type-checks the condition against witness bindings without failing on witness-zero divisors.
    pub(crate) fn check(&self, bindings: &impl Bindings) -> Result<(), ErrorKind> {
        self.evaluate(bindings, true).map(|_verdict| ())
    }

    fn evaluate(
        &self,
        bindings: &impl Bindings,
        checking_only: bool,
    ) -> Result<ScalarValue, ErrorKind> {
        match self {
            Self::Param(name) => match bindings.resolve(name) {
                Resolution::Value(value) => Ok(value),
                Resolution::TypeParam => Err(ErrorKind::TypeParamInCondition {
                    name: (*name).to_owned(),
                }),
                Resolution::Override => Err(ErrorKind::OverrideInCondition {
                    name: (*name).to_owned(),
                }),
                Resolution::Undeclared => Err(ErrorKind::UndeclaredConditionParam {
                    name: (*name).to_owned(),
                    declared: render_names(bindings.value_names()),
                }),
            },
            Self::Literal(literal) => Err(ErrorKind::ConstantCondition {
                literal: (*literal).to_owned(),
            }),
            Self::Match { param, variants } => {
                bindings.eval_match(param, variants).map(ScalarValue::Bool)
            }
            Self::Not(inner) => inner
                .evaluate(bindings, checking_only)
                .map(|val| ScalarValue::Bool(!val.is_truthy())),
            Self::And(left, right) => {
                let lhs = left.evaluate(bindings, checking_only)?.is_truthy();
                if !lhs {
                    // Still statically type-check the RHS on uncompiled paths while avoiding
                    // runtime division-by-zero in guarded idioms like `DENOM != 0 && N / DENOM > 1`.
                    let _checked = right.evaluate(bindings, true)?;
                    return Ok(ScalarValue::Bool(false));
                }
                let rhs = right.evaluate(bindings, checking_only)?.is_truthy();
                Ok(ScalarValue::Bool(rhs))
            }
            Self::Or(left, right) => {
                let lhs = left.evaluate(bindings, checking_only)?.is_truthy();
                if lhs {
                    let _checked = right.evaluate(bindings, true)?;
                    return Ok(ScalarValue::Bool(true));
                }
                let rhs = right.evaluate(bindings, checking_only)?.is_truthy();
                Ok(ScalarValue::Bool(rhs))
            }
            Self::Arith { op, left, right } => {
                self.eval_arith(*op, left, right, bindings, checking_only)
            }
            Self::Compare { op, left, right } => {
                self.compare(*op, left, right, bindings, checking_only)
            }
        }
    }

    fn eval_arith(
        &self,
        op: ArithOp,
        left: &Self,
        right: &Self,
        bindings: &impl Bindings,
        checking_only: bool,
    ) -> Result<ScalarValue, ErrorKind> {
        let rhs_is_literal = matches!(right, Self::Literal(_));
        let (lhs, rhs) = resolve_binary_operands(left, right, bindings, checking_only)?;
        if lhs.ty() == ScalarType::Bool {
            return Err(ErrorKind::BoolOrdering {
                condition: self.to_string(),
            });
        }
        let is_div_or_rem = matches!(op, ArithOp::Div | ArithOp::Rem);
        if is_div_or_rem && !rhs.is_truthy() {
            if checking_only && !rhs_is_literal {
                return Ok(lhs.ty().witness());
            }
            return Err(ErrorKind::DivisionByZero {
                condition: self.to_string(),
            });
        }
        if checking_only
            && is_div_or_rem
            && !rhs_is_literal
            && lhs == ScalarValue::I32(i32::MIN)
            && rhs == ScalarValue::I32(-1)
        {
            return Ok(lhs.ty().witness());
        }
        apply_arith(op, lhs, rhs, self)
    }

    fn compare(
        &self,
        op: Comparison,
        left: &Self,
        right: &Self,
        bindings: &impl Bindings,
        checking_only: bool,
    ) -> Result<ScalarValue, ErrorKind> {
        let (lhs, rhs) = resolve_binary_operands(left, right, bindings, checking_only)?;
        if op.is_ordering() && lhs.ty() == ScalarType::Bool {
            return Err(ErrorKind::BoolOrdering {
                condition: self.to_string(),
            });
        }
        Ok(ScalarValue::Bool(op.holds(lhs.partial_cmp(&rhs))))
    }

    const fn tightness(&self) -> Tightness {
        match self {
            Self::Param(_) | Self::Literal(_) => Tightness::Atom,
            Self::Not(_) => Tightness::Unary,
            Self::Arith { op, .. } => op.tightness(),
            Self::Compare { .. } | Self::Match { .. } => Tightness::Compare,
            Self::And(..) => Tightness::And,
            Self::Or(..) => Tightness::Or,
        }
    }

    fn fmt_within(&self, f: &mut fmt::Formatter<'_>, context: Tightness) -> fmt::Result {
        if self.tightness() < context {
            write!(f, "{OPEN}{self}{CLOSE}")
        } else {
            write!(f, "{self}")
        }
    }
}

fn resolve_binary_operands(
    left: &Condition<'_>,
    right: &Condition<'_>,
    bindings: &impl Bindings,
    checking_only: bool,
) -> Result<(ScalarValue, ScalarValue), ErrorKind> {
    match (left, right) {
        (Condition::Literal(literal), other) => {
            let value = other.evaluate(bindings, checking_only)?;
            Ok((typed_literal(literal, value.ty(), other)?, value))
        }
        (other, Condition::Literal(literal)) => {
            let value = other.evaluate(bindings, checking_only)?;
            Ok((value, typed_literal(literal, value.ty(), other)?))
        }
        (left, right) => {
            let lhs = left.evaluate(bindings, checking_only)?;
            let rhs = right.evaluate(bindings, checking_only)?;
            if lhs.ty() != rhs.ty() {
                return Err(ErrorKind::ConditionTypeMismatch {
                    left: left.to_string(),
                    left_ty: lhs.ty(),
                    right: right.to_string(),
                    right_ty: rhs.ty(),
                });
            }
            Ok((lhs, rhs))
        }
    }
}

/// Shared checked runtime arithmetic evaluation for [`Condition`] and [`crate::compiled`].
pub(crate) fn apply_arith_display(
    op: ArithOp,
    lhs: ScalarValue,
    rhs: ScalarValue,
    expr: &dyn fmt::Display,
) -> Result<ScalarValue, ErrorKind> {
    if matches!(op, ArithOp::Div | ArithOp::Rem) && !rhs.is_truthy() {
        return Err(ErrorKind::DivisionByZero {
            condition: expr.to_string(),
        });
    }
    match (lhs, rhs) {
        (ScalarValue::U32(a), ScalarValue::U32(b)) => {
            let out = match op {
                ArithOp::Add => a.wrapping_add(b),
                ArithOp::Sub => a.wrapping_sub(b),
                ArithOp::Mul => a.wrapping_mul(b),
                ArithOp::Div => a.checked_div(b).ok_or_else(|| ErrorKind::DivisionByZero {
                    condition: expr.to_string(),
                })?,
                ArithOp::Rem => a.checked_rem(b).ok_or_else(|| ErrorKind::DivisionByZero {
                    condition: expr.to_string(),
                })?,
            };
            Ok(ScalarValue::U32(out))
        }
        (ScalarValue::I32(a), ScalarValue::I32(b)) => {
            let out = match op {
                ArithOp::Add => a.wrapping_add(b),
                ArithOp::Sub => a.wrapping_sub(b),
                ArithOp::Mul => a.wrapping_mul(b),
                ArithOp::Div => a.checked_div(b).ok_or_else(|| ErrorKind::DivisionByZero {
                    condition: expr.to_string(),
                })?,
                ArithOp::Rem => a.checked_rem(b).ok_or_else(|| ErrorKind::DivisionByZero {
                    condition: expr.to_string(),
                })?,
            };
            Ok(ScalarValue::I32(out))
        }
        (ScalarValue::F32(a), ScalarValue::F32(b)) => {
            let out = match op {
                ArithOp::Add => a + b,
                ArithOp::Sub => a - b,
                ArithOp::Mul => a * b,
                ArithOp::Div => a / b,
                ArithOp::Rem => a % b,
            };
            Ok(ScalarValue::F32(out))
        }
        (ScalarValue::F16(a), ScalarValue::F16(b)) => {
            let out = match op {
                ArithOp::Add => a + b,
                ArithOp::Sub => a - b,
                ArithOp::Mul => a * b,
                ArithOp::Div => a / b,
                ArithOp::Rem => a % b,
            };
            Ok(ScalarValue::F16(out))
        }
        _ => Err(ErrorKind::ConditionTypeMismatch {
            left: lhs.to_wgsl_literal(),
            left_ty: lhs.ty(),
            right: rhs.to_wgsl_literal(),
            right_ty: rhs.ty(),
        }),
    }
}

fn apply_arith(
    op: ArithOp,
    lhs: ScalarValue,
    rhs: ScalarValue,
    expr: &Condition<'_>,
) -> Result<ScalarValue, ErrorKind> {
    apply_arith_display(op, lhs, rhs, expr)
}

fn typed_literal(
    literal: &str,
    expected: ScalarType,
    other: &Condition<'_>,
) -> Result<ScalarValue, ErrorKind> {
    expected
        .parse_value(literal)
        .map_err(|_unreadable| ErrorKind::ConditionLiteralMismatch {
            literal: literal.to_owned(),
            expected,
            other: other.to_string(),
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tightness {
    Or,
    And,
    Compare,
    Additive,
    Multiplicative,
    Unary,
    Atom,
}

impl fmt::Display for Condition<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use core::fmt::Write as _;
        match self {
            Self::Param(name) | Self::Literal(name) => f.write_str(name),
            Self::Match { param, variants } => {
                write!(f, "{KW_MATCH} {param} {KW_CASE} {}", variants.join(" | "))
            }
            Self::Not(inner) => {
                f.write_char(NOT)?;
                inner.fmt_within(f, Tightness::Unary)
            }
            Self::Arith { op, left, right } => {
                let t = op.tightness();
                left.fmt_within(f, t)?;
                f.write_char(' ')?;
                f.write_str(op.symbol())?;
                f.write_char(' ')?;
                right.fmt_within(f, Tightness::Unary)
            }
            Self::Compare { op, left, right } => {
                left.fmt_within(f, Tightness::Additive)?;
                f.write_char(' ')?;
                f.write_str(op.symbol())?;
                f.write_char(' ')?;
                right.fmt_within(f, Tightness::Additive)
            }
            Self::And(left, right) => {
                left.fmt_within(f, Tightness::And)?;
                f.write_char(' ')?;
                f.write_str(AND)?;
                f.write_char(' ')?;
                right.fmt_within(f, Tightness::And)
            }
            Self::Or(left, right) => {
                left.fmt_within(f, Tightness::Or)?;
                f.write_char(' ')?;
                f.write_str(OR)?;
                f.write_char(' ')?;
                right.fmt_within(f, Tightness::Or)
            }
        }
    }
}

#[cfg(test)]
mod tests;
