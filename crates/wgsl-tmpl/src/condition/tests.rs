//! Unit tests for the condition grammar and its evaluator.

use std::collections::BTreeMap;

use super::{Bindings, Comparison, Condition, ConditionSyntaxError, Resolution};
use crate::{
    error::ErrorKind,
    param::{ScalarType, ScalarValue},
};

/// A unit declaring `N = u32`, `SIGNED = i32`, `THETA = f32`, `FLAG = bool`, and the
/// type parameter `Scalar`, with every value bound to its type's witness.
struct Declared {
    values: BTreeMap<&'static str, ScalarValue>,
}

impl Declared {
    fn witnesses() -> Self {
        Self {
            values: BTreeMap::from([
                ("N", ScalarType::U32.witness()),
                ("SIGNED", ScalarType::I32.witness()),
                ("THETA", ScalarType::F32.witness()),
                ("FLAG", ScalarType::Bool.witness()),
            ]),
        }
    }

    fn with(mut self, name: &'static str, value: ScalarValue) -> Self {
        assert!(
            self.values.insert(name, value).is_some(),
            "{name} is not declared"
        );
        self
    }
}

impl Bindings for Declared {
    fn resolve(&self, name: &str) -> Resolution {
        Resolution::classify(self.values.get(name).copied(), name == "Scalar")
    }

    fn value_names(&self) -> impl Iterator<Item = &str> {
        self.values.keys().copied()
    }
}

fn parse(source: &str) -> Condition<'_> {
    Condition::parse(source).unwrap_or_else(|reason| panic!("{source:?}: {reason}"))
}

fn holds(source: &str, bindings: &Declared) -> bool {
    parse(source)
        .holds(bindings)
        .unwrap_or_else(|kind| panic!("{source:?}: {kind}"))
}

fn error_of(source: &str, bindings: &Declared) -> ErrorKind {
    parse(source)
        .holds(bindings)
        .expect_err("condition should have been rejected")
}

#[test]
fn parses_with_md_tmpl_precedence() {
    let a = || Box::new(Condition::Param("A"));
    let b = || Box::new(Condition::Param("B"));
    let c = || Box::new(Condition::Param("C"));
    assert_eq!(parse("A"), Condition::Param("A"));
    assert_eq!(parse("!A"), Condition::Not(a()));
    assert_eq!(parse("!!A"), Condition::Not(Box::new(Condition::Not(a()))));
    // `!` binds tighter than a comparison, which binds tighter than `&&`, than `||`.
    assert_eq!(
        parse("!A == B && C || A"),
        Condition::Or(
            Box::new(Condition::And(
                Box::new(Condition::Compare {
                    op: Comparison::Eq,
                    left: Box::new(Condition::Not(a())),
                    right: b(),
                }),
                c(),
            )),
            a(),
        )
    );
    assert_eq!(
        parse("A && (B || C)"),
        Condition::And(a(), Box::new(Condition::Or(b(), c())))
    );
    assert_eq!(
        parse("N >= 64"),
        Condition::Compare {
            op: Comparison::Ge,
            left: Box::new(Condition::Param("N")),
            right: Box::new(Condition::Literal("64")),
        }
    );
    assert_eq!(
        parse("-0.5 < THETA"),
        Condition::Compare {
            op: Comparison::Lt,
            left: Box::new(Condition::Literal("-0.5")),
            right: Box::new(Condition::Param("THETA")),
        }
    );
    assert_eq!(
        parse("FLAG == true"),
        Condition::Compare {
            op: Comparison::Eq,
            left: Box::new(Condition::Param("FLAG")),
            right: Box::new(Condition::Literal("true")),
        }
    );
}

#[test]
fn renders_back_to_source_with_minimal_parentheses() {
    for source in [
        "A",
        "!A",
        "!!A",
        "!(A && B)",
        "A == B",
        "(A == B) == C",
        "!A == B && C || A",
        "A && (B || C)",
        "A || B && C",
        "N >= 64",
        "-0.5 < THETA",
    ] {
        assert_eq!(parse(source).to_string(), source);
        assert_eq!(parse(&parse(source).to_string()), parse(source), "{source}");
    }
}

#[test]
fn rejects_syntax_outside_the_grammar() {
    let reason = |source: &str| Condition::parse(source).expect_err("should not parse");
    assert_eq!(reason(""), ConditionSyntaxError::Empty);
    assert_eq!(reason("   "), ConditionSyntaxError::Empty);
    assert_eq!(
        reason("A & B"),
        ConditionSyntaxError::UnexpectedCharacter('&')
    );
    assert_eq!(
        reason("A = 1"),
        ConditionSyntaxError::UnexpectedCharacter('=')
    );
    assert_eq!(
        reason("+5 < N"),
        ConditionSyntaxError::UnexpectedCharacter('+')
    );
    assert_eq!(
        reason(".5 < N"),
        ConditionSyntaxError::UnexpectedCharacter('.')
    );
    assert_eq!(
        reason("A B"),
        ConditionSyntaxError::TrailingToken("B".to_owned())
    );
    assert_eq!(
        reason("A)"),
        ConditionSyntaxError::TrailingToken(")".to_owned())
    );
    assert_eq!(reason("(A"), ConditionSyntaxError::UnclosedParenthesis);
    assert_eq!(reason("A &&"), ConditionSyntaxError::UnexpectedEnd);
    assert_eq!(reason("!"), ConditionSyntaxError::UnexpectedEnd);
    assert_eq!(
        reason("&& A"),
        ConditionSyntaxError::UnexpectedToken("&&".to_owned())
    );
    assert_eq!(
        reason("A == == B"),
        ConditionSyntaxError::UnexpectedToken("==".to_owned())
    );
    assert_eq!(reason("A < B < C"), ConditionSyntaxError::ChainedComparison);
    assert_eq!(
        reason("A == B != C"),
        ConditionSyntaxError::ChainedComparison
    );
}

#[test]
fn numeric_literals_support_decimal_scientific_and_hex() {
    for accepted in [
        "0", "007", "-1", "3.14", "-0.5", "1.0", "1e3", "1e-6", "2.5E+2", "0x10", "-0x10", "0XFF",
    ] {
        assert!(
            matches!(
                parse(&format!("N == {accepted}")),
                Condition::Compare { .. }
            ),
            "{accepted}"
        );
    }
    for (rejected, shown) in [
        ("1e", "1e"),
        ("1e+", "1e+"),
        ("0x", "0x"),
        ("0xGG", "0xGG"),
        ("3.", "3."),
        ("1.2.3", "1.2.3"),
        ("256u", "256u"),
        ("1.0f", "1.0f"),
        ("-", "-"),
        ("--1", "--1"),
        ("1_000", "1_000"),
    ] {
        assert_eq!(
            Condition::parse(&format!("N == {rejected}")).expect_err(rejected),
            ConditionSyntaxError::InvalidNumber(shown.to_owned()),
            "{rejected}"
        );
    }
}

#[test]
fn truthiness_is_md_tmpl_truthiness() {
    let zero = Declared::witnesses();
    assert!(!holds("FLAG", &zero));
    assert!(!holds("N", &zero));
    assert!(!holds("SIGNED", &zero));
    assert!(!holds("THETA", &zero));
    assert!(holds("!N", &zero));
    let live = Declared::witnesses()
        .with("FLAG", ScalarValue::Bool(true))
        .with("N", ScalarValue::U32(64))
        .with("SIGNED", ScalarValue::I32(-1))
        .with("THETA", ScalarValue::F32(0.5));
    assert!(holds("FLAG", &live));
    assert!(holds("N", &live));
    assert!(holds("SIGNED", &live));
    assert!(holds("THETA", &live));
    assert!(!holds("!FLAG", &live));
}

#[test]
fn compares_against_literals_of_the_parameter_type() {
    let live = Declared::witnesses()
        .with("FLAG", ScalarValue::Bool(true))
        .with("N", ScalarValue::U32(64))
        .with("SIGNED", ScalarValue::I32(-1))
        .with("THETA", ScalarValue::F32(0.5));
    assert!(holds("N == 64", &live));
    assert!(holds("64 == N", &live));
    assert!(holds("N != 63", &live));
    assert!(holds("N >= 64 && N <= 64", &live));
    assert!(holds("N > 32 || N < 0", &live));
    assert!(!holds("N < 64", &live));
    assert!(holds("SIGNED < 0", &live));
    assert!(holds("SIGNED == -1", &live));
    assert!(holds("THETA > 0.25", &live));
    assert!(holds("THETA == 0.5", &live));
    assert!(holds("THETA >= 0", &live));
    assert!(holds("FLAG == true", &live));
    assert!(holds("FLAG != false", &live));
    assert!(holds("!(N < 64)", &live));
}

#[test]
fn compares_parameters_of_one_type_with_each_other() {
    let live = Declared::witnesses()
        .with("N", ScalarValue::U32(64))
        .with("FLAG", ScalarValue::Bool(true));
    assert!(holds("N == N", &live));
    assert!(holds("N <= N", &live));
    assert!(holds("FLAG == FLAG", &live));
    assert!(holds("!FLAG != FLAG", &live));
    assert!(holds("(N > 1) == FLAG", &live));
}

#[test]
fn rejects_undeclared_names_and_type_parameters() {
    let unit = Declared::witnesses();
    assert!(matches!(
        error_of("NOPE", &unit),
        ErrorKind::UndeclaredConditionParam { name, declared }
            if name == "NOPE" && declared == "FLAG, N, SIGNED, THETA"
    ));
    assert!(matches!(
        error_of("FLAG && NOPE > 1", &unit),
        ErrorKind::UndeclaredConditionParam { name, .. } if name == "NOPE"
    ));
    assert!(matches!(
        error_of("Scalar", &unit),
        ErrorKind::TypeParamInCondition { name } if name == "Scalar"
    ));
    assert!(matches!(
        error_of("Scalar == Scalar", &unit),
        ErrorKind::TypeParamInCondition { name } if name == "Scalar"
    ));
}

#[test]
fn rejects_literals_that_take_no_type_from_a_parameter() {
    let unit = Declared::witnesses();
    for constant in ["1", "true", "!0", "1 == 1", "(1)", "FLAG && 1", "1 || FLAG"] {
        assert!(
            matches!(
                error_of(constant, &unit),
                ErrorKind::ConstantCondition { literal } if !literal.is_empty()
            ),
            "{constant}"
        );
    }
}

#[test]
fn rejects_mismatched_operand_types() {
    let unit = Declared::witnesses();
    assert!(matches!(
        error_of("N == FLAG", &unit),
        ErrorKind::ConditionTypeMismatch { left, left_ty, right, right_ty }
            if left == "N" && left_ty == ScalarType::U32
                && right == "FLAG" && right_ty == ScalarType::Bool
    ));
    assert!(matches!(
        error_of("N == SIGNED", &unit),
        ErrorKind::ConditionTypeMismatch { left_ty, right_ty, .. }
            if left_ty == ScalarType::U32 && right_ty == ScalarType::I32
    ));
    assert!(matches!(
        error_of("THETA == !FLAG", &unit),
        ErrorKind::ConditionTypeMismatch { right, right_ty, .. }
            if right == "!FLAG" && right_ty == ScalarType::Bool
    ));
}

#[test]
fn rejects_literals_the_parameter_type_cannot_hold() {
    let unit = Declared::witnesses();
    for (source, literal, expected, other) in [
        ("N == -1", "-1", ScalarType::U32, "N"),
        ("N == 1.5", "1.5", ScalarType::U32, "N"),
        ("N == 5000000000", "5000000000", ScalarType::U32, "N"),
        ("N == true", "true", ScalarType::U32, "N"),
        (
            "SIGNED == 3000000000",
            "3000000000",
            ScalarType::I32,
            "SIGNED",
        ),
        ("FLAG == 1", "1", ScalarType::Bool, "FLAG"),
        ("0 == !FLAG", "0", ScalarType::Bool, "!FLAG"),
    ] {
        assert!(
            matches!(
                error_of(source, &unit),
                ErrorKind::ConditionLiteralMismatch { literal: l, expected: e, other: o }
                    if l == literal && e == expected && o == other
            ),
            "{source}"
        );
    }
}

#[test]
fn rejects_ordering_booleans() {
    let unit = Declared::witnesses();
    for source in [
        "FLAG < true",
        "FLAG >= FLAG",
        "!N > FLAG",
        "(N == 1) <= FLAG",
    ] {
        assert!(
            matches!(
                error_of(source, &unit),
                ErrorKind::BoolOrdering { condition } if condition == source
            ),
            "{source}"
        );
    }
}

#[test]
fn both_sides_of_a_connective_are_checked() {
    // Witness values are all falsy / zero, so a short-circuiting `&&` would never
    // reach the error on the right.
    let unit = Declared::witnesses();
    assert!(matches!(
        error_of("FLAG && NOPE", &unit),
        ErrorKind::UndeclaredConditionParam { .. }
    ));
    assert!(matches!(
        error_of("!FLAG || N == FLAG", &unit),
        ErrorKind::ConditionTypeMismatch { .. }
    ));
}

fn params(source: &str) -> Vec<&str> {
    let mut names = Vec::new();
    parse(source).for_each_param(&mut |name| names.push(name));
    names
}

#[test]
fn lists_every_parameter_it_names() {
    assert_eq!(params("A"), ["A"]);
    assert_eq!(params("!A && (B > 1 || 2 < C) && A"), ["A", "B", "C", "A"]);
    assert_eq!(params("N == 1"), ["N"]);
}
