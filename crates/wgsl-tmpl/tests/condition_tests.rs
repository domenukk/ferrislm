// verification-level: V5
//! End-to-end tests of `//!if` / `//!elif` conditions: `md-tmpl`'s grammar, evaluated at
//! expansion and type-checked at build time against declared types alone.
#![cfg(test)]

use wgsl_tmpl::{ErrorKind, KnownFragments, Template, validate_source};

/// A unit whose conditional arms each emit a distinct marker constant.
const TIERED: &str = r"/*! ---
name: tiered
description: Picks a reduction strategy from the workgroup size and flags
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool := false
  - ROPE_THETA = f32 := 10000.0
--- */
//!if SUBGROUP && WORKGROUP_SIZE >= 64
const STRATEGY: u32 = 1u;
//!elif !SUBGROUP && (WORKGROUP_SIZE == 32 || WORKGROUP_SIZE == 128)
const STRATEGY: u32 = 2u;
//!elif ROPE_THETA != 10000.0
const STRATEGY: u32 = 3u;
//!else
const STRATEGY: u32 = 4u;
//!endif
";

const UNIT: &str = "tiered.tmpl.wgsl";

/// Expands [`TIERED`] and returns which `STRATEGY` arm it emitted, or why it could not:
/// an expansion error, or anything other than exactly one arm.
fn strategy(workgroup_size: u32, subgroup: bool, rope_theta: f32) -> Result<u32, String> {
    let expanded = Template::new(TIERED)
        .define_u32("WORKGROUP_SIZE", workgroup_size)
        .define_bool("SUBGROUP", subgroup)
        .define_f32("ROPE_THETA", rope_theta)
        .expand()
        .map_err(|error| error.to_string())?;
    let arms: Vec<&str> = expanded
        .lines()
        .filter(|line| line.starts_with("const STRATEGY"))
        .collect();
    match arms.as_slice() {
        ["const STRATEGY: u32 = 1u;"] => Ok(1),
        ["const STRATEGY: u32 = 2u;"] => Ok(2),
        ["const STRATEGY: u32 = 3u;"] => Ok(3),
        ["const STRATEGY: u32 = 4u;"] => Ok(4),
        other => Err(format!("expected exactly one STRATEGY arm, got {other:?}")),
    }
}

/// The error `validate_source` reports for `source`, or `None` if it validates.
fn validation_error(source: &str) -> Option<ErrorKind> {
    validate_source(UNIT, source, &KnownFragments::new())
        .err()
        .map(|error| error.kind().clone())
}

#[test]
fn comparisons_and_connectives_select_exactly_one_arm() {
    assert_eq!(strategy(64, true, 10000.0), Ok(1));
    assert_eq!(strategy(256, true, 10000.0), Ok(1));
    assert_eq!(strategy(32, true, 10000.0), Ok(4));
    assert_eq!(strategy(32, false, 10000.0), Ok(2));
    assert_eq!(strategy(128, false, 10000.0), Ok(2));
    assert_eq!(strategy(64, false, 10000.0), Ok(4));
    assert_eq!(strategy(64, false, 500_000.0), Ok(3));
}

#[test]
fn the_tiered_template_validates_without_arguments() {
    validate_source(UNIT, TIERED, &KnownFragments::new()).expect("every condition type-checks");
}

#[test]
fn bare_numbers_are_truthy_when_non_zero() {
    let source = r"/*! ---
name: tiered
description: Bare numeric truthiness
params:
  - PADDING = u32
--- */
//!if PADDING
const PADDED: bool = true;
//!else
const PADDED: bool = false;
//!endif
";
    validate_source(UNIT, source, &KnownFragments::new()).expect("numbers have truthiness");
    let padded = |padding: u32| {
        Template::new(source)
            .define_u32("PADDING", padding)
            .expand()
            .expect("expands")
    };
    assert!(padded(3).contains("const PADDED: bool = true;"));
    assert!(padded(0).contains("const PADDED: bool = false;"));
}

#[test]
fn conditions_inside_an_unselected_arm_are_still_validated() {
    let source = TIERED.replace(
        "//!elif ROPE_THETA != 10000.0",
        "//!elif ROPE_THETA != WORKGROUP_SIZE",
    );
    assert!(matches!(
        validation_error(&source).expect("rejected"),
        ErrorKind::ConditionTypeMismatch { left, right, .. }
            if left == "ROPE_THETA" && right == "WORKGROUP_SIZE"
    ));
}

#[test]
fn literals_must_be_readable_as_the_parameter_type() {
    let source = TIERED.replace("WORKGROUP_SIZE == 32", "WORKGROUP_SIZE == -32");
    assert!(matches!(
        validation_error(&source).expect("rejected"),
        ErrorKind::ConditionLiteralMismatch { literal, other, .. }
            if literal == "-32" && other == "WORKGROUP_SIZE"
    ));
    let err = Template::new(source)
        .define_u32("WORKGROUP_SIZE", 64)
        .define_bool("SUBGROUP", true)
        .expand()
        .expect_err("expansion applies the same rule");
    assert!(matches!(
        err.kind(),
        ErrorKind::ConditionLiteralMismatch { literal, .. } if literal == "-32"
    ));
}

#[test]
fn a_type_parameter_in_a_condition_is_redirected_to_match() {
    let source = r"/*! ---
name: tiered
description: Type parameters have no truth value
types:
  - Scalar = enum(f32, f16)
--- */
//!if Scalar
//!endif
";
    assert!(matches!(
        validation_error(source).expect("rejected"),
        ErrorKind::TypeParamInCondition { name } if name == "Scalar"
    ));
}

#[test]
fn a_constant_condition_is_rejected() {
    let source = TIERED.replace("//!elif ROPE_THETA", "//!elif 1 || ROPE_THETA");
    assert!(matches!(
        validation_error(&source).expect("rejected"),
        ErrorKind::ConstantCondition { literal } if literal == "1"
    ));
}

#[test]
fn ordering_booleans_is_rejected() {
    let source = TIERED.replace("SUBGROUP && WORKGROUP_SIZE >= 64", "SUBGROUP > false");
    assert!(matches!(
        validation_error(&source).expect("rejected"),
        ErrorKind::BoolOrdering { condition } if condition == "SUBGROUP > false"
    ));
}

#[test]
fn a_malformed_condition_names_its_reason() {
    let source = TIERED.replace(
        "SUBGROUP && WORKGROUP_SIZE >= 64",
        "SUBGROUP & WORKGROUP_SIZE",
    );
    let err = validation_error(&source).expect("rejected");
    assert!(
        matches!(
            &err,
            ErrorKind::ConditionSyntax { condition, .. } if condition == "SUBGROUP & WORKGROUP_SIZE"
        ),
        "{err:?}"
    );
    assert!(
        err.to_string().contains("unexpected character `&`"),
        "{err}"
    );
}

#[test]
fn a_parameter_referenced_only_in_a_comparison_counts_as_used() {
    let source = r#"/*! ---
name: tiered
description: Referenced only by a comparison
params:
  - WORKGROUP_SIZE = u32
  - LIMIT = u32 := 64
--- */
//!if WORKGROUP_SIZE > LIMIT
//!panic "WORKGROUP_SIZE={{WORKGROUP_SIZE}} exceeds LIMIT={{LIMIT}}"
//!endif
@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {}
"#;
    validate_source(UNIT, source, &KnownFragments::new()).expect("LIMIT is used by the condition");
    let err = Template::new(source)
        .define_u32("WORKGROUP_SIZE", 128)
        .expand()
        .expect_err("the guard fires");
    assert!(matches!(
        err.kind(),
        ErrorKind::ExplicitPanic { message } if message == "WORKGROUP_SIZE=128u exceeds LIMIT=64u"
    ));
    Template::new(source)
        .define_u32("WORKGROUP_SIZE", 64)
        .expand()
        .expect("the guard is quiet at the limit");
}
