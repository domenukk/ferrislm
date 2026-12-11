use super::{Error, ErrorKind};

#[test]
fn include_binding_mismatch_formats_deterministic_diagnostic() {
    let err = Error::new(
        "norm.tmpl.wgsl",
        7,
        ErrorKind::IncludeBindingMismatch {
            include: "./include/quant4.tmpl.wgsl".to_owned(),
            param: "Scalar".to_owned(),
            expected: "enum(f32, f16)".to_owned(),
            found: "`Scalar`, a type parameter over enum(f32, f16, i32)".to_owned(),
        },
    );
    assert_eq!(
        err.to_string(),
        "norm.tmpl.wgsl:7: include \"./include/quant4.tmpl.wgsl\" declares `Scalar` as enum(f32, f16), but `with` binds it to `Scalar`, a type parameter over enum(f32, f16, i32)"
    );
    assert!(err.kind().is_validation_reachable());
}

#[test]
fn unused_param_formats_deterministic_diagnostic() {
    let err = Error::new(
        "scale.tmpl.wgsl",
        12,
        ErrorKind::UnusedParam {
            name: "WITH_MASK".to_owned(),
        },
    );
    assert_eq!(
        err.to_string(),
        "scale.tmpl.wgsl:12: unused declaration `WITH_MASK`; reference it in the body or remove it from the frontmatter"
    );
    assert!(err.kind().is_validation_reachable());
}

#[test]
fn binding_kind_mismatch_formats_deterministic_diagnostic() {
    let err = Error::new(
        "<root>",
        5,
        ErrorKind::BindingKindMismatch {
            name: "Scalar".to_owned(),
            expected: "type parameter enum(f32, f16)".to_owned(),
            actual: "a value of type `u32`".to_owned(),
        },
    );
    assert_eq!(
        err.to_string(),
        "<root>:5: `Scalar` is declared as type parameter enum(f32, f16), but was bound to a value of type `u32`"
    );
    assert!(!err.kind().is_validation_reachable());
}

fn header_and_binding_variants() -> Vec<ErrorKind> {
    let s = String::new;
    vec![
        ErrorKind::UnterminatedHeader,
        ErrorKind::MissingHeader,
        ErrorKind::NotATemplate,
        ErrorKind::InvalidHeaderSyntax { message: s() },
        ErrorKind::UnknownSection {
            section: s(),
            expected: s(),
        },
        ErrorKind::MissingMetadata { key: s() },
        ErrorKind::NameMismatch {
            declared: s(),
            expected: s(),
        },
        ErrorKind::DuplicateDeclaration {
            name: s(),
            first_line: 1,
        },
        ErrorKind::InvalidCasing {
            name: s(),
            expected: "",
            lowers_to: "",
        },
        ErrorKind::ReservedName { name: s() },
        ErrorKind::UnknownParamType {
            name: s(),
            token: s(),
            expected: s(),
        },
        ErrorKind::UnknownDomainType {
            name: s(),
            token: s(),
        },
        ErrorKind::EmptyTypeDomain { name: s() },
        ErrorKind::InvalidDefault {
            name: s(),
            expected: s(),
            actual: s(),
        },
        ErrorKind::MissingTestMatrix { stem: s() },
        ErrorKind::MissingBinding {
            name: s(),
            expected: s(),
        },
        ErrorKind::UnknownBinding {
            name: s(),
            declared: s(),
        },
        ErrorKind::TypeNotInDomain {
            name: s(),
            actual: s(),
            domain: s(),
        },
        ErrorKind::ValueNotInDomain {
            name: s(),
            actual: s(),
            domain: s(),
        },
        ErrorKind::ValueOutOfRange {
            name: s(),
            actual: s(),
            range: s(),
        },
        ErrorKind::ValueTypeMismatch {
            name: s(),
            expected: crate::param::ScalarType::U32,
            actual: crate::param::ScalarType::Bool,
        },
        ErrorKind::BindingKindMismatch {
            name: s(),
            expected: s(),
            actual: s(),
        },
        ErrorKind::NonFiniteValue {
            name: s(),
            actual: s(),
        },
        ErrorKind::UndeclaredIncludeBinding {
            include: s(),
            param: s(),
            declared: s(),
        },
        ErrorKind::DuplicateIncludeBinding {
            include: s(),
            param: s(),
        },
        ErrorKind::UnresolvableIncludeBinding {
            include: s(),
            param: s(),
            value: s(),
            expected: s(),
        },
        ErrorKind::IncludeBindingMismatch {
            include: s(),
            param: s(),
            expected: s(),
            found: s(),
        },
    ]
}

fn body_and_structure_variants() -> Vec<ErrorKind> {
    let s = String::new;
    vec![
        ErrorKind::UnusedParam { name: s() },
        ErrorKind::RedeclaredParam {
            name: s(),
            lowers_to: "",
        },
        ErrorKind::ConflictingDeclaration {
            name: s(),
            first: s(),
            second: s(),
        },
        ErrorKind::PlaceholderOutsidePanic { name: s() },
        ErrorKind::ConditionSyntax {
            condition: s(),
            reason: crate::condition::ConditionSyntaxError::Empty,
        },
        ErrorKind::UndeclaredConditionParam {
            name: s(),
            declared: s(),
        },
        ErrorKind::TypeParamInCondition { name: s() },
        ErrorKind::OverrideInCondition { name: s() },
        ErrorKind::DivisionByZero { condition: s() },
        ErrorKind::ConstantCondition { literal: s() },
        ErrorKind::ConditionTypeMismatch {
            left: s(),
            left_ty: crate::param::ScalarType::U32,
            right: s(),
            right_ty: crate::param::ScalarType::Bool,
        },
        ErrorKind::ConditionLiteralMismatch {
            literal: s(),
            expected: crate::param::ScalarType::U32,
            other: s(),
        },
        ErrorKind::BoolOrdering { condition: s() },
        ErrorKind::UndeclaredTypeParam {
            name: s(),
            declared: s(),
        },
        ErrorKind::UnknownMatchVariant {
            param: s(),
            variant: s(),
            expected: s(),
        },
        ErrorKind::DuplicateMatchVariant {
            param: s(),
            variant: s(),
        },
        ErrorKind::NonExhaustiveMatch {
            param: s(),
            missing: s(),
        },
        ErrorKind::ExplicitPanic { message: s() },
        ErrorKind::AssertionFailed {
            condition: s(),
            message: s(),
        },
        ErrorKind::UnreachableBranch { branch: s() },
        ErrorKind::UnsatisfiedIncludeContract {
            include: s(),
            requirement: s(),
        },
        ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0,
        },
        ErrorKind::InvalidWeslImport { message: s() },
        ErrorKind::InvalidWeslCondAttr {
            attr: s(),
            reason: s(),
        },
        ErrorKind::DeclarationInWeslCondAttr {
            attr: s(),
            name: s(),
        },
        ErrorKind::UnknownDirective { directive: s() },
        ErrorKind::DanglingElse,
        ErrorKind::DanglingElif,
        ErrorKind::DanglingEndif,
        ErrorKind::RepeatedElse,
        ErrorKind::ElifAfterElse,
        ErrorKind::UnterminatedConditional { count: 1 },
        ErrorKind::DanglingCase,
        ErrorKind::DanglingEndMatch,
        ErrorKind::CaseAfterElse,
        ErrorKind::UnterminatedMatch,
        ErrorKind::UnknownInclude {
            name: s(),
            available: s(),
        },
        ErrorKind::IncludeCycle { chain: s() },
        ErrorKind::IncludeInsideBlock { target: s() },
        ErrorKind::ImportInsideBlock { statement: s() },
        ErrorKind::UnterminatedPlaceholder,
        ErrorKind::StrayPlaceholderClose,
        ErrorKind::EmptyPlaceholder,
        ErrorKind::InvalidPlaceholder { name: s() },
        ErrorKind::UnboundPanicPlaceholder {
            name: s(),
            available: s(),
        },
        ErrorKind::UnterminatedBlockComment,
        ErrorKind::NotARustModule { name: s() },
        ErrorKind::FieldCollision {
            first: s(),
            second: s(),
            field: s(),
        },
        ErrorKind::ReservedRustName {
            name: s(),
            lowered: s(),
            reason: "",
        },
        ErrorKind::Io { message: s() },
        ErrorKind::DuplicateStem {
            stem: s(),
            first: s(),
            second: s(),
        },
        ErrorKind::NoSupportedFallback {
            shader: s(),
            available: s(),
            missing_summary: s(),
        },
        ErrorKind::MissingPortableFallback {
            shader: s(),
            missing_summary: s(),
        },
        ErrorKind::DeclarationsMutated { details: s() },
    ]
}

const fn variant_slot(kind: &ErrorKind) -> usize {
    match kind {
        ErrorKind::UnterminatedHeader => 0,
        ErrorKind::MissingHeader => 1,
        ErrorKind::NotATemplate => 2,
        ErrorKind::InvalidHeaderSyntax { .. } => 3,
        ErrorKind::UnknownSection { .. } => 4,
        ErrorKind::MissingMetadata { .. } => 5,
        ErrorKind::NameMismatch { .. } => 6,
        ErrorKind::DuplicateDeclaration { .. } => 7,
        ErrorKind::InvalidCasing { .. } => 8,
        ErrorKind::ReservedName { .. } => 9,
        ErrorKind::UnknownParamType { .. } => 10,
        ErrorKind::UnknownDomainType { .. } => 11,
        ErrorKind::EmptyTypeDomain { .. } => 12,
        ErrorKind::InvalidDefault { .. } => 13,
        ErrorKind::MissingTestMatrix { .. } => 14,
        ErrorKind::MissingBinding { .. } => 15,
        ErrorKind::UnknownBinding { .. } => 16,
        ErrorKind::TypeNotInDomain { .. } => 17,
        ErrorKind::ValueTypeMismatch { .. } => 18,
        ErrorKind::BindingKindMismatch { .. } => 19,
        ErrorKind::NonFiniteValue { .. } => 20,
        ErrorKind::UndeclaredIncludeBinding { .. } => 21,
        ErrorKind::DuplicateIncludeBinding { .. } => 22,
        ErrorKind::UnresolvableIncludeBinding { .. } => 23,
        ErrorKind::IncludeBindingMismatch { .. } => 24,
        ErrorKind::UnusedParam { .. } => 25,
        ErrorKind::RedeclaredParam { .. } => 26,
        ErrorKind::ConflictingDeclaration { .. } => 27,
        ErrorKind::PlaceholderOutsidePanic { .. } => 28,
        ErrorKind::ConditionSyntax { .. } => 29,
        ErrorKind::UndeclaredConditionParam { .. } => 30,
        ErrorKind::TypeParamInCondition { .. } => 31,
        ErrorKind::ConstantCondition { .. } => 32,
        ErrorKind::ConditionTypeMismatch { .. } => 33,
        ErrorKind::ConditionLiteralMismatch { .. } => 34,
        ErrorKind::BoolOrdering { .. } => 35,
        ErrorKind::UndeclaredTypeParam { .. } => 36,
        ErrorKind::UnknownMatchVariant { .. } => 37,
        ErrorKind::DuplicateMatchVariant { .. } => 38,
        ErrorKind::NonExhaustiveMatch { .. } => 39,
        ErrorKind::ExplicitPanic { .. } => 40,
        ErrorKind::UnknownDirective { .. } => 41,
        ErrorKind::DanglingElse => 42,
        ErrorKind::DanglingElif => 43,
        ErrorKind::DanglingEndif => 44,
        ErrorKind::RepeatedElse => 45,
        ErrorKind::ElifAfterElse => 46,
        ErrorKind::UnterminatedConditional { .. } => 47,
        ErrorKind::DanglingCase => 48,
        ErrorKind::DanglingEndMatch => 49,
        ErrorKind::CaseAfterElse => 50,
        ErrorKind::UnterminatedMatch => 51,
        ErrorKind::UnknownInclude { .. } => 52,
        ErrorKind::IncludeCycle { .. } => 53,
        ErrorKind::IncludeInsideBlock { .. } => 54,
        ErrorKind::UnterminatedPlaceholder => 55,
        ErrorKind::StrayPlaceholderClose => 56,
        ErrorKind::EmptyPlaceholder => 57,
        ErrorKind::InvalidPlaceholder { .. } => 58,
        ErrorKind::UnboundPanicPlaceholder { .. } => 59,
        ErrorKind::NotARustModule { .. } => 60,
        ErrorKind::FieldCollision { .. } => 61,
        ErrorKind::ReservedRustName { .. } => 62,
        ErrorKind::Io { .. } => 63,
        ErrorKind::DuplicateStem { .. } => 64,
        ErrorKind::ValueNotInDomain { .. } => 65,
        ErrorKind::ValueOutOfRange { .. } => 66,
        ErrorKind::OverrideInCondition { .. } => 67,
        ErrorKind::DivisionByZero { .. } => 68,
        ErrorKind::AssertionFailed { .. } => 69,
        ErrorKind::UnreachableBranch { .. } => 70,
        ErrorKind::UnsatisfiedIncludeContract { .. } => 71,
        ErrorKind::PushConstantSlotCollision { .. } => 72,
        ErrorKind::InvalidWeslImport { .. } => 73,
        ErrorKind::InvalidWeslCondAttr { .. } => 74,
        ErrorKind::DeclarationInWeslCondAttr { .. } => 75,
        ErrorKind::ImportInsideBlock { .. } => 76,
        ErrorKind::UnterminatedBlockComment => 77,
        ErrorKind::NoSupportedFallback { .. } => 78,
        ErrorKind::MissingPortableFallback { .. } => 79,
        ErrorKind::DeclarationsMutated { .. } => 80,
    }
}

#[test]
fn validation_reachable_count_matches_exhaustive_variant_list() {
    const TOTAL_VARIANTS: usize = 81;
    let mut all = header_and_binding_variants();
    all.extend(body_and_structure_variants());
    let mut seen = [false; TOTAL_VARIANTS];
    let mut reachable = 0_usize;
    for kind in &all {
        let slot = variant_slot(kind);
        assert!(!seen[slot], "duplicate sample for variant slot {slot}");
        seen[slot] = true;
        if kind.is_validation_reachable() {
            reachable += 1;
        }
    }
    assert!(
        seen.iter().all(|&present| present),
        "every ErrorKind variant must appear in the exhaustive sample list"
    );
    assert_eq!(reachable, ErrorKind::VALIDATION_REACHABLE_COUNT);
}
