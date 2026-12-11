fn header_and_binding_error_cases() -> Vec<(&'static str, wgsl_tmpl::ErrorKind)> {
    use wgsl_tmpl::ErrorKind;
    let sample = String::new;
    vec![
        (
            "/*! ---\nname: test\ndescription: d\n",
            ErrorKind::UnterminatedHeader,
        ),
        ("fn main() {}\n", ErrorKind::MissingHeader),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"./include/common.wgsl\"\n",
            ErrorKind::NotATemplate,
        ),
        (
            "/*! ---\nname: test\ndescription: d\nmalformed\n--- */\n",
            ErrorKind::InvalidHeaderSyntax { message: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nenv:\n--- */\n",
            ErrorKind::UnknownSection {
                section: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\n--- */\n",
            ErrorKind::MissingMetadata { key: sample() },
        ),
        (
            "/*! ---\nname: wrong\ndescription: d\n--- */\n",
            ErrorKind::NameMismatch {
                declared: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32\n  - N = u32\n--- */\n",
            ErrorKind::DuplicateDeclaration {
                name: sample(),
                first_line: 1,
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - badCase = u32\n--- */\n",
            ErrorKind::InvalidCasing {
                name: sample(),
                expected: "",
                lowers_to: "",
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Array = enum(f32)\n--- */\n",
            ErrorKind::ReservedName { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = float\n--- */\n",
            ErrorKind::UnknownParamType {
                name: sample(),
                token: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f64)\n--- */\n",
            ErrorKind::UnknownDomainType {
                name: sample(),
                token: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum()\n--- */\n",
            ErrorKind::EmptyTypeDomain { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := -1\n--- */\n",
            ErrorKind::InvalidDefault {
                name: sample(),
                expected: sample(),
                actual: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\"\n",
            ErrorKind::MissingBinding {
                name: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntest-matrix:\n  - { NOPE: 1 }\n--- */\n",
            ErrorKind::UnknownBinding {
                name: sample(),
                declared: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\" with Scalar = u32\n",
            ErrorKind::TypeNotInDomain {
                name: sample(),
                actual: sample(),
                domain: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - TILE = u32 enum(16, 32) := 16\ntest-matrix:\n  - { TILE: 64 }\n--- */\nconst T: u32 = TILE;\n",
            ErrorKind::ValueNotInDomain {
                name: sample(),
                actual: sample(),
                domain: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - WIDTH = u32(1..=64) := 16\ntest-matrix:\n  - { WIDTH: 128 }\n--- */\nconst W: u32 = WIDTH;\n",
            ErrorKind::ValueOutOfRange {
                name: sample(),
                actual: sample(),
                range: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\" with Scalar = f32, NOPE = 1\n",
            ErrorKind::UndeclaredIncludeBinding {
                include: sample(),
                param: sample(),
                declared: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\" with Scalar = f32, Scalar = f16\n",
            ErrorKind::DuplicateIncludeBinding {
                include: sample(),
                param: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\" with Scalar = Elem\n",
            ErrorKind::UnresolvableIncludeBinding {
                include: sample(),
                param: sample(),
                value: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"common\" with Scalar = f32, WITH_RMS = 1\n",
            ErrorKind::IncludeBindingMismatch {
                include: sample(),
                param: sample(),
                expected: sample(),
                found: sample(),
            },
        ),
    ]
}

fn directive_and_control_error_cases() -> Vec<(&'static str, wgsl_tmpl::ErrorKind)> {
    use wgsl_tmpl::{ConditionSyntaxError, ErrorKind, ScalarType};
    let sample = String::new;
    vec![
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\nfn main() {}\n",
            ErrorKind::UnusedParam { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\nconst N: u32 = 2u;\n",
            ErrorKind::RedeclaredParam {
                name: sample(),
                lowers_to: "",
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\nconst A: u32 = {{N}};\n",
            ErrorKind::PlaceholderOutsidePanic { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\n//!if N >\n//!endif\n",
            ErrorKind::ConditionSyntax {
                condition: sample(),
                reason: ConditionSyntaxError::Empty,
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!if NOPE\n//!endif\n",
            ErrorKind::UndeclaredConditionParam {
                name: sample(),
                declared: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32)\n--- */\n//!if Scalar\n//!endif\n",
            ErrorKind::TypeParamInCondition { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\noverrides:\n  - FAST = bool := false\n--- */\n//!if FAST\n//!endif\n",
            ErrorKind::OverrideInCondition { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\n//!if N % 0 == 0\n//!endif\n",
            ErrorKind::DivisionByZero {
                condition: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - TILE = u32 enum(16, 32) := 16\n--- */\n//!if TILE == 64\n//!endif\n",
            ErrorKind::UnreachableBranch { branch: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"needs_fn\"\n",
            ErrorKind::UnsatisfiedIncludeContract {
                include: sample(),
                requirement: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\nstruct P { x: u32 }\n@group(1) @binding(0) var<storage, read> buf: array<f32>;\nvar<push_constant> pc: P;\n",
            ErrorKind::PushConstantSlotCollision {
                group: 1,
                binding: 0,
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\nimport pkg::;\n",
            ErrorKind::InvalidWeslImport { message: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n@if(1 == 1)\nfn main() {}\n",
            ErrorKind::InvalidWeslCondAttr {
                attr: sample(),
                reason: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - FAST = bool := true\n--- */\n@if(FAST)\nfn main() {}\n",
            ErrorKind::DeclarationInWeslCondAttr {
                attr: sample(),
                name: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!if 1\n//!endif\n",
            ErrorKind::ConstantCondition { literal: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n  - F = bool := false\n--- */\n//!if N == F\n//!endif\n",
            ErrorKind::ConditionTypeMismatch {
                left: sample(),
                left_ty: ScalarType::U32,
                right: sample(),
                right_ty: ScalarType::Bool,
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - N = u32 := 1\n--- */\n//!if N == -1\n//!endif\n",
            ErrorKind::ConditionLiteralMismatch {
                literal: sample(),
                expected: ScalarType::U32,
                other: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - F = bool := false\n--- */\n//!if F < F\n//!endif\n",
            ErrorKind::BoolOrdering {
                condition: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!match Scalar\n//!endmatch\n",
            ErrorKind::UndeclaredTypeParam {
                name: sample(),
                declared: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32)\n--- */\n//!match Scalar\n//!case i32\n//!endmatch\n",
            ErrorKind::UnknownMatchVariant {
                param: sample(),
                variant: sample(),
                expected: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case f32\n//!case f32\n//!endmatch\n",
            ErrorKind::DuplicateMatchVariant {
                param: sample(),
                variant: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n//!match Scalar\n//!case f32\n//!endmatch\n",
            ErrorKind::NonExhaustiveMatch {
                param: sample(),
                missing: sample(),
            },
        ),
    ]
}

fn structure_and_placeholder_error_cases() -> Vec<(&'static str, wgsl_tmpl::ErrorKind)> {
    use wgsl_tmpl::ErrorKind;
    let sample = String::new;
    vec![
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!frobnicate\n",
            ErrorKind::UnknownDirective {
                directive: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!else\n",
            ErrorKind::DanglingElse,
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - F = bool := false\n--- */\n//!elif F\n",
            ErrorKind::DanglingElif,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!endif\n",
            ErrorKind::DanglingEndif,
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - F = bool := false\n--- */\n//!if F\n//!else\n//!else\n//!endif\n",
            ErrorKind::RepeatedElse,
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - F = bool := false\n--- */\n//!if F\n//!else\n//!elif F\n//!endif\n",
            ErrorKind::ElifAfterElse,
        ),
        (
            "/*! ---\nname: test\ndescription: d\nparams:\n  - F = bool := false\n--- */\n//!if F\n",
            ErrorKind::UnterminatedConditional { count: 1 },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!case f32\n",
            ErrorKind::DanglingCase,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!endmatch\n",
            ErrorKind::DanglingEndMatch,
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32)\n--- */\n//!match Scalar\n//!else\n//!case f32\n//!endmatch\n",
            ErrorKind::CaseAfterElse,
        ),
        (
            "/*! ---\nname: test\ndescription: d\ntypes:\n  - Scalar = enum(f32)\n--- */\n//!match Scalar\n",
            ErrorKind::UnterminatedMatch,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!include \"nonexistent\"\n",
            ErrorKind::UnknownInclude {
                name: sample(),
                available: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\nfn main() {\n//!include \"common\" with Scalar = f32\n}\n",
            ErrorKind::IncludeInsideBlock { target: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\nfn main() {\n    import pkg::item;\n}\n",
            ErrorKind::ImportInsideBlock {
                statement: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!panic \"{{X\"\n",
            ErrorKind::UnterminatedPlaceholder,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!panic \"X}}\"\n",
            ErrorKind::StrayPlaceholderClose,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!panic \"{{}}\"\n",
            ErrorKind::EmptyPlaceholder,
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!panic \"{{X-Y}}\"\n",
            ErrorKind::InvalidPlaceholder { name: sample() },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n//!panic \"{{X}}\"\n",
            ErrorKind::UnboundPanicPlaceholder {
                name: sample(),
                available: sample(),
            },
        ),
        (
            "/*! ---\nname: test\ndescription: d\n--- */\n/* unclosed comment\nfn main() {}\n",
            ErrorKind::UnterminatedBlockComment,
        ),
    ]
}

#[test]
fn every_validation_reachable_error_kind_is_exercised_by_source_and_dir_validation() {
    use std::{collections::HashSet, fs, mem::discriminant, path::PathBuf};

    use wgsl_tmpl::{ErrorKind, KnownFragments, build_support::lint_shader_dir, validate_source};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if self.0.exists() {
                fs::remove_dir_all(&self.0).unwrap_or_else(|err| {
                    panic!("cleanup failed for {}: {err}", self.0.display());
                });
            }
        }
    }

    const COMMON: &str = "\
/*! ---
name: common
description: shared fragment
types:
  - Scalar = enum(f32, f16)
params:
  - WITH_RMS = bool := false
--- */
const _RMS: bool = WITH_RMS;
fn half(x: Scalar) -> Scalar { return x; }
";

    const NEEDS_FN: &str = "\
/*! ---
name: needs_fn
description: fragment with typed requires contract
requires:
  - fn required_helper
--- */
fn call_it() -> f32 { return required_helper(); }
";

    let mut table = header_and_binding_error_cases();
    table.extend(directive_and_control_error_cases());
    table.extend(structure_and_placeholder_error_cases());
    let table = &table[..];

    let mut seen_discriminants = HashSet::new();
    for (_, expected) in table {
        assert!(
            expected.is_validation_reachable(),
            "{expected:?} is not classified as validation-reachable"
        );
        assert!(
            seen_discriminants.insert(discriminant(expected)),
            "duplicate table row for {expected:?}"
        );
    }
    assert_eq!(
        seen_discriminants.len(),
        ErrorKind::VALIDATION_REACHABLE_COUNT,
        "table must cover every validation-reachable ErrorKind variant"
    );

    let known = KnownFragments::parse([
        ("include/common.tmpl.wgsl", COMMON),
        ("include/needs_fn.tmpl.wgsl", NEEDS_FN),
    ])
    .unwrap();
    let root = std::env::temp_dir().join(format!("wgsl-tmpl-table-{}", std::process::id()));
    let _cleanup = Cleanup(root.clone());
    let include_dir = root.join("include");
    fs::create_dir_all(&include_dir).unwrap();
    fs::write(include_dir.join("common.tmpl.wgsl"), COMMON).unwrap();
    fs::write(include_dir.join("needs_fn.tmpl.wgsl"), NEEDS_FN).unwrap();

    for (index, (source, expected)) in table.iter().enumerate() {
        let source_err = validate_source("test.tmpl.wgsl", source, &known)
            .expect_err("table entry must fail validate_source");
        assert_eq!(
            discriminant(source_err.kind()),
            discriminant(expected),
            "row {index} validate_source mismatch: got {:?}, expected {:?}",
            source_err.kind(),
            expected
        );

        fs::write(root.join("test.tmpl.wgsl"), source).unwrap();
        let report = lint_shader_dir(&root);
        assert_eq!(
            report.errors.len(),
            1,
            "row {index} lint_shader_dir must report 1 error, got {:?}",
            report.errors
        );
        assert_eq!(
            discriminant(report.errors[0].kind()),
            discriminant(expected),
            "row {index} lint_shader_dir mismatch: got {:?}, expected {:?}",
            report.errors[0].kind(),
            expected
        );
    }
}
