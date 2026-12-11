use super::{Header, Unreferenced, contains_ident, include_stem, normalize_include_key};
use crate::{
    directive::Directive,
    error::{Error, ErrorKind, Result},
    param::{ScalarType, ScalarValue, WgslType},
};

const WELL_FORMED: &str = "\
/*! ---
name: argmax
description: Greedy token selection
types:
  - Scalar = enum(f32, f16) := f32
params:
  - WORKGROUP_SIZE = u32
  - WITH_MASK = bool := false
--- */
alias Logit = Scalar;
const LANES: u32 = WORKGROUP_SIZE;
//!if WITH_MASK
//!endif
";

fn parse_err(source: &str) -> ErrorKind {
    Header::parse("<test>", source)
        .expect_err("expected a header error")
        .kind()
        .clone()
}

#[test]
fn parses_metadata_types_and_params() {
    let header = Header::parse("<test>", WELL_FORMED).unwrap();
    let metadata = header.metadata.as_ref().unwrap();
    assert_eq!(metadata.name, "argmax");
    assert_eq!(metadata.description, "Greedy token selection");

    let scalar = &header.types["Scalar"];
    assert_eq!(scalar.variants, [WgslType::F32, WgslType::F16]);
    assert_eq!(scalar.default, Some(WgslType::F32));

    assert_eq!(header.params["WORKGROUP_SIZE"].ty, ScalarType::U32);
    assert_eq!(header.params["WORKGROUP_SIZE"].default, None);
    assert_eq!(
        header.params["WITH_MASK"].default,
        Some(ScalarValue::Bool(false))
    );
    check_unused(&header, WELL_FORMED).unwrap();
}

/// Runs the unused check the way the body walks do: every line through the tracker.
fn check_unused(header: &Header, source: &str) -> Result<()> {
    let mut unreferenced = Unreferenced::of(header);
    for (index, line) in source.lines().enumerate().skip(header.end_line) {
        match Directive::parse(line) {
            Some(Ok(directive)) => {
                unreferenced.note_directive(&directive);
            }
            Some(Err(rejection)) => {
                return Err(Error::new("<test>", index, rejection.into_kind()));
            }
            None => unreferenced.note_source(line),
        }
    }
    unreferenced.finish("<test>", header)
}

#[test]
fn a_source_without_frontmatter_declares_nothing() {
    let header = Header::parse("<test>", "fn main() {}").unwrap();
    assert!(header.metadata.is_none());
    assert_eq!(header.end_line, 0);
    assert!(header.types.is_empty() && header.params.is_empty());
}

#[test]
fn rejects_missing_metadata_and_unknown_sections() {
    assert!(matches!(
        parse_err("/*! ---\nname: x\n--- */\n"),
        ErrorKind::MissingMetadata { key } if key == "description"
    ));
    assert!(matches!(
        parse_err("/*! ---\nname: x\ndescription: d\nenv:\n--- */\n"),
        ErrorKind::UnknownSection { section, .. } if section == "env"
    ));
    assert!(matches!(
        parse_err("/*! ---\nname: x\ndescription: d\n"),
        ErrorKind::UnterminatedHeader
    ));
}

#[test]
fn rejects_casing_reserved_names_and_duplicates() {
    let head = "/*! ---\nname: x\ndescription: d\n";
    assert!(matches!(
        parse_err(&format!("{head}types:\n  - SCALAR = enum(f32)\n--- */\n")),
        ErrorKind::InvalidCasing { expected, .. } if expected == "PascalCase"
    ));
    assert!(matches!(
        parse_err(&format!("{head}params:\n  - workgroup = u32\n--- */\n")),
        ErrorKind::InvalidCasing { expected, .. } if expected == "SCREAMING_SNAKE_CASE"
    ));
    assert!(matches!(
        parse_err(&format!("{head}types:\n  - Array = enum(f32)\n--- */\n")),
        ErrorKind::ReservedName { name } if name == "Array"
    ));
    assert!(matches!(
        parse_err(&format!(
            "{head}params:\n  - N = u32\n  - N = bool\n--- */\n"
        )),
        ErrorKind::DuplicateDeclaration { name, .. } if name == "N"
    ));
}

#[test]
fn rejects_unknown_annotations_and_invalid_defaults() {
    let head = "/*! ---\nname: x\ndescription: d\n";
    assert!(matches!(
        parse_err(&format!("{head}params:\n  - N = u23\n--- */\n")),
        ErrorKind::UnknownParamType { token, .. } if token == "u23"
    ));
    assert!(matches!(
        parse_err(&format!("{head}params:\n  - N = u32 := -1\n--- */\n")),
        ErrorKind::InvalidDefault { .. }
    ));
    assert!(matches!(
        parse_err(&format!("{head}types:\n  - Elem = enum(f64)\n--- */\n")),
        ErrorKind::UnknownDomainType { token, .. } if token == "f64"
    ));
    assert!(matches!(
        parse_err(&format!("{head}types:\n  - Elem = [f32, f16]\n--- */\n")),
        ErrorKind::InvalidHeaderSyntax { .. }
    ));
    assert!(matches!(
        parse_err(&format!("{head}params:\n  - N: u32 = 4\n--- */\n")),
        ErrorKind::InvalidCasing { .. } | ErrorKind::InvalidHeaderSyntax { .. }
    ));
}

#[test]
fn rejects_a_declaration_the_body_never_mentions() {
    let source = "\
/*! ---
name: x
description: d
params:
  - UNUSED_KNOB = u32 := 1
--- */
fn main() {}
";
    let header = Header::parse("<test>", source).unwrap();
    assert!(matches!(
        check_unused(&header, source).unwrap_err().kind(),
        ErrorKind::UnusedParam { name } if name == "UNUSED_KNOB"
    ));

    let redeclared = source.replace("fn main() {}", "const UNUSED_KNOB: u32 = 2u;");
    let header = Header::parse("<test>", &redeclared).unwrap();
    assert!(matches!(
        header
            .check_redeclaration("<test>", 8, "const UNUSED_KNOB: u32 = 2u;")
            .unwrap_err()
            .kind(),
        ErrorKind::RedeclaredParam { name, lowers_to } if name == "UNUSED_KNOB" && *lowers_to == "const"
    ));
    header
        .check_redeclaration("<test>", 8, "const OTHER: u32 = 2u;")
        .unwrap();
}

#[test]
fn a_mention_inside_a_line_comment_is_not_a_use() {
    let source = "\
/*! ---
name: x
description: d
params:
  - UNUSED_KNOB = u32 := 1
--- */
fn main() {} // tune UNUSED_KNOB later
";
    let header = Header::parse("<test>", source).unwrap();
    assert!(matches!(
        check_unused(&header, source).unwrap_err().kind(),
        ErrorKind::UnusedParam { name } if name == "UNUSED_KNOB"
    ));

    let block_commented = "\
/*! ---
name: x
description: d
params:
  - UNUSED_KNOB = u32 := 1
--- */
/* outer
   /* inner */
   UNUSED_KNOB
*/
fn main() {}
";
    let header = Header::parse("<test>", block_commented).unwrap();
    assert!(matches!(
        check_unused(&header, block_commented).unwrap_err().kind(),
        ErrorKind::UnusedParam { name } if name == "UNUSED_KNOB"
    ));

    let used = source.replace(
        "fn main() {} // tune UNUSED_KNOB later",
        "const K: u32 = UNUSED_KNOB; // UNUSED_KNOB",
    );
    let header = Header::parse("<test>", &used).unwrap();
    check_unused(&header, &used).unwrap();
}

#[test]
fn identifier_search_respects_word_boundaries() {
    assert!(contains_ident(
        "var<workgroup> a: array<f32, WORKGROUP>;",
        "WORKGROUP"
    ));
    assert!(!contains_ident(
        "const WORKGROUP_SIZE: u32 = 4u;",
        "WORKGROUP"
    ));
    assert!(contains_ident("alias Logit = Scalar;", "Scalar"));
}

#[test]
fn include_targets_normalize_to_keys_and_stems() {
    assert_eq!(
        normalize_include_key("./include/reduce.tmpl.wgsl"),
        "include/reduce"
    );
    assert_eq!(include_stem("./include/reduce.tmpl.wgsl"), "reduce");
    assert_eq!(include_stem("reduce"), "reduce");
}

#[test]
fn test_defaults_provides_fallbacks_only_for_test_matrix() {
    use crate::param::ScalarValue;

    let source = "/*! ---
name: test_defaults_example
description: test-defaults fallback check
params:
  - PREVIEW = bool
  - SPEC_LOG_MODE = i32
  - BUFFER_MODE = bool
test-defaults:
  - SPEC_LOG_MODE = 0
  - BUFFER_MODE = false
test-matrix:
  - { PREVIEW: true }
  - { PREVIEW: false, BUFFER_MODE: true }
--- */
const P: bool = PREVIEW;
const L: i32 = SPEC_LOG_MODE;
const B: bool = BUFFER_MODE;
";
    let header = Header::parse("<test>", source).unwrap();
    // Runtime params must NOT have defaults:
    assert!(header.params["PREVIEW"].default.is_none());
    assert!(header.params["SPEC_LOG_MODE"].default.is_none());
    assert!(header.params["BUFFER_MODE"].default.is_none());

    // Test matrix points inherit from test-defaults unless overridden:
    let pts = &header.test_matrix;
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[0].params["PREVIEW"], ScalarValue::Bool(true));
    assert_eq!(pts[0].params["SPEC_LOG_MODE"], ScalarValue::I32(0));
    assert_eq!(pts[0].params["BUFFER_MODE"], ScalarValue::Bool(false));
    assert_eq!(pts[1].params["PREVIEW"], ScalarValue::Bool(false));
    assert_eq!(pts[1].params["SPEC_LOG_MODE"], ScalarValue::I32(0));
    assert_eq!(pts[1].params["BUFFER_MODE"], ScalarValue::Bool(true));
}

#[test]
fn const_reference_defaults_inherit_from_earlier_declarations() {
    use crate::param::ScalarValue;

    let source = "/*! ---
name: ref_defaults
description: const-reference default check
types:
  - InputPixel = enum(vec4<f32>, vec4<f16>) := vec4<f32>
  - OutputPixel = enum(vec4<f32>, vec4<f16>) := InputPixel
params:
  - WORKGROUP_X = u32 := 16
  - WORKGROUP_Y = u32 := WORKGROUP_X
--- */
alias In = InputPixel;
alias Out = OutputPixel;
const WX: u32 = WORKGROUP_X;
const WY: u32 = WORKGROUP_Y;
";
    let header = Header::parse("<test>", source).unwrap();
    assert_eq!(header.types["InputPixel"].default, Some(WgslType::Vec4F32));
    assert_eq!(header.types["OutputPixel"].default, Some(WgslType::Vec4F32));
    assert_eq!(
        header.params["WORKGROUP_X"].default,
        Some(ScalarValue::U32(16))
    );
    assert_eq!(
        header.params["WORKGROUP_Y"].default,
        Some(ScalarValue::U32(16))
    );

    let expanded = crate::Template::new(source).expand().unwrap();
    assert!(
        expanded.contains("alias InputPixel = vec4<f32>;"),
        "{expanded}"
    );
    assert!(
        expanded.contains("alias OutputPixel = vec4<f32>;"),
        "{expanded}"
    );
    assert!(
        expanded.contains("const WORKGROUP_X: u32 = 16u;"),
        "{expanded}"
    );
    assert!(
        expanded.contains("const WORKGROUP_Y: u32 = 16u;"),
        "{expanded}"
    );
}

#[test]
fn vector_type_domains_and_match_dispatch_work_with_auto_f16() {
    let source = "/*! ---
name: vec_pixel
description: vector type domain with match and auto enable f16
types:
  - Pixel = enum(vec4<f32>, vec4<f16>) := vec4<f16>
--- */
//!match Pixel
//!case vec4<f32>
fn zero_pixel() -> Pixel { return vec4<f32>(0.0); }
//!case vec4<f16>
fn zero_pixel() -> Pixel { return vec4<f16>(0.0h); }
//!endmatch
";
    let expanded = crate::Template::new(source).expand().unwrap();
    assert!(expanded.contains("enable f16;"), "{expanded}");
    assert!(expanded.contains("alias Pixel = vec4<f16>;"), "{expanded}");
    assert!(
        expanded.contains("fn zero_pixel() -> Pixel { return vec4<f16>(0.0h); }"),
        "{expanded}"
    );
}

#[test]
fn cross_template_type_domain_reference_resolves_against_known_headers() {
    let common_src = "/*! ---
name: common
description: shared common types
types:
  - Scalar = enum(f32, f16) := f32
--- */
alias S = Scalar;
";
    let common_header = Header::parse("include/common.tmpl.wgsl", common_src).unwrap();
    let mut known = std::collections::BTreeMap::new();
    known.insert("common".to_owned(), common_header);

    let kernel_src = "/*! ---
name: my_kernel
description: kernel importing common.Scalar
types:
  - Scalar = common.Scalar := f16
--- */
alias Element = Scalar;
";
    let kernel_header =
        Header::parse_with_known("my_kernel.tmpl.wgsl", kernel_src, &known).unwrap();
    let scalar = &kernel_header.types["Scalar"];
    assert_eq!(scalar.variants, [WgslType::F32, WgslType::F16]);
    assert_eq!(scalar.default, Some(WgslType::F16));

    let tmpl = crate::Template::new(kernel_src).include("common", common_src);
    let expanded = tmpl.expand().unwrap();
    assert!(expanded.contains("alias Scalar = f16;"), "{expanded}");
}
