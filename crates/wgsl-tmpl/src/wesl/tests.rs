use super::{
    FORBIDDEN_FEATURE_KEYWORDS, FORBIDDEN_PATH_IDENTS, WGSL_RESERVED_WORDS, WeslValidationMode,
    canonicalize_wesl_module, has_wesl_condcomp_attr, parse_wesl_import_paths,
    split_wesl_module_items, validate_wesl_body,
};
use crate::{error::ErrorKind, header::Header};

#[test]
fn keyword_tables_are_sorted_for_binary_search() {
    for (name, table) in [
        ("FORBIDDEN_PATH_IDENTS", FORBIDDEN_PATH_IDENTS),
        ("FORBIDDEN_FEATURE_KEYWORDS", FORBIDDEN_FEATURE_KEYWORDS),
        ("WGSL_RESERVED_WORDS", WGSL_RESERVED_WORDS),
    ] {
        let mut sorted = table.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, table, "{name} must stay sorted");
    }
}

#[test]
fn parses_nested_wesl_import_paths_with_origins_and_renames() {
    assert_eq!(
        parse_wesl_import_paths("import bevy_ui::ui_vertex_output::UiVertexOutput;"),
        vec!["bevy_ui::ui_vertex_output::UiVertexOutput"]
    );
    assert_eq!(
        parse_wesl_import_paths(
            "@if(TONEMAP) public import bevy_pbr::{mesh_view_bindings::view, forward_io::{VertexOutput, FragmentOutput as Out},};"
        ),
        vec![
            "bevy_pbr::mesh_view_bindings::view",
            "bevy_pbr::forward_io::VertexOutput",
            "bevy_pbr::forward_io::FragmentOutput",
        ]
    );
    assert_eq!(
        parse_wesl_import_paths(
            "import super::super::shared::math::{lerp_fast as lerp, saturate};"
        ),
        vec![
            "super::super::shared::math::lerp_fast",
            "super::super::shared::math::saturate",
        ]
    );
    assert_eq!(
        parse_wesl_import_paths("import package::common::constants::PI;"),
        vec!["package::common::constants::PI"]
    );
}

#[test]
fn validates_legal_wesl_imports_and_condcomp_attributes() {
    let src = "\
/*! ---
name: demo
description: valid wesl
params:
  - SCALE = f32 := 1.0
--- */
import package::math::{a, b as c, sub::{d, e}};
@if(PBR_FOG && (!MOBILE_FAST || HDR_OUTPUT))
import bevy_pbr::fog::apply_fog;
@elif(SIMPLE_FOG,)
import my_pkg::fog::apply_fog;
@else
import my_pkg::noop::apply_fog;

enable f16;

struct Uniforms {
    @if(EXTRA_CHANNEL)
    extra: vec4<f32>,
    gain: f32,
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
    @if(DEBUG_TINT) {
        return vec4<f32>(SCALE);
    }
    return vec4<f32>(SCALE * 0.5);
}
";
    let header = Header::parse("demo.tmpl.wesl", src).unwrap();
    validate_wesl_body(
        "demo.tmpl.wesl",
        src,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .expect("legal WESL constructs must pass");
}

#[test]
fn rejects_import_inside_blocks_and_malformed_imports() {
    let header = Header::default();
    let mid_fn = "fn f() {\n    import pkg::item;\n}\n";
    let err = validate_wesl_body(
        "bad.tmpl.wesl",
        mid_fn,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .unwrap_err();
    assert_eq!(err.line(), 2);
    assert!(matches!(err.kind(), ErrorKind::ImportInsideBlock { .. }));

    for bad_import in [
        "import;",
        "import ::foo::bar;",
        "import foo::;",
        "import foo::::bar;",
        "import foo::{};",
        "import foo::{ { bar } };",
        "import foo::bar as;",
        "import foo::bar",
        "import foo::super::bar;",
    ] {
        let err = validate_wesl_body(
            "bad.tmpl.wesl",
            bad_import,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(bad_import);
        assert!(
            matches!(err.kind(), ErrorKind::InvalidWeslImport { .. }),
            "expected InvalidWeslImport for `{bad_import}`, got {err:?}"
        );
    }

    let msl_err = validate_wesl_body(
        "k.tmpl.metal",
        "import foo::bar;\n",
        &header,
        WeslValidationMode::RejectImportsInNonWgsl,
    )
    .unwrap_err();
    assert!(matches!(
        msl_err.kind(),
        ErrorKind::InvalidWeslImport { .. }
    ));
}

#[test]
fn rejects_frontmatter_declarations_and_invalid_syntax_in_wesl_cond_attrs() {
    let src = "\
/*! ---
name: trap
description: catches frontmatter param in @if
types:
  - Scalar = enum(f32, f16)
params:
  - FAST_PATH = bool := true
overrides:
  - @id(0) SPEC_FLAG = bool := false
--- */
";
    let header = Header::parse("trap.tmpl.wesl", src).unwrap();

    for (snippet, expected_name) in [
        ("@if(FAST_PATH)\nfn f() {}\n", "FAST_PATH"),
        ("@if(!Scalar)\nfn f() {}\n", "Scalar"),
        ("@if(A && SPEC_FLAG)\nfn f() {}\n", "SPEC_FLAG"),
    ] {
        let full = format!("{src}{snippet}");
        let err = validate_wesl_body(
            "trap.tmpl.wesl",
            &full,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                ErrorKind::DeclarationInWeslCondAttr { name, .. } if name == expected_name
            ),
            "expected DeclarationInWeslCondAttr({expected_name}), got {err:?}"
        );
    }

    for invalid_attr in [
        "@if\nfn f() {}\n",
        "@if()\nfn f() {}\n",
        "@if(QUALITY >= 2)\nfn f() {}\n",
        "@if(1)\nfn f() {}\n",
        "@if(A, B)\nfn f() {}\n",
        "@else(OTHER)\nfn f() {}\n",
        "@if(A) @if(B) fn f() {}\n",
        "@elif(A) fn f() {}\n",
        "@if(A) import pkg::a;\n@else fn f() {}\n",
    ] {
        let full = format!("{src}{invalid_attr}");
        let err = validate_wesl_body(
            "trap.tmpl.wesl",
            &full,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(invalid_attr);
        assert!(
            matches!(err.kind(), ErrorKind::InvalidWeslCondAttr { .. }),
            "expected InvalidWeslCondAttr for `{invalid_attr}`, got {err:?}"
        );
    }
}

#[test]
fn canonicalizes_fragment_imports_and_directives_into_wesl_translation_unit_order() {
    let raw = "\
// Top banner comment
enable f16;
alias Scalar = f16;
const SCALE: f32 = 2.0f;

import bevy_pbr::forward_io::VertexOutput;

struct Helper { x: Scalar }

// Spliced from include fragment:
import bevy_pbr::forward_io::VertexOutput;
import bevy_pbr::mesh_view_bindings::{view, globals};
@if(FOG_ENABLED)
import bevy_pbr::fog::apply_fog;
@else
import package::fallback::apply_fog;
enable subgroups;
diagnostic(off, derivative_uniformity);

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(SCALE);
}
";
    let canonical = canonicalize_wesl_module(raw);

    let imp1 = canonical
        .find("import bevy_pbr::forward_io::VertexOutput;")
        .expect("VertexOutput import present");
    assert_eq!(
        canonical
            .matches("import bevy_pbr::forward_io::VertexOutput;")
            .count(),
        1,
        "duplicate unattributed import must be deduplicated:\n{canonical}"
    );
    let imp2 = canonical
        .find("import bevy_pbr::mesh_view_bindings::{view, globals};")
        .expect("collection import present");
    let imp_cond = canonical
        .find("@if(FOG_ENABLED)\nimport bevy_pbr::fog::apply_fog;\n@else\nimport package::fallback::apply_fog;")
        .expect("conditional import chain preserved intact");
    let enable_f16 = canonical.find("enable f16;").expect("enable f16 present");
    let enable_sub = canonical
        .find("enable subgroups;")
        .expect("enable subgroups present");
    let diag = canonical
        .find("diagnostic(off, derivative_uniformity);")
        .expect("diagnostic present");
    let alias_pos = canonical
        .find("alias Scalar = f16;")
        .expect("alias present");
    let fn_pos = canonical.find("@fragment").expect("fragment fn present");

    assert!(imp1 < imp2 && imp2 < imp_cond, "{canonical}");
    assert!(
        imp_cond < enable_f16 && enable_f16 < enable_sub && enable_sub < diag,
        "{canonical}"
    );
    assert!(diag < alias_pos && alias_pos < fn_pos, "{canonical}");

    assert!(has_wesl_condcomp_attr("@if(FOO) x: f32"));
    assert!(has_wesl_condcomp_attr("@else x: f32"));
    assert!(!has_wesl_condcomp_attr(
        "@location(0) @invariant x: vec4<f32>"
    ));

    let items = split_wesl_module_items(
        "import a::{b, c}; struct S { x: u32 } fn main() { if true { return; } }",
    );
    assert_eq!(items.len(), 3);
    assert_eq!(items[0].trim(), "import a::{b, c};");
}

#[test]
fn adversarial_validator_and_canonicalizer_edge_cases() {
    let header = Header::default();

    // 1. Valid `@if(...) fn ... @else fn ...` and `@if(...) struct ... @elif ... @else` chains,
    //    plus interior `__` feature flags (`FOO__BAR`) and struct/param `@if`/`@else` chains:
    let valid_chains = "\
@if(USE__FP16)
fn helper(@if(ARG_A) a: f32, @else a: i32) -> f32 { return f32(a); }
@else
fn helper(a: u32) -> f32 { return f32(a); }

@if(HDR)
struct Out { c: vec4<f32> }
@elif(LDR)
struct Out { c: vec4<f16> }
@else
struct Out { c: f32 }

struct MemberChain {
    @if(M_A) x: u32,
    @elif(M_B) x: f32,
    @else x: i32,
}
";
    validate_wesl_body(
        "chains.tmpl.wesl",
        valid_chains,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .expect("valid top-level and nested @if/@elif/@else chains must pass");

    // 2. Reject mixed `&&`/`||` without parens, `_`, reserved words, nested orphan `@else`,
    //    dangling `@if` before `}`/`)`/`,`, `public @if(...)`, and `//!assert`-masked orphan `@else`:
    for bad_cond in [
        "@if(A && B || C)\nfn main() {}\n",
        "@if(_)\nfn main() {}\n",
        "@if(__RESERVED)\nfn main() {}\n",
        "@if(match)\nfn main() {}\n",
        "@if(meta)\nfn main() {}\n",
        "@if(NULL)\nfn main() {}\n",
        "struct S { @else x: u32 }\n",
        "struct S { @if(A) x: u32, @else x: f32, @elif(B) x: i32 }\n",
        "struct S { x: u32, @if(A) }\n",
        "struct S { @if(A), x: u32 }\n",
        "fn f(@else p: u32) {}\n",
        "fn f(@if(A)) {}\n",
        "fn f() { @else return; }\n",
        "@if(A) { @elif(B) fn g() {} }\n",
        "//!assert FLAG : \"ok\"\n@else\nfn main() {}\n",
        "@if(A) import pkg::x;\n//!assert FLAG : \"ok\"\n@else fn main() {}\n",
        "//!if FLAG\n@if(A) import pkg::x;\n//!endif\n@else import pkg::y;\n",
        "public @if(A) import pkg::x;\n",
    ] {
        let err = validate_wesl_body(
            "bad_cond.tmpl.wesl",
            bad_cond,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(bad_cond);
        assert!(
            matches!(err.kind(), ErrorKind::InvalidWeslCondAttr { .. }),
            "expected InvalidWeslCondAttr for `{bad_cond}`, got {err:?}"
        );
    }

    // 3. Reject `package`, `public`, `private` in `PathIdent` positions and duplicate/misplaced visibility:
    for bad_imp in [
        "import package::package::a;",
        "import foo::package::bar;",
        "import { package::a };",
        "import package;",
        "import pkg::a as package;",
        "import public::a;",
        "import pkg::public::a;",
        "import pkg::private;",
        "import pkg::a as public;",
        "public public import pkg::a;",
        "public private import pkg::a;",
        "public enable f16;",
    ] {
        let err = validate_wesl_body(
            "bad_imp.tmpl.wesl",
            bad_imp,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(bad_imp);
        assert!(
            matches!(err.kind(), ErrorKind::InvalidWeslImport { .. }),
            "expected InvalidWeslImport for `{bad_imp}`, got {err:?}"
        );
    }

    // 4. `for (import pkg::a; ;)` inside parens is rejected as `ImportInsideBlock`:
    let paren_imp = "fn f() { for (import pkg::a; ;) {} }\n";
    let paren_err = validate_wesl_body(
        "paren.tmpl.wesl",
        paren_imp,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .unwrap_err();
    assert!(matches!(
        paren_err.kind(),
        ErrorKind::ImportInsideBlock { .. }
    ));

    // 5. MSL/GLSL struct fields or local variables named `import` are NOT falsely rejected:
    validate_wesl_body(
        "ok.tmpl.metal",
        "struct Channel { float import; };\nkernel void k() { float import = 1.0f; }\n",
        &header,
        WeslValidationMode::RejectImportsInNonWgsl,
    )
    .expect("C++14 MSL field/local `import` must be accepted");

    // 6. Multi-line `/* ... */` banner closing on the first declaration's line must NOT swallow hoisted imports,
    //    and `enable f16;` + `enable f16, subgroups;` deduplicates `f16`:
    let banner_src = "/* Banner line 1\n   Banner line 2 */ const SCALE: f32 = 1.0;\nimport package::math::lerp;\nenable f16;\nenable f16, subgroups;\n";
    let canon_banner = canonicalize_wesl_module(banner_src);
    let imp_idx = canon_banner.find("import package::math::lerp;").unwrap();
    let comment_idx = canon_banner.find("/* Banner line 1").unwrap();
    assert!(
        imp_idx < comment_idx,
        "hoisted import must precede multi-line comment attached to declaration:\n{canon_banner}"
    );
    assert_eq!(canon_banner.matches("f16").count(), 1, "{canon_banner}");
    assert!(canon_banner.contains("enable subgroups;"), "{canon_banner}");
}

#[test]
fn release_audit_utf8_blankspace_condcomp_and_non_wgsl_import_regressions() {
    let header_src = "\
/*! ---
name: audit
description: release audit edge cases
params:
  - FAST_PATH = bool := true
  - MODE = u32 enum(0, 1) := 0
test-matrix:
  - { FAST_PATH: true, MODE: 0 }
--- */
";
    let mut header = Header::parse("audit.tmpl.wesl", header_src).unwrap();
    header.end_line = 0;

    // [P0-1] Multi-byte UTF-8 (`🦀` straddling byte 72) in mid-block `import` snippet never panics:
    let prefix_pad = "a".repeat(63);
    let utf8_mid_block = format!("fn main() {{ import pkg::{prefix_pad}_🦀_item; }}\n");
    let utf8_err = validate_wesl_body(
        "audit.tmpl.wesl",
        &utf8_mid_block,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .unwrap_err();
    assert!(matches!(
        utf8_err.kind(),
        ErrorKind::ImportInsideBlock { .. }
    ));

    // [P0-2] W3C WGSL §2.2 non-`\n` line breaks (`\r`, `\u{2028}`) terminate `//` line comments,
    // and Unicode blankspace (`\u{200E}`) separates `@` and `if`:
    for smuggled in [
        "// line comment\r@if(FAST_PATH)\nfn main() {}\n",
        "// line comment\u{2028}@if(FAST_PATH)\nfn main() {}\n",
        "@\u{200E}if(FAST_PATH)\nfn main() {}\n",
    ] {
        let err = validate_wesl_body(
            "audit.tmpl.wesl",
            smuggled,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(smuggled);
        assert!(
            matches!(err.kind(), ErrorKind::DeclarationInWeslCondAttr { name, .. } if name == "FAST_PATH"),
            "expected DeclarationInWeslCondAttr for {smuggled:?}, got {err:?}"
        );
    }

    // Unicode identifier prefix `ΔFAST_PATH` is a single identifier, not `FAST_PATH`:
    let unicode_ident = "@if(ΔFAST_PATH)\nfn main() {}\n";
    validate_wesl_body(
        "audit.tmpl.wesl",
        unicode_ident,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .expect("Unicode identifier ΔFAST_PATH must not match ASCII FAST_PATH");

    // [P0-3] Valid WESL `@if`..`@else` across generic `<...>` commas, WGSL `if ... else`,
    // `switch` multi-selector cases, and `self::` relative imports:
    let complex_valid = "\
import self::sub::helper;
struct Buf {
    @if(FEAT_A)
    data: array<f32, 4>,
    @else
    data: array<f32, 8>,
}
fn compute_val(
    @if(FEAT_A) p: ptr<function, f32>,
    @else p: ptr<private, f32>,
    v: u32,
) -> u32 {
    var out = 0u;
    @if(FEAT_A)
    if v > 0u {
        out = 1u;
    } else {
        out = 2u;
    }
    @else
    {
        out = 3u;
    }
    switch v {
        @if(FEAT_A)
        case 0u, 1u: { out += 1u; }
        @else
        case 2u: { out += 2u; }
        default: {}
    }
    return out;
}
";
    validate_wesl_body(
        "audit.tmpl.wesl",
        complex_valid,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .expect("valid WESL generic-comma and if/else/switch @if/@else chains must pass");

    // Reject illegal `@if` placements and global directives inside `@if(...) { ... }` compound blocks:
    for invalid_cond in [
        "struct S { x: @if(FEAT_A) u32 }\n",
        "fn f() { var x = 0u; @if(FEAT_A) (x) = 1u; }\n",
        "fn f(c: bool) { if c {} @if(FEAT_A) else {} }\n",
        "@if(FEAT_A) { enable f16; }\n",
        "@if(binding_array) fn f() {}\n",
    ] {
        let err = validate_wesl_body(
            "audit.tmpl.wesl",
            invalid_cond,
            &header,
            WeslValidationMode::FullWgslOrWesl,
        )
        .expect_err(invalid_cond);
        assert!(
            matches!(err.kind(), ErrorKind::InvalidWeslCondAttr { .. }),
            "expected InvalidWeslCondAttr for `{invalid_cond}`, got {err:?}"
        );
    }

    // [P1-1] Orphan `@else` after non-continuing `//!if .. //!else .. //!endif` rejected,
    // while exhaustive `//!match` where every arm ends in `@if(...)` continues cleanly to `@else`:
    let broken_tmpl_chain = "\
//!if FAST_PATH
@if(FEAT_A)
fn branch_fn() {}
//!else
fn branch_fn() {}
//!endif
@else
fn fallback_fn() {}
";
    let broken_err = validate_wesl_body(
        "audit.tmpl.wesl",
        broken_tmpl_chain,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .unwrap_err();
    assert!(matches!(
        broken_err.kind(),
        ErrorKind::InvalidWeslCondAttr { .. }
    ));

    let valid_match_chain = "\
//!match MODE
//!case 0
@if(FEAT_A)
fn mode_fn() {}
//!case 1
@if(FEAT_B)
fn mode_fn() {}
//!endmatch
@else
fn mode_fn() {}
";
    validate_wesl_body(
        "audit.tmpl.wesl",
        valid_match_chain,
        &header,
        WeslValidationMode::FullWgslOrWesl,
    )
    .expect("exhaustive //!match arms all ending in @if must allow trailing @else");

    // [P1-5] `#include` preprocessor line or `@attr` in `.tmpl.metal` / `.tmpl.glsl` must not hide WESL `import`:
    for bad_non_wgsl in [
        "#include <metal_stdlib>\nimport pkg::item;\n",
        "@custom_attr\nimport pkg::item;\n",
    ] {
        let err = validate_wesl_body(
            "audit.tmpl.metal",
            bad_non_wgsl,
            &header,
            WeslValidationMode::RejectImportsInNonWgsl,
        )
        .expect_err(bad_non_wgsl);
        assert!(matches!(err.kind(), ErrorKind::InvalidWeslImport { .. }));
    }

    // Canonicalizer idempotency when hoisting an import preceded by blank-separated comments:
    let uncanon = "// file header\n\n// decl doc\nstruct S { x: f32 }\nimport pkg::math::lerp;\n";
    let once = canonicalize_wesl_module(uncanon);
    let twice = canonicalize_wesl_module(&once);
    assert_eq!(
        once, twice,
        "canonicalize_wesl_module must be strictly idempotent"
    );
}
