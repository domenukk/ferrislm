use std::collections::BTreeSet;

use super::{
    Declaration, F16_TYPES, PACKED_DOT_BUILTINS, Prologue, SUBGROUP_BUILTINS,
    SUBGROUP_MATRIX_FUNCS, SUBGROUP_MATRIX_TYPES, declared_item, enables_extension, enables_f16,
    scan_required_extensions, scan_required_language_extensions, splice_prologue,
};
use crate::{
    dialect::TargetDialect,
    error::ErrorKind,
    param::{ScalarType, ScalarValue, WgslExtension, WgslLanguageExtension, WgslType},
};

#[test]
fn lookup_tables_are_sorted_for_binary_search() {
    for (name, table) in [
        ("F16_TYPES", F16_TYPES),
        ("SUBGROUP_BUILTINS", SUBGROUP_BUILTINS),
        ("SUBGROUP_BUILTIN_VALUES", super::SUBGROUP_BUILTIN_VALUES),
        ("SUBGROUP_MATRIX_FUNCS", SUBGROUP_MATRIX_FUNCS),
        ("SUBGROUP_MATRIX_TYPES", SUBGROUP_MATRIX_TYPES),
        ("PACKED_DOT_BUILTINS", PACKED_DOT_BUILTINS),
    ] {
        let mut sorted = table.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, table, "{name} must stay sorted");
    }
}

#[test]
fn declarations_lower_to_native_wgsl_wesl_msl_and_glsl_items() {
    let mut prologue = Prologue::default();
    prologue
        .declare("<u>", 1, "Scalar", Declaration::Alias(WgslType::F16))
        .unwrap();
    prologue
        .declare(
            "<u>",
            2,
            "WORKGROUP_SIZE",
            Declaration::Const(ScalarValue::U32(256)),
        )
        .unwrap();
    prologue
        .declare(
            "<u>",
            3,
            "USE_FAST",
            Declaration::Override {
                id: 0,
                ty: ScalarType::Bool,
                default: Some(ScalarValue::Bool(true)),
                glsl_fallback: None,
            },
        )
        .unwrap();

    assert_eq!(
        prologue.render(false),
        "enable f16;\nalias Scalar = f16;\n@id(0) override USE_FAST: bool = true;\nconst WORKGROUP_SIZE: u32 = 256u;\n"
    );
    assert_eq!(
        prologue.render_for_dialect("", TargetDialect::Wesl),
        "enable f16;\nalias Scalar = f16;\n@id(0) override USE_FAST: bool = true;\nconst WORKGROUP_SIZE: u32 = 256u;\n"
    );
    assert_eq!(
        prologue.render(true),
        "alias Scalar = f16;\n@id(0) override USE_FAST: bool = true;\nconst WORKGROUP_SIZE: u32 = 256u;\n"
    );
    assert_eq!(
        prologue.render_for_dialect("uint n = WORKGROUP_SIZE;", TargetDialect::Msl),
        "using Scalar = half;\nconstant bool USE_FAST [[function_constant(0)]];\nconstant uint WORKGROUP_SIZE = 256u;\n"
    );
    assert_eq!(
        prologue.render_for_dialect("", TargetDialect::Glsl),
        "#define Scalar float16_t\nlayout(constant_id = 0) const bool USE_FAST = true;\nconst uint WORKGROUP_SIZE = 256u;\n"
    );
}

#[test]
fn agreeing_units_merge_and_disagreeing_units_are_rejected() {
    let mut prologue = Prologue::default();
    let alias = Declaration::Alias(WgslType::F32);
    prologue.declare("<u>", 1, "Scalar", alias.clone()).unwrap();
    prologue.declare("<inc>", 3, "Scalar", alias).unwrap();

    let err = prologue
        .declare("<inc>", 3, "Scalar", Declaration::Alias(WgslType::F16))
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        ErrorKind::ConflictingDeclaration { name, .. } if name == "Scalar"
    ));
}

#[test]
fn the_prologue_lands_after_wesl_imports_multiline_directives_and_comments() {
    let source = "// header comment\nimport bevy_pbr::{\n  forward_io::VertexOutput,\n  mesh_view_bindings::view,\n};\n@if(FOO)\nimport pkg::extra;\nenable f16,\n  subgroups;\nrequires\n  packed_4x8_integer_dot_product;\n\n@compute\nfn main() {}\n";
    let mut spliced = source.to_owned();
    splice_prologue(&mut spliced, "alias Scalar = f16;\n");
    assert_eq!(
        spliced,
        "// header comment\nimport bevy_pbr::{\n  forward_io::VertexOutput,\n  mesh_view_bindings::view,\n};\n@if(FOO)\nimport pkg::extra;\nenable f16,\n  subgroups;\nrequires\n  packed_4x8_integer_dot_product;\n\nalias Scalar = f16;\n@compute\nfn main() {}\n"
    );
    assert!(enables_f16(source));
    assert!(enables_extension(source, WgslExtension::Subgroups));
}

#[test]
fn the_prologue_terminates_an_all_preamble_source() {
    let mut spliced = "/* only a comment */".to_owned();
    splice_prologue(&mut spliced, "alias Scalar = f16;\n");
    assert_eq!(spliced, "/* only a comment */\nalias Scalar = f16;\n");
}

#[test]
fn glsl_prologue_lands_after_version_and_extension_lines() {
    let glsl = "#version 460\n#extension GL_KHR_cooperative_matrix : enable\n\nvoid main() {}\n";
    let mut spliced = glsl.to_owned();
    splice_prologue(&mut spliced, "const uint TILE_M = 16u;\n");
    assert_eq!(
        spliced,
        "#version 460\n#extension GL_KHR_cooperative_matrix : enable\n\nconst uint TILE_M = 16u;\nvoid main() {}\n"
    );
}

#[test]
fn detects_an_existing_f16_extension_in_any_spelling() {
    assert!(enables_f16("enable f16;"));
    assert!(enables_f16("enable f16, subgroups;"));
    assert!(enables_f16("enable\tf16;"));
    assert!(enables_f16("enable subgroups; enable f16;"));
    assert!(enables_f16("enable f16; enable subgroups;"));
    assert!(enables_extension(
        "enable f16; enable\tsubgroups;",
        WgslExtension::Subgroups
    ));
    assert!(!enables_f16("enable subgroups;"));
    // Conditional `@if(FLAG) enable f16;` does NOT unconditionally satisfy `enable f16;`.
    assert!(!enables_f16("@if(HAS_FP16) enable f16;"));
}

#[test]
fn scans_f16_scientific_and_hex_float_literals_accurately() {
    for expr in [
        "let a = 1.0e-3h;",
        "let b = 1.0E+3h;",
        "let c = 0x1.0p-1h;",
        "let d = 0x1.fp+2h;",
        "let e = .5h;",
        "let f = .5e-2h;",
        "let g = 0h;",
    ] {
        assert_eq!(
            scan_required_extensions(expr),
            BTreeSet::from([WgslExtension::F16]),
            "failed to detect f16 literal in: {expr}"
        );
    }
    for expr in [
        "let a = 1.0e-3f;",
        "let b = 0x1.0p-1f;",
        "let c = 0x10u;",
        "let d = foo_1e3h;",
    ] {
        assert_eq!(
            scan_required_extensions(expr),
            BTreeSet::new(),
            "false positive f16 literal in: {expr}"
        );
    }
}

#[test]
fn separates_subgroup_matrix_from_core_subgroups_and_detects_requires_extensions() {
    assert_eq!(
        scan_required_extensions("let m = subgroupMatrixLoad(&buf, 0u, false, 8u);"),
        BTreeSet::from([WgslExtension::SubgroupMatrix])
    );
    assert_eq!(
        scan_required_extensions("let s = subgroupAdd(x);"),
        BTreeSet::from([WgslExtension::Subgroups])
    );
    assert_eq!(
        scan_required_language_extensions("let d = dot4I8Packed(a, b) + dot4U8Packed(c, d);"),
        BTreeSet::from([WgslLanguageExtension::Packed4x8IntegerDotProduct])
    );
    assert_eq!(
        scan_required_language_extensions(
            "fn f(p: ptr<storage, array<f32>, read_write>) { (*p)[0] = 1.0f; }"
        ),
        BTreeSet::from([WgslLanguageExtension::UnrestrictedPointerParameters])
    );
    assert_eq!(
        scan_required_language_extensions("fn f(p: ptr<function, array<f32, 4>>) { p[0] = 1.0f; }"),
        BTreeSet::from([WgslLanguageExtension::PointerCompositeAccess])
    );
    assert_eq!(
        scan_required_language_extensions(
            "fn f(p: ptr<function, array<f32, 4>>) { (*p)[0] = 1.0f; }"
        ),
        BTreeSet::new()
    );
}

#[test]
fn scans_f16_and_subgroup_tokens_outside_comments_and_imports_without_false_positives() {
    assert_eq!(
        scan_required_extensions("// subgroupAdd(x) in f16 1.0h\nlet num_subgroups = out_f16;"),
        BTreeSet::new()
    );
    assert_eq!(
        scan_required_extensions("import my_pkg::f16::subgroupAdd;\nfn main() {}"),
        BTreeSet::new()
    );
    assert_eq!(
        scan_required_extensions("/* subgroupMax(x) */ var<storage> buf: array<f16>;"),
        BTreeSet::from([WgslExtension::F16])
    );
    assert_eq!(
        scan_required_extensions("const EPS: Scalar = 1.0h;"),
        BTreeSet::from([WgslExtension::F16])
    );
    assert_eq!(
        scan_required_extensions("fn k(@builtin(subgroup_invocation_id) lane: u32) {}"),
        BTreeSet::from([WgslExtension::Subgroups])
    );
    assert_eq!(
        scan_required_extensions("let s = subgroupAdd(f16(1.0));"),
        BTreeSet::from([WgslExtension::F16, WgslExtension::Subgroups])
    );
}

#[test]
fn names_the_item_a_body_line_declares_including_wesl_visibility_and_attrs() {
    assert_eq!(declared_item("struct P { size: u32 }"), Some("P"));
    assert_eq!(declared_item("public struct P { size: u32 }"), Some("P"));
    assert_eq!(
        declared_item("  const WORKGROUP_SIZE: u32 = 64u;"),
        Some("WORKGROUP_SIZE")
    );
    assert_eq!(
        declared_item("@if(FEATURE) public const WORKGROUP_SIZE: u32 = 64u;"),
        Some("WORKGROUP_SIZE")
    );
    assert_eq!(declared_item("alias Scalar = f32;"), Some("Scalar"));
    assert_eq!(declared_item("const_assert WORKGROUP_SIZE > 0;"), None);
    assert_eq!(declared_item("let x = 1;"), None);
    assert_eq!(declared_item("var<workgroup> tile: array<f32>;"), None);
}

#[test]
fn msl_declarations_lower_to_using_and_constant_after_includes() {
    let mut prologue = Prologue::default();
    prologue
        .declare("<u>", 1, "Scalar", Declaration::Alias(WgslType::F16))
        .unwrap();
    prologue
        .declare(
            "<u>",
            2,
            "SIMDGROUP_TILE_DIM",
            Declaration::Const(ScalarValue::U32(8)),
        )
        .unwrap();
    let rendered = prologue.render_for_dialect("uint t[SIMDGROUP_TILE_DIM];", TargetDialect::Msl);
    assert_eq!(
        rendered,
        "constant uint SIMDGROUP_TILE_DIM = 8u;\nusing Scalar = half;\n"
    );

    let msl_source = "#include <metal_stdlib>\nusing namespace metal;\n\nkernel void main_k() {}\n";
    let mut spliced = msl_source.to_owned();
    splice_prologue(&mut spliced, &rendered);
    assert_eq!(
        spliced,
        "#include <metal_stdlib>\nusing namespace metal;\n\nconstant uint SIMDGROUP_TILE_DIM = 8u;\nusing Scalar = half;\nkernel void main_k() {}\n"
    );
}

#[test]
fn msl_omits_constants_the_body_never_reads() {
    let mut prologue = Prologue::default();
    for (line, name) in ["MODE", "TILE"].into_iter().enumerate() {
        prologue
            .declare("<u>", line, name, Declaration::Const(ScalarValue::U32(8)))
            .unwrap();
    }
    let body = "/* MODE */ kernel void k() { uint TILE_MODE = TILE; } // MODE\n";
    assert_eq!(
        prologue.render_for_dialect(body, TargetDialect::Msl),
        "constant uint TILE = 8u;\n"
    );
    assert_eq!(
        prologue.render_for_dialect(body, TargetDialect::Vulkan),
        "const MODE: u32 = 8u;\nconst TILE: u32 = 8u;\n"
    );
}
