#[test]
fn a_kernel_lowers_its_declarations_into_a_spliced_module_prologue() {
    let template = r"/*! ---
name: happy
description: happy path
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - OPTIONAL_FLAG = bool := false
--- */
// some existing comment
enable f16;
requires something;
diagnostic(off, foo);

//!if !OPTIONAL_FLAG
const CONDITION: u32 = 0u;
//!elif OPTIONAL_FLAG
//!match Scalar
//!case f16
const X: f16 = 1.0h;
//!case f32
const X: f32 = 1.0;
//!endmatch
//!endif
const _WG: u32 = WORKGROUP_SIZE;
";
    let res = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F16)
        .define_u32("WORKGROUP_SIZE", 256)
        .define_bool("OPTIONAL_FLAG", true)
        .expand()
        .unwrap();

    assert!(res.contains("alias Scalar = f16;"));
    assert!(res.contains("enable f16;"));
    assert!(res.contains("const WORKGROUP_SIZE: u32 = 256u;"));
    assert!(res.contains("const OPTIONAL_FLAG: bool = true;"));
    assert!(res.contains("const X: f16 = 1.0h;"));
}

#[test]
fn binding_f32_produces_no_enable_f16() {
    let template = r"/*! ---
name: happy
description: happy path
types:
  - Scalar = enum(f32, f16)
--- */
alias _S = Scalar;
";
    let res = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap();
    assert!(!res.contains("enable f16;"));
}

#[test]
fn defaults_apply_when_nothing_is_bound() {
    let template = r"/*! ---
name: happy
description: happy path
params:
  - FLAG = bool := true
--- */
const _F: bool = FLAG;
";
    let res = wgsl_tmpl::Template::new(template).expand().unwrap();
    assert!(res.contains("const FLAG: bool = true;"));
}

#[test]
fn conditional_and_match_directives_select_the_matching_arm() {
    let template = r"/*! ---
name: happy
description: happy path
types:
  - Scalar = enum(f32, f16, i32)
params:
  - COND1 = bool
  - COND2 = bool
--- */
//!if COND1
A
//!elif COND2
B
//!else
C
//!endif
//!match Scalar
//!case f16 | f32
D
//!else
E
//!endmatch
";
    let t_c = wgsl_tmpl::Template::new(template)
        .define_bool("COND1", false)
        .define_bool("COND2", false)
        .define_type("Scalar", wgsl_tmpl::WgslType::I32)
        .expand()
        .unwrap();
    assert!(t_c.contains("C\n"));
    assert!(t_c.contains("E\n"));

    let t_a = wgsl_tmpl::Template::new(template)
        .define_bool("COND1", true)
        .define_bool("COND2", true)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap();
    assert!(t_a.contains("A\n"));
    assert!(t_a.contains("D\n"));
}

#[test]
fn include_splices_fragment_and_forwards_bindings() {
    let caller = r#"/*! ---
name: caller
description: caller
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32 := 128
--- */
const _WG: u32 = WORKGROUP_SIZE;
//!include "fragment1" with Scalar = Scalar
//!include "fragment2" with FRAG_PARAM = 64
"#;
    let fragment1 = r"/*! ---
name: fragment1
description: fragment1
types:
  - Scalar = enum(f32, f16)
--- */
//!match Scalar
//!case f32
const F1: u32 = 32u;
//!else
const F1: u32 = 16u;
//!endmatch
";
    let fragment2 = r"/*! ---
name: fragment2
description: fragment2
params:
  - FRAG_PARAM = u32 := 256
--- */
const F2: u32 = FRAG_PARAM;
";
    let res = wgsl_tmpl::Template::new(caller)
        .include("fragment1", fragment1)
        .include("fragment2", fragment2)
        .define_type("Scalar", wgsl_tmpl::WgslType::F32)
        .expand()
        .unwrap();
    assert!(res.contains("alias Scalar = f32;"));
    assert!(res.contains("const WORKGROUP_SIZE: u32 = 128u;"));
    assert!(res.contains("const FRAG_PARAM: u32 = 64u;"));
    assert!(res.contains("const F1: u32 = 32u;"));
    assert!(res.contains("const F2: u32 = FRAG_PARAM;"));
}

#[test]
fn a_fragment_sees_only_its_own_defaults_and_the_arguments_passed_to_it() {
    let caller = r#"/*! ---
name: caller
description: caller
params:
  - INCLUDER_PARAM = u32 := 128
--- */
const _IP: u32 = INCLUDER_PARAM;
//!include "fragment"
"#;
    let fragment = r"/*! ---
name: fragment
description: fragment
params:
  - FRAG_PARAM = u32 := 64
--- */
const FRAG: u32 = FRAG_PARAM;
";
    let res = wgsl_tmpl::Template::new(caller)
        .include("fragment", fragment)
        .expand()
        .unwrap();
    assert!(res.contains("const INCLUDER_PARAM: u32 = 128u;"));
    assert!(res.contains("const FRAG_PARAM: u32 = 64u;"));
}

#[test]
fn including_one_fragment_twice_with_identical_arguments_emits_it_once() {
    let caller = r#"/*! ---
name: caller
description: caller
--- */
//!include "fragment" with WORKGROUP_SIZE = 64
//!include "fragment" with WORKGROUP_SIZE = 64
"#;
    let fragment = r"/*! ---
name: fragment
description: fragment
params:
  - WORKGROUP_SIZE = u32 := 64
--- */
const FRAG: u32 = WORKGROUP_SIZE;
";
    let res = wgsl_tmpl::Template::new(caller)
        .include("fragment", fragment)
        .expand()
        .unwrap();
    assert_eq!(res.matches("const FRAG: u32 = WORKGROUP_SIZE;").count(), 1);
}

#[test]
fn expanding_for_webgpu_lowers_dialect_specific_syntax() {
    let template = r"/*! ---
name: happy
description: happy path
types:
  - Scalar = enum(f32, f16)
--- */
alias _S = Scalar;
struct PushParams { count: u32 }
var<push_constant> push: PushParams;
";
    let webgpu = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F16)
        .expand_for(wgsl_tmpl::TargetDialect::WebGpu)
        .unwrap();
    assert!(webgpu.has_push_constants);
    assert!(webgpu.source.contains("enable f16;"));
    assert!(
        webgpu
            .source
            .contains("@group(1) @binding(0) var<uniform> push: PushParams;")
    );
    assert!(!webgpu.source.contains("push_constant"));

    let vulkan = wgsl_tmpl::Template::new(template)
        .define_type("Scalar", wgsl_tmpl::WgslType::F16)
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .unwrap();
    assert!(vulkan.has_push_constants);
    assert!(vulkan.source.contains("var<immediate> push: PushParams;"));
}

#[test]
fn two_closing_braces_in_a_shader_body_are_left_alone_because_they_are_valid_wgsl() {
    let template =
        "/*! ---\nname: test\ndescription: A\n--- */\nfn main() { if (true) { return; }}\n";
    let expanded = wgsl_tmpl::Template::new(template).expand().unwrap();
    assert!(expanded.contains("}}"), "{expanded}");
}

#[test]
fn classifying_a_file_name_distinguishes_templates_from_misnamed_and_unrelated_files() {
    assert_eq!(
        wgsl_tmpl::classify_source_name("norm.tmpl.wgsl"),
        wgsl_tmpl::SourceName::Template("norm")
    );
    assert_eq!(
        wgsl_tmpl::classify_source_name("norm.wgsl"),
        wgsl_tmpl::SourceName::NotATemplate
    );
    assert_eq!(
        wgsl_tmpl::classify_source_name("README.md"),
        wgsl_tmpl::SourceName::Ignored
    );
}

#[test]
fn directives_inside_multiline_block_comments_are_ignored_as_prose() {
    let template = r#"/*! ---
name: commented
description: directives inside block comments must not execute
--- */
/*
//!if UNDECLARED_CONDITION
//!panic "must not fire"
//!unknown_directive
//!include "missing"
*/
fn main() {}
"#;
    let known = wgsl_tmpl::KnownFragments::new();
    wgsl_tmpl::validate_source("commented.tmpl.wgsl", template, &known)
        .expect("directives inside /* ... */ block comments must be skipped");
    let expanded = wgsl_tmpl::Template::new(template)
        .expand()
        .expect("expansion must ignore directives inside /* ... */");
    assert!(expanded.contains("fn main() {}"));
}

#[test]
fn forward_cross_template_type_refs_expand_regardless_of_alphabetical_stem_order() {
    let alpha_frag = r"/*! ---
name: alpha
description: references later zeta fragment type domain
types:
  - Scalar = zeta.Scalar
--- */
fn keep(x: Scalar) -> Scalar { return x; }
";
    let zeta_frag = r"/*! ---
name: zeta
description: defines canonical Scalar domain
types:
  - Scalar = enum(f32, f16)
--- */
alias _S = Scalar;
";
    let root = r#"/*! ---
name: root
description: includes alpha
types:
  - Scalar = alpha.Scalar
--- */
//!include "alpha" with Scalar = Scalar
"#;
    let known = wgsl_tmpl::KnownFragments::parse([
        ("include/alpha.tmpl.wgsl", alpha_frag),
        ("include/zeta.tmpl.wgsl", zeta_frag),
    ])
    .expect("forward cross-fragment type reference must parse");
    wgsl_tmpl::validate_source("root.tmpl.wgsl", root, &known).unwrap();

    let expanded = wgsl_tmpl::Template::new(root)
        .include("alpha", alpha_frag)
        .include("zeta", zeta_frag)
        .define_type("Scalar", wgsl_tmpl::WgslType::F16)
        .expand()
        .unwrap();
    assert!(expanded.contains("enable f16;"));
    assert!(expanded.contains("alias Scalar = f16;"));
}
