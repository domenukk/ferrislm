// verification-level: V5
//! `TemplateKey` and the include-header memo stay correct for nested, parameterized includes.

use wgsl_tmpl::{Template, WgslType};

const ROOT: &str = r#"/*! ---
name: root
description: root
types:
  - Scalar = enum(f32, f16)
params:
  - N = u32 := 8
--- */
//!include "outer" with Scalar = Scalar, N = N
"#;

const OUTER: &str = r#"/*! ---
name: outer
description: outer forwards its bindings one level further down
types:
  - Scalar = enum(f32, f16)
params:
  - N = u32 := 1
--- */
//!include "inner" with Scalar = Scalar, M = N
const OUTER_N: u32 = N;
"#;

const INNER: &str = r"/*! ---
name: inner
description: innermost fragment
types:
  - Scalar = enum(f32, f16)
params:
  - M = u32 := 2
--- */
//!match Scalar
//!case f32
const INNER_BITS: u32 = 32u;
//!else
const INNER_BITS: u32 = 16u;
//!endmatch
const INNER_M: u32 = M;
";

const INNER_ALT: &str = r"/*! ---
name: inner
description: innermost fragment, edited
types:
  - Scalar = enum(f32, f16)
params:
  - M = u32 := 2
--- */
alias _S = Scalar;
const INNER_EDITED: u32 = M;
";

fn nested(scalar: WgslType, n: u32) -> Template {
    Template::new(ROOT)
        .include("outer", OUTER)
        .include("inner", INNER)
        .define_type("Scalar", scalar)
        .define_u32("N", n)
}

fn nested_owned(scalar: WgslType, n: u32, inner: &str) -> Template {
    Template::new(ROOT.to_owned())
        .include("outer".to_owned(), OUTER.to_owned())
        .include("inner".to_owned(), inner.to_owned())
        .define_type("Scalar", scalar)
        .define_u32("N", n)
}

#[test]
fn nested_bindings_reach_the_innermost_fragment() {
    let out = nested(WgslType::F16, 64).expand().unwrap();
    assert!(out.contains("const INNER_BITS: u32 = 16u;"), "{out}");
    assert!(out.contains("const M: u32 = 64u;"), "{out}");
    assert!(out.contains("const OUTER_N: u32 = N;"), "{out}");
}

#[test]
fn equal_inputs_share_a_key_and_any_root_binding_change_alters_it() {
    let base = nested(WgslType::F32, 8);
    assert_eq!(base.key(), nested(WgslType::F32, 8).key());
    assert_ne!(
        base.key(),
        nested(WgslType::F16, 8).key(),
        "type forwarded two levels down"
    );
    assert_ne!(
        base.key(),
        nested(WgslType::F32, 16).key(),
        "value forwarded two levels down"
    );
}

#[test]
fn editing_only_the_innermost_fragment_alters_the_key_and_the_output() {
    let original = nested_owned(WgslType::F32, 8, INNER);
    let edited = nested_owned(WgslType::F32, 8, INNER_ALT);
    assert_ne!(original.key(), edited.key());
    let edited_out = edited.expand().unwrap();
    assert!(
        edited_out.contains("const INNER_EDITED: u32 = M;"),
        "{edited_out}"
    );
    assert!(!edited_out.contains("INNER_BITS"), "{edited_out}");
}

#[test]
fn memoized_static_headers_expand_exactly_like_freshly_parsed_owned_ones() {
    for (scalar, n) in [(WgslType::F32, 8), (WgslType::F16, 64), (WgslType::F32, 3)] {
        let first = nested(scalar, n).expand().unwrap();
        let memo_hit = nested(scalar, n).expand().unwrap();
        let fresh = nested_owned(scalar, n, INNER).expand().unwrap();
        assert_eq!(first, memo_hit);
        assert_eq!(memo_hit, fresh);
    }
}

#[test]
fn distinct_static_include_sets_with_the_same_names_never_share_memoized_headers() {
    let with_inner = || nested(WgslType::F32, 8);
    let with_alt = || {
        Template::new(ROOT)
            .include("outer", OUTER)
            .include("inner", INNER_ALT)
            .define_type("Scalar", WgslType::F32)
            .define_u32("N", 8)
    };
    assert_ne!(with_inner().key(), with_alt().key());
    for _ in 0..2 {
        assert!(with_inner().expand().unwrap().contains("INNER_BITS"));
        assert!(with_alt().expand().unwrap().contains("INNER_EDITED"));
    }
}

#[test]
fn precompiled_point_fields_affect_template_key() {
    use wgsl_tmpl::PrecompiledPoint;

    const SRC: &str = "/*! ---\nname: k\ndescription: d\n--- */\nfn f() {}\n";
    const VK_A: &str = "fn f_vk() {}\n";
    const WG_A: &str = "fn f_wg_a() {}\n";
    const WG_B: &str = "fn f_wg_b() {}\n";

    let none_key = Template::new(SRC).key();
    let p_a = Template::new(SRC)
        .with_precompiled(PrecompiledPoint {
            vulkan_source: VK_A,
            webgpu_source: WG_A,
            wesl_source: None,
            msl_source: None,
            glsl_source: None,
            has_push_constants: false,
        })
        .key();
    let p_diff_webgpu = Template::new(SRC)
        .with_precompiled(PrecompiledPoint {
            vulkan_source: VK_A,
            webgpu_source: WG_B,
            wesl_source: None,
            msl_source: None,
            glsl_source: None,
            has_push_constants: false,
        })
        .key();
    let p_diff_push = Template::new(SRC)
        .with_precompiled(PrecompiledPoint {
            vulkan_source: VK_A,
            webgpu_source: WG_A,
            wesl_source: None,
            msl_source: None,
            glsl_source: None,
            has_push_constants: true,
        })
        .key();

    assert_ne!(none_key, p_a);
    assert_ne!(p_a, p_diff_webgpu);
    assert_ne!(p_a, p_diff_push);
}
