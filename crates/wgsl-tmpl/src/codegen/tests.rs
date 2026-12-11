use super::{
    Fragment, Kernel,
    lower::{RUST_KEYWORDS, UNRAWABLE_KEYWORDS, is_rust_keyword, rust_module_ident},
    render_module,
};
use crate::{build_support::PrecompiledPointsMode, error::ErrorKind, header::Header};

const NORM: &str = "\
/*! ---
name: norm
description: Normalises a row
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - LAYERNORM = bool := false
  - EPSILON = f32 := 1e-5
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 128, LAYERNORM: true }
--- */
@compute @workgroup_size(WORKGROUP_SIZE, 1u, 1u)
fn norm_kernel() {
    let _s: Scalar = Scalar(EPSILON);
//!if LAYERNORM
    let _ln: u32 = 1u;
//!endif
}
";

fn header(source: &str) -> Header {
    Header::parse("test", source).expect("fixture header must parse")
}

fn render_one(name: &str, source: &str) -> crate::error::Result<String> {
    render_one_with_mode(name, source, PrecompiledPointsMode::Lazy)
}

fn render_one_with_mode(
    name: &str,
    source: &str,
    mode: PrecompiledPointsMode,
) -> crate::error::Result<String> {
    let parsed = header(source);
    render_module(
        "shader",
        "/shaders",
        &[Kernel {
            name,
            unit: name,
            path: "/shaders/fixture.tmpl.wgsl",
            source,
            header: &parsed,
        }],
        &[],
        &std::collections::BTreeMap::new(),
        mode,
    )
}

#[test]
fn keyword_tables_are_sorted_for_binary_search() {
    let mut sorted = RUST_KEYWORDS.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, RUST_KEYWORDS, "RUST_KEYWORDS must stay sorted");
    for pair in RUST_KEYWORDS.windows(2) {
        assert!(
            pair[0] < pair[1],
            "RUST_KEYWORDS must be strictly sorted with no duplicates: {pair:?}"
        );
    }
    assert!(is_rust_keyword("match"));
    assert!(!is_rust_keyword("scalar"));

    let mut sorted = UNRAWABLE_KEYWORDS.to_vec();
    sorted.sort_unstable();
    assert_eq!(
        sorted, UNRAWABLE_KEYWORDS,
        "UNRAWABLE_KEYWORDS must stay sorted"
    );
    for keyword in UNRAWABLE_KEYWORDS {
        assert!(
            RUST_KEYWORDS.contains(keyword),
            "{keyword} must also be a keyword"
        );
    }
}

#[test]
fn a_module_carries_the_source_the_enum_and_the_params() {
    let rendered = render_one("norm", NORM).expect("norm must lower");

    assert!(rendered.contains("pub mod shader {"), "{rendered}");
    assert!(rendered.contains("pub mod norm {"), "{rendered}");
    assert!(
        rendered.contains("pub const TEST_MATRIX: &[Params]"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub const BINDINGS: &[::wgsl_tmpl::BindingSlot]"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub const PUSH_CONSTANT_BYTES: usize"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];"),
        "{rendered}"
    );
    assert!(rendered.contains("pub fn precompiled_for("), "{rendered}");
    assert!(
        !rendered.contains("pub const fn precompiled_for("),
        "{rendered}"
    );
    assert!(
        !rendered.contains("PRECOMPILED_SHARED_0"),
        "slim Lazy mode must not embed expanded WGSL literals:\n{rendered}"
    );
    let always = render_one_with_mode("norm", NORM, PrecompiledPointsMode::Always)
        .expect("norm Always must lower");
    assert!(always.contains("pub fn precompiled_for("), "{always}");
    assert!(always.contains("PRECOMPILED_SHARED_0"), "{always}");
    assert!(rendered.contains("pub enum EntryPoint {"), "{rendered}");
    assert!(rendered.contains("NormKernel,"), "{rendered}");
    assert!(
        rendered.contains("pub const fn assert_push_constants<T>()"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub const ALL_KERNELS: &[KernelMatrixEntry]"),
        "{rendered}"
    );
    assert!(
        rendered.contains("include_str!(\"/shaders/fixture.tmpl.wgsl\")"),
        "{rendered}"
    );
    assert!(rendered.contains("pub enum Scalar {"), "{rendered}");
    assert!(rendered.contains("pub scalar: Scalar,"), "{rendered}");
    assert!(rendered.contains("pub workgroup_size: u32,"), "{rendered}");
    assert!(rendered.contains("pub struct ParamsBuilder<"), "{rendered}");
    assert!(
        rendered.contains("pub const fn builder() -> ParamsBuilder"),
        "{rendered}"
    );
    assert!(rendered.contains("layernorm: false,"), "{rendered}");
    assert!(rendered.contains("epsilon: 1e-5f32,"), "{rendered}");
    assert!(
        rendered.contains(".define_u32(\"WORKGROUP_SIZE\", self.workgroup_size)"),
        "{rendered}"
    );
}

#[test]
fn an_f32_declaration_blocks_the_eq_derive() {
    let rendered = render_one("norm", NORM).expect("norm must lower");
    assert!(!rendered.contains("PartialEq, Eq, Hash"), "{rendered}");

    let without_f32 = "/*! ---\nname: plain\ndescription: No float parameters\nparams:\n  - WORKGROUP_SIZE = u32\ntest-matrix:\n  - { WORKGROUP_SIZE: 64 }\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n";
    let rendered = render_one("plain", without_f32).expect("plain must lower");
    assert!(rendered.contains("PartialEq, Eq, Hash"), "{rendered}");

    let missing_matrix = "/*! ---\nname: bad\ndescription: Missing test-matrix\nparams:\n  - WORKGROUP_SIZE = u32\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n";
    let err = render_one("bad", missing_matrix).expect_err("missing test-matrix must fail");
    assert!(matches!(err.kind(), ErrorKind::MissingTestMatrix { stem } if stem == "bad"));
}

#[test]
fn fragments_are_listed_once_and_wired_into_every_template() {
    let parsed = header(NORM);
    let rendered = render_module(
        "shader",
        "/shaders",
        &[Kernel {
            name: "norm",
            unit: "norm.tmpl.wgsl",
            path: "/shaders/norm.tmpl.wgsl",
            source: NORM,
            header: &parsed,
        }],
        &[Fragment {
            name: "reduce",
            path: "/shaders/include/reduce.tmpl.wgsl",
            source: "",
            header: None,
        }],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("norm must lower");

    assert!(
        rendered.contains("pub const FRAGMENTS: &[(&str, &str)] = &["),
        "{rendered}"
    );
    assert!(
        rendered.contains(".include_all(super::FRAGMENTS.iter().copied())"),
        "{rendered}"
    );
}

#[test]
fn an_exhaustive_domain_has_no_unreachable_fallback_arm() {
    let all_types = crate::param::WgslType::ALL
        .iter()
        .map(|t| t.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let exhaustive = format!(
        "/*! ---\nname: anything\ndescription: Every WGSL type\ntypes:\n  - T = enum({all_types})\ntest-matrix:\n  - {{ T: f32 }}\n--- */\nalias _UsedT = T;\n"
    );
    let rendered = render_one("anything", &exhaustive).expect("anything must lower");
    assert!(!rendered.contains("other =>"), "{rendered}");

    let rendered = render_one("norm", NORM).expect("norm must lower");
    assert!(rendered.contains("other =>"), "{rendered}");
}

#[test]
fn two_declarations_that_lower_to_one_field_are_rejected() {
    let clashing = "/*! ---\nname: clash\ndescription: Clash\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - SCALAR = u32\ntest-matrix:\n  - { Scalar: f32, SCALAR: 1 }\n--- */\nalias _S = Scalar;\nconst _K: u32 = SCALAR;\n";
    let error = render_one("clash", clashing).expect_err("the collision must be reported");
    assert!(
        matches!(error.kind(), ErrorKind::FieldCollision { field, .. } if field == "scalar"),
        "{error}"
    );
}

#[test]
fn a_declaration_that_shadows_a_generated_item_is_rejected() {
    let shadowing = "/*! ---\nname: shadow\ndescription: Shadow\nparams:\n  - SOURCE = u32\ntest-matrix:\n  - { SOURCE: 1 }\n--- */\nconst _K: u32 = SOURCE;\n";
    let error = render_one("shadow", shadowing).expect_err("the shadowing must be reported");
    assert!(
        matches!(error.kind(), ErrorKind::ReservedRustName { name, .. } if name == "SOURCE"),
        "{error}"
    );
}

#[test]
fn a_keyword_field_becomes_a_raw_identifier() {
    let keyworded = "/*! ---\nname: keyworded\ndescription: Keyword\nparams:\n  - REF = u32\ntest-matrix:\n  - { REF: 4 }\n--- */\nconst _K: u32 = REF;\n";
    let rendered = render_one("keyworded", keyworded).expect("keyworded must lower");
    assert!(rendered.contains("pub r#ref: u32,"), "{rendered}");
    assert!(
        rendered.contains(".define_u32(\"REF\", self.r#ref)"),
        "{rendered}"
    );
}

#[test]
fn a_stem_that_cannot_name_a_module_is_rejected() {
    assert_eq!(
        rust_module_ident("norm_gated").expect("a plain stem must lower"),
        "norm_gated"
    );
    assert!(matches!(
        rust_module_ident("Norm")
            .expect_err("an uppercase stem cannot name a module")
            .kind(),
        ErrorKind::NotARustModule { .. }
    ));
    assert!(matches!(
        rust_module_ident("crate")
            .expect_err("`crate` cannot name a module")
            .kind(),
        ErrorKind::ReservedRustName { .. }
    ));
    assert_eq!(
        rust_module_ident("match").expect("a rawable keyword stem must lower"),
        "r#match"
    );
}

#[test]
fn shared_type_domains_are_hoisted_while_divergent_domains_stay_local() {
    let first = header(NORM);
    let matching_src = "/*! ---\nname: other\ndescription: Shares Scalar\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - WORKGROUP_SIZE = u32\ntest-matrix:\n  - { Scalar: f32, WORKGROUP_SIZE: 64 }\n--- */\nalias _S = Scalar;\nconst _WG: u32 = WORKGROUP_SIZE;\n";
    let matching = header(matching_src);
    let k_norm = Kernel {
        name: "norm",
        unit: "norm.tmpl.wgsl",
        path: "/shaders/norm.tmpl.wgsl",
        source: NORM,
        header: &first,
    };
    let k_other = Kernel {
        name: "other",
        unit: "other.tmpl.wgsl",
        path: "/shaders/other.tmpl.wgsl",
        source: matching_src,
        header: &matching,
    };
    let hoisted = render_module(
        "shader",
        "/shaders",
        &[k_norm, k_other],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("matching domains must lower");
    assert_eq!(hoisted.matches("pub enum Scalar {").count(), 1);
    assert_eq!(hoisted.matches("pub use super::Scalar;").count(), 2);

    let narrower_src = "/*! ---\nname: f32_only\ndescription: Restricts Scalar\ntypes:\n  - Scalar = enum(f32)\ntest-matrix:\n  - { Scalar: f32 }\n--- */\nalias _S = Scalar;\n";
    let narrower = header(narrower_src);
    let k_norm2 = Kernel {
        name: "norm",
        unit: "norm.tmpl.wgsl",
        path: "/shaders/norm.tmpl.wgsl",
        source: NORM,
        header: &first,
    };
    let k_narrow = Kernel {
        name: "f32_only",
        unit: "f32_only.tmpl.wgsl",
        path: "/shaders/f32_only.tmpl.wgsl",
        source: narrower_src,
        header: &narrower,
    };
    let isolated = render_module(
        "shader",
        "/shaders",
        &[k_norm2, k_narrow],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("divergent domains must lower into separate per-kernel enums");
    assert_eq!(isolated.matches("pub enum Scalar {").count(), 2);
    assert!(!isolated.contains("pub use super::Scalar;"));
}

#[test]
fn rejects_build_field_wildcard_stem_invalid_outer_module_and_kernel_matrix_entry_shadow() {
    let build_param = "/*! ---\nname: bad\ndescription: d\nparams:\n  - BUILD = bool := false\ntest-matrix:\n  - { BUILD: false }\n--- */\nconst _B: bool = BUILD;\n";
    let err = render_one("bad", build_param).expect_err("BUILD param must be rejected");
    assert!(
        matches!(err.kind(), ErrorKind::ReservedRustName { name, lowered, .. } if name == "BUILD" && lowered == "build"),
        "{err}"
    );

    let build_type = "/*! ---\nname: bad\ndescription: d\ntypes:\n  - Build = enum(f32)\ntest-matrix:\n  - { Build: f32 }\n--- */\nalias _B = Build;\n";
    let err = render_one("bad", build_type).expect_err("Build type param must be rejected");
    assert!(
        matches!(err.kind(), ErrorKind::ReservedRustName { name, .. } if name == "Build"),
        "{err}"
    );

    assert!(matches!(
        rust_module_ident("_").expect_err("`_` cannot name a module").kind(),
        ErrorKind::NotARustModule { name } if name == "_"
    ));

    let kme_type = "/*! ---\nname: bad\ndescription: d\ntypes:\n  - KernelMatrixEntry = enum(f32)\ntest-matrix:\n  - { KernelMatrixEntry: f32 }\n--- */\nalias _K = KernelMatrixEntry;\n";
    let err = render_one("bad", kme_type).expect_err("KernelMatrixEntry enum must be rejected");
    assert!(
        matches!(err.kind(), ErrorKind::ReservedRustName { name, .. } if name == "KernelMatrixEntry"),
        "{err}"
    );

    let parsed = header(NORM);
    let err = render_module(
        "BadMod",
        "shaders",
        &[Kernel {
            name: "norm",
            unit: "norm.tmpl.wgsl",
            path: "/shaders/norm.tmpl.wgsl",
            source: NORM,
            header: &parsed,
        }],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect_err("invalid outer module name must be rejected");
    assert!(matches!(err.kind(), ErrorKind::NotARustModule { .. }));

    let rendered = render_one("norm", NORM).expect("norm must lower");
    assert!(
        rendered.contains("self.bind_compiled()?.expand()"),
        "expand() must route through OnceLock-cached bind_compiled without scanning TEST_MATRIX:\n{rendered}"
    );
    assert!(
        rendered.contains("self.bind_compiled()?.expand_for(dialect)"),
        "expand_for() must route through OnceLock-cached bind_compiled without scanning TEST_MATRIX:\n{rendered}"
    );
}

#[test]
fn zero_param_shader_omits_self_from_template_uncached() {
    let zero_param = "\
/*! ---
name: plain_zero
description: Zero-parameter compute shader
--- */
@compute @workgroup_size(64)
fn main() {}
";
    let rendered = render_one("plain_zero", zero_param).expect("zero-param shader must lower");
    assert!(
        rendered.contains("fn template_uncached() -> ::wgsl_tmpl::Template {"),
        "0-param kernel must omit `self` on `template_uncached`:\n{rendered}"
    );
    assert!(
        !rendered.contains("fn template_uncached(self)"),
        "0-param kernel must not emit unused `self` receiver:\n{rendered}"
    );
    let always_zero = render_one_with_mode("plain_zero", zero_param, PrecompiledPointsMode::Always)
        .expect("zero-param Always shader must lower");
    assert!(
        always_zero.contains("let mut tmpl = Self::template_uncached();"),
        "Always template() must call Self::template_uncached():\n{always_zero}"
    );
    assert!(
        rendered.contains("pub fn template(self) -> ::wgsl_tmpl::Template {\n                let Self { .. } = self;\n                Self::template_uncached()\n            }"),
        "Lazy 0-param template() must call Self::template_uncached() cleanly:\n{rendered}"
    );
    assert!(
        rendered.contains(
            "fn bind_compiled() -> ::wgsl_tmpl::Result<::wgsl_tmpl::BoundTemplate<'static>>"
        ),
        "0-param kernel must omit `self` on `bind_compiled`:\n{rendered}"
    );
    assert!(
        rendered.contains("Self::bind_compiled()?.expand()"),
        "expand() must route through OnceLock-backed Self::bind_compiled():\n{rendered}"
    );
    assert!(
        rendered.contains("Self::bind_compiled()?.expand_for(dialect)"),
        "expand_for() must route through OnceLock-backed Self::bind_compiled():\n{rendered}"
    );
    assert!(
        rendered.contains("if index >= TEST_MATRIX.len() {"),
        "render_test_point() must bounds-check without an unused `point` binding:\n{rendered}"
    );
    assert!(
        rendered.contains("Params::template_uncached()"),
        "render_test_point() must call Params::template_uncached():\n{rendered}"
    );
    assert!(
        rendered.contains(
            "fn template_uncached() -> ::wgsl_tmpl::Template {\n                ::wgsl_tmpl::Template::new(SOURCE)\n            }"
        ),
        "0-param template_uncached() body must only call Template::new(SOURCE):\n{rendered}"
    );
    assert_eq!(
        super::render_include_str_expr("cargo_manifest_rel:/../../shaders/sky.tmpl.wesl"),
        "include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../shaders/sky.tmpl.wesl\"))"
    );
    assert_eq!(
        crate::wesl::canonicalize_wesl_module_owned(
            "import a::b;\nimport c::d;\nenable f16;\nconst K: u32 = 1u;\nfn f() {}\n".to_owned()
        ),
        "import a::b;\nimport c::d;\nenable f16;\nconst K: u32 = 1u;\nfn f() {}\n"
    );
    assert!(
        !rendered.contains("unused_self"),
        "0-param kernel must not mention or suppress unused_self:\n{rendered}"
    );

    // 0-param shader with shared fragments still omits `self` and registers FRAGMENTS.
    let parsed_zero = header(zero_param);
    let with_frag = render_module(
        "shader",
        "/shaders",
        &[Kernel {
            name: "plain_zero",
            unit: "plain_zero.tmpl.wgsl",
            path: "/shaders/plain_zero.tmpl.wgsl",
            source: zero_param,
            header: &parsed_zero,
        }],
        &[Fragment {
            name: "helper",
            path: "/shaders/include/helper.tmpl.wgsl",
            source: "",
            header: None,
        }],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("zero-param shader with fragment must lower");
    assert!(
        with_frag.contains("fn template_uncached() -> ::wgsl_tmpl::Template {"),
        "{with_frag}"
    );
    assert!(
        with_frag.contains(".include_all(super::FRAGMENTS.iter().copied())"),
        "{with_frag}"
    );

    // 1-param value-only shader keeps `self` receiver.
    let value_only = "\
/*! ---
name: one_val
description: One value param
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */
@compute @workgroup_size(WORKGROUP_SIZE)
fn main() {}
";
    let val_rendered = render_one("one_val", value_only).expect("value-only shader must lower");
    assert!(
        val_rendered.contains("fn template_uncached(self) -> ::wgsl_tmpl::Template {"),
        "{val_rendered}"
    );
    assert!(
        val_rendered.contains("self.workgroup_size"),
        "{val_rendered}"
    );

    // 1-param type-only shader keeps `self` receiver.
    let type_only = "\
/*! ---
name: one_type
description: One type param
types:
  - Scalar = enum(f32, f16)
test-matrix:
  - { Scalar: f32 }
--- */
alias _S = Scalar;
@compute @workgroup_size(64)
fn main() {}
";
    let type_rendered = render_one("one_type", type_only).expect("type-only shader must lower");
    assert!(
        type_rendered.contains("fn template_uncached(self) -> ::wgsl_tmpl::Template {"),
        "{type_rendered}"
    );
    assert!(
        type_rendered.contains("self.scalar.to_wgsl_type()"),
        "{type_rendered}"
    );

    // Value + type shader keeps `self` receiver.
    let both_rendered = render_one("norm", NORM).expect("norm must lower");
    assert!(
        both_rendered.contains("fn template_uncached(self) -> ::wgsl_tmpl::Template {"),
        "{both_rendered}"
    );
}

#[test]
fn shared_reflected_structs_are_hoisted_and_point_bindings_are_deduplicated() {
    let k1_src = "\
/*! ---
name: alpha
description: Alpha kernel
params:
  - ALT = bool := false
test-matrix:
  - { ALT: false }
  - { ALT: false }
  - { ALT: true }
  - { ALT: true }
--- */
struct SharedBlock { a: f32, b: u32 }
struct Divergent { x: u32 }
//!if ALT
@group(0) @binding(1) var<uniform> alt_u: SharedBlock;
//!else
@group(0) @binding(0) var<uniform> main_u: SharedBlock;
//!endif
@compute @workgroup_size(64) fn main() { let sink = Divergent(1u); }
";
    let k2_src = "\
/*! ---
name: beta
description: Beta kernel
params:
  - ALT = bool := false
test-matrix:
  - { ALT: false }
--- */
struct SharedBlock { a: f32, b: u32 }
struct Divergent { x: f32, y: f32 }
const _ALT: bool = ALT;
@group(0) @binding(0) var<uniform> main_u: SharedBlock;
@compute @workgroup_size(64) fn main() { let sink = Divergent(1.0, 2.0); }
";
    let h1 = header(k1_src);
    let h2 = header(k2_src);
    let rendered = render_module(
        "shader",
        "/shaders",
        &[
            Kernel {
                name: "alpha",
                unit: "alpha.tmpl.wgsl",
                path: "/shaders/alpha.tmpl.wgsl",
                source: k1_src,
                header: &h1,
            },
            Kernel {
                name: "beta",
                unit: "beta.tmpl.wgsl",
                path: "/shaders/beta.tmpl.wgsl",
                source: k2_src,
                header: &h2,
            },
        ],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("two kernels sharing a reflected struct must lower");

    assert_eq!(
        rendered.matches("pub struct SharedBlock {").count(),
        1,
        "identical reflected struct across >=2 kernels must be emitted once:\n{rendered}"
    );
    assert_eq!(
        rendered.matches("pub use super::SharedBlock;").count(),
        2,
        "each kernel module must re-export SharedBlock:\n{rendered}"
    );
    assert_eq!(
        rendered.matches("pub struct Divergent {").count(),
        2,
        "divergent reflected structs must stay kernel-local:\n{rendered}"
    );
    assert!(
        rendered.contains(
            "pub const POINT_BINDINGS: &[&[::wgsl_tmpl::BindingSlot]] = &[BINDINGS, BINDINGS, POINT_BINDINGS_SET_0, POINT_BINDINGS_SET_0];"
        ),
        "identical POINT_BINDINGS slices must deduplicate to BINDINGS and POINT_BINDINGS_SET_0:\n{rendered}"
    );
}

#[test]
fn cross_kernel_include_wires_sibling_kernel_into_template_uncached() {
    let slabs_src = "\
/*! ---
name: material_slabs
description: Reusable top-level kernel providing slab helpers
types:
  - Scalar = enum(f32, f16)
params:
  - QUALITY_TIER = u32 := 1
test-matrix:
  - { Scalar: f32, QUALITY_TIER: 1 }
--- */
alias _S = Scalar;
fn slab_factor() -> u32 { return QUALITY_TIER; }
@compute @workgroup_size(64) fn main() { let _x = slab_factor(); }
";
    let wet_road_src = "\
/*! ---
name: wet_road
description: Includes sibling top-level kernel material_slabs
params:
  - QUALITY_TIER = u32 := 1
test-matrix:
  - { QUALITY_TIER: 1 }
--- */
//!include \"material_slabs.tmpl.wgsl\" with Scalar = f32, QUALITY_TIER = QUALITY_TIER
@compute @workgroup_size(64) fn main() { let _x = slab_factor(); }
";
    let bridge_frag = "\
/*! ---
name: bridge
description: Fragment including sibling kernel
--- */
//!include \"material_slabs\" with Scalar = f32, QUALITY_TIER = 1
fn bridge_factor() -> u32 { return slab_factor(); }
";
    let transitive_src = "\
/*! ---
name: transitive_road
description: Transitively includes material_slabs via fragment bridge
--- */
//!include \"bridge\"
@compute @workgroup_size(64) fn main() { let _x = bridge_factor(); }
";
    let standalone_src = "\
/*! ---
name: standalone
description: Independent kernel without cross-kernel includes
--- */
@compute @workgroup_size(64) fn main() {}
";

    let h_slabs = header(slabs_src);
    let h_wet = header(wet_road_src);
    let h_trans = header(transitive_src);
    let h_alone = header(standalone_src);
    let mut known_headers = std::collections::BTreeMap::new();
    known_headers.insert("material_slabs".to_owned(), h_slabs.clone());
    known_headers.insert("wet_road".to_owned(), h_wet.clone());
    known_headers.insert("transitive_road".to_owned(), h_trans.clone());
    known_headers.insert("standalone".to_owned(), h_alone.clone());
    known_headers.insert("bridge".to_owned(), header(bridge_frag));

    let rendered = render_module(
        "shader",
        "/shaders",
        &[
            Kernel {
                name: "material_slabs",
                unit: "material_slabs.tmpl.wgsl",
                path: "/shaders/material_slabs.tmpl.wgsl",
                source: slabs_src,
                header: &h_slabs,
            },
            Kernel {
                name: "standalone",
                unit: "standalone.tmpl.wgsl",
                path: "/shaders/standalone.tmpl.wgsl",
                source: standalone_src,
                header: &h_alone,
            },
            Kernel {
                name: "transitive_road",
                unit: "transitive_road.tmpl.wgsl",
                path: "/shaders/transitive_road.tmpl.wgsl",
                source: transitive_src,
                header: &h_trans,
            },
            Kernel {
                name: "wet_road",
                unit: "wet_road.tmpl.wgsl",
                path: "/shaders/wet_road.tmpl.wgsl",
                source: wet_road_src,
                header: &h_wet,
            },
        ],
        &[Fragment {
            name: "bridge",
            path: "/shaders/include/bridge.tmpl.wgsl",
            source: bridge_frag,
            header: None,
        }],
        &known_headers,
        PrecompiledPointsMode::Lazy,
    )
    .expect("cross-kernel include module must lower");

    let wet_mod = rendered
        .split("pub mod wet_road {")
        .nth(1)
        .expect("wet_road module");
    assert!(
        wet_mod.contains(".include(super::material_slabs::NAME, super::material_slabs::SOURCE)"),
        "wet_road::Params::template_uncached must register sibling kernel material_slabs:\n{wet_mod}"
    );

    let trans_mod = rendered
        .split("pub mod transitive_road {")
        .nth(1)
        .and_then(|s| s.split("pub mod wet_road {").next())
        .expect("transitive_road module");
    assert!(
        trans_mod.contains(".include(super::material_slabs::NAME, super::material_slabs::SOURCE)"),
        "transitive_road::Params::template_uncached must register transitively included sibling kernel:\n{trans_mod}"
    );

    let alone_mod = rendered
        .split("pub mod standalone {")
        .nth(1)
        .and_then(|s| s.split("pub mod transitive_road {").next())
        .expect("standalone module");
    assert!(
        !alone_mod.contains("super::material_slabs::NAME"),
        "standalone kernel with no cross-kernel includes must stay slim:\n{alone_mod}"
    );
}

#[test]
fn value_enum_prevents_hoisted_struct_e0255_collision() {
    let k1_src = "\
/*! ---
name: with_enum
description: Declares closed-domain MODE enum and WGSL struct Mode
params:
  - MODE = u32 enum(1, 2)
test-matrix:
  - { MODE: 1 }
--- */
struct Mode { x: u32 }
@group(0) @binding(0) var<uniform> m: Mode;
@compute @workgroup_size(64) fn main() { let sink = MODE + m.x; }
";
    let k2_src = "\
/*! ---
name: plain_a
description: Declares WGSL struct Mode without value enum
--- */
struct Mode { x: u32 }
@group(0) @binding(0) var<uniform> m: Mode;
@compute @workgroup_size(64) fn main() { let sink = m.x; }
";
    let k3_src = "\
/*! ---
name: plain_b
description: Second kernel declaring WGSL struct Mode without value enum
--- */
struct Mode { x: u32 }
@group(0) @binding(0) var<uniform> m: Mode;
@compute @workgroup_size(64) fn main() { let sink = m.x; }
";
    let h1 = header(k1_src);
    let h2 = header(k2_src);
    let h3 = header(k3_src);
    let rendered = render_module(
        "shader",
        "/shaders",
        &[
            Kernel {
                name: "plain_a",
                unit: "plain_a.tmpl.wgsl",
                path: "/shaders/plain_a.tmpl.wgsl",
                source: k2_src,
                header: &h2,
            },
            Kernel {
                name: "plain_b",
                unit: "plain_b.tmpl.wgsl",
                path: "/shaders/plain_b.tmpl.wgsl",
                source: k3_src,
                header: &h3,
            },
            Kernel {
                name: "with_enum",
                unit: "with_enum.tmpl.wgsl",
                path: "/shaders/with_enum.tmpl.wgsl",
                source: k1_src,
                header: &h1,
            },
        ],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("value enum + shared WGSL struct must lower without collision");

    let enum_mod = rendered
        .split("pub mod with_enum {")
        .nth(1)
        .expect("with_enum module");
    assert!(
        enum_mod.contains("pub enum Mode {"),
        "with_enum must define value enum Mode:\n{enum_mod}"
    );
    assert!(
        enum_mod.contains("pub struct ShaderMode {"),
        "with_enum must rename colliding WGSL struct Mode to ShaderMode:\n{enum_mod}"
    );
    assert!(
        !enum_mod.contains("pub use super::Mode;"),
        "with_enum must NOT re-export super::Mode over pub enum Mode (E0255):\n{enum_mod}"
    );
}

#[test]
fn precompiled_for_has_uniform_signature_across_all_modes() {
    for mode in [
        PrecompiledPointsMode::Lazy,
        PrecompiledPointsMode::TestOnly,
        PrecompiledPointsMode::Always,
    ] {
        let rendered = render_one_with_mode("norm", NORM, mode).expect("norm must lower");
        assert!(
            rendered.contains("pub fn precompiled_for("),
            "mode {mode:?} must emit `pub fn precompiled_for`:\n{rendered}"
        );
        assert!(
            !rendered.contains("pub const fn precompiled_for("),
            "mode {mode:?} must not have `const fn` asymmetry on `precompiled_for`:\n{rendered}"
        );
    }
}

#[test]
fn transitive_renamed_and_divergent_nested_structs_stay_local() {
    let shared_nested = |name: &str| {
        format!(
            "/*! ---\n\
             name: {name}\n\
             description: Shared three-level nested structs\n\
             --- */\n\
             struct Mode {{ a: u32 }}\n\
             struct Mid {{ m: Mode, f: f32 }}\n\
             struct Top {{ mid: Mid, mids: array<Mid, 2> }}\n\
             var<push_constant> pc: Top;\n\
             @compute @workgroup_size(64) fn main() {{ let sink = pc.mid.m.a + u32(pc.mids[0].f); }}\n"
        )
    };
    let k1_src = shared_nested("k1");
    let k2_src = shared_nested("k2");
    let k3_src = "\
/*! ---
name: k3
description: Declares MODE enum with different inner Mode inside 2-hop and array-wrapped Top
params:
  - MODE = u32 enum(1, 2)
test-matrix:
  - { MODE: 1 }
--- */
struct Mode { b: f32 }
struct Mid { m: Mode, f: f32 }
struct Top { mid: Mid, mids: array<Mid, 2> }
var<push_constant> pc: Top;
@compute @workgroup_size(64) fn main() { let sink = MODE + u32(pc.mid.m.b + pc.mids[1].f); }
";
    let h1 = header(&k1_src);
    let h2 = header(&k2_src);
    let h3 = header(k3_src);
    let rendered = render_module(
        "shader",
        "/shaders",
        &[
            Kernel {
                name: "k1",
                unit: "k1.tmpl.wgsl",
                path: "/shaders/k1.tmpl.wgsl",
                source: &k1_src,
                header: &h1,
            },
            Kernel {
                name: "k2",
                unit: "k2.tmpl.wgsl",
                path: "/shaders/k2.tmpl.wgsl",
                source: &k2_src,
                header: &h2,
            },
            Kernel {
                name: "k3",
                unit: "k3.tmpl.wgsl",
                path: "/shaders/k3.tmpl.wgsl",
                source: k3_src,
                header: &h3,
            },
        ],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("3-level nested rename must lower");

    assert_eq!(
        rendered.matches("pub use super::Mode;").count(),
        2,
        "k1 and k2 must share hoisted Mode:\n{rendered}"
    );
    assert_eq!(
        rendered.matches("pub use super::Mid;").count(),
        2,
        "k1 and k2 must share hoisted Mid:\n{rendered}"
    );
    assert_eq!(
        rendered.matches("pub use super::Top;").count(),
        2,
        "k1 and k2 must share hoisted Top:\n{rendered}"
    );

    let k3_mod = rendered
        .split("pub mod k3 {")
        .nth(1)
        .expect("k3 module must be emitted");
    assert!(
        k3_mod.contains("pub enum Mode {"),
        "k3 must define value enum Mode:\n{k3_mod}"
    );
    assert!(
        k3_mod.contains("pub struct ShaderMode {"),
        "k3 must emit local ShaderMode:\n{k3_mod}"
    );
    assert!(
        k3_mod.contains("pub struct Mid {") && k3_mod.contains("pub m: ShaderMode,"),
        "k3 must emit local Mid referencing ShaderMode:\n{k3_mod}"
    );
    assert!(
        k3_mod.contains("pub struct Top {")
            && k3_mod.contains("pub mid: Mid,")
            && k3_mod.contains("pub mids: [Mid; 2],"),
        "k3 must emit local Top referencing local Mid and [Mid; 2]:\n{k3_mod}"
    );
    assert!(
        !k3_mod.contains("pub use super::Mode;")
            && !k3_mod.contains("pub use super::Mid;")
            && !k3_mod.contains("pub use super::Top;"),
        "k3 must never re-export hoisted Mode, Mid, or Top:\n{k3_mod}"
    );

    // Sibling case: non-renamed divergent inner struct must prevent outer hoisting of Mid and Top.
    let div_shared = |name: &str| {
        format!(
            "/*! ---\n\
             name: {name}\n\
             description: Shares Inner(u32) -> Mid -> Top\n\
             --- */\n\
             struct Inner {{ a: u32 }}\n\
             struct Mid {{ inner: Inner }}\n\
             struct Top {{ mid: Mid, mids: array<Mid, 2> }}\n\
             var<push_constant> pc: Top;\n\
             @compute @workgroup_size(64) fn main() {{ let sink = pc.mid.inner.a + pc.mids[0].inner.a; }}\n"
        )
    };
    let d1_src = div_shared("d1");
    let d2_src = div_shared("d2");
    let d3_src = "\
/*! ---
name: d3
description: Divergent non-renamed Inner(i32) with identical Mid/Top signatures
--- */
struct Inner { b: i32 }
struct Mid { inner: Inner }
struct Top { mid: Mid, mids: array<Mid, 2> }
var<push_constant> pc: Top;
@compute @workgroup_size(64) fn main() { let sink = pc.mid.inner.b + pc.mids[1].inner.b; }
";
    let hd1 = header(&d1_src);
    let hd2 = header(&d2_src);
    let hd3 = header(d3_src);
    let div_rendered = render_module(
        "shader",
        "/shaders",
        &[
            Kernel {
                name: "d1",
                unit: "d1.tmpl.wgsl",
                path: "/shaders/d1.tmpl.wgsl",
                source: &d1_src,
                header: &hd1,
            },
            Kernel {
                name: "d2",
                unit: "d2.tmpl.wgsl",
                path: "/shaders/d2.tmpl.wgsl",
                source: &d2_src,
                header: &hd2,
            },
            Kernel {
                name: "d3",
                unit: "d3.tmpl.wgsl",
                path: "/shaders/d3.tmpl.wgsl",
                source: d3_src,
                header: &hd3,
            },
        ],
        &[],
        &std::collections::BTreeMap::new(),
        PrecompiledPointsMode::Lazy,
    )
    .expect("divergent inner struct must lower");
    assert!(
        !div_rendered.contains("pub use super::Inner;")
            && !div_rendered.contains("pub use super::Mid;")
            && !div_rendered.contains("pub use super::Top;"),
        "divergent non-renamed Inner must prevent outer hoisting of Inner, Mid, and Top:\n{div_rendered}"
    );
    assert_eq!(
        div_rendered.matches("pub struct Top {").count(),
        3,
        "each kernel must keep its own local Top when Inner diverges:\n{div_rendered}"
    );
}
