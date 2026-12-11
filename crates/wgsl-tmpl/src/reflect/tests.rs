use std::collections::BTreeSet;

use super::{
    BindingAccess, BindingSlot, KernelPointLayouts, PrecompiledEmission, reflect_wgsl_layout,
    render_layout_consts, render_named_bindings_mod, render_precompiled_points_expr,
};

#[test]
fn extracts_sorted_bindings_and_push_constant_size() {
    let wgsl = "\
alias Scalar = f16;
struct Push {
    n: u32,
    scale: f32,
    vec: vec3<Scalar>,
}
/* @group(0) @binding(9) var<storage, read> ignored_in_comment: array<f32>; */
@group(0) @binding(2) var<storage, read_write> out_buf: array<Scalar>;
@group(0) @binding(0) var<storage, read> in_buf: array<Scalar>;
@group(0) @binding(1) var<uniform> cfg: Push;
var<push_constant> push: Push;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(
        reflected.bindings,
        [
            BindingSlot {
                group: 0,
                binding: 0,
                access: BindingAccess::StorageRead
            },
            BindingSlot {
                group: 0,
                binding: 1,
                access: BindingAccess::Uniform
            },
            BindingSlot {
                group: 0,
                binding: 2,
                access: BindingAccess::StorageReadWrite
            },
        ]
    );
    assert_eq!(reflected.push_constant_bytes, 16);

    let rendered_mod = render_named_bindings_mod(&reflected.named_bindings);
    assert!(
        rendered_mod.contains("pub mod bindings {"),
        "{rendered_mod}"
    );
    assert!(
        rendered_mod.contains("pub const IN_BUF: u32 = 0;"),
        "{rendered_mod}"
    );
    assert!(
        rendered_mod.contains("pub const CFG: u32 = 1;"),
        "{rendered_mod}"
    );
    assert!(
        rendered_mod.contains("pub const OUT_BUF: u32 = 2;"),
        "{rendered_mod}"
    );
}

#[test]
fn reflects_params_as_shader_params_to_avoid_collision() {
    let wgsl = "\
struct Params {
    alpha: f32,
    beta: f32,
}
var<push_constant> params: Params;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.push_constant_bytes, 8);
    assert_eq!(reflected.structs.len(), 1);
    let s = &reflected.structs[0];
    assert_eq!(s.wgsl_name, "Params");
    assert_eq!(s.rust_name, "ShaderParams");
    assert_eq!(s.size, 8);
    assert_eq!(s.align, 4);

    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("pub struct ShaderParams {"),
        "must emit ShaderParams rather than colliding Params:\n{rendered}"
    );
    assert!(
        rendered.contains("pub alpha: f32,"),
        "must contain fields:\n{rendered}"
    );
    assert!(
        rendered.contains("pub beta: f32,"),
        "must contain fields:\n{rendered}"
    );
    assert!(
        rendered.contains("pub type PushConstants = ShaderParams;"),
        "must emit PushConstants alias:\n{rendered}"
    );
    assert!(
        rendered.contains("const _: () = assert_push_constants::<PushConstants>();"),
        "must emit compile-time push-constant size assertion:\n{rendered}"
    );
}

#[test]
fn reflects_struct_with_explicit_padding_for_vec3() {
    let wgsl = "\
struct Particle {
    pos: vec3<f32>,
    mass: f32,
}
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 1);
    let s = &reflected.structs[0];
    assert_eq!(s.wgsl_name, "Particle");
    assert_eq!(s.rust_name, "Particle");
    assert_eq!(s.size, 16);
    assert_eq!(s.align, 16);

    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("#[repr(C, align(16))]"),
        "must specify align(16) when alignment > 4:\n{rendered}"
    );
    assert!(
        rendered.contains("pub struct Particle {"),
        "must emit Particle:\n{rendered}"
    );
    assert!(
        rendered.contains("pub pos: [f32; 3],"),
        "must contain [f32; 3] pos:\n{rendered}"
    );
    assert!(
        rendered.contains("pub mass: f32,"),
        "must contain mass:\n{rendered}"
    );
}

#[test]
fn reflects_push_constants_named_struct_without_duplicate_alias() {
    let wgsl = "\
struct PushConstants {
    scale: f32,
}
var<push_constant> pc: PushConstants;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.push_constant_bytes, 4);
    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("pub struct PushConstants {"),
        "must emit PushConstants struct:\n{rendered}"
    );
    assert!(
        !rendered.contains("pub type PushConstants = PushConstants;"),
        "must not emit redundant self alias:\n{rendered}"
    );
    assert!(
        rendered.contains("const _: () = assert_push_constants::<PushConstants>();"),
        "must emit compile-time assertion for PushConstants:\n{rendered}"
    );
}

#[test]
fn classifies_texture_storage_texture_and_sampler_bindings() {
    let wgsl = "\
alias OutTex = texture_storage_2d<rgba16float, write>;
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: u32;
@group(0) @binding(2) var working_tex: OutTex;
@group(0) @binding(3) var input_samp: sampler;
@group(0) @binding(4) var shadow_samp: sampler_comparison;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(
        reflected.bindings,
        [
            BindingSlot {
                group: 0,
                binding: 0,
                access: BindingAccess::Texture,
            },
            BindingSlot {
                group: 0,
                binding: 1,
                access: BindingAccess::Uniform,
            },
            BindingSlot {
                group: 0,
                binding: 2,
                access: BindingAccess::StorageTexture,
            },
            BindingSlot {
                group: 0,
                binding: 3,
                access: BindingAccess::Sampler,
            },
            BindingSlot {
                group: 0,
                binding: 4,
                access: BindingAccess::Sampler,
            },
        ]
    );
}

#[test]
fn reflects_const_expressions_arrays_and_matrices_in_structs() {
    let wgsl = "\
const BASE: u32 = 1u << 4u;
const HIST_BINS: u32 = (BASE + 4u) * (10u - 6u);
const HEX_PAD: u32 = 0x10u / 4u;
struct UniformBlock {
    xform: mat4x4<f32>,
    rot: mat3x3f,
    bins: array<f32, HIST_BINS>,
    tail: array<u32, HEX_PAD>,
}
var<push_constant> u: UniformBlock;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 1);
    let s = &reflected.structs[0];
    // mat4x4<f32> = 64B (align 16)
    // mat3x3f = 3 cols * 16B stride = 48B (align 16) -> offset 112
    // bins: array<f32, 80> = 320B (align 4) -> offset 432
    // tail: array<u32, 4> = 16B (align 4) -> offset 448 (multiple of 16)
    assert_eq!(s.size, 448);
    assert_eq!(s.align, 16);
    assert_eq!(reflected.push_constant_bytes, 448);

    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("pub xform: [[f32; 4]; 4],"),
        "must reflect mat4x4<f32>:\n{rendered}"
    );
    assert!(
        rendered.contains("pub rot: [[f32; 4]; 3],"),
        "must reflect mat3x3f with 16-byte column stride:\n{rendered}"
    );
    assert!(
        rendered.contains("pub bins: [f32; 80],"),
        "must reflect const-expression array<f32, HIST_BINS>:\n{rendered}"
    );
    assert!(
        rendered.contains("pub tail: [u32; 4],"),
        "must reflect hex const-expression array<u32, HEX_PAD>:\n{rendered}"
    );
}

#[test]
fn nested_struct_with_f32_propagates_has_floats_and_omits_eq_hash() {
    let wgsl = "\
struct InnerFloat {
    scale: f32,
}
struct OuterWrapper {
    inner: InnerFloat,
    count: u32,
}
struct PureIntInner {
    a: u32,
}
struct PureIntOuter {
    inner: PureIntInner,
    b: u32,
}
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 4);
    assert!(reflected.structs[0].has_floats);
    assert!(
        reflected.structs[1].has_floats,
        "OuterWrapper containing InnerFloat must propagate has_floats = true"
    );
    assert!(!reflected.structs[2].has_floats);
    assert!(!reflected.structs[3].has_floats);

    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("#[derive(Debug, Clone, Copy, PartialEq)]\npub struct OuterWrapper"),
        "OuterWrapper must omit Eq, Hash:\n{rendered}"
    );
    assert!(
        rendered.contains(
            "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]\npub struct PureIntOuter"
        ),
        "PureIntOuter must derive Eq, Hash:\n{rendered}"
    );
}

#[test]
fn precompiled_points_deduplicate_identical_dialect_sources_and_sanitize_params_builder() {
    let wgsl = "struct ParamsBuilder { n: u32 }\n@compute @workgroup_size(64) fn main() {}\n";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 1);
    assert_eq!(reflected.structs[0].rust_name, "ShaderParamsBuilder");

    let shared_src = "@compute @workgroup_size(64) fn main() {}\n".to_owned();
    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected.clone(), reflected],
        precompiled_points: vec![
            super::codegen::PrecompiledPointData {
                vulkan_source: shared_src.clone(),
                webgpu_source: shared_src,
                wesl_source: None,
                msl_source: None,
                glsl_source: None,
                has_push_constants: false,
            },
            super::codegen::PrecompiledPointData {
                vulkan_source: "var<immediate> p: u32;\n".to_owned(),
                webgpu_source: "@group(1) @binding(0) var<uniform> p: u32;\n".to_owned(),
                wesl_source: None,
                msl_source: None,
                glsl_source: None,
                has_push_constants: true,
            },
        ],
        entry_points: vec!["main".to_owned()],
        entry_point_stages: vec![("main".to_owned(), super::ShaderStage::Compute)],
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Inline,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        rendered.contains("pub struct ShaderParamsBuilder"),
        "WGSL struct ParamsBuilder must be sanitized:\n{rendered}"
    );
    assert!(
        rendered.contains("const PRECOMPILED_SHARED_0: &str ="),
        "identical Vulkan/WebGPU sources must share a single const:\n{rendered}"
    );
    assert!(
        rendered.contains(
            "vulkan_source: PRECOMPILED_SHARED_0,\n        webgpu_source: PRECOMPILED_SHARED_0,"
        ),
        "both dialects must reference PRECOMPILED_SHARED_0:\n{rendered}"
    );
    assert!(
        !rendered.contains("PRECOMPILED_SHARED_1"),
        "divergent push-constant dialects must remain distinct:\n{rendered}"
    );

    let slim = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        slim.contains("pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];"),
        "Empty emission must emit empty PRECOMPILED_POINTS:\n{slim}"
    );
    assert!(
        !slim.contains("PRECOMPILED_SHARED_0"),
        "Empty emission must not emit embedded WGSL string literals:\n{slim}"
    );

    let test_only = render_layout_consts(
        &layouts,
        PrecompiledEmission::TestOnlyInclude("/tmp/out/shader_precompiled/demo.rs"),
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(
        test_only.contains("#[cfg(test)]\npub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = include!(\"/tmp/out/shader_precompiled/demo.rs\");"),
        "TestOnlyInclude must gate include! under #[cfg(test)]:\n{test_only}"
    );
    assert!(
        test_only.contains("#[cfg(not(test))]\npub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];"),
        "TestOnlyInclude must emit &[] under #[cfg(not(test))]:\n{test_only}"
    );
    let expr = render_precompiled_points_expr(&layouts.precompiled_points);
    assert!(
        expr.contains("const PRECOMPILED_SHARED_0: &str ="),
        "{expr}"
    );
    assert!(
        expr.contains("const POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &["),
        "{expr}"
    );
}

#[test]
fn skips_push_constant_alias_when_type_is_unemitted_scalar_or_contains_bool() {
    let scalar_pc = "var<push_constant> count: u32;\n";
    let r_scalar = reflect_wgsl_layout(scalar_pc);
    assert_eq!(r_scalar.push_constant_bytes, 4);
    assert!(
        r_scalar.structs.is_empty(),
        "scalar push constant must not emit struct mirrors: {:?}",
        r_scalar.structs
    );
    let layouts_scalar = KernelPointLayouts {
        primary: r_scalar.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![r_scalar],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered_scalar = render_layout_consts(
        &layouts_scalar,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(!rendered_scalar.contains("pub type PushConstants ="));
    assert!(!rendered_scalar.contains("assert_push_constants::<PushConstants>()"));

    let bool_struct_wgsl = "\
struct Guard {
    active: bool,
    idx: u32,
}
struct OuterGuard {
    guard: Guard,
}
var<push_constant> pc: Guard;
";
    let r_bool = reflect_wgsl_layout(bool_struct_wgsl);
    assert!(
        r_bool.structs.is_empty(),
        "WGSL structs containing non-host-shareable `bool` must not be emitted: {:?}",
        r_bool.structs
    );
    let layouts_bool = KernelPointLayouts {
        primary: r_bool.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![r_bool],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered_bool = render_layout_consts(
        &layouts_bool,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(!rendered_bool.contains("pub struct Guard"));
    assert!(!rendered_bool.contains("pub type PushConstants ="));
    assert!(!rendered_bool.contains("assert_push_constants::<PushConstants>()"));
}

#[test]
fn omits_broken_entrypoint_doc_link_when_no_entry_points_exist() {
    let wgsl = "struct EntryPoint { n: u32 }\n";
    let reflected = reflect_wgsl_layout(wgsl);
    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(rendered.contains("pub struct ShaderEntryPoint {"));
    assert!(
        !rendered.contains("[`EntryPoint`]"),
        "must not emit broken intra-doc link when EntryPoint enum is absent:\n{rendered}"
    );
}

#[test]
fn renames_reflected_struct_colliding_with_declared_type_param_enum() {
    let wgsl = "\
struct Scalar {
    x: f32,
}
struct Wrapper {
    inner: Scalar,
    list: array<Scalar, 2>,
}
var<push_constant> pc: Scalar;
";
    let reflected = reflect_wgsl_layout(wgsl);
    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: Vec::new(),
        entry_point_stages: Vec::new(),
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: vec!["Scalar".to_owned()],
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(rendered.contains("pub struct ShaderScalar {"), "{rendered}");
    assert!(rendered.contains("pub inner: ShaderScalar,"), "{rendered}");
    assert!(
        rendered.contains("pub list: [ShaderScalar; 2],"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pub type PushConstants = ShaderScalar;"),
        "{rendered}"
    );
}

#[test]
fn disambiguates_colliding_entry_point_variant_identifiers() {
    let wgsl = "";
    let reflected = reflect_wgsl_layout(wgsl);
    let layouts = KernelPointLayouts {
        primary: reflected.clone(),
        primary_named_bindings: Vec::new(),
        points: vec![reflected],
        precompiled_points: Vec::new(),
        entry_points: vec!["foo_bar".to_owned(), "fooBar".to_owned()],
        entry_point_stages: vec![
            ("foo_bar".to_owned(), super::ShaderStage::Compute),
            ("fooBar".to_owned(), super::ShaderStage::Fragment),
        ],
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
        point_required_features: Vec::new(),
        point_webgpu_features: Vec::new(),
        has_portable_fallback: true,
        declared_type_names: Vec::new(),
    };
    let rendered = render_layout_consts(
        &layouts,
        PrecompiledEmission::Empty,
        &BTreeSet::new(),
        &[],
        "",
        None,
    );
    assert!(rendered.contains("FooBar,"), "{rendered}");
    assert!(rendered.contains("FooBar2,"), "{rendered}");
    assert!(
        rendered.contains("Self::FooBar => \"foo_bar\","),
        "{rendered}"
    );
    assert!(
        rendered.contains("Self::FooBar2 => \"fooBar\","),
        "{rendered}"
    );
}

#[test]
fn reflects_custom_size_tail_padding_field_collisions_and_unrawable_keywords() {
    let wgsl = "\
struct Custom {
    @size(16) x: f32,
    @align(16) @size(2) y: u32,
    pad0: u32,
    a: u32,
    _a: u32,
    self: u32,
    crate: u32,
    super: u32,
    type: u32,
}
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 1);
    let s = &reflected.structs[0];
    // x @size(16) -> 4B f32 + 12B tail padding (offset 0..16)
    // y @align(16) @size(2 clamped to 4) -> offset 16..20
    // pad0..type = 7 * 4B = 28B -> offset 20..48 (multiple of 16)
    assert_eq!(s.size, 48);
    assert_eq!(s.align, 16);
    let idents: Vec<&str> = s.fields.iter().map(|f| f.ident.as_str()).collect();
    // User field `pad0` must NOT collide with synthesized padding; tail pad becomes `pad1`.
    assert!(idents.contains(&"pub pad0"), "{idents:?}");
    assert!(idents.contains(&"pub pad1"), "{idents:?}");
    assert!(idents.contains(&"pub a"), "{idents:?}");
    assert!(idents.contains(&"pub a_1"), "{idents:?}");
    assert!(idents.contains(&"pub self_"), "{idents:?}");
    assert!(idents.contains(&"pub crate_"), "{idents:?}");
    assert!(idents.contains(&"pub super_"), "{idents:?}");
    assert!(idents.contains(&"pub r#type"), "{idents:?}");
    assert!(
        !idents
            .iter()
            .any(|id| *id == "pub r#self" || *id == "pub r#crate" || *id == "pub r#super")
    );
    let unique: BTreeSet<&str> = idents.iter().copied().collect();
    assert_eq!(unique.len(), idents.len(), "duplicate idents: {idents:?}");
    assert!(
        s.fields
            .iter()
            .any(|f| f.ident == "pub pad1" && f.ty == "[u8; 12]"),
        "expected [u8; 12] tail pad for @size(16) f32: {:?}",
        s.fields
    );
}

#[test]
fn respects_bitwise_precedence_multi_hop_matrix_alias_and_keyword_boundaries() {
    // 1 | 2 & 0 == 1 | (2 & 0) == 1 (NOT (1 | 2) & 0 == 0)
    // 1 | 3 ^ 2 == 1 | (3 ^ 2) == 1 | 1 == 1 (NOT (1 | 3) ^ 2 == 1)
    // 3 ^ 1 & 2 == 3 ^ (1 & 2) == 3 (NOT (3 ^ 1) & 2 == 2)
    let wgsl = "\
alias FloatBase = f32;
alias MidScalar = FloatBase;
const_assert 1u == 1u;
alias_helper = 99u;
const A: u32 = 1u | 2u & 0u;
const B: u32 = 3u ^ 1u & 2u;
const C: u32 = 0x0A;
struct Push {
    m: mat2x2<MidScalar>,
    a: array<u32, A>,
    b: array<u32, B>,
    c: array<u32, C>,
}
alias PushAlias = Push;
var<push_constant> pc: PushAlias;
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.push_constant_ty.as_deref(), Some("Push"));
    assert_eq!(reflected.structs.len(), 1);
    let s = &reflected.structs[0];
    assert!(
        s.fields
            .iter()
            .any(|f| f.ident == "pub m" && f.ty == "[[f32; 2]; 2]"),
        "{:?}",
        s.fields
    );
    assert!(
        s.fields
            .iter()
            .any(|f| f.ident == "pub a" && f.ty == "[u32; 1]"),
        "{:?}",
        s.fields
    );
    assert!(
        s.fields
            .iter()
            .any(|f| f.ident == "pub b" && f.ty == "[u32; 3]"),
        "{:?}",
        s.fields
    );
    assert!(
        s.fields
            .iter()
            .any(|f| f.ident == "pub c" && f.ty == "[u32; 10]"),
        "{:?}",
        s.fields
    );
}

#[test]
fn hoisted_shared_params_structs_use_plain_backticks_not_broken_intra_doc_links() {
    let wgsl = "\
struct Params { x: u32 }
struct ParamsBuilder { y: u32 }
struct EntryPoint { z: u32 }
";
    let reflected = reflect_wgsl_layout(wgsl);
    assert_eq!(reflected.structs.len(), 3);
    let struct_aligns = std::collections::BTreeMap::new();
    for s in &reflected.structs {
        let rendered = super::render_shared_reflected_struct(s, &struct_aligns, &[], None);
        assert!(
            !rendered.contains("[`Params`]"),
            "outer-module hoisted struct must not emit broken [`Params`] doc link:\n{rendered}"
        );
        assert!(
            !rendered.contains("[`ParamsBuilder`]"),
            "outer-module hoisted struct must not emit broken [`ParamsBuilder`] doc link:\n{rendered}"
        );
        assert!(
            !rendered.contains("[`EntryPoint`]"),
            "outer-module hoisted struct must not emit broken [`EntryPoint`] doc link:\n{rendered}"
        );
        assert!(
            rendered.contains(&format!("to avoid collision with `{}`", s.wgsl_name)),
            "outer-module hoisted struct must still document rename with plain backticks:\n{rendered}"
        );
    }
}
