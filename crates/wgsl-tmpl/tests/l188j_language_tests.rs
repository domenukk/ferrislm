// verification-level: V2
//! End-to-end positive and negative tests for `L188.J` (`wgsl-tmpl` v2.1 language,
//! confirmed spec-audit bug fixes, value domains/ranges, `//!assert`, `overrides:`,
//! `requires:` contracts, unreachable-branch rejection, multi-dialect `.tmpl.metal`/`.tmpl.glsl`,
//! and offline SPIR-V / `.metallib` pre-bake emitters).

use std::{borrow::Cow, collections::BTreeMap, fs, path::PathBuf};

use wgsl_tmpl::{
    ErrorKind, KnownFragments, PushConstantSlot, TargetDialect, Template, WgslType,
    build_support::{
        EmbedConfig, MetallibCompileConfig, MetallibPrebakeOutcome, PrecompiledPointsMode,
        SPIRV_MAGIC_WORD, SpirvPrebakeInput, embed_shader_dir_to, embed_shader_dir_to_with_config,
        emit_prebaked_metallib_module, lint_shader_dir, parse_spirv_words, prebake_metallib_source,
        prebake_spirv_module,
    },
    include_dag_edges, source_fingerprint, try_lower_dialect, validate_source,
};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "wgsl_tmpl_l188j_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        if dir.exists()
            && let Err(err) = fs::remove_dir_all(&dir)
        {
            tracing::warn!(path = %dir.display(), error = %err, "failed clearing temp dir");
        }
        assert!(
            fs::create_dir_all(&dir).is_ok(),
            "failed creating temp dir {}",
            dir.display()
        );
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::warn!(path = %self.0.display(), error = %err, "cleanup failed");
        }
    }
}

#[test]
fn bug_fixes_i32_min_f32_concrete_suffix_and_f16_scalar_params() {
    let src = "\
/*! ---
name: literals
description: Tests i32::MIN, concrete f32 suffix, and f16 scalar params
params:
  - MIN_VAL = i32 := -2147483648
  - SCALE = f32 := 10000.0
  - HALF_EPS = f16 := 0.5h
--- */
const A: i32 = MIN_VAL;
const B: f32 = SCALE;
const C: f16 = HALF_EPS;
";
    let wgsl = Template::new(src).expand().expect("wgsl expand");
    assert!(wgsl.contains("enable f16;\n"), "{wgsl}");
    assert!(
        wgsl.contains("const MIN_VAL: i32 = (-2147483647i - 1i);"),
        "{wgsl}"
    );
    assert!(wgsl.contains("const SCALE: f32 = 10000.0f;"), "{wgsl}");
    assert!(wgsl.contains("const HALF_EPS: f16 = 0.5h;"), "{wgsl}");

    let msl = Template::new(src)
        .expand_for(TargetDialect::Msl)
        .expect("msl expand");
    assert!(
        msl.source
            .contains("constant int MIN_VAL = (-2147483647 - 1);"),
        "{}",
        msl.source
    );
    assert!(
        msl.source.contains("constant float SCALE = 10000.0f;"),
        "{}",
        msl.source
    );
    assert!(
        msl.source.contains("constant half HALF_EPS = 0.5h;"),
        "{}",
        msl.source
    );

    let glsl = Template::new(src)
        .expand_for(TargetDialect::Glsl)
        .expect("glsl expand");
    assert!(
        glsl.source
            .contains("const int MIN_VAL = (-2147483647 - 1);"),
        "{}",
        glsl.source
    );
    assert!(
        glsl.source.contains("const float16_t HALF_EPS = 0.5hf;"),
        "{}",
        glsl.source
    );
}

#[test]
fn bug_fixes_subgroup_matrix_requires_multiline_preamble_and_f16_hex_scientific() {
    let src = "\
/*! ---
name: ext_probe
description: Verifies subgroupMatrix separation, requires directives, multiline preamble, and f16 literals
params:
  - N = u32 := 64
--- */
enable f16,
  subgroups;

fn helper(p: ptr<storage, array<f32>, read_write>, q: ptr<function, array<f32, 4>>) -> u32 {
    let a = 1.0e-3h;
    let b = 0x1.0p-1h;
    let _m = subgroupMatrixLoad(p, 0u, false, 8u);
    let _d = dot4I8Packed(1u, 2u);
    let _s = subgroupAdd(a + b);
    q[0] = 1.0f;
    return N + _d;
}
";
    let expanded = Template::new(src).expand().expect("expand");
    assert!(
        expanded.contains("enable f16,\n  subgroups;\n\nenable chromium_experimental_subgroup_matrix;\nrequires packed_4x8_integer_dot_product;\nrequires unrestricted_pointer_parameters;\nrequires pointer_composite_access;\nconst N: u32 = 64u;\n"),
        "unexpected prologue splice:\n{expanded}"
    );
    // Must not duplicate already-enabled `f16` or `subgroups`.
    assert_eq!(expanded.matches("enable f16;").count(), 0);
    assert_eq!(expanded.matches("enable subgroups;").count(), 0);
}

#[test]
fn bug_fix_webgpu_push_constant_collision_and_explicit_slot_annotation() {
    let colliding = "\
/*! ---
name: collide
description: Collides with default WebGPU @group(1) @binding(0)
--- */
struct Push { n: u32 }
@group(1) @binding(0) var<storage, read> extra: array<f32>;
var<push_constant> pc: Push;
";
    let err = validate_source("collide.tmpl.wgsl", colliding, &KnownFragments::new())
        .expect_err("must reject colliding @group(1) @binding(0)");
    assert!(matches!(
        err.kind(),
        ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0
        }
    ));

    let err_expand = Template::new(colliding)
        .expand_for(TargetDialect::WebGpu)
        .expect_err("expand_for(WebGpu) must also reject collision");
    assert!(matches!(
        err_expand.kind(),
        ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0
        }
    ));

    let explicit_slot = "\
/*! ---
name: custom_slot
description: Explicit WebGPU push-constant uniform slot avoids collision
webgpu-push-slot: @group(2) @binding(0)
--- */
struct Push { n: u32 }
@group(1) @binding(0) var<storage, read> extra: array<f32>;
var<push_constant> pc: Push;
";
    validate_source(
        "custom_slot.tmpl.wgsl",
        explicit_slot,
        &KnownFragments::new(),
    )
    .expect("custom slot must validate");
    let wgpu = Template::new(explicit_slot)
        .expand_for(TargetDialect::WebGpu)
        .expect("custom slot must expand");
    assert!(wgpu.has_push_constants);
    assert!(
        wgpu.source
            .contains("@group(2) @binding(0) var<uniform> pc: Push;"),
        "{}",
        wgpu.source
    );
    assert!(try_lower_dialect("x", colliding, TargetDialect::WebGpu).is_err());
    assert_eq!(
        PushConstantSlot::DEFAULT_WEBGPU,
        PushConstantSlot {
            group: 1,
            binding: 0
        }
    );
}

#[test]
fn bf16_matrices_value_enums_ranges_asserts_and_overrides_work_end_to_end() {
    let src = "\
/*! ---
name: matmul_cfg
description: Exercises bf16, matrices, closed value enums, range bounds, asserts, and overrides
types:
  - Elem = enum(f16, bf16)
  - TileMat = enum(mat4x4<f32>, mat4x4<f16>) := mat4x4<f32>
params:
  - SUBGROUP_SIZE = u32 enum(16, 32, 64) := 32
  - TILE_K = u32(16..=256) := 64
  - EPS = f32(0.0..=1.0) := 1e-6
overrides:
  - @id(0) USE_FAST = bool := true
  - SCALE_OVERRIDE = f32 := 1.0
test-matrix:
  - { Elem: f16, TileMat: mat4x4<f16>, SUBGROUP_SIZE: 32, TILE_K: 64 }
  - { Elem: bf16, TileMat: mat4x4<f32>, SUBGROUP_SIZE: 16, TILE_K: 32 }
--- */
//!assert TILE_K % SUBGROUP_SIZE == 0 && TILE_K >= 0x10 && EPS <= 1e-5 : \"TILE_K ({{TILE_K}}) must be divisible by SUBGROUP_SIZE ({{SUBGROUP_SIZE}})\"
//!match SUBGROUP_SIZE
//!case 16
const SG_STRIDE: u32 = 16u;
//!case 32 | 64
const SG_STRIDE: u32 = SUBGROUP_SIZE;
//!endmatch
alias A = Elem;
alias M = TileMat;
const LIM: u32 = TILE_K;
const E: f32 = EPS;
fn k() { let _x = USE_FAST; let _y = SCALE_OVERRIDE; }
";
    validate_source("matmul_cfg.tmpl.wgsl", src, &KnownFragments::new()).expect("validates");

    let expanded = Template::new(src)
        .define_type("Elem", WgslType::F16)
        .define_type("TileMat", WgslType::Mat4x4F16)
        .define_u32("SUBGROUP_SIZE", 32)
        .define_u32("TILE_K", 64)
        .expand()
        .expect("valid binding expands");
    assert!(expanded.contains("enable f16;"));
    assert!(expanded.contains("alias TileMat = mat4x4<f16>;"));
    assert!(expanded.contains("@id(0) override USE_FAST: bool = true;"));
    assert!(expanded.contains("@id(1) override SCALE_OVERRIDE: f32 = 1.0f;"));
    assert!(expanded.contains("const SG_STRIDE: u32 = SUBGROUP_SIZE;"));

    // Assert failure with interpolated message.
    let assert_err = Template::new(src)
        .define_type("Elem", WgslType::F16)
        .define_u32("SUBGROUP_SIZE", 32)
        .define_u32("TILE_K", 48)
        .expand()
        .expect_err("TILE_K=48 % SUBGROUP_SIZE=32 != 0 must fail assert");
    assert!(matches!(
        assert_err.kind(),
        ErrorKind::AssertionFailed { message, .. } if message.contains("TILE_K (48u)")
    ));

    // Value enum out-of-domain failure.
    let domain_err = Template::new(src)
        .define_type("Elem", WgslType::F16)
        .define_u32("SUBGROUP_SIZE", 128)
        .expand()
        .expect_err("SUBGROUP_SIZE=128 is outside enum(16, 32, 64)");
    assert!(matches!(
        domain_err.kind(),
        ErrorKind::ValueNotInDomain { name, actual, .. } if name == "SUBGROUP_SIZE" && actual == "128"
    ));

    // Range out-of-bounds failure.
    let range_err = Template::new(src)
        .define_type("Elem", WgslType::F16)
        .define_u32("TILE_K", 512)
        .expand()
        .expect_err("TILE_K=512 is outside 16..=256");
    assert!(matches!(
        range_err.kind(),
        ErrorKind::ValueOutOfRange { name, actual, .. } if name == "TILE_K" && actual == "512"
    ));
}

#[test]
fn rejects_unreachable_branches_and_unsatisfied_include_contracts() {
    let dead_else = "\
/*! ---
name: dead_else
description: Dead else after exhaustive bool cases
params:
  - FLAG = bool := false
--- */
//!if FLAG
const X: u32 = 1u;
//!elif !FLAG
const X: u32 = 2u;
//!else
const X: u32 = 3u;
//!endif
";
    let err = validate_source("dead_else.tmpl.wgsl", dead_else, &KnownFragments::new())
        .expect_err("unreachable //!else must be rejected");
    assert!(matches!(err.kind(), ErrorKind::UnreachableBranch { .. }));

    let frag = "\
/*! ---
name: contract_frag
description: Fragment requiring storage buffer and helper fn
requires:
  - var in_buf: storage<read>
  - fn load_elem
--- */
fn helper(i: u32) -> f32 { return load_elem(i) + in_buf[i]; }
";
    let good_caller = "\
/*! ---
name: good_caller
description: Satisfies fragment requires contract
--- */
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
fn load_elem(i: u32) -> f32 { return in_buf[i]; }
//!include \"contract_frag\"
";
    let bad_caller = "\
/*! ---
name: bad_caller
description: Missing load_elem function required by fragment
--- */
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
//!include \"contract_frag\"
";
    let known = KnownFragments::parse([("include/contract_frag.tmpl.wgsl", frag)]).unwrap();
    validate_source("good_caller.tmpl.wgsl", good_caller, &known).expect("satisfied contract");
    let contract_err = validate_source("bad_caller.tmpl.wgsl", bad_caller, &known)
        .expect_err("unsatisfied contract must fail validation");
    assert!(matches!(
        contract_err.kind(),
        ErrorKind::UnsatisfiedIncludeContract { include, requirement }
            if include == "contract_frag" && requirement == "fn load_elem"
    ));
}

#[test]
fn embed_shader_dir_precompiles_msl_and_glsl_templates_with_typed_value_enums() {
    let root = TempDirGuard::new("multi_dialect_embed");
    let shaders_dir = root.0.join("shaders");
    let out_dir = root.0.join("out");
    fs::create_dir_all(&shaders_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let metal_src = "\
/*! ---
name: simd_gemm
description: Metal simdgroup GEMM template
types:
  - Scalar = enum(f16, bf16) := f16
params:
  - TILE_K = u32 enum(16, 32) := 32
overrides:
  - @id(0) ACCUM_F32 = bool := true
test-matrix:
  - { Scalar: f16, TILE_K: 32 }
  - { Scalar: bf16, TILE_K: 16 }
--- */
#include <metal_stdlib>
using namespace metal;
struct PushParams { uint m; uint n; uint k; uint pad; };
kernel void gemm_main(
    device const Scalar* a [[buffer(0)]],
    device Scalar* out [[buffer(1)]],
    constant PushParams& p [[buffer(2)]]
) {
    if (ACCUM_F32 && p.m > TILE_K) { out[0] = a[0]; }
}
";
    let glsl_src = "\
/*! ---
name: coop_gemm
description: GLSL 460 cooperative matrix GEMM template
types:
  - Elem = enum(f16, bf16) := f16
params:
  - TILE_M = u32 enum(16, 32) := 16
test-matrix:
  - { Elem: f16, TILE_M: 16 }
--- */
#version 460
#extension GL_KHR_cooperative_matrix : enable
layout(set = 0, binding = 0) readonly buffer InA { Elem a[]; } in_a;
layout(push_constant) uniform Push { uint m; uint n; } pc;
void main() { uint x = TILE_M + pc.m; }
";

    fs::write(shaders_dir.join("simd_gemm.tmpl.metal"), metal_src).unwrap();
    fs::write(shaders_dir.join("coop_gemm.tmpl.glsl"), glsl_src).unwrap();

    let lint = lint_shader_dir(&shaders_dir);
    assert!(lint.is_ok(), "lint errors: {:?}", lint.errors);
    assert_eq!(lint.checked, 2);

    // Default slim Lazy mode reflects all metadata without embedding expanded MSL/GLSL strings.
    let slim_path = embed_shader_dir_to(&shaders_dir, "multi_shaders_slim", &out_dir)
        .expect("embed_shader_dir_to (slim) must succeed for .tmpl.metal and .tmpl.glsl");
    let slim_generated = fs::read_to_string(&slim_path).unwrap();
    assert!(
        slim_generated.contains("pub enum TileK {"),
        "{slim_generated}"
    );
    assert!(
        slim_generated.contains("pub const PUSH_CONSTANT_BYTES: usize = 16;"),
        "{slim_generated}"
    );
    assert!(
        slim_generated
            .contains("pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];"),
        "{slim_generated}"
    );
    assert!(
        !slim_generated.contains("msl_source: ::core::option::Option::Some("),
        "slim mode must not embed MSL precompiled strings:\n{slim_generated}"
    );

    // Explicit Always mode embeds pre-expanded MSL and GLSL point sources inline.
    let generated_path = embed_shader_dir_to_with_config(
        &shaders_dir,
        "multi_shaders",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )
    .expect("embed_shader_dir_to_with_config(Always) must succeed for .tmpl.metal and .tmpl.glsl");
    let generated = fs::read_to_string(&generated_path).unwrap();

    // Verify typed value enum generation, overrides metadata, MSL/GLSL precompiled points,
    // and MSL push-constant reflection.
    assert!(generated.contains("pub enum TileK {"), "{generated}");
    assert!(generated.contains("V16 = 16u32,"), "{generated}");
    assert!(
        generated.contains("pub const OVERRIDES: &[::wgsl_tmpl::OverrideSpec]"),
        "{generated}"
    );
    assert!(
        generated.contains("msl_source: ::core::option::Option::Some("),
        "{generated}"
    );
    assert!(
        generated.contains("glsl_source: ::core::option::Option::Some("),
        "{generated}"
    );
    assert!(
        generated.contains("pub const PUSH_CONSTANT_BYTES: usize = 16;"),
        "{generated}"
    );
    assert!(
        generated.contains("pub const NAMED_BINDINGS: &[::wgsl_tmpl::NamedBindingSlot]"),
        "{generated}"
    );
    assert!(
        generated.contains("pub const fn assert_binding_count("),
        "{generated}"
    );
    assert!(
        generated.contains("pub const fn assert_struct_layout<T>("),
        "{generated}"
    );
}

#[test]
fn offline_prebake_emitters_and_include_dag_memoization() {
    let root = TempDirGuard::new("prebake");
    let out_dir = root.0.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    let spv_inputs = vec![
        SpirvPrebakeInput {
            name: "k1".to_owned(),
            entry_point: "main".to_owned(),
            source: "fn main() { /* comment A */ }\n".to_owned(),
            dialect: TargetDialect::Vulkan,
            workgroup_size: [64, 1, 1],
            push_constant_bytes: 16,
        },
        // Same normalized code with CRLF + different comment -> must deduplicate!
        SpirvPrebakeInput {
            name: "k1_dup".to_owned(),
            entry_point: "main".to_owned(),
            source: "// different comment\r\nfn main() { }\r\n".to_owned(),
            dialect: TargetDialect::Vulkan,
            workgroup_size: [64, 1, 1],
            push_constant_bytes: 16,
        },
    ];
    assert_eq!(
        source_fingerprint(&spv_inputs[0].source),
        source_fingerprint(&spv_inputs[1].source)
    );

    let report = prebake_spirv_module("spv_table", &spv_inputs, &out_dir, |_in| {
        Ok(vec![SPIRV_MAGIC_WORD, 0x0001_0600, 0, 1, 0])
    })
    .expect("prebake_spirv_module");
    assert_eq!(report.total_inputs, 2);
    assert_eq!(report.unique_modules, 1);
    let spv_rs = fs::read_to_string(&report.generated_rs).unwrap();
    assert!(spv_rs.contains("pub fn lookup_prebaked_spirv(fingerprint: u64)"));

    // Invalid SPIR-V magic must fail loudly.
    assert!(parse_spirv_words(root.0.as_path(), &[0, 1, 2, 3]).is_err());

    // Offline metallib prebake compiles on macOS hosts with the Metal toolchain installed and
    // gracefully falls back to MSL everywhere else.
    let msl_src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k() {}\n";
    let outcome = prebake_metallib_source("k", msl_src, MetallibCompileConfig::default(), &out_dir)
        .expect("prebake_metallib_source");
    match &outcome {
        MetallibPrebakeOutcome::Compiled {
            metallib_path,
            byte_len,
            ..
        } => {
            #[cfg(not(target_os = "macos"))]
            panic!(
                "only macOS hosts can compile a metallib offline: {} ({byte_len} bytes)",
                metallib_path.display()
            );
            #[cfg(target_os = "macos")]
            {
                assert!(*byte_len > 0);
                assert!(metallib_path.is_file());
            }
        }
        MetallibPrebakeOutcome::FallbackMsl {
            reason, msl_source, ..
        } => {
            assert_ne!(reason, "");
            assert_ne!(msl_source, "");
        }
    }

    let metallib_rs =
        emit_prebaked_metallib_module("metal_table", &[("k", "k", &outcome)], &out_dir)
            .expect("emit_prebaked_metallib_module");
    assert!(
        fs::read_to_string(&metallib_rs)
            .unwrap()
            .contains("PREBAKED_METALLIBS")
    );

    // Include DAG memoization (including frontmatter prose containing `/*`).
    let mut includes: BTreeMap<Cow<'static, str>, Cow<'static, str>> = BTreeMap::new();
    includes.insert(
        Cow::Borrowed("a"),
        Cow::Borrowed("/*! ---\nname: a\ndescription: ratio a /* b\n--- */\n//!include \"b\"\n"),
    );
    includes.insert(
        Cow::Borrowed("b"),
        Cow::Borrowed("/*! ---\nname: b\ndescription: b\n--- */\nfn leaf() {}\n"),
    );
    let edges = include_dag_edges(&includes);
    assert_eq!(
        edges.get("a").map(Vec::as_slice),
        Some(&["b".to_owned()][..])
    );
    assert_eq!(edges.get("b").map(Vec::as_slice), Some(&[][..]));
}
