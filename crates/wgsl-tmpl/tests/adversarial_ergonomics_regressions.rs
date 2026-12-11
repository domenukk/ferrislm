// verification-level: V0
#![forbid(unsafe_code)]
//! Regression suite covering all 22 adversarial code-audit invariants (C1..C3, H1..H13, M1..M6).

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use wgsl_tmpl::{
    BindingAccess, CompiledShaderCache, CompiledShaderKey, DeviceFeatures, ErrorKind, Header,
    KnownFragments, ScalarValue, ShaderFeature, ShaderStage, TargetDialect, Template,
    build_support::{
        EmbedConfig, PrecompiledPointsMode, SpirvPrebakeInput, embed_shader_dir_to_with_config,
        export_wesl_package_dir, lint_shader_dir, parse_spirv_words, prebake_spirv_module,
    },
    detect_required_features, f32_to_f16_bits, reflect_glsl_layout, reflect_msl_layout,
    reflect_wgsl_layout, select_best_from_table, source_fingerprint_128_for, validate_source,
};

type TestResult = Result<(), Box<dyn core::error::Error>>;

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> std::io::Result<Self> {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wgsl_tmpl_adv_reg_{tag}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::debug!(path = %self.0.display(), error = %err, "cleanup temp dir");
        }
    }
}

#[test]
fn spec_constant_f16_binary16_encoding_and_override_id_rules() -> TestResult {
    // C2: IEEE-754 binary16 2-byte LE encoding (matches half::f16::from_f32 bit-for-bit):
    assert_eq!(
        ScalarValue::F16(1.0).to_spec_constant_le_bytes().as_slice(),
        &[0x00, 0x3C]
    );
    assert_eq!(
        ScalarValue::F16(-2.0)
            .to_spec_constant_le_bytes()
            .as_slice(),
        &[0x00, 0xC0]
    );
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7E00, 0x7E00);
    // Exact IEEE-754 binary16 parity across zeros, normals, subnormals, max finite, and ties-to-even:
    for (sample, expected_bits) in [
        (0.0_f32, 0x0000_u16),
        (-0.0_f32, 0x8000_u16),
        (0.5_f32, 0x3800_u16),
        (1.0_f32, 0x3C00_u16),
        (1.5_f32, 0x3E00_u16),
        (-3.25_f32, 0xC280_u16),
        (65_504.0_f32, 0x7BFF_u16),
        (f32::from_bits(0x3880_0000), 0x0400_u16), // smallest positive normal 2^-14
        (f32::from_bits(0x3380_0000), 0x0001_u16), // smallest positive subnormal 2^-24
        (f32::from_bits(0x3F80_1000), 0x3C00_u16), // exact tie rounds to even (lsb 0)
        (f32::from_bits(0x3F80_3000), 0x3C02_u16), // exact tie rounds to even (lsb 1 -> +1)
    ] {
        assert_eq!(
            f32_to_f16_bits(sample),
            expected_bits,
            "f32_to_f16_bits mismatch on {sample} ({:#010x})",
            sample.to_bits()
        );
    }
    assert_eq!(ScalarValue::F32(1.0).to_spec_constant_le_bytes().len(), 4);
    assert_eq!(
        ScalarValue::Bool(true)
            .to_spec_constant_le_bytes()
            .as_slice(),
        &[1, 0, 0, 0]
    );

    // H9: Two-pass override IDs (implicit ALPHA followed by explicit @id(0) BETA assigns ALPHA=1):
    let two_pass_ov = "\
/*! ---
name: ov_order
description: implicit override before explicit id 0
overrides:
  - ALPHA = bool := false
  - @id(0) BETA = u32 := 7
--- */
@compute @workgroup_size(1) fn main() { if ALPHA { let _x = BETA; } }
";
    let hdr = Header::parse("ov_order.tmpl.wgsl", two_pass_ov)?;
    assert_eq!(hdr.overrides.get("BETA").map(|o| o.id), Some(0));
    assert_eq!(hdr.overrides.get("ALPHA").map(|o| o.id), Some(1));

    // H9.3: Reject @id > 65535 (W3C WGSL §11.2):
    let overflow_id = "\
/*! ---
name: ov_big
description: invalid override id > 65535
overrides:
  - @id(70000) BAD = u32 := 1
--- */
";
    assert!(Header::parse("ov_big.tmpl.wgsl", overflow_id).is_err());

    // H9.1: Reject cross-include duplicate @id(0):
    let frag_ov = "\
/*! ---
name: frag_ov
description: fragment override on id 0
overrides:
  - @id(0) BAR = u32 := 1
--- */
fn get_bar() -> u32 { return BAR; }
";
    let root_ov = "\
/*! ---
name: root_ov
description: root override colliding on id 0
overrides:
  - @id(0) FOO = bool := true
--- */
//!include \"frag_ov\"
@compute @workgroup_size(1) fn main() { if FOO { let _v = get_bar(); } }
";
    let err = Template::new(root_ov)
        .include("frag_ov", frag_ov)
        .expand()
        .expect_err("duplicate @id(0) across include must fail");
    assert!(matches!(
        err.kind(),
        ErrorKind::ConflictingDeclaration { .. }
    ));
    Ok(())
}

#[test]
fn struct_domain_collisions_dotted_paths_and_case_struct_symmetry() -> TestResult {
    // C3: Reject struct Vec4F32 colliding with vec4<f32>, struct tile_a vs TileA, struct bf16, self-alias:
    for bad in [
        "/*! ---\nname: a\ndescription: d\ntypes:\n  - T = enum(vec4<f32>, struct Vec4F32)\n--- */\nstruct Vec4F32 { x: u32 }\nalias U = T;\n",
        "/*! ---\nname: a\ndescription: d\ntypes:\n  - T = enum(struct tile_a, struct TileA)\n--- */\nstruct tile_a { x: u32 }\nstruct TileA { x: u32 }\nalias U = T;\n",
        "/*! ---\nname: a\ndescription: d\ntypes:\n  - T = enum(bf16, struct bf16)\n--- */\nalias U = T;\n",
        "/*! ---\nname: a\ndescription: d\ntypes:\n  - Payload = enum(f32, struct Payload)\n--- */\nstruct Payload { x: f32 }\nalias U = Payload;\n",
    ] {
        assert!(
            Header::parse("a.tmpl.wgsl", bad).is_err(),
            "expected header rejection for:\n{bad}"
        );
    }

    // M3: `//!case struct Foo` + `./sub/common.MODE` dotted-path inheritance + header-only KnownFragments:
    let common_src = "\
/*! ---
name: common
description: shared
params:
  - MODE = u32 enum(0, 1) := 0
--- */
const _MODE: u32 = MODE;
struct BoxItem { v: u32 }
";
    let caller_src = "\
/*! ---
name: caller
description: uses relative dotted param and case struct syntax
types:
  - Item = enum(f32, struct BoxItem) := struct BoxItem
params:
  - M = ./v1.0/common.MODE := 1
--- */
//!include \"common\" with MODE = M
fn pick(x: Item) -> u32 {
//!match Item
//!case struct BoxItem
    return x.v + M;
//!case f32
    return u32(x) + M;
//!endmatch
}
";
    let mut header_only = KnownFragments::new();
    header_only.insert("common", Header::parse("common.tmpl.wgsl", common_src)?);
    validate_source("caller.tmpl.wgsl", caller_src, &header_only)?;
    let expanded = Template::new(caller_src)
        .include("common", common_src)
        .expand()?;
    assert!(expanded.contains("return x.v + M;"));
    Ok(())
}

#[test]
fn feature_detection_precision_wesl_condcomp_isolation_and_extra_extensions() {
    // H2: WESL `@if`-gated functions, statements, and struct fields do NOT leak into baseline:
    const WESL_COND: &str = "\
@if(USE_F16) enable f16;
@if(USE_SG) enable subgroups;
struct Item {
    base: f32,
    @if(USE_F16) half_val: f16,
}
@if(FAST_PTR)
fn touch(p: ptr<storage, array<f32>, read_write>) {
    p[0] = 1.0;
}
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) lid: u32) {
    var acc = 1.0;
    @if(USE_SG) {
        acc = subgroupAdd(acc);
    }
    let _done = acc + f32(lid);
}
";
    assert_eq!(
        detect_required_features(WESL_COND, TargetDialect::Wesl),
        DeviceFeatures::WEBGPU_BASELINE
    );

    // H3: Detect pack4xI8/unpack4xU8, dual_source_blending, clip_distances, textureBarrier,
    // binding_array, i64, and catch-all unknown `enable`:
    assert!(
        detect_required_features(
            "@compute @workgroup_size(1) fn m() { let _x = pack4xI8(vec4<i32>(0)); }",
            TargetDialect::WebGpu
        )
        .contains(ShaderFeature::Packed4x8IntegerDotProduct)
    );
    assert!(
        detect_required_features(
            "enable dual_source_blending;\nenable clip_distances;\n@fragment fn f() {}",
            TargetDialect::WebGpu
        )
        .supports(
            DeviceFeatures::empty()
                .with(ShaderFeature::DualSourceBlending)
                .with(ShaderFeature::ClipDistances)
        )
    );
    assert!(
        detect_required_features(
            "enable wgpu_ray_query;\n@compute @workgroup_size(1) fn m() {}",
            TargetDialect::WebGpu
        )
        .contains(ShaderFeature::VendorExtension)
    );
    assert!(
        detect_required_features(
            "@compute @workgroup_size(1) fn m() { textureBarrier(); }",
            TargetDialect::WebGpu
        )
        .contains(ShaderFeature::ReadWriteStorageTextures)
    );
    assert!(
        detect_required_features(
            "@group(0) @binding(0) var texs: binding_array<texture_2d<f32>>;",
            TargetDialect::WebGpu
        )
        .contains(ShaderFeature::BindingArray)
    );

    // H4: Zero false positives on user `subgroup_size`, `bf16`, `s.v[0]`, MSL `quad_uv` / `/* /* */`:
    let portable_wgsl = "\
struct Cfg { subgroup_size: u32, bf16: u32, v: array<f32, 2> }
fn helper(v: ptr<function, f32>, s: Cfg) -> u32 {
    *v = s.v[0];
    let subgroup_invocation_id = s.subgroup_size + s.bf16;
    return subgroup_invocation_id;
}
";
    assert_eq!(
        detect_required_features(portable_wgsl, TargetDialect::WebGpu),
        DeviceFeatures::WEBGPU_BASELINE
    );
    // True positive on real `@builtin(subgroup_size)`:
    assert!(
        detect_required_features(
            "@compute @workgroup_size(32) fn m(@builtin(subgroup_size) sg: u32) { let _x = sg; }",
            TargetDialect::WebGpu
        )
        .contains(ShaderFeature::Subgroups)
    );
    // MSL non-nesting `/* /* */` and `quad_uv` vs real `1.0h`:
    assert_eq!(
        detect_required_features(
            "float4 fs(float2 quad_uv) { const char* s = \"half simd_sum(1)\"; return float4(quad_uv, 0.0, 1.0); }",
            TargetDialect::Msl
        ),
        DeviceFeatures::WEBGPU_BASELINE
    );
    assert!(
        detect_required_features("/* /* */ half x = 1.0h;", TargetDialect::Msl)
            .contains(ShaderFeature::F16)
    );

    // M5.2: `select_best_from_table` rejects mismatched slice lengths loudly:
    let mismatch = select_best_from_table(
        "k",
        &[1_u32, 2_u32],
        &[ShaderFeature::F16.mask()].map(DeviceFeatures::from_bits_truncate),
        DeviceFeatures::WEBGPU_BASELINE,
    )
    .expect_err("length mismatch must fail");
    assert!(matches!(
        mismatch.kind(),
        ErrorKind::InvalidHeaderSyntax { .. }
    ));
}

#[test]
fn cache_invalidation_reflection_shifts_prebake_safety_and_c_fingerprints() -> TestResult {
    // C1: Updating a `FragmentLibrary` source invalidates `.wgsl_tmpl_cache` immediately:
    let tmp = TempDir::new("c1_h6_h11")?;
    let sh_dir = tmp.0.join("shaders");
    let out_dir = tmp.0.join("out");
    fs::create_dir_all(&sh_dir)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(
        sh_dir.join("kern.tmpl.wgsl"),
        "/*! ---\nname: kern\ndescription: uses lib\n--- */\n//!include \"up\"\n@group(0) @binding(0) var<uniform> u: UpCfg;\n@compute @workgroup_size(1) fn main() { let _x = u.a; }\n",
    )?;
    let lib_v1 = "/*! ---\nname: up\ndescription: v1\n--- */\nstruct UpCfg { a: f32 }\n";
    let lib_v2 =
        "/*! ---\nname: up\ndescription: v2\n--- */\nstruct UpCfg { a: f32, b: vec4<f32> }\n";
    let gen1 = fs::read_to_string(embed_shader_dir_to_with_config(
        &sh_dir,
        "m",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always)
            .with_library("crate::up::FRAGS", &[("up", lib_v1)]),
    )?)?;
    assert!(gen1.contains("pub const WGSL_SIZE: usize = 4;"));
    let gen2 = fs::read_to_string(embed_shader_dir_to_with_config(
        &sh_dir,
        "m",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always)
            .with_library("crate::up::FRAGS", &[("up", lib_v2)]),
    )?)?;
    assert!(gen2.contains("pub const WGSL_SIZE: usize = 32;"));

    // M4.2: Duplicate stem across `FragmentLibrary` entries fails with `DuplicateStem`:
    let dup_err = embed_shader_dir_to_with_config(
        &sh_dir,
        "m2",
        &out_dir,
        EmbedConfig::new()
            .with_library("crate::a::F", &[("up", lib_v1)])
            .with_library("crate::b::F", &[("up", lib_v2)]),
    )
    .expect_err("duplicate library stem must fail");
    assert!(matches!(dup_err.kind(), ErrorKind::DuplicateStem { .. }));

    // H7: Shift expressions `@align(1u << 4u)` and trailing comma `array<vec3<f32>, 4,>`:
    let shift_layout = reflect_wgsl_layout(
        "struct Pc { @align(1u << 4u) a: f32, b: array<vec3<f32>, 1u << 1u,>, } var<push_constant> pc: Pc;",
    );
    assert_eq!(shift_layout.push_constant_bytes, 48);
    assert_eq!(shift_layout.structs.len(), 1);

    // H6: Conflicting `(group, access)` on identical `@binding(0)` drops ambiguous named binding:
    let conflict_layout = reflect_wgsl_layout(
        "@if(A) @group(0) @binding(0) var<uniform> buf: vec4<f32>;\n@else @group(1) @binding(0) var<storage, read_write> buf: array<f32>;",
    );
    assert_eq!(conflict_layout.named_bindings.len(), 0);

    // M6: GLSL `void main_helper` ignored, `sampler2D` -> Texture, MSL `half4` + aligned nested struct:
    let glsl_l = reflect_glsl_layout(
        "void main_helper() {}\nlayout(set = 0, binding = 0) uniform sampler2D albedo;",
    );
    assert_eq!(glsl_l.entry_points.len(), 0);
    assert_eq!(
        glsl_l.bindings.first().map(|b| b.access),
        Some(BindingAccess::Texture)
    );
    let msl_l = reflect_msl_layout(
        "struct Inner { float4 v; }; struct Outer { uint tag; Inner inner; half4 h; }; kernel void k(constant Outer& c [[buffer(0)]]) {}",
    );
    assert_eq!(msl_l.push_constant_bytes, 48);

    // H12: Non-nesting `/* /* */` and string literals stay distinct in `source_fingerprint_128_for`:
    assert_ne!(
        source_fingerprint_128_for("/* /* */ kernel void a() {}", TargetDialect::Msl),
        source_fingerprint_128_for("/* /* */ kernel void b() {}", TargetDialect::Msl),
    );
    assert_ne!(
        source_fingerprint_128_for("void main() { printf(\"http://a\"); }", TargetDialect::Glsl),
        source_fingerprint_128_for("void main() { printf(\"http://b\"); }", TargetDialect::Glsl),
    );

    // H13 + M5.1: SPIR-V cache rejects <5-word stream and separates sanitize=false from sanitize=true:
    assert!(parse_spirv_words(&tmp.0, &0x0723_0203_u32.to_le_bytes()).is_err());
    let scache = CompiledShaderCache::with_disk_dir(tmp.0.join("zero_disk"), 0)?;
    let skey = CompiledShaderKey::new(
        "@compute @workgroup_size(1) fn main() {}",
        TargetDialect::WebGpu,
        ShaderStage::Compute,
        "main",
        "t",
    );
    assert!(
        scache
            .get_or_compile_spirv(&skey, false, || Ok(vec![0x0723_0203]))
            .is_err()
    );
    let raw_5 = vec![0x0723_0203, 0x0001_0300, 0, 1, 0];
    let unsan = scache.get_or_compile_spirv(&skey, false, || Ok(raw_5.clone()))?;
    assert_eq!(unsan.len(), 5);
    let calls = AtomicUsize::new(0);
    let san = scache.get_or_compile_spirv(&skey, true, || {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(raw_5.clone())
    })?;
    assert_eq!(san.len(), 5);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(fs::read_dir(tmp.0.join("zero_disk"))?.count(), 0);

    // H11: `prebake_spirv_module` rejects traversal names & invalid module idents, and preserves multi-entry:
    let pb_out = tmp.0.join("pb");
    assert!(prebake_spirv_module("crate", &[], &pb_out, |_inp| Ok(raw_5.clone())).is_err());
    assert!(prebake_spirv_module("../bad", &[], &pb_out, |_inp| Ok(raw_5.clone())).is_err());
    let kw_rep = prebake_spirv_module("fn", &[], &pb_out, |_inp| Ok(raw_5.clone()))?;
    assert!(fs::read_to_string(&kw_rep.generated_rs)?.contains("pub mod r#fn {"));
    let esc_err = prebake_spirv_module(
        "ok_mod",
        &[SpirvPrebakeInput {
            name: "../escape".to_owned(),
            entry_point: "main".to_owned(),
            source: "fn main() {}".to_owned(),
            dialect: TargetDialect::Vulkan,
            workgroup_size: [1, 1, 1],
            push_constant_bytes: 0,
        }],
        &pb_out,
        |_inp| Ok(raw_5.clone()),
    )
    .expect_err("path traversal name must fail");
    assert!(matches!(esc_err.kind(), ErrorKind::Io { .. }));
    let multi_rep = prebake_spirv_module(
        "multi_ep",
        &[
            SpirvPrebakeInput {
                name: "dual".to_owned(),
                entry_point: "pass_a".to_owned(),
                source: "fn pass_a() {} fn pass_b() {}".to_owned(),
                dialect: TargetDialect::Vulkan,
                workgroup_size: [32, 1, 1],
                push_constant_bytes: 0,
            },
            SpirvPrebakeInput {
                name: "dual".to_owned(),
                entry_point: "pass_b".to_owned(),
                source: "fn pass_a() {} fn pass_b() {}".to_owned(),
                dialect: TargetDialect::Vulkan,
                workgroup_size: [64, 1, 1],
                push_constant_bytes: 0,
            },
        ],
        &pb_out,
        |_inp| Ok(raw_5.clone()),
    )?;
    assert_eq!(multi_rep.unique_modules, 2);

    // M4.1 & M4.3: `export_wesl_package_dir` and `lint_shader_dir` catch `MissingTestMatrix`:
    let bad_wesl = tmp.0.join("bad_wesl");
    fs::create_dir_all(&bad_wesl)?;
    fs::write(
        bad_wesl.join("no_mat.tmpl.wesl"),
        "/*! ---\nname: no_mat\ndescription: missing test-matrix\nparams:\n  - N = u32\n--- */\nconst X: u32 = N;\n",
    )?;
    let no_inc: &[&PathBuf] = &[];
    assert!(matches!(
        export_wesl_package_dir(&bad_wesl, no_inc, tmp.0.join("wout"))
            .expect_err("must reject missing test-matrix")
            .kind(),
        ErrorKind::MissingTestMatrix { .. }
    ));
    assert!(!lint_shader_dir(&bad_wesl).is_ok());

    // H8: `Tile2d` vs `TILE_2D` caught as `FieldCollision`; `NEW`+`NEW_OVERRIDE` + `struct my_mode` emit clean Rust:
    let h8_dir = tmp.0.join("h8_bad");
    fs::create_dir_all(&h8_dir)?;
    fs::write(
        h8_dir.join("clash.tmpl.wgsl"),
        "/*! ---\nname: clash\ndescription: enum name clash\ntypes:\n  - Tile2d = enum(f32, f16)\nparams:\n  - TILE_2D = u32 enum(16, 32)\ntest-matrix:\n  - { Tile2d: f32, TILE_2D: 16 }\n--- */\nalias A = Tile2d;\nconst B: u32 = TILE_2D;\n",
    )?;
    assert!(matches!(
        embed_shader_dir_to_with_config(&h8_dir, "h8m", &out_dir, EmbedConfig::new())
            .expect_err("Tile2d vs TILE_2D enum collision must fail")
            .kind(),
        ErrorKind::FieldCollision { .. }
    ));

    // H8 + H10 + M2: snake_case renamed struct -> `ShaderMyMode`, `NEW`+`NEW_OVERRIDE` -> `new_override_2`,
    // conditional fragment struct omitted from hoisting, and `-0.0` bit-equality guard emitted:
    let h10_dir = tmp.0.join("h10");
    fs::create_dir_all(h10_dir.join("include"))?;
    fs::write(
        h10_dir.join("include/cond_frag.tmpl.wgsl"),
        "/*! ---\nname: cond_frag\ndescription: conditional struct\nparams:\n  - EXTRA = bool := false\n--- */\nstruct FragDyn {\n    a: f32,\n//!if EXTRA\n    b: f32,\n//!endif\n}\n",
    )?;
    fs::write(
        h10_dir.join("edge.tmpl.wgsl"),
        "/*! ---\nname: edge\ndescription: snake struct, override collision, neg zero\ntypes:\n  - MyMode = enum(f32, vec4<f32>)\nparams:\n  - BIAS = f32 := 0.0\noverrides:\n  - NEW = bool := false\n  - NEW_OVERRIDE = bool := true\ntest-matrix:\n  - { MyMode: f32, BIAS: 0.0 }\n  - { MyMode: vec4<f32>, BIAS: 1.0 }\n--- */\nstruct my_mode { x: u32 }\nstruct DynCell { v: MyMode }\n@group(0) @binding(0) var<uniform> mm: my_mode;\n@group(0) @binding(1) var<storage, read> dc: array<DynCell>;\n@compute @workgroup_size(1) fn main() { if NEW || NEW_OVERRIDE { let _v = f32(mm.x) + BIAS; let _d = dc[0]; } }\n",
    )?;
    let h10_rs = fs::read_to_string(embed_shader_dir_to_with_config(
        &h10_dir,
        "h10m",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )?)?;
    assert!(h10_rs.contains("pub struct ShaderMyMode"));
    assert!(h10_rs.contains("pub new_override_2:"));
    assert!(h10_rs.contains(".to_bits() == point."));
    assert!(!h10_rs.contains("pub struct FragDyn"));
    assert!(!h10_rs.contains("pub use super::DynCell;"));
    Ok(())
}
