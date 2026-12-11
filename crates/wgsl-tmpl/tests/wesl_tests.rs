// verification-level: V0
//! End-to-end integration, build-time codegen, real-world UI/material parity, and
//! exhaustive structured grammar tests for WESL (`.tmpl.wesl` and `TargetDialect::Wesl`).

use std::{
    error::Error as StdError,
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

use wgsl_tmpl::{
    BindingAccess, BindingSlot, ErrorKind, KnownFragments, PLAIN_WESL_EXTENSION, ShaderStage,
    SourceLanguage, SourceName, TMPL_WESL_EXTENSION, TargetDialect, Template, WgslType,
    build_support::{
        EmbedConfig, PrecompiledPointsMode, embed_shader_dir_to_with_config, lint_shader_dir,
    },
    classify_source_name, include_stem, normalize_include_key, reflect_wgsl_layout,
    source_language, validate_source,
};

type TestResult = Result<(), Box<dyn StdError>>;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(tag: &str) -> io::Result<Self> {
        let dir = std::env::temp_dir().join(format!(
            "wgsl_tmpl_wesl_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::warn!(
                path = %self.0.display(),
                error = %err,
                "wgsl-tmpl test cleanup failed"
            );
        }
    }
}

#[test]
fn wesl_file_extensions_and_reserved_keywords_are_enforced() {
    assert_eq!(source_language("hud.tmpl.wesl"), Some(SourceLanguage::Wesl));
    assert_eq!(
        SourceLanguage::Wesl.template_extension(),
        TMPL_WESL_EXTENSION
    );
    assert_eq!(SourceLanguage::Wesl.default_dialect(), TargetDialect::Wesl);
    assert_eq!(
        classify_source_name("segment_display.tmpl.wesl"),
        SourceName::Template("segment_display")
    );
    assert_eq!(
        classify_source_name(&format!("segment_display{PLAIN_WESL_EXTENSION}")),
        SourceName::NotATemplate
    );
    assert_eq!(
        normalize_include_key("./include/fog_math.tmpl.wesl"),
        "include/fog_math"
    );
    assert_eq!(include_stem("./include/fog_math.tmpl.wesl"), "fog_math");

    let bare_res = validate_source("segment_display.wesl", "", &KnownFragments::new());
    assert!(matches!(
        bare_res.as_ref().map_err(wgsl_tmpl::Error::kind),
        Err(ErrorKind::NotATemplate)
    ));

    let inc_bare = "\
/*! ---
name: root
description: includes bare wesl
--- */
//!include \"./include/helper.wesl\"
";
    let inc_res = validate_source("root.tmpl.wesl", inc_bare, &KnownFragments::new());
    assert!(matches!(
        inc_res.as_ref().map_err(wgsl_tmpl::Error::kind),
        Err(ErrorKind::NotATemplate)
    ));

    for kw in [
        "IMPORT", "PACKAGE", "AS", "META", "PUBLIC", "PRIVATE", "SELF", "SUPER",
    ] {
        let src = format!(
            "/*! ---\nname: r\ndescription: reserved\nparams:\n  - {kw} = u32 := 1\n--- */\nconst X: u32 = {kw};\n"
        );
        let res = validate_source("r.tmpl.wesl", &src, &KnownFragments::new());
        assert!(
            matches!(
                res.as_ref().map_err(wgsl_tmpl::Error::kind),
                Err(ErrorKind::ReservedName { .. })
            ),
            "expected ReservedName for {kw}, got {res:?}"
        );
    }
}

#[test]
fn fragment_imports_and_directives_hoist_into_strict_wesl_translation_unit_order() -> TestResult {
    const FRAG_A: &str = "\
/*! ---
name: frag_a
description: First helper fragment contributing imports and f16
types:
  - Scalar = enum(f32, f16)
--- */
import bevy_pbr::forward_io::VertexOutput;
import package::shared::{tonemap, dither as apply_dither};

fn eval_a(x: Scalar) -> Scalar {
    return x * Scalar(0.5);
}
";

    const FRAG_B: &str = "\
/*! ---
name: frag_b
description: Second helper fragment contributing duplicate + conditional imports
params:
  - GAIN = f32 := 2.0
--- */
import bevy_pbr::forward_io::VertexOutput;
@if(ATMOSPHERIC_FOG)
import bevy_pbr::fog::apply_fog;
@else
import package::fallback::apply_fog;
diagnostic(off, derivative_uniformity);

fn eval_b(x: f32) -> f32 {
    return x * GAIN;
}
";

    const ROOT: &str = "\
/*! ---
name: wet_road
description: Wet road PBR material specialized with wgsl-tmpl and linked via WESL
webgpu-push-slot: @group(2) @binding(7)
types:
  - Scalar = enum(f32, f16)
params:
  - RIPPLE_OCTAVES = u32(1..=8) := 4
  - PUDDLE_MASK = bool := true
test-matrix:
  - { Scalar: f16, RIPPLE_OCTAVES: 4, PUDDLE_MASK: true }
--- */
import bevy_pbr::mesh_view_bindings::view;

struct PushConstants {
    time_sec: f32,
    rain_intensity: f32,
}
var<push_constant> pc: PushConstants;

//!include \"frag_a\" with Scalar = Scalar
//!include \"frag_b\" with GAIN = 3.0

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    var acc: Scalar = eval_a(Scalar(pc.rain_intensity));
    //!if PUDDLE_MASK
    let octaves: u32 = RIPPLE_OCTAVES;
    //!else
    let octaves: u32 = 1u;
    //!endif
    @if(ATMOSPHERIC_FOG) {
        return apply_fog(vec4<f32>(f32(acc) + eval_b(f32(octaves))));
    }
    return vec4<f32>(f32(acc) + eval_b(f32(octaves)));
}
";

    let known = KnownFragments::parse([
        ("include/frag_a.tmpl.wesl", FRAG_A),
        ("include/frag_b.tmpl.wesl", FRAG_B),
    ])?;
    validate_source("wet_road.tmpl.wesl", ROOT, &known)?;

    let expanded = Template::new(ROOT)
        .include("frag_a", FRAG_A)
        .include("frag_b", FRAG_B)
        .define_type("Scalar", WgslType::F16)
        .define_u32("RIPPLE_OCTAVES", 4)
        .define_bool("PUDDLE_MASK", true)
        .expand_for(TargetDialect::Wesl)?;

    assert!(expanded.has_push_constants);
    let text = expanded.as_str();

    let last_import_pos = text.rfind("import ").ok_or("missing imports")?;
    let first_enable_pos = text.find("enable f16;").ok_or("missing enable f16;")?;
    let diag_pos = text
        .find("diagnostic(off, derivative_uniformity);")
        .ok_or("missing diagnostic")?;
    let first_alias_pos = text
        .find("alias Scalar = f16;")
        .ok_or("missing alias Scalar")?;
    let uniform_push_pos = text
        .find("@group(2) @binding(7) var<uniform> pc: PushConstants;")
        .ok_or("missing custom uniform push slot")?;

    assert!(
        last_import_pos < first_enable_pos,
        "all WESL imports must precede global directives:\n{text}"
    );
    assert!(
        first_enable_pos < first_alias_pos && diag_pos < first_alias_pos,
        "all global directives must precede declarations:\n{text}"
    );
    assert!(first_alias_pos < uniform_push_pos, "{text}");

    assert_eq!(
        text.matches("import bevy_pbr::forward_io::VertexOutput;")
            .count(),
        1,
        "duplicate unattributed import must be emitted once:\n{text}"
    );

    let reflected = reflect_wgsl_layout(text);
    assert_eq!(
        reflected.wesl_imports,
        vec![
            "bevy_pbr::mesh_view_bindings::view",
            "bevy_pbr::forward_io::VertexOutput",
            "package::shared::tonemap",
            "package::shared::dither",
            "bevy_pbr::fog::apply_fog",
            "package::fallback::apply_fog",
        ]
    );
    assert_eq!(reflected.entry_points, vec!["fragment"]);
    assert_eq!(
        reflected.entry_point_stages,
        vec![("fragment".to_owned(), ShaderStage::Fragment)]
    );
    assert_eq!(
        reflected.bindings,
        vec![BindingSlot {
            group: 2,
            binding: 7,
            access: BindingAccess::Uniform,
        }]
    );
    Ok(())
}

#[test]
fn multi_stage_ui_wesl_shader_reflects_vertex_fragment_public_structs_and_skips_conditional_structs()
-> TestResult {
    const SEGMENT_DISPLAY: &str = "\
/*! ---
name: segment_display
description: VFD 7-segment display UI material shader in WESL
params:
  - MAX_DIGITS = u32 enum(4, 8) := 8
  - GLOW_PASS = bool := true
test-matrix:
  - { MAX_DIGITS: 8, GLOW_PASS: true }
  - { MAX_DIGITS: 4, GLOW_PASS: false }
--- */
import bevy_ui::ui_vertex_output::UiVertexOutput;

public struct SegmentDisplayUniform {
    lit_color: vec4<f32>,
    dim_color: vec4<f32>,
    packed_masks: array<u32, MAX_DIGITS>,
}

struct ConditionalDebugData {
    @if(EXTRA_DEBUG_METRICS)
    debug_counter: u32,
    @invariant
    clip_pos: vec4<f32>,
}

struct InvariantVertexOut {
    @builtin(position) @invariant
    clip_position: vec4<f32>,
    @location(0)
    uv: vec2<f32>,
}

@group(1) @binding(0)
var<uniform> material: SegmentDisplayUniform;

@vertex
fn vertex_main(@location(0) pos: vec2<f32>) -> InvariantVertexOut {
    var out: InvariantVertexOut;
    out.clip_position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = pos;
    return out;
}

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    //!if GLOW_PASS
    return material.lit_color;
    //!else
    return material.dim_color;
    //!endif
}
";

    let guard = TempDirGuard::create("codegen_e2e")?;
    let shaders_dir = guard.path().join("shaders");
    let out_dir = guard.path().join("out");
    fs::create_dir_all(&shaders_dir)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(
        shaders_dir.join("segment_display.tmpl.wesl"),
        SEGMENT_DISPLAY,
    )?;

    let report = lint_shader_dir(&shaders_dir);
    assert_eq!(report.errors, Vec::new());
    assert_eq!(report.checked, 1);

    let always_rs = embed_shader_dir_to_with_config(
        &shaders_dir,
        "wesl_always",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )?;
    let lazy_rs = embed_shader_dir_to_with_config(
        &shaders_dir,
        "wesl_lazy",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy),
    )?;
    let test_only_rs = embed_shader_dir_to_with_config(
        &shaders_dir,
        "wesl_test_only",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly),
    )?;
    assert!(lazy_rs.is_file());
    assert!(test_only_rs.is_file());

    let generated_always_text = fs::read_to_string(&always_rs)?;
    assert!(
        generated_always_text.contains("pub struct SegmentDisplayUniform"),
        "public struct must be reflected:\n{generated_always_text}"
    );
    assert!(
        generated_always_text.contains("pub struct InvariantVertexOut"),
        "@invariant parameterless member attribute must be reflected:\n{generated_always_text}"
    );
    assert!(
        !generated_always_text.contains("pub struct ConditionalDebugData"),
        "structs with WESL @if/@elif/@else conditional members must NOT emit fixed-size #[repr(C)] mirrors:\n{generated_always_text}"
    );

    let probe_dir = guard.path().join("probe");
    let probe_src = probe_dir.join("src");
    let probe_target = guard.path().join("target");
    fs::create_dir_all(&probe_src)?;
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let out_dir_lit = out_dir.to_string_lossy().into_owned();
    fs::write(
        probe_dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"wesl_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nwgsl-tmpl = {{ path = {manifest_dir:?} }}\n",
        ),
    )?;
    fs::write(
        probe_dir.join("build.rs"),
        format!(
            "fn main() {{\n    let out = std::path::PathBuf::from(std::env::var_os(\"OUT_DIR\").unwrap_or_else(|| panic!(\"OUT_DIR\")));\n    let src = std::path::Path::new({out_dir_lit:?});\n    for f in [\"wesl_always.rs\", \"wesl_lazy.rs\", \"wesl_test_only.rs\"] {{\n        std::fs::copy(src.join(f), out.join(f)).unwrap_or_else(|e| panic!(\"{{e}}\"));\n    }}\n}}\n"
        ),
    )?;
    fs::write(
        probe_src.join("lib.rs"),
        r#"#![deny(warnings, missing_docs)]
//! Generated WESL probe crate verifying Always, Lazy, and TestOnly modes plus rustdoc.

include!(concat!(env!("OUT_DIR"), "/wesl_always.rs"));
include!(concat!(env!("OUT_DIR"), "/wesl_lazy.rs"));
include!(concat!(env!("OUT_DIR"), "/wesl_test_only.rs"));

/// Runs runtime checks under non-test compilation (`TestOnly` has empty `PRECOMPILED_POINTS`).
pub fn verify_non_test() -> Result<(), wgsl_tmpl::Error> {
    use wgsl_tmpl::{ShaderStage, TargetDialect};
    assert_eq!(wesl_always::segment_display::WESL_IMPORTS, &["bevy_ui::ui_vertex_output::UiVertexOutput"]);
    assert_eq!(wesl_always::segment_display::ENTRY_POINTS, &["vertex_main", "fragment"]);
    assert_eq!(wesl_always::segment_display::EntryPoint::VertexMain.as_str(), "vertex_main");
    assert_eq!(wesl_always::segment_display::EntryPoint::VertexMain.stage(), ShaderStage::Vertex);
    assert_eq!(wesl_always::segment_display::EntryPoint::Fragment.as_str(), "fragment");
    assert_eq!(wesl_always::segment_display::EntryPoint::Fragment.stage(), ShaderStage::Fragment);
    assert_eq!(wesl_always::segment_display::bindings::MATERIAL, 0);

    let pt0 = wesl_always::segment_display::TEST_MATRIX[0];
    let borrowed = pt0.expand_for(TargetDialect::Wesl)?;
    assert!(matches!(borrowed.source, std::borrow::Cow::Borrowed(_)));
    assert!(wesl_test_only::segment_display::PRECOMPILED_POINTS.is_empty());

    let lazy_expanded = wesl_lazy::segment_display::TEST_MATRIX[0].expand()?;
    assert_eq!(borrowed.as_str(), lazy_expanded);
    assert_eq!(
        wesl_always::segment_display::render_test_point(0)?,
        wesl_lazy::segment_display::render_test_point(0)?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use wgsl_tmpl::TargetDialect;

    #[test]
    fn test_only_embeds_borrowed_wesl_under_cfg_test() {
        assert_eq!(super::wesl_test_only::segment_display::PRECOMPILED_POINTS.len(), 2);
        let pt0 = super::wesl_test_only::segment_display::TEST_MATRIX[0];
        let borrowed = pt0.expand_for(TargetDialect::Wesl).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(borrowed.source, std::borrow::Cow::Borrowed(_)));
    }
}
"#,
    )?;
    fs::write(
        probe_src.join("main.rs"),
        "fn main() { wesl_probe::verify_non_test().unwrap_or_else(|e| panic!(\"{e}\")); }\n",
    )?;

    verify_probe_crate(&probe_dir, &probe_target)
}

fn verify_probe_crate(probe_dir: &Path, probe_target: &Path) -> TestResult {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());

    let run_out = Command::new(&cargo)
        .current_dir(probe_dir)
        .args(["run", "--offline", "-j", "2"])
        .env("CARGO_TARGET_DIR", probe_target)
        .output()?;
    assert!(
        run_out.status.success(),
        "cargo run failed:\n{}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let test_out = Command::new(&cargo)
        .current_dir(probe_dir)
        .args([
            "test",
            "--lib",
            "--offline",
            "-j",
            "2",
            "--",
            "--test-threads=2",
        ])
        .env("CARGO_TARGET_DIR", probe_target)
        .output()?;
    assert!(
        test_out.status.success(),
        "cargo test --lib failed:\n{}",
        String::from_utf8_lossy(&test_out.stderr)
    );

    let doc_out = Command::new(&cargo)
        .current_dir(probe_dir)
        .args(["doc", "--no-deps", "--offline", "-j", "2"])
        .env("CARGO_TARGET_DIR", probe_target)
        .env("RUSTDOCFLAGS", "-D warnings")
        .output()?;
    assert!(
        doc_out.status.success(),
        "cargo doc -D warnings failed:\n{}",
        String::from_utf8_lossy(&doc_out.stderr)
    );
    Ok(())
}

#[test]
fn structured_grammar_sweep_preserves_wesl_ordering_and_never_panics() -> TestResult {
    const ORIGINS: &[&str] = &["package::", "super::", "super::super::", "bevy_pbr::"];
    const TREES: &[&str] = &[
        "math::lerp",
        "math::lerp as fast_lerp",
        "io::{VertexOut, FragOut as Out,}",
        "deep::{a::x, b::{y, z as w}}",
    ];
    const ATTRS: &[&str] = &["", "@if(FEAT_A)\n", "@if(!FEAT_A && (FEAT_B || true))\n"];
    const DIRECTIVES: &[&str] = &[
        "",
        "enable f16;\n",
        "diagnostic(off, derivative_uniformity);\n",
    ];

    for (i, origin) in ORIGINS.iter().enumerate() {
        for (j, tree) in TREES.iter().enumerate() {
            for attr in ATTRS {
                for dir in DIRECTIVES {
                    let frag = format!(
                        "/*! ---\nname: f\ndescription: frag\nparams:\n  - K = u32 := 2\n--- */\n/* block /* nested */ comment */\n{attr}import {origin}{tree};\n{dir}fn helper() -> u32 {{ return K; }}\n"
                    );
                    let n_val = i.saturating_add(j).saturating_add(1);
                    let root = format!(
                        "/*! ---\nname: r\ndescription: root\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - N = u32 := {n_val}\ntest-matrix:\n  - {{ Scalar: f16, N: {n_val} }}\n--- */\nimport root_pkg::core::item;\nstruct S {{ x: Scalar }}\n//!include \"f\" with K = N\n@compute @workgroup_size(64)\nfn main() {{ let _v = helper() + N; }}\n"
                    );
                    let known = KnownFragments::parse([("include/f.tmpl.wesl", frag.as_str())])?;
                    validate_source("r.tmpl.wesl", &root, &known)?;
                    let out = Template::new(root)
                        .include("f", frag)
                        .define_type("Scalar", WgslType::F16)
                        .define_u32("N", u32::try_from(n_val).unwrap_or(1))
                        .expand_for(TargetDialect::Wesl)?;
                    let s = out.as_str();
                    let last_imp = s.rfind("import ").ok_or("missing import")?;
                    let first_en = s.find("enable ").ok_or("missing enable")?;
                    let first_decl = s.find("alias Scalar").ok_or("missing alias")?;
                    assert!(
                        last_imp < first_en && first_en < first_decl,
                        "TranslationUnit ordering violated:\n{s}"
                    );
                    let reflected = reflect_wgsl_layout(s);
                    assert_ne!(reflected.wesl_imports, Vec::<String>::new());
                    assert_eq!(
                        reflected.entry_point_stages,
                        vec![("main".to_owned(), ShaderStage::Compute)]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn adversarial_reflection_lowering_and_memoization_regressions() -> TestResult {
    const PUB_PUSH: &str = "\
/*! ---
name: pub_push
description: public push_constant lowering
--- */
public struct MyPush {
    gain: f32,
}
public var<push_constant> pc: MyPush;
@compute @workgroup_size(1)
fn main() { let _g = pc.gain; }
";
    const COLLISION_SHADER: &str = "\
/*! ---
name: clash
description: push slot collision inside @if compound block
--- */
/* line 5
   line 6
   line 7 */
struct Push { x: f32 }
var<push_constant> pc: Push;
@if(EXTRA_UNIFORM) {
    @group(1) @binding(0) var<uniform> clash: Push;
}
@compute @workgroup_size(1)
fn main() {}
";
    const DYN_ROOT: &str = "\
/*! ---
name: dyn_root
description: dynamic include root
--- */
//!include \"dyn_frag\"
@compute @workgroup_size(1)
fn main() { let _x = f(); }
";

    // 1. `public var<push_constant>` preserves `public` when lowered to `@group(G) @binding(B) public var<uniform>`.
    let lowered = Template::new(PUB_PUSH).expand_for(TargetDialect::Wesl)?;
    assert!(
        lowered
            .as_str()
            .contains("@group(1) @binding(0) public var<uniform> pc: MyPush;"),
        "expected preserved `public` visibility on lowered push_constant:\n{}",
        lowered.as_str()
    );

    // 2. Exact 1-based line number on `PushConstantSlotCollision` after multi-line comments
    //    AND inside compound `@if(FLAG) { @group(1) @binding(0) ... }` blocks.
    let clash_err = validate_source("clash.tmpl.wesl", COLLISION_SHADER, &KnownFragments::new())
        .err()
        .ok_or("expected PushConstantSlotCollision")?;
    assert_eq!(
        clash_err.kind(),
        &ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0,
        }
    );
    assert_eq!(clash_err.line(), 11);

    // 3. Runtime `Cow::Owned` `Template::include` memoization isolates distinct fragment
    //    frontmatter/directives even when two `Template` instances use identical fragment keys
    //    and identical byte lengths.
    let frag_v1 = String::from(
        "/*! ---\nname: dyn_frag\ndescription: v1\nparams:\n  - P = u32 := 10\n--- */\nfn f() -> u32 { return P; }\n",
    );
    let frag_v2 = String::from(
        "/*! ---\nname: dyn_frag\ndescription: v2\nparams:\n  - P = u32 := 99\n--- */\nfn f() -> u32 { return P; }\n",
    );
    assert_eq!(frag_v1.len(), frag_v2.len());
    let out1 = Template::new(DYN_ROOT)
        .include("dyn_frag", frag_v1)
        .expand_for(TargetDialect::Wesl)?;
    let out2 = Template::new(DYN_ROOT)
        .include("dyn_frag", frag_v2)
        .expand_for(TargetDialect::Wesl)?;
    assert!(out1.as_str().contains("const P: u32 = 10u;"), "{out1:?}");
    assert!(out2.as_str().contains("const P: u32 = 99u;"), "{out2:?}");

    // 4. End-to-end generated Rust probe checking:
    //    - `HalfPair { v: vec2h }` (`#[repr(C, align(4))]`, size 4, align 4)
    //    - `GenericVec { v: vec3<Scalar> }` (`Scalar = f16`, size 8, align 8)
    //    - forward `alias MySampler = sampler;` and out-of-order `const TOTAL = HALF * 2u; const HALF = 8u;`
    //    - skipped `@if` struct inside `var<push_constant>` -> `PUSH_CONSTANT_BYTES == 0`
    //    - collision guards (`Params` + `ShaderParams` -> `ShaderParams2`, `EntryPoint::EpSelf`)
    verify_adversarial_codegen_probe()
}

fn verify_adversarial_codegen_probe() -> TestResult {
    const EDGE_CASE_WESL: &str = "\
/*! ---
name: edge_cases
description: Adversarial reflection edge cases
types:
  - Scalar = enum(f16, f32)
test-matrix:
  - { Scalar: f16 }
--- */
const TOTAL: u32 = HALF * 2u;
const HALF: u32 = 8u;

@group(0) @binding(0) var my_samp: MySampler;
alias MySampler = sampler;

@if(EXTRA_BINDING) {
    @group(0) @binding(1) var<uniform> extra_u: u32;
}

struct HalfPair {
    v: vec2h,
}

struct GenericVec {
    v: vec3<Scalar>,
    arr: array<u32, TOTAL>,
}

struct Params {
    x: u32,
}

struct ShaderParams {
    y: u32,
}

struct CondPush {
    @if(EXTRA_FIELD)
    opt: u32,
    base: u32,
}

var<push_constant> pc: CondPush;

@compute @workgroup_size(1)
fn crate() {
    let _t = TOTAL;
}
";

    const PUSH_COLLIDE_WESL: &str = "\
/*! ---
name: push_collide
description: Separate struct PushConstants alongside var<push_constant> pc: RealPush
--- */
struct HalfPair {
    v: vec2h,
}

struct RealPush {
    gain: f32,
}

struct PushConstants {
    unrelated: u32,
}

var<push_constant> pc: RealPush;

@compute @workgroup_size(1)
fn main() {
    let _g = pc.gain;
}
";

    let guard = TempDirGuard::create("adv_probe")?;
    let shaders_dir = guard.path().join("shaders");
    let out_dir = guard.path().join("out");
    fs::create_dir_all(&shaders_dir)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(shaders_dir.join("edge_cases.tmpl.wesl"), EDGE_CASE_WESL)?;
    fs::write(
        shaders_dir.join("push_collide.tmpl.wesl"),
        PUSH_COLLIDE_WESL,
    )?;

    let generated_rs = embed_shader_dir_to_with_config(
        &shaders_dir,
        "adv_shaders",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )?;

    let probe_dir = guard.path().join("probe");
    let probe_src = probe_dir.join("src");
    let probe_target = guard.path().join("target");
    fs::create_dir_all(&probe_src)?;
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let generated_lit = generated_rs.to_string_lossy().into_owned();
    fs::write(
        probe_dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"adv_wesl_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nwgsl-tmpl = {{ path = {manifest_dir:?} }}\n",
        ),
    )?;
    fs::write(
        probe_dir.join("build.rs"),
        format!(
            "fn main() {{\n    let out = std::path::PathBuf::from(std::env::var_os(\"OUT_DIR\").unwrap_or_else(|| panic!(\"OUT_DIR\")));\n    std::fs::copy({generated_lit:?}, out.join(\"adv_shaders.rs\")).unwrap_or_else(|e| panic!(\"{{e}}\"));\n}}\n"
        ),
    )?;
    fs::write(
        probe_src.join("lib.rs"),
        r#"#![deny(warnings, missing_docs)]
//! Adversarial WESL reflection probe crate.

include!(concat!(env!("OUT_DIR"), "/adv_shaders.rs"));

/// Verifies reflected types, alignments, bindings, and collision renames.
pub fn verify_all() {
    assert_eq!(core::mem::size_of::<adv_shaders::HalfPair>(), 4);
    assert_eq!(core::mem::align_of::<adv_shaders::HalfPair>(), 4);
    assert_eq!(core::mem::size_of::<adv_shaders::edge_cases::GenericVec>(), 72);
    assert_eq!(core::mem::align_of::<adv_shaders::edge_cases::GenericVec>(), 8);
    assert_eq!(adv_shaders::edge_cases::PUSH_CONSTANT_BYTES, 0);
    assert_eq!(adv_shaders::edge_cases::EntryPoint::Crate.as_str(), "crate");
    assert_eq!(adv_shaders::edge_cases::bindings::MY_SAMP, 0);
    assert_eq!(adv_shaders::edge_cases::bindings::EXTRA_U, 1);
    let _p1 = adv_shaders::edge_cases::ShaderParams { y: 1 };
    let _p2 = adv_shaders::edge_cases::ShaderParams2 { x: 2 };
    let _real_pc = adv_shaders::push_collide::RealPush { gain: 1.0 };
    let _other_pc = adv_shaders::push_collide::PushConstants { unrelated: 7 };
    assert_eq!(adv_shaders::push_collide::PUSH_CONSTANT_BYTES, 4);
}
"#,
    )?;
    fs::write(
        probe_src.join("main.rs"),
        "fn main() { adv_wesl_probe::verify_all(); }\n",
    )?;

    verify_probe_crate(&probe_dir, &probe_target)
}

#[test]
fn release_audit_pedantic_edition2021_and_cross_fragment_regressions() -> TestResult {
    const COND_F16_WESL: &str = "\
/*! ---
name: cond_f16
description: conditional f16wesl
types:
  - Scalar = enum(f32, f16) := f32
test-matrix:
  - { Scalar: f32 }
  - { Scalar: f16 }
--- */
@if(SUPPORTS_F16)
enable f16;
alias ActiveScalar = Scalar;
@if(SUPPORTS_F16)
fn half_helper() -> f16 { return 1.0h; }
@compute @workgroup_size(1)
fn main() { var _x: ActiveScalar; }
";
    const INLINE_ENABLE: &str = "\
/*! ---
name: inline_en
description: single-line enable before declaration
params:
  - WG = u32 := 64
--- */
enable subgroups; @compute @workgroup_size(WG)
fn main() {}
";
    const FRAG_WITH_PARAM: &str = "\
/*! ---
name: sub_frag
description: fragment with param
params:
  - FRAG_MODE = bool := true
--- */
fn sub_fn() -> bool { return FRAG_MODE; }
";
    const ROOT_BAD_COND: &str = "\
/*! ---
name: root_bad
description: references fragment param in @if
--- */
//!include \"sub_frag\"
@if(FRAG_MODE)
fn extra() {}
@compute @workgroup_size(1)
fn main() { let _b = sub_fn(); }
";
    const HEX_COLLISION: &str = "\
/*! ---
name: hex_clash
description: hex and trailing-comma group/binding push slot collision
--- */
struct Push { x: f32 }
var<push_constant> pc: Push;
@ /* c */ group(0x1,) @binding(0u,) var<uniform> clash: Push;
@compute @workgroup_size(1)
fn main() {}
";

    // 1. `@if(SUPPORTS_F16) enable f16;` does NOT synthesize unconditional `enable f16;` when
    //    `f16` appears only inside `@if`-gated items, while unconditional `Scalar = f16` DOES.
    let f32_wesl = Template::new(COND_F16_WESL)
        .define_type("Scalar", WgslType::F32)
        .expand_for(TargetDialect::Wesl)?;
    assert_eq!(
        f32_wesl.as_str().matches("enable f16;").count(),
        1,
        "Scalar=f32 must preserve only the @if-gated enable f16:\n{}",
        f32_wesl.as_str()
    );
    assert!(
        f32_wesl.as_str().contains("@if(SUPPORTS_F16)\nenable f16;"),
        "{}",
        f32_wesl.as_str()
    );
    let f16_wesl = Template::new(COND_F16_WESL)
        .define_type("Scalar", WgslType::F16)
        .expand_for(TargetDialect::Wesl)?;
    assert!(
        f16_wesl
            .as_str()
            .contains("\nenable f16;\nalias Scalar = f16;\n"),
        "Scalar=f16 requires an unconditional enable f16:\n{}",
        f16_wesl.as_str()
    );

    // 2. Inline `enable subgroups; @compute ...` on a single line splices `const` AFTER `enable subgroups;`:
    let inline_expanded = Template::new(INLINE_ENABLE).expand()?;
    let en_pos = inline_expanded
        .find("enable subgroups;")
        .ok_or("missing enable")?;
    let const_pos = inline_expanded
        .find("const WG: u32 = 64u;")
        .ok_or("missing const")?;
    let comp_pos = inline_expanded.find("@compute").ok_or("missing @compute")?;
    assert!(
        en_pos < const_pos && const_pos < comp_pos,
        "prologue must splice between inline enable and @compute:\n{inline_expanded}"
    );

    // 3. Cross-fragment `DeclarationInWeslCondAttr` and hex/comment `@group` PushConstantSlotCollision:
    let cross_err = Template::new(ROOT_BAD_COND)
        .include("sub_frag", FRAG_WITH_PARAM)
        .expand_for(TargetDialect::Wesl)
        .err()
        .ok_or("expected cross-fragment DeclarationInWeslCondAttr")?;
    assert!(
        matches!(cross_err.kind(), ErrorKind::DeclarationInWeslCondAttr { name, .. } if name == "FRAG_MODE"),
        "unexpected error: {cross_err:?}"
    );

    let hex_clash_err =
        validate_source("hex_clash.tmpl.wgsl", HEX_COLLISION, &KnownFragments::new())
            .err()
            .ok_or("expected hex PushConstantSlotCollision")?;
    assert_eq!(
        hex_clash_err.kind(),
        &ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0,
        }
    );

    // 4. Generated Rust code compiles cleanly under `edition = "2021"` with `-D warnings -D clippy::pedantic`
    //    and `-D unused-qualifications -D non-camel-case-types -D non-snake-case`!
    verify_edition2021_pedantic_probe()
}

fn verify_edition2021_pedantic_probe() -> TestResult {
    const PEDANTIC_WESL: &str = "\
/*! ---
name: pedantic_ui
description: Tests UpperCamel/snake_case normalization, hex @align, nested f16 align, and float literals
params:
  - LUMA_R = f32 := 0.2126729
  - TABLE_CAP = u32 := 16384
test-matrix:
  - { LUMA_R: 0.2126729, TABLE_CAP: 16384 }
--- */
enable f16;
const ALIGN_16: u32 = 0x10u;
override UNKNOWN_ALIGN: u32 = 16u;

struct HalfInner {
    pair: vec2h,
}

struct NestedHalfOuter {
    head: f16,
    inner: HalfInner,
}

struct Foo_Bar {
    @align(ALIGN_16,)
    viewProj: mat4x4<f32>,
    lutWords: array<u32, 4096>,
}

struct UnresolvableAlign {
    @align(UNKNOWN_ALIGN)
    x: u32,
}

@group(0) @binding(0) var<uniform> cameraView: Foo_Bar;

@vertex
fn VS_MAIN(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let _c = LUMA_R + f32(TABLE_CAP) + f32(idx) + cameraView.viewProj[0][0];
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
";

    let guard = TempDirGuard::create("ed2021_pedantic")?;
    let shaders_dir = guard.path().join("shaders");
    let out_dir = guard.path().join("out");
    fs::create_dir_all(&shaders_dir)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(shaders_dir.join("pedantic_ui.tmpl.wesl"), PEDANTIC_WESL)?;

    let generated_rs = embed_shader_dir_to_with_config(
        &shaders_dir,
        "ui_gen",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )?;
    let generated_text = fs::read_to_string(&generated_rs)?;
    assert!(
        !generated_text.contains("pub struct UnresolvableAlign"),
        "struct with override-dependent @align must fail closed instead of emitting mis-sized #[repr(C)]:\n{generated_text}"
    );

    let probe_dir = guard.path().join("probe2021");
    let probe_src = probe_dir.join("src");
    let probe_target = guard.path().join("target");
    fs::create_dir_all(&probe_src)?;
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let generated_lit = generated_rs.to_string_lossy().into_owned();
    fs::write(
        probe_dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"ed2021_probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nwgsl-tmpl = {{ path = {manifest_dir:?} }}\n",
        ),
    )?;
    fs::write(
        probe_dir.join("build.rs"),
        format!(
            "fn main() {{\n    let out = std::path::PathBuf::from(std::env::var_os(\"OUT_DIR\").unwrap_or_else(|| panic!(\"OUT_DIR\")));\n    std::fs::copy({generated_lit:?}, out.join(\"ui_gen.rs\")).unwrap_or_else(|e| panic!(\"{{e}}\"));\n}}\n"
        ),
    )?;
    fs::write(
        probe_src.join("lib.rs"),
        r#"#![forbid(unsafe_code)]
#![deny(
    warnings,
    missing_docs,
    unused_qualifications,
    non_camel_case_types,
    non_snake_case
)]
//! Rust 2021 pedantic consumer verification crate.

include!(concat!(env!("OUT_DIR"), "/ui_gen.rs"));

/// Verifies normalized identifiers, nested `f16` alignment, and `.template().expand()` WESL dialect.
///
/// # Errors
///
/// Returns a [`wgsl_tmpl::Error`] if template expansion fails.
///
/// # Panics
///
/// Panics if any reflected layout or identifier assertion fails.
pub fn check_ed2021() -> Result<(), wgsl_tmpl::Error> {
    assert_eq!(align_of::<ui_gen::pedantic_ui::NestedHalfOuter>(), 4);
    assert_eq!(size_of::<ui_gen::pedantic_ui::NestedHalfOuter>(), 8);
    assert_eq!(align_of::<ui_gen::pedantic_ui::FooBar>(), 16);
    assert_eq!(ui_gen::pedantic_ui::bindings::CAMERA_VIEW, 0);
    assert_eq!(ui_gen::pedantic_ui::ENTRY_POINT, ui_gen::pedantic_ui::EntryPoint::VsMain);
    let p = ui_gen::pedantic_ui::Params::builder().build();
    let via_template = p.template().expand()?;
    let via_params = p.expand()?;
    assert_eq!(via_template, via_params);
    Ok(())
}
"#,
    )?;
    fs::write(
        probe_src.join("main.rs"),
        "fn main() { ed2021_probe::check_ed2021().unwrap_or_else(|e| panic!(\"{e}\")); }\n",
    )?;

    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let clippy_out = Command::new(&cargo)
        .current_dir(&probe_dir)
        .args([
            "clippy",
            "--all-targets",
            "--offline",
            "-j",
            "2",
            "--",
            "-D",
            "warnings",
            "-D",
            "clippy::pedantic",
        ])
        .env("CARGO_TARGET_DIR", &probe_target)
        .output()?;
    assert!(
        clippy_out.status.success(),
        "edition 2021 pedantic clippy failed:\n{}",
        String::from_utf8_lossy(&clippy_out.stderr)
    );

    verify_probe_crate(&probe_dir, &probe_target)
}
