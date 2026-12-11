#![forbid(unsafe_code)]
//! Differential oracle runner comparing `wgsl-tmpl` WESL validation and expansion against
//! upstream `wgsl-parse 0.6.0`, `wesl 0.6.0`, and `naga 30.0.2`.

use std::str::FromStr;

use naga::{
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use wesl::{CompileOptions, Feature, Features, ManglerKind, compile, resolver::VirtualResolver};
use wgsl_parse::syntax::{ModulePath, TranslationUnit};
use wgsl_tmpl::{KnownFragments, TargetDialect, Template, WgslType, validate_source};

const HEADER: &str = "\
/*! ---
name: diff_case
description: differential oracle case
params:
  - FAST_PATH = bool := true
test-matrix:
  - { FAST_PATH: true }
--- */
const _FP: bool = FAST_PATH;
";

fn verify_end_to_end_wesl_to_naga_compilation() -> Result<(), Box<dyn core::error::Error>> {
    const FRAGMENT_WESL: &str = "\
/*! ---
name: tone_frag
description: hoisted WESL fragment with conditional import and f16 math
types:
  - Scalar = enum(f32, f16)
--- */
import package::palette::neon_tint;
@if(HDR_OUTPUT)
import package::hdr::aces_tonemap as tonemap;
@else
import package::ldr::reinhard_tonemap as tonemap;

fn shade_lane(v: Scalar) -> vec4<f32> {
    let base = neon_tint() * f32(v);
    return tonemap(base);
}
";

    const ROOT_WESL: &str = "\
/*! ---
name: hud_wesl
description: multi-stage WESL shader with push_constant lowering and @if/@else struct members
types:
  - Scalar = enum(f32, f16)
params:
  - SEGMENTS = u32 := 7
test-matrix:
  - { Scalar: f32, SEGMENTS: 7 }
  - { Scalar: f16, SEGMENTS: 14 }
--- */
import package::vertex_io::UiVertexOut;
//!include \"tone_frag\" with Scalar = Scalar

public struct HudUniform {
    @if(EXTRA_GLOW)
    glow_weights: array<vec4<f32>, 4>,
    @else
    glow_weights: array<vec4<f32>, 2>,
    intensity: Scalar,
}

public struct HudPush {
    digit_mask: u32,
}

public var<push_constant> pc: HudPush;
@group(0) @binding(0) var<uniform> hud: HudUniform;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> UiVertexOut {
    var out: UiVertexOut;
    out.pos = vec4<f32>(f32(idx), f32(SEGMENTS), f32(pc.digit_mask), 1.0);
    return out;
}

@fragment
fn fs_main(in: UiVertexOut) -> @location(0) vec4<f32> {
    var boost = hud.glow_weights[0].x;
    @if(EXTRA_GLOW)
    if in.pos.x > 0.0 {
        boost += hud.glow_weights[3].x;
    } else {
        boost += hud.glow_weights[1].x;
    }
    @else
    {
        boost += hud.glow_weights[1].x;
    }
    return shade_lane(hud.intensity) * boost;
}
";

    let known = KnownFragments::parse([("include/tone_frag.tmpl.wesl", FRAGMENT_WESL)])?;
    validate_source("hud_wesl.tmpl.wesl", ROOT_WESL, &known)?;

    for scalar in [WgslType::F32, WgslType::F16] {
        let expanded = Template::new(ROOT_WESL)
            .include("tone_frag", FRAGMENT_WESL)
            .define_type("Scalar", scalar)
            .define_u32("SEGMENTS", 14)
            .expand_for(TargetDialect::Wesl)?;

        // 1. Parse raw expanded WESL into upstream `wgsl_parse::syntax::TranslationUnit` AST.
        let _ast = TranslationUnit::from_str(expanded.as_str()).map_err(|err| {
            format!(
                "wgsl-parse rejected expanded WESL: {err}\n{}",
                expanded.as_str()
            )
        })?;

        // 2. Compile & link through upstream `wesl::compile` across all 4 feature combinations,
        //    then validate every linked WGSL module with `naga::valid::Validator`!
        let mut resolver = VirtualResolver::new();
        resolver.add_module(
            ModulePath::from_str("package::main")?,
            expanded.as_str().into(),
        );
        resolver.add_module(
            ModulePath::from_str("package::vertex_io")?,
            "public struct UiVertexOut { @builtin(position) pos: vec4<f32> }\n".into(),
        );
        resolver.add_module(
            ModulePath::from_str("package::palette")?,
            "public fn neon_tint() -> vec4<f32> { return vec4<f32>(1.0, 0.2, 0.8, 1.0); }\n".into(),
        );
        resolver.add_module(
            ModulePath::from_str("package::hdr")?,
            "public fn aces_tonemap(c: vec4<f32>) -> vec4<f32> { return c / (c + vec4<f32>(1.0)); }\n"
                .into(),
        );
        resolver.add_module(
            ModulePath::from_str("package::ldr")?,
            "public fn reinhard_tonemap(c: vec4<f32>) -> vec4<f32> { return clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)); }\n"
                .into(),
        );

        for (hdr, extra_glow) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut features = Features::default();
            features.flags.insert(
                "HDR_OUTPUT".to_owned(),
                if hdr {
                    Feature::Enable
                } else {
                    Feature::Disable
                },
            );
            features.flags.insert(
                "EXTRA_GLOW".to_owned(),
                if extra_glow {
                    Feature::Enable
                } else {
                    Feature::Disable
                },
            );
            let options = CompileOptions {
                mangler: ManglerKind::Escape,
                features,
                ..CompileOptions::default()
            };
            let main_path = ModulePath::from_str("package::main")?;
            let linked = compile(&main_path, &options, &resolver)
                .map_err(|err| format!("wesl::compile failed: {err}\n{}", expanded.as_str()))?;
            let wgsl_text = linked.to_string();
            let module = wgsl::parse_str(&wgsl_text).map_err(|err| {
                format!(
                    "naga parse failed on wesl output:\n{}\n{wgsl_text}",
                    err.emit_to_string(&wgsl_text)
                )
            })?;
            let mut validator =
                Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16);
            validator.validate(&module).map_err(|err| {
                format!("naga validation failed on wesl output: {err:?}\n{wgsl_text}")
            })?;
        }
    }
    Ok(())
}

fn verify_differential_accept_reject_matrix() -> Result<(), Box<dyn core::error::Error>> {
    const POSITIVE_CASES: &[&str] = &[
        "import package::a::b;\n@compute @workgroup_size(1) fn main() {}\n",
        "import super::super::c::{d, e as f,};\n@compute @workgroup_size(1) fn main() {}\n",
        "import self::local_mod::item;\n@compute @workgroup_size(1) fn main() {}\n",
        "@if(FEAT_A && (FEAT_B || !FEAT_C))\nimport pkg::opt;\n@else\nimport pkg::fallback;\n@compute @workgroup_size(1) fn main() {}\n",
        "struct S { @if(A) v: array<f32, 4>, @else v: array<f32, 8>, }\n@compute @workgroup_size(1) fn main() {}\n",
        "fn helper(@if(A) p: ptr<function, f32>, @else p: ptr<private, f32>) {}\n@compute @workgroup_size(1) fn main() {}\n",
        "@if(A) { struct BlockA { x: u32 } }\n@else { struct BlockA { x: f32 } }\n@compute @workgroup_size(1) fn main() {}\n",
        "fn main_inner(v: u32) -> u32 {\n    var out = 0u;\n    @if(A)\n    if v > 0u { out = 1u; } else { out = 2u; }\n    @else\n    { out = 3u; }\n    switch v { @if(A) case 0u, 1u: { out += 1u; } @else case 2u: { out += 2u; } default: {} }\n    return out;\n}\n",
    ];

    for body in POSITIVE_CASES {
        let full = format!("{HEADER}{body}");
        validate_source("diff_case.tmpl.wesl", &full, &KnownFragments::new())
            .map_err(|err| format!("wgsl-tmpl rejected valid WESL `{body}`: {err}"))?;
        let expanded = Template::new(full).expand_for(TargetDialect::Wesl)?;
        let _ast = TranslationUnit::from_str(expanded.as_str()).map_err(|err| {
            format!(
                "wgsl-parse 0.6.0 rejected `{body}`: {err}\n{}",
                expanded.as_str()
            )
        })?;
    }

    const NEGATIVE_CASES: &[&str] = &[
        "import ::leading::colon;\n",
        "import trailing::colon::;\n",
        "import pkg::{};\n",
        "import;\n",
        "import pkg::self::item;\n",
        "import pkg::package::item;\n",
        "public public import pkg::a;\n",
        "public enable f16;\n",
        "fn f() { import pkg::inside_fn; }\n",
        "@if(A) { import pkg::inside_compound; }\n",
        "@if(A) { enable f16; }\n",
        "@if(A && B || C) fn f() {}\n",
        "@if(A == B) fn f() {}\n",
        "@if(_) fn f() {}\n",
        "@if(struct) fn f() {}\n",
        "@else(ARG) fn f() {}\n",
        "struct S { x: @if(A) u32 }\n",
        "fn f() { var x = 0u; @if(A) (x) = 1u; }\n",
        "fn f(c: bool) { if c {} @if(A) else {} }\n",
        "fn f() { for (@if(A) var i = 0u; i < 4u; i += 1u) {} }\n",
    ];

    // Spec-mandated checks enforced by `wgsl-tmpl` (and Naga) where `wesl 0.6.0` has known gaps
    // (W3C §3.4 `__`, §15 `binding_array`, and `condcomp.rs:223` setting `prev.has_condcomp` before checking `NoPrecedingIf`):
    for strict_w3c in [
        "@if(__RESERVED) fn f() {}\n",
        "@if(binding_array) fn f() {}\n",
        "@else fn orphan() {}\n",
        "@elif(A) fn orphan_elif() {}\n",
    ] {
        let full = format!("{HEADER}{strict_w3c}");
        let err = validate_source("diff_case.tmpl.wesl", &full, &KnownFragments::new())
            .expect_err("wgsl-tmpl must enforce W3C WGSL §3.4/§15 reservation");
        assert!(!err.to_string().is_empty());
    }
    let reserved_err = wgsl::parse_str("fn __RESERVED() {}")
        .expect_err("Naga confirms W3C WGSL §3.4 leading-`__` identifier prohibition");
    assert!(!reserved_err.message().is_empty());

    for bad_body in NEGATIVE_CASES {
        let full = format!("{HEADER}{bad_body}");
        let tmpl_err = validate_source("diff_case.tmpl.wesl", &full, &KnownFragments::new())
            .expect_err("wgsl-tmpl unexpectedly accepted invalid WESL");
        assert!(!tmpl_err.to_string().is_empty());

        // Also confirm upstream `wgsl-parse 0.6.0` -> `wesl 0.6.0` -> `naga 30.0.2` rejects `bad_body`!
        let upstream_ok = match TranslationUnit::from_str(bad_body) {
            Err(parse_err) => {
                assert!(!parse_err.to_string().is_empty());
                false
            }
            Ok(ast) => {
                let mut resolver = VirtualResolver::new();
                resolver.add_translation_unit(ModulePath::from_str("package::main")?, ast);
                let opts = CompileOptions {
                    imports: false,
                    strip: false,
                    ..CompileOptions::default()
                };
                match compile(&ModulePath::from_str("package::main")?, &opts, &resolver) {
                    Ok(res) => match wgsl::parse_str(&res.to_string()) {
                        Ok(_module) => true,
                        Err(naga_err) => {
                            assert!(!naga_err.message().is_empty());
                            false
                        }
                    },
                    Err(wesl_err) => {
                        assert!(!wesl_err.to_string().is_empty());
                        false
                    }
                }
            }
        };
        assert!(
            !upstream_ok,
            "differential mismatch: upstream wesl 0.6.0 accepted `{bad_body}` that wgsl-tmpl rejected"
        );
    }

    Ok(())
}

fn main() {
    if let Err(err) = verify_end_to_end_wesl_to_naga_compilation()
        .and_then(|()| verify_differential_accept_reject_matrix())
    {
        panic!("{err}");
    }
}
