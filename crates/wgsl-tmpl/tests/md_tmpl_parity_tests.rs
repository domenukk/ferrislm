// verification-level: V0
//! End-to-end tests verifying knowledge-transfer parity between `md-tmpl` and `wgsl-tmpl`:
//! frontmatter YAML `#` comments, `consts:`, named & inline symbolic unit enums, inline boolean
//! `match ... case ...` conditions, unified `md-tmpl` Rust enum traits (`ALL`, `VARIANT_NAMES`,
//! `as_str`, `Display`, `FromStr`), `Template::from_file` + `Params::validate_template` /
//! `expand_reloaded` hot-reload contract checks, `expand_into`, and targeted diagnostic hints.

use std::{
    error::Error as StdError,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

use naga::{
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use wgsl_tmpl::{
    ErrorKind, Header, KnownFragments, ScalarType, ScalarValue, TargetDialect, Template, WgslType,
    build_support::lint_shader_dir, validate_source,
};

type TestResult = Result<(), Box<dyn StdError>>;

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(label: &str) -> Result<Self, Box<dyn StdError>> {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "wgsl_tmpl_md_parity_{}_{label}_{id}",
            std::process::id()
        ));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::warn!("scratch cleanup warning for `{}`: {err}", self.0.display());
        }
    }
}

fn validate_naga(source: &str) -> TestResult {
    let module = wgsl::parse_str(source)?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let _info = validator.validate(&module)?;
    Ok(())
}

#[test]
fn frontmatter_yaml_comments_and_metadata_accessors() -> TestResult {
    const SRC: &str = r##"/*! ---
# Full-line comment before metadata
name: hash_demo # trailing comment on name
description: "Blend #1 — preserves '#' and \"#\" inside quotes" # trailing comment
# Comment between sections
types:
  # GPU scalar domain
  - Scalar = enum(f32, f16) := f32 # inline comment
  - Mode = enum(Fast, Accurate) # symbolic enum
consts:
  - SCALE = f32 := 2.0 # fixed constant
params:
  - MODE = Mode := Fast # default variant
test-matrix:
  - { MODE: Fast } # baseline
  - { MODE: Accurate, Scalar: f16 } # half precision
--- */
fn apply(x: Scalar) -> Scalar {
    //!if match MODE case Fast
    return x * Scalar(SCALE);
    //!else
    return x + Scalar(SCALE);
    //!endif
}
"##;

    let hdr = Header::parse("hash_demo.tmpl.wgsl", SRC)?;
    assert_eq!(hdr.name(), Some("hash_demo"));
    assert_eq!(
        hdr.description(),
        Some(r##"Blend #1 — preserves '#' and \"#\" inside quotes"##)
    );
    validate_source("hash_demo.tmpl.wgsl", SRC, &KnownFragments::new())?;

    let tmpl = Template::new(SRC);
    let parsed_hdr = tmpl.parse_header()?;
    assert_eq!(parsed_hdr.name(), Some("hash_demo"));
    let expanded = tmpl
        .define_enum("MODE", "Accurate")
        .define_type("Scalar", WgslType::F16)
        .expand()?;
    assert!(expanded.contains("enable f16;"));
    assert!(expanded.contains("const SCALE: f32 = 2.0f;"));
    assert!(expanded.contains("const MODE_FAST: u32 = 0u;"));
    assert!(expanded.contains("const MODE_ACCURATE: u32 = 1u;"));
    assert!(expanded.contains("const MODE: u32 = 1u;"));
    validate_naga(&expanded)?;

    // Single-quoted `#` is also preserved verbatim.
    let single_quoted = "\
/*! ---
name: sq
description: 'Channel #2 selector' # trailing comment
--- */
fn noop() {}
";
    let sq_hdr = Header::parse("sq.tmpl.wgsl", single_quoted)?;
    assert_eq!(sq_hdr.description(), Some("Channel #2 selector"));

    // A `*/` inside a frontmatter `#` comment would prematurely close `/*! ... */` and is rejected.
    let bad_comment = "\
/*! ---
name: bad
description: ok
# unsafe */ terminator inside comment
--- */
fn noop() {}
";
    let err = Header::parse("bad.tmpl.wgsl", bad_comment).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::InvalidHeaderSyntax { message } if message.contains("*/")),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn consts_and_symbolic_enums_across_dialects_and_includes() -> TestResult {
    // Fragment with reordered superset enum + shared consts:
    const FRAG_COMMON: &str = "\
/*! ---
name: common
description: Shared color space enum and normalization constants
types:
  - BlendOp = enum(Add, Normal, Screen, Multiply)
consts:
  - BASE_TAPS = u32 := 4
  - HALF_GAIN = f16 := 0.5
params:
  - OP = BlendOp
  - TAPS = u32(1..=16)
--- */
fn common_op(a: f32, b: f32) -> f32 {
    let gain = f32(HALF_GAIN) * f32(BASE_TAPS);
    //!match OP
    //!case Normal
    return a * gain;
    //!case Multiply
    return a * b * f32(TAPS) * gain;
    //!case Screen
    return (1.0 - (1.0 - a) * (1.0 - b)) * gain;
    //!case Add
    return (a + b) * gain;
    //!endmatch
}
";

    // Caller declares a subset enum in a DIFFERENT order (`Screen` is 0 here, 2 in `common`!)
    // and forwards both a symbolic param and a `consts:` value into `common`:
    const CALLER: &str = "\
/*! ---
name: caller
description: Forwards reordered symbolic subset and cross-template const
consts:
  - LOCAL_TAPS = u32 := common.BASE_TAPS
  - DOUBLE_CHECK = u32 := LOCAL_TAPS
params:
  - CALLER_OP = enum(Screen, Multiply) := Screen
  - DEFAULTED_TAPS = u32 := common.BASE_TAPS
test-matrix:
  - { CALLER_OP: Screen }
  - { CALLER_OP: Multiply }
--- */
//!assert DOUBLE_CHECK == 4 && DEFAULTED_TAPS == 4 : \"expected 4 taps, got {{DOUBLE_CHECK}}\"
//!include \"common\" with OP = CALLER_OP, TAPS = LOCAL_TAPS

@compute @workgroup_size(1)
fn main() {
    let _v = common_op(0.5, 0.25);
}
";

    let known = KnownFragments::parse([("common.tmpl.wgsl", FRAG_COMMON)])?;
    validate_source("caller.tmpl.wgsl", CALLER, &known)?;

    // Expand with `CALLER_OP = Screen`: `CALLER_OP` is `0u`, while `common`'s `OP` MUST be `2u`
    // (`Screen` is index 2 in `BlendOp = enum(Add, Normal, Screen, Multiply)`) and take the Screen branch!
    let wgsl_screen = Template::new(CALLER)
        .include("common", FRAG_COMMON)
        .define_enum("CALLER_OP", "Screen")
        .expand()?;
    assert!(wgsl_screen.contains("enable f16;"), "{wgsl_screen}");
    assert!(
        wgsl_screen.contains("const CALLER_OP: u32 = 0u;"),
        "{wgsl_screen}"
    );
    assert!(
        wgsl_screen.contains("const OP: u32 = 2u;"),
        "expected name-based translation to index 2u, got:\n{wgsl_screen}"
    );
    assert!(
        wgsl_screen.contains("1.0 - (1.0 - a) * (1.0 - b)"),
        "{wgsl_screen}"
    );
    validate_naga(&wgsl_screen)?;

    // `//!panic "{{MODE}}"` renders the symbolic variant name (matching `md-tmpl`), not `1u`.
    let panic_sym = "\
/*! ---
name: p
description: panic interpolation of symbolic enum
params:
  - MODE = enum(Ok, Unsupported) := Ok
--- */
//!match MODE
//!case Ok
fn ok() {}
//!case Unsupported
//!panic \"mode {{MODE}} is disabled\"
//!endmatch
";
    let panic_err = Template::new(panic_sym)
        .define_enum("MODE", "Unsupported")
        .expand()
        .unwrap_err();
    assert!(
        matches!(
            panic_err.kind(),
            ErrorKind::ExplicitPanic { message } if message == "mode Unsupported is disabled"
        ),
        "unexpected panic error: {panic_err}"
    );

    // Reject numeric binding, const mutation, missing const `:=`, and variant const collision.
    let kind_err = Template::new(panic_sym)
        .define_u32("MODE", 0)
        .expand()
        .unwrap_err();
    assert!(matches!(
        kind_err.kind(),
        ErrorKind::BindingKindMismatch { .. }
    ));

    let dom_err = Template::new(panic_sym)
        .define_enum("MODE", "Unknown")
        .expand()
        .unwrap_err();
    assert!(matches!(
        dom_err.kind(),
        ErrorKind::ValueNotInDomain { actual, domain, .. }
            if actual == "Unknown" && domain == "Ok, Unsupported"
    ));

    let const_bind_err = Template::new(CALLER)
        .include("common", FRAG_COMMON)
        .define_u32("LOCAL_TAPS", 8)
        .expand()
        .unwrap_err();
    assert!(matches!(
        const_bind_err.kind(),
        ErrorKind::BindingKindMismatch { .. }
    ));

    let missing_val = Header::parse(
        "m.tmpl.wgsl",
        "/*! ---\nname: m\ndescription: d\nconsts:\n  - K = u32\n--- */\nconst X: u32 = K;\n",
    )
    .unwrap_err();
    assert!(matches!(
        missing_val.kind(),
        ErrorKind::InvalidHeaderSyntax { .. }
    ));

    // Cross-dialect lowering (MSL and GLSL) of `consts:` and symbolic enums:
    let msl_tmpl = "\
/*! ---
name: k
description: metal symbolic enum + const
types:
  - Precision = enum(f32, f16) := f32
  - Filter = enum(Nearest, Linear)
consts:
  - RADIUS = u32 := 3
params:
  - FILTER = Filter := Linear
--- */
#include <metal_stdlib>
using namespace metal;
kernel void run(device Precision* out [[buffer(0)]]) {
    //!if match FILTER case Linear && match Precision case f32
    out[0] = Precision(RADIUS + FILTER_LINEAR + FILTER);
    //!else
    out[0] = Precision(RADIUS);
    //!endif
}
";
    let msl = Template::new(msl_tmpl)
        .with_default_dialect(TargetDialect::Msl)
        .expand()?;
    // Nothing reads it, and `xcrun metal -Wall -Werror` rejects unused module-scope constants.
    assert!(!msl.contains("FILTER_NEAREST"), "{msl}");
    assert!(msl.contains("constant uint FILTER_LINEAR = 1u;"), "{msl}");
    assert!(msl.contains("constant uint FILTER = 1u;"), "{msl}");
    assert!(msl.contains("constant uint RADIUS = 3u;"), "{msl}");

    let glsl_tmpl = "\
/*! ---
name: g
description: glsl symbolic enum + const
consts:
  - GAIN = u32 := 2
params:
  - OP = enum(Add, Mul) := Mul
--- */
#version 460
layout(local_size_x = 1) in;
void main() {
    //!if match OP case Mul
    uint v = GAIN * OP_MUL + OP;
    //!else
    uint v = GAIN;
    //!endif
}
";
    let glsl = Template::new(glsl_tmpl)
        .with_default_dialect(TargetDialect::Glsl)
        .expand()?;
    assert!(glsl.contains("const uint OP_ADD = 0u;"), "{glsl}");
    assert!(glsl.contains("const uint OP_MUL = 1u;"), "{glsl}");
    assert!(glsl.contains("const uint GAIN = 2u;"), "{glsl}");

    // Verify `ConstParam` fields:
    let g_hdr = Header::parse("g.tmpl.glsl", glsl_tmpl)?;
    let gain = g_hdr.consts.get("GAIN").ok_or("missing GAIN")?;
    assert_eq!(gain.ty, ScalarType::U32);
    assert_eq!(gain.value, ScalarValue::U32(2));
    assert!(!g_hdr.types.is_empty() || !g_hdr.params.is_empty());
    Ok(())
}

#[test]
fn inline_boolean_match_and_reachability_checks() -> TestResult {
    const SRC: &str = "\
/*! ---
name: bmatch
description: boolean match across TypeParam, struct variant, symbolic enum, and integer enum
types:
  - Elem = enum(f32, vec4<f16>, struct CustomTile) := f32
params:
  - MODE = enum(None, Fast, Quality) := Fast
  - TILE = u32 enum(16, 32, 64) := 32
  - EXTRA = bool := false
test-matrix:
  - { Elem: f32, MODE: Fast, TILE: 32 }
  - { Elem: vec4<f16>, MODE: Quality, TILE: 16 }
  - { Elem: struct CustomTile, MODE: None, TILE: 64, EXTRA: true }
--- */
struct CustomTile { word: u32 }
//!assert !(match Elem case vec4<f16> && TILE > 32) : \"vec4<f16> caps TILE at 32\"

fn pick() -> u32 {
    //!if match Elem case struct CustomTile
    let _t = CustomTile(1u);
    return TILE + 100u;
    //!elif match Elem case vec4<f16> && match MODE case Quality | Fast
    let _h = Elem(0.0h);
    return TILE + 200u;
    //!elif match TILE case 16 | 32 || EXTRA
    let _f: Elem = 1.0;
    return TILE;
    //!else
    let _g: Elem = 2.0;
    return 0u;
    //!endif
}
";
    validate_source("bmatch.tmpl.wgsl", SRC, &KnownFragments::new())?;

    let a = Template::new(SRC)
        .define_struct_type("Elem", "CustomTile")
        .define_enum("MODE", "None")
        .define_u32("TILE", 64)
        .expand()?;
    assert!(a.contains("return TILE + 100u;"), "{a}");
    assert!(!a.contains("enable f16;"), "{a}");
    validate_naga(&a)?;

    let b = Template::new(SRC)
        .define_type("Elem", WgslType::Vec4F16)
        .define_enum("MODE", "Quality")
        .define_u32("TILE", 16)
        .expand()?;
    assert!(b.contains("enable f16;"), "{b}");
    assert!(b.contains("return TILE + 200u;"), "{b}");
    validate_naga(&b)?;

    // Assert failure when `Elem = vec4<f16>` and `TILE = 64`:
    let assert_err = Template::new(SRC)
        .define_type("Elem", WgslType::Vec4F16)
        .define_u32("TILE", 64)
        .expand()
        .unwrap_err();
    assert!(matches!(
        assert_err.kind(),
        ErrorKind::AssertionFailed { .. }
    ));

    // Statically dead `//!else` after covering every symbolic enum variant via `//!if match` / `//!elif match`:
    let dead_else = "\
/*! ---
name: dead
description: dead else after exhaustive boolean matches
params:
  - MODE = enum(A, B) := A
--- */
//!if match MODE case A
const X: u32 = 1u;
//!elif match MODE case B
const X: u32 = 2u;
//!else
const X: u32 = 3u;
//!endif
";
    let dead_err =
        validate_source("dead.tmpl.wgsl", dead_else, &KnownFragments::new()).unwrap_err();
    assert!(
        matches!(dead_err.kind(), ErrorKind::UnreachableBranch { .. }),
        "expected UnreachableBranch, got {dead_err}"
    );

    // Unknown and duplicate variant in `//!if match`:
    let bad_var = "\
/*! ---
name: bv
description: unknown variant in boolean match
params:
  - MODE = enum(A, B) := A
--- */
//!if match MODE case C
const X: u32 = 1u;
//!endif
";
    let bv_err = validate_source("bv.tmpl.wgsl", bad_var, &KnownFragments::new()).unwrap_err();
    assert!(matches!(
        bv_err.kind(),
        ErrorKind::UnknownMatchVariant { .. }
    ));

    let dup_var = "\
/*! ---
name: dv
description: duplicate variant in boolean match
types:
  - Scalar = enum(f32, f16) := f32
--- */
//!if match Scalar case f32 | f32
alias T = Scalar;
//!endif
";
    let dup_err = validate_source("dv.tmpl.wgsl", dup_var, &KnownFragments::new()).unwrap_err();
    assert!(matches!(
        dup_err.kind(),
        ErrorKind::DuplicateMatchVariant { .. }
    ));

    Ok(())
}

#[test]
fn md_tmpl_muscle_memory_diagnostics_give_actionable_hints() {
    let cases: &[(&str, &str)] = &[
        (
            "/*! ---\nname: t\ndescription: d\nallow_unused: true\n--- */\n",
            "remove unused declarations",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nimports:\n--- */\n",
            "//!include",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nenv:\n--- */\n",
            "overrides:",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - N = int\n--- */\n",
            "i32",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - N = uint\n--- */\n",
            "u32",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - X = float\n--- */\n",
            "f32",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - S = str\n--- */\n",
            "enum(",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - F = bool := true\n--- */\n//!if F\n//! /if\n",
            "//!endif",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - M = enum(A, B) := A\n--- */\n//!match M\n//!case A\n//!case B\n//! /match\n",
            "//!endmatch",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - F = bool := true\n--- */\n//!if F\n//!elseif !F\n//!endif\n",
            "//!elif",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - N = u32 := 4\n--- */\n//!for i in N\n",
            "for",
        ),
        (
            "/*! ---\nname: t\ndescription: d\n--- */\n//!let X = 1\n",
            "consts:",
        ),
        (
            "/*! ---\nname: t\ndescription: d\n--- */\n//!panic(\"boom\")\n",
            "//!panic \"message\"",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - X = u32 := 1\n--- */\n//!unused X\n",
            "was removed",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - F = bool := true\n--- */\n> {% if F %}\n",
            "//!if",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - F = bool := true\n--- */\n{% if F %}\n",
            "//!if",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - A = bool := true\n  - B = bool := false\n--- */\n//!if A and B\n//!endif\n",
            "&&",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - A = bool := true\n  - B = bool := false\n--- */\n//!if A or B\n//!endif\n",
            "||",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - A = bool := true\n--- */\n//!if not A\n//!endif\n",
            "!",
        ),
        (
            "/*! ---\nname: t\ndescription: d\nparams:\n  - MODE = enum(A, B) := A\n--- */\n//!if MODE == A\n//!endif\n",
            "//!if match MODE case",
        ),
    ];

    for &(src, expected_hint) in cases {
        let err = validate_source("t.tmpl.wgsl", src, &KnownFragments::new())
            .expect_err("md-tmpl syntax mismatch must fail validation");
        let rendered = err.to_string();
        assert!(
            rendered.contains(expected_hint),
            "expected diagnostic for:\n{src}\nto mention `{expected_hint}`, got:\n{rendered}"
        );
    }
}

fn write_probe_shaders(shaders_dir: &Path, inc_dir: &Path) -> Result<PathBuf, Box<dyn StdError>> {
    // Shared fragment declaring a hoisted symbolic enum `BlendMode` and shared `consts:`:
    fs::write(
        inc_dir.join("palette.tmpl.wesl"),
        "\
/*! ---
name: palette
description: Shared blend enum and luminance constants
# Hoisted to `shaders::BlendMode` and usable across all shaders:
types:
  - BlendMode = enum(Normal, Multiply, Screen)
consts:
  - LUMA_R = f32 := 0.2126
  - LUMA_G = f32 := 0.7152
  - LUMA_B = f32 := 0.0722
--- */
fn luminance(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(LUMA_R, LUMA_G, LUMA_B));
}
",
    )?;

    let composite_path = shaders_dir.join("composite.tmpl.wesl");
    fs::write(
        &composite_path,
        "\
/*! ---
name: composite
description: 'Composite layer #1 with blend & dither' # YAML comment
fallback: required
types:
  - Scalar = enum(f32, f16) := f32
  - ColorSpace = enum(LinearRGB, SRGBTransfer, DisplayP3)
  - MatrixLayout = enum(RowMajor, ColMajor, TileMajor)
consts:
  - MAX_PASSES = u32 := 4
  - DEFAULT_TILE = u32 := 8
  - RED_WEIGHT = f32 := ./palette.LUMA_R
  - FALLBACK_BLEND = ./palette.BlendMode := Normal
  - WORKING_SPACE = ColorSpace := LinearRGB
params:
  - BLEND = ./palette.BlendMode := Normal
  - DITHER = enum(None, FooBar, Foobar) := None
  - LAYOUT = MatrixLayout := RowMajor
  - TILE = u32 enum(8, 16) := DEFAULT_TILE
overrides:
  - @id(0) GAMMA = f32 := 2.2
test-matrix:
  - { Scalar: f32, BLEND: Normal, DITHER: None, TILE: DEFAULT_TILE }
  - { Scalar: f32, BLEND: Multiply, DITHER: FooBar, LAYOUT: ColMajor, TILE: 16 }
  - { Scalar: f16, BLEND: Screen, DITHER: Foobar, LAYOUT: TileMajor, TILE: 8 }
--- */
//!include \"palette\"

struct LayerUniform {
    tint: vec4<f32>,
    blend_override: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> layer: LayerUniform;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(TILE)
fn composite_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = luminance(layer.tint.rgb) + RED_WEIGHT + f32(MAX_PASSES + FALLBACK_BLEND + WORKING_SPACE + COLOR_SPACE_LINEAR_RGB + LAYOUT);
    var v: Scalar = Scalar(base);
    //!match BLEND
    //!case Normal
    v = v * Scalar(1.0);
    //!case Multiply
    v = v * Scalar(layer.tint.a);
    //!case Screen
    v = Scalar(1.0) - (Scalar(1.0) - v) * Scalar(0.5);
    //!endmatch
    //!if !match DITHER case None
    v = v + Scalar(0.001 * f32(DITHER));
    //!endif
    var result = f32(v) * GAMMA;
    if layer.blend_override == BLEND_MODE_MULTIPLY {
        result = result * 0.5;
    }
    @if(HDR_OUTPUT)
    {
        result = result * 2.0;
    }
    out_buf[gid.x] = result;
}
",
    )?;

    // Zero-parameter kernel using standalone `types:` symbolic enum + `consts:` (no `test-matrix:`):
    fs::write(
        shaders_dir.join("const_only.tmpl.wgsl"),
        "\
/*! ---
name: const_only
description: Constant-only kernel with standalone runtime-uniform enum
types:
  - PassKind = enum(Downsample, Upsample)
consts:
  - NORM = f32 := 8.0
  - STEPS = u32 := 4
--- */
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(STEPS)
fn run(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.y == PASS_KIND_DOWNSAMPLE {
        dst[gid.x] = dst[gid.x] / NORM;
    }
}
",
    )?;
    Ok(composite_path)
}

const PROBE_MAIN_RS: &str = r#"//! Strict downstream probe verifying `md-tmpl` parity under pedantic + nursery lints.
#![forbid(unsafe_code)]
#![deny(warnings, missing_docs, clippy::all, clippy::pedantic, clippy::nursery)]

use std::str::FromStr;
use wgsl_tmpl::{ErrorKind, TargetDialect, Template};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

use shaders::composite::{
    self, BlendMode, ColorSpace, Dither, EntryPoint, MatrixLayout, Params, Scalar, Tile,
    WeslFeature,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Shared hoisted symbolic enum `shaders::BlendMode` — full `md-tmpl` API + `u32` roundtrip:
    assert_eq!(shaders::BlendMode::VARIANT_NAMES, &["Normal", "Multiply", "Screen"]);
    assert_eq!(shaders::BlendMode::ALL.len(), 3);
    assert_eq!(shaders::BlendMode::Multiply.as_str(), "Multiply");
    assert_eq!(shaders::BlendMode::Multiply.to_string(), "Multiply");
    assert_eq!(shaders::BlendMode::Multiply.get(), 1_u32);
    assert_eq!(u32::from(shaders::BlendMode::Screen), 2_u32);
    assert_eq!(shaders::BlendMode::try_from(2_u32)?, shaders::BlendMode::Screen);
    assert!(shaders::BlendMode::try_from(99_u32).is_err());
    assert_eq!(shaders::BlendMode::from_str("Multiply")?, shaders::BlendMode::Multiply);
    assert_eq!(shaders::BlendMode::from_str("screen")?, shaders::BlendMode::Screen);
    assert!(shaders::BlendMode::from_str("Overlay").unwrap_err().contains("Normal, Multiply, Screen"));

    // 2. Inline symbolic enum with `None` and case-distinct `FooBar` vs `Foobar`:
    assert_eq!(Dither::VARIANT_NAMES, &["None", "FooBar", "Foobar"]);
    assert_eq!(Dither::from_str("none")?, Dither::None);
    assert_eq!(Dither::from_str("FooBar")?, Dither::FooBar);
    assert_eq!(Dither::from_str("Foobar")?, Dither::Foobar);
    assert!(Dither::from_str("foobar").is_err(), "ambiguous case fold must require exact match");

    // 3. Consistent `md-tmpl` enum surface on `Scalar`, `Tile`, `EntryPoint`, and `WeslFeature`:
    assert_eq!(Scalar::VARIANT_NAMES, &["f32", "f16"]);
    assert_eq!(Scalar::from_str("f16")?, Scalar::F16);
    assert_eq!(Scalar::F16.to_string(), "f16");
    assert_eq!(Tile::VARIANT_NAMES, &["8", "16"]);
    assert_eq!(Tile::from_str("16")?, Tile::V16);
    assert_eq!(Tile::V16.as_str(), "16");
    assert_eq!(EntryPoint::VARIANT_NAMES, &["composite_main"]);
    assert_eq!(EntryPoint::from_str("composite_main")?, EntryPoint::CompositeMain);
    assert_eq!(EntryPoint::CompositeMain.to_string(), "composite_main");
    assert_eq!(WeslFeature::VARIANT_NAMES, &["HDR_OUTPUT"]);
    assert_eq!(WeslFeature::from_str("HDR_OUTPUT")?, WeslFeature::HdrOutput);
    assert_eq!(WeslFeature::HdrOutput.to_string(), "HDR_OUTPUT");

    // 4. Exported `consts:` constants + acronym/affix enums + const-only unit `Params`:
    assert_eq!(composite::MAX_PASSES, 4_u32);
    assert!((composite::RED_WEIGHT - 0.2126_f32).abs() < 1e-6);
    assert_eq!(composite::FALLBACK_BLEND, BlendMode::Normal);
    assert_eq!(composite::WORKING_SPACE, ColorSpace::LinearRgb);
    assert_eq!(ColorSpace::LinearRgb.as_str(), "LinearRGB");
    assert_eq!(ColorSpace::from_str("srgbtransfer")?, ColorSpace::SrgbTransfer);
    assert_eq!(MatrixLayout::VARIANT_NAMES, &["RowMajor", "ColMajor", "TileMajor"]);
    assert_eq!(MatrixLayout::TileMajor.get(), 2_u32);
    assert_eq!(shaders::const_only::STEPS, 4_u32);
    assert!((shaders::const_only::NORM - 8.0_f32).abs() < f32::EPSILON);
    let const_wgsl = shaders::const_only::Params::builder().build().expand()?;
    assert!(const_wgsl.contains("const NORM: f32 = 8.0f;"));

    // 5. `expand_into` appends cleanly:
    let params = Params::builder()
        .blend(BlendMode::Multiply)
        .dither(Dither::FooBar)
        .tile(Tile::V16)
        .build();
    let mut buf = String::from("// header\n");
    params.expand_into(&mut buf)?;
    assert!(buf.starts_with("// header\n"));
    assert!(buf.contains("const BLEND: u32 = 1u;"));
    assert!(buf.contains("const BLEND_MODE_MULTIPLY: u32 = 1u;"));
    assert!(buf.contains("0.001 * f32(DITHER)"));

    // 6. Live hot-reload from disk (body + `consts:` + comment edit succeeds; contract edits fail):
    let live_dir = std::env::args().nth(1).ok_or("missing live dir arg")?;
    let live_file = std::path::Path::new(&live_dir).join("composite.tmpl.wesl");
    let reloaded_ok = Template::from_file(&live_file)?;
    Params::validate_template(&reloaded_ok)?;
    let reloaded_src = params.expand_reloaded(&reloaded_ok)?;
    assert!(reloaded_src.contains("const MAX_PASSES: u32 = 8u;"), "{reloaded_src}");
    assert!(reloaded_src.contains("result * 0.25"), "{reloaded_src}");
    let reloaded_wesl = params.expand_reloaded_for(&reloaded_ok, TargetDialect::Wesl)?;
    assert!(reloaded_wesl.as_str().contains("const MAX_PASSES: u32 = 8u;"));

    for bad_name in [
        "mut/composite.tmpl.wesl",
        "other_name.tmpl.wesl",
        "slot_mut/composite.tmpl.wesl",
        "composite.tmpl.metal",
    ] {
        let bad_tmpl = Template::from_file(std::path::Path::new(&live_dir).join(bad_name))?;
        let bad_err = Params::validate_template(&bad_tmpl).unwrap_err();
        assert!(
            matches!(bad_err.kind(), ErrorKind::DeclarationsMutated { .. }),
            "expected DeclarationsMutated for {bad_name}, got {bad_err}"
        );
    }
    let broken_frag = reloaded_ok.include(
        "palette",
        "/*! ---\nname: palette\ndescription: broken\ntypes:\n  - BlendMode = enum(Normal, Multiply, Screen)\nconsts:\n  - LUMA_R = f32 := 0.2\n--- */\nconst _R: f32 = LUMA_R;\n//!endif\n",
    );
    assert!(matches!(
        Params::validate_template(&broken_frag).unwrap_err().kind(),
        ErrorKind::DanglingEndif
    ));
    Ok(())
}
"#;

#[test]
fn downstream_crate_strict_lints_enum_traits_consts_and_hot_reload() -> TestResult {
    let scratch = ScratchDir::create("downstream")?;
    let crate_root = scratch.path().join("probe");
    let shaders_dir = crate_root.join("shaders");
    let inc_dir = shaders_dir.join("include");
    let src_dir = crate_root.join("src");
    fs::create_dir_all(&inc_dir)?;
    fs::create_dir_all(&src_dir)?;

    let composite_path = write_probe_shaders(&shaders_dir, &inc_dir)?;
    let lint = lint_shader_dir(&shaders_dir);
    assert!(lint.is_ok(), "lint_shader_dir failed: {lint:?}");

    let wgsl_tmpl_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::write(
        crate_root.join("Cargo.toml"),
        format!(
            "[package]\n\
             name = \"md_parity_probe\"\n\
             version = \"0.1.0\"\n\
             edition = \"2024\"\n\n\
             [dependencies]\n\
             wgsl-tmpl = {{ path = {wgsl_tmpl_dir:?} }}\n\n\
             [build-dependencies]\n\
             wgsl-tmpl = {{ path = {wgsl_tmpl_dir:?} }}\n"
        ),
    )?;
    fs::write(
        crate_root.join("build.rs"),
        "fn main() {\n    wgsl_tmpl::build_support::embed_shader_dir(\"shaders\", \"shaders\").expect(\"embed\");\n}\n",
    )?;
    fs::write(src_dir.join("main.rs"), PROBE_MAIN_RS)?;

    // Prepare hot-reloaded files on disk (editing `consts:` and body math without recompiling!):
    let live_dir = scratch.path().join("live");
    fs::create_dir_all(&live_dir)?;
    let orig = fs::read_to_string(&composite_path)?;
    let edited_ok = orig
        .replace(
            "MAX_PASSES = u32 := 4",
            "MAX_PASSES = u32 := 8 # live tuned",
        )
        .replace("result * 0.5", "result * 0.25");
    fs::write(live_dir.join("composite.tmpl.wesl"), &edited_ok)?;

    // Mutated frontmatter contracts (variant change, name change, push-slot change, wrong dialect):
    let mutated = orig.replace(
        "DITHER = enum(None, FooBar, Foobar)",
        "DITHER = enum(None, FooBar, Foobar, BlueNoise)",
    );
    fs::create_dir_all(live_dir.join("mut"))?;
    fs::write(live_dir.join("mut/composite.tmpl.wesl"), &mutated)?;
    fs::write(
        live_dir.join("other_name.tmpl.wesl"),
        orig.replace("name: composite", "name: other_name"),
    )?;
    fs::create_dir_all(live_dir.join("slot_mut"))?;
    fs::write(
        live_dir.join("slot_mut/composite.tmpl.wesl"),
        orig.replace(
            "fallback: required",
            "fallback: required\nwebgpu-push-slot: @group(2) @binding(5)",
        ),
    )?;
    fs::write(
        live_dir.join("composite.tmpl.metal"),
        "/*! ---\nname: composite\ndescription: wrong lang\n--- */\nkernel void k() {}\n",
    )?;

    // Also test `Template::from_file` + `with_include_dir` directly and validate expanded WESL:
    let reloaded = Template::from_file(live_dir.join("composite.tmpl.wesl"))?
        .with_include_dir(&inc_dir)?
        .define_enum("BLEND", "Screen")
        .define_enum("DITHER", "None")
        .define_u32("TILE", 8);
    let mut wesl_buf = String::new();
    reloaded.expand_into(&mut wesl_buf)?;
    assert!(wesl_buf.contains("const BLEND: u32 = 2u;"), "{wesl_buf}");
    assert!(
        wesl_buf.contains("const MAX_PASSES: u32 = 8u;"),
        "{wesl_buf}"
    );
    assert!(wesl_buf.contains("@if(HDR_OUTPUT)"), "{wesl_buf}");
    validate_naga(&wesl_buf.replace("@if(HDR_OUTPUT)", ""))?;

    // Reject bare `.wgsl` and mismatched `name:` in `Template::from_file`:
    let plain_path = live_dir.join("plain.wgsl");
    fs::write(&plain_path, "fn main() {}\n")?;
    assert!(matches!(
        Template::from_file(&plain_path).unwrap_err().kind(),
        ErrorKind::NotATemplate
    ));
    let mismatch_path = live_dir.join("right_name.tmpl.wgsl");
    fs::write(
        &mismatch_path,
        "/*! ---\nname: wrong_name\ndescription: d\n--- */\nfn main() {}\n",
    )?;
    assert!(matches!(
        Template::from_file(&mismatch_path).unwrap_err().kind(),
        ErrorKind::NameMismatch { .. }
    ));

    // Compile and run the strict downstream crate with clippy pedantic + nursery + deny(warnings):
    let probe_target = scratch.path().join("target");
    let clippy_status = Command::new("cargo")
        .args(["clippy", "--offline", "-j", "2", "--", "-D", "warnings"])
        .current_dir(&crate_root)
        .env("CARGO_TARGET_DIR", &probe_target)
        .status()?;
    assert!(clippy_status.success(), "downstream clippy failed");

    let run_status = Command::new("cargo")
        .args(["run", "--offline", "-j", "2", "--"])
        .arg(&live_dir)
        .current_dir(&crate_root)
        .env("CARGO_TARGET_DIR", &probe_target)
        .status()?;
    assert!(run_status.success(), "downstream probe execution failed");

    Ok(())
}

#[test]
fn adversarial_parity_edge_case_regressions() -> TestResult {
    // 1. YAML comment edge cases: apostrophe in unquoted description, YAML `''` in single quotes,
    // bare `- # placeholder` list items, and `*/` inside quotes rejected.
    let yaml_src = "\
/*! ---
name: yaml_edge
description: Compute pixel's luma # trailing note stripped
consts:
  - # empty commented bullet
  - FAST = bool := false
  - TILE = u32 enum(16, 32, 64) := 64
--- */
//!if FAST || match TILE case 64u | 0x10u
const OUT: u32 = TILE;
//!else
const OUT: u32 = 0u;
//!endif
";
    let y_hdr = Header::parse("yaml_edge.tmpl.wgsl", yaml_src)?;
    assert_eq!(y_hdr.description(), Some("Compute pixel's luma"));
    validate_source("yaml_edge.tmpl.wgsl", yaml_src, &KnownFragments::new())?;
    let sq_esc = Header::parse(
        "sq.tmpl.wgsl",
        "/*! ---\nname: sq\ndescription: 'C:\\shaders\\' # comment\n--- */\nfn f() {}\n",
    )?;
    assert_eq!(sq_esc.description(), Some(r"C:\shaders\"));
    assert!(
        Header::parse(
            "q.tmpl.wgsl",
            "/*! ---\nname: q\ndescription: 'pixel's */ break'\n--- */\nfn f() {}\n"
        )
        .is_err()
    );

    // 2. WESL `@if(...)` rejects `consts:`, `types:` symbolic enums, and `<PREFIX>_<VARIANT>`:
    for cond_id in ["ENABLE_HDR", "BlendMode", "BLEND_MODE_NORMAL"] {
        let src = format!(
            "/*! ---\nname: w\ndescription: d\ntypes:\n  - BlendMode = enum(Normal, Multiply)\nconsts:\n  - ENABLE_HDR = bool := true\n--- */\nconst _HDR: bool = ENABLE_HDR;\n@if({cond_id}) fn f() {{}}\n"
        );
        let err = validate_source("w.tmpl.wesl", &src, &KnownFragments::new()).unwrap_err();
        assert!(
            matches!(err.kind(), ErrorKind::DeclarationInWeslCondAttr { .. }),
            "expected DeclarationInWeslCondAttr for `{cond_id}`, got {err}"
        );
    }

    // 3. Two included fragments declaring incompatible `BlendMode` fail with `ConflictingDeclaration`:
    let frag_a = "/*! ---\nname: fa\ndescription: a\ntypes:\n  - BlendMode = enum(Normal, Multiply)\n--- */\nconst A: u32 = BLEND_MODE_MULTIPLY;\n";
    let frag_b = "/*! ---\nname: fb\ndescription: b\ntypes:\n  - BlendMode = enum(Normal, Screen)\n--- */\nconst B: u32 = BLEND_MODE_SCREEN;\n";
    let root_ab =
        "/*! ---\nname: r\ndescription: r\n--- */\n//!include \"fa\"\n//!include \"fb\"\n";
    let ab_err = Template::new(root_ab)
        .include("fa", frag_a)
        .include("fb", frag_b)
        .expand()
        .unwrap_err();
    assert!(matches!(
        ab_err.kind(),
        ErrorKind::ConflictingDeclaration { name, .. } if name == "BlendMode"
    ));

    // 4. `requires: - const` satisfied by `consts:` and generated symbolic enum consts:
    let need_const = "/*! ---\nname: nc\ndescription: d\nrequires:\n  - const MAX_TAPS\n  - const MODE_FAST\n--- */\nfn use_c() -> u32 { return MAX_TAPS + MODE_FAST; }\n";
    let has_const = "/*! ---\nname: hc\ndescription: d\ntypes:\n  - Mode = enum(Fast, Slow)\nconsts:\n  - MAX_TAPS = u32 := 4\n--- */\n//!include \"nc\"\n";
    let kf = KnownFragments::parse([("nc.tmpl.wgsl", need_const)])?;
    validate_source("hc.tmpl.wgsl", has_const, &kf)?;

    // 5. Order-independent `bind_test_point` on cross-template symbolic enum BEFORE `.include`:
    let pal = "/*! ---\nname: 3d_pal\ndescription: d\ntypes:\n  - Op = enum(Add, Sub)\n--- */\n";
    let usr = "/*! ---\nname: u\ndescription: d\nparams:\n  - OP = ./3d_pal.Op\ntest-matrix:\n  - { OP: Sub }\n--- */\nconst X: u32 = OP;\n";
    let pal_kf = KnownFragments::parse([("3d_pal.tmpl.wgsl", pal)])?;
    let usr_hdr = Header::parse_with_known(
        "u.tmpl.wgsl",
        usr,
        &core::iter::once((
            "3d_pal".to_owned(),
            pal_kf.get("3d_pal").cloned().ok_or("missing")?,
        ))
        .collect(),
    )?;
    let out = Template::new(usr)
        .bind_test_point(usr_hdr.test_matrix.first().ok_or("missing pt")?)
        .include("3d_pal", pal)
        .expand()?;
    assert!(out.contains("const OP: u32 = 1u;"), "{out}");

    // 6. `consts:` cannot reference `params:`, cannot coerce across distinct named enums,
    // reserved variant raises `ReservedName`, qualified `Mode.Fast` hints bare `Fast`, `1.0` raises `UnknownParamType`:
    assert!(Header::parse(
        "c1.tmpl.wgsl",
        "/*! ---\nname: c1\ndescription: d\nparams:\n  - S = u32 := 2\nconsts:\n  - C = u32 := S\n--- */\n"
    ).is_err());
    assert!(matches!(
        Header::parse(
            "c2.tmpl.wgsl",
            "/*! ---\nname: c2\ndescription: d\ntypes:\n  - Dither = enum(Ordered, None)\n  - Filter = enum(None, Linear)\nconsts:\n  - D = Dither := None\nparams:\n  - F = Filter := D\n--- */\n"
        ).unwrap_err().kind(),
        ErrorKind::InvalidDefault { .. }
    ));
    assert!(matches!(
        Header::parse(
            "c3.tmpl.wgsl",
            "/*! ---\nname: c3\ndescription: d\ntypes:\n  - Mode = enum(Normal, Default)\n--- */\n"
        ).unwrap_err().kind(),
        ErrorKind::ReservedName { name } if name == "Default"
    ));
    assert!(
        Header::parse(
            "c4.tmpl.wgsl",
            "/*! ---\nname: c4\ndescription: d\ntypes:\n  - Mode = enum(Fast, Slow)\nparams:\n  - M = Mode := Mode.Fast\n--- */\n"
        )
        .unwrap_err()
        .to_string()
        .contains("bare variant `Fast`")
    );
    assert!(matches!(
        Header::parse(
            "c5.tmpl.wgsl",
            "/*! ---\nname: c5\ndescription: d\nparams:\n  - X = 1.0\n--- */\n"
        )
        .unwrap_err()
        .kind(),
        ErrorKind::UnknownParamType { .. }
    ));

    // 7. MSL `CachedShader::fingerprint_128` matches `source_fingerprint_128_for(..., Msl)`:
    let msl_src = "/*! ---\nname: mc\ndescription: d\n--- */\n#include <metal_stdlib>\nconstant char* s = \"a // b\";\n";
    let cached = Template::new(msl_src).expand_cached_for(TargetDialect::Msl)?;
    assert_eq!(
        cached.fingerprint_128(),
        wgsl_tmpl::source_fingerprint_128_for(cached.as_str(), TargetDialect::Msl)
    );

    // 8. Codegen rejects collisions between imported symbolic enums, `EntryPoint`, and `u32 enum`:
    let scratch = ScratchDir::create("clash")?;
    let sdir = scratch.path().join("s");
    let idir = sdir.join("include");
    let odir = scratch.path().join("o");
    fs::create_dir_all(&idir)?;
    fs::create_dir_all(&odir)?;
    fs::write(
        idir.join("p.tmpl.wgsl"),
        "/*! ---\nname: p\ndescription: d\ntypes:\n  - EntryPoint = enum(Vert, Frag)\n  - Mode = enum(Fast, Slow)\n--- */\n",
    )?;
    fs::write(
        sdir.join("k.tmpl.wgsl"),
        "/*! ---\nname: k\ndescription: d\nconsts:\n  - EP = p.EntryPoint := Vert\n--- */\nconst X: u32 = EP;\n",
    )?;
    let ep_err = wgsl_tmpl::build_support::embed_shader_dir_to(&sdir, "m", &odir).unwrap_err();
    assert!(matches!(ep_err.kind(), ErrorKind::ReservedRustName { .. }));

    fs::write(
        sdir.join("k.tmpl.wgsl"),
        "/*! ---\nname: k\ndescription: d\nparams:\n  - MODE = u32 enum(1, 2) := 1\n  - Z_OP = p.Mode := Fast\ntest-matrix:\n  - { MODE: 1, Z_OP: Fast }\n--- */\nconst X: u32 = MODE + Z_OP;\n",
    )?;
    let fc_err = wgsl_tmpl::build_support::embed_shader_dir_to(&sdir, "m", &odir).unwrap_err();
    assert!(matches!(fc_err.kind(), ErrorKind::FieldCollision { field, .. } if field == "Mode"));

    Ok(())
}
