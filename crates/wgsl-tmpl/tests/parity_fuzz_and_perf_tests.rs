// verification-level: V1
//! Comprehensive verification of:
//! 1. Guarded match arms (`//!case A | B && COND`) and single-arm inline `//!match X case A [&& COND]`.
//! 2. Checked compile-time arithmetic/boolean constant expressions across `consts:`, `params:`,
//!    `overrides:`, `test-defaults:`, and `test-matrix:` (plus overflow/div-by-zero rejection).
//! 3. Short-circuiting `&&` / `||` and inactive-branch guarded division safety.
//! 4. Constrained & symbolic-enum `overrides:`, `EmbedConfig::with_param_derives` (`serde_json`
//!    round-trip), and `embed_shader_file_to_with_config` under strict pedantic/nursery lints.
//! 5. Levenshtein `"did you mean"` and `//!case _` diagnostic hints.
//! 6. `CompiledTemplate`, zero-copy `expand_into` (with error rollback), `source_hash`, and
//!    `ReloadCache` (`mtime` hits, content-hash hits, sibling include invalidation, LRU eviction).
//! 7. 600-case deterministic structure-aware differential parity sweep + `naga` validation and
//!    400-case adversarial mutation zero-panic sweep.

use core::fmt::Write as _;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

use wgsl_tmpl::{
    CompiledTemplate, ErrorKind, ExpansionCache, KnownFragments, ReloadCache, TargetDialect,
    Template, WgslType,
    build_support::{
        EmbedConfig, PrecompiledPointsMode, embed_shader_dir_to_with_config,
        embed_shader_file_to_with_config,
    },
    validate_source,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn err_of<T: core::fmt::Debug>(res: Result<T, wgsl_tmpl::Error>) -> wgsl_tmpl::Error {
    match res {
        Ok(v) => {
            assert!(format!("{v:?}").is_empty(), "expected Err, got {v:?}");
            unreachable_err()
        }
        Err(e) => e,
    }
}

fn unreachable_err() -> wgsl_tmpl::Error {
    wgsl_tmpl::Error::new("test", 0, ErrorKind::MissingHeader)
}

const TOTAL_DIFFERENTIAL_CASES: usize = 600;
const TOTAL_MUTATION_CASES: usize = 400;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Result<Self, std::io::Error> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("wgsl_tmpl_pfp_{}_{tag}_{id}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            assert!(
                !self.0.exists(),
                "failed cleaning temp dir {}: {err}",
                self.0.display()
            );
        }
    }
}

fn validate_wgsl_naga(wgsl: &str) -> TestResult {
    let module = naga::front::wgsl::parse_str(wgsl)?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let _info = validator.validate(&module)?;
    Ok(())
}

#[test]
fn guarded_case_and_single_arm_inline_match_parity() -> TestResult {
    let src = concat!(
        "/*! ---\n",
        "name: guarded\n",
        "description: Guarded case arms and single-arm inline match\n",
        "types:\n",
        "  - Scalar = enum(f32, f16) := f32\n",
        "  - Mode = enum(Fast, Balanced, Exact)\n",
        "params:\n",
        "  - MODE = Mode := Balanced\n",
        "  - TILE = u32 enum(32, 64, 128) := 64\n",
        "  - SUBGROUP = bool := false\n",
        "--- */\n",
        "fn eval(x: Scalar) -> Scalar {\n",
        "//!match Scalar\n",
        "//!case f16 && SUBGROUP && TILE >= 64\n",
        "    let path = 1u;\n",
        "//!case f16\n",
        "    let path = 2u;\n",
        "//!case f32 && match MODE case Fast | Balanced\n",
        "    let path = 3u;\n",
        "//!case f32\n",
        "    let path = 4u;\n",
        "//!endmatch\n",
        "//!match MODE case Exact && TILE == 128\n",
        "    let bonus = 10u;\n",
        "//!else\n",
        "    let bonus = 0u;\n",
        "//!endmatch\n",
        "//!match TILE case 64 | 128\n",
        "    let wide = 1u;\n",
        "//!endmatch\n",
        "    let _sum = path + bonus + wide;\n",
        "    return x;\n",
        "}\n",
        "@compute @workgroup_size(TILE) fn main() { let _v = eval(Scalar(1.0)); }\n",
    );
    validate_source("guarded.tmpl.wgsl", src, &KnownFragments::new())?;
    let compiled = CompiledTemplate::compile(&Template::new(src))?;

    let c1 = compiled
        .bind()
        .define_type("Scalar", WgslType::F16)
        .define_enum("MODE", "Fast")
        .define_u32("TILE", 64)
        .define_bool("SUBGROUP", true)
        .expand()?;
    assert!(
        c1.contains("let path = 1u;")
            && c1.contains("let bonus = 0u;")
            && c1.contains("let wide = 1u;")
    );
    validate_wgsl_naga(&c1)?;

    let c2 = compiled
        .bind()
        .define_type("Scalar", WgslType::F16)
        .define_enum("MODE", "Fast")
        .define_u32("TILE", 32)
        .define_bool("SUBGROUP", true)
        .expand()?;
    assert!(c2.contains("let path = 2u;") && !c2.contains("let wide = 1u;"));

    let c4 = compiled
        .bind()
        .define_type("Scalar", WgslType::F32)
        .define_enum("MODE", "Exact")
        .define_u32("TILE", 128)
        .define_bool("SUBGROUP", false)
        .expand()?;
    assert!(
        c4.contains("let path = 4u;")
            && c4.contains("let bonus = 10u;")
            && c4.contains("let wide = 1u;")
    );
    validate_wgsl_naga(&c4)?;

    // Guarded arm alone does NOT satisfy exhaustiveness — prevents silent missing fallback!
    let non_exhaustive = concat!(
        "/*! ---\nname: ne\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - FAST = bool := true\n--- */\n",
        "//!match Scalar\n//!case f16 && FAST\nalias A = f16;\n//!case f32\nalias A = f32;\n//!endmatch\n",
    );
    let err = err_of(validate_source(
        "ne.tmpl.wgsl",
        non_exhaustive,
        &KnownFragments::new(),
    ));
    assert!(
        matches!(err.kind(), ErrorKind::NonExhaustiveMatch { missing, .. } if missing == "f16"),
        "unexpected error: {err}"
    );

    // Unguarded arm BEFORE guarded arm for same variant fails as DuplicateMatchVariant.
    let dup_after_unguarded = concat!(
        "/*! ---\nname: du\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - FAST = bool := true\n--- */\n",
        "//!match Scalar\n//!case f16\nalias A = f16;\n//!case f16 && FAST\nalias A = f16;\n//!case f32\nalias A = f32;\n//!endmatch\n",
    );
    let err = err_of(validate_source(
        "du.tmpl.wgsl",
        dup_after_unguarded,
        &KnownFragments::new(),
    ));
    assert!(matches!(
        err.kind(),
        ErrorKind::DuplicateMatchVariant { .. }
    ));

    // Dead guarded arm (`//!case f16 && match Scalar case f32`) rejected as UnreachableBranch.
    let dead_guard = concat!(
        "/*! ---\nname: dg\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n",
        "//!match Scalar\n//!case f16 && match Scalar case f32\nalias A = f16;\n//!case f16\nalias A = f16;\n//!case f32\nalias A = f32;\n//!endmatch\n",
    );
    let err = err_of(validate_source(
        "dg.tmpl.wgsl",
        dead_guard,
        &KnownFragments::new(),
    ));
    assert!(
        matches!(err.kind(), ErrorKind::UnreachableBranch { .. }),
        "expected UnreachableBranch, got {err}"
    );

    // Inline match covering all variants with unguarded `case` rejects dead `//!else`.
    let dead_inline_else = concat!(
        "/*! ---\nname: di\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n",
        "//!match Scalar case f32 | f16\nalias A = Scalar;\n//!else\nalias A = f32;\n//!endmatch\n",
    );
    let err = err_of(validate_source(
        "di.tmpl.wgsl",
        dead_inline_else,
        &KnownFragments::new(),
    ));
    assert!(matches!(err.kind(), ErrorKind::UnreachableBranch { .. }));
    Ok(())
}

#[test]
fn checked_const_expressions_and_short_circuit_division() -> TestResult {
    let math_frag = concat!(
        "/*! ---\n",
        "name: math_consts\n",
        "description: Shared constants\n",
        "consts:\n",
        "  - NORM = f32 := 16.0\n",
        "  - BASE_TILE = u32 := 8\n",
        "--- */\n",
        "fn get_norm() -> f32 { return NORM + f32(BASE_TILE); }\n",
    );
    let kernel = concat!(
        "/*! ---\n",
        "name: expr_kernel\n",
        "description: Checked compile-time expressions\n",
        "types:\n",
        "  - Mode = enum(Soft, Sharp)\n",
        "consts:\n",
        "  - MODE = Mode := Soft\n",
        "  - TILE_X = u32 := math_consts.BASE_TILE * 2\n",
        "  - TILE_Y = u32 := (TILE_X + 3) / 4 * 4\n",
        "  - TOTAL = u32 := TILE_X * TILE_Y\n",
        "  - INV_NORM = f32 := 1.0 / math_consts.NORM + 2.0 * 1.0e-3\n",
        "  - NEG_OFFSET = i32 := (-2147483648) + 2147483640\n",
        "  - POS_OFFSET = i32 := -NEG_OFFSET\n",
        "  - IS_LARGE = bool := TOTAL >= 256 && MODE == Soft\n",
        "params:\n",
        "  - WORKGROUP = u32(64..=512) := TOTAL / 2\n",
        "  - DENOM = u32 := 0\n",
        "overrides:\n",
        "  - @id(0) GAIN = f32(0.0..=1.0) := 1.0 / math_consts.NORM * 4.0\n",
        "test-matrix:\n",
        "  - { WORKGROUP: TOTAL / 4, DENOM: 0 }\n",
        "  - { WORKGROUP: TOTAL, DENOM: 4 }\n",
        "--- */\n",
        "//!assert IS_LARGE : \"expected TOTAL={{TOTAL}} >= 256\"\n",
        "//!assert DENOM == 0 || TOTAL % DENOM == 0 : \"must divide\"\n",
        "//!include \"math_consts\"\n",
        "@compute @workgroup_size(WORKGROUP) fn main() {\n",
        "//!if DENOM != 0 && TOTAL / DENOM >= 16\n",
        "    let ratio = TOTAL / DENOM;\n",
        "//!else\n",
        "    let ratio = 0u;\n",
        "//!endif\n",
        "    let _acc = get_norm() + INV_NORM * GAIN + f32(POS_OFFSET) + f32(ratio) + f32(MODE);\n",
        "}\n",
    );
    let tmpl = Template::new(kernel).include("math_consts", math_frag);
    let expanded_zero = tmpl.expand()?;
    assert!(expanded_zero.contains("const TILE_X: u32 = 16u;"));
    assert!(expanded_zero.contains("const TILE_Y: u32 = 16u;"));
    assert!(expanded_zero.contains("const TOTAL: u32 = 256u;"));
    assert!(expanded_zero.contains("const POS_OFFSET: i32 = 8i;"));
    assert!(expanded_zero.contains("const IS_LARGE: bool = true;"));
    assert!(expanded_zero.contains("const WORKGROUP: u32 = 128u;"));
    assert!(expanded_zero.contains("@id(0) override GAIN: f32 = 0.25f;"));
    assert!(expanded_zero.contains("let ratio = 0u;"));
    validate_wgsl_naga(&expanded_zero)?;

    let expanded_four = tmpl.define_u32("DENOM", 4).expand()?;
    assert!(expanded_four.contains("let ratio = TOTAL / DENOM;"));
    validate_wgsl_naga(&expanded_four)?;

    // Every arithmetic overflow, underflow, division-by-zero, float overflow, and illegal ref fails loudly!
    let bad_exprs = [
        ("C = u32 := 4294967295 + 1", "overflow"),
        ("C = u32 := 4 - 5", "underflow"),
        ("C = u32 := 100000 * 100000", "overflow"),
        ("C = u32 := -(1)", "negate"),
        ("C = u32 := -1", "not a valid u32"),
        ("C = u32 := 16 / 0", "division by zero"),
        ("C = u32 := 16 % 0", "remainder by zero"),
        ("MIN = i32 := -2147483648\n  - C = i32 := -MIN", "overflow"),
        (
            "MIN = i32 := -2147483648\n  - C = i32 := MIN / -1",
            "overflow",
        ),
        ("C = f32 := 1.0 / 0.0", "division by zero"),
        ("C = f32 := 1.0e30 * 1.0e30", "non-finite"),
        ("C = f16 := 40000.0 + 40000.0", "outside finite `f16` range"),
        ("C = u32(1..=16) := 8 * 4", "1..=16"),
    ];
    for (decl, expected_substr) in bad_exprs {
        let bad = format!(
            "/*! ---\nname: bad\ndescription: b\nconsts:\n  - {decl}\n--- */\nconst X: u32 = 1u;\n"
        );
        let err = err_of(wgsl_tmpl::Header::parse("bad.tmpl.wgsl", &bad));
        let msg = err.to_string();
        assert!(
            msg.contains(expected_substr),
            "expected {expected_substr:?} in error for `{decl}`, got: {msg}"
        );
    }

    // Deep parenthesis nesting (> 64) rejects cleanly without stack overflow.
    let deep = format!(
        "/*! ---\nname: d\ndescription: d\nconsts:\n  - C = u32 := {}1{}\n--- */\n",
        "(".repeat(80),
        ")".repeat(80)
    );
    let err = err_of(wgsl_tmpl::Header::parse("d.tmpl.wgsl", &deep));
    assert!(err.to_string().contains("maximum nesting depth"));
    Ok(())
}

#[test]
fn levenshtein_typo_and_wildcard_hints_are_actionable() {
    let bad_section = "/*! ---\nname: s\ndescription: d\nparmas:\n  - N = u32 := 1\n--- */\n";
    let msg = err_of(wgsl_tmpl::Header::parse("s.tmpl.wgsl", bad_section)).to_string();
    assert!(msg.contains("did you mean `params`?"), "got: {msg}");

    let bad_scalar = "/*! ---\nname: s\ndescription: d\nparams:\n  - N = u23 := 1\n--- */\n";
    let msg = err_of(wgsl_tmpl::Header::parse("s.tmpl.wgsl", bad_scalar)).to_string();
    assert!(msg.contains("did you mean `u32`?"), "got: {msg}");

    let bad_vec =
        "/*! ---\nname: s\ndescription: d\ntypes:\n  - V = enum(vec4f, vec4<f16>)\n--- */\n";
    let msg = err_of(wgsl_tmpl::Header::parse("s.tmpl.wgsl", bad_vec)).to_string();
    assert!(msg.contains("did you mean `vec4<f32>`?"), "got: {msg}");

    let bad_dir = "/*! ---\nname: s\ndescription: d\nparams:\n  - FLAG = bool := true\n--- */\n//!if FLAG\n//!endfi\n";
    let msg = err_of(Template::new(bad_dir).expand()).to_string();
    assert!(msg.contains("did you mean `//!endif`?"), "got: {msg}");

    let wildcard_case = "/*! ---\nname: s\ndescription: d\ntypes:\n  - Mode = enum(Soft, Hard)\nparams:\n  - M = Mode := Soft\n--- */\n//!match M\n//!case Soft\nconst X: u32 = 1u;\n//!case _\nconst X: u32 = 2u;\n//!endmatch\n";
    let msg = err_of(Template::new(wildcard_case).expand()).to_string();
    assert!(msg.contains("//!else"), "got: {msg}");

    let bad_binding = "/*! ---\nname: s\ndescription: d\nparams:\n  - WORKGROUP_SIZE = u32 := 64\n--- */\n@compute @workgroup_size(WORKGROUP_SIZE) fn main() {}\n";
    let msg = err_of(
        Template::new(bad_binding)
            .define_u32("WORKGROUP_SZIE", 64)
            .expand(),
    )
    .to_string();
    assert!(msg.contains("did you mean `WORKGROUP_SIZE`?"), "got: {msg}");

    let bad_variant = "/*! ---\nname: s\ndescription: d\ntypes:\n  - Blend = enum(Normal, Multiply, Screen)\nparams:\n  - B = Blend := Normal\n--- */\nconst X: u32 = B;\n";
    let msg = err_of(
        Template::new(bad_variant)
            .define_enum("B", "Multply")
            .expand(),
    )
    .to_string();
    assert!(msg.contains("did you mean `Multiply`?"), "got: {msg}");

    let bad_inc = "/*! ---\nname: s\ndescription: d\n--- */\n//!include \"color_space\"\n";
    let frag = "/*! ---\nname: colour_space\ndescription: d\n--- */\nfn ok() {}\n";
    let msg = err_of(
        Template::new(bad_inc)
            .include("colour_space", frag)
            .expand(),
    )
    .to_string();
    assert!(msg.contains("did you mean `colour_space`?"), "got: {msg}");
}

#[test]
fn constrained_overrides_param_derives_serde_single_file_and_reload_cache_e2e() -> TestResult {
    let root = TempDir::new("e2e_serde_ov_reload")?;
    let shaders_dir = root.path().join("shaders");
    let inc_dir = shaders_dir.join("include");
    let single_dir = root.path().join("single");
    let live_dir = root.path().join("live");
    let live_inc = live_dir.join("include");
    let probe_dir = root.path().join("probe");
    for d in [&inc_dir, &single_dir, &live_inc, &probe_dir.join("src")] {
        fs::create_dir_all(d)?;
    }

    let palette_src = concat!(
        "/*! ---\n",
        "name: palette\n",
        "description: Shared blend enum and constants\n",
        "types:\n",
        "  - BlendMode = enum(Normal, Multiply, Screen)\n",
        "consts:\n",
        "  - BASE_EXPOSURE = f32 := 2.0\n",
        "  - HALF_EXPOSURE = f32 := BASE_EXPOSURE / 2.0\n",
        "--- */\n",
        "fn apply_blend(mode: u32, v: f32) -> f32 {\n",
        "    if (mode == BLEND_MODE_MULTIPLY) { return v * HALF_EXPOSURE; }\n",
        "    if (mode == BLEND_MODE_SCREEN) { return 1.0 - (1.0 - v) * HALF_EXPOSURE; }\n",
        "    return v;\n",
        "}\n",
    );
    let tonemap_src = concat!(
        "/*! ---\n",
        "name: tonemap\n",
        "description: Tonemapper with constrained overrides and serde params\n",
        "types:\n",
        "  - Scalar = enum(f32, f16) := f32\n",
        "consts:\n",
        "  - INV_EXPOSURE = f32 := 1.0 / palette.BASE_EXPOSURE\n",
        "params:\n",
        "  - TILE = u32 enum(64, 128) := 64\n",
        "  - CURVE = enum(Linear, Aces, Agx) := Aces\n",
        "overrides:\n",
        "  - @id(0) BLEND = palette.BlendMode := Normal\n",
        "  - @id(1) QUALITY = enum(Low, High) := High\n",
        "  - @id(2) SUB_SAMPLES = u32 enum(1, 2, 4) := 2\n",
        "  - @id(3) GAIN = f32(0.25..=4.0) := INV_EXPOSURE * 2.0\n",
        "  - @id(4) BIAS = f16(-1.0..1.0) := 0.0\n",
        "test-matrix:\n",
        "  - { Scalar: f32, TILE: 64, CURVE: Linear }\n",
        "  - { Scalar: f16, TILE: 128, CURVE: Agx }\n",
        "--- */\n",
        "//!include \"palette\"\n",
        "@group(0) @binding(0) var<storage, read_write> buf: array<Scalar>;\n",
        "@compute @workgroup_size(TILE)\n",
        "fn cs_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {\n",
        "//!match CURVE case Aces | Agx && TILE >= 64\n",
        "    let k = 1.2f;\n",
        "//!else\n",
        "    let k = 1.0f;\n",
        "//!endmatch\n",
        "    let q = select(0.5f, 1.0f, QUALITY == QUALITY_HIGH) * f32(SUB_SAMPLES);\n",
        "    let v = apply_blend(BLEND, f32(buf[gid.x]) * GAIN * k * q + f32(BIAS) + INV_EXPOSURE);\n",
        "    buf[gid.x] = Scalar(v);\n",
        "}\n",
    );
    let solo_src = concat!(
        "/*! ---\n",
        "name: solo_blit\n",
        "description: Standalone single-file WESL shader\n",
        "params:\n",
        "  - GAMMA = f32(1.0..=3.0) := 2.2\n",
        "test-matrix:\n",
        "  - { GAMMA: 2.2 }\n",
        "--- */\n",
        "@if(hdr_output)\n",
        "const HDR_SCALE: f32 = 2.0f;\n",
        "@else\n",
        "const HDR_SCALE: f32 = 1.0f;\n",
        "@fragment fn fs_main() -> @location(0) vec4<f32> {\n",
        "    return vec4<f32>(GAMMA * HDR_SCALE);\n",
        "}\n",
    );

    fs::write(inc_dir.join("palette.tmpl.wgsl"), palette_src)?;
    fs::write(shaders_dir.join("tonemap.tmpl.wgsl"), tonemap_src)?;
    fs::write(single_dir.join("solo_blit.tmpl.wesl"), solo_src)?;
    fs::write(live_inc.join("palette.tmpl.wgsl"), palette_src)?;
    let live_tonemap = live_dir.join("tonemap.tmpl.wgsl");
    fs::write(&live_tonemap, tonemap_src)?;

    // Compile-test both directory and single-file modules with `serde` derives under pedantic+nursery!
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_gen = probe_dir.join("gen");
    fs::create_dir_all(&out_gen)?;
    let cfg = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy)
        .with_param_derives([
            "::serde::Serialize",
            "::serde::Deserialize",
            "PartialOrd",
            "Ord",
            "Default",
        ])
        .with_param_derives(["::serde::Serialize"]);
    let dir_rs = embed_shader_dir_to_with_config(&shaders_dir, "shaders", &out_gen, cfg.clone())?;
    let solo_rs = embed_shader_file_to_with_config(
        single_dir.join("solo_blit.tmpl.wesl"),
        "solo",
        &out_gen,
        cfg,
    )?;
    assert!(dir_rs.exists() && solo_rs.exists());

    // Copy serde + serde_json path resolution from workspace Cargo.lock via offline patch-free Cargo.toml:
    let cargo_toml = format!(
        "[package]\nname = \"ov_serde_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
         [dependencies]\n\
         wgsl-tmpl = {{ path = {:?} }}\n\
         serde = {{ version = \"1\", features = [\"derive\"] }}\n\
         serde_json = \"1\"\n",
        crate_dir.display().to_string(),
    );
    fs::write(probe_dir.join("Cargo.toml"), cargo_toml)?;

    let main_rs = format!(
        "#![deny(warnings, missing_docs, clippy::all, clippy::pedantic, clippy::nursery)]\n\
         //! Strict downstream probe for constrained overrides, serde derives, and ReloadCache.\n\
         include!({dir_rs:?});\n\
         include!({solo_rs:?});\n\
         fn main() {{\n\
             let p = shaders::tonemap::Params::builder()\n\
                 .scalar(shaders::tonemap::Scalar::F16)\n\
                 .tile(shaders::tonemap::Tile::V128)\n\
                 .curve(shaders::tonemap::Curve::Agx)\n\
                 .build();\n\
             let json = serde_json::to_string(&p).expect(\"serialize Params\");\n\
             let p2: shaders::tonemap::Params = serde_json::from_str(&json).expect(\"deserialize Params\");\n\
             assert_eq!(p, p2);\n\
             assert!((shaders::tonemap::INV_EXPOSURE - 0.5).abs() < 1e-6);\n\
             assert!((shaders::tonemap::bounds::GAIN_MIN - 0.25).abs() < 1e-6);\n\
             assert!((shaders::tonemap::bounds::GAIN_MAX - 4.0).abs() < 1e-6);\n\
             let ov = shaders::tonemap::Overrides::new();\n\
             assert!(ov.is_empty() && ov.is_valid());\n\
             let ov = ov\n\
                 .blend(shaders::BlendMode::Screen)\n\
                 .quality(shaders::tonemap::Quality::Low)\n\
                 .sub_samples(shaders::tonemap::SubSamples::V4)\n\
                 .gain(2.5)\n\
                 .bias(-0.5);\n\
             assert!(!ov.is_empty() && ov.is_valid());\n\
             let ov_json = serde_json::to_string(&ov).expect(\"serialize Overrides\");\n\
             let ov2: shaders::tonemap::Overrides = serde_json::from_str(&ov_json).expect(\"deserialize Overrides\");\n\
             assert_eq!(ov.try_to_wgpu_constants().expect(\"valid wgpu\"), ov2.try_to_wgpu_constants().expect(\"valid\"));\n\
             let bad_gain = ov.gain(9.0);\n\
             assert!(!bad_gain.is_valid());\n\
             assert!(bad_gain.try_to_wgpu_constants().is_err());\n\
             let bad_bias = ov.bias(1.0); // exclusive upper bound `-1.0..1.0`!\n\
             assert!(!bad_bias.is_valid());\n\
             assert!(bad_bias.try_to_id_values().is_err());\n\
             let bad_nan = ov.gain(f32::NAN);\n\
             assert!(!bad_nan.is_valid() && bad_nan.try_to_wgpu_constants().is_err());\n\
             let ep_json = serde_json::to_string(&shaders::tonemap::EntryPoint::CsTonemap).expect(\"ep\");\n\
             let ep: shaders::tonemap::EntryPoint = serde_json::from_str(&ep_json).expect(\"de ep\");\n\
             assert_eq!(ep, shaders::tonemap::EntryPoint::CsTonemap);\n\
             let wf_json = serde_json::to_string(&solo::solo_blit::WeslFeature::HdrOutput).expect(\"wf\");\n\
             let wf: solo::solo_blit::WeslFeature = serde_json::from_str(&wf_json).expect(\"de wf\");\n\
             assert_eq!(wf, solo::solo_blit::WeslFeature::HdrOutput);\n\
             let mut buf = String::from(\"// header\\n\");\n\
             p.expand_into(&mut buf).expect(\"expand_into\");\n\
             assert!(buf.starts_with(\"// header\\n\") && buf.contains(\"let k = 1.2f;\"));\n\
             let live_path = std::env::args().nth(1).expect(\"live path\");\n\
             let cache = wgsl_tmpl::ReloadCache::new(2);\n\
             let s1 = p.expand_file_in(&live_path, &cache).expect(\"cold load\");\n\
             let s2 = p.expand_file_in(&live_path, &cache).expect(\"mtime hit\");\n\
             assert_eq!(s1, s2);\n\
             assert_eq!(cache.stats().misses, 1);\n\
             assert_eq!(cache.stats().mtime_hits, 1);\n\
         }}\n",
        dir_rs = dir_rs.display().to_string(),
        solo_rs = solo_rs.display().to_string(),
    );
    fs::write(probe_dir.join("src/main.rs"), main_rs)?;

    let status = Command::new("cargo")
        .arg("run")
        .arg("--offline")
        .arg("--quiet")
        .arg("--manifest-path")
        .arg(probe_dir.join("Cargo.toml"))
        .arg("--")
        .arg(&live_tonemap)
        .env("CARGO_TARGET_DIR", root.path().join("target"))
        .status()?;
    assert!(status.success(), "downstream probe failed");

    // Test ReloadCache hash_hits (no-op save), live edits, include edits, contract mutations, & LRU!
    let cache = ReloadCache::new(2);
    let r1 = cache.load(&live_tonemap)?;
    let r2 = cache.load(&live_tonemap)?;
    assert_eq!(r1.source_hash(), r2.source_hash());
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().mtime_hits, 1);

    // Wait briefly so mtime advances, rewrite IDENTICAL content -> `hash_hits == 1`, zero recompile!
    thread::sleep(Duration::from_millis(15));
    fs::write(&live_tonemap, tonemap_src)?;
    assert_eq!(cache.load(&live_tonemap)?.source_hash(), r1.source_hash());
    assert_eq!((cache.stats().hash_hits, cache.stats().misses), (1, 1));

    // Edit sibling fragment `include/palette.tmpl.wgsl` -> automatically invalidates & recompiles!
    thread::sleep(Duration::from_millis(15));
    let edited_palette = palette_src.replace("return v;", "return v * 0.99f;");
    fs::write(live_inc.join("palette.tmpl.wgsl"), &edited_palette)?;
    let r4 = cache.load(&live_tonemap)?;
    assert_ne!(r4.source_hash(), r1.source_hash());
    assert_eq!(cache.stats().misses, 2);
    let rendered = r4.compiled().bind().expand()?;
    assert!(rendered.contains("return v * 0.99f;"));
    validate_wgsl_naga(&rendered)?;

    // Override constraint mutation fails hot-reload contract validation loudly!
    let expected = Template::new(tonemap_src).include("palette", palette_src);
    let mutated_ov = tonemap_src.replace("GAIN = f32(0.25..=4.0)", "GAIN = f32(0.5..=4.0)");
    let candidate = Template::new(mutated_ov).include("palette", palette_src);
    let err = err_of(candidate.validate_against(&expected));
    assert!(matches!(err.kind(), ErrorKind::DeclarationsMutated { .. }));

    // LRU eviction at capacity 2 + error rollback on `expand_into`:
    let p_a = live_dir.join("a.tmpl.wgsl");
    let p_b = live_dir.join("b.tmpl.wgsl");
    fs::write(
        &p_a,
        "/*! ---\nname: a\ndescription: a\n--- */\nfn fa() {}\n",
    )?;
    fs::write(
        &p_b,
        "/*! ---\nname: b\ndescription: b\n--- */\nfn fb() {}\n",
    )?;
    let _ra = cache.load(&p_a)?;
    let _rb = cache.load(&p_b)?;
    assert_eq!(cache.stats().entries, 2);
    assert!(cache.stats().evictions >= 1);

    let mut rollback_buf = String::from("KEEP_ME");
    let panic_tmpl = Template::new(
        "/*! ---\nname: p\ndescription: p\nparams:\n  - FAIL = bool := true\n--- */\nconst OK: u32 = 1u;\n//!if FAIL\n//!panic \"boom\"\n//!endif\n",
    );
    let err = err_of(panic_tmpl.expand_into(&mut rollback_buf));
    assert!(matches!(err.kind(), ErrorKind::ExplicitPanic { .. }));
    assert_eq!(
        rollback_buf, "KEEP_ME",
        "expand_into must roll back completely on error"
    );
    Ok(())
}

/// Deterministic `SplitMix64` PRNG for reproducible 1,000-case differential & mutation fuzzing.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize_below(&mut self, upper: usize) -> usize {
        let low16 = u16::from_le_bytes([
            (self.next_u64() & 0xff) as u8,
            ((self.next_u64() >> 8) & 0xff) as u8,
        ]);
        usize::from(low16) % upper
    }

    const fn flag(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }
}

#[test]
fn differential_600_case_compiled_vs_reference_and_naga_sweep() -> TestResult {
    let mut rng = Rng::new(0x5eed_c0de_2026_1130);
    let mut reused_buf = String::with_capacity(8_192);
    let cache = ExpansionCache::new(64);
    let mut naga_checked = 0_usize;

    for case_idx in 0..TOTAL_DIFFERENTIAL_CASES {
        let use_crlf = rng.usize_below(4) == 0;
        let use_include = rng.flag();
        let use_push = rng.usize_below(3) == 0;
        let use_f16_body = rng.usize_below(4) == 0;
        let leading_comment = rng.flag();
        let trailing_newline = rng.usize_below(5) != 0;

        let scalar_choice = if rng.flag() {
            WgslType::F32
        } else {
            WgslType::F16
        };
        let tile_vals = [32_u32, 64, 128];
        let tile = tile_vals
            .get(rng.usize_below(tile_vals.len()))
            .copied()
            .ok_or("oob")?;
        let modes = ["Alpha", "Beta", "Gamma"];
        let mode = modes
            .get(rng.usize_below(modes.len()))
            .copied()
            .ok_or("oob")?;
        let fast = rng.flag();
        let bias = i32::try_from(rng.usize_below(11))? - 5;
        let base_c = u32::try_from(rng.usize_below(7) + 2)?;

        let frag_src = format!(
            "/*! ---\nname: helper\ndescription: h\ntypes:\n  - T = enum(f32, f16)\nconsts:\n  - SCALE = u32 := {base_c} * 3\nparams:\n  - K = u32 := SCALE + 1\n--- */\nfn helper_fn(v: T) -> T {{ return v * T(f32(K + SCALE)); }}\n"
        );

        let mut src = format!(
            "/*! ---\n\
             name: gen_{case_idx}\n\
             description: generated case {case_idx} # yaml comment\n\
             types:\n\
               - Scalar = enum(f32, f16)\n\
               - Mode = enum(Alpha, Beta, Gamma)\n\
             consts:\n\
               - BASE = u32 := {base_c}\n\
               - DERIVED = u32 := (BASE * 4 + 2) / 2\n\
             params:\n\
               - TILE = u32 enum(32, 64, 128)\n\
               - MODE = Mode\n\
               - FAST = bool\n\
               - BIAS = i32(-8..=8)\n\
             overrides:\n\
               - @id(0) OV_GAIN = f32(0.0..=8.0) := 1.5\n\
               - @id(1) OV_MODE = Mode := Beta\n\
             --- */\n"
        );
        if leading_comment {
            src.push_str("// leading module comment\n/* nested /* block */ comment */\n");
        }
        if use_include {
            if rng.flag() {
                src.push_str("//!include \"helper\" with T = Scalar, K = TILE\n");
            } else {
                src.push_str("//!include \"helper\" with T = Scalar\n");
            }
        }
        if use_push {
            src.push_str("struct Push { scale: f32, }\nvar<push_constant> pc: Push;\n");
        }
        src.push_str("@group(0) @binding(0) var<storage, read_write> out_buf: array<Scalar>;\n");
        src.push_str("@compute @workgroup_size(TILE)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
        src.push_str("//!match Scalar\n//!case f16 && FAST\n    let s_tag = 10u;\n//!case f16\n    let s_tag = 11u;\n//!case f32 && TILE >= 64\n    let s_tag = 20u;\n//!case f32\n    let s_tag = 21u;\n//!endmatch\n");
        src.push_str("//!match MODE case Alpha | Gamma && BIAS >= 0\n    let m_tag = 1u;\n//!else\n    let m_tag = 2u;\n//!endmatch\n");
        src.push_str("//!if match MODE case Beta && (TILE / BASE > 4 || !FAST)\n    let c_tag = DERIVED;\n//!elif BIAS != 0 && 16 / BIAS != 99\n    let c_tag = DERIVED + 1u;\n//!else\n    let c_tag = DERIVED + 2u;\n//!endif\n");
        if use_f16_body {
            src.push_str("    let h_val: f16 = 0.5h;\n");
        } else {
            src.push_str("    let h_val: f32 = 0.5f;\n");
        }
        let call_expr = if use_include {
            "helper_fn(Scalar(1.0))"
        } else {
            "Scalar(1.0)"
        };
        let pc_expr = if use_push { "pc.scale" } else { "1.0f" };
        let _w = write!(
            src,
            "    let total = f32(s_tag + m_tag + c_tag + MODE + OV_MODE) + f32(BIAS) + OV_GAIN * {pc_expr} + f32(h_val);\n\
             \x20   out_buf[gid.x] = {call_expr} * Scalar(total);\n}}"
        );
        if trailing_newline {
            src.push('\n');
        }
        if use_crlf {
            src = src.replace('\n', "\r\n");
        }

        let mut tmpl = Template::new(src);
        if use_include {
            tmpl = tmpl.include("helper", frag_src);
        }
        let compiled = CompiledTemplate::compile(&tmpl)?;
        assert_eq!(compiled.source_hash(), tmpl.source_hash());

        let bound_tmpl = tmpl
            .define_type("Scalar", scalar_choice)
            .define_u32("TILE", tile)
            .define_enum("MODE", mode)
            .define_bool("FAST", fast)
            .define_i32("BIAS", bias);

        for dialect in [
            TargetDialect::Vulkan,
            TargetDialect::WebGpu,
            TargetDialect::Wesl,
        ] {
            let ref_out = bound_tmpl.expand_uncompiled_for(dialect)?;
            let tmpl_out = bound_tmpl.expand_for(dialect)?;
            let ir_out = compiled
                .bind()
                .define_type("Scalar", scalar_choice)
                .define_u32("TILE", tile)
                .define_enum("MODE", mode)
                .define_bool("FAST", fast)
                .define_i32("BIAS", bias)
                .expand_for(dialect)?;
            let cached_out = bound_tmpl.expand_cached_in(&cache, dialect)?;

            let prefix = "/*PREFIX*/\n";
            reused_buf.clear();
            reused_buf.push_str(prefix);
            bound_tmpl.expand_for_into(dialect, &mut reused_buf)?;

            assert_eq!(
                ir_out, ref_out,
                "case {case_idx} {dialect:?}: CompiledTemplate != ref"
            );
            assert_eq!(
                tmpl_out, ref_out,
                "case {case_idx} {dialect:?}: expand_for != ref"
            );
            assert_eq!(
                cached_out.as_str(),
                ref_out.as_str(),
                "case {case_idx} cached != ref"
            );
            assert_eq!(cached_out.has_push_constants(), ref_out.has_push_constants);
            assert_eq!(
                reused_buf.strip_prefix(prefix).unwrap_or(""),
                ref_out.as_str(),
                "case {case_idx} expand_into != ref"
            );

            // Validate every 6th WebGpu output with full Naga frontend + IR validator (100 shaders).
            if dialect == TargetDialect::WebGpu && case_idx % 6 == 0 {
                validate_wgsl_naga(ir_out.as_str())?;
                naga_checked += 1;
            }
        }
    }
    assert_eq!(naga_checked, 100);
    Ok(())
}

#[test]
fn adversarial_audit_c1_through_l1_regressions() -> TestResult {
    // C1 + H2 + H4 + M4.1: unspaced `TOTAL/common.TILE`, `TOTAL-common.TILE`, `16-common.TILE`,
    // `common.TILE/2`, `TILE-1`, `TILE+1`, `0 < -1`, `(10 - 2) == 8u`, `0x1e == 30`, short-circuit
    // `&&`/`||`, `test-defaults: - BIG: N >= 64`, nominal enum mismatch, and `common.X` 1-char const.
    let common = concat!(
        "/*! ---\nname: common\ndescription: c\ntypes:\n  - Axis = enum(X, Y)\n  - Other = enum(X, Z)\n",
        "consts:\n  - TILE = u32 := 16\n  - ALT = Other := X\n  - X = Axis := Y\n  - LIMIT = f32 := 2.5\n--- */\n",
        "fn common_fn() -> u32 { return TILE + X + ALT + u32(LIMIT); }\n",
    );
    let exprs = concat!(
        "/*! ---\nname: k\ndescription: k\nconsts:\n",
        "  - TOTAL = u32 := 64\n",
        "  - GROUPS = u32 := TOTAL/common.TILE\n",
        "  - EXPR = u32 := 1 + TOTAL/common.TILE\n",
        "  - DIFF1 = u32 := TOTAL-common.TILE\n",
        "  - DIFF2 = u32 := 32-common.TILE\n",
        "  - HALF = u32 := common.TILE/2\n",
        "  - DEC = u32 := TOTAL-1\n",
        "  - INC = u32 := common.TILE+1\n",
        "  - DENOM = u32 := 0\n",
        "  - B_NEG = bool := 0 < -1\n",
        "  - B_FLT = bool := 1 < common.LIMIT\n",
        "  - B_SUB = bool := (10 - 2) == 8u\n",
        "  - B_HEX = bool := 0x1e == 30 && 0x0f == 15\n",
        "  - B_SC1 = bool := DENOM != 0 && 16 / DENOM >= 4\n",
        "  - B_SC2 = bool := HALF > TOTAL && HALF - TOTAL >= 4\n",
        "params:\n  - AXIS = common.Axis := common.X\n  - N = u32 := 64\n  - BIG = bool := false\n",
        "test-defaults:\n  - BIG: TOTAL >= 64\n",
        "test-matrix:\n  - { N: 64 }\n--- */\n",
        "//!if DENOM != 0 && 16 / DENOM == 4\nconst DEAD: u32 = 1u;\n//!endif\n",
        "const SUM: u32 = GROUPS + EXPR + DIFF1 + DIFF2 + HALF + DEC + INC + AXIS + N + select(0u, 1u, BIG || B_NEG || B_SC1 || B_SC2) + select(0u, 10u, B_FLT && B_SUB && B_HEX);\n",
    );
    let _ch = wgsl_tmpl::Header::parse("common.tmpl.wgsl", common)?;
    let expanded = Template::new(exprs).include("common", common).expand()?;
    assert!(expanded.contains("const GROUPS: u32 = 4u;"), "{expanded}");
    assert!(expanded.contains("const EXPR: u32 = 5u;"), "{expanded}");
    assert!(expanded.contains("const DIFF1: u32 = 48u;"), "{expanded}");
    assert!(expanded.contains("const DIFF2: u32 = 16u;"), "{expanded}");
    assert!(expanded.contains("const HALF: u32 = 8u;"), "{expanded}");
    assert!(expanded.contains("const DEC: u32 = 63u;"), "{expanded}");
    assert!(expanded.contains("const INC: u32 = 17u;"), "{expanded}");
    assert!(
        expanded.contains("const B_NEG: bool = false;"),
        "{expanded}"
    );
    assert!(expanded.contains("const B_FLT: bool = true;"), "{expanded}");
    assert!(expanded.contains("const B_SUB: bool = true;"), "{expanded}");
    assert!(expanded.contains("const B_HEX: bool = true;"), "{expanded}");
    assert!(
        expanded.contains("const B_SC1: bool = false;"),
        "{expanded}"
    );
    assert!(
        expanded.contains("const B_SC2: bool = false;"),
        "{expanded}"
    );
    assert!(expanded.contains("const AXIS: u32 = 1u;"), "{expanded}"); // Axis::Y == 1u!
    validate_wgsl_naga(&expanded)?;

    // H4.4: distinct named symbolic enums sharing variant `X` rejected in `==`.
    let cross_enum = "/*! ---\nname: ce\ndescription: ce\nconsts:\n  - BAD = bool := common.X == common.ALT\n--- */\nconst K: bool = BAD;\n";
    let err = err_of(Template::new(cross_enum).include("common", common).expand());
    assert!(err.to_string().contains("cannot compare"), "got: {err}");

    // C2.1: no duplicate `enable f16;` when `enable f16;` follows an untaken `//!if` block.
    let c2_dup = concat!(
        "/*! ---\nname: c2a\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - FLAG = bool := false\n--- */\n",
        "//!if FLAG\nstruct Dummy { a: u32, }\n//!endif\nenable f16;\n@compute @workgroup_size(1) fn main() { var x: Scalar; }\n",
    );
    let t_c2a = Template::new(c2_dup).define_type("Scalar", WgslType::F16);
    let ir_c2a = t_c2a.expand()?;
    let ref_c2a = t_c2a.expand_uncompiled_for(TargetDialect::Vulkan)?;
    assert_eq!(ir_c2a, ref_c2a.as_str());
    assert_eq!(ir_c2a.matches("enable f16;").count(), 1, "{ir_c2a}");
    validate_wgsl_naga(&ir_c2a)?;

    // C2.3: conditional `import` rejected on Vulkan and hoisted on Wesl identically to reference.
    let c2_imp = concat!(
        "/*! ---\nname: c2c\ndescription: d\nparams:\n  - FLAG = bool := false\n--- */\n",
        "//!if FLAG\nfn a() {}\n//!else\nimport package::foo::bar;\n//!endif\nfn use_f() { let _x = FLAG; }\n",
    );
    assert!(matches!(
        err_of(Template::new(c2_imp).expand_for(TargetDialect::Vulkan)).kind(),
        ErrorKind::InvalidWeslImport { .. }
    ));
    let wesl_c2c = Template::new(c2_imp).expand_for(TargetDialect::Wesl)?;
    assert!(
        wesl_c2c
            .trim_start()
            .starts_with("import package::foo::bar;"),
        "{}",
        wesl_c2c.as_str()
    );

    // C2.4: spaced `@ if(FOO)` across fragment triggers `DeclarationInWeslCondAttr`.
    let c2_frag = "/*! ---\nname: f\ndescription: d\n--- */\n@ if(FOO)\nfn h() {}\n";
    let c2_root = "/*! ---\nname: r\ndescription: d\nparams:\n  - FOO = bool := true\n--- */\n//!include \"f\"\nconst U: bool = FOO;\n";
    assert!(matches!(
        err_of(Template::new(c2_root).include("f", c2_frag).expand()).kind(),
        ErrorKind::DeclarationInWeslCondAttr { .. }
    ));

    // C3: `ReloadedShader::validate_against_static` isolates distinct dialects & fallback contents!
    let td = TempDir::new("audit_c3_m1_h1")?;
    let sh_path = td.path().join("sh.tmpl.wgsl");
    let sh_src =
        "/*! ---\nname: sh\ndescription: d\nparams:\n  - N = u32 := 4\n--- */\nconst K: u32 = N;\n";
    fs::write(&sh_path, sh_src)?;
    let rcache = ReloadCache::new(8);
    let rel = rcache.load(&sh_path)?;
    let exp_vk = Template::new(sh_src).with_default_dialect(TargetDialect::Vulkan);
    let exp_msl = Template::new(sh_src).with_default_dialect(TargetDialect::Msl);
    let _ok = rel.validate_against_static(sh_src, &exp_vk, [])?;
    assert!(
        rel.validate_against_static(sh_src, &exp_msl, []).is_err(),
        "C3: Msl dialect mismatch must not collide with Vulkan ContractToken"
    );

    // M1: Unix atomic `rename(tmp, path)` with identical byte length & coarse mtime invalidates via `(dev, ino)`!
    let tmp_swap = td.path().join("sh_tmp.tmpl.wgsl");
    let sh_src_v2 = sh_src.replace("N := 4", "N := 8").replace("= 4", "= 8");
    assert_eq!(sh_src.len(), sh_src_v2.len());
    fs::write(&tmp_swap, &sh_src_v2)?;
    fs::rename(&tmp_swap, &sh_path)?;
    let rel2 = rcache.load(&sh_path)?;
    assert!(
        rel2.compiled()
            .bind()
            .expand()?
            .contains("const N: u32 = 8u;"),
        "M1: atomic same-size rename must never return stale mtime_hit"
    );
    // Canonicalized `invalidate("./...")`:
    rcache.invalidate(&sh_path);
    assert_eq!(rcache.stats().entries, 0);

    // H1: `load_for_contract` succeeds when root header references an embedded library stem absent from disk!
    let lib_frag: &str = "/*! ---\nname: lib_types\ndescription: l\ntypes:\n  - Mode = enum(A, B)\n--- */\nfn lf() -> u32 { return MODE_A; }\n";
    let app_src: &str = "/*! ---\nname: app\ndescription: a\nparams:\n  - M = lib_types.Mode := A\n--- */\nconst V: u32 = M;\n";
    let app_path = td.path().join("app.tmpl.wgsl");
    fs::write(&app_path, app_src)?;
    let exp_app = Template::new(app_src).include("lib_types", lib_frag);
    let comp_app =
        rcache.load_for_contract(&app_path, app_src, &exp_app, [("lib_types", lib_frag)])?;
    assert!(
        comp_app
            .bind()
            .define_enum("M", "B")
            .expand()?
            .contains("const M: u32 = 1u;")
    );

    // H3.2 + H3.3: inactive-branch division by zero and `i32::MIN / -1` parity across compiled & reference!
    let h3_src = concat!(
        "/*! ---\nname: h3\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n",
        "params:\n  - A = i32 enum(-2147483648, 0) := -2147483648\n  - D = i32 enum(-1, 1) := -1\n  - N = u32 := 0\n--- */\n",
        "//!if N != 0\n//!if 16 / N == 4\nconst X: u32 = 1u;\n//!endif\n//!endif\n",
        "//!match Scalar\n//!case f32 && 16 / N == 4\nconst Y: u32 = 1u;\n//!case f32\nconst Y: u32 = 2u;\n//!case f16\nconst Y: u32 = 3u;\n//!endmatch\n",
        "//!if D != -1 && A / D == 0\nconst Z: i32 = 1i;\n//!elif D == -1 && A == -2147483648\nconst Z: i32 = 2i;\n//!else\nconst Z: i32 = 3i;\n//!endif\n",
        "alias S = Scalar;\n",
    );
    validate_source("h3.tmpl.wgsl", h3_src, &KnownFragments::new())?;
    let t_h3 = Template::new(h3_src).define_type("Scalar", WgslType::F16);
    assert_eq!(
        t_h3.expand_for(TargetDialect::Vulkan)?,
        t_h3.expand_uncompiled_for(TargetDialect::Vulkan)?
    );

    // H5: inline `//!match P case V` followed by `@else` caught by `validate_source`!
    let h5_src = concat!(
        "/*! ---\nname: h5\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\n",
        "//!match Scalar case f32\nfn plain() { var x: Scalar; }\n//!else\n@if(FEAT) fn gated() { var x: Scalar; }\n//!endmatch\n@else fn orphan() {}\n",
    );
    assert!(matches!(
        validate_source("h5.tmpl.wesl", h5_src, &KnownFragments::new())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidWeslCondAttr { .. }
    ));

    // M2 + M3 + L1: GLSL default-less constrained override uses in-domain min/first value;
    // duplicate guarded case is UnreachableBranch; integer ValueNotInDomain emits no typo hint.
    let m3_valid = concat!(
        "/*! ---\nname: m3\ndescription: d\noverrides:\n  - @id(0) BLOCK = u32 enum(64, 128)\n  - @id(1) GAIN = f32(1.5..=4.0)\n--- */\n",
        "#version 460\nvoid main() { float v = float(BLOCK) * GAIN; }\n",
    );
    let glsl_out = Template::new(m3_valid).expand_for(TargetDialect::Glsl)?;
    assert!(
        glsl_out.contains("layout(constant_id = 0) const uint BLOCK = 64u;"),
        "{}",
        glsl_out.as_str()
    );
    assert!(
        glsl_out.contains("layout(constant_id = 1) const float GAIN = 1.5f;"),
        "{}",
        glsl_out.as_str()
    );

    let dup_guard = concat!(
        "/*! ---\nname: dg2\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\nparams:\n  - FAST = bool := true\n--- */\n",
        "//!match Scalar\n//!case f16 && FAST\nalias A = f16;\n//!case f16 && FAST\nalias A = f16;\n//!case f16\nalias A = f16;\n//!case f32\nalias A = f32;\n//!endmatch\n",
    );
    assert!(matches!(
        validate_source("dg2.tmpl.wgsl", dup_guard, &KnownFragments::new())
            .unwrap_err()
            .kind(),
        ErrorKind::UnreachableBranch { .. }
    ));

    let num_err = Template::new("/*! ---\nname: n\ndescription: d\nparams:\n  - K = u32 enum(16, 32, 64)\n--- */\nconst X: u32 = K;\n")
        .define_u32("K", 24)
        .expand()
        .unwrap_err()
        .to_string();
    assert!(!num_err.contains("did you mean"), "got: {num_err}");
    Ok(())
}

#[test]
fn adversarial_400_case_mutated_template_sweep_never_panics() {
    let seeds: &[&str] = &[
        "/*! ---\nname: fz\ndescription: d\ntypes:\n  - S = enum(f32, f16)\n  - M = enum(A, B)\nconsts:\n  - C = u32 := (4 + 8) * 2\nparams:\n  - P = M := A\n  - N = u32(1..=64) := C\noverrides:\n  - @id(0) O = f32(0.0..=1.0) := 0.5\n--- */\n//!match S\n//!case f16 && match P case A\nalias X = f16;\n//!else\nalias X = S;\n//!endmatch\n//!assert N > 0 : \"bad {{N}}\"\nconst U: u32 = P + N + u32(O);\n",
        "/*! ---\nname: fz\ndescription: d # comment with 'quotes' and \"str\"\nparams:\n  - FLAG = bool := !false && 3 * 4 == 12\n--- */\n//!match FLAG case true\n//!endif\n//!include \"self\" with A = B\n",
        "/*! ---\nname: fz\ndescription: d\nconsts:\n  - BIG = f32 := -1.5e-4 * (2.0 + 3.0) / 0.5\n--- */\n@if(feat_a && !feat_b)\nimport package::foo::{bar as baz};\n/* unclosed {{ }} //!case _ && 1/0 */\nconst V: f32 = BIG;\n",
    ];
    let tokens = [
        "//!match X case A | B && Y\n",
        "//!case _ && Z\n",
        "//!elif 1 / 0 == 0\n",
        "//!else\n",
        "//!endmatch\n",
        "//!endif\n",
        "//!panic \"{{X}} }}\"\n",
        "//!assert (1 + 2) % 0 == 0 : \"{{}}\"\n",
        "  - BAD = u32 := 4294967295 * 2\n",
        "  - @id(99999) OV = enum(A, A) := ../x/y.Z * 2\n",
        "/* nested /* comment",
        "--- */",
        "{% if x %}",
    ];
    let mut rng = Rng::new(0xbad5_eed5_cafe_f00d);
    let known = KnownFragments::new();

    for i in 0..TOTAL_MUTATION_CASES {
        let Some(&base) = seeds.get(i % seeds.len()) else {
            continue;
        };
        let mut lines: Vec<String> = base.lines().map(str::to_owned).collect();
        let ops = 1 + rng.usize_below(4);
        for _ in 0..ops {
            match rng.usize_below(4) {
                0 if !lines.is_empty() => {
                    let idx = rng.usize_below(lines.len());
                    let _removed = lines.remove(idx);
                }
                1 => {
                    let idx = rng.usize_below(lines.len() + 1);
                    let Some(&tok) = tokens.get(rng.usize_below(tokens.len())) else {
                        continue;
                    };
                    lines.insert(idx, tok.trim_end_matches('\n').to_owned());
                }
                2 if !lines.is_empty() => {
                    let idx = rng.usize_below(lines.len());
                    if let Some(s) = lines.get_mut(idx) {
                        let cut = rng.usize_below(s.len() + 1);
                        if s.is_char_boundary(cut) {
                            s.truncate(cut);
                        }
                    }
                }
                _ if lines.len() >= 2 => {
                    let a = rng.usize_below(lines.len());
                    let b = rng.usize_below(lines.len());
                    lines.swap(a, b);
                }
                _ => {}
            }
        }
        let mutated = lines.join("\n");
        let _h = wgsl_tmpl::Header::parse("fz.tmpl.wgsl", &mutated);
        let _v = validate_source("fz.tmpl.wgsl", &mutated, &known);
        let tmpl = Template::new(mutated.clone()).include("self", mutated);
        let _c = CompiledTemplate::compile(&tmpl);
        for d in [
            TargetDialect::Vulkan,
            TargetDialect::WebGpu,
            TargetDialect::Wesl,
            TargetDialect::Msl,
            TargetDialect::Glsl,
        ] {
            let _e = tmpl.expand_for(d);
        }
    }
}
