// verification-level: V5
//! End-to-end compilation and execution tests for generated `wgsl-tmpl` modules under
//! both `#[cfg(test)]` and `#[cfg(not(test))]`, plus `rustdoc -D warnings`.

use std::{
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

use wgsl_tmpl::build_support::{
    EmbedConfig, PrecompiledPointsMode, embed_shader_dir_to_with_config,
};

static E2E_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempCrateGuard(PathBuf);

impl TempCrateGuard {
    fn new(tag: &str) -> io::Result<Self> {
        let seq = E2E_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("wgsl_tmpl_e2e_{tag}_{}_{seq}", std::process::id()));
        if dir.exists()
            && let Err(err) = fs::remove_dir_all(&dir)
        {
            tracing::warn!(path = %dir.display(), error = %err, "failed clearing temp e2e dir");
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempCrateGuard {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::warn!(path = %self.0.display(), error = %err, "failed removing temp e2e dir");
        }
    }
}

fn write_file(path: &Path, contents: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, contents)
}

fn run_cargo(
    crate_dir: &Path,
    target_dir: &Path,
    args: &[&str],
    rustdocflags: Option<&str>,
) -> io::Result<Output> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = Command::new(cargo);
    let (cargo_args, tool_args) = args
        .iter()
        .position(|arg| *arg == "--")
        .and_then(|idx| args.split_at_checked(idx))
        .unwrap_or((args, &[]));
    cmd.current_dir(crate_dir)
        .args(cargo_args)
        .arg("--offline")
        .arg("-j")
        .arg("2")
        .args(tool_args)
        .env("CARGO_TARGET_DIR", target_dir);
    if let Some(flags) = rustdocflags {
        cmd.env("RUSTDOCFLAGS", flags);
    }
    cmd.output()
}

#[test]
fn test_only_cfg_test_cross_kernel_includes_and_hoisted_structs_compile_run_and_doc() {
    let guard = TempCrateGuard::new("full").expect("temp e2e dir must be creatable");
    let crate_dir = guard.0.join("probe");
    let shaders_dir = crate_dir.join("shaders");
    let gen_dir = crate_dir.join("src").join("generated");
    let target_dir = guard.0.join("target");
    fs::create_dir_all(&gen_dir).expect("generated dir must be creatable");

    // 1. Shared fragment + top-level kernels exercising:
    //    - cross-kernel `//!include "material_slabs.tmpl.wgsl"` (Blocker #1)
    //    - hoisted `struct Params` / `struct ParamsBuilder` doc links (Blocker #5a)
    //    - hoisted `struct Mode` colliding with `MODE = u32 enum(1, 2)` + `struct Wrapper { m: Mode }` (Blocker #5b)
    write_file(
        &shaders_dir.join("include/common.tmpl.wgsl"),
        "\
/*! ---
name: common
description: Shared helper math
--- */
fn add_bias(v: u32) -> u32 { return v + 1u; }
",
    )
    .expect("writing common fragment");
    write_file(
        &shaders_dir.join("material_slabs.tmpl.wgsl"),
        "\
/*! ---
name: material_slabs
description: Reusable top-level kernel providing slab helpers and shared structs
params:
  - QUALITY_TIER = u32 := 1
test-matrix:
  - { QUALITY_TIER: 0 }
  - { QUALITY_TIER: 1 }
--- */
//!include \"common\"
struct Params { gain: f32, flags: u32 }
struct ParamsBuilder { seed: u32 }
struct Mode { x: u32 }
struct Wrapper { m: Mode }
var<push_constant> pc: Params;
@group(0) @binding(0) var<uniform> pb: ParamsBuilder;
@group(0) @binding(1) var<uniform> wrap: Wrapper;
fn slab_eval() -> u32 { return add_bias(QUALITY_TIER + pb.seed + wrap.m.x); }
@compute @workgroup_size(64) fn main() { let sink = pc.flags + slab_eval(); }
",
    )
    .expect("writing material_slabs");
    write_file(
        &shaders_dir.join("wet_road.tmpl.wgsl"),
        "\
/*! ---
name: wet_road
description: Includes sibling top-level kernel material_slabs and declares MODE enum
params:
  - QUALITY_TIER = u32 := 1
  - MODE = u32 enum(1, 2) := 1
test-matrix:
  - { QUALITY_TIER: 0, MODE: 1 }
  - { QUALITY_TIER: 1, MODE: 2 }
--- */
//!include \"common\"
//!include \"material_slabs.tmpl.wgsl\" with QUALITY_TIER = QUALITY_TIER
@compute @workgroup_size(64) fn wet_main() { let sink = MODE + slab_eval(); }
",
    )
    .expect("writing wet_road");
    write_file(
        &shaders_dir.join("dry_road.tmpl.wgsl"),
        "\
/*! ---
name: dry_road
description: Third kernel sharing Params, ParamsBuilder, Mode, and Wrapper without MODE enum
--- */
struct Params { gain: f32, flags: u32 }
struct ParamsBuilder { seed: u32 }
struct Mode { x: u32 }
struct Wrapper { m: Mode }
var<push_constant> pc: Params;
@group(0) @binding(0) var<uniform> pb: ParamsBuilder;
@group(0) @binding(1) var<uniform> wrap: Wrapper;
@compute @workgroup_size(64) fn dry_main() { let sink = pc.flags + pb.seed + wrap.m.x; }
",
    )
    .expect("writing dry_road");

    embed_shader_dir_to_with_config(
        &shaders_dir,
        "shader_lazy",
        &gen_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy),
    )
    .expect("Lazy embed must succeed");
    embed_shader_dir_to_with_config(
        &shaders_dir,
        "shader_test_only",
        &gen_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly),
    )
    .expect("TestOnly embed must succeed");
    embed_shader_dir_to_with_config(
        &shaders_dir,
        "shader_always",
        &gen_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )
    .expect("Always embed must succeed");

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = format!(
        "[package]\n\
         name = \"wgsl_tmpl_e2e_probe\"\n\
         version = \"0.1.0\"\n\
         edition = \"2024\"\n\
         \n\
         [dependencies]\n\
         wgsl-tmpl = {{ path = {:?} }}\n",
        manifest_dir.display().to_string()
    );
    write_file(&crate_dir.join("Cargo.toml"), &cargo_toml).expect("writing Cargo.toml");

    // Copy workspace Cargo.lock if present so `--offline` resolves without registry scans.
    if let Some(lock_src) = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(|ws| ws.join("Cargo.lock"))
        && lock_src.is_file()
    {
        fs::copy(&lock_src, crate_dir.join("Cargo.lock")).expect("copying Cargo.lock");
    }

    write_file(
        &crate_dir.join("src/lib.rs"),
        r#"//! Generated shader modules verified under `#[cfg(test)]`, `#[cfg(not(test))]`, and `rustdoc`.

#![deny(warnings)]
#![deny(rustdoc::broken_intra_doc_links)]

include!("generated/shader_lazy.rs");
include!("generated/shader_test_only.rs");
include!("generated/shader_always.rs");

/// Runs parity checks across `Lazy`, `TestOnly`, and `Always` modes for both dialects.
pub fn verify_all_modes(expect_test_only_borrowed: bool) {
    use std::borrow::Cow;
    use wgsl_tmpl::TargetDialect;

    // Verify hoisted structs and non-colliding `wet_road::Mode` enum + `ShaderMode` struct compile and match layout.
    let _shared_params = shader_lazy::ShaderParams { gain: 1.0, flags: 2 };
    let _shared_builder = shader_lazy::ShaderParamsBuilder { seed: 3 };
    let _shared_mode = shader_lazy::Mode { x: 4 };
    let _shared_wrapper = shader_lazy::Wrapper { m: _shared_mode };
    let _wet_enum = shader_lazy::wet_road::Mode::V1;
    let _wet_struct = shader_lazy::wet_road::ShaderMode { x: 5 };
    let _wet_wrapper = shader_lazy::wet_road::Wrapper { m: _wet_struct };

    for idx in 0..shader_always::wet_road::TEST_MATRIX.len() {
        let pt_always = shader_always::wet_road::TEST_MATRIX[idx];
        let pt_lazy = shader_lazy::wet_road::TEST_MATRIX[idx];
        let pt_to = shader_test_only::wet_road::TEST_MATRIX[idx];

        // Default expand() must succeed in Lazy/TestOnly/Always for cross-kernel includes.
        let exp_always = pt_always.expand().expect("Always wet_road expand");
        let exp_lazy = pt_lazy.expand().expect("Lazy wet_road expand");
        let exp_to = pt_to.expand().expect("TestOnly wet_road expand");
        assert_eq!(exp_lazy, exp_always);
        assert_eq!(exp_to, exp_always);

        for dialect in [TargetDialect::Vulkan, TargetDialect::WebGpu] {
            let always = pt_always.expand_for(dialect).expect("Always expand_for");
            let lazy = pt_lazy.expand_for(dialect).expect("Lazy expand_for");
            let to = pt_to.expand_for(dialect).expect("TestOnly expand_for");

            assert!(matches!(always.source, Cow::Borrowed(_)));
            assert!(matches!(lazy.source, Cow::Owned(_)));
            assert!(pt_lazy.precompiled_for(dialect).is_none());

            if expect_test_only_borrowed {
                assert!(!shader_test_only::wet_road::PRECOMPILED_POINTS.is_empty());
                assert!(pt_to.precompiled_for(dialect).is_some());
                assert!(matches!(to.source, Cow::Borrowed(_)));
            } else {
                assert!(shader_test_only::wet_road::PRECOMPILED_POINTS.is_empty());
                assert!(pt_to.precompiled_for(dialect).is_none());
                assert!(matches!(to.source, Cow::Owned(_)));
            }

            assert_eq!(lazy.as_str(), always.as_str());
            assert_eq!(lazy.has_push_constants, always.has_push_constants);
            assert_eq!(to.as_str(), always.as_str());
            assert_eq!(to.has_push_constants, always.has_push_constants);
        }
    }
}

#[cfg(test)]
mod cfg_test_checks {
    #[test]
    fn test_only_uses_borrowed_precompiled_points_under_cfg_test() {
        super::verify_all_modes(true);
    }
}
"#,
    )
    .expect("writing src/lib.rs");

    write_file(
        &crate_dir.join("src/main.rs"),
        "fn main() {\n    wgsl_tmpl_e2e_probe::verify_all_modes(false);\n}\n",
    )
    .expect("writing src/main.rs");

    // 1. Real `#[cfg(test)]` execution (`TestOnly` -> Cow::Borrowed hits + exact parity).
    let test_out =
        run_cargo(&crate_dir, &target_dir, &["test", "--lib"], None).expect("spawning cargo test");
    assert!(
        test_out.status.success(),
        "cargo test failed:\n{}\n{}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr),
    );

    // 2. Real `#[cfg(not(test))]` execution (`TestOnly` -> empty PRECOMPILED_POINTS + Cow::Owned parity).
    let run_out = run_cargo(&crate_dir, &target_dir, &["run"], None).expect("spawning cargo run");
    assert!(
        run_out.status.success(),
        "cargo run failed:\n{}\n{}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr),
    );

    // 3. Real `rustdoc -D warnings` check proving zero broken intra-doc links on hoisted structs.
    let doc_out = run_cargo(
        &crate_dir,
        &target_dir,
        &["doc", "--no-deps"],
        Some("-D warnings"),
    )
    .expect("spawning cargo doc");
    assert!(
        doc_out.status.success(),
        "cargo doc failed:\n{}\n{}",
        String::from_utf8_lossy(&doc_out.stdout),
        String::from_utf8_lossy(&doc_out.stderr),
    );
}

#[test]
fn nested_transitive_rename_and_array_structs_compile_run_and_doc() {
    let guard = TempCrateGuard::new("nested_transitive").expect("temp e2e dir must be creatable");
    let crate_dir = guard.0.join("probe");
    let shaders_dir = crate_dir.join("shaders");
    let gen_dir = crate_dir.join("src").join("generated");
    let target_dir = guard.0.join("target");
    fs::create_dir_all(&gen_dir).expect("generated dir must be creatable");

    let shared_nested = |name: &str| {
        format!(
            "/*! ---\n\
             name: {name}\n\
             description: Shared 3-level nested struct layout\n\
             --- */\n\
             struct Mode {{ a: u32 }}\n\
             struct Mid {{ m: Mode, f: f32 }}\n\
             struct Top {{ mid: Mid, mids: array<Mid, 2> }}\n\
             var<push_constant> pc: Top;\n\
             @compute @workgroup_size(64) fn main() {{ let sink = pc.mid.m.a + u32(pc.mids[0].f); }}\n"
        )
    };
    write_file(&shaders_dir.join("k1.tmpl.wgsl"), &shared_nested("k1")).expect("writing k1");
    write_file(&shaders_dir.join("k2.tmpl.wgsl"), &shared_nested("k2")).expect("writing k2");
    write_file(
        &shaders_dir.join("k3.tmpl.wgsl"),
        "\
/*! ---
name: k3
description: Local MODE enum collides with WGSL struct Mode 2 hops beneath Top
params:
  - MODE = u32 enum(1, 2)
test-matrix:
  - { MODE: 1 }
  - { MODE: 2 }
--- */
struct Mode { b: f32 }
struct Mid { m: Mode, f: f32 }
struct Top { mid: Mid, mids: array<Mid, 2> }
var<push_constant> pc: Top;
@compute @workgroup_size(64) fn main() { let sink = MODE + u32(pc.mid.m.b + pc.mids[1].f); }
",
    )
    .expect("writing k3");

    // Sibling divergent non-renamed inner struct case: d1/d2 share Inner{a:u32}, d3 has Inner{b:i32}.
    let div_shared = |name: &str| {
        format!(
            "/*! ---\n\
             name: {name}\n\
             description: Shares Inner(u32) -> DivMid -> DivTop\n\
             --- */\n\
             struct Inner {{ a: u32 }}\n\
             struct DivMid {{ inner: Inner }}\n\
             struct DivTop {{ mid: DivMid, mids: array<DivMid, 2> }}\n\
             var<push_constant> pc: DivTop;\n\
             @compute @workgroup_size(64) fn main() {{ let sink = pc.mid.inner.a + pc.mids[0].inner.a; }}\n"
        )
    };
    write_file(&shaders_dir.join("d1.tmpl.wgsl"), &div_shared("d1")).expect("writing d1");
    write_file(&shaders_dir.join("d2.tmpl.wgsl"), &div_shared("d2")).expect("writing d2");
    write_file(
        &shaders_dir.join("d3.tmpl.wgsl"),
        "\
/*! ---
name: d3
description: Divergent non-renamed Inner(i32) -> DivMid -> DivTop
--- */
struct Inner { b: i32 }
struct DivMid { inner: Inner }
struct DivTop { mid: DivMid, mids: array<DivMid, 2> }
var<push_constant> pc: DivTop;
@compute @workgroup_size(64) fn main() { let sink = pc.mid.inner.b + pc.mids[1].inner.b; }
",
    )
    .expect("writing d3");

    embed_shader_dir_to_with_config(
        &shaders_dir,
        "shader",
        &gen_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy),
    )
    .expect("embed_shader_dir_to_with_config must succeed");

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = format!(
        "[package]\n\
         name = \"wgsl_tmpl_e2e_nested\"\n\
         version = \"0.1.0\"\n\
         edition = \"2024\"\n\
         \n\
         [dependencies]\n\
         wgsl-tmpl = {{ path = {:?} }}\n",
        manifest_dir.display().to_string()
    );
    write_file(&crate_dir.join("Cargo.toml"), &cargo_toml).expect("writing Cargo.toml");

    if let Some(lock_src) = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(|ws| ws.join("Cargo.lock"))
        && lock_src.is_file()
    {
        fs::copy(&lock_src, crate_dir.join("Cargo.lock")).expect("copying Cargo.lock");
    }

    write_file(
        &crate_dir.join("src/lib.rs"),
        r#"//! End-to-end verification of 2-hop and array-wrapped transitive struct hoisting.

#![deny(warnings)]
#![deny(rustdoc::broken_intra_doc_links)]

include!("generated/shader.rs");

/// Constructs and validates shared and kernel-local nested push-constant structs.
pub fn verify_nested_structs() {
    // k1 and k2 share hoisted Mode -> Mid -> Top (with array<Mid, 2>).
    let shared_mid = shader::Mid {
        m: shader::Mode { a: 7 },
        f: 1.5,
    };
    let k1_pc: shader::k1::PushConstants = shader::Top {
        mid: shared_mid,
        mids: [shared_mid, shared_mid],
    };
    let k2_pc: shader::k2::PushConstants = k1_pc;
    assert_eq!(k2_pc.mid.m.a, 7);
    assert!((k2_pc.mids[1].f - 1.5).abs() < f32::EPSILON);

    // k3 declares MODE enum, so Mode -> ShaderMode transitively keeps Mid and Top local.
    let k3_mode = shader::k3::Mode::V2;
    assert_eq!(k3_mode.get(), 2);
    let k3_mid = shader::k3::Mid {
        m: shader::k3::ShaderMode { b: 2.0 },
        f: 3.0,
    };
    let k3_pc: shader::k3::PushConstants = shader::k3::Top {
        mid: k3_mid,
        mids: [k3_mid, k3_mid],
    };
    assert!((k3_pc.mid.m.b - 2.0).abs() < f32::EPSILON);
    assert!((k3_pc.mids[0].m.b - 2.0).abs() < f32::EPSILON);
    assert!((k3_pc.mids[1].f - 3.0).abs() < f32::EPSILON);

    // d1/d2 vs d3 have divergent Inner -> DivMid -> DivTop without renames; all stay local.
    let d1_mid = shader::d1::DivMid {
        inner: shader::d1::Inner { a: 11 },
    };
    let d1_pc: shader::d1::PushConstants = shader::d1::DivTop {
        mid: d1_mid,
        mids: [d1_mid, d1_mid],
    };
    assert_eq!(d1_pc.mids[0].inner.a, 11);

    let d3_mid = shader::d3::DivMid {
        inner: shader::d3::Inner { b: -5 },
    };
    let d3_pc: shader::d3::PushConstants = shader::d3::DivTop {
        mid: d3_mid,
        mids: [d3_mid, d3_mid],
    };
    assert_eq!(d3_pc.mids[1].inner.b, -5);
}

#[cfg(test)]
mod tests {
    #[test]
    fn nested_structs_run() {
        super::verify_nested_structs();
    }
}
"#,
    )
    .expect("writing src/lib.rs");

    write_file(
        &crate_dir.join("src/main.rs"),
        "fn main() {\n    wgsl_tmpl_e2e_nested::verify_nested_structs();\n}\n",
    )
    .expect("writing src/main.rs");

    let test_out =
        run_cargo(&crate_dir, &target_dir, &["test", "--lib"], None).expect("spawning cargo test");
    assert!(
        test_out.status.success(),
        "cargo test failed:\n{}\n{}",
        String::from_utf8_lossy(&test_out.stdout),
        String::from_utf8_lossy(&test_out.stderr),
    );

    let run_out = run_cargo(&crate_dir, &target_dir, &["run"], None).expect("spawning cargo run");
    assert!(
        run_out.status.success(),
        "cargo run failed:\n{}\n{}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr),
    );

    let clippy_out = run_cargo(
        &crate_dir,
        &target_dir,
        &["clippy", "--all-targets", "--", "-D", "warnings"],
        None,
    )
    .expect("spawning cargo clippy");
    assert!(
        clippy_out.status.success(),
        "cargo clippy failed:\n{}\n{}",
        String::from_utf8_lossy(&clippy_out.stdout),
        String::from_utf8_lossy(&clippy_out.stderr),
    );

    let doc_out = run_cargo(
        &crate_dir,
        &target_dir,
        &["doc", "--no-deps"],
        Some("-D warnings"),
    )
    .expect("spawning cargo doc");
    assert!(
        doc_out.status.success(),
        "cargo doc failed:\n{}\n{}",
        String::from_utf8_lossy(&doc_out.stdout),
        String::from_utf8_lossy(&doc_out.stderr),
    );
}
