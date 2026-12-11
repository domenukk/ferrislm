use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{
    EmbedConfig, GENERATED_BANNER, PrecompiledPointsMode, Shader, cache, collect_rerun_paths,
    display_dir_label, embed_shader_dir_to, embed_shader_dir_to_inner,
    embed_shader_dir_to_with_config, lint_shader_dir, read_shader_dir, render,
};
use crate::{error::ErrorKind, header::Header};

const NORM_SOURCE: &str = "\
/*! ---
name: norm
description: Normalises a row
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */
const _WG: u32 = WORKGROUP_SIZE;
";

const FRAGMENT_SOURCE: &str = "\
/*! ---
name: quant4
description: Four-bit unpacking helpers
--- */
";

/// Distinguishes fixture directories created by concurrently running tests.
static FIXTURE_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A throwaway shader directory populated from `(relative path, source)` pairs and
/// removed when dropped.
struct TempShaderDir {
    root: PathBuf,
}

impl TempShaderDir {
    fn new(tag: &str, files: &[(&str, &str)]) -> Self {
        let unique = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("wgsl-tmpl-{}-{tag}-{unique}", std::process::id()));
        for (relative, source) in files {
            let path = root.join(relative);
            fs::create_dir_all(path.parent().expect("fixture files live below the root"))
                .expect("fixture directory must be creatable");
            fs::write(&path, source).expect("fixture file must be writable");
        }
        Self { root }
    }

    fn out_dir(&self) -> PathBuf {
        let out = self.root.join("out");
        fs::create_dir_all(&out).expect("fixture out dir must be creatable");
        out
    }
}

impl Drop for TempShaderDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.root) {
            tracing::debug!("could not remove {}: {err}", self.root.display());
        }
    }
}

fn shader_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders")
}

#[test]
fn two_shaders_sharing_a_stem_are_a_typed_error() {
    let fixture = TempShaderDir::new(
        "dup",
        &[
            ("norm.tmpl.wgsl", NORM_SOURCE),
            ("include/norm.tmpl.wgsl", NORM_SOURCE),
        ],
    );
    let Err(err) = read_shader_dir(&fixture.root) else {
        panic!("duplicate stems must be rejected");
    };
    assert!(
        matches!(
            err.kind(),
            ErrorKind::DuplicateStem { stem, first, second }
                if stem == "norm" && first != second
                    && first.ends_with("norm.tmpl.wgsl")
                    && second.ends_with("norm.tmpl.wgsl")
        ),
        "{err}"
    );
}

#[test]
fn embedding_into_an_explicit_out_dir_writes_the_module_there() {
    let fixture = TempShaderDir::new(
        "embed",
        &[
            (
                "norm.tmpl.wgsl",
                "/*! ---\nname: norm\ndescription: d\nparams:\n  - WORKGROUP_SIZE = u32\ntest-matrix:\n  - { WORKGROUP_SIZE: 64 }\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n",
            ),
            ("include/quant4.tmpl.wgsl", FRAGMENT_SOURCE),
        ],
    );
    let out_dir = fixture.out_dir();
    let generated = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect("a well-formed fixture must embed");
    assert_eq!(generated, out_dir.join("shader.rs"));
    let rendered = fs::read_to_string(&generated).expect("the generated module must exist");
    assert!(rendered.starts_with(GENERATED_BANNER), "{rendered}");
    assert!(rendered.contains("pub mod norm {"), "{rendered}");
    assert!(rendered.contains("pub const FRAGMENTS"), "{rendered}");
    // Outer doc comment must NOT embed the full temp host directory path.
    let doc_line = rendered.lines().nth(1).expect("doc comment line");
    let canon_root = fs::canonicalize(&fixture.root).expect("canonical root");
    assert!(
        !doc_line.contains(&canon_root.display().to_string()),
        "doc comment leaked absolute path: {doc_line}"
    );
}

#[test]
fn display_dir_label_never_leaks_absolute_host_paths() {
    assert_eq!(
        display_dir_label(Path::new("./src/shaders"), Path::new("/abs/src/shaders")),
        "src/shaders"
    );
    assert_eq!(
        display_dir_label(Path::new("shaders"), Path::new("/abs/shaders")),
        "shaders"
    );
    let abs = Path::new("/nonexistent/host/workspace/my_shaders");
    assert_eq!(display_dir_label(abs, abs), "my_shaders");
}

#[test]
fn a_with_clause_that_cannot_fit_the_fragment_fails_the_build() {
    let fixture = TempShaderDir::new(
        "mismatch",
        &[
            (
                "norm.tmpl.wgsl",
                "/*! ---\nname: norm\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16, i32)\n--- */\n//!include \"./include/quant4.tmpl.wgsl\" with Scalar = Scalar\n//!match Scalar\n//!else\n//!endmatch\n",
            ),
            (
                "include/quant4.tmpl.wgsl",
                "/*! ---\nname: quant4\ndescription: d\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\nalias _S = Scalar;\n",
            ),
        ],
    );
    let out_dir = fixture.out_dir();
    let err = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect_err("a narrowing forward must be rejected at build time");
    assert_eq!((err.unit(), err.line()), ("norm.tmpl.wgsl", 7));
    assert_eq!(
        err.to_string(),
        "norm.tmpl.wgsl:7: include \"./include/quant4.tmpl.wgsl\" declares `Scalar` as enum(f32, f16), but `with` binds it to `Scalar`, a type parameter over enum(f32, f16, i32)"
    );
    assert!(
        matches!(
            err.kind(),
            ErrorKind::IncludeBindingMismatch { include, param, expected, .. }
                if include == "./include/quant4.tmpl.wgsl"
                    && param == "Scalar"
                    && expected == "enum(f32, f16)"
        ),
        "{err}"
    );
    assert!(!out_dir.join("shader.rs").exists());

    let report = lint_shader_dir(&fixture.root);
    assert_eq!(report.checked, 2);
    assert_eq!(report.errors.len(), 1);
    assert_eq!(
        report.errors[0].to_string(),
        "norm.tmpl.wgsl:7: include \"./include/quant4.tmpl.wgsl\" declares `Scalar` as enum(f32, f16), but `with` binds it to `Scalar`, a type parameter over enum(f32, f16, i32)"
    );
}

#[test]
fn include_binding_mismatch_pins_value_parameter_diagnostic() {
    let fixture = TempShaderDir::new(
        "mismatch-val",
        &[
            (
                "norm.tmpl.wgsl",
                "/*! ---\nname: norm\ndescription: d\nparams:\n  - WITH_MASK = bool := false\n--- */\n//!include \"./include/quant4.tmpl.wgsl\" with WORKGROUP_SIZE = WITH_MASK\n",
            ),
            (
                "include/quant4.tmpl.wgsl",
                "/*! ---\nname: quant4\ndescription: d\nparams:\n  - WORKGROUP_SIZE = u32\n--- */\nconst _WG: u32 = WORKGROUP_SIZE;\n",
            ),
        ],
    );
    let out_dir = fixture.out_dir();
    let err = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect_err("forwarding a bool into a u32 include param must fail");
    assert_eq!(
        err.to_string(),
        "norm.tmpl.wgsl:7: include \"./include/quant4.tmpl.wgsl\" declares `WORKGROUP_SIZE` as u32, but `with` binds it to `WITH_MASK`, a bool value parameter"
    );
}

fn shader(name: &str, relative_with_ext: &str, source: &str, is_fragment: bool) -> Shader {
    let root = shader_root();
    Shader {
        name: name.to_owned(),
        absolute: format!("{}/{relative_with_ext}", root.display()),
        relative_with_ext: relative_with_ext.to_owned(),
        source: source.to_owned(),
        header: Header::parse(relative_with_ext, source).expect("fixture header must parse"),
        is_fragment,
        is_external_include: false,
    }
}

#[test]
fn the_generated_module_embeds_an_absolute_escaped_path() {
    let root = shader_root();
    let rendered = render(
        "shader",
        &root,
        &[shader("norm", "norm.tmpl.wgsl", NORM_SOURCE, false)],
    )
    .expect("the fixture must lower");

    assert!(rendered.starts_with(GENERATED_BANNER), "{rendered}");
    assert!(rendered.contains("pub mod shader {"), "{rendered}");
    assert!(rendered.contains("pub mod norm {"), "{rendered}");
    assert!(
        rendered.contains(&format!(
            "include_str!({:?})",
            format!("{}/norm.tmpl.wgsl", root.display())
        )),
        "{rendered}"
    );
}

#[test]
fn fragments_get_an_entry_rather_than_a_module() {
    let root = shader_root();
    let kernels = [shader("norm", "norm.tmpl.wgsl", NORM_SOURCE, false)];
    let with_fragment = [
        shader("norm", "norm.tmpl.wgsl", NORM_SOURCE, false),
        shader("quant4", "include/quant4.tmpl.wgsl", FRAGMENT_SOURCE, true),
    ];

    let without = render("shader", &root, &kernels).expect("the fixture must lower");
    assert!(!without.contains("FRAGMENTS"), "{without}");

    let with = render("shader", &root, &with_fragment).expect("the fixture must lower");
    assert!(with.contains("pub const FRAGMENTS"), "{with}");
    assert!(with.contains("include/quant4.tmpl.wgsl"), "{with}");
    assert!(!with.contains("pub mod quant4 {"), "{with}");
    assert!(!with.contains("(\"norm\", include_str!"), "{with}");
}

#[test]
fn test_matrix_point_hitting_panic_fails_build_and_lint() {
    let fixture = TempShaderDir::new(
        "matrix-panic",
        &[(
            "norm.tmpl.wgsl",
            "/*! ---\nname: norm\ndescription: d\nparams:\n  - WORKGROUP_SIZE = u32\ntest-matrix:\n  - { WORKGROUP_SIZE: 64 }\n  - { WORKGROUP_SIZE: 13 }\n--- */\n//!if WORKGROUP_SIZE == 13\n//!panic \"WORKGROUP_SIZE ({{WORKGROUP_SIZE}}) must be a multiple of 16\"\n//!endif\n@compute @workgroup_size(WORKGROUP_SIZE) fn main() {}\n",
        )],
    );
    let out_dir = fixture.out_dir();
    let err = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect_err("a test-matrix point that triggers //!panic must fail at build time");
    assert_eq!((err.unit(), err.line()), ("norm.tmpl.wgsl", 11));
    assert!(
        matches!(
            err.kind(),
            ErrorKind::ExplicitPanic { message }
                if message == "WORKGROUP_SIZE (13u) must be a multiple of 16"
        ),
        "{err}"
    );

    let report = lint_shader_dir(&fixture.root);
    assert_eq!(report.checked, 1);
    assert_eq!(report.errors.len(), 1);
    assert_eq!(
        report.errors[0].to_string(),
        "norm.tmpl.wgsl:11: explicit template panic: WORKGROUP_SIZE (13u) must be a multiple of 16"
    );
}

#[test]
fn embed_shader_dir_to_skips_disk_write_when_unchanged() {
    let fixture = TempShaderDir::new("idempotent", &[("norm.tmpl.wgsl", NORM_SOURCE)]);
    let out_dir = fixture.out_dir();
    let generated =
        embed_shader_dir_to(&fixture.root, "shader", &out_dir).expect("first embed must succeed");

    let backdated = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(123);
    let file = fs::File::options()
        .write(true)
        .open(&generated)
        .expect("generated file must open for mtime update");
    file.set_times(fs::FileTimes::new().set_modified(backdated))
        .expect("setting mtime must succeed");
    drop(file);

    let before = fs::metadata(&generated)
        .expect("metadata before second embed")
        .modified()
        .expect("mtime before second embed");

    let generated_again =
        embed_shader_dir_to(&fixture.root, "shader", &out_dir).expect("second embed must succeed");
    assert_eq!(generated, generated_again);

    let after = fs::metadata(&generated)
        .expect("metadata after second embed")
        .modified()
        .expect("mtime after second embed");
    assert_eq!(
        before, after,
        "unchanged generated module must not be rewritten on disk"
    );
}

#[test]
fn cross_point_named_bindings_are_merged_into_bindings_module() {
    let conditional_binding_src = "\
/*! ---
name: grade
description: Conditional preview sampler binding
params:
  - PREVIEW = bool := false
test-matrix:
  - { PREVIEW: false }
  - { PREVIEW: true }
--- */
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(5) var output_tex: texture_storage_2d<rgba16float, write>;
//!if PREVIEW
@group(0) @binding(6) var input_samp: sampler;
//!endif
@compute @workgroup_size(8, 8, 1) fn main() {}
";
    let root = shader_root();
    let rendered = render(
        "shader",
        &root,
        &[shader(
            "grade",
            "grade.tmpl.wgsl",
            conditional_binding_src,
            false,
        )],
    )
    .expect("grade shader must render");

    assert!(
        rendered.contains("pub const INPUT_TEX: u32 = 0;"),
        "must emit point-0 binding INPUT_TEX:\n{rendered}"
    );
    assert!(
        rendered.contains("pub const OUTPUT_TEX: u32 = 5;"),
        "must emit point-0 binding OUTPUT_TEX:\n{rendered}"
    );
    assert!(
        rendered.contains("pub const INPUT_SAMP: u32 = 6;"),
        "must merge point-1 conditional binding INPUT_SAMP into bindings mod:\n{rendered}"
    );
    assert!(
        rendered.contains("::wgsl_tmpl::BindingAccess::Texture"),
        "must classify texture_2d as BindingAccess::Texture:\n{rendered}"
    );
    assert!(
        rendered.contains("::wgsl_tmpl::BindingAccess::StorageTexture"),
        "must classify texture_storage_2d as BindingAccess::StorageTexture:\n{rendered}"
    );
    assert!(
        rendered.contains("::wgsl_tmpl::BindingAccess::Sampler"),
        "must classify sampler as BindingAccess::Sampler:\n{rendered}"
    );
}

#[test]
fn kernel_sorting_before_include_dir_resolves_fragment_type_domain() {
    let fixture = TempShaderDir::new(
        "frag-sort",
        &[
            (
                "add.tmpl.wgsl",
                "/*! ---\nname: add\ndescription: Kernel sorting before include/\ntypes:\n  - Scalar = common.Scalar\ntest-matrix:\n  - { Scalar: f32 }\n--- */\n//!include \"./include/common.tmpl.wgsl\" with Scalar = Scalar\n@compute @workgroup_size(64) fn main() {}\n",
            ),
            (
                "include/common.tmpl.wgsl",
                "/*! ---\nname: common\ndescription: Shared fragment\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\nalias _S = Scalar;\n",
            ),
        ],
    );
    let out_dir = fixture.out_dir();
    let generated = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect("kernel sorting before include/ must still resolve fragment type domain");
    assert!(generated.exists());
    let report = lint_shader_dir(&fixture.root);
    assert!(report.is_ok(), "{:?}", report.errors);
}

#[test]
fn forward_alphabetical_cross_template_type_domain_resolves_via_fixed_point() {
    let fixture = TempShaderDir::new(
        "forward-type-ref",
        &[
            (
                "a.tmpl.wgsl",
                "/*! ---\nname: a\ndescription: References b.Scalar\ntypes:\n  - Scalar = b.Scalar\ntest-matrix:\n  - { Scalar: f16 }\n--- */\nalias _S = Scalar;\n@compute @workgroup_size(64) fn main() {}\n",
            ),
            (
                "b.tmpl.wgsl",
                "/*! ---\nname: b\ndescription: Defines Scalar\ntypes:\n  - Scalar = enum(f32, f16)\ntest-matrix:\n  - { Scalar: f32 }\n--- */\nalias _S = Scalar;\n@compute @workgroup_size(64) fn main() {}\n",
            ),
            (
                "include/alpha.tmpl.wgsl",
                "/*! ---\nname: alpha\ndescription: Fragment referencing later zeta fragment\ntypes:\n  - Scalar = zeta.Scalar\n--- */\nalias _S = Scalar;\n",
            ),
            (
                "include/zeta.tmpl.wgsl",
                "/*! ---\nname: zeta\ndescription: Fragment defining Scalar\ntypes:\n  - Scalar = enum(f32, f16)\n--- */\nalias _S = Scalar;\n",
            ),
        ],
    );
    let out_dir = fixture.out_dir();
    embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect("forward cross-template domain references must resolve");
    let report = lint_shader_dir(&fixture.root);
    assert!(report.is_ok(), "{:?}", report.errors);

    // Cycle must terminate cleanly and report InvalidHeaderSyntax instead of hanging.
    let cyclic = TempShaderDir::new(
        "cycle-type-ref",
        &[
            (
                "a.tmpl.wgsl",
                "/*! ---\nname: a\ndescription: Cycle a\ntypes:\n  - Scalar = b.Scalar\ntest-matrix:\n  - { Scalar: f32 }\n--- */\nalias _S = Scalar;\n",
            ),
            (
                "b.tmpl.wgsl",
                "/*! ---\nname: b\ndescription: Cycle b\ntypes:\n  - Scalar = a.Scalar\ntest-matrix:\n  - { Scalar: f32 }\n--- */\nalias _S = Scalar;\n",
            ),
        ],
    );
    let err = read_shader_dir(&cyclic.root).expect_err("type-ref cycle must fail");
    assert!(
        matches!(err.kind(), ErrorKind::InvalidHeaderSyntax { .. }),
        "{err}"
    );
    let cyclic_report = lint_shader_dir(&cyclic.root);
    assert_eq!(cyclic_report.errors.len(), 2);
}

#[test]
fn collect_rerun_paths_includes_nested_subdirectories() {
    let fixture = TempShaderDir::new(
        "rerun-subdirs",
        &[
            ("norm.tmpl.wgsl", NORM_SOURCE),
            ("include/quant4.tmpl.wgsl", FRAGMENT_SOURCE),
            ("include/nested/helper.tmpl.wgsl", FRAGMENT_SOURCE),
        ],
    );
    let shaders = read_shader_dir(&fixture.root).expect("fixture shaders must read");
    let rerun = collect_rerun_paths(&fixture.root, &shaders);
    assert!(rerun.contains(&fixture.root), "{rerun:?}");
    assert!(
        rerun.contains(&fixture.root.join("include")),
        "include/ subdirectory must be watched for newly added fragments: {rerun:?}"
    );
    assert!(
        rerun.contains(&fixture.root.join("include").join("nested")),
        "nested fragment subdirectory must be watched: {rerun:?}"
    );
    assert!(
        rerun.contains(&fixture.root.join("norm.tmpl.wgsl")),
        "{rerun:?}"
    );
}

#[test]
fn slim_default_omits_precompiled_literals_while_validating_and_reflecting() {
    let fixture = TempShaderDir::new(
        "slim-default",
        &[
            (
                "scale.tmpl.wgsl",
                "/*! ---\nname: scale\ndescription: Scales buffer\nparams:\n  - WORKGROUP_SIZE = u32\n  - DOUBLE = bool := false\ntest-matrix:\n  - { WORKGROUP_SIZE: 64, DOUBLE: false }\n  - { WORKGROUP_SIZE: 128, DOUBLE: true }\n--- */\nstruct Push { n: u32, scale: f32 }\n@group(0) @binding(0) var<storage, read_write> data: array<f32>;\nvar<push_constant> pc: Push;\n@compute @workgroup_size(WORKGROUP_SIZE)\nfn scale_main() {\n//!if DOUBLE\n    data[0] = data[0] * pc.scale * 2.0;\n//!else\n    data[0] = data[0] * pc.scale;\n//!endif\n}\n",
            ),
            (
                "include/util.tmpl.wgsl",
                "/*! ---\nname: util\ndescription: Shared helper\n--- */\nfn helper_val() -> f32 { return 1.0; }\n",
            ),
        ],
    );
    let out_dir = fixture.out_dir();
    let slim_path =
        embed_shader_dir_to(&fixture.root, "shader", &out_dir).expect("slim embed must succeed");
    let slim = fs::read_to_string(&slim_path).expect("slim shader.rs must exist");

    // Slim mode emits empty PRECOMPILED_POINTS and zero embedded expanded WGSL literals.
    assert!(
        slim.contains("pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];"),
        "{slim}"
    );
    assert!(
        !slim.contains("PRECOMPILED_SHARED_0"),
        "slim mode must not emit PRECOMPILED_SHARED_* constants:\n{slim}"
    );
    assert!(
        !slim.contains("data[0] = data[0] * pc.scale * 2.0;"),
        "slim mode must not inline expanded shader body strings:\n{slim}"
    );
    // Full reflection and metadata are preserved identically.
    assert!(slim.contains("pub struct Push {"), "{slim}");
    assert!(
        slim.contains("pub const PUSH_CONSTANT_BYTES: usize = 8;"),
        "{slim}"
    );
    assert!(slim.contains("pub const DATA: u32 = 0;"), "{slim}");
    assert!(slim.contains("pub const POINT_BINDINGS:"), "{slim}");
    assert!(
        slim.contains("pub const ENTRY_POINTS: &[&str] = &[\"scale_main\"];"),
        "{slim}"
    );
    assert!(slim.contains("pub const TEST_MATRIX: &[Params]"), "{slim}");
    assert!(
        slim.contains("pub const ALL_KERNELS: &[KernelMatrixEntry]"),
        "{slim}"
    );

    // Always mode embeds expanded strings inline and is strictly larger than slim mode.
    let always_path = embed_shader_dir_to_with_config(
        &fixture.root,
        "shader_always",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )
    .expect("always embed must succeed");
    let always = fs::read_to_string(&always_path).expect("always shader.rs must exist");
    assert!(
        always.contains("@group(1) @binding(0) var<uniform> pc: Push;"),
        "Always mode must embed lowered WebGPU source:\n{always}"
    );
    assert!(
        slim.len() < always.len(),
        "slim output ({} B) must be smaller than Always output ({} B)",
        slim.len(),
        always.len()
    );

    // WebGPU push-constant slot collisions MUST STILL fail loudly in slim Lazy mode!
    let colliding = TempShaderDir::new(
        "slim-collision",
        &[(
            "bad_slot.tmpl.wgsl",
            "/*! ---\nname: bad_slot\ndescription: Collides with @group(1) @binding(0)\nparams:\n  - USE_PUSH = bool := true\ntest-matrix:\n  - { USE_PUSH: true }\n--- */\nstruct Push { n: u32 }\n@group(1) @binding(0) var<storage, read> occupied: array<u32>;\n//!if USE_PUSH\nvar<push_constant> pc: Push;\n//!endif\n@compute @workgroup_size(64) fn main() {}\n",
        )],
    );
    let coll_err = embed_shader_dir_to(&colliding.root, "shader", &colliding.out_dir())
        .expect_err("slim mode must still catch WebGPU push-constant slot collisions");
    assert!(
        matches!(
            coll_err.kind(),
            ErrorKind::PushConstantSlotCollision {
                group: 1,
                binding: 0
            }
        ),
        "{coll_err}"
    );
}

#[test]
fn incremental_cache_hits_unchanged_and_invalidates_direct_transitive_and_type_dependents() {
    let frag_leaf = "\
/*! ---
name: frag_leaf
description: Leaf fragment
--- */
fn leaf_fn() -> f32 { return 1.0; }
";
    let frag_mid = "\
/*! ---
name: frag_mid
description: Mid fragment including leaf
--- */
//!include \"frag_leaf\"
fn mid_fn() -> f32 { return leaf_fn() + 1.0; }
";
    let kernel_a = "\
/*! ---
name: kernel_a
description: Includes frag_mid transitively pulling frag_leaf
params:
  - GAIN = u32 := 1
test-matrix:
  - { GAIN: 1 }
--- */
//!include \"frag_mid\"
@compute @workgroup_size(GAIN) fn main() { let _x = mid_fn(); }
";
    let kernel_b = "\
/*! ---
name: kernel_b
description: Includes frag_leaf directly
params:
  - GAIN = u32 := 2
test-matrix:
  - { GAIN: 2 }
--- */
//!include \"frag_leaf\"
@compute @workgroup_size(GAIN) fn main() { let _x = leaf_fn(); }
";
    let kernel_c = "\
/*! ---
name: kernel_c
description: Standalone kernel without includes
params:
  - GAIN = u32 := 4
test-matrix:
  - { GAIN: 4 }
--- */
@compute @workgroup_size(GAIN) fn main() {}
";

    let fixture = TempShaderDir::new(
        "inc-cache",
        &[
            ("include/frag_leaf.tmpl.wgsl", frag_leaf),
            ("include/frag_mid.tmpl.wgsl", frag_mid),
            ("kernel_a.tmpl.wgsl", kernel_a),
            ("kernel_b.tmpl.wgsl", kernel_b),
            ("kernel_c.tmpl.wgsl", kernel_c),
        ],
    );
    let out_dir = fixture.out_dir();
    let cfg = EmbedConfig::default();

    // 1. Cold pass: all 5 shaders are cache misses.
    let (gen1, stats1) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect("cold embed must succeed");
    assert_eq!((stats1.hits, stats1.misses), (0, 5));
    let cold_text = fs::read_to_string(&gen1).expect("cold shader.rs");

    // 2. Warm no-op pass: all 5 shaders hit cache and output is bit-identical.
    let (gen2, stats2) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect("warm embed must succeed");
    assert_eq!((stats2.hits, stats2.misses), (5, 0));
    assert_eq!(
        cold_text,
        fs::read_to_string(&gen2).expect("warm shader.rs")
    );

    // 3. Edit standalone `kernel_c`: 4 hits, 1 miss.
    let kernel_c_v2 = kernel_c.replace("fn main() {}", "fn main() { let _v = 2u; }");
    fs::write(fixture.root.join("kernel_c.tmpl.wgsl"), &kernel_c_v2)
        .expect("writing kernel_c v2 must succeed");
    let (_, stats3) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect("1-kernel edit embed must succeed");
    assert_eq!((stats3.hits, stats3.misses), (4, 1));

    // 4. Edit transitive leaf fragment `frag_leaf`: invalidates frag_leaf, frag_mid, kernel_a,
    //    and kernel_b (4 misses), while unrelated `kernel_c` remains a cache hit (1 hit)!
    let frag_leaf_v2 = frag_leaf.replace("1.0", "2.0");
    fs::write(
        fixture.root.join("include/frag_leaf.tmpl.wgsl"),
        &frag_leaf_v2,
    )
    .expect("writing frag_leaf v2 must succeed");
    let (_, stats4) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect("leaf fragment edit embed must succeed");
    assert_eq!((stats4.hits, stats4.misses), (1, 4));

    // 5. Introducing a //!panic in `frag_leaf` MUST invalidate dependent kernels and fail loudly.
    let frag_leaf_broken = format!("{frag_leaf_v2}\n//!panic \"broken leaf\"\n");
    fs::write(
        fixture.root.join("include/frag_leaf.tmpl.wgsl"),
        &frag_leaf_broken,
    )
    .expect("writing broken frag_leaf must succeed");
    let err = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect_err("broken included fragment must fail build loudly");
    assert!(
        matches!(err.kind(), ErrorKind::ExplicitPanic { message } if message == "broken leaf"),
        "{err}"
    );

    // Restore valid `frag_leaf` and corrupt the cache file -> must recover cleanly.
    fs::write(
        fixture.root.join("include/frag_leaf.tmpl.wgsl"),
        &frag_leaf_v2,
    )
    .expect("restoring frag_leaf must succeed");
    let cache_file = cache::ShaderBuildCache::path_for(&out_dir, "shader");
    fs::write(&cache_file, b"CORRUPT_CACHE_PAYLOAD").expect("corrupting cache file must succeed");
    let (_, stats_recovered) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg)
        .expect("corrupt cache must trigger clean cold rebuild");
    assert_eq!((stats_recovered.hits, stats_recovered.misses), (0, 5));

    // 6. Switching mode from Lazy -> Always must invalidate all entries and populate PRECOMPILED_POINTS.
    let always_cfg = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always);
    let (gen_always, stats_always) =
        embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, always_cfg)
            .expect("mode switch to Always must succeed");
    assert_eq!((stats_always.hits, stats_always.misses), (0, 5));
    let always_text = fs::read_to_string(&gen_always).expect("always shader.rs");
    assert!(
        always_text.contains("PRECOMPILED_SHARED_0"),
        "{always_text}"
    );
}

#[test]
fn incremental_cache_invalidates_cross_template_type_domains_and_requires_contracts() {
    // Cross-template `<stem>.<Type>` domain reference without `//!include`.
    let provider = "\
/*! ---
name: dom_provider
description: Defines shared Scalar domain
types:
  - Scalar = enum(f32, f16)
test-matrix:
  - { Scalar: f32 }
--- */
alias _S = Scalar;
@compute @workgroup_size(64) fn main() {}
";
    let consumer = "\
/*! ---
name: dom_consumer
description: Borrows dom_provider.Scalar domain
types:
  - Scalar = dom_provider.Scalar
test-matrix:
  - { Scalar: f32 }
--- */
//!match Scalar
//!case f32
const K: u32 = 1u;
//!case f16
const K: u32 = 2u;
//!endmatch
@compute @workgroup_size(64) fn main() { let _x = K; }
";
    let fixture = TempShaderDir::new(
        "cross-domain-cache",
        &[
            ("dom_provider.tmpl.wgsl", provider),
            ("dom_consumer.tmpl.wgsl", consumer),
        ],
    );
    let out_dir = fixture.out_dir();
    let cfg = EmbedConfig::default();
    let (_, s1) = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone())
        .expect("initial embed must succeed");
    assert_eq!((s1.hits, s1.misses), (0, 2));

    // Widen `dom_provider.Scalar` to include `u32` -> `dom_consumer`'s `//!match Scalar` becomes
    // non-exhaustive and MUST miss cache and fail loudly!
    let widened = provider.replace("enum(f32, f16)", "enum(f32, f16, u32)");
    fs::write(fixture.root.join("dom_provider.tmpl.wgsl"), widened)
        .expect("updating dom_provider must succeed");
    let err = embed_shader_dir_to_inner(&fixture.root, "shader", &out_dir, cfg.clone()).expect_err(
        "widening referenced domain must invalidate consumer and reject non-exhaustive match",
    );
    assert!(
        matches!(err.kind(), ErrorKind::NonExhaustiveMatch { param, .. } if param == "Scalar"),
        "{err}"
    );

    // Fragment `requires:` contract satisfied by a sibling unit: removing the symbol from the
    // sibling must invalidate the including kernel and fail loudly!
    let req_frag = "\
/*! ---
name: req_frag
description: Requires helper_sym from enclosing shader tree
requires:
  - fn helper_sym
--- */
fn use_helper() -> u32 { return helper_sym(); }
";
    let req_user = "\
/*! ---
name: req_user
description: Includes req_frag
--- */
//!include \"req_frag\"
@compute @workgroup_size(64) fn main() { let _v = use_helper(); }
";
    let req_helper = "\
/*! ---
name: req_helper
description: Provides helper_sym
--- */
fn helper_sym() -> u32 { return 7u; }
";
    let req_fixture = TempShaderDir::new(
        "requires-cache",
        &[
            ("include/req_frag.tmpl.wgsl", req_frag),
            ("include/req_helper.tmpl.wgsl", req_helper),
            ("req_user.tmpl.wgsl", req_user),
        ],
    );
    let req_out = req_fixture.out_dir();
    // Make `req_user` include both so expansion succeeds, then remove `fn helper_sym`.
    let req_user_full = "\
/*! ---
name: req_user
description: Includes req_helper and req_frag
--- */
//!include \"req_helper\"
//!include \"req_frag\"
@compute @workgroup_size(64) fn main() { let _v = use_helper(); }
";
    fs::write(req_fixture.root.join("req_user.tmpl.wgsl"), req_user_full)
        .expect("writing req_user must succeed");
    let (_, rs1) = embed_shader_dir_to_inner(&req_fixture.root, "shader", &req_out, cfg.clone())
        .expect("valid requires fixture must succeed");
    assert_eq!((rs1.hits, rs1.misses), (0, 3));

    fs::write(
        req_fixture.root.join("include/req_helper.tmpl.wgsl"),
        "/*! ---\nname: req_helper\ndescription: No longer provides helper_sym\n--- */\nfn other_sym() -> u32 { return 7u; }\n",
    )
    .expect("removing helper_sym must succeed");
    let req_err = embed_shader_dir_to_inner(&req_fixture.root, "shader", &req_out, cfg)
        .expect_err("removing required symbol must invalidate cache and fail");
    assert!(
        matches!(req_err.kind(), ErrorKind::UnsatisfiedIncludeContract { .. }),
        "{req_err}"
    );
}

#[test]
fn parallel_validation_is_bit_deterministic_and_preserves_test_only_companions() {
    let mut files: Vec<(String, String)> = Vec::new();
    files.push((
        "include/shared.tmpl.wgsl".to_owned(),
        "/*! ---\nname: shared\ndescription: Shared math\n--- */\nfn add_one(v: u32) -> u32 { return v + 1u; }\n"
            .to_owned(),
    ));
    for idx in 0..12_u32 {
        let name = format!("kernel_{idx:02}");
        let src = format!(
            "/*! ---\nname: {name}\ndescription: Parallel kernel {idx}\nparams:\n  - BLOCK = u32\ntest-matrix:\n  - {{ BLOCK: 32 }}\n  - {{ BLOCK: 64 }}\n--- */\n//!include \"shared\"\n@group(0) @binding(0) var<storage, read_write> buf: array<u32>;\n@compute @workgroup_size(BLOCK) fn main() {{ buf[0] = add_one({idx}u); }}\n"
        );
        files.push((format!("{name}.tmpl.wgsl"), src));
    }
    let refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let fixture = TempShaderDir::new("parallel-det", &refs);

    let out_a = fixture.root.join("out_a");
    let out_b = fixture.root.join("out_b");
    fs::create_dir_all(&out_a).expect("out_a dir");
    fs::create_dir_all(&out_b).expect("out_b dir");

    let (gen_a1, stats_a1) =
        embed_shader_dir_to_inner(&fixture.root, "shader", &out_a, EmbedConfig::default())
            .expect("parallel run A cold");
    assert_eq!((stats_a1.hits, stats_a1.misses), (0, 13));
    let (gen_a2, stats_a2) =
        embed_shader_dir_to_inner(&fixture.root, "shader", &out_a, EmbedConfig::default())
            .expect("parallel run A warm");
    assert_eq!((stats_a2.hits, stats_a2.misses), (13, 0));
    let (gen_b, stats_b) =
        embed_shader_dir_to_inner(&fixture.root, "shader", &out_b, EmbedConfig::default())
            .expect("parallel run B cold");
    assert_eq!((stats_b.hits, stats_b.misses), (0, 13));

    let text_a1 = fs::read_to_string(&gen_a1).expect("text A1");
    let text_a2 = fs::read_to_string(&gen_a2).expect("text A2");
    let text_b = fs::read_to_string(&gen_b).expect("text B");
    assert_eq!(
        text_a1, text_a2,
        "cold vs warm output must be bit-identical"
    );
    assert_eq!(
        text_a1, text_b,
        "independent parallel runs must be bit-identical"
    );

    // Verify TestOnly mode writes companion files cleanly and cleans up stale ones.
    let out_test_only = fixture.root.join("out_test_only");
    fs::create_dir_all(&out_test_only).expect("out_test_only dir");
    let test_only_cfg = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly);
    let gen_to = embed_shader_dir_to_with_config(
        &fixture.root,
        "shader",
        &out_test_only,
        test_only_cfg.clone(),
    )
    .expect("TestOnly embed must succeed");
    let to_text = fs::read_to_string(&gen_to).expect("TestOnly shader.rs");
    assert!(
        !to_text.contains("PRECOMPILED_SHARED_0"),
        "TestOnly main shader.rs must stay slim without inline WGSL strings:\n{to_text}"
    );
    assert!(
        to_text.contains("#[cfg(test)]\n        pub const PRECOMPILED_POINTS:"),
        "TestOnly must gate PRECOMPILED_POINTS under #[cfg(test)]:\n{to_text}"
    );
    let companion_dir = out_test_only.join("shader_precompiled");
    let companion_11 = companion_dir.join("kernel_11.rs");
    assert!(
        companion_11.is_file(),
        "companion file for kernel_11 must exist"
    );
    let companion_src = fs::read_to_string(&companion_11).expect("companion src");
    assert!(
        companion_src.contains("const PRECOMPILED_SHARED_0: &str ="),
        "{companion_src}"
    );

    // Removing kernel_11.tmpl.wgsl must delete its stale companion file.
    fs::remove_file(fixture.root.join("kernel_11.tmpl.wgsl")).expect("remove kernel_11");
    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_test_only, test_only_cfg)
        .expect("TestOnly embed after kernel removal must succeed");
    assert!(
        !companion_11.exists(),
        "stale companion file must be deleted after kernel removal"
    );
}

#[test]
fn switching_away_from_test_only_removes_stale_precompiled_companion_dir() {
    let fixture = TempShaderDir::new("mode-switch-cleanup", &[("norm.tmpl.wgsl", NORM_SOURCE)]);
    let out_dir = fixture.out_dir();
    let companion_dir = out_dir.join("shader_precompiled");

    let lazy = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy);
    let test_only = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly);
    let always = EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always);

    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_dir, lazy.clone())
        .expect("initial Lazy embed must succeed");
    assert!(
        !companion_dir.exists(),
        "Lazy must not create companion dir"
    );

    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_dir, test_only.clone())
        .expect("TestOnly embed must succeed");
    assert!(
        companion_dir.join("norm.rs").is_file(),
        "TestOnly must populate shader_precompiled/norm.rs"
    );

    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_dir, always)
        .expect("Always embed must succeed");
    assert!(
        !companion_dir.exists(),
        "switching TestOnly -> Always must remove shader_precompiled/"
    );

    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_dir, test_only)
        .expect("second TestOnly embed must succeed");
    assert!(companion_dir.join("norm.rs").is_file());

    embed_shader_dir_to_with_config(&fixture.root, "shader", &out_dir, lazy)
        .expect("switching back to Lazy must succeed");
    assert!(
        !companion_dir.exists(),
        "switching TestOnly -> Lazy must remove shader_precompiled/"
    );
}

#[test]
fn cache_tracks_includes_when_frontmatter_description_contains_block_comment_opener() {
    let dep_ok = "\
/*! ---
name: dep
description: Parameterized dependency fragment
params:
  - GAIN = u32
--- */
fn dep_scale() -> u32 { return GAIN; }
";
    let caller = "\
/*! ---
name: caller
description: Computes a /* b ratio while including dep
params:
  - GAIN = u32
test-matrix:
  - { GAIN: 1 }
--- */
//!include \"dep\" with GAIN = GAIN
@compute @workgroup_size(64) fn main() { let _x = dep_scale(); }
";
    let fixture = TempShaderDir::new(
        "frontmatter-comment-cache",
        &[
            ("include/dep.tmpl.wgsl", dep_ok),
            ("caller.tmpl.wgsl", caller),
        ],
    );
    let out_dir = fixture.out_dir();
    embed_shader_dir_to(&fixture.root, "shader", &out_dir).expect("initial embed must succeed");

    // Break `dep` with an active //!panic under GAIN == 1 (dep has no test-matrix of its own,
    // so only invalidating and re-expanding `caller` catches this error).
    let dep_broken = "\
/*! ---
name: dep
description: Broken dependency fragment
params:
  - GAIN = u32
--- */
//!if GAIN == 1
//!panic \"broken dep\"
//!endif
fn dep_scale() -> u32 { return GAIN; }
";
    fs::write(fixture.root.join("include/dep.tmpl.wgsl"), dep_broken)
        .expect("writing broken dep must succeed");

    let err = embed_shader_dir_to(&fixture.root, "shader", &out_dir)
        .expect_err("breaking dep must invalidate caller cache and fail loudly");
    assert!(
        matches!(err.kind(), ErrorKind::ExplicitPanic { message } if message == "broken dep"),
        "{err}"
    );
}

#[test]
fn invalid_module_name_with_traversal_fails_before_touching_filesystem() {
    let fixture = TempShaderDir::new("traversal-mod", &[("norm.tmpl.wgsl", NORM_SOURCE)]);
    let parent_dir = fixture.root.join("sandbox");
    let out_dir = parent_dir.join("out");
    fs::create_dir_all(&out_dir).expect("sandbox/out must be creatable");

    let err = embed_shader_dir_to_with_config(
        &fixture.root,
        "../escaped_mod",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly),
    )
    .expect_err("path-traversal module name must be rejected");
    assert!(
        matches!(err.kind(), ErrorKind::NotARustModule { name } if name == "../escaped_mod"),
        "{err}"
    );

    let out_entries: Vec<_> = fs::read_dir(&out_dir)
        .expect("reading out_dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("iterating out_dir");
    assert!(
        out_entries.is_empty(),
        "invalid module_name must not create any files/dirs inside out_dir: {out_entries:?}"
    );
    assert!(
        !parent_dir.join("escaped_mod_precompiled").exists(),
        "invalid module_name must not create escaped_mod_precompiled outside out_dir"
    );
    assert!(
        !parent_dir.join("escaped_mod.rs").exists(),
        "invalid module_name must not create escaped_mod.rs outside out_dir"
    );
    assert!(
        !parent_dir.join("escaped_mod.cache").exists(),
        "invalid module_name must not create escaped_mod.cache outside out_dir"
    );
}

#[test]
fn empty_nested_subdirectory_is_tracked_in_rerun_paths() {
    let fixture = TempShaderDir::new("empty-subdir", &[("norm.tmpl.wgsl", NORM_SOURCE)]);
    let empty_sub = fixture.root.join("experimental").join("upcoming");
    fs::create_dir_all(&empty_sub).expect("empty nested subdir must be creatable");
    let shaders = read_shader_dir(&fixture.root).expect("shader dir must read cleanly");
    let rerun = collect_rerun_paths(&fixture.root, &shaders);
    assert!(
        rerun.contains(&empty_sub),
        "initially empty nested subdirectory must be watched by rerun-if-changed: {rerun:?}"
    );
}

#[cfg(unix)]
#[test]
fn directory_symlink_cycle_fails_loudly_without_infinite_recursion() {
    let fixture = TempShaderDir::new("symlink-cycle", &[("norm.tmpl.wgsl", NORM_SOURCE)]);
    let sub = fixture.root.join("nested");
    fs::create_dir_all(&sub).expect("nested dir must be creatable");
    std::os::unix::fs::symlink(&fixture.root, sub.join("loop_back"))
        .expect("unix symlink must succeed");
    let err = read_shader_dir(&fixture.root).expect_err("symlink loop must fail loudly");
    assert!(
        matches!(err.kind(), ErrorKind::Io { message } if message.contains("symlink cycle")),
        "unexpected error for symlink cycle: {err}"
    );
}
