// verification-level: V0
#![forbid(unsafe_code)]
//! Real compiler oracle tests validating `wgsl-tmpl` output against `naga 30.0.2`,
//! `wgsl-parse 0.6.0`, and `wesl 0.6.0`.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

use naga::{
    AddressSpace, ShaderStage as NagaStage, TypeInner,
    back::spv as spv_back,
    front::{spv as spv_front, wgsl},
    valid::{Capabilities, ValidationFlags, Validator},
};
use wgsl_tmpl::{
    ErrorKind, KnownFragments, ShaderStage, TargetDialect, Template, WgslType,
    build_support::{
        SPIRV_MAGIC_WORD, SpirvSanitizeError, audit_no_workgroup_layout_decorations,
        strip_workgroup_array_strides,
    },
    reflect_wgsl_layout, validate_source,
};

type TestResult = Result<(), Box<dyn core::error::Error>>;

static ORACLE_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempOracleDir(PathBuf);

impl TempOracleDir {
    fn create(tag: &str) -> Result<Self, std::io::Error> {
        let seq = ORACLE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wgsl_tmpl_oracle_{tag}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempOracleDir {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::debug!(path = %self.0.display(), error = %err, "cleanup temp oracle dir");
        }
    }
}

fn validate_naga(source: &str, caps: Capabilities) -> TestResult {
    // Dawn/Tint and `wesl` require standard `enable subgroups;`, whereas Naga 30's WGSL parser
    // gates subgroup ops via `Capabilities::SUBGROUP` without yet parsing `enable subgroups;`.
    let naga_src = source.replace("enable subgroups;", "                 ");
    let module = wgsl::parse_str(&naga_src).map_err(|err| {
        format!(
            "naga parse failed:\n{}\n--- source ---\n{source}",
            err.emit_to_string(&naga_src)
        )
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .map_err(|err| format!("naga validation failed: {err:?}\n--- source ---\n{source}"))?;
    Ok(())
}

#[test]
fn naga_validates_vulkan_and_strict_webgpu_expansions_end_to_end() -> TestResult {
    const FRAGMENT: &str = "\
/*! ---
name: reduce_frag
description: subgroup or workgroup lane reduction helper
types:
  - Elem = enum(f32, f16)
params:
  - USE_SUBGROUP = bool := false
--- */
//!if USE_SUBGROUP
fn reduce_val(x: Elem) -> Elem { return subgroupAdd(x); }
//!else
fn reduce_val(x: Elem) -> Elem { return x + x; }
//!endif
";
    const KERNEL: &str = "\
/*! ---
name: full_wgsl_oracle
description: exercises scalars, vectors, matrices, i32::MIN, f16, subgroups, overrides, and push constants
types:
  - Elem = enum(f32, f16)
  - Mat = enum(mat2x2<f32>, mat4x4<f16>)
params:
  - WG = u32 enum(32, 64) := 64
  - MIN_BOUND = i32 := -2147483648
  - SCALE = f32 := 3.4028235e38
  - HALF_BIAS = f16 := 0.5
  - USE_SUBGROUP = bool := false
overrides:
  - @id(0) GAIN_SCALE = f32 := 1.25
test-matrix:
  - { Elem: f32, Mat: mat2x2<f32>, WG: 64, USE_SUBGROUP: false }
  - { Elem: f16, Mat: mat4x4<f16>, WG: 32, USE_SUBGROUP: true }
--- */
//!include \"reduce_frag\" with Elem = Elem, USE_SUBGROUP = USE_SUBGROUP

struct PushParams {
    len: u32,
    pad: u32,
}

var<push_constant> pc: PushParams;
@group(0) @binding(0) var<storage, read_write> buf: array<Elem>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let _zero_mat: Mat = Mat();
    if gid.x < pc.len && MIN_BOUND < 0i && SCALE > 0.0f && f32(HALF_BIAS) > 0.0f && GAIN_SCALE > 0.0f {
        buf[gid.x] = reduce_val(buf[gid.x]) + _zero_mat[0][0];
    }
}
";

    let known = KnownFragments::parse([("include/reduce_frag.tmpl.wgsl", FRAGMENT)])?;
    validate_source("full_wgsl_oracle.tmpl.wgsl", KERNEL, &known)?;

    for (elem, mat, wg, use_sg) in [
        (WgslType::F32, WgslType::Mat2x2F32, 64_u32, false),
        (WgslType::F16, WgslType::Mat4x4F16, 32_u32, true),
    ] {
        let tmpl = Template::new(KERNEL)
            .include("reduce_frag", FRAGMENT)
            .define_type("Elem", elem)
            .define_type("Mat", mat)
            .define_u32("WG", wg)
            .define_bool("USE_SUBGROUP", use_sg);

        // 1. Vulkan dialect uses `var<immediate>` -> passes Naga WITH `Capabilities::IMMEDIATES`.
        let vk = tmpl.expand_for(TargetDialect::Vulkan)?;
        let mut vk_caps = Capabilities::IMMEDIATES | Capabilities::SHADER_FLOAT16;
        if use_sg {
            vk_caps |= Capabilities::SUBGROUP;
        }
        validate_naga(vk.as_str(), vk_caps)?;

        // 2. WebGpu dialect lowers `var<push_constant>` to `@group(1) @binding(0) var<uniform>` ->
        //    MUST pass Naga WITHOUT `Capabilities::IMMEDIATES`!
        let webgpu = tmpl.expand_for(TargetDialect::WebGpu)?;
        let mut wgpu_caps = Capabilities::SHADER_FLOAT16;
        if use_sg {
            wgpu_caps |= Capabilities::SUBGROUP;
        }
        validate_naga(webgpu.as_str(), wgpu_caps)?;
    }

    Ok(())
}

#[test]
fn wesl_compiler_and_wgsl_parse_differential_oracle_parity() -> TestResult {
    let guard = TempOracleDir::create("wesl_diff")?;
    let probe_dir = guard.0.join("probe");
    let probe_src = probe_dir.join("src");
    let target_dir = guard.0.join("target");
    fs::create_dir_all(&probe_src)?;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_lock) = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(|ws| ws.join("Cargo.lock"))
        .filter(|p| p.is_file())
    {
        fs::copy(ws_lock, probe_dir.join("Cargo.lock"))?;
    } else if manifest_dir.join("Cargo.lock").is_file() {
        fs::copy(
            manifest_dir.join("Cargo.lock"),
            probe_dir.join("Cargo.lock"),
        )?;
    }

    fs::write(
        probe_dir.join("Cargo.toml"),
        format!(
            "[package]\n\
             name = \"wesl_differential_oracle\"\n\
             version = \"0.1.0\"\n\
             edition = \"2024\"\n\
             \n\
             [dependencies]\n\
             naga = {{ version = \"30.0.2\", default-features = false, features = [\"wgsl-in\"] }}\n\
             wesl = \"0.6.0\"\n\
             wgsl-parse = \"0.6.0\"\n\
             wgsl-tmpl = {{ path = {:?} }}\n",
            manifest_dir.display().to_string()
        ),
    )?;

    fs::write(
        probe_src.join("main.rs"),
        include_str!("fixtures/wesl_differential_oracle_main.rs"),
    )?;

    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = Command::new(cargo)
        .current_dir(&probe_dir)
        .args(["run", "--offline", "-j", "2"])
        .env("CARGO_TARGET_DIR", &target_dir)
        .output()?;
    assert!(
        out.status.success(),
        "WESL differential oracle failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}

#[test]
fn reflect_wgsl_layout_matches_naga_ir_struct_offsets_sizes_and_bindings() -> TestResult {
    const SHADER: &str = "\
enable f16;

alias HalfVec = vec4<f16>;
const SHIFT: u32 = 2u;
const TOTAL: u32 = ((1u << SHIFT) | 2u) + (3u & 1u);

struct InnerLeaf {
    half_quad: HalfVec,
    scalar_h: f16,
    @align(16) vec_three: vec3<f32>,
    @size(12) tail_u32: u32,
}

struct OuterFrame {
    @align(32) rot: mat3x3<f32>,
    half_mat: mat2x4<f16>,
    leaves: array<InnerLeaf, TOTAL>,
}

struct PushBlock {
    gain: f32,
    count: u32,
    tint: vec2<f32>,
}

var<immediate> pc: PushBlock;
@group(0) @binding(0) var<storage, read> src_frames: array<OuterFrame>;
@group(0) @binding(2) var<storage, read_write> dst_vals: array<f32>;
@group(1) @binding(1) var<uniform> cfg_frame: OuterFrame;
@group(2) @binding(0) var samp: sampler;
@group(2) @binding(3) var tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(vi), 0.0, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return textureSampleLevel(tex, samp, vec2<f32>(0.5, 0.5), 0.0);
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < pc.count {
        dst_vals[gid.x] = src_frames[0].leaves[0].vec_three.x * pc.gain + cfg_frame.rot[0].x;
    }
}
";

    let module = wgsl::parse_str(SHADER).map_err(|err| err.emit_to_string(SHADER))?;
    let mut validator = Validator::new(
        ValidationFlags::all(),
        Capabilities::IMMEDIATES | Capabilities::SHADER_FLOAT16,
    );
    let _info = validator.validate(&module)?;

    let reflected = reflect_wgsl_layout(SHADER);

    // 1. Struct byte-size parity against Naga's validated `TypeInner::Struct { span, .. }`:
    for s in &reflected.structs {
        let (_, naga_ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(s.wgsl_name.as_str()))
            .ok_or_else(|| format!("missing struct `{}` in Naga IR", s.wgsl_name))?;
        let TypeInner::Struct { span, .. } = naga_ty.inner else {
            return Err(format!("expected TypeInner::Struct for `{}`", s.wgsl_name).into());
        };
        assert_eq!(
            s.size,
            usize::try_from(span)?,
            "struct `{}` byte size mismatch vs Naga IR",
            s.wgsl_name
        );
    }
    assert_eq!(reflected.structs.len(), 3);

    // 2. Immediate / push-constant byte size parity against Naga's `AddressSpace::Immediate` global:
    let (_, imm_var) = module
        .global_variables
        .iter()
        .find(|(_, gv)| gv.space == AddressSpace::Immediate)
        .ok_or("missing Immediate global in Naga IR")?;
    let TypeInner::Struct { span: imm_span, .. } = module.types[imm_var.ty].inner else {
        return Err("expected struct Immediate type".into());
    };
    assert_eq!(reflected.push_constant_bytes, usize::try_from(imm_span)?);

    // 3. `@group` / `@binding` resource table parity against Naga's `global_variables`:
    let mut naga_bindings: Vec<(String, u32, u32)> = module
        .global_variables
        .iter()
        .filter_map(|(_, gv)| {
            let b = gv.binding.as_ref()?;
            let name = gv.name.clone()?;
            Some((name, b.group, b.binding))
        })
        .collect();
    naga_bindings.sort_by_key(|(_, g, b)| (*g, *b));
    let reflected_bindings: Vec<(String, u32, u32)> = reflected
        .named_bindings
        .iter()
        .map(|(name, slot)| (name.clone(), slot.group, slot.binding))
        .collect();
    assert_eq!(reflected_bindings, naga_bindings);

    // 4. Entry-point declaration order and stage parity against Naga's `entry_points`:
    let naga_eps: Vec<(String, ShaderStage)> = module
        .entry_points
        .iter()
        .map(|ep| {
            let st = match ep.stage {
                NagaStage::Vertex => ShaderStage::Vertex,
                NagaStage::Fragment => ShaderStage::Fragment,
                NagaStage::Compute => ShaderStage::Compute,
                other => panic!("unexpected Naga stage: {other:?}"),
            };
            (ep.name.clone(), st)
        })
        .collect();
    assert_eq!(reflected.entry_point_stages, naga_eps);

    Ok(())
}

#[test]
fn spirv_sanitize_strips_workgroup_strides_and_roundtrips_through_naga_spv() -> TestResult {
    const KERNEL: &str = "\
struct SharedTile {
    weights: array<vec4<f32>, 8>,
    bias: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<storage, read_write> io_tiles: array<SharedTile>;
var<workgroup> wg_tile: SharedTile;
var<workgroup> wg_scratch: array<vec4<f32>, 32>;
var<private> priv_hist: array<u32, 4>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) lid: u32) {
    var fn_local: array<f32, 4>;
    fn_local[0] = io_tiles[0].bias;
    priv_hist[lid % 4u] = lid;
    wg_scratch[lid] = io_tiles[0].weights[lid % 8u] + vec4<f32>(fn_local[0]);
    if lid == 0u {
        wg_tile = io_tiles[0];
    }
    workgroupBarrier();
    if lid == 0u {
        io_tiles[0].weights[0] = wg_scratch[0] + wg_tile.weights[0] + vec4<f32>(f32(priv_hist[0]));
    }
}
";

    let module = wgsl::parse_str(KERNEL).map_err(|err| err.emit_to_string(KERNEL))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator.validate(&module)?;

    let spv_opts = spv_back::Options {
        lang_version: (1, 3),
        ..spv_back::Options::default()
    };
    let mut words = spv_back::write_vec(&module, &info, &spv_opts, None)?;

    // 1. Raw Naga SPIR-V decorates `Workgroup` / `Private` / `Function` composites with
    //    `ArrayStride` / `Offset`, which `audit_no_workgroup_layout_decorations` must catch!
    match audit_no_workgroup_layout_decorations(&words) {
        Ok(()) => panic!("expected raw Naga SPIR-V to violate VUID-StandaloneSpirv-None-10684"),
        Err(violations) => assert_ne!(violations.len(), 0, "{violations:?}"),
    }

    // 2. Sanitize in place (cloning `SharedTile` so `StorageBuffer` keeps `Offset`/`ArrayStride`
    //    while `Workgroup` gets a clean undecorated clone) and verify audit + idempotency:
    let modified = strip_workgroup_array_strides(&mut words)?;
    assert!(
        modified > 0,
        "sanitizer must modify raw Naga workgroup SPIR-V"
    );
    audit_no_workgroup_layout_decorations(&words)
        .map_err(|errs| format!("post-sanitize SPIR-V audit failed: {}", errs.join("; ")))?;
    let modified_again = strip_workgroup_array_strides(&mut words)?;
    assert_eq!(
        modified_again, 0,
        "second pass on sanitized SPIR-V must be a no-op"
    );

    // 3. Re-parse sanitized SPIR-V words through `naga::front::spv` and validate the resulting IR!
    let mut spv_bytes = Vec::with_capacity(words.len() * 4);
    for &w in &words {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let reparsed = spv_front::parse_u8_slice(&spv_bytes, &spv_front::Options::default())?;
    let mut revalidator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    revalidator.validate(&reparsed)?;

    // 4. Malformed SPIR-V headers fail loudly with structured errors:
    let mut short_words = vec![SPIRV_MAGIC_WORD, 1, 2];
    assert!(matches!(
        strip_workgroup_array_strides(&mut short_words),
        Err(SpirvSanitizeError::HeaderTooShort { word_count: 3 })
    ));
    let mut bad_magic = vec![0xDEAD_BEEF, 0x0001_0300, 0, 8, 0];
    assert!(matches!(
        strip_workgroup_array_strides(&mut bad_magic),
        Err(SpirvSanitizeError::InvalidMagic { found: 0xDEAD_BEEF })
    ));

    Ok(())
}

#[test]
fn conformance_edge_cases_override_panic_requires_reachability_and_directive_hoisting() -> TestResult
{
    const OVERRIDE_ASSERT_SRC: &str = "\
/*! ---
name: ov_diag
description: override placeholder interpolation in assert and panic
params:
  - MODE = u32 := 1
overrides:
  - @id(0) ALPHA = f32 := 2.5
  - BETA = u32
--- */
//!assert MODE == 0 : \"bad mode {{MODE}} with {{ALPHA}} and {{BETA}}\"
@compute @workgroup_size(1)
fn main() {
    let _x = f32(BETA) + ALPHA + f32(MODE);
}
";
    const FRAG_NEEDS_HELPER: &str = "\
/*! ---
name: consumer_frag
description: requires helper_fn
requires:
  - fn helper_fn
--- */
fn call_helper() -> f32 { return helper_fn(); }
";
    const UNINCLUDED_PROVIDER: &str = "\
/*! ---
name: unrelated_provider
description: defines helper_fn but is never included by root
--- */
fn helper_fn() -> f32 { return 1.0; }
";
    const ROOT_MISSING_PROVIDER: &str = "\
/*! ---
name: root_missing
description: includes consumer_frag without unrelated_provider
--- */
//!include \"consumer_frag\"
@compute @workgroup_size(1)
fn main() { let _v = call_helper(); }
";
    const PUSH_FRAG: &str = "\
/*! ---
name: push_frag
description: declares group(1) binding(0)
--- */
@group(1) @binding(0) var<uniform> frag_u: vec4<f32>;
";
    const PUSH_ROOT: &str = "\
/*! ---
name: push_root
description: uses var<push_constant> alongside push_frag
--- */
//!include \"push_frag\"
var<push_constant> pc: vec4<f32>;
@compute @workgroup_size(1)
fn main() { let _x = pc.x + frag_u.x; }
";
    const F16_HELPER_FRAG: &str = "\
/*! ---
name: f16_helper
description: contributes enable f16 mid-module
--- */
enable f16;
fn half_one() -> f16 { return 1.0h; }
";
    const F16_CALLER: &str = "\
/*! ---
name: f16_caller
description: declares struct before including f16_helper
--- */
struct Out { v: f32 }
@group(0) @binding(0) var<storage, read_write> out_buf: Out;
//!include \"f16_helper\"
@compute @workgroup_size(1)
fn main() { out_buf.v = f32(half_one()); }
";
    const WESL_IMPORT_MOD: &str = "\
/*! ---
name: wesl_imp
description: has WESL import
--- */
import package::foo::bar;
@compute @workgroup_size(1) fn main() {}
";

    // 1. `{{OVERRIDE_NAME}}` interpolates cleanly in `//!panic` and `//!assert`:
    validate_source(
        "ov_diag.tmpl.wgsl",
        OVERRIDE_ASSERT_SRC,
        &KnownFragments::new(),
    )?;
    let err = Template::new(OVERRIDE_ASSERT_SRC)
        .expand()
        .expect_err("MODE == 1 must trip //!assert");
    assert!(
        matches!(
            err.kind(),
            ErrorKind::AssertionFailed { message, .. }
                if message == "bad mode 1u with 2.5f and <override BETA>"
        ),
        "unexpected assertion error: {err:?}"
    );

    // 2. Unincluded fragment in `KnownFragments` must NOT falsely satisfy `requires:` during `validate_source`:
    let known_frags = KnownFragments::parse([
        ("include/consumer_frag.tmpl.wgsl", FRAG_NEEDS_HELPER),
        ("include/unrelated_provider.tmpl.wgsl", UNINCLUDED_PROVIDER),
    ])?;
    let req_err = validate_source(
        "root_missing.tmpl.wgsl",
        ROOT_MISSING_PROVIDER,
        &known_frags,
    )
    .expect_err("unincluded fragment must not satisfy requires");
    assert!(matches!(
        req_err.kind(),
        ErrorKind::UnsatisfiedIncludeContract { .. }
    ));

    // 3. Cross-fragment `PushConstantSlotCollision` caught at `validate_source` time:
    let push_known = KnownFragments::parse([("include/push_frag.tmpl.wgsl", PUSH_FRAG)])?;
    let slot_err = validate_source("push_root.tmpl.wgsl", PUSH_ROOT, &push_known)
        .expect_err("cross-fragment push-slot collision must fail validate_source");
    assert!(matches!(
        slot_err.kind(),
        ErrorKind::PushConstantSlotCollision {
            group: 1,
            binding: 0
        }
    ));

    // 4. Strict `webgpu-push-slot:` rejects prefix/trailing junk, and `requires:` rejects WGSL keywords:
    for bad_header in [
        "/*! ---\nname: t\ndescription: d\nwebgpu-push-slot: my_group(2) my_binding(0) junk\n--- */\n@compute @workgroup_size(1) fn main() {}\n",
        "/*! ---\nname: t\ndescription: d\nrequires:\n  - fn struct\n--- */\nfn f() {}\n",
    ] {
        let h_err = validate_source("t.tmpl.wgsl", bad_header, &KnownFragments::new())
            .expect_err("malformed header must fail");
        assert!(matches!(
            h_err.kind(),
            ErrorKind::InvalidHeaderSyntax { .. }
        ));
    }

    // 5. Mid-module `enable f16;` inside an `//!include` fragment is hoisted above declarations in `Vulkan` and `WebGpu` so Naga validates it:
    let vk_hoisted = Template::new(F16_CALLER)
        .include("f16_helper", F16_HELPER_FRAG)
        .expand_for(TargetDialect::Vulkan)?;
    validate_naga(vk_hoisted.as_str(), Capabilities::SHADER_FLOAT16)?;
    let wgpu_hoisted = Template::new(F16_CALLER)
        .include("f16_helper", F16_HELPER_FRAG)
        .expand_for(TargetDialect::WebGpu)?;
    validate_naga(wgpu_hoisted.as_str(), Capabilities::SHADER_FLOAT16)?;

    // 6. Lowering WESL `import` statements to `TargetDialect::Vulkan` or `WebGpu` fails loudly with `InvalidWeslImport`:
    for non_wesl_dialect in [TargetDialect::Vulkan, TargetDialect::WebGpu] {
        let imp_err = Template::new(WESL_IMPORT_MOD)
            .expand_for(non_wesl_dialect)
            .expect_err("Vulkan/WebGpu must reject WESL imports");
        assert!(matches!(
            imp_err.kind(),
            ErrorKind::InvalidWeslImport { .. }
        ));
    }

    Ok(())
}
