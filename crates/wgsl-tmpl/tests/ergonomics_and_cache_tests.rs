// verification-level: V0
#![forbid(unsafe_code)]
//! End-to-end tests for strong typing, shared complex structs (`PaddedVec3`, `struct` type
//! params, `bytemuck::Pod` derives), hardware feature detection & multi-tier fallback validation,
//! cross-crate/cross-directory fragment reuse & WESL package export, and multi-tier caching.

use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use naga::{
    TypeInner,
    back::spv as spv_back,
    front::{spv as spv_front, wgsl},
    valid::{Capabilities, ValidationFlags, Validator},
};
use wgsl_tmpl::{
    CompiledCacheConfig, CompiledShaderCache, CompiledShaderKey, DeviceFeatures, ErrorKind,
    ExpansionCache, FeatureTier, KnownFragments, PaddedVec3, PaddedVec3F16, ScalarValue,
    ShaderFeature, ShaderStage, TargetDialect, Template, WgslType,
    build_support::{
        EmbedConfig, PrecompiledPointsMode, SpirvPrebakeInput, embed_shader_dir_to_with_config,
        export_wesl_package_dir, prebake_spirv_module,
    },
    reflect_wgsl_layout, source_fingerprint_128, validate_source, wesl_feature_matrix,
};

type TestResult = Result<(), Box<dyn core::error::Error>>;

static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(tag: &str) -> Result<Self, std::io::Error> {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("wgsl_tmpl_ergo_{tag}_{}_{seq}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if self.0.exists()
            && let Err(err) = fs::remove_dir_all(&self.0)
        {
            tracing::debug!(path = %self.0.display(), error = %err, "cleanup temp test dir");
        }
    }
}

fn copy_workspace_lock(dest_crate_dir: &std::path::Path) -> std::io::Result<()> {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_lock) = manifest_dir
        .parent()
        .and_then(std::path::Path::parent)
        .map(|ws| ws.join("Cargo.lock"))
        .filter(|p| p.is_file())
    {
        fs::copy(ws_lock, dest_crate_dir.join("Cargo.lock"))?;
    } else if manifest_dir.join("Cargo.lock").is_file() {
        fs::copy(
            manifest_dir.join("Cargo.lock"),
            dest_crate_dir.join("Cargo.lock"),
        )?;
    }
    Ok(())
}

fn run_offline_probe(crate_dir: &std::path::Path, target_dir: &std::path::Path) -> TestResult {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let run_out = Command::new(&cargo)
        .current_dir(crate_dir)
        .args(["run", "--offline", "-j", "2"])
        .env("CARGO_TARGET_DIR", target_dir)
        .output()?;
    assert!(
        run_out.status.success(),
        "probe run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr),
    );
    let doc_out = Command::new(&cargo)
        .current_dir(crate_dir)
        .args(["doc", "--offline", "-j", "2", "--no-deps"])
        .env("CARGO_TARGET_DIR", target_dir)
        .env("RUSTDOCFLAGS", "-D warnings")
        .output()?;
    assert!(
        doc_out.status.success(),
        "probe rustdoc failed:\nstderr:\n{}",
        String::from_utf8_lossy(&doc_out.stderr),
    );
    Ok(())
}

fn naga_caps_for(features: DeviceFeatures) -> Capabilities {
    let mut caps = Capabilities::empty();
    if features.contains(ShaderFeature::PushConstants) {
        caps |= Capabilities::IMMEDIATES;
    }
    if features.contains(ShaderFeature::F16) {
        caps |= Capabilities::SHADER_FLOAT16;
    }
    if features.contains(ShaderFeature::Subgroups) {
        caps |= Capabilities::SUBGROUP;
    }
    caps
}

fn compile_wgsl_with_overrides_to_spirv(
    source: &str,
    caps: Capabilities,
    overrides: &[(&str, f64)],
) -> Result<Vec<u32>, String> {
    let sanitized = source.replace("enable subgroups;", "                 ");
    let module = wgsl::parse_str(&sanitized).map_err(|e| e.emit_to_string(&sanitized))?;
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    let info = validator
        .validate(&module)
        .map_err(|e| format!("naga validation error: {e:?}\n{source}"))?;
    let constants: naga::back::PipelineConstants =
        overrides.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
    let (specialized, spec_info) =
        naga::back::pipeline_constants::process_overrides(&module, &info, None, &constants)
            .map_err(|e| format!("process_overrides failed: {e}"))?;
    let opts = spv_back::Options {
        lang_version: (1, 3),
        ..spv_back::Options::default()
    };
    spv_back::write_vec(&specialized, &spec_info, &opts, None)
        .map_err(|e| format!("spv write failed: {e}"))
}

fn compile_wgsl_to_spirv(source: &str, caps: Capabilities) -> Result<Vec<u32>, String> {
    compile_wgsl_with_overrides_to_spirv(source, caps, &[])
}

fn write_scene_shader_module(
    root: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<PathBuf, Box<dyn core::error::Error>> {
    const SCENE_FRAG: &str = "\
/*! ---
name: scene_types
description: Shared complex structs, struct type domain, and blend enum
types:
  - Payload = enum(vec4<f32>, struct CompactItem, struct RichItem) := struct CompactItem
params:
  - BLEND_MODE = u32 enum(0, 1, 2) := 0
--- */
alias _P = Payload;
const _BM: u32 = BLEND_MODE;

struct CompactItem {
    packed: vec4<u32>,
}

struct RichItem {
    albedo: vec4<f32>,
    normal: vec3<f32>,
    roughness: f32,
}

struct LightSample {
    pos: vec3<f32>,
    intensity: f32,
}

struct CameraRig {
    view_proj: mat4x4<f32>,
    frustum_dirs: array<vec3<f32>, 4>,
    lights: array<LightSample, 2>,
}

struct StandalonePalette {
    stops: array<vec3<u32>, 3>,
    count: u32,
}
";

    const SHADER_A: &str = "\
/*! ---
name: surface_lit
description: Evaluates generic Payload with shared CameraRig, bounds, and overrides
types:
  - Payload = scene_types.Payload := struct CompactItem
params:
  - BLEND_MODE = scene_types.BLEND_MODE := 1
  - EXPOSURE = f32(0.1..=8.0) := 1.0
  - HALF_KNEE = f16(0.0..=16.0) := 1.0
overrides:
  - @id(0) ENABLE_DITHER = bool := true
  - GAMMA = f32 := 2.2
test-matrix:
  - { Payload: CompactItem, BLEND_MODE: 0, EXPOSURE: 1.0 }
  - { Payload: RichItem, BLEND_MODE: 1, EXPOSURE: 2.0 }
  - { Payload: vec4<f32>, BLEND_MODE: 2, EXPOSURE: 0.5 }
--- */
//!include \"scene_types\" with Payload = Payload, BLEND_MODE = BLEND_MODE

@group(0) @binding(0) var<uniform> camera: CameraRig;
@group(0) @binding(1) var<storage, read> items: array<Payload>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn unpack_payload(p: Payload) -> vec4<f32> {
//!match Payload
//!case CompactItem
    return vec4<f32>(p.packed);
//!case RichItem
    return vec4<f32>(p.albedo.rgb * p.roughness + p.normal * 0.01, p.albedo.a);
//!case vec4<f32>
    return p;
//!endmatch
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var c = unpack_payload(items[gid.x]) * EXPOSURE + vec4<f32>(f32(HALF_KNEE) * 0.0);
    if BLEND_MODE == 1u {
        c = c + vec4<f32>(camera.frustum_dirs[0], 0.0);
    } else if BLEND_MODE == 2u {
        c = c * camera.lights[0].intensity;
    }
    if ENABLE_DITHER {
        c = pow(max(c, vec4<f32>(0.0)), vec4<f32>(1.0 / GAMMA));
    }
    out_rgba[gid.x] = c;
}
";

    const SHADER_B: &str = "\
/*! ---
name: surface_wire
description: Shares BlendMode and CameraRig with surface_lit
params:
  - BLEND_MODE = scene_types.BLEND_MODE := 0
test-matrix:
  - { BLEND_MODE: 0 }
--- */
//!include \"scene_types\" with BLEND_MODE = BLEND_MODE
@group(0) @binding(0) var<uniform> camera: CameraRig;
@compute @workgroup_size(1)
fn main() {
    let _x = camera.frustum_dirs[0].x + f32(BLEND_MODE);
}
";

    let shader_dir = root.join("shaders");
    let inc_dir = shader_dir.join("include");
    fs::create_dir_all(&inc_dir)?;
    fs::write(inc_dir.join("scene_types.tmpl.wgsl"), SCENE_FRAG)?;
    fs::write(shader_dir.join("surface_lit.tmpl.wgsl"), SHADER_A)?;
    fs::write(shader_dir.join("surface_wire.tmpl.wgsl"), SHADER_B)?;
    Ok(embed_shader_dir_to_with_config(
        &shader_dir,
        "scene_shaders",
        out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy)
            .with_struct_derives(["::core::default::Default"]),
    )?)
}

fn assert_padded_vec3_naga_ir_and_struct_domain_guard() -> TestResult {
    const BAD_STRUCT_TYPE: &str = "\
/*! ---
name: bad_st
description: references undeclared struct type
types:
  - Item = enum(f32, struct MissingStruct)
--- */
alias A = Item;
";
    const HALF_ARR_WGSL: &str = "\
enable f16;
struct HalfArrayBlock {
    dirs: array<vec3<f16>, 3>,
    vecs: array<vec3<f32>, 2>,
}
@group(0) @binding(0) var<storage, read> hb: HalfArrayBlock;
@compute @workgroup_size(1) fn main() { let _v = f32(hb.dirs[0].x) + hb.vecs[1].z; }
";
    let Err(bad_err) = validate_source("bad_st.tmpl.wgsl", BAD_STRUCT_TYPE, &KnownFragments::new())
    else {
        return Err("undeclared struct domain variant must fail validate_source".into());
    };
    assert!(matches!(
        bad_err.kind(),
        ErrorKind::UnknownDomainType { .. }
    ));

    let pv = PaddedVec3::new(1.0_f32, 2.0, 3.0);
    assert_eq!(pv.to_array(), [1.0, 2.0, 3.0]);
    assert!(pv.pad.abs() <= f32::EPSILON);
    let pvh = PaddedVec3F16::from([0x3c00_u16, 0x4000, 0x4200]);
    assert_eq!(<[u16; 3]>::from(pvh), [0x3c00, 0x4000, 0x4200]);

    let naga_mod = wgsl::parse_str(HALF_ARR_WGSL)?;
    let (_, naga_ty) = naga_mod
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some("HalfArrayBlock"))
        .ok_or("missing HalfArrayBlock")?;
    let TypeInner::Struct { span, .. } = naga_ty.inner else {
        return Err("expected struct".into());
    };
    let reflected_hb = reflect_wgsl_layout(HALF_ARR_WGSL);
    let [hb_struct] = reflected_hb.structs.as_slice() else {
        return Err("expected single reflected struct".into());
    };
    assert_eq!(hb_struct.size, usize::try_from(span)?);
    Ok(())
}

fn write_complex_probe_fixtures(
    root: &std::path::Path,
) -> Result<(PathBuf, PathBuf, PathBuf), Box<dyn core::error::Error>> {
    const POD_SHADER: &str = "\
/*! ---
name: pod_frame
description: Zero-copy bytemuck Pod uniform frame with nested struct and matrix
--- */
struct PodFog {
    color: vec4<f32>,
    density: f32,
    start_m: f32,
    end_m: f32,
    enabled: u32,
}
struct PodFrameUniform {
    view_proj: mat4x4<f32>,
    frustum_dirs: array<vec3<f32>, 2>,
    fog: PodFog,
    viewport_px: vec2<f32>,
    time_s: f32,
    frame_idx: u32,
}
@group(0) @binding(0) var<uniform> frame: PodFrameUniform;
@compute @workgroup_size(1) fn main() { let _v = frame.fog.density + frame.time_s; }
";
    const METAL_SHADER: &str = "\
/*! ---
name: msl_scale
description: Metal kernel exercising select_best_supported, bounds, and overrides
params:
  - GAIN = f32(0.0..=4.0) := 1.0
overrides:
  - @id(0) FAST_MATH = bool := true
test-matrix:
  - { GAIN: 1.0 }
--- */
kernel void msl_scale(device float* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (FAST_MATH) { buf[gid] *= GAIN; }
}
";
    const GLSL_SHADER: &str = "\
/*! ---
name: glsl_scale
description: GLSL kernel exercising select_best_supported, bounds, and overrides
params:
  - GAIN = f32(0.0..=4.0) := 2.0
test-matrix:
  - { GAIN: 2.0 }
--- */
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Buf { float data[]; };
void main() { data[gl_GlobalInvocationID.x] *= GAIN; }
";
    let out_dir = root.join("out");
    let pod_dir = root.join("pod_shaders");
    let poly_dir = root.join("poly_shaders");
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&pod_dir)?;
    fs::create_dir_all(&poly_dir)?;
    fs::write(pod_dir.join("pod_frame.tmpl.wgsl"), POD_SHADER)?;
    fs::write(poly_dir.join("msl_scale.tmpl.metal"), METAL_SHADER)?;
    fs::write(poly_dir.join("glsl_scale.tmpl.glsl"), GLSL_SHADER)?;
    let pod_gen_rs = embed_shader_dir_to_with_config(
        &pod_dir,
        "pod_shaders",
        &out_dir,
        EmbedConfig::new().with_struct_derives([
            "::core::default::Default",
            "::bytemuck::Zeroable",
            "::bytemuck::Pod",
        ]),
    )?;
    let poly_gen_rs = embed_shader_dir_to_with_config(
        &poly_dir,
        "poly_shaders",
        &out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Lazy),
    )?;
    Ok((out_dir, pod_gen_rs, poly_gen_rs))
}

#[test]
fn padded_vec3_arrays_match_naga_ir_and_complex_shared_types_work_end_to_end() -> TestResult {
    assert_padded_vec3_naga_ir_and_struct_domain_guard()?;
    let scratch = ScratchDir::create("complex_types")?;
    let (out_dir, pod_gen_rs, poly_gen_rs) = write_complex_probe_fixtures(&scratch.0)?;
    let gen_rs = write_scene_shader_module(&scratch.0, &out_dir)?;

    let probe = scratch.0.join("probe");
    let probe_src = probe.join("src");
    let target = scratch.0.join("target");
    fs::create_dir_all(&probe_src)?;
    copy_workspace_lock(&probe)?;
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    fs::write(
        probe.join("Cargo.toml"),
        format!(
            "[package]\nname = \"complex_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [dependencies]\n\
             bytemuck = {{ version = \"1.25.2\", features = [\"derive\"] }}\n\
             naga = {{ version = \"30.0.2\", default-features = false, features = [\"wgsl-in\", \"spv-out\"] }}\n\
             wgsl-tmpl = {{ path = {manifest_dir:?} }}\n"
        ),
    )?;
    fs::write(
        probe_src.join("main.rs"),
        format!(
            r#"#![forbid(unsafe_code)]
#![deny(warnings, missing_docs)]
//! Verifies hoisted complex structs, struct type params, shared value enums, bounds, overrides,
//! zero-copy `bytemuck::Pod` derives, and `.tmpl.metal`/`.tmpl.glsl` parity.

include!({gen_path:?});
include!({pod_gen_path:?});
include!({poly_gen_path:?});

fn main() {{
    // 1. Shared structs (including unincluded StandalonePalette!) and shared BlendMode enum hoisted:
    let cam = scene_shaders::CameraRig {{
        view_proj: [[1.0; 4]; 4],
        frustum_dirs: [wgsl_tmpl::PaddedVec3::new(0.0, 0.0, -1.0); 4],
        lights: [scene_shaders::LightSample {{ pos: [0.0, 5.0, 0.0], intensity: 2.0 }}; 2],
    }};
    assert_eq!(size_of_val(&cam), scene_shaders::CameraRig::WGSL_SIZE);
    assert_eq!(scene_shaders::CameraRig::WGSL_SIZE, 160);
    assert_eq!(scene_shaders::StandalonePalette::WGSL_SIZE, 64);
    let _zeroed_cam = scene_shaders::CameraRig::default();
    const _: () = scene_shaders::CameraRig::assert_host_layout::<scene_shaders::surface_lit::CameraRig>();
    const _: () = scene_shaders::CameraRig::assert_host_size::<[u8; 160]>();

    // Pass the EXACT SAME BlendMode enum value to both shaders without conversion:
    let shared_mode = scene_shaders::BlendMode::V1;
    let wire_wgsl = scene_shaders::surface_wire::Params::builder()
        .blend_mode(shared_mode)
        .build()
        .expand()
        .expect("wire expand");
    assert!(wire_wgsl.contains("const BLEND_MODE: u32 = 1u;"));

    // 2. Validate EVERY Payload variant (CompactItem, RichItem, vec4<f32>) through real Naga!
    for payload in scene_shaders::Payload::ALL {{
        let p = scene_shaders::surface_lit::Params::builder()
            .payload(*payload)
            .blend_mode(shared_mode)
            .exposure(scene_shaders::surface_lit::bounds::EXPOSURE_MAX)
            .build()
            .validate()
            .expect("in-range params must validate");
        let cached = p.expand_cached_for(wgsl_tmpl::TargetDialect::WebGpu).expect("expand");
        let cached2 = p.expand_cached_for(wgsl_tmpl::TargetDialect::WebGpu).expect("cache hit");
        assert!(std::sync::Arc::ptr_eq(cached.as_arc_str(), cached2.as_arc_str()));

        let module = naga::front::wgsl::parse_str(cached.as_str()).expect("naga parse");
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16,
        );
        v.validate(&module).expect("naga validate struct TypeParam specialization");
    }}

    // 3. Eager `Params::validate()` catches out-of-range and NaN before shader expansion:
    let bad_range = scene_shaders::surface_lit::Params::builder()
        .exposure(99.0)
        .build()
        .validate()
        .expect_err("exposure > 8.0 must fail validate()");
    assert!(matches!(bad_range.kind(), wgsl_tmpl::ErrorKind::ValueOutOfRange {{ .. }}));
    let bad_nan = scene_shaders::surface_lit::Params::builder()
        .exposure(f32::NAN)
        .build()
        .validate()
        .expect_err("NaN exposure must fail validate()");
    assert!(matches!(bad_nan.kind(), wgsl_tmpl::ErrorKind::NonFiniteValue {{ .. }}));

    // 4. Strongly-typed `Overrides`, `override_ids`, `binding_slots`, and `EntryPoint::ALL`:
    assert_eq!(scene_shaders::surface_lit::override_ids::ENABLE_DITHER, 0);
    assert_eq!(scene_shaders::surface_lit::override_ids::GAMMA, 1);
    let ov_a = scene_shaders::surface_lit::Overrides::new().enable_dither(false).gamma(1.8);
    let ov_b = scene_shaders::surface_lit::Overrides::new().enable_dither(true).gamma(1.8);
    assert_ne!(ov_a.fingerprint_128(), ov_b.fingerprint_128());
    let wgpu_consts = ov_a.to_wgpu_constants();
    assert_eq!(wgpu_consts, vec![("0", 0.0), ("1", 1.8_f32 as f64)]);
    // Verify `to_wgpu_constants()` plugs directly into Naga's W3C WebGPU `process_overrides`!
    let sample_wgsl = scene_shaders::surface_lit::TEST_MATRIX[0]
        .expand_for(wgsl_tmpl::TargetDialect::WebGpu)
        .expect("expand");
    let sample_mod = naga::front::wgsl::parse_str(sample_wgsl.as_str()).expect("parse");
    let sample_info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16,
    )
    .validate(&sample_mod)
    .expect("validate");
    let naga_map: naga::back::PipelineConstants = wgpu_consts
        .iter()
        .map(|&(k, v)| (k.to_owned(), v))
        .collect();
    let (_spec_mod, _spec_info) = naga::back::pipeline_constants::process_overrides(
        &sample_mod,
        &sample_info,
        None,
        &naga_map,
    )
    .expect("W3C WebGPU @id(N) override specialization must succeed in Naga");
    assert_eq!(
        scene_shaders::surface_lit::binding_slots::CAMERA,
        wgsl_tmpl::BindingSlot {{ group: 0, binding: 0, access: wgsl_tmpl::BindingAccess::Uniform }}
    );
    assert_eq!(scene_shaders::surface_lit::EntryPoint::ALL.len(), 1);

    // 5. Zero-copy `bytemuck::Pod` + `bytemuck::Zeroable` upload INCLUDING `array<vec3<f32>, 2>`:
    let frame = pod_shaders::pod_frame::PodFrameUniform {{
        view_proj: [[1.0; 4]; 4],
        frustum_dirs: [pod_shaders::padded_vec3::Vec3F32::new(0.0, 0.0, -1.0); 2],
        fog: pod_shaders::pod_frame::PodFog {{
            color: [0.8, 0.5, 0.7, 1.0],
            density: 0.02,
            start_m: 10.0,
            end_m: 250.0,
            enabled: 1,
        }},
        viewport_px: [1920.0, 1080.0],
        time_s: 12.5,
        frame_idx: 7,
    }};
    let raw_bytes: &[u8] = bytemuck::bytes_of(&frame);
    assert_eq!(raw_bytes.len(), pod_shaders::pod_frame::PodFrameUniform::WGSL_SIZE);
    assert_eq!(raw_bytes.len(), 144);

    // 6. `.tmpl.metal` and `.tmpl.glsl` parity + strict cross-dialect guard under `#![deny(warnings)]`:
    assert!(poly_shaders::msl_scale::select_best_supported(
        wgsl_tmpl::DeviceFeatures::METAL_APPLE_SILICON,
        wgsl_tmpl::TargetDialect::WebGpu,
    ).is_err());
    let msl_sel = poly_shaders::msl_scale::select_best_supported(
        wgsl_tmpl::DeviceFeatures::METAL_APPLE_SILICON,
        wgsl_tmpl::TargetDialect::Msl,
    )
    .expect("metal select");
    assert!(msl_sel.is_primary());
    assert!(msl_sel.chosen.validate().expect("metal validate").expand().expect("metal expand").contains("msl_scale"));
    assert!(!poly_shaders::msl_scale::Params {{ gain: f32::NAN }}.is_valid());
    let msl_ov = poly_shaders::msl_scale::Overrides::new().fast_math(false).validate().expect("ov validate");
    assert_eq!(msl_ov.to_id_values().len(), 1);
    let glsl_sel = poly_shaders::glsl_scale::select_best_supported(
        wgsl_tmpl::DeviceFeatures::VULKAN_PORTABLE,
        wgsl_tmpl::TargetDialect::Glsl,
    )
    .expect("glsl select");
    assert!(glsl_sel.chosen.expand().expect("glsl expand").contains("gl_GlobalInvocationID"));
}}
"#,
            gen_path = gen_rs.display().to_string(),
            pod_gen_path = pod_gen_rs.display().to_string(),
            poly_gen_path = poly_gen_rs.display().to_string(),
        ),
    )?;
    run_offline_probe(&probe, &target)
}

#[test]
fn feature_fallbacks_enforce_portable_baseline_and_pass_restricted_naga_caps() -> TestResult {
    const NO_BASELINE_SHADER: &str = "\
/*! ---
name: f16_only
description: forgets portable f32 fallback
fallback: required
types:
  - Scalar = enum(f16) := f16
test-matrix:
  - { Scalar: f16 }
--- */
@group(0) @binding(0) var<storage, read_write> buf: array<Scalar>;
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) { buf[gid.x] = buf[gid.x] + 1.0h; }
";
    const TIERED_REDUCE: &str = "\
/*! ---
name: tiered_reduce
description: 3-tier hardware-adaptive reduction with verified portable fallback
fallback: required
types:
  - Scalar = enum(f16, f32)
params:
  - USE_SUBGROUP = bool := false
test-matrix:
  - { Scalar: f16, USE_SUBGROUP: true }
  - { Scalar: f16, USE_SUBGROUP: false }
  - { Scalar: f32, USE_SUBGROUP: false }
--- */
struct PushCfg { scale: f32, len: u32 }
var<push_constant> pc: PushCfg;
@group(0) @binding(0) var<storage, read_write> data: array<Scalar>;
var<workgroup> scratch: array<Scalar, 32>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) lid: u32) {
//!if USE_SUBGROUP
    let sum = subgroupAdd(data[lid]);
    if lid == 0u {
        data[0] = sum * Scalar(pc.scale);
    }
//!else
    scratch[lid] = data[lid];
    workgroupBarrier();
    if lid == 0u {
        data[0] = (scratch[0] + scratch[1]) * Scalar(pc.scale);
    }
//!endif
}
";

    // 1. `fallback: required` catches a shader whose `test-matrix:` lacks a portable baseline:
    let bad_dir = ScratchDir::create("missing_fallback")?;
    let bad_sh = bad_dir.0.join("shaders");
    let bad_out = bad_dir.0.join("out");
    fs::create_dir_all(&bad_sh)?;
    fs::create_dir_all(&bad_out)?;
    fs::write(bad_sh.join("f16_only.tmpl.wgsl"), NO_BASELINE_SHADER)?;
    let fb_err = embed_shader_dir_to_with_config(&bad_sh, "m", &bad_out, EmbedConfig::new())
        .expect_err("fallback: required without f32 baseline must fail build");
    assert!(matches!(
        fb_err.kind(),
        ErrorKind::MissingPortableFallback { .. }
    ));

    // 2. Multi-tier reduction kernel: subgroup+f16 -> portable+f16 -> portable+f32 baseline:

    let candidates = [
        (WgslType::F16, true),
        (WgslType::F16, false),
        (WgslType::F32, false),
    ];
    let results = wgsl_tmpl::verify_fallback_tiers(
        "tiered_reduce",
        &candidates,
        DeviceFeatures::STANDARD_WGSL_TIERS,
        |(scalar, use_sg), dialect| {
            Template::new(TIERED_REDUCE)
                .define_type("Scalar", scalar)
                .define_bool("USE_SUBGROUP", use_sg)
                .expand_for(dialect)
        },
    )?;
    assert_eq!(results.len(), DeviceFeatures::STANDARD_WGSL_TIERS.len());

    // Validate EVERY SINGLE tier's chosen shader through Naga configured ONLY with that tier's
    // exact hardware capabilities (e.g. `Capabilities::empty()` on `webgpu_baseline`!):
    for entry in &results {
        let restricted_caps = naga_caps_for(entry.tier.available);
        let _spv = compile_wgsl_to_spirv(entry.expanded.as_str(), restricted_caps)?;
        match entry.tier.name {
            "vulkan_all" | "vulkan_compute" | "webgpu_modern" => {
                assert!(entry.selection.is_primary());
                assert_eq!(entry.selection.chosen, (WgslType::F16, true));
            }
            "webgpu_f16" => {
                assert!(entry.selection.is_fallback());
                assert_eq!(entry.selection.chosen, (WgslType::F16, false));
                assert_eq!(
                    entry.selection.skipped[0].missing,
                    DeviceFeatures::empty().with(ShaderFeature::Subgroups)
                );
            }
            "vulkan_portable" | "webgpu_baseline" => {
                assert_eq!(entry.selection.chosen, (WgslType::F32, false));
                assert_eq!(entry.selection.skipped.len(), 2);
            }
            other => panic!("unexpected tier {other}"),
        }
    }

    // Confirm `NoSupportedFallback` fires loudly when a caller offers only fast-path variants:
    let no_fb = wgsl_tmpl::verify_fallback_tiers(
        "tiered_reduce",
        &candidates[..1],
        &[FeatureTier::new(
            "strict_webgpu",
            TargetDialect::WebGpu,
            DeviceFeatures::WEBGPU_BASELINE,
        )],
        |(scalar, use_sg), dialect| {
            Template::new(TIERED_REDUCE)
                .define_type("Scalar", scalar)
                .define_bool("USE_SUBGROUP", use_sg)
                .expand_for(dialect)
        },
    )
    .expect_err("must fail loudly when no portable fallback exists");
    assert!(matches!(
        no_fb.kind(),
        ErrorKind::NoSupportedFallback { .. }
    ));

    // Verify `wesl_feature_matrix` covers exhaustive `2^N` up to 8 and bounded `2N+2` above 8:
    assert_eq!(wesl_feature_matrix(&["A", "B", "C"]).len(), 8);
    assert_eq!(
        wesl_feature_matrix(&["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"]).len(),
        22
    );

    Ok(())
}

#[test]
fn cross_crate_library_extra_include_dir_and_wesl_feature_matrix_compile_through_wesl() -> TestResult
{
    const UPSTREAM_COLOR_FRAG: &str = "\
/*! ---
name: color_space
description: Upstream crate reusable OKLab color helper fragment
params:
  - TONE_CURVE = u32 enum(0, 1) := 0
--- */
fn apply_tone(rgb: vec3<f32>) -> vec3<f32> {
//!if TONE_CURVE == 1
    return rgb / (rgb + vec3<f32>(1.0));
//!else
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
//!endif
}
";
    const EXTRA_DIR_AA_FRAG: &str = "\
/*! ---
name: sdf_aa
description: Extra include-dir analytical anti-aliasing helper
--- */
fn coverage_from_sdf(dist: f32, aa: f32) -> f32 {
    return 1.0 - smoothstep(-aa, aa, dist);
}
";
    const SDF_PKG_MODULE: &str = "\
/*! ---
name: contour_sdf
description: Exported WESL sibling module defining public sd_box
--- */
public fn sd_box(p: vec2<f32>, half_ext: vec2<f32>) -> f32 {
    let q = abs(p) - half_ext;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}
";
    const HUD_PANEL_WESL: &str = "\
/*! ---
name: hud_panel
description: Combines cross-crate fragment, extra include dir, WESL package import, and @if flags
fallback: required
params:
  - CURVE = color_space.TONE_CURVE := 1
test-matrix:
  - { CURVE: 1 }
  - { CURVE: 0 }
--- */
import package::contour_sdf::sd_box;

struct PanelUniform {
    tint: vec4<f32>,
    half_size: vec2<f32>,
    aa_px: f32,
    opacity: f32,
}

@group(0) @binding(0) var<uniform> panel: PanelUniform;

//!include \"color_space\" with TONE_CURVE = CURVE
//!include \"sdf_aa\"

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let d = sd_box(pos.xy, panel.half_size);
    let cov = coverage_from_sdf(d, panel.aa_px);
    var rgb = apply_tone(panel.tint.rgb);
    @if(SCANLINES) {
        rgb = rgb * (0.9 + 0.1 * sin(pos.y * 2.0));
    }
    @if(NEON_RIM) {
        rgb = rgb + vec3<f32>(0.2, 0.9, 0.8) * exp(-max(d, 0.0) * 0.25);
    } @else {
        rgb = rgb * 0.98;
    }
    return vec4<f32>(rgb, cov * panel.opacity);
}
";

    let scratch = ScratchDir::create("wesl_pkg_lib")?;
    let extra_inc = scratch.0.join("shared_aa");
    let app_shaders = scratch.0.join("app_shaders");
    let out_dir = scratch.0.join("out");
    let wesl_out = scratch.0.join("wesl_pkg");
    let standalone_wesl = scratch.0.join("standalone_wesl");
    fs::create_dir_all(&extra_inc)?;
    fs::create_dir_all(&app_shaders)?;
    fs::create_dir_all(&out_dir)?;
    fs::write(extra_inc.join("sdf_aa.tmpl.wesl"), EXTRA_DIR_AA_FRAG)?;
    fs::write(app_shaders.join("contour_sdf.tmpl.wesl"), SDF_PKG_MODULE)?;
    fs::write(app_shaders.join("hud_panel.tmpl.wesl"), HUD_PANEL_WESL)?;

    let cfg = EmbedConfig::new()
        .with_include_dir(&extra_inc)
        .with_library(
            "crate::upstream_lib::FRAGMENTS",
            &[("color_space", UPSTREAM_COLOR_FRAG)],
        )
        .with_wesl_out_dir(&wesl_out);
    let gen_rs = embed_shader_dir_to_with_config(&app_shaders, "hud_shaders", &out_dir, cfg)?;
    assert!(wesl_out.join("contour_sdf.wesl").is_file());
    assert!(wesl_out.join("hud_panel.wesl").is_file());

    // Also verify standalone `export_wesl_package_dir` on a pure `.tmpl.wesl` directory:
    let pure_dir = scratch.0.join("pure_wesl");
    fs::create_dir_all(pure_dir.join("sub"))?;
    fs::write(pure_dir.join("sub/contour_sdf.tmpl.wesl"), SDF_PKG_MODULE)?;
    let exported = export_wesl_package_dir(&pure_dir, &[&extra_inc], &standalone_wesl)?;
    assert!(exported.iter().any(|p| p.ends_with("sub/contour_sdf.wesl")));

    // Compile a downstream probe that links the exported `.wesl` files with real `wesl 0.6.0` +
    // validates EVERY `WeslFeature::matrix()` combination through `naga 30.0.2`!
    let probe = scratch.0.join("probe");
    let probe_src = probe.join("src");
    let target = scratch.0.join("target");
    fs::create_dir_all(&probe_src)?;
    copy_workspace_lock(&probe)?;
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    fs::write(
        probe.join("Cargo.toml"),
        format!(
            "[package]\nname = \"wesl_lib_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [dependencies]\n\
             naga = {{ version = \"30.0.2\", default-features = false, features = [\"wgsl-in\"] }}\n\
             wesl = \"0.6.0\"\n\
             wgsl-tmpl = {{ path = {manifest_dir:?} }}\n"
        ),
    )?;
    fs::write(
        probe_src.join("main.rs"),
        format!(
            r#"#![forbid(unsafe_code)]
#![deny(warnings, missing_docs)]
//! Verifies cross-crate FragmentLibrary, exported WESL package linking, and WeslFeature::matrix().

use std::str::FromStr as _;

/// Simulated upstream crate fragment bundle.
pub mod upstream_lib {{
    /// Exported fragments from upstream crate.
    pub const FRAGMENTS: &[(&str, &str)] = &[("color_space", {upstream_src:?})];
}}

include!({gen_path:?});

fn main() {{
    assert!(hud_shaders::hud_panel::HAS_PORTABLE_FALLBACK);
    assert_eq!(hud_shaders::hud_panel::WESL_FEATURES, &["SCANLINES", "NEON_RIM"]);
    let combos = hud_shaders::hud_panel::WeslFeature::matrix();
    assert_eq!(combos.len(), 4);

    // Verify dynamic cross-crate expansion works seamlessly for every Curve variant:
    let dynamic = hud_shaders::hud_panel::Params::builder()
        .curve(hud_shaders::hud_panel::Curve::V0)
        .build()
        .expand()
        .expect("dynamic cross-crate WESL expand");
    let exported_sdf = std::fs::read_to_string({sdf_wesl:?}).expect("read contour_sdf.wesl");
    let exported_hud = std::fs::read_to_string({hud_wesl:?}).expect("read hud_panel.wesl");

    for panel_src in [exported_hud.as_str(), dynamic.as_str()] {{
        let mut resolver = wesl::resolver::VirtualResolver::new();
        resolver.add_module(
            wesl::syntax::ModulePath::from_str("package::contour_sdf").expect("path"),
            exported_sdf.clone().into(),
        );
        resolver.add_module(
            wesl::syntax::ModulePath::from_str("package::hud_panel").expect("path"),
            panel_src.to_owned().into(),
        );
        for combo in &combos {{
            let mut features = wesl::Features::default();
            for &(flag, enabled) in combo {{
                features.flags.insert(
                    flag.as_str().to_owned(),
                    if enabled {{ wesl::Feature::Enable }} else {{ wesl::Feature::Disable }},
                );
            }}
            let opts = wesl::CompileOptions {{
                features,
                ..wesl::CompileOptions::default()
            }};
            let main_mp = wesl::syntax::ModulePath::from_str("package::hud_panel").expect("path");
            let wgsl_out = wesl::compile(&main_mp, &opts, &resolver)
                .expect("wesl::compile across exported package")
                .to_string();
            let module = naga::front::wgsl::parse_str(&wgsl_out).expect("naga parse");
            let mut val = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            val.validate(&module).expect("naga validate across all WeslFeature combinations");
        }}
    }}

    // Verify tier fallback helper on WESL shader:
    let tier_checks = hud_shaders::hud_panel::verify_fallback_tiers(
        wgsl_tmpl::DeviceFeatures::STANDARD_WESL_TIERS,
    )
    .expect("all WESL tiers supported");
    assert_eq!(tier_checks.len(), wgsl_tmpl::DeviceFeatures::STANDARD_WESL_TIERS.len());
}}
"#,
            upstream_src = UPSTREAM_COLOR_FRAG,
            gen_path = gen_rs.display().to_string(),
            sdf_wesl = wesl_out.join("contour_sdf.wesl").display().to_string(),
            hud_wesl = wesl_out.join("hud_panel.wesl").display().to_string(),
        ),
    )?;
    run_offline_probe(&probe, &target)
}

#[test]
fn multi_tier_caching_memoizes_expansions_spirv_recovers_corruption_and_skips_warm_prebake()
-> TestResult {
    const SHADER_TMPL: &str = "\
/*! ---
name: cache_kernel
description: Parameterized compute kernel with workgroup array and override
params:
  - WG = u32 := 32
overrides:
  - @id(0) GAIN = f32 := 1.0
--- */
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
var<workgroup> tile: array<f32, WG>;
@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
    tile[lid] = data[lid] * GAIN;
    workgroupBarrier();
    data[lid] = tile[lid];
}
";

    // 1. Bounded `ExpansionCache` LRU memoization & zero-copy `Arc<str>` reuse:
    let exp_cache = ExpansionCache::new(2);
    let t32 = Template::new(SHADER_TMPL).define_u32("WG", 32);
    let t64 = Template::new(SHADER_TMPL).define_u32("WG", 64);
    let t128 = Template::new(SHADER_TMPL).define_u32("WG", 128);

    let c32_a = t32.expand_cached_in(&exp_cache, TargetDialect::WebGpu)?;
    let c32_b = t32.expand_cached_in(&exp_cache, TargetDialect::WebGpu)?;
    assert!(Arc::ptr_eq(c32_a.as_arc_str(), c32_b.as_arc_str()));
    assert_eq!(exp_cache.stats().hits, 1);
    assert_eq!(exp_cache.stats().misses, 1);

    let _c64 = t64.expand_cached_in(&exp_cache, TargetDialect::WebGpu)?;
    let _c128 = t128.expand_cached_in(&exp_cache, TargetDialect::WebGpu)?;
    assert_eq!(exp_cache.stats().evictions, 1);
    assert_eq!(exp_cache.stats().entries, 2);

    // Comments and CRLF do not alter `source_fingerprint_128`:
    let commented = format!(
        "// banner comment\n/* nested /* inner */ */\r\n{}",
        c32_a.as_str()
    );
    assert_eq!(source_fingerprint_128(&commented), c32_a.fingerprint_128());

    // 2. Two-tier `CompiledShaderCache`: cold compile -> memory hit -> cross-instance disk hit ->
    //    corruption detection/healing -> override differentiation -> multithreaded access:
    let scratch = ScratchDir::create("compiled_cache")?;
    let cache_dir = scratch.0.join("disk_cache");
    let compile_calls = AtomicUsize::new(0);

    let cache = CompiledShaderCache::with_disk_dir(&cache_dir, 64 * 1024 * 1024)?;
    let gain_val = ScalarValue::F32(1.5);
    let key_base = c32_a
        .compiled_key(ShaderStage::Compute, "main", "naga-30.0.2-spv1.3")
        .with_override(0, gain_val);

    let words_cold = cache.get_or_compile_spirv(&key_base, true, || {
        compile_calls.fetch_add(1, Ordering::SeqCst);
        compile_wgsl_with_overrides_to_spirv(
            c32_a.as_str(),
            Capabilities::empty(),
            &[("0", gain_val.to_wgpu_constant_f64())],
        )
        .map_err(|msg| wgsl_tmpl::Error::new("cache_kernel", 0, ErrorKind::Io { message: msg }))
    })?;
    assert_eq!(compile_calls.load(Ordering::SeqCst), 1);

    // Memory hit (0 new compiler calls):
    let words_mem = cache.get_or_compile_spirv(&key_base, true, || {
        panic!("must hit in-memory cache");
    })?;
    assert_eq!(words_mem, words_cold);
    assert_eq!(cache.stats().memory_hits, 1);

    // Commented source hits the exact same persistent disk entry across a fresh process cache!
    let reopened = CompiledShaderCache::with_disk_dir(&cache_dir, 64 * 1024 * 1024)?;
    let key_commented = CompiledShaderKey::new(
        &commented,
        TargetDialect::WebGpu,
        ShaderStage::Compute,
        "main",
        "naga-30.0.2-spv1.3",
    )
    .with_override(0, gain_val);
    assert_eq!(key_commented.digest(), key_base.digest());
    let words_disk = reopened.get_or_compile_spirv(&key_commented, true, || {
        panic!("must hit persistent disk cache");
    })?;
    assert_eq!(words_disk, words_cold);
    assert_eq!(reopened.stats().disk_hits, 1);

    // Verify cached sanitized SPIR-V passes `naga::front::spv` + `Validator`:
    let mut spv_bytes = Vec::with_capacity(words_disk.len() * 4);
    for &w in &words_disk {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let reparsed = spv_front::parse_u8_slice(&spv_bytes, &spv_front::Options::default())?;
    Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&reparsed)?;

    // Changing specialization override produces a distinct key (never aliases stale binary!):
    let key_gain2 = c32_a
        .compiled_key(ShaderStage::Compute, "main", "naga-30.0.2-spv1.3")
        .with_override(0, ScalarValue::F32(2.0));
    assert_ne!(key_gain2.digest(), key_base.digest());

    // Corrupting the on-disk `.wtcc` payload triggers checksum rejection, eviction, and clean recompile:
    let disk_file = cache_dir.join(format!("{}.wtcc", key_base.digest_hex()));
    let mut raw_env = fs::read(&disk_file)?;
    if let Some(last) = raw_env.last_mut() {
        *last ^= 0xFF;
    }
    fs::write(&disk_file, &raw_env)?;
    reopened.clear_memory();
    let healed = reopened.get_or_compile_spirv(&key_base, true, || {
        compile_calls.fetch_add(1, Ordering::SeqCst);
        Ok(words_cold.clone())
    })?;
    assert_eq!(healed, words_cold);
    assert_eq!(reopened.stats().corrupt_evictions, 1);
    assert_eq!(compile_calls.load(Ordering::SeqCst), 2);

    // Disk budget enforcement + concurrent multi-threaded reads/writes:
    let tiny_disk = scratch.0.join("tiny_cache");
    let bounded = Arc::new(CompiledShaderCache::new(CompiledCacheConfig {
        max_memory_entries: 2,
        max_memory_bytes: 1024,
        disk_dir: Some(tiny_disk),
        max_disk_bytes: 320,
    })?);
    std::thread::scope(|scope| {
        for tid in 0..4_u32 {
            let c = Arc::clone(&bounded);
            let src = c32_a.as_str();
            scope.spawn(move || {
                for step in 0..4_u32 {
                    let k = CompiledShaderKey::new(
                        src,
                        TargetDialect::WebGpu,
                        ShaderStage::Compute,
                        "main",
                        "test-v1",
                    )
                    .with_override(0, ScalarValue::U32(tid * 10 + step));
                    let blob = c
                        .get_or_compile::<std::convert::Infallible, _>(&k, || Ok(vec![42_u8; 128]))
                        .expect("infallible");
                    assert_eq!(blob.len(), 128);
                }
            });
        }
    });
    assert!(bounded.stats().disk_evictions > 0);

    // 3. Build-time `prebake_spirv_module`: cold build compiles once; warm rebuild hits disk cache (0 compiles!):
    let prebake_out = scratch.0.join("prebake_out");
    let prebake_inputs = vec![SpirvPrebakeInput {
        name: "cache_kernel".to_owned(),
        entry_point: "main".to_owned(),
        source: c32_a.as_str().to_owned(),
        dialect: TargetDialect::WebGpu,
        workgroup_size: [32, 1, 1],
        push_constant_bytes: 0,
    }];
    let prebake_calls = AtomicUsize::new(0);
    let cold_report = prebake_spirv_module("prebaked", &prebake_inputs, &prebake_out, |inp| {
        prebake_calls.fetch_add(1, Ordering::SeqCst);
        compile_wgsl_to_spirv(&inp.source, Capabilities::empty())
            .map_err(|message| wgsl_tmpl::Error::new(&inp.name, 0, ErrorKind::Io { message }))
    })?;
    assert_eq!(cold_report.unique_modules, 1);
    assert_eq!(cold_report.cache_hits, 0);
    assert_eq!(prebake_calls.load(Ordering::SeqCst), 1);

    let warm_report = prebake_spirv_module("prebaked", &prebake_inputs, &prebake_out, |_inp| {
        panic!("warm prebake must reuse verified on-disk .spv without invoking compiler");
    })?;
    assert_eq!(warm_report.unique_modules, 1);
    assert_eq!(warm_report.cache_hits, 1);

    Ok(())
}
