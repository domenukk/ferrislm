//! Cross-validator W3C WGSL, SPIR-V, uniformity, uniform-layout, and static-quality conformance
//! auditor for `wgsl-tmpl` compute shader directories (`L188.L`).
//!
//! This module is strictly domain-agnostic and reusable by any `gpu-compute` consumer:
//! - Validates `TargetDialect::WebGpu` outputs using [`STRICT_WEBGPU_CAPABILITIES`] (explicitly
//!   stripped of `naga::valid::Capabilities::IMMEDIATES` so zero push-constant/immediate syntax
//!   can leak into browser WebGPU modules).
//! - Audits W3C WGSL §14.4.4 16-byte uniform layout stride & nested alignment rules on every
//!   `var<uniform>` global.
//! - Walks Naga IR interprocedurally to audit W3C WGSL §14.7 uniformity (forbidding
//!   `workgroupBarrier()`, `storageBarrier()`, and subgroup collective/gather/ballot operations in
//!   non-uniform control flow) and `var<workgroup>` shared-memory barrier coverage.
//! - Enforces WebGPU default compute limits (`@workgroup_size <= 256`, `@group/@binding`
//!   uniqueness, storage descriptor count `<= 8` standard / `<= 16` allowlisted, mandatory
//!   `test-matrix:` coverage on parameterized templates).
//! - Emits SPIR-V 1.3 modules for every `TargetDialect::Vulkan` specialization point and runs
//!   external `spirv-val --target-env vulkan1.3` and `tint --validate` when installed on `PATH`.

mod uniformity;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

use naga::{
    AddressSpace, Handle, Module, TypeInner,
    back::spv,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use uniformity::audit_uniformity_and_barriers;
use wgsl_tmpl::{
    Header, SourceLanguage, SourceName, TargetDialect, Template, classify_source_name,
    source_language,
};

use crate::reflect::{PRODUCTION_CAPABILITIES, sanitize_wgsl_for_naga};
pub use crate::spirv_sanitize::{
    SpirvSanitizeError, audit_no_non_explicit_layout_decorations,
    audit_no_workgroup_layout_decorations, strip_workgroup_array_strides,
};

/// WebGPU default `maxComputeInvocationsPerWorkgroup` limit enforced on all portable shaders.
pub const MAX_WEBGPU_WORKGROUP_INVOCATIONS: u32 = 256;
/// WebGPU default `maxStorageBuffersPerShaderStage` limit for standard-tier shaders.
pub const STANDARD_STORAGE_BINDINGS_LIMIT: usize = 8;
/// Upper bound for explicitly allowlisted extended-tier shaders.
pub const EXTENDED_STORAGE_BINDINGS_LIMIT: usize = 16;
/// W3C WGSL §14.4.4 minimum array stride and nested struct alignment in the `uniform` address space.
pub const UNIFORM_ARRAY_STRIDE_ALIGN: u32 = 16;

const SPIRV_MAGIC_WORD: u32 = 0x0723_0203;
const UNIFORM_ADDR_SPACE_FORBIDDEN: &[&str] = &["var<push_constant>", "var<immediate>"];
const FORBIDDEN_ENABLE_DOT4: &str = "enable packed_4x8_integer_dot_product;";
const FORBIDDEN_I32_MIN_LITERAL: &str = "-2147483648i";

/// Strict W3C WebGPU capability mask explicitly **stripped of `Capabilities::IMMEDIATES`**,
/// proving zero non-standard push-constant/immediate syntax leaks into browser WebGPU output.
pub const STRICT_WEBGPU_CAPABILITIES: Capabilities = Capabilities::SUBGROUP
    .union(Capabilities::SUBGROUP_BARRIER)
    .union(Capabilities::SHADER_FLOAT16)
    .union(Capabilities::SHADER_FLOAT16_IN_FLOAT32);

const _: () = assert!(
    !STRICT_WEBGPU_CAPABILITIES.contains(Capabilities::IMMEDIATES),
    "STRICT_WEBGPU_CAPABILITIES must strictly exclude IMMEDIATES"
);

/// Configuration controlling a [`audit_directories`] or [`audit_directory`] conformance sweep.
#[derive(Debug, Clone, Default)]
pub struct WgslConformanceConfig {
    /// Template stems explicitly permitted up to [`EXTENDED_STORAGE_BINDINGS_LIMIT`] storage bindings.
    pub extended_binding_stems: BTreeSet<String>,
    /// Negative test fixture stems that MUST fail WGSL parsing (fails audit if they ever parse!).
    pub expect_invalid_stems: BTreeSet<String>,
    /// Optional directory to dump every expanded `TargetDialect::WebGpu` `.wgsl` file.
    pub dump_webgpu: Option<PathBuf>,
    /// Optional directory to dump every emitted `.spv` binary.
    pub dump_spirv: Option<PathBuf>,
    /// Optional path to Khronos `spirv-val` binary for `--target-env vulkan1.3` validation.
    pub spirv_val_bin: Option<PathBuf>,
    /// Optional path to Google Dawn `tint` binary for `--validate` validation.
    pub tint_bin: Option<PathBuf>,
}

impl WgslConformanceConfig {
    /// Creates a default config with `spirv-val` and `tint` auto-detected on `PATH` or installed
    /// Android NDK `shader-tools` directories.
    #[must_use]
    pub fn with_detected_external_tools() -> Self {
        Self {
            spirv_val_bin: find_external_tool("spirv-val"),
            tint_bin: find_external_tool("tint"),
            ..Self::default()
        }
    }
}

/// Summary statistics and diagnostic failures produced by a conformance sweep.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WgslConformanceReport {
    /// Number of top-level `.tmpl.wgsl` kernels inspected.
    pub kernels: usize,
    /// Number of `test-matrix:` specialization points expanded.
    pub points: usize,
    /// Number of points validated by Naga under [`STRICT_WEBGPU_CAPABILITIES`].
    pub webgpu_naga_strict_ok: usize,
    /// Number of Vulkan specialization points compiled cleanly to SPIR-V 1.3.
    pub spirv_emitted_ok: usize,
    /// Number of emitted SPIR-V modules passing built-in `VUID-StandaloneSpirv-None-10684` layout audit (`L192.B`).
    pub spirv_layout_audited_ok: usize,
    /// Number of entry-point-less `Linkage` helper modules audited for layout and skipped for `spirv-val`.
    pub spirv_linkage_skipped: usize,
    /// Number of SPIR-V modules validated by external `spirv-val` (`0` when not installed).
    pub spirv_val_ok: usize,
    /// Number of WebGPU modules validated by external `tint` (`0` when not installed).
    pub tint_ok: usize,
    /// Number of points audited for W3C WGSL §14.7 uniformity and shared-memory barriers.
    pub uniformity_audited: usize,
    /// Diagnostic messages for every conformance violation encountered (empty on full pass).
    pub failures: Vec<String>,
}

impl WgslConformanceReport {
    /// Returns `true` when zero conformance failures were recorded.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Searches `PATH` for an executable file named `binary`.
#[must_use]
pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(binary);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Searches `PATH` first, then standard Android NDK `shader-tools` directories, for `binary`.
#[must_use]
pub fn find_external_tool(binary: &str) -> Option<PathBuf> {
    if let Some(found) = find_in_path(binary) {
        return Some(found);
    }
    let host_tags: &[&str] = if cfg!(target_os = "macos") {
        &["darwin-arm64", "darwin-x86_64"]
    } else if cfg!(target_os = "windows") {
        &["windows-x86_64"]
    } else {
        &["linux-x86_64"]
    };
    let bin_name = if cfg!(target_os = "windows") {
        format!("{binary}.exe")
    } else {
        binary.to_owned()
    };
    let mut ndk_dirs: Vec<PathBuf> = Vec::new();
    for env_key in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"] {
        if let Some(val) = std::env::var_os(env_key) {
            ndk_dirs.push(PathBuf::from(val));
        }
    }
    let mut sdk_roots: Vec<PathBuf> = Vec::new();
    for env_key in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(val) = std::env::var_os(env_key) {
            sdk_roots.push(PathBuf::from(val));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        sdk_roots.push(PathBuf::from(&home).join("Android").join("Sdk"));
        sdk_roots.push(
            PathBuf::from(home)
                .join("Library")
                .join("Android")
                .join("sdk"),
        );
    }
    for sdk_root in sdk_roots {
        let ndk_parent = sdk_root.join("ndk");
        let entries = match fs::read_dir(&ndk_parent) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(path = %ndk_parent.display(), error = %err, "Android NDK directory unavailable");
                continue;
            }
        };
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|entry| match entry {
                Ok(e) if e.path().is_dir() => Some(e.path()),
                Ok(_) => None,
                Err(err) => {
                    tracing::trace!(error = %err, "skipping unreadable Android NDK entry");
                    None
                }
            })
            .collect();
        versions.sort();
        versions.reverse();
        ndk_dirs.extend(versions);
    }
    for ndk_dir in ndk_dirs {
        for tag in host_tags {
            let cand = ndk_dir.join("shader-tools").join(tag).join(&bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Runs the full W3C WGSL, uniformity, §14.4.4 layout, static limit, and SPIR-V conformance audit
/// across every shader directory in `dirs`.
///
/// # Errors
/// Returns an `io::Error` if any shader directory or dump destination cannot be read or created.
pub fn audit_directories(
    dirs: &[PathBuf],
    cfg: &WgslConformanceConfig,
) -> io::Result<WgslConformanceReport> {
    if let Some(ref d) = cfg.dump_webgpu {
        fs::create_dir_all(d)?;
    }
    if let Some(ref d) = cfg.dump_spirv {
        fs::create_dir_all(d)?;
    }
    let mut report = WgslConformanceReport::default();
    for dir in dirs {
        audit_directory_into(dir, cfg, &mut report)?;
    }
    Ok(report)
}

/// Runs the full conformance audit across a single shader directory `dir`.
///
/// # Errors
/// Returns an `io::Error` if `dir` or a template file cannot be read.
pub fn audit_directory(
    dir: &Path,
    cfg: &WgslConformanceConfig,
) -> io::Result<WgslConformanceReport> {
    audit_directories(&[dir.to_path_buf()], cfg)
}

/// Audits a single expanded `TargetDialect::WebGpu` WGSL source string directly in memory without
/// invoking external binaries.
///
/// Checks lexical WebGPU leaks (`var<push_constant>`, `var<immediate>`, raw `-2147483648i`,
/// invalid `enable packed_4x8_integer_dot_product;`), strict Naga validation with `IMMEDIATES`
/// stripped, W3C §14.4.4 16-byte uniform layout, workgroup/binding limits, and W3C §14.7
/// interprocedural uniformity & shared-memory barriers.
///
/// # Errors
/// Returns every conformance violation diagnostic encountered for `webgpu_src`.
pub fn audit_webgpu_wgsl_source(
    label: &str,
    webgpu_src: &str,
    max_storage: usize,
) -> Result<(), Vec<String>> {
    let cfg = WgslConformanceConfig::default();
    let mut report = WgslConformanceReport::default();
    let ctx = PointCtx {
        label,
        stem: label,
        pt_idx: 0,
        max_storage,
        cfg: &cfg,
    };
    if let Err(io_err) = audit_webgpu_point(&ctx, webgpu_src, &mut report) {
        report.failures.push(format!("FAIL {label} [io]: {io_err}"));
    }
    if report.failures.is_empty() {
        Ok(())
    } else {
        Err(report.failures)
    }
}

fn audit_directory_into(
    dir: &Path,
    cfg: &WgslConformanceConfig,
    report: &mut WgslConformanceReport,
) -> io::Result<()> {
    let mut files = Vec::new();
    collect_templates(dir, dir, &mut files)?;
    files.sort_by(|a, b| a.1.cmp(&b.1));

    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    for (stem, _rel, path, _is_frag) in &files {
        sources.insert(stem.clone(), fs::read_to_string(path)?);
    }

    let mut headers: BTreeMap<String, Header> = BTreeMap::new();
    let mut pending: Vec<&(String, String, PathBuf, bool)> = files.iter().collect();
    while !pending.is_empty() {
        let mut deferred = Vec::new();
        let mut progressed = false;
        for item in pending {
            let Some(src) = sources.get(&item.0) else {
                continue;
            };
            match Header::parse_with_known(&item.1, src, &headers) {
                Ok(hdr) => {
                    headers.insert(item.0.clone(), hdr);
                    progressed = true;
                }
                Err(_err) => deferred.push(item),
            }
        }
        if !progressed {
            for item in deferred {
                report.failures.push(format!(
                    "FAIL {}/{}: header parse failed",
                    dir.display(),
                    item.1
                ));
            }
            break;
        }
        pending = deferred;
    }

    for (stem, rel, _path, is_frag) in &files {
        if *is_frag || source_language(rel) != Some(SourceLanguage::Wgsl) {
            continue;
        }
        let Some(header) = headers.get(stem) else {
            continue;
        };
        let Some(src) = sources.get(stem) else {
            continue;
        };
        report.kernels = report.kernels.saturating_add(1);

        let has_params = !header.types.is_empty() || !header.params.is_empty();
        if has_params && header.test_matrix.is_empty() {
            report.failures.push(format!(
                "FAIL {}/{rel}: parameterized top-level kernel omits `test-matrix:` coverage",
                dir.display()
            ));
            continue;
        }

        let default_pt = wgsl_tmpl::header::TestPoint::default();
        let points: &[wgsl_tmpl::header::TestPoint] = if header.test_matrix.is_empty() {
            core::slice::from_ref(&default_pt)
        } else {
            &header.test_matrix
        };

        let max_storage = if cfg.extended_binding_stems.contains(stem) {
            EXTENDED_STORAGE_BINDINGS_LIMIT
        } else {
            STANDARD_STORAGE_BINDINGS_LIMIT
        };

        for (pt_idx, pt) in points.iter().enumerate() {
            report.points = report.points.saturating_add(1);
            let label = format!("{}/{rel}#p{pt_idx}", dir.display());

            let mut tmpl = Template::new(src.clone());
            for (inc_stem, inc_src) in &sources {
                if inc_stem != stem {
                    tmpl = tmpl.include(inc_stem.clone(), inc_src.clone());
                }
            }
            tmpl = tmpl.bind_test_point(pt);

            let webgpu = match tmpl.expand_for(TargetDialect::WebGpu) {
                Ok(exp) => exp,
                Err(e) => {
                    report
                        .failures
                        .push(format!("FAIL {label} [expand WebGpu]: {e}"));
                    continue;
                }
            };
            let vulkan = match tmpl.expand_for(TargetDialect::Vulkan) {
                Ok(exp) => exp,
                Err(e) => {
                    report
                        .failures
                        .push(format!("FAIL {label} [expand Vulkan]: {e}"));
                    continue;
                }
            };

            if cfg.expect_invalid_stems.contains(stem) {
                let naga_src = sanitize_wgsl_for_naga(webgpu.as_str());
                match wgsl::parse_str(&naga_src) {
                    Ok(_module) => {
                        report.failures.push(format!(
                            "FAIL {label} [--expect-invalid]: expected parse failure, but WGSL parsed cleanly"
                        ));
                    }
                    Err(_parse_err) => {}
                }
                continue;
            }

            let ctx = PointCtx {
                label: &label,
                stem,
                pt_idx,
                max_storage,
                cfg,
            };
            audit_webgpu_point(&ctx, webgpu.as_str(), report)?;
            audit_spirv_point(&ctx, vulkan.as_str(), report)?;
        }
    }
    Ok(())
}

struct PointCtx<'a> {
    label: &'a str,
    stem: &'a str,
    pt_idx: usize,
    max_storage: usize,
    cfg: &'a WgslConformanceConfig,
}

fn audit_webgpu_point(
    ctx: &PointCtx<'_>,
    webgpu_src: &str,
    report: &mut WgslConformanceReport,
) -> io::Result<()> {
    let PointCtx {
        label,
        stem,
        pt_idx,
        max_storage,
        cfg,
    } = *ctx;

    // 1. Raw W3C WGSL lexical hygiene (outside comments).
    let stripped = strip_wgsl_comments(webgpu_src);
    for forbidden in UNIFORM_ADDR_SPACE_FORBIDDEN {
        if stripped.contains(forbidden) {
            report.failures.push(format!(
                "FAIL {label} [WebGpu leak]: forbidden non-standard `{forbidden}` present in WebGpu output"
            ));
            return Ok(());
        }
    }
    if stripped.contains(FORBIDDEN_ENABLE_DOT4) {
        report.failures.push(format!(
            "FAIL {label} [W3C directive]: `{FORBIDDEN_ENABLE_DOT4}` must be `requires packed_4x8_integer_dot_product;`"
        ));
        return Ok(());
    }
    if stripped.contains(FORBIDDEN_I32_MIN_LITERAL) {
        report.failures.push(format!(
            "FAIL {label} [W3C §6.1.3]: raw `-2147483648i` overflows i32::MAX; use `(-2147483647i - 1i)`"
        ));
        return Ok(());
    }

    // 2. Strict naga parse + validation with IMMEDIATES stripped.
    let naga_src = sanitize_wgsl_for_naga(webgpu_src);
    let module = match wgsl::parse_str(&naga_src) {
        Ok(m) => m,
        Err(e) => {
            report.failures.push(format!(
                "FAIL {label} [naga WebGpu parse]: {}",
                e.emit_to_string(&naga_src)
            ));
            return Ok(());
        }
    };
    let mut validator = Validator::new(ValidationFlags::all(), STRICT_WEBGPU_CAPABILITIES);
    if let Err(e) = validator.validate(&module) {
        report.failures.push(format!(
            "FAIL {label} [naga WebGpu strict validate (no IMMEDIATES)]: {}",
            e.emit_to_string(&naga_src)
        ));
        return Ok(());
    }
    report.webgpu_naga_strict_ok = report.webgpu_naga_strict_ok.saturating_add(1);

    // 3. Static W3C WGSL §14.4.4 uniform layout, workgroup size, binding uniqueness & count.
    let uniform_ok = match audit_uniform_16byte_layout(&module) {
        Ok(()) => true,
        Err(msg) => {
            report
                .failures
                .push(format!("FAIL {label} [W3C §14.4.4 uniform layout]: {msg}"));
            false
        }
    };
    let bindings_ok = match audit_bindings_and_workgroup(&module, max_storage) {
        Ok(()) => true,
        Err(msg) => {
            report
                .failures
                .push(format!("FAIL {label} [WebGpu limits/bindings]: {msg}"));
            false
        }
    };

    // 4. W3C WGSL §14.7 uniformity & workgroup shared-memory barrier audit.
    report.uniformity_audited = report.uniformity_audited.saturating_add(1);
    let barriers_ok = match audit_uniformity_and_barriers(&module) {
        Ok(()) => true,
        Err(msg) => {
            report.failures.push(format!(
                "FAIL {label} [W3C §14.7 uniformity/barriers]: {msg}"
            ));
            false
        }
    };
    let point_ok = uniform_ok && bindings_ok && barriers_ok;

    // 5. Optional dump & `tint --validate` invocation when installed.
    if point_ok && (cfg.dump_webgpu.is_some() || cfg.tint_bin.is_some()) {
        let wgsl_path = match &cfg.dump_webgpu {
            Some(d) => d.join(format!("{stem}_p{pt_idx}.webgpu.wgsl")),
            None => std::env::temp_dir().join(format!(
                "wgsl_conf_{}_{stem}_p{pt_idx}.wgsl",
                std::process::id()
            )),
        };
        fs::write(&wgsl_path, webgpu_src)?;
        if let Some(ref tint) = cfg.tint_bin {
            let output = Command::new(tint)
                .arg("--validate")
                .arg(&wgsl_path)
                .output()?;
            if output.status.success() {
                report.tint_ok = report.tint_ok.saturating_add(1);
            } else {
                report.failures.push(format!(
                    "FAIL {label} [tint --validate]: {}{}",
                    String::from_utf8_lossy(&output.stderr),
                    String::from_utf8_lossy(&output.stdout)
                ));
            }
        }
        if cfg.dump_webgpu.is_none()
            && let Err(rm_err) = fs::remove_file(&wgsl_path)
        {
            tracing::trace!(error = %rm_err, "cleanup temp wgsl file failed");
        }
    }
    Ok(())
}

fn audit_spirv_point(
    ctx: &PointCtx<'_>,
    vulkan_src: &str,
    report: &mut WgslConformanceReport,
) -> io::Result<()> {
    let PointCtx {
        label,
        stem,
        pt_idx,
        cfg,
        ..
    } = *ctx;

    let naga_src = sanitize_wgsl_for_naga(vulkan_src);
    let module = match wgsl::parse_str(&naga_src) {
        Ok(m) => m,
        Err(e) => {
            report.failures.push(format!(
                "FAIL {label} [naga Vulkan parse]: {}",
                e.emit_to_string(&naga_src)
            ));
            return Ok(());
        }
    };
    let mut validator = Validator::new(ValidationFlags::all(), PRODUCTION_CAPABILITIES);
    let info = match validator.validate(&module) {
        Ok(i) => i,
        Err(e) => {
            report.failures.push(format!(
                "FAIL {label} [naga Vulkan validate]: {}",
                e.emit_to_string(&naga_src)
            ));
            return Ok(());
        }
    };

    let spv_opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };
    let mut words = match spv::write_vec(&module, &info, &spv_opts, None) {
        Ok(w) => w,
        Err(e) => {
            report
                .failures
                .push(format!("FAIL {label} [naga spv-out]: {e}"));
            return Ok(());
        }
    };
    if words.first().copied() != Some(SPIRV_MAGIC_WORD) || words.len() < 5 {
        report.failures.push(format!(
            "FAIL {label} [SPIR-V header]: invalid magic/length"
        ));
        return Ok(());
    }
    if let Err(e) = strip_workgroup_array_strides(&mut words) {
        report
            .failures
            .push(format!("FAIL {label} [SPIR-V layout sanitize]: {e}"));
        return Ok(());
    }
    report.spirv_emitted_ok = report.spirv_emitted_ok.saturating_add(1);
    if let Err(violations) = audit_no_workgroup_layout_decorations(&words)
        .and_then(|()| audit_no_non_explicit_layout_decorations(&words))
    {
        for msg in violations {
            report
                .failures
                .push(format!("FAIL {label} [SPIR-V layout]: {msg}"));
        }
        return Ok(());
    }
    report.spirv_layout_audited_ok = report.spirv_layout_audited_ok.saturating_add(1);

    // Include-only helper library modules have no `@compute` entry points; Naga emits
    // `OpCapability Linkage` for them, which Vulkan 1.3 (`spirv-val`) and MoltenVK forbid.
    // Their code is validated above and inside every compute shader that includes them.
    if module.entry_points.is_empty() {
        report.spirv_linkage_skipped = report.spirv_linkage_skipped.saturating_add(1);
        return Ok(());
    }

    if cfg.dump_spirv.is_some() || cfg.spirv_val_bin.is_some() {
        let spv_path = match &cfg.dump_spirv {
            Some(d) => d.join(format!("{stem}_p{pt_idx}.spv")),
            None => std::env::temp_dir().join(format!(
                "wgsl_conf_{}_{stem}_p{pt_idx}.spv",
                std::process::id()
            )),
        };
        let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(&spv_path, &bytes)?;
        if let Some(ref spv_val) = cfg.spirv_val_bin {
            let output = Command::new(spv_val)
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&spv_path)
                .output()?;
            if output.status.success() {
                report.spirv_val_ok = report.spirv_val_ok.saturating_add(1);
            } else {
                report.failures.push(format!(
                    "FAIL {label} [spirv-val]: {}{}",
                    String::from_utf8_lossy(&output.stderr),
                    String::from_utf8_lossy(&output.stdout)
                ));
            }
        }
        if cfg.dump_spirv.is_none()
            && let Err(rm_err) = fs::remove_file(&spv_path)
        {
            tracing::trace!(error = %rm_err, "cleanup temp spv file failed");
        }
    }
    Ok(())
}

fn audit_uniform_16byte_layout(module: &Module) -> Result<(), String> {
    for (_handle, var) in module.global_variables.iter() {
        if var.space != AddressSpace::Uniform {
            continue;
        }
        check_uniform_type_strides(module, var.ty, var.name.as_deref().unwrap_or("<uniform>"))?;
    }
    Ok(())
}

fn check_uniform_type_strides(
    module: &Module,
    ty: Handle<naga::Type>,
    ctx: &str,
) -> Result<(), String> {
    match &module.types[ty].inner {
        TypeInner::Array { base, stride, .. } => {
            if !stride.is_multiple_of(UNIFORM_ARRAY_STRIDE_ALIGN) {
                return Err(format!(
                    "`{ctx}` contains uniform array with stride {stride} (must be multiple of {UNIFORM_ARRAY_STRIDE_ALIGN})"
                ));
            }
            check_uniform_type_strides(module, *base, ctx)?;
        }
        TypeInner::Struct { members, .. } => {
            for m in members {
                let m_name = m.name.as_deref().unwrap_or("field");
                if matches!(
                    module.types[m.ty].inner,
                    TypeInner::Struct { .. } | TypeInner::Array { .. }
                ) && !m.offset.is_multiple_of(UNIFORM_ARRAY_STRIDE_ALIGN)
                {
                    return Err(format!(
                        "`{ctx}.{m_name}` nested uniform struct/array offset {} is not 16-byte aligned",
                        m.offset
                    ));
                }
                check_uniform_type_strides(module, m.ty, &format!("{ctx}.{m_name}"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn audit_bindings_and_workgroup(module: &Module, max_storage: usize) -> Result<(), String> {
    let mut seen_bindings: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut storage_count = 0_usize;

    for (_h, var) in module.global_variables.iter() {
        if let Some(binding) = &var.binding {
            if !seen_bindings.insert((binding.group, binding.binding)) {
                return Err(format!(
                    "duplicate resource slot group {} binding {}",
                    binding.group, binding.binding
                ));
            }
            if matches!(var.space, AddressSpace::Storage { .. }) {
                storage_count = storage_count.saturating_add(1);
            }
        }
    }
    if storage_count > max_storage {
        return Err(format!(
            "declares {storage_count} storage buffers (limit {max_storage})"
        ));
    }

    for ep in &module.entry_points {
        let [x, y, z] = ep.workgroup_size;
        let total = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(z));
        if total == 0 || total > u64::from(MAX_WEBGPU_WORKGROUP_INVOCATIONS) {
            return Err(format!(
                "entry point `{}` workgroup_size({x}, {y}, {z}) = {total} exceeds WebGPU default limit {MAX_WEBGPU_WORKGROUP_INVOCATIONS}",
                ep.name
            ));
        }
    }
    Ok(())
}

fn strip_wgsl_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let bytes = source.as_bytes();
    let mut i = 0_usize;
    let mut block_depth = 0_usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if bytes.get(i..i.saturating_add(2)) == Some(b"/*") {
                block_depth = block_depth.saturating_add(1);
                i = i.saturating_add(2);
            } else if bytes.get(i..i.saturating_add(2)) == Some(b"*/") {
                block_depth = block_depth.saturating_sub(1);
                i = i.saturating_add(2);
            } else {
                if bytes.get(i) == Some(&b'\n') {
                    out.push('\n');
                }
                i = i.saturating_add(1);
            }
        } else if bytes.get(i..i.saturating_add(2)) == Some(b"//") {
            while i < bytes.len() && bytes.get(i) != Some(&b'\n') {
                i = i.saturating_add(1);
            }
        } else if bytes.get(i..i.saturating_add(2)) == Some(b"/*") {
            block_depth = 1;
            i = i.saturating_add(2);
        } else {
            if let Some(&b) = bytes.get(i) {
                out.push(char::from(b));
            }
            i = i.saturating_add(1);
        }
    }
    out
}

fn collect_templates(
    root: &Path,
    current: &Path,
    out: &mut Vec<(String, String, PathBuf, bool)>,
) -> io::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(current)?
        .collect::<io::Result<Vec<_>>>()?
        .into_iter()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_templates(root, &path, out)?;
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let SourceName::Template(stem) = classify_source_name(fname) {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let is_frag = rel.starts_with("include/");
            out.push((stem.to_owned(), rel, path, is_frag));
        }
    }
    Ok(())
}
