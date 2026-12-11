//! Helpers for build scripts: enumerate a shader directory, validate it, and generate a
//! typed Rust module for every `.tmpl.wgsl` file in it.
//!
//! This is the piece neither a macro nor a runtime API can provide. A macro can splice in
//! a file it is handed the name of, but it cannot read a directory, so it cannot notice
//! that a shader is malformed, cannot tell Cargo to rebuild when one changes, and cannot
//! know what a shader is parameterised over. Reading the headers at build time is what
//! lets the bindings be types rather than strings.
//!
//! ```rust
//! use std::path::PathBuf;
//!
//! struct Cleanup(PathBuf);
//! impl Drop for Cleanup {
//!     fn drop(&mut self) {
//!         if self.0.exists()
//!             && let Err(err) = std::fs::remove_dir_all(&self.0)
//!         {
//!             std::eprintln!("cleanup failed for {}: {err}", self.0.display());
//!         }
//!     }
//! }
//!
//! let root =
//!     std::env::temp_dir().join(format!("wgsl_tmpl_doctest_build_v2_{}", std::process::id()));
//! let _cleanup = Cleanup(root.clone());
//! let shader_dir = root.join("shaders");
//! let out_dir = root.join("out");
//! std::fs::create_dir_all(&shader_dir)?;
//! std::fs::create_dir_all(&out_dir)?;
//! let src = concat!(
//!     "/*! ---\n",
//!     "name: scale\n",
//!     "description: test\n",
//!     "params:\n",
//!     "  - BLOCK = u32\n",
//!     "test-matrix:\n",
//!     "  - { BLOCK: 64 }\n",
//!     "--- */\n",
//!     "@compute @workgroup_size(BLOCK) fn main() {}\n",
//! );
//! std::fs::write(shader_dir.join("scale.tmpl.wgsl"), src)?;
//! let generated = wgsl_tmpl::build_support::embed_shader_dir_to(&shader_dir, "shader", &out_dir)?;
//! assert!(generated.exists());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod cache;
mod lint;
mod pipeline;
pub mod prebake;
mod single_file;
pub mod spirv_sanitize;
mod wesl_pkg;

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    fs,
    path::{Path, PathBuf},
};

pub use lint::{LintReport, lint_shader_dir};
pub use prebake::{
    AppleSdk, DEFAULT_METAL_STD, DEFAULT_VULKAN_TARGET_ENV, ExternalSpirvCompiler,
    METALLIB_MAGIC_BYTES, MetallibCompileConfig, MetallibPrebakeOutcome, SPIRV_MAGIC_WORD,
    SpirvPrebakeInput, SpirvPrebakeReport, compile_stage_to_spirv_external,
    compile_to_spirv_external, detect_external_spirv_compiler, emit_prebaked_metallib_module,
    parse_spirv_words, prebake_metallib_source, prebake_spirv_module,
    strip_non_explicit_spirv_array_strides,
};
pub use single_file::{
    embed_shader_file, embed_shader_file_to, embed_shader_file_to_with_config,
    embed_shader_file_with_config,
};
pub use spirv_sanitize::{
    DECORATION_ARRAY_STRIDE, DECORATION_MATRIX_STRIDE, DECORATION_OFFSET, SPIRV_HEADER_WORDS,
    STORAGE_CLASS_FUNCTION, STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER, STORAGE_CLASS_PRIVATE,
    STORAGE_CLASS_PUSH_CONSTANT, STORAGE_CLASS_STORAGE_BUFFER, STORAGE_CLASS_UNIFORM,
    STORAGE_CLASS_WORKGROUP, SpirvSanitizeError, audit_no_non_explicit_layout_decorations,
    audit_no_workgroup_layout_decorations, strip_workgroup_array_strides,
};
pub use wesl_pkg::FragmentLibrary;
pub(crate) use wesl_pkg::{module_declares_type_name, reflect_standalone_fragment_structs};

use crate::{
    codegen,
    error::{Error, ErrorKind, Result},
    header::{Header, SourceName, classify_source_name},
    validate::KnownFragments,
};

/// Extension of the Rust file this module generates.
pub(super) const GENERATED_EXTENSION: &str = "rs";

/// Stable cache wire tag for [`PrecompiledPointsMode::Lazy`].
const MODE_WIRE_TAG_LAZY: u8 = 0;

/// Stable cache wire tag for [`PrecompiledPointsMode::TestOnly`].
const MODE_WIRE_TAG_TEST_ONLY: u8 = 1;

/// Stable cache wire tag for [`PrecompiledPointsMode::Always`].
const MODE_WIRE_TAG_ALWAYS: u8 = 2;

/// Controls whether build-time codegen embeds pre-expanded shader source strings into
/// `PRECOMPILED_POINTS` for every `test-matrix:` entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrecompiledPointsMode {
    /// Validate and reflect every `test-matrix:` point at build time, but emit an empty
    /// `PRECOMPILED_POINTS` slice so generated Rust files and release/WASM binaries stay
    /// compact and expand templates lazily from `include_str!` sources at runtime.
    #[default]
    Lazy,
    /// Write pre-expanded `PRECOMPILED_POINTS` tables to companion files under `OUT_DIR`
    /// included only under `#[cfg(test)]`, keeping non-test builds compact while preserving
    /// `Cow::Borrowed` precompiled lookups in tests.
    TestOnly,
    /// Embed pre-expanded `PRECOMPILED_POINTS` inline for every build target, enabling
    /// zero-allocation `Cow::Borrowed` lookups on every `TEST_MATRIX` point at runtime.
    Always,
}

impl PrecompiledPointsMode {
    /// Returns a stable wire discriminant for incremental cache invalidation across modes.
    #[must_use]
    pub(super) const fn wire_tag(self) -> u8 {
        match self {
            Self::Lazy => MODE_WIRE_TAG_LAZY,
            Self::TestOnly => MODE_WIRE_TAG_TEST_ONLY,
            Self::Always => MODE_WIRE_TAG_ALWAYS,
        }
    }

    /// Returns `true` when build-time reflection must retain expanded dialect strings.
    #[must_use]
    pub(super) const fn captures_precompiled_sources(self) -> bool {
        !matches!(self, Self::Lazy)
    }
}

/// Configuration for [`embed_shader_dir_with_config`] and [`embed_shader_dir_to_with_config`].
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EmbedConfig {
    /// How build-time pre-expanded `PRECOMPILED_POINTS` strings are emitted.
    pub precompiled_points: PrecompiledPointsMode,
    /// Additional filesystem directories whose shader templates are mounted as shared
    /// `//!include` fragments (validated, cached, and tracked via `cargo::rerun-if-changed`).
    pub include_dirs: Vec<PathBuf>,
    /// Pre-packaged fragment libraries imported from upstream Rust crates without copying
    /// shader sources into the downstream crate.
    pub libraries: Vec<FragmentLibrary>,
    /// Additional trait paths appended to `#[derive(...)]` on every generated `#[repr(C)]`
    /// struct mirror (for example `["bytemuck::Pod", "bytemuck::Zeroable"]`).
    pub struct_derives: Vec<String>,
    /// Additional trait paths appended to `#[derive(...)]` on generated `Params`, `Overrides`,
    /// and template enum types (`types:`, symbolic `enum(...)`, integer `enum(...)`,
    /// `EntryPoint`, and `WeslFeature`), e.g. `["serde::Serialize", "serde::Deserialize"]`.
    pub param_derives: Vec<String>,
    /// Optional directory where expanded, canonicalized `.wesl` files mirroring the source
    /// directory tree are written for downstream WESL linkers or game asset loaders.
    pub wesl_out_dir: Option<PathBuf>,
}

impl EmbedConfig {
    /// Creates a default [`EmbedConfig`] ([`PrecompiledPointsMode::Lazy`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            precompiled_points: PrecompiledPointsMode::Lazy,
            include_dirs: Vec::new(),
            libraries: Vec::new(),
            struct_derives: Vec::new(),
            param_derives: Vec::new(),
            wesl_out_dir: None,
        }
    }

    /// Creates an [`EmbedConfig`] using the specified [`PrecompiledPointsMode`].
    #[must_use]
    pub const fn with_precompiled_points(precompiled_points: PrecompiledPointsMode) -> Self {
        Self {
            precompiled_points,
            include_dirs: Vec::new(),
            libraries: Vec::new(),
            struct_derives: Vec::new(),
            param_derives: Vec::new(),
            wesl_out_dir: None,
        }
    }

    /// Mounts an additional directory of reusable `//!include` shader fragments.
    #[must_use]
    pub fn with_include_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.include_dirs.push(dir.into());
        self
    }

    /// Mounts multiple additional directories of reusable `//!include` shader fragments.
    #[must_use]
    pub fn with_include_dirs<I, P>(mut self, dirs: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.include_dirs.extend(dirs.into_iter().map(Into::into));
        self
    }

    /// Registers a cross-crate [`FragmentLibrary`] (e.g. `"::common_shaders::FRAGMENTS"`).
    #[must_use]
    pub fn with_library(
        mut self,
        rust_path: impl Into<String>,
        fragments: &[(&str, &str)],
    ) -> Self {
        self.libraries
            .push(FragmentLibrary::new(rust_path, fragments));
        self
    }

    /// Appends extra `#[derive(...)]` trait paths to every generated `#[repr(C)]` struct mirror
    /// (for example `&["::bytemuck::Pod", "::bytemuck::Zeroable"]`).
    #[must_use]
    pub fn with_struct_derives<I, S>(mut self, derives: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.struct_derives
            .extend(derives.into_iter().map(Into::into));
        self
    }

    /// Appends extra `#[derive(...)]` trait paths to generated `Params`, `Overrides`, and
    /// template domain/entry/feature enums (for example
    /// `&["::serde::Serialize", "::serde::Deserialize"]`).
    #[must_use]
    pub fn with_param_derives<I, S>(mut self, derives: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.param_derives
            .extend(derives.into_iter().map(Into::into));
        self
    }

    /// Writes expanded, canonicalized `.wesl` files mirroring the shader tree into `out_dir`.
    #[must_use]
    pub fn with_wesl_out_dir(mut self, out_dir: impl Into<PathBuf>) -> Self {
        self.wesl_out_dir = Some(out_dir.into());
        self
    }
}

/// Validates and expands every `.tmpl.wesl` file under `dir` into canonicalized `.wesl` module
/// files inside `wesl_out_dir`, preserving subdirectory structure for downstream WESL linkers.
///
/// # Errors
///
/// Returns an [`Error`] if any shader fails validation/expansion or if writing fails.
pub fn export_wesl_package_dir(
    dir: impl AsRef<Path>,
    include_dirs: &[impl AsRef<Path>],
    wesl_out_dir: impl AsRef<Path>,
) -> Result<Vec<PathBuf>> {
    let canon = strip_win_verbatim(
        fs::canonicalize(dir.as_ref())
            .map_err(|e| io_error(dir.as_ref(), format!("cannot open: {e}")))?,
    );
    let extra_dirs: Vec<PathBuf> = include_dirs
        .iter()
        .map(|p| p.as_ref().to_path_buf())
        .collect();
    let loaded = read_shader_dir_with_extras(&canon, &extra_dirs, &[])?;
    let mut known = KnownFragments::new();
    for shader in &loaded.shaders {
        known.insert_with_source(&shader.name, shader.header.clone(), &shader.source);
    }
    for shader in &loaded.shaders {
        crate::validate::validate_parsed_source(
            &shader.relative_with_ext,
            &shader.source,
            &shader.header,
            &known,
        )?;
    }
    wesl_pkg::write_exported_wesl_tree(&loaded.shaders, &loaded.known, &[], wesl_out_dir.as_ref())
}

/// Environment variable Cargo sets to the build script's output directory.
pub(super) const ENV_OUT_DIR: &str = "OUT_DIR";

/// Environment variable Cargo sets to the calling package's manifest directory.
const ENV_MANIFEST_DIR: &str = "CARGO_MANIFEST_DIR";

/// Cargo directive naming a path that should invalidate the build when it changes.
pub(super) const CARGO_RERUN_IF_CHANGED: &str = "cargo::rerun-if-changed";

/// Path separator used inside generated `include_str!` paths and doc labels.
const GENERATED_PATH_SEPARATOR: &str = "/";

/// Subdirectory holding shared `//!include` fragments rather than standalone kernels.
pub(super) const FRAGMENT_DIR: &str = "include";

/// Inline marker comment denoting a fragment template outside [`FRAGMENT_DIR`].
pub(super) const FRAGMENT_MARKER: &str = "#Fragment";

/// Banner marking the generated file as off limits to hand editing.
pub(super) const GENERATED_BANNER: &str = "// @generated by wgsl-tmpl. Do not edit.\n";

/// Windows verbatim path prefix stripped after canonicalization when not a UNC path.
const WIN_VERBATIM_PREFIX: &str = "\\\\?\\";

/// Windows UNC verbatim subpath marker.
const WIN_UNC_PREFIX: &str = "UNC\\";

/// Fallback label for outer module doc comments when a directory basename is unavailable.
const DEFAULT_DIR_LABEL: &str = "shaders";

/// One discovered shader source.
#[derive(Debug)]
pub(super) struct Shader {
    /// The `//!include` name and module name: the file stem without `.tmpl.wgsl`.
    pub(super) name: String,
    /// Path relative to the shader root including extension, using [`GENERATED_PATH_SEPARATOR`].
    pub(super) relative_with_ext: String,
    /// Absolute path of the file, spliced into the generated `include_str!`.
    pub(super) absolute: String,
    /// File contents.
    pub(super) source: String,
    /// The parsed frontmatter block.
    pub(super) header: Header,
    /// Whether this file lives under [`FRAGMENT_DIR`].
    pub(super) is_fragment: bool,
    /// Whether this file was loaded from a mounted external `EmbedConfig::include_dirs` path.
    pub(super) is_external_include: bool,
}

/// Validates every shader in `dir` and writes a `module_name` module into `OUT_DIR`.
///
/// Performs four jobs that together make shader handling a build-time concern:
///
/// 1. every `*.tmpl.wgsl` file in `dir` (recursively) is checked by structural validation,
///    so a malformed directive or header fails `cargo build` rather than surfacing later on a GPU;
/// 2. a file that is WGSL but not a template is rejected outright, so nothing can opt out
///    of that check by being renamed;
/// 3. `rerun-if-changed` is emitted for the directory and each file, so adding or
///    editing a shader rebuilds the crate;
/// 4. a `pub mod <module_name>` tree is generated, with one module per template holding
///    its source and a typed `Params` struct, so binding a shader is checked by rustc.
///
/// When `dir` contains an `include/` subdirectory, its files are shared `//!include`
/// fragments rather than kernels: they get no module of their own, and are instead
/// registered with every template through the generated `FRAGMENTS` constant.
///
/// # Errors
///
/// Returns an [`Error`] if `dir` or one of its files cannot be read, if a file name is
/// not valid UTF-8, if two shaders share a file stem, if `OUT_DIR` is unset or
/// unwritable, if any shader fails validation, or if a declaration cannot be lowered to
/// Rust.
pub fn embed_shader_dir(dir: impl AsRef<Path>, module_name: &str) -> Result<PathBuf> {
    embed_shader_dir_with_config(dir, module_name, EmbedConfig::default())
}

/// [`embed_shader_dir`] configured with an explicit [`EmbedConfig`].
///
/// # Errors
///
/// Returns an [`Error`] under the same conditions as [`embed_shader_dir`].
pub fn embed_shader_dir_with_config(
    dir: impl AsRef<Path>,
    module_name: &str,
    config: EmbedConfig,
) -> Result<PathBuf> {
    let dir = dir.as_ref();
    let out_dir = std::env::var_os(ENV_OUT_DIR).ok_or_else(|| {
        io_error(
            dir,
            format!("{ENV_OUT_DIR} is not set; this is not a build script"),
        )
    })?;
    embed_shader_dir_to_with_config(dir, module_name, Path::new(&out_dir), config)
}

/// [`embed_shader_dir`] with the output directory passed explicitly instead of read
/// from `OUT_DIR`.
///
/// This is the whole of the build-script helper minus the one environment lookup, so a
/// test or a tool can run the same validation and code generation against a directory
/// of its choosing without mutating the process environment.
///
/// # Errors
///
/// Returns an [`Error`] under the same conditions as [`embed_shader_dir`], except that
/// `OUT_DIR` is never consulted.
pub fn embed_shader_dir_to(
    dir: impl AsRef<Path>,
    module_name: &str,
    out_dir: &Path,
) -> Result<PathBuf> {
    embed_shader_dir_to_with_config(dir, module_name, out_dir, EmbedConfig::default())
}

/// [`embed_shader_dir_to`] configured with an explicit [`EmbedConfig`].
///
/// Uses a per-shader content-hash incremental cache under `out_dir/.wgsl_tmpl_cache/`
/// and bounded multi-threaded validation/reflection (up to 4 threads via `std::thread::scope`)
/// while emitting bit-for-bit deterministic Rust output.
///
/// # Errors
///
/// Returns an [`Error`] under the same conditions as [`embed_shader_dir_to`].
pub fn embed_shader_dir_to_with_config(
    dir: impl AsRef<Path>,
    module_name: &str,
    out_dir: &Path,
    config: EmbedConfig,
) -> Result<PathBuf> {
    embed_shader_dir_to_inner(dir.as_ref(), module_name, out_dir, config).map(|(path, _stats)| path)
}

/// Internal worker returning both the generated module path and incremental cache statistics.
fn embed_shader_dir_to_inner(
    raw_dir: &Path,
    module_name: &str,
    out_dir: &Path,
    config: EmbedConfig,
) -> Result<(PathBuf, cache::CacheStats)> {
    codegen::validate_module_ident(module_name)?;
    let EmbedConfig {
        precompiled_points,
        include_dirs,
        libraries,
        struct_derives,
        param_derives,
        wesl_out_dir,
    } = config;

    let mut validated_derives = Vec::with_capacity(struct_derives.len());
    for drv in struct_derives {
        let clean = wesl_pkg::validate_rust_path("struct_derives", &drv)?;
        if !validated_derives.contains(&clean) {
            validated_derives.push(clean);
        }
    }
    let mut validated_param_derives = Vec::with_capacity(param_derives.len());
    for drv in param_derives {
        let clean = wesl_pkg::validate_rust_path("param_derives", &drv)?;
        if !validated_param_derives.contains(&clean) {
            validated_param_derives.push(clean);
        }
    }
    let mut library_paths = Vec::with_capacity(libraries.len());
    let mut external_includes: Vec<(String, String)> = Vec::new();
    for lib in libraries {
        library_paths.push(wesl_pkg::validate_rust_path(
            "FragmentLibrary::rust_path",
            &lib.rust_path,
        )?);
        external_includes.extend(lib.fragments);
    }

    let canon = strip_win_verbatim(
        fs::canonicalize(raw_dir).map_err(|e| io_error(raw_dir, format!("cannot open: {e}")))?,
    );
    let dir_label = display_dir_label(raw_dir, &canon);

    let LoadedShaderTree {
        shaders,
        extra_canons,
        known: lib_headers,
    } = read_shader_dir_with_extras(&canon, &include_dirs, &external_includes)?;
    let mut known = KnownFragments::new();
    for (name, src) in &external_includes {
        let stem = crate::header::include_stem(name);
        if let Some(hdr) = lib_headers.get(stem) {
            known.insert_with_source(stem, hdr.clone(), src);
        }
    }
    for shader in &shaders {
        known.insert_with_source(&shader.name, shader.header.clone(), &shader.source);
    }

    let codegen_paths = pipeline::build_codegen_paths(&shaders, out_dir);
    let (kernels, fragments) = pipeline::partition_codegen_units(&shaders, &codegen_paths);
    let reflect_req = pipeline::ReflectBatchRequest {
        shaders: &shaders,
        kernels: &kernels,
        fragments: &fragments,
        external_includes: &external_includes,
        known: &known,
        module_name,
        out_dir,
        mode: precompiled_points,
    };
    let (layouts_by_kernel, stats) = pipeline::validate_and_reflect_shaders(&reflect_req)?;

    emit_rerun_directives(&canon, &shaders)?;
    for extra_dir in &extra_canons {
        emit_dir_tree_rerun_directives(extra_dir)?;
    }

    if let Some(wesl_dir) = wesl_out_dir {
        let _exported = wesl_pkg::write_exported_wesl_tree(
            &shaders,
            known.headers(),
            &external_includes,
            &wesl_dir,
        )?;
    }

    let test_only_paths = if precompiled_points == PrecompiledPointsMode::TestOnly {
        pipeline::write_test_only_precompiled_files(
            out_dir,
            module_name,
            &kernels,
            &layouts_by_kernel,
        )?
    } else {
        pipeline::remove_test_only_precompiled_dir(out_dir, module_name)?;
        BTreeMap::new()
    };

    let render_opts = codegen::ModuleRenderOpts {
        mode: precompiled_points,
        test_only_include_paths: &test_only_paths,
        library_paths: &library_paths,
        struct_derives: &validated_derives,
        param_derives: &validated_param_derives,
    };
    let module = codegen::render_module_with_layouts(
        module_name,
        &dir_label,
        &kernels,
        &fragments,
        &layouts_by_kernel,
        &render_opts,
    )?;
    let rendered = format!("{GENERATED_BANNER}{module}");
    let generated = out_dir.join(format!("{module_name}.{GENERATED_EXTENSION}"));
    pipeline::write_if_changed(&generated, &rendered)?;

    Ok((generated, stats))
}

/// Strips Windows `\\?\` verbatim prefixes after `fs::canonicalize` unless it is a UNC path.
pub(super) fn strip_win_verbatim(canon: PathBuf) -> PathBuf {
    match canon
        .to_str()
        .and_then(|s| s.strip_prefix(WIN_VERBATIM_PREFIX))
        .filter(|rest| !rest.starts_with(WIN_UNC_PREFIX))
    {
        Some(stripped) => PathBuf::from(stripped),
        None => canon,
    }
}

/// Normalizes a path to forward-slash separators without any leading `./`.
fn slash_path(path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => parts.push(".."),
            std::path::Component::Normal(seg) => parts.push(seg.to_str()?),
            std::path::Component::RootDir | std::path::Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(GENERATED_PATH_SEPARATOR))
    }
}

/// Returns a clean, machine-independent directory label for generated rustdoc comments so
/// absolute host paths never leak into generated files.
fn display_dir_label(raw_dir: &Path, canon_dir: &Path) -> String {
    if raw_dir.is_relative()
        && let Some(clean) = slash_path(raw_dir)
    {
        return clean;
    }
    if let Some(manifest_os) = std::env::var_os(ENV_MANIFEST_DIR) {
        match fs::canonicalize(Path::new(&manifest_os)) {
            Ok(manifest_canon) => {
                let manifest_canon = strip_win_verbatim(manifest_canon);
                match canon_dir.strip_prefix(&manifest_canon) {
                    Ok(rel) => {
                        if let Some(clean) = slash_path(rel) {
                            return clean;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            path = %canon_dir.display(),
                            manifest = %manifest_canon.display(),
                            error = %err,
                            "shader directory is outside CARGO_MANIFEST_DIR; using basename label",
                        );
                    }
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "failed to canonicalize CARGO_MANIFEST_DIR; using basename label",
                );
            }
        }
    }
    canon_dir
        .file_name()
        .and_then(|name| name.to_str())
        .or_else(|| raw_dir.file_name().and_then(|name| name.to_str()))
        .unwrap_or(DEFAULT_DIR_LABEL)
        .to_owned()
}

/// Expands every `test-matrix:` point (plus the default point for zero-required-parameter
/// kernels when `test-matrix:` is empty) across both `Vulkan` and `WebGpu` dialects so that
/// active `//!panic` branches, include cycles, and cross-fragment declaration conflicts
/// fail at `cargo build` time rather than runtime.
pub(super) fn validate_shader_matrix_points(
    shader: &Shader,
    all_shaders: &[Shader],
    external_includes: &[(String, String)],
    known_headers: &BTreeMap<String, Header>,
) -> Result<()> {
    let default_point = crate::header::TestPoint::default();
    let points: &[crate::header::TestPoint] = if !shader.header.test_matrix.is_empty() {
        &shader.header.test_matrix
    } else if !shader.is_fragment
        && shader
            .header
            .types
            .values()
            .all(|t| t.default_binding().is_some())
        && shader.header.params.values().all(|p| p.default.is_some())
    {
        core::slice::from_ref(&default_point)
    } else {
        &[]
    };

    if points.is_empty() {
        return Ok(());
    }

    let mut includes: BTreeMap<&str, &str> = BTreeMap::new();
    for (ext_name, ext_src) in external_includes {
        includes.insert(crate::header::include_stem(ext_name), ext_src.as_str());
    }
    for other in all_shaders {
        if other.name != shader.name {
            includes.insert(other.name.as_str(), other.source.as_str());
        }
    }

    let lang = crate::header::source_language(&shader.relative_with_ext)
        .unwrap_or(crate::header::SourceLanguage::Wgsl);
    let slot = shader
        .header
        .webgpu_push_slot
        .unwrap_or(crate::dialect::PushConstantSlot::DEFAULT_WEBGPU);

    for point in points {
        match lang {
            crate::header::SourceLanguage::Wgsl => {
                let body = crate::template::expand_point_body_borrowed(
                    &shader.relative_with_ext,
                    &shader.source,
                    &shader.header,
                    point,
                    &includes,
                    known_headers,
                    crate::TargetDialect::Vulkan,
                )?;
                let vk = crate::dialect::try_lower_dialect_with_slot(
                    &shader.relative_with_ext,
                    body,
                    crate::TargetDialect::Vulkan,
                    slot,
                )?;
                if vk.has_push_constants
                    && let Some(line) =
                        crate::dialect::find_webgpu_push_slot_collision_line(vk.as_str(), slot)
                {
                    return Err(Error::new(
                        shader.relative_with_ext.clone(),
                        line,
                        ErrorKind::PushConstantSlotCollision {
                            group: slot.group,
                            binding: slot.binding,
                        },
                    ));
                }
            }
            crate::header::SourceLanguage::Wesl => {
                let body = crate::template::expand_point_body_borrowed(
                    &shader.relative_with_ext,
                    &shader.source,
                    &shader.header,
                    point,
                    &includes,
                    known_headers,
                    crate::TargetDialect::Wesl,
                )?;
                let _wesl = crate::dialect::try_lower_dialect_with_slot(
                    &shader.relative_with_ext,
                    body,
                    crate::TargetDialect::Wesl,
                    slot,
                )?;
            }
            crate::header::SourceLanguage::Msl => {
                let body = crate::template::expand_point_body_borrowed(
                    &shader.relative_with_ext,
                    &shader.source,
                    &shader.header,
                    point,
                    &includes,
                    known_headers,
                    crate::TargetDialect::Msl,
                )?;
                let _msl = crate::dialect::try_lower_dialect_with_slot(
                    &shader.relative_with_ext,
                    body,
                    crate::TargetDialect::Msl,
                    slot,
                )?;
            }
            crate::header::SourceLanguage::Glsl => {
                let body = crate::template::expand_point_body_borrowed(
                    &shader.relative_with_ext,
                    &shader.source,
                    &shader.header,
                    point,
                    &includes,
                    known_headers,
                    crate::TargetDialect::Glsl,
                )?;
                let _glsl = crate::dialect::try_lower_dialect_with_slot(
                    &shader.relative_with_ext,
                    body,
                    crate::TargetDialect::Glsl,
                    slot,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn render(module_name: &str, dir: &Path, shaders: &[Shader]) -> Result<String> {
    let mut known_headers = BTreeMap::new();
    for shader in shaders {
        known_headers.insert(shader.name.clone(), shader.header.clone());
    }
    let label = display_dir_label(dir, dir);
    let (kernels, fragments) = pipeline::partition_codegen_units(shaders, &[]);
    let module = codegen::render_module(
        module_name,
        &label,
        &kernels,
        &fragments,
        &known_headers,
        PrecompiledPointsMode::Lazy,
    )?;
    Ok(format!("{GENERATED_BANNER}{module}"))
}

pub(super) struct RawShader {
    name: String,
    absolute: String,
    relative_with_ext: String,
    source: String,
    is_fragment: bool,
    is_external_include: bool,
}

/// Reads every `*.tmpl.{wgsl,wesl,metal,glsl}` file at or below `dir` (plus optional
/// `extra_include_dirs` treated as shared fragments and pre-registered `external_includes`),
/// keyed by unique logical stem.
#[cfg(test)]
fn read_shader_dir(dir: &Path) -> Result<Vec<Shader>> {
    read_shader_dir_with_extras(dir, &[], &[]).map(|loaded| loaded.shaders)
}

struct LoadedShaderTree {
    shaders: Vec<Shader>,
    extra_canons: Vec<PathBuf>,
    known: BTreeMap<String, Header>,
}

fn read_shader_dir_with_extras(
    dir: &Path,
    extra_include_dirs: &[PathBuf],
    external_includes: &[(String, String)],
) -> Result<LoadedShaderTree> {
    let root_canon = strip_win_verbatim(
        fs::canonicalize(dir).map_err(|e| io_error(dir, format!("cannot open: {e}")))?,
    );
    let mut raw_shaders = Vec::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut ancestors: BTreeSet<PathBuf> = BTreeSet::new();
    ancestors.insert(root_canon);
    collect_shaders(dir, dir, false, &mut raw_shaders, &mut seen, &mut ancestors)?;

    let mut extra_canons = Vec::with_capacity(extra_include_dirs.len());
    for extra in extra_include_dirs {
        let ex_canon = strip_win_verbatim(
            fs::canonicalize(extra).map_err(|e| io_error(extra, format!("cannot open: {e}")))?,
        );
        if extra_canons.contains(&ex_canon) {
            continue;
        }
        let mut ex_ancestors = BTreeSet::new();
        ex_ancestors.insert(ex_canon.clone());
        collect_shaders(
            &ex_canon,
            &ex_canon,
            true,
            &mut raw_shaders,
            &mut seen,
            &mut ex_ancestors,
        )?;
        extra_canons.push(ex_canon);
    }

    let (shaders, known) = resolve_raw_shaders(raw_shaders, &seen, external_includes)?;
    Ok(LoadedShaderTree {
        shaders,
        extra_canons,
        known,
    })
}

/// Resolves cross-template `<stem>.<Item>` frontmatter dependencies to a fixed point and sorts
/// shaders deterministically by stem.
pub(super) fn resolve_raw_shaders(
    mut raw_shaders: Vec<RawShader>,
    seen: &BTreeMap<String, String>,
    external_includes: &[(String, String)],
) -> Result<(Vec<Shader>, BTreeMap<String, Header>)> {
    raw_shaders.sort_by(|left, right| {
        let left_frag = left.is_fragment || left.source.contains(FRAGMENT_MARKER);
        let right_frag = right.is_fragment || right.source.contains(FRAGMENT_MARKER);
        (!left_frag, &left.relative_with_ext).cmp(&(!right_frag, &right.relative_with_ext))
    });

    let mut known: BTreeMap<String, Header> = BTreeMap::new();
    if !external_includes.is_empty() {
        let mut seen_lib: BTreeMap<String, String> = BTreeMap::new();
        for (raw_name, _src) in external_includes {
            let stem = crate::header::include_stem(raw_name).to_owned();
            let label = format!("<library>/{raw_name}");
            if let Some(first) = seen_lib.insert(stem.clone(), label.clone()) {
                return Err(Error::new(
                    label.clone(),
                    0,
                    ErrorKind::DuplicateStem {
                        stem,
                        first,
                        second: label,
                    },
                ));
            }
        }
        let lib_known = KnownFragments::parse(
            external_includes
                .iter()
                .map(|(n, s)| (n.as_str(), s.as_str())),
        )?;
        for (stem, hdr) in lib_known.headers() {
            if let Some(existing_path) = seen.get(stem) {
                return Err(Error::new(
                    existing_path.clone(),
                    0,
                    ErrorKind::DuplicateStem {
                        stem: stem.clone(),
                        first: format!("<library>/{stem}"),
                        second: existing_path.clone(),
                    },
                ));
            }
            known.insert(stem.clone(), hdr.clone());
        }
    }
    let mut shaders = Vec::with_capacity(raw_shaders.len());
    let mut pending = raw_shaders;

    while !pending.is_empty() {
        let mut deferred = Vec::new();
        let mut first_err: Option<Error> = None;
        let mut progressed = false;

        for raw in pending {
            match Header::parse_with_known(&raw.relative_with_ext, &raw.source, &known) {
                Ok(header) => {
                    known.insert(raw.name.clone(), header.clone());
                    shaders.push(Shader {
                        name: raw.name,
                        absolute: raw.absolute,
                        relative_with_ext: raw.relative_with_ext,
                        source: raw.source,
                        header,
                        is_fragment: raw.is_fragment,
                        is_external_include: raw.is_external_include,
                    });
                    progressed = true;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    deferred.push(raw);
                }
            }
        }

        if !progressed {
            if let Some(err) = first_err {
                return Err(err);
            }
            break;
        }
        pending = deferred;
    }

    shaders.sort_by(|left, right| left.name.cmp(&right.name));
    Ok((shaders, known))
}

/// Recursive worker for [`read_shader_dir`].
pub(super) fn collect_shaders(
    root: &Path,
    current: &Path,
    force_fragment: bool,
    raw_shaders: &mut Vec<RawShader>,
    seen: &mut BTreeMap<String, String>,
    ancestors: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let entries = fs::read_dir(current)
        .map_err(|e| io_error(current, format!("cannot read directory: {e}")))?;

    let mut paths = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|e| io_error(current, format!("cannot read directory entry: {e}")))?;
        paths.push(entry.path());
    }
    paths.sort();

    for path in paths {
        if path.is_dir() {
            let dir_canon = strip_win_verbatim(
                fs::canonicalize(&path)
                    .map_err(|e| io_error(&path, format!("cannot open directory: {e}")))?,
            );
            if !ancestors.insert(dir_canon.clone()) {
                return Err(io_error(&path, "directory symlink cycle detected"));
            }
            let sub_res =
                collect_shaders(root, &path, force_fragment, raw_shaders, seen, ancestors);
            ancestors.remove(&dir_canon);
            sub_res?;
            continue;
        }

        let Some(raw_name) = path.file_name() else {
            continue;
        };
        let Some(file_name) = raw_name.to_str() else {
            return Err(io_error(&path, "file name is not valid UTF-8"));
        };
        let stem = match classify_source_name(file_name) {
            SourceName::Template(stem) => stem,
            SourceName::NotATemplate => {
                return Err(Error::new(
                    relative_path_with_ext(root, &path)?,
                    1,
                    ErrorKind::NotATemplate,
                ));
            }
            SourceName::Ignored => continue,
        };

        let name = stem.to_owned();
        let relative_with_ext = relative_path_with_ext(root, &path)?;

        match seen.entry(name.clone()) {
            Entry::Occupied(previous) => {
                return Err(Error::new(
                    relative_with_ext.clone(),
                    0,
                    ErrorKind::DuplicateStem {
                        stem: name,
                        first: previous.get().clone(),
                        second: relative_with_ext,
                    },
                ));
            }
            Entry::Vacant(slot) => {
                slot.insert(relative_with_ext.clone());
            }
        }
        let is_fragment = force_fragment || is_fragment_unit(&relative_with_ext);

        let source =
            fs::read_to_string(&path).map_err(|e| io_error(&path, format!("cannot read: {e}")))?;

        raw_shaders.push(RawShader {
            name,
            absolute: format!(
                "{root}{GENERATED_PATH_SEPARATOR}{relative_with_ext}",
                root = root.display()
            ),
            relative_with_ext,
            source,
            is_fragment,
            is_external_include: force_fragment,
        });
    }
    Ok(())
}

/// Returns `true` when `relative_with_ext` lives under [`FRAGMENT_DIR`].
pub(super) fn is_fragment_unit(relative_with_ext: &str) -> bool {
    relative_with_ext
        .split(GENERATED_PATH_SEPARATOR)
        .next()
        .is_some_and(|first| first == FRAGMENT_DIR)
}

/// Renders `path` relative to `root` using [`GENERATED_PATH_SEPARATOR`], preserving its filename and extension.
pub(super) fn relative_path_with_ext(root: &Path, path: &Path) -> Result<String> {
    let stripped = path
        .strip_prefix(root)
        .map_err(|e| io_error(path, format!("path escapes the shader root: {e}")))?;

    let mut parts = Vec::new();
    for component in stripped.components() {
        let part = component
            .as_os_str()
            .to_str()
            .ok_or_else(|| io_error(path, "shader paths must be valid UTF-8".to_owned()))?;
        parts.push(part);
    }
    Ok(parts.join(GENERATED_PATH_SEPARATOR))
}

/// Tells Cargo which paths invalidate the build (the root directory, every nested
/// subdirectory, and every shader file so adding new fragments under `include/` rebuilds).
fn emit_rerun_directives(dir: &Path, shaders: &[Shader]) -> Result<()> {
    use std::io::Write as _;
    let mut stdout = std::io::stdout().lock();
    for path in collect_rerun_paths(dir, shaders) {
        writeln!(stdout, "{CARGO_RERUN_IF_CHANGED}={}", path.display())
            .map_err(|err| io_error(&path, err))?;
    }
    Ok(())
}

/// Emits `cargo::rerun-if-changed` for an additional mounted include directory and its subfolders.
fn emit_dir_tree_rerun_directives(extra_dir: &Path) -> Result<()> {
    use std::io::Write as _;
    let mut dirs = BTreeSet::new();
    let mut ancestors = BTreeSet::new();
    collect_nested_dirs(extra_dir, &mut dirs, &mut ancestors);
    let mut stdout = std::io::stdout().lock();
    for path in dirs {
        writeln!(stdout, "{CARGO_RERUN_IF_CHANGED}={}", path.display())
            .map_err(|err| io_error(&path, err))?;
    }
    Ok(())
}

/// Collects the ordered list of directories and shader files that must trigger a rebuild.
fn collect_rerun_paths(dir: &Path, shaders: &[Shader]) -> Vec<PathBuf> {
    let mut dirs = BTreeSet::new();
    let mut ancestors = BTreeSet::new();
    collect_nested_dirs(dir, &mut dirs, &mut ancestors);
    dirs.insert(dir.to_path_buf());
    let include_dir = dir.join(FRAGMENT_DIR);
    if include_dir.is_dir() {
        dirs.insert(include_dir);
    }
    let mut file_paths = Vec::with_capacity(shaders.len());
    for shader in shaders {
        let abs_path = PathBuf::from(&shader.absolute);
        let shader_path = if abs_path.is_file() {
            abs_path
        } else {
            dir.join(&shader.relative_with_ext)
        };
        let mut cursor = shader_path.parent();
        while let Some(parent) = cursor {
            if !parent.starts_with(dir) {
                break;
            }
            if !dirs.insert(parent.to_path_buf()) {
                break;
            }
            cursor = parent.parent();
        }
        file_paths.push(shader_path);
    }
    let mut paths: Vec<PathBuf> = dirs.into_iter().collect();
    paths.extend(file_paths);
    paths
}

/// Recursively adds `current` and every nested subdirectory under `current` to `dirs` with
/// canonicalized ancestor cycle protection so initially empty folders also trigger rebuilds.
fn collect_nested_dirs(
    current: &Path,
    dirs: &mut BTreeSet<PathBuf>,
    ancestors: &mut BTreeSet<PathBuf>,
) {
    let canon = match fs::canonicalize(current) {
        Ok(c) => strip_win_verbatim(c),
        Err(err) => {
            tracing::debug!(
                path = %current.display(),
                error = %err,
                "skipping uncanonicalizable directory in collect_rerun_paths",
            );
            return;
        }
    };
    if !ancestors.insert(canon.clone()) {
        return;
    }
    dirs.insert(current.to_path_buf());
    match fs::read_dir(current) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(item) => {
                        let path = item.path();
                        if path.is_dir() {
                            collect_nested_dirs(&path, dirs, ancestors);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            path = %current.display(),
                            error = %err,
                            "skipping unreadable entry in collect_rerun_paths",
                        );
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(
                path = %current.display(),
                error = %err,
                "skipping unreadable directory in collect_rerun_paths",
            );
        }
    }
    ancestors.remove(&canon);
}

/// Builds an IO-flavoured error attributed to a path rather than a line.
pub(super) fn io_error(path: &Path, message: impl core::fmt::Display) -> Error {
    Error::new(
        path.display().to_string(),
        0,
        ErrorKind::Io {
            message: format!("{}: {message}", path.display()),
        },
    )
}

#[cfg(test)]
mod tests;
