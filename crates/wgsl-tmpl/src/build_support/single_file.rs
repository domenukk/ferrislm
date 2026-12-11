//! Single-template build-script helpers (`embed_shader_file*`) for crates with standalone shaders.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};

use super::{
    CARGO_RERUN_IF_CHANGED, ENV_OUT_DIR, EmbedConfig, FRAGMENT_DIR, GENERATED_BANNER,
    GENERATED_EXTENSION, PrecompiledPointsMode, RawShader, collect_shaders, display_dir_label,
    emit_dir_tree_rerun_directives, io_error, pipeline, resolve_raw_shaders, strip_win_verbatim,
    wesl_pkg,
};
use crate::{
    codegen,
    error::{Error, ErrorKind, Result},
    header::{SourceName, classify_source_name, include_stem},
    validate::KnownFragments,
};

/// Validates and embeds a single `*.tmpl.{wgsl,wesl,metal,glsl}` file into
/// `$OUT_DIR/<module_name>.rs`.
///
/// Emits `cargo::rerun-if-changed`, generates the same typed `Params`/`Overrides`/reflection
/// surface as [`super::embed_shader_dir`], and auto-mounts any adjacent `include/` directory.
///
/// # Errors
///
/// Returns an [`Error`] if `$OUT_DIR` is unset, `file` is missing or not a template, or validation
/// or code generation fails.
pub fn embed_shader_file(file: impl AsRef<Path>, module_name: &str) -> Result<PathBuf> {
    embed_shader_file_with_config(file, module_name, EmbedConfig::new())
}

/// Validates and embeds a single shader template into `$OUT_DIR/<module_name>.rs` using `config`.
///
/// # Errors
///
/// As [`embed_shader_file`].
pub fn embed_shader_file_with_config(
    file: impl AsRef<Path>,
    module_name: &str,
    config: EmbedConfig,
) -> Result<PathBuf> {
    let raw_file = file.as_ref();
    let out_dir = env::var_os(ENV_OUT_DIR).ok_or_else(|| {
        io_error(
            raw_file,
            format!("${ENV_OUT_DIR} is not set; call this from a build script"),
        )
    })?;
    embed_shader_file_to_with_config(raw_file, module_name, Path::new(&out_dir), config)
}

/// Like [`embed_shader_file`], writing `<module_name>.rs` into `out_dir` instead of `$OUT_DIR`.
///
/// # Errors
///
/// As [`embed_shader_file`], aside from `$OUT_DIR`.
pub fn embed_shader_file_to(
    file: impl AsRef<Path>,
    module_name: &str,
    out_dir: impl AsRef<Path>,
) -> Result<PathBuf> {
    embed_shader_file_to_with_config(file, module_name, out_dir, EmbedConfig::new())
}

/// Like [`embed_shader_file_to`], accepting an [`EmbedConfig`] (supporting `with_include_dir`,
/// `with_library`, `with_struct_derives`, `with_param_derives`, `with_precompiled_points`, and
/// `with_wesl_out_dir`).
///
/// # Errors
///
/// As [`embed_shader_file_to`].
pub fn embed_shader_file_to_with_config(
    file: impl AsRef<Path>,
    module_name: &str,
    out_dir: impl AsRef<Path>,
    config: EmbedConfig,
) -> Result<PathBuf> {
    let raw_file = file.as_ref();
    let out_dir = out_dir.as_ref();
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

    let canon_file = strip_win_verbatim(
        fs::canonicalize(raw_file).map_err(|e| io_error(raw_file, format!("cannot open: {e}")))?,
    );
    if !canon_file.is_file() {
        return Err(io_error(raw_file, "expected a regular template file"));
    }
    let file_name = canon_file
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io_error(raw_file, "non-UTF-8 file name"))?
        .to_owned();
    let stem = match classify_source_name(&file_name) {
        SourceName::Template(s) => s.to_owned(),
        _ => return Err(Error::new(file_name, 0, ErrorKind::NotATemplate)),
    };
    let absolute = canon_file
        .to_str()
        .ok_or_else(|| io_error(&canon_file, "non-UTF-8 file path"))?
        .to_owned();
    let source =
        fs::read_to_string(&canon_file).map_err(|e| io_error(&canon_file, e.to_string()))?;

    let mut raw_shaders = Vec::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    seen.insert(stem.clone(), file_name.clone());
    raw_shaders.push(RawShader {
        name: stem,
        absolute,
        relative_with_ext: file_name,
        source,
        is_fragment: false,
        is_external_include: false,
    });

    let mut extra_canons = Vec::with_capacity(include_dirs.len().saturating_add(1));
    if let Some(parent) = canon_file.parent() {
        let sibling_inc = parent.join(FRAGMENT_DIR);
        if sibling_inc.is_dir() {
            let sib_canon = strip_win_verbatim(
                fs::canonicalize(&sibling_inc)
                    .map_err(|e| io_error(&sibling_inc, format!("cannot open: {e}")))?,
            );
            let parent_canon = strip_win_verbatim(
                fs::canonicalize(parent)
                    .map_err(|e| io_error(parent, format!("cannot open: {e}")))?,
            );
            let mut sib_ancestors = BTreeSet::new();
            sib_ancestors.insert(sib_canon.clone());
            // Use `parent_canon` as root so sibling fragments carry `include/<name>` relative paths
            // and `is_external_include = false` (exported by `with_wesl_out_dir`, distinct in `DuplicateStem`).
            collect_shaders(
                &parent_canon,
                &sib_canon,
                false,
                &mut raw_shaders,
                &mut seen,
                &mut sib_ancestors,
            )?;
            extra_canons.push(sib_canon);
        }
    }

    for extra in &include_dirs {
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

    let (shaders, lib_headers) = resolve_raw_shaders(raw_shaders, &seen, &external_includes)?;
    let mut known = KnownFragments::new();
    for (name, src) in &external_includes {
        let lib_stem = include_stem(name);
        if let Some(hdr) = lib_headers.get(lib_stem) {
            known.insert_with_source(lib_stem, hdr.clone(), src);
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
    let (layouts_by_kernel, _stats) = pipeline::validate_and_reflect_shaders(&reflect_req)?;

    {
        let mut stdout = std::io::stdout().lock();
        for shader in &shaders {
            std::io::Write::write_all(
                &mut stdout,
                format!("{CARGO_RERUN_IF_CHANGED}={}\n", shader.absolute).as_bytes(),
            )
            .map_err(|e| io_error(&canon_file, format!("failed writing cargo directive: {e}")))?;
        }
    }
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

    let file_label = display_dir_label(raw_file, &canon_file);
    let render_opts = codegen::ModuleRenderOpts {
        mode: precompiled_points,
        test_only_include_paths: &test_only_paths,
        library_paths: &library_paths,
        struct_derives: &validated_derives,
        param_derives: &validated_param_derives,
    };
    let module = codegen::render_module_with_layouts(
        module_name,
        &file_label,
        &kernels,
        &fragments,
        &layouts_by_kernel,
        &render_opts,
    )?;
    let rendered = format!("{GENERATED_BANNER}{module}");
    let generated = out_dir.join(format!("{module_name}.{GENERATED_EXTENSION}"));
    pipeline::write_if_changed(&generated, &rendered)?;
    Ok(generated)
}
