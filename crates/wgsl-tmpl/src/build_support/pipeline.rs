//! Parallel shader validation, matrix reflection, and companion file emission pipeline.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{
    GENERATED_EXTENSION, PrecompiledPointsMode, Shader, cache, io_error, strip_win_verbatim,
    validate_shader_matrix_points,
};
use crate::{
    codegen::{Fragment, Kernel},
    error::{Error, Result},
    reflect::{KernelPointLayouts, reflect_kernel_points, render_precompiled_points_expr},
    validate::{KnownFragments, validate_parsed_source},
};

/// Suffix appended to `module_name` for companion `TestOnly` precompiled-point files.
const PRECOMPILED_DIR_SUFFIX: &str = "_precompiled";

/// Maximum concurrent worker threads used during cold/incremental shader validation.
const MAX_VALIDATION_THREADS: usize = 4;

/// Phase-tagged validation/reflection failure preserving deterministic serial error precedence
/// across parallel worker threads.
enum ShaderWorkError {
    Structural(Error),
    FragmentMatrix(Error),
    KernelReflect(Error),
}

/// Computes a forward-slash relative path from `base_dir` to `target_file` (e.g.
/// `"/../../shaders/sky.tmpl.wesl"`), returning `None` when paths lie on different roots/prefixes.
#[must_use]
pub(super) fn manifest_relative_slashed(base_dir: &Path, target_file: &Path) -> Option<String> {
    use std::path::Component;
    let base_comps: Vec<Component<'_>> = base_dir.components().collect();
    let target_comps: Vec<Component<'_>> = target_file.components().collect();
    if base_comps.first() != target_comps.first() {
        return None;
    }
    let common = base_comps
        .iter()
        .zip(target_comps.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if common == 0 {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for comp in base_comps.get(common..).unwrap_or(&[]) {
        if matches!(comp, Component::Normal(_)) {
            parts.push(String::from(".."));
        } else {
            return None;
        }
    }
    for comp in target_comps.get(common..).unwrap_or(&[]) {
        match comp {
            Component::Normal(seg) => parts.push(seg.to_str()?.to_owned()),
            _ => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(format!("/{}", parts.join("/")))
}

/// Resolves the canonical `CARGO_MANIFEST_DIR` when running inside an active Cargo `build.rs`
/// invocation targeting `out_dir`.
#[must_use]
pub(super) fn active_build_script_manifest_dir(out_dir: &Path) -> Option<std::path::PathBuf> {
    let env_out = std::env::var_os("OUT_DIR")?;
    if Path::new(&env_out) != out_dir {
        return None;
    }
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")?;
    match fs::canonicalize(&manifest) {
        Ok(canon) => Some(strip_win_verbatim(canon)),
        Err(err) => {
            tracing::debug!(
                path = %Path::new(&manifest).display(),
                error = %err,
                "skipping relative include_str! because CARGO_MANIFEST_DIR could not be canonicalized"
            );
            None
        }
    }
}

/// Builds encoded codegen include paths (using `MANIFEST_REL_PATH_PREFIX` inside Cargo `build.rs`).
#[must_use]
pub(super) fn build_codegen_paths(shaders: &[Shader], out_dir: &Path) -> Vec<String> {
    let manifest_dir = active_build_script_manifest_dir(out_dir);
    shaders
        .iter()
        .map(|shader| {
            if let Some(ref base) = manifest_dir
                && let Some(rel) = manifest_relative_slashed(base, Path::new(&shader.absolute))
            {
                format!("{}{rel}", crate::codegen::MANIFEST_REL_PATH_PREFIX)
            } else {
                shader.absolute.clone()
            }
        })
        .collect()
}

/// Splits discovered shaders into borrowed [`Kernel`] and [`Fragment`] slices in sorted order.
#[must_use]
pub(super) fn partition_codegen_units<'a>(
    shaders: &'a [Shader],
    codegen_paths: &'a [String],
) -> (Vec<Kernel<'a>>, Vec<Fragment<'a>>) {
    let mut kernels = Vec::new();
    let mut fragments = Vec::new();
    for (idx, shader) in shaders.iter().enumerate() {
        let path = codegen_paths
            .get(idx)
            .map_or(shader.absolute.as_str(), String::as_str);
        if shader.is_fragment {
            fragments.push(Fragment {
                name: &shader.name,
                path,
                source: &shader.source,
                header: Some(&shader.header),
            });
        } else {
            kernels.push(Kernel {
                name: &shader.name,
                unit: &shader.relative_with_ext,
                path,
                source: &shader.source,
                header: &shader.header,
            });
        }
    }
    (kernels, fragments)
}

/// Input bundle for [`validate_and_reflect_shaders`].
pub(super) struct ReflectBatchRequest<'a> {
    pub(super) shaders: &'a [Shader],
    pub(super) kernels: &'a [Kernel<'a>],
    pub(super) fragments: &'a [Fragment<'a>],
    pub(super) external_includes: &'a [(String, String)],
    pub(super) known: &'a KnownFragments,
    pub(super) module_name: &'a str,
    pub(super) out_dir: &'a Path,
    pub(super) mode: PrecompiledPointsMode,
}

/// Validates and reflects all uncached shaders (in parallel across up to 4 scoped threads)
/// and updates the per-shader content-hash incremental cache on success.
pub(super) fn validate_and_reflect_shaders(
    req: &ReflectBatchRequest<'_>,
) -> Result<(BTreeMap<String, KernelPointLayouts>, cache::CacheStats)> {
    let shaders = req.shaders;
    let kernels = req.kernels;
    let fragments = req.fragments;
    let external_includes = req.external_includes;
    let known = req.known;
    let module_name = req.module_name;
    let out_dir = req.out_dir;
    let mode = req.mode;
    let cache_keys =
        cache::compute_shader_cache_keys(shaders, external_includes, known.headers(), mode);
    let mut build_cache = cache::ShaderBuildCache::load(out_dir, module_name);

    let mut layouts_by_kernel: BTreeMap<String, KernelPointLayouts> = BTreeMap::new();
    let mut miss_indices: Vec<usize> = Vec::new();
    let mut stats = cache::CacheStats::default();

    for (idx, shader) in shaders.iter().enumerate() {
        let Some(&digest) = cache_keys.get(&shader.name) else {
            miss_indices.push(idx);
            continue;
        };
        if let Some(entry) = build_cache.get(&shader.name, digest) {
            if shader.is_fragment {
                stats.hits = stats.hits.saturating_add(1);
                continue;
            }
            if let Some(cached_layouts) = &entry.layouts {
                layouts_by_kernel.insert(shader.name.clone(), cached_layouts.clone());
                stats.hits = stats.hits.saturating_add(1);
                continue;
            }
        }
        miss_indices.push(idx);
    }
    stats.misses = miss_indices.len();

    if !miss_indices.is_empty() {
        let kernel_by_name: BTreeMap<&str, &Kernel<'_>> =
            kernels.iter().map(|kernel| (kernel.name, kernel)).collect();
        let miss_ctx = MissWorkerCtx {
            shaders,
            kernels,
            kernel_by_name: &kernel_by_name,
            fragments,
            external_includes,
            known,
            capture_precompiled: mode.captures_precompiled_sources(),
        };
        let outcomes = run_miss_workers(&miss_ctx, &miss_indices)?;

        let mut first_structural: Option<Error> = None;
        let mut first_fragment_matrix: Option<Error> = None;
        let mut first_kernel_reflect: Option<Error> = None;
        let mut computed: Vec<(usize, Option<KernelPointLayouts>)> =
            Vec::with_capacity(outcomes.len());

        for (idx, outcome) in outcomes {
            match outcome {
                Ok(maybe_layouts) => computed.push((idx, maybe_layouts)),
                Err(ShaderWorkError::Structural(err)) => {
                    if first_structural.is_none() {
                        first_structural = Some(err);
                    }
                }
                Err(ShaderWorkError::FragmentMatrix(err)) => {
                    if first_fragment_matrix.is_none() {
                        first_fragment_matrix = Some(err);
                    }
                }
                Err(ShaderWorkError::KernelReflect(err)) => {
                    if first_kernel_reflect.is_none() {
                        first_kernel_reflect = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_structural
            .or(first_fragment_matrix)
            .or(first_kernel_reflect)
        {
            return Err(err);
        }

        for (idx, maybe_layouts) in computed {
            let Some(shader) = shaders.get(idx) else {
                continue;
            };
            if let Some(&digest) = cache_keys.get(&shader.name) {
                build_cache.insert(cache::CachedShaderEntry {
                    name: shader.name.clone(),
                    digest,
                    layouts: maybe_layouts.clone(),
                });
            }
            if let Some(layouts) = maybe_layouts {
                layouts_by_kernel.insert(shader.name.clone(), layouts);
            }
        }

        let active_stems: BTreeSet<&str> = shaders.iter().map(|s| s.name.as_str()).collect();
        build_cache.retain_stems(&active_stems);
        if let Err(err) = build_cache.save(out_dir, module_name) {
            tracing::warn!(
                out_dir = %out_dir.display(),
                module = module_name,
                error = %err,
                "wgsl-tmpl: failed persisting incremental build cache",
            );
        }
    }

    Ok((layouts_by_kernel, stats))
}

#[derive(Clone, Copy)]
struct MissWorkerCtx<'a> {
    shaders: &'a [Shader],
    kernels: &'a [Kernel<'a>],
    kernel_by_name: &'a BTreeMap<&'a str, &'a Kernel<'a>>,
    fragments: &'a [Fragment<'a>],
    external_includes: &'a [(String, String)],
    known: &'a KnownFragments,
    capture_precompiled: bool,
}

/// Validates and reflects one uncached shader unit.
fn process_one_shader(
    shader: &Shader,
    ctx: MissWorkerCtx<'_>,
) -> core::result::Result<Option<KernelPointLayouts>, ShaderWorkError> {
    validate_parsed_source(
        &shader.relative_with_ext,
        &shader.source,
        &shader.header,
        ctx.known,
    )
    .map_err(ShaderWorkError::Structural)?;

    if shader.is_fragment {
        validate_shader_matrix_points(
            shader,
            ctx.shaders,
            ctx.external_includes,
            ctx.known.headers(),
        )
        .map_err(ShaderWorkError::FragmentMatrix)?;
        return Ok(None);
    }

    let Some(kernel) = ctx.kernel_by_name.get(shader.name.as_str()) else {
        return Err(ShaderWorkError::KernelReflect(io_error(
            Path::new(&shader.relative_with_ext),
            format!("missing kernel descriptor for `{}`", shader.name),
        )));
    };
    let layouts = reflect_kernel_points(
        kernel,
        ctx.kernels,
        ctx.fragments,
        ctx.external_includes,
        ctx.known.headers(),
        ctx.capture_precompiled,
    )
    .map_err(ShaderWorkError::KernelReflect)?;
    Ok(Some(layouts))
}

/// Executes validation and reflection for `miss_indices` across at most [`MAX_VALIDATION_THREADS`]
/// scoped threads, returning results sorted by shader index for deterministic error reporting.
fn run_miss_workers(
    ctx: &MissWorkerCtx<'_>,
    miss_indices: &[usize],
) -> Result<BTreeMap<usize, core::result::Result<Option<KernelPointLayouts>, ShaderWorkError>>> {
    let available = match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "wgsl-tmpl: could not query CPU parallelism; falling back to single-threaded validation",
            );
            1
        }
    };
    let worker_count = available
        .min(MAX_VALIDATION_THREADS)
        .min(miss_indices.len());

    if worker_count <= 1 {
        let mut results = BTreeMap::new();
        for &idx in miss_indices {
            if let Some(shader) = ctx.shaders.get(idx) {
                results.insert(idx, process_one_shader(shader, *ctx));
            }
        }
        return Ok(results);
    }

    let next_job = AtomicUsize::new(0);
    let mut results = BTreeMap::new();
    let mut join_error: Option<Error> = None;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let cursor = &next_job;
            let worker_ctx = *ctx;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let job = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(&shader_idx) = miss_indices.get(job) else {
                        break;
                    };
                    if let Some(shader) = worker_ctx.shaders.get(shader_idx) {
                        local.push((shader_idx, process_one_shader(shader, worker_ctx)));
                    }
                }
                local
            }));
        }

        for handle in handles {
            match handle.join() {
                Ok(local) => {
                    for (idx, outcome) in local {
                        results.insert(idx, outcome);
                    }
                }
                Err(panic_payload) => {
                    let detail = panic_payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| panic_payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("non-string panic payload");
                    tracing::error!(
                        detail,
                        "wgsl-tmpl: parallel shader validation worker thread panicked",
                    );
                    if join_error.is_none() {
                        join_error = Some(io_error(
                            Path::new(GENERATED_EXTENSION),
                            format!("parallel shader validation worker thread panicked: {detail}"),
                        ));
                    }
                }
            }
        }
    });

    if let Some(err) = join_error {
        return Err(err);
    }
    Ok(results)
}

/// Writes per-kernel `TestOnly` companion files under `out_dir/<module_name>_precompiled/`,
/// skipping unchanged files and removing stale files for deleted kernels.
pub(super) fn write_test_only_precompiled_files(
    out_dir: &Path,
    module_name: &str,
    kernels: &[Kernel<'_>],
    layouts_by_kernel: &BTreeMap<String, KernelPointLayouts>,
) -> Result<BTreeMap<String, String>> {
    crate::codegen::validate_module_ident(module_name)?;
    for kernel in kernels {
        crate::codegen::validate_module_ident(kernel.name)?;
    }
    let subdir = out_dir.join(format!("{module_name}{PRECOMPILED_DIR_SUFFIX}"));
    fs::create_dir_all(&subdir)
        .map_err(|e| io_error(&subdir, format!("cannot create precompiled directory: {e}")))?;
    let canon_subdir = strip_win_verbatim(
        fs::canonicalize(&subdir)
            .map_err(|e| io_error(&subdir, format!("cannot canonicalize precompiled dir: {e}")))?,
    );

    let mut active_files: BTreeSet<String> = BTreeSet::new();
    let mut paths_by_kernel = BTreeMap::new();
    for kernel in kernels {
        let file_name = format!("{}.{GENERATED_EXTENSION}", kernel.name);
        let dest = canon_subdir.join(&file_name);
        let precompiled_points = layouts_by_kernel
            .get(kernel.name)
            .map_or(&[][..], |l| l.precompiled_points.as_slice());
        let rendered = render_precompiled_points_expr(precompiled_points);
        write_if_changed(&dest, &rendered)?;
        active_files.insert(file_name);
        paths_by_kernel.insert(kernel.name.to_owned(), dest.display().to_string());
    }

    cleanup_stale_companion_files(&canon_subdir, &active_files);
    Ok(paths_by_kernel)
}

/// Removes the `out_dir/<module_name>_precompiled` companion directory when switching away
/// from [`PrecompiledPointsMode::TestOnly`].
///
/// Treats a missing directory (`io::ErrorKind::NotFound`) as a no-op and propagates all
/// real filesystem errors.
pub(super) fn remove_test_only_precompiled_dir(out_dir: &Path, module_name: &str) -> Result<()> {
    let subdir = out_dir.join(format!("{module_name}{PRECOMPILED_DIR_SUFFIX}"));
    match fs::remove_dir_all(&subdir) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(io_error(
            &subdir,
            format!("cannot remove stale precompiled directory: {err}"),
        )),
    }
}

/// Removes stale `.rs` files in `canon_subdir` whose kernels no longer exist.
fn cleanup_stale_companion_files(canon_subdir: &Path, active_files: &BTreeSet<String>) {
    match fs::read_dir(canon_subdir) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(dir_entry) => {
                        let path = dir_entry.path();
                        let keep = path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|name| active_files.contains(name));
                        if !keep
                            && path.is_file()
                            && let Err(err) = fs::remove_file(&path)
                        {
                            tracing::debug!(
                                path = %path.display(),
                                error = %err,
                                "wgsl-tmpl: failed removing stale precompiled companion file",
                            );
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            dir = %canon_subdir.display(),
                            error = %err,
                            "wgsl-tmpl: failed iterating precompiled companion directory",
                        );
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(
                dir = %canon_subdir.display(),
                error = %err,
                "wgsl-tmpl: failed reading precompiled companion directory for stale cleanup",
            );
        }
    }
}

/// Writes `contents` to `path` only when the file does not exist or differs from `contents`.
pub(super) fn write_if_changed(path: &Path, contents: &str) -> Result<()> {
    let unchanged = match fs::read_to_string(path) {
        Ok(existing) => existing == contents,
        Err(err) => {
            if err.kind() != io::ErrorKind::NotFound {
                tracing::debug!(
                    path = %path.display(),
                    error = %err,
                    "wgsl-tmpl: unreadable existing generated file; rewriting",
                );
            }
            false
        }
    };
    if !unchanged {
        fs::write(path, contents)
            .map_err(|e| io_error(path, format!("cannot write generated module: {e}")))?;
    }
    Ok(())
}
