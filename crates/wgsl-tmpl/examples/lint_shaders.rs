//! Validates every shader in one or more directories and reports *all* problems.
//!
//! [`wgsl_tmpl::build_support::embed_shader_dir`] runs the same checks from a build
//! script, but a build script can only surface one error before Cargo gives up. When a
//! whole shader tree needs fixing, that turns a single pass into one rebuild per defect.
//!
//! ```text
//! cargo run -p wgsl-tmpl --example lint_shaders -- [--dump-expanded <out_dir>] <shader-dir>...
//! ```

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use wgsl_tmpl::{
    Header, SourceLanguage, SourceName, TargetDialect, Template, build_support::lint_shader_dir,
    classify_source_name, source_language,
};

/// Exit code reported when at least one shader failed validation.
const EXIT_FAILED: u8 = 1;

const USAGE: &str = "usage: lint_shaders [--dump-expanded <out_dir>] <shader-dir>...";

fn main() -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    run(&mut stdout.lock(), &mut stderr.lock())
        .unwrap_or_else(|_unreportable| ExitCode::from(EXIT_FAILED))
}

/// Validates every shader below each directory named on the command line, optionally dumping
/// every expanded `test-matrix:` specialization point for downstream validators (`tint`,
/// `spirv-val`, `xcrun metal`).
fn run(out: &mut dyn Write, err: &mut dyn Write) -> io::Result<ExitCode> {
    let mut dump_dir: Option<PathBuf> = None;
    let mut directories: Vec<PathBuf> = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--dump-expanded" {
            let Some(dest) = args.next() else {
                writeln!(err, "{USAGE}")?;
                return Ok(ExitCode::from(EXIT_FAILED));
            };
            dump_dir = Some(PathBuf::from(dest));
        } else {
            directories.push(PathBuf::from(arg));
        }
    }
    if directories.is_empty() {
        writeln!(err, "{USAGE}")?;
        return Ok(ExitCode::from(EXIT_FAILED));
    }

    let mut failures = 0_usize;
    let mut checked = 0_usize;
    let mut dumped_points = 0_usize;

    for directory in &directories {
        let report = lint_shader_dir(directory);
        checked = checked.saturating_add(report.checked);
        for error in &report.errors {
            writeln!(err, "{}/{error}", directory.display())?;
            failures = failures.saturating_add(1);
        }
        if let Some(ref dest) = dump_dir {
            match dump_directory_points(directory, dest, err) {
                Ok((pts, extra_failures)) => {
                    dumped_points = dumped_points.saturating_add(pts);
                    failures = failures.saturating_add(extra_failures);
                }
                Err(io_err) => {
                    writeln!(err, "{}: dump failed: {io_err}", directory.display())?;
                    failures = failures.saturating_add(1);
                }
            }
        }
    }

    if dump_dir.is_some() {
        writeln!(
            out,
            "checked {checked} shader(s), dumped {dumped_points} expanded point(s), {failures} failed"
        )?;
    } else {
        writeln!(out, "checked {checked} shader(s), {failures} failed")?;
    }
    if failures == 0 {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(EXIT_FAILED))
    }
}

/// Discovers every template below `dir`, verifies every parameterized top-level kernel declares
/// `test-matrix:`, and dumps expanded specialization points into `out_dir`.
fn dump_directory_points(
    dir: &Path,
    out_dir: &Path,
    err: &mut dyn Write,
) -> io::Result<(usize, usize)> {
    fs::create_dir_all(out_dir)?;
    let mut files: Vec<(String, String, PathBuf, bool)> = Vec::new();
    collect_files(dir, dir, &mut files)?;
    files.sort_by(|a, b| a.1.cmp(&b.1));

    let mut headers: BTreeMap<String, Header> = BTreeMap::new();
    let mut raw_sources: BTreeMap<String, String> = BTreeMap::new();
    for (stem, _rel, path, _is_frag) in &files {
        let src = fs::read_to_string(path)?;
        raw_sources.insert(stem.clone(), src);
    }

    // Fixed-point header parse for cross-template type domain refs.
    let mut pending: Vec<&(String, String, PathBuf, bool)> = files.iter().collect();
    while !pending.is_empty() {
        let mut next = Vec::new();
        let mut progressed = false;
        for entry in pending {
            let Some(src) = raw_sources.get(&entry.0) else {
                continue;
            };
            match Header::parse_with_known(&entry.1, src, &headers) {
                Ok(h) => {
                    headers.insert(entry.0.clone(), h);
                    progressed = true;
                }
                Err(_e) => next.push(entry),
            }
        }
        if !progressed {
            break;
        }
        pending = next;
    }

    let mut dumped = 0_usize;
    let mut failures = 0_usize;
    for (stem, rel, _path, is_frag) in &files {
        if *is_frag {
            continue;
        }
        let Some(header) = headers.get(stem) else {
            continue;
        };
        let Some(src) = raw_sources.get(stem) else {
            continue;
        };
        let has_decls = !header.types.is_empty() || !header.params.is_empty();
        if has_decls && header.test_matrix.is_empty() {
            writeln!(
                err,
                "{}/{rel}: parameterized top-level kernel `{stem}` omits `test-matrix:` coverage",
                dir.display()
            )?;
            failures = failures.saturating_add(1);
            continue;
        }
        let default_pt = wgsl_tmpl::header::TestPoint::default();
        let points: &[wgsl_tmpl::header::TestPoint] = if header.test_matrix.is_empty() {
            core::slice::from_ref(&default_pt)
        } else {
            &header.test_matrix
        };
        let lang = source_language(rel).unwrap_or(SourceLanguage::Wgsl);

        for (idx, pt) in points.iter().enumerate() {
            let mut tmpl = Template::new(src.clone());
            for (inc_stem, inc_src) in &raw_sources {
                if inc_stem != stem {
                    tmpl = tmpl.include(inc_stem.clone(), inc_src.clone());
                }
            }
            tmpl = tmpl.bind_test_point(pt);
            match lang {
                SourceLanguage::Wgsl => {
                    match tmpl.expand_for(TargetDialect::WebGpu) {
                        Ok(expanded) => {
                            let dest = out_dir.join(format!("{stem}_p{idx}.webgpu.wgsl"));
                            fs::write(&dest, expanded.as_str())?;
                            dumped = dumped.saturating_add(1);
                        }
                        Err(e) => {
                            writeln!(err, "{}/{rel} point {idx} (WebGpu): {e}", dir.display())?;
                            failures = failures.saturating_add(1);
                        }
                    }
                    match tmpl.expand_for(TargetDialect::Vulkan) {
                        Ok(expanded) => {
                            let dest = out_dir.join(format!("{stem}_p{idx}.vulkan.wgsl"));
                            fs::write(&dest, expanded.as_str())?;
                        }
                        Err(e) => {
                            writeln!(err, "{}/{rel} point {idx} (Vulkan): {e}", dir.display())?;
                            failures = failures.saturating_add(1);
                        }
                    }
                }
                SourceLanguage::Wesl => match tmpl.expand_for(TargetDialect::Wesl) {
                    Ok(expanded) => {
                        let dest = out_dir.join(format!("{stem}_p{idx}.wesl"));
                        fs::write(&dest, expanded.as_str())?;
                        dumped = dumped.saturating_add(1);
                    }
                    Err(e) => {
                        writeln!(err, "{}/{rel} point {idx} (Wesl): {e}", dir.display())?;
                        failures = failures.saturating_add(1);
                    }
                },
                SourceLanguage::Msl => match tmpl.expand_for(TargetDialect::Msl) {
                    Ok(expanded) => {
                        let dest = out_dir.join(format!("{stem}_p{idx}.metal"));
                        fs::write(&dest, expanded.as_str())?;
                        dumped = dumped.saturating_add(1);
                    }
                    Err(e) => {
                        writeln!(err, "{}/{rel} point {idx} (Msl): {e}", dir.display())?;
                        failures = failures.saturating_add(1);
                    }
                },
                SourceLanguage::Glsl => match tmpl.expand_for(TargetDialect::Glsl) {
                    Ok(expanded) => {
                        let dest = out_dir.join(format!("{stem}_p{idx}.comp"));
                        fs::write(&dest, expanded.as_str())?;
                        dumped = dumped.saturating_add(1);
                    }
                    Err(e) => {
                        writeln!(err, "{}/{rel} point {idx} (Glsl): {e}", dir.display())?;
                        failures = failures.saturating_add(1);
                    }
                },
            }
        }
    }
    Ok((dumped, failures))
}

fn collect_files(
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
            collect_files(root, &path, out)?;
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
