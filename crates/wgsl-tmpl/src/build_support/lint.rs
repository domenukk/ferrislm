//! Exhaustive directory linter (`lint_shader_dir`) that collects all errors without stopping.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    path::Path,
};

use super::{
    FRAGMENT_MARKER, Shader, io_error, is_fragment_unit, relative_path_with_ext,
    validate_shader_matrix_points,
};
use crate::{
    error::{Error, ErrorKind, Result},
    header::{Header, SourceName, classify_source_name},
    validate::{KnownFragments, validate_parsed_source},
};

/// Summary of running [`lint_shader_dir`] across a shader tree.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct LintReport {
    /// Total number of shader sources inspected (including misnamed `.wgsl` files).
    pub checked: usize,
    /// Every error found across the shader tree, in discovery order.
    pub errors: Vec<Error>,
}

impl LintReport {
    /// Returns `true` when every inspected shader passed validation.
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Converts the report into a `Result`, returning the number of checked shaders or
    /// the first error encountered.
    ///
    /// # Errors
    ///
    /// Returns the first [`Error`] in [`Self::errors`] when validation failed.
    pub fn into_result(self) -> Result<usize> {
        let mut iter = self.errors.into_iter();
        if let Some(first) = iter.next() {
            Err(first)
        } else {
            Ok(self.checked)
        }
    }
}

/// Validates every shader in `dir` and collects all errors without stopping at the first.
///
/// Unlike [`super::embed_shader_dir`], which stops on the first failure for `cargo build`,
/// `lint_shader_dir` sweeps the entire directory tree, records any unreadable paths,
/// non-UTF-8 file names, misnamed `.wgsl` files, duplicate stems, header parse failures,
/// and structural validation errors into [`LintReport::errors`], and returns the complete report.
#[must_use]
pub fn lint_shader_dir(dir: impl AsRef<Path>) -> LintReport {
    let root = dir.as_ref();
    let mut report = LintReport::default();
    let mut discovered: Vec<(String, String, String)> = Vec::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut ancestors: std::collections::BTreeSet<std::path::PathBuf> =
        std::collections::BTreeSet::new();
    match fs::canonicalize(root) {
        Ok(canon) => {
            ancestors.insert(super::strip_win_verbatim(canon));
        }
        Err(err) => {
            tracing::debug!(path = %root.display(), error = %err, "lint root canonicalize deferred");
        }
    }

    collect_lint_entries(
        root,
        root,
        &mut discovered,
        &mut seen,
        &mut ancestors,
        &mut report,
    );
    discovered.sort_by(|left, right| {
        let left_frag = is_fragment_unit(&left.1) || left.2.contains(FRAGMENT_MARKER);
        let right_frag = is_fragment_unit(&right.1) || right.2.contains(FRAGMENT_MARKER);
        (!left_frag, &left.1).cmp(&(!right_frag, &right.1))
    });

    let mut known = KnownFragments::new();
    let mut parsed = Vec::with_capacity(discovered.len());
    let mut pending = discovered;
    while !pending.is_empty() {
        let mut deferred = Vec::new();
        let mut round_errors = Vec::new();
        let mut progressed = false;

        for (stem, unit, source) in pending {
            let is_fragment = is_fragment_unit(&unit);
            match Header::parse_with_known(&unit, &source, known.headers()) {
                Ok(header) => {
                    known.insert_with_source(&stem, header.clone(), &source);
                    parsed.push(Shader {
                        name: stem,
                        relative_with_ext: unit,
                        absolute: String::new(),
                        source,
                        header,
                        is_fragment,
                        is_external_include: false,
                    });
                    progressed = true;
                }
                Err(err) => {
                    deferred.push((stem, unit, source));
                    round_errors.push(err);
                }
            }
        }

        if !progressed {
            report.errors.extend(round_errors);
            break;
        }
        pending = deferred;
    }
    parsed.sort_by(|left, right| left.relative_with_ext.cmp(&right.relative_with_ext));

    for shader in &parsed {
        match validate_parsed_source(
            &shader.relative_with_ext,
            &shader.source,
            &shader.header,
            &known,
        ) {
            Ok(()) => {
                let has_decls = !shader.header.types.is_empty() || !shader.header.params.is_empty();
                if !shader.is_fragment && has_decls && shader.header.test_matrix.is_empty() {
                    report.errors.push(Error::new(
                        &shader.relative_with_ext,
                        shader.header.end_line,
                        ErrorKind::MissingTestMatrix {
                            stem: shader.name.clone(),
                        },
                    ));
                } else if let Err(err) =
                    validate_shader_matrix_points(shader, &parsed, &[], known.headers())
                {
                    report.errors.push(err);
                }
            }
            Err(err) => report.errors.push(err),
        }
    }

    report
}

/// Recursive directory walker for [`lint_shader_dir`].
fn collect_lint_entries(
    root: &Path,
    current: &Path,
    discovered: &mut Vec<(String, String, String)>,
    seen: &mut BTreeMap<String, String>,
    ancestors: &mut std::collections::BTreeSet<std::path::PathBuf>,
    report: &mut LintReport,
) {
    let entries = match fs::read_dir(current) {
        Ok(entries) => entries,
        Err(err) => {
            report
                .errors
                .push(io_error(current, format!("cannot read directory: {err}")));
            return;
        }
    };

    let mut paths = Vec::new();
    for entry in entries {
        match entry {
            Ok(entry) => paths.push(entry.path()),
            Err(err) => report.errors.push(io_error(
                current,
                format!("cannot read directory entry: {err}"),
            )),
        }
    }
    paths.sort();

    for path in paths {
        if path.is_dir() {
            match fs::canonicalize(&path) {
                Ok(raw_canon) => {
                    let canon = super::strip_win_verbatim(raw_canon);
                    if !ancestors.insert(canon.clone()) {
                        report
                            .errors
                            .push(io_error(&path, "directory symlink cycle detected"));
                        continue;
                    }
                    collect_lint_entries(root, &path, discovered, seen, ancestors, report);
                    ancestors.remove(&canon);
                }
                Err(err) => {
                    report
                        .errors
                        .push(io_error(&path, format!("cannot open directory: {err}")));
                }
            }
            continue;
        }
        let Some(raw_name) = path.file_name() else {
            continue;
        };
        let Some(file_name) = raw_name.to_str() else {
            report
                .errors
                .push(io_error(&path, "file name is not valid UTF-8"));
            continue;
        };
        let relative = match relative_path_with_ext(root, &path) {
            Ok(rel) => rel,
            Err(err) => {
                report.errors.push(err);
                continue;
            }
        };
        let stem = match classify_source_name(file_name) {
            SourceName::Template(stem) => stem.to_owned(),
            SourceName::NotATemplate => {
                report.checked = report.checked.saturating_add(1);
                report
                    .errors
                    .push(Error::new(relative, 1, ErrorKind::NotATemplate));
                continue;
            }
            SourceName::Ignored => continue,
        };

        report.checked = report.checked.saturating_add(1);
        match seen.entry(stem.clone()) {
            Entry::Occupied(previous) => {
                report.errors.push(Error::new(
                    relative.clone(),
                    0,
                    ErrorKind::DuplicateStem {
                        stem,
                        first: previous.get().clone(),
                        second: relative,
                    },
                ));
                continue;
            }
            Entry::Vacant(slot) => {
                slot.insert(relative.clone());
            }
        }

        match fs::read_to_string(&path) {
            Ok(source) => discovered.push((stem, relative, source)),
            Err(err) => report
                .errors
                .push(io_error(&path, format!("cannot read: {err}"))),
        }
    }
}
