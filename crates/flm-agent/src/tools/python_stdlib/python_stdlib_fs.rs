#![forbid(unsafe_code)]
//! Filesystem path, directory walking, and globbing helpers for `monty` Python standard library shims.

use std::path::Path;

use monty_types::{ExcType, MontyException, MontyObject};

/// Virtual root directory exposed to the Python sandbox.
pub const VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";
/// Virtual root directory slash prefix.
pub const VIRTUAL_WORKSPACE_PREFIX: &str = "/workspace/";
/// Canonical path separator character for virtual paths.
pub const PATH_SEPARATOR_CHAR: char = '/';
/// Canonical path separator string for virtual paths.
pub const PATH_SEPARATOR_STR: &str = "/";
/// Windows native path separator character.
pub const WINDOWS_PATH_SEPARATOR_CHAR: char = '\\';
/// String representation of current directory.
pub const CURRENT_DIR_STR: &str = ".";
/// Relative prefix representing current directory with trailing slash.
pub const CURRENT_DIR_SLASH_PREFIX: &str = "./";
/// Wildcard matching recursive directories `**`.
pub const RECURSIVE_GLOB_DOUBLESTAR: &str = "**";
/// Wildcard matching recursive directory prefix `**/`.
pub const RECURSIVE_GLOB_PREFIX: &str = "**/";
/// Star wildcard character `*`.
pub const WILDCARD_STAR_CHAR: char = '*';
/// Question mark wildcard character `?`.
pub const WILDCARD_QUESTION_CHAR: char = '?';

/// Normalizes a virtual relative or absolute path into the `/workspace/...` virtual root space.
#[must_use]
pub fn normalize_virtual_path(p: &str) -> String {
    super::pure_helpers::resolve_virtual_abspath(p, VIRTUAL_WORKSPACE_ROOT)
}

/// Recursively collects `os.walk` tuples `(dirpath, dirnames, filenames)` up to `max_entries`.
///
/// # Errors
/// Returns [`MontyException`] if directory traversal fails.
pub fn collect_walk_tuples(
    abs_dir: &Path,
    display_dir: &str,
    out: &mut Vec<MontyObject>,
    visited_entries: &mut usize,
    max_entries: usize,
) -> Result<(), MontyException> {
    let read_dir = std::fs::read_dir(abs_dir).map_err(|io_err| {
        tracing::warn!(dir = %abs_dir.display(), error = %io_err, "os.walk failed reading directory");
        MontyException::new(
            ExcType::OSError,
            Some(format!(
                "os.walk failed reading directory '{}': {io_err}",
                abs_dir.display()
            )),
        )
    })?;

    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    for entry_res in read_dir {
        *visited_entries = visited_entries.saturating_add(1);
        if *visited_entries > max_entries {
            return Err(MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "os.walk exceeded maximum traversal budget of {max_entries} entries"
                )),
            ));
        }
        let entry = entry_res.map_err(|io_err| {
            tracing::warn!(dir = %abs_dir.display(), error = %io_err, "os.walk failed reading directory entry");
            MontyException::new(
                ExcType::OSError,
                Some(format!(
                    "os.walk failed reading entry in '{}': {io_err}",
                    abs_dir.display()
                )),
            )
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let entry_path = entry.path();
        let ft = entry.file_type().map_err(|io_err| {
            tracing::warn!(path = %entry_path.display(), error = %io_err, "os.walk failed inspecting file_type");
            MontyException::new(
                ExcType::OSError,
                Some(format!(
                    "os.walk failed inspecting file type for '{}': {io_err}",
                    entry_path.display()
                )),
            )
        })?;
        if ft.is_dir() {
            subdirs.push((name, entry_path));
        } else if ft.is_file() {
            files.push(name);
        }
    }
    subdirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort();
    let dir_objs = subdirs.iter().map(|(n, _)| MontyObject::string(n.clone()));
    let file_objs = files.into_iter().map(MontyObject::string);
    out.push(MontyObject::tuple([
        MontyObject::string(display_dir),
        MontyObject::list(dir_objs),
        MontyObject::list(file_objs),
    ]));
    for (sub_name, sub_abs) in subdirs {
        let next_display = if display_dir == CURRENT_DIR_STR {
            sub_name
        } else {
            format!(
                "{}{PATH_SEPARATOR_STR}{sub_name}",
                display_dir.trim_end_matches(PATH_SEPARATOR_CHAR)
            )
        };
        collect_walk_tuples(&sub_abs, &next_display, out, visited_entries, max_entries)?;
    }
    Ok(())
}

/// Recursively collects relative matching paths for `glob.glob` up to `max_entries`.
///
/// # Errors
/// Returns [`MontyException`] if directory traversal fails.
pub fn collect_glob_matches(
    root: &Path,
    dir: &Path,
    pattern: &str,
    out: &mut Vec<String>,
    visited_entries: &mut usize,
    max_entries: usize,
) -> Result<(), MontyException> {
    let read_dir = std::fs::read_dir(dir).map_err(|io_err| {
        tracing::warn!(dir = %dir.display(), error = %io_err, "glob.glob failed reading directory");
        MontyException::new(
            ExcType::OSError,
            Some(format!(
                "glob.glob failed reading directory '{}': {io_err}",
                dir.display()
            )),
        )
    })?;
    let clean_pat = pattern.trim_start_matches(CURRENT_DIR_SLASH_PREFIX);
    let is_recursive = clean_pat.contains(RECURSIVE_GLOB_DOUBLESTAR);
    for entry_res in read_dir {
        *visited_entries = visited_entries.saturating_add(1);
        if *visited_entries > max_entries {
            return Err(MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "glob.glob exceeded maximum traversal budget of {max_entries} entries"
                )),
            ));
        }
        let entry = entry_res.map_err(|io_err| {
            tracing::warn!(dir = %dir.display(), error = %io_err, "glob.glob failed reading directory entry");
            MontyException::new(
                ExcType::OSError,
                Some(format!(
                    "glob.glob failed reading entry in '{}': {io_err}",
                    dir.display()
                )),
            )
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let rel_path = path.strip_prefix(root).map_err(|strip_err| {
            tracing::warn!(
                path = %path.display(),
                root = %root.display(),
                error = %strip_err,
                "glob.glob entry path is outside workspace root"
            );
            MontyException::new(
                ExcType::OSError,
                Some(format!(
                    "glob.glob entry '{}' is outside workspace root '{}': {strip_err}",
                    path.display(),
                    root.display()
                )),
            )
        })?;
        let rel = rel_path
            .to_string_lossy()
            .replace(WINDOWS_PATH_SEPARATOR_CHAR, PATH_SEPARATOR_STR);
        let ft = entry.file_type().map_err(|io_err| {
            tracing::warn!(path = %path.display(), error = %io_err, "glob.glob failed inspecting file_type");
            MontyException::new(
                ExcType::OSError,
                Some(format!(
                    "glob.glob failed inspecting file type for '{}': {io_err}",
                    path.display()
                )),
            )
        })?;
        if glob_pattern_matches(clean_pat, &rel, &name) {
            out.push(rel);
        }
        if ft.is_dir() && (is_recursive || clean_pat.contains(PATH_SEPARATOR_CHAR)) {
            collect_glob_matches(root, &path, pattern, out, visited_entries, max_entries)?;
        }
    }
    Ok(())
}

/// Matches a glob wildcard pattern against a relative path and file name.
#[must_use]
pub fn glob_pattern_matches(pattern: &str, rel_path: &str, file_name: &str) -> bool {
    if let Some(suffix) = pattern.strip_prefix(RECURSIVE_GLOB_PREFIX) {
        return wildcard_match(suffix, file_name) || wildcard_match(suffix, rel_path);
    }
    wildcard_match(pattern, rel_path)
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pat_idx, mut text_idx) = (0usize, 0usize);
    let mut star_pat_idx: Option<usize> = None;
    let mut star_text_idx = 0usize;

    while let Some(&tc) = t.get(text_idx) {
        if let Some(&pc) = p.get(pat_idx)
            && (pc == WILDCARD_QUESTION_CHAR || pc == tc)
        {
            pat_idx += 1;
            text_idx += 1;
        } else if p.get(pat_idx) == Some(&WILDCARD_STAR_CHAR) {
            star_pat_idx = Some(pat_idx);
            star_text_idx = text_idx;
            pat_idx += 1;
        } else if let Some(sp) = star_pat_idx {
            pat_idx = sp + 1;
            star_text_idx += 1;
            text_idx = star_text_idx;
        } else {
            return false;
        }
    }
    while p.get(pat_idx) == Some(&WILDCARD_STAR_CHAR) {
        pat_idx += 1;
    }
    pat_idx == p.len()
}
