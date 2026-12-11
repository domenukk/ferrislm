//! Filesystem, archive, stream counting/sorting, and virtual network applets for `flm-box`.

use serde::{Deserialize, Serialize};

use crate::{
    applets::{VIRTUAL_TAR_MAGIC, execute_applet, read_input_or_files},
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, PATH_SEP_CHAR, VfsNodeKind},
};

/// Serialized virtual tar archive entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TarArchiveEntry {
    /// Entry relative path inside the archive.
    pub path: String,
    /// Raw file byte payload.
    pub data: Vec<u8>,
}

/// Parses an unsigned base-10 integer from `raw`, returning `None` if empty or non-digit.
#[must_use]
pub fn parse_decimal_usize(raw: &str) -> Option<usize> {
    if raw.is_empty() {
        return None;
    }
    raw.chars().try_fold(0usize, |acc, ch| {
        ch.to_digit(10)
            .map(|digit| acc.saturating_mul(10).saturating_add(digit as usize))
    })
}

/// Forbidden `find` flags that execute arbitrary commands or delete files.
pub const FORBIDDEN_FIND_FLAGS: &[&str] = &[
    "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fls", "-fprintf",
];

/// Executes the `find` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if a forbidden flag (`-exec`, `-delete`) is supplied or directory traversal fails.
pub fn applet_find(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut start_dir = ".".to_owned();
    let mut name_glob: Option<String> = None;
    let mut filter_kind: Option<VfsNodeKind> = None;
    let mut max_depth: Option<usize> = None;
    let mut follow_symlinks = false;
    let mut idx = 0usize;

    for arg in args {
        if FORBIDDEN_FIND_FLAGS.contains(&arg.as_str()) {
            return Err(BoxError::SafetyPolicyViolation {
                command: format!("find {}", args.join(" ")),
                reason: format!(
                    "find flag '{arg}' is forbidden by safety policy (code execution / deletion via find is blocked)"
                ),
            });
        }
    }

    while let Some(arg) = args.get(idx) {
        if arg == "-L" || arg == "-follow" {
            follow_symlinks = true;
        } else if arg == "-name" || arg == "-iname" {
            if let Some(pat) = args.get(idx + 1) {
                name_glob = Some(pat.clone());
                idx += 2;
                continue;
            }
        } else if arg == "-type" {
            if let Some(t) = args.get(idx + 1) {
                filter_kind = match t.as_str() {
                    "f" => Some(VfsNodeKind::File),
                    "d" => Some(VfsNodeKind::Directory),
                    _ => None,
                };
                idx += 2;
                continue;
            }
        } else if arg == "-maxdepth" {
            if let Some(d_str) = args.get(idx + 1) {
                max_depth = parse_decimal_usize(d_str);
                idx += 2;
                continue;
            }
        } else if !arg.starts_with('-') && start_dir == "." {
            start_dir.clone_from(arg);
        }
        idx += 1;
    }

    let root_canon = env.resolve_path(&start_dir)?;
    let mut budget = crate::applets_rg::WalkBudget::from_env(env, follow_symlinks, true);
    let mut matches = Vec::new();
    walk_find_recursive(
        vfs,
        &root_canon,
        (0, max_depth),
        name_glob.as_deref(),
        filter_kind,
        &mut budget,
        &mut matches,
    )?;

    if let Some(reason) = budget.stopped_reason {
        matches.push(reason);
    }

    let stdout = if matches.is_empty() {
        String::new()
    } else {
        format!("{}\n", matches.join("\n"))
    };
    let (capped, _, _) = crate::applets_rg::elide_middle_output(&stdout, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

fn walk_find_recursive(
    vfs: &dyn BoxVfs,
    current_path: &str,
    (depth, max_depth): (usize, Option<usize>),
    name_glob: Option<&str>,
    filter_kind: Option<VfsNodeKind>,
    budget: &mut crate::applets_rg::WalkBudget,
    out: &mut Vec<String>,
) -> Result<(), BoxError> {
    if !budget.tick_entry() {
        return Ok(());
    }
    let meta = vfs.metadata(current_path)?;
    let basename = current_path
        .rsplit(PATH_SEP_CHAR)
        .next()
        .unwrap_or(current_path);
    let kind_ok = filter_kind.is_none_or(|k| k == meta.kind);
    let name_ok = name_glob.is_none_or(|pat| glob_matches(pat, basename));
    if kind_ok && name_ok {
        out.push(current_path.to_owned());
    }

    if meta.kind == VfsNodeKind::Directory && max_depth.is_none_or(|max_d| depth < max_d) {
        if depth > 0 && budget.should_skip_dir(vfs, current_path, basename) {
            return Ok(());
        }
        let entries = vfs.list_dir(current_path)?;
        for entry in entries {
            if budget.is_exhausted() {
                break;
            }
            walk_find_recursive(
                vfs,
                &entry.path,
                (depth + 1, max_depth),
                name_glob,
                filter_kind,
                budget,
                out,
            )?;
        }
    }
    Ok(())
}

/// Public glob pattern matcher supporting `*`, `*suffix`, `prefix*`, `*mid*`, and `**/*.ext`.
#[must_use]
pub fn glob_matches_public(pattern: &str, text: &str) -> bool {
    let clean_pat = pattern.strip_prefix("**/").unwrap_or(pattern);
    glob_matches(clean_pat, text)
}

fn glob_matches(pattern: &str, text: &str) -> bool {
    if pattern == "*" || pattern == "**" {
        return true;
    }
    if let Some(suffix) = pattern.strip_prefix('*') {
        if let Some(mid) = suffix.strip_suffix('*') {
            return text.contains(mid);
        }
        return text.ends_with(suffix);
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return text.starts_with(prefix);
    }
    pattern == text
}

/// Executes the `wc` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if reading input files fails.
pub fn applet_wc(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut count_lines = false;
    let mut count_words = false;
    let mut count_bytes = false;
    let mut files = Vec::new();

    for arg in args {
        if arg.starts_with('-') && arg.len() > 1 {
            for ch in arg.chars().skip(1) {
                match ch {
                    'l' => count_lines = true,
                    'w' => count_words = true,
                    'c' => count_bytes = true,
                    _ => {}
                }
            }
        } else {
            files.push(arg.clone());
        }
    }

    let input = read_input_or_files(&files, vfs, env)?;
    let lines_n = input.lines().count();
    let words_n = input.split_whitespace().count();
    let bytes_n = input.len();

    let mut metrics = Vec::new();
    if !count_lines && !count_words && !count_bytes {
        metrics.push(lines_n.to_string());
        metrics.push(words_n.to_string());
        metrics.push(bytes_n.to_string());
    } else {
        if count_lines {
            metrics.push(lines_n.to_string());
        }
        if count_words {
            metrics.push(words_n.to_string());
        }
        if count_bytes {
            metrics.push(bytes_n.to_string());
        }
    }

    Ok(CommandOutput::success(format!("{}\n", metrics.join(" "))))
}

pub(crate) fn apply_single_hunk(
    path: &str,
    hunk_index: usize,
    original: &str,
    hunk_lines: &[&str],
) -> Result<String, BoxError> {
    let mut expected_block = Vec::new();
    let mut replacement_block = Vec::new();

    for &hline in hunk_lines {
        if let Some(ctx) = hline.strip_prefix(' ') {
            expected_block.push(ctx);
            replacement_block.push(ctx);
        } else if let Some(removed) = hline.strip_prefix('-') {
            expected_block.push(removed);
        } else if let Some(added) = hline.strip_prefix('+') {
            replacement_block.push(added);
        }
    }

    let orig_lines: Vec<&str> = original.lines().collect();
    if expected_block.is_empty() {
        let mut out = orig_lines;
        out.extend(replacement_block);
        return Ok(format!("{}\n", out.join("\n")));
    }

    let mut match_pos = None;
    for start in 0..=orig_lines.len() {
        if start + expected_block.len() > orig_lines.len() {
            break;
        }
        let window_matches = expected_block
            .iter()
            .enumerate()
            .all(|(offset, expected)| orig_lines.get(start + offset) == Some(expected));
        if window_matches {
            match_pos = Some(start);
            break;
        }
    }

    let pos = match_pos.ok_or_else(|| BoxError::PatchRejected {
        path: path.to_owned(),
        hunk_index,
        reason: "context or removed lines did not match target file".to_owned(),
    })?;

    let mut result_lines = Vec::new();
    result_lines.extend(orig_lines.iter().take(pos).copied());
    result_lines.extend(replacement_block);
    result_lines.extend(orig_lines.iter().skip(pos + expected_block.len()).copied());

    Ok(format!("{}\n", result_lines.join("\n")))
}

pub(crate) fn applet_head_or_tail(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    is_head: bool,
) -> Result<CommandOutput, BoxError> {
    let mut count = crate::applets::DEFAULT_HEAD_TAIL_LINES;
    let mut files = Vec::new();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-n" {
            if let Some(val_str) = args.get(idx + 1) {
                count = val_str.parse::<usize>().unwrap_or_else(|err| {
                    tracing::debug!("flm-box head/tail: invalid -n count '{val_str}': {err}");
                    crate::applets::DEFAULT_HEAD_TAIL_LINES
                });
                idx += 2;
                continue;
            }
        } else if let Some(num_str) = arg.strip_prefix("-n").or_else(|| arg.strip_prefix('-'))
            && !num_str.is_empty()
            && num_str.bytes().all(|b| b.is_ascii_digit())
            && let Ok(parsed) = num_str.parse::<usize>()
        {
            count = parsed;
            idx += 1;
            continue;
        }
        if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        idx += 1;
    }

    let input = read_input_or_files(&files, vfs, env)?;
    let all_lines: Vec<&str> = input.lines().collect();
    let selected: Vec<&str> = if is_head {
        all_lines.into_iter().take(count).collect()
    } else {
        let skip_n = all_lines.len().saturating_sub(count);
        all_lines.into_iter().skip(skip_n).collect()
    };

    let stdout = if selected.is_empty() {
        String::new()
    } else {
        format!("{}\n", selected.join("\n"))
    };
    Ok(CommandOutput::success(stdout))
}

/// Executes the `sort` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if reading input files fails.
pub fn applet_sort(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut reverse = false;
    let mut unique = false;
    let mut numeric = false;
    let mut files = Vec::new();

    for arg in args {
        if arg.starts_with('-') && arg.len() > 1 {
            for ch in arg.chars().skip(1) {
                match ch {
                    'r' => reverse = true,
                    'u' => unique = true,
                    'n' => numeric = true,
                    _ => {}
                }
            }
        } else {
            files.push(arg.clone());
        }
    }

    let input = read_input_or_files(&files, vfs, env)?;
    let mut lines: Vec<&str> = input.lines().collect();
    lines.sort_by(|a, b| {
        let ord = if numeric {
            let na = a.trim().parse::<i64>().unwrap_or_else(|err| {
                tracing::debug!("flm-box sort -n: non-integer key '{}': {err}", a.trim());
                0
            });
            let nb = b.trim().parse::<i64>().unwrap_or_else(|err| {
                tracing::debug!("flm-box sort -n: non-integer key '{}': {err}", b.trim());
                0
            });
            na.cmp(&nb).then_with(|| a.cmp(b))
        } else {
            a.cmp(b)
        };
        if reverse { ord.reverse() } else { ord }
    });
    if unique {
        lines.dedup();
    }
    let stdout = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    Ok(CommandOutput::success(stdout))
}

/// Executes the `uniq` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if reading input files fails.
pub fn applet_uniq(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let show_count = args.iter().any(|a| a == "-c");
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let input = read_input_or_files(&files, vfs, env)?;
    let mut out = Vec::new();
    let mut current: Option<(&str, usize)> = None;

    for line in input.lines() {
        if let Some((prev_line, count)) = current {
            if prev_line == line {
                current = Some((prev_line, count + 1));
            } else {
                out.push(format_uniq_entry(prev_line, count, show_count));
                current = Some((line, 1));
            }
        } else {
            current = Some((line, 1));
        }
    }
    if let Some((last_line, count)) = current {
        out.push(format_uniq_entry(last_line, count, show_count));
    }
    let stdout = if out.is_empty() {
        String::new()
    } else {
        format!("{}\n", out.join("\n"))
    };
    Ok(CommandOutput::success(stdout))
}

fn format_uniq_entry(line: &str, count: usize, show_count: bool) -> String {
    if show_count {
        format!("{count} {line}")
    } else {
        line.to_owned()
    }
}

/// Executes the `ls` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if reading directory entries fails.
pub fn applet_ls(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let show_all = args.iter().any(|a| a.starts_with('-') && a.contains('a'));
    let target = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map_or(".", String::as_str);
    let resolved = env.resolve_path(target)?;
    let entries = vfs.list_dir(&resolved)?;
    let mut names = Vec::new();
    for entry in entries {
        if !show_all && entry.name.starts_with('.') {
            continue;
        }
        names.push(entry.name);
    }
    let stdout = if names.is_empty() {
        String::new()
    } else {
        format!("{}\n", names.join("\n"))
    };
    Ok(CommandOutput::success(stdout))
}

/// Executes the `cp` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if source/destination arguments are missing or copy fails.
pub fn applet_cp(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let src = positional
        .first()
        .ok_or_else(|| BoxError::InvalidArgument {
            applet: "cp".to_owned(),
            detail: "missing source operand".to_owned(),
        })?;
    let dst = positional.get(1).ok_or_else(|| BoxError::InvalidArgument {
        applet: "cp".to_owned(),
        detail: "missing destination operand".to_owned(),
    })?;
    let src_path = env.resolve_path(src)?;
    let dst_path = env.resolve_path(dst)?;
    let _bytes = vfs.copy_file(&src_path, &dst_path)?;
    Ok(CommandOutput::success(String::new()))
}

/// Executes the `mv` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if source/destination arguments are missing or rename fails.
pub fn applet_mv(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let src = positional
        .first()
        .ok_or_else(|| BoxError::InvalidArgument {
            applet: "mv".to_owned(),
            detail: "missing source operand".to_owned(),
        })?;
    let dst = positional.get(1).ok_or_else(|| BoxError::InvalidArgument {
        applet: "mv".to_owned(),
        detail: "missing destination operand".to_owned(),
    })?;
    let src_path = env.resolve_path(src)?;
    let dst_path = env.resolve_path(dst)?;
    vfs.rename_path(&src_path, &dst_path)?;
    Ok(CommandOutput::success(String::new()))
}

/// Executes the `rm` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if path removal fails.
pub fn applet_rm(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let recursive = args
        .iter()
        .any(|a| a.starts_with('-') && (a.contains('r') || a.contains('R')));
    let force = args.iter().any(|a| a.starts_with('-') && a.contains('f'));
    let targets: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();

    for raw in targets {
        let resolved = env.resolve_path(raw)?;
        if !vfs.exists(&resolved) {
            if force {
                continue;
            }
            return Err(BoxError::PathNotFound { path: resolved });
        }
        if recursive {
            vfs.remove_dir_all(&resolved)?;
        } else {
            vfs.remove_file(&resolved)?;
        }
    }
    Ok(CommandOutput::success(String::new()))
}

/// Executes the `mkdir` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if directory creation fails.
pub fn applet_mkdir(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    for raw in args.iter().filter(|a| !a.starts_with('-')) {
        let resolved = env.resolve_path(raw)?;
        vfs.create_dir_all(&resolved)?;
    }
    Ok(CommandOutput::success(String::new()))
}

/// Executes the `touch` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if file creation/touch fails.
pub fn applet_touch(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    for raw in args.iter().filter(|a| !a.starts_with('-')) {
        let resolved = env.resolve_path(raw)?;
        vfs.touch_file(&resolved, crate::vfs::current_unix_timestamp_ms())?;
    }
    Ok(CommandOutput::success(String::new()))
}

fn append_vfs_tree_to_tar(
    builder: &mut tar::Builder<Vec<u8>>,
    vfs: &dyn BoxVfs,
    vfs_path: &str,
    archive_rel: &str,
    archive_resolved: &str,
) -> Result<(), BoxError> {
    use std::io::Cursor;
    let meta = vfs.metadata(vfs_path)?;
    if meta.kind == VfsNodeKind::Directory {
        for entry in vfs.list_dir(vfs_path)? {
            let child_rel = if archive_rel.is_empty() {
                entry.name.clone()
            } else {
                format!("{archive_rel}/{}", entry.name)
            };
            append_vfs_tree_to_tar(builder, vfs, &entry.path, &child_rel, archive_resolved)?;
        }
        return Ok(());
    }
    let bytes = vfs.read_file(vfs_path)?;
    let mut header = tar::Header::new_gnu();
    header.set_size(match u64::try_from(bytes.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    header.set_mode(0o644);
    header.set_mtime(1_700_000_000);
    header.set_cksum();
    builder
        .append_data(&mut header, archive_rel, Cursor::new(&bytes))
        .map_err(|err| BoxError::IoError {
            path: archive_resolved.to_owned(),
            detail: format!("tar append_data failed for '{archive_rel}': {err}"),
        })
}

struct ParsedTarArgs {
    mode_create: bool,
    mode_extract: bool,
    mode_list: bool,
    archive_path: Option<String>,
    change_dir: Option<String>,
    members: Vec<String>,
}

fn parse_tar_args(args: &[String]) -> ParsedTarArgs {
    let mut mode_create = false;
    let mut mode_extract = false;
    let mut mode_list = false;
    let mut archive_path: Option<String> = None;
    let mut change_dir: Option<String> = None;
    let mut members = Vec::new();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-f" {
            if let Some(ap) = args.get(idx + 1) {
                archive_path = Some(ap.clone());
                idx += 2;
                continue;
            }
        } else if arg == "-C" {
            if let Some(cd) = args.get(idx + 1) {
                change_dir = Some(cd.clone());
                idx += 2;
                continue;
            }
        } else if arg.starts_with('-')
            || (idx == 0 && (arg.contains('c') || arg.contains('x') || arg.contains('t')))
        {
            for ch in arg.chars() {
                match ch {
                    'c' => mode_create = true,
                    'x' => mode_extract = true,
                    't' => mode_list = true,
                    'f' if archive_path.is_none() => {
                        if let Some(ap) = args.get(idx + 1) {
                            archive_path = Some(ap.clone());
                            idx += 1;
                        }
                    }
                    _ => {}
                }
            }
        } else {
            members.push(arg.clone());
        }
        idx += 1;
    }

    ParsedTarArgs {
        mode_create,
        mode_extract,
        mode_list,
        archive_path,
        change_dir,
        members,
    }
}

/// Executes the `tar` applet (`-cf`, `-tf`, `-xf`, `-C`) over a [`BoxVfs`] using POSIX USTAR [`tar`].
///
/// # Errors
///
/// Returns [`BoxError`] if archive I/O or serialization fails.
pub fn applet_tar(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let parsed = parse_tar_args(args);
    let archive_raw = parsed
        .archive_path
        .ok_or_else(|| BoxError::InvalidArgument {
            applet: "tar".to_owned(),
            detail: "missing -f <archive_path>".to_owned(),
        })?;
    let archive_resolved = env.resolve_path(&archive_raw)?;
    let base_dir = match parsed.change_dir {
        Some(ref cd) => env.resolve_path(cd)?,
        None => env.cwd.clone(),
    };

    if parsed.mode_create {
        let mut builder = tar::Builder::new(Vec::new());
        for member in parsed.members {
            let clean_member = member
                .trim_start_matches("./")
                .trim_start_matches('/')
                .trim_end_matches('/');
            let resolved = crate::vfs::normalize_vfs_path(&base_dir, clean_member)?;
            append_vfs_tree_to_tar(
                &mut builder,
                vfs,
                &resolved,
                clean_member,
                &archive_resolved,
            )?;
        }
        let tar_bytes = builder.into_inner().map_err(|err| BoxError::IoError {
            path: archive_resolved.clone(),
            detail: format!("tar finish failed: {err}"),
        })?;
        vfs.write_file(&archive_resolved, &tar_bytes)?;
        return Ok(CommandOutput::success(String::new()));
    }

    let archive_bytes = vfs.read_file(&archive_resolved)?;
    extract_or_list_tar_bytes(
        &archive_bytes,
        &archive_resolved,
        &base_dir,
        parsed.mode_list,
        parsed.mode_extract,
        vfs,
    )
}

fn extract_or_list_tar_bytes(
    archive_bytes: &[u8],
    archive_resolved: &str,
    base_dir: &str,
    mode_list: bool,
    mode_extract: bool,
    vfs: &dyn BoxVfs,
) -> Result<CommandOutput, BoxError> {
    use std::io::{Cursor, Read as _};

    if let Some(body) =
        std::str::from_utf8(archive_bytes).map_or(None, |s| s.strip_prefix(VIRTUAL_TAR_MAGIC))
    {
        let entries: Vec<TarArchiveEntry> =
            serde_json::from_str(body).map_err(|err| BoxError::IoError {
                path: archive_resolved.to_owned(),
                detail: format!("invalid legacy tar archive: {err}"),
            })?;
        if mode_list {
            let listed: Vec<String> = entries.into_iter().map(|e| e.path).collect();
            return Ok(CommandOutput::success(format!("{}\n", listed.join("\n"))));
        }
        if mode_extract {
            for entry in entries {
                if let Some(target) =
                    resolve_contained_tar_target(archive_resolved, base_dir, &entry.path)?
                {
                    vfs.write_file(&target, &entry.data)?;
                }
            }
            return Ok(CommandOutput::success(String::new()));
        }
    }

    let mut archive = tar::Archive::new(Cursor::new(archive_bytes));
    let entries = archive.entries().map_err(|err| BoxError::IoError {
        path: archive_resolved.to_owned(),
        detail: format!("invalid tar archive: {err}"),
    })?;

    if mode_list {
        let mut listed = Vec::new();
        for entry_res in entries {
            let entry = entry_res.map_err(|err| BoxError::IoError {
                path: archive_resolved.to_owned(),
                detail: format!("tar entry read failed: {err}"),
            })?;
            let entry_type = entry.header().entry_type();
            if matches!(
                entry_type,
                tar::EntryType::XHeader | tar::EntryType::XGlobalHeader
            ) {
                continue;
            }
            let path = entry.path().map_err(|err| BoxError::IoError {
                path: archive_resolved.to_owned(),
                detail: format!("tar entry path invalid: {err}"),
            })?;
            listed.push(path.to_string_lossy().into_owned());
        }
        return Ok(CommandOutput::success(format!("{}\n", listed.join("\n"))));
    }

    if mode_extract {
        for entry_res in entries {
            let mut entry = entry_res.map_err(|err| BoxError::IoError {
                path: archive_resolved.to_owned(),
                detail: format!("tar entry read failed: {err}"),
            })?;
            let entry_type = entry.header().entry_type();
            if matches!(
                entry_type,
                tar::EntryType::XHeader | tar::EntryType::XGlobalHeader
            ) {
                continue;
            }
            if !entry_type.is_file() && !entry_type.is_dir() {
                return Err(BoxError::SafetyPolicyViolation {
                    command: format!("tar -xf {archive_resolved}"),
                    reason: format!(
                        "tar non-regular/non-directory entry type '{entry_type:?}' is forbidden inside BoxVfs"
                    ),
                });
            }
            let rel_path = entry
                .path()
                .map_err(|err| BoxError::IoError {
                    path: archive_resolved.to_owned(),
                    detail: format!("tar entry path invalid: {err}"),
                })?
                .to_string_lossy()
                .into_owned();
            let Some(target) = resolve_contained_tar_target(archive_resolved, base_dir, &rel_path)?
            else {
                continue;
            };
            if entry_type.is_dir() {
                vfs.create_dir_all(&target)?;
                continue;
            }
            let mut data = Vec::new();
            std::io::Read::take(&mut entry, MAX_TAR_EXTRACT_TOTAL_BYTES + 1)
                .read_to_end(&mut data)
                .map_err(|err| BoxError::IoError {
                    path: target.clone(),
                    detail: format!("tar entry read_to_end failed: {err}"),
                })?;
            if data.len() as u64 > MAX_TAR_EXTRACT_TOTAL_BYTES {
                return Err(BoxError::SafetyPolicyViolation {
                    command: format!("tar -xf {archive_resolved}"),
                    reason: format!(
                        "tar entry '{target}' exceeds maximum extract size ({MAX_TAR_EXTRACT_TOTAL_BYTES} bytes)"
                    ),
                });
            }
            vfs.write_file(&target, &data)?;
        }
        return Ok(CommandOutput::success(String::new()));
    }

    Err(BoxError::InvalidArgument {
        applet: "tar".to_owned(),
        detail: "expected one of -c, -x, or -t".to_owned(),
    })
}

const MAX_TAR_EXTRACT_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

fn is_protected_vfs_write_target(path: &str) -> bool {
    path.split(['/', '\\']).any(|seg| {
        let lower = seg.to_ascii_lowercase();
        lower == ".git"
            || lower == ".jj"
            || lower == ".env"
            || lower.starts_with(".env.")
            || lower.starts_with("git~")
            || lower.starts_with("jj~")
    })
}

fn resolve_contained_tar_target(
    archive_resolved: &str,
    base_dir: &str,
    raw_entry_path: &str,
) -> Result<Option<String>, BoxError> {
    let trimmed = raw_entry_path.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || crate::vfs::is_windows_drive_prefix(trimmed)
        || trimmed.split(['/', '\\']).any(|seg| seg == "..")
        || is_protected_vfs_write_target(trimmed)
    {
        return Err(BoxError::SafetyPolicyViolation {
            command: format!("tar -xf {archive_resolved}"),
            reason: format!(
                "tar entry '{raw_entry_path}' contains path traversal, protected VCS/.env target, or absolute root escape"
            ),
        });
    }
    let clean_rel = trimmed.trim_start_matches("./").trim_end_matches('/');
    if clean_rel.is_empty() || clean_rel == "." {
        return Ok(None);
    }
    let base_canon = crate::vfs::normalize_vfs_path(crate::vfs::ROOT_SLASH, base_dir)?;
    let target = crate::vfs::normalize_vfs_path(&base_canon, clean_rel)?;
    let contained = if base_canon == crate::vfs::ROOT_SLASH {
        true
    } else {
        target == base_canon
            || target.starts_with(&format!("{}/", base_canon.trim_end_matches('/')))
    };
    if !contained {
        return Err(BoxError::SafetyPolicyViolation {
            command: format!("tar -xf {archive_resolved}"),
            reason: format!("tar entry '{raw_entry_path}' escapes '{base_canon}'"),
        });
    }
    Ok(Some(target))
}

/// Executes the `xargs` applet over a [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if the delegated applet fails.
pub fn applet_xargs(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let target_applet = args.first().map_or("echo", String::as_str);
    let mut full_args: Vec<String> = args.iter().skip(1).cloned().collect();
    for item in env.stdin.split_whitespace() {
        full_args.push(item.to_owned());
    }
    let mut child_env = env.clone();
    child_env.stdin.clear();
    execute_applet(target_applet, &full_args, vfs, &mut child_env)
}

/// Executes the `wget` applet over a [`BoxVfs`] virtual HTTP handler.
///
/// # Errors
///
/// Returns [`BoxError`] if the URL is missing or virtual HTTP fetch fails.
pub fn applet_wget(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut output_file: Option<String> = None;
    let mut url: Option<String> = None;
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-O" {
            if let Some(target) = args.get(idx + 1) {
                output_file = Some(target.clone());
                idx += 2;
                continue;
            }
        } else if !arg.starts_with('-') {
            url = Some(arg.clone());
        }
        idx += 1;
    }

    let target_url = url.ok_or_else(|| BoxError::InvalidArgument {
        applet: "wget".to_owned(),
        detail: "missing URL operand".to_owned(),
    })?;
    let body = vfs.http_get(&target_url)?;
    if let Some(out_path) = output_file {
        if out_path == "-" {
            let text = String::from_utf8_lossy(&body).into_owned();
            return Ok(CommandOutput::success(text));
        }
        let resolved = env.resolve_path(&out_path)?;
        if is_protected_vfs_write_target(&resolved) {
            return Err(BoxError::SafetyPolicyViolation {
                command: format!("wget -O {out_path}"),
                reason: format!("writing protected VCS/.env path '{resolved}' is forbidden"),
            });
        }
        vfs.write_file(&resolved, &body)?;
        return Ok(CommandOutput::success(String::new()));
    }
    let stripped_url = target_url.split(['?', '#']).next().unwrap_or(&target_url);
    let default_name = stripped_url
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .unwrap_or("index.html");
    let resolved = env.resolve_path(default_name)?;
    if is_protected_vfs_write_target(&resolved) {
        return Err(BoxError::SafetyPolicyViolation {
            command: format!("wget {target_url}"),
            reason: format!("writing protected VCS/.env path '{resolved}' is forbidden"),
        });
    }
    vfs.write_file(&resolved, &body)?;
    Ok(CommandOutput::success(String::new()))
}

/// Executes the `curl` applet over a [`BoxVfs`] virtual HTTP handler.
///
/// # Errors
///
/// Returns [`BoxError`] if the URL is missing or virtual HTTP fetch fails.
pub fn applet_curl(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut output_file: Option<String> = None;
    let mut url: Option<String> = None;
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-o" {
            if let Some(target) = args.get(idx + 1) {
                output_file = Some(target.clone());
                idx += 2;
                continue;
            }
        } else if !arg.starts_with('-') {
            url = Some(arg.clone());
        }
        idx += 1;
    }

    let target_url = url.ok_or_else(|| BoxError::InvalidArgument {
        applet: "curl".to_owned(),
        detail: "missing URL operand".to_owned(),
    })?;
    let body = vfs.http_get(&target_url)?;
    if let Some(out_path) = output_file {
        let resolved = env.resolve_path(&out_path)?;
        vfs.write_file(&resolved, &body)?;
        return Ok(CommandOutput::success(String::new()));
    }
    let text = String::from_utf8_lossy(&body).into_owned();
    Ok(CommandOutput::success(text))
}

/// Applies a unified diff (`---` / `+++` / `@@`) across target files in `vfs`.
///
/// # Errors
/// Returns [`BoxError`] if any hunk fails to apply or file access fails.
pub fn apply_unified_patch(
    patch_text: &str,
    strip_components: usize,
    explicit_target: Option<&str>,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<Vec<String>, BoxError> {
    let mut target_rel = explicit_target.map(str::to_owned);
    let mut hunk_index = 0usize;
    let mut patched_paths = Vec::new();
    let lines: Vec<&str> = patch_text.lines().collect();
    let mut idx = 0usize;

    while let Some(&line) = lines.get(idx) {
        if let Some(header_path) = line.strip_prefix("+++ ") {
            let clean = header_path.split('\t').next().unwrap_or(header_path).trim();
            if explicit_target.is_none() && clean != "/dev/null" {
                let stripped = strip_path_prefix(clean, strip_components);
                target_rel = Some(stripped);
            }
            idx += 1;
            continue;
        }
        if line.starts_with("@@ ") {
            let rel_path = target_rel
                .as_deref()
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "patch".to_owned(),
                    detail: "encountered hunk before '+++ <target>' header".to_owned(),
                })?;
            let resolved_target = env.resolve_path(rel_path)?;
            if is_protected_vfs_write_target(&resolved_target) {
                return Err(BoxError::SafetyPolicyViolation {
                    command: format!("patch {rel_path}"),
                    reason: format!(
                        "patching protected VCS/.env path '{resolved_target}' is forbidden"
                    ),
                });
            }
            let original = if vfs.exists(&resolved_target) {
                vfs.read_to_string(&resolved_target)?
            } else {
                String::new()
            };
            idx += 1;
            let mut hunk_lines = Vec::new();
            while let Some(&h_line) = lines.get(idx) {
                if h_line.starts_with("@@ ")
                    || h_line.starts_with("--- ")
                    || h_line.starts_with("+++ ")
                {
                    break;
                }
                hunk_lines.push(h_line);
                idx += 1;
            }
            let updated = apply_single_hunk(&resolved_target, hunk_index, &original, &hunk_lines)?;
            vfs.write_file(&resolved_target, updated.as_bytes())?;
            if !patched_paths.contains(&rel_path.to_owned()) {
                patched_paths.push(rel_path.to_owned());
            }
            hunk_index += 1;
            continue;
        }
        idx += 1;
    }

    Ok(patched_paths)
}

fn strip_path_prefix(raw: &str, strip_count: usize) -> String {
    if strip_count == 0 {
        return raw.to_owned();
    }
    let parts: Vec<&str> = raw.split(PATH_SEP_CHAR).filter(|s| !s.is_empty()).collect();
    if parts.len() <= strip_count {
        return parts.last().copied().unwrap_or(raw).to_owned();
    }
    parts
        .into_iter()
        .skip(strip_count)
        .collect::<Vec<_>>()
        .join("/")
}
