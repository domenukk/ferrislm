//! Pure-Rust stream and utility POSIX applets (`cut`, `tr`, `tee`, `base64`, `xxd`, path and environment tools).

use std::fmt::Write;

use base64::Engine;

use crate::{
    applets::read_input_or_files,
    applets_fs::parse_decimal_usize,
    applets_rg::elide_middle_output,
    applets_unix::ALL_SUPPORTED_APPLETS,
    vfs::{
        BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS, PATH_SEP_CHAR,
    },
};

/// Executes `cut` (`-d`, `-f`, `-c`) over `stdin` or files.
///
/// # Errors
///
/// Returns [`BoxError`] if arguments or file reads fail.
pub fn applet_cut(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut delim = '\t';
    let mut fields_spec: Option<String> = None;
    let mut chars_spec: Option<String> = None;
    let mut files = Vec::new();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-d" {
            if let Some(d_str) = args.get(idx + 1) {
                delim = d_str.chars().next().unwrap_or('\t');
                idx += 2;
                continue;
            }
        } else if let Some(d_str) = arg.strip_prefix("-d") {
            delim = d_str.chars().next().unwrap_or('\t');
        } else if arg == "-f" {
            if let Some(f_str) = args.get(idx + 1) {
                fields_spec = Some(f_str.clone());
                idx += 2;
                continue;
            }
        } else if let Some(f_str) = arg.strip_prefix("-f") {
            fields_spec = Some(f_str.to_owned());
        } else if arg == "-c" {
            if let Some(c_str) = args.get(idx + 1) {
                chars_spec = Some(c_str.clone());
                idx += 2;
                continue;
            }
        } else if let Some(c_str) = arg.strip_prefix("-c") {
            chars_spec = Some(c_str.to_owned());
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        idx += 1;
    }

    let text = read_input_or_files(&files, vfs, env)?;
    let mut out_lines = Vec::new();

    for line in text.lines() {
        if let Some(ref c_spec) = chars_spec {
            let indices = parse_1_based_ranges(c_spec, line.chars().count());
            let chars: Vec<char> = line.chars().collect();
            let selected: String = indices
                .into_iter()
                .filter_map(|i| chars.get(i).copied())
                .collect();
            out_lines.push(selected);
        } else if let Some(ref f_spec) = fields_spec {
            if !line.contains(delim) {
                out_lines.push(line.to_owned());
                continue;
            }
            let parts: Vec<&str> = line.split(delim).collect();
            let indices = parse_1_based_ranges(f_spec, parts.len());
            let selected: Vec<&str> = indices
                .into_iter()
                .filter_map(|i| parts.get(i).copied())
                .collect();
            out_lines.push(selected.join(&delim.to_string()));
        } else {
            out_lines.push(line.to_owned());
        }
    }

    let joined = if out_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", out_lines.join("\n"))
    };
    let (capped, _, _) = elide_middle_output(&joined, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

fn parse_1_based_ranges(spec: &str, max_len: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        if let Some((start_s, end_s)) = part.split_once('-') {
            let start = if start_s.is_empty() {
                1
            } else {
                parse_decimal_usize(start_s).unwrap_or(1)
            };
            let end = if end_s.is_empty() {
                max_len
            } else {
                parse_decimal_usize(end_s).unwrap_or(max_len).min(max_len)
            };
            for i in start..=end {
                if i >= 1 {
                    out.push(i - 1);
                }
            }
        } else if let Some(idx) = parse_decimal_usize(part)
            && idx >= 1
        {
            out.push(idx - 1);
        }
    }
    out
}

/// Executes `tr` (character translation / deletion / squeeze) on `stdin`.
///
/// # Errors
///
/// Returns [`BoxError`] if operands are missing.
pub fn applet_tr(args: &[String], env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let mut delete_mode = false;
    let mut squeeze_mode = false;
    let mut sets = Vec::new();
    for arg in args {
        if arg.starts_with('-') && arg.len() > 1 {
            for ch in arg.chars().skip(1) {
                if ch == 'd' {
                    delete_mode = true;
                } else if ch == 's' {
                    squeeze_mode = true;
                }
            }
        } else {
            sets.push(expand_tr_set(arg));
        }
    }
    let set1 = sets.first().ok_or_else(|| BoxError::InvalidArgument {
        applet: "tr".to_owned(),
        detail: "missing SET1 operand".to_owned(),
    })?;
    let set2 = sets.get(1);

    let mut out = String::with_capacity(env.stdin.len());
    let mut prev_out: Option<char> = None;

    for ch in env.stdin.chars() {
        if delete_mode && set1.contains(&ch) {
            continue;
        }
        let mapped = if !delete_mode
            && let Some(s2) = set2
            && !s2.is_empty()
            && let Some(pos) = set1.iter().position(|&c| c == ch)
        {
            let target_idx = pos.min(s2.len().saturating_sub(1));
            s2.get(target_idx).copied().unwrap_or(ch)
        } else {
            ch
        };
        if squeeze_mode {
            let squeeze_set = set2.unwrap_or(set1);
            if prev_out == Some(mapped) && squeeze_set.contains(&mapped) {
                continue;
            }
        }
        prev_out = Some(mapped);
        out.push(mapped);
    }
    Ok(CommandOutput::success(out))
}

fn expand_tr_set(raw: &str) -> Vec<char> {
    match raw {
        "[:lower:]" | "a-z" => ('a'..='z').collect(),
        "[:upper:]" | "A-Z" => ('A'..='Z').collect(),
        "[:digit:]" | "0-9" => ('0'..='9').collect(),
        "[:space:]" => vec![' ', '\t', '\n', '\r'],
        _ => {
            let unescaped = raw
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace("\\r", "\r");
            let chars: Vec<char> = unescaped.chars().collect();
            let mut expanded = Vec::new();
            let mut i = 0usize;
            while let Some(&c) = chars.get(i) {
                if chars.get(i + 1) == Some(&'-')
                    && let Some(&end_c) = chars.get(i + 2)
                    && c <= end_c
                {
                    expanded.extend(c..=end_c);
                    i += 3;
                    continue;
                }
                expanded.push(c);
                i += 1;
            }
            expanded
        }
    }
}

/// Executes `tee` (writes `stdin` to one or more files and passes `stdin` to `stdout`).
///
/// # Errors
///
/// Returns [`BoxError`] if writing to a target file fails.
pub fn applet_tee(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut append = false;
    let mut files = Vec::new();
    for arg in args {
        if arg == "-a" || arg == "--append" {
            append = true;
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
    }
    for f in files {
        let resolved = env.resolve_path(&f)?;
        if append {
            vfs.append_file(&resolved, env.stdin.as_bytes())?;
        } else {
            vfs.write_file(&resolved, env.stdin.as_bytes())?;
        }
    }
    Ok(CommandOutput::success(env.stdin.clone()))
}

/// Executes `basename`, `dirname`, or `realpath`.
///
/// # Errors
///
/// Returns [`BoxError`] if path resolution fails.
pub fn applet_path_util(
    applet: &str,
    args: &[String],
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let raw =
        args.iter()
            .find(|a| !a.starts_with('-'))
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: "missing path argument".to_owned(),
            })?;
    let trimmed = raw.trim_end_matches(PATH_SEP_CHAR);
    let result = match applet {
        "basename" => {
            let base = trimmed.rsplit(PATH_SEP_CHAR).next().unwrap_or(trimmed);
            if let Some(suffix) = args.get(1)
                && !suffix.starts_with('-')
            {
                base.strip_suffix(suffix.as_str())
                    .unwrap_or(base)
                    .to_owned()
            } else {
                base.to_owned()
            }
        }
        "dirname" => match trimmed.rsplit_once(PATH_SEP_CHAR) {
            Some(("", _)) => "/".to_owned(),
            Some((dir, _)) => dir.to_owned(),
            None => ".".to_owned(),
        },
        _ => env.resolve_path(raw)?,
    };
    Ok(CommandOutput::success(format!("{result}\n")))
}

/// Executes `env` / `printenv`.
#[must_use]
pub fn applet_env(args: &[String], env: &BoxEnv) -> CommandOutput {
    if let Some(key) = args.first()
        && !key.starts_with('-')
    {
        if let Some(val) = env.get_var(key) {
            return CommandOutput::success(format!("{val}\n"));
        }
        return CommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: EXIT_CODE_ERROR,
        };
    }
    let mut out = String::new();
    for (k, v) in &env.vars {
        let _fmt = writeln!(out, "{k}={v}");
    }
    CommandOutput::success(out)
}

/// Executes `which` against `ALL_SUPPORTED_APPLETS`.
#[must_use]
pub fn applet_which(args: &[String]) -> CommandOutput {
    let mut out = String::new();
    let mut all_found = !args.is_empty();
    for arg in args {
        if arg.starts_with('-') {
            continue;
        }
        if ALL_SUPPORTED_APPLETS.contains(&arg.as_str()) {
            let _fmt = writeln!(out, "/bin/{arg}");
        } else {
            all_found = false;
        }
    }
    CommandOutput {
        stdout: out,
        stderr: String::new(),
        exit_code: if all_found {
            EXIT_CODE_SUCCESS
        } else {
            EXIT_CODE_ERROR
        },
    }
}

/// Executes `base64` (`-d` / `--decode` or encode).
///
/// # Errors
///
/// Returns [`BoxError`] if decoding invalid base64 or reading files fails.
pub fn applet_base64(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let decode = args.iter().any(|a| a == "-d" || a == "--decode");
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-') || *a == "-")
        .cloned()
        .collect();
    let input = read_input_or_files(&files, vfs, env)?;
    if decode {
        let cleaned: String = input.chars().filter(|c| !c.is_whitespace()).collect();
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(cleaned.as_bytes())
            .map_err(|err| BoxError::InvalidArgument {
                applet: "base64".to_owned(),
                detail: format!("invalid base64 input: {err}"),
            })?;
        Ok(CommandOutput::success(
            String::from_utf8_lossy(&decoded).into_owned(),
        ))
    } else {
        let encoded = base64::engine::general_purpose::STANDARD.encode(input.as_bytes());
        Ok(CommandOutput::success(format!("{encoded}\n")))
    }
}

/// Executes `xxd` / `hexdump` over `stdin` or files.
///
/// # Errors
///
/// Returns [`BoxError`] if reading a file fails.
pub fn applet_xxd(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-') || *a == "-")
        .cloned()
        .collect();
    let bytes = if files.is_empty() {
        env.stdin.as_bytes().to_vec()
    } else if let Some(first) = files.first() {
        let resolved = env.resolve_path(first)?;
        vfs.read_file(&resolved)?
    } else {
        Vec::new()
    };

    let mut out = String::new();
    for (chunk_idx, chunk) in bytes.chunks(16).enumerate() {
        let offset = chunk_idx * 16;
        let _fmt = write!(out, "{offset:08x}: ");
        for i in 0..16 {
            if let Some(&b) = chunk.get(i) {
                let _fmt = write!(out, "{b:02x}");
            } else {
                out.push_str("  ");
            }
            if i % 2 == 1 {
                out.push(' ');
            }
        }
        out.push(' ');
        for &b in chunk {
            let ch = if (0x20..=0x7e).contains(&b) {
                char::from(b)
            } else {
                '.'
            };
            out.push(ch);
        }
        out.push('\n');
    }
    let (capped, _, _) = elide_middle_output(&out, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}
