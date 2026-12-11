//! Pure-Rust text transformation, stream filtering, and diff/patch applets (`sed`, `awk`, `diff`, `patch`).

use crate::{
    applets::read_input_or_files,
    applets_fs::apply_unified_patch,
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS},
};

#[derive(Debug)]
struct SedRule {
    search: String,
    replace: String,
    global: bool,
    ignore_case: bool,
}

fn parse_sed_script(expr: &str) -> Result<SedRule, BoxError> {
    let trimmed = expr.trim();
    let mut chars = trimmed.chars();
    if chars.next() != Some('s') {
        return Err(BoxError::InvalidArgument {
            applet: "sed".to_owned(),
            detail: format!("expected substitution expression 's/.../.../', got '{expr}'"),
        });
    }
    let delim = chars.next().ok_or_else(|| BoxError::InvalidArgument {
        applet: "sed".to_owned(),
        detail: "missing delimiter after 's'".to_owned(),
    })?;
    let rest: String = chars.collect();
    let parts: Vec<&str> = rest.split(delim).collect();
    let search = parts.first().ok_or_else(|| BoxError::InvalidArgument {
        applet: "sed".to_owned(),
        detail: "missing pattern in sed expression".to_owned(),
    })?;
    let replace = parts.get(1).ok_or_else(|| BoxError::InvalidArgument {
        applet: "sed".to_owned(),
        detail: "missing replacement in sed expression".to_owned(),
    })?;
    let flags = parts.get(2).copied().unwrap_or("");
    Ok(SedRule {
        search: (*search).to_owned(),
        replace: (*replace).to_owned(),
        global: flags.contains('g'),
        ignore_case: flags.contains('i') || flags.contains('I'),
    })
}

fn apply_sed_rule(line: &str, rule: &SedRule) -> String {
    if rule.search.is_empty() {
        return line.to_owned();
    }
    if rule.ignore_case {
        let line_chars: Vec<char> = line.chars().collect();
        let search_chars: Vec<char> = rule.search.chars().collect();
        let search_len = search_chars.len();
        if search_len == 0 || search_len > line_chars.len() {
            return line.to_owned();
        }
        let mut out = String::with_capacity(line.len());
        let mut idx = 0usize;
        let mut replaced_once = false;
        while idx < line_chars.len() {
            if (!replaced_once || rule.global)
                && let Some(window) = line_chars.get(idx..idx + search_len)
                && window
                    .iter()
                    .zip(search_chars.iter())
                    .all(|(a, b)| a.to_lowercase().eq(b.to_lowercase()))
            {
                out.push_str(&rule.replace);
                idx += search_len;
                replaced_once = true;
            } else if let Some(&ch) = line_chars.get(idx) {
                out.push(ch);
                idx += 1;
            } else {
                break;
            }
        }
        return out;
    }
    if rule.global {
        line.replace(&rule.search, &rule.replace)
    } else {
        line.replacen(&rule.search, &rule.replace, 1)
    }
}

/// Executes `sed` substitutions over `stdin` or files.
///
/// # Errors
///
/// Returns [`BoxError`] if script parsing or file I/O fails.
pub fn applet_sed(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut in_place = false;
    let mut scripts = Vec::new();
    let mut files = Vec::new();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-i" || arg.starts_with("-i") {
            in_place = true;
        } else if arg == "-e" {
            if let Some(expr) = args.get(idx + 1) {
                scripts.push(expr.clone());
                idx += 2;
                continue;
            }
        } else if scripts.is_empty() && !arg.starts_with('-') {
            scripts.push(arg.clone());
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        idx += 1;
    }

    let mut rules = Vec::new();
    for script in &scripts {
        for part in script.split(';') {
            if !part.trim().is_empty() {
                rules.push(parse_sed_script(part)?);
            }
        }
    }

    if in_place {
        for raw_file in &files {
            let resolved = env.resolve_path(raw_file)?;
            let content = vfs.read_to_string(&resolved)?;
            let transformed = transform_text_with_sed(&content, &rules);
            vfs.write_file(&resolved, transformed.as_bytes())?;
        }
        return Ok(CommandOutput::success(String::new()));
    }

    let content = read_input_or_files(&files, vfs, env)?;
    let transformed = transform_text_with_sed(&content, &rules);
    Ok(CommandOutput::success(transformed))
}

fn transform_text_with_sed(content: &str, rules: &[SedRule]) -> String {
    let trailing_newline = content.ends_with('\n');
    let mut out_lines = Vec::new();
    for line in content.lines() {
        let mut current = line.to_owned();
        for rule in rules {
            current = apply_sed_rule(&current, rule);
        }
        out_lines.push(current);
    }
    if out_lines.is_empty() {
        return String::new();
    }
    let mut joined = out_lines.join("\n");
    if trailing_newline {
        joined.push('\n');
    }
    joined
}

/// Executes `awk` field filtering and column printing.
///
/// # Errors
///
/// Returns [`BoxError`] if missing script arguments or file I/O fails.
pub fn applet_awk(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut field_sep: Option<String> = None;
    let mut program: Option<String> = None;
    let mut files = Vec::new();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-F" {
            if let Some(sep) = args.get(idx + 1) {
                field_sep = Some(sep.clone());
                idx += 2;
                continue;
            }
        } else if let Some(sep) = arg.strip_prefix("-F") {
            field_sep = Some(sep.to_owned());
        } else if program.is_none() && !arg.starts_with('-') {
            program = Some(arg.clone());
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        idx += 1;
    }

    let prog = program.ok_or_else(|| BoxError::InvalidArgument {
        applet: "awk".to_owned(),
        detail: "missing awk program".to_owned(),
    })?;
    let input = read_input_or_files(&files, vfs, env)?;
    if let Some(accum_out) =
        crate::applets_agent::eval_awk_with_accumulators(&prog, field_sep.as_deref(), &input)
    {
        return Ok(CommandOutput::success(accum_out));
    }
    let (filter_pat, print_expr) = parse_awk_program(&prog);

    let mut out_lines = Vec::new();
    for (row_idx, line) in input.lines().enumerate() {
        if let Some(pat) = &filter_pat
            && !line.contains(pat)
        {
            continue;
        }
        let fields: Vec<&str> = if let Some(sep) = &field_sep {
            line.split(sep.as_str()).collect()
        } else {
            line.split_whitespace().collect()
        };
        let rendered = eval_awk_print(&print_expr, line, &fields, row_idx + 1);
        out_lines.push(rendered);
    }

    let stdout = if out_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", out_lines.join("\n"))
    };
    Ok(CommandOutput::success(stdout))
}

fn parse_awk_program(prog: &str) -> (Option<String>, String) {
    let trimmed = prog.trim();
    let (filter_pat, action_part) = if let Some(rest) = trimmed.strip_prefix('/')
        && let Some((pat, rem)) = rest.split_once('/')
    {
        (Some(pat.to_owned()), rem.trim())
    } else {
        (None, trimmed)
    };

    let inside_braces = action_part
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(action_part)
        .trim();

    let print_arg = inside_braces
        .strip_prefix("print")
        .map_or("$0", str::trim)
        .to_owned();

    (filter_pat, print_arg)
}

fn eval_awk_print(expr: &str, full_line: &str, fields: &[&str], nr: usize) -> String {
    let empty_vars = std::collections::BTreeMap::new();
    crate::applets_agent::render_awk_print_expr(expr, full_line, fields, &empty_vars, nr)
}

/// Generates a unified diff (`--- a/...`, `+++ b/...`, `@@ ... @@`) between `old_text` and `new_text`.
#[must_use]
pub fn generate_unified_diff(
    old_label: &str,
    new_label: &str,
    old_text: &str,
    new_text: &str,
) -> String {
    if old_text == new_text {
        return String::new();
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix_len = 0usize;
    while let (Some(a), Some(b)) = (old_lines.get(prefix_len), new_lines.get(prefix_len)) {
        if a == b {
            prefix_len += 1;
        } else {
            break;
        }
    }

    let mut suffix_len = 0usize;
    while suffix_len + prefix_len < old_lines.len() && suffix_len + prefix_len < new_lines.len() {
        let old_idx = old_lines.len().saturating_sub(1 + suffix_len);
        let new_idx = new_lines.len().saturating_sub(1 + suffix_len);
        if old_lines.get(old_idx) == new_lines.get(new_idx) {
            suffix_len += 1;
        } else {
            break;
        }
    }

    let ctx_start = prefix_len.saturating_sub(2);
    let old_end = old_lines.len().saturating_sub(suffix_len);
    let new_end = new_lines.len().saturating_sub(suffix_len);
    let old_ctx_end = (old_end + 2).min(old_lines.len());
    let new_ctx_end = (new_end + 2).min(new_lines.len());

    let old_count = old_ctx_end.saturating_sub(ctx_start);
    let new_count = new_ctx_end.saturating_sub(ctx_start);

    let mut diff_rows = Vec::new();
    diff_rows.push(format!("--- {old_label}"));
    diff_rows.push(format!("+++ {new_label}"));
    diff_rows.push(format!(
        "@@ -{},{} +{},{} @@",
        ctx_start + 1,
        old_count,
        ctx_start + 1,
        new_count
    ));

    for idx in ctx_start..prefix_len {
        if let Some(line) = old_lines.get(idx) {
            diff_rows.push(format!(" {line}"));
        }
    }
    for idx in prefix_len..old_end {
        if let Some(line) = old_lines.get(idx) {
            diff_rows.push(format!("-{line}"));
        }
    }
    for idx in prefix_len..new_end {
        if let Some(line) = new_lines.get(idx) {
            diff_rows.push(format!("+{line}"));
        }
    }
    for idx in old_end..old_ctx_end {
        if let Some(line) = old_lines.get(idx) {
            diff_rows.push(format!(" {line}"));
        }
    }
    format!("{}\n", diff_rows.join("\n"))
}

/// Executes `diff` between two files and outputs unified diff format.
///
/// # Errors
///
/// Returns [`BoxError`] if missing file operands or reading files fails.
pub fn applet_diff(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let file_a = files.first().ok_or_else(|| BoxError::InvalidArgument {
        applet: "diff".to_owned(),
        detail: "missing first file operand".to_owned(),
    })?;
    let file_b = files.get(1).ok_or_else(|| BoxError::InvalidArgument {
        applet: "diff".to_owned(),
        detail: "missing second file operand".to_owned(),
    })?;

    let path_a = env.resolve_path(file_a)?;
    let path_b = env.resolve_path(file_b)?;
    let text_a = vfs.read_to_string(&path_a)?;
    let text_b = vfs.read_to_string(&path_b)?;
    let diff_text = generate_unified_diff(file_a, file_b, &text_a, &text_b);
    let exit_code = if diff_text.is_empty() {
        EXIT_CODE_SUCCESS
    } else {
        EXIT_CODE_ERROR
    };
    Ok(CommandOutput {
        stdout: diff_text,
        stderr: String::new(),
        exit_code,
    })
}

/// Executes `patch` (`-p<num>`, `-i <patchfile>`) over `vfs`.
///
/// # Errors
///
/// Returns [`BoxError`] if patch format is invalid or file modification fails.
pub fn applet_patch(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut strip_components = 0usize;
    let mut patch_file: Option<String> = None;
    let mut explicit_target: Option<String> = None;
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if let Some(num_str) = arg.strip_prefix("-p") {
            strip_components = num_str.parse::<usize>().unwrap_or_else(|err| {
                tracing::debug!("flm-box patch: invalid -p argument '{num_str}': {err}");
                0
            });
        } else if arg == "-i" {
            if let Some(pf) = args.get(idx + 1) {
                patch_file = Some(pf.clone());
                idx += 2;
                continue;
            }
        } else if !arg.starts_with('-') {
            explicit_target = Some(arg.clone());
        }
        idx += 1;
    }

    let patch_text = if let Some(pf) = patch_file {
        let resolved = env.resolve_path(&pf)?;
        vfs.read_to_string(&resolved)?
    } else {
        env.stdin.clone()
    };

    let patched_files = apply_unified_patch(
        &patch_text,
        strip_components,
        explicit_target.as_deref(),
        vfs,
        env,
    )?;
    let summary = patched_files
        .iter()
        .map(|p| format!("patching file {p}"))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(CommandOutput::success(if summary.is_empty() {
        String::new()
    } else {
        format!("{summary}\n")
    }))
}
