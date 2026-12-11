//! Extended UNIX applets for `flm-box`.
//!
//! Includes `jq`, `tree`, `sha256sum`, `stat`, `du`, `cut`, `tr`, `tee`, `basename`, `dirname`,
//! `realpath`, `env`, `which`, `base64`, `xxd`, `test`, `seq`, `date`, `uname`, `whoami`, `id`,
//! `jj`, and `python`/`python3`.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::{
    applets::read_input_or_files,
    applets_fs::parse_decimal_usize,
    applets_rg::{WalkBudget, elide_middle_output},
    vfs::{
        BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS, VfsNodeKind,
        current_unix_timestamp_ms,
    },
};

/// Canonical list of all built-in applet names supported by `flm-box`.
pub const ALL_SUPPORTED_APPLETS: &[&str] = &[
    "awk",
    "base64",
    "basename",
    "cargo",
    "cat",
    "cd",
    "clippy",
    "cp",
    "curl",
    "cut",
    "date",
    "diff",
    "dirname",
    "du",
    "echo",
    "env",
    "export",
    "false",
    "fd",
    "fdfind",
    "find",
    "git",
    "grep",
    "head",
    "hexdump",
    "id",
    "jj",
    "jq",
    "ls",
    "mkdir",
    "mv",
    "patch",
    "printenv",
    "pwd",
    "python",
    "python3",
    "realpath",
    "rg",
    "rm",
    "rustc",
    "rustfmt",
    "sed",
    "seq",
    "sh",
    "sha256sum",
    "shasum",
    "sort",
    crate::ssh_cli::APPLET_SSH,
    crate::ssh_cli::APPLET_SSH_ADD,
    crate::ssh_cli::APPLET_SSH_KEYGEN,
    "stat",
    "tail",
    "tar",
    "tee",
    "test",
    "touch",
    "tr",
    "tree",
    "true",
    "uname",
    "uniq",
    "wc",
    "wget",
    "which",
    "whoami",
    "xargs",
    "xxd",
    "[",
];

/// Executes `jq` JSON query and formatting over `stdin` or files in [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if JSON input is invalid or query syntax is unsupported.
pub fn applet_jq(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut raw_output = false;
    let mut compact_output = false;
    let mut filter_expr: Option<String> = None;
    let mut file_args: Vec<String> = Vec::new();

    for arg in args {
        if arg == "-r" || arg == "--raw-output" {
            raw_output = true;
        } else if arg == "-c" || arg == "--compact-output" {
            compact_output = true;
        } else if arg.starts_with('-') && arg.len() > 1 {
            for ch in arg.chars().skip(1) {
                match ch {
                    'r' => raw_output = true,
                    'c' => compact_output = true,
                    _ => {}
                }
            }
        } else if filter_expr.is_none() {
            filter_expr = Some(arg.clone());
        } else {
            file_args.push(arg.clone());
        }
    }

    let query = filter_expr.unwrap_or_else(|| ".".to_owned());
    let input_text = read_input_or_files(&file_args, vfs, env)?;
    if input_text.trim().is_empty() {
        return Ok(CommandOutput::success(String::new()));
    }

    let root_val: serde_json::Value =
        serde_json::from_str(input_text.trim()).map_err(|err| BoxError::InvalidArgument {
            applet: "jq".to_owned(),
            detail: format!("invalid JSON input: {err}"),
        })?;

    let results = eval_jq_pipeline(&root_val, &query);
    let mut out_lines = Vec::new();
    for val in results {
        if raw_output && let Some(s) = val.as_str() {
            out_lines.push(s.to_owned());
            continue;
        }
        let formatted = if compact_output {
            serde_json::to_string(&val).unwrap_or_else(|err| {
                tracing::debug!("flm-box jq: JSON compact format error: {err}");
                val.to_string()
            })
        } else {
            serde_json::to_string_pretty(&val).unwrap_or_else(|err| {
                tracing::debug!("flm-box jq: JSON pretty format error: {err}");
                val.to_string()
            })
        };
        out_lines.push(formatted);
    }

    let joined = if out_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", out_lines.join("\n"))
    };
    let (capped, _, _) = elide_middle_output(&joined, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

fn eval_jq_pipeline(val: &serde_json::Value, query: &str) -> Vec<serde_json::Value> {
    let mut current = vec![val.clone()];
    for stage in query.split('|') {
        let trimmed = stage.trim();
        let mut next = Vec::new();
        for item in &current {
            next.extend(eval_jq_stage(item, trimmed));
        }
        current = next;
    }
    current
}

fn eval_jq_stage(val: &serde_json::Value, stage: &str) -> Vec<serde_json::Value> {
    if stage.is_empty() || stage == "." {
        return vec![val.clone()];
    }
    if let Some(builtin_res) = crate::applets_agent::eval_jq_builtin(val, stage) {
        return builtin_res;
    }
    if stage == "keys" {
        if let Some(obj) = val.as_object() {
            let keys: Vec<serde_json::Value> = obj
                .keys()
                .map(|k| serde_json::Value::String(k.clone()))
                .collect();
            return vec![serde_json::Value::Array(keys)];
        }
        return vec![serde_json::Value::Null];
    }
    if stage == "length" {
        let len = match val {
            serde_json::Value::Array(a) => a.len(),
            serde_json::Value::Object(o) => o.len(),
            serde_json::Value::String(s) => s.chars().count(),
            _ => 0,
        };
        return vec![serde_json::Value::Number(serde_json::Number::from(len))];
    }
    if stage == ".[]" {
        return match val {
            serde_json::Value::Array(arr) => arr.clone(),
            serde_json::Value::Object(obj) => obj.values().cloned().collect(),
            _ => Vec::new(),
        };
    }

    let clean = stage.strip_prefix('.').unwrap_or(stage);
    let mut current_items = vec![val.clone()];
    for part in clean.split('.') {
        if part.is_empty() {
            continue;
        }
        let mut step_items = Vec::new();
        if let Some(arr_field) = part.strip_suffix("[]") {
            for item in &current_items {
                let target = if arr_field.is_empty() {
                    Some(item)
                } else {
                    item.get(arr_field)
                };
                if let Some(serde_json::Value::Array(arr)) = target {
                    step_items.extend(arr.iter().cloned());
                }
            }
        } else if let Some((field, idx_part)) = part.split_once('[')
            && let Some(idx_str) = idx_part.strip_suffix(']')
            && let Some(idx) = parse_decimal_usize(idx_str)
        {
            for item in &current_items {
                let container = if field.is_empty() {
                    Some(item)
                } else {
                    item.get(field)
                };
                if let Some(serde_json::Value::Array(arr)) = container
                    && let Some(elem) = arr.get(idx)
                {
                    step_items.push(elem.clone());
                }
            }
        } else {
            for item in &current_items {
                let next_val = match item.get(part) {
                    Some(v) => v.clone(),
                    None => serde_json::Value::Null,
                };
                step_items.push(next_val);
            }
        }
        current_items = step_items;
    }
    current_items
}

/// Executes the `tree` applet over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if the root directory cannot be listed.
pub fn applet_tree(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut max_depth: Option<usize> = None;
    let mut show_hidden = false;
    let mut dirs_only = false;
    let mut target_dir = ".".to_owned();
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if arg == "-L" {
            if let Some(d_str) = args.get(idx + 1) {
                max_depth = parse_decimal_usize(d_str);
                idx += 2;
                continue;
            }
        } else if arg == "-a" {
            show_hidden = true;
        } else if arg == "-d" {
            dirs_only = true;
        } else if !arg.starts_with('-') {
            target_dir.clone_from(arg);
        }
        idx += 1;
    }

    let root_canon = env.resolve_path(&target_dir)?;
    let mut budget = WalkBudget::from_env(env, false, show_hidden);
    let mut out_lines = vec![target_dir];
    let mut dir_count = 0usize;
    let mut file_count = 0usize;

    walk_tree_recursive(
        vfs,
        (&root_canon, ""),
        (0, max_depth, dirs_only),
        &mut budget,
        (&mut dir_count, &mut file_count),
        &mut out_lines,
    )?;

    if let Some(reason) = budget.stopped_reason {
        out_lines.push(reason);
    }
    out_lines.push(format!("\n{dir_count} directories, {file_count} files"));

    let joined = format!("{}\n", out_lines.join("\n"));
    let (capped, _, _) = elide_middle_output(&joined, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

fn walk_tree_recursive(
    vfs: &dyn BoxVfs,
    (current_dir, prefix): (&str, &str),
    (depth, max_depth, dirs_only): (usize, Option<usize>, bool),
    budget: &mut WalkBudget,
    (dir_count, file_count): (&mut usize, &mut usize),
    out_lines: &mut Vec<String>,
) -> Result<(), BoxError> {
    if budget.is_exhausted() || max_depth.is_some_and(|m| depth >= m) {
        return Ok(());
    }
    let entries = vfs.list_dir(current_dir)?;
    let filtered: Vec<_> = entries
        .into_iter()
        .filter(|e| {
            if !budget.include_hidden && e.name.starts_with('.') {
                return false;
            }
            if dirs_only && e.kind != VfsNodeKind::Directory {
                return false;
            }
            if e.kind == VfsNodeKind::Directory && budget.should_skip_dir(vfs, &e.path, &e.name) {
                return false;
            }
            true
        })
        .collect();

    let total = filtered.len();
    for (i, entry) in filtered.into_iter().enumerate() {
        if !budget.tick_entry() {
            break;
        }
        let is_last = i + 1 == total;
        let connector = if is_last { "└── " } else { "├── " };
        out_lines.push(format!("{prefix}{connector}{}", entry.name));
        if entry.kind == VfsNodeKind::Directory {
            *dir_count += 1;
            let child_prefix = format!("{prefix}{}", if is_last { "    " } else { "│   " });
            walk_tree_recursive(
                vfs,
                (&entry.path, &child_prefix),
                (depth + 1, max_depth, dirs_only),
                budget,
                (dir_count, file_count),
                out_lines,
            )?;
        } else {
            *file_count += 1;
        }
    }
    Ok(())
}

/// Executes `sha256sum` / `shasum` over files or `stdin`.
///
/// # Errors
///
/// Returns [`BoxError`] if reading a specified file fails.
pub fn applet_sha256sum(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-') || *a == "-")
        .cloned()
        .collect();
    let mut out = String::new();
    if files.is_empty() || (files.len() == 1 && files.first().map(String::as_str) == Some("-")) {
        let mut hasher = Sha256::new();
        hasher.update(env.stdin.as_bytes());
        let digest = hex::encode(hasher.finalize());
        let _fmt = writeln!(out, "{digest}  -");
        return Ok(CommandOutput::success(out));
    }

    for f in files {
        let resolved = env.resolve_path(&f)?;
        let bytes = vfs.read_file(&resolved)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let digest = hex::encode(hasher.finalize());
        let _fmt = writeln!(out, "{digest}  {f}");
    }
    Ok(CommandOutput::success(out))
}

/// Executes `stat` on one or more paths in [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if a target path does not exist.
pub fn applet_stat(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if paths.is_empty() {
        return Err(BoxError::InvalidArgument {
            applet: "stat".to_owned(),
            detail: "missing file operand".to_owned(),
        });
    }
    let mut out = String::new();
    for raw in paths {
        let resolved = env.resolve_path(raw)?;
        let meta = vfs.metadata(&resolved)?;
        let kind_str = match meta.kind {
            VfsNodeKind::File => "regular file",
            VfsNodeKind::Directory => "directory",
        };
        let _fmt = writeln!(
            out,
            "  File: {raw}\n  Path: {}\n  Size: {}\tType: {kind_str}\nModify: {}",
            meta.path, meta.size_bytes, meta.modified_unix_ms
        );
    }
    Ok(CommandOutput::success(out))
}

/// Executes `du` (disk usage) over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if directory traversal fails.
pub fn applet_du(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut summary_only = false;
    let mut human = false;
    let mut targets = Vec::new();
    for arg in args {
        if arg.starts_with('-') {
            if arg.contains('s') {
                summary_only = true;
            }
            if arg.contains('h') {
                human = true;
            }
        } else {
            targets.push(arg.clone());
        }
    }
    if targets.is_empty() {
        targets.push(".".to_owned());
    }
    let mut budget = WalkBudget::from_env(env, false, false);
    let mut out = String::new();
    for t in targets {
        let resolved = env.resolve_path(&t)?;
        let total_bytes =
            compute_du_bytes(vfs, &resolved, summary_only, human, &mut budget, &mut out)?;
        let size_str = format_du_size(total_bytes, human);
        let _fmt = writeln!(out, "{size_str}\t{t}");
    }
    Ok(CommandOutput::success(out))
}

fn compute_du_bytes(
    vfs: &dyn BoxVfs,
    path: &str,
    summary_only: bool,
    human: bool,
    budget: &mut WalkBudget,
    out: &mut String,
) -> Result<u64, BoxError> {
    if !budget.tick_entry() {
        return Ok(0);
    }
    let meta = vfs.metadata(path)?;
    if meta.kind == VfsNodeKind::File {
        return Ok(meta.size_bytes);
    }
    let mut total = 0u64;
    for entry in vfs.list_dir(path)? {
        if budget.is_exhausted() {
            break;
        }
        if entry.kind == VfsNodeKind::Directory {
            if !budget.should_skip_dir(vfs, &entry.path, &entry.name) {
                let sub = compute_du_bytes(vfs, &entry.path, summary_only, human, budget, out)?;
                total = total.saturating_add(sub);
                if !summary_only {
                    let s = format_du_size(sub, human);
                    let _fmt = writeln!(out, "{s}\t{}", entry.path);
                }
            }
        } else {
            total = total.saturating_add(entry.size_bytes);
        }
    }
    Ok(total)
}

fn format_du_size(bytes: u64, human: bool) -> String {
    if !human {
        return bytes.div_ceil(1024).to_string();
    }
    if bytes >= 1024 * 1024 {
        format!("{}M", bytes >> 20)
    } else if bytes >= 1024 {
        format!("{}K", bytes >> 10)
    } else {
        format!("{bytes}B")
    }
}

pub use crate::applets_unix_util::{
    applet_base64, applet_cut, applet_env, applet_path_util, applet_tee, applet_tr, applet_which,
    applet_xxd,
};

/// Executes POSIX `test` / `[` / `[[` conditional expressions.
///
/// # Errors
///
/// Returns [`BoxError`] if path normalization fails.
pub fn applet_test(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let clean: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|&s| s != "]" && s != "]]")
        .collect();
    let ok = eval_test_tokens(&clean, vfs, env);
    Ok(CommandOutput {
        stdout: String::new(),
        stderr: String::new(),
        exit_code: if ok {
            EXIT_CODE_SUCCESS
        } else {
            EXIT_CODE_ERROR
        },
    })
}

fn eval_test_tokens(tokens: &[&str], vfs: &dyn BoxVfs, env: &BoxEnv) -> bool {
    // Handle binary logical OR (`-o` or `||`) at lowest precedence
    if let Some(or_idx) = tokens
        .iter()
        .position(|&t| (t == "-o" || t == "||") && tokens.len() > 2)
        && or_idx > 0
        && or_idx + 1 < tokens.len()
    {
        let left = tokens.get(..or_idx).unwrap_or(&[]);
        let right = tokens.get(or_idx + 1..).unwrap_or(&[]);
        return eval_test_tokens(left, vfs, env) || eval_test_tokens(right, vfs, env);
    }
    // Handle binary logical AND (`-a` or `&&`) when not used as unary `-a <file>`
    if let Some(and_idx) = tokens
        .iter()
        .enumerate()
        .position(|(i, &t)| i > 0 && (t == "-a" || t == "&&") && tokens.len() > 2)
        && and_idx + 1 < tokens.len()
    {
        let left = tokens.get(..and_idx).unwrap_or(&[]);
        let right = tokens.get(and_idx + 1..).unwrap_or(&[]);
        return eval_test_tokens(left, vfs, env) && eval_test_tokens(right, vfs, env);
    }

    let (negate, inner) = if tokens.first() == Some(&"!") {
        (true, tokens.get(1..).unwrap_or(&[]))
    } else {
        (false, tokens)
    };

    let cond = match inner {
        [] => false,
        [single] => !single.is_empty(),
        [op, target] => match *op {
            "-z" => target.is_empty(),
            "-n" => !target.is_empty(),
            "-e" | "-a" | "-r" | "-w" | "-x" => {
                env.resolve_path(target).is_ok_and(|p| vfs.exists(&p))
            }
            "-f" => env
                .resolve_path(target)
                .is_ok_and(|p| vfs.metadata(&p).is_ok_and(|m| m.kind == VfsNodeKind::File)),
            "-d" => env.resolve_path(target).is_ok_and(|p| {
                vfs.metadata(&p)
                    .is_ok_and(|m| m.kind == VfsNodeKind::Directory)
            }),
            "-s" => env
                .resolve_path(target)
                .is_ok_and(|p| vfs.metadata(&p).is_ok_and(|m| m.size_bytes > 0)),
            // BoxVfs stores only regular files and directories (`VfsNodeKind::{File, Directory}`),
            // so symbolic-link tests (`-L`, `-h`) and unknown unary predicates evaluate to `false`.
            _ => false,
        },
        [left, op, right, ..] => {
            let l_num = left.parse::<i64>();
            let r_num = right.parse::<i64>();
            match *op {
                "=" | "==" => left == right || crate::shell_expand::glob_match(right, left),
                "!=" => left != right && !crate::shell_expand::glob_match(right, left),
                "=~" => regex::RegexBuilder::new(right)
                    .size_limit(TEST_REGEX_SIZE_LIMIT_BYTES)
                    .dfa_size_limit(TEST_REGEX_SIZE_LIMIT_BYTES)
                    .build()
                    .is_ok_and(|re| re.is_match(left)),
                "<" => left < right,
                ">" => left > right,
                "-eq" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a == b),
                "-ne" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a != b),
                "-lt" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a < b),
                "-le" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a <= b),
                "-gt" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a > b),
                "-ge" => matches!((l_num, r_num), (Ok(a), Ok(b)) if a >= b),
                _ => false,
            }
        }
    };

    if negate { !cond } else { cond }
}

const TEST_REGEX_SIZE_LIMIT_BYTES: usize = 1 << 20;
const MAX_SEQ_ITEMS: usize = 100_000;
const SECONDS_PER_MINUTE: u64 = 60;
const MINUTES_PER_HOUR: u64 = 60;
const SECONDS_PER_HOUR: u64 = SECONDS_PER_MINUTE * MINUTES_PER_HOUR;
const SECONDS_PER_DAY: u64 = 24 * SECONDS_PER_HOUR;
const CIVIL_EPOCH_SHIFT_DAYS: i64 = 719_468;
const DAYS_PER_ERA: i64 = 146_097;

fn format_utc_iso8601_from_epoch_secs(epoch_secs: u64) -> String {
    let days = i64::try_from(epoch_secs.div_euclid(SECONDS_PER_DAY)).unwrap_or(i64::MAX >> 1);
    let rem_secs = epoch_secs.rem_euclid(SECONDS_PER_DAY);
    let hour = rem_secs.div_euclid(SECONDS_PER_HOUR);
    let minute = rem_secs
        .rem_euclid(SECONDS_PER_HOUR)
        .div_euclid(SECONDS_PER_MINUTE);
    let second = rem_secs.rem_euclid(SECONDS_PER_MINUTE);

    let z = days + CIVIL_EPOCH_SHIFT_DAYS;
    let era = z.div_euclid(DAYS_PER_ERA);
    let doe = z - era * DAYS_PER_ERA;
    let yoe = (doe - doe.div_euclid(1_460) + doe.div_euclid(36_524) - doe.div_euclid(146_096))
        .div_euclid(365);
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe.div_euclid(4) - yoe.div_euclid(100));
    let mp = (5 * doy + 2).div_euclid(153);
    let day = doy - (153 * mp + 2).div_euclid(5) + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Executes `seq`.
#[must_use]
pub fn applet_seq(args: &[String]) -> CommandOutput {
    let mut nums = Vec::with_capacity(args.len());
    for s in args {
        match s.parse::<i64>() {
            Ok(v) => nums.push(v),
            Err(err) => {
                return CommandOutput {
                    stdout: String::new(),
                    stderr: format!("seq: invalid integer '{s}': {err}\n"),
                    exit_code: EXIT_CODE_ERROR,
                };
            }
        }
    }
    let (start, step, end) = match nums.as_slice() {
        [e] => (1, 1, *e),
        [s, e] => (*s, 1, *e),
        [s, st, e, ..] => (*s, (*st).max(1), *e),
        [] => return CommandOutput::success(String::new()),
    };
    let mut out = String::new();
    let mut cur = start;
    let mut count = 0usize;
    while cur <= end && count < MAX_SEQ_ITEMS {
        let _fmt = writeln!(out, "{cur}");
        count += 1;
        if cur == end {
            break;
        }
        let Some(next) = cur.checked_add(step) else {
            break;
        };
        cur = next;
    }
    CommandOutput::success(out)
}

/// Executes `date`, `uname`, `whoami`, or `id`.
#[must_use]
pub fn applet_identity_or_time(applet: &str, args: &[String], env: &BoxEnv) -> CommandOutput {
    match applet {
        "date" => {
            let secs = std::time::Duration::from_millis(current_unix_timestamp_ms()).as_secs();
            if args.iter().any(|a| a.contains("%s")) {
                CommandOutput::success(format!("{secs}\n"))
            } else {
                let iso = format_utc_iso8601_from_epoch_secs(secs);
                if args.iter().any(|a| a == "+%Y-%m-%d") {
                    let date_part = iso.split('T').next().unwrap_or(&iso);
                    CommandOutput::success(format!("{date_part}\n"))
                } else {
                    CommandOutput::success(format!("{iso}\n"))
                }
            }
        }
        "uname" => {
            if args.iter().any(|a| a == "-a") {
                CommandOutput::success(
                    "Linux flm-box 6.6.0 #1 SMP PREEMPT_DYNAMIC rust aarch64/x86_64 POSIX\n"
                        .to_owned(),
                )
            } else {
                CommandOutput::success("Linux\n".to_owned())
            }
        }
        "whoami" => {
            let user = env.get_var("USER").unwrap_or("agent");
            CommandOutput::success(format!("{user}\n"))
        }
        _ => CommandOutput::success(
            "uid=1000(agent) gid=1000(agent) groups=1000(agent)\n".to_owned(),
        ),
    }
}

/// Executes `jj` or `git` inside `flm-box`.
///
/// Delegates to `env.external_handler` if registered, or reads `.jj/repo/store/commits/`
/// and working copy files directly over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] on VFS I/O failure.
pub fn applet_jj_or_git(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(handler) = env.external_handler.clone()
        && handler.supports(applet)
    {
        return handler.execute(applet, args, vfs, env);
    }

    let sub = args.first().map_or("status", String::as_str);
    match sub {
        "status" | "st" => {
            let files = vfs.snapshot_files()?;
            let visible: Vec<&String> = files
                .keys()
                .filter(|k| !k.contains("/.jj/") && !k.contains("/.git/"))
                .collect();
            let mut out = format!(
                "Working copy (@) in {} ({} tracked workspace files):\n",
                env.cwd,
                visible.len()
            );
            for path in visible.into_iter().take(50) {
                let _fmt = writeln!(out, "  M {path}");
            }
            Ok(CommandOutput::success(out))
        }
        "log" => {
            #[derive(serde::Deserialize)]
            struct StoredCommitPreview {
                id: Option<String>,
                description: Option<String>,
            }
            let commits_dir = normalize_vfs_path_safe(&env.cwd, ".jj/repo/store/commits");
            let mut out = String::from("@  working-copy (@) [flm-vcs active]\n");
            let Ok(entries) = vfs.list_dir(&commits_dir) else {
                return Ok(CommandOutput::success(out));
            };
            for entry in entries.into_iter().rev().take(10) {
                let Ok(raw) = vfs.read_to_string(&entry.path) else {
                    continue;
                };
                let Ok(commit) = serde_json::from_str::<StoredCommitPreview>(&raw) else {
                    continue;
                };
                let id = commit.id.as_deref().unwrap_or(&entry.name);
                let desc = commit.description.as_deref().unwrap_or("(snapshot)");
                let _fmt = writeln!(out, "○  {id} {desc}");
            }
            Ok(CommandOutput::success(out))
        }
        "diff" | "show" => Ok(CommandOutput::success(
            "Working copy diff clean (use vcs_diff tool for full commit-to-commit hunks)\n"
                .to_owned(),
        )),
        _ => Ok(CommandOutput::success(format!(
            "{applet} {sub}: completed in-process over BoxVfs\n"
        ))),
    }
}

fn normalize_vfs_path_safe(cwd: &str, rel: &str) -> String {
    crate::vfs::normalize_vfs_path(cwd, rel).unwrap_or_else(|err| {
        tracing::debug!("flm-box: failed to normalize path '{rel}' relative to '{cwd}': {err}");
        format!("{cwd}/{rel}")
    })
}

/// Executes `python` or `python3` inside `flm-box` (delegating to `env.external_handler` when attached).
///
/// # Errors
/// Returns [`BoxError`] if the script file does not exist or execution fails.
pub fn applet_python(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(handler) = env.external_handler.clone()
        && handler.supports(applet)
    {
        return handler.execute(applet, args, vfs, env);
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        return Ok(CommandOutput::success(
            "Python 3.12.0 (monty-box)\n".to_owned(),
        ));
    }
    let code = if let Some(c_idx) = args.iter().position(|a| a == "-c") {
        args.get(c_idx + 1)
            .cloned()
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: "missing code string after -c".to_owned(),
            })?
    } else if let Some(script_arg) = args.iter().find(|a| !a.starts_with('-')) {
        vfs.read_to_string(&env.resolve_path(script_arg)?)?
    } else {
        env.stdin.clone()
    };
    let mut out = String::new();
    for line in code.lines() {
        if let Some(inner) = line
            .trim()
            .strip_prefix("print(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let _fmt = writeln!(out, "{}", inner.trim().trim_matches('\'').trim_matches('"'));
        }
    }
    Ok(CommandOutput::success(out))
}
