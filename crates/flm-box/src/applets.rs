//! Pure-Rust cross-platform POSIX applets and pipeline evaluator (`execute_pipeline`).
//!
//! Adapted from upstream `quinnjr/armybox` by Pegasus Heavy Industries (`MIT OR Apache-2.0`)
//! to run 100% in-process over [`BoxVfs`] and [`BoxEnv`] with `#![forbid(unsafe_code)]`.

pub use crate::applets_fs::{
    TarArchiveEntry, applet_cp, applet_curl, applet_find, applet_ls, applet_mkdir, applet_mv,
    applet_rm, applet_sort, applet_tar, applet_touch, applet_uniq, applet_wc, applet_wget,
    applet_xargs, parse_decimal_usize,
};
use crate::{
    policy::{CommandSafetyPolicy, UserApprovalBroker},
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR},
};

/// Default line count for `head` and `tail` when `-n` is omitted.
pub const DEFAULT_HEAD_TAIL_LINES: usize = 10;
/// Magic header identifying serialized virtual tar archives in `BoxVfs`.
pub const VIRTUAL_TAR_MAGIC: &str = "FLM_BOX_TAR_V1\n";

/// Executes a POSIX shell pipeline (`|`, `>`, `>>`, `<`, `;`, `&&`) after verifying authorization
/// through [`CommandSafetyPolicy`] and [`UserApprovalBroker`].
///
/// # Errors
///
/// Returns [`BoxError`] if safety policy validation fails, user approval is denied, or an applet errors.
pub fn execute_pipeline_with_policy(
    pipeline_cmd: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
    policy: &CommandSafetyPolicy,
    broker: &dyn UserApprovalBroker,
) -> Result<CommandOutput, BoxError> {
    let _tier = policy.authorize_command(&env.cwd, pipeline_cmd, broker)?;
    execute_pipeline(pipeline_cmd, vfs, env)
}

/// Evaluates a POSIX shell command or multi-stage pipeline (`cat ... | grep ... | sed ... | awk ...`)
/// over `vfs` and `env`.
///
/// # Errors
///
/// Returns [`BoxError`] if any applet stage encounters an invalid argument or VFS I/O failure.
pub fn execute_pipeline(
    pipeline_cmd: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(early) = try_handle_job_or_heredoc_prefix(pipeline_cmd, vfs, env) {
        return early;
    }

    let sequences = crate::shell_eval::split_compound_aware_chains(pipeline_cmd);
    let mut final_output = CommandOutput::success(String::new());
    let mut accumulated_stdout = String::new();
    let mut accumulated_stderr = String::new();
    let mut errexit = false;

    for (seq_idx, (chain_op, expr)) in sequences.iter().enumerate() {
        if crate::shell_eval::has_active_flow_signal(env) {
            if let Some(sig) = env
                .get_var(crate::shell_eval::SHELL_FLOW_SIGNAL_VAR)
                .map(ToOwned::to_owned)
                && let Some(code_str) = sig.strip_prefix("exit:")
            {
                env.vars.remove(crate::shell_eval::SHELL_FLOW_SIGNAL_VAR);
                final_output.exit_code = code_str.parse::<i32>().unwrap_or(EXIT_CODE_ERROR);
                env.last_exit_code = final_output.exit_code;
            }
            break;
        }
        if *chain_op == crate::shell_eval::ShellChainOp::AndThen && !final_output.is_success() {
            continue;
        }
        if *chain_op == crate::shell_eval::ShellChainOp::OrElse && final_output.is_success() {
            continue;
        }
        let has_or_else_followup = sequences
            .get(seq_idx + 1)
            .is_some_and(|(next_op, _)| *next_op == crate::shell_eval::ShellChainOp::OrElse);

        if expr == "set -e" || expr == "set -eo pipefail" {
            errexit = true;
            continue;
        }
        if expr == "set +e" {
            errexit = false;
            continue;
        }

        let stage_res = match crate::shell_eval::try_execute_compound_statement(expr, vfs, env) {
            Ok(Some(compound_out)) => Ok(compound_out),
            Ok(None) => execute_single_pipeline(expr, vfs, env, has_or_else_followup),
            Err(err) => Err(err),
        };
        let out = stage_res?;
        if !out.stdout.is_empty() {
            accumulated_stdout.push_str(&out.stdout);
        }
        if !out.stderr.is_empty() {
            accumulated_stderr.push_str(&out.stderr);
        }
        final_output = out;
        env.last_exit_code = final_output.exit_code;
        if errexit && !final_output.is_success() && !has_or_else_followup {
            break;
        }
    }

    let (capped_stdout, _, _) =
        crate::applets_rg::elide_middle_output(&accumulated_stdout, env.max_output_bytes);
    let (capped_stderr, _, _) =
        crate::applets_rg::elide_middle_output(&accumulated_stderr, env.max_output_bytes);

    Ok(CommandOutput {
        stdout: capped_stdout,
        stderr: capped_stderr,
        exit_code: final_output.exit_code,
    })
}

fn try_handle_job_or_heredoc_prefix(
    pipeline_cmd: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Option<Result<CommandOutput, BoxError>> {
    let trimmed_bg = pipeline_cmd.trim();
    if (trimmed_bg == "\x1a" || trimmed_bg.eq_ignore_ascii_case("ctrl+z"))
        && let Some(stopped) = env.jobs.suspend_foreground_or_latest(None)
    {
        return Some(Ok(CommandOutput::success(format!(
            "[{}]+  Stopped                 {}\n",
            stopped.job_id, stopped.command
        ))));
    }
    if trimmed_bg.ends_with('&') && !trimmed_bg.ends_with("&&") {
        let fg_cmd = trimmed_bg.trim_end_matches('&').trim().to_owned();
        if !fg_cmd.is_empty() {
            let bg_out = match execute_pipeline(&fg_cmd, vfs, env) {
                Ok(o) => o,
                Err(e) => return Some(Err(e)),
            };
            let (job_id, pid) = env.jobs.spawn_job(
                fg_cmd,
                crate::jobs::ShellJobState::Running,
                bg_out.stdout,
                bg_out.stderr,
            );
            return Some(Ok(CommandOutput::success(format!("[{job_id}] {pid}\n"))));
        }
    }
    env.jobs.set_foreground_command(trimmed_bg);
    let heredoc = crate::shell_expand::extract_heredoc_if_present(pipeline_cmd)?;
    let mut hd_env = env.clone();
    let resolved_stdin = if heredoc.expand_vars {
        let sub = match expand_command_substitutions(&heredoc.stdin_payload, vfs, &mut hd_env) {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        crate::shell_expand::expand_env_vars_mut(&sub, &mut hd_env)
    } else {
        heredoc.stdin_payload
    };
    env.stdin = resolved_stdin;
    let res = execute_pipeline(&heredoc.cleaned_command, vfs, env);
    env.stdin.clear();
    Some(res)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StderrRedirect {
    Stdout,
    Null,
    File { path: String, append: bool },
}

#[derive(Debug)]
struct ParsedStage {
    applet: String,
    args: Vec<String>,
    stdin_redirect: Option<String>,
    stdout_redirect: Option<(String, bool)>,
    stdout_to_null: bool,
    stderr_redirect: Option<StderrRedirect>,
}

fn parse_stage_redirections(
    stage_str: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<ParsedStage, BoxError> {
    let raw_words = crate::shell_expand::tokenize_shell_words_with_quotes(stage_str);
    let mut expanded_words = Vec::with_capacity(raw_words.len());
    for mut word in raw_words {
        let allow_redirect = word.has_unquoted_redirect_prefix();
        if !word.single_quoted {
            word.text = crate::shell_expand::expand_env_vars_mut(&word.text, env);
        }
        expanded_words.push((word, allow_redirect));
    }
    let raw_tokens =
        crate::shell_expand::expand_vfs_globs_for_stage_words(expanded_words, vfs, env);
    let Some(first) = raw_tokens.first() else {
        return Err(BoxError::InvalidArgument {
            applet: "sh".to_owned(),
            detail: "empty pipeline stage".to_owned(),
        });
    };
    let mut stage = ParsedStage {
        applet: first.text.clone(),
        args: Vec::new(),
        stdin_redirect: None,
        stdout_redirect: None,
        stdout_to_null: false,
        stderr_redirect: None,
    };
    let mut idx = 1usize;

    while let Some(tok) = raw_tokens.get(idx) {
        if let Some(step) = apply_stage_redirect_token(&raw_tokens, idx, &mut stage)? {
            idx += step;
        } else {
            stage.args.push(tok.text.clone());
            idx += 1;
        }
    }

    Ok(stage)
}

fn apply_stage_redirect_token(
    raw_tokens: &[crate::shell_expand::ExpandedShellToken],
    idx: usize,
    stage: &mut ParsedStage,
) -> Result<Option<usize>, BoxError> {
    let Some(token) = raw_tokens.get(idx) else {
        return Ok(None);
    };
    if !token.allow_redirect {
        return Ok(None);
    }
    let tok = token.text.as_str();
    if tok == "2>&1" {
        stage.stderr_redirect = Some(StderrRedirect::Stdout);
        return Ok(Some(1));
    }
    if tok == "2>/dev/null" || tok == "2>>/dev/null" {
        stage.stderr_redirect = Some(StderrRedirect::Null);
        return Ok(Some(1));
    }
    if tok == ">/dev/null" || tok == "1>/dev/null" || tok == ">>/dev/null" {
        stage.stdout_to_null = true;
        return Ok(Some(1));
    }
    if tok == "&>/dev/null" || tok == ">&/dev/null" {
        stage.stdout_to_null = true;
        stage.stderr_redirect = Some(StderrRedirect::Null);
        return Ok(Some(1));
    }
    if tok == "2>" || tok == "2>>" {
        let append = tok == "2>>";
        let target = raw_tokens
            .get(idx + 1)
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: stage.applet.clone(),
                detail: "missing target path after '2>' redirection".to_owned(),
            })?;
        stage.stderr_redirect = Some(if target.text == "/dev/null" {
            StderrRedirect::Null
        } else {
            StderrRedirect::File {
                path: target.text.clone(),
                append,
            }
        });
        return Ok(Some(2));
    }
    if let Some(target) = tok.strip_prefix("2>>").or_else(|| tok.strip_prefix("2>")) {
        stage.stderr_redirect = Some(if target == "/dev/null" {
            StderrRedirect::Null
        } else {
            StderrRedirect::File {
                path: target.to_owned(),
                append: tok.starts_with("2>>"),
            }
        });
        return Ok(Some(1));
    }
    if tok == ">" || tok == ">>" || tok == "1>" || tok == "1>>" {
        let append = tok.ends_with(">>");
        let target = raw_tokens
            .get(idx + 1)
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: stage.applet.clone(),
                detail: "missing target path after redirection operator".to_owned(),
            })?;
        if target.text == "/dev/null" {
            stage.stdout_to_null = true;
        } else {
            stage.stdout_redirect = Some((target.text.clone(), append));
        }
        return Ok(Some(2));
    }
    if let Some((target, append)) = tok
        .strip_prefix("1>>")
        .or_else(|| tok.strip_prefix(">>"))
        .map(|t| (t, true))
        .or_else(|| {
            tok.strip_prefix("1>")
                .or_else(|| tok.strip_prefix('>'))
                .map(|t| (t, false))
        })
        && !target.is_empty()
    {
        if target == "/dev/null" {
            stage.stdout_to_null = true;
        } else {
            stage.stdout_redirect = Some((target.to_owned(), append));
        }
        return Ok(Some(1));
    }
    if tok == "<" {
        let source = raw_tokens
            .get(idx + 1)
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: stage.applet.clone(),
                detail: "missing source path after '<' operator".to_owned(),
            })?;
        stage.stdin_redirect = Some(source.text.clone());
        return Ok(Some(2));
    }
    if let Some(source) = tok.strip_prefix('<')
        && !source.is_empty()
    {
        stage.stdin_redirect = Some(source.to_owned());
        return Ok(Some(1));
    }
    Ok(None)
}

fn is_bare_var_assignment(token: &str) -> Option<(&str, &str)> {
    let (key, val) = token.split_once('=')?;
    if key.is_empty()
        || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        || key.chars().next().is_some_and(|c| c.is_ascii_digit())
    {
        return None;
    }
    Some((key, val))
}

pub(crate) fn expand_command_substitutions(
    raw: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<String, BoxError> {
    if !raw.contains("$(") {
        return Ok(raw.to_owned());
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut in_single_quote = false;
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            in_single_quote = !in_single_quote;
            out.push(ch);
            continue;
        }
        if !in_single_quote && ch == '$' && chars.peek() == Some(&'(') {
            let _open_paren = chars.next();
            let mut depth = 1usize;
            let mut sub_cmd = String::new();
            for inner in chars.by_ref() {
                if inner == '(' {
                    depth = depth.saturating_add(1);
                    sub_cmd.push(inner);
                } else if inner == ')' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                    sub_cmd.push(inner);
                } else {
                    sub_cmd.push(inner);
                }
            }
            if depth == 0 && !sub_cmd.trim().is_empty() {
                if sub_cmd.starts_with('(') && sub_cmd.ends_with(')') {
                    let inner_sub = expand_command_substitutions(&sub_cmd, vfs, env)?;
                    out.push_str("$(");
                    out.push_str(&inner_sub);
                    out.push(')');
                } else {
                    let mut sub_env = env.clone();
                    let res = execute_pipeline(&sub_cmd, vfs, &mut sub_env)?;
                    env.last_exit_code = res.exit_code;
                    out.push_str(res.stdout.trim_end_matches(['\r', '\n']));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn try_execute_standalone_var_assignment(
    raw_stage: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<bool, BoxError> {
    let trimmed = raw_stage.trim();
    let Some((key, rhs_raw)) = is_bare_var_assignment(trimmed) else {
        return Ok(false);
    };
    // Ensure there are no unquoted spaces after RHS (otherwise it is `VAR=val cmd args...`)
    let mut in_single = false;
    let mut in_double = false;
    let mut paren_depth = 0usize;
    let mut brace_depth = 0usize;
    let chars: Vec<char> = rhs_raw.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            i += 2;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single {
            if ch == '$' && chars.get(i + 1) == Some(&'(') {
                paren_depth = paren_depth.saturating_add(1);
                i += 2;
                continue;
            }
            if ch == '$' && chars.get(i + 1) == Some(&'{') {
                brace_depth = brace_depth.saturating_add(1);
                i += 2;
                continue;
            }
            if ch == '(' && paren_depth > 0 {
                paren_depth = paren_depth.saturating_add(1);
            } else if ch == ')' && paren_depth > 0 {
                paren_depth = paren_depth.saturating_sub(1);
            } else if ch == '{' && brace_depth > 0 {
                brace_depth = brace_depth.saturating_add(1);
            } else if ch == '}' && brace_depth > 0 {
                brace_depth = brace_depth.saturating_sub(1);
            } else if !in_double && paren_depth == 0 && brace_depth == 0 && ch.is_whitespace() {
                return Ok(false);
            }
        }
        i += 1;
    }

    let val = if let Some(inner) = rhs_raw
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        inner.to_owned()
    } else {
        let unquoted = rhs_raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(rhs_raw);
        let sub_expanded = expand_command_substitutions(unquoted, vfs, env)?;
        crate::shell_expand::expand_env_vars_mut(&sub_expanded, env)
    };
    env.set_var(key, &val);
    Ok(true)
}

fn execute_single_pipeline(
    pipeline_str: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
    recover_errors: bool,
) -> Result<CommandOutput, BoxError> {
    let stages = crate::shell_eval::split_compound_aware_pipe_stages(pipeline_str);
    let stage_count = stages.len();
    let mut current_stdin = env.stdin.clone();
    let mut last_out = CommandOutput::success(String::new());

    for stage_raw in stages {
        let stage_without_herestring = if let Some((cleaned, hs_payload)) =
            crate::shell_expand::extract_herestring_from_stage(&stage_raw)
        {
            let sub_hs = expand_command_substitutions(&hs_payload, vfs, env)?;
            current_stdin = crate::shell_expand::expand_env_vars_mut(&sub_hs, env);
            cleaned
        } else {
            stage_raw
        };
        if stage_count == 1
            && try_execute_standalone_var_assignment(&stage_without_herestring, vfs, env)?
        {
            last_out = CommandOutput::success(String::new());
            continue;
        }
        let mut compound_stage_env = env.clone();
        compound_stage_env.stdin.clone_from(&current_stdin);
        if let Some(compound_out) = crate::shell_eval::try_execute_compound_statement(
            &stage_without_herestring,
            vfs,
            &mut compound_stage_env,
        )? {
            if stage_count == 1 {
                env.cwd = compound_stage_env.cwd;
                env.vars = compound_stage_env.vars;
            }
            env.last_exit_code = compound_out.exit_code;
            current_stdin.clone_from(&compound_out.stdout);
            last_out = compound_out;
            continue;
        }

        let stage_expanded = expand_command_substitutions(&stage_without_herestring, vfs, env)?;
        let parsed = parse_stage_redirections(&stage_expanded, vfs, env)?;
        if parsed.args.is_empty()
            && let Some((k, v)) = is_bare_var_assignment(&parsed.applet)
        {
            env.set_var(k, v);
            last_out = CommandOutput::success(String::new());
            continue;
        }

        if let Some(in_file) = &parsed.stdin_redirect {
            let resolved = env.resolve_path(in_file)?;
            current_stdin = vfs.read_to_string(&resolved)?;
        }
        let mut stage_env = env.clone();
        stage_env.stdin.clone_from(&current_stdin);

        let suppress_errors = recover_errors || parsed.stderr_redirect.is_some();
        let mut out = match execute_applet(&parsed.applet, &parsed.args, vfs, &mut stage_env) {
            Ok(res) => res,
            Err(
                err @ (BoxError::SafetyPolicyViolation { .. }
                | BoxError::ApprovalDenied { .. }
                | BoxError::PermissionDenied { .. }),
            ) => return Err(err),
            Err(err)
                if suppress_errors
                    || matches!(
                        err,
                        BoxError::PathNotFound { .. }
                            | BoxError::NotADirectory { .. }
                            | BoxError::IsADirectory { .. }
                    ) =>
            {
                CommandOutput {
                    stdout: String::new(),
                    stderr: format!("{err}\n"),
                    exit_code: EXIT_CODE_ERROR,
                }
            }
            Err(err) => return Err(err),
        };
        env.cwd = stage_env.cwd;
        env.vars = stage_env.vars;

        apply_stage_output_redirections(parsed, &mut out, vfs, env)?;
        current_stdin.clone_from(&out.stdout);
        last_out = out;
    }

    Ok(last_out)
}

fn apply_stage_output_redirections(
    parsed: ParsedStage,
    out: &mut CommandOutput,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<(), BoxError> {
    match parsed.stderr_redirect {
        Some(StderrRedirect::Stdout) if !out.stderr.is_empty() => {
            if !out.stdout.is_empty() && !out.stdout.ends_with('\n') {
                out.stdout.push('\n');
            }
            out.stdout.push_str(&out.stderr);
            out.stderr.clear();
        }
        Some(StderrRedirect::Stdout) | None => {}
        Some(StderrRedirect::Null) => out.stderr.clear(),
        Some(StderrRedirect::File { path, append }) => {
            let resolved = env.resolve_path(&path)?;
            if append {
                vfs.append_file(&resolved, out.stderr.as_bytes())?;
            } else {
                vfs.write_file(&resolved, out.stderr.as_bytes())?;
            }
            out.stderr.clear();
        }
    }

    if parsed.stdout_to_null {
        out.stdout.clear();
    } else if let Some((out_file, append)) = parsed.stdout_redirect {
        let resolved = env.resolve_path(&out_file)?;
        if append {
            vfs.append_file(&resolved, out.stdout.as_bytes())?;
        } else {
            vfs.write_file(&resolved, out.stdout.as_bytes())?;
        }
        out.stdout.clear();
    }
    Ok(())
}

/// Dispatches a single POSIX applet (`rg`, `grep`, `fd`, `sed`, `awk`, `find`, `jq`, `tree`, `jj`, `python3`, etc.)
/// against `vfs` and `env`.
///
/// # Errors
///
/// Returns [`BoxError`] if the applet name is unknown, arguments are malformed, or VFS I/O fails.
pub fn execute_applet(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if !env.is_applet_enabled(applet) {
        return Err(BoxError::PermissionDenied {
            path: applet.to_owned(),
            reason: format!(
                "applet '{applet}' is disabled in {:?} mode (sandboxed={})",
                env.platform_profile, env.sandboxed
            ),
        });
    }
    if args.iter().any(|a| a == "--help" || a == "-h")
        && crate::man_pages::lookup_man_page(applet).is_some()
    {
        return Ok(crate::man_pages::execute_man_or_help(
            "man",
            &[applet.to_owned()],
        ));
    }
    match applet {
        "man" | "help" => Ok(crate::man_pages::execute_man_or_help(applet, args)),
        "jobs" | "fg" | "bg" | "kill" => {
            Ok(crate::jobs::execute_job_control_applet(applet, args, env))
        }
        "cat" => applet_cat(args, vfs, env),
        "rg" => crate::applets_rg::applet_rg(args, vfs, env),
        "grep" => crate::applets_rg::applet_grep_enhanced(args, vfs, env),
        "fd" | "fdfind" => crate::applets_rg::applet_fd(args, vfs, env),
        "sed" => applet_sed(args, vfs, env),
        "awk" => applet_awk(args, vfs, env),
        "find" => applet_find(args, vfs, env),
        "diff" => applet_diff(args, vfs, env),
        "patch" => applet_patch(args, vfs, env),
        "head" => applet_head_or_tail(args, vfs, env, true),
        "tail" => applet_head_or_tail(args, vfs, env, false),
        "wc" => applet_wc(args, vfs, env),
        "sort" => applet_sort(args, vfs, env),
        "uniq" => applet_uniq(args, vfs, env),
        "ls" => applet_ls(args, vfs, env),
        "cp" => applet_cp(args, vfs, env),
        "mv" => applet_mv(args, vfs, env),
        "rm" => applet_rm(args, vfs, env),
        "mkdir" => applet_mkdir(args, vfs, env),
        "touch" => applet_touch(args, vfs, env),
        "tar" => applet_tar(args, vfs, env),
        "xargs" => applet_xargs(args, vfs, env),
        "wget" => applet_wget(args, vfs, env),
        "curl" => applet_curl(args, vfs, env),
        other => {
            if let Some(res) = execute_unix_or_ssh_applet(other, args, vfs, env) {
                return res;
            }
            if let Some(res) = execute_shell_builtin_applet(other, args, vfs, env) {
                return res;
            }
            execute_fallback_applet(other, args, vfs, env)
        }
    }
}

fn execute_unix_or_ssh_applet(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Option<Result<CommandOutput, BoxError>> {
    let res = match applet {
        "jq" => crate::applets_unix::applet_jq(args, vfs, env),
        "tree" => crate::applets_unix::applet_tree(args, vfs, env),
        "sha256sum" | "shasum" => crate::applets_unix::applet_sha256sum(args, vfs, env),
        "stat" => crate::applets_unix::applet_stat(args, vfs, env),
        "du" => crate::applets_unix::applet_du(args, vfs, env),
        "cut" => crate::applets_unix::applet_cut(args, vfs, env),
        "tr" => crate::applets_unix::applet_tr(args, env),
        "tee" => crate::applets_unix::applet_tee(args, vfs, env),
        "basename" | "dirname" | "realpath" => {
            crate::applets_unix::applet_path_util(applet, args, env)
        }
        "env" | "printenv" => Ok(crate::applets_unix::applet_env(args, env)),
        "which" => Ok(crate::applets_unix::applet_which(args)),
        "base64" => crate::applets_unix::applet_base64(args, vfs, env),
        "xxd" | "hexdump" => crate::applets_unix::applet_xxd(args, vfs, env),
        "test" | "[" => crate::applets_unix::applet_test(args, vfs, env),
        "seq" => Ok(crate::applets_unix::applet_seq(args)),
        "date" | "uname" | "whoami" | "id" => Ok(crate::applets_unix::applet_identity_or_time(
            applet, args, env,
        )),
        crate::ssh_cli::APPLET_JJ | crate::ssh_cli::APPLET_GIT => {
            crate::applets_unix::applet_jj_or_git(applet, args, vfs, env)
        }
        crate::ssh_cli::APPLET_SSH
        | crate::ssh_cli::APPLET_SSH_ADD
        | crate::ssh_cli::APPLET_SSH_KEYGEN => {
            crate::ssh_cli::applet_ssh_cli(applet, args, vfs, env)
        }
        "python" | "python3" => crate::applets_unix::applet_python(applet, args, vfs, env),
        _ => return None,
    };
    Some(res)
}

fn execute_shell_builtin_applet(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Option<Result<CommandOutput, BoxError>> {
    if let Some(ext_res) = crate::shell_eval::execute_extended_shell_builtin(applet, args, vfs, env)
    {
        return Some(ext_res);
    }
    let res = match applet {
        "export" => {
            for arg in args {
                if let Some((k, v)) = arg.split_once('=') {
                    env.set_var(k, v);
                }
            }
            Ok(CommandOutput::success(String::new()))
        }
        "cd" => {
            let target_raw = args.first().map_or_else(
                || env.get_var("HOME").unwrap_or("/workspace"),
                String::as_str,
            );
            let resolved = match env.resolve_path(target_raw) {
                Ok(r) => r,
                Err(err) => return Some(Err(err)),
            };
            let meta = match vfs.metadata(&resolved) {
                Ok(m) => m,
                Err(err) => return Some(Err(err)),
            };
            if meta.kind != crate::vfs::VfsNodeKind::Directory {
                return Some(Err(BoxError::NotADirectory { path: resolved }));
            }
            env.cwd.clone_from(&resolved);
            env.set_var("PWD", &resolved);
            Ok(CommandOutput::success(String::new()))
        }
        "echo" => {
            if args.first().map(String::as_str) == Some("-n") {
                Ok(CommandOutput::success(
                    args.get(1..).unwrap_or(&[]).join(" "),
                ))
            } else {
                Ok(CommandOutput::success(format!("{}\n", args.join(" "))))
            }
        }
        "pwd" => Ok(CommandOutput::success(format!("{}\n", env.cwd))),
        "true" => Ok(CommandOutput::success(String::new())),
        "false" => Ok(CommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: EXIT_CODE_ERROR,
        }),
        "sh" | "bash" => execute_shell_applet(applet, args, vfs, env),
        _ => return None,
    };
    Some(res)
}

fn execute_shell_applet(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(cmd_idx) = args.iter().position(|a| a == "-c") {
        let script = args
            .get(cmd_idx + 1)
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: "missing script argument after -c".to_owned(),
            })?;
        execute_pipeline(script, vfs, env)
    } else if let Some(script_file) = args.iter().find(|a| !a.starts_with('-')) {
        let resolved = env.resolve_path(script_file)?;
        let script = vfs.read_to_string(&resolved)?;
        execute_pipeline(&script, vfs, env)
    } else if !env.stdin.trim().is_empty() {
        let script = env.stdin.clone();
        env.stdin.clear();
        execute_pipeline(&script, vfs, env)
    } else {
        Err(BoxError::InvalidArgument {
            applet: applet.to_owned(),
            detail: "expected -c <script> or <script.sh>".to_owned(),
        })
    }
}

fn execute_fallback_applet(
    other: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(fn_res) = crate::shell_eval::try_invoke_shell_function(other, args, vfs, env) {
        return fn_res;
    }
    if crate::applets_agent::AGENT_EXTRA_APPLETS.contains(&other) {
        return crate::applets_agent::execute_agent_applet(other, args, vfs, env);
    }
    if let Some(handler) = env.external_handler.clone()
        && handler.supports(other)
    {
        return handler.execute(other, args, vfs, env);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if !env.sandboxed {
        return crate::applets_agent::execute_unsandboxed_host_binary(other, args, env);
    }
    Err(BoxError::InvalidArgument {
        applet: other.to_owned(),
        detail: format!("unsupported POSIX applet '{other}'"),
    })
}

pub(crate) fn read_input_or_files(
    file_args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<String, BoxError> {
    if file_args.is_empty()
        || (file_args.len() == 1 && file_args.first().map(String::as_str) == Some("-"))
    {
        return Ok(env.stdin.clone());
    }
    let mut combined = String::new();
    for raw in file_args {
        let resolved = env.resolve_path(raw)?;
        let content = vfs.read_to_string(&resolved)?;
        combined.push_str(&content);
    }
    Ok(combined)
}

fn applet_cat(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-') || *a == "-")
        .cloned()
        .collect();
    let text = read_input_or_files(&files, vfs, env)?;
    let (capped, _, _) = crate::applets_rg::elide_middle_output(&text, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

use crate::applets_fs::applet_head_or_tail;
pub use crate::applets_text::{
    applet_awk, applet_diff, applet_patch, applet_sed, generate_unified_diff,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::InMemoryBoxVfs;

    #[test]
    fn quoted_and_expanded_redirect_tokens_stay_literal_while_unquoted_redirs_work() {
        let vfs = InMemoryBoxVfs::new("/");
        let mut env = BoxEnv::new("/");

        let sq = execute_pipeline("echo '<|im_start|>system<|im_end|>'", &vfs, &mut env)
            .expect("single-quoted < must stay literal");
        assert_eq!(sq.stdout, "<|im_start|>system<|im_end|>\n");

        let dq = execute_pipeline("echo \">not_a_file\" \"2>&1\"", &vfs, &mut env)
            .expect("double-quoted > and 2>&1 must stay literal");
        assert_eq!(dq.stdout, ">not_a_file 2>&1\n");

        let esc = execute_pipeline("echo \\<literal_in \\>literal_out", &vfs, &mut env)
            .expect("backslash-escaped redirects must stay literal");
        assert_eq!(esc.stdout, "<literal_in >literal_out\n");

        env.set_var("DELIM", "<missing>");
        let expanded = execute_pipeline("echo $DELIM", &vfs, &mut env)
            .expect("var-expanded < must not trigger stdin redirect");
        assert_eq!(expanded.stdout, "<missing>\n");

        let write_out = execute_pipeline("echo hello >\"quoted out.txt\"", &vfs, &mut env)
            .expect("unquoted > with quoted filename must redirect stdout");
        assert_eq!(write_out.stdout, "");

        let read_in = execute_pipeline("cat <\"quoted out.txt\"", &vfs, &mut env)
            .expect("unquoted < with quoted filename must redirect stdin");
        assert_eq!(read_in.stdout, "hello\n");
    }
}
