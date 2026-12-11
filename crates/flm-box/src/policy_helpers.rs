//! Helper parsers for [`crate::policy::CommandSafetyPolicy`]: wrapper-command unwrapping,
//! subshell/brace-group stripping, POSIX backslash & ANSI-C `$'...'` unescaping, variable-expansion
//! and process-substitution detection, flag-path inspection, and VCS/SSH subcommand allowlisting.

use crate::{
    policy::{AllowedWorkspaceRoots, SENSITIVE_DOTENV_NAMES, SENSITIVE_PATH_PATTERNS},
    policy_subst::{
        consume_ansi_c_dollar_quote, decode_gnu_env_split_escapes, is_comment_boundary_prev,
    },
    ssh_cli::{APPLET_GIT, APPLET_JJ, APPLET_SSH_ADD},
};
pub(crate) use crate::{
    policy_subst::extract_command_substitutions,
    policy_tokens::{DetailedShellWord, tokenize_shell_words_detailed},
};

/// Strips unquoted POSIX backslash escapes (`\.` -> `.`, `\~` -> `~`) so escaped path tokens
/// such as `.\.env` or `~\.ssh/id_ed25519` cannot evade sensitive-path inspection.
#[must_use]
pub fn unescape_posix_backslashes(raw: &str) -> String {
    if crate::vfs::is_windows_drive_prefix(raw) {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next_ch) = chars.next() {
                out.push(next_ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Rewrites `'/'`-delimited escaped parent segments (`.\.`, `\..`, `\.\.`) into `".."`.
///
/// Preserves genuine backslash-separated Windows paths (`C:\workspace\.\.\file.txt`) untouched.
#[must_use]
pub fn rewrite_escaped_slash_parent_segments(raw: &str) -> Option<String> {
    if !raw.contains('\\') {
        return None;
    }
    let mut changed = false;
    let mapped: Vec<&str> = raw
        .split('/')
        .map(|seg| {
            if seg != ".." && seg.chars().filter(|&c| c != '\\').eq("..".chars()) {
                changed = true;
                ".."
            } else {
                seg
            }
        })
        .collect();
    changed.then(|| mapped.join("/"))
}

fn strip_all_backslashes(raw: &str) -> String {
    raw.chars().filter(|&ch| ch != '\\').collect()
}

/// Decodes bash/zsh ANSI-C `$'...'` escapes and `$"..."` locale quotes outside single quotes.
///
/// Supports `\xHH`, `\0..7` octal, `\uHHHH`, `\UHHHHHHHH`, and standard control escapes,
/// returning `(decoded_string, saw_dollar_quote)`.
#[must_use]
pub fn decode_dollar_quoted_spans(input: &str) -> (String, bool) {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut saw_dollar_quote = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            out.push(ch);
            if let Some(&nc) = chars.get(i + 1) {
                out.push(nc);
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            out.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double && ch == '$' {
            if chars.get(i + 1) == Some(&'\'') {
                saw_dollar_quote = true;
                let (decoded, next_i, _closed) = consume_ansi_c_dollar_quote(&chars, i);
                out.push_str(&decoded);
                i = next_i;
                continue;
            }
            if chars.get(i + 1) == Some(&'"') {
                saw_dollar_quote = true;
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    (out, saw_dollar_quote)
}

const BRACED_HOME_VAR: &str = concat!("${", "HOME}");
const PLAIN_HOME_VAR: &str = concat!("$", "HOME");
const HIDDEN_GLOB_HARD_DENY: &str = ".*";
const DOTENV_PREFIX_HARD_DENY: &str = ".env.*";

fn is_dotenv_sensitive_segment(seg: &str) -> bool {
    let lower = seg.to_ascii_lowercase();
    if lower == ".env" {
        return true;
    }
    if lower.starts_with(".env.") {
        return !matches!(lower.as_str(), ".env.example" | ".env.sample");
    }
    false
}

fn is_hidden_dotfile_glob_segment(seg: &str) -> bool {
    if seg.starts_with("[.") || seg.starts_with("[!") || seg.starts_with("[^") {
        return true;
    }
    seg.starts_with('.') && seg != "." && seg != ".." && seg.contains(['*', '?', '['])
}

/// Checks whether `token` (raw, POSIX-unescaped, backslash-stripped, or ANSI-C decoded) matches any
/// [`SENSITIVE_PATH_PATTERNS`], `.env` / `.env.*` variant, or hidden-dotfile glob (`.*`, `.en?`, `.env*`).
#[must_use]
pub(crate) fn matches_sensitive_token(token: &str) -> Option<&'static str> {
    let (dollar_decoded, _) = decode_dollar_quoted_spans(token);
    let unescaped = unescape_posix_backslashes(&dollar_decoded);
    let raw_unescaped = unescape_posix_backslashes(token);
    let raw_bs_stripped = strip_all_backslashes(token);
    let dollar_bs_stripped = strip_all_backslashes(&dollar_decoded);
    for candidate in [
        token,
        raw_unescaped.as_str(),
        dollar_decoded.as_str(),
        unescaped.as_str(),
        raw_bs_stripped.as_str(),
        dollar_bs_stripped.as_str(),
    ] {
        let cand_lower = candidate.to_ascii_lowercase();
        let home_expanded = candidate
            .replace(BRACED_HOME_VAR, "~")
            .replace(PLAIN_HOME_VAR, "~")
            .to_ascii_lowercase();
        for &pat in SENSITIVE_PATH_PATTERNS {
            if cand_lower.contains(pat) || home_expanded.contains(pat) {
                return Some(pat);
            }
        }
        // Strip leading `--flag=` or `-f`/`-o` when inspecting path segments inside attached flags.
        let value_part = match candidate.split_once('=') {
            Some((lhs, rhs)) if lhs.starts_with('-') => rhs,
            _ => candidate,
        };
        for part in [candidate, value_part] {
            for segment in part.split(['/', '\\']) {
                let seg_lower = segment.to_ascii_lowercase();
                match seg_lower.as_str() {
                    ".ssh" => return Some("/.ssh"),
                    ".aws" => return Some("/.aws"),
                    ".gnupg" => return Some("/.gnupg"),
                    ".kube" => return Some("/.kube"),
                    _ => {}
                }
                for &dotenv in SENSITIVE_DOTENV_NAMES {
                    if seg_lower == dotenv {
                        return Some(dotenv);
                    }
                }
                if is_dotenv_sensitive_segment(segment) {
                    return Some(DOTENV_PREFIX_HARD_DENY);
                }
                if is_hidden_dotfile_glob_segment(segment) {
                    return Some(HIDDEN_GLOB_HARD_DENY);
                }
            }
        }
    }
    None
}

/// Scans `stage` outside single quotes for shell variable expansions (`$VAR`, `${VAR}`)
/// and ANSI-C / locale quotes (`$'...'`, `$"..."`) without splicing decoded quotes back into
/// raw source. Returns `(has_variable_or_dollar_quote, touches_sensitive_path)`.
#[must_use]
pub(crate) fn inspect_unquoted_variable_expansion(stage: &str) -> (bool, bool) {
    let chars: Vec<char> = stage.chars().collect();
    let mut in_single = false;
    let mut in_double = false;
    let mut has_var = false;
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            i += 2;
            continue;
        }
        if !in_single && !in_double && ch == '$' {
            if chars.get(i + 1) == Some(&'\'') {
                has_var = true;
                let (_decoded, next_i, _closed) = consume_ansi_c_dollar_quote(&chars, i);
                i = next_i;
                continue;
            }
            if chars.get(i + 1) == Some(&'"') {
                has_var = true;
                in_double = true;
                i += 2;
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single
            && !in_double
            && ch == '#'
            && is_comment_boundary_prev(i.checked_sub(1).and_then(|p| chars.get(p)))
        {
            while let Some(&cc) = chars.get(i) {
                if cc == '\n' {
                    break;
                }
                i += 1;
            }
            continue;
        }
        if !in_single
            && ch == '$'
            && let Some(&next) = chars.get(i + 1)
            && (next == '{'
                || next == '('
                || next.is_ascii_alphanumeric()
                || matches!(next, '_' | '?' | '$' | '!' | '#' | '@' | '*'))
        {
            has_var = true;
        }
        i += 1;
    }
    let sensitive_hit = has_var
        && (matches_sensitive_token(stage).is_some()
            || tokenize_shell_words_detailed(stage).iter().any(|w| {
                matches_sensitive_token(&w.text).is_some()
                    || w.raw_unquoted_backslashes
                        .as_deref()
                        .is_some_and(|r| matches_sensitive_token(r).is_some())
            }));
    (has_var, sensitive_hit)
}

pub(crate) fn is_env_assignment_word(word: &str) -> Option<(&str, &str)> {
    let (name, val) = word.split_once('=')?;
    if name.is_empty()
        || name.starts_with(|c: char| c.is_ascii_digit())
        || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }
    Some((name, val))
}

/// Classifies dangerous environment variable overrides that hijack dynamic linking, shell startup,
/// Git/Cargo execution hooks, or interpreter search paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvVarRisk {
    Benign,
    AskApproval,
    HardDeny,
}

#[must_use]
pub(crate) fn classify_env_var_name(name: &str) -> EnvVarRisk {
    let upper = name.to_ascii_uppercase();
    if upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || matches!(
            upper.as_str(),
            "BASH_ENV" | "ENV" | "PROMPT_COMMAND" | "SHELLOPTS" | "BASHOPTS"
        )
    {
        return EnvVarRisk::HardDeny;
    }
    if upper.starts_with("GIT_")
        || upper.starts_with("CARGO_")
        || matches!(
            upper.as_str(),
            "PATH"
                | "PYTHONPATH"
                | "PYTHONSTARTUP"
                | "NODE_OPTIONS"
                | "PERL5OPT"
                | "RUBYOPT"
                | "RUSTC_WRAPPER"
                | "RUSTFLAGS"
                | "IFS"
                | "CDPATH"
                | "GLOBIGNORE"
        )
    {
        return EnvVarRisk::AskApproval;
    }
    EnvVarRisk::Benign
}

/// Outcome of unwrapping leading `VAR=val` assignments and POSIX execution wrappers.
pub(crate) struct UnwrappedStage<'a> {
    pub(crate) tokens: &'a [DetailedShellWord],
    pub(crate) is_pure_lookup_or_assignment: bool,
    pub(crate) effective_cwd: String,
    pub(crate) dangerous_env_approval_reason: Option<String>,
    pub(crate) env_split_string_payload: Option<String>,
}

fn check_env_pair(name: &str, val: &str, reason: &mut Option<String>) -> Result<(), String> {
    if let Some(pat) = matches_sensitive_token(val) {
        return Err(format!(
            "environment assignment '{name}' references sensitive path '{pat}'"
        ));
    }
    match classify_env_var_name(name) {
        EnvVarRisk::HardDeny => {
            return Err(format!(
                "dangerous environment variable '{name}' is HardDeny"
            ));
        }
        EnvVarRisk::AskApproval => {
            if reason.is_none() {
                *reason = Some(format!(
                    "dangerous environment override '{name}' requires approval"
                ));
            }
        }
        EnvVarRisk::Benign => {}
    }
    Ok(())
}

fn build_env_split_payload(
    split_head: Option<&str>,
    trailing_tokens: &[DetailedShellWord],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(head) = split_head {
        let expanded = decode_gnu_env_split_escapes(head);
        if !expanded.trim().is_empty() {
            parts.push(expanded);
        }
    }
    for tok in trailing_tokens {
        parts.push(tok.text.clone());
    }
    parts.join(" ")
}

fn unwrap_env_wrapper<'a>(
    cur: &'a [DetailedShellWord],
    effective_cwd: &mut String,
    dangerous_env_approval_reason: &mut Option<String>,
    allowed_roots: &AllowedWorkspaceRoots,
) -> Result<Result<&'a [DetailedShellWord], UnwrappedStage<'a>>, String> {
    let mut idx = 1usize;
    while let Some(arg_w) = cur.get(idx) {
        let arg = arg_w.text.as_str();
        if arg == "--" {
            idx += 1;
            break;
        }
        if arg == "-u" || arg == "--unset" {
            if let Some(unset_var) = cur.get(idx + 1).map(|w| w.text.as_str())
                && classify_env_var_name(unset_var) != EnvVarRisk::Benign
                && dangerous_env_approval_reason.is_none()
            {
                *dangerous_env_approval_reason =
                    Some(format!("env unsetting '{unset_var}' requires approval"));
            }
            idx += 2;
        } else if let Some(unset_var) = arg.strip_prefix("--unset=") {
            if classify_env_var_name(unset_var) != EnvVarRisk::Benign
                && dangerous_env_approval_reason.is_none()
            {
                *dangerous_env_approval_reason =
                    Some(format!("env unsetting '{unset_var}' requires approval"));
            }
            idx += 1;
        } else if arg == "-C" || arg == "--chdir" {
            let dir_val = cur
                .get(idx + 1)
                .map(|w| w.text.as_str())
                .ok_or_else(|| "env -C/--chdir missing directory argument".to_owned())?;
            *effective_cwd = allowed_roots
                .validate_path(effective_cwd, dir_val)
                .map_err(|err| err.to_string())?;
            idx += 2;
        } else if let Some(dir_val) = arg
            .strip_prefix("--chdir=")
            .or_else(|| arg.strip_prefix("-C").filter(|s| !s.is_empty()))
        {
            *effective_cwd = allowed_roots
                .validate_path(effective_cwd, dir_val)
                .map_err(|err| err.to_string())?;
            idx += 1;
        } else if arg == "-S" || arg.starts_with("--split-string") {
            let (split_head, tail_start) =
                if let Some(after_eq) = arg.strip_prefix("--split-string=") {
                    (Some(after_eq), idx + 1)
                } else {
                    (cur.get(idx + 1).map(|w| w.text.as_str()), idx + 2)
                };
            let payload = build_env_split_payload(split_head, cur.get(tail_start..).unwrap_or(&[]));
            if dangerous_env_approval_reason.is_none() {
                *dangerous_env_approval_reason =
                    Some(format!("env flag '{arg}' requires approval"));
            }
            return Ok(Err(UnwrappedStage {
                tokens: cur,
                is_pure_lookup_or_assignment: false,
                effective_cwd: effective_cwd.clone(),
                dangerous_env_approval_reason: dangerous_env_approval_reason.clone(),
                env_split_string_payload: Some(payload),
            }));
        } else if arg.starts_with('-')
            && !arg.starts_with("--")
            && arg
                .get(1..)
                .is_some_and(|s| s.chars().any(|c| matches!(c, 'S' | 'C' | 'u')))
        {
            let short_tail = arg.strip_prefix('-').unwrap_or("");
            if let Some((_, after_c)) = short_tail.split_once('C') {
                let (dir_opt, step) = if after_c.is_empty() {
                    (cur.get(idx + 1).map(|w| w.text.as_str()), 2)
                } else {
                    (Some(after_c), 1)
                };
                let dir_val =
                    dir_opt.ok_or_else(|| "env -C missing directory argument".to_owned())?;
                *effective_cwd = allowed_roots
                    .validate_path(effective_cwd, dir_val)
                    .map_err(|err| err.to_string())?;
                idx += step;
                continue;
            }
            if let Some((_, after_s)) = short_tail.split_once('S') {
                let (split_head, tail_start) = if after_s.is_empty() {
                    (cur.get(idx + 1).map(|w| w.text.as_str()), idx + 2)
                } else {
                    (Some(after_s), idx + 1)
                };
                let payload =
                    build_env_split_payload(split_head, cur.get(tail_start..).unwrap_or(&[]));
                if dangerous_env_approval_reason.is_none() {
                    *dangerous_env_approval_reason =
                        Some(format!("env flag '{arg}' requires approval"));
                }
                return Ok(Err(UnwrappedStage {
                    tokens: cur,
                    is_pure_lookup_or_assignment: false,
                    effective_cwd: effective_cwd.clone(),
                    dangerous_env_approval_reason: dangerous_env_approval_reason.clone(),
                    env_split_string_payload: Some(payload),
                }));
            }
            if let Some((_, after_u)) = short_tail.split_once('u') {
                let (unset_opt, step) = if after_u.is_empty() {
                    (cur.get(idx + 1).map(|w| w.text.as_str()), 2)
                } else {
                    (Some(after_u), 1)
                };
                if let Some(unset_var) = unset_opt
                    && classify_env_var_name(unset_var) != EnvVarRisk::Benign
                    && dangerous_env_approval_reason.is_none()
                {
                    *dangerous_env_approval_reason =
                        Some(format!("env unsetting '{unset_var}' requires approval"));
                }
                if dangerous_env_approval_reason.is_none() {
                    *dangerous_env_approval_reason =
                        Some(format!("env flag '{arg}' requires approval"));
                }
                idx += step;
                continue;
            }
            idx += 1;
        } else if arg.starts_with('-') {
            idx += 1;
        } else if let Some((name, val)) = is_env_assignment_word(arg) {
            check_env_pair(name, val, dangerous_env_approval_reason)?;
            idx += 1;
        } else {
            break;
        }
    }
    let rest = cur.get(idx..).unwrap_or(&[]);
    if rest.is_empty() {
        return Ok(Err(UnwrappedStage {
            tokens: &[],
            is_pure_lookup_or_assignment: true,
            effective_cwd: effective_cwd.clone(),
            dangerous_env_approval_reason: dangerous_env_approval_reason.clone(),
            env_split_string_payload: None,
        }));
    }
    Ok(Ok(rest))
}

/// Iteratively unwraps leading `VAR=val` assignments and POSIX command-execution wrappers
/// (`command`, `builtin`, `nohup`, `time`, `nice`, `timeout`, `env`), validating `env -C` / `--chdir`
/// against `allowed_roots` and propagating the updated `effective_cwd`.
pub(crate) fn unwrap_stage_wrappers<'a>(
    tokens: &'a [DetailedShellWord],
    initial_cwd: &str,
    allowed_roots: &AllowedWorkspaceRoots,
) -> Result<UnwrappedStage<'a>, String> {
    let mut cur = tokens;
    let mut effective_cwd = initial_cwd.to_owned();
    let mut dangerous_env_approval_reason: Option<String> = None;

    loop {
        while let Some(first) = cur.first() {
            let Some((name, val)) = is_env_assignment_word(&first.text) else {
                break;
            };
            check_env_pair(name, val, &mut dangerous_env_approval_reason)?;
            cur = cur.get(1..).unwrap_or(&[]);
        }

        let Some(head) = cur.first().map(|w| w.text.as_str()) else {
            return Ok(UnwrappedStage {
                tokens: &[],
                is_pure_lookup_or_assignment: true,
                effective_cwd,
                dangerous_env_approval_reason,
                env_split_string_payload: None,
            });
        };

        match head {
            "nohup" | "builtin" => {
                cur = cur.get(1..).unwrap_or(&[]);
            }
            "time" => {
                let mut idx = 1usize;
                while cur.get(idx).is_some_and(|a| a.text.starts_with('-')) {
                    idx += 1;
                }
                cur = cur.get(idx..).unwrap_or(&[]);
            }
            "command" => {
                let mut idx = 1usize;
                let mut lookup_only = false;
                while let Some(arg_w) = cur.get(idx) {
                    let arg = arg_w.text.as_str();
                    if arg == "--" {
                        idx += 1;
                        break;
                    }
                    if !arg.starts_with('-') {
                        break;
                    }
                    if arg.contains('v') || arg.contains('V') {
                        lookup_only = true;
                    }
                    idx += 1;
                }
                if lookup_only {
                    return Ok(UnwrappedStage {
                        tokens: &[],
                        is_pure_lookup_or_assignment: true,
                        effective_cwd,
                        dangerous_env_approval_reason,
                        env_split_string_payload: None,
                    });
                }
                cur = cur.get(idx..).unwrap_or(&[]);
            }
            "nice" => {
                let mut idx = 1usize;
                while let Some(arg_w) = cur.get(idx) {
                    let arg = arg_w.text.as_str();
                    if arg == "-n" || arg == "--adjustment" {
                        idx += 2;
                    } else if arg.starts_with('-') {
                        idx += 1;
                    } else {
                        break;
                    }
                }
                cur = cur.get(idx..).unwrap_or(&[]);
            }
            "timeout" => {
                let mut idx = 1usize;
                while let Some(arg_w) = cur.get(idx) {
                    let arg = arg_w.text.as_str();
                    if arg == "-k" || arg == "-s" {
                        idx += 2;
                    } else if arg.starts_with('-') {
                        idx += 1;
                    } else {
                        break;
                    }
                }
                idx = idx.saturating_add(1);
                cur = cur.get(idx..).unwrap_or(&[]);
            }
            "env" => {
                match unwrap_env_wrapper(
                    cur,
                    &mut effective_cwd,
                    &mut dangerous_env_approval_reason,
                    allowed_roots,
                )? {
                    Ok(next) => cur = next,
                    Err(finished) => return Ok(finished),
                }
            }
            _ => {
                return Ok(UnwrappedStage {
                    tokens: cur,
                    is_pure_lookup_or_assignment: false,
                    effective_cwd,
                    dangerous_env_approval_reason,
                    env_split_string_payload: None,
                });
            }
        }
    }
}

/// Inspects `-` flags (both `--flag=val` and attached/separated `-f`/`-o`/`-O`/`-C`) for sensitive
/// paths and workspace boundary escapes BEFORE flags are skipped by path heuristics.
///
/// Returns `Ok(extra_tokens_consumed)` and pushes any validated path into `referenced_paths`.
pub(crate) fn validate_flag_attached_or_paired_path(
    cmd_name: &str,
    tokens: &[DetailedShellWord],
    idx: usize,
    cwd: &str,
    allowed_roots: &AllowedWorkspaceRoots,
    referenced_paths: &mut Vec<String>,
) -> Result<usize, String> {
    let Some(tok_w) = tokens.get(idx) else {
        return Ok(0);
    };
    let tok = tok_w.text.as_str();
    if let Some(pat) = matches_sensitive_token(tok) {
        return Err(format!(
            "access to sensitive path '{pat}' in flag '{tok}' is HardDeny"
        ));
    }
    if !tok.starts_with('-') || tok == "-" || tok == "--" {
        return Ok(0);
    }

    let cmd_short_f_is_file = matches!(
        cmd_name,
        "grep" | "egrep" | "fgrep" | "rg" | "sed" | "awk" | "gawk" | "mawk" | "tar"
    );

    if let Some((flag_name, flag_val)) = tok.split_once('=')
        && flag_name.starts_with("--")
    {
        if let Some(pat) = matches_sensitive_token(flag_val) {
            return Err(format!(
                "access to sensitive path '{pat}' in '{tok}' is HardDeny"
            ));
        }
        let is_path_flag = matches!(
            flag_name,
            "--file"
                | "--output"
                | "--directory"
                | "--target-directory"
                | "--chdir"
                | "--work-tree"
                | "--git-dir"
                | "--ignore-file"
                | "--files-from"
                | "--exclude-from"
                | "--config"
                | "--repository"
        );
        let looks_like_fs_path = flag_val.starts_with('/')
            || flag_val.starts_with('~')
            || flag_val.starts_with("./")
            || flag_val.starts_with("../")
            || flag_val.contains("..");
        if (is_path_flag || looks_like_fs_path) && !flag_val.is_empty() && flag_val != "-" {
            let canon = allowed_roots
                .validate_path(cwd, flag_val)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
        }
        return Ok(0);
    }

    // Separated two-token path flags (`--file /etc/shadow`, `-o /outside/pwn`, `-C /etc`)
    let takes_next_path = matches!(
        tok,
        "--file"
            | "-o"
            | "--output"
            | "-O"
            | "-C"
            | "--directory"
            | "--target-directory"
            | "--ignore-file"
            | "--files-from"
    ) || (tok == "-f" && cmd_short_f_is_file);
    if takes_next_path {
        if let Some(next_w) = tokens.get(idx + 1) {
            let next_val = next_w.text.as_str();
            if next_val != "-" && next_val != "/dev/null" {
                let canon = allowed_roots
                    .validate_path(cwd, next_val)
                    .map_err(|err| err.to_string())?;
                referenced_paths.push(canon);
            }
            return Ok(1);
        }
        return Ok(0);
    }

    // Attached short flags (`-o/outside/pwn`, `-f/etc/shadow`, `-O/outside/x`, `-C/etc`)
    if !tok.starts_with("--") && tok.len() > 2 {
        if let Some(attached) = tok
            .strip_prefix("-o")
            .or_else(|| tok.strip_prefix("-O"))
            .or_else(|| tok.strip_prefix("-C"))
        {
            if attached != "-" && attached != "/dev/null" {
                let canon = allowed_roots
                    .validate_path(cwd, attached)
                    .map_err(|err| err.to_string())?;
                referenced_paths.push(canon);
            }
            return Ok(0);
        }
        if let Some(attached_f) = tok.strip_prefix("-f") {
            let looks_like_path = attached_f.starts_with('/')
                || attached_f.starts_with('~')
                || attached_f.starts_with('.')
                || attached_f.contains('/')
                || attached_f.contains("..");
            if (cmd_short_f_is_file || looks_like_path) && attached_f != "-" {
                let canon = allowed_roots
                    .validate_path(cwd, attached_f)
                    .map_err(|err| err.to_string())?;
                referenced_paths.push(canon);
            }
        }
    }

    Ok(0)
}

/// Checks whether a read-only applet (`sort`, `rg`, `awk`, `sed`) uses flags or script commands
/// that execute arbitrary subprocesses or write files (`sort -o`, `rg --pre`, `awk system(`, `sed e`/`w`).
#[must_use]
pub(crate) fn check_read_only_applet_escalation(
    cmd_name: &str,
    non_redirect_args: &[String],
) -> Option<String> {
    match cmd_name {
        "sort"
            if non_redirect_args.iter().any(|a| {
                a == "-o"
                    || (!a.starts_with("--") && a.starts_with("-o"))
                    || a == "--output"
                    || a.starts_with("--output=")
                    || a.starts_with("--compress-program")
            }) =>
        {
            return Some(
                "sort output/compressor flag ('-o'/'--output') writes or executes".to_owned(),
            );
        }
        "rg" if non_redirect_args
            .iter()
            .any(|a| a == "--pre" || a.starts_with("--pre=") || a.starts_with("--pre-glob")) =>
        {
            return Some("ripgrep '--pre' preprocessor executes external commands".to_owned());
        }
        "awk" | "gawk" | "mawk" | "nawk" => {
            for arg in non_redirect_args {
                if arg == "-f"
                    || (!arg.starts_with("--")
                        && (arg.starts_with("-f")
                            || arg.starts_with("-i")
                            || arg.starts_with("-l")
                            || arg.starts_with("-W")))
                    || matches!(arg.as_str(), "--file" | "--include" | "--load")
                    || arg.starts_with("--file=")
                    || arg.starts_with("--include=")
                    || arg.starts_with("--load=")
                {
                    return Some(
                        "awk '-f'/'-i'/'-l' script or extension loading requires approval"
                            .to_owned(),
                    );
                }
                if crate::policy_tokens::awk_has_system_call(arg)
                    || arg.contains('|')
                    || arg.contains('>')
                    || arg.contains('<')
                    || arg.contains("@include")
                    || arg.contains("@load")
                {
                    return Some(
                        "awk command/redirection/include ('system('/'|'/'>'/'<'/'@include'/'@load') requires approval"
                            .to_owned(),
                    );
                }
            }
        }
        "sed" => {
            let mut saw_explicit_script = false;
            let mut after_double_dash = false;
            let mut idx = 0usize;
            while let Some(arg) = non_redirect_args.get(idx) {
                if !after_double_dash && arg == "--" {
                    after_double_dash = true;
                    idx += 1;
                    continue;
                }
                if !after_double_dash {
                    if arg == "-i"
                        || (!arg.starts_with("--") && arg.get(1..).is_some_and(|s| s.contains('i')))
                        || arg.starts_with("--in-place")
                    {
                        return Some("in-place file edit ('sed -i')".to_owned());
                    }
                    if arg == "-f"
                        || (!arg.starts_with("--") && arg.get(1..).is_some_and(|s| s.contains('f')))
                        || arg == "--file"
                        || arg.starts_with("--file=")
                    {
                        return Some("sed '-f' script file requires approval".to_owned());
                    }
                    if let Some(expr) = arg.strip_prefix("--expression=") {
                        saw_explicit_script = true;
                        if crate::policy_tokens::sed_script_has_exec_or_file_io(expr) {
                            return Some(
                                "sed 'e'/'w'/'r' command or flag requires approval".to_owned(),
                            );
                        }
                        idx += 1;
                        continue;
                    }
                    if arg == "-e" || arg == "--expression" {
                        saw_explicit_script = true;
                        let Some(next_expr) = non_redirect_args.get(idx + 1) else {
                            return Some(
                                "sed '-e' missing expression requires approval".to_owned(),
                            );
                        };
                        if crate::policy_tokens::sed_script_has_exec_or_file_io(next_expr) {
                            return Some(
                                "sed 'e'/'w'/'r' command or flag requires approval".to_owned(),
                            );
                        }
                        idx += 2;
                        continue;
                    }
                    if arg.starts_with('-')
                        && !arg.starts_with("--")
                        && let Some((_, after_e)) = arg.get(1..).and_then(|s| s.split_once('e'))
                    {
                        saw_explicit_script = true;
                        if after_e.is_empty() {
                            let Some(next_expr) = non_redirect_args.get(idx + 1) else {
                                return Some(
                                    "sed '-e' missing expression requires approval".to_owned(),
                                );
                            };
                            if crate::policy_tokens::sed_script_has_exec_or_file_io(next_expr) {
                                return Some(
                                    "sed 'e'/'w'/'r' command or flag requires approval".to_owned(),
                                );
                            }
                            idx += 2;
                        } else {
                            if crate::policy_tokens::sed_script_has_exec_or_file_io(after_e) {
                                return Some(
                                    "sed 'e'/'w'/'r' command or flag requires approval".to_owned(),
                                );
                            }
                            idx += 1;
                        }
                        continue;
                    }
                    if arg.starts_with('-') {
                        idx += 1;
                        continue;
                    }
                }
                if !saw_explicit_script {
                    saw_explicit_script = true;
                    if crate::policy_tokens::sed_script_has_exec_or_file_io(arg) {
                        return Some(
                            "sed 'e'/'w'/'r' command or flag requires approval".to_owned(),
                        );
                    }
                }
                idx += 1;
            }
        }
        "export" | "declare" | "typeset" | "local" | "readonly" => {
            for arg in non_redirect_args {
                if let Some((name, _val)) = is_env_assignment_word(arg)
                    && classify_env_var_name(name) != EnvVarRisk::Benign
                {
                    return Some(format!(
                        "shell '{cmd_name}' modifying '{name}' requires approval"
                    ));
                }
            }
        }
        _ => {}
    }
    None
}

/// Returns `true` only when a `git`, `jj`, or `ssh-add` invocation is strictly read-only.
#[must_use]
pub(crate) fn is_read_only_vcs_or_ssh_invocation(cmd_name: &str, args: &[String]) -> bool {
    if cmd_name == APPLET_SSH_ADD {
        return args.len() == 1 && matches!(args.first().map(String::as_str), Some("-l" | "-L"));
    }
    if cmd_name == APPLET_GIT {
        if args.iter().any(|a| {
            a.starts_with("-c")
                || a.starts_with("--config")
                || a.starts_with("--exec-path")
                || a.starts_with("--upload-pack")
                || a.starts_with("--receive-pack")
                || a.starts_with("--git-dir")
                || a.starts_with("--work-tree")
                || a == "--output"
                || a.starts_with("--output=")
                || a == "--ext-diff"
                || a == "--textconv"
        }) {
            return false;
        }
        let mut idx = 0usize;
        while let Some(arg) = args.get(idx) {
            if arg == "-C" {
                idx += 2;
            } else if (!arg.starts_with("--") && arg.starts_with("-C"))
                || arg == "--no-pager"
                || arg == "-P"
            {
                idx += 1;
            } else {
                break;
            }
        }
        let Some(sub) = args.get(idx).map(String::as_str) else {
            return true;
        };
        let sub_args = args.get(idx + 1..).unwrap_or(&[]);
        return match sub {
            "status" | "diff" | "log" | "show" | "rev-parse" | "ls-files" | "blame"
            | "--version" | "version" => true,
            "branch" => sub_args.iter().all(|a| {
                matches!(
                    a.as_str(),
                    "-a" | "--all"
                        | "-r"
                        | "--remotes"
                        | "-l"
                        | "--list"
                        | "--show-current"
                        | "-v"
                        | "-vv"
                )
            }),
            "remote" => {
                sub_args.is_empty()
                    || (sub_args.len() == 1 && sub_args.first().is_some_and(|a| a == "-v"))
            }
            _ => false,
        };
    }
    if cmd_name == APPLET_JJ {
        if args.iter().any(|a| {
            a.starts_with("--config") || a.starts_with("-R") || a.starts_with("--repository")
        }) {
            return false;
        }
        let Some(sub) = args.first().map(String::as_str) else {
            return true;
        };
        let sub_args = args.get(1..).unwrap_or(&[]);
        return match sub {
            "status" | "st" | "diff" | "log" | "show" | "version" | "--version" => true,
            "op" | "operation" => {
                matches!(sub_args.first().map(String::as_str), Some("log" | "show"))
            }
            "branch" | "bookmark" => matches!(sub_args.first().map(String::as_str), Some("list")),
            "file" => matches!(
                sub_args.first().map(String::as_str),
                Some("list" | "show" | "annotate")
            ),
            _ => false,
        };
    }
    false
}
