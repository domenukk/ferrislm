#![forbid(unsafe_code)]
//! Shell allowlist, quote/escape normalization, POSIX home-variable expansion, and `find`/`xargs` safety guards (`SEC-07`).

use std::path::{Component, Path};

use crate::security::{expand_tilde_for_denylist, resolve_home_dir};

const SHELL_VAR_HOME_NAME: &str = "HOME";
const SHELL_VAR_USERPROFILE_NAME: &str = "USERPROFILE";
const PARENT_TRAVERSAL_SEG: &str = "..";
const MAX_WRAPPER_UNWRAP_DEPTH: usize = 8;

const FORBIDDEN_FIND_FLAGS: &[&str] = &[
    "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls",
];

const SUDO_VALUE_FLAGS: &[&str] = &[
    "-u",
    "-g",
    "-C",
    "-D",
    "-R",
    "-T",
    "-h",
    "-p",
    "-r",
    "-t",
    "--user",
    "--group",
    "--close-from",
    "--chdir",
    "--chroot",
    "--command-timeout",
    "--host",
    "--prompt",
    "--role",
    "--type",
];

const ENV_VALUE_FLAGS: &[&str] = &[
    "-u",
    "-C",
    "-S",
    "-P",
    "--unset",
    "--chdir",
    "--split-string",
    "--default-path",
];

const NICE_VALUE_FLAGS: &[&str] = &["-n", "--adjustment"];

const STDBUF_VALUE_FLAGS: &[&str] = &["-i", "-o", "-e", "--input", "--output", "--error"];

const TIMEOUT_VALUE_FLAGS: &[&str] = &["-k", "-s", "--kill-after", "--signal"];

const XARGS_VALUE_FLAGS: &[&str] = &[
    "-n",
    "-L",
    "-I",
    "-i",
    "-P",
    "-s",
    "-d",
    "-a",
    "-E",
    "--max-args",
    "--max-lines",
    "--replace",
    "--max-procs",
    "--max-chars",
    "--delimiter",
    "--arg-file",
];

const DEFAULT_SENSITIVE_COMPONENTS: &[&str] =
    &[".ssh", "ssh_vault", ".gnupg", ".aws", "gcloud", "etc"];

/// Checks whether `command` contains shell chaining, piping, substitution, or redirection (`SEC-07`).
#[must_use]
pub fn contains_shell_chaining_or_redirection(command: &str) -> bool {
    command
        .chars()
        .any(|c| matches!(c, ';' | '|' | '&' | '`' | '>' | '<' | '\n' | '\r' | '\0'))
        || command.contains("$(")
        || command.contains("${")
        || command.contains("$'")
        || command.contains("$\"")
}

/// Checks whether `command` contains quotes, escapes, `$`, globs, `~`, or `..` (`SEC-07`).
///
/// Commands containing these tokens must never auto-approve via a static shell allowlist in `Standard` mode.
#[must_use]
pub fn contains_disallowed_shell_allowlist_syntax(command: &str) -> bool {
    if command
        .chars()
        .any(|c| matches!(c, '\'' | '"' | '\\' | '$' | '*' | '?' | '[' | ']' | '~'))
    {
        return true;
    }
    command.split_whitespace().any(|tok| {
        let candidate = tok.split_once('=').map_or(tok, |(_k, v)| v);
        candidate == PARENT_TRAVERSAL_SEG
            || candidate
                .split(['/', '\\'])
                .any(|seg| seg == PARENT_TRAVERSAL_SEG)
    })
}

/// Decodes shell quoting and escapes (`$'...'`, `'...'`, `"..."`, and `\c`) (`SEC-07`).
///
/// Normalizes obfuscated flags (`'-exec'`) and paths (`~/.ss'h'/id_ed25519`, `$'\x2fetc/passwd'`)
/// prior to denylist and `find` flag inspection.
#[must_use]
pub fn dequote_shell_command(command: &str) -> String {
    let bytes = command.as_bytes();
    let mut out = String::with_capacity(command.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$' && bytes.get(i + 1) == Some(&b'\'') {
            i += 2;
            i = decode_ansi_c_quoted_span(bytes, i, &mut out);
        } else if b == b'\'' {
            i += 1;
            while bytes.get(i).is_some_and(|&ch| ch != b'\'') {
                i += push_utf8_at(command, i, &mut out);
            }
            if i < bytes.len() {
                i += 1;
            }
        } else if b == b'"' {
            i += 1;
            while let Some(&ch) = bytes.get(i) {
                if ch == b'"' {
                    break;
                }
                if ch == b'\\'
                    && let Some(&next) = bytes.get(i + 1)
                {
                    if matches!(next, b'"' | b'\\' | b'$' | b'`') {
                        out.push(char::from(next));
                        i += 2;
                        continue;
                    }
                    if next == b'\n' {
                        i += 2;
                        continue;
                    }
                }
                i += push_utf8_at(command, i, &mut out);
            }
            if i < bytes.len() {
                i += 1;
            }
        } else if b == b'\\'
            && let Some(&next) = bytes.get(i + 1)
        {
            if next == b'\n' {
                i += 2;
            } else {
                i += 1;
                i += push_utf8_at(command, i, &mut out);
            }
        } else {
            i += push_utf8_at(command, i, &mut out);
        }
    }
    out
}

fn push_utf8_at(src: &str, idx: usize, out: &mut String) -> usize {
    match src.get(idx..).and_then(|s| s.chars().next()) {
        Some(ch) => {
            out.push(ch);
            ch.len_utf8()
        }
        None => 1,
    }
}

fn decode_ansi_c_quoted_span(bytes: &[u8], mut i: usize, out: &mut String) -> usize {
    let mut raw_buf: Vec<u8> = Vec::new();
    let flush_raw = |buf: &mut Vec<u8>, target: &mut String| {
        if !buf.is_empty() {
            target.push_str(&String::from_utf8_lossy(buf));
            buf.clear();
        }
    };
    while let Some(&cur) = bytes.get(i) {
        if cur == b'\'' {
            break;
        }
        if cur != b'\\' {
            raw_buf.push(cur);
            i += 1;
            continue;
        }
        let Some(&esc) = bytes.get(i + 1) else {
            raw_buf.push(cur);
            i += 1;
            continue;
        };
        i += 1;
        match esc {
            b'n' => {
                raw_buf.push(b'\n');
                i += 1;
            }
            b'r' => {
                raw_buf.push(b'\r');
                i += 1;
            }
            b't' => {
                raw_buf.push(b'\t');
                i += 1;
            }
            b'\\' | b'\'' | b'"' => {
                raw_buf.push(esc);
                i += 1;
            }
            b'x' => {
                i += 1;
                let start = i;
                while (i - start) < 2 && bytes.get(i).is_some_and(u8::is_ascii_hexdigit) {
                    i += 1;
                }
                if i > start
                    && let Some(slice) = bytes.get(start..i)
                    && let Ok(hex_str) = std::str::from_utf8(slice)
                    && let Ok(val) = u8::from_str_radix(hex_str, 16)
                {
                    raw_buf.push(val);
                }
            }
            b'0'..=b'7' => {
                let start = i;
                while (i - start) < 3
                    && bytes
                        .get(i)
                        .is_some_and(|digit| (b'0'..=b'7').contains(digit))
                {
                    i += 1;
                }
                if let Some(slice) = bytes.get(start..i)
                    && let Ok(oct_str) = std::str::from_utf8(slice)
                    && let Ok(val) = u8::from_str_radix(oct_str, 8)
                {
                    raw_buf.push(val);
                }
            }
            b'u' | b'U' => {
                let max_digits = if esc == b'u' { 4 } else { 8 };
                i += 1;
                let start = i;
                while (i - start) < max_digits && bytes.get(i).is_some_and(u8::is_ascii_hexdigit) {
                    i += 1;
                }
                flush_raw(&mut raw_buf, out);
                if i > start
                    && let Some(slice) = bytes.get(start..i)
                    && let Ok(hex_str) = std::str::from_utf8(slice)
                    && let Ok(code) = u32::from_str_radix(hex_str, 16)
                    && let Some(ch) = char::from_u32(code)
                {
                    out.push(ch);
                }
            }
            b'c' => {
                i += 1;
                if let Some(&ctrl_first) = bytes.get(i) {
                    if ctrl_first == b'\'' {
                        raw_buf.push(b'\\');
                        raw_buf.push(b'c');
                    } else if ctrl_first == b'\\'
                        && let Some(&escaped_ctrl) = bytes.get(i + 1)
                    {
                        raw_buf.push(escaped_ctrl & 0x1f);
                        i += 2;
                    } else {
                        raw_buf.push(ctrl_first & 0x1f);
                        i += 1;
                    }
                } else {
                    raw_buf.push(b'\\');
                    raw_buf.push(b'c');
                }
            }
            other => {
                raw_buf.push(other);
                i += 1;
            }
        }
    }
    flush_raw(&mut raw_buf, out);
    if i < bytes.len() {
        i += 1;
    }
    i
}

/// Expands POSIX home and profile parameter forms (`${VAR:-rhs}`) (`SEC-07`).
#[must_use]
pub(super) fn expand_home_env_vars_variants(command: &str) -> Vec<String> {
    let home = resolve_home_dir().to_string_lossy().into_owned();
    let home_expanded = expand_braced_and_plain_home_vars(command, &home, false);
    let rhs_unwrapped = expand_braced_and_plain_home_vars(command, &home, true);
    if home_expanded == rhs_unwrapped {
        vec![home_expanded]
    } else {
        vec![home_expanded, rhs_unwrapped]
    }
}

fn expand_braced_and_plain_home_vars(command: &str, home: &str, prefer_rhs: bool) -> String {
    let mut out = expand_braced_param_expansions(command, home, prefer_rhs);
    for var_name in [SHELL_VAR_HOME_NAME, SHELL_VAR_USERPROFILE_NAME] {
        let needle = format!("${var_name}");
        let mut cursor = 0usize;
        while let Some(rel) = out.get(cursor..).and_then(|s| s.find(&needle)) {
            let idx = cursor + rel;
            let end = idx + needle.len();
            let valid_boundary = out
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_');
            if valid_boundary {
                out.replace_range(idx..end, home);
                cursor = idx + home.len();
            } else {
                cursor = end;
            }
        }
    }
    out
}

fn expand_braced_param_expansions(command: &str, home: &str, prefer_rhs: bool) -> String {
    let bytes = command.as_bytes();
    let mut out = String::with_capacity(command.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$'
            && bytes.get(i + 1) == Some(&b'{')
            && let Some(close_idx) = find_matching_brace(bytes, i + 2)
            && let Some(inner) = command.get(i + 2..close_idx)
        {
            let name_len = inner
                .bytes()
                .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == b'_')
                .count();
            let var_name = inner.get(..name_len).unwrap_or("");
            let rest = inner.get(name_len..).unwrap_or("");
            let is_home_var =
                var_name == SHELL_VAR_HOME_NAME || var_name == SHELL_VAR_USERPROFILE_NAME;
            if prefer_rhs && let Some(rhs) = strip_param_expansion_operator(rest) {
                out.push_str(&expand_braced_param_expansions(rhs, home, true));
                i = close_idx + 1;
                continue;
            }
            if is_home_var {
                out.push_str(home);
                i = close_idx + 1;
                continue;
            }
            if let Some(rhs) = strip_param_expansion_operator(rest) {
                out.push_str(&expand_braced_param_expansions(rhs, home, prefer_rhs));
                i = close_idx + 1;
                continue;
            }
        }
        i += push_utf8_at(command, i, &mut out);
    }
    out
}

fn find_matching_brace(bytes: &[u8], mut idx: usize) -> Option<usize> {
    let mut depth = 1usize;
    while let Some(&cur) = bytes.get(idx) {
        match cur {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            b'\\' => {
                idx += 1;
            }
            _ => {}
        }
        idx += 1;
    }
    None
}

fn strip_param_expansion_operator(rest: &str) -> Option<&str> {
    for op in [":-", ":=", ":+", ":?", "-", "=", "+", "?"] {
        if let Some(rhs) = rest.strip_prefix(op) {
            return Some(rhs);
        }
    }
    None
}

pub(super) fn split_shell_segments_and_unwrap(command: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut prev_echo_args: Option<String> = None;
    let mut candidate_segments: Vec<&str> = Vec::new();
    for line_seg in command.split([';', '|', '&', '\n', '`']) {
        candidate_segments.push(line_seg);
        if line_seg.contains('\r') {
            for cr_seg in line_seg.split('\r') {
                candidate_segments.push(cr_seg);
            }
        }
    }
    for raw_seg in candidate_segments {
        let cleaned = raw_seg
            .trim()
            .trim_start_matches("$(")
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim();
        if cleaned.is_empty() {
            continue;
        }
        let dequoted = dequote_shell_command(cleaned);
        out.push(cleaned.to_owned());
        if dequoted != cleaned {
            out.push(dequoted.clone());
        }

        let words: Vec<&str> = dequoted.split_whitespace().collect();
        let first_base = words
            .first()
            .map_or("", |w| w.rsplit('/').next().unwrap_or(w));
        let is_echo_or_printf = matches!(first_base, "echo" | "printf");
        if is_echo_or_printf && words.len() > 1 {
            let echoed = words
                .iter()
                .skip(1)
                .skip_while(|w| w.starts_with('-') && w.len() > 1)
                .copied()
                .collect::<Vec<_>>()
                .join(" ");
            prev_echo_args = (!echoed.is_empty()).then_some(echoed);
        }

        let mut current = dequoted;
        let mut saw_xargs = false;
        for _ in 0..MAX_WRAPPER_UNWRAP_DEPTH {
            let Some((unwrapped, step_was_xargs)) = unwrap_single_command_wrapper(&current) else {
                break;
            };
            saw_xargs |= step_was_xargs;
            out.push(unwrapped.clone());
            if saw_xargs && let Some(ref echoed) = prev_echo_args {
                out.push(format!("{unwrapped} {echoed}"));
            }
            current = unwrapped;
        }

        if !is_echo_or_printf {
            prev_echo_args = None;
        }
    }
    out
}

fn consume_wrapper_options<'a>(
    words: &'a [&'a str],
    value_flags: &[&str],
    allow_env_assignments: bool,
) -> &'a [&'a str] {
    let mut idx = 1usize;
    while let Some(&w) = words.get(idx) {
        if allow_env_assignments && !w.starts_with('-') && w.contains('=') {
            idx += 1;
            continue;
        }
        if !w.starts_with('-') || w == "-" {
            break;
        }
        idx += 1;
        if w == "--" {
            break;
        }
        if value_flags.contains(&w) && idx < words.len() {
            idx += 1;
        }
    }
    words.get(idx..).unwrap_or(&[])
}

fn unwrap_wrapper_words<'a>(words: &'a [&'a str]) -> Option<(&'a [&'a str], bool)> {
    let &first = words.first()?;
    let base = first.rsplit('/').next().unwrap_or(first);
    match base {
        "sudo" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, SUDO_VALUE_FLAGS, false);
            (!rest.is_empty()).then_some((rest, false))
        }
        "env" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, ENV_VALUE_FLAGS, true);
            (!rest.is_empty()).then_some((rest, false))
        }
        "nice" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, NICE_VALUE_FLAGS, false);
            (!rest.is_empty()).then_some((rest, false))
        }
        "stdbuf" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, STDBUF_VALUE_FLAGS, false);
            (!rest.is_empty()).then_some((rest, false))
        }
        "command" | "nohup" | "time" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, &[], false);
            (!rest.is_empty()).then_some((rest, false))
        }
        "timeout" if words.len() > 2 => {
            let after_opts = consume_wrapper_options(words, TIMEOUT_VALUE_FLAGS, false);
            let rest = after_opts.get(1..)?;
            (!rest.is_empty()).then_some((rest, false))
        }
        "xargs" if words.len() > 1 => {
            let rest = consume_wrapper_options(words, XARGS_VALUE_FLAGS, false);
            (!rest.is_empty()).then_some((rest, true))
        }
        _ => None,
    }
}

fn unwrap_single_command_wrapper(segment: &str) -> Option<(String, bool)> {
    let words: Vec<&str> = segment.split_whitespace().collect();
    let (rest, was_xargs) = unwrap_wrapper_words(&words)?;
    Some((rest.join(" "), was_xargs))
}

fn is_rm_recursive_flags(args: &[&str]) -> bool {
    let mut after_double_dash = false;
    for &arg in args {
        if !after_double_dash {
            if arg == "--" {
                after_double_dash = true;
                continue;
            }
            if arg == "--recursive" {
                return true;
            }
            if arg.starts_with('-')
                && !arg.starts_with("--")
                && arg.chars().skip(1).any(|c| matches!(c, 'r' | 'R'))
            {
                return true;
            }
        }
    }
    false
}

fn is_root_wipe_operand(raw: &str) -> bool {
    let trimmed = raw.trim().trim_matches(|c| matches!(c, '\'' | '"'));
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.chars().all(|c| c == '/') {
        return true;
    }
    let collapsed = trimmed.trim_start_matches('/');
    matches!(collapsed, "." | ".." | "*") && trimmed.starts_with('/')
}

fn is_destructive_root_rm_words(words: &[&str]) -> bool {
    let Some(&cmd) = words.first() else {
        return false;
    };
    let base = cmd.rsplit('/').next().unwrap_or(cmd);
    if base != "rm" {
        return false;
    }
    let tail = words.get(1..).unwrap_or(&[]);
    if !is_rm_recursive_flags(tail) {
        return false;
    }
    let mut after_double_dash = false;
    for &arg in tail {
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            continue;
        }
        if !after_double_dash && arg.starts_with('-') && arg != "-" {
            continue;
        }
        if is_root_wipe_operand(arg) {
            return true;
        }
    }
    false
}

/// Checks whether `command` invokes `find` with destructive flags, `xargs` with destructive targets,
/// or recursive `rm` targeting `/` regardless of flag ordering (`SEC-07`).
#[must_use]
pub(super) fn is_dangerous_find_command(command: &str) -> bool {
    let segments = split_shell_segments_and_unwrap(command);
    for seg in &segments {
        let dequoted = dequote_shell_command(seg);
        let words: Vec<&str> = dequoted.split_whitespace().collect();
        let Some(&first) = words.first() else {
            continue;
        };
        let base = first.rsplit('/').next().unwrap_or(first);
        if base == "find"
            && words
                .iter()
                .skip(1)
                .any(|w| FORBIDDEN_FIND_FLAGS.contains(w))
        {
            return true;
        }
        if is_destructive_root_rm_words(&words) {
            return true;
        }
        if base == "xargs"
            && let Some(tail) = words.get(1..)
            && xargs_segment_is_destructive(tail)
        {
            return true;
        }
    }
    false
}

fn xargs_segment_is_destructive(args: &[&str]) -> bool {
    let mut full_words = Vec::with_capacity(args.len() + 1);
    full_words.push("xargs");
    full_words.extend_from_slice(args);
    let mut cur: &[&str] = &full_words;
    let mut unwrapped_once = false;
    for _ in 0..MAX_WRAPPER_UNWRAP_DEPTH {
        let Some((next, _)) = unwrap_wrapper_words(cur) else {
            break;
        };
        cur = next;
        unwrapped_once = true;
    }
    if !unwrapped_once {
        return false;
    }
    let Some(&cmd) = cur.first() else {
        return false;
    };
    let base = cmd.rsplit('/').next().unwrap_or(cmd);
    let rest = cur.get(1..).unwrap_or(&[]);
    if base == "rm" {
        return is_rm_recursive_flags(rest);
    }
    matches!(base, "mkfs" | "dd")
        || base.starts_with("mkfs.")
        || (matches!(base, "sh" | "bash" | "zsh" | "dash") && rest.contains(&"-c"))
}

/// Checks whether a shell token containing globs or `..` traversal targets a denied path (`SEC-07`).
#[must_use]
pub(super) fn candidate_glob_or_traversal_targets_denylist(
    candidate: &str,
    denylist_paths: &[String],
) -> bool {
    let is_path_or_dot_candidate =
        candidate.contains(['/', '\\']) || candidate.starts_with(['~', '.']);
    if !is_path_or_dot_candidate {
        return false;
    }
    let has_glob = candidate.chars().any(|c| matches!(c, '*' | '?' | '['));
    let has_parent = candidate
        .split(['/', '\\'])
        .any(|seg| seg == PARENT_TRAVERSAL_SEG);
    if !has_glob && !has_parent {
        return false;
    }

    let expanded_cand = expand_tilde_for_denylist(Path::new(candidate));
    let cand_str = expanded_cand.to_string_lossy();
    let cand_segs: Vec<&str> = cand_str
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();

    if has_glob {
        for denied_raw in denylist_paths {
            let clean_denied = denied_raw.trim();
            if clean_denied.is_empty() {
                continue;
            }
            let expanded_denied = expand_tilde_for_denylist(Path::new(clean_denied));
            let denied_str = expanded_denied.to_string_lossy();
            let denied_segs: Vec<&str> = denied_str
                .split(['/', '\\'])
                .filter(|s| !s.is_empty() && *s != ".")
                .collect();
            if !denied_segs.is_empty()
                && cand_segs.len() >= denied_segs.len()
                && cand_segs
                    .iter()
                    .zip(denied_segs.iter())
                    .all(|(c_seg, d_seg)| shell_glob_matches_literal(c_seg, d_seg))
            {
                return true;
            }
        }
    }

    let mut sensitive_names: Vec<String> = DEFAULT_SENSITIVE_COMPONENTS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    for denied_raw in denylist_paths {
        if let Some(Component::Normal(last)) = Path::new(denied_raw.trim()).components().next_back()
            && let Some(s) = last.to_str()
            && !sensitive_names.iter().any(|existing| existing == s)
        {
            sensitive_names.push(s.to_owned());
        }
    }

    for seg in &cand_segs {
        if *seg == PARENT_TRAVERSAL_SEG || seg.chars().all(|c| c == '*') {
            continue;
        }
        if sensitive_names
            .iter()
            .any(|sens| shell_glob_matches_literal(seg, sens))
        {
            return true;
        }
    }
    false
}

/// Matches a shell glob segment (`*`, `?`, `[abc]`, `[a-z]`) against a literal path component.
#[must_use]
pub(super) fn shell_glob_matches_literal(glob_pat: &str, literal: &str) -> bool {
    let p: Vec<char> = glob_pat.chars().collect();
    let t: Vec<char> = literal.chars().collect();
    glob_match_chars(&p, 0, &t, 0)
}

fn glob_match_chars(pat: &[char], pi: usize, txt: &[char], ti: usize) -> bool {
    let Some(&p_ch) = pat.get(pi) else {
        return ti == txt.len();
    };
    match p_ch {
        '*' => {
            let mut next_pi = pi + 1;
            while pat.get(next_pi) == Some(&'*') {
                next_pi += 1;
            }
            for skip in ti..=txt.len() {
                if glob_match_chars(pat, next_pi, txt, skip) {
                    return true;
                }
            }
            false
        }
        '?' => txt.get(ti).is_some() && glob_match_chars(pat, pi + 1, txt, ti + 1),
        '[' => {
            let Some(&t_ch) = txt.get(ti) else {
                return false;
            };
            if let Some((matched, after_bracket)) = match_char_class(pat, pi + 1, t_ch) {
                matched && glob_match_chars(pat, after_bracket, txt, ti + 1)
            } else {
                p_ch == t_ch && glob_match_chars(pat, pi + 1, txt, ti + 1)
            }
        }
        ch => txt.get(ti) == Some(&ch) && glob_match_chars(pat, pi + 1, txt, ti + 1),
    }
}

fn match_char_class(pat: &[char], mut idx: usize, target: char) -> Option<(bool, usize)> {
    let negated = if pat.get(idx).is_some_and(|ch| matches!(ch, '!' | '^')) {
        idx += 1;
        true
    } else {
        false
    };
    let mut hit = false;
    let mut first = true;
    while let Some(&cur) = pat.get(idx) {
        if cur == ']' && !first {
            return Some((if negated { !hit } else { hit }, idx + 1));
        }
        first = false;
        if pat.get(idx + 1) == Some(&'-')
            && let Some(&hi) = pat.get(idx + 2)
            && hi != ']'
        {
            let lo = cur;
            if lo <= target && target <= hi {
                hit = true;
            }
            idx += 3;
        } else {
            if cur == target {
                hit = true;
            }
            idx += 1;
        }
    }
    None
}

/// Matches a command against an optional trailing `*` pattern with word-boundary enforcement (`SEC-07`).
///
/// Ensures `"ls*"` matches `"ls"` and `"ls -la"`, never `"lsof"`.
#[must_use]
pub fn match_command_pattern(pattern: &str, command: &str) -> bool {
    let p = pattern.trim();
    let c = command.trim();

    if p == "*" {
        return true;
    }
    if !contains_shell_chaining_or_redirection(p) && contains_shell_chaining_or_redirection(c) {
        return false;
    }

    if let Some(prefix) = p.strip_suffix('*') {
        if prefix.is_empty() {
            return true;
        }
        if prefix.ends_with(char::is_whitespace) {
            c.starts_with(prefix)
        } else {
            c == prefix
                || c.strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with(char::is_whitespace))
        }
    } else {
        c == p
    }
}
