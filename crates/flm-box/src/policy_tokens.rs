//! Pipeline splitting, quote-aware shell tokenization, and path-argument heuristics for [`crate::policy`].

use crate::{
    policy_subst::{consume_ansi_c_dollar_quote, is_comment_boundary_prev},
    vfs::{PARENT_DIR_COMPONENT, PATH_SEP_CHAR},
};

/// Tokenized shell word paired with whether it carried unquoted glob or compound metacharacters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DetailedShellWord {
    pub(crate) text: String,
    pub(crate) raw_unquoted_backslashes: Option<String>,
    pub(crate) has_unquoted_glob: bool,
    pub(crate) has_unquoted_meta: bool,
}

pub(crate) fn split_pipeline_and_chains(command_line: &str) -> (Vec<String>, bool) {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut unclosed_dollar_single = false;
    let mut paren_depth = 0usize;
    let mut brace_depth = 0usize;
    let chars: Vec<char> = command_line.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            current.push(ch);
            if let Some(&next_ch) = chars.get(i + 1) {
                current.push(next_ch);
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            current.push('$');
            current.push('\'');
            i += 2;
            let mut closed = false;
            while let Some(&c) = chars.get(i) {
                current.push(c);
                if c == '\\' {
                    if let Some(&nc) = chars.get(i + 1) {
                        current.push(nc);
                        i += 2;
                        continue;
                    }
                } else if c == '\'' {
                    closed = true;
                    i += 1;
                    break;
                }
                i += 1;
            }
            if !closed {
                unclosed_dollar_single = true;
            }
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            i += 1;
            continue;
        }
        if !in_single
            && !in_double
            && ch == '#'
            && is_comment_boundary_prev(i.checked_sub(1).and_then(|p| chars.get(p)))
        {
            while let Some(&c) = chars.get(i) {
                if c == '\n' {
                    break;
                }
                i += 1;
            }
            continue;
        }
        if !in_single && !in_double {
            if ch == '(' {
                paren_depth += 1;
                current.push(ch);
                i += 1;
                continue;
            }
            if ch == ')' && paren_depth > 0 {
                paren_depth -= 1;
                current.push(ch);
                i += 1;
                continue;
            }
            if ch == '{'
                && (current.trim().is_empty()
                    || current
                        .ends_with(|c: char| c.is_whitespace() || matches!(c, '(' | '{' | ';')))
            {
                brace_depth += 1;
                current.push(ch);
                i += 1;
                continue;
            }
            if ch == '}' && brace_depth > 0 {
                brace_depth -= 1;
                current.push(ch);
                i += 1;
                continue;
            }
        }
        if !in_single && !in_double && paren_depth == 0 && brace_depth == 0 {
            if ch == '|' && i > 0 && chars.get(i - 1) == Some(&'>') {
                // Keep POSIX noclobber-override redirect `>|` intact inside the stage.
                current.push(ch);
                i += 1;
                continue;
            }
            if ch == '|' || ch == ';' || ch == '\n' {
                if ch == '|' && chars.get(i + 1) == Some(&'|') {
                    i += 1;
                }
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_owned());
                }
                current.clear();
                i += 1;
                continue;
            }
            if ch == '&' {
                if chars.get(i + 1) == Some(&'&') {
                    i += 1;
                    let trimmed = current.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed.to_owned());
                    }
                    current.clear();
                    i += 1;
                    continue;
                }
                let prev_is_redir = i > 0 && matches!(chars.get(i - 1), Some('>' | '<'));
                let next_is_redir = chars.get(i + 1) == Some(&'>');
                if !prev_is_redir && !next_is_redir {
                    let trimmed = current.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed.to_owned());
                    }
                    current.clear();
                    i += 1;
                    continue;
                }
            }
        }
        current.push(ch);
        i += 1;
    }
    let tail = current.trim();
    if !tail.is_empty() {
        parts.push(tail.to_owned());
    }
    (parts, in_single || in_double || unclosed_dollar_single)
}

pub(crate) fn looks_like_path_argument(cmd_name: &str, token: &str, arg_index: usize) -> bool {
    if token.trim().is_empty()
        || token.starts_with('-')
        || token.starts_with("http://")
        || token.starts_with("https://")
        || token.starts_with('{')
        || token.starts_with("s/")
        || token.starts_with("s|")
    {
        return false;
    }
    if token.contains(PARENT_DIR_COMPONENT)
        || token.starts_with('~')
        || token.starts_with(PATH_SEP_CHAR)
        || token.starts_with("./")
        || crate::vfs::is_windows_drive_prefix(token)
        || crate::policy_helpers::rewrite_escaped_slash_parent_segments(token).is_some()
        || token.contains(".env")
        || token.contains(".ssh")
        || token.contains(".aws")
        || token.contains(".gnupg")
        || token.contains(".kube")
        || token.contains(".git")
        || crate::policy_helpers::matches_sensitive_token(token).is_some()
    {
        return true;
    }
    if matches!(
        cmd_name,
        "cat"
            | "ls"
            | "rm"
            | "mv"
            | "cp"
            | "mkdir"
            | "touch"
            | "head"
            | "tail"
            | "wc"
            | "patch"
            | "awk"
            | "sort"
            | "uniq"
            | "cut"
            | "find"
            | "stat"
            | "file"
            | "xxd"
            | "base64"
            | "sha256sum"
            | "md5sum"
            | "tar"
            | "zip"
            | "unzip"
            | "gzip"
            | "gunzip"
            | "rg"
            | "fd"
            | "fdfind"
            | "jq"
            | "tree"
            | "du"
            | "diff"
            | "shasum"
            | "hexdump"
            | "cd"
            | "nl"
            | "tac"
            | "rev"
            | "column"
            | "strings"
            | "cksum"
            | "sha1sum"
            | "cmp"
            | "comm"
            | "paste"
            | "fold"
            | "expand"
            | "unexpand"
            | "readlink"
    ) {
        return true;
    }
    if (cmd_name == "grep" || cmd_name == "sed") && arg_index >= 2 {
        return true;
    }
    false
}

fn is_windows_unquoted_token_prefix(current: &str, remaining_from_bs: &[char]) -> bool {
    let stripped = crate::vfs::strip_windows_verbatim_prefix(current);
    if crate::vfs::is_windows_drive_prefix(current)
        || (!stripped.is_empty() && crate::vfs::is_windows_drive_prefix(stripped))
    {
        return true;
    }
    if current.is_empty() {
        if let [first, second, third, fourth, ..] = remaining_from_bs
            && *first == '\\'
            && *second == '\\'
            && matches!(*third, '?' | '.')
            && *fourth == '\\'
        {
            return true;
        }
    } else if matches!(current, "\\" | "\\\\?" | "\\\\.") {
        return true;
    }
    false
}

const fn is_unquoted_shell_meta(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '"' | '\'' | '$' | '`' | '|' | '&' | ';' | '<' | '>' | '(' | ')'
    )
}

fn tokenize_shell_words_impl(input: &str, emit_empty_quoted: bool) -> Vec<DetailedShellWord> {
    let mut words = Vec::new();
    let (mut current, mut raw_win_buf) = (String::new(), String::new());
    let (mut cur_has_glob, mut cur_has_meta, mut cur_had_quotes, mut stripped_bs) =
        (false, false, false, false);
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            if let Some(&next_ch) = chars.get(i + 1) {
                if next_ch == '\n' {
                    i += 2;
                    continue;
                }
                if in_double {
                    if matches!(next_ch, '"' | '\\' | '$' | '`') {
                        current.push(next_ch);
                        raw_win_buf.push(next_ch);
                        i += 2;
                        continue;
                    }
                } else {
                    let is_win =
                        is_windows_unquoted_token_prefix(&current, chars.get(i..).unwrap_or(&[]));
                    let is_meta = is_unquoted_shell_meta(next_ch);
                    if !is_win || is_meta {
                        current.push(next_ch);
                        if !is_meta {
                            raw_win_buf.push('\\');
                            stripped_bs = true;
                        }
                        raw_win_buf.push(next_ch);
                        cur_had_quotes = true;
                        i += 2;
                        continue;
                    }
                }
            }
            current.push(ch);
            raw_win_buf.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double && ch == '$' {
            if chars.get(i + 1) == Some(&'\'') {
                let (decoded, next_i, _closed) = consume_ansi_c_dollar_quote(&chars, i);
                current.push_str(&decoded);
                raw_win_buf.push_str(&decoded);
                cur_had_quotes = true;
                i = next_i;
                continue;
            }
            if chars.get(i + 1) == Some(&'"') {
                cur_had_quotes = true;
                in_double = true;
                i += 2;
                continue;
            }
        }
        if (ch == '\'' && !in_double) || (ch == '"' && !in_single) {
            if ch == '\'' {
                in_single = !in_single;
            } else {
                in_double = !in_double;
            }
            cur_had_quotes = true;
            i += 1;
            continue;
        }
        if !in_single
            && !in_double
            && ch == '#'
            && current.is_empty()
            && !cur_had_quotes
            && is_comment_boundary_prev(i.checked_sub(1).and_then(|p| chars.get(p)))
        {
            while chars.get(i).is_some_and(|&c| c != '\n') {
                i += 1;
            }
            continue;
        }
        if ch.is_whitespace() && !in_single && !in_double {
            if !current.is_empty() || (emit_empty_quoted && cur_had_quotes) {
                words.push(DetailedShellWord {
                    text: std::mem::take(&mut current),
                    raw_unquoted_backslashes: stripped_bs.then(|| raw_win_buf.clone()),
                    has_unquoted_glob: cur_has_glob,
                    has_unquoted_meta: cur_has_meta,
                });
                raw_win_buf.clear();
                (cur_has_glob, cur_has_meta, cur_had_quotes, stripped_bs) =
                    (false, false, false, false);
            }
        } else {
            if !in_single && !in_double {
                cur_has_glob |= matches!(ch, '*' | '?' | '[');
                cur_has_meta |= matches!(ch, ';' | '|' | '&' | '(' | ')' | '{' | '}');
            }
            current.push(ch);
            raw_win_buf.push(ch);
        }
        i += 1;
    }
    if !current.is_empty() || (emit_empty_quoted && cur_had_quotes) {
        words.push(DetailedShellWord {
            text: current,
            raw_unquoted_backslashes: stripped_bs.then_some(raw_win_buf),
            has_unquoted_glob: cur_has_glob,
            has_unquoted_meta: cur_has_meta,
        });
    }
    words
}

/// Splits a shell stage into words while decoding ANSI-C `$'...'` spans inline, stripping unquoted
/// POSIX `\` escapes, and preserving Windows drive paths (`C:\test\...`, `\\?\C:\...`).
#[must_use]
pub fn tokenize_shell_words(input: &str) -> Vec<String> {
    tokenize_shell_words_impl(input, false)
        .into_iter()
        .map(|w| w.text)
        .collect()
}

/// Quote-aware shell word tokenizer tracking whether each token carried unquoted glob or compound metacharacters.
#[must_use]
pub(crate) fn tokenize_shell_words_detailed(input: &str) -> Vec<DetailedShellWord> {
    tokenize_shell_words_impl(input, true)
}

/// Peels leading shell control keywords (`if`, `then`, `elif`, `else`, `do`, `while`, `until`, `!`)
/// without ever stripping `{` or `(`.
#[must_use]
pub(crate) fn peel_leading_control_keywords(mut stage: &str) -> &str {
    loop {
        stage = stage.trim_start();
        let mut peeled = None;
        for kw in ["elif", "then", "else", "while", "until", "if", "do", "!"] {
            if let Some(rest) = stage.strip_prefix(kw)
                && (kw == "!"
                    && rest.starts_with(|c: char| c.is_whitespace() || matches!(c, '(' | '{'))
                    || kw != "!"
                        && rest.starts_with(|c: char| c.is_whitespace() || matches!(c, '(')))
            {
                peeled = Some(rest);
                break;
            }
        }
        match peeled {
            Some(next) => stage = next,
            None => return stage,
        }
    }
}

fn find_matching_group_close(s: &str, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_backslash = false;
    for (idx, ch) in s.char_indices() {
        if prev_backslash {
            prev_backslash = false;
            continue;
        }
        if ch == '\\' && !in_single {
            prev_backslash = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return (!in_single && !in_double).then_some(idx);
                }
            }
        }
    }
    None
}

/// Peels leading control keywords (`if`/`then`/`!`/etc.) and splits an outer `( ... )` or `{ ... }`
/// group from any trailing redirection tokens (`{ cmd; } 2>/dev/null` -> `Some(("cmd", "2>/dev/null"))`).
#[must_use]
pub(crate) fn split_outer_group_with_trailing(stage: &str) -> Option<(&str, &str)> {
    let peeled = peel_leading_control_keywords(stage);
    if peeled.starts_with('(') {
        let close_idx = find_matching_group_close(peeled, '(', ')')?;
        let inner = peeled.get(1..close_idx)?.trim();
        let trailing = peeled.get(close_idx + 1..)?.trim();
        return Some((inner, trailing));
    }
    if peeled.starts_with('{') && peeled.chars().nth(1).is_some_and(char::is_whitespace) {
        let close_idx = find_matching_group_close(peeled, '{', '}')?;
        let inner = peeled
            .get(1..close_idx)?
            .trim()
            .trim_end_matches(';')
            .trim();
        let trailing = peeled.get(close_idx + 1..)?.trim();
        return Some((inner, trailing));
    }
    None
}

/// Returns `true` if `s` invokes `awk`'s `system(...)` with optional whitespace before `(`.
#[must_use]
pub(crate) fn awk_has_system_call(s: &str) -> bool {
    let bytes = s.as_bytes();
    let needle = b"system";
    let mut i = 0usize;
    while i + needle.len() < bytes.len() {
        if bytes.get(i..i + needle.len()) == Some(needle.as_slice()) {
            let prev_is_ident = i > 0
                && bytes
                    .get(i - 1)
                    .is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_');
            if !prev_is_ident {
                let mut j = i + needle.len();
                while bytes.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'(') {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn skip_delimited_sed_regex(s: &str, delim: char) -> Option<&str> {
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == delim {
            return s.get(idx + ch.len_utf8()..);
        }
    }
    None
}

fn strip_sed_addresses(mut s: &str) -> Option<&str> {
    loop {
        s = s.trim_start_matches(|c: char| {
            c.is_ascii_digit() || matches!(c, '$' | ',' | '~' | '+' | ' ' | '\t' | '!')
        });
        if let Some(after_slash) = s.strip_prefix('/') {
            let rest = skip_delimited_sed_regex(after_slash, '/')?;
            s = rest.trim_start_matches(['I', 'M', 'i', 'm']);
            continue;
        }
        if let Some(after_bs) = s.strip_prefix('\\')
            && let Some(delim) = after_bs.chars().next()
            && !delim.is_ascii_alphanumeric()
        {
            let body = after_bs.get(delim.len_utf8()..)?;
            let rest = skip_delimited_sed_regex(body, delim)?;
            s = rest.trim_start_matches(['I', 'M', 'i', 'm']);
            continue;
        }
        return Some(s);
    }
}

/// Inspects a `sed` script expression for command execution (`e`, `s///e`) or file I/O (`w`, `W`, `r`, `R`),
/// including after `/.../` or `\c...c` regex addresses, `{...}` blocks, and without whitespace (`w/path`, `eid`).
#[must_use]
pub(crate) fn sed_script_has_exec_or_file_io(script: &str) -> bool {
    for line in script.lines() {
        let mut cursor = line.trim();
        while !cursor.is_empty() {
            cursor = cursor.trim_start_matches([';', '{', '}', ' ', '\t']);
            if cursor.is_empty() || cursor.starts_with('#') {
                break;
            }
            let Some(after_addr) = strip_sed_addresses(cursor) else {
                return true;
            };
            let after_addr = after_addr.trim_start_matches(['{', '}', ' ', '\t', '!']);
            let Some(cmd_ch) = after_addr.chars().next() else {
                break;
            };
            if matches!(cmd_ch, 'e' | 'E' | 'w' | 'W' | 'r' | 'R') {
                return true;
            }
            if matches!(cmd_ch, ':' | 'b' | 't' | 'T') {
                cursor = match after_addr.find([';', '}']) {
                    Some(pos) => after_addr.get(pos + 1..).unwrap_or(""),
                    None => "",
                };
                continue;
            }
            if matches!(cmd_ch, 's' | 'y') {
                let after_cmd = after_addr.get(cmd_ch.len_utf8()..).unwrap_or("");
                let Some(delim) = after_cmd.chars().next() else {
                    return cmd_ch == 's';
                };
                if delim.is_ascii_alphanumeric() {
                    return true;
                }
                let Some(r1) = after_cmd
                    .get(delim.len_utf8()..)
                    .and_then(|b| skip_delimited_sed_regex(b, delim))
                else {
                    return true;
                };
                let Some(flags_and_tail) = skip_delimited_sed_regex(r1, delim) else {
                    return true;
                };
                let flags_end = flags_and_tail
                    .find([';', '}'])
                    .unwrap_or(flags_and_tail.len());
                let flags = flags_and_tail.get(..flags_end).unwrap_or("").trim();
                if cmd_ch == 's' && flags.chars().any(|c| matches!(c, 'e' | 'E' | 'w' | 'W')) {
                    return true;
                }
                cursor = flags_and_tail.get(flags_end..).unwrap_or("");
                continue;
            }
            cursor = match after_addr.find([';', '}']) {
                Some(pos) => after_addr.get(pos + 1..).unwrap_or(""),
                None => "",
            };
        }
    }
    false
}

/// Inspects a stage token for shell redirection operators (`[0-9]*>`, `>>`, `>|`, `<>`, `<`, `<<`, `<<<`, `<(...)`, `>(...)`),
/// validating target paths against `allowed_roots` and returning `Ok(Some((tokens_consumed, has_output_redirect)))`.
pub(crate) fn inspect_stage_redirect_token(
    allowed_roots: &crate::policy::AllowedWorkspaceRoots,
    cwd: &str,
    tokens: &[DetailedShellWord],
    idx: usize,
    referenced_paths: &mut Vec<String>,
) -> Result<Option<(usize, bool)>, String> {
    let Some(tok_w) = tokens.get(idx) else {
        return Ok(None);
    };
    let tok = tok_w.text.as_str();
    if tok.starts_with("<(") || tok.starts_with(">(") {
        let mut consumed = 1usize;
        let mut balance: isize = 0;
        for w in tokens.get(idx..).unwrap_or(&[]) {
            for ch in w.text.chars() {
                if ch == '(' {
                    balance += 1;
                } else if ch == ')' {
                    balance -= 1;
                }
            }
            if balance <= 0 {
                break;
            }
            consumed += 1;
        }
        return Ok(Some((consumed, true)));
    }
    if matches!(tok, "<<" | "<<-" | "<<<") {
        if let Some(target_w) = tokens.get(idx + 1) {
            let target = target_w.text.as_str();
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(target) {
                return Err(format!(
                    "heredoc/herestring references sensitive token '{pat}'"
                ));
            }
            if target.starts_with('/')
                || target.starts_with('~')
                || target.starts_with("./")
                || target.starts_with("../")
                || target.contains("..")
            {
                let canon = allowed_roots
                    .validate_path(cwd, target)
                    .map_err(|err| err.to_string())?;
                referenced_paths.push(canon);
            }
            return Ok(Some((2, true)));
        }
        return Ok(Some((1, true)));
    }
    if let Some(herestr) = tok
        .strip_prefix("<<<")
        .or_else(|| tok.strip_prefix("<<-"))
        .or_else(|| tok.strip_prefix("<<"))
    {
        if let Some(pat) = crate::policy_helpers::matches_sensitive_token(herestr) {
            return Err(format!(
                "heredoc/herestring references sensitive token '{pat}'"
            ));
        }
        if herestr.starts_with('/')
            || herestr.starts_with('~')
            || herestr.starts_with("./")
            || herestr.starts_with("../")
            || herestr.contains("..")
        {
            let canon = allowed_roots
                .validate_path(cwd, herestr)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
        }
        return Ok(Some((1, true)));
    }

    let digits_len = tok.bytes().take_while(u8::is_ascii_digit).count();
    let after_digits = tok.get(digits_len..).unwrap_or("");
    if let Some(dup_target) = after_digits
        .strip_prefix(">&")
        .or_else(|| after_digits.strip_prefix("<&"))
    {
        if dup_target == "-"
            || (!dup_target.is_empty() && dup_target.bytes().all(|b| b.is_ascii_digit()))
        {
            return Ok(Some((1, false)));
        }
        if digits_len == 0 && after_digits.starts_with(">&") && !dup_target.is_empty() {
            if dup_target == "/dev/null" {
                return Ok(Some((1, false)));
            }
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(dup_target) {
                return Err(format!("redirect to sensitive path '{pat}' is HardDeny"));
            }
            let canon = allowed_roots
                .validate_path(cwd, dup_target)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
            return Ok(Some((1, true)));
        }
    }

    let is_standalone_out_op = matches!(after_digits, ">" | ">>" | ">|" | "<>")
        || (digits_len == 0 && matches!(tok, "&>" | "&>>"));
    if is_standalone_out_op {
        let Some(target_w) = tokens.get(idx + 1) else {
            return Err(format!("missing redirect target after '{tok}'"));
        };
        let target = target_w.text.as_str();
        let is_fd_or_null = target == "/dev/null"
            || target.strip_prefix('&').is_some_and(|s| {
                s == "-" || (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            });
        if !is_fd_or_null {
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(target) {
                return Err(format!("redirect to sensitive path '{pat}' is HardDeny"));
            }
            let canon = allowed_roots
                .validate_path(cwd, target)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
            return Ok(Some((2, true)));
        }
        return Ok(Some((2, false)));
    }

    if after_digits == "<" {
        let Some(target_w) = tokens.get(idx + 1) else {
            return Err(format!("missing input redirect target after '{tok}'"));
        };
        let target = target_w.text.as_str();
        if target != "/dev/null" && target != "&0" {
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(target) {
                return Err(format!(
                    "input redirect from sensitive path '{pat}' is HardDeny"
                ));
            }
            let canon = allowed_roots
                .validate_path(cwd, target)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
        }
        return Ok(Some((2, false)));
    }

    let attached_out = after_digits
        .strip_prefix(">>")
        .or_else(|| after_digits.strip_prefix(">|"))
        .or_else(|| after_digits.strip_prefix("<>"))
        .or_else(|| after_digits.strip_prefix('>'))
        .or_else(|| {
            (digits_len == 0)
                .then(|| tok.strip_prefix("&>>").or_else(|| tok.strip_prefix("&>")))
                .flatten()
        });
    if let Some(redirected) = attached_out {
        if redirected == "/dev/null"
            || redirected.strip_prefix('&').is_some_and(|s| {
                s == "-" || (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            })
        {
            return Ok(Some((1, false)));
        }
        if !redirected.is_empty() {
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(redirected) {
                return Err(format!("redirect to sensitive path '{pat}' is HardDeny"));
            }
            let canon = allowed_roots
                .validate_path(cwd, redirected)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
        }
        return Ok(Some((1, true)));
    }

    if let Some(in_target) = after_digits.strip_prefix('<') {
        if in_target == "/dev/null" || in_target == "&0" {
            return Ok(Some((1, false)));
        }
        if !in_target.is_empty() {
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(in_target) {
                return Err(format!(
                    "input redirect from sensitive path '{pat}' is HardDeny"
                ));
            }
            let canon = allowed_roots
                .validate_path(cwd, in_target)
                .map_err(|err| err.to_string())?;
            referenced_paths.push(canon);
        }
        return Ok(Some((1, false)));
    }
    Ok(None)
}

enum FdExecFlagMatch<'a> {
    SeparateArgs,
    InlineHead(&'a str),
}

fn classify_fd_exec_flag(arg: &str) -> Option<FdExecFlagMatch<'_>> {
    if matches!(arg, "-x" | "-X" | "--exec" | "--exec-batch") {
        return Some(FdExecFlagMatch::SeparateArgs);
    }
    if let Some(rest) = arg
        .strip_prefix("--exec=")
        .or_else(|| arg.strip_prefix("--exec-batch="))
    {
        return Some(if rest.is_empty() {
            FdExecFlagMatch::SeparateArgs
        } else {
            FdExecFlagMatch::InlineHead(rest)
        });
    }
    if let Some(short_tail) = arg.strip_prefix('-')
        && !short_tail.starts_with('-')
    {
        for (byte_idx, ch) in short_tail.char_indices() {
            if matches!(ch, 'x' | 'X') {
                let after = short_tail.get(byte_idx + ch.len_utf8()..).unwrap_or("");
                return Some(if after.is_empty() {
                    FdExecFlagMatch::SeparateArgs
                } else {
                    FdExecFlagMatch::InlineHead(after)
                });
            }
            if matches!(ch, 'e' | 'E' | 't' | 'd' | 'S' | 'o' | 'j' | 'c') {
                return None;
            }
        }
    }
    None
}

/// Parses `fd` / `fdfind` arguments for `-x`, `-X`, `--exec`, `--exec-batch`, or short clusters
/// containing `'x'`/`'X'`. Returns `(Some(exec_batches), exec_token_mask)` when any exec flag is
/// present before `--`, or `(None, mask)` when purely read-only.
#[must_use]
pub(crate) fn parse_fd_exec_batches(
    non_redirect_words: &[DetailedShellWord],
) -> (Option<Vec<String>>, Vec<bool>) {
    let mut is_exec_span = vec![false; non_redirect_words.len()];
    let mut batches = Vec::new();
    let mut saw_exec = false;
    let mut idx = 1usize;

    while let Some(w) = non_redirect_words.get(idx) {
        let tok = w.text.as_str();
        if tok == "--" {
            break;
        }
        if matches!(
            tok,
            "-e" | "--extension"
                | "-E"
                | "--exclude"
                | "-t"
                | "--type"
                | "-d"
                | "--max-depth"
                | "--min-depth"
                | "--exact-depth"
                | "-S"
                | "--size"
                | "--changed-within"
                | "--changed-before"
                | "-o"
                | "--owner"
                | "-j"
                | "--threads"
                | "-c"
                | "--color"
                | "--hyperlink"
                | "--path-separator"
        ) {
            idx += 2;
            continue;
        }
        if let Some(exec_match) = classify_fd_exec_flag(tok) {
            saw_exec = true;
            if let Some(slot) = is_exec_span.get_mut(idx) {
                *slot = true;
            }
            let mut batch_words: Vec<&str> = Vec::new();
            if let FdExecFlagMatch::InlineHead(head) = exec_match {
                batch_words.push(head);
            }
            idx += 1;
            while let Some(sub_w) = non_redirect_words.get(idx) {
                if let Some(slot) = is_exec_span.get_mut(idx) {
                    *slot = true;
                }
                if sub_w.text == ";" {
                    idx += 1;
                    break;
                }
                batch_words.push(sub_w.text.as_str());
                idx += 1;
            }
            batches.push(batch_words.join(" "));
            continue;
        }
        idx += 1;
    }

    (saw_exec.then_some(batches), is_exec_span)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XargsOptionStep {
    EndOfOptions {
        advance: usize,
    },
    Advance {
        advance: usize,
        also_check_from_next: bool,
    },
}

fn record_validated_xargs_file(
    cwd: &str,
    allowed_roots: &crate::policy::AllowedWorkspaceRoots,
    raw_path: &str,
    raw_win_opt: Option<&str>,
    referenced_paths: &mut Vec<String>,
) -> Result<(), String> {
    let canon = allowed_roots
        .validate_path(cwd, raw_path)
        .map_err(|err| err.to_string())?;
    if !referenced_paths.contains(&canon) {
        referenced_paths.push(canon);
    }
    if let Some(raw_win) = raw_win_opt {
        let win_canon = allowed_roots
            .validate_path(cwd, raw_win)
            .map_err(|err| err.to_string())?;
        if !referenced_paths.contains(&win_canon) {
            referenced_paths.push(win_canon);
        }
    }
    Ok(())
}

/// Steps one `xargs` option token at `sub_idx`, validating `-a`/`--arg-file` path arguments
/// against `allowed_roots` and returning the exact token advance without flag-value desync.
pub(crate) fn step_xargs_option(
    cwd: &str,
    allowed_roots: &crate::policy::AllowedWorkspaceRoots,
    tokens: &[DetailedShellWord],
    sub_idx: usize,
    referenced_paths: &mut Vec<String>,
) -> Result<XargsOptionStep, String> {
    let Some(arg_w) = tokens.get(sub_idx) else {
        return Ok(XargsOptionStep::EndOfOptions { advance: 0 });
    };
    let arg = arg_w.text.as_str();
    if !arg.starts_with('-') || arg == "-" {
        return Ok(XargsOptionStep::EndOfOptions { advance: 0 });
    }
    if arg == "--" {
        return Ok(XargsOptionStep::EndOfOptions { advance: 1 });
    }
    if let Some(file_path) = arg.strip_prefix("--arg-file=") {
        let win_path = arg_w
            .raw_unquoted_backslashes
            .as_deref()
            .and_then(|r| r.strip_prefix("--arg-file="));
        record_validated_xargs_file(cwd, allowed_roots, file_path, win_path, referenced_paths)?;
        return Ok(XargsOptionStep::Advance {
            advance: 1,
            also_check_from_next: false,
        });
    }
    if matches!(arg, "-a" | "--arg-file") {
        if let Some(file_w) = tokens.get(sub_idx + 1) {
            record_validated_xargs_file(
                cwd,
                allowed_roots,
                &file_w.text,
                file_w.raw_unquoted_backslashes.as_deref(),
                referenced_paths,
            )?;
        }
        return Ok(XargsOptionStep::Advance {
            advance: 2,
            also_check_from_next: false,
        });
    }
    if matches!(arg, "--eof" | "--replace") {
        return Ok(XargsOptionStep::Advance {
            advance: 2,
            also_check_from_next: true,
        });
    }
    if matches!(
        arg,
        "--delimiter"
            | "--max-args"
            | "--max-lines"
            | "--max-procs"
            | "--max-chars"
            | "--process-slot-var"
            | "-n"
            | "-L"
            | "-I"
            | "-J"
            | "-P"
            | "-s"
            | "-d"
            | "-E"
            | "-R"
            | "-S"
    ) {
        return Ok(XargsOptionStep::Advance {
            advance: 2,
            also_check_from_next: false,
        });
    }
    if let Some(short_tail) = arg.strip_prefix('-')
        && !short_tail.starts_with('-')
    {
        for (byte_idx, ch) in short_tail.char_indices() {
            let after = short_tail.get(byte_idx + ch.len_utf8()..).unwrap_or("");
            if ch == 'a' {
                if after.is_empty() {
                    if let Some(file_w) = tokens.get(sub_idx + 1) {
                        record_validated_xargs_file(
                            cwd,
                            allowed_roots,
                            &file_w.text,
                            file_w.raw_unquoted_backslashes.as_deref(),
                            referenced_paths,
                        )?;
                    }
                    return Ok(XargsOptionStep::Advance {
                        advance: 2,
                        also_check_from_next: false,
                    });
                }
                let win_after = arg_w
                    .raw_unquoted_backslashes
                    .as_deref()
                    .and_then(|r| r.split_once('a').map(|(_, rhs)| rhs));
                record_validated_xargs_file(
                    cwd,
                    allowed_roots,
                    after,
                    win_after,
                    referenced_paths,
                )?;
                return Ok(XargsOptionStep::Advance {
                    advance: 1,
                    also_check_from_next: false,
                });
            }
            if matches!(
                ch,
                'n' | 'L' | 'I' | 'J' | 'P' | 's' | 'd' | 'E' | 'R' | 'S'
            ) {
                return Ok(XargsOptionStep::Advance {
                    advance: if after.is_empty() { 2 } else { 1 },
                    also_check_from_next: false,
                });
            }
            if matches!(ch, 'e' | 'i' | 'l') {
                return Ok(XargsOptionStep::Advance {
                    advance: 1,
                    also_check_from_next: false,
                });
            }
        }
    }
    Ok(XargsOptionStep::Advance {
        advance: 1,
        also_check_from_next: false,
    })
}

/// Scans compound or residual shell tokens for privilege-escalation binaries, forbidden `find`
/// flags, sensitive paths, and workspace escapes, returning `Some(reason)` when `HardDeny` triggers.
pub(crate) fn scan_compound_words_for_hard_deny_reason(
    allowed_roots: &crate::policy::AllowedWorkspaceRoots,
    cwd: &str,
    words: &[DetailedShellWord],
) -> Option<String> {
    let has_find = words.iter().any(|w| {
        w.text
            .split([';', '|', '&', '(', ')', '{', '}'])
            .any(|p| p.trim() == "find")
    });
    for w in words {
        for part in w.text.split([';', '|', '&', '(', ')', '{', '}']) {
            let clean = part.trim();
            if clean.is_empty() {
                continue;
            }
            if crate::policy::PRIVILEGE_ESCALATION_BINARIES.contains(&clean) {
                return Some(format!(
                    "privilege escalation command '{clean}' is HardDeny"
                ));
            }
            if has_find && crate::applets_fs::FORBIDDEN_FIND_FLAGS.contains(&clean) {
                return Some(format!(
                    "find flag '{clean}' is HardDeny (command execution / deletion via find is blocked)"
                ));
            }
            if let Some(pat) = crate::policy_helpers::matches_sensitive_token(clean) {
                return Some(format!("access to sensitive path '{pat}' is HardDeny"));
            }
            if clean != "/dev/null"
                && (clean.starts_with('/')
                    || clean.starts_with('~')
                    || clean.starts_with("./")
                    || clean.starts_with("../")
                    || clean.contains("..")
                    || crate::vfs::is_windows_drive_prefix(clean)
                    || crate::policy_helpers::rewrite_escaped_slash_parent_segments(clean)
                        .is_some())
                && let Err(err) = allowed_roots.validate_path(cwd, clean)
            {
                return Some(err.to_string());
            }
        }
    }
    None
}
