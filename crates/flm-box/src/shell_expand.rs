//! POSIX shell word expansion, parameter modifiers (`${VAR:-...}`, `${VAR#...}`, `${#VAR}`),
//! heredoc extraction (`<<EOF`, `<<<`), and `BoxVfs` globbing (`*`, `?`, `[...]`, `**`).

pub use crate::shell_arith::evaluate_shell_arithmetic;
use crate::vfs::{BoxEnv, BoxVfs, VfsNodeKind, normalize_vfs_path};

/// Default virtual PID returned for `$$` expansion inside `flm-box`.
pub const DEFAULT_VIRTUAL_SHELL_PID: &str = "1000";
/// Special variable key storing the positional argument count (`$#`).
pub const VAR_POSITIONAL_COUNT: &str = "#";
/// Special variable key storing all positional arguments (`$@` / `$*`).
pub const VAR_POSITIONAL_ALL: &str = "@";

const OP_HERESTRING: &str = "<<<";
const OP_HEREDOC_STRIP_TABS: &str = "<<-";
const OP_HEREDOC: &str = "<<";
const SLASH_STR: &str = "/";
const DOT_STR: &str = ".";
const DOT_SLASH_PREFIX: &str = "./";
const GLOBSTAR_SEGMENT: &str = "**";
const ZERO_STR: &str = "0";
const EMPTY_STR: &str = "";
const MOD_DEFAULT_EMPTY: &str = ":-";
const MOD_DEFAULT_UNSET: char = '-';
const MOD_ASSIGN_EMPTY: &str = ":=";
const MOD_ASSIGN_UNSET: char = '=';
const MOD_ALT_NONEMPTY: &str = ":+";
const MOD_ALT_SET: char = '+';
const MOD_STRIP_LONGEST_PREFIX: &str = "##";
const MOD_STRIP_SHORTEST_PREFIX: char = '#';
const MOD_STRIP_LONGEST_SUFFIX: &str = "%%";
const MOD_STRIP_SHORTEST_SUFFIX: char = '%';
const MOD_REPLACE_ALL_PREFIX: &str = "//";
const MOD_REPLACE_ONE_PREFIX: char = '/';
const MAX_GLOB_WALK_FILES: usize = 5_000;
const BRACKET_OPEN: &str = "[";
const BRACKET_CLOSE: &str = "]";
const DBL_BRACKET_OPEN: &str = "[[";
const DBL_BRACKET_CLOSE: &str = "]]";

/// A shell token paired with whether any part of it was quoted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellTokenWord {
    /// Raw token text (with outer quotes stripped unless preserved for expansion).
    pub text: String,
    /// True if the token was enclosed in `'...'` or `"..."` (suppresses pathname globbing).
    pub quoted: bool,
    /// True if the token was enclosed in single quotes `'...'` (suppresses `$` expansion).
    pub single_quoted: bool,
    /// Byte length of the leading unquoted, unescaped prefix of `text` before the first quote or escape.
    pub unquoted_prefix_len: usize,
}

impl ShellTokenWord {
    /// Returns `true` if this raw token starts with an unquoted shell redirection operator
    /// (`<`, `>`, `1>`, `2>`, `&>`, `>&`) prior to parameter or pathname expansion.
    #[must_use]
    pub fn has_unquoted_redirect_prefix(&self) -> bool {
        let Some(prefix) = self.text.get(..self.unquoted_prefix_len) else {
            return false;
        };
        prefix.starts_with('<')
            || prefix.starts_with('>')
            || prefix.starts_with("1>")
            || prefix.starts_with("2>")
            || prefix.starts_with("&>")
    }
}

/// An expanded shell token preserving whether its pre-expansion source began with an unquoted
/// redirection operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedShellToken {
    /// Expanded token text.
    pub text: String,
    /// True iff the raw pre-expansion word began with an unquoted redirection operator.
    pub allow_redirect: bool,
}

/// Extracted heredoc or herestring payload attached to a command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedHeredoc {
    /// Command line with the `<<DELIM` operator and heredoc body lines removed.
    pub cleaned_command: String,
    /// Resolved standard input text from the heredoc or herestring.
    pub stdin_payload: String,
    /// Whether `$VAR` and `$(...)` expansions should be applied to `stdin_payload`.
    pub expand_vars: bool,
}

/// Extracts a multi-line `<<EOF` / `<<'EOF'` / `<<-EOF` heredoc block from `script` when present.
#[must_use]
pub fn extract_heredoc_if_present(script: &str) -> Option<ExtractedHeredoc> {
    let mut lines = script.lines();
    let first_line = lines.next()?;
    let (head_cmd, delim_raw, strip_tabs) = parse_heredoc_header_in_line(first_line)?;
    let trimmed_delim = delim_raw.trim();
    if trimmed_delim.is_empty() {
        return None;
    }
    let is_quoted = (trimmed_delim.starts_with('\'') && trimmed_delim.ends_with('\''))
        || (trimmed_delim.starts_with('"') && trimmed_delim.ends_with('"'));
    let clean_delim = trimmed_delim
        .trim_matches('\'')
        .trim_matches('"')
        .to_owned();

    let mut body = String::new();
    let mut remaining_cmds = Vec::new();
    let mut found_closing = false;

    for line in lines {
        if found_closing {
            remaining_cmds.push(line);
        } else {
            let check_line = if strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if check_line.trim_end_matches('\r') == clean_delim {
                found_closing = true;
            } else {
                body.push_str(check_line);
                body.push('\n');
            }
        }
    }

    let mut full_cmd = head_cmd;
    if !remaining_cmds.is_empty() {
        full_cmd.push('\n');
        full_cmd.push_str(&remaining_cmds.join("\n"));
    }

    Some(ExtractedHeredoc {
        cleaned_command: full_cmd,
        stdin_payload: body,
        expand_vars: !is_quoted,
    })
}

fn parse_heredoc_header_in_line(line: &str) -> Option<(String, String, bool)> {
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single
            && !in_double
            && ch == '<'
            && chars.get(i + 1) == Some(&'<')
            && chars.get(i + 2) == Some(&'<')
        {
            i += 3;
            continue;
        } else if !in_single
            && !in_double
            && ch == '<'
            && chars.get(i + 1) == Some(&'<')
            && chars.get(i + 2) != Some(&'<')
        {
            let strip_tabs = chars.get(i + 2) == Some(&'-');
            let op_len = if strip_tabs {
                OP_HEREDOC_STRIP_TABS.len()
            } else {
                OP_HEREDOC.len()
            };
            let byte_pos: usize = chars.iter().take(i).map(|c| c.len_utf8()).sum();
            let before = line.get(..byte_pos)?.trim_end().to_owned();
            let after = line.get(byte_pos + op_len..)?.trim();
            let (delim_part, tail_part) = split_heredoc_delim_and_tail(after);
            let combined_cmd = if tail_part.is_empty() {
                before
            } else {
                format!("{before} {tail_part}")
            };
            return Some((combined_cmd, delim_part, strip_tabs));
        }
        i += 1;
    }
    None
}

fn split_heredoc_delim_and_tail(after: &str) -> (String, String) {
    let mut in_single = false;
    let mut in_double = false;
    for (byte_idx, ch) in after.char_indices() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double && (ch.is_whitespace() || ch == '|' || ch == ';') {
            let delim = after.get(..byte_idx).unwrap_or(after).to_owned();
            let tail = after.get(byte_idx..).unwrap_or(EMPTY_STR).trim().to_owned();
            return (delim, tail);
        }
    }
    (after.to_owned(), String::new())
}

/// Extracts an inline `<<< word` herestring from a pipeline stage if present.
#[must_use]
pub fn extract_herestring_from_stage(stage: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = stage.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single
            && !in_double
            && ch == '<'
            && chars.get(i + 1) == Some(&'<')
            && chars.get(i + 2) == Some(&'<')
        {
            let byte_pos: usize = chars.iter().take(i).map(|c| c.len_utf8()).sum();
            let before = stage.get(..byte_pos)?.trim().to_owned();
            let after = stage.get(byte_pos + OP_HERESTRING.len()..)?.trim();
            let unquoted = after
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
                .or_else(|| after.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
                .unwrap_or(after);
            return Some((before, format!("{unquoted}\n")));
        }
        i += 1;
    }
    None
}

/// Tokenizes a shell stage into [`ShellTokenWord`] items while tracking quote context.
#[must_use]
pub fn tokenize_shell_words_with_quotes(input: &str) -> Vec<ShellTokenWord> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut token_quoted = false;
    let mut token_single_quoted = false;
    let mut prefix_quoted = false;
    let mut unquoted_prefix_len = 0usize;
    let mut subst_paren_depth = 0usize;
    let mut subst_brace_depth = 0usize;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            if let Some(&next_ch) = chars.get(i + 1)
                && is_escaped_shell_char(in_double, next_ch)
            {
                if matches!(next_ch, '*' | '?' | '[') {
                    token_quoted = true;
                }
                prefix_quoted = true;
                current.push(next_ch);
                i += 2;
                continue;
            }
            current.push(ch);
            if !prefix_quoted && !in_double {
                unquoted_prefix_len = current.len();
            }
            i += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            token_quoted = true;
            prefix_quoted = true;
            if current.is_empty() {
                token_single_quoted = true;
            }
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            token_quoted = true;
            token_single_quoted = false;
            prefix_quoted = true;
            i += 1;
            continue;
        }
        if !in_single
            && step_subst_depths(
                &chars,
                i,
                &mut current,
                &mut subst_paren_depth,
                &mut subst_brace_depth,
            )
        {
            if !prefix_quoted && !in_double {
                unquoted_prefix_len = current.len();
            }
            i += 2;
            continue;
        }
        if ch.is_whitespace()
            && !in_single
            && !in_double
            && subst_paren_depth == 0
            && subst_brace_depth == 0
        {
            if !current.is_empty() || token_quoted {
                words.push(ShellTokenWord {
                    text: std::mem::take(&mut current),
                    quoted: token_quoted,
                    single_quoted: token_single_quoted,
                    unquoted_prefix_len,
                });
                token_quoted = false;
                token_single_quoted = false;
                prefix_quoted = false;
                unquoted_prefix_len = 0;
            }
        } else {
            if !in_single {
                token_single_quoted = false;
            }
            current.push(ch);
            if !prefix_quoted && !in_single && !in_double {
                unquoted_prefix_len = current.len();
            }
        }
        i += 1;
    }
    if !current.is_empty() || token_quoted {
        words.push(ShellTokenWord {
            text: current,
            quoted: token_quoted,
            single_quoted: token_single_quoted,
            unquoted_prefix_len,
        });
    }
    words
}

const fn is_escaped_shell_char(in_double: bool, next_ch: char) -> bool {
    if in_double {
        matches!(next_ch, '"' | '\\' | '$' | '`')
    } else {
        matches!(
            next_ch,
            ' ' | '\t'
                | '"'
                | '\''
                | '\\'
                | '$'
                | '`'
                | '|'
                | '&'
                | ';'
                | '<'
                | '>'
                | '('
                | ')'
                | '*'
                | '?'
                | '['
        )
    }
}

fn step_subst_depths(
    chars: &[char],
    i: usize,
    current: &mut String,
    subst_paren_depth: &mut usize,
    subst_brace_depth: &mut usize,
) -> bool {
    let Some(&ch) = chars.get(i) else {
        return false;
    };
    if ch == '$' && chars.get(i + 1) == Some(&'(') {
        *subst_paren_depth = subst_paren_depth.saturating_add(1);
        current.push('$');
        current.push('(');
        return true;
    }
    if ch == '$' && chars.get(i + 1) == Some(&'{') {
        *subst_brace_depth = subst_brace_depth.saturating_add(1);
        current.push('$');
        current.push('{');
        return true;
    }
    if *subst_paren_depth > 0 {
        if ch == '(' {
            *subst_paren_depth = subst_paren_depth.saturating_add(1);
        } else if ch == ')' {
            *subst_paren_depth = subst_paren_depth.saturating_sub(1);
        }
    }
    if *subst_brace_depth > 0 {
        if ch == '{' {
            *subst_brace_depth = subst_brace_depth.saturating_add(1);
        } else if ch == '}' {
            *subst_brace_depth = subst_brace_depth.saturating_sub(1);
        }
    }
    false
}

/// Expands `$((...))`, `${...}`, and `$VAR` expressions in `token`, mutating `env` on `${VAR:=val}`
/// or `$((var = expr))`.
pub fn expand_env_vars_mut(token: &str, env: &mut BoxEnv) -> String {
    if !token.contains('$') {
        return token.to_owned();
    }
    let mut out = String::with_capacity(token.len());
    let chars: Vec<char> = token.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '$' {
            if chars.get(i + 1) == Some(&'(')
                && chars.get(i + 2) == Some(&'(')
                && let Some((expr_str, next_idx)) = extract_double_paren_expr(&chars, i + 3)
            {
                let expanded_inner = expand_env_vars_mut(&expr_str, env);
                let val = evaluate_shell_arithmetic(&expanded_inner, env);
                out.push_str(&val.to_string());
                i = next_idx;
                continue;
            }
            if let Some(&next_ch) = chars.get(i + 1) {
                if next_ch == '?' {
                    out.push_str(&env.last_exit_code.to_string());
                    i += 2;
                    continue;
                }
                if next_ch == '#' {
                    let count = env.get_var(VAR_POSITIONAL_COUNT).unwrap_or(ZERO_STR);
                    out.push_str(count);
                    i += 2;
                    continue;
                }
                if next_ch == '@' || next_ch == '*' {
                    let all = env.get_var(VAR_POSITIONAL_ALL).unwrap_or(EMPTY_STR);
                    out.push_str(all);
                    i += 2;
                    continue;
                }
                if next_ch == '$' {
                    out.push_str(DEFAULT_VIRTUAL_SHELL_PID);
                    i += 2;
                    continue;
                }
                if next_ch.is_ascii_digit() {
                    let key = next_ch.to_string();
                    if let Some(val) = env.get_var(&key) {
                        out.push_str(val);
                    }
                    i += 2;
                    continue;
                }
            }
            if chars.get(i + 1) == Some(&'{')
                && let Some((inner_expr, next_idx)) = extract_braced_expr(&chars, i + 2)
            {
                let expanded_val = evaluate_braced_parameter(&inner_expr, env);
                out.push_str(&expanded_val);
                i = next_idx;
                continue;
            }
            if chars
                .get(i + 1)
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == '_')
            {
                let mut end = i + 1;
                while let Some(&c) = chars.get(end) {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let name: String = chars.get(i + 1..end).unwrap_or(&[]).iter().collect();
                if let Some(val) = env.get_var(&name) {
                    out.push_str(val);
                }
                i = end;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn extract_double_paren_expr(chars: &[char], start_idx: usize) -> Option<(String, usize)> {
    let mut depth = 1usize;
    let mut idx = start_idx;
    let mut expr = String::new();
    while let Some(&c) = chars.get(idx) {
        if c == '(' && chars.get(idx + 1) == Some(&'(') {
            depth += 1;
            expr.push('(');
            expr.push('(');
            idx += 2;
            continue;
        }
        if c == ')' && chars.get(idx + 1) == Some(&')') {
            depth -= 1;
            if depth == 0 {
                return Some((expr, idx + 2));
            }
            expr.push(')');
            expr.push(')');
            idx += 2;
            continue;
        }
        expr.push(c);
        idx += 1;
    }
    None
}

fn extract_braced_expr(chars: &[char], start_idx: usize) -> Option<(String, usize)> {
    let mut depth = 1usize;
    let mut idx = start_idx;
    let mut expr = String::new();
    while let Some(&c) = chars.get(idx) {
        if c == '{' {
            depth += 1;
            expr.push(c);
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Some((expr, idx + 1));
            }
            expr.push(c);
        } else {
            expr.push(c);
        }
        idx += 1;
    }
    None
}

fn evaluate_braced_parameter(inner: &str, env: &mut BoxEnv) -> String {
    if let Some(var_name) = inner.strip_prefix(MOD_STRIP_SHORTEST_PREFIX)
        && !var_name.is_empty()
        && var_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        let val = env.get_var(var_name).unwrap_or(EMPTY_STR);
        return val.chars().count().to_string();
    }

    let name_len = inner
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .map(char::len_utf8)
        .sum::<usize>();
    if name_len == 0 {
        return String::new();
    }
    let name = inner.get(..name_len).unwrap_or(EMPTY_STR);
    let rest = inner.get(name_len..).unwrap_or(EMPTY_STR);
    let current_opt = env.get_var(name).map(ToOwned::to_owned);

    if rest.is_empty() {
        return if let Some(v) = current_opt {
            v
        } else {
            tracing::trace!(var = name, "Unset shell variable expanded to empty string");
            String::new()
        };
    }

    if let Some(def_raw) = rest.strip_prefix(MOD_DEFAULT_EMPTY) {
        let def_expanded = expand_env_vars_mut(def_raw, env);
        return match current_opt {
            Some(v) if !v.is_empty() => v,
            _ => def_expanded,
        };
    }
    if let Some(def_raw) = rest.strip_prefix(MOD_DEFAULT_UNSET) {
        let def_expanded = expand_env_vars_mut(def_raw, env);
        return current_opt.unwrap_or(def_expanded);
    }
    if let Some(def_raw) = rest.strip_prefix(MOD_ASSIGN_EMPTY) {
        return match current_opt {
            Some(v) if !v.is_empty() => v,
            _ => {
                let def_expanded = expand_env_vars_mut(def_raw, env);
                env.set_var(name, &def_expanded);
                def_expanded
            }
        };
    }
    if let Some(def_raw) = rest.strip_prefix(MOD_ASSIGN_UNSET) {
        return if let Some(v) = current_opt {
            v
        } else {
            let def_expanded = expand_env_vars_mut(def_raw, env);
            env.set_var(name, &def_expanded);
            def_expanded
        };
    }
    if let Some(alt_raw) = rest.strip_prefix(MOD_ALT_NONEMPTY) {
        return match current_opt {
            Some(v) if !v.is_empty() => expand_env_vars_mut(alt_raw, env),
            _ => String::new(),
        };
    }
    if let Some(alt_raw) = rest.strip_prefix(MOD_ALT_SET) {
        return match current_opt {
            Some(_) => expand_env_vars_mut(alt_raw, env),
            None => String::new(),
        };
    }

    let val = if let Some(v) = current_opt {
        v
    } else {
        tracing::trace!(
            var = name,
            "Unset shell variable for pattern strip expanded to empty"
        );
        String::new()
    };
    apply_braced_pattern_modifier(val, rest, env)
}

fn apply_braced_pattern_modifier(val: String, rest: &str, env: &mut BoxEnv) -> String {
    if let Some(pat_raw) = rest.strip_prefix(MOD_STRIP_LONGEST_PREFIX) {
        let pat = expand_env_vars_mut(pat_raw, env);
        return strip_prefix_glob(&val, &pat, true);
    }
    if let Some(pat_raw) = rest.strip_prefix(MOD_STRIP_SHORTEST_PREFIX) {
        let pat = expand_env_vars_mut(pat_raw, env);
        return strip_prefix_glob(&val, &pat, false);
    }
    if let Some(pat_raw) = rest.strip_prefix(MOD_STRIP_LONGEST_SUFFIX) {
        let pat = expand_env_vars_mut(pat_raw, env);
        return strip_suffix_glob(&val, &pat, true);
    }
    if let Some(pat_raw) = rest.strip_prefix(MOD_STRIP_SHORTEST_SUFFIX) {
        let pat = expand_env_vars_mut(pat_raw, env);
        return strip_suffix_glob(&val, &pat, false);
    }
    if let Some(sub_raw) = rest.strip_prefix(MOD_REPLACE_ALL_PREFIX) {
        let (pat, repl) = sub_raw
            .split_once(MOD_REPLACE_ONE_PREFIX)
            .unwrap_or((sub_raw, EMPTY_STR));
        return if pat.is_empty() {
            val
        } else {
            val.replace(pat, repl)
        };
    }
    if let Some(sub_raw) = rest.strip_prefix(MOD_REPLACE_ONE_PREFIX) {
        let (pat, repl) = sub_raw
            .split_once(MOD_REPLACE_ONE_PREFIX)
            .unwrap_or((sub_raw, EMPTY_STR));
        return if pat.is_empty() {
            val
        } else {
            val.replacen(pat, repl, 1)
        };
    }

    val
}

fn strip_prefix_glob(value: &str, pattern: &str, longest: bool) -> String {
    let mut split_points: Vec<usize> = value.char_indices().map(|(i, _)| i).collect();
    split_points.push(value.len());
    if longest {
        for &idx in split_points.iter().rev() {
            let prefix = value.get(..idx).unwrap_or(EMPTY_STR);
            if glob_match(pattern, prefix) {
                return value.get(idx..).unwrap_or(EMPTY_STR).to_owned();
            }
        }
    } else {
        for &idx in &split_points {
            let prefix = value.get(..idx).unwrap_or(EMPTY_STR);
            if glob_match(pattern, prefix) {
                return value.get(idx..).unwrap_or(EMPTY_STR).to_owned();
            }
        }
    }
    value.to_owned()
}

fn strip_suffix_glob(value: &str, pattern: &str, longest: bool) -> String {
    let mut split_points: Vec<usize> = value.char_indices().map(|(i, _)| i).collect();
    split_points.push(value.len());
    if longest {
        for &idx in &split_points {
            let suffix = value.get(idx..).unwrap_or(EMPTY_STR);
            if glob_match(pattern, suffix) {
                return value.get(..idx).unwrap_or(EMPTY_STR).to_owned();
            }
        }
    } else {
        for &idx in split_points.iter().rev() {
            let suffix = value.get(idx..).unwrap_or(EMPTY_STR);
            if glob_match(pattern, suffix) {
                return value.get(..idx).unwrap_or(EMPTY_STR).to_owned();
            }
        }
    }
    value.to_owned()
}

/// Evaluates a POSIX shell glob pattern (`*`, `?`, `[abc]`, `[!a-z]`) against `text`.
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p_chars: Vec<char> = pattern.chars().collect();
    let t_chars: Vec<char> = text.chars().collect();
    glob_match_slice(&p_chars, &t_chars)
}

fn glob_match_slice(pat: &[char], txt: &[char]) -> bool {
    let mut p_idx = 0usize;
    let mut t_idx = 0usize;
    let mut star_p: Option<usize> = None;
    let mut star_t = 0usize;

    while t_idx < txt.len() {
        let p_ch = pat.get(p_idx).copied();
        let Some(&t_ch) = txt.get(t_idx) else { break };
        if p_ch == Some('?') {
            p_idx += 1;
            t_idx += 1;
        } else if p_ch == Some('[') {
            if let Some((matched, next_p)) = match_char_class(pat, p_idx + 1, t_ch)
                && matched
            {
                p_idx = next_p;
                t_idx += 1;
                continue;
            }
            if let Some(sp) = star_p {
                p_idx = sp + 1;
                star_t += 1;
                t_idx = star_t;
            } else {
                return false;
            }
        } else if p_ch == Some('*') {
            star_p = Some(p_idx);
            star_t = t_idx;
            p_idx += 1;
        } else if p_ch == Some(t_ch) {
            p_idx += 1;
            t_idx += 1;
        } else if let Some(sp) = star_p {
            p_idx = sp + 1;
            star_t += 1;
            t_idx = star_t;
        } else {
            return false;
        }
    }

    while pat.get(p_idx) == Some(&'*') {
        p_idx += 1;
    }
    p_idx == pat.len()
}

fn match_char_class(pat: &[char], start_idx: usize, target: char) -> Option<(bool, usize)> {
    let mut idx = start_idx;
    let negate = matches!(pat.get(idx), Some('!' | '^'));
    if negate {
        idx += 1;
    }
    let mut matched = false;
    let mut found_close = false;
    while let Some(&c) = pat.get(idx) {
        if c == ']' && idx > start_idx {
            found_close = true;
            idx += 1;
            break;
        }
        if pat.get(idx + 1) == Some(&'-')
            && let Some(&end_c) = pat.get(idx + 2)
            && end_c != ']'
        {
            if target >= c && target <= end_c {
                matched = true;
            }
            idx += 3;
            continue;
        }
        if c == target {
            matched = true;
        }
        idx += 1;
    }
    found_close.then_some((if negate { !matched } else { matched }, idx))
}

/// Expands unquoted glob patterns (`*`, `?`, `[...]`, `**`) in `words` against `vfs`,
/// preserving each word's pre-expansion `allow_redirect` eligibility.
#[must_use]
pub fn expand_vfs_globs_for_stage_words(
    words: Vec<(ShellTokenWord, bool)>,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Vec<ExpandedShellToken> {
    let mut out = Vec::with_capacity(words.len());
    for (word, allow_redirect) in words {
        if word.quoted || !contains_glob_meta(&word.text) {
            out.push(ExpandedShellToken {
                text: word.text,
                allow_redirect,
            });
            continue;
        }
        let matches = match_glob_in_vfs(&word.text, vfs, env);
        if matches.is_empty() {
            out.push(ExpandedShellToken {
                text: word.text,
                allow_redirect,
            });
        } else {
            out.extend(matches.into_iter().map(|text| ExpandedShellToken {
                text,
                allow_redirect: false,
            }));
        }
    }
    out
}

/// Expands unquoted glob patterns (`*`, `?`, `[...]`, `**`) in `words` against `vfs`.
#[must_use]
pub fn expand_vfs_globs_for_words(
    words: Vec<ShellTokenWord>,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Vec<String> {
    expand_vfs_globs_for_stage_words(words.into_iter().map(|w| (w, false)).collect(), vfs, env)
        .into_iter()
        .map(|tok| tok.text)
        .collect()
}

fn contains_glob_meta(s: &str) -> bool {
    if matches!(
        s,
        BRACKET_OPEN | BRACKET_CLOSE | DBL_BRACKET_OPEN | DBL_BRACKET_CLOSE
    ) || s.starts_with('-')
    {
        return false;
    }
    s.contains('*') || s.contains('?') || (s.contains('[') && s.contains(']'))
}

fn match_glob_in_vfs(pattern: &str, vfs: &dyn BoxVfs, env: &BoxEnv) -> Vec<String> {
    let is_abs = pattern.starts_with('/');
    let has_dot_slash = pattern.starts_with(DOT_SLASH_PREFIX);
    let clean_pat = pattern.strip_prefix(DOT_SLASH_PREFIX).unwrap_or(pattern);
    let segments: Vec<&str> = clean_pat.split('/').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return Vec::new();
    }

    let start_dir = if is_abs {
        SLASH_STR.to_owned()
    } else {
        env.cwd.clone()
    };

    let mut matched_paths = Vec::new();
    let mut visited_files = 0usize;
    let max_files = env.max_walk_files.min(MAX_GLOB_WALK_FILES);
    let params = GlobWalkParams {
        vfs,
        segments: &segments,
        is_abs,
        has_dot_slash,
        max_files,
    };
    walk_glob_segments(
        &params,
        &start_dir,
        EMPTY_STR,
        0,
        &mut visited_files,
        &mut matched_paths,
    );
    matched_paths.sort();
    matched_paths.dedup();
    matched_paths
}

struct GlobWalkParams<'a> {
    vfs: &'a dyn BoxVfs,
    segments: &'a [&'a str],
    is_abs: bool,
    has_dot_slash: bool,
    max_files: usize,
}

fn walk_glob_segments(
    params: &GlobWalkParams<'_>,
    current_abs_dir: &str,
    relative_accum: &str,
    seg_idx: usize,
    visited: &mut usize,
    results: &mut Vec<String>,
) {
    if *visited >= params.max_files {
        return;
    }
    let Some(&seg) = params.segments.get(seg_idx) else {
        return;
    };
    let is_last = seg_idx + 1 == params.segments.len();

    let Ok(entries) = params.vfs.list_dir(current_abs_dir) else {
        return;
    };

    if seg == GLOBSTAR_SEGMENT {
        if !is_last {
            walk_glob_segments(
                params,
                current_abs_dir,
                relative_accum,
                seg_idx + 1,
                visited,
                results,
            );
        }
        for entry in entries {
            *visited += 1;
            if *visited >= params.max_files || entry.name.starts_with('.') {
                continue;
            }
            let next_rel = if relative_accum.is_empty() {
                entry.name.clone()
            } else {
                format!("{relative_accum}/{}", entry.name)
            };
            if is_last {
                results.push(format_glob_result(
                    &entry.path,
                    &next_rel,
                    params.is_abs,
                    params.has_dot_slash,
                ));
            }
            if entry.kind == VfsNodeKind::Directory {
                walk_glob_segments(params, &entry.path, &next_rel, seg_idx, visited, results);
            }
        }
        return;
    }

    for entry in entries {
        *visited += 1;
        if *visited >= params.max_files {
            break;
        }
        if entry.name.starts_with('.') && !seg.starts_with('.') {
            continue;
        }
        if !glob_match(seg, &entry.name) {
            continue;
        }
        let next_rel = if relative_accum.is_empty() {
            entry.name.clone()
        } else {
            format!("{relative_accum}/{}", entry.name)
        };
        if is_last {
            results.push(format_glob_result(
                &entry.path,
                &next_rel,
                params.is_abs,
                params.has_dot_slash,
            ));
        } else if entry.kind == VfsNodeKind::Directory {
            walk_glob_segments(
                params,
                &entry.path,
                &next_rel,
                seg_idx + 1,
                visited,
                results,
            );
        }
    }
}

fn format_glob_result(abs_path: &str, rel_path: &str, is_abs: bool, has_dot_slash: bool) -> String {
    if is_abs {
        normalize_vfs_path(SLASH_STR, abs_path).unwrap_or_else(|_err| abs_path.to_owned())
    } else if has_dot_slash {
        format!("{DOT_SLASH_PREFIX}{rel_path}")
    } else if rel_path.is_empty() {
        DOT_STR.to_owned()
    } else {
        rel_path.to_owned()
    }
}
