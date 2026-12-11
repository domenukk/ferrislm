//! Lexical delimiter, quote, comment, raw-string, and interpolation scanner for [`super::analyze_file_syntax_diagnostics`].

use super::{
    CODE_SYNTAX_DELIMITER, CODE_SYNTAX_UNCLOSED, DiagnosticSeverity, EXT_C, EXT_CC, EXT_CPP,
    EXT_CXX, EXT_DART, EXT_GO, EXT_H, EXT_HPP, FileDiagnostic,
};

#[cfg(feature = "tool-webview")]
pub(super) fn extract_line_col_from_ts_error(source: &str, err_msg: &str) -> (usize, usize) {
    let parse_offset_after = |marker: &str| -> Option<usize> {
        let idx = err_msg.find(marker)?;
        let digits: String = err_msg[idx + marker.len()..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        match digits.parse::<usize>() {
            Ok(n) => Some(n),
            Err(parse_err) => {
                tracing::trace!(error = %parse_err, "failed parsing SourceOffset digits");
                None
            }
        }
    };
    let Some(raw_off) =
        parse_offset_after("SourceOffset(").or_else(|| parse_offset_after("Span { start: "))
    else {
        return (1, 1);
    };
    let clamped = raw_off.min(source.len());
    let prefix = source.get(..clamped).unwrap_or("");
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = prefix
        .rsplit('\n')
        .next()
        .map_or(1, |tail| tail.chars().count() + 1);
    (line, col)
}

fn count_leading_matching_chars(
    chars: &std::iter::Peekable<std::str::Chars<'_>>,
    target: char,
) -> usize {
    chars.clone().take_while(|&c| c == target).count()
}

fn consume_n_chars(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    count: usize,
    col: &mut usize,
) {
    for _ in 0..count {
        if chars.next().is_some() {
            *col += 1;
        }
    }
}

fn try_open_cpp_raw_string(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    col: &mut usize,
) -> Option<String> {
    if chars.peek() != Some(&'"') {
        return None;
    }
    let mut lookahead = chars.clone().skip(1);
    let mut delim = String::new();
    for next_ch in &mut lookahead {
        if next_ch == '(' {
            consume_n_chars(chars, 1 + delim.chars().count() + 1, col);
            return Some(format!("){delim}\""));
        }
        if delim.len() >= 16 || next_ch.is_whitespace() || next_ch == '\\' || next_ch == ')' {
            return None;
        }
        delim.push(next_ch);
    }
    None
}

#[derive(Default)]
struct ScannerState {
    stack: Vec<(char, usize, usize)>,
    interp_stack: Vec<(char, bool, usize)>,
    active_quote: Option<char>,
    active_triple_quote: bool,
    active_raw_quote: bool,
    active_cpp_raw_end: Option<String>,
    in_line_comment: bool,
    block_comment_depth: usize,
    escaped: bool,
    in_number_token: bool,
    prev_char: Option<char>,
    prev_prev_char: Option<char>,
    line: usize,
    col: usize,
}

impl ScannerState {
    const fn record_prev(&mut self, ch: char) {
        self.prev_prev_char = self.prev_char;
        self.prev_char = Some(ch);
    }
}

pub(super) fn check_balanced_delimiters(
    raw_path: &str,
    content: &str,
    ext: &str,
) -> Vec<FileDiagnostic> {
    let is_go = ext == EXT_GO;
    let is_dart = ext == EXT_DART;
    let is_c_like = matches!(ext, EXT_C | EXT_CC | EXT_CPP | EXT_CXX | EXT_H | EXT_HPP);
    let is_cpp = matches!(ext, EXT_CC | EXT_CPP | EXT_CXX | EXT_H | EXT_HPP);
    let mut st = ScannerState {
        line: 1,
        ..ScannerState::default()
    };
    let mut chars = content.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\r' && chars.peek() == Some(&'\n') {
            continue;
        }
        if ch == '\n' {
            st.line += 1;
            st.col = 0;
            st.in_line_comment = false;
            st.in_number_token = false;
            if st.active_cpp_raw_end.is_none()
                && let Some(q) = st.active_quote
            {
                let is_multiline = st.active_triple_quote || (is_go && q == '`');
                if !is_multiline && !st.escaped {
                    st.active_quote = None;
                    st.active_raw_quote = false;
                }
            }
            st.escaped = false;
            st.record_prev('\n');
            continue;
        }
        st.col += 1;

        if let Some(ref end_seq) = st.active_cpp_raw_end {
            if ch == ')' {
                let rest = &end_seq[1..];
                let rest_len = rest.chars().count();
                if chars.clone().take(rest_len).eq(rest.chars()) {
                    consume_n_chars(&mut chars, rest_len, &mut st.col);
                    st.active_cpp_raw_end = None;
                    st.record_prev('"');
                    continue;
                }
            }
            st.record_prev(ch);
            continue;
        }

        if st.in_line_comment {
            st.record_prev(ch);
            continue;
        }
        if st.block_comment_depth > 0 {
            if is_dart && ch == '/' && chars.peek() == Some(&'*') {
                consume_n_chars(&mut chars, 1, &mut st.col);
                st.block_comment_depth += 1;
                st.prev_prev_char = Some('/');
                st.prev_char = Some('*');
            } else if ch == '*' && chars.peek() == Some(&'/') {
                consume_n_chars(&mut chars, 1, &mut st.col);
                st.block_comment_depth -= 1;
                st.prev_prev_char = Some('*');
                st.prev_char = Some('/');
            } else {
                st.record_prev(ch);
            }
            continue;
        }
        if let Some(quote_char) = st.active_quote {
            handle_quoted_char(ch, quote_char, is_go, is_dart, &mut chars, &mut st);
            continue;
        }

        if ch == '/' && chars.peek() == Some(&'/') {
            st.in_line_comment = true;
            st.in_number_token = false;
            st.record_prev(ch);
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'*') {
            consume_n_chars(&mut chars, 1, &mut st.col);
            st.block_comment_depth = 1;
            st.in_number_token = false;
            st.prev_prev_char = Some('/');
            st.prev_char = Some('*');
            continue;
        }
        if is_c_like
            && st.in_number_token
            && ch == '\''
            && chars.peek().is_some_and(char::is_ascii_hexdigit)
        {
            st.record_prev(ch);
            continue;
        }
        if !st.in_number_token
            && ch.is_ascii_digit()
            && !st
                .prev_char
                .is_some_and(|p| p.is_ascii_alphanumeric() || p == '_')
        {
            st.in_number_token = true;
        } else if st.in_number_token && !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '.') {
            st.in_number_token = false;
        }
        if is_cpp
            && ch == 'R'
            && !st
                .prev_char
                .is_some_and(|p| p.is_ascii_alphanumeric() || p == '_')
            && let Some(end_seq) = try_open_cpp_raw_string(&mut chars, &mut st.col)
        {
            st.active_cpp_raw_end = Some(end_seq);
            st.record_prev('(');
            continue;
        }
        if ch == '"' || ch == '\'' || (is_go && ch == '`') {
            st.active_raw_quote = is_dart
                && st.prev_char == Some('r')
                && !st
                    .prev_prev_char
                    .is_some_and(|p| p.is_ascii_alphanumeric() || p == '_');
            if is_dart && count_leading_matching_chars(&chars, ch) >= 2 {
                consume_n_chars(&mut chars, 2, &mut st.col);
                st.active_triple_quote = true;
            }
            st.active_quote = Some(ch);
            st.record_prev(ch);
            continue;
        }
        st.record_prev(ch);

        if let Some(diag) = handle_delimiter_char(raw_path, ch, &mut st) {
            return vec![diag];
        }
    }

    if let Some((open, open_line, open_col)) = st.stack.pop() {
        return vec![FileDiagnostic {
            file: raw_path.to_owned(),
            line: open_line,
            column: open_col,
            severity: DiagnosticSeverity::Error,
            message: format!("unclosed delimiter `{open}`"),
            code: Some(CODE_SYNTAX_UNCLOSED.to_owned()),
        }];
    }
    Vec::new()
}

fn handle_quoted_char(
    ch: char,
    quote_char: char,
    is_go: bool,
    is_dart: bool,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    st: &mut ScannerState,
) {
    let honors_backslash = !(st.active_raw_quote || is_go && quote_char == '`');
    if st.escaped {
        st.escaped = false;
    } else if honors_backslash && ch == '\\' {
        st.escaped = true;
    } else if is_dart && !st.active_raw_quote && ch == '$' && chars.peek() == Some(&'{') {
        consume_n_chars(chars, 1, &mut st.col);
        st.interp_stack
            .push((quote_char, st.active_triple_quote, st.stack.len()));
        st.stack.push(('{', st.line, st.col));
        st.active_quote = None;
        st.active_triple_quote = false;
        st.prev_prev_char = Some('$');
        st.prev_char = Some('{');
        return;
    } else if ch == quote_char {
        if st.active_triple_quote {
            let run = count_leading_matching_chars(chars, quote_char);
            if run >= 2 {
                if run > 2 {
                    consume_n_chars(chars, run - 2, &mut st.col);
                }
                consume_n_chars(chars, 2, &mut st.col);
                st.active_quote = None;
                st.active_triple_quote = false;
                st.active_raw_quote = false;
            }
        } else {
            st.active_quote = None;
            st.active_raw_quote = false;
        }
    }
    st.record_prev(ch);
}

fn handle_delimiter_char(
    raw_path: &str,
    ch: char,
    st: &mut ScannerState,
) -> Option<FileDiagnostic> {
    match ch {
        '{' | '(' | '[' => {
            st.stack.push((ch, st.line, st.col));
            None
        }
        '}' | ')' | ']' => {
            let expected_open = match ch {
                ')' => '(',
                ']' => '[',
                _ => '{',
            };
            match st.stack.pop() {
                Some((open, _, _)) if open == expected_open => {
                    if ch == '}'
                        && let Some(&(saved_q, saved_triple, saved_depth)) = st.interp_stack.last()
                        && st.stack.len() == saved_depth
                    {
                        st.interp_stack.pop();
                        st.active_quote = Some(saved_q);
                        st.active_triple_quote = saved_triple;
                    }
                    None
                }
                Some((open, open_line, open_col)) => Some(FileDiagnostic {
                    file: raw_path.to_owned(),
                    line: st.line,
                    column: st.col,
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "mismatched closing delimiter `{ch}` (opened `{open}` at {open_line}:{open_col})"
                    ),
                    code: Some(CODE_SYNTAX_DELIMITER.to_owned()),
                }),
                None => Some(FileDiagnostic {
                    file: raw_path.to_owned(),
                    line: st.line,
                    column: st.col,
                    severity: DiagnosticSeverity::Error,
                    message: format!("unexpected closing delimiter `{ch}`"),
                    code: Some(CODE_SYNTAX_DELIMITER.to_owned()),
                }),
            }
        }
        _ => None,
    }
}
