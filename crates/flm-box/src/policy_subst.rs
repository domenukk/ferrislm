//! ANSI-C `$'...'` decoding, `case ... in ... esac`-aware `$(...)` substitution scanning,
//! command-substitution extraction, and GNU `env -S` escape decoding for [`crate::policy`].

/// Returns `true` if `prev` is a valid preceding boundary for an unquoted POSIX `#` comment.
#[must_use]
pub(crate) const fn is_comment_boundary_prev(prev: Option<&char>) -> bool {
    match prev {
        None => true,
        Some(&p) => p.is_ascii_whitespace() || matches!(p, '|' | '&' | ';' | '(' | ')' | '\n'),
    }
}

/// Decodes a bash/zsh ANSI-C `$'...'` span starting at `start` (`chars[start] == '$'`,
/// `chars[start + 1] == '\''`).
///
/// First locates the closing `'` from `start + 2` using pure 1-character `\` escape skipping,
/// then decodes ANSI-C escapes strictly within `&chars[start + 2 .. end]`.
/// Returns `(decoded_string, next_index, is_closed)`.
#[must_use]
pub(crate) fn consume_ansi_c_dollar_quote(chars: &[char], start: usize) -> (String, usize, bool) {
    let body_start = start.saturating_add(2);
    let mut scan = body_start;
    let mut end = chars.len();
    let mut closed = false;
    while let Some(&c) = chars.get(scan) {
        if c == '\\' {
            scan = scan.saturating_add(2).min(chars.len());
        } else if c == '\'' {
            end = scan;
            closed = true;
            break;
        } else {
            scan += 1;
        }
    }
    let next_index = if closed { end + 1 } else { scan };
    let inner = chars.get(body_start..end).unwrap_or(&[]);
    let mut i = 0usize;
    let mut decoded_bytes: Vec<u8> = Vec::new();
    while let Some(&c) = inner.get(i) {
        if c == '\\' {
            i += 1;
            let Some(&esc) = inner.get(i) else {
                decoded_bytes.push(b'\\');
                break;
            };
            match esc {
                'a' => {
                    decoded_bytes.push(0x07);
                    i += 1;
                }
                'b' => {
                    decoded_bytes.push(0x08);
                    i += 1;
                }
                'e' | 'E' => {
                    decoded_bytes.push(0x1b);
                    i += 1;
                }
                'f' => {
                    decoded_bytes.push(0x0c);
                    i += 1;
                }
                'n' => {
                    decoded_bytes.push(b'\n');
                    i += 1;
                }
                'r' => {
                    decoded_bytes.push(b'\r');
                    i += 1;
                }
                't' => {
                    decoded_bytes.push(b'\t');
                    i += 1;
                }
                'v' => {
                    decoded_bytes.push(0x0b);
                    i += 1;
                }
                '\\' | '\'' | '"' | '?' => {
                    decoded_bytes.push(esc as u8);
                    i += 1;
                }
                'c' => {
                    i += 1;
                    if let Some(&ctrl) = inner.get(i) {
                        let mut ubuf = [0u8; 4];
                        if let Some(&first_b) = ctrl.encode_utf8(&mut ubuf).as_bytes().first() {
                            decoded_bytes.push(first_b & 0x1f);
                        }
                        i += 1;
                    } else {
                        decoded_bytes.extend_from_slice(b"\\c");
                    }
                }
                'x' => {
                    i += 1;
                    let (val, used) = parse_radix_digits(inner, i, 2, 16);
                    if used > 0 {
                        decoded_bytes.push((val & 0xff) as u8);
                        i += used;
                    } else {
                        decoded_bytes.extend_from_slice(b"\\x");
                    }
                }
                'u' | 'U' => {
                    let max_d = if esc == 'u' { 4 } else { 8 };
                    i += 1;
                    let (val, used) = parse_radix_digits(inner, i, max_d, 16);
                    if used > 0
                        && let Some(uc) = char::from_u32(val)
                    {
                        let mut ubuf = [0u8; 4];
                        decoded_bytes.extend_from_slice(uc.encode_utf8(&mut ubuf).as_bytes());
                        i += used;
                    }
                }
                d if ('0'..='7').contains(&d) => {
                    let (val, used) = parse_radix_digits(inner, i, 3, 8);
                    decoded_bytes.push((val & 0xff) as u8);
                    i += used.max(1);
                }
                other => {
                    let mut ubuf = [0u8; 4];
                    decoded_bytes.extend_from_slice(other.encode_utf8(&mut ubuf).as_bytes());
                    i += 1;
                }
            }
        } else {
            let mut ubuf = [0u8; 4];
            decoded_bytes.extend_from_slice(c.encode_utf8(&mut ubuf).as_bytes());
            i += 1;
        }
    }
    (
        String::from_utf8_lossy(&decoded_bytes).into_owned(),
        next_index,
        closed,
    )
}

fn parse_radix_digits(chars: &[char], start: usize, max_digits: usize, radix: u32) -> (u32, usize) {
    let mut val = 0u32;
    let mut used = 0usize;
    while used < max_digits {
        let Some(&c) = chars.get(start + used) else {
            break;
        };
        let Some(d) = c.to_digit(radix) else {
            break;
        };
        val = val.saturating_mul(radix).saturating_add(d);
        used += 1;
    }
    (val, used)
}

/// Decodes GNU coreutils `env -S` (`--split-string`) escape sequences:
/// `\s`, `\_`, `\t`, `\n`, `\r`, `\f`, `\v`, `\"`, `\'`, `\\`, `\$`, and `\c` (truncate).
#[must_use]
pub(crate) fn decode_gnu_env_split_escapes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('s' | '_') => out.push(' '),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('f') => out.push('\x0c'),
                Some('v') => out.push('\x0b'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('$') => out.push('$'),
                Some('c') | None => break,
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseParsePhase {
    AwaitIn {
        base_depth: usize,
    },
    AwaitPatternClose {
        base_depth: usize,
        at_pattern_start: bool,
        has_leading_open_paren: bool,
    },
    InArmBody {
        base_depth: usize,
    },
}

const fn is_shell_kw_boundary(ch: Option<&char>) -> bool {
    match ch {
        None => true,
        Some(&c) => {
            c.is_ascii_whitespace() || matches!(c, '(' | ')' | '{' | '}' | ';' | '|' | '&' | '\n')
        }
    }
}

fn match_keyword_at(chars: &[char], idx: usize, kw: &str) -> bool {
    if !is_shell_kw_boundary(idx.checked_sub(1).and_then(|p| chars.get(p))) {
        return false;
    }
    let mut offset = 0usize;
    for kw_ch in kw.chars() {
        if chars.get(idx + offset) != Some(&kw_ch) {
            return false;
        }
        offset += 1;
    }
    is_shell_kw_boundary(chars.get(idx + offset))
}

struct ParenSubState {
    depth: usize,
    case_stack: Vec<CaseParsePhase>,
    at_cmd_start: bool,
    inner: String,
}

impl ParenSubState {
    fn mark_pattern_non_leading_token(&mut self) {
        if let Some(CaseParsePhase::AwaitPatternClose {
            at_pattern_start, ..
        }) = self.case_stack.last_mut()
        {
            *at_pattern_start = false;
        }
    }

    fn step_case_keywords(&mut self, chars: &[char], i: &mut usize) -> bool {
        if self.at_cmd_start && match_keyword_at(chars, *i, "case") {
            self.case_stack.push(CaseParsePhase::AwaitIn {
                base_depth: self.depth,
            });
            self.inner.push_str("case");
            self.at_cmd_start = false;
            *i += 4;
            return true;
        }
        if let Some(&CaseParsePhase::AwaitIn { base_depth }) = self.case_stack.last()
            && self.depth == base_depth
            && match_keyword_at(chars, *i, "in")
        {
            if let Some(top) = self.case_stack.last_mut() {
                *top = CaseParsePhase::AwaitPatternClose {
                    base_depth,
                    at_pattern_start: true,
                    has_leading_open_paren: false,
                };
            }
            self.inner.push_str("in");
            self.at_cmd_start = false;
            *i += 2;
            return true;
        }
        if match_keyword_at(chars, *i, "esac") {
            let pops_case = match self.case_stack.last().copied() {
                Some(CaseParsePhase::AwaitPatternClose {
                    base_depth,
                    has_leading_open_paren,
                    ..
                }) => self.depth == base_depth && !has_leading_open_paren,
                Some(CaseParsePhase::InArmBody { base_depth }) => {
                    self.depth == base_depth && self.at_cmd_start
                }
                _ => false,
            };
            if pops_case {
                self.case_stack.pop();
                self.inner.push_str("esac");
                self.at_cmd_start = false;
                *i += 4;
                return true;
            }
        }
        if self.at_cmd_start {
            for kw in ["elif", "then", "else", "while", "until", "if", "do", "!"] {
                if match_keyword_at(chars, *i, kw) {
                    self.inner.push_str(kw);
                    *i += kw.len();
                    return true;
                }
            }
        }
        false
    }

    /// Handles `)` outside quotes, returning `true` when the outer `$(...)` closes (`depth == 0`).
    fn step_close_paren(&mut self) -> bool {
        if let Some(CaseParsePhase::AwaitPatternClose {
            base_depth,
            has_leading_open_paren,
            ..
        }) = self.case_stack.last().copied()
        {
            let target_depth = base_depth + usize::from(has_leading_open_paren);
            if self.depth == target_depth {
                if has_leading_open_paren {
                    self.depth -= 1;
                }
                if let Some(top) = self.case_stack.last_mut() {
                    *top = CaseParsePhase::InArmBody { base_depth };
                }
                self.inner.push(')');
                self.at_cmd_start = true;
            } else {
                self.depth = self.depth.saturating_sub(1);
                self.inner.push(')');
                self.at_cmd_start = false;
            }
            return false;
        }
        self.depth -= 1;
        if self.depth == 0 {
            return true;
        }
        self.inner.push(')');
        self.at_cmd_start = false;
        false
    }
}

/// Scans the inner body of a `$(...)`, `<(...)`, or `>(...)` substitution starting right after `(`
/// while tracking nested single quotes, double quotes, ANSI-C `$'...'` quotes, `case ... in ... esac`
/// pattern delimiters, comments, and `\` escapes.
/// Returns `(inner_text, is_unclosed)`.
#[must_use]
pub(crate) fn consume_paren_substitution(chars: &[char], cursor: &mut usize) -> (String, bool) {
    let mut st = ParenSubState {
        depth: 1,
        case_stack: Vec::new(),
        at_cmd_start: true,
        inner: String::new(),
    };
    let mut sub_in_single = false;
    let mut sub_in_double = false;
    let mut sub_in_dollar_single = false;
    let mut i = *cursor;

    while let Some(&c) = chars.get(i) {
        if sub_in_dollar_single {
            st.inner.push(c);
            if c == '\\' {
                if let Some(&nc) = chars.get(i + 1) {
                    st.inner.push(nc);
                    i += 2;
                    continue;
                }
            } else if c == '\'' {
                sub_in_dollar_single = false;
            }
            i += 1;
            continue;
        }
        if c == '\\' && !sub_in_single {
            st.inner.push(c);
            if let Some(&nc) = chars.get(i + 1) {
                if nc != '\n' {
                    st.mark_pattern_non_leading_token();
                }
                st.inner.push(nc);
                st.at_cmd_start = false;
                i += 2;
                continue;
            }
            st.mark_pattern_non_leading_token();
            i += 1;
            continue;
        }
        if !sub_in_single && !sub_in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            sub_in_dollar_single = true;
            st.mark_pattern_non_leading_token();
            st.at_cmd_start = false;
            st.inner.push_str("$'");
            i += 2;
            continue;
        }
        if c == '\'' && !sub_in_double {
            sub_in_single = !sub_in_single;
            st.mark_pattern_non_leading_token();
            st.at_cmd_start = false;
            st.inner.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !sub_in_single {
            sub_in_double = !sub_in_double;
            st.mark_pattern_non_leading_token();
            st.at_cmd_start = false;
            st.inner.push(c);
            i += 1;
            continue;
        }
        if !sub_in_single && !sub_in_double {
            if c == '#'
                && (i == *cursor
                    || is_comment_boundary_prev(i.checked_sub(1).and_then(|p| chars.get(p))))
            {
                while chars.get(i).is_some_and(|&cc| cc != '\n') {
                    i += 1;
                }
                continue;
            }
            if st.step_case_keywords(chars, &mut i) {
                continue;
            }
            if c == ';' && matches!(chars.get(i + 1), Some(&';' | &'&')) {
                let step = if chars.get(i + 1) == Some(&';') && chars.get(i + 2) == Some(&'&') {
                    3
                } else {
                    2
                };
                let entered_pattern = if let Some(&CaseParsePhase::InArmBody { base_depth }) =
                    st.case_stack.last()
                    && st.depth == base_depth
                    && let Some(top) = st.case_stack.last_mut()
                {
                    *top = CaseParsePhase::AwaitPatternClose {
                        base_depth,
                        at_pattern_start: true,
                        has_leading_open_paren: false,
                    };
                    true
                } else {
                    false
                };
                for off in 0..step {
                    if let Some(&sc) = chars.get(i + off) {
                        st.inner.push(sc);
                    }
                }
                st.at_cmd_start = !entered_pattern;
                i += step;
                continue;
            }
            if c == '(' {
                if let Some(CaseParsePhase::AwaitPatternClose {
                    base_depth,
                    at_pattern_start,
                    has_leading_open_paren,
                }) = st.case_stack.last_mut()
                    && st.depth == *base_depth
                {
                    if *at_pattern_start {
                        *has_leading_open_paren = true;
                    }
                    *at_pattern_start = false;
                }
                st.depth += 1;
                st.inner.push(c);
                st.at_cmd_start = true;
            } else if c == ')' {
                if st.step_close_paren() {
                    i += 1;
                    break;
                }
            } else if c == '\n' {
                st.inner.push(c);
                if !matches!(
                    st.case_stack.last(),
                    Some(CaseParsePhase::AwaitPatternClose { .. })
                ) {
                    st.at_cmd_start = true;
                }
            } else if matches!(c, ';' | '|' | '&' | '{') {
                st.mark_pattern_non_leading_token();
                st.inner.push(c);
                st.at_cmd_start = true;
            } else if c.is_whitespace() {
                st.inner.push(c);
            } else {
                st.mark_pattern_non_leading_token();
                st.inner.push(c);
                st.at_cmd_start = false;
            }
        } else {
            st.inner.push(c);
        }
        i += 1;
    }
    *cursor = i;
    (st.inner, st.depth != 0)
}

/// Extracts `$(...)`, `` `...` ``, `<(...)`, and `>(...)` substitutions outside single quotes.
/// Returns `(inner_commands, has_unclosed_substitution, has_process_substitution)`.
#[must_use]
pub(crate) fn extract_command_substitutions(input: &str) -> (Vec<String>, bool, bool) {
    let mut subs = Vec::new();
    let mut has_unclosed = false;
    let mut has_process_sub = false;
    let chars: Vec<char> = input.chars().collect();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            i += 2;
            continue;
        }
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_decoded, next_i, closed) = consume_ansi_c_dollar_quote(&chars, i);
            if !closed {
                has_unclosed = true;
            }
            i = next_i;
            continue;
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
            && ((ch == '$' && chars.get(i + 1) == Some(&'('))
                || (!in_double && matches!(ch, '<' | '>') && chars.get(i + 1) == Some(&'(')))
        {
            if matches!(ch, '<' | '>') {
                has_process_sub = true;
            }
            i += 2;
            let (inner, unclosed_sub) = consume_paren_substitution(&chars, &mut i);
            if unclosed_sub {
                has_unclosed = true;
            }
            subs.push(inner);
            continue;
        }
        if !in_single && ch == '`' {
            i += 1;
            let mut inner = String::new();
            let mut closed = false;
            while let Some(&c) = chars.get(i) {
                if c == '\\'
                    && let Some(&nc) = chars.get(i + 1)
                {
                    inner.push(nc);
                    i += 2;
                    continue;
                }
                if c == '`' {
                    closed = true;
                    i += 1;
                    break;
                }
                inner.push(c);
                i += 1;
            }
            if !closed {
                has_unclosed = true;
            }
            subs.push(inner);
            continue;
        }
        i += 1;
    }
    (subs, has_unclosed, has_process_sub)
}
