//! Expression, concatenation, arithmetic, and `BEGIN`/`END` accumulator evaluator for `flm-box` `awk`.

use std::collections::BTreeMap;

use super::unescape_c_string;
use crate::applets_fs::parse_decimal_usize;

const MAX_AWK_COUNTER: usize = 1_000_000_000;
const INT_EPSILON: f64 = 1e-9;

#[derive(Debug, Clone, PartialEq)]
enum AwkToken {
    Str(String),
    Num(f64),
    Field(usize),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    LParen,
    RParen,
}

#[derive(Debug, Clone)]
enum AwkVal {
    Str(String),
    Num(f64),
}

impl AwkVal {
    fn into_display_string(self) -> String {
        match self {
            Self::Str(s) => s,
            Self::Num(v) => format_awk_number(v),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(v) => *v,
            Self::Str(s) => s.trim().parse::<f64>().unwrap_or(0.0),
        }
    }
}

fn format_awk_number(v: f64) -> String {
    if v.is_finite() && (v - v.round()).abs() < INT_EPSILON {
        format!("{v:.0}")
    } else {
        format!("{v}")
    }
}

/// Evaluates `awk` programs containing `BEGIN`, `END`, variable assignments/accumulators, or arithmetic.
#[must_use]
pub(crate) fn eval_awk_with_accumulators(
    prog: &str,
    field_sep: Option<&str>,
    input: &str,
) -> Option<String> {
    let has_accum_feature = prog.contains("BEGIN")
        || prog.contains("END")
        || prog.contains("+=")
        || prog.contains("-=")
        || prog.contains("*=")
        || prog.contains("/=")
        || prog.contains("++")
        || prog.contains("--");
    if !has_accum_feature {
        return None;
    }

    let (begin_part, rest_after_begin) = split_named_block(prog.trim(), "BEGIN");
    let (body_part, end_part) = extract_trailing_named_block(rest_after_begin, "END");

    let mut vars: BTreeMap<String, f64> = BTreeMap::new();
    let mut out_lines = Vec::new();

    if let Some(begin_src) = begin_part {
        exec_awk_action_block(begin_src, "", &[], &mut vars, 0, &mut out_lines);
    }

    let mut nr = 0usize;
    let trimmed_body = body_part.trim();
    for line in input.lines() {
        nr += 1;
        if trimmed_body.is_empty() {
            continue;
        }
        let fields: Vec<&str> = if let Some(sep) = field_sep {
            line.split(sep).collect()
        } else {
            line.split_whitespace().collect()
        };
        let (filter_pat, action_src) = split_optional_regex_filter(trimmed_body);
        if let Some(pat) = filter_pat
            && !line.contains(pat)
        {
            continue;
        }
        exec_awk_action_block(action_src, line, &fields, &mut vars, nr, &mut out_lines);
    }

    if let Some(end_src) = end_part {
        exec_awk_action_block(end_src, "", &[], &mut vars, nr, &mut out_lines);
    }

    if out_lines.is_empty() {
        Some(String::new())
    } else {
        Some(format!("{}\n", out_lines.join("\n")))
    }
}

fn split_named_block<'a>(src: &'a str, keyword: &str) -> (Option<&'a str>, &'a str) {
    let Some(after_kw) = src.strip_prefix(keyword) else {
        return (None, src);
    };
    if after_kw
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return (None, src);
    }
    let trimmed = after_kw.trim_start();
    if let Some((inside, rest)) = take_balanced_braces(trimmed) {
        (Some(inside), rest.trim())
    } else {
        (None, src)
    }
}

fn extract_trailing_named_block<'a>(src: &'a str, keyword: &str) -> (&'a str, Option<&'a str>) {
    let mut in_quotes = false;
    let mut depth = 0usize;
    let bytes = src.as_bytes();
    let kw_bytes = keyword.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' && in_quotes {
            i += 2;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth = depth.saturating_sub(1);
            } else if depth == 0
                && src.get(i..).is_some_and(|tail| tail.starts_with(keyword))
                && (i == 0
                    || bytes
                        .get(i.saturating_sub(1))
                        .is_none_or(|&prev| !is_ident_byte(prev)))
                && bytes
                    .get(i + kw_bytes.len())
                    .is_none_or(|&next_b| !is_ident_byte(next_b))
            {
                let before = src.get(..i).unwrap_or("").trim();
                let after = src.get(i + kw_bytes.len()..).unwrap_or("").trim();
                let end_body = take_balanced_braces(after).map_or(after, |(inside, _)| inside);
                return (before, Some(end_body));
            }
        }
        i += 1;
    }
    (src, None)
}

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn take_balanced_braces(src: &str) -> Option<(&str, &str)> {
    let inner_start = src.strip_prefix('{')?;
    let mut depth = 1usize;
    let mut in_quotes = false;
    let bytes = inner_start.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' && in_quotes {
            i += 2;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    let inside = inner_start.get(..i).unwrap_or("");
                    let rest = inner_start.get(i + 1..).unwrap_or("");
                    return Some((inside, rest));
                }
            }
        }
        i += 1;
    }
    None
}

fn split_optional_regex_filter(src: &str) -> (Option<&str>, &str) {
    let trimmed = src.trim();
    if let Some(rest) = trimmed.strip_prefix('/')
        && let Some((pat, rem)) = rest.split_once('/')
    {
        (Some(pat), rem.trim())
    } else {
        (None, trimmed)
    }
}

fn exec_awk_action_block(
    raw_block: &str,
    full_line: &str,
    fields: &[&str],
    vars: &mut BTreeMap<String, f64>,
    nr: usize,
    out_lines: &mut Vec<String>,
) {
    let inner = take_balanced_braces(raw_block.trim())
        .map_or_else(|| raw_block.trim(), |(inside, _)| inside.trim());
    for stmt in split_awk_statements(inner) {
        let s = stmt.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(rest) = strip_print_keyword(s) {
            out_lines.push(render_awk_print_expr(rest, full_line, fields, vars, nr));
        } else if let Some((var, rhs)) = s.split_once("+=") {
            let delta = eval_awk_expr_num(rhs.trim(), full_line, fields, vars, nr);
            *vars.entry(var.trim().to_owned()).or_insert(0.0) += delta;
        } else if let Some((var, rhs)) = s.split_once("-=") {
            let delta = eval_awk_expr_num(rhs.trim(), full_line, fields, vars, nr);
            *vars.entry(var.trim().to_owned()).or_insert(0.0) -= delta;
        } else if let Some((var, rhs)) = s.split_once("*=") {
            let factor = eval_awk_expr_num(rhs.trim(), full_line, fields, vars, nr);
            *vars.entry(var.trim().to_owned()).or_insert(0.0) *= factor;
        } else if let Some((var, rhs)) = s.split_once("/=") {
            let divisor = eval_awk_expr_num(rhs.trim(), full_line, fields, vars, nr);
            if divisor.abs() > f64::EPSILON {
                *vars.entry(var.trim().to_owned()).or_insert(0.0) /= divisor;
            }
        } else if let Some(var) = s.strip_suffix("++").or_else(|| s.strip_prefix("++")) {
            *vars.entry(var.trim().to_owned()).or_insert(0.0) += 1.0;
        } else if let Some(var) = s.strip_suffix("--").or_else(|| s.strip_prefix("--")) {
            *vars.entry(var.trim().to_owned()).or_insert(0.0) -= 1.0;
        } else if let Some((var, rhs)) = split_plain_assignment(s) {
            let val = eval_awk_expr_num(rhs.trim(), full_line, fields, vars, nr);
            vars.insert(var.trim().to_owned(), val);
        }
    }
}

fn strip_print_keyword(stmt: &str) -> Option<&str> {
    let rest = stmt.strip_prefix("print")?;
    if rest.is_empty() {
        return Some("");
    }
    if rest.starts_with(char::is_whitespace) || rest.starts_with('"') || rest.starts_with('(') {
        Some(rest.trim())
    } else {
        None
    }
}

fn split_plain_assignment(stmt: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = stmt.split_once('=')?;
    if lhs.ends_with(['!', '<', '>', '=']) || rhs.starts_with('=') {
        return None;
    }
    let ident = lhs.trim();
    if !ident.is_empty() && ident.bytes().all(is_ident_byte) {
        Some((ident, rhs))
    } else {
        None
    }
}

fn split_awk_statements(src: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0usize;
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' && in_quotes {
            i += 2;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && (b == b';' || b == b'\n') {
            if let Some(seg) = src.get(start..i) {
                out.push(seg);
            }
            start = i + 1;
        }
        i += 1;
    }
    if let Some(tail) = src.get(start..) {
        out.push(tail);
    }
    out
}

/// Renders an `awk` `print` argument list (`print a, "x=" b, c + d`) into one output line.
#[must_use]
pub(crate) fn render_awk_print_expr(
    expr: &str,
    full_line: &str,
    fields: &[&str],
    vars: &BTreeMap<String, f64>,
    nr: usize,
) -> String {
    let trimmed = expr.trim();
    if trimmed.is_empty() || trimmed == "$0" {
        return full_line.to_owned();
    }
    let items = split_awk_comma_args(trimmed);
    let mut rendered = Vec::with_capacity(items.len());
    for item in items {
        let val = eval_awk_expr(item.trim(), full_line, fields, vars, nr);
        rendered.push(val.into_display_string());
    }
    rendered.join(" ")
}

fn split_awk_comma_args(expr: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut in_quotes = false;
    let mut paren_depth = 0usize;
    let mut start = 0usize;
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' && in_quotes {
            i += 2;
            continue;
        }
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                paren_depth = paren_depth.saturating_sub(1);
            } else if b == b',' && paren_depth == 0 {
                if let Some(seg) = expr.get(start..i) {
                    items.push(seg);
                }
                start = i + 1;
            }
        }
        i += 1;
    }
    if let Some(tail) = expr.get(start..) {
        items.push(tail);
    }
    items
}

fn eval_awk_expr_num(
    expr: &str,
    full_line: &str,
    fields: &[&str],
    vars: &BTreeMap<String, f64>,
    nr: usize,
) -> f64 {
    eval_awk_expr(expr, full_line, fields, vars, nr).as_f64()
}

fn eval_awk_expr(
    expr: &str,
    full_line: &str,
    fields: &[&str],
    vars: &BTreeMap<String, f64>,
    nr: usize,
) -> AwkVal {
    let tokens = tokenize_awk_expr(expr);
    if tokens.is_empty() {
        return AwkVal::Str(String::new());
    }
    let mut cursor = AwkEvalCursor {
        tokens: &tokens,
        pos: 0,
        full_line,
        fields,
        vars,
        nr,
    };
    cursor.parse_concat()
}

fn tokenize_awk_expr(expr: &str) -> Vec<AwkToken> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(AwkToken::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(AwkToken::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(AwkToken::Star);
                i += 1;
            }
            '/' => {
                tokens.push(AwkToken::Slash);
                i += 1;
            }
            '%' => {
                tokens.push(AwkToken::Percent);
                i += 1;
            }
            '(' => {
                tokens.push(AwkToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(AwkToken::RParen);
                i += 1;
            }
            '"' => {
                i += 1;
                let mut raw = String::new();
                while let Some(&c) = chars.get(i) {
                    if c == '\\' {
                        raw.push(c);
                        if let Some(&esc) = chars.get(i + 1) {
                            raw.push(esc);
                            i += 2;
                            continue;
                        }
                    } else if c == '"' {
                        i += 1;
                        break;
                    } else {
                        raw.push(c);
                    }
                    i += 1;
                }
                tokens.push(AwkToken::Str(unescape_c_string(&raw)));
            }
            '$' => {
                i += 1;
                let mut digits = String::new();
                while let Some(&d) = chars.get(i) {
                    if d.is_ascii_digit() {
                        digits.push(d);
                        i += 1;
                    } else {
                        break;
                    }
                }
                if let Some(idx) = parse_decimal_usize(&digits) {
                    tokens.push(AwkToken::Field(idx));
                } else {
                    tokens.push(AwkToken::Str("$".to_owned()));
                }
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut num_s = String::new();
                while let Some(&d) = chars.get(i) {
                    if d.is_ascii_digit() || d == '.' {
                        num_s.push(d);
                        i += 1;
                    } else {
                        break;
                    }
                }
                let val = match num_s.parse::<f64>() {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::trace!(token = %num_s, error = %err, "awk invalid numeric literal");
                        0.0
                    }
                };
                tokens.push(AwkToken::Num(val));
            }
            _ => {
                let mut ident = String::new();
                while let Some(&c) = chars.get(i) {
                    if c.is_whitespace()
                        || matches!(c, '+' | '-' | '*' | '/' | '%' | '(' | ')' | '"')
                    {
                        break;
                    }
                    ident.push(c);
                    i += 1;
                }
                tokens.push(AwkToken::Ident(ident));
            }
        }
    }
    tokens
}

struct AwkEvalCursor<'a> {
    tokens: &'a [AwkToken],
    pos: usize,
    full_line: &'a str,
    fields: &'a [&'a str],
    vars: &'a BTreeMap<String, f64>,
    nr: usize,
}

impl AwkEvalCursor<'_> {
    fn peek(&self) -> Option<&AwkToken> {
        self.tokens.get(self.pos)
    }

    fn parse_concat(&mut self) -> AwkVal {
        let first = self.parse_add_sub();
        if self.peek().is_none() || matches!(self.peek(), Some(AwkToken::RParen)) {
            return first;
        }
        let mut joined = first.into_display_string();
        while let Some(tok) = self.peek() {
            if matches!(tok, AwkToken::RParen) {
                break;
            }
            let next_part = self.parse_add_sub();
            joined.push_str(&next_part.into_display_string());
        }
        AwkVal::Str(joined)
    }

    fn parse_add_sub(&mut self) -> AwkVal {
        let mut acc = self.parse_mul_div();
        while let Some(tok) = self.peek() {
            match tok {
                AwkToken::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div();
                    acc = AwkVal::Num(acc.as_f64() + rhs.as_f64());
                }
                AwkToken::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div();
                    acc = AwkVal::Num(acc.as_f64() - rhs.as_f64());
                }
                _ => break,
            }
        }
        acc
    }

    fn parse_mul_div(&mut self) -> AwkVal {
        let mut acc = self.parse_unary();
        while let Some(tok) = self.peek() {
            match tok {
                AwkToken::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary();
                    acc = AwkVal::Num(acc.as_f64() * rhs.as_f64());
                }
                AwkToken::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary().as_f64();
                    acc = AwkVal::Num(if rhs.abs() > f64::EPSILON {
                        acc.as_f64() / rhs
                    } else {
                        0.0
                    });
                }
                AwkToken::Percent => {
                    self.pos += 1;
                    let rhs = self.parse_unary().as_f64();
                    acc = AwkVal::Num(if rhs.abs() > f64::EPSILON {
                        acc.as_f64() % rhs
                    } else {
                        0.0
                    });
                }
                _ => break,
            }
        }
        acc
    }

    fn parse_unary(&mut self) -> AwkVal {
        match self.peek() {
            Some(AwkToken::Minus) => {
                self.pos += 1;
                AwkVal::Num(-self.parse_unary().as_f64())
            }
            Some(AwkToken::Plus) => {
                self.pos += 1;
                AwkVal::Num(self.parse_unary().as_f64())
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> AwkVal {
        let Some(tok) = self.tokens.get(self.pos).cloned() else {
            return AwkVal::Str(String::new());
        };
        self.pos += 1;
        match tok {
            AwkToken::Str(s) => AwkVal::Str(s),
            AwkToken::Num(n) => AwkVal::Num(n),
            AwkToken::Field(0) => AwkVal::Str(self.full_line.to_owned()),
            AwkToken::Field(idx) => {
                let s = self.fields.get(idx - 1).copied().unwrap_or("");
                AwkVal::Str(s.to_owned())
            }
            AwkToken::Ident(name) => {
                if name == "NR" {
                    let capped = u32::try_from(self.nr.min(MAX_AWK_COUNTER)).map_or(0.0, f64::from);
                    AwkVal::Num(capped)
                } else if name == "NF" {
                    let capped = u32::try_from(self.fields.len().min(MAX_AWK_COUNTER))
                        .map_or(0.0, f64::from);
                    AwkVal::Num(capped)
                } else if let Some(&v) = self.vars.get(&name) {
                    AwkVal::Num(v)
                } else {
                    AwkVal::Str(String::new())
                }
            }
            AwkToken::LParen => {
                let val = self.parse_concat();
                if matches!(self.peek(), Some(AwkToken::RParen)) {
                    self.pos += 1;
                }
                val
            }
            AwkToken::RParen
            | AwkToken::Plus
            | AwkToken::Minus
            | AwkToken::Star
            | AwkToken::Slash
            | AwkToken::Percent => AwkVal::Str(String::new()),
        }
    }
}
