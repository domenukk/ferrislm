#![forbid(unsafe_code)]
//! Parsing, classification, and formatting helpers for [`super::MontyReplEngine`].

use std::collections::BTreeMap;

use monty_types::MontyObject;

const MAX_VAR_PREVIEW_BYTES: usize = 60;
const TRUNCATED_VAR_PREVIEW_CHARS: usize = 57;
pub(super) const TYPE_FUNCTION: &str = "function";
pub(super) const TYPE_CLASS: &str = "type";
const DEL_KEYWORD_PREFIX: &str = "del ";

pub(super) fn is_valid_python_ident(candidate: &str) -> bool {
    let mut chars = candidate.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn parse_del_ident_list(del_rest: &str) -> Option<Vec<String>> {
    let without_comment = del_rest.split('#').next().map_or("", str::trim);
    if without_comment.is_empty() {
        return None;
    }
    let mut idents = Vec::new();
    for raw_part in without_comment.split(',') {
        let stripped = raw_part.trim().trim_matches(['(', ')']).trim();
        if !is_valid_python_ident(stripped) {
            return None;
        }
        idents.push(stripped.to_owned());
    }
    if idents.is_empty() {
        None
    } else {
        Some(idents)
    }
}

pub(super) fn rewrite_top_level_del_statements(
    py_code: &str,
    pass_stmt: &str,
) -> Option<(String, Vec<String>)> {
    let mut deleted: Vec<String> = Vec::new();
    let mut rewritten_lines: Vec<String> = Vec::new();
    for line in py_code.lines() {
        let is_indented = line.starts_with([' ', '\t']);
        let trimmed = line.trim();
        if !is_indented && let Some(del_rest) = trimmed.strip_prefix(DEL_KEYWORD_PREFIX) {
            let names = parse_del_ident_list(del_rest)?;
            deleted.extend(names);
            rewritten_lines.push(pass_stmt.to_owned());
        } else if !is_indented && trimmed.contains(';') {
            let segments = split_top_level_semicolons(trimmed);
            let mut stmt_out: Vec<String> = Vec::new();
            let mut line_had_del = false;
            for seg in segments {
                let s = seg.trim();
                if let Some(del_rest) = s.strip_prefix(DEL_KEYWORD_PREFIX) {
                    let names = parse_del_ident_list(del_rest)?;
                    deleted.extend(names);
                    stmt_out.push(pass_stmt.to_owned());
                    line_had_del = true;
                } else if !s.is_empty() {
                    stmt_out.push(s.to_owned());
                }
            }
            if line_had_del {
                rewritten_lines.push(stmt_out.join("; "));
            } else {
                rewritten_lines.push(line.to_owned());
            }
        } else {
            rewritten_lines.push(line.to_owned());
        }
    }
    if deleted.is_empty() {
        None
    } else {
        Some((rewritten_lines.join("\n"), deleted))
    }
}

pub(super) fn split_top_level_semicolons(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = line.as_bytes();
    let mut start = 0usize;
    let mut idx = 0usize;
    let mut quote: Option<u8> = None;
    let mut depth = 0i32;
    while let Some(&b) = bytes.get(idx) {
        if let Some(q) = quote {
            if b == b'\\' {
                idx = idx.saturating_add(2);
                continue;
            }
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'#' {
            if let Some(seg) = line.get(start..idx) {
                parts.push(seg);
            }
            return parts;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth = depth.saturating_add(1);
        } else if matches!(b, b')' | b']' | b'}') {
            depth = depth.saturating_sub(1);
        } else if b == b';' && depth <= 0 {
            if let Some(seg) = line.get(start..idx) {
                parts.push(seg);
            }
            start = idx.saturating_add(1);
        }
        idx = idx.saturating_add(1);
    }
    if let Some(tail) = line.get(start..) {
        parts.push(tail);
    }
    parts
}

pub(super) fn extract_assignment_targets(stmt: &str, out: &mut Vec<(String, String)>) {
    let bytes = stmt.as_bytes();
    let mut idx = 0usize;
    let mut quote: Option<u8> = None;
    let mut depth = 0i32;
    let mut eq_pos: Option<usize> = None;
    while let Some(&b) = bytes.get(idx) {
        if let Some(q) = quote {
            if b == b'\\' {
                idx = idx.saturating_add(2);
                continue;
            }
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth = depth.saturating_add(1);
        } else if matches!(b, b')' | b']' | b'}') {
            depth = depth.saturating_sub(1);
        } else if b == b'=' && depth == 0 {
            let prev = if idx > 0 {
                bytes.get(idx - 1).copied()
            } else {
                None
            };
            let next = bytes.get(idx + 1).copied();
            if next == Some(b'=') || matches!(prev, Some(b'=' | b'!' | b'<' | b'>' | b':')) {
                idx = idx.saturating_add(2);
                continue;
            }
            eq_pos = Some(idx);
            break;
        }
        idx = idx.saturating_add(1);
    }
    let Some(pos) = eq_pos else {
        return;
    };
    let (Some(raw_lhs), Some(raw_rhs)) = (stmt.get(..pos), stmt.get(pos + 1..)) else {
        return;
    };
    let rhs = raw_rhs.trim();
    let lhs_no_aug = raw_lhs
        .trim()
        .trim_end_matches(['+', '-', '*', '/', '%', '&', '|', '^', '<', '>'])
        .trim();
    let lhs_no_type = match lhs_no_aug.split_once(':') {
        Some((name_part, _type_ann)) => name_part.trim(),
        None => lhs_no_aug,
    };
    let unpacked = lhs_no_type
        .trim_start_matches(['(', '['])
        .trim_end_matches([')', ']']);
    for candidate in unpacked.split(',') {
        let ident = candidate.trim().trim_start_matches('*').trim();
        if is_valid_python_ident(ident) && !out.iter().any(|(existing, _)| existing == ident) {
            out.push((ident.to_owned(), rhs.to_owned()));
        }
    }
}

pub(super) fn record_top_level_definition_blocks(
    py_code: &str,
    definitions: &mut BTreeMap<String, String>,
    imports: &mut Vec<String>,
) {
    let lines: Vec<&str> = py_code.lines().collect();
    let mut i = 0usize;
    while let Some(&line) = lines.get(i) {
        let is_top = !line.starts_with(' ') && !line.starts_with('\t');
        let trimmed = line.trim();
        if is_top && (trimmed.starts_with("import ") || trimmed.starts_with("from ")) {
            let owned = line.to_owned();
            if !imports.contains(&owned) {
                imports.push(owned);
            }
            i += 1;
            continue;
        }
        let def_name = if is_top {
            if let Some(rest) = trimmed
                .strip_prefix("def ")
                .or_else(|| trimmed.strip_prefix("async def "))
            {
                rest.split('(').next().map(str::trim)
            } else if let Some(rest) = trimmed.strip_prefix("class ") {
                rest.split(['(', ':']).next().map(str::trim)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(name) = def_name.filter(|n| is_valid_python_ident(n)) {
            let mut block = String::from(line);
            let mut j = i + 1;
            while let Some(&sub) = lines.get(j) {
                if sub.trim().is_empty() || sub.starts_with(' ') || sub.starts_with('\t') {
                    block.push('\n');
                    block.push_str(sub);
                    j += 1;
                } else {
                    break;
                }
            }
            definitions.insert(name.to_owned(), block);
            i = j;
        } else {
            i += 1;
        }
    }
}

pub(super) fn escape_py_single_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('\'');
    out
}

pub(super) fn truncate_var_preview(raw: String) -> String {
    if raw.len() <= MAX_VAR_PREVIEW_BYTES {
        return raw;
    }
    let prefix: String = raw.chars().take(TRUNCATED_VAR_PREVIEW_CHARS).collect();
    format!("{prefix}...")
}

pub(super) fn format_monty_out_repr(val: &MontyObject) -> String {
    match val.as_ref().as_str() {
        Some(s) => escape_py_single_quoted(s),
        None => val.to_string(),
    }
}

pub(super) fn classify_monty_object(val: &MontyObject) -> (String, String) {
    use monty_types::unstable::MontyNode;
    let ty = match monty_types::unstable::root_node(val) {
        MontyNode::Int(_) | MontyNode::BigInt(_) => "int",
        MontyNode::Float(_) => "float",
        MontyNode::Bool(_) => "bool",
        MontyNode::String(_) => "str",
        MontyNode::Bytes(_) => "bytes",
        MontyNode::List(_) => "list",
        MontyNode::Dict(_) => "dict",
        MontyNode::Set(_) => "set",
        MontyNode::Tuple(_) => "tuple",
        MontyNode::None => "NoneType",
        MontyNode::Function { .. } => TYPE_FUNCTION,
        MontyNode::Path(_) => "PosixPath",
        _ => "object",
    };
    let preview = truncate_var_preview(format_monty_out_repr(val));
    (ty.to_owned(), preview)
}
