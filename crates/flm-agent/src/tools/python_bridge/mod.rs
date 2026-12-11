#![forbid(unsafe_code)]
//! Value conversion, argument marshaling, and namespace rewriting helpers for [`super::python::PythonTool`] (`L73.A.1`, `L73.B.2`).

use std::{collections::HashMap, sync::Arc, time::Duration};

use monty_types::{MontyException, MontyObject, NameLookupResult, ObjectRef};

use crate::{ConversationId, PermissionBroker, Policy, Tool, ToolName, tool::ToolSpec};

/// Common `tools.<alias>` synonyms guessed by small models for built-in agent tools.
pub(crate) const PYTHON_TOOL_NAMESPACE_ALIASES: &[(&str, &str)] = &[
    ("tools.file_edit", crate::names::TOOL_NAME_EDIT_FILE),
    ("tools.read_file", crate::names::TOOL_NAME_FILE_READ),
    ("tools.write_file", crate::names::TOOL_NAME_FILE_WRITE),
    ("tools.fs_read", crate::names::TOOL_NAME_FILE_READ),
    ("tools.fs_write", crate::names::TOOL_NAME_FILE_WRITE),
    ("tools.file_stat", crate::names::TOOL_NAME_FS_STAT),
    ("tools.stat_file", crate::names::TOOL_NAME_FS_STAT),
    ("tools.file_search", crate::names::TOOL_NAME_SEARCH_FILES),
];

/// Rewrites `tools.<tool_name>`, `os.getcwd`, `os.chdir`, and `import os` in Python source code.
///
/// Operates outside string literals and comments, enforcing identifier token boundaries so `monty`
/// compiles both `tools.<tool_name>(...)` and `<tool_name>(...)` as top-level
/// `RunProgress::NameLookup` + `RunProgress::FunctionCall` suspensions (`L73.A.1`, `L73.B.2`).
#[must_use]
pub fn rewrite_tools_namespace_calls(code: &str, tool_names: &[String]) -> String {
    let mut runtime_already_loaded = false;
    rewrite_tools_namespace_calls_with_state(code, tool_names, &mut runtime_already_loaded)
}

/// Stateful variant of [`rewrite_tools_namespace_calls`] for persistent `MontyRepl` sessions.
#[must_use]
pub fn rewrite_tools_namespace_calls_with_state(
    code: &str,
    tool_names: &[String],
    runtime_already_loaded: &mut bool,
) -> String {
    let requests_rewritten =
        crate::tools::python_requests::rewrite_requests_imports_and_calls(code);
    let stdlib_rewritten = crate::tools::python_stdlib::inject_python_stdlib_preambles_with_state(
        &requests_rewritten,
        runtime_already_loaded,
    );

    let mut lines = Vec::new();
    let mut alias_getcwd = false;
    let mut alias_chdir = false;
    for line in stdlib_rewritten.lines() {
        let trimmed = line.trim();
        if trimmed == "import os" || trimmed == "import mobile" {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = slice_str(line, 0, indent_len);
            lines.push(format!("{indent}pass"));
        } else if let Some(imported) = trimmed.strip_prefix("from os import ") {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = slice_str(line, 0, indent_len);
            for item in imported.split(',').map(str::trim) {
                if item == "getcwd" {
                    alias_getcwd = true;
                } else if item == "chdir" {
                    alias_chdir = true;
                }
            }
            lines.push(format!("{indent}pass"));
        } else if trimmed.starts_with("from mobile import ")
            || trimmed == "import os.path"
            || trimmed == "from os import path"
        {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = slice_str(line, 0, indent_len);
            lines.push(format!("{indent}pass"));
        } else {
            lines.push(line.to_owned());
        }
    }
    let joined = lines.join("\n");

    let mut replacements: Vec<(String, String)> = Vec::with_capacity(tool_names.len() * 4 + 75);
    replacements.push(("os.getcwd".to_owned(), "__os_getcwd".to_owned()));
    replacements.push(("os.chdir".to_owned(), "__os_chdir".to_owned()));
    replacements.push(("os.path.exists".to_owned(), "__os_path_exists".to_owned()));
    replacements.push(("os.path.isfile".to_owned(), "__os_path_isfile".to_owned()));
    replacements.push(("os.path.isdir".to_owned(), "__os_path_isdir".to_owned()));
    replacements.push(("os.listdir".to_owned(), "__os_listdir".to_owned()));
    replacements.push(("os.remove".to_owned(), "__os_remove".to_owned()));
    replacements.push(("os.unlink".to_owned(), "__os_remove".to_owned()));
    replacements.push(("os.mkdir".to_owned(), "__os_mkdir".to_owned()));
    replacements.push(("os.makedirs".to_owned(), "__os_mkdir".to_owned()));
    for &(stdlib_alias, stdlib_fn) in crate::tools::python_stdlib::STDLIB_TOKEN_REPLACEMENTS {
        replacements.push((stdlib_alias.to_owned(), stdlib_fn.to_owned()));
    }
    replacements.push(("open".to_owned(), "__virtual_open".to_owned()));
    replacements.push((
        "tools.replace_file_content".to_owned(),
        "replace_file_content".to_owned(),
    ));
    for &(alias_expr, canonical_tool) in PYTHON_TOOL_NAMESPACE_ALIASES {
        if tool_names.iter().any(|n| n == canonical_tool) {
            replacements.push((alias_expr.to_owned(), canonical_tool.to_owned()));
        } else if alias_expr == "tools.file_edit" || alias_expr == "tools.edit_file" {
            replacements.push((alias_expr.to_owned(), "replace_file_content".to_owned()));
        }
    }
    replacements.push(("tools.list".to_owned(), "__tools_list".to_owned()));
    replacements.push(("tools.help".to_owned(), "__tools_help".to_owned()));
    replacements.push(("tools.catalog".to_owned(), "__tools_catalog".to_owned()));
    replacements.push(("tools.info".to_owned(), "__tools_info".to_owned()));
    replacements.push(("dir(tools)".to_owned(), "__tools_list()".to_owned()));
    let mut mobile_methods: Vec<&str> = crate::tools::device_intents::MOBILE_PYTHON_METHOD_ALIASES
        .iter()
        .filter_map(|&(alias, _)| alias.strip_prefix("mobile."))
        .collect();
    mobile_methods.sort_unstable();
    let mobile_dir_literal = format!(
        "[{}]",
        mobile_methods
            .iter()
            .map(|m| format!("'{m}'"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    replacements.push(("dir(mobile)".to_owned(), mobile_dir_literal));
    for &(mobile_alias, target_tool) in crate::tools::device_intents::MOBILE_PYTHON_METHOD_ALIASES {
        replacements.push((mobile_alias.to_owned(), target_tool.to_owned()));
    }
    for &(llm_alias, target_fn) in crate::tools::python_llm_bridge::PYTHON_LLM_AND_AGENT_ALIASES {
        replacements.push((llm_alias.to_owned(), target_fn.to_owned()));
    }
    if alias_getcwd {
        replacements.push(("getcwd".to_owned(), "__os_getcwd".to_owned()));
    }
    if alias_chdir {
        replacements.push(("chdir".to_owned(), "__os_chdir".to_owned()));
    }
    if *runtime_already_loaded {
        replacements.push(("bool(".to_owned(), "__flm_bool(".to_owned()));
    }

    // Dissect MCP tools into server sub-namespaces and friendly aliases
    let mut short_name_counts: HashMap<String, usize> = HashMap::new();
    for name in tool_names {
        if let Some(rest) = name.strip_prefix(crate::mcp::MCP_CANONICAL_TOOL_PREFIX)
            && let Some((_server_id, tool_name)) = rest.split_once("__")
        {
            *short_name_counts.entry(tool_name.to_owned()).or_insert(0) += 1;
        }
    }

    for name in tool_names {
        if let Some(rest) = name.strip_prefix(crate::mcp::MCP_CANONICAL_TOOL_PREFIX)
            && let Some((server_id, tool_name)) = rest.split_once("__")
        {
            // tools.<server>.<tool>
            replacements.push((format!("tools.{server_id}.{tool_name}"), name.clone()));
            // tools.mcp.<server>.<tool>
            replacements.push((format!("tools.mcp.{server_id}.{tool_name}"), name.clone()));
            // <server>.<tool>
            replacements.push((format!("{server_id}.{tool_name}"), name.clone()));
            // Unambiguous short name: tools.<tool>
            if short_name_counts.get(tool_name).copied() == Some(1)
                && !tool_names.contains(&tool_name.to_owned())
            {
                replacements.push((format!("tools.{tool_name}"), name.clone()));
            }
        }
    }

    for name in tool_names {
        replacements.push((format!("tools.{name}"), name.clone()));
    }

    // Sort descending by needle length so longer paths (e.g. tools.server.tool) match before tools.server
    replacements.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

    let rewritten = rewrite_tokens_outside_strings_and_comments(&joined, &replacements);
    let method_rewritten = rewrite_virtual_file_methods_outside_strings_and_comments(&rewritten);
    inject_synced_os_chdir_if_needed(&method_rewritten)
}

const HOST_OS_CHDIR_FN: &str = "__os_chdir";
const SYNCED_OS_CHDIR_FN: &str = "__flm_sync_os_chdir";
const UTF8_BOM_CHAR: char = '\u{feff}';
const UTF8_BOM_STR: &str = "\u{feff}";
const KEYWORD_FROM: &str = "from";
const KEYWORD_FUTURE_MODULE: &str = "__future__";
const KEYWORD_IMPORT: &str = "import";
const SYNCED_OS_CHDIR_PREAMBLE: &str = "import os as __flm_monty_os\ndef __flm_sync_os_chdir(path):\n    __flm_monty_os.chdir(__os_chdir(path))\n";

/// Byte-offset landmarks at the top of a Python source unit for preamble and `__future__` placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PythonHeaderOffsets {
    pub(crate) after_leading_comments: usize,
    pub(crate) after_docstring: usize,
    pub(crate) after_future_imports: usize,
    pub(crate) has_future_imports: bool,
}

fn inject_synced_os_chdir_if_needed(src: &str) -> String {
    if !contains_ident_outside_strings_and_comments(src, HOST_OS_CHDIR_FN) {
        return src.to_owned();
    }
    let chdir_replacements = [(HOST_OS_CHDIR_FN.to_owned(), SYNCED_OS_CHDIR_FN.to_owned())];
    let body = rewrite_tokens_outside_strings_and_comments(src, &chdir_replacements);
    insert_python_preamble_after_header(&body, SYNCED_OS_CHDIR_PREAMBLE)
}

/// Inserts a synthetic Python `preamble` right after any leading comments, module docstring +
/// `from __future__ import ...` header while keeping single-expression string scripts intact.
#[must_use]
pub(crate) fn insert_python_preamble_after_header(source: &str, preamble: &str) -> String {
    if preamble.is_empty() {
        return source.to_owned();
    }
    let insert_idx = leading_python_preamble_insert_offset(source);
    insert_python_preamble_at_offset(source, insert_idx, preamble)
}

/// Inserts `preamble` at `insert_idx` in `source`, guaranteeing clean newline token boundaries.
#[must_use]
pub(crate) fn insert_python_preamble_at_offset(
    source: &str,
    insert_idx: usize,
    preamble: &str,
) -> String {
    if preamble.is_empty() {
        return source.to_owned();
    }
    let prefix = slice_str(source, 0, insert_idx);
    let suffix = slice_str_from(source, insert_idx);
    let mut out = String::with_capacity(source.len() + preamble.len() + 2);
    out.push_str(prefix);
    if !prefix.is_empty() && prefix != UTF8_BOM_STR && !prefix.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(preamble);
    if !preamble.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(suffix);
    out
}

/// Computes the exact UTF-8 byte offset right after the Python file header where synthetic
/// preambles may be injected without violating `from __future__ import ...` placement rules.
#[must_use]
pub(crate) fn leading_python_preamble_insert_offset(source: &str) -> usize {
    let header = scan_python_header(source);
    if header.has_future_imports {
        header.after_future_imports
    } else if header.after_docstring > header.after_leading_comments
        && header.after_docstring < source.len()
    {
        header.after_docstring
    } else {
        header.after_leading_comments
    }
}

/// Scans optional UTF-8 BOM, leading blank/comment lines, at most one module docstring statement,
/// and all contiguous `from __future__ import ...` directives.
#[must_use]
pub(crate) fn scan_python_header(source: &str) -> PythonHeaderOffsets {
    let bom_end = if source.starts_with(UTF8_BOM_CHAR) {
        UTF8_BOM_CHAR.len_utf8()
    } else {
        0
    };
    let after_leading_comments = skip_blank_and_comment_lines(source, bom_end);
    let after_docstring =
        if let Some(doc_end) = try_advance_past_docstring_stmt(source, after_leading_comments) {
            skip_blank_and_comment_lines(source, doc_end)
        } else {
            after_leading_comments
        };

    let mut cursor = after_docstring;
    let mut has_future_imports = false;
    while let Some(future_end) = try_advance_past_future_import_stmt(source, cursor) {
        has_future_imports = true;
        cursor = skip_blank_and_comment_lines(source, future_end);
    }

    PythonHeaderOffsets {
        after_leading_comments,
        after_docstring,
        after_future_imports: cursor,
        has_future_imports,
    }
}

const fn is_horizontal_python_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\x0c' | b'\r')
}

fn skip_blank_and_comment_lines(src: &str, start: usize) -> usize {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut line_start = start;
    while line_start < len {
        let mut i = line_start;
        while i < len && is_horizontal_python_ws(byte_at(bytes, i)) {
            i += 1;
        }
        if i >= len {
            break;
        }
        let b = byte_at(bytes, i);
        if b == b'\n' {
            line_start = i + 1;
        } else if b == b'#' {
            while i < len && byte_at(bytes, i) != b'\n' {
                i += 1;
            }
            line_start = if i < len { i + 1 } else { len };
        } else {
            break;
        }
    }
    line_start
}

fn skip_inline_ws_and_continuations(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    loop {
        while i < len && is_horizontal_python_ws(byte_at(bytes, i)) {
            i += 1;
        }
        if i + 1 < len && byte_at(bytes, i) == b'\\' {
            if byte_at(bytes, i + 1) == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < len && byte_at(bytes, i + 1) == b'\r' && byte_at(bytes, i + 2) == b'\n' {
                i += 3;
                continue;
            }
        }
        return i;
    }
}

fn string_literal_quote_offset(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start >= len {
        return None;
    }
    let b0 = byte_at(bytes, start);
    if b0 == b'\'' || b0 == b'"' {
        return Some(start);
    }
    if start + 1 < len
        && matches!(b0, b'r' | b'R' | b'u' | b'U' | b'b' | b'B')
        && matches!(byte_at(bytes, start + 1), b'\'' | b'"')
    {
        return Some(start + 1);
    }
    if start + 2 < len
        && ((matches!(b0, b'r' | b'R') && matches!(byte_at(bytes, start + 1), b'b' | b'B'))
            || (matches!(b0, b'b' | b'B') && matches!(byte_at(bytes, start + 1), b'r' | b'R')))
        && matches!(byte_at(bytes, start + 2), b'\'' | b'"')
    {
        return Some(start + 2);
    }
    None
}

fn advance_escaped_char_in_str(src: &str, backslash_idx: usize) -> usize {
    let bytes = src.as_bytes();
    let after_slash = backslash_idx + 1;
    if after_slash >= bytes.len() {
        return bytes.len();
    }
    if byte_at(bytes, after_slash) == b'\r' && byte_at(bytes, after_slash + 1) == b'\n' {
        return after_slash + 2;
    }
    let next_len = slice_str_from(src, after_slash)
        .chars()
        .next()
        .map_or(1, char::len_utf8);
    after_slash + next_len
}

fn try_advance_closed_string_literal(src: &str, quote_idx: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let quote = byte_at(bytes, quote_idx);
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    if quote_idx + 2 < len
        && byte_at(bytes, quote_idx + 1) == quote
        && byte_at(bytes, quote_idx + 2) == quote
    {
        let mut i = quote_idx + 3;
        while i < len {
            let cur = byte_at(bytes, i);
            if cur == b'\\' {
                i = advance_escaped_char_in_str(src, i);
            } else if i + 2 < len
                && cur == quote
                && byte_at(bytes, i + 1) == quote
                && byte_at(bytes, i + 2) == quote
            {
                return Some(i + 3);
            } else {
                let ch_len = slice_str_from(src, i)
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8);
                i += ch_len;
            }
        }
        None
    } else {
        let mut i = quote_idx + 1;
        while i < len {
            let cur = byte_at(bytes, i);
            if cur == b'\\' {
                i = advance_escaped_char_in_str(src, i);
            } else if cur == quote {
                return Some(i + 1);
            } else if cur == b'\n' || cur == b'\r' {
                return None;
            } else {
                let ch_len = slice_str_from(src, i)
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8);
                i += ch_len;
            }
        }
        None
    }
}

fn finish_simple_statement_tail(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    let mut i = skip_inline_ws_and_continuations(bytes, start);
    if i >= len {
        return Some(len);
    }
    match byte_at(bytes, i) {
        b'\n' => Some(i + 1),
        b'#' => {
            while i < len && byte_at(bytes, i) != b'\n' {
                i += 1;
            }
            Some(if i < len { i + 1 } else { len })
        }
        b';' => {
            let after_semi = skip_inline_ws_and_continuations(bytes, i + 1);
            if after_semi >= len {
                Some(len)
            } else if byte_at(bytes, after_semi) == b'\n' {
                Some(after_semi + 1)
            } else if byte_at(bytes, after_semi) == b'#' {
                let mut k = after_semi;
                while k < len && byte_at(bytes, k) != b'\n' {
                    k += 1;
                }
                Some(if k < len { k + 1 } else { len })
            } else {
                Some(after_semi)
            }
        }
        _ => None,
    }
}

fn try_advance_past_docstring_stmt(src: &str, start: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let first_quote = string_literal_quote_offset(bytes, start)?;
    let mut i = try_advance_closed_string_literal(src, first_quote)?;
    loop {
        let next = skip_inline_ws_and_continuations(bytes, i);
        if let Some(next_quote) = string_literal_quote_offset(bytes, next) {
            i = try_advance_closed_string_literal(src, next_quote)?;
        } else {
            return finish_simple_statement_tail(bytes, i);
        }
    }
}

fn try_advance_past_future_import_stmt(src: &str, start: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    if !slice_str_from(src, start).starts_with(KEYWORD_FROM) {
        return None;
    }
    let after_from_kw = start + KEYWORD_FROM.len();
    if is_ident_char(byte_at(bytes, after_from_kw)) {
        return None;
    }
    let mod_start = skip_inline_ws_and_continuations(bytes, after_from_kw);
    if mod_start == after_from_kw
        || !slice_str_from(src, mod_start).starts_with(KEYWORD_FUTURE_MODULE)
    {
        return None;
    }
    let after_mod_kw = mod_start + KEYWORD_FUTURE_MODULE.len();
    if is_ident_char(byte_at(bytes, after_mod_kw)) {
        return None;
    }
    let import_start = skip_inline_ws_and_continuations(bytes, after_mod_kw);
    if import_start == after_mod_kw
        || !slice_str_from(src, import_start).starts_with(KEYWORD_IMPORT)
    {
        return None;
    }
    let after_import_kw = import_start + KEYWORD_IMPORT.len();
    if is_ident_char(byte_at(bytes, after_import_kw)) {
        return None;
    }
    let items_start = skip_inline_ws_and_continuations(bytes, after_import_kw);
    if items_start >= len {
        return None;
    }
    if byte_at(bytes, items_start) == b'(' {
        let mut i = items_start + 1;
        let mut depth = 1usize;
        while i < len && depth > 0 {
            let b = byte_at(bytes, i);
            if b == b'#' {
                while i < len && byte_at(bytes, i) != b'\n' {
                    i += 1;
                }
            } else if b == b'(' {
                depth += 1;
                i += 1;
            } else if b == b')' {
                depth -= 1;
                i += 1;
            } else if b == b'\'' || b == b'"' {
                i = try_advance_closed_string_literal(src, i)?;
            } else {
                let ch_len = slice_str_from(src, i)
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8);
                i += ch_len;
            }
        }
        if depth != 0 {
            return None;
        }
        return finish_simple_statement_tail(bytes, i);
    }
    if items_start == after_import_kw {
        return None;
    }
    let mut i = items_start;
    let mut saw_item_token = false;
    loop {
        i = skip_inline_ws_and_continuations(bytes, i);
        if i >= len {
            return saw_item_token.then_some(len);
        }
        let b = byte_at(bytes, i);
        if b == b'\n' || b == b'#' || b == b';' {
            return if saw_item_token {
                finish_simple_statement_tail(bytes, i)
            } else {
                None
            };
        }
        if b == b'\'' || b == b'"' {
            i = try_advance_closed_string_literal(src, i)?;
            saw_item_token = true;
        } else {
            saw_item_token = true;
            let ch_len = slice_str_from(src, i)
                .chars()
                .next()
                .map_or(1, char::len_utf8);
            i += ch_len;
        }
    }
}

fn contains_ident_outside_strings_and_comments(src: &str, ident: &str) -> bool {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let b = byte_at(bytes, i);
        if b == b'#' {
            while i < len && byte_at(bytes, i) != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'\'' || b == b'"' {
            i = advance_past_string_literal(bytes, i, b);
            continue;
        }
        let prev_ok =
            i == 0 || (!is_ident_char(byte_at(bytes, i - 1)) && byte_at(bytes, i - 1) != b'.');
        if prev_ok && slice_str_from(src, i).starts_with(ident) {
            let after_idx = i + ident.len();
            if after_idx == len || !is_ident_char(byte_at(bytes, after_idx)) {
                return true;
            }
        }
        let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
        i += ch.len_utf8().max(1);
    }
    false
}

fn advance_past_string_literal(bytes: &[u8], start: usize, quote: u8) -> usize {
    let len = bytes.len();
    let mut i = start;
    if i + 2 < len && byte_at(bytes, i + 1) == quote && byte_at(bytes, i + 2) == quote {
        i += 3;
        while i < len {
            if byte_at(bytes, i) == b'\\' {
                i = (i + 2).min(len);
            } else if i + 2 < len
                && byte_at(bytes, i) == quote
                && byte_at(bytes, i + 1) == quote
                && byte_at(bytes, i + 2) == quote
            {
                return i + 3;
            } else {
                i += 1;
            }
        }
        i
    } else {
        i += 1;
        while i < len {
            let cur = byte_at(bytes, i);
            if cur == b'\\' {
                i = (i + 2).min(len);
            } else if cur == quote {
                return i + 1;
            } else if cur == b'\n' {
                return i;
            } else {
                i += 1;
            }
        }
        i
    }
}

const fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn byte_at(bytes: &[u8], idx: usize) -> u8 {
    bytes.get(idx).map_or(0, |&b| b)
}

fn slice_str(s: &str, start: usize, end: usize) -> &str {
    s.get(start..end).unwrap_or("")
}

fn slice_str_from(s: &str, start: usize) -> &str {
    s.get(start..).unwrap_or("")
}

fn is_preceded_by_def_or_class_keyword(bytes: &[u8], idx: usize) -> bool {
    let mut k = idx;
    while k > 0 && matches!(byte_at(bytes, k - 1), b' ' | b'\t') {
        k -= 1;
    }
    if k == idx {
        return false;
    }
    if k >= 3
        && bytes.get(k - 3..k) == Some(b"def")
        && (k == 3 || (!is_ident_char(byte_at(bytes, k - 4)) && byte_at(bytes, k - 4) != b'.'))
    {
        return true;
    }
    k >= 5
        && bytes.get(k - 5..k) == Some(b"class")
        && (k == 5 || (!is_ident_char(byte_at(bytes, k - 6)) && byte_at(bytes, k - 6) != b'.'))
}

pub(crate) fn rewrite_tokens_outside_strings_and_comments(
    src: &str,
    replacements: &[(String, String)],
) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        let b = byte_at(bytes, i);
        // Handle comments (`# ... \n`)
        if b == b'#' {
            let start = i;
            while i < len && byte_at(bytes, i) != b'\n' {
                i += 1;
            }
            out.push_str(slice_str(src, start, i));
            continue;
        }
        // Handle triple-quoted or single-quoted strings
        if b == b'\'' || b == b'"' {
            let quote = b;
            let start = i;
            if i + 2 < len && byte_at(bytes, i + 1) == quote && byte_at(bytes, i + 2) == quote {
                i += 3;
                while i < len {
                    if byte_at(bytes, i) == b'\\' {
                        i = (i + 2).min(len);
                    } else if i + 2 < len
                        && byte_at(bytes, i) == quote
                        && byte_at(bytes, i + 1) == quote
                        && byte_at(bytes, i + 2) == quote
                    {
                        i += 3;
                        break;
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < len {
                    let cur = byte_at(bytes, i);
                    if cur == b'\\' {
                        i = (i + 2).min(len);
                    } else if cur == quote || cur == b'\n' {
                        if cur == quote {
                            i += 1;
                        }
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            out.push_str(slice_str(src, start, i));
            continue;
        }

        // Check if we are at an identifier start boundary (not preceded by ident char, `.`, or `def`/`class`)
        let prev_ok = (i == 0
            || (!is_ident_char(byte_at(bytes, i - 1)) && byte_at(bytes, i - 1) != b'.'))
            && !is_preceded_by_def_or_class_keyword(bytes, i);
        if prev_ok && is_ident_char(b) {
            let rest = slice_str_from(src, i);
            let mut matched = None;
            for (needle, replacement) in replacements {
                if rest.starts_with(needle.as_str()) {
                    let after_idx = i + needle.len();
                    let last_is_ident = needle.as_bytes().last().is_some_and(|&c| is_ident_char(c));
                    let next_ok = !last_is_ident
                        || after_idx == len
                        || !is_ident_char(byte_at(bytes, after_idx));
                    if next_ok {
                        matched = Some((needle.len(), replacement.as_str()));
                        break;
                    }
                }
            }
            if let Some((advance, rep)) = matched {
                out.push_str(rep);
                i += advance;
                continue;
            }
        }

        let ch = slice_str_from(src, i).chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8().max(1);
    }

    out
}

/// Unpacks a [`monty_types::CallArgs`] arena into owned positional and keyword [`MontyObject`] slices.
#[must_use]
pub(crate) fn unpack_monty_call_args(
    call_args: &monty_types::CallArgs,
) -> (Vec<MontyObject>, Vec<(MontyObject, MontyObject)>) {
    let args = call_args.args().map(|arg| arg.to_owned()).collect();
    let kwargs = call_args
        .kwargs()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    (args, kwargs)
}

/// Converts a borrowed [`ObjectRef`] value from the Python sandbox into a `serde_json::Value`.
#[must_use]
pub fn monty_ref_to_json(val: ObjectRef<'_>) -> serde_json::Value {
    use monty_types::unstable::{MontyNode, child, node};
    match node(val) {
        MontyNode::None => serde_json::Value::Null,
        MontyNode::Bool(b) => serde_json::Value::Bool(*b),
        MontyNode::Int(i) => serde_json::Value::Number((*i).into()),
        MontyNode::BigInt(bi) => serde_json::Value::String(bi.to_string()),
        MontyNode::Float(f) => serde_json::Number::from_f64(*f).map_or_else(
            || serde_json::Value::String(f.to_string()),
            serde_json::Value::Number,
        ),
        MontyNode::String(s) | MontyNode::Path(s) | MontyNode::Repr(s) | MontyNode::Decimal(s) => {
            serde_json::Value::String(s.clone())
        }
        MontyNode::Bytes(bytes) => {
            serde_json::Value::Array(bytes.iter().map(|&b| serde_json::Value::from(b)).collect())
        }
        MontyNode::List(ids)
        | MontyNode::Tuple(ids)
        | MontyNode::Set(ids)
        | MontyNode::FrozenSet(ids) => serde_json::Value::Array(
            ids.iter()
                .map(|&id| monty_ref_to_json(child(val, id)))
                .collect(),
        ),
        MontyNode::NamedTuple {
            field_names,
            values,
            ..
        } => {
            let mut map = serde_json::Map::with_capacity(field_names.len());
            for (k, &v_id) in field_names.iter().zip(values.iter()) {
                map.insert(k.clone(), monty_ref_to_json(child(val, v_id)));
            }
            serde_json::Value::Object(map)
        }
        MontyNode::Dict(pairs) => {
            let mut map = serde_json::Map::with_capacity(pairs.len());
            for &(k_id, v_id) in pairs {
                let k_ref = child(val, k_id);
                let key_str = k_ref
                    .as_str()
                    .map_or_else(|| k_ref.to_string(), str::to_owned);
                map.insert(key_str, monty_ref_to_json(child(val, v_id)));
            }
            serde_json::Value::Object(map)
        }
        _ => serde_json::Value::String(val.to_string()),
    }
}

/// Converts a `MontyObject` value from the Python sandbox into a `serde_json::Value`.
#[must_use]
pub fn monty_to_json(obj: &MontyObject) -> serde_json::Value {
    monty_ref_to_json(obj.as_ref())
}

fn push_json_to_graph(
    val: &serde_json::Value,
    graph: &mut monty_types::unstable::MontyGraph,
) -> monty_types::unstable::NodeId {
    use monty_types::unstable::MontyNode;
    match val {
        serde_json::Value::Null => graph.push(MontyNode::None),
        serde_json::Value::Bool(b) => graph.push(MontyNode::Bool(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                graph.push(MontyNode::Int(i))
            } else if let Some(u) = n.as_u64() {
                let node = i64::try_from(u).map_or_else(
                    |err| {
                        tracing::trace!(error = %err, u, "u64 exceeds i64 max, converting to f64");
                        match u.to_string().parse::<f64>() {
                            Ok(f) => MontyNode::Float(f),
                            Err(parse_err) => {
                                tracing::warn!(
                                    ?parse_err,
                                    u,
                                    "failed to parse u64 string as f64; falling back to 0.0"
                                );
                                MontyNode::Float(0.0)
                            }
                        }
                    },
                    MontyNode::Int,
                );
                graph.push(node)
            } else {
                graph.push(MontyNode::Float(n.as_f64().unwrap_or(0.0)))
            }
        }
        serde_json::Value::String(s) => graph.push(MontyNode::String(s.clone())),
        serde_json::Value::Array(arr) => {
            let ids = arr
                .iter()
                .map(|item| push_json_to_graph(item, graph))
                .collect();
            graph.push(MontyNode::List(ids))
        }
        serde_json::Value::Object(map) => {
            let mut pairs = Vec::with_capacity(map.len());
            for (k, v) in map {
                let k_id = graph.push(MontyNode::String(k.clone()));
                let v_id = push_json_to_graph(v, graph);
                pairs.push((k_id, v_id));
            }
            graph.push(MontyNode::Dict(pairs))
        }
    }
}

/// Converts a `serde_json::Value` into a `MontyObject` so Python scripts can index
/// returned tool dictionaries and lists naturally (`res["entries"][0]["name"]`).
#[must_use]
pub fn json_to_monty(val: &serde_json::Value) -> MontyObject {
    let mut graph = monty_types::unstable::MontyGraph::new();
    let root = push_json_to_graph(val, &mut graph);
    match monty_types::unstable::object_from_graph(graph, root) {
        Ok(obj) => obj,
        Err(err) => {
            tracing::error!(error = %err, "unexpected MontyGraph invariant error in json_to_monty");
            MontyObject::none()
        }
    }
}

mod args;
pub use args::build_tool_args_json;
pub(crate) use args::{
    bound_python_result_json, bound_python_stdout, execute_bridged_python_tool_call,
    extract_schema_param_order, map_monty_exception, normalize_json_args_aliases,
};
mod runtime;
mod sync;
use runtime::rewrite_virtual_file_methods_outside_strings_and_comments;
pub use runtime::{
    ByteCountWatermark, PythonLogStreamSink, PythonToolBridgeState, VirtualFileTable,
    atomic_write_sandboxed, build_tools_namespace_dict, flush_incremental_stdout,
    format_python_terminal_stderr, replace_file_content, resolve_monty_name_lookup,
};
pub(crate) use sync::sync_bridge_state_from_registry;

pub(crate) use crate::tools::python_vfs::{
    handle_python_os_call, resolve_python_sandbox, try_handle_python_special_function,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_insertion_handles_bom_docstrings_future_variants_and_single_expr() {
        // 1. Single-expression string literal MUST stay at the end so REPL / `-c '"hello"'` returns it.
        let single_expr = "\"hello\"";
        assert_eq!(leading_python_preamble_insert_offset(single_expr), 0);
        assert_eq!(
            insert_python_preamble_after_header(single_expr, "X = 1\n"),
            "X = 1\n\"hello\""
        );

        // 2. Leading comments + bare string expression without __future__ keeps string at the end.
        let commented_expr = "#!/usr/bin/env python3\n# header\n\"hello\"";
        let injected_commented = insert_python_preamble_after_header(commented_expr, "X = 1\n");
        assert_eq!(
            injected_commented,
            "#!/usr/bin/env python3\n# header\nX = 1\n\"hello\""
        );

        // 3. Module docstring (with escaped quotes) + parenthesized & line-continued __future__ imports.
        let complex = concat!(
            "\u{feff}# coding: utf-8\n",
            "\"\"\"Module \\\"docstring\\\".\"\"\"\n",
            "\n",
            "from __future__ import (\n",
            "    # PEP 563\n",
            "    annotations,\n",
            ")\n",
            "from \\\n",
            "    __future__ \\\n",
            "    import generator_stop\n",
            "import os\n",
        );
        let injected = insert_python_preamble_after_header(complex, "PRE = True\n");
        assert!(injected.starts_with("\u{feff}# coding: utf-8\n\"\"\"Module"));
        assert!(injected.ends_with("import generator_stop\nPRE = True\nimport os\n"));

        // 4. Semicolon-chained future import + non-future statement on one line, and no-newline EOF.
        let semi = "from __future__ import annotations; x = 42";
        assert_eq!(
            insert_python_preamble_after_header(semi, "PRE = 1\n"),
            "from __future__ import annotations; \nPRE = 1\nx = 42"
        );
        let eof_future = "from __future__ import annotations";
        assert_eq!(
            insert_python_preamble_after_header(eof_future, "PRE = 1"),
            "from __future__ import annotations\nPRE = 1\n"
        );

        // 5. f-string before __future__ is NOT a docstring; relative `from .__future__` is NOT a future directive.
        let fstr = "f\"not doc\"\nfrom __future__ import annotations\n";
        assert_eq!(leading_python_preamble_insert_offset(fstr), 0);
        let rel_future = "from .__future__ import annotations\n";
        assert_eq!(leading_python_preamble_insert_offset(rel_future), 0);

        // 6. Module docstring followed by executable statements stays at the top even without __future__.
        let doc_and_code = "\"\"\"Module docstring.\"\"\"\nx = 1\n";
        assert_eq!(
            insert_python_preamble_after_header(doc_and_code, "PRE = 1\n"),
            "\"\"\"Module docstring.\"\"\"\nPRE = 1\nx = 1\n"
        );
    }
}
