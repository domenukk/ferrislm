#![forbid(unsafe_code)]
//! Workspace-local `.py` module import resolution for the embedded `monty` Python VM.
//!
//! Enables `import <module> [as <alias>]`, `from <module> import <symbol> [as <alias>]`, and
//! `from <module> import *` for local `.py` files stored inside the active sandbox or `BoxVfs`
//! across Desktop, Android, iOS, and Web (`wasm32-unknown-unknown`).

use std::{
    collections::{BTreeMap, BTreeSet},
    str::FromStr,
};

use super::{
    PYTHON_AS_SPLITTER, PYTHON_ASSIGN_OP, PYTHON_IMPORT_SPLITTER, PYTHON_STAR_IMPORT,
    PYTHON_STATEMENT_FROM_PREFIX, PYTHON_STATEMENT_IMPORT_PREFIX, PYTHON_STATEMENT_PASS,
    PYTHON_STMT_SEPARATOR, StdlibModuleKind, count_unescaped_occurrences,
    detect_unclosed_triple_quote,
};
use crate::tools::python::session_store::{is_reserved_session_name, is_valid_python_identifier};

/// Maximum size in bytes of a workspace `.py` module inlined into a `monty` execution unit (256 KiB).
pub const MAX_LOCAL_PYTHON_MODULE_BYTES: usize = 256 * 1024;

const MAX_LOCAL_IMPORT_DEPTH: usize = 8;
const PY_EXT_SUFFIX: &str = ".py";
const PACKAGE_INIT_SUFFIX: &str = "/__init__.py";
const MODULE_DOT_SEP: char = '.';
const MODULE_PATH_SEP: &str = "/";
const MODULE_SLUG_SEP: &str = "__";
const INDENT_SPACES: &str = "    ";
const WORKSPACE_MODULE_CLASS_DEF: &str =
    "class __FlmWorkspaceModule:\n    def __init__(self, name):\n        self.__name__ = name\n";
const DEF_KEYWORD_PREFIX: &str = "def ";
const CLASS_KEYWORD_PREFIX: &str = "class ";
const REQUESTS_MODULE_NAME: &str = "requests";
const TOOLS_MODULE_NAME: &str = "tools";
const LLM_MODULE_NAME: &str = "llm";
const AGENTS_MODULE_NAME: &str = "agents";

/// Candidate workspace-relative paths (`foo/bar.py`, `foo/bar/__init__.py`) for a dotted Python module name.
#[must_use]
pub fn workspace_module_candidate_paths(module_name: &str) -> Option<[String; 2]> {
    if module_name.is_empty() || module_name.starts_with(MODULE_DOT_SEP) {
        return None;
    }
    if StdlibModuleKind::from_str(module_name).is_ok()
        || matches!(
            module_name,
            REQUESTS_MODULE_NAME | TOOLS_MODULE_NAME | LLM_MODULE_NAME | AGENTS_MODULE_NAME
        )
    {
        return None;
    }
    let mut parts = Vec::new();
    for segment in module_name.split(MODULE_DOT_SEP) {
        if !is_valid_python_identifier(segment) {
            return None;
        }
        parts.push(segment);
    }
    let joined = parts.join(MODULE_PATH_SEP);
    Some([
        format!("{joined}{PY_EXT_SUFFIX}"),
        format!("{joined}{PACKAGE_INIT_SUFFIX}"),
    ])
}

#[derive(Debug, Clone)]
struct LoadedLocalModule {
    module_name: String,
    slug: String,
    rewritten_body: String,
    exports: Vec<String>,
}

struct LocalImportExpander<'a, F> {
    load_module_source: &'a mut F,
    ordered_modules: Vec<LoadedLocalModule>,
    loaded_by_name: BTreeMap<String, usize>,
    active_stack: BTreeSet<String>,
    package_roots_emitted: BTreeSet<String>,
    hoisted_future_imports: Vec<String>,
    chdir_hints: Vec<String>,
}

/// Expands `import <local_mod>` and `from <local_mod> import ...` statements against workspace `.py` files
/// resolved by `load_module_source`.
///
/// Built-in modules (`math`, `json`, `re`, virtualized `StdlibModuleKind`) and unresolved modules are left
/// untouched so genuine missing modules still raise `ModuleNotFoundError`.
#[must_use]
pub fn expand_local_workspace_imports<F>(code: &str, mut load_module_source: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    let mut expander = LocalImportExpander {
        load_module_source: &mut load_module_source,
        ordered_modules: Vec::new(),
        loaded_by_name: BTreeMap::new(),
        active_stack: BTreeSet::new(),
        package_roots_emitted: BTreeSet::new(),
        hoisted_future_imports: Vec::new(),
        chdir_hints: Vec::new(),
    };

    let rewritten_main = expander.rewrite_module_block(code, 0);

    if expander.ordered_modules.is_empty() {
        return code.to_owned();
    }

    let mut preamble = String::with_capacity(512);
    for future_stmt in &expander.hoisted_future_imports {
        preamble.push_str(future_stmt);
        if !future_stmt.ends_with('\n') {
            preamble.push('\n');
        }
    }
    preamble.push_str(WORKSPACE_MODULE_CLASS_DEF);
    for pkg_root in &expander.package_roots_emitted {
        preamble.push_str(pkg_root);
        preamble.push_str(" = __FlmWorkspaceModule(");
        append_python_double_quoted_literal(&mut preamble, pkg_root);
        preamble.push_str(")\n");
    }
    for loaded in &expander.ordered_modules {
        emit_loaded_module_initializer(&mut preamble, loaded);
    }

    if expander.hoisted_future_imports.is_empty() {
        crate::tools::python_bridge::insert_python_preamble_after_header(&rewritten_main, &preamble)
    } else {
        let main_header = crate::tools::python_bridge::scan_python_header(&rewritten_main);
        let insert_idx = if main_header.has_future_imports {
            main_header.after_future_imports
        } else {
            main_header.after_docstring
        };
        crate::tools::python_bridge::insert_python_preamble_at_offset(
            &rewritten_main,
            insert_idx,
            &preamble,
        )
    }
}

fn append_python_double_quoted_literal(out: &mut String, val: &str) {
    out.push('"');
    for ch in val.chars() {
        if ch == '\\' || ch == '"' {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('"');
}

fn emit_loaded_module_initializer(out: &mut String, loaded: &LoadedLocalModule) {
    let init_fn = format!("__flm_init_mod_{}", loaded.slug);
    let mod_var = format!("__flm_mod_{}", loaded.slug);
    out.push_str("def ");
    out.push_str(&init_fn);
    out.push_str("():\n");
    out.push_str(INDENT_SPACES);
    out.push_str("__name__ = ");
    append_python_double_quoted_literal(out, &loaded.module_name);
    out.push('\n');
    let mut wrote_body_line = false;
    for line in loaded.rewritten_body.lines() {
        if line.trim().is_empty() {
            out.push('\n');
        } else {
            out.push_str(INDENT_SPACES);
            out.push_str(line);
            out.push('\n');
            wrote_body_line = true;
        }
    }
    if !wrote_body_line {
        out.push_str(INDENT_SPACES);
        out.push_str(PYTHON_STATEMENT_PASS);
        out.push('\n');
    }
    out.push_str(INDENT_SPACES);
    out.push_str("__flm_m = __FlmWorkspaceModule(");
    append_python_double_quoted_literal(out, &loaded.module_name);
    out.push_str(")\n");
    for export in &loaded.exports {
        out.push_str(INDENT_SPACES);
        out.push_str("__flm_m.");
        out.push_str(export);
        out.push_str(" = ");
        out.push_str(export);
        out.push('\n');
    }
    out.push_str(INDENT_SPACES);
    out.push_str("return __flm_m\n");
    out.push_str(&mod_var);
    out.push_str(" = ");
    out.push_str(&init_fn);
    out.push_str("()\n");
}

impl<F> LocalImportExpander<'_, F>
where
    F: FnMut(&str) -> Option<String>,
{
    fn load_with_chdir_fallback(&mut self, mod_name: &str, depth: usize) -> Option<String> {
        if let Some(src) = (self.load_module_source)(mod_name) {
            return Some(src);
        }
        if depth == 0 {
            for hint in &self.chdir_hints {
                let dotted_prefix = hint.replace('/', ".");
                let qualified = format!("{dotted_prefix}.{mod_name}");
                if workspace_module_candidate_paths(&qualified).is_some()
                    && let Some(src) = (self.load_module_source)(&qualified)
                {
                    return Some(src);
                }
            }
        }
        None
    }

    fn record_literal_chdir_hint(&mut self, line: &str) {
        let Some(pos) = line.find("chdir(") else {
            return;
        };
        let after = line.get(pos + "chdir(".len()..).unwrap_or("").trim_start();
        let Some(quote @ ('\'' | '"')) = after.chars().next() else {
            return;
        };
        let rest = after.get(1..).unwrap_or("");
        let Some(end_q) = rest.find(quote) else {
            return;
        };
        let raw_dir = rest
            .get(..end_q)
            .unwrap_or("")
            .trim()
            .trim_start_matches("/workspace/")
            .trim_matches('/');
        if raw_dir.is_empty() || raw_dir == "." || raw_dir == "/workspace" {
            return;
        }
        if raw_dir.split('/').all(is_valid_python_identifier)
            && !self.chdir_hints.iter().any(|h| h == raw_dir)
        {
            self.chdir_hints.push(raw_dir.to_owned());
        }
    }

    fn ensure_local_module_loaded(&mut self, mod_name: &str, depth: usize) -> Option<usize> {
        if let Some(&existing_idx) = self.loaded_by_name.get(mod_name) {
            return Some(existing_idx);
        }
        if depth >= MAX_LOCAL_IMPORT_DEPTH || self.active_stack.contains(mod_name) {
            return None;
        }
        let _candidates = workspace_module_candidate_paths(mod_name)?;
        let raw_src = self.load_with_chdir_fallback(mod_name, depth)?;
        let mod_header = crate::tools::python_bridge::scan_python_header(&raw_src);
        let body_src = if mod_header.has_future_imports {
            let future_slice = raw_src
                .get(mod_header.after_docstring..mod_header.after_future_imports)
                .unwrap_or("")
                .trim();
            if !future_slice.is_empty()
                && !self
                    .hoisted_future_imports
                    .iter()
                    .any(|s| s == future_slice)
            {
                self.hoisted_future_imports.push(future_slice.to_owned());
            }
            let doc_prefix = raw_src.get(..mod_header.after_docstring).unwrap_or("");
            let rest = raw_src.get(mod_header.after_future_imports..).unwrap_or("");
            let mut stripped = String::with_capacity(doc_prefix.len() + rest.len() + 1);
            stripped.push_str(doc_prefix);
            if !doc_prefix.is_empty() && !doc_prefix.ends_with('\n') {
                stripped.push('\n');
            }
            stripped.push_str(rest);
            stripped
        } else {
            raw_src
        };

        self.active_stack.insert(mod_name.to_owned());
        let rewritten_body = self.rewrite_module_block(&body_src, depth.saturating_add(1));
        self.active_stack.remove(mod_name);

        let exports = extract_top_level_module_exports(&rewritten_body);
        let slug = mod_name.replace(MODULE_DOT_SEP, MODULE_SLUG_SEP);
        let idx = self.ordered_modules.len();
        self.ordered_modules.push(LoadedLocalModule {
            module_name: mod_name.to_owned(),
            slug,
            rewritten_body,
            exports,
        });
        self.loaded_by_name.insert(mod_name.to_owned(), idx);
        Some(idx)
    }

    fn rewrite_module_block(&mut self, code: &str, depth: usize) -> String {
        let mut out_lines = Vec::new();
        let mut active_triple_quote: Option<&'static str> = None;

        for line in code.lines() {
            if let Some(delim) = active_triple_quote {
                out_lines.push(line.to_owned());
                if count_unescaped_occurrences(line, delim) % 2 == 1 {
                    active_triple_quote = None;
                }
                continue;
            }
            if depth == 0 {
                self.record_literal_chdir_hint(line);
            }
            let rewritten = self.rewrite_local_import_line(line, depth);
            active_triple_quote = detect_unclosed_triple_quote(line);
            out_lines.push(rewritten);
        }

        out_lines.join("\n")
    }

    fn rewrite_local_import_line(&mut self, line: &str, depth: usize) -> String {
        let trimmed = line.trim();
        let indent_len = line.len().saturating_sub(line.trim_start().len());
        let indent = line.get(0..indent_len).unwrap_or("");

        if (trimmed.starts_with(PYTHON_STATEMENT_IMPORT_PREFIX)
            || trimmed.starts_with(PYTHON_STATEMENT_FROM_PREFIX))
            && let Some(stmts) = split_unquoted_semicolons(trimmed)
        {
            let rewritten_stmts: Vec<String> = stmts
                .into_iter()
                .map(|stmt| self.rewrite_local_import_line(stmt, depth))
                .collect();
            let newline_sep = format!("\n{indent}");
            return format!("{indent}{}", rewritten_stmts.join(&newline_sep));
        }

        if let Some(rest) = trimmed.strip_prefix(PYTHON_STATEMENT_IMPORT_PREFIX) {
            let mut kept_imports = Vec::new();
            let mut bindings = Vec::new();
            for clause in rest.split(',') {
                let item = clause.trim();
                if item.is_empty() {
                    continue;
                }
                let (mod_name, alias_opt) = match item.split_once(PYTHON_AS_SPLITTER) {
                    Some((m, a)) => (m.trim(), Some(a.trim())),
                    None => (item, None),
                };
                if let Some(mod_idx) = self.ensure_local_module_loaded(mod_name, depth)
                    && let Some(loaded) = self.ordered_modules.get(mod_idx)
                {
                    let mod_var = format!("__flm_mod_{}", loaded.slug);
                    if let Some(alias) = alias_opt {
                        bindings.push(format!("{alias}{PYTHON_ASSIGN_OP}{mod_var}"));
                    } else if let Some((root_pkg, _rest_pkg)) = mod_name.split_once(MODULE_DOT_SEP)
                    {
                        if mod_name.matches(MODULE_DOT_SEP).count() == 1 {
                            self.package_roots_emitted.insert(root_pkg.to_owned());
                            bindings.push(format!("{mod_name}{PYTHON_ASSIGN_OP}{mod_var}"));
                        } else {
                            kept_imports.push(item);
                        }
                    } else {
                        bindings.push(format!("{mod_name}{PYTHON_ASSIGN_OP}{mod_var}"));
                    }
                } else {
                    kept_imports.push(item);
                }
            }
            if bindings.is_empty() {
                return line.to_owned();
            }
            let mut statements = Vec::new();
            if !kept_imports.is_empty() {
                statements.push(format!(
                    "{PYTHON_STATEMENT_IMPORT_PREFIX}{}",
                    kept_imports.join(", ")
                ));
            }
            statements.extend(bindings);
            return format!("{indent}{}", statements.join(PYTHON_STMT_SEPARATOR));
        }

        if let Some(after_from) = trimmed.strip_prefix(PYTHON_STATEMENT_FROM_PREFIX)
            && let Some((mod_part, imported_part)) = after_from.split_once(PYTHON_IMPORT_SPLITTER)
        {
            let mod_name = mod_part.trim();
            let imported_clean = imported_part
                .trim()
                .trim_start_matches('(')
                .trim_end_matches(')');
            if let Some(mod_idx) = self.ensure_local_module_loaded(mod_name, depth)
                && let Some(loaded) = self.ordered_modules.get(mod_idx)
            {
                let mod_var = format!("__flm_mod_{}", loaded.slug);
                let mut bindings = Vec::new();
                for raw_sym in imported_clean.split(',') {
                    let sym_clause = raw_sym.trim();
                    if sym_clause.is_empty() {
                        continue;
                    }
                    if sym_clause == PYTHON_STAR_IMPORT {
                        for exp in &loaded.exports {
                            if !exp.starts_with('_') {
                                bindings.push(format!("{exp}{PYTHON_ASSIGN_OP}{mod_var}.{exp}"));
                            }
                        }
                        continue;
                    }
                    let (sym_name, local_name) = match sym_clause.split_once(PYTHON_AS_SPLITTER) {
                        Some((s, a)) => (s.trim(), a.trim()),
                        None => (sym_clause, sym_clause),
                    };
                    if is_valid_python_identifier(sym_name)
                        && is_valid_python_identifier(local_name)
                    {
                        bindings.push(format!(
                            "{local_name}{PYTHON_ASSIGN_OP}{mod_var}.{sym_name}"
                        ));
                    }
                }
                if bindings.is_empty() {
                    return format!("{indent}{PYTHON_STATEMENT_PASS}");
                }
                return format!("{indent}{}", bindings.join(PYTHON_STMT_SEPARATOR));
            }
        }

        line.to_owned()
    }
}

/// Extracts top-level (`indent == 0`) symbol definitions (`def`, `class`, and variable assignments)
/// from a workspace `.py` module outside triple-quoted strings.
#[must_use]
pub fn extract_top_level_module_exports(code: &str) -> Vec<String> {
    let mut exports = BTreeSet::new();
    let mut active_triple_quote: Option<&'static str> = None;

    for line in code.lines() {
        if let Some(delim) = active_triple_quote {
            if count_unescaped_occurrences(line, delim) % 2 == 1 {
                active_triple_quote = None;
            }
            continue;
        }
        active_triple_quote = detect_unclosed_triple_quote(line);

        if line.len() != line.trim_start().len() {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for stmt in trimmed.split(';').map(str::trim) {
            collect_statement_exports(stmt, &mut exports);
        }
    }

    exports.into_iter().collect()
}

fn collect_statement_exports(stmt: &str, exports: &mut BTreeSet<String>) {
    if let Some(after_def) = stmt.strip_prefix(DEF_KEYWORD_PREFIX)
        && let Some((fn_name, _)) = after_def.split_once('(')
    {
        let clean = fn_name.trim();
        if is_exportable_module_ident(clean) {
            exports.insert(clean.to_owned());
        }
        return;
    }
    if let Some(after_cls) = stmt.strip_prefix(CLASS_KEYWORD_PREFIX) {
        let cls_name = after_cls.split(['(', ':']).next().unwrap_or("").trim();
        if is_exportable_module_ident(cls_name) {
            exports.insert(cls_name.to_owned());
        }
        return;
    }
    if let Some((lhs, _)) = stmt.split_once('=') {
        let lhs_trim = lhs.trim_end();
        if !lhs_trim.ends_with(['=', '!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^']) {
            let lhs_base = lhs_trim.split(':').next().unwrap_or(lhs_trim).trim();
            for part in lhs_base.split([',', '(', ')', '[', ']']) {
                let clean = part.trim();
                if is_exportable_module_ident(clean) {
                    exports.insert(clean.to_owned());
                }
            }
        }
    }
}

fn is_exportable_module_ident(ident: &str) -> bool {
    is_valid_python_identifier(ident)
        && !is_reserved_session_name(ident)
        && ident != "__name__"
        && !ident.starts_with("__flm_")
}

fn split_unquoted_semicolons(line: &str) -> Option<Vec<&str>> {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut split_points = Vec::new();
    let mut idx = 0usize;

    while let Some(&b) = bytes.get(idx) {
        if in_single {
            if b == b'\\' && bytes.get(idx + 1).is_some() {
                idx += 2;
                continue;
            }
            if b == b'\'' {
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' && bytes.get(idx + 1).is_some() {
                idx += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'"' {
            in_double = true;
        } else if b == b'#' {
            break;
        } else if b == b';' {
            split_points.push(idx);
        }
        idx += 1;
    }

    if split_points.is_empty() {
        return None;
    }

    let mut parts = Vec::with_capacity(split_points.len() + 1);
    let mut start = 0usize;
    for end in split_points {
        if let Some(seg) = line.get(start..end) {
            let trimmed = seg.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
        start = end + 1;
    }
    if let Some(tail) = line.get(start..) {
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    (parts.len() > 1).then_some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_local_import_and_from_import_while_preserving_stdlib_and_unknown() {
        let mut files = BTreeMap::new();
        files.insert(
            "app_cfg.py".to_owned(),
            "PORT = 9090\nMODE = \"prod\"\ndef endpoint():\n    return f\"{MODE}:{PORT}\"\n"
                .to_owned(),
        );
        let src = "import math\nimport app_cfg; print(\"INLINE\", app_cfg.MODE)\nfrom app_cfg import endpoint as ep\nprint(app_cfg.PORT, ep())\n";
        let expanded = expand_local_workspace_imports(src, |mod_name| {
            let cands = workspace_module_candidate_paths(mod_name)?;
            cands.iter().find_map(|p| files.get(p).cloned())
        });
        assert!(expanded.contains("import math"));
        assert!(expanded.contains("def __flm_init_mod_app_cfg():"));
        assert!(expanded.contains("__flm_m.PORT = PORT"));
        assert!(expanded.contains("__flm_m.endpoint = endpoint"));
        assert!(expanded.contains("app_cfg = __flm_mod_app_cfg\nprint(\"INLINE\", app_cfg.MODE)"));
        assert!(expanded.contains("ep = __flm_mod_app_cfg.endpoint"));
    }
}
