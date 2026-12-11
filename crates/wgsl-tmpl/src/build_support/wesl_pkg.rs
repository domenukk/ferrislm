//! Cross-crate fragment library descriptors, derive-path validation, and canonical WESL
//! package directory export.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use super::{Shader, io_error, pipeline::write_if_changed};
use crate::{
    TargetDialect,
    dialect::PushConstantSlot,
    error::{Error, ErrorKind, Result},
    header::{
        Header, PLAIN_WESL_EXTENSION, SourceLanguage, TMPL_WESL_EXTENSION, TestPoint, include_stem,
        source_language,
    },
    names::{is_identifier, is_identifier_char},
    reflect::{ReflectedRustStruct, reflect_wgsl_layout},
};

/// A reusable collection of `//!include` shader fragments exported by another Rust crate
/// (typically the upstream crate's generated `pub const FRAGMENTS: &[(&str, &str)]`).
///
/// Registering a [`FragmentLibrary`] on [`super::EmbedConfig::with_library`] validates every
/// downstream `//!include`, `with K = V` binding, cross-template `<stem>.<Type>` /
/// `<stem>.<PARAM>` domain reference, and `requires:` contract at `cargo build` time, and links
/// `.include_all(<rust_path>.iter().copied())` into generated `Params::template()` with zero
/// duplicated shader source strings.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragmentLibrary {
    /// Fully qualified Rust path to a `&'static [(&'static str, &'static str)]` constant
    /// reachable from the generated module (e.g. `"::shared_shaders::FRAGMENTS"`).
    pub rust_path: String,
    /// `(name, source)` fragment pairs used for build-time validation and domain resolution.
    pub fragments: Vec<(String, String)>,
}

impl FragmentLibrary {
    /// Constructs a [`FragmentLibrary`] from a Rust slice path and `(name, source)` pairs.
    #[must_use]
    pub fn new(rust_path: impl Into<String>, fragments: &[(&str, &str)]) -> Self {
        Self {
            rust_path: rust_path.into(),
            fragments: fragments
                .iter()
                .map(|&(name, src)| (name.to_owned(), src.to_owned()))
                .collect(),
        }
    }
}

/// Validates that `path` is a clean `::`-separated Rust path (optional leading `::`),
/// rejecting arbitrary tokens before splicing into generated code.
pub(super) fn validate_rust_path(context: &str, path: &str) -> Result<String> {
    let trimmed = path.trim();
    let body = trimmed.strip_prefix("::").unwrap_or(trimmed);
    if body.is_empty() {
        return Err(Error::new(
            context,
            0,
            ErrorKind::InvalidHeaderSyntax {
                message: format!("empty Rust path in `{context}`"),
            },
        ));
    }
    for (idx, segment) in body.split("::").enumerate() {
        let (seg, is_raw) = match segment.strip_prefix("r#") {
            Some(s) => (s, true),
            None => (segment, false),
        };
        let first_ok = seg
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        let unrawable = matches!(seg, "crate" | "self" | "super" | "Self");
        let bad_kw = if is_raw {
            unrawable
        } else if unrawable {
            trimmed.starts_with("::") || (idx > 0 && seg != "super" && seg != "self")
        } else {
            crate::codegen::is_rust_keyword(seg)
        };
        if !first_ok || bad_kw || !seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(Error::new(
                context,
                0,
                ErrorKind::InvalidHeaderSyntax {
                    message: format!("invalid Rust path `{trimmed}` in `{context}`"),
                },
            ));
        }
    }
    Ok(trimmed.to_owned())
}

/// Checks whether a user-defined `struct <Name>` variant in `types:` is declared (as `struct Name`,
/// `alias Name`, or imported as `import ...::Name` / `... as Name`) in `sources`.
#[must_use]
pub(crate) fn module_declares_type_name(target_name: &str, sources: &[&str]) -> bool {
    if !is_identifier(target_name) {
        return false;
    }
    for &src in sources {
        let mut comments = crate::comment::CommentState::new();
        let mut clean = String::with_capacity(src.len());
        for line in src.lines() {
            comments.for_each_code_segment(line, |seg| {
                clean.push_str(seg);
                clean.push(' ');
            });
            clean.push('\n');
        }
        if clean_source_declares_type(&clean, target_name) {
            return true;
        }
    }
    false
}

fn clean_source_declares_type(clean: &str, target_name: &str) -> bool {
    for kw in ["struct", "alias", "using", "#define"] {
        let mut cursor = 0_usize;
        while let Some(rel) = clean.get(cursor..).and_then(|t| t.find(kw)) {
            let pos = cursor.saturating_add(rel);
            let after = pos.saturating_add(kw.len());
            let before_ok = pos == 0
                || clean
                    .get(..pos)
                    .and_then(|h| h.chars().next_back())
                    .is_none_or(|c| !is_identifier_char(c));
            if before_ok
                && let Some(tail) = clean.get(after..)
                && tail.starts_with(char::is_whitespace)
                && let Some((id, _)) = crate::names::split_leading_identifier(tail.trim_start())
                && id == target_name
            {
                return true;
            }
            cursor = after;
        }
    }
    // Also accept WESL-imported type names (`import pkg::Foo;` or `import pkg::Bar as Foo;`):
    for item in crate::wesl::split_wesl_module_items(clean) {
        let trimmed = item.trim();
        let stripped = crate::wesl::strip_leading_attrs_and_visibility(trimmed);
        if crate::wesl::strip_keyword_boundary(stripped, crate::wesl::KW_IMPORT).is_some()
            && import_binds_local_name(stripped, target_name)
        {
            return true;
        }
    }
    false
}

fn import_binds_local_name(import_stmt: &str, target_name: &str) -> bool {
    let mut cursor = 0_usize;
    while let Some(rel) = import_stmt.get(cursor..).and_then(|t| t.find(target_name)) {
        let pos = cursor.saturating_add(rel);
        let end = pos.saturating_add(target_name.len());
        let before_ok = import_stmt
            .get(..pos)
            .and_then(|h| h.chars().next_back())
            .is_none_or(|c| !is_identifier_char(c));
        let tail = import_stmt.get(end..).unwrap_or("");
        let after_ok = tail.chars().next().is_none_or(|c| !is_identifier_char(c));
        if before_ok && after_ok {
            let next_non_ws = tail.trim_start();
            // A terminal binding name is followed by `,`, `}`, or `;` (not `::` and not `as Alias`).
            if next_non_ws.starts_with([',', '}', ';']) {
                return true;
            }
        }
        cursor = end;
    }
    false
}

/// Reflects standalone fixed-layout `#[repr(C)]` structs declared in `include/` fragments so
/// shared data structures are hoisted directly into the outer generated module even when included
/// by zero or one kernel.
///
/// Structs declared across `//!if` / `//!match` directives or containing any `//!` template
/// directive inside their body (or referencing fragment `types:`/`params:`) are skipped so only
/// unconditionally fixed-layout structs are hoisted.
#[must_use]
pub(crate) fn reflect_standalone_fragment_structs(
    fragment_sources: &[(&str, &str)],
) -> Vec<ReflectedRustStruct> {
    let mut by_name: BTreeMap<String, Option<ReflectedRustStruct>> = BTreeMap::new();
    for &(_name, src) in fragment_sources {
        let unstable = collect_directive_touched_structs(src);
        let layout = reflect_wgsl_layout(src);
        for s in layout.structs {
            if s.size == 0 || s.fields.is_empty() || unstable.contains(&s.wgsl_name) {
                continue;
            }
            match by_name.get_mut(&s.rust_name) {
                None => {
                    by_name.insert(s.rust_name.clone(), Some(s));
                }
                Some(slot) => {
                    if let Some(prev) = slot.as_ref()
                        && prev != &s
                    {
                        *slot = None;
                    }
                }
            }
        }
    }
    by_name.into_values().flatten().collect()
}

/// Identifies `struct Name` definitions in a raw template fragment that either sit inside a
/// `//!if` / `//!match` conditional block, contain a `//!` template directive inside `{ ... }`,
/// or appear more than once in the file.
fn collect_directive_touched_structs(src: &str) -> std::collections::BTreeSet<String> {
    let mut unstable = std::collections::BTreeSet::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut cond_depth = 0_usize;
    let mut active_struct: Option<(String, usize, bool)> = None;

    for line in src.lines() {
        let trimmed = line.trim_start();
        let is_tmpl_dir = trimmed.starts_with("//!");
        if is_tmpl_dir {
            let after = trimmed.trim_start_matches("//!").trim_start();
            let starts_kw = |kw: &str| {
                after
                    .strip_prefix(kw)
                    .is_some_and(|r| r.starts_with(char::is_whitespace))
            };
            if starts_kw("if") || starts_kw("match") {
                cond_depth = cond_depth.saturating_add(1);
            } else if after == "endif"
                || after == "endmatch"
                || starts_kw("endif")
                || starts_kw("endmatch")
            {
                cond_depth = cond_depth.saturating_sub(1);
            }
            if let Some((_, _, ref mut dirty)) = active_struct {
                *dirty = true;
            }
            continue;
        }
        if active_struct.is_none()
            && let Some(pos) = trimmed.find("struct")
            && (pos == 0
                || trimmed
                    .as_bytes()
                    .get(pos.saturating_sub(1))
                    .is_none_or(|&b| !is_identifier_char(char::from(b))))
            && let Some(tail) = trimmed.get(pos.saturating_add(6)..)
            && tail.starts_with(char::is_whitespace)
            && let Some((name, _)) = crate::names::split_leading_identifier(tail.trim_start())
        {
            let name_owned = name.to_owned();
            let dup = !seen.insert(name_owned.clone());
            let mut braces = 0_usize;
            for ch in trimmed.chars() {
                if ch == '{' {
                    braces = braces.saturating_add(1);
                } else if ch == '}' {
                    braces = braces.saturating_sub(1);
                }
            }
            let dirty = dup || cond_depth > 0;
            if braces == 0 {
                if dirty {
                    unstable.insert(name_owned);
                }
            } else {
                active_struct = Some((name_owned, braces, dirty));
            }
            continue;
        }
        if let Some((ref name, ref mut braces, dirty)) = active_struct {
            for ch in trimmed.chars() {
                if ch == '{' {
                    *braces = braces.saturating_add(1);
                } else if ch == '}' {
                    *braces = braces.saturating_sub(1);
                }
            }
            if *braces == 0 {
                if dirty || cond_depth > 0 {
                    unstable.insert(name.clone());
                }
                active_struct = None;
            }
        }
    }
    unstable
}

/// Expands every `.tmpl.wesl` shader in `shaders` (using its primary `test-matrix:` or default
/// point) into canonicalized `.wesl` files inside `wesl_out_dir`, preserving relative subdirectory
/// hierarchy for direct consumption by `wesl::Wesl`, `wesl::PkgBuilder`, or game asset loaders.
pub(super) fn write_exported_wesl_tree(
    shaders: &[Shader],
    known_headers: &BTreeMap<String, Header>,
    external_includes: &[(String, String)],
    wesl_out_dir: &Path,
) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(wesl_out_dir).map_err(|err| {
        io_error(
            wesl_out_dir,
            format!("cannot create WESL output dir: {err}"),
        )
    })?;

    let mut all_includes: BTreeMap<&str, &str> = BTreeMap::new();
    for (name, src) in external_includes {
        all_includes.insert(include_stem(name), src.as_str());
    }
    for shader in shaders {
        all_includes.insert(shader.name.as_str(), shader.source.as_str());
    }

    let default_point = TestPoint::default();
    let mut written = Vec::new();

    for shader in shaders {
        if source_language(&shader.relative_with_ext) != Some(SourceLanguage::Wesl) {
            continue;
        }
        // Skip mounted external `include_dirs` fragments (only export templates rooted in `shader_dir`).
        if shader.is_external_include {
            continue;
        }
        let has_decls = !shader.header.types.is_empty() || !shader.header.params.is_empty();
        if !shader.is_fragment && has_decls && shader.header.test_matrix.is_empty() {
            return Err(Error::new(
                &shader.relative_with_ext,
                shader.header.end_line,
                ErrorKind::MissingTestMatrix {
                    stem: shader.name.clone(),
                },
            ));
        }
        let point = if let Some(first) = shader.header.test_matrix.first() {
            first
        } else if shader
            .header
            .types
            .values()
            .all(|t| t.default_binding().is_some())
            && shader.header.params.values().all(|p| p.default.is_some())
        {
            &default_point
        } else {
            // Parameterized `include/` fragment without standalone defaults is spliced into callers.
            continue;
        };

        let mut includes = all_includes.clone();
        includes.remove(shader.name.as_str());
        let slot = shader
            .header
            .webgpu_push_slot
            .unwrap_or(PushConstantSlot::DEFAULT_WEBGPU);
        let body = crate::template::expand_point_body_borrowed(
            &shader.relative_with_ext,
            &shader.source,
            &shader.header,
            point,
            &includes,
            known_headers,
            TargetDialect::Wesl,
        )?;
        let lowered = crate::dialect::try_lower_dialect_with_slot(
            &shader.relative_with_ext,
            body,
            TargetDialect::Wesl,
            slot,
        )?;
        // Also verify all remaining `test-matrix:` points and `fallback: required` when set:
        let mut portable_seen =
            crate::detect_required_features(lowered.as_str(), TargetDialect::Wesl).is_empty();
        let mut feat_summaries = Vec::new();
        if shader.header.require_portable_fallback {
            let f0 = crate::detect_required_features(lowered.as_str(), TargetDialect::Wesl);
            feat_summaries.push(format!("#0 requires [{f0}]"));
        }
        for (idx, extra_pt) in shader.header.test_matrix.iter().enumerate().skip(1) {
            let extra_body = crate::template::expand_point_body_borrowed(
                &shader.relative_with_ext,
                &shader.source,
                &shader.header,
                extra_pt,
                &includes,
                known_headers,
                TargetDialect::Wesl,
            )?;
            let extra_low = crate::dialect::try_lower_dialect_with_slot(
                &shader.relative_with_ext,
                extra_body,
                TargetDialect::Wesl,
                slot,
            )?;
            let req = crate::detect_required_features(extra_low.as_str(), TargetDialect::Wesl);
            portable_seen |= req.is_empty();
            if shader.header.require_portable_fallback {
                feat_summaries.push(format!("#{idx} requires [{req}]"));
            }
        }
        if shader.header.require_portable_fallback && !portable_seen {
            return Err(Error::new(
                &shader.relative_with_ext,
                shader.header.end_line,
                ErrorKind::MissingPortableFallback {
                    shader: shader.name.clone(),
                    missing_summary: feat_summaries.join("; "),
                },
            ));
        }

        let rel_wesl = shader
            .relative_with_ext
            .strip_suffix(TMPL_WESL_EXTENSION)
            .map_or_else(
                || format!("{}{PLAIN_WESL_EXTENSION}", shader.name),
                |prefix| format!("{prefix}{PLAIN_WESL_EXTENSION}"),
            );
        let dest = wesl_out_dir.join(&rel_wesl);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_error(parent, format!("cannot create WESL subdir: {err}")))?;
        }
        write_if_changed(&dest, lowered.as_str())?;
        written.push(dest);
    }

    Ok(written)
}
