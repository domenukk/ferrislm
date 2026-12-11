//! Typed `requires:` interface contracts for `//!include` fragments.
//!
//! A shared fragment can declare the module-scope symbols an including shader must provide:
//!
//! ```wgsl
//! /*! ---
//! name: tile_core
//! description: Shared tiled matmul helpers
//! requires:
//!   - var in_q8: storage<read>
//!   - var out_c: storage<read_write>
//!   - fn load_weight
//!   - struct PushConstants
//!   - alias Scalar
//! --- */
//! ```
//!
//! Contracts are verified both statically during [`crate::validate_source`] and against the
//! final expanded module during [`crate::Template::expand`].

use super::{Header, KEY_SEPARATOR, syntax};
use crate::{
    comment::CommentState,
    error::Result,
    names::{is_identifier, is_identifier_char, split_leading_identifier},
};

/// Required address space / access mode for a `requires: - var <name>[: <kind>]` contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequiredVarKind {
    /// Any module-scope `var` declaration with the required name.
    Any,
    /// `var<storage>` or `var<storage, ...>`.
    Storage,
    /// `var<storage, read>` (or `var<storage>`).
    StorageRead,
    /// `var<storage, read_write>`.
    StorageReadWrite,
    /// `var<uniform>`.
    Uniform,
    /// `var<workgroup>`.
    Workgroup,
    /// `var<private>`.
    Private,
    /// `var<push_constant>` or `var<immediate>`.
    PushConstant,
}

impl RequiredVarKind {
    /// Parses the optional `: <kind>` annotation on a `var` contract item.
    fn parse(raw: &str) -> Option<Self> {
        let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
        match compact.as_str() {
            "storage" => Some(Self::Storage),
            "storage<read>" | "storage,read" => Some(Self::StorageRead),
            "storage<read_write>" | "storage,read_write" => Some(Self::StorageReadWrite),
            "uniform" => Some(Self::Uniform),
            "workgroup" => Some(Self::Workgroup),
            "private" => Some(Self::Private),
            "push_constant" | "immediate" => Some(Self::PushConstant),
            _ => None,
        }
    }

    /// Formats this kind as written in frontmatter.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Any => "",
            Self::Storage => "storage",
            Self::StorageRead => "storage<read>",
            Self::StorageReadWrite => "storage<read_write>",
            Self::Uniform => "uniform",
            Self::Workgroup => "workgroup",
            Self::Private => "private",
            Self::PushConstant => "push_constant",
        }
    }
}

/// Kind of module-scope symbol required by an `//!include` fragment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequiredItemKind {
    /// `fn <name>(...)`
    Fn,
    /// `struct <name> { ... }`
    Struct,
    /// `alias <name> = ...;` or `types: - <name>`
    Alias,
    /// `const <name>` / `params: - <name>` / `overrides: - <name>`
    Const,
    /// `var[<space>] <name>`
    Var(RequiredVarKind),
}

/// One typed interface requirement declared in a fragment's `requires:` section.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IncludeRequirement {
    /// Required symbol kind (`fn`, `struct`, `alias`, `const`, `var`).
    pub kind: RequiredItemKind,
    /// Required identifier name.
    pub name: String,
    /// 1-based line in the fragment frontmatter.
    pub line: usize,
}

impl IncludeRequirement {
    /// Parses one `- <kind> <name>[: <var_kind>]` entry inside `requires:`.
    pub(super) fn parse(unit: &str, line: usize, raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let Some((kw, rest)) = trimmed.split_once(char::is_whitespace) else {
            return Err(syntax(
                unit,
                line,
                format!(
                    "expected `<fn|struct|alias|const|var> <NAME>` inside `requires:`, found {trimmed:?}"
                ),
            ));
        };
        let rest = rest.trim();
        let (kind, name) = match kw {
            "fn" => (RequiredItemKind::Fn, rest),
            "struct" => (RequiredItemKind::Struct, rest),
            "alias" => (RequiredItemKind::Alias, rest),
            "const" => (RequiredItemKind::Const, rest),
            "var" => {
                if let Some((var_name, var_kind_raw)) = rest.split_once(KEY_SEPARATOR) {
                    let var_kind = RequiredVarKind::parse(var_kind_raw).ok_or_else(|| {
                        syntax(
                            unit,
                            line,
                            format!(
                                "unknown `requires:` var qualifier {:?} (expected one of: storage, storage<read>, storage<read_write>, uniform, workgroup, private, push_constant)",
                                var_kind_raw.trim()
                            ),
                        )
                    })?;
                    (RequiredItemKind::Var(var_kind), var_name.trim())
                } else {
                    (RequiredItemKind::Var(RequiredVarKind::Any), rest)
                }
            }
            other => {
                return Err(syntax(
                    unit,
                    line,
                    format!(
                        "unknown `requires:` item kind `{other}` (expected one of: fn, struct, alias, const, var)"
                    ),
                ));
            }
        };

        if !is_identifier(name) || crate::wesl::is_forbidden_feature_ident(name) {
            return Err(syntax(
                unit,
                line,
                format!("invalid identifier {name:?} in `requires:` entry {trimmed:?}"),
            ));
        }

        Ok(Self {
            kind,
            name: name.to_owned(),
            line,
        })
    }

    /// Formats the requirement for diagnostics (e.g. `var in_q8: storage<read>`).
    #[must_use]
    pub fn describe(&self) -> String {
        match self.kind {
            RequiredItemKind::Fn => format!("fn {}", self.name),
            RequiredItemKind::Struct => format!("struct {}", self.name),
            RequiredItemKind::Alias => format!("alias {}", self.name),
            RequiredItemKind::Const => format!("const {}", self.name),
            RequiredItemKind::Var(RequiredVarKind::Any) => format!("var {}", self.name),
            RequiredItemKind::Var(vk) => format!("var {}: {}", self.name, vk.as_str()),
        }
    }
}

/// Checks whether a module (its header + source + any other included sources) satisfies `req`.
#[must_use]
pub(crate) fn module_satisfies_requirement(
    caller_header: &Header,
    caller_source: &str,
    extra_units: &[(&Header, &str)],
    req: &IncludeRequirement,
) -> bool {
    if header_satisfies_requirement(caller_header, req)
        || source_satisfies_requirement(caller_source, req)
    {
        return true;
    }
    extra_units.iter().any(|&(hdr, src)| {
        header_satisfies_requirement(hdr, req) || source_satisfies_requirement(src, req)
    })
}

/// Checks whether `header` declarations alone satisfy `req`.
fn header_satisfies_requirement(header: &Header, req: &IncludeRequirement) -> bool {
    match req.kind {
        RequiredItemKind::Alias => header.types.contains_key(&req.name),
        RequiredItemKind::Const => {
            header.consts.contains_key(&req.name)
                || header.params.contains_key(&req.name)
                || header.overrides.contains_key(&req.name)
                || header.is_generated_symbolic_const(&req.name)
        }
        RequiredItemKind::Fn | RequiredItemKind::Struct | RequiredItemKind::Var(_) => false,
    }
}

/// Scans comment-stripped module-scope declarations in `source` to check whether `req` is defined.
#[must_use]
pub(crate) fn source_satisfies_requirement(source: &str, req: &IncludeRequirement) -> bool {
    let mut comments = CommentState::new();
    let mut clean = String::with_capacity(source.len());
    for line in source.lines() {
        comments.for_each_code_segment(line, |seg| {
            clean.push_str(seg);
        });
        clean.push('\n');
    }

    let mut brace_depth = 0_usize;
    let mut item_start = 0_usize;
    for (idx, ch) in clean.char_indices() {
        match ch {
            '{' => {
                if brace_depth == 0
                    && let Some(item_head) = clean.get(item_start..idx)
                    && item_head_satisfies(item_head, req)
                {
                    return true;
                }
                brace_depth = brace_depth.saturating_add(1);
            }
            '}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    item_start = idx.saturating_add(1);
                }
            }
            ';' if brace_depth == 0 => {
                if let Some(stmt) = clean.get(item_start..idx)
                    && item_head_satisfies(stmt, req)
                {
                    return true;
                }
                item_start = idx.saturating_add(1);
            }
            _ => {}
        }
    }
    false
}

/// Inspects one comment-stripped module-scope item header (`fn ...`, `struct ...`, `var<...> ...`, etc.).
fn item_head_satisfies(item: &str, req: &IncludeRequirement) -> bool {
    match req.kind {
        RequiredItemKind::Fn => has_keyword_decl(item, "fn", &req.name),
        RequiredItemKind::Struct => has_keyword_decl(item, "struct", &req.name),
        RequiredItemKind::Alias => {
            has_keyword_decl(item, "alias", &req.name) || has_keyword_decl(item, "using", &req.name)
        }
        RequiredItemKind::Const => {
            has_keyword_decl(item, "const", &req.name)
                || has_keyword_decl(item, "override", &req.name)
        }
        RequiredItemKind::Var(var_kind) => matches_var_decl(item, &req.name, var_kind),
    }
}

/// Returns `true` if `item` contains whole-word `<keyword> <name>` outside identifier tails.
fn has_keyword_decl(item: &str, keyword: &str, target_name: &str) -> bool {
    let bytes = item.as_bytes();
    let mut cursor = 0_usize;
    while let Some(rel) = item.get(cursor..).and_then(|t| t.find(keyword)) {
        let pos = cursor.saturating_add(rel);
        let after = pos.saturating_add(keyword.len());
        let before_ok = pos == 0
            || bytes
                .get(pos.saturating_sub(1))
                .is_some_and(|&b| !is_identifier_char(char::from(b)));
        if before_ok
            && let Some(tail) = item.get(after..)
            && tail.starts_with(char::is_whitespace)
            && let Some((ident, _)) = split_leading_identifier(tail.trim_start())
            && ident == target_name
        {
            return true;
        }
        cursor = after;
    }
    false
}

/// Returns `true` if `item` declares `var[<space>] <target_name>` matching `expected_kind`.
fn matches_var_decl(item: &str, target_name: &str, expected_kind: RequiredVarKind) -> bool {
    let bytes = item.as_bytes();
    let mut cursor = 0_usize;
    while let Some(rel) = item.get(cursor..).and_then(|t| t.find("var")) {
        let pos = cursor.saturating_add(rel);
        let after = pos.saturating_add(3);
        let before_ok = pos == 0
            || bytes
                .get(pos.saturating_sub(1))
                .is_some_and(|&b| !is_identifier_char(char::from(b)));
        if !before_ok {
            cursor = after;
            continue;
        }
        let Some(tail) = item.get(after..) else {
            break;
        };
        let trimmed = tail.trim_start();
        let (space_spec, after_space) = if let Some(after_open) = trimmed.strip_prefix('<') {
            let Some(close) = after_open.find('>') else {
                cursor = after;
                continue;
            };
            let spec = after_open.get(..close).unwrap_or("");
            let rest = after_open.get(close.saturating_add(1)..).unwrap_or("");
            (Some(spec), rest.trim_start())
        } else if tail.starts_with(char::is_whitespace) {
            (None, trimmed)
        } else {
            cursor = after;
            continue;
        };

        if let Some((ident, _)) = split_leading_identifier(after_space)
            && ident == target_name
            && var_space_matches(space_spec, expected_kind)
        {
            return true;
        }
        cursor = after;
    }
    false
}

/// Checks whether a WGSL `var<...>` address-space/access-mode specifier matches `expected`.
fn var_space_matches(spec: Option<&str>, expected: RequiredVarKind) -> bool {
    if expected == RequiredVarKind::Any {
        return true;
    }
    let Some(raw) = spec else {
        return false;
    };
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    let space = parts.first().copied().unwrap_or("");
    let access = parts.get(1).copied();
    match expected {
        RequiredVarKind::Any => true,
        RequiredVarKind::Storage => space == "storage",
        RequiredVarKind::StorageRead => space == "storage" && matches!(access, None | Some("read")),
        RequiredVarKind::StorageReadWrite => space == "storage" && access == Some("read_write"),
        RequiredVarKind::Uniform => space == "uniform",
        RequiredVarKind::Workgroup => space == "workgroup",
        RequiredVarKind::Private => space == "private",
        RequiredVarKind::PushConstant => matches!(space, "push_constant" | "immediate"),
    }
}
