//! Lowering declarations to native WGSL/WESL/MSL/GLSL, and splicing them into the expanded module.
//!
//! A `types:` GPU type parameter becomes `alias Scalar = f16;` (WGSL/WESL), `using Scalar = half;`
//! (MSL), or `#define Scalar float16_t` (GLSL); a `params:` or `consts:` entry becomes
//! `const WORKGROUP_SIZE: u32 = 256u;` (with named `u32` discriminant constants emitted alongside
//! symbolic enums); and an `overrides:` entry becomes `@id(N) override NAME: bool = false;`
//! (WGSL/WESL), `constant bool NAME [[function_constant(N)]];` (MSL), or
//! `layout(constant_id = N) const bool NAME = false;` (GLSL).
//!
//! [`Prologue`] collects every unit's contributions, synthesizes required W3C WGSL `enable`
//! and `requires` directives from the lowered declarations and active expanded body, and
//! rejects declaration contradictions instead of emitting broken shaders.

mod scan;

use std::collections::{BTreeMap, BTreeSet};

pub(crate) use scan::scan_directives_for_dialect;
#[cfg(test)]
use scan::{
    F16_TYPES, PACKED_DOT_BUILTINS, SUBGROUP_BUILTIN_VALUES, SUBGROUP_BUILTINS,
    SUBGROUP_MATRIX_FUNCS, SUBGROUP_MATRIX_TYPES,
};
#[cfg(test)]
pub(crate) use scan::{
    enables_extension, enables_f16, scan_required_extensions, scan_required_language_extensions,
};

use crate::{
    comment::CommentState,
    dialect::TargetDialect,
    error::{Error, ErrorKind, Result},
    names::{is_identifier_char, split_leading_identifier},
    param::{ScalarType, ScalarValue, WgslExtension, WgslType},
    wesl::{KW_IMPORT, strip_keyword_boundary, strip_leading_attrs_and_visibility},
};

/// Extension directive a module needs before it may mention `f16`.
#[cfg(test)]
const ENABLE_F16: &str = "enable f16;";

/// Keyword starting a WGSL extension directive (`enable <ext>;`).
pub(super) const KW_ENABLE: &str = "enable";

/// Keyword starting a WGSL `requires` directive (`requires <feature>;`).
pub(super) const KW_REQUIRES: &str = "requires";

/// Keyword starting a WGSL `diagnostic` directive.
pub(super) const KW_DIAGNOSTIC: &str = "diagnostic";

/// Prefix of a C++/MSL `#include` preprocessor directive.
const PREPROC_INCLUDE: &str = "#include";

/// Prefix of a GLSL `#version` preprocessor directive.
const PREPROC_VERSION: &str = "#version";

/// Prefix of a GLSL `#extension` preprocessor directive.
const PREPROC_EXTENSION: &str = "#extension";

/// Prefix of a GLSL/MSL `#pragma` preprocessor directive.
const PREPROC_PRAGMA: &str = "#pragma";

/// Prefix of a C++/MSL `using namespace` directive.
const MSL_USING_NAMESPACE_PREFIX: &str = "using namespace";

/// Terminates a WGSL/WESL/MSL/GLSL statement.
pub(super) const STATEMENT_END: char = ';';

/// Terminates a source line.
pub(super) const LINE_END: char = '\n';

/// WGSL keywords that introduce a module-scope item, used to detect a body redeclaration.
const ITEM_KEYWORDS: &[&str] = &["alias", "const", "fn", "override", "struct", "var"];

/// A frontmatter declaration, lowered to the WGSL/WESL, MSL, or GLSL item it will be emitted as.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Declaration {
    /// A built-in `types:` entry (`alias Name = f16;` / `using Name = half;` / `#define Name float16_t`).
    Alias(WgslType),
    /// A user-defined struct `types:` entry (`alias Name = PackedTile;`).
    StructAlias(String),
    /// A `params:` or `consts:` entry (`const NAME: u32 = 256u;` / `constant uint NAME = 256u;`).
    Const(ScalarValue),
    /// A generated symbolic-enum variant discriminant (`const BLEND_MODE_MULTIPLY: u32 = 1u;`),
    /// carrying its `(enum_owner, variant_name, index)` identity so collisions across unrelated
    /// enums or parameters fail even when the `u32` discriminant happens to match.
    EnumVariantConst {
        /// Canonical owner key (`"type:BlendMode"` for named `types:` enums, `"param:FILTER"` for inline).
        owner: String,
        /// Variant name (`"Multiply"`).
        variant: String,
        /// Zero-based `u32` discriminant.
        discriminant: u32,
    },
    /// An `overrides:` entry (`@id(N) override NAME: bool = false;`).
    Override {
        /// Specialization constant numeric ID.
        id: u32,
        /// Declared scalar type.
        ty: ScalarType,
        /// Optional explicit default value.
        default: Option<ScalarValue>,
        /// In-domain syntactic fallback for GLSL `layout(constant_id = N) const` when `default` is `None`.
        glsl_fallback: Option<ScalarValue>,
    },
}

impl Declaration {
    /// Renders the declaration as the WGSL line it lowers to.
    fn render(&self, name: &str) -> String {
        self.render_for(name, TargetDialect::Vulkan)
    }

    /// Renders a human-readable identity string for contradiction diagnostics.
    fn describe_for_conflict(&self, name: &str) -> String {
        match self {
            Self::EnumVariantConst {
                owner,
                variant,
                discriminant,
            } => format!("const {name}: u32 = {discriminant}u (from {owner}::{variant})"),
            other => other.render(name),
        }
    }

    /// Renders the declaration for the specified [`TargetDialect`].
    fn render_for(&self, name: &str, dialect: TargetDialect) -> String {
        let as_scalar = match self {
            Self::Const(v) => Some(*v),
            Self::EnumVariantConst { discriminant, .. } => Some(ScalarValue::U32(*discriminant)),
            Self::Alias(_) | Self::StructAlias(_) | Self::Override { .. } => None,
        };
        if let Some(value) = as_scalar {
            return match dialect {
                TargetDialect::Msl => format!(
                    "constant {} {name} = {}{STATEMENT_END}",
                    value.ty().as_msl_str(),
                    value.to_msl_literal()
                ),
                TargetDialect::Glsl => format!(
                    "const {} {name} = {}{STATEMENT_END}",
                    value.ty().as_glsl_str(),
                    value.to_glsl_literal()
                ),
                TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => format!(
                    "const {name}: {} = {}{STATEMENT_END}",
                    value.ty(),
                    value.to_wgsl_literal()
                ),
            };
        }

        match (dialect, self) {
            (TargetDialect::Msl, Self::Alias(ty)) => {
                format!("using {name} = {}{STATEMENT_END}", ty.as_msl_str())
            }
            (TargetDialect::Msl, Self::StructAlias(st)) => {
                format!("using {name} = {st}{STATEMENT_END}")
            }
            (TargetDialect::Msl, &Self::Override { id, ty, .. }) => format!(
                "constant {} {name} [[function_constant({id})]]{STATEMENT_END}",
                ty.as_msl_str()
            ),
            (TargetDialect::Glsl, Self::Alias(ty)) => {
                format!("#define {name} {}", ty.as_glsl_str())
            }
            (TargetDialect::Glsl, Self::StructAlias(st)) => {
                format!("#define {name} {st}")
            }
            (
                TargetDialect::Glsl,
                &Self::Override {
                    id,
                    ty,
                    default,
                    glsl_fallback,
                },
            ) => {
                let init = default.or(glsl_fallback).unwrap_or_else(|| ty.witness());
                format!(
                    "layout(constant_id = {id}) const {} {name} = {}{STATEMENT_END}",
                    ty.as_glsl_str(),
                    init.to_glsl_literal()
                )
            }
            (
                TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl,
                Self::Alias(ty),
            ) => format!("alias {name} = {ty}{STATEMENT_END}"),
            (
                TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl,
                Self::StructAlias(st),
            ) => format!("alias {name} = {st}{STATEMENT_END}"),
            (
                TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl,
                &Self::Override {
                    id, ty, default, ..
                },
            ) => match default {
                Some(val) => format!(
                    "@id({id}) override {name}: {ty} = {}{STATEMENT_END}",
                    val.to_wgsl_literal()
                ),
                None => format!("@id({id}) override {name}: {ty}{STATEMENT_END}"),
            },
            (_, Self::Const(_) | Self::EnumVariantConst { .. }) => String::new(),
        }
    }

    /// Returns `true` if this declaration lowers to a literal module-scope constant.
    const fn is_constant(&self) -> bool {
        matches!(self, Self::Const(_) | Self::EnumVariantConst { .. })
    }

    /// Returns `true` if emitting this declaration obliges a WGSL/WESL module to `enable f16;`.
    const fn requires_f16(&self) -> bool {
        match *self {
            Self::Alias(ty) => ty.requires_f16_enable(),
            Self::StructAlias(_) | Self::EnumVariantConst { .. } => false,
            Self::Const(val) => val.ty().requires_f16_enable(),
            Self::Override { ty, .. } => ty.requires_f16_enable(),
        }
    }
}

/// The module-scope extensions and declarations every expanded unit contributed.
#[derive(Debug, Clone, Default)]
pub(crate) struct Prologue {
    extensions: BTreeSet<WgslExtension>,
    declarations: BTreeMap<String, Declaration>,
    override_ids: BTreeMap<u32, String>,
    symbolic_enums: BTreeMap<String, Vec<String>>,
}

impl Prologue {
    /// Records `name`'s lowered declaration, or reports a contradiction.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::ConflictingDeclaration`] if `name` is already recorded with a
    /// different lowering, or if an `override` reuses an `@id(N)` already claimed by another
    /// override in the same translation unit.
    pub(crate) fn declare(
        &mut self,
        unit: &str,
        line: usize,
        name: &str,
        declaration: Declaration,
    ) -> Result<()> {
        if let Some(existing) = self.declarations.get(name) {
            if *existing == declaration {
                return Ok(());
            }
            return Err(Error::new(
                unit,
                line,
                ErrorKind::ConflictingDeclaration {
                    name: name.to_owned(),
                    first: existing.describe_for_conflict(name),
                    second: declaration.describe_for_conflict(name),
                },
            ));
        }
        if let Declaration::Override { id, .. } = declaration {
            if let Some(first_name) = self.override_ids.get(&id)
                && first_name != name
            {
                let first = self.declarations.get(first_name).map_or_else(
                    || format!("@id({id}) override {first_name}"),
                    |d| d.render(first_name),
                );
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::ConflictingDeclaration {
                        name: name.to_owned(),
                        first,
                        second: declaration.render(name),
                    },
                ));
            }
            self.override_ids.insert(id, name.to_owned());
        }
        if declaration.requires_f16() {
            self.extensions.insert(WgslExtension::F16);
        }
        self.declarations.insert(name.to_owned(), declaration);
        Ok(())
    }

    /// Declares all `const <PREFIX>_<VARIANT>: u32 = <idx>u;` discriminant constants for a
    /// symbolic enum constraint (either a named `types:` enum or an inline `params:`/`consts:` enum).
    pub(crate) fn declare_symbolic_variants(
        &mut self,
        unit: &str,
        line: usize,
        param_name: &str,
        type_name: Option<&str>,
        variants: &[String],
    ) -> Result<()> {
        let owner = match type_name {
            Some(ty) => {
                if let Some(existing) = self.symbolic_enums.get(ty) {
                    if existing != variants {
                        return Err(Error::new(
                            unit,
                            line,
                            ErrorKind::ConflictingDeclaration {
                                name: ty.to_owned(),
                                first: format!("enum({})", existing.join(", ")),
                                second: format!("enum({})", variants.join(", ")),
                            },
                        ));
                    }
                } else {
                    self.symbolic_enums.insert(ty.to_owned(), variants.to_vec());
                }
                format!("enum {ty}")
            }
            None => format!("param {param_name}"),
        };
        for (idx, variant) in variants.iter().enumerate() {
            let Ok(discriminant) = u32::try_from(idx) else {
                return Err(Error::new(
                    unit,
                    line,
                    ErrorKind::InvalidHeaderSyntax {
                        message: format!("symbolic enum `{owner}` exceeds `u32::MAX` variants"),
                    },
                ));
            };
            let const_name = crate::param::symbolic_variant_const_name(
                type_name.unwrap_or(param_name),
                type_name.is_some(),
                variant,
            );
            self.declare(
                unit,
                line,
                &const_name,
                Declaration::EnumVariantConst {
                    owner: owner.clone(),
                    variant: variant.clone(),
                    discriminant,
                },
            )?;
        }
        Ok(())
    }

    /// Renders every required `enable <ext>;` and `requires <lang_ext>;` not already present
    /// in `source`, followed by every lowered declaration for `dialect`, skipping the body scanner
    /// when `need_body_scan` is proven `false` by pre-compiled unit analysis.
    pub(crate) fn render_for_dialect_fast(
        &self,
        source: &str,
        dialect: TargetDialect,
        need_body_scan: bool,
    ) -> String {
        let mut out = String::with_capacity(self.declarations.len().saturating_mul(36));
        if matches!(
            dialect,
            TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl
        ) {
            if need_body_scan {
                let scanned = scan_directives_for_dialect(source, dialect);
                let mut required_enable = self.extensions.clone();
                for ext in scanned.required_enable {
                    if !scanned.conditionally_enabled.contains(&ext) {
                        required_enable.insert(ext);
                    }
                }
                for extension in required_enable {
                    if !scanned.already_enabled.contains(&extension) {
                        out.push_str(extension.directive_str());
                        out.push(LINE_END);
                    }
                }
                for lang_ext in scanned.required_requires {
                    if !scanned.already_required.contains(&lang_ext)
                        && !scanned.conditionally_required.contains(&lang_ext)
                    {
                        out.push_str(lang_ext.directive_str());
                        out.push(LINE_END);
                    }
                }
            } else {
                for extension in &self.extensions {
                    out.push_str(extension.directive_str());
                    out.push(LINE_END);
                }
            }
        }
        // `xcrun metal -Wall -Werror` rejects a module-scope constant nothing reads, which is what a
        // parameter consumed only by `//!if` directives would otherwise lower to.
        let used = matches!(dialect, TargetDialect::Msl).then(|| code_identifiers(source));
        for (name, declaration) in &self.declarations {
            if declaration.is_constant()
                && used
                    .as_ref()
                    .is_some_and(|ids| !ids.contains(name.as_str()))
            {
                continue;
            }
            out.push_str(&declaration.render_for(name, dialect));
            out.push(LINE_END);
        }
        out
    }

    /// Returns `true` when no `enable` directives have been requested so far.
    #[must_use]
    pub(crate) fn has_no_extensions(&self) -> bool {
        self.extensions.is_empty()
    }

    /// Returns the number of declarations currently recorded in this prologue.
    #[must_use]
    pub(crate) fn declaration_count(&self) -> usize {
        self.declarations.len()
    }

    /// Appends only the declarations (no extension checks) directly into `out`.
    pub(crate) fn append_declarations_into(&self, dialect: TargetDialect, out: &mut String) {
        for (name, declaration) in &self.declarations {
            out.push_str(&declaration.render_for(name, dialect));
            out.push(LINE_END);
        }
    }

    /// Renders every declaration and required extension directive for `dialect`.
    pub(crate) fn render_for_dialect(&self, source: &str, dialect: TargetDialect) -> String {
        self.render_for_dialect_fast(source, dialect, true)
    }

    /// Renders every declaration, preceded by `enable f16;` when one of them needs it.
    #[cfg(test)]
    pub(crate) fn render(&self, already_enables_f16: bool) -> String {
        self.render_for_dialect(
            if already_enables_f16 { ENABLE_F16 } else { "" },
            TargetDialect::Vulkan,
        )
    }
}

/// Collects every identifier-shaped token of `source` that lies outside comments.
fn code_identifiers(source: &str) -> BTreeSet<&str> {
    let mut identifiers = BTreeSet::new();
    let mut comments = CommentState::new();
    for line in source.split_inclusive(LINE_END) {
        comments.for_each_code_span(line, |span| {
            if let Some(code) = line.get(span) {
                identifiers.extend(
                    code.split(|c: char| !is_identifier_char(c))
                        .filter(|token| !token.is_empty()),
                );
            }
        });
    }
    identifiers
}

/// Strips `keyword` when followed by at least one whitespace character, returning the
/// trimmed remainder.
pub(super) fn strip_keyword_ws<'a>(text: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = text.strip_prefix(keyword)?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    Some(rest.trim_start())
}

/// Splices `prologue` into `source` in place, at the first position a declaration may
/// legally appear.
pub(crate) fn splice_prologue(source: &mut String, prologue: &str) {
    splice_prologue_from(source, 0, prologue);
}

/// Splices `prologue` into `source[base..]` in place (avoiding an extra buffer copy in `expand_into`).
pub(crate) fn splice_prologue_from(source: &mut String, base: usize, prologue: &str) {
    if prologue.is_empty() {
        return;
    }
    let rel = source.get(base..).map_or(0, first_declaration_offset);
    let mut at = base.saturating_add(rel);
    if at == source.len() && base < source.len() && !source.ends_with(LINE_END) {
        source.push(LINE_END);
        at = source.len();
    }
    source.insert_str(at, prologue);
}

pub(crate) use scan::scan_unit_flags_conservative;

/// Returns `true` if a trimmed statement starts a WGSL/WESL/MSL semicolon-terminated preamble
/// statement (`import`, `enable`, `requires`, `diagnostic`, `using namespace`).
fn starts_semicolon_preamble(trimmed: &str) -> bool {
    const PREAMBLE_KEYWORDS: [&str; 4] = [KW_IMPORT, KW_ENABLE, KW_REQUIRES, KW_DIAGNOSTIC];
    let stripped = strip_leading_attrs_and_visibility(trimmed);
    if stripped.is_empty() {
        return trimmed.starts_with('@')
            || trimmed == crate::wesl::KW_PUBLIC
            || trimmed == crate::wesl::KW_PRIVATE;
    }
    if stripped.starts_with('@') && has_unclosed_leading_attr_paren(stripped) {
        return true;
    }
    PREAMBLE_KEYWORDS
        .iter()
        .any(|kw| strip_keyword_boundary(stripped, kw).is_some())
        || strip_keyword_ws(stripped, MSL_USING_NAMESPACE_PREFIX).is_some()
}

/// Returns `true` if `s` starts with `@<ident>(` whose matching closing `)` has not yet appeared.
fn has_unclosed_leading_attr_paren(s: &str) -> bool {
    let Some(after_at) = s.strip_prefix('@') else {
        return false;
    };
    let after_at = after_at.trim_start();
    let ident_len = after_at
        .find(|c: char| !is_identifier_char(c))
        .unwrap_or(after_at.len());
    if ident_len == 0 {
        return true;
    }
    let after_ident = after_at.get(ident_len..).unwrap_or("").trim_start();
    after_ident.starts_with('(') && crate::wesl::find_balanced_paren_end(after_ident).is_none()
}

/// Returns `true` if a trimmed line is a newline-terminated preprocessor preamble directive
/// (`#include`, `#version`, `#extension`, `#pragma`).
fn is_preprocessor_preamble(trimmed: &str) -> bool {
    strip_keyword_ws(trimmed, PREPROC_INCLUDE).is_some()
        || strip_keyword_ws(trimmed, PREPROC_VERSION).is_some()
        || strip_keyword_ws(trimmed, PREPROC_EXTENSION).is_some()
        || strip_keyword_ws(trimmed, PREPROC_PRAGMA).is_some()
}

/// Finds the byte offset of the first position where a module-scope declaration may appear.
pub(crate) fn first_declaration_offset(source: &str) -> usize {
    let mut offset = 0_usize;
    let mut comments = CommentState::new();
    let mut stmt_buf = String::new();
    let mut stmt_start_line_offset = 0_usize;

    for line in source.split_inclusive(LINE_END) {
        let line_start = offset;
        let line_end = offset.saturating_add(line.len());
        let mut saw_non_preamble = false;
        let mut saw_completed_stmt_on_line = false;
        let mut split_within_line: Option<usize> = None;

        comments.for_each_code_span(line, |span| {
            if saw_non_preamble {
                return;
            }
            let Some(seg) = line.get(span.clone()) else {
                return;
            };
            let trimmed_seg = seg.trim();
            if stmt_buf.trim().is_empty() && is_preprocessor_preamble(trimmed_seg) {
                return;
            }
            let mut seg_cursor = 0_usize;
            while let Some(tail) = seg.get(seg_cursor..) {
                if let Some(semi_rel) = tail.find(STATEMENT_END) {
                    let piece = tail.get(..semi_rel).unwrap_or("");
                    if stmt_buf.trim().is_empty() && !piece.trim().is_empty() {
                        stmt_start_line_offset = if seg_cursor > 0 || saw_completed_stmt_on_line {
                            line_start
                                .saturating_add(span.start)
                                .saturating_add(seg_cursor)
                        } else {
                            line_start
                        };
                    }
                    stmt_buf.push_str(piece);
                    let stmt_trimmed = stmt_buf.trim();
                    if !stmt_trimmed.is_empty() && !starts_semicolon_preamble(stmt_trimmed) {
                        saw_non_preamble = true;
                        split_within_line = Some(stmt_start_line_offset);
                        break;
                    }
                    stmt_buf.clear();
                    saw_completed_stmt_on_line = true;
                    seg_cursor = seg_cursor.saturating_add(semi_rel).saturating_add(1);
                } else {
                    if !tail.trim().is_empty() {
                        if stmt_buf.trim().is_empty() {
                            stmt_start_line_offset = if seg_cursor > 0 || saw_completed_stmt_on_line
                            {
                                line_start
                                    .saturating_add(span.start)
                                    .saturating_add(seg_cursor)
                            } else {
                                line_start
                            };
                        }
                        stmt_buf.push_str(tail);
                        stmt_buf.push(' ');
                        let stmt_trimmed = stmt_buf.trim();
                        if !starts_semicolon_preamble(stmt_trimmed) {
                            saw_non_preamble = true;
                            split_within_line = Some(stmt_start_line_offset);
                        }
                    }
                    break;
                }
            }
        });

        if saw_non_preamble {
            if let Some(inline_at) = split_within_line {
                return inline_at;
            }
            return stmt_start_line_offset;
        }
        offset = line_end;
    }

    offset
}

/// Returns the name a body line declares as a module-scope WGSL/WESL item, if it declares one.
///
/// Strips leading attributes (`@if(...)`, `@id(0)`) and WESL `public` / `private` modifiers so
/// `public const WORKGROUP_SIZE: u32 = 64u;` cannot shadow a frontmatter declaration.
pub(crate) fn declared_item(line: &str) -> Option<&str> {
    let stripped = strip_leading_attrs_and_visibility(line);
    ITEM_KEYWORDS.iter().find_map(|keyword| {
        let after_keyword = strip_keyword_ws(stripped, keyword)?;
        split_leading_identifier(after_keyword).map(|(name, _)| name)
    })
}

#[cfg(test)]
mod tests;
