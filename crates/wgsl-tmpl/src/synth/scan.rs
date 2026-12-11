//! Extension and language-extension scanner for WGSL/WESL module bodies.

use std::collections::BTreeSet;

use super::{KW_DIAGNOSTIC, KW_ENABLE, KW_REQUIRES, LINE_END, STATEMENT_END, strip_keyword_ws};
use crate::{
    comment::CommentState,
    dialect::TargetDialect,
    names::{is_identifier_char, is_identifier_start, split_leading_identifier},
    param::{WgslExtension, WgslLanguageExtension},
    wesl::{KW_IMPORT, strip_keyword_boundary, strip_leading_attrs_and_visibility},
};

/// Separates the extensions listed in a single `enable` or `requires` directive.
const EXTENSION_SEPARATOR: char = ',';

/// Suffix of a WGSL half-precision floating-point literal (`1.0h`, `0h`, `1.0e-3h`, `0x1.0p-1h`).
const F16_LITERAL_SUFFIX: char = 'h';

/// Sorted table of W3C WGSL predeclared types and type aliases gated by `enable f16;`.
pub(super) const F16_TYPES: &[&str] = &[
    "f16", "mat2x2h", "mat2x3h", "mat2x4h", "mat3x2h", "mat3x3h", "mat3x4h", "mat4x2h", "mat4x3h",
    "mat4x4h", "vec2h", "vec3h", "vec4h",
];

/// Sorted table of W3C WGSL core subgroup built-in values and functions gated by `enable subgroups;`.
///
/// Subgroup-matrix intrinsics live in [`SUBGROUP_MATRIX_FUNCS`] / [`SUBGROUP_MATRIX_TYPES`]
/// because they require `enable chromium_experimental_subgroup_matrix;`, not core `enable subgroups;`.
pub(super) const SUBGROUP_BUILTINS: &[&str] = &[
    "quadBroadcast",
    "quadSwapDiagonal",
    "quadSwapX",
    "quadSwapY",
    "subgroupAdd",
    "subgroupAll",
    "subgroupAnd",
    "subgroupAny",
    "subgroupBallot",
    "subgroupBroadcast",
    "subgroupBroadcastFirst",
    "subgroupElect",
    "subgroupExclusiveAdd",
    "subgroupExclusiveMul",
    "subgroupInclusiveAdd",
    "subgroupInclusiveMul",
    "subgroupMax",
    "subgroupMin",
    "subgroupMul",
    "subgroupOr",
    "subgroupShuffle",
    "subgroupShuffleDown",
    "subgroupShuffleUp",
    "subgroupShuffleXor",
    "subgroupXor",
];

/// Sorted table of `@builtin(...)` names gated by `enable subgroups;`.
pub(super) const SUBGROUP_BUILTIN_VALUES: &[&str] = &["subgroup_invocation_id", "subgroup_size"];

/// Sorted table of subgroup-matrix call built-ins gated by
/// `enable chromium_experimental_subgroup_matrix;`.
pub(super) const SUBGROUP_MATRIX_FUNCS: &[&str] = &[
    "subgroupMatrixLoad",
    "subgroupMatrixMultiply",
    "subgroupMatrixMultiplyAccumulate",
    "subgroupMatrixStore",
];

/// Sorted table of subgroup-matrix type constructors gated by
/// `enable chromium_experimental_subgroup_matrix;`.
pub(super) const SUBGROUP_MATRIX_TYPES: &[&str] = &[
    "subgroup_matrix_left",
    "subgroup_matrix_result",
    "subgroup_matrix_right",
];

/// Sorted table of W3C WGSL built-in functions gated by `requires packed_4x8_integer_dot_product;`.
pub(super) const PACKED_DOT_BUILTINS: &[&str] = &[
    "dot4I8Packed",
    "dot4U8Packed",
    "pack4xI8",
    "pack4xI8Clamp",
    "pack4xU8",
    "pack4xU8Clamp",
    "unpack4xI8",
    "unpack4xU8",
];

/// Address spaces on pointer function parameters that require `unrestricted_pointer_parameters`.
const UNRESTRICTED_PTR_SPACES: &[&str] = &["storage", "uniform", "workgroup"];

/// Result of scanning a WGSL/WESL module for required and existing `enable`/`requires` directives.
#[derive(Debug, Default)]
pub(crate) struct ScannedDirectives {
    /// `enable` extensions required by tokens in the module body.
    pub(crate) required_enable: BTreeSet<WgslExtension>,
    /// `enable` extensions unconditionally declared by the module.
    pub(crate) already_enabled: BTreeSet<WgslExtension>,
    /// `enable` extensions gated behind WESL `@if` / `@elif` / `@else`.
    pub(crate) conditionally_enabled: BTreeSet<WgslExtension>,
    /// `requires` language extensions required by tokens/patterns in the module body.
    pub(crate) required_requires: BTreeSet<WgslLanguageExtension>,
    /// `requires` language extensions unconditionally declared by the module.
    pub(crate) already_required: BTreeSet<WgslLanguageExtension>,
    /// `requires` language extensions gated behind WESL `@if` / `@elif` / `@else`.
    pub(crate) conditionally_required: BTreeSet<WgslLanguageExtension>,
    /// Additional unconditional `enable <ext>;` names outside [`WgslExtension::ALL`].
    pub(crate) extra_unconditional_enables: BTreeSet<String>,
    /// Additional unconditional `requires <feat>;` names outside [`WgslLanguageExtension::ALL`].
    pub(crate) extra_unconditional_requires: BTreeSet<String>,
    /// Concatenated comment- and `@if`-stripped unconditional module body text.
    pub(crate) unconditional_body: String,
}

/// Sound, branch-agnostic lexical scan reporting `(may_touch_extensions, has_wesl_import,
/// has_wesl_condcomp, has_wgsl_directives, may_have_push_or_immediate)` across every
/// comment-stripped segment of `source` (including `@ /*c*/ if`, multi-line `@\nif`, and directives
/// inside any `//!if` / `//!match` branch).
/// Conservative lexical flags scanned once per unit body at IR compile time.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ScannedUnitFlags {
    pub(crate) may_touch_extensions: bool,
    pub(crate) has_wesl_import: bool,
    pub(crate) has_wesl_condcomp: bool,
    pub(crate) has_wesl_chain_cont: bool,
    pub(crate) has_wgsl_directives: bool,
    pub(crate) may_have_push_or_immediate: bool,
}

/// Sound, branch-agnostic lexical scan across every comment-stripped segment of `source`
/// (including `@ /*c*/ if`, multi-line `@\nif`, and directives inside any `//!if`/`//!match` arm).
#[must_use]
pub(crate) fn scan_unit_flags_conservative(source: &str) -> ScannedUnitFlags {
    let mut req_en = BTreeSet::new();
    let mut req_re = BTreeSet::new();
    let mut flags = ScannedUnitFlags::default();
    let mut pending_at = false;
    let mut comments = CommentState::new();

    for line in source.lines() {
        let trimmed = line.trim_start();
        if !comments.in_block_comment() && trimmed.starts_with("//!") {
            continue;
        }
        comments.for_each_code_segment(line, |seg| {
            if !flags.may_touch_extensions {
                scan_segment_tokens(seg, &mut req_en, &mut req_re);
                if !req_en.is_empty() || !req_re.is_empty() {
                    flags.may_touch_extensions = true;
                }
            }
            let mut rest = seg;
            while let Some(ch) = rest.chars().next() {
                if ch.is_whitespace() {
                    rest = rest.get(ch.len_utf8()..).unwrap_or("");
                    continue;
                }
                if ch == '@' {
                    pending_at = true;
                    rest = rest.get(1..).unwrap_or("");
                    continue;
                }
                if is_identifier_start(ch)
                    && let Some((ident, after)) = split_leading_identifier(rest)
                {
                    if pending_at {
                        match ident {
                            "if" => flags.has_wesl_condcomp = true,
                            "elif" | "else" => {
                                flags.has_wesl_condcomp = true;
                                flags.has_wesl_chain_cont = true;
                            }
                            _ => {}
                        }
                    }
                    pending_at = false;
                    match ident {
                        "import" => flags.has_wesl_import = true,
                        "enable" | "requires" => {
                            flags.has_wgsl_directives = true;
                            flags.may_touch_extensions = true;
                        }
                        "diagnostic" => flags.has_wgsl_directives = true,
                        "ptr" => flags.may_touch_extensions = true,
                        "push_constant" | "immediate" => flags.may_have_push_or_immediate = true,
                        _ => {}
                    }
                    rest = after;
                    continue;
                }
                pending_at = false;
                rest = rest.get(ch.len_utf8()..).unwrap_or("");
            }
        });
    }
    flags
}

/// Scans `source` once (outside comments), splitting module-scope items via
/// [`crate::wesl::split_wesl_module_items`] so `;`-less `struct`/`fn` blocks never merge onto
/// subsequent `import` or `enable` statements.
#[cfg(test)]
pub(crate) fn scan_directives(source: &str) -> ScannedDirectives {
    scan_directives_for_dialect(source, TargetDialect::Wesl)
}

pub(crate) fn scan_directives_for_dialect(
    source: &str,
    dialect: TargetDialect,
) -> ScannedDirectives {
    let mut comments = CommentState::new();
    let mut clean = String::with_capacity(source.len());

    for line in source.lines() {
        let mut first = true;
        comments.for_each_code_segment(line, |segment| {
            if !first
                && !clean.ends_with(char::is_whitespace)
                && !segment.starts_with(char::is_whitespace)
            {
                clean.push(' ');
            }
            clean.push_str(segment);
            first = false;
        });
        clean.push(LINE_END);
    }

    let mut result = ScannedDirectives::default();
    let mut in_leading_preamble = true;
    let hoists_mid_file_directives = dialect == TargetDialect::Wesl;

    for raw_item in crate::wesl::split_wesl_module_items(&clean) {
        let trimmed = raw_item.trim().trim_end_matches(STATEMENT_END).trim();
        if trimmed.is_empty() {
            continue;
        }
        let has_cond = crate::wesl::has_wesl_condcomp_attr(trimmed);
        let body_no_attrs = strip_leading_attrs_and_visibility(trimmed);
        let can_satisfy_preamble = in_leading_preamble || hoists_mid_file_directives;

        if let Some(extensions) = strip_keyword_ws(body_no_attrs, KW_ENABLE) {
            if can_satisfy_preamble {
                for ext in extensions.split(EXTENSION_SEPARATOR).map(str::trim) {
                    if ext.is_empty() {
                        continue;
                    }
                    let mut matched_known = false;
                    for candidate in WgslExtension::ALL {
                        if ext == candidate.as_str() {
                            matched_known = true;
                            if has_cond {
                                result.conditionally_enabled.insert(candidate);
                            } else {
                                result.already_enabled.insert(candidate);
                            }
                        }
                    }
                    if !matched_known && !has_cond {
                        result.extra_unconditional_enables.insert(ext.to_owned());
                    }
                }
            }
            continue;
        }
        if let Some(features) = strip_keyword_ws(body_no_attrs, KW_REQUIRES) {
            if can_satisfy_preamble {
                for feat in features.split(EXTENSION_SEPARATOR).map(str::trim) {
                    if feat.is_empty() {
                        continue;
                    }
                    let mut matched_known = false;
                    for candidate in WgslLanguageExtension::ALL {
                        if feat == candidate.as_str() {
                            matched_known = true;
                            if has_cond {
                                result.conditionally_required.insert(candidate);
                            } else {
                                result.already_required.insert(candidate);
                            }
                        }
                    }
                    if !matched_known && !has_cond {
                        result.extra_unconditional_requires.insert(feat.to_owned());
                    }
                }
            }
            continue;
        }
        if strip_keyword_boundary(body_no_attrs, KW_IMPORT).is_some() {
            continue;
        }
        if strip_keyword_boundary(body_no_attrs, KW_DIAGNOSTIC).is_none() {
            in_leading_preamble = false;
        }
        // Do not auto-synthesize unconditional top-level `enable` / `requires` from items or
        // inner statements/fields/params gated behind WESL `@if` / `@elif` / `@else`.
        if !has_cond {
            let uncond_item = strip_wesl_condcomp_spans(trimmed);
            scan_segment_tokens(
                &uncond_item,
                &mut result.required_enable,
                &mut result.required_requires,
            );
            scan_pointer_language_extensions(&uncond_item, &mut result.required_requires);
            result.unconditional_body.push_str(&uncond_item);
            result.unconditional_body.push(STATEMENT_END);
            result.unconditional_body.push(LINE_END);
        }
    }

    result
}

/// Removes inner WESL `@if(...)` / `@elif(...)` / `@else`-annotated blocks, statements,
/// struct members, and function parameters from an otherwise unconditional module item.
fn strip_wesl_condcomp_spans(item: &str) -> String {
    let mut out = String::with_capacity(item.len());
    let mut idx = 0_usize;
    while let Some(tail) = item.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if ch == '@'
            && let Some(after_cond) = consume_wesl_condcomp_attr(tail)
        {
            let target_start = idx.saturating_add(after_cond);
            idx = skip_wesl_condcomp_subject(item, target_start);
            out.push(' ');
            continue;
        }
        out.push(ch);
        idx = idx.saturating_add(ch.len_utf8());
    }
    out
}

/// If `tail` starts with `@if(...)`, `@elif(...)`, or `@else` (not followed by an identifier
/// character), returns the byte length consumed by that attribute.
fn consume_wesl_condcomp_attr(tail: &str) -> Option<usize> {
    let after_at = tail.strip_prefix('@')?.trim_start();
    let ws_after_at = tail.len().saturating_sub(1).saturating_sub(after_at.len());
    let (ident, rest) = split_leading_identifier(after_at)?;
    let header_len = 1_usize
        .saturating_add(ws_after_at)
        .saturating_add(ident.len());
    match ident {
        "else" => Some(header_len),
        "if" | "elif" => {
            let trimmed_rest = rest.trim_start();
            let ws_before_paren = rest.len().saturating_sub(trimmed_rest.len());
            if !trimmed_rest.starts_with('(') {
                return None;
            }
            let open_after = header_len.saturating_add(ws_before_paren).saturating_add(1);
            let close = find_matching_delim(tail, open_after, '(', ')')?;
            Some(close.saturating_add(1))
        }
        _ => None,
    }
}

/// Skips any additional `@attr` decorations after `@if(...)`/`@elif(...)`/`@else` and then skips
/// the single annotated block `{ ... }`, statement `...;`, or `,`/`)`/`}`-delimited member/param.
fn skip_wesl_condcomp_subject(text: &str, mut pos: usize) -> usize {
    loop {
        while let Some(c) = text.get(pos..).and_then(|s| s.chars().next())
            && c.is_whitespace()
        {
            pos = pos.saturating_add(c.len_utf8());
        }
        let Some(after_at) = text.get(pos..).and_then(|s| s.strip_prefix('@')) else {
            break;
        };
        let trimmed = after_at.trim_start();
        let Some((_attr_id, after_id)) = split_leading_identifier(trimmed) else {
            break;
        };
        pos = text.len().saturating_sub(after_id.len());
        while let Some(c) = text.get(pos..).and_then(|s| s.chars().next())
            && c.is_whitespace()
        {
            pos = pos.saturating_add(c.len_utf8());
        }
        if text.get(pos..).is_some_and(|s| s.starts_with('(')) {
            let Some(close) = find_matching_delim(text, pos.saturating_add(1), '(', ')') else {
                return text.len();
            };
            pos = close.saturating_add(1);
        }
    }

    if text.get(pos..).is_some_and(|s| s.starts_with('{')) {
        return find_matching_delim(text, pos.saturating_add(1), '{', '}')
            .map_or(text.len(), |c| c.saturating_add(1));
    }

    let mut paren = 0_usize;
    let mut bracket = 0_usize;
    let mut angle = 0_usize;
    let mut brace = 0_usize;
    while let Some(tail) = text.get(pos..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if tail.starts_with("<<") || tail.starts_with(">>") {
            pos = pos.saturating_add(2);
            continue;
        }
        match ch {
            '(' => paren = paren.saturating_add(1),
            ')' if paren == 0 && brace == 0 && bracket == 0 => return pos,
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket = bracket.saturating_add(1),
            ']' => bracket = bracket.saturating_sub(1),
            '<' if paren == 0 => angle = angle.saturating_add(1),
            '>' if paren == 0 => angle = angle.saturating_sub(1),
            '{' => brace = brace.saturating_add(1),
            '}' if brace == 0 => return pos,
            '}' => {
                brace = brace.saturating_sub(1);
                if brace == 0 && paren == 0 && bracket == 0 && angle == 0 {
                    return pos.saturating_add(1);
                }
            }
            ';' | ',' if brace == 0 && paren == 0 && bracket == 0 && angle == 0 => {
                return pos.saturating_add(1);
            }
            _ => {}
        }
        pos = pos.saturating_add(ch.len_utf8());
    }
    pos
}

/// Scans comment-stripped WGSL `fn` signatures and bodies for `unrestricted_pointer_parameters`
/// (`ptr<storage|uniform|workgroup, ...>`) and `pointer_composite_access` (direct `p[...]` or `p.`
/// on a `p: ptr<...>` parameter without `(*p)`).
fn scan_pointer_language_extensions(clean: &str, required: &mut BTreeSet<WgslLanguageExtension>) {
    let bytes = clean.as_bytes();
    let mut cursor = 0_usize;

    while let Some(rel) = clean.get(cursor..).and_then(|tail| tail.find("fn")) {
        let fn_pos = cursor.saturating_add(rel);
        let after_fn = fn_pos.saturating_add(2);
        let before_ok = fn_pos == 0
            || bytes
                .get(fn_pos.saturating_sub(1))
                .is_some_and(|&b| !is_identifier_char(char::from(b)));
        let after_ok = bytes
            .get(after_fn)
            .is_some_and(|&b| char::from(b).is_whitespace());
        if !before_ok || !after_ok {
            cursor = after_fn;
            continue;
        }

        let Some(open_paren_rel) = clean.get(after_fn..).and_then(|t| t.find('(')) else {
            break;
        };
        let params_start = after_fn.saturating_add(open_paren_rel).saturating_add(1);
        let Some(params_end) = find_matching_delim(clean, params_start, '(', ')') else {
            cursor = params_start;
            continue;
        };
        let Some(params_str) = clean.get(params_start..params_end) else {
            cursor = params_end;
            continue;
        };

        let mut ptr_params: Vec<&str> = Vec::new();
        for param in split_top_level_commas(params_str) {
            if let Some((param_name, ptr_space)) = parse_ptr_param(param) {
                if UNRESTRICTED_PTR_SPACES.contains(&ptr_space) {
                    required.insert(WgslLanguageExtension::UnrestrictedPointerParameters);
                }
                ptr_params.push(param_name);
            }
        }

        if let Some(open_brace_rel) = clean
            .get(params_end.saturating_add(1)..)
            .and_then(|t| t.find('{'))
        {
            let body_start = params_end
                .saturating_add(1)
                .saturating_add(open_brace_rel)
                .saturating_add(1);
            if let Some(body_end) = find_matching_delim(clean, body_start, '{', '}')
                && let Some(body) = clean.get(body_start..body_end)
            {
                collect_local_ptr_bindings(body, &mut ptr_params);
                for ptr_name in ptr_params {
                    if uses_direct_pointer_composite_access(body, ptr_name) {
                        required.insert(WgslLanguageExtension::PointerCompositeAccess);
                        break;
                    }
                }
            }
        }

        cursor = params_end.saturating_add(1);
    }
}

/// Finds the matching closing delimiter starting just after the opening delimiter.
fn find_matching_delim(text: &str, start: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 1_usize;
    for (rel, ch) in text.get(start..)?.char_indices() {
        if ch == open {
            depth = depth.saturating_add(1);
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(start.saturating_add(rel));
            }
        }
    }
    None
}

/// Splits a parameter list on commas outside `<...>`, `(...)`, and `[...]`, ignoring `<<`/`>>`.
fn split_top_level_commas(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut angle = 0_usize;
    let mut paren = 0_usize;
    let mut bracket = 0_usize;
    let mut start = 0_usize;
    let mut idx = 0_usize;
    while let Some(tail) = text.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if tail.starts_with("<<") || (tail.starts_with(">>") && paren > 0) {
            idx = idx.saturating_add(2);
            continue;
        }
        match ch {
            '<' if paren == 0 => angle = angle.saturating_add(1),
            '>' if paren == 0 => angle = angle.saturating_sub(1),
            '(' => paren = paren.saturating_add(1),
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket = bracket.saturating_add(1),
            ']' => bracket = bracket.saturating_sub(1),
            ',' if angle == 0 && paren == 0 && bracket == 0 => {
                if let Some(part) = text.get(start..idx) {
                    parts.push(part);
                }
                start = idx.saturating_add(1);
            }
            _ => {}
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    if let Some(tail) = text.get(start..)
        && !tail.trim().is_empty()
    {
        parts.push(tail);
    }
    parts
}

/// Collects `let <name> [: ptr<...>] = &<expr>` pointer bindings inside a function body.
fn collect_local_ptr_bindings<'a>(body: &'a str, out: &mut Vec<&'a str>) {
    let bytes = body.as_bytes();
    let mut cursor = 0_usize;
    while let Some(rel) = body.get(cursor..).and_then(|t| t.find("let")) {
        let start = cursor.saturating_add(rel);
        let end = start.saturating_add(3);
        let before_ok = start == 0
            || bytes
                .get(start.saturating_sub(1))
                .is_some_and(|&b| !is_identifier_char(char::from(b)));
        let after_ok = bytes
            .get(end)
            .is_some_and(|&b| char::from(b).is_whitespace());
        if before_ok
            && after_ok
            && let Some(after_let) = body.get(end..).map(str::trim_start)
            && let Some((name, after_name)) = split_leading_identifier(after_let)
            && let Some((pre_eq, post_eq)) = after_name.split_once('=')
            && !pre_eq.contains(';')
        {
            let rhs = post_eq.trim_start();
            if rhs.starts_with('&') && !rhs.starts_with("&&") && !out.contains(&name) {
                out.push(name);
            }
        }
        cursor = end;
    }
}

/// Parses `[@attrs] name : ptr < address_space , ... >` and returns `(name, address_space)`.
fn parse_ptr_param(param: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = param.split_once(':')?;
    let name = lhs.trim().rsplit(char::is_whitespace).next()?.trim();
    if name.is_empty() {
        return None;
    }
    let after_ptr = rhs.trim_start().strip_prefix("ptr")?.trim_start();
    let after_open = after_ptr.strip_prefix('<')?.trim_start();
    let (space, _) = split_leading_identifier(after_open)?;
    Some((name, space))
}

/// Returns `true` if `body` accesses `ptr_name[...]` or `ptr_name.<field>` directly
/// without an explicit `*` dereference (`*ptr_name` or `(*ptr_name)`).
fn uses_direct_pointer_composite_access(body: &str, ptr_name: &str) -> bool {
    let bytes = body.as_bytes();
    let mut cursor = 0_usize;
    while let Some(rel) = body.get(cursor..).and_then(|t| t.find(ptr_name)) {
        let start = cursor.saturating_add(rel);
        let end = start.saturating_add(ptr_name.len());
        let before_ok = start == 0
            || bytes
                .get(start.saturating_sub(1))
                .is_some_and(|&b| !is_identifier_char(char::from(b)));
        let after_ok = bytes
            .get(end)
            .is_none_or(|&b| !is_identifier_char(char::from(b)));
        if before_ok && after_ok {
            let prev_non_ws = body
                .get(..start)
                .and_then(|head| head.trim_end().chars().next_back());
            if !matches!(prev_non_ws, Some('*' | '.')) {
                let mut tail = body.get(end..).unwrap_or("").trim_start();
                if prev_non_ws == Some('(')
                    && let Some(after_paren) = tail.strip_prefix(')')
                {
                    tail = after_paren.trim_start();
                }
                if tail.starts_with('[') || tail.starts_with('.') {
                    return true;
                }
            }
        }
        cursor = end;
    }
    false
}

/// Returns `true` if `source` already contains an uncommented `enable` directive listing `target`.
#[cfg(test)]
pub(crate) fn enables_extension(source: &str, target: WgslExtension) -> bool {
    scan_directives(source).already_enabled.contains(&target)
}

/// Returns `true` if `source` already contains an uncommented `enable` directive listing `f16`.
#[cfg(test)]
pub(crate) fn enables_f16(source: &str) -> bool {
    enables_extension(source, WgslExtension::F16)
}

/// Scans `source` (outside comments and `enable` directives) for tokens that oblige the
/// expanded module to emit `enable` directives.
#[cfg(test)]
pub(crate) fn scan_required_extensions(source: &str) -> BTreeSet<WgslExtension> {
    scan_directives(source).required_enable
}

/// Scans `source` (outside comments and `requires` directives) for tokens/patterns that
/// oblige the expanded module to emit `requires` language extension directives.
#[cfg(test)]
pub(crate) fn scan_required_language_extensions(source: &str) -> BTreeSet<WgslLanguageExtension> {
    scan_directives(source).required_requires
}

/// Returns `true` when the identifier at `start` is the argument of `@builtin(...)`.
fn is_inside_builtin_attr(segment: &str, start: usize) -> bool {
    let Some(before_paren) = segment
        .get(..start)
        .and_then(|s| s.trim_end().strip_suffix('('))
    else {
        return false;
    };
    let Some(before_kw) = before_paren.trim_end().strip_suffix("builtin") else {
        return false;
    };
    before_kw.trim_end().ends_with('@')
}

/// Scans a single non-comment code segment for `f16` identifiers, `h`-suffixed half-float
/// literals, subgroup built-ins, subgroup-matrix built-ins, and packed dot-product built-ins.
fn scan_segment_tokens(
    segment: &str,
    required_enable: &mut BTreeSet<WgslExtension>,
    required_requires: &mut BTreeSet<WgslLanguageExtension>,
) {
    let bytes = segment.as_bytes();
    let mut idx = 0_usize;

    while let Some(tail) = segment.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if is_identifier_start(ch) {
            let start = idx;
            idx = idx.saturating_add(ch.len_utf8());
            while let Some(next_ch) = segment.get(idx..).and_then(|s| s.chars().next())
                && is_identifier_char(next_ch)
            {
                idx = idx.saturating_add(next_ch.len_utf8());
            }
            if let Some(ident) = segment.get(start..idx) {
                let prev_non_ws = segment
                    .get(..start)
                    .and_then(|h| h.trim_end().chars().next_back());
                if prev_non_ws == Some('.') {
                    continue;
                }
                let next_non_ws = segment
                    .get(idx..)
                    .and_then(|t| t.trim_start().chars().next());
                let is_call = next_non_ws == Some('(');
                if F16_TYPES.binary_search(&ident).is_ok() {
                    required_enable.insert(WgslExtension::F16);
                } else if (is_call && SUBGROUP_BUILTINS.binary_search(&ident).is_ok())
                    || (SUBGROUP_BUILTIN_VALUES.binary_search(&ident).is_ok()
                        && is_inside_builtin_attr(segment, start))
                {
                    required_enable.insert(WgslExtension::Subgroups);
                } else if SUBGROUP_MATRIX_TYPES.binary_search(&ident).is_ok()
                    || (is_call && SUBGROUP_MATRIX_FUNCS.binary_search(&ident).is_ok())
                {
                    required_enable.insert(WgslExtension::SubgroupMatrix);
                } else if is_call && PACKED_DOT_BUILTINS.binary_search(&ident).is_ok() {
                    required_requires.insert(WgslLanguageExtension::Packed4x8IntegerDotProduct);
                }
            }
        } else if ch.is_ascii_digit()
            || (ch == '.'
                && bytes
                    .get(idx.saturating_add(1))
                    .is_some_and(u8::is_ascii_digit))
        {
            let (next_idx, is_f16_lit) = consume_numeric_literal(bytes, idx);
            if is_f16_lit {
                required_enable.insert(WgslExtension::F16);
            }
            idx = next_idx;
        } else {
            idx = idx.saturating_add(ch.len_utf8());
        }
    }
}

/// Consumes one WGSL numeric literal starting at `start` (either an ASCII digit or `.`
/// followed by an ASCII digit) and returns `(end_idx, is_f16_literal)`.
fn consume_numeric_literal(bytes: &[u8], start: usize) -> (usize, bool) {
    let mut idx = start;
    let is_hex = bytes.get(idx) == Some(&b'0')
        && matches!(bytes.get(idx.saturating_add(1)), Some(b'x' | b'X'));

    if is_hex {
        idx = idx.saturating_add(2);
        while let Some(&b) = bytes.get(idx)
            && b.is_ascii_hexdigit()
        {
            idx = idx.saturating_add(1);
        }
        if bytes.get(idx) == Some(&b'.') {
            idx = idx.saturating_add(1);
            while let Some(&b) = bytes.get(idx)
                && b.is_ascii_hexdigit()
            {
                idx = idx.saturating_add(1);
            }
        }
        let mut has_binary_exp = false;
        if matches!(bytes.get(idx), Some(b'p' | b'P')) {
            has_binary_exp = true;
            idx = idx.saturating_add(1);
            if matches!(bytes.get(idx), Some(b'+' | b'-')) {
                idx = idx.saturating_add(1);
            }
            while let Some(&b) = bytes.get(idx)
                && b.is_ascii_digit()
            {
                idx = idx.saturating_add(1);
            }
        }
        let suffix_start = idx;
        while let Some(&b) = bytes.get(idx)
            && is_identifier_char(char::from(b))
        {
            idx = idx.saturating_add(1);
        }
        let is_f16 = has_binary_exp
            && idx == suffix_start.saturating_add(1)
            && bytes.get(suffix_start) == Some(&(F16_LITERAL_SUFFIX as u8));
        return (idx, is_f16);
    }

    while let Some(&b) = bytes.get(idx)
        && b.is_ascii_digit()
    {
        idx = idx.saturating_add(1);
    }
    if bytes.get(idx) == Some(&b'.') {
        idx = idx.saturating_add(1);
        while let Some(&b) = bytes.get(idx)
            && b.is_ascii_digit()
        {
            idx = idx.saturating_add(1);
        }
    }
    if matches!(bytes.get(idx), Some(b'e' | b'E')) {
        idx = idx.saturating_add(1);
        if matches!(bytes.get(idx), Some(b'+' | b'-')) {
            idx = idx.saturating_add(1);
        }
        while let Some(&b) = bytes.get(idx)
            && b.is_ascii_digit()
        {
            idx = idx.saturating_add(1);
        }
    }
    let suffix_start = idx;
    while let Some(&b) = bytes.get(idx)
        && is_identifier_char(char::from(b))
    {
        idx = idx.saturating_add(1);
    }
    let is_f16 = idx == suffix_start.saturating_add(1)
        && bytes.get(suffix_start) == Some(&(F16_LITERAL_SUFFIX as u8));
    (idx, is_f16)
}
