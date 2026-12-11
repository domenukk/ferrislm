//! Actionable migration and Levenshtein `"did you mean"` diagnostic hints (`md-tmpl` parity).

pub(crate) use tmpl_core::suggest::closest_match;
pub(super) use tmpl_core::suggest::did_you_mean_csv;

use crate::param::ScalarType;

/// All directive keywords accepted after `//!`, used for typo suggestions.
const DIRECTIVE_KEYWORDS: &[&str] = &[
    "if", "elif", "else", "endif", "match", "case", "endmatch", "include", "assert", "panic",
];

/// Returns a leading-`; ` hint for unknown frontmatter sections (both `md-tmpl` migration hints
/// and Levenshtein typo suggestions like `parmas` -> `params`).
#[must_use]
pub(super) fn section_hint(section: &str, expected_csv: &str) -> String {
    match section {
        "allow_unused" | "allow-unused" => {
            "; hint: every declaration in a shader header must be referenced by the body; remove unused declarations instead of suppressing them"
                .to_owned()
        }
        "imports" => {
            "; hint: fragments in the shader directory and `FragmentLibrary` packs are discovered automatically — write `stem.Name` directly and splice bodies with `//!include \"stem\"`".to_owned()
        }
        "env" => {
            "; hint: declare compile-time inputs under `params:`, fixed constants under `consts:`, or pipeline specialization constants under `overrides:`".to_owned()
        }
        _ => did_you_mean_csv(section, expected_csv),
    }
}

/// Returns a leading-`; ` hint for `md-tmpl`/C value types or scalar typos in `params:`, `consts:`, or `overrides:`.
#[must_use]
pub(super) fn param_type_hint(token: &str) -> String {
    let head = token.split(['(', '<', ' ']).next().unwrap_or(token).trim();
    match head {
        "int" | "i64" | "isize" | "int32" | "i32_t" => {
            "; hint: use GPU 32-bit signed integer `i32` (or unsigned `u32`)".to_owned()
        }
        "uint" | "u64" | "usize" | "uint32" | "u32_t" => {
            "; hint: use GPU 32-bit unsigned integer `u32`".to_owned()
        }
        "float" | "double" | "f64" => "; hint: use GPU floating-point `f32` or `f16`".to_owned(),
        "half" => "; hint: use WGSL 16-bit floating-point `f16`".to_owned(),
        "boolean" => "; hint: use WGSL `bool`".to_owned(),
        "str" | "string" | "String" => {
            "; hint: shaders have no string type; use a symbolic `enum(VariantA, VariantB)` instead"
                .to_owned()
        }
        "list" | "array" | "struct" | "dict" | "map" => {
            "; hint: pass structured or variable-length data through shader uniform/storage buffers, or select fixed layouts with `types:` / `enum(...)`".to_owned()
        }
        "option" | "Option" => {
            "; hint: guard optional features with a `bool` flag (`WITH_X = bool := false`) or a symbolic `enum(None, ...)`".to_owned()
        }
        "tmpl" => {
            "; hint: compose reusable shader fragments with `//!include \"stem\" with K = V`"
                .to_owned()
        }
        _ => match closest_match(head, ScalarType::SPELLINGS.iter().copied()) {
            Some(best) => format!("; did you mean `{best}`?"),
            None => String::new(),
        },
    }
}

/// Returns a leading-`; ` hint for WGSL shorthand aliases (`vec4f`) or typos in `types:` domains.
#[must_use]
pub(super) fn domain_type_hint(token: &str) -> String {
    match token.trim() {
        "vec2f" => return "; did you mean `vec2<f32>`?".to_owned(),
        "vec3f" => return "; did you mean `vec3<f32>`?".to_owned(),
        "vec4f" => return "; did you mean `vec4<f32>`?".to_owned(),
        "vec2h" => return "; did you mean `vec2<f16>`?".to_owned(),
        "vec3h" => return "; did you mean `vec3<f16>`?".to_owned(),
        "vec4h" => return "; did you mean `vec4<f16>`?".to_owned(),
        "vec2i" => return "; did you mean `vec2<i32>`?".to_owned(),
        "vec3i" => return "; did you mean `vec3<i32>`?".to_owned(),
        "vec4i" => return "; did you mean `vec4<i32>`?".to_owned(),
        "vec2u" => return "; did you mean `vec2<u32>`?".to_owned(),
        "vec3u" => return "; did you mean `vec3<u32>`?".to_owned(),
        "vec4u" => return "; did you mean `vec4<u32>`?".to_owned(),
        "float" | "f64" | "double" => return "; hint: use WGSL `f32` or `f16`".to_owned(),
        "half" => return "; hint: use WGSL `f16`".to_owned(),
        _ => {}
    }
    let spellings = crate::param::WgslType::ALL.iter().map(|t| t.as_str());
    match closest_match(token, spellings) {
        Some(best) => format!("; did you mean `{best}`?"),
        None => String::new(),
    }
}

/// Returns a leading-`; ` hint for `md-tmpl` spellings, `//!case _`, or directive typos.
#[must_use]
pub(super) fn directive_hint(directive: &str) -> String {
    let trimmed = directive.trim();
    let keyword = trimmed
        .split(|c: char| c.is_ascii_whitespace() || c == '(')
        .next()
        .unwrap_or(trimmed);
    match keyword {
        "/if" | "fi" => "; hint: close conditionals with `//!endif`".to_owned(),
        "/match" => "; hint: close match blocks with `//!endmatch`".to_owned(),
        "elseif" | "elsif" => "; hint: write `//!elif <condition>`".to_owned(),
        "else" if trimmed.starts_with("else if") => "; hint: write `//!elif <condition>`".to_owned(),
        "case" | "match" if has_wildcard_case(trimmed) => {
            "; hint: write `//!else` for a catch-all match arm instead of `_`".to_owned()
        }
        "for" | "/for" | "endfor" => {
            "; hint: template loop unrolling is omitted; write a native shader `for` loop bounded by a `params:` or `consts:` constant".to_owned()
        }
        "let" | "set" | "const" => {
            "; hint: declare fixed compile-time constants under frontmatter `consts:` or write a shader `const`/`let`".to_owned()
        }
        "panic" if trimmed.starts_with("panic(") => {
            "; hint: write `//!panic \"message\"` without parentheses".to_owned()
        }
        "unused" | "unused:" => {
            "; hint: `//!unused:` was removed — every declared parameter must be referenced in the body; remove unused declarations from the frontmatter".to_owned()
        }
        "tmpl" | "/tmpl" | "macro" | "/macro" | "import" => {
            "; hint: place shared shader fragments in `.tmpl.wgsl`/`.tmpl.wesl` files and splice them with `//!include \"stem\"`".to_owned()
        }
        _ if trimmed.starts_with("{%") || trimmed.starts_with("> {%") => {
            "; hint: `wgsl-tmpl` uses `//!` line-comment directives (`//!if`, `//!elif`, `//!else`, `//!endif`, `//!match`, `//!include`, `//!panic`) instead of `{% ... %}`".to_owned()
        }
        _ => {
            if DIRECTIVE_KEYWORDS.contains(&keyword) {
                return String::new();
            }
            match closest_match(keyword, DIRECTIVE_KEYWORDS.iter().copied()) {
                Some(best) => format!("; did you mean `//!{best}`?"),
                None => String::new(),
            }
        }
    }
}

/// Checks whether a rejected `case ...` or `match X case ...` directive contains a `_` wildcard.
fn has_wildcard_case(directive: &str) -> bool {
    let clause = if let Some(rest) = directive.strip_prefix("case") {
        if !rest.starts_with(char::is_whitespace) {
            return false;
        }
        rest.trim_start()
    } else if let Some(after_match) = directive.strip_prefix("match") {
        if !after_match.starts_with(char::is_whitespace) {
            return false;
        }
        let Some((_param, after_param)) = after_match.trim_start().split_once(char::is_whitespace)
        else {
            return false;
        };
        let Some(after_case) = after_param.trim_start().strip_prefix("case") else {
            return false;
        };
        if !after_case.starts_with(char::is_whitespace) {
            return false;
        }
        after_case.trim_start()
    } else {
        return false;
    };
    let variants_part = clause.split("&&").next().unwrap_or(clause);
    variants_part.split('|').any(|v| v.trim() == "_")
}

/// Suggests the closest registered include stem when `target` is a near-miss typo.
#[must_use]
pub(super) fn include_hint(target: &str, available_csv: &str) -> String {
    let stem = crate::header::include_stem(target);
    did_you_mean_csv(stem, available_csv)
}

/// Returns a leading-`; ` hint for word-spelled boolean operators in conditions.
#[must_use]
pub(crate) fn condition_token_hint(token: &str) -> &'static str {
    match token {
        "and" => "; hint: use `&&` for logical AND",
        "or" => "; hint: use `||` for logical OR",
        "not" => "; hint: use `!` for logical NOT",
        _ => "",
    }
}
