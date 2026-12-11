//! Identifier casing rules and WGSL reserved words.
//!
//! # Casing contract
//!
//! `wgsl-tmpl` derives identifier casing from the WGSL construct each declaration is
//! lowered to, and lowers both into `snake_case` struct fields when generating the
//! per-shader `Params` struct (exactly as `md-tmpl` derives its casing from the Rust
//! construct it generates):
//!
//! | Declaration | Lowered to (WGSL) | Lowered to (Rust) | Casing | Example |
//! | :---------- | :---------------- | :---------------- | :----- | :------ |
//! | `types:`    | `alias`           | `pub enum` + field | [`Case::Pascal`] | `alias Scalar = f16;` -> `params.scalar` |
//! | `params:`   | `const`           | field             | [`Case::ScreamingSnake`] | `const WORKGROUP_SIZE: u32 = 256u;` -> `params.workgroup_size` |

/// Identifier casing required of a declaration, derived from the WGSL construct it lowers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Case {
    /// `PascalCase`, required of `types:` entries because they lower to a WGSL `alias`.
    Pascal,
    /// `SCREAMING_SNAKE_CASE`, required of `params:` entries because they lower to a WGSL `const`.
    ScreamingSnake,
}

impl Case {
    /// Returns the human-readable name of the casing, for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pascal => "PascalCase",
            Self::ScreamingSnake => "SCREAMING_SNAKE_CASE",
        }
    }

    /// Returns the WGSL construct a declaration in this casing lowers to, for diagnostics.
    #[must_use]
    pub const fn lowers_to(self) -> &'static str {
        match self {
            Self::Pascal => "alias",
            Self::ScreamingSnake => "const",
        }
    }

    /// Returns `true` if `ident` is a non-empty identifier in this casing.
    #[must_use]
    pub fn matches(self, ident: &str) -> bool {
        match self {
            Self::Pascal => is_pascal_case(ident),
            Self::ScreamingSnake => is_screaming_snake_case(ident),
        }
    }

    /// Rewrites `ident` as `snake_case`, the casing Rust wants for a struct field.
    ///
    /// This is the one place that decides what a declaration is called on the Rust side,
    /// so the field the generated `Params` struct exposes and the string the generated
    /// binding passes to [`crate::Template`] cannot drift apart.
    ///
    /// [`Case::Pascal`] splits before each interior uppercase letter (`TokenId` ->
    /// `token_id`); [`Case::ScreamingSnake`] is already split and only lowercases
    /// (`WORKGROUP_SIZE` -> `workgroup_size`).
    #[must_use]
    pub fn to_snake_case(self, ident: &str) -> String {
        match self {
            Self::ScreamingSnake => ident.to_ascii_lowercase(),
            Self::Pascal => {
                let mut out = String::with_capacity(ident.len() + (ident.len() >> 1));
                for (index, ch) in ident.char_indices() {
                    if index > 0 && ch.is_ascii_uppercase() {
                        out.push(UNDERSCORE);
                    }
                    out.push(ch.to_ascii_lowercase());
                }
                out
            }
        }
    }

    /// Rewrites `ident` as `SCREAMING_SNAKE_CASE`, keeping acronym runs together
    /// (`BlendMode` -> `BLEND_MODE`, `LinearRGB` -> `LINEAR_RGB`, `SRGBTransfer` -> `SRGB_TRANSFER`).
    #[must_use]
    pub fn to_screaming_snake_case(self, ident: &str) -> String {
        match self {
            Self::ScreamingSnake => ident.to_owned(),
            Self::Pascal => tmpl_core::ident::to_screaming_snake_case(ident),
        }
    }
}

/// Returns `true` for a non-empty `PascalCase` identifier such as `Scalar`, `TokenId`, or `T`.
///
/// Requires a leading uppercase ASCII letter and only alphanumerics. A multi-character
/// name that is entirely uppercase is rejected, so `SCALAR` is read as the
/// `SCREAMING_SNAKE_CASE` it looks like rather than as a one-word `PascalCase` name.
#[must_use]
pub fn is_pascal_case(ident: &str) -> bool {
    tmpl_core::ident::is_pascal_case(ident)
        && (ident.chars().count() <= 1 || ident.chars().any(|c| c.is_ascii_lowercase()))
}

/// Returns `true` for a non-empty `SCREAMING_SNAKE_CASE` identifier such as `WORKGROUP_SIZE`.
///
/// Requires a leading uppercase ASCII letter and only uppercase letters, digits, and
/// underscores, with no doubled or trailing underscore.
#[must_use]
pub fn is_screaming_snake_case(ident: &str) -> bool {
    tmpl_core::ident::is_screaming_snake_case(ident)
}

/// Underscore, the only non-alphanumeric character allowed in an identifier.
const UNDERSCORE: char = '_';

/// Returns `true` if `c` may begin a WGSL identifier (ASCII/Unicode letter or `_`, excluding WGSL blankspace).
#[must_use]
pub fn is_identifier_start(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic() || c == UNDERSCORE
    } else {
        c.is_alphabetic() && !crate::comment::is_wgsl_blankspace(c)
    }
}

/// Returns `true` if `c` may continue a WGSL identifier (ASCII/Unicode alphanumeric or `_`, excluding WGSL blankspace).
#[must_use]
pub fn is_identifier_char(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == UNDERSCORE
    } else {
        c.is_alphanumeric() && !crate::comment::is_wgsl_blankspace(c)
    }
}

/// MSRV 1.88-compatible UTF-8 floor char-boundary helper (`<= index`).
#[must_use]
pub(crate) const fn floor_char_boundary_188(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Formats an unsigned `usize` integer literal with `_` thousands separators when `>= 10_000`
/// so generated Rust modules satisfy `clippy::unreadable_literal` without lint suppressions.
#[must_use]
pub(crate) fn format_usize_literal(val: usize) -> String {
    format_u64_decimal_grouped(val as u64)
}

/// Formats a `u32` integer literal with `_` thousands separators when `>= 10_000`.
#[must_use]
pub(crate) fn format_u32_literal(val: u32) -> String {
    format_u64_decimal_grouped(u64::from(val))
}

/// Formats a 64-bit unsigned integer into `0xXXXX_XXXX_XXXX_XXXX_u64` for `clippy::unreadable_literal`.
#[must_use]
pub(crate) fn format_u64_hex_literal(val: u64) -> String {
    let g3 = (val >> 48) & 0xFFFF;
    let g2 = (val >> 32) & 0xFFFF;
    let g1 = (val >> 16) & 0xFFFF;
    let g0 = val & 0xFFFF;
    format!("0x{g3:04x}_{g2:04x}_{g1:04x}_{g0:04x}_u64")
}

fn format_u64_decimal_grouped(val: u64) -> String {
    if val < 10_000 {
        return val.to_string();
    }
    let raw = val.to_string();
    let bytes = raw.as_bytes();
    let rem = bytes.len() % 3;
    let head_len = if rem == 0 { 3 } else { rem };
    let mut out = String::with_capacity(raw.len().saturating_add(7));
    if let Some((head, tail)) = raw.split_at_checked(head_len) {
        out.push_str(head);
        for chunk in tail.as_bytes().chunks(3) {
            out.push('_');
            for &b in chunk {
                out.push(char::from(b));
            }
        }
        out
    } else {
        raw
    }
}

/// Returns `true` if `token` is a non-empty WGSL identifier.
#[must_use]
pub fn is_identifier(token: &str) -> bool {
    let mut chars = token.chars();
    chars.next().is_some_and(is_identifier_start) && chars.all(is_identifier_char)
}

/// Splits the identifier at the head of `text` from whatever follows it.
///
/// Returns `None` if `text` does not begin with an identifier.
#[must_use]
pub fn split_leading_identifier(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with(is_identifier_start) {
        return None;
    }
    let end = text
        .find(|c: char| !is_identifier_char(c))
        .unwrap_or(text.len());
    Some(text.split_at(end))
}

/// Names that may not be used for a `types:` or `params:` declaration.
///
/// Covers the WGSL predeclared scalar and vector type names, the WGSL keywords a
/// synthesized `alias` / `const` declaration would collide with, and the frontmatter's own
/// type-annotation vocabulary. Stored lowercase and matched case-insensitively: WGSL is
/// case-sensitive, so `alias Array = f32;` would compile, but a declaration one keystroke
/// from a keyword is a trap rather than a feature.
const RESERVED_NAMES: &[&str] = &[
    "alias",
    "array",
    "as",
    "atomic",
    "bf16",
    "bfloat",
    "bool",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "enum",
    "f16",
    "f32",
    "false",
    "fn",
    "for",
    "i32",
    "if",
    "import",
    "let",
    "loop",
    "mat2x2",
    "mat2x2f",
    "mat2x2h",
    "mat2x3",
    "mat2x3f",
    "mat2x3h",
    "mat2x4",
    "mat2x4f",
    "mat2x4h",
    "mat3x2",
    "mat3x2f",
    "mat3x2h",
    "mat3x3",
    "mat3x3f",
    "mat3x3h",
    "mat3x4",
    "mat3x4f",
    "mat3x4h",
    "mat4x2",
    "mat4x2f",
    "mat4x2h",
    "mat4x3",
    "mat4x3f",
    "mat4x3h",
    "mat4x4",
    "mat4x4f",
    "mat4x4h",
    "meta",
    "null",
    "override",
    "package",
    "private",
    "ptr",
    "public",
    "requires",
    "return",
    "sampler",
    "sampler_comparison",
    "self",
    "struct",
    "super",
    "switch",
    "texture",
    "true",
    "u32",
    "var",
    "vec2",
    "vec2f",
    "vec2h",
    "vec2i",
    "vec2u",
    "vec3",
    "vec3f",
    "vec3h",
    "vec3i",
    "vec3u",
    "vec4",
    "vec4f",
    "vec4h",
    "vec4i",
    "vec4u",
    "while",
];

/// Returns `true` if `ident` is, ignoring case, a WGSL keyword or predeclared type.
#[must_use]
pub fn is_reserved(ident: &str) -> bool {
    matches!(
        RESERVED_NAMES.binary_search_by(|&keyword| {
            keyword
                .bytes()
                .cmp(ident.bytes().map(|byte| byte.to_ascii_lowercase()))
        }),
        Ok(_matched_idx)
    )
}

#[cfg(test)]
mod tests {
    use super::{
        Case, RESERVED_NAMES, is_pascal_case, is_reserved, is_screaming_snake_case,
        split_leading_identifier,
    };

    #[test]
    fn reserved_names_are_sorted_for_binary_search() {
        let mut sorted = RESERVED_NAMES.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, RESERVED_NAMES, "RESERVED_NAMES must stay sorted");
    }

    #[test]
    fn pascal_case_accepts_type_names_and_rejects_const_names() {
        assert!(is_pascal_case("Scalar"));
        assert!(is_pascal_case("TokenId"));
        assert!(is_pascal_case("T"));
        assert!(!is_pascal_case("SCALAR"));
        assert!(!is_pascal_case("scalar"));
        assert!(!is_pascal_case("Scalar_Type"));
        assert!(!is_pascal_case(""));
    }

    #[test]
    fn screaming_snake_accepts_const_names_and_rejects_type_names() {
        assert!(is_screaming_snake_case("WORKGROUP_SIZE"));
        assert!(is_screaming_snake_case("TOP_K"));
        assert!(is_screaming_snake_case("Q4_BITS"));
        assert!(!is_screaming_snake_case("Scalar"));
        assert!(!is_screaming_snake_case("workgroup_size"));
        assert!(!is_screaming_snake_case("WORKGROUP__SIZE"));
        assert!(!is_screaming_snake_case("WORKGROUP_"));
        assert!(!is_screaming_snake_case(""));
    }

    #[test]
    fn reserved_words_cover_wgsl_types_and_keywords() {
        assert!(is_reserved("f32"));
        assert!(is_reserved("array"));
        assert!(is_reserved("override"));
        assert!(is_reserved("Array"), "the check must ignore case");
        assert!(is_reserved("F32"), "the check must ignore case");
        assert!(!is_reserved("Scalar"));
        assert!(!is_reserved("WORKGROUP_SIZE"));
    }

    #[test]
    fn case_reports_the_wgsl_construct_it_lowers_to() {
        assert_eq!(Case::Pascal.lowers_to(), "alias");
        assert_eq!(Case::ScreamingSnake.lowers_to(), "const");
        assert!(Case::Pascal.matches("Scalar"));
        assert!(Case::ScreamingSnake.matches("WORKGROUP_SIZE"));
    }

    #[test]
    fn splits_the_leading_identifier_from_its_tail() {
        assert_eq!(
            split_leading_identifier("WORKGROUP_SIZE: u32"),
            Some(("WORKGROUP_SIZE", ": u32"))
        );
        assert_eq!(split_leading_identifier("x"), Some(("x", "")));
        assert_eq!(split_leading_identifier("1x"), None);
        assert_eq!(split_leading_identifier(""), None);
    }

    #[test]
    fn to_snake_case_lowers_both_declaration_casings_to_rust_field_names() {
        assert_eq!(Case::Pascal.to_snake_case("Scalar"), "scalar");
        assert_eq!(Case::Pascal.to_snake_case("TokenId"), "token_id");
        assert_eq!(Case::Pascal.to_snake_case("AccType"), "acc_type");
        assert_eq!(Case::Pascal.to_snake_case("T"), "t");
        assert_eq!(
            Case::ScreamingSnake.to_snake_case("WORKGROUP_SIZE"),
            "workgroup_size"
        );
        assert_eq!(Case::ScreamingSnake.to_snake_case("TOP_K"), "top_k");
        assert_eq!(Case::ScreamingSnake.to_snake_case("Q4_BITS"), "q4_bits");
    }
}
