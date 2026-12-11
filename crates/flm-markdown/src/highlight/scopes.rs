//! Scope-stack → [`TokenKind`] classification.
//!
//! syntect emits TextMate/Sublime scope stacks such as
//! `source.rust meta.function.rust entity.name.function.rust`. Three ordered prefix tables map
//! them onto the renderer-facing [`TokenKind`]:
//!
//! 1. [`INNERMOST_OVERRIDES`] are checked against the innermost scope alone and win over
//!    everything: `constant.character.escape` inside a string maps to [`TokenKind::Escape`] so
//!    `\n` stands out from the surrounding literal, and a YAML key (`entity.name.tag` nested in
//!    the grammar's `string.unquoted` scope) is a [`TokenKind::Tag`], not a string.
//! 2. [`ENCLOSING_PREFIXES`] name scope families that colour everything nested inside them —
//!    the `//` punctuation of a comment is still comment-coloured and the quotes of a string are
//!    string-coloured. The whole stack is searched innermost-first for these.
//! 3. [`INNERMOST_PREFIXES`] classify the innermost matching scope; entries are ordered most
//!    specific first so `keyword.operator` wins over `keyword`.
//!
//! The bundled Sublime grammars scope declaration keywords and primitive types identically (both
//! are bare `storage.type`), so a token classified as [`TokenKind::Type`] whose text is one of
//! the [`DECLARATION_KEYWORDS`] is reported as a [`TokenKind::Keyword`] instead.

use std::sync::LazyLock;

use syntect::parsing::Scope;

use crate::ast::TokenKind;

/// Checked against the innermost scope only, before the enclosing families.
pub(crate) const INNERMOST_OVERRIDES: &[(&str, TokenKind)] = &[
    ("constant.character.escape", TokenKind::Escape),
    ("entity.name.tag", TokenKind::Tag),
];

/// Scope families whose colour applies to every nested scope. Searched innermost-first.
pub(crate) const ENCLOSING_PREFIXES: &[(&str, TokenKind)] = &[
    ("comment", TokenKind::Comment),
    ("string.regexp", TokenKind::Regex),
    ("string", TokenKind::String),
];

/// Innermost-scope classification, most specific prefix first.
pub(crate) const INNERMOST_PREFIXES: &[(&str, TokenKind)] = &[
    ("constant.numeric", TokenKind::Number),
    ("constant.language", TokenKind::Constant),
    ("constant", TokenKind::Constant),
    ("keyword.operator", TokenKind::Operator),
    ("keyword", TokenKind::Keyword),
    ("storage.modifier", TokenKind::Keyword),
    // Sublime grammars scope declaration keywords (`fn`, `def`, `class`, `struct`, `template`)
    // as `storage.type.<construct>`; the bare `storage.type` (primitive types) is a type.
    ("storage.type.function", TokenKind::Keyword),
    ("storage.type.class", TokenKind::Keyword),
    ("storage.type.struct", TokenKind::Keyword),
    ("storage.type.enum", TokenKind::Keyword),
    ("storage.type.trait", TokenKind::Keyword),
    ("storage.type.impl", TokenKind::Keyword),
    ("storage.type.module", TokenKind::Keyword),
    ("storage.type.type", TokenKind::Keyword),
    ("storage.type.union", TokenKind::Keyword),
    ("storage.type.interface", TokenKind::Keyword),
    ("storage.type.namespace", TokenKind::Keyword),
    ("storage.type.extern", TokenKind::Keyword),
    ("storage.type.macro", TokenKind::Keyword),
    ("storage.type.variable", TokenKind::Keyword),
    ("storage.type.constant", TokenKind::Keyword),
    ("storage.type.static", TokenKind::Keyword),
    ("storage.type.template", TokenKind::Keyword),
    // Python's `f`/`b`/`r` string prefixes and Rust's `42u32` literal suffixes.
    ("storage.type.string", TokenKind::String),
    ("storage.type.numeric", TokenKind::Number),
    ("storage.type", TokenKind::Type),
    ("storage", TokenKind::Keyword),
    ("entity.name.type", TokenKind::Type),
    ("entity.name.class", TokenKind::Type),
    ("entity.name.struct", TokenKind::Type),
    ("entity.name.enum", TokenKind::Type),
    ("entity.name.trait", TokenKind::Type),
    ("entity.name.interface", TokenKind::Type),
    ("entity.name.union", TokenKind::Type),
    ("entity.name.impl", TokenKind::Type),
    ("entity.other.inherited-class", TokenKind::Type),
    ("support.type", TokenKind::Type),
    ("support.class", TokenKind::Type),
    ("entity.name.function", TokenKind::Function),
    ("entity.name.macro", TokenKind::Function),
    ("support.function", TokenKind::Function),
    ("support.macro", TokenKind::Function),
    ("variable.function", TokenKind::Function),
    ("entity.other.attribute-name", TokenKind::Attribute),
    ("variable.annotation", TokenKind::Attribute),
    ("meta.attribute", TokenKind::Attribute),
    ("meta.annotation", TokenKind::Attribute),
    ("meta.decorator", TokenKind::Attribute),
    ("variable.other.member", TokenKind::Property),
    ("variable.other.property", TokenKind::Property),
    ("support.type.property-name", TokenKind::Property),
    ("meta.mapping.key", TokenKind::Property),
    ("meta.property", TokenKind::Property),
    ("entity.name.label", TokenKind::Property),
    ("variable.parameter", TokenKind::Variable),
    ("variable.language", TokenKind::Keyword),
    ("variable", TokenKind::Variable),
    ("punctuation", TokenKind::Punctuation),
    ("markup", TokenKind::Markup),
    ("invalid", TokenKind::Error),
];

/// Declaration keywords the bundled Sublime grammars scope as bare `storage.type` — the same
/// scope they use for primitive types (Rust `let`/`const`/`static` vs `str`/`i32`, JavaScript
/// `var`/`let`/`const`/`async`, Go `func`/`var`/`type`/`struct`, C/C++/Java
/// `typedef`/`struct`/`class`/`auto`/`typename`). Verified against syntect 5.3's default set.
pub(crate) const DECLARATION_KEYWORDS: &[&str] = &[
    "let",
    "const",
    "static",
    "var",
    "val",
    "type",
    "typedef",
    "fn",
    "func",
    "function",
    "def",
    "class",
    "struct",
    "enum",
    "union",
    "interface",
    "trait",
    "impl",
    "namespace",
    "module",
    "async",
    "auto",
    "typename",
    "template",
];

/// A compiled prefix table entry.
#[derive(Debug, Clone, Copy)]
struct CompiledPrefix {
    scope: Scope,
    kind: TokenKind,
    is_storage_type: bool,
}

/// The prefix tables compiled to syntect [`Scope`] atoms, plus any entries that failed to
/// compile (reported by the highlighter as [`crate::MarkdownError::ScopeTable`]).
#[derive(Debug)]
pub(crate) struct ScopeTable {
    overrides: Vec<CompiledPrefix>,
    enclosing: Vec<CompiledPrefix>,
    innermost: Vec<CompiledPrefix>,
    /// Table entries syntect rejected, with the rejection reason.
    pub(crate) invalid: Vec<(&'static str, String)>,
}

impl ScopeTable {
    fn compile(
        entries: &[(&'static str, TokenKind)],
        invalid: &mut Vec<(&'static str, String)>,
    ) -> Vec<CompiledPrefix> {
        let mut compiled = Vec::with_capacity(entries.len());
        for &(prefix, kind) in entries {
            match Scope::new(prefix) {
                Ok(scope) => compiled.push(CompiledPrefix {
                    scope,
                    kind,
                    is_storage_type: prefix == "storage.type",
                }),
                Err(err) => invalid.push((prefix, err.to_string())),
            }
        }
        compiled
    }

    fn build() -> Self {
        let mut invalid = Vec::new();
        let overrides = Self::compile(INNERMOST_OVERRIDES, &mut invalid);
        let enclosing = Self::compile(ENCLOSING_PREFIXES, &mut invalid);
        let innermost = Self::compile(INNERMOST_PREFIXES, &mut invalid);
        Self {
            overrides,
            enclosing,
            innermost,
            invalid,
        }
    }

    /// Classifies the token `text` carrying the scope `stack` (outermost first, as syntect
    /// stores it).
    pub(crate) fn classify(&self, stack: &[Scope], text: &str) -> TokenKind {
        let Some(innermost) = stack.last() else {
            return TokenKind::Plain;
        };
        if let Some(entry) = Self::first_match(&self.overrides, *innermost) {
            return entry.kind;
        }
        for scope in stack.iter().rev() {
            if let Some(entry) = Self::first_match(&self.enclosing, *scope) {
                return entry.kind;
            }
        }
        for scope in stack.iter().rev() {
            if let Some(entry) = Self::first_match(&self.innermost, *scope) {
                if entry.is_storage_type && DECLARATION_KEYWORDS.contains(&text.trim()) {
                    return TokenKind::Keyword;
                }
                return entry.kind;
            }
        }
        TokenKind::Plain
    }

    fn first_match(entries: &[CompiledPrefix], scope: Scope) -> Option<CompiledPrefix> {
        entries
            .iter()
            .find(|entry| entry.scope.is_prefix_of(scope))
            .copied()
    }
}

static SCOPE_TABLE: LazyLock<ScopeTable> = LazyLock::new(ScopeTable::build);

/// The process-wide compiled scope table.
pub(crate) fn scope_table() -> &'static ScopeTable {
    &SCOPE_TABLE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack(scopes: &[&str]) -> Vec<Scope> {
        scopes
            .iter()
            .map(|s| Scope::new(s).expect("valid test scope"))
            .collect()
    }

    fn kind(scopes: &[&str], text: &str) -> TokenKind {
        scope_table().classify(&stack(scopes), text)
    }

    #[test]
    fn every_table_entry_compiles() {
        let table = scope_table();
        assert!(
            table.invalid.is_empty(),
            "invalid scope prefixes: {:?}",
            table.invalid
        );
        assert_eq!(table.overrides.len(), INNERMOST_OVERRIDES.len());
        assert_eq!(table.enclosing.len(), ENCLOSING_PREFIXES.len());
        assert_eq!(table.innermost.len(), INNERMOST_PREFIXES.len());
    }

    #[test]
    fn comment_punctuation_is_comment() {
        assert_eq!(
            kind(
                &[
                    "source.rust",
                    "comment.line.double-slash.rust",
                    "punctuation.definition.comment.rust",
                ],
                "//"
            ),
            TokenKind::Comment
        );
    }

    #[test]
    fn string_quotes_are_string_but_escapes_stand_out() {
        assert_eq!(
            kind(
                &[
                    "source.python",
                    "string.quoted.double.python",
                    "punctuation.definition.string.begin.python",
                ],
                "\""
            ),
            TokenKind::String
        );
        assert_eq!(
            kind(
                &[
                    "source.python",
                    "string.quoted.double.python",
                    "constant.character.escape.python",
                ],
                "\\n"
            ),
            TokenKind::Escape
        );
        assert_eq!(
            kind(
                &[
                    "source.js",
                    "string.regexp.js",
                    "keyword.operator.quantifier.regexp",
                ],
                "+"
            ),
            TokenKind::Regex
        );
    }

    #[test]
    fn yaml_keys_are_tags_despite_the_string_scope() {
        assert_eq!(
            kind(
                &[
                    "source.yaml",
                    "string.unquoted.plain.out.yaml",
                    "entity.name.tag.yaml",
                ],
                "key"
            ),
            TokenKind::Tag
        );
        assert_eq!(
            kind(&["source.yaml", "string.unquoted.plain.out.yaml"], "value"),
            TokenKind::String
        );
    }

    #[test]
    fn declaration_keywords_are_split_from_primitive_types() {
        let rust_storage = ["source.rust", "meta.block.rust", "storage.type.rust"];
        assert_eq!(kind(&rust_storage, "let"), TokenKind::Keyword);
        assert_eq!(kind(&rust_storage, "const"), TokenKind::Keyword);
        assert_eq!(kind(&rust_storage, "str"), TokenKind::Type);
        assert_eq!(kind(&rust_storage, "Self"), TokenKind::Type);
        assert_eq!(
            kind(&["source.js", "storage.type.js"], "var"),
            TokenKind::Keyword
        );
        assert_eq!(
            kind(&["source.go", "storage.type.go"], "func"),
            TokenKind::Keyword
        );
        assert_eq!(
            kind(&["source.go", "storage.type.go"], "int"),
            TokenKind::Type
        );
        // The text only matters for the ambiguous scope.
        assert_eq!(
            kind(&["source.rust", "support.type.rust"], "let"),
            TokenKind::Type
        );
    }

    #[test]
    fn specific_prefixes_win_over_general_ones() {
        assert_eq!(
            kind(&["source.rust", "keyword.operator.assignment.rust"], "="),
            TokenKind::Operator
        );
        assert_eq!(
            kind(&["source.rust", "keyword.control.rust"], "if"),
            TokenKind::Keyword
        );
        assert_eq!(
            kind(&["source.rust", "storage.type.function.rust"], "fn"),
            TokenKind::Keyword
        );
        assert_eq!(
            kind(&["source.rust", "storage.type.numeric.rust"], "u32"),
            TokenKind::Number
        );
        assert_eq!(
            kind(&["source.python", "storage.type.string.python"], "f"),
            TokenKind::String
        );
        assert_eq!(
            kind(
                &["source.rust", "constant.numeric.integer.decimal.rust"],
                "42"
            ),
            TokenKind::Number
        );
        assert_eq!(
            kind(
                &[
                    "source.rust",
                    "meta.annotation.rust",
                    "variable.annotation.rust",
                ],
                "derive"
            ),
            TokenKind::Attribute
        );
        assert_eq!(
            kind(&["source.rust", "meta.block.rust"], " x "),
            TokenKind::Plain
        );
        assert_eq!(scope_table().classify(&[], "x"), TokenKind::Plain);
    }
}
