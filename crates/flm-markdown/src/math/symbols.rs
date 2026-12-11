//! Mathematical symbol tables, Unicode mappings, and LaTeX lexical highlighter.
//!
//! Shared by both the recursive-descent [`super::parser`] (which builds [`super::MathNode`] ASTs)
//! and [`crate::reader::highlight_source_file`] (which highlights raw LaTeX source blocks),
//! ensuring a single source of truth for mathematical commands, symbols, and [`TokenKind`] classes.

use crate::ast::{HighlightSpan, HighlightedLine, TokenKind};

/// Resolved metadata for a LaTeX symbol command (e.g. `\alpha`, `\sum`, `\leq`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolInfo {
    /// Canonical Unicode glyph(s) for the symbol.
    pub unicode: &'static str,
    /// `true` for summation, product, and integral operators (`\sum`, `\prod`, `\int`, ...).
    pub is_large_operator: bool,
    /// `true` for binary operators and relational symbols (`\pm`, `\leq`, `\in`, `\rightarrow`, ...).
    pub is_binary_or_relation: bool,
    /// Semantic [`TokenKind`] used for syntax & formula colouring.
    pub token_kind: TokenKind,
}

/// Named mathematical functions rendered in upright Roman font (`\sin`, `\lim`, `\softmax`, ...).
pub const MATH_FUNCTIONS: &[&str] = &[
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sec", "csc", "cot",
    "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det", "gcd", "deg", "Pr", "hom",
    "softmax", "argmin", "argmax",
];

/// Binary operators and relational symbol commands.
pub const BINARY_OR_RELATION_SYMBOLS: &[&str] = &[
    "pm",
    "mp",
    "times",
    "div",
    "cdot",
    "ast",
    "star",
    "circ",
    "bullet",
    "approx",
    "neq",
    "ne",
    "leq",
    "le",
    "geq",
    "ge",
    "equiv",
    "sim",
    "simeq",
    "cong",
    "propto",
    "in",
    "notin",
    "subset",
    "subseteq",
    "supset",
    "supseteq",
    "cap",
    "cup",
    "vee",
    "wedge",
    "to",
    "rightarrow",
    "leftarrow",
    "Rightarrow",
    "Leftarrow",
    "leftrightarrow",
    "iff",
];

/// Large n-ary operators that take limits above/below in display mode.
pub const LARGE_OPERATORS: &[&str] = &["sum", "prod", "int", "iint", "iiint", "oint"];

/// Structural LaTeX keywords highlighted as [`TokenKind::Keyword`].
const STRUCTURAL_KEYWORDS: &[&str] = &[
    "frac",
    "dfrac",
    "tfrac",
    "sqrt",
    "left",
    "right",
    "begin",
    "end",
    "text",
    "textbf",
    "textit",
    "textrm",
    "texttt",
    "textsf",
    "mbox",
    "hbox",
    "operatorname",
    "mathrm",
    "mathbf",
    "mathit",
    "mathcal",
    "mathscr",
    "mathfrak",
    "mathbb",
    "mathsf",
    "mathtt",
    "boldsymbol",
    "bm",
    "hat",
    "bar",
    "vec",
    "dot",
    "ddot",
    "tilde",
    "quad",
    "qquad",
];

/// LaTeX command name to Unicode symbol mapping table.
pub const SYMBOLS: &[(&str, &str)] = &[
    // Greek Lowercase
    ("alpha", "α"),
    ("beta", "β"),
    ("gamma", "γ"),
    ("delta", "δ"),
    ("epsilon", "ε"),
    ("varepsilon", "ε"),
    ("zeta", "ζ"),
    ("eta", "η"),
    ("theta", "θ"),
    ("vartheta", "ϑ"),
    ("iota", "ι"),
    ("kappa", "κ"),
    ("lambda", "λ"),
    ("mu", "μ"),
    ("nu", "ν"),
    ("xi", "ξ"),
    ("pi", "π"),
    ("varpi", "ϖ"),
    ("rho", "ρ"),
    ("varrho", "ϱ"),
    ("sigma", "σ"),
    ("varsigma", "ς"),
    ("tau", "τ"),
    ("upsilon", "υ"),
    ("phi", "ϕ"),
    ("varphi", "φ"),
    ("chi", "χ"),
    ("psi", "ψ"),
    ("omega", "ω"),
    // Greek Uppercase
    ("Gamma", "Γ"),
    ("Delta", "Δ"),
    ("Theta", "Θ"),
    ("Lambda", "Λ"),
    ("Xi", "Ξ"),
    ("Pi", "Π"),
    ("Sigma", "Σ"),
    ("Upsilon", "Υ"),
    ("Phi", "Φ"),
    ("Psi", "Ψ"),
    ("Omega", "Ω"),
    // Operators & Relations
    ("pm", "±"),
    ("mp", "∓"),
    ("times", "×"),
    ("div", "÷"),
    ("cdot", "·"),
    ("ast", "∗"),
    ("star", "⋆"),
    ("circ", "∘"),
    ("bullet", "•"),
    ("approx", "≈"),
    ("neq", "≠"),
    ("ne", "≠"),
    ("leq", "≤"),
    ("le", "≤"),
    ("geq", "≥"),
    ("ge", "≥"),
    ("equiv", "≡"),
    ("sim", "∼"),
    ("simeq", "≃"),
    ("cong", "≅"),
    ("propto", "∝"),
    ("in", "∈"),
    ("notin", "∉"),
    ("subset", "⊂"),
    ("subseteq", "⊆"),
    ("supset", "⊃"),
    ("supseteq", "⊇"),
    ("cap", "∩"),
    ("cup", "∪"),
    ("vee", "∨"),
    ("wedge", "∧"),
    ("to", "→"),
    ("rightarrow", "→"),
    ("leftarrow", "←"),
    ("Rightarrow", "⇒"),
    ("Leftarrow", "⇐"),
    ("leftrightarrow", "↔"),
    ("iff", "⇔"),
    ("partial", "∂"),
    ("nabla", "∇"),
    ("infty", "∞"),
    ("forall", "∀"),
    ("exists", "∃"),
    ("neg", "¬"),
    ("emptyset", "∅"),
    ("varnothing", "∅"),
    ("hbar", "ℏ"),
    ("ell", "ℓ"),
    ("Re", "ℜ"),
    ("Im", "ℑ"),
    ("sum", "∑"),
    ("prod", "∏"),
    ("int", "∫"),
    ("iint", "∬"),
    ("iiint", "∭"),
    ("oint", "∮"),
    ("perp", "⊥"),
    ("parallel", "∥"),
    ("angle", "∠"),
    ("triangle", "△"),
];

/// Returns `true` if `cmd` is a known upright mathematical function (`\sin`, `\lim`, ...).
#[must_use]
pub fn is_math_function(cmd: &str) -> bool {
    MATH_FUNCTIONS.contains(&cmd)
}

/// Looks up a LaTeX symbol command in [`SYMBOLS`].
#[must_use]
pub fn lookup_symbol(name: &str) -> Option<SymbolInfo> {
    let &(_, unicode) = SYMBOLS.iter().find(|(k, _)| *k == name)?;
    let is_large_operator = LARGE_OPERATORS.contains(&name);
    let is_binary_or_relation = BINARY_OR_RELATION_SYMBOLS.contains(&name);
    let token_kind = if is_large_operator
        || is_binary_or_relation
        || matches!(
            name,
            "partial" | "nabla" | "neg" | "forall" | "exists" | "perp" | "parallel"
        ) {
        TokenKind::Operator
    } else if matches!(name, "infty" | "emptyset" | "varnothing" | "hbar" | "pi") {
        TokenKind::Constant
    } else {
        TokenKind::Variable
    };
    Some(SymbolInfo {
        unicode,
        is_large_operator,
        is_binary_or_relation,
        token_kind,
    })
}

/// Maps ASCII uppercase letters to Unicode double-struck blackboard bold (`\mathbb{R}` → `ℝ`).
#[must_use]
pub fn map_blackboard_bold(raw: &str) -> String {
    raw.chars()
        .map(|ch| match ch {
            'C' => 'ℂ',
            'E' => '𝔼',
            'H' => 'ℍ',
            'N' => 'ℕ',
            'P' => 'ℙ',
            'Q' => 'ℚ',
            'R' => 'ℝ',
            'Z' => 'ℤ',
            other => other,
        })
        .collect()
}

/// Maps single characters to Unicode superscript glyphs when possible for terminal rendering.
#[must_use]
pub const fn to_unicode_superscript(ch: char) -> Option<char> {
    match ch {
        '0' => Some('⁰'),
        '1' => Some('¹'),
        '2' => Some('²'),
        '3' => Some('³'),
        '4' => Some('⁴'),
        '5' => Some('⁵'),
        '6' => Some('⁶'),
        '7' => Some('⁷'),
        '8' => Some('⁸'),
        '9' => Some('⁹'),
        '+' => Some('⁺'),
        '-' | '−' => Some('⁻'),
        '=' => Some('⁼'),
        '(' => Some('⁽'),
        ')' => Some('⁾'),
        'n' => Some('ⁿ'),
        'i' => Some('ⁱ'),
        'T' => Some('ᵀ'),
        _ => None,
    }
}

/// Maps single characters to Unicode subscript glyphs when possible for terminal rendering.
#[must_use]
pub const fn to_unicode_subscript(ch: char) -> Option<char> {
    match ch {
        '0' => Some('₀'),
        '1' => Some('₁'),
        '2' => Some('₂'),
        '3' => Some('₃'),
        '4' => Some('₄'),
        '5' => Some('₅'),
        '6' => Some('₆'),
        '7' => Some('₇'),
        '8' => Some('₈'),
        '9' => Some('₉'),
        '+' => Some('₊'),
        '-' | '−' => Some('₋'),
        '=' => Some('₌'),
        '(' => Some('₍'),
        ')' => Some('₎'),
        'a' => Some('ₐ'),
        'e' => Some('ₑ'),
        'i' => Some('ᵢ'),
        'j' => Some('ⱼ'),
        'k' => Some('ₖ'),
        'm' => Some('ₘ'),
        'n' => Some('ₙ'),
        'o' => Some('ₒ'),
        'p' => Some('ₚ'),
        'r' => Some('ᵣ'),
        's' => Some('ₛ'),
        't' => Some('ₜ'),
        'u' => Some('ᵤ'),
        'v' => Some('ᵥ'),
        'x' => Some('ₓ'),
        _ => None,
    }
}

/// Highlights multi-line LaTeX source code into semantic [`HighlightedLine`] token spans.
///
/// Reuses the exact same symbol, function, and keyword tables as the [`super::MathNode`] parser.
#[must_use]
pub fn highlight_latex(code: &str) -> Vec<HighlightedLine> {
    code.strip_suffix('\n')
        .unwrap_or(code)
        .split('\n')
        .map(|raw_line| {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            highlight_latex_line(line)
        })
        .collect()
}

fn push_merged_span(spans: &mut Vec<HighlightSpan>, kind: TokenKind, text: &str) {
    if text.is_empty() {
        return;
    }
    match spans.last_mut() {
        Some(last) if last.kind == kind => last.text.push_str(text),
        _ => spans.push(HighlightSpan::new(kind, text.to_owned())),
    }
}

/// Highlights a single line of LaTeX source into [`HighlightSpan`] runs.
#[must_use]
pub fn highlight_latex_line(line: &str) -> HighlightedLine {
    if line.is_empty() {
        return HighlightedLine::default();
    }
    let mut spans = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while let Some(&b) = bytes.get(i) {
        if b == b'%' {
            push_merged_span(&mut spans, TokenKind::Comment, line.get(i..).unwrap_or(""));
            break;
        }
        if b == b'\\' {
            let start = i;
            i += 1;
            if bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
                let cmd_start = i;
                while bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
                    i += 1;
                }
                let cmd = line.get(cmd_start..i).unwrap_or("");
                let kind = if STRUCTURAL_KEYWORDS.contains(&cmd) {
                    TokenKind::Keyword
                } else if is_math_function(cmd) {
                    TokenKind::Function
                } else if let Some(sym) = lookup_symbol(cmd) {
                    sym.token_kind
                } else {
                    TokenKind::Keyword
                };
                push_merged_span(&mut spans, kind, line.get(start..i).unwrap_or(""));
            } else if i < bytes.len() {
                let ch_len = line
                    .get(i..)
                    .and_then(|s| s.chars().next())
                    .map_or(1, char::len_utf8);
                i += ch_len;
                push_merged_span(
                    &mut spans,
                    TokenKind::Escape,
                    line.get(start..i).unwrap_or(""),
                );
            } else {
                push_merged_span(&mut spans, TokenKind::Operator, "\\");
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while bytes
                .get(i)
                .is_some_and(|c| c.is_ascii_digit() || *c == b'.')
            {
                i += 1;
            }
            push_merged_span(
                &mut spans,
                TokenKind::Number,
                line.get(start..i).unwrap_or(""),
            );
            continue;
        }
        if b.is_ascii_alphabetic() {
            let start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
                i += 1;
            }
            push_merged_span(
                &mut spans,
                TokenKind::Variable,
                line.get(start..i).unwrap_or(""),
            );
            continue;
        }
        if matches!(
            b,
            b'+' | b'-' | b'=' | b'<' | b'>' | b'*' | b'/' | b'^' | b'_' | b'&'
        ) {
            let start = i;
            i += 1;
            push_merged_span(
                &mut spans,
                TokenKind::Operator,
                line.get(start..i).unwrap_or(""),
            );
            continue;
        }
        if matches!(
            b,
            b'{' | b'}' | b'(' | b')' | b'[' | b']' | b',' | b';' | b':' | b'|'
        ) {
            let start = i;
            i += 1;
            push_merged_span(
                &mut spans,
                TokenKind::Punctuation,
                line.get(start..i).unwrap_or(""),
            );
            continue;
        }
        let ch_len = line
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        push_merged_span(
            &mut spans,
            TokenKind::Plain,
            line.get(i..i + ch_len).unwrap_or(""),
        );
        i += ch_len;
    }

    HighlightedLine { spans }
}
