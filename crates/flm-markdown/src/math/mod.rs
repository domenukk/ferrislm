//! Unified LaTeX mathematical AST parser, semantic [`TokenKind`] highlighter, and terminal renderer.
//!
//! Shares [`TokenKind`] and [`TokenPalette`] with the code syntax highlighter (`crate::highlight`)
//! and terminal renderer (`crate::ansi`), so mathematical variables, functions, numbers, constants,
//! and operators are classified once in Rust and styled consistently across CLI, TUI, Web, and
//! Flutter.

pub mod enrich;
#[cfg(test)]
mod enrich_tests;
pub mod parser;
pub mod symbols;

pub use enrich::{
    EnrichedDocument, EnrichedInline, InlineMathSegment, expand_inline_math_nodes,
    parse_markdown_enriched, parse_markdown_streaming_enriched,
    serialize_markdown_streaming_enriched, split_inline_math, with_streaming_markdown_view,
};
pub use parser::parse_latex;
use serde::{Deserialize, Serialize};
pub use symbols::{
    BINARY_OR_RELATION_SYMBOLS, LARGE_OPERATORS, MATH_FUNCTIONS, SYMBOLS, SymbolInfo,
    highlight_latex, highlight_latex_line, is_math_function, lookup_symbol, map_blackboard_bold,
    to_unicode_subscript, to_unicode_superscript,
};

use crate::{
    ansi::{TokenPalette, sanitize_terminal_line},
    ast::{HighlightSpan, TokenKind},
};

/// Maximum structural nesting depth parsed or rendered in LaTeX mathematical ASTs.
pub const MAX_MATH_NESTING_DEPTH: usize = 64;

/// Abstract syntax tree node of a parsed LaTeX mathematical expression.
///
/// Leaf nodes carry a semantic [`TokenKind`] so both Flutter (`FlmTokenKind`) and the terminal
/// (`TokenPalette`) color mathematical formulas using the same token palette as source code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum MathNode {
    /// Sequence of adjacent mathematical nodes rendered horizontally.
    Row {
        /// Ordered child nodes.
        children: Vec<Self>,
    },
    /// Plain text, variable, number, or operator run.
    Text {
        /// Display text.
        text: String,
        /// Whether to render in math italic (`true` for variables).
        is_italic: bool,
        /// Whether to render in boldface (`\mathbf`, `\bm`).
        is_bold: bool,
        /// Whether to render in monospace (`\mathtt`, `\texttt`).
        is_monospace: bool,
        /// Semantic token classification (`Variable`, `Number`, `Operator`, ...).
        token_kind: TokenKind,
    },
    /// Named mathematical symbol (`\alpha`, `\sum`, `\leq`, `\infty`).
    Symbol {
        /// Original LaTeX command name without backslash.
        latex: String,
        /// Resolved Unicode glyph.
        unicode: String,
        /// `true` for large operators (`\sum`, `\prod`, `\int`).
        is_large_operator: bool,
        /// `true` for binary or relational operators (`\pm`, `\leq`, `\rightarrow`).
        is_binary_or_relation: bool,
        /// Semantic token classification (`Operator`, `Constant`, `Variable`).
        token_kind: TokenKind,
    },
    /// Vertical fraction with numerator, vinculum bar, and denominator.
    Fraction {
        /// Numerator expression.
        numerator: Box<Self>,
        /// Denominator expression.
        denominator: Box<Self>,
    },
    /// Square root or $n$-th root expression.
    Sqrt {
        /// Expression under the radical vinculum.
        radicand: Box<Self>,
        /// Optional root index (`\sqrt[3]{x}`).
        index: Option<Box<Self>>,
    },
    /// Base expression with optional subscript and/or superscript.
    Script {
        /// Base expression.
        base: Box<Self>,
        /// Subscript (`_`).
        subscript: Option<Box<Self>>,
        /// Superscript (`^`).
        superscript: Option<Box<Self>>,
    },
    /// Delimited group (`( ... )`, `\left[ ... \right]`).
    Delimited {
        /// Opening delimiter string.
        left: String,
        /// Inner expression.
        content: Box<Self>,
        /// Closing delimiter string.
        right: String,
    },
    /// Upright mathematical function (`\sin`, `\lim`, `\softmax`).
    Function {
        /// Function name.
        name: String,
        /// Optional subscript attached directly to the function.
        subscript: Option<Box<Self>>,
    },
    /// Matrix or piecewise `cases` environment.
    Matrix {
        /// 2D grid of cell expressions.
        rows: Vec<Vec<Self>>,
        /// Opening matrix delimiter (`(`, `[`, `|`, `{`).
        left_delimiter: String,
        /// Closing matrix delimiter (`)`, `]`, `|`, or empty).
        right_delimiter: String,
    },
    /// Explicit horizontal spacing (`\quad`, `\,`, `\!`).
    Space {
        /// Width in logical pixels.
        width: i32,
    },
    /// Diacritical accent above a base node (`\hat`, `\bar`, `\vec`).
    Accent {
        /// Accent symbol (`^`, `¯`, `→`, `˙`, `¨`, `~`).
        accent: String,
        /// Base node under the accent.
        base: Box<Self>,
    },
}

impl MathNode {
    /// Creates an empty [`MathNode::Text`] leaf.
    #[must_use]
    pub const fn empty_text() -> Self {
        Self::Text {
            text: String::new(),
            is_italic: false,
            is_bold: false,
            is_monospace: false,
            token_kind: TokenKind::Plain,
        }
    }
}

/// Flattens a [`MathNode`] into semantic [`HighlightSpan`] runs (using the exact same
/// [`TokenKind`] and [`HighlightSpan`] representation as source-code syntax highlighting).
#[must_use]
pub fn math_to_token_spans(node: &MathNode) -> Vec<HighlightSpan> {
    let mut spans = Vec::new();
    append_math_spans_bounded(node, &mut spans, 0);
    spans
}

fn push_math_span(spans: &mut Vec<HighlightSpan>, kind: TokenKind, text: &str) {
    let safe_text = sanitize_terminal_line(text);
    if safe_text.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut()
        && last.kind == kind
    {
        last.text.push_str(&safe_text);
    } else {
        spans.push(HighlightSpan::new(kind, safe_text.into_owned()));
    }
}

fn extend_math_spans(spans: &mut Vec<HighlightSpan>, child_spans: Vec<HighlightSpan>) {
    for span in child_spans {
        push_math_span(spans, span.kind, &span.text);
    }
}

fn spans_byte_len(spans: &[HighlightSpan]) -> usize {
    spans.iter().map(|s| s.text.len()).sum()
}

fn spans_char_count(spans: &[HighlightSpan]) -> usize {
    spans.iter().map(|s| s.text.chars().count()).sum()
}

fn spans_plain_string(spans: &[HighlightSpan]) -> String {
    let mut out = String::with_capacity(spans_byte_len(spans));
    for span in spans {
        out.push_str(&span.text);
    }
    out
}

fn render_child_spans(node: &MathNode, next_depth: usize) -> Vec<HighlightSpan> {
    let mut child = Vec::new();
    append_math_spans_bounded(node, &mut child, next_depth);
    child
}

fn append_math_spans_bounded(node: &MathNode, spans: &mut Vec<HighlightSpan>, depth: usize) {
    if depth >= MAX_MATH_NESTING_DEPTH {
        return;
    }
    let next_depth = depth + 1;
    match node {
        MathNode::Row { children } => {
            for child in children {
                append_math_spans_bounded(child, spans, next_depth);
            }
        }
        MathNode::Text {
            text, token_kind, ..
        } => {
            push_math_span(spans, *token_kind, text);
        }
        MathNode::Symbol {
            unicode,
            is_binary_or_relation,
            token_kind,
            ..
        } => {
            if *is_binary_or_relation {
                push_math_span(spans, TokenKind::Plain, " ");
                push_math_span(spans, *token_kind, unicode);
                push_math_span(spans, TokenKind::Plain, " ");
            } else {
                push_math_span(spans, *token_kind, unicode);
            }
        }
        MathNode::Fraction {
            numerator,
            denominator,
        } => {
            let num_spans = render_child_spans(numerator, next_depth);
            let den_spans = render_child_spans(denominator, next_depth);
            if spans_byte_len(&num_spans) > 1 {
                push_math_span(spans, TokenKind::Punctuation, "(");
                extend_math_spans(spans, num_spans);
                push_math_span(spans, TokenKind::Punctuation, ")");
            } else {
                extend_math_spans(spans, num_spans);
            }
            push_math_span(spans, TokenKind::Operator, "/");
            if spans_byte_len(&den_spans) > 1 {
                push_math_span(spans, TokenKind::Punctuation, "(");
                extend_math_spans(spans, den_spans);
                push_math_span(spans, TokenKind::Punctuation, ")");
            } else {
                extend_math_spans(spans, den_spans);
            }
        }
        MathNode::Sqrt { radicand, index } => {
            if let Some(idx) = index {
                let idx_spans = render_child_spans(idx, next_depth);
                let idx_str = spans_plain_string(&idx_spans);
                let sup: String = idx_str
                    .chars()
                    .map(|ch| to_unicode_superscript(ch).unwrap_or(ch))
                    .collect();
                push_math_span(spans, TokenKind::Number, &sup);
            }
            push_math_span(spans, TokenKind::Operator, "√");
            let rad_spans = render_child_spans(radicand, next_depth);
            if spans_char_count(&rad_spans) > 1 {
                push_math_span(spans, TokenKind::Punctuation, "(");
                extend_math_spans(spans, rad_spans);
                push_math_span(spans, TokenKind::Punctuation, ")");
            } else {
                extend_math_spans(spans, rad_spans);
            }
        }
        MathNode::Script {
            base,
            subscript,
            superscript,
        } => {
            append_math_spans_bounded(base, spans, next_depth);
            if let Some(sub) = subscript {
                let sub_spans = render_child_spans(sub, next_depth);
                let sub_plain = spans_plain_string(&sub_spans);
                if sub_plain.chars().all(|c| to_unicode_subscript(c).is_some()) {
                    let mapped: String =
                        sub_plain.chars().filter_map(to_unicode_subscript).collect();
                    push_math_span(spans, TokenKind::Variable, &mapped);
                } else {
                    push_math_span(spans, TokenKind::Operator, "_");
                    push_math_span(spans, TokenKind::Punctuation, "(");
                    extend_math_spans(spans, sub_spans);
                    push_math_span(spans, TokenKind::Punctuation, ")");
                }
            }
            if let Some(sup) = superscript {
                let sup_spans = render_child_spans(sup, next_depth);
                let sup_plain = spans_plain_string(&sup_spans);
                if sup_plain
                    .chars()
                    .all(|c| to_unicode_superscript(c).is_some())
                {
                    let mapped: String = sup_plain
                        .chars()
                        .filter_map(to_unicode_superscript)
                        .collect();
                    push_math_span(spans, TokenKind::Number, &mapped);
                } else {
                    push_math_span(spans, TokenKind::Operator, "^");
                    push_math_span(spans, TokenKind::Punctuation, "(");
                    extend_math_spans(spans, sup_spans);
                    push_math_span(spans, TokenKind::Punctuation, ")");
                }
            }
        }
        MathNode::Delimited {
            left,
            content,
            right,
        } => {
            push_math_span(spans, TokenKind::Punctuation, left);
            append_math_spans_bounded(content, spans, next_depth);
            push_math_span(spans, TokenKind::Punctuation, right);
        }
        MathNode::Function { name, subscript } => {
            push_math_span(spans, TokenKind::Function, name);
            if let Some(sub) = subscript {
                push_math_span(spans, TokenKind::Operator, "_");
                append_math_spans_bounded(sub, spans, next_depth);
            }
        }
        MathNode::Matrix {
            rows,
            left_delimiter,
            right_delimiter,
        } => {
            let l = if left_delimiter.is_empty() {
                "["
            } else {
                left_delimiter.as_str()
            };
            let r = if right_delimiter.is_empty() {
                "]"
            } else {
                right_delimiter.as_str()
            };
            push_math_span(spans, TokenKind::Punctuation, l);
            for (r_idx, row) in rows.iter().enumerate() {
                if r_idx > 0 {
                    push_math_span(spans, TokenKind::Punctuation, "; ");
                }
                for (c_idx, cell) in row.iter().enumerate() {
                    if c_idx > 0 {
                        push_math_span(spans, TokenKind::Punctuation, ", ");
                    }
                    append_math_spans_bounded(cell, spans, next_depth);
                }
            }
            push_math_span(spans, TokenKind::Punctuation, r);
        }
        MathNode::Space { width } => {
            if *width > 0 {
                push_math_span(spans, TokenKind::Plain, " ");
            }
        }
        MathNode::Accent { accent, base } => {
            append_math_spans_bounded(base, spans, next_depth);
            push_math_span(spans, TokenKind::Operator, accent);
        }
    }
}

/// Renders a [`MathNode`] into plain Unicode mathematical notation for terminal / plain-text views.
#[must_use]
pub fn render_math_unicode(node: &MathNode) -> String {
    let spans = math_to_token_spans(node);
    let mut out = String::new();
    for span in spans {
        out.push_str(&span.text);
    }
    out
}

/// Renders a [`MathNode`] into terminal Unicode with [`TokenPalette`] ANSI SGR token colouring.
#[must_use]
pub fn render_math_ansi(node: &MathNode, palette: &TokenPalette, reset: &str) -> String {
    let mut out = String::new();
    for span in math_to_token_spans(node) {
        let style = palette.sgr(span.kind);
        if style.is_empty() {
            out.push_str(&span.text);
        } else {
            out.push_str(style);
            out.push_str(&span.text);
            out.push_str(reset);
        }
    }
    out
}

fn paint_token(palette: &TokenPalette, reset: &str, kind: TokenKind, text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let style = palette.sgr(kind);
    if style.is_empty() {
        text.to_owned()
    } else {
        format!("{style}{text}{reset}")
    }
}

fn matrix_bracket_for_row(
    delim: &str,
    is_left: bool,
    row_idx: usize,
    num_rows: usize,
) -> &'static str {
    if num_rows <= 1 {
        return match (delim, is_left) {
            ("(", true) => "(",
            ("(", false) => ")",
            ("[", true) => "[",
            ("[", false) => "]",
            ("{", true) => "{",
            ("{", false) => "",
            ("|", _) => "│",
            (_, true) if delim.is_empty() => "[",
            (_, false) if delim.is_empty() => "]",
            _ => "",
        };
    }
    match (delim, is_left) {
        ("(", true) => {
            if row_idx == 0 {
                "⎛"
            } else if row_idx + 1 == num_rows {
                "⎝"
            } else {
                "⎜"
            }
        }
        ("(" | ")", false) => {
            if row_idx == 0 {
                "⎞"
            } else if row_idx + 1 == num_rows {
                "⎠"
            } else {
                "⎟"
            }
        }
        ("[", true) => {
            if row_idx == 0 {
                "⎡"
            } else if row_idx + 1 == num_rows {
                "⎣"
            } else {
                "⎢"
            }
        }
        ("[" | "]", false) => {
            if row_idx == 0 {
                "⎤"
            } else if row_idx + 1 == num_rows {
                "⎦"
            } else {
                "⎥"
            }
        }
        ("{", true) => {
            if row_idx == 0 {
                "⎧"
            } else if row_idx + 1 == num_rows {
                "⎩"
            } else if row_idx == num_rows.div_euclid(2) {
                "⎨"
            } else {
                "⎪"
            }
        }
        ("{" | "}", false) => "",
        ("|", _) | (_, true) => "│",
        (_, false) => {
            if delim.is_empty() {
                ""
            } else {
                "│"
            }
        }
    }
}

struct MatrixFormatOpts<'a> {
    left_delimiter: &'a str,
    right_delimiter: &'a str,
    prefix_plain_width: usize,
    prefix_ansi: &'a str,
    suffix_ansi: &'a str,
}

fn format_2d_matrix_ansi(
    rows: &[Vec<MathNode>],
    opts: &MatrixFormatOpts<'_>,
    palette: &TokenPalette,
    reset: &str,
) -> Vec<String> {
    use unicode_width::UnicodeWidthStr;

    let num_rows = rows.len();
    let Some(num_cols) = rows.iter().map(Vec::len).max() else {
        return Vec::new();
    };
    let mut col_widths = vec![0usize; num_cols];
    let mut plain_cells = vec![vec![String::new(); num_cols]; num_rows];
    let mut ansi_cells = vec![vec![String::new(); num_cols]; num_rows];

    for (r, row) in rows.iter().enumerate() {
        for (c, cell) in row.iter().enumerate() {
            let plain = render_math_unicode(cell);
            let width = plain.width();
            if let Some(max_w) = col_widths.get_mut(c) {
                *max_w = (*max_w).max(width);
            }
            if let Some(slot) = plain_cells.get_mut(r).and_then(|r_vec| r_vec.get_mut(c)) {
                *slot = plain;
            }
            if let Some(slot) = ansi_cells.get_mut(r).and_then(|r_vec| r_vec.get_mut(c)) {
                *slot = render_math_ansi(cell, palette, reset);
            }
        }
    }

    let mid_row = num_rows.div_euclid(2);
    let pad_prefix = " ".repeat(opts.prefix_plain_width);
    let mut lines = Vec::with_capacity(num_rows);

    for r in 0..num_rows {
        let mut line = String::new();
        if r == mid_row {
            line.push_str(opts.prefix_ansi);
        } else {
            line.push_str(&pad_prefix);
        }
        let left_glyph = matrix_bracket_for_row(opts.left_delimiter, true, r, num_rows);
        if !left_glyph.is_empty() {
            line.push_str(&paint_token(
                palette,
                reset,
                TokenKind::Punctuation,
                left_glyph,
            ));
            line.push(' ');
        }
        for (c, &col_w) in col_widths.iter().enumerate() {
            if c > 0 {
                line.push_str("  ");
            }
            let cell_plain = plain_cells
                .get(r)
                .and_then(|rv| rv.get(c))
                .map_or("", String::as_str);
            let cell_ansi = ansi_cells
                .get(r)
                .and_then(|rv| rv.get(c))
                .map_or("", String::as_str);
            line.push_str(cell_ansi);
            let pad = col_w.saturating_sub(cell_plain.width());
            if pad > 0 {
                line.push_str(&" ".repeat(pad));
            }
        }
        let right_glyph = matrix_bracket_for_row(opts.right_delimiter, false, r, num_rows);
        if !right_glyph.is_empty() {
            line.push(' ');
            line.push_str(&paint_token(
                palette,
                reset,
                TokenKind::Punctuation,
                right_glyph,
            ));
        }
        if r == mid_row {
            line.push_str(opts.suffix_ansi);
        }
        lines.push(line);
    }
    lines
}

/// Renders a display [`MathNode`] into one or more terminal lines with [`TokenPalette`] colouring.
///
/// Expands multi-row matrices (`pmatrix`, `bmatrix`, `vmatrix`, `cases`) into 2D aligned Unicode
/// bracketed grids.
#[must_use]
pub fn render_display_math_ansi(
    node: &MathNode,
    palette: &TokenPalette,
    reset: &str,
) -> Vec<String> {
    use unicode_width::UnicodeWidthStr;

    if let MathNode::Matrix {
        rows,
        left_delimiter,
        right_delimiter,
    } = node
        && rows.len() > 1
    {
        return format_2d_matrix_ansi(
            rows,
            &MatrixFormatOpts {
                left_delimiter,
                right_delimiter,
                prefix_plain_width: 0,
                prefix_ansi: "",
                suffix_ansi: "",
            },
            palette,
            reset,
        );
    }

    if let MathNode::Row { children } = node
        && let Some(mat_idx) = children
            .iter()
            .position(|child| matches!(child, MathNode::Matrix { rows, .. } if rows.len() > 1))
        && let Some(MathNode::Matrix {
            rows,
            left_delimiter,
            right_delimiter,
        }) = children.get(mat_idx)
    {
        let prefix_node = MathNode::Row {
            children: children.get(..mat_idx).unwrap_or(&[]).to_vec(),
        };
        let suffix_node = MathNode::Row {
            children: children.get(mat_idx + 1..).unwrap_or(&[]).to_vec(),
        };
        let prefix_plain = render_math_unicode(&prefix_node);
        let prefix_ansi = render_math_ansi(&prefix_node, palette, reset);
        let suffix_ansi = render_math_ansi(&suffix_node, palette, reset);
        return format_2d_matrix_ansi(
            rows,
            &MatrixFormatOpts {
                left_delimiter,
                right_delimiter,
                prefix_plain_width: prefix_plain.width(),
                prefix_ansi: &prefix_ansi,
                suffix_ansi: &suffix_ansi,
            },
            palette,
            reset,
        );
    }

    render_math_ansi(node, palette, reset)
        .lines()
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fractions_roots_scripts_and_matrices() {
        let frac = parse_latex(r"\frac{x + 1}{y - 1}");
        assert!(matches!(frac, MathNode::Fraction { .. }));

        let cube_root = parse_latex(r"\sqrt[3]{x^2 + 1}");
        assert!(matches!(cube_root, MathNode::Sqrt { index: Some(_), .. }));

        let matrix = parse_latex(r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}");
        assert!(matches!(
            matrix,
            MathNode::Matrix {
                ref left_delimiter,
                ref right_delimiter,
                ref rows,
            } if left_delimiter == "(" && right_delimiter == ")" && rows.len() == 2
        ));
    }

    #[test]
    fn terminates_cleanly_on_partial_streaming_environments() {
        let partial = parse_latex(r"\begin{pmatrix} 1 & 2 \end{");
        assert!(matches!(
            partial,
            MathNode::Matrix { ref rows, .. }
                if rows.len() == 1 && rows.first().is_some_and(|r| r.len() == 2)
        ));

        let stray_brace = parse_latex(r"\begin{pmatrix} 1 } & 2 \end{pmatrix}");
        assert!(matches!(
            stray_brace,
            MathNode::Matrix { ref rows, .. }
                if rows.len() == 1 && rows.first().is_some_and(|r| r.len() == 2)
        ));
    }

    #[test]
    fn currency_guard_preserves_dollar_amounts() {
        let segs = split_inline_math("Costs $5 to $10 per month.");
        assert_eq!(
            segs,
            vec![InlineMathSegment::Text(
                "Costs $5 to $10 per month.".to_owned()
            )]
        );

        let math_segs = split_inline_math("Let $x = 5$ and $y = 10$.");
        assert_eq!(
            math_segs,
            vec![
                InlineMathSegment::Text("Let ".to_owned()),
                InlineMathSegment::Math {
                    latex: "x = 5".to_owned(),
                    display: false,
                },
                InlineMathSegment::Text(" and ".to_owned()),
                InlineMathSegment::Math {
                    latex: "y = 10".to_owned(),
                    display: false,
                },
                InlineMathSegment::Text(".".to_owned()),
            ]
        );
    }

    #[test]
    fn renders_unicode_math_and_highlights_latex() {
        let node = parse_latex(r"\alpha + \beta \leq \sqrt{x^2 + 1}");
        let unicode = render_math_unicode(&node);
        assert!(unicode.contains('α'));
        assert!(unicode.contains('β'));
        assert!(unicode.contains('≤'));
        assert!(unicode.contains("√(x² + 1)"));

        let lines = highlight_latex(r"\frac{\sin(x)}{42} % comment");
        assert_eq!(lines.len(), 1);
        let Some(first_line) = lines.first() else {
            return;
        };
        assert!(
            first_line
                .spans
                .iter()
                .any(|s| s.kind == TokenKind::Keyword && s.text == r"\frac")
        );
        assert!(
            first_line
                .spans
                .iter()
                .any(|s| s.kind == TokenKind::Function && s.text == r"\sin")
        );
        assert!(
            first_line
                .spans
                .iter()
                .any(|s| s.kind == TokenKind::Number && s.text == "42")
        );
        assert!(
            first_line
                .spans
                .iter()
                .any(|s| s.kind == TokenKind::Comment && s.text == "% comment")
        );
    }
}
