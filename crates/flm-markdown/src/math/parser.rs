//! Infallible recursive-descent LaTeX mathematical expression parser.
//!
//! Parses raw LaTeX strings into a typed [`MathNode`] AST with semantic [`TokenKind`] tags on
//! every leaf node, handling streaming partial inputs (unclosed braces, incomplete `\begin{...}`
//! environments, and double-escaped commands `\\frac` emitted by small models) without panicking.

use super::{
    MAX_MATH_NESTING_DEPTH, MathNode,
    symbols::{is_math_function, lookup_symbol, map_blackboard_bold},
};
use crate::ast::TokenKind;

const SPACE_THIN: i32 = 4;
const SPACE_MEDIUM: i32 = 6;
const SPACE_NEG_THIN: i32 = -2;
const SPACE_NORMAL: i32 = 8;
const SPACE_QUAD: i32 = 14;
const SPACE_QQUAD: i32 = 26;

/// Parses a LaTeX math string into a [`MathNode`] AST. Never fails or panics.
#[must_use]
pub fn parse_latex(latex: &str) -> MathNode {
    let mut parser = LatexParser::new(latex.trim());
    parser.parse_expression(None)
}

struct LatexParser<'a> {
    source: &'a str,
    pos: usize,
    in_environment: bool,
    depth: usize,
}

impl<'a> LatexParser<'a> {
    const fn new(source: &'a str) -> Self {
        Self {
            source,
            pos: 0,
            in_environment: false,
            depth: 0,
        }
    }

    const fn is_at_end(&self) -> bool {
        self.pos >= self.source.len()
    }

    fn current_char(&self) -> Option<char> {
        self.source.get(self.pos..)?.chars().next()
    }

    fn peek_next_char(&self) -> Option<char> {
        let mut chars = self.source.get(self.pos..)?.chars();
        chars.next()?;
        chars.next()
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.current_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn advance_bytes(&mut self, bytes: usize) {
        self.pos = (self.pos + bytes).min(self.source.len());
    }

    fn rest(&self) -> &'a str {
        self.source.get(self.pos..).unwrap_or("")
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.current_char() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn is_double_escaped_command(&self) -> bool {
        let mut chars = self.rest().chars();
        if chars.next() != Some('\\') || chars.next() != Some('\\') {
            return false;
        }
        chars.next().is_some_and(|ch| ch.is_ascii_alphabetic())
    }

    fn is_end_environment_at_current_pos(&self) -> bool {
        let rem = self.rest();
        rem.starts_with(r"\end{")
            || rem.starts_with(r"\\end{")
            || rem.starts_with(r"\end ")
            || rem.starts_with(r"\\end ")
            || rem == r"\end"
            || rem == r"\\end"
    }

    fn is_trailing_operator(node: &MathNode) -> bool {
        match node {
            MathNode::Text { text, .. } => {
                let t = text.trim();
                matches!(t, "+" | "−" | "-" | "=" | "<" | ">" | "," | ":" | ";")
            }
            MathNode::Symbol {
                is_large_operator,
                is_binary_or_relation,
                ..
            } => *is_large_operator || *is_binary_or_relation,
            _ => false,
        }
    }

    fn parse_expression(&mut self, stop_char: Option<char>) -> MathNode {
        let mut nodes = Vec::new();
        self.skip_whitespace();

        while let Some(ch) = self.current_char() {
            if stop_char == Some(ch) {
                break;
            }
            if matches!(ch, '}' | '&' | '\\') {
                if self.in_environment
                    && ch == '\\'
                    && self.peek_next_char() == Some('\\')
                    && !self.is_double_escaped_command()
                {
                    break;
                }
                if self.in_environment && self.is_end_environment_at_current_pos() {
                    break;
                }
                if matches!(ch, '&' | '}') {
                    break;
                }
            }

            let is_unary = nodes.last().is_none_or(Self::is_trailing_operator);
            if let Some(atom) = self.parse_atom(is_unary) {
                let with_scripts = self.attach_scripts(atom);
                nodes.push(with_scripts);
            }
            self.skip_whitespace();
        }

        Self::collapse_nodes(nodes)
    }

    fn collapse_nodes(mut nodes: Vec<MathNode>) -> MathNode {
        if nodes.is_empty() {
            MathNode::empty_text()
        } else if nodes.len() == 1 {
            nodes.pop().unwrap_or_else(MathNode::empty_text)
        } else {
            MathNode::Row { children: nodes }
        }
    }

    fn skip_balanced_delim_iteratively(&mut self, open: char, close: char) {
        self.advance_char();
        let mut balance = 1usize;
        while let Some(c) = self.advance_char() {
            if c == '\\' {
                self.advance_char();
                continue;
            }
            if c == open {
                balance += 1;
            } else if c == close {
                balance -= 1;
                if balance == 0 {
                    break;
                }
            }
        }
    }

    fn consume_atom_at_depth_limit(&mut self, ch: char) -> MathNode {
        match ch {
            '{' => self.skip_balanced_delim_iteratively('{', '}'),
            '(' => self.skip_balanced_delim_iteratively('(', ')'),
            '[' => self.skip_balanced_delim_iteratively('[', ']'),
            '\\' => {
                self.advance_char();
                if self
                    .current_char()
                    .is_some_and(|c| !c.is_ascii_alphabetic())
                {
                    self.advance_char();
                } else {
                    while self.current_char().is_some_and(|c| c.is_ascii_alphabetic()) {
                        self.advance_char();
                    }
                }
            }
            _ => {
                self.advance_char();
            }
        }
        MathNode::empty_text()
    }

    fn parse_atom(&mut self, is_unary_position: bool) -> Option<MathNode> {
        self.skip_whitespace();
        let ch = self.current_char()?;
        if self.depth >= MAX_MATH_NESTING_DEPTH {
            return Some(self.consume_atom_at_depth_limit(ch));
        }
        self.depth += 1;
        let result = self.parse_atom_inner(ch, is_unary_position);
        self.depth -= 1;
        result
    }

    fn parse_atom_inner(&mut self, ch: char, is_unary_position: bool) -> Option<MathNode> {
        if ch == '{' {
            self.advance_char();
            let node = self.parse_expression(Some('}'));
            if self.current_char() == Some('}') {
                self.advance_char();
            }
            return Some(node);
        }

        if ch == '\\' {
            return self.parse_command();
        }

        if ch == '(' || ch == '[' {
            self.advance_char();
            let close = if ch == '(' { ')' } else { ']' };
            let inner = self.parse_expression(Some(close));
            if self.current_char() == Some(close) {
                self.advance_char();
            }
            return Some(MathNode::Delimited {
                left: ch.to_string(),
                content: Box::new(inner),
                right: close.to_string(),
            });
        }

        if ch.is_ascii_digit() {
            let start = self.pos;
            while let Some(c) = self.current_char() {
                if c.is_ascii_digit() || c == '.' {
                    self.advance_char();
                } else {
                    break;
                }
            }
            let num_str = self.source.get(start..self.pos).unwrap_or("");
            return Some(MathNode::Text {
                text: num_str.to_owned(),
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Number,
            });
        }

        if ch.is_ascii_alphabetic() {
            self.advance_char();
            return Some(MathNode::Text {
                text: ch.to_string(),
                is_italic: true,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Variable,
            });
        }

        self.advance_char();
        let (formatted, token_kind) = match ch {
            '+' => (
                if is_unary_position { "+" } else { " + " }.to_owned(),
                TokenKind::Operator,
            ),
            '-' | '−' => (
                if is_unary_position { "−" } else { " − " }.to_owned(),
                TokenKind::Operator,
            ),
            '=' => (" = ".to_owned(), TokenKind::Operator),
            '<' => (" < ".to_owned(), TokenKind::Operator),
            '>' => (" > ".to_owned(), TokenKind::Operator),
            '!' => ("!".to_owned(), TokenKind::Operator),
            '/' => ("/".to_owned(), TokenKind::Operator),
            '*' => (" · ".to_owned(), TokenKind::Operator),
            ',' => (", ".to_owned(), TokenKind::Punctuation),
            ':' => (": ".to_owned(), TokenKind::Punctuation),
            ';' => ("; ".to_owned(), TokenKind::Punctuation),
            other => (other.to_string(), TokenKind::Plain),
        };
        Some(MathNode::Text {
            text: formatted,
            is_italic: false,
            is_bold: false,
            is_monospace: false,
            token_kind,
        })
    }

    fn parse_command(&mut self) -> Option<MathNode> {
        self.advance_char()?;
        if self.is_at_end() {
            return None;
        }

        if self.current_char() == Some('\\')
            && self.peek_next_char().is_some_and(|next| {
                next.is_ascii_alphabetic()
                    || matches!(
                        next,
                        ',' | ';' | ':' | '!' | ' ' | '|' | '{' | '}' | '%' | '_' | '&' | '#' | '$'
                    )
            })
        {
            self.advance_char();
        }

        let current = self.current_char()?;
        if matches!(current, ',' | ';' | ':' | '!' | ' ') {
            self.advance_char();
            let width = match current {
                ',' => SPACE_THIN,
                ':' | ';' => SPACE_MEDIUM,
                '!' => SPACE_NEG_THIN,
                _ => SPACE_NORMAL,
            };
            return Some(MathNode::Space { width });
        }

        if matches!(current, '|' | '{' | '}' | '%' | '_' | '&' | '#' | '$') {
            self.advance_char();
            let escaped = if current == '|' {
                "||".to_owned()
            } else {
                current.to_string()
            };
            return Some(MathNode::Text {
                text: escaped,
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Punctuation,
            });
        }

        let start = self.pos;
        while let Some(c) = self.current_char() {
            if c.is_ascii_alphabetic() {
                self.advance_char();
            } else {
                break;
            }
        }
        let cmd = self.source.get(start..self.pos).unwrap_or("");
        self.dispatch_command(cmd)
    }

    fn dispatch_command(&mut self, cmd: &str) -> Option<MathNode> {
        match cmd {
            "frac" | "dfrac" | "tfrac" => {
                let numerator = self.parse_required_group();
                let denominator = self.parse_required_group();
                Some(MathNode::Fraction {
                    numerator: Box::new(numerator),
                    denominator: Box::new(denominator),
                })
            }
            "sqrt" => {
                self.skip_whitespace();
                let index = if self.current_char() == Some('[') {
                    self.advance_char();
                    let idx_node = self.parse_expression(Some(']'));
                    if self.current_char() == Some(']') {
                        self.advance_char();
                    }
                    Some(Box::new(idx_node))
                } else {
                    None
                };
                let radicand = self.parse_required_group();
                Some(MathNode::Sqrt {
                    radicand: Box::new(radicand),
                    index,
                })
            }
            "left" => Some(self.parse_left_delimited()),
            "right" => None,
            "begin" => Some(self.parse_environment()),
            "end" => {
                let closed_env = self.parse_raw_group();
                tracing::debug!(
                    env_name = %closed_env,
                    "stray \\end encountered outside active LaTeX environment"
                );
                None
            }
            "text" | "textbf" | "textit" | "textrm" | "texttt" | "textsf" | "mbox" | "hbox"
            | "operatorname" | "mathrm" | "mathbf" | "mathit" | "mathcal" | "mathscr"
            | "mathfrak" | "mathbb" | "mathsf" | "mathtt" | "boldsymbol" | "bm" => {
                Some(self.parse_text_font_command(cmd))
            }
            "hat" | "bar" | "vec" | "dot" | "ddot" | "tilde" => {
                let base = self.parse_required_group();
                let accent = match cmd {
                    "hat" => "^",
                    "bar" => "¯",
                    "vec" => "→",
                    "dot" => "˙",
                    "ddot" => "¨",
                    _ => "~",
                };
                Some(MathNode::Accent {
                    accent: accent.to_owned(),
                    base: Box::new(base),
                })
            }
            "quad" => Some(MathNode::Space { width: SPACE_QUAD }),
            "qquad" => Some(MathNode::Space { width: SPACE_QQUAD }),
            "Vert" => Some(MathNode::Text {
                text: "||".to_owned(),
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Punctuation,
            }),
            "vert" => Some(MathNode::Text {
                text: "|".to_owned(),
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Punctuation,
            }),
            "langle" => Some(MathNode::Text {
                text: "⟨".to_owned(),
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Punctuation,
            }),
            "rangle" => Some(MathNode::Text {
                text: "⟩".to_owned(),
                is_italic: false,
                is_bold: false,
                is_monospace: false,
                token_kind: TokenKind::Punctuation,
            }),
            other => {
                if let Some(sym) = lookup_symbol(other) {
                    return Some(MathNode::Symbol {
                        latex: other.to_owned(),
                        unicode: sym.unicode.to_owned(),
                        is_large_operator: sym.is_large_operator,
                        is_binary_or_relation: sym.is_binary_or_relation,
                        token_kind: sym.token_kind,
                    });
                }
                if is_math_function(other) {
                    return Some(MathNode::Function {
                        name: other.to_owned(),
                        subscript: None,
                    });
                }
                Some(MathNode::Text {
                    text: other.to_owned(),
                    is_italic: true,
                    is_bold: false,
                    is_monospace: false,
                    token_kind: TokenKind::Variable,
                })
            }
        }
    }

    fn consume_delimiter(&mut self) -> String {
        self.skip_whitespace();
        let Some(ch) = self.current_char() else {
            return String::new();
        };
        if ch == '.' {
            self.advance_char();
            return String::new();
        }
        if ch == '\\' {
            self.advance_char();
            if self.current_char() == Some('\\') {
                self.advance_char();
            }
            let Some(next) = self.current_char() else {
                return String::new();
            };
            if !next.is_ascii_alphabetic() {
                self.advance_char();
                return match next {
                    '|' => "||".to_owned(),
                    '{' => "{".to_owned(),
                    '}' => "}".to_owned(),
                    other => other.to_string(),
                };
            }
            let start = self.pos;
            while let Some(c) = self.current_char() {
                if c.is_ascii_alphabetic() {
                    self.advance_char();
                } else {
                    break;
                }
            }
            let cmd = self.source.get(start..self.pos).unwrap_or("");
            return match cmd {
                "Vert" => "||".to_owned(),
                "vert" => "|".to_owned(),
                "langle" => "⟨".to_owned(),
                "rangle" => "⟩".to_owned(),
                "lbrace" => "{".to_owned(),
                "rbrace" => "}".to_owned(),
                "lceil" => "⌈".to_owned(),
                "rceil" => "⌉".to_owned(),
                "lfloor" => "⌊".to_owned(),
                "rfloor" => "⌋".to_owned(),
                other => {
                    lookup_symbol(other).map_or_else(|| other.to_owned(), |s| s.unicode.to_owned())
                }
            };
        }
        self.advance_char();
        ch.to_string()
    }

    fn parse_left_delimited(&mut self) -> MathNode {
        let left_delim = self.consume_delimiter();
        let content = self.parse_expression_until_right();
        let mut right_delim = String::new();
        if self.rest().starts_with(r"\right") {
            self.advance_bytes(6);
            right_delim = self.consume_delimiter();
        } else if self.rest().starts_with(r"\\right") {
            self.advance_bytes(7);
            right_delim = self.consume_delimiter();
        }
        MathNode::Delimited {
            left: left_delim,
            content: Box::new(content),
            right: right_delim,
        }
    }

    fn parse_expression_until_right(&mut self) -> MathNode {
        let mut nodes = Vec::new();
        self.skip_whitespace();

        while !self.is_at_end() {
            if self.rest().starts_with(r"\right") || self.rest().starts_with(r"\\right") {
                break;
            }
            let is_unary = nodes.last().is_none_or(Self::is_trailing_operator);
            if let Some(atom) = self.parse_atom(is_unary) {
                nodes.push(self.attach_scripts(atom));
            } else {
                break;
            }
            self.skip_whitespace();
        }

        Self::collapse_nodes(nodes)
    }

    fn parse_text_font_command(&mut self, cmd: &str) -> MathNode {
        let raw_content = self.parse_raw_group();
        if cmd == "operatorname" {
            return MathNode::Function {
                name: raw_content,
                subscript: None,
            };
        }
        let is_blackboard = cmd == "mathbb";
        let text = if is_blackboard {
            map_blackboard_bold(&raw_content)
        } else {
            raw_content
        };
        let is_bold = matches!(cmd, "mathbf" | "textbf" | "boldsymbol" | "bm");
        let is_italic = matches!(cmd, "mathit" | "textit" | "mathcal" | "mathscr");
        let is_monospace = matches!(cmd, "texttt" | "mathtt");
        let token_kind = if is_blackboard {
            TokenKind::Constant
        } else if matches!(cmd, "text" | "textrm" | "textsf" | "mbox" | "hbox") {
            TokenKind::String
        } else {
            TokenKind::Variable
        };
        MathNode::Text {
            text,
            is_italic,
            is_bold,
            is_monospace,
            token_kind,
        }
    }

    fn parse_required_group(&mut self) -> MathNode {
        self.skip_whitespace();
        let Some(ch) = self.current_char() else {
            return MathNode::empty_text();
        };
        if ch == '{' {
            if self.depth >= MAX_MATH_NESTING_DEPTH {
                self.skip_balanced_delim_iteratively('{', '}');
                return MathNode::empty_text();
            }
            self.depth += 1;
            self.advance_char();
            let node = self.parse_expression(Some('}'));
            if self.current_char() == Some('}') {
                self.advance_char();
            }
            self.depth -= 1;
            return node;
        }
        self.parse_atom(true).unwrap_or_else(MathNode::empty_text)
    }

    fn parse_raw_group(&mut self) -> String {
        self.skip_whitespace();
        let Some(ch) = self.current_char() else {
            return String::new();
        };
        if ch == '{' {
            self.advance_char();
            let start = self.pos;
            let mut depth = 1usize;
            while let Some(c) = self.current_char() {
                if c == '{' {
                    depth += 1;
                } else if c == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                self.advance_char();
            }
            let content = self.source.get(start..self.pos).unwrap_or("").to_owned();
            if self.current_char() == Some('}') {
                self.advance_char();
            }
            return content;
        }
        self.advance_char()
            .map_or_else(String::new, |single| single.to_string())
    }

    fn parse_environment(&mut self) -> MathNode {
        let env_name = self.parse_raw_group().trim().to_owned();
        let mut rows: Vec<Vec<MathNode>> = Vec::new();
        let mut current_row: Vec<MathNode> = Vec::new();
        let prev_in_env = self.in_environment;
        self.in_environment = true;

        let exact_end = format!(r"\end{{{env_name}}}");
        let double_end = format!(r"\\end{{{env_name}}}");

        while !self.is_at_end() {
            let rem = self.rest();
            if rem.starts_with(&exact_end) {
                self.advance_bytes(exact_end.len());
                break;
            }
            if rem.starts_with(&double_end) {
                self.advance_bytes(double_end.len());
                break;
            }
            if rem.starts_with(r"\\") && !self.is_double_escaped_command() {
                self.advance_bytes(2);
                rows.push(std::mem::take(&mut current_row));
                continue;
            }
            if self.current_char() == Some('&') {
                self.advance_char();
                continue;
            }

            let before_pos = self.pos;
            let cell = self.parse_expression(None);
            if self.pos == before_pos {
                if self.is_end_environment_at_current_pos() {
                    if self.rest().starts_with(r"\\end") {
                        self.advance_bytes(5);
                    } else if self.rest().starts_with(r"\end") {
                        self.advance_bytes(4);
                    } else {
                        self.advance_char();
                    }
                    self.skip_whitespace();
                    if self.current_char() == Some('{') {
                        let closed_env = self.parse_raw_group();
                        tracing::debug!(
                            expected_env = %env_name,
                            actual_env = %closed_env,
                            "mismatched \\end closed LaTeX environment"
                        );
                    }
                    break;
                }
                self.advance_char();
                self.skip_whitespace();
                continue;
            }
            current_row.push(cell);
            self.skip_whitespace();
        }

        self.in_environment = prev_in_env;
        if !current_row.is_empty() {
            rows.push(current_row);
        }

        let (left_delimiter, right_delimiter) = match env_name.as_str() {
            "pmatrix" => ("(", ")"),
            "bmatrix" => ("[", "]"),
            "vmatrix" => ("|", "|"),
            "cases" => ("{", ""),
            _ => ("", ""),
        };

        MathNode::Matrix {
            rows,
            left_delimiter: left_delimiter.to_owned(),
            right_delimiter: right_delimiter.to_owned(),
        }
    }

    fn attach_scripts(&mut self, base: MathNode) -> MathNode {
        let mut sub: Option<Box<MathNode>> = None;
        let mut sup: Option<Box<MathNode>> = None;

        while !self.is_at_end() {
            self.skip_whitespace();
            match self.current_char() {
                Some('_') => {
                    self.advance_char();
                    sub = Some(Box::new(self.parse_required_group()));
                }
                Some('^') => {
                    self.advance_char();
                    sup = Some(Box::new(self.parse_required_group()));
                }
                _ => break,
            }
        }

        if sub.is_some() || sup.is_some() {
            return MathNode::Script {
                base: Box::new(base),
                subscript: sub,
                superscript: sup,
            };
        }
        base
    }
}
