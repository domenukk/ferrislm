//! Lexer and recursive-descent parser for `//!if`, `//!elif`, and `//!assert` conditions.

use core::fmt;

use super::{
    AND, ArithOp, CASE_ALT, CLOSE, Comparison, Condition, ConditionSyntaxError, DECIMAL_POINT,
    KW_CASE, KW_MATCH, MINUS, NOT, OPEN, OR, PERCENT, PLUS, SLASH, STAR,
};
use crate::{
    names::{is_identifier, is_identifier_char, is_identifier_start},
    param::{DOMAIN_STRUCT_PREFIX, ScalarType, WgslType},
};

/// One lexical token of a condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
    /// An identifier or keyword (`match`, `case`).
    Name(&'a str),
    /// `true`, `false`, or a numeric literal.
    Literal(&'a str),
    /// `!`
    Not,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `(`
    Open,
    /// `)`
    Close,
    /// A comparison operator.
    Compare(Comparison),
    /// A binary arithmetic operator (`+`, `-`, `*`, `/`, `%`).
    Arith(ArithOp),
}

impl fmt::Display for Token<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use core::fmt::Write as _;
        match self {
            Self::Name(text) | Self::Literal(text) => f.write_str(text),
            Self::Not => f.write_char(NOT),
            Self::And => f.write_str(AND),
            Self::Or => f.write_str(OR),
            Self::Open => f.write_char(OPEN),
            Self::Close => f.write_char(CLOSE),
            Self::Compare(op) => f.write_str(op.symbol()),
            Self::Arith(op) => f.write_str(op.symbol()),
        }
    }
}

/// What remains of a condition once lexing has stopped, after its end or an error.
const LEXED_OUT: &str = "";

/// Streams tokens out of a condition, so parsing needs no token buffer.
struct Lexer<'a> {
    /// The unlexed remainder of the condition.
    rest: &'a str,
    /// `true` when the next token begins an operand (so `-` begins a negative literal).
    expect_operand: bool,
}

impl<'a> Iterator for Lexer<'a> {
    type Item = Result<Token<'a>, ConditionSyntaxError>;

    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.rest.trim_start();
        let first = rest.chars().next()?;
        match lex_token(first, rest, self.expect_operand) {
            Ok((token, remaining)) => {
                self.rest = remaining;
                self.expect_operand =
                    !matches!(token, Token::Name(_) | Token::Literal(_) | Token::Close);
                Some(Ok(token))
            }
            Err(error) => {
                self.rest = LEXED_OUT;
                Some(Err(error))
            }
        }
    }
}

/// Parses a complete condition expression.
pub(super) fn parse_condition(source: &str) -> Result<Condition<'_>, ConditionSyntaxError> {
    let mut parser = Parser {
        lexer: Lexer {
            rest: source,
            expect_operand: true,
        },
        lookahead: None,
    };
    if parser.peek()?.is_none() {
        return Err(ConditionSyntaxError::Empty);
    }
    let condition = parser.parse_or()?;
    match parser.advance()? {
        Some(extra) => Err(ConditionSyntaxError::TrailingToken(extra.to_string())),
        None => Ok(condition),
    }
}

/// Lexes the token at the head of `rest`, whose first character is `first`.
fn lex_token(
    first: char,
    rest: &str,
    expect_operand: bool,
) -> Result<(Token<'_>, &str), ConditionSyntaxError> {
    if let Some(after) = rest.strip_prefix(AND) {
        return Ok((Token::And, after));
    }
    if let Some(after) = rest.strip_prefix(OR) {
        return Ok((Token::Or, after));
    }
    for op in Comparison::LEXING_ORDER {
        if let Some(after) = rest.strip_prefix(op.symbol()) {
            return Ok((Token::Compare(op), after));
        }
    }
    if let Some(after) = rest.strip_prefix(NOT) {
        return Ok((Token::Not, after));
    }
    if let Some(after) = rest.strip_prefix(OPEN) {
        return Ok((Token::Open, after));
    }
    if let Some(after) = rest.strip_prefix(CLOSE) {
        return Ok((Token::Close, after));
    }
    if !expect_operand {
        if let Some(after) = rest.strip_prefix(PLUS) {
            return Ok((Token::Arith(ArithOp::Add), after));
        }
        if let Some(after) = rest.strip_prefix(MINUS) {
            return Ok((Token::Arith(ArithOp::Sub), after));
        }
        if let Some(after) = rest.strip_prefix(STAR) {
            return Ok((Token::Arith(ArithOp::Mul), after));
        }
        if let Some(after) = rest.strip_prefix(SLASH) {
            return Ok((Token::Arith(ArithOp::Div), after));
        }
        if let Some(after) = rest.strip_prefix(PERCENT) {
            return Ok((Token::Arith(ArithOp::Rem), after));
        }
    }
    if first == MINUS || first.is_ascii_digit() {
        return lex_number(rest);
    }
    if is_identifier_start(first) {
        let (word, after) = split_while(rest, is_identifier_char);
        let token = if matches!(word, "true" | "false") {
            Token::Literal(word)
        } else {
            Token::Name(word)
        };
        return Ok((token, after));
    }
    Err(ConditionSyntaxError::UnexpectedCharacter(first))
}

/// Lexes decimal/scientific (`-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?`) or hex
/// (`-?0[xX][0-9a-fA-F]+`) numeric literals.
fn lex_number(rest: &str) -> Result<(Token<'_>, &str), ConditionSyntaxError> {
    let continues_like_a_literal = |c: char| is_identifier_char(c) || c == DECIMAL_POINT;
    let unsigned = rest.strip_prefix(MINUS).unwrap_or(rest);

    if let Some(after_prefix) = unsigned
        .strip_prefix("0x")
        .or_else(|| unsigned.strip_prefix("0X"))
    {
        let (hex_digits, after_hex) = split_while(after_prefix, |c| c.is_ascii_hexdigit());
        if hex_digits.is_empty() || after_hex.starts_with(continues_like_a_literal) {
            let (shown, _) = split_while(rest, |c| {
                continues_like_a_literal(c) || c == MINUS || c == PLUS
            });
            return Err(ConditionSyntaxError::InvalidNumber(shown.to_owned()));
        }
        let (literal, after) = rest.split_at(rest.len().wrapping_sub(after_hex.len()));
        return Ok((Token::Literal(literal), after));
    }

    let (integer, after_integer) = split_while(unsigned, |c| c.is_ascii_digit());
    let after_frac = match after_integer.strip_prefix(DECIMAL_POINT) {
        Some(after_point) => {
            let (fraction, tail) = split_while(after_point, |c| c.is_ascii_digit());
            if fraction.is_empty() {
                after_integer
            } else {
                tail
            }
        }
        None => after_integer,
    };

    let after = if let Some(after_e) = after_frac
        .strip_prefix('e')
        .or_else(|| after_frac.strip_prefix('E'))
    {
        let after_sign = after_e
            .strip_prefix(PLUS)
            .or_else(|| after_e.strip_prefix(MINUS))
            .unwrap_or(after_e);
        let (exp_digits, tail) = split_while(after_sign, |c| c.is_ascii_digit());
        if exp_digits.is_empty() {
            let (shown, _) = split_while(rest, |c| {
                continues_like_a_literal(c) || c == MINUS || c == PLUS
            });
            return Err(ConditionSyntaxError::InvalidNumber(shown.to_owned()));
        }
        tail
    } else {
        after_frac
    };

    if integer.is_empty()
        || after.starts_with(continues_like_a_literal)
        || (rest == MINUS.to_string() || rest.starts_with("--"))
    {
        let (shown, _remaining) = split_while(rest, |c| continues_like_a_literal(c) || c == MINUS);
        return Err(ConditionSyntaxError::InvalidNumber(shown.to_owned()));
    }
    let (literal, after) = rest.split_at(rest.len().wrapping_sub(after.len()));
    Ok((Token::Literal(literal), after))
}

/// Consumes one `case` variant pattern at the head of `input`: `struct Ident`, a generic WGSL type
/// (`vec4<f16>`), an identifier (`Multiply`, `f32`), or a signed/unsigned integer literal (`64`, `-1`).
fn lex_match_variant(input: &str) -> Result<(&str, &str), ConditionSyntaxError> {
    let trimmed = input.trim_start();
    if trimmed.is_empty() {
        return Err(ConditionSyntaxError::UnexpectedEnd);
    }

    // `struct <Ident>`:
    if let Some(after_kw) = trimmed.strip_prefix(DOMAIN_STRUCT_PREFIX)
        && after_kw.starts_with(char::is_whitespace)
    {
        let after_ws = after_kw.trim_start();
        let (id, tail) = split_while(after_ws, is_identifier_char);
        if !is_identifier(id) {
            return Err(ConditionSyntaxError::UnexpectedToken(
                DOMAIN_STRUCT_PREFIX.to_owned(),
            ));
        }
        let consumed = trimmed.len().saturating_sub(tail.len());
        return Ok(trimmed.split_at(consumed));
    }

    // Identifier, possibly followed by `<ElemType>` (e.g. `vec4<f16>`, `mat3x4<f32>`):
    if trimmed.starts_with(is_identifier_start) {
        let (head, after_head) = split_while(trimmed, is_identifier_char);
        if matches!(head, "and" | "or" | "not" | KW_CASE | KW_MATCH) {
            return Err(ConditionSyntaxError::UnexpectedToken(head.to_owned()));
        }
        let after_ws = after_head.trim_start();
        if let Some(after_lt) = after_ws.strip_prefix('<')
            && let Some(gt_rel) = after_lt.find('>')
        {
            let tail = after_lt.get(gt_rel.saturating_add(1)..).unwrap_or("");
            let candidate = trimmed
                .get(..trimmed.len().saturating_sub(tail.len()))
                .unwrap_or(head);
            if WgslType::parse_opt(candidate).is_some() {
                return Ok((candidate, tail));
            }
        }
        return Ok((head, after_head));
    }

    // Integer value-enum literal (`64`, `64u`, `-1`, `-1i`, `0x10`, `0x10u`):
    if trimmed.starts_with(MINUS) || trimmed.starts_with(|c: char| c.is_ascii_digit()) {
        let sign_len = usize::from(trimmed.starts_with(MINUS));
        let mag = trimmed.get(sign_len..).unwrap_or("");
        let digit_len = if let Some(hex) = mag.strip_prefix("0x").or_else(|| mag.strip_prefix("0X"))
        {
            let (hd, _) = split_while(hex, |c| c.is_ascii_hexdigit());
            if hd.is_empty() {
                return Err(ConditionSyntaxError::InvalidNumber(
                    trimmed
                        .split_whitespace()
                        .next()
                        .unwrap_or(trimmed)
                        .to_owned(),
                ));
            }
            2_usize.saturating_add(hd.len())
        } else {
            let (dd, _) = split_while(mag, |c| c.is_ascii_digit());
            dd.len()
        };
        let core_end = sign_len.saturating_add(digit_len);
        let after_digits = trimmed.get(core_end..).unwrap_or("");
        let suffix_len =
            usize::from(after_digits.starts_with('u') || after_digits.starts_with('i'));
        let full_end = core_end.saturating_add(suffix_len);
        let tail = trimmed.get(full_end..).unwrap_or("");
        let lit = trimmed.get(..full_end).unwrap_or("");
        if !tail.starts_with(|c: char| is_identifier_char(c) || c == DECIMAL_POINT)
            && (ScalarType::I32.parse_value(lit).is_ok()
                || ScalarType::U32.parse_value(lit).is_ok())
        {
            return Ok((lit, tail));
        }
        let (shown, _) = split_while(trimmed, |c| {
            is_identifier_char(c) || c == DECIMAL_POINT || c == MINUS
        });
        return Err(ConditionSyntaxError::InvalidNumber(shown.to_owned()));
    }

    let first = trimmed.chars().next().unwrap_or('?');
    Err(ConditionSyntaxError::UnexpectedToken(first.to_string()))
}

/// Splits `text` at the first character that fails `predicate`.
fn split_while(text: &str, predicate: impl Fn(char) -> bool) -> (&str, &str) {
    let end = text.find(|c: char| !predicate(c)).unwrap_or(text.len());
    text.split_at(end)
}

/// Recursive-descent parser over the token stream, one method per grammar rule.
struct Parser<'a> {
    lexer: Lexer<'a>,
    lookahead: Option<Token<'a>>,
}

impl<'a> Parser<'a> {
    fn peek(&mut self) -> Result<Option<Token<'a>>, ConditionSyntaxError> {
        if self.lookahead.is_none() {
            self.lookahead = self.lexer.next().transpose()?;
        }
        Ok(self.lookahead)
    }

    fn advance(&mut self) -> Result<Option<Token<'a>>, ConditionSyntaxError> {
        let token = self.peek()?;
        self.lookahead = None;
        Ok(token)
    }

    fn take_if(&mut self, expected: Token<'a>) -> Result<bool, ConditionSyntaxError> {
        let matches = self.peek()? == Some(expected);
        if matches {
            self.lookahead = None;
        }
        Ok(matches)
    }

    fn take_comparison(&mut self) -> Result<Option<Comparison>, ConditionSyntaxError> {
        let Some(Token::Compare(op)) = self.peek()? else {
            return Ok(None);
        };
        self.lookahead = None;
        Ok(Some(op))
    }

    fn take_additive(&mut self) -> Result<Option<ArithOp>, ConditionSyntaxError> {
        let Some(Token::Arith(op @ (ArithOp::Add | ArithOp::Sub))) = self.peek()? else {
            return Ok(None);
        };
        self.lookahead = None;
        Ok(Some(op))
    }

    fn take_multiplicative(&mut self) -> Result<Option<ArithOp>, ConditionSyntaxError> {
        let Some(Token::Arith(op @ (ArithOp::Mul | ArithOp::Div | ArithOp::Rem))) = self.peek()?
        else {
            return Ok(None);
        };
        self.lookahead = None;
        Ok(Some(op))
    }

    /// `or := and ( "||" and )*`
    fn parse_or(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let mut left = self.parse_and()?;
        while self.take_if(Token::Or)? {
            let right = self.parse_and()?;
            left = Condition::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// `and := comparison ( "&&" comparison )*`
    fn parse_and(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let mut left = self.parse_comparison()?;
        while self.take_if(Token::And)? {
            let right = self.parse_comparison()?;
            left = Condition::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// `comparison := additive [ op additive ]`, refusing a second comparison operator.
    fn parse_comparison(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let left = self.parse_additive()?;
        let Some(op) = self.take_comparison()? else {
            return Ok(left);
        };
        let right = self.parse_additive()?;
        if self.take_comparison()?.is_some() {
            return Err(ConditionSyntaxError::ChainedComparison);
        }
        Ok(Condition::Compare {
            op,
            left: Box::new(left),
            right: Box::new(right),
        })
    }

    /// `additive := multiplicative ( ( "+" | "-" ) multiplicative )*`
    fn parse_additive(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let mut left = self.parse_multiplicative()?;
        while let Some(op) = self.take_additive()? {
            let right = self.parse_multiplicative()?;
            left = Condition::Arith {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    /// `multiplicative := unary ( ( "*" | "/" | "%" ) unary )*`
    fn parse_multiplicative(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let mut left = self.parse_unary()?;
        while let Some(op) = self.take_multiplicative()? {
            let right = self.parse_unary()?;
            left = Condition::Arith {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    /// `match_expr := "match" NAME "case" variant ( "|" variant )*` (matching `md-tmpl`).
    fn parse_match_expr(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        let param = match self.advance()? {
            Some(Token::Name(name)) if name != KW_CASE && name != KW_MATCH => name,
            Some(tok) => return Err(ConditionSyntaxError::UnexpectedToken(tok.to_string())),
            None => return Err(ConditionSyntaxError::UnexpectedEnd),
        };
        match self.advance()? {
            Some(Token::Name(KW_CASE)) => {}
            Some(tok) => return Err(ConditionSyntaxError::UnexpectedToken(tok.to_string())),
            None => return Err(ConditionSyntaxError::UnexpectedEnd),
        }

        let mut variants = Vec::new();
        let (first, mut rest) = lex_match_variant(self.lexer.rest)?;
        variants.push(first);
        loop {
            let trimmed = rest.trim_start();
            // Single `|` separates case patterns; `||` ends the match expression as logical OR.
            if !trimmed.starts_with(OR)
                && let Some(after_bar) = trimmed.strip_prefix(CASE_ALT)
            {
                let (next_var, tail) = lex_match_variant(after_bar)?;
                variants.push(next_var);
                rest = tail;
            } else {
                break;
            }
        }
        self.lexer.rest = rest;
        self.lexer.expect_operand = false;
        Ok(Condition::Match { param, variants })
    }

    /// `unary := "!" unary | "(" or ")" | match_expr | NAME | LITERAL`
    fn parse_unary(&mut self) -> Result<Condition<'a>, ConditionSyntaxError> {
        match self.advance()? {
            Some(Token::Not) => {
                let inner = self.parse_unary()?;
                Ok(Condition::Not(Box::new(inner)))
            }
            Some(Token::Open) => {
                let inner = self.parse_or()?;
                if !self.take_if(Token::Close)? {
                    return Err(ConditionSyntaxError::UnclosedParenthesis);
                }
                Ok(inner)
            }
            Some(Token::Name(KW_MATCH)) => self.parse_match_expr(),
            Some(Token::Name("not")) => {
                Err(ConditionSyntaxError::UnexpectedToken("not".to_owned()))
            }
            Some(Token::Name(name)) => Ok(Condition::Param(name)),
            Some(Token::Literal(literal)) => Ok(Condition::Literal(literal)),
            Some(
                other @ (Token::And
                | Token::Or
                | Token::Close
                | Token::Compare(_)
                | Token::Arith(_)),
            ) => Err(ConditionSyntaxError::UnexpectedToken(other.to_string())),
            None => Err(ConditionSyntaxError::UnexpectedEnd),
        }
    }
}
