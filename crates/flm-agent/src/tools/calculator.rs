//! Safe mathematical expression evaluation tool.
//!
//! Provides recursive-descent parsing and evaluation of math expressions
//! without dynamic evaluation, shell execution, or unsafe code.

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed arguments for the calculator tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CalculatorArgs {
    /// The mathematical expression to evaluate, e.g. '3 * (4 + 5)' or 'sqrt(16) + sin(pi / 2)'
    #[serde(alias = "expr", alias = "formula")]
    pub expression: String,
}

/// Strongly typed result for the calculator tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalculatorResult<'a> {
    /// Original evaluated expression.
    pub expression: &'a str,
    /// Numerical floating point result.
    pub result: f64,
    /// Clean string formatted representation.
    pub formatted: String,
}

/// Built-in tool for safe mathematical expression evaluation.
#[derive(Debug, Clone)]
pub struct CalculatorTool {
    spec: ToolSpec,
}

impl CalculatorTool {
    /// Creates a new `CalculatorTool` instance.
    #[must_use]
    pub fn new() -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_calculator_description());

        Self { spec }
    }
}

crate::impl_rust_tool_for!(
    CalculatorTool,
    CalculatorArgs,
    crate::names::TOOL_NAME_CALCULATOR,
    "Evaluate mathematical expressions safely.",
    crate::prompts::render_tool_calculator_description
);

impl Default for CalculatorTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for CalculatorTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            CalculatorArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required 'expression' string argument: {err}"),
            })?;

        let expr = &parsed_args.expression;
        let result = evaluate_expression(expr).map_err(|msg| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: msg,
        })?;

        let formatted = if (result.fract()).abs() < 1e-10 && result.abs() < 1e15 {
            let int_val = result.trunc();
            format!("{int_val:.0}")
        } else {
            format!("{result:.10}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned()
        };

        let res = CalculatorResult {
            expression: expr,
            result,
            formatted,
        };
        serde_json::to_value(&res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing calculator result: {err}"),
        })
    }
}

/// Evaluates a mathematical expression string and returns the computed `f64`.
///
/// # Errors
///
/// Returns an error string describing syntax errors, division by zero, or invalid arguments.
pub fn evaluate_expression(expr: &str) -> Result<f64, String> {
    let tokens = tokenize(expr)?;
    let mut parser = ExprParser::new(tokens);
    let val = parser.parse_expression()?;

    if !parser.is_eof() {
        return Err(format!(
            "unexpected token after expression: {:?}",
            parser.peek()
        ));
    }

    if val.is_nan() {
        return Err("result is not a number (NaN)".to_owned());
    }
    if val.is_infinite() {
        return Err("result evaluated to infinity (overflow)".to_owned());
    }

    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize_number(chars: &[char], start_idx: usize) -> Result<(f64, usize), String> {
    let mut idx = start_idx;
    let mut has_dot = chars.get(idx) == Some(&'.');
    idx = idx.saturating_add(1);

    while idx < chars.len() {
        let Some(&next_ch) = chars.get(idx) else {
            break;
        };
        if next_ch.is_ascii_digit() {
            idx = idx.saturating_add(1);
        } else if next_ch == '.' && !has_dot {
            has_dot = true;
            idx = idx.saturating_add(1);
        } else {
            break;
        }
    }

    let num_slice = chars
        .get(start_idx..idx)
        .ok_or_else(|| "out of bounds reading number".to_owned())?;
    let num_str: String = num_slice.iter().collect();
    let num = num_str
        .parse::<f64>()
        .map_err(|e| format!("invalid number literal '{num_str}': {e}"))?;

    Ok((num, idx))
}

fn tokenize_ident(chars: &[char], start_idx: usize) -> Result<(String, usize), String> {
    let mut idx = start_idx.saturating_add(1);

    while idx < chars.len() {
        let Some(&next_ch) = chars.get(idx) else {
            break;
        };
        if next_ch.is_alphanumeric() || next_ch == '_' {
            idx = idx.saturating_add(1);
        } else {
            break;
        }
    }

    let ident_slice = chars
        .get(start_idx..idx)
        .ok_or_else(|| "out of bounds reading identifier".to_owned())?;
    let ident_str: String = ident_slice.iter().collect();

    Ok((ident_str.to_ascii_lowercase(), idx))
}

const fn match_single_char_token(ch: char) -> Option<Token> {
    match ch {
        '+' => Some(Token::Plus),
        '-' => Some(Token::Minus),
        '*' => Some(Token::Star),
        '/' => Some(Token::Slash),
        '%' => Some(Token::Percent),
        '^' => Some(Token::Caret),
        '(' => Some(Token::LParen),
        ')' => Some(Token::RParen),
        ',' => Some(Token::Comma),
        _ => None,
    }
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut idx = 0;

    while idx < len {
        let Some(&ch) = chars.get(idx) else {
            break;
        };

        if ch.is_whitespace() {
            idx = idx.saturating_add(1);
            continue;
        }

        if ch == '*' && chars.get(idx.saturating_add(1)) == Some(&'*') {
            tokens.push(Token::StarStar);
            idx = idx.saturating_add(2);
        } else if ch == '/' && chars.get(idx.saturating_add(1)) == Some(&'/') {
            tokens.push(Token::SlashSlash);
            idx = idx.saturating_add(2);
        } else if let Some(tok) = match_single_char_token(ch) {
            tokens.push(tok);
            idx = idx.saturating_add(1);
        } else if ch.is_ascii_digit() || ch == '.' {
            let (num, next_idx) = tokenize_number(&chars, idx)?;
            tokens.push(Token::Number(num));
            idx = next_idx;
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let (ident, next_idx) = tokenize_ident(&chars, idx)?;
            tokens.push(Token::Ident(ident));
            idx = next_idx;
        } else {
            return Err(format!("unexpected character '{ch}' in expression"));
        }
    }

    Ok(tokens)
}

struct ExprParser {
    tokens: Vec<Token>,
    pos: usize,
}

impl ExprParser {
    const fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn consume(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens.get(self.pos).cloned();
            self.pos = self.pos.saturating_add(1);
            tok
        } else {
            None
        }
    }

    fn parse_expression(&mut self) -> Result<f64, String> {
        let mut left = self.parse_term()?;

        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::Plus));
                    let right = self.parse_term()?;
                    left += right;
                }
                Token::Minus => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::Minus));
                    let right = self.parse_term()?;
                    left -= right;
                }
                _ => break,
            }
        }

        Ok(left)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut left = self.parse_power()?;

        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::Star));
                    let right = self.parse_power()?;
                    left *= right;
                }
                Token::Slash => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::Slash));
                    let right = self.parse_power()?;
                    if right.abs() < 1e-15 {
                        return Err("division by zero".to_owned());
                    }
                    left /= right;
                }
                Token::SlashSlash => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::SlashSlash));
                    let right = self.parse_power()?;
                    if right.abs() < 1e-15 {
                        return Err("division by zero".to_owned());
                    }
                    left = (left / right).floor();
                }
                Token::Percent => {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::Percent));
                    let right = self.parse_power()?;
                    if right.abs() < 1e-15 {
                        return Err("modulo by zero".to_owned());
                    }
                    left %= right;
                }
                _ => break,
            }
        }

        Ok(left)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_factor()?;

        if matches!(self.peek(), Some(Token::Caret | Token::StarStar)) {
            let prev = self.consume();
            debug_assert!(matches!(prev, Some(Token::Caret | Token::StarStar)));
            let exp = self.parse_power()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Token::Plus) => {
                let prev = self.consume();
                debug_assert_eq!(prev, Some(Token::Plus));
                self.parse_factor()
            }
            Some(Token::Minus) => {
                let prev = self.consume();
                debug_assert_eq!(prev, Some(Token::Minus));
                let val = self.parse_factor()?;
                Ok(-val)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.consume() {
            Some(Token::Number(n)) => Ok(n),
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    let prev = self.consume();
                    debug_assert_eq!(prev, Some(Token::LParen));
                    let mut args = Vec::new();
                    if self.peek() != Some(&Token::RParen) {
                        args.push(self.parse_expression()?);
                        while matches!(self.peek(), Some(Token::Comma)) {
                            let prev_comma = self.consume();
                            debug_assert_eq!(prev_comma, Some(Token::Comma));
                            args.push(self.parse_expression()?);
                        }
                    }
                    let closing = self.consume();
                    if closing != Some(Token::RParen) {
                        return Err(format!(
                            "expected ')' after function arguments for '{name}'"
                        ));
                    }
                    evaluate_function(&name, &args)
                } else {
                    evaluate_constant(&name)
                }
            }
            Some(Token::LParen) => {
                let val = self.parse_expression()?;
                let closing = self.consume();
                if closing != Some(Token::RParen) {
                    return Err("mismatched parentheses: expected ')'".to_owned());
                }
                Ok(val)
            }
            Some(other) => Err(format!("unexpected token '{other:?}'")),
            None => Err("unexpected end of expression".to_owned()),
        }
    }
}

fn evaluate_constant(name: &str) -> Result<f64, String> {
    match name {
        "pi" => Ok(std::f64::consts::PI),
        "e" => Ok(std::f64::consts::E),
        "tau" => Ok(std::f64::consts::TAU),
        _ => Err(format!("unknown constant or variable: '{name}'")),
    }
}

fn evaluate_function(name: &str, args: &[f64]) -> Result<f64, String> {
    if let Some(res) = evaluate_unary_math_func(name, args)? {
        return Ok(res);
    }
    if let Some(res) = evaluate_trig_func(name, args)? {
        return Ok(res);
    }
    evaluate_multi_arg_func(name, args)
}

fn evaluate_unary_math_func(name: &str, args: &[f64]) -> Result<Option<f64>, String> {
    let res = match name {
        "sqrt" => {
            let x = require_one_arg(name, args)?;
            if x < 0.0 {
                return Err(format!(
                    "sqrt: cannot compute square root of negative number ({x})"
                ));
            }
            Some(x.sqrt())
        }
        "abs" => {
            let x = require_one_arg(name, args)?;
            Some(x.abs())
        }
        "ceil" => {
            let x = require_one_arg(name, args)?;
            Some(x.ceil())
        }
        "floor" => {
            let x = require_one_arg(name, args)?;
            Some(x.floor())
        }
        "round" => {
            let x = require_one_arg(name, args)?;
            Some(x.round())
        }
        "ln" => {
            let x = require_one_arg(name, args)?;
            if x <= 0.0 {
                return Err(format!(
                    "ln: cannot compute logarithm of non-positive number ({x})"
                ));
            }
            Some(x.ln())
        }
        "log10" => {
            let x = require_one_arg(name, args)?;
            if x <= 0.0 {
                return Err(format!(
                    "log10: cannot compute logarithm of non-positive number ({x})"
                ));
            }
            Some(x.log10())
        }
        "log2" => {
            let x = require_one_arg(name, args)?;
            if x <= 0.0 {
                return Err(format!(
                    "log2: cannot compute logarithm of non-positive number ({x})"
                ));
            }
            Some(x.log2())
        }
        "exp" => {
            let x = require_one_arg(name, args)?;
            Some(x.exp())
        }
        _ => None,
    };
    Ok(res)
}

fn evaluate_trig_func(name: &str, args: &[f64]) -> Result<Option<f64>, String> {
    let res = match name {
        "sin" => {
            let x = require_one_arg(name, args)?;
            Some(x.sin())
        }
        "cos" => {
            let x = require_one_arg(name, args)?;
            Some(x.cos())
        }
        "tan" => {
            let x = require_one_arg(name, args)?;
            Some(x.tan())
        }
        "asin" => {
            let x = require_one_arg(name, args)?;
            if !(-1.0..=1.0).contains(&x) {
                return Err(format!("asin: argument {x} out of range [-1, 1]"));
            }
            Some(x.asin())
        }
        "acos" => {
            let x = require_one_arg(name, args)?;
            if !(-1.0..=1.0).contains(&x) {
                return Err(format!("acos: argument {x} out of range [-1, 1]"));
            }
            Some(x.acos())
        }
        "atan" => {
            let x = require_one_arg(name, args)?;
            Some(x.atan())
        }
        _ => None,
    };
    Ok(res)
}

fn evaluate_multi_arg_func(name: &str, args: &[f64]) -> Result<f64, String> {
    match name {
        "pow" => {
            if args.len() != 2 {
                return Err(format!(
                    "pow expects exactly 2 arguments, got {}",
                    args.len()
                ));
            }
            let base = *args.first().unwrap_or(&0.0);
            let exp = *args.get(1).unwrap_or(&0.0);
            Ok(base.powf(exp))
        }
        "min" => {
            if args.is_empty() {
                return Err("min requires at least 1 argument".to_owned());
            }
            let mut min_val = f64::INFINITY;
            for &val in args {
                if val < min_val {
                    min_val = val;
                }
            }
            Ok(min_val)
        }
        "max" => {
            if args.is_empty() {
                return Err("max requires at least 1 argument".to_owned());
            }
            let mut max_val = f64::NEG_INFINITY;
            for &val in args {
                if val > max_val {
                    max_val = val;
                }
            }
            Ok(max_val)
        }
        _ => Err(format!("unknown function '{name}'")),
    }
}

fn require_one_arg(name: &str, args: &[f64]) -> Result<f64, String> {
    if args.len() == 1 {
        Ok(*args.first().unwrap_or(&0.0))
    } else {
        Err(format!(
            "{name} expects exactly 1 argument, got {}",
            args.len()
        ))
    }
}

#[cfg(test)]
mod scalar_coercion_tests {
    use super::*;

    #[test]
    fn test_calculator_validates_and_executes_unquoted_xml_numeric_expression() {
        let tool = CalculatorTool::new();
        let raw_numeric_args: serde_json::Value =
            serde_json::from_str(r#"{"expression": 42}"#).expect("valid json");
        tool.spec()
            .validate_args(&raw_numeric_args)
            .expect("numeric scalar must coerce to string schema property");
        let normalized = tool.spec().normalize_arg_aliases(&raw_numeric_args);
        let out = tool
            .execute_sync(&normalized)
            .expect("calculator execution must succeed");
        assert_eq!(
            out.get("formatted").and_then(serde_json::Value::as_str),
            Some("42")
        );
    }

    #[test]
    fn test_calculator_supports_python_double_star_and_floor_div() {
        assert_eq!(evaluate_expression("2 ** 10"), Ok(1024.0));
        assert_eq!(evaluate_expression("2 ** 3 ** 2"), Ok(512.0));
        assert_eq!(evaluate_expression("17 // 5 + 2 ** 4"), Ok(19.0));
        assert!(evaluate_expression("10 // 0").is_err());
    }
}
