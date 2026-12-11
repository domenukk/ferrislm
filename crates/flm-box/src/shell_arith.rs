//! POSIX shell integer arithmetic evaluator (`$(( ... ))`).
//!
//! Supports `+`, `-`, `*`, `/`, `%`, comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`),
//! logical (`&&`, `||`, `!`), bitwise (`&`, `|`, `^`, `<<`, `>>`, `~`), ternary (`? :`),
//! parentheses, prefix/postfix `++`/`--`, and variable assignments (`=`, `+=`, `-=`, `*=`, `/=`).

use crate::vfs::BoxEnv;

const HEX_RADIX: u32 = 16;
const MAX_SHIFT_BITS: i64 = 63;
const OP_ASSIGN: &str = "=";
const OP_ADD_ASSIGN: &str = "+=";
const OP_SUB_ASSIGN: &str = "-=";
const OP_MUL_ASSIGN: &str = "*=";
const OP_DIV_ASSIGN: &str = "/=";
const OP_INC: &str = "++";
const OP_DEC: &str = "--";
const OP_EQ: &str = "==";
const OP_NE: &str = "!=";
const OP_LE: &str = "<=";
const OP_GE: &str = ">=";
const OP_LT: &str = "<";
const OP_GT: &str = ">";
const OP_AND: &str = "&&";
const OP_OR: &str = "||";
const OP_SHL: &str = "<<";
const OP_SHR: &str = ">>";
const OP_BIT_OR: &str = "|";
const OP_BIT_XOR: &str = "^";
const OP_BIT_AND: &str = "&";
const OP_ADD: &str = "+";
const OP_SUB: &str = "-";
const OP_MUL: &str = "*";
const OP_DIV: &str = "/";
const OP_REM: &str = "%";
const OP_NOT: &str = "!";
const OP_BIT_NOT: &str = "~";
const OP_QUESTION: &str = "?";
const OP_COLON: &str = ":";

/// Evaluates a POSIX integer arithmetic expression (`$(( ... ))`), updating `env` on variable assignments.
pub fn evaluate_shell_arithmetic(expr: &str, env: &mut BoxEnv) -> i64 {
    let tokens = tokenize_arith(expr);
    let mut parser = ArithParser {
        tokens: &tokens,
        pos: 0,
        env,
    };
    parser.parse_assignment()
}

fn read_env_i64(env: &BoxEnv, name: &str) -> i64 {
    let Some(raw) = env.get_var(name) else {
        return 0;
    };
    match raw.trim().parse::<i64>() {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(?err, var = name, "failed to parse env var as i64 in arith");
            0
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ArithToken {
    Num(i64),
    Ident(String),
    Op(String),
    LParen,
    RParen,
}

fn tokenize_arith(expr: &str) -> Vec<ArithToken> {
    let mut out = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch.is_whitespace() || ch == '$' {
            i += 1;
            continue;
        }
        if ch == '(' {
            out.push(ArithToken::LParen);
            i += 1;
            continue;
        }
        if ch == ')' {
            out.push(ArithToken::RParen);
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() {
            let mut end = i;
            if ch == '0' && matches!(chars.get(i + 1), Some('x' | 'X')) {
                end += 2;
                while chars.get(end).is_some_and(char::is_ascii_hexdigit) {
                    end += 1;
                }
                let hex_s: String = chars.get(i + 2..end).unwrap_or(&[]).iter().collect();
                let val = match i64::from_str_radix(&hex_s, HEX_RADIX) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::trace!(?err, hex = %hex_s, "failed to parse hex in arith");
                        0
                    }
                };
                out.push(ArithToken::Num(val));
            } else {
                while chars.get(end).is_some_and(char::is_ascii_digit) {
                    end += 1;
                }
                let num_s: String = chars.get(i..end).unwrap_or(&[]).iter().collect();
                let val = match num_s.parse::<i64>() {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::trace!(?err, num = %num_s, "failed to parse int in arith");
                        0
                    }
                };
                out.push(ArithToken::Num(val));
            }
            i = end;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut end = i + 1;
            while chars
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
            {
                end += 1;
            }
            let ident: String = chars.get(i..end).unwrap_or(&[]).iter().collect();
            out.push(ArithToken::Ident(ident));
            i = end;
            continue;
        }
        if let Some(&next_ch) = chars.get(i + 1) {
            let two: String = [ch, next_ch].iter().collect();
            if matches!(
                two.as_str(),
                OP_EQ
                    | OP_NE
                    | OP_LE
                    | OP_GE
                    | OP_AND
                    | OP_OR
                    | OP_SHL
                    | OP_SHR
                    | OP_ADD_ASSIGN
                    | OP_SUB_ASSIGN
                    | OP_MUL_ASSIGN
                    | OP_DIV_ASSIGN
                    | OP_INC
                    | OP_DEC
            ) {
                out.push(ArithToken::Op(two));
                i += 2;
                continue;
            }
        }
        out.push(ArithToken::Op(ch.to_string()));
        i += 1;
    }
    out
}

struct ArithParser<'a> {
    tokens: &'a [ArithToken],
    pos: usize,
    env: &'a mut BoxEnv,
}

impl ArithParser<'_> {
    fn peek(&self) -> Option<&ArithToken> {
        self.tokens.get(self.pos)
    }

    fn eat_op(&mut self, expected: &str) -> bool {
        if let Some(ArithToken::Op(op)) = self.peek()
            && op == expected
        {
            self.pos += 1;
            return true;
        }
        false
    }

    fn parse_assignment(&mut self) -> i64 {
        if let Some(ArithToken::Ident(name)) = self.tokens.get(self.pos).cloned()
            && let Some(ArithToken::Op(op)) = self.tokens.get(self.pos + 1).cloned()
            && matches!(
                op.as_str(),
                OP_ASSIGN | OP_ADD_ASSIGN | OP_SUB_ASSIGN | OP_MUL_ASSIGN | OP_DIV_ASSIGN
            )
        {
            self.pos += 2;
            let rhs = self.parse_assignment();
            let cur = read_env_i64(self.env, &name);
            let next_val = match op.as_str() {
                OP_ADD_ASSIGN => cur.wrapping_add(rhs),
                OP_SUB_ASSIGN => cur.wrapping_sub(rhs),
                OP_MUL_ASSIGN => cur.wrapping_mul(rhs),
                OP_DIV_ASSIGN => {
                    if rhs == 0 {
                        0
                    } else {
                        cur.wrapping_div(rhs)
                    }
                }
                _ => rhs,
            };
            self.env.set_var(&name, &next_val.to_string());
            return next_val;
        }
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> i64 {
        let cond = self.parse_logical_or();
        if self.eat_op(OP_QUESTION) {
            let then_v = self.parse_assignment();
            let _colon = self.eat_op(OP_COLON);
            let else_v = self.parse_ternary();
            if cond != 0 { then_v } else { else_v }
        } else {
            cond
        }
    }

    fn parse_logical_or(&mut self) -> i64 {
        let mut left = self.parse_logical_and();
        while self.eat_op(OP_OR) {
            let right = self.parse_logical_and();
            left = i64::from(left != 0 || right != 0);
        }
        left
    }

    fn parse_logical_and(&mut self) -> i64 {
        let mut left = self.parse_bitwise_or();
        while self.eat_op(OP_AND) {
            let right = self.parse_bitwise_or();
            left = i64::from(left != 0 && right != 0);
        }
        left
    }

    fn parse_bitwise_or(&mut self) -> i64 {
        let mut left = self.parse_bitwise_xor();
        while self.eat_op(OP_BIT_OR) {
            let right = self.parse_bitwise_xor();
            left |= right;
        }
        left
    }

    fn parse_bitwise_xor(&mut self) -> i64 {
        let mut left = self.parse_bitwise_and();
        while self.eat_op(OP_BIT_XOR) {
            let right = self.parse_bitwise_and();
            left ^= right;
        }
        left
    }

    fn parse_bitwise_and(&mut self) -> i64 {
        let mut left = self.parse_equality();
        while self.eat_op(OP_BIT_AND) {
            let right = self.parse_equality();
            left &= right;
        }
        left
    }

    fn parse_equality(&mut self) -> i64 {
        let mut left = self.parse_relational();
        loop {
            if self.eat_op(OP_EQ) {
                let right = self.parse_relational();
                left = i64::from(left == right);
            } else if self.eat_op(OP_NE) {
                let right = self.parse_relational();
                left = i64::from(left != right);
            } else {
                break;
            }
        }
        left
    }

    fn parse_relational(&mut self) -> i64 {
        let mut left = self.parse_shift();
        loop {
            if self.eat_op(OP_LE) {
                let right = self.parse_shift();
                left = i64::from(left <= right);
            } else if self.eat_op(OP_GE) {
                let right = self.parse_shift();
                left = i64::from(left >= right);
            } else if self.eat_op(OP_LT) {
                let right = self.parse_shift();
                left = i64::from(left < right);
            } else if self.eat_op(OP_GT) {
                let right = self.parse_shift();
                left = i64::from(left > right);
            } else {
                break;
            }
        }
        left
    }

    fn parse_shift(&mut self) -> i64 {
        let mut left = self.parse_additive();
        loop {
            if self.eat_op(OP_SHL) {
                let right = self.parse_additive();
                let bits = match u32::try_from(right.clamp(0, MAX_SHIFT_BITS)) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::trace!(?err, "failed to convert shift bits to u32");
                        0
                    }
                };
                left = left.wrapping_shl(bits);
            } else if self.eat_op(OP_SHR) {
                let right = self.parse_additive();
                let bits = match u32::try_from(right.clamp(0, MAX_SHIFT_BITS)) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::trace!(?err, "failed to convert shift bits to u32");
                        0
                    }
                };
                left = left.wrapping_shr(bits);
            } else {
                break;
            }
        }
        left
    }

    fn parse_additive(&mut self) -> i64 {
        let mut left = self.parse_multiplicative();
        loop {
            if self.eat_op(OP_ADD) {
                let right = self.parse_multiplicative();
                left = left.wrapping_add(right);
            } else if self.eat_op(OP_SUB) {
                let right = self.parse_multiplicative();
                left = left.wrapping_sub(right);
            } else {
                break;
            }
        }
        left
    }

    fn parse_multiplicative(&mut self) -> i64 {
        let mut left = self.parse_unary();
        loop {
            if self.eat_op(OP_MUL) {
                let right = self.parse_unary();
                left = left.wrapping_mul(right);
            } else if self.eat_op(OP_DIV) {
                let right = self.parse_unary();
                left = if right == 0 {
                    0
                } else {
                    left.wrapping_div(right)
                };
            } else if self.eat_op(OP_REM) {
                let right = self.parse_unary();
                left = if right == 0 {
                    0
                } else {
                    left.wrapping_rem(right)
                };
            } else {
                break;
            }
        }
        left
    }

    fn parse_unary(&mut self) -> i64 {
        if self.eat_op(OP_ADD) {
            return self.parse_unary();
        }
        if self.eat_op(OP_SUB) {
            return self.parse_unary().wrapping_neg();
        }
        if self.eat_op(OP_NOT) {
            return i64::from(self.parse_unary() == 0);
        }
        if self.eat_op(OP_BIT_NOT) {
            return !self.parse_unary();
        }
        if self.eat_op(OP_INC)
            && let Some(ArithToken::Ident(name)) = self.peek().cloned()
        {
            self.pos += 1;
            let v = read_env_i64(self.env, &name).wrapping_add(1);
            self.env.set_var(&name, &v.to_string());
            return v;
        }
        if self.eat_op(OP_DEC)
            && let Some(ArithToken::Ident(name)) = self.peek().cloned()
        {
            self.pos += 1;
            let v = read_env_i64(self.env, &name).wrapping_sub(1);
            self.env.set_var(&name, &v.to_string());
            return v;
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> i64 {
        match self.peek().cloned() {
            Some(ArithToken::Num(n)) => {
                self.pos += 1;
                n
            }
            Some(ArithToken::Ident(name)) => {
                self.pos += 1;
                let cur = read_env_i64(self.env, &name);
                if self.eat_op(OP_INC) {
                    self.env.set_var(&name, &cur.wrapping_add(1).to_string());
                } else if self.eat_op(OP_DEC) {
                    self.env.set_var(&name, &cur.wrapping_sub(1).to_string());
                }
                cur
            }
            Some(ArithToken::LParen) => {
                self.pos += 1;
                let val = self.parse_assignment();
                if matches!(self.peek(), Some(ArithToken::RParen)) {
                    self.pos += 1;
                }
                val
            }
            _ => 0,
        }
    }
}
