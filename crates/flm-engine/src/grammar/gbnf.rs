//! GBNF (GGML BNF) grammar parser, AST representation, and automaton IR (`L143.C.1`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Maximum allowed repetition expansion threshold (`2000`) matching upstream `llama.cpp`.
pub const MAX_REPETITION_THRESHOLD: u64 = 2000;

/// Grammar element type matching upstream `llama_gretype` (`L143.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GbnfElementType {
    /// End of rule definition.
    End = 0,
    /// Alternate rule definition separator (`|`).
    Alt = 1,
    /// Reference to another rule by symbol ID.
    RuleRef = 2,
    /// Terminal character code point.
    Char = 3,
    /// Inverse character code point (`[^...]`).
    CharNot = 4,
    /// Inclusive range upper bound (`[a-z]`).
    CharRngUpper = 5,
    /// Alternate character in character class (`[ab]`).
    CharAlt = 6,
    /// Any character (`.`).
    CharAny = 7,
    /// Explicit token ID element (`<[id]>`).
    Token = 8,
    /// Inverted token ID element (`!<[id]>`).
    TokenNot = 9,
}

/// Grammar element representation (`L143.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GbnfElement {
    /// Element type discriminator.
    pub element_type: GbnfElementType,
    /// Character code point, rule ID, or token ID.
    pub value: u32,
}

impl GbnfElement {
    /// Construct a terminal or structural grammar element.
    #[must_use]
    pub const fn new(element_type: GbnfElementType, value: u32) -> Self {
        Self {
            element_type,
            value,
        }
    }
}

/// Sequence of grammar elements forming a rule body.
pub type GbnfRule = Vec<GbnfElement>;

/// GBNF parse error variants (`L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GbnfParseError {
    /// Unexpected end of input while parsing grammar.
    #[error("unexpected end of input")]
    UnexpectedEof,
    /// Expecting a rule name identifier.
    #[error("expecting name at '{pos}'")]
    ExpectingName {
        /// Location text near error.
        pos: String,
    },
    /// Expecting an integer literal.
    #[error("expecting integer at '{pos}'")]
    ExpectingInteger {
        /// Location text near error.
        pos: String,
    },
    /// Expecting `::=` separator.
    #[error("expecting ::= at '{pos}'")]
    ExpectingAssign {
        /// Location text near error.
        pos: String,
    },
    /// Expecting newline or EOF after rule definition.
    #[error("expecting newline or end at '{pos}'")]
    ExpectingNewlineOrEnd {
        /// Location text near error.
        pos: String,
    },
    /// Expecting closing parenthesis `)`.
    #[error("expecting ')' at '{pos}'")]
    ExpectingCloseParen {
        /// Location text near error.
        pos: String,
    },
    /// Expecting closing bracket `]`.
    #[error("expecting ']' at '{pos}'")]
    ExpectingCloseBracket {
        /// Location text near error.
        pos: String,
    },
    /// Expecting closing angle bracket `>`.
    #[error("expecting '>' at '{pos}'")]
    ExpectingCloseAngle {
        /// Location text near error.
        pos: String,
    },
    /// Expecting closing brace `}`.
    #[error("expecting '}}' at '{pos}'")]
    ExpectingCloseBrace {
        /// Location text near error.
        pos: String,
    },
    /// Expecting comma separator `,`.
    #[error("expecting ',' at '{pos}'")]
    ExpectingComma {
        /// Location text near error.
        pos: String,
    },
    /// Expecting preceding grammar item for repetition modifier.
    #[error("expecting preceding item to */+/?/{{ at '{pos}'")]
    ExpectingPrecedingItem {
        /// Location text near error.
        pos: String,
    },
    /// Unknown escape character.
    #[error("unknown escape at '{pos}'")]
    UnknownEscape {
        /// Location text near error.
        pos: String,
    },
    /// Expecting hex digit sequence.
    #[error("expecting {size} hex chars at '{pos}'")]
    ExpectingHexChars {
        /// Required number of hex characters.
        size: usize,
        /// Location text near error.
        pos: String,
    },
    /// Number of repetitions exceeds threshold limit.
    #[error("number of repetitions exceeds sane defaults, please reduce the number of repetitions")]
    RepetitionsExceedThreshold,
    /// Rule complexity exceeds threshold limit.
    #[error(
        "number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity"
    )]
    RuleComplexityExceedsThreshold,
    /// Rule is undefined or empty.
    #[error("Undefined rule")]
    UndefinedRule,
    /// Referenced rule identifier is not defined.
    #[error("Undefined rule identifier '{name}'")]
    UndefinedRuleIdentifier {
        /// Name of the missing rule identifier.
        name: String,
    },
    /// Root symbol is missing from grammar.
    #[error("grammar does not contain a '{root}' symbol")]
    MissingRootSymbol {
        /// Missing root symbol name.
        root: String,
    },
    /// Left recursion detected in rule.
    #[error("unsupported grammar, left recursion detected for nonterminal at index {rule_index}")]
    LeftRecursionDetected {
        /// Rule index where left recursion cycle was detected.
        rule_index: usize,
    },
}

/// Parsed GBNF grammar specification with rule table and symbol mapping (`L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GbnfGrammar {
    /// Map from rule identifier string to sequential rule index.
    pub symbol_ids: BTreeMap<String, u32>,
    /// Flattened rule element definitions indexed by rule index.
    pub rules: Vec<GbnfRule>,
}

impl GbnfGrammar {
    /// Construct an empty grammar specification.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a GBNF grammar text into compiled rules and symbol mapping (`L143.C.1`).
    ///
    /// # Errors
    /// Returns [`GbnfParseError`] if grammar syntax is invalid or left-recursive.
    pub fn parse_gbnf(src: &str) -> Result<Self, GbnfParseError> {
        let mut grammar = Self::default();
        grammar.parse(src)?;
        Ok(grammar)
    }

    /// Parse GBNF text into this grammar instance.
    ///
    /// # Errors
    /// Returns [`GbnfParseError`] if grammar syntax is invalid or left-recursive.
    pub fn parse(&mut self, src: &str) -> Result<(), GbnfParseError> {
        let chars: Vec<char> = src.chars().collect();
        let mut pos = 0usize;
        pos = parse_space(&chars, pos, true);
        while pos < chars.len() {
            pos = self.parse_rule(&chars, pos)?;
        }
        self.validate()
    }

    fn get_symbol_id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.symbol_ids.get(name) {
            id
        } else {
            let next_id = match u32::try_from(self.symbol_ids.len()) {
                Ok(id) => id,
                Err(err) => {
                    tracing::warn!(error = %err, "symbol table length exceeds u32 limit");
                    0
                }
            };
            self.symbol_ids.insert(name.to_owned(), next_id);
            next_id
        }
    }

    fn generate_symbol_id(&mut self, base_name: &str) -> u32 {
        let next_id = match u32::try_from(self.symbol_ids.len()) {
            Ok(id) => id,
            Err(err) => {
                tracing::warn!(error = %err, "symbol table length overflow");
                0
            }
        };
        let name = format!("{base_name}_{next_id}");
        self.symbol_ids.insert(name, next_id);
        next_id
    }

    fn add_rule(&mut self, rule_id: u32, rule: GbnfRule) {
        let idx = rule_id as usize;
        if self.rules.len() <= idx {
            self.rules.resize(idx.saturating_add(1), Vec::new());
        }
        if let Some(slot) = self.rules.get_mut(idx) {
            *slot = rule;
        }
    }

    fn parse_rule(&mut self, chars: &[char], src_pos: usize) -> Result<usize, GbnfParseError> {
        let (name_end, name) = parse_name(chars, src_pos)?;
        let mut pos = parse_space(chars, name_end, false);
        let rule_id = self.get_symbol_id(&name);

        if pos.saturating_add(2) >= chars.len()
            || chars.get(pos).copied() != Some(':')
            || chars.get(pos.saturating_add(1)).copied() != Some(':')
            || chars.get(pos.saturating_add(2)).copied() != Some('=')
        {
            let snippet: String = chars.iter().skip(pos).take(10).collect();
            return Err(GbnfParseError::ExpectingAssign { pos: snippet });
        }
        pos = parse_space(chars, pos.saturating_add(3), true);
        pos = self.parse_alternates(chars, pos, &name, rule_id, false)?;

        if let Some(&ch) = chars.get(pos) {
            if ch == '\r' {
                pos = pos.saturating_add(1);
                if chars.get(pos).copied() == Some('\n') {
                    pos = pos.saturating_add(1);
                }
            } else if ch == '\n' {
                pos = pos.saturating_add(1);
            } else {
                let snippet: String = chars.iter().skip(pos).take(10).collect();
                return Err(GbnfParseError::ExpectingNewlineOrEnd { pos: snippet });
            }
        }
        Ok(parse_space(chars, pos, true))
    }

    fn parse_alternates(
        &mut self,
        chars: &[char],
        src_pos: usize,
        rule_name: &str,
        rule_id: u32,
        is_nested: bool,
    ) -> Result<usize, GbnfParseError> {
        let mut rule = GbnfRule::new();
        let mut pos = self.parse_sequence(chars, src_pos, rule_name, &mut rule, is_nested)?;
        while chars.get(pos).copied() == Some('|') {
            rule.push(GbnfElement::new(GbnfElementType::Alt, 0));
            pos = parse_space(chars, pos.saturating_add(1), true);
            pos = self.parse_sequence(chars, pos, rule_name, &mut rule, is_nested)?;
        }
        rule.push(GbnfElement::new(GbnfElementType::End, 0));
        self.add_rule(rule_id, rule);
        Ok(pos)
    }

    fn parse_sequence(
        &mut self,
        chars: &[char],
        src_pos: usize,
        rule_name: &str,
        rule: &mut GbnfRule,
        is_nested: bool,
    ) -> Result<usize, GbnfParseError> {
        let mut last_sym_start = rule.len();
        let mut pos = src_pos;
        let mut n_prev_rules = 1u64;

        while let Some(&ch) = chars.get(pos) {
            if ch == '"' {
                pos = pos.saturating_add(1);
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while chars.get(pos).is_some_and(|&c| c != '"') {
                    let (next_pos, codepoint) = parse_char(chars, pos)?;
                    pos = next_pos;
                    rule.push(GbnfElement::new(GbnfElementType::Char, codepoint));
                }
                if pos >= chars.len() {
                    return Err(GbnfParseError::UnexpectedEof);
                }
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
            } else if ch == '[' {
                pos = pos.saturating_add(1);
                let start_type = if chars.get(pos).copied() == Some('^') {
                    pos = pos.saturating_add(1);
                    GbnfElementType::CharNot
                } else {
                    GbnfElementType::Char
                };
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while chars.get(pos).is_some_and(|&c| c != ']') {
                    let (next_pos, codepoint) = parse_char(chars, pos)?;
                    pos = next_pos;
                    let elem_type = if last_sym_start < rule.len() {
                        GbnfElementType::CharAlt
                    } else {
                        start_type
                    };
                    rule.push(GbnfElement::new(elem_type, codepoint));
                    if chars.get(pos).copied() == Some('-')
                        && chars.get(pos.saturating_add(1)).copied() != Some(']')
                    {
                        if pos.saturating_add(1) >= chars.len() {
                            return Err(GbnfParseError::UnexpectedEof);
                        }
                        let (end_pos, end_cp) = parse_char(chars, pos.saturating_add(1))?;
                        pos = end_pos;
                        rule.push(GbnfElement::new(GbnfElementType::CharRngUpper, end_cp));
                    }
                }
                if pos >= chars.len() {
                    return Err(GbnfParseError::UnexpectedEof);
                }
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
            } else if ch == '<' || ch == '!' {
                let mut elem_type = GbnfElementType::Token;
                if ch == '!' {
                    elem_type = GbnfElementType::TokenNot;
                    pos = pos.saturating_add(1);
                }
                let (next_pos, token_id) = parse_token(chars, pos)?;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(GbnfElement::new(elem_type, token_id));
                pos = parse_space(chars, next_pos, is_nested);
            } else if is_word_char(ch) {
                let (next_pos, sym_name) = parse_name(chars, pos)?;
                let ref_id = self.get_symbol_id(&sym_name);
                pos = parse_space(chars, next_pos, is_nested);
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(GbnfElement::new(GbnfElementType::RuleRef, ref_id));
            } else if ch == '(' {
                pos = parse_space(chars, pos.saturating_add(1), true);
                let n_rules_before = self.symbol_ids.len();
                let sub_rule_id = self.generate_symbol_id(rule_name);
                pos = self.parse_alternates(chars, pos, rule_name, sub_rule_id, true)?;
                n_prev_rules = (self.symbol_ids.len().saturating_sub(n_rules_before) as u64).max(1);
                last_sym_start = rule.len();
                rule.push(GbnfElement::new(GbnfElementType::RuleRef, sub_rule_id));
                if chars.get(pos).copied() != Some(')') {
                    let snippet: String = chars.iter().skip(pos).take(10).collect();
                    return Err(GbnfParseError::ExpectingCloseParen { pos: snippet });
                }
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
            } else if ch == '.' {
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(GbnfElement::new(GbnfElementType::CharAny, 0));
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
            } else if ch == '*' {
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
                self.handle_repetitions(
                    &RepetitionParams {
                        min_times: 0,
                        max_times: u64::MAX,
                        last_sym_start,
                        rule_name,
                    },
                    rule,
                    &mut n_prev_rules,
                    chars,
                    pos,
                )?;
            } else if ch == '+' {
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
                self.handle_repetitions(
                    &RepetitionParams {
                        min_times: 1,
                        max_times: u64::MAX,
                        last_sym_start,
                        rule_name,
                    },
                    rule,
                    &mut n_prev_rules,
                    chars,
                    pos,
                )?;
            } else if ch == '?' {
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
                self.handle_repetitions(
                    &RepetitionParams {
                        min_times: 0,
                        max_times: 1,
                        last_sym_start,
                        rule_name,
                    },
                    rule,
                    &mut n_prev_rules,
                    chars,
                    pos,
                )?;
            } else if ch == '{' {
                pos = parse_space(chars, pos.saturating_add(1), is_nested);
                if !chars.get(pos).is_some_and(char::is_ascii_digit) {
                    let snippet: String = chars.iter().skip(pos).take(10).collect();
                    return Err(GbnfParseError::ExpectingInteger { pos: snippet });
                }
                let (int_end, min_times) = parse_int(chars, pos)?;
                pos = parse_space(chars, int_end, is_nested);
                let mut max_times = u64::MAX;

                if chars.get(pos).copied() == Some('}') {
                    max_times = min_times;
                    pos = parse_space(chars, pos.saturating_add(1), is_nested);
                } else if chars.get(pos).copied() == Some(',') {
                    pos = parse_space(chars, pos.saturating_add(1), is_nested);
                    if chars.get(pos).is_some_and(char::is_ascii_digit) {
                        let (end_max, max_v) = parse_int(chars, pos)?;
                        max_times = max_v;
                        pos = parse_space(chars, end_max, is_nested);
                    }
                    if chars.get(pos).copied() != Some('}') {
                        let snippet: String = chars.iter().skip(pos).take(10).collect();
                        return Err(GbnfParseError::ExpectingCloseBrace { pos: snippet });
                    }
                    pos = parse_space(chars, pos.saturating_add(1), is_nested);
                } else {
                    let snippet: String = chars.iter().skip(pos).take(10).collect();
                    return Err(GbnfParseError::ExpectingComma { pos: snippet });
                }

                if min_times > MAX_REPETITION_THRESHOLD {
                    return Err(GbnfParseError::RepetitionsExceedThreshold);
                }
                if max_times != u64::MAX && max_times > MAX_REPETITION_THRESHOLD {
                    max_times = u64::MAX;
                }
                self.handle_repetitions(
                    &RepetitionParams {
                        min_times,
                        max_times,
                        last_sym_start,
                        rule_name,
                    },
                    rule,
                    &mut n_prev_rules,
                    chars,
                    pos,
                )?;
            } else {
                break;
            }
        }
        Ok(pos)
    }

    fn handle_repetitions(
        &mut self,
        params: &RepetitionParams<'_>,
        rule: &mut GbnfRule,
        n_prev_rules: &mut u64,
        chars: &[char],
        pos: usize,
    ) -> Result<(), GbnfParseError> {
        let no_max = params.max_times == u64::MAX;
        if params.last_sym_start == rule.len() {
            let snippet: String = chars.iter().skip(pos).take(10).collect();
            return Err(GbnfParseError::ExpectingPrecedingItem { pos: snippet });
        }

        let prev_rule: GbnfRule = rule.get(params.last_sym_start..).unwrap_or(&[]).to_vec();
        let total_rules: u64 = if !no_max && params.max_times > 0 {
            params.max_times
        } else if params.min_times > 0 {
            params.min_times
        } else {
            1
        };

        if n_prev_rules.saturating_mul(total_rules) > MAX_REPETITION_THRESHOLD {
            return Err(GbnfParseError::RuleComplexityExceedsThreshold);
        }

        if params.min_times == 0 {
            rule.truncate(params.last_sym_start);
        } else {
            for _ in 1..params.min_times {
                rule.extend_from_slice(&prev_rule);
            }
        }

        let mut last_rec_rule_id = 0u32;
        let n_opt = if no_max {
            1
        } else {
            params.max_times.saturating_sub(params.min_times)
        };

        for i in 0..n_opt {
            let mut rec_rule = prev_rule.clone();
            let rec_rule_id = self.generate_symbol_id(params.rule_name);
            if i > 0 || no_max {
                rec_rule.push(GbnfElement::new(
                    GbnfElementType::RuleRef,
                    if no_max {
                        rec_rule_id
                    } else {
                        last_rec_rule_id
                    },
                ));
            }
            rec_rule.push(GbnfElement::new(GbnfElementType::Alt, 0));
            rec_rule.push(GbnfElement::new(GbnfElementType::End, 0));
            self.add_rule(rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }

        if n_opt > 0 {
            rule.push(GbnfElement::new(GbnfElementType::RuleRef, last_rec_rule_id));
        }
        *n_prev_rules = n_prev_rules.saturating_mul(total_rules).max(1);
        Ok(())
    }

    fn validate(&self) -> Result<(), GbnfParseError> {
        for rule in &self.rules {
            if rule.is_empty() {
                return Err(GbnfParseError::UndefinedRule);
            }
            for elem in rule {
                if elem.element_type == GbnfElementType::RuleRef {
                    let target_id = elem.value as usize;
                    if self.rules.get(target_id).is_none_or(Vec::is_empty) {
                        let name = self
                            .symbol_ids
                            .iter()
                            .find(|(_, id)| **id == elem.value)
                            .map_or_else(|| format!("#{target_id}"), |(k, _)| k.clone());
                        return Err(GbnfParseError::UndefinedRuleIdentifier { name });
                    }
                }
            }
        }
        let n_rules = self.rules.len();
        let mut rules_visited = vec![false; n_rules];
        let mut rules_in_progress = vec![false; n_rules];
        let mut rules_may_be_empty = vec![false; n_rules];
        for i in 0..n_rules {
            if rules_visited.get(i).copied().unwrap_or(false) {
                continue;
            }
            if detect_left_recursion(
                &self.rules,
                i,
                &mut rules_visited,
                &mut rules_in_progress,
                &mut rules_may_be_empty,
            ) {
                return Err(GbnfParseError::LeftRecursionDetected { rule_index: i });
            }
        }
        Ok(())
    }
}

impl std::str::FromStr for GbnfGrammar {
    type Err = GbnfParseError;

    fn from_str(src: &str) -> Result<Self, Self::Err> {
        Self::parse_gbnf(src)
    }
}

struct RepetitionParams<'a> {
    min_times: u64,
    max_times: u64,
    last_sym_start: usize,
    rule_name: &'a str,
}

fn parse_space(chars: &[char], mut pos: usize, newline_ok: bool) -> usize {
    while let Some(&ch) = chars.get(pos) {
        if ch == ' ' || ch == '\t' {
            pos += 1;
        } else if ch == '#' {
            while chars.get(pos).is_some_and(|&c| c != '\r' && c != '\n') {
                pos += 1;
            }
        } else if newline_ok && (ch == '\r' || ch == '\n') {
            pos += 1;
        } else {
            break;
        }
    }
    pos
}

const fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-' || c == '_'
}

fn parse_name(chars: &[char], pos: usize) -> Result<(usize, String), GbnfParseError> {
    let mut end = pos;
    while chars.get(end).copied().is_some_and(is_word_char) {
        end += 1;
    }
    if end == pos {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingName { pos: snippet });
    }
    let name: String = chars.get(pos..end).unwrap_or(&[]).iter().collect();
    Ok((end, name))
}

fn parse_int(chars: &[char], pos: usize) -> Result<(usize, u64), GbnfParseError> {
    let mut end = pos;
    while chars.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    if end == pos {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingInteger { pos: snippet });
    }
    let s: String = chars.get(pos..end).unwrap_or(&[]).iter().collect();
    let val = s
        .parse::<u64>()
        .map_err(|err| GbnfParseError::ExpectingInteger {
            pos: format!("{s}: {err}"),
        })?;
    Ok((end, val))
}

fn parse_hex(chars: &[char], pos: usize, size: usize) -> Result<(usize, u32), GbnfParseError> {
    let end = pos.saturating_add(size);
    let Some(hex_slice) = chars.get(pos..end) else {
        let snippet: String = chars.iter().skip(pos).take(size).collect();
        return Err(GbnfParseError::ExpectingHexChars { size, pos: snippet });
    };
    let mut value = 0u32;
    for &ch in hex_slice {
        let digit = ch.to_digit(16).ok_or_else(|| {
            let snippet: String = chars.iter().skip(pos).take(size).collect();
            GbnfParseError::ExpectingHexChars { size, pos: snippet }
        })?;
        value = (value << 4) | digit;
    }
    Ok((end, value))
}

fn parse_char(chars: &[char], pos: usize) -> Result<(usize, u32), GbnfParseError> {
    let Some(&first_ch) = chars.get(pos) else {
        return Err(GbnfParseError::UnexpectedEof);
    };
    if first_ch == '\\' {
        let esc = chars
            .get(pos.saturating_add(1))
            .copied()
            .ok_or(GbnfParseError::UnexpectedEof)?;
        match esc {
            'x' => parse_hex(chars, pos.saturating_add(2), 2),
            'u' => parse_hex(chars, pos.saturating_add(2), 4),
            'U' => parse_hex(chars, pos.saturating_add(2), 8),
            't' => Ok((pos.saturating_add(2), '\t' as u32)),
            'r' => Ok((pos.saturating_add(2), '\r' as u32)),
            'n' => Ok((pos.saturating_add(2), '\n' as u32)),
            '\\' | '"' | '[' | ']' | '-' => Ok((pos.saturating_add(2), esc as u32)),
            _ => {
                let snippet: String = chars.iter().skip(pos).take(10).collect();
                Err(GbnfParseError::UnknownEscape { pos: snippet })
            }
        }
    } else {
        Ok((pos.saturating_add(1), first_ch as u32))
    }
}

fn parse_token(chars: &[char], mut pos: usize) -> Result<(usize, u32), GbnfParseError> {
    if chars.get(pos).copied() != Some('<') {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingName { pos: snippet });
    }
    pos += 1;
    if chars.get(pos).copied() != Some('[') {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingName { pos: snippet });
    }
    pos += 1;
    let (int_end, token_id) = parse_int(chars, pos)?;
    pos = int_end;
    if chars.get(pos).copied() != Some(']') {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingCloseBracket { pos: snippet });
    }
    pos += 1;
    if chars.get(pos).copied() != Some('>') {
        let snippet: String = chars.iter().skip(pos).take(10).collect();
        return Err(GbnfParseError::ExpectingCloseAngle { pos: snippet });
    }
    pos += 1;
    let tid_u32 = u32::try_from(token_id).map_err(|err| GbnfParseError::ExpectingInteger {
        pos: format!("{token_id}: {err}"),
    })?;
    Ok((pos, tid_u32))
}

const fn is_end_of_sequence(t: GbnfElementType) -> bool {
    matches!(t, GbnfElementType::End | GbnfElementType::Alt)
}

fn detect_left_recursion(
    rules: &[GbnfRule],
    rule_index: usize,
    rules_visited: &mut [bool],
    rules_in_progress: &mut [bool],
    rules_may_be_empty: &mut [bool],
) -> bool {
    if rules_in_progress.get(rule_index).copied().unwrap_or(false) {
        return true;
    }
    if let Some(slot) = rules_in_progress.get_mut(rule_index) {
        *slot = true;
    }
    let Some(rule) = rules.get(rule_index) else {
        return false;
    };

    let mut at_rule_start = true;
    for elem in rule {
        if is_end_of_sequence(elem.element_type) {
            if at_rule_start {
                if let Some(slot) = rules_may_be_empty.get_mut(rule_index) {
                    *slot = true;
                }
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    let mut recurse_into = true;
    for elem in rule {
        if elem.element_type == GbnfElementType::RuleRef && recurse_into {
            let ref_idx = elem.value as usize;
            if detect_left_recursion(
                rules,
                ref_idx,
                rules_visited,
                rules_in_progress,
                rules_may_be_empty,
            ) {
                return true;
            }
            if !rules_may_be_empty.get(ref_idx).copied().unwrap_or(false) {
                recurse_into = false;
            }
        } else {
            recurse_into = is_end_of_sequence(elem.element_type);
        }
    }

    if let Some(slot) = rules_in_progress.get_mut(rule_index) {
        *slot = false;
    }
    if let Some(slot) = rules_visited.get_mut(rule_index) {
        *slot = true;
    }
    false
}

/// Element position within a grammar rule (`L143.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GbnfPos {
    /// Rule index.
    pub rule_id: u32,
    /// Element index within rule.
    pub elem_idx: usize,
}

/// Discrete automaton pushdown state containing active grammar stacks (`L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct GbnfState {
    /// Ordered, deduplicated set of active parser stacks.
    pub stacks: Vec<Vec<GbnfPos>>,
}

/// Deterministic Pushdown Automaton evaluating token streams against GBNF grammars (`L143.C.1`).
#[derive(Debug, Clone)]
pub struct GbnfAutomaton {
    grammar: GbnfGrammar,
    root_rule_id: u32,
}

impl GbnfAutomaton {
    /// Construct a new GBNF automaton for `grammar` with specified root symbol (default `"root"`).
    ///
    /// # Errors
    /// Returns [`GbnfParseError::MissingRootSymbol`] if `root_symbol` is not defined in `grammar`.
    pub fn new(grammar: GbnfGrammar, root_symbol: &str) -> Result<Self, GbnfParseError> {
        let root_rule_id = grammar
            .symbol_ids
            .get(root_symbol)
            .copied()
            .ok_or_else(|| GbnfParseError::MissingRootSymbol {
                root: root_symbol.to_owned(),
            })?;
        Ok(Self {
            grammar,
            root_rule_id,
        })
    }

    /// Return initial pushdown state from the root rule.
    #[must_use]
    pub fn initial_state(&self) -> GbnfState {
        let mut stacks = Vec::new();
        let Some(root_rule) = self.grammar.rules.get(self.root_rule_id as usize) else {
            return GbnfState::default();
        };
        let mut pos_idx = 0usize;
        loop {
            let mut stack = Vec::new();
            if let Some(elem) = root_rule.get(pos_idx)
                && !is_end_of_sequence(elem.element_type)
            {
                stack.push(GbnfPos {
                    rule_id: self.root_rule_id,
                    elem_idx: pos_idx,
                });
            }
            advance_stack(&self.grammar.rules, stack, &mut stacks);
            while root_rule
                .get(pos_idx)
                .is_some_and(|e| !is_end_of_sequence(e.element_type))
            {
                pos_idx += 1;
            }
            if root_rule
                .get(pos_idx)
                .is_some_and(|e| e.element_type == GbnfElementType::Alt)
            {
                pos_idx += 1;
            } else {
                break;
            }
        }
        stacks.sort();
        stacks.dedup();
        GbnfState { stacks }
    }

    /// Check if `state` is currently in an accepting configuration.
    #[must_use]
    pub fn is_accepting(&self, state: &GbnfState) -> bool {
        state.stacks.iter().any(Vec::is_empty)
    }

    /// Transition automaton state by feeding a single character.
    #[must_use]
    pub fn transition_char(&self, state: &GbnfState, ch: char) -> Option<GbnfState> {
        let codepoint = ch as u32;
        let mut next_stacks = Vec::new();

        for stack in &state.stacks {
            let Some(&pos) = stack.last() else {
                continue;
            };
            let Some(rule) = self.grammar.rules.get(pos.rule_id as usize) else {
                continue;
            };
            let (matched, next_idx) = match_char(rule, pos.elem_idx, codepoint);
            if matched {
                let mut new_stack = stack
                    .get(..stack.len().saturating_sub(1))
                    .unwrap_or(&[])
                    .to_vec();
                if let Some(elem) = rule.get(next_idx)
                    && !is_end_of_sequence(elem.element_type)
                {
                    new_stack.push(GbnfPos {
                        rule_id: pos.rule_id,
                        elem_idx: next_idx,
                    });
                }
                advance_stack(&self.grammar.rules, new_stack, &mut next_stacks);
            }
        }

        if next_stacks.is_empty() {
            None
        } else {
            next_stacks.sort();
            next_stacks.dedup();
            Some(GbnfState {
                stacks: next_stacks,
            })
        }
    }

    /// Transition automaton state by feeding a string slice.
    #[must_use]
    pub fn transition_str(&self, state: &GbnfState, text: &str) -> Option<GbnfState> {
        let mut curr = state.clone();
        for ch in text.chars() {
            curr = self.transition_char(&curr, ch)?;
        }
        Some(curr)
    }

    /// Check whether `token_text` is allowed from `state`.
    #[must_use]
    pub fn is_token_allowed(&self, state: &GbnfState, token_text: &str) -> bool {
        self.transition_str(state, token_text).is_some()
    }

    /// Access reference to underlying grammar rules.
    #[must_use]
    pub fn rules(&self) -> &[GbnfRule] {
        &self.grammar.rules
    }

    /// Access reference to grammar symbol mapping.
    #[must_use]
    pub const fn symbol_ids(&self) -> &BTreeMap<String, u32> {
        &self.grammar.symbol_ids
    }
}

fn advance_stack(rules: &[GbnfRule], stack: Vec<GbnfPos>, new_stacks: &mut Vec<Vec<GbnfPos>>) {
    let mut todo = vec![stack];
    let mut seen = BTreeSet::new();

    while let Some(curr_stack) = todo.pop() {
        if !seen.insert(curr_stack.clone()) {
            continue;
        }

        if curr_stack.is_empty() {
            if !new_stacks.contains(&curr_stack) {
                new_stacks.push(curr_stack);
            }
            continue;
        }

        let Some(&pos) = curr_stack.last() else {
            continue;
        };
        let Some(rule) = rules.get(pos.rule_id as usize) else {
            continue;
        };
        let Some(&elem) = rule.get(pos.elem_idx) else {
            continue;
        };

        match elem.element_type {
            GbnfElementType::RuleRef => {
                let target_rule_id = elem.value;
                let Some(target_rule) = rules.get(target_rule_id as usize) else {
                    continue;
                };
                let mut subpos_idx = 0usize;

                loop {
                    let mut next_stack = curr_stack
                        .get(..curr_stack.len().saturating_sub(1))
                        .unwrap_or(&[])
                        .to_vec();
                    if let Some(next_elem) = rule.get(pos.elem_idx.saturating_add(1))
                        && !is_end_of_sequence(next_elem.element_type)
                    {
                        next_stack.push(GbnfPos {
                            rule_id: pos.rule_id,
                            elem_idx: pos.elem_idx.saturating_add(1),
                        });
                    }
                    if let Some(sub_elem) = target_rule.get(subpos_idx)
                        && !is_end_of_sequence(sub_elem.element_type)
                    {
                        next_stack.push(GbnfPos {
                            rule_id: target_rule_id,
                            elem_idx: subpos_idx,
                        });
                    }
                    todo.push(next_stack);

                    while target_rule
                        .get(subpos_idx)
                        .is_some_and(|e| !is_end_of_sequence(e.element_type))
                    {
                        subpos_idx += 1;
                    }
                    if target_rule
                        .get(subpos_idx)
                        .is_some_and(|e| e.element_type == GbnfElementType::Alt)
                    {
                        subpos_idx += 1;
                    } else {
                        break;
                    }
                }
            }
            GbnfElementType::Char
            | GbnfElementType::CharNot
            | GbnfElementType::CharAny
            | GbnfElementType::Token
            | GbnfElementType::TokenNot => {
                if !new_stacks.contains(&curr_stack) {
                    new_stacks.push(curr_stack);
                }
            }
            GbnfElementType::End
            | GbnfElementType::Alt
            | GbnfElementType::CharAlt
            | GbnfElementType::CharRngUpper => {}
        }
    }
}

fn match_char(rule: &[GbnfElement], elem_idx: usize, chr: u32) -> (bool, usize) {
    let Some(&elem) = rule.get(elem_idx) else {
        return (false, elem_idx);
    };
    let is_positive = matches!(
        elem.element_type,
        GbnfElementType::Char | GbnfElementType::CharAny
    );
    let mut found = false;
    let mut curr_idx = elem_idx;

    while let Some(&curr_elem) = rule.get(curr_idx) {
        if let Some(&next_elem) = rule.get(curr_idx.saturating_add(1)) {
            if next_elem.element_type == GbnfElementType::CharRngUpper {
                if curr_elem.value <= chr && chr <= next_elem.value {
                    found = true;
                }
                curr_idx = curr_idx.saturating_add(2);
            } else if curr_elem.element_type == GbnfElementType::CharAny {
                found = true;
                curr_idx = curr_idx.saturating_add(1);
            } else {
                if curr_elem.value == chr {
                    found = true;
                }
                curr_idx = curr_idx.saturating_add(1);
            }
        } else if curr_elem.element_type == GbnfElementType::CharAny {
            found = true;
            curr_idx = curr_idx.saturating_add(1);
        } else {
            if curr_elem.value == chr {
                found = true;
            }
            curr_idx = curr_idx.saturating_add(1);
        }

        if let Some(&after) = rule.get(curr_idx)
            && after.element_type == GbnfElementType::CharAlt
        {
            continue;
        }
        break;
    }

    (found == is_positive, curr_idx)
}

/// Lazy grammar trigger specification variant (`L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LazyTriggerSpec {
    /// Substring word trigger.
    Word(String),
    /// Regular expression pattern trigger.
    Pattern(String),
    /// Explicit token ID trigger.
    Token(u32),
}

impl LazyTriggerSpec {
    /// Compile this trigger specification into an executable matcher.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if regex pattern syntax is invalid.
    pub fn compile(&self) -> flm_common::Result<crate::constrained::constraint::CompiledTrigger> {
        match self {
            Self::Word(w) => Ok(crate::constrained::constraint::CompiledTrigger::Word(
                w.clone(),
            )),
            Self::Pattern(p) => {
                let re = regex::Regex::new(p).map_err(|e| {
                    flm_common::Error::Config(format!("Invalid trigger regex pattern '{p}': {e}"))
                })?;
                Ok(crate::constrained::constraint::CompiledTrigger::Pattern(re))
            }
            Self::Token(t) => Ok(crate::constrained::constraint::CompiledTrigger::Token(*t)),
        }
    }
}
