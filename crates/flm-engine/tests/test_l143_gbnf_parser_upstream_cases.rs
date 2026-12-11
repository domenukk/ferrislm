// verification-level: V4
//! Upstream GBNF grammar parser test cases ported from `llama.cpp/tests/test-grammar-parser.cpp` (`L143.C.1`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::str::FromStr;

use flm_engine::grammar::{GbnfAutomaton, GbnfElement, GbnfElementType, GbnfGrammar};

fn el(elem_type: GbnfElementType, value: u32) -> GbnfElement {
    GbnfElement::new(elem_type, value)
}

fn ch(c: char) -> GbnfElement {
    el(GbnfElementType::Char, c as u32)
}

fn ch_alt(c: char) -> GbnfElement {
    el(GbnfElementType::CharAlt, c as u32)
}

fn ch_not(c: char) -> GbnfElement {
    el(GbnfElementType::CharNot, c as u32)
}

fn ch_rng(c: char) -> GbnfElement {
    el(GbnfElementType::CharRngUpper, c as u32)
}

fn rule_ref(id: u32) -> GbnfElement {
    el(GbnfElementType::RuleRef, id)
}

fn alt() -> GbnfElement {
    el(GbnfElementType::Alt, 0)
}

fn end() -> GbnfElement {
    el(GbnfElementType::End, 0)
}

fn tok(id: u32) -> GbnfElement {
    el(GbnfElementType::Token, id)
}

fn tok_not(id: u32) -> GbnfElement {
    el(GbnfElementType::TokenNot, id)
}

fn verify_parsing(
    grammar_src: &str,
    expected_symbols: &[(&str, u32)],
    expected_rules: &[GbnfElement],
) {
    let parsed = GbnfGrammar::from_str(grammar_src).expect("grammar parsing must succeed");

    assert_eq!(
        parsed.symbol_ids.len(),
        expected_symbols.len(),
        "symbol_ids count mismatch for grammar:\n{grammar_src}"
    );

    let mut actual_symbols: Vec<(String, u32)> = parsed.symbol_ids.into_iter().collect();
    actual_symbols.sort_by(|a, b| a.0.cmp(&b.0));
    let mut exp_symbols: Vec<(String, u32)> = expected_symbols
        .iter()
        .map(|&(k, v)| (k.to_owned(), v))
        .collect();
    exp_symbols.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(actual_symbols, exp_symbols, "symbol_ids mismatch");

    let mut flat_rules = Vec::new();
    for r in &parsed.rules {
        flat_rules.extend_from_slice(r);
    }

    assert_eq!(
        flat_rules.len(),
        expected_rules.len(),
        "total rule elements count mismatch for grammar:\n{grammar_src}"
    );

    for (idx, (actual, expected)) in flat_rules.iter().zip(expected_rules.iter()).enumerate() {
        assert_eq!(
            actual, expected,
            "element mismatch at index {idx} in grammar:\n{grammar_src}\nactual: {actual:?}\nexpected: {expected:?}"
        );
    }
}

fn verify_failure(grammar_src: &str) {
    let res = GbnfGrammar::from_str(grammar_src);
    assert!(
        res.is_err(),
        "grammar parsing should have failed for:\n{grammar_src}"
    );
}

#[test]
fn test_l143_upstream_failures() {
    verify_failure("root ::= \"a\"{,}\"");
    verify_failure("root ::= (((((([^x]*){0,99}){0,99}){0,99}){0,99}){0,99}){0,99}");
    verify_failure("root ::= \"a\"{,10}\"");
    verify_failure("root ::= \"a\"{5000}");
    verify_failure("root ::= \"a\"{5000,}");
    verify_failure("root ::= \"a\"{5000,6000}");
}

#[test]
fn test_l143_upstream_case_repetition_0_5000() {
    verify_parsing(
        "root ::= \"a\"{0,5000}",
        &[("root", 0), ("root_1", 1)],
        &[rule_ref(1), end(), ch('a'), rule_ref(1), alt(), end()],
    );
}

#[test]
fn test_l143_upstream_case_repetition_3_5000() {
    verify_parsing(
        "root ::= \"a\"{3,5000}",
        &[("root", 0), ("root_1", 1)],
        &[
            ch('a'),
            ch('a'),
            ch('a'),
            rule_ref(1),
            end(),
            ch('a'),
            rule_ref(1),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_single_literal() {
    verify_parsing("root ::= \"a\"", &[("root", 0)], &[ch('a'), end()]);
}

#[test]
fn test_l143_upstream_case_alternates_and_char_ranges() {
    verify_parsing(
        "root ::= \"a\" | [bdx-z] | [^1-3]",
        &[("root", 0)],
        &[
            ch('a'),
            alt(),
            ch('b'),
            ch_alt('d'),
            ch_alt('x'),
            ch_rng('z'),
            alt(),
            ch_not('1'),
            ch_rng('3'),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_rule_ref_plus() {
    verify_parsing(
        "root ::= a+\na ::= \"a\"",
        &[("a", 1), ("root", 0), ("root_2", 2)],
        &[
            rule_ref(1),
            rule_ref(2),
            end(),
            ch('a'),
            end(),
            rule_ref(1),
            rule_ref(2),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_literal_plus() {
    verify_parsing(
        "root ::= \"a\"+",
        &[("root", 0), ("root_1", 1)],
        &[
            ch('a'),
            rule_ref(1),
            end(),
            ch('a'),
            rule_ref(1),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_rule_ref_opt() {
    verify_parsing(
        "root ::= a?\na ::= \"a\"",
        &[("a", 1), ("root", 0), ("root_2", 2)],
        &[
            rule_ref(2),
            end(),
            ch('a'),
            end(),
            rule_ref(1),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_literal_opt() {
    verify_parsing(
        "root ::= \"a\"?",
        &[("root", 0), ("root_1", 1)],
        &[rule_ref(1), end(), ch('a'), alt(), end()],
    );
}

#[test]
fn test_l143_upstream_case_rule_ref_star() {
    verify_parsing(
        "root ::= a*\na ::= \"a\"",
        &[("a", 1), ("root", 0), ("root_2", 2)],
        &[
            rule_ref(2),
            end(),
            ch('a'),
            end(),
            rule_ref(1),
            rule_ref(2),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_literal_star() {
    verify_parsing(
        "root ::= \"a\"*",
        &[("root", 0), ("root_1", 1)],
        &[rule_ref(1), end(), ch('a'), rule_ref(1), alt(), end()],
    );
}

#[test]
fn test_l143_upstream_case_exact_repetition() {
    verify_parsing(
        "root ::= \"a\"{2}",
        &[("root", 0)],
        &[ch('a'), ch('a'), end()],
    );
    verify_parsing(
        "root ::= \"a\"{ 4}",
        &[("root", 0)],
        &[ch('a'), ch('a'), ch('a'), ch('a'), end()],
    );
}

#[test]
fn test_l143_upstream_case_at_least_repetition() {
    verify_parsing(
        "root ::= \"a\"{2,}",
        &[("root", 0), ("root_1", 1)],
        &[
            ch('a'),
            ch('a'),
            rule_ref(1),
            end(),
            ch('a'),
            rule_ref(1),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_bounded_repetition() {
    verify_parsing(
        "root ::= \"a\"{2,4}",
        &[("root", 0), ("root_1", 1), ("root_2", 2)],
        &[
            ch('a'),
            ch('a'),
            rule_ref(2),
            end(),
            ch('a'),
            alt(),
            end(),
            ch('a'),
            rule_ref(1),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_nested_expr() {
    verify_parsing(
        "root  ::= (expr \"=\" term \"\\n\")+\nexpr  ::= term ([-+*/] term)*\nterm  ::= [0-9]+",
        &[
            ("expr", 2),
            ("expr_5", 5),
            ("expr_6", 6),
            ("root", 0),
            ("root_1", 1),
            ("root_4", 4),
            ("term", 3),
            ("term_7", 7),
        ],
        &[
            // root (0)
            rule_ref(1),
            rule_ref(4),
            end(),
            // root_1 (1)
            rule_ref(2),
            ch('='),
            rule_ref(3),
            ch('\n'),
            end(),
            // expr (2)
            rule_ref(3),
            rule_ref(6),
            end(),
            // term (3)
            ch('0'),
            ch_rng('9'),
            rule_ref(7),
            end(),
            // root_4 (4)
            rule_ref(1),
            rule_ref(4),
            alt(),
            end(),
            // expr_5 (5)
            ch('-'),
            ch_alt('+'),
            ch_alt('*'),
            ch_alt('/'),
            rule_ref(3),
            end(),
            // expr_6 (6)
            rule_ref(5),
            rule_ref(6),
            alt(),
            end(),
            // term_7 (7)
            ch('0'),
            ch_rng('9'),
            rule_ref(7),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_full_grammar_with_ws() {
    verify_parsing(
        "root  ::= (expr \"=\" ws term \"\\n\")+\nexpr  ::= term ([-+*/] term)*\nterm  ::= ident | num | \"(\" ws expr \")\" ws\nident ::= [a-z] [a-z0-9_]* ws\nnum   ::= [0-9]+ ws\nws    ::= [ \\t\\n]*",
        &[
            ("expr", 2),
            ("expr_6", 6),
            ("expr_7", 7),
            ("ident", 8),
            ("ident_10", 10),
            ("num", 9),
            ("num_11", 11),
            ("root", 0),
            ("root_1", 1),
            ("root_5", 5),
            ("term", 4),
            ("ws", 3),
            ("ws_12", 12),
        ],
        &[
            // root (0)
            rule_ref(1),
            rule_ref(5),
            end(),
            // root_1 (1)
            rule_ref(2),
            ch('='),
            rule_ref(3),
            rule_ref(4),
            ch('\n'),
            end(),
            // expr (2)
            rule_ref(4),
            rule_ref(7),
            end(),
            // ws (3)
            rule_ref(12),
            end(),
            // term (4)
            rule_ref(8),
            alt(),
            rule_ref(9),
            alt(),
            ch('('),
            rule_ref(3),
            rule_ref(2),
            ch(')'),
            rule_ref(3),
            end(),
            // root_5 (5)
            rule_ref(1),
            rule_ref(5),
            alt(),
            end(),
            // expr_6 (6)
            ch('-'),
            ch_alt('+'),
            ch_alt('*'),
            ch_alt('/'),
            rule_ref(4),
            end(),
            // expr_7 (7)
            rule_ref(6),
            rule_ref(7),
            alt(),
            end(),
            // ident (8)
            ch('a'),
            ch_rng('z'),
            rule_ref(10),
            rule_ref(3),
            end(),
            // num (9)
            ch('0'),
            ch_rng('9'),
            rule_ref(11),
            rule_ref(3),
            end(),
            // ident_10 (10)
            ch('a'),
            ch_rng('z'),
            ch_alt('0'),
            ch_rng('9'),
            ch_alt('_'),
            rule_ref(10),
            alt(),
            end(),
            // num_11 (11)
            ch('0'),
            ch_rng('9'),
            rule_ref(11),
            alt(),
            end(),
            // ws_12 (12)
            ch(' '),
            ch_alt('\t'),
            ch_alt('\n'),
            rule_ref(12),
            alt(),
            end(),
        ],
    );
}

#[test]
fn test_l143_upstream_case_explicit_tokens() {
    verify_parsing(
        "root ::= <[1000]> !<[1001]> <[1001]>",
        &[("root", 0)],
        &[tok(1000), tok_not(1001), tok(1001), end()],
    );
}

#[test]
fn test_l143_automaton_execution_cases() {
    let grammar = GbnfGrammar::from_str("root ::= \"a\" | [bdx-z]").expect("compile");
    let automaton = GbnfAutomaton::new(grammar, "root").expect("automaton");
    let init_st = automaton.initial_state();

    assert!(automaton.is_token_allowed(&init_st, "a"));
    assert!(automaton.is_token_allowed(&init_st, "b"));
    assert!(automaton.is_token_allowed(&init_st, "d"));
    assert!(automaton.is_token_allowed(&init_st, "x"));
    assert!(automaton.is_token_allowed(&init_st, "y"));
    assert!(automaton.is_token_allowed(&init_st, "z"));
    assert!(!automaton.is_token_allowed(&init_st, "c"));
    assert!(!automaton.is_token_allowed(&init_st, "1"));
    assert!(!automaton.is_token_allowed(&init_st, "aa"));

    let st_a = automaton.transition_str(&init_st, "a").expect("transition");
    assert!(automaton.is_accepting(&st_a));
}
