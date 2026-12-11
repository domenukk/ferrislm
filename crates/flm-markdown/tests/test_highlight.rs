// verification-level: V5
//! Highlighter coverage: scope→token mapping on real grammars, cache behaviour, robustness.
#![cfg(test)]

use std::num::NonZeroUsize;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_markdown::{
    CodeLanguage, HighlightedLine, MdBlock, TokenKind, highlight, highlight_cache_stats,
    highlight_cached, parse, plain_lines, resolve_syntax,
};

const FUZZ_SEED: u64 = 0x005E_ED0F_F1A5;
const FUZZ_ITERATIONS: usize = 200;
const FUZZ_MAX_LEN: usize = 512;
const BYTE_VALUES: usize = 256;

fn named(token: &str) -> CodeLanguage {
    CodeLanguage::Named(token.to_owned())
}

fn joined(lines: &[HighlightedLine]) -> String {
    lines
        .iter()
        .map(HighlightedLine::text)
        .collect::<Vec<_>>()
        .join("\n")
}

fn kind_of(lines: &[HighlightedLine], needle: &str) -> Option<TokenKind> {
    lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .find(|span| span.text.trim() == needle)
        .map(|span| span.kind)
}

fn assert_kind(lines: &[HighlightedLine], needle: &str, expected: TokenKind) {
    let spans: Vec<_> = lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .map(|s| (s.kind, s.text.clone()))
        .collect();
    assert_eq!(
        kind_of(lines, needle),
        Some(expected),
        "token {needle:?} should be {expected:?}; spans: {spans:?}"
    );
}

#[test]
fn rust_tokens_map_to_expected_kinds() {
    let code = "fn main() {\n    let greeting: &str = \"hi\"; // c\n    let n = 42;\n    println!(\"{}\", greeting);\n}\n";
    let lines = highlight(&named("rust"), code).expect("rust highlights");
    assert_kind(&lines, "fn", TokenKind::Keyword);
    assert_kind(&lines, "let", TokenKind::Keyword);
    assert_kind(&lines, "main", TokenKind::Function);
    assert_kind(&lines, "\"hi\"", TokenKind::String);
    assert_kind(&lines, "// c", TokenKind::Comment);
    assert_kind(&lines, "42", TokenKind::Number);
    assert_kind(&lines, "str", TokenKind::Type);
    assert_eq!(joined(&lines), code.trim_end_matches('\n'));
}

#[test]
fn python_tokens_map_to_expected_kinds() {
    let code = "def greet(name):\n    # c\n    msg = \"hi\"\n    count = 42\n    return None\n";
    let lines = highlight(&named("python"), code).expect("python highlights");
    assert_kind(&lines, "def", TokenKind::Keyword);
    assert_kind(&lines, "greet", TokenKind::Function);
    assert_kind(&lines, "# c", TokenKind::Comment);
    assert_kind(&lines, "\"hi\"", TokenKind::String);
    assert_kind(&lines, "42", TokenKind::Number);
    assert_kind(&lines, "return", TokenKind::Keyword);
    assert_kind(&lines, "None", TokenKind::Constant);
    assert_eq!(joined(&lines), code.trim_end_matches('\n'));
}

#[test]
fn adjacent_spans_of_equal_kind_are_merged() {
    let lines = highlight(&named("rust"), "// one comment line\n").expect("rust highlights");
    assert_eq!(lines.len(), 1);
    assert_eq!(
        lines[0].spans.len(),
        1,
        "comment must be a single span: {:?}",
        lines[0]
    );
    assert_eq!(lines[0].spans[0].kind, TokenKind::Comment);
    for line in &lines {
        for pair in line.spans.windows(2) {
            assert_ne!(
                pair[0].kind, pair[1].kind,
                "unmerged neighbours in {line:?}"
            );
        }
    }
}

#[test]
fn escapes_stand_out_inside_strings() {
    let lines = highlight(&named("rust"), "let s = \"a\\nb\";\n").expect("rust highlights");
    assert_kind(&lines, "\\n", TokenKind::Escape);
}

#[test]
fn every_documented_fence_token_resolves_or_falls_back_visibly() {
    let documented = [
        "rust", "rs", "py", "python", "sh", "bash", "zsh", "js", "ts", "tsx", "dart", "kotlin",
        "swift", "json", "toml", "yaml", "yml", "md", "html", "css", "sql", "c", "cpp", "h", "go",
        "java", "wgsl",
    ];
    let snippet = "x = 1 // \"s\" # 2\n";
    for token in documented {
        let lines = highlight(&named(token), snippet).unwrap_or_else(|err| {
            panic!("highlighting `{token}` must not fail: {err}");
        });
        assert_eq!(
            joined(&lines),
            snippet.trim_end_matches('\n'),
            "bytes lost for {token}"
        );
        if resolve_syntax(token).is_none() {
            assert!(
                lines
                    .iter()
                    .all(|line| line.spans.iter().all(|s| s.kind == TokenKind::Plain)),
                "{token} has no grammar and must be plain"
            );
        }
    }
    for must_resolve in [
        "rust", "py", "sh", "js", "json", "yaml", "c", "cpp", "go", "java", "html", "css", "sql",
        "md",
    ] {
        assert!(
            resolve_syntax(must_resolve).is_some(),
            "{must_resolve} must have a grammar"
        );
    }
}

#[test]
fn cache_hits_on_identical_block() {
    let code = "fn cached() -> u8 { 7 }\n// unique marker 0xC0FFEE\n";
    let language = named("rust");
    let before = highlight_cache_stats();
    let first = highlight_cached(&language, code);
    let after_first = highlight_cache_stats();
    assert_eq!(after_first.misses, before.misses + 1);
    let second = highlight_cached(&language, code);
    let after_second = highlight_cache_stats();
    assert_eq!(after_second.hits, after_first.hits + 1);
    assert_eq!(after_second.misses, after_first.misses);
    assert_eq!(first, second);
}

#[test]
fn parse_reuses_cache_for_repeated_code_blocks() {
    let markdown = "```rust\nstruct Cached; // 0xBEEF\n```\n";
    let first = parse(markdown);
    let before = highlight_cache_stats();
    let second = parse(markdown);
    let after = highlight_cache_stats();
    assert_eq!(after.hits, before.hits + 1);
    assert_eq!(after.misses, before.misses);
    assert_eq!(first, second);
    assert!(matches!(first.blocks[0], MdBlock::CodeBlock { .. }));
}

#[test]
fn plain_lines_and_highlight_agree_on_line_structure() {
    let code = "a\n\nb";
    let plain = plain_lines(code);
    let highlighted = highlight(&named("rust"), code).expect("rust highlights");
    assert_eq!(plain.len(), highlighted.len());
    assert_eq!(joined(&plain), joined(&highlighted));
}

#[test]
fn random_bytes_never_panic_the_parser_or_highlighter() {
    let mut rng = RomuDuoJrRand::with_seed(FUZZ_SEED);
    let alphabet: Vec<char> = "abc \n\t`~*_-+>#|[]()!<>\\\"'0123456789:.=/{}éλ漢"
        .chars()
        .collect();
    let max_len = NonZeroUsize::new(FUZZ_MAX_LEN).expect("non-zero fuzz length");
    let byte_range = NonZeroUsize::new(BYTE_VALUES).expect("non-zero byte range");
    for _ in 0..FUZZ_ITERATIONS {
        let len = rng.below(max_len);
        let text: String =
            std::iter::repeat_with(|| *rng.choose(alphabet.iter()).expect("non-empty alphabet"))
                .take(len)
                .collect();
        let doc = parse(&text);
        let json = serde_json::to_string(&doc).expect("document serializes");
        assert_ne!(json, "");
        let lines = highlight(&named("rust"), &text).expect("rust never fails");
        assert_eq!(
            joined(&lines),
            text.trim_end_matches('\n').replace("\r\n", "\n")
        );
        let raw_bytes: Vec<u8> =
            std::iter::repeat_with(|| u8::try_from(rng.below(byte_range)).expect("below 256"))
                .take(len)
                .collect();
        let lossy = String::from_utf8_lossy(&raw_bytes);
        let lossy_doc = parse(&lossy);
        assert!(
            lossy_doc.blocks.len() <= lossy.lines().count(),
            "every top-level block starts on its own line"
        );
    }
}
