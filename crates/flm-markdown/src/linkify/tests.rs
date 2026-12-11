//! Unit tests for single-pass delimiter-balanced punctuation trimming and non-panicking slicing.

use super::*;
use crate::parse::parse;

#[test]
fn test_l174_b1_trim_candidate_punctuation_unbalanced_and_balanced_delimiters() {
    assert_eq!(
        trim_candidate_punctuation("https://en.wikipedia.org/wiki/Rust_(programming_language)"),
        "https://en.wikipedia.org/wiki/Rust_(programming_language)"
    );
    assert_eq!(
        trim_candidate_punctuation("https://en.wikipedia.org/wiki/Rust_(programming_language))"),
        "https://en.wikipedia.org/wiki/Rust_(programming_language)"
    );
    assert_eq!(
        trim_candidate_punctuation(
            "https://en.wikipedia.org/wiki/Rust_(programming_language))).,;"
        ),
        "https://en.wikipedia.org/wiki/Rust_(programming_language)"
    );
    assert_eq!(
        trim_candidate_punctuation("https://example.com/a[1]{2}])}!"),
        "https://example.com/a[1]{2}"
    );
    assert_eq!(trim_candidate_punctuation("...)))"), "");
    assert_eq!(trim_candidate_punctuation("日本語。)))"), "日本語。");

    let deep_tail = format!(
        "https://en.wikipedia.org/wiki/Rust_(programming_language){}",
        ")".repeat(2_048)
    );
    assert_eq!(
        trim_candidate_punctuation(&deep_tail),
        "https://en.wikipedia.org/wiki/Rust_(programming_language)"
    );
}

#[test]
fn test_l174_b1_linkify_multibyte_utf8_and_tracebacks_never_panic() {
    let md = concat!(
        "See (https://en.wikipedia.org/wiki/Rust_(programming_language))) and ",
        "日本語 crates/flm-markdown/src/linkify.rs:42:5! ",
        "File \"crates/flm-markdown/src/stream.rs\", line 88, in push\n",
        "--> crates/flm-tokenizer/src/wordpiece.rs:700:9\n",
    );
    let doc = parse(md);
    assert_eq!(doc.blocks.len(), 1);
}
