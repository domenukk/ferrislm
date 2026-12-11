//! Unit tests for math shielding, streaming markdown link-ref-definition fence skipping,
//! and multi-slot LRU streaming cache behavior.

use std::borrow::Cow;

use super::enrich::{
    clear_streaming_enriched_cache_for_tests, contains_link_reference_definition,
    normalize_single_line_fences, parse_markdown_enriched, parse_markdown_streaming_enriched,
    restore_and_promote_math_in_blocks, shield_markdown_math,
};
use crate::ast::{
    CodeLanguage, HighlightSpan, HighlightedLine, MdBlock, MdDocument, MdInline, TokenKind,
};

#[test]
fn test_l174_b1_shield_markdown_math_zero_copy_on_math_free_markdown() {
    let prose = "# Title\n\nPlain prose without equations.\n\n```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```\n";
    let (cow_prose, shielded_prose) = shield_markdown_math(prose);
    assert!(
        matches!(cow_prose, Cow::Borrowed(_)),
        "math-free markdown must return Cow::Borrowed"
    );
    assert!(std::ptr::eq(
        cow_prose.as_bytes().as_ptr(),
        prose.as_bytes().as_ptr()
    ));
    assert!(shielded_prose.is_empty());

    let currency = "Subscription costs $5 to $10 per seat, or `echo $USER`.\n";
    let (cow_currency, shielded_currency) = shield_markdown_math(currency);
    assert!(
        matches!(cow_currency, Cow::Borrowed(_)),
        "currency-only and inline-code $ must remain Cow::Borrowed"
    );
    assert!(shielded_currency.is_empty());

    let single_line_fence = normalize_single_line_fences("```rust let x = 1; ```\n");
    assert!(matches!(single_line_fence, Cow::Owned(_)));
    assert_eq!(single_line_fence, "```rust\nlet x = 1;\n```\n");

    let with_math = "Energy $E = mc^2$ inline.";
    let (cow_math, shielded_math) = shield_markdown_math(with_math);
    assert!(matches!(cow_math, Cow::Owned(_)));
    assert_eq!(shielded_math.len(), 1);
}

#[test]
fn test_l174_b1_restore_short_circuits_without_cloning_math_free_ast() {
    let span_text = "fn main() {}".to_owned();
    let span_ptr = span_text.as_ptr();
    let para_text = "Math-free paragraph.".to_owned();
    let para_ptr = para_text.as_ptr();

    let mut blocks = vec![
        MdBlock::Paragraph {
            inlines: vec![MdInline::Text(para_text)],
        },
        MdBlock::CodeBlock {
            language: CodeLanguage::Named("rust".to_owned()),
            lines: vec![HighlightedLine {
                spans: vec![HighlightSpan::new(TokenKind::Plain, span_text)],
            }],
        },
    ];

    restore_and_promote_math_in_blocks(&mut blocks, &[]);

    let MdBlock::Paragraph { inlines } = &blocks[0] else {
        panic!("expected paragraph");
    };
    let MdInline::Text(after_para) = &inlines[0] else {
        panic!("expected text inline");
    };
    assert!(
        std::ptr::eq(after_para.as_ptr(), para_ptr),
        "math-free paragraph text must not be reallocated"
    );

    let MdBlock::CodeBlock { lines, .. } = &blocks[1] else {
        panic!("expected code block");
    };
    assert!(
        std::ptr::eq(lines[0].spans[0].text.as_ptr(), span_ptr),
        "math-free code span must not be reallocated"
    );
}

#[test]
fn test_l177_c1_streaming_40_paragraphs_linear_complexity_and_bit_identical_parity() {
    let mut chunks = Vec::new();
    for idx in 0..40_usize {
        let block = match idx % 4 {
            0 => format!("Paragraph {idx} with inline math $x^2 + {idx}$ and prose.\n\n"),
            1 => format!("$$\n\\int_0^1 x^{{{idx}}}\\,dx\n$$\n\n"),
            2 => format!("```rust\nfn step_{idx}(v: usize) -> usize {{ v + {idx} }}\n```\n\n"),
            _ => format!(
                "~~~python\ndef calc_{idx}(x):\n    return x * {idx}\n~~~\n\n\\[\n\\sum_{{k=1}}^{{{idx}}} k\n\\]\n\n"
            ),
        };
        chunks.push(block);
    }

    clear_streaming_enriched_cache_for_tests();
    let reset_doc = parse_markdown_streaming_enriched("");
    assert!(reset_doc.is_empty());
    crate::stream::STREAM_PARSED_BYTES.with(|b| b.set(0));
    crate::stream::STREAM_FULL_PARSE_COUNT.with(|c| c.set(0));

    let mut accumulated = String::new();
    let mut last_doc = MdDocument::default();
    for chunk in &chunks {
        let split = chunk.len().div_euclid(2);
        let mid = chunk.floor_char_boundary(split);
        let (first_half, second_half) = chunk.split_at(mid);
        accumulated.push_str(first_half);
        let mid_doc = parse_markdown_streaming_enriched(&accumulated);
        assert!(!mid_doc.is_empty());
        accumulated.push_str(second_half);
        last_doc = parse_markdown_streaming_enriched(&accumulated);
    }

    let parsed_bytes = crate::stream::STREAM_PARSED_BYTES.with(std::cell::Cell::get);
    let expected_doc = parse_markdown_enriched(&accumulated);
    assert_eq!(last_doc, expected_doc);
    assert!(
        parsed_bytes <= accumulated.len() * 6,
        "expected O(N) incremental tail parsing (<= {} bytes), got {parsed_bytes} bytes for N={}",
        accumulated.len() * 6,
        accumulated.len()
    );

    let switched = "Fresh turn with $\\alpha + \\beta$ after reset.";
    let switched_doc = parse_markdown_streaming_enriched(switched);
    assert_eq!(switched_doc, parse_markdown_enriched(switched));

    let mut with_forward_ref = String::from("Read the [Architecture Guide][arch] first.\n\n");
    let before_def_doc = parse_markdown_streaming_enriched(&with_forward_ref);
    assert!(!before_def_doc.is_empty());
    with_forward_ref.push_str("[arch]: https://example.com/arch\n");
    let resolved_doc = parse_markdown_streaming_enriched(&with_forward_ref);
    assert_eq!(resolved_doc, parse_markdown_enriched(&with_forward_ref));
}

#[test]
fn test_fenced_code_bracket_colon_does_not_bust_streaming_cache() {
    use std::fmt::Write as _;

    let fenced_backtick = concat!(
        "[Overview] TypeScript and Python snippets:\n\n",
        "```typescript\n",
        "type Dict = { [key: string]: number };\n",
        "const entries: [string, number][] = [];\n",
        "```\n\n",
        "~~~python\n",
        "match items:\n",
        "    case [x]:\n",
        "        return x\n",
        "~~~\n\n",
    );
    assert!(
        !contains_link_reference_definition(fenced_backtick),
        "bracket-colon tokens inside backtick or tilde fences must not trigger link-ref fallback"
    );

    let real_def = "See [spec][s].\n\n[s]: https://example.com/spec\n";
    assert!(
        contains_link_reference_definition(real_def),
        "real top-level link reference definition must be detected"
    );

    clear_streaming_enriched_cache_for_tests();
    let mut stream_buf = String::from("Intro paragraph with steady prefix.\n\n");
    for idx in 0..12_usize {
        writeln!(
            stream_buf,
            "```python\ndef f_{idx}(d):\n    [k]: list[int] = [1]\n    return d\n```\n"
        )
        .expect("write to String");
    }
    let initial = parse_markdown_streaming_enriched(&stream_buf);
    assert_ne!(initial.blocks.len(), 0);
    crate::stream::STREAM_PARSED_BYTES.with(|b| b.set(0));

    let delta = "Trailing paragraph after fenced snippets.\n";
    stream_buf.push_str(delta);
    let updated = parse_markdown_streaming_enriched(&stream_buf);
    assert_eq!(updated, parse_markdown_enriched(&stream_buf));

    let delta_parsed_bytes = crate::stream::STREAM_PARSED_BYTES.with(std::cell::Cell::get);
    assert!(
        delta_parsed_bytes < stream_buf.len().div_euclid(2),
        "fenced `]:` must hit incremental streaming cache (parsed {delta_parsed_bytes} bytes vs full {} bytes)",
        stream_buf.len()
    );
}

#[test]
fn test_interleaved_two_streams_both_hit_lru_streaming_cache() {
    use std::fmt::Write as _;

    clear_streaming_enriched_cache_for_tests();
    let mut reasoning_stream = String::new();
    let mut content_stream = String::new();
    for idx in 0..16_usize {
        writeln!(
            reasoning_stream,
            "Reasoning step {idx}: checking invariants and edge cases.\n"
        )
        .expect("write to String");
        writeln!(
            content_stream,
            "Answer section {idx}: presenting verified results cleanly.\n"
        )
        .expect("write to String");
    }

    let r0 = parse_markdown_streaming_enriched(&reasoning_stream);
    assert_ne!(r0.blocks.len(), 0);
    let c0 = parse_markdown_streaming_enriched(&content_stream);
    assert_ne!(c0.blocks.len(), 0);
    crate::stream::STREAM_PARSED_BYTES.with(|b| b.set(0));

    for tick in 0..8_usize {
        writeln!(reasoning_stream, "Reasoning delta {tick}.\n").expect("write to String");
        let r_doc = parse_markdown_streaming_enriched(&reasoning_stream);
        assert_eq!(r_doc, parse_markdown_enriched(&reasoning_stream));

        writeln!(content_stream, "Content delta {tick}.\n").expect("write to String");
        let c_doc = parse_markdown_streaming_enriched(&content_stream);
        assert_eq!(c_doc, parse_markdown_enriched(&content_stream));
    }

    let parsed_bytes = crate::stream::STREAM_PARSED_BYTES.with(std::cell::Cell::get);
    let full_reparse_cost = (reasoning_stream.len() + content_stream.len()) * 8;
    assert!(
        parsed_bytes < full_reparse_cost.div_euclid(4),
        "interleaved reasoning + content streams must both hit 4-slot LRU cache (parsed {parsed_bytes} bytes vs uncached ~{full_reparse_cost} bytes)"
    );
}
