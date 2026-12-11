// verification-level: V5
//! Parser coverage: every block and inline kind, GFM extensions, HTML literalness, serde.
#![cfg(test)]

use flm_markdown::{
    CodeLanguage, ColumnAlignment, HeadingLevel, ListItem, ListKind, MdBlock, MdDocument, MdInline,
    TaskState, TokenKind, parse,
};

fn text(s: &str) -> MdInline {
    MdInline::Text(s.to_owned())
}

const fn paragraph(inlines: Vec<MdInline>) -> MdBlock {
    MdBlock::Paragraph { inlines }
}

const fn item(blocks: Vec<MdBlock>) -> ListItem {
    ListItem { task: None, blocks }
}

fn code_text(block: &MdBlock) -> String {
    assert!(
        matches!(block, MdBlock::CodeBlock { .. }),
        "expected code block, got {block:?}"
    );
    let MdBlock::CodeBlock { lines, .. } = block else {
        return String::new();
    };
    lines
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|s| s.text.as_str())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn paragraphs_and_inline_styles() {
    let doc = parse("plain *em* **strong** ~~gone~~ `code` a\\\nb\nc");
    assert_eq!(
        doc.blocks,
        vec![paragraph(vec![
            text("plain "),
            MdInline::Emphasis(vec![text("em")]),
            text(" "),
            MdInline::Strong(vec![text("strong")]),
            text(" "),
            MdInline::Strikethrough(vec![text("gone")]),
            text(" "),
            MdInline::Code("code".to_owned()),
            text(" a"),
            MdInline::HardBreak,
            text("b"),
            MdInline::SoftBreak,
            text("c"),
        ])]
    );
}

#[test]
fn headings_all_levels_and_setext() {
    let doc = parse("# H1\n## H2\n### H3\n#### H4\n##### H5\n###### H6\n\nSetext\n======\n");
    let levels: Vec<HeadingLevel> = doc
        .blocks
        .iter()
        .filter_map(|block| match block {
            MdBlock::Heading { level, .. } => Some(*level),
            _ => None,
        })
        .collect();
    assert_eq!(
        levels,
        vec![
            HeadingLevel::H1,
            HeadingLevel::H2,
            HeadingLevel::H3,
            HeadingLevel::H4,
            HeadingLevel::H5,
            HeadingLevel::H6,
            HeadingLevel::H1,
        ]
    );
    assert_eq!(HeadingLevel::H4.depth(), 4);
}

#[test]
fn links_images_and_custom_schemes_survive() {
    let doc = parse(
        "[docs](https://example.com/a?b=1 \"Title\") ![alt *x*](img.png) [step 3](trajectory://run/abc?turn=3) <https://auto.link>",
    );
    assert!(matches!(&doc.blocks[0], MdBlock::Paragraph { .. }));
    let MdBlock::Paragraph { inlines } = &doc.blocks[0] else {
        return;
    };
    assert_eq!(
        inlines[0],
        MdInline::Link {
            url: "https://example.com/a?b=1".to_owned(),
            title: Some("Title".to_owned()),
            children: vec![text("docs")],
        }
    );
    assert_eq!(
        inlines[2],
        MdInline::Image {
            url: "img.png".to_owned(),
            alt: "alt x".to_owned(),
        }
    );
    assert_eq!(
        inlines[4],
        MdInline::Link {
            url: "trajectory://run/abc?turn=3".to_owned(),
            title: None,
            children: vec![text("step 3")],
        }
    );
    assert_eq!(
        inlines[6],
        MdInline::Link {
            url: "https://auto.link".to_owned(),
            title: None,
            children: vec![text("https://auto.link")],
        }
    );
}

#[test]
fn block_quotes_nest_and_rules_are_breaks() {
    let doc = parse("> quoted\n>\n> > deeper\n\n---\n");
    assert_eq!(
        doc.blocks,
        vec![
            MdBlock::BlockQuote {
                blocks: vec![
                    paragraph(vec![text("quoted")]),
                    MdBlock::BlockQuote {
                        blocks: vec![paragraph(vec![text("deeper")])]
                    },
                ]
            },
            MdBlock::ThematicBreak,
        ]
    );
}

#[test]
fn nested_and_numbered_lists() {
    let doc = parse("1. one\n2. two\n   - a\n   - b\n\n     loose para\n3. three\n");
    assert!(matches!(&doc.blocks[0], MdBlock::List { .. }));
    let MdBlock::List { kind, items } = &doc.blocks[0] else {
        return;
    };
    assert_eq!(*kind, ListKind::Numbered { start: 1 });
    assert_eq!(items.len(), 3);
    assert_eq!(items[0], item(vec![paragraph(vec![text("one")])]));
    let nested = &items[1].blocks[1];
    assert!(matches!(nested, MdBlock::List { .. }));
    let MdBlock::List {
        kind: nested_kind,
        items: nested_items,
    } = nested
    else {
        return;
    };
    assert_eq!(*nested_kind, ListKind::Bulleted);
    assert_eq!(nested_items.len(), 2);
    assert_eq!(
        nested_items[1].blocks,
        vec![
            paragraph(vec![text("b")]),
            paragraph(vec![text("loose para")])
        ]
    );
    let start_at_seven = parse("7) seven\n8) eight\n");
    assert!(matches!(
        &start_at_seven.blocks[0],
        MdBlock::List {
            kind: ListKind::Numbered { start: 7 },
            ..
        }
    ));
}

#[test]
fn task_lists_attach_state_to_items() {
    let doc = parse("- [x] done\n- [ ] todo\n- plain\n\n- [ ] loose\n\n  more\n");
    assert!(matches!(&doc.blocks[0], MdBlock::List { .. }));
    let MdBlock::List { items, .. } = &doc.blocks[0] else {
        return;
    };
    assert_eq!(items[0].task, Some(TaskState::Done));
    assert_eq!(items[0].blocks, vec![paragraph(vec![text("done")])]);
    assert_eq!(items[1].task, Some(TaskState::Todo));
    assert_eq!(items[2].task, None);
    assert_eq!(items[3].task, Some(TaskState::Todo));
    assert_eq!(items[3].blocks.len(), 2);
    let no_marker_inline = |blocks: &[MdBlock]| {
        blocks.iter().all(|block| match block {
            MdBlock::Paragraph { inlines } => {
                !inlines.iter().any(|i| matches!(i, MdInline::TaskMarker(_)))
            }
            _ => true,
        })
    };
    assert!(items.iter().all(|item| no_marker_inline(&item.blocks)));
}

#[test]
fn gfm_table_with_alignments() {
    let doc = parse(
        "| Left | Center | Right | Default |\n|:-----|:------:|------:|---------|\n| a | **b** | c | d |\n| 1 | 2 |\n",
    );
    assert!(matches!(&doc.blocks[0], MdBlock::Table { .. }));
    let MdBlock::Table {
        alignments,
        header,
        rows,
    } = &doc.blocks[0]
    else {
        return;
    };
    assert_eq!(
        alignments,
        &vec![
            ColumnAlignment::Left,
            ColumnAlignment::Center,
            ColumnAlignment::Right,
            ColumnAlignment::None,
        ]
    );
    assert_eq!(header.len(), 4);
    assert_eq!(header[0], vec![text("Left")]);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][1], vec![MdInline::Strong(vec![text("b")])]);
    assert_eq!(rows[1].len(), 4, "short rows are padded by pulldown");
}

#[test]
fn fences_with_and_without_language() {
    let doc = parse(
        "```rust\nfn main() {}\n```\n\n```\nno lang\n```\n\n    indented\n\n~~~py\nprint(1)\n~~~\n",
    );
    assert_eq!(doc.blocks.len(), 4);
    assert!(matches!(&doc.blocks[0], MdBlock::CodeBlock { .. }));
    let MdBlock::CodeBlock { language, lines } = &doc.blocks[0] else {
        return;
    };
    assert_eq!(*language, CodeLanguage::Named("rust".to_owned()));
    assert!(
        lines[0]
            .spans
            .iter()
            .any(|s| s.kind == TokenKind::Keyword && s.text == "fn")
    );
    assert!(matches!(
        &doc.blocks[1],
        MdBlock::CodeBlock {
            language: CodeLanguage::Plain,
            ..
        }
    ));
    assert_eq!(code_text(&doc.blocks[1]), "no lang");
    assert!(matches!(
        &doc.blocks[2],
        MdBlock::CodeBlock {
            language: CodeLanguage::Plain,
            ..
        }
    ));
    assert_eq!(code_text(&doc.blocks[2]), "indented");
    assert!(matches!(
        &doc.blocks[3],
        MdBlock::CodeBlock { language: CodeLanguage::Named(name), .. } if name == "py"
    ));
}

#[test]
fn unknown_language_keeps_label_and_bytes() {
    let source = include_str!("../shaders/unknown_lang_fixture.wgsl");
    let doc = parse(&format!("```wgsl\n{source}```\n"));
    assert!(matches!(&doc.blocks[0], MdBlock::CodeBlock { .. }));
    let MdBlock::CodeBlock { language, lines } = &doc.blocks[0] else {
        return;
    };
    assert_eq!(*language, CodeLanguage::Named("wgsl".to_owned()));
    assert!(
        lines
            .iter()
            .all(|line| line.spans.iter().all(|s| s.kind == TokenKind::Plain))
    );
    assert_eq!(code_text(&doc.blocks[0]), source.trim_end_matches('\n'));
    assert_eq!(lines.len(), 4);
    assert!(
        lines[2].spans.is_empty(),
        "blank line preserved as empty span list"
    );
}

#[test]
fn html_is_literal_never_interpreted() {
    let doc =
        parse("<div class=\"x\">\n<b>bold</b>\n</div>\n\ninline <script>alert(1)</script> text\n");
    assert_eq!(
        doc.blocks[0],
        MdBlock::Html {
            raw: "<div class=\"x\">\n<b>bold</b>\n</div>\n".to_owned()
        }
    );
    assert_eq!(
        doc.blocks[1],
        paragraph(vec![text("inline <script>alert(1)</script> text")])
    );
}

#[test]
fn disabled_extensions_stay_literal() {
    let doc = parse("Footnote[^1] and \"smart\" -- dashes $x^2$\n");
    assert_eq!(
        doc.blocks[0],
        paragraph(vec![
            text("Footnote[^1] and \"smart\" -- dashes "),
            MdInline::Math {
                latex: "x^2".to_owned(),
                display: false,
                ast: flm_markdown::parse_latex("x^2"),
            },
        ])
    );
    // Without the footnote extension a `[^1]: note` line is a plain CommonMark link reference
    // definition, so the reference degrades to an ordinary link rather than a footnote node.
    let doc = parse("See[^1].\n\n[^1]: note\n");
    assert_eq!(
        doc.blocks,
        vec![paragraph(vec![
            text("See"),
            MdInline::Link {
                url: "note".to_owned(),
                title: None,
                children: vec![text("^1")],
            },
            text("."),
        ])]
    );
}

#[test]
fn math_with_underscores_and_asterisks_is_shielded_from_commonmark_emphasis() {
    let doc = parse(
        "Compute $x_1 + x_2 = y_1 * y_2$ and \\(a_i * b_i\\).\n\n$$\\sum_{i=1}^{n} x_i^2$$\n",
    );
    assert_eq!(
        doc.blocks,
        vec![
            paragraph(vec![
                text("Compute "),
                MdInline::Math {
                    latex: "x_1 + x_2 = y_1 * y_2".to_owned(),
                    display: false,
                    ast: flm_markdown::parse_latex("x_1 + x_2 = y_1 * y_2"),
                },
                text(" and "),
                MdInline::Math {
                    latex: "a_i * b_i".to_owned(),
                    display: false,
                    ast: flm_markdown::parse_latex("a_i * b_i"),
                },
                text("."),
            ]),
            MdBlock::Math {
                latex: "\\sum_{i=1}^{n} x_i^2".to_owned(),
                ast: flm_markdown::parse_latex("\\sum_{i=1}^{n} x_i^2"),
            },
        ]
    );
}

#[test]
fn math_shielding_preserves_inline_code_fences_urls_and_currency() {
    let doc = parse(
        "Use `$$x_1$$` and `\\[y_1\\]` in code, cost is $50 ($y_1$ tax), env $SHELL vs `echo $USER`, and [docs](https://example.com/$a$/$b$) with [$z_1$](https://example.com).\n\n~~~py\nx = \"\\[a_1 + b_1\\]\"\n~~~\n\n```latex\n\\frac{a_1}{b_1}\n```\n",
    );
    assert_eq!(doc.blocks.len(), 3);
    assert_eq!(
        doc.blocks[0],
        paragraph(vec![
            text("Use "),
            MdInline::Code("$$x_1$$".to_owned()),
            text(" and "),
            MdInline::Code("\\[y_1\\]".to_owned()),
            text(" in code, cost is $50 ("),
            MdInline::Math {
                latex: "y_1".to_owned(),
                display: false,
                ast: flm_markdown::parse_latex("y_1"),
            },
            text(" tax), env $SHELL vs "),
            MdInline::Code("echo $USER".to_owned()),
            text(", and "),
            MdInline::Link {
                url: "https://example.com/$a$/$b$".to_owned(),
                title: None,
                children: vec![text("docs")],
            },
            text(" with "),
            MdInline::Link {
                url: "https://example.com".to_owned(),
                title: None,
                children: vec![MdInline::Math {
                    latex: "z_1".to_owned(),
                    display: false,
                    ast: flm_markdown::parse_latex("z_1"),
                }],
            },
            text("."),
        ])
    );
    assert_eq!(code_text(&doc.blocks[1]), "x = \"\\[a_1 + b_1\\]\"");
    assert_eq!(
        doc.blocks[2],
        MdBlock::Math {
            latex: "\\frac{a_1}{b_1}".to_owned(),
            ast: flm_markdown::parse_latex("\\frac{a_1}{b_1}"),
        }
    );

    let streaming_doc =
        flm_markdown::parse_markdown_streaming_enriched("Intro\n\n$$\n\\frac{x_1 + 1}{y_1");
    assert_eq!(
        streaming_doc.blocks,
        vec![
            paragraph(vec![text("Intro")]),
            MdBlock::Math {
                latex: "\\frac{x_1 + 1}{y_1".to_owned(),
                ast: flm_markdown::parse_latex("\\frac{x_1 + 1}{y_1"),
            },
        ]
    );
}

#[test]
fn serde_round_trip_preserves_document() {
    let doc = parse(
        "# T\n\n- [x] a `b` [c](trajectory://x)\n\n| h |\n|:-:|\n| 1 |\n\n```rust\nlet x = 1;\n```\n\n> q\n\n---\n\n<hr>\n",
    );
    let json = serde_json::to_string(&doc).expect("serialize");
    let back: MdDocument = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, doc);
    assert!(json.contains("\"Keyword\""));
}

#[test]
fn empty_and_whitespace_documents() {
    assert_eq!(parse(""), MdDocument::default());
    assert!(parse("   \n\n\t\n").is_empty());
}
