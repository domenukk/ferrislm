// verification-level: V5
//! Comprehensive end-to-end verification of multi-language syntax highlighting,
//! Markdown rendering (GFM tables, task lists, alerts, ASCII art, streaming, linkification),
//! and LaTeX mathematical AST parsing & Unicode/ANSI rendering.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::HashSet;

use flm_markdown::{
    ColorMode, ColumnAlignment, HeadingLevel, HighlightedLine, ListKind, MathNode, MdBlock,
    MdInline, RenderOptions, ResourceLinkKind, StreamingMarkdown, TaskState, TokenKind,
    ansi::TokenPalette, highlight_latex, highlight_source_file, parse, parse_latex, render_ansi,
    render_html, render_math_ansi, render_math_unicode, split_inline_math,
};

fn collect_kinds(lines: &[HighlightedLine]) -> HashSet<TokenKind> {
    lines
        .iter()
        .flat_map(|l| l.spans.iter().map(|s| s.kind))
        .collect()
}

fn joined_lines(lines: &[HighlightedLine]) -> String {
    lines
        .iter()
        .map(HighlightedLine::text)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn multi_language_syntax_highlighting_covers_all_supported_languages() {
    let cases: &[(&str, &str, &[TokenKind])] = &[
        (
            "engine.rs",
            "#[derive(Debug)]\npub fn decode_step(x: &[f32]) -> usize {\n    let n = 42; // count\n    println!(\"ok\");\n    n\n}",
            &[
                TokenKind::Attribute,
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::Number,
                TokenKind::Comment,
                TokenKind::String,
            ],
        ),
        (
            "trainer.py",
            "@dataclass\ndef train_epoch(lr: float = 1e-4) -> bool:\n    # optimizer step\n    msg = \"done\"\n    return True",
            &[
                TokenKind::Attribute,
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Number,
                TokenKind::Comment,
                TokenKind::String,
                TokenKind::Constant,
            ],
        ),
        (
            "worker.ts",
            "export async function runWorker(limit: number = 16): Promise<boolean> {\n  // web worker\n  const label = \"ready\";\n  return true;\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::Number,
                TokenKind::Comment,
                TokenKind::String,
            ],
        ),
        (
            "kernel.wgsl",
            include_str!("../shaders/reader_highlight_fixture.wgsl"),
            &[
                TokenKind::Attribute,
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "composer.dart",
            "@immutable\nclass ChatComposer extends StatelessWidget {\n  // Flutter widget\n  final int maxLines = 8;\n  String label() => \"Send\";\n}",
            &[
                TokenKind::Attribute,
                TokenKind::Keyword,
                TokenKind::Type,
                TokenKind::Function,
                TokenKind::Number,
                TokenKind::String,
                TokenKind::Comment,
            ],
        ),
        (
            "MainActivity.kt",
            "@Override\nfun configureFlutterEngine(bridge: String): Int {\n    // Android bridge\n    val code = 200\n    return code\n}",
            &[
                TokenKind::Attribute,
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "kotlin",
            "fun computeScore(items: List<String>): Int {\n    // Kotlin fence token\n    val multiplier = 4\n    return multiplier\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "HostBridge.swift",
            "public class HostBridge {\n    // iOS bridge\n    let version: String = \"1.0\"\n    func start() -> Int { return 1 }\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Type,
                TokenKind::String,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "kernel.cpp",
            "#include <vector>\ntemplate <typename T>\nint32_t launch_kernel(const float* input, size_t n) {\n    // C++ template\n    return 0;\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Type,
                TokenKind::Function,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "server.go",
            "package main\nfunc serveHttp(port int) error {\n    // Go server\n    msg := \"listening\"\n    return nil\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Function,
                TokenKind::Type,
                TokenKind::String,
                TokenKind::Comment,
            ],
        ),
        (
            "Service.java",
            "public class Service {\n    // Java class\n    public static int compute(String input) {\n        return 42;\n    }\n}",
            &[
                TokenKind::Keyword,
                TokenKind::Type,
                TokenKind::Function,
                TokenKind::Number,
                TokenKind::Comment,
            ],
        ),
        (
            "Cargo.toml",
            "# Workspace manifest\n[package]\nname = \"flm-markdown\"\nenabled = true\nthreads = 4",
            &[
                TokenKind::Comment,
                TokenKind::String,
                TokenKind::Constant,
                TokenKind::Number,
            ],
        ),
        (
            "config.yaml",
            "# Model config\nmodel:\n  name: \"edge0-8b\"\n  layers: 24\n  stream: true\n",
            &[TokenKind::Comment, TokenKind::String, TokenKind::Number],
        ),
        (
            "package.json",
            "{\n  \"name\": \"ferrislm\",\n  \"version\": 2,\n  \"private\": true\n}",
            &[TokenKind::String, TokenKind::Number, TokenKind::Constant],
        ),
        (
            "schema.sql",
            "SELECT id, title FROM conversations WHERE turn_count >= 10; -- active",
            &[TokenKind::Keyword, TokenKind::Number, TokenKind::Comment],
        ),
        (
            "index.html",
            "<div class=\"card\"><span>Hello</span></div>",
            &[TokenKind::Tag, TokenKind::Attribute, TokenKind::String],
        ),
        (
            "styles.css",
            ".card {\n  display: flex;\n  padding: 12px;\n}",
            &[TokenKind::Number],
        ),
        (
            "deploy.sh",
            "#!/usr/bin/env bash\n# Deploy script\nfor i in 1 2 3; do\n  echo \"step $i\"\ndone\n",
            &[TokenKind::Comment, TokenKind::Keyword, TokenKind::String],
        ),
        (
            "formula.tex",
            "\\frac{\\alpha + \\beta}{\\sqrt{2}} = \\sum_{i=1}^{n} x_i",
            &[
                TokenKind::Keyword,
                TokenKind::Variable,
                TokenKind::Number,
                TokenKind::Operator,
            ],
        ),
    ];

    for &(lang_or_file, snippet, expected_kinds) in cases {
        let lines = highlight_source_file(lang_or_file, snippet);
        assert_eq!(
            joined_lines(&lines),
            snippet.trim_end_matches('\n'),
            "byte preservation failed for {lang_or_file}"
        );
        let actual_kinds = collect_kinds(&lines);
        for &expected in expected_kinds {
            assert!(
                actual_kinds.contains(&expected),
                "language {lang_or_file:?} missing expected token kind {expected:?}; got {actual_kinds:?} forlines={lines:?}"
            );
        }
    }
}

#[test]
fn markdown_full_constructs_streaming_and_linkification() {
    let md = "\
# Heading 1
## Heading 2

> [!IMPORTANT]
> Always verify GPU buffers before dispatch.

- [x] Pre-allocate `hazards_scratch`
- [ ] Run benchmark on `crates/flm-engine/src/prefill.rs#L10-L20`

| Tier | Model | Context | Speed |
| :--- | :---: | ---: | --- |
| Tiny | `qwen3.5-0.8b` | 128K | 140 tok/s |
| Medium | `edge0-8b` | 128K | 58 tok/s |

┌───────────┐     ┌───────────┐
│ Prefill   │ ──► │  Decode   │
└───────────┘     └───────────┘

See [crates/flm-chat/src/app.rs](crates/flm-chat/src/app.rs#L42-L50) and $E = mc^2$ (while $5 to $10 is currency).

$$\\mathcal{L}(\\theta) = \\frac{1}{N} \\sum_{i=1}^{N} \\sqrt[3]{x_i^2 + 1}$$
";

    let doc = parse(md);
    assert!(doc.blocks.iter().any(|b| matches!(
        b,
        MdBlock::Heading {
            level: HeadingLevel::H1,
            ..
        }
    )));
    assert!(doc.blocks.iter().any(|b| matches!(
        b,
        MdBlock::Heading {
            level: HeadingLevel::H2,
            ..
        }
    )));
    assert!(
        doc.blocks
            .iter()
            .any(|b| matches!(b, MdBlock::BlockQuote { .. }))
    );

    let list = doc
        .blocks
        .iter()
        .find_map(|b| match b {
            MdBlock::List { kind, items } => Some((kind, items)),
            _ => None,
        })
        .expect("task list must be parsed");
    assert_eq!(*list.0, ListKind::Bulleted);
    assert_eq!(list.1[0].task, Some(TaskState::Done));
    assert_eq!(list.1[1].task, Some(TaskState::Todo));

    let table = doc
        .blocks
        .iter()
        .find_map(|b| match b {
            MdBlock::Table {
                alignments,
                header,
                rows,
            } => Some((alignments, header, rows)),
            _ => None,
        })
        .expect("GFM table must be parsed");
    assert_eq!(
        table.0,
        &vec![
            ColumnAlignment::Left,
            ColumnAlignment::Center,
            ColumnAlignment::Right,
            ColumnAlignment::None,
        ]
    );
    assert_eq!(table.1.len(), 4);
    assert_eq!(table.2.len(), 2);

    // Unfenced Unicode box-drawing diagram promoted to `ascii` CodeBlock
    assert!(doc.blocks.iter().any(|b| matches!(
        b,
        MdBlock::CodeBlock {
            language: flm_markdown::CodeLanguage::Named(lang),
            ..
        } if lang == "ascii"
    )));

    // Auto-linkified `crates/flm-engine/src/prefill.rs#L10-L20` inside task list item
    let has_resource_file_link = doc.blocks.iter().any(|b| match b {
        MdBlock::List { items, .. } => items.iter().any(|item| {
            item.blocks.iter().any(|ib| match ib {
                MdBlock::Paragraph { inlines } => inlines.iter().any(|inl| {
                    matches!(
                        inl,
                        MdInline::ResourceLink {
                            kind: ResourceLinkKind::File {
                                line: Some(10),
                                end_line: Some(20),
                                ..
                            },
                            ..
                        }
                    )
                }),
                _ => false,
            })
        }),
        _ => false,
    });
    assert!(
        has_resource_file_link,
        "expected ResourceLink::File with line=10, end_line=20"
    );

    // Display math block
    assert!(doc.blocks.iter().any(|b| matches!(b, MdBlock::Math { .. })));

    // HTML & ANSI renderers succeed cleanly
    let html = render_html(&doc);
    assert!(html.contains("<table>"));
    assert!(html.contains("Heading 1"));

    let ansi = render_ansi(
        &doc,
        &RenderOptions {
            width: 80,
            color: ColorMode::Always,
        },
    );
    assert!(ansi.contains("Heading 1"));
    assert!(ansi.contains("Prefill"));

    // Streaming parser handles chunk-by-chunk deltas without dropping content
    let mut streamer = StreamingMarkdown::new();
    let chars: Vec<char> = md.chars().collect();
    for chunk in chars.chunks(15) {
        let piece: String = chunk.iter().collect();
        streamer.push(&piece);
        let tail = streamer.tail();
        assert!(!streamer.committed().is_empty() || !tail.blocks.is_empty());
    }
    let finished = streamer.finish();
    assert_eq!(finished.blocks.len(), doc.blocks.len());
}

#[test]
fn latex_math_ast_covers_fractions_radicals_scripts_matrices_operators_and_accents() {
    // 1. Fractions + Radicals with index
    let frac_sqrt = parse_latex(r"\frac{\sqrt[3]{x^2 + 1}}{\alpha + \beta}");
    assert!(matches!(frac_sqrt, MathNode::Fraction { .. }));
    let unicode = render_math_unicode(&frac_sqrt);
    assert!(unicode.contains('√'));
    assert!(unicode.contains('α'));
    assert!(unicode.contains('β'));

    // 2. Matrices (pmatrix, bmatrix, vmatrix, cases)
    let pmatrix = parse_latex(concat!(
        r"\begin{",
        "pmatrix}",
        r" a_{11} & a_{12} \\ a_{21} & a_{22} \end{",
        "pmatrix}"
    ));
    match &pmatrix {
        MathNode::Matrix {
            rows,
            left_delimiter,
            right_delimiter,
        } => {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].len(), 2);
            assert_eq!(left_delimiter, "(");
            assert_eq!(right_delimiter, ")");
        }
        other => panic!("expected Matrix node, got {other:?}"),
    }

    let cases = parse_latex(concat!(
        r"\begin{",
        "cases}",
        r" x^2 & x \geq 0 \\ -x & x < 0 \end{",
        "cases}"
    ));
    match &cases {
        MathNode::Matrix {
            rows,
            left_delimiter,
            right_delimiter,
        } => {
            assert_eq!(rows.len(), 2);
            assert_eq!(left_delimiter, "{");
            assert_eq!(right_delimiter, "");
        }
        other => panic!("expected Matrix node for cases, got {other:?}"),
    }

    // 3. Large operators, functions, accents, blackboard bold
    let complex = parse_latex(r"\sum_{i=1}^{N} \hat{w}_i \cdot \softmax(x_i) \in \mathbb{R}^{d}");
    let complex_unicode = render_math_unicode(&complex);
    assert!(complex_unicode.contains('∑'));
    assert!(complex_unicode.contains("softmax"));
    assert!(complex_unicode.contains('ℝ'));

    let ansi_math = render_math_ansi(&complex, &TokenPalette::default_dark(), "\x1b[0m");
    assert!(ansi_math.contains('∑'));
    assert!(ansi_math.contains("\x1b["));

    // 4. LaTeX token highlighter
    let highlighted = highlight_latex(r"\frac{\alpha + 42}{\sqrt{x}} % comment");
    let kinds = collect_kinds(&highlighted);
    assert!(kinds.contains(&TokenKind::Keyword));
    assert!(kinds.contains(&TokenKind::Number));
    assert!(kinds.contains(&TokenKind::Comment));

    // 5. Currency guard vs inline math
    let segments = split_inline_math("Price is $5 to $10, whereas $x_1 + y_1 = 0$ is math.");
    assert_eq!(segments.len(), 3);
}
