// verification-level: V1
//! L94.D.1 acceptance test: property & fuzz harness for `flm_markdown::linkify_blocks` across
//! 1,000+ adversarial Markdown and multi-byte UTF-8 inputs.
#![cfg(test)]

use std::num::NonZeroUsize;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_markdown::{
    AnsiTheme, ColorMode, LinkifierConfig, MdBlock, MdDocument, MdInline, RenderOptions,
    WorkspaceFileSet, linkify_blocks, parse_raw, render_ansi_with_theme, render_html,
};

const FUZZ_SEED: u64 = 0x94D1_F022_C0DE_CAFE;
const FUZZ_ITERATIONS: usize = 1200;

const ADVERSARIAL_TOKENS: &[&str] = &[
    "crates/flm-agent/src/lib.rs:42:10",
    "file.rs#L10-L20",
    "--> path:18:5",
    "File \"a.py\", line 7",
    "#b_12",
    "#call_3",
    "https://en.wikipedia.org/wiki/Rust_(programming_language)",
    "https://example.com/path(with(nested)parens)!)",
    "http://localhost:8080",
    "http://localhost:8080/api/v1/status",
    "v1.2.3",
    "16:9",
    "ChatApp::send_message",
    "`crates/flm-agent/src/lib.rs`",
    "`ChatApp::send_message`",
    "`unverified.rs`",
    "[existing link](https://example.com/crates/flm-agent/src/lib.rs:10)",
    "![existing image](crates/flm-agent/src/lib.rs)",
    "🦀",
    "漢字",
    "é",
    "Ω",
    "Ж",
    "⚡",
    "\u{200d}",
    "\u{0301}",
    "(",
    ")",
    "(((",
    ")))",
    "[",
    "]",
    ":",
    "::",
    ":::",
    "#L",
    "#L0-L0",
    "/",
    "//",
    ".",
    ",",
    ";",
    "!",
    "?",
    "\"\"",
    "File \"\", line 0",
    "--> :0:0",
];

fn extract_markdown_links_and_images(blocks: &[MdBlock]) -> Vec<MdInline> {
    let mut out = Vec::new();
    for block in blocks {
        match block {
            MdBlock::Paragraph { inlines } | MdBlock::Heading { inlines, .. } => {
                extract_from_inlines(inlines, &mut out);
            }
            MdBlock::BlockQuote { blocks: nested } => {
                out.extend(extract_markdown_links_and_images(nested));
            }
            MdBlock::List { items, .. } => {
                for item in items {
                    out.extend(extract_markdown_links_and_images(&item.blocks));
                }
            }
            MdBlock::Table { header, rows, .. } => {
                for cell in header {
                    extract_from_inlines(cell, &mut out);
                }
                for row in rows {
                    for cell in row {
                        extract_from_inlines(cell, &mut out);
                    }
                }
            }
            MdBlock::CodeBlock { .. }
            | MdBlock::Math { .. }
            | MdBlock::ThematicBreak
            | MdBlock::Html { .. } => {}
        }
    }
    out
}

fn extract_from_inlines(inlines: &[MdInline], out: &mut Vec<MdInline>) {
    for inline in inlines {
        match inline {
            MdInline::Link { .. } | MdInline::Image { .. } => out.push(inline.clone()),
            MdInline::Emphasis(children)
            | MdInline::Strong(children)
            | MdInline::Strikethrough(children) => extract_from_inlines(children, out),
            MdInline::Text(_)
            | MdInline::Code(_)
            | MdInline::Math { .. }
            | MdInline::ResourceLink { .. }
            | MdInline::SoftBreak
            | MdInline::HardBreak
            | MdInline::TaskMarker(_) => {}
        }
    }
}

fn generate_adversarial_markdown(rng: &mut RomuDuoJrRand) -> String {
    let token_pool_len = NonZeroUsize::new(ADVERSARIAL_TOKENS.len()).unwrap_or(NonZeroUsize::MIN);
    let max_tokens = NonZeroUsize::new(24).unwrap_or(NonZeroUsize::MIN);
    let count = rng.below(max_tokens) + 1;
    let mut out = String::new();
    for i in 0..count {
        let token: &str = ADVERSARIAL_TOKENS
            .get(rng.below(token_pool_len))
            .copied()
            .unwrap_or("");
        out.push_str(token);
        if i % 4 == 0 {
            out.push(' ');
        } else if i % 7 == 0 {
            out.push('\n');
        }
    }
    out
}

#[test]
fn linkify_blocks_utf8_safety_idempotency_and_link_preservation_across_1200_inputs() {
    let ws = WorkspaceFileSet::from_paths(["crates/flm-agent/src/lib.rs", "file.rs", "a.py"])
        .with_workspace_root("/workspace");
    let cfg = LinkifierConfig::new().with_workspace_files(ws);
    let mut rng = RomuDuoJrRand::with_seed(FUZZ_SEED);

    let render_opts = RenderOptions {
        width: 60,
        color: ColorMode::Always,
    };
    let osc8_theme = AnsiTheme::default_dark().with_osc8_hyperlinks(true);

    for iteration in 0..FUZZ_ITERATIONS {
        let input = generate_adversarial_markdown(&mut rng);
        let raw_doc = parse_raw(&input);
        let original_links_and_images = extract_markdown_links_and_images(&raw_doc.blocks);

        // First linkification pass
        let mut once_blocks = raw_doc.blocks;
        linkify_blocks(&mut once_blocks, &cfg);

        // Second linkification pass (must be strictly idempotent)
        let mut twice_blocks = once_blocks.clone();
        linkify_blocks(&mut twice_blocks, &cfg);

        assert_eq!(
            twice_blocks, once_blocks,
            "idempotency violation at iteration {iteration} for input: {input:?}"
        );

        // Existing Markdown Link and Image nodes must be preserved identically
        let post_links_and_images = extract_markdown_links_and_images(&once_blocks);
        assert_eq!(
            post_links_and_images, original_links_and_images,
            "structural link/image mutation at iteration {iteration} for input: {input:?}"
        );

        // Verify ANSI (OSC 8) and HTML renderers never panic on the enriched AST
        let enriched_doc = MdDocument::new(once_blocks);
        let ansi = render_ansi_with_theme(&enriched_doc, &render_opts, &osc8_theme);
        let html = render_html(&enriched_doc);
        if !enriched_doc.is_empty() {
            assert!(!ansi.is_empty() || !html.is_empty());
        }
    }
}
