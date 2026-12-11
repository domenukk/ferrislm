// verification-level: V5
//! L94.A.2 acceptance test: context-guarded `linkify_blocks` recognizers and `WorkspaceFileSet`
//! zero-false-positive validation.
#![cfg(test)]

use flm_markdown::{
    LinkifierConfig, MdBlock, MdInline, ResourceLinkKind, WorkspaceFileSet, linkify_blocks,
    parse_raw, parse_with_linkifier,
};

fn collect_resource_links(blocks: &[MdBlock]) -> Vec<(ResourceLinkKind, String, String)> {
    let mut links = Vec::new();
    for block in blocks {
        match block {
            MdBlock::Paragraph { inlines } | MdBlock::Heading { inlines, .. } => {
                collect_inlines(inlines, &mut links);
            }
            MdBlock::BlockQuote { blocks: nested } => {
                links.extend(collect_resource_links(nested));
            }
            MdBlock::List { items, .. } => {
                for item in items {
                    links.extend(collect_resource_links(&item.blocks));
                }
            }
            MdBlock::Table { header, rows, .. } => {
                for cell in header {
                    collect_inlines(cell, &mut links);
                }
                for row in rows {
                    for cell in row {
                        collect_inlines(cell, &mut links);
                    }
                }
            }
            MdBlock::CodeBlock { .. }
            | MdBlock::Math { .. }
            | MdBlock::ThematicBreak
            | MdBlock::Html { .. } => {}
        }
    }
    links
}

fn collect_inlines(inlines: &[MdInline], out: &mut Vec<(ResourceLinkKind, String, String)>) {
    for inline in inlines {
        match inline {
            MdInline::ResourceLink {
                kind,
                label,
                raw_text,
            } => {
                out.push((kind.clone(), label.clone(), raw_text.clone()));
            }
            MdInline::Emphasis(children)
            | MdInline::Strong(children)
            | MdInline::Strikethrough(children)
            | MdInline::Link { children, .. } => {
                collect_inlines(children, out);
            }
            MdInline::Text(_)
            | MdInline::Code(_)
            | MdInline::Math { .. }
            | MdInline::Image { .. }
            | MdInline::SoftBreak
            | MdInline::HardBreak
            | MdInline::TaskMarker(_) => {}
        }
    }
}

#[test]
fn recognizes_workspace_paths_rustc_python_blocks_calls_urls_and_symbols() {
    let ws = WorkspaceFileSet::from_paths([
        "crates/flm-agent/src/lib.rs",
        "file.rs",
        "a.py",
        "crates/flm-chat/src/app.rs",
    ])
    .with_workspace_root("/workspace");
    let cfg = LinkifierConfig::new().with_workspace_files(ws);

    let markdown = "\
Check crates/flm-agent/src/lib.rs:42:10 and file.rs#L10-L20.
Compiler output: --> path:18:5
Traceback: File \"a.py\", line 7
Terminal #b_12 and tool #call_3.
Read https://en.wikipedia.org/wiki/Rust_(programming_language)!) and `ChatApp::send_message` or `crates/flm-chat/src/app.rs`.";

    let doc = parse_with_linkifier(markdown, &cfg);
    let links = collect_resource_links(&doc.blocks);

    // 1. crates/flm-agent/src/lib.rs:42:10
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::File {
            raw_path,
            resolved_path: Some(resolved),
            line: Some(42),
            column: Some(10),
            end_line: None,
        } if raw_path == "crates/flm-agent/src/lib.rs"
            && resolved == "/workspace/crates/flm-agent/src/lib.rs"
    )));

    // 2. file.rs#L10-L20 (with trailing `.` stripped)
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::File {
            raw_path,
            resolved_path: Some(resolved),
            line: Some(10),
            column: None,
            end_line: Some(20),
        } if raw_path == "file.rs" && resolved == "/workspace/file.rs"
    )));

    // 3. rustc `--> path:18:5`
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::File {
            raw_path,
            line: Some(18),
            column: Some(5),
            end_line: None,
            ..
        } if raw_path == "path"
    )));

    // 4. Python `File "a.py", line 7`
    assert!(links.iter().any(|(kind, label, _)| matches!(
        kind,
        ResourceLinkKind::File {
            raw_path,
            resolved_path: Some(resolved),
            line: Some(7),
            column: None,
            end_line: None,
        } if raw_path == "a.py" && resolved == "/workspace/a.py" && label == "a.py:7"
    )));

    // 5. Terminal block `#b_12`
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::TerminalBlock {
            session_id: None,
            block_id,
            line_range: None,
        } if block_id == "b_12"
    )));

    // 6. Tool call `#call_3` (with trailing `.` stripped)
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::ToolCall {
            call_id: Some(call_id),
            ..
        } if call_id == "call_3"
    )));

    // 7. Wikipedia URL with balanced parentheses and stripped trailing `!)`
    assert!(links.iter().any(|(kind, label, _)| matches!(
        kind,
        ResourceLinkKind::Web { url, domain }
            if url == "https://en.wikipedia.org/wiki/Rust_(programming_language)"
                && domain == "en.wikipedia.org"
                && label == "https://en.wikipedia.org/wiki/Rust_(programming_language)"
    )));

    // 8. Single-token `MdInline::Code` promotion for `ChatApp::send_message` and `crates/flm-chat/src/app.rs`
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::Symbol { symbol, .. } if symbol == "ChatApp::send_message"
    )));
    assert!(links.iter().any(|(kind, _, _)| matches!(
        kind,
        ResourceLinkKind::File { raw_path, .. } if raw_path == "crates/flm-chat/src/app.rs"
    )));
}

#[test]
fn zero_false_positives_on_versions_ratios_localhost_unverified_files_and_existing_links() {
    let ws = WorkspaceFileSet::from_paths(["crates/flm-agent/src/lib.rs"])
        .with_workspace_root("/workspace")
        .with_strict_paths(true);
    let cfg = LinkifierConfig::new().with_workspace_files(ws);

    let input = "\
Release v1.2.3 and v0.4.0-alpha.1 with aspect ratio 16:9 and 4:3 at 12:30.
Dev server at http://localhost:8080 and http://127.0.0.1:3000/ without paths.
Unverified bare files nonexistent.rs, mystery.py:12, and `unverified.rs` must stay plain.
Existing [crates/flm-agent/src/lib.rs:42](https://example.com/keep) and ![crates/flm-agent/src/lib.rs](img.png) must never mutate.";

    let mut doc = parse_raw(input);
    linkify_blocks(&mut doc.blocks, &cfg);

    let links = collect_resource_links(&doc.blocks);
    assert!(
        links.is_empty(),
        "expected zero ResourceLink false positives, got: {links:?}"
    );

    // Verify existing Link and Image nodes are completely untouched and hold no ResourceLink children
    assert!(matches!(
        doc.blocks.first(),
        Some(MdBlock::Paragraph { .. })
    ));
    let inlines = match doc.blocks.first() {
        Some(MdBlock::Paragraph { inlines }) => inlines.as_slice(),
        _ => &[],
    };
    let mut saw_link = false;
    let mut saw_image = false;
    for inline in inlines {
        if let MdInline::Link {
            url,
            title,
            children,
        } = inline
        {
            saw_link = true;
            assert_eq!(url, "https://example.com/keep");
            assert_eq!(*title, None);
            assert_eq!(
                *children,
                vec![MdInline::Text("crates/flm-agent/src/lib.rs:42".to_owned())]
            );
        }
        if let MdInline::Image { url, alt } = inline {
            saw_image = true;
            assert_eq!(url, "img.png");
            assert_eq!(alt, "crates/flm-agent/src/lib.rs");
        }
    }
    assert!(saw_link && saw_image);
}
