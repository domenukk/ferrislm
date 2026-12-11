// verification-level: V5
//! L94.A.1 acceptance test: serde round-trip and AST construction for `SourceRange`,
//! `MdInline::ResourceLink`, and all 7 `ResourceLinkKind` variants.
#![cfg(test)]

use flm_markdown::{MdBlock, MdDocument, MdInline, ResourceLinkKind, SourceRange};

#[test]
fn source_range_construction_and_containment() {
    let range = SourceRange::new(10, 20);
    assert_eq!(range.start_line, 10);
    assert_eq!(range.end_line, 20);
    assert!(!range.contains(9));
    assert!(range.contains(10));
    assert!(range.contains(15));
    assert!(range.contains(20));
    assert!(!range.contains(21));

    let single = SourceRange::single_line(42);
    assert_eq!(single.start_line, 42);
    assert_eq!(single.end_line, 42);
    assert!(single.contains(42));
}

#[test]
fn all_seven_resource_link_kinds_serde_round_trip_and_ast_construction()
-> Result<(), Box<dyn std::error::Error>> {
    let variants = vec![
        ResourceLinkKind::File {
            raw_path: "crates/flm-agent/src/lib.rs".to_owned(),
            resolved_path: Some("/workspace/crates/flm-agent/src/lib.rs".to_owned()),
            line: Some(42),
            column: Some(10),
            end_line: Some(50),
        },
        ResourceLinkKind::Web {
            url: "https://en.wikipedia.org/wiki/Rust_(programming_language)".to_owned(),
            domain: "en.wikipedia.org".to_owned(),
        },
        ResourceLinkKind::ToolCall {
            tool_name: "read_file".to_owned(),
            call_id: Some("call_01".to_owned()),
        },
        ResourceLinkKind::TerminalBlock {
            session_id: Some("term_001".to_owned()),
            block_id: "b_42".to_owned(),
            line_range: Some(SourceRange::new(10, 25)),
        },
        ResourceLinkKind::PythonExecution {
            exec_id: "exec_001".to_owned(),
        },
        ResourceLinkKind::Artifact {
            artifact_id: "bench_report.md".to_owned(),
            title: Some("Benchmark Report".to_owned()),
        },
        ResourceLinkKind::Symbol {
            symbol: "ChatApp::send_message".to_owned(),
            resolved_path: Some("/workspace/crates/flm-chat/src/app.rs".to_owned()),
            line: Some(128),
        },
    ];

    assert_eq!(variants.len(), 7);

    let expected_slugs = [
        "file",
        "web",
        "tool_call",
        "terminal_block",
        "python_execution",
        "artifact",
        "symbol",
    ];

    let mut inlines = Vec::with_capacity(variants.len());
    for (idx, kind) in variants.iter().enumerate() {
        assert_eq!(Some(kind.kind_slug()), expected_slugs.get(idx).copied());
        let label = format!("label_{idx}");
        let raw_text = format!("raw_{idx}");
        let node = MdInline::ResourceLink {
            kind: kind.clone(),
            label,
            raw_text,
        };
        let encoded = serde_json::to_string(&node)?;
        let decoded: MdInline = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, node);
        inlines.push(node);
    }

    let doc = MdDocument::new(vec![MdBlock::Paragraph {
        inlines: inlines.clone(),
    }]);
    let doc_json = serde_json::to_string_pretty(&doc)?;
    let round_tripped: MdDocument = serde_json::from_str(&doc_json)?;
    assert_eq!(round_tripped, doc);

    assert_eq!(
        MdInline::plain_text(&inlines),
        "label_0label_1label_2label_3label_4label_5label_6"
    );
    Ok(())
}
