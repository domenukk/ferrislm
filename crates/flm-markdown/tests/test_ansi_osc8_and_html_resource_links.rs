// verification-level: V5
//! L94.B.1 acceptance test: OSC 8 terminal hyperlinks in `crates/flm-markdown/src/ansi/` and
//! HTML `data-resource-kind` attributes in `crates/flm-markdown/src/html.rs`.
#![cfg(test)]

use flm_markdown::{
    AnsiTheme, ColorMode, MdBlock, MdDocument, MdInline, OSC8_CLOSE, OSC8_OPEN_PREFIX,
    RenderOptions, ResourceLinkKind, SGR_UNDERLINE_BLUE, SourceRange, render_ansi_with_theme,
    render_html,
};

#[test]
fn ansi_emits_exact_osc8_sequences_when_enabled_and_underline_fallback_when_disabled() {
    let file_link = MdInline::ResourceLink {
        kind: ResourceLinkKind::File {
            raw_path: "src/lib.rs".to_owned(),
            resolved_path: Some("/abs/path".to_owned()),
            line: Some(18),
            column: None,
            end_line: None,
        },
        label: "label".to_owned(),
        raw_text: "src/lib.rs:18".to_owned(),
    };

    let web_link = MdInline::ResourceLink {
        kind: ResourceLinkKind::Web {
            url: "https://crates.io/crates/tokio".to_owned(),
            domain: "crates.io".to_owned(),
        },
        label: "https://crates.io/crates/tokio".to_owned(),
        raw_text: "https://crates.io/crates/tokio".to_owned(),
    };

    let doc = MdDocument::new(vec![MdBlock::Paragraph {
        inlines: vec![file_link, MdInline::Text(" ".to_owned()), web_link],
    }]);

    let opts = RenderOptions {
        width: 120,
        color: ColorMode::Always,
    };

    // 1. With osc8_hyperlinks == true
    let osc8_theme = AnsiTheme::default_dark().with_osc8_hyperlinks(true);
    let rendered_osc8 = render_ansi_with_theme(&doc, &opts, &osc8_theme);

    assert!(
        rendered_osc8.contains(concat!(
            "\x1b]8;;file://",
            "/abs/path#L18\x1b\\label\x1b]8;;\x1b\\"
        )),
        "missing exact File OSC 8 sequence in: {rendered_osc8:?}"
    );
    assert!(
        rendered_osc8.contains(
            "\x1b]8;;https://crates.io/crates/tokio\x1b\\https://crates.io/crates/tokio\x1b]8;;\x1b\\"
        ),
        "missing exact Web OSC 8 sequence in: {rendered_osc8:?}"
    );

    // 2. With osc8_hyperlinks == false (styled ANSI underline fallback)
    let fallback_theme = AnsiTheme::default_dark().with_osc8_hyperlinks(false);
    let rendered_fallback = render_ansi_with_theme(&doc, &opts, &fallback_theme);

    assert!(
        !rendered_fallback.contains(OSC8_OPEN_PREFIX),
        "disabled osc8_hyperlinks must not emit OSC 8 open sequence: {rendered_fallback:?}"
    );
    assert!(
        !rendered_fallback.contains(OSC8_CLOSE),
        "disabled osc8_hyperlinks must not emit OSC 8 close sequence: {rendered_fallback:?}"
    );
    assert!(
        rendered_fallback.contains(SGR_UNDERLINE_BLUE),
        "disabled osc8_hyperlinks must render with styled ANSI underline fallback: {rendered_fallback:?}"
    );
    assert!(rendered_fallback.contains("label"));
    assert!(rendered_fallback.contains("https://crates.io/crates/tokio"));
}

#[test]
fn html_renderer_emits_resource_pill_and_data_resource_attributes() {
    let doc = MdDocument::new(vec![MdBlock::Paragraph {
        inlines: vec![
            MdInline::ResourceLink {
                kind: ResourceLinkKind::File {
                    raw_path: "crates/flm-agent/src/lib.rs".to_owned(),
                    resolved_path: Some("/abs/path".to_owned()),
                    line: Some(18),
                    column: Some(5),
                    end_line: Some(24),
                },
                label: "lib.rs:18".to_owned(),
                raw_text: "crates/flm-agent/src/lib.rs:18:5".to_owned(),
            },
            MdInline::Text(" ".to_owned()),
            MdInline::ResourceLink {
                kind: ResourceLinkKind::TerminalBlock {
                    session_id: Some("term_01".to_owned()),
                    block_id: "b_42".to_owned(),
                    line_range: Some(SourceRange::new(10, 20)),
                },
                label: "#b_42".to_owned(),
                raw_text: "#b_42".to_owned(),
            },
        ],
    }]);

    let html = render_html(&doc);
    assert!(
        html.contains(concat!(
            "<a class=\"flm-resource-pill\" data-resource-kind=\"file\" data-path=\"/abs/path\" data-raw-path=\"crates/flm-agent/src/lib.rs\" data-line=\"18\" data-column=\"5\" data-end-line=\"24\" href=\"file://",
            "/abs/path#L18-L24\">lib.rs:18</a>"
        )),
        "unexpected file HTML output: {html}"
    );
    assert!(
        html.contains(
            "<a class=\"flm-resource-pill\" data-resource-kind=\"terminal_block\" data-block-id=\"b_42\" data-session-id=\"term_01\" data-line=\"10\" data-end-line=\"20\" href=\"terminal://term_01/block/b_42#L10-L20\">#b_42</a>"
        ),
        "unexpected terminal block HTML output: {html}"
    );
}
