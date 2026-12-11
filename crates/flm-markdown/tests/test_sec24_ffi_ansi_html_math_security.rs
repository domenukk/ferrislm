// verification-level: V5
//! SEC-24 security regression tests for `flm-markdown`:
//! 1. ANSI/OSC-52/CSI/C1 escape & control-character sanitization in terminal & OSC-8 output.
//! 2. HTML XSS sanitization (`data:image/svg+xml`, `data:*`, and `ResourceLink` `javascript:` URLs).
//! 3. Linear-time $O(N)$ & depth-bounded LaTeX math parsing/rendering (no $O(2^d)$ hang or stack overflow).
//! 4. Panic-safe `extern "C"` FFI entrypoints (`catch_unwind` + non-dangling empty buffer pointer).
#![cfg(test)]

use std::{sync::mpsc, thread, time::Duration};

use flm_markdown::{
    AnsiTheme, CodeLanguage, ColorMode, HighlightSpan, HighlightedLine, MdBlock, MdDocument,
    MdInline, RenderOptions, ResourceLinkKind, TokenKind, extract_reader_mode_markdown,
    flm_ffi_classify_ascii_art, flm_ffi_expand_inline_math, flm_ffi_extract_reader_markdown,
    flm_ffi_highlight_source_file, flm_ffi_last_markdown_json_ptr, flm_ffi_parse_latex_ast,
    flm_ffi_parse_markdown_ast, flm_ffi_parse_markdown_streaming_ast, parse_latex,
    parse_markdown_enriched, render_ansi, render_ansi_with_theme, render_html, render_math_unicode,
};

#[test]
fn ansi_strips_osc52_csi_and_c1_escapes_from_text_code_and_osc8_links() {
    let malicious_osc52 =
        "hello \x1b]52;c;ZXZpbA==\x07 world \u{009b}31mpwn\u{009d}0;title\u{009c}";
    let malicious_code_lang = "rust\x1b]52;c;ZXZpbA==\x07";
    let malicious_code_line = "let x = 1;\r\x1b[2J\x1b]52;c;ZXZpbA==\x07";
    let malicious_osc8_url = "https://example.com/a\x1b\\\x1b]52;c;ZXZpbA==\x07";

    let doc = MdDocument::new(vec![
        MdBlock::Paragraph {
            inlines: vec![
                MdInline::Text(malicious_osc52.to_owned()),
                MdInline::Text(" ".to_owned()),
                MdInline::ResourceLink {
                    kind: ResourceLinkKind::Web {
                        url: malicious_osc8_url.to_owned(),
                        domain: "example.com".to_owned(),
                    },
                    label: "click\x1b]52;c;ZXZpbA==\x07me".to_owned(),
                    raw_text: "clickme".to_owned(),
                },
                MdInline::Text(" ".to_owned()),
                MdInline::ResourceLink {
                    kind: ResourceLinkKind::Web {
                        url: "javascript:alert(1)".to_owned(),
                        domain: "evil.invalid".to_owned(),
                    },
                    label: "jslink".to_owned(),
                    raw_text: "jslink".to_owned(),
                },
            ],
        },
        MdBlock::CodeBlock {
            language: CodeLanguage::Named(malicious_code_lang.to_owned()),
            lines: vec![HighlightedLine {
                spans: vec![HighlightSpan::new(
                    TokenKind::Plain,
                    malicious_code_line.to_owned(),
                )],
            }],
        },
        MdBlock::Html {
            raw: "<div>\x1b]52;c;ZXZpbA==\x07</div>".to_owned(),
        },
    ]);

    let plain_opts = RenderOptions {
        width: 120,
        color: ColorMode::Never,
    };
    let plain = render_ansi(&doc, &plain_opts);
    assert!(
        !plain.contains('\x1b')
            && !plain.contains('\x07')
            && !plain.contains('\r')
            && !plain
                .chars()
                .any(|ch| ('\u{0080}'..='\u{009f}').contains(&ch)),
        "ColorMode::Never leaked raw control/escape characters: {plain:?}"
    );

    let osc8_theme = AnsiTheme::default_dark().with_osc8_hyperlinks(true);
    let color_opts = RenderOptions {
        width: 120,
        color: ColorMode::Always,
    };
    let styled = render_ansi_with_theme(&doc, &color_opts, &osc8_theme);
    assert!(
        !styled.contains("\x1b]52;"),
        "ANSI renderer leaked OSC-52 clipboard escape sequence: {styled:?}"
    );
    assert!(
        !styled.contains("\x1b[2J"),
        "ANSI renderer leaked CSI screen-clear sequence: {styled:?}"
    );
    assert!(
        !styled.contains('\x07')
            && !styled.contains('\r')
            && !styled
                .chars()
                .any(|ch| ('\u{0080}'..='\u{009f}').contains(&ch)),
        "ANSI renderer leaked BEL, CR, or C1 control bytes: {styled:?}"
    );
    assert!(
        !styled.contains("\x1b]8;;javascript:"),
        "OSC-8 renderer emitted dangerous javascript: URI: {styled:?}"
    );
}

#[test]
fn html_blocks_svg_data_uris_and_resource_link_javascript_xss() {
    let md_doc = flm_markdown::parse(
        "[svg](data:image/svg+xml,<svg%20onload=alert(1)>) ![svgimg](data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+) [xhtml](data:application/xhtml+xml,<script>alert(1)</script>)\n",
    );
    let md_html = render_html(&md_doc);
    assert!(
        !md_html.contains("data:image/svg+xml") && !md_html.contains("data:application/xhtml+xml"),
        "HTML renderer allowed executable SVG/XHTML data URI: {md_html}"
    );

    let resource_doc = MdDocument::new(vec![MdBlock::Paragraph {
        inlines: vec![MdInline::ResourceLink {
            kind: ResourceLinkKind::Web {
                url: "javascript:alert(document.cookie)".to_owned(),
                domain: "evil.example".to_owned(),
            },
            label: "resource-xss".to_owned(),
            raw_text: "resource-xss".to_owned(),
        }],
    }]);
    let resource_html = render_html(&resource_doc);
    assert!(
        !resource_html.contains("href=\"javascript:"),
        "ResourceLink bypassed URL sanitization with javascript: href: {resource_html}"
    );
    assert!(
        resource_html.contains("href=\"#\""),
        "Blocked ResourceLink must fall back to href=\"#\": {resource_html}"
    );

    // Finding 14a: Untrusted Markdown `[link](tool:...)` / `[link](file://...)` / `[link](terminal:...)` / `[link](python:...)`
    // and `![img](file://...)` / `![img](tool:...)` MUST be blocked (`href="#"` / `src="#"`), whereas trusted `MdInline::ResourceLink`
    // pills keep internal app schemes!
    let untrusted_internal = flm_markdown::parse(concat!(
        "[pwn_tool](tool://shell?cmd=id) [pwn_file](file:",
        "///etc/passwd) [pwn_term](terminal://1) [pwn_py](python://exec) ![img_file](file:",
        "///etc/passwd) ![img_tool](tool://shell)\n",
    ));
    let untrusted_html = render_html(&untrusted_internal);
    for forbidden in [
        "href=\"tool:",
        "href=\"file:",
        "href=\"terminal:",
        "href=\"python:",
        "src=\"file:",
        "src=\"tool:",
    ] {
        assert!(
            !untrusted_html.contains(forbidden),
            "Finding 14: untrusted Markdown Link/Image leaked internal scheme '{forbidden}': {untrusted_html}"
        );
    }

    // Trusted `ResourceLink` pill MUST still emit internal `tool://` / `file://` hrefs:
    let trusted_pill = MdDocument::new(vec![MdBlock::Paragraph {
        inlines: vec![MdInline::ResourceLink {
            kind: ResourceLinkKind::ToolCall {
                tool_name: "read_file".to_owned(),
                call_id: Some("call_1".to_owned()),
            },
            label: "read_file".to_owned(),
            raw_text: "read_file".to_owned(),
        }],
    }]);
    let pill_html = render_html(&trusted_pill);
    assert!(
        pill_html.contains("href=\"tool://"),
        "ResourceLink pill should still render internal tool:// URI: {pill_html}"
    );

    // Finding 14b: `extract_reader_mode_markdown` MUST NOT abort `<b>`/`<i>` conversion after `<br>`/`<img>`,
    // MUST sanitize unsafe schemes & frontmatter newline injections in `url`, and MUST run in linear O(N) time!
    let html_with_br_and_img = "<html><title>Test</title><body><p>Line1<br><img src=\"x.png\"><b>BoldAfterBr</b> and <i>ItalicAfterImg</i></p></body></html>";
    let reader_doc = extract_reader_mode_markdown(
        "javascript:alert(1)\n---\ninjected: true\n[pwn](javascript:evil)",
        html_with_br_and_img,
    );
    assert!(
        reader_doc.markdown.contains("**BoldAfterBr**")
            && reader_doc.markdown.contains("*ItalicAfterImg*"),
        "Finding 14: <br>/<img> aborted replace_enclosing_tag for subsequent <b>/<i>: {}",
        reader_doc.markdown
    );
    assert!(
        !reader_doc.markdown.contains("javascript:")
            && !reader_doc.markdown.contains("injected: true"),
        "Finding 14: extract_reader_mode_markdown allowed javascript: or YAML frontmatter newline injection: {}",
        reader_doc.markdown
    );
}

#[test]
fn math_deeply_nested_fractions_complete_fast_without_exponential_hang_or_stack_overflow() {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let nested_32 = format!("${}x$", r"\frac{".repeat(32));
        let enriched = parse_markdown_enriched(&nested_32);
        let deep_5000 = format!("{}x{}", r"\frac{".repeat(5000), "{".repeat(5000));
        let ast = parse_latex(&deep_5000);
        let rendered = render_math_unicode(&ast);
        assert!(!enriched.is_empty());
        assert_ne!(rendered, "");
        match tx.send(()) {
            Ok(()) => {}
            Err(_closed) => {
                // Receiver timed out in failing RED run.
            }
        }
    });

    assert!(
        matches!(rx.recv_timeout(Duration::from_millis(800)), Ok(())),
        "Deeply nested \\frac expression hung or overflowed stack (exponential O(2^d) traversal)"
    );
}

#[test]
fn ffi_entrypoints_return_non_dangling_ptr_and_handle_oversized_or_empty_inputs_safely() {
    let fresh_thread_ptr_addr = thread::spawn(|| flm_ffi_last_markdown_json_ptr() as usize)
        .join()
        .expect("join fresh FFI thread");
    assert_ne!(
        fresh_thread_ptr_addr, 1usize,
        "Fresh-thread flm_ffi_last_markdown_json_ptr must not expose NonNull::dangling() (0x1)"
    );

    let sample = b"# Heading\n\n$x + 1$\n";
    // SAFETY: `sample` is valid for `sample.len()` bytes for the duration of this call.
    let len_ast = unsafe { flm_ffi_parse_markdown_ast(sample.as_ptr(), sample.len()) };
    assert!(len_ast > 2);

    // SAFETY: Null pointer with zero length is explicitly permitted by FFI contract.
    let len_stream = unsafe { flm_ffi_parse_markdown_streaming_ast(core::ptr::null(), 0) };
    assert!(len_stream >= 2);

    // SAFETY: Both `b"rs"` and `sample` are valid byte slices for their lengths.
    let len_hl =
        unsafe { flm_ffi_highlight_source_file(b"rs".as_ptr(), 2, sample.as_ptr(), sample.len()) };
    assert!(len_hl >= 2);

    // SAFETY: Both URL literal and `sample` are valid byte slices for their lengths.
    let len_reader = unsafe {
        flm_ffi_extract_reader_markdown(
            b"https://example.com".as_ptr(),
            19,
            sample.as_ptr(),
            sample.len(),
        )
    };
    assert!(len_reader >= 2);

    // SAFETY: LaTeX literal is valid for 11 bytes.
    let len_latex = unsafe { flm_ffi_parse_latex_ast(b"\\frac{1}{2}".as_ptr(), 11) };
    assert!(len_latex > 2);

    // SAFETY: Inline math literal is valid for 3 bytes.
    let len_inline = unsafe { flm_ffi_expand_inline_math(b"$x$".as_ptr(), 3) };
    assert!(len_inline >= 2);

    // SAFETY: Null pointer with zero length and unknown mode must return 0 safely.
    let ascii_flag = unsafe { flm_ffi_classify_ascii_art(99, core::ptr::null(), 0) };
    assert_eq!(ascii_flag, 0);

    // Oversized bogus length (> isize::MAX) must NOT trigger slice::from_raw_parts UB/abort.
    let oversized_len = (isize::MAX as usize) + 1;
    // SAFETY: FFI boundary must reject `oversized_len` before dereferencing `sample`.
    let safe_fallback_len = unsafe { flm_ffi_parse_markdown_ast(sample.as_ptr(), oversized_len) };
    assert!(safe_fallback_len >= 2);
}

#[test]
fn gate_r_item9_unclosed_script_stripped_quadratic_tags_linear_and_protocol_relative_unc_blocked() {
    // 1. Unclosed `<script>` must be stripped to EOF instead of leaking script body into reader markdown!
    let unclosed_script_html =
        "<html><title>Doc</title><body><p>Safe text</p><script>window.steal_cookie_payload = 1;";
    let doc = extract_reader_mode_markdown("https://example.com/page", unclosed_script_html);
    assert!(
        doc.markdown.contains("Safe text") && !doc.markdown.contains("steal_cookie_payload"),
        "Item 9: unclosed <script> leaked raw JS payload into reader markdown: {}",
        doc.markdown
    );

    // 2. Repeated unclosed `<script>` and `<p ` without `>` must complete in linear O(N) time!
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let many_unclosed_scripts = format!("<html><body>{}", "<script>x".repeat(25_000));
        let d1 = extract_reader_mode_markdown("https://example.com", &many_unclosed_scripts);
        let many_unclosed_p = format!("<html><body><p>ok</p>{}", "<p ".repeat(40_000));
        let d2 = extract_reader_mode_markdown("https://example.com", &many_unclosed_p);
        assert!(!d1.markdown.is_empty() && !d2.markdown.is_empty());
        match tx.send(()) {
            Ok(()) => {}
            Err(_closed) => {}
        }
    });
    assert!(
        matches!(rx.recv_timeout(Duration::from_millis(600)), Ok(())),
        "Item 9: repeated unclosed <script> / <p tags triggered quadratic O(N^2) hang!"
    );

    // 3. Protocol-relative (`//evil.example`) and UNC/backslash (`\\evil.example`) URLs must be blocked!
    let md_rel = flm_markdown::parse(
        "[proto_rel](//evil.example/xss) ![img_rel](//evil.example/b.png) [unc](\\\\evil.example\\share\\mal)\n",
    );
    let html = render_html(&md_rel);
    assert!(
        !html.contains("//evil.example") && !html.contains("evil.example"),
        "Item 9: matches_scheme_allowlist allowed protocol-relative or UNC backslash URL: {html}"
    );
}
