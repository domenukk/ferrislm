// verification-level: V5
//! `WorkerRequest::RenderMarkdown` / `RenderHighlightedCode` dispatch and wire-format tests (`L84.C.4`).
//!
//! Requests travel through [`BrowserWorkerRuntime::handle_message_str`], the JSON dispatcher that
//! `app/web/flm_worker.js` calls, so the round-trip covers request deserialisation, `WorkerHost`
//! routing and response serialisation exactly as the browser sees them.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_markdown::{
    CodeLanguage, HeadingLevel, HighlightSpan, HighlightedLine, MdBlock, TokenKind,
};
use flm_web::{BrowserWorkerRuntime, Result, WebError, WorkerRequest, WorkerResponse};
use serde_json::Value;

const MARKDOWN_REQUEST_ID: u64 = 8401;
const HIGHLIGHT_REQUEST_ID: u64 = 8402;
const MARKDOWN: &str = "# Title\n\n```rust\nfn main() {}\n```\n";
const RUST_SNIPPET: &str = "fn x() {}\n";
const RUST_TOKEN: &str = "rust";

/// Wire tags pinned for the generated Dart protocol (`scripts/gen_worker_protocol.py`).
const RENDER_MARKDOWN_TAG: &str = "render_markdown";
const RENDER_HIGHLIGHTED_CODE_TAG: &str = "render_highlighted_code";
const MARKDOWN_DOCUMENT_TAG: &str = "markdown_document";
const HIGHLIGHTED_CODE_TAG: &str = "highlighted_code";
const TYPE_KEY: &str = "type";

async fn dispatch_json(
    runtime: &mut BrowserWorkerRuntime,
    request: &WorkerRequest,
) -> Result<Vec<WorkerResponse>> {
    let request_json = serde_json::to_string(request)
        .map_err(|err| WebError::Worker(format!("serialise request: {err}")))?;
    let mut responses = Vec::new();
    runtime
        .handle_message_str(&request_json, |json| {
            let parsed: WorkerResponse =
                serde_json::from_str(&json).expect("valid WorkerResponse JSON");
            responses.push(parsed);
        })
        .await?;
    Ok(responses)
}

fn has_keyword_span(lines: &[HighlightedLine]) -> bool {
    lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .any(|span| span.kind == TokenKind::Keyword)
}

#[tokio::test]
async fn test_render_markdown_round_trips_through_worker_json_dispatch() -> Result<()> {
    let mut runtime = BrowserWorkerRuntime::new();
    let responses = dispatch_json(
        &mut runtime,
        &WorkerRequest::RenderMarkdown {
            request_id: MARKDOWN_REQUEST_ID,
            text: MARKDOWN.to_owned(),
        },
    )
    .await?;

    assert_eq!(responses.len(), 1, "{responses:?}");
    let WorkerResponse::MarkdownDocument {
        request_id,
        document,
    } = &responses[0]
    else {
        panic!("expected MarkdownDocument, got {:?}", responses[0]);
    };
    assert_eq!(*request_id, MARKDOWN_REQUEST_ID);
    assert_eq!(document, &flm_markdown::parse(MARKDOWN));
    assert!(
        matches!(
            document.blocks.first(),
            Some(MdBlock::Heading {
                level: HeadingLevel::H1,
                ..
            })
        ),
        "{document:?}"
    );
    let Some(MdBlock::CodeBlock { language, lines }) = document.blocks.get(1) else {
        panic!("expected a code block second, got {document:?}");
    };
    assert_eq!(language, &CodeLanguage::Named(RUST_TOKEN.to_owned()));
    assert!(has_keyword_span(lines), "{lines:?}");
    Ok(())
}

#[tokio::test]
async fn test_render_highlighted_code_round_trips_through_worker_json_dispatch() -> Result<()> {
    let mut runtime = BrowserWorkerRuntime::new();
    let responses = dispatch_json(
        &mut runtime,
        &WorkerRequest::RenderHighlightedCode {
            request_id: HIGHLIGHT_REQUEST_ID,
            language: RUST_TOKEN.to_owned(),
            code: RUST_SNIPPET.to_owned(),
        },
    )
    .await?;

    assert_eq!(responses.len(), 1, "{responses:?}");
    let WorkerResponse::HighlightedCode { request_id, lines } = &responses[0] else {
        panic!("expected HighlightedCode, got {:?}", responses[0]);
    };
    assert_eq!(*request_id, HIGHLIGHT_REQUEST_ID);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(has_keyword_span(lines), "{lines:?}");
    Ok(())
}

#[test]
fn test_markdown_messages_use_snake_case_wire_tags() -> Result<()> {
    let cases: Vec<(Value, &str)> = vec![
        (
            serde_json::to_value(WorkerRequest::RenderMarkdown {
                request_id: MARKDOWN_REQUEST_ID,
                text: MARKDOWN.to_owned(),
            })
            .map_err(|err| WebError::Worker(err.to_string()))?,
            RENDER_MARKDOWN_TAG,
        ),
        (
            serde_json::to_value(WorkerRequest::RenderHighlightedCode {
                request_id: HIGHLIGHT_REQUEST_ID,
                language: RUST_TOKEN.to_owned(),
                code: RUST_SNIPPET.to_owned(),
            })
            .map_err(|err| WebError::Worker(err.to_string()))?,
            RENDER_HIGHLIGHTED_CODE_TAG,
        ),
        (
            serde_json::to_value(WorkerResponse::MarkdownDocument {
                request_id: MARKDOWN_REQUEST_ID,
                document: flm_markdown::parse(MARKDOWN),
            })
            .map_err(|err| WebError::Worker(err.to_string()))?,
            MARKDOWN_DOCUMENT_TAG,
        ),
        (
            serde_json::to_value(WorkerResponse::HighlightedCode {
                request_id: HIGHLIGHT_REQUEST_ID,
                lines: flm_markdown::highlight_source_file(RUST_TOKEN, RUST_SNIPPET),
            })
            .map_err(|err| WebError::Worker(err.to_string()))?,
            HIGHLIGHTED_CODE_TAG,
        ),
    ];
    for (value, tag) in cases {
        assert_eq!(
            value.get(TYPE_KEY),
            Some(&Value::String(tag.to_owned())),
            "{value}"
        );
    }
    Ok(())
}

/// Canonical JSON pinned byte-for-byte in `app/test/core/services/worker_protocol_test.dart`
/// (`L84.C.4 markdown worker messages`).
const DART_CANONICAL_RENDER_MARKDOWN: &str =
    r##"{"type":"render_markdown","request_id":11,"text":"# h"}"##;
const DART_CANONICAL_RENDER_HIGHLIGHTED_CODE: &str =
    r#"{"type":"render_highlighted_code","request_id":12,"language":"rust","code":"fn x() {}"}"#;
const DART_CANONICAL_MARKDOWN_DOCUMENT: &str = r#"{"type":"markdown_document","request_id":11,"document":{"blocks":[{"Heading":{"level":"H1","inlines":[{"Text":"h"}]}}]}}"#;
const DART_CANONICAL_HIGHLIGHTED_CODE: &str = r#"{"type":"highlighted_code","request_id":12,"lines":[{"spans":[{"kind":"Keyword","text":"fn"},{"kind":"Plain","text":" x() {}"}]}]}"#;
const DART_MARKDOWN_REQUEST_ID: u64 = 11;
const DART_HIGHLIGHT_REQUEST_ID: u64 = 12;

fn to_json<T: serde::Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|err| WebError::Worker(format!("serialise: {err}")))
}

fn from_json<T: serde::de::DeserializeOwned>(json: &str) -> Result<T> {
    serde_json::from_str(json).map_err(|err| WebError::Worker(format!("deserialise: {err}")))
}

#[test]
fn test_markdown_messages_match_dart_canonical_json() -> Result<()> {
    let render_markdown = WorkerRequest::RenderMarkdown {
        request_id: DART_MARKDOWN_REQUEST_ID,
        text: "# h".to_owned(),
    };
    assert_eq!(to_json(&render_markdown)?, DART_CANONICAL_RENDER_MARKDOWN);
    assert_eq!(
        from_json::<WorkerRequest>(DART_CANONICAL_RENDER_MARKDOWN)?,
        render_markdown
    );

    let render_code = WorkerRequest::RenderHighlightedCode {
        request_id: DART_HIGHLIGHT_REQUEST_ID,
        language: RUST_TOKEN.to_owned(),
        code: "fn x() {}".to_owned(),
    };
    assert_eq!(
        to_json(&render_code)?,
        DART_CANONICAL_RENDER_HIGHLIGHTED_CODE
    );
    assert_eq!(
        from_json::<WorkerRequest>(DART_CANONICAL_RENDER_HIGHLIGHTED_CODE)?,
        render_code
    );

    let document = WorkerResponse::MarkdownDocument {
        request_id: DART_MARKDOWN_REQUEST_ID,
        document: flm_markdown::parse("# h"),
    };
    assert_eq!(document.request_id(), Some(DART_MARKDOWN_REQUEST_ID));
    assert_eq!(to_json(&document)?, DART_CANONICAL_MARKDOWN_DOCUMENT);
    assert_eq!(
        from_json::<WorkerResponse>(DART_CANONICAL_MARKDOWN_DOCUMENT)?,
        document
    );

    let highlighted = WorkerResponse::HighlightedCode {
        request_id: DART_HIGHLIGHT_REQUEST_ID,
        lines: vec![HighlightedLine {
            spans: vec![
                HighlightSpan::new(TokenKind::Keyword, "fn".to_owned()),
                HighlightSpan::new(TokenKind::Plain, " x() {}".to_owned()),
            ],
        }],
    };
    assert_eq!(highlighted.request_id(), Some(DART_HIGHLIGHT_REQUEST_ID));
    assert_eq!(to_json(&highlighted)?, DART_CANONICAL_HIGHLIGHTED_CODE);
    assert_eq!(
        from_json::<WorkerResponse>(DART_CANONICAL_HIGHLIGHTED_CODE)?,
        highlighted
    );
    Ok(())
}
