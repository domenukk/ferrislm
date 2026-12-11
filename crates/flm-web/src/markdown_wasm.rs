//! Direct `wasm-bindgen` Markdown, LaTeX, ASCII-art, highlighting, and reader-mode exports
//! backed by `flm-markdown`.

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::{protocol::WorkerResponse, worker::oob_dispatch::DIRECT_EXPORT_REQUEST_ID};

/// Wire discriminator of [`WorkerResponse::Error`] (`rename_all = "snake_case"`).
const WIRE_ERROR_TAG: &str = "error";
const EXPORT_NAME_ENRICHED_DOCUMENT: &str = "EnrichedDocument";
const EXPORT_NAME_STREAMING_DELTA: &str = "StreamingMarkdownDelta";
const EXPORT_NAME_MATH_NODE: &str = "MathNode";
const EXPORT_NAME_ENRICHED_INLINES: &str = "Vec<EnrichedInline>";
const EXPORT_NAME_HIGHLIGHTED_LINES: &str = "Vec<HighlightedLine>";
const EXPORT_NAME_EXTRACTED_WEB_DOCUMENT: &str = "ExtractedWebDocument";

/// Static JSON fallback returned only if both [`WorkerResponse::Error`] and
/// [`DirectExportErrorFallback`] fail to encode.
const STATIC_ERROR_ENVELOPE_FALLBACK_JSON: &str =
    r#"{"type":"error","request_id":0,"error":"failed to serialise error envelope"}"#;

#[derive(serde::Serialize)]
struct DirectExportErrorFallback<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    request_id: u64,
    error: &'a str,
}

/// Serialise a [`WorkerResponse::Error`] envelope for the direct exports.
///
/// Falls back to a typed minimal envelope with the same shape only if serde cannot encode the
/// [`WorkerResponse`] enum, so the caller always receives the error text and never an empty payload.
pub(crate) fn direct_export_error_json(error: String) -> String {
    let envelope = WorkerResponse::Error {
        request_id: DIRECT_EXPORT_REQUEST_ID,
        error,
    };
    match serde_json::to_string(&envelope) {
        Ok(json) => json,
        Err(err) => {
            let msg = format!("failed to serialise error envelope: {err}");
            let fallback = DirectExportErrorFallback {
                kind: WIRE_ERROR_TAG,
                request_id: DIRECT_EXPORT_REQUEST_ID,
                error: &msg,
            };
            serde_json::to_string(&fallback).unwrap_or_else(|fallback_err| {
                tracing::error!(error = %fallback_err, "failed to serialise fallback error envelope");
                STATIC_ERROR_ENVELOPE_FALLBACK_JSON.to_owned()
            })
        }
    }
}

/// Serialise `value`, or a [`WorkerResponse::Error`] envelope naming `what` when serde fails.
pub(crate) fn direct_export_json<T: serde::Serialize>(value: &T, what: &str) -> String {
    match serde_json::to_string(value) {
        Ok(json) => json,
        Err(err) => direct_export_error_json(format!("failed to serialise {what}: {err}")),
    }
}

fn direct_export_preencoded(encoded: Result<String, serde_json::Error>, what: &str) -> String {
    match encoded {
        Ok(json) => json,
        Err(err) => {
            tracing::warn!(error = %err, what, "failed to serialise direct export");
            direct_export_error_json(format!("failed to serialise {what}: {err}"))
        }
    }
}

/// Parse Markdown into a serialized [`flm_markdown::EnrichedDocument`] JSON AST using Rust `flm-markdown`.
///
/// On serialisation failure the returned JSON is a [`WorkerResponse::Error`] envelope
/// (`{"type":"error","request_id":0,"error":…}`), never an empty document.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_parse_markdown_json(markdown: &str) -> String {
    let doc = flm_markdown::parse_markdown_enriched(markdown);
    direct_export_json(&doc, EXPORT_NAME_ENRICHED_DOCUMENT)
}

/// Incrementally parse streaming Markdown into a serialized [`flm_markdown::EnrichedDocument`] JSON AST.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_parse_markdown_streaming_json(markdown: &str) -> String {
    direct_export_preencoded(
        flm_markdown::serialize_markdown_streaming_enriched(markdown),
        EXPORT_NAME_ENRICHED_DOCUMENT,
    )
}

/// Incrementally parse streaming Markdown for `stream_id` into a serialized
/// [`flm_markdown::StreamingMarkdownDelta`] JSON payload (`reset`, `committed_total`,
/// `new_committed_blocks`, `tail_blocks`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_parse_markdown_streaming_delta_json(stream_id: u32, markdown: &str) -> String {
    direct_export_preencoded(
        flm_markdown::serialize_markdown_streaming_delta_raw(stream_id, markdown),
        EXPORT_NAME_STREAMING_DELTA,
    )
}

/// Dispose the per-stream incremental Markdown session identified by `stream_id`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_dispose_markdown_stream(stream_id: u32) -> bool {
    flm_markdown::dispose_markdown_stream_raw(stream_id)
}

/// Parse a LaTeX mathematical expression into a serialized [`flm_markdown::MathNode`] JSON AST.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_parse_latex_json(latex: &str) -> String {
    let ast = flm_markdown::parse_latex(latex);
    direct_export_json(&ast, EXPORT_NAME_MATH_NODE)
}

/// Expand inline math expressions inside `text` into a serialized `Vec<EnrichedInline>` JSON array.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_expand_inline_math_json(text: &str) -> String {
    let inlines = flm_markdown::expand_inline_math_nodes(text);
    direct_export_json(&inlines, EXPORT_NAME_ENRICHED_INLINES)
}

/// Classify ASCII-art or box-drawing diagram queries (`flm_markdown::AsciiArtQuery`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_classify_ascii_art(mode: u8, input: &str) -> bool {
    flm_markdown::AsciiArtQuery::from_u8(mode).is_some_and(|q| q.evaluate(input))
}

/// Highlight a source file or code block into a serialized `Vec<HighlightedLine>` JSON AST using Rust `flm-markdown`.
///
/// On serialisation failure the returned JSON is a [`WorkerResponse::Error`] envelope, never `[]`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_highlight_file_json(filename_or_lang: &str, code: &str) -> String {
    let lines = flm_markdown::highlight_source_file(filename_or_lang, code);
    direct_export_json(&lines, EXPORT_NAME_HIGHLIGHTED_LINES)
}

/// Extract clean reader-mode Markdown from an HTML or plain-text response body using Rust `flm-markdown`.
///
/// On serialisation failure the returned JSON is a [`WorkerResponse::Error`] envelope, never `{}`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn flm_extract_reader_markdown_json(url: &str, raw_body: &str) -> String {
    let doc = flm_markdown::extract_reader_mode_markdown(url, raw_body);
    direct_export_json(&doc, EXPORT_NAME_EXTRACTED_WEB_DOCUMENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_delta_wasm_direct_exports_monotonic_reset_and_dispose() {
        const STREAM_ID: u32 = 42_001;
        assert!(!flm_dispose_markdown_stream(STREAM_ID));

        let d1_json = flm_parse_markdown_streaming_delta_json(
            STREAM_ID,
            "# Heading\n\nFirst paragraph.\n\nDraft ",
        );
        let d1: flm_markdown::StreamingMarkdownDelta =
            serde_json::from_str(&d1_json).expect("valid delta 1");
        assert!(d1.reset);
        assert_eq!(d1.committed_total, 2);
        assert_eq!(d1.new_committed_blocks.len(), 2);
        assert_eq!(d1.tail_blocks.len(), 1);

        let mut committed = Vec::new();
        assert!(d1.apply_committed(&mut committed));

        let d2_json = flm_parse_markdown_streaming_delta_json(
            STREAM_ID,
            "# Heading\n\nFirst paragraph.\n\nDraft more.\n\nTail ",
        );
        let d2: flm_markdown::StreamingMarkdownDelta =
            serde_json::from_str(&d2_json).expect("valid delta 2");
        assert!(!d2.reset);
        assert_eq!(d2.committed_total, 3);
        assert_eq!(d2.new_committed_blocks.len(), 1);
        assert!(d2.apply_committed(&mut committed));

        let full = flm_markdown::parse_markdown_streaming_enriched(
            "# Heading\n\nFirst paragraph.\n\nDraft more.\n\nTail ",
        );
        assert_eq!(d2.materialize_document(&committed), full);

        let rewound_json =
            flm_parse_markdown_streaming_delta_json(STREAM_ID, "# Replacement\n\nNew body");
        let rewound: flm_markdown::StreamingMarkdownDelta =
            serde_json::from_str(&rewound_json).expect("valid rewound delta");
        assert!(rewound.reset);
        assert!(rewound.apply_committed(&mut committed));
        assert_eq!(
            rewound.materialize_document(&committed),
            flm_markdown::parse_markdown_streaming_enriched("# Replacement\n\nNew body")
        );

        assert!(flm_dispose_markdown_stream(STREAM_ID));
        assert!(!flm_dispose_markdown_stream(STREAM_ID));
    }
}
