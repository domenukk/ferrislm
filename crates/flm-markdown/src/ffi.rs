//! Synchronous C-FFI entrypoints for `flm-markdown`.
//!
//! Exposed both in `libflm_markdown` (`cdylib`) and re-exported by `libflm_ffi` so Flutter
//! (`dart:ffi`) can invoke the Rust Markdown, syntax highlighting, LaTeX math, reader-mode, and
//! ASCII-art engine directly with zero `RustLib.init()` ceremony.

use std::{
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use crate::{
    AsciiArtQuery, dispose_markdown_stream_raw, expand_inline_math_nodes,
    extract_reader_mode_markdown, highlight_source_file, parse_latex, parse_markdown_enriched,
    serialize_markdown_streaming_delta_raw, serialize_markdown_streaming_enriched,
};

/// Upper bound (`64 MiB`) on raw byte slices accepted across C-FFI entrypoints.
const MAX_FFI_INPUT_BYTES: usize = 64 * 1024 * 1024;
const EMPTY_DOCUMENT_JSON: &str = "{\"blocks\":[]}";
const EMPTY_STREAMING_DELTA_JSON: &str =
    "{\"reset\":true,\"committed_total\":0,\"new_committed_blocks\":[],\"tail_blocks\":[]}";
const EMPTY_ARRAY_JSON: &str = "[]";
const EMPTY_OBJECT_JSON: &str = "{}";
const EMPTY_MATH_NODE_JSON: &str = "{\"type\":\"Text\",\"text\":\"\",\"is_italic\":false,\"is_bold\":false,\"is_monospace\":false,\"token_kind\":\"Plain\"}";
const FFI_ENTRYPOINT_STREAMING_DELTA: &str = "flm_ffi_parse_markdown_streaming_delta";

/// Static NUL byte returned when thread-local storage holds an empty buffer, avoiding `NonNull::dangling()`.
static EMPTY_JSON_SENTINEL: [u8; 1] = [0u8];

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static LAST_MARKDOWN_JSON: RefCell<String> = const { RefCell::new(String::new()) };
}

unsafe fn slice_to_utf8_or_empty<'a>(ptr: *const u8, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    if len > MAX_FFI_INPUT_BYTES {
        tracing::warn!(
            len,
            max_bytes = MAX_FFI_INPUT_BYTES,
            "Oversized slice length rejected at flm_markdown FFI boundary"
        );
        return "";
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` bytes during this call, and `len <= MAX_FFI_INPUT_BYTES <= isize::MAX`.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    match std::str::from_utf8(slice) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, "Invalid UTF-8 passed to flm_markdown FFI entrypoint");
            ""
        }
    }
}

fn store_markdown_json(json: String) -> usize {
    match LAST_MARKDOWN_JSON.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut slot) => {
            let len = json.len();
            *slot = json;
            len
        }
        Err(err) => {
            tracing::warn!(error = %err, "LAST_MARKDOWN_JSON mutable borrow conflict");
            0
        }
    }) {
        Ok(len) => len,
        Err(err) => {
            tracing::warn!(error = %err, "LAST_MARKDOWN_JSON TLS access failed during store");
            0
        }
    }
}

fn run_json_ffi_entrypoint(
    entrypoint: &'static str,
    fallback_json: &'static str,
    compute: impl FnOnce() -> String,
) -> usize {
    match catch_unwind(AssertUnwindSafe(|| {
        let json = compute();
        store_markdown_json(json)
    })) {
        Ok(len) => len,
        Err(panic_payload) => {
            let is_str_payload = panic_payload.is::<&'static str>() || panic_payload.is::<String>();
            tracing::error!(
                entrypoint,
                is_str_payload,
                "Caught panic across flm_markdown C-FFI boundary; returning safe fallback JSON"
            );
            match catch_unwind(AssertUnwindSafe(|| {
                store_markdown_json(fallback_json.to_owned())
            })) {
                Ok(len) => len,
                Err(store_panic) => {
                    let store_is_str =
                        store_panic.is::<&'static str>() || store_panic.is::<String>();
                    tracing::error!(
                        entrypoint,
                        store_is_str,
                        "Caught panic storing fallback JSON across flm_markdown FFI; returning 0"
                    );
                    0
                }
            }
        }
    }
}

/// Returns a pointer to the UTF-8 bytes of the last markdown/highlighting/LaTeX JSON payload on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_markdown_json_ptr() -> *const u8 {
    match catch_unwind(|| {
        match LAST_MARKDOWN_JSON.try_with(|cell| match cell.try_borrow() {
            Ok(slot) if !slot.is_empty() => slot.as_ptr(),
            Ok(_) => EMPTY_JSON_SENTINEL.as_ptr(),
            Err(err) => {
                tracing::warn!(error = %err, "LAST_MARKDOWN_JSON shared borrow conflict");
                EMPTY_JSON_SENTINEL.as_ptr()
            }
        }) {
            Ok(ptr) => ptr,
            Err(err) => {
                tracing::warn!(error = %err, "LAST_MARKDOWN_JSON TLS access failed on ptr read");
                EMPTY_JSON_SENTINEL.as_ptr()
            }
        }
    }) {
        Ok(ptr) => ptr,
        Err(panic_payload) => {
            let is_str_payload = panic_payload.is::<&'static str>() || panic_payload.is::<String>();
            tracing::error!(
                is_str_payload,
                "Caught panic in flm_ffi_last_markdown_json_ptr"
            );
            EMPTY_JSON_SENTINEL.as_ptr()
        }
    }
}

/// Parses `markdown` into an enriched [`crate::EnrichedDocument`] JSON AST, storing the result in
/// thread-local storage and returning its UTF-8 byte length.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_parse_markdown_ast(ptr: *const u8, len: usize) -> usize {
    run_json_ffi_entrypoint("flm_ffi_parse_markdown_ast", EMPTY_DOCUMENT_JSON, || {
        // SAFETY: Caller upholds pointer validity for `len` bytes.
        let markdown = unsafe { slice_to_utf8_or_empty(ptr, len) };
        let doc = parse_markdown_enriched(markdown);
        serde_json::to_string(&doc).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing EnrichedDocument JSON AST");
            EMPTY_DOCUMENT_JSON.to_owned()
        })
    })
}

/// Incrementally parses streaming `markdown` into an enriched [`crate::EnrichedDocument`] JSON AST.
///
/// Stores the serialized result in thread-local storage and returns its UTF-8 byte length.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_parse_markdown_streaming_ast(ptr: *const u8, len: usize) -> usize {
    run_json_ffi_entrypoint(
        "flm_ffi_parse_markdown_streaming_ast",
        EMPTY_DOCUMENT_JSON,
        || {
            // SAFETY: Caller upholds pointer validity for `len` bytes.
            let markdown = unsafe { slice_to_utf8_or_empty(ptr, len) };
            serialize_markdown_streaming_enriched(markdown).unwrap_or_else(|err| {
                tracing::warn!(
                    error = %err,
                    "failed serializing streaming EnrichedDocument JSON AST"
                );
                EMPTY_DOCUMENT_JSON.to_owned()
            })
        },
    )
}

/// Incrementally parses streaming `markdown` for per-stream handle `stream_id` into a serialized
/// [`crate::StreamingMarkdownDelta`] JSON payload (`reset`, `committed_total`,
/// `new_committed_blocks`, `tail_blocks`).
///
/// Stores the serialized delta in thread-local storage and returns its UTF-8 byte length.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_parse_markdown_streaming_delta(
    stream_id: u32,
    ptr: *const u8,
    len: usize,
) -> usize {
    run_json_ffi_entrypoint(
        FFI_ENTRYPOINT_STREAMING_DELTA,
        EMPTY_STREAMING_DELTA_JSON,
        || {
            // SAFETY: Caller upholds pointer validity for `len` bytes.
            let markdown = unsafe { slice_to_utf8_or_empty(ptr, len) };
            serialize_markdown_streaming_delta_raw(stream_id, markdown).unwrap_or_else(|err| {
                tracing::warn!(
                    stream_id,
                    error = %err,
                    "failed serializing StreamingMarkdownDelta JSON payload"
                );
                EMPTY_STREAMING_DELTA_JSON.to_owned()
            })
        },
    )
}

/// Disposes the per-stream incremental Markdown session identified by `stream_id`.
///
/// Returns `1` if a live session existed and was removed, or `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_dispose_markdown_stream(stream_id: u32) -> u8 {
    match catch_unwind(AssertUnwindSafe(|| {
        u8::from(dispose_markdown_stream_raw(stream_id))
    })) {
        Ok(disposed) => disposed,
        Err(panic_payload) => {
            let is_str_payload = panic_payload.is::<&'static str>() || panic_payload.is::<String>();
            tracing::error!(
                stream_id,
                is_str_payload,
                "Caught panic in flm_ffi_dispose_markdown_stream; returning 0"
            );
            0
        }
    }
}

/// Highlights `code` for `filename_or_lang` into a JSON array of [`crate::HighlightedLine`],
/// storing the result in thread-local storage and returning its UTF-8 byte length.
///
/// # Safety
/// `lang_ptr` and `code_ptr` must be valid pointers for `lang_len` and `code_len` bytes respectively during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_highlight_source_file(
    lang_ptr: *const u8,
    lang_len: usize,
    code_ptr: *const u8,
    code_len: usize,
) -> usize {
    run_json_ffi_entrypoint("flm_ffi_highlight_source_file", EMPTY_ARRAY_JSON, || {
        // SAFETY: Caller upholds pointer validity for `lang_len` and `code_len` bytes.
        let lang = unsafe { slice_to_utf8_or_empty(lang_ptr, lang_len) };
        // SAFETY: Caller upholds pointer validity for `code_len` bytes.
        let code = unsafe { slice_to_utf8_or_empty(code_ptr, code_len) };
        let lines = highlight_source_file(lang, code);
        serde_json::to_string(&lines).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing HighlightedLine JSON array");
            EMPTY_ARRAY_JSON.to_owned()
        })
    })
}

/// Extracts clean reader-mode Markdown from an HTML or plain-text document body,
/// storing the serialized [`crate::ExtractedWebDocument`] JSON in thread-local storage.
///
/// # Safety
/// `url_ptr` and `body_ptr` must be valid pointers for `url_len` and `body_len` bytes respectively during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_extract_reader_markdown(
    url_ptr: *const u8,
    url_len: usize,
    body_ptr: *const u8,
    body_len: usize,
) -> usize {
    run_json_ffi_entrypoint("flm_ffi_extract_reader_markdown", EMPTY_OBJECT_JSON, || {
        // SAFETY: Caller upholds pointer validity for `url_len` and `body_len` bytes.
        let url = unsafe { slice_to_utf8_or_empty(url_ptr, url_len) };
        // SAFETY: Caller upholds pointer validity for `body_len` bytes.
        let body = unsafe { slice_to_utf8_or_empty(body_ptr, body_len) };
        let doc = extract_reader_mode_markdown(url, body);
        serde_json::to_string(&doc).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing ExtractedWebDocument JSON");
            EMPTY_OBJECT_JSON.to_owned()
        })
    })
}

/// Parses a LaTeX math string into a serialized [`crate::MathNode`] JSON AST,
/// storing the result in thread-local storage and returning its UTF-8 byte length.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_parse_latex_ast(ptr: *const u8, len: usize) -> usize {
    run_json_ffi_entrypoint("flm_ffi_parse_latex_ast", EMPTY_MATH_NODE_JSON, || {
        // SAFETY: Caller upholds pointer validity for `len` bytes.
        let latex = unsafe { slice_to_utf8_or_empty(ptr, len) };
        let ast = parse_latex(latex);
        serde_json::to_string(&ast).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing MathNode JSON AST");
            EMPTY_MATH_NODE_JSON.to_owned()
        })
    })
}

/// Expands inline math inside a single text string into a JSON array of [`crate::EnrichedInline`] objects.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_expand_inline_math(ptr: *const u8, len: usize) -> usize {
    run_json_ffi_entrypoint("flm_ffi_expand_inline_math", EMPTY_ARRAY_JSON, || {
        // SAFETY: Caller upholds pointer validity for `len` bytes.
        let text = unsafe { slice_to_utf8_or_empty(ptr, len) };
        let inlines = expand_inline_math_nodes(text);
        serde_json::to_string(&inlines).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing EnrichedInline JSON array");
            EMPTY_ARRAY_JSON.to_owned()
        })
    })
}

/// Classifies ASCII art / box-drawing queries via [`AsciiArtQuery`].
/// Returns `1` for `true`, `0` for `false`.
///
/// # Safety
/// `ptr` must be a valid pointer to `len` bytes of UTF-8 text for the duration of this call (or null when `len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_classify_ascii_art(mode: u8, ptr: *const u8, len: usize) -> u8 {
    match catch_unwind(AssertUnwindSafe(|| {
        let Some(query) = AsciiArtQuery::from_u8(mode) else {
            return 0;
        };
        // SAFETY: Caller upholds pointer validity for `len` bytes.
        let input = unsafe { slice_to_utf8_or_empty(ptr, len) };
        u8::from(query.evaluate(input))
    })) {
        Ok(flag) => flag,
        Err(panic_payload) => {
            let is_str_payload = panic_payload.is::<&'static str>() || panic_payload.is::<String>();
            tracing::error!(
                is_str_payload,
                "Caught panic in flm_ffi_classify_ascii_art; returning 0"
            );
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_ffi_wrapper_catches_panic_and_stores_valid_fallback() {
        let len = run_json_ffi_entrypoint("test_panic", EMPTY_DOCUMENT_JSON, || {
            panic!("simulated internal markdown panic");
        });
        assert_eq!(len, EMPTY_DOCUMENT_JSON.len());
        let ptr = flm_ffi_last_markdown_json_ptr();
        assert!(!ptr.is_null());
        // SAFETY: `ptr` points to `len` valid UTF-8 bytes stored in TLS on this thread.
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        assert_eq!(slice, EMPTY_DOCUMENT_JSON.as_bytes());

        // Finding 13: When `LAST_MARKDOWN_JSON` is already borrowed (conflict), `store_markdown_json`
        // MUST return `0` instead of `len > 1` pointing to 1-byte `EMPTY_JSON_SENTINEL` (OOB read UB)!
        LAST_MARKDOWN_JSON.with(|cell| {
            cell.borrow_mut().clear();
            let _held_guard = cell.borrow();
            let conflict_len =
                run_json_ffi_entrypoint("test_conflict", EMPTY_DOCUMENT_JSON, || {
                    EMPTY_DOCUMENT_JSON.to_owned()
                });
            assert_eq!(
                conflict_len, 0,
                "Finding 13: store_markdown_json returned {conflict_len} on borrow conflict (causing OOB read past 1-byte sentinel)!"
            );
        });
    }
}
