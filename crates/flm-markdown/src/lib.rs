#![doc = include_str!("../README.md")]
//! `flm-markdown`: the single source of truth for rendering assistant markdown in ferrisLM.
//!
//! Every surface — the CLI (ANSI), the TUI, the Flutter app (typed AST over FFI) and the web
//! worker (the same AST as JSON) — parses and highlights through this crate, so a construct
//! renders identically everywhere and there is exactly one place to fix a markdown bug.
//!
//! # Pipeline
//!
//! ```text
//! text ──parse──▶ MdDocument ──render_ansi──▶ terminal string
//!          │              └──serde──▶ FFI / worker JSON ──▶ Flutter widgets
//!          └── code blocks ──highlight_cached──▶ TokenKind spans (LRU cached)
//! ```
//!
//! * [`parse()`] turns markdown (`CommonMark` + GFM tables, strikethrough, task lists) into an
//!   [`MdDocument`]. It never fails and never interprets HTML.
//! * [`highlight()`] classifies code with the bundled Sublime grammars into [`TokenKind`] spans.
//!   Unknown fence tokens keep their label and degrade to plain spans; results are cached so a
//!   streaming message does not re-highlight finished blocks on every delta.
//! * [`StreamingMarkdown`] splits a streamed message into committed blocks and a re-parsed tail.
//! * [`render_ansi`] lays a document out for a terminal; [`ColorMode::Never`] output is free of
//!   escape bytes.
//!
//! # Example
//!
//! ```
//! use flm_markdown::{ColorMode, RenderOptions, parse, render_ansi};
//!
//! let doc = parse("# Title\n\nSome *emphasis* and `code`.\n");
//! let opts = RenderOptions {
//!     width: 40,
//!     color: ColorMode::Never,
//! };
//! let text = render_ansi(&doc, &opts);
//! assert_eq!(text, "# Title\n\nSome emphasis and code.\n");
//! ```

pub mod ansi;
pub mod ascii_art;
pub mod ast;
pub mod error;
pub mod ffi;
pub mod highlight;
pub mod html;
pub mod linkify;
pub mod math;
pub mod parse;
pub mod reader;
pub mod stream;
pub mod stream_delta;

pub use ansi::{
    AnsiTheme, CLICOLOR_FORCE_ENV, ColorEnv, ColorMode, DEFAULT_RENDER_WIDTH, MIN_RENDER_WIDTH,
    NO_COLOR_ENV, OSC8_CLOSE, OSC8_OPEN_PREFIX, OSC8_ST, RenderOptions, SGR_UNDERLINE_BLUE,
    TokenPalette, color_mode_from_env, color_mode_from_values, render_ansi, render_ansi_with_theme,
};
pub use ascii_art::{
    ASCII_ART_LANGUAGES, AsciiArtQuery, BOX_DRAWING_CHARS, contains_ascii_art,
    has_box_drawing_unicode, is_ascii_art_language, is_unfenced_ascii_art_block,
    looks_like_diagram_line, promote_unfenced_ascii_art_blocks,
};
pub use ast::{
    CodeLanguage, ColumnAlignment, HeadingLevel, HighlightSpan, HighlightedLine, ListItem,
    ListKind, MdBlock, MdDocument, MdInline, ResourceLinkKind, SourceRange, TaskState, TokenKind,
};
pub use error::MarkdownError;
pub use ffi::{
    flm_ffi_classify_ascii_art, flm_ffi_dispose_markdown_stream, flm_ffi_expand_inline_math,
    flm_ffi_extract_reader_markdown, flm_ffi_highlight_source_file, flm_ffi_last_markdown_json_ptr,
    flm_ffi_parse_latex_ast, flm_ffi_parse_markdown_ast, flm_ffi_parse_markdown_streaming_ast,
    flm_ffi_parse_markdown_streaming_delta,
};
pub use highlight::{
    HIGHLIGHT_CACHE_CAPACITY, HighlightCacheStats, highlight, highlight_cache_stats,
    highlight_cached, plain_lines, resolve_syntax,
};
pub use html::{
    HtmlRenderOptions, render_blocks_html, render_blocks_html_with_options, render_html,
    render_html_with_options, render_inlines_html, render_inlines_html_with_options,
    render_resource_link_html, render_resource_link_html_with_options,
};
pub use linkify::{
    EntityRecognizers, LinkifierConfig, WorkspaceFileSet, linkify_blocks, linkify_document,
    linkify_inlines, trim_candidate_punctuation,
};
pub use math::{
    EnrichedDocument, EnrichedInline, InlineMathSegment, MAX_MATH_NESTING_DEPTH, MathNode,
    expand_inline_math_nodes, highlight_latex, highlight_latex_line, parse_latex,
    parse_markdown_enriched, parse_markdown_streaming_enriched, render_math_ansi,
    render_math_unicode, serialize_markdown_streaming_enriched, split_inline_math,
    with_streaming_markdown_view,
};
pub use parse::{parse, parse_raw, parse_with_linkifier};
pub use reader::{
    ExtractedWebDocument, extract_reader_mode_markdown, highlight_source_file,
    infer_language_from_filename,
};
pub use stream::{StreamingMarkdown, StreamingMarkdownView};
pub use stream_delta::{
    INVALID_STREAM_HANDLE_RAW, MAX_ACTIVE_DELTA_STREAMS, MarkdownStreamHandle,
    StreamingMarkdownDelta, StreamingMarkdownDeltaView, StreamingMarkdownSession,
    dispose_markdown_stream, dispose_markdown_stream_raw, parse_markdown_streaming_delta,
    reset_markdown_stream, serialize_markdown_streaming_delta,
    serialize_markdown_streaming_delta_raw, with_streaming_markdown_delta,
};
