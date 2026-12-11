# `flm-markdown`: Typed Markdown AST, Syntax Highlighting & ANSI Rendering

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

The `flm-markdown` crate is the single source of truth for rendering assistant output in
`ferrisLM`. The CLI (ANSI), the TUI, the Flutter app (typed AST over FFI) and the web worker
(the same AST as JSON) all parse and highlight through it, so a markdown construct renders
identically on every surface.

## Key Features

- **Typed AST (`MdDocument`, `MdBlock`, `MdInline`)**:
  `CommonMark` plus GFM tables, strikethrough and task lists, parsed with `pulldown-cmark`.
  Parsing never fails and raw HTML is carried through as literal text, never interpreted.
- **Syntax highlighting (`TokenKind` spans)**:
  `syntect` with the pure-Rust `fancy-regex` backend (no C code, builds for
  `wasm32-unknown-unknown`). Scope stacks map onto a small `TokenKind` enum through an ordered
  prefix table; unknown fence tokens keep their label and degrade to plain spans.
- **LRU highlight cache**:
  Keyed by language and content hash so re-rendering a streaming message never re-highlights a
  finished code block. `highlight_cache_stats()` exposes hits and misses.
- **`StreamingMarkdown` & `StreamingMarkdownView`**:
  Splits a streamed message into committed blocks (safe blank-line boundaries outside fences
  and raw HTML) and a re-parsed tail without cloning committed AST blocks per tick
  (`with_streaming_markdown_view`); `finish()` equals a full parse.
- **ANSI renderer**:
  Word wrapping that never bisects an escape sequence, box-drawing tables measured with
  `unicode-width`, themed token colours, and a `ColorMode::Never` path that emits zero escape
  bytes (`NO_COLOR` honoured).

## Example

```rust
use flm_markdown::{ColorMode, RenderOptions, parse, render_ansi};

let doc = parse("# Title\n\nSome *emphasis* and `code`.\n");
let opts = RenderOptions { width: 40, color: ColorMode::Never };
println!("{}", render_ansi(&doc, &opts));
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
