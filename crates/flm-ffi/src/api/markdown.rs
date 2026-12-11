#![forbid(unsafe_code)]
//! Markdown rendering entrypoints backed by `flm-markdown` (`L84.C.3`).
//!
//! Flutter-native builds parse Markdown and highlight code in Rust and receive a typed AST;
//! no JSON crosses the FFI boundary. The DTO tree below mirrors [`flm_markdown::MdDocument`]
//! one-to-one, using named-field variants only so `flutter_rust_bridge` emits `freezed`
//! sealed classes with named constructors on the Dart side.
//!
//! Recursion (`BlockQuote` → blocks, `Emphasis` → inlines, …) goes through the wrapper structs
//! [`MdNestedBlocksDto`] and [`MdInlineChildrenDto`]: `flutter_rust_bridge` 2.13.0 resolves
//! `Self` only inside method signatures, and `clippy::use_self` rejects an enum spelling out
//! its own name in a variant field.

use flm_markdown::{
    CodeLanguage, ColumnAlignment, HeadingLevel, HighlightSpan, HighlightedLine, ListItem,
    ListKind, MdBlock, MdDocument, MdInline, ResourceLinkKind, SourceRange, TaskState, TokenKind,
};

use crate::names::{
    EMPTY_ARRAY_JSON, EMPTY_DOCUMENT_JSON, EMPTY_MATH_NODE_JSON, EMPTY_OBJECT_JSON,
    MATH_CODE_LANGUAGE,
};

/// Parse `text` into a typed Markdown AST with syntax-highlighted code blocks and resource links.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn render_markdown(text: String) -> MdDocumentDto {
    MdDocumentDto::from(&flm_markdown::parse(&text))
}

/// Highlight `code` written in `language` (fence token or file name; empty means plain text).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn render_highlighted_code(language: String, code: String) -> Vec<HighlightedLineDto> {
    flm_markdown::highlight_source_file(&language, &code)
        .iter()
        .map(HighlightedLineDto::from)
        .collect()
}

/// Parse `markdown` into a serialized [`MdDocument`] JSON AST (`L125.B.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn parse_markdown_ast_json(markdown: String) -> String {
    let doc = flm_markdown::parse_markdown_enriched(&markdown);
    serde_json::to_string(&doc).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing EnrichedDocument JSON AST");
        String::from(EMPTY_DOCUMENT_JSON)
    })
}

/// Incrementally parse streaming `markdown` via [`flm_markdown::StreamingMarkdown`] into a serialized [`MdDocument`] JSON AST (`L125.B.1`, `L177.C.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn parse_markdown_streaming_ast_json(markdown: String) -> String {
    flm_markdown::serialize_markdown_streaming_enriched(&markdown).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing streaming EnrichedDocument JSON AST");
        String::from(EMPTY_DOCUMENT_JSON)
    })
}

/// Parse a raw LaTeX expression into a serialized [`flm_markdown::MathNode`] JSON AST.
#[must_use]
pub fn parse_latex_ast_json(latex: &str) -> String {
    let ast = flm_markdown::parse_latex(latex);
    serde_json::to_string(&ast).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing MathNode JSON AST");
        String::from(EMPTY_MATH_NODE_JSON)
    })
}

/// Expand inline math expressions inside `text` into a serialized JSON array of [`flm_markdown::EnrichedInline`].
#[must_use]
pub fn expand_inline_math_json(text: &str) -> String {
    let inlines = flm_markdown::expand_inline_math_nodes(text);
    serde_json::to_string(&inlines).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing EnrichedInline JSON array");
        String::from(EMPTY_ARRAY_JSON)
    })
}

/// Highlight `code` written in `filename_or_lang` into a serialized `Vec<HighlightedLine>` JSON array (`L125.B.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn highlight_source_file_json(filename_or_lang: String, code: String) -> String {
    let lines = flm_markdown::highlight_source_file(&filename_or_lang, &code);
    serde_json::to_string(&lines).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing HighlightedLine JSON array");
        String::from(EMPTY_ARRAY_JSON)
    })
}

/// Extract clean reader-mode Markdown from HTML or plain text into a serialized [`flm_markdown::ExtractedWebDocument`] JSON object (`L125.B.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn extract_reader_markdown_json(url: String, raw_body: String) -> String {
    let doc = flm_markdown::extract_reader_mode_markdown(&url, &raw_body);
    serde_json::to_string(&doc).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing ExtractedWebDocument JSON");
        String::from(EMPTY_OBJECT_JSON)
    })
}

/// Mirror of [`MdDocument`]: an ordered list of top-level blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdDocumentDto {
    /// Top-level blocks in source order.
    pub blocks: Vec<MdBlockDto>,
}

impl MdDocumentDto {
    /// Collects all [`WireResourceLink`] items across the document in source order.
    #[must_use]
    pub fn resource_links(&self) -> Vec<WireResourceLink> {
        let mut out = Vec::new();
        collect_resource_links_from_blocks(&self.blocks, &mut out);
        out
    }
}

/// Blocks nested inside a container block (see the module docs for why this is a struct).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdNestedBlocksDto {
    /// The nested blocks in source order.
    pub blocks: Vec<MdBlockDto>,
}

/// Inline children of a styled span or link (see the module docs for why this is a struct).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdInlineChildrenDto {
    /// The child inlines in source order.
    pub inlines: Vec<MdInlineDto>,
}

/// Mirror of [`MdBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlockDto {
    /// A paragraph of inline content.
    Paragraph {
        /// Inline children.
        inlines: Vec<MdInlineDto>,
    },
    /// An ATX or setext heading.
    Heading {
        /// Heading depth.
        level: MdHeadingLevelDto,
        /// Inline children.
        inlines: Vec<MdInlineDto>,
    },
    /// A fenced or indented code block, already syntax-highlighted line by line.
    CodeBlock {
        /// Fence info token as written by the author; `None` for plain blocks.
        language: Option<String>,
        /// One entry per source line, without line terminators.
        lines: Vec<HighlightedLineDto>,
    },
    /// A block quote containing nested blocks.
    BlockQuote {
        /// The quoted blocks.
        content: MdNestedBlocksDto,
    },
    /// A bulleted or numbered list.
    List {
        /// Bullet vs. numbered (with start index).
        kind: MdListKindDto,
        /// List items in order.
        items: Vec<MdListItemDto>,
    },
    /// A GFM table.
    Table {
        /// Per-column alignment from the delimiter row.
        alignments: Vec<MdColumnAlignmentDto>,
        /// Header cells, one per column.
        header: Vec<MdTableCellDto>,
        /// Body rows.
        rows: Vec<MdTableRowDto>,
    },
    /// A horizontal rule.
    ThematicBreak,
    /// A raw HTML block; renderers show the text literally.
    Html {
        /// The raw source text of the block.
        raw: String,
    },
}

/// Mirror of [`HeadingLevel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdHeadingLevelDto {
    /// `#`
    H1,
    /// `##`
    H2,
    /// `###`
    H3,
    /// `####`
    H4,
    /// `#####`
    H5,
    /// `######`
    H6,
}

/// Mirror of [`ListKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdListKindDto {
    /// `-`, `*` or `+` bullets.
    Bulleted,
    /// `1.` / `1)` numbering starting at `start`.
    Numbered {
        /// The number of the first item.
        start: u64,
    },
}

/// Mirror of [`ListItem`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdListItemDto {
    /// GFM task-list checkbox state, if the item carries one.
    pub task: Option<MdTaskStateDto>,
    /// The item's blocks (a tight item holds a single paragraph).
    pub blocks: Vec<MdBlockDto>,
}

/// Mirror of [`TaskState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdTaskStateDto {
    /// `[x]`
    Done,
    /// `[ ]`
    Todo,
}

/// Mirror of [`ColumnAlignment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdColumnAlignmentDto {
    /// `:---`
    Left,
    /// `:---:`
    Center,
    /// `---:`
    Right,
    /// `---` (renderer default, [`ColumnAlignment::None`]).
    Unspecified,
}

/// One table cell: the inline content of a header or body cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdTableCellDto {
    /// Inline children of the cell.
    pub inlines: Vec<MdInlineDto>,
}

/// One table body row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdTableRowDto {
    /// Cells in column order.
    pub cells: Vec<MdTableCellDto>,
}

/// Mirror of [`MdInline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdInlineDto {
    /// Literal text (also used for inline HTML, which is never interpreted).
    Text {
        /// The literal text.
        text: String,
    },
    /// `*emphasis*`
    Emphasis {
        /// Inline children.
        children: MdInlineChildrenDto,
    },
    /// `**strong**`
    Strong {
        /// Inline children.
        children: MdInlineChildrenDto,
    },
    /// `~~strikethrough~~`
    Strikethrough {
        /// Inline children.
        children: MdInlineChildrenDto,
    },
    /// `` `code` ``
    Code {
        /// The code span text without backticks.
        code: String,
    },
    /// A link; the URL is kept verbatim (including custom schemes such as `trajectory://`).
    Link {
        /// Destination exactly as written.
        url: String,
        /// Optional link title.
        title: Option<String>,
        /// Link text.
        children: MdInlineChildrenDto,
    },
    /// A strongly-typed auto-linked or explicit resource reference (`L94.C.1`).
    ResourceLink {
        /// Structured resource reference metadata.
        link: WireResourceLink,
    },
    /// An image reference.
    Image {
        /// Image source exactly as written.
        url: String,
        /// Flattened alternative text.
        alt: String,
    },
    /// A line break inside a paragraph that renderers may re-flow.
    SoftBreak,
    /// A forced line break (two trailing spaces or backslash).
    HardBreak,
    /// A task-list marker that the parser emitted outside a list item.
    TaskMarker {
        /// Checkbox state.
        state: MdTaskStateDto,
    },
}

/// FFI wire DTO for [`SourceRange`] (`L94.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireSourceRange {
    /// 1-indexed starting line number.
    pub start_line: u32,
    /// 1-indexed inclusive ending line number.
    pub end_line: u32,
}

impl From<SourceRange> for WireSourceRange {
    fn from(range: SourceRange) -> Self {
        Self {
            start_line: range.start_line,
            end_line: range.end_line,
        }
    }
}

/// FFI wire DTO for [`ResourceLinkKind`] (`L94.C.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireResourceLinkKind {
    /// Local workspace or filesystem file with optional line, column, and end line.
    File {
        /// Path token as written in source (e.g. `crates/flm-agent/src/lib.rs`).
        raw_path: String,
        /// Canonicalized or workspace-resolved path when known.
        resolved_path: Option<String>,
        /// 1-indexed starting line number.
        line: Option<u32>,
        /// 1-indexed column number.
        column: Option<u32>,
        /// 1-indexed inclusive ending line number when a range (`#L10-L20`) is present.
        end_line: Option<u32>,
    },
    /// External HTTP/HTTPS web URL with extracted domain.
    Web {
        /// Full HTTP/HTTPS URL.
        url: String,
        /// Extracted host domain (e.g. `en.wikipedia.org`).
        domain: String,
    },
    /// Agent tool invocation or trajectory call reference (`#call_3` or `tool://...`).
    ToolCall {
        /// Tool identifier (`read_file`, `shell`, etc.).
        tool_name: String,
        /// Specific call ID when referenced (`call_3`).
        call_id: Option<String>,
    },
    /// Terminal command execution block reference (`#b_12` or `terminal://...`).
    TerminalBlock {
        /// Optional terminal session identifier.
        session_id: Option<String>,
        /// Block identifier (e.g. `b_12`).
        block_id: String,
        /// Optional output line range within the terminal block.
        line_range: Option<WireSourceRange>,
    },
    /// In-process Python execution reference (`python://exec_001`).
    PythonExecution {
        /// Execution identifier.
        exec_id: String,
    },
    /// Generated or workspace artifact reference.
    Artifact {
        /// Artifact identifier or path.
        artifact_id: String,
        /// Optional human-readable artifact title.
        title: Option<String>,
    },
    /// Codebase symbol identifier (`ChatApp::send_message`).
    Symbol {
        /// Qualified symbol name.
        symbol: String,
        /// Optional resolved file path defining the symbol.
        resolved_path: Option<String>,
        /// Optional 1-indexed definition line number.
        line: Option<u32>,
    },
}

impl From<&ResourceLinkKind> for WireResourceLinkKind {
    fn from(kind: &ResourceLinkKind) -> Self {
        match kind {
            ResourceLinkKind::File {
                raw_path,
                resolved_path,
                line,
                column,
                end_line,
            } => Self::File {
                raw_path: raw_path.clone(),
                resolved_path: resolved_path.clone(),
                line: *line,
                column: *column,
                end_line: *end_line,
            },
            ResourceLinkKind::Web { url, domain } => Self::Web {
                url: url.clone(),
                domain: domain.clone(),
            },
            ResourceLinkKind::ToolCall { tool_name, call_id } => Self::ToolCall {
                tool_name: tool_name.clone(),
                call_id: call_id.clone(),
            },
            ResourceLinkKind::TerminalBlock {
                session_id,
                block_id,
                line_range,
            } => Self::TerminalBlock {
                session_id: session_id.clone(),
                block_id: block_id.clone(),
                line_range: line_range.map(WireSourceRange::from),
            },
            ResourceLinkKind::PythonExecution { exec_id } => Self::PythonExecution {
                exec_id: exec_id.clone(),
            },
            ResourceLinkKind::Artifact { artifact_id, title } => Self::Artifact {
                artifact_id: artifact_id.clone(),
                title: title.clone(),
            },
            ResourceLinkKind::Symbol {
                symbol,
                resolved_path,
                line,
            } => Self::Symbol {
                symbol: symbol.clone(),
                resolved_path: resolved_path.clone(),
                line: *line,
            },
        }
    }
}

/// FFI wire DTO for a parsed resource reference span (`L94.C.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireResourceLink {
    /// Strongly-typed target kind and anchor metadata.
    pub kind: WireResourceLinkKind,
    /// Display label rendered on the chip (`crates/flm-agent/src/lib.rs:18`).
    pub label: String,
    /// Exact raw matched text from the Markdown source.
    pub raw_text: String,
    /// Canonical URI (`file:` + `///...#L18`, `terminal://...`, `tool://...`).
    pub target_uri: String,
}

impl WireResourceLink {
    /// Constructs a [`WireResourceLink`] from [`flm_markdown`] AST fields.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn from_inline(kind: &ResourceLinkKind, label: &str, raw_text: &str) -> Self {
        Self {
            kind: WireResourceLinkKind::from(kind),
            label: label.to_owned(),
            raw_text: raw_text.to_owned(),
            target_uri: kind.target_uri(),
        }
    }
}

/// Mirror of [`HighlightedLine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighlightedLineDto {
    /// Spans covering the whole line in order; empty for an empty line.
    pub spans: Vec<HighlightSpanDto>,
}

/// Mirror of [`HighlightSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighlightSpanDto {
    /// Semantic token class used for colouring.
    pub kind: TokenKindDto,
    /// The literal source text of the span.
    pub text: String,
}

/// Mirror of [`TokenKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKindDto {
    /// Unclassified text.
    Plain,
    /// Language keyword.
    Keyword,
    /// Type name or primitive type.
    Type,
    /// Function or method name.
    Function,
    /// Variable or parameter.
    Variable,
    /// String literal including its quotes.
    String,
    /// Numeric literal.
    Number,
    /// Comment including its delimiters.
    Comment,
    /// Operator.
    Operator,
    /// Brackets, separators and other punctuation.
    Punctuation,
    /// Attribute, annotation or decorator.
    Attribute,
    /// Named constant.
    Constant,
    /// Markup tag name.
    Tag,
    /// Object property or struct field.
    Property,
    /// Regular expression literal.
    Regex,
    /// Escape sequence inside a string.
    Escape,
    /// Markup inside markup languages.
    Markup,
    /// Text the grammar flagged as invalid.
    Error,
}

impl From<&MdDocument> for MdDocumentDto {
    fn from(document: &MdDocument) -> Self {
        Self {
            blocks: blocks_to_dto(&document.blocks),
        }
    }
}

fn blocks_to_dto(blocks: &[MdBlock]) -> Vec<MdBlockDto> {
    blocks.iter().map(MdBlockDto::from).collect()
}

fn inlines_to_dto(inlines: &[MdInline]) -> Vec<MdInlineDto> {
    inlines.iter().map(MdInlineDto::from).collect()
}

fn children_to_dto(children: &[MdInline]) -> MdInlineChildrenDto {
    MdInlineChildrenDto {
        inlines: inlines_to_dto(children),
    }
}

fn cells_to_dto(cells: &[Vec<MdInline>]) -> Vec<MdTableCellDto> {
    cells
        .iter()
        .map(|cell| MdTableCellDto {
            inlines: inlines_to_dto(cell),
        })
        .collect()
}

impl From<&MdBlock> for MdBlockDto {
    fn from(block: &MdBlock) -> Self {
        match block {
            MdBlock::Paragraph { inlines } => Self::Paragraph {
                inlines: inlines_to_dto(inlines),
            },
            MdBlock::Heading { level, inlines } => Self::Heading {
                level: MdHeadingLevelDto::from(*level),
                inlines: inlines_to_dto(inlines),
            },
            MdBlock::CodeBlock { language, lines } => Self::CodeBlock {
                language: match language {
                    CodeLanguage::Named(name) => Some(name.clone()),
                    CodeLanguage::Plain => None,
                },
                lines: lines.iter().map(HighlightedLineDto::from).collect(),
            },
            MdBlock::Math { latex, .. } => Self::CodeBlock {
                language: Some(MATH_CODE_LANGUAGE.to_owned()),
                lines: flm_markdown::highlight_latex(latex)
                    .iter()
                    .map(HighlightedLineDto::from)
                    .collect(),
            },
            MdBlock::BlockQuote { blocks } => Self::BlockQuote {
                content: MdNestedBlocksDto {
                    blocks: blocks_to_dto(blocks),
                },
            },
            MdBlock::List { kind, items } => Self::List {
                kind: MdListKindDto::from(*kind),
                items: items.iter().map(MdListItemDto::from).collect(),
            },
            MdBlock::Table {
                alignments,
                header,
                rows,
            } => Self::Table {
                alignments: alignments
                    .iter()
                    .map(|alignment| MdColumnAlignmentDto::from(*alignment))
                    .collect(),
                header: cells_to_dto(header),
                rows: rows
                    .iter()
                    .map(|row| MdTableRowDto {
                        cells: cells_to_dto(row),
                    })
                    .collect(),
            },
            MdBlock::ThematicBreak => Self::ThematicBreak,
            MdBlock::Html { raw } => Self::Html { raw: raw.clone() },
        }
    }
}

impl From<HeadingLevel> for MdHeadingLevelDto {
    fn from(level: HeadingLevel) -> Self {
        match level {
            HeadingLevel::H1 => Self::H1,
            HeadingLevel::H2 => Self::H2,
            HeadingLevel::H3 => Self::H3,
            HeadingLevel::H4 => Self::H4,
            HeadingLevel::H5 => Self::H5,
            HeadingLevel::H6 => Self::H6,
        }
    }
}

impl From<ListKind> for MdListKindDto {
    fn from(kind: ListKind) -> Self {
        match kind {
            ListKind::Bulleted => Self::Bulleted,
            ListKind::Numbered { start } => Self::Numbered { start },
        }
    }
}

impl From<&ListItem> for MdListItemDto {
    fn from(item: &ListItem) -> Self {
        Self {
            task: item.task.map(MdTaskStateDto::from),
            blocks: blocks_to_dto(&item.blocks),
        }
    }
}

impl From<TaskState> for MdTaskStateDto {
    fn from(state: TaskState) -> Self {
        match state {
            TaskState::Done => Self::Done,
            TaskState::Todo => Self::Todo,
        }
    }
}

impl From<ColumnAlignment> for MdColumnAlignmentDto {
    fn from(alignment: ColumnAlignment) -> Self {
        match alignment {
            ColumnAlignment::Left => Self::Left,
            ColumnAlignment::Center => Self::Center,
            ColumnAlignment::Right => Self::Right,
            ColumnAlignment::None => Self::Unspecified,
        }
    }
}

impl From<&MdInline> for MdInlineDto {
    fn from(inline: &MdInline) -> Self {
        match inline {
            MdInline::Text(text) => Self::Text { text: text.clone() },
            MdInline::Emphasis(children) => Self::Emphasis {
                children: children_to_dto(children),
            },
            MdInline::Strong(children) => Self::Strong {
                children: children_to_dto(children),
            },
            MdInline::Strikethrough(children) => Self::Strikethrough {
                children: children_to_dto(children),
            },
            MdInline::Code(code) => Self::Code { code: code.clone() },
            MdInline::Math { latex, .. } => Self::Code {
                code: latex.clone(),
            },
            MdInline::Link {
                url,
                title,
                children,
            } => Self::Link {
                url: url.clone(),
                title: title.clone(),
                children: children_to_dto(children),
            },
            MdInline::ResourceLink {
                kind,
                label,
                raw_text,
            } => Self::ResourceLink {
                link: WireResourceLink::from_inline(kind, label, raw_text),
            },
            MdInline::Image { url, alt } => Self::Image {
                url: url.clone(),
                alt: alt.clone(),
            },
            MdInline::SoftBreak => Self::SoftBreak,
            MdInline::HardBreak => Self::HardBreak,
            MdInline::TaskMarker(state) => Self::TaskMarker {
                state: MdTaskStateDto::from(*state),
            },
        }
    }
}

fn collect_resource_links_from_blocks(blocks: &[MdBlockDto], out: &mut Vec<WireResourceLink>) {
    for block in blocks {
        match block {
            MdBlockDto::Paragraph { inlines } | MdBlockDto::Heading { inlines, .. } => {
                collect_resource_links_from_inlines(inlines, out);
            }
            MdBlockDto::BlockQuote { content } => {
                collect_resource_links_from_blocks(&content.blocks, out);
            }
            MdBlockDto::List { items, .. } => {
                for item in items {
                    collect_resource_links_from_blocks(&item.blocks, out);
                }
            }
            MdBlockDto::Table { header, rows, .. } => {
                for cell in header {
                    collect_resource_links_from_inlines(&cell.inlines, out);
                }
                for row in rows {
                    for cell in &row.cells {
                        collect_resource_links_from_inlines(&cell.inlines, out);
                    }
                }
            }
            MdBlockDto::CodeBlock { .. } | MdBlockDto::ThematicBreak | MdBlockDto::Html { .. } => {}
        }
    }
}

fn collect_resource_links_from_inlines(inlines: &[MdInlineDto], out: &mut Vec<WireResourceLink>) {
    for inline in inlines {
        match inline {
            MdInlineDto::ResourceLink { link } => {
                out.push(link.clone());
            }
            MdInlineDto::Emphasis { children }
            | MdInlineDto::Strong { children }
            | MdInlineDto::Strikethrough { children }
            | MdInlineDto::Link { children, .. } => {
                collect_resource_links_from_inlines(&children.inlines, out);
            }
            MdInlineDto::Text { .. }
            | MdInlineDto::Code { .. }
            | MdInlineDto::Image { .. }
            | MdInlineDto::SoftBreak
            | MdInlineDto::HardBreak
            | MdInlineDto::TaskMarker { .. } => {}
        }
    }
}

impl From<&HighlightedLine> for HighlightedLineDto {
    fn from(line: &HighlightedLine) -> Self {
        Self {
            spans: line.spans.iter().map(HighlightSpanDto::from).collect(),
        }
    }
}

impl From<&HighlightSpan> for HighlightSpanDto {
    fn from(span: &HighlightSpan) -> Self {
        Self {
            kind: TokenKindDto::from(span.kind),
            text: span.text.clone(),
        }
    }
}

impl From<TokenKind> for TokenKindDto {
    fn from(kind: TokenKind) -> Self {
        match kind {
            TokenKind::Plain => Self::Plain,
            TokenKind::Keyword => Self::Keyword,
            TokenKind::Type => Self::Type,
            TokenKind::Function => Self::Function,
            TokenKind::Variable => Self::Variable,
            TokenKind::String => Self::String,
            TokenKind::Number => Self::Number,
            TokenKind::Comment => Self::Comment,
            TokenKind::Operator => Self::Operator,
            TokenKind::Punctuation => Self::Punctuation,
            TokenKind::Attribute => Self::Attribute,
            TokenKind::Constant => Self::Constant,
            TokenKind::Tag => Self::Tag,
            TokenKind::Property => Self::Property,
            TokenKind::Regex => Self::Regex,
            TokenKind::Escape => Self::Escape,
            TokenKind::Markup => Self::Markup,
            TokenKind::Error => Self::Error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "# h\n\n```rust\nfn x(){}\n```";

    fn non_plain_span_count(lines: &[HighlightedLineDto]) -> usize {
        lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .filter(|span| span.kind != TokenKindDto::Plain)
            .count()
    }

    #[test]
    fn render_markdown_yields_heading_and_highlighted_code_block() {
        let document = render_markdown(SAMPLE.to_owned());
        assert_eq!(document.blocks.len(), 2, "{document:?}");
        assert!(
            matches!(
                document.blocks.first(),
                Some(MdBlockDto::Heading {
                    level: MdHeadingLevelDto::H1,
                    ..
                })
            ),
            "{document:?}"
        );
        let Some(MdBlockDto::CodeBlock { language, lines }) = document.blocks.get(1) else {
            panic!("expected a code block, got {document:?}");
        };
        assert_eq!(language.as_deref(), Some("rust"));
        assert!(non_plain_span_count(lines) >= 1, "{lines:?}");
    }

    #[test]
    fn render_highlighted_code_marks_keywords() {
        let lines = render_highlighted_code("rust".to_owned(), "fn x() {}\n".to_owned());
        assert!(
            lines
                .iter()
                .flat_map(|line| line.spans.iter())
                .any(|span| span.kind == TokenKindDto::Keyword),
            "{lines:?}"
        );
        let plain = render_highlighted_code(String::new(), "just text\n".to_owned());
        assert_eq!(non_plain_span_count(&plain), 0, "{plain:?}");
    }

    #[test]
    fn dto_mirrors_lists_tables_and_inlines() {
        let source = "- [x] done *em* **st** ~~del~~ `c` [l](https://x.y \"t\") ![a](i.png)\n\n\
                      | h |\n|:-:|\n| c |\n\n---\n\n<div>x</div>\n";
        let document = render_markdown(source.to_owned());
        let Some(MdBlockDto::List { kind, items }) = document.blocks.first() else {
            panic!("expected a list first, got {document:?}");
        };
        assert_eq!(*kind, MdListKindDto::Bulleted);
        assert_eq!(
            items.first().map(|item| item.task),
            Some(Some(MdTaskStateDto::Done))
        );
        let Some(MdBlockDto::Table {
            alignments,
            header,
            rows,
        }) = document.blocks.get(1)
        else {
            panic!("expected a table second, got {document:?}");
        };
        assert_eq!(alignments, &vec![MdColumnAlignmentDto::Center]);
        assert_eq!(header.len(), 1);
        assert_eq!(rows.len(), 1);
        assert!(matches!(
            document.blocks.get(2),
            Some(MdBlockDto::ThematicBreak)
        ));
        assert!(matches!(
            document.blocks.get(3),
            Some(MdBlockDto::Html { .. })
        ));
        assert_eq!(document, MdDocumentDto::from(&flm_markdown::parse(source)));
    }

    #[test]
    fn dto_recursion_goes_through_wrapper_structs() {
        let document = render_markdown("> quoted *em* text\n".to_owned());
        let Some(MdBlockDto::BlockQuote { content }) = document.blocks.first() else {
            panic!("expected a block quote, got {document:?}");
        };
        let Some(MdBlockDto::Paragraph { inlines }) = content.blocks.first() else {
            panic!("expected a paragraph inside the quote, got {content:?}");
        };
        let emphasis_children: Vec<&MdInlineChildrenDto> = inlines
            .iter()
            .filter_map(|inline| match inline {
                MdInlineDto::Emphasis { children } => Some(children),
                _ => None,
            })
            .collect();
        assert_eq!(
            emphasis_children,
            vec![&MdInlineChildrenDto {
                inlines: vec![MdInlineDto::Text {
                    text: "em".to_owned()
                }]
            }],
            "{inlines:?}"
        );
    }

    #[test]
    fn render_markdown_resource_links_exposes_wire_resource_links() {
        let text = "Inspect crates/flm-agent/src/lib.rs:18:5 and #b_42 and #call_3".to_owned();
        let links = render_markdown(text).resource_links();
        assert!(
            links.iter().any(|l| matches!(
                &l.kind,
                WireResourceLinkKind::File {
                    raw_path,
                    line: Some(18),
                    column: Some(5),
                    ..
                } if raw_path == "crates/flm-agent/src/lib.rs"
            )),
            "expected File link in {links:?}"
        );
        assert!(
            links.iter().any(|l| matches!(
                &l.kind,
                WireResourceLinkKind::TerminalBlock { block_id, .. } if block_id == "b_42"
            )),
            "expected TerminalBlock link in {links:?}"
        );
        assert!(
            links.iter().any(|l| matches!(
                &l.kind,
                WireResourceLinkKind::ToolCall { call_id: Some(id), .. } if id == "call_3"
            )),
            "expected ToolCall link in {links:?}"
        );
    }

    #[test]
    fn sync_json_ast_and_streaming_ast_entrypoints_round_trip() {
        let md = "# Heading\n\nParagraph with `inline`.\n\n```rust\nfn demo() {}\n```\n";
        let ast_json = parse_markdown_ast_json(md.to_owned());
        let parsed: MdDocument = match serde_json::from_str(&ast_json) {
            Ok(doc) => doc,
            Err(err) => panic!("expected valid MdDocument JSON, got err={err}: {ast_json}"),
        };
        assert_eq!(parsed.blocks.len(), 3);

        let stream_json =
            parse_markdown_streaming_ast_json("# Stream\n\n```rust\nlet x = 42;".to_owned());
        let stream_doc: MdDocument = match serde_json::from_str(&stream_json) {
            Ok(doc) => doc,
            Err(err) => panic!("expected valid streaming MdDocument JSON, got err={err}"),
        };
        assert_ne!(stream_doc.blocks.len(), 0);

        let hl_json = highlight_source_file_json("rust".to_owned(), "fn main() {}\n".to_owned());
        let hl_lines: Vec<HighlightedLine> = match serde_json::from_str(&hl_json) {
            Ok(lines) => lines,
            Err(err) => panic!("expected valid HighlightedLine JSON, got err={err}"),
        };
        assert_ne!(hl_lines.len(), 0);

        let reader_json = extract_reader_markdown_json(
            "https://example.com/guide".to_owned(),
            "<html><head><title>Guide</title></head><body><h1>Hello</h1><p>World</p></body></html>"
                .to_owned(),
        );
        assert!(reader_json.contains("Hello"));
    }
}
