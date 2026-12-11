//! Typed markdown AST shared by every renderer (ANSI, TUI, Flutter over FFI, web worker).
//!
//! Every type derives `serde` so the same tree can cross the FFI boundary as JSON. Nothing in
//! this module is ever interpreted as HTML: raw markup survives as [`MdBlock::Html`] or literal
//! [`MdInline::Text`] and is shown verbatim by all renderers.

use serde::{Deserialize, Serialize};

/// A parsed markdown document: an ordered list of top-level blocks.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MdDocument {
    /// Top-level blocks in source order.
    pub blocks: Vec<MdBlock>,
}

impl MdDocument {
    /// Creates a document from already-built blocks.
    #[must_use]
    pub const fn new(blocks: Vec<MdBlock>) -> Self {
        Self { blocks }
    }

    /// Returns `true` when the document holds no blocks at all.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// A block-level markdown node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MdBlock {
    /// A paragraph of inline content.
    Paragraph {
        /// Inline children.
        inlines: Vec<MdInline>,
    },
    /// An ATX or setext heading.
    Heading {
        /// Heading depth.
        level: HeadingLevel,
        /// Inline children.
        inlines: Vec<MdInline>,
    },
    /// A fenced or indented code block, already syntax-highlighted line by line.
    CodeBlock {
        /// Fence info token as written by the author, or [`CodeLanguage::Plain`].
        language: CodeLanguage,
        /// One entry per source line, without line terminators.
        lines: Vec<HighlightedLine>,
    },
    /// A display mathematical formula (`$$...$$`, `\[...\]`, or ` ```latex `).
    Math {
        /// Raw LaTeX source string.
        latex: String,
        /// Pre-parsed mathematical AST.
        ast: crate::math::MathNode,
    },
    /// A block quote containing nested blocks.
    BlockQuote {
        /// Nested blocks.
        blocks: Vec<Self>,
    },
    /// A bulleted or numbered list.
    List {
        /// Bullet vs. numbered (with start index).
        kind: ListKind,
        /// List items in order.
        items: Vec<ListItem>,
    },
    /// A GFM table.
    Table {
        /// Per-column alignment from the delimiter row.
        alignments: Vec<ColumnAlignment>,
        /// Header cells (one inline list per column).
        header: Vec<Vec<MdInline>>,
        /// Body rows; each row is a list of cells.
        rows: Vec<Vec<Vec<MdInline>>>,
    },
    /// A horizontal rule.
    ThematicBreak,
    /// A raw HTML block. Never rendered as HTML; renderers show the text literally.
    Html {
        /// The raw source text of the block.
        raw: String,
    },
}

/// Heading depth `H1`..`H6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HeadingLevel {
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

impl HeadingLevel {
    /// Numeric depth, `1` for [`HeadingLevel::H1`] through `6` for [`HeadingLevel::H6`].
    #[must_use]
    pub const fn depth(self) -> u8 {
        match self {
            Self::H1 => 1,
            Self::H2 => 2,
            Self::H3 => 3,
            Self::H4 => 4,
            Self::H5 => 5,
            Self::H6 => 6,
        }
    }
}

/// The language of a code block.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CodeLanguage {
    /// The first token of the fence info string, exactly as written (e.g. `rust`, `wgsl`).
    ///
    /// A named language is recorded even when no syntax definition exists for it; the spans are
    /// then all [`TokenKind::Plain`] so the fallback stays visible to the user.
    Named(String),
    /// No info string (or an explicit plain-text token).
    Plain,
}

impl CodeLanguage {
    /// The label shown to users, or `None` for plain blocks.
    #[must_use]
    pub const fn label(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name.as_str()),
            Self::Plain => None,
        }
    }
}

/// One highlighted source line, without its line terminator.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HighlightedLine {
    /// Spans covering the whole line in order; empty for an empty line.
    pub spans: Vec<HighlightSpan>,
}

impl HighlightedLine {
    /// Concatenates the span texts back into the original line.
    #[must_use]
    pub fn text(&self) -> String {
        self.spans.iter().map(|span| span.text.as_str()).collect()
    }
}

/// A run of characters sharing one token kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HighlightSpan {
    /// Semantic token class used for colouring.
    pub kind: TokenKind,
    /// The literal source text of the span.
    pub text: String,
}

impl HighlightSpan {
    /// Creates a span.
    #[must_use]
    pub const fn new(kind: TokenKind, text: String) -> Self {
        Self { kind, text }
    }
}

/// Semantic token classes produced by the highlighter; renderers map these to colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TokenKind {
    /// Unclassified text.
    Plain,
    /// Language keyword (`fn`, `def`, `return`, ...).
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
    /// Named constant (`true`, `None`, enum members).
    Constant,
    /// Markup tag name.
    Tag,
    /// Object property or struct field.
    Property,
    /// Regular expression literal.
    Regex,
    /// Escape sequence inside a string.
    Escape,
    /// Markup (headings, bold, ...) inside markup languages.
    Markup,
    /// Text the grammar flagged as invalid.
    Error,
}

/// Bulleted vs. numbered list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ListKind {
    /// `-`, `*` or `+` bullets.
    Bulleted,
    /// `1.` / `1)` numbering starting at `start`.
    Numbered {
        /// The number of the first item.
        start: u64,
    },
}

/// One list item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListItem {
    /// GFM task-list checkbox state, if the item carries one.
    pub task: Option<TaskState>,
    /// The item's blocks (a tight item holds a single paragraph).
    pub blocks: Vec<MdBlock>,
}

/// GFM task-list checkbox state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskState {
    /// `[x]`
    Done,
    /// `[ ]`
    Todo,
}

impl TaskState {
    /// Maps pulldown's `checked` flag onto the typed state.
    #[must_use]
    pub const fn from_checked(checked: bool) -> Self {
        if checked { Self::Done } else { Self::Todo }
    }
}

/// GFM table column alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnAlignment {
    /// `:---`
    Left,
    /// `:---:`
    Center,
    /// `---:`
    Right,
    /// `---` (renderer default).
    None,
}

/// Inclusive 1-indexed source line range (e.g. `#L10-L20` or `lines=L10-L25`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceRange {
    /// 1-indexed starting line number.
    pub start_line: u32,
    /// 1-indexed inclusive ending line number.
    pub end_line: u32,
}

impl SourceRange {
    /// Creates an inclusive line range.
    #[must_use]
    pub const fn new(start_line: u32, end_line: u32) -> Self {
        Self {
            start_line,
            end_line,
        }
    }

    /// Creates a single-line range (`start_line == end_line`).
    #[must_use]
    pub const fn single_line(line: u32) -> Self {
        Self {
            start_line: line,
            end_line: line,
        }
    }

    /// Returns `true` if `line` falls within `[start_line, end_line]`.
    #[must_use]
    pub const fn contains(self, line: u32) -> bool {
        line >= self.start_line && line <= self.end_line
    }
}

/// Strongly-typed category and target metadata of an auto-linked resource reference.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResourceLinkKind {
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
        line_range: Option<SourceRange>,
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

impl ResourceLinkKind {
    /// Machine-readable kind slug used in HTML `data-resource-kind` attributes.
    #[must_use]
    pub const fn kind_slug(&self) -> &'static str {
        match self {
            Self::File { .. } => "file",
            Self::Web { .. } => "web",
            Self::ToolCall { .. } => "tool_call",
            Self::TerminalBlock { .. } => "terminal_block",
            Self::PythonExecution { .. } => "python_execution",
            Self::Artifact { .. } => "artifact",
            Self::Symbol { .. } => "symbol",
        }
    }

    /// Returns the effective [`SourceRange`] when line metadata is present.
    #[must_use]
    pub const fn source_range(&self) -> Option<SourceRange> {
        match self {
            Self::File {
                line: Some(start),
                end_line,
                ..
            } => Some(SourceRange::new(
                *start,
                match *end_line {
                    Some(end) => end,
                    None => *start,
                },
            )),
            Self::TerminalBlock { line_range, .. } => *line_range,
            Self::Symbol {
                line: Some(line), ..
            } => Some(SourceRange::single_line(*line)),
            _ => None,
        }
    }

    /// Formats the canonical target URI for OSC 8 terminal hyperlinks and HTML `href`.
    #[must_use]
    pub fn target_uri(&self) -> String {
        match self {
            Self::File {
                raw_path,
                resolved_path,
                line,
                end_line,
                ..
            } => {
                let path = resolved_path.as_deref().unwrap_or(raw_path.as_str());
                let slash = if path.starts_with('/') { "" } else { "/" };
                match (*line, *end_line) {
                    (Some(start), Some(end)) if end > start => {
                        format!("file://{slash}{path}#L{start}-L{end}")
                    }
                    (Some(start), _) => format!("file://{slash}{path}#L{start}"),
                    (None, _) => format!("file://{slash}{path}"),
                }
            }
            Self::Web { url, .. } => url.clone(),
            Self::ToolCall { tool_name, call_id } => match call_id {
                Some(id) => format!("tool://{tool_name}?call_id={id}"),
                None => format!("tool://{tool_name}"),
            },
            Self::TerminalBlock {
                session_id,
                block_id,
                line_range,
            } => {
                let session = session_id.as_deref().unwrap_or("default");
                match line_range {
                    Some(range) => format!(
                        "terminal://{session}/block/{block_id}#L{}-L{}",
                        range.start_line, range.end_line
                    ),
                    None => format!("terminal://{session}/block/{block_id}"),
                }
            }
            Self::PythonExecution { exec_id } => format!("python://{exec_id}"),
            Self::Artifact { artifact_id, .. } => format!("artifact://{artifact_id}"),
            Self::Symbol {
                symbol,
                resolved_path,
                line,
            } => match resolved_path {
                Some(path) => {
                    let slash = if path.starts_with('/') { "" } else { "/" };
                    match line {
                        Some(l) => format!("file://{slash}{path}#L{l}"),
                        None => format!("file://{slash}{path}"),
                    }
                }
                None => format!("symbol://{symbol}"),
            },
        }
    }
}

/// An inline-level markdown node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MdInline {
    /// Literal text (also used for inline HTML, which is never interpreted).
    Text(String),
    /// `*emphasis*`
    Emphasis(Vec<Self>),
    /// `**strong**`
    Strong(Vec<Self>),
    /// `~~strikethrough~~`
    Strikethrough(Vec<Self>),
    /// `` `code` ``
    Code(String),
    /// Inline or display mathematical formula (`$...$`, `\(...\)`, `$$...$$`, `\[...\]`).
    Math {
        /// Raw LaTeX source string.
        latex: String,
        /// `true` for display math (`$$...$$`, `\[...\]`).
        display: bool,
        /// Pre-parsed mathematical AST.
        ast: crate::math::MathNode,
    },
    /// A link; the URL is kept verbatim (including custom schemes such as `trajectory://`).
    Link {
        /// Destination exactly as written.
        url: String,
        /// Optional link title.
        title: Option<String>,
        /// Link text.
        children: Vec<Self>,
    },
    /// A strongly-typed auto-linked or explicit resource reference.
    ResourceLink {
        /// Semantic category and target metadata.
        kind: ResourceLinkKind,
        /// Display label for pills and terminal links.
        label: String,
        /// Exact raw text span matched from the source document.
        raw_text: String,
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
    /// A forced line break (`two trailing spaces` or backslash).
    HardBreak,
    /// A task-list marker that pulldown emitted outside a list item.
    TaskMarker(TaskState),
}

impl MdInline {
    /// Recursively flattens the inline tree into plain text (used for image alt text, link
    /// comparison and width measurement).
    #[must_use]
    pub fn plain_text(inlines: &[Self]) -> String {
        let mut out = String::new();
        Self::append_plain_text(inlines, &mut out);
        out
    }

    fn append_plain_text(inlines: &[Self], out: &mut String) {
        for inline in inlines {
            match inline {
                Self::Text(text) | Self::Code(text) => out.push_str(text),
                Self::Math { ast, .. } => out.push_str(&crate::math::render_math_unicode(ast)),
                Self::ResourceLink { label, .. } => out.push_str(label),
                Self::Emphasis(children)
                | Self::Strong(children)
                | Self::Strikethrough(children)
                | Self::Link { children, .. } => Self::append_plain_text(children, out),
                Self::Image { alt, .. } => out.push_str(alt),
                Self::SoftBreak | Self::HardBreak => out.push(' '),
                Self::TaskMarker(state) => out.push_str(task_marker_text(*state)),
            }
        }
    }
}

/// Text form of a task marker as it appears in source (`[x]` / `[ ]`).
#[must_use]
pub const fn task_marker_text(state: TaskState) -> &'static str {
    match state {
        TaskState::Done => "[x]",
        TaskState::Todo => "[ ]",
    }
}
