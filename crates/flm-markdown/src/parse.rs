//! `pulldown-cmark` event stream → [`MdDocument`] builder.
//!
//! Parsing is infallible: every byte sequence yields a document and raw HTML is carried through
//! as literal text ([`MdBlock::Html`] / [`MdInline::Text`]) rather than interpreted. Code blocks
//! are highlighted while the tree is built (through the LRU cache in [`mod@crate::highlight`]).

use pulldown_cmark::{
    Alignment, CodeBlockKind, Event, HeadingLevel as PdHeadingLevel, Options, Parser, Tag, TagEnd,
};

use crate::{
    ast::{
        CodeLanguage, ColumnAlignment, HeadingLevel, ListItem, ListKind, MdBlock, MdDocument,
        MdInline, TaskState,
    },
    highlight,
    linkify::{LinkifierConfig, linkify_blocks},
};

/// Parser extensions enabled for assistant output: GFM tables, strikethrough and task lists.
/// Footnotes, smart punctuation and math stay off so the text renders exactly as written.
const PARSER_OPTIONS: Options = Options::ENABLE_TABLES
    .union(Options::ENABLE_STRIKETHROUGH)
    .union(Options::ENABLE_TASKLISTS);

/// Characters that end the language token of a fence info string (`rust,ignore`, `py {.x}`).
const INFO_STRING_SEPARATORS: &[char] = &[' ', '\t', ','];

/// Parses `text` into a typed document and applies default context-guarded auto-linkification.
/// Never panics, never fails.
#[must_use]
pub fn parse(text: &str) -> MdDocument {
    parse_with_linkifier(text, &LinkifierConfig::default())
}

/// Parses `text` into a typed document and runs [`linkify_blocks`] with `cfg`.
#[must_use]
pub fn parse_with_linkifier(text: &str, cfg: &LinkifierConfig) -> MdDocument {
    let mut doc = parse_raw(text);
    linkify_blocks(&mut doc.blocks, cfg);
    doc
}

/// Parses `text` into a typed document without running the auto-linkification post-processor.
#[must_use]
pub fn parse_raw(text: &str) -> MdDocument {
    let (shielded_md, shielded_math) = crate::math::enrich::shield_markdown_math(text);
    let mut builder = Builder::new();
    for event in Parser::new_ext(&shielded_md, PARSER_OPTIONS) {
        builder.event(event);
    }
    let mut doc = builder.finish();
    crate::ascii_art::promote_unfenced_ascii_art_blocks(&mut doc.blocks);
    crate::math::enrich::restore_and_promote_math_in_blocks(&mut doc.blocks, &shielded_math);
    doc
}

/// Extracts the language token from a fence info string.
fn fence_language(info: &str) -> CodeLanguage {
    let token = info
        .trim()
        .split(INFO_STRING_SEPARATORS)
        .find(|piece| !piece.is_empty());
    match token {
        Some(token) => CodeLanguage::Named(token.to_owned()),
        None => CodeLanguage::Plain,
    }
}

const fn heading_level(level: PdHeadingLevel) -> HeadingLevel {
    match level {
        PdHeadingLevel::H1 => HeadingLevel::H1,
        PdHeadingLevel::H2 => HeadingLevel::H2,
        PdHeadingLevel::H3 => HeadingLevel::H3,
        PdHeadingLevel::H4 => HeadingLevel::H4,
        PdHeadingLevel::H5 => HeadingLevel::H5,
        PdHeadingLevel::H6 => HeadingLevel::H6,
    }
}

const fn column_alignment(alignment: Alignment) -> ColumnAlignment {
    match alignment {
        Alignment::None => ColumnAlignment::None,
        Alignment::Left => ColumnAlignment::Left,
        Alignment::Center => ColumnAlignment::Center,
        Alignment::Right => ColumnAlignment::Right,
    }
}

/// What a block container frame turns into when closed.
#[derive(Debug)]
enum BlocksKind {
    /// The document itself; never popped.
    Root,
    BlockQuote,
    Item {
        task: Option<TaskState>,
    },
    /// Containers this AST does not model (footnote definitions, definition lists); their
    /// blocks are spliced into the parent.
    Transparent,
}

/// What an inline container frame turns into when closed.
#[derive(Debug)]
enum InlinesKind {
    /// `implicit` paragraphs wrap bare inline content of tight list items.
    Paragraph {
        implicit: bool,
    },
    Heading(HeadingLevel),
    TableCell,
    Emphasis,
    Strong,
    Strikethrough,
    Link {
        url: String,
        title: Option<String>,
    },
    Image {
        url: String,
    },
    /// Superscript/subscript: children are spliced into the parent.
    Transparent,
}

#[derive(Debug)]
enum Frame {
    Blocks {
        kind: BlocksKind,
        blocks: Vec<MdBlock>,
    },
    List {
        kind: ListKind,
        items: Vec<ListItem>,
    },
    Inlines {
        kind: InlinesKind,
        inlines: Vec<MdInline>,
    },
    CodeBlock {
        language: CodeLanguage,
        text: String,
    },
    Html {
        raw: String,
    },
    Table {
        alignments: Vec<ColumnAlignment>,
        header: Vec<Vec<MdInline>>,
        rows: Vec<Vec<Vec<MdInline>>>,
    },
    TableRow {
        cells: Vec<Vec<MdInline>>,
        is_header: bool,
    },
}

impl Frame {
    const fn blocks(kind: BlocksKind) -> Self {
        Self::Blocks {
            kind,
            blocks: Vec::new(),
        }
    }

    const fn inlines(kind: InlinesKind) -> Self {
        Self::Inlines {
            kind,
            inlines: Vec::new(),
        }
    }

    const fn is_implicit_paragraph(&self) -> bool {
        matches!(
            self,
            Self::Inlines {
                kind: InlinesKind::Paragraph { implicit: true },
                ..
            }
        )
    }
}

#[derive(Debug)]
struct Builder {
    stack: Vec<Frame>,
}

impl Builder {
    fn new() -> Self {
        Self {
            stack: vec![Frame::blocks(BlocksKind::Root)],
        }
    }

    fn finish(mut self) -> MdDocument {
        while self.stack.len() > 1 {
            self.close_top();
        }
        let blocks = match self.stack.pop() {
            Some(Frame::Blocks { blocks, .. }) => blocks,
            _ => Vec::new(),
        };
        MdDocument::new(blocks)
    }

    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => self.text(&text),
            Event::Code(code) => self.push_inline(MdInline::Code(code.into_string())),
            Event::InlineMath(text) | Event::DisplayMath(text) => {
                self.push_inline(MdInline::Text(text.into_string()));
            }
            Event::Html(raw) => self.html(&raw),
            Event::InlineHtml(raw) => self.push_inline(MdInline::Text(raw.into_string())),
            Event::FootnoteReference(label) => {
                self.push_inline(MdInline::Text(format!("[^{label}]")));
            }
            Event::SoftBreak => self.push_inline(MdInline::SoftBreak),
            Event::HardBreak => self.push_inline(MdInline::HardBreak),
            Event::Rule => self.push_block(MdBlock::ThematicBreak),
            Event::TaskListMarker(checked) => self.task_marker(TaskState::from_checked(checked)),
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        let frame = match tag {
            Tag::Paragraph => {
                self.close_implicit_paragraph();
                Frame::inlines(InlinesKind::Paragraph { implicit: false })
            }
            Tag::Heading { level, .. } => {
                self.close_implicit_paragraph();
                Frame::inlines(InlinesKind::Heading(heading_level(level)))
            }
            Tag::BlockQuote(_) => {
                self.close_implicit_paragraph();
                Frame::blocks(BlocksKind::BlockQuote)
            }
            Tag::CodeBlock(kind) => {
                self.close_implicit_paragraph();
                let language = match kind {
                    CodeBlockKind::Indented => CodeLanguage::Plain,
                    CodeBlockKind::Fenced(info) => fence_language(&info),
                };
                Frame::CodeBlock {
                    language,
                    text: String::new(),
                }
            }
            Tag::HtmlBlock => {
                self.close_implicit_paragraph();
                Frame::Html { raw: String::new() }
            }
            Tag::List(start) => {
                self.close_implicit_paragraph();
                let kind = match start {
                    Some(start) => ListKind::Numbered { start },
                    None => ListKind::Bulleted,
                };
                Frame::List {
                    kind,
                    items: Vec::new(),
                }
            }
            Tag::Item => {
                self.close_implicit_paragraph();
                Frame::blocks(BlocksKind::Item { task: None })
            }
            Tag::FootnoteDefinition(_)
            | Tag::DefinitionList
            | Tag::DefinitionListTitle
            | Tag::DefinitionListDefinition => {
                self.close_implicit_paragraph();
                Frame::blocks(BlocksKind::Transparent)
            }
            Tag::Table(alignments) => {
                self.close_implicit_paragraph();
                Frame::Table {
                    alignments: alignments.into_iter().map(column_alignment).collect(),
                    header: Vec::new(),
                    rows: Vec::new(),
                }
            }
            Tag::TableHead => Frame::TableRow {
                cells: Vec::new(),
                is_header: true,
            },
            Tag::TableRow => Frame::TableRow {
                cells: Vec::new(),
                is_header: false,
            },
            Tag::TableCell => Frame::inlines(InlinesKind::TableCell),
            Tag::Emphasis => Frame::inlines(InlinesKind::Emphasis),
            Tag::Strong => Frame::inlines(InlinesKind::Strong),
            Tag::Strikethrough => Frame::inlines(InlinesKind::Strikethrough),
            Tag::Superscript | Tag::Subscript => Frame::inlines(InlinesKind::Transparent),
            Tag::Link {
                dest_url, title, ..
            } => Frame::inlines(InlinesKind::Link {
                url: dest_url.into_string(),
                title: (!title.is_empty()).then(|| title.into_string()),
            }),
            Tag::Image { dest_url, .. } => Frame::inlines(InlinesKind::Image {
                url: dest_url.into_string(),
            }),
            Tag::MetadataBlock(_) => {
                self.close_implicit_paragraph();
                Frame::CodeBlock {
                    language: CodeLanguage::Plain,
                    text: String::new(),
                }
            }
        };
        self.stack.push(frame);
    }

    fn end(&mut self, _tag: TagEnd) {
        // pulldown guarantees balanced tags, so the frame to close is always the top one — after
        // any implicit paragraph opened for bare inline content inside a tight list item.
        self.close_implicit_paragraph();
        self.close_top();
    }

    fn text(&mut self, text: &str) {
        match self.stack.last_mut() {
            Some(Frame::CodeBlock { text: buffer, .. } | Frame::Html { raw: buffer }) => {
                buffer.push_str(text);
            }
            _ => self.push_inline(MdInline::Text(text.to_owned())),
        }
    }

    fn html(&mut self, raw: &str) {
        match self.stack.last_mut() {
            Some(Frame::Html { raw: buffer } | Frame::CodeBlock { text: buffer, .. }) => {
                buffer.push_str(raw);
            }
            _ => self.push_block(MdBlock::Html {
                raw: raw.to_owned(),
            }),
        }
    }

    fn task_marker(&mut self, state: TaskState) {
        let item = self.stack.iter_mut().rev().find_map(|frame| match frame {
            Frame::Blocks {
                kind: BlocksKind::Item { task },
                ..
            } => Some(task),
            _ => None,
        });
        match item {
            Some(task) => *task = Some(state),
            None => self.push_inline(MdInline::TaskMarker(state)),
        }
    }

    fn close_implicit_paragraph(&mut self) {
        if self.stack.last().is_some_and(Frame::is_implicit_paragraph) {
            self.close_top();
        }
    }

    /// Adds an inline to the innermost inline container, opening an implicit paragraph (and,
    /// for malformed nesting, an item or cell) when the top frame cannot hold inlines.
    fn push_inline(&mut self, inline: MdInline) {
        match self.stack.last_mut() {
            Some(Frame::Inlines { inlines, .. }) => {
                if let (Some(MdInline::Text(previous)), MdInline::Text(text)) =
                    (inlines.last_mut(), &inline)
                {
                    previous.push_str(text);
                } else {
                    inlines.push(inline);
                }
            }
            Some(Frame::Blocks { .. }) | None => {
                self.stack.push(Frame::Inlines {
                    kind: InlinesKind::Paragraph { implicit: true },
                    inlines: vec![inline],
                });
            }
            Some(Frame::CodeBlock { text, .. } | Frame::Html { raw: text }) => {
                text.push_str(&MdInline::plain_text(std::slice::from_ref(&inline)));
            }
            Some(Frame::List { .. }) => {
                self.stack
                    .push(Frame::blocks(BlocksKind::Item { task: None }));
                self.push_inline(inline);
            }
            Some(Frame::Table { .. }) => {
                self.stack.push(Frame::TableRow {
                    cells: Vec::new(),
                    is_header: false,
                });
                self.push_inline(inline);
            }
            Some(Frame::TableRow { .. }) => {
                self.stack.push(Frame::inlines(InlinesKind::TableCell));
                self.push_inline(inline);
            }
        }
    }

    /// Adds a block to the innermost block container, closing anything that is not one.
    fn push_block(&mut self, block: MdBlock) {
        loop {
            let top_is_container = matches!(self.stack.last(), Some(Frame::Blocks { .. }));
            if top_is_container {
                if let Some(Frame::Blocks { blocks, .. }) = self.stack.last_mut() {
                    blocks.push(block);
                }
                return;
            }
            if self.stack.len() > 1 {
                self.close_top();
                continue;
            }
            // Only reachable if the root frame is gone; recreate it at the bottom so nothing is
            // lost and `finish` still unwinds to a single frame.
            self.stack.insert(
                0,
                Frame::Blocks {
                    kind: BlocksKind::Root,
                    blocks: vec![block],
                },
            );
            return;
        }
    }

    fn push_item(&mut self, item: ListItem) {
        match self.stack.last_mut() {
            Some(Frame::List { items, .. }) => items.push(item),
            _ => self.push_block(MdBlock::List {
                kind: ListKind::Bulleted,
                items: vec![item],
            }),
        }
    }

    fn push_cells(&mut self, cells: Vec<Vec<MdInline>>, is_header: bool) {
        match self.stack.last_mut() {
            Some(Frame::Table { header, rows, .. }) => {
                if is_header {
                    *header = cells;
                } else {
                    rows.push(cells);
                }
            }
            _ => {
                for cell in cells {
                    self.push_block(MdBlock::Paragraph { inlines: cell });
                }
            }
        }
    }

    fn push_cell(&mut self, cell: Vec<MdInline>) {
        match self.stack.last_mut() {
            Some(Frame::TableRow { cells, .. }) => cells.push(cell),
            _ => self.push_block(MdBlock::Paragraph { inlines: cell }),
        }
    }

    /// Pops the top frame and attaches its finished node to the new top. The root is never
    /// popped.
    fn close_top(&mut self) {
        if self.stack.len() <= 1 {
            return;
        }
        let Some(frame) = self.stack.pop() else {
            return;
        };
        match frame {
            Frame::Blocks { kind, blocks } => match kind {
                BlocksKind::BlockQuote => self.push_block(MdBlock::BlockQuote { blocks }),
                BlocksKind::Item { task } => self.push_item(ListItem { task, blocks }),
                // A root above another frame cannot happen with balanced events; splicing keeps
                // `finish` terminating and loses nothing.
                BlocksKind::Root | BlocksKind::Transparent => {
                    for block in blocks {
                        self.push_block(block);
                    }
                }
            },
            Frame::List { kind, items } => self.push_block(MdBlock::List { kind, items }),
            Frame::Inlines { kind, inlines } => self.close_inlines(kind, inlines),
            Frame::CodeBlock { language, text } => {
                let lines = highlight::highlight_cached(&language, &text);
                self.push_block(MdBlock::CodeBlock { language, lines });
            }
            Frame::Html { raw } => self.push_block(MdBlock::Html { raw }),
            Frame::Table {
                alignments,
                header,
                rows,
            } => self.push_block(MdBlock::Table {
                alignments,
                header,
                rows,
            }),
            Frame::TableRow { cells, is_header } => self.push_cells(cells, is_header),
        }
    }

    fn close_inlines(&mut self, kind: InlinesKind, inlines: Vec<MdInline>) {
        match kind {
            InlinesKind::Paragraph { implicit } => {
                if !(implicit && inlines.is_empty()) {
                    self.push_block(MdBlock::Paragraph { inlines });
                }
            }
            InlinesKind::Heading(level) => self.push_block(MdBlock::Heading { level, inlines }),
            InlinesKind::TableCell => self.push_cell(inlines),
            InlinesKind::Emphasis => self.push_inline(MdInline::Emphasis(inlines)),
            InlinesKind::Strong => self.push_inline(MdInline::Strong(inlines)),
            InlinesKind::Strikethrough => self.push_inline(MdInline::Strikethrough(inlines)),
            InlinesKind::Link { url, title } => self.push_inline(MdInline::Link {
                url,
                title,
                children: inlines,
            }),
            InlinesKind::Image { url } => self.push_inline(MdInline::Image {
                alt: MdInline::plain_text(&inlines),
                url,
            }),
            InlinesKind::Transparent => {
                for inline in inlines {
                    self.push_inline(inline);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_language_takes_first_token() {
        assert_eq!(
            fence_language("rust"),
            CodeLanguage::Named("rust".to_owned())
        );
        assert_eq!(
            fence_language("  rust,ignore "),
            CodeLanguage::Named("rust".to_owned())
        );
        assert_eq!(
            fence_language("py {.x}"),
            CodeLanguage::Named("py".to_owned())
        );
        assert_eq!(fence_language(""), CodeLanguage::Plain);
        assert_eq!(fence_language("   "), CodeLanguage::Plain);
    }

    #[test]
    fn tight_list_items_get_implicit_paragraphs() {
        let doc = parse("- a\n- b");
        let MdBlock::List { kind, items } = &doc.blocks[0] else {
            panic!("expected list, got {doc:?}");
        };
        assert_eq!(*kind, ListKind::Bulleted);
        assert_eq!(items.len(), 2);
        assert_eq!(
            items[0].blocks,
            vec![MdBlock::Paragraph {
                inlines: vec![MdInline::Text("a".to_owned())]
            }]
        );
    }

    #[test]
    fn adjacent_text_runs_merge() {
        let doc = parse("a <b>bold</b> c");
        assert_eq!(
            doc.blocks,
            vec![MdBlock::Paragraph {
                inlines: vec![MdInline::Text("a <b>bold</b> c".to_owned())]
            }]
        );
    }

    #[test]
    fn empty_input_is_empty_document() {
        assert!(parse("").is_empty());
        assert!(parse("\n\n  \n").is_empty());
    }
}
