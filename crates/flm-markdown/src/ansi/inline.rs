//! Inline content → styled atoms → wrapped lines.
//!
//! Wrapping works on *atoms* (words, spaces, forced breaks) that carry their complete style
//! prefix, and measures only visible text with `unicode-width`. Escape sequences are emitted
//! per atom run on each output line, so a wrap point can never fall inside an escape and a
//! style never leaks across lines.

use unicode_width::UnicodeWidthStr;

use super::style::{AnsiTheme, sanitize_terminal_inline};
use crate::ast::{MdInline, TaskState, task_marker_text};

/// Text placed before an image's alternative text.
const IMAGE_LABEL_PREFIX: &str = "[image: ";
/// Text placed after an image's alternative text.
const IMAGE_LABEL_SUFFIX: &str = "]";
/// Opens the dimmed URL that follows link text.
const LINK_URL_OPEN: &str = "(";
/// Closes the dimmed URL that follows link text.
const LINK_URL_CLOSE: &str = ")";
/// Whitespace characters that separate words for wrapping purposes.
const WORD_SEPARATORS: &[char] = &[' ', '\t', '\n', '\r'];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AtomKind {
    Word,
    Space,
    Break,
}

/// A run of visible text with the full SGR prefix that applies to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Atom {
    pub(crate) kind: AtomKind,
    pub(crate) style: String,
    pub(crate) text: String,
    pub(crate) osc8_uri: Option<String>,
}

impl Atom {
    fn word(style: &str, text: &str) -> Self {
        Self {
            kind: AtomKind::Word,
            style: style.to_owned(),
            text: text.to_owned(),
            osc8_uri: None,
        }
    }

    fn hyperlinked_word(style: &str, text: &str, uri: String) -> Self {
        Self {
            kind: AtomKind::Word,
            style: style.to_owned(),
            text: sanitize_terminal_inline(text).into_owned(),
            osc8_uri: Some(uri),
        }
    }

    const fn space() -> Self {
        Self {
            kind: AtomKind::Space,
            style: String::new(),
            text: String::new(),
            osc8_uri: None,
        }
    }

    const fn line_break() -> Self {
        Self {
            kind: AtomKind::Break,
            style: String::new(),
            text: String::new(),
            osc8_uri: None,
        }
    }

    pub(crate) fn width(&self) -> usize {
        match self.kind {
            AtomKind::Space => 1,
            AtomKind::Break => 0,
            AtomKind::Word => self.text.width(),
        }
    }
}

/// Visible width of a string.
pub(crate) fn display_width(text: &str) -> usize {
    text.width()
}

/// Splits `text` into word and space atoms carrying `style`, stripping terminal escape/control characters.
fn push_text(out: &mut Vec<Atom>, style: &str, text: &str) {
    let mut word = String::new();
    for ch in text.chars() {
        if WORD_SEPARATORS.contains(&ch) {
            if !word.is_empty() {
                out.push(Atom::word(style, &word));
                word.clear();
            }
            if !matches!(out.last(), Some(atom) if atom.kind == AtomKind::Space) {
                out.push(Atom::space());
            }
        } else if !ch.is_control() {
            word.push(ch);
        }
    }
    if !word.is_empty() {
        out.push(Atom::word(style, &word));
    }
}

fn combine(base: &str, addition: &str) -> String {
    let mut style = String::with_capacity(base.len() + addition.len());
    style.push_str(base);
    style.push_str(addition);
    style
}

/// Renders inline nodes into atoms; `base` is the style inherited from the enclosing block.
pub(crate) fn inlines_to_atoms(inlines: &[MdInline], theme: &AnsiTheme, base: &str) -> Vec<Atom> {
    let mut out = Vec::new();
    append_inlines(&mut out, inlines, theme, base);
    out
}

fn append_inlines(out: &mut Vec<Atom>, inlines: &[MdInline], theme: &AnsiTheme, base: &str) {
    for inline in inlines {
        match inline {
            MdInline::Text(text) => push_text(out, base, text),
            MdInline::Math { ast, .. } => {
                for span in crate::math::math_to_token_spans(ast) {
                    let token_style = theme.tokens.sgr(span.kind);
                    let effective = if token_style.is_empty() {
                        theme.inline_code
                    } else {
                        token_style
                    };
                    push_text(out, &combine(base, effective), &span.text);
                }
            }
            MdInline::Emphasis(children) => {
                append_inlines(out, children, theme, &combine(base, theme.emphasis));
            }
            MdInline::Strong(children) => {
                append_inlines(out, children, theme, &combine(base, theme.strong));
            }
            MdInline::Strikethrough(children) => {
                append_inlines(out, children, theme, &combine(base, theme.strikethrough));
            }
            MdInline::Code(code) => push_text(out, &combine(base, theme.inline_code), code),
            MdInline::Link { url, children, .. } => append_link(out, url, children, theme, base),
            MdInline::ResourceLink { kind, label, .. } => {
                let text_style = combine(base, theme.link_text);
                if theme.osc8_hyperlinks {
                    out.push(Atom::hyperlinked_word(
                        &text_style,
                        label,
                        kind.target_uri(),
                    ));
                } else {
                    push_text(out, &text_style, label);
                }
            }
            MdInline::Image { url, alt } => {
                let label = format!("{IMAGE_LABEL_PREFIX}{alt}{IMAGE_LABEL_SUFFIX}");
                push_text(out, &combine(base, theme.image), &label);
                push_url(out, url, theme, base);
            }
            MdInline::SoftBreak => push_text(out, base, " "),
            MdInline::HardBreak => out.push(Atom::line_break()),
            MdInline::TaskMarker(state) => {
                let style = match state {
                    TaskState::Done => theme.task_done,
                    TaskState::Todo => theme.task_todo,
                };
                push_text(out, &combine(base, style), task_marker_text(*state));
            }
        }
    }
}

/// `text (url)`; autolinks whose text *is* the URL are shown once.
fn append_link(
    out: &mut Vec<Atom>,
    url: &str,
    children: &[MdInline],
    theme: &AnsiTheme,
    base: &str,
) {
    let text_style = combine(base, theme.link_text);
    let label = MdInline::plain_text(children);
    if label.trim() == url {
        push_text(out, &text_style, url);
        return;
    }
    append_inlines(out, children, theme, &text_style);
    push_url(out, url, theme, base);
}

fn push_url(out: &mut Vec<Atom>, url: &str, theme: &AnsiTheme, base: &str) {
    if !matches!(out.last(), Some(atom) if atom.kind == AtomKind::Space) {
        out.push(Atom::space());
    }
    let safe_url = sanitize_terminal_inline(url);
    let text = format!("{LINK_URL_OPEN}{safe_url}{LINK_URL_CLOSE}");
    out.push(Atom::word(&combine(base, theme.link_url), &text));
}

/// A wrapped output line: atoms that fit within the requested width.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct WrappedLine {
    pub(crate) atoms: Vec<Atom>,
}

impl WrappedLine {
    fn trim_trailing_spaces(&mut self) {
        while matches!(self.atoms.last(), Some(atom) if atom.kind == AtomKind::Space) {
            self.atoms.pop();
        }
    }

    /// Emits the line as text, merging adjacent runs with identical style so escapes stay
    /// paired (`style … reset`) and never straddle a line boundary.
    pub(crate) fn render(&self, theme: &AnsiTheme) -> String {
        let mut out = String::new();
        let mut open_style: Option<&str> = None;
        for atom in &self.atoms {
            let style = match atom.kind {
                AtomKind::Space => open_style.unwrap_or(""),
                AtomKind::Word | AtomKind::Break => atom.style.as_str(),
            };
            if open_style != Some(style) {
                if open_style.is_some_and(|open| !open.is_empty()) {
                    out.push_str(theme.reset);
                }
                out.push_str(style);
                open_style = Some(style);
            }
            match atom.kind {
                AtomKind::Space => out.push(' '),
                AtomKind::Word => {
                    if let Some(uri) = &atom.osc8_uri
                        && theme.osc8_hyperlinks
                    {
                        out.push_str(&AnsiTheme::format_osc8(uri, &atom.text));
                    } else {
                        out.push_str(&atom.text);
                    }
                }
                AtomKind::Break => {}
            }
        }
        if open_style.is_some_and(|open| !open.is_empty()) {
            out.push_str(theme.reset);
        }
        out
    }

    /// Visible width of the line.
    pub(crate) fn width(&self) -> usize {
        self.atoms.iter().map(Atom::width).sum()
    }
}

/// Splits a word wider than `width` into chunks that each fit.
fn split_wide_word(atom: &Atom, width: usize) -> Vec<Atom> {
    let mut chunks = Vec::new();
    let mut chunk = String::new();
    let mut chunk_width = 0usize;
    for ch in atom.text.chars() {
        let ch_width = display_width(ch.encode_utf8(&mut [0u8; 4]));
        if chunk_width + ch_width > width && !chunk.is_empty() {
            let mut next_atom = Atom::word(&atom.style, &chunk);
            next_atom.osc8_uri.clone_from(&atom.osc8_uri);
            chunks.push(next_atom);
            chunk.clear();
            chunk_width = 0;
        }
        chunk.push(ch);
        chunk_width += ch_width;
    }
    if !chunk.is_empty() {
        let mut next_atom = Atom::word(&atom.style, &chunk);
        next_atom.osc8_uri.clone_from(&atom.osc8_uri);
        chunks.push(next_atom);
    }
    chunks
}

/// Greedy word wrap. `width` must be at least 1.
///
/// Adjacent word atoms with no space between them (a link followed by `.`, inline code glued to
/// text) form one unbreakable cluster; a cluster wider than the line falls back to breaking
/// between its atoms and finally between columns.
pub(crate) fn wrap_atoms(atoms: &[Atom], width: usize) -> Vec<WrappedLine> {
    let width = width.max(1);
    let mut wrapper = Wrapper {
        width,
        lines: Vec::new(),
        current: WrappedLine::default(),
        current_width: 0,
    };
    let mut cluster: Vec<&Atom> = Vec::new();
    for atom in atoms {
        match atom.kind {
            AtomKind::Word => cluster.push(atom),
            AtomKind::Space | AtomKind::Break => {
                wrapper.push_cluster(&cluster);
                cluster.clear();
                if atom.kind == AtomKind::Break {
                    wrapper.flush(true);
                } else {
                    wrapper.push_space();
                }
            }
        }
    }
    wrapper.push_cluster(&cluster);
    wrapper.flush(false);
    wrapper.lines
}

struct Wrapper {
    width: usize,
    lines: Vec<WrappedLine>,
    current: WrappedLine,
    current_width: usize,
}

impl Wrapper {
    fn flush(&mut self, force: bool) {
        self.current.trim_trailing_spaces();
        if force || !self.current.atoms.is_empty() {
            self.lines.push(std::mem::take(&mut self.current));
        }
        self.current_width = 0;
    }

    fn push_space(&mut self) {
        if !self.current.atoms.is_empty() {
            self.current.atoms.push(Atom::space());
            self.current_width += 1;
        }
    }

    fn push_word(&mut self, atom: Atom) {
        let atom_width = atom.width();
        if self.current_width + atom_width > self.width && !self.current.atoms.is_empty() {
            self.flush(false);
        }
        self.current_width += atom_width;
        self.current.atoms.push(atom);
    }

    fn push_cluster(&mut self, cluster: &[&Atom]) {
        if cluster.is_empty() {
            return;
        }
        let cluster_width: usize = cluster.iter().map(|atom| atom.width()).sum();
        if self.current_width + cluster_width > self.width && !self.current.atoms.is_empty() {
            self.flush(false);
        }
        if cluster_width <= self.width {
            for atom in cluster {
                self.current_width += atom.width();
                self.current.atoms.push((*atom).clone());
            }
            return;
        }
        for atom in cluster {
            if atom.width() > self.width {
                for chunk in split_wide_word(atom, self.width) {
                    self.push_word(chunk);
                }
            } else {
                self.push_word((*atom).clone());
            }
        }
    }
}

/// Renders inlines as wrapped, styled text lines.
pub(crate) fn render_inlines(
    inlines: &[MdInline],
    theme: &AnsiTheme,
    base: &str,
    width: usize,
) -> Vec<String> {
    let atoms = inlines_to_atoms(inlines, theme, base);
    wrap_atoms(&atoms, width)
        .iter()
        .map(|line| line.render(theme))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> MdInline {
        MdInline::Text(s.to_owned())
    }

    #[test]
    fn wraps_at_word_boundaries_without_trailing_spaces() {
        let lines = render_inlines(&[text("one two three four")], &AnsiTheme::plain(), "", 9);
        assert_eq!(lines, vec!["one two", "three", "four"]);
    }

    #[test]
    fn hard_break_forces_a_new_line() {
        let lines = render_inlines(
            &[text("a"), MdInline::HardBreak, text("b")],
            &AnsiTheme::plain(),
            "",
            80,
        );
        assert_eq!(lines, vec!["a", "b"]);
    }

    #[test]
    fn wide_words_are_split_by_columns() {
        let lines = render_inlines(&[text("abcdefghij")], &AnsiTheme::plain(), "", 4);
        assert_eq!(lines, vec!["abcd", "efgh", "ij"]);
        let cjk = render_inlines(&[text("漢字漢字")], &AnsiTheme::plain(), "", 5);
        assert_eq!(cjk, vec!["漢字", "漢字"]);
    }

    #[test]
    fn styles_are_closed_on_every_line() {
        let theme = AnsiTheme::default_dark();
        let lines = render_inlines(
            &[MdInline::Strong(vec![text("bold words wrap here")])],
            &theme,
            "",
            10,
        );
        assert_eq!(lines.len(), 2);
        for line in &lines {
            assert!(line.starts_with(theme.strong));
            assert!(line.ends_with(theme.reset));
        }
    }

    #[test]
    fn nested_styles_compose_and_spaces_keep_the_open_style() {
        let theme = AnsiTheme::default_dark();
        let lines = render_inlines(
            &[MdInline::Strong(vec![
                text("a "),
                MdInline::Emphasis(vec![text("b")]),
            ])],
            &theme,
            "",
            80,
        );
        assert_eq!(
            lines,
            vec![format!(
                "{bold}a {reset}{bold}{italic}b{reset}",
                bold = theme.strong,
                italic = theme.emphasis,
                reset = theme.reset
            )]
        );
    }

    #[test]
    fn autolinks_are_not_doubled() {
        let link = MdInline::Link {
            url: "https://x.y".to_owned(),
            title: None,
            children: vec![text("https://x.y")],
        };
        let lines = render_inlines(&[link], &AnsiTheme::plain(), "", 80);
        assert_eq!(lines, vec!["https://x.y"]);
        let named = MdInline::Link {
            url: "trajectory://run/1".to_owned(),
            title: None,
            children: vec![text("step")],
        };
        let lines = render_inlines(&[named], &AnsiTheme::plain(), "", 80);
        assert_eq!(lines, vec!["step (trajectory://run/1)"]);
    }
}
