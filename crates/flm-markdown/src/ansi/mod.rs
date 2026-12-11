//! ANSI terminal renderer for [`MdDocument`].
//!
//! Output is a sequence of `\n`-terminated lines. Colour is decided by [`ColorMode`]; with
//! [`ColorMode::Never`] the renderer uses [`AnsiTheme::plain`] and the output contains no escape
//! byte at all. Prose is word-wrapped to [`RenderOptions::width`]; code lines are never wrapped
//! (the terminal may soft-wrap them, but every styled run is closed on its own line).

mod inline;
mod style;
mod table;

use std::env;

pub(crate) use style::sanitize_terminal_line;
pub use style::{
    AnsiTheme, OSC8_CLOSE, OSC8_OPEN_PREFIX, OSC8_ST, SGR_BOLD, SGR_BOLD_BLUE, SGR_BOLD_GREEN,
    SGR_BOLD_MAGENTA, SGR_BOLD_UNDERLINE, SGR_BOLD_YELLOW, SGR_DIM, SGR_DIM_ITALIC, SGR_FG_BLUE,
    SGR_FG_BRIGHT_BLACK, SGR_FG_BRIGHT_BLUE, SGR_FG_BRIGHT_CYAN, SGR_FG_BRIGHT_GREEN,
    SGR_FG_BRIGHT_RED, SGR_FG_CYAN, SGR_FG_GREEN, SGR_FG_MAGENTA, SGR_FG_RED, SGR_FG_YELLOW,
    SGR_ITALIC, SGR_NONE, SGR_RESET, SGR_REVERSE, SGR_REVERSE_RED, SGR_STRIKETHROUGH,
    SGR_UNDERLINE, SGR_UNDERLINE_BLUE, TokenPalette,
};
pub use table::MIN_COLUMN_WIDTH;

use crate::ast::{
    CodeLanguage, HeadingLevel, HighlightedLine, ListItem, ListKind, MdBlock, MdDocument,
    TaskState, task_marker_text,
};

/// Environment variable that disables colour when set to a non-empty value (no-color.org).
pub const NO_COLOR_ENV: &str = "NO_COLOR";
/// Environment variable that forces colour when set to a non-empty value other than `0`.
pub const CLICOLOR_FORCE_ENV: &str = "CLICOLOR_FORCE";
/// The `CLICOLOR_FORCE` value that means "not forced".
const CLICOLOR_FORCE_DISABLED: &str = "0";

/// Width used when the caller passes `0`.
pub const DEFAULT_RENDER_WIDTH: u16 = 80;
/// Narrowest width the renderer lays out for; smaller requests are clamped up.
pub const MIN_RENDER_WIDTH: usize = 8;
/// Narrowest content width inside nested containers.
const MIN_CONTENT_WIDTH: usize = 4;

/// Bullet glyph followed by its separator.
const BULLET_MARKER: &str = "• ";
/// Separator after an ordered-list number.
const NUMBER_SUFFIX: &str = ". ";
/// Separator after a task marker.
const TASK_SEPARATOR: &str = " ";
/// Heading level prefix character.
const HEADING_PREFIX_CHAR: char = '#';
/// Gutter in front of block-quote lines.
const QUOTE_GUTTER: &str = "│ ";
/// Gutter on empty block-quote lines (no trailing space).
const QUOTE_GUTTER_EMPTY: &str = "│";
/// Gutter in front of code lines (one cell plus a separator).
const CODE_GUTTER: &str = "│ ";
/// Prefix of the code block label line.
const CODE_LABEL_PREFIX: &str = "▸ ";
/// Label used for code blocks without a language.
const PLAIN_CODE_LABEL: &str = "text";
/// Character repeated across the width for a thematic break.
const RULE_CHAR: &str = "─";

/// Whether to emit SGR sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// Emit colour regardless of the environment.
    Always,
    /// Never emit an escape byte.
    Never,
    /// Decide from the environment at render time, assuming the caller could *not* prove a
    /// TTY: `NO_COLOR` ⇒ never, `CLICOLOR_FORCE` ⇒ always, otherwise never. Callers that know
    /// their stream is a terminal should resolve via [`color_mode_from_env`] instead.
    #[default]
    Auto,
}

impl ColorMode {
    /// Resolves [`ColorMode::Auto`] against the process environment.
    #[must_use]
    pub fn resolve(self) -> Self {
        match self {
            Self::Auto => color_mode_from_env(false),
            resolved @ (Self::Always | Self::Never) => resolved,
        }
    }

    /// `true` when escapes should be emitted.
    #[must_use]
    pub fn is_enabled(self) -> bool {
        self.resolve() == Self::Always
    }
}

/// Environment values that influence colour output, captured so the decision is testable.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ColorEnv {
    /// Value of `NO_COLOR`, if set.
    pub no_color: Option<String>,
    /// Value of `CLICOLOR_FORCE`, if set.
    pub clicolor_force: Option<String>,
}

impl ColorEnv {
    /// Reads the process environment (values that are not valid UTF-8 count as set).
    #[must_use]
    pub fn from_process() -> Self {
        Self {
            no_color: env::var_os(NO_COLOR_ENV).map(|v| v.to_string_lossy().into_owned()),
            clicolor_force: env::var_os(CLICOLOR_FORCE_ENV)
                .map(|v| v.to_string_lossy().into_owned()),
        }
    }
}

/// Decides the colour mode from explicit environment values and the TTY flag.
///
/// Precedence: non-empty `NO_COLOR` ⇒ [`ColorMode::Never`]; `CLICOLOR_FORCE` non-empty and not
/// `0` ⇒ [`ColorMode::Always`]; otherwise colour iff `is_tty`.
#[must_use]
pub fn color_mode_from_values(values: &ColorEnv, is_tty: bool) -> ColorMode {
    if values.no_color.as_deref().is_some_and(|v| !v.is_empty()) {
        return ColorMode::Never;
    }
    let forced = values
        .clicolor_force
        .as_deref()
        .is_some_and(|v| !v.is_empty() && v != CLICOLOR_FORCE_DISABLED);
    if forced || is_tty {
        ColorMode::Always
    } else {
        ColorMode::Never
    }
}

/// Decides the colour mode from the process environment; see [`color_mode_from_values`].
#[must_use]
pub fn color_mode_from_env(is_tty: bool) -> ColorMode {
    color_mode_from_values(&ColorEnv::from_process(), is_tty)
}

/// Layout and colour options for [`render_ansi`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    /// Terminal width in columns (`0` selects [`DEFAULT_RENDER_WIDTH`]).
    pub width: u16,
    /// Colour policy.
    pub color: ColorMode,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: DEFAULT_RENDER_WIDTH,
            color: ColorMode::Auto,
        }
    }
}

impl RenderOptions {
    /// Effective layout width after applying the default and the minimum.
    #[must_use]
    pub fn effective_width(&self) -> usize {
        let width = if self.width == 0 {
            DEFAULT_RENDER_WIDTH
        } else {
            self.width
        };
        usize::from(width).max(MIN_RENDER_WIDTH)
    }
}

/// Renders a document for a terminal using the default dark theme (or the plain theme when
/// colour is off).
#[must_use]
pub fn render_ansi(doc: &MdDocument, opts: &RenderOptions) -> String {
    let theme = if opts.color.is_enabled() {
        AnsiTheme::default_dark()
    } else {
        AnsiTheme::plain()
    };
    render_ansi_with_theme(doc, opts, &theme)
}

/// Renders a document with an explicit theme. [`RenderOptions::color`] is ignored: pass
/// [`AnsiTheme::plain`] for escape-free output.
#[must_use]
pub fn render_ansi_with_theme(doc: &MdDocument, opts: &RenderOptions, theme: &AnsiTheme) -> String {
    let renderer = Renderer { theme };
    let lines = renderer.blocks(&doc.blocks, opts.effective_width());
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

struct Renderer<'a> {
    theme: &'a AnsiTheme,
}

impl Renderer<'_> {
    /// Renders blocks separated by one blank line.
    fn blocks(&self, blocks: &[MdBlock], width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for (index, block) in blocks.iter().enumerate() {
            if index > 0 {
                lines.push(String::new());
            }
            lines.extend(self.block(block, width));
        }
        lines
    }

    fn block(&self, block: &MdBlock, width: usize) -> Vec<String> {
        match block {
            MdBlock::Paragraph { inlines } => {
                inline::render_inlines(inlines, self.theme, "", width)
            }
            MdBlock::Heading { level, inlines } => self.heading(*level, inlines, width),
            MdBlock::CodeBlock { language, lines } => self.code_block(language, lines),
            MdBlock::Math { ast, .. } => self.math_block(ast),
            MdBlock::BlockQuote { blocks } => self.block_quote(blocks, width),
            MdBlock::List { kind, items } => self.list(*kind, items, width),
            MdBlock::Table {
                alignments,
                header,
                rows,
            } => table::TableLayout::new(alignments, header, rows).render(self.theme, width),
            MdBlock::ThematicBreak => {
                vec![self.theme.paint(self.theme.rule, &RULE_CHAR.repeat(width))]
            }
            MdBlock::Html { raw } => raw
                .trim_end_matches(['\n', '\r'])
                .lines()
                .map(|line| {
                    let safe_line = sanitize_terminal_line(line);
                    self.theme.paint(self.theme.html, &safe_line)
                })
                .collect(),
        }
    }

    fn heading(
        &self,
        level: HeadingLevel,
        inlines: &[crate::ast::MdInline],
        width: usize,
    ) -> Vec<String> {
        let prefix = format!(
            "{} ",
            HEADING_PREFIX_CHAR
                .to_string()
                .repeat(usize::from(level.depth()))
        );
        let content_width = content_width(width, prefix.len());
        let text_lines =
            inline::render_inlines(inlines, self.theme, self.theme.heading, content_width);
        let styled_prefix = self.theme.paint(self.theme.heading_prefix, &prefix);
        with_prefix(text_lines, &styled_prefix, &" ".repeat(prefix.len()))
    }

    fn math_block(&self, ast: &crate::math::MathNode) -> Vec<String> {
        let label = format!("{CODE_LABEL_PREFIX}math");
        let gutter = self.theme.paint(self.theme.code_gutter, CODE_GUTTER);
        let mut out = vec![self.theme.paint(self.theme.code_label, &label)];
        for math_line in
            crate::math::render_display_math_ansi(ast, &self.theme.tokens, self.theme.reset)
        {
            out.push(format!("{gutter}{math_line}"));
        }
        out
    }

    fn code_block(&self, language: &CodeLanguage, lines: &[HighlightedLine]) -> Vec<String> {
        let raw_label = language.label().unwrap_or(PLAIN_CODE_LABEL);
        let safe_label = style::sanitize_terminal_inline(raw_label);
        let label = format!("{CODE_LABEL_PREFIX}{safe_label}");
        let gutter = self.theme.paint(self.theme.code_gutter, CODE_GUTTER);
        let mut out = vec![self.theme.paint(self.theme.code_label, &label)];
        if matches!(
            safe_label.trim().to_ascii_lowercase().as_str(),
            "latex" | "math" | "tex"
        ) {
            let raw_latex = lines
                .iter()
                .map(HighlightedLine::text)
                .collect::<Vec<_>>()
                .join("\n");
            let ast = crate::math::parse_latex(&raw_latex);
            for math_line in
                crate::math::render_display_math_ansi(&ast, &self.theme.tokens, self.theme.reset)
            {
                out.push(format!("{gutter}{math_line}"));
            }
            return out;
        }
        for line in lines {
            let mut rendered = gutter.clone();
            for span in &line.spans {
                let safe_span = sanitize_terminal_line(&span.text);
                rendered.push_str(
                    &self
                        .theme
                        .paint(self.theme.tokens.sgr(span.kind), &safe_span),
                );
            }
            out.push(rendered);
        }
        out
    }

    fn block_quote(&self, blocks: &[MdBlock], width: usize) -> Vec<String> {
        let inner_width = content_width(width, QUOTE_GUTTER.chars().count());
        let inner = if let Some((alert_header, trimmed_blocks)) = extract_github_alert(blocks) {
            let mut lines = vec![self.theme.paint(self.theme.strong, alert_header)];
            lines.extend(self.blocks(&trimmed_blocks, inner_width));
            lines
        } else {
            self.blocks(blocks, inner_width)
        };
        inner
            .into_iter()
            .map(|line| {
                if line.is_empty() {
                    self.theme
                        .paint(self.theme.quote_gutter, QUOTE_GUTTER_EMPTY)
                } else {
                    format!(
                        "{}{line}",
                        self.theme.paint(self.theme.quote_gutter, QUOTE_GUTTER)
                    )
                }
            })
            .collect()
    }

    fn list(&self, kind: ListKind, items: &[ListItem], width: usize) -> Vec<String> {
        let marker_width = match kind {
            ListKind::Bulleted => BULLET_MARKER.chars().count(),
            ListKind::Numbered { start } => {
                let last = start.saturating_add(items.len().saturating_sub(1) as u64);
                last.to_string().len() + NUMBER_SUFFIX.len()
            }
        };
        let mut out = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let marker = match kind {
                ListKind::Bulleted => BULLET_MARKER.to_owned(),
                ListKind::Numbered { start } => {
                    let number = start.saturating_add(index as u64);
                    format!("{number}{NUMBER_SUFFIX}")
                }
            };
            let padded_marker = format!("{marker:<marker_width$}");
            let first_prefix = self.theme.paint(self.theme.list_marker, &padded_marker);
            let continuation = " ".repeat(marker_width);
            let content_width = content_width(width, marker_width);
            let mut inner = self.item_blocks(item, content_width);
            if inner.is_empty() {
                inner.push(String::new());
            }
            out.extend(with_prefix(inner, &first_prefix, &continuation));
        }
        out
    }

    /// Renders an item's blocks; nested lists attach directly to the preceding block, other
    /// blocks are separated by a blank line.
    fn item_blocks(&self, item: &ListItem, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for (index, block) in item.blocks.iter().enumerate() {
            if index > 0 && !matches!(block, MdBlock::List { .. }) {
                lines.push(String::new());
            }
            let mut rendered = self.block(block, width);
            if index == 0
                && let Some(task) = item.task
            {
                rendered = self.prepend_task_marker(task, rendered);
            }
            lines.extend(rendered);
        }
        if item.blocks.is_empty()
            && let Some(task) = item.task
        {
            lines.push(self.task_marker(task));
        }
        lines
    }

    fn task_marker(&self, task: TaskState) -> String {
        let style = match task {
            TaskState::Done => self.theme.task_done,
            TaskState::Todo => self.theme.task_todo,
        };
        self.theme.paint(style, task_marker_text(task))
    }

    fn prepend_task_marker(&self, task: TaskState, mut lines: Vec<String>) -> Vec<String> {
        let marker = format!("{}{TASK_SEPARATOR}", self.task_marker(task));
        match lines.first_mut() {
            Some(first) => first.insert_str(0, &marker),
            None => lines.push(marker),
        }
        lines
    }
}

const GITHUB_ALERTS: &[(&str, &str)] = &[
    ("[!NOTE]", "ℹ Note"),
    ("[!TIP]", "💡 Tip"),
    ("[!IMPORTANT]", "❗ Important"),
    ("[!WARNING]", "⚠ Warning"),
    ("[!CAUTION]", "🛑 Caution"),
];

fn extract_github_alert(blocks: &[MdBlock]) -> Option<(&'static str, Vec<MdBlock>)> {
    let MdBlock::Paragraph { inlines } = blocks.first()? else {
        return None;
    };
    let crate::ast::MdInline::Text(first_text) = inlines.first()? else {
        return None;
    };
    let trimmed = first_text.trim_start();
    let upper = trimmed.to_ascii_uppercase();
    let (marker, header) = GITHUB_ALERTS
        .iter()
        .copied()
        .find(|(m, _)| upper.starts_with(m))?;
    let after_marker = trimmed.get(marker.len()..)?.trim_start();

    let mut new_inlines = Vec::new();
    if !after_marker.is_empty() {
        new_inlines.push(crate::ast::MdInline::Text(after_marker.to_owned()));
    }
    let mut skip_leading_breaks = after_marker.is_empty();
    for inline in inlines.iter().skip(1) {
        if skip_leading_breaks
            && matches!(
                inline,
                crate::ast::MdInline::SoftBreak | crate::ast::MdInline::HardBreak
            )
        {
            continue;
        }
        skip_leading_breaks = false;
        new_inlines.push(inline.clone());
    }

    let mut out_blocks = Vec::new();
    if !new_inlines.is_empty() {
        out_blocks.push(MdBlock::Paragraph {
            inlines: new_inlines,
        });
    }
    out_blocks.extend_from_slice(blocks.get(1..).unwrap_or(&[]));
    Some((header, out_blocks))
}

/// Width left for content after a prefix of `prefix_width` columns.
fn content_width(width: usize, prefix_width: usize) -> usize {
    width.saturating_sub(prefix_width).max(MIN_CONTENT_WIDTH)
}

/// Prefixes the first line with `first` and every following line with `rest`.
fn with_prefix(lines: Vec<String>, first: &str, rest: &str) -> Vec<String> {
    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            if index == 0 {
                format!("{first}{line}")
            } else if line.is_empty() {
                line
            } else {
                format!("{rest}{line}")
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(no_color: Option<&str>, force: Option<&str>) -> ColorEnv {
        ColorEnv {
            no_color: no_color.map(str::to_owned),
            clicolor_force: force.map(str::to_owned),
        }
    }

    #[test]
    fn colour_decision_matrix() {
        assert_eq!(
            color_mode_from_values(&env(None, None), true),
            ColorMode::Always
        );
        assert_eq!(
            color_mode_from_values(&env(None, None), false),
            ColorMode::Never
        );
        assert_eq!(
            color_mode_from_values(&env(Some("1"), None), true),
            ColorMode::Never
        );
        assert_eq!(
            color_mode_from_values(&env(Some("anything"), Some("1")), true),
            ColorMode::Never
        );
        assert_eq!(
            color_mode_from_values(&env(Some(""), None), true),
            ColorMode::Always
        );
        assert_eq!(
            color_mode_from_values(&env(None, Some("1")), false),
            ColorMode::Always
        );
        assert_eq!(
            color_mode_from_values(&env(None, Some("0")), false),
            ColorMode::Never
        );
        assert_eq!(
            color_mode_from_values(&env(None, Some("")), false),
            ColorMode::Never
        );
    }

    #[test]
    fn width_defaults_and_clamps() {
        assert_eq!(
            RenderOptions::default().effective_width(),
            usize::from(DEFAULT_RENDER_WIDTH)
        );
        let zero = RenderOptions {
            width: 0,
            color: ColorMode::Never,
        };
        assert_eq!(zero.effective_width(), usize::from(DEFAULT_RENDER_WIDTH));
        let tiny = RenderOptions {
            width: 2,
            color: ColorMode::Never,
        };
        assert_eq!(tiny.effective_width(), MIN_RENDER_WIDTH);
    }

    #[test]
    fn with_prefix_indents_continuations_but_not_blank_lines() {
        let lines = vec!["a".to_owned(), String::new(), "b".to_owned()];
        assert_eq!(with_prefix(lines, "- ", "  "), vec!["- a", "", "  b"]);
    }
}
