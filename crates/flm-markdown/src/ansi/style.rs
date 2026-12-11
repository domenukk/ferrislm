//! SGR escape constants and the [`AnsiTheme`] that maps document roles onto them.
//!
//! This is the only module in the crate that spells out `\x1b[` sequences; every renderer path
//! goes through a theme so [`AnsiTheme::plain`] can guarantee escape-free output.

use std::borrow::Cow;

use crate::ast::TokenKind;

/// Strips terminal escape/control characters (`C0` except `\t`, `DEL`, and `C1` `\u{0080}..=\u{009f}`)
/// from untrusted single-line terminal spans while preserving horizontal tabs.
pub(crate) fn sanitize_terminal_line(text: &str) -> Cow<'_, str> {
    if !text.chars().any(|ch| ch != '\t' && ch.is_control()) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.chars()
            .filter(|&ch| ch == '\t' || !ch.is_control())
            .collect(),
    )
}

/// Strips all Unicode `Cc` control characters (including `\x1b`, `\x07`, `\r`, `\n`, `\t`, `C1`)
/// from single-atom labels, code-fence language tags, and OSC-8 hyperlink text.
pub(crate) fn sanitize_terminal_inline(text: &str) -> Cow<'_, str> {
    if !text.chars().any(char::is_control) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.chars().filter(|ch| !ch.is_control()).collect())
}

/// Reset all attributes.
pub const SGR_RESET: &str = "\x1b[0m";
/// Bold.
pub const SGR_BOLD: &str = "\x1b[1m";
/// Dim / faint.
pub const SGR_DIM: &str = "\x1b[2m";
/// Italic.
pub const SGR_ITALIC: &str = "\x1b[3m";
/// Underline.
pub const SGR_UNDERLINE: &str = "\x1b[4m";
/// Reverse video.
pub const SGR_REVERSE: &str = "\x1b[7m";
/// Strikethrough.
pub const SGR_STRIKETHROUGH: &str = "\x1b[9m";
/// Red foreground.
pub const SGR_FG_RED: &str = "\x1b[31m";
/// Green foreground.
pub const SGR_FG_GREEN: &str = "\x1b[32m";
/// Yellow foreground.
pub const SGR_FG_YELLOW: &str = "\x1b[33m";
/// Blue foreground.
pub const SGR_FG_BLUE: &str = "\x1b[34m";
/// Magenta foreground.
pub const SGR_FG_MAGENTA: &str = "\x1b[35m";
/// Cyan foreground.
pub const SGR_FG_CYAN: &str = "\x1b[36m";
/// Bright black (grey) foreground.
pub const SGR_FG_BRIGHT_BLACK: &str = "\x1b[90m";
/// Bright red foreground.
pub const SGR_FG_BRIGHT_RED: &str = "\x1b[91m";
/// Bright green foreground.
pub const SGR_FG_BRIGHT_GREEN: &str = "\x1b[92m";
/// Bright blue foreground.
pub const SGR_FG_BRIGHT_BLUE: &str = "\x1b[94m";
/// Bright cyan foreground.
pub const SGR_FG_BRIGHT_CYAN: &str = "\x1b[96m";
/// Bold + underline (headings).
pub const SGR_BOLD_UNDERLINE: &str = "\x1b[1;4m";
/// Bold yellow (types).
pub const SGR_BOLD_YELLOW: &str = "\x1b[1;33m";
/// Bold blue (functions).
pub const SGR_BOLD_BLUE: &str = "\x1b[1;34m";
/// Bold magenta (keywords).
pub const SGR_BOLD_MAGENTA: &str = "\x1b[1;35m";
/// Bold green (escapes).
pub const SGR_BOLD_GREEN: &str = "\x1b[1;32m";
/// Underlined blue (link text).
pub const SGR_UNDERLINE_BLUE: &str = "\x1b[4;34m";
/// Red on reverse video (grammar errors).
pub const SGR_REVERSE_RED: &str = "\x1b[7;31m";
/// Dim italic (code block labels).
pub const SGR_DIM_ITALIC: &str = "\x1b[2;3m";
/// No styling at all.
pub const SGR_NONE: &str = "";

/// SGR sequence per [`TokenKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPalette {
    /// [`TokenKind::Keyword`]
    pub keyword: &'static str,
    /// [`TokenKind::Type`]
    pub type_name: &'static str,
    /// [`TokenKind::Function`]
    pub function: &'static str,
    /// [`TokenKind::Variable`]
    pub variable: &'static str,
    /// [`TokenKind::String`]
    pub string: &'static str,
    /// [`TokenKind::Number`]
    pub number: &'static str,
    /// [`TokenKind::Comment`]
    pub comment: &'static str,
    /// [`TokenKind::Operator`]
    pub operator: &'static str,
    /// [`TokenKind::Punctuation`]
    pub punctuation: &'static str,
    /// [`TokenKind::Attribute`]
    pub attribute: &'static str,
    /// [`TokenKind::Constant`]
    pub constant: &'static str,
    /// [`TokenKind::Tag`]
    pub tag: &'static str,
    /// [`TokenKind::Property`]
    pub property: &'static str,
    /// [`TokenKind::Regex`]
    pub regex: &'static str,
    /// [`TokenKind::Escape`]
    pub escape: &'static str,
    /// [`TokenKind::Markup`]
    pub markup: &'static str,
    /// [`TokenKind::Error`]
    pub error: &'static str,
}

impl TokenPalette {
    /// The SGR sequence for a token kind ([`TokenKind::Plain`] is always unstyled).
    #[must_use]
    pub const fn sgr(&self, kind: TokenKind) -> &'static str {
        match kind {
            TokenKind::Plain => SGR_NONE,
            TokenKind::Keyword => self.keyword,
            TokenKind::Type => self.type_name,
            TokenKind::Function => self.function,
            TokenKind::Variable => self.variable,
            TokenKind::String => self.string,
            TokenKind::Number => self.number,
            TokenKind::Comment => self.comment,
            TokenKind::Operator => self.operator,
            TokenKind::Punctuation => self.punctuation,
            TokenKind::Attribute => self.attribute,
            TokenKind::Constant => self.constant,
            TokenKind::Tag => self.tag,
            TokenKind::Property => self.property,
            TokenKind::Regex => self.regex,
            TokenKind::Escape => self.escape,
            TokenKind::Markup => self.markup,
            TokenKind::Error => self.error,
        }
    }

    /// A palette that styles nothing.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            keyword: SGR_NONE,
            type_name: SGR_NONE,
            function: SGR_NONE,
            variable: SGR_NONE,
            string: SGR_NONE,
            number: SGR_NONE,
            comment: SGR_NONE,
            operator: SGR_NONE,
            punctuation: SGR_NONE,
            attribute: SGR_NONE,
            constant: SGR_NONE,
            tag: SGR_NONE,
            property: SGR_NONE,
            regex: SGR_NONE,
            escape: SGR_NONE,
            markup: SGR_NONE,
            error: SGR_NONE,
        }
    }

    /// The default palette for dark terminals.
    #[must_use]
    pub const fn default_dark() -> Self {
        Self {
            keyword: SGR_BOLD_MAGENTA,
            type_name: SGR_BOLD_YELLOW,
            function: SGR_BOLD_BLUE,
            variable: SGR_NONE,
            string: SGR_FG_GREEN,
            number: SGR_FG_CYAN,
            comment: SGR_FG_BRIGHT_BLACK,
            operator: SGR_NONE,
            punctuation: SGR_NONE,
            attribute: SGR_FG_YELLOW,
            constant: SGR_FG_CYAN,
            tag: SGR_FG_BLUE,
            property: SGR_FG_BRIGHT_CYAN,
            regex: SGR_FG_RED,
            escape: SGR_BOLD_GREEN,
            markup: SGR_FG_MAGENTA,
            error: SGR_REVERSE_RED,
        }
    }
}

/// OSC 8 hyperlink introducer (`\x1b]8;;`).
pub const OSC8_OPEN_PREFIX: &str = "\x1b]8;;";
/// OSC 8 string terminator (`\x1b\\`).
pub const OSC8_ST: &str = "\x1b\\";
/// OSC 8 hyperlink close sequence (`\x1b]8;;\x1b\\`).
pub const OSC8_CLOSE: &str = "\x1b]8;;\x1b\\";

/// SGR sequences for every rendered role. All fields are complete escape sequences (or empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnsiTheme {
    /// Emitted after every styled run; empty in [`AnsiTheme::plain`].
    pub reset: &'static str,
    /// Heading text.
    pub heading: &'static str,
    /// The `#` level prefix of a heading.
    pub heading_prefix: &'static str,
    /// `*emphasis*`
    pub emphasis: &'static str,
    /// `**strong**`
    pub strong: &'static str,
    /// `~~strikethrough~~`
    pub strikethrough: &'static str,
    /// Inline code.
    pub inline_code: &'static str,
    /// Link text.
    pub link_text: &'static str,
    /// The `(url)` suffix of a link.
    pub link_url: &'static str,
    /// Image placeholders.
    pub image: &'static str,
    /// Bullets and numbers.
    pub list_marker: &'static str,
    /// `[x]` markers.
    pub task_done: &'static str,
    /// `[ ]` markers.
    pub task_todo: &'static str,
    /// Block quote gutter.
    pub quote_gutter: &'static str,
    /// Thematic break.
    pub rule: &'static str,
    /// Table borders.
    pub table_border: &'static str,
    /// Table header cells.
    pub table_header: &'static str,
    /// Code block language label line.
    pub code_label: &'static str,
    /// Code block gutter.
    pub code_gutter: &'static str,
    /// Raw HTML shown literally.
    pub html: &'static str,
    /// Syntax token colours.
    pub tokens: TokenPalette,
    /// Whether to emit native OSC 8 terminal hyperlinks (`\x1b]8;;uri\x1b\\label\x1b]8;;\x1b\\`).
    pub osc8_hyperlinks: bool,
}

impl AnsiTheme {
    /// The default theme for dark terminals.
    #[must_use]
    pub const fn default_dark() -> Self {
        Self {
            reset: SGR_RESET,
            heading: SGR_BOLD_UNDERLINE,
            heading_prefix: SGR_BOLD,
            emphasis: SGR_ITALIC,
            strong: SGR_BOLD,
            strikethrough: SGR_STRIKETHROUGH,
            inline_code: SGR_REVERSE,
            link_text: SGR_UNDERLINE_BLUE,
            link_url: SGR_DIM,
            image: SGR_DIM,
            list_marker: SGR_BOLD,
            task_done: SGR_FG_GREEN,
            task_todo: SGR_FG_YELLOW,
            quote_gutter: SGR_FG_BRIGHT_BLACK,
            rule: SGR_FG_BRIGHT_BLACK,
            table_border: SGR_FG_BRIGHT_BLACK,
            table_header: SGR_BOLD,
            code_label: SGR_DIM_ITALIC,
            code_gutter: SGR_FG_BRIGHT_BLACK,
            html: SGR_DIM,
            tokens: TokenPalette::default_dark(),
            osc8_hyperlinks: false,
        }
    }

    /// Returns a copy of this theme with `osc8_hyperlinks` set to `enabled`.
    #[must_use]
    pub const fn with_osc8_hyperlinks(mut self, enabled: bool) -> Self {
        self.osc8_hyperlinks = enabled;
        self
    }

    /// Formats a label and target URI as an OSC 8 terminal hyperlink sequence.
    ///
    /// Control characters are stripped from `label`, and `uri` must pass `crate::html::is_safe_resource_link_url`
    /// with zero control or whitespace characters; unsafe URIs degrade to the plain sanitized `label`.
    #[must_use]
    pub fn format_osc8(uri: &str, label: &str) -> String {
        let safe_label = sanitize_terminal_inline(label);
        let trimmed_uri = uri.trim();
        if trimmed_uri.is_empty()
            || trimmed_uri
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
            || !crate::html::is_safe_resource_link_url(trimmed_uri)
        {
            return safe_label.into_owned();
        }
        format!("{OSC8_OPEN_PREFIX}{trimmed_uri}{OSC8_ST}{safe_label}{OSC8_CLOSE}")
    }

    /// A theme that emits no escape sequences at all.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            reset: SGR_NONE,
            heading: SGR_NONE,
            heading_prefix: SGR_NONE,
            emphasis: SGR_NONE,
            strong: SGR_NONE,
            strikethrough: SGR_NONE,
            inline_code: SGR_NONE,
            link_text: SGR_NONE,
            link_url: SGR_NONE,
            image: SGR_NONE,
            list_marker: SGR_NONE,
            task_done: SGR_NONE,
            task_todo: SGR_NONE,
            quote_gutter: SGR_NONE,
            rule: SGR_NONE,
            table_border: SGR_NONE,
            table_header: SGR_NONE,
            code_label: SGR_NONE,
            code_gutter: SGR_NONE,
            html: SGR_NONE,
            tokens: TokenPalette::plain(),
            osc8_hyperlinks: false,
        }
    }

    /// Wraps `text` in `style` + reset, or returns it unchanged when the style is empty.
    #[must_use]
    pub fn paint(&self, style: &str, text: &str) -> String {
        if style.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        let mut out = String::with_capacity(style.len() + text.len() + self.reset.len());
        out.push_str(style);
        out.push_str(text);
        out.push_str(self.reset);
        out
    }
}

impl Default for AnsiTheme {
    fn default() -> Self {
        Self::default_dark()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_theme_has_no_escapes() {
        let theme = AnsiTheme::plain();
        assert_eq!(theme.paint(theme.heading, "x"), "x");
        assert_eq!(theme.tokens.sgr(TokenKind::Keyword), "");
        let debug = format!("{theme:?}");
        assert!(!debug.contains('\u{1b}'));
    }

    #[test]
    fn dark_theme_paints_and_resets() {
        let theme = AnsiTheme::default_dark();
        assert_eq!(theme.paint(theme.strong, "x"), "\u{1b}[1mx\u{1b}[0m");
        assert_eq!(theme.paint(theme.strong, ""), "");
        assert_eq!(theme.tokens.sgr(TokenKind::Plain), "");
        assert_eq!(theme.tokens.sgr(TokenKind::Keyword), SGR_BOLD_MAGENTA);
    }
}
