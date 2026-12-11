//! Detection and classification of ASCII-art diagrams and Unicode box-drawing blocks.
//!
//! Shared across CLI, TUI, Native FFI (`flm-ffi`), and Web WASM (`flm-web`) so unfenced and
//! fenced text diagrams are recognized in a single Rust source of truth.

use crate::{
    ast::{CodeLanguage, MdBlock, MdInline},
    highlight::plain_lines,
};

/// Language identifiers that explicitly denote ASCII art or plain-text diagrams.
pub const ASCII_ART_LANGUAGES: &[&str] = &[
    "ascii", "art", "text", "txt", "diagram", "box", "banner", "plain", "tree", "chart",
];

/// Unicode box-drawing and geometric diagram characters.
pub const BOX_DRAWING_CHARS: &[char] = &[
    '┌', '┐', '└', '┘', '├', '┤', '┬', '┴', '┼', '│', '─', '╭', '╮', '╯', '╰', '═', '║', '╔', '╗',
    '╚', '╝', '╠', '╣', '╦', '╩', '╬', '▲', '▼', '◄', '►', '◀', '▶', '■', '□', '●', '○', '◆', '◇',
    '•', '§', '¶', '†', '‡',
];

/// Minimum number of diagrammatic lines required to classify a block as ASCII art.
const MIN_DIAGRAM_LINES: usize = 2;

/// Numerator of the minimum diagrammatic line ratio (`4 / 10 == 40%`).
const MIN_DIAGRAM_RATIO_NUM: usize = 4;

/// Denominator of the minimum diagrammatic line ratio (`4 / 10 == 40%`).
const MIN_DIAGRAM_RATIO_DEN: usize = 10;

/// Minimum length of a repeated horizontal border line (`----`, `====`).
const MIN_BORDER_RUN_LEN: usize = 4;

/// Minimum length of a candidate diagram line.
const MIN_DIAGRAM_LINE_LEN: usize = 3;

/// Classification mode for C-FFI dispatch (`flm_ffi_classify_ascii_art`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsciiArtQuery {
    /// Checks [`is_ascii_art_language`].
    Language = 0,
    /// Checks [`contains_ascii_art`].
    Contains = 1,
    /// Checks [`is_unfenced_ascii_art_block`].
    UnfencedBlock = 2,
    /// Checks [`has_box_drawing_unicode`].
    HasBoxUnicode = 3,
    /// Checks [`looks_like_diagram_line`].
    DiagramLine = 4,
}

impl AsciiArtQuery {
    /// Converts a raw `u8` discriminant into a typed [`AsciiArtQuery`].
    #[must_use]
    pub const fn from_u8(mode: u8) -> Option<Self> {
        match mode {
            0 => Some(Self::Language),
            1 => Some(Self::Contains),
            2 => Some(Self::UnfencedBlock),
            3 => Some(Self::HasBoxUnicode),
            4 => Some(Self::DiagramLine),
            _ => None,
        }
    }

    /// Evaluates this query on `input`.
    #[must_use]
    pub fn evaluate(self, input: &str) -> bool {
        match self {
            Self::Language => is_ascii_art_language(input),
            Self::Contains => contains_ascii_art(input),
            Self::UnfencedBlock => is_unfenced_ascii_art_block(input),
            Self::HasBoxUnicode => has_box_drawing_unicode(input),
            Self::DiagramLine => looks_like_diagram_line(input.trim()),
        }
    }
}

/// Returns `true` when `language` is a known ASCII-art or monospaced diagram language tag.
#[must_use]
pub fn is_ascii_art_language(language: &str) -> bool {
    let clean = language.trim().to_ascii_lowercase();
    ASCII_ART_LANGUAGES.contains(&clean.as_str())
}

/// Returns `true` when `line` contains any Unicode box-drawing or geometric diagram glyph.
#[must_use]
pub fn has_box_drawing_unicode(line: &str) -> bool {
    line.chars().any(|ch| BOX_DRAWING_CHARS.contains(&ch))
}

/// Returns `true` when a trimmed line exhibits ASCII diagram patterns (`+---+`, arrows, borders).
#[must_use]
pub fn looks_like_diagram_line(trimmed: &str) -> bool {
    if trimmed.len() < MIN_DIAGRAM_LINE_LEN {
        return false;
    }

    if trimmed.starts_with('+')
        && trimmed.ends_with('+')
        && (trimmed.contains('-') || trimmed.contains('='))
    {
        return true;
    }

    if trimmed.starts_with('|') && trimmed.ends_with('|') && !trimmed.contains("---") {
        return true;
    }

    if trimmed.contains("--->")
        || trimmed.contains("<---")
        || trimmed.contains("===>")
        || trimmed.contains("<===")
        || trimmed.contains("──►")
        || trimmed.contains("◄──")
        || trimmed.starts_with("|--")
        || trimmed.starts_with("|__")
        || trimmed.starts_with(r"\--")
    {
        return true;
    }

    let char_count = trimmed.chars().count();
    char_count >= MIN_BORDER_RUN_LEN
        && trimmed.chars().all(|ch| {
            matches!(
                ch,
                '+' | '-' | '=' | '*' | '#' | '_' | '~' | '|' | '/' | '\\'
            )
        })
}

/// Returns `true` when `text` contains box-drawing characters or at least two diagram lines.
#[must_use]
pub fn contains_ascii_art(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if has_box_drawing_unicode(text) {
        return true;
    }
    let mut diagram_lines = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if looks_like_diagram_line(trimmed) {
            diagram_lines += 1;
            if diagram_lines >= MIN_DIAGRAM_LINES {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when a multi-line plain-text block is an unfenced ASCII-art diagram.
#[must_use]
pub fn is_unfenced_ascii_art_block(text: &str) -> bool {
    let mut diagram_lines = 0usize;
    let mut non_empty_lines = 0usize;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        non_empty_lines += 1;
        if looks_like_diagram_line(trimmed) || has_box_drawing_unicode(line) {
            diagram_lines += 1;
        }
    }

    if non_empty_lines < MIN_DIAGRAM_LINES || diagram_lines < MIN_DIAGRAM_LINES {
        return false;
    }
    diagram_lines.saturating_mul(MIN_DIAGRAM_RATIO_DEN)
        >= non_empty_lines.saturating_mul(MIN_DIAGRAM_RATIO_NUM)
}

/// Extracts plain text from an inline slice if it consists solely of text and line breaks.
pub(crate) fn extract_plain_multiline_text(inlines: &[MdInline]) -> Option<String> {
    let mut out = String::new();
    for inline in inlines {
        match inline {
            MdInline::Text(t) => out.push_str(t),
            MdInline::SoftBreak | MdInline::HardBreak => out.push('\n'),
            _ => return None,
        }
    }
    Some(out)
}

/// Promotes paragraphs that consist of unfenced ASCII art into `CodeBlock` with language `"ascii"`.
pub fn promote_unfenced_ascii_art_blocks(blocks: &mut [MdBlock]) {
    for block in blocks.iter_mut() {
        match block {
            MdBlock::Paragraph { inlines } => {
                if let Some(raw_text) = extract_plain_multiline_text(inlines)
                    && is_unfenced_ascii_art_block(&raw_text)
                {
                    *block = MdBlock::CodeBlock {
                        language: CodeLanguage::Named("ascii".to_owned()),
                        lines: plain_lines(&raw_text),
                    };
                }
            }
            MdBlock::BlockQuote { blocks: nested } => {
                promote_unfenced_ascii_art_blocks(nested);
            }
            MdBlock::List { items, .. } => {
                for item in items {
                    promote_unfenced_ascii_art_blocks(&mut item.blocks);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_ascii_art_languages() {
        assert!(is_ascii_art_language("ascii"));
        assert!(is_ascii_art_language("ART"));
        assert!(is_ascii_art_language("diagram"));
        assert!(!is_ascii_art_language("rust"));
        assert!(!is_ascii_art_language("dart"));
    }

    #[test]
    fn detects_unicode_and_ascii_boxes() {
        let unicode_box = "┌───────┐   ┌───────┐\n│ User  ├──►│ Model │\n└───────┘   └───────┘";
        assert!(contains_ascii_art(unicode_box));
        assert!(is_unfenced_ascii_art_block(unicode_box));

        let ascii_box = "+-------+   +-------+\n| Input |-->| Output|\n+-------+   +-------+";
        assert!(contains_ascii_art(ascii_box));
        assert!(is_unfenced_ascii_art_block(ascii_box));

        let prose = "This is a normal paragraph discussing model training parameters.";
        assert!(!contains_ascii_art(prose));
        assert!(!is_unfenced_ascii_art_block(prose));
    }
}
