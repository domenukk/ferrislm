//! GFM table rendering with box-drawing borders.
//!
//! Column widths are the widest cell measured with `unicode-width`; when the table would
//! exceed the available width the widest columns shrink (down to [`MIN_COLUMN_WIDTH`]) and cell
//! text wraps inside its column, so borders always line up.

use super::{
    inline::{WrappedLine, display_width, inlines_to_atoms, wrap_atoms},
    style::AnsiTheme,
};
use crate::ast::{ColumnAlignment, MdInline};

/// Narrowest a column may be squeezed to when the table is wider than the terminal.
pub const MIN_COLUMN_WIDTH: usize = 3;
/// Cells are padded by one space on each side.
const CELL_PADDING: usize = 1;
/// Border column plus padding per cell: `│ … `.
const PER_COLUMN_OVERHEAD: usize = 1 + 2 * CELL_PADDING;
/// The closing border.
const TRAILING_OVERHEAD: usize = 1;

const HORIZONTAL: &str = "─";
const VERTICAL: &str = "│";
const TOP_LEFT: &str = "┌";
const TOP_JOIN: &str = "┬";
const TOP_RIGHT: &str = "┐";
const MID_LEFT: &str = "├";
const MID_JOIN: &str = "┼";
const MID_RIGHT: &str = "┤";
const BOTTOM_LEFT: &str = "└";
const BOTTOM_JOIN: &str = "┴";
const BOTTOM_RIGHT: &str = "┘";

/// Which horizontal border to draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Border {
    Top,
    Middle,
    Bottom,
}

impl Border {
    const fn glyphs(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Top => (TOP_LEFT, TOP_JOIN, TOP_RIGHT),
            Self::Middle => (MID_LEFT, MID_JOIN, MID_RIGHT),
            Self::Bottom => (BOTTOM_LEFT, BOTTOM_JOIN, BOTTOM_RIGHT),
        }
    }
}

/// A table ready for layout.
#[derive(Debug)]
pub(crate) struct TableLayout<'a> {
    alignments: &'a [ColumnAlignment],
    header: &'a [Vec<MdInline>],
    rows: &'a [Vec<Vec<MdInline>>],
    columns: usize,
}

impl<'a> TableLayout<'a> {
    pub(crate) fn new(
        alignments: &'a [ColumnAlignment],
        header: &'a [Vec<MdInline>],
        rows: &'a [Vec<Vec<MdInline>>],
    ) -> Self {
        let columns = alignments
            .len()
            .max(header.len())
            .max(rows.iter().map(Vec::len).fold(0, usize::max));
        Self {
            alignments,
            header,
            rows,
            columns,
        }
    }

    fn alignment(&self, column: usize) -> ColumnAlignment {
        self.alignments
            .get(column)
            .copied()
            .unwrap_or(ColumnAlignment::None)
    }

    fn cell(row: &[Vec<MdInline>], column: usize) -> &[MdInline] {
        row.get(column).map_or(&[], Vec::as_slice)
    }

    /// Natural width of every column: the widest unwrapped cell.
    fn natural_widths(&self) -> Vec<usize> {
        let mut widths = vec![0usize; self.columns];
        for row in std::iter::once(self.header).chain(self.rows.iter().map(Vec::as_slice)) {
            for (column, width) in widths.iter_mut().enumerate() {
                let text = MdInline::plain_text(Self::cell(row, column));
                *width = (*width).max(display_width(&text));
            }
        }
        widths
    }

    /// Shrinks the widest columns until the table fits `available` (or every column is at the
    /// minimum).
    fn fit_widths(&self, available: usize) -> Vec<usize> {
        let mut widths = self.natural_widths();
        let overhead = self.columns * PER_COLUMN_OVERHEAD + TRAILING_OVERHEAD;
        loop {
            let total: usize = widths.iter().sum::<usize>() + overhead;
            if total <= available {
                break;
            }
            let widest = widths
                .iter()
                .enumerate()
                .max_by_key(|(_, width)| **width)
                .map(|(index, _)| index);
            match widest {
                Some(index) if widths.get(index).is_some_and(|w| *w > MIN_COLUMN_WIDTH) => {
                    if let Some(width) = widths.get_mut(index) {
                        *width -= 1;
                    }
                }
                _ => break,
            }
        }
        widths
    }

    fn border(kind: Border, widths: &[usize], theme: &AnsiTheme) -> String {
        let (left, join, right) = kind.glyphs();
        let mut line = String::from(left);
        for (index, width) in widths.iter().enumerate() {
            if index > 0 {
                line.push_str(join);
            }
            line.push_str(&HORIZONTAL.repeat(width + 2 * CELL_PADDING));
        }
        line.push_str(right);
        theme.paint(theme.table_border, &line)
    }

    /// Renders one logical row as one or more physical lines.
    fn row_lines(
        &self,
        row: &[Vec<MdInline>],
        widths: &[usize],
        theme: &AnsiTheme,
        style: &str,
    ) -> Vec<String> {
        let cells: Vec<Vec<WrappedLine>> = widths
            .iter()
            .enumerate()
            .map(|(column, width)| {
                let atoms = inlines_to_atoms(Self::cell(row, column), theme, style);
                wrap_atoms(&atoms, *width)
            })
            .collect();
        let height = cells.iter().map(Vec::len).fold(1, usize::max);
        let border = theme.paint(theme.table_border, VERTICAL);
        let padding = " ".repeat(CELL_PADDING);
        (0..height)
            .map(|line_index| {
                let mut line = String::new();
                for (column, width) in widths.iter().enumerate() {
                    line.push_str(&border);
                    line.push_str(&padding);
                    let wrapped = cells.get(column).and_then(|lines| lines.get(line_index));
                    let (text, text_width) = match wrapped {
                        Some(wrapped) => (wrapped.render(theme), wrapped.width()),
                        None => (String::new(), 0),
                    };
                    let (before, after) = pad_for(self.alignment(column), *width, text_width);
                    line.push_str(&" ".repeat(before));
                    line.push_str(&text);
                    line.push_str(&" ".repeat(after));
                    line.push_str(&padding);
                }
                line.push_str(&border);
                line
            })
            .collect()
    }

    /// Renders the whole table into output lines.
    pub(crate) fn render(&self, theme: &AnsiTheme, available: usize) -> Vec<String> {
        if self.columns == 0 {
            return Vec::new();
        }
        let widths = self.fit_widths(available);
        let mut lines = vec![Self::border(Border::Top, &widths, theme)];
        lines.extend(self.row_lines(self.header, &widths, theme, theme.table_header));
        lines.push(Self::border(Border::Middle, &widths, theme));
        for row in self.rows {
            lines.extend(self.row_lines(row, &widths, theme, ""));
        }
        lines.push(Self::border(Border::Bottom, &widths, theme));
        lines
    }
}

/// Padding before and after a cell's text for the given alignment.
const fn pad_for(alignment: ColumnAlignment, width: usize, text_width: usize) -> (usize, usize) {
    let slack = width.saturating_sub(text_width);
    match alignment {
        ColumnAlignment::Left | ColumnAlignment::None => (0, slack),
        ColumnAlignment::Right => (slack, 0),
        ColumnAlignment::Center => {
            let before = slack.div_euclid(2);
            (before, slack - before)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(text: &str) -> Vec<MdInline> {
        vec![MdInline::Text(text.to_owned())]
    }

    #[test]
    fn padding_follows_alignment() {
        assert_eq!(pad_for(ColumnAlignment::Left, 5, 2), (0, 3));
        assert_eq!(pad_for(ColumnAlignment::Right, 5, 2), (3, 0));
        assert_eq!(pad_for(ColumnAlignment::Center, 5, 2), (1, 2));
        assert_eq!(pad_for(ColumnAlignment::None, 2, 5), (0, 0));
    }

    #[test]
    fn narrow_terminals_shrink_and_wrap_cells() {
        let header = vec![cell("name"), cell("description")];
        let rows = vec![vec![cell("x"), cell("a fairly long description text")]];
        let layout = TableLayout::new(&[], &header, &rows);
        let lines = layout.render(&AnsiTheme::plain(), 24);
        for line in &lines {
            assert!(display_width(line) <= 24, "{line:?} too wide");
        }
        assert!(lines.len() > 4, "long cell should wrap: {lines:?}");
        let first_width = display_width(&lines[0]);
        assert!(lines.iter().all(|line| display_width(line) == first_width));
    }

    #[test]
    fn ragged_rows_are_padded_to_the_header() {
        let header = vec![cell("a"), cell("b")];
        let rows = vec![vec![cell("1")], vec![cell("1"), cell("2"), cell("3")]];
        let layout = TableLayout::new(
            &[ColumnAlignment::Left, ColumnAlignment::Right],
            &header,
            &rows,
        );
        let lines = layout.render(&AnsiTheme::plain(), 80);
        assert_eq!(lines[0], "┌───┬───┬───┐");
        assert_eq!(lines[1], "│ a │ b │   │");
        assert_eq!(lines[2], "├───┼───┼───┤");
        assert_eq!(lines[3], "│ 1 │   │   │");
        assert_eq!(lines[4], "│ 1 │ 2 │ 3 │");
        assert_eq!(lines[5], "└───┴───┴───┘");
        assert_eq!(lines.len(), 6);
    }
}
