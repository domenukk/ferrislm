//! Deterministic VT100 / ANSI Virtual Screen-Buffer (`80x24` and `120x40` cell grids) (`L135.A.1`).
//!
//! Parses CSI cursor movements (`CUU`, `CUD`, `CUF`, `CUB`, `CHA`, `CUP`), SGR 24-bit `TrueColor`
//! (`38;2;R;G;B` / `48;2;R;G;B`) and standard 16-color attributes, line/screen erase (`EL`, `ED`),
//! DECSTBM scroll regions (`CSI top;bottom r`, `SU`, `SD`), DEC Mode 2026 synchronized output frames,
//! box-drawing border characters (`─`, `│`, `╭`, `╮`, `╰`, `╯`, `▸`, `▾`), and terminal resize reflow.

#![forbid(unsafe_code)]

/// Standard 80 columns for [`Vt100ScreenDimensions::Standard80x24`].
pub const VT100_STANDARD_COLS: usize = 80;
/// Standard 24 rows for [`Vt100ScreenDimensions::Standard80x24`].
pub const VT100_STANDARD_ROWS: usize = 24;
/// Wide 120 columns for [`Vt100ScreenDimensions::Wide120x40`].
pub const VT100_WIDE_COLS: usize = 120;
/// Wide 40 rows for [`Vt100ScreenDimensions::Wide120x40`].
pub const VT100_WIDE_ROWS: usize = 40;

/// Canonical terminal viewport dimensions for deterministic VT100 testing (`L135.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vt100ScreenDimensions {
    /// Classic `80x24` terminal viewport.
    Standard80x24,
    /// Modern wide `120x40` terminal viewport.
    Wide120x40,
    /// Arbitrary `(cols, rows)` viewport dimensions.
    Custom {
        /// Number of character columns.
        cols: usize,
        /// Number of character rows.
        rows: usize,
    },
}

impl Vt100ScreenDimensions {
    /// Returns `(cols, rows)` for this dimension preset.
    #[must_use]
    pub const fn cols_and_rows(self) -> (usize, usize) {
        match self {
            Self::Standard80x24 => (VT100_STANDARD_COLS, VT100_STANDARD_ROWS),
            Self::Wide120x40 => (VT100_WIDE_COLS, VT100_WIDE_ROWS),
            Self::Custom { cols, rows } => {
                let safe_cols = if cols == 0 { 1 } else { cols };
                let safe_rows = if rows == 0 { 1 } else { rows };
                (safe_cols, safe_rows)
            }
        }
    }
}

/// 24-bit `TrueColor` RGB attribute applied to a [`Vt100Cell`] via SGR sequences (`L135.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Vt100RgbColor {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
}

impl Vt100RgbColor {
    /// Creates a new [`Vt100RgbColor`].
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Classification of Unicode box-drawing and progressive-disclosure glyph markers (`L135.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vt100BoxDrawingKind {
    /// Horizontal line (`─`, `━`, `═`).
    Horizontal,
    /// Vertical bar (`│`, `┃`, `║`).
    Vertical,
    /// Top-left corner (`╭`, `┌`, `╔`).
    TopLeftCorner,
    /// Top-right corner (`╮`, `┐`, `╗`).
    TopRightCorner,
    /// Bottom-left corner (`╰`, `└`, `╚`).
    BottomLeftCorner,
    /// Bottom-right corner (`╯`, `┘`, `╝`).
    BottomRightCorner,
    /// Tee or cross junction (`├`, `┤`, `┬`, `┴`, `┼`).
    Junction,
    /// Progressive-disclosure fold indicator (`▸`, `▾`, `●`, `✓`, `✗`).
    DisclosureGlyph,
}

impl Vt100BoxDrawingKind {
    /// Classifies `ch` if it is a recognized box-drawing or progressive-disclosure glyph.
    #[must_use]
    pub const fn classify(ch: char) -> Option<Self> {
        match ch {
            '─' | '━' | '═' => Some(Self::Horizontal),
            '│' | '┃' | '║' => Some(Self::Vertical),
            '╭' | '┌' | '╔' => Some(Self::TopLeftCorner),
            '╮' | '┐' | '╗' => Some(Self::TopRightCorner),
            '╰' | '└' | '╚' => Some(Self::BottomLeftCorner),
            '╯' | '┘' | '╝' => Some(Self::BottomRightCorner),
            '├' | '┤' | '┬' | '┴' | '┼' => Some(Self::Junction),
            '▸' | '▾' | '●' | '✓' | '✗' => Some(Self::DisclosureGlyph),
            _ => None,
        }
    }
}

/// Single character cell inside [`Vt100ScreenBuffer`] (`L135.A.1`).
/// Text styling flags for a VT100 character cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vt100StyleFlags {
    /// Whether SGR bold (`\x1b[1m`) is active.
    pub bold: bool,
    /// Whether SGR dim/faint (`\x1b[2m`) is active.
    pub dim: bool,
    /// Whether SGR italic (`\x1b[3m`) is active.
    pub italic: bool,
}

/// Additional text presentation flags for a VT100 character cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vt100FormatFlags {
    /// Whether SGR underline (`\x1b[4m`) is active.
    pub underline: bool,
    /// Whether SGR reverse video (`\x1b[7m`) is active.
    pub reverse: bool,
}

/// Single character cell on the simulated VT100 terminal screen grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vt100Cell {
    /// Visible Unicode scalar value in this cell (`' '` when blank).
    pub ch: char,
    /// Optional foreground 24-bit RGB color (`None` = default terminal foreground).
    pub fg: Option<Vt100RgbColor>,
    /// Optional background 24-bit RGB color (`None` = default terminal background).
    pub bg: Option<Vt100RgbColor>,
    /// Font style flags (bold, dim, italic).
    pub style: Vt100StyleFlags,
    /// Presentation formatting flags (underline, reverse).
    pub format: Vt100FormatFlags,
}

impl Default for Vt100Cell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: None,
            bg: None,
            style: Vt100StyleFlags::default(),
            format: Vt100FormatFlags::default(),
        }
    }
}

impl Vt100Cell {
    /// Returns the [`Vt100BoxDrawingKind`] if this cell holds a box-drawing or disclosure character.
    #[must_use]
    pub const fn box_drawing_kind(&self) -> Option<Vt100BoxDrawingKind> {
        Vt100BoxDrawingKind::classify(self.ch)
    }

    /// Whether SGR bold is active.
    #[must_use]
    pub const fn bold(&self) -> bool {
        self.style.bold
    }

    /// Whether SGR dim is active.
    #[must_use]
    pub const fn dim(&self) -> bool {
        self.style.dim
    }

    /// Whether SGR italic is active.
    #[must_use]
    pub const fn italic(&self) -> bool {
        self.style.italic
    }

    /// Whether SGR underline is active.
    #[must_use]
    pub const fn underline(&self) -> bool {
        self.format.underline
    }

    /// Whether SGR reverse video is active.
    #[must_use]
    pub const fn reverse(&self) -> bool {
        self.format.reverse
    }
}

/// 0-indexed cursor position `(row, col)` in [`Vt100ScreenBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vt100CursorPosition {
    /// 0-indexed row (`0..rows`).
    pub row: usize,
    /// 0-indexed column (`0..cols`).
    pub col: usize,
}

/// Inclusive 0-indexed vertical scroll region (`DECSTBM`, `CSI top;bottom r`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vt100ScrollRegion {
    /// Top row index (0-based, inclusive).
    pub top_row: usize,
    /// Bottom row index (0-based, inclusive).
    pub bottom_row: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct ActiveSgrStyle {
    fg: Option<Vt100RgbColor>,
    bg: Option<Vt100RgbColor>,
    style: Vt100StyleFlags,
    format: Vt100FormatFlags,
}

impl ActiveSgrStyle {
    const fn to_cell(self, ch: char) -> Vt100Cell {
        Vt100Cell {
            ch,
            fg: self.fg,
            bg: self.bg,
            style: self.style,
            format: self.format,
        }
    }
}

/// Deterministic VT100/ANSI virtual screen buffer (`L135.A.1`).
#[derive(Debug, Clone)]
pub struct Vt100ScreenBuffer {
    cols: usize,
    rows: usize,
    cells: Vec<Vec<Vt100Cell>>,
    cursor: Vt100CursorPosition,
    saved_cursor: Vt100CursorPosition,
    scroll_region: Vt100ScrollRegion,
    style: ActiveSgrStyle,
    sync_output_active: bool,
    completed_sync_frames: usize,
    osc52_clipboard_payloads: Vec<String>,
    logical_lines: Vec<Vec<Vt100Cell>>,
}

impl Vt100ScreenBuffer {
    /// Creates a new [`Vt100ScreenBuffer`] for the given [`Vt100ScreenDimensions`].
    #[must_use]
    pub fn new(dimensions: Vt100ScreenDimensions) -> Self {
        let (cols, rows) = dimensions.cols_and_rows();
        Self::with_cols_and_rows(cols, rows)
    }

    /// Creates a standard `80x24` [`Vt100ScreenBuffer`].
    #[must_use]
    pub fn new_80x24() -> Self {
        Self::new(Vt100ScreenDimensions::Standard80x24)
    }

    /// Creates a wide `120x40` [`Vt100ScreenBuffer`].
    #[must_use]
    pub fn new_120x40() -> Self {
        Self::new(Vt100ScreenDimensions::Wide120x40)
    }

    /// Creates a [`Vt100ScreenBuffer`] with explicit `(cols, rows)`.
    #[must_use]
    pub fn with_cols_and_rows(cols: usize, rows: usize) -> Self {
        let safe_cols = cols.max(1);
        let safe_rows = rows.max(1);
        Self {
            cols: safe_cols,
            rows: safe_rows,
            cells: vec![vec![Vt100Cell::default(); safe_cols]; safe_rows],
            cursor: Vt100CursorPosition { row: 0, col: 0 },
            saved_cursor: Vt100CursorPosition { row: 0, col: 0 },
            scroll_region: Vt100ScrollRegion {
                top_row: 0,
                bottom_row: safe_rows - 1,
            },
            style: ActiveSgrStyle::default(),
            sync_output_active: false,
            completed_sync_frames: 0,
            osc52_clipboard_payloads: Vec::new(),
            logical_lines: Vec::new(),
        }
    }

    /// Returns the number of columns (`cols`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the number of rows (`rows`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the current 0-indexed [`Vt100CursorPosition`].
    #[must_use]
    pub const fn cursor(&self) -> Vt100CursorPosition {
        self.cursor
    }

    /// Returns the active [`Vt100ScrollRegion`].
    #[must_use]
    pub const fn scroll_region(&self) -> Vt100ScrollRegion {
        self.scroll_region
    }

    /// Returns `true` if DEC Mode 2026 (`\x1b[?2026h`) is currently open.
    #[must_use]
    pub const fn is_sync_output_active(&self) -> bool {
        self.sync_output_active
    }

    /// Returns the count of completed DEC Mode 2026 synchronized frames (`\x1b[?2026h ... \x1b[?2026l`).
    #[must_use]
    pub const fn completed_sync_frames(&self) -> usize {
        self.completed_sync_frames
    }

    /// Returns all captured OSC 52 clipboard payloads (`\x1b]52;c;<base64>\x07` or `\x1b\\`).
    #[must_use]
    pub fn osc52_clipboard_payloads(&self) -> &[String] {
        &self.osc52_clipboard_payloads
    }

    /// Returns a reference to the [`Vt100Cell`] at `(row, col)` if within bounds.
    #[must_use]
    pub fn cell_at(&self, row: usize, col: usize) -> Option<&Vt100Cell> {
        self.cells.get(row).and_then(|r| r.get(col))
    }

    /// Feeds a UTF-8 ANSI/VT100 byte or string stream into the screen buffer.
    pub fn feed_str(&mut self, input: &str) {
        let chars: Vec<char> = input.chars().collect();
        let mut idx = 0;
        while let Some(&ch) = chars.get(idx) {
            if ch == '\x1b' {
                idx = self.parse_escape(&chars, idx + 1);
                continue;
            }
            self.put_char(ch);
            idx += 1;
        }
        self.snapshot_logical_lines();
    }

    /// Feeds raw bytes into the screen buffer (lossily decoded as UTF-8).
    pub fn feed_bytes(&mut self, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        self.feed_str(&text);
    }

    fn put_char(&mut self, ch: char) {
        match ch {
            '\r' => {
                self.cursor.col = 0;
            }
            '\n' => {
                self.line_feed();
                self.cursor.col = 0;
            }
            '\x08' => {
                self.cursor.col = self.cursor.col.saturating_sub(1);
            }
            '\t' => {
                let next_stop = (self.cursor.col.div_euclid(8) + 1) * 8;
                self.cursor.col = next_stop.min(self.cols - 1);
            }
            c if c.is_control() => {}
            printable => {
                if self.cursor.col >= self.cols {
                    self.cursor.col = 0;
                    self.line_feed();
                }
                if let Some(row_cells) = self.cells.get_mut(self.cursor.row)
                    && let Some(cell) = row_cells.get_mut(self.cursor.col)
                {
                    *cell = self.style.to_cell(printable);
                }
                self.cursor.col += 1;
            }
        }
    }

    fn line_feed(&mut self) {
        if self.cursor.row == self.scroll_region.bottom_row {
            self.scroll_up_in_region(1);
        } else if self.cursor.row + 1 < self.rows {
            self.cursor.row += 1;
        }
    }

    /// Scrolls lines up within the active [`Vt100ScrollRegion`] by `count` rows.
    pub fn scroll_up_in_region(&mut self, count: usize) {
        let top = self.scroll_region.top_row.min(self.rows - 1);
        let bottom = self.scroll_region.bottom_row.min(self.rows - 1);
        if top > bottom {
            return;
        }
        let span = bottom - top + 1;
        let shift = count.min(span);
        for _ in 0..shift {
            self.cells.remove(top);
            self.cells
                .insert(bottom, vec![Vt100Cell::default(); self.cols]);
        }
    }

    /// Scrolls lines down within the active [`Vt100ScrollRegion`] by `count` rows.
    pub fn scroll_down_in_region(&mut self, count: usize) {
        let top = self.scroll_region.top_row.min(self.rows - 1);
        let bottom = self.scroll_region.bottom_row.min(self.rows - 1);
        if top > bottom {
            return;
        }
        let span = bottom - top + 1;
        let shift = count.min(span);
        for _ in 0..shift {
            self.cells.remove(bottom);
            self.cells
                .insert(top, vec![Vt100Cell::default(); self.cols]);
        }
    }

    fn parse_escape(&mut self, chars: &[char], start: usize) -> usize {
        let Some(&next) = chars.get(start) else {
            return start;
        };
        match next {
            '[' => self.parse_csi(chars, start + 1),
            ']' => self.parse_osc(chars, start + 1),
            '7' => {
                self.saved_cursor = self.cursor;
                start + 1
            }
            '8' => {
                self.cursor = Vt100CursorPosition {
                    row: self.saved_cursor.row.min(self.rows - 1),
                    col: self.saved_cursor.col.min(self.cols - 1),
                };
                start + 1
            }
            _ => start + 1,
        }
    }

    fn parse_osc(&mut self, chars: &[char], start: usize) -> usize {
        let mut idx = start;
        let mut payload = String::new();
        while let Some(&ch) = chars.get(idx) {
            if ch == '\x07' {
                idx += 1;
                break;
            }
            if ch == '\x1b' && chars.get(idx + 1) == Some(&'\\') {
                idx += 2;
                break;
            }
            payload.push(ch);
            idx += 1;
        }
        if let Some(rest) = payload.strip_prefix("52;")
            && let Some((_, b64)) = rest.split_once(';')
        {
            self.osc52_clipboard_payloads.push(b64.to_owned());
        }
        idx
    }

    fn parse_csi(&mut self, chars: &[char], start: usize) -> usize {
        let mut idx = start;
        let mut params = String::new();
        while let Some(&ch) = chars.get(idx) {
            if ('@'..='~').contains(&ch) {
                self.dispatch_csi(&params, ch);
                return idx + 1;
            }
            params.push(ch);
            idx += 1;
        }
        idx
    }

    fn erase_in_line(&mut self, mode: usize) {
        let Some(row_cells) = self.cells.get_mut(self.cursor.row) else {
            return;
        };
        match mode {
            0 => {
                for col in self.cursor.col..self.cols {
                    if let Some(c) = row_cells.get_mut(col) {
                        *c = Vt100Cell::default();
                    }
                }
            }
            1 => {
                let end = self.cursor.col.min(self.cols - 1);
                for col in 0..=end {
                    if let Some(c) = row_cells.get_mut(col) {
                        *c = Vt100Cell::default();
                    }
                }
            }
            2 => {
                for c in row_cells.iter_mut() {
                    *c = Vt100Cell::default();
                }
            }
            _ => {}
        }
    }

    fn erase_in_display(&mut self, mode: usize) {
        match mode {
            0 => {
                if let Some(row_cells) = self.cells.get_mut(self.cursor.row) {
                    for col in self.cursor.col..self.cols {
                        if let Some(c) = row_cells.get_mut(col) {
                            *c = Vt100Cell::default();
                        }
                    }
                }
                for r in (self.cursor.row + 1)..self.rows {
                    if let Some(row_cells) = self.cells.get_mut(r) {
                        for c in row_cells.iter_mut() {
                            *c = Vt100Cell::default();
                        }
                    }
                }
            }
            1 => {
                for r in 0..self.cursor.row {
                    if let Some(row_cells) = self.cells.get_mut(r) {
                        for c in row_cells.iter_mut() {
                            *c = Vt100Cell::default();
                        }
                    }
                }
                if let Some(row_cells) = self.cells.get_mut(self.cursor.row) {
                    let end = self.cursor.col.min(self.cols - 1);
                    for col in 0..=end {
                        if let Some(c) = row_cells.get_mut(col) {
                            *c = Vt100Cell::default();
                        }
                    }
                }
            }
            2 | 3 => {
                for row_cells in &mut self.cells {
                    for c in row_cells.iter_mut() {
                        *c = Vt100Cell::default();
                    }
                }
            }
            _ => {}
        }
    }

    fn dispatch_csi(&mut self, raw_params: &str, final_char: char) {
        if let Some(private_params) = raw_params.strip_prefix('?') {
            if private_params == "2026" {
                if final_char == 'h' {
                    self.sync_output_active = true;
                } else if final_char == 'l' {
                    if self.sync_output_active {
                        self.completed_sync_frames += 1;
                    }
                    self.sync_output_active = false;
                }
            }
            return;
        }

        let cleaned = raw_params.trim_start_matches(['>', '=', '?']);
        let nums: Vec<usize> = if cleaned.is_empty() {
            Vec::new()
        } else {
            cleaned
                .split(';')
                .map(|s| match s.parse::<usize>().as_ref() {
                    Ok(&v) => v,
                    Err(_parse_err) => 0,
                })
                .collect()
        };

        match final_char {
            'A' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.cursor.row = self.cursor.row.saturating_sub(n);
            }
            'B' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.cursor.row = (self.cursor.row + n).min(self.rows - 1);
            }
            'C' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.cursor.col = (self.cursor.col + n).min(self.cols - 1);
            }
            'D' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.cursor.col = self.cursor.col.saturating_sub(n);
            }
            'G' => {
                let col_1based = nums.first().copied().unwrap_or(1).max(1);
                self.cursor.col = (col_1based - 1).min(self.cols - 1);
            }
            'H' | 'f' => {
                let row_1based = nums.first().copied().unwrap_or(1).max(1);
                let col_1based = nums.get(1).copied().unwrap_or(1).max(1);
                self.cursor.row = (row_1based - 1).min(self.rows - 1);
                self.cursor.col = (col_1based - 1).min(self.cols - 1);
            }
            'K' => {
                let mode = match nums.first() {
                    Some(&val) => val,
                    None => 0,
                };
                self.erase_in_line(mode);
            }
            'J' => {
                let mode = match nums.first() {
                    Some(&val) => val,
                    None => 0,
                };
                self.erase_in_display(mode);
            }
            'r' => {
                let top_1 = nums.first().copied().unwrap_or(1).max(1);
                let bot_1 = nums.get(1).copied().unwrap_or(self.rows).max(1);
                let top_idx = (top_1 - 1).min(self.rows - 1);
                let bot_idx = (bot_1 - 1).min(self.rows - 1);
                if top_idx <= bot_idx {
                    self.scroll_region = Vt100ScrollRegion {
                        top_row: top_idx,
                        bottom_row: bot_idx,
                    };
                    self.cursor = Vt100CursorPosition { row: 0, col: 0 };
                }
            }
            'S' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.scroll_up_in_region(n);
            }
            'T' => {
                let n = nums.first().copied().unwrap_or(1).max(1);
                self.scroll_down_in_region(n);
            }
            's' => {
                self.saved_cursor = self.cursor;
            }
            'u' => {
                self.cursor = Vt100CursorPosition {
                    row: self.saved_cursor.row.min(self.rows - 1),
                    col: self.saved_cursor.col.min(self.cols - 1),
                };
            }
            'm' => {
                self.apply_sgr(&nums);
            }
            _ => {}
        }
    }

    fn apply_sgr(&mut self, nums: &[usize]) {
        if nums.is_empty() {
            self.style = ActiveSgrStyle::default();
            return;
        }
        let mut i = 0;
        while let Some(&code_or_op) = nums.get(i) {
            match code_or_op {
                0 => self.style = ActiveSgrStyle::default(),
                1 => self.style.style.bold = true,
                2 => self.style.style.dim = true,
                3 => self.style.style.italic = true,
                4 => self.style.format.underline = true,
                7 => self.style.format.reverse = true,
                22 => {
                    self.style.style.bold = false;
                    self.style.style.dim = false;
                }
                23 => self.style.style.italic = false,
                24 => self.style.format.underline = false,
                27 => self.style.format.reverse = false,
                39 => self.style.fg = None,
                49 => self.style.bg = None,
                code @ (30..=37 | 90..=97) => {
                    self.style.fg = Some(ansi_16_to_rgb(code));
                }
                code @ (40..=47 | 100..=107) => {
                    self.style.bg = Some(ansi_16_to_rgb(code - 10));
                }
                38 if nums.get(i + 1) == Some(&2) && i + 4 < nums.len() => {
                    let r = match u8::try_from(nums.get(i + 2).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let g = match u8::try_from(nums.get(i + 3).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let b = match u8::try_from(nums.get(i + 4).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    self.style.fg = Some(Vt100RgbColor::new(r, g, b));
                    i += 4;
                }
                48 if nums.get(i + 1) == Some(&2) && i + 4 < nums.len() => {
                    let r = match u8::try_from(nums.get(i + 2).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let g = match u8::try_from(nums.get(i + 3).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let b = match u8::try_from(nums.get(i + 4).copied().map_or(0, |v| v.min(255)))
                        .as_ref()
                    {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    self.style.bg = Some(Vt100RgbColor::new(r, g, b));
                    i += 4;
                }
                _ => {}
            }
            i += 1;
        }
    }

    fn snapshot_logical_lines(&mut self) {
        let mut captured = Vec::new();
        for row_cells in &self.cells {
            let last_non_space = row_cells
                .iter()
                .rposition(|c| c.ch != ' ')
                .map_or(0, |idx| idx + 1);
            if last_non_space > 0
                && let Some(prefix) = row_cells.get(..last_non_space)
            {
                captured.push(prefix.to_vec());
            }
        }
        if captured.is_empty() {
            self.logical_lines.clear();
        } else {
            self.logical_lines = captured;
        }
    }

    /// Resizes the terminal grid to `(new_cols, new_rows)` and reflows logical lines across the new width (`L135.A.1`).
    pub fn resize_with_reflow(&mut self, new_cols: usize, new_rows: usize) {
        let safe_cols = new_cols.max(1);
        let safe_rows = new_rows.max(1);
        let source_lines = self.logical_lines.clone();

        self.cols = safe_cols;
        self.rows = safe_rows;
        self.cells = vec![vec![Vt100Cell::default(); safe_cols]; safe_rows];
        self.scroll_region = Vt100ScrollRegion {
            top_row: 0,
            bottom_row: safe_rows - 1,
        };

        let mut target_row = 0usize;
        for line in &source_lines {
            if line.is_empty() {
                continue;
            }
            for chunk in line.chunks(safe_cols) {
                if target_row >= safe_rows {
                    self.scroll_up_in_region(1);
                    target_row = safe_rows - 1;
                }
                if let Some(dest_row) = self.cells.get_mut(target_row) {
                    for (col_idx, &cell) in chunk.iter().enumerate() {
                        if let Some(dest_cell) = dest_row.get_mut(col_idx) {
                            *dest_cell = cell;
                        }
                    }
                }
                target_row += 1;
            }
        }
        self.cursor = Vt100CursorPosition {
            row: target_row.saturating_sub(1).min(safe_rows - 1),
            col: 0,
        };
    }

    /// Returns the trimmed text of `row` (0-indexed).
    #[must_use]
    pub fn row_text(&self, row: usize) -> String {
        let Some(row_cells) = self.cells.get(row) else {
            return String::new();
        };
        let raw: String = row_cells.iter().map(|c| c.ch).collect();
        raw.trim_end().to_owned()
    }

    /// Returns all non-empty trimmed visible rows on the screen.
    #[must_use]
    pub fn visible_lines(&self) -> Vec<String> {
        (0..self.rows)
            .map(|r| self.row_text(r))
            .filter(|line| !line.is_empty())
            .collect()
    }

    /// Returns the full multi-line screen text (each row separated by `\n`, trailing spaces trimmed per row).
    #[must_use]
    pub fn full_text(&self) -> String {
        let mut out = String::new();
        for r in 0..self.rows {
            if r > 0 {
                out.push('\n');
            }
            out.push_str(&self.row_text(r));
        }
        out
    }

    /// Counts how many cells in the grid contain box-drawing or progressive-disclosure characters.
    #[must_use]
    pub fn count_box_drawing_cells(&self) -> usize {
        self.cells
            .iter()
            .flat_map(|row| row.iter())
            .filter(|cell| cell.box_drawing_kind().is_some())
            .count()
    }

    /// Returns `true` if the screen buffer contains at least one box-drawing border or disclosure glyph.
    #[must_use]
    pub fn contains_box_drawing_borders(&self) -> bool {
        self.count_box_drawing_cells() > 0
    }
}

const fn ansi_16_to_rgb(code: usize) -> Vt100RgbColor {
    match code {
        30 => Vt100RgbColor::new(0, 0, 0),
        31 => Vt100RgbColor::new(205, 49, 49),
        32 => Vt100RgbColor::new(13, 188, 121),
        33 => Vt100RgbColor::new(229, 229, 16),
        34 => Vt100RgbColor::new(36, 114, 200),
        35 => Vt100RgbColor::new(188, 63, 188),
        36 => Vt100RgbColor::new(17, 168, 205),
        37 => Vt100RgbColor::new(229, 229, 229),
        90 => Vt100RgbColor::new(102, 102, 102),
        91 => Vt100RgbColor::new(241, 76, 76),
        92 => Vt100RgbColor::new(35, 209, 139),
        93 => Vt100RgbColor::new(245, 245, 67),
        94 => Vt100RgbColor::new(59, 142, 234),
        95 => Vt100RgbColor::new(214, 112, 214),
        96 => Vt100RgbColor::new(41, 184, 219),
        _ => Vt100RgbColor::new(255, 255, 255),
    }
}
