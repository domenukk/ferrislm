#![forbid(unsafe_code)]
//! Shared cross-platform `VT100` / xterm terminal emulator backed by the `vt100` crate.
//!
//! Runs identically across Linux, macOS, Windows, Android, iOS, and `wasm32` Web Workers,
//! providing full primary + alternate screen buffers (`vim`, `htop`, `less`, `nano`, `tmux`),
//! DEC private modes (`DECCKM`, `DECTCEM`, `?1049`, `?2004`, `?1000`/`?1002`/`?1003`/`?1006`),
//! `DECSTBM` scroll regions, `DECSCUSR` cursor styles, 16/256/24-bit `SGR` attributes, wide
//! Unicode cells, `OSC` 0/1/2 titles, `OSC` 7 working directory tracking, `OSC` 52 clipboard
//! events, and `DSR`/`DA` query replies.

mod input;

use core::num::NonZeroU16;

use base64::Engine as _;
pub use input::{
    Vt100InputEvent, Vt100Key, Vt100Modifiers, Vt100MouseAction, Vt100MouseButton,
    encode_vt100_key, encode_vt100_mouse, encode_vt100_paste,
};
use serde::{Deserialize, Serialize};
use vt100::{
    Callbacks, Color, CursorStyle, MouseProtocolEncoding, MouseProtocolMode, Parser, Screen,
};

/// Canonical discriminator tag on serialized [`Vt100FrameSnapshot`] payloads.
pub const FRAME_TYPE_VT100: &str = "vt100_frame";
/// Default scrollback line capacity retained for the primary screen buffer.
pub const DEFAULT_VT100_SCROLLBACK_ROWS: usize = 2_000;
/// Bitflag in [`Vt100Span::flags`] indicating `SGR 1` bold intensity.
pub const VT100_FLAG_BOLD: u8 = 1 << 0;
/// Bitflag in [`Vt100Span::flags`] indicating `SGR 2` dim/faint intensity.
pub const VT100_FLAG_DIM: u8 = 1 << 1;
/// Bitflag in [`Vt100Span::flags`] indicating `SGR 3` italic style.
pub const VT100_FLAG_ITALIC: u8 = 1 << 2;
/// Bitflag in [`Vt100Span::flags`] indicating `SGR 4` underline decoration.
pub const VT100_FLAG_UNDERLINE: u8 = 1 << 3;
/// Bitflag in [`Vt100Span::flags`] indicating `SGR 7` reverse/inverse video.
pub const VT100_FLAG_INVERSE: u8 = 1 << 4;

const MAX_WINDOW_TITLE_BYTES: usize = 256;
const MAX_OSC7_CWD_BYTES: usize = 4_096;
const MAX_OSC52_ENCODED_BYTES: usize = 65_536;
const MAX_PENDING_REPLY_BYTES: usize = 4_096;
const DSR_STATUS_OK_REPLY: &[u8] = b"\x1b[0n";
const DA1_XTERM_REPLY: &[u8] = b"\x1b[?62;22c";
const DA2_XTERM_REPLY: &[u8] = b"\x1b[>0;10;1c";
const OSC7_CODE: &[u8] = b"7";
const FILE_URI_PREFIX: &str = "file://";
const SPACE_STR: &str = " ";
const WIDE_CELL_COLS: u16 = 2;
const SINGLE_CELL_COLS: u16 = 1;
const MIN_DIM: u16 = 1;
const MAX_DIM: u16 = 500;

/// Serializable cell color mapped from [`vt100::Color`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Vt100Color {
    /// Default terminal theme foreground or background.
    #[default]
    Default,
    /// 8-bit xterm palette index (`0..=255`, covering standard 16, 6x6x6 cube, and grayscale).
    Idx {
        /// Palette index.
        i: u8,
    },
    /// 24-bit `TrueColor` RGB value.
    Rgb {
        /// Red channel.
        r: u8,
        /// Green channel.
        g: u8,
        /// Blue channel.
        b: u8,
    },
}

impl From<Color> for Vt100Color {
    fn from(value: Color) -> Self {
        match value {
            Color::Default => Self::Default,
            Color::Idx(i) => Self::Idx { i },
            Color::Rgb(r, g, b) => Self::Rgb { r, g, b },
        }
    }
}

/// Visual cursor geometry requested via `DECSCUSR` (`CSI Ps SP q`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vt100CursorShape {
    /// Filled rectangular cell cursor (default / Vim normal mode).
    #[default]
    Block,
    /// Horizontal bottom underline cursor (Vim replace mode).
    Underline,
    /// Vertical leading bar/beam cursor (Vim insert mode).
    Bar,
}

const fn map_cursor_style(style: CursorStyle) -> (Vt100CursorShape, bool) {
    match style {
        CursorStyle::Default | CursorStyle::SteadyBlock => (Vt100CursorShape::Block, false),
        CursorStyle::BlinkBlock => (Vt100CursorShape::Block, true),
        CursorStyle::BlinkUnderline => (Vt100CursorShape::Underline, true),
        CursorStyle::SteadyUnderline => (Vt100CursorShape::Underline, false),
        CursorStyle::BlinkVerticalBar => (Vt100CursorShape::Bar, true),
        CursorStyle::SteadyVerticalBar => (Vt100CursorShape::Bar, false),
    }
}

/// Active mouse tracking protocol exposed to UI frontends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vt100MouseMode {
    /// Mouse tracking disabled (wheel scrolls primary scrollback).
    #[default]
    None,
    /// `X10` button-press reporting (`?9` / `?1000` press-only).
    Press,
    /// `VT200` button press + release reporting (`?1000`).
    PressRelease,
    /// Button-event drag tracking (`?1002`).
    ButtonMotion,
    /// Any-motion pointer tracking (`?1003`).
    AnyMotion,
}

impl From<MouseProtocolMode> for Vt100MouseMode {
    fn from(value: MouseProtocolMode) -> Self {
        match value {
            MouseProtocolMode::None => Self::None,
            MouseProtocolMode::Press => Self::Press,
            MouseProtocolMode::PressRelease => Self::PressRelease,
            MouseProtocolMode::ButtonMotion => Self::ButtonMotion,
            MouseProtocolMode::AnyMotion => Self::AnyMotion,
        }
    }
}

/// Contiguous run of identically styled cells within a single `VT100` screen row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vt100Span {
    /// UTF-8 cell text for this contiguous run.
    pub text: String,
    /// Exact terminal column width covered by `text` (accounting for wide CJK/emoji cells).
    pub cols: u16,
    /// Foreground color.
    #[serde(default)]
    pub fg: Vt100Color,
    /// Background color.
    #[serde(default)]
    pub bg: Vt100Color,
    /// Packed `SGR` attribute bitmask (`VT100_FLAG_*`).
    #[serde(default)]
    pub flags: u8,
}

/// Complete, cell-accurate frame snapshot of a [`Vt100Emulator`] viewport.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vt100FrameSnapshot {
    /// Discriminator tag (`"vt100_frame"`) for FFI/WASM stream consumers.
    pub frame_type: String,
    /// Monotonic frame sequence number.
    pub seq: u64,
    /// Viewport width in character cells.
    pub cols: u16,
    /// Viewport height in character rows.
    pub rows: u16,
    /// 0-indexed cursor row (`0..rows`).
    pub cursor_row: u16,
    /// 0-indexed cursor column (`0..cols`).
    pub cursor_col: u16,
    /// Whether the cursor currently rests on a 2-column wide CJK/emoji cell.
    #[serde(default)]
    pub cursor_wide: bool,
    /// Whether the terminal cursor is visible (`DECTCEM` `?25h` and viewing live bottom).
    pub cursor_visible: bool,
    /// Visual cursor shape (`block`, `underline`, `bar`).
    pub cursor_shape: Vt100CursorShape,
    /// Whether cursor blinking was requested.
    pub cursor_blink: bool,
    /// `true` when the alternate screen buffer (`?1049h` / `vim` / `htop` / `less`) is active.
    pub alternate_screen: bool,
    /// `true` when `DECCKM` (`?1h`) application cursor keys mode is active.
    pub application_cursor: bool,
    /// `true` when application keypad mode is active.
    pub application_keypad: bool,
    /// `true` when DEC `?2004h` bracketed paste mode is active.
    pub bracketed_paste: bool,
    /// Active mouse reporting mode.
    pub mouse_mode: Vt100MouseMode,
    /// `true` when `SGR` `?1006h` extended mouse coordinate encoding is active.
    pub sgr_mouse: bool,
    /// Current window title set via `OSC 0` / `OSC 2`.
    pub title: String,
    /// Current working directory reported via `OSC 7` or live OS PTY inspection, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Cumulative audible + visual bell counter.
    pub bell_count: u64,
    /// Monotonic sequence incremented on every `OSC 52` clipboard write (allows repeated identical copies).
    #[serde(default)]
    pub clipboard_seq: u64,
    /// Latest `OSC 52` clipboard payload (drained once on live stream reads so subsequent frames carry `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipboard_osc52: Option<String>,
    /// Total scrollback lines available above the live primary viewport.
    pub scrollback_len: usize,
    /// Current scrollback viewport offset (`0` = pinned to live bottom).
    pub scrollback_offset: usize,
    /// Whether the underlying PTY process is still running.
    pub process_alive: bool,
    /// Process exit status once terminated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// Run-length-encoded styled spans for each visible row (`0..rows`).
    pub rows_data: Vec<Vec<Vt100Span>>,
}

impl Vt100FrameSnapshot {
    /// Renders the visible viewport rows as trailing-whitespace-trimmed plain text separated by `\n`.
    #[must_use]
    pub fn plain_text(&self) -> String {
        let mut lines = Vec::with_capacity(self.rows_data.len());
        for row in &self.rows_data {
            let mut line = String::new();
            for span in row {
                line.push_str(&span.text);
            }
            lines.push(line.trim_end().to_owned());
        }
        lines.join("\n")
    }
}

#[derive(Debug, Default)]
struct EmulatorCallbacks {
    title: String,
    icon_name: String,
    osc_cwd: Option<String>,
    bell_count: u64,
    clipboard_seq: u64,
    clipboard_osc52: Option<String>,
    pending_replies: Vec<u8>,
}

impl EmulatorCallbacks {
    fn push_reply(&mut self, bytes: &[u8]) {
        if self.pending_replies.len().saturating_add(bytes.len()) <= MAX_PENDING_REPLY_BYTES {
            self.pending_replies.extend_from_slice(bytes);
        }
    }
}

fn decode_percent_uri_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'%'
            && let (Some(&hi), Some(&lo)) = (bytes.get(i + 1), bytes.get(i + 2))
            && let (Some(hv), Some(lv)) = (hex_nibble(hi), hex_nibble(lo))
        {
            out.push((hv << 4) | lv);
            i += 3;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_osc7_file_uri(raw: &str) -> Option<String> {
    let rest = raw.trim().strip_prefix(FILE_URI_PREFIX)?;
    let slash_pos = rest.find('/')?;
    let path_part = rest.get(slash_pos..)?;
    let decoded = decode_percent_uri_path(path_part);
    if decoded.is_empty() || decoded.len() > MAX_OSC7_CWD_BYTES {
        return None;
    }
    Some(decoded)
}

impl Callbacks for EmulatorCallbacks {
    fn audible_bell(&mut self, _screen: &mut Screen) {
        self.bell_count = self.bell_count.saturating_add(1);
    }

    fn visual_bell(&mut self, _screen: &mut Screen) {
        self.bell_count = self.bell_count.saturating_add(1);
    }

    fn set_window_icon_name(&mut self, _screen: &mut Screen, icon_name: &[u8]) {
        let text = String::from_utf8_lossy(icon_name);
        self.icon_name = truncate_utf8(&text, MAX_WINDOW_TITLE_BYTES);
    }

    fn set_window_title(&mut self, _screen: &mut Screen, title: &[u8]) {
        let text = String::from_utf8_lossy(title);
        self.title = truncate_utf8(&text, MAX_WINDOW_TITLE_BYTES);
    }

    fn copy_to_clipboard(&mut self, _screen: &mut Screen, _ty: &[u8], data: &[u8]) {
        if data.len() > MAX_OSC52_ENCODED_BYTES {
            return;
        }
        match base64::engine::general_purpose::STANDARD.decode(data) {
            Ok(decoded) => {
                self.clipboard_seq = self.clipboard_seq.saturating_add(1);
                self.clipboard_osc52 = Some(String::from_utf8_lossy(&decoded).into_owned());
            }
            Err(err) => {
                tracing::debug!(error = %err, "ignoring malformed OSC 52 base64 payload");
            }
        }
    }

    fn unhandled_osc(&mut self, _screen: &mut Screen, params: &[&[u8]]) {
        if params.first().copied() == Some(OSC7_CODE)
            && let Some(uri_bytes) = params.get(1)
            && uri_bytes.len() <= MAX_OSC7_CWD_BYTES
        {
            let raw_uri = String::from_utf8_lossy(uri_bytes);
            if let Some(parsed_cwd) = parse_osc7_file_uri(&raw_uri) {
                self.osc_cwd = Some(parsed_cwd);
            }
        }
    }

    fn unhandled_csi(
        &mut self,
        screen: &mut Screen,
        i1: Option<u8>,
        i2: Option<u8>,
        params: &[&[u16]],
        c: char,
    ) {
        let first_param = params.first().and_then(|sub| sub.first()).copied();
        match (i1, i2, c, first_param) {
            // DSR 6 (`CSI 6 n`) — Report Cursor Position (1-indexed `CSI row ; col R`).
            (None, None, 'n', Some(6)) => {
                let (row, col) = screen.cursor_position();
                let reply = format!("\x1b[{};{}R", row.saturating_add(1), col.saturating_add(1));
                self.push_reply(reply.as_bytes());
            }
            // DSR 5 (`CSI 5 n`) — Device Status Report (`CSI 0 n` OK).
            (None, None, 'n', Some(5)) => self.push_reply(DSR_STATUS_OK_REPLY),
            // Primary Device Attributes (`CSI c` / `CSI 0 c`).
            (None, None, 'c', None | Some(0)) => self.push_reply(DA1_XTERM_REPLY),
            // Secondary Device Attributes (`CSI > c` / `CSI > 0 c`).
            (Some(b'>'), None, 'c', None | Some(0)) => self.push_reply(DA2_XTERM_REPLY),
            _ => {}
        }
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.get(..end).unwrap_or("").to_owned()
}

fn clamp_nonzero_dim(val: u16) -> NonZeroU16 {
    let clamped = val.clamp(MIN_DIM, MAX_DIM);
    match NonZeroU16::new(clamped) {
        Some(nz) => nz,
        None => NonZeroU16::MIN,
    }
}

fn pack_cell_flags(cell: &vt100::Cell) -> u8 {
    let mut flags = 0u8;
    if cell.bold() {
        flags |= VT100_FLAG_BOLD;
    }
    if cell.dim() {
        flags |= VT100_FLAG_DIM;
    }
    if cell.italic() {
        flags |= VT100_FLAG_ITALIC;
    }
    if cell.underline() {
        flags |= VT100_FLAG_UNDERLINE;
    }
    if cell.inverse() {
        flags |= VT100_FLAG_INVERSE;
    }
    flags
}

fn build_row_spans(screen: &Screen, row: u16, cols: u16) -> Vec<Vt100Span> {
    let mut spans: Vec<Vt100Span> = Vec::new();
    for col in 0..cols {
        let Some(cell) = screen.cell(row, col) else {
            break;
        };
        if cell.is_wide_continuation() {
            continue;
        }
        let fg = Vt100Color::from(cell.fgcolor());
        let bg = Vt100Color::from(cell.bgcolor());
        let flags = pack_cell_flags(cell);
        let glyph = if cell.has_contents() {
            cell.contents()
        } else {
            SPACE_STR
        };
        let width = if cell.is_wide() {
            WIDE_CELL_COLS
        } else {
            SINGLE_CELL_COLS
        };
        if let Some(last) = spans.last_mut()
            && last.fg == fg
            && last.bg == bg
            && last.flags == flags
        {
            last.text.push_str(glyph);
            last.cols = last.cols.saturating_add(width);
        } else {
            spans.push(Vt100Span {
                text: glyph.to_owned(),
                cols: width,
                fg,
                bg,
                flags,
            });
        }
    }
    // Trim trailing unstyled ASCII spaces so sparse/empty rows serialize compactly (`[]` instead of `N` spaces),
    // while preserving colored/inverse status bars (`bg != Default` or `flags != 0`) across the full width.
    if let Some(last) = spans.last_mut()
        && last.fg == Vt100Color::Default
        && last.bg == Vt100Color::Default
        && last.flags == 0
    {
        let trimmed_len = last.text.trim_end_matches(' ').len();
        if trimmed_len == 0 {
            spans.pop();
        } else if trimmed_len < last.text.len() {
            let removed_spaces = match u16::try_from(last.text.len() - trimmed_len).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            last.text.truncate(trimmed_len);
            last.cols = last.cols.saturating_sub(removed_spaces);
        }
    }
    spans
}

/// Stateful `VT100` / xterm emulator owning a `vt100::Parser`, scrollback ring, and query reply queue.
pub struct Vt100Emulator {
    parser: Parser<EmulatorCallbacks>,
    seq: u64,
    process_alive: bool,
    exit_code: Option<i32>,
}

impl std::fmt::Debug for Vt100Emulator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (rows, cols) = self.dimensions_rows_cols();
        f.debug_struct("Vt100Emulator")
            .field("cols", &cols)
            .field("rows", &rows)
            .field("seq", &self.seq)
            .field("alternate_screen", &self.is_alternate_screen())
            .field("process_alive", &self.process_alive)
            .field("exit_code", &self.exit_code)
            .finish_non_exhaustive()
    }
}

impl Vt100Emulator {
    /// Creates a new [`Vt100Emulator`] with viewport `(cols, rows)` and [`DEFAULT_VT100_SCROLLBACK_ROWS`].
    #[must_use]
    pub fn new(cols: u16, rows: u16) -> Self {
        Self::with_scrollback(cols, rows, DEFAULT_VT100_SCROLLBACK_ROWS)
    }

    /// Creates a new [`Vt100Emulator`] with explicit viewport `(cols, rows)` and `scrollback_rows`.
    #[must_use]
    pub fn with_scrollback(cols: u16, rows: u16, scrollback_rows: usize) -> Self {
        let parser = Parser::new_with_callbacks(
            clamp_nonzero_dim(rows),
            clamp_nonzero_dim(cols),
            scrollback_rows,
            EmulatorCallbacks::default(),
        );
        Self {
            parser,
            seq: 1,
            process_alive: true,
            exit_code: None,
        }
    }

    const fn bump_seq(&mut self) {
        self.seq = self.seq.saturating_add(1);
    }

    /// Returns the current monotonic frame sequence number.
    #[must_use]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    /// Returns `(rows, cols)` of the active screen grid.
    #[must_use]
    pub fn dimensions_rows_cols(&self) -> (u16, u16) {
        let (r, c) = self.parser.screen().size();
        (r.get(), c.get())
    }

    /// Returns `(cols, rows)` of the active screen grid.
    #[must_use]
    pub fn dimensions(&self) -> (u16, u16) {
        let (r, c) = self.dimensions_rows_cols();
        (c, r)
    }

    /// Returns `true` when the alternate screen buffer (`smcup` / `?1049h`) is currently active.
    #[must_use]
    pub fn is_alternate_screen(&self) -> bool {
        self.parser.screen().alternate_screen()
    }

    /// Returns the latest working directory reported via `OSC 7`, if any.
    #[must_use]
    pub fn osc_cwd(&self) -> Option<&str> {
        self.parser.callbacks().osc_cwd.as_deref()
    }

    /// Feeds raw PTY output bytes through the `vt100` parser and returns any terminal reply bytes
    /// (such as `DSR` cursor reports or `DA1` responses) that should be written back to the PTY master.
    #[must_use]
    pub fn process(&mut self, bytes: &[u8]) -> Vec<u8> {
        if !bytes.is_empty() {
            self.parser.process(bytes);
            self.bump_seq();
        }
        std::mem::take(&mut self.parser.callbacks_mut().pending_replies)
    }

    /// Resizes the terminal grid to `(cols, rows)`.
    pub fn resize(&mut self, cols: u16, rows: u16) {
        let next_r = clamp_nonzero_dim(rows);
        let next_c = clamp_nonzero_dim(cols);
        if self.parser.screen().size() != (next_r, next_c) {
            self.parser.set_size(next_r, next_c);
            self.bump_seq();
        }
    }

    /// Adjusts primary-screen scrollback offset by `delta` lines (positive scrolls up into older history).
    pub fn scroll_by(&mut self, delta: i32) {
        if self.is_alternate_screen() {
            return;
        }
        let current = self.parser.screen().scrollback();
        let max_len = self.parser.screen().scrollback_len();
        let step = match usize::try_from(delta.unsigned_abs()) {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!(error = %err, "scroll delta exceeded usize; clamping to max_len");
                max_len
            }
        };
        let next = if delta >= 0 {
            current.saturating_add(step).min(max_len)
        } else {
            current.saturating_sub(step)
        };
        if next != current {
            self.parser.screen_mut().set_scrollback(next);
            self.bump_seq();
        }
    }

    /// Snaps the primary-screen scrollback offset back to `0` (live bottom).
    pub fn snap_to_bottom(&mut self) {
        if self.parser.screen().scrollback() != 0 {
            self.parser.screen_mut().set_scrollback(0);
            self.bump_seq();
        }
    }

    /// Marks the attached PTY child process as exited with `exit_code`.
    pub fn mark_exited(&mut self, exit_code: i32) {
        if self.process_alive || self.exit_code != Some(exit_code) {
            self.process_alive = false;
            self.exit_code = Some(exit_code);
            self.bump_seq();
        }
    }

    /// Encodes a [`Vt100InputEvent`] into raw PTY bytes (or mutates scrollback locally for `Scroll`
    /// and wheel events when mouse tracking is off).
    #[must_use]
    pub fn encode_input(&mut self, event: &Vt100InputEvent) -> Vec<u8> {
        match event {
            Vt100InputEvent::Raw { data } => {
                self.snap_to_bottom();
                data.as_bytes().to_vec()
            }
            Vt100InputEvent::Key { key, modifiers } => {
                self.snap_to_bottom();
                let app_cursor = self.parser.screen().application_cursor();
                encode_vt100_key(key, *modifiers, app_cursor)
            }
            Vt100InputEvent::Paste { text } => {
                self.snap_to_bottom();
                let bp = self.parser.screen().bracketed_paste();
                encode_vt100_paste(text, bp)
            }
            Vt100InputEvent::Mouse {
                action,
                button,
                col,
                row,
                modifiers,
            } => {
                let screen = self.parser.screen();
                let mode = screen.mouse_protocol_mode();
                let enc = screen.mouse_protocol_encoding();
                if mode == MouseProtocolMode::None {
                    match action {
                        Vt100MouseAction::WheelUp => self.scroll_by(3),
                        Vt100MouseAction::WheelDown => self.scroll_by(-3),
                        Vt100MouseAction::Press
                        | Vt100MouseAction::Release
                        | Vt100MouseAction::Drag
                        | Vt100MouseAction::Move => {}
                    }
                    return Vec::new();
                }
                encode_vt100_mouse(mode, enc, *action, *button, *col, *row, *modifiers)
            }
            Vt100InputEvent::Scroll { delta } => {
                self.scroll_by(*delta);
                Vec::new()
            }
            Vt100InputEvent::SetShare { .. } => Vec::new(),
        }
    }

    fn build_snapshot_inner(&self, clipboard_osc52: Option<String>) -> Vt100FrameSnapshot {
        let screen = self.parser.screen();
        let cb = self.parser.callbacks();
        let (rows_nz, cols_nz) = screen.size();
        let rows = rows_nz.get();
        let cols = cols_nz.get();
        let (cursor_row, cursor_col) = screen.cursor_position();
        let cursor_wide = screen
            .cell(cursor_row, cursor_col)
            .is_some_and(vt100::Cell::is_wide);
        let scrollback_offset = screen.scrollback();
        let cursor_visible = !screen.hide_cursor() && scrollback_offset == 0;
        let (cursor_shape, cursor_blink) = map_cursor_style(screen.cursor_style());
        let title = if cb.title.is_empty() {
            cb.icon_name.clone()
        } else {
            cb.title.clone()
        };
        let mut rows_data = Vec::with_capacity(usize::from(rows));
        for row in 0..rows {
            rows_data.push(build_row_spans(screen, row, cols));
        }
        Vt100FrameSnapshot {
            frame_type: FRAME_TYPE_VT100.to_owned(),
            seq: self.seq,
            cols,
            rows,
            cursor_row,
            cursor_col,
            cursor_wide,
            cursor_visible,
            cursor_shape,
            cursor_blink,
            alternate_screen: screen.alternate_screen(),
            application_cursor: screen.application_cursor(),
            application_keypad: screen.application_keypad(),
            bracketed_paste: screen.bracketed_paste(),
            mouse_mode: Vt100MouseMode::from(screen.mouse_protocol_mode()),
            sgr_mouse: screen.mouse_protocol_encoding() == MouseProtocolEncoding::Sgr,
            title,
            cwd: cb.osc_cwd.clone(),
            bell_count: cb.bell_count,
            clipboard_seq: cb.clipboard_seq,
            clipboard_osc52,
            scrollback_len: screen.scrollback_len(),
            scrollback_offset,
            process_alive: self.process_alive,
            exit_code: self.exit_code,
            rows_data,
        }
    }

    /// Captures a non-destructive [`Vt100FrameSnapshot`] of the current visible viewport and modes.
    #[must_use]
    pub fn snapshot(&self) -> Vt100FrameSnapshot {
        self.build_snapshot_inner(self.parser.callbacks().clipboard_osc52.clone())
    }

    /// Captures a [`Vt100FrameSnapshot`] while draining any pending `clipboard_osc52` payload so
    /// streaming consumers receive each `OSC 52` clipboard write once instead of on every frame.
    #[must_use]
    pub fn take_snapshot(&mut self) -> Vt100FrameSnapshot {
        let osc52 = self.parser.callbacks_mut().clipboard_osc52.take();
        self.build_snapshot_inner(osc52)
    }
}
