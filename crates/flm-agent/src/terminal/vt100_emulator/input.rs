#![forbid(unsafe_code)]
//! Shared Rust `VT100` / xterm keyboard, bracketed-paste, and mouse input encoder.
//!
//! Encodes structured key, paste, and pointer events into canonical escape sequences
//! honoring live DEC private modes (`DECCKM` application cursor, bracketed paste `?2004`,
//! `SGR` `?1006` / `X10` mouse reporting).

use serde::{Deserialize, Serialize};
use vt100::{MouseProtocolEncoding, MouseProtocolMode};

const ESC: u8 = 0x1b;
const CR: u8 = b'\r';
const TAB: u8 = b'\t';
const DEL: u8 = 0x7f;
const NUL: u8 = 0x00;
const BRACKETED_PASTE_START: &[u8] = b"\x1b[200~";
const BRACKETED_PASTE_END: &[u8] = b"\x1b[201~";
const BRACKETED_PASTE_END_STR: &str = "\x1b[201~";
const ESC_CHAR: char = '\x1b';

const MOD_BASE: u8 = 1;
const MOD_SHIFT_BIT: u8 = 1;
const MOD_ALT_BIT: u8 = 2;
const MOD_CTRL_BIT: u8 = 4;

const X10_COORD_OFFSET: u16 = 32;
const X10_MAX_ENCODED: u16 = 255;
const MOUSE_SHIFT_FLAG: u8 = 4;
const MOUSE_ALT_FLAG: u8 = 8;
const MOUSE_CTRL_FLAG: u8 = 16;
const MOUSE_MOTION_FLAG: u8 = 32;
const MOUSE_WHEEL_UP_CODE: u8 = 64;
const MOUSE_WHEEL_DOWN_CODE: u8 = 65;
const MOUSE_RELEASE_CODE: u8 = 3;

/// Logical keyboard key sent to a [`super::Vt100Emulator`] session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Vt100Key {
    /// Up arrow (`CUU` / `SS3 A`).
    Up,
    /// Down arrow (`CUD` / `SS3 B`).
    Down,
    /// Right arrow (`CUF` / `SS3 C`).
    Right,
    /// Left arrow (`CUB` / `SS3 D`).
    Left,
    /// Home key.
    Home,
    /// End key.
    End,
    /// Page Up key (`CSI 5 ~`).
    PageUp,
    /// Page Down key (`CSI 6 ~`).
    PageDown,
    /// Insert key (`CSI 2 ~`).
    Insert,
    /// Forward Delete key (`CSI 3 ~`).
    Delete,
    /// Backspace key (`0x7f`).
    Backspace,
    /// Tab key (`\t`, or `CSI Z` with Shift).
    Tab,
    /// Reverse Tab (`CSI Z`).
    BackTab,
    /// Enter / Return (`\r`).
    Enter,
    /// Escape (`0x1b`).
    Escape,
    /// Function key `F1`..=`F12`.
    Function(u8),
    /// Printable character or grapheme cluster.
    Char(String),
}

/// Active keyboard modifier state accompanying a [`Vt100Key`] or [`Vt100MouseAction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Vt100Modifiers {
    /// Shift key held.
    #[serde(default)]
    pub shift: bool,
    /// Alt / Option (Meta) key held.
    #[serde(default)]
    pub alt: bool,
    /// Control key held.
    #[serde(default)]
    pub ctrl: bool,
}

impl Vt100Modifiers {
    const fn xterm_param(self) -> u8 {
        let mut p = MOD_BASE;
        if self.shift {
            p += MOD_SHIFT_BIT;
        }
        if self.alt {
            p += MOD_ALT_BIT;
        }
        if self.ctrl {
            p += MOD_CTRL_BIT;
        }
        p
    }

    const fn any(self) -> bool {
        self.shift || self.alt || self.ctrl
    }

    const fn mouse_bits(self) -> u8 {
        let mut b = 0u8;
        if self.shift {
            b |= MOUSE_SHIFT_FLAG;
        }
        if self.alt {
            b |= MOUSE_ALT_FLAG;
        }
        if self.ctrl {
            b |= MOUSE_CTRL_FLAG;
        }
        b
    }
}

/// Pointer button identifier for `VT100` mouse reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vt100MouseButton {
    /// Primary (left) mouse button (`0`).
    #[default]
    Left,
    /// Middle mouse button (`1`).
    Middle,
    /// Secondary (right) mouse button (`2`).
    Right,
    /// No button held (motion / X10 release).
    None,
}

impl Vt100MouseButton {
    const fn base_code(self) -> u8 {
        match self {
            Self::Left => 0,
            Self::Middle => 1,
            Self::Right => 2,
            Self::None => MOUSE_RELEASE_CODE,
        }
    }
}

/// Pointer interaction kind for `VT100` mouse reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vt100MouseAction {
    /// Mouse button pressed at `(col, row)`.
    Press,
    /// Mouse button released at `(col, row)`.
    Release,
    /// Pointer dragged while holding a button.
    Drag,
    /// Pointer moved without holding a button (`AnyMotion` `?1003`).
    Move,
    /// Scroll wheel up.
    WheelUp,
    /// Scroll wheel down.
    WheelDown,
}

/// Structured user input event dispatched to a `VT100` session over Rust or FFI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Vt100InputEvent {
    /// Verbatim UTF-8 text or raw control bytes written directly to the PTY.
    Raw {
        /// Raw input string.
        data: String,
    },
    /// Structured keyboard press encoded according to current DEC private modes.
    Key {
        /// Logical key.
        key: Vt100Key,
        /// Active modifiers.
        #[serde(default)]
        modifiers: Vt100Modifiers,
    },
    /// Clipboard paste encoded with DEC `?2004` bracketed-paste framing when enabled.
    Paste {
        /// Clipboard text to paste.
        text: String,
    },
    /// Pointer event at 0-indexed cell coordinates `(col, row)`.
    Mouse {
        /// Pointer action kind.
        action: Vt100MouseAction,
        /// Button involved in the action.
        #[serde(default)]
        button: Vt100MouseButton,
        /// 0-indexed column (`0..cols`).
        col: u16,
        /// 0-indexed row (`0..rows`).
        row: u16,
        /// Active keyboard modifiers.
        #[serde(default)]
        modifiers: Vt100Modifiers,
    },
    /// Scroll the primary-screen scrollback buffer by `delta` lines (positive = older history, negative = toward live bottom).
    Scroll {
        /// Signed row delta.
        delta: i32,
    },
    /// Updates the `share_with_agent` privacy gate on the host session without writing to the PTY.
    SetShare {
        /// Whether the AI agent is allowed to read or send input to this session.
        shared: bool,
    },
}

fn encode_cursor_letter(letter: u8, mods: Vt100Modifiers, app_cursor: bool) -> Vec<u8> {
    if mods.any() {
        format!("\x1b[1;{}{}", mods.xterm_param(), char::from(letter)).into_bytes()
    } else if app_cursor {
        vec![ESC, b'O', letter]
    } else {
        vec![ESC, b'[', letter]
    }
}

fn encode_tilde_key(code: u8, mods: Vt100Modifiers) -> Vec<u8> {
    if mods.any() {
        format!("\x1b[{code};{}~", mods.xterm_param()).into_bytes()
    } else {
        format!("\x1b[{code}~").into_bytes()
    }
}

fn encode_function_key(num: u8, mods: Vt100Modifiers) -> Vec<u8> {
    match num {
        1..=4 => {
            let suffix = b'P' + (num - 1);
            if mods.any() {
                format!("\x1b[1;{}{}", mods.xterm_param(), char::from(suffix)).into_bytes()
            } else {
                vec![ESC, b'O', suffix]
            }
        }
        5 => encode_tilde_key(15, mods),
        6 => encode_tilde_key(17, mods),
        7 => encode_tilde_key(18, mods),
        8 => encode_tilde_key(19, mods),
        9 => encode_tilde_key(20, mods),
        10 => encode_tilde_key(21, mods),
        11 => encode_tilde_key(23, mods),
        12 => encode_tilde_key(24, mods),
        _ => Vec::new(),
    }
}

fn encode_ctrl_char(ch: char) -> Option<u8> {
    let lower = ch.to_ascii_lowercase();
    match lower {
        'a'..='z' => {
            let Ok(ascii) = u8::try_from(u32::from(lower)) else {
                return None;
            };
            Some(ascii - b'a' + 1)
        }
        '@' | ' ' | '2' => Some(NUL),
        '[' | '3' => Some(ESC),
        '\\' | '4' => Some(0x1c),
        ']' | '5' => Some(0x1d),
        '^' | '6' => Some(0x1e),
        '_' | '/' | '7' => Some(0x1f),
        '?' | '8' => Some(DEL),
        _ => None,
    }
}

/// Encodes a [`Vt100Key`] + [`Vt100Modifiers`] into canonical xterm PTY input bytes.
#[must_use]
pub fn encode_vt100_key(key: &Vt100Key, mods: Vt100Modifiers, app_cursor: bool) -> Vec<u8> {
    match key {
        Vt100Key::Up => encode_cursor_letter(b'A', mods, app_cursor),
        Vt100Key::Down => encode_cursor_letter(b'B', mods, app_cursor),
        Vt100Key::Right => encode_cursor_letter(b'C', mods, app_cursor),
        Vt100Key::Left => encode_cursor_letter(b'D', mods, app_cursor),
        Vt100Key::Home => encode_cursor_letter(b'H', mods, app_cursor),
        Vt100Key::End => encode_cursor_letter(b'F', mods, app_cursor),
        Vt100Key::Insert => encode_tilde_key(2, mods),
        Vt100Key::Delete => encode_tilde_key(3, mods),
        Vt100Key::PageUp => encode_tilde_key(5, mods),
        Vt100Key::PageDown => encode_tilde_key(6, mods),
        Vt100Key::Backspace => {
            let base = if mods.ctrl { 0x08 } else { DEL };
            if mods.alt {
                vec![ESC, base]
            } else {
                vec![base]
            }
        }
        Vt100Key::Tab => {
            if mods.shift {
                b"\x1b[Z".to_vec()
            } else if mods.alt {
                vec![ESC, TAB]
            } else {
                vec![TAB]
            }
        }
        Vt100Key::BackTab => b"\x1b[Z".to_vec(),
        Vt100Key::Enter => {
            if mods.alt {
                vec![ESC, CR]
            } else {
                vec![CR]
            }
        }
        Vt100Key::Escape => vec![ESC],
        Vt100Key::Function(n) => encode_function_key(*n, mods),
        Vt100Key::Char(text) => {
            let mut out = Vec::new();
            if mods.ctrl
                && let Some(first) = text.chars().next()
                && text.chars().count() == 1
                && let Some(ctrl_byte) = encode_ctrl_char(first)
            {
                if mods.alt {
                    out.push(ESC);
                }
                out.push(ctrl_byte);
                return out;
            }
            if mods.alt && !text.is_empty() {
                out.push(ESC);
            }
            out.extend_from_slice(text.as_bytes());
            out
        }
    }
}

/// Encodes pasted text, wrapping in `\x1b[200~...\x1b[201~` when bracketed paste (`?2004`) is active
/// and scrubbing embedded paste-termination escapes to block bracketed-paste breakout injection.
#[must_use]
pub fn encode_vt100_paste(text: &str, bracketed_paste: bool) -> Vec<u8> {
    let normalized = text.replace("\r\n", "\r").replace('\n', "\r");
    if !bracketed_paste {
        return normalized.into_bytes();
    }
    let sanitized: String = normalized
        .replace(BRACKETED_PASTE_END_STR, "")
        .chars()
        .filter(|&c| c != ESC_CHAR)
        .collect();
    let mut out = Vec::with_capacity(
        BRACKETED_PASTE_START.len() + sanitized.len() + BRACKETED_PASTE_END.len(),
    );
    out.extend_from_slice(BRACKETED_PASTE_START);
    out.extend_from_slice(sanitized.as_bytes());
    out.extend_from_slice(BRACKETED_PASTE_END);
    out
}

/// Encodes a pointer event according to the active `vt100` [`MouseProtocolMode`] and [`MouseProtocolEncoding`].
///
/// Returns an empty `Vec` if the current mode does not report the given action.
#[must_use]
pub fn encode_vt100_mouse(
    protocol_mode: MouseProtocolMode,
    encoding: MouseProtocolEncoding,
    action: Vt100MouseAction,
    button: Vt100MouseButton,
    col_zero_based: u16,
    row_zero_based: u16,
    modifiers: Vt100Modifiers,
) -> Vec<u8> {
    if protocol_mode == MouseProtocolMode::None {
        return Vec::new();
    }
    let (cb, is_release) = match action {
        Vt100MouseAction::Press => (button.base_code() | modifiers.mouse_bits(), false),
        Vt100MouseAction::Release => {
            if protocol_mode == MouseProtocolMode::Press {
                return Vec::new();
            }
            (button.base_code() | modifiers.mouse_bits(), true)
        }
        Vt100MouseAction::Drag => {
            if !matches!(
                protocol_mode,
                MouseProtocolMode::ButtonMotion | MouseProtocolMode::AnyMotion
            ) {
                return Vec::new();
            }
            (
                button.base_code() | MOUSE_MOTION_FLAG | modifiers.mouse_bits(),
                false,
            )
        }
        Vt100MouseAction::Move => {
            if protocol_mode != MouseProtocolMode::AnyMotion {
                return Vec::new();
            }
            (
                MOUSE_RELEASE_CODE | MOUSE_MOTION_FLAG | modifiers.mouse_bits(),
                false,
            )
        }
        Vt100MouseAction::WheelUp => (MOUSE_WHEEL_UP_CODE | modifiers.mouse_bits(), false),
        Vt100MouseAction::WheelDown => (MOUSE_WHEEL_DOWN_CODE | modifiers.mouse_bits(), false),
    };

    let cx = col_zero_based.saturating_add(1);
    let cy = row_zero_based.saturating_add(1);

    if encoding == MouseProtocolEncoding::Sgr {
        let terminator = if is_release { 'm' } else { 'M' };
        return format!("\x1b[<{cb};{cx};{cy}{terminator}").into_bytes();
    }

    let wire_cb = if is_release {
        MOUSE_RELEASE_CODE | modifiers.mouse_bits()
    } else {
        cb
    };
    let enc_b = u16::from(wire_cb)
        .saturating_add(X10_COORD_OFFSET)
        .min(X10_MAX_ENCODED);
    let enc_x = cx.saturating_add(X10_COORD_OFFSET).min(X10_MAX_ENCODED);
    let enc_y = cy.saturating_add(X10_COORD_OFFSET).min(X10_MAX_ENCODED);
    let [b_u8, _] = enc_b.to_le_bytes();
    let [x_u8, _] = enc_x.to_le_bytes();
    let [y_u8, _] = enc_y.to_le_bytes();
    vec![ESC, b'[', b'M', b_u8, x_u8, y_u8]
}
