//! The byte classes the pre-tokenizer distinguishes, and the scalar definition
//! of which byte belongs to which.

/// Vertical tab, `\x0b`.
const VERTICAL_TAB: u8 = 0x0B;

/// Form feed, `\x0c`.
const FORM_FEED: u8 = 0x0C;

/// Highest single-byte (ASCII) code point.
const ASCII_MAX: u8 = 0x7F;

/// Class of one input byte, at the resolution a cl100k-style pre-tokenizer needs.
///
/// Only ASCII is classified; every byte of a multi-byte UTF-8 sequence is
/// [`NonAscii`](Self::NonAscii) and left to the Unicode-aware slow path.
///
/// [`ByteClass::of`] is the single source of truth. Every vector backend is
/// checked against it for all 256 bytes at compile time or under differential test.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ByteClass {
    /// `A-Z` and `a-z`.
    Letter,
    /// `0-9`.
    Digit,
    /// ASCII whitespace that is not a line break: space, tab, vertical tab, form feed.
    Space,
    /// `\r` or `\n`.
    Newline,
    /// The apostrophe `'`, which opens English contractions (`'s`, `'ll`, ...).
    Quote,
    /// Every other ASCII byte, control bytes included.
    Symbol,
    /// Any byte `>= 0x80`: part of a multi-byte UTF-8 sequence.
    NonAscii,
}

impl ByteClass {
    /// Class of `byte`; the scalar reference every backend must reproduce.
    #[must_use]
    pub const fn of(byte: u8) -> Self {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' => Self::Letter,
            b'0'..=b'9' => Self::Digit,
            b' ' | b'\t' | VERTICAL_TAB | FORM_FEED => Self::Space,
            b'\r' | b'\n' => Self::Newline,
            b'\'' => Self::Quote,
            ..=ASCII_MAX => Self::Symbol,
            _ => Self::NonAscii,
        }
    }

    /// The discriminant, which is also the byte a vector backend writes for this class.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Reconstructs a [`ByteClass`] from its discriminant byte code.
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Letter,
            1 => Self::Digit,
            2 => Self::Space,
            3 => Self::Newline,
            4 => Self::Quote,
            6 => Self::NonAscii,
            _ => Self::Symbol,
        }
    }
}
