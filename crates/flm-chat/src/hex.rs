//! Lower-case hexadecimal rendering of digest bytes.
//!
//! Content addressing in this crate (workspace checkpoints, review-comment anchors) renders
//! SHA-256 digests as lower-case hex. This module is the single implementation of that encoding
//! so the hashing paths cannot drift apart (AGENTS.md §0.23).

/// Number of hexadecimal characters emitted for each input byte.
const HEX_CHARS_PER_BYTE: usize = 2;

/// Bit offset of the high nibble inside a byte.
const HIGH_NIBBLE_SHIFT: u32 = 4;

/// Mask selecting the low nibble of a byte.
const LOW_NIBBLE_MASK: u8 = 0x0f;

/// First nibble value rendered with an alphabetic character rather than a digit.
const FIRST_ALPHABETIC_NIBBLE: u8 = 10;

/// ASCII code of the first decimal hexadecimal character.
const ASCII_DIGIT_ZERO: u8 = b'0';

/// ASCII code of the first alphabetic (lower-case) hexadecimal character.
const ASCII_LOWER_A: u8 = b'a';

/// Renders a single nibble as its lower-case hexadecimal character.
///
/// Only the low four bits of `nibble` are meaningful; callers mask or shift beforehand, which
/// makes this mapping total and infallible.
fn nibble_to_char(nibble: u8) -> char {
    let ascii = if nibble < FIRST_ALPHABETIC_NIBBLE {
        ASCII_DIGIT_ZERO + nibble
    } else {
        ASCII_LOWER_A + (nibble - FIRST_ALPHABETIC_NIBBLE)
    };
    char::from(ascii)
}

/// Encodes `bytes` as a lower-case hexadecimal string.
#[must_use]
pub fn encode_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * HEX_CHARS_PER_BYTE);
    for &byte in bytes {
        out.push(nibble_to_char(byte >> HIGH_NIBBLE_SHIFT));
        out.push(nibble_to_char(byte & LOW_NIBBLE_MASK));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::encode_lower;

    #[test]
    fn encodes_every_nibble_pair_in_lower_case() {
        assert_eq!(encode_lower(&[0x00, 0x0f, 0xf0, 0xff]), "000ff0ff");
        assert_eq!(encode_lower(&[0x9a, 0xbc, 0xde]), "9abcde");
        assert_eq!(encode_lower(&[]), "");
    }

    #[test]
    fn matches_the_format_macro_for_all_byte_values() {
        for value in u8::MIN..=u8::MAX {
            assert_eq!(encode_lower(&[value]), format!("{value:02x}"));
        }
    }
}
