//! Nibble-LUT decomposition of [`ByteClass`] for 16-entry shuffle lookups
//! (`vpshufb`, and later `tbl`/`swizzle`).
//!
//! A 16-entry shuffle cannot index by a whole byte, so the class of byte
//! `b = high:low` is recovered from two lookups combined with AND:
//!
//! ```text
//! rect = LOW_NIBBLE_LUT[low] & HIGH_NIBBLE_LUT[high]
//! ```
//!
//! Each bit of those tables stands for one *rectangle*: a product set
//! `{high nibbles} x {low nibbles}` on which the class is constant. The bit for
//! rectangle `i` is set in `LOW_NIBBLE_LUT[low]` iff `low` is in its low set, and
//! in `HIGH_NIBBLE_LUT[high]` iff `high` is in its high set, so the AND keeps
//! exactly the rectangles containing the byte. The rectangles are pairwise
//! disjoint, hence `rect` is one-hot - or zero, which is precisely how
//! [`ByteClass::Symbol`] is defined ("every other ASCII byte").
//!
//! Two more nibble lookups turn the one-hot `rect` into the class code:
//! `LOW_MAP` indexed by the low nibble of `rect` covers rectangles `0..4`,
//! `HIGH_MAP` indexed by its high nibble covers rectangles `4..8`. At most one of
//! the two is non-zero, so they combine with OR.
//!
//! The rectangles are listed by hand. An anonymous `const` at the end of this
//! module replays these exact steps for all 256 bytes at compile time and compares
//! against [`ByteClass::of`], so the tables cannot drift from the scalar definition.

use super::ByteClass;
use crate::layout::{NIBBLE_BITS, NIBBLE_MASK};

/// Number of rectangles; one bit each, so at most eight.
const RECTANGLE_COUNT: usize = 8;

/// Rectangles served by [`LOW_MAP`]; the rest are served by [`HIGH_MAP`].
const RECTANGLES_PER_MAP: u32 = 4;

/// Map entry for a nibble that is not a one-hot rectangle bit: contributes
/// nothing to the OR, the other map (or the zero case) supplies the code.
const NO_RECTANGLE: u8 = 0;

/// Length of a shuffle table: the 16 nibble entries replicated across both 128-bit halves of a 256-bit register.
const LANE_TABLE_LEN: usize = 32;

/// A set of nibble values, one bit per value.
#[derive(Clone, Copy)]
struct NibbleSet(u16);

impl NibbleSet {
    /// Every nibble in `first..=last`.
    const fn range(first: u8, last: u8) -> Self {
        let mut bits = 0u16;
        let mut nibble = first;
        while nibble <= last {
            bits |= 1u16 << nibble;
            nibble += 1;
        }
        Self(bits)
    }

    /// Exactly the listed nibbles.
    const fn of(mut nibbles: &[u8]) -> Self {
        let mut bits = 0u16;
        while let Some((&nibble, rest)) = nibbles.split_first() {
            bits |= 1u16 << nibble;
            nibbles = rest;
        }
        Self(bits)
    }

    /// Whether `nibble` (only its low four bits are considered) is a member.
    const fn contains(self, nibble: u8) -> bool {
        (self.0 >> (nibble & NIBBLE_MASK)) & 1 == 1
    }
}

/// A product set of high and low nibbles on which the class is constant.
#[derive(Clone, Copy)]
struct Rectangle {
    /// Class of every byte in the rectangle.
    class: ByteClass,
    /// High nibbles covered.
    high: NibbleSet,
    /// Low nibbles covered.
    low: NibbleSet,
}

/// The rectangle decomposition of the ASCII plane; rectangle `i` owns bit `i`.
///
/// Letters need two rectangles because `A-O`/`a-o` occupy low nibbles `1..=F`
/// of rows `4`/`6` while `P-Z`/`p-z` occupy low nibbles `0..=A` of rows `5`/`7`.
const RECTANGLES: [Rectangle; RECTANGLE_COUNT] = [
    Rectangle {
        class: ByteClass::Letter,
        high: NibbleSet::of(&[0x4, 0x6]),
        low: NibbleSet::range(0x1, 0xF),
    },
    Rectangle {
        class: ByteClass::Letter,
        high: NibbleSet::of(&[0x5, 0x7]),
        low: NibbleSet::range(0x0, 0xA),
    },
    Rectangle {
        class: ByteClass::Digit,
        high: NibbleSet::of(&[0x3]),
        low: NibbleSet::range(0x0, 0x9),
    },
    // Tab, vertical tab, form feed.
    Rectangle {
        class: ByteClass::Space,
        high: NibbleSet::of(&[0x0]),
        low: NibbleSet::of(&[0x9, 0xB, 0xC]),
    },
    // The space character itself.
    Rectangle {
        class: ByteClass::Space,
        high: NibbleSet::of(&[0x2]),
        low: NibbleSet::of(&[0x0]),
    },
    // Line feed, carriage return.
    Rectangle {
        class: ByteClass::Newline,
        high: NibbleSet::of(&[0x0]),
        low: NibbleSet::of(&[0xA, 0xD]),
    },
    Rectangle {
        class: ByteClass::Quote,
        high: NibbleSet::of(&[0x2]),
        low: NibbleSet::of(&[0x7]),
    },
    Rectangle {
        class: ByteClass::NonAscii,
        high: NibbleSet::range(0x8, 0xF),
        low: NibbleSet::range(0x0, 0xF),
    },
];

/// Bits of every rectangle whose set selected by `axis` contains `nibble`.
const fn rectangle_bits(nibble: u8, axis: Axis) -> u8 {
    let mut bits = 0u8;
    let mut index = 0u32;
    let mut rest = RECTANGLES.as_slice();
    while let Some((rectangle, tail)) = rest.split_first() {
        let set = match axis {
            Axis::Low => rectangle.low,
            Axis::High => rectangle.high,
        };
        if set.contains(nibble) {
            bits |= 1u8 << index;
        }
        index += 1;
        rest = tail;
    }
    bits
}

/// Which side of a rectangle a nibble is tested against.
#[derive(Clone, Copy)]
enum Axis {
    /// The low nibble of the byte.
    Low,
    /// The high nibble of the byte.
    High,
}

/// Class of rectangle `index`, if there is one.
const fn rectangle_class(index: u32) -> Option<ByteClass> {
    let mut position = 0u32;
    let mut rest = RECTANGLES.as_slice();
    while let Some((rectangle, tail)) = rest.split_first() {
        if position == index {
            return Some(rectangle.class);
        }
        position += 1;
        rest = tail;
    }
    None
}

/// Code for a one-hot nibble of `rect`, whose bit `0` is rectangle `first_rectangle`.
const fn map_entry(one_hot: u8, first_rectangle: u32) -> u8 {
    if one_hot.count_ones() != 1 {
        return NO_RECTANGLE;
    }
    match rectangle_class(first_rectangle + one_hot.trailing_zeros()) {
        Some(class) => class.code(),
        None => NO_RECTANGLE,
    }
}

/// Entry of [`LOW_NIBBLE_LUT`] for `nibble`.
const fn low_nibble_entry(nibble: u8) -> u8 {
    rectangle_bits(nibble, Axis::Low)
}

/// Entry of [`HIGH_NIBBLE_LUT`] for `nibble`.
const fn high_nibble_entry(nibble: u8) -> u8 {
    rectangle_bits(nibble, Axis::High)
}

/// Entry of [`LOW_MAP`] for the low nibble of a one-hot rectangle mask.
const fn low_map_entry(nibble: u8) -> u8 {
    map_entry(nibble, 0)
}

/// Entry of [`HIGH_MAP`] for the high nibble of a one-hot rectangle mask.
const fn high_map_entry(nibble: u8) -> u8 {
    map_entry(nibble, RECTANGLES_PER_MAP)
}

/// A 16-entry table built from `$entry(0..16)`, replicated into both 128-bit lanes.
macro_rules! lane_table {
    ($entry:ident) => {
        [
            $entry(0x0),
            $entry(0x1),
            $entry(0x2),
            $entry(0x3),
            $entry(0x4),
            $entry(0x5),
            $entry(0x6),
            $entry(0x7),
            $entry(0x8),
            $entry(0x9),
            $entry(0xA),
            $entry(0xB),
            $entry(0xC),
            $entry(0xD),
            $entry(0xE),
            $entry(0xF),
            $entry(0x0),
            $entry(0x1),
            $entry(0x2),
            $entry(0x3),
            $entry(0x4),
            $entry(0x5),
            $entry(0x6),
            $entry(0x7),
            $entry(0x8),
            $entry(0x9),
            $entry(0xA),
            $entry(0xB),
            $entry(0xC),
            $entry(0xD),
            $entry(0xE),
            $entry(0xF),
        ]
    };
}

/// Rectangle bits indexed by the low nibble of the byte.
pub(crate) const LOW_NIBBLE_LUT: [u8; LANE_TABLE_LEN] = lane_table!(low_nibble_entry);

/// Rectangle bits indexed by the high nibble of the byte.
pub(crate) const HIGH_NIBBLE_LUT: [u8; LANE_TABLE_LEN] = lane_table!(high_nibble_entry);

/// Class code indexed by the low nibble of the one-hot rectangle mask.
pub(crate) const LOW_MAP: [u8; LANE_TABLE_LEN] = lane_table!(low_map_entry);

/// Class code indexed by the high nibble of the one-hot rectangle mask.
pub(crate) const HIGH_MAP: [u8; LANE_TABLE_LEN] = lane_table!(high_map_entry);

/// The class code the vector kernel produces for `byte`, replayed step by step
/// through the same entry functions the tables are built from.
const fn emulate(byte: u8) -> u8 {
    let rect = low_nibble_entry(byte & NIBBLE_MASK) & high_nibble_entry(byte >> NIBBLE_BITS);
    assert!(
        rect.count_ones() <= 1,
        "rectangles overlap: the mask is not one-hot"
    );
    if rect == 0 {
        return ByteClass::Symbol.code();
    }
    low_map_entry(rect & NIBBLE_MASK) | high_map_entry(rect >> NIBBLE_BITS)
}

/// Compile-time proof that the nibble tables reproduce [`ByteClass::of`] for
/// every byte, which is also what makes storing the kernel's lanes as
/// [`ByteClass`] sound: every produced byte is a valid discriminant.
const _: () = {
    let mut byte = 0u8;
    loop {
        assert!(
            emulate(byte) == ByteClass::of(byte).code(),
            "nibble LUTs disagree with ByteClass::of"
        );
        if byte == u8::MAX {
            break;
        }
        byte += 1;
    }
};
