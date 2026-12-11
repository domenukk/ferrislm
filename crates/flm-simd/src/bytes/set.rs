//! A 256-bit set of byte values, built in `const` context.

/// Number of `u64` words covering all 256 byte values.
const WORDS: usize = 4;

/// Shift extracting the word index from a byte value.
const WORD_SHIFT: u8 = 6;

/// Mask extracting the bit position within a word from a byte value.
const BIT_MASK: u8 = 0x3F;

/// Bit of the word `byte` lives in that represents `byte`.
const fn bit(byte: u8) -> u64 {
    1u64 << (byte & BIT_MASK)
}

/// The members of a [`ByteSet`], enumerated while there are few enough of them
/// for a vector backend to compare each one against every lane.
///
/// Beyond [`Needles::Four`] the per-needle compare costs more than the bitset
/// probe it replaces, so larger sets are not enumerated at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Needles {
    /// No members: nothing can ever be found.
    Empty,
    /// One member.
    One([u8; 1]),
    /// Two members.
    Two([u8; 2]),
    /// Three members.
    Three([u8; 3]),
    /// Four members.
    Four([u8; 4]),
    /// Too many members to enumerate; the bitset is the only representation.
    Many,
}

impl Needles {
    /// The needles after adding a byte that is not yet a member.
    const fn with(self, byte: u8) -> Self {
        match self {
            Self::Empty => Self::One([byte]),
            Self::One([a]) => Self::Two([a, byte]),
            Self::Two([a, b]) => Self::Three([a, b, byte]),
            Self::Three([a, b, c]) => Self::Four([a, b, c, byte]),
            Self::Four(_) | Self::Many => Self::Many,
        }
    }
}

/// A set of byte values: one bit per value, plus the members enumerated while
/// the set is small enough for the vector compare path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteSet {
    /// Membership bits; bit `b % 64` of word `b / 64` is set iff `b` is a member.
    words: [u64; WORDS],
    /// Members enumerated for the vector compare path.
    needles: Needles,
}

impl ByteSet {
    /// The set with no members.
    pub const EMPTY: Self = Self {
        words: [0; WORDS],
        needles: Needles::Empty,
    };

    /// The set containing exactly the values in `bytes`; duplicates are harmless.
    #[must_use]
    pub const fn new(mut bytes: &[u8]) -> Self {
        let mut set = Self::EMPTY;
        while let Some((&byte, rest)) = bytes.split_first() {
            // A `match` select rather than an index because `const fn` has no
            // fallible indexing; this path is cold, `contains` is the hot one.
            let [w0, w1, w2, w3] = &mut set.words;
            let word = match byte >> WORD_SHIFT {
                0 => w0,
                1 => w1,
                2 => w2,
                _ => w3,
            };
            let bit = bit(byte);
            if *word & bit == 0 {
                *word |= bit;
                set.needles = set.needles.with(byte);
            }
            bytes = rest;
        }
        set
    }

    /// Whether `byte` is a member.
    ///
    /// An indexed load, not a `match` over the words: the latter compiles to a
    /// data-dependent branch that mispredicts on real text and costs five times
    /// the throughput. The index is at most `u8::MAX >> WORD_SHIFT`, which is
    /// below `WORDS`, so the lookup never misses.
    #[inline]
    #[must_use]
    pub fn contains(&self, byte: u8) -> bool {
        self.words
            .get(usize::from(byte >> WORD_SHIFT))
            .is_some_and(|word| word & bit(byte) != 0)
    }

    /// Whether the set has no members.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        matches!(self.needles(), Needles::Empty)
    }

    /// Every member, in ascending order.
    pub fn members(&self) -> impl Iterator<Item = u8> {
        (u8::MIN..=u8::MAX).filter(|&byte| self.contains(byte))
    }

    /// The enumerated members, for the vector compare path.
    pub(crate) const fn needles(&self) -> Needles {
        self.needles
    }
}
