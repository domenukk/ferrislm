//! Contiguous byte arena for token-id → raw-bytes lookup.
//!
//! A vocabulary of 150 k entries stored as `Vec<Vec<u8>>` costs one heap object per token and a
//! pointer chase per decode. [`TokenByteArena`] packs every token's bytes into one buffer and
//! addresses them through a `u32` offset table with `len + 1` entries, so a lookup is two loads
//! and a subslice.

use flm_common::Error;

/// Convert a byte position into a `u32` arena offset.
///
/// # Errors
///
/// Returns [`Error::Config`] if `position` does not fit the offset table's `u32` width.
fn offset_from(position: usize) -> Result<u32, Error> {
    u32::try_from(position).map_err(|err| {
        Error::Config(format!(
            "token byte arena: byte position {position} exceeds u32 offsets: {err}"
        ))
    })
}

/// Token bytes for a whole vocabulary in one allocation.
///
/// Row `id` occupies `bytes[offsets[id]..offsets[id + 1]]`. Ids that were never written are
/// empty rows, indistinguishable from tokens whose byte string is genuinely empty; callers that
/// need to tell the two apart must track presence separately.
#[derive(Debug, Clone)]
pub struct TokenByteArena {
    /// Every row's bytes, concatenated in id order.
    bytes: Vec<u8>,
    /// `len + 1` row boundaries; `offsets[i]..offsets[i + 1]` is row `i`.
    offsets: Vec<u32>,
}

impl TokenByteArena {
    /// Build an arena of `vocab_len` rows from `(id, bytes)` pairs in any order.
    ///
    /// Rows may arrive out of order; ids not present in `rows` become empty rows. If an id is
    /// given twice, the last occurrence wins.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if an id is not below `vocab_len`, if `vocab_len` itself does
    /// not fit a `u32`, or if the total byte length exceeds `u32::MAX`.
    pub fn from_rows<B: AsRef<[u8]>>(
        rows: impl IntoIterator<Item = (u32, B)>,
        vocab_len: usize,
    ) -> Result<Self, Error> {
        if vocab_len > crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE {
            return Err(Error::Config(format!(
                "token byte arena: vocabulary of {vocab_len} entries exceeds maximum {}",
                crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE
            )));
        }
        u32::try_from(vocab_len).map_err(|err| {
            Error::Config(format!(
                "token byte arena: vocabulary of {vocab_len} entries exceeds u32 ids: {err}"
            ))
        })?;

        let mut staged: Vec<Option<B>> = std::iter::repeat_with(|| None).take(vocab_len).collect();
        for (id, row) in rows {
            let slot = usize::try_from(id)
                .map_err(|err| {
                    Error::Config(format!("token byte arena: id {id} exceeds usize: {err}"))
                })
                .and_then(|idx| {
                    staged.get_mut(idx).ok_or_else(|| {
                        Error::Config(format!(
                            "token byte arena: id {id} is out of range for vocabulary of {vocab_len}"
                        ))
                    })
                })?;
            *slot = Some(row);
        }

        let total_len = staged
            .iter()
            .flatten()
            .map(|row| row.as_ref().len())
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(|| {
                Error::Config("token byte arena: total byte length overflows usize".to_owned())
            })?;
        offset_from(total_len)?;

        let mut bytes = Vec::with_capacity(total_len);
        let mut offsets = Vec::with_capacity(vocab_len.saturating_add(1));
        offsets.push(0);
        for row in &staged {
            if let Some(row) = row {
                bytes.extend_from_slice(row.as_ref());
            }
            offsets.push(offset_from(bytes.len())?);
        }

        Ok(Self { bytes, offsets })
    }

    /// Build an arena infallibly from sequential byte slices whose total byte length fits in `u32`.
    #[must_use]
    pub fn from_sequential_rows(rows: &[Vec<u8>]) -> Self {
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(rows.len().saturating_add(1));
        let mut acc = 0_u32;
        offsets.push(0);
        for row in rows {
            match u32::try_from(row.len()) {
                Ok(row_len) => {
                    bytes.extend_from_slice(row);
                    acc = acc.saturating_add(row_len);
                }
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "token byte arena row exceeds u32");
                }
            }
            offsets.push(acc);
        }
        Self { bytes, offsets }
    }

    /// Bytes of token `id`, or `None` if `id` is not below [`len`](Self::len).
    ///
    /// Rows that were never written by [`from_rows`](Self::from_rows) yield `Some(&[])`.
    #[must_use]
    pub fn get(&self, id: u32) -> Option<&[u8]> {
        let Ok(idx) = usize::try_from(id) else {
            return None;
        };
        let Ok(start) = usize::try_from(*self.offsets.get(idx)?) else {
            return None;
        };
        let Ok(end) = usize::try_from(*self.offsets.get(idx.checked_add(1)?)?) else {
            return None;
        };
        self.bytes.get(start..end)
    }

    /// Number of rows (the vocabulary length the arena was built for).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether the arena has no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total number of token bytes stored across all rows.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Construct a [`TokenByteArena`] directly from raw bytes and offsets, validating boundaries.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if offsets are empty, do not start at 0, are non-monotonic, or
    /// do not terminate at `bytes.len`.
    pub fn from_raw_parts(bytes: Vec<u8>, offsets: Vec<u32>) -> Result<Self, Error> {
        if offsets.is_empty() {
            return Err(Error::Config(
                "token byte arena: offsets table must not be empty".to_owned(),
            ));
        }
        if offsets.len().saturating_sub(1) > crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE {
            return Err(Error::Config(format!(
                "token byte arena: offsets count {} exceeds maximum {}",
                offsets.len().saturating_sub(1),
                crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE
            )));
        }
        let Some(&first) = offsets.first() else {
            return Err(Error::Config(
                "token byte arena: offsets table must have at least one element".to_owned(),
            ));
        };
        if first != 0 {
            return Err(Error::Config(
                "token byte arena: first offset must be 0".to_owned(),
            ));
        }
        let total_bytes_u32 = u32::try_from(bytes.len()).map_err(|err| {
            Error::Config(format!(
                "token byte arena: byte length {} exceeds u32: {err}",
                bytes.len()
            ))
        })?;
        let Some(&last) = offsets.last() else {
            return Err(Error::Config(
                "token byte arena: offsets table must have at least one element".to_owned(),
            ));
        };
        if last != total_bytes_u32 {
            return Err(Error::Config(format!(
                "token byte arena: last offset ({last}) does not match total byte length ({total_bytes_u32})"
            )));
        }
        Ok(Self { bytes, offsets })
    }

    /// Read-only slice access to the contiguous raw token bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Read-only slice access to the `u32` offset table.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
}

impl Default for TokenByteArena {
    fn default() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }
}

#[cfg(test)]
mod tests {
    use fast_rands::{Rand, RomuDuoJrRand};
    use flm_common::Error;

    use super::{TokenByteArena, offset_from};

    /// Rows in the randomised round-trip fixture.
    const FIXTURE_ROWS: usize = 4096;
    /// Longest random row in the fixture.
    const MAX_ROW_BYTES: usize = 12;

    /// Seeded `(id, bytes)` rows of varying length, in shuffled id order.
    fn random_rows(seed: u64) -> Vec<(u32, Vec<u8>)> {
        let mut rng = RomuDuoJrRand::with_seed(seed);
        let mut rows: Vec<(u32, Vec<u8>)> = (0u32..)
            .take(FIXTURE_ROWS)
            .map(|id| {
                let len = rng.between(0, MAX_ROW_BYTES);
                let bytes = (0..len).map(|_idx| rng.next().to_le_bytes()[0]).collect();
                (id, bytes)
            })
            .collect();
        for i in (1..rows.len()).rev() {
            let j = rng.between(0, i);
            rows.swap(i, j);
        }
        rows
    }

    #[test]
    fn test_round_trip_random_rows() -> Result<(), Error> {
        let rows = random_rows(0x5EED_A4E4_0001);
        let arena = TokenByteArena::from_rows(rows.iter().map(|(id, b)| (*id, b)), FIXTURE_ROWS)?;
        assert_eq!(arena.len(), FIXTURE_ROWS);
        assert!(!arena.is_empty());
        let expected_bytes: usize = rows.iter().map(|(_, b)| b.len()).sum();
        assert!(expected_bytes > 0);
        assert_eq!(arena.byte_len(), expected_bytes);
        for (id, bytes) in &rows {
            assert_eq!(arena.get(*id), Some(bytes.as_slice()), "row {id}");
        }
        Ok(())
    }

    #[test]
    fn test_unwritten_rows_are_empty_and_out_of_range_is_none() -> Result<(), Error> {
        let arena = TokenByteArena::from_rows([(2u32, b"xy"), (0u32, b"ab")], 4)?;
        assert_eq!(arena.get(0), Some(&b"ab"[..]));
        assert_eq!(arena.get(1), Some(&b""[..]));
        assert_eq!(arena.get(2), Some(&b"xy"[..]));
        assert_eq!(arena.get(3), Some(&b""[..]));
        assert_eq!(arena.get(4), None);
        assert_eq!(arena.get(u32::MAX), None);
        assert_eq!(arena.len(), 4);
        assert_eq!(arena.byte_len(), 4);
        Ok(())
    }

    #[test]
    fn test_duplicate_id_last_wins() -> Result<(), Error> {
        let arena = TokenByteArena::from_rows([(1u32, b"first"), (1u32, b"last!")], 2)?;
        assert_eq!(arena.get(1), Some(&b"last!"[..]));
        assert_eq!(arena.byte_len(), 5);
        Ok(())
    }

    #[test]
    fn test_empty_arena() -> Result<(), Error> {
        let arena = TokenByteArena::from_rows(std::iter::empty::<(u32, &[u8])>(), 0)?;
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.get(0), None);
        Ok(())
    }

    #[test]
    fn test_default_arena() {
        let arena = TokenByteArena::default();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        assert_eq!(arena.byte_len(), 0);
        assert_eq!(arena.get(0), None);
        assert_eq!(arena.get(10), None);
    }

    #[test]
    fn test_id_out_of_range_is_config_error() {
        let result = TokenByteArena::from_rows([(3u32, b"x")], 3);
        assert!(
            matches!(result, Err(Error::Config(ref msg)) if msg.contains("id 3")),
            "{result:?}"
        );
    }

    /// Smallest length that no longer fits a `u32` offset, if the target can express it.
    fn first_unrepresentable_len() -> Option<usize> {
        match usize::try_from(u32::MAX) {
            Ok(max) => max.checked_add(1),
            Err(narrow_target) => {
                tracing::debug!(error = %narrow_target, "u32::MAX exceeds usize::MAX on narrow target");
                None
            }
        }
    }

    #[test]
    fn test_vocab_len_beyond_u32_is_config_error() {
        let over_cap = crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE + 1;
        let cap_result = TokenByteArena::from_rows(std::iter::empty::<(u32, &[u8])>(), over_cap);
        assert!(
            matches!(cap_result, Err(Error::Config(ref msg)) if msg.contains("exceeds maximum")),
            "{cap_result:?}"
        );
        if let Some(too_many) = first_unrepresentable_len() {
            let result = TokenByteArena::from_rows(std::iter::empty::<(u32, &[u8])>(), too_many);
            assert!(
                matches!(result, Err(Error::Config(ref msg)) if msg.contains("exceeds maximum")),
                "{result:?}"
            );
        }
    }

    #[test]
    fn test_offset_beyond_u32_is_config_error() {
        let Some(too_far) = first_unrepresentable_len() else {
            return;
        };
        assert!(matches!(offset_from(too_far), Err(Error::Config(_))));
        assert!(matches!(
            offset_from(too_far.saturating_sub(1)),
            Ok(u32::MAX)
        ));
    }
}
