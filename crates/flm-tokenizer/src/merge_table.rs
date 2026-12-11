//! Open-addressed flat lookup table for byte-pair merges.
//!
//! Replaces `std::collections::HashMap` with a contiguous, cache-aligned power-of-two array of
//! 16-byte `FlatMergeSlot` entries (`pair_key: u64`, `merged: u32`, `rank: u32` — 4 entries per
//! 64-byte L1 cache line) indexed by `splitmix64` multiplicative Fibonacci hashing.

/// First multiplier of the `splitmix64` finaliser.
const MIX_MULTIPLIER_A: u64 = 0xff51_afd7_ed55_8ccd;
/// Second multiplier of the `splitmix64` finaliser.
const MIX_MULTIPLIER_B: u64 = 0xc4ce_b9fe_1a85_ec53;
/// Bit width of a token id, used to pack a pair of ids into one key.
const TOKEN_ID_BITS: u32 = u32::BITS;
/// Sentinel `pair_key` marking an unoccupied slot in [`MergeTable`].
const EMPTY_PAIR_KEY: u64 = u64::MAX;
/// Minimum power-of-two capacity when the table holds at least one entry.
const MIN_TABLE_CAPACITY: usize = 16;
/// Load-factor multiplier (2x capacity -> <= 50% occupancy for single-cache-line linear probing).
const CAPACITY_LOAD_MULTIPLIER: usize = 2;
/// Maximum power-of-two slot count (`16,777,216` slots = `256 MiB`) permitted for a `MergeTable`.
pub(crate) const MAX_MERGE_TABLE_SLOTS: usize = 16_777_216;

/// What a mergeable pair produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MergeEntry {
    /// Vocabulary id the pair merges into.
    pub(crate) merged: u32,
    /// Position of the pair in the merge list; lower merges first.
    pub(crate) rank: u32,
}

/// 16-byte slot in the open-addressed [`MergeTable`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FlatMergeSlot {
    /// Packed `(left_id << 32) | right_id`, or [`EMPTY_PAIR_KEY`] if unoccupied.
    pub(crate) pair_key: u64,
    /// Resulting merged token ID.
    pub(crate) merged: u32,
    /// Rank of the merge rule.
    pub(crate) rank: u32,
}

impl Default for FlatMergeSlot {
    fn default() -> Self {
        Self {
            pair_key: EMPTY_PAIR_KEY,
            merged: 0,
            rank: 0,
        }
    }
}

/// Pack a pair of token ids into a single 64-bit key.
#[inline]
pub(crate) const fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << TOKEN_ID_BITS) | (right as u64)
}

/// Mix a 64-bit `pair_key` via `splitmix64` in 5 register ops.
#[inline]
fn mix_key(value: u64) -> usize {
    let mut mixed = value ^ (value >> 33);
    mixed = mixed.wrapping_mul(MIX_MULTIPLIER_A);
    mixed ^= mixed >> 29;
    mixed = mixed.wrapping_mul(MIX_MULTIPLIER_B);
    let folded = (mixed ^ (mixed >> 32)) & 0xFFFF_FFFF;
    match usize::try_from(folded).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

/// Open-addressed power-of-two table of mergeable token pairs.
#[derive(Debug, Clone, Default)]
pub(crate) struct MergeTable {
    /// Power-of-two flat slot array.
    slots: Vec<FlatMergeSlot>,
    /// Bitmask `slots.len - 1` for branchless modulo indexing (`0` when empty).
    mask: usize,
    /// Number of occupied slots.
    len: usize,
}

impl MergeTable {
    /// Returns true if the merge table holds zero entries.
    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return the number of occupied merge pairs in the table.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Read-only access to the flat open-addressed slot array.
    #[inline]
    #[must_use]
    pub(crate) fn slots(&self) -> &[FlatMergeSlot] {
        &self.slots
    }

    /// Construct a [`MergeTable`] directly from raw precompiled slots and entry count.
    #[must_use]
    pub(crate) const fn from_raw_slots(slots: Vec<FlatMergeSlot>, len: usize) -> Self {
        let mask = if slots.is_empty() {
            0
        } else {
            slots.len().saturating_sub(1)
        };
        Self { slots, mask, len }
    }

    /// Create a table sized for `capacity` pairs at <= 50% load factor.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::default();
        }
        let clamped = capacity.min(MAX_MERGE_TABLE_SLOTS >> 1);
        let table_len = clamped
            .saturating_mul(CAPACITY_LOAD_MULTIPLIER)
            .max(MIN_TABLE_CAPACITY)
            .next_power_of_two()
            .min(MAX_MERGE_TABLE_SLOTS);
        Self {
            slots: vec![FlatMergeSlot::default(); table_len],
            mask: table_len - 1,
            len: 0,
        }
    }

    /// Ensure the table has capacity for at least `self.len + 1` entries at <= 50% load.
    fn ensure_capacity(&mut self) {
        if self.slots.is_empty()
            || (self.len.saturating_add(1)).saturating_mul(CAPACITY_LOAD_MULTIPLIER)
                > self.slots.len()
        {
            let new_cap = (self.slots.len().max(MIN_TABLE_CAPACITY >> 1)).saturating_mul(2);
            let old_slots =
                std::mem::replace(&mut self.slots, vec![FlatMergeSlot::default(); new_cap]);
            self.mask = new_cap - 1;
            self.len = 0;
            for slot in old_slots {
                if slot.pair_key != EMPTY_PAIR_KEY {
                    self.insert_raw(slot.pair_key, slot.merged, slot.rank);
                }
            }
        }
    }

    #[inline]
    fn insert_raw(&mut self, key: u64, merged: u32, rank: u32) {
        let mut idx = mix_key(key) & self.mask;
        for _ in 0..self.slots.len() {
            let Some(slot) = self.slots.get_mut(idx) else {
                return;
            };
            if slot.pair_key == EMPTY_PAIR_KEY {
                *slot = FlatMergeSlot {
                    pair_key: key,
                    merged,
                    rank,
                };
                self.len += 1;
                return;
            }
            if slot.pair_key == key {
                slot.merged = merged;
                slot.rank = rank;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Record that `left` followed by `right` merges into `entry`.
    pub(crate) fn insert(&mut self, left: u32, right: u32, entry: MergeEntry) {
        self.ensure_capacity();
        self.insert_raw(pair_key(left, right), entry.merged, entry.rank);
    }

    /// Look up the merge of `left` followed by `right` in L1/L2 cache-local linear probing.
    #[inline]
    pub(crate) fn get(&self, left: u32, right: u32) -> Option<MergeEntry> {
        if self.slots.is_empty() {
            return None;
        }
        let key = pair_key(left, right);
        let mut idx = mix_key(key) & self.mask;
        for _ in 0..self.slots.len() {
            let slot = self.slots.get(idx)?;
            if slot.pair_key == key {
                return Some(MergeEntry {
                    merged: slot.merged,
                    rank: slot.rank,
                });
            }
            if slot.pair_key == EMPTY_PAIR_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }
}

impl FromIterator<((u32, u32), (u32, u32))> for MergeTable {
    fn from_iter<I: IntoIterator<Item = ((u32, u32), (u32, u32))>>(iter: I) -> Self {
        let items: Vec<((u32, u32), (u32, u32))> = iter.into_iter().collect();
        let mut table = Self::with_capacity(items.len());
        for ((left, right), (merged, rank)) in items {
            table.insert(left, right, MergeEntry { merged, rank });
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::{MergeEntry, MergeTable, pair_key};

    #[test]
    fn test_round_trips_inserted_pairs() {
        let mut table = MergeTable::with_capacity(1);
        table.insert(
            7,
            9,
            MergeEntry {
                merged: 42,
                rank: 3,
            },
        );
        assert_eq!(
            table.get(7, 9),
            Some(MergeEntry {
                merged: 42,
                rank: 3
            })
        );
    }

    #[test]
    fn test_pair_order_matters() {
        let mut table = MergeTable::with_capacity(1);
        table.insert(
            7,
            9,
            MergeEntry {
                merged: 42,
                rank: 3,
            },
        );
        assert_eq!(table.get(9, 7), None);
    }

    #[test]
    fn test_keys_of_distinct_pairs_differ() {
        assert_ne!(pair_key(1, 0), pair_key(0, 1));
        assert_ne!(pair_key(u32::MAX, 0), pair_key(0, u32::MAX));
    }

    #[test]
    fn test_collects_from_pair_iterator() {
        let table: MergeTable = [((1, 2), (3, 0)), ((3, 4), (5, 1))].into_iter().collect();
        assert_eq!(table.get(1, 2), Some(MergeEntry { merged: 3, rank: 0 }));
        assert_eq!(table.get(3, 4), Some(MergeEntry { merged: 5, rank: 1 }));
        assert_eq!(table.get(2, 1), None);
    }
}
