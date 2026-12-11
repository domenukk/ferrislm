//! Chunk layout for slot pools that span several device buffers.
//!
//! A chunked pool can only bind one chunk per dispatch, and a MoE layer's slot partition must not
//! straddle a chunk boundary. Splitting the pool into equal chunks ignores that: 23 layers of 128
//! experts in 2944 slots split as 1472 + 1472 leaves 11.5 layers per chunk, so the layers sharing
//! the first chunk get 122 slots each and 72 experts never become resident. Rounding the chunk
//! size up to a whole number of layers (1536 + 1408) lets every layer fit.

/// Returns `(num_chunks, slots_per_chunk)` for `num_slots` slots in chunks of at most
/// `max_slots_per_chunk` slots, with every full chunk a multiple of `slot_group` slots when a group
/// fits in one chunk.
///
/// `slot_group` is the slot count of one layer partition (the largest per-layer expert count);
/// `0` or `1` means no grouping. A pool that fits in one chunk stays a single chunk.
#[must_use]
pub fn plan_chunk_slots(
    num_slots: usize,
    max_slots_per_chunk: usize,
    slot_group: usize,
) -> (usize, usize) {
    let max_per_chunk = max_slots_per_chunk.max(1);
    if num_slots <= max_per_chunk {
        return (1, num_slots.max(1));
    }
    let group = slot_group.max(1);
    let aligned_max = max_per_chunk.div_euclid(group).saturating_mul(group);
    if group == 1 || aligned_max == 0 {
        let num_chunks = num_slots.div_ceil(max_per_chunk);
        return (
            num_chunks,
            num_slots.div_ceil(num_chunks).min(max_per_chunk),
        );
    }
    let num_chunks = num_slots.div_ceil(aligned_max);
    let balanced = num_slots.div_ceil(num_chunks);
    let slots_per_chunk = balanced.next_multiple_of(group).min(aligned_max);
    (num_slots.div_ceil(slots_per_chunk), slots_per_chunk)
}

#[cfg(test)]
mod tests {
    use super::plan_chunk_slots;

    /// `edge0-8b` on an iPhone 16 Pro: 2944 slots, 1,327,104-byte slots, 2 GiB binding limit.
    const IPHONE_MAX_SLOTS_PER_CHUNK: usize = 1618;

    #[test]
    fn full_residency_chunks_hold_whole_layers() {
        let (chunks, per_chunk) = plan_chunk_slots(2944, IPHONE_MAX_SLOTS_PER_CHUNK, 128);
        assert_eq!((chunks, per_chunk), (2, 1536));
        assert_eq!(per_chunk % 128, 0, "a full chunk must hold whole layers");
        assert_eq!(
            2944 - per_chunk,
            1408,
            "the trailing chunk holds the other 11 layers"
        );
    }

    #[test]
    fn ungrouped_pools_split_evenly() {
        assert_eq!(
            plan_chunk_slots(2944, IPHONE_MAX_SLOTS_PER_CHUNK, 1),
            (2, 1472)
        );
        assert_eq!(
            plan_chunk_slots(2944, IPHONE_MAX_SLOTS_PER_CHUNK, 0),
            (2, 1472)
        );
    }

    #[test]
    fn a_pool_that_fits_one_chunk_stays_single() {
        assert_eq!(
            plan_chunk_slots(1600, IPHONE_MAX_SLOTS_PER_CHUNK, 128),
            (1, 1600)
        );
    }

    #[test]
    fn a_group_larger_than_a_chunk_falls_back_to_even_chunks() {
        // Mobile Vulkan drivers with a 128 MiB binding limit fit ~101 slots per chunk.
        assert_eq!(plan_chunk_slots(2944, 101, 128), (30, 99));
    }

    #[test]
    fn chunks_cover_every_slot_without_exceeding_the_limit() {
        for num_slots in [129, 1000, 2000, 2944, 3014, 5888, 10_240] {
            for (max, group) in [(1618, 128), (1618, 256), (500, 128), (74, 74), (1024, 7)] {
                let (chunks, per_chunk) = plan_chunk_slots(num_slots, max, group);
                assert!(
                    per_chunk <= max,
                    "{num_slots}/{max}/{group}: chunk over limit"
                );
                assert!(
                    chunks.saturating_mul(per_chunk) >= num_slots,
                    "{num_slots}/{max}/{group}: slots left uncovered"
                );
                assert!(
                    (chunks - 1).saturating_mul(per_chunk) < num_slots,
                    "{num_slots}/{max}/{group}: trailing chunk is empty"
                );
            }
        }
    }
}
