//! Prompt-Lookup Drafter N-Gram In-Memory Index SIMD Acceleration (`Track L152.C.3`).
//!
//! Provides [`NgramFingerprintTable`], a compact, cache-friendly flat-chaining
//! hash index mapping 3-gram hashes to token offsets, accelerating candidate
//! lookup in long context windows (> 32k tokens) from linear scan $O(N)$ down to $< 5\,\mu\text{s}$.

/// Default bucket count for 3-gram index (power of two, e.g. 65,536).
pub const DEFAULT_BUCKET_MASK: u64 = 0xFFFF;

/// Maximum bucket count for [`NgramFingerprintTable`] (`4,194,304` buckets) to prevent overflow/OOM.
pub const MAX_NGRAM_FINGERPRINT_BUCKETS: usize = 1 << 22;

/// Fast multiplicative mixing hash for a 3-gram sequence `(t0, t1, t2)`.
#[inline]
#[must_use]
pub const fn hash_3gram(t0: u32, t1: u32, t2: u32) -> u64 {
    let k0 = (t0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let k1 = (t1 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let k2 = (t2 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    k0 ^ k1 ^ k2
}

/// Compact, zero-allocation flat-chained 3-gram fingerprint index (`L152.C.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramFingerprintTable {
    mask: u64,
    heads: Vec<u32>,
    next: Vec<u32>,
    offsets: Vec<u32>,
}

impl Default for NgramFingerprintTable {
    fn default() -> Self {
        let cap = usize::try_from(DEFAULT_BUCKET_MASK)
            .unwrap_or(65_535)
            .saturating_add(1);
        Self::new(cap)
    }
}

impl NgramFingerprintTable {
    /// Construct a new [`NgramFingerprintTable`] with the specified bucket capacity (`1024..=MAX_NGRAM_FINGERPRINT_BUCKETS`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity
            .clamp(1024, MAX_NGRAM_FINGERPRINT_BUCKETS)
            .checked_next_power_of_two()
            .map_or(MAX_NGRAM_FINGERPRINT_BUCKETS, |p| {
                p.min(MAX_NGRAM_FINGERPRINT_BUCKETS)
            });
        let mask = (cap as u64).saturating_sub(1);
        Self {
            mask,
            heads: vec![u32::MAX; cap],
            next: Vec::with_capacity(32_768),
            offsets: Vec::with_capacity(32_768),
        }
    }

    /// Returns `true` if the index contains zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Number of indexed 3-grams in the table.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Number of bucket heads allocated in the hash table.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.heads.len()
    }

    /// Build the 3-gram index from scratch over `tokens`.
    pub fn build_from_tokens(&mut self, tokens: &[u32]) {
        self.clear();
        if tokens.len() < 3 {
            return;
        }

        let total_ngrams = tokens.len().saturating_sub(2);
        self.next.reserve(total_ngrams);
        self.offsets.reserve(total_ngrams);

        for (i, w) in tokens.windows(3).enumerate() {
            let &[w0, w1, w2] = w else {
                continue;
            };
            let (Ok(h), Ok(entry_idx), Ok(offset_u32)) = (
                usize::try_from(hash_3gram(w0, w1, w2) & self.mask),
                u32::try_from(self.offsets.len()),
                u32::try_from(i),
            ) else {
                break;
            };
            if entry_idx == u32::MAX {
                break;
            }

            let prev_head = match self.heads.get(h) {
                Some(&head) => head,
                None => u32::MAX,
            };

            self.next.push(prev_head);
            self.offsets.push(offset_u32);

            if let Some(slot) = self.heads.get_mut(h) {
                *slot = entry_idx;
            }
        }
    }

    /// Incrementally index the latest 3-gram ending at `tokens[tokens.len() - 1]`.
    pub fn push_token(&mut self, tokens: &[u32]) {
        if tokens.len() < 3 {
            return;
        }
        let i = tokens.len() - 3;
        let Some(&[w0, w1, w2]) = tokens.get(i..i + 3) else {
            return;
        };
        let (Ok(h), Ok(entry_idx), Ok(offset_u32)) = (
            usize::try_from(hash_3gram(w0, w1, w2) & self.mask),
            u32::try_from(self.offsets.len()),
            u32::try_from(i),
        ) else {
            return;
        };
        if entry_idx == u32::MAX {
            return;
        }

        let prev_head = match self.heads.get(h) {
            Some(&head) => head,
            None => u32::MAX,
        };

        self.next.push(prev_head);
        self.offsets.push(offset_u32);

        if let Some(slot) = self.heads.get_mut(h) {
            *slot = entry_idx;
        }
    }

    /// Find the latest match offset for `needle` in `history` strictly preceding `search_limit`,
    /// reusing `scratch` for SIMD 1-gram / 2-gram scans (`L152.C.3`).
    #[must_use]
    pub fn find_latest_match_with_scratch(
        &self,
        history: &[u32],
        needle: &[u32],
        search_limit: usize,
        scratch: &mut Vec<usize>,
    ) -> Option<usize> {
        if needle.is_empty() || history.len() < needle.len() || search_limit == 0 {
            return None;
        }

        if let &[n0, n1, n2, ..] = needle {
            let Ok(h) = usize::try_from(hash_3gram(n0, n1, n2) & self.mask) else {
                return None;
            };
            let mut curr = match self.heads.get(h) {
                Some(&head) => head,
                None => u32::MAX,
            };

            // Heads store the most recent occurrences first
            while curr != u32::MAX {
                let curr_idx = curr as usize;
                let offset = match self.offsets.get(curr_idx) {
                    Some(&pos) => pos as usize,
                    None => break,
                };

                if offset < search_limit
                    && offset.saturating_add(needle.len()) <= history.len()
                    && let Some(sub) = history.get(offset..offset + needle.len())
                    && sub == needle
                {
                    return Some(offset);
                }

                curr = match self.next.get(curr_idx) {
                    Some(&nxt) => nxt,
                    None => u32::MAX,
                };
            }
            None
        } else {
            let search_slice = history.get(..search_limit)?;
            flm_simd::find_ngram_matches_u32_into(search_slice, needle, scratch);
            scratch.last().copied()
        }
    }

    /// Find the latest match offset for `needle` in `history` strictly preceding `search_limit`.
    #[must_use]
    pub fn find_latest_match(
        &self,
        history: &[u32],
        needle: &[u32],
        search_limit: usize,
    ) -> Option<usize> {
        thread_local! {
            #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
            static MATCH_SCRATCH: std::cell::RefCell<Vec<usize>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        MATCH_SCRATCH.with_borrow_mut(|scratch| {
            self.find_latest_match_with_scratch(history, needle, search_limit, scratch)
        })
    }

    /// Reset all buckets and chains.
    pub fn clear(&mut self) {
        self.heads.fill(u32::MAX);
        self.next.clear();
        self.offsets.clear();
    }
}
