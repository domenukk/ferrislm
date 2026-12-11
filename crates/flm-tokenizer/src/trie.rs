//! Cache-aligned 256-bit Popcount Byte-Trie (`PopcountTrie`) and 3-byte SIMD/SWAR
//! `TeddyPrefilter` for zero-allocation prefix lookup, longest-match scanning,
//! and single-pass Viterbi dynamic programming.
//!
//! ### Design Rationale
//! 1. **`PopcountTrie`**: A naive byte trie stores `[u32; 256]` (1,024 bytes) per node,
//!    thrashing L1/L2 cache. A `HashMap` incurs per-substring hashing and heap indirection.
//!    `CompactTrieNode` packs a 256-bit child presence bitmap (`[u64; 4]`, 32 bytes) plus a
//!    contiguous `children_offset: u32`. Transitioning on `byte: u8` requires only:
//!    - Testing bit `byte & 63` in `child_mask[byte >> 6]` (2 instructions).
//!    - Counting set bits strictly below `byte` via hardware `count_ones` (`popcnt`) and adding
//!      `children_offset` (zero collisions, 48 bytes per node, 100% safe Rust).
//! 2. **`TeddyPrefilter`**: Almost all `HuggingFace` special/multimodal tokens (`<|im_start|>`,
//!    `<|vision_start|>`, `<|image_pad|>`, `<|audio_pad|>`) share the same leading byte (`'<'`).
//!    `TeddyPrefilter` builds a 3-byte positional bitset fingerprint (`pos0`, `pos1`, `pos2`) plus
//!    64-bit SWAR fast-skip so non-matching `'<'` characters in HTML, XML, or Rust generics
//!    (`Vec<u32>`) are rejected in 3 register operations before touching the trie.

/// Number of `u64` words required to represent all 256 byte values (`4 * 64 = 256`).
const BITMAP_WORDS: usize = 4;
/// Shift count to divide a `u8` byte index by 64 (`2^6 = 64`).
const WORD_SHIFT: u8 = 6;
/// Bitmask to extract the bit offset within a 64-bit word (`0..=63`).
const BIT_INDEX_MASK: u8 = 63;
/// Sentinel value indicating that a trie node does not terminate a vocabulary entry.
pub const NO_TOKEN_ID: u32 = u32::MAX;
/// Sentinel value indicating no child array offset is allocated yet.
const NO_CHILDREN_OFFSET: u32 = u32::MAX;
/// Index of the root node in [`PopcountTrie`].
const ROOT_NODE_INDEX: usize = 0;
/// Word index 0 of the 256-bit child bitmap (bytes `0..=63`).
const WORD_0: usize = 0;
/// Word index 1 of the 256-bit child bitmap (bytes `64..=127`).
const WORD_1: usize = 1;
/// Word index 2 of the 256-bit child bitmap (bytes `128..=191`).
const WORD_2: usize = 2;
/// Word index 3 of the 256-bit child bitmap (bytes `192..=255`).
const WORD_3: usize = 3;
/// Number of bytes processed per 64-bit SWAR fast-skip step.
const SWAR_STEP_BYTES: usize = 8;
/// Minimum literal length to use the 3-byte positional Teddy filter.
const TEDDY_WINDOW_LEN: usize = 3;
/// Second byte offset in a 3-byte Teddy fingerprint window.
const TEDDY_OFFSET_1: usize = 1;
/// Third byte offset in a 3-byte Teddy fingerprint window.
const TEDDY_OFFSET_2: usize = 2;

/// Compact 48-byte node in a flat [`PopcountTrie`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CompactTrieNode {
    /// 256-bit presence bitmap indicating which outgoing byte edges (`0..=255`) exist.
    pub child_mask: [u64; BITMAP_WORDS],
    /// Base index into `PopcountTrie::nodes` where this node's contiguous children start.
    pub children_offset: u32,
    /// Vocabulary token ID if a token terminates at this node, or [`NO_TOKEN_ID`].
    pub token_id: u32,
    /// Log-probability score for Unigram Viterbi DP (`0.0` for BPE / added tokens).
    pub score: f32,
    /// Maximum remaining byte depth below this node (used for early length pruning).
    pub max_remaining_len: u32,
}

impl CompactTrieNode {
    /// Serializes this flat trie node into a tuple of 6 `u64` words.
    /// Pack node fields into a 6-word `u64` array for binary serialization.
    #[inline]
    #[must_use]
    pub const fn to_u64_tuple(&self) -> [u64; 6] {
        [
            self.child_mask[0],
            self.child_mask[1],
            self.child_mask[2],
            self.child_mask[3],
            (self.children_offset as u64) | ((self.token_id as u64) << 32),
            (self.score.to_bits() as u64) | ((self.max_remaining_len as u64) << 32),
        ]
    }

    /// Unpack a 6-word `u64` array into a [`CompactTrieNode`].
    #[inline]
    #[must_use]
    pub const fn from_u64_tuple(t: [u64; 6]) -> Self {
        Self {
            child_mask: [t[0], t[1], t[2], t[3]],
            children_offset: (t[4] & 0xFFFF_FFFF) as u32,
            token_id: (t[4] >> 32) as u32,
            score: f32::from_bits((t[5] & 0xFFFF_FFFF) as u32),
            max_remaining_len: (t[5] >> 32) as u32,
        }
    }
}

impl Default for CompactTrieNode {
    fn default() -> Self {
        Self {
            child_mask: [0; BITMAP_WORDS],
            children_offset: NO_CHILDREN_OFFSET,
            token_id: NO_TOKEN_ID,
            score: 0.0,
            max_remaining_len: 0,
        }
    }
}

impl CompactTrieNode {
    /// Returns the child node index for `byte` if that outgoing transition exists.
    #[inline]
    #[must_use]
    pub const fn child_index(&self, byte: u8) -> Option<usize> {
        let word_idx = (byte >> WORD_SHIFT) as usize;
        let bit_offset = byte & BIT_INDEX_MASK;
        let bit = 1u64 << bit_offset;
        let mask_word = match word_idx {
            WORD_0 => self.child_mask[WORD_0],
            WORD_1 => self.child_mask[WORD_1],
            WORD_2 => self.child_mask[WORD_2],
            _ => self.child_mask[WORD_3],
        };
        if (mask_word & bit) == 0 {
            return None;
        }
        let prior_bits = match word_idx {
            WORD_0 => (self.child_mask[WORD_0] & (bit - 1)).count_ones(),
            WORD_1 => {
                self.child_mask[WORD_0].count_ones()
                    + (self.child_mask[WORD_1] & (bit - 1)).count_ones()
            }
            WORD_2 => {
                self.child_mask[WORD_0].count_ones()
                    + self.child_mask[WORD_1].count_ones()
                    + (self.child_mask[WORD_2] & (bit - 1)).count_ones()
            }
            _ => {
                self.child_mask[WORD_0].count_ones()
                    + self.child_mask[WORD_1].count_ones()
                    + self.child_mask[WORD_2].count_ones()
                    + (self.child_mask[WORD_3] & (bit - 1)).count_ones()
            }
        };
        Some((self.children_offset + prior_bits) as usize)
    }
}

/// Builder node used during offline construction before breadth-first compaction into [`PopcountTrie`].
#[derive(Debug, Default, Clone)]
struct BuilderNode {
    /// Sorted list of `(byte, child_builder_index)` transitions.
    children: Vec<(u8, usize)>,
    /// Token ID if this node terminates a token.
    token_id: u32,
    /// Unigram log-probability score.
    score: f32,
    /// Maximum remaining byte depth in the subtree rooted at this node.
    max_remaining_len: u32,
}

/// Immutable, cache-aligned 256-bit Popcount Byte-Trie.
///
/// Children of every node are laid out contiguously in `nodes` in ascending byte order so
/// transitioning on a byte takes one 64-bit mask check and hardware `popcnt` with zero pointer chasing.
#[derive(Debug, Clone, Default)]
pub struct PopcountTrie {
    /// Flat array of compacted trie nodes; index `0` is always the root node.
    nodes: Vec<CompactTrieNode>,
    /// Number of terminal vocabulary tokens stored in the trie.
    token_count: usize,
}

impl PopcountTrie {
    /// Construct a [`PopcountTrie`] directly from precompiled nodes and token count.
    #[must_use]
    pub const fn from_raw_parts(nodes: Vec<CompactTrieNode>, token_count: usize) -> Self {
        Self { nodes, token_count }
    }

    /// Read-only access to the flat array of compacted trie nodes.
    #[must_use]
    pub fn nodes(&self) -> &[CompactTrieNode] {
        &self.nodes
    }

    /// Return the number of terminal vocabulary tokens in the trie.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    /// Construct a [`PopcountTrie`] from an iterator of `(token_bytes, token_id, score)` entries.
    #[must_use]
    pub fn build<I, B>(entries: I) -> Self
    where
        I: IntoIterator<Item = (B, u32, f32)>,
        B: AsRef<[u8]>,
    {
        let mut builder_nodes = vec![BuilderNode {
            children: Vec::new(),
            token_id: NO_TOKEN_ID,
            score: 0.0,
            max_remaining_len: 0,
        }];
        let mut token_count = 0usize;

        for (bytes_ref, token_id, score) in entries {
            Self::insert_builder_entry(
                &mut builder_nodes,
                &mut token_count,
                bytes_ref.as_ref(),
                token_id,
                score,
            );
        }

        if token_count == 0 {
            return Self {
                nodes: Vec::new(),
                token_count: 0,
            };
        }

        let flat_nodes = Self::flatten_builder_nodes(&builder_nodes);
        Self {
            nodes: flat_nodes,
            token_count,
        }
    }

    fn insert_builder_entry(
        builder_nodes: &mut Vec<BuilderNode>,
        token_count: &mut usize,
        bytes: &[u8],
        token_id: u32,
        score: f32,
    ) {
        if bytes.is_empty() {
            return;
        }
        let mut cur = ROOT_NODE_INDEX;
        let total_len = bytes.len();
        for (depth, &byte) in bytes.iter().enumerate() {
            let remaining = match u32::try_from(total_len.saturating_sub(depth)) {
                Ok(rem) => rem,
                Err(err) => {
                    tracing::debug!("trie remaining length overflowed u32: {err}");
                    break;
                }
            };
            if let Some(node) = builder_nodes.get_mut(cur)
                && remaining > node.max_remaining_len
            {
                node.max_remaining_len = remaining;
            }
            let next_idx = if let Some(node) = builder_nodes.get(cur)
                && let Ok(pos) = node.children.binary_search_by_key(&byte, |&(b, _)| b)
                && let Some(&(_, child_idx)) = node.children.get(pos)
            {
                child_idx
            } else {
                let new_idx = builder_nodes.len();
                builder_nodes.push(BuilderNode {
                    children: Vec::new(),
                    token_id: NO_TOKEN_ID,
                    score: 0.0,
                    max_remaining_len: 0,
                });
                if let Some(node) = builder_nodes.get_mut(cur)
                    && let Err(insert_pos) = node.children.binary_search_by_key(&byte, |&(b, _)| b)
                {
                    node.children.insert(insert_pos, (byte, new_idx));
                }
                new_idx
            };
            cur = next_idx;
        }
        if let Some(leaf) = builder_nodes.get_mut(cur) {
            if leaf.token_id == NO_TOKEN_ID {
                *token_count += 1;
            }
            leaf.token_id = token_id;
            leaf.score = score;
        }
    }

    fn flatten_builder_nodes(builder_nodes: &[BuilderNode]) -> Vec<CompactTrieNode> {
        let mut flat_nodes = vec![CompactTrieNode::default(); builder_nodes.len()];
        let mut queue = Vec::with_capacity(builder_nodes.len());
        queue.push((ROOT_NODE_INDEX, ROOT_NODE_INDEX));
        let mut next_free_slot = 1usize;

        let mut head = 0usize;
        while let Some(&(builder_idx, flat_idx)) = queue.get(head) {
            head += 1;
            let Some(b_node) = builder_nodes.get(builder_idx) else {
                continue;
            };
            let mut mask = [0u64; BITMAP_WORDS];
            let children_offset = if b_node.children.is_empty() {
                NO_CHILDREN_OFFSET
            } else {
                u32::try_from(next_free_slot).unwrap_or_else(|err| {
                    tracing::debug!("trie next_free_slot {next_free_slot} overflowed u32: {err}");
                    NO_CHILDREN_OFFSET
                })
            };

            for &(byte, child_builder_idx) in &b_node.children {
                let word_idx = usize::from(byte >> WORD_SHIFT);
                let bit_offset = byte & BIT_INDEX_MASK;
                if let Some(w) = mask.get_mut(word_idx) {
                    *w |= 1u64 << bit_offset;
                }
                let child_flat_idx = next_free_slot;
                next_free_slot += 1;
                queue.push((child_builder_idx, child_flat_idx));
            }

            if let Some(f_node) = flat_nodes.get_mut(flat_idx) {
                *f_node = CompactTrieNode {
                    child_mask: mask,
                    children_offset,
                    token_id: b_node.token_id,
                    score: b_node.score,
                    max_remaining_len: b_node.max_remaining_len,
                };
            }
        }
        flat_nodes
    }

    /// Returns true if the trie contains zero tokens.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.token_count == 0
    }

    /// Returns the number of terminal vocabulary tokens in the trie.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.token_count
    }

    /// Look up the exact token ID for `bytes` in a single branchless pass ($O(\text{len})$).
    #[inline]
    #[must_use]
    pub fn lookup_exact(&self, bytes: &[u8]) -> Option<u32> {
        self.lookup_exact_with_score(bytes).map(|(id, _)| id)
    }

    /// Look up the exact token ID and verified single-token pre-token flag for `bytes`.
    #[inline]
    #[must_use]
    pub fn lookup_exact_verified(&self, bytes: &[u8]) -> Option<(u32, bool)> {
        self.lookup_exact_with_score(bytes)
            .map(|(id, score)| (id, score > 0.5))
    }

    /// Look up the exact token ID and score for `bytes` in a single branchless pass ($O(\text{len})$).
    #[inline]
    #[must_use]
    pub fn lookup_exact_with_score(&self, bytes: &[u8]) -> Option<(u32, f32)> {
        let mut node = self.nodes.first()?;
        let bytes_len_u32 = match u32::try_from(bytes.len()) {
            Ok(len_u32) => len_u32,
            Err(err) => {
                tracing::debug!("trie lookup bytes.len() overflowed u32: {err}");
                return None;
            }
        };
        if bytes_len_u32 > node.max_remaining_len {
            return None;
        }
        for &byte in bytes {
            let child_idx = node.child_index(byte)?;
            node = self.nodes.get(child_idx)?;
        }
        (node.token_id != NO_TOKEN_ID).then_some((node.token_id, node.score))
    }

    /// Find the longest matching prefix of `bytes`, returning `(matched_byte_len, token_id)`.
    #[inline]
    #[must_use]
    pub fn find_longest_prefix(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let mut node = self.nodes.first()?;
        let mut best: Option<(usize, u32)> = None;
        for (idx, &byte) in bytes.iter().enumerate() {
            let Some(child_idx) = node.child_index(byte) else {
                break;
            };
            let Some(child) = self.nodes.get(child_idx) else {
                break;
            };
            node = child;
            if node.token_id != NO_TOKEN_ID {
                best = Some((idx + 1, node.token_id));
            }
        }
        best
    }

    /// Walk all matching vocabulary prefixes of `bytes` in a single pass, invoking
    /// `callback(prefix_byte_len, token_id, score)` for every terminal node encountered.
    ///
    /// Replaces 64 separate `HashMap` substring lookups per character in `Unigram` Viterbi DP
    /// with a single traversal down the trie.
    #[inline]
    pub fn for_each_prefix(&self, bytes: &[u8], mut callback: impl FnMut(usize, u32, f64)) {
        let Some(mut node) = self.nodes.first() else {
            return;
        };
        for (idx, &byte) in bytes.iter().enumerate() {
            let Some(child_idx) = node.child_index(byte) else {
                break;
            };
            let Some(child) = self.nodes.get(child_idx) else {
                break;
            };
            node = child;
            if node.token_id != NO_TOKEN_ID {
                callback(idx + 1, node.token_id, f64::from(node.score));
            }
            if node.max_remaining_len == 0 {
                break;
            }
        }
    }
}

impl crate::special_tokens::VocabLookup for PopcountTrie {
    #[inline]
    fn get_token_id(&self, token: &str) -> Option<u32> {
        self.lookup_exact(token.as_bytes())
    }
}

/// 3-Byte Positional Bitset Fingerprint (`TeddyPrefilter`) for rapid rejection of false
/// special-token starts (such as `<` in `Vec<u32>` or HTML tags).
#[derive(Debug, Clone)]
pub struct TeddyPrefilter {
    /// 256-bit bitmap of valid bytes at offset `0` of any indexed literal.
    pos0_mask: [u64; BITMAP_WORDS],
    /// 256-bit bitmap of valid bytes at offset `1` of any indexed literal of length `>= 2`.
    pos1_mask: [u64; BITMAP_WORDS],
    /// 256-bit bitmap of valid bytes at offset `2` of any indexed literal of length `>= 3`.
    pos2_mask: [u64; BITMAP_WORDS],
    /// Fast 256-entry lookup table: bit 0 = valid at pos 0, bit 1 = valid at pos 1,
    /// bit 2 = valid at pos 2, bit 3 = valid 1-byte literal, bit 4 = valid 2-byte literal end.
    byte_signature: [u8; 256],
    /// Minimum byte length among all indexed literals.
    min_literal_len: usize,
}

/// Bitflag in `TeddyPrefilter::byte_signature` indicating `byte` can appear at index 0.
const SIG_POS0: u8 = 1 << 0;
/// Bitflag in `TeddyPrefilter::byte_signature` indicating `byte` can appear at index 1.
const SIG_POS1: u8 = 1 << 1;
/// Bitflag in `TeddyPrefilter::byte_signature` indicating `byte` can appear at index 2.
const SIG_POS2: u8 = 1 << 2;
/// Bitflag in `TeddyPrefilter::byte_signature` indicating `byte` is itself a 1-byte literal.
const SIG_SHORT_1: u8 = 1 << 3;
/// Bitflag in `TeddyPrefilter::byte_signature` indicating `byte` ends a 2-byte literal at index 1.
const SIG_SHORT_2: u8 = 1 << 4;

impl Default for TeddyPrefilter {
    fn default() -> Self {
        Self {
            pos0_mask: [0; BITMAP_WORDS],
            pos1_mask: [0; BITMAP_WORDS],
            pos2_mask: [0; BITMAP_WORDS],
            byte_signature: [0; 256],
            min_literal_len: usize::MAX,
        }
    }
}

impl TeddyPrefilter {
    /// Build a 3-byte positional fingerprint filter over the given literal strings.
    #[must_use]
    pub fn new<I, S>(literals: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut filter = Self::default();
        for lit in literals {
            let bytes = lit.as_ref().as_bytes();
            let Some(&b0) = bytes.first() else {
                continue;
            };
            if bytes.len() < filter.min_literal_len {
                filter.min_literal_len = bytes.len();
            }
            Self::set_bit(&mut filter.pos0_mask, b0);
            if let Some(sig) = filter.byte_signature.get_mut(usize::from(b0)) {
                *sig |= SIG_POS0;
                if bytes.len() == 1 {
                    *sig |= SIG_SHORT_1;
                }
            }
            if let Some(&b1) = bytes.get(TEDDY_OFFSET_1) {
                Self::set_bit(&mut filter.pos1_mask, b1);
                if let Some(sig) = filter.byte_signature.get_mut(usize::from(b1)) {
                    *sig |= SIG_POS1;
                    if bytes.len() == 2 {
                        *sig |= SIG_SHORT_2;
                    }
                }
            }
            if let Some(&b2) = bytes.get(TEDDY_OFFSET_2) {
                Self::set_bit(&mut filter.pos2_mask, b2);
                if let Some(sig) = filter.byte_signature.get_mut(usize::from(b2)) {
                    *sig |= SIG_POS2;
                }
            }
        }
        filter
    }

    #[inline]
    fn set_bit(mask: &mut [u64; BITMAP_WORDS], byte: u8) {
        let word_idx = usize::from(byte >> WORD_SHIFT);
        let bit_offset = byte & BIT_INDEX_MASK;
        if let Some(w) = mask.get_mut(word_idx) {
            *w |= 1u64 << bit_offset;
        }
    }

    /// Returns true if `bytes[offset..]` passes the 3-byte positional Teddy signature check.
    #[inline]
    #[must_use]
    pub fn matches_at(&self, bytes: &[u8], offset: usize) -> bool {
        let Some(&b0) = bytes.get(offset) else {
            return false;
        };
        let s0 = match self.byte_signature.get(usize::from(b0)) {
            Some(&val) => val,
            None => 0,
        };
        if (s0 & SIG_POS0) == 0 {
            return false;
        }
        if (s0 & SIG_SHORT_1) != 0 {
            return true;
        }
        let Some(&b1) = bytes.get(offset + TEDDY_OFFSET_1) else {
            return false;
        };
        let s1 = match self.byte_signature.get(usize::from(b1)) {
            Some(&val) => val,
            None => 0,
        };
        if (s1 & SIG_POS1) == 0 {
            return false;
        }
        if (s1 & SIG_SHORT_2) != 0 {
            return true;
        }
        let Some(&b2) = bytes.get(offset + TEDDY_OFFSET_2) else {
            return false;
        };
        let s2 = match self.byte_signature.get(usize::from(b2)) {
            Some(&val) => val,
            None => 0,
        };
        (s2 & SIG_POS2) != 0
    }

    /// Advance `cursor` to the next byte index in `bytes` that matches the 3-byte Teddy signature.
    ///
    /// Processes 8 bytes per loop iteration when scanning normal prose/code without candidate triggers.
    #[inline]
    #[must_use]
    pub fn next_candidate(&self, bytes: &[u8], mut cursor: usize) -> Option<usize> {
        let len = bytes.len();
        if self.min_literal_len == usize::MAX || cursor + self.min_literal_len > len {
            return None;
        }

        // Fast 8-byte unrolled scan rejecting chunks where no byte has `SIG_POS0` set.
        while cursor + SWAR_STEP_BYTES + TEDDY_WINDOW_LEN <= len {
            let Some(window) = bytes.get(cursor..cursor + SWAR_STEP_BYTES) else {
                break;
            };
            let mut hit_any = 0u8;
            for &byte in window {
                let sig = match self.byte_signature.get(usize::from(byte)) {
                    Some(&val) => val,
                    None => 0,
                };
                hit_any |= sig & SIG_POS0;
            }
            if hit_any == 0 {
                cursor += SWAR_STEP_BYTES;
                continue;
            }
            for step in 0..SWAR_STEP_BYTES {
                let pos = cursor + step;
                if self.matches_at(bytes, pos) {
                    return Some(pos);
                }
            }
            cursor += SWAR_STEP_BYTES;
        }

        while cursor + self.min_literal_len <= len {
            if self.matches_at(bytes, cursor) {
                return Some(cursor);
            }
            cursor += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{PopcountTrie, TeddyPrefilter};

    #[test]
    fn test_popcount_trie_exact_and_prefix_lookup() {
        let entries: &[(&[u8], u32, f32)] = &[
            (b"<|im_start|>", 10, -1.0),
            (b"<|im_end|>", 11, -1.5),
            (b"<|vision_start|>", 12, -2.0),
            (b"<|vision", 13, -3.0),
            (b" function", 42, -0.5),
        ];
        let trie = PopcountTrie::build(entries.iter().copied());
        assert_eq!(trie.len(), 5);
        assert_eq!(trie.lookup_exact(b" function"), Some(42));
        assert_eq!(trie.lookup_exact(b" func"), None);
        assert_eq!(
            trie.find_longest_prefix(b"<|vision_start|>rest"),
            Some((16, 12))
        );
        assert_eq!(trie.find_longest_prefix(b"<|vision_other"), Some((8, 13)));

        let mut prefixes = Vec::new();
        trie.for_each_prefix(b"<|vision_start|>", |len, id, _score| {
            prefixes.push((len, id));
        });
        assert_eq!(prefixes, vec![(8, 13), (16, 12)]);
    }

    #[test]
    fn test_teddy_prefilter_rejects_non_matching_angle_brackets() {
        let filter = TeddyPrefilter::new(["<|im_start|>", "<|vision_start|>", "<|image_pad|>"]);
        let code = b"fn foo<T: Clone>(x: Vec<u32>) -> bool { x.len() < 10 && <|image_pad|> }";
        let hit = filter.next_candidate(code, 0);
        assert_eq!(hit, Some(56));
    }
}
