//! Index over the literal "added tokens" that bypass byte-pair and Unigram encoding.
//!
//! Powered by an Aho–Corasick DFA over compressed byte classes (`L68.A.2`, `DESIGN §3.3`):
//! - Alphabet compressed to byte classes occurring in the literal set (typically < 64),
//!   stored as one flat `Vec<u32>` transition table (`states × classes`) plus a match table.
//! - Flat `Vec<u32>` transitions with leftmost-longest match semantics matching `HuggingFace`.
//! - Fronted by a first-byte-set candidate skip scan (`find_first_in_set` via SIMD/SWAR):
//!   text without special tokens skips forward at memory bandwidth and never enters the DFA.
//! - Strongly typed `normalized`, `lstrip`, `rstrip`, and `single_word` properties.

use std::collections::VecDeque;

use flm_simd::bytes::{ByteSet, find_first_in_set};

use crate::config::AddedTokenInfo;

/// Number of all possible 8-bit byte values.
const ALPHABET_SIZE: usize = 256;

/// State index representing the root of the Aho–Corasick automaton.
const ROOT_STATE: usize = 0;

/// State index representing the root of the Aho–Corasick automaton as `u32`.
const ROOT_STATE_U32: u32 = 0;

/// Byte class ID reserved for bytes that do not occur in any registered added token.
const UNMATCHED_CLASS: u8 = 0;

/// Maximum DFA states permitted when decoding a binary `.flmtok` `AddedTokenIndex`.
const MAX_DFA_STATES: usize = 2_097_152;
/// Maximum DFA transition slots (`states * classes`) permitted in a binary `AddedTokenIndex`.
const MAX_DFA_TRANSITIONS: usize = 16_777_216;
/// Maximum DFA match records permitted in a binary `AddedTokenIndex`.
const MAX_DFA_MATCHES: usize = 2_097_152;

/// Bit-set configuring matching and whitespace stripping behavior for an added token.
///
/// The bit constants form the Single Source of Truth (SSOT) for on-disk `.flmtok` serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AddedTokenFlags(u8);

impl AddedTokenFlags {
    /// Bit flag indicating the token is marked special.
    pub const SPECIAL: u8 = 1 << 0;
    /// Bit flag indicating the token content is normalized.
    pub const NORMALIZED: u8 = 1 << 1;
    /// Bit flag indicating leading whitespace before the token should be stripped.
    pub const LSTRIP: u8 = 1 << 2;
    /// Bit flag indicating trailing whitespace after the token should be stripped.
    pub const RSTRIP: u8 = 1 << 3;
    /// Bit flag indicating the token should only match if it forms a single word.
    pub const SINGLE_WORD: u8 = 1 << 4;
    /// Mask of all defined `AddedTokenFlags` bits.
    pub const ALL_BITS: u8 =
        Self::SPECIAL | Self::NORMALIZED | Self::LSTRIP | Self::RSTRIP | Self::SINGLE_WORD;
    /// Empty flag set (`0`).
    pub const EMPTY: Self = Self(0);

    /// Return the raw 8-bit representation of this flag set.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Decode [`AddedTokenFlags`] from a raw `u8`, rejecting unknown bits with [`flm_common::Error::Config`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `bits` sets any bit outside [`Self::ALL_BITS`].
    pub fn try_from_bits(bits: u8) -> flm_common::Result<Self> {
        let unknown = bits & !Self::ALL_BITS;
        if unknown != 0 {
            return Err(flm_common::Error::Config(format!(
                "Invalid AddedTokenFlags bits: 0x{bits:02x} (unknown bits 0x{unknown:02x})"
            )));
        }
        Ok(Self(bits))
    }

    const fn set_bit(self, mask: u8, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | mask)
        } else {
            Self(self.0 & !mask)
        }
    }

    /// Set the `special` flag.
    #[must_use]
    pub const fn with_special(self, enabled: bool) -> Self {
        self.set_bit(Self::SPECIAL, enabled)
    }

    /// Set the `normalized` flag.
    #[must_use]
    pub const fn with_normalized(self, enabled: bool) -> Self {
        self.set_bit(Self::NORMALIZED, enabled)
    }

    /// Set the `lstrip` flag.
    #[must_use]
    pub const fn with_lstrip(self, enabled: bool) -> Self {
        self.set_bit(Self::LSTRIP, enabled)
    }

    /// Set the `rstrip` flag.
    #[must_use]
    pub const fn with_rstrip(self, enabled: bool) -> Self {
        self.set_bit(Self::RSTRIP, enabled)
    }

    /// Set the `single_word` flag.
    #[must_use]
    pub const fn with_single_word(self, enabled: bool) -> Self {
        self.set_bit(Self::SINGLE_WORD, enabled)
    }

    /// Whether the token is marked special.
    #[must_use]
    pub const fn special(self) -> bool {
        (self.0 & Self::SPECIAL) != 0
    }

    /// Whether this token content is normalized.
    #[must_use]
    pub const fn normalized(self) -> bool {
        (self.0 & Self::NORMALIZED) != 0
    }

    /// Whether leading whitespace before the token should be stripped.
    #[must_use]
    pub const fn lstrip(self) -> bool {
        (self.0 & Self::LSTRIP) != 0
    }

    /// Whether trailing whitespace after the token should be stripped.
    #[must_use]
    pub const fn rstrip(self) -> bool {
        (self.0 & Self::RSTRIP) != 0
    }

    /// Whether the token should only match if it forms a single word.
    #[must_use]
    pub const fn single_word(self) -> bool {
        (self.0 & Self::SINGLE_WORD) != 0
    }
}

/// An added token entry with literal content, vocabulary id, and matching flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    /// Literal string content.
    pub content: String,
    /// Vocabulary token ID.
    pub id: u32,
    /// Matching configuration flags.
    pub flags: AddedTokenFlags,
}

impl AddedToken {
    /// Create a new added token with default flags.
    #[must_use]
    pub const fn new(content: String, id: u32) -> Self {
        Self {
            content,
            id,
            flags: AddedTokenFlags::EMPTY,
        }
    }

    /// Create an added token with explicit flags.
    #[must_use]
    pub const fn with_flags(content: String, id: u32, flags: AddedTokenFlags) -> Self {
        Self { content, id, flags }
    }
}

impl From<(String, u32)> for AddedToken {
    fn from((content, id): (String, u32)) -> Self {
        Self::new(content, id)
    }
}

impl From<(&str, u32)> for AddedToken {
    fn from((content, id): (&str, u32)) -> Self {
        Self::new(content.to_owned(), id)
    }
}

impl From<&AddedTokenInfo> for AddedTokenFlags {
    fn from(info: &AddedTokenInfo) -> Self {
        info.flags
    }
}

impl From<AddedTokenInfo> for AddedToken {
    fn from(info: AddedTokenInfo) -> Self {
        let flags = AddedTokenFlags::from(&info);
        Self {
            content: info.content,
            id: info.id,
            flags,
        }
    }
}

impl From<&AddedTokenInfo> for AddedToken {
    fn from(info: &AddedTokenInfo) -> Self {
        Self {
            content: info.content.clone(),
            id: info.id,
            flags: AddedTokenFlags::from(info),
        }
    }
}

/// A literal found inside an input string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddedTokenMatch {
    /// Byte offset where the literal starts.
    pub start: usize,
    /// Byte offset one past the end of the literal.
    pub end: usize,
    /// Vocabulary id of the literal.
    pub id: u32,
}

/// Internal match metadata associated with a DFA state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TokenMatchInfo {
    /// Vocabulary token ID.
    pub(crate) id: u32,
    /// Byte length of the matched pattern.
    pub(crate) len: usize,
    /// Priority (index in definition order; smaller = higher priority).
    pub(crate) priority: u32,
    /// Matching configuration flags.
    pub(crate) flags: AddedTokenFlags,
    /// Next match ending at this state (shorter suffix match), if any.
    pub(crate) next: Option<Box<Self>>,
}

impl TokenMatchInfo {
    fn insert_by_priority(&mut self, candidate: Self) {
        if candidate.priority < self.priority {
            let old = std::mem::replace(self, candidate);
            self.next = Some(Box::new(old));
        } else if let Some(ref mut next) = self.next {
            next.insert_by_priority(candidate);
        } else {
            self.next = Some(Box::new(candidate));
        }
    }

    fn append_suffix_match(&mut self, suffix: Self) {
        if self.len == suffix.len && self.id == suffix.id {
            return;
        }
        if let Some(ref mut next) = self.next {
            next.append_suffix_match(suffix);
        } else {
            self.next = Some(Box::new(suffix));
        }
    }
}

/// Node used while building the trie prior to Aho–Corasick flattening.
struct TrieBuildNode {
    children: Vec<u32>,
    match_info: Option<TokenMatchInfo>,
}

/// Added tokens indexed by an Aho–Corasick DFA over compressed byte classes.
#[derive(Debug, Clone)]
pub struct AddedTokenIndex {
    /// 256-bit set of the first bytes of all registered literals for SIMD/SWAR skip scanning.
    first_bytes: ByteSet,
    /// Mapping from byte value (0..=255) to compressed byte class index.
    byte_to_class: [u8; ALPHABET_SIZE],
    /// Number of active byte classes (class 0 = non-matching bytes; classes 1..N = literal bytes).
    num_classes: usize,
    /// Number of states in the automaton.
    num_states: usize,
    /// Flat transition table: state × `num_classes` -> `next_state`.
    transitions: Vec<u32>,
    /// Match table indexed by state.
    matches: Vec<Option<TokenMatchInfo>>,
    /// Maximum byte length of any registered token.
    max_token_len: usize,
}

impl Default for AddedTokenIndex {
    fn default() -> Self {
        Self {
            first_bytes: ByteSet::EMPTY,
            byte_to_class: [UNMATCHED_CLASS; ALPHABET_SIZE],
            num_classes: 0,
            num_states: 0,
            transitions: Vec::new(),
            matches: Vec::new(),
            max_token_len: 0,
        }
    }
}

impl AddedTokenIndex {
    /// Build an index over items convertible to [`AddedToken`].
    ///
    /// Empty literals are dropped: they would match everywhere and consume nothing.
    #[must_use]
    pub fn new<T: Into<AddedToken>>(tokens: impl IntoIterator<Item = T>) -> Self {
        Self::from_added_tokens(tokens)
    }

    /// Build an index over [`AddedToken`] items.
    #[must_use]
    pub fn from_added_tokens<T: Into<AddedToken>>(tokens: impl IntoIterator<Item = T>) -> Self {
        let non_empty: Vec<AddedToken> = tokens
            .into_iter()
            .map(Into::into)
            .filter(|t| !t.content.is_empty())
            .collect();
        if non_empty.is_empty() {
            return Self::default();
        }

        let (first_bytes, byte_to_class, num_classes, max_token_len) =
            Self::compute_byte_classes(&non_empty);
        let mut trie_nodes = Self::build_trie_nodes(non_empty, &byte_to_class, num_classes);
        let num_states = trie_nodes.len();
        let transitions = Self::build_aho_corasick_dfa(&mut trie_nodes, num_classes);
        let matches = trie_nodes.into_iter().map(|n| n.match_info).collect();

        Self {
            first_bytes,
            byte_to_class,
            num_classes,
            num_states,
            transitions,
            matches,
            max_token_len,
        }
    }

    fn compute_byte_classes(
        non_empty: &[AddedToken],
    ) -> (ByteSet, [u8; ALPHABET_SIZE], usize, usize) {
        let mut byte_seen = [false; ALPHABET_SIZE];
        let mut first_bytes_vec = Vec::with_capacity(non_empty.len());
        let mut max_token_len = 0;

        for token in non_empty {
            let bytes = token.content.as_bytes();
            max_token_len = max_token_len.max(bytes.len());
            if let Some(&first) = bytes.first() {
                first_bytes_vec.push(first);
            }
            for &b in bytes {
                if let Some(seen_slot) = byte_seen.get_mut(usize::from(b)) {
                    *seen_slot = true;
                }
            }
        }

        let first_bytes = ByteSet::new(&first_bytes_vec);
        let mut byte_to_class = [UNMATCHED_CLASS; ALPHABET_SIZE];
        let mut next_class = 1u8;
        for (b, &seen) in byte_seen.iter().enumerate() {
            if seen && let Some(class_slot) = byte_to_class.get_mut(b) {
                *class_slot = next_class;
                next_class = next_class.saturating_add(1);
            }
        }
        (
            first_bytes,
            byte_to_class,
            usize::from(next_class),
            max_token_len,
        )
    }

    fn build_trie_nodes(
        non_empty: Vec<AddedToken>,
        byte_to_class: &[u8; ALPHABET_SIZE],
        num_classes: usize,
    ) -> Vec<TrieBuildNode> {
        let mut trie_nodes: Vec<TrieBuildNode> = vec![TrieBuildNode {
            children: vec![0; num_classes],
            match_info: None,
        }];

        for (priority, token) in non_empty.into_iter().enumerate() {
            let bytes = token.content.as_bytes();
            let mut curr = ROOT_STATE;
            for &b in bytes {
                let cls = usize::from(match byte_to_class.get(usize::from(b)) {
                    Some(&val) => val,
                    None => 0,
                });
                let next = match trie_nodes.get(curr).and_then(|n| n.children.get(cls)) {
                    Some(&val) => val,
                    None => 0,
                };
                if next == 0 {
                    let Ok(new_state) = u32::try_from(trie_nodes.len()) else {
                        break;
                    };
                    if let Some(target) = trie_nodes
                        .get_mut(curr)
                        .and_then(|n| n.children.get_mut(cls))
                    {
                        *target = new_state;
                    }
                    trie_nodes.push(TrieBuildNode {
                        children: vec![0; num_classes],
                        match_info: None,
                    });
                    curr = new_state as usize;
                } else {
                    curr = next as usize;
                }
            }

            let candidate = TokenMatchInfo {
                id: token.id,
                len: bytes.len(),
                priority: match u32::try_from(priority).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                flags: token.flags,
                next: None,
            };

            if let Some(node) = trie_nodes.get_mut(curr) {
                if let Some(existing) = &mut node.match_info {
                    existing.insert_by_priority(candidate);
                } else {
                    node.match_info = Some(candidate);
                }
            }
        }

        trie_nodes
    }

    fn build_aho_corasick_dfa(trie_nodes: &mut [TrieBuildNode], num_classes: usize) -> Vec<u32> {
        let num_states = trie_nodes.len();
        let mut fail = vec![0u32; num_states];
        let mut transitions = vec![0u32; num_states.saturating_mul(num_classes)];
        let mut queue = VecDeque::new();

        for c in 0..num_classes {
            let v = match trie_nodes.get(ROOT_STATE).and_then(|n| n.children.get(c)) {
                Some(&val) => val,
                None => 0,
            };
            let root_offset = ROOT_STATE.saturating_mul(num_classes).saturating_add(c);
            if v != 0 {
                if let Some(t) = transitions.get_mut(root_offset) {
                    *t = v;
                }
                if let Some(f) = fail.get_mut(v as usize) {
                    *f = ROOT_STATE_U32;
                }
                queue.push_back(v);
            } else if let Some(t) = transitions.get_mut(root_offset) {
                *t = ROOT_STATE_U32;
            }
        }

        while let Some(u) = queue.pop_front() {
            let u_idx = u as usize;
            let u_fail = (match fail.get(u_idx) {
                Some(&val) => val,
                None => 0,
            }) as usize;

            for c in 0..num_classes {
                let v = match trie_nodes.get(u_idx).and_then(|node| node.children.get(c)) {
                    Some(&val) => val,
                    None => 0,
                };
                let u_offset = u_idx.saturating_mul(num_classes).saturating_add(c);
                let fail_offset = u_fail.saturating_mul(num_classes).saturating_add(c);
                let fail_target = match transitions.get(fail_offset) {
                    Some(&val) => val,
                    None => 0,
                };

                if v != 0 {
                    let v_idx = v as usize;
                    if let Some(f) = fail.get_mut(v_idx) {
                        *f = fail_target;
                    }
                    if let Some(t) = transitions.get_mut(u_offset) {
                        *t = v;
                    }
                    let fail_match = trie_nodes
                        .get(fail_target as usize)
                        .and_then(|n| n.match_info.clone());
                    if let Some(fm) = fail_match
                        && let Some(node) = trie_nodes.get_mut(v_idx)
                    {
                        if let Some(curr_m) = &mut node.match_info {
                            curr_m.append_suffix_match(fm);
                        } else {
                            node.match_info = Some(fm);
                        }
                    }
                    queue.push_back(v);
                } else if let Some(t) = transitions.get_mut(u_offset) {
                    *t = fail_target;
                }
            }
        }

        transitions
    }

    /// Whether the index holds no literals.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.num_states <= 1
    }

    /// Return the flat Aho-Corasick DFA transition table (`num_states * num_classes` `u32` entries, `L85.B.5`).
    #[inline]
    #[must_use]
    pub fn transitions(&self) -> &[u32] {
        &self.transitions
    }

    /// Return the number of DFA states in this index (`L85.B.5`).
    #[inline]
    #[must_use]
    pub const fn num_states(&self) -> usize {
        self.num_states
    }

    /// Return the number of compressed byte classes in this index (`L85.B.5`).
    #[inline]
    #[must_use]
    pub const fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Serialize the flat Aho-Corasick DFA transition table (`Vec<u32>`) and match table into a binary section (`L85.B.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if state or transition counts overflow `u32`.
    pub fn to_binary_section(&self) -> flm_common::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(308 + self.transitions.len() * 4);
        let mut first_mask = [0u8; 32];
        for b in 0..=255u8 {
            if self.first_bytes.contains(b)
                && let Some(mask_slot) = first_mask.get_mut(usize::from(b >> 3))
            {
                *mask_slot |= 1u8 << (b & 7);
            }
        }
        out.extend_from_slice(&first_mask);
        out.extend_from_slice(&self.byte_to_class);

        let num_classes_u32 = u32::try_from(self.num_classes)
            .map_err(|e| flm_common::Error::Config(format!("num_classes exceeds u32: {e}")))?;
        let num_states_u32 = u32::try_from(self.num_states)
            .map_err(|e| flm_common::Error::Config(format!("num_states exceeds u32: {e}")))?;
        let max_token_len_u32 = u32::try_from(self.max_token_len)
            .map_err(|e| flm_common::Error::Config(format!("max_token_len exceeds u32: {e}")))?;
        let transitions_len_u32 = u32::try_from(self.transitions.len())
            .map_err(|e| flm_common::Error::Config(format!("transitions len exceeds u32: {e}")))?;

        out.extend_from_slice(&num_classes_u32.to_le_bytes());
        out.extend_from_slice(&num_states_u32.to_le_bytes());
        out.extend_from_slice(&max_token_len_u32.to_le_bytes());
        out.extend_from_slice(&transitions_len_u32.to_le_bytes());
        for &t in &self.transitions {
            out.extend_from_slice(&t.to_le_bytes());
        }

        let mut match_records = Vec::new();
        for (state_idx, opt_match) in self.matches.iter().enumerate() {
            let state_u32 = u32::try_from(state_idx)
                .map_err(|e| flm_common::Error::Config(format!("state_idx exceeds u32: {e}")))?;
            let mut cursor = opt_match.as_ref();
            while let Some(m) = cursor {
                let len_u32 = u32::try_from(m.len).map_err(|e| {
                    flm_common::Error::Config(format!("match len exceeds u32: {e}"))
                })?;
                match_records.push((state_u32, m.id, len_u32, m.priority, m.flags.bits()));
                cursor = m.next.as_deref();
            }
        }

        let match_count_u32 = u32::try_from(match_records.len()).map_err(|e| {
            flm_common::Error::Config(format!("match_records len exceeds u32: {e}"))
        })?;
        out.extend_from_slice(&match_count_u32.to_le_bytes());
        for (state_u32, id, len_u32, priority, flags_byte) in match_records {
            out.extend_from_slice(&state_u32.to_le_bytes());
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&len_u32.to_le_bytes());
            out.extend_from_slice(&priority.to_le_bytes());
            out.push(flags_byte);
        }
        Ok(out)
    }

    /// Deserialize an [`AddedTokenIndex`] directly from a precompiled `.flmtok` binary section
    /// without rebuilding the trie or running BFS failure-link construction (`L85.B.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `bytes` is truncated or inconsistent.
    pub fn from_binary_section(bytes: &[u8]) -> flm_common::Result<Self> {
        const FIXED_PREFIX: usize = 32 + ALPHABET_SIZE + 16;
        if bytes.len() < FIXED_PREFIX {
            return Err(flm_common::Error::Config(
                "Truncated AddedTokenIndex binary DFA header".to_owned(),
            ));
        }
        let mut first_bytes_vec = Vec::new();
        for b in 0..=255u8 {
            if let Some(&mask_byte) = bytes.get(usize::from(b >> 3))
                && (mask_byte & (1u8 << (b & 7))) != 0
            {
                first_bytes_vec.push(b);
            }
        }
        let first_bytes = ByteSet::new(&first_bytes_vec);

        let mut byte_to_class = [UNMATCHED_CLASS; ALPHABET_SIZE];
        let class_slice = bytes.get(32..32 + ALPHABET_SIZE).ok_or_else(|| {
            flm_common::Error::Config("Truncated DFA byte_to_class table".to_owned())
        })?;
        byte_to_class.copy_from_slice(class_slice);

        let meta_off = 32 + ALPHABET_SIZE;
        let num_classes = Self::read_binary_u32(bytes, meta_off)? as usize;
        let num_states = Self::read_binary_u32(bytes, meta_off + 4)? as usize;
        let max_token_len = Self::read_binary_u32(bytes, meta_off + 8)? as usize;
        let transitions_len = Self::read_binary_u32(bytes, meta_off + 12)? as usize;

        if num_classes == 0 || num_classes > ALPHABET_SIZE {
            return Err(flm_common::Error::Config(format!(
                "Invalid DFA num_classes: {num_classes} (expected 1..={ALPHABET_SIZE})"
            )));
        }
        if num_states == 0 || num_states > MAX_DFA_STATES {
            return Err(flm_common::Error::Config(format!(
                "Invalid DFA num_states: {num_states} (expected 1..={MAX_DFA_STATES})"
            )));
        }
        if transitions_len > MAX_DFA_TRANSITIONS
            || transitions_len != num_states.saturating_mul(num_classes)
        {
            return Err(flm_common::Error::Config(format!(
                "Invalid DFA transition table size: {transitions_len} != {num_states} * {num_classes}"
            )));
        }

        let trans_start = FIXED_PREFIX;
        let trans_bytes = transitions_len.checked_mul(4).ok_or_else(|| {
            flm_common::Error::Config("DFA transitions byte size overflow".to_owned())
        })?;
        let trans_end = trans_start.checked_add(trans_bytes).ok_or_else(|| {
            flm_common::Error::Config("DFA transitions end offset overflow".to_owned())
        })?;
        if bytes.len() < trans_end {
            return Err(flm_common::Error::Config(
                "Truncated DFA transitions array".to_owned(),
            ));
        }
        let trans_slice = bytes.get(trans_start..trans_end).ok_or_else(|| {
            flm_common::Error::Config("Truncated DFA transitions array".to_owned())
        })?;

        let mut transitions = Vec::with_capacity(transitions_len);
        for &chunk in trans_slice.as_chunks::<4>().0 {
            transitions.push(u32::from_le_bytes(chunk));
        }

        let match_count = Self::read_binary_u32(bytes, trans_end)? as usize;
        if match_count > MAX_DFA_MATCHES {
            return Err(flm_common::Error::Config(format!(
                "DFA match_count {match_count} exceeds maximum {MAX_DFA_MATCHES}"
            )));
        }
        let matches_start = trans_end
            .checked_add(4)
            .ok_or_else(|| flm_common::Error::Config("DFA matches offset overflow".to_owned()))?;
        let matches_bytes = match_count.checked_mul(17).ok_or_else(|| {
            flm_common::Error::Config("DFA matches byte length overflow".to_owned())
        })?;
        let matches_end = matches_start.checked_add(matches_bytes).ok_or_else(|| {
            flm_common::Error::Config("DFA matches end offset overflow".to_owned())
        })?;
        if bytes.len() < matches_end {
            return Err(flm_common::Error::Config(
                "Truncated DFA match records array".to_owned(),
            ));
        }
        let matches = Self::decode_binary_matches(bytes, matches_start, num_states, match_count)?;

        Ok(Self {
            first_bytes,
            byte_to_class,
            num_classes,
            num_states,
            transitions,
            matches,
            max_token_len,
        })
    }

    fn read_binary_u32(bytes: &[u8], off: usize) -> flm_common::Result<u32> {
        let end = off
            .checked_add(4)
            .ok_or_else(|| flm_common::Error::Config(format!("DFA offset overflow at {off}")))?;
        let &[b0, b1, b2, b3] = bytes.get(off..end).ok_or_else(|| {
            flm_common::Error::Config(format!("Truncated DFA section at offset {off}"))
        })?
        else {
            return Err(flm_common::Error::Config(format!(
                "Truncated DFA section at offset {off}"
            )));
        };
        Ok(u32::from_le_bytes([b0, b1, b2, b3]))
    }

    fn decode_binary_matches(
        bytes: &[u8],
        mut cursor: usize,
        num_states: usize,
        match_count: usize,
    ) -> flm_common::Result<Vec<Option<TokenMatchInfo>>> {
        let mut matches: Vec<Option<TokenMatchInfo>> = vec![None; num_states];
        for _ in 0..match_count {
            let state_idx = Self::read_binary_u32(bytes, cursor)? as usize;
            let id = Self::read_binary_u32(bytes, cursor + 4)?;
            let len = Self::read_binary_u32(bytes, cursor + 8)? as usize;
            let priority = Self::read_binary_u32(bytes, cursor + 12)?;
            let flags_byte = *bytes.get(cursor + 16).ok_or_else(|| {
                flm_common::Error::Config("Truncated DFA match flags byte".to_owned())
            })?;
            cursor = cursor.saturating_add(17);

            if len == 0 {
                return Err(flm_common::Error::Config(
                    "DFA match token length must be non-zero".to_owned(),
                ));
            }
            if state_idx >= num_states {
                return Err(flm_common::Error::Config(format!(
                    "DFA match state_idx {state_idx} out of bounds ({num_states})"
                )));
            }
            let info = TokenMatchInfo {
                id,
                len,
                priority,
                flags: AddedTokenFlags::try_from_bits(flags_byte)?,
                next: None,
            };
            if let Some(slot) = matches.get_mut(state_idx) {
                if let Some(existing) = slot {
                    existing.append_suffix_match(info);
                } else {
                    *slot = Some(info);
                }
            }
        }
        Ok(matches)
    }

    /// Find the first literal occurring at or after byte offset `from`.
    ///
    /// Fronted by [`find_first_in_set`] to skip directly over spans lacking added-token start bytes,
    /// then resolves the leftmost-longest match through the flat transition DFA.
    #[inline]
    #[must_use]
    pub fn find_from(&self, text: &str, from: usize) -> Option<AddedTokenMatch> {
        if self.is_empty() || from >= text.len() {
            return None;
        }
        let bytes = text.as_bytes();
        let mut cursor = from;

        while cursor < bytes.len() {
            // SIMD candidate skipping: text without special tokens costs one vector compare per 32 bytes
            let tail_bytes = bytes.get(cursor..)?;
            let offset = find_first_in_set(tail_bytes, &self.first_bytes)?;
            cursor = cursor.saturating_add(offset);

            if let Some((match_start, match_end, m)) = self.walk_dfa_from(text, bytes, cursor) {
                let (final_start, final_end) =
                    Self::apply_strip_flags(text, from, match_start, match_end, m.flags);
                if final_end > final_start {
                    return Some(AddedTokenMatch {
                        start: final_start,
                        end: final_end,
                        id: m.id,
                    });
                }
            }

            cursor = cursor.saturating_add(1);
        }

        None
    }

    fn walk_dfa_from<'a>(
        &'a self,
        text: &str,
        bytes: &[u8],
        cursor: usize,
    ) -> Option<(usize, usize, &'a TokenMatchInfo)> {
        let mut state = ROOT_STATE;
        let mut best_match: Option<(usize, usize, &'a TokenMatchInfo)> = None;
        let mut step = cursor;

        while let Some(&byte) = bytes.get(step) {
            let class = usize::from(match self.byte_to_class.get(usize::from(byte)) {
                Some(&val) => val,
                None => 0,
            });
            let transition_idx = state.saturating_mul(self.num_classes).saturating_add(class);
            let next_state = self
                .transitions
                .get(transition_idx)
                .copied()
                .unwrap_or(ROOT_STATE_U32) as usize;

            if next_state == ROOT_STATE {
                break;
            }
            state = next_state;

            if let Some(Some(match_info)) = self.matches.get(state) {
                Self::update_best_match(text, step, match_info, &mut best_match);
            }

            if let Some((prev_start, _, _)) = best_match
                && step.saturating_sub(prev_start) >= self.max_token_len
            {
                break;
            }

            step = step.saturating_add(1);
        }

        best_match
    }

    fn update_best_match<'a>(
        text: &str,
        step: usize,
        match_info: &'a TokenMatchInfo,
        best_match: &mut Option<(usize, usize, &'a TokenMatchInfo)>,
    ) {
        let mut curr_m = Some(match_info);
        while let Some(m) = curr_m {
            let match_start = (step.saturating_add(1)).saturating_sub(m.len);
            let match_end = step.saturating_add(1);

            if !m.flags.single_word() || Self::check_single_word(text, match_start, match_end) {
                match *best_match {
                    None => {
                        *best_match = Some((match_start, match_end, m));
                    }
                    Some((prev_start, prev_end, prev_m)) => {
                        if match_start < prev_start
                            || (match_start == prev_start
                                && (match_end > prev_end
                                    || (match_end == prev_end && m.priority < prev_m.priority)))
                        {
                            *best_match = Some((match_start, match_end, m));
                        }
                    }
                }
                break;
            }
            curr_m = m.next.as_deref();
        }
    }

    fn apply_strip_flags(
        text: &str,
        from: usize,
        match_start: usize,
        match_end: usize,
        flags: AddedTokenFlags,
    ) -> (usize, usize) {
        let mut final_start = match_start;
        if flags.lstrip() {
            while final_start > from {
                if let Some(prev_char) = text.get(..final_start).and_then(|s| s.chars().next_back())
                    && prev_char.is_whitespace()
                {
                    final_start = final_start.saturating_sub(prev_char.len_utf8());
                    continue;
                }
                break;
            }
        }

        let mut final_end = match_end;
        if flags.rstrip() {
            while final_end < text.len() {
                if let Some(next_char) = text.get(final_end..).and_then(|s| s.chars().next())
                    && next_char.is_whitespace()
                {
                    final_end = final_end.saturating_add(next_char.len_utf8());
                    continue;
                }
                break;
            }
        }

        (final_start, final_end)
    }

    /// Check whether a match span satisfies the single-word boundary constraint.
    fn check_single_word(text: &str, start: usize, end: usize) -> bool {
        let is_word_char = |c: char| c.is_alphanumeric() || c == '_';
        if start > 0
            && let Some(prev_char) = text.get(..start).and_then(|s| s.chars().next_back())
            && is_word_char(prev_char)
        {
            return false;
        }
        if end < text.len()
            && let Some(next_char) = text.get(end..).and_then(|s| s.chars().next())
            && is_word_char(next_char)
        {
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(tokens: &[(&str, u32)]) -> AddedTokenIndex {
        AddedTokenIndex::new(tokens.iter().map(|&(text, id)| (text.to_owned(), id)))
    }

    #[test]
    fn test_empty_index_never_matches() {
        assert!(index(&[]).is_empty());
        assert_eq!(index(&[]).find_from("<|endoftext|>", 0), None);
    }

    #[test]
    fn test_finds_literal_and_reports_its_range() {
        let idx = index(&[("<|eos|>", 7)]);
        assert_eq!(
            idx.find_from("ab<|eos|>cd", 0),
            Some(AddedTokenMatch {
                start: 2,
                end: 9,
                id: 7
            })
        );
    }

    #[test]
    fn test_search_starts_at_the_requested_offset() {
        let idx = index(&[("<a>", 1)]);
        assert_eq!(idx.find_from("<a><a>", 1).map(|m| m.start), Some(3));
    }

    #[test]
    fn test_longest_literal_wins_over_its_own_prefix() {
        let idx = index(&[("<tool>", 1), ("<tool_call>", 2)]);
        assert_eq!(idx.find_from("<tool_call>", 0).map(|m| m.id), Some(2));
    }

    #[test]
    fn test_empty_literal_is_rejected() {
        let idx = index(&[("", 1), ("<a>", 2)]);
        assert_eq!(idx.find_from("x", 0), None);
        assert_eq!(idx.find_from("<a>", 0).map(|m| m.id), Some(2));
    }

    #[test]
    fn test_multibyte_text_does_not_split_characters() {
        let idx = index(&[("<a>", 1)]);
        assert_eq!(idx.find_from("日本語<a>", 0).map(|m| m.start), Some(9));
    }

    #[test]
    fn test_leftmost_selection_over_later_match() {
        let idx = index(&[("ab", 1), ("bc", 2)]);
        assert_eq!(idx.find_from("abc", 0).map(|m| m.id), Some(1));
    }

    #[test]
    fn test_single_word_boundary_constraint() {
        let flags = AddedTokenFlags::EMPTY.with_single_word(true);
        let tokens = vec![AddedToken::with_flags("tool".to_owned(), 42, flags)];
        let idx = AddedTokenIndex::from_added_tokens(tokens);

        assert_eq!(idx.find_from("mytool", 0), None);
        assert_eq!(idx.find_from("tooling", 0), None);
        assert_eq!(idx.find_from("my_tool", 0), None);
        assert_eq!(
            idx.find_from("use tool now", 0),
            Some(AddedTokenMatch {
                start: 4,
                end: 8,
                id: 42
            })
        );
        assert_eq!(
            idx.find_from("tool", 0),
            Some(AddedTokenMatch {
                start: 0,
                end: 4,
                id: 42
            })
        );
    }

    #[test]
    fn test_lstrip_and_rstrip_whitespace_handling() {
        let flags = AddedTokenFlags::EMPTY
            .with_special(true)
            .with_lstrip(true)
            .with_rstrip(true);
        let tokens = vec![AddedToken::with_flags("<tag>".to_owned(), 10, flags)];
        let idx = AddedTokenIndex::from_added_tokens(tokens);

        let res = idx.find_from("hello   <tag>   world", 0);
        assert_eq!(
            res,
            Some(AddedTokenMatch {
                start: 5,
                end: 16,
                id: 10
            })
        );
    }

    #[test]
    fn test_added_token_flags_bits_and_try_from_bits() {
        let flags = AddedTokenFlags::EMPTY
            .with_special(true)
            .with_normalized(true)
            .with_single_word(true);
        assert_eq!(
            flags.bits(),
            AddedTokenFlags::SPECIAL | AddedTokenFlags::NORMALIZED | AddedTokenFlags::SINGLE_WORD
        );
        assert_eq!(
            AddedTokenFlags::try_from_bits(flags.bits()).expect("valid bits"),
            flags
        );
        assert!(matches!(AddedTokenFlags::try_from_bits(0x20), Err(_err)));
        assert!(matches!(AddedTokenFlags::try_from_bits(0x80), Err(_err)));
    }
}
