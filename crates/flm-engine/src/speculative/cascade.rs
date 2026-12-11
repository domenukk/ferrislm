//! Unified 3-tier Speculative Cascade Drafter (`L120.C.1`, `L137.D.1`).
//!
//! Coordinates `PromptLookup` -> `MtpDrafter` -> `DFlash`/`DSpark`/`ExternalModel`,
//! persistent [`StaticNgramCache`], and 3-tier [`NgramCascadeDrafter`] (`context -> dynamic -> static`).

use std::{collections::HashMap, path::Path};

use flm_common::{Error, Result};

pub use crate::speculative::drafters::{
    DEFAULT_EXTERNAL_DRAFT_K, DEFAULT_EXTERNAL_DRAFT_MIN, DEFAULT_EXTERNAL_DRAFT_P_MIN,
    ExternalDraftConfig, ExternalModelDrafter, compute_tokenizer_digest, tokenizer_digest,
    verify_tokenizer_digest,
};
use crate::speculative::{Drafter, MtpDrafter, NgramSessionCache, PromptLookupDrafter};

/// Minimum n-gram suffix match length (`>= 3` tokens) required for Tier-0 `PromptLookup` to preempt neural drafters (`L120.C.1`).
pub const DEFAULT_PROMPT_LOOKUP_MIN_MATCH_LEN: usize = 3;

/// Magic header bytes for serialized [`StaticNgramCache`] files (`"FLMNGRM1"`).
pub const STATIC_NGRAM_MAGIC: [u8; 8] = *b"FLMNGRM1";

/// Binary format version for [`StaticNgramCache`] files (`1`).
pub const STATIC_NGRAM_VERSION: u32 = 1;

/// Sentinel token ID padding unused leading slots in 2-gram and 3-gram [`StaticNgramEntry::key`] arrays.
pub const STATIC_NGRAM_PAD_TOKEN: u32 = u32::MAX;

/// Default open-addressed hash table capacity for [`StaticNgramCache`] (`4,096` slots).
pub const DEFAULT_STATIC_NGRAM_CAPACITY: usize = 4096;

/// Hard upper bound on [`StaticNgramCache`] bucket count (`4,194,304` slots = `96 MiB` max)
/// to reject malformed `.flmngrm` headers requesting multi-GiB allocations.
pub const MAX_STATIC_NGRAM_CAPACITY: usize = 1 << 22;

/// Maximum linear probe distance in [`StaticNgramCache`].
const MAX_STATIC_NGRAM_PROBE: usize = 64;

/// Speculative drafting tier selected by [`SpeculativeCascadeDrafter`] (`L120.C.1`, `L137.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeTier {
    /// Tier-0 zero-weight prompt / n-gram lookup (`PromptLookupDrafter` + `NgramSessionCache` + `StaticNgramCache`).
    PromptLookup,
    /// Tier-1 checkpoint-native Multi-Token Prediction (`MtpDrafter` + `MtpModule`, $D \in \{1, 2\}$).
    Mtp,
    /// Tier-2 single-pass parallel block-diffusion sidecar (`DFlashV1` / `DFlashV2`).
    DFlash,
    /// Tier-2 single-pass parallel block-diffusion sidecar with `DSparkMarkovSelector` lattice DP.
    DSpark,
    /// External smaller draft model (`ExternalModelDrafter`, `--draft <model>`).
    ExternalModel,
}

/// Output of a single [`SpeculativeCascadeDrafter::draft_with_tier_report`] invocation (`L120.C.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeDraftResult {
    /// Active tier that produced the candidate continuation tokens.
    pub tier_used: SpeculativeTier,
    /// Proposed continuation tokens (truncated to `max_k` and confidence threshold).
    pub tokens: Vec<u32>,
    /// Per-position confidence estimates in `[0.0, 1.0]`.
    pub confidences: Vec<f32>,
}

/// Open-addressed entry in [`StaticNgramCache`] mapping `[u32; 4] -> (next_token, count)` (`L137.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticNgramEntry {
    /// 4-token key (`[PAD, PAD, t0, t1]` for 2-gram, `[PAD, t0, t1, t2]` for 3-gram, `[t0, t1, t2, t3]` for 4-gram).
    pub key: [u32; 4],
    /// Modal continuation token ID following `key`.
    pub next_token: u32,
    /// Observation count in the offline corpus (`0` denotes an empty bucket).
    pub count: u32,
}

impl Default for StaticNgramEntry {
    fn default() -> Self {
        Self {
            key: [STATIC_NGRAM_PAD_TOKEN; 4],
            next_token: STATIC_NGRAM_PAD_TOKEN,
            count: 0,
        }
    }
}

#[inline]
const fn hash_ngram_key(key: [u32; 4]) -> usize {
    let mut h = (key[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (key[1] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (key[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (key[3] as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    // Key hash is masked to table capacity (`capacity - 1`).
    (h & 0x7FFF_FFFF) as usize
}

/// Persistent open-addressed static corpus n-gram cache (`[u32; 4] -> (next_token, count)`) (`L137.D.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticNgramCache {
    entries: Vec<StaticNgramEntry>,
    capacity: usize,
    populated_entries: usize,
    min_hit_count: u32,
    tokenizer_hash: u64,
}

impl Default for StaticNgramCache {
    fn default() -> Self {
        Self::new(DEFAULT_STATIC_NGRAM_CAPACITY)
    }
}

impl StaticNgramCache {
    /// Allocate a new empty [`StaticNgramCache`] with power-of-two capacity (`64..=MAX_STATIC_NGRAM_CAPACITY`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity
            .clamp(64, MAX_STATIC_NGRAM_CAPACITY)
            .checked_next_power_of_two()
            .map_or(MAX_STATIC_NGRAM_CAPACITY, |p| {
                p.min(MAX_STATIC_NGRAM_CAPACITY)
            });
        Self {
            entries: vec![StaticNgramEntry::default(); cap],
            capacity: cap,
            populated_entries: 0,
            min_hit_count: 1,
            tokenizer_hash: 0,
        }
    }

    fn checked_serialized_capacity(raw_cap: u32) -> Result<usize> {
        let requested = raw_cap as usize;
        if requested > MAX_STATIC_NGRAM_CAPACITY {
            return Err(Error::Config(format!(
                "StaticNgramCache capacity {requested} exceeds maximum {MAX_STATIC_NGRAM_CAPACITY}"
            )));
        }
        let pow2 = requested
            .max(64)
            .checked_next_power_of_two()
            .filter(|&p| p <= MAX_STATIC_NGRAM_CAPACITY)
            .ok_or_else(|| {
                Error::Config(format!(
                    "StaticNgramCache capacity {requested} overflows maximum {MAX_STATIC_NGRAM_CAPACITY}"
                ))
            })?;
        Ok(pow2)
    }

    /// Return the stored tokenizer digest hash for this cache (`0` if unassigned).
    #[must_use]
    pub const fn tokenizer_hash(&self) -> u64 {
        self.tokenizer_hash
    }

    /// Configure the model/tokenizer digest hash for compatibility validation (`L140.C.2`).
    #[must_use]
    pub const fn with_tokenizer_hash(mut self, tokenizer_hash: u64) -> Self {
        self.tokenizer_hash = tokenizer_hash;
        self
    }

    /// Verify that this cache's stored tokenizer hash matches `expected_hash`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `expected_hash != 0`, `self.tokenizer_hash != 0`, and they do not match.
    pub fn verify_tokenizer_hash(&self, expected_hash: u64) -> Result<()> {
        if self.tokenizer_hash != 0 && expected_hash != 0 && self.tokenizer_hash != expected_hash {
            return Err(Error::Config(format!(
                "StaticNgramCache tokenizer hash mismatch: cache has {:#018x}, expected {:#018x}",
                self.tokenizer_hash, expected_hash
            )));
        }
        Ok(())
    }

    /// Configure the minimum corpus observation count required for a lookup hit (`LLAMA_NGRAM_STATIC`).
    #[must_use]
    pub const fn with_min_hit_count(mut self, min_hit_count: u32) -> Self {
        self.min_hit_count = if min_hit_count == 0 { 1 } else { min_hit_count };
        self
    }

    /// Build a [`StaticNgramCache`] from a corpus token stream, indexing 2-gram, 3-gram, and 4-gram transitions (`L137.D.1`).
    #[must_use]
    pub fn from_corpus_tokens(tokens: &[u32]) -> Self {
        let mut counts: HashMap<([u32; 4], u32), u32> = HashMap::new();
        for w in tokens.windows(3) {
            if let [t0, t1, next_tok] = *w {
                let key = [STATIC_NGRAM_PAD_TOKEN, STATIC_NGRAM_PAD_TOKEN, t0, t1];
                *counts.entry((key, next_tok)).or_insert(0) += 1;
            }
        }
        for w in tokens.windows(4) {
            if let [t0, t1, t2, next_tok] = *w {
                let key = [STATIC_NGRAM_PAD_TOKEN, t0, t1, t2];
                *counts.entry((key, next_tok)).or_insert(0) += 1;
            }
        }
        for w in tokens.windows(5) {
            if let [t0, t1, t2, t3, next_tok] = *w {
                let key = [t0, t1, t2, t3];
                *counts.entry((key, next_tok)).or_insert(0) += 1;
            }
        }
        let mut modal_by_key: HashMap<[u32; 4], (u32, u32)> = HashMap::new();
        for ((key, next_tok), count) in counts {
            modal_by_key
                .entry(key)
                .and_modify(|best| {
                    if count > best.1 || (count == best.1 && next_tok < best.0) {
                        *best = (next_tok, count);
                    }
                })
                .or_insert((next_tok, count));
        }
        let needed_cap = (modal_by_key.len().saturating_mul(2))
            .max(DEFAULT_STATIC_NGRAM_CAPACITY)
            .next_power_of_two();
        let mut cache = Self::new(needed_cap);
        let mut sorted_keys: Vec<([u32; 4], u32, u32)> = modal_by_key
            .into_iter()
            .map(|(k, (tok, cnt))| (k, tok, cnt))
            .collect();
        sorted_keys.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for (key, next_tok, count) in sorted_keys {
            cache.insert_entry(key, next_tok, count);
        }
        cache
    }

    /// Return the open-addressed table capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Return the number of populated `[u32; 4] -> (next_token, count)` entries.
    #[must_use]
    pub const fn populated_entries(&self) -> usize {
        self.populated_entries
    }

    /// Return the configured minimum hit count threshold.
    #[must_use]
    pub const fn min_hit_count(&self) -> u32 {
        self.min_hit_count
    }

    /// Borrow the underlying open-addressed entry slice.
    #[must_use]
    pub fn entries(&self) -> &[StaticNgramEntry] {
        &self.entries
    }

    /// Insert or update an open-addressed `[u32; 4] -> (next_token, count)` entry (`L137.D.1`).
    pub fn insert_entry(&mut self, key: [u32; 4], next_token: u32, count: u32) {
        if count == 0 || self.capacity == 0 {
            return;
        }
        let mask = self.capacity - 1;
        let base = hash_ngram_key(key) & mask;
        for step in 0..MAX_STATIC_NGRAM_PROBE.min(self.capacity) {
            let idx = (base + step) & mask;
            if let Some(slot) = self.entries.get_mut(idx) {
                if slot.count == 0 {
                    *slot = StaticNgramEntry {
                        key,
                        next_token,
                        count,
                    };
                    self.populated_entries = self.populated_entries.saturating_add(1);
                    return;
                } else if slot.key == key {
                    if slot.next_token == next_token {
                        slot.count = slot.count.max(count);
                    } else if count > slot.count {
                        slot.next_token = next_token;
                        slot.count = count;
                    }
                    return;
                }
            }
        }
    }

    /// Look up an exact `[u32; 4]` key in the open-addressed table.
    #[must_use]
    pub fn lookup_entry(&self, key: [u32; 4]) -> Option<StaticNgramEntry> {
        if self.capacity == 0 {
            return None;
        }
        let mask = self.capacity - 1;
        let base = hash_ngram_key(key) & mask;
        for step in 0..MAX_STATIC_NGRAM_PROBE.min(self.capacity) {
            let idx = (base + step) & mask;
            let entry = *self.entries.get(idx)?;
            if entry.count == 0 {
                return None;
            }
            if entry.key == key {
                return if entry.count >= self.min_hit_count {
                    Some(entry)
                } else {
                    None
                };
            }
        }
        None
    }

    /// Query a 4-gram transition `[t0, t1, t2, t3] -> (next_token, count)`.
    #[must_use]
    pub fn lookup_4gram(&self, t0: u32, t1: u32, t2: u32, t3: u32) -> Option<(u32, u32)> {
        self.lookup_entry([t0, t1, t2, t3])
            .map(|e| (e.next_token, e.count))
    }

    /// Query a 3-gram transition `[t0, t1, t2] -> (next_token, count)`.
    #[must_use]
    pub fn lookup_3gram(&self, t0: u32, t1: u32, t2: u32) -> Option<(u32, u32)> {
        self.lookup_entry([STATIC_NGRAM_PAD_TOKEN, t0, t1, t2])
            .map(|e| (e.next_token, e.count))
    }

    /// Query a 2-gram transition `[t0, t1] -> (next_token, count)`.
    #[must_use]
    pub fn lookup_2gram(&self, t0: u32, t1: u32) -> Option<(u32, u32)> {
        self.lookup_entry([STATIC_NGRAM_PAD_TOKEN, STATIC_NGRAM_PAD_TOKEN, t0, t1])
            .map(|e| (e.next_token, e.count))
    }

    /// Look up the longest matching suffix ($4$-gram $\to 3$-gram $\to 2$-gram) of `history`.
    #[must_use]
    pub fn lookup_suffix(&self, history: &[u32]) -> Option<(u32, u32)> {
        let len = history.len();
        if len >= 4
            && let Some(&[t0, t1, t2, t3]) = history.get(len - 4..len)
            && let Some(hit) = self.lookup_4gram(t0, t1, t2, t3)
        {
            return Some(hit);
        }
        if len >= 3
            && let Some(&[t0, t1, t2]) = history.get(len - 3..len)
            && let Some(hit) = self.lookup_3gram(t0, t1, t2)
        {
            return Some(hit);
        }
        if len >= 2
            && let Some(&[t0, t1]) = history.get(len - 2..len)
            && let Some(hit) = self.lookup_2gram(t0, t1)
        {
            return Some(hit);
        }
        None
    }

    /// Draft up to `max_k` continuation tokens from `history` using longest-suffix static n-gram lookup.
    #[must_use]
    pub fn draft_continuation(&self, history: &[u32], max_k: usize) -> Vec<u32> {
        if history.len() < 2 || max_k == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_k);
        let tail_start = history.len().saturating_sub(4);
        let mut window: Vec<u32> = history.get(tail_start..).unwrap_or(history).to_vec();
        for _ in 0..max_k {
            let Some((next_tok, _count)) = self.lookup_suffix(&window) else {
                break;
            };
            out.push(next_tok);
            window.push(next_tok);
        }
        out
    }

    /// Serialize this [`StaticNgramCache`] into its versioned binary wire representation (`L137.D.1`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let active: Vec<(u32, &StaticNgramEntry)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                if e.count > 0 {
                    match u32::try_from(idx) {
                        Ok(slot_u32) => Some((slot_u32, e)),
                        Err(_overflow) => None,
                    }
                } else {
                    None
                }
            })
            .collect();
        let mut buf = Vec::with_capacity(32 + active.len() * 28 + 8);
        buf.extend_from_slice(&STATIC_NGRAM_MAGIC);
        buf.extend_from_slice(&STATIC_NGRAM_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.tokenizer_hash.to_le_bytes());
        let cap_u32 = match u32::try_from(self.capacity).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        buf.extend_from_slice(&cap_u32.to_le_bytes());
        buf.extend_from_slice(&self.min_hit_count.to_le_bytes());
        let count_u32 = match u32::try_from(active.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        buf.extend_from_slice(&count_u32.to_le_bytes());
        for (slot_idx, entry) in active {
            buf.extend_from_slice(&slot_idx.to_le_bytes());
            for &k in &entry.key {
                buf.extend_from_slice(&k.to_le_bytes());
            }
            buf.extend_from_slice(&entry.next_token.to_le_bytes());
            buf.extend_from_slice(&entry.count.to_le_bytes());
        }
        let checksum = fnv1a_64_bytes(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserialize a [`StaticNgramCache`] from its versioned binary wire representation (`L137.D.1`, `L140.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the magic header, version, length, or trailing checksum is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 32 {
            return Err(Error::Config(format!(
                "StaticNgramCache binary too short: {} bytes",
                bytes.len()
            )));
        }
        if bytes.get(..8) != Some(&STATIC_NGRAM_MAGIC) {
            return Err(Error::Config(
                "StaticNgramCache binary magic mismatch (expected FLMNGRM1)".to_owned(),
            ));
        }
        let read_u32 = |offset: usize| -> Result<u32> {
            let slice = bytes
                .get(offset..offset + 4)
                .ok_or_else(|| Error::Config("StaticNgramCache unexpected EOF".to_owned()))?;
            let arr: [u8; 4] = slice
                .try_into()
                .map_err(|err| Error::Config(format!("StaticNgramCache u32 slice: {err}")))?;
            Ok(u32::from_le_bytes(arr))
        };
        let read_u64 = |offset: usize| -> Result<u64> {
            let slice = bytes
                .get(offset..offset + 8)
                .ok_or_else(|| Error::Config("StaticNgramCache unexpected EOF".to_owned()))?;
            let arr: [u8; 8] = slice
                .try_into()
                .map_err(|err| Error::Config(format!("StaticNgramCache u64 slice: {err}")))?;
            Ok(u64::from_le_bytes(arr))
        };
        let version = read_u32(8)?;
        if version != STATIC_NGRAM_VERSION {
            return Err(Error::Config(format!(
                "Unsupported StaticNgramCache version {version} (expected {STATIC_NGRAM_VERSION})"
            )));
        }
        let is_v1_with_hash = if bytes.len() >= 40 {
            let active_len_32 = read_u32(28)? as usize;
            active_len_32
                .checked_mul(28)
                .and_then(|body| body.checked_add(40))
                .is_some_and(|expected_32| expected_32 == bytes.len())
        } else {
            false
        };
        let (tokenizer_hash, capacity, min_hit_count, active_len, header_size) = if is_v1_with_hash
        {
            let hash = read_u64(12)?;
            let cap = Self::checked_serialized_capacity(read_u32(20)?)?;
            let min_hits = read_u32(24)?.max(1);
            let len = read_u32(28)? as usize;
            (hash, cap, min_hits, len, 32usize)
        } else {
            let active_len_24 = read_u32(20)? as usize;
            let expected_24 = active_len_24
                .checked_mul(28)
                .and_then(|body| body.checked_add(32))
                .ok_or_else(|| {
                    Error::Config("StaticNgramCache entry count overflows size".to_owned())
                })?;
            if bytes.len() != expected_24 {
                return Err(Error::Config(format!(
                    "StaticNgramCache size mismatch: got {} bytes, expected {expected_24}",
                    bytes.len()
                )));
            }
            let cap = Self::checked_serialized_capacity(read_u32(12)?)?;
            let min_hits = read_u32(16)?.max(1);
            (0u64, cap, min_hits, active_len_24, 24usize)
        };
        if active_len > capacity {
            return Err(Error::Config(format!(
                "StaticNgramCache active_len ({active_len}) exceeds capacity ({capacity})"
            )));
        }
        let expected_len = active_len
            .checked_mul(28)
            .and_then(|body| body.checked_add(header_size))
            .and_then(|with_hdr| with_hdr.checked_add(8))
            .ok_or_else(|| Error::Config("StaticNgramCache byte length overflow".to_owned()))?;
        if bytes.len() != expected_len {
            return Err(Error::Config(format!(
                "StaticNgramCache size mismatch: got {} bytes, expected {expected_len}",
                bytes.len()
            )));
        }
        let payload_end = expected_len - 8;
        let expected_checksum = bytes
            .get(..payload_end)
            .map_or(0xCBF2_9CE4_8422_2325, fnv1a_64_bytes);
        let stored_checksum = read_u64(payload_end)?;
        if stored_checksum != expected_checksum {
            return Err(Error::Config(format!(
                "StaticNgramCache checksum mismatch: stored={stored_checksum:#018x}, computed={expected_checksum:#018x}"
            )));
        }
        let mut cache = Self::new(capacity)
            .with_min_hit_count(min_hit_count)
            .with_tokenizer_hash(tokenizer_hash);
        for i in 0..active_len {
            let base = header_size + i * 28;
            let slot_idx = read_u32(base)? as usize;
            let k0 = read_u32(base + 4)?;
            let k1 = read_u32(base + 8)?;
            let k2 = read_u32(base + 12)?;
            let k3 = read_u32(base + 16)?;
            let next_token = read_u32(base + 20)?;
            let count = read_u32(base + 24)?;
            if slot_idx < cache.entries.len() && count > 0 {
                if let Some(slot) = cache.entries.get_mut(slot_idx) {
                    if slot.count == 0 {
                        cache.populated_entries = cache.populated_entries.saturating_add(1);
                    }
                    *slot = StaticNgramEntry {
                        key: [k0, k1, k2, k3],
                        next_token,
                        count,
                    };
                }
            } else if count > 0 {
                cache.insert_entry([k0, k1, k2, k3], next_token, count);
            }
        }
        Ok(cache)
    }

    /// Save this [`StaticNgramCache`] to `path` in versioned binary format (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Io`] if writing the file fails.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes();
        std::fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    /// Load a [`StaticNgramCache`] from `path` (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::Config`] if reading or validating the file fails.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    /// Load a [`StaticNgramCache`] from `path` and verify its tokenizer digest against `tokenizer` (`L140.C.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if reading, deserializing, or tokenizer digest verification fails.
    pub fn load_from_file_with_tokenizer(
        path: impl AsRef<Path>,
        tokenizer: &dyn flm_tokenizer::Tokenizer,
    ) -> Result<Self> {
        let cache = Self::load_from_file(path)?;
        let expected_hash = compute_tokenizer_digest(tokenizer);
        cache.verify_tokenizer_hash(expected_hash)?;
        Ok(cache)
    }

    /// Load an optional [`StaticNgramCache`] from an [`flm_config::FlmConfig`] (`L140.C.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if `ngram_static` is configured but loading or validation fails.
    pub fn load_from_config(
        config: &flm_config::FlmConfig,
        tokenizer: &dyn flm_tokenizer::Tokenizer,
    ) -> Result<Option<Self>> {
        match &config.speculative.ngram_static {
            Some(path_str) => {
                let cache = Self::load_from_file_with_tokenizer(path_str, tokenizer)?;
                Ok(Some(cache))
            }
            None => Ok(None),
        }
    }
}

/// N-gram lookup tier selected by [`NgramCascadeDrafter`] (`context -> dynamic -> static`, `L137.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramTier {
    /// Tier 1: Active prompt / context suffix match (`PromptLookupDrafter`).
    Context,
    /// Tier 2: Session-wide dynamic 2-gram / 3-gram cache (`NgramSessionCache`).
    Dynamic,
    /// Tier 3: Offline corpus static n-gram cache (`StaticNgramCache`).
    Static,
}

/// 3-tier n-gram speculative drafter consulting `context -> dynamic -> static` in strict priority order (`L137.D.1`).
#[derive(Debug, Clone)]
pub struct NgramCascadeDrafter {
    /// Tier 1 context lookup drafter over the active prompt/history.
    pub context_drafter: PromptLookupDrafter,
    /// Tier 2 session-wide dynamic 2-gram / 3-gram cache.
    pub dynamic_cache: NgramSessionCache,
    /// Tier 3 offline corpus static n-gram cache.
    pub static_cache: Option<StaticNgramCache>,
    /// Maximum continuation tokens drafted per round.
    pub max_draft_tokens: usize,
    last_tier_used: Option<NgramTier>,
    static_tier_draft_count: usize,
    static_tier_accepted_tokens: usize,
}

impl Default for NgramCascadeDrafter {
    fn default() -> Self {
        Self::new(6)
    }
}

impl NgramCascadeDrafter {
    /// Construct a new 3-tier [`NgramCascadeDrafter`] with `context` (`n in 2..=4`) and `dynamic` tiers.
    #[must_use]
    pub fn new(max_draft_tokens: usize) -> Self {
        Self {
            context_drafter: PromptLookupDrafter::new(4, 2),
            dynamic_cache: NgramSessionCache::new(),
            static_cache: None,
            max_draft_tokens: max_draft_tokens.max(1),
            last_tier_used: None,
            static_tier_draft_count: 0,
            static_tier_accepted_tokens: 0,
        }
    }

    /// Construct a 3-tier [`NgramCascadeDrafter`] initialized with `flm-config::FlmConfig` (`L140.C.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if `ngram_static` is configured but loading or validation fails.
    pub fn from_config(
        config: &flm_config::FlmConfig,
        tokenizer: &dyn flm_tokenizer::Tokenizer,
        max_draft_tokens: usize,
    ) -> Result<Self> {
        let mut drafter = Self::new(max_draft_tokens);
        if let Some(cache) = StaticNgramCache::load_from_config(config, tokenizer)? {
            drafter = drafter.with_static_cache(cache);
        }
        Ok(drafter)
    }

    /// Total number of draft attempts that selected the static tier (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_draft_count(&self) -> usize {
        self.static_tier_draft_count
    }

    /// Total number of accepted draft tokens originating from the static tier (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_accepted_tokens(&self) -> usize {
        self.static_tier_accepted_tokens
    }

    /// Total accepted static-tier count (alias for `static_tier_accepted_tokens`) (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_count(&self) -> usize {
        self.static_tier_accepted_tokens
    }

    /// Attach a Tier-3 [`StaticNgramCache`] built from an offline corpus (`L137.D.1`).
    #[must_use]
    pub fn with_static_cache(mut self, static_cache: StaticNgramCache) -> Self {
        self.static_cache = Some(static_cache);
        self
    }

    /// Attach a pre-populated Tier-2 [`NgramSessionCache`].
    #[must_use]
    pub fn with_dynamic_cache(mut self, dynamic_cache: NgramSessionCache) -> Self {
        self.dynamic_cache = dynamic_cache;
        self
    }

    /// Configure the Tier-1 context n-gram window bounds (`max_n`, `min_n`).
    #[must_use]
    pub const fn with_context_window(mut self, max_n: usize, min_n: usize) -> Self {
        self.context_drafter = PromptLookupDrafter::new(max_n, min_n);
        self
    }

    /// Ingest a token sequence into the Tier-2 `dynamic_cache`.
    pub fn observe_dynamic_sequence(&mut self, tokens: &[u32]) {
        self.dynamic_cache.observe_sequence(tokens);
    }

    /// Return the [`NgramTier`] (`Context`, `Dynamic`, or `Static`) that produced the most recent draft.
    #[must_use]
    pub const fn last_tier_used(&self) -> Option<NgramTier> {
        self.last_tier_used
    }

    /// Draft up to `max_k` continuation tokens in `context -> dynamic -> static` priority order
    /// and return `(tier_used, tokens)` (`L137.D.1`).
    pub fn draft_with_tier(
        &mut self,
        history: &[u32],
        max_k: usize,
    ) -> (Option<NgramTier>, Vec<u32>) {
        let cap = max_k.min(self.max_draft_tokens);
        if history.is_empty() || cap == 0 {
            self.last_tier_used = None;
            return (None, Vec::new());
        }
        // 1. Context tier: search preceding tokens of `history`.
        let context_tokens = self.context_drafter.draft(history, cap);
        if !context_tokens.is_empty() {
            self.last_tier_used = Some(NgramTier::Context);
            self.dynamic_cache.observe_sequence(history);
            return (Some(NgramTier::Context), context_tokens);
        }
        // 2. Dynamic tier: query session-wide `NgramSessionCache`.
        let dynamic_tokens = self.dynamic_cache.draft_continuation(history, cap);
        if !dynamic_tokens.is_empty() {
            self.last_tier_used = Some(NgramTier::Dynamic);
            self.dynamic_cache.observe_sequence(history);
            return (Some(NgramTier::Dynamic), dynamic_tokens);
        }
        // 3. Static tier: query persistent corpus `StaticNgramCache`.
        if let Some(ref static_cache) = self.static_cache {
            let static_tokens = static_cache.draft_continuation(history, cap);
            if !static_tokens.is_empty() {
                self.last_tier_used = Some(NgramTier::Static);
                self.static_tier_draft_count = self.static_tier_draft_count.saturating_add(1);
                self.dynamic_cache.observe_sequence(history);
                return (Some(NgramTier::Static), static_tokens);
            }
        }
        self.dynamic_cache.observe_sequence(history);
        self.last_tier_used = None;
        (None, Vec::new())
    }
}

impl Drafter for NgramCascadeDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        self.draft_with_tier(history, max_k).1
    }

    fn on_verification_round(&mut self, accepted_drafts: usize, _proposed_drafts: usize) {
        if self.last_tier_used == Some(NgramTier::Static) {
            self.static_tier_accepted_tokens = self
                .static_tier_accepted_tokens
                .saturating_add(accepted_drafts);
        }
    }

    fn reset(&mut self) {
        self.context_drafter.reset();
        self.dynamic_cache.clear();
        self.last_tier_used = None;
        self.static_tier_draft_count = 0;
        self.static_tier_accepted_tokens = 0;
    }
}

/// Unified Speculative Cascade Drafter (`Tier-0 PromptLookup/Ngram` -> `Tier-1 MtpDrafter` -> `Tier-2 DFlash/DSpark` -> `ExternalModel`) (`L120.C.1`, `L137.D.1`).
#[derive(Debug, Clone)]
pub struct SpeculativeCascadeDrafter {
    prompt_lookup: PromptLookupDrafter,
    ngram_cache: NgramSessionCache,
    static_ngram_cache: Option<StaticNgramCache>,
    min_lookup_match_len: usize,
    mtp_drafter: Option<MtpDrafter>,
    external_drafter: Option<ExternalModelDrafter>,
    last_tier_used: Option<SpeculativeTier>,
    last_tier0_was_static: bool,
    static_tier_draft_count: usize,
    static_tier_accepted_tokens: usize,
    last_drafted_probs: Vec<f32>,
}

impl Default for SpeculativeCascadeDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeculativeCascadeDrafter {
    /// Construct a new [`SpeculativeCascadeDrafter`] initialized with Tier-0 `PromptLookupDrafter` (`min_n = 3`, `max_n = 6`)
    /// and `NgramSessionCache`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            prompt_lookup: PromptLookupDrafter::new(6, DEFAULT_PROMPT_LOOKUP_MIN_MATCH_LEN),
            ngram_cache: NgramSessionCache::new(),
            static_ngram_cache: None,
            min_lookup_match_len: DEFAULT_PROMPT_LOOKUP_MIN_MATCH_LEN,
            mtp_drafter: None,
            external_drafter: None,
            last_tier_used: None,
            last_tier0_was_static: false,
            static_tier_draft_count: 0,
            static_tier_accepted_tokens: 0,
            last_drafted_probs: Vec::new(),
        }
    }

    /// Construct a [`SpeculativeCascadeDrafter`] initialized with `flm-config::FlmConfig` (`L140.C.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if `ngram_static` is configured but loading or validation fails.
    pub fn from_config(
        config: &flm_config::FlmConfig,
        tokenizer: &dyn flm_tokenizer::Tokenizer,
    ) -> Result<Self> {
        let mut drafter = Self::new();
        if let Some(cache) = StaticNgramCache::load_from_config(config, tokenizer)? {
            drafter = drafter.with_static_ngram_cache(cache);
        }
        Ok(drafter)
    }

    /// Total number of draft attempts that selected the static tier (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_draft_count(&self) -> usize {
        self.static_tier_draft_count
    }

    /// Total number of accepted draft tokens originating from the static tier (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_accepted_tokens(&self) -> usize {
        self.static_tier_accepted_tokens
    }

    /// Total accepted static-tier count (alias for `static_tier_accepted_tokens`) (`L140.C.2`).
    #[must_use]
    pub const fn static_tier_count(&self) -> usize {
        self.static_tier_accepted_tokens
    }

    /// Attach a static corpus [`StaticNgramCache`] to Tier-0 lookup (`L137.D.1`).
    #[must_use]
    pub fn with_static_ngram_cache(mut self, static_cache: StaticNgramCache) -> Self {
        self.static_ngram_cache = Some(static_cache);
        self
    }

    /// Attach a Tier-1 [`MtpDrafter`] (`MtpModule` sharing target `embed_tokens` and `lm_head`).
    #[must_use]
    pub fn with_mtp_drafter(mut self, mtp: MtpDrafter) -> Self {
        self.mtp_drafter = Some(mtp);
        self
    }

    /// Attach an [`ExternalModelDrafter`] (`--draft <model>`) as a neural draft tier (`L137.D.1`).
    #[must_use]
    pub fn with_external_drafter(mut self, external: ExternalModelDrafter) -> Self {
        self.external_drafter = Some(external);
        self
    }

    /// Configure the minimum suffix match length required for Tier-0 `PromptLookup` preemption (default `3`).
    #[must_use]
    pub fn with_min_prompt_lookup_match(mut self, min_match_len: usize) -> Self {
        let clamped = min_match_len.max(1);
        self.min_lookup_match_len = clamped;
        self.prompt_lookup =
            PromptLookupDrafter::new(self.prompt_lookup.max_n.max(clamped), clamped);
        self
    }

    /// Return the most recent [`SpeculativeTier`] executed by this cascade drafter.
    #[must_use]
    pub const fn last_tier_used(&self) -> Option<SpeculativeTier> {
        self.last_tier_used
    }

    /// Access the Tier-0 dynamic [`NgramSessionCache`] (`L174.C.1`).
    #[must_use]
    pub const fn dynamic_ngram_cache(&self) -> &NgramSessionCache {
        &self.ngram_cache
    }

    fn try_tier0_prompt_lookup(&mut self, history: &[u32], max_k: usize) -> Option<Vec<u32>> {
        self.last_tier0_was_static = false;
        self.ngram_cache.observe_sequence(history);
        if max_k == 0 {
            return None;
        }
        if history.len() > self.min_lookup_match_len {
            let drafted = self.prompt_lookup.draft(history, max_k);
            if !drafted.is_empty() {
                return Some(drafted);
            }
        }
        if history.len() >= self.min_lookup_match_len {
            let drafted = self.ngram_cache.draft_continuation(history, max_k);
            if !drafted.is_empty() {
                return Some(drafted);
            }
        }
        if let Some(ref static_cache) = self.static_ngram_cache
            && history.len() >= self.min_lookup_match_len
        {
            let drafted = static_cache.draft_continuation(history, max_k);
            if !drafted.is_empty() {
                self.last_tier0_was_static = true;
                self.static_tier_draft_count = self.static_tier_draft_count.saturating_add(1);
                return Some(drafted);
            }
        }
        None
    }

    /// Execute the speculative cascade and report `(tier_used, tokens, confidences)` (`L120.C.1`, `L137.D.1`).
    pub fn draft_with_tier_report(
        &mut self,
        history: &[u32],
        tapped_hidden: &[&[f32]],
        max_k: usize,
        _is_class_s: bool,
    ) -> CascadeDraftResult {
        if history.is_empty() || max_k == 0 {
            let tier = SpeculativeTier::PromptLookup;
            self.last_tier_used = Some(tier);
            self.last_drafted_probs.clear();
            return CascadeDraftResult {
                tier_used: tier,
                tokens: Vec::new(),
                confidences: Vec::new(),
            };
        }
        if let Some(lookup_tokens) = self.try_tier0_prompt_lookup(history, max_k) {
            let tier = SpeculativeTier::PromptLookup;
            self.last_tier_used = Some(tier);
            let confs = vec![1.0_f32; lookup_tokens.len()];
            self.last_drafted_probs.clone_from(&confs);
            return CascadeDraftResult {
                tier_used: tier,
                tokens: lookup_tokens,
                confidences: confs,
            };
        }
        let anchor_token = match history.last() {
            Some(&val) => val,
            None => 0,
        };
        if let Some(ref mut mtp) = self.mtp_drafter {
            let trunk_h = tapped_hidden.last().copied().unwrap_or(&[]);
            let depth = max_k.min(2);
            let tokens = if trunk_h.is_empty() {
                mtp.draft(history, depth)
            } else {
                mtp.draft_chained_mtp(trunk_h, anchor_token, depth)
            };
            let confs: Vec<f32> = (0..tokens.len())
                .filter_map(|i| mtp.draft_prob(i))
                .collect();
            let tier = SpeculativeTier::Mtp;
            self.last_tier_used = Some(tier);
            self.last_drafted_probs.clone_from(&confs);
            return CascadeDraftResult {
                tier_used: tier,
                tokens,
                confidences: confs,
            };
        }
        if let Some(ref mut ext) = self.external_drafter {
            let tokens = ext.draft(history, max_k);
            let confs = ext.last_drafted_probs().to_vec();
            let tier = SpeculativeTier::ExternalModel;
            self.last_tier_used = Some(tier);
            self.last_drafted_probs.clone_from(&confs);
            return CascadeDraftResult {
                tier_used: tier,
                tokens,
                confidences: confs,
            };
        }
        let tier = SpeculativeTier::PromptLookup;
        self.last_tier_used = Some(tier);
        self.last_drafted_probs.clear();
        CascadeDraftResult {
            tier_used: tier,
            tokens: Vec::new(),
            confidences: Vec::new(),
        }
    }
}

impl Drafter for SpeculativeCascadeDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        let res = self.draft_with_tier_report(history, &[], max_k, false);
        res.tokens
    }

    fn draft_prob(&self, step_idx: usize) -> Option<f32> {
        self.last_drafted_probs.get(step_idx).copied()
    }

    fn on_verification_round(&mut self, accepted_drafts: usize, proposed_drafts: usize) {
        match self.last_tier_used {
            Some(SpeculativeTier::Mtp) => {
                if let Some(ref mut mtp) = self.mtp_drafter {
                    mtp.on_verification_round(accepted_drafts, proposed_drafts);
                }
            }
            Some(SpeculativeTier::ExternalModel) => {
                if let Some(ref mut ext) = self.external_drafter {
                    ext.on_verification_round(accepted_drafts, proposed_drafts);
                }
            }
            Some(SpeculativeTier::PromptLookup) if self.last_tier0_was_static => {
                self.static_tier_accepted_tokens = self
                    .static_tier_accepted_tokens
                    .saturating_add(accepted_drafts);
            }
            Some(
                SpeculativeTier::PromptLookup | SpeculativeTier::DFlash | SpeculativeTier::DSpark,
            )
            | None => {}
        }
    }

    fn reset(&mut self) {
        self.prompt_lookup.reset();
        self.ngram_cache.clear();
        if let Some(ref mut mtp) = self.mtp_drafter {
            mtp.reset();
        }
        if let Some(ref mut ext) = self.external_drafter {
            ext.reset();
        }
        self.last_tier_used = None;
        self.last_tier0_was_static = false;
        self.static_tier_draft_count = 0;
        self.static_tier_accepted_tokens = 0;
        self.last_drafted_probs.clear();
    }
}

pub use crate::speculative::generate::{
    ClassSMoeUnionVerifyReport, verify_speculative_draft_batch_with_class_s_moe_union,
};

pub(crate) fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
    }
    hash
}
