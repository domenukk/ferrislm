//! Byte-Pair Encoding (BPE) tokenizer implementation with single-arena vocabulary,
//! flat `PopcountTrie` speculative lookup, and zero-allocation sink encoding.
//!
//! ### Storage Architecture (SSOT)
//! 1. Exactly one [`TokenByteArena`] (`id_to_bytes`) stores all token bytes (regular, added, special).
//! 2. Exactly one [`PopcountTrie`] (`trie`) maps byte sequences directly to `(token_id, verified_flag)`.
//! 3. Dense per-token [`TokenKind`] table identifies `Regular`, `Added`, and `Special` tokens.
//! 4. Single source-of-truth arena and trie with zero internal duplicate maps.

pub mod decode;
pub mod encode;
pub mod fast_ascii;
pub mod loader;

use std::mem::size_of;

pub use fast_ascii::AsciiFastTable;
use flm_common::{Error, Result};
pub use loader::PrecompiledBpeParts;

use crate::{
    AddedToken, AddedTokenIndex, CompactTrieNode, MetaspaceRule, PopcountTrie, PreTokenizerKind,
    TokenByteArena, byte_table::ByteTokenTable, merge_table::MergeTable,
};
pub use crate::{
    bpe_constants::{
        BYTE_VOCAB_SIZE, ESTIMATED_BYTES_PER_TOKEN, MAX_DIRECT_TRIE_TOKEN_BYTES,
        SPECIAL_TOKEN_HEADROOM, Tokenizer, bytes_to_unicode, default_tokens, filenames, json_keys,
        mock_tokens, parse_eos_token_ids_from_json,
    },
    workspace::NO_LINK_U16,
};

/// Strongly typed token kind table entry.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenKind {
    /// Normal vocabulary token produced by BPE merges or single-byte fallback.
    #[default]
    Regular = 0,
    /// Literal added token bypassing BPE merges.
    Added = 1,
    /// Special control token (e.g. `<|endoftext|>`, `[PAD]`).
    Special = 2,
}

impl TokenKind {
    /// Decode a [`TokenKind`] from a raw `u8` byte representation.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `val` is not a valid `TokenKind` tag.
    pub fn try_from_u8(val: u8) -> Result<Self> {
        match val {
            0 => Ok(Self::Regular),
            1 => Ok(Self::Added),
            2 => Ok(Self::Special),
            other => Err(Error::Config(format!(
                "Invalid TokenKind byte tag: {other}"
            ))),
        }
    }

    /// Return the raw byte tag.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Fast, zero-allocation BPE Tokenizer for GPT-2, LLaMA-3, and DeepSeek-V3.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Initial subword token per raw byte (`0..=255`) plus the declared unknown token.
    pub(crate) byte_table: ByteTokenTable,
    /// Exactly one contiguous byte arena for all token representations (regular + added + special).
    pub(crate) id_to_bytes: TokenByteArena,
    /// Open-addressed BPE merge table: `(token_id_a, token_id_b) -> (merged_token_id, merge_rank)`.
    pub(crate) merges: MergeTable,
    /// Single [`PopcountTrie`] mapping UTF-8 bytes to token ID.
    /// Per-entry score indicates whether this token is a verified single-token pre-token
    /// (1.0 = verified, 0.0 = unverified).
    pub(crate) trie: PopcountTrie,
    /// Dense per-token-ID table mapping each ID to its [`TokenKind`].
    pub(crate) token_kinds: Vec<TokenKind>,
    /// Added tokens indexed by 3-byte Teddy prefilter + `PopcountTrie`.
    pub(crate) added_tokens: AddedTokenIndex,
    /// Added token entries preserving raw literal metadata for precompiled `.flmtok` emission.
    pub added_token_entries: Vec<AddedToken>,
    /// Primary EOS token ID.
    pub(crate) eos_token: Option<u32>,
    /// All recognized EOS token IDs.
    pub(crate) eos_tokens: Vec<u32>,
    /// BOS token ID.
    pub(crate) bos_token: Option<u32>,
    /// PAD token ID.
    pub(crate) pad_token: Option<u32>,
    /// Whether to prepend BOS token when encoding with `add_special`.
    pub(crate) add_bos_token: bool,
    /// Whether to append EOS token when encoding with `add_special`.
    pub(crate) add_eos_token: bool,
    /// Active pre-tokenizer kind (Cl100k, Llama3, Gpt2, `DeepSeekV3`, Metaspace).
    pub(crate) pre_tokenizer_kind: PreTokenizerKind,
    /// How [`PreTokenizerKind::Metaspace`] marks word boundaries.
    pub(crate) metaspace: MetaspaceRule,
}

impl BpeTokenizer {
    /// Look up numeric token ID for token UTF-8 text string ($O(\text{len})$ branchless).
    #[must_use]
    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.trie.lookup_exact(token.as_bytes())
    }

    /// Look up decoded token string slice by token ID.
    #[must_use]
    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_bytes
            .get(id)
            .and_then(|bytes| match std::str::from_utf8(bytes) {
                Ok(s) => Some(s),
                Err(err) => {
                    tracing::trace!("Token ID {id} UTF-8 decode error: {err}");
                    None
                }
            })
    }

    /// Check if a token ID is a special token.
    #[must_use]
    #[inline]
    pub fn is_special_token(&self, id: u32) -> bool {
        let Ok(idx) = usize::try_from(id) else {
            return false;
        };
        self.token_kinds.get(idx).copied() == Some(TokenKind::Special)
    }

    /// Return the [`TokenKind`] for a token ID, or `None` if out of bounds.
    #[must_use]
    #[inline]
    pub fn token_kind(&self, id: u32) -> Option<TokenKind> {
        let Ok(idx) = usize::try_from(id) else {
            return None;
        };
        self.token_kinds.get(idx).copied()
    }

    /// Return a slice of all token kinds.
    #[must_use]
    #[inline]
    pub fn token_kinds(&self) -> &[TokenKind] {
        &self.token_kinds
    }

    /// Direct reference to the unified [`PopcountTrie`].
    #[must_use]
    #[inline]
    pub const fn trie(&self) -> &PopcountTrie {
        &self.trie
    }

    /// Alias for [`Self::trie`] for compatibility with speculative direct trie access.
    #[must_use]
    #[inline]
    pub const fn direct_trie(&self) -> &PopcountTrie {
        &self.trie
    }

    /// Reference to the single [`TokenByteArena`].
    #[must_use]
    #[inline]
    pub const fn id_to_bytes(&self) -> &TokenByteArena {
        &self.id_to_bytes
    }

    /// Initial subword token per raw byte; bytes the vocabulary cannot represent stay missing.
    #[must_use]
    #[inline]
    pub const fn byte_table(&self) -> &ByteTokenTable {
        &self.byte_table
    }

    /// Reference to the BPE merge table.
    #[must_use]
    #[inline]
    pub(crate) const fn merges(&self) -> &MergeTable {
        &self.merges
    }

    /// Reference to the added token index.
    #[must_use]
    #[inline]
    pub const fn added_tokens(&self) -> &AddedTokenIndex {
        &self.added_tokens
    }

    /// Reference to the added token entries.
    #[must_use]
    #[inline]
    pub fn added_token_entries(&self) -> &[AddedToken] {
        &self.added_token_entries
    }

    /// Return a slice of all recognized EOS token IDs.
    #[must_use]
    #[inline]
    pub fn eos_tokens_slice(&self) -> &[u32] {
        &self.eos_tokens
    }

    /// Return true if BOS token should be prepended when encoding with `add_special`.
    #[must_use]
    #[inline]
    pub const fn should_add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Return true if EOS token should be appended when encoding with `add_special`.
    #[must_use]
    #[inline]
    pub const fn should_add_eos_token(&self) -> bool {
        self.add_eos_token
    }

    /// Active pre-tokenizer kind.
    #[must_use]
    #[inline]
    pub const fn pre_tokenizer_kind(&self) -> PreTokenizerKind {
        self.pre_tokenizer_kind
    }

    /// How word boundaries are marked when the pre-tokenizer is [`PreTokenizerKind::Metaspace`].
    #[must_use]
    #[inline]
    pub const fn metaspace_rule(&self) -> MetaspaceRule {
        self.metaspace
    }

    /// Set the pre-tokenizer kind.
    #[must_use]
    pub const fn with_pre_tokenizer_kind(mut self, kind: PreTokenizerKind) -> Self {
        self.pre_tokenizer_kind = kind;
        self
    }

    /// Return the PAD token ID if defined.
    #[must_use]
    #[inline]
    pub const fn pad_token_id(&self) -> Option<u32> {
        self.pad_token
    }

    /// Return the total combined memory footprint in bytes of the token arena, trie, and kinds table.
    #[must_use]
    pub fn arena_trie_footprint_bytes(&self) -> usize {
        let arena_bytes = self.id_to_bytes.byte_len();
        let arena_offsets = self.id_to_bytes.len().saturating_add(1).saturating_mul(4);
        let trie_nodes = self
            .trie
            .nodes()
            .len()
            .saturating_mul(size_of::<CompactTrieNode>());
        let kinds = self
            .token_kinds
            .len()
            .saturating_mul(size_of::<TokenKind>());
        arena_bytes
            .saturating_add(arena_offsets)
            .saturating_add(trie_nodes)
            .saturating_add(kinds)
    }

    /// Build a precomputed [`AsciiFastTable`] for single-byte ASCII detokenization (`L152.E.2`).
    #[must_use]
    pub fn build_ascii_fast_table(&self) -> AsciiFastTable {
        AsciiFastTable::from_tokenizer(self)
    }

    /// Execute `f` with a cached [`AsciiFastTable`] corresponding to this tokenizer's byte arena (`L152.E.2`).
    pub fn with_ascii_fast_table<R>(&self, f: impl FnOnce(&AsciiFastTable) -> R) -> R {
        struct CachedAsciiFastTable {
            key: (usize, usize, usize),
            table: AsciiFastTable,
        }
        std::thread_local! {
            #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
            static ASCII_TABLE_CACHE: std::cell::RefCell<Option<CachedAsciiFastTable>> =
                const { std::cell::RefCell::new(None) };
        }
        let key = (
            self.id_to_bytes.bytes().as_ptr().addr(),
            self.id_to_bytes.len(),
            self.id_to_bytes.byte_len(),
        );
        ASCII_TABLE_CACHE.with(|cell| {
            match cell.try_borrow_mut() {
                Ok(mut guard) => {
                    let needs_rebuild = match guard.as_ref() {
                        Some(cached) => cached.key != key,
                        None => true,
                    };
                    if needs_rebuild {
                        *guard = Some(CachedAsciiFastTable {
                            key,
                            table: self.build_ascii_fast_table(),
                        });
                    }
                    if let Some(ref cached) = *guard {
                        return f(&cached.table);
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        "ASCII_TABLE_CACHE re-entrantly borrowed; building transient AsciiFastTable"
                    );
                }
            }
            let transient = self.build_ascii_fast_table();
            f(&transient)
        })
    }
}
