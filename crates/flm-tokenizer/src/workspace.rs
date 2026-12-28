//! Zero-allocation [`EncodeScratch`], single-register [`PackedMergeCandidate`], and
//! [`TokenSink`] output abstraction for BPE and Unigram encoding.
//!
//! ### Performance Design
//! 1. **Single-Register `u64` Heap (`PackedMergeCandidate`)**:
//!    Instead of pushing a 24-byte `Reverse<Merge>` struct onto `BinaryHeap` (which requires
//!    multi-field lexicographic comparisons on every sift step), we pack
//!    `(rank: u32, pos: u16, left_gen: u16)` into one `u64` and bitwise-invert it (`!packed`).
//!    Rust's max-heap `BinaryHeap<PackedMergeCandidate>` then orders lowest `(rank, pos)` first
//!    using a **single `u64` CPU comparison instruction** (`cmp reg64, reg64`).
//! 2. **Generation-Stamped `ArenaSymbol` (12 bytes)**:
//!    Every merge increments `left.generation` (`wrapping_add(1)`). When a queued merge is popped,
//!    checking `(left.generation == cand.left_gen) && (right.generation == cand.right_gen)`
//!    validates both liveness and pair identity without storing `left_id`/`right_id` in the heap.
//! 3. **Thread-Local & Caller-Provided Workspace Reuse**:
//!    `with_thread_local_scratch` reuses thread-local `symbols`, `heap`, and Viterbi DP buffers
//!    so `Tokenizer::encode` performs **zero scratch heap allocations** after warm-up.

use std::{cell::RefCell, collections::BinaryHeap};

use flm_common::{Error, Result};

/// Maximum byte length of a single pre-token processed in one `u16`-indexed arena pass.
/// Pre-tokens longer than this (e.g., multi-megabyte base64 strings) are transparently chunked.
pub const MAX_ARENA_WORD_BYTES: usize = 32_768;

/// Sentinel `u16` symbol link indicating no predecessor or successor symbol.
pub const NO_LINK_U16: u16 = u16::MAX;

const _: () = assert!(MAX_ARENA_WORD_BYTES < (NO_LINK_U16 as usize));

/// Strongly typed arena symbol position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolPos(pub u16);

impl SymbolPos {
    /// Sentinel indicating absence of a link or symbol position.
    pub const NONE: Self = Self(NO_LINK_U16);

    /// Construct a new `SymbolPos`.
    #[must_use]
    #[inline]
    pub const fn new(pos: u16) -> Self {
        Self(pos)
    }

    /// Return inner `u16`.
    #[must_use]
    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Return as `usize`.
    #[must_use]
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` if this is [`Self::NONE`].
    #[must_use]
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == NO_LINK_U16
    }

    /// Returns `true` if this is a valid position (not [`Self::NONE`]).
    #[must_use]
    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != NO_LINK_U16
    }

    /// Infallible previous symbol link for index `idx`.
    #[must_use]
    #[inline]
    pub fn prev_sequential(idx: usize) -> u16 {
        if idx == 0 {
            NO_LINK_U16
        } else {
            match u16::try_from(idx.saturating_sub(1)) {
                Ok(v) => v,
                Err(overflow_err) => {
                    tracing::trace!(error = %overflow_err, idx, "symbol index overflows u16");
                    NO_LINK_U16
                }
            }
        }
    }

    /// Infallible next symbol link for index `idx` in a sequence of `total` symbols.
    #[must_use]
    #[inline]
    pub fn next_sequential(idx: usize, total: usize) -> u16 {
        let next = idx.saturating_add(1);
        if next < total {
            match u16::try_from(next) {
                Ok(v) => v,
                Err(overflow_err) => {
                    tracing::trace!(error = %overflow_err, next, "symbol index overflows u16");
                    NO_LINK_U16
                }
            }
        } else {
            NO_LINK_U16
        }
    }
}

/// Bit shift for the 32-bit merge rank in [`PackedMergeCandidate`].
const RANK_SHIFT: u32 = 32;
/// Bit shift for the 16-bit left symbol position in [`PackedMergeCandidate`].
const POS_SHIFT: u32 = 16;
/// Bitmask for a 16-bit field (`0xFFFF`).
const MASK_U16: u64 = 0xFFFF;
/// Bitmask for the lower 8 bits of a symbol generation counter (`0..=255`).
const GEN_MASK_U8: u16 = 0x00FF;
/// Bit shift to pack the right symbol's 8-bit generation next to the left's 8-bit generation.
const RIGHT_GEN_SHIFT: u16 = 8;

/// Compact 12-byte symbol node in the arena doubly-linked list (5 symbols per 64B cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSymbol {
    /// Current vocabulary token ID held by this symbol.
    pub id: u32,
    /// Index of the previous live symbol, or [`NO_LINK_U16`].
    pub prev: u16,
    /// Index of the next live symbol, or [`NO_LINK_U16`].
    pub next: u16,
    /// Generation counter incremented whenever this symbol merges (`0xFFFF` = dead/absorbed).
    pub generation: u16,
}

/// Generation sentinel marking an absorbed (dead) symbol.
pub const DEAD_SYMBOL_GEN: u16 = u16::MAX;

impl ArenaSymbol {
    /// Returns the combined 16-bit generation stamp `(right_gen_u8 << 8) | left_gen_u8`.
    #[inline]
    #[must_use]
    pub const fn pair_gen_stamp(left: Self, right: Self) -> u16 {
        ((right.generation & GEN_MASK_U8) << RIGHT_GEN_SHIFT) | (left.generation & GEN_MASK_U8)
    }

    /// Returns true if both symbols are still live and hold `expected_pair_gen`.
    #[inline]
    #[must_use]
    pub const fn matches_stamp(left: Self, right: Self, expected_pair_gen: u16) -> bool {
        left.generation != DEAD_SYMBOL_GEN
            && right.generation != DEAD_SYMBOL_GEN
            && Self::pair_gen_stamp(left, right) == expected_pair_gen
    }
}

/// Single-register 64-bit BPE merge candidate for `BinaryHeap<PackedMergeCandidate>`.
///
/// Layout before bitwise inversion (`!raw`):
/// - Bits `63..32`: `rank: u32` (lower rank merges first)
/// - Bits `31..16`: `pos: u16` (ties broken left-to-right)
/// - Bits `15..0`:  `pair_gen: u16` (`(right_gen_u8 << 8) | left_gen_u8`)
///
/// Storing `!raw` makes `BinaryHeap` (a max-heap) pop the minimum `(rank, pos)` first using a
/// single `u64` integer comparison.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PackedMergeCandidate(pub u64);

impl PackedMergeCandidate {
    /// Pack `(rank, pos, pair_gen)` into an inverted `u64` min-heap entry.
    #[inline]
    #[must_use]
    pub const fn new(rank: u32, pos: u16, pair_gen: u16) -> Self {
        let raw = ((rank as u64) << RANK_SHIFT) | ((pos as u64) << POS_SHIFT) | (pair_gen as u64);
        Self(!raw)
    }

    /// Unpack `(rank, pos, pair_gen)` from this candidate.
    #[inline]
    #[must_use]
    pub const fn unpack(self) -> (u32, usize, u16) {
        let raw = !self.0;
        let rank = (raw >> RANK_SHIFT) as u32;
        let pos = ((raw >> POS_SHIFT) & MASK_U16) as usize;
        let pair_gen = (raw & MASK_U16) as u16;
        (rank, pos, pair_gen)
    }
}

/// Output sink for encoded token IDs, supporting both dynamically grown `Vec<u32>` and
/// zero-allocation fixed-capacity `&mut [u32]` buffers (e.g., mapped GPU staging slices).
pub trait TokenSink {
    /// Append a single token ID to the output.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if a fixed-capacity buffer overflows.
    fn push_token(&mut self, token: u32) -> Result<()>;

    /// Append a slice of token IDs to the output.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if a fixed-capacity buffer overflows.
    fn extend_tokens(&mut self, tokens: &[u32]) -> Result<()>;

    /// Number of tokens written so far.
    fn len(&self) -> usize;

    /// Whether zero tokens have been written so far.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl TokenSink for Vec<u32> {
    #[inline]
    fn push_token(&mut self, token: u32) -> Result<()> {
        self.push(token);
        Ok(())
    }

    #[inline]
    fn extend_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.extend_from_slice(tokens);
        Ok(())
    }

    #[inline]
    fn len(&self) -> usize {
        Self::len(self)
    }
}

/// Zero-allocation token sink writing directly into a caller-provided `&mut [u32]` slice.
#[derive(Debug)]
pub struct SliceTokenSink<'a> {
    /// Target mutable buffer (e.g. stack array or persistently mapped GPU staging memory).
    buf: &'a mut [u32],
    /// Current write cursor in `buf`.
    written: usize,
}

impl<'a> SliceTokenSink<'a> {
    /// Wrap a caller-owned `&mut [u32]` slice as a zero-allocation [`TokenSink`].
    #[must_use]
    pub const fn new(buf: &'a mut [u32]) -> Self {
        Self { buf, written: 0 }
    }

    /// Return the populated sub-slice `&[u32]`.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        self.buf.get(..self.written).unwrap_or(&[])
    }
}

impl TokenSink for SliceTokenSink<'_> {
    #[inline]
    fn push_token(&mut self, token: u32) -> Result<()> {
        let slot = self.buf.get_mut(self.written).ok_or_else(|| {
            Error::Config(format!(
                "SliceTokenSink capacity overflow at {} tokens",
                self.written
            ))
        })?;
        *slot = token;
        self.written += 1;
        Ok(())
    }

    #[inline]
    fn extend_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let end = self.written.saturating_add(tokens.len());
        let cap = self.buf.len();
        let dest = self.buf.get_mut(self.written..end).ok_or_else(|| {
            Error::Config(format!(
                "SliceTokenSink capacity overflow: need {end}, capacity {cap}"
            ))
        })?;
        dest.copy_from_slice(tokens);
        self.written = end;
        Ok(())
    }

    #[inline]
    fn len(&self) -> usize {
        self.written
    }
}

/// Options for token encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Whether to add sequence boundary special tokens (such as BOS or EOS) if configured in the tokenizer.
    pub add_special: bool,
    /// Whether to recognize special/added control token literals in the input text.
    pub parse_special: bool,
}

impl EncodeOptions {
    /// Default encoding options: `add_special = true`, `parse_special = true`.
    pub const DEFAULT: Self = Self {
        add_special: true,
        parse_special: true,
    };
    /// Encoding options with all special tokens suppressed (`L83.C.2`): `add_special = false`, `parse_special = false`.
    pub const NO_SPECIAL: Self = Self {
        add_special: false,
        parse_special: false,
    };
    /// Encoding options for trusted template continuations: recognizes special control tokens in text without re-injecting BOS/EOS.
    pub const TEMPLATE_CONTINUATION: Self = Self {
        add_special: false,
        parse_special: true,
    };

    /// Whether the text continues an earlier span, as [`Self::TEMPLATE_CONTINUATION`] does, so that
    /// its first character is not the start of the input.
    #[must_use]
    pub const fn continues_text(self) -> bool {
        self.parse_special && !self.add_special
    }
}

impl Default for EncodeOptions {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl From<bool> for EncodeOptions {
    #[inline]
    fn from(add_special: bool) -> Self {
        if add_special {
            Self::DEFAULT
        } else {
            Self::NO_SPECIAL
        }
    }
}

/// Options for token decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Whether to skip special tokens when decoding IDs back to bytes or text.
    pub skip_special: bool,
}

impl DecodeOptions {
    /// Default decoding options: `skip_special = true`.
    pub const DEFAULT: Self = Self { skip_special: true };
    /// Decoding options preserving special tokens: `skip_special = false`.
    pub const KEEP_SPECIAL: Self = Self {
        skip_special: false,
    };
}

impl Default for DecodeOptions {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl From<bool> for DecodeOptions {
    #[inline]
    fn from(skip_special: bool) -> Self {
        Self { skip_special }
    }
}

/// Session-owned reusable scratch buffers for zero-allocation tokenization and prompt plan rendering
/// (`docs/design/multimodal_tokenizer.md` §3.7, §4.4, §8, Track L68.A.3, L68.B.4).
#[derive(Debug, Default)]
pub struct EncodeScratch {
    /// Arena doubly-linked symbol list for BPE merging.
    pub(crate) symbols: Vec<ArenaSymbol>,
    /// Single-register `u64` min-heap for pending BPE merges.
    pub(crate) heap: BinaryHeap<PackedMergeCandidate>,
    /// Reusable Viterbi forward DP best-score table (`len = byte_len + 1`).
    pub(crate) dp_score: Vec<f64>,
    /// Reusable Viterbi forward DP backpointers `(prev_byte_offset, token_id)`.
    pub(crate) dp_prev: Vec<(u32, u32)>,
    /// Reusable backtrace token buffer for Unigram Viterbi path reconstruction.
    pub(crate) dp_path: Vec<u32>,
    /// Reusable string buffer for Unigram `SentencePiece` (`▁`) normalization.
    pub(crate) norm_text: String,
    /// Reusable string buffer for template formatting and text run accumulation.
    pub text_buf: String,
    /// Reusable token ID buffer for intermediate encoding passes.
    pub token_buf: Vec<u32>,
    /// Optional attached tokenizer for automated plan rendering.
    pub tokenizer: Option<std::sync::Arc<dyn crate::bpe::Tokenizer>>,
}

impl EncodeScratch {
    /// Create a new empty scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a scratch workspace sized for typical word lengths without reallocation.
    #[must_use]
    pub fn with_capacity(max_word_bytes: usize) -> Self {
        Self {
            symbols: Vec::with_capacity(max_word_bytes),
            heap: BinaryHeap::with_capacity(max_word_bytes),
            dp_score: Vec::with_capacity(max_word_bytes.saturating_add(1)),
            dp_prev: Vec::with_capacity(max_word_bytes.saturating_add(1)),
            dp_path: Vec::with_capacity(max_word_bytes),
            norm_text: String::with_capacity(max_word_bytes),
            text_buf: String::new(),
            token_buf: Vec::new(),
            tokenizer: None,
        }
    }

    /// Create a scratch workspace with word bytes and token capacities.
    #[must_use]
    pub fn with_capacities(max_text_bytes: usize, max_tokens: usize) -> Self {
        let mut scratch = Self::with_capacity(max_text_bytes);
        scratch.text_buf.reserve(max_text_bytes);
        scratch.token_buf.reserve(max_tokens);
        scratch
    }

    /// Attach a tokenizer to this scratch buffer for plan rendering.
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: std::sync::Arc<dyn crate::bpe::Tokenizer>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    /// Reset all temporary scratch buffers while preserving allocated heap capacities.
    pub fn clear(&mut self) {
        self.clear_bpe();
        self.clear_unigram();
        self.text_buf.clear();
        self.token_buf.clear();
    }

    /// Clear all scratch buffers for the next word/chunk while retaining heap capacity.
    #[inline]
    pub fn clear_bpe(&mut self) {
        self.symbols.clear();
        self.heap.clear();
    }

    /// Clear Unigram DP scratch buffers while retaining heap capacity.
    #[inline]
    pub fn clear_unigram(&mut self) {
        self.dp_score.clear();
        self.dp_prev.clear();
        self.dp_path.clear();
        self.norm_text.clear();
    }

    /// Capacity of the BPE symbols arena.
    #[must_use]
    #[inline]
    pub const fn symbols_capacity(&self) -> usize {
        self.symbols.capacity()
    }

    /// Capacity of the BPE merge heap.
    #[must_use]
    #[inline]
    pub fn heap_capacity(&self) -> usize {
        self.heap.capacity()
    }

    /// Capacity of the Unigram DP score table.
    #[must_use]
    #[inline]
    pub const fn dp_score_capacity(&self) -> usize {
        self.dp_score.capacity()
    }

    /// Capacity of the Unigram DP backpointers table.
    #[must_use]
    #[inline]
    pub const fn dp_prev_capacity(&self) -> usize {
        self.dp_prev.capacity()
    }
}

thread_local! {
 /// Per-thread reusable [`EncodeScratch`] eliminating scratch allocations on `Tokenizer::encode`.
    static THREAD_WORKSPACE: RefCell<EncodeScratch> = RefCell::new(EncodeScratch::with_capacity(256));
}

/// Execute `f` with the calling thread's reusable [`EncodeScratch`].
#[inline]
pub fn with_thread_local_scratch<R>(f: impl FnOnce(&mut EncodeScratch) -> R) -> R {
    THREAD_WORKSPACE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut ws) => f(&mut ws),
        Err(borrow_err) => {
            tracing::debug!(
                "THREAD_WORKSPACE already borrowed ({borrow_err}); using temporary scratch"
            );
            let mut fallback = EncodeScratch::default();
            f(&mut fallback)
        }
    })
}
