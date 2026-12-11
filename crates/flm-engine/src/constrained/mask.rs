#![forbid(unsafe_code)]
//! Allowed token bitmask computation and logit masking for constrained decoding.

use flm_common::{Error, Result};

use crate::constrained::constants::{BITS_PER_U64, BITS_SHIFT_U64, BYTES_PER_U64};

/// A fixed-size bitmask over the tokenizer vocabulary.
///
/// Bit $i = 1$ indicates that token ID $i$ is permitted by the automaton in the current state.
/// Bit $i = 0$ indicates that token ID $i$ is disallowed and will be masked with `-inf`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AllowedTokensMask {
    vocab_size: usize,
    words: Vec<u64>,
}

impl AllowedTokensMask {
    /// Create a mask with all tokens allowed.
    #[must_use]
    pub fn new_all_allowed(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(BITS_PER_U64);
        let mut words = vec![u64::MAX; num_words];
        let remainder = vocab_size % BITS_PER_U64;
        if remainder > 0
            && let Some(last) = words.last_mut()
        {
            *last = (1u64 << remainder).wrapping_sub(1);
        }
        Self { vocab_size, words }
    }

    /// Create a mask with all tokens disallowed.
    #[must_use]
    pub fn new_all_disallowed(vocab_size: usize) -> Self {
        let num_words = vocab_size.div_ceil(BITS_PER_U64);
        Self {
            vocab_size,
            words: vec![0u64; num_words],
        }
    }

    /// Total vocabulary size represented by this mask.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Check if token ID is permitted.
    #[must_use]
    pub fn is_allowed(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        let word_idx = idx >> BITS_SHIFT_U64;
        let bit_idx = idx % BITS_PER_U64;
        if let Some(&word) = self.words.get(word_idx) {
            (word & (1u64 << bit_idx)) != 0
        } else {
            false
        }
    }

    /// Mark token ID as permitted.
    pub fn allow_token(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return;
        }
        let word_idx = idx >> BITS_SHIFT_U64;
        let bit_idx = idx % BITS_PER_U64;
        if let Some(word) = self.words.get_mut(word_idx) {
            *word |= 1u64 << bit_idx;
        }
    }

    /// Mark token ID as disallowed.
    pub fn disallow_token(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return;
        }
        let word_idx = idx >> BITS_SHIFT_U64;
        let bit_idx = idx % BITS_PER_U64;
        if let Some(word) = self.words.get_mut(word_idx) {
            *word &= !(1u64 << bit_idx);
        }
    }

    /// Count total number of permitted tokens.
    #[must_use]
    pub fn count_allowed(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Memory footprint of the bitmask in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        self.words.len() * BYTES_PER_U64
    }

    /// View mask as a slice of `u64` words.
    #[must_use]
    pub fn as_u64_slice(&self) -> &[u64] {
        &self.words
    }

    /// View mask as a slice of raw bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.words)
    }

    /// Construct mask from raw bytes.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if byte buffer length does not match expected size.
    pub fn from_bytes(bytes: &[u8], vocab_size: usize) -> Result<Self> {
        let expected_bytes = vocab_size.div_ceil(BITS_PER_U64) * BYTES_PER_U64;
        if bytes.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "AllowedTokensMask byte buffer length {} does not match expected {}",
                bytes.len(),
                expected_bytes
            )));
        }
        let mut words = vec![0u64; vocab_size.div_ceil(BITS_PER_U64)];
        let dest_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        dest_bytes.copy_from_slice(bytes);
        Ok(Self { vocab_size, words })
    }

    /// Apply mask to logit buffer in-place: sets disallowed token logits to `-inf`.
    pub fn mask_logits(&self, logits: &mut [f32]) {
        let limit = logits.len().min(self.vocab_size);
        for (word_idx, &word) in self.words.iter().enumerate() {
            let base_idx = word_idx * BITS_PER_U64;
            if base_idx >= limit {
                break;
            }
            if word == u64::MAX {
                continue;
            }
            if word == 0 {
                let end = (base_idx + BITS_PER_U64).min(limit);
                if let Some(slice) = logits.get_mut(base_idx..end) {
                    slice.fill(f32::NEG_INFINITY);
                }
                continue;
            }
            let chunk_len = (limit - base_idx).min(BITS_PER_U64);
            for bit in 0..chunk_len {
                if (word & (1u64 << bit)) == 0
                    && let Some(val) = logits.get_mut(base_idx + bit)
                {
                    *val = f32::NEG_INFINITY;
                }
            }
        }
    }
}
