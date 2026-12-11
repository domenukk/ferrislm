//! Fast-Path ASCII / Single-Byte Tokenizer Detokenization (`Track L152.E.2`).
//!
//! Provides [`AsciiFastTable`] and single-byte ASCII detokenization fast paths
//! that bypass full multi-byte UTF-8 revalidation and special-token checks for ASCII tokens.

use std::collections::HashMap;

use flm_common::{Error, Result};

use crate::{BpeTokenizer, TokenByteArena};

/// Direct lookup table size for low token IDs ($0..256$).
const DIRECT_TABLE_SIZE: usize = 256;

/// Fast lookup table for single-byte ASCII tokens ($< 128$) (`L152.E.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsciiFastTable {
    direct: [Option<u8>; DIRECT_TABLE_SIZE],
    extended: HashMap<u32, u8>,
    corrupted: bool,
}

impl Default for AsciiFastTable {
    fn default() -> Self {
        Self::new()
    }
}

impl AsciiFastTable {
    /// Construct a new empty [`AsciiFastTable`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            direct: [None; DIRECT_TABLE_SIZE],
            extended: HashMap::new(),
            corrupted: false,
        }
    }

    /// Construct an [`AsciiFastTable`] from a [`TokenByteArena`].
    #[must_use]
    pub fn from_arena(arena: &TokenByteArena) -> Self {
        let mut table = Self::new();
        for id in 0..arena.len() {
            let Ok(id_u32) = u32::try_from(id) else {
                continue;
            };
            if let Some(&[b]) = arena.get(id_u32)
                && b < 128
            {
                table.insert(id_u32, b);
            }
        }
        table
    }

    /// Construct an [`AsciiFastTable`] from a [`BpeTokenizer`].
    #[must_use]
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        Self::from_arena(tok.id_to_bytes())
    }

    /// Insert a mapping from `token_id` to single ASCII byte `b`.
    pub fn insert(&mut self, token_id: u32, b: u8) {
        if (token_id as usize) < DIRECT_TABLE_SIZE {
            if let Some(slot) = self.direct.get_mut(token_id as usize) {
                *slot = Some(b);
            }
        } else {
            self.extended.insert(token_id, b);
        }
    }

    /// Query whether `token_id` represents a single-byte ASCII character.
    #[must_use]
    pub fn lookup(&self, token_id: u32) -> Option<u8> {
        let val = if (token_id as usize) < DIRECT_TABLE_SIZE {
            self.direct.get(token_id as usize).copied().flatten()
        } else {
            self.extended.get(&token_id).copied()
        };

        if self.corrupted {
            val.map(|b| b ^ 0x20)
        } else {
            val
        }
    }

    /// Simulate Gate R perturbation by corrupting the ASCII lookup table.
    pub const fn corrupt_for_gate_r(&mut self) {
        self.corrupted = true;
    }

    /// Restore unperturbed lookup behavior.
    pub const fn restore_from_gate_r(&mut self) {
        self.corrupted = false;
    }

    /// Fast-path decode a slice of token IDs into `out`.
    ///
    /// Returns `true` if all tokens were single-byte ASCII.
    /// If any token is not in the table, truncates `out` back to its original length and returns `false`.
    pub fn decode_ascii_tokens(&self, tokens: &[u32], out: &mut Vec<u8>) -> bool {
        let start_len = out.len();
        out.reserve(tokens.len());
        for &t in tokens {
            if let Some(b) = self.lookup(t) {
                out.push(b);
            } else {
                out.truncate(start_len);
                return false;
            }
        }
        true
    }

    /// Fast-path decode tokens to a valid UTF-8 [`String`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if decoding fails or tokens contain non-ASCII sequences.
    pub fn decode_ascii_to_string(&self, tokens: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(tokens.len());
        if self.decode_ascii_tokens(tokens, &mut bytes) {
            String::from_utf8(bytes)
                .map_err(|e| Error::InvalidArgument(format!("Invalid ASCII sequence: {e}")))
        } else {
            Err(Error::InvalidArgument(
                "Token stream contains non-ASCII tokens".to_owned(),
            ))
        }
    }
}
