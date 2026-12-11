//! Initial BPE symbol per raw byte, with bytes the vocabulary cannot represent kept explicit (`L149.B.3`).
//!
//! Byte-level vocabularies (GPT-2, Llama-3, Qwen) hold one symbol per byte, and `SentencePiece`
//! vocabularies with byte fallback hold `<0xXX>` tokens. A vocabulary without a symbol for some
//! byte cannot encode text containing it: the encoder then emits the vocabulary's declared
//! `unk_token` (Hugging Face BPE semantics) or fails with [`Error::UnencodableByte`], never a
//! stand-in id (`llama.cpp` throws in `llama_vocab::byte_to_token` as well).

use flm_common::{Error, Result};

use crate::{
    TokenByteArena,
    bpe_constants::BYTE_VOCAB_SIZE,
    flmtok::{NO_TOKEN_SENTINEL, RECOMPILE_HINT},
};

/// Initial BPE symbol per raw byte plus the vocabulary's declared unknown token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteTokenTable {
    /// Token id per byte; [`Self::MISSING`] marks a byte without a vocabulary symbol.
    ids: [u32; BYTE_VOCAB_SIZE],
    /// Token emitted for a byte without a symbol, when the vocabulary declares one.
    unk: Option<u32>,
}

impl ByteTokenTable {
    /// Stored word for a byte without a vocabulary symbol (the `.flmtok` absent-token sentinel).
    pub const MISSING: u32 = NO_TOKEN_SENTINEL;

    /// Table in which no byte has a symbol yet.
    #[must_use]
    pub const fn new(unk: Option<u32>) -> Self {
        Self {
            ids: [Self::MISSING; BYTE_VOCAB_SIZE],
            unk,
        }
    }

    /// Rebuild a table from its stored words (`.flmtok` section 3) and check it against `arena`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if an entry does not name a token whose bytes are exactly that
    /// byte, or if `unk` is outside the vocabulary.
    pub fn from_words(
        ids: [u32; BYTE_VOCAB_SIZE],
        unk: Option<u32>,
        arena: &TokenByteArena,
    ) -> Result<Self> {
        let table = Self { ids, unk };
        table.validate(arena)?;
        Ok(table)
    }

    /// Map `byte` to the vocabulary symbol `id`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `id` is the reserved [`Self::MISSING`] word.
    pub fn insert(&mut self, byte: u8, id: u32) -> Result<()> {
        if id == Self::MISSING {
            return Err(Error::Config(format!(
                "token id {id} for byte 0x{byte:02X} collides with the missing-byte marker"
            )));
        }
        let slot = self
            .ids
            .get_mut(usize::from(byte))
            .ok_or_else(|| Error::Config(format!("byte 0x{byte:02X} outside the byte table")))?;
        *slot = id;
        Ok(())
    }

    /// The vocabulary symbol for `byte`, or `None` when the vocabulary has none.
    #[must_use]
    #[inline]
    pub fn symbol(&self, byte: u8) -> Option<u32> {
        self.ids
            .get(usize::from(byte))
            .copied()
            .filter(|&id| id != Self::MISSING)
    }

    /// The token that starts BPE for `byte`: its symbol, else the declared unknown token.
    ///
    /// # Errors
    /// Returns [`Error::UnencodableByte`] if the vocabulary has neither.
    #[inline]
    pub fn resolve(&self, byte: u8) -> Result<u32> {
        self.symbol(byte)
            .or(self.unk)
            .ok_or(Error::UnencodableByte { byte })
    }

    /// The vocabulary's declared unknown token, if any.
    #[must_use]
    pub const fn unk(&self) -> Option<u32> {
        self.unk
    }

    /// Bytes without a vocabulary symbol, in ascending order.
    pub fn missing_bytes(&self) -> impl Iterator<Item = u8> + '_ {
        (0..=u8::MAX).filter(|&byte| self.symbol(byte).is_none())
    }

    /// Stored words in `.flmtok` section order ([`Self::MISSING`] for missing bytes).
    #[must_use]
    pub const fn words(&self) -> &[u32; BYTE_VOCAB_SIZE] {
        &self.ids
    }

    fn validate(&self, arena: &TokenByteArena) -> Result<()> {
        for byte in 0..=u8::MAX {
            let Some(id) = self.symbol(byte) else {
                continue;
            };
            let token_bytes = arena.get(id);
            if token_bytes != Some(&[byte][..]) {
                return Err(Error::Config(format!(
                    "byte table maps 0x{byte:02X} to token {id} with bytes {token_bytes:?}; \
                     {RECOMPILE_HINT}"
                )));
            }
        }
        if let Some(unk) = self.unk
            && arena.get(unk).is_none()
        {
            return Err(Error::Config(format!(
                "unknown token {unk} is outside the vocabulary; {RECOMPILE_HINT}"
            )));
        }
        Ok(())
    }
}
