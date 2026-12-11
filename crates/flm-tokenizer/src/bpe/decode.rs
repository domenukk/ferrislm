//! Decoding implementation for [`BpeTokenizer`] and [`Tokenizer`] trait integration.

use flm_common::{Error, Result};

use crate::{
    BpeTokenizer,
    bpe_constants::Tokenizer,
    workspace::{DecodeOptions, EncodeOptions, EncodeScratch},
};

/// Gemma-4 start-of-channel special token bytes (`soc_token`).
const GEMMA4_SOC_TOKEN_BYTES: &[u8] = b"<|channel>";
/// Gemma-4 end-of-channel special token bytes (`eoc_token`).
const GEMMA4_EOC_TOKEN_BYTES: &[u8] = b"<channel|>";

impl Tokenizer for BpeTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        self.encode_into_sink(text, options, scratch, out)
    }

    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        self.encode_to_vec(text, add_special)
    }

    fn encode_with_options(&self, text: &str, options: EncodeOptions) -> Result<Vec<u32>> {
        self.encode_to_vec(text, options)
    }

    fn encode_batch_str(&self, texts: &[&str], add_special: bool) -> Result<Vec<Vec<u32>>> {
        self.encode_batch(texts, add_special)
    }

    fn decode_into(&self, tokens: &[u32], options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        let mut in_thought_channel = false;
        for &t in tokens {
            let is_special = self.is_special_token(t);
            let token_bytes = self
                .id_to_bytes
                .get(t)
                .ok_or_else(|| Error::Config(format!("Token ID {t} not found in vocabulary")))?;
            if options.skip_special {
                if is_special && token_bytes == GEMMA4_SOC_TOKEN_BYTES {
                    in_thought_channel = true;
                    continue;
                }
                if in_thought_channel {
                    if is_special && token_bytes == GEMMA4_EOC_TOKEN_BYTES {
                        in_thought_channel = false;
                    }
                    continue;
                }
                if is_special {
                    continue;
                }
            }
            out.extend_from_slice(token_bytes);
        }

        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_tokens
    }

    fn is_eos(&self, token: u32) -> bool {
        self.eos_token == Some(token) || self.eos_tokens.contains(&token)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_token
    }
}

impl BpeTokenizer {
    /// Fast-path decode a slice of token IDs into `out` assuming single-byte ASCII tokens (`L152.E.2`).
    ///
    /// Returns `Ok(true)` if all tokens were single-byte ASCII and appended to `out`.
    /// If any token is multi-byte or special (when `options.skip_special` is true), truncates `out` back to its initial length and returns `Ok(false)`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any token ID is not in vocabulary.
    pub fn decode_fast_ascii_into(
        &self,
        tokens: &[u32],
        options: DecodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let vocab_len = self.id_to_bytes.len();
        for &t in tokens {
            let is_in_vocab = usize::try_from(t).is_ok_and(|idx| idx < vocab_len);
            if !is_in_vocab {
                return Err(Error::Config(format!(
                    "Token ID {t} not found in vocabulary"
                )));
            }
            if options.skip_special && self.is_special_token(t) {
                return Ok(false);
            }
        }
        Ok(self.with_ascii_fast_table(|table| table.decode_ascii_tokens(tokens, out)))
    }

    /// Fast-path string detokenization for ASCII token streams (`Track L152.E.2`).
    ///
    /// Bypasses UTF-8 revalidation loops when tokens are verified ASCII bytes,
    /// falling back cleanly to full [`Tokenizer::decode`] for multi-byte sequences.
    ///
    /// # Errors
    /// Returns [`Error`] if token IDs are invalid or decoding fails.
    pub fn decode_fast_ascii(&self, tokens: &[u32], skip_special: bool) -> Result<String> {
        let options = if skip_special {
            DecodeOptions::DEFAULT
        } else {
            DecodeOptions::KEEP_SPECIAL
        };
        let mut out = Vec::with_capacity(tokens.len());
        if self.decode_fast_ascii_into(tokens, options, &mut out)? {
            String::from_utf8(out)
                .map_err(|e| Error::InvalidArgument(format!("Invalid ASCII sequence: {e}")))
        } else {
            self.decode(tokens, skip_special)
        }
    }
}
