#![forbid(unsafe_code)]
//! Vocabulary token lookup and schema constraint mask caching.

use std::{collections::HashMap, sync::Arc};

use flm_tokenizer::Tokenizer;

use crate::constrained::{
    automaton::{AutomatonState, JsonAutomaton},
    mask::AllowedTokensMask,
};

/// Pre-decoded vocabulary lookup table for high-performance token automaton evaluation.
#[derive(Debug, Clone)]
pub struct VocabTokens {
    tokens: Vec<String>,
    eos_id: Option<u32>,
    vocab_size: usize,
}

impl VocabTokens {
    /// Construct lookup table by decoding all vocabulary tokens from a tokenizer.
    ///
    /// A tokenizer without an EOS token yields a table whose grammar can never emit EOS; the
    /// runtime rejects such tokenizers before decoding (see [`crate::Engine::eos_token_id`]).
    #[must_use]
    pub fn from_tokenizer(tokenizer: &dyn Tokenizer) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let eos_id = tokenizer.eos_token_id();
        let mut tokens = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let token_id = match u32::try_from(id) {
                Ok(tid) => tid,
                Err(err) => {
                    tracing::error!("vocab index {id} exceeds u32 range: {err}");
                    tokens.push(String::new());
                    continue;
                }
            };
            let s = match tokenizer.decode(&[token_id], false) {
                Ok(decoded) => decoded,
                Err(err) => {
                    tracing::debug!("failed to decode token {token_id}: {err}");
                    String::new()
                }
            };
            tokens.push(s);
        }
        Self {
            tokens,
            eos_id,
            vocab_size,
        }
    }

    /// Construct lookup table from explicit token strings for testing.
    #[must_use]
    pub const fn from_strings(tokens: Vec<String>, eos_id: u32) -> Self {
        let vocab_size = tokens.len();
        Self {
            tokens,
            eos_id: Some(eos_id),
            vocab_size,
        }
    }

    /// Return the vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Return the EOS token ID, or `None` if the tokenizer declares no EOS token.
    #[must_use]
    pub const fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// Get token string representation by ID.
    #[must_use]
    pub fn token_str(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        self.tokens.get(idx).map(String::as_str)
    }
}

/// Cache of `AllowedTokensMask` instances indexed by `AutomatonState`.
#[derive(Debug, Default)]
pub struct SchemaConstraintCache {
    masks: HashMap<AutomatonState, Arc<AllowedTokensMask>>,
    vocab_size: usize,
}

/// Target grammar automaton capability for mask computation (`L143.C.1`).
pub trait GrammarAutomatonTarget {
    /// Return whether state is in an accepting configuration.
    fn is_accepting(&self, state: &AutomatonState) -> bool;
    /// Attempt transitioning state by token text.
    fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState>;
}

impl GrammarAutomatonTarget for JsonAutomaton {
    fn is_accepting(&self, state: &AutomatonState) -> bool {
        self.is_accepting(state)
    }

    fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState> {
        self.transition_str(state, text)
    }
}

impl<T: GrammarAutomatonTarget + ?Sized> GrammarAutomatonTarget for Arc<T> {
    fn is_accepting(&self, state: &AutomatonState) -> bool {
        (**self).is_accepting(state)
    }

    fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState> {
        (**self).transition_str(state, text)
    }
}

impl SchemaConstraintCache {
    /// Create a new cache for the given vocabulary size.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            masks: HashMap::new(),
            vocab_size,
        }
    }

    /// Look up cached allowed token bitmask or compute and cache it lazily.
    ///
    /// # Panics
    /// Panics if an internal invariant is violated during mask insertion.
    pub fn get_or_compute_mask<A: GrammarAutomatonTarget>(
        &mut self,
        state: &AutomatonState,
        automaton: &A,
        vocab: &VocabTokens,
    ) -> Arc<AllowedTokensMask> {
        if self.vocab_size > 0 {
            debug_assert_eq!(self.vocab_size, vocab.vocab_size());
        }
        if let Some(mask) = self.masks.get(state) {
            return Arc::clone(mask);
        }

        let mask = Arc::new(compute_state_mask(state, automaton, vocab));
        let inserted_mask = Arc::clone(&mask);
        let previous = self.masks.insert(state.clone(), inserted_mask);
        assert!(
            previous.is_none(),
            "Mask should not have existed prior to insertion"
        );
        mask
    }

    /// Vocabulary size configured for this cache.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of unique states currently cached.
    #[must_use]
    pub fn cached_state_count(&self) -> usize {
        self.masks.len()
    }

    /// Total memory footprint of cached bitmasks in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.masks.values().map(|m| m.size_bytes()).sum()
    }

    /// Clear all cached masks.
    pub fn clear(&mut self) {
        self.masks.clear();
    }
}

fn compute_state_mask<A: GrammarAutomatonTarget>(
    state: &AutomatonState,
    automaton: &A,
    vocab: &VocabTokens,
) -> AllowedTokensMask {
    let mut mask = AllowedTokensMask::new_all_disallowed(vocab.vocab_size());
    let eos_id = vocab.eos_id();
    let is_accepting = automaton.is_accepting(state);

    if is_accepting && let Some(eos) = eos_id {
        mask.allow_token(eos);
    }

    for id in 0..vocab.vocab_size() {
        let Ok(token_id) = u32::try_from(id) else {
            continue;
        };
        if eos_id == Some(token_id) {
            continue;
        }
        if let Some(token_text) = vocab.token_str(token_id) {
            if token_text.is_empty() {
                continue;
            }
            if automaton.transition_str(state, token_text).is_some() {
                mask.allow_token(token_id);
            }
        }
    }

    mask
}
