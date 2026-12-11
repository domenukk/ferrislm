#![forbid(unsafe_code)]
//! High-level schema constraint enforcing JSON structure during token generation.

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{Error, Result};
use flm_tokenizer::Tokenizer;

use crate::{
    constrained::{
        automaton::{AutomatonState, JsonAutomaton},
        cache::{GrammarAutomatonTarget, SchemaConstraintCache, VocabTokens},
        mask::AllowedTokensMask,
        schema::CompiledSchema,
        thinking_dfa::AhoCorasickAutomaton,
    },
    sampling::LogitsProcessor,
};

/// Maximum number of transitions retained in `state_history` for speculative rollback (`L110.K.1`).
pub const MAX_STATE_HISTORY_LEN: usize = 1024;

/// Whitespace skipped between a thinking closing tag and the first grammar byte.
const THINKING_TRAILING_WHITESPACE: [char; 4] = [' ', '\t', '\r', '\n'];

/// Pre-compiled trigger pattern for lazy grammar activation (`L143.C.1`).
#[derive(Debug, Clone)]
pub enum CompiledTrigger {
    /// Exact substring match.
    Word(String),
    /// Regular expression pattern.
    Pattern(regex::Regex),
    /// Explicit token ID.
    Token(u32),
}

/// Underlying grammar automaton engine (`L143.C.1`).
#[derive(Debug, Clone)]
pub enum ConstraintAutomaton {
    /// JSON Schema pushdown automaton.
    Json(JsonAutomaton),
    /// GBNF pushdown automaton.
    Gbnf(crate::grammar::GbnfAutomaton),
}

impl GrammarAutomatonTarget for ConstraintAutomaton {
    fn is_accepting(&self, state: &AutomatonState) -> bool {
        match self {
            Self::Json(a) => a.is_accepting(state),
            Self::Gbnf(g) => state.gbnf.as_ref().is_some_and(|s| g.is_accepting(s)),
        }
    }

    fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState> {
        match self {
            Self::Json(a) => a.transition_str(state, text),
            Self::Gbnf(g) => {
                let curr_gbnf = state.gbnf.as_ref()?;
                let next_gbnf = g.transition_str(curr_gbnf, text)?;
                let is_acc = g.is_accepting(&next_gbnf);
                Some(AutomatonState {
                    frames: Vec::new(),
                    is_accepting: is_acc,
                    is_error: false,
                    gbnf: Some(next_gbnf),
                })
            }
        }
    }
}

impl ConstraintAutomaton {
    /// Return the initial start state of the automaton.
    #[must_use]
    pub fn initial_state(&self) -> AutomatonState {
        match self {
            Self::Json(a) => a.initial_state(),
            Self::Gbnf(g) => {
                let init = g.initial_state();
                let is_acc = g.is_accepting(&init);
                AutomatonState {
                    frames: Vec::new(),
                    is_accepting: is_acc,
                    is_error: false,
                    gbnf: Some(init),
                }
            }
        }
    }

    /// Check if the state is accepting.
    #[must_use]
    pub fn is_accepting(&self, state: &AutomatonState) -> bool {
        GrammarAutomatonTarget::is_accepting(self, state)
    }

    /// Transition automaton by string slice.
    #[must_use]
    pub fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState> {
        GrammarAutomatonTarget::transition_str(self, state, text)
    }

    /// Check if token text is allowed from `state`.
    #[must_use]
    pub fn is_token_allowed(&self, state: &AutomatonState, token_text: &str) -> bool {
        match self {
            Self::Json(a) => a.is_token_allowed(state, token_text),
            Self::Gbnf(g) => state
                .gbnf
                .as_ref()
                .is_some_and(|s| g.is_token_allowed(s, token_text)),
        }
    }
}

/// Delayed structured-output grammar activation gate (`L106.A.2`, `L110.K.1`, `L143.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum GrammarGateState {
    /// Grammar constraint is disabled (logits remain unconstrained).
    Unconstrained,
    /// Waiting for the closing thinking delimiter (`</think>`, `<thought|>`, `[/THINK]`, `<|end|>`)
    /// and trailing whitespace before activating the JSON Schema automaton.
    WaitingForThinkingClose {
        /// Closing thinking delimiter to match in the generated token stream.
        close_tag: &'static str,
        /// Current Aho-Corasick state / matched bytes in `close_tag`.
        matched_bytes: usize,
        /// Whether to consume trailing whitespace (`\n`, ` `, `\t`) after `close_tag`.
        eat_trailing_ws: bool,
    },
    /// `close_tag` matched exactly at a token boundary; skipping trailing whitespace until the first
    /// grammar byte arrives. The JSON Schema automaton already constrains tokens in this phase.
    EatingTrailingWhitespace,
    /// Waiting for a lazy grammar trigger (word, pattern, or token) before activating the grammar (`L143.C.1`).
    WaitingForTrigger {
        /// Buffer of emitted output accumulated while waiting for trigger.
        buffer: String,
    },
    /// JSON Schema or GBNF pushdown automaton is actively constraining logits (`{...}`).
    #[default]
    Active,
}

/// Alias for [`GrammarGateState`] (`L106.A.2`).
pub type GrammarPhase = GrammarGateState;

impl GrammarGateState {
    /// Construct a [`GrammarGateState::WaitingForThinkingClose`] gate for `close_tag`.
    #[must_use]
    pub const fn waiting_for_thinking_close(close_tag: &'static str) -> Self {
        Self::WaitingForThinkingClose {
            close_tag,
            matched_bytes: 0,
            eat_trailing_ws: true,
        }
    }

    /// Returns `true` when the JSON Schema grammar is actively masking logits: either fully active,
    /// or the closing tag matched and only trailing whitespace may still precede the grammar.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::Active | Self::EatingTrailingWhitespace)
    }

    /// Strip the whitespace allowed between the closing tag and the grammar, opening the gate once
    /// any whitespace or grammar byte has been seen.
    fn eat_trailing_whitespace<'a>(&mut self, text: &'a str) -> &'a str {
        let trimmed = text.trim_start_matches(THINKING_TRAILING_WHITESPACE);
        if !trimmed.is_empty() || trimmed.len() < text.len() {
            *self = Self::Active;
        } else {
            *self = Self::EatingTrailingWhitespace;
        }
        trimmed
    }

    /// Feeds `text` into the gate state machine using Aho-Corasick failure links (`L110.K.1`)
    /// and returns the substring (if any) that belongs to the active JSON Schema grammar after the gate opens.
    pub fn advance_with_str<'a>(&mut self, text: &'a str) -> &'a str {
        match self {
            Self::Active => text,
            Self::EatingTrailingWhitespace => self.eat_trailing_whitespace(text),
            Self::WaitingForThinkingClose {
                close_tag,
                matched_bytes,
                eat_trailing_ws,
            } => {
                let tag_bytes = close_tag.as_bytes();
                if tag_bytes.is_empty() {
                    *self = Self::Active;
                    return text.trim_start();
                }
                let ac = AhoCorasickAutomaton::new(&[close_tag]);
                let bytes = text.as_bytes();
                let mut idx = 0usize;
                let mut matched_complete = false;

                for &b in bytes {
                    let (next_st, matched_pat) = ac.step(*matched_bytes, b);
                    *matched_bytes = next_st;
                    idx = idx.saturating_add(1);
                    if matched_pat.is_some() {
                        matched_complete = true;
                        break;
                    }
                }

                if !matched_complete {
                    return "";
                }

                // `close_tag` has been fully matched!
                let rem = text.get(idx..).unwrap_or("");
                if !*eat_trailing_ws {
                    *self = Self::Active;
                    return rem;
                }

                self.eat_trailing_whitespace(rem)
            }
            Self::Unconstrained | Self::WaitingForTrigger { .. } => "",
        }
    }
}

#[derive(Debug, Clone)]
struct ConstraintInner {
    current_state: AutomatonState,
    gate_state: GrammarGateState,
    initial_gate_state: GrammarGateState,
    lazy_triggers: Vec<CompiledTrigger>,
    preserved_tokens: Vec<String>,
    state_history: Vec<AutomatonState>,
    gate_history: Vec<GrammarGateState>,
    history_synced_len: usize,
    /// Token-history length at initialization; `sync_history` never rewinds below it.
    history_base_len: usize,
    is_initialized: bool,
}

impl ConstraintInner {
    /// Record the pre-transition `(state, gate)` pair so one [`SchemaConstraint::rollback`] step
    /// undoes exactly one fed token.
    fn push_history_entry(&mut self, prev_state: AutomatonState, prev_gate: GrammarGateState) {
        if self.state_history.len() >= MAX_STATE_HISTORY_LEN {
            self.state_history.remove(0);
            self.gate_history.remove(0);
        }
        self.state_history.push(prev_state);
        self.gate_history.push(prev_gate);
    }

    /// Undo up to `n` recorded transitions, returning how many were undone.
    fn pop_history_entries(&mut self, n: usize) -> usize {
        let mut popped = 0usize;
        while popped < n {
            let Some(prev_state) = self.state_history.pop() else {
                break;
            };
            self.current_state = prev_state;
            if let Some(prev_gate) = self.gate_history.pop() {
                self.gate_state = prev_gate;
            }
            self.history_synced_len = self.history_synced_len.saturating_sub(1);
            popped += 1;
        }
        popped
    }
}

/// A stateful schema constraint that tracks generation history and applies token bitmasks.
#[derive(Debug, Clone)]
pub struct SchemaConstraint {
    automaton: Arc<ConstraintAutomaton>,
    vocab: Arc<VocabTokens>,
    cache: Arc<RwLock<SchemaConstraintCache>>,
    inner: Arc<Mutex<ConstraintInner>>,
    dfa_token_checks: Arc<AtomicUsize>,
}

/// Alias for [`SchemaConstraint`] supporting speculative rollback (`L110.K.1`).
pub type ConstraintState = SchemaConstraint;

impl SchemaConstraint {
    /// Construct a new constraint for the compiled schema using the provided tokenizer.
    #[must_use]
    pub fn new(schema: CompiledSchema, tokenizer: &dyn Tokenizer) -> Self {
        let vocab = Arc::new(VocabTokens::from_tokenizer(tokenizer));
        Self::with_vocab_tokens(schema, vocab)
    }

    /// Construct a schema constraint from a `serde_json::Value` schema definition.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if schema parsing fails.
    pub fn from_json(schema_json: &serde_json::Value, tokenizer: &dyn Tokenizer) -> Result<Self> {
        let schema = CompiledSchema::from_json(schema_json)?;
        Ok(Self::new(schema, tokenizer))
    }

    /// Construct a schema constraint from a JSON schema string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if schema parsing fails.
    pub fn from_str(schema_str: &str, tokenizer: &dyn Tokenizer) -> Result<Self> {
        let schema = schema_str.parse::<CompiledSchema>()?;
        Ok(Self::new(schema, tokenizer))
    }

    /// Construct a generic JSON Object constraint (`{...}`).
    #[must_use]
    pub fn json_object(tokenizer: &dyn Tokenizer) -> Self {
        Self::new(CompiledSchema::json_object(), tokenizer)
    }

    /// Construct a schema constraint directly with a pre-built `VocabTokens` table.
    #[must_use]
    pub fn with_vocab_tokens(schema: CompiledSchema, vocab: Arc<VocabTokens>) -> Self {
        let automaton = ConstraintAutomaton::Json(JsonAutomaton::new(schema));
        let initial_state = automaton.initial_state();
        let cache = Arc::new(RwLock::new(SchemaConstraintCache::new(vocab.vocab_size())));
        let inner = Arc::new(Mutex::new(ConstraintInner {
            current_state: initial_state,
            gate_state: GrammarGateState::Active,
            initial_gate_state: GrammarGateState::Active,
            lazy_triggers: Vec::new(),
            preserved_tokens: Vec::new(),
            state_history: Vec::with_capacity(64),
            gate_history: Vec::with_capacity(64),
            history_synced_len: 0,
            history_base_len: 0,
            is_initialized: false,
        }));
        Self {
            automaton: Arc::new(automaton),
            vocab,
            cache,
            inner,
            dfa_token_checks: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Construct a constraint from a parsed [`crate::grammar::GbnfGrammar`] (`L143.C.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if automaton construction fails.
    pub fn from_gbnf(
        grammar: crate::grammar::GbnfGrammar,
        tokenizer: &dyn Tokenizer,
    ) -> Result<Self> {
        let automaton = crate::grammar::GbnfAutomaton::new(grammar, "root")
            .map_err(|e| Error::Config(format!("Failed to build GBNF automaton: {e}")))?;
        let vocab = Arc::new(VocabTokens::from_tokenizer(tokenizer));
        Ok(Self::with_gbnf_automaton(automaton, vocab))
    }

    /// Construct a constraint from a GBNF grammar string (`L143.C.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if GBNF parsing or automaton construction fails.
    pub fn from_gbnf_str(grammar_str: &str, tokenizer: &dyn Tokenizer) -> Result<Self> {
        let grammar = crate::grammar::GbnfGrammar::parse_gbnf(grammar_str)
            .map_err(|e| Error::Config(format!("Failed to parse GBNF grammar: {e}")))?;
        Self::from_gbnf(grammar, tokenizer)
    }

    /// Construct a schema constraint directly with a GBNF automaton and pre-built vocab table (`L143.C.1`).
    #[must_use]
    pub fn with_gbnf_automaton(
        automaton: crate::grammar::GbnfAutomaton,
        vocab: Arc<VocabTokens>,
    ) -> Self {
        let c_automaton = ConstraintAutomaton::Gbnf(automaton);
        let initial_state = c_automaton.initial_state();
        let cache = Arc::new(RwLock::new(SchemaConstraintCache::new(vocab.vocab_size())));
        let inner = Arc::new(Mutex::new(ConstraintInner {
            current_state: initial_state,
            gate_state: GrammarGateState::Active,
            initial_gate_state: GrammarGateState::Active,
            lazy_triggers: Vec::new(),
            preserved_tokens: Vec::new(),
            state_history: Vec::with_capacity(64),
            gate_history: Vec::with_capacity(64),
            history_synced_len: 0,
            history_base_len: 0,
            is_initialized: false,
        }));
        Self {
            automaton: Arc::new(c_automaton),
            vocab,
            cache,
            inner,
            dfa_token_checks: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Attach a shared atomic counter recording the number of per-token DFA transition checks (`L110.K.1`).
    #[must_use]
    pub fn with_dfa_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.dfa_token_checks = counter;
        self
    }

    /// Return the shared atomic counter tracking per-token DFA transition checks (`L110.K.1`).
    #[must_use]
    pub fn dfa_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.dfa_token_checks)
    }

    /// Return the total number of per-token DFA evaluations performed so far (`L110.K.1`).
    #[must_use]
    pub fn dfa_token_checks(&self) -> usize {
        self.dfa_token_checks.load(Ordering::Relaxed)
    }

    /// Reset the per-token DFA evaluation counter to zero (`L110.K.1`).
    pub fn reset_dfa_token_checks(&self) {
        self.dfa_token_checks.store(0, Ordering::Relaxed);
    }

    /// Configure the [`GrammarGateState`] for this schema constraint (`L106.A.2`).
    #[must_use]
    pub fn with_gate_state(self, gate_state: GrammarGateState) -> Self {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.initial_gate_state = gate_state.clone();
            guard.gate_state = gate_state;
        }
        self
    }

    /// Configure this schema constraint to delay grammar activation until `close_tag`
    /// (plus trailing whitespace) is emitted in the thinking stream (`L106.A.2`).
    #[must_use]
    pub fn with_thinking_close_tag(self, close_tag: &'static str) -> Self {
        self.with_gate_state(GrammarGateState::waiting_for_thinking_close(close_tag))
    }

    /// Configure this schema constraint for optional thinking mode (`L106.A.2`).
    #[must_use]
    pub fn for_thinking(self, thinking_enabled: bool, close_tag: &'static str) -> Self {
        if thinking_enabled {
            self.with_thinking_close_tag(close_tag)
        } else {
            self.with_gate_state(GrammarGateState::Active)
        }
    }

    /// Return the current [`GrammarGateState`] (`L106.A.2`).
    #[must_use]
    pub fn gate_state(&self) -> GrammarGateState {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.gate_state.clone()
    }

    /// Return the current [`GrammarPhase`] (`L106.A.2`).
    #[must_use]
    pub fn phase(&self) -> GrammarPhase {
        self.gate_state()
    }

    /// Return `true` if the JSON Schema grammar is currently active (`GrammarGateState::Active`).
    #[must_use]
    pub fn is_grammar_active(&self) -> bool {
        self.gate_state().is_active()
    }

    /// Configure lazy triggers and preserved tokens for this constraint (`L143.C.1`).
    #[must_use]
    pub fn with_lazy_triggers_compiled(
        self,
        triggers: Vec<CompiledTrigger>,
        preserved_tokens: Vec<String>,
    ) -> Self {
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let has_triggers = !triggers.is_empty();
            guard.lazy_triggers = triggers;
            guard.preserved_tokens = preserved_tokens;
            if has_triggers {
                let init_gate = GrammarGateState::WaitingForTrigger {
                    buffer: String::new(),
                };
                guard.initial_gate_state = init_gate.clone();
                guard.gate_state = init_gate;
            }
        }
        self
    }

    /// Configure lazy triggers from trigger specifications and preserved token strings (`L143.C.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if regex pattern compilation fails.
    pub fn with_lazy_triggers(
        self,
        triggers: &[crate::grammar::LazyTriggerSpec],
        preserved_tokens: &[String],
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(triggers.len());
        for t in triggers {
            compiled.push(t.compile()?);
        }
        Ok(self.with_lazy_triggers_compiled(compiled, preserved_tokens.to_vec()))
    }

    /// Pre-transition the constraint state with an initial prefix string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the prefix violates the schema grammar.
    pub fn with_prefix_text(self, prefix: &str) -> Result<Self> {
        self.feed_text(prefix)?;
        Ok(self)
    }

    /// Advance the constraint state by feeding a token ID (`L106.A.2`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the token is outside the constraint vocabulary or its text
    /// violates the active schema grammar.
    pub fn advance_token(&self, token_id: u32) -> Result<()> {
        let text = self.token_text(token_id)?;
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let prev_gate = guard.gate_state.clone();
        let (next_st, next_gate) = self.next_transition(
            &guard.current_state,
            &prev_gate,
            &guard.lazy_triggers,
            Some(token_id),
            text,
        )?;
        let prev_state = std::mem::replace(&mut guard.current_state, next_st);
        guard.push_history_entry(prev_state, prev_gate);
        guard.gate_state = next_gate;
        guard.is_initialized = true;
        drop(guard);
        Ok(())
    }

    fn token_text(&self, token_id: u32) -> Result<&str> {
        self.vocab.token_str(token_id).ok_or_else(|| {
            Error::Config(format!(
                "Token {token_id} is outside the constraint vocabulary of {} tokens",
                self.vocab.vocab_size()
            ))
        })
    }

    /// Feed `text` through the gate and automaton, returning the next `(state, gate)` pair.
    fn next_transition(
        &self,
        current_state: &AutomatonState,
        gate_state: &GrammarGateState,
        lazy_triggers: &[CompiledTrigger],
        token_id: Option<u32>,
        text: &str,
    ) -> Result<(AutomatonState, GrammarGateState)> {
        match gate_state {
            GrammarGateState::WaitingForTrigger { buffer } => {
                let mut new_buf = buffer.clone();
                new_buf.push_str(text);
                let mut matched = false;
                let mut rem = "";
                for trigger in lazy_triggers {
                    match trigger {
                        CompiledTrigger::Word(w) => {
                            if let Some(idx) = new_buf.find(w) {
                                matched = true;
                                rem = &new_buf[idx.saturating_add(w.len())..];
                                break;
                            }
                        }
                        CompiledTrigger::Pattern(re) => {
                            if let Some(mat) = re.find(&new_buf) {
                                matched = true;
                                rem = &new_buf[mat.end()..];
                                break;
                            }
                        }
                        CompiledTrigger::Token(t) => {
                            if token_id == Some(*t) {
                                matched = true;
                                rem = "";
                                break;
                            }
                        }
                    }
                }
                if matched {
                    let next_state = if rem.is_empty() {
                        self.automaton.initial_state()
                    } else {
                        let init_st = self.automaton.initial_state();
                        self.automaton
                            .transition_str(&init_st, rem)
                            .ok_or_else(|| {
                                Error::Config(format!("Text '{rem}' violates schema grammar"))
                            })?
                    };
                    Ok((next_state, GrammarGateState::Active))
                } else {
                    Ok((
                        current_state.clone(),
                        GrammarGateState::WaitingForTrigger { buffer: new_buf },
                    ))
                }
            }
            other => {
                let mut next_gate = other.clone();
                let active_rem = next_gate.advance_with_str(text);
                let next_state = if next_gate == GrammarGateState::Active && !active_rem.is_empty()
                {
                    self.automaton
                        .transition_str(current_state, active_rem)
                        .ok_or_else(|| {
                            Error::Config(format!("Text '{active_rem}' violates schema grammar"))
                        })?
                } else {
                    current_state.clone()
                };
                Ok((next_state, next_gate))
            }
        }
    }

    /// Advance the constraint state by feeding a string prefix directly, recording the pre-transition
    /// state in `state_history` for $O(1)$ speculative rollback (`L110.K.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the text violates the schema grammar.
    pub fn feed_text(&self, text: &str) -> Result<()> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let prev_gate = guard.gate_state.clone();
        let (next_st, next_gate) = self.next_transition(
            &guard.current_state,
            &prev_gate,
            &guard.lazy_triggers,
            None,
            text,
        )?;
        let prev_state = std::mem::replace(&mut guard.current_state, next_st);
        guard.push_history_entry(prev_state, prev_gate);
        guard.gate_state = next_gate;
        guard.is_initialized = true;
        drop(guard);
        Ok(())
    }

    /// Roll back the constraint state by `n` steps after speculative draft token rejection (`L110.K.1`).
    pub fn rollback(&self, n: usize) {
        if n == 0 {
            return;
        }
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.pop_history_entries(n) < n {
            guard.current_state = self.automaton.initial_state();
            guard.gate_state = guard.initial_gate_state.clone();
            guard.history_synced_len = 0;
        }
        drop(guard);
    }

    /// Return a deterministic 64-bit hash of the current automaton and gate state (`L110.K.1`).
    #[must_use]
    pub fn current_state_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.current_state.hash(&mut hasher);
        guard.gate_state.hash(&mut hasher);
        drop(guard);
        hasher.finish()
    }

    /// Return the bounded stack of prior automaton states (`L110.K.1`).
    #[must_use]
    pub fn state_history(&self) -> Vec<AutomatonState> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.state_history.clone()
    }

    /// Synchronize the constraint state with `token_history` (`L110.K.1`).
    ///
    /// The first call only records the history length (the prompt is not grammar output). Later
    /// calls feed every appended token through the gate and automaton and record exactly one
    /// rollback entry per token, including tokens that decode to no text. A shorter history
    /// (rejected speculative tokens, regeneration) rewinds the recorded transitions.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if an appended token is outside the vocabulary or violates the
    /// grammar (the constraint is left at the last valid token), or if the history shrank below
    /// the initialization point or further back than the retained rollback entries.
    pub fn sync_history(&self, token_history: &[u32]) -> Result<()> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.is_initialized {
            guard.history_synced_len = token_history.len();
            guard.history_base_len = token_history.len();
            guard.is_initialized = true;
            return Ok(());
        }
        let synced_len = guard.history_synced_len;
        if token_history.len() < synced_len {
            let rewind = synced_len - token_history.len();
            let rewindable = synced_len.saturating_sub(guard.history_base_len);
            if rewind > rewindable || guard.pop_history_entries(rewind) < rewind {
                return Err(Error::Config(format!(
                    "Token history shrank from {synced_len} to {} tokens, beyond the {rewindable} rewindable constraint transitions",
                    token_history.len()
                )));
            }
            return Ok(());
        }
        let appended = token_history.get(synced_len..).ok_or_else(|| {
            Error::InvalidShape(format!(
                "Synced constraint length {synced_len} exceeds token history length {}",
                token_history.len()
            ))
        })?;
        for &tok in appended {
            let text = self.token_text(tok)?;
            let prev_gate = guard.gate_state.clone();
            let (next_st, next_gate) = self
                .next_transition(
                    &guard.current_state,
                    &prev_gate,
                    &guard.lazy_triggers,
                    Some(tok),
                    text,
                )
                .map_err(|err| {
                    tracing::error!(token = tok, error = %err, "Generated token violates schema constraint");
                    err
                })?;
            let prev_state = std::mem::replace(&mut guard.current_state, next_st);
            guard.push_history_entry(prev_state, prev_gate);
            guard.gate_state = next_gate;
            guard.history_synced_len += 1;
        }
        drop(guard);
        Ok(())
    }

    /// Evaluate whether `token_id` is allowed in the current automaton state without scanning the full vocabulary (`L110.K.1`).
    #[must_use]
    pub fn is_token_allowed(&self, token_id: u32) -> bool {
        self.dfa_token_checks.fetch_add(1, Ordering::Relaxed);
        let (gate_state, current_state, preserved_tokens) = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            (
                guard.gate_state.clone(),
                guard.current_state.clone(),
                guard.preserved_tokens.clone(),
            )
        };
        if !gate_state.is_active() {
            return true;
        }
        if self.vocab.eos_id() == Some(token_id) {
            return self.automaton.is_accepting(&current_state);
        }
        let Some(text) = self.vocab.token_str(token_id) else {
            return false;
        };
        if preserved_tokens.iter().any(|pt| pt == text) {
            return true;
        }
        let grammar_text = if gate_state == GrammarGateState::EatingTrailingWhitespace {
            let trimmed = text.trim_start_matches(THINKING_TRAILING_WHITESPACE);
            if trimmed.is_empty() && !text.is_empty() {
                return true;
            }
            trimmed
        } else {
            text
        };
        if grammar_text.is_empty() {
            return false;
        }
        self.automaton
            .is_token_allowed(&current_state, grammar_text)
    }

    /// Apply the schema constraint mask to a slice of logits across the full vocabulary based on token history (`L110.K.1` fallback).
    ///
    /// # Errors
    /// Returns the [`SchemaConstraint::sync_history`] error when the history cannot be synced.
    pub fn process_logits_slice(&self, token_history: &[u32], logits: &mut [f32]) -> Result<()> {
        self.sync_history(token_history)?;
        let (gate_state, current_state) = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            (guard.gate_state.clone(), guard.current_state.clone())
        };

        if !gate_state.is_active() {
            return Ok(());
        }

        self.dfa_token_checks
            .fetch_add(self.vocab.vocab_size(), Ordering::Relaxed);
        let mask = self.get_mask_for_state(&current_state);
        mask.mask_logits(logits);
        Ok(())
    }

    /// Return the allowed tokens bitmask for the current automaton state.
    #[must_use]
    pub fn current_mask(&self) -> Arc<AllowedTokensMask> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.get_mask_for_state(&guard.current_state)
    }

    /// Return a snapshot of the current automaton state.
    #[must_use]
    pub fn current_state(&self) -> AutomatonState {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.current_state.clone()
    }

    /// Return whether the constraint has reached an accepting termination point.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.automaton.is_accepting(&guard.current_state)
    }

    /// Reset constraint back to initial state.
    pub fn reset(&self) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.current_state = self.automaton.initial_state();
        guard.gate_state = guard.initial_gate_state.clone();
        guard.state_history.clear();
        guard.gate_history.clear();
        guard.history_synced_len = 0;
        guard.history_base_len = 0;
        guard.is_initialized = false;
    }

    /// Number of unique automaton states cached.
    #[must_use]
    pub fn cached_state_count(&self) -> usize {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.cached_state_count()
    }

    /// Memory footprint of cached bitmasks in bytes.
    #[must_use]
    pub fn cache_memory_bytes(&self) -> usize {
        let guard = match self.cache.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.memory_bytes()
    }

    fn get_mask_for_state(&self, state: &AutomatonState) -> Arc<AllowedTokensMask> {
        let mut guard = match self.cache.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get_or_compute_mask(state, self.automaton.as_ref(), &self.vocab)
    }
}

impl LogitsProcessor for SchemaConstraint {
    /// Masks logits to the grammar. The trait cannot return errors, so a history that cannot be
    /// synced is logged and fails closed: every logit becomes `-inf`, which makes the sampler
    /// return a sampling error instead of emitting an unconstrained token.
    fn process_logits(&mut self, token_history: &[u32], logits: &mut [f32]) {
        if let Err(err) = self.process_logits_slice(token_history, logits) {
            tracing::error!(error = %err, "Schema constraint sync failed; masking every token");
            logits.fill(f32::NEG_INFINITY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schema_constraint_escaped_quotes_in_keys_and_reset_gate_state() {
        let schema_json = serde_json::json!({
            "type": "object",
            "properties": {
                "a\"b": {
                    "type": "string",
                    "const": "line1\nline2"
                }
            },
            "required": ["a\"b"],
            "additionalProperties": false
        });
        let schema = CompiledSchema::from_json(&schema_json).expect("schema compile");
        let vocab = Arc::new(VocabTokens::from_strings(
            vec!["{".to_owned(), "}".to_owned()],
            0,
        ));
        let constraint =
            SchemaConstraint::with_vocab_tokens(schema, vocab).with_thinking_close_tag("</think>");

        assert!(matches!(
            constraint.gate_state(),
            GrammarGateState::WaitingForThinkingClose { .. }
        ));
        constraint
            .feed_text("<think>reasoning</think>\n{\"a\\\"b\":\"line1\\nline2\"}")
            .expect("escaped key and newline string value must be accepted");
        assert_eq!(constraint.gate_state(), GrammarGateState::Active);
        assert!(constraint.is_finished());

        constraint.reset();
        assert!(
            matches!(
                constraint.gate_state(),
                GrammarGateState::WaitingForThinkingClose { .. }
            ),
            "reset() must restore initial WaitingForThinkingClose gate_state"
        );
        assert!(!constraint.is_finished());
    }
}
