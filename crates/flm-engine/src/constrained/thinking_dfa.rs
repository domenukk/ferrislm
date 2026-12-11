#![forbid(unsafe_code)]
//! Aho-Corasick closing-tag prefix automaton (`thinkingGrammar`) composed in front of the
//! root JSON Schema pushdown automaton (`L110.K.1`).
//!
//! Matches thinking closing delimiters (`</think>`, `<|end|>`, `<thought|>`, `[/THINK]`) and
//! optional lazy grammar trigger patterns with full Aho-Corasick failure links (`fail` edges),
//! guaranteeing resilience against partial or overlapping closing tags (such as `</`, `</thi`,
//! `</think_more`, or `</thi</think>`) without false activation or missed transitions.

use std::{collections::VecDeque, sync::Arc};

use flm_common::{Error, Result, TokenId};

use crate::{
    constrained::{AutomatonState, CompiledSchema, JsonAutomaton, SchemaNode, VocabTokens},
    sampling::LogitsProcessor,
};

/// Size of the byte alphabet used by the Aho-Corasick trie (`256`).
pub const AC_ALPHABET_SIZE: usize = 256;

/// Default closing delimiters recognized by `ThinkingDfa`.
pub const DEFAULT_THINKING_DELIMITERS: &[&str] = &["</think>", "<|end|>", "<thought|>", "[/THINK]"];

/// Default opening delimiters recognized by [`ReasoningBudget`] (`L137.D.1`).
pub const DEFAULT_THINKING_OPEN_DELIMITERS: &[&str] = &["<think>", "<|thought|>", "[THINK]"];

/// Maximum continuation tokens allowed in [`ReasoningBudgetState::WaitingUtf8`] to complete a split UTF-8 codepoint (`L137.D.1`).
pub const MAX_UTF8_CONTINUATION_TOKENS: u8 = 3;

/// Error message when a token after the thinking closing tag violates the JSON Schema.
const ERR_JSON_SCHEMA_VIOLATION: &str =
    "Token after thinking closing delimiter violates JSON schema grammar";

/// State machine phases for the reasoning token budget sampler (`common/reasoning-budget.cpp`, `L137.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReasoningBudgetState {
    /// Outside a reasoning block (or unlimited budget); logits are not masked by the budget FSM.
    #[default]
    Idle,
    /// Inside `<think>...</think>`, decrementing `remaining` on each generated reasoning token.
    Counting,
    /// Budget reached `0` mid-UTF-8 codepoint; allowing up to [`MAX_UTF8_CONTINUATION_TOKENS`] (`3`)
    /// continuation tokens until `std::str::from_utf8` succeeds on the reasoning byte buffer.
    WaitingUtf8,
    /// Forcing emission of `close_sequence` (`\n</think>\n`) one token at a time by masking all other logits to `-inf`.
    Forcing,
}

#[derive(Debug, Clone)]
struct ReasoningBudgetSnapshot {
    state: ReasoningBudgetState,
    remaining: i32,
    utf8_continuation_steps: u8,
    forcing_cursor: usize,
    byte_buffer_len: usize,
    open_ac_state: usize,
    close_ac_state: usize,
    synced_history_len: usize,
}

/// Reasoning token budget state machine (`common/reasoning-budget.cpp`, `L137.D.1`).
///
/// Tracks `Idle -> Counting -> WaitingUtf8 -> Forcing -> Idle` across `<think>...</think>` blocks,
/// waiting up to 3 continuation tokens for a clean UTF-8 codepoint boundary before forcing the
/// tokenized closing sequence (`\n</think>\n`).
#[derive(Debug, Clone)]
pub struct ReasoningBudget {
    /// Maximum reasoning tokens allowed inside `<think>...</think>` (`None` or `< 0` = unlimited, `Some(0)` = immediate close).
    pub max_tokens: Option<i32>,
    /// Token sequence forced when the reasoning budget expires (e.g. tokenized `\n</think>\n`).
    pub close_sequence: Vec<TokenId>,
    state: ReasoningBudgetState,
    remaining: i32,
    utf8_continuation_steps: u8,
    forcing_cursor: usize,
    byte_buffer: Vec<u8>,
    vocab_token_bytes: Option<Arc<[Vec<u8>]>>,
    open_ac: Arc<AhoCorasickAutomaton>,
    close_ac: Arc<AhoCorasickAutomaton>,
    open_ac_state: usize,
    close_ac_state: usize,
    synced_history_len: usize,
    history: Vec<ReasoningBudgetSnapshot>,
}

fn is_valid_utf8_step_in_counting(existing_buf: &[u8], cand_bytes: &[u8]) -> bool {
    if cand_bytes.is_empty() {
        return true;
    }
    let tail_start = match std::str::from_utf8(existing_buf) {
        Ok(_) => existing_buf.len(),
        Err(err) => {
            if err.error_len().is_some() {
                return false;
            }
            err.valid_up_to()
        }
    };
    let tail = existing_buf.get(tail_start..).unwrap_or(&[]);
    let mut combined = Vec::with_capacity(tail.len() + cand_bytes.len());
    combined.extend_from_slice(tail);
    combined.extend_from_slice(cand_bytes);
    match std::str::from_utf8(&combined) {
        Ok(_) => true,
        Err(err) => err.error_len().is_none(),
    }
}

fn is_valid_utf8_continuation_in_waiting(
    existing_buf: &[u8],
    cand_bytes: &[u8],
    continuation_steps_used: u8,
) -> bool {
    if cand_bytes.is_empty() {
        return false;
    }
    let tail_start = match std::str::from_utf8(existing_buf) {
        Ok(_) => return std::str::from_utf8(cand_bytes).is_ok(),
        Err(err) => err.valid_up_to(),
    };
    let tail = existing_buf.get(tail_start..).unwrap_or(&[]);
    let mut combined = Vec::with_capacity(tail.len() + cand_bytes.len());
    combined.extend_from_slice(tail);
    combined.extend_from_slice(cand_bytes);
    match std::str::from_utf8(&combined) {
        Ok(_) => true,
        Err(err) => {
            continuation_steps_used.saturating_add(1) < MAX_UTF8_CONTINUATION_TOKENS
                && err.valid_up_to() == 0
                && err.error_len().is_none()
        }
    }
}

impl ReasoningBudget {
    /// Construct a new [`ReasoningBudget`] with `max_tokens` and tokenized `close_sequence` (`L137.D.1`).
    #[must_use]
    pub fn new(max_tokens: Option<i32>, close_sequence: Vec<TokenId>) -> Self {
        let remaining = max_tokens.unwrap_or(-1).max(0);
        Self {
            max_tokens,
            close_sequence,
            state: ReasoningBudgetState::Idle,
            remaining,
            utf8_continuation_steps: 0,
            forcing_cursor: 0,
            byte_buffer: Vec::new(),
            vocab_token_bytes: None,
            open_ac: Arc::new(AhoCorasickAutomaton::new(DEFAULT_THINKING_OPEN_DELIMITERS)),
            close_ac: Arc::new(AhoCorasickAutomaton::new(DEFAULT_THINKING_DELIMITERS)),
            open_ac_state: 0,
            close_ac_state: 0,
            synced_history_len: 0,
            history: Vec::new(),
        }
    }

    /// Attach raw vocabulary byte pieces so `WaitingUtf8` and `Counting` can mask invalid UTF-8 continuation tokens.
    #[must_use]
    pub fn with_vocab_bytes(mut self, vocab_bytes: Vec<Vec<u8>>) -> Self {
        self.vocab_token_bytes = Some(Arc::from(vocab_bytes));
        self
    }

    /// Attach a [`VocabTokens`] lookup table to this [`ReasoningBudget`].
    #[must_use]
    pub fn with_vocab_tokens(mut self, vocab: &VocabTokens) -> Self {
        let mut table = Vec::with_capacity(vocab.vocab_size());
        for idx in 0..vocab.vocab_size() {
            let Ok(id) = u32::try_from(idx) else {
                break;
            };
            let bytes = vocab
                .token_str(id)
                .map_or_else(Vec::new, |s| s.as_bytes().to_vec());
            table.push(bytes);
        }
        self.vocab_token_bytes = Some(Arc::from(table));
        self
    }

    /// Return the current [`ReasoningBudgetState`].
    #[must_use]
    pub const fn state(&self) -> ReasoningBudgetState {
        self.state
    }

    /// Return the remaining reasoning token budget in [`ReasoningBudgetState::Counting`].
    #[must_use]
    pub const fn remaining(&self) -> i32 {
        self.remaining
    }

    /// Return the number of continuation tokens consumed in [`ReasoningBudgetState::WaitingUtf8`].
    #[must_use]
    pub const fn utf8_continuation_steps(&self) -> u8 {
        self.utf8_continuation_steps
    }

    /// Return the current index inside `close_sequence` during [`ReasoningBudgetState::Forcing`].
    #[must_use]
    pub const fn forcing_cursor(&self) -> usize {
        self.forcing_cursor
    }

    /// Borrow the accumulated reasoning byte buffer for the active `<think>` block.
    #[must_use]
    pub fn byte_buffer(&self) -> &[u8] {
        &self.byte_buffer
    }

    fn save_snapshot(&mut self) {
        self.history.push(ReasoningBudgetSnapshot {
            state: self.state,
            remaining: self.remaining,
            utf8_continuation_steps: self.utf8_continuation_steps,
            forcing_cursor: self.forcing_cursor,
            byte_buffer_len: self.byte_buffer.len(),
            open_ac_state: self.open_ac_state,
            close_ac_state: self.close_ac_state,
            synced_history_len: self.synced_history_len,
        });
    }

    /// Enter a `<think>` reasoning block (`Idle -> Counting`, or `Idle -> Forcing` when `max_tokens == Some(0)`).
    pub fn enter_thinking(&mut self) {
        self.byte_buffer.clear();
        self.utf8_continuation_steps = 0;
        self.forcing_cursor = 0;
        self.open_ac_state = 0;
        self.close_ac_state = 0;
        match self.max_tokens {
            Some(0) => {
                self.remaining = 0;
                if self.close_sequence.is_empty() {
                    self.state = ReasoningBudgetState::Idle;
                } else {
                    self.state = ReasoningBudgetState::Forcing;
                }
            }
            Some(budget) if budget > 0 => {
                self.remaining = budget;
                self.state = ReasoningBudgetState::Counting;
            }
            _ => {
                self.remaining = -1;
                self.state = ReasoningBudgetState::Idle;
            }
        }
    }

    /// External trigger (`common_reasoning_budget_force`) forcing transition into `WaitingUtf8` or `Forcing` (`L137.D.1`).
    pub fn force_close(&mut self) {
        if self.close_sequence.is_empty() {
            self.state = ReasoningBudgetState::Idle;
            return;
        }
        self.remaining = 0;
        self.transition_on_zero_budget();
    }

    fn transition_on_zero_budget(&mut self) {
        if self.close_sequence.is_empty() {
            self.state = ReasoningBudgetState::Idle;
            return;
        }
        match std::str::from_utf8(&self.byte_buffer) {
            Ok(_) => {
                self.state = ReasoningBudgetState::Forcing;
                self.forcing_cursor = 0;
                self.utf8_continuation_steps = 0;
            }
            Err(err) if err.error_len().is_none() => {
                self.state = ReasoningBudgetState::WaitingUtf8;
                self.utf8_continuation_steps = 0;
            }
            Err(err) => {
                self.byte_buffer.truncate(err.valid_up_to());
                self.state = ReasoningBudgetState::Forcing;
                self.forcing_cursor = 0;
                self.utf8_continuation_steps = 0;
            }
        }
    }

    /// Advance the reasoning budget state machine with a generated token and its raw byte piece (`L137.D.1`).
    pub fn advance_token_bytes(&mut self, token_id: TokenId, token_bytes: &[u8]) {
        self.save_snapshot();
        self.synced_history_len = self.synced_history_len.saturating_add(1);
        match self.state {
            ReasoningBudgetState::Idle => {
                for (idx, &b) in token_bytes.iter().enumerate() {
                    let (next_st, matched) = self.open_ac.step(self.open_ac_state, b);
                    self.open_ac_state = next_st;
                    if matched.is_some() {
                        self.enter_thinking();
                        if let Some(rem) = token_bytes.get(idx + 1..)
                            && !rem.is_empty()
                            && self.state == ReasoningBudgetState::Counting
                        {
                            self.byte_buffer.extend_from_slice(rem);
                        }
                        break;
                    }
                }
            }
            ReasoningBudgetState::Counting => {
                self.byte_buffer.extend_from_slice(token_bytes);
                for &b in token_bytes {
                    let (next_st, matched) = self.close_ac.step(self.close_ac_state, b);
                    self.close_ac_state = next_st;
                    if matched.is_some() {
                        self.state = ReasoningBudgetState::Idle;
                        self.remaining = 0;
                        self.forcing_cursor = 0;
                        self.utf8_continuation_steps = 0;
                        return;
                    }
                }
                self.remaining = self.remaining.saturating_sub(1);
                if self.remaining <= 0 {
                    self.transition_on_zero_budget();
                }
            }
            ReasoningBudgetState::WaitingUtf8 => {
                self.byte_buffer.extend_from_slice(token_bytes);
                self.utf8_continuation_steps = self.utf8_continuation_steps.saturating_add(1);
                match std::str::from_utf8(&self.byte_buffer) {
                    Ok(_) => {
                        self.state = ReasoningBudgetState::Forcing;
                        self.forcing_cursor = 0;
                    }
                    Err(err) => {
                        if self.utf8_continuation_steps >= MAX_UTF8_CONTINUATION_TOKENS
                            || err.error_len().is_some()
                        {
                            self.byte_buffer.truncate(err.valid_up_to());
                            self.state = ReasoningBudgetState::Forcing;
                            self.forcing_cursor = 0;
                        }
                    }
                }
            }
            ReasoningBudgetState::Forcing => {
                self.byte_buffer.extend_from_slice(token_bytes);
                if self.close_sequence.get(self.forcing_cursor).copied() == Some(token_id)
                    || self.forcing_cursor < self.close_sequence.len()
                {
                    self.forcing_cursor = self.forcing_cursor.saturating_add(1);
                }
                if self.forcing_cursor >= self.close_sequence.len() {
                    self.state = ReasoningBudgetState::Idle;
                    self.forcing_cursor = 0;
                    self.utf8_continuation_steps = 0;
                }
            }
        }
    }

    /// Advance the reasoning budget state machine with a generated token and its UTF-8 string piece (`L137.D.1`).
    pub fn advance_token_str(&mut self, token_id: TokenId, token_text: &str) {
        self.advance_token_bytes(token_id, token_text.as_bytes());
    }

    /// Apply the reasoning budget mask to `logits` (`L137.D.1`).
    ///
    /// - In [`ReasoningBudgetState::Forcing`], sets all logits to `f32::NEG_INFINITY` except `close_sequence[forcing_cursor]`.
    /// - In [`ReasoningBudgetState::WaitingUtf8`], if vocabulary bytes are attached, masks out tokens that do not
    ///   validly continue/complete the trailing incomplete UTF-8 codepoint.
    /// - In [`ReasoningBudgetState::Counting`], if vocabulary bytes are attached, masks out tokens that would
    ///   introduce invalid UTF-8 byte sequences.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        match self.state {
            ReasoningBudgetState::Idle => {}
            ReasoningBudgetState::Counting => {
                if let Some(ref vocab_bytes) = self.vocab_token_bytes {
                    for (idx, slot) in logits.iter_mut().enumerate() {
                        if let Some(cand_bytes) = vocab_bytes.get(idx)
                            && !is_valid_utf8_step_in_counting(&self.byte_buffer, cand_bytes)
                        {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            ReasoningBudgetState::WaitingUtf8 => {
                if let Some(ref vocab_bytes) = self.vocab_token_bytes {
                    let mut any_allowed = false;
                    for (idx, slot) in logits.iter().enumerate() {
                        if slot.is_finite()
                            && let Some(cand_bytes) = vocab_bytes.get(idx)
                            && is_valid_utf8_continuation_in_waiting(
                                &self.byte_buffer,
                                cand_bytes,
                                self.utf8_continuation_steps,
                            )
                        {
                            any_allowed = true;
                            break;
                        }
                    }
                    if any_allowed {
                        for (idx, slot) in logits.iter_mut().enumerate() {
                            let allowed = vocab_bytes.get(idx).is_some_and(|cand_bytes| {
                                is_valid_utf8_continuation_in_waiting(
                                    &self.byte_buffer,
                                    cand_bytes,
                                    self.utf8_continuation_steps,
                                )
                            });
                            if !allowed {
                                *slot = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
            ReasoningBudgetState::Forcing => {
                let Some(&forced_tok) = self.close_sequence.get(self.forcing_cursor) else {
                    return;
                };
                let forced_idx = forced_tok.get() as usize;
                let saved = logits
                    .get(forced_idx)
                    .copied()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0_f32);
                logits.fill(f32::NEG_INFINITY);
                if let Some(slot) = logits.get_mut(forced_idx) {
                    *slot = saved;
                }
            }
        }
    }

    /// Roll back the reasoning budget FSM by `n` token transitions on speculative draft rejection (`L137.D.1`).
    pub fn rollback(&mut self, n: usize) {
        for _ in 0..n {
            if let Some(snap) = self.history.pop() {
                self.state = snap.state;
                self.remaining = snap.remaining;
                self.utf8_continuation_steps = snap.utf8_continuation_steps;
                self.forcing_cursor = snap.forcing_cursor;
                self.byte_buffer.truncate(snap.byte_buffer_len);
                self.open_ac_state = snap.open_ac_state;
                self.close_ac_state = snap.close_ac_state;
                self.synced_history_len = snap.synced_history_len;
            } else {
                break;
            }
        }
    }

    /// Reset the reasoning budget FSM back to `Idle`.
    pub fn reset(&mut self) {
        self.state = ReasoningBudgetState::Idle;
        self.remaining = self.max_tokens.unwrap_or(-1).max(0);
        self.utf8_continuation_steps = 0;
        self.forcing_cursor = 0;
        self.byte_buffer.clear();
        self.open_ac_state = 0;
        self.close_ac_state = 0;
        self.synced_history_len = 0;
        self.history.clear();
    }
}

impl LogitsProcessor for ReasoningBudget {
    fn process_logits(&mut self, token_history: &[u32], logits: &mut [f32]) {
        if token_history.len() < self.synced_history_len {
            let rewind = self.synced_history_len - token_history.len();
            self.rollback(rewind);
        } else if token_history.len() > self.synced_history_len
            && let Some(appended) = token_history.get(self.synced_history_len..)
        {
            for &raw_id in appended {
                let bytes = self
                    .vocab_token_bytes
                    .as_ref()
                    .and_then(|t| t.get(raw_id as usize))
                    .map_or_else(Vec::new, Clone::clone);
                self.advance_token_bytes(TokenId::new(raw_id), &bytes);
            }
        }
        self.apply_to_logits(logits);
    }
}

/// Execution phase of the Aho-Corasick thinking-prefix automaton.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThinkingPhase {
    /// Unconstrained reasoning phase while searching for a closing tag via Aho-Corasick.
    Thinking {
        /// Current Aho-Corasick trie node index.
        ac_state: usize,
    },
    /// Closing delimiter matched; consuming optional trailing ASCII whitespace before JSON root.
    EatingWhitespace,
    /// Strict JSON Schema mode active (`{...}`).
    ActiveJson,
}

impl Default for ThinkingPhase {
    fn default() -> Self {
        Self::Thinking { ac_state: 0 }
    }
}

/// A single node in the compiled Aho-Corasick byte automaton.
#[derive(Debug, Clone)]
pub struct AcNode {
    /// Next state for every possible input byte `0..=255`.
    pub next: [usize; AC_ALPHABET_SIZE],
    /// Failure link pointing to the longest proper suffix state in the trie.
    pub fail: usize,
    /// Matched pattern index if this state completes a closing delimiter.
    pub matched_pattern: Option<usize>,
    /// Depth of this state in bytes from the root.
    pub depth: usize,
}

impl Default for AcNode {
    fn default() -> Self {
        Self {
            next: [0usize; AC_ALPHABET_SIZE],
            fail: 0,
            matched_pattern: None,
            depth: 0,
        }
    }
}

/// Compiled Aho-Corasick multi-pattern automaton for thinking closing delimiters (`L110.K.1`).
#[derive(Debug, Clone)]
pub struct AhoCorasickAutomaton {
    nodes: Vec<AcNode>,
    patterns: Vec<String>,
    use_failure_links: bool,
}

impl AhoCorasickAutomaton {
    /// Build an Aho-Corasick automaton with failure links over `patterns`.
    #[must_use]
    pub fn new(patterns: &[&str]) -> Self {
        Self::build(patterns, true)
    }

    /// Build an Aho-Corasick automaton with configurable failure-link compilation (used for `Gate R` verification).
    #[must_use]
    pub fn build(patterns: &[&str], use_failure_links: bool) -> Self {
        let mut nodes = vec![AcNode::default()];
        let mut owned_patterns = Vec::with_capacity(patterns.len());

        for (pat_idx, &pat) in patterns.iter().enumerate() {
            owned_patterns.push(pat.to_owned());
            if pat.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for (depth_idx, &b) in pat.as_bytes().iter().enumerate() {
                let byte_idx = usize::from(b);
                let existing = match nodes
                    .get(cur)
                    .and_then(|n| n.next.get(byte_idx).copied())
                    .as_ref()
                {
                    Some(&val) => val,
                    None => 0,
                };
                if existing == 0 {
                    let new_idx = nodes.len();
                    nodes.push(AcNode {
                        depth: depth_idx + 1,
                        ..AcNode::default()
                    });
                    if let Some(slot) = nodes.get_mut(cur).and_then(|n| n.next.get_mut(byte_idx)) {
                        *slot = new_idx;
                    }
                    cur = new_idx;
                } else {
                    cur = existing;
                }
            }
            if let Some(node) = nodes.get_mut(cur) {
                node.matched_pattern = Some(pat_idx);
            }
        }

        // BFS to populate Aho-Corasick failure links (`fail`) and DFA transitions (`next`).
        let mut queue = VecDeque::new();
        for b in 0..AC_ALPHABET_SIZE {
            let child = match nodes.first().and_then(|n| n.next.get(b).copied()).as_ref() {
                Some(&val) => val,
                None => 0,
            };
            if child != 0 {
                if let Some(child_node) = nodes.get_mut(child) {
                    child_node.fail = 0;
                }
                queue.push_back(child);
            }
        }

        while let Some(u) = queue.pop_front() {
            let u_fail = nodes.get(u).map_or(0, |n| n.fail);
            for b in 0..AC_ALPHABET_SIZE {
                let v = match nodes.get(u).and_then(|n| n.next.get(b).copied()).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                let fallback_next = if use_failure_links {
                    match nodes
                        .get(u_fail)
                        .and_then(|n| n.next.get(b).copied())
                        .as_ref()
                    {
                        Some(&val) => val,
                        None => 0,
                    }
                } else {
                    0
                };
                if v != 0 {
                    let fail_matched = nodes.get(fallback_next).and_then(|n| n.matched_pattern);
                    if let Some(v_node) = nodes.get_mut(v) {
                        v_node.fail = fallback_next;
                        if v_node.matched_pattern.is_none() {
                            v_node.matched_pattern = fail_matched;
                        }
                    }
                    queue.push_back(v);
                } else if let Some(slot) = nodes.get_mut(u).and_then(|n| n.next.get_mut(b)) {
                    *slot = fallback_next;
                }
            }
        }

        Self {
            nodes,
            patterns: owned_patterns,
            use_failure_links,
        }
    }

    /// Return the number of compiled states in the Aho-Corasick trie.
    #[must_use]
    pub const fn state_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return whether failure links are enabled.
    #[must_use]
    pub const fn uses_failure_links(&self) -> bool {
        self.use_failure_links
    }

    /// Return the configured delimiter patterns.
    #[must_use]
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }

    /// Step the automaton from `state` on input `byte`, returning `(next_state, matched_pattern)`.
    #[must_use]
    pub fn step(&self, state: usize, byte: u8) -> (usize, Option<usize>) {
        let next_state = match self
            .nodes
            .get(state)
            .and_then(|n| n.next.get(usize::from(byte)).copied())
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let matched = self.nodes.get(next_state).and_then(|n| n.matched_pattern);
        (next_state, matched)
    }

    /// Return the failure link target for `state`.
    #[must_use]
    pub fn failure_link(&self, state: usize) -> usize {
        self.nodes.get(state).map_or(0, |n| n.fail)
    }
}

/// Stateful Aho-Corasick `thinkingGrammar` + [`ReasoningBudget`] + root JSON Schema DFA composer (`L110.K.1`, `L137.D.1`).
#[derive(Debug, Clone)]
pub struct ThinkingDfa {
    ac: Arc<AhoCorasickAutomaton>,
    json_automaton: Arc<JsonAutomaton>,
    phase: ThinkingPhase,
    json_state: AutomatonState,
    state_history: Vec<(ThinkingPhase, AutomatonState)>,
    reasoning_budget: Option<ReasoningBudget>,
    is_unconstrained: bool,
}

impl ThinkingDfa {
    /// Create a new `ThinkingDfa` with default thinking closing tags (`</think>`, `<|end|>`, `<thought|>`, `[/THINK]`)
    /// composed in front of `schema`.
    #[must_use]
    pub fn new(schema: CompiledSchema) -> Self {
        Self::with_delimiters(DEFAULT_THINKING_DELIMITERS, schema)
    }

    /// Create a new `ThinkingDfa` with custom closing delimiters composed in front of `schema`.
    #[must_use]
    pub fn with_delimiters(delimiters: &[&str], schema: CompiledSchema) -> Self {
        let is_unconstrained = matches!(schema.root, SchemaNode::Any);
        let ac = Arc::new(AhoCorasickAutomaton::new(delimiters));
        let json_automaton = Arc::new(JsonAutomaton::new(schema));
        let json_state = json_automaton.initial_state();
        Self {
            ac,
            json_automaton,
            phase: ThinkingPhase::Thinking { ac_state: 0 },
            json_state,
            state_history: Vec::new(),
            reasoning_budget: None,
            is_unconstrained,
        }
    }

    /// Create a `ThinkingDfa` with explicit failure-link toggle (for `Gate R` testing).
    #[must_use]
    pub fn with_failure_links_config(
        delimiters: &[&str],
        schema: CompiledSchema,
        use_failure_links: bool,
    ) -> Self {
        let is_unconstrained = matches!(schema.root, SchemaNode::Any);
        let ac = Arc::new(AhoCorasickAutomaton::build(delimiters, use_failure_links));
        let json_automaton = Arc::new(JsonAutomaton::new(schema));
        let json_state = json_automaton.initial_state();
        Self {
            ac,
            json_automaton,
            phase: ThinkingPhase::Thinking { ac_state: 0 },
            json_state,
            state_history: Vec::new(),
            reasoning_budget: None,
            is_unconstrained,
        }
    }

    /// Attach a [`ReasoningBudget`] state machine to this [`ThinkingDfa`] (`L137.D.1`).
    #[must_use]
    pub fn with_reasoning_budget(mut self, budget: ReasoningBudget) -> Self {
        self.reasoning_budget = Some(budget);
        self
    }

    /// Borrow the attached [`ReasoningBudget`], if configured (`L137.D.1`).
    #[must_use]
    pub const fn reasoning_budget(&self) -> Option<&ReasoningBudget> {
        self.reasoning_budget.as_ref()
    }

    /// Mutably borrow the attached [`ReasoningBudget`], if configured (`L137.D.1`).
    pub const fn reasoning_budget_mut(&mut self) -> Option<&mut ReasoningBudget> {
        self.reasoning_budget.as_mut()
    }

    /// Apply the attached [`ReasoningBudget`] mask to `logits` (`L137.D.1`).
    pub fn apply_reasoning_budget_to_logits(&self, logits: &mut [f32]) {
        if let Some(ref budget) = self.reasoning_budget {
            budget.apply_to_logits(logits);
        }
    }

    /// Return the current [`ThinkingPhase`].
    #[must_use]
    pub const fn phase(&self) -> ThinkingPhase {
        self.phase
    }

    /// Return `true` if the automaton is still in unconstrained thinking mode.
    #[must_use]
    pub const fn is_thinking_mode(&self) -> bool {
        matches!(self.phase, ThinkingPhase::Thinking { .. })
    }

    /// Return `true` if the closing delimiter has been seen and strict JSON Schema mode is active.
    #[must_use]
    pub const fn is_json_mode(&self) -> bool {
        matches!(
            self.phase,
            ThinkingPhase::EatingWhitespace | ThinkingPhase::ActiveJson
        )
    }

    /// Return `true` if the underlying JSON Schema automaton is in an accepting state after thinking completed.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        if self.is_unconstrained {
            return matches!(
                self.phase,
                ThinkingPhase::EatingWhitespace | ThinkingPhase::ActiveJson
            );
        }
        self.phase == ThinkingPhase::ActiveJson
            && self.json_automaton.is_accepting(&self.json_state)
    }

    /// Return the current JSON [`AutomatonState`].
    #[must_use]
    pub const fn json_state(&self) -> &AutomatonState {
        &self.json_state
    }

    /// Check whether `token_text` is allowed from the current composed state without mutating `self`.
    #[must_use]
    pub fn is_text_allowed(&self, token_text: &str) -> bool {
        if self.is_unconstrained
            && matches!(
                self.phase,
                ThinkingPhase::EatingWhitespace | ThinkingPhase::ActiveJson
            )
        {
            return true;
        }
        let mut clone = self.clone();
        match clone.feed_str(token_text) {
            Ok(()) => true,
            Err(_dfa_err) => false,
        }
    }

    /// Check whether `token_id` from `vocab` is allowed from the current composed state.
    #[must_use]
    pub fn is_token_allowed(&self, vocab: &VocabTokens, token_id: u32) -> bool {
        vocab
            .token_str(token_id)
            .is_some_and(|text| self.is_text_allowed(text))
    }

    fn advance_dfa_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.state_history
            .push((self.phase, self.json_state.clone()));
        let mut idx = 0usize;
        while idx < bytes.len() {
            match self.phase {
                ThinkingPhase::Thinking { mut ac_state } => {
                    let b = match bytes.get(idx) {
                        Some(&b) => b,
                        None => 0,
                    };
                    let (next_state, matched) = self.ac.step(ac_state, b);
                    ac_state = next_state;
                    idx += 1;
                    if matched.is_some() {
                        self.phase = ThinkingPhase::EatingWhitespace;
                    } else {
                        self.phase = ThinkingPhase::Thinking { ac_state };
                    }
                }
                ThinkingPhase::EatingWhitespace => {
                    let rem_bytes = bytes.get(idx..).unwrap_or(&[]);
                    let rem = std::str::from_utf8(rem_bytes).map_err(|err| {
                        Error::Config(format!("Post-thinking JSON token is invalid UTF-8: {err}"))
                    })?;
                    let trimmed = rem.trim_start_matches([' ', '\t', '\r', '\n']);
                    if trimmed.is_empty() {
                        return Ok(());
                    }
                    self.phase = ThinkingPhase::ActiveJson;
                    if self.is_unconstrained {
                        return Ok(());
                    }
                    let next_json = self
                        .json_automaton
                        .transition_str(&self.json_state, trimmed)
                        .ok_or_else(|| {
                            Error::Config(format!("{ERR_JSON_SCHEMA_VIOLATION}: '{trimmed}'"))
                        })?;
                    self.json_state = next_json;
                    return Ok(());
                }
                ThinkingPhase::ActiveJson => {
                    if self.is_unconstrained {
                        return Ok(());
                    }
                    let rem_bytes = bytes.get(idx..).unwrap_or(&[]);
                    let rem = std::str::from_utf8(rem_bytes).map_err(|err| {
                        Error::Config(format!("Post-thinking JSON token is invalid UTF-8: {err}"))
                    })?;
                    let next_json = self
                        .json_automaton
                        .transition_str(&self.json_state, rem)
                        .ok_or_else(|| {
                            Error::Config(format!("{ERR_JSON_SCHEMA_VIOLATION}: '{rem}'"))
                        })?;
                    self.json_state = next_json;
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Advance the composed [`ThinkingDfa`] + [`ReasoningBudget`] by a raw token byte piece (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if a post-delimiter token violates the JSON Schema grammar.
    pub fn feed_token_bytes(&mut self, token_id: TokenId, token_bytes: &[u8]) -> Result<()> {
        if let Some(ref mut budget) = self.reasoning_budget {
            budget.advance_token_bytes(token_id, token_bytes);
        }
        self.advance_dfa_bytes(token_bytes)
    }

    /// Advance the composed thinking + JSON Schema automaton by `text`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the post-delimiter suffix violates the JSON Schema grammar.
    pub fn feed_str(&mut self, text: &str) -> Result<()> {
        if let Some(ref mut budget) = self.reasoning_budget {
            budget.advance_token_str(TokenId::INVALID, text);
        }
        self.advance_dfa_bytes(text.as_bytes())
    }

    /// Roll back the composed state (including any attached [`ReasoningBudget`]) by `n` transitions (`L110.K.1`, `L137.D.1`).
    pub fn rollback(&mut self, n: usize) {
        if let Some(ref mut budget) = self.reasoning_budget {
            budget.rollback(n);
        }
        for _ in 0..n {
            if let Some((prev_phase, prev_json)) = self.state_history.pop() {
                self.phase = prev_phase;
                self.json_state = prev_json;
            } else {
                break;
            }
        }
    }

    /// Return `true` if the attached reasoning budget is actively forcing the closing delimiter (`L140.C.3`).
    #[must_use]
    pub fn is_forcing_close(&self) -> bool {
        self.reasoning_budget
            .as_ref()
            .is_some_and(|b| b.state() == ReasoningBudgetState::Forcing)
    }

    /// Return `true` if the attached reasoning budget is active (not Idle) (`L140.C.3`).
    #[must_use]
    pub fn is_budget_active(&self) -> bool {
        self.reasoning_budget
            .as_ref()
            .is_some_and(|b| b.state() != ReasoningBudgetState::Idle)
    }
}

impl LogitsProcessor for ThinkingDfa {
    fn process_logits(&mut self, token_history: &[u32], logits: &mut [f32]) {
        if let Some(ref mut budget) = self.reasoning_budget {
            budget.process_logits(token_history, logits);
        }
    }
}
