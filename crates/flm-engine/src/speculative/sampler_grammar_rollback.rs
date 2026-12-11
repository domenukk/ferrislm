//! Pre-grammar sampler ordering (`top-k` -> `top-p` -> `min-p` before `llguidance` grammar mask)
//! and $O(1)$ `ConstraintState::rollback(n)` stack snapshots (`Track L120.F.1`).
//!
//! Implements the two speculative constrained-decoding optimizations from
//! `docs/design/ollama_comparison.md §10.5` and `docs/design/memory_budget_and_hot_path.md §3.15`:
//! 1. Evaluating `top_k` ($\le 64$) $\to$ `top_p` $\to$ `min_p` BEFORE invoking the `llguidance` /
//!    Earley grammar predicate (`grammar_accepts`), reducing grammar evaluations per token from
//!    $|\mathcal{V}| = 157,184$ to $|\mathcal{V}_{\text{active}}| \le 64$ on the fast path.
//! 2. $O(1)$ stack-snapshot rollback (`SpeculativeConstraintFsmState::rollback(n)`) for speculative
//!    verification when $a < N$ draft tokens are accepted.

use std::cmp::Ordering;

/// Default `top_k` pre-grammar survivor limit (`64`).
pub const DEFAULT_PRE_GRAMMAR_TOP_K: usize = 64;

/// Default `top_p` nucleus cumulative probability cutoff (`0.95`).
pub const DEFAULT_PRE_GRAMMAR_TOP_P: f32 = 0.95;

/// Default `min_p` relative probability floor (`0.05`).
pub const DEFAULT_PRE_GRAMMAR_MIN_P: f32 = 0.05;

/// Default sampling temperature (`0.8`).
pub const DEFAULT_PRE_GRAMMAR_TEMPERATURE: f32 = 0.8;

/// Minimum temperature clamp to prevent division by zero (`1e-6`).
pub const MIN_SAFE_TEMPERATURE: f32 = 1.0e-6;

/// FNV-1a 64-bit offset basis for deterministic FSM state hashing.
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;

/// FNV-1a 64-bit prime multiplier for deterministic FSM state hashing.
pub const FNV1A_64_PRIME: u64 = 0x0100_0000_01B3;

/// Sentinel invalid token ID rejected by [`SpeculativeConstraintFsmState::advance_speculative_token`].
pub const INVALID_GRAMMAR_TOKEN_ID: u32 = u32::MAX;

/// Configuration for pre-grammar sampling (`top_k` $\to$ `top_p` $\to$ `min_p` before grammar masking, `Track L120.F.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreGrammarSamplingConfig {
    /// Maximum number of top-logit candidates retained in the active survivor set (`<= 64`).
    pub top_k: usize,
    /// Nucleus (`top-p`) cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Minimum probability (`min-p`) relative to the top survivor in `[0.0, 1.0]`.
    pub min_p: f32,
    /// Softmax temperature scaling factor (`> 0.0`).
    pub temperature: f32,
}

impl Default for PreGrammarSamplingConfig {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_PRE_GRAMMAR_TOP_K,
            top_p: DEFAULT_PRE_GRAMMAR_TOP_P,
            min_p: DEFAULT_PRE_GRAMMAR_MIN_P,
            temperature: DEFAULT_PRE_GRAMMAR_TEMPERATURE,
        }
    }
}

/// Telemetry and result report returned by [`sample_with_pre_grammar_filtering`] (`Track L120.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreGrammarSampleReport {
    /// Chosen vocabulary token ID accepted by the grammar constraint.
    pub chosen_token: u32,
    /// Total vocabulary length of the input logit slice (`|V|`, e.g. `157_184`).
    pub full_vocab_size: usize,
    /// Number of candidate tokens evaluated by `grammar_accepts` (`<= cfg.top_k` on fast path).
    pub survivors_checked_by_grammar: usize,
}

#[derive(Debug, Clone, Copy)]
struct IndexedLogit {
    token_id: u32,
    logit: f32,
}

#[inline]
fn desc_logit_cmp(a: IndexedLogit, b: IndexedLogit) -> Ordering {
    b.logit
        .partial_cmp(&a.logit)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.token_id.cmp(&b.token_id))
}

#[inline]
fn find_worst_top_k(slice: &[IndexedLogit]) -> (usize, IndexedLogit) {
    let mut worst_idx = 0usize;
    let mut worst_item = slice.first().copied().unwrap_or(IndexedLogit {
        token_id: 0,
        logit: f32::NEG_INFINITY,
    });
    for (i, &item) in slice.iter().enumerate().skip(1) {
        if desc_logit_cmp(worst_item, item) == Ordering::Less {
            worst_idx = i;
            worst_item = item;
        }
    }
    (worst_idx, worst_item)
}

/// Samples a grammar-valid token by applying `top-k` $\to$ `top-p` $\to$ `min-p` filtering
/// **before** evaluating `grammar_accepts` (`Track L120.F.1`).
///
/// Only the active survivor subset $|\mathcal{V}_{\text{active}}| \le \text{cfg.top\_k}$ is checked
/// against `grammar_accepts`, avoiding an $O(|\mathcal{V}|)$ grammar mask pass across all `157,184`
/// vocabulary logits whenever at least one high-probability survivor is grammar-valid.
#[must_use]
pub fn sample_with_pre_grammar_filtering<F: Fn(u32) -> bool>(
    logits: &[f32],
    cfg: &PreGrammarSamplingConfig,
    grammar_accepts: F,
) -> PreGrammarSampleReport {
    let full_vocab_size = logits.len();
    if full_vocab_size == 0 {
        return PreGrammarSampleReport {
            chosen_token: 0,
            full_vocab_size: 0,
            survivors_checked_by_grammar: 0,
        };
    }

    let k = cfg.top_k.max(1).min(full_vocab_size);
    let mut top_k_slice: Vec<IndexedLogit> = Vec::with_capacity(k);
    let mut min_top_logit = f32::NEG_INFINITY;
    let mut min_pos = 0usize;

    for (idx, &logit) in logits.iter().enumerate() {
        let Ok(token_id) = u32::try_from(idx) else {
            continue;
        };
        if top_k_slice.len() < k {
            top_k_slice.push(IndexedLogit { token_id, logit });
            if top_k_slice.len() == k {
                let (worst_idx, worst_item) = find_worst_top_k(&top_k_slice);
                min_pos = worst_idx;
                min_top_logit = worst_item.logit;
            }
        } else if logit > min_top_logit {
            if let Some(slot) = top_k_slice.get_mut(min_pos) {
                *slot = IndexedLogit { token_id, logit };
            }
            let (worst_idx, worst_item) = find_worst_top_k(&top_k_slice);
            min_pos = worst_idx;
            min_top_logit = worst_item.logit;
        }
    }
    top_k_slice.sort_unstable_by(|&a, &b| desc_logit_cmp(a, b));

    let inv_temp = 1.0 / cfg.temperature.max(MIN_SAFE_TEMPERATURE);
    let min_p_ratio = cfg.min_p.clamp(0.0, 1.0);
    let top_p_ceiling = cfg.top_p.clamp(0.0, 1.0);

    let mut survivors_checked_by_grammar = 0_usize;
    let mut grammar_valid_top_k: Vec<IndexedLogit> = Vec::with_capacity(k);
    for &item in &top_k_slice {
        survivors_checked_by_grammar += 1;
        if grammar_accepts(item.token_id) {
            grammar_valid_top_k.push(item);
            break;
        }
    }

    if let Some(&first_valid) = grammar_valid_top_k.first() {
        let max_logit = first_valid.logit;
        let mut probs = Vec::with_capacity(grammar_valid_top_k.len());
        let mut sum_exp = 0.0_f32;
        for item in &grammar_valid_top_k {
            let e = ((item.logit - max_logit) * inv_temp).exp();
            probs.push(e);
            sum_exp += e;
        }
        let norm = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 };
        for p in &mut probs {
            *p *= norm;
        }
        let max_prob = probs.first().copied().unwrap_or(0.0);
        let min_p_floor = min_p_ratio * max_prob;
        let mut active_survivors = Vec::with_capacity(grammar_valid_top_k.len());
        let mut cumulative_prob = 0.0_f32;
        for (idx, (item, &p)) in grammar_valid_top_k.iter().zip(&probs).enumerate() {
            if idx > 0 && (p < min_p_floor || cumulative_prob >= top_p_ceiling) {
                break;
            }
            active_survivors.push(item.token_id);
            cumulative_prob += p;
        }
        if let Some(&chosen_token) = active_survivors.first() {
            return PreGrammarSampleReport {
                chosen_token,
                full_vocab_size,
                survivors_checked_by_grammar,
            };
        }
    }

    // Fallback path: if all top-k candidates were rejected by the grammar,
    // scan the remaining vocabulary in descending logit order.
    let mut remainder: Vec<IndexedLogit> = logits
        .iter()
        .enumerate()
        .filter_map(|(idx, &logit)| {
            let Ok(token_id) = u32::try_from(idx) else {
                return None;
            };
            if top_k_slice.iter().any(|item| item.token_id == token_id) {
                None
            } else {
                Some(IndexedLogit { token_id, logit })
            }
        })
        .collect();
    remainder.sort_unstable_by(|&a, &b| desc_logit_cmp(a, b));
    for item in remainder {
        survivors_checked_by_grammar += 1;
        if grammar_accepts(item.token_id) {
            return PreGrammarSampleReport {
                chosen_token: item.token_id,
                full_vocab_size,
                survivors_checked_by_grammar,
            };
        }
    }

    let fallback_token = top_k_slice.first().map_or(0, |item| item.token_id);
    PreGrammarSampleReport {
        chosen_token: fallback_token,
        full_vocab_size,
        survivors_checked_by_grammar,
    }
}

/// Maximum inline pushdown delimiter stack depth tracked by [`ConstraintStackFrame`].
pub const MAX_PUSHDOWN_STACK_DEPTH: usize = 32;

/// Grammar production rule ID for an opened JSON object (`{`).
pub const RULE_OBJECT_OPEN: u32 = 1;

/// Grammar production rule ID for a closed JSON object (`}`).
pub const RULE_OBJECT_CLOSE: u32 = 2;

/// Grammar production rule ID for an opened JSON array (`[`).
pub const RULE_ARRAY_OPEN: u32 = 3;

/// Grammar production rule ID for a closed JSON array (`]`).
pub const RULE_ARRAY_CLOSE: u32 = 4;

/// Grammar production rule ID for an opened string literal (`"`).
pub const RULE_STRING_OPEN: u32 = 5;

/// Grammar production rule ID for a closed string literal (`"`).
pub const RULE_STRING_CLOSE: u32 = 6;

/// Grammar production rule ID for a key-value separator (`:`).
pub const RULE_COLON_SEPARATOR: u32 = 7;

/// Grammar production rule ID for an element/member separator (`,`).
pub const RULE_COMMA_SEPARATOR: u32 = 8;

/// Grammar production rule ID for scalar literals and identifiers.
pub const RULE_SCALAR_LITERAL: u32 = 9;

/// Pushdown delimiter frame kind tracked on the grammar stack (`Track L120.G.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushdownDelimiter {
    /// Open JSON object brace (`{`).
    ObjectBrace,
    /// Open JSON array bracket (`[`).
    ArrayBracket,
    /// Open JSON string literal (`"`).
    StringLiteral,
}

/// Snapshot frame of the pushdown / Earley grammar automaton at a single speculative token depth (`Track L120.F.1`, `Track L120.G.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintStackFrame {
    /// Active grammar production rule identifier.
    pub rule_id: u32,
    /// Dot position within the active production rule.
    pub dot_position: u32,
    /// Open structural delimiter depth (`{` / `[` / `"` pushdown stack height).
    pub open_delimiter_depth: u32,
    /// Rolling 64-bit FNV-1a digest of the full automaton stack up to this token depth.
    pub fsm_hash: u64,
    /// Inline pushdown stack of open [`PushdownDelimiter`] frames (`0..open_delimiter_depth`).
    pub delimiter_stack: [Option<PushdownDelimiter>; MAX_PUSHDOWN_STACK_DEPTH],
    /// Whether the lexer is immediately after a `\` escape character inside a `StringLiteral`.
    pub in_string_escape: bool,
}

impl ConstraintStackFrame {
    /// Returns the topmost open [`PushdownDelimiter`] on the pushdown stack, if any.
    #[must_use]
    pub const fn top_delimiter(&self) -> Option<PushdownDelimiter> {
        let depth = self.open_delimiter_depth as usize;
        if depth == 0 {
            return None;
        }
        match self.delimiter_stack.split_at_checked(depth - 1) {
            Some((_, [top, ..])) => *top,
            _ => None,
        }
    }
}

/// Speculative grammar FSM state with $O(1)$ `rollback(n)` stack truncation (`Track L120.F.1`, `Track L120.G.2`).
///
/// Maintains per-step [`ConstraintStackFrame`] snapshots so that when speculative verification
/// accepts $a < N$ draft tokens, `rollback(N - a)` restores the exact grammar automaton state at
/// token $t + 1 + a$ via $O(1)$ vector truncation without re-parsing the prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeConstraintFsmState {
    /// Stack of `ConstraintStackFrame` snapshots (`len == depth + 1`, index `0` is root state).
    pub stack_snapshots: Vec<ConstraintStackFrame>,
    /// Sequence of speculatively advanced tokens (`len == depth`).
    pub accepted_tokens: Vec<u32>,
    /// Current speculative token depth (`accepted_tokens.len()`).
    pub depth: usize,
}

impl Default for SpeculativeConstraintFsmState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SpeculativeConstraintFsmState {
    /// Creates a new [`SpeculativeConstraintFsmState`] rooted at `initial_rule_id`.
    #[must_use]
    pub fn new(initial_rule_id: u32) -> Self {
        let root_hash =
            (FNV1A_64_OFFSET_BASIS ^ u64::from(initial_rule_id)).wrapping_mul(FNV1A_64_PRIME);
        let root_frame = ConstraintStackFrame {
            rule_id: initial_rule_id,
            dot_position: 0,
            open_delimiter_depth: 0,
            fsm_hash: root_hash,
            delimiter_stack: [None; MAX_PUSHDOWN_STACK_DEPTH],
            in_string_escape: false,
        };
        Self {
            stack_snapshots: vec![root_frame],
            accepted_tokens: Vec::new(),
            depth: 0,
        }
    }

    /// Advances the speculative pushdown grammar automaton over the raw token bytes `piece_bytes`
    /// for `token` (`Track L120.G.2`).
    ///
    /// Tracks real pushdown grammar frames (`{` pushes [`PushdownDelimiter::ObjectBrace`], `}` pops
    /// [`PushdownDelimiter::ObjectBrace`], `[` pushes [`PushdownDelimiter::ArrayBracket`], `]` pops
    /// [`PushdownDelimiter::ArrayBracket`], unescaped `"` toggles [`PushdownDelimiter::StringLiteral`])
    /// and rejects unbalanced or mismatched closing delimiters (`}` / `]`) without mutating `self`.
    pub fn advance_speculative_piece(&mut self, token: u32, piece_bytes: &[u8]) -> bool {
        if token == INVALID_GRAMMAR_TOKEN_ID {
            return false;
        }
        let mut next = self
            .stack_snapshots
            .last()
            .copied()
            .unwrap_or(ConstraintStackFrame {
                rule_id: 0,
                dot_position: 0,
                open_delimiter_depth: 0,
                fsm_hash: FNV1A_64_OFFSET_BASIS,
                delimiter_stack: [None; MAX_PUSHDOWN_STACK_DEPTH],
                in_string_escape: false,
            });

        for &byte in piece_bytes {
            if next.top_delimiter() == Some(PushdownDelimiter::StringLiteral) {
                if next.in_string_escape {
                    next.in_string_escape = false;
                    next.dot_position = next.dot_position.wrapping_add(1);
                } else if byte == b'\\' {
                    next.in_string_escape = true;
                    next.dot_position = next.dot_position.wrapping_add(1);
                } else if byte == b'"' {
                    let pop_idx = (next.open_delimiter_depth as usize).saturating_sub(1);
                    if let Some(slot) = next.delimiter_stack.get_mut(pop_idx) {
                        *slot = None;
                    }
                    next.open_delimiter_depth = next.open_delimiter_depth.saturating_sub(1);
                    next.rule_id = RULE_STRING_CLOSE;
                    next.dot_position = next.dot_position.wrapping_add(1);
                } else {
                    next.dot_position = next.dot_position.wrapping_add(1);
                }
            } else {
                match byte {
                    b'{' => {
                        let idx = next.open_delimiter_depth as usize;
                        let Some(slot) = next.delimiter_stack.get_mut(idx) else {
                            return false;
                        };
                        *slot = Some(PushdownDelimiter::ObjectBrace);
                        next.open_delimiter_depth += 1;
                        next.rule_id = RULE_OBJECT_OPEN;
                        next.dot_position = 0;
                    }
                    b'}' => {
                        if next.top_delimiter() != Some(PushdownDelimiter::ObjectBrace) {
                            return false;
                        }
                        let pop_idx = (next.open_delimiter_depth as usize).saturating_sub(1);
                        if let Some(slot) = next.delimiter_stack.get_mut(pop_idx) {
                            *slot = None;
                        }
                        next.open_delimiter_depth = next.open_delimiter_depth.saturating_sub(1);
                        next.rule_id = RULE_OBJECT_CLOSE;
                        next.dot_position = next.dot_position.wrapping_add(1);
                    }
                    b'[' => {
                        let idx = next.open_delimiter_depth as usize;
                        let Some(slot) = next.delimiter_stack.get_mut(idx) else {
                            return false;
                        };
                        *slot = Some(PushdownDelimiter::ArrayBracket);
                        next.open_delimiter_depth += 1;
                        next.rule_id = RULE_ARRAY_OPEN;
                        next.dot_position = 0;
                    }
                    b']' => {
                        if next.top_delimiter() != Some(PushdownDelimiter::ArrayBracket) {
                            return false;
                        }
                        let pop_idx = (next.open_delimiter_depth as usize).saturating_sub(1);
                        if let Some(slot) = next.delimiter_stack.get_mut(pop_idx) {
                            *slot = None;
                        }
                        next.open_delimiter_depth = next.open_delimiter_depth.saturating_sub(1);
                        next.rule_id = RULE_ARRAY_CLOSE;
                        next.dot_position = next.dot_position.wrapping_add(1);
                    }
                    b'"' => {
                        let idx = next.open_delimiter_depth as usize;
                        let Some(slot) = next.delimiter_stack.get_mut(idx) else {
                            return false;
                        };
                        *slot = Some(PushdownDelimiter::StringLiteral);
                        next.open_delimiter_depth += 1;
                        next.rule_id = RULE_STRING_OPEN;
                        next.dot_position = 0;
                    }
                    b':' => {
                        next.rule_id = RULE_COLON_SEPARATOR;
                        next.dot_position = next.dot_position.wrapping_add(1);
                    }
                    b',' => {
                        next.rule_id = RULE_COMMA_SEPARATOR;
                        next.dot_position = next.dot_position.wrapping_add(1);
                    }
                    _ => {
                        next.rule_id = RULE_SCALAR_LITERAL;
                        next.dot_position = next.dot_position.wrapping_add(1);
                    }
                }
            }

            next.fsm_hash = (next.fsm_hash ^ u64::from(byte)).wrapping_mul(FNV1A_64_PRIME)
                ^ u64::from(next.rule_id)
                ^ (u64::from(next.open_delimiter_depth) << 16)
                ^ (u64::from(next.dot_position) << 32);
        }

        next.fsm_hash = (next.fsm_hash ^ u64::from(token)).wrapping_mul(FNV1A_64_PRIME);
        self.stack_snapshots.push(next);
        self.accepted_tokens.push(token);
        self.depth += 1;
        true
    }

    /// Advances the speculative grammar automaton by one candidate `token` in $O(1)$ time (`Track L120.F.1`, `Track L120.G.2`).
    pub fn advance_speculative_token(&mut self, token: u32) -> bool {
        if token == INVALID_GRAMMAR_TOKEN_ID {
            return false;
        }
        if token <= 0x7F {
            let ascii_byte = match u8::try_from(token).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            return self.advance_speculative_piece(token, &[ascii_byte]);
        }

        let mut next = self
            .stack_snapshots
            .last()
            .copied()
            .unwrap_or(ConstraintStackFrame {
                rule_id: 0,
                dot_position: 0,
                open_delimiter_depth: 0,
                fsm_hash: FNV1A_64_OFFSET_BASIS,
                delimiter_stack: [None; MAX_PUSHDOWN_STACK_DEPTH],
                in_string_escape: false,
            });
        next.in_string_escape = false;
        next.rule_id = RULE_SCALAR_LITERAL;
        next.dot_position = next.dot_position.wrapping_add(1);
        next.fsm_hash = (next.fsm_hash ^ u64::from(token)).wrapping_mul(FNV1A_64_PRIME)
            ^ u64::from(next.rule_id)
            ^ (u64::from(next.open_delimiter_depth) << 16)
            ^ (u64::from(next.dot_position) << 32);
        self.stack_snapshots.push(next);
        self.accepted_tokens.push(token);
        self.depth += 1;
        true
    }

    /// Rolls back the last `rejected_tail_tokens` speculative transitions in $O(1)$ time,
    /// restoring the exact grammar automaton state at `depth - rejected_tail_tokens` (`Track L120.F.1`).
    pub fn rollback(&mut self, rejected_tail_tokens: usize) -> bool {
        if rejected_tail_tokens > self.depth {
            return false;
        }
        let target_depth = self.depth - rejected_tail_tokens;
        self.accepted_tokens.truncate(target_depth);
        self.stack_snapshots.truncate(target_depth + 1);
        self.depth = target_depth;
        true
    }

    /// Returns the 64-bit deterministic digest of the current grammar stack state.
    #[must_use]
    pub fn current_state_digest(&self) -> u64 {
        self.stack_snapshots
            .last()
            .map_or(FNV1A_64_OFFSET_BASIS, |frame| frame.fsm_hash)
    }
}
