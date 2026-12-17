//! Target-neutral (`wasm32`-compatible) decode-level reasoning governor: thinking token budget,
//! degenerate-loop guard, forced think-close queuing, and post-think EOS logit suppression.

#![forbid(unsafe_code)]

use std::{collections::VecDeque, mem};

use flm_tokenizer::{DecodeOptions, EncodeOptions, Tokenizer, Utf8StreamDecoder};

/// Default reasoning token budget for models below [`REASONING_BUDGET_TINY_MAX_PARAMS`].
pub const DEFAULT_REASONING_BUDGET_TINY: usize = 512;
/// Default reasoning token budget for models below [`REASONING_BUDGET_SMALL_MAX_PARAMS`].
pub const DEFAULT_REASONING_BUDGET_SMALL: usize = 1536;
/// Default reasoning token budget for every larger (or unknown-size) model.
pub const DEFAULT_REASONING_BUDGET_LARGE: usize = 4096;
/// Exclusive parameter-count ceiling of the tiny budget bucket (2B parameters).
pub const REASONING_BUDGET_TINY_MAX_PARAMS: u64 = 2_000_000_000;
/// Exclusive parameter-count ceiling of the small budget bucket (8B parameters).
pub const REASONING_BUDGET_SMALL_MAX_PARAMS: u64 = 8_000_000_000;
/// Tokens of `max_tokens` reserved for the visible answer after a forced think close.
pub const REASONING_ANSWER_RESERVE_TOKENS: usize = 256;
/// Divisor capping [`REASONING_ANSWER_RESERVE_TOKENS`] at `max_tokens / divisor` for tiny limits.
pub const REASONING_ANSWER_RESERVE_MAX_FRACTION_DIVISOR: usize = 2;
/// Minimum back-to-back repeats of a token cycle that counts as a loop.
pub const LOOP_MIN_REPEATS: usize = 3;
/// Minimum total span (in tokens) of a repeated token cycle.
pub const LOOP_MIN_SPAN_TOKENS: usize = 24;
/// Longest token cycle period inspected by the exact-repetition detector.
pub const LOOP_MAX_PERIOD_TOKENS: usize = 96;
/// Recent completed reasoning lines inspected by the line-repetition detector.
pub const LOOP_LINE_WINDOW: usize = 24;
/// Minimum normalized length (in chars) of a line to count towards line repetition.
pub const LOOP_LINE_MIN_CHARS: usize = 16;
/// Occurrences of one normalized line within [`LOOP_LINE_WINDOW`] that count as a loop.
pub const LOOP_LINE_REPEAT_THRESHOLD: usize = 3;
/// Upper bound (in bytes) on the buffered in-progress reasoning line.
pub const LOOP_LINE_MAX_BYTES: usize = 1024;
/// Text force-fed before a close marker so it starts on its own line.
pub const FORCED_THINK_CLOSE_PREFIX: &str = "\n";
/// Default text force-fed after XML/bracket close markers (`</think>\n\n`, `[/THINK]\n\n`).
pub const FORCED_THINK_CLOSE_SUFFIX: &str = "\n\n";
/// Single-newline text force-fed after channel/tag close markers (Gemma 4, `DeepSeek` fullwidth).
pub const FORCED_CHANNEL_CLOSE_SUFFIX: &str = "\n";
/// Tokens the model may generate before opening a think block when the prompt did not open one.
pub const AWAIT_THINK_OPEN_MAX_TOKENS: usize = 8;
/// Trailing prompt tokens decoded to detect a template-opened think block.
pub const PROMPT_TAIL_PROBE_TOKENS: usize = 8;
/// Logit value written to suppressed EOS slots so another finite candidate is selected.
pub const SUPPRESS_EOS_LOGIT: f32 = -1.0e30;
/// Reasoning token cap for chat turns on streamed or CPU-bound models.
pub const STREAMING_REASONING_CAP_CHAT: usize = 128;
/// Reasoning token cap for tool turns on streamed or CPU-bound models.
pub const STREAMING_REASONING_CAP_TOOLS: usize = 160;
/// Reasoning token cap for very large models running on CPU.
pub const STREAMING_REASONING_CAP_HUGE_CPU: usize = 32;
/// Parameter count from which a CPU-run model uses [`STREAMING_REASONING_CAP_HUGE_CPU`].
pub const STREAMING_REASONING_HUGE_CPU_MIN_PARAMS: u64 = 20_000_000_000;

const NORMALIZE_LINE_SEP: &str = " ";
const PRE: &str = FORCED_THINK_CLOSE_PREFIX;
const SUF_XML: &str = FORCED_THINK_CLOSE_SUFFIX;
const SUF_CH: &str = FORCED_CHANNEL_CLOSE_SUFFIX;
const DEEPSEEK_FW_OPEN: &str = "<\u{ff5c}thought\u{ff5c}>";
const DEEPSEEK_FW_CLOSE: &str = "<\u{ff5c}/thought\u{ff5c}>";

const fn max_marker_tail_keep_bytes() -> usize {
    let mut max_len = 0usize;
    let mut rest = THINK_MARKER_PAIRS;
    while let Some((pair, tail)) = rest.split_first() {
        if pair.open.len() > max_len {
            max_len = pair.open.len();
        }
        if pair.close.len() > max_len {
            max_len = pair.close.len();
        }
        rest = tail;
    }
    max_len.saturating_sub(1)
}

const MAX_MARKER_TAIL_KEEP_BYTES: usize = max_marker_tail_keep_bytes();

#[derive(Debug, Clone, Copy)]
struct OpenMarkerMatch {
    pair: usize,
    after_open_end: usize,
    closed_answer_visible: Option<bool>,
}

/// Strongly-typed thinking delimiter pair and its forced-close framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkMarkerPair {
    /// Opening delimiter (e.g. `<think>`, `<|channel>thought`).
    pub open: &'static str,
    /// Closing delimiter (e.g. `</think>`, `<channel|>`).
    pub close: &'static str,
    /// Text force-fed immediately before `close`.
    pub forced_prefix: &'static str,
    /// Text force-fed immediately after `close`.
    pub forced_suffix: &'static str,
}

impl ThinkMarkerPair {
    /// Construct a [`ThinkMarkerPair`] at compile time.
    #[must_use]
    pub const fn new(
        open: &'static str,
        close: &'static str,
        forced_prefix: &'static str,
        forced_suffix: &'static str,
    ) -> Self {
        Self {
            open,
            close,
            forced_prefix,
            forced_suffix,
        }
    }
}

/// Supported thinking delimiter pairs the governor can track and force-close.
pub const THINK_MARKER_PAIRS: &[ThinkMarkerPair] = &[
    ThinkMarkerPair::new("<think>", "</think>", PRE, SUF_XML),
    ThinkMarkerPair::new("[THINK]", "[/THINK]", PRE, SUF_XML),
    ThinkMarkerPair::new("<|channel>thought", "<channel|>", PRE, SUF_CH),
    ThinkMarkerPair::new("<|thought>", "<thought|>", PRE, SUF_CH),
    ThinkMarkerPair::new(DEEPSEEK_FW_OPEN, DEEPSEEK_FW_CLOSE, PRE, SUF_CH),
];

/// Default reasoning budget for a model with roughly `params` total parameters (`0` = unknown).
#[must_use]
pub const fn default_reasoning_budget_for_params(params: u64) -> usize {
    if params == 0 {
        DEFAULT_REASONING_BUDGET_LARGE
    } else if params < REASONING_BUDGET_TINY_MAX_PARAMS {
        DEFAULT_REASONING_BUDGET_TINY
    } else if params < REASONING_BUDGET_SMALL_MAX_PARAMS {
        DEFAULT_REASONING_BUDGET_SMALL
    } else {
        DEFAULT_REASONING_BUDGET_LARGE
    }
}
/// Resolve the effective reasoning budget while reserving visible-answer headroom.
#[must_use]
pub fn resolve_reasoning_budget(requested: Option<usize>, params: u64, max_tokens: usize) -> usize {
    let size_default = default_reasoning_budget_for_params(params);
    let budget = requested.map_or(size_default, |r| r.min(size_default));
    let half_max = max_tokens
        .checked_div(REASONING_ANSWER_RESERVE_MAX_FRACTION_DIVISOR)
        .unwrap_or_else(|| {
            tracing::debug!("REASONING_ANSWER_RESERVE_MAX_FRACTION_DIVISOR is zero");
            0
        });
    budget.min(max_tokens.saturating_sub(REASONING_ANSWER_RESERVE_TOKENS.min(half_max)))
}

/// Resolve an explicit user-supplied `--reasoning-budget` against `max_tokens` while reserving
/// visible-answer headroom so the model still has tokens to emit an answer after `</think>`.
#[must_use]
pub fn resolve_explicit_reasoning_budget(requested: usize, max_tokens: usize) -> usize {
    let half_max = max_tokens
        .checked_div(REASONING_ANSWER_RESERVE_MAX_FRACTION_DIVISOR)
        .unwrap_or_else(|| {
            tracing::debug!("REASONING_ANSWER_RESERVE_MAX_FRACTION_DIVISOR is zero");
            0
        });
    requested.min(max_tokens.saturating_sub(REASONING_ANSWER_RESERVE_TOKENS.min(half_max)))
}

/// Build a [`ReasoningGovernor`] for a prompt token sequence using `budget` reasoning tokens,
/// starting inside the opened think pair when the prompt tail already opened one.
#[must_use]
pub fn build_reasoning_governor_for_prompt(
    tokenizer: &dyn Tokenizer,
    prompt_tokens: &[u32],
    budget: usize,
) -> ReasoningGovernor {
    let tail_start = prompt_tokens.len().saturating_sub(PROMPT_TAIL_PROBE_TOKENS);
    let tail = prompt_tokens.get(tail_start..).unwrap_or(prompt_tokens);
    let mut tail_bytes = Vec::new();
    let opened_pair = match tokenizer.decode_into(
        tail,
        DecodeOptions::KEEP_SPECIAL,
        &mut tail_bytes,
    ) {
        Ok(()) => think_pair_opened_by_prompt_tail(&String::from_utf8_lossy(&tail_bytes)),
        Err(err) => {
            tracing::debug!(error = %err, "Prompt tail decode failed; awaiting model think open");
            None
        }
    };
    opened_pair.map_or_else(
        || ReasoningGovernor::awaiting_open(budget),
        |pair| ReasoningGovernor::inside_think(pair, budget),
    )
}
/// Reasoning token cap for a request without an explicit budget on a non-resident or CPU model.
#[must_use]
pub const fn streaming_reasoning_cap(force_cpu: bool, params: u64, has_tools: bool) -> usize {
    if force_cpu && params >= STREAMING_REASONING_HUGE_CPU_MIN_PARAMS {
        STREAMING_REASONING_CAP_HUGE_CPU
    } else if has_tools {
        STREAMING_REASONING_CAP_TOOLS
    } else {
        STREAMING_REASONING_CAP_CHAT
    }
}

/// Architecture dimensions used to approximate a checkpoint's total parameter count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelParamShape {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden (residual stream) width.
    pub hidden_size: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Dense MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads.
    pub num_kv_heads: usize,
    /// Per-head dimension (`0` derives `hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// Number of routed experts (`0` for dense models).
    pub num_experts: usize,
    /// Routed-expert MLP intermediate width.
    pub moe_intermediate_size: usize,
    /// Number of always-on shared experts.
    pub num_shared_experts: usize,
    /// Shared-expert MLP intermediate width.
    pub shared_expert_intermediate_size: usize,
    /// Number of leading dense layers in an MoE model.
    pub first_k_dense: usize,
}

fn to_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| {
        tracing::debug!(error = %err, v, "ModelParamShape usize overflow");
        u64::MAX
    })
}

impl ModelParamShape {
    /// Approximate total parameter count (embeddings + attention + MLP/experts).
    #[must_use]
    pub fn estimate_total_params(&self) -> u64 {
        let h = to_u64(self.hidden_size);
        let qh = to_u64(self.num_attention_heads);
        let hd = if self.head_dim > 0 {
            to_u64(self.head_dim)
        } else {
            h.checked_div(qh).unwrap_or_else(|| {
                tracing::debug!(h, "num_attention_heads is zero when deriving head_dim");
                0
            })
        };
        let kvh = to_u64(if self.num_kv_heads > 0 {
            self.num_kv_heads
        } else {
            self.num_attention_heads
        });
        let attn = h.saturating_mul(qh.saturating_add(kvh)).saturating_mul(hd);
        let dense_mlp = h.saturating_mul(to_u64(self.intermediate_size));
        let routed = to_u64(self.num_experts).saturating_mul(to_u64(self.moe_intermediate_size));
        let shared = to_u64(self.num_shared_experts)
            .saturating_mul(to_u64(self.shared_expert_intermediate_size));
        let moe_mlp = h.saturating_mul(routed.saturating_add(shared));
        let dense_l = if self.num_experts == 0 {
            self.num_layers
        } else {
            self.first_k_dense.min(self.num_layers)
        };
        let moe_l = self.num_layers.saturating_sub(dense_l);
        to_u64(self.vocab_size)
            .saturating_mul(h)
            .saturating_add(to_u64(self.num_layers).saturating_mul(attn.saturating_mul(2)))
            .saturating_add(to_u64(dense_l).saturating_mul(dense_mlp.saturating_mul(3)))
            .saturating_add(to_u64(moe_l).saturating_mul(moe_mlp.saturating_mul(3)))
    }
}

/// Why the governor force-closed a reasoning block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForceCloseReason {
    /// The reasoning token budget was exhausted.
    Budget,
    /// Degenerate repetition was detected inside the reasoning block.
    Loop,
}

/// Decision returned by [`ReasoningGovernor::observe`] for one generated token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorAction {
    /// Keep decoding normally.
    Continue,
    /// Force-feed the think-close marker and continue with the visible answer.
    ForceClose {
        /// Trigger of the forced close.
        reason: ForceCloseReason,
        /// Close marker of the active thinking dialect (e.g. `</think>`, `<channel|>`).
        close_marker: &'static str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Inert,
    AwaitingOpen { observed: usize },
    Reasoning { pair: usize },
    Answer,
}

/// Pure per-request reasoning budget and loop-detection state machine.
#[derive(Debug, Clone)]
pub struct ReasoningGovernor {
    phase: Phase,
    budget: usize,
    reasoning_tokens: usize,
    recent_tokens: VecDeque<u32>,
    recent_lines: VecDeque<String>,
    current_line: String,
    marker_tail: String,
    forced_close: Option<ForceCloseReason>,
    think_closed: bool,
    answer_has_content: bool,
}

impl ReasoningGovernor {
    /// Governor that never intervenes (thinking disabled / non-reasoning request).
    #[must_use]
    pub const fn inert() -> Self {
        Self::with_phase(Phase::Inert, 0)
    }
    /// Governor for a request whose prompt already opened `THINK_MARKER_PAIRS[pair]`.
    #[must_use]
    pub const fn inside_think(pair: usize, budget: usize) -> Self {
        if pair < THINK_MARKER_PAIRS.len() {
            Self::with_phase(Phase::Reasoning { pair }, budget)
        } else {
            Self::inert()
        }
    }
    /// Governor waiting for the model to open a think block within [`AWAIT_THINK_OPEN_MAX_TOKENS`].
    #[must_use]
    pub const fn awaiting_open(budget: usize) -> Self {
        Self::with_phase(Phase::AwaitingOpen { observed: 0 }, budget)
    }
    const fn with_phase(phase: Phase, budget: usize) -> Self {
        Self {
            phase,
            budget,
            reasoning_tokens: 0,
            recent_tokens: VecDeque::new(),
            recent_lines: VecDeque::new(),
            current_line: String::new(),
            marker_tail: String::new(),
            forced_close: None,
            think_closed: false,
            answer_has_content: false,
        }
    }
    /// Number of tokens observed inside the reasoning block so far.
    #[must_use]
    pub const fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
    /// Effective reasoning token budget.
    #[must_use]
    pub const fn budget(&self) -> usize {
        self.budget
    }
    /// Whether the governor currently classifies generated tokens as reasoning.
    #[must_use]
    pub const fn is_reasoning(&self) -> bool {
        matches!(self.phase, Phase::Reasoning { .. })
    }
    /// Reason of the forced close, if the governor intervened.
    #[must_use]
    pub const fn forced_close(&self) -> Option<ForceCloseReason> {
        self.forced_close
    }
    /// Whether a think block has closed and no visible answer text has been generated since.
    #[must_use]
    pub const fn awaits_answer_content(&self) -> bool {
        self.think_closed && !self.answer_has_content
    }
    /// Observe one sampled token and decide whether to force-close reasoning.
    pub fn observe(&mut self, token: u32, text: &str) -> GovernorAction {
        match self.phase {
            Phase::Inert => GovernorAction::Continue,
            Phase::Answer => {
                if self.awaits_answer_content() && is_visible_answer_text(text) {
                    self.answer_has_content = true;
                }
                GovernorAction::Continue
            }
            Phase::AwaitingOpen { observed } => self.observe_awaiting_open(observed, text),
            Phase::Reasoning { pair } => self.observe_reasoning(pair, token, text),
        }
    }

    fn observe_awaiting_open(&mut self, observed: usize, text: &str) -> GovernorAction {
        self.marker_tail.push_str(text);
        let matched = THINK_MARKER_PAIRS.iter().enumerate().find_map(|(pair, m)| {
            let pos = self.marker_tail.find(m.open)?;
            let after_open_end = pos.saturating_add(m.open.len());
            let after = self.marker_tail.get(after_open_end..)?;
            let closed_answer_visible = after.rfind(m.close).map(|cidx| {
                after
                    .get(cidx.saturating_add(m.close.len())..)
                    .is_some_and(is_visible_answer_text)
            });
            Some(OpenMarkerMatch {
                pair,
                after_open_end,
                closed_answer_visible,
            })
        });
        if let Some(m) = matched {
            if let Some(answer_visible) = m.closed_answer_visible {
                self.phase = Phase::Answer;
                self.think_closed = true;
                self.answer_has_content = answer_visible;
                self.marker_tail.clear();
            } else {
                self.phase = Phase::Reasoning { pair: m.pair };
                self.marker_tail.drain(..m.after_open_end);
                self.trim_marker_tail();
            }
        } else {
            self.trim_marker_tail();
            let next = observed.saturating_add(1);
            self.phase = if next >= AWAIT_THINK_OPEN_MAX_TOKENS {
                Phase::Answer
            } else {
                Phase::AwaitingOpen { observed: next }
            };
        }
        GovernorAction::Continue
    }

    fn observe_reasoning(&mut self, pair: usize, token: u32, text: &str) -> GovernorAction {
        let Some(marker) = THINK_MARKER_PAIRS.get(pair) else {
            self.phase = Phase::Inert;
            return GovernorAction::Continue;
        };
        let close_marker = marker.close;
        self.marker_tail.push_str(text);
        if let Some(cidx) = self.marker_tail.rfind(close_marker) {
            let after_close = cidx.saturating_add(close_marker.len());
            let answer_visible = self
                .marker_tail
                .get(after_close..)
                .is_some_and(is_visible_answer_text);
            self.phase = Phase::Answer;
            self.think_closed = true;
            self.answer_has_content = answer_visible;
            self.marker_tail.clear();
            return GovernorAction::Continue;
        }
        self.trim_marker_tail();
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
        if self.recent_tokens.len() >= LOOP_MAX_PERIOD_TOKENS.saturating_mul(LOOP_MIN_REPEATS) {
            debug_assert!(self.recent_tokens.pop_front().is_some());
        }
        self.recent_tokens.push_back(token);
        let reason = if self.push_text_lines(text) || self.has_token_cycle() {
            Some(ForceCloseReason::Loop)
        } else if self.reasoning_tokens >= self.budget {
            Some(ForceCloseReason::Budget)
        } else {
            None
        };
        reason.map_or(GovernorAction::Continue, |reason| {
            self.phase = Phase::Answer;
            self.think_closed = true;
            self.forced_close = Some(reason);
            GovernorAction::ForceClose {
                reason,
                close_marker,
            }
        })
    }

    fn trim_marker_tail(&mut self) {
        let len = self.marker_tail.len();
        if len <= MAX_MARKER_TAIL_KEEP_BYTES {
            return;
        }
        let mut start = len - MAX_MARKER_TAIL_KEEP_BYTES;
        while !self.marker_tail.is_char_boundary(start) {
            start = start.saturating_sub(1);
        }
        if start > 0 {
            self.marker_tail.drain(..start);
        }
    }

    fn has_token_cycle(&self) -> bool {
        let n = self.recent_tokens.len();
        for period in 1..=LOOP_MAX_PERIOD_TOKENS {
            if period.saturating_mul(LOOP_MIN_REPEATS) > n {
                break;
            }
            let repeats = LOOP_MIN_REPEATS.max(LOOP_MIN_SPAN_TOKENS.div_ceil(period));
            let span = period.saturating_mul(repeats);
            if span <= n
                && (n - span + period..n).all(|i| {
                    let prev = i.checked_sub(period);
                    self.recent_tokens.get(i) == prev.and_then(|j| self.recent_tokens.get(j))
                })
            {
                return true;
            }
        }
        false
    }

    fn push_text_lines(&mut self, text: &str) -> bool {
        let mut looped = false;
        let mut rest = text;
        while let Some((head, after_nl)) = rest.split_once('\n') {
            self.append_line_fragment(head);
            let line = mem::take(&mut self.current_line);
            looped |= self.record_line(&line);
            rest = after_nl;
        }
        self.append_line_fragment(rest);
        looped
    }
    fn append_line_fragment(&mut self, fragment: &str) {
        for ch in fragment.chars() {
            if self.current_line.len().saturating_add(ch.len_utf8()) > LOOP_LINE_MAX_BYTES {
                break;
            }
            self.current_line.push(ch);
        }
    }
    fn record_line(&mut self, line: &str) -> bool {
        let norm = line
            .split_whitespace()
            .map(str::to_lowercase)
            .collect::<Vec<_>>()
            .join(NORMALIZE_LINE_SEP);
        if norm.chars().count() < LOOP_LINE_MIN_CHARS {
            return false;
        }
        let prior = self.recent_lines.iter().filter(|l| **l == norm).count();
        if self.recent_lines.len() >= LOOP_LINE_WINDOW {
            debug_assert!(self.recent_lines.pop_front().is_some());
        }
        self.recent_lines.push_back(norm);
        prior.saturating_add(1) >= LOOP_LINE_REPEAT_THRESHOLD
    }
}
impl Default for ReasoningGovernor {
    fn default() -> Self {
        Self::inert()
    }
}

/// Index into [`THINK_MARKER_PAIRS`] of the think block opened at the very end of `prompt_tail`.
#[must_use]
pub fn think_pair_opened_by_prompt_tail(prompt_tail: &str) -> Option<usize> {
    let trimmed = prompt_tail.trim_end();
    THINK_MARKER_PAIRS
        .iter()
        .position(|p| trimmed.ends_with(p.open))
}
/// Text force-fed to close a think block delimited by `close_marker`, using the matching
/// [`ThinkMarkerPair`]'s `forced_prefix` and `forced_suffix` framing.
#[must_use]
pub fn forced_close_text_for_marker(close_marker: &str) -> String {
    let matched = THINK_MARKER_PAIRS.iter().find(|p| p.close == close_marker);
    let prefix = matched.map_or(FORCED_THINK_CLOSE_PREFIX, |p| p.forced_prefix);
    let suffix = matched.map_or(FORCED_THINK_CLOSE_SUFFIX, |p| p.forced_suffix);
    let mut text = String::with_capacity(prefix.len() + close_marker.len() + suffix.len());
    text.push_str(prefix);
    text.push_str(close_marker);
    text.push_str(suffix);
    text
}
/// Text force-fed to close a think block delimited by `close_marker`.
#[must_use]
pub fn forced_think_close_text(close_marker: &str) -> String {
    forced_close_text_for_marker(close_marker)
}
/// Whether `text` holds answer content besides whitespace and [`THINK_MARKER_PAIRS`] delimiters.
#[must_use]
pub fn is_visible_answer_text(text: &str) -> bool {
    let mut rest = text.trim();
    if rest.is_empty() {
        return false;
    }
    while !rest.is_empty() {
        let mut stripped = None;
        for pair in THINK_MARKER_PAIRS {
            if let Some(after) = rest.strip_prefix(pair.open) {
                stripped = Some(after);
                break;
            }
            if let Some(after) = rest.strip_prefix(pair.close) {
                stripped = Some(after);
                break;
            }
        }
        match stripped {
            Some(after) => rest = after.trim_start(),
            None => return true,
        }
    }
    false
}

/// Mask every token ID in `eos_ids` to [`SUPPRESS_EOS_LOGIT`] when `logits` contains at least one
/// finite non-EOS candidate.
pub fn suppress_eos_logits(logits: &mut [f32], eos_ids: &[u32]) {
    let has_alt = !eos_ids.is_empty()
        && logits.iter().enumerate().any(|(idx, &val)| {
            val.is_finite()
                && u32::try_from(idx).map_or_else(
                    |err| {
                        tracing::debug!(idx, error = %err, "Vocab index exceeds u32");
                        true
                    },
                    |tok| !eos_ids.contains(&tok),
                )
        });
    if !has_alt {
        return;
    }
    for &eos_tok in eos_ids {
        match usize::try_from(eos_tok) {
            Ok(idx) => {
                if let Some(slot) = logits.get_mut(idx) {
                    *slot = SUPPRESS_EOS_LOGIT;
                }
            }
            Err(err) => tracing::debug!(eos_tok, error = %err, "EOS token id exceeds usize"),
        }
    }
}
/// Collect `primary_eos` and every extra EOS token ID declared by `tokenizer` without duplicates.
#[must_use]
pub fn collect_eos_token_ids(primary_eos: u32, tokenizer: &dyn Tokenizer) -> Vec<u32> {
    let extra = tokenizer.eos_token_ids();
    let mut ids = Vec::with_capacity(extra.len().saturating_add(1));
    ids.push(primary_eos);
    ids.extend(extra.iter().copied().filter(|&tok| tok != primary_eos));
    ids
}
/// Per-request streaming decode state: UTF-8 reassembly, reasoning governor, and forced token queue.
#[derive(Debug, Default)]
pub struct DecodeStream {
    utf8: Utf8StreamDecoder,
    governor: Option<ReasoningGovernor>,
    forced_tokens: VecDeque<u32>,
}
impl DecodeStream {
    /// Fresh stream with an unconfigured governor.
    #[must_use]
    pub const fn new() -> Self {
        Self::build(None)
    }
    /// Fresh stream initialized with `governor`.
    #[must_use]
    pub const fn with_governor(governor: ReasoningGovernor) -> Self {
        Self::build(Some(governor))
    }
    const fn build(governor: Option<ReasoningGovernor>) -> Self {
        Self {
            utf8: Utf8StreamDecoder::new(),
            governor,
            forced_tokens: VecDeque::new(),
        }
    }
    /// Append raw token bytes and return newly completed UTF-8 text.
    #[must_use]
    pub fn push_bytes(&mut self, new_bytes: &[u8]) -> String {
        self.utf8.push_bytes(new_bytes)
    }
    /// Append raw token bytes into the UTF-8 reassembler and append completed text into `out`.
    pub fn push_bytes_into(&mut self, new_bytes: &[u8], out: &mut String) {
        self.utf8.push_into(new_bytes, out);
    }
    /// Flush buffered bytes as lossy UTF-8 at end of stream.
    #[must_use]
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }
    /// Whether the governor has been configured for this request.
    #[must_use]
    pub const fn is_governor_configured(&self) -> bool {
        self.governor.is_some()
    }
    /// Install the request's governor (first generated token only).
    pub fn configure_governor(&mut self, governor: ReasoningGovernor) {
        self.governor = Some(governor);
    }
    /// Access the configured governor, if any.
    #[must_use]
    pub const fn governor(&self) -> Option<&ReasoningGovernor> {
        self.governor.as_ref()
    }
    /// Observe a generated token; returns `Continue` when unconfigured.
    pub fn observe(&mut self, token: u32, text: &str) -> GovernorAction {
        self.governor
            .as_mut()
            .map_or(GovernorAction::Continue, |g| g.observe(token, text))
    }
    /// Observe a generated token and, on force-close, queue tokens produced by `encode`.
    pub fn observe_and_queue_close(
        &mut self,
        token: u32,
        text: &str,
        encode: impl FnOnce(&str) -> Option<Vec<u32>>,
    ) -> Option<ForceCloseReason> {
        let GovernorAction::ForceClose {
            reason,
            close_marker,
        } = self.observe(token, text)
        else {
            return None;
        };
        let close_tokens = encode(&forced_think_close_text(close_marker))?;
        if close_tokens.is_empty() {
            return None;
        }
        self.queue_forced_tokens(close_tokens);
        Some(reason)
    }
    /// Observe an already-decoded token text slice and, on force-close, encode and queue the
    /// close-marker tokens via `tokenizer` without re-decoding `token`.
    pub fn observe_decoded_token(
        &mut self,
        token: u32,
        text: &str,
        tokenizer: &dyn Tokenizer,
    ) -> Option<ForceCloseReason> {
        let opts = EncodeOptions::TEMPLATE_CONTINUATION;
        let encode = |close_text: &str| match tokenizer.encode_with_options(close_text, opts) {
            Ok(tokens) => Some(tokens),
            Err(err) => {
                tracing::warn!(error = %err, close_text, "Failed to encode forced close");
                None
            }
        };
        let forced = self.observe_and_queue_close(token, text, encode);
        if let Some(reason) = forced {
            let queued = self.forced_token_count();
            tracing::info!(?reason, queued, "Governor force-closed");
        }
        forced
    }
    /// Decode `token` via `tokenizer`, observe it, and queue forced close-marker tokens on trigger.
    pub fn observe_token_with_tokenizer(
        &mut self,
        tokenizer: &dyn Tokenizer,
        token: u32,
        bytes_scratch: &mut Vec<u8>,
        text_scratch: &mut String,
    ) -> Option<ForceCloseReason> {
        bytes_scratch.clear();
        let slice = std::slice::from_ref(&token);
        if let Err(err) = tokenizer.decode_into(slice, DecodeOptions::KEEP_SPECIAL, bytes_scratch) {
            tracing::warn!(token, error = %err, "Failed to decode token for governor");
            return None;
        }
        text_scratch.clear();
        self.push_bytes_into(bytes_scratch, text_scratch);
        self.observe_decoded_token(token, text_scratch, tokenizer)
    }
    /// Queue tokens to be emitted and fed to the model instead of sampling.
    pub fn queue_forced_tokens(&mut self, tokens: impl IntoIterator<Item = u32>) {
        self.forced_tokens.extend(tokens);
    }
    /// Pop the next force-fed token, if any.
    pub fn next_forced_token(&mut self) -> Option<u32> {
        self.forced_tokens.pop_front()
    }
    /// Number of queued force-fed tokens.
    #[must_use]
    pub fn forced_token_count(&self) -> usize {
        self.forced_tokens.len()
    }
    /// Whether the next sampled token must not end the turn (post-think empty-answer guard).
    #[must_use]
    pub fn needs_post_think_eos_suppression(&self) -> bool {
        self.forced_tokens.is_empty()
            && self
                .governor
                .as_ref()
                .is_some_and(ReasoningGovernor::awaits_answer_content)
    }
}

const MAX_GENERATOR_SUPPRESSED_EOS_ATTEMPTS: usize = 2;
const GENERATOR_DECODE_SCRATCH_BYTES: usize = 32;

/// Self-contained decode governor state attached to [`crate::TokenGenerator`].
#[derive(Debug)]
pub struct TokenGeneratorGovernor {
    stream: DecodeStream,
    eos_ids: Vec<u32>,
    bytes_scratch: Vec<u8>,
    text_scratch: String,
    suppressed_eos_attempts: usize,
}

impl TokenGeneratorGovernor {
    /// Creates a new generator governor tracking `governor` and suppressing `eos_ids` until a
    /// visible answer token is emitted after a think-close marker.
    #[must_use]
    pub fn new(governor: ReasoningGovernor, primary_eos: u32, tokenizer: &dyn Tokenizer) -> Self {
        Self {
            stream: DecodeStream::with_governor(governor),
            eos_ids: collect_eos_token_ids(primary_eos, tokenizer),
            bytes_scratch: Vec::with_capacity(GENERATOR_DECODE_SCRATCH_BYTES),
            text_scratch: String::with_capacity(GENERATOR_DECODE_SCRATCH_BYTES),
            suppressed_eos_attempts: 0,
        }
    }

    /// Pops the next queued forced think-close token, if any.
    pub fn next_forced_token(&mut self) -> Option<u32> {
        let tok = self.stream.next_forced_token()?;
        self.suppressed_eos_attempts = 0;
        Some(tok)
    }

    /// Whether EOS logits must be suppressed on the next sampling step.
    #[must_use]
    pub fn needs_post_think_eos_suppression(&self) -> bool {
        self.stream.needs_post_think_eos_suppression()
    }

    /// Masks EOS logits in-place when post-think EOS suppression is active.
    pub fn suppress_eos_if_needed(&self, logits: &mut [f32]) -> bool {
        if self.stream.needs_post_think_eos_suppression() {
            suppress_eos_logits(logits, &self.eos_ids);
            true
        } else {
            false
        }
    }

    /// Handles a sampled EOS token when post-think suppression is active; returns `true` if the
    /// generator should retry sampling instead of terminating.
    pub fn should_retry_suppressed_eos(&mut self) -> bool {
        if !self.stream.needs_post_think_eos_suppression() {
            return false;
        }
        self.suppressed_eos_attempts = self.suppressed_eos_attempts.saturating_add(1);
        self.suppressed_eos_attempts < MAX_GENERATOR_SUPPRESSED_EOS_ATTEMPTS
    }

    /// Observes a sampled non-EOS token and queues forced think-close tokens on budget/loop trip.
    pub fn observe_sampled_token(&mut self, token: u32, tokenizer: &dyn Tokenizer) {
        self.suppressed_eos_attempts = 0;
        if let Some(reason) = self.stream.observe_token_with_tokenizer(
            tokenizer,
            token,
            &mut self.bytes_scratch,
            &mut self.text_scratch,
        ) {
            tracing::trace!(?reason, token, "TokenGenerator governor force-closed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AWAIT_THINK_OPEN_MAX_TOKENS, DEEPSEEK_FW_CLOSE, ForceCloseReason, GovernorAction,
        ReasoningGovernor, SUPPRESS_EOS_LOGIT, THINK_MARKER_PAIRS, forced_close_text_for_marker,
        forced_think_close_text, is_visible_answer_text, suppress_eos_logits,
        think_pair_opened_by_prompt_tail,
    };

    #[test]
    fn gemma4_deepseek_markers_and_eos_suppression() {
        assert_eq!(THINK_MARKER_PAIRS.len(), 5);
        assert_eq!(AWAIT_THINK_OPEN_MAX_TOKENS, 8);
        assert_eq!(forced_close_text_for_marker("</think>"), "\n</think>\n\n");
        assert_eq!(forced_think_close_text("[/THINK]"), "\n[/THINK]\n\n");
        assert_eq!(forced_close_text_for_marker("<channel|>"), "\n<channel|>\n");
        assert_eq!(forced_close_text_for_marker("<thought|>"), "\n<thought|>\n");
        let ds_close = "\n<\u{ff5c}/thought\u{ff5c}>\n";
        assert_eq!(forced_close_text_for_marker(DEEPSEEK_FW_CLOSE), ds_close);
        for (idx, p) in THINK_MARKER_PAIRS.iter().enumerate() {
            assert_eq!(think_pair_opened_by_prompt_tail(p.open), Some(idx));
            assert!(!is_visible_answer_text(p.open) && !is_visible_answer_text(p.close));
        }
        assert!(is_visible_answer_text("<channel|>Paris"));
        let mut gov = ReasoningGovernor::awaiting_open(2);
        assert_eq!(gov.observe(1, "<|channel>"), GovernorAction::Continue);
        assert_eq!(gov.observe(2, "thought\n"), GovernorAction::Continue);
        assert!(gov.is_reasoning());
        assert_eq!(gov.observe(3, "s1"), GovernorAction::Continue);
        let close = GovernorAction::ForceClose {
            reason: ForceCloseReason::Budget,
            close_marker: "<channel|>",
        };
        assert_eq!(gov.observe(4, "s2"), close);
        assert!(gov.awaits_answer_content());
        let mut logits = [1.0_f32, 5.0, 2.0, 9.0];
        suppress_eos_logits(&mut logits, &[1, 3]);
        assert_eq!(logits[1].to_bits(), SUPPRESS_EOS_LOGIT.to_bits());
        assert_eq!(logits[3].to_bits(), SUPPRESS_EOS_LOGIT.to_bits());
        let mut degen = [f32::NEG_INFINITY, 5.0, f32::NAN];
        suppress_eos_logits(&mut degen, &[1]);
        assert_eq!(degen[1].to_bits(), 5.0_f32.to_bits());
    }

    #[test]
    fn visible_answer_text_and_in_place_marker_tail_handle_all_marker_pairs() {
        // Zero-alloc prefix-skipping scan handles empty, whitespace, stacked markers, and visible text.
        assert!(!is_visible_answer_text(""));
        assert!(!is_visible_answer_text("   \n\t  "));
        for p in THINK_MARKER_PAIRS {
            assert!(!is_visible_answer_text(p.open));
            assert!(!is_visible_answer_text(p.close));
            assert!(!is_visible_answer_text(&format!(
                "  {} \n {} ",
                p.open, p.close
            )));
            assert!(is_visible_answer_text(&format!("{}Answer", p.close)));
            assert!(is_visible_answer_text(&format!("Answer{}", p.close)));
        }
        assert!(!is_visible_answer_text("<think></think>  [THINK] [/THINK]"));
        assert!(is_visible_answer_text("<think></think>  42"));
        assert!(is_visible_answer_text(&format!("{DEEPSEEK_FW_CLOSE}ok")));

        // Split-token open and close detection across every dialect pair (incl. Gemma-4 & DeepSeek).
        for (pair_idx, p) in THINK_MARKER_PAIRS.iter().enumerate() {
            let open_split = p
                .open
                .char_indices()
                .nth(p.open.chars().count() >> 1)
                .map_or(0, |(idx, _)| idx);
            let close_split = p
                .close
                .char_indices()
                .nth(p.close.chars().count() >> 1)
                .map_or(0, |(idx, _)| idx);
            let mut gov = ReasoningGovernor::awaiting_open(16);
            assert_eq!(
                gov.observe(1, &p.open[..open_split]),
                GovernorAction::Continue
            );
            assert_eq!(
                gov.observe(2, &p.open[open_split..]),
                GovernorAction::Continue
            );
            assert!(
                gov.is_reasoning(),
                "pair {pair_idx} ({}) must transition into Reasoning across split tokens",
                p.open
            );
            assert_eq!(gov.observe(3, "thinking step "), GovernorAction::Continue);
            assert_eq!(
                gov.observe(4, &p.close[..close_split]),
                GovernorAction::Continue
            );
            assert!(gov.is_reasoning());
            assert_eq!(
                gov.observe(5, &p.close[close_split..]),
                GovernorAction::Continue
            );
            assert!(!gov.is_reasoning());
            assert!(gov.awaits_answer_content());
            assert_eq!(gov.observe(6, "final answer"), GovernorAction::Continue);
            assert!(!gov.awaits_answer_content());
        }

        // Steady-state reasoning tokens must not grow/reallocate marker_tail after initial warmup.
        let mut gov = ReasoningGovernor::inside_think(0, 200);
        for step in 0..8_u32 {
            assert_eq!(
                gov.observe(100 + step, &format!("word_{step} ")),
                GovernorAction::Continue
            );
        }
        let steady_cap = gov.marker_tail.capacity();
        assert!(steady_cap > 0);
        for step in 8..100_u32 {
            assert_eq!(
                gov.observe(100 + step, &format!("tok_{step} ")),
                GovernorAction::Continue
            );
            assert_eq!(
                gov.marker_tail.capacity(),
                steady_cap,
                "in-place marker_tail must not reallocate during steady-state reasoning (step {step})"
            );
        }

        // DecodeStream::observe_decoded_token encodes forced close without re-decoding the token.
        let tok = flm_tokenizer::BpeTokenizer::dummy();
        let mut stream = super::DecodeStream::with_governor(ReasoningGovernor::inside_think(0, 2));
        assert_eq!(stream.observe_decoded_token(1, "step one", &tok), None);
        assert_eq!(
            stream.observe_decoded_token(2, "step two", &tok),
            Some(ForceCloseReason::Budget)
        );
        assert!(stream.forced_token_count() > 0);
    }
}
