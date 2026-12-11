//! Prompt-lookup (n-gram) drafter, metrics accounting, and Drafter trait (`docs/design/numerics_and_quant.md` §6.10, L24.6–L24.9).

use serde::{Deserialize, Serialize};

use super::ngram_index::NgramFingerprintTable;

/// Fixed non-expert weight bytes amortized per speculative round in `MiB` (`docs/design/numerics_and_quant.md` §6.10.1).
pub const NON_EXPERT_WEIGHT_MIB_PER_ROUND: f64 = 296.1;

/// Routed expert weight bytes scaling with union ratio r in `MiB` (`docs/design/numerics_and_quant.md` §6.10.1).
pub const ROUTED_EXPERT_WEIGHT_MIB_PER_ROUND: f64 = 258.8;

/// Minimum token history length at which [`PromptLookupDrafter`] dispatches to
/// [`NgramFingerprintTable`] in [`Drafter::draft`] (`L152.C.3`).
pub const PROMPT_LOOKUP_INDEX_MIN_CONTEXT_LEN: usize = 64;

/// Trait implemented by candidate token drafters (`docs/design/numerics_and_quant.md` §6.10.2).
pub trait Drafter: std::fmt::Debug + Send + Sync {
    /// Draft up to `max_k` candidate continuation tokens given the accumulated history.
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32>;

    /// Proposal probability $`q(y_i)`$ for draft step `step_idx` from the most recent [`Self::draft`] call (`None` for deterministic lookup drafters where $q = 1.0$).
    fn draft_prob(&self, _step_idx: usize) -> Option<f32> {
        None
    }

    /// Callback invoked after target verification commits `accepted_drafts` out of `proposed_drafts`.
    fn on_verification_round(&mut self, _accepted_drafts: usize, _proposed_drafts: usize) {}

    /// Reset any internal state between sessions or turns.
    fn reset(&mut self);
}

/// Zero-overhead prompt-lookup (n-gram) drafter (`docs/design/numerics_and_quant.md` §6.10.2, L24.9, L110.E.1).
///
/// Matches the last $N$-gram (`n in {4, 3, 2, 1}`) in the token history against preceding tokens and emits
/// up to `max_draft_tokens` continuation tokens without requiring additional weights or artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupDrafter {
    /// Maximum n-gram window to search (default 4).
    pub max_n: usize,
    /// Minimum n-gram window to search (default 1).
    pub min_n: usize,
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self::new(4, 1)
    }
}

impl PromptLookupDrafter {
    /// Create a new `PromptLookupDrafter` with the given n-gram search bounds.
    #[must_use]
    pub const fn new(max_n: usize, min_n: usize) -> Self {
        Self { max_n, min_n }
    }

    /// Create a `PromptLookupDrafter` matching $n \in \{4, 3, 2\}$ trailing tokens (`L110.E.1`).
    #[must_use]
    pub const fn for_code_lookup() -> Self {
        Self::new(4, 2)
    }

    /// Draft continuation tokens using an accelerated [`NgramFingerprintTable`] (`L152.C.3`).
    #[must_use]
    pub fn draft_with_index(
        &self,
        history: &[u32],
        max_k: usize,
        index: &NgramFingerprintTable,
    ) -> Vec<u32> {
        if history.is_empty() || max_k == 0 {
            return Vec::new();
        }

        let max_window = self.max_n.min(history.len());
        let min_window = self.min_n.max(1);

        for n in (min_window..=max_window).rev() {
            if history.len() <= n {
                continue;
            }
            let Some(pattern) = history.get(history.len() - n..) else {
                continue;
            };
            let search_limit = history.len().saturating_sub(n);
            if let Some(match_idx) = index.find_latest_match(history, pattern, search_limit) {
                let cont_start = match_idx + n;
                let cont_end = (cont_start + max_k).min(history.len());
                if cont_start < cont_end
                    && let Some(draft_slice) = history.get(cont_start..cont_end)
                {
                    return draft_slice.to_vec();
                }
            }
        }
        Vec::new()
    }
}

const NGRAM_INDEX_TLS_WAYS: usize = 4;
const MIN_INDEX_BUCKET_CAPACITY: usize = 1024;

struct CachedNgramIndex {
    table: NgramFingerprintTable,
    indexed_tokens: Vec<u32>,
    last_used_tick: u64,
}

struct NgramIndexTlsCache {
    slots: [Option<CachedNgramIndex>; NGRAM_INDEX_TLS_WAYS],
    tick: u64,
    rebuilds: u64,
}

impl NgramIndexTlsCache {
    const fn new() -> Self {
        Self {
            slots: [None, None, None, None],
            tick: 0,
            rebuilds: 0,
        }
    }

    fn reset(&mut self) {
        self.slots = [None, None, None, None];
        self.tick = 0;
        self.rebuilds = 0;
    }

    fn find_best_prefix_way(&self, history: &[u32]) -> Option<usize> {
        let mut best_way: Option<(usize, usize)> = None;
        for (way_idx, slot) in self.slots.iter().enumerate() {
            let Some(entry) = slot.as_ref() else {
                continue;
            };
            let entry_len = entry.indexed_tokens.len();
            if entry_len <= history.len()
                && entry.table.capacity() >= history.len()
                && history.starts_with(&entry.indexed_tokens)
                && best_way.is_none_or(|(_, best_len)| entry_len > best_len)
            {
                best_way = Some((way_idx, entry_len));
            }
        }
        best_way.map(|(way_idx, _)| way_idx)
    }

    fn select_victim_way(&self) -> usize {
        for (way_idx, slot) in self.slots.iter().enumerate() {
            if slot.is_none() {
                return way_idx;
            }
        }
        let mut lru_way = 0usize;
        let mut lru_tick = u64::MAX;
        for (way_idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot.as_ref()
                && entry.last_used_tick < lru_tick
            {
                lru_tick = entry.last_used_tick;
                lru_way = way_idx;
            }
        }
        lru_way
    }

    fn draft_from_history(
        &mut self,
        drafter: &PromptLookupDrafter,
        history: &[u32],
        max_k: usize,
    ) -> Vec<u32> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(way_idx) = self.find_best_prefix_way(history)
            && let Some(Some(entry)) = self.slots.get_mut(way_idx)
        {
            let prev_len = entry.indexed_tokens.len();
            for pos in prev_len..history.len() {
                if let Some(prefix) = history.get(..=pos) {
                    entry.table.push_token(prefix);
                }
            }
            if let Some(tail) = history.get(prev_len..) {
                entry.indexed_tokens.extend_from_slice(tail);
            }
            entry.last_used_tick = now;
            return drafter.draft_with_index(history, max_k, &entry.table);
        }

        self.rebuilds = self.rebuilds.saturating_add(1);
        let victim_idx = self.select_victim_way();
        if let Some(Some(existing)) = self.slots.get_mut(victim_idx)
            && existing.table.capacity() >= history.len()
        {
            existing.table.build_from_tokens(history);
            existing.indexed_tokens.clear();
            existing.indexed_tokens.extend_from_slice(history);
            existing.last_used_tick = now;
            return drafter.draft_with_index(history, max_k, &existing.table);
        }

        let cap = history
            .len()
            .saturating_mul(2)
            .max(MIN_INDEX_BUCKET_CAPACITY);
        let mut table = NgramFingerprintTable::new(cap);
        table.build_from_tokens(history);
        let continuation = drafter.draft_with_index(history, max_k, &table);
        if let Some(slot) = self.slots.get_mut(victim_idx) {
            *slot = Some(CachedNgramIndex {
                table,
                indexed_tokens: history.to_vec(),
                last_used_tick: now,
            });
        }
        continuation
    }
}

std::thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static NGRAM_INDEX_CACHE: std::cell::RefCell<NgramIndexTlsCache> =
        const { std::cell::RefCell::new(NgramIndexTlsCache::new()) };
}

impl PromptLookupDrafter {
    /// Return the number of full 3-gram table rebuilds executed on this thread since the last
    /// [`Drafter::reset`] (`L174.C.1`).
    #[must_use]
    pub fn tls_index_rebuilds() -> u64 {
        NGRAM_INDEX_CACHE.with(|cell| cell.try_borrow().map_or(0, |c| c.rebuilds))
    }
}

impl Drafter for PromptLookupDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        if history.is_empty() || max_k == 0 {
            return Vec::new();
        }
        if history.len() >= PROMPT_LOOKUP_INDEX_MIN_CONTEXT_LEN {
            let indexed_result = NGRAM_INDEX_CACHE.with(|cell| match cell.try_borrow_mut() {
                Ok(mut guard) => Some(guard.draft_from_history(self, history, max_k)),
                Err(err) => {
                    tracing::debug!(?err, "NGRAM_INDEX_CACHE re-entrantly borrowed");
                    None
                }
            });
            if let Some(drafted) = indexed_result {
                return drafted;
            }
        }

        let max_window = self.max_n.min(history.len());
        let min_window = self.min_n.max(1);

        for n in (min_window..=max_window).rev() {
            if history.len() <= n {
                continue;
            }

            let Some(pattern) = history.get(history.len() - n..) else {
                continue;
            };

            let search_limit = history.len().saturating_sub(n);
            let Some(search_slice) = history.get(..search_limit) else {
                continue;
            };

            if let Some(match_idx) = search_slice.windows(n).rposition(|w| w == pattern) {
                let cont_start = match_idx + n;
                let cont_end = (cont_start + max_k).min(history.len());
                if cont_start < cont_end
                    && let Some(draft_slice) = history.get(cont_start..cont_end)
                {
                    return draft_slice.to_vec();
                }
            }
        }

        Vec::new()
    }

    fn reset(&mut self) {
        NGRAM_INDEX_CACHE.with(|cell| match cell.try_borrow_mut() {
            Ok(mut guard) => guard.reset(),
            Err(err) => tracing::debug!(?err, "NGRAM_INDEX_CACHE re-entrantly borrowed on reset"),
        });
    }
}

/// First-class telemetry metrics for speculative verification (`docs/design/numerics_and_quant.md` §6.10.1, L24.7).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeMetrics {
    /// Total candidate draft tokens proposed across all rounds.
    pub draft_tokens_total: u64,
    /// Total candidate draft tokens accepted across all rounds.
    pub accepted_tokens_total: u64,
    /// Total speculative verification rounds executed.
    pub speculative_rounds: u64,
    /// Cumulative sum of measured expert union ratios $r$.
    pub sum_expert_union_ratios: f64,
    /// Cumulative count of rounds where $r$ was measured.
    pub expert_union_ratio_samples: u64,
}

impl SpeculativeMetrics {
    /// Mean accepted tokens per speculative round ($A$).
    #[must_use]
    pub fn mean_acceptance_a(&self) -> f64 {
        if self.speculative_rounds == 0 {
            1.0
        } else {
            let acc = u32::try_from(self.accepted_tokens_total).map_or(4_294_967_295.0, f64::from);
            let rounds =
                u32::try_from(self.speculative_rounds.max(1)).map_or(4_294_967_295.0, f64::from);
            acc / rounds
        }
    }

    /// Mean measured expert union ratio ($r$).
    #[must_use]
    pub fn mean_expert_union_ratio_r(&self) -> f64 {
        if self.expert_union_ratio_samples == 0 {
            1.0
        } else {
            let samples = u32::try_from(self.expert_union_ratio_samples.max(1))
                .map_or(4_294_967_295.0, f64::from);
            self.sum_expert_union_ratios / samples
        }
    }

    /// Estimated memory traffic in `MiB` per accepted token (`docs/design/numerics_and_quant.md` §6.10.1):
    /// `(296.1 + 258.8 * r) / A`.
    #[must_use]
    pub fn mib_per_accepted_token(&self) -> f64 {
        let r = self.mean_expert_union_ratio_r();
        let a = self.mean_acceptance_a().max(0.001);
        (NON_EXPERT_WEIGHT_MIB_PER_ROUND + ROUTED_EXPERT_WEIGHT_MIB_PER_ROUND * r) / a
    }

    /// Record the outcome of one speculative verification round.
    pub fn record_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        expert_union_ratio: Option<f64>,
    ) {
        let drafted_u64 = match u64::try_from(drafted) {
            Ok(v) => v,
            Err(err) => {
                tracing::error!(error = %err, "drafted count exceeds u64");
                0
            }
        };
        let accepted_u64 = match u64::try_from(accepted) {
            Ok(v) => v,
            Err(err) => {
                tracing::error!(error = %err, "accepted count exceeds u64");
                0
            }
        };
        self.draft_tokens_total = self.draft_tokens_total.saturating_add(drafted_u64);
        self.accepted_tokens_total = self.accepted_tokens_total.saturating_add(accepted_u64);
        self.speculative_rounds += 1;
        if let Some(r) = expert_union_ratio {
            self.sum_expert_union_ratios += r;
            self.expert_union_ratio_samples += 1;
        }
    }
}

/// Result of one speculative verification round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeRoundResult {
    /// Sequence of accepted tokens emitted this round (draft prefix + correction/bonus token).
    pub tokens: Vec<u32>,
    /// Number of draft tokens accepted before mismatch or completion.
    pub drafts_accepted: usize,
    /// Number of draft tokens proposed by the drafter.
    pub drafts_proposed: usize,
}

/// Compute expert union ratio $r$ from layer top-k routes (`docs/design/numerics_and_quant.md` §6.10.1).
#[must_use]
pub fn compute_expert_union_ratio(
    routes_per_layer: &[Vec<usize>],
    num_experts_per_tok: usize,
) -> f64 {
    if routes_per_layer.is_empty() || num_experts_per_tok == 0 {
        return 1.0;
    }
    let mut total_ratio = 0.0;
    for layer_routes in routes_per_layer {
        let mut unique = layer_routes.clone();
        unique.sort_unstable();
        unique.dedup();
        let distinct = match u32::try_from(unique.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        };
        let denom = u32::try_from(num_experts_per_tok).map_or(1, |v| v.max(1));
        total_ratio += f64::from(distinct) / f64::from(denom);
    }
    let layer_count = u32::try_from(routes_per_layer.len()).map_or(1, |v| v.max(1));
    total_ratio / f64::from(layer_count)
}

/// Default maximum trailing n-gram length searched by [`lookup_prompt_continuation`].
pub const DEFAULT_PROMPT_LOOKUP_MAX_NGRAM: usize = 4;
/// Default minimum trailing n-gram length searched by [`lookup_prompt_continuation`].
pub const DEFAULT_PROMPT_LOOKUP_MIN_NGRAM: usize = 2;
/// Default trailing token history window searched by [`lookup_prompt_continuation`].
pub const DEFAULT_PROMPT_LOOKUP_MAX_WINDOW: usize = 16_384;
/// Default draft length cap on a cold or partially-accepted prompt-lookup match.
pub const DEFAULT_PROMPT_LOOKUP_INITIAL_CAP: usize = 3;
/// Default draft length cap after a full-accept streak round.
pub const DEFAULT_PROMPT_LOOKUP_STREAK_CAP: usize = 12;
/// Minimum matched n-gram length (`>= 3`) treated as a high-confidence match ahead of neural `MTP`.
pub const STRONG_PROMPT_LOOKUP_MIN_NGRAM: usize = 3;

/// Bounded suffix prompt-lookup parameters for zero-cost speculative continuation drafting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptLookupConfig {
    /// Longest trailing n-gram queried first (`4`).
    pub max_ngram: usize,
    /// Shortest trailing n-gram accepted (`2`).
    pub min_ngram: usize,
    /// Maximum trailing history slice inspected (`16_384` tokens).
    pub max_window: usize,
    /// Continuation token cap before a full-accept streak (`3`).
    pub initial_cap: usize,
    /// Continuation token cap immediately after a full-accept round (`12`).
    pub streak_cap: usize,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            max_ngram: DEFAULT_PROMPT_LOOKUP_MAX_NGRAM,
            min_ngram: DEFAULT_PROMPT_LOOKUP_MIN_NGRAM,
            max_window: DEFAULT_PROMPT_LOOKUP_MAX_WINDOW,
            initial_cap: DEFAULT_PROMPT_LOOKUP_INITIAL_CAP,
            streak_cap: DEFAULT_PROMPT_LOOKUP_STREAK_CAP,
        }
    }
}

/// Draft tokens and matched suffix length returned by [`lookup_prompt_continuation`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptLookupMatch {
    /// Speculative continuation tokens copied after the most recent matching suffix (`0..=max_k`).
    pub tokens: Vec<u32>,
    /// Length `n` of the matched trailing n-gram (`0` when no suffix match was found).
    pub matched_ngram_len: usize,
}

/// Searches the trailing `cfg.max_window` tokens of `history` for a matching suffix continuation.
///
/// Tries `n` from `cfg.max_ngram` down to `cfg.min_ngram` and returns up to
/// `(streak_cap if last_run_full_accept else initial_cap).min(max_k)` following tokens.
#[must_use]
pub fn lookup_prompt_continuation(
    history: &[u32],
    max_k: usize,
    cfg: &PromptLookupConfig,
    last_run_full_accept: bool,
) -> PromptLookupMatch {
    let run_cap = if last_run_full_accept {
        cfg.streak_cap
    } else {
        cfg.initial_cap
    };
    let effective_k = max_k.min(run_cap);
    if effective_k == 0
        || cfg.max_window == 0
        || cfg.min_ngram == 0
        || cfg.max_ngram < cfg.min_ngram
    {
        return PromptLookupMatch::default();
    }
    let win_start = history.len().saturating_sub(cfg.max_window);
    let Some(win) = history.get(win_start..) else {
        return PromptLookupMatch::default();
    };
    if win.len() <= cfg.min_ngram {
        return PromptLookupMatch::default();
    }
    let max_n = cfg.max_ngram.min(win.len().saturating_sub(1));
    let min_n = cfg.min_ngram.max(1);
    // Excluding the final element guarantees every window start `match_idx` lies strictly before
    // `win.len() - n`, so `cont_start = match_idx + n < win.len()` yields at least 1 token.
    let Some(search_prefix) = win.get(..win.len().saturating_sub(1)) else {
        return PromptLookupMatch::default();
    };
    for n in (min_n..=max_n).rev() {
        let Some(pattern) = win.get(win.len().saturating_sub(n)..) else {
            continue;
        };
        if let Some(match_idx) = search_prefix.windows(n).rposition(|cand| cand == pattern) {
            let cont_start = match_idx.saturating_add(n);
            let cont_end = cont_start.saturating_add(effective_k).min(win.len());
            if cont_start < cont_end
                && let Some(cont) = win.get(cont_start..cont_end)
            {
                return PromptLookupMatch {
                    tokens: cont.to_vec(),
                    matched_ngram_len: n,
                };
            }
        }
    }
    PromptLookupMatch::default()
}

#[cfg(test)]
mod prompt_lookup_continuation_tests {
    use super::*;

    #[test]
    fn prefers_longest_most_recent_ngram_and_scales_streak_cap() {
        let cfg = PromptLookupConfig::default();
        let history = [
            10, 11, 12, 13, 90, 91, 92, 93, 1, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 10, 11, 12,
            13,
        ];
        let cold = lookup_prompt_continuation(&history, 8, &cfg, false);
        assert_eq!(cold.matched_ngram_len, 4);
        assert_eq!(cold.tokens, vec![20, 21, 22]);

        let streak = lookup_prompt_continuation(&history, 8, &cfg, true);
        assert_eq!(streak.matched_ngram_len, 4);
        assert_eq!(streak.tokens, vec![20, 21, 22, 23, 24, 25, 10, 11]);

        let windowed = PromptLookupConfig {
            max_window: 8,
            ..cfg
        };
        let miss = lookup_prompt_continuation(&history, 8, &windowed, false);
        assert_eq!(miss.matched_ngram_len, 0);
        assert_eq!(miss.tokens, Vec::<u32>::new());
    }
}
