//! Zero-allocation DRY (Don't-Repeat-Yourself) sequence n-gram penalty stage (`L137.E.1`, `L174.A.1`).

use super::{DryConfig, LogitSamplerPipeline};
use crate::TokenId;

#[inline]
fn dry_active_window<'a>(history: &'a [u32], cfg: &DryConfig) -> Option<&'a [u32]> {
    if !cfg.multiplier.is_finite()
        || cfg.multiplier <= 0.0
        || !cfg.base.is_finite()
        || cfg.base <= 0.0
        || history.len() <= cfg.allowed_length
    {
        return None;
    }
    let window = if cfg.penalty_last_n > 0 && history.len() > cfg.penalty_last_n {
        match history.get(history.len() - cfg.penalty_last_n..) {
            Some(sub) => sub,
            None => history,
        }
    } else {
        history
    };
    (window.len() >= 2).then_some(window)
}

#[inline]
fn dry_match_len_at(
    window: &[u32],
    idx: usize,
    last_tok: u32,
    last_is_breaker: bool,
    seq_breakers: &[u32],
) -> usize {
    if window.get(idx) != Some(&last_tok) || last_is_breaker {
        return 0;
    }
    let tail_end = window.len() - 1;
    let mut m = 1_usize;
    while m <= idx {
        let (Some(&a), Some(&b)) = (window.get(tail_end - m), window.get(idx - m)) else {
            break;
        };
        if a != b || seq_breakers.contains(&a) {
            break;
        }
        m += 1;
    }
    m
}

const MAX_DRY_EXPONENT: usize = 0x7FFF_FFFF;

#[inline]
fn dry_penalty_delta(match_len: usize, cfg: &DryConfig) -> Option<f32> {
    let clamped = match_len
        .saturating_sub(cfg.allowed_length)
        .min(MAX_DRY_EXPONENT);
    let Ok(exp) = i32::try_from(clamped) else {
        return None;
    };
    let delta = cfg.multiplier * cfg.base.powi(exp);
    (delta.is_finite() && delta > 0.0).then_some(delta)
}

/// Compute DRY sequence repetition penalty deltas `(TokenId, penalty_delta)` on reversed history (`L137.E.1`).
#[must_use]
pub fn compute_dry_penalties(history: &[u32], cfg: &DryConfig) -> Vec<(TokenId, f32)> {
    let Some(window) = dry_active_window(history, cfg) else {
        return Vec::new();
    };
    let Some(&last_tok) = window.last() else {
        return Vec::new();
    };
    let last_is_breaker = cfg.seq_breakers.contains(&last_tok);
    if last_is_breaker && cfg.allowed_length >= 1 {
        return Vec::new();
    }
    let mut max_matches: Vec<(u32, usize)> = Vec::new();
    let min_idx = cfg.allowed_length.saturating_sub(1);
    for idx in (min_idx..window.len() - 1).rev() {
        if cfg.allowed_length >= 1 && window.get(idx) != Some(&last_tok) {
            continue;
        }
        let Some(&cand_tok) = window.get(idx + 1) else {
            continue;
        };
        if cfg.seq_breakers.contains(&cand_tok) {
            continue;
        }
        let match_len = dry_match_len_at(window, idx, last_tok, last_is_breaker, &cfg.seq_breakers);
        if match_len >= cfg.allowed_length {
            if let Some(entry) = max_matches.iter_mut().find(|(t, _)| *t == cand_tok) {
                entry.1 = entry.1.max(match_len);
            } else {
                max_matches.push((cand_tok, match_len));
            }
        }
    }
    max_matches
        .into_iter()
        .filter_map(|(tok, m)| dry_penalty_delta(m, cfg).map(|delta| (TokenId::new(tok), delta)))
        .collect()
}

impl LogitSamplerPipeline {
    /// Apply DRY sequence repetition penalties in-place using reusable scratch buffers (`0` steady-state allocations).
    pub fn apply_dry_in_place(&mut self, logits: &mut [f32], history: &[u32], cfg: &DryConfig) {
        let Some(window) = dry_active_window(history, cfg) else {
            return;
        };
        let Some(&last_tok) = window.last() else {
            return;
        };
        let last_is_breaker = cfg.seq_breakers.contains(&last_tok);
        if last_is_breaker && cfg.allowed_length >= 1 {
            return;
        }
        self.ensure_capacity(logits.len());
        self.touched_indices.clear();
        let min_idx = cfg.allowed_length.saturating_sub(1);
        for idx in (min_idx..window.len() - 1).rev() {
            if cfg.allowed_length >= 1 && window.get(idx) != Some(&last_tok) {
                continue;
            }
            let Some(&cand_tok) = window.get(idx + 1) else {
                continue;
            };
            let Ok(cand_idx) = usize::try_from(cand_tok) else {
                continue;
            };
            if !logits.get(cand_idx).copied().is_some_and(f32::is_finite) {
                continue;
            }
            if let Some(&prev) = self.token_counts.get(cand_idx)
                && let Ok(bound) = u32::try_from(idx.saturating_add(2))
                && prev >= bound
            {
                continue;
            }
            if cfg.seq_breakers.contains(&cand_tok) {
                continue;
            }
            let match_len =
                dry_match_len_at(window, idx, last_tok, last_is_breaker, &cfg.seq_breakers);
            if match_len >= cfg.allowed_length
                && let Ok(stored) = u32::try_from(match_len.saturating_add(1))
                && let Some(slot) = self.token_counts.get_mut(cand_idx)
            {
                if *slot == 0 {
                    self.touched_indices.push(cand_idx);
                    *slot = stored;
                } else if stored > *slot {
                    *slot = stored;
                }
            }
        }
        for &cand_idx in &self.touched_indices {
            if let Some(slot) = self.token_counts.get_mut(cand_idx) {
                let stored = *slot;
                *slot = 0;
                if let Some(m_u32) = stored.checked_sub(1)
                    && let Ok(match_len) = usize::try_from(m_u32)
                    && let Some(delta) = dry_penalty_delta(match_len, cfg)
                    && let Some(logit) = logits.get_mut(cand_idx)
                    && logit.is_finite()
                {
                    *logit -= delta;
                }
            }
        }
        self.touched_indices.clear();
    }
}
