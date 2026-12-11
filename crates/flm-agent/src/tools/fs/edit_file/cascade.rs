//! 9-Tier Deterministic Fuzzy Replacement Cascade (`L130.B.1`).

use serde::{Deserialize, Serialize};

/// Minimum normalized Levenshtein similarity required for Tier 3 [`BlockAnchorReplacer`] (`L130.B.1`).
pub const BLOCK_ANCHOR_MIN_SIMILARITY: f64 = 0.85;
/// Minimum normalized Levenshtein similarity required for Tier 8 [`ContextAwareReplacer`] (`L130.B.1`).
pub const CONTEXT_AWARE_MIN_SIMILARITY: f64 = 0.80;

/// Enumeration of the 9 deterministic fuzzy replacement strategies (`L130.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FuzzyReplaceTier {
    /// Tier 1: Byte-exact substring match.
    Exact,
    /// Tier 2: Line-by-line trimmed match preserving target indentation.
    LineTrimmed,
    /// Tier 3: First/last anchor lines match + Levenshtein similarity >= 0.85.
    BlockAnchor,
    /// Tier 4: Internal runs of spaces/tabs collapsed to single spaces.
    WhitespaceNormalized,
    /// Tier 5: Matches relative indentation deltas after stripping common leading indent.
    IndentationFlexible,
    /// Tier 6: Normalizes escaped `\n`, `\t`, `\r`, `\"` sequences from model JSON.
    EscapeNormalized,
    /// Tier 7: Strips leading/trailing blank lines on `old_string`.
    TrimmedBoundary,
    /// Tier 8: Uses surrounding context lines or `start_line`/`end_line` hints to disambiguate.
    ContextAware,
    /// Tier 9: Replaces all occurrences when `replace_all: true` (or `expected_count > 1`).
    MultiOccurrence,
}

impl FuzzyReplaceTier {
    /// Canonical tier number (1..=9).
    #[must_use]
    pub const fn tier_number(self) -> u8 {
        match self {
            Self::Exact => 1,
            Self::LineTrimmed => 2,
            Self::BlockAnchor => 3,
            Self::WhitespaceNormalized => 4,
            Self::IndentationFlexible => 5,
            Self::EscapeNormalized => 6,
            Self::TrimmedBoundary => 7,
            Self::ContextAware => 8,
            Self::MultiOccurrence => 9,
        }
    }
}

/// Outcome of applying the 9-tier fuzzy replacement cascade (`L130.B.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeReplaceOutcome {
    /// Resulting file content after replacement.
    pub new_content: String,
    /// Which of the 9 tiers matched.
    pub matched_tier: FuzzyReplaceTier,
    /// Number of occurrences replaced.
    pub replacements_made: usize,
    /// Normalized similarity score in `0.0..=1.0`.
    pub similarity_score: f64,
    /// Byte span `(start, end)` in the original content that was replaced (first match).
    pub matched_byte_span: (usize, usize),
}

/// Computes the byte/char Levenshtein edit distance between `a` and `b`.
#[must_use]
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let (a_chars, b_chars): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a_chars.is_empty() || b_chars.is_empty() {
        return a_chars.len().max(b_chars.len());
    }
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr: Vec<usize> = vec![0; b_chars.len() + 1];
    for (i, &ca) in a_chars.iter().enumerate() {
        if let Some(c0) = curr.first_mut() {
            *c0 = i + 1;
        }
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            if let (Some(&del), Some(&ins), Some(&sub)) =
                (prev.get(j + 1), curr.get(j), prev.get(j))
                && let Some(slot) = curr.get_mut(j + 1)
            {
                *slot = (del + 1).min(ins + 1).min(sub + cost);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    match prev.last() {
        Some(&val) => val,
        None => 0,
    }
}

/// Computes normalized Levenshtein similarity in `0.0..=1.0` (`1.0` = identical).
#[must_use]
pub fn normalized_levenshtein_similarity(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    let a_len = a.chars().fold(0_u32, |acc, _| acc.saturating_add(1));
    let b_len = b.chars().fold(0_u32, |acc, _| acc.saturating_add(1));
    let max_len = a_len.max(b_len);
    if max_len == 0 {
        return 1.0;
    }
    let dist = u32::try_from(levenshtein_distance(a, b)).unwrap_or_else(|overflow| {
        tracing::warn!(%overflow, "levenshtein distance exceeded u32::MAX");
        u32::MAX
    });
    f64::from(max_len.saturating_sub(dist)) / f64::from(max_len)
}

fn split_lines_with_offsets(content: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for raw_line in content.split_inclusive('\n') {
        let start = offset;
        let end = offset + raw_line.len();
        let stripped = raw_line
            .strip_suffix("\r\n")
            .or_else(|| raw_line.strip_suffix('\n'))
            .unwrap_or(raw_line);
        out.push((start, end, stripped));
        offset = end;
    }
    if content.is_empty() {
        out.push((0, 0, ""));
    }
    out
}

fn replace_byte_span_preserving_trailing_newline(
    content: &str,
    span_start: usize,
    span_end: usize,
    replacement: &str,
) -> String {
    let original_slice = &content[span_start..span_end];
    let mut adjusted_replacement = replacement.to_owned();
    if original_slice.ends_with('\n')
        && !adjusted_replacement.ends_with('\n')
        && !adjusted_replacement.is_empty()
    {
        adjusted_replacement.push('\n');
    }
    let mut out = String::with_capacity(content.len() + adjusted_replacement.len());
    out.push_str(&content[..span_start]);
    out.push_str(&adjusted_replacement);
    out.push_str(&content[span_end..]);
    out
}

/// Tier 1: Byte-exact substring replacer (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExactReplacer;

impl ExactReplacer {
    /// Attempts a unique byte-exact replacement.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        if old_str.is_empty() {
            return None;
        }
        let requires_line_start =
            old_str.starts_with(' ') || old_str.starts_with('\t') || old_str.contains('\n');
        let matches: Vec<(usize, &str)> = content
            .match_indices(old_str)
            .filter(|&(idx, _)| {
                !requires_line_start
                    || idx == 0
                    || content.as_bytes().get(idx.wrapping_sub(1)) == Some(&b'\n')
            })
            .collect();
        let [(start, matched_slice)] = matches.as_slice() else {
            return None;
        };
        let end = *start + matched_slice.len();
        let new_content = format!("{}{new_str}{}", &content[..*start], &content[end..]);
        Some(CascadeReplaceOutcome {
            new_content,
            matched_tier: FuzzyReplaceTier::Exact,
            replacements_made: 1,
            similarity_score: 1.0,
            matched_byte_span: (*start, end),
        })
    }
}

/// Tier 2: Line-trimmed replacer ignoring leading/trailing whitespace per line (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LineTrimmedReplacer;

impl LineTrimmedReplacer {
    /// Attempts a unique line-trimmed replacement while preserving target indentation.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<&str> = old_str.lines().collect();
        if old_lines.is_empty() || old_lines.len() > content_lines.len() {
            return None;
        }
        let mut candidates = Vec::new();
        for win_start in 0..=(content_lines.len() - old_lines.len()) {
            let matches_all = old_lines.iter().enumerate().all(|(i, old_line)| {
                content_lines
                    .get(win_start + i)
                    .is_some_and(|(_, _, cl)| cl.trim() == old_line.trim())
            });
            if matches_all && old_lines.iter().any(|l| !l.trim().is_empty()) {
                candidates.push(win_start);
            }
        }
        let &[win_start] = candidates.as_slice() else {
            return None;
        };
        let win_end = win_start + old_lines.len() - 1;
        let &(span_start, _, first_content_line) = content_lines.get(win_start)?;
        let span_end = content_lines.get(win_end)?.1;
        let target_indent: String = first_content_line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let old_first_indent: String = old_lines
            .first()?
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let reindented_new = reindent_block(new_str, &old_first_indent, &target_indent);
        let new_content = replace_byte_span_preserving_trailing_newline(
            content,
            span_start,
            span_end,
            &reindented_new,
        );
        Some(CascadeReplaceOutcome {
            new_content,
            matched_tier: FuzzyReplaceTier::LineTrimmed,
            replacements_made: 1,
            similarity_score: 0.98,
            matched_byte_span: (span_start, span_end),
        })
    }
}

/// Tier 3: Block anchor replacer matching first and last lines + Levenshtein >= 0.85 (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockAnchorReplacer;

impl BlockAnchorReplacer {
    /// Attempts a block-anchor replacement when first and last lines match and similarity >= 0.85.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<&str> = old_str.lines().collect();
        if old_lines.len() < 3 || content_lines.len() < 3 {
            return None;
        }
        let (first_anchor, last_anchor) = (old_lines.first()?.trim(), old_lines.last()?.trim());
        if first_anchor.is_empty() || last_anchor.is_empty() {
            return None;
        }
        let old_norm: String = old_lines
            .iter()
            .map(|l| l.trim())
            .collect::<Vec<_>>()
            .join("\n");
        let old_ws: String = old_lines
            .iter()
            .map(|l| collapse_horizontal_ws(l))
            .collect::<Vec<_>>()
            .join("\n");
        let mut best_match: Option<(usize, usize, f64)> = None;
        let min_win = old_lines.len().saturating_sub(2).max(2);
        let max_win = (old_lines.len() + 2).min(content_lines.len());
        for (start_idx, &(_, _, start_line)) in content_lines.iter().enumerate() {
            if start_line.trim() != first_anchor {
                continue;
            }
            for win_len in min_win..=max_win {
                let end_idx = start_idx + win_len - 1;
                let Some(&(_, _, end_line)) = content_lines.get(end_idx) else {
                    break;
                };
                let Some(win_lines) = content_lines.get(start_idx..=end_idx) else {
                    continue;
                };
                if end_line.trim() != last_anchor {
                    continue;
                }
                let cand_ws: String = win_lines
                    .iter()
                    .map(|(_, _, l)| collapse_horizontal_ws(l))
                    .collect::<Vec<_>>()
                    .join("\n");
                if cand_ws == old_ws {
                    continue;
                }
                let cand_norm: String = win_lines
                    .iter()
                    .map(|(_, _, l)| l.trim())
                    .collect::<Vec<_>>()
                    .join("\n");
                let sim = normalized_levenshtein_similarity(&cand_norm, &old_norm);
                if sim >= BLOCK_ANCHOR_MIN_SIMILARITY
                    && best_match.is_none_or(|(_, _, prev_sim)| sim > prev_sim)
                {
                    best_match = Some((start_idx, end_idx, sim));
                }
            }
        }
        let (start_idx, end_idx, sim) = best_match?;
        let (span_start, span_end) = (
            content_lines.get(start_idx)?.0,
            content_lines.get(end_idx)?.1,
        );
        Some(CascadeReplaceOutcome {
            new_content: replace_byte_span_preserving_trailing_newline(
                content, span_start, span_end, new_str,
            ),
            matched_tier: FuzzyReplaceTier::BlockAnchor,
            replacements_made: 1,
            similarity_score: sim,
            matched_byte_span: (span_start, span_end),
        })
    }
}

fn collapse_horizontal_ws(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Tier 4: Whitespace-normalized replacer collapsing internal runs of spaces/tabs (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WhitespaceNormalizedReplacer;

impl WhitespaceNormalizedReplacer {
    /// Attempts a replacement after collapsing runs of internal spaces and tabs.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<String> = old_str.lines().map(collapse_horizontal_ws).collect();
        if old_lines.is_empty() || old_lines.len() > content_lines.len() {
            return None;
        }
        let mut candidates = Vec::new();
        for win_start in 0..=(content_lines.len() - old_lines.len()) {
            let matches_all = old_lines.iter().enumerate().all(|(i, old_norm)| {
                let Some(&(_, _, cand_line)) = content_lines.get(win_start + i) else {
                    return false;
                };
                let same_leading = old_lines.len() == 1
                    || leading_space_equivalent(cand_line)
                        == leading_space_equivalent(old_str.lines().nth(i).unwrap_or(""));
                same_leading && collapse_horizontal_ws(cand_line) == *old_norm
            });
            if matches_all && old_lines.iter().any(|l| !l.is_empty()) {
                candidates.push(win_start);
            }
        }
        let &[win_start] = candidates.as_slice() else {
            return None;
        };
        let win_end = win_start + old_lines.len() - 1;
        let (span_start, span_end) = (
            content_lines.get(win_start)?.0,
            content_lines.get(win_end)?.1,
        );
        Some(CascadeReplaceOutcome {
            new_content: replace_byte_span_preserving_trailing_newline(
                content, span_start, span_end, new_str,
            ),
            matched_tier: FuzzyReplaceTier::WhitespaceNormalized,
            replacements_made: 1,
            similarity_score: 0.95,
            matched_byte_span: (span_start, span_end),
        })
    }
}

fn leading_space_equivalent(line: &str) -> usize {
    line.chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

fn min_common_indent(lines: &[&str]) -> usize {
    match lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading_space_equivalent(l))
        .min()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    }
}

fn reindent_block(block: &str, old_prefix: &str, new_prefix: &str) -> String {
    if old_prefix == new_prefix {
        return block.to_owned();
    }
    block
        .lines()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else if let Some(stripped) = line.strip_prefix(old_prefix) {
                format!("{new_prefix}{stripped}")
            } else {
                format!("{new_prefix}{}", line.trim_start())
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn reindent_relative(new_str: &str, win_base: usize) -> String {
    let new_lines: Vec<&str> = new_str.lines().collect();
    let new_base = min_common_indent(&new_lines);
    new_lines
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                String::new()
            } else {
                let rel = leading_space_equivalent(l).saturating_sub(new_base);
                format!("{}{}", " ".repeat(win_base + rel), l.trim_start())
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Tier 5: Indentation-flexible replacer matching relative indentation deltas (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct IndentationFlexibleReplacer;

impl IndentationFlexibleReplacer {
    /// Matches relative indentation deltas after stripping common leading indentation.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<&str> = old_str.lines().collect();
        if old_lines.len() < 2 || old_lines.len() > content_lines.len() {
            return None;
        }
        let old_base = min_common_indent(&old_lines);
        let old_rel: Vec<(usize, String)> = old_lines
            .iter()
            .map(|l| {
                if l.trim().is_empty() {
                    (0, String::new())
                } else {
                    (
                        leading_space_equivalent(l).saturating_sub(old_base),
                        collapse_horizontal_ws(l),
                    )
                }
            })
            .collect();
        let mut candidates = Vec::new();
        for win_start in 0..=(content_lines.len() - old_lines.len()) {
            let win_slice: Vec<&str> = content_lines
                .get(win_start..win_start + old_lines.len())?
                .iter()
                .map(|(_, _, l)| *l)
                .collect();
            let win_base = min_common_indent(&win_slice);
            let matches_rel = win_slice
                .iter()
                .zip(&old_rel)
                .all(|(l, (old_ind, old_ws))| {
                    if l.trim().is_empty() {
                        old_ws.is_empty()
                    } else {
                        leading_space_equivalent(l).saturating_sub(win_base) == *old_ind
                            && collapse_horizontal_ws(l) == *old_ws
                    }
                });
            if matches_rel {
                candidates.push((win_start, win_base));
            }
        }
        let &[(win_start, win_base)] = candidates.as_slice() else {
            return None;
        };
        let win_end = win_start + old_lines.len() - 1;
        let (span_start, span_end) = (
            content_lines.get(win_start)?.0,
            content_lines.get(win_end)?.1,
        );
        let reindented = reindent_relative(new_str, win_base);
        Some(CascadeReplaceOutcome {
            new_content: replace_byte_span_preserving_trailing_newline(
                content,
                span_start,
                span_end,
                &reindented,
            ),
            matched_tier: FuzzyReplaceTier::IndentationFlexible,
            replacements_made: 1,
            similarity_score: 0.94,
            matched_byte_span: (span_start, span_end),
        })
    }
}

fn unescape_model_literals(input: &str) -> String {
    input
        .replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\r", "\r")
        .replace("\\\"", "\"")
        .replace("\\'", "'")
}

/// Tier 6: Escape-normalized replacer unescaping literal `\n`, `\t`, `\"` sequences (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EscapeNormalizedReplacer;

impl EscapeNormalizedReplacer {
    /// Normalizes literal escape sequences from model JSON arguments and matches.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let unescaped_old = unescape_model_literals(old_str);
        if unescaped_old == old_str {
            return None;
        }
        let unescaped_new = unescape_model_literals(new_str);
        if let Some(mut exact) = ExactReplacer::try_replace(content, &unescaped_old, &unescaped_new)
        {
            exact.matched_tier = FuzzyReplaceTier::EscapeNormalized;
            exact.similarity_score = 0.93;
            return Some(exact);
        }
        LineTrimmedReplacer::try_replace(content, &unescaped_old, &unescaped_new).map(|mut lt| {
            lt.matched_tier = FuzzyReplaceTier::EscapeNormalized;
            lt.similarity_score = 0.92;
            lt
        })
    }
}

/// Tier 7: Trimmed-boundary replacer stripping leading/trailing blank lines on `old_str` (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TrimmedBoundaryReplacer;

impl TrimmedBoundaryReplacer {
    /// Strips leading and trailing blank lines on `old_str` before matching.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        let old_lines: Vec<&str> = old_str.lines().collect();
        let first_non_blank = old_lines.iter().position(|l| !l.trim().is_empty())?;
        let last_non_blank = old_lines.iter().rposition(|l| !l.trim().is_empty())?;
        if first_non_blank == 0
            && last_non_blank + 1 == old_lines.len()
            && !old_str.starts_with('\n')
            && !old_str.ends_with('\n')
        {
            return None;
        }
        let trimmed_old = old_lines.get(first_non_blank..=last_non_blank)?.join("\n");
        let new_lines: Vec<&str> = new_str.lines().collect();
        let trimmed_new = if let (Some(nf), Some(nl)) = (
            new_lines.iter().position(|l| !l.trim().is_empty()),
            new_lines.iter().rposition(|l| !l.trim().is_empty()),
        ) {
            new_lines.get(nf..=nl)?.join("\n")
        } else {
            new_str.trim_matches('\n').to_owned()
        };
        if let Some(mut exact) = ExactReplacer::try_replace(content, &trimmed_old, &trimmed_new) {
            exact.matched_tier = FuzzyReplaceTier::TrimmedBoundary;
            exact.similarity_score = 0.91;
            return Some(exact);
        }
        LineTrimmedReplacer::try_replace(content, &trimmed_old, &trimmed_new).map(|mut lt| {
            lt.matched_tier = FuzzyReplaceTier::TrimmedBoundary;
            lt.similarity_score = 0.90;
            lt
        })
    }
}

/// Tier 8: Context-aware replacer using surrounding context or line hints to disambiguate (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ContextAwareReplacer;

impl ContextAwareReplacer {
    /// Uses `line_hint` (`(start_line, end_line)`) or best context-window similarity (`>= 0.80`) to disambiguate.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
        line_hint: Option<(usize, usize)>,
    ) -> Option<CascadeReplaceOutcome> {
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<&str> = old_str.lines().collect();
        if old_lines.is_empty() || old_lines.len() > content_lines.len() {
            return None;
        }
        let old_norm: String = old_lines
            .iter()
            .map(|l| collapse_horizontal_ws(l))
            .collect::<Vec<_>>()
            .join("\n");
        let mut scored_windows: Vec<(usize, f64, usize)> = Vec::new();
        for win_start in 0..=(content_lines.len() - old_lines.len()) {
            let cand_norm: String = content_lines
                .get(win_start..win_start + old_lines.len())?
                .iter()
                .map(|(_, _, l)| collapse_horizontal_ws(l))
                .collect::<Vec<_>>()
                .join("\n");
            let sim = normalized_levenshtein_similarity(&cand_norm, &old_norm);
            if sim >= CONTEXT_AWARE_MIN_SIMILARITY {
                let dist_to_hint = line_hint.map_or(0, |(h, _)| (win_start + 1).abs_diff(h));
                scored_windows.push((win_start, sim, dist_to_hint));
            }
        }
        scored_windows.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let &(best_start, best_sim, best_dist) = scored_windows.first()?;
        if let Some(&(_, second_sim, second_dist)) = scored_windows.get(1)
            && best_dist == second_dist
            && (best_sim - second_sim).abs() < 1e-6
        {
            return None;
        }
        let win_end = best_start + old_lines.len() - 1;
        let (span_start, span_end) = (
            content_lines.get(best_start)?.0,
            content_lines.get(win_end)?.1,
        );
        let win_slice: Vec<&str> = content_lines
            .get(best_start..=win_end)?
            .iter()
            .map(|(_, _, l)| *l)
            .collect();
        let reindented = reindent_relative(new_str, min_common_indent(&win_slice));
        Some(CascadeReplaceOutcome {
            new_content: replace_byte_span_preserving_trailing_newline(
                content,
                span_start,
                span_end,
                &reindented,
            ),
            matched_tier: FuzzyReplaceTier::ContextAware,
            replacements_made: 1,
            similarity_score: best_sim,
            matched_byte_span: (span_start, span_end),
        })
    }
}

/// Tier 9: Multi-occurrence replacer when `replace_all: true` is specified (`L130.B.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiOccurrenceReplacer;

impl MultiOccurrenceReplacer {
    /// Replaces all non-overlapping occurrences of `old_str` in `content`.
    #[must_use]
    pub fn try_replace(
        content: &str,
        old_str: &str,
        new_str: &str,
    ) -> Option<CascadeReplaceOutcome> {
        if old_str.is_empty() {
            return None;
        }
        let matches: Vec<(usize, &str)> = content.match_indices(old_str).collect();
        if let Some(&(first_start, first_matched)) = matches.first() {
            return Some(CascadeReplaceOutcome {
                new_content: content.replace(old_str, new_str),
                matched_tier: FuzzyReplaceTier::MultiOccurrence,
                replacements_made: matches.len(),
                similarity_score: 1.0,
                matched_byte_span: (first_start, first_start + first_matched.len()),
            });
        }
        let content_lines = split_lines_with_offsets(content);
        let old_lines: Vec<&str> = old_str.lines().collect();
        if old_lines.is_empty() || old_lines.len() > content_lines.len() {
            return None;
        }
        let (mut matched_spans, mut idx) = (Vec::new(), 0usize);
        while idx + old_lines.len() <= content_lines.len() {
            let is_match = old_lines.iter().enumerate().all(|(off, ol)| {
                content_lines
                    .get(idx + off)
                    .is_some_and(|(_, _, cl)| cl.trim() == ol.trim())
            });
            if is_match {
                matched_spans.push((
                    content_lines.get(idx)?.0,
                    content_lines.get(idx + old_lines.len() - 1)?.1,
                ));
                idx += old_lines.len();
            } else {
                idx += 1;
            }
        }
        let &first_matched_span = matched_spans.first()?;
        let mut rebuilt = content.to_owned();
        for &(s, e) in matched_spans.iter().rev() {
            rebuilt = replace_byte_span_preserving_trailing_newline(&rebuilt, s, e, new_str);
        }
        Some(CascadeReplaceOutcome {
            new_content: rebuilt,
            matched_tier: FuzzyReplaceTier::MultiOccurrence,
            replacements_made: matched_spans.len(),
            similarity_score: 0.96,
            matched_byte_span: first_matched_span,
        })
    }
}

fn parse_line_number_prefix(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let colon_idx = trimmed.find(':')?;
    let digits = trimmed.get(..colon_idx)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let Ok(line_num) = digits.parse::<usize>() else {
        return None;
    };
    (line_num > 0)
        .then(|| {
            trimmed
                .get(colon_idx + 1..)
                .map(|a| (line_num, a.strip_prefix(' ').unwrap_or(a)))
        })
        .flatten()
}

/// Strips sequential `file_read` line-number prefixes (`N: ...`) from `old_str` (and `new_str` if present).
#[must_use]
pub fn strip_line_number_prefixes_if_present(
    old_str: &str,
    new_str: &str,
) -> Option<(String, String, Option<usize>)> {
    let (mut first_line, mut prev_line, mut stripped_old_lines) = (None, None, Vec::new());
    for (idx, line) in old_str.lines().enumerate() {
        if line.trim().is_empty() {
            stripped_old_lines.push("");
            continue;
        }
        let (num, rest) = parse_line_number_prefix(line)?;
        if let (Some(first), Some(prev)) = (first_line, prev_line)
            && num != prev + 1
            && num != first + idx
        {
            return None;
        }
        first_line = first_line.or(Some(num));
        prev_line = Some(num);
        stripped_old_lines.push(rest);
    }
    let first_num = first_line?;
    let mut stripped_old = stripped_old_lines.join("\n");
    if old_str.ends_with('\n') {
        stripped_old.push('\n');
    }
    let new_non_empty: Vec<&str> = new_str.lines().filter(|l| !l.trim().is_empty()).collect();
    let stripped_new = if !new_non_empty.is_empty()
        && new_non_empty
            .iter()
            .all(|l| parse_line_number_prefix(l).is_some())
    {
        let mut s = new_str
            .lines()
            .map(|l| parse_line_number_prefix(l).map_or(l, |(_, r)| r))
            .collect::<Vec<_>>()
            .join("\n");
        if new_str.ends_with('\n') {
            s.push('\n');
        }
        s
    } else {
        new_str.to_owned()
    };
    Some((stripped_old, stripped_new, Some(first_num)))
}

fn run_single_match_tiers(
    content: &str,
    old_str: &str,
    new_str: &str,
    line_hint: Option<(usize, usize)>,
) -> Option<CascadeReplaceOutcome> {
    ExactReplacer::try_replace(content, old_str, new_str)
        .or_else(|| LineTrimmedReplacer::try_replace(content, old_str, new_str))
        .or_else(|| BlockAnchorReplacer::try_replace(content, old_str, new_str))
        .or_else(|| WhitespaceNormalizedReplacer::try_replace(content, old_str, new_str))
        .or_else(|| IndentationFlexibleReplacer::try_replace(content, old_str, new_str))
        .or_else(|| EscapeNormalizedReplacer::try_replace(content, old_str, new_str))
        .or_else(|| TrimmedBoundaryReplacer::try_replace(content, old_str, new_str))
        .or_else(|| ContextAwareReplacer::try_replace(content, old_str, new_str, line_hint))
}

/// Evaluates the deterministic 9-tier fuzzy replacement cascade (`L130.B.1`).
///
/// # Errors
/// Returns a diagnostic `String` if none of the 9 tiers match `old_str` in `content`.
pub fn apply_9_tier_fuzzy_cascade(
    content: &str,
    old_str: &str,
    new_str: &str,
    replace_all: bool,
    line_hint: Option<(usize, usize)>,
) -> Result<CascadeReplaceOutcome, String> {
    if old_str.is_empty() {
        return Err("old_string cannot be empty".to_owned());
    }
    if replace_all
        && let Some(outcome) = MultiOccurrenceReplacer::try_replace(content, old_str, new_str)
    {
        return Ok(outcome);
    }
    if !replace_all && let Some(outcome) = ExactReplacer::try_replace(content, old_str, new_str) {
        return Ok(outcome);
    }
    if let Some((stripped_old, stripped_new, hint_line)) =
        strip_line_number_prefixes_if_present(old_str, new_str)
    {
        if replace_all
            && let Some(outcome) =
                MultiOccurrenceReplacer::try_replace(content, &stripped_old, &stripped_new)
        {
            return Ok(outcome);
        }
        let eff_hint = line_hint.or_else(|| hint_line.map(|l| (l, l)));
        if let Some(outcome) =
            run_single_match_tiers(content, &stripped_old, &stripped_new, eff_hint)
        {
            return Ok(outcome);
        }
    }
    run_single_match_tiers(content, old_str, new_str, line_hint).ok_or_else(|| {
        format!(
            "9-tier fuzzy replacement cascade failed to locate old_string ({} bytes) in target content",
            old_str.len()
        )
    })
}
