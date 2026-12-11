//! Fuzzy unified diff hunk matching and application (`L91.A.3`, `L98.A.3`).

#![forbid(unsafe_code)]

use super::parser::{HunkLine, ParsedHunk, TrailingNewlinePolicy};
use crate::{tool::ToolError, types::ToolName};

/// Maximum line offset drift (`±3` lines) tolerated when matching unified diff hunks (`L91.A.3`).
pub const MAX_FUZZY_LINE_DRIFT: usize = 3;

const CRLF_LINE_SEP: &str = "\r\n";
const LF_LINE_SEP: &str = "\n";
const HUNK_HEADER_BARE: &str = "@@";
const HUNK_HEADER_OLD_PREFIX: &str = "@@ -";
const HUNK_HEADER_OLD_SUFFIX: &str = " @@";
const AMBIGUOUS_LINE_LIST_SEP: &str = ", ";
const MAX_AMBIGUOUS_CANDIDATE_LINES_SHOWN: usize = 8;

fn hunk_matches_at(
    file_lines: &[String],
    candidate_idx: usize,
    pre_image: &[&str],
    trim_whitespace: bool,
) -> bool {
    if pre_image.is_empty() {
        return candidate_idx <= file_lines.len();
    }
    if candidate_idx.saturating_add(pre_image.len()) > file_lines.len() {
        return false;
    }
    for (offset, &expected) in pre_image.iter().enumerate() {
        let Some(actual) = file_lines.get(candidate_idx.saturating_add(offset)) else {
            return false;
        };
        let matched = if trim_whitespace {
            actual.trim() == expected.trim()
        } else {
            actual == expected
        };
        if !matched {
            return false;
        }
    }
    true
}

struct CandidateSearchResult {
    match_idx: usize,
    drift: usize,
    pre_len: usize,
    post_image: Vec<String>,
    trailing_ctx: usize,
}

fn compute_drift_for_candidate(
    cand: usize,
    old_start: Option<usize>,
    cumulative_delta: isize,
) -> usize {
    match old_start {
        Some(start) => {
            let raw_base = start.saturating_sub(1);
            let shifted_base = raw_base
                .cast_signed()
                .saturating_add(cumulative_delta)
                .max(0)
                .cast_unsigned();
            cand.abs_diff(shifted_base).min(cand.abs_diff(raw_base))
        }
        None => 0,
    }
}

struct HunkMatchContext<'a> {
    raw_path: &'a str,
    hunk_idx: usize,
    lines: &'a [String],
    min_next_idx: usize,
    old_start: Option<usize>,
    cumulative_delta: isize,
    tool_name: &'a ToolName,
}

fn find_pre_image_match(
    ctx: &HunkMatchContext<'_>,
    pre_image: &[&str],
) -> Result<Option<(usize, usize)>, ToolError> {
    // 1. Advisory proximity window search (`±MAX_FUZZY_LINE_DRIFT`) when old_start is present.
    if let Some(start) = ctx.old_start {
        let raw_base = start.saturating_sub(1);
        let shifted_base = raw_base
            .cast_signed()
            .saturating_add(ctx.cumulative_delta)
            .max(0)
            .cast_unsigned();

        for trim_ws in [false, true] {
            for drift in 0..=MAX_FUZZY_LINE_DRIFT {
                let mut candidates = Vec::with_capacity(4);
                for base in [shifted_base, raw_base] {
                    if drift == 0 {
                        candidates.push(base);
                    } else {
                        if let Some(minus) = base.checked_sub(drift) {
                            candidates.push(minus);
                        }
                        candidates.push(base.saturating_add(drift));
                    }
                }
                for cand in candidates {
                    if cand >= ctx.min_next_idx
                        && hunk_matches_at(ctx.lines, cand, pre_image, trim_ws)
                    {
                        let effective_drift =
                            cand.abs_diff(shifted_base).min(cand.abs_diff(raw_base));
                        if effective_drift <= MAX_FUZZY_LINE_DRIFT {
                            return Ok(Some((cand, effective_drift)));
                        }
                    }
                }
            }
        }
    }

    // 2. Whole-file content search fallback (`L98.A.3`): locate by content across the file.
    let max_start = ctx.lines.len().saturating_sub(pre_image.len());
    for trim_ws in [false, true] {
        let mut content_matches = Vec::new();
        for cand in ctx.min_next_idx..=max_start {
            if hunk_matches_at(ctx.lines, cand, pre_image, trim_ws) {
                content_matches.push(cand);
            }
        }
        if let [cand] = content_matches.as_slice() {
            let cand = *cand;
            let drift = compute_drift_for_candidate(cand, ctx.old_start, ctx.cumulative_delta);
            return Ok(Some((cand, drift)));
        } else if content_matches.len() > 1 {
            if let Some(start) = ctx.old_start {
                let raw_base = start.saturating_sub(1);
                let shifted_base = raw_base
                    .cast_signed()
                    .saturating_add(ctx.cumulative_delta)
                    .max(0)
                    .cast_unsigned();
                let mut scored: Vec<(usize, usize)> = content_matches
                    .iter()
                    .map(|&cand| {
                        let d = cand.abs_diff(shifted_base).min(cand.abs_diff(raw_base));
                        (cand, d)
                    })
                    .collect();
                scored.sort_by_key(|&(_, d)| d);
                if let [first, second, ..] = scored.as_slice()
                    && first.1 < second.1
                {
                    return Ok(Some(*first));
                }
            }
            let line_list = content_matches
                .iter()
                .take(MAX_AMBIGUOUS_CANDIDATE_LINES_SHOWN)
                .map(|idx| (idx + 1).to_string())
                .collect::<Vec<_>>()
                .join(AMBIGUOUS_LINE_LIST_SEP);
            return Err(ToolError::ExecutionFailed {
                name: ctx.tool_name.clone(),
                message: format!(
                    "hunk #{} in '{}' is ambiguous: pre-image matched {} candidate positions at line(s) {}; \
                     include more surrounding context lines to disambiguate",
                    ctx.hunk_idx + 1,
                    ctx.raw_path,
                    content_matches.len(),
                    line_list
                ),
            });
        }
    }
    Ok(None)
}

fn trim_trailing_empty_context_hunk_lines(hunk_lines: &[HunkLine]) -> Option<Vec<&HunkLine>> {
    let last_non_empty_pre = hunk_lines.iter().rposition(|hl| match hl {
        HunkLine::Remove(_) => true,
        HunkLine::Context(s) => !s.is_empty(),
        HunkLine::Add(_) => false,
    });
    let has_trailing_empty_ctx = match last_non_empty_pre {
        Some(idx) => hunk_lines.get(idx.saturating_add(1)..).is_some_and(|tail| {
            tail.iter()
                .any(|hl| matches!(hl, HunkLine::Context(s) if s.is_empty()))
        }),
        None => hunk_lines
            .iter()
            .any(|hl| matches!(hl, HunkLine::Context(s) if s.is_empty())),
    };
    if !has_trailing_empty_ctx {
        return None;
    }
    let trimmed: Vec<&HunkLine> = hunk_lines
        .iter()
        .enumerate()
        .filter_map(|(i, hl)| {
            let is_after = last_non_empty_pre.is_none_or(|last_idx| i > last_idx);
            if is_after && matches!(hl, HunkLine::Context(s) if s.is_empty()) {
                None
            } else {
                Some(hl)
            }
        })
        .collect();
    Some(trimmed)
}

fn try_single_unique_remove_fallback(
    lines: &[String],
    min_next_idx: usize,
    hunk_lines: &[HunkLine],
    old_start: Option<usize>,
    old_count: Option<usize>,
    cumulative_delta: isize,
) -> Option<CandidateSearchResult> {
    const MAX_INACCURATE_CONTEXT_FALLBACK_DRIFT: usize = 32;
    let has_non_empty_context = hunk_lines
        .iter()
        .any(|hl| matches!(hl, HunkLine::Context(s) if !s.trim().is_empty()));
    if has_non_empty_context && (old_start.is_none() || old_count.is_some()) {
        return None;
    }

    let first_edit = hunk_lines
        .iter()
        .position(|hl| matches!(hl, HunkLine::Remove(_) | HunkLine::Add(_)))?;
    let last_edit = hunk_lines
        .iter()
        .rposition(|hl| matches!(hl, HunkLine::Remove(_) | HunkLine::Add(_)))?;
    let edit_slice = hunk_lines.get(first_edit..=last_edit)?;
    if edit_slice
        .iter()
        .any(|hl| matches!(hl, HunkLine::Context(_)))
    {
        return None;
    }

    let first_remove = hunk_lines
        .iter()
        .position(|hl| matches!(hl, HunkLine::Remove(_)))?;
    let last_remove = hunk_lines
        .iter()
        .rposition(|hl| matches!(hl, HunkLine::Remove(_)))?;
    let remove_region = hunk_lines.get(first_remove..=last_remove)?;
    if !remove_region
        .iter()
        .all(|hl| matches!(hl, HunkLine::Remove(_)))
    {
        return None;
    }

    let remove_lines: Vec<&str> = remove_region
        .iter()
        .filter_map(|hl| match hl {
            HunkLine::Remove(s) => Some(s.as_str()),
            HunkLine::Context(_) | HunkLine::Add(_) => None,
        })
        .collect();
    if remove_lines.is_empty()
        || lines.len() < remove_lines.len()
        || (has_non_empty_context
            && !remove_lines
                .iter()
                .any(|l| l.chars().any(char::is_alphanumeric)))
    {
        return None;
    }

    let add_lines: Vec<String> = edit_slice
        .iter()
        .filter_map(|hl| match hl {
            HunkLine::Add(s) => Some(s.clone()),
            HunkLine::Context(_) | HunkLine::Remove(_) => None,
        })
        .collect();

    let max_start = lines.len().saturating_sub(remove_lines.len());
    for trim_ws in [false, true] {
        let mut matches = Vec::new();
        for cand in min_next_idx..=max_start {
            if hunk_matches_at(lines, cand, &remove_lines, trim_ws) {
                matches.push(cand);
            }
        }
        if let [unique_idx] = matches.as_slice() {
            let match_idx = *unique_idx;
            let drift = compute_drift_for_candidate(match_idx, old_start, cumulative_delta);
            if has_non_empty_context && drift > MAX_INACCURATE_CONTEXT_FALLBACK_DRIFT {
                return None;
            }
            return Some(CandidateSearchResult {
                match_idx,
                drift,
                pre_len: remove_lines.len(),
                post_image: add_lines,
                trailing_ctx: 0,
            });
        }
        if matches.len() >= 2 {
            return None;
        }
    }
    None
}

pub(crate) fn apply_hunks_to_content(
    raw_path: &str,
    old_content: &str,
    hunks: &[ParsedHunk],
    tool_name: &ToolName,
) -> Result<(String, usize), ToolError> {
    let line_sep = if old_content.contains(CRLF_LINE_SEP) {
        CRLF_LINE_SEP
    } else {
        LF_LINE_SEP
    };
    let initial_newline_policy = if old_content.ends_with('\n') || old_content.is_empty() {
        TrailingNewlinePolicy::AppendNewline
    } else {
        TrailingNewlinePolicy::OmitTrailingNewline
    };
    let mut lines: Vec<String> = old_content
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_owned())
        .collect();

    let mut cumulative_delta: isize = 0;
    let mut min_next_idx: usize = 0;
    let mut max_drift_observed: usize = 0;
    let mut eof_newline_policy = initial_newline_policy;

    for (hunk_idx, hunk) in hunks.iter().enumerate() {
        let pre_image: Vec<&str> = hunk
            .lines
            .iter()
            .filter_map(|hl| match hl {
                HunkLine::Context(s) | HunkLine::Remove(s) => Some(s.as_str()),
                HunkLine::Add(_) => None,
            })
            .collect();

        let post_image: Vec<String> = hunk
            .lines
            .iter()
            .filter_map(|hl| match hl {
                HunkLine::Context(s) | HunkLine::Add(s) => Some(s.clone()),
                HunkLine::Remove(_) => None,
            })
            .collect();

        let match_ctx = HunkMatchContext {
            raw_path,
            hunk_idx,
            lines: &lines,
            min_next_idx,
            old_start: hunk.old_start,
            cumulative_delta,
            tool_name,
        };

        let initial_match = find_pre_image_match(&match_ctx, &pre_image)?;

        let resolved: Option<CandidateSearchResult> =
            if let Some((match_idx, drift)) = initial_match {
                let trailing_ctx = hunk
                    .lines
                    .iter()
                    .rev()
                    .take_while(|hl| matches!(hl, HunkLine::Context(_)))
                    .count();
                Some(CandidateSearchResult {
                    match_idx,
                    drift,
                    pre_len: pre_image.len(),
                    post_image,
                    trailing_ctx,
                })
            } else {
                let mut trimmed_match = None;
                if let Some(trimmed_lines) = trim_trailing_empty_context_hunk_lines(&hunk.lines) {
                    let trimmed_pre: Vec<&str> = trimmed_lines
                        .iter()
                        .filter_map(|hl| match hl {
                            HunkLine::Context(s) | HunkLine::Remove(s) => Some(s.as_str()),
                            HunkLine::Add(_) => None,
                        })
                        .collect();
                    if (!trimmed_pre.is_empty() || lines.is_empty())
                        && let Some((match_idx, drift)) =
                            find_pre_image_match(&match_ctx, &trimmed_pre)?
                    {
                        let trimmed_post: Vec<String> = trimmed_lines
                            .iter()
                            .filter_map(|hl| match hl {
                                HunkLine::Context(s) | HunkLine::Add(s) => Some(s.clone()),
                                HunkLine::Remove(_) => None,
                            })
                            .collect();
                        let trailing_ctx = trimmed_lines
                            .iter()
                            .rev()
                            .take_while(|hl| matches!(hl, HunkLine::Context(_)))
                            .count();
                        trimmed_match = Some(CandidateSearchResult {
                            match_idx,
                            drift,
                            pre_len: trimmed_pre.len(),
                            post_image: trimmed_post,
                            trailing_ctx,
                        });
                    }
                }
                trimmed_match.or_else(|| {
                    try_single_unique_remove_fallback(
                        &lines,
                        min_next_idx,
                        &hunk.lines,
                        hunk.old_start,
                        hunk.old_count,
                        cumulative_delta,
                    )
                })
            };

        let Some(applied) = resolved else {
            let header_desc = match hunk.old_start {
                Some(s) => format!("{HUNK_HEADER_OLD_PREFIX}{s}{HUNK_HEADER_OLD_SUFFIX}"),
                None => HUNK_HEADER_BARE.to_owned(),
            };
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!(
                    "hunk #{} ({header_desc}) failed to apply to '{}': context lines not found in file",
                    hunk_idx + 1,
                    raw_path,
                ),
            });
        };

        max_drift_observed = max_drift_observed.max(applied.drift);
        let pre_len = applied.pre_len;
        let post_len = applied.post_image.len();
        let touches_eof = applied.match_idx.saturating_add(pre_len) == lines.len();
        lines.splice(
            applied.match_idx..applied.match_idx + pre_len,
            applied.post_image,
        );
        if touches_eof {
            eof_newline_policy = if hunk.no_newline_marker.omits_new_newline() {
                TrailingNewlinePolicy::OmitTrailingNewline
            } else {
                initial_newline_policy
            };
        }
        min_next_idx = applied
            .match_idx
            .saturating_add(post_len)
            .saturating_sub(applied.trailing_ctx);
        cumulative_delta = cumulative_delta
            .saturating_add(post_len.cast_signed())
            .saturating_sub(pre_len.cast_signed());
    }

    let mut new_content = lines.join(line_sep);
    if eof_newline_policy == TrailingNewlinePolicy::AppendNewline && !new_content.is_empty() {
        new_content.push_str(line_sep);
    }
    Ok((new_content, max_drift_observed))
}
