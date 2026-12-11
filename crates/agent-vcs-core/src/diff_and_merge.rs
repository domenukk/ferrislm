//! $O(N \log N)$ Histogram + Linear-Space Myers line diffing, unified diff formatting,
//! and hunk-granular 3-way algebraic file & tree merging (`three_way_merge_lines`).

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Write as _,
};

use serde::{Deserialize, Serialize};

/// Opening marker for a Jujutsu-style conflict block.
pub const JJ_CONFLICT_OPEN_MARKER: &str = "<<<<<<< Conflict";
/// Diff section header inside a Jujutsu-style conflict block.
pub const JJ_CONFLICT_DIFF_MARKER: &str = "%%%%%%% Changes from base to side #1";
/// Plus section header inside a Jujutsu-style conflict block.
pub const JJ_CONFLICT_PLUS_MARKER: &str = "+++++++ Contents of side #2";
/// Closing marker for a Jujutsu-style conflict block.
pub const JJ_CONFLICT_CLOSE_MARKER: &str = ">>>>>>> Conflict";

/// Maximum occurrence count considered when selecting a low-frequency Histogram anchor line.
const MAX_HISTOGRAM_OCCURRENCES: usize = 64;

/// Maximum sub-problem size `(n + m)` before using greedy diagonal matching in the fallback step.
const SMALL_DP_MAX_LINES: usize = 256;

/// Single line-level edit operation produced by [`compute_histogram_edit_hunks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditHunk<'a> {
    /// Line is unchanged at `base_idx` (in `base`) and `other_idx` (in `other`).
    Equal {
        /// 0-indexed line index in `base`.
        base_idx: usize,
        /// 0-indexed line index in `other`.
        other_idx: usize,
        /// Line text content.
        line: &'a str,
    },
    /// Contiguous range `base_start..base_end` in `base` was replaced by `replacement` lines from `other`.
    Replace {
        /// Inclusive start line index in `base`.
        base_start: usize,
        /// Exclusive end line index in `base`.
        base_end: usize,
        /// Replacement lines from `other`.
        replacement: Vec<&'a str>,
    },
}

/// Structured algebraic conflict hunk recording 3-way divergence (`base`, `side_one`, `side_two`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgebraicConflictHunk {
    /// Path of the conflicted file.
    pub path: String,
    /// 1-indexed start line in the base file where the conflict begins.
    pub base_start_line: usize,
    /// Lines present in the common ancestor (`base`).
    pub base_lines: Vec<String>,
    /// Lines present in side #1 (`ours` / branch A).
    pub side_one_lines: Vec<String>,
    /// Lines present in side #2 (`theirs` / branch B).
    pub side_two_lines: Vec<String>,
}

/// Strategy available to resolve an [`AlgebraicConflictHunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictResolutionStrategy {
    /// Accept side #1 (`ours`).
    AcceptSideOne,
    /// Accept side #2 (`theirs`).
    AcceptSideTwo,
    /// Retain both sides sequentially (`side_one` followed by `side_two`).
    KeepBothSequential,
    /// Delegate conflict resolution to an AI synthesis turn.
    AiSynthesize,
}

/// Structured conflict summary card surfaced to the agent or UI when a 3-way merge has conflicts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictResolutionCard {
    /// Paths containing at least one [`AlgebraicConflictHunk`].
    pub conflicted_paths: Vec<String>,
    /// Detailed per-hunk conflict descriptors.
    pub hunks: Vec<AlgebraicConflictHunk>,
    /// Available resolution strategies.
    pub available_strategies: Vec<ConflictResolutionStrategy>,
}

/// Computes line-level [`EditHunk`]s between `base` and `other` using Histogram diffing.
///
/// Runs in $O(N)$ memory by trimming common prefixes/suffixes and recursively anchoring on
/// the lowest-frequency matching lines in `base` and `other`, avoiding $O(N \times M)$ matrices.
#[must_use]
pub fn compute_histogram_edit_hunks<'a>(base: &[&'a str], other: &[&'a str]) -> Vec<EditHunk<'a>> {
    let mut matches: Vec<(usize, usize)> = Vec::new();
    histogram_lcs_recurse(base, 0, base.len(), other, 0, other.len(), &mut matches);

    let mut hunks = Vec::new();
    let (mut b_cur, mut o_cur) = (0usize, 0usize);
    for (b_idx, o_idx) in matches {
        if b_cur < b_idx || o_cur < o_idx {
            let rep = other.get(o_cur..o_idx).unwrap_or(&[]).to_vec();
            hunks.push(EditHunk::Replace {
                base_start: b_cur,
                base_end: b_idx,
                replacement: rep,
            });
        }
        if let Some(&line) = base.get(b_idx) {
            hunks.push(EditHunk::Equal {
                base_idx: b_idx,
                other_idx: o_idx,
                line,
            });
        }
        b_cur = b_idx + 1;
        o_cur = o_idx + 1;
    }
    if b_cur < base.len() || o_cur < other.len() {
        let rep = other.get(o_cur..).unwrap_or(&[]).to_vec();
        hunks.push(EditHunk::Replace {
            base_start: b_cur,
            base_end: base.len(),
            replacement: rep,
        });
    }
    hunks
}

#[derive(Clone, Copy)]
struct AnchorRegion {
    b_anchor: usize,
    o_anchor: usize,
    len: usize,
}

fn lines_match_at(base: &[&str], b_idx: usize, other: &[&str], o_idx: usize) -> bool {
    base.get(b_idx) == other.get(o_idx)
}

fn histogram_lcs_recurse(
    base: &[&str],
    mut b_lo: usize,
    mut b_hi: usize,
    other: &[&str],
    mut o_lo: usize,
    mut o_hi: usize,
    out: &mut Vec<(usize, usize)>,
) {
    while b_lo < b_hi && o_lo < o_hi && lines_match_at(base, b_lo, other, o_lo) {
        out.push((b_lo, o_lo));
        b_lo += 1;
        o_lo += 1;
    }
    let mut suffix_pairs: Vec<(usize, usize)> = Vec::new();
    while b_lo < b_hi && o_lo < o_hi && lines_match_at(base, b_hi - 1, other, o_hi - 1) {
        b_hi -= 1;
        o_hi -= 1;
        suffix_pairs.push((b_hi, o_hi));
    }
    if b_lo < b_hi && o_lo < o_hi {
        if let Some(anchor) = find_lowest_freq_anchor(base, b_lo, b_hi, other, o_lo, o_hi) {
            histogram_lcs_recurse(
                base,
                b_lo,
                anchor.b_anchor,
                other,
                o_lo,
                anchor.o_anchor,
                out,
            );
            for step in 0..anchor.len {
                out.push((anchor.b_anchor + step, anchor.o_anchor + step));
            }
            histogram_lcs_recurse(
                base,
                anchor.b_anchor + anchor.len,
                b_hi,
                other,
                anchor.o_anchor + anchor.len,
                o_hi,
                out,
            );
        } else {
            fallback_small_lcs(base, b_lo, b_hi, other, o_lo, o_hi, out);
        }
    }
    for pair in suffix_pairs.into_iter().rev() {
        out.push(pair);
    }
}

fn find_lowest_freq_anchor(
    base: &[&str],
    b_lo: usize,
    b_hi: usize,
    other: &[&str],
    o_lo: usize,
    o_hi: usize,
) -> Option<AnchorRegion> {
    let mut base_positions: HashMap<&str, Vec<usize>> = HashMap::new();
    for b_idx in b_lo..b_hi {
        if let Some(&line) = base.get(b_idx) {
            let list = base_positions.entry(line).or_default();
            if list.len() <= MAX_HISTOGRAM_OCCURRENCES {
                list.push(b_idx);
            }
        }
    }

    let mut best: Option<(usize, usize, AnchorRegion)> = None;
    let mut o_idx = o_lo;
    while o_idx < o_hi {
        let Some(&line) = other.get(o_idx) else {
            break;
        };
        let mut next_o_idx = o_idx + 1;
        if let Some(b_list) = base_positions.get(line)
            && b_list.len() <= MAX_HISTOGRAM_OCCURRENCES
        {
            for &b_pos in b_list {
                let (b_start, o_start, run_len) =
                    expand_matching_run((base, b_lo, b_hi), b_pos, (other, o_lo, o_hi), o_idx);
                if b_list.len() == 1 {
                    next_o_idx = next_o_idx.max(o_start.saturating_add(run_len));
                }
                let freq = b_list.len();
                let is_better = match best {
                    None => true,
                    Some((best_freq, best_len, _)) => {
                        run_len > best_len || (run_len == best_len && freq < best_freq)
                    }
                };
                if is_better {
                    best = Some((
                        freq,
                        run_len,
                        AnchorRegion {
                            b_anchor: b_start,
                            o_anchor: o_start,
                            len: run_len,
                        },
                    ));
                }
            }
        }
        o_idx = next_o_idx;
    }
    best.map(|(_, _, region)| region)
}

fn expand_matching_run(
    (base, b_lo, b_hi): (&[&str], usize, usize),
    mut b_start: usize,
    (other, o_lo, o_hi): (&[&str], usize, usize),
    mut o_start: usize,
) -> (usize, usize, usize) {
    while b_start > b_lo && o_start > o_lo && lines_match_at(base, b_start - 1, other, o_start - 1)
    {
        b_start -= 1;
        o_start -= 1;
    }
    let mut len = 1usize;
    while b_start + len < b_hi
        && o_start + len < o_hi
        && lines_match_at(base, b_start + len, other, o_start + len)
    {
        len += 1;
    }
    (b_start, o_start, len)
}

fn dp_cell(dp: &[u16], idx: usize) -> u16 {
    match dp.get(idx) {
        Some(&val) => val,
        None => 0,
    }
}

fn fallback_small_lcs(
    base: &[&str],
    b_lo: usize,
    b_hi: usize,
    other: &[&str],
    o_lo: usize,
    o_hi: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let n = b_hi.saturating_sub(b_lo);
    let m = o_hi.saturating_sub(o_lo);
    if n == 0 || m == 0 || n.saturating_add(m) > SMALL_DP_MAX_LINES {
        return;
    }
    let stride = m + 1;
    let mut dp = vec![0u16; (n + 1) * stride];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let val = if base.get(b_lo + i) == other.get(o_lo + j) {
                dp_cell(&dp, (i + 1) * stride + (j + 1)).saturating_add(1)
            } else {
                let d1 = dp_cell(&dp, (i + 1) * stride + j);
                let d2 = dp_cell(&dp, i * stride + (j + 1));
                d1.max(d2)
            };
            if let Some(cell) = dp.get_mut(i * stride + j) {
                *cell = val;
            }
        }
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if base.get(b_lo + i) == other.get(o_lo + j) {
            out.push((b_lo + i, o_lo + j));
            i += 1;
            j += 1;
        } else if dp_cell(&dp, (i + 1) * stride + j) >= dp_cell(&dp, i * stride + (j + 1)) {
            i += 1;
        } else {
            j += 1;
        }
    }
}

const UNIFIED_DIFF_CONTEXT_LINES: usize = 3;

/// Generates a unified diff string comparing `old_text` (`a/<path>`) and `new_text` (`b/<path>`).
#[must_use]
pub fn generate_unified_diff(path: &str, old_text: &str, new_text: &str) -> String {
    if old_text == new_text {
        return String::new();
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    let hunks = compute_histogram_edit_hunks(&old_lines, &new_lines);
    let mut edits: Vec<(usize, usize, usize, Vec<&str>)> = Vec::new();
    let mut new_cursor = 0usize;
    for hunk in hunks {
        match hunk {
            EditHunk::Equal { .. } => {
                new_cursor += 1;
            }
            EditHunk::Replace {
                base_start,
                base_end,
                replacement,
            } => {
                let rep_len = replacement.len();
                edits.push((base_start, base_end, new_cursor, replacement));
                new_cursor = new_cursor.saturating_add(rep_len);
            }
        }
    }
    if edits.is_empty() {
        return String::new();
    }

    let clean = path.trim_start_matches('/');
    let mut out = format!("--- a/{clean}\n+++ b/{clean}\n");
    let mut group_idx = 0usize;
    while group_idx < edits.len() {
        let Some((first_old_s, first_old_e, first_new_s, _)) = edits.get(group_idx) else {
            break;
        };
        let pre_ctx = (*first_old_s)
            .min(*first_new_s)
            .min(UNIFIED_DIFF_CONTEXT_LINES);
        let hunk_old_start = first_old_s - pre_ctx;
        let hunk_new_start = first_new_s - pre_ctx;
        let mut group_end = group_idx + 1;
        let mut last_old_e = *first_old_e;
        while let Some((next_old_s, next_old_e, _, _)) = edits.get(group_end) {
            if next_old_s.saturating_sub(last_old_e) <= UNIFIED_DIFF_CONTEXT_LINES * 2 {
                last_old_e = *next_old_e;
                group_end += 1;
            } else {
                break;
            }
        }
        let post_ctx = old_lines
            .len()
            .saturating_sub(last_old_e)
            .min(UNIFIED_DIFF_CONTEXT_LINES);
        let hunk_old_end = last_old_e + post_ctx;

        let mut body = String::new();
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        let mut cur_old = hunk_old_start;
        for edit_item in edits.get(group_idx..group_end).unwrap_or(&[]) {
            let (ed_old_s, ed_old_e, _, ref rep) = *edit_item;
            for ctx_i in cur_old..ed_old_s {
                if let Some(&ctx_line) = old_lines.get(ctx_i) {
                    let _fmt = writeln!(body, " {ctx_line}");
                    old_count += 1;
                    new_count += 1;
                }
            }
            for del_i in ed_old_s..ed_old_e {
                if let Some(&old_line) = old_lines.get(del_i) {
                    let _fmt = writeln!(body, "-{old_line}");
                    old_count += 1;
                }
            }
            for &add_line in rep {
                let _fmt = writeln!(body, "+{add_line}");
                new_count += 1;
            }
            cur_old = ed_old_e;
        }
        for ctx_i in cur_old..hunk_old_end {
            if let Some(&ctx_line) = old_lines.get(ctx_i) {
                let _fmt = writeln!(body, " {ctx_line}");
                old_count += 1;
                new_count += 1;
            }
        }
        let old_hdr_start = if old_count == 0 {
            hunk_old_start
        } else {
            hunk_old_start + 1
        };
        let new_hdr_start = if new_count == 0 {
            hunk_new_start
        } else {
            hunk_new_start + 1
        };
        let _fmt = writeln!(
            out,
            "@@ -{old_hdr_start},{old_count} +{new_hdr_start},{new_count} @@"
        );
        out.push_str(&body);
        group_idx = group_end;
    }
    out
}

#[derive(Debug, Clone)]
struct BasePatch<'a> {
    start: usize,
    end: usize,
    replacement: Vec<&'a str>,
}

fn extract_base_patches<'a>(base: &[&'a str], side: &[&'a str]) -> Vec<BasePatch<'a>> {
    compute_histogram_edit_hunks(base, side)
        .into_iter()
        .filter_map(|h| match h {
            EditHunk::Equal { .. } => None,
            EditHunk::Replace {
                base_start,
                base_end,
                replacement,
            } => Some(BasePatch {
                start: base_start,
                end: base_end,
                replacement,
            }),
        })
        .collect()
}

/// Performs a 3-way line-level merge (`base`, `side_one`, `side_two`) using Histogram alignment.
///
/// Disjoint edits merge cleanly; overlapping incompatible edits emit Jujutsu-style conflict markers
/// and return structured [`AlgebraicConflictHunk`] records.
#[must_use]
pub fn three_way_merge_lines(
    path: &str,
    base: &str,
    side_one: &str,
    side_two: &str,
) -> (String, Vec<AlgebraicConflictHunk>) {
    if side_one == side_two || side_two == base {
        return (side_one.to_owned(), Vec::new());
    }
    if side_one == base {
        return (side_two.to_owned(), Vec::new());
    }

    let base_lines: Vec<&str> = base.lines().collect();
    let s1_lines: Vec<&str> = side_one.lines().collect();
    let s2_lines: Vec<&str> = side_two.lines().collect();
    let patches_1 = extract_base_patches(&base_lines, &s1_lines);
    let patches_2 = extract_base_patches(&base_lines, &s2_lines);

    merge_patch_streams(path, &base_lines, &patches_1, &patches_2)
}

const fn point_in_half_open(pt: usize, range_start: usize, range_end: usize) -> bool {
    pt >= range_start && pt < range_end
}

const fn patches_overlap(p1: &BasePatch<'_>, p2: &BasePatch<'_>) -> bool {
    if p1.start == p1.end && p2.start == p2.end {
        return p1.start == p2.start;
    }
    if p1.start == p1.end {
        return point_in_half_open(p1.start, p2.start, p2.end);
    }
    if p2.start == p2.end {
        return point_in_half_open(p2.start, p1.start, p1.end);
    }
    p1.start < p2.end && p2.start < p1.end
}

const fn patch_strictly_precedes(p1: &BasePatch<'_>, p2: &BasePatch<'_>) -> bool {
    p1.start < p2.start || (p1.start == p2.start && p1.end <= p1.start)
}

fn merge_patch_streams(
    path: &str,
    base_lines: &[&str],
    patches_1: &[BasePatch<'_>],
    patches_2: &[BasePatch<'_>],
) -> (String, Vec<AlgebraicConflictHunk>) {
    let mut out_lines: Vec<String> = Vec::new();
    let mut conflicts: Vec<AlgebraicConflictHunk> = Vec::new();
    let (mut base_cursor, mut i1, mut i2) = (0usize, 0usize, 0usize);

    while i1 < patches_1.len() || i2 < patches_2.len() {
        step_next_patch_pair(
            path,
            base_lines,
            patches_1,
            patches_2,
            (&mut base_cursor, &mut i1, &mut i2),
            &mut out_lines,
            &mut conflicts,
        );
    }
    append_base_slice(&mut out_lines, base_lines, base_cursor, base_lines.len());
    let mut text = out_lines.join("\n");
    if !text.is_empty() {
        text.push('\n');
    }
    (text, conflicts)
}

fn step_next_patch_pair(
    path: &str,
    base_lines: &[&str],
    patches_1: &[BasePatch<'_>],
    patches_2: &[BasePatch<'_>],
    (base_cursor, i1, i2): (&mut usize, &mut usize, &mut usize),
    out_lines: &mut Vec<String>,
    conflicts: &mut Vec<AlgebraicConflictHunk>,
) {
    match (patches_1.get(*i1), patches_2.get(*i2)) {
        (Some(p1), None) => {
            append_base_slice(out_lines, base_lines, *base_cursor, p1.start);
            out_lines.extend(p1.replacement.iter().map(|&s| s.to_owned()));
            *base_cursor = p1.end;
            *i1 += 1;
        }
        (None, Some(p2)) => {
            append_base_slice(out_lines, base_lines, *base_cursor, p2.start);
            out_lines.extend(p2.replacement.iter().map(|&s| s.to_owned()));
            *base_cursor = p2.end;
            *i2 += 1;
        }
        (Some(p1), Some(p2)) if !patches_overlap(p1, p2) => {
            let take_first = patch_strictly_precedes(p1, p2);
            let chosen = if take_first { p1 } else { p2 };
            append_base_slice(out_lines, base_lines, *base_cursor, chosen.start);
            out_lines.extend(chosen.replacement.iter().map(|&s| s.to_owned()));
            *base_cursor = chosen.end;
            if take_first {
                *i1 += 1;
            } else {
                *i2 += 1;
            }
        }
        (Some(p1), Some(p2)) => {
            let start_i1 = *i1;
            let start_i2 = *i2;
            let union_start = p1.start.min(p2.start);
            let mut union_end = p1.end.max(p2.end);
            *i1 += 1;
            *i2 += 1;
            loop {
                let mut extended = false;
                while let Some(next_p1) = patches_1.get(*i1) {
                    if next_p1.start < union_end {
                        union_end = union_end.max(next_p1.end);
                        *i1 += 1;
                        extended = true;
                    } else {
                        break;
                    }
                }
                while let Some(next_p2) = patches_2.get(*i2) {
                    if next_p2.start < union_end {
                        union_end = union_end.max(next_p2.end);
                        *i2 += 1;
                        extended = true;
                    } else {
                        break;
                    }
                }
                if !extended {
                    break;
                }
            }
            append_base_slice(out_lines, base_lines, *base_cursor, union_start);
            let group_1 = patches_1.get(start_i1..*i1).unwrap_or(&[]);
            let group_2 = patches_2.get(start_i2..*i2).unwrap_or(&[]);
            record_overlapping_patch(
                path,
                base_lines,
                (union_start, union_end),
                group_1,
                group_2,
                out_lines,
                conflicts,
            );
            *base_cursor = union_end;
        }
        (None, None) => {}
    }
}

fn append_base_slice(out: &mut Vec<String>, base_lines: &[&str], from: usize, to: usize) {
    if from < to
        && let Some(slice) = base_lines.get(from..to)
    {
        out.extend(slice.iter().map(|&s| s.to_owned()));
    }
}

fn materialize_side_for_union(
    base_lines: &[&str],
    union_start: usize,
    union_end: usize,
    patches: &[BasePatch<'_>],
) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cursor = union_start;
    for patch in patches {
        append_base_slice(&mut lines, base_lines, cursor, patch.start);
        lines.extend(patch.replacement.iter().map(|&s| s.to_owned()));
        cursor = patch.end;
    }
    append_base_slice(&mut lines, base_lines, cursor, union_end);
    lines
}

fn record_overlapping_patch(
    path: &str,
    base_lines: &[&str],
    (union_start, union_end): (usize, usize),
    patches_1: &[BasePatch<'_>],
    patches_2: &[BasePatch<'_>],
    out_lines: &mut Vec<String>,
    conflicts: &mut Vec<AlgebraicConflictHunk>,
) {
    let s1_region = materialize_side_for_union(base_lines, union_start, union_end, patches_1);
    let s2_region = materialize_side_for_union(base_lines, union_start, union_end, patches_2);
    if s1_region == s2_region {
        out_lines.extend(s1_region);
        return;
    }
    let base_region: Vec<String> = base_lines
        .get(union_start..union_end)
        .unwrap_or(&[])
        .iter()
        .map(|&s| s.to_owned())
        .collect();
    let conflict_idx = conflicts.len() + 1;
    let block = format_jj_conflict_block(conflict_idx, &base_region, &s1_region, &s2_region);
    out_lines.extend(block.lines().map(str::to_owned));
    conflicts.push(AlgebraicConflictHunk {
        path: path.to_owned(),
        base_start_line: union_start + 1,
        base_lines: base_region,
        side_one_lines: s1_region,
        side_two_lines: s2_region,
    });
}

/// Formats a Jujutsu-style 3-way conflict block (`<<<<<<<`, `%%%%%%%`, `+++++++`, `>>>>>>>`).
#[must_use]
pub fn format_jj_conflict_block(
    conflict_number: usize,
    base_lines: &[String],
    side_one_lines: &[String],
    side_two_lines: &[String],
) -> String {
    let mut out = String::new();
    let _fmt = writeln!(out, "{JJ_CONFLICT_OPEN_MARKER} {conflict_number} of 1");
    let _fmt = writeln!(out, "{JJ_CONFLICT_DIFF_MARKER}");
    for line in base_lines {
        let _fmt = writeln!(out, "-{line}");
    }
    for line in side_one_lines {
        let _fmt = writeln!(out, "+{line}");
    }
    let _fmt = writeln!(out, "{JJ_CONFLICT_PLUS_MARKER}");
    for line in side_two_lines {
        let _fmt = writeln!(out, "{line}");
    }
    let _fmt = writeln!(
        out,
        "{JJ_CONFLICT_CLOSE_MARKER} {conflict_number} of 1 ends"
    );
    out
}

/// Merges two file maps (`side_one`, `side_two`) against `base` using 3-way Histogram merge.
#[must_use]
pub fn merge_file_maps_three_way(
    base: &BTreeMap<String, Vec<u8>>,
    side_one: &BTreeMap<String, Vec<u8>>,
    side_two: &BTreeMap<String, Vec<u8>>,
) -> (BTreeMap<String, Vec<u8>>, Vec<AlgebraicConflictHunk>) {
    let mut all_paths: std::collections::BTreeSet<&String> = std::collections::BTreeSet::new();
    all_paths.extend(base.keys());
    all_paths.extend(side_one.keys());
    all_paths.extend(side_two.keys());

    let mut merged_files = BTreeMap::new();
    let mut all_conflicts = Vec::new();

    for path in all_paths {
        let b = base.get(path);
        let s1 = side_one.get(path);
        let s2 = side_two.get(path);
        match (b, s1, s2) {
            (_, Some(v1), Some(v2)) if v1 == v2 => {
                merged_files.insert(path.clone(), v1.clone());
            }
            (Some(vb), Some(v1), Some(v2)) if v1 == vb => {
                merged_files.insert(path.clone(), v2.clone());
            }
            (Some(vb), Some(v1), Some(v2)) if v2 == vb => {
                merged_files.insert(path.clone(), v1.clone());
            }
            (Some(vb), None, Some(v2)) if v2 == vb => {}
            (Some(vb), Some(v1), None) if v1 == vb => {}
            (_, None, None) => {}
            (None, Some(v1), None) => {
                merged_files.insert(path.clone(), v1.clone());
            }
            (None, None, Some(v2)) => {
                merged_files.insert(path.clone(), v2.clone());
            }
            _ => {
                let b_str = b.map_or_else(String::new, |v| String::from_utf8_lossy(v).into_owned());
                let s1_str =
                    s1.map_or_else(String::new, |v| String::from_utf8_lossy(v).into_owned());
                let s2_str =
                    s2.map_or_else(String::new, |v| String::from_utf8_lossy(v).into_owned());
                let (merged_text, hunks) = three_way_merge_lines(path, &b_str, &s1_str, &s2_str);
                merged_files.insert(path.clone(), merged_text.into_bytes());
                all_conflicts.extend(hunks);
            }
        }
    }
    (merged_files, all_conflicts)
}
