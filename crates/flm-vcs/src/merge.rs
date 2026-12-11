//! Parallel subagent swarm merging and first-class algebraic conflict resolution
//! (`merge_commit_trees`, `AlgebraicConflictHunk`, `ConflictResolutionCard`, `L64.8`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::engine::{MerkleTreeSnapshot, VcsError, compute_tree_digest};

/// Jujutsu (`jj`) conflict opening marker prefix.
pub const JJ_CONFLICT_OPEN_MARKER: &str = "<<<<<<< Conflict";
/// Jujutsu (`jj`) base-to-side diff section marker prefix.
pub const JJ_CONFLICT_DIFF_MARKER: &str = "%%%%%%% Changes from base to side #1";
/// Jujutsu (`jj`) second-side content section marker prefix.
pub const JJ_CONFLICT_PLUS_MARKER: &str = "+++++++ Contents of side #2";
/// Jujutsu (`jj`) conflict closing marker prefix.
pub const JJ_CONFLICT_CLOSE_MARKER: &str = ">>>>>>> Conflict";

/// Resolution strategy options presented on [`ConflictResolutionCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConflictResolutionStrategy {
    /// Dispatch an autonomous conflict-resolver subagent turn with the algebraic conflict markers.
    AutoResolveSubagent,
    /// Accept changes from subagent branch #1 (`side_1`).
    AcceptSideOne,
    /// Accept changes from subagent branch #2 (`side_2`).
    AcceptSideTwo,
    /// Open interactive manual merge editor in ferrisLM Studio Workbench.
    InteractiveManualEdit,
}

/// A single overlapping line/hunk conflict materialized during `merge_commit_trees`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlgebraicConflictHunk {
    /// Canonical workspace path containing the conflict.
    pub path: String,
    /// One-based line number in the base file where the conflict occurred.
    pub line_number: usize,
    /// Original line(s) in the parent commit (`C_0`).
    pub base_lines: Vec<String>,
    /// Conflicting line(s) from subagent branch #1 (`C_1`).
    pub side_one_lines: Vec<String>,
    /// Conflicting line(s) from subagent branch #2 (`C_2`).
    pub side_two_lines: Vec<String>,
    /// Materialized `jj`-format (`<<<<<<<` / `%%%%%%%` / `+++++++` / `>>>>>>>`) conflict block.
    pub formatted_jj_marker: String,
}

/// Interactive UI and orchestrator descriptor rendered when `MergedTreeOutcome::has_conflict` is `true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictResolutionCard {
    /// List of workspace file paths containing algebraic conflicts.
    pub conflicted_paths: Vec<String>,
    /// Detailed conflict hunks across all conflicted files.
    pub conflict_hunks: Vec<AlgebraicConflictHunk>,
    /// Available resolution actions in the Studio Workbench or orchestrator loop.
    pub available_strategies: Vec<ConflictResolutionStrategy>,
}

/// Result of merging $N$ subagent commit trees over a common parent tree via [`merge_commit_trees`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergedTreeOutcome {
    /// Resulting merged `MerkleTreeSnapshot` (with conflict markers materialized if `has_conflict` is true).
    pub tree: MerkleTreeSnapshot,
    /// Structured conflict hunks detected during the N-way merge.
    pub conflicts: Vec<AlgebraicConflictHunk>,
    /// Populated when `conflicts` is non-empty.
    pub conflict_card: Option<ConflictResolutionCard>,
}

impl MergedTreeOutcome {
    /// Returns `true` if the merged commit tree contains any unresolved algebraic conflicts (`C_merged.tree.has_conflict`).
    #[must_use]
    pub const fn has_conflict(&self) -> bool {
        !self.conflicts.is_empty()
    }
}

/// Performs an algebraic $N$-way tree and line-hunk merge of `side_trees` over `base_tree` (`C_0`).
///
/// - Disjoint file edits and non-overlapping line edits within the same file merge cleanly.
/// - Overlapping conflicting line edits materialize first-class `jj` algebraic conflict markers
///   and populate [`ConflictResolutionCard`].
///
/// # Errors
///
/// Returns [`VcsError::InvalidOperation`] if `side_trees` is empty.
pub fn merge_commit_trees(
    base_tree: &MerkleTreeSnapshot,
    side_trees: &[MerkleTreeSnapshot],
) -> Result<MergedTreeOutcome, VcsError> {
    let Some(first_side) = side_trees.first() else {
        return Err(VcsError::InvalidOperation {
            detail: "merge_commit_trees requires at least one side tree".to_owned(),
        });
    };

    if side_trees.len() == 1 {
        return Ok(MergedTreeOutcome {
            tree: first_side.clone(),
            conflicts: Vec::new(),
            conflict_card: None,
        });
    }

    let mut current_merged = first_side.clone();
    let mut all_conflicts = Vec::new();

    for next_side in side_trees.iter().skip(1) {
        let (merged_files, mut step_conflicts) =
            three_way_merge_file_maps(&base_tree.files, &current_merged.files, &next_side.files);
        let tree_digest = compute_tree_digest(&merged_files);
        current_merged = MerkleTreeSnapshot {
            tree_digest,
            files: merged_files,
        };
        all_conflicts.append(&mut step_conflicts);
    }

    let conflict_card = if all_conflicts.is_empty() {
        None
    } else {
        let mut conflicted_paths = Vec::new();
        for c in &all_conflicts {
            if !conflicted_paths.contains(&c.path) {
                conflicted_paths.push(c.path.clone());
            }
        }
        Some(ConflictResolutionCard {
            conflicted_paths,
            conflict_hunks: all_conflicts.clone(),
            available_strategies: vec![
                ConflictResolutionStrategy::AutoResolveSubagent,
                ConflictResolutionStrategy::AcceptSideOne,
                ConflictResolutionStrategy::AcceptSideTwo,
                ConflictResolutionStrategy::InteractiveManualEdit,
            ],
        })
    };

    Ok(MergedTreeOutcome {
        tree: current_merged,
        conflicts: all_conflicts,
        conflict_card,
    })
}

pub(crate) fn three_way_merge_file_maps(
    base: &BTreeMap<String, crate::working_copy::SharedFileBytes>,
    first_side: &BTreeMap<String, crate::working_copy::SharedFileBytes>,
    second_side: &BTreeMap<String, crate::working_copy::SharedFileBytes>,
) -> (
    BTreeMap<String, crate::working_copy::SharedFileBytes>,
    Vec<AlgebraicConflictHunk>,
) {
    let mut all_paths = BTreeSet::new();
    for k in base
        .keys()
        .chain(first_side.keys())
        .chain(second_side.keys())
    {
        all_paths.insert(k.clone());
    }

    let mut merged_files = BTreeMap::new();
    let mut conflicts = Vec::new();

    for path in all_paths {
        let base_val = base.get(&path);
        let first_val = first_side.get(&path);
        let second_val = second_side.get(&path);

        if first_val == second_val {
            if let Some(bytes) = first_val {
                merged_files.insert(path, std::sync::Arc::clone(bytes));
            }
            continue;
        }
        if first_val == base_val {
            if let Some(bytes) = second_val {
                merged_files.insert(path, std::sync::Arc::clone(bytes));
            }
            continue;
        }
        if second_val == base_val {
            if let Some(bytes) = first_val {
                merged_files.insert(path, std::sync::Arc::clone(bytes));
            }
            continue;
        }

        let base_bytes = base_val.map_or(&[][..], AsRef::as_ref);
        let a_bytes = first_val.map_or(&[][..], AsRef::as_ref);
        let b_bytes = second_val.map_or(&[][..], AsRef::as_ref);

        let (Ok(base_text), Ok(first_text), Ok(second_text)) = (
            std::str::from_utf8(base_bytes),
            std::str::from_utf8(a_bytes),
            std::str::from_utf8(b_bytes),
        ) else {
            let base_desc = format!("<binary: {} bytes>", base_bytes.len());
            let side_one_desc = format!("<binary: {} bytes>", a_bytes.len());
            let side_two_desc = format!("<binary: {} bytes>", b_bytes.len());
            let marker = format!(
                "{JJ_CONFLICT_OPEN_MARKER} 1\n{JJ_CONFLICT_DIFF_MARKER}\n-{base_desc}\n+{side_one_desc}\n{JJ_CONFLICT_PLUS_MARKER}\n{side_two_desc}\n{JJ_CONFLICT_CLOSE_MARKER} 1 ends"
            );
            conflicts.push(AlgebraicConflictHunk {
                path: path.clone(),
                line_number: 1,
                base_lines: vec![base_desc],
                side_one_lines: vec![side_one_desc],
                side_two_lines: vec![side_two_desc],
                formatted_jj_marker: marker,
            });
            if let Some(bytes) = first_val.or(second_val) {
                merged_files.insert(path, std::sync::Arc::clone(bytes));
            }
            continue;
        };

        let (merged_text, mut file_conflicts) =
            three_way_merge_lines(&path, base_text, first_text, second_text);
        merged_files.insert(path, std::sync::Arc::from(merged_text.into_bytes()));
        conflicts.append(&mut file_conflicts);
    }

    (merged_files, conflicts)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiffEditHunk<'a> {
    base_start: usize,
    base_end: usize,
    replacement: Vec<&'a str>,
}

fn slice_range<T>(slice: &[T], start: usize, end: usize) -> &[T] {
    match slice.get(start..end) {
        Some(sub) => sub,
        None => &[],
    }
}

fn compute_lcs_edit_hunks<'a>(base: &[&'a str], side: &[&'a str]) -> Vec<DiffEditHunk<'a>> {
    agent_vcs_core::compute_histogram_edit_hunks(base, side)
        .into_iter()
        .filter_map(|hunk| match hunk {
            agent_vcs_core::EditHunk::Equal { .. } => None,
            agent_vcs_core::EditHunk::Replace {
                base_start,
                base_end,
                replacement,
            } => Some(DiffEditHunk {
                base_start,
                base_end,
                replacement,
            }),
        })
        .collect()
}

fn reconstruct_side_span<'a>(
    base_lines: &[&'a str],
    span_start: usize,
    span_end: usize,
    hunks: &[DiffEditHunk<'a>],
) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut cursor = span_start;
    for h in hunks {
        if h.base_start > cursor {
            out.extend_from_slice(slice_range(base_lines, cursor, h.base_start));
        }
        out.extend_from_slice(&h.replacement);
        cursor = h.base_end;
    }
    if cursor < span_end {
        out.extend_from_slice(slice_range(base_lines, cursor, span_end));
    }
    out
}

const fn hunk_clean_before_other(
    primary: Option<&DiffEditHunk<'_>>,
    other: Option<&DiffEditHunk<'_>>,
    b_pos: usize,
) -> bool {
    match (primary, other) {
        (Some(_), None) => true,
        (Some(p), Some(o)) => {
            p.base_start == b_pos
                && ((p.base_end == b_pos && o.base_start > b_pos)
                    || (p.base_end > b_pos && o.base_start >= p.base_end))
        }
        _ => false,
    }
}

fn coalesce_overlapping_hunks(
    hunks_1: &[DiffEditHunk<'_>],
    hunks_2: &[DiffEditHunk<'_>],
    span_start: usize,
    i1: &mut usize,
    i2: &mut usize,
) -> usize {
    let mut span_end = span_start;
    if let Some(h1) = hunks_1.get(*i1)
        && h1.base_start == span_start
    {
        span_end = span_end.max(h1.base_end);
        *i1 += 1;
    }
    if let Some(h2) = hunks_2.get(*i2)
        && h2.base_start == span_start
    {
        span_end = span_end.max(h2.base_end);
        *i2 += 1;
    }
    loop {
        let mut extended = false;
        while let Some(h1) = hunks_1.get(*i1) {
            if h1.base_start < span_end {
                span_end = span_end.max(h1.base_end);
                *i1 += 1;
                extended = true;
            } else {
                break;
            }
        }
        while let Some(h2) = hunks_2.get(*i2) {
            if h2.base_start < span_end {
                span_end = span_end.max(h2.base_end);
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
    span_end
}

fn build_conflict_hunk_and_marker(
    path: &str,
    conflict_counter: usize,
    span_start: usize,
    base_lines: &[&str],
    span_end: usize,
    side_one_slice: &[&str],
    side_two_slice: &[&str],
) -> (String, AlgebraicConflictHunk) {
    let base_slice: Vec<String> = slice_range(base_lines, span_start, span_end)
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let side_one_owned: Vec<String> = side_one_slice.iter().map(|s| (*s).to_owned()).collect();
    let side_two_owned: Vec<String> = side_two_slice.iter().map(|s| (*s).to_owned()).collect();
    let mut marker_lines = vec![
        format!("{JJ_CONFLICT_OPEN_MARKER} {conflict_counter}"),
        JJ_CONFLICT_DIFF_MARKER.to_owned(),
    ];
    for line in &base_slice {
        marker_lines.push(format!("-{line}"));
    }
    for line in &side_one_owned {
        marker_lines.push(format!("+{line}"));
    }
    marker_lines.push(JJ_CONFLICT_PLUS_MARKER.to_owned());
    for line in &side_two_owned {
        marker_lines.push(line.clone());
    }
    marker_lines.push(format!(
        "{JJ_CONFLICT_CLOSE_MARKER} {conflict_counter} ends"
    ));
    let marker = marker_lines.join("\n");
    let hunk = AlgebraicConflictHunk {
        path: path.to_owned(),
        line_number: span_start + 1,
        base_lines: if base_slice.is_empty() {
            vec![String::new()]
        } else {
            base_slice
        },
        side_one_lines: if side_one_owned.is_empty() {
            vec![String::new()]
        } else {
            side_one_owned
        },
        side_two_lines: if side_two_owned.is_empty() {
            vec![String::new()]
        } else {
            side_two_owned
        },
        formatted_jj_marker: marker.clone(),
    };
    (marker, hunk)
}

fn try_apply_clean_hunk(
    primary: Option<&DiffEditHunk<'_>>,
    other: Option<&DiffEditHunk<'_>>,
    b_pos: &mut usize,
    idx: &mut usize,
    merged_lines: &mut Vec<String>,
) -> bool {
    if !hunk_clean_before_other(primary, other, *b_pos) {
        return false;
    }
    if let Some(h) = primary {
        for &line in &h.replacement {
            merged_lines.push(line.to_owned());
        }
        *b_pos = h.base_end;
        *idx += 1;
    }
    true
}

/// Performs a 3-way diff3 / LCS hunk alignment merge of `first_text` and `second_text` against `base_text`.
#[must_use]
pub fn three_way_merge_lines(
    path: &str,
    base_text: &str,
    first_text: &str,
    second_text: &str,
) -> (String, Vec<AlgebraicConflictHunk>) {
    let base_lines: Vec<&str> = base_text.lines().collect();
    let first_lines: Vec<&str> = first_text.lines().collect();
    let second_lines: Vec<&str> = second_text.lines().collect();

    let hunks_1 = compute_lcs_edit_hunks(&base_lines, &first_lines);
    let hunks_2 = compute_lcs_edit_hunks(&base_lines, &second_lines);

    let mut merged_lines: Vec<String> = Vec::new();
    let mut conflicts = Vec::new();
    let mut conflict_counter = 0usize;

    let mut b_pos = 0usize;
    let mut i1 = 0usize;
    let mut i2 = 0usize;

    while i1 < hunks_1.len() || i2 < hunks_2.len() {
        let next_start = match (hunks_1.get(i1), hunks_2.get(i2)) {
            (Some(h1), Some(h2)) => h1.base_start.min(h2.base_start),
            (Some(h1), None) => h1.base_start,
            (None, Some(h2)) => h2.base_start,
            (None, None) => break,
        };

        if next_start > b_pos {
            for &line in slice_range(&base_lines, b_pos, next_start) {
                merged_lines.push(line.to_owned());
            }
            b_pos = next_start;
        }

        let h1_opt = hunks_1.get(i1);
        let h2_opt = hunks_2.get(i2);

        if try_apply_clean_hunk(h1_opt, h2_opt, &mut b_pos, &mut i1, &mut merged_lines)
            || try_apply_clean_hunk(h2_opt, h1_opt, &mut b_pos, &mut i2, &mut merged_lines)
        {
            continue;
        }

        let span_start = b_pos;
        let start_i1 = i1;
        let start_i2 = i2;
        let span_end = coalesce_overlapping_hunks(&hunks_1, &hunks_2, span_start, &mut i1, &mut i2);

        let side_one_slice = reconstruct_side_span(
            &base_lines,
            span_start,
            span_end,
            slice_range(&hunks_1, start_i1, i1),
        );
        let side_two_slice = reconstruct_side_span(
            &base_lines,
            span_start,
            span_end,
            slice_range(&hunks_2, start_i2, i2),
        );

        if side_one_slice == side_two_slice {
            for line in side_one_slice {
                merged_lines.push(line.to_owned());
            }
        } else {
            conflict_counter += 1;
            let (marker, conflict_hunk) = build_conflict_hunk_and_marker(
                path,
                conflict_counter,
                span_start,
                &base_lines,
                span_end,
                &side_one_slice,
                &side_two_slice,
            );
            merged_lines.push(marker);
            conflicts.push(conflict_hunk);
        }
        b_pos = span_end;
    }

    if b_pos < base_lines.len() {
        for &line in slice_range(&base_lines, b_pos, base_lines.len()) {
            merged_lines.push(line.to_owned());
        }
    }

    let mut out = merged_lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    (out, conflicts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiline_conflict_markers_prefix_every_line_and_binary_merge_preserves_bytes() {
        let base = "line1\nline2\n";
        let side1 = "s1_a\ns1_b\n";
        let side2 = "s2_a\ns2_b\n";
        let (merged, conflicts) = three_way_merge_lines("src/lib.rs", base, side1, side2);
        assert_eq!(conflicts.len(), 1);
        assert!(merged.contains("-line1\n-line2\n+s1_a\n+s1_b\n"));

        let mut base_map: BTreeMap<String, crate::SharedFileBytes> = BTreeMap::new();
        let mut s1_map: BTreeMap<String, crate::SharedFileBytes> = BTreeMap::new();
        let mut s2_map: BTreeMap<String, crate::SharedFileBytes> = BTreeMap::new();
        base_map.insert(
            "bin.dat".to_owned(),
            std::sync::Arc::from(&[0xFFu8, 0x00, 0xFE][..]),
        );
        s1_map.insert(
            "bin.dat".to_owned(),
            std::sync::Arc::from(&[0xFFu8, 0x01, 0xFE][..]),
        );
        s2_map.insert(
            "bin.dat".to_owned(),
            std::sync::Arc::from(&[0xFFu8, 0x02, 0xFE][..]),
        );
        let (merged_map, bin_conflicts) = three_way_merge_file_maps(&base_map, &s1_map, &s2_map);
        assert_eq!(bin_conflicts.len(), 1);
        assert_eq!(
            merged_map.get("bin.dat").map(AsRef::as_ref),
            Some(&[0xFFu8, 0x01, 0xFE][..]),
            "Binary merge must not corrupt non-UTF-8 bytes via from_utf8_lossy"
        );
    }
}
