//! Submodule `patch_tail` extracted from `patch.rs` (`L113.B`).

pub(super) use super::*;

pub(super) fn build_compact_modify_diff_and_ranges(
    raw_path: &str,
    old_content: &str,
    new_content: &str,
    hunks: &[parser::ParsedHunk],
    max_file_drift: usize,
) -> (String, Vec<AppliedHunkRange>, usize, usize, isize) {
    if old_content == new_content {
        return (
            format!("--- a/{raw_path}\n+++ b/{raw_path}\n"),
            Vec::new(),
            0,
            0,
            0,
        );
    }
    let old_lines: Vec<&str> = old_content
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let mut out = format!("--- a/{raw_path}\n+++ b/{raw_path}\n");
    let mut ranges = Vec::with_capacity(hunks.len());
    let (mut total_added, mut total_removed, mut search_from) = (0usize, 0usize, 0usize);
    let (mut cumulative_delta, mut net_drift_delta) = (0isize, 0isize);

    for hunk in hunks {
        let pre_image: Vec<&str> = hunk
            .lines
            .iter()
            .filter_map(|hl| match hl {
                parser::HunkLine::Context(s) | parser::HunkLine::Remove(s) => Some(s.as_str()),
                parser::HunkLine::Add(_) => None,
            })
            .collect();
        let hunk_added = hunk
            .lines
            .iter()
            .filter(|hl| matches!(hl, parser::HunkLine::Add(_)))
            .count();
        let hunk_removed = hunk
            .lines
            .iter()
            .filter(|hl| matches!(hl, parser::HunkLine::Remove(_)))
            .count();
        let pre_count = pre_image.len();
        let post_count = pre_count
            .saturating_sub(hunk_removed)
            .saturating_add(hunk_added);
        total_added = total_added.saturating_add(hunk_added);
        total_removed = total_removed.saturating_add(hunk_removed);

        let matched_zero_idx = find_pre_image_index(&old_lines, &pre_image, search_from)
            .unwrap_or_else(|| hunk.old_start.unwrap_or(1).saturating_sub(1));
        let pre_start_line = matched_zero_idx.saturating_add(1);
        let post_start_line = pre_start_line
            .cast_signed()
            .saturating_add(cumulative_delta)
            .max(1)
            .cast_unsigned();
        let signed_drift = pre_start_line
            .cast_signed()
            .saturating_sub(hunk.old_start.unwrap_or(pre_start_line).cast_signed());
        if signed_drift.unsigned_abs() >= net_drift_delta.unsigned_abs() {
            net_drift_delta = signed_drift;
        }
        ranges.push(AppliedHunkRange {
            pre_start_line,
            pre_line_count: pre_count,
            post_start_line,
            post_line_count: post_count,
            line_drift: signed_drift,
        });
        if std::fmt::Write::write_fmt(
            &mut out,
            format_args!("@@ -{pre_start_line},{pre_count} +{post_start_line},{post_count} @@\n"),
        )
        .is_err()
        {
            tracing::debug!("infallible String::write_fmt returned Err");
        }
        for hl in &hunk.lines {
            let (prefix, text) = match hl {
                parser::HunkLine::Context(s) => (' ', s.as_str()),
                parser::HunkLine::Remove(s) => ('-', s.as_str()),
                parser::HunkLine::Add(s) => ('+', s.as_str()),
            };
            out.push(prefix);
            out.push_str(text);
            out.push('\n');
        }
        search_from = matched_zero_idx.saturating_add(pre_count);
        cumulative_delta = cumulative_delta
            .saturating_add(post_count.cast_signed())
            .saturating_sub(pre_count.cast_signed());
    }
    if net_drift_delta == 0 && max_file_drift > 0 {
        net_drift_delta = max_file_drift.cast_signed();
    }
    (
        truncate_diff_to_byte_budget(&out, MAX_COMPACT_PATCH_DIFF_BYTES),
        ranges,
        total_added,
        total_removed,
        net_drift_delta,
    )
}

pub(super) fn find_pre_image_index(old: &[&str], pre: &[&str], from: usize) -> Option<usize> {
    if pre.is_empty() {
        return Some(from.min(old.len()));
    }
    let max_start = old.len().checked_sub(pre.len())?;
    for trim_ws in [false, true] {
        if let Some(idx) = (from..=max_start).find(|&cand| {
            pre.iter().enumerate().all(|(off, exp)| {
                old.get(cand + off).is_some_and(|act| {
                    if trim_ws {
                        act.trim() == exp.trim()
                    } else {
                        *act == *exp
                    }
                })
            })
        }) {
            return Some(idx);
        }
    }
    None
}

pub(super) fn truncate_diff_to_byte_budget(diff: &str, max_bytes: usize) -> String {
    if diff.len() <= max_bytes {
        return diff.to_owned();
    }
    let mut kept = String::with_capacity(max_bytes.saturating_add(64));
    for line in diff.lines() {
        if kept.len() + line.len() + 1 > max_bytes {
            break;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    kept.push_str("… diff elided to keep EditReceipt <= 4 KiB");
    kept
}

impl Tool for ApplyPatchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            ApplyPatchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid apply_patch arguments: {err}"),
            })?;

        if parsed_args.patch.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "patch cannot be empty".to_owned(),
            });
        }

        let ops =
            parse_unified_patch(&parsed_args.patch, parsed_args.path.as_deref(), self.name())?;

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);

        let mut state = PatchBatchState {
            backups: Vec::with_capacity(ops.len()),
            summaries: Vec::with_capacity(ops.len()),
            combined_diffs: Vec::with_capacity(ops.len()),
            total_hunks_applied: 0,
            overall_max_drift: 0,
            total_added: 0,
            total_removed: 0,
            total_bytes_written: 0,
            primary_file_info: None,
            first_diff_snapshot: None,
        };

        for (op_idx, op) in ops.iter().enumerate() {
            match op {
                PatchOp::Add { path, content } => {
                    self.apply_add_op(path, content, &mut state)?;
                }
                PatchOp::Delete { path } => {
                    self.apply_delete_op(
                        path,
                        op_idx,
                        parsed_args.expected_sha256.as_deref(),
                        &mut state,
                    )?;
                }
                PatchOp::Move { from, to } => {
                    self.apply_move_op(
                        from,
                        to,
                        op_idx,
                        parsed_args.expected_sha256.as_deref(),
                        &mut state,
                    )?;
                }
                PatchOp::Modify(fp) => {
                    self.apply_modify_op(
                        fp,
                        op_idx,
                        parsed_args.expected_sha256.as_deref(),
                        &mut state,
                    )?;
                }
            }
        }

        // No-op rejection: A patch that leaves everything byte-identical fails loudly.
        let has_moves = ops.iter().any(|op| matches!(op, PatchOp::Move { .. }));
        if state.total_added == 0 && state.total_removed == 0 && !has_moves {
            self.rollback_changes(&state.backups);
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: "patch produced no change: all targets are byte-identical (no-op patch rejected)".to_owned(),
            });
        }

        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let full_diff = state.combined_diffs.join("\n");
        let (primary_path, primary_sha, primary_seq, primary_badge) =
            state.primary_file_info.unwrap_or_else(|| {
                (
                    match &parsed_args.path {
                        Some(p) => p.clone(),
                        None => String::new(),
                    },
                    String::new(),
                    0,
                    self.sandbox
                        .effective_actor(self.name().as_str())
                        .display_badge(),
                )
            });

        let (line_bounded_diff, obs_key) =
            super::super::bound_unified_diff(&full_diff, &self.sandbox, &primary_path);
        let bounded_diff =
            truncate_diff_to_byte_budget(&line_bounded_diff, MAX_COMPACT_PATCH_DIFF_BYTES);
        let observation_key = obs_key.or_else(|| {
            state
                .summaries
                .first()
                .and_then(|s| s.checkpoint_key.clone())
        });

        let visualization = state
            .first_diff_snapshot
            .map(|(path, before, after, _, ev)| {
                ToolVisualizationPayload::FileDiff(
                    FileDiffPayload::from_snapshots(path, before, after, bounded_diff.clone())
                        .with_provenance(&ev),
                )
            });

        let result = super::super::EditReceipt {
            path: primary_path,
            bytes_written: state.total_bytes_written,
            status: "applied".to_owned(),
            unified_diff: bounded_diff,
            lines_added: state.total_added,
            lines_removed: state.total_removed,
            sha256: primary_sha,
            ledger_seq: primary_seq,
            actor_badge: primary_badge,
            observation_key,
            append: false,
            files_modified: state.summaries.len(),
            hunks_applied: state.total_hunks_applied,
            max_line_drift: state.overall_max_drift,
            files: state.summaries,
            visualization,
            revert_handle,
        };

        serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing apply_patch result: {err}"),
        })
    }
}
