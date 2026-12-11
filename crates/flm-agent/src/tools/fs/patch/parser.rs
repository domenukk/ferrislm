//! Unified diff, `OpenAI` V4A patch, and `SEARCH`/`REPLACE` block parsing for `apply_patch` (`L91.A.3`, `L98.A.3`, `L165.D.2`).

#![forbid(unsafe_code)]

use crate::{tool::ToolError, types::ToolName};

const DEV_NULL_PATH: &str = "/dev/null";
const DIFF_PREFIX_A: &str = "a/";
const DIFF_PREFIX_B: &str = "b/";
const HUNK_HEADER_PREFIX: &str = "@@";
const HUNK_HEADER_SPACE_PREFIX: &str = "@@ ";
const VERB_BEGIN_PATCH: &str = "*** Begin Patch";
const VERB_END_PATCH: &str = "*** End Patch";
const VERB_END_OF_FILE: &str = "*** End of File";
const VERB_ADD_FILE: &str = "*** Add File:";
const VERB_DELETE_FILE: &str = "*** Delete File:";
const VERB_UPDATE_FILE: &str = "*** Update File:";
const VERB_MODIFY_FILE: &str = "*** Modify File:";
const VERB_MOVE_FILE: &str = "*** Move File:";
const VERB_RENAME_FILE: &str = "*** Rename File:";
const VERB_MOVE_TO: &str = "*** Move to:";
const MOVE_ARROW_SEPARATOR: &str = "->";
const HEADER_OLD_FILE_PREFIX: &str = "--- ";
const HEADER_NEW_FILE_PREFIX: &str = "+++ ";
const HEADER_DIFF_GIT_PREFIX: &str = "diff --git ";
const HEADER_INDEX_PREFIX: &str = "index ";
const HEADER_NEW_FILE_MODE_PREFIX: &str = "new file mode ";
const HEADER_DELETED_FILE_MODE_PREFIX: &str = "deleted file mode ";
const SEARCH_MARKER_PREFIX: &str = "<<<<<<<";
const DIVIDER_MARKER_PREFIX: &str = "=======";
const REPLACE_MARKER_PREFIX: &str = ">>>>>>>";
const ZERO_OLD_START_STR: &str = "0";
const NEWLINE_STR: &str = "\n";
const ERR_MISSING_TARGET_PATH: &str = "patch hunk is missing a target file path";
const ERR_MALFORMED_MOVE_PREFIX: &str = "malformed move/rename verb '";
const ERR_MALFORMED_MOVE_SUFFIX: &str = "': expected '*** Move File: <from> -> <to>'";
const ERR_UNEXPECTED_HUNK_LINE_PREFIX: &str = "unexpected line inside unified diff hunk: '";
const ERR_UNEXPECTED_HUNK_LINE_SUFFIX: &str = "'";
const ERR_UNCLOSED_SEARCH_REPLACE: &str =
    "unclosed <<<<<<< SEARCH / >>>>>>> REPLACE block in patch";
const ERR_EMPTY_PATCH_OPS: &str =
    "patch contains no valid unified diff hunks, V4A updates, or SEARCH/REPLACE blocks";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HunkLine {
    Context(String),
    Remove(String),
    Add(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HunkNoNewlineMarker {
    Neither,
    OldOnly,
    NewOnly,
    Both,
}

impl HunkNoNewlineMarker {
    pub(crate) const fn record_old(self) -> Self {
        match self {
            Self::Neither | Self::OldOnly => Self::OldOnly,
            Self::NewOnly | Self::Both => Self::Both,
        }
    }

    pub(crate) const fn record_new(self) -> Self {
        match self {
            Self::Neither | Self::NewOnly => Self::NewOnly,
            Self::OldOnly | Self::Both => Self::Both,
        }
    }

    pub(crate) const fn has_any(self) -> bool {
        !matches!(self, Self::Neither)
    }

    pub(crate) const fn omits_new_newline(self) -> bool {
        matches!(self, Self::NewOnly | Self::Both)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedHunk {
    pub(crate) old_start: Option<usize>,
    pub(crate) old_count: Option<usize>,
    pub(crate) lines: Vec<HunkLine>,
    pub(crate) no_newline_marker: HunkNoNewlineMarker,
}

impl ParsedHunk {
    pub(crate) const fn new(old_start: Option<usize>, old_count: Option<usize>) -> Self {
        Self {
            old_start,
            old_count,
            lines: Vec::new(),
            no_newline_marker: HunkNoNewlineMarker::Neither,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FilePatch {
    pub(crate) path: String,
    pub(crate) hunks: Vec<ParsedHunk>,
}

#[derive(Debug, Clone)]
pub(crate) enum PatchOp {
    Add { path: String, content: String },
    Delete { path: String },
    Move { from: String, to: String },
    Modify(FilePatch),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchReplacePhase {
    Inactive,
    InSearch,
    InReplace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrailingNewlinePolicy {
    AppendNewline,
    OmitTrailingNewline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V4aUpdateMode {
    Inactive,
    Active,
}

pub(crate) fn clean_diff_header_path(raw_header: &str) -> Option<String> {
    let before_tab = raw_header.split('\t').next().unwrap_or(raw_header).trim();
    if before_tab.is_empty() || before_tab == DEV_NULL_PATH {
        return None;
    }
    let stripped = before_tab
        .strip_prefix(DIFF_PREFIX_B)
        .or_else(|| before_tab.strip_prefix(DIFF_PREFIX_A))
        .unwrap_or(before_tab);
    if stripped.is_empty() || stripped == DEV_NULL_PATH {
        None
    } else {
        Some(stripped.to_owned())
    }
}

/// Extracts all unique target and source file paths referenced by V4A verbs or unified diff headers
/// in `patch_text`, matching [`UnifiedPatchParser`] header semantics (`SEC-08`, `SEC-09`).
#[must_use]
pub(crate) fn extract_patch_target_paths(patch_text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let push_unique = |vec: &mut Vec<String>, raw: &str| {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && trimmed != DEV_NULL_PATH
            && !vec.iter().any(|existing| existing == trimmed)
        {
            vec.push(trimmed.to_owned());
        }
    };
    let mut sr_phase = SearchReplacePhase::Inactive;
    for raw_line in patch_text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        match sr_phase {
            SearchReplacePhase::InSearch => {
                if is_search_divider_line(line) {
                    sr_phase = SearchReplacePhase::InReplace;
                }
                continue;
            }
            SearchReplacePhase::InReplace => {
                if line.starts_with(REPLACE_MARKER_PREFIX) {
                    sr_phase = SearchReplacePhase::Inactive;
                }
                continue;
            }
            SearchReplacePhase::Inactive => {}
        }
        if line.starts_with(SEARCH_MARKER_PREFIX) {
            sr_phase = SearchReplacePhase::InSearch;
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(VERB_ADD_FILE)
            .or_else(|| line.strip_prefix(VERB_DELETE_FILE))
            .or_else(|| line.strip_prefix(VERB_UPDATE_FILE))
            .or_else(|| line.strip_prefix(VERB_MODIFY_FILE))
            .or_else(|| line.strip_prefix(VERB_MOVE_TO))
        {
            push_unique(&mut out, rest);
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(VERB_MOVE_FILE)
            .or_else(|| line.strip_prefix(VERB_RENAME_FILE))
        {
            if let Some((from_str, to_str)) = rest.split_once(MOVE_ARROW_SEPARATOR) {
                push_unique(&mut out, from_str);
                push_unique(&mut out, to_str);
            } else {
                push_unique(&mut out, rest);
            }
            continue;
        }
        if let Some(rest) = line
            .strip_prefix(HEADER_OLD_FILE_PREFIX)
            .or_else(|| line.strip_prefix(HEADER_NEW_FILE_PREFIX))
            && let Some(cleaned) = clean_diff_header_path(rest)
        {
            push_unique(&mut out, &cleaned);
        }
    }
    out
}

pub(crate) fn parse_hunk_header_old_range(line: &str) -> (Option<usize>, Option<usize>) {
    let Some(after_at) = line.strip_prefix(HUNK_HEADER_PREFIX) else {
        return (None, None);
    };
    let Some(minus_part) = after_at.trim_start().strip_prefix('-') else {
        return (None, None);
    };
    let Some(range_end) = minus_part.find(' ') else {
        return (None, None);
    };
    let Some(old_range) = minus_part.get(..range_end) else {
        return (None, None);
    };
    let (start_str, count_opt) = match old_range.split_once(',') {
        Some((s, c)) => {
            let parsed_count = match str::parse::<usize>(c) {
                Ok(cnt) => Some(cnt),
                Err(err) => {
                    tracing::debug!(error = %err, c, "Failed to parse hunk header old_count");
                    None
                }
            };
            (s, parsed_count)
        }
        None => (old_range, None),
    };
    if start_str == ZERO_OLD_START_STR {
        return (Some(1), count_opt);
    }
    let parsed_start = match str::parse::<usize>(start_str) {
        Ok(n) if n >= 1 => Some(n),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(error = %err, start_str, "Failed to parse hunk header old_start line number");
            None
        }
    };
    (parsed_start, count_opt)
}

fn flush_adding(
    adding: &mut Option<(String, Vec<String>, TrailingNewlinePolicy)>,
    ops: &mut Vec<PatchOp>,
) {
    if let Some((path, lines, newline_policy)) = adding.take() {
        let mut content = lines.join(NEWLINE_STR);
        if !lines.is_empty() && newline_policy == TrailingNewlinePolicy::AppendNewline {
            content.push('\n');
        }
        ops.push(PatchOp::Add { path, content });
    }
}

fn flush_modifying(
    current_path: &mut Option<String>,
    pending_old_path: &mut Option<String>,
    current_hunks: &mut Vec<ParsedHunk>,
    active_hunk: &mut Option<ParsedHunk>,
    ops: &mut Vec<PatchOp>,
    default_path: Option<&str>,
    tool_name: &ToolName,
) -> Result<(), ToolError> {
    if let Some(hunk) = active_hunk.take()
        && !hunk.lines.is_empty()
    {
        current_hunks.push(hunk);
    }
    if !current_hunks.is_empty() {
        let path = current_path
            .take()
            .or_else(|| pending_old_path.take())
            .or_else(|| default_path.map(str::to_owned))
            .ok_or_else(|| ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: ERR_MISSING_TARGET_PATH.to_owned(),
            })?;
        ops.push(PatchOp::Modify(FilePatch {
            path,
            hunks: std::mem::take(current_hunks),
        }));
    }
    Ok(())
}

fn is_search_divider_line(line: &str) -> bool {
    line.starts_with(DIVIDER_MARKER_PREFIX) && line.trim_start_matches('=').trim().is_empty()
}

fn is_unexpected_header_inside_hunk(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed == VERB_BEGIN_PATCH
        || trimmed == VERB_END_PATCH
        || trimmed == VERB_END_OF_FILE
        || line.starts_with(VERB_ADD_FILE)
        || line.starts_with(VERB_DELETE_FILE)
        || line.starts_with(VERB_UPDATE_FILE)
        || line.starts_with(VERB_MODIFY_FILE)
        || line.starts_with(VERB_MOVE_FILE)
        || line.starts_with(VERB_RENAME_FILE)
        || line.starts_with(VERB_MOVE_TO)
        || line.starts_with(SEARCH_MARKER_PREFIX)
        || is_search_divider_line(line)
        || line.starts_with(REPLACE_MARKER_PREFIX)
        || line.starts_with(HEADER_OLD_FILE_PREFIX)
        || line.starts_with(HEADER_NEW_FILE_PREFIX)
        || line.starts_with(HEADER_DIFF_GIT_PREFIX)
        || line.starts_with(HEADER_INDEX_PREFIX)
        || line.starts_with(HEADER_NEW_FILE_MODE_PREFIX)
        || line.starts_with(HEADER_DELETED_FILE_MODE_PREFIX)
        || line == HUNK_HEADER_PREFIX
        || line.starts_with(HUNK_HEADER_SPACE_PREFIX)
}

struct UnifiedPatchParser<'a> {
    tool_name: &'a ToolName,
    default_path: Option<&'a str>,
    ops: Vec<PatchOp>,
    pending_old_path: Option<String>,
    current_path: Option<String>,
    current_hunks: Vec<ParsedHunk>,
    active_hunk: Option<ParsedHunk>,
    adding_file: Option<(String, Vec<String>, TrailingNewlinePolicy)>,
    search_replace_phase: SearchReplacePhase,
    v4a_update_mode: V4aUpdateMode,
}

impl<'a> UnifiedPatchParser<'a> {
    fn new(default_path: Option<&'a str>, tool_name: &'a ToolName) -> Self {
        Self {
            tool_name,
            default_path,
            ops: Vec::new(),
            pending_old_path: None,
            current_path: default_path.map(str::to_owned),
            current_hunks: Vec::new(),
            active_hunk: None,
            adding_file: None,
            search_replace_phase: SearchReplacePhase::Inactive,
            v4a_update_mode: V4aUpdateMode::Inactive,
        }
    }

    fn flush_adding(&mut self) {
        flush_adding(&mut self.adding_file, &mut self.ops);
    }

    fn flush_modifying(&mut self) -> Result<(), ToolError> {
        flush_modifying(
            &mut self.current_path,
            &mut self.pending_old_path,
            &mut self.current_hunks,
            &mut self.active_hunk,
            &mut self.ops,
            self.default_path,
            self.tool_name,
        )
    }

    fn handle_search_replace_phase(&mut self, line: &str) -> bool {
        match self.search_replace_phase {
            SearchReplacePhase::InSearch => {
                if is_search_divider_line(line) {
                    self.search_replace_phase = SearchReplacePhase::InReplace;
                } else if let Some(ref mut hunk) = self.active_hunk {
                    hunk.lines.push(HunkLine::Remove(line.to_owned()));
                }
                true
            }
            SearchReplacePhase::InReplace => {
                if line.starts_with(REPLACE_MARKER_PREFIX) {
                    if let Some(hunk) = self.active_hunk.take()
                        && !hunk.lines.is_empty()
                    {
                        self.current_hunks.push(hunk);
                    }
                    self.search_replace_phase = SearchReplacePhase::Inactive;
                } else if let Some(ref mut hunk) = self.active_hunk {
                    hunk.lines.push(HunkLine::Add(line.to_owned()));
                }
                true
            }
            SearchReplacePhase::Inactive => false,
        }
    }

    fn handle_envelope_and_verbs(&mut self, line: &str) -> Result<bool, ToolError> {
        let trimmed_line = line.trim();
        if trimmed_line == VERB_BEGIN_PATCH || trimmed_line == VERB_END_OF_FILE {
            return Ok(true);
        }
        if trimmed_line == VERB_END_PATCH {
            self.v4a_update_mode = V4aUpdateMode::Inactive;
            self.flush_adding();
            self.flush_modifying()?;
            return Ok(true);
        }
        if line.starts_with(SEARCH_MARKER_PREFIX) {
            self.flush_adding();
            if let Some(hunk) = self.active_hunk.take()
                && !hunk.lines.is_empty()
            {
                self.current_hunks.push(hunk);
            }
            if self.current_path.is_none()
                && let Some(p) = self.pending_old_path.take()
            {
                self.current_path = Some(p);
            }
            if self.current_path.is_none()
                && let Some(def) = self.default_path
            {
                self.current_path = Some(def.to_owned());
            }
            self.active_hunk = Some(ParsedHunk::new(None, None));
            self.search_replace_phase = SearchReplacePhase::InSearch;
            return Ok(true);
        }
        self.handle_v4a_file_verbs(line)
    }

    fn handle_v4a_file_verbs(&mut self, line: &str) -> Result<bool, ToolError> {
        if let Some(rest) = line.strip_prefix(VERB_ADD_FILE) {
            self.v4a_update_mode = V4aUpdateMode::Inactive;
            self.flush_adding();
            self.flush_modifying()?;
            let path = rest.trim().to_owned();
            self.adding_file = Some((path, Vec::new(), TrailingNewlinePolicy::AppendNewline));
            return Ok(true);
        }
        if let Some(rest) = line.strip_prefix(VERB_DELETE_FILE) {
            self.v4a_update_mode = V4aUpdateMode::Inactive;
            self.flush_adding();
            self.flush_modifying()?;
            let path = rest.trim().to_owned();
            self.ops.push(PatchOp::Delete { path });
            return Ok(true);
        }
        if let Some(rest) = line
            .strip_prefix(VERB_UPDATE_FILE)
            .or_else(|| line.strip_prefix(VERB_MODIFY_FILE))
        {
            self.flush_adding();
            self.flush_modifying()?;
            let path = rest.trim().to_owned();
            self.current_path = Some(path);
            self.v4a_update_mode = V4aUpdateMode::Active;
            return Ok(true);
        }
        if let Some(rest) = line.strip_prefix(VERB_MOVE_TO)
            && let Some(from_path) = self.current_path.take()
        {
            let to_path = rest.trim().to_owned();
            self.ops.push(PatchOp::Move {
                from: from_path,
                to: to_path.clone(),
            });
            self.current_path = Some(to_path);
            return Ok(true);
        }
        if let Some(rest) = line
            .strip_prefix(VERB_MOVE_FILE)
            .or_else(|| line.strip_prefix(VERB_RENAME_FILE))
        {
            self.v4a_update_mode = V4aUpdateMode::Inactive;
            self.flush_adding();
            self.flush_modifying()?;
            let (from_str, to_str) =
                rest.split_once(MOVE_ARROW_SEPARATOR)
                    .ok_or_else(|| ToolError::InvalidArgs {
                        name: self.tool_name.clone(),
                        reason: format!(
                            "{ERR_MALFORMED_MOVE_PREFIX}{line}{ERR_MALFORMED_MOVE_SUFFIX}"
                        ),
                    })?;
            let to_path = to_str.trim().to_owned();
            self.ops.push(PatchOp::Move {
                from: from_str.trim().to_owned(),
                to: to_path.clone(),
            });
            self.current_path = Some(to_path);
            return Ok(true);
        }
        Ok(false)
    }

    fn handle_adding_lines(&mut self, line: &str) -> bool {
        if self.adding_file.is_none() {
            return false;
        }
        if line.starts_with(HEADER_OLD_FILE_PREFIX)
            || line.starts_with(HEADER_NEW_FILE_PREFIX)
            || line.starts_with(HEADER_DIFF_GIT_PREFIX)
        {
            self.flush_adding();
            return false;
        }
        if let Some((_, ref mut lines, ref mut newline_policy)) = self.adding_file {
            if line.starts_with('\\') {
                *newline_policy = TrailingNewlinePolicy::OmitTrailingNewline;
            } else if line == HUNK_HEADER_PREFIX || line.starts_with(HUNK_HEADER_SPACE_PREFIX) {
                // ignore hunk headers inside Add File
            } else if let Some(added) = line.strip_prefix('+') {
                lines.push(added.to_owned());
            } else if let Some(ctx) = line.strip_prefix(' ') {
                lines.push(ctx.to_owned());
            } else {
                lines.push(line.to_owned());
            }
            return true;
        }
        false
    }

    fn handle_diff_headers(&mut self, line: &str) -> Result<bool, ToolError> {
        if line.starts_with(HEADER_DIFF_GIT_PREFIX)
            || line.starts_with(HEADER_INDEX_PREFIX)
            || line.starts_with(HEADER_NEW_FILE_MODE_PREFIX)
            || line.starts_with(HEADER_DELETED_FILE_MODE_PREFIX)
        {
            return Ok(true);
        }
        if let Some(rest) = line.strip_prefix(HEADER_OLD_FILE_PREFIX) {
            self.v4a_update_mode = V4aUpdateMode::Inactive;
            self.flush_modifying()?;
            self.pending_old_path = clean_diff_header_path(rest);
            return Ok(true);
        }
        if let Some(rest) = line.strip_prefix(HEADER_NEW_FILE_PREFIX) {
            let new_path = clean_diff_header_path(rest).or_else(|| self.pending_old_path.take());
            if let Some(p) = new_path {
                self.current_path = Some(p);
            } else if let Some(def) = self.default_path {
                self.current_path = Some(def.to_owned());
            }
            return Ok(true);
        }
        if line == HUNK_HEADER_PREFIX
            || line.starts_with(HUNK_HEADER_SPACE_PREFIX)
            || line.starts_with("@@-")
        {
            if let Some(hunk) = self.active_hunk.take()
                && !hunk.lines.is_empty()
            {
                self.current_hunks.push(hunk);
            }
            if self.current_path.is_none()
                && let Some(p) = self.pending_old_path.take()
            {
                self.current_path = Some(p);
            }
            if self.current_path.is_none()
                && let Some(def) = self.default_path
            {
                self.current_path = Some(def.to_owned());
            }
            let (old_start, old_count) = parse_hunk_header_old_range(line);
            self.active_hunk = Some(ParsedHunk::new(old_start, old_count));
            return Ok(true);
        }
        Ok(false)
    }

    fn handle_hunk_line(&mut self, line: &str) -> Result<(), ToolError> {
        if line.trim_start().starts_with("```") {
            return Ok(());
        }
        if self.active_hunk.is_none()
            && (self.v4a_update_mode == V4aUpdateMode::Active
                || self.current_path.is_some()
                || self.default_path.is_some())
            && (line.starts_with('+')
                || line.starts_with('-')
                || (self.v4a_update_mode == V4aUpdateMode::Active && line.starts_with(' ')))
        {
            if self.current_path.is_none()
                && let Some(def) = self.default_path
            {
                self.current_path = Some(def.to_owned());
            }
            self.active_hunk = Some(ParsedHunk::new(None, None));
        }
        if let Some(ref mut hunk) = self.active_hunk {
            if line.starts_with('\\') {
                hunk.no_newline_marker = match hunk.lines.last() {
                    Some(HunkLine::Add(_)) => hunk.no_newline_marker.record_new(),
                    Some(HunkLine::Remove(_) | HunkLine::Context(_)) | None => {
                        hunk.no_newline_marker.record_old()
                    }
                };
            } else if let Some(added) = line.strip_prefix('+') {
                hunk.lines.push(HunkLine::Add(added.to_owned()));
            } else if let Some(removed) = line.strip_prefix('-') {
                hunk.lines.push(HunkLine::Remove(removed.to_owned()));
            } else if let Some(ctx) = line.strip_prefix(' ') {
                hunk.lines.push(HunkLine::Context(ctx.to_owned()));
            } else if line.is_empty() {
                if !hunk.no_newline_marker.has_any() {
                    hunk.lines.push(HunkLine::Context(String::new()));
                }
            } else if is_unexpected_header_inside_hunk(line) {
                return Err(ToolError::InvalidArgs {
                    name: self.tool_name.clone(),
                    reason: format!(
                        "{ERR_UNEXPECTED_HUNK_LINE_PREFIX}{line}{ERR_UNEXPECTED_HUNK_LINE_SUFFIX}"
                    ),
                });
            } else {
                hunk.lines.push(HunkLine::Context(line.to_owned()));
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<PatchOp>, ToolError> {
        if self.search_replace_phase != SearchReplacePhase::Inactive {
            return Err(ToolError::InvalidArgs {
                name: self.tool_name.clone(),
                reason: ERR_UNCLOSED_SEARCH_REPLACE.to_owned(),
            });
        }
        self.flush_adding();
        self.flush_modifying()?;
        if self.ops.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.tool_name.clone(),
                reason: ERR_EMPTY_PATCH_OPS.to_owned(),
            });
        }
        Ok(self.ops)
    }
}

pub(crate) fn parse_unified_patch(
    patch_text: &str,
    default_path: Option<&str>,
    tool_name: &ToolName,
) -> Result<Vec<PatchOp>, ToolError> {
    let mut parser = UnifiedPatchParser::new(default_path, tool_name);
    for raw_line in patch_text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if parser.handle_search_replace_phase(line) {
            continue;
        }
        if parser.handle_envelope_and_verbs(line)? {
            continue;
        }
        if parser.handle_adding_lines(line) {
            continue;
        }
        if parser.handle_diff_headers(line)? {
            continue;
        }
        parser.handle_hunk_line(line)?;
    }
    parser.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fs::patch::fuzzy::apply_hunks_to_content;

    const TEST_TOOL_NAME: &str = "apply_patch";
    const SAMPLE_V4A_PATCH: &str = "\
*** Begin Patch
*** Update File: src/lib.rs
@@ fn greet()
 fn greet() -> &'static str {
-    \"hello\"
+    \"world\"
 }
*** Add File: src/new_mod.rs
+pub const VERSION: u32 = 1;
*** End of File
*** Delete File: src/old.rs
*** End Patch";

    const SAMPLE_SEARCH_REPLACE_PATCH: &str = concat!(
        "<<<<<<",
        "< SEARCH\n",
        "fn compute(x: i32) -> i32 {\n",
        "    x + 1\n",
        "}\n",
        "===",
        "====\n",
        "fn compute(x: i32) -> i32 {\n",
        "    x * 2\n",
        "}\n",
        ">>>>>>",
        "> REPLACE",
    );

    const SAMPLE_ORIGINAL_RS: &str = "fn compute(x: i32) -> i32 {\n    x + 1\n}\n";
    const SAMPLE_EXPECTED_RS: &str = "fn compute(x: i32) -> i32 {\n    x * 2\n}\n";
    const SAMPLE_DEFAULT_PATH: &str = "src/math.rs";

    #[test]
    fn parses_openai_v4a_patch_envelope_and_update_verbs() {
        let tool = ToolName::new(TEST_TOOL_NAME);
        let ops = parse_unified_patch(SAMPLE_V4A_PATCH, None, &tool)
            .expect("V4A patch envelope should parse cleanly");
        assert_eq!(ops.len(), 3);
        match &ops[0] {
            PatchOp::Modify(fp) => {
                assert_eq!(fp.path, "src/lib.rs");
                assert_eq!(fp.hunks.len(), 1);
                assert_eq!(fp.hunks[0].lines.len(), 4);
            }
            other => panic!("expected Modify op, got {other:?}"),
        }
        match &ops[1] {
            PatchOp::Add { path, content } => {
                assert_eq!(path, "src/new_mod.rs");
                assert_eq!(content, "pub const VERSION: u32 = 1;\n");
            }
            other => panic!("expected Add op, got {other:?}"),
        }
        match &ops[2] {
            PatchOp::Delete { path } => assert_eq!(path, "src/old.rs"),
            other => panic!("expected Delete op, got {other:?}"),
        }
    }

    #[test]
    fn parses_and_applies_search_replace_conflict_blocks() {
        let tool = ToolName::new(TEST_TOOL_NAME);
        let ops = parse_unified_patch(
            SAMPLE_SEARCH_REPLACE_PATCH,
            Some(SAMPLE_DEFAULT_PATH),
            &tool,
        )
        .expect("SEARCH/REPLACE block should parse cleanly");
        assert_eq!(ops.len(), 1);
        let PatchOp::Modify(fp) = &ops[0] else {
            panic!("expected Modify op");
        };
        assert_eq!(fp.path, SAMPLE_DEFAULT_PATH);
        let (new_content, _drift) =
            apply_hunks_to_content(&fp.path, SAMPLE_ORIGINAL_RS, &fp.hunks, &tool)
                .expect("SEARCH/REPLACE hunk should apply cleanly");
        assert_eq!(new_content, SAMPLE_EXPECTED_RS);
    }
}
