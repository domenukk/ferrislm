//! XML serialization, preservation, and structured node extraction for rolling context summaries (`Track L113.B`).

use crate::{
    context::budget::{ContextBudgetBreakdown, ContextError},
    hardening::{decode_xml_text, escape_xml_text},
    message::{ContentPart, Message, MessageMeta, Role},
    names::{
        ARG_EDITS, ARG_FILE_PATH, ARG_GROUP, ARG_NAME, ARG_PATH, ARG_SKILL, ARG_TARGET_FILE,
        SUMMARY_MESSAGE_PREFIX, SUMMARY_NODE_FOOTER, SUMMARY_NODE_HEADER, TOOL_NAME_APPLY_PATCH,
        TOOL_NAME_DISCOVER_TOOLS, TOOL_NAME_EDIT_FILE, TOOL_NAME_FILE_READ, TOOL_NAME_FILE_WRITE,
        TOOL_NAME_FS_COPY, TOOL_NAME_FS_DELETE, TOOL_NAME_FS_MOVE, TOOL_NAME_FS_READ,
        TOOL_NAME_FS_WRITE, TOOL_NAME_MULTIEDIT, TOOL_NAME_READ_FILE, TOOL_NAME_READ_SKILL,
        TOOL_NAME_VCS_RESTORE, TOOL_NAME_WRITE_FILE,
    },
    quarantine::{
        TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE, TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN,
        TAG_PRESERVED_ACTIVE_SKILLS_CLOSE, TAG_PRESERVED_ACTIVE_SKILLS_OPEN,
        TAG_PRESERVED_BOOKMARKS_CLOSE, TAG_PRESERVED_BOOKMARKS_OPEN, TAG_PRESERVED_TODO_PLAN_CLOSE,
        TAG_PRESERVED_TODO_PLAN_OPEN, TAG_PRESERVED_USER_PROMPTS_CLOSE,
        TAG_PRESERVED_USER_PROMPTS_OPEN, TAG_PRESERVED_WORKSPACE_FILES_CLOSE,
        TAG_PRESERVED_WORKSPACE_FILES_OPEN,
    },
    tools::todo_tool::{TodoItem, TodoStatus},
    types::MessageId,
};

/// Maximum preview length of tool result in turn summary strings.
pub const MAX_TOOL_RESULT_PREVIEW_CHARS: usize = 80;

/// Maximum preview length stored in `ContextCompactedEvent::summary_preview`.
pub const MAX_SUMMARY_PREVIEW_LEN: usize = 160;

/// Maximum UTF-8 bytes of the active plan artifact inlined into `<preserved_todo_plan>` (`L165.D.5`).
pub const MAX_PRESERVED_PLAN_EXCERPT_BYTES: usize = 1_200;

const XML_ATTR_PATH: &str = "path";
const XML_ATTR_OP: &str = "op";
const XML_ATTR_REF: &str = "ref";
const XML_TAG_FILE_OPEN: &str = "<file ";
const XML_TAG_SELF_CLOSE: &str = "/>";
const XML_TAG_PROMPT_OPEN: &str = "<prompt";
const XML_TAG_PROMPT_CLOSE: &str = "</prompt>";
const XML_TAG_BOOKMARK_PREFIX: &str = "<bookmark ";
const XML_TODO_OPEN_ID: &str = "  <todo id=\"";
const XML_TODO_ATTR_STATUS: &str = "\" status=\"";
const XML_TODO_ATTR_PRIORITY: &str = "\" priority=\"";
const XML_TAG_TODO_CLOSE: &str = "</todo>\n";
const XML_PLAN_OPEN_PATH: &str = "  <plan path=\"";
const XML_PLAN_ATTR_MODE: &str = "\" mode=\"";
const XML_TAG_PLAN_CLOSE: &str = "</plan>\n";
const XML_ATTR_END: &str = "\">";
const TRUNCATION_ELLIPSIS: &str = "...";
const LEGACY_SUMMARY_HEADER_PREFIX: &str = "[Previous conversation summary: ";

/// Ordered structural XML section markers stripped when extracting rolling summary prose.
pub(crate) const SUMMARY_SECTION_CUT_MARKERS: &[&str] = &[
    "\n<preserved_user_prompts>",
    TAG_PRESERVED_USER_PROMPTS_OPEN,
    "\n<preserved_bookmarks>",
    TAG_PRESERVED_BOOKMARKS_OPEN,
    "\n<preserved_workspace_files>",
    TAG_PRESERVED_WORKSPACE_FILES_OPEN,
    "\n<preserved_active_skills>",
    TAG_PRESERVED_ACTIVE_SKILLS_OPEN,
    "\n<preserved_todo_plan>",
    TAG_PRESERVED_TODO_PLAN_OPEN,
];

/// Returns the earliest byte offset where a preserved structural XML section begins in `text`.
#[must_use]
pub(crate) fn find_earliest_summary_section_cut(text: &str) -> Option<usize> {
    SUMMARY_SECTION_CUT_MARKERS
        .iter()
        .filter_map(|marker| text.find(marker))
        .min()
}

/// Classification of workspace file operation preserved across context compaction.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PreservedFileOp {
    /// File read inspection (`read_file` / `file_read` / `fs_read`).
    Read,
    /// Full file creation or overwrite (`write_file` / `file_write` / `fs_write`).
    Write,
    /// Targeted or multi-hunk edit (`edit_file` / `multiedit`).
    Edit,
    /// Unified diff patch (`apply_patch`).
    Patch,
}

impl PreservedFileOp {
    /// Canonical wire string for XML serialization (`"read"`, `"write"`, `"edit"`, `"patch"`).
    pub const OP_READ: &str = "read";
    /// Canonical wire string for write operations.
    pub const OP_WRITE: &str = "write";
    /// Canonical wire string for edit operations.
    pub const OP_EDIT: &str = "edit";
    /// Canonical wire string for patch operations.
    pub const OP_PATCH: &str = "patch";

    /// Maps a built-in tool wire name to its [`PreservedFileOp`], or `None` if not a file tool.
    #[must_use]
    pub fn from_tool_name(tool_name: &str) -> Option<Self> {
        match tool_name {
            TOOL_NAME_READ_FILE | TOOL_NAME_FILE_READ | TOOL_NAME_FS_READ => Some(Self::Read),
            TOOL_NAME_WRITE_FILE | TOOL_NAME_FILE_WRITE | TOOL_NAME_FS_WRITE
            | TOOL_NAME_FS_COPY => Some(Self::Write),
            TOOL_NAME_EDIT_FILE
            | TOOL_NAME_MULTIEDIT
            | TOOL_NAME_FS_DELETE
            | TOOL_NAME_FS_MOVE
            | TOOL_NAME_VCS_RESTORE => Some(Self::Edit),
            TOOL_NAME_APPLY_PATCH => Some(Self::Patch),
            _ => None,
        }
    }

    /// Returns `true` when this operation mutates workspace state (`Write`, `Edit`, `Patch`).
    #[must_use]
    pub const fn is_mutation(self) -> bool {
        !matches!(self, Self::Read)
    }

    /// Parses a serialized XML `op="..."` attribute string into [`PreservedFileOp`].
    #[must_use]
    pub fn from_wire_str(raw: &str) -> Self {
        match raw.trim() {
            Self::OP_WRITE => Self::Write,
            Self::OP_EDIT => Self::Edit,
            Self::OP_PATCH => Self::Patch,
            _ => Self::Read,
        }
    }

    /// Returns the canonical wire string for this operation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => Self::OP_READ,
            Self::Write => Self::OP_WRITE,
            Self::Edit => Self::OP_EDIT,
            Self::Patch => Self::OP_PATCH,
        }
    }
}

/// Strongly-typed workspace file reference preserved across context compactions.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PreservedWorkspaceFile {
    /// Workspace-relative or canonical file path.
    pub path: String,
    /// File operation performed (`Read`, `Write`, `Edit`, `Patch`).
    pub op: PreservedFileOp,
    /// Tool call reference ID (`ToolCallId`) for observation recall.
    pub call_ref: String,
}

/// Extracted components of a pre-existing summary node.
pub(crate) struct ExistingSummaryParts {
    pub(crate) summary_text: String,
    pub(crate) user_prompts: Vec<String>,
    pub(crate) bookmarks_xml: String,
    pub(crate) files: Vec<PreservedWorkspaceFile>,
    pub(crate) skills: Vec<String>,
    pub(crate) todo_plan_xml: String,
}

pub(crate) fn extract_xml_attribute(tag: &str, attr: &str) -> Option<String> {
    let pattern = format!("{attr}=\"");
    let start = tag.find(&pattern)? + pattern.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_owned())
}

pub(crate) fn extract_existing_summary_parts(messages: &[Message]) -> ExistingSummaryParts {
    let Some(summary_msg) = messages
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
    else {
        return ExistingSummaryParts {
            summary_text: String::new(),
            user_prompts: Vec::new(),
            bookmarks_xml: String::new(),
            files: Vec::new(),
            skills: Vec::new(),
            todo_plan_xml: String::new(),
        };
    };

    let mut full_text = String::new();
    for part in &summary_msg.content {
        if let ContentPart::Text(t) = part {
            full_text.push_str(t);
        }
    }

    let inner = full_text
        .strip_prefix(SUMMARY_NODE_HEADER)
        .or_else(|| full_text.strip_prefix(LEGACY_SUMMARY_HEADER_PREFIX))
        .unwrap_or(&full_text);
    let inner = inner.strip_suffix(SUMMARY_NODE_FOOTER).unwrap_or(inner);

    let mut existing_prompts = Vec::new();
    if let (Some(p_start), Some(p_end)) = (
        inner.find(TAG_PRESERVED_USER_PROMPTS_OPEN),
        inner.find(TAG_PRESERVED_USER_PROMPTS_CLOSE),
    ) && p_start < p_end
    {
        let block = &inner[p_start + TAG_PRESERVED_USER_PROMPTS_OPEN.len()..p_end];
        let mut rest = block;
        while let Some(tag_start) = rest.find(XML_TAG_PROMPT_OPEN) {
            let after_tag = &rest[tag_start..];
            if let Some(gt_idx) = after_tag.find('>') {
                let content_start = tag_start + gt_idx + 1;
                if let Some(tag_end) = rest[content_start..].find(XML_TAG_PROMPT_CLOSE) {
                    let raw_prompt_str = &rest[content_start..content_start + tag_end];
                    let prompt_str = decode_xml_text(raw_prompt_str);
                    if !prompt_str.is_empty() && !existing_prompts.iter().any(|p| p == &prompt_str)
                    {
                        existing_prompts.push(prompt_str);
                    }
                    rest = &rest[content_start + tag_end + XML_TAG_PROMPT_CLOSE.len()..];
                    continue;
                }
            }
            break;
        }
    }

    let existing_bookmarks_xml = if let (Some(b_start), Some(b_end)) = (
        inner.find(TAG_PRESERVED_BOOKMARKS_OPEN),
        inner.find(TAG_PRESERVED_BOOKMARKS_CLOSE),
    ) && b_start < b_end
    {
        let end_pos = b_end + TAG_PRESERVED_BOOKMARKS_CLOSE.len();
        format!("\n{}\n", &inner[b_start..end_pos])
    } else {
        String::new()
    };

    let mut existing_files: Vec<PreservedWorkspaceFile> = Vec::new();
    if let (Some(f_start), Some(f_end)) = (
        inner.find(TAG_PRESERVED_WORKSPACE_FILES_OPEN),
        inner.find(TAG_PRESERVED_WORKSPACE_FILES_CLOSE),
    ) && f_start < f_end
    {
        let block = &inner[f_start..f_end];
        let mut rest = block;
        while let Some(tag_start) = rest.find(XML_TAG_FILE_OPEN) {
            let after = &rest[tag_start..];
            let Some(end_tag) = after.find(XML_TAG_SELF_CLOSE) else {
                break;
            };
            let tag_slice = &after[..end_tag];
            rest = &after[end_tag + XML_TAG_SELF_CLOSE.len()..];

            if let (Some(path), Some(op), Some(ref_id)) = (
                extract_xml_attribute(tag_slice, XML_ATTR_PATH),
                extract_xml_attribute(tag_slice, XML_ATTR_OP),
                extract_xml_attribute(tag_slice, XML_ATTR_REF),
            ) {
                let op_kind = PreservedFileOp::from_wire_str(&op);
                let unescaped_path = decode_xml_text(&path);
                let unescaped_ref = decode_xml_text(&ref_id);
                if !existing_files
                    .iter()
                    .any(|f| f.path == unescaped_path && f.op == op_kind)
                {
                    existing_files.push(PreservedWorkspaceFile {
                        path: unescaped_path,
                        op: op_kind,
                        call_ref: unescaped_ref,
                    });
                }
            }
        }
    }

    let mut existing_skills = Vec::new();
    if let (Some(s_start), Some(s_end)) = (
        inner.find(TAG_PRESERVED_ACTIVE_SKILLS_OPEN),
        inner.find(TAG_PRESERVED_ACTIVE_SKILLS_CLOSE),
    ) && s_start < s_end
    {
        let block = &inner[s_start + TAG_PRESERVED_ACTIVE_SKILLS_OPEN.len()..s_end];
        for raw_skill in block.split(',') {
            let trimmed = decode_xml_text(raw_skill.trim());
            if !trimmed.is_empty() && !existing_skills.iter().any(|s| s == &trimmed) {
                existing_skills.push(trimmed);
            }
        }
    }

    let existing_todo_plan_xml = if let (Some(t_start), Some(t_end)) = (
        inner.find(TAG_PRESERVED_TODO_PLAN_OPEN),
        inner.find(TAG_PRESERVED_TODO_PLAN_CLOSE),
    ) && t_start < t_end
    {
        let end_pos = t_end + TAG_PRESERVED_TODO_PLAN_CLOSE.len();
        format!("\n{}\n", &inner[t_start..end_pos])
    } else {
        String::new()
    };

    let xml_cut = find_earliest_summary_section_cut(inner).unwrap_or(inner.len());
    let rolling_summary = inner[..xml_cut].trim().to_owned();
    let formatted_rolling = if rolling_summary.is_empty() {
        String::new()
    } else if rolling_summary.ends_with("; ") {
        rolling_summary
    } else {
        format!("{rolling_summary}; ")
    };

    ExistingSummaryParts {
        summary_text: formatted_rolling,
        user_prompts: existing_prompts,
        bookmarks_xml: existing_bookmarks_xml,
        files: existing_files,
        skills: existing_skills,
        todo_plan_xml: existing_todo_plan_xml,
    }
}

/// Live snapshot of the agent's active plan artifact preserved across compaction (`L165.D.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreservedPlanSnapshot {
    /// Workspace-relative plan artifact path (`.flm/plans/<session_id>.md`).
    pub path: String,
    /// Execution mode wire string (`plan_read_only` / `standard`).
    pub mode: String,
    /// Bounded excerpt of the plan markdown (empty when not yet written).
    pub excerpt: String,
}

fn truncate_to_char_boundary(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let end = text.floor_char_boundary(max_bytes);
    format!("{}{TRUNCATION_ELLIPSIS}", &text[..end])
}

/// Formats a `<preserved_todo_plan>` block from the live checklist and plan snapshot (`L165.D.5`).
///
/// Cancelled items are omitted; completed items are kept so the agent does not redo work.
/// Returns an empty string when there is nothing to preserve.
#[must_use]
pub fn format_preserved_todo_plan(
    todos: &[TodoItem],
    plan: Option<&PreservedPlanSnapshot>,
) -> String {
    let live_todos: Vec<&TodoItem> = todos
        .iter()
        .filter(|t| t.status != TodoStatus::Cancelled)
        .collect();
    if live_todos.is_empty() && plan.is_none() {
        return String::new();
    }
    let mut xml = String::from(NEWLINE_PREFIX);
    xml.push_str(TAG_PRESERVED_TODO_PLAN_OPEN);
    xml.push('\n');
    if let Some(p) = plan {
        xml.push_str(XML_PLAN_OPEN_PATH);
        xml.push_str(&escape_xml_text(&p.path));
        xml.push_str(XML_PLAN_ATTR_MODE);
        xml.push_str(&escape_xml_text(&p.mode));
        xml.push_str(XML_ATTR_END);
        let excerpt = truncate_to_char_boundary(p.excerpt.trim(), MAX_PRESERVED_PLAN_EXCERPT_BYTES);
        let sanitized = crate::hardening::neutralize_chatml_delimiters(&excerpt);
        xml.push_str(&escape_xml_text(&sanitized));
        xml.push_str(XML_TAG_PLAN_CLOSE);
    }
    for item in live_todos {
        xml.push_str(XML_TODO_OPEN_ID);
        xml.push_str(&escape_xml_text(&item.id));
        xml.push_str(XML_TODO_ATTR_STATUS);
        xml.push_str(item.status.as_str());
        xml.push_str(XML_TODO_ATTR_PRIORITY);
        xml.push_str(item.priority.as_str());
        xml.push_str(XML_ATTR_END);
        let sanitized = crate::hardening::neutralize_chatml_delimiters(&item.content);
        xml.push_str(&escape_xml_text(&sanitized));
        xml.push_str(XML_TAG_TODO_CLOSE);
    }
    xml.push_str(TAG_PRESERVED_TODO_PLAN_CLOSE);
    xml.push('\n');
    xml
}

const NEWLINE_PREFIX: &str = "\n";

pub(crate) fn usize_to_u32(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("compaction telemetry count exceeds u32::MAX: {e}");
            u32::MAX
        }
    }
}

pub(crate) fn count_bookmarks_in_xml(xml: &str) -> u32 {
    usize_to_u32(xml.matches(XML_TAG_BOOKMARK_PREFIX).count())
}

pub(crate) fn is_salient_user_prompt(text: &str, is_first_user_prompt: bool) -> bool {
    if is_first_user_prompt {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    lower.contains("important")
        || lower.contains("must ")
        || lower.contains("never ")
        || lower.contains("always ")
        || lower.contains("do not ")
        || lower.contains("constraint")
}

pub(crate) fn collect_preserved_user_prompts(
    existing_prompts: &[String],
    newly_evicted: &[Message],
    remaining_messages: &[Message],
    max_chars_per_prompt: usize,
    preserve_salient: bool,
) -> (String, u32) {
    let mut prompts: Vec<String> = existing_prompts.to_vec();
    let mut is_first = prompts.is_empty();

    for msg in newly_evicted.iter().chain(remaining_messages.iter()) {
        if msg.role == Role::User {
            let mut text = String::new();
            for part in &msg.content {
                if let ContentPart::Text(t) = part {
                    text.push_str(t);
                }
            }
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                if (is_first || (preserve_salient && is_salient_user_prompt(trimmed, false)))
                    && !prompts.iter().any(|p| p == trimmed)
                {
                    prompts.push(trimmed.to_owned());
                }
                is_first = false;
            }
        }
    }

    if prompts.is_empty() {
        return (String::new(), 0);
    }
    let count = usize_to_u32(prompts.len());
    let mut out = String::from("\n<preserved_user_prompts>\n");
    for (idx, p) in prompts.iter().enumerate() {
        let formatted_p = if !is_salient_user_prompt(p, false) && p.len() > max_chars_per_prompt {
            let safe_end = match p.char_indices().rfind(|&(i, _)| i <= max_chars_per_prompt) {
                Some((idx_end, _)) => idx_end,
                None => 0,
            };
            format!("{}...", &p[..safe_end])
        } else {
            p.clone()
        };
        let sanitized_p = crate::hardening::neutralize_chatml_delimiters(&formatted_p);
        let escaped_p = escape_xml_text(&sanitized_p);
        let idx_str = (idx + 1).to_string();
        out.push_str("  <prompt index=\"");
        out.push_str(&idx_str);
        out.push_str("\">");
        out.push_str(&escaped_p);
        out.push_str("</prompt>\n");
    }
    out.push_str("</preserved_user_prompts>\n");
    (out, count)
}

pub(crate) fn build_turn_summary_text(turn_messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in turn_messages {
        let role_prefix = match msg.role {
            Role::User => "User: ",
            Role::Assistant => "Assistant: ",
            Role::Tool => "Tool: ",
            Role::System => "System: ",
        };
        out.push_str(role_prefix);
        let mut text_buf = String::new();
        let mut has_tainted_tool_result = false;
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => text_buf.push_str(t),
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    text_buf.push('[');
                    text_buf.push_str(name);
                    text_buf.push('(');
                    text_buf.push_str(arguments);
                    text_buf.push_str(")]");
                }
                ContentPart::ToolResult { output, .. } => {
                    if crate::quarantine::strip_outer_quarantine_tags(output).is_some() {
                        has_tainted_tool_result = true;
                    }
                    text_buf.push_str("[untrusted_observation: ");
                    text_buf.push_str(output);
                    text_buf.push(']');
                }
                ContentPart::Reasoning(_) => {}
            }
        }
        let sanitized_buf = crate::hardening::neutralize_chatml_delimiters(&text_buf);
        let collapsed_buf = sanitized_buf.replace('\n', "\\n").replace('\r', "\\r");
        let limit = if msg.role == Role::User {
            48
        } else {
            MAX_TOOL_RESULT_PREVIEW_CHARS
        };
        let truncated_buf = if collapsed_buf.len() > limit {
            let safe_end = match collapsed_buf
                .char_indices()
                .map(|(i, _)| i)
                .rfind(|&i| i <= limit)
                .as_ref()
            {
                Some(&val) => val,
                None => 0,
            };
            let mut s = collapsed_buf[..safe_end].to_owned();
            s.push_str("...");
            s
        } else {
            collapsed_buf
        };
        let post_neutralized = crate::hardening::neutralize_chatml_delimiters(&truncated_buf);
        if has_tainted_tool_result {
            out.push_str(TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN);
        }
        out.push_str(&escape_xml_text(&post_neutralized));
        if has_tainted_tool_result {
            out.push_str(TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE);
        }
        out.push_str("; ");
    }
    out
}

pub(crate) fn apply_summary_message(
    messages: &mut Vec<Message>,
    summary_text: &str,
    preserved_prompts_xml: &str,
    bookmarks_xml: &str,
) -> MessageId {
    let summary_id = MessageId::new(format!("{SUMMARY_MESSAGE_PREFIX}node"));
    let formatted = format!(
        "{SUMMARY_NODE_HEADER}{summary_text}{preserved_prompts_xml}{bookmarks_xml}{SUMMARY_NODE_FOOTER}"
    );
    let summary_msg = Message {
        id: summary_id.clone(),
        role: Role::System,
        content: vec![ContentPart::Text(formatted)],
        meta: MessageMeta::default(),
    };

    if let Some(existing_idx) = messages
        .iter()
        .position(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
    {
        if let Some(slot) = messages.get_mut(existing_idx) {
            *slot = summary_msg;
        }
    } else {
        let is_sys = messages.first().is_some_and(|m| m.role == Role::System);
        let insert_pos = usize::from(is_sys);
        messages.insert(insert_pos, summary_msg);
    }
    summary_id
}

fn extract_path_from_json_obj(val: &serde_json::Value) -> Option<&str> {
    val.get(ARG_PATH)
        .or_else(|| val.get(ARG_FILE_PATH))
        .or_else(|| val.get(ARG_TARGET_FILE))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

const ARG_PATCH_TEXT: &str = "patch";
const ARG_FROM_PATH: &str = "from";
const ARG_TO_PATH: &str = "to";
const ARG_SOURCE_PATH: &str = "source";
const ARG_DEST_PATH: &str = "destination";
const ARG_PATHS_LIST: &str = "paths";
const V4A_FILE_PREFIXES: &[&str] = &[
    "*** Update File:",
    "*** Add File:",
    "*** Delete File:",
    "*** Move to:",
];
const UNIFIED_DIFF_DEV_NULL: &str = "/dev/null";

fn extract_paths_from_patch_text(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for raw_line in patch.lines() {
        let line = raw_line.trim();
        let candidate = V4A_FILE_PREFIXES
            .iter()
            .find_map(|prefix| line.strip_prefix(prefix).map(str::trim))
            .or_else(|| {
                line.strip_prefix("+++ ")
                    .or_else(|| line.strip_prefix("--- "))
                    .map(|rest| {
                        let without_ts = rest.split('\t').next().unwrap_or(rest).trim();
                        without_ts
                            .strip_prefix("a/")
                            .or_else(|| without_ts.strip_prefix("b/"))
                            .unwrap_or(without_ts)
                    })
            });
        if let Some(clean) = candidate
            && !clean.is_empty()
            && clean != UNIFIED_DIFF_DEV_NULL
            && !paths.iter().any(|existing| existing == clean)
        {
            paths.push(clean.to_owned());
        }
    }
    paths
}

fn push_unique_preserved_file(
    files: &mut Vec<PreservedWorkspaceFile>,
    path: &str,
    op_kind: PreservedFileOp,
    call_ref: &str,
) {
    if let Some(existing) = files.iter_mut().find(|f| f.path == path && f.op == op_kind) {
        // Keep the latest ToolCallId so `read_observation` recalls the freshest revision.
        call_ref.clone_into(&mut existing.call_ref);
    } else {
        files.push(PreservedWorkspaceFile {
            path: path.to_owned(),
            op: op_kind,
            call_ref: call_ref.to_owned(),
        });
    }
}

/// Retains up to `max_files` workspace entries, strictly prioritizing mutations (`Write`/`Edit`/`Patch`)
/// over plain `Read` entries so modified artifacts survive tight compaction budgets.
#[must_use]
pub(crate) fn select_prioritized_workspace_files(
    files: &[PreservedWorkspaceFile],
    max_files: usize,
) -> Vec<PreservedWorkspaceFile> {
    if max_files == 0 || files.is_empty() {
        return Vec::new();
    }
    if files.len() <= max_files {
        return files.to_vec();
    }
    let mutations: Vec<&PreservedWorkspaceFile> =
        files.iter().filter(|f| f.op.is_mutation()).collect();
    let reads: Vec<&PreservedWorkspaceFile> =
        files.iter().filter(|f| !f.op.is_mutation()).collect();
    let mut kept = Vec::with_capacity(max_files);
    if mutations.len() >= max_files {
        let start = mutations.len().saturating_sub(max_files);
        if let Some(tail) = mutations.get(start..) {
            kept.extend(tail.iter().map(|f| (*f).clone()));
        }
        return kept;
    }
    let read_slots = max_files.saturating_sub(mutations.len());
    let read_start = reads.len().saturating_sub(read_slots);
    if let Some(tail_reads) = reads.get(read_start..) {
        kept.extend(tail_reads.iter().map(|f| (*f).clone()));
    }
    kept.extend(mutations.into_iter().cloned());
    kept
}

/// Extracts structured `<preserved_workspace_files>` and `<preserved_active_skills>` from evicted/compacted messages.
pub(crate) fn collect_preserved_workspace_files_and_skills(
    existing_files: &[PreservedWorkspaceFile],
    existing_skills: &[String],
    evicted_messages: &[Message],
    remaining_messages: &[Message],
) -> (Vec<PreservedWorkspaceFile>, Vec<String>) {
    let mut files = existing_files.to_vec();
    let mut skills = existing_skills.to_vec();

    for msg in evicted_messages.iter().chain(remaining_messages.iter()) {
        for part in &msg.content {
            if let ContentPart::ToolCall {
                id,
                name,
                arguments,
            } = part
            {
                if let Some(op_kind) = PreservedFileOp::from_tool_name(name.as_str()) {
                    match serde_json::from_str::<serde_json::Value>(arguments) {
                        Ok(val) => {
                            if let Some(path) = extract_path_from_json_obj(&val) {
                                push_unique_preserved_file(&mut files, path, op_kind, id.as_str());
                            }
                            for extra_key in
                                [ARG_FROM_PATH, ARG_TO_PATH, ARG_SOURCE_PATH, ARG_DEST_PATH]
                            {
                                if let Some(p) = val
                                    .get(extra_key)
                                    .and_then(serde_json::Value::as_str)
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                {
                                    push_unique_preserved_file(&mut files, p, op_kind, id.as_str());
                                }
                            }
                            if let Some(paths_arr) = val
                                .get(ARG_PATHS_LIST)
                                .and_then(serde_json::Value::as_array)
                            {
                                for item in paths_arr {
                                    if let Some(p) =
                                        item.as_str().map(str::trim).filter(|s| !s.is_empty())
                                    {
                                        push_unique_preserved_file(
                                            &mut files,
                                            p,
                                            op_kind,
                                            id.as_str(),
                                        );
                                    }
                                }
                            }
                            if let Some(patch_str) =
                                val.get(ARG_PATCH_TEXT).and_then(serde_json::Value::as_str)
                            {
                                for patched_path in extract_paths_from_patch_text(patch_str) {
                                    push_unique_preserved_file(
                                        &mut files,
                                        &patched_path,
                                        op_kind,
                                        id.as_str(),
                                    );
                                }
                            }
                            if let Some(edits) =
                                val.get(ARG_EDITS).and_then(serde_json::Value::as_array)
                            {
                                for edit_item in edits {
                                    if let Some(path) = extract_path_from_json_obj(edit_item) {
                                        push_unique_preserved_file(
                                            &mut files,
                                            path,
                                            op_kind,
                                            id.as_str(),
                                        );
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                ?err,
                                tool = %name,
                                "skipping non-JSON tool arguments during workspace file preservation"
                            );
                        }
                    }
                } else if name == TOOL_NAME_READ_SKILL || name == TOOL_NAME_DISCOVER_TOOLS {
                    match serde_json::from_str::<serde_json::Value>(arguments) {
                        Ok(val) => {
                            if let Some(skill_or_group) = val
                                .get(ARG_NAME)
                                .or_else(|| val.get(ARG_GROUP))
                                .or_else(|| val.get(ARG_SKILL))
                                .and_then(serde_json::Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                && !skills.iter().any(|s| s == skill_or_group)
                            {
                                skills.push(skill_or_group.to_owned());
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                ?err,
                                tool = %name,
                                "skipping non-JSON tool arguments during skill preservation"
                            );
                        }
                    }
                }
            }
        }
    }

    (files, skills)
}

pub(crate) fn format_workspace_files_and_skills(
    files: &[PreservedWorkspaceFile],
    skills: &[String],
) -> String {
    let mut xml = String::new();
    if !files.is_empty() {
        xml.push('\n');
        xml.push_str(TAG_PRESERVED_WORKSPACE_FILES_OPEN);
        xml.push('\n');
        for file in files {
            let safe_path = crate::hardening::escape_xml_attr(
                &crate::hardening::neutralize_chatml_delimiters(&file.path),
            );
            let safe_ref = crate::hardening::escape_xml_attr(
                &crate::hardening::neutralize_chatml_delimiters(&file.call_ref),
            );
            xml.push_str("  <file path=\"");
            xml.push_str(&safe_path);
            xml.push_str("\" op=\"");
            xml.push_str(file.op.as_str());
            xml.push_str("\" ref=\"");
            xml.push_str(&safe_ref);
            xml.push_str("\" />\n");
        }
        xml.push_str(TAG_PRESERVED_WORKSPACE_FILES_CLOSE);
        xml.push('\n');
    }
    if !skills.is_empty() {
        let joined_skills = skills.join(", ");
        let safe_skills = escape_xml_text(&crate::hardening::neutralize_chatml_delimiters(
            &joined_skills,
        ));
        xml.push('\n');
        xml.push_str(TAG_PRESERVED_ACTIVE_SKILLS_OPEN);
        xml.push_str(&safe_skills);
        xml.push_str(TAG_PRESERVED_ACTIVE_SKILLS_CLOSE);
        xml.push('\n');
    }
    xml
}

pub(crate) fn truncate_preview(summary: &str) -> String {
    let trimmed = summary.trim();
    if trimmed.len() > MAX_SUMMARY_PREVIEW_LEN {
        let safe_end = trimmed.floor_char_boundary(MAX_SUMMARY_PREVIEW_LEN);
        format!("{}...", &trimmed[..safe_end])
    } else {
        trimmed.to_owned()
    }
}

pub(crate) const fn validate_pinned_capacity(
    breakdown: &ContextBudgetBreakdown,
    tool_count: usize,
    available: u32,
) -> Result<(), ContextError> {
    let system_only = breakdown.system_tokens;
    let tools_only = breakdown.tools_tokens;
    if system_only.saturating_add(tools_only) >= available {
        return Err(ContextError::ContextExhausted {
            system_tokens: system_only,
            tools_tokens: tools_only,
            available_tokens: available,
            tool_count,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_earliest_summary_section_cut_detects_all_preserved_sections() {
        assert_eq!(
            find_earliest_summary_section_cut("Pure rolling summary prose."),
            None
        );

        let with_files_first = "Summary text\n<preserved_workspace_files>\n  <file path=\"src/lib.rs\" op=\"read\" ref=\"c1\" />\n</preserved_workspace_files>\n<preserved_user_prompts>\n</preserved_user_prompts>";
        let cut = find_earliest_summary_section_cut(with_files_first).expect("cut found");
        assert_eq!(&with_files_first[..cut], "Summary text");

        let with_skills_inline =
            "Summary text<preserved_active_skills>rust</preserved_active_skills>";
        let skill_cut =
            find_earliest_summary_section_cut(with_skills_inline).expect("skill cut found");
        assert_eq!(&with_skills_inline[..skill_cut], "Summary text");
    }
}
