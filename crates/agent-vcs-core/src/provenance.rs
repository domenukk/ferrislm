//! Structured multi-actor & script provenance (`VcsAttribution`, `VcsActorKind`),
//! configurable commit trailer encoding/parsing, and Histogram line-level blame calculation.

use serde::{Deserialize, Serialize};

use crate::diff_and_merge::{EditHunk, compute_histogram_edit_hunks};

/// Default commit trailer key for the actor classification (`VcsActorKind`).
pub const TRAILER_FLM_ACTOR_KIND: &str = "Flm-Actor-Kind";
/// Default commit trailer key for the stable agent or subagent identifier.
pub const TRAILER_FLM_AGENT_ID: &str = "Flm-Agent-Id";
/// Default commit trailer key for the human-readable agent role.
pub const TRAILER_FLM_AGENT_ROLE: &str = "Flm-Agent-Role";
/// Default commit trailer key for the conversation identifier.
pub const TRAILER_FLM_CONVERSATION_ID: &str = "Flm-Conversation-Id";
/// Default commit trailer key for the turn / message node identifier.
pub const TRAILER_FLM_TURN_ID: &str = "Flm-Turn-Id";
/// Default commit trailer key for the executed tool name.
pub const TRAILER_FLM_TOOL_NAME: &str = "Flm-Tool";
/// Default commit trailer key for the tool call identifier.
pub const TRAILER_FLM_TOOL_CALL_ID: &str = "Flm-Tool-Call-Id";
/// Default commit trailer key for the executed script or command line.
pub const TRAILER_FLM_SCRIPT_COMMAND: &str = "Flm-Script";

/// Project-neutral commit trailer key for the actor classification (`VcsActorKind`).
pub const TRAILER_AGENT_ACTOR_KIND: &str = "Agent-Actor-Kind";
/// Project-neutral commit trailer key for the stable agent or subagent identifier.
pub const TRAILER_AGENT_ID: &str = "Agent-Id";
/// Project-neutral commit trailer key for the human-readable agent role.
pub const TRAILER_AGENT_ROLE: &str = "Agent-Role";
/// Project-neutral commit trailer key for the conversation identifier.
pub const TRAILER_AGENT_CONVERSATION_ID: &str = "Agent-Conversation-Id";
/// Project-neutral commit trailer key for the turn / message node identifier.
pub const TRAILER_AGENT_TURN_ID: &str = "Agent-Turn-Id";
/// Project-neutral commit trailer key for the executed tool name.
pub const TRAILER_AGENT_TOOL_NAME: &str = "Agent-Tool";
/// Project-neutral commit trailer key for the tool call identifier.
pub const TRAILER_AGENT_TOOL_CALL_ID: &str = "Agent-Tool-Call-Id";
/// Project-neutral commit trailer key for the executed script or command line.
pub const TRAILER_AGENT_SCRIPT_COMMAND: &str = "Agent-Script";

/// Default agent identifier for out-of-band human or IDE edits detected prior to tool dispatch.
pub const EXTERNAL_USER_AGENT_ID: &str = "external-user";
/// Default role title for out-of-band human or IDE edits.
pub const EXTERNAL_USER_ROLE: &str = "External User / IDE";
/// Default email for out-of-band human or IDE edits in colocated Git commits.
pub const EXTERNAL_USER_EMAIL: &str = "user@workspace.local";
/// Default email domain used when synthesizing colocated Git author emails for agents/subagents.
pub const AGENT_AUTHOR_EMAIL_DOMAIN: &str = "ferrislm.ai";
/// Maximum number of characters retained in a single-line script/command summary trailer.
pub const MAX_SCRIPT_SUMMARY_CHARS: usize = 160;

/// Default header prefix used by [`VcsAttribution::append_trailers_with_prefix`] when `prefix` is blank.
pub const DEFAULT_TRAILER_PREFIX: &str = "Agent";

/// Default JSON argument keys inspected for shell/script command strings.
pub const DEFAULT_COMMAND_ARG_KEYS: &[&str] = &[
    "command",
    "cmd",
    "code",
    "script",
    "command_line",
    "instruction",
];

/// Default JSON argument keys inspected for target file paths.
pub const DEFAULT_PATH_ARG_KEYS: &[&str] = &["path", "file_path", "target_file"];

/// Classification of the actor that created or modified workspace files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VcsActorKind {
    /// Out-of-band human or external IDE edit captured by `begin_tool_step` pre-snapshot.
    ExternalUser,
    /// Primary conversational agent.
    PrimaryAgent,
    /// Isolated or delegated subagent (`spawn_subagent`).
    Subagent,
    /// Parallel `/batch` worktree execution unit.
    BatchUnit,
    /// Scheduled background or cron automation task.
    ScheduledTask,
    /// Internal VCS engine operation (genesis, algebraic merge, revert, checkout).
    System,
}

impl VcsActorKind {
    /// Canonical `snake_case` identifier string for commit trailers and queries.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ExternalUser => "external_user",
            Self::PrimaryAgent => "primary_agent",
            Self::Subagent => "subagent",
            Self::BatchUnit => "batch_unit",
            Self::ScheduledTask => "scheduled_task",
            Self::System => "system",
        }
    }

    /// Parses a [`VcsActorKind`] from its canonical `snake_case` trailer value.
    #[must_use]
    pub fn from_trailer_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "external_user" => Some(Self::ExternalUser),
            "primary_agent" => Some(Self::PrimaryAgent),
            "subagent" => Some(Self::Subagent),
            "batch_unit" => Some(Self::BatchUnit),
            "scheduled_task" => Some(Self::ScheduledTask),
            "system" => Some(Self::System),
            _ => None,
        }
    }
}

/// Strongly-typed attribution metadata stamped on VCS commits, operations, and diff summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsAttribution {
    /// Classification of the actor that performed the mutation.
    pub actor_kind: VcsActorKind,
    /// Stable identifier of the agent, subagent, or batch unit.
    pub agent_id: String,
    /// Human-readable role or title of the actor.
    pub agent_role: String,
    /// Conversation identifier, when executed within a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    /// Turn / message node identifier (`TurnId` / `MessageId`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Name of the tool that ran (`"edit_file"`, `"file_write"`, `"python"`, `"shell"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Unique tool call identifier (`ToolCallId`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Sanitized single-line command or script summary when a subprocess/script tool executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_or_command: Option<String>,
    /// UTC epoch timestamp (seconds) when the attribution was recorded.
    pub timestamp_epoch_secs: u64,
}

impl VcsAttribution {
    /// Constructs attribution for out-of-band human or IDE edits detected before tool execution.
    #[must_use]
    pub fn external_user() -> Self {
        Self {
            actor_kind: VcsActorKind::ExternalUser,
            agent_id: EXTERNAL_USER_AGENT_ID.to_owned(),
            agent_role: EXTERNAL_USER_ROLE.to_owned(),
            conversation_id: None,
            turn_id: None,
            tool_name: None,
            tool_call_id: None,
            script_or_command: None,
            timestamp_epoch_secs: now_epoch_secs(),
        }
    }

    /// Constructs attribution for a `/batch` subagent worktree unit.
    #[must_use]
    pub fn batch_unit(unit_id: &str, description: &str, verify_command: Option<&str>) -> Self {
        Self {
            actor_kind: VcsActorKind::BatchUnit,
            agent_id: format!("batch:{unit_id}"),
            agent_role: format!("Batch Unit ({unit_id})"),
            conversation_id: None,
            turn_id: None,
            tool_name: Some("batch_worktree".to_owned()),
            tool_call_id: Some(unit_id.to_owned()),
            script_or_command: verify_command
                .filter(|cmd| !cmd.trim().is_empty())
                .map(sanitize_single_line_script)
                .or_else(|| Some(sanitize_single_line_script(description))),
            timestamp_epoch_secs: now_epoch_secs(),
        }
    }

    /// Constructs attribution for a tool or script invocation, automatically extracting
    /// any command line or Python/shell script snippet from `tool_args`.
    #[must_use]
    pub fn from_tool_invocation(
        actor_kind: VcsActorKind,
        agent_id: impl Into<String>,
        agent_role: impl Into<String>,
        turn_scope: (Option<String>, Option<String>),
        tool_name: impl Into<String>,
        tool_call_id: impl Into<String>,
        tool_args: &serde_json::Value,
    ) -> Self {
        let (conversation_id, turn_id) = turn_scope;
        let tool_str = tool_name.into();
        let script_or_command = extract_script_or_command_from_args(&tool_str, tool_args);
        Self {
            actor_kind,
            agent_id: agent_id.into(),
            agent_role: agent_role.into(),
            conversation_id,
            turn_id,
            tool_name: Some(tool_str),
            tool_call_id: Some(tool_call_id.into()),
            script_or_command,
            timestamp_epoch_secs: now_epoch_secs(),
        }
    }

    /// Formats the author name for Jujutsu and colocated Git commits (`user.name`).
    #[must_use]
    pub fn git_author_name(&self) -> String {
        match &self.tool_name {
            Some(tool) => format!("{} [{}]", self.agent_role, tool),
            None => self.agent_role.clone(),
        }
    }

    /// Formats the author email using [`AGENT_AUTHOR_EMAIL_DOMAIN`].
    #[must_use]
    pub fn git_author_email(&self) -> String {
        self.git_author_email_with_domain(AGENT_AUTHOR_EMAIL_DOMAIN)
    }

    /// Formats the author email using a custom `email_domain`.
    #[must_use]
    pub fn git_author_email_with_domain(&self, email_domain: &str) -> String {
        if self.actor_kind == VcsActorKind::ExternalUser {
            return EXTERNAL_USER_EMAIL.to_owned();
        }
        let sanitized_id: String = self
            .agent_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let trimmed_id = sanitized_id.trim_matches(['-', '.', '_']);
        let local_part = if trimmed_id.chars().any(|c| c.is_ascii_alphanumeric()) {
            trimmed_id
        } else {
            "agent"
        };
        format!("{local_part}@{email_domain}")
    }

    /// Formats a rich commit description with `(added, modified, deleted)` file counts and trailers.
    #[must_use]
    pub fn format_commit_description_with_counts(
        &self,
        added: usize,
        modified: usize,
        deleted: usize,
    ) -> String {
        let action_label = match &self.tool_name {
            Some(tool) => format!("{}: {}", self.agent_id, tool),
            None => self.agent_id.clone(),
        };
        let mut out = format!("{action_label} (+{added} ~{modified} -{deleted} files)\n\n");
        self.append_trailers(&mut out);
        out
    }

    /// Appends structured commit trailers to `out` using a custom header prefix (e.g. `"Agent"` or `"Flm"`).
    pub fn append_trailers_with_prefix(&self, out: &mut String, prefix: &str) {
        let p = if prefix.trim().is_empty() {
            DEFAULT_TRAILER_PREFIX
        } else {
            prefix.trim()
        };
        out.push_str(p);
        out.push_str("-Actor-Kind: ");
        out.push_str(self.actor_kind.as_str());
        out.push('\n');
        if p == DEFAULT_TRAILER_PREFIX {
            out.push_str(TRAILER_AGENT_ID);
        } else {
            out.push_str(p);
            out.push_str("-Agent-Id");
        }
        out.push_str(": ");
        push_sanitized_trailer_value(out, &self.agent_id);
        out.push('\n');
        if p == DEFAULT_TRAILER_PREFIX {
            out.push_str(TRAILER_AGENT_ROLE);
        } else {
            out.push_str(p);
            out.push_str("-Agent-Role");
        }
        out.push_str(": ");
        push_sanitized_trailer_value(out, &self.agent_role);
        let conv_key = format!("{p}-Conversation-Id");
        let turn_key = format!("{p}-Turn-Id");
        let tool_key = format!("{p}-Tool");
        let call_key = format!("{p}-Tool-Call-Id");
        let script_key = format!("{p}-Script");
        append_opt_trailer(out, &conv_key, self.conversation_id.as_deref());
        append_opt_trailer(out, &turn_key, self.turn_id.as_deref());
        append_opt_trailer(out, &tool_key, self.tool_name.as_deref());
        append_opt_trailer(out, &call_key, self.tool_call_id.as_deref());
        append_opt_trailer(out, &script_key, self.script_or_command.as_deref());
    }

    /// Appends structured commit trailers to `out`.
    pub fn append_trailers(&self, out: &mut String) {
        self.append_trailers_with_prefix(out, "Flm");
    }

    /// Parses [`VcsAttribution`] from commit message trailers (`Flm-*`, `Agent-*`, or custom `<Prefix>-*`) if present.
    #[must_use]
    pub fn parse_from_commit_message(message: &str, timestamp_epoch_secs: u64) -> Option<Self> {
        let mut actor_kind = None;
        let mut agent_id = None;
        let mut agent_role = None;
        let mut conversation_id = None;
        let mut turn_id = None;
        let mut tool_name = None;
        let mut tool_call_id = None;
        let mut script_or_command = None;

        for line in message.lines() {
            let Some((k, v)) = line.split_once(": ") else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            if key == TRAILER_FLM_ACTOR_KIND
                || key == TRAILER_AGENT_ACTOR_KIND
                || key.ends_with("-Actor-Kind")
            {
                actor_kind = VcsActorKind::from_trailer_str(val);
            } else if key == TRAILER_FLM_AGENT_ID
                || key == TRAILER_AGENT_ID
                || key.ends_with("-Agent-Id")
            {
                agent_id = Some(val.to_owned());
            } else if key == TRAILER_FLM_AGENT_ROLE
                || key == TRAILER_AGENT_ROLE
                || key.ends_with("-Agent-Role")
            {
                agent_role = Some(val.to_owned());
            } else if key == TRAILER_FLM_CONVERSATION_ID
                || key == TRAILER_AGENT_CONVERSATION_ID
                || key.ends_with("-Conversation-Id")
            {
                conversation_id = Some(val.to_owned());
            } else if key == TRAILER_FLM_TURN_ID
                || key == TRAILER_AGENT_TURN_ID
                || key.ends_with("-Turn-Id")
            {
                turn_id = Some(val.to_owned());
            } else if key == TRAILER_FLM_TOOL_NAME
                || key == TRAILER_AGENT_TOOL_NAME
                || key.ends_with("-Tool")
            {
                tool_name = Some(val.to_owned());
            } else if key == TRAILER_FLM_TOOL_CALL_ID
                || key == TRAILER_AGENT_TOOL_CALL_ID
                || key.ends_with("-Tool-Call-Id")
            {
                tool_call_id = Some(val.to_owned());
            } else if key == TRAILER_FLM_SCRIPT_COMMAND
                || key == TRAILER_AGENT_SCRIPT_COMMAND
                || key.ends_with("-Script")
            {
                script_or_command = Some(val.to_owned());
            }
        }
        Some(Self {
            actor_kind: actor_kind?,
            agent_id: agent_id?,
            agent_role: agent_role.unwrap_or_else(|| "Agent".to_owned()),
            conversation_id,
            turn_id,
            tool_name,
            tool_call_id,
            script_or_command,
            timestamp_epoch_secs,
        })
    }
}

fn push_sanitized_trailer_value(out: &mut String, val: &str) {
    for ch in val.chars() {
        if ch != '\r' && ch != '\n' {
            out.push(ch);
        }
    }
}

fn append_opt_trailer(out: &mut String, key: &str, value: Option<&str>) {
    if let Some(val) = value {
        out.push('\n');
        out.push_str(key);
        out.push_str(": ");
        push_sanitized_trailer_value(out, val);
    }
}

/// Extracts a concise single-line command or script preview from structured tool JSON arguments.
#[must_use]
pub fn extract_script_or_command_from_args(
    tool_name: &str,
    args: &serde_json::Value,
) -> Option<String> {
    extract_script_or_command_with_keys(
        tool_name,
        args,
        DEFAULT_COMMAND_ARG_KEYS,
        DEFAULT_PATH_ARG_KEYS,
    )
}

/// Extracts a command or path summary from `args` using custom `command_keys` and `path_keys`.
#[must_use]
pub fn extract_script_or_command_with_keys(
    tool_name: &str,
    args: &serde_json::Value,
    command_keys: &[&str],
    path_keys: &[&str],
) -> Option<String> {
    let obj = args.as_object()?;
    for &key in command_keys {
        if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(sanitize_single_line_script(trimmed));
            }
        }
    }
    for &path_key in path_keys {
        if let Some(path) = obj.get(path_key).and_then(serde_json::Value::as_str) {
            return Some(sanitize_single_line_script(&format!("{tool_name} {path}")));
        }
    }
    None
}

/// Sanitizes a multiline script or shell command into a bounded single-line commit trailer value.
#[must_use]
pub fn sanitize_single_line_script(raw: &str) -> String {
    let collapsed: String = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ; ");
    if collapsed.chars().count() <= MAX_SCRIPT_SUMMARY_CHARS {
        collapsed
    } else {
        let prefix: String = collapsed.chars().take(MAX_SCRIPT_SUMMARY_CHARS).collect();
        format!("{prefix}...")
    }
}

/// Snapshot of a single file at a commit along a chronological revision chain for blame computation.
#[derive(Debug, Clone)]
pub struct BlameRevisionSlice<'a, Cid, Chid> {
    /// Commit identifier.
    pub commit_id: Cid,
    /// Logical change identifier.
    pub change_id: Chid,
    /// Actor/tool attribution for this revision.
    pub attribution: Option<VcsAttribution>,
    /// File text content at this revision (`None` if the file did not exist yet).
    pub text: Option<&'a str>,
}

/// Generic line-level blame entry mapping a 1-indexed line to the commit and [`VcsAttribution`] that wrote it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenericLineBlame<Cid, Chid> {
    /// 1-indexed line number in the file.
    pub line_number: usize,
    /// Exact text of the line (without trailing newline).
    pub line_content: String,
    /// Commit ID that last introduced or modified this line.
    pub commit_id: Cid,
    /// Logical `ChangeId` of the commit that introduced this line.
    pub change_id: Chid,
    /// Attribution of the agent, subagent, script, or user that wrote this line.
    pub attribution: Option<VcsAttribution>,
}

/// Computes 1-indexed line blame across a chronological sequence of [`BlameRevisionSlice`]s.
///
/// Uses Histogram diff hunk alignment so lines that shift up/down due to earlier insertions
/// retain their original commit and [`VcsAttribution`].
#[must_use]
pub fn compute_histogram_line_blame<Cid: Clone, Chid: Clone>(
    revisions: &[BlameRevisionSlice<'_, Cid, Chid>],
) -> Vec<GenericLineBlame<Cid, Chid>> {
    let Some(latest) = revisions.last() else {
        return Vec::new();
    };
    let Some(final_text) = latest.text else {
        return Vec::new();
    };
    let final_lines: Vec<&str> = final_text.lines().collect();
    if final_lines.is_empty() {
        return Vec::new();
    }

    let mut current_owners: Vec<(Cid, Chid, Option<VcsAttribution>)> = Vec::new();
    let mut prev_lines: Vec<&str> = Vec::new();
    for rev in revisions {
        let cur_lines: Vec<&str> = rev.text.map_or_else(Vec::new, |t| t.lines().collect());
        current_owners =
            advance_blame_owners_for_revision(&prev_lines, &cur_lines, &current_owners, rev);
        prev_lines = cur_lines;
    }

    final_lines
        .into_iter()
        .enumerate()
        .map(|(idx, line)| {
            let (commit_id, change_id, attribution) =
                current_owners.get(idx).cloned().unwrap_or_else(|| {
                    (
                        latest.commit_id.clone(),
                        latest.change_id.clone(),
                        latest.attribution.clone(),
                    )
                });
            GenericLineBlame {
                line_number: idx + 1,
                line_content: line.to_owned(),
                commit_id,
                change_id,
                attribution,
            }
        })
        .collect()
}

fn advance_blame_owners_for_revision<Cid: Clone, Chid: Clone>(
    prev_lines: &[&str],
    cur_lines: &[&str],
    current_owners: &[(Cid, Chid, Option<VcsAttribution>)],
    rev: &BlameRevisionSlice<'_, Cid, Chid>,
) -> Vec<(Cid, Chid, Option<VcsAttribution>)> {
    let hunks = compute_histogram_edit_hunks(prev_lines, cur_lines);
    let mut next_owners = Vec::with_capacity(cur_lines.len());
    for hunk in hunks {
        match hunk {
            EditHunk::Equal { base_idx, .. } => {
                if let Some(owner) = current_owners.get(base_idx).cloned() {
                    next_owners.push(owner);
                } else {
                    next_owners.push((
                        rev.commit_id.clone(),
                        rev.change_id.clone(),
                        rev.attribution.clone(),
                    ));
                }
            }
            EditHunk::Replace { replacement, .. } => {
                for _ in replacement {
                    next_owners.push((
                        rev.commit_id.clone(),
                        rev.change_id.clone(),
                        rev.attribution.clone(),
                    ));
                }
            }
        }
    }
    next_owners
}

#[inline]
fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trailers_agent_id_and_newline_sanitization() {
        let attr = VcsAttribution {
            actor_kind: VcsActorKind::PrimaryAgent,
            agent_id: "agent-01\nInjected-Header: bad".to_owned(),
            agent_role: "Lead\r\nAuditor".to_owned(),
            conversation_id: Some("conv-1\nFake: 1".to_owned()),
            turn_id: Some("turn-2\r\nFake: 2".to_owned()),
            tool_name: Some("edit_file\n".to_owned()),
            tool_call_id: Some("call-3\r".to_owned()),
            script_or_command: Some("echo hi\necho bye".to_owned()),
            timestamp_epoch_secs: 1_760_000_000,
        };
        let mut out = String::new();
        attr.append_trailers_with_prefix(&mut out, "Agent");
        assert!(out.contains("Agent-Id: agent-01Injected-Header: bad\n"));
        assert!(out.contains("Agent-Role: LeadAuditor\n"));
        assert!(!out.contains("Agent-Agent-Id"));
        assert!(!out.contains("Agent-Agent-Role"));
        assert_eq!(out.lines().count(), 8);

        let args = serde_json::json!({ "path": "src/main.rs\ninjected" });
        let extracted = extract_script_or_command_from_args("edit_file", &args);
        assert_eq!(
            extracted.as_deref(),
            Some("edit_file src/main.rs ; injected")
        );
    }

    #[test]
    fn test_git_author_email_with_domain_edge_cases() {
        let mut attr = VcsAttribution::external_user();
        assert_eq!(
            attr.git_author_email_with_domain("custom.dev"),
            EXTERNAL_USER_EMAIL
        );

        attr.actor_kind = VcsActorKind::Subagent;
        attr.agent_id = "---...___".to_owned();
        assert_eq!(
            attr.git_author_email_with_domain("custom.dev"),
            "agent@custom.dev"
        );

        attr.agent_id = "-.Worker_42.-".to_owned();
        assert_eq!(
            attr.git_author_email_with_domain("custom.dev"),
            "worker_42@custom.dev"
        );
    }

    #[test]
    fn test_compute_histogram_line_blame_preserves_shifted_line_ownership() {
        let rev1_attr = VcsAttribution {
            actor_kind: VcsActorKind::ExternalUser,
            agent_id: "user".to_owned(),
            agent_role: "User".to_owned(),
            conversation_id: None,
            turn_id: None,
            tool_name: None,
            tool_call_id: None,
            script_or_command: None,
            timestamp_epoch_secs: 100,
        };
        let rev2_attr = VcsAttribution {
            actor_kind: VcsActorKind::PrimaryAgent,
            agent_id: "agent-1".to_owned(),
            agent_role: "Agent".to_owned(),
            conversation_id: None,
            turn_id: None,
            tool_name: Some("edit_file".to_owned()),
            tool_call_id: None,
            script_or_command: None,
            timestamp_epoch_secs: 200,
        };
        let slices = [
            BlameRevisionSlice {
                commit_id: "c1",
                change_id: "ch1",
                attribution: Some(rev1_attr),
                text: Some("fn a() {}\nfn b() {}\n"),
            },
            BlameRevisionSlice {
                commit_id: "c2",
                change_id: "ch2",
                attribution: Some(rev2_attr),
                text: Some("// header\nfn a() {}\nfn b() {}\n"),
            },
        ];
        let blame = compute_histogram_line_blame(&slices);
        assert_eq!(blame.len(), 3);
        assert_eq!(blame.first().map(|b| b.commit_id), Some("c2"));
        assert_eq!(blame.get(1).map(|b| b.commit_id), Some("c1"));
        assert_eq!(blame.get(2).map(|b| b.commit_id), Some("c1"));
    }
}
