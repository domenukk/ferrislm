//! Terminal security approval and diff rendering for interactive agent sessions (`L70.B.2`).

use std::{
    collections::HashSet,
    fmt,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use flm_agent::{ApprovalFuture, ApprovalProvider, ParsedToolCall, Permission};
use flm_config::compute_unified_diff;
use serde::{Deserialize, Serialize};

use crate::cmd::turn_driver::read_stdin_line;

/// ANSI header for security approval prompts.
pub const APPROVAL_HEADER: &str = "\n\x1b[33;1m⚠️  SECURITY APPROVAL REQUIRED\x1b[0m\n";
/// Suffix text for confirmation prompt offering multi-scope decisions.
pub const APPROVAL_PROMPT_SUFFIX: &str = concat!(
    "",
    "\n[y] Allow once  [s] Allow for session  [a] Always allow path/prefix  [n] Deny  [e] Edit\nDecision [y/s/a/n/e]: "
);

const CMD_ALLOW_ONCE_SHORT: &str = "y";
const CMD_ALLOW_ONCE_LONG: &str = "yes";
const CMD_ALLOW_ONCE_ALT: &str = "once";
const CMD_ALLOW_SESSION_SHORT: &str = "s";
const CMD_ALLOW_SESSION_LONG: &str = "session";
const CMD_ALLOW_SESSION_ALT: &str = "conversation";
const CMD_ALLOW_ALWAYS_SHORT: &str = "a";
const CMD_ALLOW_ALWAYS_LONG: &str = "always";
const CMD_ALLOW_ALWAYS_PREFIX: &str = "prefix";
const CMD_ALLOW_ALWAYS_PATH: &str = "path";
const CMD_EDIT_SHORT: &str = "e";
const CMD_EDIT_LONG: &str = "edit";

/// Multi-scope user decision at an interactive security approval prompt (`TODO L70.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerminalApprovalDecision {
    /// Allow this single execution only (`[y]`).
    AllowOnce,
    /// Allow this tool for the remainder of the session/conversation (`[s]`).
    AllowConversation,
    /// Always allow this specific path or directory prefix (`[a]`).
    AllowPathAlways,
    /// Deny tool execution (`[n]`).
    Deny,
    /// Reject with interactive edit feedback or revision instructions (`[e]`).
    Edit,
}

impl TerminalApprovalDecision {
    /// Canonical alias for always allowing path or prefix (`[a]`).
    pub const ALLOW_ALWAYS: Self = Self::AllowPathAlways;
    /// Canonical alias for prefix allowance.
    pub const ALLOW_PREFIX_ALWAYS: Self = Self::AllowPathAlways;
    /// Canonical alias for session allowance (`[s]`).
    pub const ALLOW_SESSION: Self = Self::AllowConversation;
}

impl From<TerminalApprovalDecision> for flm_chat::ApprovalDecision {
    fn from(decision: TerminalApprovalDecision) -> Self {
        match decision {
            TerminalApprovalDecision::AllowOnce => Self::AllowOnce,
            TerminalApprovalDecision::AllowConversation
            | TerminalApprovalDecision::AllowPathAlways => Self::AllowConversation,
            TerminalApprovalDecision::Deny | TerminalApprovalDecision::Edit => Self::Deny,
        }
    }
}

/// Renders a unified diff with ANSI terminal colors for modified lines.
#[must_use]
pub fn colorize_unified_diff(diff: &str) -> String {
    let mut out = String::with_capacity(diff.len().saturating_mul(2));
    for line in diff.lines() {
        if line.starts_with("+++") || line.starts_with("---") {
            out.push_str("\x1b[1m");
            out.push_str(line);
            out.push_str("\x1b[0m\n");
        } else if line.starts_with("@@") {
            out.push_str("\x1b[36m");
            out.push_str(line);
            out.push_str("\x1b[0m\n");
        } else if line.starts_with('+') {
            out.push_str("\x1b[32m");
            out.push_str(line);
            out.push_str("\x1b[0m\n");
        } else if line.starts_with('-') {
            out.push_str("\x1b[31m");
            out.push_str(line);
            out.push_str("\x1b[0m\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Computes a colored unified diff preview for filesystem modification tools (`write_file`/`edit_file`).
#[must_use]
pub fn render_tool_diff(name: &str, args: &serde_json::Value) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    if lower == "write_file" || lower == "file_write" {
        let path = args.get("path").and_then(serde_json::Value::as_str)?;
        let new_content = args
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let append = args
            .get("append")
            .and_then(serde_json::Value::as_bool)
            .is_some_and(|v| v);

        let old_content = std::fs::read_to_string(path).unwrap_or_else(|err| {
            tracing::debug!(error = %err, path, "Could not read existing file for write diff preview");
            String::new()
        });
        let target_content = if append {
            format!("{old_content}{new_content}")
        } else {
            new_content.to_owned()
        };

        let raw_diff = compute_unified_diff(path, &old_content, &target_content);
        Some(colorize_unified_diff(&raw_diff))
    } else if lower == "edit_file" || lower == "edit" {
        let path = args.get("path").and_then(|p| p.as_str())?;
        let old_str = args
            .get("old_str")
            .or_else(|| args.get("target_content"))
            .and_then(|s| s.as_str())
            .unwrap_or("");
        let new_str = args
            .get("new_str")
            .or_else(|| args.get("replacement_content"))
            .and_then(|s| s.as_str())
            .unwrap_or("");

        let existing = std::fs::read_to_string(path).unwrap_or_else(|err| {
            tracing::debug!(error = %err, path, "Could not read existing file for edit diff preview");
            String::new()
        });
        let (old_text, new_text) = if existing.contains(old_str) && !old_str.is_empty() {
            let replaced = existing.replacen(old_str, new_str, 1);
            (existing, replaced)
        } else {
            (old_str.to_owned(), new_str.to_owned())
        };

        let raw_diff = compute_unified_diff(path, &old_text, &new_text);
        Some(colorize_unified_diff(&raw_diff))
    } else {
        None
    }
}

/// Formats a security approval prompt for terminal display, embedding unified diffs for file edits.
#[must_use]
pub fn render_approval_prompt(name: &str, permission: &Permission, args: &str) -> String {
    let diff_preview = match serde_json::from_str::<serde_json::Value>(args) {
        Ok(v) => render_tool_diff(name, &v).map_or_else(String::new, |diff| {
            format!("\n  Proposed Changes (diff):\n{diff}")
        }),
        Err(err) => {
            tracing::debug!(error = %err, tool = name, "Approval arguments are not valid JSON; skipping diff preview");
            String::new()
        }
    };

    format!(
        "{APPROVAL_HEADER}  Tool:       \x1b[1m{name}\x1b[0m\n  Permission: \x1b[31m{permission}\x1b[0m\n  Arguments:  {args}{diff_preview}\n{APPROVAL_PROMPT_SUFFIX}"
    )
}

/// Parses a terminal approval response into a strongly-typed multi-scope decision.
#[must_use]
pub fn parse_terminal_approval_decision(input: &str) -> TerminalApprovalDecision {
    let trimmed = input.trim();
    if trimmed.eq_ignore_ascii_case(CMD_ALLOW_ONCE_SHORT)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_ONCE_LONG)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_ONCE_ALT)
    {
        TerminalApprovalDecision::AllowOnce
    } else if trimmed.eq_ignore_ascii_case(CMD_ALLOW_SESSION_SHORT)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_SESSION_LONG)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_SESSION_ALT)
    {
        TerminalApprovalDecision::AllowConversation
    } else if trimmed.eq_ignore_ascii_case(CMD_ALLOW_ALWAYS_SHORT)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_ALWAYS_LONG)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_ALWAYS_PREFIX)
        || trimmed.eq_ignore_ascii_case(CMD_ALLOW_ALWAYS_PATH)
    {
        TerminalApprovalDecision::AllowPathAlways
    } else if trimmed.eq_ignore_ascii_case(CMD_EDIT_SHORT)
        || trimmed.eq_ignore_ascii_case(CMD_EDIT_LONG)
    {
        TerminalApprovalDecision::Edit
    } else {
        TerminalApprovalDecision::Deny
    }
}

/// Parses user response to an approval prompt into a boolean decision.
#[must_use]
pub fn parse_approval_response(input: &str) -> bool {
    matches!(
        parse_terminal_approval_decision(input),
        TerminalApprovalDecision::AllowOnce
            | TerminalApprovalDecision::AllowConversation
            | TerminalApprovalDecision::AllowPathAlways
    )
}

pub(crate) fn extract_target_path(args: &serde_json::Value) -> Option<PathBuf> {
    args.get("path")
        .or_else(|| args.get("file_path"))
        .and_then(|p| p.as_str())
        .map(PathBuf::from)
}

/// Terminal interactive approval provider prompting user on stdin/stdout with multi-scope caching.
#[derive(Clone, Default)]
pub struct TerminalApprovalProvider {
    session_allowed_tools: Arc<RwLock<HashSet<String>>>,
    allowed_paths: Arc<RwLock<HashSet<PathBuf>>>,
    allowed_prefixes: Arc<RwLock<Vec<PathBuf>>>,
    custom_reader: Option<Arc<dyn Fn() -> Option<String> + Send + Sync>>,
}

impl fmt::Debug for TerminalApprovalProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tools = self.session_allowed_tools.read().map_or_else(
            |err| {
                tracing::warn!(error = %err, "TerminalApprovalProvider session_allowed_tools lock poisoned");
                HashSet::new()
            },
            |g| g.clone(),
        );
        let paths = self.allowed_paths.read().map_or_else(
            |err| {
                tracing::warn!(error = %err, "TerminalApprovalProvider allowed_paths lock poisoned");
                HashSet::new()
            },
            |g| g.clone(),
        );
        let prefixes = self.allowed_prefixes.read().map_or_else(
            |err| {
                tracing::warn!(error = %err, "TerminalApprovalProvider allowed_prefixes lock poisoned");
                Vec::new()
            },
            |g| g.clone(),
        );
        f.debug_struct("TerminalApprovalProvider")
            .field("session_allowed_tools", &tools)
            .field("allowed_paths", &paths)
            .field("allowed_prefixes", &prefixes)
            .finish_non_exhaustive()
    }
}

impl TerminalApprovalProvider {
    /// Creates a default terminal approval provider.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a provider with a simulated input reader (primarily for testing).
    #[must_use]
    pub fn with_input_reader<F>(reader: F) -> Self
    where
        F: Fn() -> Option<String> + Send + Sync + 'static,
    {
        Self {
            session_allowed_tools: Arc::new(RwLock::new(HashSet::new())),
            allowed_paths: Arc::new(RwLock::new(HashSet::new())),
            allowed_prefixes: Arc::new(RwLock::new(Vec::new())),
            custom_reader: Some(Arc::new(reader)),
        }
    }

    /// Returns true if `tool_name` has been granted session-wide approval.
    #[must_use]
    pub fn has_session_grant(&self, tool_name: &str) -> bool {
        match self.session_allowed_tools.read() {
            Ok(guard) => guard.contains(tool_name),
            Err(err) => {
                tracing::warn!(error = %err, "TerminalApprovalProvider session_allowed_tools lock poisoned");
                false
            }
        }
    }

    /// Grants session-wide approval for `tool_name`.
    pub fn grant_session(&self, tool_name: impl Into<String>) {
        match self.session_allowed_tools.write() {
            Ok(mut guard) => {
                guard.insert(tool_name.into());
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to record session grant due to poisoned lock");
            }
        }
    }

    /// Grants persistent/prefix approval for `path`.
    pub fn grant_path_prefix(&self, path: impl Into<PathBuf>) {
        let p = path.into();
        match self.allowed_paths.write() {
            Ok(mut guard) => {
                guard.insert(p.clone());
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to record allowed path due to poisoned lock");
            }
        }
        match self.allowed_prefixes.write() {
            Ok(mut guard) => {
                guard.push(p);
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to record allowed prefix due to poisoned lock");
            }
        }
    }

    /// Checks whether `path` is covered by persistent or prefix approvals.
    #[must_use]
    pub fn is_path_allowed(&self, path: &Path) -> bool {
        let path_match = match self.allowed_paths.read() {
            Ok(guard) => guard.contains(path),
            Err(err) => {
                tracing::warn!(error = %err, "TerminalApprovalProvider allowed_paths lock poisoned");
                false
            }
        };
        if path_match {
            return true;
        }
        match self.allowed_prefixes.read() {
            Ok(guard) => guard.iter().any(|prefix| path.starts_with(prefix)),
            Err(err) => {
                tracing::warn!(error = %err, "TerminalApprovalProvider allowed_prefixes lock poisoned");
                false
            }
        }
    }
}

impl ApprovalProvider for TerminalApprovalProvider {
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        let name = tool_call.name.clone();
        let args = tool_call.arguments.clone();
        let provider = self.clone();

        Box::pin(async move {
            if provider.has_session_grant(&name) {
                tracing::debug!(tool = %name, "auto-approving from session cache");
                return true;
            }

            if let Some(target_path) = extract_target_path(&args)
                && provider.is_path_allowed(&target_path)
            {
                tracing::debug!(tool = %name, path = %target_path.display(), "auto-approving from path/prefix cache");
                return true;
            }

            let prompt = render_approval_prompt(&name, &permission, &args.to_string());
            crate::out_print!("{prompt}");
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout for approval prompt: {e}");
            }

            let line = if let Some(ref reader) = provider.custom_reader {
                reader().unwrap_or_else(String::new)
            } else {
                read_stdin_line().await.unwrap_or_else(String::new)
            };

            let decision = parse_terminal_approval_decision(&line);
            match decision {
                TerminalApprovalDecision::AllowOnce => true,
                TerminalApprovalDecision::AllowConversation => {
                    provider.grant_session(&name);
                    true
                }
                TerminalApprovalDecision::AllowPathAlways => {
                    if let Some(path) = extract_target_path(&args) {
                        provider.grant_path_prefix(path);
                    } else {
                        provider.grant_session(&name);
                    }
                    true
                }
                TerminalApprovalDecision::Deny | TerminalApprovalDecision::Edit => false,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[tokio::test]
    async fn test_allow_path_always_grants_path_only_without_session_blanket_grant() {
        let prompt_count = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&prompt_count);
        let provider = TerminalApprovalProvider::with_input_reader(move || {
            let call_idx = counter_clone.fetch_add(1, Ordering::SeqCst);
            if call_idx == 0 {
                Some("a".to_owned())
            } else {
                Some("n".to_owned())
            }
        });

        let allowed_call = ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_1"),
            index: 0,
            name: "write_file".to_owned(),
            arguments_raw: String::new(),
            arguments: serde_json::json!({
                "path": "/workspace/allowed/notes.txt",
                "content": "ok"
            }),
            was_repaired: false,
        };
        let first_approved = provider
            .request_approval(&allowed_call, Permission::WriteLocal)
            .await;
        assert!(first_approved);
        assert_eq!(prompt_count.load(Ordering::SeqCst), 1);
        assert!(
            !provider.has_session_grant("write_file"),
            "AllowPathAlways with a target path must not grant blanket session approval"
        );
        assert!(provider.is_path_allowed(Path::new("/workspace/allowed/notes.txt")));

        let repeat_approved = provider
            .request_approval(&allowed_call, Permission::WriteLocal)
            .await;
        assert!(repeat_approved);
        assert_eq!(
            prompt_count.load(Ordering::SeqCst),
            1,
            "same path must be auto-approved from path cache without prompting"
        );

        let other_path_call = ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_2"),
            index: 1,
            name: "write_file".to_owned(),
            arguments_raw: String::new(),
            arguments: serde_json::json!({
                "path": "/workspace/restricted/secret.txt",
                "content": "nope"
            }),
            was_repaired: false,
        };
        let other_approved = provider
            .request_approval(&other_path_call, Permission::WriteLocal)
            .await;
        assert!(
            !other_approved,
            "different path must still require approval and respect reader denial"
        );
        assert_eq!(prompt_count.load(Ordering::SeqCst), 2);
    }
}
