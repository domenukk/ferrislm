#![forbid(unsafe_code)]
//! User & Project Custom Markdown Slash Command Templates (`.flm/commands/*.md` &
//! `.opencode/command/*.md`) (`L130.C.1`).
//!
//! Supports:
//! 1. YAML frontmatter (`description`, `agent`, `model`, `subtask: true|false`).
//! 2. Full argument (`$ARGUMENTS`) and positional (`$1`..`$9`) parameter expansion.
//! 3. Workspace-contained `@file` attachment resolution and inline `<attached_file>` injection.
//! 4. Policy-gated `` !`cmd` `` shell output interpolation enforced by [`CommandSafetyPolicy`].

use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    process::Command,
};

use flm_agent::{Decision, Permission, Policy, ToolName};
use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Maximum number of positional parameters (`$1`..`$9`) expanded in a custom Markdown command template.
pub const MAX_POSITIONAL_ARGS: usize = 9;

/// Hard-denied destructive shell substrings blocked unconditionally by [`CommandSafetyPolicy`].
pub const FORBIDDEN_SHELL_PATTERNS: &[&str] = &[
    "rm -rf /",
    "rm -rf /*",
    "mkfs.",
    "dd if=",
    ":(){:|:&};:",
    "git reset --hard",
    "git push --force",
    "git clean -fdx",
    "chmod -R 777 /",
];

/// Shell chaining and command-substitution operators rejected in `` !`cmd` `` interpolations.
pub const SHELL_CHAINING_OPERATORS: &[&str] = &[";", "&&", "||", "|", "`", "$(", "\n", "\r"];

/// Origin layer of a discovered custom Markdown slash command template (`L130.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomCommandSourceKind {
    /// Global user-level `.opencode/command/*.md` (`lowest precedence`).
    UserOpenCode,
    /// Global user-level `.flm/commands/*.md`.
    UserFlm,
    /// Project-level `.opencode/command/*.md`.
    ProjectOpenCode,
    /// Project-level `.flm/commands/*.md` (`highest precedence`).
    ProjectFlm,
}

impl CustomCommandSourceKind {
    /// Numeric priority rank (`4` = highest precedence `ProjectFlm`, `1` = lowest `UserOpenCode`).
    #[must_use]
    pub const fn precedence_rank(self) -> u8 {
        match self {
            Self::UserOpenCode => 1,
            Self::UserFlm => 2,
            Self::ProjectOpenCode => 3,
            Self::ProjectFlm => 4,
        }
    }
}

/// Parsed YAML frontmatter header from a `.flm/commands/*.md` or `.opencode/command/*.md` file (`L130.C.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomCommandFrontmatter {
    /// Human-readable command description displayed in `/help` and `/` completion popups.
    pub description: Option<String>,
    /// Target agent profile (`"build"`, `"plan"`, `"explore"`, `"verify"`, etc.).
    pub agent: Option<String>,
    /// Optional model override identifier (`"anthropic/claude-sonnet-4-5"`, `"fast"`, etc.).
    pub model: Option<String>,
    /// Whether this command should be dispatched inside an isolated child subtask (`subtask: true`).
    #[serde(default)]
    pub subtask: bool,
}

/// Loaded custom Markdown slash command template definition (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomMarkdownCommandTemplate {
    /// Canonical slash command name without leading slash (e.g. `"review-pr"` for `/review-pr`).
    pub name: String,
    /// Source layer where the Markdown file was discovered.
    pub source_kind: CustomCommandSourceKind,
    /// Absolute or workspace-relative path to the `.md` template file.
    pub source_path: PathBuf,
    /// Parsed YAML frontmatter metadata.
    pub frontmatter: CustomCommandFrontmatter,
    /// Markdown body template after stripping the leading `--- ... ---` frontmatter block.
    pub body_template: String,
}

/// Resolved `@file` attachment referenced inside a custom Markdown command (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomCommandFileAttachment {
    /// Original `@path/to/file` mention token.
    pub reference_token: String,
    /// Normalized workspace-relative path.
    pub relative_path: String,
    /// Canonicalized host path inside `workspace_root`.
    pub resolved_path: PathBuf,
    /// UTF-8 file contents injected into the expanded command prompt.
    pub content: String,
    /// File size in bytes.
    pub size_bytes: usize,
}

/// Record of an executed `` !`cmd` `` shell output interpolation step (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellInterpolationRecord {
    /// Raw shell command string inside `` !`...` ``.
    pub command: String,
    /// Captured and trimmed `stdout`.
    pub stdout: String,
    /// Process exit code (`0` on success).
    pub exit_code: i32,
}

/// Safety policy governing `` !`cmd` `` shell command interpolation in custom Markdown templates (`L130.C.1`).
#[derive(Debug, Clone)]
pub struct CommandSafetyPolicy {
    /// Whether `` !`cmd` `` shell interpolation is enabled at all.
    pub allow_shell_interpolation: bool,
    /// Optional explicit prefix allowlist (when non-empty, only commands starting with an allowed prefix may run).
    pub allowed_command_prefixes: Vec<String>,
    /// Explicit command prefix denylist checked in addition to [`FORBIDDEN_SHELL_PATTERNS`].
    pub denied_command_prefixes: Vec<String>,
    /// Underlying [`flm_agent::Policy`] used to evaluate `shell` tool permissions.
    pub agent_policy: Option<Policy>,
}

impl Default for CommandSafetyPolicy {
    fn default() -> Self {
        Self {
            allow_shell_interpolation: true,
            allowed_command_prefixes: Vec::new(),
            denied_command_prefixes: Vec::new(),
            agent_policy: None,
        }
    }
}

impl CommandSafetyPolicy {
    /// Creates a permissive workspace [`CommandSafetyPolicy`] that still blocks [`FORBIDDEN_SHELL_PATTERNS`].
    #[must_use]
    pub fn permissive() -> Self {
        Self::default()
    }

    /// Creates a [`CommandSafetyPolicy`] bound to an [`flm_agent::Policy`].
    #[must_use]
    pub const fn with_agent_policy(policy: Policy) -> Self {
        Self {
            allow_shell_interpolation: true,
            allowed_command_prefixes: Vec::new(),
            denied_command_prefixes: Vec::new(),
            agent_policy: Some(policy),
        }
    }

    /// Creates a policy that denies all `` !`cmd` `` shell interpolations.
    #[must_use]
    pub const fn deny_all_shell() -> Self {
        Self {
            allow_shell_interpolation: false,
            allowed_command_prefixes: Vec::new(),
            denied_command_prefixes: Vec::new(),
            agent_policy: None,
        }
    }

    /// Validates whether `cmd` is permitted to execute during template expansion.
    ///
    /// # Errors
    /// Returns [`ChatError::ToolDenied`] if `cmd` violates the safety policy.
    pub fn validate_command(&self, cmd: &str, workspace_root: &Path) -> Result<(), ChatError> {
        let trimmed = cmd.trim();
        if trimmed.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "Empty !`cmd` shell interpolation in custom Markdown command".to_owned(),
            });
        }
        if !self.allow_shell_interpolation {
            return Err(ChatError::ToolDenied {
                tool: ToolName::new("custom_command_shell_interpolation".to_owned()),
            });
        }
        let lower = trimmed.to_ascii_lowercase();
        for &forbidden in FORBIDDEN_SHELL_PATTERNS {
            if lower.contains(&forbidden.to_ascii_lowercase()) {
                return Err(ChatError::ToolDenied {
                    tool: ToolName::new(format!(
                        "custom_command_shell:{trimmed} (matched forbidden pattern '{forbidden}')"
                    )),
                });
            }
        }
        for &op in SHELL_CHAINING_OPERATORS {
            if cmd.contains(op) || trimmed.contains(op) {
                return Err(ChatError::ToolDenied {
                    tool: ToolName::new(format!(
                        "custom_command_shell:{trimmed} (shell chaining operator '{op}' forbidden)"
                    )),
                });
            }
        }
        for denied in &self.denied_command_prefixes {
            let pat = denied.trim().to_ascii_lowercase();
            if !pat.is_empty() && lower.starts_with(&pat) {
                return Err(ChatError::ToolDenied {
                    tool: ToolName::new(format!(
                        "custom_command_shell:{trimmed} (denied prefix '{denied}')"
                    )),
                });
            }
        }
        if !self.allowed_command_prefixes.is_empty() {
            let matched_allow = self.allowed_command_prefixes.iter().any(|prefix| {
                let p = prefix.trim().to_ascii_lowercase();
                !p.is_empty()
                    && lower.strip_prefix(&p).is_some_and(|rest| {
                        rest.is_empty() || rest.starts_with(char::is_whitespace)
                    })
            });
            if !matched_allow {
                return Err(ChatError::ToolDenied {
                    tool: ToolName::new(format!(
                        "custom_command_shell:{trimmed} (not in allowed_command_prefixes)"
                    )),
                });
            }
        }
        if let Some(ref policy) = self.agent_policy {
            let shell_tool = ToolName::new("shell");
            let decision = policy.decide_resource(
                &shell_tool,
                Permission::WriteLocal,
                Some(trimmed),
                Some(workspace_root),
                None,
            );
            if matches!(decision, Decision::Deny | Decision::AskUser) {
                return Err(ChatError::ToolDenied {
                    tool: ToolName::new(format!("custom_command_shell:{trimmed}")),
                });
            }
        }
        Ok(())
    }
}

/// Fully expanded custom Markdown slash command ready for agent execution (`L130.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandedCustomCommand {
    /// Canonical command name (`"review-pr"`).
    pub name: String,
    /// Source layer of the template.
    pub source_kind: CustomCommandSourceKind,
    /// Path to the `.md` template file.
    pub source_path: PathBuf,
    /// Parsed YAML frontmatter metadata (`description`, `agent`, `model`, `subtask`).
    pub frontmatter: CustomCommandFrontmatter,
    /// Final expanded prompt text after `$ARGUMENTS`, `$1`..`$9`, `` !`cmd` ``, and `@file` expansion.
    pub expanded_prompt: String,
    /// Raw argument string passed after `/<name>`.
    pub raw_arguments: String,
    /// Parsed positional arguments (`$1`..`$9`).
    pub positional_args: Vec<String>,
    /// Resolved `@file` attachments injected into the prompt.
    pub attached_files: Vec<CustomCommandFileAttachment>,
    /// Executed `` !`cmd` `` shell output interpolations.
    pub shell_interpolations: Vec<ShellInterpolationRecord>,
}

/// Tokenizes a raw slash command argument string into positional arguments (`$1`..`$9`),
/// honoring single quotes (`'...'`) and double quotes (`"..."`).
#[must_use]
pub fn tokenize_command_arguments(raw_args: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = raw_args.chars();

    while let Some(ch) = chars.next() {
        match ch {
            '\\' if in_double => {
                if let Some(escaped) = chars.next() {
                    current.push(escaped);
                }
            }
            '\'' if !in_double => {
                in_single = !in_single;
            }
            '"' if !in_single => {
                in_double = !in_double;
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            other => current.push(other),
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Parses a `.flm/commands/<name>.md` or `.opencode/command/<name>.md` template string, extracting
/// optional YAML frontmatter (`--- ... ---`) and the Markdown body.
#[must_use]
pub fn parse_custom_markdown_command(
    name: impl Into<String>,
    source_kind: CustomCommandSourceKind,
    source_path: impl Into<PathBuf>,
    markdown_text: &str,
) -> CustomMarkdownCommandTemplate {
    let normalized = markdown_text.replace("\r\n", "\n");
    let mut frontmatter = CustomCommandFrontmatter::default();
    let mut body_template = normalized.as_str();

    if let Some(after_open) = normalized.strip_prefix("---\n")
        && let Some(close_idx) = after_open.find("\n---")
    {
        let yaml_block = &after_open[..close_idx];
        let rest = &after_open[close_idx + 4..];
        body_template = rest.strip_prefix('\n').unwrap_or(rest);

        for raw_line in yaml_block.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().trim_matches('"').trim_matches('\'').to_owned();
                match key.as_str() {
                    "description" | "desc" if !val.is_empty() => {
                        frontmatter.description = Some(val);
                    }
                    "agent" | "profile" if !val.is_empty() => {
                        frontmatter.agent = Some(val);
                    }
                    "model" if !val.is_empty() => {
                        frontmatter.model = Some(val);
                    }
                    "subtask" => {
                        frontmatter.subtask =
                            val.eq_ignore_ascii_case("true") || val.eq_ignore_ascii_case("yes");
                    }
                    _ => {}
                }
            }
        }
    }

    CustomMarkdownCommandTemplate {
        name: name.into(),
        source_kind,
        source_path: source_path.into(),
        frontmatter,
        body_template: body_template.trim().to_owned(),
    }
}

fn validate_relative_workspace_path(
    rel_str: &str,
    workspace_root: &Path,
) -> Result<PathBuf, ChatError> {
    let candidate = Path::new(rel_str);
    if candidate.is_absolute() {
        return Err(ChatError::ToolDenied {
            tool: ToolName::new(format!(
                "custom_command_attachment:{rel_str} (absolute paths forbidden)"
            )),
        });
    }
    for comp in candidate.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(ChatError::ToolDenied {
                tool: ToolName::new(format!(
                    "custom_command_attachment:{rel_str} (path traversal outside workspace forbidden)"
                )),
            });
        }
    }
    let canon_root = workspace_root
        .canonicalize()
        .map_err(|err| ChatError::ToolDenied {
            tool: ToolName::new(format!(
                "custom_command_attachment:{rel_str} (workspace_root canonicalize failed: {err})"
            )),
        })?;
    let joined = workspace_root.join(candidate);
    if joined.exists() || joined.symlink_metadata().is_ok() {
        let canon_target = joined.canonicalize().map_err(|err| ChatError::ToolDenied {
            tool: ToolName::new(format!(
                "custom_command_attachment:{rel_str} (target canonicalize failed: {err})"
            )),
        })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(ChatError::ToolDenied {
                tool: ToolName::new(format!(
                    "custom_command_attachment:{rel_str} (symlink escape outside workspace)"
                )),
            });
        }
    }
    Ok(joined)
}

fn interpolate_shell_backticks(
    input: &str,
    workspace_root: &Path,
    safety_policy: &CommandSafetyPolicy,
) -> Result<(String, Vec<ShellInterpolationRecord>), ChatError> {
    let mut output = String::with_capacity(input.len());
    let mut records = Vec::new();
    let mut rest = input;

    while let Some(start_idx) = rest.find("!`") {
        output.push_str(&rest[..start_idx]);
        let after_bang = &rest[start_idx + 2..];
        let close_idx = after_bang
            .find('`')
            .ok_or_else(|| ChatError::InvalidArgument {
                reason: "Unclosed !`...` shell interpolation in custom Markdown command".to_owned(),
            })?;
        let cmd_str = &after_bang[..close_idx];
        safety_policy.validate_command(cmd_str, workspace_root)?;

        let child_out = if cfg!(target_os = "windows") {
            Command::new("cmd")
                .args(["/C", cmd_str])
                .current_dir(workspace_root)
                .output()
        } else {
            Command::new("sh")
                .args(["-c", cmd_str])
                .current_dir(workspace_root)
                .output()
        }
        .map_err(|err| ChatError::Internal {
            details: format!("Failed to execute !`{cmd_str}` in custom command: {err}"),
        })?;

        let raw_stdout = String::from_utf8_lossy(&child_out.stdout);
        let stdout_str =
            flm_agent::prompts::sanitize_prompt_interpolation(raw_stdout.trim()).into_owned();
        let exit_code = child_out.status.code().unwrap_or(-1);
        output.push_str(&stdout_str);
        records.push(ShellInterpolationRecord {
            command: cmd_str.to_owned(),
            stdout: stdout_str,
            exit_code,
        });
        rest = &after_bang[close_idx + 1..];
    }
    output.push_str(rest);
    Ok((output, records))
}

fn resolve_at_file_mentions(
    expanded_text: &str,
    workspace_root: &Path,
) -> Result<(String, Vec<CustomCommandFileAttachment>), ChatError> {
    let mut attachments = Vec::new();
    let mut seen_paths = std::collections::BTreeSet::new();

    for raw_token in expanded_text.split_whitespace() {
        let trimmed =
            raw_token.trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '"' | '\''));
        if let Some(after_at) = trimmed.strip_prefix('@') {
            if after_at.is_empty() || after_at.contains('@') || after_at.starts_with("mcp:") {
                continue;
            }
            let target_path = validate_relative_workspace_path(after_at, workspace_root)?;
            if target_path.is_file() && seen_paths.insert(after_at.to_owned()) {
                let content =
                    std::fs::read_to_string(&target_path).map_err(|err| ChatError::Internal {
                        details: format!("Failed to read @file attachment '{after_at}': {err}"),
                    })?;
                let size_bytes = content.len();
                attachments.push(CustomCommandFileAttachment {
                    reference_token: format!("@{after_at}"),
                    relative_path: after_at.to_owned(),
                    resolved_path: target_path,
                    content,
                    size_bytes,
                });
            }
        }
    }

    let mut final_prompt = expanded_text.to_owned();
    if !attachments.is_empty() {
        final_prompt.push_str("\n\n");
        for att in &attachments {
            let safe_path = flm_agent::prompts::sanitize_prompt_interpolation(&att.relative_path);
            let safe_content =
                flm_agent::prompts::sanitize_prompt_interpolation(att.content.trim_end());
            final_prompt.push_str("<attached_file path=\"");
            final_prompt.push_str(&safe_path);
            final_prompt.push_str("\">\n");
            final_prompt.push_str(&safe_content);
            final_prompt.push_str("\n</attached_file>\n");
        }
    }
    Ok((final_prompt.trim().to_owned(), attachments))
}

fn substitute_template_arguments(template: &str, raw_args: &str, positional: &[String]) -> String {
    let mut out = String::with_capacity(template.len().saturating_add(raw_args.len()));
    let mut rest = template;
    while let Some(dollar_idx) = rest.find('$') {
        out.push_str(&rest[..dollar_idx]);
        let after_dollar = &rest[dollar_idx + 1..];
        if let Some(after_kw) = after_dollar.strip_prefix("ARGUMENTS") {
            out.push_str(raw_args);
            rest = after_kw;
        } else if let Some(first_ch) = after_dollar.chars().next()
            && first_ch.is_ascii_digit()
            && first_ch != '0'
        {
            let pos_idx = (first_ch as usize).saturating_sub('1' as usize);
            if pos_idx < MAX_POSITIONAL_ARGS {
                out.push_str(positional.get(pos_idx).map_or("", String::as_str));
            }
            rest = &after_dollar[first_ch.len_utf8()..];
        } else {
            out.push('$');
            rest = after_dollar;
        }
    }
    out.push_str(rest);
    out
}

/// Expands a [`CustomMarkdownCommandTemplate`] with `$ARGUMENTS`, `$1`..`$9`, `@file` attachments,
/// and policy-gated `` !`cmd` `` shell output interpolation (`L130.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if `` !`cmd` `` violates `safety_policy`, `@file` escapes `workspace_root`,
/// or command execution fails.
pub fn expand_custom_markdown_command(
    template: &CustomMarkdownCommandTemplate,
    raw_args: &str,
    workspace_root: &Path,
    safety_policy: &CommandSafetyPolicy,
) -> Result<ExpandedCustomCommand, ChatError> {
    let trimmed_args = raw_args.trim();
    let positional = tokenize_command_arguments(trimmed_args);

    let (stage1, shell_interpolations) =
        interpolate_shell_backticks(&template.body_template, workspace_root, safety_policy)?;
    let (stage2, attached_files) = resolve_at_file_mentions(&stage1, workspace_root)?;
    let expanded_prompt = substitute_template_arguments(&stage2, trimmed_args, &positional);

    Ok(ExpandedCustomCommand {
        name: template.name.clone(),
        source_kind: template.source_kind,
        source_path: template.source_path.clone(),
        frontmatter: template.frontmatter.clone(),
        expanded_prompt,
        raw_arguments: trimmed_args.to_owned(),
        positional_args: positional,
        attached_files,
        shell_interpolations,
    })
}

/// Registry of discovered `.flm/commands/*.md` and `.opencode/command/*.md` templates across
/// user and project directories (`L130.C.1`).
#[derive(Debug, Clone, Default)]
pub struct CustomMarkdownCommandRegistry {
    templates: BTreeMap<String, CustomMarkdownCommandTemplate>,
}

impl CustomMarkdownCommandRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Discovers custom Markdown slash command templates from `workspace_root` (`.flm/commands/*.md`,
    /// `.opencode/command/*.md`, `.opencode/commands/*.md`) and optional `user_home_dir`.
    #[must_use]
    pub fn discover(workspace_root: &Path, user_home_dir: Option<&Path>) -> Self {
        let mut registry = Self::new();
        if let Some(home) = user_home_dir {
            registry.load_dir(
                &home.join(".opencode/command"),
                CustomCommandSourceKind::UserOpenCode,
            );
            registry.load_dir(
                &home.join(".config/opencode/command"),
                CustomCommandSourceKind::UserOpenCode,
            );
            registry.load_dir(
                &home.join(".flm/commands"),
                CustomCommandSourceKind::UserFlm,
            );
        }
        registry.load_dir(
            &workspace_root.join(".opencode/command"),
            CustomCommandSourceKind::ProjectOpenCode,
        );
        registry.load_dir(
            &workspace_root.join(".opencode/commands"),
            CustomCommandSourceKind::ProjectOpenCode,
        );
        registry.load_dir(
            &workspace_root.join(".flm/commands"),
            CustomCommandSourceKind::ProjectFlm,
        );
        registry
    }

    fn load_dir(&mut self, dir: &Path, source_kind: CustomCommandSourceKind) {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = read_dir
            .filter_map(|entry_res| match entry_res {
                Ok(de) => Some(de.path()),
                Err(err) => {
                    tracing::debug!(error = %err, "failed to read custom command directory entry");
                    None
                }
            })
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
            .collect();
        entries.sort();

        for path in entries {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let cmd_name = stem.trim().to_ascii_lowercase();
            if cmd_name.is_empty() {
                continue;
            }
            let Ok(raw_md) = std::fs::read_to_string(&path) else {
                continue;
            };
            let tpl = parse_custom_markdown_command(cmd_name.clone(), source_kind, path, &raw_md);
            if let Some(existing) = self.templates.get(&cmd_name)
                && existing.source_kind.precedence_rank() > source_kind.precedence_rank()
            {
                continue;
            }
            self.templates.insert(cmd_name, tpl);
        }
    }

    /// Registers a [`CustomMarkdownCommandTemplate`] directly in memory.
    pub fn insert(&mut self, template: CustomMarkdownCommandTemplate) {
        self.templates
            .insert(template.name.to_ascii_lowercase(), template);
    }

    /// Looks up a template by command name (with or without leading `/`).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CustomMarkdownCommandTemplate> {
        let normalized = name.trim().trim_start_matches('/').to_ascii_lowercase();
        self.templates.get(&normalized)
    }

    /// Lists all discovered [`CustomMarkdownCommandTemplate`] entries sorted by command name.
    #[must_use]
    pub fn list(&self) -> Vec<&CustomMarkdownCommandTemplate> {
        self.templates.values().collect()
    }

    /// Expands a registered command by `name` and `raw_args` inside `workspace_root`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the command is not found or expansion fails.
    pub fn expand(
        &self,
        name: &str,
        raw_args: &str,
        workspace_root: &Path,
        safety_policy: &CommandSafetyPolicy,
    ) -> Result<ExpandedCustomCommand, ChatError> {
        let tpl = self.get(name).ok_or_else(|| ChatError::InvalidArgument {
            reason: format!("custom_markdown_command not found: '{name}'"),
        })?;
        expand_custom_markdown_command(tpl, raw_args, workspace_root, safety_policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expand_custom_markdown_command_prevents_argument_backtick_and_file_injection() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let secret_file = tmp.path().join("secret.txt");
        std::fs::write(&secret_file, "TOP_SECRET_TOKEN").expect("write secret");

        let tpl = parse_custom_markdown_command(
            "echo-args",
            CustomCommandSourceKind::ProjectFlm,
            tmp.path().join("echo-args.md"),
            "First: $1 | Second: $2 | All: $ARGUMENTS",
        );

        let malicious_args = r#""$2 !`printf INJECTED_SHELL`" @secret.txt"#;
        let expanded = expand_custom_markdown_command(
            &tpl,
            malicious_args,
            tmp.path(),
            &CommandSafetyPolicy::permissive(),
        )
        .expect("expand command");

        assert!(
            expanded.shell_interpolations.is_empty(),
            "user-supplied !`...` in $ARGUMENTS must never execute"
        );
        assert!(
            expanded.attached_files.is_empty(),
            "user-supplied @file in $ARGUMENTS must never attach files"
        );
        assert!(
            !expanded.expanded_prompt.contains("INJECTED_SHELL")
                || expanded
                    .expanded_prompt
                    .contains("!`printf INJECTED_SHELL`"),
            "backtick expression must remain literal"
        );
        assert!(
            !expanded.expanded_prompt.contains("TOP_SECRET_TOKEN"),
            "secret file must not be read via user argument @secret.txt"
        );
        assert!(
            expanded
                .expanded_prompt
                .starts_with("First: $2 !`printf INJECTED_SHELL` | Second: @secret.txt | All:"),
            "single-pass substitution must not re-expand $2 inside $1: {}",
            expanded.expanded_prompt
        );
    }

    #[test]
    fn test_validate_command_rejects_chaining_operators_and_ask_decision() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut policy = CommandSafetyPolicy::permissive();
        policy.allowed_command_prefixes = vec!["git status".to_owned()];

        assert!(policy.validate_command("git status", tmp.path()).is_ok());
        assert!(
            policy
                .validate_command("git status --short", tmp.path())
                .is_ok()
        );

        for chained in [
            "git status; id",
            "git status && id",
            "git status || id",
            "git status | cat",
            "git status `id`",
            "git status $(id)",
            "git status\nid",
            "git status_evil",
        ] {
            assert!(
                policy.validate_command(chained, tmp.path()).is_err(),
                "expected chaining/boundary rejection for: {chained}"
            );
        }

        let ask_policy = CommandSafetyPolicy::with_agent_policy(Policy::default_desktop());
        assert!(
            ask_policy
                .validate_command("printf hello", tmp.path())
                .is_err(),
            "Decision::AskUser must be rejected for non-interactive backtick interpolation"
        );
    }
}
