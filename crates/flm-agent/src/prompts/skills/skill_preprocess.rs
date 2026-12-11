#![forbid(unsafe_code)]
//! Extended `SKILL.md` runtime mechanics:
//! - Claude Code superset frontmatter (`context: fork`, `agent`, `model`, `effort`,
//!   `argument-hint`, `disable-model-invocation`, `user-invocable`, `paths`, `hooks`)
//! - `$ARGUMENTS`, `$1..$9`, `${CLAUDE_SKILL_DIR}` / `${FLM_SKILL_DIR}`, and policy-gated `` !`cmd` `` preprocessing
//! - Global user skill (`~/.flm/skills`, `~/.claude/skills`, `~/.agents/skills`) & nested monorepo discovery
//! - MCP-bundled skill registration (`server:skill`)

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use flm_config::{ReasoningEffortLevel, glob_match};
use serde::{Deserialize, Serialize};

/// Execution isolation mode declared via `context: inline|fork` in `SKILL.md` frontmatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillExecutionContext {
    /// Inject skill instructions into the active parent turn context.
    #[default]
    Inline,
    /// Execute the skill inside an isolated forked subagent turn.
    Fork,
}

impl SkillExecutionContext {
    /// Parses `inline` or `fork`.
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "inline" | "main" => Some(Self::Inline),
            "fork" | "subagent" | "isolated" => Some(Self::Fork),
            _ => None,
        }
    }
}

/// Optional execution and invocation controls parsed from `SKILL.md` YAML frontmatter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillInvocationOptions {
    /// Execution context (`inline` or `fork`).
    #[serde(default)]
    pub context: SkillExecutionContext,
    /// Optional delegated agent profile name when `context == Fork` (e.g. `verify`, `explore`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Optional model override for this skill invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional reasoning effort override (`low`, `medium`, `high`, `max`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffortLevel>,
    /// Display hint for positional/free-text arguments (e.g. `"<target_path>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub argument_hint: Option<String>,
    /// When `true`, the model must NOT auto-invoke this skill (user slash invocation only).
    #[serde(default)]
    pub disable_model_invocation: bool,
    /// When `true`, users may invoke `/skill-name` directly from the slash menu (default `true`).
    #[serde(default = "default_user_invocable")]
    pub user_invocable: bool,
    /// Optional workspace path globs (`paths: ["**/*.sql", "migrations/**"]`) that auto-activate this skill.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    /// Skill-scoped hook command declarations (`hooks:` inline entries).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<String>,
}

const fn default_user_invocable() -> bool {
    true
}

impl Default for SkillInvocationOptions {
    fn default() -> Self {
        Self {
            context: SkillExecutionContext::Inline,
            agent: None,
            model: None,
            effort: None,
            argument_hint: None,
            disable_model_invocation: false,
            user_invocable: true,
            paths: Vec::new(),
            hooks: Vec::new(),
        }
    }
}

impl SkillInvocationOptions {
    /// Returns `true` if `paths` is non-empty and at least one `touched_rel_paths` entry matches.
    #[must_use]
    pub fn matches_touched_paths(&self, touched_rel_paths: &[&str]) -> bool {
        if self.paths.is_empty() {
            return false;
        }
        touched_rel_paths.iter().any(|rel| {
            let norm = rel.replace('\\', "/");
            let trimmed = norm.trim_start_matches("./").trim_start_matches('/');
            self.paths.iter().any(|pat| glob_match(pat, trimmed))
        })
    }
}

/// Skill descriptor bundled and advertised directly by an MCP server (`server:skill`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpBundledSkillSpec {
    /// Owning MCP server identifier.
    pub server_id: String,
    /// Skill short name inside that server.
    pub skill_name: String,
    /// One-line description shown in Zone 0c and `/` completion.
    pub description: String,
    /// Full markdown instruction body.
    pub instructions: String,
    /// Optional allowed tool names.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
}

impl McpBundledSkillSpec {
    /// Canonical namespaced skill name (`"<server_id>:<skill_name>"`).
    #[must_use]
    pub fn canonical_name(&self) -> String {
        format!("{}:{}", self.server_id.trim(), self.skill_name.trim())
    }
}

/// Maximum number of positional parameters (`$1`..`$9`) expanded in `SKILL.md`.
pub const MAX_SKILL_POSITIONAL_ARGS: usize = 9;
/// Placeholder replaced with the full raw argument string.
pub const PLACEHOLDER_ARGUMENTS: &str = "$ARGUMENTS";
/// Placeholder replaced with the directory containing the loaded `SKILL.md` (Claude Code compat).
pub const PLACEHOLDER_CLAUDE_SKILL_DIR: &str = "${CLAUDE_SKILL_DIR}";
/// Native ferrisLM alias for [`PLACEHOLDER_CLAUDE_SKILL_DIR`].
pub const PLACEHOLDER_FLM_SKILL_DIR: &str = "${FLM_SKILL_DIR}";

const ALLOWED_SKILL_BANG_PROGRAMS: &[&str] = &[
    "git", "rg", "fd", "ls", "cat", "head", "tail", "wc", "pwd", "date", "uname", "echo", "printf",
    "jq",
];
const SKILL_BANG_TIMEOUT_SECS: u64 = 5;
const MAX_SKILL_BANG_STDOUT_BYTES: usize = 32 * 1024;

const FORBIDDEN_SKILL_CHAIN_OPS: &[&str] = &[";", "&&", "||", "|", "`", "$(", "\n", "\r"];

/// Outcome of preprocessing a `SKILL.md` body prior to model injection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocessedSkillBody {
    /// Rendered markdown instructions with `$ARGUMENTS`, `$1..$9`, `${CLAUDE_SKILL_DIR}`, and `` !`cmd` `` expanded.
    pub body: String,
    /// Shell commands executed during `` !`cmd` `` preprocessing.
    pub executed_commands: Vec<String>,
}

/// Policy governing `` !`cmd` `` preprocessing inside `SKILL.md` templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SkillPreprocessPolicy {
    /// Whether inline `` !`cmd` `` shell execution is permitted.
    pub allow_shell_injection: bool,
}

/// Splits raw CLI-style skill arguments respecting single and double quotes.
#[must_use]
pub fn split_skill_arguments(raw: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                args.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        args.push(current);
    }
    args
}

/// Preprocesses a `SKILL.md` body with argument placeholders, `${CLAUDE_SKILL_DIR}`, and
/// optional policy-gated `` !`cmd` `` execution (non-zero exit aborts invocation).
///
/// # Errors
/// Returns an error string if a `` !`cmd` `` block is disallowed by policy, contains forbidden shell
/// chaining/destructive syntax, fails to spawn, or exits with a non-zero exit code.
pub fn preprocess_skill_body(
    raw_body: &str,
    raw_args: &str,
    skill_dir: Option<&Path>,
    workspace_root: &Path,
    policy: SkillPreprocessPolicy,
) -> Result<PreprocessedSkillBody, String> {
    // SECURITY: Expand static template !`cmd` blocks BEFORE interpolating any untrusted
    // $ARGUMENTS / $1..$9 or path values so user/model arguments can never trigger or inject commands.
    let (mut rendered, executed_commands) =
        expand_inline_bang_commands(raw_body, workspace_root, policy)?;

    let dir_str = skill_dir.map_or_else(
        || workspace_root.to_string_lossy().into_owned(),
        |d| d.to_string_lossy().into_owned(),
    );
    rendered = rendered
        .replace(PLACEHOLDER_CLAUDE_SKILL_DIR, &dir_str)
        .replace(PLACEHOLDER_FLM_SKILL_DIR, &dir_str);

    let positional = split_skill_arguments(raw_args);
    let trimmed_args = raw_args.trim();
    let had_arg_placeholder = rendered.contains(PLACEHOLDER_ARGUMENTS)
        || (1..=MAX_SKILL_POSITIONAL_ARGS).any(|i| rendered.contains(&format!("${i}")));
    rendered = rendered.replace(PLACEHOLDER_ARGUMENTS, trimmed_args);
    for idx in (1..=MAX_SKILL_POSITIONAL_ARGS).rev() {
        let token = format!("${idx}");
        let replacement = positional.get(idx - 1).map_or("", String::as_str);
        rendered = rendered.replace(&token, replacement);
    }
    if !had_arg_placeholder && !trimmed_args.is_empty() {
        rendered.push_str("\n\nUser arguments: ");
        rendered.push_str(trimmed_args);
    }

    Ok(PreprocessedSkillBody {
        body: rendered,
        executed_commands,
    })
}

fn expand_inline_bang_commands(
    input: &str,
    workspace_root: &Path,
    policy: SkillPreprocessPolicy,
) -> Result<(String, Vec<String>), String> {
    let mut output = String::with_capacity(input.len());
    let mut executed = Vec::new();
    let mut rest = input;
    while let Some(start) = rest.find("!`") {
        output.push_str(&rest[..start]);
        let after_marker = &rest[start + 2..];
        let Some(end) = after_marker.find('`') else {
            output.push_str(&rest[start..]);
            return Ok((output, executed));
        };
        let cmd_str = after_marker[..end].trim();
        let stdout = execute_skill_bang_command(cmd_str, workspace_root, policy)?;
        executed.push(cmd_str.to_owned());
        output.push_str(&stdout);
        rest = &after_marker[end + 1..];
    }
    output.push_str(rest);
    Ok((output, executed))
}

fn execute_skill_bang_command(
    cmd_str: &str,
    workspace_root: &Path,
    policy: SkillPreprocessPolicy,
) -> Result<String, String> {
    if !policy.allow_shell_injection {
        return Err(format!(
            "skill preprocessing denied !`{cmd_str}` because shell injection is disabled"
        ));
    }
    if cmd_str.is_empty() {
        return Err("empty !`` command inside SKILL.md".to_owned());
    }
    for op in FORBIDDEN_SKILL_CHAIN_OPS {
        if cmd_str.contains(op) {
            return Err(format!(
                "skill !`{cmd_str}` blocked by shell chaining operator '{op}'"
            ));
        }
    }
    let tokens = split_skill_arguments(cmd_str);
    let Some((program, args)) = tokens.split_first() else {
        return Err("empty command tokens in SKILL.md".to_owned());
    };
    let prog_name = Path::new(program)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if program.contains('/')
        || program.contains('\\')
        || !ALLOWED_SKILL_BANG_PROGRAMS.contains(&prog_name)
    {
        return Err(format!(
            "skill !`{cmd_str}` blocked: program '{program}' is not in the safe read-only allowlist"
        ));
    }
    if prog_name == "git"
        && args.iter().any(|a| {
            matches!(
                a.as_str(),
                "push"
                    | "reset"
                    | "clean"
                    | "checkout"
                    | "commit"
                    | "rebase"
                    | "merge"
                    | "-c"
                    | "--ext-diff"
                    | "--config-env"
                    | "--git-dir"
                    | "--work-tree"
                    | "--exec-path"
                    | "--upload-pack"
            ) || a.starts_with("--config-env=")
                || a.starts_with("--git-dir=")
                || a.starts_with("--work-tree=")
                || a.starts_with("--exec-path=")
                || a.starts_with("--upload-pack=")
                || a.starts_with("-c")
        })
    {
        return Err(format!(
            "skill !`{cmd_str}` blocked: mutating git subcommand/config override not allowed"
        ));
    }
    let mut child = Command::new(prog_name)
        .args(args)
        .current_dir(workspace_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|err| format!("failed spawning skill !`{cmd_str}`: {err}"))?;
    let stdout_reader = child.stdout.take().map(|out| {
        std::thread::spawn(move || {
            use std::io::Read as _;
            let mut buf = Vec::new();
            let mut limited = out.take(MAX_SKILL_BANG_STDOUT_BYTES as u64);
            let res = limited.read_to_end(&mut buf);
            (buf, res)
        })
    });
    let stderr_reader = child.stderr.take().map(|err_stream| {
        std::thread::spawn(move || {
            use std::io::Read as _;
            let mut buf = Vec::new();
            let mut limited = err_stream.take(4096);
            let res = limited.read_to_end(&mut buf);
            (buf, res)
        })
    });
    let deadline =
        std::time::Instant::now() + std::time::Duration::from_secs(SKILL_BANG_TIMEOUT_SECS);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    if let Err(err) = child.kill() {
                        tracing::debug!(error = %err, "failed killing timed-out skill bang child");
                    }
                    if let Err(err) = child.wait() {
                        tracing::debug!(error = %err, "failed reaping timed-out skill bang child");
                    }
                    return Err(format!(
                        "skill !`{cmd_str}` timed out after {SKILL_BANG_TIMEOUT_SECS}s"
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(err) => return Err(format!("failed polling skill !`{cmd_str}`: {err}")),
        }
    };
    let stdout_buf = match stdout_reader {
        Some(handle) => match handle.join() {
            Ok((buf, Ok(_))) => buf,
            Ok((_, Err(err))) => {
                return Err(format!("failed reading skill !`{cmd_str}` stdout: {err}"));
            }
            Err(panic_payload) => {
                tracing::warn!(
                    ?panic_payload,
                    cmd = cmd_str,
                    "stdout reader thread panicked"
                );
                return Err(format!("stdout reader thread panicked for !`{cmd_str}`"));
            }
        },
        None => Vec::new(),
    };
    if !status.success() {
        let stderr_buf = match stderr_reader {
            Some(handle) => match handle.join() {
                Ok((buf, Ok(_))) => buf,
                Ok((buf, Err(err))) => {
                    tracing::debug!(error = %err, "failed reading skill bang stderr");
                    buf
                }
                Err(panic_payload) => {
                    tracing::warn!(
                        ?panic_payload,
                        cmd = cmd_str,
                        "stderr reader thread panicked"
                    );
                    Vec::new()
                }
            },
            None => Vec::new(),
        };
        let code = status.code().unwrap_or(-1);
        let stderr = String::from_utf8_lossy(&stderr_buf).trim().to_owned();
        return Err(format!(
            "skill !`{cmd_str}` aborted invocation (exit {code}): {stderr}"
        ));
    }
    if let Some(handle) = stderr_reader
        && let Err(_panic) = handle.join()
    {
        tracing::debug!("stderr reader thread panicked for skill bang command");
    }
    Ok(String::from_utf8_lossy(&stdout_buf).trim().to_owned())
}

/// Resolves user-global skill roots (`~/.flm/skills`, `~/.ferrislm/skills`, `~/.claude/skills`, `~/.agents/skills`).
#[must_use]
pub fn default_global_skill_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for home_var in ["HOME", "USERPROFILE"] {
        match std::env::var(home_var) {
            Ok(raw) => {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    let home = PathBuf::from(trimmed);
                    for rel in [
                        ".flm/skills",
                        ".ferrislm/skills",
                        ".claude/skills",
                        ".agents/skills",
                    ] {
                        let cand = home.join(rel);
                        if !dirs.contains(&cand) {
                            dirs.push(cand);
                        }
                    }
                    break;
                }
            }
            Err(err) => {
                tracing::trace!(var = home_var, error = %err, "Global skill home env var unset");
            }
        }
    }
    dirs
}

/// Collects nested monorepo skill directories along ancestors of `touched_rel_paths` inside `workspace_root`.
#[must_use]
pub fn collect_nested_skill_dirs(
    workspace_root: &Path,
    touched_rel_paths: &[&str],
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for rel in touched_rel_paths {
        let clean = rel.trim().trim_start_matches("./").trim_start_matches('/');
        if clean.is_empty() || clean.contains("..") {
            continue;
        }
        let mut cursor = Path::new(clean).parent();
        while let Some(dir) = cursor {
            if dir.as_os_str().is_empty() {
                break;
            }
            for sub in [".flm/skills", ".claude/skills", ".agents/skills"] {
                let cand = workspace_root.join(dir).join(sub);
                if cand.is_dir() && !out.contains(&cand) {
                    out.push(cand);
                }
            }
            cursor = dir.parent();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_expands_arguments_positional_and_skill_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let skill_dir = tmp.path().join(".flm/skills/demo");
        let res = preprocess_skill_body(
            "Dir=${CLAUDE_SKILL_DIR} Target=$1 Mode=$2 All=$ARGUMENTS",
            "src/lib.rs \"strict mode\"",
            Some(&skill_dir),
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: false,
            },
        )
        .expect("preprocess ok");
        assert!(res.body.contains(&skill_dir.to_string_lossy().into_owned()));
        assert!(res.body.contains("Target=src/lib.rs"));
        assert!(res.body.contains("Mode=strict mode"));
        assert!(res.body.contains("All=src/lib.rs \"strict mode\""));
    }

    #[test]
    fn preprocess_enforces_shell_injection_policy_and_executes_when_allowed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let denied = preprocess_skill_body(
            "Output: !`echo hello`",
            "",
            None,
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: false,
            },
        );
        assert!(denied.is_err());

        let allowed = preprocess_skill_body(
            "Output: !`echo hello_skill`",
            "",
            None,
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: true,
            },
        )
        .expect("allowed !`echo`");
        assert_eq!(allowed.body, "Output: hello_skill");
        assert_eq!(allowed.executed_commands, vec!["echo hello_skill"]);

        let chained = preprocess_skill_body(
            "Output: !`echo a && echo b`",
            "",
            None,
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: true,
            },
        );
        assert!(chained.is_err());

        // Gate R security regression: untrusted user/model arguments containing !`...`
        // must NEVER execute as shell commands even when allow_shell_injection == true.
        let arg_injection = preprocess_skill_body(
            "Analyze: $ARGUMENTS",
            "!`echo pwned`",
            None,
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: true,
            },
        )
        .expect("untrusted arg stays literal");
        assert_eq!(arg_injection.body, "Analyze: !`echo pwned`");
        assert_eq!(arg_injection.executed_commands.len(), 0);

        // Gate R security regression: shell interpreters are blocked by the allowlist.
        let interp = preprocess_skill_body(
            "Run: !`sh -c id`",
            "",
            None,
            tmp.path(),
            SkillPreprocessPolicy {
                allow_shell_injection: true,
            },
        );
        assert!(interp.is_err());
    }

    #[test]
    fn invocation_options_match_path_globs() {
        let opts = SkillInvocationOptions {
            paths: vec!["**/*.sql".to_owned(), "migrations/**".to_owned()],
            ..SkillInvocationOptions::default()
        };
        assert!(opts.matches_touched_paths(&["db/schema.sql"]));
        assert!(opts.matches_touched_paths(&["migrations/001_init.rs"]));
        assert!(!opts.matches_touched_paths(&["crates/flm-agent/src/lib.rs"]));
    }

    #[test]
    fn nested_monorepo_skill_dirs_discovered_along_ancestors() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let nested = tmp.path().join("packages/web/.claude/skills");
        std::fs::create_dir_all(&nested).expect("mkdir nested skills");
        let dirs = collect_nested_skill_dirs(tmp.path(), &["packages/web/src/app.ts"]);
        assert_eq!(dirs, vec![nested]);
    }
}
