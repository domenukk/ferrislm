#![forbid(unsafe_code)]
//! Runtime enforcement of headless CI flags (`-p`/`--print`, `--bare`, `--allowed-tools`,
//! `--disallowed-tools`, `--max-turns`, `--max-budget-usd`, `--add-dir`, `--json-schema`, `--effort`).

use std::sync::RwLock;

use flm_common::{Error, Result};
use flm_config::{ALL_BUILTIN_TOOL_NAMES, FlmConfig, PermissionRuleDecision};

use crate::cmd::mcp::runtime::HeadlessCiOptions;

static ACTIVE_HEADLESS_CI_OPTIONS: RwLock<Option<HeadlessCiOptions>> = RwLock::new(None);

/// Installs process-scoped [`HeadlessCiOptions`] parsed from CLI flags.
pub fn set_cli_headless_ci_options(opts: Option<HeadlessCiOptions>) {
    match ACTIVE_HEADLESS_CI_OPTIONS.write() {
        Ok(mut guard) => *guard = opts,
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "ACTIVE_HEADLESS_CI_OPTIONS write lock poisoned");
            *poisoned.into_inner() = opts;
        }
    }
}

/// Returns a snapshot of the active CLI [`HeadlessCiOptions`], if any.
#[must_use]
pub fn active_cli_headless_ci_options() -> Option<HeadlessCiOptions> {
    match ACTIVE_HEADLESS_CI_OPTIONS.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "ACTIVE_HEADLESS_CI_OPTIONS read lock poisoned");
            poisoned.into_inner().clone()
        }
    }
}

/// Expands Claude Code / CLI tool names (e.g. `Read`, `Edit`, `Write`, `Bash`, `Grep`, `Glob`, `LSP`)
/// into all matching canonical and alias built-in ferrisLM tool names.
#[must_use]
pub fn expand_cli_tool_aliases(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "read" | "read_file" | "file_read" => vec!["file_read".to_owned(), "read_file".to_owned()],
        "edit" | "edit_file" => vec!["edit_file".to_owned()],
        "write" | "write_file" | "file_write" => {
            vec!["file_write".to_owned(), "write_file".to_owned()]
        }
        "bash" | "sh" | "shell" | "shell_exec" => vec!["shell".to_owned()],
        "grep" | "grep_search" | "search_files" => {
            vec!["grep".to_owned(), "search_files".to_owned()]
        }
        "glob" | "glob_search" | "find_files" => vec!["glob".to_owned(), "find_files".to_owned()],
        "lsp" => vec!["lsp".to_owned()],
        "webfetch" | "web_fetch" => vec!["web_fetch".to_owned()],
        "websearch" | "web_search" => vec!["web_search".to_owned()],
        "" => Vec::new(),
        other => vec![other.to_owned()],
    }
}

/// Validates and applies [`HeadlessCiOptions`] to `config` before building [`flm_chat::ChatConfig`].
///
/// # Errors
/// Returns [`Error::Io`] (`InvalidInput`) when `--max-budget-usd` is non-finite/negative or
/// `--json-schema` is malformed JSON.
pub fn apply_headless_ci_options(
    config: &mut FlmConfig,
    opts: &HeadlessCiOptions,
) -> Result<Option<String>> {
    if let Some(budget) = opts.max_budget_usd
        && (!budget.is_finite() || budget <= 0.0)
    {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("--max-budget-usd must be a positive finite number, got {budget}"),
        )));
    }
    let validated_schema = if let Some(ref raw_schema) = opts.json_schema {
        let trimmed = raw_schema.trim();
        let schema_text = if !trimmed.starts_with('{') && std::path::Path::new(trimmed).is_file() {
            std::fs::read_to_string(trimmed).map_err(|err| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("failed reading --json-schema file '{trimmed}': {err}"),
                ))
            })?
        } else {
            trimmed.to_owned()
        };
        let parsed: serde_json::Value = serde_json::from_str(&schema_text).map_err(|err| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid --json-schema JSON: {err}"),
            ))
        })?;
        if !parsed.is_object() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--json-schema must be a JSON Schema object".to_owned(),
            )));
        }
        Some(schema_text)
    } else {
        None
    };

    if opts.bare {
        config.hooks.clear();
        config.mcp.servers.clear();
        config.instructions.clear();
    }

    // Enforce `--allowed-tools` as a strict allowlist (disables + denies unlisted built-in and MCP
    // tools without widening permission posture on listed tools).
    let mut normalized_allowed: Vec<String> = Vec::new();
    for tool in &opts.allowed_tools {
        for expanded in expand_cli_tool_aliases(tool) {
            if !normalized_allowed.contains(&expanded) {
                normalized_allowed.push(expanded);
            }
        }
    }
    if !normalized_allowed.is_empty() {
        config.tools.allowed_tools.clone_from(&normalized_allowed);
        for &builtin in ALL_BUILTIN_TOOL_NAMES {
            let is_permitted = normalized_allowed.iter().any(|a| a == builtin);
            config
                .tools
                .enabled_tools
                .insert(builtin.to_owned(), is_permitted);
            if !is_permitted {
                config
                    .permissions
                    .set_rule(builtin, "*", PermissionRuleDecision::Deny);
            }
        }
        for explicit in &normalized_allowed {
            config.tools.enabled_tools.insert(explicit.clone(), true);
        }
    }

    for tool in &opts.disallowed_tools {
        for clean in expand_cli_tool_aliases(tool) {
            if !config.tools.denied_tools.contains(&clean) {
                config.tools.denied_tools.push(clean.clone());
            }
            config.tools.enabled_tools.insert(clean.clone(), false);
            config
                .permissions
                .set_rule(&clean, "*", PermissionRuleDecision::Deny);
        }
    }

    if let Some(max_turns) = opts.max_turns {
        config.agent.max_turn_steps = (max_turns as usize).max(1);
    }

    for dir in &opts.add_dirs {
        let dir_str = dir.to_string_lossy().into_owned();
        if !dir_str.trim().is_empty() && !config.filesystem.allowlist.directories.contains(&dir_str)
        {
            config.filesystem.allowlist.directories.push(dir_str);
        }
    }

    if let Some(effort) = opts.effort {
        config.sampling.reasoning_budget = Some(effort.default_thinking_budget() as usize);
    }
    Ok(validated_schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_ci_options_apply_bare_tools_dirs_and_effort() {
        let mut cfg = FlmConfig::default();
        cfg.hooks.push(flm_config::hooks::HookConfig {
            event: flm_config::hooks::HookEventName::PreToolUse,
            matcher: flm_config::hooks::HookMatcherConfig::default(),
            kind: flm_config::hooks::HookKindConfig::Command {
                command: "echo hi".to_owned(),
            },
            timeout: None,
            on_error: flm_config::hooks::HookErrorPolicy::Ask,
        });
        let opts = HeadlessCiOptions {
            print_mode: true,
            bare: true,
            allowed_tools: vec!["Read".to_owned(), "LSP".to_owned()],
            disallowed_tools: vec!["Bash".to_owned()],
            max_turns: Some(7),
            max_budget_usd: Some(2.5),
            add_dirs: vec![std::path::PathBuf::from("/tmp/extra_repo")],
            json_schema: Some(
                r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#.to_owned(),
            ),
            effort: Some(flm_config::ReasoningEffortLevel::High),
        };
        let schema = apply_headless_ci_options(&mut cfg, &opts).expect("apply valid ci opts");
        assert!(schema.is_some());
        assert!(cfg.hooks.is_empty(), "--bare must strip hooks");
        assert!(
            cfg.instructions.is_empty(),
            "--bare must strip instructions"
        );
        assert_eq!(cfg.agent.max_turn_steps, 7);
        assert_eq!(cfg.tools.enabled_tools.get("file_read"), Some(&true));
        assert_eq!(cfg.tools.enabled_tools.get("lsp"), Some(&true));
        assert_eq!(cfg.tools.enabled_tools.get("shell"), Some(&false));
        assert_eq!(
            cfg.permissions.evaluate("shell", "ls"),
            Some(flm_config::Decision::Deny)
        );
        assert!(
            cfg.filesystem
                .allowlist
                .directories
                .contains(&"/tmp/extra_repo".to_owned())
        );
        assert_eq!(cfg.sampling.reasoning_budget, Some(16_384));
    }

    #[test]
    fn headless_ci_options_reject_invalid_schema_and_budget() {
        let mut cfg = FlmConfig::default();
        let bad_schema = HeadlessCiOptions {
            json_schema: Some("{not-json".to_owned()),
            ..HeadlessCiOptions::default()
        };
        assert!(apply_headless_ci_options(&mut cfg, &bad_schema).is_err());

        let bad_budget = HeadlessCiOptions {
            max_budget_usd: Some(-1.0),
            ..HeadlessCiOptions::default()
        };
        assert!(apply_headless_ci_options(&mut cfg, &bad_budget).is_err());
    }
}
