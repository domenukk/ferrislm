// verification-level: V8
#![forbid(unsafe_code)]
//! Integration tests for `L132.B.1`: declarative `[agents.<name>]` profiles (`build`, `plan`,
//! `explore`, `verify`, `compaction` + `.flm/agents/*.md`), pattern-matched `[permissions.<tool>]`
//! glob rules (`"cargo test*" = "allow"`, `"git push*" = "ask"`, `"rm -rf *" = "deny"`),
//! `[a] Always allow prefix` auto-persistence via [`HotReloadConfigEngine`], and first-class
//! `[lsp]` and `[formatters]` sections.
#![cfg(test)]
use std::{fs, path::Path};

use flm_config::{
    AgentProfileMode, ConfigLoader, Decision, FlmConfig, HotReloadConfigEngine, HotReloadOutcome,
    LayerPaths, PermissionRuleDecision, SessionExecutionMode, derive_always_allow_prefix,
};
#[test]
fn test_builtin_and_custom_declarative_agent_profiles() -> Result<(), Box<dyn std::error::Error>> {
    let default_cfg = FlmConfig::default();
    // Verify all 5 built-in profiles exist with normative modes and mutation rules
    let build = default_cfg
        .agents
        .get("build")
        .ok_or("missing build profile")?;
    assert_eq!(build.mode, AgentProfileMode::Primary);
    assert!(build.allow_file_mutations);
    assert_eq!(
        build.evaluate_tool_access("edit_file", true, Some("src/lib.rs")),
        None
    );
    let plan = default_cfg
        .agents
        .get("plan")
        .ok_or("missing plan profile")?;
    assert_eq!(plan.mode, AgentProfileMode::Primary);
    assert_eq!(
        plan.execution_mode,
        Some(SessionExecutionMode::PlanReadOnly)
    );
    assert!(!plan.allow_file_mutations);
    assert_eq!(
        plan.evaluate_tool_access("edit_file", true, Some("src/lib.rs")),
        Some(Decision::Deny)
    );
    assert_eq!(
        plan.evaluate_tool_access("write_file", true, Some("src/lib.rs")),
        Some(Decision::Deny)
    );
    assert_eq!(
        plan.evaluate_tool_access("read_file", false, Some("src/lib.rs")),
        None
    );
    let explore = default_cfg
        .agents
        .get("explore")
        .ok_or("missing explore profile")?;
    assert_eq!(explore.mode, AgentProfileMode::Subagent);
    assert!(!explore.allow_file_mutations);
    assert_eq!(
        explore.evaluate_tool_access("shell", false, Some("cargo test")),
        Some(Decision::Deny)
    );
    let verify = default_cfg
        .agents
        .get("verify")
        .ok_or("missing verify profile")?;
    assert_eq!(verify.mode, AgentProfileMode::Subagent);
    assert!(!verify.allow_file_mutations);
    assert_eq!(
        verify.evaluate_tool_access("shell", false, Some("cargo test")),
        None
    );
    assert_eq!(
        verify.evaluate_tool_access("write_file", true, Some("src/lib.rs")),
        Some(Decision::Deny)
    );
    let compaction = default_cfg
        .agents
        .get("compaction")
        .ok_or("missing compaction profile")?;
    assert_eq!(compaction.mode, AgentProfileMode::Hidden);
    assert!(!compaction.allow_file_mutations);
    // Test TOML override of [agents.plan] and custom [agents.security_review]
    let toml_src = r#"
[agents.plan]
model = "gemini-3.8-pro"
temperature = 0.15
thinking_budget = 16384
[agents.security_review]
description = "Dedicated OWASP security reviewer"
mode = "subagent"
model = "edge0-35b"
temperature = 0.0
thinking_budget = 8192
allow_file_mutations = false
allowed_tools = ["read_file", "grep", "codesearch"]
denied_tools = ["shell", "write_file", "edit_file"]
"#;
    let parsed = FlmConfig::from_toml(toml_src)?;
    let custom_plan = parsed.agents.get("plan").ok_or("missing plan")?;
    assert_eq!(custom_plan.model.as_deref(), Some("gemini-3.8-pro"));
    assert_eq!(custom_plan.thinking_budget, Some(16384));
    assert!(!custom_plan.allow_file_mutations);
    let sec = parsed
        .agents
        .get("security_review")
        .ok_or("missing security_review")?;
    assert_eq!(sec.mode, AgentProfileMode::Subagent);
    assert_eq!(sec.thinking_budget, Some(8192));
    assert_eq!(
        sec.evaluate_tool_access("shell", false, Some("ls")),
        Some(Decision::Deny)
    );
    assert_eq!(
        sec.evaluate_tool_access("grep", false, Some("unsafe")),
        None
    );
    Ok(())
}
#[test]
fn test_pattern_matched_permissions_matrix_and_always_allow_prefix_hot_reload()
-> Result<(), Box<dyn std::error::Error>> {
    let toml_src = r#"
[permissions.shell]
"cargo test*" = "allow"
"git status*" = "allow"
"git push*" = "ask"
"rm -rf *" = "deny"
[permissions.edit_file]
"*" = "allow"
"*.env*" = "deny"
"#;
    let cfg = FlmConfig::from_toml(toml_src)?;
    assert_eq!(
        cfg.permissions
            .evaluate("shell", "cargo test -p flm-config -- --nocapture"),
        Some(Decision::Approve)
    );
    assert_eq!(
        cfg.permissions.evaluate("bash", "git status -sb"),
        Some(Decision::Approve)
    );
    assert_eq!(
        cfg.permissions.evaluate("shell", "git push origin main"),
        Some(Decision::AskUser)
    );
    assert_eq!(
        cfg.permissions.evaluate("shell", "rm -rf /tmp/data"),
        Some(Decision::Deny)
    );
    // Compound shell command injection guard: even if first segment matches "allow", a chained "deny" wins!
    assert_eq!(
        cfg.permissions
            .evaluate("shell", "cargo test && rm -rf /important"),
        Some(Decision::Deny)
    );
    assert_eq!(
        cfg.permissions.evaluate("edit_file", "src/main.rs"),
        Some(Decision::Approve)
    );
    assert_eq!(
        cfg.permissions.evaluate("edit_file", ".env.production"),
        Some(Decision::Deny)
    );
    // Test derive_always_allow_prefix and HotReloadConfigEngine::persist_always_allow_prefix
    assert_eq!(
        derive_always_allow_prefix("cargo clippy --workspace --all-targets"),
        "cargo clippy*"
    );
    assert_eq!(
        derive_always_allow_prefix("flutter test test/features/composer"),
        "flutter test*"
    );
    let temp = tempfile::tempdir()?;
    let user_path = temp.path().join("agent.toml");
    fs::write(&user_path, "schema_version = 1\n")?;
    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_path.clone()))
        .with_workdir(temp.path())
        .with_env_prefix(None);
    let engine = HotReloadConfigEngine::new(loader)?;
    // Before persisting [a] Always allow prefix: no rule matches "cargo clippy --workspace"
    assert_eq!(
        engine
            .current_snapshot()
            .config
            .permissions
            .evaluate("shell", "cargo clippy --workspace"),
        None
    );
    let outcome = engine.persist_always_allow_prefix("shell", "cargo clippy --workspace")?;
    match outcome {
        HotReloadOutcome::Applied {
            snapshot,
            unified_diff,
        } => {
            assert!(unified_diff.contains("cargo clippy*"));
            assert_eq!(
                snapshot
                    .config
                    .permissions
                    .evaluate("shell", "cargo clippy --workspace -- -D warnings"),
                Some(Decision::Approve)
            );
        }
        other => return Err(format!("Expected HotReloadOutcome::Applied, got {other:?}").into()),
    }
    // Verify persisted user agent.toml on disk contains the [permissions.shell] rule
    let disk_toml = fs::read_to_string(&user_path)?;
    assert!(
        disk_toml.contains("[permissions.shell]"),
        "disk_toml missing [permissions.shell]:\n{disk_toml}"
    );
    assert!(
        disk_toml.contains("\"cargo clippy*\" = \"allow\"")
            || disk_toml.contains("'cargo clippy*' = \"allow\""),
        "disk_toml missing cargo clippy* allow rule:\n{disk_toml}"
    );
    // Also test persisting an explicit deny rule
    let deny_outcome = engine.persist_permission_rule(
        "shell",
        "git reset --hard*",
        PermissionRuleDecision::Deny,
    )?;
    assert!(matches!(deny_outcome, HotReloadOutcome::Applied { .. }));
    assert_eq!(
        engine
            .current_snapshot()
            .config
            .permissions
            .evaluate("shell", "git reset --hard HEAD~1"),
        Some(Decision::Deny)
    );
    Ok(())
}
#[test]
fn test_first_class_lsp_and_formatters_sections_in_flm_config()
-> Result<(), Box<dyn std::error::Error>> {
    let default_cfg = FlmConfig::default();
    // Built-in LSP defaults
    let (rs_lsp_id, rs_lsp) = default_cfg
        .lsp
        .server_for_path(Path::new("crates/flm-config/src/lib.rs"))
        .ok_or("missing built-in rust-analyzer LSP server")?;
    assert_eq!(rs_lsp_id, "rust-analyzer");
    assert_eq!(rs_lsp.command, "rust-analyzer");
    let (py_lsp_id, _) = default_cfg
        .lsp
        .server_for_path(Path::new("scripts/check.py"))
        .ok_or("missing built-in pyright LSP server")?;
    assert_eq!(py_lsp_id, "pyright");
    // Built-in Formatter defaults
    let (rs_fmt_id, rs_fmt) = default_cfg
        .formatters
        .formatter_for_path(Path::new("crates/flm-config/src/lib.rs"))
        .ok_or("missing built-in rustfmt formatter")?;
    assert_eq!(rs_fmt_id, "rustfmt");
    assert_eq!(rs_fmt.command, "rustfmt");
    // Custom TOML overrides for [lsp] and [formatters]
    let custom_toml = r#"
[lsp]
enabled = true
timeout_ms = 15000
[lsp.rust-analyzer]
command = "ra-multiplex"
args = ["client"]
extensions = ["rs"]
[formatters]
enabled = true
format_on_edit = true
timeout_ms = 8000
[formatters.rustfmt]
command = "cargo"
args = ["fmt", "--"]
extensions = ["rs"]
"#;
    let parsed = FlmConfig::from_toml(custom_toml)?;
    assert_eq!(parsed.lsp.timeout_ms, 15_000);
    let (_, custom_ra) = parsed
        .lsp
        .server_for_path(Path::new("src/main.rs"))
        .ok_or("missing custom rust-analyzer")?;
    assert_eq!(custom_ra.command, "ra-multiplex");
    assert_eq!(custom_ra.args, vec!["client".to_owned()]);
    assert_eq!(parsed.formatters.timeout_ms, 8_000);
    let (_, custom_fmt) = parsed
        .formatters
        .formatter_for_path(Path::new("src/main.rs"))
        .ok_or("missing custom rustfmt")?;
    assert_eq!(custom_fmt.command, "cargo");
    assert_eq!(custom_fmt.args, vec!["fmt".to_owned(), "--".to_owned()]);
    Ok(())
}
