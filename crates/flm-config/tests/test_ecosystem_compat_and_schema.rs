// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L132.A.1`: zero-migration discovery of `.flm/`, `.ferrislm/`,
//! `.claude/`, `.opencode/`, `.cursor/rules/*.mdc`, and `.github/copilot-instructions.md`,
//! hierarchical config precedence & provenance (`flm config show --provenance`), and
//! draft-2020-12 JSON Schema generation (`flm config schema`).
#![cfg(test)]
use std::fs;

use flm_config::{
    AGENT_TOML_SCHEMA_ID, CliOverrides, ConfigLayer, ConfigLoader, Decision, EcosystemSourceKind,
    JSON_SCHEMA_DRAFT_2020_12_URI, LayerPaths, SessionExecutionMode,
    classify_provenance_layer_label, discover_ecosystem_compat, generate_agent_toml_json_schema,
};
#[test]
fn test_zero_migration_discovery_of_claude_opencode_cursor_copilot_and_flm()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path();
    // 1. .github/copilot-instructions.md
    fs::create_dir_all(ws.join(".github"))?;
    fs::write(
        ws.join(".github/copilot-instructions.md"),
        "# Copilot Rules\nAlways write exhaustive Rust tests.",
    )?;
    // 2. .cursor/rules/*.mdc
    fs::create_dir_all(ws.join(".cursor/rules"))?;
    fs::write(
        ws.join(".cursor/rules/rust_style.mdc"),
        "---\ndescription: Rust style guidelines\nglobs: *.rs, crates/**\nalwaysApply: true\n---\nForbid unsafe_code and unwrap.",
    )?;
    // 3. .claude/ (CLAUDE.md, .claude/settings.json, .claude/agents/*.md, .claude/commands/*.md)
    fs::create_dir_all(ws.join(".claude/agents"))?;
    fs::create_dir_all(ws.join(".claude/commands"))?;
    fs::write(
        ws.join("CLAUDE.md"),
        "# Claude Project Memory\nZero technical debt.",
    )?;
    fs::write(
        ws.join(".claude/settings.json"),
        r#"{
            "model": "claude-3-7-sonnet",
            "permissions": {
                "allow": ["Bash(cargo check*)", "Read(*)"],
                "ask": ["Bash(git push*)"],
                "deny": ["Bash(rm -rf *)"]
            }
        }"#,
    )?;
    fs::write(
        ws.join(".claude/agents/auditor.md"),
        "---\ndescription: Security auditor\nmode: subagent\nmodel: edge0-35b\ntemperature: 0.1\nthinking_budget: 4096\nallow_file_mutations: false\n---\nAudit every unsafe block.",
    )?;
    fs::write(
        ws.join(".claude/commands/audit.md"),
        "---\ndescription: Run security audit\nagent: auditor\n---\nPerform a full security review of $ARGUMENTS.",
    )?;
    // 4. .opencode/ (opencode.json, .opencode/agent/*.md, .opencode/command/*.md)
    fs::create_dir_all(ws.join(".opencode/agent"))?;
    fs::create_dir_all(ws.join(".opencode/command"))?;
    fs::write(
        ws.join("opencode.json"),
        r#"{
            // JSONC comment supported
            "model": "opencode-default-model",
            "permission": {
                "bash": {
                    "cargo test*": "allow"
                }
            },
            "agent": {
                "explore": {
                    "model": "edge0-8b-fast",
                    "temperature": 0.05
                }
            }
        }"#,
    )?;
    fs::write(
        ws.join(".opencode/agent/reviewer.md"),
        "---\ndescription: Code reviewer\nmode: subagent\nmodel: gemini-3.8-pro\n---\nReview diffs carefully.",
    )?;
    fs::write(
        ws.join(".opencode/command/review-pr.md"),
        "---\ndescription: Review pull request\nagent: reviewer\n---\nReview PR changes.",
    )?;
    // 5. .flm/ (.flm/agent.toml, .flm/agents/*.md, .flm/agent.local.toml)
    fs::create_dir_all(ws.join(".flm/agents"))?;
    fs::write(
        ws.join(".flm/agent.toml"),
        r#"
[routing]
default = "project-flm-model"
[agents.build]
model = "edge0-35b-coder"
temperature = 0.2
thinking_budget = 8192
"#,
    )?;
    fs::write(
        ws.join(".flm/agents/architect.md"),
        "---\ndescription: System architect\nmode: primary\nmodel: gemini-3.8-ultra\n---\nDesign modular systems.",
    )?;
    let discovered = discover_ecosystem_compat(ws);
    assert!(discovered.copilot_instructions.is_some());
    assert_eq!(discovered.cursor_rules.len(), 1);
    assert_eq!(discovered.claude_md_files.len(), 1);
    assert!(discovered.claude_settings_json.is_some());
    assert_eq!(discovered.claude_agents.len(), 1);
    assert_eq!(discovered.claude_commands.len(), 1);
    assert!(discovered.opencode_json.is_some());
    assert_eq!(discovered.opencode_agents.len(), 1);
    assert_eq!(discovered.opencode_commands.len(), 1);
    assert_eq!(discovered.flm_agents.len(), 1);
    let user_toml = temp.path().join("user_agent.toml");
    fs::write(&user_toml, "[routing]\ndefault = \"global-user-model\"\n")?;
    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml))
        .with_workdir(ws)
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let resolved = loader.load()?;
    // Project (.flm/agent.toml) overrides Ecosystem Compat (opencode.json & .claude/settings.json) and Global (user_agent.toml)
    assert_eq!(resolved.config.routing.default, "project-flm-model");
    let routing_prov = resolved
        .provenance
        .get("routing.default")
        .ok_or("missing routing.default provenance")?;
    assert_eq!(routing_prov.layer, ConfigLayer::Workspace);
    assert_eq!(
        classify_provenance_layer_label(
            routing_prov.layer.display_name(),
            routing_prov.source.as_deref()
        ),
        "Project (.flm/agent.toml)"
    );
    // Verify instructions discovered from Copilot, Cursor (.mdc), and CLAUDE.md
    assert!(
        resolved
            .config
            .instructions
            .iter()
            .any(|i| i.kind == EcosystemSourceKind::CopilotInstructions
                && i.content.contains("Always write exhaustive Rust tests."))
    );
    assert!(
        resolved
            .config
            .instructions
            .iter()
            .any(|i| i.kind == EcosystemSourceKind::CursorRule
                && i.description.as_deref() == Some("Rust style guidelines")
                && i.globs.contains(&"*.rs".to_owned()))
    );
    assert!(resolved.config.instructions.iter().any(
        |i| i.kind == EcosystemSourceKind::Claude && i.content.contains("Zero technical debt.")
    ));
    // Verify permissions merged from both .claude/settings.json and opencode.json
    assert_eq!(
        resolved
            .config
            .permissions
            .evaluate("shell", "cargo check --workspace"),
        Some(Decision::Approve)
    );
    assert_eq!(
        resolved
            .config
            .permissions
            .evaluate("shell", "cargo test --all"),
        Some(Decision::Approve)
    );
    assert_eq!(
        resolved
            .config
            .permissions
            .evaluate("shell", "git push origin main"),
        Some(Decision::AskUser)
    );
    assert_eq!(
        resolved
            .config
            .permissions
            .evaluate("shell", "rm -rf /tmp/build"),
        Some(Decision::Deny)
    );
    // Verify agents discovered from .claude/agents, .opencode/agent, opencode.json, .flm/agents, and .flm/agent.toml
    let auditor = resolved
        .config
        .agents
        .get("auditor")
        .ok_or("missing auditor agent")?;
    assert_eq!(auditor.model.as_deref(), Some("edge0-35b"));
    assert_eq!(auditor.thinking_budget, Some(4096));
    assert!(!auditor.allow_file_mutations);
    let reviewer = resolved
        .config
        .agents
        .get("reviewer")
        .ok_or("missing reviewer agent")?;
    assert_eq!(reviewer.model.as_deref(), Some("gemini-3.8-pro"));
    let architect = resolved
        .config
        .agents
        .get("architect")
        .ok_or("missing architect agent")?;
    assert_eq!(architect.model.as_deref(), Some("gemini-3.8-ultra"));
    let build = resolved
        .config
        .agents
        .get("build")
        .ok_or("missing build agent")?;
    assert_eq!(build.model.as_deref(), Some("edge0-35b-coder"));
    assert_eq!(build.thinking_budget, Some(8192));
    // Verify custom slash commands discovered from .claude/commands and .opencode/command
    assert!(resolved.config.agents.commands.contains_key("audit"));
    assert!(resolved.config.agents.commands.contains_key("review-pr"));
    Ok(())
}
#[test]
fn test_full_hierarchical_precedence_chain_and_provenance_labels()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let ws = temp.path();
    let user_toml = ws.join("global_user.toml");
    // Global layer
    fs::write(
        &user_toml,
        r#"
[routing]
default = "from-global"
title_generation = "from-global"
"#,
    )?;
    // Ecosystem Compat (.opencode)
    fs::write(ws.join("opencode.json"), r#"{"model": "from-opencode"}"#)?;
    // Project (.flm/agent.toml)
    fs::create_dir_all(ws.join(".flm"))?;
    fs::write(
        ws.join(".flm/agent.toml"),
        r#"
[routing]
default = "from-project-flm"
"#,
    )?;
    // Local Override (.flm/agent.local.toml)
    fs::write(
        ws.join(".flm/agent.local.toml"),
        r#"
[routing]
default = "from-local-override"
"#,
    )?;
    let loader_local = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_toml))
        .with_workdir(ws)
        .with_workspace_trusted(true)
        .with_env_prefix(None);
    let res_local = loader_local.load()?;
    assert_eq!(res_local.config.routing.default, "from-local-override");
    let local_prov = res_local
        .provenance
        .get("routing.default")
        .ok_or("missing routing.default provenance")?;
    assert_eq!(
        classify_provenance_layer_label(
            local_prov.layer.display_name(),
            local_prov.source.as_deref()
        ),
        "Local Override (.flm/agent.local.toml)"
    );
    // Env Vars (FLM_*) override Local Override
    let loader_env = loader_local.with_custom_env(Some(vec![(
        "FLM_ROUTING__DEFAULT".to_owned(),
        "from-env-var".to_owned(),
    )]));
    let loader_env = loader_env.with_env_prefix(Some("FLM_".to_owned()));
    let res_env = loader_env.load()?;
    assert_eq!(res_env.config.routing.default, "from-env-var");
    // CLI Flags override Env Vars
    let loader_cli = loader_env.with_cli_overrides(Some(CliOverrides {
        default_backend: Some("from-cli-flag".to_owned()),
        execution_mode: Some(SessionExecutionMode::PlanReadOnly),
        ..CliOverrides::default()
    }));
    let res_cli = loader_cli.load()?;
    assert_eq!(res_cli.config.routing.default, "from-cli-flag");
    assert_eq!(
        res_cli.config.execution.default_mode,
        SessionExecutionMode::PlanReadOnly
    );
    Ok(())
}
#[test]
fn test_flm_config_schema_emits_draft_2020_12_json_schema() {
    let schema = generate_agent_toml_json_schema();
    assert_eq!(
        schema.get("$schema").and_then(serde_json::Value::as_str),
        Some(JSON_SCHEMA_DRAFT_2020_12_URI)
    );
    assert_eq!(
        schema.get("$id").and_then(serde_json::Value::as_str),
        Some(AGENT_TOML_SCHEMA_ID)
    );
    let props = schema
        .get("properties")
        .and_then(serde_json::Value::as_object);
    assert!(props.is_some());
    if let Some(p) = props {
        for section in [
            "schema_version",
            "execution",
            "agents",
            "permissions",
            "lsp",
            "formatters",
            "instructions",
            "mcp",
            "tools",
            "policy",
            "keybindings",
        ] {
            assert!(
                p.contains_key(section),
                "JSON Schema missing top-level property '{section}'"
            );
        }
    }
}
