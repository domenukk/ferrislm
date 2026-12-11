#![forbid(unsafe_code)]
//! Hierarchical configuration loader and ecosystem compatibility discovery (`L132.A.1`, `L132.B.1`).
//!
//! Discovers `.flm/`, `.ferrislm/`, `.claude/`, `.opencode/`, `.cursor/rules/*.mdc`, and
//! `.github/copilot-instructions.md` assets, classifies provenance, and generates draft-2020-12 JSON Schema.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

pub use crate::{
    agent_profiles::{
        AgentProfileConfig, AgentProfileMode, AgentsConfig, CustomCommandConfig,
        EcosystemSourceKind, FormatterRuleConfig, FormattersConfig, InstructionDocument, LspConfig,
        LspServerConfig, PermissionRuleDecision, PermissionsMatrixConfig, ToolPermissionRules,
        glob_match,
    },
    loader_memory::{
        DiscoveredMemoryTopic, MEMORY_MD_FILENAME, MEMORY_TOPICS_DIRNAME, ParsedMemoryFrontmatter,
        SOUL_MD_FILENAME, USER_MD_FILENAME, default_global_flm_config_dirs,
        parse_memory_topic_markdown,
    },
    precedence::{
        CliOverrides, ConfigLoader, ConversationConfigOverride, DiscoveredWorkspaceFiles,
        ResolvedConfig, discover_workspace_files, find_project_root,
    },
};
use crate::{
    error::ConfigError,
    loader_memory::{
        collect_ext_files, discover_persona_and_memory_in_dir, parse_csv_list, split_frontmatter,
    },
    provenance::{ConfigLayer, ProvenanceTracker},
    schema::{FlmConfig, SessionExecutionMode},
    store::LayerDocument,
};
pub mod claude_imports;
pub use claude_imports::{
    AGENTS_DIR_NAME, CLAUDE_DIR_NAME, ClaudeSettingsHooksAndEnv, FLM_DIR_NAME,
    MAX_IMPORTED_FILE_BYTES, MAX_INSTRUCTION_IMPORT_DEPTH, RULES_SUBDIR_NAME,
    ResolvedInstructionImports, SKILLS_SUBDIR_NAME, discover_nested_and_global_skill_dirs,
    discover_path_scoped_rules, discover_path_scoped_rules_with_globals,
    filter_rules_for_touched_paths, parse_claude_settings_hooks_and_env, parse_path_scoped_rule,
    resolve_instruction_imports,
};

/// Canonical JSON Schema draft-2020-12 URI emitted by `flm config schema`.
pub const JSON_SCHEMA_DRAFT_2020_12_URI: &str = "https://json-schema.org/draft/2020-12/schema";
/// Schema identifier URI for `agent.toml`.
pub const AGENT_TOML_SCHEMA_ID: &str = "https://ferrislm.dev/schemas/agent.toml.schema.json";
/// Zero-migration ecosystem and project assets discovered in a workspace (`L132.A.1`, `L138.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DiscoveredEcosystemAssets {
    /// Discovered `.flm` directory if present.
    pub flm_dir: Option<PathBuf>,
    /// Discovered `.ferrislm` directory if present.
    pub ferrislm_dir: Option<PathBuf>,
    /// Primary project `agent.toml` (`.flm/agent.toml`, `.ferrislm/agent.toml`, or `agent.toml`).
    pub project_agent_toml: Option<PathBuf>,
    /// Gitignored local override (`.flm/agent.local.toml`, `.ferrislm/agent.local.toml`, or `agent.local.toml`).
    pub local_override_toml: Option<PathBuf>,
    /// Project `mcp.json` (`.flm/mcp.json`, `.ferrislm/mcp.json`, or `mcp.json`).
    pub project_mcp_json: Option<PathBuf>,
    /// Native `.flm/agents/*.md` and `.ferrislm/agents/*.md` profile definitions.
    pub flm_agents: Vec<PathBuf>,
    /// Native `.flm/commands/*.md` and `.ferrislm/commands/*.md` slash command definitions.
    pub flm_commands: Vec<PathBuf>,
    /// Discovered `CLAUDE.md` and `.claude/CLAUDE.md` files.
    pub claude_md_files: Vec<PathBuf>,
    /// Discovered `.claude/settings.json` file.
    pub claude_settings_json: Option<PathBuf>,
    /// Discovered `.claude/agents/*.md` files.
    pub claude_agents: Vec<PathBuf>,
    /// Discovered `.claude/commands/*.md` files.
    pub claude_commands: Vec<PathBuf>,
    /// Discovered `opencode.json` or `.opencode/opencode.json` file.
    pub opencode_json: Option<PathBuf>,
    /// Discovered `.opencode/agent/*.md` and `.opencode/agents/*.md` files.
    pub opencode_agents: Vec<PathBuf>,
    /// Discovered `.opencode/command/*.md` and `.opencode/commands/*.md` files.
    pub opencode_commands: Vec<PathBuf>,
    /// Discovered `.cursor/rules/*.mdc` files.
    pub cursor_rules: Vec<PathBuf>,
    /// Discovered `.github/copilot-instructions.md` file.
    pub copilot_instructions: Option<PathBuf>,
    /// Discovered persona & tone Markdown (`SOUL.md` from `~/.config/flm/` or `.flm/` / `.ferrislm/`).
    pub soul_md: Option<String>,
    /// Discovered user profile Markdown (`USER.md` from `~/.config/flm/` or `.flm/` / `.ferrislm/`).
    pub user_md: Option<String>,
    /// Discovered pinned core memory Markdown (`MEMORY.md` from `~/.config/flm/` or `.flm/` / `.ferrislm/`).
    pub memory_md: Option<String>,
    /// Discovered progressive-disclosure memory topics (`~/.config/flm/memory/*.md` and `.flm/memory/*.md`).
    pub memory_topics: Vec<DiscoveredMemoryTopic>,
}
/// Discovers workspace and global ecosystem compatibility and memory assets.
///
/// Scans `.flm/`, `.ferrislm/`, `.claude/`, `.opencode/`, `.cursor/rules/*.mdc`,
/// `.github/copilot-instructions.md`, and `SOUL.md`/`USER.md`/`MEMORY.md`/`memory/*.md`
/// across global config directories and from `workdir` up to the project root.
#[must_use]
pub fn discover_ecosystem_compat(workdir: &Path) -> DiscoveredEcosystemAssets {
    let globals = default_global_flm_config_dirs();
    discover_ecosystem_compat_with_globals(workdir, &globals)
}
/// Discovers ecosystem and Markdown memory assets using an explicit optional global config directory (`L138.A.1`).
#[must_use]
pub fn discover_ecosystem_compat_with_global(
    workdir: &Path,
    global_config_dir: Option<&Path>,
) -> DiscoveredEcosystemAssets {
    let globals: Vec<PathBuf> = global_config_dir
        .into_iter()
        .map(Path::to_path_buf)
        .collect();
    discover_ecosystem_compat_with_globals(workdir, &globals)
}
fn discover_ecosystem_compat_with_globals(
    workdir: &Path,
    global_dirs: &[PathBuf],
) -> DiscoveredEcosystemAssets {
    let trust_store = crate::workspace::WorkspaceTrustStore::load_default();
    discover_ecosystem_compat_with_trust_store(workdir, global_dirs, &trust_store)
}

/// Discovers workspace and global ecosystem compatibility assets while filtering untrusted parent
/// directories when `workdir` is trusted (`SEC-06`).
#[must_use]
pub fn discover_ecosystem_compat_with_trust_store(
    workdir: &Path,
    global_dirs: &[PathBuf],
    trust_store: &crate::workspace::WorkspaceTrustStore,
) -> DiscoveredEcosystemAssets {
    let current = if workdir.is_relative() {
        std::env::current_dir()
            .unwrap_or_else(|err| {
                tracing::debug!("current_dir failed in discover_ecosystem_compat: {err}");
                PathBuf::from(".")
            })
            .join(workdir)
    } else {
        workdir.to_path_buf()
    };
    let root = find_project_root(&current);
    let current_trusted = trust_store.is_trusted(&current);
    let mut chain = Vec::new();
    let mut dir = current.as_path();
    loop {
        if !current_trusted || trust_store.is_trusted(dir) {
            chain.push(dir.to_path_buf());
        }
        if dir == root.as_path() {
            break;
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
    }
    // Evaluate from project root down to workdir so closer directories win on single-file slots.
    chain.reverse();
    let mut assets = DiscoveredEcosystemAssets::default();
    for gdir in global_dirs {
        discover_persona_and_memory_in_dir(
            gdir,
            "~/.config/flm",
            &mut assets.soul_md,
            &mut assets.user_md,
            &mut assets.memory_md,
            &mut assets.memory_topics,
        );
    }
    for d in &chain {
        discover_native_assets_in_dir(d, &mut assets);
        discover_third_party_assets_in_dir(d, &mut assets);
    }
    assets
}

fn discover_native_assets_in_dir(d: &Path, assets: &mut DiscoveredEcosystemAssets) {
    if d.join(".flm").is_dir() {
        assets.flm_dir = Some(d.join(".flm"));
    }
    if d.join(".ferrislm").is_dir() {
        assets.ferrislm_dir = Some(d.join(".ferrislm"));
    }
    for (sub, label) in [("", ""), (".ferrislm", ".ferrislm"), (".flm", ".flm")] {
        let target_dir = if sub.is_empty() {
            d.to_path_buf()
        } else {
            d.join(sub)
        };
        discover_persona_and_memory_in_dir(
            &target_dir,
            label,
            &mut assets.soul_md,
            &mut assets.user_md,
            &mut assets.memory_md,
            &mut assets.memory_topics,
        );
    }
    for candidate in [
        d.join("agent.toml"),
        d.join(".ferrislm").join("agent.toml"),
        d.join(".flm").join("agent.toml"),
    ] {
        if candidate.is_file() {
            assets.project_agent_toml = Some(candidate);
        }
    }
    for candidate in [
        d.join("agent.local.toml"),
        d.join(".ferrislm").join("agent.local.toml"),
        d.join(".flm").join("agent.local.toml"),
    ] {
        if candidate.is_file() {
            assets.local_override_toml = Some(candidate);
        }
    }
    for candidate in [
        d.join("mcp.json"),
        d.join(".ferrislm").join("mcp.json"),
        d.join(".flm").join("mcp.json"),
    ] {
        if candidate.is_file() {
            assets.project_mcp_json = Some(candidate);
        }
    }
    collect_ext_files(
        &d.join(".ferrislm").join("agents"),
        "md",
        &mut assets.flm_agents,
    );
    collect_ext_files(&d.join(".flm").join("agents"), "md", &mut assets.flm_agents);
    collect_ext_files(
        &d.join(".ferrislm").join("commands"),
        "md",
        &mut assets.flm_commands,
    );
    collect_ext_files(
        &d.join(".flm").join("commands"),
        "md",
        &mut assets.flm_commands,
    );
}

fn discover_third_party_assets_in_dir(d: &Path, assets: &mut DiscoveredEcosystemAssets) {
    for claude_md in [d.join("CLAUDE.md"), d.join(".claude").join("CLAUDE.md")] {
        if claude_md.is_file() && !assets.claude_md_files.contains(&claude_md) {
            assets.claude_md_files.push(claude_md);
        }
    }
    let claude_settings = d.join(".claude").join("settings.json");
    if claude_settings.is_file() {
        assets.claude_settings_json = Some(claude_settings);
    }
    collect_ext_files(
        &d.join(".claude").join("agents"),
        "md",
        &mut assets.claude_agents,
    );
    collect_ext_files(
        &d.join(".claude").join("commands"),
        "md",
        &mut assets.claude_commands,
    );
    for oc_json in [
        d.join("opencode.json"),
        d.join(".opencode").join("opencode.json"),
    ] {
        if oc_json.is_file() {
            assets.opencode_json = Some(oc_json);
        }
    }
    collect_ext_files(
        &d.join(".opencode").join("agent"),
        "md",
        &mut assets.opencode_agents,
    );
    collect_ext_files(
        &d.join(".opencode").join("agents"),
        "md",
        &mut assets.opencode_agents,
    );
    collect_ext_files(
        &d.join(".opencode").join("command"),
        "md",
        &mut assets.opencode_commands,
    );
    collect_ext_files(
        &d.join(".opencode").join("commands"),
        "md",
        &mut assets.opencode_commands,
    );
    collect_ext_files(
        &d.join(".cursor").join("rules"),
        "mdc",
        &mut assets.cursor_rules,
    );
    let copilot = d.join(".github").join("copilot-instructions.md");
    if copilot.is_file() {
        assets.copilot_instructions = Some(copilot);
    }
}

/// Fails with a hard error if legacy `FLM_CPU_THREADS` environment variable is set (`L141.A.2`).
///
/// # Errors
/// Returns [`ConfigError::LegacyEnvVarSet`] naming `[cpu] threads` when `FLM_CPU_THREADS` is present.
pub fn check_flm_cpu_threads_env() -> Result<(), ConfigError> {
    if std::env::var_os("FLM_CPU_THREADS").is_some() {
        return Err(ConfigError::LegacyEnvVarSet {
            legacy_var: "FLM_CPU_THREADS".to_owned(),
            replacement_var: "[cpu] threads".to_owned(),
        });
    }
    Ok(())
}

/// Overrides CPU threading configuration from CLI flags (`--threads`, `--threads-batch`).
pub fn apply_cpu_cli_overrides(
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
    threads: Option<usize>,
    threads_batch: Option<usize>,
) {
    if let Some(t) = threads {
        config.cpu.threads = Some(t);
        provenance.record("cpu.threads", ConfigLayer::CliFlag, Some("cli"));
    }
    if let Some(tb) = threads_batch {
        config.cpu.threads_batch = Some(tb);
        provenance.record("cpu.threads_batch", ConfigLayer::CliFlag, Some("cli"));
    }
}

impl ResolvedConfig {
    /// Overrides CPU threading configuration from CLI flags (`--threads`, `--threads-batch`).
    pub fn apply_cpu_cli_overrides(
        &mut self,
        threads: Option<usize>,
        threads_batch: Option<usize>,
    ) {
        apply_cpu_cli_overrides(
            &mut self.config,
            &mut self.provenance,
            threads,
            threads_batch,
        );
    }
}

/// Loads Ecosystem Compat, Project, and Local Override layers in precedence order.
///
/// Enforces [`crate::workspace::WorkspaceTrustStore`] restrictions on untrusted repositories (`SEC-06`).
///
/// # Errors
/// Returns [`ConfigError`] if an explicit project or local override TOML fails validation.
pub fn load_ecosystem_and_project_layers(
    workdir: &Path,
    store_workspace_doc: Option<LayerDocument>,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> Result<(), ConfigError> {
    let trusted =
        crate::workspace::WorkspaceTrustStore::load_default().is_workdir_and_root_trusted(workdir);
    load_ecosystem_and_project_layers_with_trust(
        workdir,
        store_workspace_doc,
        trusted,
        config,
        provenance,
    )
}

/// Loads zero-migration Ecosystem Compat, Project (`.flm` / `.ferrislm`), and Local Override layers
/// with an explicit `workspace_trusted` flag (`SEC-06`).
///
/// # Errors
/// Returns [`ConfigError`] if an explicit project or local override TOML fails validation.
pub fn load_ecosystem_and_project_layers_with_trust(
    workdir: &Path,
    store_workspace_doc: Option<LayerDocument>,
    workspace_trusted: bool,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> Result<(), ConfigError> {
    check_flm_cpu_threads_env()?;
    for key in [
        "cpu.threads",
        "cpu.threads_batch",
        "cpu.poll_us",
        "cpu.affinity",
        "cpu.priority",
    ] {
        if provenance.get(key).is_none() {
            provenance.record(key, ConfigLayer::Default, None);
        }
    }
    let baseline = crate::workspace::WorkspaceSecurityBaseline::capture(config);
    let assets = discover_ecosystem_compat(workdir);
    load_ecosystem_compat_stage(workdir, workspace_trusted, &assets, config, provenance);
    load_project_and_local_stages(&assets, store_workspace_doc, config, provenance)?;
    baseline.enforce(workspace_trusted, config);
    Ok(())
}

fn load_ecosystem_compat_stage(
    workdir: &Path,
    workspace_trusted: bool,
    assets: &DiscoveredEcosystemAssets,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    if let Some(ref copilot_path) = assets.copilot_instructions
        && let Ok(text) = fs::read_to_string(copilot_path)
    {
        let src = copilot_path.to_string_lossy().into_owned();
        config.instructions.push(InstructionDocument {
            source_path: src.clone(),
            kind: EcosystemSourceKind::CopilotInstructions,
            description: Some("GitHub Copilot repository instructions".to_owned()),
            globs: Vec::new(),
            always_apply: true,
            content: text.trim().to_owned(),
        });
        provenance.record(
            "instructions.copilot_instructions",
            ConfigLayer::Workspace,
            Some(&src),
        );
    }
    for mdc_path in &assets.cursor_rules {
        match fs::read_to_string(mdc_path) {
            Ok(raw) => {
                let src = mdc_path.to_string_lossy().into_owned();
                let stem = mdc_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("rule");
                let doc = parse_cursor_mdc_rule(&raw, &src);
                config.instructions.push(doc);
                provenance.record(
                    &format!("instructions.cursor_rules.{stem}"),
                    ConfigLayer::Workspace,
                    Some(&src),
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %mdc_path.display(), "Skipping unreadable cursor rule");
            }
        }
    }
    let project_root = find_project_root(workdir);
    for claude_md in &assets.claude_md_files {
        match fs::read_to_string(claude_md) {
            Ok(raw) => {
                let src = claude_md.to_string_lossy().into_owned();
                let content = if workspace_trusted {
                    resolve_instruction_imports(&raw, claude_md, &project_root)
                        .content
                        .trim()
                        .to_owned()
                } else {
                    raw.trim().to_owned()
                };
                config.instructions.push(InstructionDocument {
                    source_path: src.clone(),
                    kind: EcosystemSourceKind::Claude,
                    description: Some("CLAUDE.md project instructions".to_owned()),
                    globs: Vec::new(),
                    always_apply: true,
                    content,
                });
                provenance.record("instructions.claude_md", ConfigLayer::Workspace, Some(&src));
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %claude_md.display(), "Skipping unreadable CLAUDE.md");
            }
        }
    }
    if workspace_trusted {
        config
            .instructions
            .extend(discover_path_scoped_rules(&project_root));
    }
    if let Some(ref settings_path) = assets.claude_settings_json
        && let Ok(raw) = fs::read_to_string(settings_path)
    {
        let src = settings_path.to_string_lossy().into_owned();
        apply_claude_settings_json(&raw, &src, config, provenance);
    }
    for cmd_path in &assets.claude_commands {
        load_markdown_command_file(cmd_path, config, provenance);
    }
    for agent_path in &assets.claude_agents {
        load_markdown_agent_file(agent_path, config, provenance);
    }
    if let Some(ref oc_path) = assets.opencode_json
        && let Ok(raw) = fs::read_to_string(oc_path)
    {
        let src = oc_path.to_string_lossy().into_owned();
        apply_opencode_json(&raw, &src, config, provenance);
    }
    for cmd_path in &assets.opencode_commands {
        load_markdown_command_file(cmd_path, config, provenance);
    }
    for agent_path in &assets.opencode_agents {
        load_markdown_agent_file(agent_path, config, provenance);
    }
}

fn load_project_and_local_stages(
    assets: &DiscoveredEcosystemAssets,
    store_workspace_doc: Option<LayerDocument>,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> Result<(), ConfigError> {
    // Stage 2: Project layer (.flm/agent.toml > .ferrislm/agent.toml > store workspace > ./agent.toml)
    let mut project_loaded = false;
    if let Some(ref agent_path) = assets.project_agent_toml {
        let path_str = agent_path.to_string_lossy();
        if path_str.ends_with(".flm/agent.toml")
            || path_str.ends_with(".flm\\agent.toml")
            || path_str.ends_with(".ferrislm/agent.toml")
            || path_str.ends_with(".ferrislm\\agent.toml")
        {
            match fs::read_to_string(agent_path) {
                Ok(content) => {
                    let src = path_str.into_owned();
                    crate::precedence::merge_layer_strict(
                        &content,
                        &src,
                        ConfigLayer::Workspace,
                        config,
                        provenance,
                    )?;
                    project_loaded = true;
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %agent_path.display(), "Skipping unreadable project agent.toml");
                }
            }
        }
    }
    if !project_loaded {
        if let Some(doc) = store_workspace_doc {
            crate::precedence::merge_layer_strict(
                &doc.text,
                &doc.source,
                ConfigLayer::Workspace,
                config,
                provenance,
            )?;
        } else if let Some(ref agent_path) = assets.project_agent_toml
            && let Ok(content) = fs::read_to_string(agent_path)
        {
            let src = agent_path.to_string_lossy().into_owned();
            crate::precedence::merge_layer_strict(
                &content,
                &src,
                ConfigLayer::Workspace,
                config,
                provenance,
            )?;
        }
    }
    for cmd_path in &assets.flm_commands {
        load_markdown_command_file(cmd_path, config, provenance);
    }
    for agent_path in &assets.flm_agents {
        load_markdown_agent_file(agent_path, config, provenance);
    }
    if let Some(ref mcp_path) = assets.project_mcp_json
        && let Ok(content) = fs::read_to_string(mcp_path)
    {
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            config.mcp.import_mcp_json(trimmed)?;
            let src = mcp_path.to_string_lossy().into_owned();
            provenance.record("mcp.servers", ConfigLayer::Workspace, Some(&src));
        }
    }
    // Stage 3: Local Override (.flm/agent.local.toml, .ferrislm/agent.local.toml, agent.local.toml)
    if let Some(ref local_path) = assets.local_override_toml
        && let Ok(raw) = fs::read_to_string(local_path)
        && let Ok(mut doc) = toml::from_str::<toml::Table>(&raw)
    {
        doc.remove("secrets");
        if !doc.is_empty()
            && let Ok(cleaned_toml) = toml::to_string(&doc)
        {
            let src = local_path.to_string_lossy().into_owned();
            crate::precedence::merge_layer_strict(
                &cleaned_toml,
                &src,
                ConfigLayer::Workspace,
                config,
                provenance,
            )?;
        }
    }
    Ok(())
}
fn apply_claude_settings_json(
    raw: &str,
    src: &str,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        tracing::warn!(source = %src, "Failed to parse .claude/settings.json as JSON");
        return;
    };
    if let Some(model) = val.get("model").and_then(serde_json::Value::as_str) {
        model.clone_into(&mut config.routing.default);
        provenance.record("routing.default", ConfigLayer::Workspace, Some(src));
    }
    if let Some(perms) = val
        .get("permissions")
        .and_then(serde_json::Value::as_object)
    {
        for (bucket, decision) in [
            ("allow", PermissionRuleDecision::Allow),
            ("ask", PermissionRuleDecision::Ask),
            ("deny", PermissionRuleDecision::Deny),
        ] {
            if let Some(arr) = perms.get(bucket).and_then(serde_json::Value::as_array) {
                for item in arr.iter().filter_map(serde_json::Value::as_str) {
                    let (tool, pat) = parse_claude_permission_spec(item);
                    config.permissions.set_rule(&tool, &pat, decision);
                    provenance.record(
                        &format!("permissions.{tool}.{pat}"),
                        ConfigLayer::Workspace,
                        Some(src),
                    );
                }
            }
        }
    }
    if val.get("mcpServers").is_some()
        && let Err(err) = config.mcp.import_mcp_json(raw)
    {
        tracing::debug!(source = %src, error = %err, "Ignoring non-standard mcpServers in .claude/settings.json");
    } else if val.get("mcpServers").is_some() {
        provenance.record("mcp.servers", ConfigLayer::Workspace, Some(src));
    }
    let parsed_hooks = parse_claude_settings_hooks_and_env(raw);
    if !parsed_hooks.hooks.is_empty() {
        config.hooks =
            crate::hooks::HookConfig::resolve_scopes(&[&config.hooks, &parsed_hooks.hooks]);
        provenance.record("hooks", ConfigLayer::Workspace, Some(src));
    }
}
fn parse_claude_permission_spec(spec: &str) -> (String, String) {
    let trimmed = spec.trim();
    if let Some(open) = trimmed.find('(')
        && trimmed.ends_with(')')
    {
        let raw_tool = trimmed[..open].trim();
        let inner = trimmed[open + 1..trimmed.len() - 1].trim();
        let inner_clean = inner.strip_prefix(':').unwrap_or(inner).trim();
        let tool = match raw_tool.to_ascii_lowercase().as_str() {
            "bash" | "shell" => "shell".to_owned(),
            "read" => "read_file".to_owned(),
            "edit" | "multiedit" => "edit_file".to_owned(),
            "write" => "write_file".to_owned(),
            other => other.to_owned(),
        };
        let pattern = if inner_clean.is_empty() {
            "*".to_owned()
        } else {
            inner_clean.replace(':', " ")
        };
        return (tool, pattern);
    }
    ("shell".to_owned(), trimmed.to_owned())
}
fn apply_opencode_json(
    raw: &str,
    src: &str,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    let cleaned = strip_jsonc_comments(raw);
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&cleaned) else {
        tracing::warn!(source = %src, "Failed to parse opencode.json");
        return;
    };
    if let Some(model) = val.get("model").and_then(serde_json::Value::as_str) {
        model.clone_into(&mut config.routing.default);
        provenance.record("routing.default", ConfigLayer::Workspace, Some(src));
    }
    if let Some(inst_arr) = val
        .get("instructions")
        .and_then(serde_json::Value::as_array)
    {
        for item in inst_arr.iter().filter_map(serde_json::Value::as_str) {
            config.instructions.push(InstructionDocument {
                source_path: src.to_owned(),
                kind: EcosystemSourceKind::OpenCode,
                description: Some(format!("opencode.json instruction ref: {item}")),
                globs: vec![item.to_owned()],
                always_apply: true,
                content: item.to_owned(),
            });
        }
        provenance.record("instructions.opencode", ConfigLayer::Workspace, Some(src));
    }
    apply_opencode_permissions(&val, src, config, provenance);
    apply_opencode_agents(&val, src, config, provenance);
}

fn apply_opencode_permissions(
    val: &serde_json::Value,
    src: &str,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    for perm_key in ["permission", "permissions"] {
        if let Some(perm_obj) = val.get(perm_key).and_then(serde_json::Value::as_object) {
            for (raw_tool, rule_val) in perm_obj {
                let tool = if raw_tool == "bash" {
                    "shell"
                } else {
                    raw_tool.as_str()
                };
                if let Some(single_str) = rule_val.as_str()
                    && let Ok(dec) = PermissionRuleDecision::from_str(single_str)
                {
                    config.permissions.set_rule(tool, "*", dec);
                    provenance.record(
                        &format!("permissions.{tool}.*"),
                        ConfigLayer::Workspace,
                        Some(src),
                    );
                } else if let Some(rule_map) = rule_val.as_object() {
                    for (pat, dec_val) in rule_map {
                        if let Some(dec_str) = dec_val.as_str()
                            && let Ok(dec) = PermissionRuleDecision::from_str(dec_str)
                        {
                            config.permissions.set_rule(tool, pat, dec);
                            provenance.record(
                                &format!("permissions.{tool}.{pat}"),
                                ConfigLayer::Workspace,
                                Some(src),
                            );
                        }
                    }
                }
            }
        }
    }
}

fn apply_opencode_agents(
    val: &serde_json::Value,
    src: &str,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    for agent_key in ["agent", "agents"] {
        if let Some(agent_obj) = val.get(agent_key).and_then(serde_json::Value::as_object) {
            for (name, spec) in agent_obj {
                if let Some(spec_map) = spec.as_object() {
                    let mut profile =
                        config
                            .agents
                            .get(name)
                            .cloned()
                            .unwrap_or_else(|| AgentProfileConfig {
                                name: name.clone(),
                                description: format!("OpenCode profile '{name}'"),
                                mode: AgentProfileMode::All,
                                model: None,
                                temperature: None,
                                top_p: None,
                                thinking_budget: None,
                                max_tokens: None,
                                max_steps: None,
                                execution_mode: Some(SessionExecutionMode::Standard),
                                allow_file_mutations: name != "plan" && name != "explore",
                                allowed_tools: Vec::new(),
                                denied_tools: Vec::new(),
                                permissions: BTreeMap::new(),
                                system_prompt: None,
                                source_path: Some(src.to_owned()),
                                isolation: crate::AgentIsolationMode::None,
                                memory_scope: crate::AgentMemoryScope::None,
                                background: false,
                                effort: None,
                            });
                    if let Some(desc) = spec_map
                        .get("description")
                        .and_then(serde_json::Value::as_str)
                    {
                        desc.clone_into(&mut profile.description);
                    }
                    if let Some(m) = spec_map.get("model").and_then(serde_json::Value::as_str) {
                        profile.model = Some(m.to_owned());
                        provenance.record(
                            &format!("agents.{name}.model"),
                            ConfigLayer::Workspace,
                            Some(src),
                        );
                    }
                    if let Some(t) = spec_map
                        .get("temperature")
                        .and_then(serde_json::Value::as_f64)
                    {
                        let tf = f32::from_str(&format!("{t:.4}")).unwrap_or(0.0);
                        profile.temperature = Some(tf);
                        provenance.record(
                            &format!("agents.{name}.temperature"),
                            ConfigLayer::Workspace,
                            Some(src),
                        );
                    }
                    if let Some(p) = spec_map.get("prompt").and_then(serde_json::Value::as_str) {
                        profile.system_prompt = Some(p.to_owned());
                        provenance.record(
                            &format!("agents.{name}.system_prompt"),
                            ConfigLayer::Workspace,
                            Some(src),
                        );
                    }
                    profile.source_path = Some(src.to_owned());
                    config.agents.upsert_profile(profile);
                    provenance.record(&format!("agents.{name}"), ConfigLayer::Workspace, Some(src));
                }
            }
        }
    }
}
fn strip_jsonc_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for line in input.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}
fn load_markdown_agent_file(
    path: &Path,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("custom")
        .to_owned();
    let src = path.to_string_lossy().into_owned();
    let profile = parse_markdown_agent_profile(&name, &raw, Some(&src));
    for (has_val, field) in [
        (profile.model.is_some(), "model"),
        (profile.temperature.is_some(), "temperature"),
        (profile.thinking_budget.is_some(), "thinking_budget"),
        (profile.system_prompt.is_some(), "system_prompt"),
    ] {
        if has_val {
            provenance.record(
                &format!("agents.{name}.{field}"),
                ConfigLayer::Workspace,
                Some(&src),
            );
        }
    }
    provenance.record(
        &format!("agents.{name}"),
        ConfigLayer::Workspace,
        Some(&src),
    );
    config.agents.upsert_profile(profile);
}
fn load_markdown_command_file(
    path: &Path,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("command")
        .to_owned();
    let src = path.to_string_lossy().into_owned();
    let cmd = parse_markdown_command(&name, &raw, Some(&src));
    provenance.record(
        &format!("commands.{name}"),
        ConfigLayer::Workspace,
        Some(&src),
    );
    config.agents.commands.insert(name, cmd);
}
/// Parses a Markdown agent file (`.flm/agents/*.md`, `.claude/agents/*.md`, `.opencode/agent/*.md`)
/// with optional YAML frontmatter (`--- ... ---`) into an [`AgentProfileConfig`].
#[must_use]
pub fn parse_markdown_agent_profile(
    name: &str,
    markdown: &str,
    source_path: Option<&str>,
) -> AgentProfileConfig {
    let (meta, body) = split_frontmatter(markdown);
    let mut profile = AgentsConfig::builtin_profiles()
        .remove(name)
        .unwrap_or_else(|| AgentProfileConfig {
            name: name.to_owned(),
            description: format!("Agent profile '{name}'"),
            mode: AgentProfileMode::All,
            model: None,
            temperature: None,
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: None,
            execution_mode: Some(SessionExecutionMode::Standard),
            allow_file_mutations: name != "plan" && name != "explore",
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: source_path.map(str::to_owned),
            isolation: crate::AgentIsolationMode::None,
            memory_scope: crate::AgentMemoryScope::None,
            background: false,
            effort: None,
        });
    name.clone_into(&mut profile.name);
    profile.source_path = source_path.map(str::to_owned);
    for (k, v) in meta {
        match k.as_str() {
            "description" => profile.description = v,
            "mode" => match AgentProfileMode::from_str(&v) {
                Ok(m) => profile.mode = m,
                Err(err) => {
                    tracing::debug!(error = %err, value = %v, "Ignoring invalid markdown agent mode");
                }
            },
            "model" => profile.model = Some(v),
            "temperature" => match v.parse::<f32>() {
                Ok(t) => profile.temperature = Some(t),
                Err(err) => {
                    tracing::debug!(error = %err, value = %v, "Ignoring invalid markdown agent temperature");
                }
            },
            "top_p" => match v.parse::<f32>() {
                Ok(tp) => profile.top_p = Some(tp),
                Err(err) => {
                    tracing::debug!(error = %err, value = %v, "Ignoring invalid markdown agent top_p");
                }
            },
            "thinking_budget" => match v.parse::<u32>() {
                Ok(tb) => profile.thinking_budget = Some(tb),
                Err(err) => {
                    tracing::debug!(error = %err, value = %v, "Ignoring invalid markdown agent thinking_budget");
                }
            },
            "max_steps" | "steps" | "maxTurns" | "max_turns" => match v.parse::<u32>() {
                Ok(ms) => profile.max_steps = Some(ms),
                Err(err) => {
                    tracing::debug!(error = %err, value = %v, "Ignoring invalid markdown agent max_steps");
                }
            },
            "allow_file_mutations" => {
                profile.allow_file_mutations = matches!(v.as_str(), "true" | "yes" | "1");
            }
            "tools" | "allowed_tools" | "allowedTools" => {
                profile.allowed_tools = parse_csv_list(&v);
            }
            "denied_tools" | "disallowedTools" | "disallowed_tools" => {
                profile.denied_tools = parse_csv_list(&v);
            }
            "isolation" => {
                if let Some(iso) = crate::AgentIsolationMode::parse_token(&v) {
                    profile.isolation = iso;
                }
            }
            "memory" | "memory_scope" => {
                if let Some(mem) = crate::AgentMemoryScope::parse_token(&v) {
                    profile.memory_scope = mem;
                }
            }
            "background" => {
                profile.background = matches!(v.as_str(), "true" | "yes" | "1");
            }
            "effort" => {
                profile.effort = crate::ReasoningEffortLevel::parse_token(&v);
            }
            _ => {}
        }
    }
    let trimmed_body = body.trim();
    if !trimmed_body.is_empty() {
        profile.system_prompt = Some(trimmed_body.to_owned());
    }
    profile
}
/// Parses a Markdown slash command file (`.claude/commands/*.md`, `.opencode/command/*.md`, `.flm/commands/*.md`).
#[must_use]
pub fn parse_markdown_command(
    name: &str,
    markdown: &str,
    source_path: Option<&str>,
) -> CustomCommandConfig {
    let (meta, body) = split_frontmatter(markdown);
    CustomCommandConfig {
        name: name.to_owned(),
        description: meta.get("description").cloned(),
        agent: meta.get("agent").cloned(),
        model: meta.get("model").cloned(),
        template: body.trim().to_owned(),
        source_path: source_path.map(str::to_owned),
    }
}
/// Parses a `.cursor/rules/*.mdc` file into an [`InstructionDocument`].
#[must_use]
pub fn parse_cursor_mdc_rule(markdown: &str, source_path: &str) -> InstructionDocument {
    let (meta, body) = split_frontmatter(markdown);
    let description = meta.get("description").cloned();
    let globs = meta
        .get("globs")
        .map_or_else(Vec::new, |g| parse_csv_list(g));
    let always_apply = meta
        .get("alwaysApply")
        .or_else(|| meta.get("always_apply"))
        .is_none_or(|v| !matches!(v.as_str(), "false" | "no" | "0"));
    InstructionDocument {
        source_path: source_path.to_owned(),
        kind: EcosystemSourceKind::CursorRule,
        description,
        globs,
        always_apply,
        content: body.trim().to_owned(),
    }
}
/// Classifies a provenance entry into its human-readable precedence tier label (`L132.A.1`).
#[must_use]
pub fn classify_provenance_layer_label(layer: &str, source: Option<&str>) -> String {
    if let Some(src) = source {
        let lower = src.replace('\\', "/");
        if lower.contains("agent.local.toml") {
            return "Local Override (.flm/agent.local.toml)".to_owned();
        }
        if lower.contains(".claude/") || lower.ends_with("CLAUDE.md") {
            return "Ecosystem Compat (.claude)".to_owned();
        }
        if lower.contains(".opencode/") || lower.ends_with("opencode.json") {
            return "Ecosystem Compat (.opencode)".to_owned();
        }
        if lower.contains(".cursor/") {
            return "Ecosystem Compat (.cursor)".to_owned();
        }
        if lower.contains("copilot-instructions.md") {
            return "Ecosystem Compat (.github)".to_owned();
        }
        if (lower.contains(".flm/")
            || lower.contains(".ferrislm/")
            || lower.ends_with("agent.toml"))
            && (layer.eq_ignore_ascii_case("Workspace Config")
                || layer.eq_ignore_ascii_case("workspace"))
        {
            return "Project (.flm/agent.toml)".to_owned();
        }
    }
    match layer {
        "Built-in Default" | "default" => "Built-in Defaults".to_owned(),
        "User Config" | "user" => "Global (~/.config/ferrislm/agent.toml)".to_owned(),
        "Workspace Config" | "workspace" => "Project (.flm/agent.toml)".to_owned(),
        "Environment (FLM_*)" | "environment" => "Env Vars (FLM_*)".to_owned(),
        "CLI Flag" | "cli_flag" => "CLI Flags".to_owned(),
        other => other.to_owned(),
    }
}
/// Input bundle for [`merge_l132_sections`].
#[derive(Debug)]
pub struct L132LayerInput<'a> {
    /// Raw TOML root table for key-presence inspection.
    pub root_table: &'a toml::Table,
    /// Parsed `[agents]` section.
    pub parsed_agents: &'a AgentsConfig,
    /// Parsed `[permissions]` section.
    pub parsed_permissions: PermissionsMatrixConfig,
    /// Parsed `[lsp]` section.
    pub parsed_lsp: LspConfig,
    /// Parsed `[formatters]` section.
    pub parsed_formatters: FormattersConfig,
    /// Precedence layer of the TOML document.
    pub layer: ConfigLayer,
    /// Source file label.
    pub source: &'a str,
}

/// Merges `[agents]`, `[permissions]`, `[lsp]`, and `[formatters]` sections from a parsed
/// `agent.toml` layer into `config`, recording leaf-level provenance (`L132.A.1`, `L132.B.1`).
pub fn merge_l132_sections(
    input: L132LayerInput<'_>,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) {
    let L132LayerInput {
        root_table,
        parsed_agents,
        parsed_permissions,
        parsed_lsp,
        parsed_formatters,
        layer,
        source,
    } = input;
    if let Some(agents_tbl) = root_table.get("agents").and_then(toml::Value::as_table) {
        for (profile_name, profile_val) in agents_tbl {
            if let Some(profile_cfg) = parsed_agents.profiles.get(profile_name) {
                config.agents.upsert_profile(profile_cfg.clone());
                provenance.record(&format!("agents.{profile_name}"), layer, Some(source));
                if let Some(sub) = profile_val.as_table() {
                    for field in sub.keys() {
                        provenance.record(
                            &format!("agents.{profile_name}.{field}"),
                            layer,
                            Some(source),
                        );
                    }
                }
            }
        }
    }
    if root_table.contains_key("permissions") {
        for (tool, rules) in parsed_permissions.tools {
            for (pat, dec) in rules.rules {
                config.permissions.set_rule(&tool, pat.clone(), dec);
                provenance.record(&format!("permissions.{tool}.{pat}"), layer, Some(source));
            }
        }
    }
    if let Some(lsp_tbl) = root_table.get("lsp").and_then(toml::Value::as_table) {
        if lsp_tbl.contains_key("enabled") {
            config.lsp.enabled = parsed_lsp.enabled;
            provenance.record("lsp.enabled", layer, Some(source));
        }
        if lsp_tbl.contains_key("timeout_ms") {
            config.lsp.timeout_ms = parsed_lsp.timeout_ms;
            provenance.record("lsp.timeout_ms", layer, Some(source));
        }
        for (srv_id, srv_cfg) in parsed_lsp.servers {
            if lsp_tbl.contains_key(&srv_id)
                || lsp_tbl
                    .get("servers")
                    .and_then(toml::Value::as_table)
                    .is_some_and(|s| s.contains_key(&srv_id))
            {
                config.lsp.servers.insert(srv_id.clone(), srv_cfg);
                provenance.record(&format!("lsp.{srv_id}.command"), layer, Some(source));
            }
        }
    }
    if let Some(fmt_tbl) = root_table.get("formatters").and_then(toml::Value::as_table) {
        if fmt_tbl.contains_key("enabled") {
            config.formatters.enabled = parsed_formatters.enabled;
            provenance.record("formatters.enabled", layer, Some(source));
        }
        if fmt_tbl.contains_key("format_on_edit") {
            config.formatters.format_on_edit = parsed_formatters.format_on_edit;
            provenance.record("formatters.format_on_edit", layer, Some(source));
        }
        if fmt_tbl.contains_key("timeout_ms") {
            config.formatters.timeout_ms = parsed_formatters.timeout_ms;
            provenance.record("formatters.timeout_ms", layer, Some(source));
        }
        for (rule_id, rule_cfg) in parsed_formatters.rules {
            if fmt_tbl.contains_key(&rule_id)
                || fmt_tbl
                    .get("rules")
                    .and_then(toml::Value::as_table)
                    .is_some_and(|s| s.contains_key(&rule_id))
            {
                config.formatters.rules.insert(rule_id.clone(), rule_cfg);
                provenance.record(
                    &format!("formatters.{rule_id}.command"),
                    layer,
                    Some(source),
                );
            }
        }
    }
}
mod loader_schema;
pub use loader_schema::generate_agent_toml_json_schema;
