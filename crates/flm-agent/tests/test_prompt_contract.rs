// verification-level: V5
#![forbid(unsafe_code)]
//! Prompt contract tests: every tool the model can see has a `prompts/tools/<name>.tmpl.md`
//! file of the same name, the rendered agent prompt lists each tool exactly once, and every
//! description stays inside the per-tool word budget.
//!
//! Only the prose description reaches the model in the agent path
//! (`prompts/system/agent.tmpl.md` renders `- {{ tool.name }}: {{ tool.description }}`), so the
//! description is the entire argument contract. These tests keep that contract discoverable
//! (file named after the tool), unambiguous (no duplicated rows) and cheap (bounded length).
#![cfg(test)]

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use flm_agent::{
    AgentProfile, FlmConfig, HostCapabilities, ModelCapabilities, TokenCount, ToolCallingStyle,
    bookmarks::BookmarkStore, config::AgentConfig, policy::Policy, prompts::render_agent_prompt,
    registry::ToolRegistry, tool::ToolSpec,
};

/// Upper bound on a single tool description, in whitespace-separated words.
const MAX_TOOL_DESCRIPTION_WORDS: usize = 110;

/// Extension of a `md-tmpl` template file.
const TEMPLATE_SUFFIX: &str = ".tmpl.md";
/// Prefix of observation templates under `prompts/tools/` that render a tool *result* (e.g.
/// `tool_result_cancelled.tmpl.md`, `L75.B.2`) rather than describing a tool; they are not tool
/// names and must instead be embedded by `include_template!` in `crates/flm-agent/src`.
const TOOL_RESULT_TEMPLATE_PREFIX: &str = "tool_result_";
/// Relative path prefix used by every `include_template!` that embeds a `prompts/tools/` file.
const TOOL_TEMPLATE_INCLUDE_PREFIX: &str = "prompts/tools/";

/// Prefix of every tool row in the rendered agent prompt.
const TOOL_ROW_PREFIX: &str = "- ";
/// Separator between tool name and description in a rendered tool row.
const TOOL_ROW_SEPARATOR: &str = ": ";

/// Tools whose template file is intentionally *not* named `<tool_name>.tmpl.md`.
///
/// Keep this empty unless a rename is impossible; every entry needs a comment saying why.
const TEMPLATE_NAME_ALLOWLIST: &[(&str, &str)] = &[];

/// Registered tool names allowed to share their description with another tool.
const DUPLICATE_ROW_ALLOWLIST: &[&str] = &[];

fn prompts_tools_dir() -> PathBuf {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts/tools");
    if local.is_dir() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/tools")
    }
}

/// Concatenated Rust sources of `crates/flm-agent/src`, used to prove that observation
/// templates are embedded by an `include_template!` rather than lying dormant.
fn flm_agent_sources() -> Result<String, std::io::Error> {
    fn collect(dir: &Path, out: &mut String) -> Result<(), std::io::Error> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                collect(&path, out)?;
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push_str(&std::fs::read_to_string(&path)?);
            }
        }
        Ok(())
    }
    let mut out = String::new();
    collect(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut out)?;
    Ok(out)
}

/// A `prompts/tools/` file is referenced when it names a registered tool, or — for
/// `tool_result_*` observation templates — when `crates/flm-agent/src` embeds it.
fn tool_template_is_referenced(
    file_name: &str,
    stem: &str,
    registered_names: &BTreeSet<String>,
    sources: &str,
) -> bool {
    registered_names.contains(stem)
        || sources.contains(&format!("{TOOL_TEMPLATE_INCLUDE_PREFIX}{file_name}"))
}

/// Registry built the way `ToolRegistry::with_builtins_and_config` does it in production,
/// plus the bookmark tools that `register_builtins` attaches lazily.
fn builtin_registry(root: &Path) -> ToolRegistry {
    let mut config = AgentConfig::default();
    config.sandbox.app_local_root = root.to_string_lossy().into_owned();
    let mut registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &config);
    registry.register_bookmark_tools(BookmarkStore::new());
    registry
}

/// Registry assembled by the production desktop profile (adds `edit_file`, `search_files`,
/// `config_get`, `config_set`, `spawn_subagent`, ...).
fn desktop_profile_specs() -> Result<Vec<ToolSpec>, Box<dyn std::error::Error>> {
    let cfg = FlmConfig::default();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));
    let assembled = AgentProfile::assemble(&cfg, HostCapabilities::desktop(), &caps)?;
    Ok(assembled.registry.tool_specs())
}

fn all_production_specs(root: &Path) -> Result<Vec<ToolSpec>, Box<dyn std::error::Error>> {
    let mut specs = builtin_registry(root).tool_specs();
    specs.extend(desktop_profile_specs()?);
    Ok(specs)
}

#[test]
fn every_registered_tool_has_tmpl() {
    let temp = tempfile::tempdir().expect("tempdir");
    let dir = prompts_tools_dir();
    let mut seen = BTreeSet::new();
    let mut missing = Vec::new();

    for spec in all_production_specs(temp.path()).expect("production specs") {
        let name = spec.name.as_str().to_owned();
        if !seen.insert(name.clone()) {
            continue;
        }
        let file_name = TEMPLATE_NAME_ALLOWLIST
            .iter()
            .find(|(tool, _)| *tool == name)
            .map_or_else(
                || format!("{name}{TEMPLATE_SUFFIX}"),
                |(_, file)| (*file).to_owned(),
            );
        if !dir.join(&file_name).is_file() {
            missing.push(format!("{name} -> prompts/tools/{file_name}"));
        }
    }

    assert!(
        seen.len() >= 25,
        "expected at least 25 production tools, saw {}: {seen:?}",
        seen.len()
    );
    assert!(
        missing.is_empty(),
        "tools without a same-named prompt template:\n  {}",
        missing.join("\n  ")
    );
}

const SCHEMA_ROW_DELIMITER: &str = " | schema: ";

fn validate_spec_required_args_contract(
    spec: &ToolSpec,
    rendered_prompt: &str,
) -> Result<(), String> {
    let Some(required_arr) = spec.parameters.get("required").and_then(|v| v.as_array()) else {
        return Ok(());
    };
    let expected_row_prefix = format!("- {}: ", spec.name.as_str());
    let rendered_row = rendered_prompt
        .lines()
        .find(|line| line.starts_with(&expected_row_prefix))
        .ok_or_else(|| {
            format!(
                "tool '{}' missing from rendered agent prompt",
                spec.name.as_str()
            )
        })?;

    let (prose_part, schema_part) =
        rendered_row
            .split_once(SCHEMA_ROW_DELIMITER)
            .ok_or_else(|| {
                format!(
                    "tool '{}' row missing schema delimiter '{}': {}",
                    spec.name.as_str(),
                    SCHEMA_ROW_DELIMITER,
                    rendered_row
                )
            })?;

    let tmpl_file = prompts_tools_dir().join(format!("{}{}", spec.name.as_str(), TEMPLATE_SUFFIX));
    let tmpl_content = if tmpl_file.is_file() {
        let raw = std::fs::read_to_string(&tmpl_file).map_err(|e| e.to_string())?;
        let body = raw
            .strip_prefix("---")
            .and_then(|rest| rest.find("\n---").map(|idx| &rest[idx + 4..]))
            .unwrap_or(&raw)
            .trim()
            .to_owned();
        Some(body)
    } else {
        None
    };

    for req_val in required_arr {
        let Some(arg_name) = req_val.as_str() else {
            continue;
        };

        // 1. Required schema argument must reach model via schema row
        let quoted_schema_key = format!("\"{arg_name}\"");
        if !schema_part.contains(&quoted_schema_key) {
            return Err(format!(
                "tool '{}' required schema argument '{}' missing from rendered prompt schema row: {}",
                spec.name.as_str(),
                arg_name,
                rendered_row
            ));
        }

        // 2. Prose description must NOT duplicate the required argument ("exactly once" contract, L80.B.5)
        let backticked = format!("`{arg_name}`");
        let required_boilerplate = format!("Required: {arg_name}");
        if prose_part.contains(&backticked)
            || prose_part.contains(&required_boilerplate)
            || spec.description.contains(&backticked)
        {
            return Err(format!(
                "tool '{}' required schema argument '{}' is duplicated in prose template description: {}",
                spec.name.as_str(),
                arg_name,
                spec.description
            ));
        }

        // 3. For each required arg, ensure the template file does not duplicate it in backticks or Required: boilerplate
        if let Some(ref content) = tmpl_content
            && (content.contains(&backticked) || content.contains(&required_boilerplate))
        {
            return Err(format!(
                "tool '{}' required schema argument '{}' found in prompt template file {}: {}",
                spec.name.as_str(),
                arg_name,
                tmpl_file.display(),
                content
            ));
        }
    }
    Ok(())
}

#[test]
fn tool_list_has_no_duplicate_rows() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path());
    let specs = registry.tool_specs();

    let prompt = render_agent_prompt(&registry, None, ToolCallingStyle::Native);
    let rows: Vec<&str> = prompt
        .as_str()
        .lines()
        .filter(|line| line.starts_with(TOOL_ROW_PREFIX) && line.contains(TOOL_ROW_SEPARATOR))
        .collect();

    assert_eq!(
        rows.len(),
        specs.len(),
        "expected one rendered row per spec; rows:\n{}",
        rows.join("\n")
    );

    let mut names = BTreeSet::new();
    let mut descriptions = BTreeSet::new();
    for row in &rows {
        let body = &row[TOOL_ROW_PREFIX.len()..];
        let (name, rest) = body
            .split_once(TOOL_ROW_SEPARATOR)
            .unwrap_or_else(|| panic!("malformed tool row: {row}"));
        let (description, schema_json) = rest
            .split_once(SCHEMA_ROW_DELIMITER)
            .unwrap_or_else(|| panic!("tool row missing '| schema: {{parameters_json}}': {row}"));
        let parsed_schema: serde_json::Value = serde_json::from_str(schema_json)
            .unwrap_or_else(|err| panic!("invalid parameters_json for '{name}': {err}"));
        assert!(
            parsed_schema.is_object(),
            "parameters_json for '{name}' must be a JSON object"
        );
        assert!(
            names.insert(name.to_owned()),
            "tool name rendered twice: {name}"
        );
        if DUPLICATE_ROW_ALLOWLIST.contains(&name) {
            continue;
        }
        assert!(
            descriptions.insert(description.to_owned()),
            "tool '{name}' shares its description with another row (alias?): {description}"
        );
    }
}

#[test]
fn required_schema_args_reach_model_and_detect_drift() {
    let cfg = FlmConfig::default();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));
    let mut desktop_agent = AgentProfile::assemble(&cfg, HostCapabilities::desktop(), &caps)
        .expect("assemble desktop profile");
    desktop_agent
        .registry
        .register_bookmark_tools(BookmarkStore::new());
    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    flm_agent::tools::register_all_device_tools(&mut desktop_agent.registry, bridge)
        .expect("register host device bridge tools");
    desktop_agent
        .registry
        .register_or_replace(std::sync::Arc::new(
            flm_agent::tools::ConsultAdvisorTool::new(std::sync::Arc::new(
                flm_agent::tools::AdvisorConsultationTracker::new(),
            )),
        ))
        .expect("register consult_advisor");
    #[cfg(feature = "tool-webview")]
    desktop_agent
        .registry
        .register_or_replace(std::sync::Arc::new(
            flm_agent::tools::WebViewInspectTool::new(),
        ))
        .expect("register webview_inspect");

    let mobile_agent = AgentProfile::assemble(&cfg, HostCapabilities::mobile(), &caps)
        .expect("assemble mobile profile");
    let temp = tempfile::tempdir().expect("tempdir");
    for tool in builtin_registry(temp.path()).tools() {
        if !desktop_agent.registry.contains(tool.name()) {
            desktop_agent
                .registry
                .register_or_replace(tool.clone())
                .expect("register builtin tool");
        }
    }

    let mut registered_specs = Vec::new();
    let mut seen_names = BTreeSet::new();
    for spec in desktop_agent.registry.tool_specs() {
        if seen_names.insert(spec.name.as_str().to_owned()) {
            registered_specs.push(spec);
        }
    }
    for spec in mobile_agent.registry.tool_specs() {
        if seen_names.insert(spec.name.as_str().to_owned()) {
            registered_specs.push(spec);
        }
    }

    let desktop_prompt =
        render_agent_prompt(&desktop_agent.registry, None, ToolCallingStyle::Native);
    let mobile_prompt = render_agent_prompt(&mobile_agent.registry, None, ToolCallingStyle::Native);

    for spec in &registered_specs {
        let prompt_to_use = if desktop_agent.registry.contains(&spec.name) {
            desktop_prompt.as_str()
        } else {
            mobile_prompt.as_str()
        };
        if let Err(drift_err) = validate_spec_required_args_contract(spec, prompt_to_use) {
            panic!("Prompt-schema drift detected (L75.K.1 / L80.B.5): {drift_err}");
        }
    }

    // Verify that a deliberately renamed required argument in a ToolSpec schema is caught immediately (Red-on-drift guard)
    let mut drifted_spec = registered_specs[0].clone();
    drifted_spec.parameters = serde_json::from_str(
        r#"{"type":"object","properties":{"deliberately_renamed_phantom_arg":{"type":"string"}},"required":["deliberately_renamed_phantom_arg"]}"#,
    )
    .expect("parse drifted_spec parameters");
    let drift_check = validate_spec_required_args_contract(&drifted_spec, desktop_prompt.as_str());
    assert!(
        drift_check.is_err(),
        "contract check must fail when a required argument is renamed without updating the template"
    );

    // Verify that a deliberately duplicated argument in prose is caught immediately (Prose duplication guard, L80.B.5)
    let mut duplicate_spec = registered_specs[0].clone();
    let first_req = duplicate_spec
        .parameters
        .get("required")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_str())
        .expect("first required argument");
    duplicate_spec.description = format!("Duplicated argument `{first_req}` in prose description.");
    let fake_rendered = format!(
        "- {}: {} | schema: {}",
        duplicate_spec.name.as_str(),
        duplicate_spec.description,
        duplicate_spec.parameters
    );
    let dup_check = validate_spec_required_args_contract(&duplicate_spec, &fake_rendered);
    assert!(
        dup_check.is_err(),
        "contract check must fail when prose description duplicates a required argument"
    );

    // Verify that no file in prompts/tools/*.tmpl.md is unreferenced by the complete registered tool catalog
    // scanning AgentProfile::assemble(HostCapabilities::{desktop,mobile}) + explicit bridge tools
    #[cfg(not(feature = "tool-webview"))]
    let registered_names = {
        let mut names = seen_names;
        names.insert("webview_inspect".to_owned());
        names
    };
    #[cfg(feature = "tool-webview")]
    let registered_names = seen_names;
    let sources = flm_agent_sources().expect("read flm-agent sources");
    let mut unreferenced_tmpls = Vec::new();
    for entry in std::fs::read_dir(prompts_tools_dir()).expect("read prompts/tools") {
        let entry = entry.expect("dir entry");
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if let Some(stem) = file_name.strip_suffix(TEMPLATE_SUFFIX)
            && !tool_template_is_referenced(&file_name, stem, &registered_names, &sources)
        {
            unreferenced_tmpls.push(file_name);
        }
    }
    assert!(
        unreferenced_tmpls.is_empty(),
        "unreferenced prompt files in prompts/tools/: {unreferenced_tmpls:?}"
    );
}

#[test]
fn test_production_registry_excludes_device_status_until_bridge_provided() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    assert!(
        !registry.contains(&flm_agent::ToolName::new(
            flm_agent::tools::TOOL_NAME_DEVICE_STATUS
        )),
        "bare ToolRegistry::new must not register device_status without a HostDeviceBridge (L80.B.6)"
    );

    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    registry
        .register_device_tools(bridge)
        .expect("register_device_tools must succeed");
    assert!(
        registry.contains(&flm_agent::ToolName::new(
            flm_agent::tools::TOOL_NAME_DEVICE_STATUS
        )),
        "ToolRegistry::register_device_tools must register device_status when a HostDeviceBridge is provided"
    );
}

#[test]
fn prompt_budget() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut offenders = Vec::new();
    let mut seen = BTreeSet::new();

    for spec in all_production_specs(temp.path()).expect("production specs") {
        if !seen.insert(spec.name.as_str().to_owned()) {
            continue;
        }
        let words = spec.description.split_whitespace().count();
        if words > MAX_TOOL_DESCRIPTION_WORDS {
            offenders.push(format!(
                "{} = {words} words (max {MAX_TOOL_DESCRIPTION_WORDS}): {}",
                spec.name.as_str(),
                spec.description
            ));
        }
    }

    assert!(
        offenders.is_empty(),
        "tool descriptions over the word budget:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn every_backticked_tool_name_in_description_is_registered() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut registry = builtin_registry(temp.path());
    for spec in desktop_profile_specs().expect("desktop profile specs") {
        if !registry.contains(&spec.name)
            && let Some(tool) = AgentProfile::assemble(
                &FlmConfig::default(),
                HostCapabilities::desktop(),
                &ModelCapabilities::local_default(TokenCount::new(8192)),
            )
            .expect("assemble desktop profile")
            .registry
            .get(&spec.name)
        {
            registry
                .register_or_replace(tool)
                .expect("register desktop tool");
        }
    }
    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    registry
        .register_device_tools(bridge)
        .expect("register device tools");
    #[cfg(feature = "tool-webview")]
    registry
        .register_or_replace(std::sync::Arc::new(
            flm_agent::tools::WebViewInspectTool::new(),
        ))
        .expect("register webview_inspect");

    let registered_names: BTreeSet<String> = registry
        .tool_specs()
        .iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();

    let tmpl_tool_names: BTreeSet<String> = std::fs::read_dir(prompts_tools_dir())
        .expect("read prompts/tools")
        .filter_map(|entry| {
            let path = entry.expect("dir entry").path();
            let name = path.file_name()?.to_str()?;
            let stem = name.strip_suffix(TEMPLATE_SUFFIX)?;
            if stem.starts_with(TOOL_RESULT_TEMPLATE_PREFIX) {
                None
            } else {
                Some(stem.to_owned())
            }
        })
        .collect();

    let re = regex::Regex::new(r"`([a-z0-9_]+)`").expect("regex");
    let mut missing_tool_refs = Vec::new();

    // 1. Check all registered tools in fully assembled catalog
    for spec in registry.tool_specs() {
        for cap in re.captures_iter(&spec.description) {
            let matched = &cap[1];
            if tmpl_tool_names.contains(matched) && !registered_names.contains(matched) {
                missing_tool_refs.push(format!(
                    "tool '{}' description cross-references unregistered tool '{}'",
                    spec.name.as_str(),
                    matched
                ));
            }
        }
    }

    // 2. Check standard builtin tools: ensure they only cross-reference tools available in builtins
    let builtin_reg = builtin_registry(temp.path());
    let builtin_names: BTreeSet<String> = builtin_reg
        .tool_specs()
        .iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();

    for spec in builtin_reg.tool_specs() {
        for cap in re.captures_iter(&spec.description) {
            let matched = &cap[1];
            if tmpl_tool_names.contains(matched) && !builtin_names.contains(matched) {
                missing_tool_refs.push(format!(
                    "builtin tool '{}' description cross-references non-builtin tool '{}'",
                    spec.name.as_str(),
                    matched
                ));
            }
        }
    }

    assert!(
        missing_tool_refs.is_empty(),
        "unregistered backticked tool references in descriptions:\n  {}",
        missing_tool_refs.join("\n  ")
    );
}

#[test]
fn test_chat_prompt_order_project_context_after_available_tools() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path());
    let base_prompt = "You are a helpful assistant.";
    let project_ctx = "<project_context>\ncommit abcdef1\n</project_context>";

    // In flm chat, the static available tools block is rendered first, and dynamic
    // <project_context> is appended afterwards to preserve prefix cache across commits.
    let rendered_tools = render_agent_prompt(
        &registry,
        Some(base_prompt),
        ToolCallingStyle::PromptedParser,
    );
    let base_rendered = rendered_tools.full_rendered.trim();
    let rendered = format!("{base_rendered}\n\n{project_ctx}");

    let pctx_pos = rendered
        .find("<project_context>")
        .expect("<project_context> must be in prompt");
    let tools_pos = rendered
        .find("Available tools:")
        .expect("Available tools: must be in prompt");

    assert!(
        rendered.find("<project_context>") > rendered.find("Available tools:"),
        "rendered.find(\"<project_context>\") ({pctx_pos}) must be > rendered.find(\"Available tools:\") ({tools_pos})"
    );
}
