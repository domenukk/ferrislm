#![forbid(unsafe_code)]
//! Built-in Tool-Category Skills (`ToolGroup`) for lazy tool schema loading and UI/CLI-filtered
//! progressive disclosure (`<available_skills>` / `read_skill`).
//!
//! Instead of injecting all 65+ tool JSON Schemas into Turn 0 (`> 1,000` tokens), only
//! [`ToolGroup::Core`] tools are injected initially (`< 250` tokens). Non-core tool categories
//! are exposed as built-in skills (`filesystem`, `search`, `vcs`, `shell_and_terminal`, `python`,
//! `web_and_network`, `memory_and_history`, `subagents_and_tasks`, `device_and_mobile`,
//! `config_and_introspection`, `mcp`). Calling `read_skill(name="<category>")` dynamically
//! activates that [`ToolGroup`] in [`crate::tools::SharedToolGroupState`] and returns the
//! schemas of all UI/CLI-enabled and host-supported tools in that category.

use crate::{
    catalog::{ToolCatalogSnapshot, ToolGroup},
    policy::Decision,
    registry::ToolRegistry,
    skills::{LoadedSkillEntry, SkillLoader, SkillMetadata, SkillSource, compute_skill_sha256_hex},
    types::ToolName,
};

/// All non-core [`ToolGroup`] categories exposed as built-in lazy-loadable skills.
pub const LAZY_TOOL_GROUP_SKILLS: &[ToolGroup] = &[
    ToolGroup::Filesystem,
    ToolGroup::Search,
    ToolGroup::Vcs,
    ToolGroup::ShellAndTerminal,
    ToolGroup::Python,
    ToolGroup::WebAndNetwork,
    ToolGroup::MemoryAndHistory,
    ToolGroup::SubagentsAndTasks,
    ToolGroup::DeviceAndMobile,
    ToolGroup::ConfigAndIntrospection,
    ToolGroup::Mcp,
];

mod raw_templates {
    md_tmpl::include_template!("prompts/skills/tool_group_skill.tmpl.md" => tool_group_skill);
    md_tmpl::include_template!("prompts/skills/tool_group_activation.tmpl.md" => tool_group_activation);
}

/// Default tool wire names associated with a [`ToolGroup`] category skill before live registry filtering.
///
/// Delegates to [`ToolGroup::builtin_tool_names`] so this list can never drift from the
/// name-to-group classification used by [`ToolGroup::for_tool_name`].
#[must_use]
pub fn default_tools_for_group(group: ToolGroup) -> Vec<String> {
    group.builtin_tool_names()
}
/// Resolves a skill name or category alias to a lazy [`ToolGroup`] (`None` for [`ToolGroup::Core`] or non-category skills).
#[must_use]
pub fn tool_group_for_skill_name(skill_name: &str) -> Option<ToolGroup> {
    let grp = ToolGroup::from_alias(skill_name)?;
    (grp != ToolGroup::Core).then_some(grp)
}

/// Renders the raw markdown `SKILL.md` document for a [`ToolGroup`] category skill.
///
/// # Errors
///
/// Returns [`md_tmpl::TemplateError`] if `prompts/skills/tool_group_skill.tmpl.md` fails to render.
pub fn try_render_builtin_group_skill_markdown(
    group: ToolGroup,
) -> Result<String, md_tmpl::TemplateError> {
    raw_templates::tool_group_skill::Params::builder()
        .group_name(group.as_str())
        .group_description(group.description())
        .tool_names(default_tools_for_group(group))
        .build()
        .render()
        .map(|s| s.trim_start().to_owned())
}

/// Renders the raw markdown `SKILL.md` document for a [`ToolGroup`] category skill.
#[must_use]
pub fn render_builtin_group_skill_markdown(group: ToolGroup) -> String {
    try_render_builtin_group_skill_markdown(group).unwrap_or_else(|err| {
        tracing::warn!("failed rendering builtin group skill template for {group:?}: {err}");
        let name = group.as_str();
        let desc = group.description();
        let tools = default_tools_for_group(group);
        let tools_csv = tools.join(", ");
        format!(
            "---\nname: {name}\ndescription: {desc}\ntriggers: [{name}]\nallowed_tools: [{tools_csv}]\n---\n# Tool Category Skill: `{name}`\n{desc}.\n\nCalling `read_skill(name=\"{name}\")` activates this tool category for the current session so you can invoke its enabled tools directly or inside `batch`."
        )
    })
}

/// Builds the [`LoadedSkillEntry`] list for all lazy [`ToolGroup`] category skills.
#[must_use]
pub fn builtin_tool_group_skills() -> Vec<LoadedSkillEntry> {
    static BUILTIN_GROUP_SKILLS_CACHE: std::sync::OnceLock<Vec<LoadedSkillEntry>> =
        std::sync::OnceLock::new();
    BUILTIN_GROUP_SKILLS_CACHE
        .get_or_init(|| {
            let mut out = Vec::with_capacity(LAZY_TOOL_GROUP_SKILLS.len());
            for &group in LAZY_TOOL_GROUP_SKILLS {
                let content = render_builtin_group_skill_markdown(group);
                let name = group.as_str();
                let (metadata, _triggers, _body) =
                    SkillLoader::parse_frontmatter_and_body(name, &content);
                let sha256_hex = compute_skill_sha256_hex(&content);
                let meta_summary_len = (metadata.name.len() + metadata.description.len())
                    .div_euclid(4)
                    .clamp(1, 1_000_000);
                let token_count = u32::try_from(meta_summary_len).unwrap_or(1_000_000);
                out.push(LoadedSkillEntry {
                    metadata,
                    source: SkillSource::BuiltIn,
                    relative_path: format!("builtin://tool_group/{name}/SKILL.md"),
                    token_count,
                    invocation_count: 0,
                    turns_present: 1,
                    active_in_catalog: true,
                    sha256_hex,
                });
            }
            out
        })
        .clone()
}

/// Renders the dynamic tool instructions and JSON parameter schemas for all enabled tools in `group`.
///
/// Returns the activated tool wire names alongside the rendered markdown body.
///
/// # Panics
///
/// Panics if `prompts/skills/tool_group_activation.tmpl.md` fails to render; see
/// [`render_builtin_group_skill_markdown`] for why this is a build-time invariant.
#[must_use]
pub fn render_tool_group_skill_instructions(
    group: ToolGroup,
    snapshot: &ToolCatalogSnapshot,
) -> (Vec<String>, String) {
    let mut enabled_specs: Vec<_> = snapshot
        .tools_in_group(group)
        .into_iter()
        .filter(|spec| snapshot.is_tool_enabled(spec.name.as_str()))
        .collect();
    enabled_specs.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));

    let allowed_tools: Vec<String> = enabled_specs
        .iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();

    let tools: Vec<raw_templates::tool_group_activation::ParamsToolsItem> = enabled_specs
        .iter()
        .map(|spec| {
            raw_templates::tool_group_activation::ParamsToolsItem::builder()
                .name(spec.name.as_str())
                .description(spec.description.trim())
                .parameters_json(spec.parameters_json_arc().as_ref())
                .build()
        })
        .collect();

    let tool_count = match i64::try_from(tools.len()) {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(error = %err, "tool count exceeded i64; clamping to i64::MAX");
            i64::MAX
        }
    };
    let body = raw_templates::tool_group_activation::Params::builder()
        .group_name(group.as_str())
        .group_description(group.description())
        .tool_count(tool_count)
        .tools(tools)
        .build()
        .render()
        .unwrap_or_else(|err| {
            tracing::warn!(error = %err, ?group, "tool_group_activation template failed to render");
            format!(
                "# Tool Group: {}\n\n{}\n\nTools: {}",
                group.as_str(),
                group.description(),
                allowed_tools.join(", ")
            )
        });
    (allowed_tools, body)
}

/// Filters `skills` so that only skills whose tools are enabled in `registry` are retained.
///
/// Checks UI/CLI config, `Policy`, and `HostCapabilities`, and narrows each retained skill's
/// `allowed_tools` to the currently enabled tools.
#[must_use]
pub fn filter_enabled_skills_for_registry(
    skills: &[LoadedSkillEntry],
    registry: &ToolRegistry,
) -> Vec<LoadedSkillEntry> {
    let mut filtered = Vec::with_capacity(skills.len());
    for entry in skills {
        if let Some(group) = tool_group_for_skill_name(&entry.metadata.name) {
            let mut group_enabled_tools: Vec<String> = registry
                .tools()
                .filter(|t| {
                    ToolGroup::for_tool_name(t.name().as_str()) == group
                        && registry.is_tool_enabled(t.name().as_str())
                        && t.required_capabilities()
                            .is_supported_by(registry.platform_capabilities())
                        && registry.policy().decide(t.name(), t.permission(), None)
                            != Decision::Deny
                })
                .map(|t| t.name().as_str().to_owned())
                .collect();
            for spec in registry.specs_slice() {
                let name_str = spec.name.as_str();
                if ToolGroup::for_tool_name(name_str) == group
                    && registry.is_tool_enabled(name_str)
                    && !group_enabled_tools
                        .iter()
                        .any(|existing| existing == name_str)
                {
                    group_enabled_tools.push(name_str.to_owned());
                }
            }
            group_enabled_tools.sort();
            if group_enabled_tools.is_empty() {
                continue;
            }
            let mut updated = entry.clone();
            updated.metadata = SkillMetadata {
                name: entry.metadata.name.clone(),
                description: entry.metadata.description.clone(),
                allowed_tools: group_enabled_tools,
            };
            filtered.push(updated);
            continue;
        }

        if entry.metadata.allowed_tools.is_empty() {
            filtered.push(entry.clone());
            continue;
        }

        let enabled_allowed: Vec<String> = entry
            .metadata
            .allowed_tools
            .iter()
            .filter(|tool_name| {
                let tn = ToolName::new(tool_name.as_str());
                let exists = registry.get(&tn).is_some()
                    || registry
                        .specs_slice()
                        .iter()
                        .any(|s| s.name.as_str() == tool_name.as_str());
                exists
                    && registry.is_tool_enabled(tool_name.as_str())
                    && registry.get(&tn).is_none_or(|t| {
                        registry.policy().decide(t.name(), t.permission(), None) != Decision::Deny
                    })
            })
            .cloned()
            .collect();

        if enabled_allowed.is_empty() {
            continue;
        }

        let mut updated = entry.clone();
        updated.metadata.allowed_tools = enabled_allowed;
        filtered.push(updated);
    }
    filtered
}
