// verification-level: V5
#![forbid(unsafe_code)]
//! Contract tests binding every registered built-in tool to its `prompts/tools/*.tmpl.md`
//! description template.
//!
//! These tests exist because the tool descriptions are the only thing a small on-device model
//! sees before choosing arguments: a description that names an argument the schema does not
//! have makes the tool unusable, and a required argument the description never names makes it
//! unguessable. Both directions are asserted here against the live `ToolSpec` JSON Schema.
#![cfg(test)]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use flm_agent::{
    bookmarks::BookmarkStore, config::AgentConfig, policy::Policy, registry::ToolRegistry,
    tool::ToolSpec,
};

/// Upper bound on a tool description, in bytes.
///
/// Descriptions are concatenated into every system prompt, so they are part of the byte-stable
/// prefix and are paid for on every single turn.
const MAX_TOOL_DESCRIPTION_BYTES: usize = 700;

/// JSON Schema key listing the mandatory properties of a tool's arguments object.
const SCHEMA_KEY_REQUIRED: &str = "required";
/// JSON Schema key holding the tool's argument properties object.
const SCHEMA_KEY_PROPERTIES: &str = "properties";
/// JSON Schema key holding a node's type.
const SCHEMA_KEY_TYPE: &str = "type";
/// JSON Schema object type discriminator.
const SCHEMA_TYPE_OBJECT: &str = "object";
/// Extension of a `md-tmpl` template file.
const TEMPLATE_SUFFIX: &str = ".tmpl.md";

/// Arguments a description must never name, because the tool's schema does not have them.
///
/// Every entry here was found in the tree naming a parameter that does not exist; a model that
/// believed the description would have produced an `InvalidArgs` failure on every call.
const PHANTOM_ARGUMENTS: &[(&str, &str)] = &[
    ("random", "mode"),
    ("schedule", "mode"),
    ("manage_tasks", "task_id"),
    ("manage_tasks", "timer_id"),
    ("web_search", "max_results"),
    ("http_fetch", "method"),
    ("http_fetch", "body"),
    ("media_ocr", "image_path"),
    ("media_ocr", "media_id"),
    ("file_write", "expected_rev_id"),
    ("shell", "run_async"),
    ("wikipedia", "title"),
];

/// A single parsed `prompts/tools/*.tmpl.md` file.
struct ToolTemplate {
    file_name: String,
    body: String,
    has_params: bool,
}

fn prompts_tools_dir() -> PathBuf {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts/tools");
    if local.is_dir() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/tools")
    }
}

/// Parses every tool template, keyed by its frontmatter `name`.
fn load_tool_templates() -> Result<BTreeMap<String, ToolTemplate>, String> {
    let dir = prompts_tools_dir();
    let entries = std::fs::read_dir(&dir)
        .map_err(|err| format!("failed reading {}: {err}", dir.display()))?;

    let mut by_name: BTreeMap<String, ToolTemplate> = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|err| format!("failed reading dir entry: {err}"))?;
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !file_name.ends_with(TEMPLATE_SUFFIX) {
            continue;
        }
        let path = entry.path();
        let source = std::fs::read_to_string(&path)
            .map_err(|err| format!("failed reading {}: {err}", path.display()))?;

        let (frontmatter, body) = md_tmpl::parse_frontmatter(&source).map_err(|err| {
            format!(
                "{file_name} does not parse as an md-tmpl template: {err:?}; \
                 all prompt templating must go through md-tmpl"
            )
        })?;

        let stem = file_name
            .strip_suffix(TEMPLATE_SUFFIX)
            .unwrap_or(&file_name)
            .to_owned();
        let name = stem;

        let template = ToolTemplate {
            file_name: file_name.clone(),
            body: body.trim().to_owned(),
            has_params: frontmatter.has_params,
        };
        if let Some(previous) = by_name.insert(name.clone(), template) {
            return Err(format!(
                "templates {} and {file_name} both declare `name: {name}`; \
                 a tool name must resolve to exactly one template",
                previous.file_name
            ));
        }
    }
    assert!(
        !by_name.is_empty(),
        "no templates found in {}",
        dir.display()
    );
    Ok(by_name)
}

/// Builds a registry containing every built-in tool, rooted in a throwaway sandbox.
fn builtin_registry(root: &Path) -> Result<ToolRegistry, flm_agent::registry::RegistryError> {
    let mut config = AgentConfig::default();
    config.sandbox.app_local_root = root.to_string_lossy().into_owned();
    let mut registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &config);
    registry.register_bookmark_tools(BookmarkStore::new());
    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    flm_agent::tools::register_all_device_tools(&mut registry, bridge)?;
    registry.register_or_replace(std::sync::Arc::new(
        flm_agent::tools::ConsultAdvisorTool::new(std::sync::Arc::new(
            flm_agent::tools::AdvisorConsultationTracker::new(),
        )),
    ))?;
    Ok(registry)
}

/// Returns the schema property names declared under `required`.
fn required_properties(spec: &ToolSpec) -> BTreeSet<String> {
    let Some(items) = spec
        .parameters
        .get(SCHEMA_KEY_REQUIRED)
        .and_then(serde_json::Value::as_array)
    else {
        return BTreeSet::new();
    };
    items
        .iter()
        .filter_map(|item| item.as_str().map(str::to_owned))
        .collect()
}

/// Returns the schema property names declared under `properties`.
fn declared_properties(spec: &ToolSpec) -> BTreeSet<String> {
    let Some(map) = spec
        .parameters
        .get(SCHEMA_KEY_PROPERTIES)
        .and_then(serde_json::Value::as_object)
    else {
        return BTreeSet::new();
    };
    map.keys().cloned().collect()
}

#[test]
fn test_every_registered_tool_resolves_to_exactly_one_prompt_template() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");
    let templates = load_tool_templates().expect("load tool templates");

    let mut checked = 0_usize;
    for tool in registry.tools() {
        let name = tool.name().as_str();
        let template = templates.get(name).unwrap_or_else(|| {
            panic!(
                "registered tool '{name}' has no prompts/tools template declaring `name: {name}`; \
                 known template names: {:?}",
                templates.keys().collect::<Vec<_>>()
            )
        });
        if !template.has_params {
            assert_eq!(
                tool.spec().description,
                template.body,
                "tool '{name}' description has drifted from {}",
                template.file_name
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 20,
        "expected the builtin registry to expose at least 20 tools, found {checked}"
    );
}

#[test]
fn test_registered_tool_names_are_unique() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");

    let names: Vec<String> = registry
        .tools()
        .map(|tool| tool.name().as_str().to_owned())
        .collect();
    let unique: BTreeSet<&String> = names.iter().collect();
    assert_eq!(
        names.len(),
        unique.len(),
        "duplicate tool names registered: {names:?}"
    );
}

#[test]
fn test_tool_descriptions_are_non_empty_single_paragraph_and_bounded() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");

    for tool in registry.tools() {
        let name = tool.name().as_str();
        let description = &tool.spec().description;
        assert!(
            !description.trim().is_empty(),
            "tool '{name}' has an empty description"
        );
        assert!(
            !description.contains('\n'),
            "tool '{name}' description spans multiple lines; keep it to one paragraph"
        );
        assert!(
            description.len() <= MAX_TOOL_DESCRIPTION_BYTES,
            "tool '{name}' description is {} bytes, over the {MAX_TOOL_DESCRIPTION_BYTES} byte budget",
            description.len()
        );
    }
}

#[test]
fn test_every_required_argument_is_not_duplicated_in_the_tool_description() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");

    for tool in registry.tools() {
        let name = tool.name().as_str();
        let spec = tool.spec();
        for required in required_properties(spec) {
            let quoted = format!("`{required}`");
            assert!(
                !spec.description.contains(&quoted),
                "tool '{name}' requires argument '{required}' but its description duplicates \
                 {quoted} (L80.B.5 requires arguments only in schema): {}",
                spec.description
            );
        }
    }
}

#[test]
fn test_no_tool_description_names_an_argument_its_schema_lacks() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");

    for &(tool_name, phantom) in PHANTOM_ARGUMENTS {
        let Some(tool) = registry.get(&flm_agent::types::ToolName::new(tool_name)) else {
            continue;
        };
        let spec = tool.spec();
        assert!(
            !declared_properties(spec).contains(phantom),
            "'{tool_name}' now really has a '{phantom}' argument; \
             remove this entry from PHANTOM_ARGUMENTS instead of leaving a stale assertion"
        );
        let quoted = format!("`{phantom}`");
        assert!(
            !spec.description.contains(&quoted),
            "tool '{tool_name}' description names {quoted}, which is not in its schema; \
             a model following it would fail with InvalidArgs: {}",
            spec.description
        );
    }
}

#[test]
fn test_every_tool_spec_schema_is_an_object_and_round_trips() {
    let temp = tempfile::tempdir().expect("tempdir");
    let registry = builtin_registry(temp.path()).expect("builtin registry");

    for tool in registry.tools() {
        let name = tool.name().as_str();
        let spec = tool.spec();
        assert_eq!(
            spec.parameters
                .get(SCHEMA_KEY_TYPE)
                .and_then(serde_json::Value::as_str),
            Some(SCHEMA_TYPE_OBJECT),
            "tool '{name}' parameter schema is not a JSON object schema"
        );

        let encoded = serde_json::to_string(spec)
            .unwrap_or_else(|err| panic!("tool '{name}' spec failed to serialize: {err}"));
        let decoded: ToolSpec = serde_json::from_str(&encoded)
            .unwrap_or_else(|err| panic!("tool '{name}' spec failed to deserialize: {err}"));
        assert_eq!(&decoded, spec, "tool '{name}' spec did not round-trip");
    }
}
