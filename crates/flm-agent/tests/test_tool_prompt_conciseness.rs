// verification-level: V5
//! `L81.K` — Tool Prompt Token Optimization & Caveman Formatting Gate
//! (`prompts/tools/*.tmpl.md`, `crates/flm-agent/src/tool_prompts.rs`).
//!
//! Verifies:
//! 1. Every registered built-in tool description and `prompts/tools/*.tmpl.md` template stays
//!    strictly within `MAX_TOOL_DESCRIPTION_WORDS` (`110` words) and `MAX_TOOL_DESCRIPTION_TOKENS`
//!    (`150` tokens).
//! 2. Zero internal Rust type jargon (`FORBIDDEN_RUST_TYPE_JARGON`: `Arc<`, `Mutex<`, `serde_json::`,
//!    `tokio::`, `Vec<`, `BTreeMap<`, `Option<`, `Result<`, etc.) or conversational filler leaks
//!    into any built-in tool description.
//! 3. Every tool description follows caveman formatting (`Verb + target + key args`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use flm_agent::{
    FORBIDDEN_RUST_TYPE_JARGON, MAX_TOOL_DESCRIPTION_TOKENS, MAX_TOOL_DESCRIPTION_WORDS,
    bookmarks::BookmarkStore, config::AgentConfig, estimate_tool_description_tokens,
    policy::Policy, registry::ToolRegistry,
};

const FORBIDDEN_CONVERSATIONAL_FILLER: &[&str] = &[
    "please note",
    "feel free to",
    "you might want to",
    "i can help",
    "as an ai",
    "hope this helps",
];

/// Number of `prompts/skills/*.tmpl.md` templates backing the lazy tool-category skills.
const EXPECTED_SKILL_TEMPLATE_COUNT: usize = 2;

fn prompts_tools_dir() -> PathBuf {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts/tools");
    if local.is_dir() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/tools")
    }
}

fn prompts_skills_dir() -> PathBuf {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts/skills");
    if local.is_dir() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prompts/skills")
    }
}

fn extract_markdown_body_after_frontmatter(raw: &str) -> &str {
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("---")
        && let Some(end_idx) = after_open.find("\n---")
    {
        let body_start = end_idx.saturating_add(4);
        return match after_open.get(body_start..) {
            Some(rest) => rest.trim(),
            None => "",
        };
    }
    trimmed
}

#[test]
fn test_all_builtin_tool_descriptions_respect_token_word_and_jargon_gates() {
    assert_eq!(MAX_TOOL_DESCRIPTION_WORDS, 110);
    assert_eq!(MAX_TOOL_DESCRIPTION_TOKENS, 150);

    let cfg = AgentConfig::default();
    let mut registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &cfg);
    registry.register_bookmark_tools(BookmarkStore::new());
    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    flm_agent::tools::register_all_device_tools(&mut registry, bridge)
        .expect("register host device tools");
    let specs = registry.tool_specs();
    assert!(
        specs.len() >= 30,
        "Expected at least 30 registered built-in tools, got {}",
        specs.len()
    );

    for spec in &specs {
        let name = spec.name.as_str();
        let desc = spec.description.trim();
        assert!(
            !desc.is_empty(),
            "Built-in tool '{name}' has an empty description"
        );

        let word_count = desc.split_whitespace().count();
        assert!(
            word_count <= MAX_TOOL_DESCRIPTION_WORDS,
            "Built-in tool '{name}' description exceeds MAX_TOOL_DESCRIPTION_WORDS ({word_count} > {MAX_TOOL_DESCRIPTION_WORDS}): {desc}"
        );

        let token_estimate = estimate_tool_description_tokens(desc);
        assert!(
            token_estimate <= MAX_TOOL_DESCRIPTION_TOKENS,
            "Built-in tool '{name}' description exceeds MAX_TOOL_DESCRIPTION_TOKENS ({token_estimate} > {MAX_TOOL_DESCRIPTION_TOKENS}): {desc}"
        );

        for &jargon in FORBIDDEN_RUST_TYPE_JARGON {
            assert!(
                !desc.contains(jargon),
                "Built-in tool '{name}' leaks internal Rust type jargon '{jargon}': {desc}"
            );
        }

        let lower = desc.to_ascii_lowercase();
        for &filler in FORBIDDEN_CONVERSATIONAL_FILLER {
            assert!(
                !lower.contains(filler),
                "Built-in tool '{name}' contains conversational filler '{filler}': {desc}"
            );
        }

        // Caveman style check: first character must be an uppercase ASCII letter starting the action verb.
        let first_char = desc.chars().next().expect("non-empty description");
        assert!(
            first_char.is_ascii_uppercase(),
            "Built-in tool '{name}' description must start with an uppercase imperative verb, got: {desc}"
        );
    }
}

#[test]
fn test_all_raw_tool_template_files_respect_conciseness_and_jargon_gates() {
    let dir = prompts_tools_dir();
    let entries = std::fs::read_dir(&dir).expect("read prompts/tools directory");
    let mut checked_count = 0usize;

    for entry in entries {
        let entry = entry.expect("dir entry");
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !file_name.ends_with(".tmpl.md") || file_name == "tool_result_cancelled.tmpl.md" {
            continue;
        }
        let raw = std::fs::read_to_string(entry.path()).expect("read template file");
        let body = extract_markdown_body_after_frontmatter(&raw);
        assert!(!body.is_empty(), "{file_name} has an empty template body");

        let words = body.split_whitespace().count();
        assert!(
            words <= MAX_TOOL_DESCRIPTION_WORDS,
            "{file_name} body exceeds MAX_TOOL_DESCRIPTION_WORDS ({words} > {MAX_TOOL_DESCRIPTION_WORDS})"
        );

        let tokens = estimate_tool_description_tokens(body);
        assert!(
            tokens <= MAX_TOOL_DESCRIPTION_TOKENS,
            "{file_name} body exceeds MAX_TOOL_DESCRIPTION_TOKENS ({tokens} > {MAX_TOOL_DESCRIPTION_TOKENS})"
        );

        for &jargon in FORBIDDEN_RUST_TYPE_JARGON {
            assert!(
                !body.contains(jargon),
                "{file_name} leaks internal Rust type jargon '{jargon}'"
            );
        }
        checked_count = checked_count.saturating_add(1);
    }

    assert!(
        checked_count >= 40,
        "Expected at least 40 tool description templates in prompts/tools/, checked {checked_count}"
    );
}

#[test]
fn test_all_raw_skill_template_files_respect_conciseness_and_jargon_gates() {
    let dir = prompts_skills_dir();
    let entries = std::fs::read_dir(&dir).expect("read prompts/skills directory");
    let mut checked_count = 0usize;

    for entry in entries {
        let entry = entry.expect("dir entry");
        let file_name = entry.file_name().to_string_lossy().into_owned();
        if !file_name.ends_with(".tmpl.md") {
            continue;
        }
        let raw = std::fs::read_to_string(entry.path()).expect("read template file");
        let body = extract_markdown_body_after_frontmatter(&raw);
        assert!(!body.is_empty(), "{file_name} has an empty template body");

        let words = body.split_whitespace().count();
        assert!(
            words <= MAX_TOOL_DESCRIPTION_WORDS,
            "{file_name} body exceeds MAX_TOOL_DESCRIPTION_WORDS ({words} > {MAX_TOOL_DESCRIPTION_WORDS})"
        );

        let tokens = estimate_tool_description_tokens(body);
        assert!(
            tokens <= MAX_TOOL_DESCRIPTION_TOKENS,
            "{file_name} body exceeds MAX_TOOL_DESCRIPTION_TOKENS ({tokens} > {MAX_TOOL_DESCRIPTION_TOKENS})"
        );

        for &jargon in FORBIDDEN_RUST_TYPE_JARGON {
            assert!(
                !body.contains(jargon),
                "{file_name} leaks internal Rust type jargon '{jargon}'"
            );
        }

        let lower = body.to_ascii_lowercase();
        for &filler in FORBIDDEN_CONVERSATIONAL_FILLER {
            assert!(
                !lower.contains(filler),
                "{file_name} contains conversational filler '{filler}'"
            );
        }
        checked_count = checked_count.saturating_add(1);
    }

    assert!(
        checked_count >= EXPECTED_SKILL_TEMPLATE_COUNT,
        "Expected at least {EXPECTED_SKILL_TEMPLATE_COUNT} skill templates in prompts/skills/, checked {checked_count}"
    );
}

/// Every lazy tool-category skill must render to a document the skill loader can parse.
///
/// Guards the frontmatter contract: `SkillLoader` only recognises frontmatter when the rendered
/// document's very first line is `---`, so stray leading whitespace in the template silently
/// strips a category's name, description, and `allowed_tools`.
#[test]
fn test_every_tool_group_skill_renders_parseable_frontmatter() {
    for &group in flm_agent::skill_categories::LAZY_TOOL_GROUP_SKILLS {
        let md = flm_agent::skill_categories::try_render_builtin_group_skill_markdown(group)
            .unwrap_or_else(|err| panic!("render {group:?} skill: {err}"));
        assert!(
            md.starts_with("---\n"),
            "{group:?} skill document must open with frontmatter, got: {:?}",
            md.chars().take(40).collect::<String>()
        );

        let (metadata, triggers, body) =
            flm_agent::skills::SkillLoader::parse_frontmatter_and_body(group.as_str(), &md);
        assert_eq!(metadata.name, group.as_str());
        assert_eq!(
            metadata.description,
            format!("{} [triggers: {}]", group.description(), group.as_str()),
            "{group:?} description must survive rendering, with the loader's trigger suffix"
        );
        assert_eq!(triggers, vec![group.as_str().to_owned()]);
        assert_eq!(
            metadata.allowed_tools,
            flm_agent::skill_categories::default_tools_for_group(group),
            "{group:?} skill must advertise exactly its built-in tool names"
        );
        assert!(
            body.contains(&format!("read_skill(name=\"{}\")", group.as_str())),
            "{group:?} skill body must tell the model how to activate the category"
        );
    }
}

/// `L113.E.3`: Asserts that neither `crates/flm-agent/src/prompts/mod.rs` nor
/// `crates/flm-agent/src/prompts/tool_prompts.rs` declares a hand-written `struct Params` or
/// `struct ParamsBuilder` mirror type over `md-tmpl`-generated parameters.
#[test]
fn test_no_handwritten_params_mirrors_in_prompt_modules() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut prompt_files = vec![manifest_dir.join("src/prompts/mod.rs")];
    let tool_prompts_dir = manifest_dir.join("src/prompts/tool_prompts");
    for entry in std::fs::read_dir(&tool_prompts_dir).expect("read src/prompts/tool_prompts") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            prompt_files.push(path);
        }
    }
    prompt_files.sort();
    let forbidden_re = regex::Regex::new(r"\bstruct\s+Params(?:Builder|\w*Item)?\b")
        .expect("compile forbidden struct Params regex");

    for file_path in &prompt_files {
        let src = std::fs::read_to_string(file_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", file_path.display()));
        for (idx, line) in src.lines().enumerate() {
            let code_only = line.split("//").next().unwrap_or("");
            assert!(
                !forbidden_re.is_match(code_only),
                "{}:{} declares a hand-written Params mirror struct ('{}'); template parameter types must be re-exported from md-tmpl's raw_templates (`L113.E.3`)",
                file_path.display(),
                idx + 1,
                code_only.trim()
            );
        }
    }

    let prompts_src = std::fs::read_to_string(&prompt_files[0]).expect("read src/prompts/mod.rs");
    assert!(
        prompts_src.contains("pub use raw_templates::{"),
        "crates/flm-agent/src/prompts/mod.rs must re-export template modules via `pub use raw_templates::{{..}}`"
    );
}
