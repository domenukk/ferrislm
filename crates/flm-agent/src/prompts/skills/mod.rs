#![forbid(unsafe_code)]
//! Progressive Skill Loader and Zone 0c context budget enforcement.
//!
//! Implements the 2% Zone 0c Context Budget Cap, `/skills`, `/skill-doctor`,
//! `/reload-skills` SHA-256 `ConsentRecord` verification (`L30.40`, `L78.F.1`),
//! and declarative `SKILL.md` `requires: { bins, env, os }` gating (`L138.E.1`).

use std::{collections::HashMap, fmt, path::Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::policy::Policy;

/// Built-in Rust skill name for structured code review (`L105.A.1`).
pub const BUILTIN_SKILL_CODE_REVIEW: &str = "code_review";
/// Built-in Rust skill name for offensive/defensive security auditing (`L105.A.1`).
pub const BUILTIN_SKILL_SECURITY_AUDIT: &str = "security_audit";
/// Built-in Rust skill name for DRY/YAGNI refactoring and simplification (`L105.A.1`).
pub const BUILTIN_SKILL_REFACTOR_SIMPLIFY: &str = "refactor_simplify";
/// Built-in Rust skill name for deterministic regression and unit test generation (`L105.A.1`).
pub const BUILTIN_SKILL_TEST_GENERATION: &str = "test_generation";
/// Built-in Rust skill name for systematic root-cause debugging (`L105.A.1`).
pub const BUILTIN_SKILL_DEBUG_ROOT_CAUSE: &str = "debug_root_cause";
/// Built-in Rust skill name for TypeScript + SCSS + HTML web app authoring and serving.
pub const BUILTIN_SKILL_WEB_APP: &str = "web_app";

const BUILTIN_SKILL_SPECS: &[(&str, &str)] = &[
    (
        BUILTIN_SKILL_CODE_REVIEW,
        r"---
name: code_review
description: Review diffs for bugs, edge cases, and type safety
triggers: [review, critique, pr, diff]
allowed_tools: [file_read, search_files, grep, vcs_diff, vcs_status, vcs_blame]
---
# Code Review Skill
1. Run `vcs_status` and `vcs_diff` to inspect modified files and hunks.
2. Read surrounding context with `file_read` and verify invariants, error handling, and strong types.
3. Report concrete defects with file paths, line numbers, severity, and minimal fix recommendations.",
    ),
    (
        BUILTIN_SKILL_SECURITY_AUDIT,
        r"---
name: security_audit
description: Audit untrusted inputs, sandbox boundaries, and injection sinks
triggers: [security, audit, vuln, exploit, cve]
allowed_tools: [file_read, search_files, grep, vcs_diff, python]
---
# Security Audit Skill
1. Enumerate untrusted inputs, deserialization boundaries, filesystem paths, and command execution sinks using `grep` and `search_files`.
2. Trace dataflow from entrypoints to privileged operations with `file_read`.
3. Produce reproducible proof-of-concept inputs and remediation patches for every finding.",
    ),
    (
        BUILTIN_SKILL_REFACTOR_SIMPLIFY,
        r"---
name: refactor_simplify
description: Deduplicate logic, eliminate dead code, and strengthen types
triggers: [refactor, simplify, deduplicate, cleanup]
allowed_tools: [file_read, edit_file, apply_patch, search_files, grep]
---
# Refactor & Simplify Skill
1. Locate duplicated logic, magic numbers, and over-engineered abstractions with `search_files` and `grep`.
2. Consolidate into strongly typed enums, constants, and reusable helpers via `edit_file` or `apply_patch`.
3. Preserve behavior while reducing line count and cyclomatic complexity.",
    ),
    (
        BUILTIN_SKILL_TEST_GENERATION,
        r"---
name: test_generation
description: Write deterministic unit and integration tests for happy and error paths
triggers: [test, coverage, regression, unit_test]
allowed_tools: [file_read, file_write, edit_file, search_files, shell]
---
# Test Generation Skill
1. Inspect the target module's public contract and error variants using `file_read`.
2. Write self-contained, deterministic tests asserting exact outputs and error paths.
3. Execute the targeted test binary via `shell` and verify zero flakes.",
    ),
    (
        BUILTIN_SKILL_DEBUG_ROOT_CAUSE,
        r"---
name: debug_root_cause
description: Trace root causes of panics, test failures, and state bugs
triggers: [debug, crash, panic, root_cause, failure]
allowed_tools: [file_read, search_files, grep, shell, python]
---
# Debug Root Cause Skill
1. Reproduce the exact failure or inspect stack traces and logs before proposing fixes.
2. Formulate a falsifiable hypothesis and trace the state mutation across callers with `grep` and `file_read`.
3. Apply the minimal root-cause fix and verify with a regression test.",
    ),
    (
        BUILTIN_SKILL_WEB_APP,
        r#"---
name: web_app
description: Build, verify, and serve TypeScript + SCSS + HTML web pages via web_modules and Axum
triggers: [web, webpage, website, html, typescript, scss, frontend, serve]
allowed_tools: [file_write, file_read, edit_file, webview_inspect, python]
---
# Web App Skill (TypeScript + SCSS + Axum)
1. Author scripts in TypeScript (`app.ts` or `<script lang="ts">`) and styles in SCSS (`styles.scss` or `<style lang="scss">`) instead of raw untyped JS/CSS; `web_modules` compiles `.ts` -> `.js` and `.scss` -> `.css` automatically.
2. Mount or navigate via `webview_inspect` (`action: "write_html"` or `action: "navigate"`), check `get_runtime_errors`, and test interactions with `click`/`input`/`evaluate`.
3. When the user wants the page served over HTTP, call `webview_inspect(action="serve")` to start the inbuilt Axum + `web_modules` server and report its `url`."#,
    ),
];

/// Maximum ratio of `max_context_length` allocated to Zone 0c skill catalog injection (`2%`, `L78.F.1`).
pub const MAX_SKILL_CATALOG_CONTEXT_RATIO: f64 = 0.02;

/// Token threshold at or above which a zero-invocation skill is flagged by `/skill-doctor` (`L78.F.1`).
pub const HIGH_TOKEN_SKILL_THRESHOLD: u32 = 100;

/// Origin source directory of a loaded skill (`L78.F.1`, `L79.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillSource {
    /// Workspace `.agents/skills/` directory.
    WorkspaceAgents,
    /// Workspace `.claude/skills/` directory.
    WorkspaceClaude,
    /// Workspace `.ferrislm/skills/` directory (`L79.A.2`).
    WorkspaceFerrisLm,
    /// User-global `~/.flm/skills/` or `~/.claude/skills/` directory.
    GlobalUser,
    /// Nested monorepo subdirectory skill (`<subdir>/.claude/skills/` or `<subdir>/.flm/skills/`).
    NestedWorkspace,
    /// Skill bundled inside an installed plugin.
    Plugin,
    /// Skill advertised directly by an MCP server (`server:skill`).
    McpServer,
    /// Built-in first-party skill.
    BuiltIn,
}

impl fmt::Display for SkillSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkspaceAgents => f.write_str(".agents/skills/"),
            Self::WorkspaceClaude => f.write_str(".claude/skills/"),
            Self::WorkspaceFerrisLm => f.write_str(".ferrislm/skills/"),
            Self::GlobalUser => f.write_str("~/.flm/skills/"),
            Self::NestedWorkspace => f.write_str("<subdir>/.claude/skills/"),
            Self::Plugin => f.write_str("plugin"),
            Self::McpServer => f.write_str("mcp"),
            Self::BuiltIn => f.write_str("built-in"),
        }
    }
}

/// Represents the user consent required to run a specific version of a script or skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsentRecord {
    /// SHA-256 hash digest of the authorized script/skill content.
    pub hash: String,
    /// Unix timestamp when the consent was granted.
    pub timestamp: u64,
}

/// Metadata describing a skill loaded by progressive disclosure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillMetadata {
    /// Name of the skill.
    pub name: String,
    /// Description of what the skill provides.
    pub description: String,
    /// List of tools allowed to be executed by this skill.
    pub allowed_tools: Vec<String>,
}

/// Enriched catalog entry for a skill with token footprint and telemetry (`L78.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedSkillEntry {
    /// Core skill metadata.
    pub metadata: SkillMetadata,
    /// Origin directory (`WorkspaceAgents`, `WorkspaceClaude`, `BuiltIn`).
    pub source: SkillSource,
    /// Relative or display path of the skill file (e.g. `.agents/skills/audit/SKILL.md`).
    pub relative_path: String,
    /// Estimated token footprint in Zone 0c.
    pub token_count: u32,
    /// Historical invocation count across recent turns/sessions.
    pub invocation_count: u32,
    /// Number of turns this skill metadata was present in context.
    pub turns_present: u32,
    /// Whether the skill is currently active in the Zone 0c catalog.
    pub active_in_catalog: bool,
    /// SHA-256 hex digest of the skill file on disk.
    pub sha256_hex: String,
}

/// Discovers all workspace skills under `workspace_root` and returns their [`SkillMetadata`] (`L79.A.2`).
#[must_use]
pub fn discover_skills(workspace_root: impl AsRef<Path>) -> Vec<SkillMetadata> {
    let root = workspace_root.as_ref();
    let mut loader = SkillLoader::new(root.to_string_lossy().into_owned());
    loader
        .discover_workspace_skills(root)
        .into_iter()
        .map(|entry| entry.metadata)
        .collect()
}

/// Result of enforcing [`MAX_SKILL_CATALOG_CONTEXT_RATIO`] on Zone 0c skill catalog injection (`L78.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillCatalogInjectionResult {
    /// Skills selected for injection within the 2% context window budget.
    pub injected_skills: Vec<LoadedSkillEntry>,
    /// Skills omitted due to exceeding the 2% context window budget.
    pub omitted_skills: Vec<LoadedSkillEntry>,
    /// Total tokens consumed by `injected_skills`.
    pub total_injected_tokens: u32,
    /// Computed 2% token cap (`floor(max_context_length * 0.02)`).
    pub budget_cap_tokens: u32,
}

/// Diagnostic row produced by `/skill-doctor` (`L78.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillDoctorDiagnostic {
    /// Skill identifier.
    pub skill_name: String,
    /// Skill source location.
    pub source: SkillSource,
    /// Per-turn token footprint.
    pub token_count: u32,
    /// Number of turns the skill was injected into context.
    pub turns_present: u32,
    /// Cumulative token cost (`token_count * turns_present`).
    pub cumulative_token_cost: u64,
    /// Actual invocation count across those turns.
    pub invocation_count: u32,
    /// `true` if `invocation_count == 0` and `token_count >= HIGH_TOKEN_SKILL_THRESHOLD`.
    pub flagged_zero_invocation_high_token: bool,
    /// Actionable optimization recommendation.
    pub recommendation: String,
}

/// Computes the lowercase hex SHA-256 digest of `content`.
#[must_use]
pub fn compute_skill_sha256_hex(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

impl SkillMetadata {
    /// Extract frontmatter triggers associated with this skill (`L79.A.2`).
    #[must_use]
    pub fn triggers(&self) -> Vec<String> {
        if let Some((_, rest)) = self.description.split_once("[triggers:")
            && let Some((inner, _)) = rest.split_once(']')
        {
            return inner
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
        }
        Vec::new()
    }

    /// Extract declarative `requires` (`bins`, `env`, `os`) associated with this skill (`L138.E.1`).
    #[must_use]
    pub fn requires(&self) -> SkillRequirements {
        if let Some((_, rest)) = self.description.split_once(REQUIRES_TAG_PREFIX)
            && let Some((inner, _)) = rest.split_once(']')
        {
            return SkillRequirements::from_inline_tag(inner);
        }
        SkillRequirements::default()
    }

    /// Returns a copy of this [`SkillMetadata`] with `requires` attached (`L138.E.1`).
    #[must_use]
    pub fn with_requires(mut self, requires: impl std::borrow::Borrow<SkillRequirements>) -> Self {
        self.set_requires(requires.borrow());
        self
    }

    /// Updates the declarative [`SkillRequirements`] attached to this [`SkillMetadata`] (`L138.E.1`).
    pub fn set_requires(&mut self, requires: &SkillRequirements) {
        let base = self.description_without_requires();
        if requires.is_empty() {
            self.description = base;
        } else if base.is_empty() {
            self.description = requires.to_inline_tag();
        } else {
            self.description = format!("{base} {}", requires.to_inline_tag());
        }
    }

    /// Returns `self.description` with any trailing `[requires: ...]` tag stripped so Zone 0c
    /// rendering never leaks requirement tags into prompt tokens (`L138.E.1`).
    #[must_use]
    pub fn description_without_requires(&self) -> String {
        if let Some((before, rest)) = self.description.split_once(REQUIRES_TAG_PREFIX)
            && let Some((_, after)) = rest.split_once(']')
        {
            let joined = format!("{}{}", before.trim_end(), after);
            return joined.trim().to_owned();
        }
        self.description.clone()
    }
}

/// Declarative environment and platform requirements parsed from `SKILL.md` frontmatter (`L138.E.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRequirements {
    /// Executable binary names that must exist on `PATH`.
    #[serde(default)]
    pub bins: Vec<String>,
    /// Environment variables or `SecretStore` keys that must be set and non-empty.
    #[serde(default)]
    pub env: Vec<String>,
    /// Allowed operating systems (e.g. `["linux", "macos", "windows", "android", "ios"]`).
    #[serde(default)]
    pub os: Vec<String>,
}

impl SkillRequirements {
    /// Returns `true` if no binary, environment variable, or OS constraints are declared.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bins.is_empty() && self.env.is_empty() && self.os.is_empty()
    }

    /// Encodes non-empty requirements into a canonical single-line tag (`[requires: bins=...; env=...; os=...]`).
    #[must_use]
    pub fn to_inline_tag(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        format!(
            "[requires: bins={}; env={}; os={}]",
            self.bins.join(","),
            self.env.join(","),
            self.os.join(",")
        )
    }

    /// Parses [`SkillRequirements`] from the interior of a `[requires: ...]` tag.
    #[must_use]
    pub fn from_inline_tag(inner: &str) -> Self {
        let mut req = Self::default();
        for part in inner.split(';') {
            let trimmed = part.trim();
            if let Some(v) = trimmed.strip_prefix("bins=") {
                req.bins = SkillLoader::parse_list_value(v);
            } else if let Some(v) = trimmed.strip_prefix("env=") {
                req.env = SkillLoader::parse_list_value(v);
            } else if let Some(v) = trimmed.strip_prefix("os=") {
                req.os = SkillLoader::parse_list_value(v);
            }
        }
        req
    }

    /// Parses an inline YAML map (`{ bins: [gh], env: [GH_TOKEN], os: [linux, macos] }`).
    #[must_use]
    pub fn parse_inline_yaml_map(raw: &str) -> Self {
        let mut req = Self::default();
        let inner = raw
            .trim()
            .trim_start_matches('{')
            .trim_end_matches('}')
            .trim();
        if inner.is_empty() {
            return req;
        }
        for key in ["bins", "env", "os"] {
            let pattern = format!("{key}:");
            if let Some(idx) = inner.find(&pattern) {
                let after = inner[idx + pattern.len()..].trim_start();
                let value_slice = if after.starts_with('[') {
                    after.find(']').map_or(after, |end| &after[..=end])
                } else {
                    after.split([',', '}']).next().unwrap_or("")
                };
                let parsed = SkillLoader::parse_list_value(value_slice);
                match key {
                    "bins" => req.bins = parsed,
                    "env" => req.env = parsed,
                    "os" => req.os = parsed,
                    _ => {}
                }
            }
        }
        req
    }
}

/// Specific unmet requirement preventing a skill from entering Zone 0c (`L138.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnmetSkillRequirement {
    /// Required executable binary was not found on `PATH`.
    MissingBin(String),
    /// Required environment variable or secret key is missing or empty.
    MissingEnv(String),
    /// Current operating system is not in the skill's `requires.os` allowlist.
    UnsupportedOs {
        /// Active operating system name.
        current: String,
        /// Allowed operating system names from `requires.os`.
        allowed: Vec<String>,
    },
    /// Blocked by Apple App Store Review Guideline 2.5.2 (`!allows_jit_or_child_exec`).
    IosGuidelineBlocked(String),
}

impl fmt::Display for UnmetSkillRequirement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBin(bin) => {
                f.write_str("missing bin: ")?;
                f.write_str(bin)
            }
            Self::MissingEnv(var) => {
                f.write_str("missing env: ")?;
                f.write_str(var)
            }
            Self::UnsupportedOs { current, allowed } => {
                f.write_str("unsupported os: ")?;
                f.write_str(current)?;
                if !allowed.is_empty() {
                    f.write_str(" (allowed: ")?;
                    f.write_str(&allowed.join(", "))?;
                    f.write_str(")")?;
                }
                Ok(())
            }
            Self::IosGuidelineBlocked(reason) => {
                f.write_str("ios guideline 2.5.2 blocked: ")?;
                f.write_str(reason)
            }
        }
    }
}

/// Eligibility status of a discovered skill (`L138.E.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillEligibility {
    /// All `bins`, `env`, `os`, and host capability requirements are met.
    #[default]
    Eligible,
    /// One or more requirements are unmet; the skill consumes `0` tokens in Zone 0c.
    Unmet(Vec<UnmetSkillRequirement>),
}

impl SkillEligibility {
    /// Returns `true` if all requirements are met.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible)
    }

    /// Returns the slice of unmet requirements (`&[]` when eligible).
    #[must_use]
    pub fn unmet_requirements(&self) -> &[UnmetSkillRequirement] {
        match self {
            Self::Eligible => &[],
            Self::Unmet(reasons) => reasons,
        }
    }
}

/// Per-skill eligibility audit entry produced by [`SkillLoader::audit_skill_eligibility`] (`L138.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillEligibilityAudit {
    /// Skill identifier.
    pub skill_name: String,
    /// Origin directory (`SkillSource`).
    pub source: SkillSource,
    /// Relative path to `SKILL.md`.
    pub relative_path: String,
    /// Parsed declarative requirements.
    pub requires: SkillRequirements,
    /// Evaluated eligibility outcome.
    pub eligibility: SkillEligibility,
}

/// Complete parsed `SKILL.md` frontmatter and markdown body (`L138.E.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillFrontmatter {
    /// Skill identifier.
    pub name: String,
    /// Clean single-line description.
    pub description: String,
    /// Frontmatter trigger keywords.
    #[serde(default)]
    pub triggers: Vec<String>,
    /// Allowed tool names.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Declarative environment gating requirements (`bins`, `env`, `os`).
    #[serde(default)]
    pub requires: SkillRequirements,
    /// Extended execution and invocation options (`context: fork`, `agent`, `model`, `effort`, `paths`, `disable-model-invocation`, `user-invocable`, `hooks`).
    #[serde(default)]
    pub options: SkillInvocationOptions,
    /// Markdown instruction body following the frontmatter.
    #[serde(default)]
    pub body: String,
}

impl SkillFrontmatter {
    /// Converts this parsed frontmatter into a [`SkillMetadata`] preserving triggers and `requires`.
    #[must_use]
    pub fn to_skill_metadata(&self) -> SkillMetadata {
        let mut full_desc = if self.triggers.is_empty() {
            self.description.clone()
        } else {
            format!(
                "{} [triggers: {}]",
                self.description,
                self.triggers.join(", ")
            )
        };
        if !self.requires.is_empty() {
            if !full_desc.is_empty() {
                full_desc.push(' ');
            }
            full_desc.push_str(&self.requires.to_inline_tag());
        }
        SkillMetadata {
            name: self.name.clone(),
            description: full_desc,
            allowed_tools: self.allowed_tools.clone(),
        }
    }
}

fn clean_inline_meta(raw: &str) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| {
            if matches!(c, '\n' | '\r' | '\0') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let neutralized = crate::hardening::neutralize_chatml_delimiters(&single_line);
    crate::prompts::sanitize_prompt_interpolation(&neutralized)
        .trim()
        .to_owned()
}

/// Parses `SKILL.md` YAML frontmatter (`name`, `description`, `triggers`, `allowed_tools`, `requires`) and body (`L138.E.1`).
fn try_apply_invocation_option_line(
    trimmed: &str,
    options: &mut SkillInvocationOptions,
) -> Option<bool> {
    if let Some(v) = trimmed.strip_prefix("context:") {
        if let Some(ctx) = SkillExecutionContext::parse_token(v) {
            options.context = ctx;
        }
        return Some(false);
    }
    if let Some(v) = trimmed.strip_prefix("agent:") {
        let clean = v.trim().trim_matches('"').trim_matches('\'');
        if !clean.is_empty() {
            options.agent = Some(clean_inline_meta(clean));
        }
        return Some(false);
    }
    if let Some(v) = trimmed.strip_prefix("model:") {
        let clean = v.trim().trim_matches('"').trim_matches('\'');
        if !clean.is_empty() {
            options.model = Some(clean_inline_meta(clean));
        }
        return Some(false);
    }
    if let Some(v) = trimmed.strip_prefix("effort:") {
        options.effort = flm_config::ReasoningEffortLevel::parse_token(v);
        return Some(false);
    }
    if let Some(v) = trimmed
        .strip_prefix("argument-hint:")
        .or_else(|| trimmed.strip_prefix("argument_hint:"))
    {
        let clean = v.trim().trim_matches('"').trim_matches('\'');
        if !clean.is_empty() {
            options.argument_hint = Some(clean_inline_meta(clean));
        }
        return Some(false);
    }
    if let Some(v) = trimmed
        .strip_prefix("disable-model-invocation:")
        .or_else(|| trimmed.strip_prefix("disable_model_invocation:"))
    {
        options.disable_model_invocation =
            matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "yes" | "1");
        return Some(false);
    }
    if let Some(v) = trimmed
        .strip_prefix("user-invocable:")
        .or_else(|| trimmed.strip_prefix("user_invocable:"))
    {
        options.user_invocable =
            !matches!(v.trim().to_ascii_lowercase().as_str(), "false" | "no" | "0");
        return Some(false);
    }
    None
}

fn parse_requires_subkey_line(
    trimmed: &str,
    requires: &mut SkillRequirements,
) -> Option<&'static str> {
    let parse = |rest: &str| {
        let val = rest.trim();
        (!val.is_empty() && val != ">" && val != "|").then(|| SkillLoader::parse_list_value(val))
    };
    if let Some(v) = trimmed.strip_prefix("bins:") {
        if let Some(items) = parse(v) {
            requires.bins = items;
        }
        return Some("bins");
    }
    if let Some(v) = trimmed.strip_prefix("env:") {
        if let Some(items) = parse(v) {
            requires.env = items;
        }
        return Some("env");
    }
    if let Some(v) = trimmed.strip_prefix("os:") {
        if let Some(items) = parse(v) {
            requires.os = items;
        }
        return Some("os");
    }
    None
}

/// Parses full `SKILL.md` frontmatter (including Claude Code superset options) and separates body.
#[must_use]
pub fn parse_skill_frontmatter(default_name: &str, content: &str) -> SkillFrontmatter {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum ActiveField {
        None,
        Name,
        Description,
        Triggers,
        AllowedTools,
        Paths,
        Hooks,
        Requires,
        RequiresBins,
        RequiresEnv,
        RequiresOs,
    }

    let mut name = default_name.to_owned();
    let mut desc = String::new();
    let mut triggers = Vec::new();
    let mut allowed_tools = Vec::new();
    let mut requires = SkillRequirements::default();
    let mut options = SkillInvocationOptions::default();
    let mut body_lines = Vec::new();

    let has_fence = content.lines().next().is_some_and(|l| l.trim() == "---");
    let mut in_frontmatter = true;
    let mut active_field = ActiveField::None;

    for (idx, line) in content.lines().enumerate() {
        if has_fence && idx == 0 {
            continue;
        }
        let trimmed = line.trim();
        if has_fence && in_frontmatter && trimmed == "---" {
            in_frontmatter = false;
            active_field = ActiveField::None;
            continue;
        }
        if !in_frontmatter || (!has_fence && idx >= 16) {
            body_lines.push(line);
            continue;
        }
        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        let in_req = matches!(
            active_field,
            ActiveField::Requires
                | ActiveField::RequiresBins
                | ActiveField::RequiresEnv
                | ActiveField::RequiresOs
        );
        if in_req && let Some(kind) = parse_requires_subkey_line(trimmed, &mut requires) {
            active_field = match kind {
                "bins" => ActiveField::RequiresBins,
                "env" => ActiveField::RequiresEnv,
                _ => ActiveField::RequiresOs,
            };
            continue;
        }
        if let Some(v) = trimmed.strip_prefix("name:") {
            let parsed = v.trim().trim_matches('"').trim_matches('\'');
            if !parsed.is_empty() {
                parsed.clone_into(&mut name);
            }
            active_field = ActiveField::Name;
        } else if let Some(v) = trimmed.strip_prefix("description:") {
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if val != ">" && val != "|" {
                val.clone_into(&mut desc);
            }
            active_field = ActiveField::Description;
        } else if let Some(v) = trimmed.strip_prefix("triggers:") {
            let val = v.trim();
            if !val.is_empty() && val != ">" && val != "|" {
                triggers = SkillLoader::parse_list_value(val);
            }
            active_field = ActiveField::Triggers;
        } else if let Some(v) = trimmed
            .strip_prefix("allowed_tools:")
            .or_else(|| trimmed.strip_prefix("allowed-tools:"))
        {
            let val = v.trim();
            if !val.is_empty() && val != ">" && val != "|" {
                allowed_tools = SkillLoader::parse_list_value(val);
            }
            active_field = ActiveField::AllowedTools;
        } else if let Some(v) = trimmed.strip_prefix("requires:") {
            let val = v.trim();
            if val.starts_with('{') {
                requires = SkillRequirements::parse_inline_yaml_map(val);
            }
            active_field = ActiveField::Requires;
        } else if try_apply_invocation_option_line(trimmed, &mut options).is_some() {
            active_field = ActiveField::None;
        } else if let Some(v) = trimmed
            .strip_prefix("paths:")
            .or_else(|| trimmed.strip_prefix("globs:"))
        {
            let val = v.trim();
            if !val.is_empty() && val != ">" && val != "|" {
                options.paths = SkillLoader::parse_list_value(val);
            }
            active_field = ActiveField::Paths;
        } else if let Some(v) = trimmed.strip_prefix("hooks:") {
            let val = v.trim();
            if !val.is_empty() && val != ">" && val != "|" {
                options.hooks = SkillLoader::parse_list_value(val);
            }
            active_field = ActiveField::Hooks;
        } else if trimmed.starts_with('-') && (has_fence || active_field != ActiveField::None) {
            let item = trimmed
                .trim_start_matches('-')
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            if !item.is_empty() {
                match active_field {
                    ActiveField::Triggers => triggers.push(item.to_owned()),
                    ActiveField::AllowedTools => allowed_tools.push(item.to_owned()),
                    ActiveField::Paths => options.paths.push(item.to_owned()),
                    ActiveField::Hooks => options.hooks.push(item.to_owned()),
                    ActiveField::RequiresBins => requires.bins.push(item.to_owned()),
                    ActiveField::RequiresEnv => requires.env.push(item.to_owned()),
                    ActiveField::RequiresOs => requires.os.push(item.to_owned()),
                    _ => {
                        if !has_fence {
                            body_lines.push(line);
                        }
                    }
                }
            }
        } else if has_fence && is_indented && active_field == ActiveField::Description {
            let cont = trimmed.trim_matches('"').trim_matches('\'');
            if !cont.is_empty() {
                if !desc.is_empty() {
                    desc.push(' ');
                }
                desc.push_str(cont);
            }
        } else if has_fence {
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                active_field = ActiveField::None;
            }
        } else {
            body_lines.push(line);
        }
    }

    if desc.is_empty() {
        body_lines
            .iter()
            .map(|l| l.trim().trim_start_matches('#').trim())
            .find(|l| !l.is_empty())
            .unwrap_or(default_name)
            .clone_into(&mut desc);
    }
    let sanitized_requires = SkillRequirements {
        bins: requires
            .bins
            .into_iter()
            .map(|b| clean_inline_meta(&b))
            .filter(|b| !b.is_empty())
            .collect(),
        env: requires
            .env
            .into_iter()
            .map(|e| clean_inline_meta(&e))
            .filter(|e| !e.is_empty())
            .collect(),
        os: requires
            .os
            .into_iter()
            .map(|o| clean_inline_meta(&o).to_ascii_lowercase())
            .filter(|o| !o.is_empty())
            .collect(),
    };
    let raw_body = body_lines.join("\n").trim().to_owned();
    SkillFrontmatter {
        name: clean_inline_meta(&name),
        description: clean_inline_meta(&desc),
        triggers: triggers
            .into_iter()
            .map(|t| clean_inline_meta(&t))
            .filter(|t| !t.is_empty())
            .collect(),
        allowed_tools,
        requires: sanitized_requires,
        options,
        body: if raw_body.is_empty() {
            content.to_owned()
        } else {
            raw_body
        },
    }
}

/// Loader for dynamic agent skills (`L30.40`, `L78.F.1`, `L79.A.2`, `L138.E.1`).
#[derive(Debug, Clone, Default)]
pub struct SkillLoader {
    /// Top level dir for skills.
    pub base_dir: String,
    /// Loaded skills cache updated in-place by `/reload-skills`.
    pub loaded_skills: Vec<LoadedSkillEntry>,
    /// Optional environment / `SecretStore` key-value overrides consulted during `requires.env` checks.
    pub env_overrides: HashMap<String, String>,
    /// Optional host capabilities override for eligibility evaluation.
    pub host_capabilities_override: Option<crate::host_capabilities::HostCapabilities>,
    /// Optional target OS override (e.g. `"ios"`, `"linux"`, `"macos"`) for eligibility evaluation.
    pub os_override: Option<String>,
    /// Optional `PATH` override for `requires.bins` lookup.
    pub path_override: Option<String>,
    /// Registered MCP-bundled skills (`server:skill`) cached for Zone 0c and `read_skill`.
    pub mcp_skills: HashMap<String, McpBundledSkillSpec>,
    /// Additional plugin/global skill root directories scanned alongside workspace roots.
    pub extra_skill_dirs: Vec<std::path::PathBuf>,
}

pub mod builtin_workflow_skills;
pub mod skill_preprocess;
pub mod skills_requirements;
mod skills_tail;

pub use builtin_workflow_skills::{
    BUILTIN_SKILL_DOCUMENT_AUTHORING, BUILTIN_SKILL_PR_LIFECYCLE, BUILTIN_SKILL_SESSION_RETRO,
    BUILTIN_SKILL_SKILL_CREATOR, BUILTIN_SKILL_SPEC_INTERVIEW, BUILTIN_SKILL_TDD_RED_GREEN,
    BUILTIN_SKILL_VERIFICATION_GATE, EXTENDED_BUILTIN_WORKFLOW_SKILLS,
};
pub use skill_preprocess::{
    MAX_SKILL_POSITIONAL_ARGS, McpBundledSkillSpec, PLACEHOLDER_ARGUMENTS,
    PLACEHOLDER_CLAUDE_SKILL_DIR, PLACEHOLDER_FLM_SKILL_DIR, PreprocessedSkillBody,
    SkillExecutionContext, SkillInvocationOptions, SkillPreprocessPolicy,
    collect_nested_skill_dirs, default_global_skill_dirs, preprocess_skill_body,
    split_skill_arguments,
};
pub use skills_requirements::{
    DEFAULT_GLOBAL_SKILLS_REL_DIR, DEFAULT_WORKSPACE_SKILLS_REL_DIR, REQUIRES_TAG_PREFIX,
    SKILL_CONSENT_FILE_NAME, SKILLS_CONSENTS_MAP_FILE_NAME, SkillInstallError, SkillInstallOptions,
    SkillInstallReceipt, effective_os_for_host, evaluate_skill_eligibility,
    evaluate_skill_requirements_with_env, install_skill_from_git_or_path, is_executable_in_path,
    remove_installed_skill, resolve_skills_root_dir,
};

pub use crate::tools::skill_tool::{ReadSkillArgs, ReadSkillResult, ReadSkillTool};
