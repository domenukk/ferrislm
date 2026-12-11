//! Submodule `skills_tail` extracted from `skills.rs` (`L113.B`).

pub(super) use super::*;

impl SkillLoader {
    /// Creates a new `SkillLoader` rooted at `base_dir` pre-seeded with first-party built-in Rust skills (`L105.A.1`).
    #[must_use]
    pub fn new(base_dir: String) -> Self {
        Self {
            base_dir,
            loaded_skills: Self::builtin_skills(),
            env_overrides: HashMap::new(),
            host_capabilities_override: None,
            os_override: None,
            path_override: None,
            mcp_skills: HashMap::new(),
            extra_skill_dirs: Vec::new(),
        }
    }

    /// Registers MCP-bundled skills (`server:skill`) so they appear in Zone 0c and `read_skill`.
    pub fn register_mcp_skills(&mut self, specs: Vec<McpBundledSkillSpec>) {
        for spec in specs {
            let canonical = spec.canonical_name();
            let sha256_hex = compute_skill_sha256_hex(&spec.instructions);
            let meta = SkillMetadata {
                name: canonical.clone(),
                description: spec.description.clone(),
                allowed_tools: spec.allowed_tools.clone(),
            };
            let token_count =
                u32::try_from((meta.name.len() + meta.description.len()).div_euclid(4))
                    .map_or(u32::MAX, |v| v.max(1));
            self.loaded_skills
                .retain(|existing| existing.metadata.name != canonical);
            self.loaded_skills.push(LoadedSkillEntry {
                metadata: meta,
                source: SkillSource::McpServer,
                relative_path: format!("mcp://{canonical}/SKILL.md"),
                token_count,
                invocation_count: 0,
                turns_present: 1,
                active_in_catalog: true,
                sha256_hex,
            });
            self.mcp_skills.insert(canonical, spec);
        }
        self.loaded_skills
            .sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    }

    /// Registers additional skill root directories (e.g., from installed plugins or global config).
    pub fn add_extra_skill_dirs(&mut self, dirs: impl IntoIterator<Item = std::path::PathBuf>) {
        for dir in dirs {
            if !self.extra_skill_dirs.contains(&dir) {
                self.extra_skill_dirs.push(dir);
            }
        }
    }

    /// Replaces the list of additional plugin/global skill root directories cleanly.
    pub fn set_extra_skill_dirs(&mut self, dirs: Vec<std::path::PathBuf>) {
        self.extra_skill_dirs = dirs;
    }

    /// Validates that a skill lookup identifier contains no path traversal, path separators,
    /// NUL bytes, or leading option/dot characters.
    #[must_use]
    pub fn is_valid_skill_lookup_name(skill_name: &str) -> bool {
        let t = skill_name.trim();
        !t.is_empty()
            && t.len() <= 128
            && !t.starts_with(['-', '.', '/', '\\'])
            && !t.contains("..")
            && !t.contains(['/', '\\', '\0'])
            && t.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
    }

    /// Returns a copy of this [`SkillLoader`] with an environment / `SecretStore` override (`L138.E.1`).
    #[must_use]
    pub fn with_env_override(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_overrides.insert(key.into(), value.into());
        self
    }

    /// Inserts an environment / `SecretStore` override for `requires.env` evaluation (`L138.E.1`).
    pub fn set_env_override(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.env_overrides.insert(key.into(), value.into());
    }

    /// Returns a copy of this [`SkillLoader`] with an explicit [`crate::host_capabilities::HostCapabilities`] override (`L138.E.1`).
    #[must_use]
    pub const fn with_host_capabilities(
        mut self,
        caps: crate::host_capabilities::HostCapabilities,
    ) -> Self {
        self.host_capabilities_override = Some(caps);
        self
    }

    /// Returns a copy of this [`SkillLoader`] with an explicit target OS override (`L138.E.1`).
    #[must_use]
    pub fn with_os_override(mut self, os: impl Into<String>) -> Self {
        self.os_override = Some(os.into());
        self
    }

    /// Returns a copy of this [`SkillLoader`] with an explicit `PATH` override (`L138.E.1`).
    #[must_use]
    pub fn with_path_override(mut self, path: impl Into<String>) -> Self {
        self.path_override = Some(path.into());
        self
    }

    /// Returns the raw markdown content (frontmatter + body) for a built-in Rust skill (`L105.A.1`).
    #[must_use]
    pub fn builtin_skill_content(skill_name: &str) -> Option<&'static str> {
        BUILTIN_SKILL_SPECS
            .iter()
            .chain(EXTENDED_BUILTIN_WORKFLOW_SKILLS.iter())
            .find(|(name, _)| *name == skill_name)
            .map(|(_, content)| *content)
    }

    /// Returns the canonical list of built-in Rust skills (`SkillSource::BuiltIn`, `L105.A.1`).
    #[must_use]
    pub fn builtin_skills() -> Vec<LoadedSkillEntry> {
        static BUILTIN_SKILLS_CACHE: std::sync::OnceLock<Vec<LoadedSkillEntry>> =
            std::sync::OnceLock::new();
        BUILTIN_SKILLS_CACHE
            .get_or_init(|| {
                let mut out = Vec::with_capacity(
                    BUILTIN_SKILL_SPECS.len() + EXTENDED_BUILTIN_WORKFLOW_SKILLS.len() + 6,
                );
                for (name, content) in BUILTIN_SKILL_SPECS
                    .iter()
                    .chain(EXTENDED_BUILTIN_WORKFLOW_SKILLS.iter())
                {
                    let (metadata, _triggers, _body) =
                        Self::parse_frontmatter_and_body(name, content);
                    let sha256_hex = compute_skill_sha256_hex(content);
                    let meta_summary_len = (metadata.name.len() + metadata.description.len())
                        .div_euclid(4)
                        .clamp(1, 1_000_000);
                    let token_count = match u32::try_from(meta_summary_len) {
                        Ok(cnt) => cnt,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "Skill priority overflowed u32; clamping to 1_000_000"
                            );
                            1_000_000
                        }
                    };
                    out.push(LoadedSkillEntry {
                        metadata,
                        source: SkillSource::BuiltIn,
                        relative_path: format!("builtin://{name}/SKILL.md"),
                        token_count,
                        invocation_count: 0,
                        turns_present: 1,
                        active_in_catalog: true,
                        sha256_hex,
                    });
                }
                out.extend(crate::skill_categories::builtin_tool_group_skills());
                out
            })
            .clone()
    }

    /// Parse frontmatter (`name`, `description`, `triggers`, `allowed_tools`, `requires`) and separate the instruction body (`L79.A.2`, `L138.E.1`).
    ///
    /// Supports standard YAML frontmatter (`---` delimiters), multiline descriptions,
    /// and YAML block/inline lists for `allowed_tools`, `triggers`, and `requires: { bins, env, os }`.
    #[must_use]
    pub fn parse_frontmatter_and_body(
        default_name: &str,
        content: &str,
    ) -> (SkillMetadata, Vec<String>, String) {
        let parsed = parse_skill_frontmatter(default_name, content);
        let metadata = parsed.to_skill_metadata();
        (metadata, parsed.triggers, parsed.body)
    }

    pub(super) fn parse_list_value(raw: &str) -> Vec<String> {
        raw.trim()
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_owned())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// Loads the frontmatter metadata for a skill without loading its full instruction body (`L79.A.2`).
    #[must_use]
    pub fn load_metadata(&self, skill_name: &str) -> Option<SkillMetadata> {
        if let Some(found) = self
            .loaded_skills
            .iter()
            .find(|s| s.metadata.name == skill_name)
        {
            return Some(found.metadata.clone());
        }
        let root = Path::new(&self.base_dir);
        if let Some((path, _)) = Self::locate_skill_file(root, skill_name)
            && let Ok(content) = std::fs::read_to_string(&path)
        {
            let (meta, _, _) = Self::parse_frontmatter_and_body(skill_name, &content);
            return Some(meta);
        }
        Some(SkillMetadata {
            name: skill_name.to_owned(),
            description: format!("Skill {skill_name}"),
            allowed_tools: vec![],
        })
    }

    /// Loads the full instructions for a skill, asserting that it matches the provided `consent` hash.
    ///
    /// # Errors
    /// Returns a `String` containing the mismatch text if the computed SHA-256 hash does not match the consent record.
    pub fn load_instructions(
        &self,
        _skill_name: &str,
        file_content: &str,
        consent: &ConsentRecord,
    ) -> Result<String, String> {
        let digest = compute_skill_sha256_hex(file_content);
        if digest != consent.hash {
            return Err("ConsentRecord hash mismatch".to_owned());
        }
        Ok(file_content.to_owned())
    }

    /// Returns the required [`crate::host_capabilities::CapabilitySet`] for a given tool name (`L79.A.2`).
    #[must_use]
    pub fn required_capability_for_tool(
        tool_name: &str,
    ) -> crate::host_capabilities::CapabilitySet {
        use crate::host_capabilities::CapabilitySet;
        let lower = tool_name.to_ascii_lowercase();
        if lower == "shell" {
            CapabilitySet::SHELL_EXEC
        } else if lower == "file_write" || lower == "edit_file" {
            CapabilitySet::FS_WRITE
        } else if lower == "file_read" || lower == "list_dir" || lower == "search_files" {
            CapabilitySet::FS_READ
        } else if lower == "http_request"
            || lower == "http_fetch"
            || lower == "web_fetch"
            || lower == "web_search"
            || lower == "wikipedia"
        {
            CapabilitySet::NET_HTTP
        } else if lower == "spawn_subagent" {
            CapabilitySet::SUBAGENT_SPAWN
        } else {
            CapabilitySet::empty()
        }
    }

    /// Intersects `skill_allowed_tools` with `parent_caps` (`allowed_tools ∩ parent_capabilities`),
    /// guaranteeing a skill can never widen parent capabilities (`L79.A.2`).
    #[must_use]
    pub fn narrow_capability_set(
        &self,
        parent_caps: crate::host_capabilities::CapabilitySet,
        skill_allowed_tools: &[String],
    ) -> (crate::host_capabilities::CapabilitySet, Vec<String>) {
        use crate::host_capabilities::CapabilitySet;
        let mut union_requested = CapabilitySet::empty();
        let mut filtered_tools = Vec::new();
        for tool in skill_allowed_tools {
            let req = Self::required_capability_for_tool(tool);
            if parent_caps.contains(req) {
                union_requested = union_requested.union(req);
                filtered_tools.push(tool.clone());
            }
        }
        let narrowed_caps = parent_caps.intersection(union_requested);
        (narrowed_caps, filtered_tools)
    }

    /// Produces a narrowed execution policy strictly bounding capabilities for this skill (`L79.A.2`).
    #[must_use]
    pub fn narrow_capabilities(
        &self,
        session_policy: &Policy,
        skill_allowed_tools: &[String],
    ) -> Policy {
        let mut narrowed = session_policy.clone();
        let allowed_set: std::collections::HashSet<crate::types::ToolName> = skill_allowed_tools
            .iter()
            .filter(|name| {
                let perm = match Self::required_capability_for_tool(name) {
                    c if c == crate::host_capabilities::CapabilitySet::SHELL_EXEC => {
                        crate::permission::Permission::Dangerous
                    }
                    c if c == crate::host_capabilities::CapabilitySet::FS_WRITE => {
                        crate::permission::Permission::WriteLocal
                    }
                    c if c == crate::host_capabilities::CapabilitySet::FS_READ => {
                        crate::permission::Permission::ReadLocal
                    }
                    c if c == crate::host_capabilities::CapabilitySet::NET_HTTP => {
                        crate::permission::Permission::Network
                    }
                    _ => crate::permission::Permission::Pure,
                };
                session_policy.decide(&crate::types::ToolName::new(name.as_str()), perm, None)
                    != crate::policy::Decision::Deny
            })
            .map(|name| crate::types::ToolName::new(name.as_str()))
            .collect();
        narrowed.skill_allowed_tools = Some(match narrowed.skill_allowed_tools.take() {
            Some(existing) => existing.intersection(&allowed_set).cloned().collect(),
            None => allowed_set,
        });
        narrowed
    }

    pub(super) fn locate_skill_file(
        workspace_root: &Path,
        skill_name: &str,
    ) -> Option<(std::path::PathBuf, SkillSource)> {
        let search_dirs = [
            (".agents/skills", SkillSource::WorkspaceAgents),
            (".claude/skills", SkillSource::WorkspaceClaude),
            (".ferrislm/skills", SkillSource::WorkspaceFerrisLm),
            (".flm/skills", SkillSource::WorkspaceFerrisLm),
        ];
        if !Self::is_valid_skill_lookup_name(skill_name) {
            return None;
        }
        for (rel, source) in search_dirs {
            let dir = workspace_root.join(rel);
            let Ok(canon_dir) = flm_config::security::canonicalize_clean(&dir) else {
                continue;
            };
            for sub in ["SKILL.md", "skill.tmpl.md", "skill.md"] {
                let candidate = dir.join(skill_name).join(sub);
                if candidate.is_file()
                    && let Ok(canon) = flm_config::security::canonicalize_clean(&candidate)
                    && canon.starts_with(&canon_dir)
                {
                    return Some((canon, source));
                }
            }
            for ext in ["md", "tmpl.md"] {
                let candidate = dir.join(format!("{skill_name}.{ext}"));
                if candidate.is_file()
                    && let Ok(canon) = flm_config::security::canonicalize_clean(&candidate)
                    && canon.starts_with(&canon_dir)
                {
                    return Some((canon, source));
                }
            }
        }
        None
    }

    fn locate_skill_in_extra_or_global_dirs(
        &self,
        skill_name: &str,
    ) -> Option<(std::path::PathBuf, SkillSource)> {
        if !Self::is_valid_skill_lookup_name(skill_name) {
            return None;
        }
        for (extra_dir, source) in self
            .extra_skill_dirs
            .iter()
            .map(|d| (d.clone(), SkillSource::Plugin))
            .chain(
                default_global_skill_dirs()
                    .into_iter()
                    .map(|d| (d, SkillSource::GlobalUser)),
            )
        {
            let Ok(canon_dir) = flm_config::security::canonicalize_clean(&extra_dir) else {
                continue;
            };
            for sub in ["SKILL.md", "skill.tmpl.md", "skill.md"] {
                let candidate = extra_dir.join(skill_name).join(sub);
                if candidate.is_file()
                    && let Ok(canon) = flm_config::security::canonicalize_clean(&candidate)
                    && canon.starts_with(&canon_dir)
                {
                    return Some((canon, source));
                }
            }
        }
        None
    }

    /// Scans `.agents/skills/`, `.claude/skills/`, `.ferrislm/skills/`, and `.flm/skills/` under `workspace_root`
    /// at `t = 0` to populate `Zone 0c` with frontmatter metadata only (`L79.A.2`, `L138.E.1`).
    pub fn discover_workspace_skills(&mut self, workspace_root: &Path) -> Vec<LoadedSkillEntry> {
        let mut search_roots: Vec<(std::path::PathBuf, SkillSource)> = vec![
            (
                workspace_root.join(".agents/skills"),
                SkillSource::WorkspaceAgents,
            ),
            (
                workspace_root.join(".claude/skills"),
                SkillSource::WorkspaceClaude,
            ),
            (
                workspace_root.join(".ferrislm/skills"),
                SkillSource::WorkspaceFerrisLm,
            ),
            (
                workspace_root.join(".flm/skills"),
                SkillSource::WorkspaceFerrisLm,
            ),
        ];
        for extra in &self.extra_skill_dirs {
            search_roots.push((extra.clone(), SkillSource::Plugin));
        }
        let mut discovered: Vec<LoadedSkillEntry> = Self::builtin_skills();
        for (dir_path, source) in search_roots {
            let Ok(entries) = std::fs::read_dir(&dir_path) else {
                continue;
            };
            for entry_res in entries {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::debug!(error = %err, dir = %dir_path.display(), "Failed to read skill directory entry");
                        continue;
                    }
                };
                let path = entry.path();
                let (file_path, fallback_name) = if path.is_dir() {
                    let dir_name = path
                        .file_name()
                        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                    let found = ["SKILL.md", "skill.tmpl.md", "skill.md"]
                        .into_iter()
                        .map(|f| path.join(f))
                        .find(|p| p.is_file());
                    let Some(fp) = found else {
                        continue;
                    };
                    (fp, dir_name)
                } else if path.is_file() {
                    if !path
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
                    {
                        continue;
                    }
                    let raw_name = path
                        .file_stem()
                        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                    let skill_name = raw_name
                        .strip_suffix(".tmpl")
                        .unwrap_or(&raw_name)
                        .to_owned();
                    (path, skill_name)
                } else {
                    continue;
                };

                let Ok(content) = std::fs::read_to_string(&file_path) else {
                    continue;
                };
                let (metadata, _triggers, _body) =
                    Self::parse_frontmatter_and_body(&fallback_name, &content);
                let sha256_hex = compute_skill_sha256_hex(&content);
                let clean_desc = metadata.description_without_requires();
                let meta_summary_len = metadata.name.len() + clean_desc.len();
                let token_count =
                    u32::try_from(meta_summary_len.div_euclid(4)).map_or(u32::MAX, |v| v.max(1));
                let relative_path = file_path.strip_prefix(workspace_root).map_or_else(
                    |err| {
                        tracing::debug!(error = %err, path = %file_path.display(), "Skill file path is outside workspace_root");
                        file_path.to_string_lossy().into_owned()
                    },
                    |p| p.to_string_lossy().into_owned(),
                );
                let active_in_catalog = self.evaluate_metadata_eligibility(&metadata).is_eligible();
                discovered.retain(|existing| existing.metadata.name != metadata.name);
                discovered.push(LoadedSkillEntry {
                    metadata,
                    source,
                    relative_path,
                    token_count,
                    invocation_count: 0,
                    turns_present: 1,
                    active_in_catalog,
                    sha256_hex,
                });
            }
        }
        discovered.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        self.loaded_skills.clone_from(&discovered);
        discovered
    }

    /// Renders the `Zone 0c` progressive-disclosure catalog containing ONLY frontmatter metadata
    /// (`name`, `description`, `relative_path`) and instructs the agent how to load instructions on demand (`L79.A.2`, `L138.E.1`).
    ///
    /// Skills whose [`SkillRequirements`] are unmet (`SkillEligibility::Unmet(_)`) are omitted
    /// so they consume `0` tokens in Zone 0c.
    #[must_use]
    pub fn render_zone_0c_catalog(&self, skills: &[LoadedSkillEntry]) -> String {
        let eligible_skills: Vec<&LoadedSkillEntry> = skills
            .iter()
            .filter(|s| {
                self.evaluate_metadata_eligibility(&s.metadata)
                    .is_eligible()
            })
            .collect();
        if eligible_skills.is_empty() {
            return String::new();
        }
        let sanitize_catalog_field = |raw: &str| -> String {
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
        };
        let mut out = String::from(
            "<skills>\n\
             You can use specialized skills for complex or domain-specific tasks. Each skill has a name, path, and description.\n\n\
             If a skill is relevant to the user request, load its full instructions using `read_skill(name=\"<skill_name>\")` or load its full instructions using `file_read` at the skill's path before proceeding:\n",
        );
        for s in eligible_skills {
            let safe_name = sanitize_catalog_field(&s.metadata.name);
            let raw_path = if s.relative_path.is_empty() {
                format!("{safe_name}.md")
            } else {
                s.relative_path.clone()
            };
            let safe_path = sanitize_catalog_field(&raw_path);
            let safe_desc = sanitize_catalog_field(&s.metadata.description_without_requires());
            out.push_str("- **");
            out.push_str(&safe_name);
            out.push_str("** (`");
            out.push_str(&safe_path);
            out.push_str("`): ");
            out.push_str(&safe_desc);
            out.push('\n');
        }
        out.push_str("</skills>\n");
        out
    }

    /// Loads full instructions on demand (`SKILL.md` / `skill.tmpl.md`), verifying `ConsentRecord` SHA-256 (`L79.A.2`).
    ///
    /// # Errors
    /// Returns an error string if the skill file is not found or the SHA-256 hash mismatches `ConsentRecord`.
    pub fn load_instructions_on_demand(
        &self,
        workspace_root: &Path,
        skill_name: &str,
        consents: &HashMap<String, ConsentRecord>,
    ) -> Result<String, String> {
        if !Self::is_valid_skill_lookup_name(skill_name) {
            return Err(format!(
                "invalid skill name '{skill_name}': path separators, traversal, or control characters are prohibited"
            ));
        }
        let roots = [
            workspace_root.to_path_buf(),
            Path::new(&self.base_dir).to_path_buf(),
        ];
        for root in &roots {
            if let Some((candidate, _)) = Self::locate_skill_file(root, skill_name) {
                let content = std::fs::read_to_string(&candidate)
                    .map_err(|e| format!("Failed reading skill '{skill_name}': {e}"))?;
                if let Some(consent) = consents.get(skill_name) {
                    self.load_instructions(skill_name, &content, consent)?;
                }
                let (_meta, _triggers, body) =
                    Self::parse_frontmatter_and_body(skill_name, &content);
                return Ok(crate::hardening::neutralize_chatml_delimiters(&body));
            }
            match flm_config::security::canonicalize_clean(root) {
                Ok(canon_root) => {
                    for ext in ["md", "tmpl.md"] {
                        let direct = root.join(format!("{skill_name}.{ext}"));
                        if !direct.is_file() {
                            continue;
                        }
                        match flm_config::security::canonicalize_clean(&direct) {
                            Ok(canon) if canon.starts_with(&canon_root) => {
                                let content = std::fs::read_to_string(&canon).map_err(|e| {
                                    format!("Failed reading skill '{skill_name}': {e}")
                                })?;
                                if let Some(consent) = consents.get(skill_name) {
                                    self.load_instructions(skill_name, &content, consent)?;
                                }
                                let (_meta, _triggers, body) =
                                    Self::parse_frontmatter_and_body(skill_name, &content);
                                return Ok(crate::hardening::neutralize_chatml_delimiters(&body));
                            }
                            Ok(_) => {}
                            Err(err) => {
                                tracing::debug!(error = %err, path = %direct.display(), "Skipping non-canonical direct skill");
                            }
                        }
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, root = %root.display(), "Skipping non-canonical skill root");
                }
            }
        }
        if let Some(mcp_spec) = self.mcp_skills.get(skill_name) {
            return Ok(crate::hardening::neutralize_chatml_delimiters(
                &mcp_spec.instructions,
            ));
        }
        if let Some((candidate, _)) = self.locate_skill_in_extra_or_global_dirs(skill_name) {
            let content = std::fs::read_to_string(&candidate)
                .map_err(|e| format!("Failed reading skill '{skill_name}': {e}"))?;
            if let Some(consent) = consents.get(skill_name) {
                self.load_instructions(skill_name, &content, consent)?;
            }
            let (_meta, _triggers, body) = Self::parse_frontmatter_and_body(skill_name, &content);
            return Ok(crate::hardening::neutralize_chatml_delimiters(&body));
        }
        if let Some(builtin_raw) = Self::builtin_skill_content(skill_name) {
            if let Some(consent) = consents.get(skill_name) {
                self.load_instructions(skill_name, builtin_raw, consent)?;
            }
            let (_meta, _triggers, body) =
                Self::parse_frontmatter_and_body(skill_name, builtin_raw);
            return Ok(body);
        }
        if let Some(grp) = crate::skill_categories::tool_group_for_skill_name(skill_name) {
            let group_md = crate::skill_categories::try_render_builtin_group_skill_markdown(grp)
                .unwrap_or_else(|err| {
                    tracing::warn!(error = %err, group = grp.as_str(), "Failed rendering builtin group skill template");
                    format!("# Tool Group: {}\n\n{}", grp.as_str(), grp.description())
                });
            if let Some(consent) = consents.get(skill_name) {
                self.load_instructions(skill_name, &group_md, consent)?;
            }
            let (_meta, _triggers, body) = Self::parse_frontmatter_and_body(skill_name, &group_md);
            return Ok(body);
        }
        Err(format!(
            "Skill '{skill_name}' not found in built-in or workspace skill directories"
        ))
    }

    /// Loads full skill instructions and metadata by `skill_name` and increments `invocation_count` (`L105.A.1`).
    ///
    /// # Errors
    /// Returns an error string if the skill does not exist or consent verification fails.
    pub fn read_skill_instructions(
        &mut self,
        workspace_root: &Path,
        skill_name: &str,
        consents: &HashMap<String, ConsentRecord>,
    ) -> Result<(SkillMetadata, SkillSource, String, u32), String> {
        let body = self.load_instructions_on_demand(workspace_root, skill_name, consents)?;
        for entry in &mut self.loaded_skills {
            if entry.metadata.name == skill_name {
                entry.invocation_count = entry.invocation_count.saturating_add(1);
                return Ok((
                    entry.metadata.clone(),
                    entry.source,
                    body,
                    entry.invocation_count,
                ));
            }
        }
        if let Some(mcp_spec) = self.mcp_skills.get(skill_name) {
            let meta = SkillMetadata {
                name: mcp_spec.canonical_name(),
                description: mcp_spec.description.clone(),
                allowed_tools: mcp_spec.allowed_tools.clone(),
            };
            return Ok((meta, SkillSource::McpServer, body, 1));
        }
        if let Some(builtin_raw) = Self::builtin_skill_content(skill_name) {
            let (meta, _triggers, _) = Self::parse_frontmatter_and_body(skill_name, builtin_raw);
            return Ok((meta, SkillSource::BuiltIn, body, 1));
        }
        if let Some(grp) = crate::skill_categories::tool_group_for_skill_name(skill_name) {
            let group_md = crate::skill_categories::try_render_builtin_group_skill_markdown(grp)
                .unwrap_or_else(|err| {
                    tracing::warn!(error = %err, group = grp.as_str(), "Failed rendering builtin group skill template");
                    format!("# Tool Group: {}\n\n{}", grp.as_str(), grp.description())
                });
            let (meta, _triggers, _) = Self::parse_frontmatter_and_body(skill_name, &group_md);
            return Ok((meta, SkillSource::BuiltIn, body, 1));
        }
        let meta = self
            .load_metadata(skill_name)
            .unwrap_or_else(|| SkillMetadata {
                name: skill_name.to_owned(),
                description: format!("Skill {skill_name}"),
                allowed_tools: Vec::new(),
            });
        Ok((meta, SkillSource::WorkspaceFerrisLm, body, 1))
    }

    /// Loads full skill instructions, applies `$ARGUMENTS`/`$1..$9`/`${CLAUDE_SKILL_DIR}`/`` !`cmd` ``
    /// preprocessing, and returns the parsed [`SkillFrontmatter`] alongside the rendered body.
    ///
    /// # Errors
    /// Returns an error if the skill is missing, consent fails, or preprocessing fails.
    pub fn read_skill_instructions_with_args(
        &mut self,
        workspace_root: &Path,
        skill_name: &str,
        raw_args: &str,
        consents: &HashMap<String, ConsentRecord>,
        preprocess_policy: SkillPreprocessPolicy,
    ) -> Result<(SkillFrontmatter, SkillSource, PreprocessedSkillBody, u32), String> {
        let (meta, source, raw_body, invocation_count) =
            self.read_skill_instructions(workspace_root, skill_name, consents)?;
        let located_file = Self::locate_skill_file(workspace_root, skill_name)
            .or_else(|| self.locate_skill_in_extra_or_global_dirs(skill_name));
        let located_dir = located_file
            .as_ref()
            .and_then(|(p, _)| p.parent().map(Path::to_path_buf));
        let full_raw = located_file
            .and_then(|(p, _)| match std::fs::read_to_string(&p) {
                Ok(c) => Some(c),
                Err(err) => {
                    tracing::debug!(error = %err, path = %p.display(), "Unable to re-read skill frontmatter");
                    None
                }
            })
            .or_else(|| Self::builtin_skill_content(skill_name).map(str::to_owned));
        let fm = full_raw.as_deref().map_or_else(
            || SkillFrontmatter {
                name: meta.name.clone(),
                description: meta.description.clone(),
                allowed_tools: meta.allowed_tools.clone(),
                body: raw_body.clone(),
                ..SkillFrontmatter::default()
            },
            |raw| parse_skill_frontmatter(skill_name, raw),
        );
        let rendered = preprocess_skill_body(
            &raw_body,
            raw_args,
            located_dir.as_deref(),
            workspace_root,
            preprocess_policy,
        )?;
        Ok((fm, source, rendered, invocation_count))
    }

    /// Discovers workspace, global (`~/.flm/skills`, `~/.claude/skills`), plugin, and nested monorepo skills.
    pub fn discover_all_skills_with_paths(
        &mut self,
        workspace_root: &Path,
        touched_rel_paths: &[&str],
        include_global_user_dirs: bool,
    ) -> Vec<LoadedSkillEntry> {
        let mut discovered = self.discover_workspace_skills(workspace_root);
        let mut extra_sources: Vec<(std::path::PathBuf, SkillSource)> = Vec::new();
        if include_global_user_dirs {
            for dir in default_global_skill_dirs() {
                extra_sources.push((dir, SkillSource::GlobalUser));
            }
        }
        for dir in &self.extra_skill_dirs {
            extra_sources.push((dir.clone(), SkillSource::Plugin));
        }
        for dir in collect_nested_skill_dirs(workspace_root, touched_rel_paths) {
            extra_sources.push((dir, SkillSource::NestedWorkspace));
        }
        for (dir_path, source) in extra_sources {
            let Ok(entries) = std::fs::read_dir(&dir_path) else {
                continue;
            };
            for entry_res in entries {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::debug!(error = %err, dir = %dir_path.display(), "Failed reading extra skill dir");
                        continue;
                    }
                };
                let path = entry.path();
                let (file_path, fallback_name) = if path.is_dir() {
                    let dir_name = path
                        .file_name()
                        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                    let Some(fp) = ["SKILL.md", "skill.tmpl.md", "skill.md"]
                        .into_iter()
                        .map(|f| path.join(f))
                        .find(|p| p.is_file())
                    else {
                        continue;
                    };
                    (fp, dir_name)
                } else {
                    continue;
                };
                let content = match std::fs::read_to_string(&file_path) {
                    Ok(c) => c,
                    Err(err) => {
                        tracing::debug!(error = %err, path = %file_path.display(), "Failed reading skill file");
                        continue;
                    }
                };
                let parsed = parse_skill_frontmatter(&fallback_name, &content);
                let metadata = parsed.to_skill_metadata();
                let sha256_hex = compute_skill_sha256_hex(&content);
                let clean_desc = metadata.description_without_requires();
                let token_count =
                    u32::try_from((metadata.name.len() + clean_desc.len()).div_euclid(4))
                        .map_or(u32::MAX, |v| v.max(1));
                let active_in_catalog = !parsed.options.disable_model_invocation
                    && self.evaluate_metadata_eligibility(&metadata).is_eligible()
                    && (parsed.options.paths.is_empty()
                        || parsed.options.matches_touched_paths(touched_rel_paths));
                discovered.retain(|existing| existing.metadata.name != metadata.name);
                discovered.push(LoadedSkillEntry {
                    metadata,
                    source,
                    relative_path: file_path.to_string_lossy().into_owned(),
                    token_count,
                    invocation_count: 0,
                    turns_present: 1,
                    active_in_catalog,
                    sha256_hex,
                });
            }
        }
        for spec in self.mcp_skills.values() {
            let canonical = spec.canonical_name();
            let sha256_hex = compute_skill_sha256_hex(&spec.instructions);
            let meta = SkillMetadata {
                name: canonical.clone(),
                description: spec.description.clone(),
                allowed_tools: spec.allowed_tools.clone(),
            };
            let token_count =
                u32::try_from((meta.name.len() + meta.description.len()).div_euclid(4))
                    .map_or(u32::MAX, |v| v.max(1));
            discovered.retain(|existing| existing.metadata.name != canonical);
            discovered.push(LoadedSkillEntry {
                metadata: meta,
                source: SkillSource::McpServer,
                relative_path: format!("mcp://{canonical}/SKILL.md"),
                token_count,
                invocation_count: 0,
                turns_present: 1,
                active_in_catalog: true,
                sha256_hex,
            });
        }
        discovered.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        self.loaded_skills.clone_from(&discovered);
        discovered
    }

    /// Matches `user_prompt` against discovered skill names and frontmatter `triggers`, lazy-loading the full instruction body (`L79.A.2`).
    ///
    /// # Errors
    /// Returns an error string if loading or `ConsentRecord` verification fails.
    pub fn match_and_load_triggered_skill(
        &mut self,
        workspace_root: &Path,
        user_prompt: &str,
        consents: &HashMap<String, ConsentRecord>,
    ) -> Result<Option<(SkillMetadata, String)>, String> {
        let lower_prompt = user_prompt.to_ascii_lowercase();
        let matched_name = self
            .loaded_skills
            .iter()
            .find(|entry| {
                let name_lower = entry.metadata.name.to_ascii_lowercase();
                if lower_prompt.contains(&format!("${name_lower}"))
                    || lower_prompt.contains(&format!("/skill {name_lower}"))
                    || lower_prompt.contains(&name_lower)
                {
                    return true;
                }
                entry
                    .metadata
                    .triggers()
                    .iter()
                    .any(|t| lower_prompt.contains(&t.to_ascii_lowercase()))
            })
            .map(|e| e.metadata.name.clone());

        let Some(skill_name) = matched_name else {
            return Ok(None);
        };
        let body = self.load_instructions_on_demand(workspace_root, &skill_name, consents)?;
        let mut meta_out = None;
        for entry in &mut self.loaded_skills {
            if entry.metadata.name == skill_name {
                entry.invocation_count = entry.invocation_count.saturating_add(1);
                meta_out = Some(entry.metadata.clone());
                break;
            }
        }
        Ok(meta_out.map(|m| (m, body)))
    }

    /// Enforces [`MAX_SKILL_CATALOG_CONTEXT_RATIO`] (`2%` of `max_context_length`) on Zone 0c
    /// skill catalog injection, ranking skills by `invocation_count` descending then `token_count` ascending (`L78.F.1`, `L138.E.1`).
    #[must_use]
    pub fn plan_zone_0c_skill_catalog(
        &self,
        skills: &[LoadedSkillEntry],
        max_context_length: u32,
    ) -> SkillCatalogInjectionResult {
        let budget_cap_tokens = max_context_length.div_euclid(50);

        let mut ranked = skills.to_vec();
        ranked.sort_by(|a, b| {
            let a_is_workspace = a.source != SkillSource::BuiltIn;
            let b_is_workspace = b.source != SkillSource::BuiltIn;
            let a_is_tool_group =
                crate::skill_categories::tool_group_for_skill_name(&a.metadata.name).is_some();
            let b_is_tool_group =
                crate::skill_categories::tool_group_for_skill_name(&b.metadata.name).is_some();
            b.invocation_count
                .cmp(&a.invocation_count)
                .then_with(|| b_is_workspace.cmp(&a_is_workspace))
                .then_with(|| b_is_tool_group.cmp(&a_is_tool_group))
                .then_with(|| a.token_count.cmp(&b.token_count))
                .then_with(|| a.metadata.name.cmp(&b.metadata.name))
        });

        let mut injected_skills = Vec::new();
        let mut omitted_skills = Vec::new();
        let mut total_injected_tokens: u32 = 0;

        for mut entry in ranked {
            if !self
                .evaluate_metadata_eligibility(&entry.metadata)
                .is_eligible()
            {
                entry.active_in_catalog = false;
                omitted_skills.push(entry);
                continue;
            }
            if total_injected_tokens.saturating_add(entry.token_count) <= budget_cap_tokens {
                entry.active_in_catalog = true;
                total_injected_tokens = total_injected_tokens.saturating_add(entry.token_count);
                injected_skills.push(entry);
            } else {
                entry.active_in_catalog = false;
                omitted_skills.push(entry);
            }
        }

        SkillCatalogInjectionResult {
            injected_skills,
            omitted_skills,
            total_injected_tokens,
            budget_cap_tokens,
        }
    }

    /// Formats the `/skills` command output sorted descending by token footprint (`L78.F.1`).
    #[must_use]
    pub fn format_skills_table(&self, skills: &[LoadedSkillEntry]) -> String {
        use std::fmt::Write as _;
        const COL_SKILL_NAME_WIDTH: usize = 24;
        const COL_SKILL_TOKENS_WIDTH: usize = 6;
        const COL_SKILL_SOURCE_WIDTH: usize = 20;
        const COL_SKILL_ACTIVE_WIDTH: usize = 6;
        const SKILLS_TABLE_DIVIDER_WIDTH: usize = 79;

        let mut sorted = skills.to_vec();
        sorted.sort_by(|a, b| {
            b.token_count
                .cmp(&a.token_count)
                .then_with(|| a.metadata.name.cmp(&b.metadata.name))
        });

        let mut out = String::new();
        let _hdr = writeln!(
            out,
            "{:<COL_SKILL_NAME_WIDTH$} | {:>COL_SKILL_TOKENS_WIDTH$} | {:<COL_SKILL_SOURCE_WIDTH$} | {:<COL_SKILL_ACTIVE_WIDTH$} | Invocations",
            "Skill", "Tokens", "Source", "Active"
        );
        let _div = writeln!(out, "{}", "-".repeat(SKILLS_TABLE_DIVIDER_WIDTH));
        for s in &sorted {
            let active_str = if s.active_in_catalog { "yes" } else { "no" };
            let source_str = s.source.to_string();
            let _row = writeln!(
                out,
                "{:<COL_SKILL_NAME_WIDTH$} | {:>COL_SKILL_TOKENS_WIDTH$} | {:<COL_SKILL_SOURCE_WIDTH$} | {:<COL_SKILL_ACTIVE_WIDTH$} | {}",
                s.metadata.name, s.token_count, source_str, active_str, s.invocation_count
            );
        }
        out
    }

    /// Runs `/skill-doctor` auditing `token_count * turns_present` against `invocation_count`,
    /// flagging zero-invocation high-token skills, and reporting unmet `requires` (`L78.F.1`, `L138.E.1`).
    #[must_use]
    pub fn run_skill_doctor(&self, skills: &[LoadedSkillEntry]) -> Vec<SkillDoctorDiagnostic> {
        let mut diagnostics: Vec<SkillDoctorDiagnostic> = skills
            .iter()
            .map(|s| {
                let eligibility = self.evaluate_metadata_eligibility(&s.metadata);
                let cumulative_token_cost = if eligibility.is_eligible() {
                    u64::from(s.token_count).saturating_mul(u64::from(s.turns_present))
                } else {
                    0
                };
                let flagged = eligibility.is_eligible()
                    && s.invocation_count == 0
                    && s.token_count >= HIGH_TOKEN_SKILL_THRESHOLD;
                let recommendation = match eligibility {
                    SkillEligibility::Unmet(reasons) => {
                        let joined: Vec<String> = reasons.iter().map(ToString::to_string).collect();
                        format!(
                            "Skill '{}' is gated (0 tokens in Zone 0c): {}.",
                            s.metadata.name,
                            joined.join(", ")
                        )
                    }
                    SkillEligibility::Eligible if flagged => format!(
                        "Skill '{}' consumed {} cumulative tokens ({} tokens × {} turns) with 0 invocations; disable or move to on-demand disclosure.",
                        s.metadata.name, cumulative_token_cost, s.token_count, s.turns_present
                    ),
                    SkillEligibility::Eligible => format!(
                        "Skill '{}' is within normal efficiency bounds ({} invocations).",
                        s.metadata.name, s.invocation_count
                    ),
                };
                SkillDoctorDiagnostic {
                    skill_name: s.metadata.name.clone(),
                    source: s.source,
                    token_count: if s.active_in_catalog { s.token_count } else { 0 },
                    turns_present: s.turns_present,
                    cumulative_token_cost,
                    invocation_count: s.invocation_count,
                    flagged_zero_invocation_high_token: flagged,
                    recommendation,
                }
            })
            .collect();

        diagnostics.sort_by(|a, b| {
            b.flagged_zero_invocation_high_token
                .cmp(&a.flagged_zero_invocation_high_token)
                .then_with(|| b.cumulative_token_cost.cmp(&a.cumulative_token_cost))
        });
        diagnostics
    }

    /// Reloads skills in-place from `self.base_dir` (`/reload-skills`) and re-verifies SHA-256
    /// [`ConsentRecord`] digests for all skills on disk (`L78.F.1`).
    ///
    /// # Errors
    /// Returns an error string if directory scanning fails or any skill's SHA-256 digest mismatches its [`ConsentRecord`].
    pub fn reload_skills_from_disk(
        &mut self,
        consents: &HashMap<String, ConsentRecord>,
    ) -> Result<Vec<LoadedSkillEntry>, String> {
        let root = Path::new(&self.base_dir);
        if !root.exists() {
            self.loaded_skills.clear();
            return Ok(Vec::new());
        }

        let entries =
            std::fs::read_dir(root).map_err(|err| format!("failed reading skill dir: {err}"))?;
        let mut reloaded = Vec::new();

        for entry_res in entries {
            let entry = entry_res.map_err(|err| format!("failed dir entry: {err}"))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let skill_name = path
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let skill_name = skill_name
                .strip_suffix(".tmpl")
                .unwrap_or(&skill_name)
                .to_owned();
            let content = std::fs::read_to_string(&path)
                .map_err(|err| format!("failed reading skill file '{}': {err}", path.display()))?;
            let sha256_hex = compute_skill_sha256_hex(&content);

            if let Some(consent) = consents.get(&skill_name) {
                self.load_instructions(&skill_name, &content, consent)?;
            }

            let token_count =
                u32::try_from(content.len().div_euclid(4)).map_or(u32::MAX, |v| v.max(1));
            let relative_path = path
                .file_name()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            reloaded.push(LoadedSkillEntry {
                metadata: SkillMetadata {
                    name: skill_name,
                    description: content.lines().next().unwrap_or("").trim().to_owned(),
                    allowed_tools: Vec::new(),
                },
                source: SkillSource::WorkspaceAgents,
                relative_path,
                token_count,
                invocation_count: 0,
                turns_present: 1,
                active_in_catalog: true,
                sha256_hex,
            });
        }

        reloaded.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
        self.loaded_skills.clone_from(&reloaded);
        Ok(reloaded)
    }
}
