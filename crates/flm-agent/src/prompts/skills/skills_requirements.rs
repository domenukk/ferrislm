//! Declarative `SKILL.md` `requires` environment gating evaluation
//! and pure-Rust Git/VCS skill installation (`install_skill_from_git_or_path`, `L138.E.1`).

use std::{
    collections::HashMap,
    ffi::OsStr,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::{
    host_capabilities::{HostCapabilities, TargetFamily},
    ios_appstore_policy::{IOS_EXECUTABLE_EXTENSIONS, log_ios_appstore_syslog_and_ignore},
    skills::{
        ConsentRecord, LoadedSkillEntry, SkillEligibility, SkillEligibilityAudit, SkillFrontmatter,
        SkillLoader, SkillMetadata, SkillRequirements, UnmetSkillRequirement,
        compute_skill_sha256_hex,
    },
};

/// Inline description tag prefix storing [`SkillRequirements`] on [`SkillMetadata`] (`L138.E.1`).
pub const REQUIRES_TAG_PREFIX: &str = "[requires:";
/// Default workspace-local skills directory relative to `workspace_root` (`L138.E.1`).
pub const DEFAULT_WORKSPACE_SKILLS_REL_DIR: &str = ".flm/skills";
/// Default global user skills directory relative to the user home directory (`L138.E.1`).
pub const DEFAULT_GLOBAL_SKILLS_REL_DIR: &str = ".config/flm/skills";
/// Per-skill SHA-256 [`ConsentRecord`] filename written inside `.flm/skills/<name>/` (`L138.E.1`).
pub const SKILL_CONSENT_FILE_NAME: &str = ".consent.json";
/// Aggregate SHA-256 [`ConsentRecord`] map filename written inside `.flm/skills/` (`L138.E.1`).
pub const SKILLS_CONSENTS_MAP_FILE_NAME: &str = "consents.json";

#[cfg(unix)]
const UNIX_EXECUTABLE_MODE_MASK: u32 = 0o111;

impl HostCapabilities {
    /// Returns `true` when the host platform permits child process or dynamic script execution
    /// under Apple App Store Review Guideline 2.5.2 (`L138.E.1`).
    #[must_use]
    pub const fn allows_jit_or_child_exec(&self) -> bool {
        (self.has_native_subprocess || matches!(self.target_family, TargetFamily::Android))
            && !crate::ios_appstore_policy::is_ios_appstore_restricted(self.target_family)
    }
}

pub use crate::skills::parse_skill_frontmatter;

fn normalize_os_name(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "darwin" | "osx" | "mac" => "macos".to_owned(),
        "win" | "win32" | "win64" => "windows".to_owned(),
        other => other.to_owned(),
    }
}

/// Resolves the effective OS identifier for `host_caps`, falling back to `std::env::consts::OS` on desktop.
#[must_use]
pub fn effective_os_for_host(host_caps: &HostCapabilities, os_override: Option<&str>) -> String {
    if let Some(ov) = os_override.filter(|s| !s.trim().is_empty()) {
        return normalize_os_name(ov);
    }
    match host_caps.target_family {
        TargetFamily::Ios => "ios".to_owned(),
        TargetFamily::Android => "android".to_owned(),
        TargetFamily::WebWasm => "wasm".to_owned(),
        TargetFamily::NativeDesktop => normalize_os_name(std::env::consts::OS),
    }
}

/// Checks whether `bin_name` exists as an executable file in `path_var` (or `std::env::var_os("PATH")`).
#[must_use]
pub fn is_executable_in_path(bin_name: &str, path_var: Option<&OsStr>) -> bool {
    let trimmed = bin_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let direct = Path::new(trimmed);
    if direct.components().count() > 1 {
        return is_executable_file(direct);
    }
    let owned_env_path = std::env::var_os("PATH");
    let Some(paths_os) = path_var.or(owned_env_path.as_deref()) else {
        return false;
    };
    for dir in std::env::split_paths(paths_os) {
        if is_executable_file(&dir.join(trimmed)) {
            return true;
        }
        #[cfg(windows)]
        for ext in ["exe", "cmd", "bat"] {
            if is_executable_file(&dir.join(format!("{trimmed}.{ext}"))) {
                return true;
            }
        }
    }
    false
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        meta.is_file() && (meta.permissions().mode() & UNIX_EXECUTABLE_MODE_MASK != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Evaluates [`SkillRequirements`] against `PATH`, environment variables, target OS, and [`HostCapabilities`] (`L138.E.1`).
#[must_use]
pub fn evaluate_skill_requirements_with_env<F>(
    requires: &SkillRequirements,
    allowed_tools: &[String],
    current_os: &str,
    host_caps: &HostCapabilities,
    path_var: Option<&OsStr>,
    env_lookup: F,
) -> SkillEligibility
where
    F: Fn(&str) -> Option<String>,
{
    let mut unmet = Vec::new();
    let norm_current_os = normalize_os_name(current_os);

    if !requires.os.is_empty()
        && !requires
            .os
            .iter()
            .any(|allowed| normalize_os_name(allowed) == norm_current_os)
    {
        unmet.push(UnmetSkillRequirement::UnsupportedOs {
            current: norm_current_os,
            allowed: requires.os.clone(),
        });
    }

    if !host_caps.allows_jit_or_child_exec()
        && (!requires.bins.is_empty()
            || allowed_tools.iter().any(|t| {
                t.eq_ignore_ascii_case("shell") || t.eq_ignore_ascii_case("terminal_exec")
            }))
    {
        unmet.push(UnmetSkillRequirement::IosGuidelineBlocked(
            "Apple App Store Guideline 2.5.2 prohibits child process execution".to_owned(),
        ));
    }

    for bin in &requires.bins {
        if !is_executable_in_path(bin, path_var) {
            unmet.push(UnmetSkillRequirement::MissingBin(bin.clone()));
        }
    }

    for env_key in &requires.env {
        if env_lookup(env_key).is_none_or(|val| val.trim().is_empty()) {
            unmet.push(UnmetSkillRequirement::MissingEnv(env_key.clone()));
        }
    }

    if unmet.is_empty() {
        SkillEligibility::Eligible
    } else {
        SkillEligibility::Unmet(unmet)
    }
}

/// Evaluates [`SkillMetadata`] eligibility against the current host environment (`L138.E.1`).
#[must_use]
pub fn evaluate_skill_eligibility(
    metadata: &SkillMetadata,
    host_caps: &HostCapabilities,
) -> SkillEligibility {
    let requires = metadata.requires();
    let current_os = effective_os_for_host(host_caps, None);
    evaluate_skill_requirements_with_env(
        &requires,
        &metadata.allowed_tools,
        &current_os,
        host_caps,
        None,
        |key| std::env::vars().find(|(k, _)| k == key).map(|(_, v)| v),
    )
}

/// Options for [`install_skill_from_git_or_path`] (`flm skills install`, `L138.E.1`).
#[derive(Debug, Clone)]
pub struct SkillInstallOptions {
    /// Target workspace root directory (used when `global == false`).
    pub workspace_root: PathBuf,
    /// Optional global user skills directory override (used when `global == true`).
    pub global_skills_dir: Option<PathBuf>,
    /// Optional `--path <subpath>` within the cloned repository containing `SKILL.md`.
    pub subpath: Option<String>,
    /// Optional `--branch <branch>` to check out when cloning.
    pub branch: Option<String>,
    /// Whether `--global` (`~/.config/flm/skills/<name>`) was requested.
    pub global: bool,
    /// Whether the user approved generating a SHA-256 [`ConsentRecord`] (`--yes`).
    pub approve_consent: bool,
    /// Host capabilities used to enforce Apple App Store Review Guideline 2.5.2.
    pub host_capabilities: HostCapabilities,
}

impl SkillInstallOptions {
    /// Creates default workspace-local [`SkillInstallOptions`] for `workspace_root`.
    #[must_use]
    pub fn for_workspace(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            global_skills_dir: None,
            subpath: None,
            branch: None,
            global: false,
            approve_consent: true,
            host_capabilities: HostCapabilities::for_current_platform(),
        }
    }
}

/// Receipt returned by [`install_skill_from_git_or_path`] (`L138.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillInstallReceipt {
    /// Canonical installed skill name.
    pub skill_name: String,
    /// Destination directory where the skill bundle was written.
    pub installed_dir: PathBuf,
    /// Full path to the installed `SKILL.md` file.
    pub skill_md_path: PathBuf,
    /// Parsed [`SkillMetadata`].
    pub metadata: SkillMetadata,
    /// Parsed [`SkillRequirements`].
    pub requires: SkillRequirements,
    /// Evaluated [`SkillEligibility`] on the current host.
    pub eligibility: SkillEligibility,
    /// Relative paths of any bundled executable scripts (`.py`, `.sh`, ...).
    pub bundled_scripts: Vec<String>,
    /// Quarantined/sanitized instructions output from `sanitize_project_instructions`.
    pub sanitized_instructions: String,
    /// `true` if `SKILL.md` contained injection delimiters or zero-width chars that were neutralized.
    pub had_injection_payloads: bool,
    /// Lowercase SHA-256 hex digest of the installed `SKILL.md`.
    pub sha256_hex: String,
    /// Recorded [`ConsentRecord`] when `approve_consent` is enabled.
    pub consent_record: Option<ConsentRecord>,
    /// `flm-vcs` clone summary.
    pub vcs_summary: flm_vcs::ClonedWorkspaceSummary,
}

/// Errors returned by [`install_skill_from_git_or_path`] and [`remove_installed_skill`] (`L138.E.1`).
#[derive(Debug, thiserror::Error)]
pub enum SkillInstallError {
    /// VCS clone or extraction failed.
    #[error("VCS skill clone failed for '{source_url}': {detail}")]
    VcsClone {
        /// Repository URL or path.
        source_url: String,
        /// Underlying error description.
        detail: String,
    },
    /// Invalid or escaping `--path` argument.
    #[error("invalid skill subpath '{subpath}': {reason}")]
    InvalidSubpath {
        /// Requested subpath.
        subpath: String,
        /// Rejection reason.
        reason: String,
    },
    /// Target repository/subpath does not contain `SKILL.md`.
    #[error("no SKILL.md found in '{source_url}' (subpath: '{subpath}')")]
    MissingSkillMarkdown {
        /// Repository URL or path.
        source_url: String,
        /// Subpath searched.
        subpath: String,
    },
    /// Blocked by Apple App Store Review Guideline 2.5.2 (`!allows_jit_or_child_exec`).
    #[error(
        "iOS App Store Guideline 2.5.2 blocked skill '{skill_name}': bundled executable script(s) {scripts:?} are prohibited when allows_jit_or_child_exec is false"
    )]
    IosGuideline252Blocked {
        /// Blocked skill name.
        skill_name: String,
        /// Bundled executable script paths.
        scripts: Vec<String>,
    },
    /// Filesystem I/O failure.
    #[error("skill filesystem I/O error at '{}': {source}", path.display())]
    Io {
        /// Target filesystem path.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
}

fn sanitize_skill_slug(raw: &str) -> String {
    let slug: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "installed-skill".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn validate_clean_subpath(raw: &str) -> Result<String, SkillInstallError> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let mut parts = Vec::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => parts.push(seg.to_string_lossy().into_owned()),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SkillInstallError::InvalidSubpath {
                    subpath: raw.to_owned(),
                    reason: "path traversal outside repository root is prohibited".to_owned(),
                });
            }
        }
    }
    Ok(parts.join("/"))
}

fn populate_vfs_from_host_dir(
    host_dir: &Path,
    vfs_prefix: &str,
    vfs: &Arc<dyn flm_box::BoxVfs>,
) -> Result<usize, SkillInstallError> {
    let mut count = 0usize;
    let mut stack = vec![host_dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = std::fs::read_dir(&cur).map_err(|source| SkillInstallError::Io {
            path: cur.clone(),
            source,
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|source| SkillInstallError::Io {
                path: cur.clone(),
                source,
            })?;
            let path = entry.path();
            let name_str = entry.file_name();
            if name_str == ".git" || name_str == ".jj" {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(host_dir)
                    .map_err(|e| SkillInstallError::VcsClone {
                        source_url: host_dir.display().to_string(),
                        detail: e.to_string(),
                    })?;
                let rel_slash = rel.to_string_lossy().replace('\\', "/");
                let vfs_path = format!("{}/{rel_slash}", vfs_prefix.trim_end_matches('/'));
                let bytes = std::fs::read(&path).map_err(|source| SkillInstallError::Io {
                    path: path.clone(),
                    source,
                })?;
                if let Some((parent, _)) = vfs_path.rsplit_once('/') {
                    vfs.create_dir_all(parent)
                        .map_err(|e| SkillInstallError::VcsClone {
                            source_url: host_dir.display().to_string(),
                            detail: e.to_string(),
                        })?;
                }
                vfs.write_file(&vfs_path, &bytes)
                    .map_err(|e| SkillInstallError::VcsClone {
                        source_url: host_dir.display().to_string(),
                        detail: e.to_string(),
                    })?;
                count += 1;
            }
        }
    }
    Ok(count)
}

fn normalize_git_source_for_vfs(
    source: &str,
    vfs: &Arc<dyn flm_box::BoxVfs>,
) -> Result<String, SkillInstallError> {
    let trimmed = source.trim();
    let local_path = Path::new(trimmed.strip_prefix("file://").unwrap_or(trimmed));
    if local_path.exists() {
        let stage_src = "/vcs_skill_stage/local_source";
        if populate_vfs_from_host_dir(local_path, stage_src, vfs)? > 0 {
            return Ok(stage_src.to_owned());
        }
    }
    if !trimmed.contains("://")
        && !trimmed.starts_with("git@")
        && !trimmed.starts_with('/')
        && !trimmed.starts_with('.')
        && trimmed.split('/').count() == 2
    {
        return Ok(format!("https://github.com/{trimmed}.git"));
    }
    Ok(trimmed.to_owned())
}

/// Resolves the target skills root directory (`.flm/skills` or `~/.config/flm/skills`).
#[must_use]
pub fn resolve_skills_root_dir(
    workspace_root: &Path,
    global: bool,
    global_override: Option<&Path>,
) -> PathBuf {
    const HOME_ENV_KEYS: [&str; 2] = ["HOME", "USERPROFILE"];
    if global {
        if let Some(ov) = global_override {
            return ov.to_path_buf();
        }
        for key in HOME_ENV_KEYS {
            match std::env::var(key) {
                Ok(home) if !home.trim().is_empty() => {
                    return PathBuf::from(home).join(DEFAULT_GLOBAL_SKILLS_REL_DIR);
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(error = %err, env_key = key, "home environment variable not set for global skills dir");
                }
            }
        }
    }
    workspace_root.join(DEFAULT_WORKSPACE_SKILLS_REL_DIR)
}

fn persist_skill_install_consent(
    skills_root: &Path,
    installed_dir: &Path,
    skill_name: &str,
    sha256_hex: &str,
) -> Result<ConsentRecord, SkillInstallError> {
    let timestamp = flm_common::Clock::now_epoch_ms().div_euclid(1000);
    let record = ConsentRecord {
        hash: sha256_hex.to_owned(),
        timestamp,
    };
    let per_skill_consent = installed_dir.join(SKILL_CONSENT_FILE_NAME);
    match serde_json::to_vec_pretty(&record) {
        Ok(json_bytes) => {
            std::fs::write(&per_skill_consent, json_bytes).map_err(|source| {
                SkillInstallError::Io {
                    path: per_skill_consent,
                    source,
                }
            })?;
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing skill consent record");
        }
    }
    let consents_map_path = skills_root.join(SKILLS_CONSENTS_MAP_FILE_NAME);
    let mut consents_map: HashMap<String, ConsentRecord> = match std::fs::read(&consents_map_path) {
        Ok(raw) => match serde_json::from_slice(&raw) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(
                    path = %consents_map_path.display(),
                    error = %err,
                    "Failed parsing existing consents map; initializing new map"
                );
                HashMap::new()
            }
        },
        Err(err) => {
            tracing::debug!(
                path = %consents_map_path.display(),
                error = %err,
                "No existing skills consents map read; initializing new map"
            );
            HashMap::new()
        }
    };
    consents_map.insert(skill_name.to_owned(), record.clone());
    match serde_json::to_vec_pretty(&consents_map) {
        Ok(map_bytes) => {
            std::fs::write(&consents_map_path, map_bytes).map_err(|source| {
                SkillInstallError::Io {
                    path: consents_map_path,
                    source,
                }
            })?;
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing skills consents map");
        }
    }
    Ok(record)
}

/// Installs a skill from a Git repository URL, GitHub shorthand (`owner/repo`), or local repository (`L138.E.1`).
///
/// Clones into `.flm/skills/<name>` (or `~/.config/flm/skills/<name>` when `--global` is set) using `flm-vcs`.
///
/// # Errors
/// Returns [`SkillInstallError`] if cloning fails, `SKILL.md` is missing, iOS Guideline 2.5.2 blocks
/// bundled executable scripts, or writing to disk fails.
pub fn install_skill_from_git_or_path(
    source: &str,
    options: &SkillInstallOptions,
) -> Result<SkillInstallReceipt, SkillInstallError> {
    let clean_subpath = match options.subpath.as_deref() {
        Some(sub) => validate_clean_subpath(sub)?,
        None => String::new(),
    };
    let vfs: Arc<dyn flm_box::BoxVfs> = Arc::new(flm_box::InMemoryBoxVfs::new("/vcs_skill_stage"));
    let vfs_source = normalize_git_source_for_vfs(source, &vfs)?;
    let clone_dest = "/vcs_skill_stage/cloned";
    let mut vcs_summary = flm_vcs::clone_repository_into_vfs(
        &vfs_source,
        clone_dest,
        options.branch.as_deref(),
        Arc::clone(&vfs),
    )
    .map_err(|err| SkillInstallError::VcsClone {
        source_url: source.to_owned(),
        detail: err.to_string(),
    })?;
    source.clone_into(&mut vcs_summary.source_url);

    let skill_vfs_root = if clean_subpath.is_empty() {
        clone_dest.to_owned()
    } else {
        format!("{clone_dest}/{clean_subpath}")
    };
    let root_prefix = format!("{}/", skill_vfs_root.trim_end_matches('/'));
    let all_cloned_files = vfs
        .snapshot_files()
        .map_err(|err| SkillInstallError::VcsClone {
            source_url: source.to_owned(),
            detail: err.to_string(),
        })?;

    let mut extracted_files: Vec<(String, Vec<u8>)> = all_cloned_files
        .into_iter()
        .filter_map(|(full_vfs_path, bytes)| {
            let rel = full_vfs_path.strip_prefix(&root_prefix)?;
            (!rel.starts_with(".jj/") && !rel.starts_with(".git/")).then(|| (rel.to_owned(), bytes))
        })
        .collect();

    let skill_md_idx = extracted_files
        .iter()
        .position(|(rel, _)| matches!(rel.as_str(), "SKILL.md" | "skill.tmpl.md" | "skill.md"))
        .ok_or_else(|| SkillInstallError::MissingSkillMarkdown {
            source_url: source.to_owned(),
            subpath: clean_subpath.clone(),
        })?;

    let mut bundled_scripts: Vec<String> = extracted_files
        .iter()
        .filter_map(|(rel, _)| {
            let ext = Path::new(rel).extension()?.to_str()?.to_ascii_lowercase();
            IOS_EXECUTABLE_EXTENSIONS
                .contains(&ext.as_str())
                .then(|| rel.clone())
        })
        .collect();
    bundled_scripts.sort();

    let skill_md_entry = extracted_files.get_mut(skill_md_idx).ok_or_else(|| {
        SkillInstallError::MissingSkillMarkdown {
            source_url: source.to_owned(),
            subpath: clean_subpath.clone(),
        }
    })?;
    let skill_md_rel = skill_md_entry.0.clone();
    let raw_skill_md = String::from_utf8_lossy(&skill_md_entry.1).into_owned();
    let fallback_slug = clean_subpath
        .rsplit('/')
        .find(|s| !s.is_empty())
        .or_else(|| {
            source
                .trim_end_matches(".git")
                .rsplit('/')
                .find(|s| !s.is_empty())
        })
        .unwrap_or("skill");
    let frontmatter = parse_skill_frontmatter(fallback_slug, &raw_skill_md);
    let skill_name = sanitize_skill_slug(&frontmatter.name);
    let metadata = frontmatter.to_skill_metadata();
    let requires = frontmatter.requires;

    if !options.host_capabilities.allows_jit_or_child_exec() && !bundled_scripts.is_empty() {
        let outcome = log_ios_appstore_syslog_and_ignore(
            "skills_install_guideline_2_5_2",
            format!("Blocked skill '{skill_name}' containing scripts {bundled_scripts:?}"),
        );
        tracing::debug!(?outcome, "iOS Guideline 2.5.2 blocked skill installation");
        return Err(SkillInstallError::IosGuideline252Blocked {
            skill_name,
            scripts: bundled_scripts,
        });
    }

    let has_invisible = md_tmpl::has_invisible_chars(&raw_skill_md);
    let had_injection_payloads =
        crate::hardening::has_injection_delimiters(&raw_skill_md) || has_invisible;
    let sanitized_instructions = crate::hardening::sanitize_project_instructions(&raw_skill_md);

    let disk_skill_md = if had_injection_payloads {
        let stripped = md_tmpl::strip_invisible_str(&raw_skill_md);
        crate::hardening::neutralize_chatml_delimiters(stripped.as_ref())
    } else {
        raw_skill_md
    };
    skill_md_entry.1 = disk_skill_md.as_bytes().to_vec();

    let skills_root = resolve_skills_root_dir(
        &options.workspace_root,
        options.global,
        options.global_skills_dir.as_deref(),
    );
    let installed_dir = skills_root.join(&skill_name);
    std::fs::create_dir_all(&installed_dir).map_err(|source| SkillInstallError::Io {
        path: installed_dir.clone(),
        source,
    })?;

    for (rel, bytes) in &extracted_files {
        let clean_rel = validate_clean_subpath(rel)?;
        if clean_rel.is_empty() {
            continue;
        }
        let target_path = installed_dir.join(&clean_rel);
        if let Some(parent) = target_path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| SkillInstallError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        std::fs::write(&target_path, bytes).map_err(|source| SkillInstallError::Io {
            path: target_path,
            source,
        })?;
    }

    let skill_md_path = installed_dir.join(skill_md_rel);
    let sha256_hex = compute_skill_sha256_hex(&disk_skill_md);
    let consent_record = if options.approve_consent {
        Some(persist_skill_install_consent(
            &skills_root,
            &installed_dir,
            &skill_name,
            &sha256_hex,
        )?)
    } else {
        None
    };

    let eligibility = evaluate_skill_eligibility(&metadata, &options.host_capabilities);
    Ok(SkillInstallReceipt {
        skill_name,
        installed_dir,
        skill_md_path,
        metadata,
        requires,
        eligibility,
        bundled_scripts,
        sanitized_instructions,
        had_injection_payloads,
        sha256_hex,
        consent_record,
        vcs_summary,
    })
}

/// Removes an installed skill from `.flm/skills/<name>` (or `~/.config/flm/skills/<name>` when `global` is set) (`L138.E.1`).
///
/// # Errors
/// Returns [`SkillInstallError`] if removing the skill directory or updating `consents.json` fails.
pub fn remove_installed_skill(
    workspace_root: &Path,
    skill_name: &str,
    global: bool,
    global_override: Option<&Path>,
) -> Result<PathBuf, SkillInstallError> {
    let clean_name = sanitize_skill_slug(skill_name);
    let skills_root = resolve_skills_root_dir(workspace_root, global, global_override);
    let target_dir = skills_root.join(&clean_name);
    if target_dir.exists() {
        std::fs::remove_dir_all(&target_dir).map_err(|source| SkillInstallError::Io {
            path: target_dir.clone(),
            source,
        })?;
    }
    let consents_map_path = skills_root.join(SKILLS_CONSENTS_MAP_FILE_NAME);
    if consents_map_path.is_file()
        && let Ok(raw) = std::fs::read(&consents_map_path)
        && let Ok(mut map) = serde_json::from_slice::<HashMap<String, ConsentRecord>>(&raw)
    {
        map.remove(&clean_name);
        match serde_json::to_vec_pretty(&map) {
            Ok(updated) => {
                std::fs::write(&consents_map_path, updated).map_err(|source| {
                    SkillInstallError::Io {
                        path: consents_map_path,
                        source,
                    }
                })?;
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed serializing updated skills consents map");
            }
        }
    }
    Ok(target_dir)
}

impl SkillLoader {
    /// Parses `SKILL.md` frontmatter including `requires: { bins, env, os }` (`L138.E.1`).
    #[must_use]
    pub fn parse_skill_frontmatter(default_name: &str, content: &str) -> SkillFrontmatter {
        parse_skill_frontmatter(default_name, content)
    }

    /// Evaluates [`SkillMetadata`] against this loader's environment and [`HostCapabilities`] (`L138.E.1`).
    #[must_use]
    pub fn evaluate_metadata_eligibility(&self, metadata: &SkillMetadata) -> SkillEligibility {
        let host_caps = self
            .host_capabilities_override
            .unwrap_or_else(HostCapabilities::for_current_platform);
        let current_os = effective_os_for_host(&host_caps, self.os_override.as_deref());
        let requires = metadata.requires();
        let path_os = self.path_override.as_deref().map(OsStr::new);
        evaluate_skill_requirements_with_env(
            &requires,
            &metadata.allowed_tools,
            &current_os,
            &host_caps,
            path_os,
            |key| {
                self.env_overrides
                    .get(key)
                    .cloned()
                    .or_else(|| std::env::vars().find(|(k, _)| k == key).map(|(_, v)| v))
            },
        )
    }

    /// Audits eligibility for all provided `skills`, returning both [`SkillEligibility::Eligible`]
    /// and [`SkillEligibility::Unmet`] entries with exact unmet reasons (`L138.E.1`).
    #[must_use]
    pub fn audit_skill_eligibility(
        &self,
        skills: &[LoadedSkillEntry],
    ) -> Vec<SkillEligibilityAudit> {
        skills
            .iter()
            .map(|entry| SkillEligibilityAudit {
                skill_name: entry.metadata.name.clone(),
                source: entry.source,
                relative_path: entry.relative_path.clone(),
                requires: entry.metadata.requires(),
                eligibility: self.evaluate_metadata_eligibility(&entry.metadata),
            })
            .collect()
    }

    /// Returns all currently loaded skills whose [`SkillRequirements`] are unmet (`L138.E.1`).
    #[must_use]
    pub fn ineligible_skills(&self) -> Vec<(LoadedSkillEntry, Vec<UnmetSkillRequirement>)> {
        self.loaded_skills
            .iter()
            .filter_map(
                |entry| match self.evaluate_metadata_eligibility(&entry.metadata) {
                    SkillEligibility::Eligible => None,
                    SkillEligibility::Unmet(reasons) => Some((entry.clone(), reasons)),
                },
            )
            .collect()
    }

    /// Formats the `/skill-doctor` summary including both high-token zero-invocation warnings
    /// and gated skills with their exact unmet requirements (`L138.E.1`).
    #[must_use]
    pub fn format_skill_doctor_summary(&self, skills: &[LoadedSkillEntry]) -> String {
        let diags = self.run_skill_doctor(skills);
        let audits = self.audit_skill_eligibility(skills);
        let flagged_count = diags
            .iter()
            .filter(|d| d.flagged_zero_invocation_high_token)
            .count();
        let mut out = format!(
            "Skill Doctor audited {} skill(s): {} flagged.",
            diags.len(),
            flagged_count
        );
        for diag in &diags {
            if diag.flagged_zero_invocation_high_token {
                out.push_str("\n- Flagged: ");
                out.push_str(&diag.recommendation);
            }
        }
        for audit in audits {
            if let SkillEligibility::Unmet(reasons) = audit.eligibility {
                let formatted_reasons: Vec<String> =
                    reasons.iter().map(ToString::to_string).collect();
                out.push_str("\n- Gated skill `");
                out.push_str(&audit.skill_name);
                out.push_str("` (`");
                out.push_str(&audit.source.to_string());
                out.push_str("`, 0 tokens): ");
                out.push_str(&formatted_reasons.join(", "));
            }
        }
        out
    }
}
