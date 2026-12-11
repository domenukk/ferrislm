#![forbid(unsafe_code)]
//! Plugin manifest, marketplace catalog, validation, and local registry store.

#[cfg(not(target_arch = "wasm32"))]
use std::time::{SystemTime, UNIX_EPOCH};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::{self, Command},
    sync::atomic::{AtomicU64, Ordering},
};

use agent_vcs_core::compute_tree_digest;
use serde::{Deserialize, Serialize};

use crate::{
    security::{canonicalize_clean, normalize_path, resolve_writable_temp_dir},
    store::atomic_write_file,
};

/// Native ferrisLM plugin manifest directory.
pub const FLM_PLUGIN_MANIFEST_DIR: &str = ".flm-plugin";
/// Claude Code plugin manifest directory.
pub const CLAUDE_PLUGIN_MANIFEST_DIR: &str = ".claude-plugin";
/// Plugin manifest JSON filename.
pub const PLUGIN_MANIFEST_FILENAME: &str = "plugin.json";
/// Marketplace catalog manifest JSON filename.
pub const MARKETPLACE_MANIFEST_FILENAME: &str = "marketplace.json";
/// Skill manifest filename recognized inside skill directories.
pub const SKILL_MANIFEST_FILENAME: &str = "SKILL.md";
/// Subdirectory under `<store_dir>` holding plugin registry state.
pub const PLUGINS_STORE_SUBDIR: &str = "plugins";
/// Registry JSON filename under `<store_dir>/plugins/`.
pub const PLUGINS_REGISTRY_FILENAME: &str = "registry.json";
/// Subdirectory under `<store_dir>/plugins/` holding installed plugin files.
pub const PLUGINS_INSTALLED_SUBDIR: &str = "installed";
/// Maximum recursion depth when scanning or copying a plugin tree.
pub const MAX_PLUGIN_SCAN_DEPTH: usize = 8;
/// Validation code: manifest file missing.
pub const CODE_MANIFEST_MISSING: &str = "plugin.manifest_missing";
/// Validation code: manifest unreadable or malformed JSON.
pub const CODE_MANIFEST_INVALID: &str = "plugin.manifest_invalid";
/// Validation code: plugin name is empty or not kebab-case.
pub const CODE_INVALID_NAME: &str = "plugin.invalid_name";
/// Validation code: plugin version is empty or not semver-compatible.
pub const CODE_INVALID_VERSION: &str = "plugin.invalid_version";
/// Validation code: path traversal (`..`) or symlink escape.
pub const CODE_PATH_TRAVERSAL: &str = "plugin.path_traversal";
/// Validation code: absolute path declared in manifest.
pub const CODE_ABSOLUTE_PATH: &str = "plugin.absolute_path";
/// Validation code: hooks, MCP, or LSP JSON file is unreadable or malformed.
pub const CODE_ASSET_INVALID_JSON: &str = "plugin.asset_invalid_json";
/// Validation warning code: empty plugin description.
pub const CODE_EMPTY_DESCRIPTION: &str = "plugin.empty_description";
/// Validation warning code: no discoverable plugin assets.
pub const CODE_NO_DISCOVERABLE_ASSETS: &str = "plugin.no_discoverable_assets";

const DEF_SKILLS: &str = "skills";
const DEF_COMMANDS: &str = "commands";
const DEF_AGENTS: &str = "agents";
const DEF_HOOKS: &str = "hooks/hooks.json";
const DEF_MCP: &str = ".mcp.json";
const DEF_LSP: &str = ".lsp.json";
const MD_EXT: &str = "md";
const MAX_FILES: usize = 4_096;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_NAME_LEN: usize = 128;
const GIT_BIN: &str = "git";
const GIT_DIR: &str = ".git";
const STAGE_PREFIX: &str = ".flm-plugin-stage-";
const GIT_TMP_PREFIX: &str = "flm-plugin-git-";
const GIT_EXT: &str = "ext::";
const GIT_SCHEMES: [&str; 2] = ["https://", "ssh://"];
const G_CLONE: &str = "clone";
const G_DEPTH: &str = "--depth";
const G_ONE: &str = "1";
const G_BRANCH: &str = "--branch";
const G_FETCH: &str = "fetch";
const G_ORIGIN: &str = "origin";
const G_CO: &str = "checkout";
const G_FHEAD: &str = "FETCH_HEAD";
const G_C: &str = "-C";
const G_END: &str = "--";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error taxonomy for plugin validation, installation, and registry persistence.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PluginError {
    /// Filesystem I/O failure.
    #[error("plugin IO error at '{0}': {1}")]
    Io(PathBuf, String),
    /// JSON parse or serialization failure.
    #[error("plugin JSON error at '{0}': {1}")]
    Json(PathBuf, String),
    /// Plugin directory failed validation before installation.
    #[error("plugin validation failed for '{0}': {1}")]
    ValidationFailed(PathBuf, String),
    /// Supplied Git URL or revision failed safety checks.
    #[error("invalid plugin git parameter '{0}': {1}")]
    InvalidGitInput(String, String),
    /// Subprocess `git` invocation failed.
    #[error("git command failed for '{0}': {1}")]
    GitCommandFailed(String, String),
    /// Package limit or atomic registry persistence failure.
    #[error("plugin storage error: {0}")]
    Persistence(String),
}

fn io_err(path: &Path, err: &std::io::Error) -> PluginError {
    PluginError::Io(path.to_path_buf(), err.to_string())
}

/// Author metadata declared in `plugin.json` or `marketplace.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginAuthor {
    /// Author or organization display name.
    pub name: String,
    /// Optional contact email address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    /// Optional homepage or profile URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

fn d_skills() -> Vec<String> {
    vec![DEF_SKILLS.to_owned()]
}
fn d_cmds() -> Vec<String> {
    vec![DEF_COMMANDS.to_owned()]
}
fn d_agents() -> Vec<String> {
    vec![DEF_AGENTS.to_owned()]
}
fn d_hooks() -> Option<String> {
    (!DEF_HOOKS.is_empty()).then(|| DEF_HOOKS.to_owned())
}
fn d_mcp() -> Option<String> {
    (!DEF_MCP.is_empty()).then(|| DEF_MCP.to_owned())
}
fn d_lsp() -> Option<String> {
    (!DEF_LSP.is_empty()).then(|| DEF_LSP.to_owned())
}

/// Plugin manifest supporting `.claude-plugin/plugin.json` and `.flm-plugin/plugin.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    /// Unique kebab-case plugin identifier.
    #[serde(default)]
    pub name: String,
    /// Semantic version string (e.g. `"1.0.0"`).
    #[serde(default)]
    pub version: String,
    /// Human-readable plugin summary.
    #[serde(default)]
    pub description: String,
    /// Optional author metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<PluginAuthor>,
    /// Optional homepage URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homepage: Option<String>,
    /// Optional source repository URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository: Option<String>,
    /// Optional license identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Discovery keywords.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Relative skill directories (`SKILL.md`). Defaults to `["skills"]`.
    #[serde(default = "d_skills")]
    pub skills: Vec<String>,
    /// Relative command directories (`*.md`). Defaults to `["commands"]`.
    #[serde(default = "d_cmds")]
    pub commands: Vec<String>,
    /// Relative agent directories (`*.md`). Defaults to `["agents"]`.
    #[serde(default = "d_agents")]
    pub agents: Vec<String>,
    /// Optional relative path to hooks JSON. Defaults to `Some("hooks/hooks.json")`.
    #[serde(default = "d_hooks")]
    pub hooks: Option<String>,
    /// Optional relative path to MCP JSON. Defaults to `Some(".mcp.json")`.
    #[serde(default = "d_mcp", alias = "mcpServers")]
    pub mcp_servers: Option<String>,
    /// Optional relative path to LSP JSON. Defaults to `Some(".lsp.json")`.
    #[serde(default = "d_lsp", alias = "lspServers")]
    pub lsp_servers: Option<String>,
}

/// Provenance source from which a plugin was installed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PluginSource {
    /// Installed from a local directory.
    LocalPath {
        /// Original source directory path.
        path: String,
    },
    /// Installed by cloning a Git repository URL.
    GitUrl {
        /// Clone URL.
        url: String,
        /// Optional branch, tag, or commit revision.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rev: Option<String>,
    },
    /// Installed from a plugin marketplace registry.
    Marketplace {
        /// Marketplace manifest or registry URL.
        registry_url: String,
        /// Plugin name within the marketplace catalog.
        plugin_name: String,
    },
}

/// Remote source backend kind inside `marketplace.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MarketplaceRemoteKind {
    /// `GitHub` repository (`owner/repo`).
    Github,
    /// Generic Git clone URL.
    Url,
    /// Subdirectory within a Git repository.
    GitSubdir,
}

/// Source locator for an entry inside [`MarketplaceManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MarketplacePluginSource {
    /// Relative directory path within the marketplace repository.
    RelativePath(String),
    /// Structured remote source descriptor (`github`, `url`, `git-subdir`).
    Structured {
        /// Remote backend kind.
        source: MarketplaceRemoteKind,
        /// `GitHub` `owner/repo` slug.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repo: Option<String>,
        /// Repository URL.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        /// Subdirectory path inside the repository.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        /// Optional Git branch or tag reference.
        #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
        git_ref: Option<String>,
    },
}

/// Single plugin entry declared inside [`MarketplaceManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketplacePluginEntry {
    /// Unique kebab-case plugin identifier.
    pub name: String,
    /// Relative path or structured remote source locator.
    pub source: MarketplacePluginSource,
    /// Optional summary description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// Catalog manifest matching `.claude-plugin/marketplace.json` and `.flm-plugin/marketplace.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketplaceManifest {
    /// Unique marketplace identifier.
    pub name: String,
    /// Marketplace owner metadata.
    pub owner: PluginAuthor,
    /// Catalog entries published by this marketplace.
    #[serde(default)]
    pub plugins: Vec<MarketplacePluginEntry>,
}

/// Parses a `marketplace.json` document into a [`MarketplaceManifest`].
///
/// # Errors
/// Returns [`PluginError::Json`] if `raw_json` is malformed or missing required fields.
pub fn parse_marketplace_manifest(raw_json: &str) -> Result<MarketplaceManifest, PluginError> {
    let p = PathBuf::from(MARKETPLACE_MANIFEST_FILENAME);
    serde_json::from_str(raw_json).map_err(|e| PluginError::Json(p, e.to_string()))
}

/// Persisted record for an installed plugin in [`PluginRegistryStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPluginRecord {
    /// Canonical plugin identifier (manifest `name`).
    pub id: String,
    /// Parsed manifest snapshot at install time.
    pub manifest: PluginManifest,
    /// Provenance source from which this plugin was installed.
    pub source: PluginSource,
    /// Installed directory path under `<store_dir>/plugins/installed/<id>`.
    pub install_dir: PathBuf,
    /// Whether this plugin's assets are active.
    pub enabled: bool,
    /// Deterministic lowercase SHA-256 hex digest over all installed files.
    pub sha256_digest: String,
    /// Unix epoch timestamp (seconds) when installed.
    pub installed_at_unix_secs: u64,
}

/// Severity classification for a [`PluginValidationIssue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginValidationSeverity {
    /// Fatal error preventing installation.
    Error,
    /// Non-fatal advisory diagnostic.
    Warning,
}

/// Single diagnostic emitted by [`validate_plugin_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginValidationIssue {
    /// Diagnostic severity (`error` or `warning`).
    pub severity: PluginValidationSeverity,
    /// Stable machine-readable diagnostic code.
    pub code: String,
    /// Human-readable explanation.
    pub message: String,
    /// Optional path associated with the issue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Validation report returned by [`validate_plugin_dir`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginValidationReport {
    /// `true` iff zero [`PluginValidationSeverity::Error`] issues were recorded.
    pub valid: bool,
    /// Parsed plugin name when the manifest was readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_name: Option<String>,
    /// All error and warning diagnostics recorded during validation.
    pub issues: Vec<PluginValidationIssue>,
    /// Number of discovered `SKILL.md` skills.
    pub discovered_skills: usize,
    /// Number of discovered slash-command Markdown files.
    pub discovered_commands: usize,
    /// Number of discovered agent-profile Markdown files.
    pub discovered_agents: usize,
    /// `true` when the declared hooks JSON exists and is valid JSON.
    pub has_hooks: bool,
    /// `true` when the declared MCP JSON exists and is valid JSON.
    pub has_mcp: bool,
}

/// Aggregated asset paths discovered across all enabled plugins.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginAssetBundle {
    /// Existing skill root directories declared by enabled plugins.
    pub skill_dirs: Vec<PathBuf>,
    /// Discovered slash-command Markdown files (`*.md`).
    pub command_files: Vec<PathBuf>,
    /// Discovered agent-profile Markdown files (`*.md`).
    pub agent_files: Vec<PathBuf>,
    /// Discovered plugin hooks JSON files.
    pub hook_files: Vec<PathBuf>,
    /// Discovered plugin MCP server JSON files.
    pub mcp_files: Vec<PathBuf>,
    /// Discovered plugin LSP server JSON files (`.lsp.json`).
    #[serde(default)]
    pub lsp_files: Vec<PathBuf>,
}

/// Locates `.flm-plugin/plugin.json` (preferred) or `.claude-plugin/plugin.json` under `plugin_root`,
/// rejecting symlink escapes outside `plugin_root`.
#[must_use]
pub fn locate_plugin_manifest(plugin_root: &Path) -> Option<PathBuf> {
    let canon_root = canon_or_norm(plugin_root);
    [FLM_PLUGIN_MANIFEST_DIR, CLAUDE_PLUGIN_MANIFEST_DIR]
        .into_iter()
        .map(|d| plugin_root.join(d).join(PLUGIN_MANIFEST_FILENAME))
        .find(|p| p.is_file() && canon_or_norm(p).starts_with(&canon_root))
}

fn canon_or_norm(p: &Path) -> PathBuf {
    match canonicalize_clean(p) {
        Ok(c) => c,
        Err(e) => {
            tracing::debug!(error = %e, path = %p.display(), "canon fallback");
            normalize_path(p)
        }
    }
}

fn push_issue(
    out: &mut Vec<PluginValidationIssue>,
    sev: PluginValidationSeverity,
    code: &str,
    msg: String,
    path: &str,
) {
    out.push(PluginValidationIssue {
        severity: sev,
        code: code.to_owned(),
        message: msg,
        path: Some(path.to_owned()),
    });
}

fn fail_one(
    code: &str,
    msg: String,
    path: &str,
) -> (PluginValidationReport, Option<PluginManifest>) {
    let mut issues = Vec::new();
    push_issue(
        &mut issues,
        PluginValidationSeverity::Error,
        code,
        msg,
        path,
    );
    (
        PluginValidationReport {
            issues,
            ..PluginValidationReport::default()
        },
        None,
    )
}

fn is_kebab(s: &str) -> bool {
    let b = s.as_bytes();
    let ok = |c: &u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    !s.is_empty()
        && s.len() <= MAX_NAME_LEN
        && b.first().is_some_and(ok)
        && b.last().is_some_and(ok)
        && !s.contains("--")
        && b.iter().all(|c| ok(c) || *c == b'-')
}

fn is_semver(v: &str) -> bool {
    let Some(core) = v.split(['-', '+']).next() else {
        return false;
    };
    let parts: Vec<&str> = core.split('.').collect();
    let tail_ok = v.get(core.len()..).is_none_or(|t| {
        t.is_empty()
            || (t.len() > 1
                && t.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')))
    });
    matches!(parts.len(), 2 | 3)
        && parts
            .iter()
            .all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        && tail_ok
}

fn check_rel(root: &Path, canon: &Path, raw: &str) -> Result<PathBuf, (&'static str, String)> {
    let t = raw.trim();
    let drv = t.as_bytes().get(1) == Some(&b':')
        && t.as_bytes().first().is_some_and(u8::is_ascii_alphabetic);
    if Path::new(t).is_absolute() || t.starts_with(['/', '\\']) || drv {
        return Err((CODE_ABSOLUTE_PATH, format!("absolute: '{t}'")));
    }
    if t.is_empty() || t.contains('\0') {
        return Err((CODE_PATH_TRAVERSAL, "empty/NUL path".to_owned()));
    }
    let mut clean = PathBuf::new();
    for seg in t.split(['/', '\\']).filter(|s| !s.is_empty() && *s != ".") {
        if seg == ".." {
            return Err((CODE_PATH_TRAVERSAL, format!("traversal: '{t}'")));
        }
        clean.push(seg);
    }
    let full = root.join(&clean);
    match fs::symlink_metadata(&full) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                let target = canonicalize_clean(&full)
                    .map_err(|_e| (CODE_PATH_TRAVERSAL, format!("dangling symlink: '{t}'")))?;
                if !target.starts_with(canon) {
                    return Err((CODE_PATH_TRAVERSAL, format!("escape: '{t}'")));
                }
            } else if !canon_or_norm(&full).starts_with(canon) {
                return Err((CODE_PATH_TRAVERSAL, format!("escape: '{t}'")));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err((CODE_PATH_TRAVERSAL, format!("metadata '{t}': {err}")));
        }
    }
    Ok(full)
}

fn walk_files<F: FnMut(&Path, &Path) -> Result<(), PluginError>>(
    canon_root: &Path,
    dir: &Path,
    rel_pre: &Path,
    depth: usize,
    visit: &mut F,
) -> Result<(), PluginError> {
    if depth > MAX_PLUGIN_SCAN_DEPTH {
        return Err(PluginError::Persistence(format!(
            "depth > {MAX_PLUGIN_SCAN_DEPTH}"
        )));
    }
    let mut items: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| io_err(dir, &e))?
        .collect::<Result<_, _>>()
        .map_err(|e| io_err(dir, &e))?;
    items.sort_by_key(fs::DirEntry::file_name);
    for entry in items {
        let name = entry.file_name();
        if name.to_str() == Some(GIT_DIR) {
            continue;
        }
        let src = entry.path();
        let ft = entry.file_type().map_err(|e| io_err(&src, &e))?;
        if ft.is_symlink() {
            tracing::debug!(path = %src.display(), "skip symlink");
            continue;
        }
        let rel = rel_pre.join(&name);
        if ft.is_dir() {
            walk_files(canon_root, &src, &rel, depth + 1, visit)?;
        } else if ft.is_file() {
            let canon = canonicalize_clean(&src).map_err(|e| io_err(&src, &e))?;
            if !canon.starts_with(canon_root) {
                return Err(PluginError::ValidationFailed(
                    canon_root.to_path_buf(),
                    CODE_PATH_TRAVERSAL.to_owned(),
                ));
            }
            visit(&canon, &rel)?;
        }
    }
    Ok(())
}

fn scan_matching(dir: &Path, canon: &Path, pred: fn(&Path) -> bool, out: &mut BTreeSet<PathBuf>) {
    if let Err(e) = walk_files(canon, dir, Path::new(""), 0, &mut |p, _rel| {
        if pred(p) {
            out.insert(p.to_path_buf());
        }
        Ok(())
    }) {
        tracing::debug!(error = %e, dir = %dir.display(), "plugin scan stopped");
    }
}

fn is_skill(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()) == Some(SKILL_MANIFEST_FILENAME)
}
fn is_md(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(MD_EXT))
}

fn discover_assets(
    root: &Path,
    m: &PluginManifest,
    issues: &mut Vec<PluginValidationIssue>,
) -> (PluginAssetBundle, usize, Option<PathBuf>) {
    let canon = canon_or_norm(root);
    let res = |raw: &str, out: &mut Vec<PluginValidationIssue>| match check_rel(root, &canon, raw) {
        Ok(p) => Some(p),
        Err((c, msg)) => {
            push_issue(out, PluginValidationSeverity::Error, c, msg, raw);
            None
        }
    };
    let (mut s_dirs, mut s_files, mut cmds, mut agents) = (
        BTreeSet::new(),
        BTreeSet::new(),
        BTreeSet::new(),
        BTreeSet::new(),
    );
    for raw in &m.skills {
        if let Some(p) = res(raw, issues) {
            if p.is_dir() {
                scan_matching(&p, &canon, is_skill, &mut s_files);
                s_dirs.insert(p);
            } else if p.is_file() && is_skill(&p) {
                s_files.insert(p);
            }
        }
    }
    for (list, dst) in [(&m.commands, &mut cmds), (&m.agents, &mut agents)] {
        for raw in list {
            if let Some(p) = res(raw, issues) {
                if p.is_dir() {
                    scan_matching(&p, &canon, is_md, dst);
                } else if p.is_file() && is_md(&p) {
                    dst.insert(p);
                }
            }
        }
    }
    let pick = |opt: Option<&str>, out: &mut Vec<PluginValidationIssue>| {
        opt.and_then(|r| res(r, out)).filter(|p| p.is_file())
    };
    let (h, mc, lsp) = (
        pick(m.hooks.as_deref(), issues),
        pick(m.mcp_servers.as_deref(), issues),
        pick(m.lsp_servers.as_deref(), issues),
    );
    let bundle = PluginAssetBundle {
        skill_dirs: s_dirs.into_iter().collect(),
        command_files: cmds.into_iter().collect(),
        agent_files: agents.into_iter().collect(),
        hook_files: h.into_iter().collect(),
        mcp_files: mc.into_iter().collect(),
        lsp_files: lsp.clone().into_iter().collect(),
    };
    (bundle, s_files.len(), lsp)
}

fn check_opt_json(path: Option<&Path>, issues: &mut Vec<PluginValidationIssue>) -> bool {
    let Some(p) = path else { return false };
    let disp = p.display().to_string();
    let parsed = fs::read_to_string(p)
        .map_err(|e| format!("read: {e}"))
        .and_then(|s| {
            serde_json::from_str::<BTreeMap<String, serde_json::Value>>(&s)
                .map_err(|e| e.to_string())
        });
    match parsed {
        Ok(map) => {
            tracing::trace!(path = %disp, keys = map.len(), "valid JSON");
            true
        }
        Err(msg) => {
            push_issue(
                issues,
                PluginValidationSeverity::Error,
                CODE_ASSET_INVALID_JSON,
                msg,
                &disp,
            );
            false
        }
    }
}

fn validate_and_load(root: &Path) -> (PluginValidationReport, Option<PluginManifest>) {
    let root_d = root.display().to_string();
    let Some(mp) = locate_plugin_manifest(root) else {
        return fail_one(
            CODE_MANIFEST_MISSING,
            format!("missing {PLUGIN_MANIFEST_FILENAME}"),
            &root_d,
        );
    };
    let d = mp.display().to_string();
    let parsed: Result<PluginManifest, String> = fs::read_to_string(&mp)
        .map_err(|e| format!("read: {e}"))
        .and_then(|s| serde_json::from_str(&s).map_err(|e| format!("JSON: {e}")));
    let m = match parsed {
        Ok(m) => m,
        Err(msg) => return fail_one(CODE_MANIFEST_INVALID, msg, &d),
    };
    let mut issues = Vec::new();
    let err_sev = PluginValidationSeverity::Error;
    let warn_sev = PluginValidationSeverity::Warning;
    if !is_kebab(&m.name) {
        push_issue(
            &mut issues,
            err_sev,
            CODE_INVALID_NAME,
            format!("bad name '{}'", m.name),
            &d,
        );
    }
    if !is_semver(&m.version) {
        push_issue(
            &mut issues,
            err_sev,
            CODE_INVALID_VERSION,
            format!("bad ver '{}'", m.version),
            &d,
        );
    }
    if m.description.trim().is_empty() {
        push_issue(
            &mut issues,
            warn_sev,
            CODE_EMPTY_DESCRIPTION,
            "missing description".to_owned(),
            &d,
        );
    }
    let (b, skills_n, lsp) = discover_assets(root, &m, &mut issues);
    let has_hooks = check_opt_json(b.hook_files.first().map(PathBuf::as_path), &mut issues);
    let has_mcp = check_opt_json(b.mcp_files.first().map(PathBuf::as_path), &mut issues);
    let has_lsp = check_opt_json(lsp.as_deref(), &mut issues);
    if skills_n == 0
        && b.command_files.is_empty()
        && b.agent_files.is_empty()
        && !has_hooks
        && !has_mcp
        && !has_lsp
    {
        push_issue(
            &mut issues,
            warn_sev,
            CODE_NO_DISCOVERABLE_ASSETS,
            "no assets".to_owned(),
            &root_d,
        );
    }
    let valid = !issues.iter().any(|i| i.severity == err_sev);
    let rep = PluginValidationReport {
        valid,
        plugin_name: (!m.name.trim().is_empty()).then(|| m.name.clone()),
        issues,
        discovered_skills: skills_n,
        discovered_commands: b.command_files.len(),
        discovered_agents: b.agent_files.len(),
        has_hooks,
        has_mcp,
    };
    (rep, valid.then_some(m))
}

/// Validates a plugin directory (`.flm-plugin/plugin.json` or `.claude-plugin/plugin.json`).
#[must_use]
pub fn validate_plugin_dir(plugin_root: &Path) -> PluginValidationReport {
    validate_and_load(plugin_root).0
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RegistryDoc {
    #[serde(default)]
    plugins: Vec<InstalledPluginRecord>,
}

/// Persistent plugin registry backed by `<store_dir>/plugins/registry.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRegistryStore {
    registry_path: PathBuf,
    installed_root: PathBuf,
    records: Vec<InstalledPluginRecord>,
}

impl PluginRegistryStore {
    /// Loads the plugin registry from `<store_dir>/plugins/registry.json`.
    ///
    /// # Errors
    /// Returns [`PluginError::Io`] on non-`NotFound` read errors or [`PluginError::Json`] on malformed JSON.
    pub fn load(store_dir: &Path) -> Result<Self, PluginError> {
        let dir = store_dir.join(PLUGINS_STORE_SUBDIR);
        let registry_path = dir.join(PLUGINS_REGISTRY_FILENAME);
        let installed_root = dir.join(PLUGINS_INSTALLED_SUBDIR);
        let records = match fs::read_to_string(&registry_path) {
            Ok(t) => {
                serde_json::from_str::<RegistryDoc>(&t)
                    .map_err(|e| PluginError::Json(registry_path.clone(), e.to_string()))?
                    .plugins
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(io_err(&registry_path, &e)),
        };
        Ok(Self {
            registry_path,
            installed_root,
            records,
        })
    }

    /// Returns all installed plugin records.
    #[must_use]
    pub fn list(&self) -> &[InstalledPluginRecord] {
        &self.records
    }

    /// Validates and installs a plugin from local directory `source_dir`.
    ///
    /// # Errors
    /// Returns [`PluginError::ValidationFailed`] on invalid plugins or I/O/persistence errors.
    pub fn install_local(
        &mut self,
        source_dir: &Path,
    ) -> Result<InstalledPluginRecord, PluginError> {
        let path = canon_or_norm(source_dir).to_string_lossy().into_owned();
        self.install_from_dir(source_dir, PluginSource::LocalPath { path })
    }

    /// Clones a Git repository into a temporary directory, validates, installs, and cleans up.
    ///
    /// # Errors
    /// Returns [`PluginError::InvalidGitInput`], [`PluginError::GitCommandFailed`],
    /// [`PluginError::ValidationFailed`], or I/O/persistence errors.
    pub fn install_git(
        &mut self,
        git_url: &str,
        rev: Option<&str>,
    ) -> Result<InstalledPluginRecord, PluginError> {
        let url = validate_git_url(git_url)?;
        let rev_c = match rev {
            Some(r) => Some(validate_git_ref(r)?),
            None => None,
        };
        let tmp = alloc_temp_dir(&resolve_writable_temp_dir(), GIT_TMP_PREFIX);
        let mut guard = TempDirGuard(Some(tmp.clone()));
        clone_git_repo(&url, rev_c.as_deref(), &tmp)?;
        let rec = self.install_from_dir(&tmp, PluginSource::GitUrl { url, rev: rev_c })?;
        guard.clean();
        Ok(rec)
    }

    /// Removes plugin `name`, deleting its installed directory and persisting `registry.json`.
    ///
    /// # Errors
    /// Returns [`PluginError::Io`] or [`PluginError::Persistence`] on cleanup/save failure.
    pub fn remove(&mut self, name: &str) -> Result<bool, PluginError> {
        let Some(pos) = self.records.iter().position(|r| r.id == name) else {
            return Ok(false);
        };
        let removed = self.records.remove(pos);
        if removed.install_dir.exists() {
            let root = canon_or_norm(&self.installed_root);
            let target = canon_or_norm(&removed.install_dir);
            if target != root && target.starts_with(&root) {
                fs::remove_dir_all(&removed.install_dir)
                    .map_err(|e| io_err(&removed.install_dir, &e))?;
            }
        }
        self.persist()?;
        Ok(true)
    }

    /// Sets `enabled` for plugin `name` and persists `registry.json` atomically.
    ///
    /// # Errors
    /// Returns [`PluginError::Json`] or [`PluginError::Persistence`] on write failure.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> Result<bool, PluginError> {
        let Some(rec) = self.records.iter_mut().find(|r| r.id == name) else {
            return Ok(false);
        };
        rec.enabled = enabled;
        self.persist()?;
        Ok(true)
    }

    /// Collects all asset paths from enabled plugins in deterministic sorted order.
    #[must_use]
    pub fn collect_enabled_assets(&self) -> PluginAssetBundle {
        let mut out = PluginAssetBundle::default();
        for rec in self.records.iter().filter(|r| r.enabled) {
            if !rec.install_dir.is_dir() {
                tracing::warn!(plugin = %rec.id, "missing install dir");
                continue;
            }
            let mut notes = Vec::new();
            let (b, _, _) = discover_assets(&rec.install_dir, &rec.manifest, &mut notes);
            for n in notes {
                tracing::warn!(plugin = %rec.id, code = %n.code, msg = %n.message, "ignored");
            }
            out.skill_dirs.extend(b.skill_dirs);
            out.command_files.extend(b.command_files);
            out.agent_files.extend(b.agent_files);
            out.hook_files.extend(b.hook_files);
            out.mcp_files.extend(b.mcp_files);
            out.lsp_files.extend(b.lsp_files);
        }
        for list in [
            &mut out.skill_dirs,
            &mut out.command_files,
            &mut out.agent_files,
            &mut out.hook_files,
            &mut out.mcp_files,
            &mut out.lsp_files,
        ] {
            list.sort();
            list.dedup();
        }
        out
    }

    fn install_from_dir(
        &mut self,
        src: &Path,
        source: PluginSource,
    ) -> Result<InstalledPluginRecord, PluginError> {
        let (rep, manifest_opt) = validate_and_load(src);
        let Some(manifest) = manifest_opt else {
            let msg = rep
                .issues
                .into_iter()
                .filter(|i| i.severity == PluginValidationSeverity::Error)
                .map(|i| format!("[{}] {}", i.code, i.message))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(PluginError::ValidationFailed(src.to_path_buf(), msg));
        };
        fs::create_dir_all(&self.installed_root).map_err(|e| io_err(&self.installed_root, &e))?;
        let target = self.installed_root.join(&manifest.name);
        let stage = alloc_temp_dir(&self.installed_root, STAGE_PREFIX);
        let mut guard = TempDirGuard(Some(stage.clone()));
        let canon = canonicalize_clean(src).map_err(|e| io_err(src, &e))?;
        fs::create_dir_all(&stage).map_err(|e| io_err(&stage, &e))?;
        let mut files = BTreeMap::new();
        walk_files(&canon, &canon, Path::new(""), 0, &mut |fp, rel| {
            if files.len() >= MAX_FILES {
                return Err(PluginError::Persistence(format!(
                    "exceeds {MAX_FILES} files"
                )));
            }
            if fs::metadata(fp).map_err(|e| io_err(fp, &e))?.len() > MAX_FILE_BYTES {
                return Err(PluginError::Persistence("file too large".to_owned()));
            }
            let dst = stage.join(rel);
            if let Some(par) = dst.parent() {
                fs::create_dir_all(par).map_err(|e| io_err(par, &e))?;
            }
            let bytes = fs::read(fp).map_err(|e| io_err(fp, &e))?;
            fs::write(&dst, &bytes).map_err(|e| io_err(&dst, &e))?;
            files.insert(rel.to_string_lossy().replace('\\', "/"), bytes);
            Ok(())
        })?;
        let sha256_digest = compute_tree_digest(&files);
        if target.exists() {
            fs::remove_dir_all(&target).map_err(|e| io_err(&target, &e))?;
        }
        fs::rename(&stage, &target).map_err(|e| io_err(&target, &e))?;
        guard.0 = None;
        let rec = InstalledPluginRecord {
            id: manifest.name.clone(),
            manifest,
            source,
            install_dir: target,
            enabled: true,
            sha256_digest,
            installed_at_unix_secs: unix_now_secs(),
        };
        if let Some(slot) = self.records.iter_mut().find(|r| r.id == rec.id) {
            *slot = rec.clone();
        } else {
            self.records.push(rec.clone());
        }
        self.persist()?;
        Ok(rec)
    }

    fn persist(&self) -> Result<(), PluginError> {
        let doc = RegistryDoc {
            plugins: self.records.clone(),
        };
        let body = serde_json::to_string_pretty(&doc)
            .map_err(|e| PluginError::Json(self.registry_path.clone(), e.to_string()))?;
        atomic_write_file(&self.registry_path, body.as_bytes())
            .map_err(|e| PluginError::Persistence(e.to_string()))
    }
}

fn is_safe_git_token(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn validate_git_url(raw: &str) -> Result<String, PluginError> {
    let t = raw.trim();
    let ext = t
        .get(..GIT_EXT.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(GIT_EXT));
    let scheme_host = GIT_SCHEMES.iter().find_map(|s| {
        let rest = t.strip_prefix(s)?;
        let authority = rest.split(['/', '?', '#']).next()?;
        let host_port = authority.rsplit('@').next().unwrap_or(authority);
        let host = if host_port.starts_with('[') {
            host_port.split(']').next()?.trim_start_matches('[')
        } else {
            host_port.split(':').next()?
        };
        Some(host)
    });
    let scp_host = t.split_once(':').and_then(|(h, r)| {
        if h.is_empty() || r.is_empty() || h.contains(['/', '?', '#']) || !h.contains('@') {
            return None;
        }
        let host = h.rsplit('@').next()?;
        (!host.is_empty() && !host.starts_with('-')).then_some(host)
    });
    let Some(host) = scheme_host.or(scp_host) else {
        return Err(PluginError::InvalidGitInput(
            raw.to_owned(),
            "unsafe or unsupported git URL (only https://, ssh://, or safe SCP syntax allowed)"
                .to_owned(),
        ));
    };
    let https_ssrf_blocked = t.starts_with("https://")
        && crate::ssrf::extract_canonical_http_endpoint_host(t)
            .is_none_or(|h| crate::ssrf::is_ssrf_blocked_hostname(&h));
    if !is_safe_git_token(t)
        || ext
        || host.starts_with('-')
        || host.contains(['?', '#'])
        || https_ssrf_blocked
        || crate::ssrf::is_ssrf_blocked_hostname(host)
    {
        return Err(PluginError::InvalidGitInput(
            raw.to_owned(),
            "unsafe git URL or SSRF-blocked host".to_owned(),
        ));
    }
    Ok(t.to_owned())
}

fn validate_git_ref(raw: &str) -> Result<String, PluginError> {
    let t = raw.trim();
    if !is_safe_git_token(t) || t.contains("..") {
        return Err(PluginError::InvalidGitInput(
            raw.to_owned(),
            "invalid git ref".to_owned(),
        ));
    }
    Ok(t.to_owned())
}

fn clone_git_repo(url: &str, rev: Option<&str>, dest_dir: &Path) -> Result<(), PluginError> {
    let d = dest_dir.to_string_lossy().into_owned();
    let Some(r) = rev else {
        return run_git(url, &[G_CLONE, G_DEPTH, G_ONE, G_END, url, &d]);
    };
    match run_git(url, &[G_CLONE, G_DEPTH, G_ONE, G_BRANCH, r, G_END, url, &d]) {
        Ok(()) => return Ok(()),
        Err(e) => tracing::debug!(error = %e, rev = r, "branch clone failed"),
    }
    if dest_dir.exists()
        && let Err(e) = fs::remove_dir_all(dest_dir)
    {
        tracing::debug!(error = %e, "clean partial");
    }
    run_git(url, &[G_CLONE, G_DEPTH, G_ONE, G_END, url, &d])?;
    run_git(url, &[G_C, &d, G_FETCH, G_DEPTH, G_ONE, G_ORIGIN, G_END, r])?;
    run_git(url, &[G_C, &d, G_CO, G_FHEAD])
}

fn run_git(url: &str, args: &[&str]) -> Result<(), PluginError> {
    let out = Command::new(GIT_BIN)
        .env("GIT_TERMINAL_PROMPT", "0")
        .args([
            "-c",
            "protocol.ext.allow=never",
            "-c",
            "protocol.file.allow=never",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "submodule.recurse=false",
        ])
        .args(args)
        .output()
        .map_err(|e| PluginError::GitCommandFailed(url.to_owned(), e.to_string()))?;
    if out.status.success() {
        return Ok(());
    }
    let s = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    Err(PluginError::GitCommandFailed(
        url.to_owned(),
        if s.is_empty() {
            format!("exit {}", out.status)
        } else {
            s
        },
    ))
}

fn alloc_temp_dir(parent: &Path, prefix: &str) -> PathBuf {
    parent.join(format!(
        "{prefix}{}-{}",
        process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn unix_now_secs() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(e) => {
            tracing::warn!(error = %e, "clock predates UNIX_EPOCH");
            0
        }
    }
}

#[cfg(target_arch = "wasm32")]
const fn unix_now_secs() -> u64 {
    0
}

struct TempDirGuard(Option<PathBuf>);

impl TempDirGuard {
    fn clean(&mut self) {
        if let Some(p) = self.0.take()
            && p.exists()
            && let Err(e) = fs::remove_dir_all(&p)
        {
            tracing::debug!(error = %e, path = %p.display(), "clean temp dir");
        }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        self.clean();
    }
}

#[cfg(test)]
mod tests;
