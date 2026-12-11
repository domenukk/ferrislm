//! [`ConfigStore`]: the platform seam between the precedence chain and durable storage.
//!
//! The loader only ever asks a store for the TOML document of a layer and, for the user layer,
//! to replace it atomically. Filesystem hosts use [`FsConfigStore`]; browsers and embedders
//! provide their own implementation (`docs/design/persistence_and_resume.md` §2.2, L69.A.4).

use std::{
    collections::HashMap,
    env, fmt, fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::{
        RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};

pub use crate::provenance::ConfigLayer;
use crate::{
    error::ConfigError,
    schema::{
        DEFAULT_LEGACY_CONFIG_RELATIVE_PATH, DEFAULT_LEGACY_SYSTEM_CONFIG_PATH,
        DEFAULT_SYSTEM_CONFIG_PATH, expand_tilde,
    },
};

/// Canonical configuration file name across all platforms.
pub const CONFIG_FILE_NAME: &str = "agent.toml";

/// Environment variable overriding the shared persistent store directory (`trajectories.redb`, `agent.toml`).
pub const FLM_STORE_DIR_ENV_VAR: &str = "FLM_STORE_DIR";
/// Environment variable overriding the XDG user data directory (`$XDG_DATA_HOME/ferrislm`).
pub const XDG_DATA_HOME_VAR: &str = "XDG_DATA_HOME";
/// Canonical persistent store directory name under `$XDG_DATA_HOME`, `$XDG_CONFIG_HOME`, or `AppData`.
pub const SHARED_STORE_DIR_NAME: &str = "ferrislm";
/// Default store directory subpath relative to the user home directory (`HOME`) on Linux/Unix (`~/.local/share/ferrislm`), matching `store_dir.dart`.
pub const DEFAULT_FALLBACK_STORE_SUBDIR: &str = ".local/share/ferrislm";
const LEGACY_CONFIG_STORE_SUBDIR: &str = ".config/ferrislm";
#[cfg(target_os = "macos")]
const MACOS_APP_DATA_STORE_SUBDIR: &str = "Library/Application Support/ferrislm";
#[cfg(target_os = "windows")]
const WINDOWS_LOCALAPPDATA_VAR: &str = "LOCALAPPDATA";
#[cfg(target_os = "windows")]
const WINDOWS_APPDATA_VAR: &str = "APPDATA";
#[cfg(target_os = "windows")]
const WINDOWS_USERPROFILE_VAR: &str = "USERPROFILE";
#[cfg(target_os = "windows")]
const WINDOWS_APP_DATA_STORE_SUBDIR: &str = r"AppData\Local\ferrislm";
const STORE_DB_MARKER_FILE: &str = "trajectories.redb";
/// POSIX/Windows home directory environment variable name.
const HOME_ENV_VAR: &str = "HOME";

/// Environment variable that relocates the user configuration directory.
pub const XDG_CONFIG_HOME_VAR: &str = "XDG_CONFIG_HOME";
/// User config path relative to `$XDG_CONFIG_HOME`.
pub const XDG_CONFIG_RELATIVE_PATH: &str = "ferrislm/agent.toml";
/// Workspace-local override file, resolved against the current directory.
pub const WORKSPACE_CONFIG_PATH: &str = "./agent.toml";
/// Pre-rebrand user config path that must be moved by hand (fail loud, no dual read).
pub const LEGACY_EDGE0_USER_CONFIG_PATH: &str = "~/.config/edge0/agent.toml";
/// Pre-rebrand system config path that must be moved by hand.
pub const LEGACY_EDGE0_SYSTEM_CONFIG_PATH: &str = "/etc/edge0/agent.toml";
/// Number of rotated `agent.toml.bak.N` copies kept next to the user config.
pub const USER_CONFIG_BACKUP_COUNT: u8 = 3;
/// Suffix of the temporary file that is renamed over the user config.
pub const CONFIG_TEMP_SUFFIX: &str = ".tmp";
/// Suffix of rotated backups (`agent.toml.bak.1` is the newest).
pub const CONFIG_BACKUP_SUFFIX: &str = ".bak";
/// Memory URI prefix for in-memory layers.
pub const MEMORY_URI_PREFIX: &str = "memory://";
/// Location string for in-memory system layer.
pub const MEMORY_LOCATION_SYSTEM: &str = "memory://system";
/// Location string for in-memory user layer.
pub const MEMORY_LOCATION_USER: &str = "memory://user";
/// Location string for in-memory workspace layer.
pub const MEMORY_LOCATION_WORKSPACE: &str = "memory://workspace";
/// Location string for in-memory store error paths.
pub const MEMORY_STORE_ERROR_PATH: &str = "memory://store";
/// Error diagnostic message for poisoned store lock.
pub const MSG_RWLOCK_POISONED: &str = "memory config store lock poisoned";

/// Monotonic counter so concurrent writers in one process never share a temp file name.
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn cli_store_dir_override_slot() -> &'static RwLock<Option<PathBuf>> {
    static SLOT: std::sync::OnceLock<RwLock<Option<PathBuf>>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

/// Sets or clears the process-wide CLI `--store-dir` override consulted by [`resolve_shared_store_dir`].
pub fn set_cli_store_dir_override(dir: Option<PathBuf>) {
    let sanitized = dir.filter(|p| !p.as_os_str().is_empty());
    let mut guard = cli_store_dir_override_slot()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = sanitized;
}

/// Returns the active process-wide CLI `--store-dir` override, if set.
#[must_use]
pub fn cli_store_dir_override() -> Option<PathBuf> {
    cli_store_dir_override_slot()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Resolves the canonical shared persistent store directory across CLI and App.
///
/// Precedence:
/// 1. Explicit `explicit` directory if `Some` and non-empty.
/// 2. Process-wide CLI `--store-dir` override ([`cli_store_dir_override`]) if set and non-empty.
/// 3. [`FLM_STORE_DIR_ENV_VAR`] (`FLM_STORE_DIR`) environment variable if set and non-whitespace.
/// 4. [`XDG_DATA_HOME_VAR`] (`$XDG_DATA_HOME/ferrislm`) if set and non-whitespace.
/// 5. [`XDG_CONFIG_HOME_VAR`] (`$XDG_CONFIG_HOME/ferrislm`) if set and non-whitespace.
/// 6. Platform persistent store matching `store_dir.dart` (`~/.local/share/ferrislm` on Linux,
///    `~/Library/Application Support/ferrislm` on macOS, `%LOCALAPPDATA%\ferrislm` on Windows),
///    preserving an already-populated legacy `~/.config/ferrislm` only when the platform store is unpopulated.
#[must_use]
pub fn resolve_shared_store_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }
    let cli_override = cli_store_dir_override();
    let fallback_home = expand_tilde(Path::new("~"));
    let fallback_home_str =
        (fallback_home != Path::new("~")).then(|| fallback_home.to_string_lossy().into_owned());
    resolve_shared_store_dir_with_lookup(
        explicit,
        cli_override.as_deref(),
        fallback_home_str.as_deref(),
        has_populated_store_markers,
        |key| match env::var(key) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::trace!(error = %err, env = key, "environment variable unset during store dir resolution");
                None
            }
        },
    )
}

fn has_populated_store_markers(dir: &Path) -> bool {
    dir.join(CONFIG_FILE_NAME).is_file() || dir.join(STORE_DB_MARKER_FILE).is_file()
}

fn strip_trailing_seps(raw: &str) -> &str {
    let mut out = raw.trim();
    while out.len() > 1 && (out.ends_with('/') || out.ends_with('\\')) {
        out = out.get(..out.len() - 1).unwrap_or(out);
    }
    out
}

fn resolve_app_data_store_candidate<F>(
    #[cfg(target_os = "windows")] mut env_lookup: F,
    #[cfg(not(target_os = "windows"))] _env_lookup: F,
    home_opt: Option<&str>,
) -> Option<PathBuf>
where
    F: FnMut(&str) -> Option<String>,
{
    #[cfg(target_os = "windows")]
    {
        for var in [WINDOWS_LOCALAPPDATA_VAR, WINDOWS_APPDATA_VAR] {
            if let Some(val) = env_lookup(var) {
                let cleaned = strip_trailing_seps(&val);
                if !cleaned.is_empty() {
                    return Some(PathBuf::from(cleaned).join(SHARED_STORE_DIR_NAME));
                }
            }
        }
        if let Some(profile) =
            env_lookup(WINDOWS_USERPROFILE_VAR).or_else(|| home_opt.map(str::to_owned))
        {
            let cleaned = strip_trailing_seps(&profile);
            if !cleaned.is_empty() {
                return Some(PathBuf::from(cleaned).join(WINDOWS_APP_DATA_STORE_SUBDIR));
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let cleaned = strip_trailing_seps(home_opt?);
        (!cleaned.is_empty()).then(|| PathBuf::from(cleaned).join(MACOS_APP_DATA_STORE_SUBDIR))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let cleaned = strip_trailing_seps(home_opt?);
        (!cleaned.is_empty()).then(|| PathBuf::from(cleaned).join(DEFAULT_FALLBACK_STORE_SUBDIR))
    }
}

fn resolve_shared_store_dir_with_lookup<P, F>(
    explicit: Option<&Path>,
    cli_override: Option<&Path>,
    fallback_home: Option<&str>,
    is_populated_store: P,
    mut env_lookup: F,
) -> PathBuf
where
    P: Fn(&Path) -> bool,
    F: FnMut(&str) -> Option<String>,
{
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }
    if let Some(p) = cli_override
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }
    if let Some(val) = env_lookup(FLM_STORE_DIR_ENV_VAR) {
        let cleaned = strip_trailing_seps(&val);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned);
        }
    }
    if let Some(xdg_data) = env_lookup(XDG_DATA_HOME_VAR) {
        let cleaned = strip_trailing_seps(&xdg_data);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned).join(SHARED_STORE_DIR_NAME);
        }
    }
    if let Some(xdg_cfg) = env_lookup(XDG_CONFIG_HOME_VAR) {
        let cleaned = strip_trailing_seps(&xdg_cfg);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned).join(SHARED_STORE_DIR_NAME);
        }
    }
    let resolved_home = env_lookup(HOME_ENV_VAR)
        .filter(|h| !h.trim().is_empty())
        .or_else(|| fallback_home.map(str::to_owned));
    let home_clean = resolved_home
        .as_deref()
        .map(strip_trailing_seps)
        .filter(|s| !s.is_empty());
    if let Some(app_store) = resolve_app_data_store_candidate(&mut env_lookup, home_clean) {
        if !is_populated_store(&app_store)
            && let Some(hc) = home_clean
        {
            let legacy_cfg_store = PathBuf::from(hc).join(LEGACY_CONFIG_STORE_SUBDIR);
            if is_populated_store(&legacy_cfg_store) {
                return legacy_cfg_store;
            }
        }
        return app_store;
    }
    PathBuf::from(DEFAULT_FALLBACK_STORE_SUBDIR)
}

/// One layer's TOML document together with a human-readable origin for provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerDocument {
    /// Raw TOML text.
    pub text: String,
    /// Origin shown in provenance (`~/.config/ferrislm/agent.toml`, `memory://user`, …).
    pub source: String,
}

/// Kind of backing storage, surfaced in Settings › Developer and `flm config show`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigStoreKind {
    /// Plain files on a POSIX/Windows filesystem.
    Filesystem,
    /// Process memory; nothing survives a restart.
    Memory,
}

/// Where one layer lives and whether the store accepts writes for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerLocation {
    /// Layer described.
    pub layer: ConfigLayer,
    /// Path or URI; `None` when the store has no document slot for this layer.
    pub location: Option<String>,
    /// Whether [`ConfigStore::write_atomic`] is accepted for this layer.
    pub writable: bool,
}

/// Self-description of a store, for provenance and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigStoreDescription {
    /// Backing storage kind.
    pub kind: ConfigStoreKind,
    /// One entry per file-backed layer (system, user, workspace).
    pub layers: Vec<LayerLocation>,
}

impl ConfigStoreDescription {
    /// Location string of `layer`, if the store has a slot for it.
    #[must_use]
    pub fn location_of(&self, layer: ConfigLayer) -> Option<&str> {
        self.layers
            .iter()
            .find(|entry| entry.layer == layer)
            .and_then(|entry| entry.location.as_deref())
    }

    /// User config location path string, if present.
    #[must_use]
    pub fn user_location(&self) -> Option<&str> {
        self.location_of(ConfigLayer::User)
    }

    /// Human-readable store summary (kind + user layer path/URI).
    #[must_use]
    pub fn describe(&self) -> String {
        if let Some(loc) = self.user_location() {
            format!("{:?} ({loc})", self.kind)
        } else {
            format!("{:?}", self.kind)
        }
    }
}

impl fmt::Display for ConfigStoreDescription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(loc) = self.location_of(ConfigLayer::User) {
            write!(f, "{loc}")
        } else {
            write!(f, "{:?}", self.kind)
        }
    }
}

impl PartialEq<str> for ConfigStoreDescription {
    fn eq(&self, other: &str) -> bool {
        self.location_of(ConfigLayer::User) == Some(other)
    }
}

impl PartialEq<&str> for ConfigStoreDescription {
    fn eq(&self, other: &&str) -> bool {
        self.location_of(ConfigLayer::User) == Some(*other)
    }
}

impl PartialEq<String> for ConfigStoreDescription {
    fn eq(&self, other: &String) -> bool {
        self.location_of(ConfigLayer::User) == Some(other.as_str())
    }
}

/// Durable storage for the file-backed precedence layers.
pub trait ConfigStore: fmt::Debug + Send + Sync {
    /// Returns the document of `layer`, or `None` when the layer has none.
    ///
    /// # Errors
    /// Returns [`ConfigError`] when the backend cannot be read or a legacy location must be
    /// migrated first.
    fn read(&self, layer: ConfigLayer) -> Result<Option<LayerDocument>, ConfigError>;

    /// Atomically replaces the document of `layer`; readers observe the old or the new text,
    /// never a torn file.
    ///
    /// # Errors
    /// Returns [`ConfigError::ReadOnlyLayer`] for layers the store does not accept writes for
    /// and [`ConfigError::Io`] when the backend fails.
    fn write_atomic(&self, layer: ConfigLayer, toml_text: &str) -> Result<(), ConfigError>;

    /// Describes the backend and its layer locations.
    fn describe(&self) -> ConfigStoreDescription;
}

/// Paths of the three file-backed layers; `None` disables a layer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LayerPaths {
    /// System-wide config (`/etc/ferrislm/agent.toml`).
    pub system: Option<PathBuf>,
    /// Per-user config (`$XDG_CONFIG_HOME/ferrislm/agent.toml`).
    pub user: Option<PathBuf>,
    /// Workspace-local override (`./agent.toml`).
    pub workspace: Option<PathBuf>,
}

impl LayerPaths {
    /// Standard host locations, placing the user layer inside [`resolve_shared_store_dir`].
    #[must_use]
    pub fn standard() -> Self {
        let user = resolve_shared_store_dir(None).join(CONFIG_FILE_NAME);
        Self {
            system: Some(PathBuf::from(DEFAULT_SYSTEM_CONFIG_PATH)),
            user: Some(user),
            workspace: Some(PathBuf::from(WORKSPACE_CONFIG_PATH)),
        }
    }

    /// Only a user file; system and workspace layers disabled (tests, embedders).
    #[must_use]
    pub const fn user_only(user: PathBuf) -> Self {
        Self {
            system: None,
            user: Some(user),
            workspace: None,
        }
    }

    const fn path_for(&self, layer: ConfigLayer) -> Option<&PathBuf> {
        match layer {
            ConfigLayer::System => self.system.as_ref(),
            ConfigLayer::User => self.user.as_ref(),
            ConfigLayer::Workspace => self.workspace.as_ref(),
            ConfigLayer::Default
            | ConfigLayer::Environment
            | ConfigLayer::CliFlag
            | ConfigLayer::ConversationOverride => None,
        }
    }
}

/// A pre-rebrand location that must be moved manually before the loader proceeds.
#[derive(Debug, Clone, Copy)]
struct LegacyLocation {
    layer: ConfigLayer,
    old_path: &'static str,
    mv_command: &'static str,
}

const LEGACY_LOCATIONS: &[LegacyLocation] = &[
    LegacyLocation {
        layer: ConfigLayer::System,
        old_path: LEGACY_EDGE0_SYSTEM_CONFIG_PATH,
        mv_command: "mv /etc/edge0 /etc/ferrislm",
    },
    LegacyLocation {
        layer: ConfigLayer::System,
        old_path: DEFAULT_LEGACY_SYSTEM_CONFIG_PATH,
        mv_command: "mv /etc/flm /etc/ferrislm",
    },
    LegacyLocation {
        layer: ConfigLayer::User,
        old_path: LEGACY_EDGE0_USER_CONFIG_PATH,
        mv_command: "mv ~/.config/edge0 ~/.config/ferrislm",
    },
    LegacyLocation {
        layer: ConfigLayer::User,
        old_path: DEFAULT_LEGACY_CONFIG_RELATIVE_PATH,
        mv_command: "mv ~/.config/flm ~/.config/ferrislm",
    },
];

const TILDE_SLASH_PREFIX: &str = "~/";
const TILDE_BACKSLASH_PREFIX: &str = r"~\";

fn resolve_legacy_user_path(raw_old_path: &str, home_dir: &Path) -> PathBuf {
    let rel = raw_old_path
        .strip_prefix(TILDE_SLASH_PREFIX)
        .or_else(|| raw_old_path.strip_prefix(TILDE_BACKSLASH_PREFIX))
        .unwrap_or(raw_old_path);
    home_dir.join(rel)
}

/// [`ConfigStore`] over plain files with atomic temp-file-and-rename writes and rotated backups.
#[derive(Debug, Clone)]
pub struct FsConfigStore {
    paths: LayerPaths,
}

impl FsConfigStore {
    /// Store over `paths`.
    #[must_use]
    pub const fn new(paths: LayerPaths) -> Self {
        Self { paths }
    }

    /// Store over [`LayerPaths::standard`].
    #[must_use]
    pub fn standard() -> Self {
        Self::new(LayerPaths::standard())
    }

    /// Path of `layer`, if enabled.
    #[must_use]
    pub fn path_for(&self, layer: ConfigLayer) -> Option<&Path> {
        self.paths.path_for(layer).map(PathBuf::as_path)
    }

    /// Fails loudly when a legacy config file exists while `primary` is absent (`L177.A.2`).
    ///
    /// Resolves user-layer legacy locations relative to `home_dir`.
    ///
    /// # Errors
    /// Returns [`ConfigError::LegacyPathFound`] when `primary` is absent and a pre-rebrand config
    /// file exists for `layer`.
    pub fn reject_legacy_with_home(
        layer: ConfigLayer,
        primary: &Path,
        home_dir: &Path,
    ) -> Result<(), ConfigError> {
        if primary.exists() {
            return Ok(());
        }
        for legacy in LEGACY_LOCATIONS.iter().filter(|entry| entry.layer == layer) {
            let old_path = if legacy.layer == ConfigLayer::User {
                resolve_legacy_user_path(legacy.old_path, home_dir)
            } else {
                PathBuf::from(legacy.old_path)
            };
            if old_path.exists() {
                return Err(ConfigError::LegacyPathFound {
                    old_path: old_path.display().to_string(),
                    new_path: primary.display().to_string(),
                    mv_command: legacy.mv_command.to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Fails loudly when a legacy file exists and the primary one does not (no dual read).
    fn reject_legacy(layer: ConfigLayer, primary: &Path) -> Result<(), ConfigError> {
        let home = expand_tilde(Path::new("~"));
        Self::reject_legacy_with_home(layer, primary, &home)
    }

    fn io_error(path: &Path, err: &std::io::Error) -> ConfigError {
        ConfigError::Io {
            path: path.to_path_buf(),
            message: err.to_string(),
        }
    }

    fn backup_path(target: &Path, index: u8) -> PathBuf {
        let mut name = target.as_os_str().to_owned();
        name.push(format!("{CONFIG_BACKUP_SUFFIX}.{index}"));
        PathBuf::from(name)
    }

    /// Shifts `agent.toml.bak.{1..N-1}` up by one and copies the current file to `.bak.1`.
    fn rotate_backups(target: &Path) -> Result<(), ConfigError> {
        if !target.exists() {
            return Ok(());
        }
        for index in (1..USER_CONFIG_BACKUP_COUNT).rev() {
            let from = Self::backup_path(target, index);
            if from.exists() {
                let to = Self::backup_path(target, index + 1);
                fs::rename(&from, &to).map_err(|err| Self::io_error(&from, &err))?;
            }
        }
        let newest = Self::backup_path(target, 1);
        let copied = fs::copy(target, &newest).map_err(|err| Self::io_error(&newest, &err))?;
        tracing::debug!(path = ?newest, bytes = copied, "rotated config backup");
        Ok(())
    }

    fn write_atomic_to(target: &Path, toml_text: &str) -> Result<(), ConfigError> {
        Self::rotate_backups(target)?;
        atomic_write_file(target, toml_text.as_bytes())
    }
}

/// Atomically writes `content` to `target` via a temporary sibling file, `fsync` (`sync_all`),
/// atomic `rename`, and parent directory `sync_all` (`L80.F.6`).
///
/// # Errors
/// Returns [`ConfigError::Io`] if creating the parent directory, writing/syncing the temp file,
/// or renaming to `target` fails.
pub fn atomic_write_file(target: &Path, content: &[u8]) -> Result<(), ConfigError> {
    let parent = target.parent().ok_or_else(|| ConfigError::Io {
        path: target.to_path_buf(),
        message: "target path has no parent directory".to_owned(),
    })?;
    fs::create_dir_all(parent).map_err(|err| FsConfigStore::io_error(parent, &err))?;

    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let mut temp_name = target.as_os_str().to_owned();
    temp_name.push(format!(
        "{CONFIG_TEMP_SUFFIX}.{}.{sequence}",
        std::process::id()
    ));
    let temp_path = PathBuf::from(temp_name);

    let write_outcome = (|| -> std::io::Result<()> {
        let mut file = fs::File::create(&temp_path)?;
        file.write_all(content)?;
        file.sync_all()
    })();
    if let Err(err) = write_outcome {
        let cleanup = fs::remove_file(&temp_path);
        if let Err(cleanup_err) = cleanup {
            tracing::warn!(path = ?temp_path, error = %cleanup_err, "temp file cleanup failed");
        }
        return Err(FsConfigStore::io_error(&temp_path, &err));
    }

    fs::rename(&temp_path, target).map_err(|err| FsConfigStore::io_error(target, &err))?;
    // Durability of the rename itself requires syncing the directory entry on POSIX.
    #[cfg(unix)]
    {
        let dir = fs::File::open(parent).map_err(|err| FsConfigStore::io_error(parent, &err))?;
        dir.sync_all()
            .map_err(|err| FsConfigStore::io_error(parent, &err))?;
    }
    Ok(())
}

impl ConfigStore for FsConfigStore {
    fn read(&self, layer: ConfigLayer) -> Result<Option<LayerDocument>, ConfigError> {
        let Some(path) = self.path_for(layer) else {
            return Ok(None);
        };
        Self::reject_legacy(layer, path)?;
        if !path.exists() {
            return Ok(None);
        }
        let text = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(utf8_err) if utf8_err.kind() == std::io::ErrorKind::InvalidData => {
                let raw_bytes = fs::read(path).map_err(|err| Self::io_error(path, &err))?;
                String::from_utf8_lossy(&raw_bytes).into_owned()
            }
            Err(err) => return Err(Self::io_error(path, &err)),
        };
        Ok(Some(LayerDocument {
            text,
            source: path.to_string_lossy().into_owned(),
        }))
    }

    fn write_atomic(&self, layer: ConfigLayer, toml_text: &str) -> Result<(), ConfigError> {
        if layer != ConfigLayer::User {
            return Err(ConfigError::ReadOnlyLayer { layer });
        }
        let target = self
            .path_for(layer)
            .ok_or(ConfigError::ReadOnlyLayer { layer })?;
        Self::write_atomic_to(target, toml_text)
    }

    fn describe(&self) -> ConfigStoreDescription {
        ConfigStoreDescription {
            kind: ConfigStoreKind::Filesystem,
            layers: [
                ConfigLayer::System,
                ConfigLayer::User,
                ConfigLayer::Workspace,
            ]
            .into_iter()
            .map(|layer| LayerLocation {
                layer,
                location: self
                    .path_for(layer)
                    .map(|path| path.to_string_lossy().into_owned()),
                writable: layer == ConfigLayer::User && self.path_for(layer).is_some(),
            })
            .collect(),
        }
    }
}

/// In-memory [`ConfigStore`] implementation for testing, embedders, and fallback environments.
///
/// Holds a thread-safe map from [`ConfigLayer`] to raw TOML document text. Writes to
/// [`ConfigLayer::User`] are accepted; writes to other layers return [`ConfigError::ReadOnlyLayer`].
#[derive(Debug, Default)]
pub struct MemoryConfigStore {
    documents: RwLock<HashMap<ConfigLayer, String>>,
}

impl MemoryConfigStore {
    /// Creates a new, empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-populates `layer` with `toml_text`.
    ///
    /// # Errors
    /// Returns [`ConfigError::Io`] if the internal lock is poisoned.
    pub fn insert(
        &self,
        layer: ConfigLayer,
        toml_text: impl Into<String>,
    ) -> Result<(), ConfigError> {
        self.documents
            .write()
            .map_err(|poison| ConfigError::Io {
                path: PathBuf::from(MEMORY_STORE_ERROR_PATH),
                message: format!("{MSG_RWLOCK_POISONED}: {poison}"),
            })?
            .insert(layer, toml_text.into());
        Ok(())
    }

    /// Builder helper to pre-populate `layer` with `toml_text`.
    ///
    /// # Errors
    /// Returns [`ConfigError::Io`] if the internal lock is poisoned.
    pub fn with_layer(
        self,
        layer: ConfigLayer,
        toml_text: impl Into<String>,
    ) -> Result<Self, ConfigError> {
        self.insert(layer, toml_text)?;
        Ok(self)
    }
}

impl ConfigStore for MemoryConfigStore {
    fn read(&self, layer: ConfigLayer) -> Result<Option<LayerDocument>, ConfigError> {
        let map = self.documents.read().map_err(|poison| ConfigError::Io {
            path: PathBuf::from(MEMORY_STORE_ERROR_PATH),
            message: format!("{MSG_RWLOCK_POISONED}: {poison}"),
        })?;
        Ok(map.get(&layer).map(|text| LayerDocument {
            text: text.clone(),
            source: match layer {
                ConfigLayer::System => MEMORY_LOCATION_SYSTEM.to_owned(),
                ConfigLayer::User => MEMORY_LOCATION_USER.to_owned(),
                ConfigLayer::Workspace => MEMORY_LOCATION_WORKSPACE.to_owned(),
                _ => format!("{MEMORY_URI_PREFIX}{layer:?}").to_lowercase(),
            },
        }))
    }

    fn write_atomic(&self, layer: ConfigLayer, toml_text: &str) -> Result<(), ConfigError> {
        if layer != ConfigLayer::User {
            return Err(ConfigError::ReadOnlyLayer { layer });
        }
        self.documents
            .write()
            .map_err(|poison| ConfigError::Io {
                path: PathBuf::from(MEMORY_STORE_ERROR_PATH),
                message: format!("{MSG_RWLOCK_POISONED}: {poison}"),
            })?
            .insert(layer, toml_text.to_owned());
        Ok(())
    }

    fn describe(&self) -> ConfigStoreDescription {
        ConfigStoreDescription {
            kind: ConfigStoreKind::Memory,
            layers: [
                ConfigLayer::System,
                ConfigLayer::User,
                ConfigLayer::Workspace,
            ]
            .into_iter()
            .map(|layer| {
                let location = match layer {
                    ConfigLayer::System => Some(MEMORY_LOCATION_SYSTEM.to_owned()),
                    ConfigLayer::User => Some(MEMORY_LOCATION_USER.to_owned()),
                    ConfigLayer::Workspace => Some(MEMORY_LOCATION_WORKSPACE.to_owned()),
                    _ => None,
                };
                LayerLocation {
                    layer,
                    location,
                    writable: layer == ConfigLayer::User,
                }
            })
            .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_store(dir: &Path) -> FsConfigStore {
        FsConfigStore::new(LayerPaths::user_only(dir.join("agent.toml")))
    }

    #[test]
    fn absent_layers_read_as_none_and_reject_writes() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = user_store(temp.path());
        assert_eq!(store.read(ConfigLayer::User).expect("read"), None);
        assert_eq!(store.read(ConfigLayer::System).expect("read"), None);
        assert!(matches!(
            store.write_atomic(ConfigLayer::Workspace, ""),
            Err(ConfigError::ReadOnlyLayer {
                layer: ConfigLayer::Workspace
            })
        ));
        let description = store.describe();
        assert_eq!(description.kind, ConfigStoreKind::Filesystem);
        assert!(description.location_of(ConfigLayer::User).is_some());
        assert_eq!(description.location_of(ConfigLayer::System), None);
    }

    #[test]
    fn write_then_read_round_trips_and_rotates_backups() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = user_store(temp.path());
        let target = temp.path().join("agent.toml");
        for generation in 0..=USER_CONFIG_BACKUP_COUNT {
            let text = format!("schema_version = {generation}\n");
            store.write_atomic(ConfigLayer::User, &text).expect("write");
            let read = store
                .read(ConfigLayer::User)
                .expect("read")
                .expect("present");
            assert_eq!(read.text, text);
            assert_eq!(read.source, target.to_string_lossy());
        }
        for index in 1..=USER_CONFIG_BACKUP_COUNT {
            let backup = FsConfigStore::backup_path(&target, index);
            let expected_generation = USER_CONFIG_BACKUP_COUNT - index;
            assert_eq!(
                fs::read_to_string(&backup).expect("backup"),
                format!("schema_version = {expected_generation}\n"),
                "{}",
                backup.display()
            );
        }
        let overflow = FsConfigStore::backup_path(&target, USER_CONFIG_BACKUP_COUNT + 1);
        assert!(
            !overflow.exists(),
            "rotation must cap at the configured count"
        );
        let leftovers: Vec<_> = fs::read_dir(temp.path())
            .expect("read_dir")
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(CONFIG_TEMP_SUFFIX)
            })
            .collect();
        assert!(leftovers.is_empty(), "temp files must not survive a write");
    }

    #[test]
    fn failed_write_leaves_previous_document_intact() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = user_store(temp.path());
        store
            .write_atomic(ConfigLayer::User, "schema_version = 1\n")
            .expect("first write");
        // Turn the parent directory read-only so the temp file cannot be created.
        let dir = temp.path();
        let original = fs::metadata(dir).expect("metadata").permissions();
        let mut read_only = original.clone();
        read_only.set_readonly(true);
        fs::set_permissions(dir, read_only).expect("chmod");
        let outcome = store.write_atomic(ConfigLayer::User, "schema_version = 2\n");
        fs::set_permissions(dir, original).expect("restore chmod");
        if outcome.is_ok() {
            // Running as a superuser bypasses the permission bits; nothing to assert.
            return;
        }
        assert_eq!(
            store
                .read(ConfigLayer::User)
                .expect("read")
                .expect("present")
                .text,
            "schema_version = 1\n"
        );
    }

    #[test]
    fn standard_paths_follow_xdg_and_schema_constants() {
        let paths = LayerPaths::standard();
        assert_eq!(
            paths.system.as_deref(),
            Some(Path::new(DEFAULT_SYSTEM_CONFIG_PATH))
        );
        assert_eq!(
            paths.workspace.as_deref(),
            Some(Path::new(WORKSPACE_CONFIG_PATH))
        );
        let user = paths.user.expect("user path");
        assert!(
            user.ends_with(XDG_CONFIG_RELATIVE_PATH),
            "{}",
            user.display()
        );
    }

    #[test]
    fn memory_config_store_read_write_and_isolation() {
        let store = MemoryConfigStore::new()
            .with_layer(ConfigLayer::System, "schema_version = 1\n")
            .expect("with_layer");

        assert_eq!(
            store
                .read(ConfigLayer::System)
                .expect("read")
                .expect("layer")
                .text,
            "schema_version = 1\n"
        );
        assert_eq!(store.read(ConfigLayer::User).expect("read"), None);

        // Writing to user layer succeeds
        store
            .write_atomic(ConfigLayer::User, "schema_version = 2\n")
            .expect("write user");
        assert_eq!(
            store
                .read(ConfigLayer::User)
                .expect("read")
                .expect("layer")
                .text,
            "schema_version = 2\n"
        );

        // Writing to non-user layer fails with ReadOnlyLayer
        let err = store
            .write_atomic(ConfigLayer::System, "schema_version = 3\n")
            .expect_err("system is read-only");
        assert_eq!(
            err,
            ConfigError::ReadOnlyLayer {
                layer: ConfigLayer::System
            }
        );

        // Describe surfaces Memory kind and correct locations
        let desc = store.describe();
        assert_eq!(desc.kind, ConfigStoreKind::Memory);
        assert_eq!(
            desc.location_of(ConfigLayer::User),
            Some(MEMORY_LOCATION_USER)
        );
        assert_eq!(
            desc.location_of(ConfigLayer::System),
            Some(MEMORY_LOCATION_SYSTEM)
        );
    }

    const TEST_IGNORED_HOME_DIR: &str = "/tmp/flm-test-home/ignored";
    const TEST_SYNTHETIC_HOME_DIR: &str = "/tmp/flm-test-home/bob";

    #[test]
    fn test_resolve_shared_store_dir_precedence() {
        let explicit = Path::new("/tmp/explicit-flm-store");
        assert_eq!(
            resolve_shared_store_dir(Some(explicit)),
            PathBuf::from("/tmp/explicit-flm-store")
        );

        let no_markers = |_p: &Path| false;

        // CLI --store-dir override wins when explicit argument is empty/None
        let from_cli = resolve_shared_store_dir_with_lookup(
            Some(Path::new("")),
            Some(Path::new("/tmp/cli-flm-store")),
            Some(TEST_IGNORED_HOME_DIR),
            no_markers,
            |k| (k == FLM_STORE_DIR_ENV_VAR).then(|| "/tmp/env-flm-store".to_owned()),
        );
        assert_eq!(from_cli, PathBuf::from("/tmp/cli-flm-store"));

        // Empty explicit & CLI override falls through to FLM_STORE_DIR
        let from_env = resolve_shared_store_dir_with_lookup(
            Some(Path::new("")),
            None,
            Some(TEST_IGNORED_HOME_DIR),
            no_markers,
            |k| (k == FLM_STORE_DIR_ENV_VAR).then(|| " /tmp/env-flm-store/ ".to_owned()),
        );
        assert_eq!(from_env, PathBuf::from("/tmp/env-flm-store"));

        // XDG_DATA_HOME resolves to <XDG_DATA_HOME>/ferrislm matching store_dir.dart
        let from_xdg_data =
            resolve_shared_store_dir_with_lookup(None, None, None, no_markers, |k| match k {
                FLM_STORE_DIR_ENV_VAR => Some("   ".to_owned()),
                XDG_DATA_HOME_VAR => Some("/xdg/data/".to_owned()),
                XDG_CONFIG_HOME_VAR => Some("/xdg/cfg/".to_owned()),
                _ => None,
            });
        assert_eq!(from_xdg_data, PathBuf::from("/xdg/data/ferrislm"));

        // XDG_CONFIG_HOME resolves to <XDG_CONFIG_HOME>/ferrislm when XDG_DATA_HOME is unset
        let from_xdg_cfg =
            resolve_shared_store_dir_with_lookup(None, None, None, no_markers, |k| {
                (k == XDG_CONFIG_HOME_VAR).then(|| "/xdg/cfg/".to_owned())
            });
        assert_eq!(from_xdg_cfg, PathBuf::from("/xdg/cfg/ferrislm"));

        // LayerPaths::standard().user always equals <resolve_shared_store_dir(None)>/agent.toml
        assert_eq!(
            LayerPaths::standard().user,
            Some(resolve_shared_store_dir(None).join(CONFIG_FILE_NAME))
        );

        let relative_fallback =
            resolve_shared_store_dir_with_lookup(None, None, None, no_markers, |_key| None);
        assert_eq!(
            relative_fallback,
            PathBuf::from(DEFAULT_FALLBACK_STORE_SUBDIR)
        );
    }

    #[test]
    fn test_resolve_shared_store_dir_cross_os_home_and_legacy_fallback() {
        let home_env = |k: &str| (k == HOME_ENV_VAR).then(|| TEST_SYNTHETIC_HOME_DIR.to_owned());
        let resolved = resolve_shared_store_dir_with_lookup(None, None, None, |_p| false, home_env);
        #[cfg(target_os = "windows")]
        let expected_fresh =
            PathBuf::from(TEST_SYNTHETIC_HOME_DIR).join(WINDOWS_APP_DATA_STORE_SUBDIR);
        #[cfg(target_os = "macos")]
        let expected_fresh =
            PathBuf::from(TEST_SYNTHETIC_HOME_DIR).join(MACOS_APP_DATA_STORE_SUBDIR);
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        let expected_fresh =
            PathBuf::from(TEST_SYNTHETIC_HOME_DIR).join(DEFAULT_FALLBACK_STORE_SUBDIR);
        assert_eq!(resolved, expected_fresh);

        let expected_legacy =
            PathBuf::from(TEST_SYNTHETIC_HOME_DIR).join(LEGACY_CONFIG_STORE_SUBDIR);
        let preserved = resolve_shared_store_dir_with_lookup(
            None,
            None,
            None,
            |p| p == expected_legacy,
            home_env,
        );
        assert_eq!(preserved, expected_legacy);
    }
}
