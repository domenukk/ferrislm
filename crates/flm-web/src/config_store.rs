//! [`OpfsConfigStore`]: Origin Private File System configuration storage for `flm-web`
//! (`docs/design/persistence_and_resume.md` §2.2, TODO L69.B.2).
//!
//! Stores user configuration at `config/agent.toml` inside OPFS.
//! Changes survive across browser page reloads.
//! Boot-time query parameter `?theme=` acts as an ephemeral override without overwriting
//! persistent storage unless explicitly requested by the user.

use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

use flm_config::{
    ConfigError, ConfigLayer, ConfigStore, ConfigStoreDescription, ConfigStoreKind, LayerDocument,
    LayerLocation,
};

#[cfg(target_arch = "wasm32")]
use crate::error::WebError;
use crate::{error::Result as WebResult, opfs_handle::OpfsSyncHandle};

/// Default file path of the user configuration in OPFS.
pub const DEFAULT_CONFIG_PATH: &str = "config/agent.toml";

/// Default URI of the OPFS user configuration surfaced in provenance and Settings › Developer.
pub const DEFAULT_CONFIG_LOCATION: &str = "opfs://config/agent.toml";

/// Suffix appended to the configuration path for atomic staging writes.
pub const CONFIG_TEMP_SUFFIX: &str = ".tmp";

/// Query parameter name carrying the boot-time theme override (`?theme=...`).
pub const THEME_QUERY_PARAM: &str = "theme";

/// Wire key carrying a serialized [`flm_config::ConfigPatch`] JSON object over `config_apply_key_values` (`L181.D`).
pub const CONFIG_PATCH_WIRE_KEY: &str = "config_patch";

/// Wire key carrying a serialized [`Vec<flm_config::ConfigPatch>`] JSON array over `config_apply_key_values` (`L181.D`).
pub const CONFIG_PATCH_BATCH_WIRE_KEY: &str = "config_patch_batch";

const LEGACY_REMOTE_0_ENDPOINT_KEY: &str = "backends.remote.0.endpoint";
const CANONICAL_REMOTE_ENDPOINT_KEY: &str = "backends.remote.endpoint";
const LEGACY_REMOTE_0_DEFAULT_MODEL_KEY: &str = "backends.remote.0.default_model";
const CANONICAL_REMOTE_DEFAULT_MODEL_KEY: &str = "backends.remote.default_model";
const LEGACY_REMOTE_0_PROVIDER_KEY: &str = "backends.remote.0.provider";
const CANONICAL_REMOTE_PROVIDER_KEY: &str = "backends.remote.provider";

/// Diagnostic message when an internal lock is poisoned.
const MSG_LOCK_POISONED: &str = "OPFS config store lock poisoned";

/// Durable [`ConfigStore`] implementation for web browsers backed by OPFS.
#[derive(Debug, Clone)]
pub struct OpfsConfigStore {
    path: String,
    location: String,
    boot_theme_override: Option<String>,
    handle: Option<Arc<RwLock<OpfsSyncHandle>>>,
}

impl OpfsConfigStore {
    /// Opens the default OPFS user configuration store at [`DEFAULT_CONFIG_PATH`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the OPFS handle cannot be opened or created.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open() -> Result<Self, ConfigError> {
        Self::open_at_path(DEFAULT_CONFIG_PATH).await
    }

    /// Opens the OPFS configuration store at `path`.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the OPFS handle cannot be opened or created.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open_at_path(path: &str) -> Result<Self, ConfigError> {
        let location = format!("opfs://{path}");
        let handle = open_opfs_config_handle(path, true)
            .await
            .map_err(|err| ConfigError::Io {
                path: PathBuf::from(path),
                message: format!("Failed to open OPFS config file: {err}"),
            })?;
        let boot_theme_override = Self::detect_window_theme_override();
        Ok(Self {
            path: path.to_owned(),
            location,
            boot_theme_override,
            handle: Some(Arc::new(RwLock::new(handle))),
        })
    }

    /// Creates a store instance wrapping an existing [`OpfsSyncHandle`].
    #[must_use]
    pub fn from_handle(path: impl Into<String>, handle: OpfsSyncHandle) -> Self {
        let path = path.into();
        let location = format!("opfs://{path}");
        Self {
            path,
            location,
            boot_theme_override: None,
            handle: Some(Arc::new(RwLock::new(handle))),
        }
    }

    /// Creates an in-memory mock store for testing without browser OPFS.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if registering the initial TOML document fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_mock(initial_toml: Option<&str>) -> Result<Self, ConfigError> {
        Self::new_mock_at_path(DEFAULT_CONFIG_PATH, initial_toml)
    }

    /// Creates an in-memory mock store at a custom path.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if registering the initial TOML document fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_mock_at_path(path: &str, initial_toml: Option<&str>) -> Result<Self, ConfigError> {
        let location = format!("opfs://{path}");
        if let Some(text) = initial_toml {
            crate::opfs_handle::register_mock_file(path, text.as_bytes().to_vec());
        }
        let initial_bytes = initial_toml.map_or_else(Vec::new, |t| t.as_bytes().to_vec());
        let handle = OpfsSyncHandle::new_mock(initial_bytes);
        Ok(Self {
            path: path.to_owned(),
            location,
            boot_theme_override: None,
            handle: Some(Arc::new(RwLock::new(handle))),
        })
    }

    /// Configures an explicit boot-time theme override (e.g. from `?theme=...`).
    #[must_use]
    pub fn with_boot_theme_override(mut self, theme: Option<String>) -> Self {
        self.boot_theme_override = theme;
        self
    }

    /// Returns the active boot-time theme override, if any.
    #[must_use]
    pub fn boot_theme_override(&self) -> Option<&str> {
        self.boot_theme_override.as_deref()
    }

    /// Parses a single Web Worker `(key, value)` config RPC entry into a [`flm_config::ConfigPatch`].
    ///
    /// Supports structured [`flm_config::ConfigPatch`] JSON payloads (`"config_patch"`,
    /// `"config_patch_batch"`) as well as dot-separated key-value pairs (`L181.D`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] when `key` or `value` fails schema or domain validation.
    pub fn parse_worker_config_entry(
        key: &str,
        value: serde_json::Value,
    ) -> Result<flm_config::ConfigPatch, ConfigError> {
        let trimmed = key.trim();
        if trimmed == CONFIG_PATCH_WIRE_KEY {
            return flm_config::patch::decode_config_patch_json_value(value);
        }
        if trimmed == CONFIG_PATCH_BATCH_WIRE_KEY {
            let arr = value.as_array().ok_or_else(|| ConfigError::InvalidValue {
                key: CONFIG_PATCH_BATCH_WIRE_KEY.to_owned(),
                value: value.to_string(),
                expected: "valid ConfigPatch JSON array".to_owned(),
            })?;
            let mut batch = Vec::with_capacity(arr.len());
            for item in arr {
                batch.push(flm_config::patch::decode_config_patch_json_value(
                    item.clone(),
                )?);
            }
            return Ok(flm_config::ConfigPatch::Batch(batch));
        }
        if let Some(extra) = Self::parse_extended_worker_dot_key(trimmed, &value)? {
            return Ok(extra);
        }
        let normalized_key = match trimmed {
            LEGACY_REMOTE_0_ENDPOINT_KEY => CANONICAL_REMOTE_ENDPOINT_KEY,
            LEGACY_REMOTE_0_DEFAULT_MODEL_KEY => CANONICAL_REMOTE_DEFAULT_MODEL_KEY,
            LEGACY_REMOTE_0_PROVIDER_KEY => CANONICAL_REMOTE_PROVIDER_KEY,
            other => other,
        };
        if (normalized_key == CANONICAL_REMOTE_DEFAULT_MODEL_KEY
            || normalized_key == CANONICAL_REMOTE_PROVIDER_KEY)
            && value.as_str().is_some_and(|s| s.trim().is_empty())
        {
            return flm_config::ConfigPatch::from_key_value(
                normalized_key,
                serde_json::Value::Null,
            );
        }
        flm_config::ConfigPatch::from_key_value(normalized_key, value)
    }

    fn parse_extended_worker_dot_key(
        key: &str,
        value: &serde_json::Value,
    ) -> Result<Option<flm_config::ConfigPatch>, ConfigError> {
        match key {
            "mcp.server_exposure_scope" => {
                let raw = value
                    .as_str()
                    .ok_or_else(|| Self::invalid_worker_val(key, value, "scope string"))?;
                let scope = flm_config::mcp::McpServerExposureScope::parse_scope(raw)
                    .ok_or_else(|| Self::invalid_worker_val(key, value, "valid MCP scope"))?;
                return Ok(Some(flm_config::ConfigPatch::McpServerExposureScope(scope)));
            }
            "mcp.server_auth_token" => {
                let tok = if value.is_null() {
                    None
                } else {
                    let s = value.as_str().ok_or_else(|| {
                        Self::invalid_worker_val(key, value, "auth token string or null")
                    })?;
                    let clean = s.trim();
                    (!clean.is_empty()).then(|| clean.to_owned())
                };
                return Ok(Some(flm_config::ConfigPatch::McpServerAuthToken(tok)));
            }
            "mcp.servers" => {
                let json_str = if let Some(s) = value.as_str() {
                    s.to_owned()
                } else {
                    serde_json::to_string(value).map_err(|err| {
                        Self::invalid_worker_val(key, value, &format!("valid mcp.json ({err})"))
                    })?
                };
                return Ok(Some(flm_config::ConfigPatch::ImportMcpJson(json_str)));
            }
            "shell.command_patterns" => {
                let patterns: Vec<String> =
                    serde_json::from_value(value.clone()).map_err(|err| {
                        Self::invalid_worker_val(key, value, &format!("string array ({err})"))
                    })?;
                return Ok(Some(flm_config::ConfigPatch::ShellCommandPatterns(
                    patterns,
                )));
            }
            "filesystem.allowlist.files" => {
                let files: Vec<String> = serde_json::from_value(value.clone()).map_err(|err| {
                    Self::invalid_worker_val(key, value, &format!("string array ({err})"))
                })?;
                return Ok(Some(flm_config::ConfigPatch::PolicyAllowlistFiles(files)));
            }
            "filesystem.allowlist.directories" => {
                let dirs: Vec<String> = serde_json::from_value(value.clone()).map_err(|err| {
                    Self::invalid_worker_val(key, value, &format!("string array ({err})"))
                })?;
                return Ok(Some(flm_config::ConfigPatch::PolicyAllowlistDirectories(
                    dirs,
                )));
            }
            "network.allow_lan_access" => {
                let allow = value
                    .as_bool()
                    .ok_or_else(|| Self::invalid_worker_val(key, value, "boolean"))?;
                return Ok(Some(flm_config::ConfigPatch::SandboxAllowLan(allow)));
            }
            "model_tiers.remove_remote_model" => {
                let id = value
                    .as_str()
                    .ok_or_else(|| Self::invalid_worker_val(key, value, "remote model id string"))?
                    .trim()
                    .to_owned();
                return Ok(Some(flm_config::ConfigPatch::RemoveRemoteCatalogueModel {
                    id,
                }));
            }
            _ => {}
        }
        if let Some(tool) = key.strip_prefix("policy.tool_overrides.") {
            let decision = Self::parse_worker_decision(key, value)?;
            return Ok(Some(flm_config::ConfigPatch::PolicyToolOverride {
                tool: tool.to_owned(),
                decision,
            }));
        }
        if let Some(class_name) = key.strip_prefix("policy.")
            && matches!(
                class_name,
                "pure" | "read_local" | "write_local" | "network" | "dangerous"
            )
        {
            let decision = Self::parse_worker_decision(key, value)?;
            return Ok(Some(flm_config::ConfigPatch::PolicyClassDecision {
                class_name: class_name.to_owned(),
                decision,
            }));
        }
        Ok(None)
    }

    fn parse_worker_decision(
        key: &str,
        value: &serde_json::Value,
    ) -> Result<flm_config::Decision, ConfigError> {
        let raw = value
            .as_str()
            .ok_or_else(|| Self::invalid_worker_val(key, value, "decision string"))?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "approve" | "allow" => Ok(flm_config::Decision::Approve),
            "ask_user" | "ask" => Ok(flm_config::Decision::AskUser),
            "deny" | "block" => Ok(flm_config::Decision::Deny),
            _ => Err(Self::invalid_worker_val(
                key,
                value,
                "approve, ask_user, or deny",
            )),
        }
    }

    fn invalid_worker_val(key: &str, value: &serde_json::Value, expected: &str) -> ConfigError {
        ConfigError::InvalidValue {
            key: key.to_owned(),
            value: value.to_string(),
            expected: expected.to_owned(),
        }
    }

    /// Parses a URL query string for `?theme=<mode>`.
    #[must_use]
    pub fn parse_theme_query_param(query: &str) -> Option<String> {
        let trimmed = query.trim_start_matches('?');
        for part in trimmed.split('&') {
            let mut kv = part.splitn(2, '=');
            if let (Some(k), Some(v)) = (kv.next(), kv.next())
                && k == THEME_QUERY_PARAM
                && !v.is_empty()
            {
                return Some(v.to_ascii_lowercase());
            }
        }
        None
    }

    /// Detects `?theme=` from the current browser window's location query, if available.
    #[must_use]
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(
            clippy::missing_const_for_fn,
            reason = "uses web_sys::window() on wasm32"
        )
    )]
    pub fn detect_window_theme_override() -> Option<String> {
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(window) = web_sys::window() {
                match window.location().search() {
                    Ok(search) => return Self::parse_theme_query_param(&search),
                    Err(err) => {
                        tracing::warn!(?err, "failed to query window location search");
                    }
                }
            }
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            None
        }
    }

    /// Performs an asynchronous atomic write by staging to a `.tmp` file and renaming.
    ///
    /// # Errors
    /// Returns [`ConfigError`] on OPFS I/O failure.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn write_atomic_async(&self, toml_text: &str) -> Result<(), ConfigError> {
        let temp_path = format!("{}{CONFIG_TEMP_SUFFIX}", self.path);
        let temp_handle = open_opfs_config_handle(&temp_path, true)
            .await
            .map_err(|e| ConfigError::Io {
                path: PathBuf::from(&temp_path),
                message: e.to_string(),
            })?;
        temp_handle.truncate(0).map_err(|e| ConfigError::Io {
            path: PathBuf::from(&temp_path),
            message: e.to_string(),
        })?;
        temp_handle
            .write_all_at(0, toml_text.as_bytes())
            .map_err(|e| ConfigError::Io {
                path: PathBuf::from(&temp_path),
                message: e.to_string(),
            })?;
        temp_handle.flush().map_err(|e| ConfigError::Io {
            path: PathBuf::from(&temp_path),
            message: e.to_string(),
        })?;
        temp_handle.close();

        #[cfg(target_arch = "wasm32")]
        {
            if let Some(handle_lock) = &self.handle {
                let guard = handle_lock.write().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("{MSG_LOCK_POISONED}: {e}"),
                })?;
                guard.close();
            }
            crate::opfs_handle::rename_opfs_file(&temp_path, &self.path)
                .await
                .map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Atomic rename failed: {e}"),
                })?;
            let new_handle = open_opfs_config_handle(&self.path, false)
                .await
                .map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Reopening config handle failed: {e}"),
                })?;
            if let Some(handle_lock) = &self.handle {
                let mut guard = handle_lock.write().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("{MSG_LOCK_POISONED}: {e}"),
                })?;
                *guard = new_handle;
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::opfs_handle::rename_mock_file(&temp_path, &self.path).map_err(|e| {
                ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Mock rename failed: {e}"),
                }
            })?;
            if let Some(handle_lock) = &self.handle {
                let guard = handle_lock.write().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("{MSG_LOCK_POISONED}: {e}"),
                })?;
                guard.truncate(0).map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: e.to_string(),
                })?;
                guard
                    .write_all_at(0, toml_text.as_bytes())
                    .map_err(|e| ConfigError::Io {
                        path: PathBuf::from(&self.path),
                        message: e.to_string(),
                    })?;
                guard.flush().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: e.to_string(),
                })?;
            }
        }

        Ok(())
    }
}

impl ConfigStore for OpfsConfigStore {
    fn read(&self, layer: ConfigLayer) -> Result<Option<LayerDocument>, ConfigError> {
        if layer != ConfigLayer::User {
            return Ok(None);
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(storage) =
                crate::opfs_handle::mock_registry::lookup(&self.path).map_err(|e| {
                    ConfigError::Io {
                        path: PathBuf::from(&self.path),
                        message: e.to_string(),
                    }
                })?
            {
                let raw_bytes = {
                    let guard = storage.read().map_err(|e| ConfigError::Io {
                        path: PathBuf::from(&self.path),
                        message: format!("{MSG_LOCK_POISONED}: {e}"),
                    })?;
                    if guard.is_empty() {
                        return Ok(None);
                    }
                    guard.clone()
                };
                let text = String::from_utf8(raw_bytes).map_err(|e| ConfigError::TomlParse {
                    file: Some(self.location.clone()),
                    message: format!("Invalid UTF-8 in configuration: {e}"),
                })?;
                return Ok(Some(LayerDocument {
                    text,
                    source: self.location.clone(),
                }));
            }
        }

        if let Some(handle_lock) = &self.handle {
            let (buf, read_count) = {
                let handle = handle_lock.read().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("{MSG_LOCK_POISONED}: {e}"),
                })?;
                let size = handle.get_size().map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: e.to_string(),
                })?;
                if size == 0 {
                    return Ok(None);
                }
                let size_usize = usize::try_from(size).map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Config file size exceeds usize: {e}"),
                })?;
                let mut buf = vec![0u8; size_usize];
                let read_count = handle.read_at(0, &mut buf).map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: e.to_string(),
                })?;
                drop(handle);
                (buf, read_count)
            };
            let slice = buf.get(..read_count).ok_or_else(|| ConfigError::Io {
                path: PathBuf::from(&self.path),
                message: "Buffer slice error during read".to_owned(),
            })?;
            let text = String::from_utf8(slice.to_vec()).map_err(|e| ConfigError::TomlParse {
                file: Some(self.location.clone()),
                message: format!("Invalid UTF-8 in configuration: {e}"),
            })?;
            return Ok(Some(LayerDocument {
                text,
                source: self.location.clone(),
            }));
        }

        Ok(None)
    }

    fn write_atomic(&self, layer: ConfigLayer, toml_text: &str) -> Result<(), ConfigError> {
        if layer != ConfigLayer::User {
            return Err(ConfigError::ReadOnlyLayer { layer });
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let temp_path = format!("{}{CONFIG_TEMP_SUFFIX}", self.path);
            crate::opfs_handle::register_mock_file(&temp_path, toml_text.as_bytes().to_vec());
            crate::opfs_handle::rename_mock_file(&temp_path, &self.path).map_err(|e| {
                ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Failed mock rename to target: {e}"),
                }
            })?;
        }

        if let Some(handle_lock) = &self.handle {
            let handle = handle_lock.write().map_err(|e| ConfigError::Io {
                path: PathBuf::from(&self.path),
                message: format!("{MSG_LOCK_POISONED}: {e}"),
            })?;
            handle.truncate(0).map_err(|e| ConfigError::Io {
                path: PathBuf::from(&self.path),
                message: format!("Failed to truncate config handle: {e}"),
            })?;
            handle
                .write_all_at(0, toml_text.as_bytes())
                .map_err(|e| ConfigError::Io {
                    path: PathBuf::from(&self.path),
                    message: format!("Failed to write config handle: {e}"),
                })?;
            handle.flush().map_err(|e| ConfigError::Io {
                path: PathBuf::from(&self.path),
                message: format!("Failed to flush config handle: {e}"),
            })?;
        }

        Ok(())
    }

    fn describe(&self) -> ConfigStoreDescription {
        ConfigStoreDescription {
            kind: ConfigStoreKind::Filesystem,
            layers: vec![
                LayerLocation {
                    layer: ConfigLayer::System,
                    location: None,
                    writable: false,
                },
                LayerLocation {
                    layer: ConfigLayer::User,
                    location: Some(self.location.clone()),
                    writable: true,
                },
                LayerLocation {
                    layer: ConfigLayer::Workspace,
                    location: None,
                    writable: false,
                },
            ],
        }
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn open_opfs_config_handle(path: &str, create: bool) -> WebResult<OpfsSyncHandle> {
    #[cfg(target_arch = "wasm32")]
    {
        open_opfs_path_wasm(path, create).await
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::opfs_handle::open_opfs_file(path, create).await
    }
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn open_opfs_path_wasm(path: &str, create: bool) -> WebResult<OpfsSyncHandle> {
    use wasm_bindgen::JsCast;

    let root = get_root_directory().await?;
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    let Some((&file_name, dir_segments)) = parts.split_last() else {
        return Err(WebError::Opfs("OPFS path must not be empty".to_owned()));
    };

    let mut current_dir = root;
    for &dir_segment in dir_segments {
        let dir_opts = web_sys::FileSystemGetDirectoryOptions::new();
        dir_opts.set_create(create);
        let dir_promise = current_dir.get_directory_handle_with_options(dir_segment, &dir_opts);
        let dir_val = wasm_bindgen_futures::JsFuture::from(dir_promise)
            .await
            .map_err(|e| {
                WebError::Opfs(format!(
                    "Failed to get directory handle for '{dir_segment}': {e:?}"
                ))
            })?;
        current_dir = dir_val
            .dyn_into()
            .map_err(|e| WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {e:?}")))?;
    }

    let file_opts = web_sys::FileSystemGetFileOptions::new();
    file_opts.set_create(create);
    let file_promise = current_dir.get_file_handle_with_options(file_name, &file_opts);
    let file_val = wasm_bindgen_futures::JsFuture::from(file_promise)
        .await
        .map_err(|e| {
            WebError::Opfs(format!(
                "Failed to get file handle for '{file_name}': {e:?}"
            ))
        })?;
    let file_handle: web_sys::FileSystemFileHandle = file_val
        .dyn_into()
        .map_err(|e| WebError::Opfs(format!("Expected FileSystemFileHandle: {e:?}")))?;

    let sync_promise = file_handle.create_sync_access_handle();
    let sync_val = wasm_bindgen_futures::JsFuture::from(sync_promise)
        .await
        .map_err(|e| WebError::Opfs(format!("create_sync_access_handle failed: {e:?}")))?;
    let sync_handle: web_sys::FileSystemSyncAccessHandle = sync_val
        .dyn_into()
        .map_err(|e| WebError::Opfs(format!("Expected FileSystemSyncAccessHandle: {e:?}")))?;

    Ok(OpfsSyncHandle::from_web_handle(sync_handle))
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn get_root_directory() -> WebResult<web_sys::FileSystemDirectoryHandle> {
    use wasm_bindgen::JsCast;

    let storage = if let Some(window) = web_sys::window() {
        window.navigator().storage()
    } else {
        let global = js_sys::global();
        match global.dyn_into::<web_sys::WorkerGlobalScope>() {
            Ok(worker) => worker.navigator().storage(),
            Err(err) => {
                return Err(WebError::Capability(format!(
                    "Neither Window nor WorkerGlobalScope available for OPFS: {err:?}"
                )));
            }
        }
    };

    if storage.is_undefined() || storage.is_null() {
        return Err(WebError::Capability(
            "navigator.storage (OPFS) is unavailable in non-secure HTTP contexts (requires HTTPS or localhost)".to_owned(),
        ));
    }

    let promise = storage.get_directory();
    let dir_val = wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|e| WebError::Opfs(format!("navigator.storage.getDirectory failed: {e:?}")))?;

    dir_val
        .dyn_into()
        .map_err(|e| WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {e:?}")))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn test_mock_roundtrip_and_describe() {
        let _lock = crate::opfs_handle::lock_mock_test();
        crate::opfs_handle::clear_mock_files();

        let store = OpfsConfigStore::new_mock(None).expect("new_mock");
        assert_eq!(store.read(ConfigLayer::User).expect("read initial"), None);
        assert_eq!(store.read(ConfigLayer::System).expect("system read"), None);

        let desc = store.describe();
        assert_eq!(desc.kind, ConfigStoreKind::Filesystem);
        assert_eq!(
            desc.location_of(ConfigLayer::User),
            Some(DEFAULT_CONFIG_LOCATION)
        );
        assert_eq!(desc.location_of(ConfigLayer::System), None);

        let test_toml = "schema_version = 1\n[ext]\n\"ui.theme_mode\" = \"lights_out\"\n";
        store
            .write_atomic(ConfigLayer::User, test_toml)
            .expect("write_atomic");

        let doc = store
            .read(ConfigLayer::User)
            .expect("read")
            .expect("document present");
        assert_eq!(doc.text, test_toml);
        assert_eq!(doc.source, DEFAULT_CONFIG_LOCATION);

        // System layer is read-only
        let err = store
            .write_atomic(ConfigLayer::System, test_toml)
            .expect_err("system write should fail");
        assert_eq!(
            err,
            ConfigError::ReadOnlyLayer {
                layer: ConfigLayer::System
            }
        );
    }

    #[test]
    fn test_theme_query_param_parsing_and_isolation() {
        let query = "?theme=dark&other=val";
        assert_eq!(
            OpfsConfigStore::parse_theme_query_param(query),
            Some("dark".to_owned())
        );

        let no_theme = "?foo=bar";
        assert_eq!(OpfsConfigStore::parse_theme_query_param(no_theme), None);

        // Verify boot theme override does not overwrite persistent OPFS file
        let _lock = crate::opfs_handle::lock_mock_test();
        crate::opfs_handle::clear_mock_files();

        let initial_toml = "schema_version = 1\n[ext]\n\"ui.theme_mode\" = \"light\"\n";
        let store = OpfsConfigStore::new_mock(Some(initial_toml))
            .expect("new_mock")
            .with_boot_theme_override(Some("lights_out".to_owned()));

        assert_eq!(store.boot_theme_override(), Some("lights_out"));
        // Persistent read remains "light"
        let doc = store
            .read(ConfigLayer::User)
            .expect("read")
            .expect("document present");
        assert_eq!(doc.text, initial_toml);
    }

    #[test]
    fn test_l181d_opfs_config_store_full_typed_patch_persistence_across_reload() {
        let _lock = crate::opfs_handle::lock_mock_test();
        crate::opfs_handle::clear_mock_files();

        let store_page_1 = OpfsConfigStore::new_mock(Some("schema_version = 1\n")).expect("store1");
        let engine_page_1 = flm_config::HotReloadConfigEngine::new(
            flm_config::ConfigLoader::with_store(Arc::new(store_page_1)),
        )
        .expect("engine1");

        let raw_entries: Vec<(String, serde_json::Value)> = serde_json::from_str(
            r#"[
                ["ui.theme_mode", "lights_out"],
                ["backends.remote.0.endpoint", "https://api.openai.com/v1"],
                ["backends.remote.0.provider", "openai"],
                ["backends.remote.0.default_model", "gpt-4.1"],
                ["config_patch", {"kind": "policy_class_decision", "class_name": "write_local", "decision": "approve"}],
                ["config_patch", {"kind": "sandbox_allow_lan", "allow_lan": true}],
                ["config_patch", {"kind": "scheduling_limits", "quantum_tokens": 96, "interactive_weight": 6, "background_weight": 2, "bulk_weight": 1, "max_concurrent_runs": 4}],
                ["config_patch", {"kind": "keybindings", "vim_mode": true, "leader_key": ","}],
                ["config_patch", {"kind": "model_tier_slot_active", "slot": "small", "model_id": "qwen3.5-4b"}],
                ["config_patch", {"kind": "subagent_role_tier", "role": "coder", "slot": "large"}],
                ["config_patch", {"kind": "local_model_path", "value": "/models/edge0-8b"}]
            ]"#,
        )
        .expect("valid test JSON");

        let mut patches = Vec::with_capacity(raw_entries.len());
        for (k, v) in raw_entries {
            patches.push(
                OpfsConfigStore::parse_worker_config_entry(&k, v)
                    .expect("parse_worker_config_entry must accept all settings & policy patches"),
            );
        }
        let applied = engine_page_1
            .apply_patches(&patches)
            .expect("apply_patches to OpfsConfigStore");
        assert!(applied.config.network.allow_lan_access);
        assert!(applied.config.keybindings.vim_mode);

        // Simulate full browser reload with a brand-new OpfsConfigStore reading persisted OPFS bytes
        let reloaded_doc = crate::opfs_handle::mock_registry::lookup(DEFAULT_CONFIG_PATH)
            .expect("lookup mock OPFS")
            .expect("persisted OPFS bytes must exist");
        let persisted_toml =
            String::from_utf8(reloaded_doc.read().expect("read guard").clone()).expect("utf8");
        let store_page_2 = OpfsConfigStore::new_mock(Some(&persisted_toml)).expect("store2");
        let engine_page_2 = flm_config::HotReloadConfigEngine::new(
            flm_config::ConfigLoader::with_store(Arc::new(store_page_2)),
        )
        .expect("engine2");
        let reloaded = engine_page_2.current_snapshot().config;

        assert_eq!(
            reloaded.get_key_value("ui.theme_mode").expect("theme"),
            Some(serde_json::Value::String("lights_out".to_owned()))
        );
        assert_eq!(reloaded.backends.remote.len(), 1);
        assert_eq!(
            reloaded.backends.remote[0].endpoint,
            "https://api.openai.com/v1"
        );
        assert_eq!(
            reloaded.backends.remote[0].default_model.as_deref(),
            Some("gpt-4.1")
        );
        assert_eq!(reloaded.policy.write_local, flm_config::Decision::Approve);
        assert!(reloaded.network.allow_lan_access);
        assert_eq!(reloaded.scheduling.quantum_tokens, 96);
        assert_eq!(reloaded.scheduling.max_concurrent_runs, Some(4));
        assert!(reloaded.keybindings.vim_mode);
        assert_eq!(reloaded.keybindings.leader_key, ",");
        assert_eq!(
            reloaded
                .model_tiers
                .active
                .get(flm_config::ModelTierSlot::Small),
            Some("qwen3.5-4b")
        );
        assert_eq!(
            reloaded.model_tiers.subagent_tier_for_role("coder"),
            flm_config::ModelTierSlot::Large
        );
        assert_eq!(
            reloaded.backends.local.model_path.as_deref(),
            Some("/models/edge0-8b")
        );
    }
}
