#![forbid(unsafe_code)]
//! Dynamic configuration service coordinating persistence, hot-reload, and frontend notifications.

use flm_config::{
    ConfigError, ConfigLoader, ConfigOverviewSnapshot, ConfigPatch, HotReloadConfigEngine,
};
use tokio::sync::broadcast;

/// Default broadcast buffer capacity for configuration update subscribers.
pub const DEFAULT_CONFIG_BROADCAST_CAPACITY: usize = 32;

/// Thread-safe configuration service providing snapshot access, patch mutation,
/// and reactive change notifications.
#[derive(Debug, Clone)]
pub struct ConfigService {
    loader: ConfigLoader,
    hot_reload: HotReloadConfigEngine,
}

impl ConfigService {
    /// Creates a new `ConfigService` backed by the given [`ConfigLoader`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the initial configuration resolution fails.
    pub fn new(loader: ConfigLoader) -> Result<Self, ConfigError> {
        let hot_reload = HotReloadConfigEngine::new(loader.clone())?;
        Ok(Self::from_parts(loader, hot_reload))
    }

    /// Creates a `ConfigService` with explicit loader and pre-initialized `hot_reload` engine.
    #[must_use]
    pub const fn from_parts(loader: ConfigLoader, hot_reload: HotReloadConfigEngine) -> Self {
        Self { loader, hot_reload }
    }

    /// Accesses the underlying [`ConfigLoader`].
    #[must_use]
    pub const fn loader(&self) -> &ConfigLoader {
        &self.loader
    }

    /// Accesses the underlying [`HotReloadConfigEngine`].
    #[must_use]
    pub const fn hot_reload(&self) -> &HotReloadConfigEngine {
        &self.hot_reload
    }

    /// Returns the current active [`ConfigOverviewSnapshot`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if snapshot retrieval fails.
    pub fn snapshot(&self) -> Result<ConfigOverviewSnapshot, ConfigError> {
        Ok(self.hot_reload.current_snapshot())
    }

    /// Applies a [`ConfigPatch`] to the configuration, updates the active snapshot,
    /// and broadcasts the new snapshot to all subscribers.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the patch is rejected or persistence fails.
    pub async fn apply(&self, patch: ConfigPatch) -> Result<ConfigOverviewSnapshot, ConfigError> {
        let new_snapshot = self.hot_reload.apply_patch(&patch)?;
        tokio::task::yield_now().await;
        Ok(new_snapshot)
    }

    /// Reloads the configuration from the underlying store if the user layer was modified externally
    /// (e.g., via `flm config set` in a separate terminal), broadcasting the updated snapshot.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if reading or validating the updated store fails.
    pub fn reload_from_disk_if_changed(
        &self,
    ) -> Result<Option<ConfigOverviewSnapshot>, ConfigError> {
        self.hot_reload.reload_from_disk_if_changed()
    }

    /// Persists an `[a] Always allow prefix` approval rule into `[permissions.<tool>]` in the
    /// user `agent.toml` and immediately broadcasts the hot-reloaded snapshot (`L132.B.1`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if validation or persistence fails.
    pub fn persist_always_allow_prefix(
        &self,
        tool_name: &str,
        prefix_or_pattern: &str,
    ) -> Result<flm_config::HotReloadOutcome, ConfigError> {
        self.hot_reload
            .persist_always_allow_prefix(tool_name, prefix_or_pattern)
    }

    /// Subscribes to real-time configuration snapshot updates.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<ConfigOverviewSnapshot> {
        self.hot_reload.subscribe()
    }
}
