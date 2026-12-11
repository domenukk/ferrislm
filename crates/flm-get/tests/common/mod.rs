//! Shared helpers for the `flm-get` integration tests.

use flm_get::HubClientConfig;

/// Client configuration that ignores `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT` and
/// the offline switches of the process environment, so every test talks only to its in-process
/// fixture server and never to a real hub (`L84.D.5`).
pub(crate) fn hermetic_config() -> HubClientConfig {
    HubClientConfig {
        auth_token: None,
        endpoint_override: None,
        offline: false,
        ..HubClientConfig::default()
    }
}
