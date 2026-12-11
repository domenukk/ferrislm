#![forbid(unsafe_code)]
//! Thin FFI glue for embedded server configuration, Unix socket path resolution, and background task spawning (`L181.A`).

use std::path::PathBuf;

use flm_chat::ChatError;
#[flutter_rust_bridge::frb(ignore)]
pub use flm_serve::embedded::{
    build_advertised_urls_for_interfaces, build_connection_env_snippets, parse_named_api_key_specs,
};
use flm_serve::{
    NamedApiKey, ServeConfig,
    backend::axum::Router,
    embedded::{build_embedded_serve_config_for_peers, run_embedded_listeners},
};
use tokio::sync::watch;

use super::{EmbeddedServerConfigDto, active_placement_config};
use crate::names::TARGET_FLM_FFI;

/// Builds the [`ServeConfig`] for the embedded server (`L84.A.8`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `named_api_keys` is empty.
#[flutter_rust_bridge::frb(ignore)]
pub fn build_embedded_serve_config(
    config: &EmbeddedServerConfigDto,
    named_api_keys: Vec<NamedApiKey>,
    unix_socket_path: Option<PathBuf>,
) -> Result<ServeConfig, ChatError> {
    build_embedded_serve_config_for_peers(
        (
            &config.host,
            config.port,
            config.unix_socket_trust_local_user,
        ),
        &config.cors_origins,
        named_api_keys,
        unix_socket_path,
        active_placement_config(),
    )
}

pub(super) fn resolve_embedded_unix_socket_path(
    config: &EmbeddedServerConfigDto,
) -> Option<PathBuf> {
    if !config.enable_unix_socket || !cfg!(unix) {
        return None;
    }
    if let Some(explicit_path) = &config.unix_socket_path {
        let path = PathBuf::from(explicit_path);
        if path.extension().and_then(|e| e.to_str()) == Some("sock") {
            return Some(path);
        }
        return Some(flm_serve::resolve_safe_unix_socket_path(&path));
    }
    match crate::state::get_app() {
        Ok(app) => Some(flm_serve::resolve_safe_unix_socket_path(app.store_dir())),
        Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                error = %err,
                "get_app unavailable when resolving unix socket path; skipping implicit unix socket bind"
            );
            None
        }
    }
}

pub(super) async fn resolve_embedded_model_id(config: &EmbeddedServerConfigDto) -> String {
    match config.model_id.clone() {
        Some(explicit_model) if !explicit_model.trim().is_empty() => explicit_model,
        _ => match crate::state::get_app() {
            Ok(app) => app
                .selected_model()
                .await
                .unwrap_or_else(|| crate::names::DEFAULT_EMBEDDED_MODEL_ID.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "get_app unavailable when resolving embedded server model_id; using default");
                crate::names::DEFAULT_EMBEDDED_MODEL_ID.to_owned()
            }
        },
    }
}

pub(super) fn spawn_embedded_server_listeners(
    std_tcp: std::net::TcpListener,
    #[cfg(unix)] std_unix: Option<std::os::unix::net::UnixListener>,
    router: Router,
    shutdown_rx: watch::Receiver<bool>,
) {
    crate::state::spawn_bg_task(async move {
        let Ok(tokio_tcp) = tokio::net::TcpListener::from_std(std_tcp) else {
            tracing::error!(target: TARGET_FLM_FFI, "failed to convert std TcpListener to tokio");
            return;
        };
        #[cfg(unix)]
        let tokio_unix = std_unix.and_then(|u| match tokio::net::UnixListener::from_std(u) {
            Ok(l) => Some(l),
            Err(err) => {
                tracing::error!(target: TARGET_FLM_FFI, "failed to convert std UnixListener to tokio: {err}");
                None
            }
        });
        run_embedded_listeners(
            tokio_tcp,
            #[cfg(unix)]
            tokio_unix,
            router,
            shutdown_rx,
        )
        .await;
    });
}
