#![forbid(unsafe_code)]
//! Portable `.flmstate` state bundle export and cross-device import API entrypoints (`L73.F.1`, `L73.F.2`).

pub use flm_chat::{
    ChatError,
    db_recovery::DeepStorageRecoverySummary,
    state_bundle::{StateExportOptions, StateImportPolicy, StateImportSummary},
};

use crate::state::{get_app, run_boundary_async};

/// Exports the complete 6-domain application state into a portable `.flmstate` archive with
/// optional `n`-day trajectory windowing (`L73.F.1`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or state export fails.
pub async fn export_app_state_bundle(options: StateExportOptions) -> Result<Vec<u8>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.export_state_bundle(options).await
    })
    .await
}

/// Exports the portable `.flmstate` archive bytes using primitive option flags (`L168.A.2`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or state export fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn export_state_bundle_bytes(
    trajectory_days: Option<u32>,
    include_attachments: bool,
    include_box_vfs_workspace: bool,
    include_secrets: bool,
) -> Result<Vec<u8>, ChatError> {
    export_app_state_bundle(StateExportOptions {
        trajectory_days,
        include_attachments,
        include_box_vfs_workspace,
        include_secrets,
    })
    .await
}

/// Imports a portable `.flmstate` archive (`bytes`) into the running `ChatApp` under `policy` (`L73.F.2`).
///
/// Supports `ReplaceAll` or `MergeKeepNewer`, normalizing cross-device paths and re-arming timers and
/// mid-stream generation checkpoints. Automatically falls back to section and binary
/// carving salvage if the `.flmstate` archive was truncated or damaged on copy.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or zero records could be salvaged.
pub async fn import_app_state_bundle(
    bytes: Vec<u8>,
    policy: StateImportPolicy,
) -> Result<StateImportSummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.import_state_bundle(&bytes, policy).await
    })
    .await
}

/// Imports a portable `.flmstate` archive (`bytes`) using a wire policy identifier (`"ReplaceAll"` or `"MergeKeepNewer"`) (`L168.A.2`).
///
/// # Errors
/// Returns [`ChatError`] if `policy` is unrecognized, the app is uninitialized, or zero records could be salvaged.
#[flutter_rust_bridge::frb(ignore)]
pub async fn import_state_bundle_bytes(
    bytes: Vec<u8>,
    policy: String,
) -> Result<StateImportSummary, ChatError> {
    let resolved_policy = match policy.trim() {
        "ReplaceAll" | "replace_all" | "replaceAll" => StateImportPolicy::ReplaceAll,
        "MergeKeepNewer" | "merge_keep_newer" | "mergeKeepNewer" => {
            StateImportPolicy::MergeKeepNewer
        }
        other => {
            return Err(ChatError::InvalidArgument {
                reason: format!("Unknown StateImportPolicy: {other}"),
            });
        }
    };
    import_app_state_bundle(bytes, resolved_policy).await
}

/// Scans `store_dir` (and optional `extra_file`) to salvage and merge all recoverable storage and configs.
///
/// Inspects quarantined `.corrupt*` files, `.bak*` backups, `trajectories_journal.jsonl`, or damaged
/// `.flmstate` / `agent.toml` files, carving and merging all recoverable trajectories, events,
/// checkpoints, drafts, and configs.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or committing recovered records fails.
pub async fn recover_app_storage_and_configs(
    extra_file: Option<String>,
) -> Result<DeepStorageRecoverySummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let extra = extra_file.as_deref().map(std::path::Path::new);
        app.recover_all_storage_and_configs(extra).await
    })
    .await
}

/// JSON-serialized state bundle / recovery RPC request tunneled over FFI.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum StateBundleRpcRequest {
    /// Export `.flmstate` bytes.
    Export {
        /// Export options.
        options: StateExportOptions,
    },
    /// Import `.flmstate` bytes under conflict policy.
    Import {
        /// Archive bytes.
        bytes: Vec<u8>,
        /// Conflict resolution policy.
        policy: StateImportPolicy,
    },
    /// Deep storage and config recovery scan.
    Recover {
        /// Optional external `.flmstate` or `agent.toml` file path.
        extra_file: Option<String>,
    },
}

/// Executes a [`StateBundleRpcRequest`] encoded as JSON and returns the JSON response.
///
/// # Errors
/// Returns an error string if the request JSON is invalid, the app is uninitialized, or the operation fails.
pub fn handle_state_bundle_rpc_json(payload: &str) -> Result<String, String> {
    let req: StateBundleRpcRequest =
        serde_json::from_str(payload).map_err(|e| format!("invalid StateBundleRpcRequest: {e}"))?;
    crate::domain_ffi::run_domain_rpc_async(async move {
        match req {
            StateBundleRpcRequest::Export { options } => {
                #[derive(serde::Serialize)]
                struct StateBundleExportBytesWire {
                    bytes: Vec<u8>,
                }

                let bytes = export_app_state_bundle(options)
                    .await
                    .map_err(|e| e.to_string())?;
                serde_json::to_string(&StateBundleExportBytesWire { bytes })
                    .map_err(|e| e.to_string())
            }
            StateBundleRpcRequest::Import { bytes, policy } => {
                let summary = import_app_state_bundle(bytes, policy)
                    .await
                    .map_err(|e| e.to_string())?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            StateBundleRpcRequest::Recover { extra_file } => {
                let summary = recover_app_storage_and_configs(extra_file)
                    .await
                    .map_err(|e| e.to_string())?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
        }
    })
}
