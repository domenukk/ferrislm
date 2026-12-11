#![forbid(unsafe_code)]
//! Shared On-Disk Store & `.flmstate` Bundle CLI Commands (`flm state export|import`, `L73.G.1`, `L73.G.2`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::{Args, Subcommand, ValueEnum};
use flm_chat::{
    ChatApp, ChatConfig, HeadlessNoopBackend, StateExportOptions, StateImportPolicy,
    StateImportSummary,
};
use flm_common::{Error, Result};
use flm_config::{ConfigLoader, HotReloadConfigEngine, LayerPaths};

/// Environment variable overriding the unified CLI + Flutter App store directory (`L73.G.1`).
pub const ENV_FLM_STORE_DIR: &str = "FLM_STORE_DIR";

/// Default store subdirectory under user config when `FLM_STORE_DIR` is unset.
pub const DEFAULT_STORE_SUBDIR: &str = "ferrislm";

/// Default local models directory in the workspace.
pub const DEFAULT_MODELS_SUBDIR: &str = "models";

/// Import conflict resolution policy flag (`--policy replace|merge`).
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliStateImportPolicy {
    /// Replace all existing state in `store_dir` (`StateImportPolicy::ReplaceAll`).
    Replace,
    /// Merge keeping newer records (`StateImportPolicy::MergeKeepNewer`).
    #[default]
    Merge,
}

impl From<CliStateImportPolicy> for StateImportPolicy {
    fn from(value: CliStateImportPolicy) -> Self {
        match value {
            CliStateImportPolicy::Replace => Self::ReplaceAll,
            CliStateImportPolicy::Merge => Self::MergeKeepNewer,
        }
    }
}

/// CLI arguments for `flm state` (`L73.G.2`).
#[derive(Args, Debug, Clone)]
pub struct StateCliArgs {
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
    /// State subcommand (`export` or `import`).
    #[command(subcommand)]
    pub command: StateSubcommand,
}

/// Subcommands for `flm state` (`L73.G.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum StateSubcommand {
    /// Export a portable `.flmstate` archive across all 6 persistence domains (`L73.F.1`, `L73.G.2`).
    Export {
        /// Rolling trajectory window in days (`0` = config/tasks only, omit for all history).
        #[arg(long)]
        days: Option<u32>,
        /// Omit content-addressed media attachment blobs from the bundle.
        #[arg(long)]
        no_attachments: bool,
        /// Output file path (`.flmstate`).
        #[arg(short = 'o', long = "output")]
        output: PathBuf,
    },
    /// Import a portable `.flmstate` archive into the shared store (`L73.F.2`, `L73.G.2`).
    Import {
        /// Input `.flmstate` archive path.
        file: PathBuf,
        /// Conflict resolution policy (`replace` or `merge`).
        #[arg(long, value_enum, default_value_t = CliStateImportPolicy::Merge)]
        policy: CliStateImportPolicy,
    },
    /// Carve and salvage all recoverable trajectories, events, checkpoints, drafts, and configs
    /// from `.corrupt*` / `.bak*` files, recovery journals, or an optional broken file path.
    Recover {
        /// Optional path to a broken `.redb`, `.flmstate`, or `agent.toml` file to salvage.
        file: Option<PathBuf>,
    },
}

/// Resolves the unified on-disk `store_dir` shared by `flm-cli` and the Flutter App (`L73.G.1`).
///
/// Delegates directly to [`flm_config::resolve_shared_store_dir`].
#[must_use]
pub fn resolve_shared_store_dir(explicit_dir: Option<&Path>) -> PathBuf {
    flm_config::resolve_shared_store_dir(explicit_dir)
}

/// Options controlling config layering, backend attachment, and local model mounting when
/// opening a shared [`ChatApp`] via [`open_shared_chat_app_with_options`].
#[derive(Default)]
pub struct SharedChatAppOptions {
    /// Explicit user-layer `agent.toml` path; defaults to `<store_dir>/agent.toml` when `None`.
    pub user_config_path: Option<PathBuf>,
    /// Optional workspace root directory whose `agent.toml` / `agent.local.toml` layers are
    /// loaded above the user layer (`None` keeps isolated user-only config).
    pub workdir: Option<PathBuf>,
    /// Optional pre-resolved effective [`flm_config::FlmConfig`] with CLI overrides applied.
    pub effective_config: Option<flm_config::FlmConfig>,
    /// Optional explicit `--orchestrator-mode` CLI override taking strict precedence over `agent.toml`.
    pub orchestrator_mode_override: Option<flm_config::OrchestratorSubagentMode>,
    /// Optional live [`flm_agent::InferenceBackend`] to attach instead of [`HeadlessNoopBackend`].
    pub backend: Option<Arc<dyn flm_agent::InferenceBackend>>,
    /// Optional [`flm_chat::app::LocalModelMounter`] for on-demand local model mounting.
    pub local_model_mounter: Option<Arc<dyn flm_chat::app::LocalModelMounter>>,
}

impl std::fmt::Debug for SharedChatAppOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedChatAppOptions")
            .field("user_config_path", &self.user_config_path)
            .field("workdir", &self.workdir)
            .field("has_effective_config", &self.effective_config.is_some())
            .field(
                "orchestrator_mode_override",
                &self.orchestrator_mode_override,
            )
            .field(
                "backend_model_id",
                &self.backend.as_ref().map(|b| b.model_id()),
            )
            .field(
                "has_local_model_mounter",
                &self.local_model_mounter.is_some(),
            )
            .finish()
    }
}

/// Opens a [`ChatApp`] backed by `<store_dir>/trajectories.redb` with explicit config layering,
/// effective CLI overrides, inference backend, and optional local model mounter.
///
/// # Errors
/// Returns an error if the store directory, config service, or `trajectories.redb` cannot be opened.
pub async fn open_shared_chat_app_with_options(
    store_dir: &Path,
    options: SharedChatAppOptions,
) -> Result<(ChatApp, HotReloadConfigEngine)> {
    std::fs::create_dir_all(store_dir).map_err(Error::Io)?;
    let explicit_user_cfg = options.user_config_path.is_some();
    let user_cfg_path = options
        .user_config_path
        .unwrap_or_else(|| store_dir.join(super::DEFAULT_AGENT_TOML_FILENAME));
    let workdir = options.workdir;
    let build_loader = || {
        if let Some(ref wd) = workdir {
            let mut paths = LayerPaths::standard();
            paths.user = Some(user_cfg_path.clone());
            paths.workspace = Some(wd.join(super::DEFAULT_AGENT_TOML_FILENAME));
            ConfigLoader::from_layer_paths(paths).with_workdir(wd.clone())
        } else {
            ConfigLoader::from_layer_paths(LayerPaths::user_only(user_cfg_path.clone()))
        }
    };
    let hot_reload = HotReloadConfigEngine::new(build_loader()).map_err(|e| {
        Error::Io(std::io::Error::other(format!(
            "failed to initialize HotReloadConfigEngine: {e}"
        )))
    })?;
    if !explicit_user_cfg && !user_cfg_path.exists() {
        std::fs::write(&user_cfg_path, hot_reload.active_toml()).map_err(Error::Io)?;
    }
    let config_service = Arc::new(flm_chat::ConfigService::new(build_loader()).map_err(|e| {
        Error::Io(std::io::Error::other(format!(
            "failed to initialize ConfigService: {e}"
        )))
    })?);

    let mut cfg = ChatConfig::new(store_dir.to_path_buf()).with_config_service(config_service);
    if let Some(ref wd) = workdir {
        cfg = cfg.with_workdir(wd.clone());
    }
    let candidate_models_dir = workdir
        .as_deref()
        .map(|wd| wd.join(DEFAULT_MODELS_SUBDIR))
        .filter(|p| p.is_dir())
        .or_else(|| {
            let cwd_models = PathBuf::from(DEFAULT_MODELS_SUBDIR);
            cwd_models.is_dir().then_some(cwd_models)
        })
        .or_else(|| {
            user_cfg_path
                .parent()
                .map(|parent| parent.join(DEFAULT_MODELS_SUBDIR))
                .filter(|p| p.is_dir())
        });
    if let Some(models_dir) = candidate_models_dir {
        cfg.models_dir = Some(models_dir);
    }

    let mut effective_agent_cfg = options
        .effective_config
        .unwrap_or_else(|| hot_reload.current_snapshot().config);
    if let Some(mode) = options.orchestrator_mode_override {
        effective_agent_cfg.model_tiers.orchestrator_subagent_mode = mode;
    }
    cfg.agent_config = effective_agent_cfg;
    cfg = cfg.with_orchestrator_mode_override(options.orchestrator_mode_override);

    let has_live_backend = options.backend.is_some();
    let backend: Arc<dyn flm_agent::InferenceBackend> = options
        .backend
        .unwrap_or_else(|| Arc::new(HeadlessNoopBackend::new()));
    let mounted_model_id = has_live_backend.then(|| backend.model_id().to_owned());
    let app = ChatApp::open(cfg, backend)
        .await
        .map_err(|e| Error::Io(std::io::Error::other(format!("ChatApp::open failed: {e}"))))?;
    if let Some(mounter) = options.local_model_mounter {
        app.set_local_model_mounter(Some(mounter));
    }
    if let Some(model_id) = mounted_model_id
        && !model_id.trim().is_empty()
    {
        app.set_model_status(&model_id, flm_chat::ModelStatus::Ready, None)
            .await;
    }
    Ok((app, hot_reload))
}

/// Opens a zero-weight [`ChatApp`] backed by `<store_dir>/trajectories.redb` and `<store_dir>/agent.toml`,
/// plus a [`HotReloadConfigEngine`] watching `agent.toml` (`L73.G.1`).
///
/// # Errors
/// Returns an error if the store directory or `trajectories.redb` cannot be opened.
pub async fn open_shared_chat_app(store_dir: &Path) -> Result<(ChatApp, HotReloadConfigEngine)> {
    open_shared_chat_app_with_options(store_dir, SharedChatAppOptions::default()).await
}

const STATUS_EXPORTED: &str = "exported";

#[derive(Debug, serde::Serialize)]
struct StateExportReportJson<'a> {
    status: &'static str,
    output_path: &'a Path,
    bytes_written: usize,
    days: Option<u32>,
}

/// Executes `flm state export|import` against `store_dir` and returns formatted output (`L73.G.2`).
///
/// # Errors
/// Returns an error if reading/writing the `.flmstate` file or store fails.
pub async fn execute_state_command(
    store_dir: &Path,
    command: &StateSubcommand,
    json_output: bool,
) -> Result<String> {
    let (app, _hot_reload) = Box::pin(open_shared_chat_app(store_dir)).await?;
    match command {
        StateSubcommand::Export {
            days,
            no_attachments,
            output,
        } => {
            let options = StateExportOptions {
                trajectory_days: *days,
                include_attachments: !*no_attachments,
                include_box_vfs_workspace: true,
                include_secrets: false,
            };
            let bytes = app.export_state_bundle(options).await.map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "export_state_bundle failed: {e}"
                )))
            })?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(Error::Io)?;
            }
            std::fs::write(output, &bytes).map_err(Error::Io)?;
            if json_output {
                serde_json::to_string_pretty(&StateExportReportJson {
                    status: STATUS_EXPORTED,
                    output_path: output,
                    bytes_written: bytes.len(),
                    days: *days,
                })
                .map_err(Error::Json)
            } else {
                Ok(format!(
                    "Exported {} bytes to {}",
                    bytes.len(),
                    output.display()
                ))
            }
        }
        StateSubcommand::Import { file, policy } => {
            let bytes = std::fs::read(file).map_err(Error::Io)?;
            let summary: StateImportSummary = app
                .import_state_bundle(&bytes, (*policy).into())
                .await
                .map_err(|e| {
                    Error::Io(std::io::Error::other(format!(
                        "import_state_bundle failed: {e}"
                    )))
                })?;
            if json_output {
                serde_json::to_string_pretty(&summary).map_err(Error::Json)
            } else {
                Ok(format!(
                    "Imported state from {} (conversations={}, timers={}, grants={})",
                    file.display(),
                    summary.conversations_imported,
                    summary.timers_rearmed,
                    summary.permission_grants_loaded
                ))
            }
        }
        StateSubcommand::Recover { file } => {
            let summary = app
                .recover_all_storage_and_configs(file.as_deref())
                .await
                .map_err(|e| {
                    Error::Io(std::io::Error::other(format!(
                        "recover_all_storage_and_configs failed: {e}"
                    )))
                })?;
            if json_output {
                serde_json::to_string_pretty(&summary).map_err(Error::Json)
            } else {
                Ok(format!(
                    "Recovered {} conversations ({} messages, {} events, {} checkpoints, {} config keys salvaged across {} inspected files)",
                    summary.conversations_recovered,
                    summary.messages_recovered,
                    summary.events_recovered,
                    summary.checkpoints_recovered,
                    summary.config_keys_salvaged.len(),
                    summary.inspected_files.len(),
                ))
            }
        }
    }
}

/// Entrypoint invoked by `flm state` (`L73.G.2`).
///
/// # Errors
/// Returns an error if `execute_state_command` fails.
pub async fn run_state_cmd(args: StateCliArgs, json_output: bool) -> Result<()> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let out = Box::pin(execute_state_command(
        &store_dir,
        &args.command,
        json_output,
    ))
    .await?;
    if json_output || !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{out}"));
    }
    Ok(())
}
