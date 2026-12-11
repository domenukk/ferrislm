//! Shared CLI bootstrap helpers for `flm chat`, `flm agent`, and `flm run` (`L181.A`).
//!
//! Centralizes working-directory + `ConfigLoader` resolution, local `Engine` / `LocalBackend`
//! session spin-up (including `SESSION_SPILL_DIR_NAME`), multi-thread Tokio runtime execution,
//! `ChatConfig` / `Preset` sampling overrides, and `TurnDriver` instantiation.

#![forbid(unsafe_code)]

use std::{
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_chat::{ChatApp, ChatConfig, Preset};
use flm_common::{Error, ExecutionPlan, Result};
use flm_config::{ConfigLoader, FlmConfig, ResolvedConfig, SessionExecutionMode};
use flm_runtime::backend::LocalBackend;

use super::resolve_store_dir;
use crate::{
    backend::BackendKind,
    cmd::turn_driver::{
        RenderStyle, ToolNoiseMode, TurnDriver, get_session_tracker, read_stdin_line,
    },
};

const FALLBACK_DOT_WORKDIR: &str = ".";

/// Resolves the effective CLI working directory and loads [`ResolvedConfig`] via [`ConfigLoader`].
///
/// # Errors
/// Returns [`Error::Config`] if configuration parsing or validation fails.
pub fn resolve_cli_workdir_and_config(
    explicit_workdir: Option<&Path>,
    fallback_dir: Option<&Path>,
) -> Result<(PathBuf, ResolvedConfig)> {
    let workdir = if let Some(dir) = explicit_workdir {
        if !dir.exists() {
            return Err(Error::InvalidArgument(format!(
                "working directory does not exist: {}",
                dir.display()
            )));
        }
        if !dir.is_dir() {
            return Err(Error::InvalidArgument(format!(
                "working directory is not a directory: {}",
                dir.display()
            )));
        }
        dir.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd,
            Err(err) => {
                tracing::debug!(error = %err, "Failed querying current_dir during CLI bootstrap");
                fallback_dir.map_or_else(|| PathBuf::from(FALLBACK_DOT_WORKDIR), Path::to_path_buf)
            }
        }
    };
    let mut loaded = ConfigLoader::new()
        .with_workdir(&workdir)
        .load()
        .map_err(|e| Error::Config(e.to_string()))?;
    loaded.config.model_tiers.orchestrator_subagent_mode =
        crate::cmd::agent::resolve_effective_orchestrator_mode(
            loaded.config.model_tiers.orchestrator_subagent_mode,
        );
    if let Some(ci_opts) = super::headless_ci::active_cli_headless_ci_options()
        && let Some(schema) =
            super::headless_ci::apply_headless_ci_options(&mut loaded.config, &ci_opts)?
    {
        tracing::debug!(
            schema_bytes = schema.len(),
            "Validated CLI --json-schema constraint"
        );
    }
    Ok((workdir, loaded))
}

/// Applies CLI sandbox root and `--yolo` / agent-profile execution mode overrides onto `cfg`.
pub fn apply_cli_agent_sandbox_and_mode(
    cfg: &mut FlmConfig,
    workdir: &Path,
    yolo: bool,
    agent_profile: Option<&str>,
) {
    cfg.sandbox.app_local_root = workdir.to_string_lossy().into_owned();
    if yolo {
        cfg.execution.default_mode = SessionExecutionMode::Yolo;
    } else if let Some(exec_mode) = agent_profile
        .and_then(|name| cfg.agents.get(name))
        .and_then(|p| p.execution_mode)
    {
        cfg.execution.default_mode = exec_mode;
    }
}

/// Resolves the persistent session spill directory (`None` when `ephemeral == true`).
#[must_use]
pub fn resolve_cli_session_spill_dir(ephemeral: bool) -> Option<PathBuf> {
    (!ephemeral).then(|| {
        resolve_store_dir(false)
            .0
            .join(flm_runtime::SESSION_SPILL_DIR_NAME)
    })
}

/// Builds a [`LocalBackend`] from an already-loaded [`flm_engine::Engine`] with CLI spill-dir wiring.
///
/// # Errors
/// Returns [`Error`] if runtime initialization or weight upload fails.
pub fn build_local_runtime_from_loaded_engine(
    engine: flm_engine::Engine,
    slots: Option<usize>,
    ephemeral: bool,
    preupload_gpu: bool,
) -> Result<(Arc<LocalBackend>, ExecutionPlan)> {
    let spill_dir = resolve_cli_session_spill_dir(ephemeral);
    crate::backend::build_local_runtime_backend_from_engine(engine, slots, spill_dir, preupload_gpu)
}

/// Loads a local [`flm_engine::Engine`] and wraps it in a [`LocalBackend`] with session spill support.
///
/// # Errors
/// Returns [`Error`] if model loading or runtime backend construction fails.
pub fn build_local_runtime_session(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    ephemeral: bool,
    preupload_gpu: bool,
) -> Result<(Arc<LocalBackend>, ExecutionPlan)> {
    let engine =
        crate::backend::load_engine_with_slots(model_dir, arch, backend, no_prerouter, slots)?;
    build_local_runtime_from_loaded_engine(engine, slots, ephemeral, preupload_gpu)
}

/// Executes an async CLI session future on a multi-threaded Tokio runtime.
///
/// # Errors
/// Returns [`Error::Io`] if building the Tokio runtime fails, or propagates `fut`'s error.
pub fn run_on_cli_tokio_runtime<T, F>(shutdown_background: bool, fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(Error::Io)?;
    let res = rt.block_on(fut);
    if shutdown_background {
        rt.shutdown_background();
    }
    res
}

/// Saturates an optional CLI `usize` token limit into `u32`.
#[must_use]
pub fn saturate_cli_max_tokens_u32(max_tokens: usize) -> u32 {
    match u32::try_from(max_tokens) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(
                error = %err,
                max_tokens,
                "CLI max_tokens overflowed u32; saturating to u32::MAX"
            );
            u32::MAX
        }
    }
}

/// Constructs a [`ChatConfig`] from `store_dir`, `cfg`, `workdir`, and optional CLI `max_tokens`.
#[must_use]
pub fn build_cli_chat_config(
    store_dir: PathBuf,
    cfg: &FlmConfig,
    workdir: &Path,
    max_tokens: Option<usize>,
    fallback_to_config_max_output_tokens: bool,
) -> ChatConfig {
    let mut effective_cfg = cfg.clone();
    let cli_orchestrator_override = crate::cmd::agent::cli_orchestrator_mode_override();
    effective_cfg.model_tiers.orchestrator_subagent_mode =
        crate::cmd::agent::resolve_effective_orchestrator_mode(
            effective_cfg.model_tiers.orchestrator_subagent_mode,
        );
    let ci_opts = super::headless_ci::active_cli_headless_ci_options();
    let bare_mode = ci_opts.as_ref().is_some_and(|opts| opts.bare);
    let response_json_schema = ci_opts.as_ref().and_then(|opts| opts.json_schema.clone());
    let max_budget_usd = ci_opts.as_ref().and_then(|opts| opts.max_budget_usd);
    let mut chat_cfg = ChatConfig::new(store_dir)
        .with_agent_config(effective_cfg)
        .with_workdir(workdir.to_path_buf())
        .with_orchestrator_mode_override(cli_orchestrator_override)
        .with_bare_mode(bare_mode)
        .with_response_json_schema(response_json_schema)
        .with_max_budget_usd(max_budget_usd);
    if let Some(m) = max_tokens {
        chat_cfg.max_turn_tokens = Some(saturate_cli_max_tokens_u32(m));
    } else if fallback_to_config_max_output_tokens {
        chat_cfg.max_turn_tokens = Some(cfg.sampling.max_output_tokens);
    }
    chat_cfg
}

/// Sampling and profile override inputs shared across `flm chat` and `flm agent` presets.
#[derive(Debug, Clone, Copy)]
pub struct CliPresetSamplingInputs<'a> {
    /// Optional declarative agent profile name (`build`, `plan`, `explore`, `verify`, etc.).
    pub agent_profile: Option<&'a str>,
    /// Explicit CLI `--temp` override.
    pub temp: Option<f32>,
    /// Explicit CLI `--greedy` flag.
    pub greedy: bool,
    /// Explicit CLI `--max-tokens` override.
    pub max_tokens: Option<usize>,
    /// Explicit CLI `--thinking` flag.
    pub thinking: bool,
    /// Explicit CLI `--no-thinking` flag.
    pub no_thinking: bool,
    /// Whether to fall back to `config.sampling` defaults when neither CLI nor profile specifies values.
    pub use_config_sampling_defaults: bool,
}

/// Applies shared CLI + declarative agent-profile sampling and thinking overrides onto `preset`.
pub fn apply_cli_preset_sampling_overrides(
    preset: &mut Preset,
    config: &FlmConfig,
    inputs: CliPresetSamplingInputs<'_>,
) {
    let profile_cfg = inputs
        .agent_profile
        .and_then(|name| config.agents.get(name));
    if let Some(t) = inputs.temp {
        preset.temperature = t;
    } else if inputs.greedy {
        preset.temperature = 0.0;
    } else if let Some(t) = profile_cfg.and_then(|p| p.temperature) {
        preset.temperature = t;
    } else if inputs.use_config_sampling_defaults {
        preset.temperature = config.sampling.temperature.as_f32();
    }
    if let Some(top_p) = profile_cfg.and_then(|p| p.top_p) {
        preset.top_p = top_p;
    }
    if let Some(max_steps) = profile_cfg.and_then(|p| p.max_steps) {
        preset.max_steps = Some(max_steps);
    }
    if let Some(model) = profile_cfg.and_then(|p| p.model.clone()) {
        preset.model = Some(model);
    }
    if let Some(m) = inputs.max_tokens {
        preset.max_tokens = Some(saturate_cli_max_tokens_u32(m));
    } else if inputs.use_config_sampling_defaults {
        preset.max_tokens = Some(config.sampling.max_output_tokens);
    }
    if inputs.thinking {
        preset.thinking_enabled = true;
    } else if inputs.no_thinking {
        preset.thinking_enabled = false;
    }
}

/// Constructs a terminal [`TurnDriver`] for `flm chat` or `flm agent` turns.
#[must_use]
pub fn build_cli_turn_driver(app: &ChatApp, style: RenderStyle) -> TurnDriver<'_> {
    let noise_mode = get_session_tracker().map_or(ToolNoiseMode::Compact, |t| t.noise_mode);
    TurnDriver {
        app,
        style,
        read_input_line: read_stdin_line,
        noise_mode,
    }
}

#[cfg(test)]
mod tests {
    use flm_config::{FlmConfig, OrchestratorSubagentMode};

    use super::{build_cli_chat_config, resolve_cli_workdir_and_config};
    use crate::cmd::agent::{cli_orchestrator_mode_override, set_cli_orchestrator_mode_override};

    struct OrchestratorModeOverrideGuard {
        previous: Option<OrchestratorSubagentMode>,
    }

    impl OrchestratorModeOverrideGuard {
        fn set(mode: Option<OrchestratorSubagentMode>) -> Self {
            let previous = cli_orchestrator_mode_override();
            set_cli_orchestrator_mode_override(mode);
            Self { previous }
        }
    }

    impl Drop for OrchestratorModeOverrideGuard {
        fn drop(&mut self) {
            set_cli_orchestrator_mode_override(self.previous);
        }
    }

    #[test]
    fn l194b_session_bootstrap_honors_orchestrator_mode_override() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _guard =
            OrchestratorModeOverrideGuard::set(Some(OrchestratorSubagentMode::ForceSharedPrefill));

        let (_workdir, resolved) =
            resolve_cli_workdir_and_config(Some(dir.path()), None).expect("resolve cli config");
        assert_eq!(
            resolved.config.model_tiers.orchestrator_subagent_mode,
            OrchestratorSubagentMode::ForceSharedPrefill
        );

        let base_cfg = FlmConfig::default();
        assert_eq!(
            base_cfg.model_tiers.orchestrator_subagent_mode,
            OrchestratorSubagentMode::Auto
        );
        let chat_cfg =
            build_cli_chat_config(dir.path().to_path_buf(), &base_cfg, dir.path(), None, false);
        assert_eq!(
            chat_cfg.agent_config.model_tiers.orchestrator_subagent_mode,
            OrchestratorSubagentMode::ForceSharedPrefill
        );

        set_cli_orchestrator_mode_override(Some(OrchestratorSubagentMode::Disabled));
        let disabled_chat_cfg = build_cli_chat_config(
            dir.path().to_path_buf(),
            &resolved.config,
            dir.path(),
            None,
            true,
        );
        assert_eq!(
            disabled_chat_cfg
                .agent_config
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::Disabled
        );
    }
}
