//! Configuration, CLI flag resolution, API key loading, and load-crash guard helpers for `flm serve`.

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::Result;
use flm_serve::ServeConfig;

use crate::backend::BackendKind;

/// Dedicated subdirectory under `<store_dir>` for standalone `flm serve`'s `ChatApp` (`P1-6`).
///
/// Prevents exclusive `redb` lock contention against concurrent `flm chat` or desktop processes.
pub const SERVE_STATE_SUBDIR: &str = "serve_state";
/// CLI flag overriding native in-model `MTP` draft token count (`--mtp-draft-tokens <K>`, `0` disables).
pub const FLAG_MTP_DRAFT_TOKENS: &str = "--mtp-draft-tokens";
const FLAG_MTP_DRAFT_TOKENS_EQ: &str = "--mtp-draft-tokens=";
/// Error text when both `--api-key` and `--api-key-file` are supplied (`L84.A.10`).
const MSG_API_KEY_SOURCES_CONFLICT: &str =
    "--api-key and --api-key-file are mutually exclusive; pass exactly one of them";
/// Error text prefix when the `--api-key-file` contents are empty after trimming (`L84.A.10`).
const MSG_API_KEY_FILE_EMPTY: &str = "API key file is empty";
/// Error text when the `--api-key` / `--api-key-file` specs parse to zero keys (`L84.A.10`).
const MSG_API_KEY_OVERRIDE_NO_KEYS: &str =
    "API key override contained no key specification (only blank or `#` comment lines)";

/// Options for configuring the OpenAI-compatible HTTP inference API server.
#[derive(Debug, Clone)]
pub struct ServeArgs<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Explicit architecture identifier override.
    pub arch: Option<&'a str>,
    /// Host address to bind to.
    pub host: &'a str,
    /// Port to listen on.
    pub port: u16,
    /// Enable verbose logging.
    pub verbose: bool,
    /// Execution backend to use for compute.
    pub backend: BackendKind,
    /// Disable speculative lookahead prerouter.
    pub no_prerouter: bool,
    /// Optional expert LRU slot capacity override.
    pub slots: Option<usize>,
    /// Optional speculative MoE expert prefetch strategy override (`L103.H.3`).
    pub moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
    /// Number of CPU threads for inference (`L141.A.2`).
    pub threads: Option<usize>,
    /// Number of CPU threads for prompt processing / batch evaluation (`L141.A.2`).
    pub threads_batch: Option<usize>,
    /// `--layers A..B`: serve only this layer range as a pipeline worker (`L148.B.1`).
    pub layers: Option<&'a str>,
    /// Optional wire activation precision override (`auto`, `f32`, `bf16`, `f16`, `q8_0`).
    pub activation_dtype: Option<&'a str>,
    /// Optional pipeline topology override (`auto`, `ring`, `star`).
    pub topology: Option<&'a str>,
    /// Optional ring wire transport override (`auto`, `binary_direct`, `binary_chain`, `http`).
    pub ring_transport: Option<&'a str>,
    /// Optional wavefront prefill micro-batch token count override.
    pub prefill_microbatch: Option<usize>,
    /// Optional native in-model `MTP` draft token count override (`0` disables loading/drafting).
    pub mtp_draft_tokens: Option<usize>,
    /// Opt into keeping cluster worker GPU clocks warm between hops while charging (`false` default).
    pub gpu_prewake: bool,
    /// Emit a copy-pasteable `flm-node://pair?...` URI banner on startup (`L162.A.1`).
    pub pair_listen: bool,
    /// Optional peer node slug override for `--pair-listen` (`L162.A.1`).
    pub node_name: Option<&'a str>,
    /// Skip eager whole-layer expert preload and load experts on demand (`--prefill-ondemand`, `PR #111/#112`).
    pub prefill_ondemand: bool,
}

/// Optional multimodal codec, multi-model switcher, and Strata loop overrides for `flm serve` (`L208.B`).
#[derive(Debug, Clone, Default)]
pub struct ServeExtraOptions {
    /// Optional `--tts-model <PATH>` (`LiquidCodec` / `Qwen3-TTS-12Hz`).
    pub tts_model: Option<std::path::PathBuf>,
    /// Optional `--image-model <PATH>` (`MoT` flow matching / `VQ` image token decoder).
    pub image_model: Option<std::path::PathBuf>,
    /// Repeatable `--extra-model <PATH>` local checkpoints for multi-model LRU switching.
    pub extra_models: Vec<std::path::PathBuf>,
    /// Optional `--max-loaded-models <N>` residency cap (default `1` on Android, `2` on desktop).
    pub max_loaded_models: Option<usize>,
    /// Optional `--loop-adapter <PATH>` for Strata packs.
    pub loop_adapter: Option<std::path::PathBuf>,
    /// Optional `--loop-depth <N>` recurrence pass override for Strata packs.
    pub loop_depth: Option<usize>,
}

/// Read the bearer API key (or comma-/newline-delimited named quota specs) from `path`
/// (`flm serve --api-key-file`, `L84.A.10`).
///
/// The contents are trimmed so a trailing newline written by `echo` or an editor is harmless.
/// The result is consumed by the same [`flm_serve::ApiKeyRing::from_specs`] parser as `--api-key`,
/// so `name:secret[:rpm=..;budget=..]`, legacy bare secrets and `#` comment lines are all accepted.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the file cannot be read or is empty after trimming.
pub fn read_api_key_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        flm_common::Error::Config(format!(
            "Failed to read API key file {}: {e}",
            path.display()
        ))
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(flm_common::Error::Config(format!(
            "{MSG_API_KEY_FILE_EMPTY}: {}",
            path.display()
        )));
    }
    Ok(trimmed.to_owned())
}

/// Resolve the effective CLI key override from `--api-key` / `--api-key-file` (`L84.A.10`).
///
/// clap already declares the two flags as conflicting; the check is repeated here so that
/// library callers of [`super::run_serve_with_options`] get the same typed error.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if both sources are supplied, or if the key file is
/// unreadable or empty (see [`read_api_key_file`]).
pub fn resolve_cli_api_key_override(
    api_key: Option<&str>,
    api_key_file: Option<&Path>,
) -> Result<Option<String>> {
    match (api_key, api_key_file) {
        (Some(_), Some(_)) => Err(flm_common::Error::Config(
            MSG_API_KEY_SOURCES_CONFLICT.to_owned(),
        )),
        (Some(inline), None) => Ok(Some(inline.to_owned())),
        (None, Some(path)) => read_api_key_file(path).map(Some),
        (None, None) => Ok(None),
    }
}

/// Parse `raw_key` (the `--api-key` value or the `--api-key-file` contents) and append every
/// resulting [`flm_serve::NamedApiKey`] to [`ServeConfig::named_api_keys`] (`L84.A.10`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any key specification is malformed or if the
/// specification set parses to zero keys (an override that silently disables auth is refused).
pub fn apply_api_key_override(config: &mut ServeConfig, raw_key: &str) -> Result<()> {
    let parsed = flm_serve::ApiKeyRing::from_specs(raw_key)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if parsed.is_empty() {
        return Err(flm_common::Error::Config(
            MSG_API_KEY_OVERRIDE_NO_KEYS.to_owned(),
        ));
    }
    config.named_api_keys.extend(parsed.keys().iter().cloned());
    Ok(())
}

/// Resolves the confined `models_dir` root for `flm serve` (`[backends.local].models_dir`,
/// falling back to `model_dir.parent()` or `model_dir` itself for local paths).
#[must_use]
pub fn resolve_serve_models_dir(
    model_dir: &Path,
    configured: Option<&str>,
) -> Option<std::path::PathBuf> {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(raw));
    }
    if super::super::strata_remote::is_http_pack_url(model_dir) {
        return None;
    }
    model_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| Some(std::path::PathBuf::from(".")))
}

/// Applies `flm serve` placement CLI flags onto `placement`, validates it, and resolves the role.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any CLI placement flag or combined config is invalid.
pub fn apply_serve_cli_placement(
    args: &ServeArgs<'_>,
    placement: &mut flm_config::placement::PlacementConfig,
) -> Result<super::super::serve_layer_range::LayerRangeRole> {
    super::super::serve_layer_range::apply_and_resolve_serve_placement(
        placement,
        args.layers,
        args.activation_dtype,
        args.topology,
        args.ring_transport,
        args.prefill_microbatch,
        args.gpu_prewake,
    )
}

/// Builds a [`ServeConfig`] from `args` and a resolved [`flm_config::FlmConfig`], wiring both
/// `models_dir` (for confined LAN P2P shard serving) and `placement` (with CLI overrides applied).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `flm_cfg` contains invalid server or placement settings.
pub fn build_serve_config_for_args(
    args: &ServeArgs<'_>,
    flm_cfg: &flm_config::FlmConfig,
) -> Result<ServeConfig> {
    let mut config = ServeConfig::from_flm_config(flm_cfg)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    args.host.clone_into(&mut config.host);
    config.port = args.port;
    config.verbose = args.verbose;
    config.models_dir =
        resolve_serve_models_dir(args.model_dir, flm_cfg.backends.local.models_dir.as_deref());
    config.placement = flm_cfg.placement.clone();
    Ok(config)
}

pub(super) fn load_serve_flm_config(
    args: &ServeArgs<'_>,
) -> Result<(
    flm_config::FlmConfig,
    super::super::serve_layer_range::LayerRangeRole,
    std::path::PathBuf,
)> {
    let workdir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "Failed querying current_dir in serve command; falling back to '.'");
        std::path::PathBuf::from(".")
    });
    let mut loaded = flm_config::ConfigLoader::new()
        .with_workdir(&workdir)
        .load()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    loaded.config.model_tiers.orchestrator_subagent_mode =
        super::super::agent::resolve_effective_orchestrator_mode(
            loaded.config.model_tiers.orchestrator_subagent_mode,
        );

    let (cli_threads, cli_threads_batch) = super::super::run::detect_cpu_threads_flags();
    let effective_threads = args.threads.or(cli_threads);
    let effective_threads_batch = args.threads_batch.or(cli_threads_batch);
    if effective_threads.is_some() || effective_threads_batch.is_some() {
        flm_config::loader::apply_cpu_cli_overrides(
            &mut loaded.config,
            &mut loaded.provenance,
            effective_threads,
            effective_threads_batch,
        );
    }
    super::super::cpu::apply_cpu_affinity_and_priority(&loaded.config.cpu)?;

    let draft_flags = super::super::run::detect_speculative_draft_flags();
    super::super::run::apply_speculative_cli_overrides(
        &mut loaded.config.speculative,
        &draft_flags,
    );
    if let Some(ref draft_m) = loaded.config.speculative.draft_model {
        let mut cur = crate::backend::active_fit_overrides();
        cur.draft_model = Some(std::path::PathBuf::from(draft_m));
        crate::backend::set_cli_fit_overrides(Some(cur));
    }

    let layer_range_role = apply_serve_cli_placement(args, &mut loaded.config.placement)?;
    let remote_layers = match layer_range_role {
        super::super::serve_layer_range::LayerRangeRole::Single => 0,
        super::super::serve_layer_range::LayerRangeRole::Worker(_)
        | super::super::serve_layer_range::LayerRangeRole::Head(_) => {
            match crate::backend::inspect_model_num_layers(args.model_dir, args.arch) {
                Ok(num_layers) => layer_range_role.remote_layers_for_model(num_layers),
                Err(err) => {
                    tracing::debug!(
                        model_dir = %args.model_dir.display(),
                        error = %err,
                        "Deferred model layer-count probe during config load; falling back to declared remote layers"
                    );
                    layer_range_role.remote_layers()
                }
            }
        }
    };
    let mut cur_fit = crate::backend::active_fit_overrides();
    if cur_fit.remote_layers != remote_layers {
        cur_fit.remote_layers = remote_layers;
        crate::backend::set_cli_fit_overrides(Some(cur_fit));
    }

    let placement_flags = crate::backend::args::active_placement_overrides()?;
    crate::backend::args::apply_placement_cli_overrides(
        &mut loaded.config.engine.placement,
        &placement_flags,
    );
    if loaded.config.engine.placement.split_mode != crate::backend::args::SplitMode::None
        && loaded.config.engine.placement.devices.is_empty()
    {
        loaded.config.engine.placement.devices = vec![0, 1];
    }
    loaded
        .config
        .engine
        .placement
        .validate()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    crate::backend::validate_placement_devices(
        args.backend,
        &loaded.config.engine.placement.devices,
    )?;
    Ok((loaded.config, layer_range_role, workdir))
}

/// Scans an arbitrary CLI argument iterator for `--mtp-draft-tokens <usize>`.
#[must_use]
pub fn detect_serve_mtp_draft_tokens_from_iter<I, S>(iter: I) -> Option<usize>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let mut out = None;
    let mut i = 0usize;
    while let Some(arg) = args.get(i).map(String::as_str) {
        if arg == "--" {
            break;
        }
        let raw_opt = if arg == FLAG_MTP_DRAFT_TOKENS {
            i += 1;
            args.get(i).map(String::as_str)
        } else {
            arg.strip_prefix(FLAG_MTP_DRAFT_TOKENS_EQ)
        };
        if let Some(raw) = raw_opt {
            match raw.trim().parse::<usize>() {
                Ok(k) => out = Some(k),
                Err(err) => tracing::warn!(value = %raw, %err, "Invalid --mtp-draft-tokens value"),
            }
        }
        i += 1;
    }
    out
}

/// Scans process argv for `--mtp-draft-tokens <Option<usize>>`.
#[must_use]
pub fn detect_serve_mtp_draft_tokens_flag() -> Option<usize> {
    detect_serve_mtp_draft_tokens_from_iter(std::env::args())
}

fn resolve_load_guard_state_dir(config: &ServeConfig) -> std::path::PathBuf {
    if let Some(ref root) = config.workspace_root {
        return root.join(".ferrislm").join(SERVE_STATE_SUBDIR);
    }
    super::super::state_cmd::resolve_shared_store_dir(None).join(SERVE_STATE_SUBDIR)
}

/// Converts an un-cleared [`flm_runtime::cluster_planner::ShardLoadBreadcrumb`] into the
/// `/v1/flm/capabilities` [`flm_serve::api::tool_dto::LoadCrashCapDto`] wire representation.
#[must_use]
pub fn shard_breadcrumb_to_cap_dto(
    crumb: &flm_runtime::cluster_planner::ShardLoadBreadcrumb,
) -> flm_serve::api::tool_dto::LoadCrashCapDto {
    use flm_runtime::cluster_planner::PostCrashShareDecision;
    let (safe_pledge_cap_bytes, exclude_worker) = match crumb.post_crash_decision() {
        PostCrashShareDecision::Unchanged => (None, false),
        PostCrashShareDecision::ReducedBytes(bytes) => (Some(bytes), false),
        PostCrashShareDecision::ExcludeWorker => (None, true),
    };
    flm_serve::api::tool_dto::LoadCrashCapDto {
        model_id: crumb.model_id.clone(),
        consecutive_deaths: crumb.consecutive_deaths,
        prior_pledge_bytes: crumb.pledged_bytes,
        last_clean_pledge_bytes: crumb.last_clean_pledge_bytes,
        safe_pledge_cap_bytes,
        exclude_worker,
    }
}

pub(crate) fn begin_serve_load_crash_guard(
    role: &super::super::serve_layer_range::LayerRangeRole,
    config: &ServeConfig,
    model_name: &str,
) -> Option<flm_runtime::cluster_planner::LoadCrashGuard> {
    let range = match role {
        super::super::serve_layer_range::LayerRangeRole::Single => return None,
        super::super::serve_layer_range::LayerRangeRole::Worker(spec) => *spec,
        super::super::serve_layer_range::LayerRangeRole::Head(placement) => {
            let first_remote = placement
                .effective_layer_range_replica_groups()
                .first()
                .map_or(1, |g| g.layers.start.max(1));
            flm_config::placement::LayerRangeSpec {
                start: 0,
                end: first_remote,
            }
        }
    };
    let state_dir = resolve_load_guard_state_dir(config);
    let pledged_bytes =
        flm_common::sys_mem::host_reported_memory().map_or(0, |m| m.available_bytes);
    match flm_runtime::cluster_planner::LoadCrashGuard::begin(
        &state_dir,
        model_name,
        range,
        pledged_bytes,
    ) {
        Ok(guard) => {
            if let Some(prior) = guard.prior_crash_breadcrumb() {
                let cap_dto = shard_breadcrumb_to_cap_dto(prior);
                tracing::warn!(
                    model = %prior.model_id,
                    consecutive_deaths = prior.consecutive_deaths,
                    safe_pledge_cap_bytes = ?cap_dto.safe_pledge_cap_bytes,
                    exclude_worker = cap_dto.exclude_worker,
                    "Detected un-cleared prior model-load crash breadcrumb; publishing reduced cap on /v1/flm/capabilities"
                );
                config.set_load_crash_cap(Some(cap_dto));
            }
            Some(guard)
        }
        Err(err) => {
            tracing::warn!(
                dir = %state_dir.display(),
                error = %err,
                "Failed writing shard_load_breadcrumb.json before shard load"
            );
            None
        }
    }
}

fn is_oom_load_error(err: &flm_common::Error) -> bool {
    matches!(
        err,
        flm_common::Error::OutOfMemory { .. }
            | flm_common::Error::Device(gpu_compute::DeviceError::AllocationFailed { .. })
    ) || matches!(
        err,
        flm_common::Error::Io(io_err) if io_err.kind() == std::io::ErrorKind::OutOfMemory
    )
}

pub(crate) fn finish_serve_load_crash_guard<T>(
    guard: Option<flm_runtime::cluster_planner::LoadCrashGuard>,
    result: Result<T>,
) -> Result<T> {
    match (guard, result) {
        (Some(g), Ok(val)) => {
            if let Err(err) = g.disarm_on_load_complete() {
                tracing::warn!(error = %err, "Failed disarming shard_load_breadcrumb.json after clean load");
            }
            Ok(val)
        }
        (Some(g), Err(err)) => {
            if is_oom_load_error(&err) {
                tracing::warn!(error = %err, "Leaving shard_load_breadcrumb.json armed after OOM load failure");
            } else if let Err(disarm_err) = g.disarm_on_non_oom_error() {
                tracing::warn!(error = %disarm_err, "Failed disarming shard_load_breadcrumb.json after non-OOM load error");
            }
            Err(err)
        }
        (None, res) => res,
    }
}

/// Parses `--mode` and optional `--candidate-model` for `flm replay` into a typed [`super::super::ReplayMode`].
///
/// # Errors
/// Returns [`flm_common::Error::Config`] on unknown modes or missing `--candidate-model`.
pub fn parse_cli_replay_mode(
    mode: &str,
    candidate_model: Option<String>,
) -> Result<super::super::ReplayMode> {
    match mode {
        "deterministic" | "verify-exact" => Ok(super::super::ReplayMode::VerifyExact),
        "differential" | "ab-benchmark" => {
            let candidate = candidate_model
                .map(|m| m.trim().to_owned())
                .filter(|m| !m.is_empty())
                .ok_or_else(|| {
                    flm_common::Error::Config(
                        "`flm replay --mode differential` requires `--candidate-model <MODEL>`"
                            .to_owned(),
                    )
                })?;
            Ok(super::super::ReplayMode::DifferentialModel {
                candidate_model: candidate,
            })
        }
        "step-through" | "step" => Ok(super::super::ReplayMode::StepThrough),
        other => Err(flm_common::Error::Config(format!(
            "unknown replay mode '{other}': expected deterministic, differential, or step-through"
        ))),
    }
}
