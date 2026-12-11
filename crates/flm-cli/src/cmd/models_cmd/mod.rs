//! Unified Model Catalogue & Active Tier Assignment CLI (`flm models`, `L116.D.1`).
//!
//! Provides `flm models add-remote`, `flm models set-tier`, `flm models probe-remote`,
//! `flm models list-tiers`, and `--tier` / `--cloud-policy` routing directive resolution.

#![forbid(unsafe_code)]

mod discovery;

use std::{collections::BTreeSet, path::PathBuf};

use clap::{Args, Subcommand};
pub use discovery::{
    InstalledLocalModel, discover_installed_local_models, discover_installed_local_models_in,
    format_local_model_disk_usage, resolve_effective_local_tier_roster,
};
use discovery::{handle_models_list, handle_models_list_tiers};
use flm_common::{
    Error, Result,
    tiers::{
        ActiveTierRoster, CloudProviderPreset, ModelTierSlot, ModelUseCaseTag, TurnCloudPolicy,
        TurnRoutingDirective,
    },
};
use flm_config::{AgentConfig, RemoteModelEntryConfig};
use serde::Serialize;

/// Help text summarizing curated catalogue models, weight-derived `size_tag`s, and `candidate_tiers`.
pub const MODELS_AFTER_HELP: &str = "\
Curated Catalogue Models:
  edge0-8b, edge0-35b, qwen3.5-4b, qwen3.5-0.8b
  (Any other Hugging Face repository or short alias can be searched via `flm models search` or downloaded via `flm pull <owner/repo>`.)

Weight-Derived Size Tags (size_tag / weight_bytes):
  - <1B (<1.2 GB)
  - 1B–3B (1–2 GB)
  - 4B (2–4 GB)
  - 8B (4–7 GB)
  - 10B–20B (7–12 GB)
  - 20B+ (12+ GB)

Candidate Tiers (candidate_tiers):
  - Tiny, Small, Medium, Large, XLarge (local) · SmallCloud, LargeCloud (remote)";

/// Top-level `flm models` CLI arguments (`L116.D.1`).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
#[command(after_help = MODELS_AFTER_HELP)]
pub struct ModelsCliArgs {
    /// Path to `agent.toml` configuration file (defaults to `agent.toml`).
    #[arg(long, global = true, default_value = crate::cmd::DEFAULT_AGENT_TOML_FILENAME)]
    pub config: PathBuf,

    /// Subcommand to execute (`list`, `list-tiers`, `add-remote`, `set-tier`, `set-os`, `probe-remote`, `search`; defaults to `list-tiers`).
    #[command(subcommand)]
    pub command: Option<ModelsSubcommand>,
}

/// Subcommands under `flm models` (`L116.D.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum ModelsSubcommand {
    /// List curated catalogue models alongside locally installed models.
    #[command(name = "list", visible_alias = "ls")]
    List,
    /// Add a remote/cloud model (`Google`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, `Groq`, `DeepSeek`, `flm-serve`) to the unified model catalogue.
    #[command(name = "add-remote")]
    AddRemote {
        /// Cloud provider preset (`google`, `anthropic`, `openai`, `mistral`, `openrouter`, `groq`, `deepseek`, `flm-serve`, `custom`).
        #[arg(long)]
        preset: String,
        /// Explicit remote model ID supplied by the user.
        #[arg(long = "model-id", visible_alias = "model")]
        remote_model_id: String,
        /// Optional custom endpoint URL override.
        #[arg(long, default_value = "")]
        endpoint_url: String,
        /// Optional API key (`env:GEMINI_API_KEY`, `keychain:KEY`, or raw token).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional friendly display name (falls back to `{host}/{remote_model_id}` when omitted).
        #[arg(long)]
        display_name: Option<String>,
        /// Optional cloud tier slot (`small_cloud` or `large_cloud`) to activate immediately.
        #[arg(long = "active-tier", visible_alias = "tier")]
        assign_active_tier: Option<String>,
        /// Optional comma-separated use-case tags (`general_chat,coding,tool_use,vision_understanding`).
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        /// Probe live `/models` endpoint metadata before saving.
        #[arg(long)]
        probe: bool,
    },
    /// Assign or clear the single active model for one of the 7 tier slots (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
    #[command(name = "set-tier")]
    SetTier {
        /// Target tier slot (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
        #[arg(long = "tier", visible_alias = "slot")]
        tier: String,
        /// Model ID to activate in `tier`, or `"none"` / omitted to clear the slot.
        #[arg(long = "model", visible_alias = "model-id")]
        model_id: Option<String>,
    },
    /// Probe a remote/cloud model endpoint for `context_window`, multimodal capabilities, and suggested cloud tier.
    #[command(name = "probe-remote")]
    ProbeRemote {
        /// Cloud provider preset (`google`, `anthropic`, `openai`, `mistral`, `openrouter`, `groq`, `deepseek`, `flm-serve`, `custom`).
        #[arg(long)]
        preset: String,
        /// Explicit remote model ID supplied by the user.
        #[arg(long = "model-id", visible_alias = "model")]
        remote_model_id: String,
        /// Optional custom endpoint URL override.
        #[arg(long, default_value = "")]
        endpoint_url: String,
        /// Optional API key (`env:GEMINI_API_KEY` or raw token).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional custom display name.
        #[arg(long)]
        display_name: Option<String>,
    },
    /// Enable or disable an on-device OS NPU/ANE system model (`os/apple-foundation-models`, `os/android-gemini-nano`, `os/web-prompt-api`) and optionally assign it to `tiny` or `small`.
    #[command(name = "set-os", visible_alias = "toggle-os")]
    SetOs {
        /// OS system model ID (`os/apple-foundation-models`, `os/android-gemini-nano`, `os/web-prompt-api`).
        #[arg(long = "id", visible_alias = "model")]
        id: String,
        /// Whether to enable (`true`) or disable (`false`) this OS system model in the unified catalogue.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enabled: bool,
        /// Optional local tier slot (`tiny` or `small`) to assign immediately when `enabled = true`.
        #[arg(long = "tier", visible_alias = "active-tier")]
        assign_active_tier: Option<String>,
    },
    /// Display installed local models, on-device OS system models, the active 7-tier roster (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`), and registered cloud catalogue models.
    #[command(name = "list-tiers")]
    ListTiers,
    /// Search Hugging Face Hub models by sort (`optimal`, `trending`, `stars`, `novelty`, `downloads`, `velocity`), modality (`multimodal`, `vision`, `audio`, `video`, `omni`), size, and optional RAM budget (`L115.A.2`, `L198.F`).
    #[command(name = "search", visible_alias = "hub")]
    Search {
        /// Optional free-text query string.
        query: Option<String>,
        /// Sort order (`optimal`, `trending`, `stars`, `novelty`, `downloads`, `velocity`).
        #[arg(long, default_value = "optimal")]
        sort: String,
        /// Modality filter (`all`, `multimodal`, `vision`, `audio`, `video`, `omni`, `text-only`, `reasoning`, `tools`).
        #[arg(long, default_value = "all")]
        modality: String,
        /// Parameter size bucket (`all`, `<1b`, `1b-3b`, `4b`, `8b`, `10b-20b`, `20b+`).
        #[arg(long, default_value = "all")]
        size: String,
        /// Optional single-device or cluster RAM budget for `optimal` ranking & fit (e.g. `40.8G`, `71.4G`).
        #[arg(long, value_name = "SPEC")]
        ram_budget: Option<String>,
        /// Number of cluster/swarm nodes contributing to `--ram-budget` (`1` for single device).
        #[arg(
            long,
            default_value_t = flm_get::DEFAULT_CLUSTER_NODE_COUNT,
            value_name = "N"
        )]
        cluster_nodes: u16,
        /// Maximum number of models to return.
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
}

/// Parses a cloud provider preset slug (`google`, `anthropic`, `openai`, `mistral`, etc.).
#[must_use]
pub fn parse_cloud_preset_cli(raw: &str) -> CloudProviderPreset {
    match raw.trim().to_ascii_lowercase().as_str() {
        "google" | "gemini" => CloudProviderPreset::Google,
        "anthropic" | "claude" => CloudProviderPreset::Anthropic,
        "openai" | "gpt" => CloudProviderPreset::OpenAi,
        "mistral" | "pixtral" | "codestral" => CloudProviderPreset::Mistral,
        "openrouter" => CloudProviderPreset::OpenRouter,
        "groq" => CloudProviderPreset::Groq,
        "deepseek" => CloudProviderPreset::DeepSeek,
        "flm_serve" | "flm-serve" | "peer" => CloudProviderPreset::FlmServe,
        _ => CloudProviderPreset::Custom,
    }
}

/// Resolves CLI `--tier` and `--cloud-policy` flags into a [`TurnRoutingDirective`] (`L116.D.1`).
///
/// # Errors
/// Returns [`Error::Config`] if `--tier` or `--cloud-policy` contains an invalid value.
pub fn parse_cli_turn_routing_directive(
    tier: Option<&str>,
    cloud_policy: Option<&str>,
    pin_model_id: Option<&str>,
) -> Result<TurnRoutingDirective> {
    if let Some(model_id) = pin_model_id.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(TurnRoutingDirective::PinModel {
            model_id: model_id.to_owned(),
            thinking_override: None,
        });
    }
    if let Some(tier_str) = tier.map(str::trim).filter(|s| !s.is_empty())
        && !tier_str.eq_ignore_ascii_case("auto")
    {
        let parsed_tier = tier_str.parse::<ModelTierSlot>().map_err(Error::Config)?;
        return Ok(TurnRoutingDirective::PinTier {
            tier: parsed_tier,
            thinking_override: None,
        });
    }
    let policy = match cloud_policy.map(str::trim).filter(|s| !s.is_empty()) {
        Some("auto") | None => TurnCloudPolicy::Auto,
        Some("disable_cloud" | "disable-cloud" | "local" | "local_only") => {
            TurnCloudPolicy::DisableCloud
        }
        Some(
            "force_cloud_with_pre_agent"
            | "force-cloud-with-pre-agent"
            | "force_cloud"
            | "force-cloud",
        ) => TurnCloudPolicy::ForceCloudWithPreAgent,
        Some(other) => {
            return Err(Error::Config(format!(
                "invalid `--cloud-policy {other}`: expected `auto`, `disable_cloud`, or `force_cloud_with_pre_agent`"
            )));
        }
    };
    Ok(TurnRoutingDirective::SmartSchedule {
        cloud_policy: policy,
    })
}

fn resolve_effective_agent_config_path(path: &std::path::Path) -> PathBuf {
    if path.exists() {
        return path.to_path_buf();
    }
    if path == std::path::Path::new(crate::cmd::DEFAULT_AGENT_TOML_FILENAME) {
        let shared = super::state_cmd::resolve_shared_store_dir(None)
            .join(crate::cmd::DEFAULT_AGENT_TOML_FILENAME);
        if shared.exists() {
            return shared;
        }
    }
    path.to_path_buf()
}

fn load_or_default_agent_config(path: &std::path::Path) -> Result<AgentConfig> {
    if !path.exists() {
        return Ok(AgentConfig::default());
    }
    let raw = std::fs::read_to_string(path)?;
    AgentConfig::from_toml(&raw)
        .map_err(|e| Error::Config(format!("parsing {}: {e}", path.display())))
}

fn save_agent_config(path: &std::path::Path, cfg: &AgentConfig) -> Result<()> {
    let serialized = cfg
        .to_toml()
        .map_err(|e| Error::Config(format!("serializing agent config: {e}")))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serialized)?;
    Ok(())
}

struct AddRemoteModelParams<'a> {
    preset: &'a str,
    remote_model_id: &'a str,
    endpoint_url: &'a str,
    api_key: Option<String>,
    display_name: Option<String>,
    assign_active_tier: Option<&'a str>,
    tags: &'a [String],
    probe: bool,
}

fn handle_models_add_remote(
    cfg: &mut flm_config::FlmConfig,
    config_path: &std::path::Path,
    params: &AddRemoteModelParams<'_>,
    json_output: bool,
) -> Result<()> {
    if params.remote_model_id.trim().is_empty() {
        return Err(Error::Config(
            "remote_model_id must not be empty".to_owned(),
        ));
    }
    let parsed_preset = parse_cloud_preset_cli(params.preset);
    let mut entry = RemoteModelEntryConfig::from_preset(
        parsed_preset,
        params.remote_model_id,
        params.api_key.clone(),
        params.display_name.clone(),
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    if !params.endpoint_url.trim().is_empty() {
        params
            .endpoint_url
            .trim()
            .clone_into(&mut entry.endpoint_url);
    }
    if params.probe {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let probed = rt.block_on(flm_chat::remote_providers::probe_remote_model_capabilities(
            parsed_preset,
            &entry.endpoint_url,
            params.remote_model_id,
            params.api_key.as_deref(),
            params.display_name.as_deref(),
        ));
        entry.context_window = Some(probed.context_window);
        entry.supports_vision = Some(probed.supports_vision);
        entry.supports_audio = Some(probed.supports_audio);
        entry.supports_video = Some(probed.supports_video);
        entry.supports_tools = Some(probed.supports_tools);
        entry.supports_thinking = Some(probed.supports_thinking);
        entry.use_case_tags = probed.suggested_tags;
    }
    if !params.tags.is_empty() {
        let mut parsed_tags = BTreeSet::new();
        for raw_tag in params.tags {
            let trimmed = raw_tag.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tag = trimmed.parse::<ModelUseCaseTag>().map_err(Error::Config)?;
            parsed_tags.insert(tag);
        }
        entry.use_case_tags = parsed_tags;
    }
    let active_slot = match params
        .assign_active_tier
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(s) => Some(s.parse::<ModelTierSlot>().map_err(Error::Config)?),
        None => None,
    };
    let resolved_name = entry.resolved_display_name();
    let model_id = cfg
        .model_tiers
        .upsert_remote_model(entry, active_slot)
        .map_err(Error::Config)?;
    save_agent_config(config_path, cfg)?;
    if json_output {
        crate::out_json!(&RegisteredRemoteModelReportJson {
            id: &model_id,
            display_name: &resolved_name,
            active_tiers: &cfg.model_tiers.active,
        });
    } else {
        crate::out_println!(
            "Registered remote model `{model_id}` ({resolved_name}) in {}",
            config_path.display()
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct RegisteredRemoteModelReportJson<'a> {
    id: &'a str,
    display_name: &'a str,
    active_tiers: &'a ActiveTierRoster,
}

#[derive(Debug, Serialize)]
struct UpdatedOsModelReportJson<'a> {
    id: &'a str,
    enabled: bool,
    runtime_family: &'static str,
    active_tiers: &'a ActiveTierRoster,
}

fn handle_models_probe_remote(
    preset: &str,
    remote_model_id: &str,
    endpoint_url: &str,
    api_key: Option<&str>,
    display_name: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let parsed_preset = parse_cloud_preset_cli(preset);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let probed = rt.block_on(flm_chat::remote_providers::probe_remote_model_capabilities(
        parsed_preset,
        endpoint_url,
        remote_model_id,
        api_key,
        display_name,
    ));
    if json_output {
        crate::out_json!(&probed);
    } else {
        crate::out_println!(
            "Probed `{}` -> display_name=`{}`, context_window={}, suggested_tier={}",
            probed.remote_model_id,
            probed.display_name,
            probed.context_window,
            probed.suggested_tier
        );
    }
    Ok(())
}

struct ModelsSearchParams<'a> {
    query: Option<String>,
    sort: &'a str,
    modality: &'a str,
    size: &'a str,
    ram_budget: Option<String>,
    cluster_nodes: u16,
    limit: usize,
}

fn handle_models_search(params: ModelsSearchParams<'_>, json_output: bool) -> Result<()> {
    let dl_args = crate::cmd::download::DownloadCliArgs {
        source: None,
        search: params.query,
        size: Some(params.size.to_owned()),
        modality: Some(params.modality.to_owned()),
        sort: Some(params.sort.to_owned()),
        ram_budget: params.ram_budget,
        cluster_nodes: params.cluster_nodes,
        trending: false,
        latest: false,
        limit: params.limit,
        install_first: false,
        stream_transpose: false,
        models_dir: PathBuf::from("models"),
        folder: None,
        revision: None,
        token_env: None,
        token: None,
        mirror: None,
        layers: None,
        shard_role: None,
    };
    let maybe_path = crate::cmd::download::run_download_cli(&dl_args, json_output)?;
    tracing::debug!(?maybe_path, "Executed `flm models search` command");
    Ok(())
}

/// Executes `flm models <subcommand>` (`add-remote`, `set-tier`, `probe-remote`, `list-tiers`) (`L116.D.1`).
///
/// # Errors
/// Returns [`Error`] if tier locality rules are violated, tags are invalid, or config I/O fails.
pub fn run_models_cmd(args: &ModelsCliArgs, json_output: bool) -> Result<ActiveTierRoster> {
    let config_path = resolve_effective_agent_config_path(&args.config);
    let mut cfg = load_or_default_agent_config(&config_path)?;
    match args
        .command
        .as_ref()
        .unwrap_or(&ModelsSubcommand::ListTiers)
    {
        ModelsSubcommand::AddRemote {
            preset,
            remote_model_id,
            endpoint_url,
            api_key,
            display_name,
            assign_active_tier,
            tags,
            probe,
        } => {
            handle_models_add_remote(
                &mut cfg,
                &config_path,
                &AddRemoteModelParams {
                    preset,
                    remote_model_id,
                    endpoint_url,
                    api_key: api_key.clone(),
                    display_name: display_name.clone(),
                    assign_active_tier: assign_active_tier.as_deref(),
                    tags,
                    probe: *probe,
                },
                json_output,
            )?;
        }
        ModelsSubcommand::SetTier { tier, model_id } => {
            handle_models_set_tier(
                &mut cfg,
                &config_path,
                tier,
                model_id.as_deref(),
                json_output,
            )?;
        }
        ModelsSubcommand::SetOs {
            id,
            enabled,
            assign_active_tier,
        } => {
            handle_models_set_os(
                &mut cfg,
                &config_path,
                id,
                *enabled,
                assign_active_tier.as_deref(),
                json_output,
            )?;
        }
        ModelsSubcommand::ProbeRemote {
            preset,
            remote_model_id,
            endpoint_url,
            api_key,
            display_name,
        } => {
            handle_models_probe_remote(
                preset,
                remote_model_id,
                endpoint_url,
                api_key.as_deref(),
                display_name.as_deref(),
                json_output,
            )?;
        }
        ModelsSubcommand::List => handle_models_list(&cfg, json_output),
        ModelsSubcommand::ListTiers => handle_models_list_tiers(&cfg, json_output),
        ModelsSubcommand::Search {
            query,
            sort,
            modality,
            size,
            ram_budget,
            cluster_nodes,
            limit,
        } => {
            handle_models_search(
                ModelsSearchParams {
                    query: query.clone(),
                    sort,
                    modality,
                    size,
                    ram_budget: ram_budget.clone(),
                    cluster_nodes: *cluster_nodes,
                    limit: *limit,
                },
                json_output,
            )?;
        }
    }
    Ok(cfg.model_tiers.active)
}

fn handle_models_set_tier(
    cfg: &mut flm_config::FlmConfig,
    config_path: &std::path::Path,
    tier: &str,
    model_id: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let slot = tier.parse::<ModelTierSlot>().map_err(Error::Config)?;
    let normalized_model = model_id
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
    if let Some(id) = normalized_model {
        let is_remote = cfg.model_tiers.classify_model_runtime_family(id)
            == flm_config::ModelRuntimeFamily::CloudApi
            || (slot.is_cloud() && !flm_config::is_os_system_model_id(id));
        cfg.model_tiers
            .active
            .set_active(slot, Some(id.to_owned()), is_remote)
            .map_err(Error::Config)?;
    } else {
        cfg.model_tiers
            .active
            .set_active(slot, None, false)
            .map_err(Error::Config)?;
    }
    save_agent_config(config_path, cfg)?;
    if json_output {
        crate::out_json!(&cfg.model_tiers.active);
    } else {
        let assigned = cfg.model_tiers.active.get(slot).unwrap_or("unassigned");
        crate::out_println!("Updated active tier `{slot}` -> {assigned}");
    }
    Ok(())
}

fn handle_models_set_os(
    cfg: &mut flm_config::FlmConfig,
    config_path: &std::path::Path,
    id: &str,
    enabled: bool,
    assign_active_tier: Option<&str>,
    json_output: bool,
) -> Result<()> {
    let canonical_id = cfg
        .model_tiers
        .set_os_system_model_enabled(id, enabled)
        .map_err(Error::Config)?;
    if enabled && let Some(tier_str) = assign_active_tier.map(str::trim).filter(|s| !s.is_empty()) {
        let slot = tier_str.parse::<ModelTierSlot>().map_err(Error::Config)?;
        cfg.model_tiers
            .active
            .set_active(slot, Some(canonical_id.clone()), false)
            .map_err(Error::Config)?;
    }
    save_agent_config(config_path, cfg)?;
    if json_output {
        crate::out_json!(&UpdatedOsModelReportJson {
            id: &canonical_id,
            enabled,
            runtime_family: flm_config::ModelRuntimeFamily::OsSystem.as_str(),
            active_tiers: &cfg.model_tiers.active,
        });
    } else {
        crate::out_println!(
            "Updated on-device OS system model `{canonical_id}` (enabled={enabled}) in {}",
            config_path.display()
        );
    }
    Ok(())
}
