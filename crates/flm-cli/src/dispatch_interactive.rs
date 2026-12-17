//! Interactive run, chat, and agent command dispatch logic extracted from `dispatch.rs`.

use std::path::PathBuf;

use flm_cli::{backend::BackendKind, cmd};
use flm_common::Result;

use crate::Commands;

const CLOUD_MODEL_PREFIX: &str = "cloud:";
const CURRENT_DIR_FALLBACK: &str = ".";
const DEFAULT_MODELS_DIR: &str = "models";
const LOG_DISPATCHING_CHAT_SESSION: &str = "Dispatching chat session";
const LOG_DISPATCHING_AGENT_SESSION: &str = "Dispatching agent session";
const LOG_LOAD_CONFIG_PIN_TIER_FAILED: &str = "failed to load config for PinTier directive";
const LOG_LOAD_CONFIG_FORCE_CLOUD_FAILED: &str =
    "failed to load config for ForceCloudWithPreAgent directive";
const ERR_INVALID_INTERACTIVE_ROUTING: &str = "Invalid command routing for interactive dispatcher";

/// Explicit CLI override for model thinking / reasoning mode (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliThinkingOverride {
    /// Defer to model/preset defaults.
    Auto,
    /// Explicitly enable thinking (`--thinking`).
    Enabled,
    /// Explicitly disable thinking (`--no-thinking`).
    Disabled,
}

impl CliThinkingOverride {
    #[must_use]
    pub(crate) const fn from_flags(thinking: bool, no_thinking: bool) -> Self {
        if no_thinking {
            Self::Disabled
        } else if thinking {
            Self::Enabled
        } else {
            Self::Auto
        }
    }

    #[must_use]
    pub(crate) const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }

    #[must_use]
    pub(crate) const fn is_disabled(self) -> bool {
        matches!(self, Self::Disabled)
    }
}

/// CLI token sampling mode (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliSamplingStrategy {
    /// Standard temperature / nucleus sampling.
    Stochastic,
    /// Deterministic argmax decoding (`--greedy`).
    Greedy,
}

impl CliSamplingStrategy {
    #[must_use]
    pub(crate) const fn from_greedy(greedy: bool) -> Self {
        if greedy {
            Self::Greedy
        } else {
            Self::Stochastic
        }
    }

    #[must_use]
    pub(crate) const fn is_greedy(self) -> bool {
        matches!(self, Self::Greedy)
    }
}

/// CLI prerouter speculation policy (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliPrerouterPolicy {
    /// Enable MoE prerouter lookahead.
    Enabled,
    /// Disable MoE prerouter (`--no-prerouter`).
    Disabled,
}

impl CliPrerouterPolicy {
    #[must_use]
    pub(crate) const fn from_no_prerouter(no_prerouter: bool) -> Self {
        if no_prerouter {
            Self::Disabled
        } else {
            Self::Enabled
        }
    }

    #[must_use]
    pub(crate) const fn is_disabled(self) -> bool {
        matches!(self, Self::Disabled)
    }
}

/// CLI conversation storage persistence policy (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliSessionPersistence {
    /// Persist session state on disk.
    Persistent,
    /// Keep session in-memory / temporary (`--ephemeral`).
    Ephemeral,
}

impl CliSessionPersistence {
    #[must_use]
    pub(crate) const fn from_ephemeral(ephemeral: bool) -> Self {
        if ephemeral {
            Self::Ephemeral
        } else {
            Self::Persistent
        }
    }

    #[must_use]
    pub(crate) const fn is_ephemeral(self) -> bool {
        matches!(self, Self::Ephemeral)
    }
}

/// Interactive chat entry mode (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliChatEntryMode {
    /// Standard conversational chat loop.
    Chat,
    /// Autonomous tool-using agent loop (`--agent`).
    Agent,
}

impl CliChatEntryMode {
    #[must_use]
    pub(crate) const fn from_agent_flag(agent: bool) -> Self {
        if agent { Self::Agent } else { Self::Chat }
    }
}

/// Tool execution approval policy for CLI agent runs (`L165.A.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CliApprovalPolicy {
    /// Prompt user before executing gated tools.
    Interactive,
    /// Auto-approve tool execution (`--yolo`).
    Yolo,
}

impl CliApprovalPolicy {
    #[must_use]
    pub(crate) const fn from_yolo(yolo: bool) -> Self {
        if yolo { Self::Yolo } else { Self::Interactive }
    }

    #[must_use]
    pub(crate) const fn is_yolo(self) -> bool {
        matches!(self, Self::Yolo)
    }
}

const DEFAULT_RUN_REASONING_ANSWER_HEADROOM: usize = 128;
const FLAG_MAX_TOKENS: &str = "--max-tokens";
const FLAG_MAX_TOKENS_EQ: &str = "--max-tokens=";

fn raw_cli_specified_max_tokens() -> bool {
    std::env::args().any(|a| a == FLAG_MAX_TOKENS || a.starts_with(FLAG_MAX_TOKENS_EQ))
}

#[derive(Debug)]
pub(crate) struct GenerationDispatchArgs {
    pub(crate) model_dir: PathBuf,
    pub(crate) arch: Option<String>,
    pub(crate) prompt: String,
    pub(crate) max_tokens: usize,
    pub(crate) temp: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    pub(crate) min_p: Option<f32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) stop: Vec<String>,
    pub(crate) seed: Option<u64>,
    pub(crate) sampling: CliSamplingStrategy,
    pub(crate) thinking: CliThinkingOverride,
    pub(crate) reasoning_budget: Option<usize>,
    pub(crate) backend: BackendKind,
    pub(crate) prerouter: CliPrerouterPolicy,
    pub(crate) slots: Option<usize>,
    pub(crate) moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
    pub(crate) grammar_file: Option<PathBuf>,
    pub(crate) threads: Option<usize>,
    pub(crate) threads_batch: Option<usize>,
    pub(crate) mlock: bool,
    pub(crate) prefill_ondemand: bool,
    pub(crate) images: Vec<PathBuf>,
    pub(crate) audios: Vec<PathBuf>,
    pub(crate) videos: Vec<PathBuf>,
    pub(crate) loop_adapter: Option<PathBuf>,
    pub(crate) loop_depth: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct ChatDispatchArgs {
    pub(crate) model_dir: PathBuf,
    pub(crate) arch: Option<String>,
    pub(crate) system: Option<String>,
    pub(crate) temp: Option<f32>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) sampling: CliSamplingStrategy,
    pub(crate) persistence: CliSessionPersistence,
    pub(crate) entry_mode: CliChatEntryMode,
    pub(crate) thinking: CliThinkingOverride,
    pub(crate) backend: BackendKind,
    pub(crate) prerouter: CliPrerouterPolicy,
    pub(crate) slots: Option<usize>,
    pub(crate) resume: bool,
    pub(crate) resume_id: Option<String>,
    pub(crate) continue_session: bool,
    pub(crate) fork: bool,
    pub(crate) provider: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) remote_url: Option<String>,
    pub(crate) remote_model: Option<String>,
    pub(crate) agent_profile: Option<String>,
    pub(crate) slash_command: Option<String>,
    pub(crate) reasoning_budget: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct AgentDispatchArgs {
    pub(crate) model_dir: PathBuf,
    pub(crate) arch: Option<String>,
    pub(crate) workdir: Option<PathBuf>,
    pub(crate) system: Option<String>,
    pub(crate) prompt: Option<String>,
    pub(crate) max_turns: Option<usize>,
    pub(crate) jsonl: bool,
    pub(crate) temp: Option<f32>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) sampling: CliSamplingStrategy,
    pub(crate) persistence: CliSessionPersistence,
    pub(crate) thinking: CliThinkingOverride,
    pub(crate) reasoning_budget: Option<usize>,
    pub(crate) timeout_secs: Option<u64>,
    pub(crate) backend: BackendKind,
    pub(crate) prerouter: CliPrerouterPolicy,
    pub(crate) approval: CliApprovalPolicy,
    pub(crate) slots: Option<usize>,
    pub(crate) resume: bool,
    pub(crate) resume_id: Option<String>,
    pub(crate) continue_session: bool,
    pub(crate) fork: bool,
    pub(crate) provider: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) remote_url: Option<String>,
    pub(crate) remote_model: Option<String>,
    pub(crate) agent_profile: Option<String>,
    pub(crate) slash_command: Option<String>,
}

pub(crate) fn dispatch_run(args: &GenerationDispatchArgs) -> Result<()> {
    let extra = cmd::run::CliRunMultimodalAndLoopFlags {
        images: args.images.clone(),
        audios: args.audios.clone(),
        videos: args.videos.clone(),
        loop_adapter: args.loop_adapter.clone(),
        loop_depth: args.loop_depth,
    };
    cmd::run::run_generation_with_multimodal_options(
        &cmd::RunArgs {
            model_dir: &args.model_dir,
            arch: args.arch.as_deref(),
            prompt: &args.prompt,
            max_tokens: args.max_tokens,
            temp: args.temp,
            top_p: args.top_p,
            top_k: args.top_k,
            min_p: args.min_p,
            repeat_penalty: args.repeat_penalty,
            stop: &args.stop,
            seed: args.seed,
            greedy: args.sampling.is_greedy(),
            thinking: args.thinking.is_enabled(),
            no_thinking: args.thinking.is_disabled(),
            reasoning_budget: args.reasoning_budget,
            backend: args.backend,
            no_prerouter: args.prerouter.is_disabled(),
            slots: args.slots,
            moe_prefetch: args.moe_prefetch,
            grammar_file: args.grammar_file.as_deref(),
            threads: args.threads,
            threads_batch: args.threads_batch,
            mlock: args.mlock,
            prefill_ondemand: args.prefill_ondemand,
        },
        &extra,
    )
}

pub(crate) fn dispatch_chat(args: &ChatDispatchArgs) -> Result<()> {
    tracing::debug!(
        agent_profile = ?args.agent_profile,
        slash_command = ?args.slash_command,
        "{LOG_DISPATCHING_CHAT_SESSION}"
    );
    let resume_opts = cmd::CliSessionResumeOptions {
        resume: args.resume,
        resume_id: args.resume_id.as_deref(),
        continue_session: args.continue_session,
        fork: args.fork,
    };
    if args.entry_mode == CliChatEntryMode::Agent {
        return cmd::run_agent_with_remote_and_resume(
            &cmd::AgentArgs {
                model_dir: &args.model_dir,
                arch: args.arch.as_deref(),
                workdir: None,
                system_prompt: args.system.as_deref(),
                prompt: args.slash_command.as_deref(),
                max_turns: None,
                jsonl: false,
                temp: args.temp,
                max_tokens: args.max_tokens,
                greedy: args.sampling.is_greedy(),
                ephemeral: args.persistence.is_ephemeral(),
                thinking: args.thinking.is_enabled(),
                no_thinking: args.thinking.is_disabled(),
                reasoning_budget: args.reasoning_budget,
                timeout_secs: None,
                backend: args.backend,
                no_prerouter: args.prerouter.is_disabled(),
                yolo: false,
                slots: args.slots,
                resume: resume_opts.should_attempt_resume(),
                agent_profile: args.agent_profile.as_deref(),
            },
            &resume_opts,
            args.provider.as_deref(),
            args.api_key.as_deref(),
            args.remote_url.as_deref(),
            args.remote_model.as_deref(),
        );
    }
    cmd::run_chat_with_resume_options(
        &cmd::ChatArgs {
            model_dir: &args.model_dir,
            arch: args.arch.as_deref(),
            system_prompt: args.system.as_deref(),
            temp: args.temp,
            max_tokens: args.max_tokens,
            greedy: args.sampling.is_greedy(),
            ephemeral: args.persistence.is_ephemeral(),
            thinking: args.thinking.is_enabled(),
            no_thinking: args.thinking.is_disabled(),
            reasoning_budget: args.reasoning_budget,
            backend: args.backend,
            no_prerouter: args.prerouter.is_disabled(),
            slots: args.slots,
            resume: resume_opts.should_attempt_resume(),
            provider: args.provider.as_deref(),
            api_key: args.api_key.as_deref(),
            remote_url: args.remote_url.as_deref(),
            remote_model: args.remote_model.as_deref(),
            agent_profile: args.agent_profile.as_deref(),
            initial_slash_command: args.slash_command.as_deref(),
        },
        &resume_opts,
    )
}

pub(crate) fn dispatch_agent(args: &AgentDispatchArgs) -> Result<()> {
    tracing::debug!(
        agent_profile = ?args.agent_profile,
        slash_command = ?args.slash_command,
        "{LOG_DISPATCHING_AGENT_SESSION}"
    );
    let resume_opts = cmd::CliSessionResumeOptions {
        resume: args.resume,
        resume_id: args.resume_id.as_deref(),
        continue_session: args.continue_session,
        fork: args.fork,
    };
    cmd::run_agent_with_remote_and_resume(
        &cmd::AgentArgs {
            model_dir: &args.model_dir,
            arch: args.arch.as_deref(),
            workdir: args.workdir.as_deref(),
            system_prompt: args.system.as_deref(),
            prompt: args.prompt.as_deref().or(args.slash_command.as_deref()),
            max_turns: args.max_turns,
            jsonl: args.jsonl,
            temp: args.temp,
            max_tokens: args.max_tokens,
            greedy: args.sampling.is_greedy(),
            ephemeral: args.persistence.is_ephemeral(),
            thinking: args.thinking.is_enabled(),
            no_thinking: args.thinking.is_disabled(),
            reasoning_budget: args.reasoning_budget,
            timeout_secs: args.timeout_secs,
            backend: args.backend,
            no_prerouter: args.prerouter.is_disabled(),
            yolo: args.approval.is_yolo(),
            slots: args.slots,
            resume: resume_opts.should_attempt_resume(),
            agent_profile: args.agent_profile.as_deref(),
        },
        &resume_opts,
        args.provider.as_deref(),
        args.api_key.as_deref(),
        args.remote_url.as_deref(),
        args.remote_model.as_deref(),
    )
}

fn apply_assigned_cloud_model(
    cfg: &flm_config::FlmConfig,
    assigned: &str,
    provider: &mut Option<String>,
    api_key: &mut Option<String>,
    remote_url: &mut Option<String>,
    remote_model: &mut Option<String>,
) {
    let stripped = assigned.trim_start_matches(CLOUD_MODEL_PREFIX);
    if let Some(rm) = cfg.model_tiers.remote_models.iter().find(|rm| {
        let resolved_id = rm.resolved_id();
        resolved_id.eq_ignore_ascii_case(assigned)
            || resolved_id.eq_ignore_ascii_case(stripped)
            || rm.resolved_remote_model_id().eq_ignore_ascii_case(stripped)
    }) {
        if remote_model.is_none() {
            *remote_model = Some(rm.resolved_remote_model_id().to_owned());
        }
        if provider.is_none() {
            *provider = Some(rm.preset.as_str().to_owned());
        }
        if remote_url.is_none() {
            *remote_url = Some(rm.resolved_endpoint_url());
        }
        if api_key.is_none()
            && let Some(resolved_key) = cmd::chat::resolve_remote_model_entry_api_key(rm, None)
        {
            *api_key = Some(resolved_key);
        }
    } else if remote_model.is_none() {
        *remote_model = Some(stripped.to_owned());
    }
}

fn apply_turn_routing_directive(
    directive: &flm_common::tiers::TurnRoutingDirective,
    workdir: Option<&std::path::Path>,
    model_dir: &mut PathBuf,
    remote: (
        &mut Option<String>,
        &mut Option<String>,
        &mut Option<String>,
        &mut Option<String>,
    ),
) {
    let (provider, api_key, remote_url, remote_model) = remote;
    let default_wd =
        std::env::current_dir().unwrap_or_else(|_err| PathBuf::from(CURRENT_DIR_FALLBACK));
    let wd = workdir.unwrap_or(default_wd.as_path());
    match directive {
        flm_common::tiers::TurnRoutingDirective::PinModel { model_id, .. } => {
            match flm_config::ConfigLoader::new().with_workdir(wd).load() {
                Ok(loaded) => {
                    apply_assigned_cloud_model(
                        &loaded.config,
                        model_id,
                        provider,
                        api_key,
                        remote_url,
                        remote_model,
                    );
                }
                Err(err) => {
                    tracing::debug!(error = %err, "{LOG_LOAD_CONFIG_PIN_TIER_FAILED}");
                    if remote_model.is_none() {
                        *remote_model = Some(model_id.clone());
                    }
                }
            }
        }
        flm_common::tiers::TurnRoutingDirective::PinTier { tier, .. } => {
            match flm_config::ConfigLoader::new().with_workdir(wd).load() {
                Ok(loaded) => {
                    let (effective_roster, path_map) =
                        cmd::models_cmd::resolve_effective_local_tier_roster(
                            &loaded.config.model_tiers,
                        );
                    if let Some(assigned) = effective_roster.get(*tier) {
                        if tier.is_cloud() || assigned.starts_with(CLOUD_MODEL_PREFIX) {
                            apply_assigned_cloud_model(
                                &loaded.config,
                                assigned,
                                provider,
                                api_key,
                                remote_url,
                                remote_model,
                            );
                        } else {
                            (*remote_model, *provider, *api_key, *remote_url) =
                                (None, None, None, None);
                            if let Some(mapped_path) = path_map.get(assigned) {
                                model_dir.clone_from(mapped_path);
                            } else {
                                let candidate = PathBuf::from(DEFAULT_MODELS_DIR).join(assigned);
                                if candidate.exists() {
                                    *model_dir = candidate;
                                } else if PathBuf::from(assigned).exists() {
                                    *model_dir = PathBuf::from(assigned);
                                }
                            }
                        }
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "{LOG_LOAD_CONFIG_PIN_TIER_FAILED}");
                }
            }
        }
        flm_common::tiers::TurnRoutingDirective::SmartSchedule { cloud_policy } => {
            match cloud_policy {
                flm_common::tiers::TurnCloudPolicy::DisableCloud => {
                    (*remote_model, *provider, *api_key, *remote_url) = (None, None, None, None);
                }
                flm_common::tiers::TurnCloudPolicy::ForceCloudWithPreAgent
                | flm_common::tiers::TurnCloudPolicy::ForceCloudDirect => {
                    if remote_model.is_none() {
                        match flm_config::ConfigLoader::new().with_workdir(wd).load() {
                            Ok(loaded) => {
                                if let Some(assigned) = loaded
                                    .config
                                    .model_tiers
                                    .active
                                    .get(flm_common::tiers::ModelTierSlot::LargeCloud)
                                    .or_else(|| {
                                        loaded
                                            .config
                                            .model_tiers
                                            .active
                                            .get(flm_common::tiers::ModelTierSlot::SmallCloud)
                                    })
                                {
                                    apply_assigned_cloud_model(
                                        &loaded.config,
                                        assigned,
                                        provider,
                                        api_key,
                                        remote_url,
                                        remote_model,
                                    );
                                }
                            }
                            Err(err) => {
                                tracing::debug!(error = %err, "{LOG_LOAD_CONFIG_FORCE_CLOUD_FAILED}");
                            }
                        }
                    }
                }
                flm_common::tiers::TurnCloudPolicy::Auto => {}
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct InteractiveDispatchContext<'a> {
    pub(crate) backend: BackendKind,
    pub(crate) no_prerouter: bool,
    pub(crate) prefill_ondemand: bool,
    pub(crate) moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
    pub(crate) resume_id: Option<&'a str>,
    pub(crate) continue_session: bool,
    pub(crate) fork: bool,
    pub(crate) agent_profile: Option<&'a str>,
    pub(crate) slash_command: Option<&'a str>,
}

fn dispatch_chat_command(cmd: Commands, ctx: &InteractiveDispatchContext<'_>) -> Result<()> {
    let Commands::Chat {
        subcommand,
        mut model_dir,
        arch,
        system,
        temp,
        mut max_tokens,
        greedy,
        ephemeral,
        agent,
        mut thinking,
        mut no_thinking,
        slots,
        resume,
        mut provider,
        mut api_key,
        mut remote_url,
        mut remote_model,
        tier,
        cloud_policy,
        reasoning_budget,
    } = cmd
    else {
        return Err(flm_common::Error::Config(
            "Expected Commands::Chat in dispatch_chat_command".to_owned(),
        ));
    };
    let forwarded_chat_reasoning_budget = match reasoning_budget {
        Some(0) => {
            (no_thinking, thinking) = (true, false);
            None
        }
        Some(budget) => {
            (thinking, no_thinking) = (true, false);
            if let Some(m) = max_tokens {
                max_tokens = Some(m.max(budget));
            }
            Some(budget)
        }
        None => None,
    };
    if let Some(cmd::chat::ChatSubcommand::Fork(fork_args)) = subcommand {
        let (store_dir, _guard) = cmd::chat::resolve_store_dir(ephemeral);
        let workdir = std::env::current_dir().unwrap_or_else(|_err| PathBuf::from("."));
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| flm_common::Error::Config(format!("tokio runtime error: {e}")))?;
        return rt.block_on(cmd::chat::run_chat_fork(fork_args, &store_dir, &workdir));
    }
    let directive = cmd::parse_cli_turn_routing_directive(
        tier.as_deref(),
        cloud_policy.as_deref(),
        remote_model.as_deref(),
    )?;
    tracing::debug!(?directive, "Resolved chat turn routing directive");
    apply_turn_routing_directive(
        &directive,
        None,
        &mut model_dir,
        (
            &mut provider,
            &mut api_key,
            &mut remote_url,
            &mut remote_model,
        ),
    );
    dispatch_chat(&ChatDispatchArgs {
        model_dir,
        arch,
        system,
        temp,
        max_tokens,
        sampling: CliSamplingStrategy::from_greedy(greedy),
        persistence: CliSessionPersistence::from_ephemeral(ephemeral),
        entry_mode: CliChatEntryMode::from_agent_flag(agent),
        thinking: CliThinkingOverride::from_flags(thinking, no_thinking),
        backend: ctx.backend,
        prerouter: CliPrerouterPolicy::from_no_prerouter(ctx.no_prerouter),
        slots,
        resume: resume || ctx.continue_session || ctx.resume_id.is_some(),
        resume_id: ctx.resume_id.map(str::to_owned),
        continue_session: ctx.continue_session,
        fork: ctx.fork,
        provider,
        api_key,
        remote_url,
        remote_model,
        agent_profile: ctx.agent_profile.map(str::to_owned),
        slash_command: ctx.slash_command.map(str::to_owned),
        reasoning_budget: forwarded_chat_reasoning_budget,
    })
}

fn resolve_headless_cli_auto_tier(
    workdir: Option<&std::path::Path>,
    prompt_text: &str,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    ephemeral: bool,
    model_dir: &mut PathBuf,
) -> Option<String> {
    let default_wd =
        std::env::current_dir().unwrap_or_else(|_err| PathBuf::from(CURRENT_DIR_FALLBACK));
    let wd = workdir.unwrap_or(default_wd.as_path());
    let loaded = match flm_config::ConfigLoader::new().with_workdir(wd).load() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::debug!(error = %err, "auto-tier config load failed");
            return None;
        }
    };
    let (roster, path_map) =
        cmd::models_cmd::resolve_effective_local_tier_roster(&loaded.config.model_tiers);
    let mut populated_local: Vec<(flm_common::tiers::ModelTierSlot, String, PathBuf)> =
        flm_common::tiers::ModelTierSlot::LOCAL_TIERS
            .into_iter()
            .filter_map(|slot| {
                let mid = roster.get(slot)?;
                let p = path_map.get(mid)?.clone();
                Some((slot, mid.to_owned(), p))
            })
            .collect();
    if populated_local.is_empty() {
        return None;
    }
    let (initial_slot, initial_id, initial_path) = populated_local.remove(0);
    if populated_local.is_empty() {
        *model_dir = initial_path;
        return None;
    }
    let higher_tiers: Vec<(flm_common::tiers::ModelTierSlot, String)> = populated_local
        .iter()
        .map(|(slot, mid, _)| (*slot, mid.clone()))
        .collect();
    let triage_backend: std::sync::Arc<dyn flm_agent::InferenceBackend> =
        if cmd::strata_cmd::is_strata_pack(&initial_path) {
            match cmd::strata_cmd::load_strata_backend(&initial_path, backend) {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(error = %err, model = %initial_id, "failed loading Strata triage backend");
                    *model_dir = initial_path;
                    return None;
                }
            }
        } else {
            match cmd::chat::build_local_runtime_session(
                &initial_path,
                None,
                backend,
                no_prerouter,
                slots,
                ephemeral,
                false,
            ) {
                Ok((b, _plan)) => b,
                Err(err) => {
                    tracing::warn!(error = %err, model = %initial_id, "failed loading local triage backend");
                    *model_dir = initial_path;
                    return None;
                }
            }
        };
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            tracing::warn!(error = %err, "failed building tokio runtime for CLI auto-tier triage");
            *model_dir = initial_path;
            return None;
        }
    };
    let (raw_decision, attempts, _usage) = rt.block_on(
        flm_chat::tier_router::execute_pre_agent_triage_with_retries(
            &flm_chat::tier_router::PreAgentTriageRequest {
                pre_agent_backend: &triage_backend,
                current_tier: initial_slot,
                current_model_id: &initial_id,
                available_higher_tiers: &higher_tiers,
                tiers_cfg: &loaded.config.model_tiers,
                active_local_model_id: Some(&initial_id),
                has_free_prefill_space: false,
                user_request: prompt_text,
                max_retries: loaded.config.model_tiers.max_triage_retries,
            },
        ),
    );
    let decision = flm_chat::tier_router::enforce_tool_intent_triage_floor(
        prompt_text,
        raw_decision,
        &higher_tiers,
    );
    drop(rt);
    drop(triage_backend);
    match decision {
        flm_common::tiers::TriageDecision::DirectReply { response, .. } => {
            tracing::info!(
                tier = initial_slot.as_str(),
                model = %initial_id,
                attempts,
                "CLI auto-tier triage answered directly on initial tier"
            );
            Some(response)
        }
        flm_common::tiers::TriageDecision::ContinueWithTools { .. } => {
            tracing::info!(
                tier = initial_slot.as_str(),
                model = %initial_id,
                attempts,
                "CLI auto-tier triage continuing with tools on initial tier"
            );
            *model_dir = initial_path;
            None
        }
        flm_common::tiers::TriageDecision::RouteToTier { target_tier, .. } => {
            if let Some((_, target_id, target_path)) = populated_local
                .into_iter()
                .find(|(s, _, _)| *s == target_tier)
            {
                tracing::info!(
                    tier = target_tier.as_str(),
                    model = %target_id,
                    attempts,
                    "CLI auto-tier triage escalated headless agent turn"
                );
                *model_dir = target_path;
            } else {
                *model_dir = initial_path;
            }
            None
        }
    }
}

fn dispatch_agent_command(cmd: Commands, ctx: &InteractiveDispatchContext<'_>) -> Result<()> {
    let Commands::Agent {
        mut model_dir,
        arch,
        workdir,
        system,
        prompt,
        jsonl,
        temp,
        mut max_tokens,
        greedy,
        ephemeral,
        mut thinking,
        mut no_thinking,
        yolo,
        slots,
        resume,
        mut provider,
        mut api_key,
        mut remote_url,
        mut remote_model,
        tier,
        cloud_policy,
        reasoning_budget,
        timeout_secs,
    } = cmd
    else {
        return Err(flm_common::Error::Config(
            "Expected Commands::Agent in dispatch_agent_command".to_owned(),
        ));
    };
    let max_turns = cmd::chat::active_cli_headless_ci_options()
        .and_then(|o| o.max_turns)
        .map(|n| n as usize);
    let forwarded_agent_reasoning_budget = match reasoning_budget {
        Some(0) => {
            (no_thinking, thinking) = (true, false);
            None
        }
        Some(budget) => {
            (thinking, no_thinking) = (true, false);
            if let Some(m) = max_tokens {
                max_tokens = Some(m.max(budget));
            }
            Some(budget)
        }
        None => None,
    };
    let directive = cmd::parse_cli_turn_routing_directive(
        tier.as_deref(),
        cloud_policy.as_deref(),
        remote_model.as_deref(),
    )?;
    tracing::debug!(?directive, "Resolved agent turn routing directive");
    apply_turn_routing_directive(
        &directive,
        workdir.as_deref(),
        &mut model_dir,
        (
            &mut provider,
            &mut api_key,
            &mut remote_url,
            &mut remote_model,
        ),
    );
    let piped_stdin = if cmd::agent::should_read_agent_piped_stdin(prompt.is_some()) {
        cmd::agent::read_non_tty_piped_stdin()
    } else {
        None
    };
    let effective_prompt = cmd::agent::resolve_agent_prompt_with_piped_stdin(
        prompt.as_deref(),
        piped_stdin.as_deref(),
    );
    let explicit_auto_tier = tier
        .as_deref()
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("auto"));
    if explicit_auto_tier
        && provider.is_none()
        && remote_model.is_none()
        && let Some(ref prompt_text) = effective_prompt
        && let Some(direct_reply) = resolve_headless_cli_auto_tier(
            workdir.as_deref(),
            prompt_text,
            ctx.backend,
            ctx.no_prerouter,
            slots,
            ephemeral,
            &mut model_dir,
        )
    {
        if jsonl {
            #[derive(serde::Serialize)]
            struct AutoTierDirectReplyEvent<'a> {
                event: &'static str,
                tier: &'static str,
                response: &'a str,
            }
            flm_cli::out_jsonl!(&AutoTierDirectReplyEvent {
                event: "auto_tier_direct_reply",
                tier: flm_common::tiers::ModelTierSlot::Tiny.as_str(),
                response: &direct_reply,
            });
        } else {
            flm_cli::out_println!("{direct_reply}");
        }
        return Ok(());
    }
    dispatch_agent(&AgentDispatchArgs {
        model_dir,
        arch,
        workdir,
        system,
        prompt: effective_prompt,
        max_turns,
        jsonl,
        temp,
        max_tokens,
        sampling: CliSamplingStrategy::from_greedy(greedy),
        persistence: CliSessionPersistence::from_ephemeral(ephemeral),
        thinking: CliThinkingOverride::from_flags(thinking, no_thinking),
        reasoning_budget: forwarded_agent_reasoning_budget,
        timeout_secs,
        backend: ctx.backend,
        prerouter: CliPrerouterPolicy::from_no_prerouter(ctx.no_prerouter),
        approval: CliApprovalPolicy::from_yolo(yolo),
        slots,
        resume: resume || ctx.continue_session || ctx.resume_id.is_some(),
        resume_id: ctx.resume_id.map(str::to_owned),
        continue_session: ctx.continue_session,
        fork: ctx.fork,
        provider,
        api_key,
        remote_url,
        remote_model,
        agent_profile: ctx.agent_profile.map(str::to_owned),
        slash_command: ctx.slash_command.map(str::to_owned),
    })
}

pub(crate) fn dispatch_text_or_agent_command(
    cmd: Commands,
    ctx: &InteractiveDispatchContext<'_>,
) -> Result<()> {
    match cmd {
        Commands::Run {
            model_dir,
            arch,
            prompt,
            mut max_tokens,
            temp,
            top_p,
            top_k,
            min_p,
            repeat_penalty,
            stop,
            seed,
            greedy,
            mut thinking,
            mut no_thinking,
            slots,
            reasoning_budget,
            grammar_file,
            threads,
            threads_batch,
            mlock,
            image,
            audio,
            video,
            loop_adapter,
            loop_depth,
        } => {
            let forwarded_run_reasoning_budget = match reasoning_budget {
                Some(0) => {
                    (no_thinking, thinking) = (true, false);
                    None
                }
                Some(budget) => {
                    (thinking, no_thinking) = (true, false);
                    if max_tokens <= budget && !raw_cli_specified_max_tokens() {
                        max_tokens = budget.saturating_add(DEFAULT_RUN_REASONING_ANSWER_HEADROOM);
                    } else {
                        max_tokens = max_tokens.max(budget);
                    }
                    Some(budget)
                }
                None => None,
            };
            dispatch_run(&GenerationDispatchArgs {
                model_dir,
                arch,
                prompt,
                max_tokens,
                temp,
                top_p,
                top_k,
                min_p,
                repeat_penalty,
                stop,
                seed,
                sampling: CliSamplingStrategy::from_greedy(greedy),
                thinking: CliThinkingOverride::from_flags(thinking, no_thinking),
                reasoning_budget: forwarded_run_reasoning_budget,
                backend: ctx.backend,
                prerouter: CliPrerouterPolicy::from_no_prerouter(ctx.no_prerouter),
                slots,
                moe_prefetch: ctx.moe_prefetch,
                grammar_file,
                threads,
                threads_batch,
                mlock,
                prefill_ondemand: ctx.prefill_ondemand,
                images: image,
                audios: audio,
                videos: video,
                loop_adapter,
                loop_depth,
            })
        }
        chat @ Commands::Chat { .. } => dispatch_chat_command(chat, ctx),
        agent @ Commands::Agent { .. } => dispatch_agent_command(agent, ctx),
        _ => Err(flm_common::Error::Config(
            ERR_INVALID_INTERACTIVE_ROUTING.to_owned(),
        )),
    }
}
