#![forbid(unsafe_code)]
//! Proactive Heartbeat (`flm heartbeat`) and Messaging Channels / Webhooks (`flm channels`)
//! CLI subcommands (`L138.H.1`, `docs/design/personal_assistant_and_channels.md` §9.1).

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    future::Future,
    path::{Path, PathBuf},
};

use clap::{Args, Subcommand};
use flm_common::{Error, Result};
use flm_config::{
    CONFIG_FILE_NAME, ChannelConfig, ConfigLoader, DEFAULT_HEARTBEAT_CHECKLIST_PATH,
    DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT, DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
    DEFAULT_WEBHOOK_SIGNATURE_HEADER, FlmConfig, HeartbeatConfig, HeartbeatTickOutcome,
    WEBHOOK_AUTHORIZATION_HEADER, WebhookEndpointConfig,
};
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_HEARTBEAT_TICK_HOUR_UTC, DEFAULT_HEARTBEAT_TICK_MINUTE_UTC, FLM_DIR_NAME, emit_report,
    fmt_err, resolve_workdir_or_current,
};

const SECS_PER_HOUR_U64: u64 = 3_600;
const SECS_PER_MINUTE_U64: u64 = 60;
const MS_PER_SECOND_U64: u64 = 1_000;
const HOURS_PER_DAY_U8: u8 = 24;
const MINUTES_PER_HOUR_U8: u8 = 60;

/// Normalized Stage 0 / Stage 1 action outcome for `flm heartbeat tick` (`L138.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeartbeatStageAction {
    /// Stage 0 completed with no escalation (`ok` / `none`).
    Ok,
    /// Tick was suppressed because the current UTC hour falls inside `quiet_hours_utc`.
    QuietHoursSuppressed,
    /// Stage 0 requested waking the main conversation via `AgentInbox`.
    Wake,
}

/// CLI arguments for `flm heartbeat` (`L138.H.1`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct HeartbeatCliArgs {
    /// Optional workspace root directory override.
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
    /// Subcommand to execute (`status`, `tick`).
    #[command(subcommand)]
    pub command: Option<HeartbeatSubcommand>,
}

/// Subcommands for `flm heartbeat` (`L138.H.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum HeartbeatSubcommand {
    /// Displays `[heartbeat]` configuration and checklist/gatekeeper file status.
    Status,
    /// Executes an immediate Stage 0 / Stage 1 heartbeat check-in tick.
    Tick {
        /// Simulated UTC hour (`0..24`).
        #[arg(long, default_value_t = DEFAULT_HEARTBEAT_TICK_HOUR_UTC)]
        hour_utc: u8,
        /// Simulated UTC minute (`0..60`).
        #[arg(long, default_value_t = DEFAULT_HEARTBEAT_TICK_MINUTE_UTC)]
        minute_utc: u8,
    },
}

/// Structured report returned by [`execute_heartbeat_command`] (`L138.H.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatCommandReport {
    /// Executed subcommand (`"status"` or `"tick"`).
    pub action: String,
    /// Human-readable formatted output.
    pub formatted_output: String,
    /// Active `[heartbeat]` configuration.
    pub config: HeartbeatConfig,
    /// Resolved path to `HEARTBEAT.md`.
    pub checklist_path: PathBuf,
    /// Whether `checklist_path` exists on disk.
    pub checklist_exists: bool,
    /// Resolved path to `.flm/heartbeat.py`.
    pub gatekeeper_path: PathBuf,
    /// Whether `gatekeeper_path` exists on disk.
    pub gatekeeper_exists: bool,
    /// Normalized Stage 0 action when `action == "tick"`.
    pub stage_action: Option<HeartbeatStageAction>,
    /// Optional wake reason emitted by Stage 0.
    pub wake_reason: Option<String>,
    /// Full tick outcome receipt when `action == "tick"`.
    pub tick_outcome: Option<HeartbeatTickOutcome>,
}

fn load_workspace_flm_config(workdir: &Path) -> Result<FlmConfig> {
    for candidate in [
        workdir.join(FLM_DIR_NAME).join(CONFIG_FILE_NAME),
        workdir.join(CONFIG_FILE_NAME),
    ] {
        if candidate.is_file() {
            let raw = std::fs::read_to_string(&candidate).map_err(Error::Io)?;
            return FlmConfig::from_toml(&raw).map_err(|e| Error::Config(e.to_string()));
        }
    }
    match ConfigLoader::new().with_workdir(workdir).load() {
        Ok(loaded) => Ok(loaded.config),
        Err(err) => {
            tracing::debug!(error = %err, "ConfigLoader failed in assistant_cmd; using default");
            Ok(FlmConfig::default())
        }
    }
}

fn resolve_rel_or_abs(workdir: &Path, rel: Option<&Path>, default_rel: &str) -> PathBuf {
    let c = rel.unwrap_or_else(|| Path::new(default_rel));
    if c.is_absolute() {
        c.to_path_buf()
    } else {
        workdir.join(c)
    }
}

fn run_async_blocking<F, T>(fut: F) -> Result<T>
where
    F: Future<Output = Result<T>> + Send,
    T: Send,
{
    let build_and_run = |f: F| -> Result<T> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(Error::Io)?
            .block_on(f)
    };
    match tokio::runtime::Handle::try_current() {
        Ok(_handle) => std::thread::scope(|s| {
            s.spawn(move || build_and_run(fut))
                .join()
                .map_err(|_panic| Error::Config("heartbeat worker thread panicked".to_owned()))?
        }),
        Err(err) => {
            tracing::debug!(error = %err, "No active tokio runtime in run_async_blocking; building current-thread runtime");
            build_and_run(fut)
        }
    }
}

/// Executes a `flm heartbeat` subcommand against `workdir` (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if workspace configuration loading, directory creation, or
/// heartbeat tick evaluation fails.
pub fn execute_heartbeat_command(
    args: &HeartbeatCliArgs,
    workdir: &Path,
) -> Result<HeartbeatCommandReport> {
    let hb_cfg = load_workspace_flm_config(workdir)?.heartbeat;
    let cpath = resolve_rel_or_abs(
        workdir,
        hb_cfg.checklist_path.as_deref(),
        DEFAULT_HEARTBEAT_CHECKLIST_PATH,
    );
    let gpath = resolve_rel_or_abs(
        workdir,
        hb_cfg.gatekeeper_script.as_deref(),
        DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT,
    );
    let (cexists, gexists) = (cpath.is_file(), gpath.is_file());
    let mut rep = HeartbeatCommandReport {
        action: "status".to_owned(),
        formatted_output: String::new(),
        config: hb_cfg.clone(),
        checklist_path: cpath.clone(),
        checklist_exists: cexists,
        gatekeeper_path: gpath.clone(),
        gatekeeper_exists: gexists,
        stage_action: None,
        wake_reason: None,
        tick_outcome: None,
    };
    match args.command.clone().unwrap_or(HeartbeatSubcommand::Status) {
        HeartbeatSubcommand::Status => {
            let (en, iv, tgt, qh) = (
                hb_cfg.enabled,
                hb_cfg.interval_secs,
                &hb_cfg.target_conversation_id,
                hb_cfg.quiet_hours_utc,
            );
            let (cd, gd) = (cpath.display(), gpath.display());
            rep.formatted_output = format!(
                "Heartbeat: enabled={en} interval={iv}s target={tgt} quiet_hours={qh:?} checklist={cd} (exists={cexists}) gatekeeper={gd} (exists={gexists})"
            );
            Ok(rep)
        }
        HeartbeatSubcommand::Tick {
            hour_utc,
            minute_utc,
        } => {
            let mut eval_cfg = hb_cfg;
            eval_cfg.enabled = true;
            let now_ms = (u64::from(hour_utc % HOURS_PER_DAY_U8) * SECS_PER_HOUR_U64
                + u64::from(minute_utc % MINUTES_PER_HOUR_U8) * SECS_PER_MINUTE_U64)
                * MS_PER_SECOND_U64;
            let sdir = workdir.join(FLM_DIR_NAME);
            std::fs::create_dir_all(&sdir).map_err(Error::Io)?;
            let w_owned = workdir.to_path_buf();
            let outcome = run_async_blocking(async move {
                let sched = flm_chat::scripts::ScriptScheduler::open(&sdir)
                    .map_err(|e| Error::Config(e.to_string()))?;
                sched
                    .evaluate_heartbeat_tick(&eval_cfg, &w_owned, now_ms, None)
                    .await
                    .map_err(|e| Error::Config(e.to_string()))
            })?;
            let s0_wake = outcome
                .stage0
                .as_ref()
                .is_some_and(|s| s.action.should_wake());
            let act = if outcome.suppressed_by_quiet_hours {
                HeartbeatStageAction::QuietHoursSuppressed
            } else if outcome.escalated_to_inbox || s0_wake {
                HeartbeatStageAction::Wake
            } else {
                HeartbeatStageAction::Ok
            };
            let reason = outcome
                .stage0
                .as_ref()
                .and_then(|s| s.reason.clone())
                .or_else(|| outcome.inbox_message.as_ref().map(|m| m.body.clone()));
            let esc = outcome.escalated_to_inbox;
            "tick".clone_into(&mut rep.action);
            rep.formatted_output =
                format!("Heartbeat tick: action={act:?} escalated={esc} reason={reason:?}");
            rep.stage_action = Some(act);
            rep.wake_reason = reason;
            rep.tick_outcome = Some(outcome);
            Ok(rep)
        }
    }
}

/// Runs `flm heartbeat` and prints human or JSON output (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_heartbeat_command`] fails.
pub fn run_heartbeat_cmd(
    args: &HeartbeatCliArgs,
    json_output: bool,
) -> Result<HeartbeatCommandReport> {
    let rep =
        execute_heartbeat_command(args, &resolve_workdir_or_current(args.workdir.as_deref()))?;
    let text = rep.formatted_output.clone();
    Ok(emit_report(rep, &text, json_output))
}

/// CLI arguments for `flm channels` (`L138.H.1`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct ChannelsCliArgs {
    /// Optional workspace root directory override.
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
    /// Subcommand to execute (`status`, `webhook-add`, `webhook-remove`).
    #[command(subcommand)]
    pub command: Option<ChannelsSubcommand>,
}

/// Subcommands for `flm channels` (`L138.H.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum ChannelsSubcommand {
    /// Displays `[channels]` gateway status and `[webhooks.<hook_id>]` endpoints.
    #[command(visible_alias = "list", visible_alias = "ls")]
    Status,
    /// Adds or updates an inbound HTTP webhook endpoint under `[webhooks.<hook_id>]`.
    #[command(name = "webhook-add")]
    WebhookAdd {
        /// Webhook endpoint identifier (`hook_id`).
        hook_id: String,
        /// Secret key name for HMAC-SHA256 or Bearer verification.
        #[arg(long)]
        secret_key_name: String,
        /// HTTP header carrying the HMAC signature or `Authorization` bearer token.
        #[arg(long, default_value = DEFAULT_WEBHOOK_SIGNATURE_HEADER)]
        signature_header: String,
        /// Target conversation ID woken by verified webhook deliveries.
        #[arg(long, default_value = DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID)]
        target_conversation_id: String,
        /// Optional tool allowlist override (`--allow-tool <tool>`).
        #[arg(long = "allow-tool")]
        allowed_tools: Vec<String>,
    },
    /// Removes an inbound HTTP webhook endpoint from `[webhooks.<hook_id>]`.
    #[command(name = "webhook-remove", visible_alias = "webhook-rm")]
    WebhookRemove {
        /// Webhook endpoint identifier (`hook_id`).
        hook_id: String,
    },
}

/// Summary status for a single messaging bot gateway (`telegram`, `slack`, `discord`, `webhook_chat`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelGatewaySummary {
    /// Channel identifier (`"telegram"`, `"slack"`, `"discord"`, `"webhook_chat"`).
    pub channel: String,
    /// Whether the gateway is enabled.
    pub enabled: bool,
    /// Configured secret key name holding the bot token.
    pub bot_token_secret: String,
    /// Authorized external sender IDs.
    pub allowed_sender_ids: Vec<String>,
}

impl ChannelGatewaySummary {
    fn new(name: &str, enabled: bool, secret: &str, allowlist: &[String]) -> Self {
        Self {
            channel: name.to_owned(),
            enabled,
            bot_token_secret: secret.to_owned(),
            allowed_sender_ids: allowlist.to_vec(),
        }
    }
}

/// Structured report returned by [`execute_channels_command`] (`L138.H.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelsCommandReport {
    /// Executed subcommand (`"status"`, `"webhook-add"`, `"webhook-remove"`).
    pub action: String,
    /// Human-readable formatted output.
    pub formatted_output: String,
    /// Path to `agent.toml`.
    pub agent_toml_path: PathBuf,
    /// Active `[channels]` configuration.
    pub channels: ChannelConfig,
    /// Per-gateway status summaries.
    pub gateway_summaries: Vec<ChannelGatewaySummary>,
    /// Active `[webhooks.<hook_id>]` table.
    pub webhooks: BTreeMap<String, WebhookEndpointConfig>,
    /// Added or removed `hook_id`, if applicable.
    pub modified_hook_id: Option<String>,
}

impl ChannelsCommandReport {
    fn from_cfg(act: &str, out: String, path: PathBuf, cfg: FlmConfig, id: Option<String>) -> Self {
        let gateway_summaries = build_gateway_summaries(&cfg.channels);
        Self {
            action: act.to_owned(),
            formatted_output: out,
            agent_toml_path: path,
            channels: cfg.channels,
            gateway_summaries,
            webhooks: cfg.webhooks,
            modified_hook_id: id,
        }
    }
}

fn build_gateway_summaries(ch: &ChannelConfig) -> Vec<ChannelGatewaySummary> {
    let (tg, sl, dc, wc) = (&ch.telegram, &ch.slack, &ch.discord, &ch.webhook_chat);
    vec![
        ChannelGatewaySummary::new(
            "telegram",
            tg.enabled,
            &tg.bot_token_secret,
            &tg.allowed_sender_ids,
        ),
        ChannelGatewaySummary::new(
            "slack",
            sl.enabled,
            &sl.bot_token_secret,
            &sl.allowed_sender_ids,
        ),
        ChannelGatewaySummary::new(
            "discord",
            dc.enabled,
            &dc.bot_token_secret,
            &dc.allowed_sender_ids,
        ),
        ChannelGatewaySummary::new(
            "webhook_chat",
            wc.enabled,
            &wc.secret_key_name,
            &wc.allowed_sender_ids,
        ),
    ]
}

fn persist_workspace_flm_config(agent_toml_path: &Path, cfg: &FlmConfig) -> Result<()> {
    if let Some(parent) = agent_toml_path.parent() {
        std::fs::create_dir_all(parent).map_err(Error::Io)?;
    }
    let toml_text = cfg.to_toml().map_err(|e| Error::Config(e.to_string()))?;
    let verified_cfg =
        FlmConfig::from_toml(&toml_text).map_err(|e| Error::Config(e.to_string()))?;
    tracing::trace!(
        schema_version = verified_cfg.schema_version,
        "verified serialized agent.toml"
    );
    std::fs::write(agent_toml_path, toml_text.as_bytes()).map_err(Error::Io)
}

fn format_channels_status_text(cfg: &FlmConfig) -> Result<String> {
    let summaries = build_gateway_summaries(&cfg.channels);
    let mut out = String::new();
    writeln!(out, "Messaging channels:").map_err(fmt_err)?;
    for gw in &summaries {
        let (c, en, sec, al) = (
            &gw.channel,
            gw.enabled,
            &gw.bot_token_secret,
            &gw.allowed_sender_ids,
        );
        writeln!(out, "- {c}: enabled={en} secret={sec:?} allowlist={al:?}").map_err(fmt_err)?;
    }
    writeln!(out, "Webhooks ({}):", cfg.webhooks.len()).map_err(fmt_err)?;
    for (id, wh) in &cfg.webhooks {
        let (en, sec, hdr) = (wh.enabled, &wh.secret_key_name, &wh.signature_header);
        let (tgt, tls) = (&wh.target_conversation_id, &wh.allowed_tools_override);
        writeln!(
            out,
            "- {id}: enabled={en} secret={sec} header={hdr} target={tgt} tools={tls:?}"
        )
        .map_err(fmt_err)?;
    }
    Ok(out.trim_end().to_owned())
}

/// Executes a `flm channels` subcommand against `workdir` (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if workspace configuration loading, validation, or persistence fails.
pub fn execute_channels_command(
    args: &ChannelsCliArgs,
    workdir: &Path,
) -> Result<ChannelsCommandReport> {
    let agent_toml_path = workdir.join(FLM_DIR_NAME).join(CONFIG_FILE_NAME);
    let mut cfg = load_workspace_flm_config(workdir)?;
    match args.command.clone().unwrap_or(ChannelsSubcommand::Status) {
        ChannelsSubcommand::Status => {
            let text = format_channels_status_text(&cfg)?;
            Ok(ChannelsCommandReport::from_cfg(
                "status",
                text,
                agent_toml_path,
                cfg,
                None,
            ))
        }
        ChannelsSubcommand::WebhookAdd {
            hook_id,
            secret_key_name,
            signature_header,
            target_conversation_id,
            allowed_tools,
        } => {
            let trimmed_id = hook_id.trim();
            if trimmed_id.is_empty() || secret_key_name.trim().is_empty() {
                return Err(Error::Config(
                    "webhook-add requires non-empty `hook_id` and `--secret-key-name`".to_owned(),
                ));
            }
            let norm_header = if signature_header.eq_ignore_ascii_case("bearer") {
                WEBHOOK_AUTHORIZATION_HEADER.to_owned()
            } else {
                signature_header
            };
            let ep = WebhookEndpointConfig {
                enabled: true,
                auth: None,
                secret_key_name,
                signature_header: norm_header,
                target_conversation_id,
                allowed_tools_override: (!allowed_tools.is_empty()).then_some(allowed_tools),
            };
            cfg.webhooks.insert(trimmed_id.to_owned(), ep);
            persist_workspace_flm_config(&agent_toml_path, &cfg)?;
            let msg = format!(
                "Added webhook `{trimmed_id}` to `{}`.",
                agent_toml_path.display()
            );
            let id_opt = Some(trimmed_id.to_owned());
            Ok(ChannelsCommandReport::from_cfg(
                "webhook-add",
                msg,
                agent_toml_path,
                cfg,
                id_opt,
            ))
        }
        ChannelsSubcommand::WebhookRemove { hook_id } => {
            let trimmed_id = hook_id.trim();
            if cfg.webhooks.remove(trimmed_id).is_none() {
                let pdisp = agent_toml_path.display();
                return Err(Error::Config(format!(
                    "webhook `{trimmed_id}` not found in `{pdisp}`"
                )));
            }
            persist_workspace_flm_config(&agent_toml_path, &cfg)?;
            let msg = format!(
                "Removed webhook `{trimmed_id}` from `{}`.",
                agent_toml_path.display()
            );
            let id_opt = Some(trimmed_id.to_owned());
            Ok(ChannelsCommandReport::from_cfg(
                "webhook-remove",
                msg,
                agent_toml_path,
                cfg,
                id_opt,
            ))
        }
    }
}

/// Runs `flm channels` and prints human or JSON output (`L138.H.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_channels_command`] fails.
pub fn run_channels_cmd(
    args: &ChannelsCliArgs,
    json_output: bool,
) -> Result<ChannelsCommandReport> {
    let rep = execute_channels_command(args, &resolve_workdir_or_current(args.workdir.as_deref()))?;
    let text = rep.formatted_output.clone();
    Ok(emit_report(rep, &text, json_output))
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser, Debug)]
    struct TestChannelsParser {
        #[command(flatten)]
        args: ChannelsCliArgs,
    }

    #[test]
    fn test_channels_cli_list_and_ls_aliases() {
        let parsed_list = TestChannelsParser::try_parse_from(["flm-channels", "list"])
            .expect("`flm channels list` must parse as ChannelsSubcommand::Status");
        assert_eq!(parsed_list.args.command, Some(ChannelsSubcommand::Status));

        let parsed_ls = TestChannelsParser::try_parse_from(["flm-channels", "ls"])
            .expect("`flm channels ls` must parse as ChannelsSubcommand::Status");
        assert_eq!(parsed_ls.args.command, Some(ChannelsSubcommand::Status));
    }
}
