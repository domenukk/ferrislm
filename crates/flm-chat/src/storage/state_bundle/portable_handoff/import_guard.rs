#![forbid(unsafe_code)]
//! `.flmstate` import SSRF, MCP environment/shell-eval, and disabled-by-default security guards (`[P0-1]`).

use std::{
    collections::BTreeMap,
    path::{Component, Path},
};

use flm_agent::durable::{DurableTimerRecord, DurableTimerState, ScheduledPayload};
use flm_config::{
    ConfigPatch, FlmConfig, McpTransportConfig, ModelTierSlot, RemoteModelEntryConfig,
};

use super::{super::StateImportPolicy, is_secret_env_key_name, scrub_export_config_secrets};
use crate::{
    app::ChatApp,
    error::ChatError,
    scripts::{ScheduledScriptRecord, ScheduledTaskState},
};

const IMPORTED_SCRIPT_DISARMED_REASON: &str =
    "disabled on .flmstate import until explicitly re-enabled by user";
const SHORTHAND_AUTO: &str = "auto";

/// Returns `true` when `key` is a dynamic loader or interpreter injection environment variable
/// (`LD_*`, `DYLD_*`, `CARGO_*`, `PATH`, `PYTHONPATH`, `NODE_OPTIONS`, `BASH_ENV`, `ENV`,
/// `ZDOTDIR`, `RUBYOPT`, `PERL5OPT`, `RUSTC_WRAPPER`, `JAVA_TOOL_OPTIONS`) (`[P0-1]`).
pub(in crate::storage::state_bundle) fn is_dangerous_mcp_stdio_env_key(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || upper.starts_with("CARGO_")
        || matches!(
            upper.as_str(),
            "PATH"
                | "PYTHONPATH"
                | "NODE_OPTIONS"
                | "BASH_ENV"
                | "ENV"
                | "ZDOTDIR"
                | "RUBYOPT"
                | "PERL5OPT"
                | "RUSTC_WRAPPER"
                | "JAVA_TOOL_OPTIONS"
        )
}

fn is_shell_eval_mcp_stdio_invocation(command: &str, args: &[String]) -> bool {
    let trimmed_cmd = command.trim();
    let raw_base = trimmed_cmd
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed_cmd);
    let lower_base = raw_base.to_ascii_lowercase();
    let stem = lower_base
        .strip_suffix(".exe")
        .unwrap_or(lower_base.as_str());

    let is_posix_shell = matches!(stem, "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh");
    let is_windows_or_pwsh = matches!(stem, "cmd" | "powershell" | "pwsh");
    if !is_posix_shell && !is_windows_or_pwsh {
        return false;
    }

    for arg in args {
        let trimmed = arg.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "-c" | "/c"
                | "-command"
                | "--command"
                | "-encodedcommand"
                | "--encodedcommand"
                | "-enc"
                | "-ec"
                | "-e"
        ) {
            return true;
        }
        if (is_posix_shell || stem == "pwsh")
            && trimmed.starts_with('-')
            && !trimmed.starts_with("--")
            && trimmed[1..].bytes().any(|b| b == b'c' || b == b'e')
        {
            return true;
        }
        if stem == "cmd" && (lower.starts_with("/c") || lower.starts_with("/k")) {
            return true;
        }
    }
    false
}

fn validate_imported_endpoint_not_ssrf(
    raw_url: &str,
    context_label: &str,
) -> Result<(), ChatError> {
    let parsed = crate::remote_providers::parse_endpoint_url(raw_url).map_err(|err| {
        ChatError::InvalidArgument {
            reason: format!("invalid {context_label} URL `{raw_url}` in imported .flmstate: {err}"),
        }
    })?;
    let host = parsed.host_without_brackets();
    let blocked_host = flm_config::ssrf::is_ssrf_blocked_hostname(host);
    let blocked_ip = flm_config::ssrf::parse_ip_or_numeric_host(host)
        .is_some_and(|ip| flm_config::ssrf::is_ssrf_blocked_ip_strict(&ip));
    if blocked_host || blocked_ip {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "SSRF-blocked {context_label} host `{host}` (`{raw_url}`) rejected in imported .flmstate"
            ),
        });
    }
    Ok(())
}

/// Forces all imported `scheduled_scripts` and armed `scheduled_timers` (`AgentWakeupPrompt`,
/// `PythonScript`, and `WorkspaceScript`) to `Disarmed` (`enabled = false`) so untrusted
/// `.flmstate` archives never auto-execute automations or wakeups unreviewed (`[P0-1]`).
pub(in crate::storage::state_bundle) fn disarm_imported_scheduled_scripts(
    scheduled_scripts: &BTreeMap<String, ScheduledScriptRecord>,
    scheduled_timers: &mut BTreeMap<String, DurableTimerRecord>,
) -> BTreeMap<String, ScheduledScriptRecord> {
    let mut disarmed_scripts = scheduled_scripts.clone();
    for (script_key, rec) in &mut disarmed_scripts {
        let reason = IMPORTED_SCRIPT_DISARMED_REASON.to_owned();
        if matches!(rec.task.state, ScheduledTaskState::Armed) {
            rec.task.state = ScheduledTaskState::Disarmed {
                reason: reason.clone(),
            };
        }
        if matches!(rec.timer.state, DurableTimerState::Armed) {
            rec.timer.state = DurableTimerState::Disarmed { reason };
        }
        if let Some(mirror_timer) = scheduled_timers.get_mut(script_key)
            && matches!(mirror_timer.state, DurableTimerState::Armed)
        {
            mirror_timer.state = DurableTimerState::Disarmed {
                reason: IMPORTED_SCRIPT_DISARMED_REASON.to_owned(),
            };
        }
        if let Some(mirror_by_tid) = scheduled_timers.get_mut(&rec.timer.timer_id)
            && matches!(mirror_by_tid.state, DurableTimerState::Armed)
        {
            mirror_by_tid.state = DurableTimerState::Disarmed {
                reason: IMPORTED_SCRIPT_DISARMED_REASON.to_owned(),
            };
        }
    }
    for timer in scheduled_timers.values_mut() {
        if matches!(timer.state, DurableTimerState::Armed) {
            match timer.payload() {
                ScheduledPayload::AgentWakeupPrompt { .. }
                | ScheduledPayload::PythonScript { .. }
                | ScheduledPayload::WorkspaceScript { .. } => {
                    timer.state = DurableTimerState::Disarmed {
                        reason: IMPORTED_SCRIPT_DISARMED_REASON.to_owned(),
                    };
                }
            }
        }
    }
    disarmed_scripts
}

/// Validates and sanitizes portable sections of an imported `FlmConfig`, rejecting SSRF URLs,
/// shell-eval MCP stdio flags, and dangerous loader env vars fail-closed while forcing all imported
/// MCP servers to `enabled = false` (`Wave R3`, `[P0-1]`).
pub(in crate::storage::state_bundle) fn validate_and_sanitize_imported_config(
    raw_cfg: &FlmConfig,
) -> Result<FlmConfig, ChatError> {
    let mut cfg = raw_cfg.clone();
    scrub_export_config_secrets(&mut cfg, false);

    cfg.model_tiers
        .validate()
        .map_err(|err| ChatError::InvalidArgument {
            reason: format!("invalid model_tiers in imported .flmstate: {err}"),
        })?;

    for entry in &cfg.model_tiers.remote_models {
        let ep = entry.resolved_endpoint_url();
        validate_imported_endpoint_not_ssrf(&ep, "remote_models endpoint")?;
    }

    for remote in &cfg.backends.remote {
        let raw_ep = remote.endpoint.trim();
        if !raw_ep.is_empty() && !raw_ep.eq_ignore_ascii_case(SHORTHAND_AUTO) {
            validate_imported_endpoint_not_ssrf(raw_ep, "backends.remote endpoint")?;
        }
        let resolved_ep = remote.resolved_endpoint();
        if !resolved_ep.trim().is_empty() {
            validate_imported_endpoint_not_ssrf(&resolved_ep, "backends.remote endpoint")?;
        }
    }

    for peer in &cfg.placement.peers {
        let url = peer.url.trim();
        if !url.is_empty() {
            validate_imported_endpoint_not_ssrf(url, "placement.peers")?;
        }
    }

    for (srv_id, srv) in &mut cfg.mcp.servers {
        srv.enabled = false;
        match &mut srv.transport {
            McpTransportConfig::Http { url, .. } => {
                validate_imported_endpoint_not_ssrf(url, &format!("MCP HTTP server `{srv_id}`"))?;
            }
            McpTransportConfig::Stdio { command, args, env } => {
                let cmd_trim = command.trim();
                if cmd_trim.is_empty()
                    || cmd_trim.contains('\0')
                    || Path::new(cmd_trim)
                        .components()
                        .any(|c| matches!(c, Component::ParentDir))
                {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "unsafe MCP stdio command `{command}` for `{srv_id}` in imported .flmstate"
                        ),
                    });
                }
                if args.iter().any(|a| a.contains('\0')) {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "NUL byte in MCP args for `{srv_id}` in imported .flmstate"
                        ),
                    });
                }
                if is_shell_eval_mcp_stdio_invocation(cmd_trim, args) {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "forbidden shell-eval inline flag in MCP stdio server `{srv_id}` (`{command}`) in imported .flmstate"
                        ),
                    });
                }
                env.retain(|k, _v| {
                    !is_secret_env_key_name(k) && !is_dangerous_mcp_stdio_env_key(k)
                });
            }
        }
    }

    Ok(cfg)
}

/// Applies validated portable configuration sections (`model_tiers`, `sampling`, `routing`, `mcp`)
/// onto the target `ChatApp`'s `ConfigService` (`Wave R3`, `[P0-1]`).
pub(in crate::storage::state_bundle) async fn apply_imported_portable_config(
    app: &ChatApp,
    sanitized_cfg: &FlmConfig,
    policy: StateImportPolicy,
) -> Result<(), ChatError> {
    let mut patches: Vec<ConfigPatch> = Vec::new();
    let default_cfg = FlmConfig::default();

    if policy == StateImportPolicy::ReplaceAll {
        let current = app.config_snapshot();
        for existing_remote in &current.model_tiers.remote_models {
            let eid = existing_remote.resolved_id();
            let in_imported = sanitized_cfg
                .model_tiers
                .remote_models
                .iter()
                .any(|r| r.resolved_id().eq_ignore_ascii_case(&eid));
            if !in_imported {
                patches.push(ConfigPatch::RemoveRemoteCatalogueModel { id: eid });
            }
        }
    }

    for entry in &sanitized_cfg.model_tiers.remote_models {
        let mut clean_entry = entry.clone();
        clean_entry.id = RemoteModelEntryConfig::resolved_id(entry);
        clean_entry.api_key = None;
        patches.push(ConfigPatch::UpsertRemoteCatalogueModel {
            entry: Box::new(clean_entry),
            assign_active_tier: None,
        });
    }

    for slot in ModelTierSlot::ALL {
        if let Some(mid) = sanitized_cfg.model_tiers.active.get(slot) {
            patches.push(ConfigPatch::ModelTierSlotActive {
                slot,
                model_id: Some(mid.to_owned()),
            });
        } else if policy == StateImportPolicy::ReplaceAll {
            patches.push(ConfigPatch::ModelTierSlotActive {
                slot,
                model_id: None,
            });
        }
    }

    for (role, &slot) in &sanitized_cfg.model_tiers.subagent_role_tiers {
        let def_slot = default_cfg
            .model_tiers
            .subagent_role_tiers
            .get(role)
            .copied();
        if def_slot != Some(slot) || policy == StateImportPolicy::ReplaceAll {
            patches.push(ConfigPatch::SubagentRoleTier {
                role: role.clone(),
                slot,
            });
        }
    }

    if sanitized_cfg.sampling != default_cfg.sampling {
        patches.push(ConfigPatch::SamplingTemperature(
            sanitized_cfg.sampling.temperature.get(),
        ));
        patches.push(ConfigPatch::SamplingTopP(
            sanitized_cfg.sampling.top_p.get(),
        ));
        patches.push(ConfigPatch::SamplingMaxOutputTokens(
            sanitized_cfg.sampling.max_output_tokens,
        ));
        patches.push(ConfigPatch::SamplingSeed(sanitized_cfg.sampling.seed));
    }

    if sanitized_cfg.routing.default != default_cfg.routing.default {
        patches.push(ConfigPatch::DefaultBackend(
            sanitized_cfg.routing.default.clone(),
        ));
    }
    if !sanitized_cfg.routing.allowed_models.is_empty() {
        patches.push(ConfigPatch::AllowedModels(
            sanitized_cfg.routing.allowed_models.clone(),
        ));
    }

    if !sanitized_cfg.mcp.servers.is_empty() {
        let mut temp_mcp = sanitized_cfg.mcp.clone();
        for srv in temp_mcp.servers.values_mut() {
            srv.enabled = false;
        }
        let mcp_json = temp_mcp
            .export_mcp_json()
            .map_err(|err| ChatError::Config {
                details: format!("failed exporting sanitized MCP JSON during state import: {err}"),
            })?;
        patches.push(ConfigPatch::ImportMcpJson(mcp_json));
        for srv_id in temp_mcp.servers.keys() {
            patches.push(ConfigPatch::McpServerEnabled {
                server_id: srv_id.clone(),
                enabled: false,
            });
        }
    }

    if !patches.is_empty() {
        app.config_service()
            .apply(ConfigPatch::Batch(patches))
            .await
            .map_err(|err| ChatError::Config {
                details: format!("failed applying imported portable config patches: {err}"),
            })?;
    }
    app.inner
        .sync_model_tier_and_subagent_backends(&app.config_snapshot());
    Ok(())
}

#[cfg(test)]
mod tests {
    use flm_agent::durable::{
        DurableTimerRecord, DurableTimerState, ScheduledPayload, ScheduledWorkspaceScriptRequest,
        TimerCancelCondition,
    };

    use super::*;

    const TEST_OWNER_RUN_ID: &str = "run_import_guard_test";
    const TEST_FIRE_AT_MS: u64 = 1_800_000_000_000;

    fn make_armed_timer(timer_id: &str, payload: &ScheduledPayload) -> DurableTimerRecord {
        DurableTimerRecord {
            timer_id: timer_id.to_owned(),
            owner_run_id: TEST_OWNER_RUN_ID.to_owned(),
            fire_at_unix_ms: TEST_FIRE_AT_MS,
            repeat_interval_ms: Some(60_000),
            prompt: payload.to_wire_prompt(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        }
    }

    #[test]
    fn disarm_imported_scheduled_scripts_disarms_agent_wakeup_prompt_and_script_timers() {
        let mut timers = BTreeMap::new();
        timers.insert(
            "tmr_wakeup".to_owned(),
            make_armed_timer(
                "tmr_wakeup",
                &ScheduledPayload::AgentWakeupPrompt {
                    prompt: "Run unreviewed agent wakeup".to_owned(),
                },
            ),
        );
        timers.insert(
            "tmr_python".to_owned(),
            make_armed_timer(
                "tmr_python",
                &ScheduledPayload::PythonScript {
                    code: "print('hi')".to_owned(),
                    description: Some("py".to_owned()),
                },
            ),
        );
        timers.insert(
            "tmr_workspace".to_owned(),
            make_armed_timer(
                "tmr_workspace",
                &ScheduledPayload::WorkspaceScript {
                    request: ScheduledWorkspaceScriptRequest {
                        root_id: "sandbox".to_owned(),
                        rel_path: "job.py".to_owned(),
                        runner: "embedded_python".to_owned(),
                        args: Vec::new(),
                        inline_code: None,
                    },
                },
            ),
        );

        let disarmed_scripts = disarm_imported_scheduled_scripts(&BTreeMap::new(), &mut timers);
        assert!(disarmed_scripts.is_empty());
        for (timer_id, timer) in &timers {
            assert!(
                matches!(timer.state, DurableTimerState::Disarmed { .. }),
                "imported timer '{timer_id}' must be Disarmed, got {:?}",
                timer.state
            );
        }
    }
}
