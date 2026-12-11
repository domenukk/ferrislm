//! Tool, policy, workspace, and saved-history initialization helpers for [`super::AgentBuilder`].

use std::{collections::HashSet, path::PathBuf, sync::Arc};

use super::super::{
    config::{CapabilitiesConfig, PolicyRule, SdkAgentConfig},
    types::{ConversationMessage, Error},
};
use crate::{
    policy::{Decision, Policy},
    registry::ToolRegistry,
    sandbox::{SharedWorkspaceContext, WorkspaceContext},
    types::ToolName,
};

/// Validates that a `conversation_id` cannot escape `save_dir` via path separators, drive colons,
/// control characters, or `..` (`SEC-11`).
///
/// # Errors
/// Returns [`Error::InvalidConfig`] if `conv_id` is empty or contains `/`, `\`, `:`, `..`, or control bytes.
pub(crate) fn validate_conversation_id_for_path(conv_id: &str) -> Result<&str, Error> {
    let trimmed = conv_id.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed.contains("..")
        || trimmed
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':'))
    {
        return Err(Error::InvalidConfig {
            message: format!(
                "invalid conversation_id '{conv_id}': path traversal, colon, control, or separator characters are forbidden"
            ),
        });
    }
    Ok(trimmed)
}

pub(super) fn load_initial_or_saved_messages(
    config: &SdkAgentConfig,
    conv_id: &str,
) -> Result<Vec<crate::message::Message>, Error> {
    let mut initial_messages = Vec::new();
    if let Some(ref save_dir) = config.save_dir {
        let valid_cid = validate_conversation_id_for_path(conv_id)?;
        std::fs::create_dir_all(save_dir)?;
        let persisted_path = save_dir.join(format!("{valid_cid}.json"));
        if persisted_path.is_file() {
            match std::fs::read_to_string(&persisted_path) {
                Ok(raw) => match serde_json::from_str::<Vec<ConversationMessage>>(&raw) {
                    Ok(saved_hist) => {
                        for (idx, cm) in saved_hist.iter().enumerate() {
                            initial_messages.push(cm.to_flm_message(format!("restored_{idx}")));
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %persisted_path.display(),
                            error = %err,
                            "failed parsing persisted conversation history JSON"
                        );
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        path = %persisted_path.display(),
                        error = %err,
                        "failed reading persisted conversation history file"
                    );
                }
            }
        }
    }
    if initial_messages.is_empty() && !config.initial_history.is_empty() {
        for (idx, cm) in config.initial_history.iter().enumerate() {
            initial_messages.push(cm.to_flm_message(format!("seed_{idx}")));
        }
    }
    Ok(initial_messages)
}

pub(super) fn apply_capability_tool_filters(
    with_builtins: &mut ToolRegistry,
    caps: &CapabilitiesConfig,
) {
    if let Some(ref enabled_list) = caps.enabled_tools {
        let mut allowed_flm_names = HashSet::new();
        for bt in enabled_list {
            for &flm_name in bt.flm_tool_names() {
                allowed_flm_names.insert(flm_name);
            }
        }
        for tn in with_builtins.tool_names() {
            if !allowed_flm_names.contains(tn.as_str()) {
                with_builtins.set_tool_enabled_nosync(tn.as_str(), false);
                drop(with_builtins.unregister_nosync(&tn));
            }
        }
    }
    if let Some(ref disabled_list) = caps.disabled_tools {
        for bt in disabled_list {
            for &flm_name in bt.flm_tool_names() {
                let tn = ToolName::new(flm_name);
                with_builtins.set_tool_enabled_nosync(flm_name, false);
                drop(with_builtins.unregister_nosync(&tn));
            }
        }
    }
    with_builtins.sync_catalog();
}

fn rule_matches_tool_or_alias(rule_tool: &str, candidate: &str) -> bool {
    let mut matched = false;
    crate::BuiltinTools::for_each_alias(rule_tool, |expanded| {
        if expanded == candidate {
            matched = true;
        }
    });
    matched
}

/// Evaluates `rules` against `tool_name` using strict first-match semantics (`SEC-11`).
#[must_use]
pub(crate) fn evaluate_sdk_policy_rules(
    rules: &[PolicyRule],
    tool_name: &str,
) -> super::super::config::PolicyDecision {
    use super::super::config::PolicyDecision;

    for rule in rules {
        match rule {
            PolicyRule::Allow(t) | PolicyRule::AllowTool(t)
                if rule_matches_tool_or_alias(t, tool_name) =>
            {
                return PolicyDecision::Allow;
            }
            PolicyRule::Deny(t) | PolicyRule::DenyTool(t)
                if rule_matches_tool_or_alias(t, tool_name) =>
            {
                return PolicyDecision::Deny;
            }
            PolicyRule::AskUser { tool, .. } | PolicyRule::AskUserForTool(tool)
                if rule_matches_tool_or_alias(tool, tool_name) =>
            {
                return PolicyDecision::AskUser;
            }
            PolicyRule::AllowAll => return PolicyDecision::Allow,
            PolicyRule::DenyAll => return PolicyDecision::Deny,
            PolicyRule::Allow(_)
            | PolicyRule::AllowTool(_)
            | PolicyRule::Deny(_)
            | PolicyRule::DenyTool(_)
            | PolicyRule::AskUser { .. }
            | PolicyRule::AskUserForTool(_)
            | PolicyRule::WorkspaceOnly(_) => {}
        }
    }
    PolicyDecision::Deny
}

pub(super) fn apply_policy_rule_overrides(base_registry: &mut ToolRegistry, rules: &[PolicyRule]) {
    let mut seen_tools = HashSet::new();
    let mut catch_all_is_allow = false;
    let mut saw_catch_all = false;

    for rule in rules {
        if let PolicyRule::WorkspaceOnly(paths) = rule {
            if let Some(first) = paths.first() {
                base_registry.policy_mut().active_workspace = Some(first.clone());
            }
            continue;
        }
        if saw_catch_all {
            continue;
        }
        match rule {
            PolicyRule::Allow(tool) | PolicyRule::AllowTool(tool) => {
                crate::BuiltinTools::for_each_alias(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        base_registry
                            .policy_mut()
                            .set_override(ToolName::new(expanded), Decision::Approve);
                    }
                });
            }
            PolicyRule::Deny(tool) | PolicyRule::DenyTool(tool) => {
                crate::BuiltinTools::for_each_alias(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        base_registry
                            .policy_mut()
                            .set_override(ToolName::new(expanded), Decision::Deny);
                    }
                });
            }
            PolicyRule::AskUser { tool, .. } | PolicyRule::AskUserForTool(tool) => {
                crate::BuiltinTools::for_each_alias(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        base_registry
                            .policy_mut()
                            .set_override(ToolName::new(expanded), Decision::AskUser);
                    }
                });
            }
            PolicyRule::AllowAll => {
                saw_catch_all = true;
                catch_all_is_allow = true;
            }
            PolicyRule::DenyAll => {
                saw_catch_all = true;
                catch_all_is_allow = false;
            }
            PolicyRule::WorkspaceOnly(_) => {}
        }
    }

    if !catch_all_is_allow {
        let registered = base_registry.tool_names();
        for tn in registered {
            if !seen_tools.contains(tn.as_str()) {
                base_registry.policy_mut().set_override(tn, Decision::Deny);
            }
        }
    }
}

pub(super) fn assemble_agent_tool_registry(
    config: &SdkAgentConfig,
    custom_registry: Option<ToolRegistry>,
    conv_id: &str,
) -> Result<ToolRegistry, Error> {
    let mut policy = build_policy_from_rules(&config.policies, &config.workspaces);
    let ws_root = match config.workspaces.first().cloned() {
        Some(p) => p,
        None => match std::env::current_dir() {
            Ok(d) => d,
            Err(err) => {
                tracing::debug!(error = %err, "current_dir failed in assemble_agent_tool_registry");
                flm_config::security::resolve_writable_temp_dir()
            }
        },
    };
    if let Err(err) = std::fs::create_dir_all(&ws_root) {
        tracing::debug!(path = %ws_root.display(), error = %err, "workspace root creation skipped");
    }
    policy.active_workspace = Some(ws_root.clone());

    let custom_only = config
        .capabilities
        .as_ref()
        .and_then(|c| c.enabled_tools.as_ref())
        .is_some_and(Vec::is_empty);

    let mut base_registry = if custom_only {
        ToolRegistry::new(policy)
    } else {
        let mut flm_cfg = crate::config::AgentConfig::default();
        flm_cfg.sandbox.app_local_root = ws_root.to_string_lossy().into_owned();
        let mut with_builtins = ToolRegistry::with_builtins_and_config(policy, &flm_cfg);
        if let Some(ref caps) = config.capabilities {
            apply_capability_tool_filters(&mut with_builtins, caps);
        }
        with_builtins
    };

    if let Some(custom_reg) = custom_registry {
        let seeded_ctx = custom_reg.tool_context().clone().with_caller(conv_id);
        base_registry.set_tool_context(seeded_ctx);
        for tn in custom_reg.tool_names() {
            if let Some(tool_arc) = custom_reg.raw_tool(&tn) {
                drop(base_registry.register_or_replace(Arc::clone(tool_arc))?);
            }
        }
    } else {
        let seeded_ctx = base_registry.tool_context().clone().with_caller(conv_id);
        base_registry.set_tool_context(seeded_ctx);
    }

    if let Some(caller_slot) = base_registry
        .tool_context()
        .get_ext::<crate::tool::ActiveCallerIdSlot>()
    {
        caller_slot.set(conv_id);
    }

    let restored_policy = build_policy_from_rules(&config.policies, &config.workspaces);
    {
        let reg_policy = base_registry.policy_mut();
        reg_policy.auto_approve = restored_policy.auto_approve;
        reg_policy.ask = restored_policy.ask;
        reg_policy.deny = restored_policy.deny;
        reg_policy.active_workspace = Some(ws_root.clone());
        reg_policy.overrides.clear();
        reg_policy.permissions_matrix.tools.clear();
    }
    apply_policy_rule_overrides(&mut base_registry, &config.policies);

    match WorkspaceContext::new(&ws_root) {
        Ok(ws_ctx) => base_registry.set_workspace_context(SharedWorkspaceContext::new(ws_ctx)),
        Err(err) => {
            tracing::warn!(
                path = %ws_root.display(),
                error = %err,
                "WorkspaceContext initialization warning in SDK"
            );
        }
    }

    let snapshot_reg = Arc::new(base_registry.clone());
    if let Err(err) = base_registry.set_ext(snapshot_reg) {
        tracing::warn!(error = %err, "failed attaching Arc<ToolRegistry> to ToolContext");
    }

    Ok(base_registry)
}

pub(super) fn build_policy_from_rules(rules: &[PolicyRule], workspaces: &[PathBuf]) -> Policy {
    let mut policy = Policy::default_desktop();
    let catch_all = rules
        .iter()
        .find(|r| matches!(r, PolicyRule::AllowAll | PolicyRule::DenyAll));
    match catch_all {
        Some(PolicyRule::AllowAll) => {
            for perm in crate::permission::ALL_PERMISSIONS {
                if perm == crate::permission::Permission::Dangerous {
                    policy.ask.insert(perm);
                    policy.auto_approve.remove(&perm);
                    policy.deny.remove(&perm);
                } else {
                    policy.auto_approve.insert(perm);
                    policy.ask.remove(&perm);
                    policy.deny.remove(&perm);
                }
            }
        }
        Some(PolicyRule::DenyAll) | None => {
            for perm in crate::permission::ALL_PERMISSIONS {
                policy.ask.insert(perm);
                policy.auto_approve.remove(&perm);
                policy.deny.remove(&perm);
            }
        }
        Some(_) => {}
    }
    if let Some(first_ws) = workspaces.first() {
        policy.active_workspace = Some(first_ws.clone());
    }
    policy
}
