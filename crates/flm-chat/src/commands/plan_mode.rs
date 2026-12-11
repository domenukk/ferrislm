#![forbid(unsafe_code)]
//! Hard Read-Only `/plan` Dispatcher Policy Gate (`SessionExecutionMode::PlanReadOnly`)
//! & `/plan approve` Bookmark Promotion (`L78.D.2`, `agent_command_capabilities.md` §5.2).

use flm_agent::{BookmarkEntry, BookmarkKind, BookmarkStore, ToolError, ToolName};
pub use flm_config::SessionExecutionMode;
use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Canonical capability sets enforced at the Rust tool-dispatch boundary (`L78.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilitySet {
    allowed_tools: &'static [&'static str],
}

impl CapabilitySet {
    /// Empty capability set (`consult_advisor` pass, `L78.B.1`).
    pub const EMPTY: Self = Self { allowed_tools: &[] };

    /// Read-only capability set permitted under [`SessionExecutionMode::PlanReadOnly`] (`L78.D.2`).
    ///
    /// `read_observation` is included because it can only return bytes this same
    /// conversation already produced, making it strictly less privileged than the
    /// `file_read` already permitted here. Excluding it would leave truncation
    /// markers advertising a recall tool the dispatcher refuses.
    pub const READ_ONLY: Self = Self {
        allowed_tools: flm_agent::hardening::PlanCapabilitySet::READ_ONLY.allowed_tools(),
    };

    /// Returns `true` if `tool_name` is permitted by this capability set and is not a mutating tool.
    #[must_use]
    pub fn allows(&self, tool_name: &str) -> bool {
        if flm_vcs::is_mutating_tool(tool_name) {
            return false;
        }
        self.allowed_tools.contains(&tool_name)
    }

    /// Returns the slice of explicitly allowed read-only tool names.
    #[must_use]
    pub const fn allowed_tools(&self) -> &'static [&'static str] {
        self.allowed_tools
    }
}

/// Structured implementation plan produced while [`SessionExecutionMode::PlanReadOnly`] is active (`L78.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanArtifact {
    /// Unique identifier of the plan artifact (`"plan_01"`).
    pub id: String,
    /// Human-readable plan title.
    pub title: String,
    /// Ordered implementation steps.
    pub steps: Vec<String>,
    /// Full markdown body of the proposed plan.
    pub markdown_body: String,
}

impl PlanArtifact {
    /// Creates a new [`PlanArtifact`].
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        steps: Vec<String>,
        markdown_body: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            steps,
            markdown_body: markdown_body.into(),
        }
    }
}

/// Subcommands supported by `/plan [on|off|approve|status|<prompt>]` (`L78.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanCommand {
    /// Activate `SessionExecutionMode::PlanReadOnly` with an optional planning objective.
    On {
        /// Optional user prompt initiating the planning turn.
        prompt: Option<String>,
    },
    /// Exit `SessionExecutionMode::PlanReadOnly` without approving a plan.
    Off,
    /// Approve the active [`PlanArtifact`], transition back to `SessionExecutionMode::Standard`,
    /// pin the plan as a durable `BookmarkKind::Constraint`, and start execution.
    Approve,
    /// Inspect current execution mode and active plan status.
    Status,
}

/// Parses `/plan` arguments into a [`PlanCommand`] (`L78.D.2`).
#[must_use]
pub fn parse_plan_command(raw_args: &str) -> PlanCommand {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("status") {
        return PlanCommand::Status;
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("exit") {
        return PlanCommand::Off;
    }
    if trimmed.eq_ignore_ascii_case("approve") {
        return PlanCommand::Approve;
    }
    if trimmed.eq_ignore_ascii_case("on") {
        return PlanCommand::On { prompt: None };
    }
    if let Some(prefix) = trimmed.get(..3)
        && prefix.eq_ignore_ascii_case("on ")
    {
        let p = trimmed.get(3..).unwrap_or("").trim();
        return PlanCommand::On {
            prompt: (!p.is_empty()).then(|| p.to_owned()),
        };
    }
    PlanCommand::On {
        prompt: Some(trimmed.to_owned()),
    }
}

/// Enforces [`CapabilitySet::READ_ONLY`] at the Rust tool-dispatch boundary whenever
/// `mode == SessionExecutionMode::PlanReadOnly` (`L78.D.2`).
///
/// Any mutating tool call (`file_write`, `edit_file`, `shell`, `python`) or non-read-only tool
/// is deterministically rejected with [`ToolError::DeniedInPlanMode`] before reaching the sandbox.
///
/// # Errors
/// Returns [`ToolError::DeniedInPlanMode`] if `mode` is `PlanReadOnly` and `tool_name` is not allowed.
pub fn enforce_plan_mode_gate(
    mode: SessionExecutionMode,
    tool_name: &str,
) -> Result<(), ToolError> {
    enforce_plan_mode_gate_with_args(mode, tool_name, &serde_json::Value::Null, None)
}

/// Argument-aware `/plan` dispatcher gate (`L78.D.2`, `P0-5`).
///
/// Permits [`CapabilitySet::READ_ONLY`], `plan_enter`/`plan_exit`, and plan-artifact edits
/// (`file_write`/`write_file`/`edit_file`/`apply_patch`/`multiedit`) strictly targeting
/// `.flm/plans/<session_id>.md` (honoring `Policy`'s carve-out at `policy/mod.rs:296`).
///
/// # Errors
/// Returns [`ToolError::DeniedInPlanMode`] if `mode` is `PlanReadOnly` and the call is not allowed.
pub fn enforce_plan_mode_gate_with_args(
    mode: SessionExecutionMode,
    tool_name: &str,
    args: &serde_json::Value,
    policy: Option<&flm_agent::Policy>,
) -> Result<(), ToolError> {
    if mode != SessionExecutionMode::PlanReadOnly {
        return Ok(());
    }

    if CapabilitySet::READ_ONLY.allows(tool_name)
        || matches!(
            tool_name,
            flm_agent::tools::TOOL_NAME_PLAN_ENTER | flm_agent::tools::TOOL_NAME_PLAN_EXIT
        )
    {
        return Ok(());
    }

    if let Some(pol) = policy {
        if pol.are_plan_artifact_args_allowed(tool_name, args) {
            return Ok(());
        }
    } else if flm_agent::tools::plan_mode::is_plan_artifact_mutation_tool(tool_name) {
        let extracted = args
            .get("path")
            .or_else(|| args.get("file_path"))
            .or_else(|| args.get("target_file"))
            .and_then(serde_json::Value::as_str);
        if extracted.is_some_and(flm_agent::tools::plan_mode::is_plan_artifact_path) {
            return Ok(());
        }
    }

    Err(ToolError::DeniedInPlanMode {
        name: ToolName::new(tool_name),
        guidance: format!(
            "Tool '{tool_name}' is blocked while SessionExecutionMode::PlanReadOnly is active. \
             Only CapabilitySet::READ_ONLY tools {:?}, `plan_enter`/`plan_exit`, and edits targeting \
             `.flm/plans/<session_id>.md` are permitted during `/plan`.",
            CapabilitySet::READ_ONLY.allowed_tools()
        ),
    })
}

/// Synchronizes post-tool runtime state for `plan_enter`/`plan_exit` (`P0-5`) and
/// `discover_tools`/`read_skill` dynamic tool group activation (`P1-1`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn sync_post_tool_runtime_state(
    app: &std::sync::Arc<crate::app::ChatAppInner>,
    conv_id: &crate::types::ConversationId,
    tree: &crate::tree::ConversationTree,
    tool_name: &str,
    outcome: &flm_agent::ToolOutcome,
) {
    let flm_agent::ToolOutcome::Succeeded(val) = outcome else {
        return;
    };
    match tool_name {
        flm_agent::tools::TOOL_NAME_PLAN_ENTER | flm_agent::tools::TOOL_NAME_PLAN_EXIT => {
            let next_mode = if tool_name == flm_agent::tools::TOOL_NAME_PLAN_ENTER {
                SessionExecutionMode::PlanReadOnly
            } else {
                SessionExecutionMode::Standard
            };
            {
                let mut modes = app
                    .runtime_persistence
                    .execution_modes
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                modes.insert(conv_id.clone(), next_mode);
            }
            {
                let mut session_guard = app
                    .runtime_persistence
                    .session_state
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if session_guard
                    .active_conversation_id
                    .as_ref()
                    .is_none_or(|active| active == conv_id)
                {
                    session_guard.session_mode_override = Some(next_mode);
                }
            }
            if let Some(plan_state) = app.tools().plan_mode_state() {
                plan_state.sync_execution_mode(Some(conv_id.as_str()), next_mode);
            }
            crate::turn_prompt::bump_runtime_prompt_epoch();
            tracing::debug!(
                conv_id = %conv_id,
                ?next_mode,
                tool = tool_name,
                "mirrored plan mode tool transition into runtime_persistence"
            );
        }
        flm_agent::names::TOOL_NAME_DISCOVER_TOOLS => {
            match serde_json::from_value::<flm_agent::tools::DiscoverToolsResult>(val.clone()) {
                Ok(result) => {
                    let tools_reg = app.tools();
                    let next_turn = tree
                        .active_messages()
                        .iter()
                        .filter(|m| m.role == flm_agent::Role::User)
                        .count()
                        .saturating_add(1);
                    let app_handle = crate::app::ChatApp {
                        inner: std::sync::Arc::clone(app),
                    };
                    let mut enabled_any = false;
                    for grp in &result.groups {
                        if tools_reg.is_tool_group_loaded_in_prompt(grp.group) {
                            for spec in tools_reg.tool_specs() {
                                if flm_agent::catalog::ToolGroup::for_tool_name(spec.name.as_str())
                                    == grp.group
                                {
                                    crate::turn_prompt::enable_conversation_tool(
                                        &app_handle,
                                        conv_id,
                                        spec,
                                        next_turn,
                                    );
                                    enabled_any = true;
                                }
                            }
                        }
                    }
                    for disc_tool in &result.tools {
                        if disc_tool.enabled
                            && let Some(found) = tools_reg.get(&ToolName::new(&disc_tool.name))
                        {
                            crate::turn_prompt::enable_conversation_tool(
                                &app_handle,
                                conv_id,
                                found.spec().clone(),
                                next_turn,
                            );
                            enabled_any = true;
                        }
                    }
                    if enabled_any {
                        crate::turn_prompt::bump_runtime_prompt_epoch();
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "discover_tools result did not deserialize to DiscoverToolsResult");
                }
            }
        }
        flm_agent::names::TOOL_NAME_READ_SKILL => {
            match serde_json::from_value::<flm_agent::skills::ReadSkillResult>(val.clone()) {
                Ok(result) => {
                    let tools_reg = app.tools();
                    let next_turn = tree
                        .active_messages()
                        .iter()
                        .filter(|m| m.role == flm_agent::Role::User)
                        .count()
                        .saturating_add(1);
                    let app_handle = crate::app::ChatApp {
                        inner: std::sync::Arc::clone(app),
                    };
                    let mut enabled_any = false;
                    for allowed_name in &result.allowed_tools {
                        if let Some(found) = tools_reg.get(&ToolName::new(allowed_name)) {
                            crate::turn_prompt::enable_conversation_tool(
                                &app_handle,
                                conv_id,
                                found.spec().clone(),
                                next_turn,
                            );
                            enabled_any = true;
                        }
                        let grp = flm_agent::catalog::ToolGroup::for_tool_name(allowed_name);
                        if tools_reg.is_tool_group_loaded_in_prompt(grp) {
                            for spec in tools_reg.tool_specs() {
                                if flm_agent::catalog::ToolGroup::for_tool_name(spec.name.as_str())
                                    == grp
                                {
                                    crate::turn_prompt::enable_conversation_tool(
                                        &app_handle,
                                        conv_id,
                                        spec,
                                        next_turn,
                                    );
                                    enabled_any = true;
                                }
                            }
                        }
                    }
                    if enabled_any {
                        crate::turn_prompt::bump_runtime_prompt_epoch();
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "read_skill result did not deserialize to ReadSkillResult");
                }
            }
        }
        _ => {}
    }
}

/// Approves `plan` and transitions `mode` to [`SessionExecutionMode::Standard`] (`L78.D.2`).
///
/// Pins `plan` into `bookmarks` as a durable [`BookmarkKind::Constraint`] and returns
/// `(BookmarkEntry, step_1_kickoff_prompt)`.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `plan` has no steps or body.
pub fn approve_plan(
    mode: &mut SessionExecutionMode,
    plan: &PlanArtifact,
    bookmarks: &BookmarkStore,
    current_turn: u32,
) -> Result<(BookmarkEntry, String), ChatError> {
    if plan.markdown_body.trim().is_empty() && plan.steps.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "cannot approve an empty PlanArtifact".to_owned(),
        });
    }

    *mode = SessionExecutionMode::Standard;

    let step_summary = if plan.steps.is_empty() {
        plan.markdown_body.trim().to_owned()
    } else {
        let mut s = format!("{}\nSteps:\n", plan.markdown_body.trim());
        for (idx, step) in plan.steps.iter().enumerate() {
            s.push_str(&(idx + 1).to_string());
            s.push_str(". ");
            s.push_str(step);
            s.push('\n');
        }
        s.trim_end().to_owned()
    };

    let bookmark = bookmarks.add(
        BookmarkKind::Constraint {
            source: format!("plan_artifact:{}", plan.id),
        },
        format!("Approved Plan: {}", plan.title),
        step_summary,
        current_turn,
    );

    let first_step = plan
        .steps
        .first()
        .cloned()
        .unwrap_or_else(|| plan.title.clone());
    let kickoff_prompt = format!(
        "Plan '{}' ({}) approved and pinned as constraint bookmark '{}'. Proceed with Step 1: {}",
        plan.title, plan.id, bookmark.id, first_step
    );

    Ok((bookmark, kickoff_prompt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_plan_command_case_insensitive() {
        assert_eq!(parse_plan_command(""), PlanCommand::Status);
        assert_eq!(parse_plan_command("STATUS"), PlanCommand::Status);
        assert_eq!(parse_plan_command("Status"), PlanCommand::Status);
        assert_eq!(parse_plan_command("OFF"), PlanCommand::Off);
        assert_eq!(parse_plan_command("Off"), PlanCommand::Off);
        assert_eq!(parse_plan_command("EXIT"), PlanCommand::Off);
        assert_eq!(parse_plan_command("APPROVE"), PlanCommand::Approve);
        assert_eq!(parse_plan_command("Approve"), PlanCommand::Approve);
        assert_eq!(parse_plan_command("ON"), PlanCommand::On { prompt: None });
        assert_eq!(
            parse_plan_command("ON refactor parser"),
            PlanCommand::On {
                prompt: Some("refactor parser".to_owned())
            }
        );
    }
}
