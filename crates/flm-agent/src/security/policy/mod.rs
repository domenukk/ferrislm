#![forbid(unsafe_code)]
//! Declarative agent profile (`[agents.<name>]`), pattern-matched `[permissions.<tool>]` glob matrix,
//! and `[lsp]` / `[formatters]` policy integration (`L132.B.1`).
mod security_policy;
pub use flm_config::{
    PLAN_ARTIFACT_EXTENSION, PLAN_ARTIFACTS_DIR_PREFIX, PLAN_ARTIFACTS_SUBPATH_MARKER,
    is_plan_artifact_mutation_tool, is_plan_artifact_path, is_plan_artifact_path_in_workspace,
};
pub use security_policy::*;

use crate::{
    permission::Permission,
    types::{ConversationId, ToolName},
};

const PROFILE_NAME_PLAN: &str = "plan";
const TOOL_WRITE_FILE: &str = "write_file";
const TOOL_EDIT_FILE: &str = "edit_file";
const TOOL_FILE_WRITE: &str = "file_write";
const TOOL_FS_WRITE: &str = "fs_write";
const TOOL_FS_DELETE: &str = "fs_delete";
const TOOL_FS_MOVE: &str = "fs_move";
const TOOL_FS_COPY: &str = "fs_copy";
const TOOL_MULTIEDIT: &str = "multiedit";
const TOOL_APPLY_PATCH: &str = "apply_patch";
const TOOL_DELETE_FILE: &str = "delete_file";
const TOOL_WRITE_ALIAS: &str = "write";
const TOOL_EDIT_ALIAS: &str = "edit";

const SCALAR_POLICY_INPUT_KEYS: &[&str] = &[
    "path",
    "file_path",
    "filepath",
    "target_file",
    "destination",
    "to_path",
    "to",
    "dest",
    "dst",
    "from_path",
    "source",
    "from",
    "src",
    "file",
    "dir",
    "directory",
    "root",
    "save_to_file",
    "save_path",
    "output_filename",
    "url",
    "uri",
];

const ARRAY_POLICY_INPUT_KEYS: &[&str] = &["paths", "files"];

/// Extracts ALL candidate resource/command/path/target strings from tool JSON `args` for policy evaluation (`SEC-08`).
#[must_use]
pub fn extract_policy_inputs_from_args(tool_name: &str, args: &serde_json::Value) -> Vec<String> {
    let Some(obj) = args.as_object() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let push_unique = |vec: &mut Vec<String>, s: &str| {
        let trimmed = s.trim();
        if !trimmed.is_empty() && !vec.iter().any(|existing| existing == trimmed) {
            vec.push(trimmed.to_owned());
        }
    };

    if matches!(
        tool_name,
        "shell" | "bash" | "exec_shell" | "terminal_exec" | "run_command"
    ) {
        if let Some(cmd) = obj
            .get("command")
            .or_else(|| obj.get("cmd"))
            .and_then(serde_json::Value::as_str)
        {
            push_unique(&mut out, cmd);
        }
        return out;
    }
    if tool_name == "config_set" {
        if let Some(key) = obj.get("key").and_then(serde_json::Value::as_str) {
            push_unique(&mut out, key);
        }
        return out;
    }

    for &key in SCALAR_POLICY_INPUT_KEYS {
        if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
            push_unique(&mut out, val);
        }
    }
    for &arr_key in ARRAY_POLICY_INPUT_KEYS {
        if let Some(arr) = obj.get(arr_key).and_then(serde_json::Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique(&mut out, s);
                }
            }
        }
    }
    if let Some(edits) = obj.get("edits").and_then(serde_json::Value::as_array) {
        for edit_item in edits {
            if let Some(edit_obj) = edit_item.as_object() {
                for &k in &["path", "file_path", "filepath", "file"] {
                    if let Some(p) = edit_obj.get(k).and_then(serde_json::Value::as_str) {
                        push_unique(&mut out, p);
                    }
                }
            }
        }
    }
    if let Some(patch) = obj.get("patch").and_then(serde_json::Value::as_str) {
        for candidate in crate::tools::fs::patch::extract_patch_target_paths(patch) {
            push_unique(&mut out, &candidate);
        }
    }
    out
}

/// Extracts the primary resource/command/path/key string from tool JSON `args` for policy matrix evaluation (`SEC-08`).
#[must_use]
pub fn extract_policy_input_from_args<'a>(
    tool_name: &str,
    args: &'a serde_json::Value,
) -> Option<&'a str> {
    let obj = args.as_object()?;
    if matches!(
        tool_name,
        "shell" | "bash" | "exec_shell" | "terminal_exec" | "run_command"
    ) {
        return obj
            .get("command")
            .or_else(|| obj.get("cmd"))
            .and_then(serde_json::Value::as_str);
    }
    if tool_name == "config_set" {
        return obj.get("key").and_then(serde_json::Value::as_str);
    }
    for &key in SCALAR_POLICY_INPUT_KEYS {
        if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
            return Some(val);
        }
    }
    None
}

/// Returns `true` when `tool_name` is a source-file mutation tool denied in read-only profiles (`plan`, `explore`, `verify`, `compaction`).
#[must_use]
pub fn is_file_mutation_tool_name(tool_name: &str) -> bool {
    matches!(
        tool_name.trim(),
        TOOL_WRITE_FILE
            | TOOL_EDIT_FILE
            | TOOL_FILE_WRITE
            | TOOL_FS_WRITE
            | TOOL_FS_DELETE
            | TOOL_FS_MOVE
            | TOOL_FS_COPY
            | TOOL_MULTIEDIT
            | TOOL_APPLY_PATCH
            | TOOL_DELETE_FILE
            | TOOL_WRITE_ALIAS
            | TOOL_EDIT_ALIAS
    )
}
impl Policy {
    /// Returns a derived [`Policy`] specialized for the declarative agent profile `profile_name`
    /// (`build`, `plan`, `explore`, `verify`, `compaction`, or `.flm/agents/<name>.md`).
    #[must_use]
    pub fn with_agent_profile(&self, profile_name: &str, cfg: &flm_config::FlmConfig) -> Self {
        let mut derived = self.clone();
        derived.permissions_matrix = cfg.permissions.clone();
        derived.lsp_config = cfg.lsp.clone();
        derived.formatters_config = cfg.formatters.clone();
        if let Some(profile) = cfg.agents.get(profile_name).cloned() {
            if let Some(exec_mode) = profile.execution_mode
                && exec_mode != flm_config::SessionExecutionMode::Standard
                && exec_mode.capability_rank() < derived.execution_mode.capability_rank()
            {
                derived.execution_mode = exec_mode;
            }
            if !profile.allow_file_mutations {
                derived.set_permission_class(Permission::WriteLocal, Decision::Deny);
            }
            if profile.mode != flm_config::AgentProfileMode::Primary {
                if !profile.allowed_tools.is_empty() {
                    derived.subagent_allowed_tools =
                        profile.allowed_tools.iter().cloned().collect();
                }
                for denied in &profile.denied_tools {
                    derived.subagent_denied_tools.insert(denied.clone());
                }
            }
            for (tool, rules) in &profile.permissions {
                for (pat, dec) in &rules.rules {
                    derived.permissions_matrix.set_rule(tool, pat.clone(), *dec);
                }
            }
            derived.active_agent_profile = Some(profile);
        }
        derived
    }
    /// Returns `true` when `input` targets a valid `.flm/plans/<session_id>.md` file strictly
    /// confined inside [`Self::active_workspace`] (`SEC-08`).
    #[must_use]
    pub fn is_plan_artifact_allowed(&self, input: &str) -> bool {
        match self.active_workspace.as_deref() {
            Some(ws_root) => is_plan_artifact_path_in_workspace(ws_root, input),
            None => is_plan_artifact_path(input),
        }
    }

    /// Returns `true` when `args` targets one or more paths and EVERY extracted path is a valid
    /// `.flm/plans/<session_id>.md` artifact confined inside [`Self::active_workspace`] (`SEC-08`).
    #[must_use]
    pub fn are_plan_artifact_args_allowed(
        &self,
        tool_name: &str,
        args: &serde_json::Value,
    ) -> bool {
        if !is_plan_artifact_mutation_tool(tool_name) {
            return false;
        }
        let inputs = extract_policy_inputs_from_args(tool_name, args);
        !inputs.is_empty()
            && inputs
                .iter()
                .all(|inp| self.is_plan_artifact_allowed(inp.as_str()))
    }

    /// Evaluates authorization for `(tool, permission, input)` against:
    /// 1. Hard guardrails (`skill_allowed_tools`, explicit `overrides == Deny`, global `self.deny`).
    /// 2. Active declarative `[agents.<name>]` profile constraints (`allow_file_mutations`, `denied_tools`, `allowed_tools`, profile permissions).
    /// 3. Pattern-matched `[permissions.<tool>]` glob rules (`"cargo test*" = "allow"`, `"git push*" = "ask"`, `"rm -rf *" = "deny"`).
    /// 4. Base [`Policy::decide`] rules.
    #[must_use]
    pub fn evaluate_tool_with_input(
        &self,
        tool: &ToolName,
        permission: Permission,
        input: Option<&str>,
        conv_id: Option<&ConversationId>,
    ) -> Decision {
        if let Some(ref allowed) = self.skill_allowed_tools
            && !allowed.contains(tool)
        {
            return Decision::Deny;
        }
        let tool_str = tool.as_str();
        let canonical_name = ToolName::new(
            flm_config::PermissionsMatrixConfig::canonical_tool_key(tool_str),
        );
        let explicit_override = self
            .overrides
            .get(tool)
            .or_else(|| self.overrides.get(&canonical_name))
            .copied();
        if explicit_override == Some(Decision::Deny) {
            return Decision::Deny;
        }
        if self.subagent_denied_tools.contains(tool_str)
            || self.subagent_denied_tools.contains(canonical_name.as_str())
        {
            return Decision::Deny;
        }
        if !self.subagent_allowed_tools.is_empty()
            && !self.subagent_allowed_tools.contains(tool_str)
            && !self
                .subagent_allowed_tools
                .contains(canonical_name.as_str())
        {
            return Decision::Deny;
        }
        let matrix_decision = input.and_then(|inp| self.permissions_matrix.evaluate(tool_str, inp));
        if matrix_decision == Some(Decision::Deny) {
            return Decision::Deny;
        }
        let is_file_mut =
            permission == Permission::WriteLocal || is_file_mutation_tool_name(tool_str);
        let profile_decision = self.active_agent_profile.as_ref().and_then(|profile| {
            profile.evaluate_tool_access_in_workspace(
                tool_str,
                is_file_mut,
                input,
                self.active_workspace.as_deref(),
            )
        });
        if profile_decision == Some(Decision::Deny) {
            return Decision::Deny;
        }

        let in_plan_mode = self.execution_mode == flm_config::SessionExecutionMode::PlanReadOnly
            || self.active_agent_profile.as_ref().is_some_and(|p| {
                p.name == PROFILE_NAME_PLAN
                    || p.execution_mode == Some(flm_config::SessionExecutionMode::PlanReadOnly)
            });
        let is_allowed_plan_artifact = in_plan_mode
            && is_file_mut
            && is_plan_artifact_mutation_tool(tool_str)
            && input.is_some_and(|inp| self.is_plan_artifact_allowed(inp));

        if in_plan_mode && is_file_mut && !is_allowed_plan_artifact {
            return Decision::Deny;
        }
        if self.deny.contains(&permission) {
            let plan_mode_write_exempt = !self.strict_write_lockdown
                && permission == Permission::WriteLocal
                && self.execution_mode == flm_config::SessionExecutionMode::PlanReadOnly
                && is_allowed_plan_artifact;
            if !plan_mode_write_exempt {
                return Decision::Deny;
            }
        }

        let floor = self.effective_approval_floor(tool, is_allowed_plan_artifact);
        if is_allowed_plan_artifact {
            let combined = Decision::Approve
                .max(profile_decision.unwrap_or(Decision::Approve))
                .max(matrix_decision.unwrap_or(Decision::Approve));
            return floor.max(combined);
        }
        if let Some(prof_decision) = profile_decision {
            return floor.max(prof_decision);
        }
        if let Some(pattern_decision) = matrix_decision {
            return floor.max(pattern_decision);
        }
        self.decide(tool, permission, conv_id)
    }
    /// Resolves the active `[lsp]` server configuration for `path` (`L132.B.1`).
    #[must_use]
    pub fn resolve_lsp_server_for_path<'a>(
        &'a self,
        path: &std::path::Path,
    ) -> Option<(&'a str, &'a flm_config::LspServerConfig)> {
        self.lsp_config.server_for_path(path)
    }
    /// Resolves the active post-edit `[formatters]` rule for `path` (`L132.B.1`).
    ///
    /// Returns `None` when file mutations are disabled by the active agent profile (`plan`, `explore`, `verify`, `compaction`)
    /// or `PlanReadOnly` execution mode.
    #[must_use]
    pub fn resolve_formatter_for_path<'a>(
        &'a self,
        path: &std::path::Path,
    ) -> Option<(&'a str, &'a flm_config::FormatterRuleConfig)> {
        if self.execution_mode == flm_config::SessionExecutionMode::PlanReadOnly {
            return None;
        }
        if self
            .active_agent_profile
            .as_ref()
            .is_some_and(|p| !p.allow_file_mutations)
        {
            return None;
        }
        self.formatters_config.formatter_for_path(path)
    }
}
#[cfg(test)]
mod l132_policy_tests {
    use std::path::Path;

    use flm_config::{Decision, FlmConfig};

    use super::*;
    #[test]
    fn test_policy_agent_profiles_glob_permissions_lsp_and_formatters()
    -> Result<(), Box<dyn std::error::Error>> {
        let toml_src = r#"
[permissions.shell]
"cargo test*" = "allow"
"git push*" = "ask"
"rm -rf *" = "deny"
"#;
        let cfg = FlmConfig::from_toml(toml_src)?;
        let base_policy = Policy::from_flm_config(&cfg);
        // 1. In build profile, glob permissions work and formatters/LSP are active
        let build_policy = base_policy.with_agent_profile("build", &cfg);
        assert_eq!(
            build_policy.evaluate_tool_with_input(
                &ToolName::new("shell"),
                Permission::Dangerous,
                Some("cargo test --workspace"),
                None,
            ),
            Decision::Approve
        );
        assert_eq!(
            build_policy.evaluate_tool_with_input(
                &ToolName::new("shell"),
                Permission::Dangerous,
                Some("git push origin main"),
                None,
            ),
            Decision::AskUser
        );
        assert_eq!(
            build_policy.evaluate_tool_with_input(
                &ToolName::new("shell"),
                Permission::Dangerous,
                Some("rm -rf /tmp/foo"),
                None,
            ),
            Decision::Deny
        );
        assert!(
            build_policy
                .resolve_lsp_server_for_path(Path::new("src/lib.rs"))
                .is_some()
        );
        assert!(
            build_policy
                .resolve_formatter_for_path(Path::new("src/lib.rs"))
                .is_some()
        );
        // 2. In plan profile, file mutations and shell are denied, and post-edit formatter is disabled
        let plan_policy = base_policy.with_agent_profile("plan", &cfg);
        assert_eq!(
            plan_policy.evaluate_tool_with_input(
                &ToolName::new("edit_file"),
                Permission::WriteLocal,
                Some("src/lib.rs"),
                None,
            ),
            Decision::Deny
        );
        assert_eq!(
            plan_policy.evaluate_tool_with_input(
                &ToolName::new("shell"),
                Permission::Dangerous,
                Some("cargo test"),
                None,
            ),
            Decision::Deny
        );
        assert!(
            plan_policy
                .resolve_lsp_server_for_path(Path::new("src/lib.rs"))
                .is_some()
        );
        assert!(
            plan_policy
                .resolve_formatter_for_path(Path::new("src/lib.rs"))
                .is_none()
        );
        Ok(())
    }
}
