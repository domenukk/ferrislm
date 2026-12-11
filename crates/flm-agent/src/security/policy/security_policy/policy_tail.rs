//! Submodule `policy_tail` extracted from `policy.rs` (`L113.B`).

pub(super) use super::*;

impl Policy {
    /// Creates a default desktop security policy.
    ///
    /// - `auto_approve`: `Pure`, `ReadLocal`
    /// - `ask`: `WriteLocal`, `Network`, `Dangerous`
    /// - `deny`: none
    #[must_use]
    pub fn default_desktop() -> Self {
        let mut auto_approve = HashSet::new();
        let inserted_pure = auto_approve.insert(Permission::Pure);
        debug_assert!(inserted_pure);
        let inserted_read = auto_approve.insert(Permission::ReadLocal);
        debug_assert!(inserted_read);

        let mut ask = HashSet::new();
        let inserted_write = ask.insert(Permission::WriteLocal);
        debug_assert!(inserted_write);
        let inserted_net = ask.insert(Permission::Network);
        debug_assert!(inserted_net);
        let inserted_dang = ask.insert(Permission::Dangerous);
        debug_assert!(inserted_dang);
        let inserted_config = ask.insert(Permission::ConfigWrite);
        debug_assert!(inserted_config);

        Self {
            auto_approve,
            ask,
            deny: HashSet::new(),
            overrides: HashMap::new(),
            conversation_grants: ConversationGrants::new(),
            persisted_grants: Vec::new(),
            active_workspace: None,
            max_tool_memory_bytes: default_max_tool_memory_bytes(),
            max_python_suspensions: default_max_python_suspensions(),
            execution_mode: flm_config::SessionExecutionMode::Standard,
            allow_agent_config_edit: true,
            skill_allowed_tools: None,
            tools_config: flm_config::ToolsConfig::default(),
            subagent_allowed_tools: HashSet::new(),
            subagent_denied_tools: HashSet::new(),
            permissions_matrix: flm_config::PermissionsMatrixConfig::default(),
            active_agent_profile: None,
            lsp_config: flm_config::LspConfig::default(),
            formatters_config: flm_config::FormattersConfig::default(),
            filesystem_denylist: flm_config::FilesystemDenylistConfig::default(),
            strict_write_lockdown: false,
        }
    }

    /// Creates a default mobile security policy.
    ///
    /// - `auto_approve`: `Pure`
    /// - `ask`: `ReadLocal`, `WriteLocal`, `Network`, `ConfigWrite`
    /// - `deny`: `Dangerous`
    #[must_use]
    pub fn default_mobile() -> Self {
        let mut auto_approve = HashSet::new();
        let inserted_pure = auto_approve.insert(Permission::Pure);
        debug_assert!(inserted_pure);

        let mut ask = HashSet::new();
        let inserted_read = ask.insert(Permission::ReadLocal);
        debug_assert!(inserted_read);
        let inserted_write = ask.insert(Permission::WriteLocal);
        debug_assert!(inserted_write);
        let inserted_net = ask.insert(Permission::Network);
        debug_assert!(inserted_net);
        let inserted_config = ask.insert(Permission::ConfigWrite);
        debug_assert!(inserted_config);

        let mut deny = HashSet::new();
        let inserted_dang = deny.insert(Permission::Dangerous);
        debug_assert!(inserted_dang);

        Self {
            auto_approve,
            ask,
            deny,
            overrides: HashMap::new(),
            conversation_grants: ConversationGrants::new(),
            persisted_grants: Vec::new(),
            active_workspace: None,
            max_tool_memory_bytes: default_max_tool_memory_bytes(),
            max_python_suspensions: default_max_python_suspensions(),
            execution_mode: flm_config::SessionExecutionMode::Standard,
            allow_agent_config_edit: true,
            skill_allowed_tools: None,
            tools_config: flm_config::ToolsConfig::default(),
            subagent_allowed_tools: HashSet::new(),
            subagent_denied_tools: HashSet::new(),
            permissions_matrix: flm_config::PermissionsMatrixConfig::default(),
            active_agent_profile: None,
            lsp_config: flm_config::LspConfig::default(),
            formatters_config: flm_config::FormattersConfig::default(),
            filesystem_denylist: flm_config::FilesystemDenylistConfig::default(),
            strict_write_lockdown: false,
        }
    }

    /// Creates a strict security policy where mutating, network, and dangerous permissions are denied.
    #[must_use]
    pub fn strict() -> Self {
        let mut auto_approve = HashSet::new();
        let inserted_pure = auto_approve.insert(Permission::Pure);
        debug_assert!(inserted_pure);

        let mut ask = HashSet::new();
        let inserted_read = ask.insert(Permission::ReadLocal);
        debug_assert!(inserted_read);

        let mut deny = HashSet::new();
        let inserted_write = deny.insert(Permission::WriteLocal);
        debug_assert!(inserted_write);
        let inserted_net = deny.insert(Permission::Network);
        debug_assert!(inserted_net);
        let inserted_dang = deny.insert(Permission::Dangerous);
        debug_assert!(inserted_dang);
        let inserted_config = deny.insert(Permission::ConfigWrite);
        debug_assert!(inserted_config);

        Self {
            auto_approve,
            ask,
            deny,
            overrides: HashMap::new(),
            conversation_grants: ConversationGrants::new(),
            persisted_grants: Vec::new(),
            active_workspace: None,
            max_tool_memory_bytes: default_max_tool_memory_bytes(),
            max_python_suspensions: default_max_python_suspensions(),
            execution_mode: flm_config::SessionExecutionMode::Standard,
            allow_agent_config_edit: false,
            skill_allowed_tools: None,
            tools_config: flm_config::ToolsConfig::default(),
            subagent_allowed_tools: HashSet::new(),
            subagent_denied_tools: HashSet::new(),
            permissions_matrix: flm_config::PermissionsMatrixConfig::default(),
            active_agent_profile: None,
            lsp_config: flm_config::LspConfig::default(),
            formatters_config: flm_config::FormattersConfig::default(),
            filesystem_denylist: flm_config::FilesystemDenylistConfig::default(),
            strict_write_lockdown: true,
        }
    }

    /// Creates a permissive security policy where non-dangerous operations are auto-approved.
    #[must_use]
    pub fn permissive() -> Self {
        let mut auto_approve = HashSet::new();
        let inserted_pure = auto_approve.insert(Permission::Pure);
        debug_assert!(inserted_pure);
        let inserted_read = auto_approve.insert(Permission::ReadLocal);
        debug_assert!(inserted_read);
        let inserted_write = auto_approve.insert(Permission::WriteLocal);
        debug_assert!(inserted_write);
        let inserted_net = auto_approve.insert(Permission::Network);
        debug_assert!(inserted_net);

        let mut ask = HashSet::new();
        let inserted_dang = ask.insert(Permission::Dangerous);
        debug_assert!(inserted_dang);
        let inserted_config = ask.insert(Permission::ConfigWrite);
        debug_assert!(inserted_config);

        Self {
            auto_approve,
            ask,
            deny: HashSet::new(),
            overrides: HashMap::new(),
            conversation_grants: ConversationGrants::new(),
            persisted_grants: Vec::new(),
            active_workspace: None,
            max_tool_memory_bytes: default_max_tool_memory_bytes(),
            max_python_suspensions: default_max_python_suspensions(),
            execution_mode: flm_config::SessionExecutionMode::Standard,
            allow_agent_config_edit: true,
            skill_allowed_tools: None,
            tools_config: flm_config::ToolsConfig::default(),
            subagent_allowed_tools: HashSet::new(),
            subagent_denied_tools: HashSet::new(),
            permissions_matrix: flm_config::PermissionsMatrixConfig::default(),
            active_agent_profile: None,
            lsp_config: flm_config::LspConfig::default(),
            formatters_config: flm_config::FormattersConfig::default(),
            filesystem_denylist: flm_config::FilesystemDenylistConfig::default(),
            strict_write_lockdown: false,
        }
    }

    /// Creates a YOLO security policy where all operations (including Dangerous) are auto-approved.
    #[must_use]
    pub fn yolo() -> Self {
        let mut auto_approve = HashSet::new();
        let inserted_pure = auto_approve.insert(Permission::Pure);
        debug_assert!(inserted_pure);
        let inserted_read = auto_approve.insert(Permission::ReadLocal);
        debug_assert!(inserted_read);
        let inserted_write = auto_approve.insert(Permission::WriteLocal);
        debug_assert!(inserted_write);
        let inserted_net = auto_approve.insert(Permission::Network);
        debug_assert!(inserted_net);
        let inserted_dang = auto_approve.insert(Permission::Dangerous);
        debug_assert!(inserted_dang);
        let inserted_config = auto_approve.insert(Permission::ConfigWrite);
        debug_assert!(inserted_config);

        Self {
            auto_approve,
            ask: HashSet::new(),
            deny: HashSet::new(),
            overrides: HashMap::new(),
            conversation_grants: ConversationGrants::new(),
            persisted_grants: Vec::new(),
            active_workspace: None,
            max_tool_memory_bytes: default_max_tool_memory_bytes(),
            max_python_suspensions: default_max_python_suspensions(),
            execution_mode: flm_config::SessionExecutionMode::Yolo,
            allow_agent_config_edit: true,
            skill_allowed_tools: None,
            tools_config: flm_config::ToolsConfig::default(),
            subagent_allowed_tools: HashSet::new(),
            subagent_denied_tools: HashSet::new(),
            permissions_matrix: flm_config::PermissionsMatrixConfig::default(),
            active_agent_profile: None,
            lsp_config: flm_config::LspConfig::default(),
            formatters_config: flm_config::FormattersConfig::default(),
            filesystem_denylist: flm_config::FilesystemDenylistConfig::default(),
            strict_write_lockdown: false,
        }
    }

    /// Creates a `PlanReadOnly` security policy (`SessionExecutionMode::PlanReadOnly`, `"plan"` profile)
    /// where workspace mutations are denied except for `.flm/plans/<session_id>.md` (`L130.D.1`).
    #[must_use]
    pub fn plan_read_only() -> Self {
        let mut cfg = flm_config::FlmConfig::default();
        cfg.execution.default_mode = flm_config::SessionExecutionMode::PlanReadOnly;
        Self::from_flm_config(&cfg)
    }

    /// Constructs a [`Policy`] directly from [`flm_config::FlmConfig`] (`[policy]` + `execution_mode`).
    ///
    /// Mode mapping (`L84.A.4`):
    /// - `Yolo`: [`Self::yolo`] (everything auto-approved; `[policy]` classes ignored).
    /// - `Anonymous` / `PlanReadOnly`: floor of `Pure` approve, `ReadLocal` + `Network` ask,
    ///   `WriteLocal` + `Dangerous` deny (at least as strict as [`Self::default_mobile`]);
    ///   `[policy]` class decisions may only tighten this floor, never loosen it.
    /// - `Standard`: `[policy]` class decisions verbatim on top of [`Self::default_desktop`].
    #[must_use]
    pub fn from_flm_config(cfg: &flm_config::FlmConfig) -> Self {
        let mode = cfg.execution_mode();
        let mut policy = match mode {
            flm_config::SessionExecutionMode::Yolo => Self::yolo(),
            flm_config::SessionExecutionMode::Anonymous
            | flm_config::SessionExecutionMode::PlanReadOnly => {
                let mut p = Self::default_desktop();
                p.set_permission_class(
                    Permission::Pure,
                    tighten(Decision::Approve, cfg.policy.pure),
                );
                p.set_permission_class(
                    Permission::ReadLocal,
                    tighten(Decision::AskUser, cfg.policy.read_local),
                );
                p.set_permission_class(Permission::WriteLocal, Decision::Deny);
                p.set_permission_class(
                    Permission::Network,
                    tighten(Decision::AskUser, cfg.policy.network),
                );
                p.set_permission_class(Permission::Dangerous, Decision::Deny);
                p
            }
            flm_config::SessionExecutionMode::Standard => {
                let mut p = Self::default_desktop();
                p.set_permission_class(Permission::Pure, cfg.policy.pure);
                p.set_permission_class(Permission::ReadLocal, cfg.policy.read_local);
                p.set_permission_class(Permission::WriteLocal, cfg.policy.write_local);
                p.set_permission_class(Permission::Network, cfg.policy.network);
                p.set_permission_class(Permission::Dangerous, cfg.policy.dangerous);
                p
            }
        };
        policy.execution_mode = mode;
        policy.allow_agent_config_edit = cfg.tools.allow_agent_config_edit;
        policy.tools_config = cfg.tools.clone();
        policy.filesystem_denylist = cfg.filesystem.denylist.clone();

        if !cfg.tools.allow_agent_config_edit {
            policy.set_permission_class(Permission::ConfigWrite, Decision::Deny);
        } else if mode == flm_config::SessionExecutionMode::Yolo {
            policy.set_permission_class(Permission::ConfigWrite, Decision::Approve);
        } else {
            policy.set_permission_class(Permission::ConfigWrite, Decision::AskUser);
        }

        for (tool_name, setting) in &cfg.policy.tool_overrides {
            let effective_setting = match mode {
                flm_config::SessionExecutionMode::Anonymous
                | flm_config::SessionExecutionMode::PlanReadOnly => {
                    let floor = mode_floor_for_tool_override(tool_name, mode);
                    tighten(floor, *setting)
                }
                flm_config::SessionExecutionMode::Standard
                | flm_config::SessionExecutionMode::Yolo => *setting,
            };
            policy.set_override(ToolName::new(tool_name), effective_setting);
        }

        policy.max_tool_memory_bytes = cfg.policy.max_tool_memory_bytes();
        policy.max_python_suspensions = cfg.policy.max_python_suspensions;
        let default_profile = if mode == flm_config::SessionExecutionMode::PlanReadOnly {
            "plan"
        } else {
            "build"
        };
        policy.with_agent_profile(default_profile, cfg)
    }

    /// Serializes this [`Policy`]'s class rules, per-tool overrides, and memory cap back into [`flm_config::FlmConfig`].
    pub fn apply_to_flm_config(&self, cfg: &mut flm_config::FlmConfig) {
        let to_setting = |perm: Permission| -> Decision {
            if self.deny.contains(&perm) {
                Decision::Deny
            } else if self.auto_approve.contains(&perm) {
                Decision::Approve
            } else {
                Decision::AskUser
            }
        };

        cfg.policy.pure = to_setting(Permission::Pure);
        cfg.policy.read_local = to_setting(Permission::ReadLocal);
        cfg.policy.write_local = to_setting(Permission::WriteLocal);
        cfg.policy.network = to_setting(Permission::Network);
        cfg.policy.dangerous = to_setting(Permission::Dangerous);
        cfg.tools.allow_agent_config_edit = self.allow_agent_config_edit;
        cfg.filesystem
            .denylist
            .clone_from(&self.filesystem_denylist);
        cfg.policy.tool_overrides.clear();
        for (tool, decision) in &self.overrides {
            cfg.policy
                .tool_overrides
                .insert(tool.as_str().to_owned(), *decision);
        }
        let bytes_per_mb = flm_common::constants::MIB;
        let bytes_per_mb_usize = match usize::try_from(bytes_per_mb) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(%err, "converting bytes_per_mb to usize overflowed");
                1024 * 1024
            }
        };
        let mb_usize = self.max_tool_memory_bytes.div_euclid(bytes_per_mb_usize);
        let mb_u64 = match u64::try_from(mb_usize) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(%err, "converting mb_usize to u64 overflowed");
                flm_config::DEFAULT_MAX_TOOL_MEMORY_MB
            }
        };
        cfg.policy.max_tool_memory_mb = mb_u64.max(flm_config::MIN_TOOL_MEMORY_MB);
        cfg.execution.default_mode = self.execution_mode;
    }

    /// Evaluates the policy to decide the authorization outcome for a tool call.
    ///
    /// Precedence order:
    /// 1. **Global Deny**: if `permission` is present in `deny`, returns [`Decision::Deny`].
    /// 2. **Per-Tool Overrides**: if an override exists for `tool`, returns that decision
    ///    (with the safety guarantee that [`Permission::Dangerous`] is downgraded from `Approve` to `AskUser`).
    /// 3. **Conversation Grants**: if `conv_id` holds an active grant for `(tool, permission)`, returns [`Decision::Approve`].
    /// 4. **Permission Classes**:
    ///    - In `auto_approve`: returns [`Decision::Approve`] (or [`Decision::AskUser`] if dangerous).
    ///    - In `ask`: returns [`Decision::AskUser`].
    ///    - Fallback: returns [`Decision::AskUser`].
    #[must_use]
    pub fn decide(
        &self,
        tool: &ToolName,
        permission: Permission,
        conv_id: Option<&ConversationId>,
    ) -> Decision {
        self.decide_with_taint(tool, permission, conv_id, false)
    }

    /// Evaluates policy with turn-level network taint escalation.
    ///
    /// If `network_tainted` is `true`, any mutating (`WriteLocal`) or privileged (`Dangerous`)
    /// permission that would otherwise be auto-approved is escalated to [`Decision::AskUser`],
    /// overriding conversation grants and permissive defaults to prevent prompt-injection attacks.
    #[must_use]
    pub fn decide_with_taint(
        &self,
        tool: &ToolName,
        permission: Permission,
        conv_id: Option<&ConversationId>,
        network_tainted: bool,
    ) -> Decision {
        if let Some(ref allowed) = self.skill_allowed_tools
            && !allowed.contains(tool)
        {
            return Decision::Deny;
        }
        if let Some(&override_dec) = self.overrides.get(tool)
            && override_dec.is_denied()
        {
            return Decision::Deny;
        }
        if self.deny.contains(&permission) {
            return Decision::Deny;
        }

        let base_decision = self.compute_base_decision(tool, permission, conv_id);

        if network_tainted
            && self.execution_mode != flm_config::SessionExecutionMode::Yolo
            && (permission == Permission::WriteLocal
                || permission == Permission::Dangerous
                || permission == Permission::Network
                || permission == Permission::ConfigWrite)
            && base_decision.is_approved()
        {
            Decision::AskUser
        } else {
            base_decision
        }
    }

    /// Evaluates policy specifically for configuration modification requests.
    ///
    /// Rules:
    /// - Any key matching [`AGENT_LOCKED_KEYS`] is strictly denied in every mode.
    /// - If `allow_agent_config_edit` is `false`, returns [`Decision::Deny`] in every mode.
    /// - In `Yolo` mode with editing enabled, returns [`Decision::Approve`].
    /// - In `Standard` and `Anonymous` modes with editing enabled, returns [`Decision::AskUser`].
    #[must_use]
    pub fn decide_config_write(&self, key: &str) -> Decision {
        if is_agent_locked_key(key) {
            return Decision::Deny;
        }
        if !self.allow_agent_config_edit {
            return Decision::Deny;
        }
        match self.execution_mode {
            flm_config::SessionExecutionMode::Yolo => Decision::Approve,
            flm_config::SessionExecutionMode::PlanReadOnly => Decision::Deny,
            flm_config::SessionExecutionMode::Standard
            | flm_config::SessionExecutionMode::Anonymous => Decision::AskUser,
        }
    }

    pub(super) fn compute_base_decision(
        &self,
        tool: &ToolName,
        permission: Permission,
        conv_id: Option<&ConversationId>,
    ) -> Decision {
        let grant_opt =
            self.evaluate_persisted_grants(tool, None, self.active_workspace.as_deref(), conv_id);
        if grant_opt == Some(Decision::Deny) {
            return Decision::Deny;
        }

        if permission == Permission::ConfigWrite {
            if !self.allow_agent_config_edit {
                return Decision::Deny;
            }
            return match self.execution_mode {
                flm_config::SessionExecutionMode::Yolo => Decision::Approve,
                flm_config::SessionExecutionMode::PlanReadOnly => Decision::Deny,
                flm_config::SessionExecutionMode::Standard
                | flm_config::SessionExecutionMode::Anonymous => Decision::AskUser,
            };
        }

        if let Some(&decision) = self.overrides.get(tool) {
            if permission.is_dangerous() && decision.is_approved() {
                return Decision::AskUser;
            }
            return decision;
        }

        if grant_opt == Some(Decision::Approve) && !permission.is_dangerous() {
            return self
                .effective_approval_floor(tool, false)
                .max(Decision::Approve);
        }

        if let Some(cid) = conv_id
            && self.conversation_grants.has_grant(cid, tool, permission)
        {
            return Decision::Approve;
        }

        if self.auto_approve.contains(&permission) {
            Decision::Approve
        } else {
            Decision::AskUser
        }
    }

    /// Evaluates durable [`PermissionGrantRecord`] entries loaded from `PermissionGrantStore` (`L73.E.1`).
    ///
    /// `Deny` grants take strict precedence over `Allow` grants.
    #[must_use]
    pub fn evaluate_persisted_grants(
        &self,
        tool: &ToolName,
        resource: Option<&str>,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
    ) -> Option<Decision> {
        let effective_ws = workspace.or(self.active_workspace.as_deref());
        let mut matched_allow = false;
        for record in &self.persisted_grants {
            if record.matches_invocation(tool, resource, effective_ws, conv_id) {
                match record.decision {
                    PermissionGrantDecision::Deny => return Some(Decision::Deny),
                    PermissionGrantDecision::Allow => matched_allow = true,
                }
            }
        }
        if matched_allow {
            Some(Decision::Approve)
        } else {
            None
        }
    }

    /// Evaluates authorization for a tool invocation targeting a specific resource path or command (`L73.E.1`, `SEC-08`).
    ///
    /// Hard denials (`PlanReadOnly`, `self.deny`, `[filesystem.denylist]`, `subagent_denied_tools`,
    /// `[permissions]` `Deny` rules, and persisted `Deny` grants) unconditionally override `Allow` grants.
    #[must_use]
    pub fn decide_resource(
        &self,
        tool: &ToolName,
        permission: Permission,
        resource: Option<&str>,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
    ) -> Decision {
        let grant_opt = self.evaluate_persisted_grants(tool, resource, workspace, conv_id);
        if grant_opt == Some(Decision::Deny) {
            return Decision::Deny;
        }
        if let Some(res) = resource
            && self.is_resource_path_hard_denied(tool.as_str(), permission, res, workspace)
        {
            return Decision::Deny;
        }
        let policy_decision = self.evaluate_tool_with_input(tool, permission, resource, conv_id);
        if policy_decision == Decision::Deny {
            return Decision::Deny;
        }
        if grant_opt == Some(Decision::Approve) && !permission.is_dangerous() {
            return self
                .effective_approval_floor(tool, false)
                .max(Decision::Approve);
        }
        policy_decision
    }

    /// Evaluates [`Self::decide_resource`] across ALL candidate paths/targets extracted from `args`,
    /// folding decisions with [`Decision::max`] so any `Deny` or `AskUser` target dominates (`SEC-08`).
    #[must_use]
    pub fn decide_resources_for_args(
        &self,
        tool: &ToolName,
        permission: Permission,
        args: &serde_json::Value,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
    ) -> Decision {
        let inputs = crate::policy::extract_policy_inputs_from_args(tool.as_str(), args);
        if inputs.is_empty() {
            return self.decide_resource(tool, permission, None, workspace, conv_id);
        }
        let mut worst = Decision::Approve;
        for inp in &inputs {
            let dec =
                self.decide_resource(tool, permission, Some(inp.as_str()), workspace, conv_id);
            worst = worst.max(dec);
            if worst == Decision::Deny {
                return Decision::Deny;
            }
        }
        worst
    }

    /// Evaluates [`Self::decide_resources_for_args`] with turn-level Biba taint downgrade (`SEC-08`).
    #[must_use]
    pub fn decide_resources_for_args_with_taint(
        &self,
        tool: &ToolName,
        permission: Permission,
        args: &serde_json::Value,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
        network_tainted: bool,
    ) -> Decision {
        let base = self.decide_resources_for_args(tool, permission, args, workspace, conv_id);
        if network_tainted
            && self.execution_mode != flm_config::SessionExecutionMode::Yolo
            && matches!(
                permission,
                Permission::WriteLocal
                    | Permission::Dangerous
                    | Permission::Network
                    | Permission::ConfigWrite
            )
            && base.is_approved()
        {
            Decision::AskUser
        } else {
            base
        }
    }

    /// Evaluates [`Self::decide_resource`] with turn-level Biba taint downgrade (`SEC-08`).
    #[must_use]
    pub fn decide_resource_with_taint(
        &self,
        tool: &ToolName,
        permission: Permission,
        resource: Option<&str>,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
        network_tainted: bool,
    ) -> Decision {
        let base = self.decide_resource(tool, permission, resource, workspace, conv_id);
        if network_tainted
            && self.execution_mode != flm_config::SessionExecutionMode::Yolo
            && matches!(
                permission,
                Permission::WriteLocal
                    | Permission::Dangerous
                    | Permission::Network
                    | Permission::ConfigWrite
            )
            && base.is_approved()
        {
            Decision::AskUser
        } else {
            base
        }
    }

    fn is_resource_path_hard_denied(
        &self,
        tool_name: &str,
        permission: Permission,
        resource: &str,
        workspace: Option<&std::path::Path>,
    ) -> bool {
        let is_fs_like = matches!(permission, Permission::ReadLocal | Permission::WriteLocal)
            || crate::policy::is_file_mutation_tool_name(tool_name);
        if !is_fs_like {
            return false;
        }
        let candidate = std::path::Path::new(resource.trim());
        let resolved_candidate = if candidate.is_absolute()
            || resource.trim().starts_with("~/")
            || resource.trim() == "~"
        {
            candidate.to_path_buf()
        } else if let Some(ws) = workspace.or(self.active_workspace.as_deref()) {
            ws.join(candidate)
        } else {
            candidate.to_path_buf()
        };
        self.is_path_hard_denied(&resolved_candidate)
    }

    /// Sets the active workspace root path used when evaluating `PermissionGrantScope::Workspace` grants (`L73.E.1`).
    pub fn set_active_workspace(&mut self, workspace: Option<std::path::PathBuf>) {
        self.active_workspace = workspace;
    }

    /// Inserts or updates a durable [`PermissionGrantRecord`] in this policy (`L73.E.1`).
    pub fn upsert_permission_grant(&mut self, record: PermissionGrantRecord) {
        if let Some(existing) = self
            .persisted_grants
            .iter_mut()
            .find(|g| g.grant_id == record.grant_id)
        {
            *existing = record;
        } else {
            self.persisted_grants.push(record);
        }
    }

    /// Removes a durable [`PermissionGrantRecord`] by `grant_id` (`L73.E.1`).
    pub fn remove_permission_grant(&mut self, grant_id: &str) -> bool {
        let len_before = self.persisted_grants.len();
        self.persisted_grants.retain(|g| g.grant_id != grant_id);
        self.persisted_grants.len() < len_before
    }

    /// Loads durable [`PermissionGrantRecord`] entries into this policy (`L73.E.1`).
    pub fn load_permission_grants(
        &mut self,
        records: impl IntoIterator<Item = PermissionGrantRecord>,
    ) {
        for record in records {
            self.upsert_permission_grant(record);
        }
    }

    /// Returns all durable [`PermissionGrantRecord`] entries loaded in this policy (`L73.E.1`).
    #[must_use]
    pub fn permission_grants(&self) -> &[PermissionGrantRecord] {
        &self.persisted_grants
    }

    /// Records a conversation-scoped approval grant for a tool.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::DangerousCannotBeGranted`] if `permission` is [`Permission::Dangerous`].
    pub fn grant_for_conversation(
        &mut self,
        conversation_id: ConversationId,
        tool: ToolName,
        permission: Permission,
    ) -> Result<bool, PolicyError> {
        self.conversation_grants
            .grant(conversation_id, tool, permission)
    }

    /// Revokes a conversation-scoped approval grant.
    pub fn revoke_conversation_grant(
        &mut self,
        conversation_id: &ConversationId,
        tool: &ToolName,
        permission: Permission,
    ) -> bool {
        self.conversation_grants
            .revoke(conversation_id, tool, permission)
    }

    /// Clears all grants for a specific conversation.
    pub fn clear_conversation_grants(&mut self, conversation_id: &ConversationId) -> bool {
        self.conversation_grants.clear_conversation(conversation_id)
    }

    /// Sets a per-tool decision override.
    pub fn set_override(&mut self, tool: ToolName, decision: Decision) -> Option<Decision> {
        self.overrides.insert(tool, decision)
    }

    /// Removes a per-tool decision override if present.
    pub fn remove_override(&mut self, tool: &ToolName) -> Option<Decision> {
        self.overrides.remove(tool)
    }

    /// Gets the per-tool decision override if configured.
    #[must_use]
    pub fn get_override(&self, tool: &ToolName) -> Option<Decision> {
        self.overrides.get(tool).copied()
    }

    /// Sets the decision bucket for a given permission class.
    pub fn set_permission_class(&mut self, permission: Permission, decision: Decision) {
        if self.auto_approve.contains(&permission) {
            let removed = self.auto_approve.remove(&permission);
            debug_assert!(removed);
        }
        if self.ask.contains(&permission) {
            let removed = self.ask.remove(&permission);
            debug_assert!(removed);
        }
        if self.deny.contains(&permission) {
            let removed = self.deny.remove(&permission);
            debug_assert!(removed);
        }

        match decision {
            Decision::Approve => {
                let inserted = self.auto_approve.insert(permission);
                debug_assert!(inserted);
            }
            Decision::AskUser => {
                let inserted = self.ask.insert(permission);
                debug_assert!(inserted);
            }
            Decision::Deny => {
                let inserted = self.deny.insert(permission);
                debug_assert!(inserted);
            }
        }
    }

    /// Explicitly grants a conversation-scoped tool permission for the current session.
    pub fn grant_session_explicit(
        &mut self,
        conversation_id: ConversationId,
        tool: ToolName,
        permission: Permission,
    ) -> bool {
        self.conversation_grants
            .grant_session_explicit(conversation_id, tool, permission)
    }
    pub(crate) fn effective_approval_floor(
        &self,
        tool: &ToolName,
        is_allowed_plan_artifact: bool,
    ) -> Decision {
        let tool_str = tool.as_str();
        let canonical = ToolName::new(flm_config::PermissionsMatrixConfig::canonical_tool_key(
            tool_str,
        ));
        let mut floor = if is_allowed_plan_artifact {
            Decision::Approve
        } else {
            mode_floor_for_tool_override(tool_str, self.execution_mode)
        };
        if let Some(&ov) = self
            .overrides
            .get(tool)
            .or_else(|| self.overrides.get(&canonical))
        {
            floor = floor.max(ov);
        }
        floor
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self::default_desktop()
    }
}

pub(crate) fn mode_floor_for_tool_override(
    tool_name: &str,
    mode: flm_config::SessionExecutionMode,
) -> Decision {
    if matches!(
        mode,
        flm_config::SessionExecutionMode::Standard | flm_config::SessionExecutionMode::Yolo
    ) {
        return Decision::Approve;
    }
    let trimmed = tool_name.trim();
    if matches!(
        trimmed,
        "shell"
            | "bash"
            | "exec_shell"
            | "terminal_exec"
            | "terminal_send_input"
            | "run_command"
            | "config_set"
            | "storage_recovery"
    ) {
        return Decision::Deny;
    }
    if crate::policy::is_file_mutation_tool_name(trimmed)
        || matches!(
            trimmed,
            "todowrite"
                | "memory_put"
                | "memory_condense"
                | "schedule"
                | "vcs_restore"
                | "vcs_clone"
        )
    {
        return Decision::Deny;
    }
    if matches!(
        mode,
        flm_config::SessionExecutionMode::Anonymous
            | flm_config::SessionExecutionMode::PlanReadOnly
    ) && matches!(
        trimmed,
        "http_request"
            | "http_fetch"
            | "web_fetch"
            | "web_search"
            | "wikipedia"
            | "webview_inspect"
            | "python"
    ) {
        return Decision::AskUser;
    }
    Decision::Approve
}
