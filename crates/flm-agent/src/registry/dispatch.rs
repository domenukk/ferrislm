use crate::{
    ConversationId, Decision, Permission, Tool, ToolError, ToolName,
    registry::{TOOL_ARGS_MAX_BYTES, TOOL_RESULT_MAX_BYTES, ToolCallRequest, ToolRegistry},
};

tokio::task_local! {
    static DISPATCH_CONVERSATION_ID: String;
}

/// Returns the active [`ConversationId`] string scoped to the current [`ToolRegistry::dispatch`] call, if any.
#[must_use]
#[cfg(feature = "tool-webview")]
pub(crate) fn current_dispatch_conversation_id() -> Option<String> {
    match DISPATCH_CONVERSATION_ID.try_with(Clone::clone) {
        Ok(cid) if !cid.is_empty() => Some(cid),
        Ok(_empty) => None,
        Err(err) => {
            tracing::trace!(error = %err, "no active DISPATCH_CONVERSATION_ID on current task");
            None
        }
    }
}

/// JSON argument key for target file path in filesystem mutation tools.
pub(crate) const ARG_KEY_PATH: &str = "path";

/// Milliseconds per second used when clamping tool execution timeouts.
const MILLIS_PER_SEC: u64 = 1_000;

/// Sentinel marker placed in `std::io::Error::other` when [`BoundedByteCountWriter`] exceeds `limit`.
const BYTE_LIMIT_EXCEEDED_MARKER: &str = "byte_limit_exceeded";

/// Stack-only [`std::io::Write`] sink that counts serialized bytes and short-circuits at `limit + 1`
/// with zero heap allocation (`L176.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BoundedByteCountWriter {
    count: usize,
    limit: usize,
}

impl BoundedByteCountWriter {
    #[must_use]
    const fn new(limit: usize) -> Self {
        Self { count: 0, limit }
    }

    #[must_use]
    const fn count(&self) -> usize {
        self.count
    }

    #[must_use]
    const fn exceeded(&self) -> bool {
        self.count > self.limit
    }
}

impl std::io::Write for BoundedByteCountWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.count = self.count.saturating_add(buf.len());
        if self.count > self.limit {
            return Err(std::io::Error::other(BYTE_LIMIT_EXCEEDED_MARKER));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[must_use]
fn redacted_content_to_json_value(redacted: std::borrow::Cow<'_, str>) -> serde_json::Value {
    serde_json::Value::String(redacted.into_owned())
}

impl ToolRegistry {
    /// Returns the declared [`Permission`] for an enabled outer or inner tool, if registered.
    #[must_use]
    pub fn declared_permission(&self, tool_name: &ToolName) -> Option<Permission> {
        if let Some(tool) = self.get(tool_name) {
            return Some(tool.permission());
        }
        if self.is_tool_enabled(tool_name.as_str()) {
            return self.inner_permissions.get(tool_name).copied();
        }
        None
    }

    /// Returns the declared [`llm_tool::ToolProvenance`] for an enabled outer or inner tool, if registered.
    #[must_use]
    pub fn declared_provenance(&self, tool_name: &ToolName) -> Option<llm_tool::ToolProvenance> {
        if let Some(tool) = self.get(tool_name) {
            return Some(tool.tool_provenance());
        }
        if self.is_tool_enabled(tool_name.as_str()) {
            return self.inner.provenance(tool_name.as_str()).map(|inner_prov| {
                if inner_prov.is_trusted()
                    && let Some(perm) = self.inner_permissions.get(tool_name)
                {
                    perm.to_tool_provenance()
                } else {
                    inner_prov
                }
            });
        }
        None
    }

    #[must_use]
    fn redact_inner_tool_output(&self, content: &str) -> serde_json::Value {
        let active_vault = self.active_surrogate_vault();
        let redacted =
            crate::tool_outcome::redact_with_surrogate_vault(active_vault.as_ref(), content);
        redacted_content_to_json_value(redacted)
    }
    /// Dispatches a tool execution where user authorization has already been explicitly granted.
    ///
    /// Still enforces global deny rules, argument validation, size limits, and timeouts.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] if the tool is unknown, globally denied, invalid, or fails execution.
    pub async fn dispatch_authorized(
        &self,
        tool_name: &ToolName,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        if !self.is_tool_enabled(tool_name.as_str()) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "tool '{}' is disabled in configuration ([tools].enabled_tools or [mcp].servers)",
                    tool_name.as_str()
                ),
            });
        }

        let normalized_cow = Self::normalize_tool_args_for_dispatch(tool_name.as_str(), args);
        let args = normalized_cow.as_ref();

        if let Some(tool) = self.tools.get(tool_name) {
            let active_policy = self.effective_policy();
            let allowed_plan_artifact = !active_policy.strict_write_lockdown
                && active_policy.execution_mode == flm_config::SessionExecutionMode::PlanReadOnly
                && active_policy.are_plan_artifact_args_allowed(tool_name.as_str(), args);
            if active_policy.deny.contains(&tool.permission()) && !allowed_plan_artifact {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: tool.permission(),
                    reason: "permission class is globally denied by policy".to_owned(),
                });
            }

            if active_policy.get_override(tool_name) == Some(Decision::Deny) {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: tool.permission(),
                    reason: "tool is explicitly denied by override".to_owned(),
                });
            }
            if active_policy.decide_resources_for_args(
                tool_name,
                tool.permission(),
                args,
                active_policy.active_workspace.as_deref(),
                None,
            ) == Decision::Deny
            {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: tool.permission(),
                    reason: "execution denied by resource security policy".to_owned(),
                });
            }
            self.pre_authorize_and_activate_tool(tool_name, args)
                .await?;
            return self.execute_tool(tool.as_ref(), args).await;
        }

        if self.inner.contains(tool_name.as_str()) {
            let declared_perm =
                self.inner_permissions
                    .get(tool_name)
                    .copied()
                    .ok_or_else(|| ToolError::PermissionDenied {
                        name: tool_name.clone(),
                        permission: Permission::Dangerous,
                        reason: "inner tool registered without an explicit permission declaration"
                            .to_owned(),
                    })?;
            if self.policy.get_override(tool_name) == Some(Decision::Deny) {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: declared_perm,
                    reason: "tool is explicitly denied by override".to_owned(),
                });
            }
            return match self
                .inner
                .dispatch(tool_name.as_str(), args.clone(), &self.tool_context)
                .await
            {
                Ok(out) => Ok(self.redact_inner_tool_output(out.content())),
                Err(err) => Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: format!("llm-tool error: {err:?}"),
                }),
            };
        }

        Err(ToolError::UnknownTool {
            name: tool_name.clone(),
        })
    }

    /// Dispatches a tool execution request, enforcing security policy, schemas, size caps, and timeouts.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] if the tool is unknown, denied by policy, requires user approval,
    /// fails argument validation, times out, or errors during execution.
    pub async fn dispatch(
        &self,
        tool_name: &ToolName,
        args: &serde_json::Value,
        conv_id: Option<&ConversationId>,
    ) -> Result<serde_json::Value, ToolError> {
        if !self.is_tool_enabled(tool_name.as_str()) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "tool '{}' is disabled in configuration ([tools].enabled_tools or [mcp].servers)",
                    tool_name.as_str()
                ),
            });
        }

        let normalized_cow = Self::normalize_tool_args_for_dispatch(tool_name.as_str(), args);
        let args = normalized_cow.as_ref();
        let active_policy = self.effective_policy();
        if let Some(tool) = self.get(tool_name) {
            let decision = active_policy.decide_resources_for_args(
                tool_name,
                tool.permission(),
                args,
                active_policy.active_workspace.as_deref(),
                conv_id,
            );
            match decision {
                Decision::Deny => {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name.clone(),
                        permission: tool.permission(),
                        reason: "execution denied by security policy".to_owned(),
                    });
                }
                Decision::AskUser => {
                    let Some(broker) = &self.broker else {
                        return Err(ToolError::PermissionDenied {
                            name: tool_name.clone(),
                            permission: tool.permission(),
                            reason: "execution requires explicit user authorization".to_owned(),
                        });
                    };
                    let req = crate::broker::ApprovalRequest::new(
                        format!("dispatch_{}", tool_name.as_str()),
                        tool_name.to_string(),
                        tool.permission(),
                        Some(args.to_string()),
                        format!(
                            "Tool '{}' ({}) requires authorization",
                            tool_name.as_str(),
                            tool.permission()
                        ),
                    )
                    .with_session_id(conv_id.map(|c| c.0.clone()));
                    match broker.request(req).await {
                        flm_config::ApprovalGrantScope::DenyOnce
                        | flm_config::ApprovalGrantScope::NeverAllowPath
                        | flm_config::ApprovalGrantScope::NeverAllowCommand
                        | flm_config::ApprovalGrantScope::AbortScript => {
                            return Err(ToolError::PermissionDenied {
                                name: tool_name.clone(),
                                permission: tool.permission(),
                                reason: "execution denied by user approval broker".to_owned(),
                            });
                        }
                        flm_config::ApprovalGrantScope::AllowOnce
                        | flm_config::ApprovalGrantScope::AllowForSession
                        | flm_config::ApprovalGrantScope::RunCommandOnce
                        | flm_config::ApprovalGrantScope::AllowCommandForSession
                        | flm_config::ApprovalGrantScope::AllowExactCommandAlways
                        | flm_config::ApprovalGrantScope::AllowCommandPrefixAlways
                        | flm_config::ApprovalGrantScope::AllowThisFileAlways
                        | flm_config::ApprovalGrantScope::AllowThisFolderAlways => {}
                    }
                }
                Decision::Approve => {}
            }
            self.pre_authorize_and_activate_tool(tool_name, args)
                .await?;
            return match conv_id.map(|c| c.as_str().trim()).filter(|s| !s.is_empty()) {
                Some(cid) => {
                    DISPATCH_CONVERSATION_ID
                        .scope(cid.to_owned(), self.execute_tool(tool.as_ref(), args))
                        .await
                }
                None => self.execute_tool(tool.as_ref(), args).await,
            };
        }

        if self.inner.contains(tool_name.as_str()) {
            let declared_permission = self
                .inner_permissions
                .get(tool_name)
                .copied()
                .ok_or_else(|| ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: Permission::Dangerous,
                    reason: "inner #[llm_tool] tool requires an explicit Permission declared via register_inner_with_permission".to_owned(),
                })?;
            match active_policy.decide(tool_name, declared_permission, conv_id) {
                Decision::Deny => {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name.clone(),
                        permission: declared_permission,
                        reason: "execution denied by security policy".to_owned(),
                    });
                }
                Decision::AskUser => {
                    let Some(broker) = &self.broker else {
                        return Err(ToolError::PermissionDenied {
                            name: tool_name.clone(),
                            permission: declared_permission,
                            reason: "execution requires explicit user authorization".to_owned(),
                        });
                    };
                    let req = crate::broker::ApprovalRequest::new(
                        format!("dispatch_inner_{}", tool_name.as_str()),
                        tool_name.to_string(),
                        declared_permission,
                        Some(args.to_string()),
                        format!(
                            "Tool '{}' ({declared_permission}) requires authorization",
                            tool_name.as_str()
                        ),
                    )
                    .with_session_id(conv_id.map(|c| c.0.clone()));
                    match broker.request(req).await {
                        flm_config::ApprovalGrantScope::DenyOnce
                        | flm_config::ApprovalGrantScope::NeverAllowPath
                        | flm_config::ApprovalGrantScope::NeverAllowCommand
                        | flm_config::ApprovalGrantScope::AbortScript => {
                            return Err(ToolError::PermissionDenied {
                                name: tool_name.clone(),
                                permission: declared_permission,
                                reason: "execution denied by user approval broker".to_owned(),
                            });
                        }
                        flm_config::ApprovalGrantScope::AllowOnce
                        | flm_config::ApprovalGrantScope::AllowForSession
                        | flm_config::ApprovalGrantScope::RunCommandOnce
                        | flm_config::ApprovalGrantScope::AllowCommandForSession
                        | flm_config::ApprovalGrantScope::AllowExactCommandAlways
                        | flm_config::ApprovalGrantScope::AllowCommandPrefixAlways
                        | flm_config::ApprovalGrantScope::AllowThisFileAlways
                        | flm_config::ApprovalGrantScope::AllowThisFolderAlways => {}
                    }
                }
                Decision::Approve => {}
            }
            return match self
                .inner
                .dispatch(tool_name.as_str(), args.clone(), &self.tool_context)
                .await
            {
                Ok(out) => Ok(self.redact_inner_tool_output(out.content())),
                Err(err) => Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: format!("llm-tool error: {err:?}"),
                }),
            };
        }
        Err(ToolError::UnknownTool {
            name: tool_name.clone(),
        })
    }

    /// Dispatches a tool execution using a structured [`ToolCallRequest`].
    ///
    /// # Errors
    /// Returns [`ToolError`] if dispatch or execution fails.
    pub async fn dispatch_request(
        &self,
        req: &ToolCallRequest,
    ) -> Result<serde_json::Value, ToolError> {
        self.dispatch(&req.name, &req.arguments, req.conversation_id.as_ref())
            .await
    }

    /// Executes a tool request. If the tool is disabled or missing, returns [`ToolError::NotFound`].
    ///
    /// # Errors
    /// Returns [`ToolError::NotFound`] if disabled or unregistered, or the execution error.
    pub async fn execute(&self, req: &ToolCallRequest) -> Result<serde_json::Value, ToolError> {
        if !self.is_tool_enabled(req.name.as_str()) || !self.contains(&req.name) {
            return Err(ToolError::NotFound {
                name: req.name.clone(),
                detail: format!("tool '{}' is disabled or not found", req.name),
            });
        }
        self.dispatch_request(req).await
    }

    /// Dispatches a tool synchronously.
    ///
    /// # Errors
    /// Returns [`ToolError`] if permission is denied, arguments fail validation, or execution fails.
    pub fn dispatch_sync(
        &self,
        tool_name: &ToolName,
        args: &serde_json::Value,
        conv_id: Option<&ConversationId>,
    ) -> Result<serde_json::Value, ToolError> {
        let tool = self
            .tools
            .get(tool_name)
            .ok_or_else(|| ToolError::UnknownTool {
                name: tool_name.clone(),
            })?;
        let normalized_cow = Self::normalize_tool_args_for_dispatch(tool.name().as_str(), args);
        let args = normalized_cow.as_ref();
        let active_policy = self.effective_policy();
        let decision = active_policy.decide_resources_for_args(
            tool_name,
            tool.permission(),
            args,
            active_policy.active_workspace.as_deref(),
            conv_id,
        );
        match decision {
            Decision::Deny => {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: tool.permission(),
                    reason: "execution denied by security policy".to_owned(),
                });
            }
            Decision::AskUser => {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: tool.permission(),
                    reason: "execution requires explicit user authorization".to_owned(),
                });
            }
            Decision::Approve => {}
        }

        Self::validate_and_check_size(tool.as_ref(), args)?;
        let schema_normalized = tool.spec().normalize_arg_aliases(args);
        let result = tool.execute_sync(&schema_normalized)?;
        Self::check_result_size(tool.name(), &result)?;
        Ok(result)
    }

    pub(crate) async fn execute_tool(
        &self,
        tool: &dyn Tool,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let normalized_cow = Self::normalize_tool_args_for_dispatch(tool.name().as_str(), args);
        // Execute with exactly the arguments validation accepts: `validate_args` resolves the
        // schema-driven aliases (`text`/`contents` -> `content`, `cmd` -> `command`, ...), so a call
        // that validates must also reach the tool under the canonical keys.
        let schema_normalized = tool.spec().normalize_arg_aliases(normalized_cow.as_ref());
        let args = &schema_normalized;
        Self::validate_and_check_size(tool, args)?;
        let duration = tool.timeout_for(args);
        let timeout_ms = duration
            .as_secs()
            .saturating_mul(MILLIS_PER_SEC)
            .saturating_add(u64::from(duration.subsec_millis()));
        let active_vault = self.active_surrogate_vault();
        let active_bindings = self.active_surrogate_host_bindings();
        let authorized_fut = crate::tool_outcome::with_optional_surrogate_host_bindings_scope(
            active_bindings,
            crate::tool_outcome::with_optional_surrogate_vault_scope(
                active_vault.clone(),
                crate::tool_outcome::with_authorized_registry_dispatch(tool.execute(args)),
            ),
        );
        let Ok(res) =
            crate::tools::schedule::driver::timeout_future(duration, authorized_fut).await
        else {
            tracing::warn!(timeout_ms, name = %tool.name(), "Tool execution timed out");
            return Err(ToolError::Timeout {
                name: tool.name().clone(),
                timeout_ms,
            });
        };
        let mut result = res?;
        crate::tool_outcome::redact_json_with_surrogate_vault(active_vault.as_ref(), &mut result);
        Self::check_result_size(tool.name(), &result)?;
        Ok(result)
    }

    fn rename_alias_key(
        map: &mut serde_json::Map<String, serde_json::Value>,
        alias: &str,
        canonical: &str,
    ) {
        let Some(val) = map.remove(alias) else {
            return;
        };
        if !map.contains_key(canonical) {
            map.insert(canonical.to_owned(), val);
        }
    }

    #[must_use]
    fn normalize_common_object_aliases(
        tool_name: &str,
        obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Option<serde_json::Map<String, serde_json::Value>> {
        let pairs: &[(&str, &str)] = match tool_name {
            "file_read" | "read_file" | "file_write" | "write_file" | "list_dir" => &[
                ("file", ARG_KEY_PATH),
                ("filepath", ARG_KEY_PATH),
                ("file_path", ARG_KEY_PATH),
            ],
            "search_files" | "grep" => &[("pattern", "query")],
            "fs_copy" | "fs_move" => &[("from", "from_path"), ("to", "to_path")],
            "vcs_clone" => &[("dest", "destination")],
            "vcs_restore" => &[("files", "paths")],
            _ => return None,
        };
        if !pairs.iter().any(|(alias, _)| obj.contains_key(*alias)) {
            return None;
        }
        let mut cloned = obj.clone();
        for (alias, canonical) in pairs {
            Self::rename_alias_key(&mut cloned, alias, canonical);
        }
        Some(cloned)
    }

    #[must_use]
    pub(crate) fn normalize_tool_args_for_dispatch<'a>(
        tool_name: &str,
        args: &'a serde_json::Value,
    ) -> std::borrow::Cow<'a, serde_json::Value> {
        if tool_name == crate::names::TOOL_NAME_BATCH {
            return std::borrow::Cow::Owned(crate::tools::batch::normalize_batch_args(args));
        }
        if matches!(
            tool_name,
            crate::names::TOOL_NAME_EDIT_FILE | "replace_in_file"
        ) && let Some(obj) = args.as_object()
            && (!obj.contains_key("old_str")
                || !obj.contains_key("new_str")
                || !obj.contains_key("path"))
            && let Ok(parsed) =
                serde_json::from_value::<crate::tools::fs::EditFileArgs>(args.clone())
            && let Ok(canon) = serde_json::to_value(parsed)
        {
            return std::borrow::Cow::Owned(canon);
        }
        if let Some(obj) = args.as_object()
            && let Some(normalized) = Self::normalize_common_object_aliases(tool_name, obj)
        {
            return std::borrow::Cow::Owned(serde_json::Value::Object(normalized));
        }
        std::borrow::Cow::Borrowed(args)
    }

    /// Measures the serialized JSON byte length of `value` up to `limit` inclusive using the
    /// stack-only `BoundedByteCountWriter` without allocating a heap buffer.
    ///
    /// # Errors
    /// Returns `Err(observed_bytes)` immediately once serialization writes `limit + 1` or more bytes.
    pub fn check_serialized_byte_limit<T: serde::Serialize + ?Sized>(
        value: &T,
        limit: usize,
    ) -> Result<usize, usize> {
        let mut writer = BoundedByteCountWriter::new(limit);
        match serde_json::to_writer(&mut writer, value) {
            Ok(()) => Ok(writer.count()),
            Err(err) => {
                if writer.exceeded() {
                    Err(writer.count())
                } else {
                    tracing::warn!(error = %err, "unexpected non-limit error in check_serialized_byte_limit");
                    Err(limit.saturating_add(1))
                }
            }
        }
    }

    pub(crate) fn validate_and_check_size(
        tool: &dyn Tool,
        args: &serde_json::Value,
    ) -> Result<(), ToolError> {
        let mut writer = BoundedByteCountWriter::new(TOOL_ARGS_MAX_BYTES);
        if let Err(e) = serde_json::to_writer(&mut writer, args) {
            if writer.exceeded() {
                return Err(ToolError::TooLarge {
                    name: tool.name().clone(),
                    detail: format!(
                        "arguments payload of at least {} bytes exceeds maximum allowed {TOOL_ARGS_MAX_BYTES} bytes",
                        writer.count()
                    ),
                });
            }
            return Err(ToolError::InvalidArgs {
                name: tool.name().clone(),
                reason: format!("failed to serialize arguments: {e}"),
            });
        }
        tool.spec().validate_args(args)
    }

    pub(crate) fn check_result_size(
        tool_name: &ToolName,
        result: &serde_json::Value,
    ) -> Result<(), ToolError> {
        let mut writer = BoundedByteCountWriter::new(TOOL_RESULT_MAX_BYTES);
        if let Err(e) = serde_json::to_writer(&mut writer, result) {
            if writer.exceeded() {
                return Err(ToolError::TooLarge {
                    name: tool_name.clone(),
                    detail: format!(
                        "result payload of at least {} bytes exceeds maximum allowed {TOOL_RESULT_MAX_BYTES} bytes",
                        writer.count()
                    ),
                });
            }
            return Err(ToolError::Internal {
                name: tool_name.clone(),
                message: format!("failed to serialize tool result: {e}"),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_byte_count_writer_exact_boundary_and_short_circuit() {
        let exact = serde_json::Value::String("abcd".to_owned()); // `"abcd"` = 6 bytes
        assert_eq!(ToolRegistry::check_serialized_byte_limit(&exact, 6), Ok(6));
        assert!(ToolRegistry::check_serialized_byte_limit(&exact, 5).is_err());

        let large_items: Vec<String> = (0..1_000).map(|i| format!("entry_{i:04}")).collect();
        let err_count = ToolRegistry::check_serialized_byte_limit(&large_items, 64)
            .expect_err("1000-element array must short-circuit past 64 bytes");
        assert!(err_count > 64 && err_count < 128);
    }
}
