//! Submodule `python_tail` extracted from `python.rs` (`L113.B`).

pub(super) use super::*;

impl PythonTool {
    fn build_dynamic_import_exception(call_args: &[monty_types::MontyObject]) -> MontyException {
        let requested = call_args
            .first()
            .and_then(|v| v.as_ref().as_str())
            .unwrap_or("");
        let is_virtual = matches!(
            requested,
            "os" | "os.path"
                | "posixpath"
                | "sys"
                | "glob"
                | "shutil"
                | "time"
                | "datetime"
                | "io"
                | "uuid"
                | "hashlib"
                | "csv"
                | "random"
                | "statistics"
                | "subprocess"
                | "http"
                | "http.server"
                | "http.client"
                | "socket"
                | "socketserver"
                | "functools"
                | "threading"
                | "urllib"
                | "urllib.request"
                | "urllib.parse"
                | "json"
                | "math"
                | "re"
                | "mobile"
                | "tools"
                | "requests"
        );
        if is_virtual {
            MontyException::new(
                ExcType::ImportError,
                Some(format!(
                    "dynamic __import__('{requested}') is not supported in monty; use a top-level `import {requested}` statement instead"
                )),
            )
        } else {
            MontyException::new(
                ExcType::ModuleNotFoundError,
                Some(format!("No module named '{requested}'")),
            )
        }
    }

    fn build_unknown_python_tool_exception(function_name: &str) -> MontyException {
        let is_unsupported_py_builtin = matches!(
            function_name,
            "compile"
                | "memoryview"
                | "classmethod"
                | "staticmethod"
                | "property"
                | "breakpoint"
                | "input"
                | "help"
                | "credits"
                | "license"
                | "copyright"
        );
        let msg = if is_unsupported_py_builtin {
            format!(
                "Python builtin '{function_name}' is not supported in the embedded monty runtime"
            )
        } else {
            format!(
                "unknown agent tool '{function_name}'. Call tools.list() to view all available tools, or tools.help('name') for documentation."
            )
        };
        MontyException::new(ExcType::NameError, Some(msg))
    }

    fn select_strictest_subagent_permission(
        spawn_name: &ToolName,
        base_perm: Permission,
        requested_capabilities: &[Permission],
        args_json: &serde_json::Value,
        loop_state: &PythonExecutionLoopState,
    ) -> Permission {
        let score = |perm: Permission| {
            let eval_perm = if loop_state.network_tainted && perm == Permission::WriteLocal {
                Permission::Dangerous
            } else {
                perm
            };
            let decision = loop_state
                .active_policy
                .decide_resources_for_args_with_taint(
                    spawn_name,
                    eval_perm,
                    args_json,
                    loop_state.active_policy.active_workspace.as_deref(),
                    loop_state.state.conversation_id.as_ref(),
                    loop_state.network_tainted,
                );
            (decision, eval_perm, perm)
        };
        let mut selected = base_perm;
        let mut best_score = score(base_perm);
        for &cap in requested_capabilities {
            let cap_score = score(cap);
            if cap_score > best_score {
                best_score = cap_score;
                selected = cap;
            }
        }
        selected
    }

    pub(super) async fn try_handle_special_or_requests_call(
        &self,
        function_name: &str,
        args: &[monty_types::MontyObject],
        kwargs: &[(monty_types::MontyObject, monty_types::MontyObject)],
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<Option<monty_types::ExtFunctionResult>, ToolError> {
        if let Some(classification) = crate::tools::python_vfs::classify_python_vfs_call(
            function_name,
            args,
            kwargs,
            loop_state.network_tainted,
        ) {
            if !loop_state.state.enable_vfs {
                return Err(ToolError::PermissionDenied {
                    name: ToolName::new(TOOL_NAME_PYTHON),
                    permission: Permission::WriteLocal,
                    reason: "Python virtual filesystem (open, os.path.*, replace_file_content) is disabled by [tools].python_enable_vfs = false".to_owned(),
                });
            }
            if let Some(denied_exc) = self
                .check_and_authorize_tool_call(
                    &classification.target_tool,
                    classification.permission,
                    &classification.call_args_json,
                    loop_state,
                )
                .await?
            {
                let trace_name = match function_name {
                    "open" | "__virtual_open" => "open".to_owned(),
                    "replace_file_content" => "replace_file_content".to_owned(),
                    _ => classification.trace_name,
                };
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: trace_name,
                    ok: false,
                    permission: classification.permission.to_string(),
                });
                return Ok(Some(monty_types::ExtFunctionResult::Error(denied_exc)));
            }
        }

        let http_script_ctx = loop_state.http_script_context.clone();
        let _http_script_guard =
            http_script_ctx.map(crate::tools::python_stdlib::enter_python_http_script_scope);
        if function_name == crate::tools::python_stdlib::FN_HTTP_SERVER_START
            && let Ok(sandbox) = crate::tools::python_bridge::resolve_python_sandbox(
                loop_state.state.workspace_context.as_ref(),
                &loop_state.state.tools,
                &loop_state.tool_name,
            )
        {
            loop_state
                .virtual_file_table
                .flush_all(&sandbox, &loop_state.tool_name)?;
        }
        if let Some(special_res) = crate::tools::python_bridge::try_handle_python_special_function(
            function_name,
            (args, kwargs),
            loop_state.state.workspace_context.as_ref(),
            &loop_state.state.tools,
            &loop_state.tool_name,
            &mut loop_state.virtual_file_table,
            loop_state.state.enable_vfs,
        )? {
            if let Some(classification) = crate::tools::python_vfs::classify_python_vfs_call(
                function_name,
                args,
                kwargs,
                loop_state.network_tainted,
            ) {
                let trace_name = match function_name {
                    "open" | "__virtual_open" => "open".to_owned(),
                    "replace_file_content" => "replace_file_content".to_owned(),
                    _ => classification.trace_name,
                };
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: trace_name,
                    ok: !matches!(special_res, monty_types::ExtFunctionResult::Error(_)),
                    permission: classification.permission.to_string(),
                });
            }
            return Ok(Some(special_res));
        }

        if crate::tools::python_requests::is_virtual_requests_call(function_name) {
            return self
                .handle_virtual_requests_ext_call(function_name, args, kwargs, loop_state)
                .await;
        }

        if crate::tools::python_requests::is_virtual_response_json_call(function_name) {
            let res = crate::tools::python_requests::handle_response_json_call(
                loop_state.response_json_cache.get(function_name),
            );
            return Ok(Some(res));
        }

        if crate::tools::python_llm_bridge::is_python_llm_call(function_name) {
            return self
                .handle_python_llm_or_agent_ext_call(function_name, args, kwargs, loop_state)
                .await;
        }

        Ok(None)
    }

    async fn handle_python_llm_or_agent_ext_call(
        &self,
        function_name: &str,
        args: &[monty_types::MontyObject],
        kwargs: &[(monty_types::MontyObject, monty_types::MontyObject)],
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<Option<monty_types::ExtFunctionResult>, ToolError> {
        let run_id = loop_state
            .state
            .script_session_id
            .clone()
            .unwrap_or_else(|| "default".to_owned());
        let is_subagent_spawn =
            crate::tools::python_llm_bridge::is_python_subagent_spawn_call(function_name);
        let spawn_name = ToolName::new(crate::tools::TOOL_NAME_SPAWN_SUBAGENT);
        let spawn_tool_opt = if is_subagent_spawn {
            loop_state.state.tools.get(&spawn_name).cloned()
        } else {
            None
        };
        let mut effective_spawn_perm = match spawn_tool_opt.as_deref() {
            Some(tool) => tool.permission(),
            None => Permission::ReadLocal,
        };
        if let Some(ref spawn_tool) = spawn_tool_opt {
            let kw_map = crate::tools::python_llm_bridge::kwargs_to_map(kwargs);
            let (effective_tools, requested_caps) =
                match crate::tools::python_llm_bridge::validate_and_expand_subagent_tools(
                    function_name,
                    &kw_map,
                    &loop_state.state,
                ) {
                    Ok(expanded) => expanded,
                    Err(exc) => {
                        loop_state.tool_calls_trace.push(PythonToolCallTrace {
                            tool_name: spawn_name.as_str().to_owned(),
                            ok: false,
                            permission: effective_spawn_perm.to_string(),
                        });
                        return Ok(Some(monty_types::ExtFunctionResult::Error(exc)));
                    }
                };
            let mut spawn_args = crate::tools::python_llm_bridge::build_python_agent_call_args_json(
                function_name,
                args,
                kwargs,
                &run_id,
            );
            if let serde_json::Value::Object(ref mut map) = spawn_args {
                map.insert(
                    "allowed_tools".to_owned(),
                    serde_json::Value::Array(
                        effective_tools
                            .into_iter()
                            .map(serde_json::Value::String)
                            .collect(),
                    ),
                );
                map.insert(
                    "requested_capabilities".to_owned(),
                    serde_json::Value::Array(
                        requested_caps
                            .iter()
                            .map(|cap| serde_json::Value::String(cap.as_str().to_owned()))
                            .collect(),
                    ),
                );
            }
            effective_spawn_perm = Self::select_strictest_subagent_permission(
                &spawn_name,
                spawn_tool.permission(),
                &requested_caps,
                &spawn_args,
                loop_state,
            );
            if let Some(denied_exc) = self
                .check_and_authorize_tool_call(
                    &spawn_name,
                    effective_spawn_perm,
                    &spawn_args,
                    loop_state,
                )
                .await?
            {
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: spawn_name.as_str().to_owned(),
                    ok: false,
                    permission: effective_spawn_perm.to_string(),
                });
                return Ok(Some(monty_types::ExtFunctionResult::Error(denied_exc)));
            }
        }
        let res = crate::tools::python_llm_bridge::execute_python_llm_or_agent_call(
            function_name,
            args,
            kwargs,
            &loop_state.state,
            &run_id,
        )
        .await?;
        if let monty_types::ExtFunctionResult::Return(ref ret_obj) = res
            && let Some(ref spawn_tool) = spawn_tool_opt
        {
            let ret_json = monty_to_json(ret_obj);
            let replayed_taint = spawn_tool.replayed_provenance(&ret_json).is_some_and(|p| {
                matches!(
                    p,
                    crate::provenance::Provenance::Network { .. }
                        | crate::provenance::Provenance::UntrustedMcp { .. }
                )
            });
            if replayed_taint {
                loop_state.network_tainted = true;
                self.mark_current_call_network_tainted();
                crate::tools::fs::ledger::mark_scoped_file_actor_network_tainted();
            }
        }
        if is_subagent_spawn {
            loop_state.tool_calls_trace.push(PythonToolCallTrace {
                tool_name: spawn_name.as_str().to_owned(),
                ok: !matches!(res, monty_types::ExtFunctionResult::Error(_)),
                permission: effective_spawn_perm.to_string(),
            });
        }
        Ok(Some(res))
    }

    async fn handle_virtual_requests_ext_call(
        &self,
        function_name: &str,
        args: &[monty_types::MontyObject],
        kwargs: &[(monty_types::MontyObject, monty_types::MontyObject)],
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<Option<monty_types::ExtFunctionResult>, ToolError> {
        if !loop_state.state.enable_requests {
            return Err(ToolError::PermissionDenied {
                name: ToolName::new(crate::tools::TOOL_NAME_HTTP_REQUEST),
                permission: Permission::Network,
                reason: "Python virtual 'requests' library is disabled by [tools].python_enable_requests = false".to_owned(),
            });
        }
        let http_tool_name = ToolName::new(crate::tools::TOOL_NAME_HTTP_REQUEST);
        let explicit_network_denied = loop_state.active_policy.deny.contains(&Permission::Network)
            || loop_state.active_policy.overrides.get(&http_tool_name) == Some(&Decision::Deny);
        let is_plan_read_only = loop_state.active_policy.execution_mode
            == flm_config::SessionExecutionMode::PlanReadOnly;
        let is_mutating_method =
            crate::tools::python_requests::is_mutating_virtual_requests_call_with_kwargs(
                function_name,
                args,
                kwargs,
            );
        let is_exempt_loopback =
            crate::tools::python_requests::is_virtual_requests_call_exempt_loopback(
                function_name,
                args,
                kwargs,
                loop_state.state.allowed_loopback_base_url.as_deref(),
            );
        if explicit_network_denied
            || (is_plan_read_only && (!is_exempt_loopback || is_mutating_method))
        {
            loop_state.tool_calls_trace.push(PythonToolCallTrace {
                tool_name: "requests".to_owned(),
                ok: false,
                permission: "Network".to_owned(),
            });
            return Ok(Some(monty_types::ExtFunctionResult::Error(
                MontyException::new(
                    ExcType::PermissionError,
                    Some("network requests are denied by active security/plan policy".to_owned()),
                ),
            )));
        }
        if !is_exempt_loopback {
            let net_denied = loop_state.state.initial_network_tainted
                && loop_state.active_policy.execution_mode
                    != flm_config::SessionExecutionMode::Yolo;
            if net_denied {
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: "requests".to_owned(),
                    ok: false,
                    permission: "Network".to_owned(),
                });
                return Ok(Some(monty_types::ExtFunctionResult::Error(
                    MontyException::new(
                        ExcType::PermissionError,
                        Some(
                            "network requests are denied by active security/taint policy"
                                .to_owned(),
                        ),
                    ),
                )));
            }
            let auth_args_json =
                crate::tools::python_requests::build_virtual_requests_auth_args_json(
                    function_name,
                    args,
                    kwargs,
                );
            if let Some(denied_exc) = self
                .check_and_authorize_tool_call(
                    &http_tool_name,
                    Permission::Network,
                    &auth_args_json,
                    loop_state,
                )
                .await?
            {
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: "requests".to_owned(),
                    ok: false,
                    permission: "Network".to_owned(),
                });
                return Ok(Some(monty_types::ExtFunctionResult::Error(denied_exc)));
            }
        }
        let req_res = crate::tools::python_requests::execute_virtual_requests_call(
            function_name,
            args,
            kwargs,
            (&loop_state.state.tools, &loop_state.state.http_tools),
            self.async_runtime.as_ref(),
            loop_state.state.max_duration,
            (
                loop_state.state.enable_requests,
                Some((
                    loop_state.state.allowed_loopback_base_url.as_deref(),
                    loop_state.state.ephemeral_api_key.as_deref(),
                )),
            ),
        )
        .await;
        match req_res {
            Ok((_cleaned_args, monty_resp, json_cb)) => {
                if let Some((json_fn, json_obj)) = json_cb {
                    loop_state.response_json_cache.insert(json_fn, json_obj);
                }
                if !is_exempt_loopback {
                    loop_state.network_tainted = true;
                    self.mark_current_call_network_tainted();
                    crate::tools::fs::ledger::mark_scoped_file_actor_network_tainted();
                }
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: "requests".to_owned(),
                    ok: true,
                    permission: "Network".to_owned(),
                });
                Ok(Some(monty_types::ExtFunctionResult::Return(monty_resp)))
            }
            Err(err) => {
                loop_state.tool_calls_trace.push(PythonToolCallTrace {
                    tool_name: "requests".to_owned(),
                    ok: false,
                    permission: "Network".to_owned(),
                });
                Ok(Some(monty_types::ExtFunctionResult::Error(
                    MontyException::new(ExcType::PermissionError, Some(err.to_string())),
                )))
            }
        }
    }

    pub(super) async fn handle_function_call_suspension(
        &self,
        call: monty::FunctionCall,
        active_parent_task: Option<&(
            crate::durable::AsyncTaskId,
            Option<crate::CancellationToken>,
        )>,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<RunProgress, ToolError> {
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        loop_state.suspensions = loop_state.suspensions.saturating_add(1);
        if loop_state.suspensions > loop_state.state.max_suspensions {
            return Err(ToolError::ExecutionFailed {
                name: loop_state.tool_name.clone(),
                message: format!(
                    "Python script exceeded maximum external tool call limit ({}); \
                     long `while True: time.sleep(...)` keep-alive loops are unnecessary because \
                     servers started with http.server keep running after the script returns",
                    loop_state.state.max_suspensions
                ),
            });
        }

        let call_fn_name = call.function_name.clone();
        let (call_args, call_kwargs) =
            crate::tools::python_bridge::unpack_monty_call_args(&call.args);
        if let Some(early_res) = self
            .try_handle_special_or_requests_call(
                &call_fn_name,
                &call_args,
                &call_kwargs,
                loop_state,
            )
            .await?
        {
            return self.resume_call(call, early_res, loop_state);
        }

        let (resolved_fn_name, implicit_mobile_mode) = if let Some((target_fn, mode_str)) =
            crate::tools::device_intents::resolve_mobile_python_helper(&call.function_name)
        {
            (target_fn.to_owned(), Some(mode_str))
        } else if let Some(agent_fn) =
            crate::tools::python_llm_bridge::resolve_python_agent_alias(&call.function_name)
        {
            (agent_fn.to_owned(), None)
        } else {
            let mut resolved = call.function_name.clone();
            for (alias_expr, canonical_tool) in
                crate::tools::python_bridge::PYTHON_TOOL_NAMESPACE_ALIASES
            {
                if let Some(short_alias) = alias_expr.strip_prefix("tools.")
                    && call.function_name == short_alias
                {
                    (*canonical_tool).clone_into(&mut resolved);
                    break;
                }
            }
            (resolved, None)
        };
        let target_name = ToolName::new(resolved_fn_name);
        if call.function_name == "__import__" {
            return self.resume_call(
                call,
                Self::build_dynamic_import_exception(&call_args),
                loop_state,
            );
        }
        let Some(target_tool) = loop_state.state.tools.get(&target_name).cloned() else {
            let exc = Self::build_unknown_python_tool_exception(&call.function_name);
            return self.resume_call(call, exc, loop_state);
        };

        let mut call_args_json = build_tool_args_json(target_tool.spec(), &call_args, &call_kwargs);
        if let Some(mode_str) = implicit_mobile_mode
            && let serde_json::Value::Object(ref mut map) = call_args_json
        {
            map.entry("mode".to_owned())
                .or_insert_with(|| serde_json::Value::String(mode_str.to_owned()));
        }
        if let Some((_, Some(cancel_tok))) = active_parent_task
            && cancel_tok.is_cancelled()
        {
            self.execution_control.stop();
            return Err(ToolError::ExecutionFailed {
                name: loop_state.tool_name.clone(),
                message: "Python script cancelled via manage_tasks".to_owned(),
            });
        }
        if target_name.as_str() == crate::tools::TOOL_NAME_SPAWN_SUBAGENT
            && let serde_json::Value::Object(ref mut map) = call_args_json
        {
            if let Some((parent_tid, _)) = active_parent_task {
                map.entry("parent_task_id".to_owned())
                    .or_insert_with(|| serde_json::Value::String(parent_tid.as_str().to_owned()));
            }
            if let Some(ref budget_cls) = self.ram_budget_class {
                map.entry("ram_budget_class".to_owned())
                    .or_insert_with(|| serde_json::Value::String(budget_cls.clone()));
            }
        }
        let perm = target_tool.permission();

        if let Some(denied_exc) = self
            .check_and_authorize_tool_call(&target_name, perm, &call_args_json, loop_state)
            .await?
        {
            return self.resume_call(call, denied_exc, loop_state);
        }

        let active_tool_name = target_name.as_str().to_owned();
        if let Some(ref sink) = self.log_stream_sink {
            sink.runtime
                .set_active_nested_tool(sink.task_id, Some(active_tool_name.clone()));
        } else if let (Some((parent_tid, _)), Some((rt, _))) =
            (active_parent_task, &self.async_runtime)
        {
            rt.set_active_nested_tool(*parent_tid, Some(active_tool_name.clone()));
        }

        let exec_res = crate::tool_outcome::with_authorized_registry_dispatch(
            crate::tools::python_bridge::execute_bridged_python_tool_call(
                &target_tool,
                &call_args_json,
                self.async_runtime.as_ref(),
                loop_state.state.max_duration,
            ),
        )
        .await;

        if let Some(ref sink) = self.log_stream_sink {
            sink.runtime.set_active_nested_tool(sink.task_id, None);
        } else if let (Some((parent_tid, _)), Some((rt, _))) =
            (active_parent_task, &self.async_runtime)
        {
            rt.set_active_nested_tool(*parent_tid, None);
        }
        self.execution_control
            .wait_if_paused_or_stopped(&loop_state.tool_name, loop_state.stdout_buf.len())
            .await?;

        if let Err(ToolError::InvalidArgs { ref reason, .. }) = exec_res {
            let exc = MontyException::new(ExcType::ValueError, Some(reason.clone()));
            return self.resume_call(call, exc, loop_state);
        }

        let is_exec_ok = match &exec_res {
            Ok(_) => true,
            Err(err) => {
                tracing::debug!(error = %err, tool = %target_name, "Bridged Python tool call failed");
                false
            }
        };

        let replayed_taint = match &exec_res {
            Ok((_, val)) => target_tool.replayed_provenance(val).is_some_and(|p| {
                matches!(
                    p,
                    crate::provenance::Provenance::Network { .. }
                        | crate::provenance::Provenance::UntrustedMcp { .. }
                )
            }),
            Err(exec_err) => {
                tracing::debug!(error = %exec_err, "Python availability probe returned error");
                false
            }
        };
        let is_untrusted_sub_prov = target_tool.tool_provenance().is_untrusted_source()
            || target_name
                .as_str()
                .contains(crate::hardening::MCP_TOOL_NAMESPACE_SEP);
        if ((perm == Permission::Network || is_untrusted_sub_prov) && is_exec_ok) || replayed_taint
        {
            loop_state.network_tainted = true;
            self.mark_current_call_network_tainted();
            crate::tools::fs::ledger::mark_scoped_file_actor_network_tainted();
        }

        loop_state.tool_calls_trace.push(PythonToolCallTrace {
            tool_name: target_name.as_str().to_owned(),
            ok: is_exec_ok,
            permission: perm.to_string(),
        });

        match exec_res {
            Ok((_cleaned_args, json_val)) => {
                self.resume_call(call, json_to_monty(&json_val), loop_state)
            }
            Err(ToolError::TooLarge { detail, .. }) => Err(ToolError::TooLarge {
                name: loop_state.tool_name.clone(),
                detail,
            }),
            Err(err) => {
                if self.execution_control.state() == ExecutionState::Stopped {
                    return Err(ToolError::ExecutionFailed {
                        name: loop_state.tool_name.clone(),
                        message: "execution cancelled by user".to_owned(),
                    });
                }
                let exc = MontyException::new(
                    ExcType::RuntimeError,
                    Some(format!("tool '{}' failed: {err}", target_name.as_str())),
                );
                self.resume_call(call, exc, loop_state)
            }
        }
    }
}
