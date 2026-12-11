//! Script execution loop (`run_script_with_task`) and [`Tool`] trait implementation for [`PythonTool`].

use std::{collections::HashMap, time::Duration};

use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, MontyException, MontyObject, PrintWriter, ResourceLimits, ResourceTracker,
};

use super::{
    ExecutionState, PYTHON_RESULT_MAX_BYTES, PYTHON_STDOUT_MAX_BYTES, Permission,
    PythonExecutionLoopState, PythonTool, PythonToolArgs, PythonToolCallTrace, PythonToolResult,
    TOOL_NAME_PYTHON, TOOL_RESULT_MAX_BYTES, Tool, ToolError, ToolFuture, ToolName, ToolSpec,
    VirtualFileTable, bound_python_result_json, bound_python_stdout, json_to_monty, monty_to_json,
    rewrite_tools_namespace_calls,
};
use crate::{
    policy::Decision,
    tools::python_stdlib::{
        MAX_LOCAL_PYTHON_MODULE_BYTES, expand_local_workspace_imports,
        workspace_module_candidate_paths,
    },
};

#[derive(serde::Serialize)]
struct LocalImportPolicyArgs<'a> {
    path: &'a str,
}

fn load_authorized_local_python_module(
    state: &super::PythonToolBridgeState,
    tool_name: &ToolName,
    mod_name: &str,
    import_traces: &mut Vec<PythonToolCallTrace>,
    imported_tainted: &mut bool,
) -> Option<String> {
    if !state.enable_vfs {
        return None;
    }
    let candidates = workspace_module_candidate_paths(mod_name)?;
    let sandbox = match crate::tools::python_bridge::resolve_python_sandbox(
        state.workspace_context.as_ref(),
        &state.tools,
        tool_name,
    ) {
        Ok(sb) => sb,
        Err(err) => {
            tracing::debug!(error = %err, "no python sandbox resolved for local module import");
            return None;
        }
    };
    let read_tool_name = ToolName::new(crate::names::TOOL_NAME_FILE_READ);
    for cand in &candidates {
        let policy_args = match serde_json::to_value(LocalImportPolicyArgs { path: cand }) {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(error = %err, path = %cand, "failed serializing LocalImportPolicyArgs");
                continue;
            }
        };
        let decision = state.policy.decide_resources_for_args_with_taint(
            &read_tool_name,
            Permission::ReadLocal,
            &policy_args,
            state.policy.active_workspace.as_deref(),
            state.conversation_id.as_ref(),
            state.initial_network_tainted || *imported_tainted,
        );
        if decision != Decision::Approve {
            continue;
        }
        let resolved = match sandbox.resolve_path(tool_name, cand) {
            Ok(p) => p,
            Err(err) => {
                tracing::debug!(error = %err, path = %cand, "local module candidate path did not resolve");
                continue;
            }
        };
        let meta = match std::fs::symlink_metadata(&resolved) {
            Ok(m) => m,
            Err(err) => {
                tracing::trace!(error = %err, path = %resolved.display(), "local module candidate does not exist");
                continue;
            }
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            continue;
        }
        if meta.len() > MAX_LOCAL_PYTHON_MODULE_BYTES as u64 {
            continue;
        }
        let bytes = match std::fs::read(&resolved) {
            Ok(b) => b,
            Err(err) => {
                tracing::debug!(error = %err, path = %resolved.display(), "failed reading local module file");
                continue;
            }
        };
        let src = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, path = %resolved.display(), "local module file is not valid UTF-8");
                continue;
            }
        };
        let total_lines = src.lines().count().max(1);
        let _event = sandbox.ledger().record_read(
            cand,
            src.as_bytes(),
            1,
            total_lines,
            total_lines,
            sandbox.effective_actor("import"),
        );
        if sandbox.ledger().is_path_network_tainted(cand) {
            *imported_tainted = true;
            crate::tools::fs::ledger::mark_scoped_file_actor_network_tainted();
        }
        import_traces.push(PythonToolCallTrace {
            tool_name: format!("vfs.import({cand})"),
            ok: true,
            permission: Permission::ReadLocal.to_string(),
        });
        return Some(src);
    }
    None
}

impl PythonTool {
    const fn resolve_max_memory_bytes(ctrl_mem: usize, policy_mem: usize) -> usize {
        const DEFAULT_PYTHON_MAX_MEM_BYTES: usize = 64 * 1024 * 1024;
        match (ctrl_mem > 0, policy_mem > 0) {
            (true, true) => {
                if ctrl_mem < policy_mem {
                    ctrl_mem
                } else {
                    policy_mem
                }
            }
            (true, false) => ctrl_mem,
            (false, true) => policy_mem,
            (false, false) => DEFAULT_PYTHON_MAX_MEM_BYTES,
        }
    }

    fn snapshot_bridge_state(
        &self,
        tool_name: &ToolName,
    ) -> Result<super::PythonToolBridgeState, ToolError> {
        self.bridge_state
            .read()
            .map(|guard| guard.clone())
            .map_err(|err| ToolError::Internal {
                name: tool_name.clone(),
                message: format!("failed to acquire PythonToolBridgeState read lock: {err}"),
            })
    }

    pub(super) async fn run_script_inner(
        &self,
        args: PythonToolArgs,
        active_parent_task: Option<&(
            crate::durable::AsyncTaskId,
            Option<crate::CancellationToken>,
        )>,
        exit_mirror: &mut super::PythonScriptExitMirror,
    ) -> Result<PythonToolResult, ToolError> {
        let tool_name = self.name().clone();
        let state = self.snapshot_bridge_state(&tool_name)?;

        let target_family = state
            .target_family
            .unwrap_or_else(|| crate::host_capabilities::HostCapabilities::current().target_family);
        if let Some(ignored_res) =
            check_ios_policy_ignored(target_family, &args.code, state.initial_network_tainted)
        {
            return Ok(ignored_res);
        }

        let max_memory_bytes = Self::resolve_max_memory_bytes(
            self.execution_control.max_memory_bytes(),
            state.policy.max_tool_memory_bytes,
        );
        self.execution_control
            .reset_for_new_execution(max_memory_bytes);

        let session_id = args
            .session
            .as_deref()
            .unwrap_or(super::session_store::DEFAULT_PYTHON_SESSION_ID);
        let mut state = state;
        if let Some(ctx_run_id) = crate::tool_outcome::current_tool_ctx().and_then(|c| c.run_id) {
            let trimmed = ctx_run_id.trim();
            if !trimmed.is_empty() && trimmed != "app_root" {
                state.conversation_id = Some(crate::ConversationId::new(trimmed));
            }
        }
        let conv_id = state.conversation_id.as_ref();

        let parent_actor =
            crate::tools::fs::ledger::current_scoped_file_actor().unwrap_or_else(|| {
                crate::tools::fs::ledger::FileAccessActor::main_agent(tool_name.as_str())
            });
        let script_actor = crate::tools::fs::ledger::FileAccessActor::python_script(
            &parent_actor,
            "python",
            &args.code,
            state.initial_network_tainted,
        );
        let _actor_guard = crate::tools::fs::ledger::enter_scoped_file_actor(script_actor.clone());

        let mut import_traces = Vec::new();
        let mut imported_tainted = false;
        let expanded_user_code = expand_local_workspace_imports(&args.code, |mod_name| {
            load_authorized_local_python_module(
                &state,
                &tool_name,
                mod_name,
                &mut import_traces,
                &mut imported_tainted,
            )
        });
        if state.initial_network_tainted || imported_tainted {
            exit_mirror
                .network_tainted
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self.mark_current_call_network_tainted();
        }
        exit_mirror.tool_calls.clone_from(&import_traces);

        let (input_names, input_values, instrumented_code, stored_globals) =
            self.prepare_session_inputs_and_code(&args, &expanded_user_code, &state, session_id);

        let mut runner = Self::run_monty_step(|| {
            MontyRun::new(
                instrumented_code,
                "agent_script.py",
                input_names,
                CompileOptions::default(),
            )
        })
        .map_err(|exc| self.map_monty_exception(&tool_name, &exc, max_memory_bytes))?;
        let initial_virtual_cwd = crate::tools::python_vfs::monty_initial_virtual_cwd(
            state.workspace_context.as_ref(),
            &state.tools,
        );
        runner.set_cwd(&initial_virtual_cwd);

        let limits = ResourceLimits::default()
            .max_memory(max_memory_bytes)
            .max_feed_duration(state.max_duration)
            .max_recursion_depth(state.max_recursion_depth)
            .max_suspensions(state.max_suspensions)
            .gc_interval(256);

        let mut loop_state =
            self.init_execution_loop_state(tool_name.clone(), state.clone(), max_memory_bytes);
        loop_state.http_script_context =
            Some(crate::tools::python_stdlib::PythonHttpScriptContext {
                expanded_code: expanded_user_code,
                inputs_json: args
                    .inputs
                    .as_ref()
                    .map(|m| serde_json::Value::from(crate::tools::MemoryValue::Map(m.clone()))),
                session_globals: stored_globals
                    .iter()
                    .filter(|(name, _)| {
                        *name != "tools"
                            && *name != "inputs"
                            && super::session_store::is_valid_python_identifier(name)
                            && !super::session_store::is_reserved_session_name(name)
                    })
                    .map(|(k, v)| (k.clone(), serde_json::Value::from(v.clone())))
                    .collect(),
                initial_cwd: Some(initial_virtual_cwd),
            });
        if imported_tainted {
            loop_state.network_tainted = true;
        }
        loop_state.tool_calls_trace.extend(import_traces);

        let loop_res: Result<PythonToolResult, ToolError> = async {
            let stdout_buf = &mut loop_state.stdout_buf;
            let start_res = Self::run_monty_step(|| {
                runner.start(
                    input_values,
                    ResourceTracker::new(limits),
                    PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
                )
            });
            self.flush_incremental_stdout(
                &loop_state.stdout_buf,
                &mut loop_state.flushed_stdout_offset,
                &mut loop_state.next_watermark_bytes,
            );
            let mut progress = start_res
                .map_err(|exc| self.map_monty_exception(&tool_name, &exc, max_memory_bytes))?;

            let mut pending_snapshot_globals: Option<
                std::collections::BTreeMap<String, crate::tools::MemoryValue>,
            > = None;

            loop {
                self.flush_incremental_stdout(
                    &loop_state.stdout_buf,
                    &mut loop_state.flushed_stdout_offset,
                    &mut loop_state.next_watermark_bytes,
                );
                self.execution_control
                    .wait_if_paused_or_stopped(&loop_state.tool_name, loop_state.stdout_buf.len())
                    .await?;

                match progress {
                    RunProgress::Complete(final_val) => {
                        return self.finalize_execution(
                            &final_val,
                            &mut loop_state,
                            conv_id,
                            session_id,
                            pending_snapshot_globals,
                        );
                    }
                    RunProgress::NameLookup(lookup) => {
                        progress = self.resume_name_lookup_step(lookup, &mut loop_state)?;
                    }
                    RunProgress::FunctionCall(call) => {
                        if call.function_name == super::session_store::PYTHON_SNAPSHOT_FUNCTION_NAME
                        {
                            progress = self.resume_snapshot_call_step(
                                call,
                                &mut pending_snapshot_globals,
                                &mut loop_state,
                            )?;
                        } else {
                            progress = self
                                .handle_function_call_suspension(
                                    call,
                                    active_parent_task,
                                    &mut loop_state,
                                )
                                .await?;
                        }
                    }
                    RunProgress::OsCall(os_call) => {
                        progress = self
                            .handle_os_call_progress(os_call, &mut loop_state)
                            .await?;
                    }
                    RunProgress::ResolveFutures(futures) => {
                        std::hint::black_box(&futures);
                        return Err(ToolError::ExecutionFailed {
                            name: loop_state.tool_name.clone(),
                            message:
                                "unresolved async futures are not supported in synchronous tool mode"
                                    .to_owned(),
                        });
                    }
                }
            }
        }
        .await;

        if loop_state.network_tainted {
            exit_mirror
                .network_tainted
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self.mark_current_call_network_tainted();
        }
        if loop_res.is_err() {
            exit_mirror.tool_calls = std::mem::take(&mut loop_state.tool_calls_trace);
            exit_mirror.cwd = crate::tools::python_vfs::monty_initial_virtual_cwd(
                loop_state.state.workspace_context.as_ref(),
                &loop_state.state.tools,
            );
        }
        loop_res
    }

    fn resume_name_lookup_step(
        &self,
        lookup: monty::NameLookup,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<RunProgress, ToolError> {
        let lookup_res = crate::tools::python_bridge::resolve_monty_name_lookup(
            &lookup.name,
            &loop_state.state.tools,
        );
        let stdout_buf = &mut loop_state.stdout_buf;
        let resume_res = Self::run_monty_step(|| {
            lookup.resume(
                lookup_res,
                PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
            )
        });
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        resume_res.map_err(|exc| {
            self.map_monty_exception(&loop_state.tool_name, &exc, loop_state.max_memory_bytes)
        })
    }

    fn resume_snapshot_call_step(
        &self,
        call: monty::FunctionCall,
        pending_snapshot_globals: &mut Option<
            std::collections::BTreeMap<String, crate::tools::MemoryValue>,
        >,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<RunProgress, ToolError> {
        if let Some(first_arg) = call.args.arg(0)
            && let Some(pairs) = first_arg.pairs()
        {
            *pending_snapshot_globals = Some(extract_snapshot_globals(&pairs));
        }
        let stdout_buf = &mut loop_state.stdout_buf;
        let resume_res = Self::run_monty_step(|| {
            call.resume(
                monty_types::ExtFunctionResult::Return(MontyObject::none()),
                PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
            )
        });
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        resume_res.map_err(|exc| {
            self.map_monty_exception(&loop_state.tool_name, &exc, loop_state.max_memory_bytes)
        })
    }

    async fn handle_os_call_progress(
        &self,
        os_call: monty::OsCall,
        loop_state: &mut PythonExecutionLoopState,
    ) -> Result<RunProgress, ToolError> {
        if !loop_state.state.enable_vfs {
            return Err(ToolError::PermissionDenied {
                name: loop_state.tool_name.clone(),
                permission: Permission::ReadLocal,
                reason:
                    "Python virtual filesystem is disabled by [tools].python_enable_vfs = false"
                        .to_owned(),
            });
        }
        if let monty_types::OsFunctionCall::Stat(stat_path) = &os_call.function_call
            && loop_state
                .virtual_file_table
                .take_matching_chdir_sync(stat_path.as_str())
        {
            let stdout_buf = &mut loop_state.stdout_buf;
            let resume_res = Self::run_monty_step(|| {
                os_call.resume(
                    monty_types::ExtFunctionResult::Return(monty_types::dir_stat(
                        crate::tools::python_vfs::DEFAULT_STAT_DIR_MODE,
                        0.0,
                    )),
                    PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
                )
            });
            self.flush_incremental_stdout(
                &loop_state.stdout_buf,
                &mut loop_state.flushed_stdout_offset,
                &mut loop_state.next_watermark_bytes,
            );
            return resume_res.map_err(|e| {
                self.map_monty_exception(&loop_state.tool_name, &e, loop_state.max_memory_bytes)
            });
        }
        let classification = {
            let mount_root = crate::tools::python_vfs::monty_virtual_mount_root_for_state(
                loop_state.state.workspace_context.as_ref(),
                &loop_state.state.tools,
            );
            let policy_call = crate::tools::python_vfs::translate_os_call_for_policy(
                &os_call.function_call,
                mount_root,
                &loop_state.virtual_file_table,
            );
            let mut classified = crate::tools::python_vfs::classify_python_os_call(
                &policy_call,
                loop_state.network_tainted,
            );
            if classified
                .call_args_json
                .as_object()
                .is_some_and(serde_json::Map::is_empty)
                && let Some(primary_path) = policy_call.fs_primary_path()
            {
                match serde_json::to_value(LocalImportPolicyArgs { path: primary_path }) {
                    Ok(path_json) => {
                        classified.call_args_json = path_json;
                    }
                    Err(ser_err) => {
                        tracing::debug!(
                            error = %ser_err,
                            path = %primary_path,
                            "failed serializing OsFunctionCall policy path"
                        );
                    }
                }
            }
            classified
        };
        if let Some(denied_exc) = self
            .check_and_authorize_tool_call(
                &classification.target_tool,
                classification.permission,
                &classification.call_args_json,
                loop_state,
            )
            .await?
        {
            loop_state.tool_calls_trace.push(PythonToolCallTrace {
                tool_name: classification.trace_name,
                ok: false,
                permission: classification.permission.to_string(),
            });
            let stdout_buf = &mut loop_state.stdout_buf;
            let resume_res = Self::run_monty_step(|| {
                os_call.resume(
                    monty_types::ExtFunctionResult::Error(denied_exc),
                    PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
                )
            });
            self.flush_incremental_stdout(
                &loop_state.stdout_buf,
                &mut loop_state.flushed_stdout_offset,
                &mut loop_state.next_watermark_bytes,
            );
            return resume_res.map_err(|e| {
                self.map_monty_exception(&loop_state.tool_name, &e, loop_state.max_memory_bytes)
            });
        }
        loop_state.tool_calls_trace.push(PythonToolCallTrace {
            tool_name: classification.trace_name,
            ok: true,
            permission: classification.permission.to_string(),
        });
        let sandbox = crate::tools::python_bridge::resolve_python_sandbox(
            loop_state.state.workspace_context.as_ref(),
            &loop_state.state.tools,
            &loop_state.tool_name,
        )?;
        let os_res = crate::tools::python_bridge::handle_python_os_call(
            &sandbox,
            &loop_state.tool_name,
            &os_call.function_call,
            &mut loop_state.virtual_file_table,
        );
        let stdout_buf = &mut loop_state.stdout_buf;
        let resume_res = Self::run_monty_step(|| {
            os_call.resume(
                os_res,
                PrintWriter::CollectString(stdout_buf, Some(TOOL_RESULT_MAX_BYTES)),
            )
        });
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        resume_res.map_err(|e| {
            self.map_monty_exception(&loop_state.tool_name, &e, loop_state.max_memory_bytes)
        })
    }

    pub(super) fn map_monty_exception(
        &self,
        tool_name: &ToolName,
        exc: &MontyException,
        max_memory_bytes: usize,
    ) -> ToolError {
        let base = crate::tools::python_bridge::map_monty_exception(
            &self.execution_control,
            tool_name,
            exc,
            max_memory_bytes,
        );
        let current_cwd = match self.bridge_state.read() {
            Ok(guard) => crate::tools::python_vfs::monty_initial_virtual_cwd(
                guard.workspace_context.as_ref(),
                &guard.tools,
            ),
            Err(poisoned) => {
                let guard = poisoned.into_inner();
                crate::tools::python_vfs::monty_initial_virtual_cwd(
                    guard.workspace_context.as_ref(),
                    &guard.tools,
                )
            }
        };
        match base {
            ToolError::ExecutionFailed { name, message }
                if current_cwd != "/workspace" && !message.contains("active cwd") =>
            {
                ToolError::ExecutionFailed {
                    name,
                    message: format!("{message} (active cwd: '{current_cwd}')"),
                }
            }
            other => other,
        }
    }

    fn prepare_session_inputs_and_code(
        &self,
        args: &PythonToolArgs,
        expanded_user_code: &str,
        state: &super::PythonToolBridgeState,
        session_id: &str,
    ) -> (
        Vec<String>,
        Vec<MontyObject>,
        String,
        std::collections::BTreeMap<String, crate::tools::MemoryValue>,
    ) {
        let mut sorted_tool_names: Vec<String> =
            state.tools.keys().map(|k| k.as_str().to_owned()).collect();
        sorted_tool_names.sort();

        let tools_namespace = crate::tools::python_bridge::build_tools_namespace_dict(&state.tools);
        let inputs_obj = match &args.inputs {
            Some(map) => json_to_monty(&serde_json::Value::from(crate::tools::MemoryValue::Map(
                map.clone(),
            ))),
            None => MontyObject::dict(Vec::new()),
        };

        let conv_id = state.conversation_id.as_ref();
        if args.reset_session == Some(true) {
            self.session_store.clear_session(conv_id, session_id);
        }

        let mut stored_globals = std::collections::BTreeMap::new();
        if let Some(existing) = self.session_store.get_session_globals(conv_id, session_id) {
            stored_globals.extend(existing);
        }

        let mut candidates_set = std::collections::BTreeSet::new();
        for key in stored_globals.keys() {
            candidates_set.insert(key.clone());
        }
        for assigned in super::session_store::extract_assigned_identifiers(&args.code) {
            candidates_set.insert(assigned);
        }
        let candidates: Vec<String> = candidates_set.into_iter().collect();

        let mut input_names = vec!["tools".to_owned(), "inputs".to_owned()];
        let mut input_values = vec![tools_namespace, inputs_obj];

        for (name, val) in &stored_globals {
            if name != "tools"
                && name != "inputs"
                && super::session_store::is_valid_python_identifier(name)
                && !super::session_store::is_reserved_session_name(name)
            {
                let json_val = serde_json::Value::from(val.clone());
                let monty_obj = json_to_monty(&json_val);
                input_names.push(name.clone());
                input_values.push(monty_obj);
            }
        }

        let rewritten_code = rewrite_tools_namespace_calls(expanded_user_code, &sorted_tool_names);
        let instrumented_code =
            super::session_store::instrument_code_for_session(&rewritten_code, &candidates);

        (input_names, input_values, instrumented_code, stored_globals)
    }

    fn init_execution_loop_state(
        &self,
        tool_name: ToolName,
        state: super::PythonToolBridgeState,
        max_memory_bytes: usize,
    ) -> PythonExecutionLoopState {
        PythonExecutionLoopState {
            tool_name,
            network_tainted: state.initial_network_tainted,
            active_policy: state.policy.clone(),
            max_memory_bytes,
            suspensions: 0,
            tool_calls_trace: Vec::new(),
            virtual_file_table: VirtualFileTable::default(),
            response_json_cache: HashMap::new(),
            stdout_buf: String::new(),
            flushed_stdout_offset: 0,
            next_watermark_bytes: self
                .log_stream_sink
                .as_ref()
                .and_then(|s| s.notify_on_log_bytes.map(|wm| wm.0)),
            http_script_context: None,
            state,
        }
    }

    fn finalize_execution(
        &self,
        final_val: &MontyObject,
        loop_state: &mut PythonExecutionLoopState,
        conv_id: Option<&crate::types::ConversationId>,
        session_id: &str,
        pending_snapshot_globals: Option<
            std::collections::BTreeMap<String, crate::tools::MemoryValue>,
        >,
    ) -> Result<PythonToolResult, ToolError> {
        match crate::tools::python_bridge::resolve_python_sandbox(
            loop_state.state.workspace_context.as_ref(),
            &loop_state.state.tools,
            &loop_state.tool_name,
        ) {
            Ok(sandbox) => {
                loop_state
                    .virtual_file_table
                    .flush_all(&sandbox, &loop_state.tool_name)?;
            }
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "no python sandbox resolved on RunProgress::Complete; skipping VFS flush"
                );
            }
        }
        self.flush_incremental_stdout(
            &loop_state.stdout_buf,
            &mut loop_state.flushed_stdout_offset,
            &mut loop_state.next_watermark_bytes,
        );
        if let Some(globals) = pending_snapshot_globals {
            self.session_store
                .save_session_globals(conv_id, session_id, globals);
        }
        let result_json =
            bound_python_result_json(monty_to_json(final_val), PYTHON_RESULT_MAX_BYTES);
        let bounded_stdout = bound_python_stdout(
            std::mem::take(&mut loop_state.stdout_buf),
            PYTHON_STDOUT_MAX_BYTES,
        );
        let tool_calls = std::mem::take(&mut loop_state.tool_calls_trace);
        let tool_calls_count = tool_calls.len();
        let final_virtual_cwd = crate::tools::python_vfs::monty_initial_virtual_cwd(
            loop_state.state.workspace_context.as_ref(),
            &loop_state.state.tools,
        );
        let peak_memory_bytes = self.execution_control.peak_used_bytes();
        Ok(PythonToolResult {
            result: crate::tools::MemoryValue::from(result_json),
            stdout: bounded_stdout,
            tool_calls_count,
            tool_calls,
            network_tainted: loop_state.network_tainted,
            peak_memory_bytes,
            cwd: final_virtual_cwd,
        })
    }
}

fn extract_snapshot_globals(
    pairs: &[(monty_types::ObjectRef<'_>, monty_types::ObjectRef<'_>)],
) -> std::collections::BTreeMap<String, crate::tools::MemoryValue> {
    let mut map = std::collections::BTreeMap::new();
    for (k, v) in pairs {
        let key_str = k.as_str().map_or_else(|| k.to_string(), str::to_owned);
        if !super::session_store::is_reserved_session_name(&key_str)
            && super::session_store::is_serializable_monty_ref(*v)
        {
            let json_val = crate::tools::python_bridge::monty_ref_to_json(*v);
            map.insert(key_str, crate::tools::MemoryValue::from(json_val));
        }
    }
    map
}

fn check_ios_policy_ignored(
    target_family: crate::host_capabilities::TargetFamily,
    code: &str,
    initial_network_tainted: bool,
) -> Option<PythonToolResult> {
    if crate::ios_appstore_policy::check_python_code_or_ignore(
        target_family,
        code,
        initial_network_tainted,
        crate::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
    )
    .is_ignored()
    {
        Some(PythonToolResult {
            stdout: String::new(),
            result: serde_json::Value::Null.into(),
            tool_calls_count: 0,
            tool_calls: Vec::new(),
            network_tainted: initial_network_tainted,
            peak_memory_bytes: 0,
            cwd: String::new(),
        })
    } else {
        None
    }
}

impl Tool for PythonTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn execution_affinity(&self) -> crate::tool::ExecutionAffinity {
        crate::tool::ExecutionAffinity::Backgroundable
    }

    fn timeout(&self) -> Duration {
        match self.bridge_state.read() {
            Ok(s) => s.max_duration.saturating_add(Duration::from_secs(5)),
            Err(poisoned) => {
                tracing::warn!("python bridge_state RwLock poisoned in timeout: {poisoned}");
                Duration::from_secs(15)
            }
        }
    }

    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        output
            .get("network_tainted")
            .and_then(serde_json::Value::as_bool)
            .and_then(|tainted| {
                tainted.then(|| crate::provenance::Provenance::Network {
                    url: super::PYTHON_NETWORK_TAINT_PROVENANCE_URL.to_owned(),
                })
            })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        futures::executor::block_on(self.execute(args))
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed: PythonToolArgs =
                serde_json::from_value(args.clone()).map_err(|e| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid python tool arguments: {e}"),
                })?;
            #[cfg(not(target_arch = "wasm32"))]
            let res = match tokio::runtime::Handle::try_current() {
                Ok(handle)
                    if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
                {
                    tokio::task::block_in_place(|| {
                        futures::executor::block_on(self.run_script(parsed))
                    })?
                }
                Ok(handle) => {
                    let tool_clone = self.clone();
                    let cur_ctx = crate::tool_outcome::current_tool_ctx();
                    let cur_actor = crate::tools::fs::ledger::current_scoped_file_actor();
                    let joined = tokio::task::spawn_blocking(move || {
                        let _rt_guard = handle.enter();
                        let _actor_guard =
                            cur_actor.map(crate::tools::fs::ledger::enter_scoped_file_actor);
                        match cur_ctx {
                            Some(ctx) => {
                                let tool_for_ctx = tool_clone.clone();
                                let val = futures::executor::block_on(
                                    crate::tool_outcome::with_tool_ctx(ctx, async move {
                                        let out = tool_for_ctx.run_script(parsed).await?;
                                        serde_json::to_value(out).map_err(|e| ToolError::Internal {
                                            name: tool_for_ctx.name().clone(),
                                            message: format!(
                                                "failed to serialize PythonToolResult: {e}"
                                            ),
                                        })
                                    }),
                                )?;
                                serde_json::from_value::<PythonToolResult>(val).map_err(|e| {
                                    ToolError::Internal {
                                        name: tool_clone.name().clone(),
                                        message: format!(
                                            "failed to deserialize PythonToolResult: {e}"
                                        ),
                                    }
                                })
                            }
                            None => futures::executor::block_on(tool_clone.run_script(parsed)),
                        }
                    })
                    .await
                    .map_err(|join_err| ToolError::Internal {
                        name: self.name().clone(),
                        message: format!("python spawn_blocking worker panicked: {join_err}"),
                    })?;
                    joined?
                }
                Err(_no_rt) => self.run_script(parsed).await?,
            };
            #[cfg(target_arch = "wasm32")]
            let res = self.run_script(parsed).await?;
            if self.execution_control.state() == ExecutionState::Stopped {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: "execution cancelled by user".to_owned(),
                });
            }
            serde_json::to_value(res).map_err(|e| ToolError::Internal {
                name: self.name().clone(),
                message: format!("failed to serialize PythonToolResult: {e}"),
            })
        })
    }
}

crate::impl_rust_tool_for!(
    PythonTool,
    TOOL_NAME_PYTHON,
    PythonToolArgs,
    crate::prompts::render_tool_python_description(
        &[],
        usize::try_from(flm_config::DEFAULT_MAX_TOOL_MEMORY_MB).unwrap_or(64),
        flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS
    )
);
