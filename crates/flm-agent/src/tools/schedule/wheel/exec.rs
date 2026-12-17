#![forbid(unsafe_code)]
//! Scheduled Python and workspace script execution helpers for [`TimerWheelService`].

use std::{
    path::{Component, Path},
    sync::atomic::Ordering,
};

use super::{
    BYTES_PER_MIB, SCHEDULED_PYTHON_TOOL_NAME, ScheduledPythonExecArgs, ScheduledPythonExecInputs,
    ScheduledPythonTaskArgs, TimerWheelService, lock_unpoisoned,
};
#[cfg(target_arch = "wasm32")]
use crate::tools::schedule::types::MonotonicInstant;
#[cfg(not(target_arch = "wasm32"))]
use crate::types::ToolName;
use crate::{
    durable::{AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState, TimerId},
    inbox::{AgentInboxMessage, AsyncToolRuntime},
    tool::{Tool, ToolError},
    tools::{PythonTool, python::PythonLogStreamSink, schedule::types::ScheduledPayload},
};

const RUNNER_SYSTEM_SHELL: &str = "system_shell";

struct ScheduledPythonCompletion<'a> {
    owner_run_id: &'a str,
    task_id: AsyncTaskId,
    runtime_opt: Option<&'a AsyncToolRuntime>,
    output_text: String,
    is_error: bool,
    duration_ms: u64,
    completed_wall_ms: u64,
}

impl TimerWheelService {
    fn validate_scheduled_script_path(rel_path: &str) -> Result<&Path, String> {
        let trimmed = rel_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(format!(
                "invalid scheduled workspace script path '{rel_path}': path cannot be empty"
            ));
        }
        let path = Path::new(trimmed);
        if path.is_absolute()
            || path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(format!(
                "refusing scheduled workspace script '{rel_path}': path traversal ('..') and absolute paths are prohibited"
            ));
        }
        if !path.components().any(|c| matches!(c, Component::Normal(_))) {
            return Err(format!(
                "invalid scheduled workspace script path '{rel_path}': must name a relative script file"
            ));
        }
        if crate::tools::fs::is_secret_file_path(path) {
            return Err(crate::tools::fs::ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED.to_owned());
        }
        Ok(path)
    }

    fn resolve_scheduled_python_source(
        &self,
        payload: &ScheduledPayload,
    ) -> Option<(Result<String, String>, Option<String>)> {
        match payload {
            ScheduledPayload::PythonScript { code, description } => {
                Some((Ok(code.clone()), description.clone()))
            }
            ScheduledPayload::WorkspaceScript { request } => {
                let code = if let Some(ref inline) = request.inline_code {
                    Ok(inline.clone())
                } else if request.runner == RUNNER_SYSTEM_SHELL {
                    Err(format!(
                        "scheduled shell script '{}' requires ChatApp ScriptRunner rather than embedded Monty Python",
                        request.rel_path
                    ))
                } else {
                    let ws_root = lock_unpoisoned(&self.workspace_root).clone();
                    Self::validate_scheduled_script_path(&request.rel_path).and_then(
                        |validated_path| {
                            let resolved = match ws_root {
                                Some(ref base) if base.is_dir() => {
                                    crate::tools::FsSandbox::new(base)
                                        .map_err(|e| format!("workspace sandbox error: {e}"))
                                        .and_then(|sb| {
                                            sb.resolve_sandboxed(&request.rel_path)
                                                .map_err(|v| v.to_string())
                                        })?
                                }
                                Some(base) => base.join(validated_path),
                                None => validated_path.to_path_buf(),
                            };
                            std::fs::read_to_string(resolved).map_err(|e| {
                                format!(
                                    "failed to read workspace script '{}': {e}",
                                    request.rel_path
                                )
                            })
                        },
                    )
                };
                Some((code, Some(request.rel_path.clone())))
            }
            ScheduledPayload::AgentWakeupPrompt { .. } => None,
        }
    }

    fn prepare_scheduled_python_task(
        &self,
        owner_run_id: &str,
        args_json: String,
        ram_budget_class: Option<&str>,
        now_wall_ms: u64,
    ) -> (AsyncTaskId, Option<AsyncToolRuntime>, PythonTool) {
        let runtime_opt = lock_unpoisoned(&self.runtime).clone();
        let task_id = if let Some(ref rt) = runtime_opt {
            let (tid, cancel_token) = rt.register_background_task_record(
                owner_run_id,
                SCHEDULED_PYTHON_TOOL_NAME,
                args_json,
                now_wall_ms,
            );
            tracing::trace!(
                task_id = %tid,
                cancelled = cancel_token.is_cancelled(),
                "registered scheduled background python task"
            );
            tid
        } else {
            let seq = self
                .task_seq
                .fetch_add(1, Ordering::SeqCst)
                .saturating_add(1);
            let tid = AsyncTaskId::from_seq(seq);
            let rec = DurableAsyncTaskRecord {
                task_id: tid,
                owner_run_id: owner_run_id.to_owned(),
                tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                kind: AsyncTaskKind::ToolCall {
                    tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                },
                args_json,
                idempotency: crate::durable::ToolIdempotencyClass::ExternalSideEffect,
                pre_edit_vfs_snapshot_id: None,
                child_subagent_run_id: None,
                live_output_tail: String::new(),
                state: DurableAsyncTaskState::Running,
                started_at_ms: now_wall_ms,
                workspace_context: None,
            };
            lock_unpoisoned(self.inbox.orchestrator()).register_async_task(rec);
            tid
        };

        let mut py_tool = lock_unpoisoned(&self.python_tool).fork_bridge_state(None);
        if let Some(cls) = ram_budget_class {
            py_tool = py_tool.with_ram_budget_class(cls);
        }
        if ram_budget_class == Some("background_service") {
            let heap_mb = self.background_python_heap_limit_mb.load(Ordering::SeqCst);
            let heap_mb_usize = usize::try_from(heap_mb).unwrap_or_else(|err| {
                tracing::warn!(
                    ?err,
                    heap_mb,
                    "background_python_heap_limit_mb overflowed usize"
                );
                32
            });
            let ctrl = crate::ExecutionControlHandle::default();
            ctrl.reset_for_new_execution(heap_mb_usize.saturating_mul(BYTES_PER_MIB));
            py_tool = py_tool.with_execution_control(ctrl);
        }
        if let Some(ref rt) = runtime_opt {
            py_tool = py_tool.with_log_stream_sink(PythonLogStreamSink {
                runtime: rt.clone(),
                owner_run_id: owner_run_id.to_owned(),
                task_id,
                notify_on_log_bytes: None,
                terminal_sink: None,
                block_id: None,
            });
        }
        (task_id, runtime_opt, py_tool)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fallback_scheduled_runtime() -> Result<&'static tokio::runtime::Runtime, String> {
        static RUNTIME: std::sync::OnceLock<Result<tokio::runtime::Runtime, String>> =
            std::sync::OnceLock::new();
        RUNTIME
            .get_or_init(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .thread_name("flm-sched-bg")
                    .enable_all()
                    .build()
                    .map_err(|err| {
                        format!("failed creating fallback scheduled tokio runtime: {err}")
                    })
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn execute_python_on_dedicated_runtime(
        timer_id: TimerId,
        py_tool: &PythonTool,
        exec_args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let rt_err = |msg: String| ToolError::Internal {
            name: ToolName::new(SCHEDULED_PYTHON_TOOL_NAME),
            message: msg,
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt_handle)
                if rt_handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
            {
                tokio::task::block_in_place(|| rt_handle.block_on(py_tool.execute(exec_args)))
            }
            Ok(_current_thread) => {
                let thread_tool = py_tool.clone();
                let thread_args = exec_args.clone();
                let rt = Self::fallback_scheduled_runtime().map_err(rt_err)?;
                let handle = std::thread::Builder::new()
                    .name(format!("flm-sched-{}", timer_id.as_str()))
                    .spawn(move || rt.block_on(thread_tool.execute(&thread_args)))
                    .map_err(|err| {
                        rt_err(format!("failed spawning scheduled python thread: {err}"))
                    })?;
                match handle.join() {
                    Ok(res) => res,
                    Err(panic_err) => Err(rt_err(format!(
                        "scheduled python thread panicked: {panic_err:?}"
                    ))),
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "no active tokio runtime for scheduled tool; using shared scheduled runtime");
                let rt = Self::fallback_scheduled_runtime().map_err(rt_err)?;
                rt.block_on(py_tool.execute(exec_args))
            }
        }
    }

    fn decode_scheduled_python_exec_result(
        exec_res: Result<serde_json::Value, ToolError>,
    ) -> (String, bool) {
        match exec_res {
            Ok(val) => match serde_json::from_value::<crate::tools::PythonToolResult>(val) {
                Ok(parsed) => {
                    let res_val = serde_json::Value::from(parsed.result);
                    let text = match res_val {
                        serde_json::Value::Null => parsed.stdout,
                        serde_json::Value::String(s) if parsed.stdout.is_empty() => s,
                        other if parsed.stdout.is_empty() => other.to_string(),
                        other => format!("{}{other}", parsed.stdout),
                    };
                    (text, false)
                }
                Err(err) => {
                    tracing::warn!(?err, "failed decoding scheduled PythonToolResult");
                    (err.to_string(), true)
                }
            },
            Err(err) => (err.to_string(), true),
        }
    }

    fn finish_scheduled_python_task(&self, completion: ScheduledPythonCompletion<'_>) {
        let ScheduledPythonCompletion {
            owner_run_id,
            task_id,
            runtime_opt,
            output_text,
            is_error,
            duration_ms,
            completed_wall_ms,
        } = completion;
        if let Some(rt) = runtime_opt {
            if !output_text.is_empty()
                && let Err(err) = rt.append_task_log(task_id.as_str(), &output_text)
            {
                tracing::debug!(?err, "scheduled python job append_task_log skipped");
            }
            let completed = rt.complete_task(
                task_id.as_str(),
                output_text.clone(),
                is_error,
                completed_wall_ms,
            );
            tracing::trace!(task_id = %task_id, completed, "completed scheduled python runtime task");
        } else {
            let owner = lock_unpoisoned(self.inbox.orchestrator()).complete_async_task(
                &task_id,
                output_text.clone(),
                is_error,
                completed_wall_ms,
            );
            tracing::trace!(task_id = %task_id, has_owner = owner.is_some(), "completed scheduled python orchestrator task");
        }

        let msg_id = self.inbox.deliver(
            owner_run_id,
            AgentInboxMessage::AsyncToolCompleted {
                task_id,
                tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                duration_ms,
                is_error,
                output_text,
            },
            completed_wall_ms,
        );
        tracing::trace!(%msg_id, %task_id, duration_ms, "delivered scheduled python completion to inbox");
    }

    pub(super) fn execute_scheduled_payload(
        &self,
        timer_id: TimerId,
        owner_run_id: &str,
        payload: &ScheduledPayload,
        ram_budget_class: Option<&str>,
        now_wall_ms: u64,
    ) {
        let Some((code_res, label)) = self.resolve_scheduled_python_source(payload) else {
            return;
        };

        let args_json = match serde_json::to_string(&ScheduledPythonTaskArgs {
            timer_id: timer_id.as_str(),
            description: label.as_deref(),
            ram_budget_class,
        }) {
            Ok(serialized) => serialized,
            Err(err) => {
                tracing::warn!(?err, "failed serializing ScheduledPythonTaskArgs");
                String::from("{}")
            }
        };

        let (task_id, runtime_opt, py_tool) = self.prepare_scheduled_python_task(
            owner_run_id,
            args_json,
            ram_budget_class,
            now_wall_ms,
        );

        let code = match code_res {
            Ok(code) => code,
            Err(err_msg) => {
                self.finish_scheduled_python_task(ScheduledPythonCompletion {
                    owner_run_id,
                    task_id,
                    runtime_opt: runtime_opt.as_ref(),
                    output_text: err_msg,
                    is_error: true,
                    duration_ms: 0,
                    completed_wall_ms: now_wall_ms,
                });
                return;
            }
        };

        let script_argv: Option<Vec<String>> = match payload {
            ScheduledPayload::WorkspaceScript { request } => {
                let mut argv = Vec::with_capacity(request.args.len().saturating_add(1));
                argv.push(request.rel_path.clone());
                argv.extend(request.args.iter().cloned());
                Some(argv)
            }
            ScheduledPayload::PythonScript { .. } | ScheduledPayload::AgentWakeupPrompt { .. } => {
                None
            }
        };
        let session_name = format!("sched_{}", timer_id.as_str());
        let exec_args = match serde_json::to_value(ScheduledPythonExecArgs {
            code: &code,
            inputs: script_argv
                .as_deref()
                .map(|argv| ScheduledPythonExecInputs { argv }),
            session: Some(session_name.clone()),
            reset_session: Some(true),
        }) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(?err, "failed serializing ScheduledPythonExecArgs");
                serde_json::Value::Object(serde_json::Map::new())
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            let start = std::time::Instant::now();
            py_tool.set_script_session_id(Some(session_name));
            let exec_res =
                Self::execute_python_on_dedicated_runtime(timer_id, &py_tool, &exec_args);
            py_tool.set_script_session_id(None);
            let (output_text, is_error) = Self::decode_scheduled_python_exec_result(exec_res);
            let duration_ms = crate::tools::schedule::types::duration_to_millis(
                start.elapsed(),
                "scheduled python execution duration",
            );
            self.finish_scheduled_python_task(ScheduledPythonCompletion {
                owner_run_id,
                task_id,
                runtime_opt: runtime_opt.as_ref(),
                output_text,
                is_error,
                duration_ms,
                completed_wall_ms: now_wall_ms,
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            let start_mono = MonotonicInstant::now();
            let wheel = self.clone();
            let owner_run_id_owned = owner_run_id.to_owned();
            crate::ownership::spawn_background_owned(
                None,
                crate::ownership::AsyncTaskKind::BackgroundJob,
                async move {
                    py_tool.set_script_session_id(Some(session_name));
                    let exec_res = py_tool.execute(&exec_args).await;
                    py_tool.set_script_session_id(None);
                    let (output_text, is_error) =
                        Self::decode_scheduled_python_exec_result(exec_res);
                    let duration_ms = MonotonicInstant::now()
                        .as_millis()
                        .saturating_sub(start_mono.as_millis());
                    let completed_wall_ms = now_wall_ms.saturating_add(duration_ms);
                    wheel.finish_scheduled_python_task(ScheduledPythonCompletion {
                        owner_run_id: &owner_run_id_owned,
                        task_id,
                        runtime_opt: runtime_opt.as_ref(),
                        output_text,
                        is_error,
                        duration_ms,
                        completed_wall_ms,
                    });
                },
            );
        }
    }
}
