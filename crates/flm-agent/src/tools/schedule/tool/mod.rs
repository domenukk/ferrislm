#![forbid(unsafe_code)]
//! `ScheduleTool` and `ManageTasksTool` implementations (`L55.2`, `L56.1`, `L56.2`, `L72.A.4`, `L72.A.5`).

use serde::Deserialize;

use crate::{
    durable::DurableTimerState,
    inbox::AsyncToolRuntime,
    permission::Permission,
    prompts::{render_tool_manage_tasks_description, render_tool_schedule_description},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::schedule::{
        TOOL_NAME_MANAGE_TASKS, TOOL_NAME_SCHEDULE, TimerWheelService,
        ids::{AsyncHandle, SubscriptionId},
        manage::{ListFilter, ManageTasksRequest, TaskSummary},
        types::ScheduleToolArgs,
    },
};

/// Built-in `schedule` tool (`#[llm_tool] schedule`).
#[derive(Debug, Clone)]
pub struct ScheduleTool {
    spec: ToolSpec,
    owner_run_id: String,
    timer_wheel: TimerWheelService,
    clock: std::sync::Arc<dyn crate::tools::Clock>,
}

impl ScheduleTool {
    /// Creates a new [`ScheduleTool`] bound to `owner_run_id` and `timer_wheel`.
    #[must_use]
    pub fn new(owner_run_id: impl Into<String>, timer_wheel: TimerWheelService) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_schedule_description());
        Self {
            spec,
            owner_run_id: owner_run_id.into(),
            timer_wheel,
            clock: std::sync::Arc::new(crate::tools::SystemClock),
        }
    }

    /// Injects a custom [`crate::tools::Clock`] (`SystemClock` or `VirtualClock`, `L80.I.1`).
    #[must_use]
    pub fn with_clock(mut self, clock: std::sync::Arc<dyn crate::tools::Clock>) -> Self {
        self.clock = clock;
        self
    }

    fn effective_owner_run_id(&self) -> String {
        crate::tool_outcome::current_tool_ctx()
            .and_then(|ctx| ctx.run_id)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| self.owner_run_id.clone())
    }
}

impl Tool for ScheduleTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::background_scheduler()
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args =
                ScheduleToolArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid schedule arguments: {err}"),
                })?;

            let now_ms = self.clock.now_ms();
            let owner_run_id = self.effective_owner_run_id();
            let record = self
                .timer_wheel
                .schedule(&owner_run_id, &parsed_args, now_ms)
                .map_err(|reason| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason,
                })?;

            serde_json::to_value(record).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing DurableTimerRecord: {err}"),
            })
        })
    }
}

/// Unified task, subagent, and timer controller tool (`#[llm_tool] manage_tasks`, `L72.A.4` & `L72.A.5`).
#[derive(Debug, Clone)]
pub struct ManageTasksTool {
    spec: ToolSpec,
    runtime: AsyncToolRuntime,
    timer_wheel: TimerWheelService,
    subagent_supervisor: Option<crate::subagent::SubagentSupervisor>,
    mailbox_hub: Option<crate::mailbox::AgentMailboxHub>,
    owner_run_id: String,
    clock: std::sync::Arc<dyn crate::tools::Clock>,
}

impl ManageTasksTool {
    /// Creates a unified `manage_tasks` tool controlling tasks, subagents, and timers.
    #[must_use]
    pub fn new(runtime: AsyncToolRuntime, timer_wheel: TimerWheelService) -> Self {
        let mut spec = ToolSpec::for_rust_tool::<Self>(render_tool_manage_tasks_description());
        if let Some(obj) = spec.parameters.as_object_mut() {
            obj.insert(
                "type".to_owned(),
                serde_json::Value::String("object".to_owned()),
            );
            obj.insert(
                "required".to_owned(),
                serde_json::Value::Array(vec![serde_json::Value::String("action".to_owned())]),
            );
        }
        Self {
            spec,
            runtime,
            timer_wheel,
            subagent_supervisor: None,
            mailbox_hub: None,
            owner_run_id: crate::delivery_guard::DEFAULT_EXECUTION_CONTEXT_RUN_ID.to_owned(),
            clock: std::sync::Arc::new(crate::tools::SystemClock),
        }
    }

    /// Injects a custom [`crate::tools::Clock`] (`SystemClock` or `VirtualClock`, `L80.I.1`).
    #[must_use]
    pub fn with_clock(mut self, clock: std::sync::Arc<dyn crate::tools::Clock>) -> Self {
        self.clock = clock;
        self
    }

    fn effective_owner_run_id(&self) -> String {
        crate::tool_outcome::current_tool_ctx()
            .and_then(|ctx| ctx.run_id)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| self.owner_run_id.clone())
    }

    /// Connects a [`crate::subagent::SubagentSupervisor`] so `AsyncHandle::Subagent` queries route directly to `SubagentSupervisor` (`L72.E.5`).
    #[must_use]
    pub fn with_subagent_supervisor(
        mut self,
        supervisor: crate::subagent::SubagentSupervisor,
    ) -> Self {
        self.subagent_supervisor = Some(supervisor);
        self
    }

    /// Connects an [`crate::mailbox::AgentMailboxHub`] for `@<role>` handle resolution and subagent `send_input` routing (`L158.A.2`).
    #[must_use]
    pub fn with_mailbox_hub(mut self, hub: crate::mailbox::AgentMailboxHub) -> Self {
        self.mailbox_hub = Some(hub);
        self
    }

    /// Configures the owner `run_id` used when registering [`crate::inbox::IdleAwaitingInbox`] on `wait_for`.
    #[must_use]
    pub fn with_owner_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.owner_run_id = run_id.into();
        self
    }

    fn resolve_single_handle_str(&self, raw: &str, owner_run_id: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match trimmed.parse::<AsyncHandle>() {
            Ok(_) => return None,
            Err(parse_err) => {
                tracing::trace!(raw = %trimmed, error = %parse_err, "resolving non-canonical async handle alias");
            }
        }
        self.mailbox_hub
            .as_ref()
            .and_then(|hub| hub.resolve_recipient_for_parent(trimmed, Some(owner_run_id)))
            .or_else(|| {
                self.subagent_supervisor
                    .as_ref()
                    .and_then(|sup| sup.resolve_subagent_handle(trimmed, Some(owner_run_id)))
            })
            .or_else(|| {
                self.runtime
                    .resolve_subagent_handle_by_role(trimmed, Some(owner_run_id))
            })
    }

    fn resolve_handle_aliases(
        &self,
        mut val: serde_json::Value,
        owner_run_id: &str,
    ) -> Result<serde_json::Value, ToolError> {
        let Some(obj) = val.as_object_mut() else {
            return Ok(val);
        };
        if let Some(raw_id) = obj
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
        {
            if let Some(resolved) = self.resolve_single_handle_str(&raw_id, owner_run_id) {
                obj.insert("id".to_owned(), serde_json::Value::String(resolved));
            } else if raw_id.trim().starts_with('@') {
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("unknown subagent role handle '{raw_id}'"),
                });
            }
        }
        if let Some(arr) = obj
            .get_mut("handles")
            .and_then(serde_json::Value::as_array_mut)
        {
            for item in arr.iter_mut() {
                if let Some(raw_h) = item.as_str().map(str::to_owned) {
                    if let Some(resolved) = self.resolve_single_handle_str(&raw_h, owner_run_id) {
                        *item = serde_json::Value::String(resolved);
                    } else if raw_h.trim().starts_with('@') {
                        return Err(ToolError::NotFound {
                            name: self.name().clone(),
                            detail: format!("unknown subagent role handle '{raw_h}'"),
                        });
                    }
                }
            }
        }
        Ok(val)
    }
}

impl ManageTasksTool {
    fn serialize_output<T: serde::Serialize>(
        &self,
        output: T,
    ) -> Result<serde_json::Value, ToolError> {
        serde_json::to_value(output).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing manage_tasks output: {err}"),
        })
    }

    fn handle_status(&self, id: AsyncHandle, now_ms: u64) -> Result<serde_json::Value, ToolError> {
        match id {
            AsyncHandle::Subagent(sub_id) => {
                let sub_summary = self
                    .subagent_supervisor
                    .as_ref()
                    .and_then(|sup| sup.status(sub_id.as_str(), now_ms));
                if let Some(task) = self.runtime.task_status(sub_id.as_str()) {
                    let state_val = sub_summary.as_ref().map_or_else(
                        || ManageTasksSubagentState::Task(task.state.clone()),
                        |s| ManageTasksSubagentState::Status(s.status.clone()),
                    );
                    let summary = TaskSummary::from_record(&task);
                    self.serialize_output(ManageTasksSubagentTaskStatusOutput {
                        kind: "subagent",
                        id,
                        task_id: task.task_id,
                        task_kind: task.kind,
                        state: state_val,
                        summary,
                        subagent_summary: sub_summary,
                    })
                } else if let Some(summary) = sub_summary {
                    self.serialize_output(ManageTasksSubagentSummaryStatusOutput {
                        kind: "subagent",
                        id,
                        state: summary.status.clone(),
                        subagent_summary: summary,
                    })
                } else {
                    Err(ToolError::NotFound {
                        name: self.name().clone(),
                        detail: format!("unknown subagent handle '{id}'"),
                    })
                }
            }
            AsyncHandle::Task(_) => {
                if let Some(task) = self.runtime.task_status(id.as_str()) {
                    let summary = TaskSummary::from_record(&task);
                    return self.serialize_output(ManageTasksTaskStatusOutput {
                        kind: "task",
                        id,
                        task_id: task.task_id,
                        task_kind: task.kind,
                        state: task.state,
                        summary,
                    });
                }
                #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
                {
                    let daemon_tid = crate::task::TaskId::new(id.as_str());
                    if crate::tools::ShellTool::detached_daemon_logs(&daemon_tid).is_some() {
                        let is_active = crate::tools::ShellTool::detached_daemon_ids(true)
                            .contains(&daemon_tid);
                        let state = if is_active { "running" } else { "completed" };
                        return self.serialize_output(ManageTasksDetachedDaemonStatusOutput {
                            kind: "detached_daemon",
                            id,
                            state,
                        });
                    }
                }
                Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("unknown task handle '{id}'"),
                })
            }
            AsyncHandle::Timer(timer_id) => {
                let timer =
                    self.timer_wheel
                        .timer_status(timer_id)
                        .ok_or_else(|| ToolError::NotFound {
                            name: self.name().clone(),
                            detail: format!("unknown timer id '{timer_id}'"),
                        })?;
                self.serialize_output(ManageTasksTimerStatusOutput {
                    kind: "timer",
                    id: timer.timer_id,
                    state: timer.state,
                    fire_at_unix_ms: timer.fire_at_unix_ms,
                })
            }
            AsyncHandle::Subscription(sub_id) => {
                let spec = self.runtime.get_event_subscription(sub_id).ok_or_else(|| {
                    ToolError::NotFound {
                        name: self.name().clone(),
                        detail: format!("unknown subscription id '{sub_id}'"),
                    }
                })?;
                self.serialize_output(ManageTasksSubscriptionStatusOutput {
                    kind: "subscription",
                    id: sub_id,
                    topic: spec.topic,
                    filter_expr: spec.filter_expr,
                    state: "active",
                })
            }
            _ => Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("unknown handle '{id}'"),
            }),
        }
    }

    fn handle_logs(
        &self,
        id: AsyncHandle,
        window: crate::tools::schedule::summary::LogWindow,
    ) -> Result<serde_json::Value, ToolError> {
        let (slice_str, total_output_bytes, completeness) = match id {
            AsyncHandle::Subagent(sub_id) => {
                if let Some(ref sup) = self.subagent_supervisor
                    && let Ok(res) = sup.logs(sub_id.as_str(), window)
                {
                    res
                } else {
                    self.runtime
                        .slice_task_logs(sub_id.as_str(), window)
                        .map_err(|detail| ToolError::NotFound {
                            name: self.name().clone(),
                            detail: detail.to_string(),
                        })?
                }
            }
            AsyncHandle::Task(_) => match self.runtime.slice_task_logs(id.as_str(), window) {
                Ok(found) => found,
                Err(detail) => {
                    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
                    if let Some(daemon_logs) = crate::tools::ShellTool::detached_daemon_logs(
                        &crate::task::TaskId::new(id.as_str()),
                    ) {
                        let len = match u64::try_from(daemon_logs.len()) {
                            Ok(v) => v,
                            Err(err) => {
                                tracing::warn!(error = %err, "daemon_logs length overflowed u64");
                                u64::MAX
                            }
                        };
                        (
                            daemon_logs.clone(),
                            len,
                            crate::tools::schedule::manage::OutputWindowCompleteness::CompleteInline {
                                body: daemon_logs,
                            },
                        )
                    } else {
                        return Err(ToolError::NotFound {
                            name: self.name().clone(),
                            detail: detail.to_string(),
                        });
                    }
                    #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
                    return Err(ToolError::NotFound {
                        name: self.name().clone(),
                        detail: detail.to_string(),
                    });
                }
            },
            _ => {
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("unknown task or subagent handle '{id}'"),
                });
            }
        };
        self.serialize_output(ManageTasksLogsOutput {
            id,
            logs: slice_str,
            total_output_bytes,
            completeness,
        })
    }

    fn handle_send_input(
        &self,
        owner_run_id: &str,
        id: AsyncHandle,
        input: &str,
        delivery_mode: crate::tools::schedule::manage::SteeringDeliveryMode,
        now_ms: u64,
    ) -> Result<serde_json::Value, ToolError> {
        match id {
            AsyncHandle::Subagent(sub_id) => {
                let known_in_rt = self.runtime.send_input(id.as_str(), input);
                let known_in_sup = self
                    .subagent_supervisor
                    .as_ref()
                    .is_some_and(|sup| sup.status(sub_id.as_str(), now_ms).is_some());
                let known_in_hub = self
                    .mailbox_hub
                    .as_ref()
                    .is_some_and(|hub| hub.resolve_recipient(id.as_str()).is_some());
                if !known_in_rt && !known_in_sup && !known_in_hub {
                    return Err(ToolError::NotFound {
                        name: self.name().clone(),
                        detail: format!("unknown subagent handle '{id}'"),
                    });
                }
                let interrupt = matches!(
                    delivery_mode,
                    crate::tools::schedule::manage::SteeringDeliveryMode::PreemptInFlightTurn
                );
                if let Some(ref hub) = self.mailbox_hub {
                    let _queued = hub.send(owner_run_id, id.as_str(), input, interrupt);
                } else if let Some(hub) = self
                    .subagent_supervisor
                    .as_ref()
                    .and_then(crate::subagent::SubagentSupervisor::mailbox_hub)
                {
                    let _queued = hub.send(owner_run_id, id.as_str(), input, interrupt);
                } else {
                    let fallback_hub = crate::mailbox::AgentMailboxHub::new(
                        crate::ToolOutputBudgetGuard::default(),
                    )
                    .with_inbox(self.runtime.inbox().clone());
                    let _queued = fallback_hub.send(owner_run_id, id.as_str(), input, interrupt);
                }
                serde_json::to_value(ManageTasksSendInputOutput {
                    id,
                    sent: true,
                    delivery_mode,
                })
                .map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing ManageTasksSendInputOutput: {err}"),
                })
            }
            AsyncHandle::Task(_) => {
                if self.runtime.task_status(id.as_str()).is_none() {
                    return Err(ToolError::NotFound {
                        name: self.name().clone(),
                        detail: format!("unknown handle '{id}'"),
                    });
                }
                #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
                {
                    if let Err(err) = self.runtime.try_deliver_stdin_to_child(id.as_str(), input) {
                        return Err(ToolError::InvalidArgs {
                            name: self.name().clone(),
                            reason: format!(
                                "task '{id}' has no open stdin pipe (ChildStdin) for send_input: {err}"
                            ),
                        });
                    }
                    let recorded = self.runtime.send_input(id.as_str(), input);
                    tracing::trace!(task_id = %id, recorded, "delivered stdin to child shell task");
                    serde_json::to_value(ManageTasksSendInputOutput {
                        id,
                        sent: true,
                        delivery_mode,
                    })
                    .map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing ManageTasksSendInputOutput: {err}"),
                    })
                }
                #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
                {
                    tracing::debug!(
                        task_id = %id,
                        input_len = input.len(),
                        ?delivery_mode,
                        "shell stdin piping unavailable on this target"
                    );
                    Err(ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!(
                            "task '{id}' has no open stdin pipe (ChildStdin) for send_input"
                        ),
                    })
                }
            }
            _ => Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("send_input requires a task_ or sub_ handle, got '{id}'"),
            }),
        }
    }

    fn handle_cancel(
        &self,
        id: AsyncHandle,
        reason: Option<crate::tools::schedule::manage::CancellationReason>,
        cascade: crate::tools::schedule::manage::CancellationScope,
        now_ms: u64,
    ) -> Result<serde_json::Value, ToolError> {
        let cancelled = match id {
            AsyncHandle::Subagent(sub_id) => {
                let sup_cancelled = self.subagent_supervisor.as_ref().is_some_and(|sup| {
                    let self_ok = sup.cancel(sub_id.as_str());
                    if matches!(
                        cascade,
                        crate::tools::schedule::manage::CancellationScope::CascadeDescendants
                    ) {
                        let _children = sup.cancel_children_of(sub_id.as_str());
                    }
                    self_ok
                });
                let rt_cancelled = self.runtime.cancel_task_with_scope_and_reason(
                    sub_id.as_str(),
                    cascade,
                    reason.as_ref(),
                    now_ms,
                );
                sup_cancelled || rt_cancelled
            }
            AsyncHandle::Task(_) => {
                let rt_cancelled = self.runtime.cancel_task_with_scope_and_reason(
                    id.as_str(),
                    cascade,
                    reason.as_ref(),
                    now_ms,
                );
                #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
                let daemon_cancelled = if rt_cancelled {
                    false
                } else {
                    crate::tools::ShellTool::terminate_detached_daemon(&crate::task::TaskId::new(
                        id.as_str(),
                    ))
                };
                #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
                let daemon_cancelled = false;
                rt_cancelled || daemon_cancelled
            }
            AsyncHandle::Timer(tmr) => self.timer_wheel.cancel_timer(tmr.as_str(), now_ms),
            AsyncHandle::Subscription(sub_id) => self.runtime.cancel_event_subscription(sub_id),
            _ => false,
        };
        if !cancelled {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("unknown or already terminal handle '{id}'"),
            });
        }
        serde_json::to_value(ManageTasksCancelOutput {
            id,
            cancelled: true,
            cascade,
            reason,
        })
        .map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing ManageTasksCancelOutput: {err}"),
        })
    }
}

impl Tool for ManageTasksTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        crate::host_capabilities::CapabilitySet::background_scheduler()
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let owner_run_id = self.effective_owner_run_id();
            let aliased = ManageTasksRequest::normalize_json_aliases(args);
            let normalized_args =
                self.resolve_handle_aliases(aliased.into_owned(), &owner_run_id)?;
            self.spec.validate_args(&normalized_args)?;
            let req = ManageTasksRequest::deserialize(&normalized_args).map_err(|err| {
                ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid manage_tasks arguments: {err}"),
                }
            })?;

            let now_ms = self.clock.now_ms();
            match req {
                ManageTasksRequest::List { filter, cursor } => {
                    let tasks: Vec<TaskSummary> = self
                        .runtime
                        .list_tasks()
                        .iter()
                        .filter(|rec| filter.matches_task(rec))
                        .map(TaskSummary::from_record)
                        .collect();
                    let all_timers = self.timer_wheel.list_timers();
                    let timers = match filter {
                        ListFilter::SubagentsOnly | ListFilter::TasksOnly => Vec::new(),
                        ListFilter::ActiveOnly => all_timers
                            .into_iter()
                            .filter(|t| t.state == DurableTimerState::Armed)
                            .collect(),
                        ListFilter::All | ListFilter::TimersOnly => all_timers,
                    };
                    let resp = crate::tools::schedule::manage::ManageTasksResponse::List {
                        tasks,
                        timers,
                        cursor,
                    };
                    serde_json::to_value(resp).map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing ManageTasksResponse: {err}"),
                    })
                }
                ManageTasksRequest::Status { id } => self.handle_status(id, now_ms),
                ManageTasksRequest::Logs { id, window } => self.handle_logs(id, window),
                ManageTasksRequest::SendInput {
                    id,
                    input,
                    delivery_mode,
                } => self.handle_send_input(&owner_run_id, id, &input, delivery_mode, now_ms),
                ManageTasksRequest::WaitFor {
                    handles,
                    wake,
                    timeout,
                    ..
                } => {
                    let outcome = super::wait_for::execute_wait_for(
                        &self.runtime,
                        &self.timer_wheel,
                        &super::wait_for::WaitForArgs {
                            owner_run_id: &owner_run_id,
                            tool_name: self.name(),
                            handles: &handles,
                            wake,
                            timeout,
                            now_ms,
                        },
                    )?;
                    serde_json::to_value(outcome).map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing WaitForOutcome: {err}"),
                    })
                }
                ManageTasksRequest::Subscribe { spec } => {
                    let subscription_id = self.runtime.register_event_subscription_for_run(
                        &owner_run_id,
                        &spec,
                        now_ms,
                    );
                    serde_json::to_value(ManageTasksSubscribeOutput {
                        subscription_id,
                        topic: spec.topic,
                    })
                    .map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing ManageTasksSubscribeOutput: {err}"),
                    })
                }
                ManageTasksRequest::Cancel {
                    id,
                    reason,
                    cascade,
                } => self.handle_cancel(id, reason, cascade, now_ms),
            }
        })
    }
}

crate::impl_rust_tool_for!(
    ScheduleTool,
    TOOL_NAME_SCHEDULE,
    ScheduleToolArgs,
    render_tool_schedule_description()
);

crate::impl_rust_tool_for!(
    ManageTasksTool,
    TOOL_NAME_MANAGE_TASKS,
    ManageTasksRequest,
    render_tool_manage_tasks_description()
);

mod manage_tasks;
#[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
use manage_tasks::ManageTasksDetachedDaemonStatusOutput;
use manage_tasks::{
    ManageTasksCancelOutput, ManageTasksLogsOutput, ManageTasksSendInputOutput,
    ManageTasksSubagentState, ManageTasksSubagentSummaryStatusOutput,
    ManageTasksSubagentTaskStatusOutput, ManageTasksSubscribeOutput,
    ManageTasksSubscriptionStatusOutput, ManageTasksTaskStatusOutput, ManageTasksTimerStatusOutput,
};
