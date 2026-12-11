//! Guarded subprocess execution, cwd transitions, and stream pipe recording for [`crate::tools::shell::ShellTool`].

use super::{
    ARG_COMMAND, AgentConfig, Arc, CURRENT_DIR, Deserialize, GuardedInvocation, Path, PathBuf,
    Permission, ShellArgs, ShellResult, ShellTool, Tool, ToolError, Value,
};

impl ShellTool {
    pub(super) async fn execute_async(&self, args: &Value) -> Result<Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args = ShellArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid arguments for shell: {err}"),
        })?;

        let clean_command = parsed_args.command.trim();
        if clean_command.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("argument '{ARG_COMMAND}' cannot be empty or whitespace-only"),
            });
        }

        let effective_daemon =
            parsed_args.daemon || Self::is_background_shell_command(clean_command);
        let live_cfg = self.current_config();
        if let Some((cd_target, tail_cmd)) = Self::parse_leading_cd_command(clean_command)
            && !live_cfg.shell.full_shell
            && !live_cfg.shell.is_internal_shell_active()
            && !live_cfg.shell.is_termux_bridge_active()
            && let Some(ws_ctx) = &self.workspace_context
        {
            let invocation = GuardedInvocation {
                command: clean_command,
                cwd: None,
                timeout_secs: parsed_args.timeout_secs,
                daemon: effective_daemon,
            };
            return self
                .execute_leading_cd(
                    &live_cfg,
                    ws_ctx,
                    parsed_args.cwd.as_deref(),
                    cd_target,
                    tail_cmd,
                    invocation,
                )
                .await;
        }

        self.enforce_command_policy(&live_cfg, clean_command)?;
        let validated_cwd = self.validate_working_directory(parsed_args.cwd.as_deref())?;
        let auto_backgrounded = if parsed_args.daemon
            && !Self::is_background_shell_command(clean_command)
            && !clean_command.contains('&')
        {
            Some(format!("{clean_command} &"))
        } else {
            None
        };
        let effective_command = auto_backgrounded.as_deref().unwrap_or(clean_command);
        self.run_guarded(
            &live_cfg,
            GuardedInvocation {
                command: effective_command,
                cwd: validated_cwd.as_deref(),
                timeout_secs: parsed_args.timeout_secs,
                daemon: effective_daemon,
            },
        )
        .await
    }

    fn chdir_workspace(
        &self,
        ws_ctx: &crate::sandbox::SharedWorkspaceContext,
        target: &str,
    ) -> Result<PathBuf, ToolError> {
        ws_ctx.chdir(target).map_err(|err| match err {
            super::super::fs::SandboxViolation::EscapeDetected { reason } => {
                ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::Dangerous,
                    reason,
                }
            }
            other => ToolError::NotFound {
                name: self.name().clone(),
                detail: other.to_string(),
            },
        })
    }

    /// Handles a leading `cd <dir>` (optionally `&& tail` / `; tail`) in the session workspace.
    ///
    /// The tail runs through the identical policy, protected-config snapshot, and dispatch path
    /// as any other command (`L164.A.1`); policy is checked before the session `cwd` changes.
    async fn execute_leading_cd(
        &self,
        live_cfg: &AgentConfig,
        ws_ctx: &crate::sandbox::SharedWorkspaceContext,
        explicit_cwd: Option<&str>,
        cd_target: &str,
        tail_cmd: Option<&str>,
        invocation: GuardedInvocation<'_>,
    ) -> Result<Value, ToolError> {
        if let Some(tail) = tail_cmd {
            self.enforce_command_policy(live_cfg, tail)?;
        }
        if let Some(base_cwd) = explicit_cwd.map(str::trim).filter(|s| !s.is_empty()) {
            let base_abs = self.chdir_workspace(ws_ctx, base_cwd)?;
            tracing::trace!(cwd = %base_abs.display(), "applied explicit cwd before leading cd");
        }
        let new_abs = self.chdir_workspace(ws_ctx, cd_target)?;
        if let Some(tail) = tail_cmd {
            return self
                .run_guarded(
                    live_cfg,
                    GuardedInvocation {
                        command: tail,
                        cwd: Some(new_abs.as_path()),
                        ..invocation
                    },
                )
                .await;
        }
        let res = ShellResult {
            command: invocation.command,
            exit_code: 0,
            stdout: ws_ctx.pwd_display(),
            stderr: String::new(),
            truncated: false,
            truncated_bytes: 0,
            visualization: None,
            containment_warning: None,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing shell cd result: {err}"),
        })
    }

    /// Rejects `command` if the shell policy denies it or it directly targets protected files.
    fn enforce_command_policy(
        &self,
        live_cfg: &AgentConfig,
        command: &str,
    ) -> Result<(), ToolError> {
        if live_cfg
            .evaluate_shell_command(self.execution_mode, command)
            .is_denied()
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Dangerous,
                reason: format!(
                    "shell command '{command}' is blocked by security policy or denylist"
                ),
            });
        }
        if !live_cfg.shell.full_shell {
            super::super::fs::ProtectedConfigSnapshot::check_direct_shell_command(
                self.name(),
                command,
            )?;
        }
        Ok(())
    }

    /// Dispatches `invocation` bracketed by a [`super::super::fs::ProtectedConfigSnapshot`] that rolls
    /// back any protected-file tampering when `full_shell = false`.
    async fn run_guarded(
        &self,
        live_cfg: &AgentConfig,
        invocation: GuardedInvocation<'_>,
    ) -> Result<Value, ToolError> {
        let config_snap = (!live_cfg.shell.full_shell).then(|| {
            super::super::fs::ProtectedConfigSnapshot::capture(
                invocation.cwd.or(self.default_cwd.as_deref()),
                self.workspace_root.as_deref(),
            )
        });
        let out = self.dispatch(live_cfg, invocation).await;
        if let Some(snap) = config_snap {
            snap.verify_and_restore(self.name())?;
        }
        out
    }

    async fn dispatch(
        &self,
        live_cfg: &AgentConfig,
        invocation: GuardedInvocation<'_>,
    ) -> Result<Value, ToolError> {
        let GuardedInvocation {
            command,
            cwd,
            timeout_secs,
            daemon,
        } = invocation;
        if live_cfg.shell.is_termux_bridge_active() || live_cfg.shell.is_internal_shell_active() {
            let host_root = self
                .workspace_root
                .as_deref()
                .or(self.default_cwd.as_deref())
                .or(cwd)
                .unwrap_or_else(|| Path::new(CURRENT_DIR));
            let effective_cwd = cwd.or(self.default_cwd.as_deref());
            return if live_cfg.shell.is_termux_bridge_active() {
                crate::terminal::termux_bridge::execute_termux_bridge_shell_on_host(
                    self.name(),
                    command,
                    host_root,
                    effective_cwd,
                    self.workspace_context.as_ref(),
                )
            } else {
                let policy_decision = live_cfg.evaluate_shell_command(self.execution_mode, command);
                let approval_granted = policy_decision == flm_config::Decision::Approve
                    || (!policy_decision.is_denied()
                        && (crate::tool_outcome::current_tool_ctx().is_some()
                            || crate::tool_outcome::is_authorized_registry_dispatch()));
                crate::terminal::flm_box::execute_internal_box_shell_on_host_with_approval(
                    self.name(),
                    command,
                    host_root,
                    effective_cwd,
                    self.workspace_context.as_ref(),
                    approval_granted,
                )
            };
        }
        let timeout_dur = self.resolve_timeout(timeout_secs)?;
        self.spawn_and_collect_with_stdin(command, cwd, timeout_dur, daemon)
            .await
    }

    pub(super) fn begin_terminal_block_and_hook(
        &self,
        tool_ctx: Option<&crate::tool_outcome::ToolCtx>,
        ctx_token: &crate::subagent::CancellationToken,
        command: &str,
        cwd: Option<&Path>,
        child_pid: Option<u32>,
    ) -> (
        Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
        Option<crate::terminal::TerminalBlockId>,
    ) {
        let effective_sink = self
            .terminal_sink
            .clone()
            .or_else(|| crate::tool_outcome::current_tool_ctx().and_then(|c| c.terminal_sink));
        let full_shell = self.current_config().shell.full_shell;
        let block_id_opt = effective_sink.as_ref().map(|sink| {
            let engine = if full_shell {
                flm_common::terminal::TerminalEngineKind::PtyHost
            } else {
                flm_common::terminal::TerminalEngineKind::SandboxedShell
            };
            let origin = crate::terminal::TerminalExecutionOrigin::AgentShell {
                tool_call_id: tool_ctx
                    .and_then(|c| c.tool_call_id.clone().or_else(|| c.run_id.clone()))
                    .unwrap_or_else(|| "agent_shell".to_owned()),
            };
            let cwd_path = cwd.unwrap_or_else(|| Path::new("."));
            sink.begin_block(origin, engine, command, cwd_path)
        });
        if let (Some(sink), Some(b_id)) = (&effective_sink, block_id_opt) {
            let cancel_tok = ctx_token.clone();
            sink.register_cancellation_hook(
                b_id,
                Arc::new(move || {
                    cancel_tok.cancel();
                    #[cfg(unix)]
                    if let Some(pid) = child_pid {
                        use nix::{
                            sys::signal::{Signal, kill},
                            unistd::Pid,
                        };
                        if let Err(err) = kill(Pid::from_raw(-pid.cast_signed()), Signal::SIGINT) {
                            tracing::debug!(?err, "failed to send SIGINT to child group");
                        }
                    }
                    #[cfg(not(unix))]
                    if child_pid.is_none() {
                        tracing::trace!("shell child pid unavailable on non-unix target");
                    }
                }),
            );
        }
        (effective_sink, block_id_opt)
    }

    pub(super) fn finish_cancelled_block(
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
        elapsed_ms: u64,
        cwd: Option<&Path>,
    ) {
        if let (Some(sink), Some(b_id)) = (effective_sink, block_id_opt) {
            sink.finish_block(
                b_id,
                crate::terminal::TerminalBlockStatus::Cancelled,
                Some(elapsed_ms),
                cwd.unwrap_or_else(|| Path::new(".")),
            );
        }
    }

    pub(super) fn combine_partial_streams(stdout_acc: String, stderr_acc: String) -> String {
        if stderr_acc.is_empty() {
            stdout_acc
        } else if stdout_acc.is_empty() {
            stderr_acc
        } else {
            format!("{stdout_acc}\n{stderr_acc}")
        }
    }

    pub(super) fn record_pipe_chunk(
        acc: &mut super::shell_tail::BoundedPipeAccumulator,
        chunk: &[u8],
        is_stderr: bool,
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
        tool_ctx: Option<&crate::tool_outcome::ToolCtx>,
    ) {
        acc.push_bytes(chunk);
        let decoded = acc.decode_utf8_chunk(chunk);
        if !decoded.is_empty() {
            crate::log_ring::append_to_active_task_log_ring(&decoded);
        }
        if let (Some(sink), Some(b_id)) = (effective_sink, block_id_opt) {
            if acc.dropped_bytes() == 0 {
                if !decoded.is_empty() {
                    sink.append_chunk(b_id, &decoded, is_stderr);
                }
            } else if acc.take_overflow_notice_flag() {
                sink.append_chunk(b_id, super::shell_tail::PIPE_OVERFLOW_NOTICE, is_stderr);
            }
        }
        if let Some(ctx) = tool_ctx
            && !decoded.is_empty()
        {
            let mut lines = Vec::new();
            acc.push_stream_text_lines(&decoded, &mut lines);
            for line in lines {
                let ev = if is_stderr {
                    crate::tool_outcome::ToolStreamEvent::stderr(line)
                } else {
                    crate::tool_outcome::ToolStreamEvent::stdout(line)
                };
                if let Err(send_err) = ctx.sink.try_send(ev) {
                    tracing::trace!(error = %send_err, "tool stream chunk skipped or throttled");
                }
            }
        }
    }

    pub(super) fn flush_pipe_stream(
        acc: &mut super::shell_tail::BoundedPipeAccumulator,
        is_stderr: bool,
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
        tool_ctx: Option<&crate::tool_outcome::ToolCtx>,
    ) {
        let trailing = acc.flush_utf8_pending();
        if !trailing.is_empty() {
            crate::log_ring::append_to_active_task_log_ring(&trailing);
            if acc.dropped_bytes() == 0
                && let (Some(sink), Some(b_id)) = (effective_sink, block_id_opt)
            {
                sink.append_chunk(b_id, &trailing, is_stderr);
            }
        }
        if let Some(ctx) = tool_ctx {
            let mut lines = Vec::new();
            if !trailing.is_empty() {
                acc.push_stream_text_lines(&trailing, &mut lines);
            }
            if let Some(rem) = acc.take_pending_stream_line() {
                lines.push(rem);
            }
            for line in lines {
                let ev = if is_stderr {
                    crate::tool_outcome::ToolStreamEvent::stderr(line)
                } else {
                    crate::tool_outcome::ToolStreamEvent::stdout(line)
                };
                if let Err(send_err) = ctx.sink.try_send(ev) {
                    tracing::trace!(error = %send_err, "tool stream trailing flush skipped");
                }
            }
        }
    }
}
