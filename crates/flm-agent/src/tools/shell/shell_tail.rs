//! Submodule `shell_tail` extracted from `shell.rs` (`L113.B`).

pub(super) use super::*;

/// Maximum in-flight bytes retained per subprocess pipe (`stdout` / `stderr`, `1 MiB`) before
/// switching to bounded head + tail capture while continuing to drain excess pipe output.
pub const MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES: usize = 1024 * 1024;
const PIPE_HEAD_CAPTURE_BYTES: usize = MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES >> 1;
const PIPE_TAIL_CAPTURE_BYTES: usize = MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES - PIPE_HEAD_CAPTURE_BYTES;
pub(super) const PIPE_READ_CHUNK_BYTES: usize = 8192;
const MAX_STREAM_LINE_BYTES: usize = 4096;
pub(super) const PIPE_OVERFLOW_NOTICE: &str =
    "[output exceeded 1 MiB in-flight cap; draining remaining output...]\n";

pub(super) type ChildPipe<R> = Option<R>;

/// Bounded head+tail accumulator for subprocess pipes that caps memory at
/// [`MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES`] while keeping the pipe continuously drained.
pub(super) struct BoundedPipeAccumulator {
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
    dropped_bytes: usize,
    utf8_pending: Vec<u8>,
    pending_stream_line: String,
    overflow_notice_emitted: bool,
}

impl BoundedPipeAccumulator {
    pub(super) const fn new() -> Self {
        Self {
            head: Vec::new(),
            tail: std::collections::VecDeque::new(),
            dropped_bytes: 0,
            utf8_pending: Vec::new(),
            pending_stream_line: String::new(),
            overflow_notice_emitted: false,
        }
    }

    pub(super) const fn dropped_bytes(&self) -> usize {
        self.dropped_bytes
    }

    pub(super) fn push_bytes(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.dropped_bytes == 0
            && self.head.len().saturating_add(chunk.len()) <= MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES
        {
            self.head.extend_from_slice(chunk);
            return;
        }
        let mut rest = chunk;
        if self.dropped_bytes == 0 && self.tail.is_empty() {
            if self.head.len() > PIPE_HEAD_CAPTURE_BYTES {
                let overflow_tail = self.head.split_off(PIPE_HEAD_CAPTURE_BYTES);
                self.push_tail_bytes(&overflow_tail);
            } else if self.head.len() < PIPE_HEAD_CAPTURE_BYTES {
                let fill = (PIPE_HEAD_CAPTURE_BYTES - self.head.len()).min(rest.len());
                if let Some(head_slice) = rest.get(..fill) {
                    self.head.extend_from_slice(head_slice);
                }
                rest = rest.get(fill..).unwrap_or(&[]);
            }
        }
        self.push_tail_bytes(rest);
    }

    fn push_tail_bytes(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if data.len() >= PIPE_TAIL_CAPTURE_BYTES {
            let drop_from_data = data.len().saturating_sub(PIPE_TAIL_CAPTURE_BYTES);
            self.dropped_bytes = self
                .dropped_bytes
                .saturating_add(self.tail.len())
                .saturating_add(drop_from_data);
            self.tail.clear();
            if let Some(keep) = data.get(drop_from_data..) {
                self.tail.extend(keep.iter().copied());
            }
            return;
        }
        let excess = self
            .tail
            .len()
            .saturating_add(data.len())
            .saturating_sub(PIPE_TAIL_CAPTURE_BYTES);
        if excess > 0 {
            self.tail.drain(..excess);
            self.dropped_bytes = self.dropped_bytes.saturating_add(excess);
        }
        self.tail.extend(data.iter().copied());
    }

    pub(super) fn decode_utf8_chunk(&mut self, chunk: &[u8]) -> String {
        self.utf8_pending.extend_from_slice(chunk);
        let mut decoded = String::new();
        loop {
            match std::str::from_utf8(&self.utf8_pending) {
                Ok(valid) => {
                    decoded.push_str(valid);
                    self.utf8_pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0
                        && let Some(valid_bytes) = self.utf8_pending.get(..valid_up_to)
                    {
                        decoded.push_str(&String::from_utf8_lossy(valid_bytes));
                    }
                    if let Some(invalid_len) = err.error_len() {
                        decoded.push(char::REPLACEMENT_CHARACTER);
                        self.utf8_pending
                            .drain(..valid_up_to.saturating_add(invalid_len));
                    } else {
                        if valid_up_to > 0 {
                            self.utf8_pending.drain(..valid_up_to);
                        }
                        break;
                    }
                }
            }
        }
        decoded
    }

    pub(super) fn flush_utf8_pending(&mut self) -> String {
        if self.utf8_pending.is_empty() {
            return String::new();
        }
        let text = String::from_utf8_lossy(&self.utf8_pending).into_owned();
        self.utf8_pending.clear();
        text
    }

    pub(super) fn push_stream_text_lines(&mut self, text: &str, out_lines: &mut Vec<String>) {
        for ch in text.chars() {
            if ch == '\n' {
                if self.pending_stream_line.ends_with('\r') {
                    self.pending_stream_line
                        .truncate(self.pending_stream_line.len().saturating_sub(1));
                }
                out_lines.push(std::mem::take(&mut self.pending_stream_line));
            } else {
                self.pending_stream_line.push(ch);
                if self.pending_stream_line.len() >= MAX_STREAM_LINE_BYTES {
                    out_lines.push(std::mem::take(&mut self.pending_stream_line));
                }
            }
        }
    }

    pub(super) fn take_pending_stream_line(&mut self) -> Option<String> {
        if self.pending_stream_line.is_empty() {
            return None;
        }
        if self.pending_stream_line.ends_with('\r') {
            self.pending_stream_line
                .truncate(self.pending_stream_line.len().saturating_sub(1));
        }
        Some(std::mem::take(&mut self.pending_stream_line))
    }

    pub(super) const fn take_overflow_notice_flag(&mut self) -> bool {
        if self.dropped_bytes > 0 && !self.overflow_notice_emitted {
            self.overflow_notice_emitted = true;
            true
        } else {
            false
        }
    }

    pub(super) fn into_captured_bytes(self) -> Vec<u8> {
        if self.dropped_bytes == 0 {
            return self.head;
        }
        let marker = format!(
            "\n... [{} bytes omitted in-flight] ...\n",
            self.dropped_bytes
        );
        let mut out = Vec::with_capacity(
            self.head
                .len()
                .saturating_add(marker.len())
                .saturating_add(self.tail.len()),
        );
        out.extend_from_slice(&self.head);
        out.extend_from_slice(marker.as_bytes());
        let (front, back) = self.tail.as_slices();
        out.extend_from_slice(front);
        out.extend_from_slice(back);
        out
    }

    pub(super) fn to_lossy_snapshot(&self) -> String {
        if self.dropped_bytes == 0 {
            return String::from_utf8_lossy(&self.head).into_owned();
        }
        let marker = format!(
            "\n... [{} bytes omitted in-flight] ...\n",
            self.dropped_bytes
        );
        let (front, back) = self.tail.as_slices();
        let mut out = String::with_capacity(
            self.head
                .len()
                .saturating_add(marker.len())
                .saturating_add(self.tail.len()),
        );
        out.push_str(&String::from_utf8_lossy(&self.head));
        out.push_str(&marker);
        out.push_str(&String::from_utf8_lossy(front));
        out.push_str(&String::from_utf8_lossy(back));
        out
    }
}

pub(super) struct DetachedProcessGroup {
    pub(super) daemon_id: crate::task::TaskId,
    pub(super) handle: crate::process_group::ProcessGroupHandle,
}

pub(super) struct DetachedPipeSnapshot<'a> {
    pub(super) stdout_pipe: &'a mut ChildPipe<tokio::process::ChildStdout>,
    pub(super) stderr_pipe: &'a mut ChildPipe<tokio::process::ChildStderr>,
    pub(super) stdout_eof: bool,
    pub(super) stderr_eof: bool,
    pub(super) stdout_initial: &'a str,
    pub(super) stderr_initial: &'a str,
}

pub(super) struct DetachedDaemonRegistration<'a> {
    pub(super) detached: Option<DetachedProcessGroup>,
    pub(super) command: &'a str,
    pub(super) pipes: DetachedPipeSnapshot<'a>,
    pub(super) egress_proxy: Option<crate::tools::shell_sandbox::SandboxEgressProxyHandle>,
}

struct ActiveLoopPipes {
    stdout_pipe: ChildPipe<tokio::process::ChildStdout>,
    stderr_pipe: ChildPipe<tokio::process::ChildStderr>,
    stdout_eof: bool,
    stderr_eof: bool,
    stdout_acc: BoundedPipeAccumulator,
    stderr_acc: BoundedPipeAccumulator,
}

struct StopOrDetachParams<'a> {
    command: &'a str,
    child: &'a mut tokio::process::Child,
    group: &'a mut ProcessGroupGuard,
    detach: bool,
    egress_proxy: &'a mut Option<crate::tools::shell_sandbox::SandboxEgressProxyHandle>,
    pipes: DetachedPipeSnapshot<'a>,
}

pub(super) struct DaemonDetachContext<'a> {
    pub(super) command: &'a str,
    pub(super) stdout_pipe: &'a mut ChildPipe<tokio::process::ChildStdout>,
    pub(super) stderr_pipe: &'a mut ChildPipe<tokio::process::ChildStderr>,
    pub(super) stdout_eof: &'a mut bool,
    pub(super) stderr_eof: &'a mut bool,
    pub(super) stdout_acc: &'a mut BoundedPipeAccumulator,
    pub(super) stderr_acc: &'a mut BoundedPipeAccumulator,
    pub(super) effective_sink: Option<&'a Arc<dyn crate::terminal::TerminalExecutionSink>>,
    pub(super) block_id_opt: Option<crate::terminal::TerminalBlockId>,
    pub(super) tool_ctx: Option<&'a crate::tool_outcome::ToolCtx>,
    pub(super) egress_proxy: Option<crate::tools::shell_sandbox::SandboxEgressProxyHandle>,
}

struct StdinLoopParams<'a> {
    command: &'a str,
    child: &'a mut tokio::process::Child,
    group: &'a mut ProcessGroupGuard,
    ctx_token: &'a crate::subagent::CancellationToken,
    started: Instant,
    timeout_dur: Duration,
    cwd: Option<&'a Path>,
    daemon: bool,
    effective_sink: Option<&'a Arc<dyn crate::terminal::TerminalExecutionSink>>,
    block_id_opt: Option<crate::terminal::TerminalBlockId>,
    tool_ctx: Option<&'a crate::tool_outcome::ToolCtx>,
    max_mem: usize,
    egress_proxy: &'a mut Option<crate::tools::shell_sandbox::SandboxEgressProxyHandle>,
}

enum StdinLoopOutcome {
    Cancelled(Value),
    Completed {
        status: std::process::ExitStatus,
        stdout_bytes: Vec<u8>,
        stderr_bytes: Vec<u8>,
        in_flight_dropped_bytes: usize,
    },
}

fn convert_child_pid(child_pid: Option<u32>) -> i32 {
    match child_pid {
        Some(pid) => match i32::try_from(pid) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(pid, error = %err, "child PID exceeds i32; using fallback 0");
                0
            }
        },
        None => 0,
    }
}

impl ShellTool {
    async fn write_stdin_line(pipe: &mut tokio::process::ChildStdin, payload: String) -> bool {
        use tokio::io::AsyncWriteExt as _;
        if payload.is_empty() {
            return false;
        }
        let mut bytes = payload.into_bytes();
        if !bytes.ends_with(b"\n") {
            bytes.push(b'\n');
        }
        if let Err(err) = pipe.write_all(&bytes).await {
            tracing::debug!(error = %err, "shell child stdin write failed");
            return false;
        }
        if let Err(err) = pipe.flush().await {
            tracing::debug!(error = %err, "shell child stdin flush failed");
            return false;
        }
        true
    }

    pub(super) fn spawn_stdin_writer_task(
        child_stdin: Option<tokio::process::ChildStdin>,
        mut stdin_rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let Some(mut pipe) = child_stdin else {
                return;
            };
            while let Some(payload) = stdin_rx.recv().await {
                if !Self::write_stdin_line(&mut pipe, payload).await {
                    return;
                }
                while let Ok(Some(extra)) =
                    tokio::time::timeout(Duration::from_millis(80), stdin_rx.recv()).await
                {
                    if !Self::write_stdin_line(&mut pipe, extra).await {
                        return;
                    }
                }
            }
        })
    }

    async fn start_sandbox_egress_proxy(
        &self,
    ) -> Result<Option<crate::tools::shell_sandbox::SandboxEgressProxyHandle>, ToolError> {
        let allowed_domains = self.current_config().network.allowed_domains;
        if !self.is_workspace_containment_enabled()
            || !matches!(self.network_containment(), NetworkContainment::Unrestricted)
            || allowed_domains.is_empty()
        {
            return Ok(None);
        }
        let policy = crate::tools::shell_sandbox::SandboxEgressPolicy::new(allowed_domains);
        crate::tools::shell_sandbox::SandboxEgressProxyHandle::start(policy)
            .await
            .map(Some)
            .map_err(|err| {
                tracing::warn!(error = %err, "Failed starting sandbox egress proxy for shell command");
                ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::Dangerous,
                    reason: format!("failed starting domain-allowlisted egress proxy: {err}"),
                }
            })
    }

    pub(super) async fn spawn_and_collect_with_stdin(
        &self,
        command: &str,
        cwd: Option<&Path>,
        timeout_dur: Duration,
        daemon: bool,
    ) -> Result<Value, ToolError> {
        let enable_stdin = !daemon;
        let tool_ctx = crate::tool_outcome::current_tool_ctx();
        let ctx_token = if let Some(ctx) = tool_ctx.as_ref() {
            ctx.token.clone()
        } else {
            tracing::debug!(
                "shell tool invoked without a ToolCtx; using a standalone cancellation token"
            );
            crate::subagent::CancellationToken::default()
        };

        if ctx_token.is_cancelled() || !self.execution_control.wait_while_paused().await {
            return Ok(crate::tool_outcome::ToolOutcome::cancelled_json_value(
                self.name().as_str(),
                "",
                0,
                crate::tool_outcome::CancelActor::User,
            ));
        }

        let max_mem = self.execution_control.max_memory_bytes();
        // Start the loopback allowlist egress proxy before preparing kernel containment so
        // Landlock/Seatbelt can deny direct TCP while allowing outbound TCP strictly to the proxy port.
        let mut egress_proxy_guard = self.start_sandbox_egress_proxy().await?;
        let egress_proxy_port = match egress_proxy_guard.as_ref() {
            Some(proxy) => {
                let Some(port) = std::num::NonZeroU16::new(proxy.local_addr().port()) else {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::Dangerous,
                        reason: "sandbox egress proxy bound ephemeral port 0".to_owned(),
                    });
                };
                Some(port)
            }
            None => None,
        };
        let (mut cmd, containment_warning) =
            self.build_tokio_command(command, cwd, max_mem, daemon, egress_proxy_port)?;
        if let Some(proxy) = egress_proxy_guard.as_ref() {
            for (k, v) in proxy.env_vars() {
                cmd.env(k, v);
            }
        }
        let started = Instant::now();
        let mut child = cmd.spawn().map_err(|e| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed to spawn shell process: {e}"),
        })?;
        let child_pid = child.id();
        self.execution_control
            .set_active_child_pid(convert_child_pid(child_pid));
        let mut group = ProcessGroupGuard::new(child_pid);
        let (effective_sink, block_id_opt) = self.begin_terminal_block_and_hook(
            tool_ctx.as_ref(),
            &ctx_token,
            command,
            cwd,
            child_pid,
        );

        let stdin_guard = if enable_stdin {
            let (stdin_tx, stdin_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
            let hint_key = tool_ctx
                .as_ref()
                .and_then(|c| c.tool_call_id.as_deref().or(c.run_id.as_deref()));
            let seq = register_active_shell_stdin(hint_key, stdin_tx);
            let writer = Self::spawn_stdin_writer_task(child.stdin.take(), stdin_rx);
            Some((seq, writer))
        } else {
            None
        };

        let outcome_res = self
            .execute_stdin_event_loop(StdinLoopParams {
                command,
                child: &mut child,
                group: &mut group,
                ctx_token: &ctx_token,
                started,
                timeout_dur,
                cwd,
                daemon,
                effective_sink: effective_sink.as_ref(),
                block_id_opt,
                tool_ctx: tool_ctx.as_ref(),
                max_mem,
                egress_proxy: &mut egress_proxy_guard,
            })
            .await;

        self.execution_control.set_active_child_pid(0);
        if let Some((seq, writer)) = stdin_guard {
            unregister_active_shell_stdin(seq);
            writer.abort();
        }
        let outcome = outcome_res?;
        let elapsed = started.elapsed();
        match outcome {
            StdinLoopOutcome::Cancelled(val) => Ok(val),
            StdinLoopOutcome::Completed {
                status,
                stdout_bytes,
                stderr_bytes,
                in_flight_dropped_bytes,
            } => {
                let output = Self::finalize_completed_block(
                    status,
                    stdout_bytes,
                    stderr_bytes,
                    effective_sink.as_ref(),
                    block_id_opt,
                    elapsed,
                    cwd,
                );
                self.handle_process_output(
                    command,
                    cwd,
                    &output,
                    elapsed,
                    containment_warning,
                    in_flight_dropped_bytes,
                )
            }
        }
    }

    fn build_cancelled_loop_outcome(
        &self,
        params: &StdinLoopParams<'_>,
        stdout_acc: &BoundedPipeAccumulator,
        stderr_acc: &BoundedPipeAccumulator,
    ) -> StdinLoopOutcome {
        let elapsed_ms = duration_to_millis(params.started.elapsed(), "shell elapsed");
        Self::finish_cancelled_block(
            params.effective_sink,
            params.block_id_opt,
            elapsed_ms,
            params.cwd,
        );
        let partial = Self::combine_partial_streams(
            stdout_acc.to_lossy_snapshot(),
            stderr_acc.to_lossy_snapshot(),
        );
        StdinLoopOutcome::Cancelled(crate::tool_outcome::ToolOutcome::cancelled_json_value(
            self.name().as_str(),
            &partial,
            elapsed_ms,
            crate::tool_outcome::CancelActor::User,
        ))
    }

    async fn execute_stdin_event_loop(
        &self,
        mut params: StdinLoopParams<'_>,
    ) -> Result<StdinLoopOutcome, ToolError> {
        let child_pid = params.child.id();
        let timeout_ms = duration_to_millis(params.timeout_dur, "shell tool timeout");
        let stdout_pipe = params.child.stdout.take();
        let stderr_pipe = params.child.stderr.take();
        let mut pipes = ActiveLoopPipes {
            stdout_eof: stdout_pipe.is_none(),
            stderr_eof: stderr_pipe.is_none(),
            stdout_pipe,
            stderr_pipe,
            stdout_acc: BoundedPipeAccumulator::new(),
            stderr_acc: BoundedPipeAccumulator::new(),
        };
        let mut stdout_buf = vec![0_u8; PIPE_READ_CHUNK_BYTES];
        let mut stderr_buf = vec![0_u8; PIPE_READ_CHUNK_BYTES];
        let mut exit_status: Option<std::process::ExitStatus> = None;

        let watchdog = Self::watchdog(
            self.execution_control.clone(),
            self.name().clone(),
            child_pid,
            params.max_mem,
        );
        tokio::pin!(watchdog);
        let timeout_sleep = tokio::time::sleep(params.timeout_dur);
        tokio::pin!(timeout_sleep);
        let mut progress_interval = tokio::time::interval(Duration::from_secs(30));
        progress_interval.tick().await;

        while !(pipes.stdout_eof && pipes.stderr_eof && exit_status.is_some()) {
            tokio::select! {
                biased;
                () = params.ctx_token.cancelled() => {
                    let detach = params.daemon;
                    Self::stop_or_detach_from_loop(&mut params, &mut pipes, detach).await;
                    return Ok(self.build_cancelled_loop_outcome(&params, &pipes.stdout_acc, &pipes.stderr_acc));
                }
                wd = &mut watchdog => {
                    let detach = params.daemon && matches!(wd, WatchdogOutcome::Cancelled);
                    Self::stop_or_detach_from_loop(&mut params, &mut pipes, detach).await;
                    return match wd {
                        WatchdogOutcome::Cancelled => Ok(self.build_cancelled_loop_outcome(&params, &pipes.stdout_acc, &pipes.stderr_acc)),
                        WatchdogOutcome::Error(err) => Err(err),
                    };
                }
                _ = progress_interval.tick() => {
                    Self::emit_progress_tick(params.started.elapsed().as_secs(), params.tool_ctx, params.effective_sink, params.block_id_opt);
                }
                () = &mut timeout_sleep => {
                    if self.execution_control.state() == crate::execution_control::ExecutionState::Paused {
                        if !params.group.pause_group() { tracing::trace!("shell pause_group skipped"); }
                        if !self.execution_control.wait_while_paused().await {
                            let detach = params.daemon;
                            Self::stop_or_detach_from_loop(&mut params, &mut pipes, detach).await;
                            return Ok(self.build_cancelled_loop_outcome(&params, &pipes.stdout_acc, &pipes.stderr_acc));
                        }
                        if !params.group.resume_group() { tracing::trace!("shell resume_group skipped"); }
                    }
                    let unpaused_elapsed = params.started.elapsed().saturating_sub(self.execution_control.paused_duration());
                    if unpaused_elapsed < params.timeout_dur {
                        timeout_sleep.as_mut().reset(tokio::time::Instant::now() + params.timeout_dur.saturating_sub(unpaused_elapsed));
                        continue;
                    }
                    tracing::warn!(command = %params.command, "Shell process timed out");
                    Self::stop_or_detach_from_loop(&mut params, &mut pipes, false).await;
                    Self::finish_cancelled_block(params.effective_sink, params.block_id_opt, timeout_ms, params.cwd);
                    return Err(ToolError::Timeout { name: self.name().clone(), timeout_ms });
                }
                read_res = Self::read_pipe_chunk(&mut pipes.stdout_pipe, &mut stdout_buf), if !pipes.stdout_eof => {
                    pipes.stdout_eof = Self::consume_pipe_chunk_result(read_res, &stdout_buf, &mut pipes.stdout_acc, false, params.effective_sink, params.block_id_opt, params.tool_ctx);
                }
                read_res = Self::read_pipe_chunk(&mut pipes.stderr_pipe, &mut stderr_buf), if !pipes.stderr_eof => {
                    pipes.stderr_eof = Self::consume_pipe_chunk_result(read_res, &stderr_buf, &mut pipes.stderr_acc, true, params.effective_sink, params.block_id_opt, params.tool_ctx);
                }
                wait_res = params.child.wait(), if exit_status.is_none() => {
                    let status = wait_res.map_err(|e| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed to wait on shell process: {e}"),
                    })?;
                    exit_status = Some(status);
                    if params.daemon {
                        let detached = params
                            .group
                            .detach_daemon()
                            .map(|(daemon_id, handle)| DetachedProcessGroup { daemon_id, handle });
                        Self::drain_daemon_pipes_after_exit(detached, DaemonDetachContext {
                            command: params.command,
                            stdout_pipe: &mut pipes.stdout_pipe,
                            stderr_pipe: &mut pipes.stderr_pipe,
                            stdout_eof: &mut pipes.stdout_eof,
                            stderr_eof: &mut pipes.stderr_eof,
                            stdout_acc: &mut pipes.stdout_acc,
                            stderr_acc: &mut pipes.stderr_acc,
                            effective_sink: params.effective_sink,
                            block_id_opt: params.block_id_opt,
                            tool_ctx: params.tool_ctx,
                            egress_proxy: params.egress_proxy.take(),
                        }).await;
                        break;
                    }
                    params.group.kill_group();
                }
            }
        }

        let status = match exit_status {
            Some(s) => s,
            None => params
                .child
                .wait()
                .await
                .map_err(|e| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed to finalize shell process: {e}"),
                })?,
        };
        let in_flight_dropped_bytes = pipes
            .stdout_acc
            .dropped_bytes()
            .saturating_add(pipes.stderr_acc.dropped_bytes());
        Ok(StdinLoopOutcome::Completed {
            status,
            stdout_bytes: pipes.stdout_acc.into_captured_bytes(),
            stderr_bytes: pipes.stderr_acc.into_captured_bytes(),
            in_flight_dropped_bytes,
        })
    }

    pub(super) async fn read_pipe_chunk<R: tokio::io::AsyncRead + Unpin>(
        pipe_opt: &mut ChildPipe<R>,
        buf: &mut [u8],
    ) -> std::io::Result<usize> {
        use tokio::io::AsyncReadExt as _;
        match pipe_opt.as_mut() {
            Some(pipe) => pipe.read(buf).await,
            None => Ok(0),
        }
    }

    pub(super) fn consume_pipe_chunk_result(
        read_res: std::io::Result<usize>,
        buf: &[u8],
        acc: &mut BoundedPipeAccumulator,
        is_stderr: bool,
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
        tool_ctx: Option<&crate::tool_outcome::ToolCtx>,
    ) -> bool {
        match read_res {
            Ok(0) => {
                Self::flush_pipe_stream(acc, is_stderr, effective_sink, block_id_opt, tool_ctx);
                true
            }
            Ok(n) => {
                if let Some(slice) = buf.get(..n) {
                    Self::record_pipe_chunk(
                        acc,
                        slice,
                        is_stderr,
                        effective_sink,
                        block_id_opt,
                        tool_ctx,
                    );
                }
                false
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => false,
            Err(err) => {
                tracing::warn!(error = %err, is_stderr, "shell pipe read failed; treating as EOF");
                Self::flush_pipe_stream(acc, is_stderr, effective_sink, block_id_opt, tool_ctx);
                true
            }
        }
    }

    async fn stop_or_detach_from_loop(
        params: &mut StdinLoopParams<'_>,
        pipes: &mut ActiveLoopPipes,
        detach: bool,
    ) {
        let out_snap = pipes.stdout_acc.to_lossy_snapshot();
        let err_snap = pipes.stderr_acc.to_lossy_snapshot();
        Self::stop_or_detach_child(StopOrDetachParams {
            command: params.command,
            child: params.child,
            group: params.group,
            detach,
            egress_proxy: params.egress_proxy,
            pipes: DetachedPipeSnapshot {
                stdout_pipe: &mut pipes.stdout_pipe,
                stderr_pipe: &mut pipes.stderr_pipe,
                stdout_eof: pipes.stdout_eof,
                stderr_eof: pipes.stderr_eof,
                stdout_initial: &out_snap,
                stderr_initial: &err_snap,
            },
        })
        .await;
    }

    async fn stop_or_detach_child(req: StopOrDetachParams<'_>) {
        if req.detach {
            let detached = req
                .group
                .detach_daemon()
                .map(|(daemon_id, handle)| DetachedProcessGroup { daemon_id, handle });
            Self::register_detached_daemon_pipes(DetachedDaemonRegistration {
                detached,
                command: req.command,
                pipes: req.pipes,
                egress_proxy: req.egress_proxy.take(),
            });
        } else {
            req.group.kill_group();
            if let Err(err) = req.child.wait().await {
                tracing::debug!(?err, "failed waiting on stopped child process");
            }
        }
    }

    fn emit_progress_tick(
        elapsed_s: u64,
        tool_ctx: Option<&crate::tool_outcome::ToolCtx>,
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
    ) {
        if let Some(ctx) = tool_ctx {
            let ev = crate::tool_outcome::ToolStreamEvent::stdout(format!(
                "[progress check: shell running for {elapsed_s}s]\n"
            ));
            if let Err(err) = ctx.sink.try_send(ev) {
                tracing::trace!(?err, "progress event skipped");
            }
        }
        if let (Some(sink), Some(b_id)) = (effective_sink, block_id_opt) {
            sink.append_chunk(
                b_id,
                &format!("[progress check: running for {elapsed_s}s]\n"),
                false,
            );
        }
    }

    pub(super) fn finalize_completed_block(
        status: std::process::ExitStatus,
        stdout_bytes: Vec<u8>,
        stderr_bytes: Vec<u8>,
        effective_sink: Option<&Arc<dyn crate::terminal::TerminalExecutionSink>>,
        block_id_opt: Option<crate::terminal::TerminalBlockId>,
        elapsed: Duration,
        cwd: Option<&Path>,
    ) -> std::process::Output {
        if let (Some(sink), Some(b_id)) = (effective_sink, block_id_opt) {
            let block_status = if status.success() {
                crate::terminal::TerminalBlockStatus::Succeeded
            } else {
                crate::terminal::TerminalBlockStatus::Failed {
                    exit_code: status.code().unwrap_or(1),
                }
            };
            sink.finish_block(
                b_id,
                block_status,
                Some(duration_to_millis(elapsed, "shell elapsed")),
                cwd.unwrap_or_else(|| Path::new(".")),
            );
        }
        std::process::Output {
            status,
            stdout: stdout_bytes,
            stderr: stderr_bytes,
        }
    }

    pub(super) async fn watchdog(
        control: crate::execution_control::ExecutionControlHandle,
        tool_name: ToolName,
        child_pid: Option<u32>,
        max_mem: usize,
    ) -> WatchdogOutcome {
        loop {
            let notified = control.notified();
            tokio::pin!(notified);
            if notified.as_mut().enable() {
                continue;
            }
            if control.is_cancelled() {
                return WatchdogOutcome::Cancelled;
            }
            if let Some(pid) = child_pid
                && let Some(rss) = crate::execution_control::sample_process_rss_bytes(pid)
                && rss > max_mem
            {
                control.kill_oom(rss);
                return WatchdogOutcome::Error(ToolError::TooLarge {
                    name: tool_name,
                    detail: format!(
                        "process rss {rss} bytes exceeded memory limit {max_mem} bytes"
                    ),
                });
            }
            tokio::select! {
                () = notified => {}
                () = tokio::time::sleep(WATCHDOG_RSS_SAMPLE_INTERVAL) => {}
            }
        }
    }

    pub(super) fn handle_process_output(
        &self,
        command: &str,
        cwd: Option<&Path>,
        output: &std::process::Output,
        elapsed: Duration,
        containment_warning: Option<ContainmentWarning>,
        in_flight_dropped_bytes: usize,
    ) -> Result<Value, ToolError> {
        let raw_stdout = String::from_utf8_lossy(&output.stdout);
        let raw_stderr = String::from_utf8_lossy(&output.stderr);
        let (stdout_truncated, was_stdout_trunc, trunc_stdout_bytes) =
            truncate_tool_result(&raw_stdout, TOOL_RESULT_MAX_BYTES);
        let (stderr_truncated, was_stderr_trunc, trunc_stderr_bytes) =
            truncate_tool_result(&raw_stderr, TOOL_RESULT_MAX_BYTES);

        let status = output.status;
        let Some(exit_code) = status.code() else {
            return self.handle_process_failure(
                status,
                &stdout_truncated,
                &stderr_truncated,
                containment_warning.as_ref(),
            );
        };
        let total_truncated = was_stdout_trunc || was_stderr_trunc || in_flight_dropped_bytes > 0;
        let total_truncated_bytes = trunc_stdout_bytes
            .saturating_add(trunc_stderr_bytes)
            .saturating_add(in_flight_dropped_bytes);
        let duration_ms = duration_to_millis(elapsed, "shell elapsed");

        let payload = super::super::visualization::ShellCommandPayload {
            command: command.to_owned(),
            cwd: cwd.map(|p| p.to_string_lossy().into_owned()),
            exit_code,
            stdout: stdout_truncated.clone(),
            stderr: stderr_truncated.clone(),
            duration_ms,
            truncated: total_truncated,
        };
        let res = ShellResult {
            command,
            exit_code,
            stdout: stdout_truncated,
            stderr: stderr_truncated,
            truncated: total_truncated,
            truncated_bytes: total_truncated_bytes,
            visualization: Some(
                super::super::visualization::ToolVisualizationPayload::ShellCommand(payload),
            ),
            containment_warning,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing shell result: {err}"),
        })
    }

    pub(super) fn handle_process_failure(
        &self,
        status: std::process::ExitStatus,
        stdout_text: &str,
        stderr_text: &str,
        containment_warning: Option<&ContainmentWarning>,
    ) -> Result<Value, ToolError> {
        let reason = if let Some(code) = status.code() {
            format!("process exited with non-zero code {code}")
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                let sig = status
                    .signal()
                    .map_or_else(|| "unknown signal".to_owned(), |s| format!("signal {s}"));
                format!("process terminated by {sig}")
            }
            #[cfg(not(unix))]
            {
                "process terminated abnormally".to_owned()
            }
        };

        let mut message = if !stderr_text.trim().is_empty() {
            format!("{reason}\nstderr: {stderr_text}")
        } else if !stdout_text.trim().is_empty() {
            format!("{reason}\nstdout: {stdout_text}")
        } else {
            reason
        };
        if let Some(warning) = containment_warning {
            message = format!("{message}\ncontainment warning: {warning:?}");
        }
        Err(ToolError::ExecutionFailed {
            name: self.name().clone(),
            message,
        })
    }
}

impl Default for ShellTool {
    fn default() -> Self {
        Self::new(AgentConfig::default())
    }
}

impl Tool for ShellTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }
    fn permission(&self) -> Permission {
        Permission::Dangerous
    }
    fn execution_affinity(&self) -> crate::tool::ExecutionAffinity {
        crate::tool::ExecutionAffinity::Backgroundable
    }
    fn timeout(&self) -> Duration {
        self.effective_default_timeout()
    }

    /// Per-call ceiling clamped to `max_timeout` (falling back to default when absent/invalid).
    fn timeout_for(&self, args: &Value) -> Duration {
        let requested = match ShellArgs::deserialize(args) {
            Ok(p) => p.timeout_secs,
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "failed to deserialize ShellArgs in timeout_for; using default_timeout"
                );
                None
            }
        };
        self.resolve_timeout(requested)
            .unwrap_or_else(|_err| self.effective_default_timeout())
    }

    fn execute<'a>(&'a self, args: &'a Value) -> ToolFuture<'a> {
        Box::pin(self.execute_async(args))
    }
    fn required_capabilities(&self) -> crate::host_capabilities::CapabilitySet {
        if self.current_config().shell.use_internal_shell {
            crate::host_capabilities::CapabilitySet::FS_WRITE
        } else {
            crate::host_capabilities::CapabilitySet::native_subprocess()
        }
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

crate::impl_rust_tool_for!(
    ShellTool,
    TOOL_NAME_SHELL,
    ShellArgs,
    crate::prompts::render_tool_shell_description()
);

#[cfg(test)]
mod bounded_pipe_tests {
    use super::*;

    #[test]
    fn test_bounded_pipe_accumulator_caps_memory_and_preserves_head_and_tail() {
        let mut acc = BoundedPipeAccumulator::new();
        let block = vec![b'A'; 256 * 1024];
        acc.push_bytes(&block);
        let mid = vec![b'M'; 2 * 1024 * 1024];
        acc.push_bytes(&mid);
        let tail_chunk = b"FINAL_TAIL_MARKER\n";
        acc.push_bytes(tail_chunk);

        let expected_total = block.len() + mid.len() + tail_chunk.len();
        let expected_dropped = expected_total - MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES;
        assert_eq!(acc.dropped_bytes(), expected_dropped);

        let captured = acc.into_captured_bytes();
        let text = String::from_utf8_lossy(&captured);
        assert!(text.starts_with("AAAA"));
        assert!(text.contains("bytes omitted in-flight"));
        assert!(text.ends_with("FINAL_TAIL_MARKER\n"));
        assert!(
            captured.len() <= MAX_IN_FLIGHT_PIPE_CAPTURE_BYTES + 128,
            "captured bytes must stay bounded near 1 MiB, got {}",
            captured.len()
        );
    }
}
