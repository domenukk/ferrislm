//! Unit and behavioral tests for detached daemon supervision, egress proxy lifetime retention,
//! and Linux Landlock egress proxy port enforcement.

#[cfg(test)]
mod tests {
    use std::{net::SocketAddr, num::NonZeroU16, time::Duration};

    use super::super::{
        AgentConfig, NetworkContainment, SessionExecutionMode, ShellTool,
        shell_tail::{DetachedDaemonRegistration, DetachedPipeSnapshot},
    };
    use crate::tools::shell_sandbox::{SandboxEgressPolicy, SandboxEgressProxyHandle};

    const ALLOWED_TEST_DOMAIN: &str = "crates.io";
    const TEST_PROXY_PORT: u16 = 41_235;
    const DAEMON_POLL_INTERVAL: Duration = Duration::from_millis(10);
    const PROXY_CLOSE_POLL_ATTEMPTS: usize = 30;
    const SKIPPED_DETACH_CMD: &str = "skipped-detach-proxy-test";
    const EMPTY_INITIAL_STREAM: &str = "";

    async fn wait_until_proxy_closed(addr: SocketAddr) -> bool {
        for _ in 0..PROXY_CLOSE_POLL_ATTEMPTS {
            match tokio::net::TcpStream::connect(addr).await {
                Ok(_stream) => tokio::time::sleep(DAEMON_POLL_INTERVAL).await,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        %addr,
                        "confirmed sandbox egress proxy listener closed"
                    );
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn test_effective_network_containment_wires_proxy_port_only_when_unrestricted() {
        let proxy_port = NonZeroU16::new(TEST_PROXY_PORT).expect("non-zero test proxy port");

        let standard_shell = ShellTool::new(AgentConfig::default())
            .with_execution_mode(SessionExecutionMode::Standard);
        assert_eq!(
            standard_shell.effective_network_containment(None),
            NetworkContainment::Unrestricted
        );
        assert_eq!(
            standard_shell.effective_network_containment(Some(proxy_port)),
            NetworkContainment::DenyTcpExceptProxy { proxy_port }
        );

        let yolo_shell =
            ShellTool::new(AgentConfig::default()).with_execution_mode(SessionExecutionMode::Yolo);
        assert_eq!(
            yolo_shell.effective_network_containment(Some(proxy_port)),
            NetworkContainment::DenyTcpExceptProxy { proxy_port }
        );

        let plan_shell = ShellTool::new(AgentConfig::default())
            .with_execution_mode(SessionExecutionMode::PlanReadOnly);
        assert_eq!(
            plan_shell.effective_network_containment(Some(proxy_port)),
            NetworkContainment::DenyTcp
        );

        let anon_shell = ShellTool::new(AgentConfig::default())
            .with_execution_mode(SessionExecutionMode::Anonymous);
        assert_eq!(
            anon_shell.effective_network_containment(Some(proxy_port)),
            NetworkContainment::DenyTcp
        );

        let explicit_deny = ShellTool::new(AgentConfig::default())
            .with_execution_mode(SessionExecutionMode::Standard)
            .with_network_containment(NetworkContainment::DenyTcp);
        assert_eq!(
            explicit_deny.effective_network_containment(Some(proxy_port)),
            NetworkContainment::DenyTcp
        );
    }

    #[tokio::test]
    async fn test_skipped_daemon_registration_shuts_down_egress_proxy_immediately() {
        let policy = SandboxEgressPolicy::new(vec![ALLOWED_TEST_DOMAIN.to_owned()]);
        let proxy = SandboxEgressProxyHandle::start(policy)
            .await
            .expect("start loopback sandbox egress proxy");
        let proxy_addr = proxy.local_addr();
        {
            let probe = tokio::net::TcpStream::connect(proxy_addr)
                .await
                .expect("egress proxy must accept connections before registration");
            assert_eq!(probe.peer_addr().expect("read probe peer addr"), proxy_addr);
        }

        let mut stdout_pipe = None;
        let mut stderr_pipe = None;
        ShellTool::register_detached_daemon_pipes(DetachedDaemonRegistration {
            detached: None,
            command: SKIPPED_DETACH_CMD,
            pipes: DetachedPipeSnapshot {
                stdout_pipe: &mut stdout_pipe,
                stderr_pipe: &mut stderr_pipe,
                stdout_eof: true,
                stderr_eof: true,
                stdout_initial: EMPTY_INITIAL_STREAM,
                stderr_initial: EMPTY_INITIAL_STREAM,
            },
            egress_proxy: Some(proxy),
        });

        assert!(
            wait_until_proxy_closed(proxy_addr).await,
            "egress proxy must shut down when detached registration is skipped"
        );
    }

    #[cfg(unix)]
    mod unix_daemon_tests {
        use std::{
            io::Write as _,
            net::SocketAddr,
            path::Path,
            sync::atomic::{AtomicU64, Ordering},
            time::Instant,
        };

        use super::{
            ALLOWED_TEST_DOMAIN, DAEMON_POLL_INTERVAL, Duration, SessionExecutionMode,
            wait_until_proxy_closed,
        };
        use crate::{
            config::AgentConfig,
            process_group::ProcessGroupHandle,
            task::TaskId,
            tool::Tool,
            tools::shell::{ShellArgs, ShellResult, ShellTool},
        };

        const DAEMON_TOOL_TIMEOUT_SECS: u64 = 30;
        const DAEMON_SYNC_TIMEOUT: Duration = Duration::from_secs(10);
        const MKFIFO_BIN: &str = "mkfifo";
        const PROXY_LINE_PREFIX: &str = "PROXY=";
        const EXPECTED_PROXY_URL_PREFIX: &str = "PROXY=http://127.0.0.1:";
        const READY_TOKEN: &str = "ready";
        const DISALLOWED_PROXY_PROBE_REQUEST: &[u8] =
            b"GET http://blocked.example/probe HTTP/1.1\r\nHost: blocked.example\r\n\r\n";
        const EXPECTED_FORBIDDEN_STATUS: &str = "HTTP/1.1 403 Forbidden";

        static NEXT_TEST_DAEMON_SEQ: AtomicU64 = AtomicU64::new(1);

        struct ScopedDaemonGuard {
            task_id: Option<TaskId>,
        }

        impl ScopedDaemonGuard {
            const fn new() -> Self {
                Self { task_id: None }
            }

            fn register(&mut self, id: TaskId) {
                self.task_id = Some(id);
            }

            fn disarm(&mut self) {
                self.task_id = None;
            }
        }

        impl Drop for ScopedDaemonGuard {
            fn drop(&mut self) {
                if let Some(ref task_id) = self.task_id {
                    let terminated = ShellTool::terminate_detached_daemon(task_id);
                    tracing::debug!(%task_id, terminated, "cleaned up test detached daemon on drop");
                }
            }
        }

        fn create_fifo(path: &Path) {
            let status = std::process::Command::new(MKFIFO_BIN)
                .arg(path)
                .status()
                .expect("invoke mkfifo for daemon handshake");
            assert!(
                status.success(),
                "mkfifo failed for {}: {status}",
                path.display()
            );
        }

        async fn signal_fifo(path: &Path, token: &'static [u8]) {
            let fifo_path = path.to_path_buf();
            let write_task = tokio::task::spawn_blocking(move || {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&fifo_path)
                    .expect("open handshake FIFO for writing");
                file.write_all(token).expect("write handshake token");
                file.flush().expect("flush handshake token");
            });
            tokio::time::timeout(DAEMON_SYNC_TIMEOUT, write_task)
                .await
                .expect("timed out waiting for detached daemon to open handshake FIFO")
                .expect("join FIFO writer task");
        }

        fn restricted_allowlist_config() -> AgentConfig {
            let mut cfg = AgentConfig::default();
            cfg.policy.dangerous = flm_config::Decision::Approve;
            cfg.shell.full_shell = false;
            cfg.shell.use_internal_shell = false;
            cfg.shell.termux_bridge_enabled = false;
            cfg.network.allowed_domains = vec![ALLOWED_TEST_DOMAIN.to_owned()];
            cfg
        }

        async fn send_disallowed_proxy_probe(addr: SocketAddr) -> String {
            use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
            let mut stream = tokio::net::TcpStream::connect(addr)
                .await
                .expect("connect to detached daemon egress proxy");
            stream
                .write_all(DISALLOWED_PROXY_PROBE_REQUEST)
                .await
                .expect("write probe request to egress proxy");
            stream
                .flush()
                .await
                .expect("flush probe request to egress proxy");
            let mut response = Vec::new();
            stream
                .read_to_end(&mut response)
                .await
                .expect("read probe response from egress proxy");
            String::from_utf8_lossy(&response).into_owned()
        }

        #[tokio::test]
        async fn test_detached_daemon_survives_post_150ms_stdout_without_sigpipe() {
            let temp = tempfile::tempdir().expect("create tempdir");
            let pid_path = temp.path().join("daemon_sigpipe.pid");
            let pid_tmp_path = temp.path().join("daemon_sigpipe.pid.tmp");
            let survived_path = temp.path().join("daemon_survived.ok");
            let survived_tmp_path = temp.path().join("daemon_survived.ok.tmp");
            let boot_ready_fifo = temp.path().join("boot_ready.fifo");
            let release_write_fifo = temp.path().join("release_write.fifo");
            let hold_exit_fifo = temp.path().join("hold_exit.fifo");
            let script_path = temp.path().join("daemon_sigpipe.py");

            create_fifo(&boot_ready_fifo);
            create_fifo(&release_write_fifo);
            create_fifo(&hold_exit_fifo);

            let mut cfg = AgentConfig::default();
            cfg.policy.dangerous = flm_config::Decision::Approve;
            cfg.shell.full_shell = true;
            let tool = ShellTool::new(cfg).with_default_cwd(temp.path().to_path_buf());
            let seq = NEXT_TEST_DAEMON_SEQ.fetch_add(1, Ordering::Relaxed);
            let unique_tag = format!("l172_e1_daemon_post_detach_{}_{seq}", std::process::id());
            let boot_marker = format!("boot_{unique_tag}");
            let expected_out = format!("out_post_detach_{unique_tag}");
            let expected_err = format!("err_post_detach_{unique_tag}");

            let py_script = format!(
                r"import os, signal, sys
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
with open({pid_tmp:?}, 'w') as fp:
    fp.write(str(os.getpid()))
os.replace({pid_tmp:?}, {pid:?})
print({boot:?}, flush=True)
with open({ready_fifo:?}, 'w') as ready:
    ready.write('ready\n')
    ready.flush()
with open({release_fifo:?}, 'r') as gate:
    gate.readline()
print({out_line:?}, flush=True)
print({err_line:?}, file=sys.stderr, flush=True)
with open({ok_tmp:?}, 'w') as okf:
    okf.write('alive\n')
os.replace({ok_tmp:?}, {ok:?})
with open({hold_fifo:?}, 'r') as hold:
    hold.read()
",
                pid_tmp = pid_tmp_path.display(),
                pid = pid_path.display(),
                boot = boot_marker,
                ready_fifo = boot_ready_fifo.display(),
                release_fifo = release_write_fifo.display(),
                out_line = expected_out,
                err_line = expected_err,
                ok_tmp = survived_tmp_path.display(),
                ok = survived_path.display(),
                hold_fifo = hold_exit_fifo.display(),
            );
            std::fs::write(&script_path, py_script).expect("write daemon test script");

            // The outer shell exits only once the backgrounded daemon has flushed its boot line
            // and signalled `boot_ready.fifo`; the daemon itself remains blocked on
            // `release_write.fifo` across the entire post-exit drain window until we release it.
            let py_cmd = format!(
                "python3 -u {} {unique_tag} & read _boot_ok < {}",
                script_path.display(),
                boot_ready_fifo.display()
            );
            let args = serde_json::to_value(ShellArgs {
                command: py_cmd,
                cwd: None,
                timeout_secs: Some(DAEMON_TOOL_TIMEOUT_SECS),
                daemon: true,
            })
            .expect("serialize ShellArgs");

            let mut cleanup = ScopedDaemonGuard::new();
            let res = tool.execute(&args).await.expect("execute detached daemon");
            let registered_task = ShellTool::find_detached_daemon_by_command(&unique_tag)
                .expect("find detached daemon");
            cleanup.register(registered_task.clone());

            let res_json = serde_json::to_string(&res).expect("serialize ShellResult JSON");
            let parsed_res: ShellResult<'_> =
                serde_json::from_str(&res_json).expect("deserialize strongly-typed ShellResult");
            assert_eq!(parsed_res.exit_code, 0);
            assert!(
                parsed_res.stdout.contains(&boot_marker),
                "initial drain window must capture boot stdout: {}",
                parsed_res.stdout
            );
            assert!(
                !parsed_res.stdout.contains(&expected_out),
                "post-detach stdout must not fire before release_write.fifo handshake: {}",
                parsed_res.stdout
            );

            let daemon_pid: u32 = std::fs::read_to_string(&pid_path)
                .expect("read daemon pid")
                .trim()
                .parse()
                .expect("parse daemon pid");
            assert!(
                ShellTool::detached_daemon_ids(true).contains(&registered_task),
                "active daemon list must contain registered task immediately after detach"
            );

            // Release the daemon strictly after `drain_daemon_pipes_after_exit` has completed and
            // handed the pipes to `DaemonRegistry`'s persistent reader threads.
            signal_fifo(&release_write_fifo, b"go\n").await;

            let deadline = Instant::now() + DAEMON_SYNC_TIMEOUT;
            let mut logs = String::new();
            while Instant::now() < deadline {
                logs = ShellTool::detached_daemon_logs(&registered_task)
                    .expect("read daemon ring logs");
                if survived_path.is_file()
                    && logs.contains(&expected_out)
                    && logs.contains(&expected_err)
                {
                    break;
                }
                tokio::time::sleep(DAEMON_POLL_INTERVAL).await;
            }

            assert!(
                survived_path.is_file(),
                "detached daemon failed to reach post-write survival marker (pid {daemon_pid})"
            );
            assert!(
                ProcessGroupHandle::is_process_alive(daemon_pid),
                "detached daemon pid {daemon_pid} died with SIGPIPE after post-detach stdout/stderr writes"
            );
            assert!(
                ShellTool::detached_daemon_ids(true).contains(&registered_task),
                "active daemon list must retain running detached daemon"
            );
            assert!(
                logs.contains(&expected_out),
                "missing post-detach stdout in combined ring: {logs}"
            );
            assert!(
                logs.contains(&expected_err),
                "missing post-detach stderr in combined ring: {logs}"
            );
            let (stdout_tail, stderr_tail) =
                ShellTool::detached_daemon_streams(&registered_task).expect("read daemon streams");
            assert!(
                stdout_tail.contains(&expected_out),
                "stdout stream ring missing post-detach output: {stdout_tail}"
            );
            assert!(
                stderr_tail.contains(&expected_err),
                "stderr stream ring missing post-detach output: {stderr_tail}"
            );
            assert!(ShellTool::terminate_detached_daemon(&registered_task));
            cleanup.disarm();
            assert!(ProcessGroupHandle::wait_until_reaped(
                daemon_pid,
                DAEMON_SYNC_TIMEOUT
            ));
        }

        #[derive(serde::Deserialize)]
        struct OwnedShellResult {
            exit_code: i32,
            stdout: String,
            #[cfg(target_os = "linux")]
            stderr: String,
            #[cfg(target_os = "linux")]
            #[serde(default)]
            containment_warning: Option<crate::tools::shell_sandbox::ContainmentWarning>,
        }

        #[tokio::test]
        async fn test_detached_daemon_retains_egress_proxy_until_terminated() {
            let temp = tempfile::tempdir().expect("create tempdir");
            let ws = temp.path().canonicalize().expect("canonicalize tempdir");
            let boot_ready_fifo = ws.join("proxy_boot_ready.fifo");
            let hold_exit_fifo = ws.join("proxy_hold_exit.fifo");
            create_fifo(&boot_ready_fifo);
            create_fifo(&hold_exit_fifo);

            let tool = ShellTool::new(restricted_allowlist_config())
                .with_execution_mode(SessionExecutionMode::Standard)
                .with_workspace_root(&ws);
            assert!(tool.is_workspace_containment_enabled());

            let seq = NEXT_TEST_DAEMON_SEQ.fetch_add(1, Ordering::Relaxed);
            let unique_tag = format!("daemon_proxy_retain_{}_{seq}", std::process::id());
            let daemon_cmd = format!(
                r#"(printf '{PROXY_LINE_PREFIX}%s\n' "$HTTP_PROXY"; printf '{READY_TOKEN}\n' > '{ready}'; read _hold < '{hold}') & # {unique_tag}
read _boot < '{ready}'"#,
                ready = boot_ready_fifo.display(),
                hold = hold_exit_fifo.display(),
            );
            let args = serde_json::to_value(ShellArgs {
                command: daemon_cmd,
                cwd: None,
                timeout_secs: Some(DAEMON_TOOL_TIMEOUT_SECS),
                daemon: true,
            })
            .expect("serialize ShellArgs");

            let mut cleanup = ScopedDaemonGuard::new();
            let res = tool.execute(&args).await.expect("execute detached daemon");
            let daemon_id = ShellTool::find_detached_daemon_by_command(&unique_tag)
                .expect("find detached daemon");
            cleanup.register(daemon_id.clone());

            let res_json = serde_json::to_string(&res).expect("serialize ShellResult JSON");
            let parsed_res: OwnedShellResult =
                serde_json::from_str(&res_json).expect("deserialize ShellResult");
            assert_eq!(parsed_res.exit_code, 0);
            assert!(
                parsed_res.stdout.contains(EXPECTED_PROXY_URL_PREFIX),
                "detached daemon must inherit loopback egress proxy env: {}",
                parsed_res.stdout
            );

            let proxy_addr = ShellTool::detached_daemon_egress_proxy_addr(&daemon_id)
                .expect("detached daemon must retain its egress proxy after tool call returns");
            let expected_line = format!("{EXPECTED_PROXY_URL_PREFIX}{}", proxy_addr.port());
            assert!(
                parsed_res.stdout.contains(&expected_line),
                "retained proxy port must match child HTTP_PROXY ({expected_line}): {}",
                parsed_res.stdout
            );

            let probe_reply = send_disallowed_proxy_probe(proxy_addr).await;
            assert!(
                probe_reply.starts_with(EXPECTED_FORBIDDEN_STATUS),
                "retained egress proxy must remain live and enforce allowlist after detach, got: {probe_reply}"
            );

            assert!(ShellTool::terminate_detached_daemon(&daemon_id));
            cleanup.disarm();
            assert_eq!(
                ShellTool::detached_daemon_egress_proxy_addr(&daemon_id),
                None,
                "terminating detached daemon must release its retained egress proxy handle"
            );
            assert!(
                wait_until_proxy_closed(proxy_addr).await,
                "detached daemon egress proxy listener must close after daemon termination"
            );
        }

        #[tokio::test]
        async fn test_detached_daemon_reaps_egress_proxy_on_natural_exit() {
            let temp = tempfile::tempdir().expect("create tempdir");
            let ws = temp.path().canonicalize().expect("canonicalize tempdir");
            let boot_ready_fifo = ws.join("proxy_natural_ready.fifo");
            let hold_exit_fifo = ws.join("proxy_natural_hold.fifo");
            create_fifo(&boot_ready_fifo);
            create_fifo(&hold_exit_fifo);

            let tool = ShellTool::new(restricted_allowlist_config())
                .with_execution_mode(SessionExecutionMode::Standard)
                .with_workspace_root(&ws);

            let seq = NEXT_TEST_DAEMON_SEQ.fetch_add(1, Ordering::Relaxed);
            let unique_tag = format!("daemon_proxy_natural_exit_{}_{seq}", std::process::id());
            let daemon_cmd = format!(
                r#"(printf '{PROXY_LINE_PREFIX}%s\n' "$HTTP_PROXY"; printf '{READY_TOKEN}\n' > '{ready}'; read _hold < '{hold}') & # {unique_tag}
read _boot < '{ready}'"#,
                ready = boot_ready_fifo.display(),
                hold = hold_exit_fifo.display(),
            );
            let args = serde_json::to_value(ShellArgs {
                command: daemon_cmd,
                cwd: None,
                timeout_secs: Some(DAEMON_TOOL_TIMEOUT_SECS),
                daemon: true,
            })
            .expect("serialize ShellArgs");

            let mut cleanup = ScopedDaemonGuard::new();
            let res = tool.execute(&args).await.expect("execute detached daemon");
            let daemon_id = ShellTool::find_detached_daemon_by_command(&unique_tag)
                .expect("find detached daemon");
            cleanup.register(daemon_id.clone());
            let res_json = serde_json::to_string(&res).expect("serialize ShellResult JSON");
            let parsed_res: OwnedShellResult =
                serde_json::from_str(&res_json).expect("deserialize ShellResult");
            assert_eq!(parsed_res.exit_code, 0);

            let proxy_addr = ShellTool::detached_daemon_egress_proxy_addr(&daemon_id)
                .expect("running detached daemon must retain egress proxy");

            // Allow the detached daemon to exit naturally without calling terminate_detached_daemon.
            signal_fifo(&hold_exit_fifo, b"exit\n").await;

            let deadline = Instant::now() + DAEMON_SYNC_TIMEOUT;
            let mut exited = false;
            while Instant::now() < deadline {
                if !ShellTool::is_detached_daemon_active(&daemon_id) {
                    exited = true;
                    break;
                }
                tokio::time::sleep(DAEMON_POLL_INTERVAL).await;
            }
            assert!(
                exited,
                "detached daemon failed to exit naturally after FIFO release"
            );
            cleanup.disarm();
            assert_eq!(
                ShellTool::detached_daemon_egress_proxy_addr(&daemon_id),
                None,
                "naturally exited daemon must not retain a live egress proxy"
            );
            assert!(
                wait_until_proxy_closed(proxy_addr).await,
                "egress proxy listener must shut down after detached daemon exits naturally"
            );
        }

        #[cfg(target_os = "linux")]
        #[tokio::test]
        async fn test_linux_landlock_allowlist_proxy_port_permits_proxy_and_blocks_direct_tcp() {
            const LOOPBACK: &str = "127.0.0.1";
            const EPHEMERAL_PORT: u16 = 0;
            const PROXY_STATUS_PREFIX: &str = "PROXY_STATUS=";
            const DIRECT_OK_MARKER: &str = "DIRECT_OK";
            const DIRECT_DENIED_MARKER: &str = "DIRECT_DENIED";

            let blocked_listener = std::net::TcpListener::bind((LOOPBACK, EPHEMERAL_PORT))
                .expect("bind unrelated loopback listener");
            let blocked_port = blocked_listener
                .local_addr()
                .expect("read unrelated listener address")
                .port();

            let temp = tempfile::tempdir().expect("create tempdir");
            let ws = temp.path().canonicalize().expect("canonicalize tempdir");
            let tool = ShellTool::new(restricted_allowlist_config())
                .with_execution_mode(SessionExecutionMode::Standard)
                .with_workspace_root(&ws);
            assert!(tool.is_workspace_containment_enabled());

            let probe_cmd = format!(
                r#"PORT="${{HTTP_PROXY##*:}}"
exec 3<>/dev/tcp/{LOOPBACK}/"$PORT"
printf 'GET http://blocked.example/probe HTTP/1.1\r\nHost: blocked.example\r\n\r\n' >&3
IFS= read -r status <&3
exec 3<&- 3>&-
printf '{PROXY_STATUS_PREFIX}%s\n' "${{status%$'\r'}}"
if (exec 4<>/dev/tcp/{LOOPBACK}/{blocked_port}) 2>/dev/null; then
  printf '{DIRECT_OK_MARKER}\n'
else
  printf '{DIRECT_DENIED_MARKER}\n'
fi"#
            );
            let args = serde_json::to_value(ShellArgs {
                command: probe_cmd,
                cwd: None,
                timeout_secs: Some(DAEMON_TOOL_TIMEOUT_SECS),
                daemon: false,
            })
            .expect("serialize ShellArgs");

            let res = tool
                .execute(&args)
                .await
                .expect("execute Landlock allowlist egress probe");
            let res_json = serde_json::to_string(&res).expect("serialize ShellResult JSON");
            let parsed_res: OwnedShellResult =
                serde_json::from_str(&res_json).expect("deserialize ShellResult");
            assert_eq!(parsed_res.exit_code, 0, "stderr: {}", parsed_res.stderr);

            let expected_proxy_line = format!("{PROXY_STATUS_PREFIX}{EXPECTED_FORBIDDEN_STATUS}");
            assert!(
                parsed_res.stdout.contains(&expected_proxy_line),
                "Landlock-confined child must reach loopback egress proxy on its allowed port; stdout={:?}, stderr={:?}",
                parsed_res.stdout,
                parsed_res.stderr
            );
            match parsed_res.containment_warning {
                None => {
                    assert!(
                        parsed_res.stdout.contains(DIRECT_DENIED_MARKER)
                            && !parsed_res.stdout.contains(DIRECT_OK_MARKER),
                        "Landlock ABI >= 4 must block direct TCP to non-proxy ports; stdout={:?}",
                        parsed_res.stdout
                    );
                }
                Some(crate::tools::shell_sandbox::ContainmentWarning::NetworkUnrestricted {
                    ..
                }) => {}
                Some(other) => panic!("unexpected containment warning: {other:?}"),
            }
            assert_eq!(
                blocked_listener
                    .local_addr()
                    .expect("listener stayed bound")
                    .port(),
                blocked_port
            );
        }
    }
}
