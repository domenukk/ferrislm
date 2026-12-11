//! Detached background daemon registry and pipe reader supervision (`L172.E.1`).

use super::{
    Arc, Duration, ShellTool,
    shell_tail::{
        ChildPipe, DaemonDetachContext, DetachedDaemonRegistration, DetachedPipeSnapshot,
        DetachedProcessGroup, PIPE_READ_CHUNK_BYTES,
    },
};
use crate::{
    log_ring::LogRingBuffer,
    process_group::{PlatformProcessTerminationStrategy, ProcessGroupHandle},
    task::TaskId,
    tools::shell_sandbox::SandboxEgressProxyHandle,
};

/// Brief drain window for immediate startup output after an outer `sh -c "... &"` exits (`P0-4`).
const DAEMON_POST_EXIT_DRAIN_WINDOW: Duration = Duration::from_millis(150);
/// Read chunk size for persistent detached daemon pipe reader threads (`L172.E.1`).
const DAEMON_PIPE_READ_CHUNK_BYTES: usize = 4096;
/// Poll sleep when a detached daemon pipe returns transient `WouldBlock` (`L172.E.1`).
#[cfg(unix)]
const DAEMON_PIPE_WOULDBLOCK_POLL: Duration = Duration::from_millis(5);
/// Maximum number of exited detached daemon entries retained in [`DaemonRegistry`] (`L172.E.1`).
const MAX_RETAINED_EXITED_DAEMONS: usize = 64;
/// Fallback daemon identifier tag when no explicit [`TaskId`] is attached.
#[cfg(unix)]
const FALLBACK_DETACHED_ID_TAG: &str = "detached";
/// Thread name prefix for detached daemon stdout reader threads.
#[cfg(unix)]
const DAEMON_STDOUT_THREAD_PREFIX: &str = "flm-daemon-out-";
/// Thread name prefix for detached daemon stderr reader threads.
#[cfg(unix)]
const DAEMON_STDERR_THREAD_PREFIX: &str = "flm-daemon-err-";
/// Loopback authority prefixes scanned from daemon output to auto-register dev-server ports.
const DAEMON_LOOPBACK_PREFIXES: [&str; 7] = [
    "http://127.0.0.1:",
    "http://localhost:",
    "http://[::1]:",
    "http://0.0.0.0:",
    "127.0.0.1:",
    "localhost:",
    "[::1]:",
];
#[cfg(target_os = "linux")]
const PROC_ROOT_DIR: &str = "/proc";
#[cfg(target_os = "linux")]
const PROC_NET_TCP: &str = "/proc/net/tcp";
#[cfg(target_os = "linux")]
const PROC_NET_TCP6: &str = "/proc/net/tcp6";
#[cfg(target_os = "linux")]
const PROC_TCP_LISTEN_STATE: &str = "0A";
#[cfg(target_os = "linux")]
const PROC_SOCKET_LINK_PREFIX: &str = "socket:[";
#[cfg(target_os = "linux")]
const PROC_SOCKET_LINK_SUFFIX: char = ']';

/// Extracts unique non-zero loopback TCP ports advertised in daemon startup/runtime log text.
#[must_use]
pub(crate) fn extract_loopback_ports_from_text(text: &str) -> Vec<u16> {
    let lower = text.to_ascii_lowercase();
    let mut ports = Vec::new();
    for prefix in DAEMON_LOOPBACK_PREFIXES {
        let mut offset = 0usize;
        while let Some(rel) = lower.get(offset..).and_then(|s| s.find(prefix)) {
            let digits_start = offset + rel + prefix.len();
            offset = digits_start;
            let Some(tail) = lower.get(digits_start..) else {
                break;
            };
            let digits_len = tail.bytes().take_while(u8::is_ascii_digit).count();
            if digits_len == 0 || digits_len > 5 {
                continue;
            }
            if let Some(next_ch) = tail.as_bytes().get(digits_len)
                && next_ch.is_ascii_alphanumeric()
            {
                continue;
            }
            if let Some(port_slice) = tail.get(..digits_len) {
                match port_slice.parse::<u16>() {
                    Ok(port) if port > 0 && !ports.contains(&port) => ports.push(port),
                    Ok(_) => {}
                    Err(err) => {
                        tracing::trace!(error = %err, port_slice, "skipped unparseable daemon loopback port");
                    }
                }
            }
        }
    }
    ports
}

fn register_detected_daemon_ports(daemon_id: Option<&TaskId>, text: &str) {
    #[cfg(feature = "tool-webview")]
    if let Some(id) = daemon_id {
        for port in extract_loopback_ports_from_text(text) {
            crate::tools::WebViewSessionRegistry::shared()
                .register_daemon_loopback_port(id.clone(), port);
        }
    }
    #[cfg(not(feature = "tool-webview"))]
    {
        tracing::trace!(
            has_daemon = daemon_id.is_some(),
            text_len = text.len(),
            "tool-webview disabled; skipping daemon loopback port registration"
        );
    }
}

#[cfg(target_os = "linux")]
fn parse_proc_net_ipv4_is_loopback_or_any(hex_ip: &str) -> bool {
    let raw_ne = match u32::from_str_radix(hex_ip, 16) {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, hex_ip, "invalid IPv4 hex in /proc/net/tcp");
            return false;
        }
    };
    let ip = std::net::Ipv4Addr::from(u32::from_be_bytes(raw_ne.to_ne_bytes()));
    ip.is_loopback() || ip.is_unspecified()
}

#[cfg(target_os = "linux")]
fn parse_proc_net_ipv6_is_loopback_or_any(hex_ip: &str) -> bool {
    if hex_ip.len() != 32 {
        return false;
    }
    let mut octets = [0_u8; 16];
    for word_idx in 0..4 {
        let start = word_idx * 8;
        let Some(chunk) = hex_ip.get(start..start + 8) else {
            return false;
        };
        let word = match u32::from_str_radix(chunk, 16) {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!(error = %err, chunk, "invalid IPv6 word in /proc/net/tcp6");
                return false;
            }
        };
        let ne_bytes = word.to_ne_bytes();
        let out_start = word_idx * 4;
        if let Some(dst) = octets.get_mut(out_start..out_start + 4) {
            dst.copy_from_slice(&ne_bytes);
        }
    }
    let ip = std::net::Ipv6Addr::from(octets);
    ip.is_loopback()
        || ip.is_unspecified()
        || ip
            .to_ipv4_mapped()
            .is_some_and(|v4| v4.is_loopback() || v4.is_unspecified())
}

#[cfg(target_os = "linux")]
fn collect_listening_socket_inodes(proc_net_path: &str, is_v6: bool, port: u16) -> Vec<u64> {
    let content = match std::fs::read_to_string(proc_net_path) {
        Ok(text) => text,
        Err(err) => {
            tracing::trace!(error = %err, path = proc_net_path, "failed reading proc net tcp table");
            return Vec::new();
        }
    };
    let mut inodes = Vec::new();
    for line in content.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let _slot = fields.next();
        let Some(local_addr) = fields.next() else {
            continue;
        };
        let _rem_addr = fields.next();
        let Some(state) = fields.next() else {
            continue;
        };
        if state != PROC_TCP_LISTEN_STATE {
            continue;
        }
        let Some((ip_hex, port_hex)) = local_addr.split_once(':') else {
            continue;
        };
        let parsed_port = match u16::from_str_radix(port_hex, 16) {
            Ok(p) => p,
            Err(err) => {
                tracing::trace!(error = %err, port_hex, "invalid port hex in proc net tcp");
                continue;
            }
        };
        if parsed_port != port {
            continue;
        }
        let ip_matches = if is_v6 {
            parse_proc_net_ipv6_is_loopback_or_any(ip_hex)
        } else {
            parse_proc_net_ipv4_is_loopback_or_any(ip_hex)
        };
        if !ip_matches {
            continue;
        }
        // Remaining fields after `st`: tx_queue:rx_queue (4), tr:tm->when (5), retrnsmt (6), uid (7), timeout (8), inode (9).
        if let Some(inode_str) = fields.nth(5) {
            match inode_str.parse::<u64>() {
                Ok(inode) if inode > 0 && !inodes.contains(&inode) => inodes.push(inode),
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, inode_str, "invalid socket inode in proc net tcp");
                }
            }
        }
    }
    inodes
}

#[cfg(target_os = "linux")]
fn pid_belongs_to_pgids(pid_dir: &std::path::Path, active_pgids: &[i32]) -> bool {
    let stat = match std::fs::read_to_string(pid_dir.join("stat")) {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!(error = %err, path = %pid_dir.display(), "proc stat vanished during scan");
            return false;
        }
    };
    let Some(rparen) = stat.rfind(')') else {
        return false;
    };
    let Some(after_comm) = stat.get(rparen + 1..) else {
        return false;
    };
    // Fields after `(comm)`: 0=state, 1=ppid, 2=pgrp.
    let Some(raw_pgid) = after_comm.split_whitespace().nth(2) else {
        return false;
    };
    match raw_pgid.parse::<i32>() {
        Ok(pgid) => active_pgids.contains(&pgid),
        Err(err) => {
            tracing::trace!(error = %err, raw_pgid, "invalid pgid in proc stat");
            false
        }
    }
}

#[cfg(target_os = "linux")]
fn pid_owns_any_socket_inode(pid_path: &std::path::Path, target_inodes: &[u64]) -> bool {
    let fds = match std::fs::read_dir(pid_path.join("fd")) {
        Ok(iter) => iter,
        Err(err) => {
            tracing::trace!(error = %err, path = %pid_path.display(), "proc fd dir unreadable");
            return false;
        }
    };
    for fd_res in fds {
        let fd_entry = match fd_res {
            Ok(entry) => entry,
            Err(err) => {
                tracing::trace!(error = %err, "proc fd entry read error");
                continue;
            }
        };
        let target = match std::fs::read_link(fd_entry.path()) {
            Ok(link) => link,
            Err(err) => {
                tracing::trace!(error = %err, "proc fd readlink ended");
                continue;
            }
        };
        let Some(link_str) = target.to_str() else {
            continue;
        };
        if let Some(inner) = link_str
            .strip_prefix(PROC_SOCKET_LINK_PREFIX)
            .and_then(|s| s.strip_suffix(PROC_SOCKET_LINK_SUFFIX))
        {
            match inner.parse::<u64>() {
                Ok(inode) if target_inodes.contains(&inode) => return true,
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(error = %err, inner, "invalid socket link inode");
                }
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn linux_pgids_listen_on_loopback_port(active_pgids: &[i32], port: u16) -> bool {
    if active_pgids.is_empty() || port == 0 {
        return false;
    }
    let mut target_inodes = collect_listening_socket_inodes(PROC_NET_TCP, false, port);
    target_inodes.extend(collect_listening_socket_inodes(PROC_NET_TCP6, true, port));
    if target_inodes.is_empty() {
        return false;
    }
    let entries = match std::fs::read_dir(PROC_ROOT_DIR) {
        Ok(iter) => iter,
        Err(err) => {
            tracing::trace!(error = %err, "failed listing /proc for daemon socket ownership");
            return false;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "proc dir entry read error");
                continue;
            }
        };
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let pid_path = entry.path();
        if pid_belongs_to_pgids(&pid_path, active_pgids)
            && pid_owns_any_socket_inode(&pid_path, &target_inodes)
        {
            return true;
        }
    }
    false
}

type SharedCombinedRing = Arc<std::sync::Mutex<LogRingBuffer>>;

fn append_combined_ring(ring: &SharedCombinedRing, bytes: &[u8]) {
    match ring.lock() {
        Ok(guard) => guard.write_bytes(bytes),
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "combined_ring mutex poisoned on write; recovering");
            poisoned.into_inner().write_bytes(bytes);
        }
    }
}

struct DetachedDaemonRecord {
    daemon_id: TaskId,
    command: String,
    handle: ProcessGroupHandle,
    stdout_ring: Arc<LogRingBuffer>,
    stderr_ring: Arc<LogRingBuffer>,
    combined_ring: SharedCombinedRing,
    egress_proxy: Option<SandboxEgressProxyHandle>,
    #[cfg(unix)]
    reader_threads: Vec<std::thread::JoinHandle<()>>,
    #[cfg(not(unix))]
    reader_tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl DetachedDaemonRecord {
    fn is_active(&self) -> bool {
        let group_alive = match self.handle.strategy() {
            PlatformProcessTerminationStrategy::UnixProcessGroup { pgid } => {
                ProcessGroupHandle::is_process_group_alive(*pgid)
            }
            PlatformProcessTerminationStrategy::WindowsJobObject { .. }
            | PlatformProcessTerminationStrategy::WebAbortController { .. } => self
                .handle
                .child_pid()
                .is_some_and(ProcessGroupHandle::is_process_alive),
        };
        #[cfg(unix)]
        let readers_alive = self.reader_threads.iter().any(|h| !h.is_finished());
        #[cfg(not(unix))]
        let readers_alive = self.reader_tasks.iter().any(|h| !h.is_finished());
        group_alive || readers_alive
    }

    fn reap_finished_readers(&mut self) -> Option<SandboxEgressProxyHandle> {
        #[cfg(unix)]
        {
            let mut active = Vec::with_capacity(self.reader_threads.len());
            for handle in self.reader_threads.drain(..) {
                if handle.is_finished() {
                    if let Err(panic_payload) = handle.join() {
                        tracing::warn!(?panic_payload, daemon_id = %self.daemon_id, "detached daemon pipe reader panicked");
                    }
                } else {
                    active.push(handle);
                }
            }
            self.reader_threads = active;
        }
        #[cfg(not(unix))]
        {
            self.reader_tasks.retain(|h| !h.is_finished());
        }
        if self.is_active() {
            None
        } else {
            self.egress_proxy.take()
        }
    }

    const fn take_egress_proxy(&mut self) -> Option<SandboxEgressProxyHandle> {
        self.egress_proxy.take()
    }
}

/// Persistent registry keeping detached daemon stdout/stderr reader threads alive (`L172.E.1`).
#[derive(Default)]
struct DaemonRegistry {
    records: std::collections::BTreeMap<String, DetachedDaemonRecord>,
    insertion_order: std::collections::VecDeque<String>,
}

impl DaemonRegistry {
    fn global() -> &'static std::sync::Mutex<Self> {
        static REGISTRY: std::sync::OnceLock<std::sync::Mutex<DaemonRegistry>> =
            std::sync::OnceLock::new();
        REGISTRY.get_or_init(|| std::sync::Mutex::new(Self::default()))
    }

    fn lock_global() -> std::sync::MutexGuard<'static, Self> {
        match Self::global().lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "DaemonRegistry mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    fn insert(&mut self, mut record: DetachedDaemonRecord) -> Vec<SandboxEgressProxyHandle> {
        let mut retired_proxies = Vec::new();
        for existing in self.records.values_mut() {
            if let Some(proxy) = existing.reap_finished_readers() {
                retired_proxies.push(proxy);
            }
        }
        if let Some(proxy) = record.reap_finished_readers() {
            retired_proxies.push(proxy);
        }
        let key = record.daemon_id.as_str().to_owned();
        match self.records.insert(key.clone(), record) {
            None => self.insertion_order.push_back(key),
            Some(mut replaced) => {
                if let Some(proxy) = replaced.take_egress_proxy() {
                    retired_proxies.push(proxy);
                }
            }
        }
        retired_proxies.extend(self.prune_exited());
        retired_proxies
    }

    fn prune_exited(&mut self) -> Vec<SandboxEgressProxyHandle> {
        let mut retired_proxies = Vec::new();
        let mut exited_keys: Vec<String> = self
            .insertion_order
            .iter()
            .filter(|k| self.records.get(*k).is_some_and(|rec| !rec.is_active()))
            .cloned()
            .collect();
        while exited_keys.len() > MAX_RETAINED_EXITED_DAEMONS {
            let oldest = exited_keys.remove(0);
            if let Some(mut removed) = self.records.remove(&oldest) {
                if let Some(proxy) = removed.reap_finished_readers() {
                    retired_proxies.push(proxy);
                }
                if let Some(proxy) = removed.take_egress_proxy() {
                    retired_proxies.push(proxy);
                }
            }
            self.insertion_order.retain(|k| k != &oldest);
        }
        retired_proxies
    }
}

#[cfg(unix)]
fn clear_nonblocking_flag(fd: std::os::fd::BorrowedFd<'_>) {
    use std::os::fd::AsRawFd as _;
    let raw_fd = fd.as_raw_fd();
    // SAFETY: `fd` is a live open pipe descriptor owned by the caller; `F_GETFL` reads flags without side effects.
    let flags = unsafe { libc::fcntl(raw_fd, libc::F_GETFL) };
    if flags >= 0 && (flags & libc::O_NONBLOCK) != 0 {
        // SAFETY: Clearing `O_NONBLOCK` restores blocking reads for the dedicated OS pipe reader thread.
        let rc = unsafe { libc::fcntl(raw_fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) };
        if rc < 0 {
            tracing::debug!(raw_fd, "failed clearing O_NONBLOCK on detached daemon pipe");
        }
    }
}

#[cfg(unix)]
fn spawn_unix_daemon_pipe_reader(
    owned_fd: std::os::fd::OwnedFd,
    thread_name: String,
    daemon_id: Option<TaskId>,
    stream_ring: Arc<LogRingBuffer>,
    combined_ring: SharedCombinedRing,
) -> Option<std::thread::JoinHandle<()>> {
    use std::{io::Read as _, os::fd::AsFd as _};
    clear_nonblocking_flag(owned_fd.as_fd());
    let mut pipe_file = std::fs::File::from(owned_fd);
    match std::thread::Builder::new()
        .name(thread_name)
        .spawn(move || {
            let mut buf = [0_u8; DAEMON_PIPE_READ_CHUNK_BYTES];
            loop {
                match pipe_file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(chunk) = buf.get(..n) {
                            stream_ring.write_bytes(chunk);
                            append_combined_ring(&combined_ring, chunk);
                            match std::str::from_utf8(chunk) {
                                Ok(text) => register_detected_daemon_ports(daemon_id.as_ref(), text),
                                Err(err) => {
                                    tracing::trace!(error = %err, "non-utf8 daemon stdout/stderr chunk skipped for port scan");
                                }
                            }
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(DAEMON_PIPE_WOULDBLOCK_POLL);
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "detached daemon pipe reader stopped");
                        break;
                    }
                }
            }
        }) {
        Ok(join_handle) => Some(join_handle),
        Err(err) => {
            tracing::warn!(error = %err, "failed to spawn detached daemon pipe reader thread");
            None
        }
    }
}

#[cfg(not(unix))]
fn spawn_async_daemon_pipe_reader<R>(
    mut reader: R,
    daemon_id: Option<TaskId>,
    stream_ring: Arc<LogRingBuffer>,
    combined_ring: SharedCombinedRing,
) -> tokio::task::JoinHandle<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    use tokio::io::AsyncReadExt as _;
    tokio::spawn(async move {
        let mut buf = [0_u8; DAEMON_PIPE_READ_CHUNK_BYTES];
        loop {
            match reader.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(chunk) = buf.get(..n) {
                        stream_ring.write_bytes(chunk);
                        append_combined_ring(&combined_ring, chunk);
                        match std::str::from_utf8(chunk) {
                            Ok(text) => {
                                register_detected_daemon_ports(daemon_id.as_ref(), text);
                            }
                            Err(err) => {
                                tracing::trace!(error = %err, "non-utf8 async daemon chunk skipped for port scan");
                            }
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    tracing::debug!(error = %err, "detached daemon async pipe reader stopped");
                    break;
                }
            }
        }
    })
}

impl ShellTool {
    pub(super) async fn drain_daemon_pipes_after_exit(
        detached: Option<DetachedProcessGroup>,
        ctx: DaemonDetachContext<'_>,
    ) {
        let DaemonDetachContext {
            command,
            stdout_pipe,
            stderr_pipe,
            stdout_eof,
            stderr_eof,
            stdout_acc,
            stderr_acc,
            effective_sink,
            block_id_opt,
            tool_ctx,
            egress_proxy,
        } = ctx;
        let mut stdout_buf = vec![0_u8; PIPE_READ_CHUNK_BYTES];
        let mut stderr_buf = vec![0_u8; PIPE_READ_CHUNK_BYTES];
        let drain_sleep = tokio::time::sleep(DAEMON_POST_EXIT_DRAIN_WINDOW);
        tokio::pin!(drain_sleep);
        while !(*stdout_eof && *stderr_eof) {
            tokio::select! {
                biased;
                () = &mut drain_sleep => break,
                read_res = Self::read_pipe_chunk(stdout_pipe, &mut stdout_buf), if !*stdout_eof => {
                    *stdout_eof = Self::consume_pipe_chunk_result(
                        read_res,
                        &stdout_buf,
                        stdout_acc,
                        false,
                        effective_sink,
                        block_id_opt,
                        tool_ctx,
                    );
                }
                read_res = Self::read_pipe_chunk(stderr_pipe, &mut stderr_buf), if !*stderr_eof => {
                    *stderr_eof = Self::consume_pipe_chunk_result(
                        read_res,
                        &stderr_buf,
                        stderr_acc,
                        true,
                        effective_sink,
                        block_id_opt,
                        tool_ctx,
                    );
                }
            }
        }
        let stdout_snap = stdout_acc.to_lossy_snapshot();
        let stderr_snap = stderr_acc.to_lossy_snapshot();
        Self::register_detached_daemon_pipes(DetachedDaemonRegistration {
            detached,
            command,
            pipes: DetachedPipeSnapshot {
                stdout_pipe,
                stderr_pipe,
                stdout_eof: *stdout_eof,
                stderr_eof: *stderr_eof,
                stdout_initial: &stdout_snap,
                stderr_initial: &stderr_snap,
            },
            egress_proxy,
        });
    }

    fn seed_daemon_ring(
        initial: &str,
        stream_ring: &LogRingBuffer,
        combined_ring: &SharedCombinedRing,
    ) {
        if !initial.is_empty() {
            stream_ring.write_bytes(initial.as_bytes());
            append_combined_ring(combined_ring, initial.as_bytes());
            if !initial.ends_with('\n') {
                stream_ring.write_bytes(b"\n");
                append_combined_ring(combined_ring, b"\n");
            }
        }
    }

    const fn take_detached_pipe<R>(eof: bool, pipe_opt: &mut ChildPipe<R>) -> Option<R> {
        if eof {
            return None;
        }
        pipe_opt.take()
    }

    pub(super) fn register_detached_daemon_pipes(registration: DetachedDaemonRegistration<'_>) {
        let DetachedDaemonRegistration {
            detached,
            command,
            pipes:
                DetachedPipeSnapshot {
                    stdout_pipe,
                    stderr_pipe,
                    stdout_eof,
                    stderr_eof,
                    stdout_initial,
                    stderr_initial,
                },
            egress_proxy,
        } = registration;

        let stdout_ring = Arc::new(LogRingBuffer::new());
        let stderr_ring = Arc::new(LogRingBuffer::new());
        let combined_ring: SharedCombinedRing =
            Arc::new(std::sync::Mutex::new(LogRingBuffer::new()));
        Self::seed_daemon_ring(stdout_initial, &stdout_ring, &combined_ring);
        Self::seed_daemon_ring(stderr_initial, &stderr_ring, &combined_ring);

        let daemon_id_opt = detached.as_ref().map(|d| d.daemon_id.clone());
        register_detected_daemon_ports(daemon_id_opt.as_ref(), stdout_initial);
        register_detected_daemon_ports(daemon_id_opt.as_ref(), stderr_initial);

        #[cfg(unix)]
        let id_tag = detached.as_ref().map_or_else(
            || FALLBACK_DETACHED_ID_TAG.to_owned(),
            |d| d.daemon_id.as_str().to_owned(),
        );

        #[cfg(unix)]
        let mut reader_threads = Vec::new();
        #[cfg(not(unix))]
        let mut reader_tasks = Vec::new();

        if let Some(child_stdout) = Self::take_detached_pipe(stdout_eof, stdout_pipe) {
            #[cfg(unix)]
            match child_stdout.into_owned_fd() {
                Ok(fd) => {
                    let name = format!("{DAEMON_STDOUT_THREAD_PREFIX}{id_tag}");
                    if let Some(t_out) = spawn_unix_daemon_pipe_reader(
                        fd,
                        name,
                        daemon_id_opt.clone(),
                        Arc::clone(&stdout_ring),
                        Arc::clone(&combined_ring),
                    ) {
                        reader_threads.push(t_out);
                    }
                }
                Err(err) => tracing::warn!(error = %err, "failed detaching daemon ChildStdout fd"),
            }
            #[cfg(not(unix))]
            reader_tasks.push(spawn_async_daemon_pipe_reader(
                child_stdout,
                daemon_id_opt.clone(),
                Arc::clone(&stdout_ring),
                Arc::clone(&combined_ring),
            ));
        }

        if let Some(child_stderr) = Self::take_detached_pipe(stderr_eof, stderr_pipe) {
            #[cfg(unix)]
            match child_stderr.into_owned_fd() {
                Ok(fd) => {
                    let name = format!("{DAEMON_STDERR_THREAD_PREFIX}{id_tag}");
                    if let Some(t_err) = spawn_unix_daemon_pipe_reader(
                        fd,
                        name,
                        daemon_id_opt,
                        Arc::clone(&stderr_ring),
                        Arc::clone(&combined_ring),
                    ) {
                        reader_threads.push(t_err);
                    }
                }
                Err(err) => tracing::warn!(error = %err, "failed detaching daemon ChildStderr fd"),
            }
            #[cfg(not(unix))]
            reader_tasks.push(spawn_async_daemon_pipe_reader(
                child_stderr,
                daemon_id_opt,
                Arc::clone(&stderr_ring),
                Arc::clone(&combined_ring),
            ));
        }

        if let Some(DetachedProcessGroup { daemon_id, handle }) = detached {
            tracing::debug!(
                %daemon_id,
                has_egress_proxy = egress_proxy.is_some(),
                "registered detached daemon pipe readers in DaemonRegistry"
            );
            let retired_proxies = DaemonRegistry::lock_global().insert(DetachedDaemonRecord {
                daemon_id,
                command: command.to_owned(),
                handle,
                stdout_ring,
                stderr_ring,
                combined_ring,
                egress_proxy,
                #[cfg(unix)]
                reader_threads,
                #[cfg(not(unix))]
                reader_tasks,
            });
            for proxy in retired_proxies {
                proxy.shutdown();
            }
        } else if let Some(proxy) = egress_proxy {
            tracing::debug!(
                proxy_addr = %proxy.local_addr(),
                "detached daemon registration skipped; shutting down egress proxy"
            );
            proxy.shutdown();
        }
    }

    /// Returns detached daemon task identifiers registered in `DaemonRegistry`, filtered by `active_only` (`L172.E.1`).
    #[must_use]
    pub fn detached_daemon_ids(active_only: bool) -> Vec<TaskId> {
        let guard = DaemonRegistry::lock_global();
        guard
            .insertion_order
            .iter()
            .filter_map(|k| guard.records.get(k))
            .filter(|rec| !active_only || rec.is_active())
            .map(|rec| rec.daemon_id.clone())
            .collect()
    }

    /// Finds the most recently detached daemon whose command string contains `command_substr` (`L172.E.1`).
    #[must_use]
    pub fn find_detached_daemon_by_command(command_substr: &str) -> Option<TaskId> {
        let guard = DaemonRegistry::lock_global();
        guard
            .insertion_order
            .iter()
            .rev()
            .filter_map(|k| guard.records.get(k))
            .find(|rec| rec.command.contains(command_substr))
            .map(|rec| rec.daemon_id.clone())
    }

    /// Returns the bounded recent combined log tail (`<= 64 KiB`) captured for detached daemon `daemon_id` (`L172.E.1`).
    #[must_use]
    pub fn detached_daemon_logs(daemon_id: &TaskId) -> Option<String> {
        DaemonRegistry::lock_global()
            .records
            .get(daemon_id.as_str())
            .map(|rec| match rec.combined_ring.lock() {
                Ok(g) => g.latest_tail(),
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "combined_ring mutex poisoned on read; recovering");
                    poisoned.into_inner().latest_tail()
                }
            })
    }

    /// Returns `(stdout_tail, stderr_tail)` from the bounded per-daemon ring buffers (`L172.E.1`).
    #[must_use]
    pub fn detached_daemon_streams(daemon_id: &TaskId) -> Option<(String, String)> {
        DaemonRegistry::lock_global()
            .records
            .get(daemon_id.as_str())
            .map(|rec| (rec.stdout_ring.latest_tail(), rec.stderr_ring.latest_tail()))
    }

    /// Returns `true` when `daemon_id` refers to a currently running detached daemon.
    ///
    /// If the daemon has exited, any retained loopback egress proxy is shut down immediately.
    #[must_use]
    pub fn is_detached_daemon_active(daemon_id: &TaskId) -> bool {
        let mut retired_proxy = None;
        let active = {
            let mut guard = DaemonRegistry::lock_global();
            guard
                .records
                .get_mut(daemon_id.as_str())
                .is_some_and(|rec| {
                    let running = rec.is_active();
                    if !running {
                        retired_proxy = rec
                            .reap_finished_readers()
                            .or_else(|| rec.take_egress_proxy());
                    }
                    running
                })
        };
        if let Some(proxy) = retired_proxy {
            proxy.shutdown();
        }
        active
    }

    /// Returns the bound loopback socket address of the detached daemon's active egress proxy, if any.
    #[must_use]
    pub fn detached_daemon_egress_proxy_addr(daemon_id: &TaskId) -> Option<std::net::SocketAddr> {
        let mut retired_proxy = None;
        let addr = {
            let mut guard = DaemonRegistry::lock_global();
            guard.records.get_mut(daemon_id.as_str()).and_then(|rec| {
                if !rec.is_active() {
                    retired_proxy = rec
                        .reap_finished_readers()
                        .or_else(|| rec.take_egress_proxy());
                    return None;
                }
                rec.egress_proxy
                    .as_ref()
                    .map(SandboxEgressProxyHandle::local_addr)
            })
        };
        if let Some(proxy) = retired_proxy {
            proxy.shutdown();
        }
        addr
    }

    /// Returns `true` when an active detached daemon spawned via `shell(daemon: true)` owns a
    /// listening loopback TCP socket on `port` (or advertised `port` in its live startup logs).
    #[must_use]
    pub fn has_active_daemon_listening_on_loopback_port(port: u16) -> bool {
        if port == 0 {
            return false;
        }
        let (log_matched, active_pgids) = {
            let guard = DaemonRegistry::lock_global();
            let mut matched = false;
            let mut pgids = Vec::new();
            for rec in guard.records.values() {
                if !rec.is_active() {
                    continue;
                }
                let combined_tail = match rec.combined_ring.lock() {
                    Ok(g) => g.latest_tail(),
                    Err(poisoned) => poisoned.into_inner().latest_tail(),
                };
                if extract_loopback_ports_from_text(&combined_tail).contains(&port) {
                    matched = true;
                    break;
                }
                if let PlatformProcessTerminationStrategy::UnixProcessGroup { pgid } =
                    rec.handle.strategy()
                    && *pgid > 0
                {
                    pgids.push(*pgid);
                }
            }
            drop(guard);
            (matched, pgids)
        };
        if log_matched {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            linux_pgids_listen_on_loopback_port(&active_pgids, port)
        }
        #[cfg(not(target_os = "linux"))]
        {
            tracing::trace!(
                active_pgid_count = active_pgids.len(),
                port,
                "proc socket ownership probe unavailable on non-Linux target"
            );
            false
        }
    }

    /// Terminates a detached daemon process group, shuts down any retained egress proxy,
    /// and reaps finished pipe reader threads (`L172.E.1`).
    #[must_use]
    pub fn terminate_detached_daemon(daemon_id: &TaskId) -> bool {
        #[cfg(feature = "tool-webview")]
        crate::tools::WebViewSessionRegistry::shared().unregister_daemon_loopback_ports(daemon_id);
        crate::ownership::TaskOwnershipTree::global().cancel_cascade(daemon_id);
        let handle_opt = DaemonRegistry::lock_global()
            .records
            .get(daemon_id.as_str())
            .map(|rec| rec.handle.clone());
        let Some(handle) = handle_opt else {
            return false;
        };
        let terminated = handle.terminate_group();
        let retired_proxy = {
            let mut guard = DaemonRegistry::lock_global();
            guard.records.get_mut(daemon_id.as_str()).and_then(|rec| {
                let reaped = rec.reap_finished_readers();
                let taken = rec.take_egress_proxy();
                taken.or(reaped)
            })
        };
        if let Some(proxy) = retired_proxy {
            proxy.shutdown();
        }
        terminated || handle.is_terminated()
    }
}
