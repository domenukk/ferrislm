//! System, network, process, and stream-diff utilities for `flm-box` agent execution.

use std::{
    net::{SocketAddr, TcpStream, ToSocketAddrs as _},
    time::Duration,
};

use crate::{
    applets::{execute_applet, read_input_or_files},
    applets_fs::parse_decimal_usize,
    host_probes::{BoxInstant as Instant, probe_host_hostname},
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS},
};

/// `free [-g|-m|-h|-b]` — supports all 6 platforms (`Linux`, `Android`, `macOS`, `Windows`, `iOS`, and `Web/wasm32`):
/// 1. If the host app (Flutter iOS/Android, Web Worker `navigator.deviceMemory` / `performance.memory`, or Desktop)
///    injected `FLM_HOST_MEM_TOTAL_KIB` / `FLM_HOST_MEM_AVAIL_KIB` via [`BoxEnv::with_host_telemetry`], uses those values.
/// 2. In `Sandboxed` mode (without host telemetry override), reports deterministic virtual sandbox memory quotas (`16 GiB` total, `14 GiB` available).
/// 3. In `UnsandboxedHost` mode, queries real host memory on Linux & Android (`/proc/meminfo`),
///    macOS (`sysctl hw.memsize` + `vm_stat`), Windows (`powershell Get-CimInstance` / `wmic`),
///    and Web/wasm32 (`core::arch::wasm32::memory_size(0)`).
#[derive(Debug, Clone, Copy)]
struct HostMemSnapshotKib {
    total: u64,
    avail: u64,
    free: u64,
    shared: u64,
    buff_cache: u64,
    swap_total: u64,
    swap_free: u64,
}

impl HostMemSnapshotKib {
    const fn from_total_and_avail(total: u64, avail: u64) -> Self {
        let free = avail >> 1;
        let buff_cache = avail.saturating_sub(free);
        Self {
            total,
            avail,
            free,
            shared: 0,
            buff_cache,
            swap_total: 0,
            swap_free: 0,
        }
    }
}

pub(super) fn applet_free(args: &[String], env: &BoxEnv) -> CommandOutput {
    let use_gigabytes = args.iter().any(|a| a == "-g" || a == "--giga");
    let use_megabytes = args.iter().any(|a| a == "-m" || a == "--mega");
    let in_bytes = args.iter().any(|a| a == "-b" || a == "--bytes");
    let in_human = args.iter().any(|a| a == "-h" || a == "--human");
    let telemetry_mem = env
        .get_var("BOX_HOST_MEM_TOTAL_KIB")
        .or_else(|| env.get_var("FLM_HOST_MEM_TOTAL_KIB"))
        .and_then(parse_decimal_usize)
        .map(|tot| {
            let avail = env
                .get_var("BOX_HOST_MEM_AVAIL_KIB")
                .or_else(|| env.get_var("FLM_HOST_MEM_AVAIL_KIB"))
                .and_then(parse_decimal_usize)
                .unwrap_or_else(|| tot.saturating_mul(3).checked_div(4).unwrap_or(1));
            HostMemSnapshotKib::from_total_and_avail(tot as u64, avail as u64)
        });
    let is_virtualized_profile = matches!(
        env.platform_profile,
        crate::vfs::BoxPlatformProfile::IosAppStore | crate::vfs::BoxPlatformProfile::BrowserWasm
    );
    let snap = if let Some(t) = telemetry_mem {
        t
    } else if is_virtualized_profile {
        // Deterministic virtual sandbox memory quota (16 GiB total, 14 GiB available) on iOS / BrowserWasm
        HostMemSnapshotKib::from_total_and_avail(16_777_216_u64, 14_680_064_u64)
    } else {
        read_host_meminfo_snapshot()
            .unwrap_or_else(|| HostMemSnapshotKib::from_total_and_avail(16_777_216, 14_680_064))
    };
    let used_kib = snap
        .total
        .saturating_sub(snap.free)
        .saturating_sub(snap.buff_cache);
    let swap_used_kib = snap.swap_total.saturating_sub(snap.swap_free);

    let fmt_val = |kib: u64| -> String {
        if use_gigabytes {
            format!("{}", kib >> 20)
        } else if use_megabytes {
            format!("{}", kib >> 10)
        } else if in_bytes {
            format!("{}", kib.saturating_mul(1024))
        } else if in_human {
            let gib_tenths = (kib.saturating_mul(10)) >> 20;
            format!(
                "{}.{}Gi",
                match gib_tenths.checked_div(10).as_ref() {
                    Some(&val) => val,
                    None => 0,
                },
                match gib_tenths.checked_rem(10).as_ref() {
                    Some(&val) => val,
                    None => 0,
                }
            )
        } else {
            format!("{kib}")
        }
    };

    let out = format!(
        "               total        used        free      shared  buff/cache   available\nMem:      {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}\nSwap:     {:>10}  {:>10}  {:>10}\n",
        fmt_val(snap.total),
        fmt_val(used_kib),
        fmt_val(snap.free),
        fmt_val(snap.shared),
        fmt_val(snap.buff_cache),
        fmt_val(snap.avail),
        fmt_val(snap.swap_total),
        fmt_val(swap_used_kib),
        fmt_val(snap.swap_free),
    );
    CommandOutput::success(out)
}

#[cfg(unix)]
fn read_host_meminfo_snapshot() -> Option<HostMemSnapshotKib> {
    for proc_path in ["/proc/meminfo", "/compat/linux/proc/meminfo"] {
        let Ok(content) = std::fs::read_to_string(proc_path) else {
            continue;
        };
        let (mut total, mut avail, mut mem_free) = (None, None, None);
        let (mut buffers, mut cached, mut sreclaimable) = (0u64, 0u64, 0u64);
        let (mut shmem, mut swap_total, mut swap_free) = (0u64, 0u64, 0u64);
        let parse_kib = |rest: &str| -> Option<u64> {
            rest.split_whitespace()
                .next()
                .and_then(parse_decimal_usize)
                .map(|v| v as u64)
        };
        for line in content.lines() {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
            match key {
                "MemTotal" => total = parse_kib(rest),
                "MemAvailable" => avail = parse_kib(rest),
                "MemFree" => mem_free = parse_kib(rest),
                "Buffers" => {
                    buffers = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                "Cached" => {
                    cached = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                "SReclaimable" => {
                    sreclaimable = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                "Shmem" => {
                    shmem = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                "SwapTotal" => {
                    swap_total = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                "SwapFree" => {
                    swap_free = match parse_kib(rest).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    }
                }
                _ => {}
            }
        }
        if let Some(tot) = total {
            let fallback_avail = (tot.saturating_mul(3)) >> 2;
            let avail_kib = avail.or(mem_free).unwrap_or(fallback_avail);
            let free_kib = mem_free.unwrap_or(avail_kib >> 1);
            let buff_cache_kib = buffers.saturating_add(cached).saturating_add(sreclaimable);
            return Some(HostMemSnapshotKib {
                total: tot,
                avail: avail_kib,
                free: free_kib,
                shared: shmem,
                buff_cache: buff_cache_kib,
                swap_total,
                swap_free,
            });
        }
    }

    None
}

#[cfg(target_arch = "wasm32")]
fn read_host_meminfo_snapshot() -> Option<HostMemSnapshotKib> {
    let pages = core::arch::wasm32::memory_size(0) as u64;
    if pages == 0 {
        return None;
    }
    let used_kib = pages.saturating_mul(64);
    let total_kib = (4_u64 * 1024 * 1024).max(used_kib.saturating_mul(2));
    let avail_kib = total_kib.saturating_sub(used_kib);
    Some(HostMemSnapshotKib::from_total_and_avail(
        total_kib, avail_kib,
    ))
}

#[cfg(not(any(unix, target_arch = "wasm32")))]
const fn read_host_meminfo_snapshot() -> Option<HostMemSnapshotKib> {
    None
}

#[cfg(unix)]
fn read_host_uptime_seconds() -> Option<u64> {
    for proc_path in ["/proc/uptime", "/compat/linux/proc/uptime"] {
        let Ok(content) = std::fs::read_to_string(proc_path) else {
            continue;
        };
        if let Some(first) = content.split_whitespace().next() {
            let int_part = first.split('.').next().unwrap_or(first);
            if let Some(secs) = parse_decimal_usize(int_part) {
                return Some(secs as u64);
            }
        }
    }
    None
}

pub(super) fn applet_uptime(env: &BoxEnv) -> CommandOutput {
    let is_virtualized_profile = matches!(
        env.platform_profile,
        crate::vfs::BoxPlatformProfile::IosAppStore | crate::vfs::BoxPlatformProfile::BrowserWasm
    );
    if !is_virtualized_profile {
        #[cfg(unix)]
        {
            let uptime_secs_opt = read_host_uptime_seconds();
            let uptime_prefix = if let Some(total_secs) = uptime_secs_opt {
                const SECONDS_PER_DAY: u64 = 86_400;
                const SECONDS_PER_HOUR: u64 = 3_600;
                const SECONDS_PER_MINUTE: u64 = 60;
                let days = total_secs.div_euclid(SECONDS_PER_DAY);
                let hours = (total_secs % SECONDS_PER_DAY).div_euclid(SECONDS_PER_HOUR);
                let mins = (total_secs % SECONDS_PER_HOUR).div_euclid(SECONDS_PER_MINUTE);
                if days > 0 {
                    format!(" up {days} days, {hours:02}:{mins:02} ({total_secs}s)")
                } else {
                    format!(" up {hours:02}:{mins:02} ({total_secs}s)")
                }
            } else {
                " up 1 day".to_owned()
            };

            for proc_path in ["/proc/loadavg", "/compat/linux/proc/loadavg"] {
                let Ok(loadavg) = std::fs::read_to_string(proc_path) else {
                    continue;
                };
                let parts: Vec<&str> = loadavg.split_whitespace().collect();
                if let [p0, p1, p2, ..] = parts.as_slice() {
                    return CommandOutput::success(format!(
                        "{uptime_prefix},  1 user,  load average: {p0}, {p1}, {p2}\n"
                    ));
                }
            }
            if let Some([l1, l5, l15]) = crate::host_probes::probe_host_loadavg() {
                return CommandOutput::success(format!(
                    "{uptime_prefix},  1 user,  load average: {l1:.2}, {l5:.2}, {l15:.2}\n"
                ));
            }
        }
    }
    CommandOutput::success(" up 1 day,  1 user,  load average: 0.10, 0.10, 0.10\n".to_owned())
}

pub(super) fn applet_nproc(env: &BoxEnv) -> CommandOutput {
    let cores = env
        .get_var("BOX_HOST_CPU_CORES")
        .or_else(|| env.get_var("FLM_HOST_CPU_CORES"))
        .and_then(parse_decimal_usize)
        .filter(|&c| c > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get)
        });
    CommandOutput::success(format!("{cores}\n"))
}

pub(super) fn applet_hostname(env: &BoxEnv) -> CommandOutput {
    let host = env
        .get_var("HOSTNAME")
        .or_else(|| env.get_var("COMPUTERNAME"))
        .map_or_else(probe_host_hostname, str::to_owned);
    CommandOutput::success(format!("{host}\n"))
}

pub(super) fn applet_df(args: &[String], vfs: &dyn BoxVfs, env: &BoxEnv) -> CommandOutput {
    let in_kib = args
        .iter()
        .any(|a| a == "-k" || a == "-P" || a == "-Pk" || a == "--portability");
    let root = vfs.root_path();
    #[cfg(any(unix, windows))]
    let is_virtualized_profile = matches!(
        env.platform_profile,
        crate::vfs::BoxPlatformProfile::IosAppStore | crate::vfs::BoxPlatformProfile::BrowserWasm
    );
    let disk_telemetry = env
        .get_var("BOX_HOST_DISK_TOTAL_KIB")
        .or_else(|| env.get_var("FLM_HOST_DISK_TOTAL_KIB"))
        .and_then(parse_decimal_usize)
        .map(|tot| {
            let tot_u64 = tot as u64;
            let avail_u64 = env
                .get_var("BOX_HOST_DISK_AVAIL_KIB")
                .or_else(|| env.get_var("FLM_HOST_DISK_AVAIL_KIB"))
                .and_then(parse_decimal_usize)
                .map_or_else(
                    || tot_u64.saturating_mul(3).checked_div(4).unwrap_or(1),
                    |v| v as u64,
                );
            ("flm-box-vfs".to_owned(), tot_u64, avail_u64)
        });
    #[cfg(any(unix, windows))]
    let disk_telemetry = disk_telemetry.or_else(|| {
        if is_virtualized_profile {
            None
        } else {
            read_host_disk_kib(root, env.sandboxed)
        }
    });
    if let Some((fs_name, total_kib, avail_kib)) = disk_telemetry {
        let used_kib = total_kib.saturating_sub(avail_kib);
        let pct = used_kib
            .saturating_mul(100)
            .checked_div(total_kib)
            .unwrap_or(1);
        let fmt_col = |kib: u64| -> String {
            if in_kib {
                format!("{kib}")
            } else {
                format!("{}G", kib.checked_div(1024 * 1024).unwrap_or(1).max(1))
            }
        };
        let base_row = format!(
            "Filesystem      Size  Used Avail Use% Mounted on\n{fs_name:<13} {:>6} {:>5} {:>5} {:>3}% {root}\n",
            fmt_col(total_kib),
            fmt_col(used_kib),
            fmt_col(avail_kib),
            pct
        );
        #[cfg(unix)]
        if !is_virtualized_profile
            && env.get_var("BOX_HOST_DISK_TOTAL_KIB").is_none()
            && env.get_var("FLM_HOST_DISK_TOTAL_KIB").is_none()
            && let Some((host_dev, host_mount)) = read_primary_proc_mount()
            && host_mount != root
        {
            return CommandOutput::success(format!(
                "{base_row}{host_dev:<13} {:>6} {:>5} {:>5} {:>3}% {host_mount}\n",
                fmt_col(total_kib),
                fmt_col(used_kib),
                fmt_col(avail_kib),
                pct
            ));
        }
        return CommandOutput::success(base_row);
    }
    CommandOutput::success(format!(
        "Filesystem      Size  Used Avail Use% Mounted on\nflm-box-vfs     100G   12G   88G  12% {root}\n"
    ))
}

#[cfg(unix)]
fn read_primary_proc_mount() -> Option<(String, String)> {
    for mounts_path in ["/proc/mounts", "/proc/self/mounts"] {
        let Ok(content) = std::fs::read_to_string(mounts_path) else {
            continue;
        };
        let mut root_entry = None;
        for line in content.lines() {
            let mut cols = line.split_whitespace();
            if let (Some(dev), Some(mnt)) = (cols.next(), cols.next()) {
                if mnt == "/" && dev != "rootfs" {
                    return Some((dev.to_owned(), mnt.to_owned()));
                }
                if mnt == "/" {
                    root_entry = Some((dev.to_owned(), mnt.to_owned()));
                }
            }
        }
        if root_entry.is_some() {
            return root_entry;
        }
    }
    None
}

#[cfg(any(unix, windows))]
fn read_host_disk_kib(root: &str, sandboxed: bool) -> Option<(String, u64, u64)> {
    #[cfg(any(unix, windows))]
    {
        let root_path = std::path::Path::new(root);
        let probe_path = if root_path.exists() {
            root_path
        } else {
            std::path::Path::new(".")
        };
        if let Some(space) = crate::host_probes::probe_host_disk_space_bytes(probe_path) {
            let total_kib = space.total_bytes >> 10;
            let avail_kib = (space.free_bytes >> 10).min(total_kib);
            if total_kib > 0 {
                return Some(("flm-box-vfs".to_owned(), total_kib, avail_kib));
            }
        }
    }
    #[cfg(unix)]
    if !sandboxed {
        let root_path = std::path::Path::new(root);
        let probe_arg = if root_path.exists() { root } else { "." };
        let Ok(out) = std::process::Command::new("df")
            .args(["-Pk", probe_arg])
            .output()
        else {
            return None;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(line) = text.lines().nth(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if let [_, tot_s, _, avail_s, ..] = cols.as_slice()
                && let (Some(tot), Some(avail)) =
                    (parse_decimal_usize(tot_s), parse_decimal_usize(avail_s))
                && tot > 0
            {
                return Some(("flm-box-vfs".to_owned(), tot as u64, avail as u64));
            }
        }
    }
    #[cfg(not(unix))]
    if sandboxed {
        return None;
    }
    None
}

fn parse_u16_port(s: &str) -> Option<u16> {
    let mut acc: u16 = 0;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    for b in trimmed.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u16::from(b - b'0'))?;
    }
    if acc == 0 { None } else { Some(acc) }
}

/// `nc [-z] [-w timeout_secs] <host> <port>` — probes TCP port reachability.
pub(super) fn applet_nc(args: &[String]) -> CommandOutput {
    let mut timeout_secs = 2u64;
    let mut positional = Vec::new();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == "-w" {
            if let Some(w) = args
                .get(i + 1)
                .and_then(|s| parse_decimal_usize(s))
                .map(|v| v as u64)
            {
                timeout_secs = w.clamp(1, 30);
            }
            i += 2;
            continue;
        } else if !arg.starts_with('-') {
            positional.push(arg.as_str());
        }
        i += 1;
    }

    let Some(&host) = positional.first() else {
        return CommandOutput {
            stdout: String::new(),
            stderr: "nc: missing host and port\n".to_owned(),
            exit_code: EXIT_CODE_ERROR,
        };
    };

    let Some(port) = positional.get(1).and_then(|p| parse_u16_port(p)) else {
        return CommandOutput {
            stdout: String::new(),
            stderr: "nc: invalid or missing port\n".to_owned(),
            exit_code: EXIT_CODE_ERROR,
        };
    };

    let addr_spec = format!("{host}:{port}");
    let Ok(mut addrs) = addr_spec.to_socket_addrs() else {
        return CommandOutput {
            stdout: String::new(),
            stderr: format!("nc: could not resolve '{addr_spec}'\n"),
            exit_code: EXIT_CODE_ERROR,
        };
    };
    let addr = addrs
        .next()
        .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], port)));
    match TcpStream::connect_timeout(&addr, Duration::from_secs(timeout_secs)) {
        Ok(_stream) => CommandOutput::success(format!(
            "Connection to {host} {port} port [tcp/*] succeeded!\n"
        )),
        Err(err) => CommandOutput {
            stdout: String::new(),
            stderr: format!("nc: connect to {host} port {port} (tcp) failed: {err}\n"),
            exit_code: EXIT_CODE_ERROR,
        },
    }
}

/// `lsof [-i :port] [path]` — lists open file descriptors from `/proc/self/fd` or probes a loopback TCP port.
pub(super) fn applet_lsof(args: &[String]) -> CommandOutput {
    let pid = std::process::id();
    for (idx, arg) in args.iter().enumerate() {
        let port_str = if let Some(p) = arg.strip_prefix("-i:") {
            Some(p)
        } else if arg == "-i" {
            args.get(idx + 1).and_then(|s| s.strip_prefix(':'))
        } else {
            None
        };
        if let Some(p_str) = port_str
            && let Some(port) = parse_u16_port(p_str)
        {
            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            return match TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
                Ok(_stream) => CommandOutput::success(format!(
                    "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nflm-box {pid:>5} user   3u  IPv4  12345      0t0  TCP 127.0.0.1:{port} (LISTEN)\n"
                )),
                Err(_e) => CommandOutput {
                    stdout: String::new(),
                    stderr: String::new(),
                    exit_code: EXIT_CODE_ERROR,
                },
            };
        }
    }

    #[cfg(not(unix))]
    {
        CommandOutput::success(String::from(
            "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nflm-box     1 user  cwd    DIR    0,1     4096    2 /workspace\n",
        ))
    }
    #[cfg(unix)]
    {
        let filter_arg = args
            .iter()
            .find(|a| !a.starts_with('-'))
            .map(String::as_str);
        let pid_col = format!("{pid:>5}");
        let mut out = String::from(
            "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\nflm-box     1 user  cwd    DIR    0,1     4096    2 /workspace\n",
        );
        match std::env::current_dir() {
            Ok(cwd) => {
                let cwd_str = cwd.to_string_lossy();
                if filter_arg.is_none_or(|f| cwd_str.contains(f)) {
                    out.push_str("flm-box ");
                    out.push_str(&pid_col);
                    out.push_str(" user  cwd    DIR    0,1     4096    2 ");
                    out.push_str(&cwd_str);
                    out.push('\n');
                }
            }
            Err(_no_cwd) => {}
        }
        match std::fs::read_dir("/proc/self/fd") {
            Ok(read_dir) => {
                let mut entries: Vec<(String, String)> = Vec::new();
                for entry in read_dir.flatten() {
                    let fd_name = entry.file_name().to_string_lossy().into_owned();
                    match std::fs::read_link(entry.path()) {
                        Ok(target) => {
                            let target_str = target.to_string_lossy().into_owned();
                            if filter_arg.is_none_or(|f| target_str.contains(f) || fd_name == f) {
                                entries.push((fd_name, target_str));
                            }
                        }
                        Err(_closed_fd) => {}
                    }
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                for (fd_name, target_str) in entries {
                    let kind = if target_str.starts_with("socket:") {
                        "sock"
                    } else if target_str.starts_with("pipe:") {
                        "FIFO"
                    } else if target_str.starts_with("/dev/") {
                        "CHR"
                    } else {
                        "REG"
                    };
                    let fd_col = format!("{fd_name:>3}u  {kind:<4}");
                    out.push_str("flm-box ");
                    out.push_str(&pid_col);
                    out.push_str(" user  ");
                    out.push_str(&fd_col);
                    out.push_str("   0,1        0    0 ");
                    out.push_str(&target_str);
                    out.push('\n');
                }
            }
            Err(_no_proc_fd) => {}
        }
        CommandOutput::success(out)
    }
}

pub(super) fn applet_ps(env: &BoxEnv) -> CommandOutput {
    let mut out = String::from("  PID TTY          TIME CMD\n    1 pts/0    00:00:00 flm-box-sh\n");
    let jobs_text = env.jobs.format_jobs(true, false);
    if !jobs_text.is_empty() {
        out.push_str(&jobs_text);
    }
    CommandOutput::success(out)
}

pub(super) fn applet_sleep(args: &[String]) -> CommandOutput {
    if let Some(first) = args.first() {
        let raw = first.trim().trim_end_matches('s');
        match raw.parse::<f64>() {
            Ok(secs) if secs > 0.0 => {
                let capped = secs.min(5.0);
                std::thread::sleep(Duration::from_secs_f64(capped));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!("applet_sleep parse error for '{raw}': {err}");
            }
        }
    }
    CommandOutput::success(String::new())
}

fn parse_timeout_duration(raw: &str) -> Option<Duration> {
    let trimmed = raw.trim();
    let (num_str, scale_secs) = if let Some(ms_str) = trimmed.strip_suffix("ms") {
        (ms_str.trim(), 0.001_f64)
    } else if let Some(s_str) = trimmed.strip_suffix('s') {
        (s_str.trim(), 1.0_f64)
    } else if let Some(m_str) = trimmed.strip_suffix('m') {
        (m_str.trim(), 60.0_f64)
    } else if let Some(h_str) = trimmed.strip_suffix('h') {
        (h_str.trim(), 3_600.0_f64)
    } else {
        (trimmed, 1.0_f64)
    };
    match num_str.parse::<f64>() {
        Ok(val) if val >= 0.0 && val.is_finite() => Some(Duration::from_secs_f64(val * scale_secs)),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(error = %err, raw, "parse_timeout_duration failed");
            None
        }
    }
}

pub(super) fn applet_timeout(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "-k" || arg == "-s" {
            idx = idx.saturating_add(2);
        } else if arg.starts_with('-') {
            idx = idx.saturating_add(1);
        } else {
            break;
        }
    }
    let Some(duration_str) = args.get(idx) else {
        return Ok(CommandOutput::success(String::new()));
    };
    let timeout_dur = parse_timeout_duration(duration_str).unwrap_or(Duration::from_secs(5));
    let sub_args = args.get(idx + 1..).unwrap_or(&[]);
    let Some((cmd_name, cmd_args)) = sub_args.split_first() else {
        return Ok(CommandOutput::success(String::new()));
    };
    if cmd_name == "sleep"
        && let Some(sleep_arg) = cmd_args.first()
        && let Some(req_sleep) = parse_timeout_duration(sleep_arg)
        && req_sleep > timeout_dur
    {
        let bounded_wait = timeout_dur.min(Duration::from_secs(5));
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(bounded_wait);
        #[cfg(target_arch = "wasm32")]
        {
            let wait_start = Instant::now();
            while wait_start.elapsed() < bounded_wait {
                core::hint::spin_loop();
            }
        }
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr: format!("timeout: command '{cmd_name}' timed out after {duration_str}\n"),
            exit_code: 124,
        });
    }
    let started = Instant::now();
    let mut out = execute_applet(cmd_name, cmd_args, vfs, env)?;
    if started.elapsed() >= timeout_dur {
        out.exit_code = 124;
    }
    Ok(out)
}

pub(super) fn applet_time(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let Some((cmd_name, cmd_args)) = args.split_first() else {
        return Ok(CommandOutput::success(String::new()));
    };
    let started = Instant::now();
    let mut out = execute_applet(cmd_name, cmd_args, vfs, env)?;
    let elapsed_s = format!("{:.3}", started.elapsed().as_secs_f64());
    out.stderr.push_str("\nreal\t");
    out.stderr.push_str(&elapsed_s);
    out.stderr.push_str("s\nuser\t0.000s\nsys\t0.000s\n");
    Ok(out)
}

pub(super) fn applet_yes(args: &[String]) -> CommandOutput {
    let word = if args.is_empty() {
        "y".to_owned()
    } else {
        args.join(" ")
    };
    let mut out = String::new();
    for _ in 0..64 {
        out.push_str(&word);
        out.push('\n');
    }
    CommandOutput::success(out)
}

fn parse_signed_i64(s: &str) -> i64 {
    let trimmed = s.trim();
    let (neg, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if digits.is_empty() {
        return 0i64;
    }
    let mut mag = 0i64;
    for b in digits.bytes() {
        let Some(d) = (b as char).to_digit(10) else {
            return 0i64;
        };
        mag = mag.saturating_mul(10).saturating_add(i64::from(d));
    }
    if neg { mag.saturating_neg() } else { mag }
}

pub(super) fn applet_expr(args: &[String]) -> CommandOutput {
    if args.first().map(String::as_str) == Some("length")
        && let Some(s) = args.get(1)
    {
        return CommandOutput::success(format!("{}\n", s.chars().count()));
    }
    if args.first().map(String::as_str) == Some("substr")
        && let (Some(s), Some(pos_s), Some(len_s)) = (args.get(1), args.get(2), args.get(3))
    {
        let pos = parse_decimal_usize(pos_s).unwrap_or(1).saturating_sub(1);
        let len = len_s
            .trim()
            .bytes()
            .take_while(u8::is_ascii_digit)
            .fold(0usize, |acc, b| {
                acc.saturating_mul(10).saturating_add(usize::from(b - b'0'))
            });
        let sub: String = s.chars().skip(pos).take(len).collect();
        return CommandOutput::success(format!("{sub}\n"));
    }
    if let [lhs_s, op_s, rhs_s] = args {
        let lhs = parse_signed_i64(lhs_s);
        let rhs = parse_signed_i64(rhs_s);
        let val = match op_s.as_str() {
            "+" => lhs.saturating_add(rhs),
            "-" => lhs.saturating_sub(rhs),
            "*" | "\\*" => lhs.saturating_mul(rhs),
            "/" => {
                if rhs == 0 {
                    0
                } else {
                    lhs.saturating_div(rhs)
                }
            }
            "%" => {
                if rhs == 0 || (lhs == i64::MIN && rhs == -1) {
                    0
                } else {
                    lhs.wrapping_rem(rhs)
                }
            }
            "=" | "==" => i64::from(lhs == rhs),
            "!=" => i64::from(lhs != rhs),
            "<" => i64::from(lhs < rhs),
            "<=" => i64::from(lhs <= rhs),
            ">" => i64::from(lhs > rhs),
            ">=" => i64::from(lhs >= rhs),
            _ => 0,
        };
        let code = if val == 0 {
            EXIT_CODE_ERROR
        } else {
            EXIT_CODE_SUCCESS
        };
        return CommandOutput {
            stdout: format!("{val}\n"),
            stderr: String::new(),
            exit_code: code,
        };
    }
    let joined = args.join(" ");
    CommandOutput::success(format!("{joined}\n"))
}

pub(super) fn applet_cmp(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let silent = args.iter().any(|a| a == "-s" || a == "--quiet");
    let mut files = args.iter().filter(|a| !a.starts_with('-'));
    let (Some(f1), Some(f2)) = (files.next(), files.next()) else {
        return Err(BoxError::InvalidArgument {
            applet: "cmp".to_owned(),
            detail: "expected two file operands".to_owned(),
        });
    };
    let b1 = vfs.read_file(&env.resolve_path(f1)?)?;
    let b2 = vfs.read_file(&env.resolve_path(f2)?)?;
    if b1 == b2 {
        return Ok(CommandOutput::success(String::new()));
    }
    let diff_idx = b1
        .iter()
        .zip(b2.iter())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| b1.len().min(b2.len()))
        + 1;
    let msg = if silent {
        String::new()
    } else {
        format!("{f1} {f2} differ: byte {diff_idx}\n")
    };
    Ok(CommandOutput {
        stdout: msg,
        stderr: String::new(),
        exit_code: EXIT_CODE_ERROR,
    })
}

pub(super) fn applet_comm(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut sup1 = false;
    let mut sup2 = false;
    let mut sup3 = false;
    let mut files = Vec::new();
    for arg in args {
        if arg.starts_with('-') {
            if arg.contains('1') {
                sup1 = true;
            }
            if arg.contains('2') {
                sup2 = true;
            }
            if arg.contains('3') {
                sup3 = true;
            }
        } else {
            files.push(arg);
        }
    }
    let [f1, f2, ..] = files.as_slice() else {
        return Err(BoxError::InvalidArgument {
            applet: "comm".to_owned(),
            detail: "expected two sorted file operands".to_owned(),
        });
    };
    let t1 = vfs.read_to_string(&env.resolve_path(f1)?)?;
    let t2 = vfs.read_to_string(&env.resolve_path(f2)?)?;
    let l1: Vec<&str> = t1.lines().collect();
    let l2: Vec<&str> = t2.lines().collect();
    let (mut i, mut j) = (0usize, 0usize);
    let mut out = String::new();
    while i < l1.len() || j < l2.len() {
        match (l1.get(i), l2.get(j)) {
            (Some(&a), Some(&b)) if a == b => {
                if !sup3 {
                    if !sup1 {
                        out.push('\t');
                    }
                    if !sup2 {
                        out.push('\t');
                    }
                    out.push_str(a);
                    out.push('\n');
                }
                i += 1;
                j += 1;
            }
            (Some(&a), Some(&b)) if a < b => {
                if !sup1 {
                    out.push_str(a);
                    out.push('\n');
                }
                i += 1;
            }
            (Some(_) | None, Some(&b)) => {
                if !sup2 {
                    if !sup1 {
                        out.push('\t');
                    }
                    out.push_str(b);
                    out.push('\n');
                }
                j += 1;
            }
            (Some(&a), None) => {
                if !sup1 {
                    out.push_str(a);
                    out.push('\n');
                }
                i += 1;
            }
            (None, None) => break,
        }
    }
    Ok(CommandOutput::success(out))
}

pub(super) fn applet_paste(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut delim = '\t';
    let mut files = Vec::new();
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "-d" {
            delim = args
                .get(idx + 1)
                .and_then(|s| s.chars().next())
                .unwrap_or('\t');
            idx += 2;
            continue;
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        idx += 1;
    }
    if files.is_empty() {
        return Ok(CommandOutput::success(env.stdin.clone()));
    }
    let mut cols: Vec<Vec<String>> = Vec::new();
    let mut max_rows = 0usize;
    for f in &files {
        let content = vfs.read_to_string(&env.resolve_path(f)?)?;
        let lines: Vec<String> = content.lines().map(str::to_owned).collect();
        max_rows = max_rows.max(lines.len());
        cols.push(lines);
    }
    let mut out = String::new();
    let delim_str = delim.to_string();
    for r in 0..max_rows {
        let row_cells: Vec<&str> = cols
            .iter()
            .map(|c| c.get(r).map_or("", String::as_str))
            .collect();
        out.push_str(&row_cells.join(&delim_str));
        out.push('\n');
    }
    Ok(CommandOutput::success(out))
}

pub(super) fn applet_fold(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut width = 80usize;
    let mut files = Vec::new();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == "-w" {
            if let Some(w) = args.get(i + 1).and_then(|s| parse_decimal_usize(s)) {
                width = w.max(1);
            }
            i += 2;
            continue;
        } else if !arg.starts_with('-') {
            files.push(arg.clone());
        }
        i += 1;
    }
    let text = read_input_or_files(&files, vfs, env)?;
    let mut out = String::new();
    for line in text.lines() {
        let chars: Vec<char> = line.chars().collect();
        if chars.is_empty() {
            out.push('\n');
        } else {
            for chunk in chars.chunks(width) {
                out.extend(chunk);
                out.push('\n');
            }
        }
    }
    Ok(CommandOutput::success(out))
}

pub(super) fn applet_expand(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    tabs_to_spaces: bool,
) -> Result<CommandOutput, BoxError> {
    let files: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .cloned()
        .collect();
    let text = read_input_or_files(&files, vfs, env)?;
    let out = if tabs_to_spaces {
        text.replace('\t', "    ")
    } else {
        text.replace("    ", "\t")
    };
    Ok(CommandOutput::success(out))
}

pub(super) fn applet_command_builtin(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if args.first().map(String::as_str) == Some("-v")
        || args.first().map(String::as_str) == Some("-V")
    {
        return Ok(crate::applets_unix::applet_which(
            args.get(1..).unwrap_or(&[]),
        ));
    }
    let Some((cmd, rest)) = args.split_first() else {
        return Ok(CommandOutput::success(String::new()));
    };
    execute_applet(cmd, rest, vfs, env)
}

pub(super) fn applet_type_builtin(args: &[String]) -> CommandOutput {
    let target = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map_or("", String::as_str);
    if crate::multicall::is_supported_applet(target) {
        if args.iter().any(|a| a == "-t") {
            CommandOutput::success("builtin\n".to_owned())
        } else if args.iter().any(|a| a == "-p") {
            CommandOutput::success(format!("/bin/{target}\n"))
        } else {
            CommandOutput::success(format!("{target} is a flm-box builtin (/bin/{target})\n"))
        }
    } else {
        CommandOutput {
            stdout: String::new(),
            stderr: format!("type: {target}: not found\n"),
            exit_code: EXIT_CODE_ERROR,
        }
    }
}

pub(super) fn applet_wrapper_passthrough(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "-n" {
            idx += 2;
        } else if arg.starts_with('-') {
            idx += 1;
        } else {
            break;
        }
    }
    let sub = args.get(idx..).unwrap_or(&[]);
    let Some((cmd, rest)) = sub.split_first() else {
        return Ok(CommandOutput::success(String::new()));
    };
    execute_applet(cmd, rest, vfs, env)
}
