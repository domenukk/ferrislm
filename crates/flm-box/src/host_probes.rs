#![forbid(unsafe_code)]
//! Standalone, zero-`unsafe` host environment probes (`clock`, `disk_space`, `hostname`, `loadavg`)
//! for `flm-box` so `flm-box` has zero dependency on `flm-common`.

use std::time::Duration;

/// Cross-platform monotonic instant used by `flm-box` walk budgets and `timeout`/`time` applets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BoxInstant {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    epoch_ms: u64,
}

impl BoxInstant {
    /// Captures the current monotonic instant.
    #[must_use]
    pub fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                inner: std::time::Instant::now(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                epoch_ms: now_epoch_ms(),
            }
        }
    }

    /// Returns the elapsed duration since this instant was captured.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::from_millis(now_epoch_ms().saturating_sub(self.epoch_ms))
        }
    }
}

/// Returns the current wall-clock Unix timestamp in milliseconds (`js_sys::Date::now()` on `wasm32`).
#[must_use]
pub fn now_epoch_ms() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => match u64::try_from(d.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::debug!("epoch_ms overflow: {err}");
                    u64::MAX
                }
            },
            Err(err) => {
                tracing::debug!("system time before UNIX_EPOCH: {err}");
                0
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let ms = js_sys::Date::now();
        if !ms.is_finite() || ms <= 0.0 {
            return crate::vfs::DEFAULT_TIMESTAMP_MS;
        }
        match Duration::try_from_secs_f64(ms * 0.001) {
            Ok(d) => match u64::try_from(d.as_millis()) {
                Ok(val) => val,
                Err(err) => {
                    tracing::debug!("wasm32 epoch_ms overflow: {err}");
                    u64::MAX
                }
            },
            Err(err) => {
                tracing::debug!("wasm32 try_from_secs_f64 failed: {err}");
                crate::vfs::DEFAULT_TIMESTAMP_MS
            }
        }
    }
}

/// Snapshot of host disk space in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxDiskSpaceBytes {
    /// Available bytes for unprivileged callers.
    pub free_bytes: u64,
    /// Total volume capacity in bytes.
    pub total_bytes: u64,
}

/// Probes free and total disk space for `path` without spawning subprocesses.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn probe_host_disk_space_bytes(path: &std::path::Path) -> Option<BoxDiskSpaceBytes> {
    let total_bytes = match fs4::total_space(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!("fs4::total_space failed for {}: {err}", path.display());
            return None;
        }
    };
    if total_bytes == 0 {
        return None;
    }
    let avail = match fs4::available_space(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!("fs4::available_space failed for {}: {err}", path.display());
            return None;
        }
    };
    let free_bytes = avail.min(total_bytes);
    Some(BoxDiskSpaceBytes {
        free_bytes,
        total_bytes,
    })
}

/// Probes free and total disk space on WebAssembly targets (always `None`).
#[cfg(target_arch = "wasm32")]
#[must_use]
pub const fn probe_host_disk_space_bytes(_path: &std::path::Path) -> Option<BoxDiskSpaceBytes> {
    None
}

/// Probes the host device hostname (`"localhost"` fallback).
#[must_use]
pub fn probe_host_hostname() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        match hostname::get() {
            Ok(os_str) => {
                let s = os_str.to_string_lossy();
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
            Err(err) => {
                tracing::debug!("hostname::get failed: {err}");
            }
        }
        match std::fs::read_to_string("/etc/hostname") {
            Ok(etc_host) => {
                let trimmed = etc_host.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
            Err(err) => {
                tracing::debug!("reading /etc/hostname failed: {err}");
            }
        }
        "localhost".to_owned()
    }
    #[cfg(target_arch = "wasm32")]
    {
        "localhost".to_owned()
    }
}

#[cfg(unix)]
fn parse_loadavg_field(raw: Option<&str>) -> Option<f64> {
    let token = raw?;
    match token.parse::<f64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!("failed to parse loadavg field '{token}': {err}");
            None
        }
    }
}

/// Probes 1-, 5-, and 15-minute load averages from `/proc/loadavg` when available.
#[cfg(unix)]
#[must_use]
pub fn probe_host_loadavg() -> Option<[f64; 3]> {
    for proc_path in ["/proc/loadavg", "/compat/linux/proc/loadavg"] {
        let raw = match std::fs::read_to_string(proc_path) {
            Ok(text) => text,
            Err(err) => {
                tracing::debug!("reading {proc_path} skipped: {err}");
                continue;
            }
        };
        let mut parts = raw.split_whitespace();
        let (Some(l1), Some(l5), Some(l15)) = (
            parse_loadavg_field(parts.next()),
            parse_loadavg_field(parts.next()),
            parse_loadavg_field(parts.next()),
        ) else {
            continue;
        };
        return Some([l1, l5, l15]);
    }
    None
}

/// Probes load average on non-Unix platforms (always `None`).
#[cfg(not(unix))]
#[must_use]
pub const fn probe_host_loadavg() -> Option<[f64; 3]> {
    None
}
