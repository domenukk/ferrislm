//! Pure parsers, types, and serial-resolution helpers for `flm cluster plan --adb-probe`.

#![forbid(unsafe_code)]

use std::{collections::BTreeSet, path::Path};

use flm_common::{
    Error, Result,
    memory_budget::{android_live_headroom_bytes, default_host_reserve_bytes},
    plan::{AndroidSdkSsboTier, extract_usb_bus_from_port},
};
use flm_runtime::cluster_planner::MAX_CLUSTER_PLAN_NODES;
use serde::{Deserialize, Serialize};

pub(super) const ADB_DEVICES_HEADER_PREFIX: &str = "List of devices";
pub(super) const ADB_DEVICE_STATE_ONLINE: &str = "device";
pub(super) const FLAG_SERIALS: &str = "--serials";
pub(super) const FLAG_EXCLUDE_SERIAL: &str = "--exclude-serial";
pub(super) const PROC_MEMINFO_PATH: &str = "/proc/meminfo";

const ADB_USB_TOKEN_PREFIX: &str = "usb:";
const ADB_MODEL_TOKEN_PREFIX: &str = "model:";
const PROC_MEMINFO_TOTAL_KEY: &str = "MemTotal:";
const PROC_MEMINFO_AVAIL_KEY: &str = "MemAvailable:";
const PROC_MEMINFO_SWAP_TOTAL_KEY: &str = "SwapTotal:";
const PROC_MEMINFO_SWAP_FREE_KEY: &str = "SwapFree:";
const BYTES_PER_KIB: u64 = 1024;
const BYTES_PER_MIB: u64 = 1_048_576;
const BYTES_PER_GIB: u64 = 1_073_741_824;
const LOW_FREE_DISK_WARN_BYTES: u64 = 4 * BYTES_PER_GIB;
const BATTERY_TEMP_KEY: &str = "temperature:";
const BATTERY_TEMP_TENTHS_C: f32 = 10.0;
const DF_MIN_COLUMNS: usize = 4;
const DF_AVAIL_KIB_COLUMN: usize = 3;
const LINUX_USB_SYSFS_ROOT: &str = "/sys/bus/usb/devices";
const LINUX_USB_SPEED_FILE: &str = "speed";
const FLM_SERVE_PATTERN: &str = "flm serve";

/// Sentinel prefix preceding the probed `ro.build.version.sdk` value inside [`ADB_BATCHED_PROBE_SHELL_CMD`].
pub const PROBE_MARKER_SDK_PREFIX: &str = "__FLM_SDK__=";
/// Sentinel line preceding `df -k /data/local/tmp` output inside [`ADB_BATCHED_PROBE_SHELL_CMD`].
pub const PROBE_MARKER_DF: &str = "__FLM_DF__";
/// Sentinel line preceding `dumpsys battery` output inside [`ADB_BATCHED_PROBE_SHELL_CMD`].
pub const PROBE_MARKER_BATT: &str = "__FLM_BATT__";
/// Sentinel line preceding `pidof flm` output inside [`ADB_BATCHED_PROBE_SHELL_CMD`].
pub const PROBE_MARKER_FLM: &str = "__FLM_FLM__";
/// Single batched shell command collecting memory, SDK level, disk headroom, battery temp, and active `flm` PIDs.
pub const ADB_BATCHED_PROBE_SHELL_CMD: &str = "\
cat /proc/meminfo; \
printf '__FLM_SDK__=%s\\n' \"$(getprop ro.build.version.sdk)\"; \
printf '__FLM_DF__\\n'; df -k /data/local/tmp 2>/dev/null; \
printf '__FLM_BATT__\\n'; dumpsys battery 2>/dev/null; \
printf '__FLM_FLM__\\n'; pidof flm 2>/dev/null; true";

/// Device descriptor parsed from one line of `adb devices -l`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdbDeviceDescriptor {
    /// ADB device serial identifier.
    pub serial: String,
    /// ADB connection state (`device`, `offline`, `unauthorized`, ...).
    pub state: String,
    /// Linux/host USB port identifier from `usb:<port>`, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_port: Option<String>,
    /// Extracted USB root-hub bus identifier (`"2"`, `"4"`, ...), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_bus: Option<String>,
    /// Android hardware model identifier from `model:<name>`, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Pre-existing host ADB forward observed via read-only `adb forward --list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForeignAdbForward {
    /// Serial owning the pre-existing host forward.
    pub serial: String,
    /// Host local forward specification (e.g. `tcp:19998`).
    pub local_spec: String,
    /// Remote device endpoint specification (e.g. `localabstract:chrome_devtools_remote`).
    pub remote_spec: String,
}

/// Device skipped gracefully during fleet probing without failing healthy peers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedAdbPhone {
    /// ADB device serial identifier.
    pub serial: String,
    /// Human-readable reason the device was skipped (offline, timeout, malformed meminfo, ...).
    pub reason: String,
}

/// Live telemetry snapshot collected from one Android phone via `adb`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbedAdbPhone {
    /// ADB device serial identifier.
    pub serial: String,
    /// Physical `MemTotal` reported by `/proc/meminfo` in bytes.
    pub mem_total_bytes: u64,
    /// Current `MemAvailable` reported by `/proc/meminfo` in bytes.
    pub mem_available_bytes: u64,
    /// Realistic usable RAM budget in bytes after subtracting the Android leave-free safety margin.
    pub usable_ram_bytes: u64,
    /// Optional `SwapTotal` reported by `/proc/meminfo` in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_total_bytes: Option<u64>,
    /// Optional `SwapFree` reported by `/proc/meminfo` in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_free_bytes: Option<u64>,
    /// Probed Android API level (`ro.build.version.sdk`), used to infer Vulkan SSBO tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub android_sdk_level: Option<u32>,
    /// Free disk bytes on `/data/local/tmp` reported by `df -k /data/local/tmp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_bytes: Option<u64>,
    /// Battery temperature in Celsius reported by `dumpsys battery`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub battery_temp_celsius: Option<f32>,
    /// `true` when an active `flm` / `flm serve` process was already running on the device.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub active_flm_serve: bool,
    /// Host USB port identifier from `adb devices -l` (`usb:<port>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_port: Option<String>,
    /// Host USB root-hub bus identifier (`"2"`, `"4"`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_bus: Option<String>,
    /// Measured Linux sysfs USB link speed in Mbps (`480`, `5000`, `10000`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_link_mbps: Option<u32>,
}

/// Complete live fleet probe report including skipped phones and coexistence advisories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdbFleetProbeReport {
    /// Successfully probed online phones in deterministic order.
    pub phones: Vec<ProbedAdbPhone>,
    /// Offline, unauthorized, timed-out, or disconnected phones skipped gracefully.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<SkippedAdbPhone>,
    /// Pre-existing host ADB forwards discovered via read-only `adb forward --list`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub foreign_forwards: Vec<ForeignAdbForward>,
    /// Actionable coexistence, SDK SSBO, disk, and skipped-phone advisories.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub advisories: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedMeminfoBytes {
    mem_total: u64,
    mem_available: u64,
    swap_total: Option<u64>,
    swap_free: Option<u64>,
}

fn parse_meminfo_kib_field(line: &str, key: &str, val_str: Option<&str>) -> Result<u64> {
    let Some(raw_num) = val_str else {
        return Err(Error::Config(format!(
            "malformed /proc/meminfo line '{line}': missing KiB value for {key}"
        )));
    };
    let kib = raw_num.parse::<u64>().map_err(|err| {
        Error::Config(format!(
            "invalid /proc/meminfo integer '{raw_num}' for {key}: {err}"
        ))
    })?;
    Ok(kib.saturating_mul(BYTES_PER_KIB))
}

fn parse_proc_meminfo_full(raw: &str) -> Result<ParsedMeminfoBytes> {
    let mut mem_total_bytes: Option<u64> = None;
    let mut mem_available_bytes: Option<u64> = None;
    let mut swap_total_bytes: Option<u64> = None;
    let mut swap_free_bytes: Option<u64> = None;

    for line in raw.lines() {
        let mut fields = line.split_whitespace();
        let Some(key) = fields.next() else {
            continue;
        };
        match key {
            PROC_MEMINFO_TOTAL_KEY => {
                mem_total_bytes = Some(parse_meminfo_kib_field(line, key, fields.next())?);
            }
            PROC_MEMINFO_AVAIL_KEY => {
                mem_available_bytes = Some(parse_meminfo_kib_field(line, key, fields.next())?);
            }
            PROC_MEMINFO_SWAP_TOTAL_KEY => {
                swap_total_bytes = Some(parse_meminfo_kib_field(line, key, fields.next())?);
            }
            PROC_MEMINFO_SWAP_FREE_KEY => {
                swap_free_bytes = Some(parse_meminfo_kib_field(line, key, fields.next())?);
            }
            _ => {}
        }
    }

    let total = mem_total_bytes.ok_or_else(|| {
        Error::Config("missing required 'MemTotal:' entry in /proc/meminfo output".to_owned())
    })?;
    if total == 0 {
        return Err(Error::Config(
            "invalid /proc/meminfo: 'MemTotal:' must be greater than 0".to_owned(),
        ));
    }
    let avail = mem_available_bytes.ok_or_else(|| {
        Error::Config("missing required 'MemAvailable:' entry in /proc/meminfo output".to_owned())
    })?;
    Ok(ParsedMeminfoBytes {
        mem_total: total,
        mem_available: avail,
        swap_total: swap_total_bytes,
        swap_free: swap_free_bytes,
    })
}

/// Parses `(mem_total_bytes, mem_available_bytes)` from Linux/Android `/proc/meminfo` contents.
///
/// # Errors
/// Returns [`Error::Config`] if `MemTotal:` or `MemAvailable:` is missing, malformed, or `MemTotal` is `0`.
pub fn parse_proc_meminfo_bytes(raw: &str) -> Result<(u64, u64)> {
    let parsed = parse_proc_meminfo_full(raw)?;
    Ok((parsed.mem_total, parsed.mem_available))
}

/// Computes realistic usable RAM bytes for an Android phone from `/proc/meminfo` totals.
///
/// Subtracts the same leave-free safety margin (`android_live_headroom_bytes` +
/// `default_host_reserve_bytes`) that startup `FitPlan` applies on-device.
#[must_use]
pub const fn compute_adb_usable_ram_bytes(mem_total_bytes: u64, mem_available_bytes: u64) -> u64 {
    let clamped_avail = if mem_available_bytes > mem_total_bytes {
        mem_total_bytes
    } else {
        mem_available_bytes
    };
    let host_uma_ceiling =
        mem_total_bytes.saturating_sub(default_host_reserve_bytes(mem_total_bytes));
    let headroom = android_live_headroom_bytes(clamped_avail, mem_total_bytes);
    let raw_usable = clamped_avail.saturating_sub(headroom);
    if raw_usable < host_uma_ceiling {
        raw_usable
    } else {
        host_uma_ceiling
    }
}

/// Normalizes comma-separated and/or repeated ADB serial CLI flags.
///
/// # Errors
/// Returns [`Error::Config`] on empty entries or duplicate serials when `reject_duplicates` is `true`.
pub fn normalize_adb_serial_list(
    raw_entries: &[String],
    flag_name: &str,
    reject_duplicates: bool,
) -> Result<Vec<String>> {
    let mut cleaned = Vec::new();
    let mut seen = BTreeSet::new();
    for raw_entry in raw_entries {
        for part in raw_entry.split(',') {
            let serial = part.trim();
            if serial.is_empty() {
                return Err(Error::Config(format!(
                    "{flag_name} must not contain empty serial entries"
                )));
            }
            if !seen.insert(serial.to_owned()) {
                if reject_duplicates {
                    return Err(Error::Config(format!(
                        "{flag_name} contains duplicate serial '{serial}'"
                    )));
                }
                continue;
            }
            cleaned.push(serial.to_owned());
        }
    }
    Ok(cleaned)
}

/// Parses `adb devices` or `adb devices -l` stdout into structured [`AdbDeviceDescriptor`] records.
#[must_use]
pub fn parse_adb_devices_long_output(raw: &str) -> Vec<AdbDeviceDescriptor> {
    let mut devices = Vec::new();
    let mut seen = BTreeSet::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(ADB_DEVICES_HEADER_PREFIX) {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(serial), Some(state)) = (parts.next(), parts.next()) else {
            continue;
        };
        if !seen.insert(serial.to_owned()) {
            continue;
        }
        let mut usb_port: Option<String> = None;
        let mut model: Option<String> = None;
        for tok in parts {
            if let Some(port) = tok.strip_prefix(ADB_USB_TOKEN_PREFIX)
                && !port.is_empty()
            {
                usb_port = Some(port.to_owned());
            } else if let Some(m) = tok.strip_prefix(ADB_MODEL_TOKEN_PREFIX)
                && !m.is_empty()
            {
                model = Some(m.to_owned());
            }
        }
        let usb_bus = usb_port.as_deref().and_then(extract_usb_bus_from_port);
        devices.push(AdbDeviceDescriptor {
            serial: serial.to_owned(),
            state: state.to_owned(),
            usb_port,
            usb_bus,
            model,
        });
    }
    devices
}

/// Parses `adb devices` stdout and returns all online (`device` state) serials in order.
#[must_use]
pub fn parse_adb_devices_output(raw: &str) -> Vec<String> {
    parse_adb_devices_long_output(raw)
        .into_iter()
        .filter(|dev| dev.state == ADB_DEVICE_STATE_ONLINE)
        .map(|dev| dev.serial)
        .collect()
}

/// Parses read-only `adb forward --list` output into [`ForeignAdbForward`] entries.
#[must_use]
pub fn parse_adb_forward_list_output(raw: &str) -> Vec<ForeignAdbForward> {
    let mut forwards = Vec::new();
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(serial), Some(local_spec), Some(remote_spec)) =
            (parts.next(), parts.next(), parts.next())
        {
            forwards.push(ForeignAdbForward {
                serial: serial.to_owned(),
                local_spec: local_spec.to_owned(),
                remote_spec: remote_spec.to_owned(),
            });
        }
    }
    forwards
}

/// Parses Linux sysfs `/sys/bus/usb/devices/<usb_port>/speed` contents into Mbps (`480`, `5000`, `10000`, ...).
#[must_use]
pub fn parse_linux_usb_sysfs_speed_mbps(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u32>() {
        Ok(mbps) if mbps > 0 => Some(mbps),
        Ok(_) => None,
        Err(_int_err) => {
            let integer_part = trimmed.split('.').next()?;
            match integer_part.parse::<u32>() {
                Ok(mbps) if mbps > 0 => Some(mbps),
                Ok(_) => None,
                Err(err) => {
                    tracing::trace!(raw = trimmed, error = %err, "Unrecognized USB sysfs speed value");
                    None
                }
            }
        }
    }
}

/// Reads Linux sysfs `/sys/bus/usb/devices/<usb_port>/speed` safely (rejecting path traversal).
#[must_use]
pub fn read_linux_usb_speed_mbps(usb_port: &str) -> Option<u32> {
    let cleaned = usb_port.trim();
    let is_safe_port = !cleaned.is_empty()
        && !cleaned.contains("..")
        && cleaned
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '.' | ':' | '_'));
    if !is_safe_port {
        return None;
    }
    let speed_path = Path::new(LINUX_USB_SYSFS_ROOT)
        .join(cleaned)
        .join(LINUX_USB_SPEED_FILE);
    match std::fs::read_to_string(&speed_path) {
        Ok(raw) => parse_linux_usb_sysfs_speed_mbps(&raw),
        Err(err) => {
            tracing::trace!(path = %speed_path.display(), error = %err, "Linux USB sysfs speed unavailable");
            None
        }
    }
}

fn parse_df_k_available_bytes(df_section: &str) -> Option<u64> {
    let mut last_avail_kib: Option<u64> = None;
    for line in df_section.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < DF_MIN_COLUMNS {
            continue;
        }
        if let Some(avail_tok) = cols.get(DF_AVAIL_KIB_COLUMN) {
            match avail_tok.parse::<u64>() {
                Ok(kib) => {
                    last_avail_kib = Some(kib);
                }
                Err(err) => {
                    tracing::trace!(line, error = %err, "Skipping non-numeric df -k header/row");
                }
            }
        }
    }
    last_avail_kib.map(|kib| kib.saturating_mul(BYTES_PER_KIB))
}

fn parse_battery_temp_celsius(batt_section: &str) -> Option<f32> {
    for line in batt_section.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix(BATTERY_TEMP_KEY) else {
            continue;
        };
        match rest.trim().parse::<i16>() {
            Ok(tenths) => return Some(f32::from(tenths) / BATTERY_TEMP_TENTHS_C),
            Err(err) => {
                tracing::trace!(line = trimmed, error = %err, "Ignoring malformed dumpsys battery temperature");
            }
        }
    }
    None
}

fn parse_active_flm_section(flm_section: &str) -> bool {
    for line in flm_section.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains(FLM_SERVE_PATTERN) {
            return true;
        }
        if trimmed
            .split_whitespace()
            .any(|tok| !tok.is_empty() && tok.chars().all(|c| c.is_ascii_digit()))
        {
            return true;
        }
    }
    false
}

/// Parses the stdout of [`ADB_BATCHED_PROBE_SHELL_CMD`] (or plain `/proc/meminfo`) into a [`ProbedAdbPhone`].
///
/// # Errors
/// Returns [`Error::Config`] if `/proc/meminfo` lacks valid `MemTotal:` or `MemAvailable:` entries.
pub fn parse_batched_adb_probe_output(
    serial: &str,
    raw: &str,
    usb_port: Option<String>,
    usb_link_mbps: Option<u32>,
) -> Result<ProbedAdbPhone> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Meminfo,
        Df,
        Battery,
        Flm,
    }

    let mut section = Section::Meminfo;
    let mut meminfo_buf = String::new();
    let mut df_buf = String::new();
    let mut batt_buf = String::new();
    let mut flm_buf = String::new();
    let mut android_sdk_level: Option<u32> = None;

    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(sdk_raw) = trimmed.strip_prefix(PROBE_MARKER_SDK_PREFIX) {
            match sdk_raw.trim().parse::<u32>() {
                Ok(sdk) if sdk > 0 => android_sdk_level = Some(sdk),
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(serial, raw = sdk_raw, error = %err, "Ignoring malformed Android SDK level");
                }
            }
            continue;
        }
        if trimmed == PROBE_MARKER_DF {
            section = Section::Df;
            continue;
        }
        if trimmed == PROBE_MARKER_BATT {
            section = Section::Battery;
            continue;
        }
        if trimmed == PROBE_MARKER_FLM {
            section = Section::Flm;
            continue;
        }
        match section {
            Section::Meminfo => {
                meminfo_buf.push_str(line);
                meminfo_buf.push('\n');
            }
            Section::Df => {
                df_buf.push_str(line);
                df_buf.push('\n');
            }
            Section::Battery => {
                batt_buf.push_str(line);
                batt_buf.push('\n');
            }
            Section::Flm => {
                flm_buf.push_str(line);
                flm_buf.push('\n');
            }
        }
    }

    let mem = parse_proc_meminfo_full(&meminfo_buf).map_err(|err| {
        Error::Config(format!(
            "failed parsing {PROC_MEMINFO_PATH} for ADB serial '{serial}': {err}"
        ))
    })?;
    let usable_ram_bytes = compute_adb_usable_ram_bytes(mem.mem_total, mem.mem_available);
    let free_disk_bytes = parse_df_k_available_bytes(&df_buf);
    let battery_temp_celsius = parse_battery_temp_celsius(&batt_buf);
    let active_flm_serve = parse_active_flm_section(&flm_buf);
    let usb_bus = usb_port.as_deref().and_then(extract_usb_bus_from_port);

    Ok(ProbedAdbPhone {
        serial: serial.to_owned(),
        mem_total_bytes: mem.mem_total,
        mem_available_bytes: mem.mem_available,
        usable_ram_bytes,
        swap_total_bytes: mem.swap_total,
        swap_free_bytes: mem.swap_free,
        android_sdk_level,
        free_disk_bytes,
        battery_temp_celsius,
        active_flm_serve,
        usb_port,
        usb_bus,
        usb_link_mbps,
    })
}

/// Resolves target ADB serials from `discovered`, explicit `--serials`, and `--exclude-serial`,
/// strictly filtering exclusions and failing closed on conflicts before any `adb -s` call.
///
/// # Errors
/// Returns [`Error::Config`] if any serial conflicts with `--exclude-serial`, a requested serial
/// is offline/missing, no eligible serials remain, or the count exceeds [`MAX_CLUSTER_PLAN_NODES`].
pub fn resolve_adb_probe_serials(
    discovered: &[String],
    requested_raw: &[String],
    excluded_raw: &[String],
) -> Result<Vec<String>> {
    let requested = normalize_adb_serial_list(requested_raw, FLAG_SERIALS, true)?;
    let excluded = normalize_adb_serial_list(excluded_raw, FLAG_EXCLUDE_SERIAL, false)?;
    let excluded_set: BTreeSet<&str> = excluded.iter().map(String::as_str).collect();

    let selected = if requested.is_empty() {
        discovered
            .iter()
            .filter(|s| !excluded_set.contains(s.as_str()))
            .cloned()
            .collect()
    } else {
        let conflicts: Vec<&str> = requested
            .iter()
            .map(String::as_str)
            .filter(|s| excluded_set.contains(s))
            .collect();
        if !conflicts.is_empty() {
            return Err(Error::Config(format!(
                "explicitly requested {FLAG_SERIALS} conflict with {FLAG_EXCLUDE_SERIAL}: {}",
                conflicts.join(", ")
            )));
        }
        let discovered_set: BTreeSet<&str> = discovered.iter().map(String::as_str).collect();
        let missing: Vec<&str> = requested
            .iter()
            .map(String::as_str)
            .filter(|s| !discovered_set.contains(s))
            .collect();
        if !missing.is_empty() {
            return Err(Error::Config(format!(
                "requested ADB serial(s) not connected or not online: {}",
                missing.join(", ")
            )));
        }
        requested
    };

    if selected.is_empty() {
        return Err(Error::Config(
            "`--adb-probe` found zero eligible online ADB devices after applying exclusions"
                .to_owned(),
        ));
    }
    if selected.len() > MAX_CLUSTER_PLAN_NODES {
        return Err(Error::Config(format!(
            "`--adb-probe` discovered {} eligible ADB devices, exceeding maximum {MAX_CLUSTER_PLAN_NODES}",
            selected.len()
        )));
    }
    Ok(selected)
}

pub(super) fn prevalidate_serial_flags(
    requested_serials: &[String],
    excluded_serials: &[String],
) -> Result<(Vec<String>, BTreeSet<String>)> {
    let pre_req = normalize_adb_serial_list(requested_serials, FLAG_SERIALS, true)?;
    let pre_excl = normalize_adb_serial_list(excluded_serials, FLAG_EXCLUDE_SERIAL, false)?;
    let excl_set: BTreeSet<String> = pre_excl.into_iter().collect();
    let conflicts: Vec<&str> = pre_req
        .iter()
        .map(String::as_str)
        .filter(|s| excl_set.contains(*s))
        .collect();
    if !conflicts.is_empty() {
        return Err(Error::Config(format!(
            "explicitly requested {FLAG_SERIALS} conflict with {FLAG_EXCLUDE_SERIAL}: {}",
            conflicts.join(", ")
        )));
    }
    Ok((pre_req, excl_set))
}

pub(super) fn build_probe_advisories(
    phones: &[ProbedAdbPhone],
    skipped: &[SkippedAdbPhone],
    foreign_forwards: &[ForeignAdbForward],
    excluded_set: &BTreeSet<String>,
) -> Vec<String> {
    let mut advisories = Vec::new();
    for item in skipped {
        advisories.push(format!(
            "Skipped ADB device '{}' during probe: {}",
            item.serial, item.reason
        ));
    }
    for fwd in foreign_forwards {
        if excluded_set.contains(&fwd.serial) {
            continue;
        }
        if fwd.local_spec == fwd.remote_spec {
            advisories.push(format!(
                "Observed existing ADB forward on '{}' ({} -> {}); use a non-overlapping --usb-base-port or --auto-port when coexisting.",
                fwd.serial, fwd.local_spec, fwd.remote_spec
            ));
        } else {
            advisories.push(format!(
                "Observed pre-existing foreign ADB forward on '{}' ({} -> {}); bootstrap will preserve it.",
                fwd.serial, fwd.local_spec, fwd.remote_spec
            ));
        }
    }
    for phone in phones {
        if phone.active_flm_serve {
            advisories.push(format!(
                "Device '{}' already has an active `flm` process running; deprioritized behind idle peers.",
                phone.serial
            ));
        }
        if AndroidSdkSsboTier::from_sdk_level(phone.android_sdk_level)
            == AndroidSdkSsboTier::Legacy256MiB
            && let Some(sdk) = phone.android_sdk_level
        {
            advisories.push(format!(
                "Device '{}' runs Android SDK {sdk} (256 MiB Vulkan SSBO cap); modern SDK >= 35 peers (2 GiB SSBO) preferred for head and heavy shards.",
                phone.serial
            ));
        }
        if let Some(free_bytes) = phone.free_disk_bytes
            && free_bytes < LOW_FREE_DISK_WARN_BYTES
        {
            advisories.push(format!(
                "Device '{}' has low /data/local/tmp free disk space ({} MiB).",
                phone.serial,
                free_bytes.div_euclid(BYTES_PER_MIB)
            ));
        }
    }
    advisories
}
