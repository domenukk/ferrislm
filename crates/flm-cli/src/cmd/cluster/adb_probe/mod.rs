//! Live ADB heterogeneous fleet probing for `flm cluster plan --adb-probe`.
//!
//! Strictly enforces `--exclude-serial` before issuing any `adb -s <serial>` shell command,
//! collects `MemTotal`, `MemAvailable`, `SwapTotal`, `SwapFree`, `ro.build.version.sdk`,
//! `/data/local/tmp` free disk bytes, battery temperature, active `flm serve` processes, Linux
//! USB root-hub speed (`/sys/bus/usb/devices/<usb_port>/speed`), and read-only `adb forward --list`
//! advisories with bounded concurrency (`<= 8`) and strict `6s` per-device timeouts.

#![forbid(unsafe_code)]

mod parse;

use std::{
    collections::{BTreeMap, VecDeque},
    io::Read as _,
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use flm_common::{
    Error, Result,
    plan::{FleetNodeRankInput, android_sdk_vulkan_ssbo_limit_bytes, rank_fleet_node_indices},
};
use flm_runtime::cluster_planner::{
    DEFAULT_PHONE_LINK_MBPS, DEFAULT_PHONE_LINK_RTT_MS, DEFAULT_PHONE_MEM_BW_GBPS, PhoneNodeSpec,
};

pub use self::parse::{
    ADB_BATCHED_PROBE_SHELL_CMD, AdbDeviceDescriptor, AdbFleetProbeReport, ForeignAdbForward,
    PROBE_MARKER_BATT, PROBE_MARKER_DF, PROBE_MARKER_FLM, PROBE_MARKER_SDK_PREFIX, ProbedAdbPhone,
    SkippedAdbPhone, compute_adb_usable_ram_bytes, normalize_adb_serial_list,
    parse_adb_devices_long_output, parse_adb_devices_output, parse_adb_forward_list_output,
    parse_batched_adb_probe_output, parse_linux_usb_sysfs_speed_mbps, parse_proc_meminfo_bytes,
    read_linux_usb_speed_mbps, resolve_adb_probe_serials,
};
use self::parse::{
    ADB_DEVICE_STATE_ONLINE, PROC_MEMINFO_PATH, build_probe_advisories, prevalidate_serial_flags,
};

const ADB_BIN: &str = "adb";
const ADB_ARG_DEVICES: &str = "devices";
const ADB_ARG_LONG: &str = "-l";
const ADB_ARG_FORWARD: &str = "forward";
const ADB_ARG_LIST: &str = "--list";
const ADB_ARG_SERIAL: &str = "-s";
const ADB_ARG_SHELL: &str = "shell";
const ADB_ARG_CAT: &str = "cat";
const FLEET_PLACEHOLDER_BASE_OCTET: usize = 100;
const FLEET_PLACEHOLDER_SUBNET: &str = "192.168.1";
const FLEET_PLACEHOLDER_PORT: u16 = 8080;
const DEFAULT_RANK_LINK_MBPS_U32: u32 = 1_000;
const TIMEOUT_POLL_INTERVAL_MS: u64 = 25;

/// Maximum number of concurrent per-device ADB probes (`<= 8` to avoid host USB/ADB saturation).
pub const MAX_CONCURRENT_ADB_PROBES: usize = 8;
/// Strict per-device wall-clock timeout for live ADB probe subprocesses (`6s`).
pub const ADB_PROBE_DEVICE_TIMEOUT_SECS: u64 = 6;

/// Probes online Android devices' `/proc/meminfo` via an injectable `run_adb` closure.
///
/// Backwards-compatible with mocks implementing only `["devices"]` and
/// `["-s", serial, "shell", "cat", "/proc/meminfo"]`. Strictly enforces `--exclude-serial`
/// before issuing any `adb -s` command and tolerates individual mid-probe device failures
/// while failing loudly if zero usable phones remain.
///
/// # Errors
/// Returns [`Error::Config`] if serial validation fails, `adb devices` fails, or zero usable phones remain.
pub fn probe_adb_fleet_with_runner<F>(
    requested_serials: &[String],
    excluded_serials: &[String],
    mut run_adb: F,
) -> Result<Vec<ProbedAdbPhone>>
where
    F: FnMut(&[&str]) -> Result<String>,
{
    let (_req, _excl) = prevalidate_serial_flags(requested_serials, excluded_serials)?;
    let devices_out = run_adb(&[ADB_ARG_DEVICES])?;
    let discovered = parse_adb_devices_output(&devices_out);
    let targets = resolve_adb_probe_serials(&discovered, requested_serials, excluded_serials)?;

    let mut phones = Vec::with_capacity(targets.len());
    let mut skipped = Vec::new();
    for serial in targets {
        match run_adb(&[
            ADB_ARG_SERIAL,
            serial.as_str(),
            ADB_ARG_SHELL,
            ADB_ARG_CAT,
            PROC_MEMINFO_PATH,
        ]) {
            Ok(raw_meminfo) => {
                match parse_batched_adb_probe_output(&serial, &raw_meminfo, None, None) {
                    Ok(phone) => phones.push(phone),
                    Err(err) => {
                        tracing::warn!(serial = %serial, error = %err, "Skipping ADB device with invalid meminfo");
                        skipped.push(SkippedAdbPhone {
                            serial,
                            reason: err.to_string(),
                        });
                    }
                }
            }
            Err(err) => {
                tracing::warn!(serial = %serial, error = %err, "Skipping unreachable ADB device mid-probe");
                skipped.push(SkippedAdbPhone {
                    serial,
                    reason: err.to_string(),
                });
            }
        }
    }
    if phones.is_empty() {
        let reasons = skipped
            .iter()
            .map(|s| format!("{} ({})", s.serial, s.reason))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(Error::Config(format!(
            "`--adb-probe` found zero usable online ADB devices after probing: {reasons}"
        )));
    }
    Ok(phones)
}

/// Probes connected Android phones using the rich single-command protocol (`devices -l`,
/// read-only `forward --list`, batched per-device probe, and USB speed lookup) via injectable closures.
///
/// # Errors
/// Returns [`Error::Config`] if serial flags conflict, `adb devices -l` fails, explicit `--serials`
/// are missing, or zero usable phones remain after skipping unreachable/offline devices.
pub fn probe_adb_fleet_rich_with_runner<F, S>(
    requested_serials: &[String],
    excluded_serials: &[String],
    mut run_adb: F,
    mut usb_speed_lookup: S,
) -> Result<AdbFleetProbeReport>
where
    F: FnMut(&[&str]) -> Result<String>,
    S: FnMut(&str) -> Option<u32>,
{
    let (_req, excluded_set) = prevalidate_serial_flags(requested_serials, excluded_serials)?;
    let devices_out = run_adb(&[ADB_ARG_DEVICES, ADB_ARG_LONG])?;
    let all_descriptors = parse_adb_devices_long_output(&devices_out);

    let mut skipped = Vec::new();
    let mut online_serials = Vec::new();
    let mut descriptor_by_serial = BTreeMap::new();
    for desc in all_descriptors {
        if desc.state == ADB_DEVICE_STATE_ONLINE {
            online_serials.push(desc.serial.clone());
            descriptor_by_serial.insert(desc.serial.clone(), desc);
        } else if !excluded_set.contains(&desc.serial) {
            skipped.push(SkippedAdbPhone {
                serial: desc.serial,
                reason: format!("device state is '{}' (not online)", desc.state),
            });
        }
    }

    let targets = resolve_adb_probe_serials(&online_serials, requested_serials, excluded_serials)?;

    let foreign_forwards = match run_adb(&[ADB_ARG_FORWARD, ADB_ARG_LIST]) {
        Ok(raw_fwds) => parse_adb_forward_list_output(&raw_fwds),
        Err(err) => {
            tracing::debug!(error = %err, "Read-only `adb forward --list` skipped during probe");
            Vec::new()
        }
    };

    let mut phones = Vec::with_capacity(targets.len());
    for serial in targets {
        let usb_port = descriptor_by_serial
            .get(&serial)
            .and_then(|d| d.usb_port.clone());
        let usb_link_mbps = usb_port.as_deref().and_then(&mut usb_speed_lookup);
        match run_adb(&[
            ADB_ARG_SERIAL,
            serial.as_str(),
            ADB_ARG_SHELL,
            ADB_BATCHED_PROBE_SHELL_CMD,
        ]) {
            Ok(raw_probe) => {
                match parse_batched_adb_probe_output(&serial, &raw_probe, usb_port, usb_link_mbps) {
                    Ok(phone) => phones.push(phone),
                    Err(err) => {
                        tracing::warn!(serial = %serial, error = %err, "Skipping ADB device with invalid probe output");
                        skipped.push(SkippedAdbPhone {
                            serial,
                            reason: err.to_string(),
                        });
                    }
                }
            }
            Err(err) => {
                tracing::warn!(serial = %serial, error = %err, "Skipping ADB device that failed or timed out mid-probe");
                skipped.push(SkippedAdbPhone {
                    serial,
                    reason: err.to_string(),
                });
            }
        }
    }

    if phones.is_empty() {
        let reasons = skipped
            .iter()
            .map(|s| format!("{} ({})", s.serial, s.reason))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(Error::Config(format!(
            "`--adb-probe` found zero usable online ADB devices: {reasons}"
        )));
    }
    let advisories = build_probe_advisories(&phones, &skipped, &foreign_forwards, &excluded_set);
    Ok(AdbFleetProbeReport {
        phones,
        skipped,
        foreign_forwards,
        advisories,
    })
}

fn run_adb_with_timeout(adb_args: &[&str], timeout: Duration) -> Result<String> {
    let mut child = Command::new(ADB_BIN)
        .args(adb_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            Error::Config(format!(
                "failed executing `{ADB_BIN} {}`: {err}",
                adb_args.join(" ")
            ))
        })?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe
            && let Err(err) = pipe.read_to_end(&mut buf)
        {
            tracing::trace!(error = %err, "Failed reading adb stdout pipe");
        }
        buf
    });
    let stderr_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe
            && let Err(err) = pipe.read_to_end(&mut buf)
        {
            tracing::trace!(error = %err, "Failed reading adb stderr pipe");
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(exit_status)) => break exit_status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    if let Err(kill_err) = child.kill() {
                        tracing::debug!(error = %kill_err, "Failed killing timed-out adb child");
                    }
                    if let Err(wait_err) = child.wait() {
                        tracing::debug!(error = %wait_err, "Failed reaping timed-out adb child");
                    }
                    if let Err(_panic) = stdout_reader.join() {
                        tracing::trace!("adb stdout reader thread panicked after timeout");
                    }
                    if let Err(_panic) = stderr_reader.join() {
                        tracing::trace!("adb stderr reader thread panicked after timeout");
                    }
                    return Err(Error::Config(format!(
                        "`{ADB_BIN} {}` timed out after {}s",
                        adb_args.join(" "),
                        timeout.as_secs()
                    )));
                }
                thread::sleep(Duration::from_millis(TIMEOUT_POLL_INTERVAL_MS));
            }
            Err(err) => {
                return Err(Error::Config(format!(
                    "failed polling `{ADB_BIN} {}`: {err}",
                    adb_args.join(" ")
                )));
            }
        }
    };

    let stdout_bytes = match stdout_reader.join() {
        Ok(bytes) => bytes,
        Err(_panic) => {
            tracing::warn!("adb stdout reader thread panicked");
            Vec::new()
        }
    };
    let stderr_bytes = match stderr_reader.join() {
        Ok(bytes) => bytes,
        Err(_panic) => {
            tracing::warn!("adb stderr reader thread panicked");
            Vec::new()
        }
    };

    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(Error::Config(format!(
            "`{ADB_BIN} {}` failed with status {:?}: {}",
            adb_args.join(" "),
            status.code(),
            stderr.trim()
        )));
    }
    String::from_utf8(stdout_bytes).map_err(|err| {
        Error::Config(format!(
            "`{ADB_BIN} {}` returned non-UTF-8 stdout: {err}",
            adb_args.join(" ")
        ))
    })
}

/// Probes live connected Android devices concurrently (bounded `<= 8` workers, strict `6s` timeout
/// per device) and returns the full [`AdbFleetProbeReport`].
///
/// # Errors
/// Returns [`Error::Config`] if serial validation fails, `adb devices -l` fails, or zero usable phones remain.
pub fn probe_adb_fleet_live_report(
    requested_serials: &[String],
    excluded_serials: &[String],
) -> Result<AdbFleetProbeReport> {
    let (_req, excluded_set) = prevalidate_serial_flags(requested_serials, excluded_serials)?;
    let timeout = Duration::from_secs(ADB_PROBE_DEVICE_TIMEOUT_SECS);
    let devices_out = run_adb_with_timeout(&[ADB_ARG_DEVICES, ADB_ARG_LONG], timeout)?;
    let all_descriptors = parse_adb_devices_long_output(&devices_out);

    let mut skipped = Vec::new();
    let mut online_serials = Vec::new();
    let mut descriptor_by_serial = BTreeMap::new();
    for desc in all_descriptors {
        if desc.state == ADB_DEVICE_STATE_ONLINE {
            online_serials.push(desc.serial.clone());
            descriptor_by_serial.insert(desc.serial.clone(), desc);
        } else if !excluded_set.contains(&desc.serial) {
            skipped.push(SkippedAdbPhone {
                serial: desc.serial,
                reason: format!("device state is '{}' (not online)", desc.state),
            });
        }
    }

    let targets = resolve_adb_probe_serials(&online_serials, requested_serials, excluded_serials)?;

    let foreign_forwards = match run_adb_with_timeout(&[ADB_ARG_FORWARD, ADB_ARG_LIST], timeout) {
        Ok(raw_fwds) => parse_adb_forward_list_output(&raw_fwds),
        Err(err) => {
            tracing::debug!(error = %err, "Read-only `adb forward --list` skipped during live probe");
            Vec::new()
        }
    };

    let work_items: VecDeque<(usize, String, Option<String>)> = targets
        .iter()
        .enumerate()
        .map(|(idx, serial)| {
            let usb_port = descriptor_by_serial
                .get(serial)
                .and_then(|d| d.usb_port.clone());
            (idx, serial.clone(), usb_port)
        })
        .collect();
    let queue = Mutex::new(work_items);
    let probed_results: Mutex<Vec<(usize, std::result::Result<ProbedAdbPhone, SkippedAdbPhone>)>> =
        Mutex::new(Vec::with_capacity(targets.len()));
    let worker_count = targets.len().clamp(1, MAX_CONCURRENT_ADB_PROBES);

    thread::scope(|scope| {
        for _worker in 0..worker_count {
            scope.spawn(|| loop {
                let next_item = match queue.lock() {
                    Ok(mut guard) => guard.pop_front(),
                    Err(poisoned) => poisoned.into_inner().pop_front(),
                };
                let Some((idx, serial, usb_port)) = next_item else {
                    break;
                };
                let usb_link_mbps = usb_port.as_deref().and_then(read_linux_usb_speed_mbps);
                let outcome = match run_adb_with_timeout(
                    &[
                        ADB_ARG_SERIAL,
                        serial.as_str(),
                        ADB_ARG_SHELL,
                        ADB_BATCHED_PROBE_SHELL_CMD,
                    ],
                    timeout,
                ) {
                    Ok(raw) => {
                        match parse_batched_adb_probe_output(&serial, &raw, usb_port, usb_link_mbps)
                        {
                            Ok(phone) => Ok(phone),
                            Err(err) => {
                                tracing::warn!(serial = %serial, error = %err, "Skipping ADB device with invalid probe payload");
                                Err(SkippedAdbPhone {
                                    serial,
                                    reason: err.to_string(),
                                })
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(serial = %serial, error = %err, "Skipping ADB device that failed or timed out during live probe");
                        Err(SkippedAdbPhone {
                            serial,
                            reason: err.to_string(),
                        })
                    }
                };
                match probed_results.lock() {
                    Ok(mut guard) => guard.push((idx, outcome)),
                    Err(poisoned) => poisoned.into_inner().push((idx, outcome)),
                }
            });
        }
    });

    let mut ordered = match probed_results.into_inner() {
        Ok(items) => items,
        Err(poisoned) => poisoned.into_inner(),
    };
    ordered.sort_by_key(|(idx, _outcome)| *idx);

    let mut phones = Vec::with_capacity(ordered.len());
    for (_idx, outcome) in ordered {
        match outcome {
            Ok(phone) => phones.push(phone),
            Err(skip) => skipped.push(skip),
        }
    }

    if phones.is_empty() {
        let reasons = skipped
            .iter()
            .map(|s| format!("{} ({})", s.serial, s.reason))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(Error::Config(format!(
            "`--adb-probe` found zero usable online ADB devices: {reasons}"
        )));
    }
    let advisories = build_probe_advisories(&phones, &skipped, &foreign_forwards, &excluded_set);
    Ok(AdbFleetProbeReport {
        phones,
        skipped,
        foreign_forwards,
        advisories,
    })
}

/// Probes live connected Android devices using the host `adb` binary.
///
/// # Errors
/// Returns [`Error::Config`] if `adb` cannot be executed, exits non-zero, or zero usable devices remain.
pub fn probe_adb_fleet_live(
    requested_serials: &[String],
    excluded_serials: &[String],
) -> Result<Vec<ProbedAdbPhone>> {
    Ok(probe_adb_fleet_live_report(requested_serials, excluded_serials)?.phones)
}

/// Converts [`ProbedAdbPhone`] snapshots into priority-ranked [`PhoneNodeSpec`] entries.
///
/// Ranks idle/modern-SDK (`2 GiB` SSBO) phones ahead of legacy-SDK (`256 MiB` SSBO) or busy
/// devices, returning `(specs, node_name -> serial, node_name -> ProbedAdbPhone)`.
#[must_use]
pub fn probed_phones_to_ranked_node_specs(
    phones: &[ProbedAdbPhone],
    sort_by_ram: bool,
) -> (
    Vec<PhoneNodeSpec>,
    BTreeMap<String, String>,
    BTreeMap<String, ProbedAdbPhone>,
) {
    let rank_inputs: Vec<FleetNodeRankInput> = phones
        .iter()
        .enumerate()
        .map(|(original_index, phone)| {
            let link_mbps = match phone.usb_link_mbps {
                Some(mbps) if mbps > 0 => mbps,
                _ => DEFAULT_RANK_LINK_MBPS_U32,
            };
            FleetNodeRankInput {
                original_index,
                android_sdk_level: phone.android_sdk_level,
                usable_ram_bytes: phone.usable_ram_bytes,
                link_mbps,
                active_flm_serve: phone.active_flm_serve,
            }
        })
        .collect();
    let ranked_indices = rank_fleet_node_indices(&rank_inputs, sort_by_ram);

    let mut specs = Vec::with_capacity(phones.len());
    let mut serial_map = BTreeMap::new();
    let mut meta_map = BTreeMap::new();
    for (slot_idx, orig_idx) in ranked_indices.into_iter().enumerate() {
        let Some(phone) = phones.get(orig_idx) else {
            continue;
        };
        let host_octet = FLEET_PLACEHOLDER_BASE_OCTET.saturating_add(slot_idx);
        let name = format!("phone-{slot_idx:02}");
        let url =
            format!("http://{FLEET_PLACEHOLDER_SUBNET}.{host_octet}:{FLEET_PLACEHOLDER_PORT}");
        let link_mbps = match phone.usb_link_mbps {
            Some(mbps) if mbps > 0 => f64::from(mbps),
            _ => DEFAULT_PHONE_LINK_MBPS,
        };
        serial_map.insert(name.clone(), phone.serial.clone());
        meta_map.insert(name.clone(), phone.clone());
        specs.push(PhoneNodeSpec {
            name,
            url,
            token_ref: None,
            usable_ram_bytes: phone.usable_ram_bytes,
            mem_bw_gbps: DEFAULT_PHONE_MEM_BW_GBPS,
            link_rtt_ms: DEFAULT_PHONE_LINK_RTT_MS,
            link_mbps,
            is_head_candidate: true,
            free_disk_bytes: phone.free_disk_bytes,
            max_storage_binding_bytes: android_sdk_vulkan_ssbo_limit_bytes(phone.android_sdk_level),
            ..PhoneNodeSpec::default()
        });
    }
    (specs, serial_map, meta_map)
}

/// Converts [`ProbedAdbPhone`] snapshots into canonical [`PhoneNodeSpec`]s (`phone-00`..`phone-NN`)
/// alongside the exact `node_name -> serial` map.
#[must_use]
pub fn probed_phones_to_node_specs(
    phones: &[ProbedAdbPhone],
) -> (Vec<PhoneNodeSpec>, BTreeMap<String, String>) {
    let (specs, serial_map, _meta) = probed_phones_to_ranked_node_specs(phones, false);
    (specs, serial_map)
}

#[cfg(test)]
mod tests {
    use flm_common::plan::{VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES, VULKAN_SSBO_LIMIT_SDK37_BYTES};

    use super::*;

    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn parse_proc_meminfo_bytes_extracts_exact_total_and_available() {
        let raw = "\
MemTotal:       12582912 kB
MemFree:          409600 kB
MemAvailable:    7340032 kB
Buffers:          131072 kB
";
        let (total, avail) = parse_proc_meminfo_bytes(raw).expect("valid /proc/meminfo");
        assert_eq!(total, 12 * GIB);
        assert_eq!(avail, 7 * GIB);

        assert!(parse_proc_meminfo_bytes("MemTotal: 12582912 kB\n").is_err());
        assert!(parse_proc_meminfo_bytes("MemTotal: 0 kB\nMemAvailable: 1024 kB\n").is_err());
        assert!(
            parse_proc_meminfo_bytes("MemTotal: notanint kB\nMemAvailable: 1024 kB\n").is_err()
        );
    }

    #[test]
    fn compute_adb_usable_ram_bytes_matches_android_leave_free_headroom() {
        let healthy = compute_adb_usable_ram_bytes(12 * GIB, 7 * GIB);
        assert_eq!(healthy, 7 * GIB - ((7 * GIB) >> 2));
        assert_eq!(healthy, 5 * GIB + 256 * MIB);

        let starved = compute_adb_usable_ram_bytes(12 * GIB, 665 * MIB);
        assert_eq!(starved, 153 * MIB);

        let almost_empty = compute_adb_usable_ram_bytes(16 * GIB, 15 * GIB);
        assert_eq!(almost_empty, 12 * GIB);
    }

    #[test]
    fn parse_devices_long_forwards_and_batched_probe_payload() {
        let long_out = "\
List of devices attached
SER_SDK33              device usb:2-2.2.1 product:felix model:Pixel_Fold device:felix transport_id:1
SER_SDK37              device usb:4-1.3.4.3 product:felix model:Pixel_Fold device:felix transport_id:2
SER_OFFLINE            offline usb:4-1.3.4.4 transport_id:3
";
        let descriptors = parse_adb_devices_long_output(long_out);
        assert_eq!(descriptors.len(), 3);
        assert_eq!(descriptors[0].usb_port.as_deref(), Some("2-2.2.1"));
        assert_eq!(descriptors[0].usb_bus.as_deref(), Some("2"));
        assert_eq!(descriptors[1].usb_port.as_deref(), Some("4-1.3.4.3"));
        assert_eq!(descriptors[1].usb_bus.as_deref(), Some("4"));
        assert_eq!(descriptors[2].state, "offline");

        let fwd_out = "\
SER_SDK37 tcp:19998 localabstract:chrome_devtools_remote
SER_SDK33 tcp:18080 tcp:18080
";
        let fwds = parse_adb_forward_list_output(fwd_out);
        assert_eq!(fwds.len(), 2);
        assert_eq!(fwds[0].local_spec, "tcp:19998");
        assert_eq!(fwds[0].remote_spec, "localabstract:chrome_devtools_remote");

        assert_eq!(parse_linux_usb_sysfs_speed_mbps("10000\n"), Some(10_000));
        assert_eq!(parse_linux_usb_sysfs_speed_mbps("5000"), Some(5_000));
        assert_eq!(parse_linux_usb_sysfs_speed_mbps("480"), Some(480));
        assert_eq!(parse_linux_usb_sysfs_speed_mbps("0"), None);

        let batched = "\
MemTotal:       12582912 kB
MemAvailable:    7340032 kB
SwapTotal:       3145728 kB
SwapFree:        2097152 kB
__FLM_SDK__=37
__FLM_DF__
Filesystem      1K-blocks     Used Available Use% Mounted on
/dev/block/dm-5 240000000 40000000 180000000  19% /data/local/tmp
__FLM_BATT__
  level: 82
  temperature: 345
__FLM_FLM__
12844
";
        let parsed = parse_batched_adb_probe_output(
            "SER_SDK37",
            batched,
            Some("4-1.3.4.3".to_owned()),
            Some(10_000),
        )
        .expect("parse batched probe");
        assert_eq!(parsed.mem_total_bytes, 12 * GIB);
        assert_eq!(parsed.mem_available_bytes, 7 * GIB);
        assert_eq!(parsed.swap_total_bytes, Some(3 * GIB));
        assert_eq!(parsed.swap_free_bytes, Some(2 * GIB));
        assert_eq!(parsed.android_sdk_level, Some(37));
        assert_eq!(parsed.free_disk_bytes, Some(180_000_000 * KIB));
        assert_eq!(parsed.battery_temp_celsius, Some(34.5));
        assert!(parsed.active_flm_serve);
        assert_eq!(parsed.usb_bus.as_deref(), Some("4"));
        assert_eq!(parsed.usb_link_mbps, Some(10_000));
    }

    #[test]
    fn probe_adb_fleet_strictly_excludes_serial_before_any_adb_s_call() {
        let mut invoked_cmds: Vec<Vec<String>> = Vec::new();
        let phones = probe_adb_fleet_with_runner(
            &[],
            &["EXCL_BUSY_BENCH".to_owned()],
            |args| {
                invoked_cmds.push(args.iter().map(|s| (*s).to_owned()).collect());
                if args == ["devices"] {
                    return Ok(
                        "List of devices attached\nSER_A\tdevice\nEXCL_BUSY_BENCH\tdevice\nSER_B\tdevice\nSER_OFFLINE\toffline\n"
                            .to_owned(),
                    );
                }
                if args.len() >= 2 && args[0] == "-s" {
                    assert_ne!(
                        args[1], "EXCL_BUSY_BENCH",
                        "excluded serial must NEVER receive an `adb -s` invocation"
                    );
                    let avail_kib = if args[1] == "SER_A" {
                        7 * 1024 * 1024
                    } else {
                        665 * 1024
                    };
                    return Ok(format!(
                        "MemTotal: 12582912 kB\nMemAvailable: {avail_kib} kB\n"
                    ));
                }
                Err(Error::Config(format!("unexpected adb args: {args:?}")))
            },
        )
        .expect("probe_adb_fleet_with_runner must succeed");

        assert_eq!(phones.len(), 2);
        assert_eq!(phones[0].serial, "SER_A");
        assert_eq!(phones[0].usable_ram_bytes, 5 * GIB + 256 * MIB);
        assert_eq!(phones[1].serial, "SER_B");
        assert_eq!(phones[1].usable_ram_bytes, 153 * MIB);
        assert!(
            invoked_cmds
                .iter()
                .all(|cmd| !cmd.iter().any(|tok| tok == "EXCL_BUSY_BENCH")),
            "no adb call may reference excluded serial: {invoked_cmds:?}"
        );

        let mut called_on_conflict = false;
        let conflict_err = probe_adb_fleet_with_runner(
            &["SER_A,EXCL_BUSY_BENCH".to_owned()],
            &["EXCL_BUSY_BENCH".to_owned()],
            |_args| {
                called_on_conflict = true;
                Ok(String::new())
            },
        )
        .expect_err("serial conflict must fail closed");
        assert!(!called_on_conflict);
        assert!(conflict_err.to_string().contains("EXCL_BUSY_BENCH"));
    }

    #[test]
    fn rich_probe_skips_midprobe_timeout_and_ranks_sdk37_ahead_of_sdk33_and_busy() {
        let report = probe_adb_fleet_rich_with_runner(
            &[],
            &["SER_EXCL".to_owned()],
            |args| {
                if args == ["devices", "-l"] {
                    return Ok("\
List of devices attached
SER_SDK33    device usb:2-2.1 model:Pixel_Fold
SER_DROP     device usb:2-2.2 model:Pixel_Fold
SER_BUSY     device usb:4-1.1 model:Pixel_Fold
SER_SDK37    device usb:4-1.2 model:Pixel_Fold
SER_EXCL     device usb:4-1.3 model:Pixel_Fold
SER_OFFLINE  offline usb:4-1.4
"
                    .to_owned());
                }
                if args == ["forward", "--list"] {
                    return Ok(
                        "SER_SDK37 tcp:19998 localabstract:chrome_devtools_remote\n".to_owned(),
                    );
                }
                if args.len() == 4 && args[0] == "-s" && args[2] == "shell" {
                    assert_ne!(args[1], "SER_EXCL");
                    if args[1] == "SER_DROP" {
                        return Err(Error::Config("device timed out after 6s".to_owned()));
                    }
                    let (sdk, flm_pid) = match args[1] {
                        "SER_SDK33" => (33, ""),
                        "SER_BUSY" => (37, "9012"),
                        _ => (37, ""),
                    };
                    return Ok(format!(
                        "MemTotal: 12582912 kB\nMemAvailable: 7340032 kB\n__FLM_SDK__={sdk}\n__FLM_DF__\n/dev/dm 200000000 10000000 190000000 5% /data/local/tmp\n__FLM_BATT__\n  temperature: 310\n__FLM_FLM__\n{flm_pid}\n"
                    ));
                }
                Err(Error::Config(format!("unexpected args: {args:?}")))
            },
            |port| if port.starts_with("4-") { Some(10_000) } else { Some(5_000) },
        )
        .expect("rich probe should succeed with healthy peers");

        assert_eq!(report.phones.len(), 3);
        assert_eq!(report.skipped.len(), 2);
        assert_eq!(report.foreign_forwards.len(), 1);
        assert!(
            report
                .advisories
                .iter()
                .any(|a| a.contains("chrome_devtools_remote")),
            "foreign forward advisory missing: {:?}",
            report.advisories
        );

        let (specs, serial_map, _meta) = probed_phones_to_ranked_node_specs(&report.phones, true);
        assert_eq!(
            serial_map.get("phone-00").map(String::as_str),
            Some("SER_SDK37")
        );
        assert_eq!(
            specs[0].max_storage_binding_bytes,
            Some(VULKAN_SSBO_LIMIT_SDK37_BYTES)
        );
        assert!((specs[0].link_mbps - 10_000.0).abs() < f64::EPSILON);
        assert_eq!(
            serial_map.get("phone-01").map(String::as_str),
            Some("SER_SDK33")
        );
        assert_eq!(
            specs[1].max_storage_binding_bytes,
            Some(VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES)
        );
        assert!((specs[1].link_mbps - 5_000.0).abs() < f64::EPSILON);
        assert_eq!(
            serial_map.get("phone-02").map(String::as_str),
            Some("SER_BUSY")
        );
    }
}
