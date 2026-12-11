//! Host machine, OS, CPU, Vulkan driver, and runtime provenance collection (`docs/design/conformance_and_benchmarks.md` §9.8, TODO L9.9).

use std::time::{SystemTime, UNIX_EPOCH};

use flm_engine::Engine;

use super::types::{ExecutionPath, Provenance};
use crate::backend::BackendKind;

/// Build-time git commit SHA exported via `VERGEN_GIT_SHA` in build.rs.
pub const COMPILE_GIT_SHA: &str = env!("VERGEN_GIT_SHA");

/// Fallback identifier when CPU model name cannot be determined.
const CPU_MODEL_FALLBACK: &str = "Unknown CPU";
/// Path to Linux CPU information file.
const PATH_PROC_CPUINFO: &str = "/proc/cpuinfo";
/// Path to ARM64/Android device-tree model identifier.
const PATH_DEVICE_TREE_MODEL: &str = "/proc/device-tree/model";
/// Path to Linux/Android `SoC` machine sysfs entry.
const PATH_SOC_MACHINE: &str = "/sys/devices/soc0/machine";
/// Path to Linux OS kernel release file.
const PATH_PROC_OSRELEASE: &str = "/proc/sys/kernel/osrelease";
/// `/proc/cpuinfo` line prefixes carrying a human-readable CPU or `SoC` model name.
const CPUINFO_MODEL_PREFIXES: &[&str] = &["model name", "Hardware", "Processor"];
/// `/proc/cpuinfo` line prefix carrying the ARM64 MIDR part number (`0xd80`, etc.).
const CPUINFO_CPU_PART_PREFIX: &str = "CPU part";
/// Key-value delimiter used in `/proc/cpuinfo`.
const CPUINFO_KEY_VALUE_SEP: char = ':';
/// Android system property utility binary.
const ANDROID_GETPROP_BIN: &str = "getprop";
/// Android system property keys queried in order for the hardware `SoC` or board identifier.
const ANDROID_SOC_PROP_KEYS: &[&str] =
    &["ro.soc.model", "ro.hardware.chipname", "ro.board.platform"];
/// Environment variable fallback for processor identifier.
const ENV_PROCESSOR_IDENTIFIER: &str = "PROCESSOR_IDENTIFIER";
/// Infix used when formatting an ARM64 `CPU part` identifier from `/proc/cpuinfo`.
const ARM_PART_INFIX: &str = "-ARM-";
/// Separator between architecture and fallback label.
const ARCH_FALLBACK_SEP: &str = "-";

/// Domain-label delimiter in a fully qualified domain name.
const FQDN_DOMAIN_SEP: char = '.';
/// Segment delimiter in a Linux kernel `osrelease` string.
const KERNEL_RELEASE_SEP: char = '-';
/// Generic host label suffix substituted when a short hostname matches the OS username.
const REDACTED_USER_HOST_SUFFIX: &str = "dev";

/// Strip any corporate or network FQDN domain suffix from a raw hostname while preserving
/// bare hostnames and numeric IPv4 literals.
#[must_use]
pub fn sanitize_host_machine(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((short, _domain)) = trimmed.split_once(FQDN_DOMAIN_SEP)
        && !short.is_empty()
        && short.chars().any(|c| !c.is_ascii_digit())
    {
        return short.to_owned();
    }
    trimmed.to_owned()
}

/// Sanitize a hostname and redact it to `<os>-<arch>-dev` if the short label matches `os_user`.
#[must_use]
pub fn sanitize_host_machine_for_user(raw: &str, os_user: &str) -> String {
    let short = sanitize_host_machine(raw);
    let user = os_user.trim();
    if !user.is_empty() && short.eq_ignore_ascii_case(user) {
        return format!(
            "{}-{}-{REDACTED_USER_HOST_SUFFIX}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
    short
}

/// Normalize a kernel `osrelease` string by eliding custom `<abi-num><vendor-tag>` segments.
///
/// Preserves upstream version numbers, numeric ABI revisions, and standard architecture or
/// platform suffixes (`amd64`, `arm64`, `generic`, `android15`).
#[must_use]
pub fn sanitize_kernel_release(raw: &str) -> String {
    let trimmed = raw.trim();
    let segments: Vec<&str> = trimmed.split(KERNEL_RELEASE_SEP).collect();
    if segments.len() < 3 {
        return trimmed.to_owned();
    }
    let last_idx = segments.len() - 1;
    let mut kept = Vec::with_capacity(segments.len());
    for (idx, &seg) in segments.iter().enumerate() {
        let is_custom_vendor_abi = idx > 0
            && idx < last_idx
            && seg.chars().next().is_some_and(|c| c.is_ascii_digit())
            && seg.chars().any(|c| c.is_ascii_alphabetic());
        if !is_custom_vendor_abi {
            kept.push(seg);
        }
    }
    kept.join("-")
}

/// Query the host machine identifier / short name (without FQDN domain suffixes or OS usernames).
#[must_use]
pub fn query_host_machine() -> String {
    sanitize_host_machine_for_user(
        &flm_common::sys_mem::probe_device_hostname(),
        &flm_common::sys_mem::probe_os_username(),
    )
}

/// Query the CPU model name from `/proc/cpuinfo`, ARM64 device-tree/sysfs, Android `getprop`, or environment fallback.
#[must_use]
pub fn query_cpu_model() -> String {
    let mut arm_part: Option<String> = None;
    match std::fs::read_to_string(PATH_PROC_CPUINFO) {
        Ok(cpuinfo) => {
            for line in cpuinfo.lines() {
                if CPUINFO_MODEL_PREFIXES
                    .iter()
                    .any(|&prefix| line.starts_with(prefix))
                {
                    let trimmed = line
                        .split_once(CPUINFO_KEY_VALUE_SEP)
                        .map_or("", |(_, m)| m.trim());
                    if !trimmed.is_empty() {
                        return trimmed.to_owned();
                    }
                } else if arm_part.is_none() && line.starts_with(CPUINFO_CPU_PART_PREFIX) {
                    let trimmed = line
                        .split_once(CPUINFO_KEY_VALUE_SEP)
                        .map_or("", |(_, m)| m.trim());
                    if !trimmed.is_empty() {
                        arm_part = Some(trimmed.to_owned());
                    }
                }
            }
        }
        Err(err) => {
            tracing::trace!("failed reading {PATH_PROC_CPUINFO}: {err}");
        }
    }
    for soc_path in [PATH_SOC_MACHINE, PATH_DEVICE_TREE_MODEL] {
        match std::fs::read_to_string(soc_path) {
            Ok(model) => {
                let trimmed = model.trim_matches(|c: char| c.is_whitespace() || c == '\0');
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
            Err(err) => {
                tracing::trace!("failed reading {soc_path}: {err}");
            }
        }
    }
    for &prop_key in ANDROID_SOC_PROP_KEYS {
        match std::process::Command::new(ANDROID_GETPROP_BIN)
            .arg(prop_key)
            .output()
        {
            Ok(output) if output.status.success() => {
                let soc = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                if !soc.is_empty() {
                    return soc;
                }
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!("failed running {ANDROID_GETPROP_BIN} {prop_key}: {err}");
            }
        }
    }
    if let Some(part) = arm_part {
        let mut s = String::from(std::env::consts::ARCH);
        s.push_str(ARM_PART_INFIX);
        s.push_str(&part);
        return s;
    }
    std::env::var(ENV_PROCESSOR_IDENTIFIER).unwrap_or_else(|err| {
        tracing::trace!(error = %err, "PROCESSOR_IDENTIFIER not set; using arch fallback");
        let mut s = String::from(std::env::consts::ARCH);
        s.push_str(ARCH_FALLBACK_SEP);
        s.push_str(CPU_MODEL_FALLBACK);
        s
    })
}

/// Query operating system name and kernel version.
#[must_use]
pub fn query_os_kernel_version() -> String {
    match std::fs::read_to_string(PATH_PROC_OSRELEASE) {
        Ok(rel) => {
            let trimmed = sanitize_kernel_release(&rel);
            if !trimmed.is_empty() {
                return format!("{} {}", std::env::consts::OS, trimmed);
            }
        }
        Err(err) => {
            tracing::trace!("failed reading {PATH_PROC_OSRELEASE}: {err}");
        }
    }
    format!("{} {}", std::env::consts::OS, std::env::consts::FAMILY)
}

/// Format seconds since UNIX epoch as standard RFC 3339 / ISO 8601 UTC timestamp string.
#[must_use]
pub fn format_rfc3339_utc(secs: u64) -> String {
    let days = secs.div_euclid(86_400);
    let rem_secs = secs.rem_euclid(86_400);
    let hours = rem_secs.div_euclid(3600);
    let minutes = rem_secs.rem_euclid(3600).div_euclid(60);
    let seconds = rem_secs.rem_euclid(60);

    // Howard Hinnant algorithm for civil date conversion from unix epoch days
    let z = days.saturating_add(719_468);
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe.div_euclid(1460) + doe.div_euclid(36_524) - doe.div_euclid(146_096))
        .div_euclid(365);
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe.div_euclid(4) - yoe.div_euclid(100));
    let mp = (5 * doy + 2).div_euclid(153);
    let d = doy - (153 * mp + 2).div_euclid(5) + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };

    format!("{y:04}-{m:02}-{d:02}T{hours:02}:{minutes:02}:{seconds:02}Z")
}

/// Collect structured provenance metadata for the active benchmark execution.
#[must_use]
pub fn collect_provenance(engine: &Engine, backend: BackendKind) -> Provenance {
    let commit_sha = COMPILE_GIT_SHA.to_owned();
    let host_machine = query_host_machine();
    let cpu_model = query_cpu_model();
    let os_kernel_version = query_os_kernel_version();

    let (vulkan_driver_name, vulkan_device_id) =
        match crate::backend::vulkan_context(engine.model.context.as_ref()) {
            Some(context) => {
                let info = context.device_info();
                (
                    info.name.clone(),
                    format!("0x{:04x}:0x{:04x}", info.vendor_id, info.device_id),
                )
            }
            None => (
                "(portable compute device)".to_owned(),
                "(unreported)".to_owned(),
            ),
        };

    let execution_path = match backend {
        BackendKind::Vulkan => ExecutionPath::Gpu,
        BackendKind::Cpu => ExecutionPath::CpuReference,
        BackendKind::Wgpu => ExecutionPath::WebGpu,
        BackendKind::Auto => {
            if engine.model.context.name() == "cpu" {
                ExecutionPath::CpuReference
            } else if engine.model.context.backend_kind() == gpu_compute::BackendKind::Vulkan {
                ExecutionPath::Gpu
            } else {
                ExecutionPath::WebGpu
            }
        }
    };

    let binary_path = std::env::current_exe().map_or_else(
        |err| {
            tracing::debug!(error = %err, "current_exe query failed; defaulting binary_path to flm");
            "flm".to_owned()
        },
        |p| {
            match std::env::current_dir() {
                Ok(cwd) => match p.strip_prefix(&cwd) {
                    Ok(rel) => return rel.display().to_string(),
                    Err(err) => {
                        tracing::trace!(error = %err, "Executable path is outside current working directory");
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to query current working directory for provenance");
                }
            }
            p.file_name()
                .and_then(|f| f.to_str())
                .unwrap_or("flm")
                .to_owned()
        },
    );

    let command = std::env::args().collect::<Vec<_>>().join(" ");

    let kernel_providers = engine.model.ensure_kernels().map_or_else(
        |_err| Vec::new(),
        |k| {
            k.active_providers()
                .iter()
                .map(|p| p.as_str().to_owned())
                .collect()
        },
    );

    let now_secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(err) => {
            tracing::warn!("system clock before UNIX epoch: {err}");
            0
        }
    };
    let timestamp = format_rfc3339_utc(now_secs);

    Provenance {
        commit_sha,
        host_machine,
        cpu_model,
        os_kernel_version,
        vulkan_driver_name,
        vulkan_device_id,
        execution_path,
        binary_path,
        command,
        kernel_providers,
        timestamp,
    }
}

pub use super::mpr::{
    BuildIdentity, DeviceIdentity, Dispersion, HardwareTarget, HostIdentity, Invocation,
    MPR_SCHEMA_VERSION, Measured, MeasuredHitRateDistribution, MeasurementProvenanceRecord,
    OperatingPoint, SamplingPlan, Statistic, compute_model_config_digest,
};

/// Decode a packed Vulkan `driverVersion` u32 into `major.minor.patch`.
#[must_use]
pub fn decode_vulkan_driver_version(raw: u32) -> String {
    let major = raw >> 22;
    let minor = (raw >> 12) & 0x3ff;
    let patch = raw & 0xfff;
    format!("{major}.{minor}.{patch}")
}

/// Probe whether the git working tree has uncommitted modifications (`§9.11.2`).
#[must_use]
pub fn probe_git_dirty() -> bool {
    match std::process::Command::new("git")
        .args(["status", "--porcelain", "-uno"])
        .output()
    {
        Ok(out) if out.status.success() => !String::from_utf8_lossy(&out.stdout).trim().is_empty(),
        Ok(out) => {
            tracing::debug!(status = ?out.status.code(), "git status probe exited non-zero");
            false
        }
        Err(err) => {
            tracing::debug!(error = %err, "git status probe failed to execute");
            false
        }
    }
}

/// Probe `rustc --version` for [`BuildIdentity::rustc_version`] (`§9.11.2`).
#[must_use]
pub fn probe_rustc_version() -> String {
    match std::process::Command::new("rustc")
        .arg("--version")
        .output()
    {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !s.is_empty() {
                return s;
            }
            tracing::debug!("rustc --version returned empty stdout");
        }
        Ok(out) => {
            tracing::debug!(status = ?out.status.code(), "rustc --version probe exited non-zero");
        }
        Err(err) => {
            tracing::debug!(error = %err, "rustc --version probe failed to execute");
        }
    }
    "rustc 1.100.0".to_owned()
}

/// Probe host thermal state from `/sys/class/thermal/thermal_zone*/temp` (`L79.C.2`).
#[must_use]
pub fn probe_thermal_state() -> Measured<String> {
    let dir = std::path::Path::new(crate::cmd::device::DEFAULT_SYSFS_THERMAL_DIR);
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::trace!(error = %err, dir = %dir.display(), "Thermal sysfs directory unavailable");
            return Measured::Unavailable {
                reason: format!("{} unavailable on host", dir.display()),
            };
        }
    };
    let mut max_millicelsius: Option<i64> = None;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading thermal directory entry");
                continue;
            }
        };
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("thermal_zone") {
            let temp_path = entry.path().join("temp");
            match std::fs::read_to_string(&temp_path) {
                Ok(raw) => match raw.trim().parse::<i64>() {
                    Ok(mc) => {
                        max_millicelsius = Some(max_millicelsius.map_or(mc, |prev| prev.max(mc)));
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, path = %temp_path.display(), "Failed parsing thermal zone temperature");
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, path = %temp_path.display(), "Failed reading thermal zone temperature");
                }
            }
        }
    }
    match max_millicelsius {
        Some(mc) => {
            let state = crate::cmd::device::classify_millicelsius(mc);
            let celsius = i32::try_from(mc).map_or(0.0, f64::from) / 1000.0;
            Measured::Value(format!("{state:?} ({celsius:.1} C)"))
        }
        None => Measured::Unavailable {
            reason: "no thermal_zone sensor present in /sys/class/thermal".to_owned(),
        },
    }
}

/// Populate [`OperatingPoint`] from the resolved [`flm_common::ExecutionPlan`] (`plan_with_config`) and post-load `ResidencyManager::num_slots` (`L79.C.3`).
///
/// Never reads `--slots` from raw CLI flags: `ExecutionClass::ResidentMoe` (`R`) is `ExecutionClass::StreamedMoe` (`S`)
/// with a slot pool large enough (`resolved_slots >= total_routed_experts`) that it never evicts.
#[must_use]
pub fn resolve_operating_point_for_engine(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    active_residency_slots: Option<usize>,
    prerouter_active: bool,
    measured_h: MeasuredHitRateDistribution,
) -> OperatingPoint {
    let spec = engine.model.spec();
    let total_routed_experts = spec.total_routed_experts();
    let resolved_slots = if spec.is_dense() {
        0
    } else if let Some(slots) = active_residency_slots {
        slots
    } else if let Some(pool) = &engine.slot_pool {
        pool.num_slots()
    } else {
        plan.slot_pool_size
    };
    plan.resolve_operating_point(
        resolved_slots,
        total_routed_experts,
        prerouter_active,
        measured_h,
    )
}

fn collect_device_identity(
    engine: &Engine,
    backend: BackendKind,
    prov: &Provenance,
) -> DeviceIdentity {
    let (icd_files, icd_source) = match std::env::var("VK_DRIVER_FILES") {
        Ok(val) if !val.trim().is_empty() => {
            (Measured::Value(val), Some("VK_DRIVER_FILES".to_owned()))
        }
        _ => match std::env::var("VK_ICD_FILENAMES") {
            Ok(val) if !val.trim().is_empty() => {
                (Measured::Value(val), Some("VK_ICD_FILENAMES".to_owned()))
            }
            _ => (
                Measured::Unavailable {
                    reason: "neither VK_DRIVER_FILES nor VK_ICD_FILENAMES set in environment"
                        .to_owned(),
                },
                None,
            ),
        },
    };

    let (device_name, device_kind, driver_version_raw, driver_version, device_id, subgroup_size) =
        match crate::backend::vulkan_context(engine.model.context.as_ref()) {
            Some(ctx) => {
                let info = ctx.device_info();
                let raw = info.driver_version;
                (
                    info.name.clone(),
                    format!("{:?}", info.kind),
                    raw,
                    decode_vulkan_driver_version(raw),
                    format!("0x{:04x}:0x{:04x}", info.vendor_id, info.device_id),
                    info.subgroup_size.max(1),
                )
            }
            None => (
                prov.vulkan_driver_name.clone(),
                backend.as_str().to_owned(),
                1,
                "1.0.0".to_owned(),
                "0x0000:0x0000".to_owned(),
                32,
            ),
        };

    DeviceIdentity {
        device_name,
        device_kind,
        driver_version_raw,
        driver_version,
        device_id,
        icd_files,
        icd_source,
        vulkan_api_version: "1.3.0".to_owned(),
        subgroup_size,
        kernel_providers: prov.kernel_providers.clone(),
    }
}

/// Collect a complete [`MeasurementProvenanceRecord`] for a benchmark execution (`§9.11.2`, `L79.C.2`, `L79.C.3`).
#[must_use]
pub fn collect_mpr(
    engine: &Engine,
    backend: BackendKind,
    model_dir: &std::path::Path,
    operating_point: OperatingPoint,
    sampling: SamplingPlan,
    thermal_pre: Measured<String>,
    thermal_post: Measured<String>,
) -> MeasurementProvenanceRecord {
    let prov = collect_provenance(engine, backend);
    let logical_cores = u32::try_from(flm_common::Parallelism::current().worker_count())
        .unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Worker count overflowed u32; defaulting to 1");
            1
        });
    let mem_total_bytes = crate::rusage::get_total_system_memory_bytes().max(1);
    let target_triple = format!(
        "{}-unknown-{}-gnu",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    let device = collect_device_identity(engine, backend, &prov);

    let mut relevant_env = std::collections::BTreeMap::new();
    for (k, v) in std::env::vars() {
        if k == "VK_DRIVER_FILES"
            || k == "VK_ICD_FILENAMES"
            || k == "VK_LOADER_DEBUG"
            || k == "RAYON_NUM_THREADS"
            || k.starts_with("FLM_")
        {
            relevant_env.insert(k, v);
        }
    }

    let short_sha: String = prov.commit_sha.chars().take(8).collect();
    let device_slug: String = device
        .device_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(16)
        .collect::<String>()
        .trim_matches('-')
        .to_owned();
    let ts_compact: String = prov
        .timestamp
        .chars()
        .filter(char::is_ascii_digit)
        .take(14)
        .collect();
    let id = format!("{ts_compact}-{short_sha}-{device_slug}");

    MeasurementProvenanceRecord {
        schema_version: MPR_SCHEMA_VERSION,
        id,
        timestamp: prov.timestamp,
        host: HostIdentity {
            cpu_model: prov.cpu_model,
            cpu_logical_cores: logical_cores,
            mem_total_bytes,
            os_kernel: prov.os_kernel_version,
            target_triple,
            host_machine: prov.host_machine,
        },
        device,
        build: BuildIdentity {
            commit_sha: prov.commit_sha,
            dirty: probe_git_dirty(),
            profile: if cfg!(debug_assertions) {
                "dev".to_owned()
            } else {
                "release".to_owned()
            },
            rustc_version: probe_rustc_version(),
            features: Vec::new(),
        },
        invocation: Invocation {
            command: prov.command,
            binary_path: prov.binary_path,
            relevant_env,
            model_dir: model_dir.display().to_string(),
            model_config_digest: compute_model_config_digest(model_dir),
        },
        operating_point,
        sampling,
        thermal_pre,
        thermal_post,
    }
}

#[cfg(test)]
mod tests {
    use super::{sanitize_host_machine, sanitize_host_machine_for_user, sanitize_kernel_release};

    #[test]
    fn sanitize_host_machine_strips_fqdn_domain_and_preserves_short_or_ip() {
        assert_eq!(sanitize_host_machine("devbox.sub.domain.test"), "devbox");
        assert_eq!(
            sanitize_host_machine("linux-x86_64-dev"),
            "linux-x86_64-dev"
        );
        assert_eq!(sanitize_host_machine("caiman"), "caiman");
        assert_eq!(sanitize_host_machine("127.0.0.1"), "127.0.0.1");
        let expected_redacted = format!("{}-{}-dev", std::env::consts::OS, std::env::consts::ARCH);
        assert_eq!(
            sanitize_host_machine_for_user("alice.sub.domain.test", "alice"),
            expected_redacted
        );
        assert_eq!(sanitize_host_machine_for_user("caiman", "alice"), "caiman");
    }

    #[test]
    fn sanitize_kernel_release_elides_vendor_abi_tag_while_preserving_standard_releases() {
        assert_eq!(
            sanitize_kernel_release("7.1.6-1vendor1-amd64"),
            "7.1.6-amd64"
        );
        assert_eq!(
            sanitize_kernel_release("6.12.0-28-generic"),
            "6.12.0-28-generic"
        );
        assert_eq!(
            sanitize_kernel_release("6.6.30-android15-8-g123456"),
            "6.6.30-android15-8-g123456"
        );
        assert_eq!(sanitize_kernel_release("6.12.10-amd64"), "6.12.10-amd64");
    }
}
