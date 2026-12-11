//! Arm `SMIDR_EL1` and Apple physical Streaming Mode Compute Unit (`SMCU`) thread cap detection.
//!
//! Prevents `SME2` outer-product (`MOPA`) kernels from spawning more worker threads than
//! physical `SMCU` hardware blocks when multiple ARMv9 PEs share a single streaming engine
//! (`L110.N.1`, `llama.cpp` `ggml-cpu/kleidiai/kleidiai.cpp:138-220`).

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

/// Linux sysfs root directory for per-CPU identification registers.
pub const DEFAULT_SYSFS_CPU_ROOT: &str = "/sys/devices/system/cpu";

/// Relative sysfs subpath under each `cpuN` directory holding the 64-bit `SMIDR_EL1` hex value.
pub const SMIDR_EL1_RELATIVE_PATH: &str = "regs/identification/smidr_el1";

/// Bit index of the `SH` (Shared SMCU) indicator in `SMIDR_EL1` (bit 16: `1` = SMCU is shared
/// across multiple PEs with the same `Affinity` cluster ID, `0` = dedicated SMCU per PE).
pub const SMIDR_EL1_SH_BIT: u32 = 16;

/// Bit shift of the 32-bit `Affinity` / physical SMCU cluster identifier in `SMIDR_EL1` (`[63:32]`).
pub const SMIDR_EL1_AFFINITY_SHIFT: u32 = 32;

/// Bit shift of the `Implementer` field (`[31:24]`) in `SMIDR_EL1`.
pub const SMIDR_EL1_IMPLEMENTER_SHIFT: u32 = 24;

/// Decoded Arm `SMIDR_EL1` (Streaming Mode Identification Register, EL1) value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SmidrEl1Register {
    raw: u64,
}

/// Error returned when parsing a `smidr_el1` register string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmcuDetectError {
    /// Empty register string.
    EmptyRegisterString,
    /// Invalid hexadecimal digit in register string.
    InvalidHexString(String),
}

impl std::fmt::Display for SmcuDetectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyRegisterString => f.write_str("empty smidr_el1 register string"),
            Self::InvalidHexString(s) => write!(f, "invalid smidr_el1 hex string: {s}"),
        }
    }
}

impl std::error::Error for SmcuDetectError {}

impl SmidrEl1Register {
    /// Wrap a raw 64-bit `SMIDR_EL1` register value.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self { raw }
    }

    /// Encode a synthetic 64-bit `SMIDR_EL1` register value with `implementer`, `sh` (shared SMCU bit),
    /// and `affinity_id` (`[63:32]` cluster / physical SMCU identifier).
    #[must_use]
    pub const fn encode(implementer: u8, sh: bool, affinity_id: u32) -> Self {
        let impl_bits = (implementer as u64) << SMIDR_EL1_IMPLEMENTER_SHIFT;
        let sh_bit = if sh { 1u64 << SMIDR_EL1_SH_BIT } else { 0u64 };
        let aff_bits = (affinity_id as u64) << SMIDR_EL1_AFFINITY_SHIFT;
        Self {
            raw: aff_bits | impl_bits | sh_bit | 1u64,
        }
    }

    /// Parse a sysfs hex string (e.g. `"0x0000000141010001\n"` or `"0000000141010001"`) into [`SmidrEl1Register`].
    ///
    /// # Errors
    ///
    /// Returns [`SmcuDetectError`] if the trimmed string is empty or not valid base-16.
    pub fn parse_hex(input: &str) -> Result<Self, SmcuDetectError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(SmcuDetectError::EmptyRegisterString);
        }
        let hex_digits = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        let raw = u64::from_str_radix(hex_digits, 16)
            .map_err(|_err| SmcuDetectError::InvalidHexString(trimmed.to_owned()))?;
        Ok(Self { raw })
    }

    /// Raw 64-bit register value.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.raw
    }

    /// Returns `true` if this PE implements an SME unit (`raw != 0`).
    #[must_use]
    pub const fn is_present(self) -> bool {
        self.raw != 0
    }

    /// Returns `true` if the `SH` (Shared SMCU) bit (`bit 16`) is set, indicating that multiple
    /// CPUs with the same [`Self::affinity_id`] share a single physical SMCU.
    #[must_use]
    pub const fn is_shared(self) -> bool {
        ((self.raw >> SMIDR_EL1_SH_BIT) & 1) != 0
    }

    /// Returns the 32-bit `Affinity` cluster / SMCU identifier (`bits [63:32]`).
    #[must_use]
    pub const fn affinity_id(self) -> u32 {
        (self.raw >> SMIDR_EL1_AFFINITY_SHIFT) as u32
    }
}

/// Deduplicate physical Streaming Mode Compute Units (`SMCU`s) from a slice of per-CPU
/// `/sys/devices/system/cpu/cpu*/regs/identification/smidr_el1` hex strings (`L110.N.1`).
///
/// - CPUs with `raw == 0` (no SME unit) are ignored.
/// - CPUs with `SH == 1` (`is_shared() == true`) are deduplicated by their `Affinity` cluster ID (`[63:32]`),
///   so an 8-core cluster where pairs/quads of CPUs share 2 physical SMCUs returns `2` (never `8`).
/// - CPUs with `SH == 0` (`is_shared() == false`) each contribute `1` dedicated physical SMCU.
///
/// # Errors
///
/// Returns [`SmcuDetectError`] if any register string is malformed hex.
pub fn detect_num_smcus_from_smidr_hex<S: AsRef<str>>(
    smidr_hex_per_cpu: &[S],
) -> Result<usize, SmcuDetectError> {
    let mut shared_affinity_ids = BTreeSet::new();
    let mut dedicated_count = 0usize;

    for hex_str in smidr_hex_per_cpu {
        let reg = SmidrEl1Register::parse_hex(hex_str.as_ref())?;
        if !reg.is_present() {
            continue;
        }
        if reg.is_shared() {
            shared_affinity_ids.insert(reg.affinity_id());
        } else {
            dedicated_count += 1;
        }
    }

    Ok(shared_affinity_ids.len() + dedicated_count)
}

/// Probe a sysfs CPU directory root (such as `/sys/devices/system/cpu` or a synthetic test directory)
/// for `cpu*/regs/identification/smidr_el1` and return the deduplicated physical SMCU count.
///
/// # Errors
///
/// Returns [`SmcuDetectError`] if a `smidr_el1` file exists and contains invalid hex.
pub fn detect_num_smcus_from_sysfs(sysfs_cpu_root: &Path) -> Result<usize, SmcuDetectError> {
    let Ok(entries) = fs::read_dir(sysfs_cpu_root) else {
        return Ok(0);
    };
    let mut cpu_dirs: Vec<(u32, PathBuf)> = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if let Some(num_str) = name_str.strip_prefix("cpu")
            && !num_str.is_empty()
            && let Ok(cpu_idx) = num_str.parse::<u32>()
        {
            cpu_dirs.push((cpu_idx, entry.path()));
        }
    }
    cpu_dirs.sort_by_key(|(idx, _)| *idx);

    let mut hex_values = Vec::with_capacity(cpu_dirs.len());
    for (_, cpu_path) in cpu_dirs {
        let smidr_path = cpu_path.join(SMIDR_EL1_RELATIVE_PATH);
        match fs::read_to_string(&smidr_path) {
            Ok(contents) => hex_values.push(contents),
            Err(err) => {
                tracing::trace!(
                    path = %smidr_path.display(),
                    error = %err,
                    "sysfs smidr_el1 register not readable for CPU"
                );
            }
        }
    }
    if hex_values.is_empty() {
        return Ok(0);
    }
    detect_num_smcus_from_smidr_hex(&hex_values)
}

static CACHED_NUM_SMCUS: OnceLock<usize> = OnceLock::new();

#[cfg(test)]
static HOST_SYSFS_PROBES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn probe_host_num_smcus() -> usize {
    #[cfg(test)]
    HOST_SYSFS_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    match detect_num_smcus_from_sysfs(Path::new(DEFAULT_SYSFS_CPU_ROOT)) {
        Ok(count) => count,
        Err(err) => {
            tracing::debug!(error = %err, "failed to parse sysfs smidr_el1; reporting 0 SMCUs");
            0
        }
    }
}

/// Detect (and cache) the number of physical Streaming Mode Compute Units (`SMCU`s) on the host.
/// Returns `0` when the host does not expose Arm SME `smidr_el1` registers.
#[must_use]
pub fn detect_num_smcus() -> usize {
    *CACHED_NUM_SMCUS.get_or_init(probe_host_num_smcus)
}

/// Clamp `requested_threads` to the physical `SMCU` cap when `num_smcus > 0` (`L110.N.1`).
///
/// Prevents `SME2` `MOPA` dispatches from thrashing shared streaming mode units, while returning
/// `requested_threads.max(1)` unthrottled when `num_smcus == 0` (non-SME or non-Linux hosts).
#[must_use]
pub fn sme_thread_cap(requested_threads: usize, num_smcus: usize) -> usize {
    if num_smcus == 0 {
        requested_threads.max(1)
    } else {
        requested_threads.clamp(1, num_smcus)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smidr_el1_shared_dedup_unit() {
        // 8 CPUs sharing 2 physical SMCUs (cluster 0 for CPUs 0..4, cluster 1 for CPUs 4..8)
        let hex_strings: Vec<String> = (0..8u32)
            .map(|cpu| {
                let cluster_id = cpu >> 2;
                format!(
                    "0x{:016x}",
                    SmidrEl1Register::encode(0x41, true, cluster_id).raw()
                )
            })
            .collect();
        let num_smcus =
            detect_num_smcus_from_smidr_hex(&hex_strings).expect("valid smidr_el1 hex strings");
        assert_eq!(num_smcus, 2);
        assert_eq!(sme_thread_cap(8, num_smcus), 2);
    }

    #[test]
    fn test_detect_num_smcus_caches_host_sysfs_probe() {
        let first = detect_num_smcus();
        assert_eq!(sme_thread_cap(8, 0), 8);
        for _ in 0..32 {
            assert_eq!(detect_num_smcus(), first);
        }
        assert_eq!(
            HOST_SYSFS_PROBES.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "detect_num_smcus must cache sysfs probe in OnceLock across repeated calls"
        );
    }
}
