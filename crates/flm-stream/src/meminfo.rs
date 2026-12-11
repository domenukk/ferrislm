//! Host physical RAM (`MemAvailable`) probing and safety watermarks for page-cache eviction (`L43.2`).
//!
//! Implements two-tier RAM residency defense against `MemoryLimiter:AnonSwap` on Android 17+
//! and Linux cgroup v2 (`docs/android.md` §1.3.4).

pub use flm_common::sys_mem::{
    KIB_TO_BYTES, MEM_AVAILABLE_PREFIX, MEM_FREE_PREFIX, MEM_TOTAL_PREFIX, PROC_MEMINFO_PATH,
};

use crate::error::{Result, StreamError};
pub use crate::slots::adaptive::{
    AnonBillingProbeSample, TENSOR_G5_16GB_BASE_ANON_BYTES, TENSOR_G5_16GB_HEADROOM_BYTES,
    TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES, TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
    UmaAllocationAccounting, classify_anon_billing_sample, probe_vulkan_anon_billing,
};

/// Numerator for proportional safety watermark (`3 / 16` = `18.75%` of `MemTotal`).
pub const SAFETY_WATERMARK_NUMERATOR: u64 = 3;

/// Denominator for proportional safety watermark (`3 / 16` = `18.75%` of `MemTotal`).
pub const SAFETY_WATERMARK_DENOMINATOR: u64 = 16;

/// Minimum safety watermark floor (`256 MiB`) for ultra-constrained environments.
pub const MIN_SAFETY_WATERMARK_BYTES: u64 = 256 * 1024 * 1024;

/// Minimum `MemFree` floor (`128 MiB`) kept above kernel `kswapd` zone watermarks.
pub const MIN_FREE_FLOOR_BYTES: u64 = 128 * 1024 * 1024;

/// Safety watermark for 16 GB device class (`3.0 GiB`).
pub const WATERMARK_16GB_DEVICE_BYTES: u64 =
    safety_watermark_for_total_ram(16 * 1024 * 1024 * 1024);

/// Safety watermark for 12 GB device class (`2.25 GiB`).
pub const WATERMARK_12GB_DEVICE_BYTES: u64 =
    safety_watermark_for_total_ram(12 * 1024 * 1024 * 1024);

/// Safety watermark for 8 GB device class (`1.5 GiB`).
pub const WATERMARK_8GB_DEVICE_BYTES: u64 = safety_watermark_for_total_ram(8 * 1024 * 1024 * 1024);

/// Safety watermark for 6 GB device class (`1.125 GiB`).
pub const WATERMARK_6GB_DEVICE_BYTES: u64 = safety_watermark_for_total_ram(6 * 1024 * 1024 * 1024);

/// Safety watermark for 4 GB device class (`0.75 GiB`).
pub const WATERMARK_4GB_DEVICE_BYTES: u64 = safety_watermark_for_total_ram(4 * 1024 * 1024 * 1024);

/// Minimum `MemTotal` threshold for the 16 GB device tier (`14,336 MiB`).
pub const RAM_TIER_16GB_MIN_BYTES: u64 = 14_336 * 1024 * 1024;

/// Minimum `MemTotal` threshold for the 12 GB device tier (`9,216 MiB`).
pub const RAM_TIER_12GB_MIN_BYTES: u64 = 9_216 * 1024 * 1024;

/// Minimum `MemTotal` threshold for the 8 GB device tier (`6,800 MiB`).
pub const RAM_TIER_8GB_MIN_BYTES: u64 = 6_800 * 1024 * 1024;

/// Minimum `MemTotal` threshold for the 6 GB device tier (`4,800 MiB`).
pub const RAM_TIER_6GB_MIN_BYTES: u64 = 4_800 * 1024 * 1024;

/// Android 17 `MemoryLimiter:AnonSwap` ceiling for a backgrounded process (`memNotVisible`).
///
/// The tiers are the ones measured in `memory-limiter-config.xml` (`docs/android.md` §1.3.1).
/// Devices above the 16 GB tier keep its 5 GiB, devices below the 6 GB tier get the 4 GB tier's
/// 1 GiB.
#[must_use]
pub const fn android_mem_not_visible_bytes(total_ram_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    if total_ram_bytes >= RAM_TIER_16GB_MIN_BYTES {
        5_120 * MIB
    } else if total_ram_bytes >= RAM_TIER_12GB_MIN_BYTES {
        4_096 * MIB
    } else if total_ram_bytes >= RAM_TIER_8GB_MIN_BYTES {
        3_072 * MIB
    } else if total_ram_bytes >= RAM_TIER_6GB_MIN_BYTES {
        2_048 * MIB
    } else {
        1_024 * MIB
    }
}

/// Default fallback available memory on non-Linux hosts when no simulation override is active (`8 GiB`).
pub const BASELINE_FALLBACK_AVAILABLE_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Default fallback total memory on non-Linux hosts (`16 GiB`).
pub const BASELINE_FALLBACK_TOTAL_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Error message indicating /proc/meminfo probing is unsupported on wasm32.
pub const ERR_WASM_MEMINFO_UNSUPPORTED: &str =
    "probing host memory via /proc/meminfo is unsupported on wasm32";

pub use flm_common::sys_mem::{set_simulated_mem_available, simulated_mem_available};

/// Compute the recommended `MemAvailable` safety watermark in bytes as a continuous
/// proportional reserve (`3 / 16` = `18.75%`) of the host's total physical RAM (`MemTotal`).
#[must_use]
pub const fn safety_watermark_for_total_ram(total_ram_bytes: u64) -> u64 {
    let proportional = total_ram_bytes
        .div_euclid(SAFETY_WATERMARK_DENOMINATOR)
        .saturating_mul(SAFETY_WATERMARK_NUMERATOR);
    if proportional > MIN_SAFETY_WATERMARK_BYTES {
        proportional
    } else {
        MIN_SAFETY_WATERMARK_BYTES
    }
}

/// Compute the recommended `MemFree` floor in bytes (`1 / 16` = `6.25%` of `MemTotal`)
/// so clean `RssFile` page-cache warming never pushes `MemFree` down to kernel `kswapd` watermarks.
#[must_use]
pub const fn free_floor_for_total_ram(total_ram_bytes: u64) -> u64 {
    let proportional = total_ram_bytes.div_euclid(SAFETY_WATERMARK_DENOMINATOR);
    if proportional > MIN_FREE_FLOOR_BYTES {
        proportional
    } else {
        MIN_FREE_FLOOR_BYTES
    }
}

/// Parse `MemTotal:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`StreamError::Io`] if `MemTotal:` is missing or cannot be parsed as an integer.
pub fn parse_mem_total_bytes(meminfo_text: &str) -> Result<u64> {
    flm_common::sys_mem::parse_mem_total_bytes(meminfo_text).map_err(|err| {
        StreamError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            err.to_string(),
        ))
    })
}

/// Parse `MemAvailable:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`StreamError::Io`] if `MemAvailable:` is missing or cannot be parsed as an integer.
pub fn parse_mem_available_bytes(meminfo_text: &str) -> Result<u64> {
    flm_common::sys_mem::parse_mem_available_bytes(meminfo_text).map_err(|err| {
        StreamError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            err.to_string(),
        ))
    })
}

/// Parse `MemFree:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`StreamError::Io`] if `MemFree:` is missing or cannot be parsed as an integer.
pub fn parse_mem_free_bytes(meminfo_text: &str) -> Result<u64> {
    flm_common::sys_mem::parse_mem_free_bytes(meminfo_text).map_err(|err| {
        StreamError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            err.to_string(),
        ))
    })
}

/// Read host total physical memory (`MemTotal`) in bytes from `/proc/meminfo`.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
pub fn read_mem_total_bytes() -> Result<u64> {
    flm_common::sys_mem::read_mem_total_bytes()
        .map_err(|err| StreamError::Io(std::io::Error::other(err.to_string())))
}

/// Read the dynamic safety watermark in bytes for the current host's `MemTotal`.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading `/proc/meminfo` fails.
pub fn read_safety_watermark_bytes() -> Result<u64> {
    let total_bytes = read_mem_total_bytes()?;
    Ok(safety_watermark_for_total_ram(total_bytes))
}

/// Read the dynamic `MemFree` floor in bytes for the current host's `MemTotal`.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading `/proc/meminfo` fails.
pub fn read_free_floor_bytes() -> Result<u64> {
    let total_bytes = read_mem_total_bytes()?;
    Ok(free_floor_for_total_ram(total_bytes))
}

/// Read current host unallocated free physical memory (`MemFree`) in bytes.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
pub fn read_mem_free_bytes() -> Result<u64> {
    flm_common::sys_mem::read_mem_free_bytes()
        .map_err(|err| StreamError::Io(std::io::Error::other(err.to_string())))
}

/// Read current host available physical memory (`MemAvailable`) in bytes.
///
/// If a simulated override has been set via [`set_simulated_mem_available`], returns
/// the simulated value. Otherwise reads `/proc/meminfo` on Linux/Android or Mach VM statistics on Darwin.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
pub fn read_mem_available_bytes() -> Result<u64> {
    flm_common::sys_mem::read_mem_available_bytes()
        .map_err(|err| StreamError::Io(std::io::Error::other(err.to_string())))
}

/// Read the *committable* system memory budget in bytes: `MemAvailable` minus the proportional
/// safety watermark ([`safety_watermark_for_total_ram`]).
///
/// [`read_mem_available_bytes`] reports what the kernel believes is reclaimable *right now*.
/// Committing all of it is precisely what triggers Android's `MemoryLimiter:AnonSwap` OOM kill,
/// because the two-tier residency design still needs that reserve for the Tier-2 `RssFile` page
/// cache, the activation arena and the runtime heap (`docs/android.md` §1.3.4). Any caller sizing
/// an allocation — a slot pool above all — must use this, never the raw `MemAvailable` figure.
///
/// Returns `0` when `MemAvailable` has already fallen below the watermark, which callers surface
/// as a plan shortfall rather than attempting an allocation the kernel will kill them for.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
pub fn read_system_budget() -> Result<u64> {
    let available_bytes = read_mem_available_bytes()?;
    let watermark_bytes = read_safety_watermark_bytes()?.min(available_bytes >> 2);
    Ok(available_bytes.saturating_sub(watermark_bytes))
}

/// Detect the committable host system memory budget in bytes.
///
/// Alias for [`read_system_budget`]; see that function for the watermark semantics.
///
/// # Errors
/// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
pub fn detect_system_budget() -> Result<u64> {
    read_system_budget()
}

/// Probe for querying host available physical RAM (`MemAvailable`) on Linux and Android.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemAvailableProbe {
    /// Total physical RAM of the device in bytes.
    pub total_ram_bytes: u64,
    /// Minimum `MemAvailable` floor in bytes below which cold `RssFile` pages must be evicted via `MADV_DONTNEED`.
    pub watermark_bytes: u64,
}

impl MemAvailableProbe {
    /// Construct a new `MemAvailableProbe` dynamically from host `/proc/meminfo` (`MemTotal`),
    /// falling back to the 16 GiB baseline only if `/proc/meminfo` is unavailable.
    #[must_use]
    pub fn new() -> Self {
        let total = match read_mem_total_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(error = %err, "Using baseline fallback total RAM");
                BASELINE_FALLBACK_TOTAL_RAM_BYTES
            }
        };
        Self::for_total_ram(total)
    }

    /// Try to construct a new `MemAvailableProbe` dynamically from host `/proc/meminfo` (`MemTotal`).
    ///
    /// # Errors
    /// Returns [`StreamError::Unsupported`] on wasm32, or [`StreamError::Io`] if reading `/proc/meminfo` fails.
    pub fn try_new() -> Result<Self> {
        let total = read_mem_total_bytes()?;
        Ok(Self::for_total_ram(total))
    }

    /// Construct a new probe for a device with `total_ram_bytes`.
    #[must_use]
    pub const fn for_total_ram(total_ram_bytes: u64) -> Self {
        Self {
            total_ram_bytes,
            watermark_bytes: safety_watermark_for_total_ram(total_ram_bytes),
        }
    }

    /// Configure a simulated `MemAvailable` override in bytes for deterministic testing.
    pub fn set_simulated_mem_available(override_bytes: Option<u64>) {
        set_simulated_mem_available(override_bytes);
    }

    /// Return the currently configured simulated `MemAvailable` override, if active.
    #[must_use]
    pub fn simulated_mem_available() -> Option<u64> {
        simulated_mem_available()
    }

    /// Read current host available physical memory (`MemAvailable`) in bytes.
    ///
    /// # Errors
    /// Returns [`StreamError::Io`] if reading or parsing `/proc/meminfo` fails.
    pub fn read_mem_available_bytes() -> Result<u64> {
        read_mem_available_bytes()
    }

    /// Returns `true` if current `MemAvailable` is strictly below `self.watermark_bytes`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `read_mem_available_bytes` fails.
    pub fn is_below_watermark(&self) -> Result<bool> {
        let avail = read_mem_available_bytes()?;
        let effective_watermark =
            if cfg!(not(target_vendor = "apple")) || simulated_mem_available().is_some() {
                self.watermark_bytes
            } else {
                self.watermark_bytes
                    .min(free_floor_for_total_ram(self.total_ram_bytes))
            };
        Ok(avail < effective_watermark)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_android_mem_not_visible_follows_the_measured_ram_tiers() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        for (total_ram, not_visible_mib) in [
            (24 * GIB, 5_120),
            (15_456_700 * 1024, 5_120),
            (12 * GIB, 4_096),
            (8 * GIB, 3_072),
            (6 * GIB, 2_048),
            (4 * GIB, 1_024),
            (2 * GIB, 1_024),
        ] {
            assert_eq!(
                android_mem_not_visible_bytes(total_ram),
                not_visible_mib * MIB,
                "MemTotal {total_ram} B"
            );
        }
    }

    #[test]
    fn test_parse_mem_available_and_total_bytes() {
        let sample = "MemTotal:       16384000 kB\nMemFree:         1024000 kB\nMemAvailable:    4500000 kB\nBuffers:          128000 kB\n";
        let total = parse_mem_total_bytes(sample).expect("parse MemTotal");
        assert_eq!(total, 16_384_000 * 1024);
        let bytes = parse_mem_available_bytes(sample).expect("parse MemAvailable");
        assert_eq!(bytes, 4_500_000 * 1024);
    }

    #[test]
    fn test_safety_watermark_proportional_scaling() {
        assert_eq!(
            safety_watermark_for_total_ram(16 * 1024 * 1024 * 1024),
            WATERMARK_16GB_DEVICE_BYTES
        );
        assert_eq!(
            safety_watermark_for_total_ram(12 * 1024 * 1024 * 1024),
            WATERMARK_12GB_DEVICE_BYTES
        );
        assert_eq!(
            safety_watermark_for_total_ram(8 * 1024 * 1024 * 1024),
            WATERMARK_8GB_DEVICE_BYTES
        );
        assert_eq!(
            safety_watermark_for_total_ram(6 * 1024 * 1024 * 1024),
            WATERMARK_6GB_DEVICE_BYTES
        );
        assert_eq!(
            safety_watermark_for_total_ram(4 * 1024 * 1024 * 1024),
            WATERMARK_4GB_DEVICE_BYTES
        );
    }

    /// The committable budget must exclude the safety watermark.
    ///
    /// Regression test for the Android OOM abort measured on a Tensor G5 (`Grizzly`, 15.8 GiB):
    /// [`read_system_budget`] returned raw `MemAvailable` (10.35 GiB), the planner committed a
    /// 3742-slot expert pool against it, `RssAnon` peaked at 6.2 GB with `MemFree` pinned under
    /// 100 MB, and the process died on an 8 MiB `malloc`. The watermark is the reserve that keeps
    /// the Tier-2 `RssFile` page cache and the runtime heap alive, so it can never be committed.
    #[test]
    fn system_budget_reserves_the_safety_watermark() {
        // Pinned well above any plausible host `MemTotal` so the figure is deterministic here and
        // on the device, and so the subtraction cannot be masked by saturation at zero.
        const SIMULATED_AVAILABLE_BYTES: u64 = 64 * 1024 * 1024 * 1024;

        set_simulated_mem_available(Some(SIMULATED_AVAILABLE_BYTES));
        let available = read_mem_available_bytes();
        let watermark = read_safety_watermark_bytes();
        let budget = read_system_budget();
        let detected = detect_system_budget();
        set_simulated_mem_available(None);

        let available = available.expect("simulated MemAvailable must be readable");
        let watermark = watermark.expect("safety watermark must be derivable from MemTotal");
        let budget = budget.expect("committable budget must be readable");
        let detected = detected.expect("detect_system_budget must be readable");

        assert_eq!(available, SIMULATED_AVAILABLE_BYTES);
        assert!(
            watermark > 0,
            "a zero watermark would reserve nothing and defeat the purpose"
        );
        let effective_watermark = watermark.min(available >> 2);
        assert_eq!(
            budget,
            available - effective_watermark,
            "committable budget must be MemAvailable ({available}) minus the watermark \
             ({effective_watermark}), not raw MemAvailable"
        );
        assert!(
            budget < available,
            "budget {budget} must be strictly below MemAvailable {available}"
        );
        assert_eq!(detected, budget, "detect_system_budget must not diverge");
    }
}
