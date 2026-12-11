//! Host CPU parallelism, affinity pinning and scheduling priority controls (`L141.A.2`).
//!
//! Provides OS-level bindings for thread affinity and process priority,
//! failing loudly if the host OS rejects the requested placement.

use flm_common::{Error, Result};
use flm_config::schema::{CpuConfig, CpuPriority};

/// Applies configured CPU affinity masks and scheduling priority to the current process.
///
/// # Errors
/// Returns [`Error::Config`] if core IDs exceed the OS limits, or if the OS refuses
/// to apply the affinity mask or scheduling priority.
pub fn apply_cpu_affinity_and_priority(cpu: &CpuConfig) -> Result<()> {
    apply_cpu_affinity(&cpu.affinity)?;
    apply_cpu_priority(cpu.priority)?;
    Ok(())
}

/// Maximum core ID allowed by OS CPU mask structures (`CPU_SETSIZE`).
pub const MAX_SUPPORTED_CORE_ID: usize = 1024;

/// Applies CPU core affinity pinning to the calling process.
///
/// # Errors
/// Returns [`Error::Config`] if affinity cannot be set or is rejected by the kernel.
pub fn apply_cpu_affinity(cores: &[usize]) -> Result<()> {
    let Some(&first_core) = cores.first() else {
        return Ok(());
    };

    if first_core >= MAX_SUPPORTED_CORE_ID {
        return Err(Error::Config(format!(
            "Requested CPU core {first_core} exceeds OS limit {MAX_SUPPORTED_CORE_ID} (requested {cores:?})"
        )));
    }

    if let Some(available) = core_affinity::get_core_ids() {
        let is_available = available.iter().any(|c| c.id == first_core);
        if !is_available {
            return Err(Error::Config(format!(
                "OS refused CPU core affinity pinning: core {first_core} is not available (requested {cores:?})"
            )));
        }
    }

    let core_id = core_affinity::CoreId { id: first_core };
    if !core_affinity::set_for_current(core_id) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            tracing::debug!(
                ?cores,
                pinned_core = first_core,
                "macOS Apple Silicon does not support Mach THREAD_AFFINITY_POLICY; retaining QoS scheduling"
            );
            return Ok(());
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            return Err(Error::Config(format!(
                "OS refused CPU core affinity pinning to core {first_core} (requested {cores:?})"
            )));
        }
    }

    tracing::info!(
        ?cores,
        pinned_core = first_core,
        "Applied host CPU core affinity"
    );
    Ok(())
}

/// Applies process scheduling priority.
///
/// Elevated priority (`CpuPriority::High`) requests lower nice value / maximum scheduling priority.
/// Standard priority (`CpuPriority::Normal`) retains default scheduling priority.
///
/// # Errors
/// Returns [`Error::Config`] if the kernel rejects the requested scheduling priority.
pub fn apply_cpu_priority(priority: CpuPriority) -> Result<()> {
    match priority {
        CpuPriority::Normal => Ok(()),
        CpuPriority::High => {
            thread_priority::set_current_thread_priority(thread_priority::ThreadPriority::Max)
                .map_err(|err| {
                    Error::Config(format!("OS refused high CPU scheduling priority: {err:?}"))
                })?;
            tracing::info!("Applied elevated high CPU scheduling priority");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_cpu_affinity_empty() {
        let res = apply_cpu_affinity(&[]);
        assert!(res.is_ok());
    }

    #[test]
    fn test_apply_cpu_priority_normal() {
        let res = apply_cpu_priority(CpuPriority::Normal);
        assert!(res.is_ok());
    }

    #[test]
    fn test_apply_cpu_affinity_available_core() {
        if let Some(first) = core_affinity::get_core_ids()
            .as_ref()
            .and_then(|ids| ids.first())
        {
            let res = apply_cpu_affinity(&[first.id]);
            assert!(res.is_ok(), "Setting affinity to valid core must succeed");
        }
    }

    #[test]
    fn test_apply_cpu_affinity_invalid_core() {
        let res = apply_cpu_affinity(&[999_999]);
        assert!(res.is_err(), "Invalid core ID must return Error::Config");
    }
}
