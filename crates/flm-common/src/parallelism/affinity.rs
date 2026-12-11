//! Physical-core / CCD-aware thread affinity for [`super::CpuThreadPool`] workers (`L190.C`).
//!
//! On Linux, filters [`super::CpuTopology::physical_core_order`] against the process's current
//! `sched_getaffinity` mask (honoring `taskset`, `cpuset` cgroups, and container quotas) and pins
//! background workers one-per-physical-core in CCD/L3-domain order via `sched_setaffinity`.
//! Pinning is disabled cleanly when `FLM_CPU_PIN=0` or on non-Linux / `wasm32` targets.

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(target_arch = "wasm32")
))]
mod imp {
    use core::mem::MaybeUninit;

    const ENV_FLM_CPU_PIN: &str = "FLM_CPU_PIN";
    const ENV_VAL_ZERO: &str = "0";
    const ENV_VAL_FALSE: &str = "false";

    /// Returns `false` when the operator explicitly opted out via `FLM_CPU_PIN=0` or `false`.
    #[must_use]
    pub(super) fn pinning_enabled() -> bool {
        !std::env::var_os(ENV_FLM_CPU_PIN)
            .is_some_and(|v| v == ENV_VAL_ZERO || v.eq_ignore_ascii_case(ENV_VAL_FALSE))
    }

    #[cfg(target_os = "android")]
    const fn max_cpuset_cpus() -> usize {
        libc::CPU_SETSIZE
    }

    #[cfg(not(target_os = "android"))]
    fn max_cpuset_cpus() -> usize {
        match usize::try_from(libc::CPU_SETSIZE) {
            Ok(n) => n,
            Err(err) => {
                tracing::debug!(error = %err, "CPU_SETSIZE is negative; skipping CPU affinity");
                0
            }
        }
    }

    /// Filter `preferred_cpus` down to CPUs currently allowed in the calling thread's OS affinity mask.
    #[must_use]
    pub(super) fn filter_allowed_cpus(preferred_cpus: &[u32]) -> Vec<u32> {
        let mut set = MaybeUninit::<libc::cpu_set_t>::zeroed();
        // SAFETY: `set` points to a valid writable `libc::cpu_set_t` of size `size_of::<cpu_set_t>()`,
        // and `pid = 0` queries the calling thread's affinity mask without dereferencing external pointers.
        let rc =
            unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), set.as_mut_ptr()) };
        if rc != 0 {
            tracing::debug!(
                rc,
                "sched_getaffinity failed; skipping worker CPU filtering"
            );
            return Vec::new();
        }
        // SAFETY: `sched_getaffinity` returned `0`, initializing `set`.
        let set = unsafe { set.assume_init() };
        let max_cpus = max_cpuset_cpus();
        let mut allowed = Vec::with_capacity(preferred_cpus.len());
        for &cpu in preferred_cpus {
            let cpu_usize = cpu as usize;
            if cpu_usize < max_cpus {
                // SAFETY: `cpu_usize < CPU_SETSIZE` guarantees in-bounds bit index into `set`.
                if unsafe { libc::CPU_ISSET(cpu_usize, &set) } {
                    allowed.push(cpu);
                }
            }
        }
        allowed
    }

    /// Pin the calling OS thread to `cpu_id`. Returns `true` on success, `false` on permission / mask failure.
    pub(in crate::parallelism) fn pin_current_thread_to_cpu(cpu_id: u32) -> bool {
        let cpu_usize = cpu_id as usize;
        let max_cpus = max_cpuset_cpus();
        if cpu_usize >= max_cpus {
            tracing::debug!(cpu_id, max_cpus, "CPU id exceeds CPU_SETSIZE; skipping pin");
            return false;
        }
        // SAFETY: `libc::cpu_set_t` is a plain C bitset struct for which an all-zero byte pattern is valid.
        let mut set: libc::cpu_set_t = unsafe { core::mem::zeroed() };
        // SAFETY: `set` is a valid initialized `libc::cpu_set_t`.
        unsafe { libc::CPU_ZERO(&mut set) };
        // SAFETY: `cpu_usize < CPU_SETSIZE` guarantees in-bounds bit mutation on initialized `set`.
        unsafe { libc::CPU_SET(cpu_usize, &mut set) };
        // SAFETY: `set` is initialized; `pid = 0` pins the calling thread only.
        let rc =
            unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
        if rc != 0 {
            tracing::debug!(
                cpu_id,
                errno = %std::io::Error::last_os_error(),
                "sched_setaffinity declined worker pin"
            );
            return false;
        }
        true
    }
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "android"),
    not(target_arch = "wasm32")
)))]
mod imp {
    #![forbid(unsafe_code)]

    #[must_use]
    pub(super) const fn pinning_enabled() -> bool {
        false
    }

    #[must_use]
    pub(super) const fn filter_allowed_cpus(_preferred_cpus: &[u32]) -> Vec<u32> {
        Vec::new()
    }

    /// No-op thread pinning stub on non-Linux / `wasm32` targets.
    pub(in crate::parallelism) const fn pin_current_thread_to_cpu(_cpu_id: u32) -> bool {
        false
    }
}

/// Resolve the physical-core, CCD-ordered CPU IDs assignable to background workers (`1..num_threads`).
///
/// Reserves index `0` for the calling thread and maps background worker slot `s` to index `s + 1`
/// when at least `num_threads` allowed physical CPUs are available.
#[must_use]
pub(super) fn resolve_background_worker_cpus(num_threads: usize) -> Vec<u32> {
    if num_threads <= 1 || !imp::pinning_enabled() {
        return Vec::new();
    }
    let ordered = super::topology::CpuTopology::physical_core_order();
    if ordered.is_empty() {
        return Vec::new();
    }
    let allowed = imp::filter_allowed_cpus(ordered);
    let background = num_threads.saturating_sub(1);
    if allowed.len() <= 1 {
        return Vec::new();
    }
    // Skip slot 0 (reserved for the calling thread) when enough distinct physical cores exist.
    let start = usize::from(allowed.len() >= num_threads);
    allowed
        .get(start..)
        .unwrap_or(&[])
        .iter()
        .copied()
        .take(background)
        .collect()
}

/// Resolve the reserved prime CPU (index `0`) for the dispatching thread on heterogeneous
/// big.LITTLE / `DynamIQ` hosts so OS scheduling cannot park task `0` on a low-capacity LITTLE core
/// while background workers execute on performance cores (`L196.C`).
#[must_use]
pub(super) fn resolve_caller_cpu_for_heterogeneous(num_threads: usize) -> Option<u32> {
    if num_threads <= 1 || !imp::pinning_enabled() {
        return None;
    }
    let topo = super::topology::CpuTopology::detect();
    if !topo.is_heterogeneous() || num_threads > topo.performance_cores.get() {
        return None;
    }
    let ordered = super::topology::CpuTopology::physical_core_order();
    if ordered.is_empty() {
        return None;
    }
    let allowed = imp::filter_allowed_cpus(ordered);
    if allowed.len() >= num_threads {
        allowed.first().copied()
    } else {
        None
    }
}

/// Pin the current background worker thread to `cpu_id` if supported on this OS.
pub(super) use imp::pin_current_thread_to_cpu as pin_worker_thread;
