//! Linux `sysfs` and portable CPU package / physical-core / L3-CCD topology probe (`L180.B`, `L190.C`).
#![forbid(unsafe_code)]

use std::{num::NonZeroUsize, path::Path, sync::OnceLock};

use super::MAX_POOL_THREADS;

/// Default upper bound on auto-probed physical compute worker threads for multi-token QMM / pool sizing.
pub const MAX_DEFAULT_COMPUTE_WORKERS: usize = 32;

/// Default upper bound on L3 cache / CCD domains engaged by memory-bandwidth-bound `M == 1` GEMV.
pub const MAX_DEFAULT_GEMV_L3_DOMAINS: usize = 2;

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(target_arch = "wasm32")
))]
const SYSFS_CPU_ROOT: &str = "/sys/devices/system/cpu";
const SYSFS_ONLINE_FILE: &str = "online";
const SYSFS_CPU_DIR_PREFIX: &str = "cpu";
const SYSFS_TOPOLOGY_DIR: &str = "topology";
const SYSFS_PACKAGE_ID_FILE: &str = "physical_package_id";
const SYSFS_CORE_ID_FILE: &str = "core_id";
const SYSFS_CORE_SIBLINGS_LIST_FILE: &str = "core_siblings_list";
const SYSFS_DIE_CPUS_LIST_FILE: &str = "die_cpus_list";
const SYSFS_CACHE_DIR: &str = "cache";
const SYSFS_L3_INDEX_DIR: &str = "index3";
const SYSFS_SHARED_CPU_LIST_FILE: &str = "shared_cpu_list";
const SYSFS_CPU_CAPACITY_FILE: &str = "cpu_capacity";
const SYSFS_CPUFREQ_DIR: &str = "cpufreq";
const SYSFS_CPUINFO_MAX_FREQ_FILE: &str = "cpuinfo_max_freq";
/// Capacity ratio divisor (`capacity * 2 >= max_capacity`) separating performance cores from
/// efficiency / LITTLE cores on heterogeneous `DynamIQ` / big.LITTLE `SoCs` (`L196.C`).
const PERF_CORE_CAPACITY_DIVISOR: u32 = 2;
const CPU_RANGE_SEP: char = '-';
const CPU_LIST_SEP: char = ',';
const MAX_SYSFS_CPUS: u32 = 4096;

static CACHED_TOPOLOGY: OnceLock<CpuTopology> = OnceLock::new();
static CACHED_PHYSICAL_CORE_ORDER: OnceLock<Vec<u32>> = OnceLock::new();

/// Detected CPU package, physical-core, performance-core, SMT, and L3/CCD cache domain topology (`L180.B`, `L196.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuTopology {
    /// Online logical hardware threads (`>= 1`).
    pub logical_cpus: NonZeroUsize,
    /// Distinct physical cores `(physical_package_id, core_id)` across online CPUs (`>= 1`).
    pub physical_cores: NonZeroUsize,
    /// High-capacity performance physical cores (`1..=physical_cores`; equals `physical_cores` on homogeneous CPUs).
    pub performance_cores: NonZeroUsize,
    /// Distinct L3 cache / CCD domains (`cache/index3/shared_cpu_list`, `>= 1`).
    pub l3_domains: NonZeroUsize,
    /// Physical cores per L3 cache / CCD domain (`>= 1`).
    pub cores_per_l3_domain: NonZeroUsize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PhysicalCoreRecord {
    pkg_id: u32,
    core_id: u32,
    domain_first_cpu: u32,
    cpu_id: u32,
    capacity: Option<u32>,
}

fn read_cpu_domain_anchor(
    cpu_dir: &Path,
    topo_dir: &Path,
    fallback_cpu: u32,
) -> (Option<String>, u32) {
    let l3_path = cpu_dir
        .join(SYSFS_CACHE_DIR)
        .join(SYSFS_L3_INDEX_DIR)
        .join(SYSFS_SHARED_CPU_LIST_FILE);
    let die_path = topo_dir.join(SYSFS_DIE_CPUS_LIST_FILE);
    let pkg_siblings_path = topo_dir.join(SYSFS_CORE_SIBLINGS_LIST_FILE);

    let read_list = |path: &Path| -> Option<(String, Vec<u32>)> {
        let raw = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => {
                tracing::trace!(path = %path.display(), error = %err, "sysfs domain list unavailable");
                return None;
            }
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let parsed = parse_cpu_list(trimmed)?;
        Some((trimmed.to_owned(), parsed))
    };

    let l3_opt = read_list(&l3_path);
    let die_opt = read_list(&die_path);
    let pkg_opt = read_list(&pkg_siblings_path);

    // Prefer the narrowest CCD/L3 locality domain (`index3/shared_cpu_list` or `die_cpus_list`),
    // falling back to `core_siblings_list` when neither CCD nor L3 cache topology is published.
    let best_domain = match (l3_opt, die_opt) {
        (Some(l3), Some(die)) => {
            if die.1.len() < l3.1.len() {
                Some(die)
            } else {
                Some(l3)
            }
        }
        (Some(l3), None) => Some(l3),
        (None, Some(die)) => Some(die),
        (None, None) => pkg_opt,
    };

    match best_domain {
        Some((raw_key, cpus)) => {
            let anchor = cpus.first().copied().unwrap_or(fallback_cpu);
            (Some(raw_key), anchor)
        }
        None => (None, 0),
    }
}

impl CpuTopology {
    /// Construct a [`CpuTopology`] from explicit positive counts, clamping invariants safely.
    #[must_use]
    pub const fn from_counts(
        logical_cpus: usize,
        physical_cores: usize,
        l3_domains: usize,
    ) -> Self {
        Self::from_counts_with_performance(logical_cpus, physical_cores, physical_cores, l3_domains)
    }

    /// Construct a [`CpuTopology`] with an explicit high-capacity `performance_cores` count (`L196.C`).
    #[must_use]
    pub const fn from_counts_with_performance(
        logical_cpus: usize,
        physical_cores: usize,
        performance_cores: usize,
        l3_domains: usize,
    ) -> Self {
        let logical = if logical_cpus == 0 { 1 } else { logical_cpus };
        let physical = if physical_cores == 0 {
            1
        } else if physical_cores > logical {
            logical
        } else {
            physical_cores
        };
        let perf = if performance_cores == 0 {
            1
        } else if performance_cores > physical {
            physical
        } else {
            performance_cores
        };
        let domains = if l3_domains == 0 {
            1
        } else if l3_domains > physical {
            physical
        } else {
            l3_domains
        };
        let per_domain = physical.div_ceil(domains);
        Self {
            logical_cpus: nonzero_or_one(logical),
            physical_cores: nonzero_or_one(physical),
            performance_cores: nonzero_or_one(perf),
            l3_domains: nonzero_or_one(domains),
            cores_per_l3_domain: nonzero_or_one(per_domain),
        }
    }

    /// Returns `true` when this topology contains slower efficiency/LITTLE cores alongside
    /// higher-capacity performance cores (`performance_cores < physical_cores`).
    #[must_use]
    pub const fn is_heterogeneous(&self) -> bool {
        self.performance_cores.get() < self.physical_cores.get()
    }

    /// Construct a conservative single-domain fallback topology from a logical CPU count.
    #[must_use]
    pub const fn from_logical_fallback(logical_cpus: usize) -> Self {
        Self::from_counts(logical_cpus, logical_cpus, 1)
    }

    /// Parse Linux `sysfs` CPU topology rooted at `sysfs_cpu_root` (e.g. `/sys/devices/system/cpu`).
    ///
    /// Inspects `<root>/online`, `<root>/cpu<N>/topology/{physical_package_id,core_id,core_siblings_list,die_cpus_list}`,
    /// and `<root>/cpu<N>/cache/index3/shared_cpu_list`. Returns `None` if `<root>/online` is missing
    /// or contains no valid CPU IDs.
    #[must_use]
    pub fn from_sysfs_root(sysfs_cpu_root: &Path) -> Option<Self> {
        let (topo, _order) = Self::parse_sysfs_with_core_order(sysfs_cpu_root)?;
        Some(topo)
    }

    /// Extract one logical CPU ID per distinct physical core from `sysfs_cpu_root`, grouped by
    /// `(physical_package_id, CCD/L3 domain)` so worker pools avoid SMT sibling collisions and
    /// pack memory-bandwidth-bound threads onto local CCDs first (`L190.C`).
    #[must_use]
    pub fn physical_core_order_from_sysfs_root(sysfs_cpu_root: &Path) -> Option<Vec<u32>> {
        let (_topo, order) = Self::parse_sysfs_with_core_order(sysfs_cpu_root)?;
        Some(order)
    }

    /// Return the cached physical-core, CCD-ordered logical CPU IDs on this host (`L190.C`).
    #[must_use]
    pub fn physical_core_order() -> &'static [u32] {
        CACHED_PHYSICAL_CORE_ORDER
            .get_or_init(Self::detect_physical_core_order_uncached)
            .as_slice()
    }

    #[cfg(not(all(
        any(target_os = "linux", target_os = "android"),
        not(target_arch = "wasm32")
    )))]
    const fn detect_physical_core_order_uncached() -> Vec<u32> {
        Vec::new()
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(target_arch = "wasm32")
    ))]
    fn detect_physical_core_order_uncached() -> Vec<u32> {
        if let Some(order) = Self::physical_core_order_from_sysfs_root(Path::new(SYSFS_CPU_ROOT)) {
            return order;
        }
        tracing::trace!("sysfs physical core order unavailable; defaulting to empty affinity list");
        Vec::new()
    }

    fn parse_sysfs_with_core_order(sysfs_cpu_root: &Path) -> Option<(Self, Vec<u32>)> {
        let online_path = sysfs_cpu_root.join(SYSFS_ONLINE_FILE);
        let online_raw = match std::fs::read_to_string(&online_path) {
            Ok(text) => text,
            Err(err) => {
                tracing::trace!(
                    path = %online_path.display(),
                    error = %err,
                    "sysfs cpu online file unavailable"
                );
                return None;
            }
        };
        let online_cpus = parse_cpu_list(&online_raw)?;
        if online_cpus.is_empty() {
            return None;
        }

        let mut records: Vec<PhysicalCoreRecord> = Vec::with_capacity(online_cpus.len());
        let mut unique_l3: Vec<String> = Vec::new();

        for &cpu_id in &online_cpus {
            let cpu_dir = sysfs_cpu_root.join(format!("{SYSFS_CPU_DIR_PREFIX}{cpu_id}"));
            let topo_dir = cpu_dir.join(SYSFS_TOPOLOGY_DIR);
            let pkg_id = read_trimmed_u32(&topo_dir.join(SYSFS_PACKAGE_ID_FILE), 0);
            let core_id = read_trimmed_u32(&topo_dir.join(SYSFS_CORE_ID_FILE), cpu_id);
            let (domain_key, domain_first_cpu) =
                read_cpu_domain_anchor(&cpu_dir, &topo_dir, cpu_id);
            if let Some(key) = domain_key {
                unique_l3.push(key);
            }
            let capacity = read_cpu_capacity(&cpu_dir);
            records.push(PhysicalCoreRecord {
                pkg_id,
                core_id,
                domain_first_cpu,
                cpu_id,
                capacity,
            });
        }

        // Keep the lowest logical CPU ID per distinct `(pkg_id, core_id)` physical core.
        records.sort_unstable_by_key(|r| (r.pkg_id, r.core_id, r.cpu_id));
        records.dedup_by(|a, b| a.pkg_id == b.pkg_id && a.core_id == b.core_id);

        let cap_bounds = if records.is_empty() {
            None
        } else {
            let mut min_c = u32::MAX;
            let mut max_c = 0u32;
            let mut complete = true;
            for rec in &records {
                match rec.capacity {
                    Some(c) if c > 0 => {
                        min_c = min_c.min(c);
                        max_c = max_c.max(c);
                    }
                    Some(_) | None => {
                        complete = false;
                        break;
                    }
                }
            }
            complete.then_some((min_c, max_c))
        };
        let hetero_max_cap = cap_bounds.and_then(|(min_cap, max_cap)| {
            (min_cap.saturating_mul(PERF_CORE_CAPACITY_DIVISOR) < max_cap).then_some(max_cap)
        });

        let perf_cores = if let Some(max_cap) = hetero_max_cap {
            records.sort_unstable_by_key(|r| {
                (
                    std::cmp::Reverse(r.capacity),
                    r.pkg_id,
                    r.domain_first_cpu,
                    r.cpu_id,
                )
            });
            records
                .iter()
                .filter(|r| {
                    r.capacity
                        .is_some_and(|c| c.saturating_mul(PERF_CORE_CAPACITY_DIVISOR) >= max_cap)
                })
                .count()
                .max(1)
        } else {
            // Order distinct physical cores by package -> CCD/L3 locality domain -> CPU ID.
            records.sort_unstable_by_key(|r| (r.pkg_id, r.domain_first_cpu, r.cpu_id));
            records.len()
        };
        let physical_order: Vec<u32> = records.iter().map(|r| r.cpu_id).collect();

        unique_l3.sort_unstable();
        unique_l3.dedup();
        let l3_count = if unique_l3.is_empty() {
            1
        } else {
            unique_l3.len()
        };
        let topo = Self::from_counts_with_performance(
            online_cpus.len(),
            physical_order.len(),
            perf_cores,
            l3_count,
        );
        Some((topo, physical_order))
    }

    /// Clamp this topology to an OS-reported affinity / cgroup ceiling (`available_parallelism`).
    #[must_use]
    pub const fn clamp_to_available_parallelism(self, available: usize) -> Self {
        if available == 0 || available >= self.logical_cpus.get() {
            return self;
        }
        let physical = if available < self.physical_cores.get() {
            available
        } else {
            self.physical_cores.get()
        };
        let perf = if physical < self.performance_cores.get() {
            physical
        } else {
            self.performance_cores.get()
        };
        let domains = if physical < self.l3_domains.get() {
            physical
        } else {
            self.l3_domains.get()
        };
        Self::from_counts_with_performance(available, physical, perf, domains)
    }

    /// Detect and cache the current host's [`CpuTopology`].
    #[must_use]
    pub fn detect() -> &'static Self {
        CACHED_TOPOLOGY.get_or_init(Self::detect_uncached)
    }

    /// Probe the current host's [`CpuTopology`] without consulting the static cache.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn detect_uncached() -> Self {
        Self::from_logical_fallback(1)
    }

    /// Probe the current host's [`CpuTopology`] without consulting the static cache.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn detect_uncached() -> Self {
        let available = match std::thread::available_parallelism() {
            Ok(n) => n.get(),
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "available_parallelism failed during CpuTopology probe"
                );
                1
            }
        };
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(sysfs_topo) = Self::from_sysfs_root(Path::new(SYSFS_CPU_ROOT)) {
            return sysfs_topo.clamp_to_available_parallelism(available);
        }
        Self::from_logical_fallback(available)
    }

    /// SMT hardware threads per physical core (`>= 1`, e.g. `2` when 2-way SMT is active).
    #[must_use]
    pub const fn smt_threads_per_core(&self) -> usize {
        self.logical_cpus.get().div_ceil(self.physical_cores.get())
    }

    /// Recommended worker count for compute-bound multi-token QMM and persistent pool sizing:
    /// scales to high-capacity performance physical cores (eliminating SMT sibling contention
    /// and big.LITTLE efficiency-core barrier stragglers), bounded by
    /// [`MAX_DEFAULT_COMPUTE_WORKERS`] and [`MAX_POOL_THREADS`].
    #[must_use]
    pub const fn compute_worker_cap(&self) -> usize {
        let phys = self.performance_cores.get();
        let cap1 = if phys < MAX_DEFAULT_COMPUTE_WORKERS {
            phys
        } else {
            MAX_DEFAULT_COMPUTE_WORKERS
        };
        if cap1 < MAX_POOL_THREADS {
            cap1
        } else {
            MAX_POOL_THREADS
        }
    }

    /// Recommended worker count for memory-bandwidth-bound `M == 1` GEMV: caps workers to at most
    /// [`MAX_DEFAULT_GEMV_L3_DOMAINS`] L3/CCD domains of physical cores so single-token projections
    /// avoid cross-CCD Infinity Fabric cache-line contention and wide barrier wake latency.
    #[must_use]
    pub const fn gemv_worker_cap(&self) -> usize {
        let ccd_cap = self
            .cores_per_l3_domain
            .get()
            .saturating_mul(MAX_DEFAULT_GEMV_L3_DOMAINS);
        let compute_cap = self.compute_worker_cap();
        let bounded = if ccd_cap < compute_cap {
            ccd_cap
        } else {
            compute_cap
        };
        if bounded == 0 { 1 } else { bounded }
    }
}

const fn nonzero_or_one(val: usize) -> NonZeroUsize {
    match NonZeroUsize::new(val) {
        Some(nz) => nz,
        None => NonZeroUsize::MIN,
    }
}

fn read_positive_u32(path: &Path) -> Option<u32> {
    let val = read_trimmed_u32(path, 0);
    (val > 0).then_some(val)
}

fn read_cpu_capacity(cpu_dir: &Path) -> Option<u32> {
    if let Some(cap) = read_positive_u32(&cpu_dir.join(SYSFS_CPU_CAPACITY_FILE)) {
        return Some(cap);
    }
    read_positive_u32(
        &cpu_dir
            .join(SYSFS_CPUFREQ_DIR)
            .join(SYSFS_CPUINFO_MAX_FREQ_FILE),
    )
}

fn read_trimmed_u32(path: &Path, fallback: u32) -> u32 {
    match std::fs::read_to_string(path) {
        Ok(raw) => match raw.trim().parse::<u32>() {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!(path = %path.display(), error = %err, "invalid u32 in sysfs file");
                fallback
            }
        },
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "sysfs topology file unreadable");
            fallback
        }
    }
}

/// Parse a Linux `cpulist` string such as `"0-7,64-71"` or `"0,2,4"` into sorted unique CPU IDs.
#[must_use]
pub fn parse_cpu_list(raw: &str) -> Option<Vec<u32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut cpus = Vec::new();
    for segment in trimmed.split(CPU_LIST_SEP) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some((lo_str, hi_str)) = seg.split_once(CPU_RANGE_SEP) {
            let lo = match lo_str.trim().parse::<u32>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(segment = seg, error = %err, "invalid cpulist range start");
                    return None;
                }
            };
            let hi = match hi_str.trim().parse::<u32>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(segment = seg, error = %err, "invalid cpulist range end");
                    return None;
                }
            };
            if lo > hi || hi.saturating_sub(lo) >= MAX_SYSFS_CPUS {
                return None;
            }
            for cpu in lo..=hi {
                if cpus.len() >= MAX_SYSFS_CPUS as usize {
                    return None;
                }
                cpus.push(cpu);
            }
        } else {
            let cpu = match seg.parse::<u32>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(segment = seg, error = %err, "invalid cpulist id");
                    return None;
                }
            };
            if cpus.len() >= MAX_SYSFS_CPUS as usize {
                return None;
            }
            cpus.push(cpu);
        }
    }
    if cpus.is_empty() {
        return None;
    }
    cpus.sort_unstable();
    cpus.dedup();
    Some(cpus)
}
