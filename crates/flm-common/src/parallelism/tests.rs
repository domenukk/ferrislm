use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Condvar, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, ThreadId},
};

use super::*;

const CONCURRENT_SCOPE_STRESS_ITERS: usize = 64;
const STRESS_RANGE_ROWS: usize = 32;

struct TestScopeSyncState {
    shared_holders: usize,
    exclusive_owner: Option<ThreadId>,
}

impl TestScopeSyncState {
    const fn new() -> Self {
        Self {
            shared_holders: 0,
            exclusive_owner: None,
        }
    }
}

static TEST_SCOPE_SYNC: (Mutex<TestScopeSyncState>, Condvar) =
    (Mutex::new(TestScopeSyncState::new()), Condvar::new());

pub(super) fn acquire_shared_scope_slot() {
    let tid = thread::current().id();
    let (lock, cvar) = &TEST_SCOPE_SYNC;
    let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if state.exclusive_owner == Some(tid) {
        return;
    }
    while state.exclusive_owner.is_some() {
        state = cvar.wait(state).unwrap_or_else(PoisonError::into_inner);
    }
    state.shared_holders += 1;
}

pub(super) fn release_shared_scope_slot() {
    let tid = thread::current().id();
    let (lock, cvar) = &TEST_SCOPE_SYNC;
    let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if state.exclusive_owner == Some(tid) {
        return;
    }
    state.shared_holders = state.shared_holders.saturating_sub(1);
    if state.shared_holders == 0 {
        cvar.notify_all();
    }
}

struct ExclusiveScopeObserverGuard {
    _private: (),
}

impl ExclusiveScopeObserverGuard {
    fn acquire() -> Self {
        let tid = thread::current().id();
        let (lock, cvar) = &TEST_SCOPE_SYNC;
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while state.shared_holders != 0 || state.exclusive_owner.is_some() {
            state = cvar.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.exclusive_owner = Some(tid);
        drop(state);
        Self { _private: () }
    }
}

impl Drop for ExclusiveScopeObserverGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &TEST_SCOPE_SYNC;
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        state.exclusive_owner = None;
        drop(state);
        cvar.notify_all();
    }
}

fn assert_isolated_scope_transitions() {
    let _exclusive = ExclusiveScopeObserverGuard::acquire();
    assert_eq!(active_parallel_scopes(), 0);
    {
        let _guard = enter_outer_parallel_scope();
        assert_eq!(active_parallel_scopes(), 1);
        assert_eq!(Parallelism::host(), Parallelism::Sequential);
        assert!(try_enter_parallel_scope().is_none());
        {
            let _nested = enter_outer_parallel_scope();
            assert_eq!(active_parallel_scopes(), 2);
        }
        assert_eq!(active_parallel_scopes(), 1);
    }
    assert_eq!(active_parallel_scopes(), 0);
    {
        let single = try_enter_parallel_scope().expect("acquire uncontended parallel scope");
        assert_eq!(active_parallel_scopes(), 1);
        assert_eq!(Parallelism::host(), Parallelism::Sequential);
        assert!(try_enter_parallel_scope().is_none());
        drop(single);
    }
    assert_eq!(active_parallel_scopes(), 0);
}

#[test]
fn test_parallelism_current_is_valid_and_scope_guard_suppresses_host() {
    let cap = Parallelism::current();
    assert!(cap.worker_count() >= 1);
    if !cap.supports_threads() {
        assert_eq!(cap, Parallelism::Sequential);
        assert_eq!(cap.effective_pool_threads(4), 0);
    }
    assert_isolated_scope_transitions();
}

#[test]
fn test_parallel_scope_guard_deterministic_under_concurrent_dispatches() {
    thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..CONCURRENT_SCOPE_STRESS_ITERS {
                assert_isolated_scope_transitions();
            }
        });
        s.spawn(|| {
            let visits = AtomicUsize::new(0);
            for _ in 0..CONCURRENT_SCOPE_STRESS_ITERS {
                let ran = crate::parallel_scoped::broadcast_all_threads(&|| {
                    visits.fetch_add(1, Ordering::Relaxed);
                });
                assert!(ran);
            }
            assert!(visits.load(Ordering::Relaxed) >= CONCURRENT_SCOPE_STRESS_ITERS);
        });
        s.spawn(|| {
            for _ in 0..CONCURRENT_SCOPE_STRESS_ITERS {
                let sum = Arc::new(AtomicUsize::new(0));
                let sum_ref = Arc::clone(&sum);
                parallel_for_range(STRESS_RANGE_ROWS, 1, move |_w, range| {
                    sum_ref.fetch_add(range.len(), Ordering::Relaxed);
                });
                assert_eq!(sum.load(Ordering::Relaxed), STRESS_RANGE_ROWS);
            }
        });
    });
}

#[test]
fn test_static_row_partition_and_alignment() {
    let p0 = partition_rows(10, 3, 0);
    let p1 = partition_rows(10, 3, 1);
    let p2 = partition_rows(10, 3, 2);
    assert_eq!(p0.range(), 0..4);
    assert_eq!(p1.range(), 4..8);
    assert_eq!(p2.range(), 8..10);

    let a0 = partition_rows_aligned(10, 2, 4, 0);
    let a1 = partition_rows_aligned(10, 2, 4, 1);
    assert_eq!(a0.range(), 0..8);
    assert_eq!(a1.range(), 8..10);
}

#[test]
fn test_cpu_thread_pool_parallel_chunks_and_panic_propagation() {
    let pool = CpuThreadPool::new(4);
    assert_eq!(pool.num_threads(), 4);
    assert_eq!(pool.spin_iters_before_park(), SPIN_ITERS_BEFORE_PARK);

    let mut data: Vec<u32> = (0..64).collect();
    pool.parallel_for_chunks_mut(&mut data, 16, |chunk_idx, chunk| {
        let bonus = u32::try_from(chunk_idx).expect("chunk_idx fits in u32") * 100;
        for v in chunk.iter_mut() {
            *v += bonus;
        }
    });
    assert_eq!(data[0], 0);
    assert_eq!(data[16], 116);
    assert_eq!(data[32], 232);
    assert_eq!(data[48], 348);

    // Verify panic propagation and subsequent pool recovery without deadlock.
    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        let mut bad = vec![0u32; 32];
        pool.parallel_for_chunks_mut(&mut bad, 8, |chunk_idx, _chunk| {
            assert!(chunk_idx != 2, "worker_chunk_2_boom");
        });
    }));
    assert!(panic_res.is_err());

    let mapped = pool.parallel_map(&[1u32, 2, 3, 4, 5, 6, 7, 8], |idx, &val| {
        u32::try_from(idx).expect("idx fits in u32") + val * 10
    });
    assert_eq!(mapped, vec![10, 21, 32, 43, 54, 65, 76, 87]);
}

#[test]
fn test_caller_runs_task_zero_and_nested_dispatch_runs_inline() {
    const POOL_THREADS: usize = 4;
    const NESTED_ROWS: usize = 16;
    let pool = Arc::new(CpuThreadPool::new(POOL_THREADS));
    assert_eq!(pool.num_threads(), POOL_THREADS);
    assert_eq!(pool.background_workers(), POOL_THREADS - 1);

    let caller_id = thread::current().id();
    let task_threads = Arc::new(Mutex::new(Vec::new()));
    let nested_rows = Arc::new(AtomicUsize::new(0));
    let (threads_ref, nested_ref, pool_ref) = (
        Arc::clone(&task_threads),
        Arc::clone(&nested_rows),
        Arc::clone(&pool),
    );
    pool.parallel_for_range(POOL_THREADS, 1, move |task_idx, _range| {
        threads_ref
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((task_idx, thread::current().id()));
        // Re-entrant dispatch from inside a task must run inline instead of deadlocking.
        let nested = Arc::clone(&nested_ref);
        pool_ref.parallel_for_range(NESTED_ROWS, 1, move |_idx, range| {
            nested.fetch_add(range.len(), Ordering::Relaxed);
        });
    });

    let mut seen = task_threads
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    seen.sort_by_key(|&(task_idx, _)| task_idx);
    assert_eq!(seen.len(), POOL_THREADS);
    assert_eq!(seen[CALLER_TASK_IDX], (CALLER_TASK_IDX, caller_id));
    for &(task_idx, thread_id) in &seen[FIRST_BACKGROUND_TASK_IDX..] {
        assert_ne!(
            thread_id, caller_id,
            "task {task_idx} must run on a background worker"
        );
    }
    assert_eq!(
        nested_rows.load(Ordering::Relaxed),
        POOL_THREADS * NESTED_ROWS
    );
}

struct ScopedTestDir(std::path::PathBuf);

impl ScopedTestDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "flm_common_topo_{}_{}_{label}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&path).expect("create ScopedTestDir");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ScopedTestDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::trace!(path = %self.0.display(), error = %err, "cleanup ScopedTestDir");
        }
    }
}

#[test]
fn test_cpu_topology_from_sysfs_root_multi_ccd_smt_and_laptop() {
    let dir = ScopedTestDir::new("multi_ccd");
    let root = dir.path();

    // Simulate an 8-CCD, 64-core / 128-thread SMT workstation (`0-127`, 8 physical cores per CCD).
    std::fs::write(root.join("online"), "0-127\n").expect("write online");
    for ccd in 0..8u32 {
        let lo0 = ccd * 8;
        let hi0 = lo0 + 7;
        let lo1 = 64 + lo0;
        let hi1 = lo1 + 7;
        let shared_l3 = format!("{lo0}-{hi0},{lo1}-{hi1}\n");
        for local in 0..8u32 {
            let core_id = lo0 + local;
            for &cpu_id in &[core_id, 64 + core_id] {
                let cpu_dir = root.join(format!("cpu{cpu_id}"));
                let topo_dir = cpu_dir.join("topology");
                let l3_dir = cpu_dir.join("cache").join("index3");
                std::fs::create_dir_all(&topo_dir).expect("create topo dir");
                std::fs::create_dir_all(&l3_dir).expect("create l3 dir");
                std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("write pkg");
                std::fs::write(topo_dir.join("core_id"), format!("{core_id}\n"))
                    .expect("write core");
                std::fs::write(l3_dir.join("shared_cpu_list"), &shared_l3).expect("write l3");
            }
        }
    }

    let topo = CpuTopology::from_sysfs_root(root).expect("parse multi-ccd sysfs");
    assert_eq!(topo.logical_cpus.get(), 128);
    assert_eq!(topo.physical_cores.get(), 64);
    assert_eq!(topo.l3_domains.get(), 8);
    assert_eq!(topo.cores_per_l3_domain.get(), 8);
    assert_eq!(topo.smt_threads_per_core(), 2);
    assert_eq!(topo.compute_worker_cap(), MAX_DEFAULT_COMPUTE_WORKERS);
    assert_eq!(topo.gemv_worker_cap(), 8 * MAX_DEFAULT_GEMV_L3_DOMAINS);

    // Cgroup / affinity clamp preserves physical cap when restricted below physical_cores.
    let cgroup_clamped = topo.clamp_to_available_parallelism(12);
    assert_eq!(cgroup_clamped.logical_cpus.get(), 12);
    assert_eq!(cgroup_clamped.physical_cores.get(), 12);
    assert_eq!(cgroup_clamped.compute_worker_cap(), 12);

    // Simulate a 4-physical-core / 8-SMT-thread laptop with sparse online list and no L3 index3.
    let laptop_dir = ScopedTestDir::new("laptop");
    let lroot = laptop_dir.path();
    std::fs::write(lroot.join("online"), "0-3,8-11\n").expect("write sparse online");
    for local in 0..4u32 {
        for &cpu_id in &[local, 8 + local] {
            let topo_dir = lroot.join(format!("cpu{cpu_id}")).join("topology");
            std::fs::create_dir_all(&topo_dir).expect("create laptop topo dir");
            std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("pkg");
            std::fs::write(topo_dir.join("core_id"), format!("{local}\n")).expect("core");
        }
    }
    let laptop = CpuTopology::from_sysfs_root(lroot).expect("parse laptop sysfs");
    assert_eq!(laptop.logical_cpus.get(), 8);
    assert_eq!(laptop.physical_cores.get(), 4);
    assert_eq!(laptop.l3_domains.get(), 1);
    assert_eq!(laptop.compute_worker_cap(), 4);
    assert_eq!(laptop.gemv_worker_cap(), 4);

    // Missing / malformed sysfs root returns None cleanly.
    let empty_dir = ScopedTestDir::new("empty");
    assert!(CpuTopology::from_sysfs_root(empty_dir.path()).is_none());
    assert_eq!(parse_cpu_list("0,2-4,7"), Some(vec![0, 2, 3, 4, 7]));
    assert!(parse_cpu_list("9-3").is_none());

    // Live host topology sanity check.
    let host_topo = Parallelism::topology();
    assert!(host_topo.physical_cores.get() <= host_topo.logical_cpus.get());
    assert!(host_topo.gemv_worker_cap() <= host_topo.compute_worker_cap());
}

#[test]
fn test_parallel_scopes_isolated_across_concurrent_threads() {
    const THREADS: usize = 4;
    const ITERS_PER_THREAD: usize = 128;
    const WORK_LEN: usize = 64;
    const WORK_CHUNK: usize = 8;

    let barrier = Arc::new(std::sync::Barrier::new(THREADS));
    thread::scope(|scope| {
        for tid in 0..THREADS {
            let start = Arc::clone(&barrier);
            scope.spawn(move || {
                start.wait();
                for iter in 0..ITERS_PER_THREAD {
                    assert_eq!(
                        active_parallel_scopes(),
                        0,
                        "thread {tid} iter {iter} observed cross-thread active_parallel_scopes leak"
                    );
                    if (tid + iter) % 2 == 0 {
                        let outer = enter_outer_parallel_scope();
                        assert_eq!(active_parallel_scopes(), 1);
                        assert_eq!(Parallelism::host(), Parallelism::Sequential);
                        assert!(try_enter_parallel_scope().is_none());
                        {
                            let _inner = enter_outer_parallel_scope();
                            assert_eq!(active_parallel_scopes(), 2);
                        }
                        assert_eq!(active_parallel_scopes(), 1);
                        drop(outer);
                        assert_eq!(active_parallel_scopes(), 0);
                    } else {
                        let mut buf = [0_usize; WORK_LEN];
                        parallel_for_chunks_mut(&mut buf, WORK_CHUNK, |idx, chunk| {
                            assert!(active_parallel_scopes() >= 1);
                            assert_eq!(Parallelism::host(), Parallelism::Sequential);
                            for slot in chunk.iter_mut() {
                                *slot = idx + 1;
                            }
                        });
                        assert_eq!(buf[0], 1);
                        assert_eq!(active_parallel_scopes(), 0);
                    }
                }
            });
        }
    });
}

#[test]
fn test_l190c_physical_core_ccd_order_and_single_slot_broadcast_varying_fanout() {
    const STEAL_ROWS: usize = 257;
    let dir = ScopedTestDir::new("ccd_order");
    let root = dir.path();
    std::fs::write(root.join("online"), "0-15\n").expect("write online");
    // 2 CCDs of 4 physical cores each, with 2-way SMT siblings at +8 (`0-3,8-11` and `4-7,12-15`).
    for ccd in 0..2u32 {
        let lo0 = ccd * 4;
        let hi0 = lo0 + 3;
        let lo1 = 8 + lo0;
        let hi1 = lo1 + 3;
        let die_list = format!("{lo0}-{hi0},{lo1}-{hi1}\n");
        for local in 0..4u32 {
            let core_id = lo0 + local;
            for &cpu_id in &[core_id, 8 + core_id] {
                let topo_dir = root.join(format!("cpu{cpu_id}")).join("topology");
                std::fs::create_dir_all(&topo_dir).expect("create topo");
                std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("pkg");
                std::fs::write(topo_dir.join("core_id"), format!("{core_id}\n")).expect("core");
                std::fs::write(topo_dir.join("core_siblings_list"), "0-15\n").expect("sib");
                std::fs::write(topo_dir.join("die_cpus_list"), &die_list).expect("die");
            }
        }
    }

    let order =
        CpuTopology::physical_core_order_from_sysfs_root(root).expect("parse physical core order");
    assert_eq!(order, vec![0, 1, 2, 3, 4, 5, 6, 7]);

    // Stress single-slot generation-counter broadcast across varying active worker fan-outs.
    let pool = CpuThreadPool::new(8);
    assert_eq!(pool.num_threads(), 8);
    let fanout_sequence = [2usize, 8, 3, 7, 1, 5, 8, 2, 4, 6, 8];
    for round in 0..32usize {
        for &fanout in &fanout_sequence {
            let rows = fanout * 3;
            let visits = Arc::new(AtomicUsize::new(0));
            let visits_ref = Arc::clone(&visits);
            pool.parallel_for_range(rows, 3, move |_w, range| {
                visits_ref.fetch_add(range.len(), Ordering::Relaxed);
            });
            assert_eq!(
                visits.load(Ordering::Relaxed),
                rows,
                "round={round} fanout={fanout} lost or duplicated rows"
            );
        }
    }

    // Verify atomic range work-stealing covers every row exactly once.
    let covered = Arc::new(
        (0..STEAL_ROWS)
            .map(|_row| AtomicUsize::new(0))
            .collect::<Vec<_>>(),
    );
    let covered_ref = Arc::clone(&covered);
    pool.parallel_for_range_stealing(STEAL_ROWS, 7, move |_w, range| {
        for idx in range {
            covered_ref[idx].fetch_add(1, Ordering::Relaxed);
        }
    });
    for (idx, cell) in covered.iter().enumerate() {
        assert_eq!(
            cell.load(Ordering::Relaxed),
            1,
            "row {idx} was not visited exactly once by parallel_for_range_stealing"
        );
    }

    // Verify parallel_for_chunks and global parallel_for_range_stealing cover every item once.
    let chunk_input: Vec<usize> = (0..STEAL_ROWS).collect();
    let chunk_sum = Arc::new(AtomicUsize::new(0));
    let chunk_sum_ref = Arc::clone(&chunk_sum);
    pool.parallel_for_chunks(&chunk_input, 11, move |_chunk_idx, chunk| {
        let local: usize = chunk.iter().copied().sum();
        chunk_sum_ref.fetch_add(local, Ordering::Relaxed);
    });
    assert_eq!(
        chunk_sum.load(Ordering::Relaxed),
        chunk_input.iter().copied().sum::<usize>()
    );

    let global_steal_count = Arc::new(AtomicUsize::new(0));
    let global_steal_ref = Arc::clone(&global_steal_count);
    parallel_for_range_stealing(STEAL_ROWS, 9, move |_w, range| {
        global_steal_ref.fetch_add(range.len(), Ordering::Relaxed);
    });
    assert_eq!(global_steal_count.load(Ordering::Relaxed), STEAL_ROWS);

    // On Linux/Android with multiple physical cores, verify background workers pinned onto distinct CPUs.
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(target_arch = "wasm32")
    ))]
    {
        let pinned = pool.worker_pinned_cpus();
        let mut seen_cpus: Vec<usize> = pinned.into_iter().flatten().collect();
        let before_dedup = seen_cpus.len();
        seen_cpus.sort_unstable();
        seen_cpus.dedup();
        assert_eq!(
            seen_cpus.len(),
            before_dedup,
            "background workers must never pin onto duplicate CPUs"
        );
    }

    // Measure hot single-slot broadcast dispatch latency across 500 dispatches on 8 threads.
    let dispatches_count = 500_u32;
    let total_hits = Arc::new(AtomicUsize::new(0));
    let t0 = crate::Instant::now();
    for _ in 0..dispatches_count {
        let hits_ref = Arc::clone(&total_hits);
        pool.parallel_for_range(64, 8, move |_w, range| {
            hits_ref.fetch_add(range.len(), Ordering::Relaxed);
        });
    }
    let us_per_dispatch = (t0.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(dispatches_count);
    assert_eq!(
        total_hits.load(Ordering::Relaxed),
        64 * (dispatches_count as usize)
    );
    println!(
        "L190C_POOL_BROADCAST_PERF threads=8 dispatches={dispatches_count} us_per_dispatch={us_per_dispatch:.2}"
    );
}

#[test]
fn test_l196c_heterogeneous_big_little_sysfs_capacity_and_freq_ordering() {
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base = std::env::temp_dir().join(format!("flm_l196c_hetero_sysfs_{uniq}"));
    let _cleanup = TempDirGuard(base.clone());

    // 1. ARM64 DynamIQ `cpu_capacity`: 4 efficiency (158), 2 big (763), 2 prime (1024).
    let cap_root = base.join("cap");
    std::fs::create_dir_all(&cap_root).expect("mkdir cap_root");
    std::fs::write(cap_root.join("online"), "0-7\n").expect("write online");
    let capacities = [158u32, 158, 158, 158, 763, 763, 1024, 1024];
    for (cpu, cap) in capacities.iter().enumerate() {
        let cpu_dir = cap_root.join(format!("cpu{cpu}"));
        let topo_dir = cpu_dir.join("topology");
        std::fs::create_dir_all(&topo_dir).expect("mkdir topo");
        std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("pkg");
        std::fs::write(topo_dir.join("core_id"), format!("{cpu}\n")).expect("core");
        std::fs::write(topo_dir.join("core_siblings_list"), "0-7\n").expect("sib");
        std::fs::write(cpu_dir.join("cpu_capacity"), format!("{cap}\n")).expect("cap");
    }
    let topo = CpuTopology::from_sysfs_root(&cap_root).expect("parse heterogeneous sysfs");
    assert_eq!(topo.logical_cpus.get(), 8);
    assert_eq!(topo.physical_cores.get(), 8);
    assert_eq!(topo.performance_cores.get(), 4);
    assert!(topo.is_heterogeneous());
    assert_eq!(topo.compute_worker_cap(), 4);
    assert_eq!(topo.gemv_worker_cap(), 4);
    assert_eq!(
        topo.clamp_to_available_parallelism(2)
            .performance_cores
            .get(),
        2
    );
    let order = CpuTopology::physical_core_order_from_sysfs_root(&cap_root).expect("order");
    assert_eq!(order, vec![6, 7, 4, 5, 0, 1, 2, 3]);

    // 2. Fallback to `cpufreq/cpuinfo_max_freq` when `cpu_capacity` is absent.
    let freq_root = base.join("freq");
    std::fs::create_dir_all(&freq_root).expect("mkdir freq_root");
    std::fs::write(freq_root.join("online"), "0-7\n").expect("write online");
    let freqs = [
        1_200_000u32,
        1_200_000,
        1_200_000,
        1_200_000,
        3_000_000,
        3_000_000,
        3_000_000,
        3_000_000,
    ];
    for (cpu, freq) in freqs.iter().enumerate() {
        let cpu_dir = freq_root.join(format!("cpu{cpu}"));
        let topo_dir = cpu_dir.join("topology");
        let freq_dir = cpu_dir.join("cpufreq");
        std::fs::create_dir_all(&topo_dir).expect("mkdir topo");
        std::fs::create_dir_all(&freq_dir).expect("mkdir cpufreq");
        std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("pkg");
        std::fs::write(topo_dir.join("core_id"), format!("{cpu}\n")).expect("core");
        std::fs::write(freq_dir.join("cpuinfo_max_freq"), format!("{freq}\n")).expect("freq");
    }
    let freq_topo = CpuTopology::from_sysfs_root(&freq_root).expect("parse freq sysfs");
    assert_eq!(freq_topo.performance_cores.get(), 4);
    assert!(freq_topo.is_heterogeneous());
    assert_eq!(
        CpuTopology::physical_core_order_from_sysfs_root(&freq_root).expect("freq order"),
        vec![4, 5, 6, 7, 0, 1, 2, 3]
    );

    // 3. Minor boost-bin differences (<2x) remain homogeneous and preserve CCD/CPU-ID order.
    let homo_root = base.join("homo");
    std::fs::create_dir_all(&homo_root).expect("mkdir homo_root");
    std::fs::write(homo_root.join("online"), "0-3\n").expect("write online");
    for (cpu, freq) in [4_800_000u32, 4_800_000, 5_100_000, 5_100_000]
        .iter()
        .enumerate()
    {
        let cpu_dir = homo_root.join(format!("cpu{cpu}"));
        let topo_dir = cpu_dir.join("topology");
        let freq_dir = cpu_dir.join("cpufreq");
        std::fs::create_dir_all(&topo_dir).expect("mkdir topo");
        std::fs::create_dir_all(&freq_dir).expect("mkdir cpufreq");
        std::fs::write(topo_dir.join("physical_package_id"), "0\n").expect("pkg");
        std::fs::write(topo_dir.join("core_id"), format!("{cpu}\n")).expect("core");
        std::fs::write(freq_dir.join("cpuinfo_max_freq"), format!("{freq}\n")).expect("freq");
    }
    let homo_topo = CpuTopology::from_sysfs_root(&homo_root).expect("parse homo sysfs");
    assert!(!homo_topo.is_heterogeneous());
    assert_eq!(homo_topo.performance_cores.get(), 4);
    assert_eq!(
        CpuTopology::physical_core_order_from_sysfs_root(&homo_root).expect("homo order"),
        vec![0, 1, 2, 3]
    );
}

struct TempDirGuard(std::path::PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::trace!(path = %self.0.display(), error = %err, "cleanup temp sysfs fixture");
        }
    }
}
