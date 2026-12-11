// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! Verification suite for `L141.A.1`: Persistent CPU thread pool (`CpuThreadPool`) in `flm-common`
//! (`docs/design/llama_cpp_parity.md` §11.1, §11.3, §11.4).
//!
//! Proves:
//! 1. Across 1,000 parallel host GEMV calls after 1 warm-up call, the thread count and exact
//!    thread IDs (TIDs) in `/proc/self/task` remain completely unchanged (`0` threads spawned per op).
//! 2. Parallel host GEMV and GEMM outputs match the single-threaded reference bit-for-bit.
//! 3. Worker panics inside `CpuThreadPool` are caught (`catch_unwind`) and propagated (`resume_unwind`)
//!    cleanly to the calling thread without killing worker threads or deadlocking subsequent calls.
//! 4. Gate R: creating a pool per call grows the spawned-thread counter and `/proc/self/task`
//!    observed TID set, which violates the zero-spawn invariant.

use std::{
    collections::BTreeSet,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_common::parallelism::{
    CpuThreadPool, SPIN_ITERS_BEFORE_PARK, global_cpu_thread_pool, parallel_for_chunks,
    parallel_for_range, parallel_map, reconfigure_global_cpu_thread_pool,
    total_pool_threads_spawned,
};
use flm_quant::{
    Estimator, GROUP_SIZE, QuantizedMatrix, QuantizedShape, compute_qmm_repacked_4x8,
    compute_qmv_repacked_4x8,
    matmul::{
        MIN_PARALLEL_WORDS, compute_qmv_rows, compute_qmv_rows_with_optional_repacked_4x8,
        compute_x_group_sums, qmm_single_thread,
    },
    qgemm_q8_1, qgemm_q8_1_parallel, qmm, qmv, quantize_affine4, repack_q4_tile_4x8,
};

const HOST_GEMV_ITERS: usize = 1_000;
const OUT_FEATURES: usize = 512;
const IN_FEATURES: usize = 512;
const BATCH_TOKENS: usize = 4;
const POOL_WORKERS: usize = 4;
const GATE_R_EPHEMERAL_POOLS: usize = 8;
const GATE_R_EPHEMERAL_POOL_THREADS: usize = 2;
const TOTAL_SUITE_TESTS: usize = 3;

static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());
static EXITED_RUNNER_TIDS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
static ARRIVED_TEST_RUNNERS: AtomicUsize = AtomicUsize::new(0);
static COMPLETED_TEST_RUNNERS: AtomicUsize = AtomicUsize::new(0);
static CONCURRENCY_OBSERVED: AtomicBool = AtomicBool::new(false);

const PROC_SELF_TASK_DIR: &str = "/proc/self/task";
const PROC_THREAD_SELF: &str = "/proc/thread-self";

fn current_linux_tid() -> Option<u64> {
    if !std::path::Path::new(PROC_SELF_TASK_DIR).exists() {
        return None;
    }
    let link = match std::fs::read_link(PROC_THREAD_SELF) {
        Ok(path) => path,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            tracing::warn!("{PROC_THREAD_SELF} not present despite {PROC_SELF_TASK_DIR}: {err}");
            return None;
        }
        Err(err) => {
            panic!("failed to read {PROC_THREAD_SELF}: {err}");
        }
    };
    let Some(file_name) = link.file_name() else {
        panic!(
            "{PROC_THREAD_SELF} target {} missing thread ID component",
            link.display()
        );
    };
    let name = file_name.to_string_lossy();
    match name.trim().parse::<u64>() {
        Ok(tid) => Some(tid),
        Err(err) => {
            panic!("failed to parse TID from {PROC_THREAD_SELF} target {name}: {err}");
        }
    }
}

struct QuiescentSerialGuard {
    my_tid: Option<u64>,
    _lock: MutexGuard<'static, ()>,
}

impl Drop for QuiescentSerialGuard {
    fn drop(&mut self) {
        if let Some(tid) = self.my_tid {
            let mut exited = EXITED_RUNNER_TIDS
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            exited.insert(tid);
        }
        COMPLETED_TEST_RUNNERS.fetch_add(1, Ordering::SeqCst);
    }
}

/// Acquires `TEST_SERIAL_LOCK` and waits for `libtest`'s sibling test-runner OS threads (any
/// previously completed test thread still in kernel teardown, plus the replacement runner thread
/// `libtest` spawns under `--test-threads >= 2`) to settle before `/proc/self/task` baselines are read.
fn acquire_quiescent_serial_guard() -> QuiescentSerialGuard {
    let my_tid = current_linux_tid();
    let arrived = ARRIVED_TEST_RUNNERS.fetch_add(1, Ordering::SeqCst) + 1;
    if arrived > COMPLETED_TEST_RUNNERS.load(Ordering::SeqCst) + 1 {
        CONCURRENCY_OBSERVED.store(true, Ordering::SeqCst);
    }
    let lock = TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    if std::path::Path::new(PROC_SELF_TASK_DIR).exists() {
        // On the first test, allow concurrent `libtest` runner slots (`--test-threads >= 2`) to spawn
        // and park on `TEST_SERIAL_LOCK` before taking the `/proc/self/task` baseline.
        if COMPLETED_TEST_RUNNERS.load(Ordering::SeqCst) == 0 {
            let startup_deadline = Instant::now() + Duration::from_millis(15);
            while ARRIVED_TEST_RUNNERS.load(Ordering::SeqCst) < TOTAL_SUITE_TESTS
                && Instant::now() < startup_deadline
            {
                if ARRIVED_TEST_RUNNERS.load(Ordering::SeqCst) > 1 {
                    CONCURRENCY_OBSERVED.store(true, Ordering::SeqCst);
                }
                std::thread::sleep(Duration::from_micros(250));
            }
            if ARRIVED_TEST_RUNNERS.load(Ordering::SeqCst) > 1 {
                CONCURRENCY_OBSERVED.store(true, Ordering::SeqCst);
            }
        }

        // Wait until all previously completed `libtest` runner threads have exited `/proc/self/task`.
        let exit_deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let exited_snapshot = EXITED_RUNNER_TIDS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            if exited_snapshot.is_empty() {
                break;
            }
            let live = read_proc_self_task_tids();
            if exited_snapshot.is_disjoint(&live) || Instant::now() >= exit_deadline {
                break;
            }
            std::thread::sleep(Duration::from_micros(250));
        }

        // If `libtest` is running multiple test threads and still has unspawned tests in this file,
        // wait for the replacement runner thread to arrive and park on `TEST_SERIAL_LOCK`.
        if CONCURRENCY_OBSERVED.load(Ordering::SeqCst)
            && ARRIVED_TEST_RUNNERS.load(Ordering::SeqCst) < TOTAL_SUITE_TESTS
        {
            let respawn_deadline = Instant::now() + Duration::from_millis(50);
            while ARRIVED_TEST_RUNNERS.load(Ordering::SeqCst) < TOTAL_SUITE_TESTS
                && Instant::now() < respawn_deadline
            {
                std::thread::sleep(Duration::from_micros(250));
            }
        }
    }

    QuiescentSerialGuard {
        my_tid,
        _lock: lock,
    }
}

/// Reads the set of active OS thread IDs (TIDs) from `/proc/self/task` on Linux, or the active
/// persistent worker IDs on non-Linux hosts (`Windows`, `macOS`).
fn read_proc_self_task_tids() -> BTreeSet<u64> {
    read_pool_task_tids(&global_cpu_thread_pool())
}

fn read_pool_task_tids(pool: &CpuThreadPool) -> BTreeSet<u64> {
    let mut tids = BTreeSet::new();
    if std::path::Path::new(PROC_SELF_TASK_DIR).exists() {
        let Ok(entries) = std::fs::read_dir(PROC_SELF_TASK_DIR) else {
            panic!("{PROC_SELF_TASK_DIR} must be readable");
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            match name_str.trim().parse::<u64>() {
                Ok(tid) => {
                    tids.insert(tid);
                }
                Err(err) => {
                    tracing::trace!("skipping non-numeric task dir entry {name_str}: {err}");
                }
            }
        }
    } else {
        tids.insert(0);
        tids.extend(pool.worker_ids());
    }
    assert!(
        !tids.is_empty(),
        "thread ID set must report at least the current thread"
    );
    tids
}

#[derive(Clone)]
struct OwnedQuantizedFixture {
    w_q: Arc<[u32]>,
    scales: Arc<[f32]>,
    biases: Arc<[f32]>,
    shape: QuantizedShape,
}

impl OwnedQuantizedFixture {
    fn build(out_features: usize, in_features: usize, group_size: usize) -> Self {
        let shape = QuantizedShape::new(out_features, in_features, group_size);
        let weights_f32: Vec<f32> = (0..out_features * in_features)
            .map(|idx| {
                let u = f32::from(match u16::try_from(idx % 10_000).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                let phase = u * 0.03125;
                (phase.sin() * 0.9) - (phase.cos() * 0.4)
            })
            .collect();
        let Ok(quantized) = quantize_affine4(
            &weights_f32,
            out_features,
            in_features,
            group_size,
            Estimator::RoundToNearest,
        ) else {
            panic!("quantize_affine4 fixture failed");
        };
        Self {
            w_q: Arc::from(quantized.w_q),
            scales: Arc::from(quantized.scales),
            biases: Arc::from(quantized.biases),
            shape,
        }
    }

    fn as_matrix(&self) -> QuantizedMatrix<'_, f32, f32> {
        QuantizedMatrix {
            w_q: &self.w_q,
            scales: &self.scales,
            biases: &self.biases,
            shape: self.shape,
        }
    }
}

fn run_parallel_host_gemv(mat: &QuantizedMatrix<'_, f32, f32>, x: &[f32], y_out: &mut [f32]) {
    assert!(
        qmv(x, mat, y_out).is_ok(),
        "direct parallel host qmv via CpuThreadPool::global()"
    );
}

fn run_parallel_host_gemm(
    mat: &QuantizedMatrix<'_, f32, f32>,
    x_batch: &[f32],
    num_tokens: usize,
    y_out: &mut [f32],
) {
    assert!(
        qmm(x_batch, mat, num_tokens, y_out).is_ok(),
        "direct parallel host qmm via CpuThreadPool::global()"
    );
}

fn verify_thousand_gemv_iterations(
    mat: &QuantizedMatrix<'_>,
    x_vec: &[f32],
    y_single_gemv: &[f32],
    baseline_tids: &BTreeSet<u64>,
    all_observed_tids: &mut BTreeSet<u64>,
    y_par_gemv: &mut [f32],
) {
    for iter in 0..HOST_GEMV_ITERS {
        y_par_gemv.fill(0.0);
        let before_call_completed = global_cpu_thread_pool().completed_generations();
        run_parallel_host_gemv(mat, x_vec, y_par_gemv);
        let after_call_completed = global_cpu_thread_pool().completed_generations();
        assert_eq!(
            after_call_completed,
            before_call_completed + 1,
            "direct flm_quant::qmv call at iteration {iter} must advance CpuThreadPool::completed_generations()"
        );

        for (a, b) in y_par_gemv.iter().zip(y_single_gemv) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "parallel host GEMV diverged from single-thread reference at iteration {iter}"
            );
        }

        if iter % 100 == 0 || iter + 1 == HOST_GEMV_ITERS {
            let cur_tids = read_proc_self_task_tids();
            assert_eq!(
                cur_tids.len(),
                baseline_tids.len(),
                "/proc/self/task thread count changed at iteration {iter}: baseline={} current={}",
                baseline_tids.len(),
                cur_tids.len()
            );
            assert_eq!(
                cur_tids, *baseline_tids,
                "/proc/self/task TID set changed at iteration {iter}"
            );
            all_observed_tids.extend(cur_tids);
        }
    }
}

#[test]
fn test_persistent_threadpool_no_spawn_across_1000_host_gemv_and_gemm_calls() {
    let _serial = acquire_quiescent_serial_guard();
    let pool = reconfigure_global_cpu_thread_pool(POOL_WORKERS);
    assert_eq!(pool.num_threads(), POOL_WORKERS);
    assert_eq!(pool.spin_iters_before_park(), SPIN_ITERS_BEFORE_PARK);

    let fixture = OwnedQuantizedFixture::build(OUT_FEATURES, IN_FEATURES, GROUP_SIZE);
    let mat = fixture.as_matrix();
    assert_eq!(
        mat.shape.total_words(),
        MIN_PARALLEL_WORDS,
        "fixture matrix must meet MIN_PARALLEL_WORDS ({MIN_PARALLEL_WORDS}) so qmv/qmm dispatch through CpuThreadPool::global()"
    );

    let x_vec: Vec<f32> = (0..IN_FEATURES)
        .map(|i| {
            let u = u16::try_from(i).expect("index fits in u16");
            (f32::from(u) * 0.047).cos() * 0.85 - 0.15
        })
        .collect();

    let x_batch_vec: Vec<f32> = (0..BATCH_TOKENS * IN_FEATURES)
        .map(|i| {
            let u = u16::try_from(i).expect("index fits in u16");
            (f32::from(u) * 0.029).sin() * 0.75 + 0.05
        })
        .collect();

    // 1. Single-threaded reference outputs for Q8_1 GEMV, float GEMV, and GEMM.
    let mut y_single_gemv = vec![0.0_f32; OUT_FEATURES];
    qgemm_q8_1(&mat, &x_vec, 1, &mut y_single_gemv).expect("single-thread qgemm_q8_1 reference");

    let mut x_group_sums = vec![0.0_f32; mat.shape.groups_per_row()];
    compute_x_group_sums(&x_vec, IN_FEATURES, GROUP_SIZE, &mut x_group_sums);
    let mut y_single_float_gemv = vec![0.0_f32; OUT_FEATURES];
    compute_qmv_rows_with_optional_repacked_4x8(
        &x_vec,
        &mat,
        None,
        &x_group_sums,
        &mut y_single_float_gemv,
    )
    .expect("single-thread float qmv reference");

    let mut y_single_batch_gemm = vec![0.0_f32; BATCH_TOKENS * OUT_FEATURES];
    qmm_single_thread(&x_batch_vec, &mat, BATCH_TOKENS, &mut y_single_batch_gemm)
        .expect("single-thread qmm reference");

    let mut y_single_q8_gemm = vec![0.0_f32; BATCH_TOKENS * OUT_FEATURES];
    qgemm_q8_1(&mat, &x_batch_vec, BATCH_TOKENS, &mut y_single_q8_gemm)
        .expect("single-thread qgemm_q8_1 batch reference");

    // 2. Warm-up call: initializes TLS scratch and wakes persistent pool workers via direct `flm_quant::qmv`.
    let pre_warmup_completed = global_cpu_thread_pool().completed_generations();
    let mut y_par_gemv = vec![0.0_f32; OUT_FEATURES];
    run_parallel_host_gemv(&mat, &x_vec, &mut y_par_gemv);
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        pre_warmup_completed + 1,
        "warm-up qmv must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in y_par_gemv.iter().zip(&y_single_gemv) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "warm-up parallel host GEMV must match single-thread GEMV bit-for-bit"
        );
    }

    // 3. Snapshot `/proc/self/task` TIDs and pool telemetry immediately after warm-up.
    let baseline_tids = read_proc_self_task_tids();
    let baseline_spawned = total_pool_threads_spawned();
    let baseline_completed = global_cpu_thread_pool().completed_generations();
    let mut all_observed_tids = baseline_tids.clone();

    // 4. Execute 1,000 direct `flm_quant::qmv` calls across the persistent CpuThreadPool.
    verify_thousand_gemv_iterations(
        &mat,
        &x_vec,
        &y_single_gemv,
        &baseline_tids,
        &mut all_observed_tids,
        &mut y_par_gemv,
    );

    // 5. Execute direct parallel float `compute_qmv_rows`, `flm_quant::qmm`, and `qgemm_q8_1_parallel`.
    let mut y_par_float_gemv = vec![0.0_f32; OUT_FEATURES];
    let before_float_qmv = global_cpu_thread_pool().completed_generations();
    compute_qmv_rows(&x_vec, &mat, &x_group_sums, &mut y_par_float_gemv);
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        before_float_qmv + 1,
        "compute_qmv_rows must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in y_par_float_gemv.iter().zip(&y_single_float_gemv) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "parallel compute_qmv_rows must match single-thread float GEMV bit-for-bit"
        );
    }

    let mut y_par_batch_gemm = vec![0.0_f32; BATCH_TOKENS * OUT_FEATURES];
    let before_qmm = global_cpu_thread_pool().completed_generations();
    run_parallel_host_gemm(&mat, &x_batch_vec, BATCH_TOKENS, &mut y_par_batch_gemm);
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        before_qmm + 1,
        "direct flm_quant::qmm must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in y_par_batch_gemm.iter().zip(&y_single_batch_gemm) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "parallel host GEMM (qmm) must match single-thread GEMM bit-for-bit"
        );
    }

    let mut y_par_q8_gemm = vec![0.0_f32; BATCH_TOKENS * OUT_FEATURES];
    let mut staged_q8 =
        vec![
            0.0_f32;
            OUT_FEATURES.div_ceil(POOL_WORKERS).next_multiple_of(4) * POOL_WORKERS * BATCH_TOKENS
        ];
    let before_q8_gemm = global_cpu_thread_pool().completed_generations();
    qgemm_q8_1_parallel(
        &mat,
        &x_batch_vec,
        BATCH_TOKENS,
        POOL_WORKERS,
        &mut staged_q8,
        &mut y_par_q8_gemm,
    )
    .expect("direct parallel qgemm_q8_1_parallel");
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        before_q8_gemm + 1,
        "direct qgemm_q8_1_parallel must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in y_par_q8_gemm.iter().zip(&y_single_q8_gemm) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "parallel qgemm_q8_1_parallel must match single-thread qgemm_q8_1 bit-for-bit"
        );
    }

    let repacked = repack_q4_tile_4x8(&mat).expect("repack_q4_tile_4x8 fixture");
    let mut single_repacked_out = vec![0.0_f32; OUT_FEATURES];
    let single_pre_dispatch = global_cpu_thread_pool().completed_generations();
    compute_qmv_repacked_4x8(&repacked, &x_vec, &mut single_repacked_out)
        .expect("parallel compute_qmv_repacked_4x8");
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        single_pre_dispatch + 1,
        "compute_qmv_repacked_4x8 must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in single_repacked_out.iter().zip(&y_single_gemv) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "parallel compute_qmv_repacked_4x8 must match single-thread qgemm_q8_1 bit-for-bit"
        );
    }

    let mut batched_repacked_out = vec![0.0_f32; BATCH_TOKENS * OUT_FEATURES];
    let batched_pre_dispatch = global_cpu_thread_pool().completed_generations();
    compute_qmm_repacked_4x8(
        &repacked,
        &x_batch_vec,
        BATCH_TOKENS,
        &mut batched_repacked_out,
    )
    .expect("parallel compute_qmm_repacked_4x8");
    assert_eq!(
        global_cpu_thread_pool().completed_generations(),
        batched_pre_dispatch + 1,
        "compute_qmm_repacked_4x8 must dispatch through CpuThreadPool::global()"
    );
    for (a, b) in batched_repacked_out.iter().zip(&y_single_q8_gemm) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "parallel compute_qmm_repacked_4x8 must match single-thread qgemm_q8_1 batch bit-for-bit"
        );
    }

    let final_tids = read_proc_self_task_tids();
    assert_eq!(
        final_tids, baseline_tids,
        "final /proc/self/task TIDs must match post-warmup baseline exactly"
    );
    assert_eq!(
        all_observed_tids, baseline_tids,
        "zero transient OS threads may be spawned across 1,000 host GEMV calls"
    );
    assert_eq!(
        total_pool_threads_spawned(),
        baseline_spawned,
        "total_pool_threads_spawned must not increase after warm-up"
    );
    let final_completed = global_cpu_thread_pool().completed_generations();
    assert_eq!(
        final_completed,
        baseline_completed + HOST_GEMV_ITERS + 5,
        "completed_generations must advance for every parallel qmv, compute_qmv_rows, qmm, qgemm_q8_1_parallel, compute_qmv_repacked_4x8, and compute_qmm_repacked_4x8 call"
    );
}

#[test]
fn test_threadpool_worker_panic_propagates_and_pool_recovers_without_deadlock() {
    let _serial = acquire_quiescent_serial_guard();
    let pool = CpuThreadPool::new(POOL_WORKERS);
    let baseline_tids = read_proc_self_task_tids();
    let baseline_spawned = total_pool_threads_spawned();

    let panic_result = catch_unwind(AssertUnwindSafe(|| {
        let mut buf = vec![0_u32; 64];
        pool.parallel_for_chunks_mut(&mut buf, 16, |chunk_idx, chunk| {
            assert!(
                chunk_idx != 2,
                "l141_simulated_worker_panic_on_chunk_{chunk_idx}"
            );
            for item in chunk.iter_mut() {
                *item = 42;
            }
        });
    }));

    let err_payload = panic_result.expect_err("worker panic must propagate to calling thread");
    let panic_msg = if let Some(s) = err_payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = err_payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("unknown_panic_payload")
    };
    assert!(
        panic_msg.contains("l141_simulated_worker_panic_on_chunk_2"),
        "propagated panic message must preserve worker panic payload, got: {panic_msg}"
    );

    // Verify no worker threads died or respawned and subsequent calls on the same pool succeed.
    let post_panic_tids = read_proc_self_task_tids();
    assert_eq!(
        post_panic_tids, baseline_tids,
        "worker threads must stay alive across caught worker panics"
    );
    assert_eq!(
        total_pool_threads_spawned(),
        baseline_spawned,
        "no replacement threads should be spawned after caught worker panic"
    );

    let mut recovery_buf: Vec<u32> = (0..64).collect();
    pool.parallel_for_chunks_mut(&mut recovery_buf, 16, |chunk_idx, chunk| {
        let addend = u32::try_from(chunk_idx + 1).expect("chunk_idx fits u32") * 10;
        for v in chunk.iter_mut() {
            *v += addend;
        }
    });
    assert_eq!(recovery_buf[0], 10);
    assert_eq!(recovery_buf[16], 16 + 20);
    assert_eq!(recovery_buf[32], 32 + 30);
    assert_eq!(recovery_buf[48], 48 + 40);

    // Also exercise parallel_for_chunks, parallel_for_range, and parallel_map helpers.
    let sum_acc = Arc::new(Mutex::new(0_u32));
    let sum_ref = Arc::clone(&sum_acc);
    parallel_for_chunks(&recovery_buf, 16, move |_idx, chunk| {
        let local_sum: u32 = chunk.iter().copied().sum();
        let mut guard = sum_ref.lock().unwrap_or_else(PoisonError::into_inner);
        *guard += local_sum;
    });
    let expected_sum: u32 = recovery_buf.iter().copied().sum();
    assert_eq!(
        *sum_acc.lock().unwrap_or_else(PoisonError::into_inner),
        expected_sum
    );

    let range_acc = Arc::new(Mutex::new(0_usize));
    let range_ref = Arc::clone(&range_acc);
    parallel_for_range(128, 16, move |_worker_idx, range| {
        let mut guard = range_ref.lock().unwrap_or_else(PoisonError::into_inner);
        *guard += range.len();
    });
    assert_eq!(
        *range_acc.lock().unwrap_or_else(PoisonError::into_inner),
        128
    );

    let mapped = parallel_map(&[2_u32, 4, 6, 8, 10, 12, 14, 16], |idx, &val| {
        u32::try_from(idx).expect("idx fits u32") + val * 2
    });
    assert_eq!(mapped, vec![4, 9, 14, 19, 24, 29, 34, 39]);
}

#[test]
fn test_gate_r_per_call_pool_creation_grows_thread_count_and_fails_invariant() {
    let _serial = acquire_quiescent_serial_guard();
    let baseline_tids = read_proc_self_task_tids();
    let baseline_spawned = total_pool_threads_spawned();
    let mut cumulative_tids = baseline_tids.clone();

    // Simulate the broken per-call pool creation behaviour that Gate R guards against.
    for _ in 0..GATE_R_EPHEMERAL_POOLS {
        let ephemeral_pool = CpuThreadPool::new(GATE_R_EPHEMERAL_POOL_THREADS);
        assert_eq!(
            ephemeral_pool.background_workers(),
            GATE_R_EPHEMERAL_POOL_THREADS - 1,
            "the caller participates, so a pool of N threads spawns N - 1 background workers"
        );
        let mut out = vec![0_u32; 16];
        ephemeral_pool.parallel_for_chunks_mut(&mut out, 8, |_idx, chunk| {
            for v in chunk.iter_mut() {
                *v = 1;
            }
        });
        cumulative_tids.extend(read_pool_task_tids(&ephemeral_pool));
    }

    let post_spawned = total_pool_threads_spawned();
    let per_call_spawns = GATE_R_EPHEMERAL_POOLS * (GATE_R_EPHEMERAL_POOL_THREADS - 1);
    assert!(
        post_spawned >= baseline_spawned + per_call_spawns,
        "Gate R: creating a pool per call must grow total_pool_threads_spawned (baseline={baseline_spawned}, post={post_spawned})"
    );
    assert!(
        cumulative_tids.len() > baseline_tids.len(),
        "Gate R: creating a pool per call must introduce new OS TIDs in /proc/self/task"
    );
}
