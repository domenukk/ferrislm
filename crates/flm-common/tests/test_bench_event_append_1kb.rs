// verification-level: V8
//! Benchmark test for 1 kB event append throughput and p50/p99 latency.
//!
//! Evaluates `redb` direct synchronous durability vs group-commit batched append
//! for 1,024-byte event records on storage.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use redb::{Database, Durability, TableDefinition};

const EVENT_PAYLOAD_SIZE_BYTES: usize = 1024;
const BENCH_ITERATIONS: usize = 1000;
const GROUP_COMMIT_BATCH_SIZE: usize = 16;
const MIN_GROUP_COMMIT_THROUGHPUT_OPS_PER_SEC: f64 = 1000.0;
const MAX_GROUP_COMMIT_P50_US: f64 = 1000.0;
const MIN_GROUP_COMMIT_SPEEDUP_OVER_SYNC: f64 = 5.0;

const EVENTS_TABLE: TableDefinition<'static, u64, &'static [u8]> =
    TableDefinition::new("bench_events");

struct LatencyStats {
    p50_us: f64,
    p99_us: f64,
    mean_us: f64,
    throughput_ops_per_sec: f64,
}

fn compute_stats(mut latencies_us: Vec<f64>, total_elapsed: Duration) -> LatencyStats {
    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = latencies_us.len();
    assert!(n > 0);

    let p50_idx = n.div_euclid(2);
    let p99_idx = (n * 99).div_euclid(100);

    let p50_us = latencies_us.get(p50_idx).copied().unwrap_or(f64::NAN);
    let p99_us = latencies_us
        .get(p99_idx.min(n.saturating_sub(1)))
        .copied()
        .unwrap_or(f64::NAN);
    let sum: f64 = latencies_us.iter().sum();
    let n_f64 = u32::try_from(n).map_or(f64::NAN, f64::from);
    let mean_us = sum / n_f64;
    let throughput_ops_per_sec = n_f64 / total_elapsed.as_secs_f64();

    LatencyStats {
        p50_us,
        p99_us,
        mean_us,
        throughput_ops_per_sec,
    }
}

fn unique_temp_db_path(name: &str) -> PathBuf {
    let now = Instant::now().elapsed().as_nanos();
    std::env::temp_dir().join(format!("flm_bench_{name}_{now}.redb"))
}

#[test]
fn test_bench_redb_1kb_event_append() {
    let db_path = unique_temp_db_path("immediate");
    let db = Database::create(&db_path).expect("create benchmark db");

    let payload = vec![0x42u8; EVENT_PAYLOAD_SIZE_BYTES];

    // Warm-up
    {
        let write_txn = db.begin_write().expect("warmup txn");
        {
            let mut table = write_txn.open_table(EVENTS_TABLE).expect("open table");
            table.insert(0u64, payload.as_slice()).expect("insert");
        }
        write_txn.commit().expect("commit");
    }

    // Benchmark 1: Group-Commit Batched (Batch Size = 16)
    let group_path = unique_temp_db_path("group_commit");
    let group_db = Database::create(&group_path).expect("create group db");

    let mut group_latencies = Vec::with_capacity(BENCH_ITERATIONS);
    let group_start = Instant::now();

    for batch_chunk in (0..BENCH_ITERATIONS)
        .collect::<Vec<_>>()
        .chunks(GROUP_COMMIT_BATCH_SIZE)
    {
        let batch_start = Instant::now();
        let write_txn = group_db.begin_write().expect("begin write");
        {
            let mut table = write_txn.open_table(EVENTS_TABLE).expect("open table");
            for &idx in batch_chunk {
                table
                    .insert(idx as u64, payload.as_slice())
                    .expect("insert");
            }
        }
        write_txn.commit().expect("commit");
        let batch_elapsed = batch_start.elapsed().as_secs_f64() * 1_000_000.0;
        let batch_len_f64 = u32::try_from(batch_chunk.len()).map_or(f64::NAN, f64::from);
        let per_op_us = batch_elapsed / batch_len_f64;
        for _ in 0..batch_chunk.len() {
            group_latencies.push(per_op_us);
        }
    }
    let group_total = group_start.elapsed();
    let group_stats = compute_stats(group_latencies, group_total);

    // Benchmark 2: Unbatched Single-Item Immediate Durability (fsync per append)
    let sync_path = unique_temp_db_path("sync_immediate");
    let sync_db = Database::create(&sync_path).expect("create sync db");
    let sync_iterations = 100;
    let mut sync_latencies = Vec::with_capacity(sync_iterations);
    let sync_start = Instant::now();

    for i in 0..sync_iterations {
        let op_start = Instant::now();
        let mut write_txn = sync_db.begin_write().expect("begin write");
        write_txn
            .set_durability(Durability::Immediate)
            .expect("set durability");
        {
            let mut table = write_txn.open_table(EVENTS_TABLE).expect("open table");
            table.insert(i as u64, payload.as_slice()).expect("insert");
        }
        write_txn.commit().expect("commit");
        let op_elapsed_us = op_start.elapsed().as_secs_f64() * 1_000_000.0;
        sync_latencies.push(op_elapsed_us);
    }
    let sync_total = sync_start.elapsed();
    let sync_stats = compute_stats(sync_latencies, sync_total);

    // Benchmark 3: Durability::None (in-memory buffer + OS write without fsync)
    let none_path = unique_temp_db_path("none");
    let none_db = Database::create(&none_path).expect("create none db");

    let mut none_latencies = Vec::with_capacity(BENCH_ITERATIONS);
    let none_start = Instant::now();

    for i in 0..BENCH_ITERATIONS {
        let op_start = Instant::now();
        let mut write_txn = none_db.begin_write().expect("begin write");
        write_txn
            .set_durability(Durability::None)
            .expect("set durability");
        {
            let mut table = write_txn.open_table(EVENTS_TABLE).expect("open table");
            table.insert(i as u64, payload.as_slice()).expect("insert");
        }
        write_txn.commit().expect("commit");
        let op_elapsed_us = op_start.elapsed().as_secs_f64() * 1_000_000.0;
        none_latencies.push(op_elapsed_us);
    }
    let none_total = none_start.elapsed();
    let none_stats = compute_stats(none_latencies, none_total);

    println!("\n=== 1 kB Event Append Benchmark Results ===");
    println!(
        "Single-Item Sync (Immediate): p50 = {:.2} µs, p99 = {:.2} µs, mean = {:.2} µs, throughput = {:.1} ops/s",
        sync_stats.p50_us, sync_stats.p99_us, sync_stats.mean_us, sync_stats.throughput_ops_per_sec,
    );
    println!(
        "Group-Commit (batch={}):       p50 = {:.2} µs, p99 = {:.2} µs, mean = {:.2} µs, throughput = {:.1} ops/s",
        GROUP_COMMIT_BATCH_SIZE,
        group_stats.p50_us,
        group_stats.p99_us,
        group_stats.mean_us,
        group_stats.throughput_ops_per_sec,
    );
    println!(
        "Durability::None (Async):     p50 = {:.2} µs, p99 = {:.2} µs, mean = {:.2} µs, throughput = {:.1} ops/s",
        none_stats.p50_us, none_stats.p99_us, none_stats.mean_us, none_stats.throughput_ops_per_sec,
    );
    // Verifications:
    // 1. Group-commit throughput must meet minimum batching threshold.
    assert!(
        group_stats.throughput_ops_per_sec >= MIN_GROUP_COMMIT_THROUGHPUT_OPS_PER_SEC,
        "Group commit throughput too low: {:.1} ops/s (min: {:.1})",
        group_stats.throughput_ops_per_sec,
        MIN_GROUP_COMMIT_THROUGHPUT_OPS_PER_SEC
    );

    // 2. Group-commit must be significantly faster than unbatched sync.
    assert!(
        group_stats.throughput_ops_per_sec
            >= sync_stats.throughput_ops_per_sec * MIN_GROUP_COMMIT_SPEEDUP_OVER_SYNC,
        "Group commit speedup too low: {:.1} vs sync {:.1}",
        group_stats.throughput_ops_per_sec,
        sync_stats.throughput_ops_per_sec
    );

    // 3. Group-commit p50 latency must be within bounded threshold.
    assert!(
        group_stats.p50_us <= MAX_GROUP_COMMIT_P50_US,
        "Group commit p50 too high: {:.2} µs (max: {:.2})",
        group_stats.p50_us,
        MAX_GROUP_COMMIT_P50_US
    );

    // Cleanup
    if let Err(e) = std::fs::remove_file(&db_path) {
        tracing::trace!(error = %e, "Failed to remove test db file");
    }
    if let Err(e) = std::fs::remove_file(&group_path) {
        tracing::trace!(error = %e, "Failed to remove test db file");
    }
    if let Err(e) = std::fs::remove_file(&sync_path) {
        tracing::trace!(error = %e, "Failed to remove test db file");
    }
    if let Err(e) = std::fs::remove_file(&none_path) {
        tracing::trace!(error = %e, "Failed to remove test db file");
    }
}
