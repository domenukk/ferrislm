//! Measured storage telemetry and device storage profiling (`L80.D.2`).

use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{LazyLock, RwLock},
    time::Instant,
};

use crate::{Parallelism, policy::StorageProfile};

const PROBE_CHUNK_BYTES: usize = 64 * 1024;
const PROBE_SAMPLE_ROUNDS: usize = 4;
const MIN_SEQUENTIAL_BYTES_PER_SEC: u64 = 100_000_000; // 100 MB/s
const MAX_SEQUENTIAL_BYTES_PER_SEC: u64 = 50_000_000_000; // 50 GB/s
const MIN_RANDOM_LATENCY_NANOS: u64 = 1_000; // 1 µs
const MAX_RANDOM_LATENCY_NANOS: u64 = 50_000_000; // 50 ms
const FALLBACK_SEQUENTIAL_BYTES_PER_SEC: u64 = 3_000_000_000; // 3 GB/s
const FALLBACK_RANDOM_LATENCY_NANOS: u64 = 15_000; // 15 µs
const MAX_STORAGE_PARALLELISM: usize = 8;

static STORAGE_PROBE_CACHE: LazyLock<RwLock<HashMap<PathBuf, StorageProfile>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn canonicalize_or_original(path: &Path) -> PathBuf {
    match path.canonicalize() {
        Ok(canonical) => canonical,
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "canonicalize failed; using original path");
            path.to_path_buf()
        }
    }
}

fn derive_storage_parallelism() -> usize {
    let cores = Parallelism::host().worker_count();
    cores.clamp(1, MAX_STORAGE_PARALLELISM)
}

fn find_candidate_probe_file(dir_or_file: &Path) -> Option<PathBuf> {
    if dir_or_file.is_file() {
        return Some(dir_or_file.to_path_buf());
    }
    if !dir_or_file.is_dir() {
        return None;
    }
    let Ok(entries) = std::fs::read_dir(dir_or_file) else {
        return None;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let p = entry.path();
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

const NANOS_PER_SEC_U128: u128 = 1_000_000_000;

fn measure_file_storage(path: &Path) -> Option<(u64, u64)> {
    let Ok(mut file) = File::open(path) else {
        return None;
    };
    let Ok(meta) = file.metadata() else {
        return None;
    };
    let len = meta.len();
    let Ok(probe_chunk_u64) = u64::try_from(PROBE_CHUNK_BYTES) else {
        return None;
    };
    if len < probe_chunk_u64 {
        return None;
    }

    let mut buf = vec![0u8; PROBE_CHUNK_BYTES];

    // Measure sequential throughput using integer u128 arithmetic.
    let t_seq_start = Instant::now();
    let bytes_read = match file.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return None,
    };
    let seq_nanos = t_seq_start.elapsed().as_nanos();
    let bytes_u128 = match u128::try_from(bytes_read).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let sequential_bytes_per_sec = match bytes_u128
        .saturating_mul(NANOS_PER_SEC_U128)
        .checked_div(seq_nanos)
    {
        Some(bps) => match u64::try_from(bps) {
            Ok(val) => val,
            Err(_overflow) => MAX_SEQUENTIAL_BYTES_PER_SEC,
        },
        None => FALLBACK_SEQUENTIAL_BYTES_PER_SEC,
    };

    // Measure random seek and read latency
    let max_offset = len.saturating_sub(probe_chunk_u64);
    let mut total_latency_nanos: u64 = 0;
    let mut successful_samples: usize = 0;
    let Ok(sample_rounds_u64) = u64::try_from(PROBE_SAMPLE_ROUNDS) else {
        return None;
    };
    let divisor = sample_rounds_u64.saturating_add(1);

    for i in 0..sample_rounds_u64 {
        let round_idx = i.saturating_add(1);
        let offset = if max_offset > 0 {
            (max_offset.saturating_mul(round_idx)).div_euclid(divisor)
        } else {
            0
        };
        let t_seek = Instant::now();
        match file.seek(SeekFrom::Start(offset)) {
            Ok(_) => {
                let mut small_buf = [0u8; 4096];
                match file.read(&mut small_buf) {
                    Ok(n) if n > 0 => {
                        let elapsed_dur = t_seek.elapsed();
                        let elapsed_u64 = elapsed_dur
                            .as_secs()
                            .saturating_mul(1_000_000_000)
                            .saturating_add(u64::from(elapsed_dur.subsec_nanos()));
                        total_latency_nanos = total_latency_nanos.saturating_add(elapsed_u64);
                        successful_samples += 1;
                    }
                    Ok(_) => {}
                    Err(read_err) => {
                        tracing::debug!(error = %read_err, "Storage random read probe failed");
                    }
                }
            }
            Err(seek_err) => {
                tracing::debug!(error = %seek_err, "Storage random seek probe failed");
            }
        }
    }

    let samples_u64 = match u64::try_from(successful_samples).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let random_latency_nanos = match total_latency_nanos.checked_div(samples_u64) {
        Some(val) => val,
        None => FALLBACK_RANDOM_LATENCY_NANOS,
    };

    Some((
        sequential_bytes_per_sec.clamp(MIN_SEQUENTIAL_BYTES_PER_SEC, MAX_SEQUENTIAL_BYTES_PER_SEC),
        random_latency_nanos.clamp(MIN_RANDOM_LATENCY_NANOS, MAX_RANDOM_LATENCY_NANOS),
    ))
}

/// Execute a measured storage telemetry probe for the given directory or file path.
///
/// Returns a cached [`StorageProfile`] if previously measured for this canonical path,
/// or performs an active I/O benchmark and records the measurement.
#[must_use]
pub fn probe_storage_profile(path: &Path) -> StorageProfile {
    let key = canonicalize_or_original(path);

    if let Some(profile) = STORAGE_PROBE_CACHE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
    {
        return profile.clone();
    }

    let candidate = find_candidate_probe_file(&key).or_else(|| find_candidate_probe_file(path));
    let (seq_bps, rand_nanos) = candidate
        .as_deref()
        .and_then(measure_file_storage)
        .unwrap_or((
            FALLBACK_SEQUENTIAL_BYTES_PER_SEC,
            FALLBACK_RANDOM_LATENCY_NANOS,
        ));

    let parallelism = derive_storage_parallelism();
    let profile = StorageProfile {
        sequential_read_bytes_per_sec: seq_bps,
        random_read_latency_nanos: rand_nanos,
        parallelism,
    };

    STORAGE_PROBE_CACHE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, profile.clone());

    profile
}

/// Clear the measured storage probe cache (primarily for tests).
pub fn clear_storage_probe_cache() {
    STORAGE_PROBE_CACHE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}
