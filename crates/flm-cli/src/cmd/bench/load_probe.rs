//! Model weight page-cache probing and load-phase I/O instrumentation.

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use super::{BYTES_PER_MIB, LoadInsights, LoadPhase, u64_to_f64};

/// Start-of-phase marker for wall time and storage traffic.
#[derive(Clone, Copy)]
pub(super) struct IoMark {
    at: Instant,
    storage_read_bytes: Option<u64>,
    counters: Option<flm_common::ProcessResourceCounters>,
}

impl IoMark {
    pub(super) fn now() -> Self {
        Self {
            storage_read_bytes: flm_common::probe_process_disk_read_bytes(),
            counters: flm_common::probe_process_resource_counters(),
            at: Instant::now(),
        }
    }

    pub(super) fn phase(&self) -> LoadPhase {
        let ms = self.at.elapsed().as_secs_f64() * 1000.0;
        LoadPhase {
            ms,
            storage_read_bytes: flm_common::probe_process_disk_read_bytes()
                .zip(self.storage_read_bytes)
                .map(|(after, before)| after.saturating_sub(before)),
            major_faults: flm_common::probe_process_resource_counters()
                .zip(self.counters)
                .map(|(after, before)| after.delta_since(&before).major_faults),
        }
    }
}

/// Weight files of a model directory (`.safetensors`, `.gguf`, `.bin`).
fn model_weight_files(model_dir: &Path) -> Vec<PathBuf> {
    const WEIGHT_EXTENSIONS: [&str; 3] = ["safetensors", "gguf", "bin"];
    let entries = match std::fs::read_dir(model_dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(error = %err, dir = %model_dir.display(), "cannot list model dir");
            return Vec::new();
        }
    };
    let mut files: Vec<_> = entries
        .filter_map(|res| match res {
            Ok(e) => Some(e.path()),
            Err(err) => {
                tracing::debug!(error = %err, "failed reading dir entry in model_weight_files");
                None
            }
        })
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| WEIGHT_EXTENSIONS.contains(&e))
        })
        .collect();
    files.sort();
    files
}

/// Page-cache residency of the model files, optionally after asking the OS to evict them.
pub(super) struct PageCacheProbe {
    model_file_bytes: u64,
    resident_bytes: Option<u64>,
    evicted: Option<bool>,
}

pub(super) fn probe_model_page_cache(model_dir: &Path, evict: bool) -> PageCacheProbe {
    let files = model_weight_files(model_dir);
    let evicted = if evict {
        let mut all = true;
        for file in &files {
            match flm_common::evict_file_from_page_cache(file) {
                Ok(done) => all &= done,
                Err(err) => {
                    tracing::warn!(error = %err, file = %file.display(), "page-cache eviction failed");
                    all = false;
                }
            }
        }
        Some(all && !files.is_empty())
    } else {
        None
    };
    let mut model_file_bytes = 0u64;
    let mut resident_bytes = Some(0u64);
    for file in &files {
        match flm_common::probe_file_page_cache_residency(file) {
            Ok(res) => {
                model_file_bytes = model_file_bytes.saturating_add(res.file_bytes);
                resident_bytes = resident_bytes.map(|r| r.saturating_add(res.resident_bytes));
            }
            Err(err) => {
                tracing::debug!(error = %err, file = %file.display(), "page-cache residency unavailable");
                model_file_bytes =
                    model_file_bytes.saturating_add(std::fs::metadata(file).map_or(0, |m| m.len()));
                resident_bytes = None;
            }
        }
    }
    PageCacheProbe {
        model_file_bytes,
        resident_bytes,
        evicted,
    }
}

pub(super) fn build_load_insights(
    cache: &PageCacheProbe,
    eviction_requested: bool,
    engine_load: LoadPhase,
    gpu_init: LoadPhase,
) -> LoadInsights {
    let total_ms = engine_load.ms + gpu_init.ms;
    let storage = engine_load
        .storage_read_bytes
        .zip(gpu_init.storage_read_bytes)
        .map(|(a, b)| a.saturating_add(b));
    LoadInsights {
        model_file_bytes: cache.model_file_bytes,
        page_cache_resident_bytes_before: cache.resident_bytes,
        page_cache_state: cache
            .resident_bytes
            .map_or(flm_common::PageCacheState::Unknown, |r| {
                flm_common::PageCacheState::classify(r, cache.model_file_bytes)
            }),
        page_cache_eviction_requested: eviction_requested,
        page_cache_evicted: cache.evicted,
        engine_load,
        gpu_init,
        total_ms,
        storage_read_mib_per_s: if total_ms > 0.0 {
            storage.map(|b| u64_to_f64(b) / BYTES_PER_MIB / (total_ms / 1000.0))
        } else {
            None
        },
    }
}
