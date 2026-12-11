#![forbid(unsafe_code)]
//! Load-kill crash breadcrumb (`afterLoadDeath`) and mobile browser tab memory ceilings.
//!
//! Detects silent OS kills (iOS Jetsam, Android LMK, browser tab OOM) during shard weight loading
//! by persisting an fsynced breadcrumb before loading and removing it on clean completion.

use std::{
    fs::{self, File},
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static TMP_BREADCRUMB_SEQ: AtomicU64 = AtomicU64::new(0);

use flm_config::placement::LayerRangeSpec;
use serde::{Deserialize, Serialize};

use super::solver::BYTES_PER_GIB;

/// Filename of the un-cleared in-flight model-load breadcrumb inside a worker's state directory.
pub const SHARD_LOAD_BREADCRUMB_FILENAME: &str = "shard_load_breadcrumb.json";
/// Filename recording the last cleanly completed model-load memory pledge.
pub const SHARD_LOAD_CLEAN_FILENAME: &str = "shard_load_clean.json";

/// Measured iOS Safari per-tab WebGPU/WASM memory ceiling (`1.0 GiB`, `pooled#207`).
pub const IOS_SAFARI_TAB_CEILING_BYTES: u64 = BYTES_PER_GIB;
/// Measured Android browser per-tab ceiling on `<= 2 GiB` devices (`0.5 GiB`, `pooled#207`).
pub const ANDROID_BROWSER_LOW_RAM_CEILING_BYTES: u64 = BYTES_PER_GIB >> 1;
/// Measured Android browser per-tab ceiling on `3..=7 GiB` devices (`1.0 GiB`, `pooled#207`).
pub const ANDROID_BROWSER_MID_RAM_CEILING_BYTES: u64 = BYTES_PER_GIB;
/// Measured Android browser per-tab ceiling on `>= 8 GiB` devices (`2.0 GiB`, `pooled#207`).
pub const ANDROID_BROWSER_HIGH_RAM_CEILING_BYTES: u64 = 2 * BYTES_PER_GIB;
/// Android `navigator.deviceMemory` low-RAM threshold (`<= 2 GiB`).
pub const ANDROID_LOW_DEVICE_MEMORY_GB: u8 = 2;
/// Android `navigator.deviceMemory` flagship threshold (`>= 8 GiB`).
pub const ANDROID_HIGH_DEVICE_MEMORY_GB: u8 = 8;
/// Consecutive silent load deaths at or above which a worker is excluded as spare/ask-only (`2`).
pub const MAX_RECOVERABLE_LOAD_DEATHS: u8 = 2;

/// Mobile browser runtime classification governing per-tab memory pledge caps (`pooled#207`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MobileBrowserKind {
    /// iOS / iPadOS `WebKit` Safari or PWA tab (strict `1.0 GiB` Jetsam ceiling).
    IosSafari,
    /// Android Chromium / Firefox browser tab tiered by `navigator.deviceMemory` GiB.
    AndroidBrowser {
        /// Reported `navigator.deviceMemory` in GiB (rounded).
        device_memory_gb: u8,
    },
}

impl MobileBrowserKind {
    /// Maximum safe resident memory budget (`bytes`) a single mobile browser tab may pledge.
    #[must_use]
    pub const fn tab_memory_ceiling_bytes(self) -> u64 {
        match self {
            Self::IosSafari => IOS_SAFARI_TAB_CEILING_BYTES,
            Self::AndroidBrowser { device_memory_gb } => {
                if device_memory_gb <= ANDROID_LOW_DEVICE_MEMORY_GB {
                    ANDROID_BROWSER_LOW_RAM_CEILING_BYTES
                } else if device_memory_gb < ANDROID_HIGH_DEVICE_MEMORY_GB {
                    ANDROID_BROWSER_MID_RAM_CEILING_BYTES
                } else {
                    ANDROID_BROWSER_HIGH_RAM_CEILING_BYTES
                }
            }
        }
    }
}

/// Post-crash memory share adjustment computed after silent OS load kills (`afterLoadDeath`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "decision", content = "bytes", rename_all = "snake_case")]
pub enum PostCrashShareDecision {
    /// Zero prior load deaths: full reported usable memory remains eligible.
    Unchanged,
    /// One prior load death on a multi-layer slice: halve the phone's pledge (at least 1 layer).
    ReducedBytes(u64),
    /// Two or more consecutive load deaths (or crash on a single layer): exclude from serving.
    ExcludeWorker,
}

/// Computes the safe post-crash memory pledge cap following `consecutive_deaths` un-cleared load
/// attempts (`pooled#207`).
///
/// - `consecutive_deaths == 0` -> [`PostCrashShareDecision::Unchanged`]
/// - `consecutive_deaths == 1 && layers_attempted > 1` ->
///   `ReducedBytes(max(layer_bytes, min(prior_pledge_bytes / 2, (layers_attempted / 2) * layer_bytes)))`
/// - `consecutive_deaths >= 2 || layers_attempted <= 1` -> [`PostCrashShareDecision::ExcludeWorker`]
#[must_use]
pub fn compute_post_crash_pledge_cap(
    layers_attempted: usize,
    layer_bytes: u64,
    prior_pledge_bytes: u64,
    consecutive_deaths: u8,
) -> PostCrashShareDecision {
    if consecutive_deaths == 0 {
        return PostCrashShareDecision::Unchanged;
    }
    if consecutive_deaths >= MAX_RECOVERABLE_LOAD_DEATHS || layers_attempted <= 1 {
        return PostCrashShareDecision::ExcludeWorker;
    }
    let half_pledge = prior_pledge_bytes.div_euclid(2);
    let half_layers_bytes = (layers_attempted.div_euclid(2) as u64).saturating_mul(layer_bytes);
    let reduced = layer_bytes.max(half_pledge.min(half_layers_bytes));
    PostCrashShareDecision::ReducedBytes(reduced)
}

/// On-disk JSON record written atomically before a shard load begins and removed once it finishes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardLoadBreadcrumb {
    /// Canonical model identifier or directory name being loaded.
    pub model_id: String,
    /// Inclusive starting decoder layer index attempted.
    pub start_layer: usize,
    /// Exclusive ending decoder layer index attempted.
    pub end_layer: usize,
    /// Memory bytes pledged for this load attempt.
    pub pledged_bytes: u64,
    /// Number of consecutive un-cleared load attempts (`1` on first death, `2+` on repeat death).
    pub consecutive_deaths: u8,
    /// Last known-good memory pledge that completed loading cleanly for this model, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_clean_pledge_bytes: Option<u64>,
    /// Unix epoch timestamp (seconds) when the load started.
    pub started_epoch_secs: u64,
}

impl ShardLoadBreadcrumb {
    /// Number of decoder layers attempted (`end_layer - start_layer`).
    #[must_use]
    pub const fn layers_attempted(&self) -> usize {
        self.end_layer.saturating_sub(self.start_layer)
    }

    /// Derives the [`PostCrashShareDecision`] assuming `self` survived an un-cleared OS kill.
    #[must_use]
    pub fn post_crash_decision(&self) -> PostCrashShareDecision {
        let layers = self.layers_attempted();
        let approx_layer_bytes = if layers == 0 {
            self.pledged_bytes
        } else {
            self.pledged_bytes.div_ceil(layers as u64)
        };
        compute_post_crash_pledge_cap(
            layers,
            approx_layer_bytes,
            self.pledged_bytes,
            self.consecutive_deaths,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CleanLoadReceipt {
    model_id: String,
    last_clean_pledge_bytes: u64,
    completed_epoch_secs: u64,
}

/// Durable file-backed guard tracking an in-flight layer-range model load.
#[derive(Debug)]
pub struct LoadCrashGuard {
    state_dir: PathBuf,
    breadcrumb_path: PathBuf,
    breadcrumb: ShardLoadBreadcrumb,
    prior_breadcrumb: Option<ShardLoadBreadcrumb>,
}

impl LoadCrashGuard {
    /// Inspects any un-cleared prior `shard_load_breadcrumb.json` for `model_id`, increments
    /// `consecutive_deaths`, and atomically persists (`write` + `sync_all` + `rename`) a fresh
    /// breadcrumb before engine weight loading begins.
    ///
    /// # Errors
    /// Returns [`io::Error`] if `state_dir` cannot be created or the breadcrumb cannot be synced.
    pub fn begin(
        state_dir: &Path,
        model_id: &str,
        range: LayerRangeSpec,
        pledged_bytes: u64,
    ) -> io::Result<Self> {
        fs::create_dir_all(state_dir)?;
        let breadcrumb_path = state_dir.join(SHARD_LOAD_BREADCRUMB_FILENAME);
        let prior_breadcrumb = inspect_load_crash_breadcrumb(state_dir, model_id)?;
        let clean_pledge = read_last_clean_pledge_bytes(state_dir, model_id)?;
        let last_clean_pledge_bytes = clean_pledge.or_else(|| {
            prior_breadcrumb
                .as_ref()
                .and_then(|prev| prev.last_clean_pledge_bytes)
        });
        let consecutive_deaths = match prior_breadcrumb {
            Some(ref prev) => prev.consecutive_deaths.saturating_add(1),
            None => 1,
        };
        let breadcrumb = ShardLoadBreadcrumb {
            model_id: model_id.to_owned(),
            start_layer: range.start,
            end_layer: range.end,
            pledged_bytes,
            consecutive_deaths,
            last_clean_pledge_bytes,
            started_epoch_secs: current_epoch_secs(),
        };
        write_json_atomic_fsync(&breadcrumb_path, &breadcrumb)?;
        Ok(Self {
            state_dir: state_dir.to_path_buf(),
            breadcrumb_path,
            breadcrumb,
            prior_breadcrumb,
        })
    }

    /// Un-cleared breadcrumb left behind by a previous killed load of the same `model_id`, if any.
    #[must_use]
    pub const fn prior_crash_breadcrumb(&self) -> Option<&ShardLoadBreadcrumb> {
        self.prior_breadcrumb.as_ref()
    }

    /// Count of consecutive prior un-cleared load deaths observed before this attempt (`0` if clean).
    #[must_use]
    pub const fn prior_consecutive_deaths(&self) -> u8 {
        match self.prior_breadcrumb {
            Some(ref prev) => prev.consecutive_deaths,
            None => 0,
        }
    }

    /// Active breadcrumb persisted on disk for the current load attempt.
    #[must_use]
    pub const fn active_breadcrumb(&self) -> &ShardLoadBreadcrumb {
        &self.breadcrumb
    }

    /// Removes the in-flight crash breadcrumb after weights finish loading cleanly and records
    /// `last_clean_pledge_bytes` for `model_id`.
    ///
    /// # Errors
    /// Returns [`io::Error`] if removing the breadcrumb or persisting the clean receipt fails.
    pub fn disarm_on_load_complete(self) -> io::Result<u64> {
        match fs::remove_file(&self.breadcrumb_path) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        let receipt = CleanLoadReceipt {
            model_id: self.breadcrumb.model_id,
            last_clean_pledge_bytes: self.breadcrumb.pledged_bytes,
            completed_epoch_secs: current_epoch_secs(),
        };
        let clean_path = self.state_dir.join(SHARD_LOAD_CLEAN_FILENAME);
        write_json_atomic_fsync(&clean_path, &receipt)?;
        Ok(receipt.last_clean_pledge_bytes)
    }

    /// Disarms the active load breadcrumb after an orderly non-OOM Rust error without writing a
    /// clean-load receipt. Restores any prior un-cleared crash breadcrumb so its `consecutive_deaths`
    /// counter is neither lost nor falsely escalated.
    ///
    /// # Errors
    /// Returns [`io::Error`] if removing or restoring the breadcrumb file fails.
    pub fn disarm_on_non_oom_error(self) -> io::Result<()> {
        match self.prior_breadcrumb {
            Some(ref prev) => write_json_atomic_fsync(&self.breadcrumb_path, prev),
            None => match fs::remove_file(&self.breadcrumb_path) {
                Ok(()) => Ok(()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(err) => Err(err),
            },
        }
    }
}

/// Inspects `state_dir/shard_load_breadcrumb.json` and returns it when present and matching `model_id`.
///
/// # Errors
/// Returns [`io::Error`] if reading an existing breadcrumb file fails with an unexpected OS error.
pub fn inspect_load_crash_breadcrumb(
    state_dir: &Path,
    model_id: &str,
) -> io::Result<Option<ShardLoadBreadcrumb>> {
    let maybe = inspect_any_load_crash_breadcrumb(state_dir)?;
    Ok(maybe.filter(|crumb| crumb.model_id == model_id))
}

/// Inspects `state_dir/shard_load_breadcrumb.json` regardless of `model_id`.
///
/// # Errors
/// Returns [`io::Error`] if reading an existing breadcrumb file fails with an unexpected OS error.
pub fn inspect_any_load_crash_breadcrumb(
    state_dir: &Path,
) -> io::Result<Option<ShardLoadBreadcrumb>> {
    let path = state_dir.join(SHARD_LOAD_BREADCRUMB_FILENAME);
    let bytes = match fs::read(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    match serde_json::from_slice::<ShardLoadBreadcrumb>(&bytes) {
        Ok(parsed) => Ok(Some(parsed)),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "Ignoring corrupt shard_load_breadcrumb.json"
            );
            Ok(None)
        }
    }
}

/// Reads `last_clean_pledge_bytes` recorded by [`LoadCrashGuard::disarm_on_load_complete`] for `model_id`.
///
/// # Errors
/// Returns [`io::Error`] if reading an existing clean-load receipt fails.
pub fn read_last_clean_pledge_bytes(state_dir: &Path, model_id: &str) -> io::Result<Option<u64>> {
    let path = state_dir.join(SHARD_LOAD_CLEAN_FILENAME);
    let bytes = match fs::read(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    match serde_json::from_slice::<CleanLoadReceipt>(&bytes) {
        Ok(receipt) if receipt.model_id == model_id => Ok(Some(receipt.last_clean_pledge_bytes)),
        Ok(_) => Ok(None),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "Ignoring corrupt shard_load_clean.json"
            );
            Ok(None)
        }
    }
}

fn write_json_atomic_fsync<T: Serialize>(dest: &Path, value: &T) -> io::Result<()> {
    let payload = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(SHARD_LOAD_BREADCRUMB_FILENAME);
    let seq = TMP_BREADCRUMB_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dest.with_file_name(format!("{file_name}.tmp.{}.{seq}", std::process::id()));
    let mut file = File::create(&tmp_path)?;
    if let Err(err) = file.write_all(&payload).and_then(|()| file.sync_all()) {
        drop(file);
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::debug!(path = %tmp_path.display(), error = %rm_err, "Failed removing partial temp breadcrumb");
        }
        return Err(err);
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp_path, dest) {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::debug!(path = %tmp_path.display(), error = %rm_err, "Failed removing unrenamed temp breadcrumb");
        }
        return Err(err);
    }
    Ok(())
}

fn current_epoch_secs() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(dur) => dur.as_secs(),
        Err(err) => {
            tracing::trace!(error = %err, "System clock precedes UNIX_EPOCH in load_guard");
            0
        }
    }
}
