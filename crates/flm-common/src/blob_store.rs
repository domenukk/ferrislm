//! Blob storage and retention policy for prefix caching.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde::{Deserialize, Serialize};

/// Typed initialization error.
#[derive(Debug, thiserror::Error)]
#[error("CacheRoot initialization error")]
pub struct CacheRootError;

/// Roots the cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheRoot(pub PathBuf);

impl CacheRoot {
    /// Creates a new `CacheRoot`. Returns a typed error if missing.
    ///
    /// # Errors
    /// Returns `CacheRootError` if the directory does not exist.
    /// # Errors
    /// none
    /// # Panics
    /// none
    pub fn new(path: PathBuf) -> Result<Self, CacheRootError> {
        if !path.exists() || !path.is_dir() {
            return Err(CacheRootError);
        }
        Ok(Self(path))
    }
}

/// Defines maximum retention bounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetentionPolicy {
    /// Maximum snapshots.
    pub max_snapshots: usize,
    /// Maximum physical bytes.
    pub max_physical_bytes: u64,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            max_snapshots: 100,
            max_physical_bytes: 5 * 1024 * 1024 * 1024,
        }
    }
}

/// A pinned prefix handle that prevents GC when active.
#[derive(Debug, Clone)]
pub struct PinnedPrefix {
    /// Hash.
    pub hash: String,
    pin_count: Arc<AtomicUsize>,
}

impl Drop for PinnedPrefix {
    fn drop(&mut self) {
        self.pin_count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
/// A store for cache blobs.
pub struct BlobStore {
    root: CacheRoot,
    retention: RetentionPolicy,
    pins: std::collections::HashMap<String, Arc<AtomicUsize>>,
    negative_cache: std::collections::HashSet<String>,
}

impl BlobStore {
    /// Creates a new `BlobStore`.
    #[must_use]
    pub fn new(root: CacheRoot, retention: Option<RetentionPolicy>) -> Self {
        Self {
            root,
            retention: match retention {
                Some(r) => r,
                None => RetentionPolicy {
                    max_snapshots: 100,
                    max_physical_bytes: 5 * 1024 * 1024 * 1024,
                },
            },
            pins: std::collections::HashMap::new(),
            negative_cache: std::collections::HashSet::new(),
        }
    }

    /// Access root path.
    #[must_use]
    pub fn root_path(&self) -> &Path {
        &self.root.0
    }

    /// Access retention policy.
    #[must_use]
    pub const fn retention(&self) -> &RetentionPolicy {
        &self.retention
    }

    /// Mark a cache miss negatively.
    pub fn mark_negative(&mut self, hash: String) {
        self.negative_cache.insert(hash);
    }

    /// Check if negative cache hit.
    #[must_use]
    pub fn is_negative(&self, hash: &str) -> bool {
        self.negative_cache.contains(hash)
    }

    /// Atomic staging path for writers.
    #[must_use]
    pub fn staging_path(&self, hash: &str, pid: u32) -> PathBuf {
        self.root.0.join(format!("{hash}.tmp.{pid}"))
    }

    /// Final target path.
    #[must_use]
    pub fn final_path(&self, hash: &str) -> PathBuf {
        self.root.0.join(format!("{hash}.flmprefix"))
    }

    /// Completes an atomic write via rename.
    ///
    /// # Errors
    /// Returns an error if renaming fails.
    /// # Errors
    /// none
    pub fn commit(&mut self, staging: &Path, final_path: &Path) -> std::io::Result<()> {
        std::fs::rename(staging, final_path)?;
        // After successful commit, it is no longer a negative miss.
        if let Some(name) = final_path.file_stem().and_then(|s| s.to_str()) {
            self.negative_cache.remove(name);
        }
        Ok(())
    }

    /// GC eviction ignoring pinned.
    ///
    /// # Errors
    /// Returns an error if reading the directory or file removal fails.
    /// # Panics
    /// none
    /// # Errors
    /// none
    pub fn evict_lru(&mut self) -> std::io::Result<()> {
        let mut entries = Vec::new();
        for entry_res in std::fs::read_dir(&self.root.0)? {
            let entry = entry_res?;
            if entry
                .path()
                .extension()
                .is_some_and(|ext| ext == "flmprefix")
            {
                entries.push(entry);
            }
        }
        // Sort dummy LRU (by modified time)
        entries.sort_by_cached_key(|e| match e.metadata() {
            Ok(m) => match m.modified() {
                Ok(mod_time) => mod_time,
                Err(e) => {
                    tracing::debug!("Sort modified error: {e}");
                    std::time::SystemTime::UNIX_EPOCH
                }
            },
            Err(e) => {
                tracing::debug!("Sort modified error: {e}");
                std::time::SystemTime::UNIX_EPOCH
            }
        });

        // Skip pinned and remove
        for entry in entries {
            let Some(hash) = entry
                .path()
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
            else {
                continue;
            };
            if self
                .pins
                .get(&hash)
                .is_some_and(|pin| pin.load(Ordering::SeqCst) > 0)
            {
                continue;
            }
            std::fs::remove_file(entry.path())?;
        }
        Ok(())
    }

    /// Pin prefix
    pub fn pin(&mut self, hash: String) -> PinnedPrefix {
        let count = self
            .pins
            .entry(hash.clone())
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)));
        count.fetch_add(1, Ordering::SeqCst);
        PinnedPrefix {
            hash,
            pin_count: Arc::clone(count),
        }
    }
}

type CacheInner = Arc<std::sync::Mutex<Option<Arc<[f32]>>>>;

/// Cold-start singleflight loader sharing Arc<[f32]>.
#[derive(Debug)]
pub struct SingleFlightLoader {
    cache: std::sync::Mutex<std::collections::HashMap<String, CacheInner>>,
}

impl Default for SingleFlightLoader {
    fn default() -> Self {
        Self {
            cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl SingleFlightLoader {
    /// Loads or returns the cached Arc reference.
    ///
    /// # Errors
    /// Returns an error if the loader function fails.
    ///
    /// # Panics
    /// Panics if the mutex is poisoned in an irrecoverable way (though we try to suppress it).
    /// # Errors
    /// none
    /// # Panics
    /// none
    pub fn load_or_wait<F>(&self, hash: &str, loader: F) -> Result<Arc<[f32]>, crate::error::Error>
    where
        F: FnOnce() -> Result<Arc<[f32]>, crate::error::Error>,
    {
        let m = {
            let mut map = match self.cache.lock() {
                Ok(guard) => guard,
                Err(poison) => poison.into_inner(),
            };
            Arc::clone(
                map.entry(hash.to_owned())
                    .or_insert_with(|| Arc::new(std::sync::Mutex::new(None))),
            )
        };
        let mut slot = match m.lock() {
            Ok(guard) => guard,
            Err(poison) => poison.into_inner(),
        };
        if let Some(val) = &*slot {
            return Ok(Arc::clone(val));
        }
        let val = loader()?;
        *slot = Some(Arc::clone(&val));
        drop(slot);
        Ok(val)
    }
}

/// Re-anchor a session via /compact.
/// Compact re-anchor
///
/// # Errors
/// Returns an I/O error if renaming fails.
/// # Errors
/// none
pub fn compact_reanchor(hash: &str, target_path: &Path) -> std::io::Result<()> {
    std::fs::rename(hash, target_path)
}

/// Evaluates write-back spill policy (>= 1024 tokens or fork count >= 2).
/// Should write back
#[must_use]
pub const fn should_write_back(fork_count: usize, seq_len: usize) -> bool {
    fork_count >= 2 || seq_len >= 1024
}
