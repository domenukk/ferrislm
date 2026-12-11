//! Two-tier in-memory + atomic checksummed disk cache for compiled shader binaries.

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(not(target_arch = "wasm32"))]
use super::payload_checksum_128;
use super::{Hasher128, encode_scalar_canonical, source_fingerprint_128_for};
use crate::{
    dialect::TargetDialect,
    error::{Error, ErrorKind, Result},
    features::DeviceFeatures,
    param::ScalarValue,
    reflect::ShaderStage,
};

/// Default maximum in-memory entry count in [`CompiledCacheConfig::default`].
pub const DEFAULT_COMPILED_MEMORY_ENTRIES: usize = 256;

/// Default maximum in-memory byte budget in [`CompiledCacheConfig::default`] (`64 MiB`).
pub const DEFAULT_COMPILED_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum on-disk byte budget in [`CompiledCacheConfig::default`] (`256 MiB`).
pub const DEFAULT_COMPILED_DISK_BYTES: u64 = 256 * 1024 * 1024;

/// Standard Khronos SPIR-V magic word (`0x07230203`, little-endian).
const SPIRV_MAGIC_LE: u32 = 0x0723_0203;

/// Magic header identifying serialized [`CompiledShaderCache`] files on disk.
#[cfg(not(target_arch = "wasm32"))]
const DISK_ENVELOPE_MAGIC: [u8; 4] = *b"WTCC";

/// On-disk binary cache envelope format version.
#[cfg(not(target_arch = "wasm32"))]
const DISK_ENVELOPE_VERSION: u32 = 1;

/// Fixed byte length of the on-disk cache envelope header (`4 + 4 + 16 + 8 + 16 = 48` bytes).
#[cfg(not(target_arch = "wasm32"))]
const DISK_HEADER_BYTES: usize = 48;

/// File extension of persisted compiled shader cache entries.
#[cfg(not(target_arch = "wasm32"))]
const DISK_ENTRY_EXT: &str = "wtcc";

/// Monotonic sequence making atomic temporary filenames unique across concurrent threads.
#[cfg(not(target_arch = "wasm32"))]
static DISK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const fn dialect_tag(dialect: TargetDialect) -> u8 {
    match dialect {
        TargetDialect::Vulkan => 0,
        TargetDialect::WebGpu => 1,
        TargetDialect::Wesl => 2,
        TargetDialect::Msl => 3,
        TargetDialect::Glsl => 4,
    }
}

const fn stage_tag(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Compute => 0,
        ShaderStage::Vertex => 1,
        ShaderStage::Fragment => 2,
    }
}

/// Strongly-typed, order-independent cache key uniquely identifying one compiled shader binary
/// (such as a SPIR-V module, `.metallib`, DXIL blob, or driver pipeline archive).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompiledShaderKey {
    source_fp_128: u128,
    dialect: TargetDialect,
    stage: ShaderStage,
    entry_point: String,
    compiler_tag: String,
    device_features: DeviceFeatures,
    overrides: BTreeMap<u32, u64>,
    wesl_features: BTreeMap<String, bool>,
}

impl CompiledShaderKey {
    /// Builds a key from expanded `source`, normalizing comments and whitespace via
    /// [`source_fingerprint_128_for`].
    #[must_use]
    pub fn new(
        source: &str,
        dialect: TargetDialect,
        stage: ShaderStage,
        entry_point: impl AsRef<str>,
        compiler_tag: impl AsRef<str>,
    ) -> Self {
        Self::from_fingerprint(
            source_fingerprint_128_for(source, dialect),
            dialect,
            stage,
            entry_point,
            compiler_tag,
        )
    }

    /// Builds a key from a precomputed [`source_fingerprint_128_for`] digest.
    #[must_use]
    pub fn from_fingerprint(
        source_fp_128: u128,
        dialect: TargetDialect,
        stage: ShaderStage,
        entry_point: impl AsRef<str>,
        compiler_tag: impl AsRef<str>,
    ) -> Self {
        Self {
            source_fp_128,
            dialect,
            stage,
            entry_point: entry_point.as_ref().to_owned(),
            compiler_tag: compiler_tag.as_ref().to_owned(),
            device_features: DeviceFeatures::empty(),
            overrides: BTreeMap::new(),
            wesl_features: BTreeMap::new(),
        }
    }

    /// Folds the target device's enabled [`DeviceFeatures`] into this cache key.
    #[must_use]
    pub const fn with_device_features(mut self, features: DeviceFeatures) -> Self {
        self.device_features = features;
        self
    }

    /// Folds one pipeline specialization constant (`@id(N) override`) into this cache key.
    #[must_use]
    pub fn with_override(mut self, id: u32, value: ScalarValue) -> Self {
        self.overrides.insert(id, encode_scalar_canonical(value));
        self
    }

    /// Folds a slice of `(override_id, value)` specialization constants (e.g. from generated
    /// `Overrides::to_id_values()`) into this cache key.
    #[must_use]
    pub fn with_overrides(mut self, overrides: &[(u32, ScalarValue)]) -> Self {
        for &(id, val) in overrides {
            self.overrides.insert(id, encode_scalar_canonical(val));
        }
        self
    }

    /// Folds one WESL link-time `@if(FEATURE)` flag binding into this cache key.
    #[must_use]
    pub fn with_wesl_feature(mut self, feature: impl AsRef<str>, enabled: bool) -> Self {
        self.wesl_features
            .insert(feature.as_ref().to_owned(), enabled);
        self
    }

    /// Folds a slice of `(feature, enabled)` WESL flags (accepting `&str` or generated
    /// `WeslFeature`) into this cache key.
    #[must_use]
    pub fn with_wesl_features<S: AsRef<str>>(mut self, features: &[(S, bool)]) -> Self {
        for (name, enabled) in features {
            self.wesl_features
                .insert(name.as_ref().to_owned(), *enabled);
        }
        self
    }

    /// Computes the canonical 128-bit digest of all fields in this key.
    #[must_use]
    pub fn digest(&self) -> u128 {
        let mut h = Hasher128::new();
        h.write_str(env!("CARGO_PKG_VERSION"));
        h.write_u128(self.source_fp_128);
        h.write_u8(dialect_tag(self.dialect));
        h.write_u8(stage_tag(self.stage));
        h.write_str(&self.entry_point);
        h.write_str(&self.compiler_tag);
        h.write_u32(self.device_features.bits());
        h.write_u64(self.overrides.len() as u64);
        for (&id, &bits) in &self.overrides {
            h.write_u32(id);
            h.write_u64(bits);
        }
        h.write_u64(self.wesl_features.len() as u64);
        for (name, &enabled) in &self.wesl_features {
            h.write_str(name);
            h.write_u8(u8::from(enabled));
        }
        h.finish()
    }

    /// Renders [`Self::digest`] as a 32-character lowercase hexadecimal identifier.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        format!("{:032x}", self.digest())
    }
}

/// Memory and optional disk persistence configuration for [`CompiledShaderCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledCacheConfig {
    /// Maximum number of compiled blobs kept resident in memory.
    pub max_memory_entries: usize,
    /// Maximum cumulative byte size of blobs kept resident in memory.
    pub max_memory_bytes: usize,
    /// Optional directory for persistent cross-process caching (ignored on `wasm32`).
    pub disk_dir: Option<PathBuf>,
    /// Maximum cumulative byte budget of `.wtcc` files inside `disk_dir`.
    pub max_disk_bytes: u64,
}

impl Default for CompiledCacheConfig {
    fn default() -> Self {
        Self {
            max_memory_entries: DEFAULT_COMPILED_MEMORY_ENTRIES,
            max_memory_bytes: DEFAULT_COMPILED_MEMORY_BYTES,
            disk_dir: None,
            max_disk_bytes: DEFAULT_COMPILED_DISK_BYTES,
        }
    }
}

/// Telemetry counters for [`CompiledShaderCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CompiledCacheStats {
    /// Hits served directly from in-memory `Arc<[u8]>` storage.
    pub memory_hits: u64,
    /// Hits loaded and checksum-verified from persistent disk storage.
    pub disk_hits: u64,
    /// Full cache misses that invoked the caller's compiler closure.
    pub misses: u64,
    /// Corrupt, truncated, or checksum-mismatched disk entries detected and removed.
    pub corrupt_evictions: u64,
    /// Entries evicted from the in-memory tier due to count/byte limits.
    pub memory_evictions: u64,
    /// Files evicted from the disk tier due to `max_disk_bytes`.
    pub disk_evictions: u64,
    /// Currently resident in-memory entry count.
    pub memory_entries: usize,
    /// Total bytes currently held in the in-memory tier.
    pub memory_bytes: usize,
}

struct CompiledInner {
    clock: u64,
    memory_bytes: usize,
    entries: BTreeMap<u128, (Arc<[u8]>, u64)>,
    stats: CompiledCacheStats,
}

/// Thread-safe two-tier (bounded in-memory LRU + optional atomic checksummed disk directory)
/// cache for compiled shader binaries (SPIR-V, `.metallib`, DXIL, or driver pipeline blobs).
pub struct CompiledShaderCache {
    config: CompiledCacheConfig,
    inner: Mutex<CompiledInner>,
}

impl core::fmt::Debug for CompiledShaderCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompiledShaderCache")
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl CompiledShaderCache {
    /// Constructs a [`CompiledShaderCache`] from `config`, creating `config.disk_dir` if set.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Io`] if `config.disk_dir` cannot be created on native hosts.
    pub fn new(mut config: CompiledCacheConfig) -> Result<Self> {
        config.max_memory_entries = config.max_memory_entries.max(1);
        config.max_memory_bytes = config.max_memory_bytes.max(1);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref dir) = config.disk_dir {
            fs::create_dir_all(dir).map_err(|err| {
                Error::new(
                    dir.display().to_string(),
                    0,
                    ErrorKind::Io {
                        message: format!("cannot create shader cache dir {}: {err}", dir.display()),
                    },
                )
            })?;
        }
        Ok(Self {
            config,
            inner: Mutex::new(CompiledInner {
                clock: 0,
                memory_bytes: 0,
                entries: BTreeMap::new(),
                stats: CompiledCacheStats::default(),
            }),
        })
    }

    /// Constructs a bounded in-memory-only [`CompiledShaderCache`] (supports all targets including WASM).
    #[must_use]
    pub fn in_memory(max_memory_entries: usize, max_memory_bytes: usize) -> Self {
        Self {
            config: CompiledCacheConfig {
                max_memory_entries: max_memory_entries.max(1),
                max_memory_bytes: max_memory_bytes.max(1),
                disk_dir: None,
                max_disk_bytes: 0,
            },
            inner: Mutex::new(CompiledInner {
                clock: 0,
                memory_bytes: 0,
                entries: BTreeMap::new(),
                stats: CompiledCacheStats::default(),
            }),
        }
    }

    /// Constructs a two-tier memory + persistent disk [`CompiledShaderCache`] rooted at `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Io`] if `dir` cannot be created.
    pub fn with_disk_dir(dir: impl Into<PathBuf>, max_disk_bytes: u64) -> Result<Self> {
        Self::new(CompiledCacheConfig {
            disk_dir: Some(dir.into()),
            max_disk_bytes,
            ..CompiledCacheConfig::default()
        })
    }

    /// Looks up a compiled artifact by `key`, checking memory first and promoting verified disk hits.
    #[must_use]
    pub fn get(&self, key: &CompiledShaderKey) -> Option<Arc<[u8]>> {
        self.get_by_digest(key.digest())
    }

    fn get_by_digest(&self, digest: u128) -> Option<Arc<[u8]>> {
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some((blob, used)) = guard.entries.get_mut(&digest) {
                *used = tick;
                let out = Arc::clone(blob);
                guard.stats.memory_hits = guard.stats.memory_hits.saturating_add(1);
                drop(guard);
                return Some(out);
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref dir) = self.config.disk_dir {
            match read_disk_entry(dir, digest) {
                DiskRead::Hit(blob) => {
                    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.stats.disk_hits = guard.stats.disk_hits.saturating_add(1);
                    self.insert_memory_locked(&mut guard, digest, Arc::clone(&blob));
                    drop(guard);
                    return Some(blob);
                }
                DiskRead::Corrupt => {
                    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.stats.corrupt_evictions = guard.stats.corrupt_evictions.saturating_add(1);
                }
                DiskRead::Miss => {}
            }
        }

        None
    }

    /// Returns the cached binary for `key`, or runs `compile` on miss and stores the result in
    /// both memory and (when configured) persistent disk storage.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `compile` without caching failures. Disk write failures
    /// are logged via `tracing::warn!` so transient read-only/full disk states never abort rendering.
    pub fn get_or_compile<E, F>(
        &self,
        key: &CompiledShaderKey,
        compile: F,
    ) -> core::result::Result<Arc<[u8]>, E>
    where
        F: FnOnce() -> core::result::Result<Vec<u8>, E>,
    {
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let compiled = compile()?;
        let blob: Arc<[u8]> = Arc::from(compiled);
        let digest = key.digest();
        let disk_evictions = self.persist_disk_best_effort(digest, &blob);

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.stats.misses = guard.stats.misses.saturating_add(1);
        guard.stats.disk_evictions = guard.stats.disk_evictions.saturating_add(disk_evictions);
        self.insert_memory_locked(&mut guard, digest, Arc::clone(&blob));
        drop(guard);
        Ok(blob)
    }

    /// Caches little-endian SPIR-V `u32` words, verifying `SPIRV_MAGIC_WORD` (`0x07230203`) on
    /// both compile and reload and optionally running
    /// [`strip_workgroup_array_strides`](crate::build_support::strip_workgroup_array_strides).
    ///
    /// # Errors
    ///
    /// Propagates `compile` errors, invalid SPIR-V magic words, or layout normalization errors.
    pub fn get_or_compile_spirv<F>(
        &self,
        key: &CompiledShaderKey,
        sanitize_workgroup_layouts: bool,
        compile: F,
    ) -> Result<Vec<u32>>
    where
        F: FnOnce() -> Result<Vec<u32>>,
    {
        let effective_digest = if sanitize_workgroup_layouts {
            key.digest()
        } else {
            let mut h = Hasher128::new();
            h.write_u128(key.digest());
            h.write_str("raw_unsanitized_spirv");
            h.finish()
        };
        if let Some(hit) = self.get_by_digest(effective_digest) {
            if let Some(words) = decode_verified_spirv(&hit) {
                return Ok(words);
            }
            tracing::warn!(
                key = format_args!("{effective_digest:032x}"),
                "cached SPIR-V blob failed header/magic/alignment check; recompiling"
            );
            self.evict_digest(effective_digest);
        }

        let mut words = compile()?;
        if words.len() < SPIRV_MIN_HEADER_WORDS || words.first().copied() != Some(SPIRV_MAGIC_LE) {
            return Err(Error::new(
                key.digest_hex(),
                0,
                ErrorKind::Io {
                    message: format!(
                        "compiled SPIR-V stream invalid (len={} words; requires >= {SPIRV_MIN_HEADER_WORDS} words starting with 0x07230203)",
                        words.len()
                    ),
                },
            ));
        }
        if sanitize_workgroup_layouts {
            let _changes =
                crate::build_support::spirv_sanitize::strip_workgroup_array_strides(&mut words)
                    .map_err(|err| {
                        Error::new(
                            key.digest_hex(),
                            0,
                            ErrorKind::Io {
                                message: format!("SPIR-V layout normalization failed: {err}"),
                            },
                        )
                    })?;
        }

        let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
        for &w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let blob: Arc<[u8]> = Arc::from(bytes);
        let disk_evictions = self.persist_disk_best_effort(effective_digest, &blob);

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.stats.misses = guard.stats.misses.saturating_add(1);
        guard.stats.disk_evictions = guard.stats.disk_evictions.saturating_add(disk_evictions);
        self.insert_memory_locked(&mut guard, effective_digest, blob);
        drop(guard);
        Ok(words)
    }

    /// Snapshot of memory, disk, and eviction telemetry counters.
    #[must_use]
    pub fn stats(&self) -> CompiledCacheStats {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        CompiledCacheStats {
            memory_entries: guard.entries.len(),
            memory_bytes: guard.memory_bytes,
            ..guard.stats
        }
    }

    /// Drops all resident entries from the in-memory tier (leaving on-disk entries intact).
    pub fn clear_memory(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.entries.clear();
        guard.memory_bytes = 0;
    }

    /// Removes all `.wtcc` cache files from `disk_dir` and returns the number of removed files.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Io`] if reading or unlinking files in `disk_dir` fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn purge_disk(&self) -> Result<usize> {
        if let Some(ref dir) = self.config.disk_dir {
            let mut removed = 0_usize;
            let entries = fs::read_dir(dir).map_err(|err| {
                Error::new(
                    dir.display().to_string(),
                    0,
                    ErrorKind::Io {
                        message: format!("cannot read cache dir {}: {err}", dir.display()),
                    },
                )
            })?;
            for entry in entries {
                let entry = entry.map_err(|err| {
                    Error::new(
                        dir.display().to_string(),
                        0,
                        ErrorKind::Io {
                            message: format!("cannot inspect cache entry: {err}"),
                        },
                    )
                })?;
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some(DISK_ENTRY_EXT)
                    && path.is_file()
                {
                    fs::remove_file(&path).map_err(|err| {
                        Error::new(
                            path.display().to_string(),
                            0,
                            ErrorKind::Io {
                                message: format!(
                                    "cannot remove cache file {}: {err}",
                                    path.display()
                                ),
                            },
                        )
                    })?;
                    removed = removed.saturating_add(1);
                }
            }
            return Ok(removed);
        }
        Ok(0)
    }

    /// Removes all `.wtcc` cache files from `disk_dir` (no-op returning `0` on `wasm32`).
    ///
    /// # Errors
    ///
    /// Never returns an error on `wasm32` where no host filesystem cache exists.
    #[cfg(target_arch = "wasm32")]
    pub const fn purge_disk(&self) -> Result<usize> {
        if self.config.max_disk_bytes == 0 {
            return Ok(0);
        }
        Ok(0)
    }

    fn evict_digest(&self, digest: u128) {
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((old, _)) = guard.entries.remove(&digest) {
                guard.memory_bytes = guard.memory_bytes.saturating_sub(old.len());
            }
            guard.stats.corrupt_evictions = guard.stats.corrupt_evictions.saturating_add(1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref dir) = self.config.disk_dir {
            let path = disk_entry_path(dir, digest);
            if path.exists()
                && let Err(err) = fs::remove_file(&path)
            {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed removing corrupt cached shader artifact"
                );
            }
        }
    }

    fn insert_memory_locked(&self, guard: &mut CompiledInner, digest: u128, blob: Arc<[u8]>) {
        if blob.len() > self.config.max_memory_bytes {
            return;
        }
        if let Some((prev, _)) = guard.entries.remove(&digest) {
            guard.memory_bytes = guard.memory_bytes.saturating_sub(prev.len());
        }
        while !guard.entries.is_empty()
            && (guard.entries.len() >= self.config.max_memory_entries
                || guard.memory_bytes.saturating_add(blob.len()) > self.config.max_memory_bytes)
        {
            let Some((&victim, _)) = guard.entries.iter().min_by_key(|&(_, (_, used))| *used)
            else {
                break;
            };
            if let Some((removed, _)) = guard.entries.remove(&victim) {
                guard.memory_bytes = guard.memory_bytes.saturating_sub(removed.len());
                guard.stats.memory_evictions = guard.stats.memory_evictions.saturating_add(1);
            }
        }
        guard.clock = guard.clock.wrapping_add(1);
        let tick = guard.clock;
        guard.memory_bytes = guard.memory_bytes.saturating_add(blob.len());
        guard.entries.insert(digest, (blob, tick));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn persist_disk_best_effort(&self, digest: u128, payload: &[u8]) -> u64 {
        if let Some(ref dir) = self.config.disk_dir {
            match write_disk_entry(dir, digest, payload, self.config.max_disk_bytes) {
                Ok(evicted) => return evicted,
                Err(err) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        error = %err,
                        "failed writing compiled shader artifact to disk cache"
                    );
                }
            }
        }
        0
    }

    #[cfg(target_arch = "wasm32")]
    const fn persist_disk_best_effort(&self, digest: u128, payload: &[u8]) -> u64 {
        if digest == 0 && payload.is_empty() && self.config.max_disk_bytes == 0 {
            return 0;
        }
        0
    }
}

/// Minimum Khronos SPIR-V §2.3 module header length in 32-bit words (`20` bytes).
const SPIRV_MIN_HEADER_WORDS: usize = 5;

fn decode_verified_spirv(bytes: &[u8]) -> Option<Vec<u32>> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if chunks.len() < SPIRV_MIN_HEADER_WORDS || !rem.is_empty() {
        return None;
    }
    let first = u32::from_le_bytes(*chunks.first()?);
    if first != SPIRV_MAGIC_LE {
        return None;
    }
    Some(chunks.iter().map(|&c| u32::from_le_bytes(c)).collect())
}

#[cfg(not(target_arch = "wasm32"))]
enum DiskRead {
    Hit(Arc<[u8]>),
    Miss,
    Corrupt,
}

#[cfg(not(target_arch = "wasm32"))]
fn disk_entry_path(dir: &Path, digest: u128) -> PathBuf {
    dir.join(format!("{digest:032x}.{DISK_ENTRY_EXT}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_disk_entry(dir: &Path, expected_digest: u128) -> DiskRead {
    let path = disk_entry_path(dir, expected_digest);
    let raw = match fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return DiskRead::Miss,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed reading shader cache entry");
            return DiskRead::Miss;
        }
    };
    let Some(payload) = verify_disk_envelope(&raw, expected_digest) else {
        tracing::warn!(
            path = %path.display(),
            "corrupt or mismatched shader cache entry; removing and recompiling"
        );
        if let Err(err) = fs::remove_file(&path) {
            tracing::debug!(path = %path.display(), error = %err, "cleanup of corrupt cache file failed");
        }
        return DiskRead::Corrupt;
    };
    DiskRead::Hit(Arc::from(payload))
}

#[cfg(not(target_arch = "wasm32"))]
fn read_fixed_bytes<const N: usize>(raw: &[u8], offset: usize) -> Option<[u8; N]> {
    let tail = raw.get(offset..)?;
    let (chunk, _rest) = tail.split_first_chunk::<N>()?;
    Some(*chunk)
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_disk_envelope(raw: &[u8], expected_digest: u128) -> Option<&[u8]> {
    if raw.len() < DISK_HEADER_BYTES {
        return None;
    }
    if read_fixed_bytes::<4>(raw, 0)? != DISK_ENVELOPE_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(read_fixed_bytes::<4>(raw, 4)?);
    if version != DISK_ENVELOPE_VERSION {
        return None;
    }
    let stored_digest = u128::from_le_bytes(read_fixed_bytes::<16>(raw, 8)?);
    if stored_digest != expected_digest {
        return None;
    }
    let payload_len_u64 = u64::from_le_bytes(read_fixed_bytes::<8>(raw, 24)?);
    let Ok(payload_len) = usize::try_from(payload_len_u64) else {
        return None;
    };
    let stored_checksum = u128::from_le_bytes(read_fixed_bytes::<16>(raw, 32)?);
    let payload = raw.get(DISK_HEADER_BYTES..)?;
    if payload.len() != payload_len {
        return None;
    }
    if payload_checksum_128(payload) != stored_checksum {
        return None;
    }
    Some(payload)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_disk_entry(
    dir: &Path,
    digest: u128,
    payload: &[u8],
    max_disk_bytes: u64,
) -> std::io::Result<u64> {
    let envelope_len = DISK_HEADER_BYTES.saturating_add(payload.len());
    if (envelope_len as u64) > max_disk_bytes {
        return Ok(0);
    }
    fs::create_dir_all(dir)?;
    let mut buf = Vec::with_capacity(envelope_len);
    buf.extend_from_slice(&DISK_ENVELOPE_MAGIC);
    buf.extend_from_slice(&DISK_ENVELOPE_VERSION.to_le_bytes());
    buf.extend_from_slice(&digest.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&payload_checksum_128(payload).to_le_bytes());
    buf.extend_from_slice(payload);

    let seq = DISK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp_{digest:032x}_{}_{seq}", std::process::id()));
    let final_path = disk_entry_path(dir, digest);
    fs::write(&tmp_path, &buf)?;
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::debug!(path = %tmp_path.display(), error = %rm_err, "cleanup temp cache file failed");
        }
        return Err(err);
    }

    if max_disk_bytes == u64::MAX {
        return Ok(0);
    }
    enforce_disk_budget(dir, final_path.as_path(), max_disk_bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn enforce_disk_budget(dir: &Path, keep: &Path, max_disk_bytes: u64) -> std::io::Result<u64> {
    let mut files: Vec<(std::time::SystemTime, PathBuf, u64)> = Vec::new();
    let mut total: u64 = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some(DISK_ENTRY_EXT) {
            continue;
        }
        let meta = entry.metadata()?;
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        total = total.saturating_add(len);
        files.push((mtime, path, len));
    }
    if total <= max_disk_bytes {
        return Ok(0);
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut evicted: u64 = 0;
    for (_, path, len) in files {
        if total <= max_disk_bytes {
            break;
        }
        if path == keep {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {
                total = total.saturating_sub(len);
                evicted = evicted.saturating_add(1);
            }
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "disk cache eviction unlink failed");
            }
        }
    }
    Ok(evicted)
}
