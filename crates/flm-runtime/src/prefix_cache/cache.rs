//! Zero-`RssAnon` prefix cache managing host-resident and disk/mmap-backed snapshots (`docs/android`.
//!
//! Lookups are token-verified (`L164.E.4`): a 64-bit [`PrefixHash`] only selects a candidate, and the
//! candidate is returned only when its cached token sequence equals the requested one. Disk-backed
//! caches require a [`BoundPrefixCompatibilityKey`] and an explicit directory; there is no placeholder
//! key and no shared system-temp default. Every mapped `.flmprefix` file is checksum-verified.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

use flm_common::cache::PrefixCompatibilityKey;

use super::{
    AdapterIdentity, ConfigFingerprint, PrefixHash,
    io::{MmapPrefixEntry, StagedPrefixFile},
};
use crate::error::Result;

/// Filename prefix for spilled prefix cache files.
const PREFIX_FILE_PREFIX: &str = "prefix_";
/// Filename extension for spilled prefix cache files.
const PREFIX_FILE_EXTENSION: &str = ".flmprefix";
/// Hex digit width of a 64-bit hash rendered into file names and checkpoint identifiers.
const HASH_HEX_WIDTH: usize = 16;
/// Separator between the model family tag and the configuration fingerprint in a derived checkpoint id.
const MODEL_ID_FINGERPRINT_SEPARATOR: char = ':';
/// Separator joining multiple `architectures` entries into one model family tag.
const MODEL_ARCHITECTURES_SEPARATOR: &str = "+";
/// Checkpoint identifier of the unconfigured placeholder key; never accepted by [`PrefixCache`].
const DEFAULT_COMPAT_CHECKPOINT_ID: &str = "default-checkpoint";
/// Configuration revision of the unconfigured placeholder key.
const DEFAULT_COMPAT_REVISION: &str = "v1";
/// Quantization structure of the unconfigured placeholder key.
const DEFAULT_COMPAT_QUANT: &str = "q4_0";
/// Shader revision hash of the unconfigured placeholder key.
const DEFAULT_COMPAT_SHADER: &str = "default-shader";

/// Construct the unconfigured placeholder [`PrefixCompatibilityKey`].
///
/// It names no checkpoint, so [`BoundPrefixCompatibilityKey::new`] rejects it and no [`PrefixCache`]
/// can be built on it; use [`BoundPrefixCompatibilityKey::for_model`] or an explicit key instead.
#[must_use]
pub fn default_prefix_compatibility_key() -> PrefixCompatibilityKey {
    let mut key = PrefixCompatibilityKey {
        checkpoint_id: DEFAULT_COMPAT_CHECKPOINT_ID.to_owned(),
        config_revision: DEFAULT_COMPAT_REVISION.to_owned(),
        active_lora_map: BTreeMap::new(),
        quant_struct: DEFAULT_COMPAT_QUANT.to_owned(),
        dtype_sizes: BTreeMap::new(),
        shader_revision_hash: DEFAULT_COMPAT_SHADER.to_owned(),
    };
    AdapterIdentity::None.apply_to_compatibility_key(&mut key);
    key
}

/// Typed prefix cache configuration and entry invariant violations (`L164.E.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PrefixCacheError {
    /// The compatibility key does not identify a checkpoint (empty or placeholder `checkpoint_id`).
    #[error(
        "prefix compatibility key is not bound to a checkpoint (empty or placeholder checkpoint_id)"
    )]
    UnboundCompatibilityKey,
    /// A disk-backed operation was requested on a host-only cache.
    #[error(
        "prefix cache has no spill directory configured; disk-backed prefix storage is unavailable"
    )]
    SpillDirectoryUnconfigured,
    /// An entry was inserted without the token sequence required for token-verified lookup.
    #[error("prefix cache entries must cover a non-empty token sequence")]
    EmptyTokenSequence,
}

/// A [`PrefixCompatibilityKey`] verified to identify a concrete checkpoint (`L164.E.4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundPrefixCompatibilityKey(PrefixCompatibilityKey);

impl BoundPrefixCompatibilityKey {
    /// Validate that `key` names a checkpoint.
    ///
    /// # Errors
    /// Returns [`PrefixCacheError::UnboundCompatibilityKey`] when `key.checkpoint_id` is empty or the
    /// placeholder of [`default_prefix_compatibility_key`].
    pub fn new(key: PrefixCompatibilityKey) -> std::result::Result<Self, PrefixCacheError> {
        if key.checkpoint_id.is_empty() || key.checkpoint_id == DEFAULT_COMPAT_CHECKPOINT_ID {
            return Err(PrefixCacheError::UnboundCompatibilityKey);
        }
        Ok(Self(key))
    }

    /// Derive a key from the loaded model configuration and context window.
    ///
    /// The checkpoint identifier is the model family tag (`model_type`, else `architectures`) joined
    /// with the [`ConfigFingerprint`] over dimensions, expert topology, and `max_context`.
    #[must_use]
    pub fn for_model(config: &flm_model::ModelConfig, max_context: usize) -> Self {
        let fingerprint = ConfigFingerprint::from_config_with_adapter(
            config,
            AdapterIdentity::None,
            None,
            max_context,
        )
        .get();
        let family = config
            .model_type
            .clone()
            .unwrap_or_else(|| config.architectures.join(MODEL_ARCHITECTURES_SEPARATOR));
        let checkpoint_id = if family.is_empty() {
            format!("{fingerprint:0HASH_HEX_WIDTH$x}")
        } else {
            format!("{family}{MODEL_ID_FINGERPRINT_SEPARATOR}{fingerprint:0HASH_HEX_WIDTH$x}")
        };
        let config_revision = format!(
            "L{}_KV{}_D{}_V{}_C{}",
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
            config.vocab_size,
            max_context
        );
        let quant_struct = config
            .torch_dtype
            .clone()
            .unwrap_or_else(|| DEFAULT_COMPAT_QUANT.to_owned());
        let mut key = PrefixCompatibilityKey {
            checkpoint_id,
            config_revision,
            active_lora_map: BTreeMap::new(),
            quant_struct,
            dtype_sizes: BTreeMap::new(),
            shader_revision_hash: DEFAULT_COMPAT_SHADER.to_owned(),
        };
        AdapterIdentity::None.apply_to_compatibility_key(&mut key);
        Self(key)
    }

    /// Borrow the validated key.
    #[must_use]
    pub const fn as_key(&self) -> &PrefixCompatibilityKey {
        &self.0
    }

    /// Consume the wrapper and return the validated key.
    #[must_use]
    pub fn into_key(self) -> PrefixCompatibilityKey {
        self.0
    }
}

/// Derive a concrete, deterministic [`PrefixCompatibilityKey`] from a model configuration and context window (`L171.C.1`).
#[must_use]
pub fn compute_model_compat_key(
    config: &flm_model::ModelConfig,
    max_context: usize,
) -> PrefixCompatibilityKey {
    BoundPrefixCompatibilityKey::for_model(config, max_context).into_key()
}

/// Storage backing for a cached prefix snapshot (`docs/android.md` §1.3.4, `L43.5`).
#[derive(Debug, Clone)]
pub enum PrefixEntryStorage {
    /// Host-resident uncompressed `Vec<f32>` buffer (billed 100% to `RssAnon`).
    HostRam {
        /// Raw `f32` tensor data stored on the Rust heap.
        data: Vec<f32>,
    },
    /// Zero-`RssAnon` memory-mapped `.flmprefix` file on disk (`RssFile` only).
    Mmap {
        /// Validated zero-copy memory-mapped entry.
        entry: MmapPrefixEntry,
    },
}

impl PrefixEntryStorage {
    /// Anonymous host heap bytes (`RssAnon`) consumed by this storage backing.
    ///
    /// Returns `0` for `Mmap` entries because file-backed mappings do not allocate `Vec` heap buffers.
    #[must_use]
    pub const fn host_anon_bytes(&self) -> usize {
        match self {
            Self::HostRam { data } => data.capacity().saturating_mul(size_of::<f32>()),
            Self::Mmap { .. } => 0,
        }
    }

    /// Returns `true` if this entry resides in anonymous host RAM.
    #[must_use]
    pub const fn is_host_ram(&self) -> bool {
        matches!(self, Self::HostRam { .. })
    }

    /// Zero-copy view of the `f32` tensor slice regardless of backing tier.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if memory-mapped slice validation fails.
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        match self {
            Self::HostRam { data } => Ok(data.as_slice()),
            Self::Mmap { entry } => entry.as_f32_slice(),
        }
    }

    /// Issues `MADV_DONTNEED` (`Advice::DontNeed`) on file-backed pages, returning bytes reclaimed.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if `madvise` fails.
    pub fn advise_dontneed(&self) -> Result<usize> {
        match self {
            Self::Mmap { entry } => entry.advise_dontneed(),
            Self::HostRam { data } => Ok(data.len().saturating_mul(size_of::<f32>())),
        }
    }
}

/// A single retained prefix cache entry indexed by [`PrefixHash`].
#[derive(Debug, Clone)]
pub struct PrefixCacheEntry {
    /// Rolling 64-bit prefix hash of the cached token sequence and active adapter.
    pub prefix_hash: PrefixHash,
    /// Active adapter identity under which this entry was produced (`docs/design/training_and_quant.md` §4.11).
    pub adapter_identity: AdapterIdentity,
    /// Cached token sequence (non-empty; verified on every lookup).
    pub tokens: Vec<u32>,
    /// Shape of the cached tensor state.
    pub shape: Vec<usize>,
    /// Underlying storage tier (`HostRam` or zero-`RssAnon` `Mmap`).
    pub storage: PrefixEntryStorage,
}

impl PrefixCacheEntry {
    /// Anonymous host heap bytes (`RssAnon`) consumed by this entry's tensor buffer.
    #[must_use]
    pub const fn host_anon_bytes(&self) -> usize {
        self.storage.host_anon_bytes()
    }

    /// Zero-copy `f32` slice of the cached state tensor.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if reading from the underlying storage fails.
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        self.storage.as_f32_slice()
    }
}

/// Explicitly configured disk tier: spill directory plus the checkpoint-bound compatibility key.
#[derive(Debug, Clone)]
struct PrefixDiskTier {
    cache_dir: PathBuf,
    compatibility_key: PrefixCompatibilityKey,
}

impl PrefixDiskTier {
    fn entry_file_path(&self, hash: PrefixHash, adapter: AdapterIdentity) -> PathBuf {
        let effective_hash = hash.extend_adapter(adapter).get();
        self.cache_dir.join(format!(
            "{PREFIX_FILE_PREFIX}{effective_hash:0HASH_HEX_WIDTH$x}{PREFIX_FILE_EXTENSION}"
        ))
    }

    /// Stage, map (verifying the checksum), then atomically publish a `.flmprefix` file.
    ///
    /// The mapping is taken on the staging inode before `rename(2)`, so a concurrent writer that
    /// later replaces the published path can never swap the bytes behind this entry.
    fn write_and_map(
        &self,
        hash: PrefixHash,
        adapter: AdapterIdentity,
        shape: &[usize],
        payload: &[f32],
    ) -> Result<MmapPrefixEntry> {
        let path = self.entry_file_path(hash, adapter);
        let staged = StagedPrefixFile::write(&path, &self.compatibility_key, shape, payload)?;
        let mapped = MmapPrefixEntry::open(staged.staging_path(), &self.compatibility_key)?;
        let published = staged.publish()?;
        Ok(mapped.with_path(published))
    }

    /// Move a `HostRam` entry to a mapped file; returns `Ok(false)` when it is already mapped.
    fn spill_entry(&self, hash: PrefixHash, entry: &mut PrefixCacheEntry) -> Result<bool> {
        let PrefixEntryStorage::HostRam { data } = &entry.storage else {
            return Ok(false);
        };
        let mapped = self.write_and_map(hash, entry.adapter_identity, &entry.shape, data)?;
        entry.storage = PrefixEntryStorage::Mmap { entry: mapped };
        Ok(true)
    }
}

/// Prefix cache managing prompt KV / recurrent state snapshots (`L43.3`, `L43.5`, `L74.I.1`).
///
/// On Android or low-anon mode (`zero_anon_mode == true`), retained entries are backed by
/// 16 KiB-aligned `.flmprefix` safetensors files mapped via [`MmapPrefixEntry`], contributing
/// strictly `0` bytes of anonymous host `Vec<u8>`/`Vec<f32>` heap (`RssAnon`). A cache built with
/// [`PrefixCache::host_only`] has no disk tier: disk-backed operations fail with
/// [`PrefixCacheError::SpillDirectoryUnconfigured`] and memory trims drop host entries.
#[derive(Debug)]
pub struct PrefixCache {
    disk: Option<PrefixDiskTier>,
    active_adapter: AdapterIdentity,
    entries: HashMap<PrefixHash, PrefixCacheEntry>,
    zero_anon_mode: bool,
}

impl PrefixCache {
    /// Create a host-RAM-only `PrefixCache` without any disk tier.
    #[must_use]
    pub fn host_only() -> Self {
        Self {
            disk: None,
            active_adapter: AdapterIdentity::None,
            entries: HashMap::new(),
            zero_anon_mode: false,
        }
    }

    /// Create a new `PrefixCache` storing spilled files in `cache_dir`.
    #[must_use]
    pub fn new(cache_dir: PathBuf, compatibility_key: BoundPrefixCompatibilityKey) -> Self {
        Self::with_disk_tier(cache_dir, compatibility_key, false)
    }

    /// Create a new `PrefixCache` in zero-`RssAnon` mode where all retained entries use disk/mmap backing.
    #[must_use]
    pub fn new_zero_anon(
        cache_dir: PathBuf,
        compatibility_key: BoundPrefixCompatibilityKey,
    ) -> Self {
        Self::with_disk_tier(cache_dir, compatibility_key, true)
    }

    fn with_disk_tier(
        cache_dir: PathBuf,
        compatibility_key: BoundPrefixCompatibilityKey,
        zero_anon_mode: bool,
    ) -> Self {
        let mut compatibility_key = compatibility_key.into_key();
        let active_adapter = AdapterIdentity::from_compatibility_key(&compatibility_key);
        active_adapter.apply_to_compatibility_key(&mut compatibility_key);
        Self {
            disk: Some(PrefixDiskTier {
                cache_dir,
                compatibility_key,
            }),
            active_adapter,
            entries: HashMap::new(),
            zero_anon_mode,
        }
    }

    fn disk_tier(&self) -> std::result::Result<&PrefixDiskTier, PrefixCacheError> {
        self.disk
            .as_ref()
            .ok_or(PrefixCacheError::SpillDirectoryUnconfigured)
    }

    /// Return the active [`AdapterIdentity`] bound to this cache (`docs/design/training_and_quant.md` §4.11).
    #[must_use]
    pub const fn active_adapter(&self) -> AdapterIdentity {
        self.active_adapter
    }

    /// Return the disk tier's [`PrefixCompatibilityKey`] (including the active adapter digest), if configured.
    #[must_use]
    pub fn compatibility_key(&self) -> Option<&PrefixCompatibilityKey> {
        self.disk.as_ref().map(|disk| &disk.compatibility_key)
    }

    /// Update the active [`AdapterIdentity`], synchronizing `compatibility_key` and invalidating
    ///
    /// any retained entries produced under a different adapter (`docs/design/training_and_quant.md` §4.11).
    ///
    /// Returns the number of invalidated entries.
    pub fn set_active_adapter(&mut self, adapter: AdapterIdentity) -> usize {
        self.active_adapter = adapter;
        if let Some(disk) = self.disk.as_mut() {
            adapter.apply_to_compatibility_key(&mut disk.compatibility_key);
        }
        let before = self.entries.len();
        self.entries
            .retain(|_hash, entry| entry.adapter_identity == adapter);
        before.saturating_sub(self.entries.len())
    }

    /// Enable or disable automatic zero-`RssAnon` disk/mmap backing mode.
    ///
    /// # Errors
    /// Returns [`PrefixCacheError::SpillDirectoryUnconfigured`] when enabling on a host-only cache.
    pub const fn set_zero_anon_mode(
        &mut self,
        enabled: bool,
    ) -> std::result::Result<(), PrefixCacheError> {
        if enabled && self.disk.is_none() {
            return Err(PrefixCacheError::SpillDirectoryUnconfigured);
        }
        self.zero_anon_mode = enabled;
        Ok(())
    }

    /// Returns whether zero-`RssAnon` mode is active.
    #[must_use]
    pub const fn is_zero_anon_mode(&self) -> bool {
        self.zero_anon_mode
    }

    /// Directory where `.flmprefix` safetensors files are stored, if a disk tier is configured.
    #[must_use]
    pub fn cache_dir(&self) -> Option<&Path> {
        self.disk.as_ref().map(|disk| disk.cache_dir.as_path())
    }

    /// Number of cached entries currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total anonymous host heap bytes (`RssAnon`) consumed by retained tensor buffers across all entries (`L43.5`).
    ///
    /// Proves that spilled/mmap-backed entries contribute `0` host `Vec<u8>`/`Vec<f32>` anonymous bytes.
    #[must_use]
    pub fn host_anon_bytes_used(&self) -> usize {
        self.entries
            .values()
            .map(PrefixCacheEntry::host_anon_bytes)
            .sum()
    }

    const fn new_entry(
        &self,
        hash: PrefixHash,
        tokens: Vec<u32>,
        shape: Vec<usize>,
        storage: PrefixEntryStorage,
    ) -> PrefixCacheEntry {
        PrefixCacheEntry {
            prefix_hash: hash,
            adapter_identity: self.active_adapter,
            tokens,
            shape,
            storage,
        }
    }

    /// Insert a prefix cache entry in host RAM mode (`HostRam`).
    ///
    /// # Errors
    /// Returns [`PrefixCacheError::EmptyTokenSequence`] if `tokens` is empty.
    pub fn insert_host_ram(
        &mut self,
        hash: PrefixHash,
        tokens: Vec<u32>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> std::result::Result<(), PrefixCacheError> {
        if tokens.is_empty() {
            return Err(PrefixCacheError::EmptyTokenSequence);
        }
        let entry = self.new_entry(hash, tokens, shape, PrefixEntryStorage::HostRam { data });
        self.entries.insert(hash, entry);
        Ok(())
    }

    /// Insert a prefix cache entry directly into zero-`RssAnon` disk/mmap storage.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if `tokens` is empty, no disk tier is configured, or writing,
    /// verifying, or mapping the `.flmprefix` file fails.
    pub fn insert_mmap(
        &mut self,
        hash: PrefixHash,
        tokens: Vec<u32>,
        shape: Vec<usize>,
        payload: &[f32],
    ) -> Result<PathBuf> {
        if tokens.is_empty() {
            return Err(PrefixCacheError::EmptyTokenSequence.into());
        }
        let mapped = self
            .disk_tier()?
            .write_and_map(hash, self.active_adapter, &shape, payload)?;
        let path = mapped.path().to_path_buf();
        let entry = self.new_entry(
            hash,
            tokens,
            shape,
            PrefixEntryStorage::Mmap { entry: mapped },
        );
        self.entries.insert(hash, entry);
        Ok(path)
    }

    /// Insert a prefix cache snapshot respecting `self.zero_anon_mode`.
    ///
    /// When `zero_anon_mode` is enabled, immediately writes to disk and maps via `MmapSource`
    /// so `host_anon_bytes_used` remains `0`.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if `tokens` is empty or disk spill / mmap initialization fails
    /// in zero-anon mode.
    pub fn insert(
        &mut self,
        hash: PrefixHash,
        tokens: Vec<u32>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<()> {
        if self.zero_anon_mode {
            let path = self.insert_mmap(hash, tokens, shape, &data)?;
            tracing::trace!(path = %path.display(), "PrefixCache inserted zero-anon entry");
        } else {
            self.insert_host_ram(hash, tokens, shape, data)?;
        }
        Ok(())
    }

    /// Spill a specific `HostRam` entry to a zero-`RssAnon` `.flmprefix` memory-mapped file.
    ///
    /// Returns `Ok(true)` if an entry was spilled from `HostRam` to `Mmap`.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if no disk tier is configured or file writing or mapping fails.
    pub fn spill_to_mmap(&mut self, hash: PrefixHash) -> Result<bool> {
        let disk = self
            .disk
            .as_ref()
            .ok_or(PrefixCacheError::SpillDirectoryUnconfigured)?;
        match self.entries.get_mut(&hash) {
            Some(entry) => disk.spill_entry(hash, entry),
            None => Ok(false),
        }
    }

    /// Spill all `HostRam` entries to zero-`RssAnon` `.flmprefix` memory-mapped files.
    ///
    /// Returns the number of entries spilled from host RAM to disk/mmap.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if no disk tier is configured or any spill operation fails.
    pub fn spill_all_to_mmap(&mut self) -> Result<usize> {
        let disk = self
            .disk
            .as_ref()
            .ok_or(PrefixCacheError::SpillDirectoryUnconfigured)?;
        let mut spilled = 0usize;
        for (&hash, entry) in &mut self.entries {
            if disk.spill_entry(hash, entry)? {
                spilled = spilled.saturating_add(1);
            }
        }
        Ok(spilled)
    }

    /// Immediately flush host-resident prefix/scratch caches (`L43.3`).
    ///
    /// Converts any `HostRam` entries to disk/mmap (or removes them if no disk tier is configured or
    /// the disk write fails) and issues `MADV_DONTNEED` across all mapped prefix files so both
    /// `RssAnon` and `RssFile` are reclaimed. Returns the number of host RAM entries evicted.
    pub fn evict_host_ram_entries(&mut self) -> usize {
        let mut evicted_count = 0usize;
        let disk = self.disk.as_ref();
        self.entries.retain(|&hash, entry| {
            if !entry.storage.is_host_ram() {
                return true;
            }
            evicted_count = evicted_count.saturating_add(1);
            let Some(disk) = disk else {
                tracing::debug!(
                    prefix_hash = hash.get(),
                    "PrefixCache has no spill directory; dropping host RAM entry during memory trim"
                );
                return false;
            };
            match disk.spill_entry(hash, entry) {
                Ok(spilled) => spilled,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        prefix_hash = hash.get(),
                        "PrefixCache spill failed during memory trim; dropping host RAM entry"
                    );
                    false
                }
            }
        });

        let reclaimed = self.advise_dontneed_all();
        tracing::debug!(
            evicted_count,
            reclaimed,
            "PrefixCache host RAM trim complete"
        );
        evicted_count
    }

    /// Issue `MADV_DONTNEED` (`Advice::DontNeed`) across all open `MmapPrefixEntry` files in this cache.
    ///
    /// Returns total bytes across all mapped files where `madvise` succeeded.
    pub fn advise_dontneed_all(&self) -> usize {
        let mut total_reclaimed = 0usize;
        for entry in self.entries.values() {
            if let PrefixEntryStorage::Mmap { entry: mmap_entry } = &entry.storage {
                match mmap_entry.advise_dontneed() {
                    Ok(bytes) => {
                        total_reclaimed = total_reclaimed.saturating_add(bytes);
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            path = ?mmap_entry.path(),
                            "PrefixCache madvise DontNeed returned warning"
                        );
                    }
                }
            }
        }
        total_reclaimed
    }

    /// Look up the entry stored under `hash`, returning it only if it was produced under the active
    /// adapter and its cached token sequence equals `tokens` exactly (`L164.E.4`).
    ///
    /// A hash hit with different tokens is a 64-bit collision and is rejected (and logged).
    #[must_use]
    pub fn get(&self, hash: PrefixHash, tokens: &[u32]) -> Option<&PrefixCacheEntry> {
        let entry = self.entries.get(&hash)?;
        if entry.adapter_identity != self.active_adapter {
            return None;
        }
        if entry.tokens.as_slice() != tokens {
            tracing::warn!(
                prefix_hash = hash.get(),
                cached_tokens = entry.tokens.len(),
                requested_tokens = tokens.len(),
                "PrefixCache hash hit with mismatching tokens; rejecting colliding entry"
            );
            return None;
        }
        Some(entry)
    }

    /// Retrieve a zero-copy `f32` slice of the token-verified entry under `hash` without allocating heap memory.
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if memory map access fails.
    pub fn get_zero_copy_slice(&self, hash: PrefixHash, tokens: &[u32]) -> Result<Option<&[f32]>> {
        self.get(hash, tokens)
            .map(PrefixCacheEntry::as_f32_slice)
            .transpose()
    }

    /// Insert a prefix cache entry keyed by `(self.active_adapter, tokens)` (`docs/design/training_and_quant.md` §4.11).
    ///
    /// # Errors
    /// Returns [`crate::RuntimeError`] if `tokens` is empty or zero-anon disk/mmap insertion fails.
    pub fn insert_for_tokens(
        &mut self,
        tokens: Vec<u32>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<PrefixHash> {
        let hash = PrefixHash::from_tokens_with_adapter(self.active_adapter, &tokens);
        self.insert(hash, tokens, shape, data)?;
        Ok(hash)
    }

    /// Look up a cached prefix entry for `tokens` under `self.active_adapter` (`docs/design/training_and_quant.md` §4.11).
    #[must_use]
    pub fn get_for_tokens(&self, tokens: &[u32]) -> Option<&PrefixCacheEntry> {
        self.get(
            PrefixHash::from_tokens_with_adapter(self.active_adapter, tokens),
            tokens,
        )
    }

    /// Clear all cached entries and remove their backing files.
    pub fn clear(&mut self) {
        for entry in self.entries.values() {
            if let PrefixEntryStorage::Mmap { entry: mmap_entry } = &entry.storage {
                let path = mmap_entry.path();
                if path.exists() {
                    match std::fs::remove_file(path) {
                        Ok(()) => {}
                        Err(err) => {
                            tracing::debug!(error = %err, path = ?path, "Failed to remove prefix file on clear");
                        }
                    }
                }
            }
        }
        self.entries.clear();
    }
}
