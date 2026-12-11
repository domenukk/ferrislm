//! Disk-backed Vulkan pipeline cache serialization and corruption recovery (`L83.G.1`).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};

use ash::{
    Device,
    vk::{self, Handle},
};

use crate::{
    cache_fs,
    vulkan::error::{Error, Result},
};

const FILE_PIPELINE_CACHE: &str = "vk_pipeline_cache.bin";

const PIPELINE_CACHE_MAGIC: [u8; 8] = *b"GPU_VKPC";
const PIPELINE_CACHE_VERSION: u32 = 1;
const HEADER_SIZE: usize = 112;

/// Byte length of the Vulkan 1.3 §9.7 `VkPipelineCacheHeaderVersionOne` header emitted by
/// header-only drivers (such as Mesa Lavapipe `lvp_device.c` where `cache_ops = NULL`).
pub const VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES: usize = 32;

/// BLAKE3 of each live `VkPipelineCache`'s data as of its last load or save, keyed by
/// `(cache file, raw cache handle)`. A save whose live data still hashes to this value has
/// nothing new to persist and skips the read-merge-fsync cycle entirely.
static LAST_PERSISTED_LIVE_DATA: Mutex<BTreeMap<(PathBuf, u64), [u8; 32]>> =
    Mutex::new(BTreeMap::new());

/// Serializes read-merge-write cycles so two contexts of one process that share a cache file
/// (same key) never drop each other's pipelines.
static SAVE_LOCK: Mutex<()> = Mutex::new(());

fn live_data_slot_id(path: &Path, cache_slot_id: u64) -> (PathBuf, u64) {
    (path.to_path_buf(), cache_slot_id)
}

fn record_persisted_live_data_id(path: &Path, cache_slot_id: u64, data: &[u8]) {
    LAST_PERSISTED_LIVE_DATA
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(
            live_data_slot_id(path, cache_slot_id),
            *blake3::hash(data).as_bytes(),
        );
}

fn record_persisted_live_data(path: &Path, cache: vk::PipelineCache, data: &[u8]) {
    record_persisted_live_data_id(path, cache.as_raw(), data);
}

fn live_data_already_persisted_id(path: &Path, cache_slot_id: u64, data: &[u8]) -> bool {
    LAST_PERSISTED_LIVE_DATA
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&live_data_slot_id(path, cache_slot_id))
        .is_some_and(|hash| *hash == *blake3::hash(data).as_bytes())
}

/// Forgets the persisted-data record of `cache` (call before destroying the handle, so a
/// recycled handle value never inherits a stale record).
pub fn forget_pipeline_cache(path: &Path, cache: vk::PipelineCache) {
    LAST_PERSISTED_LIVE_DATA
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&live_data_slot_id(path, cache.as_raw()));
}

/// Overrides the persistent GPU cache directory (used by sandboxed Android/iOS apps).
///
/// Delegates to the crate-wide [`crate::set_cache_dir`] helper so Vulkan pipeline caches,
/// SPIR-V disk caches, and native `wgpu` pipeline caches share one configured root.
pub fn set_pipeline_cache_dir(dir: Option<PathBuf>) {
    cache_fs::set_cache_dir_override(dir);
}

/// Returns the active persistent pipeline cache directory override, if set.
#[must_use]
pub fn pipeline_cache_dir_override() -> Option<PathBuf> {
    cache_fs::cache_dir_override()
}

/// Discriminator key uniquely identifying the pipeline cache compatibility domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineCacheKey {
    /// Hardware vendor ID.
    pub vendor_id: u32,
    /// Hardware device ID.
    pub device_id: u32,
    /// Driver version reported by the Vulkan implementation.
    pub driver_version: u32,
    /// Unique pipeline cache UUID assigned by the Vulkan driver.
    pub pipeline_cache_uuid: [u8; 16],
    /// BLAKE3 digest of the bundled WGSL shader sources.
    pub shader_bundle_blake3: [u8; 32],
}

impl PipelineCacheKey {
    /// Constructs a new pipeline cache compatibility key.
    #[must_use]
    pub const fn new(
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
        pipeline_cache_uuid: [u8; 16],
        shader_bundle_blake3: [u8; 32],
    ) -> Self {
        Self {
            vendor_id,
            device_id,
            driver_version,
            pipeline_cache_uuid,
            shader_bundle_blake3,
        }
    }
}

/// Serialized header stored before the raw Vulkan pipeline cache payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PipelineCacheHeader {
    magic: [u8; 8],
    format_version: u32,
    vendor_id: u32,
    device_id: u32,
    driver_version: u32,
    pipeline_cache_uuid: [u8; 16],
    shader_bundle_blake3: [u8; 32],
    payload_len: u64,
    payload_blake3: [u8; 32],
}

fn put_array<'a, const N: usize>(rest: &'a mut [u8], src: &[u8; N]) -> &'a mut [u8] {
    if let Some((chunk, tail)) = rest.split_first_chunk_mut::<N>() {
        *chunk = *src;
        tail
    } else {
        &mut []
    }
}

fn take_array<const N: usize>(rest: &mut &[u8]) -> Option<[u8; N]> {
    let (chunk, tail) = rest.split_first_chunk::<N>()?;
    *rest = tail;
    Some(*chunk)
}

impl PipelineCacheHeader {
    fn to_bytes(self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        let mut cursor = &mut buf[..];
        cursor = put_array(cursor, &self.magic);
        cursor = put_array(cursor, &self.format_version.to_le_bytes());
        cursor = put_array(cursor, &self.vendor_id.to_le_bytes());
        cursor = put_array(cursor, &self.device_id.to_le_bytes());
        cursor = put_array(cursor, &self.driver_version.to_le_bytes());
        cursor = put_array(cursor, &self.pipeline_cache_uuid);
        cursor = put_array(cursor, &self.shader_bundle_blake3);
        cursor = put_array(cursor, &self.payload_len.to_le_bytes());
        let _tail = put_array(cursor, &self.payload_blake3);
        buf
    }

    fn from_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < HEADER_SIZE {
            return None;
        }
        let mut cursor = buf;
        let magic = take_array::<8>(&mut cursor)?;
        let format_version = u32::from_le_bytes(take_array::<4>(&mut cursor)?);
        let vendor_id = u32::from_le_bytes(take_array::<4>(&mut cursor)?);
        let device_id = u32::from_le_bytes(take_array::<4>(&mut cursor)?);
        let driver_version = u32::from_le_bytes(take_array::<4>(&mut cursor)?);
        let pipeline_cache_uuid = take_array::<16>(&mut cursor)?;
        let shader_bundle_blake3 = take_array::<32>(&mut cursor)?;
        let payload_len = u64::from_le_bytes(take_array::<8>(&mut cursor)?);
        let payload_blake3 = take_array::<32>(&mut cursor)?;

        Some(Self {
            magic,
            format_version,
            vendor_id,
            device_id,
            driver_version,
            pipeline_cache_uuid,
            shader_bundle_blake3,
            payload_len,
            payload_blake3,
        })
    }
}

/// Formats the per-device pipeline cache filename inside `base_dir` as
/// `vk_pipeline_cache_<vendor_id:04x>_<device_id:04x>.bin` so multi-GPU hosts never overwrite
/// or invalidate each other's cache files.
#[must_use]
pub fn pipeline_cache_path_in(base_dir: &Path, vendor_id: u32, device_id: u32) -> PathBuf {
    base_dir.join(format!(
        "vk_pipeline_cache_{vendor_id:04x}_{device_id:04x}.bin"
    ))
}

/// Formats a driver-UUID-keyed pipeline cache filename inside `base_dir` as
/// `vk_pipeline_cache_<vendor_id:04x>_<device_id:04x>_<uuid_hex>.bin` (`L188.I`).
///
/// Keying the filename by `pipeline_cache_uuid` in addition to `(vendor_id, device_id)`
/// ensures Android (`Mali`/`Adreno`/`Xclipse`) OTA GPU driver updates write atomically to a
/// fresh cache file under `context.cacheDir` without clobbering or reading mismatched blobs.
#[must_use]
pub fn pipeline_cache_path_for_key(base_dir: &Path, key: &PipelineCacheKey) -> PathBuf {
    let mut uuid_hex = String::with_capacity(32);
    for byte in key.pipeline_cache_uuid {
        use core::fmt::Write as _;
        if let Err(err) = write!(uuid_hex, "{byte:02x}") {
            tracing::trace!(error = %err, "formatting uuid byte into String failed");
        }
    }
    base_dir.join(format!(
        "vk_pipeline_cache_{:04x}_{:04x}_{uuid_hex}.bin",
        key.vendor_id, key.device_id
    ))
}

/// Resolves the pipeline cache file path inside a caller-supplied cache directory (`L184.E`).
#[must_use]
pub fn pipeline_cache_path_in_dir(dir: &Path) -> PathBuf {
    dir.join(FILE_PIPELINE_CACHE)
}

/// Resolves the default persistent pipeline cache path:
/// `<cache_dir>/vk_pipeline_cache_<vendor_id:04x>_<device_id:04x>.bin`.
///
/// The directory precedence is:
/// 1. Process override installed via [`set_pipeline_cache_dir`] / [`crate::set_cache_dir`].
/// 2. `GPU_COMPUTE_CACHE_DIR` (used directly, ignoring empty values).
/// 3. Deprecated legacy `FLM_PIPELINE_CACHE_DIR` fallback (with a one-time warning).
/// 4. `<XDG_CACHE_HOME>/gpu-compute`.
/// 5. `<HOME>/.cache/gpu-compute`.
/// 6. `<temp_dir>/.cache/gpu-compute`.
#[must_use]
pub fn default_pipeline_cache_path(vendor_id: u32, device_id: u32) -> PathBuf {
    pipeline_cache_path_in(&cache_fs::resolve_cache_dir(), vendor_id, device_id)
}

/// Serializes the cache blob along with its compatibility key and BLAKE3 integrity hash.
#[must_use]
pub fn serialize_cache_blob(key: &PipelineCacheKey, payload: &[u8]) -> Vec<u8> {
    let payload_len = payload.len() as u64;
    let payload_blake3 = *blake3::hash(payload).as_bytes();
    let header = PipelineCacheHeader {
        magic: PIPELINE_CACHE_MAGIC,
        format_version: PIPELINE_CACHE_VERSION,
        vendor_id: key.vendor_id,
        device_id: key.device_id,
        driver_version: key.driver_version,
        pipeline_cache_uuid: key.pipeline_cache_uuid,
        shader_bundle_blake3: key.shader_bundle_blake3,
        payload_len,
        payload_blake3,
    };

    let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(payload);
    out
}

/// Validates header, key compatibility, and BLAKE3 checksum, returning payload if valid.
#[must_use]
pub fn validate_and_extract(bytes: &[u8], expected_key: &PipelineCacheKey) -> Option<Vec<u8>> {
    let header = PipelineCacheHeader::from_bytes(bytes)?;
    if header.magic != PIPELINE_CACHE_MAGIC || header.format_version != PIPELINE_CACHE_VERSION {
        tracing::warn!("Pipeline cache header magic or version mismatch");
        return None;
    }
    if header.vendor_id != expected_key.vendor_id
        || header.device_id != expected_key.device_id
        || header.driver_version != expected_key.driver_version
        || header.pipeline_cache_uuid != expected_key.pipeline_cache_uuid
    {
        tracing::warn!(
            "Pipeline cache hardware/driver key or pipeline_cache_uuid mismatch; invalidating cache"
        );
        return None;
    }
    if header.shader_bundle_blake3 != expected_key.shader_bundle_blake3 {
        tracing::debug!("Pipeline cache shader bundle hash mismatch; recompiling");
        return None;
    }
    let Ok(expected_payload_len) = usize::try_from(header.payload_len) else {
        return None;
    };
    let payload = bytes.get(HEADER_SIZE..)?;
    if payload.len() != expected_payload_len {
        tracing::warn!("Pipeline cache payload length mismatch: corrupted file");
        return None;
    }
    let actual_blake3 = *blake3::hash(payload).as_bytes();
    if actual_blake3 != header.payload_blake3 {
        tracing::warn!("Pipeline cache payload checksum mismatch: corrupted file");
        return None;
    }

    Some(payload.to_vec())
}

/// Largest stale (shader-bundle-mismatched) payload still reused as a seed. Driver caches are
/// append-only, so a cache seeded across many app updates would otherwise grow without bound.
pub const MAX_STALE_PIPELINE_CACHE_REUSE_BYTES: usize = 16 * 1024 * 1024;

/// How a persisted pipeline cache relates to the running shader bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheFreshness {
    /// Written for exactly this shader bundle.
    Exact,
    /// Written for an older shader bundle on the same device and driver. Drivers look pipelines
    /// up by a hash of their SPIR-V and state, so entries of unchanged kernels still hit.
    StaleShaderBundle,
}

/// Extracts a payload usable as a cache seed, including ones from an older shader bundle.
///
/// Like [`validate_and_extract`], but also accepts payloads written for a different shader
/// bundle (same vendor, device, driver and cache UUID) up to
/// [`MAX_STALE_PIPELINE_CACHE_REUSE_BYTES`], so an app update only recompiles the kernels that
/// actually changed instead of every pipeline.
#[must_use]
pub fn extract_reusable_payload(
    bytes: &[u8],
    expected_key: &PipelineCacheKey,
) -> Option<(Vec<u8>, PipelineCacheFreshness)> {
    if let Some(payload) = validate_and_extract(bytes, expected_key) {
        return Some((payload, PipelineCacheFreshness::Exact));
    }
    let header = PipelineCacheHeader::from_bytes(bytes)?;
    if header.shader_bundle_blake3 == expected_key.shader_bundle_blake3 {
        // Same bundle but rejected above: corrupt or hardware/driver mismatch.
        return None;
    }
    let stale_key = PipelineCacheKey {
        shader_bundle_blake3: header.shader_bundle_blake3,
        ..*expected_key
    };
    let payload = validate_and_extract(bytes, &stale_key)?;
    if payload.len() > MAX_STALE_PIPELINE_CACHE_REUSE_BYTES {
        tracing::debug!(
            bytes = payload.len(),
            "stale pipeline cache exceeds the reuse cap; starting fresh"
        );
        return None;
    }
    Some((payload, PipelineCacheFreshness::StaleShaderBundle))
}

/// Loads a serialized `VkPipelineCache` payload from `path` if valid against `expected_key` (`L110.G.1`).
///
/// Logs a `tracing::warn!` diagnostic and rebuilds a clean cache file on UUID mismatch or corruption.
/// Returns `(payload, is_warm)`.
///
/// # Errors
/// Returns [`std::io::Error`] if writing the rebuilt clean cache file fails.
pub fn load_or_create_pipeline_cache(
    path: &Path,
    expected_key: &PipelineCacheKey,
    clean_seed_payload: &[u8],
) -> std::io::Result<(Vec<u8>, bool)> {
    match fs::read(path) {
        Ok(bytes) => {
            if let Some(payload) = validate_and_extract(&bytes, expected_key) {
                return Ok((payload, true));
            }
            tracing::warn!(
                path = %path.display(),
                "Corrupted or UUID-mismatched pipeline cache encountered; rebuilding clean cache"
            );
            if let Err(err) = fs::remove_file(path) {
                tracing::warn!(error = %err, "Failed to remove corrupted pipeline cache file");
            }
        }
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "Failed to read pipeline cache file; rebuilding clean cache"
            );
        }
        Err(not_found_err) => {
            tracing::debug!(
                path = %path.display(),
                error = %not_found_err,
                "Pipeline cache file not found; initializing new cache"
            );
        }
    }

    atomic_write_cache(path, expected_key, clean_seed_payload)?;
    Ok((clean_seed_payload.to_vec(), false))
}

/// Atomically writes the pipeline cache blob to disk using a temporary file and atomic rename.
///
/// # Errors
/// Returns [`std::io::Error`] if creating directories, writing temporary file, or renaming fails.
pub fn atomic_write_cache(
    path: &Path,
    key: &PipelineCacheKey,
    payload: &[u8],
) -> std::io::Result<()> {
    if path.parent().is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "pipeline cache path has no parent directory",
        ));
    }
    let blob = serialize_cache_blob(key, payload);
    cache_fs::atomic_write_file(path, &blob, true)
}

/// Initial state of the pipeline cache after load attempt.
#[derive(Debug)]
pub struct PipelineCacheInit {
    /// Native Vulkan pipeline cache handle.
    pub cache: vk::PipelineCache,
    /// Resolved path to cache file on disk, if caching is enabled.
    pub path: Option<PathBuf>,
    /// Whether the cache was warm: restored from disk for exactly this shader bundle.
    pub is_warm: bool,
    /// What the cache was seeded with from disk (`None` when it started empty). A
    /// [`PipelineCacheFreshness::StaleShaderBundle`] seed reuses unchanged kernels after an
    /// update while [`Self::is_warm`] stays `false`.
    pub seeded_from: Option<PipelineCacheFreshness>,
}

/// Initializes or reloads a `VkPipelineCache` from disk with corruption recovery.
///
/// # Errors
/// Returns [`Error`] if Vulkan pipeline cache creation fails.
pub fn init_pipeline_cache(
    device: &Device,
    key: &PipelineCacheKey,
    enabled: bool,
    custom_path: Option<PathBuf>,
) -> Result<PipelineCacheInit> {
    let resolved_path = if enabled {
        Some(
            custom_path
                .unwrap_or_else(|| default_pipeline_cache_path(key.vendor_id, key.device_id)),
        )
    } else {
        None
    };

    let mut is_warm = false;
    let mut seeded_from = None;
    let initial_data = if let Some(ref path) = resolved_path {
        match fs::read(path) {
            Ok(bytes) => {
                if let Some((payload, loaded_freshness)) = extract_reusable_payload(&bytes, key) {
                    tracing::debug!(
                        path = %path.display(),
                        bytes = payload.len(),
                        freshness = ?loaded_freshness,
                        "Successfully loaded warm VkPipelineCache blob"
                    );
                    is_warm = loaded_freshness == PipelineCacheFreshness::Exact;
                    seeded_from = Some(loaded_freshness);
                    payload
                } else {
                    tracing::debug!(
                        path = %path.display(),
                        "Outdated or invalidated pipeline cache encountered; removing and rebuilding"
                    );
                    if let Err(err) = fs::remove_file(path) {
                        tracing::warn!(error = %err, "Failed to remove outdated pipeline cache file");
                    }
                    Vec::new()
                }
            }
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(
                        path = %path.display(),
                        error = %e,
                        "Failed to read pipeline cache file"
                    );
                }
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let cache_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_data);
    // SAFETY: `device` is a valid logical device and `cache_info` references valid `initial_data`.
    let create_res = unsafe { device.create_pipeline_cache(&cache_info, None) };
    let pipeline_cache = match create_res {
        Ok(cache) => cache,
        Err(e) if !initial_data.is_empty() => {
            tracing::warn!(
                "Driver rejected initial pipeline cache data; recovering with empty cache: {e}"
            );
            if let Some(ref path) = resolved_path
                && let Err(err) = fs::remove_file(path)
            {
                tracing::warn!(error = %err, "Failed to remove rejected pipeline cache file");
            }
            is_warm = false;
            seeded_from = None;
            let empty_info = vk::PipelineCacheCreateInfo::default();
            // SAFETY: `device` is a valid logical device and `empty_info` has no initial data pointer.
            unsafe { device.create_pipeline_cache(&empty_info, None)? }
        }
        Err(e) => return Err(e.into()),
    };

    // A stale seed is re-saved under the current bundle hash on the first sync.
    if is_warm && let Some(ref path) = resolved_path {
        // The freshly loaded cache holds exactly the on-disk pipelines: nothing to save until
        // this context compiles something new.
        // SAFETY: `device` and `pipeline_cache` are live handles created just above.
        match unsafe { device.get_pipeline_cache_data(pipeline_cache) } {
            Ok(data) => record_persisted_live_data(path, pipeline_cache, &data),
            Err(err) => tracing::debug!(error = %err, "could not snapshot loaded pipeline cache"),
        }
    }

    Ok(PipelineCacheInit {
        cache: pipeline_cache,
        path: resolved_path,
        is_warm,
        seeded_from,
    })
}

/// Persists the pipeline cache to disk using atomic rename writes.
///
/// * Skips all I/O when the live cache holds nothing beyond what this handle last loaded or
///   saved, so frequent calls (after every lazily compiled kernel) cost one in-memory hash.
/// * Merges in whatever is currently on disk for the same key (another context of this process
///   or another process may have saved since), so concurrent writers never drop each other's
///   pipelines.
///
/// # Errors
/// Returns [`Error`] if retrieving cache data from the device or writing to disk fails.
pub fn save_pipeline_cache(
    device: &Device,
    cache: vk::PipelineCache,
    path: &Path,
    key: &PipelineCacheKey,
) -> Result<()> {
    // SAFETY: `device` and `cache` are live Vulkan handles owned by the caller.
    let live = unsafe { device.get_pipeline_cache_data(cache) }?;
    save_pipeline_cache_with_merger(cache.as_raw(), &live, path, key, |disk| {
        merge_with_disk_payload(device, cache, disk)
    })
}

/// Persists `live` pipeline cache bytes for `cache_slot_id` with hash deduplication and serialized
/// read-merge-write recovery via `merge_fn`.
///
/// # Errors
/// Returns [`Error`] if atomically persisting the merged blob to `path` fails.
pub fn save_pipeline_cache_with_merger<F>(
    cache_slot_id: u64,
    live: &[u8],
    path: &Path,
    key: &PipelineCacheKey,
    merge_fn: F,
) -> Result<()>
where
    F: FnOnce(&[u8]) -> Result<Vec<u8>>,
{
    if live.is_empty() || live_data_already_persisted_id(path, cache_slot_id, live) {
        return Ok(());
    }
    let _serialized = SAVE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let on_disk = match fs::read(path) {
        Ok(bytes) => validate_and_extract(&bytes, key),
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::debug!(
                    path = %path.display(),
                    error = %err,
                    "could not read existing pipeline cache before merge"
                );
            }
            None
        }
    };
    let merged = match on_disk {
        Some(disk) if disk.as_slice() != live => merge_fn(&disk).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "pipeline cache merge failed; saving live data only");
            live.to_vec()
        }),
        _ => live.to_vec(),
    };
    atomic_write_cache(path, key, &merged).map_err(|e| {
        Error::Reflection(format!(
            "Failed to atomically persist pipeline cache to {}: {e}",
            path.display()
        ))
    })?;
    record_persisted_live_data_id(path, cache_slot_id, live);
    tracing::debug!(
        path = %path.display(),
        live_bytes = live.len(),
        persisted_bytes = merged.len(),
        "persisted Vulkan pipeline cache"
    );
    Ok(())
}

/// Returns the data of a scratch cache holding the union of `live` and `disk_payload`.
///
/// Merges into a scratch destination: `vkMergePipelineCaches` requires external synchronization
/// only of `dstCache`, so the live cache stays usable by concurrent pipeline creation.
fn merge_with_disk_payload(
    device: &Device,
    live: vk::PipelineCache,
    disk_payload: &[u8],
) -> Result<Vec<u8>> {
    let disk_info = vk::PipelineCacheCreateInfo::default().initial_data(disk_payload);
    // SAFETY: `device` is a valid logical device and `disk_info` references live bytes.
    let disk_cache = unsafe { device.create_pipeline_cache(&disk_info, None) }?;
    // SAFETY: `device` is a valid logical device; an empty create info has no data pointer.
    let scratch = match unsafe {
        device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
    } {
        Ok(cache) => cache,
        Err(err) => {
            // SAFETY: `disk_cache` was created above and is not used elsewhere.
            unsafe { device.destroy_pipeline_cache(disk_cache, None) };
            return Err(err.into());
        }
    };
    // SAFETY: `scratch` is exclusively owned here; source caches need no external sync.
    let merged = unsafe { device.merge_pipeline_caches(scratch, &[live, disk_cache]) }
        // SAFETY: `scratch` is a live cache owned by this function.
        .and_then(|()| unsafe { device.get_pipeline_cache_data(scratch) });
    // SAFETY: `scratch` was created above and is not referenced after this point.
    unsafe { device.destroy_pipeline_cache(scratch, None) };
    // SAFETY: `disk_cache` was created above and is not referenced after this point.
    unsafe { device.destroy_pipeline_cache(disk_cache, None) };
    Ok(merged?)
}
