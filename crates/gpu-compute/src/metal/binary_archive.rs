//! BLAKE3-verified disk envelope caching for Apple `.metallib` / `MTLBinaryArchive` payloads (`L188.I`).
//!
//! Stores compiled Metal pipeline archives at:
//! `<cache_dir>/mtl_binary_archive_<vendor:04x>_<device:04x>_<os_hash:016x>.metallib`
//! with automatic invalidation on macOS/iOS OS upgrades, GPU hardware changes, shader bundle
//! updates, or on-disk corruption so cold startup drops to `~1 ms` even where
//! `wgpu::Features::PIPELINE_CACHE` is unsupported on Metal.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use crate::{cache_fs, error::DeviceError};

/// Standard Apple Metal binary library magic header (`MTLB`).
pub const METALLIB_MAGIC: [u8; 4] = *b"MTLB";

/// Magic bytes identifying a `gpu-compute` BLAKE3-verified Metal binary archive envelope.
pub const METAL_ARCHIVE_ENVELOPE_MAGIC: [u8; 8] = *b"GPU_MTBA";

/// Envelope binary format version.
pub const METAL_ARCHIVE_ENVELOPE_VERSION: u32 = 1;

/// Fixed byte length of the serialized binary-archive envelope header prefix.
///
/// Layout (little-endian):
/// `magic(8) + version(4) + vendor(4) + device(4) + os_version_hash(8) + shader_bundle_blake3(32) + payload_len(8) + payload_blake3(32) = 100`.
pub const METAL_ARCHIVE_ENVELOPE_HEADER_SIZE: usize = 8 + 4 + 4 + 4 + 8 + 32 + 8 + 32;

/// Validates that `bytes` starts with the standard Apple Metal library magic (`b"MTLB"`).
#[must_use]
pub fn validate_metallib_magic(bytes: &[u8]) -> bool {
    bytes.get(..METALLIB_MAGIC.len()) == Some(METALLIB_MAGIC.as_slice())
}

/// Computes a stable 64-bit OS build fingerprint from an OS version string.
///
/// Given a host version string (e.g. `"Version 15.4 (Build 24E248)"`), this digest automatically
/// invalidates cached `MTLBinaryArchive` payloads across macOS and iOS OS upgrades.
#[must_use]
pub fn os_version_hash_from_str(os_version: &str) -> u64 {
    let digest = blake3::hash(os_version.as_bytes());
    let bytes = digest.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Returns the current host OS version hash for `MTLBinaryArchive` cache invalidation.
///
/// On macOS/iOS, hashes `NSProcessInfo.processInfo.operatingSystemVersionString`; on non-Apple
/// platforms hashes `(OS, ARCH)` deterministically so envelope logic remains testable cross-OS.
#[must_use]
pub fn current_os_version_hash() -> u64 {
    #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
    {
        if let Some(version_str) = super::apple::query_apple_os_version_string() {
            return os_version_hash_from_str(&version_str);
        }
    }
    let fallback = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    os_version_hash_from_str(&fallback)
}

/// Compatibility discriminator for a persisted `MTLBinaryArchive` / `.metallib` disk cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MetalBinaryArchiveKey {
    /// PCI / Apple vendor ID (e.g. `0x106B` for Apple).
    pub vendor_id: u32,
    /// Hardware GPU device / family ID.
    pub device_id: u32,
    /// 64-bit hash of the host macOS/iOS OS version string (invalidates cache on OS upgrades).
    pub os_version_hash: u64,
    /// BLAKE3 digest of the shader bundle / MSL templates stored in the archive.
    pub shader_bundle_blake3: [u8; 32],
}

impl MetalBinaryArchiveKey {
    /// Constructs a new [`MetalBinaryArchiveKey`].
    #[must_use]
    pub const fn new(
        vendor_id: u32,
        device_id: u32,
        os_version_hash: u64,
        shader_bundle_blake3: [u8; 32],
    ) -> Self {
        Self {
            vendor_id,
            device_id,
            os_version_hash,
            shader_bundle_blake3,
        }
    }
}

/// Formats the canonical on-disk archive filename inside `base_dir`:
/// `<base_dir>/mtl_binary_archive_<vendor:04x>_<device:04x>_<os_hash:016x>.metallib`.
#[must_use]
pub fn archive_path_in(base_dir: &Path, key: &MetalBinaryArchiveKey) -> PathBuf {
    base_dir.join(format!(
        "mtl_binary_archive_{:04x}_{:04x}_{:016x}.metallib",
        key.vendor_id, key.device_id, key.os_version_hash
    ))
}

/// Resolves the default persistent `MTLBinaryArchive` disk path under the crate cache root.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn default_archive_path(key: &MetalBinaryArchiveKey) -> PathBuf {
    archive_path_in(&cache_fs::resolve_cache_dir(), key)
}

/// Serializes `payload` inside a BLAKE3-verified [`METAL_ARCHIVE_ENVELOPE_MAGIC`] envelope.
#[must_use]
pub fn encode_archive_envelope(key: &MetalBinaryArchiveKey, payload: &[u8]) -> Vec<u8> {
    let payload_len = payload.len() as u64;
    let payload_blake3 = *blake3::hash(payload).as_bytes();
    let mut out =
        Vec::with_capacity(METAL_ARCHIVE_ENVELOPE_HEADER_SIZE.saturating_add(payload.len()));
    out.extend_from_slice(&METAL_ARCHIVE_ENVELOPE_MAGIC);
    out.extend_from_slice(&METAL_ARCHIVE_ENVELOPE_VERSION.to_le_bytes());
    out.extend_from_slice(&key.vendor_id.to_le_bytes());
    out.extend_from_slice(&key.device_id.to_le_bytes());
    out.extend_from_slice(&key.os_version_hash.to_le_bytes());
    out.extend_from_slice(&key.shader_bundle_blake3);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload_blake3);
    out.extend_from_slice(payload);
    out
}

/// Validates an encoded archive envelope against `expected_key` and its BLAKE3 payload checksum.
///
/// Returns `None` on magic/version mismatch, hardware/OS-upgrade mismatch, shader-bundle
/// mismatch, truncated payload, or bit-level corruption.
#[must_use]
pub fn decode_archive_envelope<'a>(
    blob: &'a [u8],
    expected_key: &MetalBinaryArchiveKey,
) -> Option<&'a [u8]> {
    if blob.len() < METAL_ARCHIVE_ENVELOPE_HEADER_SIZE {
        return None;
    }
    let (magic, rest) = blob.split_first_chunk::<8>()?;
    if *magic != METAL_ARCHIVE_ENVELOPE_MAGIC {
        tracing::warn!("Metal binary archive envelope magic mismatch; invalidating cache");
        return None;
    }
    let (ver_bytes, rest) = rest.split_first_chunk::<4>()?;
    if u32::from_le_bytes(*ver_bytes) != METAL_ARCHIVE_ENVELOPE_VERSION {
        tracing::warn!("Metal binary archive envelope version mismatch; invalidating cache");
        return None;
    }
    let (vendor_bytes, rest) = rest.split_first_chunk::<4>()?;
    let (device_bytes, rest) = rest.split_first_chunk::<4>()?;
    let (os_bytes, rest) = rest.split_first_chunk::<8>()?;
    let (bundle_hash, rest) = rest.split_first_chunk::<32>()?;
    if u32::from_le_bytes(*vendor_bytes) != expected_key.vendor_id
        || u32::from_le_bytes(*device_bytes) != expected_key.device_id
        || u64::from_le_bytes(*os_bytes) != expected_key.os_version_hash
    {
        tracing::warn!(
            "Metal binary archive hardware or OS version hash mismatch; invalidating stale cache"
        );
        return None;
    }
    if *bundle_hash != expected_key.shader_bundle_blake3 {
        tracing::debug!("Metal binary archive shader bundle hash mismatch; recompiling");
        return None;
    }
    let (len_bytes, rest) = rest.split_first_chunk::<8>()?;
    let expected_len = u64::from_le_bytes(*len_bytes);
    let (expected_digest, payload) = rest.split_first_chunk::<32>()?;
    if payload.len() as u64 != expected_len || payload.is_empty() {
        tracing::warn!("Metal binary archive payload length mismatch; corrupted file");
        return None;
    }
    if blake3::hash(payload).as_bytes() != expected_digest {
        tracing::warn!("Metal binary archive BLAKE3 checksum mismatch; corrupted file");
        return None;
    }
    Some(payload)
}

/// Loads and verifies an `MTLBinaryArchive` payload from `path`, removing stale or corrupt
/// cache files automatically so callers fall back cleanly to cold compilation.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn load_archive_payload(path: &Path, expected_key: &MetalBinaryArchiveKey) -> Option<Vec<u8>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed reading Metal binary archive cache"
                );
            }
            return None;
        }
    };
    if let Some(payload) = decode_archive_envelope(&bytes, expected_key) {
        Some(payload.to_vec())
    } else {
        tracing::warn!(
            path = %path.display(),
            "removing invalid or OS-mismatched Metal binary archive cache file"
        );
        if let Err(err) = std::fs::remove_file(path) {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed removing invalid Metal binary archive cache file"
            );
        }
        None
    }
}

/// Atomically persists a BLAKE3-verified `MTLBinaryArchive` envelope to `path`.
///
/// # Errors
///
/// Returns [`DeviceError::Backend`] if `payload` is empty or atomic file write fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_archive_payload(
    path: &Path,
    key: &MetalBinaryArchiveKey,
    payload: &[u8],
) -> Result<(), DeviceError> {
    if payload.is_empty() {
        return Err(DeviceError::Backend {
            message: "refusing to persist empty Metal binary archive payload".to_owned(),
        });
    }
    let envelope = encode_archive_envelope(key, payload);
    cache_fs::atomic_write_file(path, &envelope, true).map_err(|err| DeviceError::Backend {
        message: format!(
            "failed to atomically persist Metal binary archive to {}: {err}",
            path.display()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::VENDOR_ID_APPLE;

    fn sample_key(os_str: &str) -> MetalBinaryArchiveKey {
        MetalBinaryArchiveKey::new(
            VENDOR_ID_APPLE,
            0x0014,
            os_version_hash_from_str(os_str),
            *blake3::hash(b"sample-shader-bundle-v1").as_bytes(),
        )
    }

    #[test]
    fn metallib_magic_and_archive_filename_contract() {
        assert!(validate_metallib_magic(b"MTLB\x00\x01\x02\x03"));
        assert!(!validate_metallib_magic(b"SPIR\x00\x01\x02\x03"));
        assert!(!validate_metallib_magic(b"MTL"));

        let key = sample_key("macOS 15.4 (24E248)");
        let path = archive_path_in(Path::new("/cache"), &key);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("valid utf-8 filename");
        assert!(name.starts_with("mtl_binary_archive_106b_0014_"), "{name}");
        assert!(name.ends_with(".metallib"), "{name}");
    }

    #[test]
    fn envelope_roundtrip_os_upgrade_invalidation_and_corruption_rejection() {
        let key_old = sample_key("macOS 15.3 (24D60)");
        let key_new = sample_key("macOS 15.4 (24E248)");
        assert_ne!(key_old.os_version_hash, key_new.os_version_hash);

        let payload = b"MTLB\x01\x00\x00\x00synthetic-metal-binary-archive-payload";
        let encoded = encode_archive_envelope(&key_old, payload);
        assert_eq!(
            decode_archive_envelope(&encoded, &key_old),
            Some(payload.as_slice())
        );

        // OS upgrade MUST invalidate the cached archive cleanly.
        assert!(decode_archive_envelope(&encoded, &key_new).is_none());

        // Hardware device change MUST invalidate.
        let mut wrong_dev = key_old;
        wrong_dev.device_id = 0x0099;
        assert!(decode_archive_envelope(&encoded, &wrong_dev).is_none());

        // Shader bundle change MUST invalidate.
        let mut wrong_bundle = key_old;
        wrong_bundle.shader_bundle_blake3 = *blake3::hash(b"bundle-v2").as_bytes();
        assert!(decode_archive_envelope(&encoded, &wrong_bundle).is_none());

        // Corrupt magic MUST reject.
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xff;
        assert!(decode_archive_envelope(&bad_magic, &key_old).is_none());

        // Bit flip in payload MUST fail BLAKE3 verification.
        let mut bad_payload = encoded.clone();
        if let Some(last) = bad_payload.last_mut() {
            *last ^= 0x01;
        }
        assert!(decode_archive_envelope(&bad_payload, &key_old).is_none());

        // Truncation MUST reject.
        assert!(decode_archive_envelope(&encoded[..encoded.len() - 1], &key_old).is_none());
    }

    #[test]
    fn disk_atomic_save_load_and_stale_os_cleanup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let key_v1 = sample_key("iOS 18.2 (22C150)");
        let key_v2 = sample_key("iOS 18.3 (22D60)");
        let path = archive_path_in(dir.path(), &key_v1);
        let payload = b"MTLB\x02\x00\x00\x00iphone-archive-blob";

        save_archive_payload(&path, &key_v1, payload).expect("save archive");
        assert_eq!(
            load_archive_payload(&path, &key_v1).as_deref(),
            Some(payload.as_slice())
        );

        // Loading the same path under a new OS version key must return None and remove stale file.
        assert!(load_archive_payload(&path, &key_v2).is_none());
        assert!(!path.exists(), "stale OS archive must be cleaned up");
    }
}
