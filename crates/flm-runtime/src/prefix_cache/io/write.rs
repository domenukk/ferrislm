//! Atomic staging-and-rename writer for `.flmprefix` safetensors files (`L164.E.4`).
//!
//! Every write lands in a unique staging file next to its destination and is published with
//! `rename(2)`, so concurrent readers and live memory mappings never observe a truncated file.

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use flm_common::cache::PrefixCompatibilityKey;

use super::{
    DEFAULT_PREFIX_TENSOR_NAME, DTYPE_F32, DTYPE_U8, PrefixSafetensorsHeader,
    PrefixSafetensorsMetadata, PrefixTensorEntry, SAFETENSORS_HEADER_LEN_BYTES, XXH3_HEX_WIDTH,
};
use crate::error::RuntimeError;

/// Suffix appended to staging files before the atomic `rename(2)` publish (`L164.E.4`).
const PREFIX_STAGING_SUFFIX: &str = ".staging";
/// Process-wide sequence number making concurrent staging file names unique (`L164.E.4`).
static PREFIX_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Writes a `f32` prefix state payload to a 16 KiB-aligned `.flmprefix` safetensors file on disk.
///
/// The file is written to a unique staging path and atomically renamed over `path` (`L164.E.4`), so
/// readers and existing memory mappings never observe a truncated or partially written file.
///
/// Returns the total file size in bytes written to `path`.
///
/// # Errors
/// Returns [`RuntimeError`] if directory creation, header serialization, file writing, or the rename fails.
pub fn save_prefix_safetensors(
    path: &Path,
    compatibility_key: &PrefixCompatibilityKey,
    shape: &[usize],
    payload_f32: &[f32],
) -> Result<usize, RuntimeError> {
    let staged = StagedPrefixFile::write(path, compatibility_key, shape, payload_f32)?;
    let bytes_written = staged.bytes_written();
    let published_path = staged.publish()?;
    debug_assert_eq!(published_path, path);
    Ok(bytes_written)
}

/// Writes a raw binary `U8` prefix state payload to a 16 KiB-aligned `.flmprefix` safetensors file on disk.
///
/// Stores binary payload bytes directly under `dtype = "U8"` without bit-casting non-float bytes
/// into `f32::from_bits`, while preserving atomic staging-and-rename publication and mandatory
/// XXH3-64 payload checksums (`L164.E.4`).
///
/// # Errors
/// Returns [`RuntimeError`] if directory creation, header serialization, file writing, or the rename fails.
pub fn save_prefix_safetensors_bytes(
    path: &Path,
    compatibility_key: &PrefixCompatibilityKey,
    payload_bytes: &[u8],
) -> Result<usize, RuntimeError> {
    let staged = StagedPrefixFile::write_raw(
        path,
        compatibility_key,
        DTYPE_U8,
        &[payload_bytes.len()],
        payload_bytes,
    )?;
    let bytes_written = staged.bytes_written();
    let published_path = staged.publish()?;
    debug_assert_eq!(published_path, path);
    Ok(bytes_written)
}

/// A fully written `.flmprefix` file at a unique staging path awaiting atomic publication (`L164.E.4`).
///
/// Dropping an unpublished staging file removes it from disk.
#[derive(Debug)]
pub(crate) struct StagedPrefixFile {
    staging_path: PathBuf,
    final_path: PathBuf,
    bytes_written: usize,
    published: bool,
}

impl StagedPrefixFile {
    /// Write `payload_f32` to a unique staging file next to `final_path`.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if directory creation, header serialization, or file writing fails.
    pub(crate) fn write(
        final_path: &Path,
        compatibility_key: &PrefixCompatibilityKey,
        shape: &[usize],
        payload_f32: &[f32],
    ) -> Result<Self, RuntimeError> {
        let payload_bytes: &[u8] = bytemuck::cast_slice(payload_f32);
        Self::write_raw(
            final_path,
            compatibility_key,
            DTYPE_F32,
            shape,
            payload_bytes,
        )
    }

    pub(crate) fn write_raw(
        final_path: &Path,
        compatibility_key: &PrefixCompatibilityKey,
        dtype: &str,
        shape: &[usize],
        payload_bytes: &[u8],
    ) -> Result<Self, RuntimeError> {
        let file_name = final_path.file_name().ok_or_else(|| {
            RuntimeError::Internal(format!(
                "Prefix file path {} has no file name",
                final_path.display()
            ))
        })?;
        let mut staging_name = file_name.to_os_string();
        let seq = PREFIX_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        staging_name.push(format!(
            ".{}.{seq}{PREFIX_STAGING_SUFFIX}",
            std::process::id()
        ));
        let mut staged = Self {
            staging_path: final_path.with_file_name(staging_name),
            final_path: final_path.to_path_buf(),
            bytes_written: 0,
            published: false,
        };
        staged.bytes_written = write_prefix_file_raw(
            &staged.staging_path,
            compatibility_key,
            dtype,
            shape,
            payload_bytes,
        )?;
        Ok(staged)
    }

    /// Path of the not-yet-published staging file.
    pub(crate) fn staging_path(&self) -> &Path {
        &self.staging_path
    }

    /// Total file size in bytes.
    pub(crate) const fn bytes_written(&self) -> usize {
        self.bytes_written
    }

    /// Atomically rename the staging file over the final path and return the final path.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the rename fails (the staging file is then removed on drop).
    pub(crate) fn publish(mut self) -> Result<PathBuf, RuntimeError> {
        std::fs::rename(&self.staging_path, &self.final_path).map_err(|e| {
            RuntimeError::Internal(format!(
                "Failed to publish prefix file {} -> {}: {e}",
                self.staging_path.display(),
                self.final_path.display()
            ))
        })?;
        self.published = true;
        Ok(self.final_path.clone())
    }
}

impl Drop for StagedPrefixFile {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        if let Err(err) = std::fs::remove_file(&self.staging_path) {
            tracing::warn!(
                error = %err,
                path = %self.staging_path.display(),
                "Failed to remove unpublished prefix staging file"
            );
        }
    }
}

/// Write a `.flmprefix` safetensors file directly at `path` (callers publish via [`StagedPrefixFile`]).
fn write_prefix_file_raw(
    path: &Path,
    compatibility_key: &PrefixCompatibilityKey,
    dtype: &str,
    shape: &[usize],
    payload_bytes: &[u8],
) -> Result<usize, RuntimeError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            RuntimeError::Internal(format!("Failed to create prefix cache dir: {e}"))
        })?;
    }
    let hash_u64 = xxhash_rust::xxh3::xxh3_64(payload_bytes);
    let hash_hex = format!("{hash_u64:0XXH3_HEX_WIDTH$x}");
    let compat_json = serde_json::to_string(compatibility_key).map_err(|e| {
        RuntimeError::Internal(format!("Failed to serialize compatibility key: {e}"))
    })?;
    let payload_len_u64 = u64::try_from(payload_bytes.len()).map_err(|_e| {
        RuntimeError::Internal("Prefix payload byte length overflows u64".to_owned())
    })?;

    let mut tensors = BTreeMap::new();
    tensors.insert(
        DEFAULT_PREFIX_TENSOR_NAME.to_owned(),
        PrefixTensorEntry {
            dtype: dtype.to_owned(),
            shape: shape.to_vec(),
            data_offsets: [0, payload_len_u64],
        },
    );
    let header = PrefixSafetensorsHeader {
        metadata: PrefixSafetensorsMetadata {
            compatibility_key: compat_json,
            payload_xxh3: Some(hash_hex),
            committed_seq_len: None,
            slot_idx: None,
            checkpoint_layout: None,
        },
        tensors,
    };
    let header_json = header.to_padded_json_string()?;
    let header_bytes = header_json.as_bytes();
    let header_len_u64 = u64::try_from(header_bytes.len())
        .map_err(|_e| RuntimeError::Internal("Header length overflows u64".to_owned()))?;
    let len_prefix = header_len_u64.to_le_bytes();
    let total_bytes = SAFETENSORS_HEADER_LEN_BYTES
        .saturating_add(header_bytes.len())
        .saturating_add(payload_bytes.len());

    let mut file = File::create(path).map_err(|e| {
        RuntimeError::Internal(format!(
            "Failed to create prefix file {}: {e}",
            path.display()
        ))
    })?;
    file.write_all(&len_prefix)
        .map_err(|e| RuntimeError::Internal(format!("Failed to write header length: {e}")))?;
    file.write_all(header_bytes)
        .map_err(|e| RuntimeError::Internal(format!("Failed to write header bytes: {e}")))?;
    file.write_all(payload_bytes)
        .map_err(|e| RuntimeError::Internal(format!("Failed to write payload bytes: {e}")))?;
    file.flush()
        .map_err(|e| RuntimeError::Internal(format!("Failed to flush prefix file: {e}")))?;
    Ok(total_bytes)
}
